"""
ThermoState: Thermodynamically Consistent Multimodal Deep Learning for Protein Stability Prediction.

Core architecture:
1. Task-Adapted Hollow-Diagonal ProteinMPNN (`StarHollowMPNNAdapter`):
   Adapts ProteinMPNN's terminal hollow-diagonal decoder block (`decoder_layers[2] + W_out`)
   under strict focal masking (`s_i = 'X'`, `M_bw(:, i) = 0`) with a 5-epoch linear-probe warmup,
   internal DecLayer dropout disabled, and normalized L2SP anchoring to `v_48_020.pt`.
2. Multi-Scale Conformational & Steric Strain (`BayesMultiScaleStrain`):
   Integrates 4-scale focal-masked inverse-folding spectra (`0.02 / 0.10 / 0.20 / 0.30 A`),
   KL-divergence agreement-weighted rigid-backbone pocket embeddings (`w_rigid = exp(-clip(D_KL(p_0.02 || p_0.20), 0, 6))`),
   and analytical SE(3)-invariant steric clash & burial cavity terms.
3. Evolutionary-Structural Frustration Disentanglement (`CleanESFDModule`):
   Learns a state-resolved reliability gate `alpha_i(a) in (0, 1)` conditioned on evolutionary-structural
   KL divergence `D_KL(p_evol || p_ref)`, site entropies, per-state log-odds discordance, and 3D pocket
   geometry to attenuate evolutionary signals driven by functional constraints in focal-masked ESM-2 3B priors.
4. Antisymmetric Pairwise Transition Operator + Exact Helmholtz-Hodge Projection:
   Predicts antisymmetric local transition free energies `M_ab = -M_ba` (`190` off-diagonal pair
   parameters) and applies the parameter-free minimum-variance Helmholtz-Hodge orthogonal projection
   onto the 19-DoF zero-curl conservative Gibbs state-potential subspace:
       G_b = (1 / 20) * sum_{a=1}^{20} M_ab,   ddG(a -> b) = G_b - G_a,
   enforcing exact single-backbone pairwise antisymmetry and machine-precision K-state thermodynamic
   cycle closure (`~1e-16 kcal/mol` in IEEE FP64) by default at inference.
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
for _mpnn_path in (
    BASE_DIR / "data" / "ThermoMPNN",
    BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights",
    BASE_DIR / "vanilla_model_weights",
):
    if str(_mpnn_path) not in sys.path:
        sys.path.append(str(_mpnn_path))

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}

# Standardized physicochemical properties per amino acid (20 x 8):
# 0: Kyte-Doolittle hydropathy, 1: sidechain vdW volume [0.05..1.0], 2: net charge pH 7,
# 3: polarity, 4: aromaticity, 5: H-bond donors, 6: H-bond acceptors, 7: rotamer flexibility
AA_PHYSICOCHEMICAL_RAW = torch.tensor([
    [ 1.8,  0.24,  0.0,  0.00, 0.0, 0.0, 0.0, 0.20],  # A
    [ 2.5,  0.36,  0.0,  0.05, 0.0, 1.0, 1.0, 0.25],  # C
    [-3.5,  0.38, -1.0,  1.00, 0.0, 0.0, 2.0, 0.45],  # D
    [-3.5,  0.54, -1.0,  1.00, 0.0, 0.0, 2.0, 0.65],  # E
    [ 2.8,  0.80,  0.0,  0.05, 1.0, 0.0, 0.0, 0.40],  # F
    [-0.4,  0.05,  0.0,  0.00, 0.0, 0.0, 0.0, 0.10],  # G
    [-3.2,  0.60,  0.2,  0.65, 1.0, 1.0, 1.0, 0.45],  # H
    [ 4.5,  0.66,  0.0,  0.00, 0.0, 0.0, 0.0, 0.45],  # I
    [-3.9,  0.68,  1.0,  1.00, 0.0, 3.0, 0.0, 0.85],  # K
    [ 3.8,  0.66,  0.0,  0.00, 0.0, 0.0, 0.0, 0.45],  # L
    [ 1.9,  0.64,  0.0,  0.10, 0.0, 0.0, 1.0, 0.65],  # M
    [-3.5,  0.42,  0.0,  0.75, 0.0, 2.0, 1.0, 0.45],  # N
    [-1.6,  0.40,  0.0,  0.05, 0.0, 0.0, 0.0, 0.05],  # P
    [-3.5,  0.58,  0.0,  0.75, 0.0, 2.0, 1.0, 0.65],  # Q
    [-4.5,  0.76,  1.0,  1.00, 0.0, 5.0, 0.0, 0.95],  # R
    [-0.8,  0.25,  0.0,  0.55, 0.0, 1.0, 1.0, 0.30],  # S
    [-0.7,  0.41,  0.0,  0.50, 0.0, 1.0, 1.0, 0.35],  # T
    [ 4.2,  0.50,  0.0,  0.00, 0.0, 0.0, 0.0, 0.30],  # V
    [-0.9,  1.00,  0.0,  0.20, 1.0, 1.0, 0.0, 0.45],  # W
    [-1.3,  0.82,  0.0,  0.45, 1.0, 1.0, 1.0, 0.45],  # Y
], dtype=torch.float32)


def zero_mean(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(dim=-1, keepdim=True)


def helmholtz_hodge_potentials(M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact parameter-free L2 Helmholtz-Hodge orthogonal projection of a `[B, 20, 20]`
    transition matrix `M` (`M[b, i, j] = ddG(i -> j)`) onto the 19-DoF zero-curl
    conservative Gibbs state-potential subspace on the complete 20-state graph K_20:

        A_ij = 0.5 * (M_ij - M_ji)
        G_j  = (1 / 20) * sum_{i=1}^{20} A_ij,   sum_j G_j = 0
        (PM)_ij = G_j - G_i

    Returns `(G, PM)` where `G` has shape `[B, 20]` and `PM` has shape `[B, 20, 20]`.
    """
    M_anti = 0.5 * (M - M.transpose(-2, -1))
    G = M_anti.mean(dim=-2)
    G = G - G.mean(dim=-1, keepdim=True)
    PM = G.unsqueeze(-2) - G.unsqueeze(-1)
    return G, PM


def compute_analytical_steric_cavity_tensors(
    pos_cb: torch.Tensor,      # [B, M, 3]
    node_feats: torch.Tensor,  # [B, M, 36]
    node_mask: torch.Tensor,   # [B, M] bool
    focal_geom: torch.Tensor,  # [B, 16]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sidechain-free SE(3)-invariant 20-state steric clash and burial cavity priors
    evaluated directly on static virtual-CB subgraphs (zero focal leakage, zero trainable params).
    """
    aa_phys = AA_PHYSICOCHEMICAL_RAW.to(device=pos_cb.device, dtype=pos_cb.dtype)
    nbr_mask = node_mask.clone()
    nbr_mask[:, 0] = False
    nbr_mask_f = nbr_mask.unsqueeze(1).to(pos_cb.dtype)
    nbr_count = nbr_mask_f.sum(dim=-1).clamp(min=1.0)

    dist_cb = ((pos_cb - pos_cb[:, 0:1, :]).pow(2).sum(dim=-1) + 1e-6).sqrt().unsqueeze(1)
    vol_a = aa_phys[:, 1].view(1, 20, 1)
    vol_nbr = node_feats[:, :, 21].unsqueeze(1)
    rad_a = 1.70 + 1.35 * vol_a
    rad_nbr = 1.70 + 1.35 * vol_nbr

    clash_overlap = F.relu((rad_a + rad_nbr) - dist_cb) * nbr_mask_f
    clash_e = clash_overlap.pow(2).sum(dim=-1) / nbr_count

    burial_0 = (1.0 - focal_geom[:, 0:1]).clamp(0.10, 1.0)
    contact_shell = (torch.exp(-((dist_cb.squeeze(1) / 6.5) ** 2)) * nbr_mask.to(pos_cb.dtype)).sum(dim=-1, keepdim=True) / nbr_count
    cavity_e = burial_0 * F.relu(0.52 - aa_phys[:, 1].unsqueeze(0)) * contact_shell
    return clash_e, cavity_e


class StarHollowMPNNAdapter(nn.Module):
    """
    Task-adapted star-sliced hollow-diagonal ProteinMPNN (`decoder_layers[2] + W_out`).
    Disables internal `DecLayer` stochastic dropout for smooth unfreezing after warmup,
    strictly focal-masked (`s_i = 'X'`, `M_bw(:, i) = 0`), and anchored via normalized L2SP.
    """

    def __init__(self, mpnn_ckpt_path: Optional[Path] = None, tune_mpnn: bool = True):
        super().__init__()
        from protein_mpnn_utils import DecLayer, ProteinMPNN

        self.tune_mpnn = tune_mpnn
        self.is_active_ft = False

        if mpnn_ckpt_path is None:
            for cand_p in (
                BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights" / "v_48_020.pt",
                BASE_DIR / "vanilla_model_weights" / "v_48_020.pt",
            ):
                if cand_p.exists():
                    mpnn_ckpt_path = cand_p
                    break

        if mpnn_ckpt_path is not None and Path(mpnn_ckpt_path).exists():
            ckpt = torch.load(str(mpnn_ckpt_path), map_location="cpu", weights_only=False)
            full_mpnn = ProteinMPNN(
                ca_only=False, num_letters=21, node_features=128, edge_features=128,
                hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                k_neighbors=ckpt["num_edges"], augment_eps=0.0,
            )
            full_mpnn.load_state_dict(ckpt["model_state_dict"])
            self.dec_layer2 = copy.deepcopy(full_mpnn.decoder_layers[2])
            self.W_out = copy.deepcopy(full_mpnn.W_out)
            del full_mpnn
        else:
            self.dec_layer2 = DecLayer(128, 128 * 3, dropout=0.0)
            self.W_out = nn.Linear(128, 21, bias=True)

        for mod in self.dec_layer2.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = 0.0

        self._anchors = []
        if tune_mpnn:
            for idx, p in enumerate(list(self.dec_layer2.parameters()) + list(self.W_out.parameters())):
                p.requires_grad_(True)
                bname = f"l2sp_anchor_{idx}"
                self.register_buffer(bname, p.detach().clone())
                self._anchors.append((p, bname))
        else:
            for p in self.parameters():
                p.requires_grad_(False)

    def set_mpnn_trainable(self, flag: bool) -> None:
        if not self.tune_mpnn:
            return
        for p, _ in self._anchors:
            p.requires_grad_(flag)
        if flag:
            self.is_active_ft = True

    def l2sp_loss(self) -> torch.Tensor:
        if not self.tune_mpnn or not self._anchors:
            return torch.tensor(0.0, device=self.W_out.weight.device)
        sq_sum = torch.tensor(0.0, device=self.W_out.weight.device)
        n_el = 0
        for p, bname in self._anchors:
            p0 = getattr(self, bname)
            sq_sum = sq_sum + (p - p0).pow(2).sum()
            n_el += p.numel()
        return sq_sum / float(max(n_el, 1))

    def forward(
        self,
        emb_020_full: torch.Tensor,
        ref_lp_020: torch.Tensor,
        h_V_in: torch.Tensor,
        h_ESV_in: torch.Tensor,
        k_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.tune_mpnn or (self.training and not self.is_active_ft):
            return emb_020_full, F.log_softmax(ref_lp_020, dim=-1)
        B = h_V_in.size(0)
        ones_v = torch.ones((B, 1), device=h_V_in.device, dtype=h_V_in.dtype)
        dec2 = self.dec_layer2(
            h_V_in.unsqueeze(1),
            h_ESV_in.to(h_V_in.dtype).unsqueeze(1),
            mask_V=ones_v,
            mask_attend=k_mask.unsqueeze(1).to(h_V_in.dtype),
        )[:, 0, :]
        logp_ft = F.log_softmax(self.W_out(dec2)[:, :20], dim=-1)
        emb_ft = torch.cat([emb_020_full[:, :384], dec2], dim=-1)
        return emb_ft, logp_ft


class BayesMultiScaleStrain(nn.Module):
    """
    Multi-Scale Conformational & Steric Strain Module (`U_strain(a)` & `z_ms`).
    Combines 512-dim `0.02 A` (weighted by `w_rigid = exp(-clip(D_KL(p_0.02 || p_0.20), 0, 6))`)
    and `0.30 A` focal-masked representations, 4-scale (`0.02 / 0.10 / 0.20 / 0.30 A`)
    log-likelihood relaxation spectra, and SE(3)-invariant steric clash & burial cavity terms.
    """

    def __init__(self, d_struct_hid: int = 192, d_geom: int = 16, d_ms_hid: int = 48, dropout: float = 0.20):
        super().__init__()
        self.proj_002 = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.35), nn.Linear(512, 32), nn.SiLU())
        self.proj_030 = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.35), nn.Linear(512, 32), nn.SiLU())
        self.ms_ctx_proj = nn.Sequential(
            nn.Linear(32 + 32 + d_struct_hid + d_geom + 7, d_ms_hid),
            nn.LayerNorm(d_ms_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.strain_mlp = nn.Sequential(
            nn.Linear(d_ms_hid + 20 + 3 + 8, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.strain_mlp[-1].weight)
        nn.init.zeros_(self.strain_mlp[-1].bias)
        self.w_ms_mean = nn.Parameter(torch.tensor(-2.20))
        self.w_relax = nn.Parameter(torch.tensor(-2.20))
        self.w_clash = nn.Parameter(torch.tensor(-1.80))
        self.w_cav = nn.Parameter(torch.tensor(-1.80))

    def forward(
        self,
        ms_logp: torch.Tensor,
        emb_002: torch.Tensor,
        emb_030: torch.Tensor,
        z_struct: torch.Tensor,
        focal_geom: torch.Tensor,
        clash_e: torch.Tensor,
        cavity_e: torch.Tensor,
        aa_phys: torch.Tensor,
    ):
        B = ms_logp.size(0)
        eye20 = torch.eye(20, device=ms_logp.device, dtype=ms_logp.dtype).unsqueeze(0).expand(B, -1, -1)

        lp_002 = F.log_softmax(ms_logp[:, 0, :], dim=-1)
        lp_010 = F.log_softmax(ms_logp[:, 1, :], dim=-1)
        lp_020 = F.log_softmax(ms_logp[:, 2, :], dim=-1)
        lp_030 = F.log_softmax(ms_logp[:, 3, :], dim=-1)

        c_002, c_010, c_020, c_030 = zero_mean(lp_002), zero_mean(lp_010), zero_mean(lp_020), zero_mean(lp_030)

        p_002 = lp_002.exp().clamp(min=1e-7)
        p_020 = lp_020.exp().clamp(min=1e-7)
        p_030 = lp_030.exp().clamp(min=1e-7)

        ent_002 = -(p_002 * lp_002).sum(dim=-1, keepdim=True)
        ent_020 = -(p_020 * lp_020).sum(dim=-1, keepdim=True)
        ent_030 = -(p_030 * lp_030).sum(dim=-1, keepdim=True)
        kl_02_20 = (p_002 * (lp_002 - lp_020)).sum(dim=-1, keepdim=True)
        kl_20_30 = (p_020 * (lp_020 - lp_030)).sum(dim=-1, keepdim=True)
        clash_m = clash_e.mean(dim=-1, keepdim=True)
        cav_m = cavity_e.mean(dim=-1, keepdim=True)
        site_stats = torch.cat([ent_002, ent_020, ent_030 - ent_002, kl_02_20, kl_20_30, clash_m, cav_m], dim=-1)

        w_rigid = torch.exp(-kl_02_20.clamp(min=0.0, max=6.0))
        z_002 = w_rigid * self.proj_002(emb_002)
        z_030 = self.proj_030(emb_030)
        z_ms = self.ms_ctx_proj(torch.cat([z_002, z_030, z_struct.detach(), focal_geom, site_stats], dim=-1))

        d_02_20 = c_002 - c_020
        d_10_20 = c_010 - c_020
        d_30_20 = c_030 - c_020
        d_30_02 = c_030 - c_002
        ms_std = torch.stack([c_002, c_010, c_020, c_030], dim=1).std(dim=1)
        ms_mean = 0.25 * (c_002 + c_010 + c_020 + c_030)

        state_ms = torch.stack([ms_mean, d_02_20, d_10_20, d_30_20, d_30_02, ms_std, clash_e, cavity_e], dim=-1)
        pack_phys = aa_phys.unsqueeze(0).expand(B, -1, -1)[:, :, [1, 4, 7]]
        u_ms_nl = 0.65 * self.strain_mlp(
            torch.cat([z_ms.unsqueeze(1).expand(-1, 20, -1), eye20, pack_phys, state_ms], dim=-1)
        ).squeeze(-1)
        u_strain = zero_mean(
            -F.softplus(self.w_ms_mean) * (ms_mean - c_020)
            - F.softplus(self.w_relax) * d_30_20
            + F.softplus(self.w_clash) * clash_e
            + F.softplus(self.w_cav) * cavity_e
            + u_ms_nl
        )
        return z_ms, u_strain, zero_mean(u_ms_nl), state_ms


class CleanESFDModule(nn.Module):
    """
    Evolutionary-Structural Frustration Disentanglement (`U_frust` & per-state gate `alpha_i(a)`).
    When `use_esfd=False` (`no_esfd` / `no_esfd_gateonly`), fixes `alpha_i(a) == 1` identically.
    """

    def __init__(
        self,
        d_evol: int = 2560,
        d_3d_ctx: int = 192,
        d_geom: int = 16,
        d_evol_bn: int = 112,
        dropout: float = 0.20,
        use_esfd: bool = True,
    ):
        super().__init__()
        self.use_esfd = use_esfd
        self.log_tau_evol = nn.Parameter(torch.tensor(0.30))
        self.w_evol_prior = nn.Parameter(torch.tensor(-0.30))

        self.evol_proj = nn.Sequential(
            nn.LayerNorm(d_evol),
            nn.Dropout(0.35),
            nn.Linear(d_evol, d_evol_bn),
            nn.SiLU(),
            nn.LayerNorm(d_evol_bn),
        )
        self.evol_mlp = nn.Sequential(
            nn.Linear(d_evol_bn + 20 + 8 + 1, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )

        if use_esfd:
            self.gate_site_proj = nn.Sequential(
                nn.Linear(d_evol_bn + d_3d_ctx + d_geom + 3, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.gate_state_mlp = nn.Sequential(
                nn.Linear(64 + 20 + 8 + 3, 48),
                nn.LayerNorm(48),
                nn.SiLU(),
                nn.Linear(48, 1),
            )
            nn.init.constant_(self.gate_state_mlp[-1].bias, 0.85)

    def forward(
        self,
        evol_emb: torch.Tensor,
        evol_logp: torch.Tensor,
        z_struct: torch.Tensor,
        log_p_3d: torch.Tensor,
        ref_lp_020: torch.Tensor,
        focal_geom: torch.Tensor,
        aa_phys: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        B = evol_emb.size(0)
        eye20 = torch.eye(20, device=evol_emb.device, dtype=evol_emb.dtype).unsqueeze(0).expand(B, -1, -1)
        phys_exp = aa_phys.unsqueeze(0).expand(B, -1, -1)

        p_evol_raw = F.softmax(evol_logp, dim=-1).clamp(min=1e-7)
        p_ref = F.softmax(ref_lp_020, dim=-1).clamp(min=1e-7)
        lp_e_raw = torch.log(p_evol_raw)
        lp_s_ref = torch.log(p_ref)

        kl_e_s = (p_evol_raw * (lp_e_raw - lp_s_ref)).sum(dim=-1, keepdim=True)
        ent_evol = -(p_evol_raw * lp_e_raw).sum(dim=-1, keepdim=True)
        ent_ref = -(p_ref * lp_s_ref).sum(dim=-1, keepdim=True)

        tau_evol = F.softplus(self.log_tau_evol) + 0.65
        lp_evol_cal = zero_mean(F.log_softmax(evol_logp / tau_evol, dim=-1))

        z_evol = self.evol_proj(evol_emb)
        ze_exp = z_evol.unsqueeze(1).expand(-1, 20, -1)

        u_evol_nl = 0.60 * self.evol_mlp(torch.cat([ze_exp, eye20, phys_exp, lp_evol_cal.unsqueeze(-1)], dim=-1)).squeeze(-1)
        u_evol = zero_mean(-F.softplus(self.w_evol_prior) * lp_evol_cal + u_evol_nl)

        if self.use_esfd:
            h_gate = self.gate_site_proj(
                torch.cat([z_evol, z_struct.detach(), focal_geom, kl_e_s, ent_evol, ent_ref], dim=-1)
            ).unsqueeze(1).expand(-1, 20, -1)
            diff_ref = lp_e_raw - lp_s_ref
            diff_3d = lp_e_raw - F.log_softmax(log_p_3d.detach(), dim=-1)
            st_disc = torch.stack([diff_ref, diff_ref.abs(), diff_3d], dim=-1)
            alpha = torch.sigmoid(self.gate_state_mlp(torch.cat([h_gate, eye20, phys_exp, st_disc], dim=-1)).squeeze(-1))
        else:
            alpha = torch.ones_like(u_evol)

        u_frust = zero_mean(alpha * u_evol)
        frust_idx = kl_e_s.squeeze(-1) * (1.0 - alpha.mean(dim=-1))
        return u_frust, z_evol, {
            "u_evol_raw": u_evol,
            "u_evol_nl_zm": zero_mean(u_evol_nl),
            "aa_evol_gate": alpha,
            "kl_evol_struct": kl_e_s.squeeze(-1),
            "frustration_index": frust_idx,
            "lp_evol_cal": lp_evol_cal,
        }


class ThermoStateNet(nn.Module):
    """
    Unified ThermoState architecture and single-variable ablation engine.

    By default, `full` and all conservative ablation variants (`apply_hodge=True`) return exact
    Helmholtz-Hodge projected conservative Gibbs state potentials `G in R^20` (`sum_b G_b = 0`)
    and conservative landscapes `PM[n, a, b] = G[n, b] - G[n, a]`, guaranteeing exact 20-state
    thermodynamic cycle closure (`~1e-16 kcal/mol` in IEEE FP64).
    Non-conservative control variants (`pairwise_antisym`, `unconstrained_mlp`) disable Hodge
    projection (`apply_hodge=False`) to expose unprojected pairwise transitions.
    """

    def __init__(
        self,
        mpnn_ckpt_path: Optional[Path] = None,
        variant: str = "full",
        d_struct_hid: int = 192,
        d_ms_hid: int = 48,
        d_evol_bn: int = 112,
        dropout: float = 0.18,
    ):
        super().__init__()
        if variant == "no_esfd":
            variant = "no_esfd_gateonly"
        self.variant = variant
        self.d_ms_hid = d_ms_hid
        self.apply_hodge = variant not in ("pairwise_antisym", "unconstrained_mlp")
        self.is_pairwise_head = (variant != "direct_scalar_20")
        self.register_buffer("aa_phys", AA_PHYSICOCHEMICAL_RAW.clone())

        self.use_evol = variant not in ("struct_only", "mpnn_hollow_state")
        self.use_struct = (variant != "seq_only")
        self.tune_mpnn = self.use_struct and variant not in ("no_mpnn_ft", "mpnn_hollow_state")
        self.use_multiscale = self.use_struct and variant not in ("no_multiscale", "mpnn_hollow_state")
        self.is_naive_bimodal = (variant == "no_esfd_naive")
        self.use_esfd = variant not in ("no_esfd_naive", "no_esfd_gateonly")

        if self.use_struct:
            self.mpnn_adapter = StarHollowMPNNAdapter(mpnn_ckpt_path, tune_mpnn=self.tune_mpnn)
            self.struct_proj = nn.Sequential(
                nn.LayerNorm(512 + 16),
                nn.Dropout(0.15),
                nn.Linear(512 + 16, d_struct_hid),
                nn.SiLU(),
                nn.LayerNorm(d_struct_hid),
            )
        if self.use_multiscale:
            self.ms_module = BayesMultiScaleStrain(d_struct_hid=d_struct_hid, d_geom=16, d_ms_hid=d_ms_hid, dropout=0.20)

        if self.is_naive_bimodal:
            ms_dim = d_ms_hid if self.use_multiscale else 0
            st3_dim = 20 + 8 + 1 + (9 if self.use_multiscale else 0)
            self.p3_state = nn.Sequential(nn.Linear(st3_dim, 64), nn.LayerNorm(64), nn.SiLU())
            self.p3_ctx = nn.Sequential(nn.Linear(d_struct_hid + ms_dim + 16, 128), nn.LayerNorm(128), nn.SiLU())
            self.p3_mlp = nn.Sequential(
                nn.Linear(128 + 64 * 2, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
            )
            self.seq_proj = nn.Sequential(
                nn.LayerNorm(2560), nn.Dropout(0.35), nn.Linear(2560, d_evol_bn), nn.SiLU(), nn.LayerNorm(d_evol_bn)
            )
            self.pe_state = nn.Sequential(nn.Linear(20 + 8 + 1, 48), nn.LayerNorm(48), nn.SiLU())
            self.pe_mlp = nn.Sequential(
                nn.Linear(d_evol_bn + 48 * 2, 112), nn.LayerNorm(112), nn.SiLU(), nn.Dropout(0.20),
                nn.Linear(112, 56), nn.SiLU(), nn.Linear(56, 1),
            )
        elif self.use_struct and self.use_evol:
            self.esfd = CleanESFDModule(d_3d_ctx=d_struct_hid, d_evol_bn=d_evol_bn, dropout=0.20, use_esfd=self.use_esfd)
            ms_dim = d_ms_hid if self.use_multiscale else 0
            st_dim = 20 + 8 + 3 + (9 if self.use_multiscale else 0)
            self.pair_state_enc = nn.Sequential(nn.Linear(st_dim, 64), nn.LayerNorm(64), nn.SiLU())
            self.pair_ctx_proj = nn.Sequential(nn.Linear(d_struct_hid + ms_dim + d_evol_bn + 16, 160), nn.LayerNorm(160), nn.SiLU())
            if self.is_pairwise_head:
                self.pair_mlp = nn.Sequential(
                    nn.Linear(160 + 64 * 2, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(dropout),
                    nn.Linear(160, 72), nn.SiLU(), nn.Linear(72, 1),
                )
            else:
                self.state_mlp = nn.Sequential(
                    nn.Linear(160 + 64, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(dropout),
                    nn.Linear(160, 72), nn.SiLU(), nn.Linear(72, 1),
                )
        elif self.use_struct and not self.use_evol:
            ms_dim = d_ms_hid if self.use_multiscale else 0
            st3_dim = 20 + 8 + 1 + (9 if self.use_multiscale else 0)
            self.pair_state_enc = nn.Sequential(nn.Linear(st3_dim, 64), nn.LayerNorm(64), nn.SiLU())
            self.pair_ctx_proj = nn.Sequential(nn.Linear(d_struct_hid + ms_dim + 16, 144), nn.LayerNorm(144), nn.SiLU())
            self.pair_mlp = nn.Sequential(
                nn.Linear(144 + 64 * 2, 144), nn.LayerNorm(144), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(144, 64), nn.SiLU(), nn.Linear(64, 1),
            )
        else:
            self.seq_proj = nn.Sequential(
                nn.LayerNorm(2560), nn.Dropout(0.35), nn.Linear(2560, d_evol_bn), nn.SiLU(), nn.LayerNorm(d_evol_bn)
            )
            self.pair_state_enc = nn.Sequential(nn.Linear(20 + 8 + 1, 48), nn.LayerNorm(48), nn.SiLU())
            self.pair_mlp = nn.Sequential(
                nn.Linear(d_evol_bn + 48 * 2, 112), nn.LayerNorm(112), nn.SiLU(), nn.Dropout(0.20),
                nn.Linear(112, 56), nn.SiLU(), nn.Linear(56, 1),
            )

    def set_mpnn_trainable(self, flag: bool) -> None:
        if self.use_struct and self.tune_mpnn:
            self.mpnn_adapter.set_mpnn_trainable(flag)

    def l2sp_loss(self) -> torch.Tensor:
        if self.use_struct and self.tune_mpnn:
            return self.mpnn_adapter.l2sp_loss()
        return torch.tensor(0.0, device=self.aa_phys.device)

    def forward_raw_matrix(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the unprojected `[B, 20, 20]` pairwise transition matrix `M_out`
        (used during observed-edge pairwise training and raw-vs-projected curl diagnostics).
        """
        B = batch["focal_geom"].size(0) if "focal_geom" in batch else batch["evol_emb"].size(0)
        device = batch["focal_geom"].device if "focal_geom" in batch else batch["evol_emb"].device
        dtype = batch["focal_geom"].dtype if "focal_geom" in batch else batch["evol_emb"].dtype
        eye20 = torch.eye(20, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
        phys_exp = self.aa_phys.to(dtype).unsqueeze(0).expand(B, -1, -1)
        zeros20 = torch.zeros((B, 20), device=device, dtype=dtype)
        zeros1 = torch.zeros((B,), device=device, dtype=dtype)

        if not self.use_struct:
            z_e = self.seq_proj(batch["evol_emb"])
            lp_e = zero_mean(F.log_softmax(batch["evol_logp"], dim=-1))
            s_e = self.pair_state_enc(torch.cat([eye20, phys_exp, lp_e.unsqueeze(-1)], dim=-1))
            c_20 = z_e.unsqueeze(1).unsqueeze(2).expand(B, 20, 20, -1)
            raw_M = self.pair_mlp(
                torch.cat([c_20, s_e.unsqueeze(2).expand(B, 20, 20, -1), s_e.unsqueeze(1).expand(B, 20, 20, -1)], dim=-1)
            ).squeeze(-1)
            M_out = 0.5 * (raw_M - raw_M.transpose(1, 2))
            return M_out, {
                "u_strain": zeros20,
                "u_frust": zeros20,
                "aa_evol_gate": torch.ones((B, 20), device=device, dtype=dtype),
                "kl_evol_struct": zeros1,
                "strain_energy": zeros20,
                "decomp_l2": raw_M.pow(2).mean() * 0.1,
            }

        focal_geom = batch["focal_geom"]
        ref_lp_020 = batch["ms_logp"][:, 2, :]
        mpnn_emb, log_p_3d = self.mpnn_adapter(
            batch["emb_020"], ref_lp_020, batch["h_V_in"], batch["h_ESV_in"], batch["k_mask"]
        )
        lp_3d_zm = zero_mean(log_p_3d)
        z_struct = self.struct_proj(torch.cat([mpnn_emb, focal_geom], dim=-1))

        if self.use_multiscale:
            z_ms, u_strain, _, state_ms = self.ms_module(
                batch["ms_logp"], batch["emb_002"], batch["emb_030"], z_struct,
                focal_geom, batch["clash_e"], batch["cavity_e"], self.aa_phys.to(dtype),
            )
            z_pair_3d = torch.cat([z_struct, z_ms], dim=-1)
        else:
            u_strain = zeros20
            z_pair_3d = z_struct

        if self.is_naive_bimodal:
            st3 = [eye20, phys_exp, lp_3d_zm.unsqueeze(-1)]
            if self.use_multiscale:
                st3.extend([state_ms, u_strain.unsqueeze(-1)])
            s3 = self.p3_state(torch.cat(st3, dim=-1))
            c3 = self.p3_ctx(torch.cat([z_pair_3d, focal_geom], dim=-1)).unsqueeze(1).unsqueeze(2).expand(B, 20, 20, -1)
            raw_M3 = self.p3_mlp(
                torch.cat([c3, s3.unsqueeze(2).expand(B, 20, 20, -1), s3.unsqueeze(1).expand(B, 20, 20, -1)], dim=-1)
            ).squeeze(-1)

            z_e = self.seq_proj(batch["evol_emb"])
            lp_e = zero_mean(F.log_softmax(batch["evol_logp"], dim=-1))
            se = self.pe_state(torch.cat([eye20, phys_exp, lp_e.unsqueeze(-1)], dim=-1))
            ce = z_e.unsqueeze(1).unsqueeze(2).expand(B, 20, 20, -1)
            raw_Me = self.pe_mlp(
                torch.cat([ce, se.unsqueeze(2).expand(B, 20, 20, -1), se.unsqueeze(1).expand(B, 20, 20, -1)], dim=-1)
            ).squeeze(-1)

            raw_M = raw_M3 + raw_Me
            M_out = 0.5 * (raw_M - raw_M.transpose(1, 2))
            p_e = F.softmax(batch["evol_logp"], dim=-1).clamp(min=1e-7)
            p_r = F.softmax(ref_lp_020, dim=-1).clamp(min=1e-7)
            kl_site = (p_e * (torch.log(p_e) - torch.log(p_r))).sum(dim=-1)
            return M_out, {
                "u_strain": u_strain,
                "u_frust": zeros20,
                "aa_evol_gate": torch.ones((B, 20), device=device, dtype=dtype),
                "kl_evol_struct": kl_site,
                "strain_energy": u_strain.abs(),
                "decomp_l2": (raw_M3.pow(2).mean() + raw_Me.pow(2).mean()) * 0.1,
            }

        if not self.use_evol:
            st3 = [eye20, phys_exp, lp_3d_zm.unsqueeze(-1)]
            if self.use_multiscale:
                st3.extend([state_ms, u_strain.unsqueeze(-1)])
            s_emb = self.pair_state_enc(torch.cat(st3, dim=-1))
            c_emb = self.pair_ctx_proj(torch.cat([z_pair_3d, focal_geom], dim=-1))
            c_20 = c_emb.unsqueeze(1).unsqueeze(2).expand(B, 20, 20, -1)
            raw_M = self.pair_mlp(
                torch.cat([c_20, s_emb.unsqueeze(2).expand(B, 20, 20, -1), s_emb.unsqueeze(1).expand(B, 20, 20, -1)], dim=-1)
            ).squeeze(-1)
            M_out = 0.5 * (raw_M - raw_M.transpose(1, 2))
            return M_out, {
                "u_strain": u_strain,
                "u_frust": zeros20,
                "aa_evol_gate": zeros20,
                "kl_evol_struct": zeros1,
                "strain_energy": u_strain.abs(),
                "decomp_l2": raw_M.pow(2).mean() * 0.1,
            }

        u_frust, z_evol, esfd_diag = self.esfd(
            batch["evol_emb"], batch["evol_logp"], z_struct, log_p_3d, ref_lp_020,
            focal_geom, self.aa_phys.to(dtype),
        )
        gated_lp = esfd_diag["aa_evol_gate"] * esfd_diag["lp_evol_cal"]
        st_list = [eye20, phys_exp, lp_3d_zm.unsqueeze(-1), gated_lp.unsqueeze(-1), u_frust.unsqueeze(-1)]
        if self.use_multiscale:
            st_list.extend([state_ms, u_strain.unsqueeze(-1)])
        s_emb = self.pair_state_enc(torch.cat(st_list, dim=-1))
        c_emb = self.pair_ctx_proj(torch.cat([z_pair_3d, z_evol, focal_geom], dim=-1))
        if not self.is_pairwise_head:
            c_20 = c_emb.unsqueeze(1).expand(B, 20, -1)
            g_raw = self.state_mlp(torch.cat([c_20, s_emb], dim=-1)).squeeze(-1)
            g_pot = zero_mean(g_raw)
            M_out = g_pot.unsqueeze(1) - g_pot.unsqueeze(2)
            return M_out, {
                "u_strain": u_strain,
                "u_frust": u_frust,
                "strain_energy": u_strain.abs(),
                "decomp_l2": M_out.pow(2).mean() * 0.1,
                "g_direct": g_pot,
                **esfd_diag,
            }
        c_20 = c_emb.unsqueeze(1).unsqueeze(2).expand(B, 20, 20, -1)
        raw_M = self.pair_mlp(
            torch.cat([c_20, s_emb.unsqueeze(2).expand(B, 20, 20, -1), s_emb.unsqueeze(1).expand(B, 20, 20, -1)], dim=-1)
        ).squeeze(-1)
        M_out = raw_M if self.variant == "unconstrained_mlp" else 0.5 * (raw_M - raw_M.transpose(1, 2))
        return M_out, {
            "u_strain": u_strain,
            "u_frust": u_frust,
            "strain_energy": u_strain.abs(),
            "decomp_l2": raw_M.pow(2).mean() * 0.1,
            **esfd_diag,
        }

    def forward_potentials(
        self,
        batch: Dict[str, torch.Tensor],
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Default conservative inference entry point:
        Returns `(G, diag)` where `G in R^{B x 20}` is the zero-mean Helmholtz-Hodge projected
        conservative Gibbs state potential (`ddG(wt -> mt) = G[mt] - G[wt]`), along with raw
        pairwise matrix `raw_M`, projected matrix `proj_M`, and non-conservative curl residual
        `curl_M = raw_M - proj_M`.
        """
        M_raw, diag = self.forward_raw_matrix(batch)
        G, PM = helmholtz_hodge_potentials(M_raw)
        if return_diagnostics:
            diag = {
                **diag,
                "g_total": G,
                "raw_M": M_raw,
                "proj_M": PM,
                "curl_M": M_raw - PM,
            }
            return G, diag
        return G, None

    def forward_batch(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns `(landscape_20x20, diag)`:
          - Conservative variants (`apply_hodge=True`, default for `full` and Block A/B ablations):
            returns exact Hodge-projected `PM = G_j - G_i` (`[B, 20, 20]`).
          - Non-conservative controls (`pairwise_antisym`, `unconstrained_mlp`):
            returns unprojected `M_raw` (`[B, 20, 20]`).
        """
        M_raw, diag = self.forward_raw_matrix(batch)
        G, PM = helmholtz_hodge_potentials(M_raw)
        diag = {
            **diag,
            "g_total": G,
            "raw_M": M_raw,
            "proj_M": PM,
            "curl_M": M_raw - PM,
        }
        return (PM if self.apply_hodge else M_raw), diag

    def full_landscape(self, batch: Dict[str, torch.Tensor], raw: bool = False) -> torch.Tensor:
        """
        Compute full `[B, 20, 20]` transition matrix `M[b, wt, mt] = ddG(wt -> mt)`.
        Applies exact Helmholtz-Hodge conservative projection by default unless `raw=True`
        or `self.apply_hodge` is False (`pairwise_antisym` / `unconstrained_mlp`).
        """
        M_raw, _ = self.forward_raw_matrix(batch)
        if raw or not self.apply_hodge:
            return M_raw
        _, PM = helmholtz_hodge_potentials(M_raw)
        return PM

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        wt_idx: Optional[torch.Tensor] = None,
        mt_idx: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        raw: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        if wt_idx is None:
            wt_idx = batch["wt_idx"]
        if mt_idx is None:
            mt_idx = batch["mt_idx"]
        M_land, diag = self.forward_batch(batch)
        mat = diag["raw_M"] if raw else M_land
        b_ar = torch.arange(mat.size(0), device=mat.device)
        ddg = mat[b_ar, wt_idx, mt_idx]
        return (ddg, diag) if return_diagnostics else (ddg, None)
