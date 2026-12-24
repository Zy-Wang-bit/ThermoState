"""
Multi-GPU Reference-Free Feature Extraction Pipeline for ThermoState.

Extracts strictly focal-masked (zero wild-type self-leakage!) site representations:
1. Evolutionary Stream: Frozen ESM-2 3B (`esm2_t36_3B_UR50D`, `<mask>` at focal site `i`)
   -> 2560-dim representation + 20-AA evolutionary log-probabilities.
2. Multi-Scale Hollow-Diagonal Inverse-Folding Stream: Official ProteinMPNN checkpoints
   (`v_48_002.pt`, `v_48_010.pt`, `v_48_020.pt`, `v_48_030.pt`) with `S_i = 'X'` and
   hollow backward mask `M_bw(:, i) = 0` across all decoder layers -> `[N, 4, 20]`
   conformational fluctuation log-probability spectrum, 512-dim rigid/reference/flexible
   representations (`emb_002`, `emb_020`, `emb_030`), and exact star-sliced neighborhood
   inputs `(h_V_in, h_ESV_in, k_mask)` entering `decoder_layers[2]` of `v_48_020`.
3. Sidechain-Free 3D Microenvironment & Analytical Steric/Cavity Priors:
   16-dim focal geometry (`r_ASA`, HSE, packing shells, dihedrals) and 20-state virtual-CB
   steric clash (`clash_e`) & burial cavity (`cavity_e`) energies.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(BASE_DIR / "src"))
for _mpnn_p in (
    BASE_DIR / "data" / "ThermoMPNN",
    BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights",
    BASE_DIR / "vanilla_model_weights",
):
    if str(_mpnn_p) not in sys.path:
        sys.path.append(str(_mpnn_p))

from geometry_utils import AA_ALPHABET, extract_site_subgraph, parse_protein_geometry
from thermostate_model import compute_analytical_steric_cavity_tensors


def _import_mpnn_utils():
    try:
        from protein_mpnn_utils import ProteinMPNN, cat_neighbors_nodes, gather_nodes
    except ImportError as exc:
        raise ImportError(
            "Missing `data/ThermoMPNN/protein_mpnn_utils.py`. Follow README.md Installation "
            "to download `protein_mpnn_utils.py` from Kuhlman-Lab/ThermoMPNN into `data/ThermoMPNN/`."
        ) from exc
    return ProteinMPNN, cat_neighbors_nodes, gather_nodes

MPNN_SCALES = ("002", "010", "020", "030")
MPNN_ALPHA = "ACDEFGHIKLMNPQRSTVWYX"


def load_multiscale_mpnns(
    weights_dir: Path,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, "ProteinMPNN"]:
    ProteinMPNN, _, _ = _import_mpnn_utils()
    mpnns: Dict[str, ProteinMPNN] = {}
    for sc in MPNN_SCALES:
        ckpt = torch.load(str(weights_dir / f"v_48_{sc}.pt"), map_location="cpu", weights_only=False)
        m = ProteinMPNN(
            ca_only=False,
            num_letters=21,
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            k_neighbors=ckpt["num_edges"],
            augment_eps=0.0,
        )
        m.load_state_dict(ckpt["model_state_dict"])
        mpnns[sc] = m.eval().to(device=device, dtype=dtype)
    return mpnns


@torch.no_grad()
def forward_mpnn_hollow_512(
    mpnn: ProteinMPNN,
    backbone_coords: np.ndarray,
    seq_str: str,
    focal_positions: List[int],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact hollow-diagonal focal-masked ProteinMPNN pass returning 512-dim `[enc, dec0, dec1, dec2]`
    and 20-AA log-probabilities (`S_i = 'X'`, `M_bw(:, i) = 0`).
    """
    _, cat_neighbors_nodes, gather_nodes = _import_mpnn_utils()
    L = len(seq_str)
    X = torch.from_numpy(backbone_coords).unsqueeze(0).to(device=device, dtype=dtype)
    mask = torch.ones((1, L), device=device, dtype=dtype)
    residue_idx = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0)
    chain_encoding = torch.ones((1, L), device=device, dtype=torch.long)

    E, E_idx = mpnn.features(X, mask, residue_idx, chain_encoding)
    h_V_enc = torch.zeros((1, L, E.shape[-1]), device=device, dtype=dtype)
    h_E = mpnn.W_e(E)
    mask_attend_enc = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend_enc = mask.unsqueeze(-1) * mask_attend_enc
    for layer in mpnn.encoder_layers:
        h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, mask_attend_enc)

    S_base = torch.tensor([MPNN_ALPHA.index(a) for a in seq_str], device=device, dtype=torch.long)
    out_dtype = np.float64 if dtype == torch.float64 else np.float32
    out_emb = np.zeros((len(focal_positions), 512), dtype=out_dtype)
    out_logp = np.zeros((len(focal_positions), 20), dtype=out_dtype)

    chunk_size = 64 if L <= 300 else 32
    for start in range(0, len(focal_positions), chunk_size):
        f_pos = focal_positions[start:start + chunk_size]
        B = len(f_pos)
        f_tensor = torch.tensor(f_pos, device=device, dtype=torch.long)
        b_idx = torch.arange(B, device=device)

        h_V = h_V_enc.expand(B, -1, -1).clone()
        h_E_b = h_E.expand(B, -1, -1, -1)
        E_idx_b = E_idx.expand(B, -1, -1)
        mask_b = mask.expand(B, -1)

        S_b = S_base.unsqueeze(0).expand(B, -1).clone()
        S_b[b_idx, f_tensor] = 20

        h_S = mpnn.W_s(S_b)
        h_ES = cat_neighbors_nodes(h_S, h_E_b, E_idx_b)
        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E_b, E_idx_b)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx_b)

        order_mask_bw = torch.ones((B, L, L), device=device, dtype=dtype)
        order_mask_bw[b_idx, :, f_tensor] = 0.0

        mask_attend = torch.gather(order_mask_bw, 2, E_idx_b).unsqueeze(-1)
        mask_1D = mask_b.view(B, L, 1, 1)
        mask_bw = mask_1D * mask_attend
        mask_fw = mask_1D * (1.0 - mask_attend)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

        dec_hiddens = []
        for layer in mpnn.decoder_layers:
            h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx_b)
            h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
            h_V = layer(h_V, h_ESV, mask_b)
            dec_hiddens.append(h_V)

        logits_20 = mpnn.W_out(h_V)[b_idx, f_tensor, :20]
        logp_20 = F.log_softmax(logits_20, dim=-1)
        enc_f = h_V_enc[0, f_tensor, :]
        hid_512 = torch.cat([enc_f] + [h[b_idx, f_tensor, :] for h in dec_hiddens], dim=-1)

        out_emb[start:start + B] = hid_512.cpu().numpy()
        out_logp[start:start + B] = logp_20.cpu().numpy()

    return out_emb, out_logp


@torch.no_grad()
def forward_protein_mpnn_hollow_focal(
    mpnn: ProteinMPNN,
    backbone_coords: np.ndarray,
    seq_str: str,
    focal_positions: List[int],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Backward-compatible helper returning 384-dim decoder hidden states + 20-AA log-probs."""
    emb_512, lp_20 = forward_mpnn_hollow_512(mpnn, backbone_coords, seq_str, focal_positions, device)
    return emb_512[:, 128:], lp_20


@torch.no_grad()
def extract_hollow_decoder_inputs(
    mpnn: ProteinMPNN,
    backbone_coords: np.ndarray,
    seq_str: str,
    focal_positions: List[int],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    fp16_esv: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pre-extracts exact star-graph inputs `(h_V_in [N, 128], h_ESV_in [N, 48, 384], k_mask [N, 48])`
    entering `decoder_layers[2]` at each focal site `i` under strict hollow-diagonal masking.
    """
    _, cat_neighbors_nodes, gather_nodes = _import_mpnn_utils()
    L = len(seq_str)
    X = torch.from_numpy(backbone_coords).unsqueeze(0).to(device=device, dtype=dtype)
    mask = torch.ones((1, L), device=device, dtype=dtype)
    residue_idx = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0)
    chain_encoding = torch.ones((1, L), device=device, dtype=torch.long)

    E, E_idx = mpnn.features(X, mask, residue_idx, chain_encoding)
    K = E_idx.size(-1)
    h_V_enc = torch.zeros((1, L, E.shape[-1]), device=device, dtype=dtype)
    h_E = mpnn.W_e(E)
    mask_attend_enc = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend_enc = mask.unsqueeze(-1) * mask_attend_enc
    for layer in mpnn.encoder_layers:
        h_V_enc, h_E = layer(h_V_enc, h_E, E_idx, mask, mask_attend_enc)

    S_base = torch.tensor([MPNN_ALPHA.index(a) for a in seq_str], device=device, dtype=torch.long)
    N_p = len(focal_positions)
    out_np_dtype = np.float64 if dtype == torch.float64 else np.float32
    esv_np_dtype = np.float16 if (fp16_esv and dtype != torch.float64) else out_np_dtype

    h_V_in_all = np.zeros((N_p, 128), dtype=out_np_dtype)
    h_ESV_in_all = np.zeros((N_p, 48, 384), dtype=esv_np_dtype)
    k_mask_all = np.zeros((N_p, 48), dtype=bool)

    chunk_size = 64 if L <= 300 else 32
    for start in range(0, N_p, chunk_size):
        fp = torch.tensor(focal_positions[start:start + chunk_size], device=device, dtype=torch.long)
        B = len(fp)
        b_idx = torch.arange(B, device=device)

        h_V = h_V_enc.expand(B, -1, -1).clone()
        h_E_b = h_E.expand(B, -1, -1, -1)
        E_idx_b = E_idx.expand(B, -1, -1)
        mask_b = mask.expand(B, -1)

        S_b = S_base.unsqueeze(0).expand(B, -1).clone()
        S_b[b_idx, fp] = 20

        h_S = mpnn.W_s(S_b)
        h_ES = cat_neighbors_nodes(h_S, h_E_b, E_idx_b)
        h_EX_encoder = cat_neighbors_nodes(torch.zeros_like(h_S), h_E_b, E_idx_b)
        h_EXV_encoder = cat_neighbors_nodes(h_V, h_EX_encoder, E_idx_b)

        order_mask_bw = torch.ones((B, L, L), device=device, dtype=dtype)
        order_mask_bw[b_idx, :, fp] = 0.0

        mask_attend = torch.gather(order_mask_bw, 2, E_idx_b).unsqueeze(-1)
        mask_1D = mask_b.view(B, L, 1, 1)
        mask_bw = mask_1D * mask_attend
        mask_fw = mask_1D * (1.0 - mask_attend)
        h_EXV_encoder_fw = mask_fw * h_EXV_encoder

        for l_i in range(2):
            h_ESV = cat_neighbors_nodes(h_V, h_ES, E_idx_b)
            h_ESV = mask_bw * h_ESV + h_EXV_encoder_fw
            h_V = mpnn.decoder_layers[l_i](h_V, h_ESV, mask_b)

        h_ESV_2 = cat_neighbors_nodes(h_V, h_ES, E_idx_b)
        h_ESV_2 = mask_bw * h_ESV_2 + h_EXV_encoder_fw

        focal_hV_in = h_V[b_idx, fp, :]
        focal_hESV_in = h_ESV_2[b_idx, fp, :, :]

        pad_hESV = torch.zeros((B, 48, 384), device=device, dtype=dtype)
        pad_kmask = torch.zeros((B, 48), device=device, dtype=torch.bool)
        pad_hESV[:, :K, :] = focal_hESV_in
        pad_kmask[:, :K] = True

        h_V_in_all[start:start + B] = focal_hV_in.cpu().numpy()
        h_ESV_in_all[start:start + B] = pad_hESV.cpu().numpy().astype(esv_np_dtype)
        k_mask_all[start:start + B] = pad_kmask.cpu().numpy()

    return h_V_in_all, h_ESV_in_all, k_mask_all


def compute_analytical_steric_cavity(
    pos_cb: np.ndarray,
    node_feats: np.ndarray,
    node_mask: np.ndarray,
    focal_geom: np.ndarray,
    dtype: torch.dtype = torch.float32,
) -> Tuple[np.ndarray, np.ndarray]:
    assert float(np.abs(node_feats[:, 0, :28]).max()) == 0.0, "Focal WT sidechain leak detected!"
    cl_t, cv_t = compute_analytical_steric_cavity_tensors(
        torch.from_numpy(pos_cb).to(dtype),
        torch.from_numpy(node_feats).to(dtype),
        torch.from_numpy(node_mask.astype(bool)),
        torch.from_numpy(focal_geom).to(dtype),
    )
    out_np = np.float64 if dtype == torch.float64 else np.float32
    return cl_t.numpy().astype(out_np), cv_t.numpy().astype(out_np)


@torch.no_grad()
def forward_esm2_masked_focal(
    esm_model,
    alphabet,
    seq_str: str,
    focal_positions: List[int],
    aa_tok_indices: List[int],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    batch_converter = alphabet.get_batch_converter()
    mask_idx = alphabet.mask_idx
    num_layers = esm_model.num_layers
    aa_tok_tensor = torch.tensor(aa_tok_indices, device=device, dtype=torch.long)

    out_emb = np.zeros((len(focal_positions), esm_model.embed_dim), dtype=np.float32)
    out_logp = np.zeros((len(focal_positions), 20), dtype=np.float32)

    L = len(seq_str)
    chunk_size = 64 if L <= 256 else (24 if L <= 600 else 8)

    for start in range(0, len(focal_positions), chunk_size):
        f_pos = focal_positions[start:start + chunk_size]
        B = len(f_pos)
        batch_seqs, local_tok_pos = [], []
        for k, pos in enumerate(f_pos):
            if L <= 1022:
                sub_seq, rel_p = seq_str, pos
            else:
                w_start = max(0, min(pos - 511, L - 1022))
                sub_seq, rel_p = seq_str[w_start:w_start + 1022], pos - w_start
            batch_seqs.append((f"s_{k}", sub_seq))
            local_tok_pos.append(rel_p + 1)

        _, _, toks = batch_converter(batch_seqs)
        toks = toks.to(device)
        b_idx = torch.arange(B, device=device)
        t_pos = torch.tensor(local_tok_pos, device=device, dtype=torch.long)
        toks[b_idx, t_pos] = mask_idx

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            res = esm_model(toks, repr_layers=[num_layers], return_contacts=False)
            reps = res["representations"][num_layers][b_idx, t_pos, :].float()
            logits_20 = res["logits"][b_idx, t_pos, :][:, aa_tok_tensor].float()
            logp_20 = F.log_softmax(logits_20, dim=-1)

        out_emb[start:start + B] = reps.cpu().numpy()
        out_logp[start:start + B] = logp_20.cpu().numpy()

    return out_emb, out_logp


def extract_protein_site_features(
    pdb_path: str,
    chain_id: str,
    focal_positions: List[int],
    esm_model,
    alphabet,
    aa_tok_indices: List[int],
    mpnns: Dict[str, ProteinMPNN],
    device: torch.device,
    fp16_esv: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict]:
    """Extract focal-masked multimodal feature dictionary for `focal_positions` on one PDB chain."""
    prot_geom = parse_protein_geometry(pdb_path, chain_id)
    seq_str = prot_geom["seq"]
    bb = prot_geom["backbone_coords"].astype(np.float32)

    e_emb, e_lp = forward_esm2_masked_focal(esm_model, alphabet, seq_str, focal_positions, aa_tok_indices, device)
    per_scale_lp = []
    emb_002, emb_020, emb_030 = None, None, None
    for sc in MPNN_SCALES:
        emb, lp = forward_mpnn_hollow_512(mpnns[sc], bb, seq_str, focal_positions, device)
        per_scale_lp.append(lp)
        if sc == "002":
            emb_002 = emb
        elif sc == "020":
            emb_020 = emb
        elif sc == "030":
            emb_030 = emb
    ms_logp = np.stack(per_scale_lp, axis=1)  # [N, 4, 20]
    h_V_in, h_ESV_in, k_mask = extract_hollow_decoder_inputs(
        mpnns["020"], bb, seq_str, focal_positions, device, fp16_esv=fp16_esv
    )

    subs = [extract_site_subgraph(prot_geom, pos, max_nodes=32, cutoff=12.0) for pos in focal_positions]
    pos_cb = np.stack([s["pos_cb"] for s in subs], axis=0)
    node_feats = np.stack([s["node_feats"] for s in subs], axis=0)
    node_mask = np.stack([s["node_mask"] for s in subs], axis=0)
    focal_geom = np.stack([s["focal_geom"] for s in subs], axis=0)
    clash_e, cavity_e = compute_analytical_steric_cavity(pos_cb, node_feats, node_mask, focal_geom)

    feats = {
        "evol_emb": e_emb.astype(np.float32),
        "evol_logp": e_lp.astype(np.float32),
        "focal_geom": focal_geom.astype(np.float32),
        "ms_logp": ms_logp.astype(np.float32),
        "emb_002": emb_002.astype(np.float32),
        "emb_020": emb_020.astype(np.float32),
        "emb_030": emb_030.astype(np.float32),
        "clash_e": clash_e.astype(np.float32),
        "cavity_e": cavity_e.astype(np.float32),
        "h_V_in": h_V_in.astype(np.float32),
        "h_ESV_in": h_ESV_in,
        "k_mask": k_mask,
    }
    return feats, prot_geom


def resolve_mpnn_weights_dir(explicit_dir: str = "") -> Path:
    """Resolve directory containing official ProteinMPNN v_48_{002,010,020,030}.pt weights."""
    if explicit_dir:
        return Path(explicit_dir)
    for cand in (
        BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights",
        BASE_DIR / "vanilla_model_weights",
    ):
        if cand.exists():
            return cand
    return BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights"


def worker_process(
    rank: int,
    gpu_id: int,
    prot_tasks: List[Tuple[str, str, List[int]]],
    out_shard_path: str,
    mpnn_weights_dir: str = "",
):
    torch.serialization.add_safe_globals([argparse.Namespace])
    import esm

    use_cuda = (gpu_id >= 0) and torch.cuda.is_available()
    device = torch.device(f"cuda:{gpu_id}" if use_cuda else "cpu")
    t0 = time.time()

    esm_ckpt = Path(os.environ.get("ESM2_3B_CKPT", Path(torch.hub.get_dir()) / "checkpoints" / "esm2_t36_3B_UR50D.pt"))
    if esm_ckpt.exists():
        esm_model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(esm_ckpt))
    else:
        esm_model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
    esm_dtype = torch.bfloat16 if use_cuda else torch.float32
    esm_model = esm_model.eval().to(device=device, dtype=esm_dtype)
    aa_tok_indices = [alphabet.get_idx(a) for a in AA_ALPHABET]

    w_dir = resolve_mpnn_weights_dir(mpnn_weights_dir)
    mpnns = load_multiscale_mpnns(w_dir, device)

    site_keys: List[str] = []
    acc: Dict[str, List[np.ndarray]] = {}

    for p_idx, (pdb_path, chain_id, pos_list) in enumerate(prot_tasks):
        pos_sorted = sorted(set(pos_list))
        feats, _ = extract_protein_site_features(
            pdb_path, chain_id, pos_sorted, esm_model, alphabet, aa_tok_indices, mpnns, device, fp16_esv=True
        )
        for pos in pos_sorted:
            site_keys.append(f"{pdb_path}|{chain_id}|{pos}")
        for k, v in feats.items():
            acc.setdefault(k, []).append(v)

        if (p_idx + 1) % 40 == 0 or (p_idx + 1) == len(prot_tasks):
            print(f"[Worker {rank} GPU {gpu_id}] {p_idx+1}/{len(prot_tasks)} chains ({len(site_keys)} sites) in {time.time()-t0:.1f}s")

    merged = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
    np.savez(out_shard_path, **merged)
    Path(out_shard_path + ".keys.json").write_text(json.dumps(site_keys))


def main():
    parser = argparse.ArgumentParser(description="Extract focal-masked ESM-2 + multi-scale ProteinMPNN site features.")
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (or -1 for CPU).")
    parser.add_argument(
        "--mpnn_weights_dir",
        type=str,
        default="",
        help="Directory containing ProteinMPNN v_48_{002,010,020,030}.pt (defaults to data/ThermoMPNN/vanilla_model_weights or ./vanilla_model_weights).",
    )
    args = parser.parse_args()

    proc_dir = BASE_DIR / "data" / "processed"
    feat_dir = BASE_DIR / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    tables = ["mega_train", "mega_val", "mega_test", "s669", "s669_inv", "ssym_dir", "ssym_inv", "fireprot_hf", "tp53"]
    prot_to_positions: Dict[Tuple[str, str], set] = {}
    for t in tables:
        pq_path = proc_dir / f"{t}.parquet"
        if not pq_path.exists():
            continue
        df = pd.read_parquet(pq_path)
        for pdb_p, ch, pos, seq in df[["pdb_path", "chain", "pos_idx", "seq"]].itertuples(index=False):
            key = (str(pdb_p), str(ch))
            prot_to_positions.setdefault(key, set())
            if t == "tp53":
                prot_to_positions[key].update(range(len(seq)))
            else:
                prot_to_positions[key].add(int(pos))

    all_tasks = [(k[0], k[1], sorted(v)) for k, v in sorted(prot_to_positions.items())]
    all_tasks.sort(key=lambda x: len(x[2]), reverse=True)
    gpu_list = [int(g) for g in args.gpus.split(",")]
    n_workers = len(gpu_list)
    shards: List[List[Tuple[str, str, List[int]]]] = [[] for _ in range(n_workers)]
    loads = [0] * n_workers
    for task in all_tasks:
        w = int(np.argmin(loads))
        shards[w].append(task)
        loads[w] += len(task[2])

    ctx = mp.get_context("spawn")
    procs, shard_paths = [], []
    for r, gpu_id in enumerate(gpu_list):
        sp = str(feat_dir / f"shard_{r}.npz")
        shard_paths.append(sp)
        p = ctx.Process(target=worker_process, args=(r, gpu_id, shards[r], sp, args.mpnn_weights_dir))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed with exit code {p.exitcode}")

    merged_keys: List[str] = []
    by_field: Dict[str, List[np.ndarray]] = {}
    for sp in shard_paths:
        merged_keys.extend(json.loads(Path(sp + ".keys.json").read_text()))
        d = np.load(sp)
        for f in d.files:
            by_field.setdefault(f, []).append(d[f])

    np.savez(feat_dir / "all_sites_features.npz", **{f: np.concatenate(a, axis=0) for f, a in by_field.items()})
    (feat_dir / "site_keys.json").write_text(json.dumps(merged_keys))
    print(f"Saved {len(merged_keys)} sites to features/all_sites_features.npz")


if __name__ == "__main__":
    main()
