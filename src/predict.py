"""
End-to-end conservative ΔΔG inference & site-saturation mutagenesis (SSM) CLI for ThermoState.

Predicts folding stability changes (ΔΔG = G_MT - G_WT, kcal/mol; ΔΔG > 0 destabilizing,
ΔΔG < 0 stabilizing) by applying zero-parameter Helmholtz-Hodge conservative 20-state Gibbs
potential projection to the 5-fold ThermoState pairwise transition ensemble by default.
Pass `--raw` only when explicitly inspecting unprojected pairwise edge estimates (`M_ij`).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(BASE_DIR / "src"))
sys.path.insert(0, str(BASE_DIR / "data" / "ThermoMPNN"))
for _fallback_dir in (
    BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights",
    BASE_DIR / "vanilla_model_weights",
):
    if str(_fallback_dir) not in sys.path:
        sys.path.append(str(_fallback_dir))
for _idx, _arg in enumerate(sys.argv[1:], start=1):
    if _arg == "--mpnn_weights_dir" and _idx + 1 < len(sys.argv):
        _custom_dir = str(Path(sys.argv[_idx + 1]))
        if _custom_dir not in sys.path:
            sys.path.append(_custom_dir)
    elif _arg.startswith("--mpnn_weights_dir="):
        _custom_dir = str(Path(_arg.split("=", 1)[1]))
        if _custom_dir not in sys.path:
            sys.path.append(_custom_dir)

from extract_features import extract_protein_site_features, load_multiscale_mpnns
from geometry_utils import AA_ALPHABET, AA_TO_IDX, parse_protein_geometry
from thermostate_model import ThermoStateNet


def load_thermostate_models(ckpt_arg: str, mpnn_weights_dir: Path, device: torch.device, variant: str = "full") -> List[ThermoStateNet]:
    p = Path(ckpt_arg)
    if p.is_dir():
        ckpt_paths = (
            sorted(p.glob("thermostate_fold*.pt"))
            or sorted(p.glob("full_fold*.pt"))
            or sorted(p.glob("*.pt"))
        )
    else:
        ckpt_paths = [Path(x.strip()) for x in ckpt_arg.split(",") if x.strip()]

    if not ckpt_paths:
        raise FileNotFoundError(f"No ThermoState checkpoint (.pt) found at: {ckpt_arg}")

    mpnn_020 = mpnn_weights_dir / "v_48_020.pt"
    models: List[ThermoStateNet] = []
    for cp in ckpt_paths:
        raw_sd = torch.load(str(cp), map_location="cpu", weights_only=True)
        sd = {k.replace("core.", "", 1): v for k, v in raw_sd.items()} if any(k.startswith("core.") for k in raw_sd) else raw_sd
        m = ThermoStateNet(mpnn_ckpt_path=mpnn_020 if mpnn_020.exists() else None, variant=variant).to(device)
        m.load_state_dict(sd, strict=True)
        m.set_mpnn_trainable(False)
        if hasattr(m, "mpnn_adapter"):
            m.mpnn_adapter.is_active_ft = True
        m.eval()
        models.append(m)
    return models


def parse_mutations(mut_str: str, res_ids: List[str], seq: str) -> Tuple[List[int], List[Tuple[int, str, str]]]:
    res_to_pos = {rid: idx for idx, rid in enumerate(res_ids)}
    if not mut_str.strip():
        focal_pos = list(range(len(seq)))
        queries = [
            (pos, seq[pos], mt_aa)
            for pos in focal_pos
            for mt_aa in AA_ALPHABET
            if mt_aa != seq[pos]
        ]
        return focal_pos, queries

    focal_set = set()
    queries: List[Tuple[int, str, str]] = []
    for tok in mut_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        wt_aa, rid, mt_aa = tok[0].upper(), tok[1:-1].strip(), tok[-1].upper()
        if rid not in res_to_pos:
            raise KeyError(f"Residue '{rid}' (from '{tok}') not found in resolved chain residues.")
        pos = res_to_pos[rid]
        if seq[pos] != wt_aa:
            raise ValueError(f"Wild-type mismatch at {rid}: PDB has '{seq[pos]}', got '{wt_aa}' in '{tok}'.")
        if mt_aa not in AA_TO_IDX:
            raise ValueError(f"Invalid mutant amino acid '{mt_aa}' in '{tok}'.")
        focal_set.add(pos)
        queries.append((pos, wt_aa, mt_aa))
    return sorted(focal_set), queries


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Predict conservative ΔΔG with ThermoState from a PDB structure.")
    parser.add_argument("--pdb", type=str, required=True, help="Path to input PDB structure.")
    parser.add_argument("--chain", type=str, default="A", help="Target chain ID (default: A).")
    parser.add_argument(
        "--mutations",
        type=str,
        default="",
        help="Comma-separated mutations using PDB numbering (e.g., R273H,Y220C). Omit for full SSM scan.",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=str(BASE_DIR / "checkpoints"),
        help="Path to a ThermoState .pt checkpoint or directory of 5-fold ensemble checkpoints.",
    )
    default_mpnn_dir = (
        BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights"
        if (BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights").exists()
        else (BASE_DIR / "vanilla_model_weights" if (BASE_DIR / "vanilla_model_weights").exists() else BASE_DIR / "data" / "ThermoMPNN" / "vanilla_model_weights")
    )
    parser.add_argument(
        "--mpnn_weights_dir",
        type=str,
        default=str(default_mpnn_dir),
        help="Directory containing official ProteinMPNN v_48_{002,010,020,030}.pt weights.",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="If set, report unprojected pairwise transition M_ij as ddG_pred instead of Helmholtz-Hodge projected G_j - G_i.",
    )
    parser.add_argument("--out", type=str, default="predictions.csv", help="Output CSV file path.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.serialization.add_safe_globals([argparse.Namespace])
    import esm

    device = torch.device(args.device)
    geom_init = parse_protein_geometry(args.pdb, args.chain)
    focal_positions, queries = parse_mutations(args.mutations, geom_init["res_ids"], geom_init["seq"])
    pos_to_row = {pos: i for i, pos in enumerate(focal_positions)}

    esm_ckpt = Path(os.environ.get("ESM2_3B_CKPT", Path(torch.hub.get_dir()) / "checkpoints" / "esm2_t36_3B_UR50D.pt"))
    if esm_ckpt.exists():
        esm_model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(esm_ckpt))
    else:
        esm_model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
    esm_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    esm_model = esm_model.eval().to(device=device, dtype=esm_dtype)
    aa_tok_indices = [alphabet.get_idx(a) for a in AA_ALPHABET]

    mpnn_dir = Path(args.mpnn_weights_dir)
    if str(mpnn_dir) not in sys.path:
        sys.path.append(str(mpnn_dir))
    mpnns = load_multiscale_mpnns(mpnn_dir, device)
    models = load_thermostate_models(args.ckpt, mpnn_dir, device)

    feats, geom = extract_protein_site_features(
        args.pdb, args.chain, focal_positions, esm_model, alphabet, aa_tok_indices, mpnns, device, fp16_esv=False
    )
    batch = {
        k: torch.from_numpy(v).to(device=device, dtype=torch.bool if v.dtype == bool else torch.float32)
        for k, v in feats.items()
    }

    g_list, raw_list, curl_list, strain_list, frust_list, gate_list, kl_list = [], [], [], [], [], [], []
    for m in models:
        g_tot, diag = m.forward_potentials(batch, return_diagnostics=True)
        g_list.append(g_tot)
        raw_list.append(diag["raw_M"])
        curl_list.append(diag["curl_M"])
        strain_list.append(diag["u_strain"])
        frust_list.append(diag["u_frust"])
        gate_list.append(diag["aa_evol_gate"])
        kl_list.append(diag["kl_evol_struct"])

    g_mean = torch.stack(g_list, dim=0).mean(0).cpu().numpy()
    raw_mean = torch.stack(raw_list, dim=0).mean(0).cpu().numpy()
    curl_mean = torch.stack(curl_list, dim=0).mean(0).cpu().numpy()
    u_strain = torch.stack(strain_list, dim=0).mean(0).cpu().numpy()
    u_frust = torch.stack(frust_list, dim=0).mean(0).cpu().numpy()
    alpha_gate = torch.stack(gate_list, dim=0).mean(0).cpu().numpy()
    kl_div = torch.stack(kl_list, dim=0).mean(0).cpu().numpy()

    rows = []
    for pos, wt_aa, mt_aa in queries:
        r_i = pos_to_row[pos]
        wi, mi = AA_TO_IDX[wt_aa], AA_TO_IDX[mt_aa]
        rid = geom["res_ids"][pos]
        ddg_cons = float(g_mean[r_i, mi] - g_mean[r_i, wi])
        ddg_raw = float(raw_mean[r_i, wi, mi])
        rows.append({
            "mutation": f"{wt_aa}{rid}{mt_aa}",
            "chain": args.chain,
            "res_id": rid,
            "wt_aa": wt_aa,
            "mt_aa": mt_aa,
            "ddG_pred": ddg_raw if args.raw else ddg_cons,
            "ddG_conservative": ddg_cons,
            "ddG_raw_pairwise": ddg_raw,
            "ddG_curl_residual": float(curl_mean[r_i, wi, mi]),
            "G_wt": float(g_mean[r_i, wi]),
            "G_mt": float(g_mean[r_i, mi]),
            "dU_strain": float(u_strain[r_i, mi] - u_strain[r_i, wi]),
            "dU_frust": float(u_frust[r_i, mi] - u_frust[r_i, wi]),
            "alpha_wt": float(alpha_gate[r_i, wi]),
            "alpha_mt": float(alpha_gate[r_i, mi]),
            "D_KL_site": float(kl_div[r_i]),
        })

    out_df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"Saved {len(out_df)} predictions ({'raw pairwise' if args.raw else 'Helmholtz-Hodge conservative'}) to {args.out}")


if __name__ == "__main__":
    main()
