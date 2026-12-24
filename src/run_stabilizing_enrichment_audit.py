"""
Comprehensive Top-5% / Top-10% Stabilizing-Mutation Discovery & Enrichment Audit
(`R3-M7-S1` & `R1-M2-S2`).

Evaluates stabilizing-mutation prioritization across five held-out / blind benchmarks:
  1. FireProt-HF (`N = 1,696`, `K = 70` wild-type proteins; plus Functional & High-D_KL strata)
  2. Blind S669 (`N = 669`, WT direct, `K = 94` wild-type proteins)
  3. Paired-Crystal Ssym (`N = 342`, WT direct, `K = 15` wild-type proteins)
  4. Human TP53 Core Domain (`N = 42`, `K = 1` wild-type protein `2OCJ_A`)
  5. Held-Out Mega-Scale Test (`N = 28,172`, `K = 28` wild-type scaffolds)

Thermodynamic Folding Sign Convention:
  - `ddG = dG_folding(MT) - dG_folding(WT) < 0` denotes STABILIZING mutations.
  - Every comparator prediction vector is explicitly audited and sign-oriented so that more
    negative predicted scores (`pred_folding < 0`, or equivalently higher `s_stab = -pred_folding`)
    denote stronger predicted stabilization.

Experimental Stabilization Thresholds:
  - `strict_le_neg0p5`:      `ddG_exp <= -0.50 kcal/mol`
  - `very_strict_le_neg1p0`: `ddG_exp <= -1.00 kcal/mol` (sensitivity check)
  - `any_lt_0p0`:            `ddG_exp <   0.00 kcal/mol`

Ranking Protocols & Statistical Inference:
  - Global Pool Ranking (across all valid variants in each benchmark)
  - Per-Protein Ranking (averaged across proteins with `>= 10` measured variants and
    `>= 1` true stabilizing variant at the evaluated threshold)
  - Metrics:
      1. `Precision@Top-5%` and `Precision@Top-10%` (vs. random `BaseRate`)
      2. `Enrichment Factor EF@5%` and `EF@10%` (`Precision@Top-p% / BaseRate`)
      3. `Mean Experimental ddG` (`<ddG_exp>` in kcal/mol) of Top-5% and Top-10% selected
         variants, plus Per-Protein Top-1 & Top-3 hit rates and `<ddG_exp>`
      4. Stabilizing-class `AUROC` and `AUPRC` (`average_precision_score`, plus `AUPRC / BaseRate`)
  - Confidence Intervals:
      2,000-replicate wild-type protein-cluster bootstrap 95% CIs (`seed = 2027`) for both
      individual method metrics and paired `ThermoState - Comparator` differences (using
      2,000-replicate variant-level bootstrap on single-scaffold `TP53`, `K = 1`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pickle
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
RES_DIR = BASE_DIR / "results"


def _read_proc_table(proc_dir: Path, stem: str) -> pd.DataFrame:
    csv_p = proc_dir / f"{stem}.csv"
    if csv_p.exists():
        return pd.read_csv(csv_p)
    pq_p = proc_dir / f"{stem}.parquet"
    if pq_p.exists():
        return pd.read_parquet(pq_p)
    raise FileNotFoundError(f"Neither {csv_p} nor {pq_p} found.")


def average_precision_score(y_true, y_score):
    from sklearn.metrics import average_precision_score as _aps
    return _aps(y_true, y_score)


def roc_auc_score(y_true, y_score):
    from sklearn.metrics import roc_auc_score as _ras
    return _ras(y_true, y_score)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA20)}

THRESHOLDS: List[Tuple[str, str, float, bool]] = [
    ("strict_le_neg0p5", "ddG_exp <= -0.50 kcal/mol", -0.50, True),
    ("very_strict_le_neg1p0", "ddG_exp <= -1.00 kcal/mol", -1.00, True),
    ("any_lt_0p0", "ddG_exp < 0.00 kcal/mol", 0.00, False),
]


def make_stabilizing_mask(y_true: np.ndarray, cutoff: float, inclusive: bool) -> np.ndarray:
    if inclusive:
        return y_true <= cutoff
    return y_true < cutoff


# ==================== EXACT TIE-AWARE RANKING & CLUSTER BOOTSTRAP ENGINE ====================


def _comb_ratio_zero_hits(n_tie: float, n_pos_tie: float, rem: float) -> float:
    """
    Exact hypergeometric probability that `rem` uniform draws without replacement from a
    boundary tie group of size `n_tie` containing `n_pos_tie` positives yield ZERO positives.
    Works for integer counts in per-protein Top-3 Any-Hit calculations.
    """
    nt = int(round(n_tie))
    np_t = int(round(n_pos_tie))
    r = int(round(rem))
    if r <= 0 or np_t <= 0:
        return 1.0
    if nt - np_t < r:
        return 0.0
    prob_zero = 1.0
    for j in range(r):
        prob_zero *= float(nt - np_t - j) / float(nt - j)
    return prob_zero


class VectorizedEnrichmentEngine:
    """
    Exact tie-aware Global Pool enrichment, AUROC, AUPRC, and `<ddG_exp>` evaluator across
    `B` simultaneous protein-cluster (or variant-level) bootstrap weight vectors `W [B, K]`.

    Collapsing identical `pred_folding` values once into `G` ascending tie groups (`g = 0` most
    stabilizing) yields O(G * B) vectorized matrix evaluations that match expanded-array
    `sklearn.metrics.roc_auc_score`, `sklearn.metrics.average_precision_score`, and exact
    analytical tie-averaged `Top-k` selection to machine precision (`< 1e-13`).
    """

    def __init__(self, y_true: np.ndarray, pred_folding: np.ndarray, cluster_inv: np.ndarray, n_clusters: int):
        y_arr = np.asarray(y_true, dtype=np.float64)
        p_arr = np.asarray(pred_folding, dtype=np.float64)
        c_arr = np.asarray(cluster_inv, dtype=np.int64)
        assert len(y_arr) == len(p_arr) == len(c_arr)

        order = np.argsort(p_arr, kind="mergesort")
        p_sorted = p_arr[order]
        y_sorted = y_arr[order]
        c_sorted = c_arr[order]

        if len(p_sorted) == 0:
            raise ValueError("Empty array passed to VectorizedEnrichmentEngine")

        is_new = np.empty(len(p_sorted), dtype=bool)
        is_new[0] = True
        is_new[1:] = p_sorted[1:] != p_sorted[:-1]
        g_id = np.cumsum(is_new) - 1
        n_groups = int(g_id[-1]) + 1

        self.n_groups = n_groups
        self.n_clusters = n_clusters

        self.c_tot = np.zeros((n_groups, n_clusters), dtype=np.float64)
        np.add.at(self.c_tot, (g_id, c_sorted), 1.0)

        self.c_ddg = np.zeros((n_groups, n_clusters), dtype=np.float64)
        np.add.at(self.c_ddg, (g_id, c_sorted), y_sorted)

        self._pos_cache: Dict[Tuple[float, bool], np.ndarray] = {}
        self._y_sorted = y_sorted
        self._g_id = g_id

    def _get_c_pos(self, cutoff: float, inclusive: bool, c_sorted: Optional[np.ndarray] = None) -> np.ndarray:
        key = (cutoff, inclusive)
        if key not in self._pos_cache:
            raise KeyError(key)
        return self._pos_cache[key]

    def register_threshold(self, y_true: np.ndarray, pred_folding: np.ndarray, cluster_inv: np.ndarray, cutoff: float, inclusive: bool) -> None:
        key = (cutoff, inclusive)
        if key in self._pos_cache:
            return
        p_arr = np.asarray(pred_folding, dtype=np.float64)
        order = np.argsort(p_arr, kind="mergesort")
        pos_sorted = make_stabilizing_mask(np.asarray(y_true, dtype=np.float64)[order], cutoff, inclusive).astype(np.float64)
        c_sorted = np.asarray(cluster_inv, dtype=np.int64)[order]
        c_pos = np.zeros((self.n_groups, self.n_clusters), dtype=np.float64)
        np.add.at(c_pos, (self._g_id, c_sorted), pos_sorted)
        self._pos_cache[key] = c_pos

    def evaluate_weights(self, weights_bk: np.ndarray, cutoff: float, inclusive: bool) -> Dict[str, np.ndarray]:
        """
        Evaluate exact enrichment metrics for `B` weight vectors `weights_bk` of shape `[B, K]`.
        Returns 1D float64 arrays of length `B` for every metric (NaN where undefined).
        """
        W = np.asarray(weights_bk, dtype=np.float64)  # [B, K]
        B = W.shape[0]
        c_pos = self._pos_cache[(cutoff, inclusive)]

        w_tot = self.c_tot @ W.T  # [G, B]
        w_pos = c_pos @ W.T       # [G, B]
        w_ddg = self.c_ddg @ W.T  # [G, B]
        w_neg = w_tot - w_pos

        cum_tot = np.cumsum(w_tot, axis=0)
        cum_pos = np.cumsum(w_pos, axis=0)
        cum_ddg = np.cumsum(w_ddg, axis=0)
        cum_neg = np.cumsum(w_neg, axis=0)

        n_tot = cum_tot[-1]  # [B]
        n_pos = cum_pos[-1]  # [B]
        n_neg = cum_neg[-1]  # [B]

        base_rate = np.where(n_tot > 0, n_pos / np.maximum(n_tot, 1.0), np.nan)
        mean_ddg_all = np.where(n_tot > 0, cum_ddg[-1] / np.maximum(n_tot, 1.0), np.nan)

        # AUROC via exact midrank Mann-Whitney U
        neg_below = n_neg[None, :] - cum_neg
        u_num = np.sum(w_pos * (neg_below + 0.5 * w_neg), axis=0)
        denom_auc = n_pos * n_neg
        auroc = np.where(denom_auc > 0, u_num / np.maximum(denom_auc, 1.0), np.nan)

        # AUPRC via exact scikit-learn step-wise average_precision_score
        prec_at_g = np.where(cum_tot > 0, cum_pos / np.maximum(cum_tot, 1.0), 0.0)
        ap_num = np.sum(w_pos * prec_at_g, axis=0)
        auprc = np.where(n_pos > 0, ap_num / np.maximum(n_pos, 1.0), np.nan)
        auprc_fold = np.where((n_pos > 0) & (base_rate > 0), auprc / np.maximum(base_rate, 1e-15), np.nan)

        out: Dict[str, np.ndarray] = {
            "n_total": n_tot,
            "n_pos": n_pos,
            "base_rate": base_rate,
            "mean_ddg_all": mean_ddg_all,
            "auroc": auroc,
            "auprc": auprc,
            "auprc_fold": auprc_fold,
        }

        prev_tot = cum_tot - w_tot
        prev_pos = cum_pos - w_pos
        prev_ddg = cum_ddg - w_ddg
        col_idx = np.arange(B)

        for tag, frac_p in (("5pct", 0.05), ("10pct", 0.10)):
            k_sel = np.maximum(1.0, np.rint(frac_p * n_tot))
            k_sel = np.minimum(k_sel, n_tot)
            # First tie-group g where cum_tot[g, b] >= k_sel[b]
            mask_ge = cum_tot >= k_sel[None, :]
            g_star = np.argmax(mask_ge, axis=0)

            wt_g = w_tot[g_star, col_idx]
            rem = k_sel - prev_tot[g_star, col_idx]
            frac = np.where(wt_g > 0, rem / np.maximum(wt_g, 1.0), 0.0)

            hits_k = prev_pos[g_star, col_idx] + frac * w_pos[g_star, col_idx]
            ddg_k = prev_ddg[g_star, col_idx] + frac * w_ddg[g_star, col_idx]

            prec_k = np.where(k_sel > 0, hits_k / np.maximum(k_sel, 1.0), np.nan)
            ef_k = np.where((k_sel > 0) & (base_rate > 0), prec_k / np.maximum(base_rate, 1e-15), np.nan)
            mddg_k = np.where(k_sel > 0, ddg_k / np.maximum(k_sel, 1.0), np.nan)

            out[f"k_{tag}"] = k_sel
            out[f"hits_{tag}"] = hits_k
            out[f"precision_{tag}"] = prec_k
            out[f"ef_{tag}"] = ef_k
            out[f"mean_ddg_{tag}"] = mddg_k

        return out


def verify_vectorized_enrichment_engine() -> None:
    """Self-test asserting `< 1e-13` parity against expanded-array scikit-learn & tie-averaged Top-k."""
    rng = np.random.default_rng(12345)
    n_test, k_test = 180, 12
    y_t = rng.normal(0.5, 1.2, size=n_test)
    # Deliberately inject exact ties in predictions
    p_t = np.round(rng.normal(0.4, 0.9, size=n_test), 1)
    c_inv = rng.integers(0, k_test, size=n_test)

    eng = VectorizedEnrichmentEngine(y_t, p_t, c_inv, k_test)
    eng.register_threshold(y_t, p_t, c_inv, -0.50, True)

    W = np.zeros((15, k_test), dtype=np.float64)
    W[0, :] = 1.0
    for b in range(1, 15):
        picks = rng.integers(0, k_test, size=k_test)
        for c in picks:
            W[b, c] += 1.0

    res = eng.evaluate_weights(W, -0.50, True)
    c_to_idx = [np.where(c_inv == c)[0] for c in range(k_test)]

    for b in range(15):
        idx_exp = np.concatenate([np.tile(c_to_idx[c], int(W[b, c])) for c in range(k_test) if W[b, c] > 0])
        yb = y_t[idx_exp]
        pb = p_t[idx_exp]
        zb = (yb <= -0.50).astype(int)
        if 0 < zb.sum() < len(zb):
            auc_ref = float(roc_auc_score(zb, -pb))
            ap_ref = float(average_precision_score(zb, -pb))
            assert abs(res["auroc"][b] - auc_ref) < 1e-13, f"AUROC mismatch: {res['auroc'][b]} vs {auc_ref}"
            assert abs(res["auprc"][b] - ap_ref) < 1e-13, f"AUPRC mismatch: {res['auprc'][b]} vs {ap_ref}"

        # Reference tie-averaged Top-5% & Top-10%
        for tag, fp in (("5pct", 0.05), ("10pct", 0.10)):
            k_b = max(1, int(round(fp * len(yb))))
            ps = np.sort(pb)
            tau = ps[k_b - 1]
            lt = pb < tau
            eq = pb == tau
            rem = k_b - int(lt.sum())
            w_item = lt.astype(np.float64) + eq.astype(np.float64) * (float(rem) / float(eq.sum()))
            prec_ref = float(np.sum(w_item * zb) / k_b)
            ddg_ref = float(np.sum(w_item * yb) / k_b)
            assert abs(res[f"precision_{tag}"][b] - prec_ref) < 1e-13
            assert abs(res[f"mean_ddg_{tag}"][b] - ddg_ref) < 1e-13


def compute_single_protein_metrics(
    y_p: np.ndarray,
    pred_p: np.ndarray,
    cutoff: float,
    inclusive: bool,
) -> Dict[str, float]:
    """Exact tie-aware per-protein stabilizing discovery metrics for a single protein (`n_p >= 10`)."""
    n_p = len(y_p)
    pos_mask = make_stabilizing_mask(y_p, cutoff, inclusive).astype(np.float64)
    n_pos = float(np.sum(pos_mask))
    base_rate = n_pos / float(n_p)

    ps = np.sort(pred_p)

    def _topk_stats(k_sel: int) -> Tuple[float, float, float]:
        k_use = min(max(1, k_sel), n_p)
        tau = ps[k_use - 1]
        lt = pred_p < tau
        eq = pred_p == tau
        n_lt = int(np.sum(lt))
        n_eq = int(np.sum(eq))
        rem = k_use - n_lt
        w_item = lt.astype(np.float64) + eq.astype(np.float64) * (float(rem) / float(n_eq))
        hits = float(np.sum(w_item * pos_mask))
        prec = hits / float(k_use)
        mddg = float(np.sum(w_item * y_p) / float(k_use))
        if np.sum(pos_mask[lt]) > 0:
            any_hit = 1.0
        else:
            pos_eq = float(np.sum(pos_mask[eq]))
            any_hit = 1.0 - _comb_ratio_zero_hits(float(n_eq), pos_eq, float(rem))
        return prec, mddg, any_hit

    k5 = max(1, int(round(0.05 * n_p)))
    k10 = max(1, int(round(0.10 * n_p)))
    prec5, ddg5, _ = _topk_stats(k5)
    prec10, ddg10, _ = _topk_stats(k10)
    prec1, ddg1, any1 = _topk_stats(1)
    prec3, ddg3, any3 = _topk_stats(min(3, n_p))

    if 0 < int(round(n_pos)) < n_p:
        auroc = float(roc_auc_score(pos_mask.astype(int), -pred_p))
        auprc = float(average_precision_score(pos_mask.astype(int), -pred_p))
    else:
        auroc = float("nan")
        auprc = float("nan")
    if int(round(n_pos)) == n_p:
        auprc = 1.0

    return {
        "n_variants": float(n_p),
        "n_pos": n_pos,
        "base_rate": base_rate,
        "precision_5pct": prec5,
        "ef_5pct": prec5 / base_rate if base_rate > 0 else float("nan"),
        "mean_ddg_5pct": ddg5,
        "precision_10pct": prec10,
        "ef_10pct": prec10 / base_rate if base_rate > 0 else float("nan"),
        "mean_ddg_10pct": ddg10,
        "top1_hit_rate": any1,
        "top1_mean_ddg": ddg1,
        "top3_any_hit_rate": any3,
        "top3_precision": prec3,
        "top3_mean_ddg": ddg3,
        "auroc": auroc,
        "auprc": auprc,
        "auprc_fold": (auprc / base_rate) if (base_rate > 0 and math.isfinite(auprc)) else float("nan"),
    }


def ci95_summary(point: float, boot_samples: np.ndarray, digits: int = 4) -> Dict[str, Any]:
    valid = boot_samples[np.isfinite(boot_samples)]
    if not math.isfinite(point):
        return {"point": None, "ci95_low": None, "ci95_high": None, "n_boot_valid": int(len(valid))}
    if len(valid) == 0:
        return {"point": round(float(point), digits), "ci95_low": None, "ci95_high": None, "n_boot_valid": 0}
    return {
        "point": round(float(point), digits),
        "ci95_low": round(float(np.percentile(valid, 2.5)), digits),
        "ci95_high": round(float(np.percentile(valid, 97.5)), digits),
        "n_boot_valid": int(len(valid)),
    }


# ==================== OPTIONAL H100 SUPPLEMENTAL BASELINE EXTRACTION ====================


def write_clean_1toL_pdb(pdb_path: str, chain_id: str, out_pdb: Path) -> str:
    """Write clean 1..L single-chain heavy-atom PDB on Chain A matching ThermoState canonical residues."""
    from Bio.Data.IUPACData import protein_letters_1to3
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1

    aa1_to_3 = {k.upper(): v.upper() for k, v in protein_letters_1to3.items()}
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("p", pdb_path)
    model = next(struct.get_models())
    if chain_id in model:
        target_chain = model[chain_id]
    else:
        target_chain = None
        for ch in model:
            if ch.id.upper() == chain_id.upper():
                target_chain = ch
                break
        if target_chain is None:
            target_chain = list(model.get_chains())[0]

    lines: List[str] = []
    serial = 1
    rnum = 0
    seq_chars: List[str] = []
    for res in target_chain:
        het = res.id[0]
        rname = res.resname.strip()
        if het != " " and rname != "MSE":
            continue
        if "CA" not in res:
            continue
        aa = "M" if rname == "MSE" else seq1(rname, custom_map={"MSE": "M"})
        if aa not in AA_TO_IDX:
            continue
        rnum += 1
        seq_chars.append(aa)
        out_rname = "MET" if rname == "MSE" else aa1_to_3.get(aa, rname)
        seen = set()
        for atom in res:
            if atom.is_disordered():
                atom = atom.disordered_get()
            aname = atom.get_name().strip()
            elem = (atom.element or aname[0]).strip().upper()
            if elem in ("H", "D"):
                continue
            if rname == "MSE" and aname == "SE":
                aname, elem = "SD", "S"
            if aname in seen:
                continue
            seen.add(aname)
            x, y, z = atom.coord
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:4s}"
            lines.append(
                f"ATOM  {serial:5d} {aname_fmt} {out_rname:>3s} A{rnum:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}\n"
            )
            serial += 1
    lines.append("TER\nEND\n")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("".join(lines))
    return "".join(seq_chars)


def _rasp_env_worker_top(args: Tuple[str, str, List[int], str]) -> Tuple[Tuple[str, str], Dict[int, np.ndarray]]:
    """Top-level worker extracting 9 A protonated atomic microenvironments for official RaSP."""
    pdb_path, chain_id, needed_pos, rasp_src_dir = args
    if rasp_src_dir not in sys.path:
        sys.path.insert(0, rasp_src_dir)
    p_scripts = str(Path(rasp_src_dir) / "pdb_parser_scripts")
    if p_scripts not in sys.path:
        sys.path.insert(0, p_scripts)

    import grid
    import openmm.unit as unit
    import pdbfixer

    atom_type_map = {"C": 0, "N": 1, "O": 2, "H": 3, "S": 4, "P": 5}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".pdb", delete=True) as tmp_c:
        write_clean_1toL_pdb(pdb_path, chain_id, Path(tmp_c.name))
        fixer = pdbfixer.PDBFixer(filename=tmp_c.name)
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)

    pos_ang = fixer.positions.value_in_unit(unit.angstrom)
    atom_coords, atom_types, atom_res_idx = [], [], []
    bb_atoms: Dict[int, Dict[str, np.ndarray]] = {}
    needed_set = set(needed_pos)
    for r_i, res in enumerate(fixer.topology.residues()):
        if r_i in needed_set:
            bb_atoms[r_i] = {}
        for atom in res.atoms():
            aname = atom.name.strip()
            elem = atom.element.symbol.upper() if atom.element is not None else aname[0].upper()
            if elem not in atom_type_map:
                continue
            xyz = np.array(pos_ang[atom.index], dtype=np.float32)
            atom_coords.append(xyz)
            atom_types.append(atom_type_map[elem])
            atom_res_idx.append(r_i)
            if r_i in needed_set and aname in ("N", "CA", "C"):
                bb_atoms[r_i][aname] = xyz

    pos_arr = np.stack(atom_coords, axis=0)
    types_arr = np.array(atom_types, dtype=np.float32)
    res_arr = np.array(atom_res_idx, dtype=np.int32)
    z_dir = grid.ZDirection[grid.ZDirection.outward.name]

    envs: Dict[int, np.ndarray] = {}
    for r_i, bdict in bb_atoms.items():
        if not ("N" in bdict and "CA" in bdict and "C" in bdict):
            continue
        rot = grid.define_coordinate_system(bdict["N"], bdict["CA"], bdict["C"], z_dir)
        rel_xyz = np.dot(rot, (pos_arr - bdict["CA"]).T).T
        rad = np.linalg.norm(rel_xyz, axis=-1)
        sel = np.where((rad < 9.0) & (res_arr != r_i))[0]
        envs[r_i] = np.hstack([types_arr[sel, None], rel_xyz[sel]]).astype(np.float32)
    return (pdb_path, chain_id), envs


def extract_or_load_h100_supplement(base_dir: Path, gpu_id: int = 0) -> Dict[str, np.ndarray]:
    """
    Collects / computes supplemental baseline predictions stored in `results/` or extracted from
    local `features/` and `data/`:
      - ThermoMPNN on `mega_test` (`N = 28,172`), `ssym_dir` (`N = 342`), and `tp53` (`N = 42`)
      - Zero-Shot ESM-2 3B on `mega_test`, `s669`, `ssym_dir`, and `tp53`
      - FoldX on `s669` (`N = 667` valid) and `ssym_dir` (`N = 342` valid)
      - Official 10-model RaSP across all 5 benchmarks (`fireprot_hf`, `s669`, `ssym_dir`, `tp53`, `mega_test`)
      - Official SPURS, ProteinDPO, FAMPNN, and non-overlapping JanusDDG on `mega_test` (`N = 28,172`)
    """
    feat_dir = base_dir / "features"
    proc_dir = base_dir / "data" / "processed"
    res_dir = base_dir / "results"

    supp: Dict[str, np.ndarray] = {}
    # 1. ThermoMPNN on mega_test, ssym_dir, tp53 (from results/)
    for bkey, fname in [
        ("mega_test__thermompnn", "thermompnn_mega_test.csv"),
        ("ssym_dir__thermompnn", "thermompnn_ssym_dir.csv"),
        ("tp53__thermompnn", "thermompnn_tp53.csv"),
    ]:
        fpath = res_dir / fname
        if fpath.exists():
            supp[bkey] = pd.read_csv(fpath)["thermompnn_pred"].values.astype(np.float64)

    if not ((feat_dir / "all_sites_features.npz").exists() and (feat_dir / "site_keys.json").exists() and proc_dir.exists()):
        return supp

    print("[Supplement] Loading cached feature & baseline archives (ThermoMPNN, ZS-ESM2, FoldX)...")

    # 2. Zero-Shot ESM-2 3B from cached masked-marginal log-probabilities
    npz_feat = np.load(feat_dir / "all_sites_features.npz")
    site_keys = json.loads((feat_dir / "site_keys.json").read_text())
    skey_to_idx = {k: i for i, k in enumerate(site_keys)}
    skey_parent_to_idx: Dict[Tuple[str, str, str, int], int] = {}
    skey_base_to_idx: Dict[Tuple[str, str, int], int] = {}
    for k_s, idx_s in skey_to_idx.items():
        parts = k_s.rsplit("|", 2)
        if len(parts) == 3:
            p_s = Path(parts[0].replace("\\", "/"))
            skey_parent_to_idx.setdefault((p_s.parent.name, p_s.name, parts[1], int(parts[2])), idx_s)
            skey_base_to_idx.setdefault((p_s.name, parts[1], int(parts[2])), idx_s)

    def _resolve_skey(pdb_p: str, ch_s: str, pos_i: int) -> int:
        exact = f"{pdb_p}|{ch_s}|{pos_i}"
        if exact in skey_to_idx:
            return skey_to_idx[exact]
        p_q = Path(str(pdb_p).replace("\\", "/"))
        pk = (p_q.parent.name, p_q.name, ch_s, pos_i)
        if pk in skey_parent_to_idx:
            return skey_parent_to_idx[pk]
        return skey_base_to_idx[(p_q.name, ch_s, pos_i)]

    for b_csv, out_key in [
        ("mega_test", "mega_test__zs_esm2"),
        ("s669", "s669_dir__zs_esm2"),
        ("ssym_dir", "ssym_dir__zs_esm2"),
        ("tp53", "tp53__zs_esm2"),
    ]:
        dfb = _read_proc_table(proc_dir, b_csv)
        s_idx = [_resolve_skey(str(r.pdb_path), str(r.chain), int(r.pos_idx)) for r in dfb.itertuples(index=False)]
        wt_i = np.array([AA_TO_IDX[a] for a in dfb["wt_aa"]])
        mt_i = np.array([AA_TO_IDX[a] for a in dfb["mt_aa"]])
        elp = npz_feat["evol_logp"][s_idx]
        supp[out_key] = -(elp[np.arange(len(dfb)), mt_i] - elp[np.arange(len(dfb)), wt_i]).astype(np.float64)

    # 3. FoldX from Pancotti et al. (2022) S669 & Ssym+ compilations
    # Note: Pancotti's CSVs store unfolding ddG (+ = stabilizing); negate to folding convention (< 0 = stabilizing)!
    s669_fx_p = base_dir / "data" / "ddMBC" / "FoldX" / "Data_s669_with_predictions.csv"
    if s669_fx_p.exists():
        df_s6_fx = pd.read_csv(s669_fx_p)
        df_s6_ts = pd.read_csv(res_dir / "preds_thermostate_s669_dual3d.csv")
        df_s6_fx["prot_key"] = df_s6_fx["Protein"].str[:4].str.upper() + "_" + df_s6_fx["Protein"].str[4:]
        m_s6 = df_s6_ts[["prot_id", "mut_pdb", "ddG"]].merge(
            df_s6_fx[["prot_key", "PDB_Mut", "DDG_checked_dir", "FoldX_dir"]],
            left_on=["prot_id", "mut_pdb"],
            right_on=["prot_key", "PDB_Mut"],
            how="left",
        )
        assert len(m_s6) == len(df_s6_ts)
        supp["s669_dir__foldx"] = -pd.to_numeric(m_s6["FoldX_dir"], errors="coerce").values.astype(np.float64)

    ssym_fx_p = base_dir / "data" / "ddMBC" / "FoldX" / "Ssym+_experimental.csv"
    if ssym_fx_p.exists():
        df_ss_fx = pd.read_csv(ssym_fx_p)
        df_ss_ts = pd.read_csv(res_dir / "preds_thermostate_ssym_dual.csv")
        df_ss_fx["prot_key"] = df_ss_fx["Protein"].str[:4].str.upper() + "_" + df_ss_fx["Protein"].str[4:]
        m_ss = df_ss_ts[["prot_id_dir", "mut_pdb_dir", "ddG_dir"]].merge(
            df_ss_fx[["prot_key", "Mut_pdb", "DDG_dir", "FoldX_dir"]],
            left_on=["prot_id_dir", "mut_pdb_dir"],
            right_on=["prot_key", "Mut_pdb"],
            how="left",
        )
        assert len(m_ss) == len(df_ss_ts)
        supp["ssym_dir__foldx"] = -pd.to_numeric(m_ss["FoldX_dir"], errors="coerce").values.astype(np.float64)

    # 4. Official 10-model RaSP across all 5 benchmarks
    rasp_root = base_dir / "data" / "RaSP_repo"
    if rasp_root.exists():
        import multiprocessing as mp

        rasp_src = str(rasp_root / "src")
        t_rasp = time.time()
        with open(feat_dir / "rasp_env_cache.pkl", "rb") as fh:
            env_cache: Dict[Tuple[str, str], Dict[int, np.ndarray]] = pickle.load(fh)

        df_fp = pd.read_csv(res_dir / "preds_thermostate_fireprot_hf.csv")
        df_mg = _read_proc_table(proc_dir, "mega_test")
        df_s6 = _read_proc_table(proc_dir, "s669")
        df_ss = _read_proc_table(proc_dir, "ssym_dir")
        df_tp = _read_proc_table(proc_dir, "tp53")

        # Extract any missing (pdb_path, chain, pos_idx) environments BEFORE importing torch/CUDA (using 'spawn' to avoid fork deadlocks!)
        missing_tasks: Dict[Tuple[str, str], set] = {}
        for df_chk in (df_fp, df_mg):
            for r in df_chk.itertuples(index=False):
                ck = (str(r.pdb_path), str(r.chain))
                p_i = int(r.pos_idx)
                if ck not in env_cache or p_i not in env_cache[ck]:
                    missing_tasks.setdefault(ck, set()).add(p_i)

        if missing_tasks:
            w_args = [(ck[0], ck[1], sorted(pos_s), rasp_src) for ck, pos_s in missing_tasks.items()]
            print(f"[Supplement/RaSP] Extracting 9A environments for {len(w_args)} chains on 16 spawn workers...", flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=16, mp_context=mp.get_context("spawn")) as ex:
                for ck, envs in ex.map(_rasp_env_worker_top, w_args):
                    if ck in env_cache:
                        env_cache[ck].update(envs)
                    else:
                        env_cache[ck] = envs
            print(f"[Supplement/RaSP] Environment extraction finished in {time.time() - t_rasp:.1f}s.", flush=True)

        import torch
        from Bio.PDB.Polypeptide import one_to_index

        if rasp_src not in sys.path:
            sys.path.insert(0, rasp_src)
        from rasp_model import CavityModel, DownstreamModel

        def _inv_fermi(x: float) -> float:
            alpha, beta, eps = 3.0, 0.4, 1e-12
            if x >= 1.0:
                return 40.0
            if x <= 0.0:
                return -40.0
            return float((alpha * beta - math.log(-1.0 + 1.0 / x + eps)) / beta)

        rasp_dev = torch.device("cpu")
        torch.set_num_threads(8)
        best_cav = (rasp_root / "output/cavity_models/best_model_path.txt").read_text().strip()
        cavity_net = CavityModel(get_latent=True).to(rasp_dev)
        cavity_net.load_state_dict(
            torch.load(rasp_root / "output/cavity_models" / best_cav, map_location=rasp_dev, weights_only=False)
        )
        cavity_net.eval()
        ds_nets = []
        for i in range(10):
            dn = DownstreamModel().to(rasp_dev)
            dn.load_state_dict(
                torch.load(rasp_root / f"output/ds_models/ds_model_{i}/model.pt", map_location=rasp_dev, weights_only=False)
            )
            dn.eval()
            ds_nets.append(dn)
        pdb_nlfs = -np.log(np.load(rasp_root / "data/train/cavity/pdb_frequencies.npz")["frequencies"])

        cav_lat_cache: Dict[Tuple[str, str, int], np.ndarray] = {}

        @torch.no_grad()
        def _eval_rasp_items(items: List[Tuple[str, str, int, str, str]]) -> np.ndarray:
            # Batch-precompute any uncached cavity latents on GPU/device (bs = 64)
            todo_lkeys: List[Tuple[Tuple[str, str, int], np.ndarray]] = []
            seen_todo = set()
            for pp, ch, pos_i, _, _ in items:
                lkey = (pp, ch, pos_i)
                if lkey not in cav_lat_cache and lkey not in seen_todo:
                    x_cav = env_cache.get((pp, ch), {}).get(pos_i)
                    if x_cav is not None and len(x_cav) > 0:
                        todo_lkeys.append((lkey, x_cav))
                        seen_todo.add(lkey)

            bs_cav = 64
            for st_c in range(0, len(todo_lkeys), bs_cav):
                sub_c = todo_lkeys[st_c : st_c + bs_cav]
                chunks = [
                    np.hstack([np.full((len(xc), 1), float(bi), dtype=np.float32), xc])
                    for bi, (_, xc) in enumerate(sub_c)
                ]
                x_batch = torch.from_numpy(np.vstack(chunks)).to(rasp_dev)
                lats = cavity_net(x_batch).detach().cpu().numpy()  # [B, 100]
                for bi, (lk, _) in enumerate(sub_c):
                    cav_lat_cache[lk] = lats[bi]

            out_p = np.full(len(items), np.nan, dtype=np.float64)
            ds_rows = []
            valid_i = []
            for idx_all, (pp, ch, pos_i, wt_a, mt_a) in enumerate(items):
                lkey = (pp, ch, pos_i)
                if lkey not in cav_lat_cache:
                    continue
                cav_lat = cav_lat_cache[lkey]
                wt_idx = one_to_index(wt_a)
                mt_idx = one_to_index(mt_a)
                wt_oh = np.zeros(20, dtype=np.float32)
                mt_oh = np.zeros(20, dtype=np.float32)
                wt_oh[wt_idx] = 1.0
                mt_oh[mt_idx] = 1.0
                ds_rows.append(np.hstack([cav_lat, wt_oh, mt_oh, [pdb_nlfs[wt_idx], pdb_nlfs[mt_idx]]]))
                valid_i.append(idx_all)
            if not ds_rows:
                return out_p
            ds_in = torch.from_numpy(np.stack(ds_rows, axis=0).astype(np.float32)).to(rasp_dev)
            ens_f = torch.cat([dn(ds_in) for dn in ds_nets], dim=1)
            med_f = torch.median(ens_f, dim=1)[0].detach().cpu().numpy()
            for idx_all, fv in zip(valid_i, med_f):
                out_p[idx_all] = _inv_fermi(float(fv))
            return out_p

        clean_wt_s669 = base_dir / "pdb" / "s669_clean_wt"
        s6_items = [
            (str(clean_wt_s669 / f"{r.prot_id}.pdb"), "A", int(r.pos_idx), r.wt_aa, r.mt_aa)
            for r in df_s6.itertuples(index=False)
        ]
        supp["s669_dir__rasp"] = _eval_rasp_items(s6_items)
        supp["ssym_dir__rasp"] = _eval_rasp_items(
            [(str(r.pdb_path), str(r.chain), int(r.pos_idx), r.wt_aa, r.mt_aa) for r in df_ss.itertuples(index=False)]
        )
        supp["tp53__rasp"] = _eval_rasp_items(
            [(str(r.pdb_path), str(r.chain), int(r.pos_idx), r.wt_aa, r.mt_aa) for r in df_tp.itertuples(index=False)]
        )
        supp["fireprot_hf__rasp"] = _eval_rasp_items(
            [(str(r.pdb_path), str(r.chain), int(r.pos_idx), r.wt_aa, r.mt_aa) for r in df_fp.itertuples(index=False)]
        )
        supp["mega_test__rasp"] = _eval_rasp_items(
            [(str(r.pdb_path), str(r.chain), int(r.pos_idx), r.wt_aa, r.mt_aa) for r in df_mg.itertuples(index=False)]
        )
        print(f"[Supplement/RaSP] Completed all 5 benchmarks in {time.time() - t_rasp:.1f}s.")

    # 5. SPURS, FAMPNN, ProteinDPO, and non-overlapping JanusDDG on Mega-Scale Test (28 tiny scaffolds)
    b26_dir = base_dir / "data" / "baselines_2025_2026"
    if b26_dir.exists():
        import biotite.structure
        import torch
        import torch.nn.functional as F

        if not hasattr(biotite.structure, "filter_backbone"):
            biotite.structure.filter_backbone = biotite.structure.filter_peptide_backbone

        # Insert pure-Python fair-esm (`pylibs`) ahead of site-packages and `pylibs_2026` after site-packages
        if (base_dir / "pylibs").exists() and str(base_dir / "pylibs") not in sys.path:
            sys.path.insert(0, str(base_dir / "pylibs"))
        for sub_p in ("JanusDDG/src", "SPURS", "fampnn"):
            full_p = str(b26_dir / sub_p)
            if full_p not in sys.path:
                sys.path.insert(0, full_p)
        if (base_dir / "pylibs_2026").exists() and str(base_dir / "pylibs_2026") not in sys.path:
            sys.path.append(str(base_dir / "pylibs_2026"))
        extra_sp = os.environ.get("THERMO_EXTRA_SITE_PACKAGES", "")
        if extra_sp and Path(extra_sp).exists() and extra_sp not in sys.path:
            sys.path.append(extra_sp)

        for _unused_mod in ("lmdb", "atom3d", "atom3d.datasets", "atom3d.util", "atom3d.util.formats"):
            try:
                __import__(_unused_mod)
            except ImportError:
                _m = types.ModuleType(_unused_mod)
                _m.LMDBDataset = object
                sys.modules[_unused_mod] = _m

        _orig_load = torch.load
        torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})

        device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
        df_mg = _read_proc_table(proc_dir, "mega_test")
        df_tp = _read_proc_table(proc_dir, "tp53")

        with tempfile.TemporaryDirectory(prefix="mega28_clean_") as tmp_clean:
            tmp_clean_p = Path(tmp_clean)
            clean_map: Dict[Tuple[str, str], Path] = {}
            for df_sub in (df_mg, df_tp):
                for (pp, ch), _ in df_sub.groupby(["pdb_path", "chain"]):
                    ck = (str(pp), str(ch))
                    if ck not in clean_map:
                        out_p = tmp_clean_p / f"{Path(pp).stem}_{ch}.pdb"
                        write_clean_1toL_pdb(str(pp), str(ch), out_p)
                        clean_map[ck] = out_p

            # 5a. SPURS on mega_test
            t0 = time.time()
            from spurs.inference import get_SPURS_from_hub, parse_pdb

            with torch.no_grad():
                sp_model, sp_cfg = get_SPURS_from_hub(device=str(device))
                sp_model.eval()
                mat_c: Dict[str, np.ndarray] = {}

                def _sp_mat(cp: Path) -> np.ndarray:
                    ks = str(cp)
                    if ks not in mat_c:
                        pobj = parse_pdb(ks, cp.stem, "A", sp_cfg, device=str(device))
                        mat_c[ks] = sp_model(pobj, return_logist=True).squeeze().detach().cpu().numpy()
                    return mat_c[ks]

                tp_raw = np.array([
                    float(
                        _sp_mat(clean_map[(r.pdb_path, r.chain)])[int(r.pos_idx), AA_TO_IDX[r.mt_aa]]
                        - _sp_mat(clean_map[(r.pdb_path, r.chain)])[int(r.pos_idx), AA_TO_IDX[r.wt_aa]]
                    )
                    for r in df_tp.itertuples(index=False)
                ])
                sgn_sp = 1.0 if pearsonr(df_tp["ddG"].values, tp_raw)[0] > 0 else -1.0
                sp_mg = np.zeros(len(df_mg), dtype=np.float64)
                for i, r in enumerate(df_mg.itertuples(index=False)):
                    m = _sp_mat(clean_map[(r.pdb_path, r.chain)])
                    sp_mg[i] = sgn_sp * float(m[int(r.pos_idx), AA_TO_IDX[r.mt_aa]] - m[int(r.pos_idx), AA_TO_IDX[r.wt_aa]])
                supp["mega_test__spurs"] = sp_mg
                del sp_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"[Supplement/SPURS] mega_test done in {time.time() - t0:.1f}s (r={pearsonr(df_mg['ddG'].values, sp_mg)[0]:.4f})")

            # 5b. FAMPNN on mega_test
            t0 = time.time()
            from fampnn import scoring_utils
            from fampnn.data import residue_constants as rc
            from fampnn.data.data import load_feats_from_pdb, process_single_pdb
            from fampnn.model.sd_model import SeqDenoiser

            with torch.no_grad():
                fa_ckpt = torch.load(b26_dir / "fampnn/weights/fampnn_0_3_cath.pt", map_location=device)
                fa_model = SeqDenoiser(fa_ckpt["model_cfg"]).to(device).eval()
                fa_model.load_state_dict(fa_ckpt["state_dict"])
                fkeys = ["x", "aatype", "seq_mask", "missing_atom_mask", "residue_index", "chain_index"]
                rc_idx = {aa: rc.restypes_with_x.index(aa) for aa in AA20}
                fa_lp: Dict[Tuple[str, int], np.ndarray] = {}

                for (pp, ch), grp in df_mg.groupby(["pdb_path", "chain"]):
                    cp = clean_map[(pp, ch)]
                    todo = sorted(int(x) for x in grp["pos_idx"].unique())
                    data = load_feats_from_pdb(str(cp))
                    batch = process_single_pdb(data)
                    base_in = {k: batch[k].to(device) for k in fkeys}
                    bs = 32
                    for st in range(0, len(todo), bs):
                        sub_p = todo[st : st + bs]
                        pos_t = torch.tensor(sub_p, dtype=torch.long)
                        m_in = {k: base_in[k][None].repeat(len(sub_p), *([1] * len(base_in[k].shape))).clone() for k in fkeys}
                        xm, am, mm, sm = scoring_utils.mask_positions(
                            m_in["x"], m_in["aatype"], m_in["seq_mask"], m_in["missing_atom_mask"], pos_t
                        )
                        lps = fa_model.score(
                            x=xm, aatype=am, missing_atom_mask=mm, seq_mask=m_in["seq_mask"],
                            scn_mlm_mask=sm, residue_index=m_in["residue_index"], chain_index=m_in["chain_index"],
                        ).detach().cpu().numpy()
                        for bi, p_i in enumerate(sub_p):
                            fa_lp[(str(cp), p_i)] = np.array([lps[bi, p_i, rc_idx[a]] for a in AA20], dtype=np.float32)

                fa_mg = np.zeros(len(df_mg), dtype=np.float64)
                for i, r in enumerate(df_mg.itertuples(index=False)):
                    v20 = fa_lp[(str(clean_map[(r.pdb_path, r.chain)]), int(r.pos_idx))]
                    fa_mg[i] = -float(v20[AA_TO_IDX[r.mt_aa]] - v20[AA_TO_IDX[r.wt_aa]])
                supp["mega_test__fampnn"] = fa_mg
                del fa_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"[Supplement/FAMPNN] mega_test done in {time.time() - t0:.1f}s (r={pearsonr(df_mg['ddG'].values, fa_mg)[0]:.4f})")

            # 5c. ProteinDPO on mega_test
            t0 = time.time()
            import esm
            from esm.inverse_folding.util import CoordBatchConverter, extract_coords_from_structure, load_structure

            with torch.no_grad():
                wdir = b26_dir / "protein-dpo/weights_dl"
                dpo_m, dpo_alpha = esm.pretrained.load_model_and_alphabet_local(str(wdir / "esm_if1_gvp4_t16_142M_UR50.pt"))
                dpo_sd = torch.load(wdir / "paired_weights.pt", map_location="cpu")
                dpo_m.load_state_dict(dpo_sd, strict=False)
                dpo_m = dpo_m.to(device).eval()
                cbc = CoordBatchConverter(dpo_alpha)
                pad_idx = dpo_alpha.padding_idx

                dpo_mg = np.zeros(len(df_mg), dtype=np.float64)
                for (pp, ch), grp in df_mg.groupby(["pdb_path", "chain"]):
                    cp = clean_map[(pp, ch)]
                    st_obj = load_structure(str(cp), "A")
                    coords, seq_wt = extract_coords_from_structure(st_obj)
                    mut_seqs = [seq_wt]
                    for r in grp.itertuples(index=False):
                        p = int(r.pos_idx)
                        assert seq_wt[p] == r.wt_aa
                        mut_seqs.append(seq_wt[:p] + r.mt_aa + seq_wt[p + 1 :])

                    sum_nlls: List[float] = []
                    bs = 128
                    for st_i in range(0, len(mut_seqs), bs):
                        sub_s = mut_seqs[st_i : st_i + bs]
                        batch_items = [(coords, None, sq) for sq in sub_s]
                        c_t, conf_t, strs, toks, pad_mask = cbc(batch_items, device=device)
                        prev_toks = toks[:, :-1]
                        target = toks[:, 1:]
                        logits, _ = dpo_m.forward(c_t, pad_mask, conf_t, prev_toks)
                        loss = F.cross_entropy(logits, target, reduction="none")
                        m_tok = target != pad_idx
                        loss_np = loss.detach().cpu().numpy()
                        m_np = m_tok.detach().cpu().numpy()
                        for bi in range(len(sub_s)):
                            sum_nlls.append(float(np.where(m_np[bi], loss_np[bi], 0.0).sum()))
                    wt_nll = sum_nlls[0]
                    for k_i, row_idx in enumerate(grp.index):
                        dpo_mg[row_idx] = sum_nlls[k_i + 1] - wt_nll

                supp["mega_test__proteindpo"] = dpo_mg
                del dpo_m
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"[Supplement/ProteinDPO] mega_test done in {time.time() - t0:.1f}s (r={pearsonr(df_mg['ddG'].values, dpo_mg)[0]:.4f})")

            # 5d. JanusDDG on mega_test (0/26 S2648 PDB overlap!)
            t0 = time.time()
            import __main__
            from model import Cross_Attention_DDG, SinusoidalPositionalEncoding, TransformerRegression, apply_masked_pooling

            for cls_obj in (Cross_Attention_DDG, SinusoidalPositionalEncoding, TransformerRegression, apply_masked_pooling):
                setattr(__main__, cls_obj.__name__, cls_obj)

            with torch.no_grad():
                esm650_ckpt = Path(
                    os.environ.get("ESM2_650M_CKPT", Path(torch.hub.get_dir()) / "checkpoints" / "esm2_t33_650M_UR50D.pt")
                )
                if esm650_ckpt.exists():
                    esm_650, alpha_650 = esm.pretrained.load_model_and_alphabet_local(str(esm650_ckpt))
                else:
                    esm_650, alpha_650 = esm.pretrained.esm2_t33_650M_UR50D()
                esm_650 = esm_650.to(device).eval()
                bc_650 = alpha_650.get_batch_converter()
                janus_m = torch.load(b26_dir / "JanusDDG/models/JanusDDG_fine_tuned.pth", map_location=device).eval()

                janus_mg = np.zeros(len(df_mg), dtype=np.float64)
                for sq_wt, grp in df_mg.groupby("seq"):
                    L_g = len(sq_wt)
                    idxs = grp.index.tolist()
                    mut_seqs_u = sorted({
                        sq_wt[: int(df_mg.loc[ii, "pos_idx"])]
                        + str(df_mg.loc[ii, "mt_aa"])
                        + sq_wt[int(df_mg.loc[ii, "pos_idx"]) + 1 :]
                        for ii in idxs
                    })
                    all_s = [sq_wt] + [s for s in mut_seqs_u if s != sq_wt]
                    emb_local: Dict[str, torch.Tensor] = {}
                    bs_e = 128
                    for st_i in range(0, len(all_s), bs_e):
                        sub_s = all_s[st_i : st_i + bs_e]
                        _, _, toks = bc_650([(f"s_{k}", sq) for k, sq in enumerate(sub_s)])
                        toks = toks.to(device)
                        rep = esm_650(toks, repr_layers=[33])["representations"][33]
                        for k, sq in enumerate(sub_s):
                            emb_local[sq] = rep[k, 1 : 1 + L_g].detach().to(torch.float32)

                    wt_emb = emb_local[sq_wt]
                    bs_j = 256
                    for st_i in range(0, len(idxs), bs_j):
                        sub_i = idxs[st_i : st_i + bs_j]
                        xw = wt_emb.unsqueeze(0).expand(len(sub_i), -1, -1)
                        xm = torch.stack([
                            emb_local[
                                sq_wt[: int(df_mg.loc[ii, "pos_idx"])]
                                + str(df_mg.loc[ii, "mt_aa"])
                                + sq_wt[int(df_mg.loc[ii, "pos_idx"]) + 1 :]
                            ]
                            for ii in sub_i
                        ], dim=0)
                        lens = torch.full((len(sub_i),), float(L_g), dtype=torch.float32, device=device)
                        od = -janus_m(xw, xm, lens).reshape(-1).detach().cpu().numpy()
                        for loc_k, ii in enumerate(sub_i):
                            janus_mg[ii] = float(od[loc_k])
                    del emb_local

                supp["mega_test__janusddg"] = janus_mg
                del esm_650, janus_m
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"[Supplement/JanusDDG] mega_test done in {time.time() - t0:.1f}s (r={pearsonr(df_mg['ddG'].values, janus_mg)[0]:.4f})")

        torch.load = _orig_load

    return supp


# ==================== BENCHMARK & COMPARATOR ASSEMBLY ====================


def assemble_benchmarks(res_dir: Path, supp: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """
    Assemble the 5 benchmarks and all verified baseline prediction columns in folding convention
    (`ddG < 0` stabilizing).
    """
    benchmarks: List[Dict[str, Any]] = []

    # 1. FireProt-HF (N = 1,696, K = 70 scaffolds)
    fp_ts = pd.read_csv(res_dir / "preds_thermostate_fireprot_hf.csv")
    fp_m = pd.read_csv(res_dir / "fireprot_hf_metadata_and_baselines.csv")
    fp_26 = pd.read_csv(res_dir / "preds_2025_2026_fireprot.csv")
    assert len(fp_ts) == 1696
    assert np.allclose(fp_ts["ddG"].values, fp_m["ddG"].values, atol=1e-10)
    assert np.allclose(fp_ts["ddG"].values, fp_26["ddG"].values, atol=1e-10)

    fp_methods = [
        ("thermostate", "ThermoState (5-Fold)", fp_ts["ddG_pred"].values.astype(np.float64), True, False, "preds_thermostate_fireprot_hf.csv:ddG_pred", +1),
        ("spurs", "SPURS", fp_26["spurs"].values.astype(np.float64), True, False, "preds_2025_2026_fireprot.csv:spurs", +1),
        ("thermompnn", "ThermoMPNN", fp_m["pred_thermompnn"].values.astype(np.float64), True, False, "fireprot_hf_metadata_and_baselines.csv:pred_thermompnn", +1),
        ("proteindpo", "ProteinDPO", fp_26["proteindpo"].values.astype(np.float64), False, False, "preds_2025_2026_fireprot.csv:proteindpo", +1),
        ("fampnn", "FAMPNN", fp_26["fampnn"].values.astype(np.float64), False, False, "preds_2025_2026_fireprot.csv:fampnn", +1),
    ]
    if "fireprot_hf__rasp" in supp:
        fp_methods.append(("rasp", "RaSP", supp["fireprot_hf__rasp"], True, False, "official_10model_RaSP:fireprot_hf", +1))
    fp_methods.append(
        ("zs_esm2", "Zero-Shot ESM-2 3B", fp_m["pred_zs_esm2_3b"].values.astype(np.float64), False, False, "fireprot_hf_metadata_and_baselines.csv:pred_zs_esm2_3b", +1)
    )

    benchmarks.append({
        "key": "fireprot_hf",
        "title": "FireProt-HF (Held-Out Non-Homologous Multi-Enzyme Crystal Benchmark)",
        "n_variants": int(len(fp_ts)),
        "y_true": fp_ts["ddG"].values.astype(np.float64),
        "prot_ids": fp_ts["prot_id"].astype(str).values,
        "methods": fp_methods,
        "overlap_notes": (
            "JanusDDG is omitted on FireProt-HF because 40/70 wild-type scaffolds directly overlap "
            "ProTherm/S2648/S2450 training data (Table 3 & Supplementary Note S1)."
        ),
        "extra_strata": {
            "functional_all": fp_ts["is_functional_site"].values.astype(bool),
            "high_dkl_q75": fp_ts["kl_evol_struct"].values.astype(np.float64)
            >= float(np.percentile(fp_ts["kl_evol_struct"].values.astype(np.float64), 75.0)),
        },
    })

    # 2. Blind S669 (N = 669, WT direct, K = 94 scaffolds)
    s6_ts = pd.read_csv(res_dir / "preds_thermostate_s669_dual3d.csv")
    s6_m = pd.read_csv(res_dir / "s669_dual3d_metadata_and_baselines.csv")
    s6_26 = pd.read_csv(res_dir / "preds_2025_2026_s669.csv")
    assert len(s6_ts) == 669
    assert np.allclose(s6_ts["ddG"].values, s6_m["ddG"].values, atol=1e-10)
    assert np.allclose(s6_ts["ddG"].values, s6_26["ddG"].values, atol=1e-10)

    s6_methods = [
        ("thermostate", "ThermoState (5-Fold)", s6_ts["ddG_pred_dir"].values.astype(np.float64), True, False, "preds_thermostate_s669_dual3d.csv:ddG_pred_dir", +1),
        ("spurs", "SPURS", s6_26["spurs_dir"].values.astype(np.float64), True, False, "preds_2025_2026_s669.csv:spurs_dir", +1),
        ("thermompnn", "ThermoMPNN", s6_m["thermompnn_dir"].values.astype(np.float64), True, False, "s669_dual3d_metadata_and_baselines.csv:thermompnn_dir", +1),
        ("proteindpo", "ProteinDPO", s6_26["proteindpo_dir"].values.astype(np.float64), False, False, "preds_2025_2026_s669.csv:proteindpo_dir", +1),
        ("fampnn", "FAMPNN", s6_26["fampnn_dir"].values.astype(np.float64), False, False, "preds_2025_2026_s669.csv:fampnn_dir", +1),
    ]
    if "s669_dir__rasp" in supp:
        s6_methods.append(("rasp", "RaSP", supp["s669_dir__rasp"], True, False, "official_10model_RaSP:s669_dir", +1))
    if "s669_dir__foldx" in supp:
        s6_methods.append(("foldx", "FoldX", supp["s669_dir__foldx"], True, False, "Data_s669_with_predictions.csv:-FoldX_dir", -1))
    # JanusDDG has 0/94 S2648 PDB overlap and <25% sequence identity on S669 (strictly non-overlapping!)
    s6_methods.append(
        ("janusddg", "JanusDDG", s6_26["janusddg_dir"].values.astype(np.float64), True, False, "preds_2025_2026_s669.csv:janusddg_dir", +1)
    )
    if "s669_dir__zs_esm2" in supp:
        s6_methods.append(("zs_esm2", "Zero-Shot ESM-2 3B", supp["s669_dir__zs_esm2"], False, False, "all_sites_features.npz:evol_logp_s669", +1))

    benchmarks.append({
        "key": "s669_dir",
        "title": "Blind S669 (Wild-Type Direct Transitions, <25% Seq-ID vs. S2648/VariBench)",
        "n_variants": int(len(s6_ts)),
        "y_true": s6_ts["ddG"].values.astype(np.float64),
        "prot_ids": s6_ts["prot_id"].astype(str).values,
        "methods": s6_methods,
        "overlap_notes": (
            "All 9 comparators are strictly non-overlapping on Blind S669 (0/94 S2648 PDB overlap and <25% "
            "sequence identity against S2648/VariBench; FoldX evaluated on N = 667 resolved Pancotti entries)."
        ),
    })

    # 3. Paired-Crystal Ssym (N = 342, WT direct, K = 15 scaffolds)
    ss_ts = pd.read_csv(res_dir / "preds_thermostate_ssym_dual.csv")
    ss_26 = pd.read_csv(res_dir / "preds_2025_2026_ssym.csv")
    assert len(ss_ts) == 342
    assert np.allclose(ss_ts["ddG_dir"].values, ss_26["ddG_dir"].values, atol=1e-10)

    ss_methods = [
        ("thermostate", "ThermoState (5-Fold)", ss_ts["ddG_pred_dir"].values.astype(np.float64), True, False, "preds_thermostate_ssym_dual.csv:ddG_pred_dir", +1),
        ("spurs", "SPURS", ss_26["spurs_dir"].values.astype(np.float64), True, False, "preds_2025_2026_ssym.csv:spurs_dir", +1),
    ]
    if "ssym_dir__thermompnn" in supp:
        ss_methods.append(("thermompnn", "ThermoMPNN", supp["ssym_dir__thermompnn"], True, False, "thermompnn_ssym_dir.csv:thermompnn_pred", +1))
    ss_methods.extend([
        ("proteindpo", "ProteinDPO", ss_26["proteindpo_dir"].values.astype(np.float64), False, False, "preds_2025_2026_ssym.csv:proteindpo_dir", +1),
        ("fampnn", "FAMPNN", ss_26["fampnn_dir"].values.astype(np.float64), False, False, "preds_2025_2026_ssym.csv:fampnn_dir", +1),
    ])
    if "ssym_dir__rasp" in supp:
        ss_methods.append(("rasp", "RaSP", supp["ssym_dir__rasp"], True, False, "official_10model_RaSP:ssym_dir", +1))
    if "ssym_dir__foldx" in supp:
        ss_methods.append(("foldx", "FoldX", supp["ssym_dir__foldx"], True, False, "Ssym+_experimental.csv:-FoldX_dir", -1))
    if "ssym_dir__zs_esm2" in supp:
        ss_methods.append(("zs_esm2", "Zero-Shot ESM-2 3B", supp["ssym_dir__zs_esm2"], False, False, "all_sites_features.npz:evol_logp_ssym_dir", +1))
    # Flag JanusDDG as overlapping ProTherm/S2648 reference (13/15 Ssym WT scaffolds in S2648!)
    ss_methods.append(
        ("janusddg_overlapping_ref", "JanusDDG (Overlaps 13/15 S2648 Scaffolds)", ss_26["janusddg_dir"].values.astype(np.float64), True, True, "preds_2025_2026_ssym.csv:janusddg_dir", +1)
    )

    benchmarks.append({
        "key": "ssym_dir",
        "title": "Paired-Crystal Ssym (Wild-Type Direct Crystal Transitions)",
        "n_variants": int(len(ss_ts)),
        "y_true": ss_ts["ddG_dir"].values.astype(np.float64),
        "prot_ids": ss_ts["prot_id_dir"].astype(str).values,
        "methods": ss_methods,
        "overlap_notes": (
            "13/15 Ssym wild-type scaffolds overlap ProTherm/S2648; JanusDDG (trained on S2450 subset of S2648) "
            "is therefore isolated as `protherm_training_overlap = true` and excluded from ProTherm-free rankings."
        ),
    })

    # 4. Human TP53 Core Domain (N = 42, K = 1 scaffold `2OCJ_A`)
    tp_comp_p = res_dir / "tp53_42muts_comparison.csv"
    tp_26 = pd.read_csv(res_dir / "preds_2025_2026_tp53.csv")
    if tp_comp_p.exists():
        tp_df = pd.read_csv(tp_comp_p)
        tp_ts_pred = tp_df["ddG_pred"].values.astype(np.float64)
        tp_tm_pred = tp_df["thermompnn_ddG"].values.astype(np.float64)
        tp_zs_pred = tp_df["zs_esm2_3b"].values.astype(np.float64)
        tp_y = tp_df["ddG"].values.astype(np.float64)
        tp_pids = tp_df["prot_id"].astype(str).values
    else:
        tp_df = pd.read_csv(res_dir / "preds_thermostate_tp53.csv")
        tp_ts_pred = tp_df["ddG_pred"].values.astype(np.float64)
        tm_tp_csv = res_dir / "thermompnn_tp53.csv"
        if "tp53__thermompnn" in supp:
            tp_tm_pred = supp["tp53__thermompnn"]
        elif tm_tp_csv.exists():
            tp_tm_pred = pd.read_csv(tm_tp_csv)["thermompnn_pred"].values.astype(np.float64)
        else:
            tp_tm_pred = None
        tp_zs_pred = supp.get("tp53__zs_esm2")
        tp_y = tp_df["ddG"].values.astype(np.float64)
        tp_pids = tp_df["prot_id"].astype(str).values
    assert len(tp_df) == 42
    assert np.allclose(tp_y, tp_26["ddG"].values, atol=1e-10)

    tp_methods = [
        ("thermostate", "ThermoState (5-Fold)", tp_ts_pred, True, False, "tp53_42muts_comparison.csv:ddG_pred", +1),
        ("spurs", "SPURS", tp_26["spurs_ddG"].values.astype(np.float64), True, False, "preds_2025_2026_tp53.csv:spurs_ddG", +1),
    ]
    if tp_tm_pred is not None:
        tp_methods.append(("thermompnn", "ThermoMPNN", tp_tm_pred, True, False, "tp53_42muts_comparison.csv:thermompnn_ddG", +1))
    tp_methods.extend([
        ("proteindpo", "ProteinDPO", tp_26["proteindpo_score"].values.astype(np.float64), False, False, "preds_2025_2026_tp53.csv:proteindpo_score", +1),
        ("fampnn", "FAMPNN", tp_26["fampnn_score"].values.astype(np.float64), False, False, "preds_2025_2026_tp53.csv:fampnn_score", +1),
    ])
    if "tp53__rasp" in supp:
        tp_methods.append(("rasp", "RaSP", supp["tp53__rasp"], True, False, "official_10model_RaSP:tp53", +1))
    if tp_zs_pred is not None:
        tp_methods.append(("zs_esm2", "Zero-Shot ESM-2 3B", tp_zs_pred, False, False, "tp53_42muts_comparison.csv:zs_esm2_3b", +1))
    tp_methods.append(
        ("janusddg_overlapping_ref", "JanusDDG (Overlaps S2648 2OCJ)", tp_26["janusddg_ddG"].values.astype(np.float64), True, True, "preds_2025_2026_tp53.csv:janusddg_ddG", +1)
    )

    benchmarks.append({
        "key": "tp53",
        "title": "Human TP53 Core Domain (PDB: 2OCJ_A)",
        "n_variants": int(len(tp_df)),
        "y_true": tp_y,
        "prot_ids": tp_pids,
        "methods": tp_methods,
        "overlap_notes": (
            "PDB 2OCJ is present in S2648; JanusDDG is isolated as `protherm_training_overlap = true`. "
            "Because K = 1 scaffold, 2,000-replicate variant-level bootstrap (`seed = 2027`) is used for CIs."
        ),
    })

    # 5. Held-Out Mega-Scale Test (N = 28,172, K = 28 scaffolds)
    mg_ts = pd.read_csv(res_dir / "preds_thermostate_mega_test.csv")
    assert len(mg_ts) == 28172
    mg_methods = [
        ("thermostate", "ThermoState (5-Fold)", mg_ts["ddG_pred"].values.astype(np.float64), True, False, "preds_thermostate_mega_test.csv:ddG_pred", +1),
    ]
    if "mega_test__spurs" in supp:
        mg_methods.append(("spurs", "SPURS", supp["mega_test__spurs"], True, False, "official_SPURS_hub:mega_test", +1))
    if "mega_test__thermompnn" in supp:
        mg_methods.append(("thermompnn", "ThermoMPNN", supp["mega_test__thermompnn"], True, False, "thermompnn_mega_test.csv:thermompnn_pred", +1))
    if "mega_test__proteindpo" in supp:
        mg_methods.append(("proteindpo", "ProteinDPO", supp["mega_test__proteindpo"], False, False, "official_ProteinDPO:mega_test", +1))
    if "mega_test__fampnn" in supp:
        mg_methods.append(("fampnn", "FAMPNN", supp["mega_test__fampnn"], False, False, "official_FAMPNN_0.3_CATH:mega_test", +1))
    if "mega_test__rasp" in supp:
        mg_methods.append(("rasp", "RaSP", supp["mega_test__rasp"], True, False, "official_10model_RaSP:mega_test", +1))
    if "mega_test__janusddg" in supp:
        mg_methods.append(("janusddg", "JanusDDG", supp["mega_test__janusddg"], True, False, "official_JanusDDG:mega_test", +1))
    if "mega_test__zs_esm2" in supp:
        mg_methods.append(("zs_esm2", "Zero-Shot ESM-2 3B", supp["mega_test__zs_esm2"], False, False, "all_sites_features.npz:evol_logp_mega_test", +1))

    benchmarks.append({
        "key": "mega_test",
        "title": "Held-Out Mega-Scale cDNA Proteolysis Test Set (28 Scaffolds)",
        "n_variants": int(len(mg_ts)),
        "y_true": mg_ts["ddG"].values.astype(np.float64),
        "prot_ids": mg_ts["prot_id"].astype(str).values,
        "methods": mg_methods,
        "overlap_notes": (
            "All 28 Mega-Scale test scaffolds are held out from Mega-Scale training sets (ThermoState was trained "
            "on the stricter 243-WT <25% de-duplicated split, whereas official SPURS/ThermoMPNN/ProteinDPO "
            "checkpoints used the standard 270-WT train/val split; JanusDDG has 0/26 4-char PDB overlap with S2648)."
        ),
    })

    return benchmarks


# ==================== FULL EVALUATION & CLUSTER BOOTSTRAP PIPELINE ====================


def evaluate_dataset_enrichment(
    binfo: Dict[str, Any],
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    y_all = binfo["y_true"]
    pids_all = binfo["prot_ids"]
    uniq_p, cluster_inv_all = np.unique(pids_all, return_inverse=True)
    n_clusters_all = len(uniq_p)

    # Pre-generate shared bootstrap weight matrix:
    # - Multi-protein benchmarks (K > 1): wild-type protein-cluster bootstrap (`W_boot [B, K]`)
    # - Single-protein TP53 (K == 1): variant-level bootstrap (`W_boot [B, N]`)
    rng = np.random.default_rng(seed)
    if n_clusters_all > 1:
        boot_unit = f"wild_type_protein_cluster_K{n_clusters_all}"
        n_units = n_clusters_all
        unit_inv_all = cluster_inv_all
    else:
        boot_unit = f"variant_single_protein_N{len(y_all)}"
        n_units = len(y_all)
        unit_inv_all = np.arange(len(y_all), dtype=np.int64)

    W_point = np.ones((1, n_units), dtype=np.float64)
    W_boot = np.zeros((n_boot, n_units), dtype=np.float64)
    for b in range(n_boot):
        picks = rng.integers(0, n_units, size=n_units)
        np.add.at(W_boot[b], picks, 1.0)
    W_all = np.vstack([W_point, W_boot])  # [1 + n_boot, n_units]

    # Sign convention audit & full-dataset correlation sanity check
    sign_audit: Dict[str, Any] = {}
    engines: Dict[str, Tuple[np.ndarray, VectorizedEnrichmentEngine]] = {}
    ts_pred_full: Optional[np.ndarray] = None

    for mkey, mlabel, pred_vec, calibrated, overlaps_protherm, src_desc, sgn_applied in binfo["methods"]:
        ok = np.isfinite(y_all) & np.isfinite(pred_vec)
        yt = y_all[ok]
        yp = pred_vec[ok]
        pcc, _ = pearsonr(yt, yp)
        rho, _ = spearmanr(yt, yp)
        assert pcc > 0.0, f"Sign convention error on {binfo['key']} / {mkey}: Pearson r = {pcc:.4f} <= 0!"
        auroc_lt0 = float(roc_auc_score((yt < 0.0).astype(int), -yp))
        sign_audit[mkey] = {
            "label": mlabel,
            "source": src_desc,
            "sign_multiplier_to_folding": int(sgn_applied),
            "calibrated_kcal_mol": bool(calibrated),
            "protherm_training_overlap": bool(overlaps_protherm),
            "n_valid": int(ok.sum()),
            "pearson_r_folding": round(float(pcc), 5),
            "spearman_rho_folding": round(float(rho), 5),
            "auroc_any_stabilizing_lt0": round(auroc_lt0, 5),
            "verified_more_negative_is_more_stabilizing": True,
        }
        eng = VectorizedEnrichmentEngine(yt, yp, unit_inv_all[ok], n_units)
        for _, _, cut, incl in THRESHOLDS:
            eng.register_threshold(yt, yp, unit_inv_all[ok], cut, incl)
        engines[mkey] = (ok, eng)
        if mkey == "thermostate":
            ts_pred_full = pred_vec

    assert ts_pred_full is not None

    thresholds_out: Dict[str, Any] = {}
    for tkey, tdesc, cut, incl in THRESHOLDS:
        pos_full = make_stabilizing_mask(y_all, cut, incl)
        n_pos_full = int(pos_full.sum())
        base_rate_full = float(n_pos_full) / float(len(y_all))

        # Global Pool Ranking across all methods
        global_methods_out: Dict[str, Any] = {}
        paired_delta_out: Dict[str, Any] = {}

        ok_ts, eng_ts_full = engines["thermostate"]
        ev_ts_full = eng_ts_full.evaluate_weights(W_all, cut, incl)

        for mkey, mlabel, pred_vec, calibrated, overlaps_protherm, _, _ in binfo["methods"]:
            ok_m, eng_m = engines[mkey]
            ev = eng_m.evaluate_weights(W_all, cut, incl)

            rec_g = {
                "label": mlabel,
                "protherm_training_overlap": bool(overlaps_protherm),
                "n_valid": int(round(ev["n_total"][0])),
                "n_stabilizing_true": int(round(ev["n_pos"][0])),
                "base_rate": round(float(ev["base_rate"][0]), 5),
                "ef_theoretical_max_5pct": round(
                    float(min(ev["n_pos"][0], ev["k_5pct"][0]) / (ev["k_5pct"][0] * ev["base_rate"][0])), 4
                ) if ev["base_rate"][0] > 0 else None,
                "ef_theoretical_max_10pct": round(
                    float(min(ev["n_pos"][0], ev["k_10pct"][0]) / (ev["k_10pct"][0] * ev["base_rate"][0])), 4
                ) if ev["base_rate"][0] > 0 else None,
                "k_selected_5pct": int(round(ev["k_5pct"][0])),
                "hits_5pct": round(float(ev["hits_5pct"][0]), 2),
                "k_selected_10pct": int(round(ev["k_10pct"][0])),
                "hits_10pct": round(float(ev["hits_10pct"][0]), 2),
                "precision_top5pct": ci95_summary(ev["precision_5pct"][0], ev["precision_5pct"][1:], digits=4),
                "precision_top10pct": ci95_summary(ev["precision_10pct"][0], ev["precision_10pct"][1:], digits=4),
                "ef_top5pct": ci95_summary(ev["ef_5pct"][0], ev["ef_5pct"][1:], digits=4),
                "ef_top10pct": ci95_summary(ev["ef_10pct"][0], ev["ef_10pct"][1:], digits=4),
                "mean_ddg_exp_top5pct_kcal": ci95_summary(ev["mean_ddg_5pct"][0], ev["mean_ddg_5pct"][1:], digits=4),
                "mean_ddg_exp_top10pct_kcal": ci95_summary(ev["mean_ddg_10pct"][0], ev["mean_ddg_10pct"][1:], digits=4),
                "mean_ddg_exp_dataset_kcal": round(float(ev["mean_ddg_all"][0]), 4),
                "auroc_stabilizing": ci95_summary(ev["auroc"][0], ev["auroc"][1:], digits=4),
                "auprc_stabilizing": ci95_summary(ev["auprc"][0], ev["auprc"][1:], digits=4),
                "auprc_fold_over_base_rate": ci95_summary(ev["auprc_fold"][0], ev["auprc_fold"][1:], digits=4),
            }
            global_methods_out[mkey] = rec_g

            # Paired difference: ThermoState minus Comparator on identical valid observations & resamples
            if mkey != "thermostate":
                if np.array_equal(ok_m, ok_ts):
                    ev_ts_pair = ev_ts_full
                else:
                    eng_ts_sub = VectorizedEnrichmentEngine(y_all[ok_m], ts_pred_full[ok_m], unit_inv_all[ok_m], n_units)
                    eng_ts_sub.register_threshold(y_all[ok_m], ts_pred_full[ok_m], unit_inv_all[ok_m], cut, incl)
                    ev_ts_pair = eng_ts_sub.evaluate_weights(W_all, cut, incl)

                paired_delta_out[mkey] = {
                    "comparator_label": mlabel,
                    "protherm_training_overlap": bool(overlaps_protherm),
                    "n_shared": int(ok_m.sum()),
                    "delta_precision_top5pct": ci95_summary(
                        ev_ts_pair["precision_5pct"][0] - ev["precision_5pct"][0],
                        ev_ts_pair["precision_5pct"][1:] - ev["precision_5pct"][1:],
                    ),
                    "delta_precision_top10pct": ci95_summary(
                        ev_ts_pair["precision_10pct"][0] - ev["precision_10pct"][0],
                        ev_ts_pair["precision_10pct"][1:] - ev["precision_10pct"][1:],
                    ),
                    "delta_ef_top5pct": ci95_summary(
                        ev_ts_pair["ef_5pct"][0] - ev["ef_5pct"][0],
                        ev_ts_pair["ef_5pct"][1:] - ev["ef_5pct"][1:],
                    ),
                    "delta_ef_top10pct": ci95_summary(
                        ev_ts_pair["ef_10pct"][0] - ev["ef_10pct"][0],
                        ev_ts_pair["ef_10pct"][1:] - ev["ef_10pct"][1:],
                    ),
                    # Note: negative delta_mean_ddg_exp means ThermoState selects MORE stabilizing variants!
                    "delta_mean_ddg_exp_top5pct_kcal": ci95_summary(
                        ev_ts_pair["mean_ddg_5pct"][0] - ev["mean_ddg_5pct"][0],
                        ev_ts_pair["mean_ddg_5pct"][1:] - ev["mean_ddg_5pct"][1:],
                    ),
                    "delta_mean_ddg_exp_top10pct_kcal": ci95_summary(
                        ev_ts_pair["mean_ddg_10pct"][0] - ev["mean_ddg_10pct"][0],
                        ev_ts_pair["mean_ddg_10pct"][1:] - ev["mean_ddg_10pct"][1:],
                    ),
                    "delta_auroc": ci95_summary(
                        ev_ts_pair["auroc"][0] - ev["auroc"][0],
                        ev_ts_pair["auroc"][1:] - ev["auroc"][1:],
                    ),
                    "delta_auprc": ci95_summary(
                        ev_ts_pair["auprc"][0] - ev["auprc"][0],
                        ev_ts_pair["auprc"][1:] - ev["auprc"][1:],
                    ),
                }

        # Per-Protein Ranking across proteins with `>= 10` measured variants & `>= 1` stabilizing hit
        qual_prots: List[str] = []
        for pid in uniq_p:
            m_p = pids_all == pid
            if int(m_p.sum()) >= 10 and int(pos_full[m_p].sum()) >= 1:
                qual_prots.append(str(pid))
        n_qual = len(qual_prots)

        per_protein_methods_out: Dict[str, Any] = {}
        if n_qual >= 1:
            if n_qual > 1:
                rng_pp = np.random.default_rng(seed)
                pp_picks = rng_pp.integers(0, n_qual, size=(n_boot, n_qual))
            else:
                pp_picks = None

            pp_metric_keys = [
                "base_rate",
                "precision_5pct",
                "ef_5pct",
                "mean_ddg_5pct",
                "precision_10pct",
                "ef_10pct",
                "mean_ddg_10pct",
                "top1_hit_rate",
                "top1_mean_ddg",
                "top3_any_hit_rate",
                "top3_precision",
                "top3_mean_ddg",
                "auroc",
                "auprc",
                "auprc_fold",
            ]

            for mkey, mlabel, pred_vec, calibrated, overlaps_protherm, _, _ in binfo["methods"]:
                rows_pp: List[Dict[str, float]] = []
                used_prots: List[str] = []
                for pid in qual_prots:
                    m_p = (pids_all == pid) & np.isfinite(y_all) & np.isfinite(pred_vec)
                    if int(m_p.sum()) >= 10 and int(make_stabilizing_mask(y_all[m_p], cut, incl).sum()) >= 1:
                        rows_pp.append(compute_single_protein_metrics(y_all[m_p], pred_vec[m_p], cut, incl))
                        used_prots.append(pid)

                k_used = len(rows_pp)
                if k_used == 0:
                    continue

                if k_used == 1 and n_clusters_all == 1:
                    # Single-protein benchmark (TP53): derive Top-1/Top-3 bootstrap CIs via variant resamples
                    m_p = (pids_all == used_prots[0]) & np.isfinite(y_all) & np.isfinite(pred_vec)
                    yt_1 = y_all[m_p]
                    yp_1 = pred_vec[m_p]
                    pt_stats = rows_pp[0]
                    rng_1 = np.random.default_rng(seed)
                    boot_dicts: Dict[str, List[float]] = {mk: [] for mk in pp_metric_keys}
                    for _ in range(n_boot):
                        pick_v = rng_1.integers(0, len(yt_1), size=len(yt_1))
                        if int(make_stabilizing_mask(yt_1[pick_v], cut, incl).sum()) >= 1:
                            st_b = compute_single_protein_metrics(yt_1[pick_v], yp_1[pick_v], cut, incl)
                            for mk in pp_metric_keys:
                                boot_dicts[mk].append(st_b[mk])
                    rec_pp = {
                        "label": mlabel,
                        "protherm_training_overlap": bool(overlaps_protherm),
                        "n_qualifying_proteins": 1,
                        "mean_protein_base_rate": round(float(pt_stats["base_rate"]), 4),
                        "precision_top5pct": ci95_summary(pt_stats["precision_5pct"], np.array(boot_dicts["precision_5pct"])),
                        "precision_top10pct": ci95_summary(pt_stats["precision_10pct"], np.array(boot_dicts["precision_10pct"])),
                        "ef_top5pct_macro": ci95_summary(pt_stats["ef_5pct"], np.array(boot_dicts["ef_5pct"])),
                        "ef_top10pct_macro": ci95_summary(pt_stats["ef_10pct"], np.array(boot_dicts["ef_10pct"])),
                        "ef_top5pct_ratio_of_means": round(float(pt_stats["ef_5pct"]), 4),
                        "ef_top10pct_ratio_of_means": round(float(pt_stats["ef_10pct"]), 4),
                        "mean_ddg_exp_top5pct_kcal": ci95_summary(pt_stats["mean_ddg_5pct"], np.array(boot_dicts["mean_ddg_5pct"])),
                        "mean_ddg_exp_top10pct_kcal": ci95_summary(pt_stats["mean_ddg_10pct"], np.array(boot_dicts["mean_ddg_10pct"])),
                        "top1_hit_rate": ci95_summary(pt_stats["top1_hit_rate"], np.array(boot_dicts["top1_hit_rate"])),
                        "top1_mean_ddg_exp_kcal": ci95_summary(pt_stats["top1_mean_ddg"], np.array(boot_dicts["top1_mean_ddg"])),
                        "top3_any_hit_rate": ci95_summary(pt_stats["top3_any_hit_rate"], np.array(boot_dicts["top3_any_hit_rate"])),
                        "top3_precision": ci95_summary(pt_stats["top3_precision"], np.array(boot_dicts["top3_precision"])),
                        "top3_mean_ddg_exp_kcal": ci95_summary(pt_stats["top3_mean_ddg"], np.array(boot_dicts["top3_mean_ddg"])),
                        "auroc_stabilizing": ci95_summary(pt_stats["auroc"], np.array(boot_dicts["auroc"])),
                        "auprc_stabilizing": ci95_summary(pt_stats["auprc"], np.array(boot_dicts["auprc"])),
                        "auprc_fold_over_base_rate": ci95_summary(pt_stats["auprc_fold"], np.array(boot_dicts["auprc_fold"])),
                    }
                else:
                    mat_pp = {mk: np.array([r[mk] for r in rows_pp], dtype=np.float64) for mk in pp_metric_keys}
                    if k_used == n_qual and pp_picks is not None:
                        picks_use = pp_picks
                    else:
                        rng_sub = np.random.default_rng(seed)
                        picks_use = rng_sub.integers(0, k_used, size=(n_boot, k_used))

                    def _macro_ci(arr_1d: np.ndarray) -> Dict[str, Any]:
                        pt = float(np.nanmean(arr_1d))
                        bs_mat = arr_1d[picks_use]  # [n_boot, k_used]
                        with np.errstate(invalid="ignore"):
                            bs_means = np.nanmean(bs_mat, axis=1)
                        return ci95_summary(pt, bs_means, digits=4)

                    mean_br = float(np.mean(mat_pp["base_rate"]))
                    rec_pp = {
                        "label": mlabel,
                        "protherm_training_overlap": bool(overlaps_protherm),
                        "n_qualifying_proteins": int(k_used),
                        "mean_protein_base_rate": round(mean_br, 4),
                        "precision_top5pct": _macro_ci(mat_pp["precision_5pct"]),
                        "precision_top10pct": _macro_ci(mat_pp["precision_10pct"]),
                        "ef_top5pct_macro": _macro_ci(mat_pp["ef_5pct"]),
                        "ef_top10pct_macro": _macro_ci(mat_pp["ef_10pct"]),
                        "ef_top5pct_ratio_of_means": round(float(np.mean(mat_pp["precision_5pct"]) / mean_br), 4) if mean_br > 0 else None,
                        "ef_top10pct_ratio_of_means": round(float(np.mean(mat_pp["precision_10pct"]) / mean_br), 4) if mean_br > 0 else None,
                        "mean_ddg_exp_top5pct_kcal": _macro_ci(mat_pp["mean_ddg_5pct"]),
                        "mean_ddg_exp_top10pct_kcal": _macro_ci(mat_pp["mean_ddg_10pct"]),
                        "top1_hit_rate": _macro_ci(mat_pp["top1_hit_rate"]),
                        "top1_mean_ddg_exp_kcal": _macro_ci(mat_pp["top1_mean_ddg"]),
                        "top3_any_hit_rate": _macro_ci(mat_pp["top3_any_hit_rate"]),
                        "top3_precision": _macro_ci(mat_pp["top3_precision"]),
                        "top3_mean_ddg_exp_kcal": _macro_ci(mat_pp["top3_mean_ddg"]),
                        "auroc_stabilizing": _macro_ci(mat_pp["auroc"]),
                        "auprc_stabilizing": _macro_ci(mat_pp["auprc"]),
                        "auprc_fold_over_base_rate": _macro_ci(mat_pp["auprc_fold"]),
                    }
                per_protein_methods_out[mkey] = rec_pp

        thresholds_out[tkey] = {
            "threshold_definition": tdesc,
            "n_total": int(len(y_all)),
            "n_stabilizing_true": n_pos_full,
            "base_rate": round(base_rate_full, 5),
            "n_qualifying_proteins_ge10_ge1pos": int(n_qual),
            "qualifying_proteins": qual_prots,
            "global_pool_ranking": global_methods_out,
            "paired_thermostate_minus_comparator_global": paired_delta_out,
            "per_protein_ranking": per_protein_methods_out,
        }

    # Optional regime stratification on FireProt-HF (Functional pockets & High-D_KL Q75)
    strata_out: Dict[str, Any] = {}
    if "extra_strata" in binfo:
        for skey, smask in binfo["extra_strata"].items():
            sub_info = {
                "key": f"{binfo['key']}__{skey}",
                "title": f"{binfo['title']} — Stratum: {skey}",
                "n_variants": int(smask.sum()),
                "y_true": y_all[smask],
                "prot_ids": pids_all[smask],
                "methods": [
                    (mk, ml, pv[smask], cal, ov, sd, sg)
                    for (mk, ml, pv, cal, ov, sd, sg) in binfo["methods"]
                ],
                "overlap_notes": binfo["overlap_notes"],
            }
            # Evaluate global pool metrics on each stratum (note: ZS-ESM2 can have negative r on frustrated pockets!)
            strata_out[skey] = _evaluate_stratum_global_only(sub_info, n_boot=n_boot, seed=seed)

    out_dict: Dict[str, Any] = {
        "title": binfo["title"],
        "n_variants": int(len(y_all)),
        "n_wild_type_proteins": int(n_clusters_all),
        "bootstrap_protocol": {
            "n_replicates": int(n_boot),
            "seed": int(seed),
            "resampling_unit": boot_unit,
        },
        "overlap_notes": binfo["overlap_notes"],
        "sign_convention_audit": sign_audit,
        "thresholds": thresholds_out,
    }
    if strata_out:
        out_dict["functional_and_frustration_strata"] = strata_out
    return out_dict


def _evaluate_stratum_global_only(sub_info: Dict[str, Any], n_boot: int = 2000, seed: int = 2027) -> Dict[str, Any]:
    y_s = sub_info["y_true"]
    p_s = sub_info["prot_ids"]
    uniq_p, c_inv = np.unique(p_s, return_inverse=True)
    n_c = len(uniq_p)
    rng = np.random.default_rng(seed)
    W_all = np.zeros((1 + n_boot, n_c), dtype=np.float64)
    W_all[0, :] = 1.0
    for b in range(n_boot):
        picks = rng.integers(0, n_c, size=n_c)
        np.add.at(W_all[1 + b], picks, 1.0)

    out_t: Dict[str, Any] = {}
    for tkey, tdesc, cut, incl in THRESHOLDS:
        m_out: Dict[str, Any] = {}
        for mkey, mlabel, pv, _, ov, _, _ in sub_info["methods"]:
            ok = np.isfinite(y_s) & np.isfinite(pv)
            eng = VectorizedEnrichmentEngine(y_s[ok], pv[ok], c_inv[ok], n_c)
            eng.register_threshold(y_s[ok], pv[ok], c_inv[ok], cut, incl)
            ev = eng.evaluate_weights(W_all, cut, incl)
            m_out[mkey] = {
                "label": mlabel,
                "n_valid": int(round(ev["n_total"][0])),
                "n_stabilizing_true": int(round(ev["n_pos"][0])),
                "base_rate": round(float(ev["base_rate"][0]), 5),
                "precision_top5pct": ci95_summary(ev["precision_5pct"][0], ev["precision_5pct"][1:]),
                "precision_top10pct": ci95_summary(ev["precision_10pct"][0], ev["precision_10pct"][1:]),
                "ef_top5pct": ci95_summary(ev["ef_5pct"][0], ev["ef_5pct"][1:]),
                "ef_top10pct": ci95_summary(ev["ef_10pct"][0], ev["ef_10pct"][1:]),
                "mean_ddg_exp_top5pct_kcal": ci95_summary(ev["mean_ddg_5pct"][0], ev["mean_ddg_5pct"][1:]),
                "mean_ddg_exp_top10pct_kcal": ci95_summary(ev["mean_ddg_10pct"][0], ev["mean_ddg_10pct"][1:]),
                "auroc_stabilizing": ci95_summary(ev["auroc"][0], ev["auroc"][1:]),
                "auprc_stabilizing": ci95_summary(ev["auprc"][0], ev["auprc"][1:]),
                "auprc_fold_over_base_rate": ci95_summary(ev["auprc_fold"][0], ev["auprc_fold"][1:]),
            }
        out_t[tkey] = {
            "threshold_definition": tdesc,
            "n_variants": int(len(y_s)),
            "n_clusters": int(n_c),
            "global_pool_ranking": m_out,
        }
    return out_t


def print_concise_summary_tables(report: Dict[str, Any]) -> None:
    """Print clean console summary tables across all 5 benchmarks and key thresholds."""
    for bkey, bdata in report["benchmarks"].items():
        print("\n" + "=" * 116)
        print(f"BENCHMARK: {bdata['title']} (N = {bdata['n_variants']}, K = {bdata['n_wild_type_proteins']})")
        print("=" * 116)
        for tkey in ("strict_le_neg0p5", "any_lt_0p0", "very_strict_le_neg1p0"):
            tdata = bdata["thresholds"][tkey]
            print(
                f"\n  [Threshold: {tdata['threshold_definition']}] "
                f"True Hits = {tdata['n_stabilizing_true']}/{tdata['n_total']} "
                f"(BaseRate = {100.0 * tdata['base_rate']:.2f}%), K_qual = {tdata['n_qualifying_proteins_ge10_ge1pos']}"
            )
            print(
                f"  {'Method':38s} | {'Prec@5%':>8s} | {'EF@5% [95% CI]':>21s} | {'Prec@10%':>8s} | "
                f"{'EF@10% [95% CI]':>21s} | {'<ddG>@5%':>8s} | {'<ddG>@10%':>9s} | {'AUROC':>6s} | {'AUPRC(xBR)':>11s}"
            )
            print("  " + "-" * 150)
            for mkey, gm in tdata["global_pool_ranking"].items():
                ef5 = gm["ef_top5pct"]
                ef10 = gm["ef_top10pct"]
                p5 = gm["precision_top5pct"]["point"]
                p10 = gm["precision_top10pct"]["point"]
                d5 = gm["mean_ddg_exp_top5pct_kcal"]["point"]
                d10 = gm["mean_ddg_exp_top10pct_kcal"]["point"]
                auc = gm["auroc_stabilizing"]["point"]
                ap = gm["auprc_stabilizing"]["point"]
                apf = gm["auprc_fold_over_base_rate"]["point"]
                print(
                    f"  {gm['label'][:38]:38s} | {100*p5:7.1f}% | "
                    f"{ef5['point']:5.2f}x [{ef5['ci95_low']:4.2f},{ef5['ci95_high']:5.2f}] | "
                    f"{100*p10:7.1f}% | {ef10['point']:5.2f}x [{ef10['ci95_low']:4.2f},{ef10['ci95_high']:5.2f}] | "
                    f"{d5:+8.3f} | {d10:+9.3f} | {auc:6.3f} | {ap:5.3f}({apf:4.2f}x)"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Top-5% / Top-10% Stabilizing Mutation Discovery & Enrichment Audit")
    parser.add_argument("--n-boot", type=int, default=2000, help="Number of bootstrap replicates (default: 2000)")
    parser.add_argument("--seed", type=int, default=2027, help="Random seed for protein-cluster bootstrap (default: 2027)")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device ID when extracting supplemental Mega-Scale baselines")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(RES_DIR / "r3_stabilizing_enrichment_audit.json"),
        help="Output path for verified JSON report",
    )
    args = parser.parse_args()

    t_start = time.time()
    verify_vectorized_enrichment_engine()
    print("[Self-Test] Vectorized tie-aware Top-k, AUROC, and AUPRC bootstrap engine verified (< 1e-13 parity).")

    supp = extract_or_load_h100_supplement(BASE_DIR, gpu_id=args.gpu)
    benchmarks = assemble_benchmarks(RES_DIR, supp)

    report: Dict[str, Any] = {
        "audit_id": "R3-M7-S1_and_R1-M2-S2_stabilizing_mutation_enrichment_audit",
        "folding_sign_convention": "ddG = dG_folding(MT) - dG_folding(WT) < 0 denotes stabilizing mutations",
        "bootstrap_replicates": int(args.n_boot),
        "bootstrap_seed": int(args.seed),
        "per_protein_qualification_rule": "n_measured_variants >= 10 and n_true_stabilizing_variants >= 1 at evaluated threshold",
        "benchmarks": {},
    }

    for binfo in benchmarks:
        t_b = time.time()
        print(f"[Evaluate] Running {args.n_boot}-rep bootstrap enrichment audit on {binfo['key']} (N={binfo['n_variants']})...")
        report["benchmarks"][binfo["key"]] = evaluate_dataset_enrichment(
            binfo, n_boot=args.n_boot, seed=args.seed
        )
        print(f"[Evaluate] Finished {binfo['key']} in {time.time() - t_b:.2f}s.")

    report["runtime_seconds"] = round(time.time() - t_start, 2)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[Done] Saved complete stabilizing-mutation enrichment audit to {out_p} ({out_p.stat().st_size} bytes).")
    print_concise_summary_tables(report)


if __name__ == "__main__":
    main()
