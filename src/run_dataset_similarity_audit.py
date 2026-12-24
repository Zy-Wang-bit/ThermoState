"""
Exhaustive Pairwise Sequence-Identity and 3D Structural-Similarity (TM-align) Audit
Between the 243 Mega-Scale Development Scaffolds and All External / Held-Out Evaluation
Benchmarks (Blind S669 [94 proteins], Paired-Crystal Ssym [15 wild-type scaffolds],
Held-Out FireProt-HF [70 proteins], Human TP53 [2OCJ chain A, 1 protein], and Held-Out
Mega-Scale Test [28 scaffolds]), Followed by Strict Dual-Independence Stratified
Evaluations of ThermoState (5-Fold), SPURS, and ThermoMPNN.

Reproducible evaluation script for Supplementary Note S7 and Table S8:
  1. Verifies exact scaffold membership of the 243 Mega-Scale development wild-type
     scaffolds (`mega_train` [214] + `mega_val` [29] == `fold_scaffolds_5fold.json` [243]),
     confirming zero exact `prot_id` or full-sequence overlap with any evaluation cohort and
     explicitly auditing 4-character PDB-ID overlap across all benchmarks.
  2. Parses exact model-input polypeptide coordinates and sequences (`20 canonical AAs + MSE -> M`
     with resolved C_alpha atoms, asserting 100% sequence equality against processed benchmark
     tables and explicitly logging single-chain ID remapping such as `1HK0_A -> PDB chain X`),
     and runs a dedicated `MODRES` modified-residue sensitivity audit across all chains containing
     covalently incorporated modified amino acids with C_alpha atoms (`1G3P_A`, `1IR3_A`, `3K82_A`,
     `4HE7_A` in S669; `1ONC_A` in FireProt-HF) as well as all 342 mutant crystal structures in
     `ssym_inv`.
  3. Computes all `208 x 243 = 50,544` pairwise sequence alignments via `Bio.Align.PairwiseAligner`
     with `BLOSUM62` and standard NCBI BLASTP affine gap penalties (`open = -11.0`, `extend = -1.0`)
     in both global (Needleman-Wunsch) and local (Smith-Waterman) modes, documenting every exact
     numerator and denominator:
       - `seqid_global_query = N_ident_global / L_q` (query-normalized global sequence identity)
       - `seqid_global_aln_cols = N_ident_global / L_aln_cols_global`, where
         `L_aln_cols_global = L_q + L_t - N_aligned_pairs_global` (EMBOSS `needle` column identity)
       - `seqid_local_sw_domain = N_ident_local / max(q_span, t_span)` for non-trivial local domain
         alignments (`SW_score >= 45.0` and `max(q_span, t_span) >= 30`, else `0.0`; exact codebase
         domain-homology definition matching `src/prepare_s669_dual3d_and_fireprot.py`)
       - `seqid_strict_dual_max = max(seqid_global_query, seqid_local_sw_domain)` (enforcing BOTH
         full-query global `<25%` and local domain `<25%` simultaneously)
       - `seqid_tmalign_struct_shorter = N_ident_tmalign / min(L_q, L_t)` (3D structurally superposed
         identical residue pairs from `TM-align` normalized by the shorter chain length `min(L_q, L_t)`)
       - Plus diagnostic unthresholded shorter-chain / local denominators (`seqid_local_query`,
         `seqid_local_aln_cols_floor40`, `seqid_local_shorter_raw`, `seqid_global_shorter_raw`).
  4. Computes all `50,544` pairwise 3D `TM-align` superpositions via the C++ `tmtools` binding
     (running an automated startup unit test on an embedded 60-aa / 240-aa subchain to verify
     `tm_norm_chain1 == TM_norm_query [1/L_q]` and `tm_norm_chain2 == TM_norm_train [1/L_t]`),
     reporting `TM_norm_query`, `TM_norm_train`, and `TM_max = max(TM_norm_query, TM_norm_train)`
     alongside argument-order-symmetrized `max(tm_align(q, t), tm_align(t, q))` sensitivity checks.
  5. Evaluates `ThermoState (5-Fold)` vs `SPURS` and `ThermoMPNN` across `All`, `Stratum 1`
     (`Max SeqID < 0.25 AND Max TM_norm_query < 0.50`), and `Stratum 2` (`Max SeqID < 0.25 AND
     Max(TM_norm_query, TM_norm_train) < 0.50`) on Dual-3D S669 (plus Single-Backbone S669 control),
     Paired-Crystal Ssym, and Held-Out FireProt-HF (plus Mega-Scale Test & TP53 references), using
     2,000-replicate paired wild-type protein-cluster bootstrap 95% CIs (`seed = 2027`) and
     per-mutation collapsed bidirectional Wilcoxon signed-rank sensitivity checks (eliminating `2N`
     directional pseudoreplication).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from scipy.special import log_ndtr
from scipy.stats import rankdata, spearmanr, wilcoxon

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
PROC_DIR = BASE_DIR / "data" / "processed"
RES_DIR = BASE_DIR / "results"
PDB_DIR = BASE_DIR / "pdb"

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA20 = set(AA_ALPHABET)
STD_AA3_TO_1 = {k.strip().upper(): v.strip().upper() for k, v in protein_letters_3to1.items()}
STD_AA3_TO_1["MSE"] = "M"


def _import_tm_align(extra_tmtools_path: Optional[str] = None):
    if extra_tmtools_path and Path(extra_tmtools_path).exists():
        if extra_tmtools_path not in sys.path:
            sys.path.insert(0, extra_tmtools_path)
    env_p = os.environ.get("THERMO_TMTOOLS_PYTHONPATH", "")
    if env_p and Path(env_p).exists() and env_p not in sys.path:
        sys.path.insert(0, env_p)
    try:
        from tmtools import tm_align  # type: ignore

        return tm_align
    except ImportError as exc:
        raise ImportError(
            "Could not import `tmtools` (exact C++ TM-align binding). Install via "
            "`pip install --no-deps --target /tmp/py_tmtools tmtools` and run with "
            "`PYTHONPATH=/tmp/py_tmtools` or `--tmtools-path /tmp/py_tmtools`."
        ) from exc


def verify_tmtools_normalization_unit_test(tm_align_fn: Any) -> Dict[str, float]:
    """
    Startup invariant test: embed an exact 60-aa 3D helix inside a 240-aa 3D curve.
    Verifies `tm_norm_chain1` normalizes by `len(chain1) = L_q = 240` (-> 0.25)
    and `tm_norm_chain2` normalizes by `len(chain2) = L_t = 60` (-> 1.00).
    """
    t240 = np.arange(240, dtype=np.float64)
    coords240 = np.ascontiguousarray(
        np.column_stack([2.3 * np.cos(t240 * 1.7), 2.3 * np.sin(t240 * 1.7), 1.5 * t240]),
        dtype=np.float64,
    )
    seq240 = (AA_ALPHABET * 12)[:240]
    coords60 = np.ascontiguousarray(coords240[:60].copy(), dtype=np.float64)
    seq60 = seq240[:60]

    res = tm_align_fn(coords240, coords60, seq240, seq60)
    tm_c1 = float(res.tm_norm_chain1)
    tm_c2 = float(res.tm_norm_chain2)
    rmsd_v = float(res.rmsd)
    if not (abs(tm_c1 - 0.25) < 1e-6 and abs(tm_c2 - 1.0) < 1e-6 and rmsd_v < 1e-6):
        raise RuntimeError(
            f"tmtools normalization unit test failed: got tm_norm_chain1={tm_c1}, "
            f"tm_norm_chain2={tm_c2}, rmsd={rmsd_v}"
        )
    return {"tm_norm_chain1_L240": tm_c1, "tm_norm_chain2_L60": tm_c2, "rmsd": rmsd_v}


# ==================== PDB & MODRES STRUCTURE PARSING ====================


def resolve_pdb_path(pdb_path_str: str, base_dir: Path = BASE_DIR) -> Path:
    p = Path(pdb_path_str)
    if p.exists():
        return p
    parts = p.parts
    if "pdb" in parts:
        idx = parts.index("pdb")
        cand = base_dir / Path(*parts[idx:])
        if cand.exists():
            return cand
    raise FileNotFoundError(f"PDB file not found: {pdb_path_str} (resolved against {base_dir})")


def parse_modres_aa_map(pdb_path: Path) -> Dict[Tuple[str, str, int, str], str]:
    """Parse PDB MODRES header records mapping `(chain_id, resname, resseq, icode) -> parent_aa`."""
    modres_aa: Dict[Tuple[str, str, int, str], str] = {}
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("MODRES"):
                rname = line[12:15].strip().upper()
                ch_m = line[16].strip()
                seq_s = line[18:22].strip()
                if not seq_s:
                    continue
                try:
                    seqnum = int(seq_s)
                except ValueError:
                    continue
                icode = line[22].strip() if len(line) > 22 else ""
                std_name = line[24:27].strip().upper()
                if std_name in STD_AA3_TO_1:
                    modres_aa[(ch_m, rname, seqnum, icode)] = STD_AA3_TO_1[std_name]
    return modres_aa


def load_chain_structure(
    pdb_path_str: str,
    requested_chain: str,
    expected_seq: Optional[str],
    parser: PDBParser,
    base_dir: Path = BASE_DIR,
) -> Dict[str, Any]:
    """
    Parse both canonical model-input sequence/CA coordinates (`20 standard AAs + MSE -> M`)
    and `MODRES`-inclusive polypeptide sequence/CA coordinates from the first model of `pdb_path`.
    Explicitly logs single-chain ID remapping (e.g. `1HK0_A` -> single PDB chain `X`) and asserts
    exact sequence equality with `expected_seq`.
    """
    pdb_path = resolve_pdb_path(pdb_path_str, base_dir=base_dir)
    modres_map = parse_modres_aa_map(pdb_path)
    struct = parser.get_structure(pdb_path.stem, str(pdb_path))
    model = next(struct.get_models())

    req_ch = str(requested_chain).strip()
    target_chain = None
    remapped_note: Optional[str] = None
    if req_ch in model:
        target_chain = model[req_ch]
    else:
        for ch in model:
            if ch.id.strip().upper() == req_ch.upper():
                target_chain = ch
                remapped_note = f"case_insensitive_match:{req_ch}->{ch.id}"
                break
        if target_chain is None:
            chains = list(model.get_chains())
            if len(chains) == 1:
                target_chain = chains[0]
                remapped_note = f"single_chain_pdb_remap:{req_ch}->{target_chain.id}"
            else:
                raise KeyError(
                    f"Requested chain '{req_ch}' not found in multi-chain PDB {pdb_path} "
                    f"(available: {[c.id for c in chains]})"
                )

    actual_ch = target_chain.id.strip()
    canon_seq_chars: List[str] = []
    canon_ca: List[np.ndarray] = []
    resolved_seq_chars: List[str] = []
    resolved_ca: List[np.ndarray] = []
    modres_records: List[Dict[str, Any]] = []

    polymer_res_ids_before_ter: Optional[set] = None
    ter_seen = False
    pre_ter_keys: set = set()
    all_chains = list(model.get_chains())
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("TER"):
                ch_t = line[21].strip() if len(line) >= 22 else ""
                if ch_t == actual_ch or (not ch_t and len(all_chains) == 1):
                    ter_seen = True
                    break
            elif line.startswith(("ATOM  ", "HETATM")):
                ch_l = line[21].strip()
                if ch_l == actual_ch:
                    rname_l = line[17:20].strip().upper()
                    try:
                        rseq_l = int(line[22:26].strip())
                    except ValueError:
                        continue
                    icode_l = line[26].strip() if len(line) > 26 else ""
                    pre_ter_keys.add((rname_l, rseq_l, icode_l))
    if ter_seen and pre_ter_keys:
        polymer_res_ids_before_ter = pre_ter_keys

    for res in target_chain:
        hetflag, resseq, icode = res.id
        rname = res.resname.strip().upper()
        icode_s = icode.strip()
        if "CA" not in res:
            continue
        ca_atom = res["CA"]
        if ca_atom.is_disordered():
            ca_atom = ca_atom.disordered_get()
        ca_xyz = ca_atom.coord.astype(np.float64)

        if hetflag == " " or rname == "MSE":
            aa = "M" if rname == "MSE" else seq1(rname, custom_map={"MSE": "M"})
            if aa in AA20:
                canon_seq_chars.append(aa)
                canon_ca.append(ca_xyz)
                resolved_seq_chars.append(aa)
                resolved_ca.append(ca_xyz)
        else:
            m_key = (actual_ch, rname, int(resseq), icode_s)
            if m_key in modres_map:
                if polymer_res_ids_before_ter is None or (rname, int(resseq), icode_s) in polymer_res_ids_before_ter:
                    p_aa = modres_map[m_key]
                    if p_aa in AA20:
                        modres_records.append(
                            {
                                "resname": rname,
                                "auth_seq_id": int(resseq),
                                "icode": icode_s,
                                "parent_aa": p_aa,
                                "resolved_idx": len(resolved_seq_chars),
                            }
                        )
                        resolved_seq_chars.append(p_aa)
                        resolved_ca.append(ca_xyz)

    canon_seq = "".join(canon_seq_chars)
    resolved_seq = "".join(resolved_seq_chars)
    if expected_seq is not None and canon_seq != expected_seq:
        raise ValueError(
            f"Canonical sequence mismatch for {pdb_path.name} chain {req_ch} (actual {actual_ch}): "
            f"parsed len={len(canon_seq)} != expected len={len(expected_seq)}"
        )

    return {
        "pdb_path": str(pdb_path),
        "pdb_id_4char": pdb_path.stem.upper()[:4],
        "requested_chain": req_ch,
        "actual_pdb_chain": actual_ch,
        "chain_remap_note": remapped_note,
        "seq_canonical": canon_seq,
        "ca_canonical": np.ascontiguousarray(np.stack(canon_ca, axis=0), dtype=np.float64),
        "L_canonical": len(canon_seq),
        "seq_resolved_modres": resolved_seq,
        "ca_resolved_modres": np.ascontiguousarray(np.stack(resolved_ca, axis=0), dtype=np.float64),
        "L_resolved_modres": len(resolved_seq),
        "modres_polypeptide_residues": modres_records,
    }


# ==================== PAIRWISE ALIGNMENT & TM-ALIGN WORKER ====================

_G_TRAIN: List[Tuple[str, str, np.ndarray]] = []
_G_ALN_GLOBAL: Optional[PairwiseAligner] = None
_G_ALN_LOCAL: Optional[PairwiseAligner] = None
_G_TM_ALIGN: Any = None


def _init_similarity_worker(train_items: List[Tuple[str, str, np.ndarray]], tmtools_path: Optional[str]) -> None:
    global _G_TRAIN, _G_ALN_GLOBAL, _G_ALN_LOCAL, _G_TM_ALIGN
    _G_TRAIN = train_items
    _G_TM_ALIGN = _import_tm_align(tmtools_path)

    bl62 = substitution_matrices.load("BLOSUM62")

    ag = PairwiseAligner()
    ag.mode = "global"
    ag.substitution_matrix = bl62
    ag.open_gap_score = -11.0
    ag.extend_gap_score = -1.0
    _G_ALN_GLOBAL = ag

    al = PairwiseAligner()
    al.mode = "local"
    al.substitution_matrix = bl62
    al.open_gap_score = -11.0
    al.extend_gap_score = -1.0
    _G_ALN_LOCAL = al


def _alignment_stats(aln: Any, sq: str, st: str, is_global: bool) -> Tuple[int, int, int, int, int]:
    """
    Extract exact counts from a Biopython PairwiseAligner alignment:
      - n_ident: exact identical aligned residue pairs
      - n_pairs: ungapped residue-to-residue aligned pairs
      - aln_cols: alignment column length including gaps (`Lq + Lt - n_pairs` for global;
                  `q_span + t_span - n_pairs` for local)
      - q_span: `q_end - q_start`
      - t_span: `t_end - t_start`
    """
    qb, tb = aln.aligned
    if len(qb) == 0:
        cols = (len(sq) + len(st)) if is_global else 0
        return 0, 0, cols, 0, 0
    n_ident = 0
    n_pairs = 0
    for (a0, a1), (b0, b1) in zip(qb, tb):
        n_pairs += int(a1 - a0)
        sub_q = sq[a0:a1]
        sub_t = st[b0:b1]
        n_ident += sum(1 for cq, ct in zip(sub_q, sub_t) if cq == ct)
    if is_global:
        q_span = len(sq)
        t_span = len(st)
        aln_cols = q_span + t_span - n_pairs
    else:
        q_span = int(qb[-1][1] - qb[0][0])
        t_span = int(tb[-1][1] - tb[0][0])
        aln_cols = q_span + t_span - n_pairs
    return n_ident, n_pairs, aln_cols, q_span, t_span


def _evaluate_query_against_243(task: Tuple[str, str, str, np.ndarray, int]) -> Dict[str, Any]:
    """
    Evaluate one external query protein `q` against all 243 Mega-Scale development scaffolds `t`.
    Returns both the exact per-protein nearest-neighbor maximum summary AND the full 243-element
    pairwise vectors for exact `P x 243` all-pairs distribution aggregation.
    """
    dataset_name, prot_id, sq, ca_q, n_muts = task
    Lq = len(sq)
    n_tr = len(_G_TRAIN)
    assert _G_ALN_GLOBAL is not None and _G_ALN_LOCAL is not None and _G_TM_ALIGN is not None

    arr_glob_q = np.empty(n_tr, dtype=np.float64)
    arr_glob_cols = np.empty(n_tr, dtype=np.float64)
    arr_glob_short = np.empty(n_tr, dtype=np.float64)
    arr_loc_sw_dom = np.empty(n_tr, dtype=np.float64)
    arr_loc_q = np.empty(n_tr, dtype=np.float64)
    arr_loc_short = np.empty(n_tr, dtype=np.float64)
    arr_loc_floor40 = np.empty(n_tr, dtype=np.float64)
    arr_dual_max = np.empty(n_tr, dtype=np.float64)
    arr_tm_struct_q = np.empty(n_tr, dtype=np.float64)
    arr_tm_struct_short = np.empty(n_tr, dtype=np.float64)
    arr_tm_struct_aln = np.empty(n_tr, dtype=np.float64)

    arr_tm_q = np.empty(n_tr, dtype=np.float64)
    arr_tm_t = np.empty(n_tr, dtype=np.float64)
    arr_tm_max = np.empty(n_tr, dtype=np.float64)
    arr_tm_q_sym = np.empty(n_tr, dtype=np.float64)
    arr_tm_t_sym = np.empty(n_tr, dtype=np.float64)
    arr_tm_max_sym = np.empty(n_tr, dtype=np.float64)
    arr_tm_order_diff = np.empty(n_tr, dtype=np.float64)

    best_glob_q_meta: Optional[Dict[str, Any]] = None
    best_loc_dom_meta: Optional[Dict[str, Any]] = None
    best_tm_q_meta: Optional[Dict[str, Any]] = None
    best_tm_t_meta: Optional[Dict[str, Any]] = None
    best_tm_max_meta: Optional[Dict[str, Any]] = None

    for j, (tid, st, ca_t) in enumerate(_G_TRAIN):
        Lt = len(st)
        minL = min(Lq, Lt)

        # 1. Global Needleman-Wunsch (BLOSUM62, -11/-1)
        aln_g = _G_ALN_GLOBAL.align(sq, st)[0]
        id_g, np_g, col_g, _, _ = _alignment_stats(aln_g, sq, st, is_global=True)
        gq = id_g / float(Lq)
        gc = id_g / float(col_g)
        gs = id_g / float(minL)
        arr_glob_q[j] = gq
        arr_glob_cols[j] = gc
        arr_glob_short[j] = gs

        if best_glob_q_meta is None or gq > best_glob_q_meta["seqid_global_query"]:
            best_glob_q_meta = {
                "closest_train_id": tid,
                "L_train": int(Lt),
                "n_ident_global": int(id_g),
                "n_aligned_pairs_global": int(np_g),
                "L_aln_cols_global": int(col_g),
                "nw_score": round(float(aln_g.score), 2),
                "seqid_global_query": round(gq, 6),
                "seqid_global_aln_cols": round(gc, 6),
            }

        # 2. Local Smith-Waterman (BLOSUM62, -11/-1)
        aln_l = _G_ALN_LOCAL.align(sq, st)[0]
        id_l, np_l, col_l, q_sp, t_sp = _alignment_stats(aln_l, sq, st, is_global=False)
        max_sp = max(q_sp, t_sp)
        sw_score = float(aln_l.score)
        lq = id_l / float(Lq)
        ls = id_l / float(minL)
        lf40 = id_l / float(max(col_l, min(minL, 40)))
        ldom = (id_l / float(max_sp)) if (sw_score >= 45.0 and max_sp >= 30) else 0.0

        arr_loc_q[j] = lq
        arr_loc_short[j] = ls
        arr_loc_floor40[j] = lf40
        arr_loc_sw_dom[j] = ldom
        arr_dual_max[j] = max(gq, ldom)

        if ldom > 0.0 and (best_loc_dom_meta is None or ldom > best_loc_dom_meta["seqid_local_sw_domain"]):
            best_loc_dom_meta = {
                "closest_train_id": tid,
                "L_train": int(Lt),
                "n_ident_local": int(id_l),
                "n_aligned_pairs_local": int(np_l),
                "L_aln_cols_local": int(col_l),
                "q_span": int(q_sp),
                "t_span": int(t_sp),
                "max_span": int(max_sp),
                "sw_score": round(sw_score, 2),
                "seqid_local_sw_domain": round(ldom, 6),
            }

        # 3. 3D TM-align superposition (canonical (q, t) + reversed (t, q) symmetry audit)
        res_qt = _G_TM_ALIGN(ca_q, ca_t, sq, st)
        res_tq = _G_TM_ALIGN(ca_t, ca_q, st, sq)

        tmq = float(res_qt.tm_norm_chain1)
        tmt = float(res_qt.tm_norm_chain2)
        tmm = max(tmq, tmt)

        tmq_rev = float(res_tq.tm_norm_chain2)
        tmt_rev = float(res_tq.tm_norm_chain1)
        tmq_sym = max(tmq, tmq_rev)
        tmt_sym = max(tmt, tmt_rev)
        tmm_sym = max(tmq_sym, tmt_sym)

        arr_tm_q[j] = tmq
        arr_tm_t[j] = tmt
        arr_tm_max[j] = tmm
        arr_tm_q_sym[j] = tmq_sym
        arr_tm_t_sym[j] = tmt_sym
        arr_tm_max_sym[j] = tmm_sym
        arr_tm_order_diff[j] = max(abs(tmq - tmq_rev), abs(tmt - tmt_rev))

        # Structure-based aligned & identical residue counts from TM-align
        n_aln_tm = sum(1 for a, b in zip(res_qt.seqxA, res_qt.seqyA) if a != "-" and b != "-")
        n_id_tm = sum(1 for a, b in zip(res_qt.seqxA, res_qt.seqyA) if a != "-" and a == b)
        arr_tm_struct_q[j] = n_id_tm / float(Lq)
        arr_tm_struct_short[j] = n_id_tm / float(minL)
        arr_tm_struct_aln[j] = n_id_tm / float(max(n_aln_tm, 1))

        if best_tm_q_meta is None or tmq > best_tm_q_meta["tm_norm_query"]:
            best_tm_q_meta = {
                "closest_train_id": tid,
                "L_train": int(Lt),
                "tm_norm_query": round(tmq, 6),
                "tm_norm_train": round(tmt, 6),
                "rmsd_A": round(float(res_qt.rmsd), 4),
                "n_aligned_tm": int(n_aln_tm),
                "n_ident_tm": int(n_id_tm),
            }
        if best_tm_t_meta is None or tmt > best_tm_t_meta["tm_norm_train"]:
            best_tm_t_meta = {
                "closest_train_id": tid,
                "L_train": int(Lt),
                "tm_norm_query": round(tmq, 6),
                "tm_norm_train": round(tmt, 6),
                "rmsd_A": round(float(res_qt.rmsd), 4),
                "n_aligned_tm": int(n_aln_tm),
                "n_ident_tm": int(n_id_tm),
            }
        if best_tm_max_meta is None or tmm > best_tm_max_meta["tm_max"]:
            best_tm_max_meta = {
                "closest_train_id": tid,
                "L_train": int(Lt),
                "tm_max": round(tmm, 6),
                "tm_norm_query": round(tmq, 6),
                "tm_norm_train": round(tmt, 6),
                "rmsd_A": round(float(res_qt.rmsd), 4),
                "n_aligned_tm": int(n_aln_tm),
                "n_ident_tm": int(n_id_tm),
            }

    record = {
        "dataset": dataset_name,
        "prot_id": prot_id,
        "L_query": int(Lq),
        "n_mutations": int(n_muts),
        "max_seqid_global_query": float(arr_glob_q.max()),
        "max_seqid_global_aln_cols": float(arr_glob_cols.max()),
        "max_seqid_global_shorter_raw": float(arr_glob_short.max()),
        "max_seqid_local_sw_domain": float(arr_loc_sw_dom.max()),
        "max_seqid_local_query": float(arr_loc_q.max()),
        "max_seqid_local_shorter_raw": float(arr_loc_short.max()),
        "max_seqid_local_aln_cols_floor40": float(arr_loc_floor40.max()),
        "max_seqid_strict_dual_max": float(arr_dual_max.max()),
        "max_seqid_tmalign_struct_query": float(arr_tm_struct_q.max()),
        "max_seqid_tmalign_struct_shorter": float(arr_tm_struct_short.max()),
        "max_seqid_tmalign_struct_aligned": float(arr_tm_struct_aln.max()),
        "max_tm_norm_query": float(arr_tm_q.max()),
        "max_tm_norm_train": float(arr_tm_t.max()),
        "max_tm_max": float(arr_tm_max.max()),
        "max_tm_norm_query_sym": float(arr_tm_q_sym.max()),
        "max_tm_norm_train_sym": float(arr_tm_t_sym.max()),
        "max_tm_max_sym": float(arr_tm_max_sym.max()),
        "max_tm_arg_order_diff": float(arr_tm_order_diff.max()),
        "nearest_global_query_hit": best_glob_q_meta,
        "nearest_local_sw_domain_hit": best_loc_dom_meta,
        "nearest_tm_norm_query_hit": best_tm_q_meta,
        "nearest_tm_norm_train_hit": best_tm_t_meta,
        "nearest_tm_max_hit": best_tm_max_meta,
    }

    pairwise_vectors = {
        "seqid_global_query": arr_glob_q,
        "seqid_global_aln_cols": arr_glob_cols,
        "seqid_local_sw_domain": arr_loc_sw_dom,
        "seqid_strict_dual_max": arr_dual_max,
        "seqid_tmalign_struct_shorter": arr_tm_struct_short,
        "seqid_local_shorter_raw": arr_loc_short,
        "tm_norm_query": arr_tm_q,
        "tm_norm_train": arr_tm_t,
        "tm_max": arr_tm_max,
    }
    return {"record": record, "pairwise_vectors": pairwise_vectors}


# ==================== DISTRIBUTION & STATISTICAL EVALUATION ====================


def summarize_1d_distribution(
    vals: np.ndarray,
    mut_weights: Optional[np.ndarray] = None,
    thresholds_lt: Sequence[float] = (0.25, 0.30, 0.50),
) -> Dict[str, Any]:
    """Exact quantile summary (`min, Q10, Q25, median, mean, std, Q75, Q90, max`) + threshold counts."""
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0}
    out: Dict[str, Any] = {
        "n": int(n),
        "min": round(float(np.min(v)), 5),
        "q10": round(float(np.percentile(v, 10.0, method="linear")), 5),
        "q25": round(float(np.percentile(v, 25.0, method="linear")), 5),
        "median": round(float(np.median(v)), 5),
        "mean": round(float(np.mean(v)), 5),
        "std": round(float(np.std(v, ddof=0)), 5),
        "q75": round(float(np.percentile(v, 75.0, method="linear")), 5),
        "q90": round(float(np.percentile(v, 90.0, method="linear")), 5),
        "max": round(float(np.max(v)), 5),
    }
    counts_lt: Dict[str, Any] = {}
    w = np.asarray(mut_weights, dtype=np.int64) if mut_weights is not None else None
    tot_w = int(w.sum()) if w is not None else 0
    for thr in thresholds_lt:
        mask = v < thr
        c_p = int(np.sum(mask))
        key = f"lt_{thr:.2f}"
        entry: Dict[str, Any] = {
            "count": c_p,
            "total": int(n),
            "fraction": round(float(c_p / n), 5),
        }
        if w is not None and tot_w > 0:
            c_m = int(w[mask].sum())
            entry["mutations_count"] = c_m
            entry["mutations_total"] = tot_w
            entry["mutations_fraction"] = round(float(c_m / tot_w), 5)
        counts_lt[key] = entry
    out["thresholds"] = counts_lt
    return out


def safe_pcc(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-12 or sy < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    val = float(spearmanr(x, y).statistic)
    return float("nan") if math.isnan(val) else val


def safe_paired_wilcoxon_from_errors(err_comp: np.ndarray, err_full: np.ndarray) -> Dict[str, Any]:
    """
    Descriptive paired Wilcoxon signed-rank test on `d = err_comp - err_full` (`H1_greater: d > 0`).
    On bidirectional S669 and Ssym, `err_comp` and `err_full` are ALREADY collapsed per mutation pair
    (`0.5 * (|y_dir - p_dir| + |y_inv - p_inv|)`) over `N` mutations, preventing `2N` pseudoreplication.
    """
    d = np.asarray(err_comp, dtype=np.float64) - np.asarray(err_full, dtype=np.float64)
    d_nz = d[d != 0.0]
    n_nz = len(d_nz)
    if n_nz == 0:
        return {
            "n_units": int(len(d)),
            "n_nonzero": 0,
            "mean_reduction": 0.0,
            "median_reduction": 0.0,
            "p_greater": 1.0,
            "p_greater_str": "1.000e+00",
            "p_two_sided": 1.0,
            "p_two_sided_str": "1.000e+00",
        }
    if n_nz < 10:
        res_gt = wilcoxon(d_nz, alternative="greater")
        res_2s = wilcoxon(d_nz, alternative="two-sided")
    else:
        res_gt = wilcoxon(d_nz, alternative="greater", method="approx")
        res_2s = wilcoxon(d_nz, alternative="two-sided", method="approx")
    p_gt = float(res_gt.pvalue)
    p_2s = float(res_2s.pvalue)

    ranks = rankdata(np.abs(d_nz))
    w_plus = float(np.sum(ranks[d_nz > 0.0]))
    mean_w = n_nz * (n_nz + 1.0) / 4.0
    _, counts = np.unique(np.abs(d_nz), return_counts=True)
    tie_term = float(np.sum(counts ** 3 - counts)) / 48.0
    var_w = max(n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) / 24.0 - tie_term, 1e-12)
    z_cont = (w_plus - mean_w - 0.5) / math.sqrt(var_w)

    def _fmt(pv: float, zv: float, two_sided: bool) -> str:
        if pv > 1e-300 and pv > 0.0:
            return f"{pv:.3e}"
        ln_p = float(log_ndtr(-abs(zv) if two_sided else -zv))
        if two_sided:
            ln_p += math.log(2.0)
        log10_p = ln_p / math.log(10.0)
        exp10 = int(math.floor(log10_p))
        mant = 10.0 ** (log10_p - exp10)
        return f"{mant:.2f}e{exp10:+03d}"

    return {
        "n_units": int(len(d)),
        "n_nonzero": int(n_nz),
        "mean_reduction": round(float(np.mean(d)), 6),
        "median_reduction": round(float(np.median(d)), 6),
        "p_greater": p_gt,
        "p_greater_str": _fmt(p_gt, z_cont, False),
        "p_two_sided": p_2s,
        "p_two_sided_str": _fmt(p_2s, z_cont, True),
    }


def evaluate_bidirectional_stratum(
    df_sub: pd.DataFrame,
    cluster_col: str,
    y_dir_col: str,
    y_inv_col: str,
    models_cols: List[Tuple[str, str, str]],
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Exact bidirectional evaluation (S669 Dual-3D, S669 Single-Backbone, Paired-Crystal Ssym)
    with primary 2,000-replicate wild-type protein-cluster bootstrap 95% CIs (`seed = 2027`),
    secondary mutation-level bootstrap CIs (`seed + 10000`), and per-mutation collapsed Wilcoxon
    signed-rank tests. When `n_clusters < 2`, `cluster_boot_ci95` is explicitly `[None, None]`.
    """
    n_mut = len(df_sub)
    n_prot = int(df_sub[cluster_col].nunique()) if n_mut > 0 else 0
    if n_mut == 0:
        return {
            "n_mutations": 0,
            "n_proteins": 0,
            "protein_ids": [],
            "models": {},
            "paired_comparisons": {},
        }

    yd = df_sub[y_dir_col].to_numpy(dtype=np.float64)
    yi = df_sub[y_inv_col].to_numpy(dtype=np.float64)
    cids = df_sub[cluster_col].astype(str).to_numpy()
    uniq_c, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq_c)
    c_to_idx = [np.where(inv == ci)[0] for ci in range(n_c)]

    preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        m_name: (
            df_sub[col_d].to_numpy(dtype=np.float64),
            df_sub[col_i].to_numpy(dtype=np.float64),
        )
        for m_name, col_d, col_i in models_cols
    }

    metric_keys = [
        "r_dir",
        "r_inv",
        "r_bar",
        "rmse_dir",
        "rmse_inv",
        "rmse_mean",
        "mae_mean",
        "hysteresis_mean_abs_delta",
    ]

    point_metrics: Dict[str, Dict[str, float]] = {}
    for m_name, (pd_v, pi_v) in preds.items():
        rd = safe_pcc(yd, pd_v)
        ri = safe_pcc(yi, pi_v)
        spd = safe_spearman(yd, pd_v)
        spi = safe_spearman(yi, pi_v)
        rmd = float(np.sqrt(np.mean((yd - pd_v) ** 2)))
        rmi = float(np.sqrt(np.mean((yi - pi_v) ** 2)))
        maed = float(np.mean(np.abs(yd - pd_v)))
        maei = float(np.mean(np.abs(yi - pi_v)))
        hyst = float(np.mean(np.abs(pd_v + pi_v)))
        bias = float(np.mean(pd_v + pi_v))
        point_metrics[m_name] = {
            "r_dir": rd,
            "r_inv": ri,
            "r_bar": 0.5 * (rd + ri),
            "spearman_dir": spd,
            "spearman_inv": spi,
            "spearman_bar": 0.5 * (spd + spi),
            "rmse_dir": rmd,
            "rmse_inv": rmi,
            "rmse_mean": 0.5 * (rmd + rmi),
            "mae_mean": 0.5 * (maed + maei),
            "signed_bias_mean_delta": bias,
            "hysteresis_mean_abs_delta": hyst,
        }

    W_cl: Optional[np.ndarray] = None
    if n_c >= 2:
        rng_cl = np.random.default_rng(seed)
        W_cl = np.zeros((n_boot, n_c), dtype=np.float64)
        for b in range(n_boot):
            sampled = rng_cl.integers(0, n_c, size=n_c)
            W_cl[b] = np.bincount(sampled, minlength=n_c)

    W_mut: Optional[np.ndarray] = None
    if n_mut >= 3:
        rng_mut = np.random.default_rng(seed + 10000)
        W_mut = np.zeros((n_boot, n_mut), dtype=np.float64)
        for b in range(n_boot):
            sampled_m = rng_mut.integers(0, n_mut, size=n_mut)
            W_mut[b] = np.bincount(sampled_m, minlength=n_mut)

    def _weighted_bidir_boot(
        W: Optional[np.ndarray], group_idx_list: Optional[List[np.ndarray]]
    ) -> Dict[str, Dict[str, np.ndarray]]:
        out_m: Dict[str, Dict[str, np.ndarray]] = {}
        if W is None:
            for m in preds:
                out_m[m] = {k: np.array([], dtype=np.float64) for k in metric_keys}
            return out_m

        if group_idx_list is not None:
            u_n = np.array([len(ix) for ix in group_idx_list], dtype=np.float64)
            u_yd = np.array([yd[ix].sum() for ix in group_idx_list], dtype=np.float64)
            u_yd2 = np.array([(yd[ix] ** 2).sum() for ix in group_idx_list], dtype=np.float64)
            u_yi = np.array([yi[ix].sum() for ix in group_idx_list], dtype=np.float64)
            u_yi2 = np.array([(yi[ix] ** 2).sum() for ix in group_idx_list], dtype=np.float64)
        else:
            u_n = np.ones(n_mut, dtype=np.float64)
            u_yd, u_yd2 = yd, yd ** 2
            u_yi, u_yi2 = yi, yi ** 2

        N_b = W @ u_n
        valid_n = N_b >= 3
        S_yd = W @ u_yd
        S_yd2 = W @ u_yd2
        S_yi = W @ u_yi
        S_yi2 = W @ u_yi2
        var_yd = S_yd2 - (S_yd ** 2) / np.maximum(N_b, 1.0)
        var_yi = S_yi2 - (S_yi ** 2) / np.maximum(N_b, 1.0)

        for m, (pd_v, pi_v) in preds.items():
            sqd = (yd - pd_v) ** 2
            sqi = (yi - pi_v) ** 2
            abm = 0.5 * (np.abs(yd - pd_v) + np.abs(yi - pi_v))
            hy = np.abs(pd_v + pi_v)

            if group_idx_list is not None:
                u_pd = np.array([pd_v[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_pd2 = np.array([(pd_v[ix] ** 2).sum() for ix in group_idx_list], dtype=np.float64)
                u_ydpd = np.array([(yd[ix] * pd_v[ix]).sum() for ix in group_idx_list], dtype=np.float64)
                u_pi = np.array([pi_v[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_pi2 = np.array([(pi_v[ix] ** 2).sum() for ix in group_idx_list], dtype=np.float64)
                u_yipi = np.array([(yi[ix] * pi_v[ix]).sum() for ix in group_idx_list], dtype=np.float64)
                u_sqd = np.array([sqd[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_sqi = np.array([sqi[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_abm = np.array([abm[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_hy = np.array([hy[ix].sum() for ix in group_idx_list], dtype=np.float64)
            else:
                u_pd, u_pd2, u_ydpd = pd_v, pd_v ** 2, yd * pd_v
                u_pi, u_pi2, u_yipi = pi_v, pi_v ** 2, yi * pi_v
                u_sqd, u_sqi, u_abm, u_hy = sqd, sqi, abm, hy

            S_pd = W @ u_pd
            S_pd2 = W @ u_pd2
            S_ydpd = W @ u_ydpd
            S_pi = W @ u_pi
            S_pi2 = W @ u_pi2
            S_yipi = W @ u_yipi

            var_pd = S_pd2 - (S_pd ** 2) / np.maximum(N_b, 1.0)
            var_pi = S_pi2 - (S_pi ** 2) / np.maximum(N_b, 1.0)
            cov_d = S_ydpd - (S_yd * S_pd) / np.maximum(N_b, 1.0)
            cov_i = S_yipi - (S_yi * S_pi) / np.maximum(N_b, 1.0)

            den_d = np.sqrt(np.maximum(var_yd * var_pd, 0.0))
            den_i = np.sqrt(np.maximum(var_yi * var_pi, 0.0))
            rd_arr = np.where(valid_n & (den_d >= 1e-12), cov_d / np.maximum(den_d, 1e-30), np.nan)
            ri_arr = np.where(valid_n & (den_i >= 1e-12), cov_i / np.maximum(den_i, 1e-30), np.nan)
            rb_arr = 0.5 * (rd_arr + ri_arr)

            rmd_arr = np.where(valid_n, np.sqrt((W @ u_sqd) / np.maximum(N_b, 1.0)), np.nan)
            rmi_arr = np.where(valid_n, np.sqrt((W @ u_sqi) / np.maximum(N_b, 1.0)), np.nan)
            rmm_arr = 0.5 * (rmd_arr + rmi_arr)
            maem_arr = np.where(valid_n, (W @ u_abm) / np.maximum(N_b, 1.0), np.nan)
            hy_arr = np.where(valid_n, (W @ u_hy) / np.maximum(N_b, 1.0), np.nan)

            out_m[m] = {
                "r_dir": rd_arr,
                "r_inv": ri_arr,
                "r_bar": rb_arr,
                "rmse_dir": rmd_arr,
                "rmse_inv": rmi_arr,
                "rmse_mean": rmm_arr,
                "mae_mean": maem_arr,
                "hysteresis_mean_abs_delta": hy_arr,
            }
        return out_m

    cl_acc = _weighted_bidir_boot(W_cl, c_to_idx)
    mut_acc = _weighted_bidir_boot(W_mut, None)

    def _ci_arr(arr: np.ndarray) -> List[Optional[float]]:
        v = arr[~np.isnan(arr)]
        if len(v) < 20:
            return [None, None]
        return [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]

    models_out: Dict[str, Any] = {}
    for m in preds:
        pm = {k: (round(v, 5) if not math.isnan(v) else None) for k, v in point_metrics[m].items()}
        models_out[m] = {
            **pm,
            "cluster_boot_ci95": {k: _ci_arr(cl_acc[m][k]) for k in metric_keys},
            "n_valid_cluster_boot": int(np.sum(~np.isnan(cl_acc[m]["r_bar"]))),
            "mutation_boot_ci95": {k: _ci_arr(mut_acc[m][k]) for k in metric_keys},
        }

    full_name = models_cols[0][0]
    pf_d, pf_i = preds[full_name]
    paired_out: Dict[str, Any] = {}
    for comp_name, _, _ in models_cols[1:]:
        pc_d, pc_i = preds[comp_name]
        dr_cl = cl_acc[full_name]["r_bar"] - cl_acc[comp_name]["r_bar"]
        drd_cl = cl_acc[full_name]["r_dir"] - cl_acc[comp_name]["r_dir"]
        dri_cl = cl_acc[full_name]["r_inv"] - cl_acc[comp_name]["r_inv"]
        drm_cl = cl_acc[full_name]["rmse_mean"] - cl_acc[comp_name]["rmse_mean"]
        dmaem_cl = cl_acc[full_name]["mae_mean"] - cl_acc[comp_name]["mae_mean"]
        dh_cl = cl_acc[full_name]["hysteresis_mean_abs_delta"] - cl_acc[comp_name]["hysteresis_mean_abs_delta"]

        dr_mut = mut_acc[full_name]["r_bar"] - mut_acc[comp_name]["r_bar"]
        drm_mut = mut_acc[full_name]["rmse_mean"] - mut_acc[comp_name]["rmse_mean"]
        dmaem_mut = mut_acc[full_name]["mae_mean"] - mut_acc[comp_name]["mae_mean"]
        dh_mut = mut_acc[full_name]["hysteresis_mean_abs_delta"] - mut_acc[comp_name]["hysteresis_mean_abs_delta"]

        pm_f, pm_c = point_metrics[full_name], point_metrics[comp_name]
        err_comp_mut = 0.5 * (np.abs(yd - pc_d) + np.abs(yi - pc_i))
        err_full_mut = 0.5 * (np.abs(yd - pf_d) + np.abs(yi - pf_i))
        wx_err = safe_paired_wilcoxon_from_errors(err_comp_mut, err_full_mut)
        wx_hyst = safe_paired_wilcoxon_from_errors(np.abs(pc_d + pc_i), np.abs(pf_d + pf_i))

        paired_out[f"{full_name}_minus_{comp_name}"] = {
            "delta_r_bar": round(pm_f["r_bar"] - pm_c["r_bar"], 5)
            if not (math.isnan(pm_f["r_bar"]) or math.isnan(pm_c["r_bar"]))
            else None,
            "delta_r_bar_cluster_ci95": _ci_arr(dr_cl),
            "delta_r_bar_mutation_ci95": _ci_arr(dr_mut),
            "delta_r_dir": round(pm_f["r_dir"] - pm_c["r_dir"], 5)
            if not (math.isnan(pm_f["r_dir"]) or math.isnan(pm_c["r_dir"]))
            else None,
            "delta_r_dir_cluster_ci95": _ci_arr(drd_cl),
            "delta_r_inv": round(pm_f["r_inv"] - pm_c["r_inv"], 5)
            if not (math.isnan(pm_f["r_inv"]) or math.isnan(pm_c["r_inv"]))
            else None,
            "delta_r_inv_cluster_ci95": _ci_arr(dri_cl),
            "delta_rmse_mean": round(pm_f["rmse_mean"] - pm_c["rmse_mean"], 5),
            "delta_rmse_mean_cluster_ci95": _ci_arr(drm_cl),
            "delta_rmse_mean_mutation_ci95": _ci_arr(drm_mut),
            "delta_mae_mean": round(pm_f["mae_mean"] - pm_c["mae_mean"], 5),
            "delta_mae_mean_cluster_ci95": _ci_arr(dmaem_cl),
            "delta_mae_mean_mutation_ci95": _ci_arr(dmaem_mut),
            "delta_hysteresis": round(pm_f["hysteresis_mean_abs_delta"] - pm_c["hysteresis_mean_abs_delta"], 5),
            "delta_hysteresis_cluster_ci95": _ci_arr(dh_cl),
            "delta_hysteresis_mutation_ci95": _ci_arr(dh_mut),
            "n_valid_cluster_boot": int(np.sum(~np.isnan(dr_cl))),
            "wilcoxon_bidirectional_mean_abs_error": wx_err,
            "wilcoxon_hysteresis": wx_hyst,
        }

    out_payload: Dict[str, Any] = {
        "n_mutations": int(n_mut),
        "n_proteins": int(n_prot),
        "protein_ids": [str(x) for x in uniq_c],
        "models": models_out,
        "paired_comparisons": paired_out,
    }
    if n_c < 2:
        out_payload["small_cluster_note"] = (
            f"Only P = {n_c} independent wild-type protein cluster in this stratum; "
            "protein-cluster bootstrap 95% CIs are undefined ([None, None]) and point estimates "
            "represent single-scaffold descriptive performance."
        )
    elif n_c < 10:
        out_payload["small_cluster_note"] = (
            f"Small independent protein-cluster sample size (P = {n_c}); interpret wide cluster CIs cautiously."
        )
    return out_payload


def evaluate_unidirectional_stratum(
    df_sub: pd.DataFrame,
    cluster_col: str,
    y_col: str,
    models_cols: List[Tuple[str, str]],
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Exact unidirectional evaluation (FireProt-HF, Mega-Scale Test, Human TP53)
    with primary 2,000-replicate wild-type protein-cluster bootstrap 95% CIs (`seed = 2027`),
    secondary mutation-level bootstrap CIs (`seed + 10000`), and paired Wilcoxon signed-rank tests.
    """
    n_mut = len(df_sub)
    n_prot = int(df_sub[cluster_col].nunique()) if n_mut > 0 else 0
    if n_mut == 0:
        return {
            "n_mutations": 0,
            "n_proteins": 0,
            "protein_ids": [],
            "models": {},
            "paired_comparisons": {},
        }

    yt = df_sub[y_col].to_numpy(dtype=np.float64)
    cids = df_sub[cluster_col].astype(str).to_numpy()
    uniq_c, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq_c)
    c_to_idx = [np.where(inv == ci)[0] for ci in range(n_c)]

    preds = {m_name: df_sub[col].to_numpy(dtype=np.float64) for m_name, col in models_cols}
    metric_keys = ["r", "rmse", "mae"]

    point_metrics = {
        m: {
            "r": safe_pcc(yt, pv),
            "spearman_rho": safe_spearman(yt, pv),
            "rmse": float(np.sqrt(np.mean((yt - pv) ** 2))),
            "mae": float(np.mean(np.abs(yt - pv))),
        }
        for m, pv in preds.items()
    }

    W_cl: Optional[np.ndarray] = None
    if n_c >= 2:
        rng_cl = np.random.default_rng(seed)
        W_cl = np.zeros((n_boot, n_c), dtype=np.float64)
        for b in range(n_boot):
            sampled = rng_cl.integers(0, n_c, size=n_c)
            W_cl[b] = np.bincount(sampled, minlength=n_c)

    W_mut: Optional[np.ndarray] = None
    if n_mut >= 3:
        rng_mut = np.random.default_rng(seed + 10000)
        W_mut = np.zeros((n_boot, n_mut), dtype=np.float64)
        for b in range(n_boot):
            sampled_m = rng_mut.integers(0, n_mut, size=n_mut)
            W_mut[b] = np.bincount(sampled_m, minlength=n_mut)

    def _weighted_unidir_boot(
        W: Optional[np.ndarray], group_idx_list: Optional[List[np.ndarray]]
    ) -> Dict[str, Dict[str, np.ndarray]]:
        out_m: Dict[str, Dict[str, np.ndarray]] = {}
        if W is None:
            for m in preds:
                out_m[m] = {k: np.array([], dtype=np.float64) for k in metric_keys}
            return out_m

        if group_idx_list is not None:
            u_n = np.array([len(ix) for ix in group_idx_list], dtype=np.float64)
            u_y = np.array([yt[ix].sum() for ix in group_idx_list], dtype=np.float64)
            u_y2 = np.array([(yt[ix] ** 2).sum() for ix in group_idx_list], dtype=np.float64)
        else:
            u_n = np.ones(n_mut, dtype=np.float64)
            u_y, u_y2 = yt, yt ** 2

        N_b = W @ u_n
        valid_n = N_b >= 3
        S_y = W @ u_y
        S_y2 = W @ u_y2
        var_y = S_y2 - (S_y ** 2) / np.maximum(N_b, 1.0)

        for m, pv in preds.items():
            sq = (yt - pv) ** 2
            ab = np.abs(yt - pv)
            if group_idx_list is not None:
                u_p = np.array([pv[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_p2 = np.array([(pv[ix] ** 2).sum() for ix in group_idx_list], dtype=np.float64)
                u_yp = np.array([(yt[ix] * pv[ix]).sum() for ix in group_idx_list], dtype=np.float64)
                u_sq = np.array([sq[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_ab = np.array([ab[ix].sum() for ix in group_idx_list], dtype=np.float64)
            else:
                u_p, u_p2, u_yp, u_sq, u_ab = pv, pv ** 2, yt * pv, sq, ab

            S_p = W @ u_p
            S_p2 = W @ u_p2
            S_yp = W @ u_yp
            var_p = S_p2 - (S_p ** 2) / np.maximum(N_b, 1.0)
            cov_yp = S_yp - (S_y * S_p) / np.maximum(N_b, 1.0)
            den = np.sqrt(np.maximum(var_y * var_p, 0.0))

            r_arr = np.where(valid_n & (den >= 1e-12), cov_yp / np.maximum(den, 1e-30), np.nan)
            rm_arr = np.where(valid_n, np.sqrt((W @ u_sq) / np.maximum(N_b, 1.0)), np.nan)
            mae_arr = np.where(valid_n, (W @ u_ab) / np.maximum(N_b, 1.0), np.nan)
            out_m[m] = {"r": r_arr, "rmse": rm_arr, "mae": mae_arr}
        return out_m

    cl_acc = _weighted_unidir_boot(W_cl, c_to_idx)
    mut_acc = _weighted_unidir_boot(W_mut, None)

    def _ci_arr(arr: np.ndarray) -> List[Optional[float]]:
        v = arr[~np.isnan(arr)]
        if len(v) < 20:
            return [None, None]
        return [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]

    models_out: Dict[str, Any] = {}
    for m in preds:
        pm = {k: (round(v, 5) if not math.isnan(v) else None) for k, v in point_metrics[m].items()}
        models_out[m] = {
            **pm,
            "cluster_boot_ci95": {k: _ci_arr(cl_acc[m][k]) for k in metric_keys},
            "n_valid_cluster_boot": int(np.sum(~np.isnan(cl_acc[m]["r"]))),
            "mutation_boot_ci95": {k: _ci_arr(mut_acc[m][k]) for k in metric_keys},
        }

    full_name = models_cols[0][0]
    pf = preds[full_name]
    paired_out: Dict[str, Any] = {}
    for comp_name, _ in models_cols[1:]:
        pc = preds[comp_name]
        dr_cl = cl_acc[full_name]["r"] - cl_acc[comp_name]["r"]
        drm_cl = cl_acc[full_name]["rmse"] - cl_acc[comp_name]["rmse"]
        dmae_cl = cl_acc[full_name]["mae"] - cl_acc[comp_name]["mae"]

        dr_mut = mut_acc[full_name]["r"] - mut_acc[comp_name]["r"]
        drm_mut = mut_acc[full_name]["rmse"] - mut_acc[comp_name]["rmse"]
        dmae_mut = mut_acc[full_name]["mae"] - mut_acc[comp_name]["mae"]

        pm_f, pm_c = point_metrics[full_name], point_metrics[comp_name]
        wx_err = safe_paired_wilcoxon_from_errors(np.abs(yt - pc), np.abs(yt - pf))
        paired_out[f"{full_name}_minus_{comp_name}"] = {
            "delta_r": round(pm_f["r"] - pm_c["r"], 5)
            if not (math.isnan(pm_f["r"]) or math.isnan(pm_c["r"]))
            else None,
            "delta_r_cluster_ci95": _ci_arr(dr_cl),
            "delta_r_mutation_ci95": _ci_arr(dr_mut),
            "delta_rmse": round(pm_f["rmse"] - pm_c["rmse"], 5),
            "delta_rmse_cluster_ci95": _ci_arr(drm_cl),
            "delta_rmse_mutation_ci95": _ci_arr(drm_mut),
            "delta_mae": round(pm_f["mae"] - pm_c["mae"], 5),
            "delta_mae_cluster_ci95": _ci_arr(dmae_cl),
            "delta_mae_mutation_ci95": _ci_arr(dmae_mut),
            "n_valid_cluster_boot": int(np.sum(~np.isnan(dr_cl))),
            "wilcoxon_abs_error": wx_err,
        }

    out_payload: Dict[str, Any] = {
        "n_mutations": int(n_mut),
        "n_proteins": int(n_prot),
        "protein_ids": [str(x) for x in uniq_c],
        "models": models_out,
        "paired_comparisons": paired_out,
    }
    if n_c < 2:
        out_payload["small_cluster_note"] = (
            f"Only P = {n_c} independent wild-type protein cluster in this stratum; "
            "protein-cluster bootstrap 95% CIs are undefined ([None, None])."
        )
    elif n_c < 10:
        out_payload["small_cluster_note"] = (
            f"Small independent protein-cluster sample size (P = {n_c}); interpret wide cluster CIs cautiously."
        )
    return out_payload


def locate_archived_thermompnn_csv(filename: str, base_dir: Path = BASE_DIR) -> Optional[Path]:
    """Locate pre-computed official ThermoMPNN benchmark CSVs in `results/`."""
    cand = base_dir / "results" / filename
    return cand if cand.exists() else None


# ==================== MAIN EXECUTION PIPELINE ====================


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run exhaustive pairwise sequence + 3D TM-align similarity audit and stratified evaluations."
    )
    ap.add_argument("--base-dir", type=str, default=str(BASE_DIR))
    ap.add_argument("--out-json", type=str, default=str(RES_DIR / "r3_dataset_similarity_audit.json"))
    ap.add_argument("--tmtools-path", type=str, default=None)
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 8))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument(
        "--strict_manuscript_parity",
        action="store_true",
        help="Raise AssertionError if benchmark metrics differ from locked manuscript values by >=1e-4.",
    )
    args = ap.parse_args()

    t_start = time.time()
    base_dir = Path(args.base_dir).resolve()
    proc_dir = base_dir / "data" / "processed"
    res_dir = base_dir / "results"
    out_json = Path(args.out_json).resolve()

    tm_align_fn = _import_tm_align(args.tmtools_path)
    unit_test_info = verify_tmtools_normalization_unit_test(tm_align_fn)
    print(f"[1/6] Verified tmtools C++ TM-align normalization unit test: {unit_test_info}")

    # 1. Load & verify 243 Mega-Scale development scaffolds
    with open(res_dir / "fold_scaffolds_5fold.json", "r", encoding="utf-8") as fh:
        fold_json = json.load(fh)
    fold_scaffolds = sorted({pid for plist in fold_json["folds"].values() for pid in plist})
    assert len(fold_scaffolds) == 243, f"Expected 243 scaffolds in fold_scaffolds_5fold.json, got {len(fold_scaffolds)}"

    df_tr = pd.read_parquet(proc_dir / "mega_train.parquet")
    df_va = pd.read_parquet(proc_dir / "mega_val.parquet")
    assert df_tr["prot_id"].nunique() == 214 and len(df_tr) == 191617
    assert df_va["prot_id"].nunique() == 29 and len(df_va) == 25420
    df_dev = pd.concat([df_tr, df_va], ignore_index=True)
    dev_meta = (
        df_dev[["prot_id", "WT_name", "pdb_path", "chain", "seq"]]
        .drop_duplicates("prot_id")
        .sort_values("prot_id")
        .reset_index(drop=True)
    )
    assert sorted(dev_meta["prot_id"].tolist()) == fold_scaffolds, "Dev scaffolds do not match fold_scaffolds_5fold.json!"

    parser = PDBParser(QUIET=True)
    train_items: List[Tuple[str, str, np.ndarray]] = []
    dev_lengths: List[int] = []
    dev_pdb4_ids: set = set()
    for r in dev_meta.itertuples(index=False):
        st_info = load_chain_structure(r.pdb_path, r.chain, r.seq, parser, base_dir=base_dir)
        train_items.append((str(r.prot_id), st_info["seq_canonical"], st_info["ca_canonical"]))
        dev_lengths.append(st_info["L_canonical"])
        # Extract 4-char PDB code only for natural PDB scaffolds (4 alphanumeric starting with digit)
        clean_pid = str(r.prot_id).split("_")[-1] if str(r.prot_id).startswith("v2") else str(r.prot_id)
        if len(clean_pid) == 4 and clean_pid[0].isdigit():
            dev_pdb4_ids.add(clean_pid.upper())

    print(
        f"[2/6] Loaded all {len(train_items)} Mega-Scale development scaffolds "
        f"(L min={min(dev_lengths)}, median={np.median(dev_lengths):.1f}, max={max(dev_lengths)})"
    )

    # 2. Load all 5 evaluation datasets + Ssym inverse mutant crystal structures
    df_s669_pq = pd.read_parquet(proc_dir / "s669.parquet")
    df_ssym_dir_pq = pd.read_parquet(proc_dir / "ssym_dir.parquet")
    df_ssym_inv_pq = pd.read_parquet(proc_dir / "ssym_inv.parquet")
    df_tp53_pq = pd.read_parquet(proc_dir / "tp53.parquet")
    df_mega_test_pq = pd.read_parquet(proc_dir / "mega_test.parquet")
    df_fp_preds = pd.read_csv(res_dir / "preds_thermostate_fireprot_hf.csv")

    assert len(df_s669_pq) == 669 and df_s669_pq["prot_id"].nunique() == 94
    assert len(df_ssym_dir_pq) == 342 and df_ssym_dir_pq["prot_id"].nunique() == 15
    assert len(df_ssym_inv_pq) == 342 and df_ssym_inv_pq["prot_id"].nunique() == 342
    assert len(df_fp_preds) == 1696 and df_fp_preds["prot_id"].nunique() == 70
    assert len(df_tp53_pq) == 42 and df_tp53_pq["prot_id"].nunique() == 1
    assert len(df_mega_test_pq) == 28172 and df_mega_test_pq["prot_id"].nunique() == 28

    cohort_tables: List[Tuple[str, pd.DataFrame]] = [
        ("S669", df_s669_pq),
        ("Ssym", df_ssym_dir_pq),
        ("FireProt_HF", df_fp_preds),
        ("TP53", df_tp53_pq),
        ("MegaScale_Test", df_mega_test_pq),
    ]

    query_tasks: List[Tuple[str, str, str, np.ndarray, int]] = []
    modres_tasks: List[Tuple[str, str, str, np.ndarray, int]] = []
    chain_parse_manifest: Dict[str, List[Dict[str, Any]]] = {}
    chain_remap_logs: List[Dict[str, Any]] = []
    exact_overlap_audit: Dict[str, Any] = {}
    dev_prot_set = set(dev_meta["prot_id"].tolist())
    dev_seq_set = set(dev_meta["seq"].tolist())

    for dset_name, df_c in cohort_tables:
        mut_counts = df_c["prot_id"].value_counts().to_dict()
        uniq_df = (
            df_c[["prot_id", "pdb_path", "chain", "seq"]]
            .drop_duplicates("prot_id")
            .sort_values("prot_id")
            .reset_index(drop=True)
        )
        dset_manifest: List[Dict[str, Any]] = []
        pdb4_overlaps: List[str] = []
        prot_overlaps: List[str] = []
        seq_overlaps: List[str] = []

        for r in uniq_df.itertuples(index=False):
            pid = str(r.prot_id)
            st_info = load_chain_structure(r.pdb_path, r.chain, r.seq, parser, base_dir=base_dir)
            n_m = int(mut_counts[pid])
            query_tasks.append((dset_name, pid, st_info["seq_canonical"], st_info["ca_canonical"], n_m))

            if pid in dev_prot_set:
                prot_overlaps.append(pid)
            if st_info["seq_canonical"] in dev_seq_set:
                seq_overlaps.append(pid)
            p4 = pid[:4].upper() if (len(pid) >= 4 and pid[0].isdigit()) else ""
            if p4 and p4 in dev_pdb4_ids:
                pdb4_overlaps.append(pid)

            if st_info["chain_remap_note"] is not None:
                chain_remap_logs.append(
                    {
                        "dataset": dset_name,
                        "prot_id": pid,
                        "requested_chain": st_info["requested_chain"],
                        "actual_pdb_chain": st_info["actual_pdb_chain"],
                        "note": st_info["chain_remap_note"],
                    }
                )
            if st_info["modres_polypeptide_residues"]:
                modres_tasks.append(
                    (
                        dset_name,
                        pid,
                        st_info["seq_resolved_modres"],
                        st_info["ca_resolved_modres"],
                        n_m,
                    )
                )
            dset_manifest.append(
                {
                    "prot_id": pid,
                    "requested_chain": st_info["requested_chain"],
                    "actual_pdb_chain": st_info["actual_pdb_chain"],
                    "chain_remap_note": st_info["chain_remap_note"],
                    "L_canonical": st_info["L_canonical"],
                    "L_resolved_modres": st_info["L_resolved_modres"],
                    "modres_polypeptide_residues": st_info["modres_polypeptide_residues"],
                    "n_mutations": n_m,
                }
            )

        assert len(prot_overlaps) == 0, f"Exact prot_id overlap in {dset_name}: {prot_overlaps}"
        assert len(seq_overlaps) == 0, f"Exact sequence overlap in {dset_name}: {seq_overlaps}"
        chain_parse_manifest[dset_name] = dset_manifest
        exact_overlap_audit[dset_name] = {
            "n_proteins": int(len(uniq_df)),
            "n_mutations": int(len(df_c)),
            "exact_prot_id_overlap_count": len(prot_overlaps),
            "exact_full_sequence_overlap_count": len(seq_overlaps),
            "pdb_4char_id_overlap_count": len(pdb4_overlaps),
            "pdb_4char_id_overlaps": pdb4_overlaps,
        }

    # Also prepare Ssym inverse mutant crystal tasks (342 mutant crystal structures)
    ssym_inv_tasks: List[Tuple[str, str, str, np.ndarray, int]] = []
    ssym_inv_to_wt: Dict[str, str] = dict(zip(df_ssym_inv_pq["prot_id"], df_ssym_dir_pq["prot_id"]))
    for r in (
        df_ssym_inv_pq[["prot_id", "pdb_path", "chain", "seq"]]
        .drop_duplicates("prot_id")
        .sort_values("prot_id")
        .itertuples(index=False)
    ):
        st_inv = load_chain_structure(r.pdb_path, r.chain, r.seq, parser, base_dir=base_dir)
        ssym_inv_tasks.append(("Ssym_MutantCrystal_Inv", str(r.prot_id), st_inv["seq_canonical"], st_inv["ca_canonical"], 1))

    print(
        f"[3/6] Computing {len(query_tasks)} x {len(train_items)} = {len(query_tasks) * len(train_items):,} "
        f"primary pairs (+ {len(modres_tasks)} MODRES chains + {len(ssym_inv_tasks)} Ssym mutant crystals) "
        f"across {args.workers} CPU workers..."
    )

    t_align = time.time()
    all_tasks = query_tasks + modres_tasks + ssym_inv_tasks
    with cf.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_similarity_worker,
        initargs=(train_items, args.tmtools_path),
    ) as pool:
        all_results = list(pool.map(_evaluate_query_against_243, all_tasks))
    print(f"      Completed {len(all_tasks) * len(train_items):,} pairwise alignments + 3D TM-align passes in {time.time() - t_align:.2f}s")

    primary_results = all_results[: len(query_tasks)]
    modres_results = all_results[len(query_tasks) : len(query_tasks) + len(modres_tasks)]
    ssym_inv_results = all_results[len(query_tasks) + len(modres_tasks) :]

    # Verify FireProt-HF max_seq_id_to_trainval parity against fireprot_hf_metadata_and_baselines.csv
    fp_stored_sid = (
        df_fp_preds[["prot_id", "max_seq_id_to_trainval"]]
        .drop_duplicates("prot_id")
        .set_index("prot_id")["max_seq_id_to_trainval"]
        .to_dict()
    )
    max_fp_sid_diff = 0.0
    for item in primary_results:
        rec = item["record"]
        if rec["dataset"] == "FireProt_HF":
            diff = abs(round(rec["max_seqid_local_sw_domain"], 4) - float(fp_stored_sid[rec["prot_id"]]))
            max_fp_sid_diff = max(max_fp_sid_diff, diff)
    assert max_fp_sid_diff <= 1e-4, f"FireProt-HF SW domain SeqID mismatch: max_diff={max_fp_sid_diff}"

    # 3. Organize per-protein records & exact distribution summaries
    records_by_dataset: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _ in cohort_tables}
    pair_vecs_by_dataset: Dict[str, Dict[str, List[np.ndarray]]] = {k: {} for k, _ in cohort_tables}
    for item in primary_results:
        rec = item["record"]
        dname = rec["dataset"]
        # Attach explicit Stratum 1 & Stratum 2 flags under primary & sensitivity SeqID definitions
        rec["stratum_flags"] = {
            "tm_norm_query_lt_050": bool(rec["max_tm_norm_query"] < 0.50),
            "tm_max_lt_050": bool(rec["max_tm_max"] < 0.50),
            "tm_max_sym_lt_050": bool(rec["max_tm_max_sym"] < 0.50),
            "stratum1_global_query_lt025_and_tm_q_lt050": bool(
                rec["max_seqid_global_query"] < 0.25 and rec["max_tm_norm_query"] < 0.50
            ),
            "stratum2_global_query_lt025_and_tm_max_lt050": bool(
                rec["max_seqid_global_query"] < 0.25 and rec["max_tm_max"] < 0.50
            ),
            "stratum1_local_sw_domain_lt025_and_tm_q_lt050": bool(
                rec["max_seqid_local_sw_domain"] < 0.25 and rec["max_tm_norm_query"] < 0.50
            ),
            "stratum2_local_sw_domain_lt025_and_tm_max_lt050": bool(
                rec["max_seqid_local_sw_domain"] < 0.25 and rec["max_tm_max"] < 0.50
            ),
            "stratum1_strict_dual_seqid_lt025_and_tm_q_lt050": bool(
                rec["max_seqid_strict_dual_max"] < 0.25 and rec["max_tm_norm_query"] < 0.50
            ),
            "stratum2_strict_dual_seqid_lt025_and_tm_max_lt050": bool(
                rec["max_seqid_strict_dual_max"] < 0.25 and rec["max_tm_max"] < 0.50
            ),
            "stratum1_tmalign_shorter_lt025_and_tm_q_lt050": bool(
                rec["max_seqid_tmalign_struct_shorter"] < 0.25 and rec["max_tm_norm_query"] < 0.50
            ),
            "stratum2_tmalign_shorter_lt025_and_tm_max_lt050": bool(
                rec["max_seqid_tmalign_struct_shorter"] < 0.25 and rec["max_tm_max"] < 0.50
            ),
        }
        # Round floating-point summary scalars cleanly to 6 decimals
        for fk in list(rec.keys()):
            if fk.startswith("max_") and isinstance(rec[fk], float):
                rec[fk] = round(rec[fk], 6)
        records_by_dataset[dname].append(rec)
        for vk, varr in item["pairwise_vectors"].items():
            pair_vecs_by_dataset[dname].setdefault(vk, []).append(varr)

    summary_metric_fields = [
        ("max_seqid_global_query", (0.25, 0.30, 0.50)),
        ("max_seqid_global_aln_cols", (0.25, 0.30, 0.50)),
        ("max_seqid_local_sw_domain", (0.25, 0.30, 0.50)),
        ("max_seqid_strict_dual_max", (0.25, 0.30, 0.50)),
        ("max_seqid_tmalign_struct_shorter", (0.25, 0.30, 0.50)),
        ("max_seqid_tmalign_struct_query", (0.25, 0.30, 0.50)),
        ("max_seqid_tmalign_struct_aligned", (0.25, 0.30, 0.50)),
        ("max_seqid_local_query", (0.25, 0.30, 0.50)),
        ("max_seqid_local_aln_cols_floor40", (0.25, 0.30, 0.50)),
        ("max_seqid_local_shorter_raw", (0.25, 0.30, 0.50)),
        ("max_seqid_global_shorter_raw", (0.25, 0.30, 0.50)),
        ("max_tm_norm_query", (0.40, 0.50, 0.60)),
        ("max_tm_norm_train", (0.40, 0.50, 0.60)),
        ("max_tm_max", (0.40, 0.50, 0.60)),
        ("max_tm_norm_query_sym", (0.40, 0.50, 0.60)),
        ("max_tm_norm_train_sym", (0.40, 0.50, 0.60)),
        ("max_tm_max_sym", (0.40, 0.50, 0.60)),
    ]

    def _summarize_cohort_records(
        recs: List[Dict[str, Any]], pair_vecs: Optional[Dict[str, List[np.ndarray]]] = None
    ) -> Dict[str, Any]:
        mut_w = np.array([r["n_mutations"] for r in recs], dtype=np.int64)
        l_arr = np.array([r["L_query"] for r in recs], dtype=np.float64)
        nearest_neighbor_dist: Dict[str, Any] = {}
        for m_field, thrs in summary_metric_fields:
            vals = np.array([r[m_field] for r in recs], dtype=np.float64)
            nearest_neighbor_dist[m_field] = summarize_1d_distribution(vals, mut_weights=mut_w, thresholds_lt=thrs)

        dual_counts: Dict[str, Any] = {}
        for flag_name in recs[0]["stratum_flags"].keys():
            mask = np.array([bool(r["stratum_flags"][flag_name]) for r in recs], dtype=bool)
            p_cnt = int(mask.sum())
            m_cnt = int(mut_w[mask].sum())
            dual_counts[flag_name] = {
                "n_proteins": p_cnt,
                "total_proteins": int(len(recs)),
                "protein_fraction": round(float(p_cnt / len(recs)), 5),
                "n_mutations": m_cnt,
                "total_mutations": int(mut_w.sum()),
                "mutation_fraction": round(float(m_cnt / max(int(mut_w.sum()), 1)), 5),
            }

        all_pairs_dist: Dict[str, Any] = {}
        if pair_vecs:
            for vk, arr_list in pair_vecs.items():
                flat = np.concatenate(arr_list)
                thrs = (0.40, 0.50, 0.60) if vk.startswith("tm_") else (0.25, 0.30, 0.50)
                all_pairs_dist[vk] = summarize_1d_distribution(flat, mut_weights=None, thresholds_lt=thrs)

        return {
            "n_proteins": int(len(recs)),
            "n_train_scaffolds": int(len(train_items)),
            "n_total_pairs": int(len(recs) * len(train_items)),
            "n_mutations": int(mut_w.sum()),
            "query_length_distribution": summarize_1d_distribution(l_arr, thresholds_lt=()),
            "per_protein_max_over_243_train_scaffolds": nearest_neighbor_dist,
            "dual_independence_stratum_counts": dual_counts,
            "all_pairwise_Px243_matrix_distributions": all_pairs_dist,
        }

    dataset_distributions: Dict[str, Any] = {}
    for dname, _ in cohort_tables:
        dataset_distributions[dname] = _summarize_cohort_records(
            records_by_dataset[dname], pair_vecs_by_dataset[dname]
        )

    # Pooled 180 external non-Mega-Scale test proteins (S669 [94] + Ssym [15] + FireProt-HF [70] + TP53 [1])
    ext_180_recs = (
        records_by_dataset["S669"]
        + records_by_dataset["Ssym"]
        + records_by_dataset["FireProt_HF"]
        + records_by_dataset["TP53"]
    )
    ext_180_vecs = {
        vk: (
            pair_vecs_by_dataset["S669"][vk]
            + pair_vecs_by_dataset["Ssym"][vk]
            + pair_vecs_by_dataset["FireProt_HF"][vk]
            + pair_vecs_by_dataset["TP53"][vk]
        )
        for vk in pair_vecs_by_dataset["S669"]
    }
    dataset_distributions["Pooled_External_NonMega_180"] = _summarize_cohort_records(ext_180_recs, ext_180_vecs)

    # 4. MODRES polypeptide residue sensitivity check & Ssym mutant-crystal check
    canon_lookup = {(r["dataset"], r["prot_id"]): r for d_recs in records_by_dataset.values() for r in d_recs}
    modres_sensitivity_report: List[Dict[str, Any]] = []
    for m_item, (_, pid, seq_mod, _, _) in zip(modres_results, modres_tasks):
        m_rec = m_item["record"]
        c_rec = canon_lookup[(m_rec["dataset"], pid)]
        s1_same = (
            bool(m_rec["max_seqid_global_query"] < 0.25 and m_rec["max_tm_norm_query"] < 0.50)
            == c_rec["stratum_flags"]["stratum1_global_query_lt025_and_tm_q_lt050"]
        ) and (
            bool(m_rec["max_seqid_strict_dual_max"] < 0.25 and m_rec["max_tm_norm_query"] < 0.50)
            == c_rec["stratum_flags"]["stratum1_strict_dual_seqid_lt025_and_tm_q_lt050"]
        )
        s2_same = (
            bool(m_rec["max_seqid_global_query"] < 0.25 and m_rec["max_tm_max"] < 0.50)
            == c_rec["stratum_flags"]["stratum2_global_query_lt025_and_tm_max_lt050"]
        ) and (
            bool(m_rec["max_seqid_strict_dual_max"] < 0.25 and m_rec["max_tm_max"] < 0.50)
            == c_rec["stratum_flags"]["stratum2_strict_dual_seqid_lt025_and_tm_max_lt050"]
        )
        modres_sensitivity_report.append(
            {
                "dataset": m_rec["dataset"],
                "prot_id": pid,
                "L_canonical": c_rec["L_query"],
                "L_resolved_modres": len(seq_mod),
                "canonical_max_seqid_global_query": c_rec["max_seqid_global_query"],
                "modres_max_seqid_global_query": round(m_rec["max_seqid_global_query"], 6),
                "canonical_max_seqid_local_sw_domain": c_rec["max_seqid_local_sw_domain"],
                "modres_max_seqid_local_sw_domain": round(m_rec["max_seqid_local_sw_domain"], 6),
                "canonical_max_tm_norm_query": c_rec["max_tm_norm_query"],
                "modres_max_tm_norm_query": round(m_rec["max_tm_norm_query"], 6),
                "canonical_max_tm_max": c_rec["max_tm_max"],
                "modres_max_tm_max": round(m_rec["max_tm_max"], 6),
                "stratum1_unchanged": bool(s1_same),
                "stratum2_unchanged": bool(s2_same),
            }
        )

    ssym_wt_lookup = {r["prot_id"]: r for r in records_by_dataset["Ssym"]}
    n_inv_s1_glob_changed = 0
    n_inv_s2_glob_changed = 0
    max_inv_vs_wt_tm_q_diff = 0.0
    max_inv_vs_wt_tm_max_diff = 0.0
    inv_s2_diff_examples: List[Dict[str, Any]] = []
    for inv_item in ssym_inv_results:
        irec = inv_item["record"]
        wt_pid = ssym_inv_to_wt[irec["prot_id"]]
        wrec = ssym_wt_lookup[wt_pid]
        max_inv_vs_wt_tm_q_diff = max(max_inv_vs_wt_tm_q_diff, abs(irec["max_tm_norm_query"] - wrec["max_tm_norm_query"]))
        max_inv_vs_wt_tm_max_diff = max(max_inv_vs_wt_tm_max_diff, abs(irec["max_tm_max"] - wrec["max_tm_max"]))
        inv_s1 = bool(irec["max_seqid_global_query"] < 0.25 and irec["max_tm_norm_query"] < 0.50)
        inv_s2 = bool(irec["max_seqid_global_query"] < 0.25 and irec["max_tm_max"] < 0.50)
        if inv_s1 != wrec["stratum_flags"]["stratum1_global_query_lt025_and_tm_q_lt050"]:
            n_inv_s1_glob_changed += 1
        if inv_s2 != wrec["stratum_flags"]["stratum2_global_query_lt025_and_tm_max_lt050"]:
            n_inv_s2_glob_changed += 1
            inv_s2_diff_examples.append(
                {
                    "prot_id_inv": irec["prot_id"],
                    "parent_wt": wt_pid,
                    "wt_max_tm_max": wrec["max_tm_max"],
                    "inv_max_tm_max": round(irec["max_tm_max"], 6),
                }
            )

    ssym_mutant_crystal_audit = {
        "n_mutant_crystal_chains_checked": len(ssym_inv_results),
        "n_pairs_evaluated": len(ssym_inv_results) * len(train_items),
        "max_abs_diff_tm_norm_query_vs_parent_wt": round(max_inv_vs_wt_tm_q_diff, 5),
        "max_abs_diff_tm_max_vs_parent_wt": round(max_inv_vs_wt_tm_max_diff, 5),
        "stratum1_membership_disagreements_vs_parent_wt": int(n_inv_s1_glob_changed),
        "stratum2_membership_disagreements_vs_parent_wt": int(n_inv_s2_glob_changed),
        "stratum2_disagreement_details": inv_s2_diff_examples[:10],
    }

    # 5. Load model predictions & run 2,000-rep wild-type protein-cluster bootstrap across strata
    print(f"[4/6] Running {args.n_boot}-replicate wild-type protein-cluster bootstrap across dual-independence strata...")
    df_s669 = pd.read_csv(res_dir / "preds_thermostate_s669_dual3d.csv")
    df_s669_2026 = pd.read_csv(res_dir / "preds_2025_2026_s669.csv")
    assert len(df_s669) == 669 and np.allclose(df_s669["spurs_dir"].values, df_s669_2026["spurs_dir"].values, atol=1e-6)
    df_s669["spurs_inv_seqswap"] = df_s669_2026["spurs_inv_seqswap"].values

    df_ssym = pd.read_csv(res_dir / "preds_thermostate_ssym_dual.csv")
    tm_ss_dir_p = locate_archived_thermompnn_csv("thermompnn_ssym_dir.csv", base_dir=base_dir)
    tm_ss_inv_p = locate_archived_thermompnn_csv("thermompnn_ssym_inv.csv", base_dir=base_dir)
    has_tm_ssym = tm_ss_dir_p is not None and tm_ss_inv_p is not None
    if has_tm_ssym:
        tm_ss_dir = pd.read_csv(tm_ss_dir_p)
        tm_ss_inv = pd.read_csv(tm_ss_inv_p)
        assert (df_ssym["pair_id"].values == tm_ss_dir["pair_id"].values).all()
        assert (df_ssym["pair_id"].values == tm_ss_inv["pair_id"].values).all()
        assert np.allclose(df_ssym["ddG_dir"].values, tm_ss_dir["ddG"].values, atol=1e-6)
        assert np.allclose(df_ssym["ddG_inv"].values, tm_ss_inv["ddG"].values, atol=1e-6)
        df_ssym["thermompnn_dir"] = tm_ss_dir["thermompnn_pred"].values
        df_ssym["thermompnn_inv"] = tm_ss_inv["thermompnn_pred"].values
    else:
        print(
            "[WARN] `results/thermompnn_ssym_{dir,inv}.csv` not found; skipping optional ThermoMPNN Ssym strata. "
            "Extract `thermostate_benchmark_results_v1.0.0.tar.gz` to include ThermoMPNN Ssym comparisons."
        )

    df_mega_preds = pd.read_csv(res_dir / "preds_thermostate_mega_test.csv")
    tm_mega_p = locate_archived_thermompnn_csv("thermompnn_mega_test.csv", base_dir=base_dir)
    has_tm_mega = tm_mega_p is not None
    if has_tm_mega:
        tm_mega_csv = pd.read_csv(tm_mega_p)
        assert len(df_mega_preds) == 28172 and len(tm_mega_csv) == 28172
        assert (df_mega_preds["prot_id"].values == tm_mega_csv["prot_id"].values).all()
        assert (df_mega_preds["pos_idx"].values == tm_mega_csv["pos_idx"].values).all()
        assert np.allclose(df_mega_preds["ddG"].values, tm_mega_csv["ddG"].values, atol=1e-5)
        df_mega_preds["thermompnn_pred"] = tm_mega_csv["thermompnn_pred"].values
    else:
        print(
            "[WARN] `results/thermompnn_mega_test.csv` not found; skipping optional ThermoMPNN Mega-Scale strata. "
            "Extract `thermostate_benchmark_results_v1.0.0.tar.gz` to include ThermoMPNN Mega-Scale comparisons."
        )

    df_tp53_comp = pd.read_csv(res_dir / "tp53_42muts_comparison.csv")
    assert len(df_tp53_comp) == 42

    s669_dual3d_models = [
        ("ThermoState_5Fold", "ddG_pred_dir", "ddG_pred_inv3d"),
        ("SPURS", "spurs_dir", "spurs_inv_dual"),
        ("ThermoMPNN", "thermompnn_dir", "thermompnn_inv_relaxed"),
    ]
    s669_singlebb_models = [
        ("ThermoState_5Fold", "ddG_pred_dir", "ddG_pred_inv_single_bb"),
        ("SPURS", "spurs_dir", "spurs_inv_seqswap"),
        ("ThermoMPNN", "thermompnn_dir", "thermompnn_inv_seqswap"),
    ]
    ssym_dual_models = [
        ("ThermoState_5Fold", "ddG_pred_dir", "ddG_pred_inv"),
        ("SPURS", "spurs_dir", "spurs_inv"),
    ] + ([("ThermoMPNN", "thermompnn_dir", "thermompnn_inv")] if has_tm_ssym else [])
    fp_models = [
        ("ThermoState_5Fold", "pred_full"),
        ("SPURS", "pred_spurs"),
        ("ThermoMPNN", "pred_thermompnn"),
    ]
    mega_models = [("ThermoState_5Fold", "ddG_pred")] + (
        [("ThermoMPNN", "thermompnn_pred")] if has_tm_mega else []
    )
    tp53_models = [
        ("ThermoState_5Fold", "ddG_pred"),
        ("SPURS", "spurs_ddG"),
        ("ThermoMPNN", "thermompnn_ddG"),
    ]

    def _build_protein_strata_sets(recs: List[Dict[str, Any]]) -> Dict[str, set]:
        all_ids = {r["prot_id"] for r in recs}
        return {
            "All": all_ids,
            # Primary Stratum 1 & Stratum 2: Query-normalized Global SeqID < 25% + TM cutoffs
            "Stratum1_GlobalQuerySeqID_lt25_AND_TMquery_lt050": {
                r["prot_id"] for r in recs if r["max_seqid_global_query"] < 0.25 and r["max_tm_norm_query"] < 0.50
            },
            "Stratum2_GlobalQuerySeqID_lt25_AND_TMmax_lt050": {
                r["prot_id"] for r in recs if r["max_seqid_global_query"] < 0.25 and r["max_tm_max"] < 0.50
            },
            # Local Domain-Homology Smith-Waterman SeqID < 25% + TM cutoffs
            "Stratum1_LocalDomainSWSeqID_lt25_AND_TMquery_lt050": {
                r["prot_id"] for r in recs if r["max_seqid_local_sw_domain"] < 0.25 and r["max_tm_norm_query"] < 0.50
            },
            "Stratum2_LocalDomainSWSeqID_lt25_AND_TMmax_lt050": {
                r["prot_id"] for r in recs if r["max_seqid_local_sw_domain"] < 0.25 and r["max_tm_max"] < 0.50
            },
            # Strictest Dual Sequence Independence (BOTH GlobalQuery < 25% AND LocalDomainSW < 25%) + TM cutoffs
            "Stratum1_StrictDualSeqID_lt25_AND_TMquery_lt050": {
                r["prot_id"] for r in recs if r["max_seqid_strict_dual_max"] < 0.25 and r["max_tm_norm_query"] < 0.50
            },
            "Stratum2_StrictDualSeqID_lt25_AND_TMmax_lt050": {
                r["prot_id"] for r in recs if r["max_seqid_strict_dual_max"] < 0.25 and r["max_tm_max"] < 0.50
            },
            # 3D Structure-Superposed Shorter-Chain SeqID (`N_ident_tmalign / min(L_q, L_t) < 25%`) + TM cutoffs
            "Stratum1_TMalignShorterSeqID_lt25_AND_TMquery_lt050": {
                r["prot_id"]
                for r in recs
                if r["max_seqid_tmalign_struct_shorter"] < 0.25 and r["max_tm_norm_query"] < 0.50
            },
            "Stratum2_TMalignShorterSeqID_lt25_AND_TMmax_lt050": {
                r["prot_id"]
                for r in recs
                if r["max_seqid_tmalign_struct_shorter"] < 0.25 and r["max_tm_max"] < 0.50
            },
            # Ultra-conservative unthresholded local shorter-chain SeqID (`N_ident_local / min(L_q, L_t) < 25%`)
            "Sensitivity_Stratum1_UnthresholdedLocalShorter_lt25_AND_TMquery_lt050": {
                r["prot_id"]
                for r in recs
                if r["max_seqid_local_shorter_raw"] < 0.25 and r["max_tm_norm_query"] < 0.50
            },
            "Sensitivity_Stratum2_UnthresholdedLocalShorter_lt25_AND_TMmax_lt050": {
                r["prot_id"] for r in recs if r["max_seqid_local_shorter_raw"] < 0.25 and r["max_tm_max"] < 0.50
            },
            # Pure 3D Fold-Independence Controls (regardless of 1D SeqID) & Symmetrized TM-align Order Checks
            "FoldOnly_TMquery_lt050": {r["prot_id"] for r in recs if r["max_tm_norm_query"] < 0.50},
            "FoldOnly_TMmax_lt050": {r["prot_id"] for r in recs if r["max_tm_max"] < 0.50},
            "Sensitivity_Stratum1_StrictDualSeqID_lt25_AND_TMquerySym_lt050": {
                r["prot_id"]
                for r in recs
                if r["max_seqid_strict_dual_max"] < 0.25 and r["max_tm_norm_query_sym"] < 0.50
            },
            "Sensitivity_Stratum2_StrictDualSeqID_lt25_AND_TMmaxSym_lt050": {
                r["prot_id"] for r in recs if r["max_seqid_strict_dual_max"] < 0.25 and r["max_tm_max_sym"] < 0.50
            },
        }

    s669_sets = _build_protein_strata_sets(records_by_dataset["S669"])
    ssym_sets = _build_protein_strata_sets(records_by_dataset["Ssym"])
    fp_sets = _build_protein_strata_sets(records_by_dataset["FireProt_HF"])
    mega_sets = _build_protein_strata_sets(records_by_dataset["MegaScale_Test"])
    tp53_sets = _build_protein_strata_sets(records_by_dataset["TP53"])

    s669_dual3d_eval = {
        sname: evaluate_bidirectional_stratum(
            df_s669[df_s669["prot_id"].isin(pset)],
            cluster_col="prot_id",
            y_dir_col="y_dir",
            y_inv_col="y_inv",
            models_cols=s669_dual3d_models,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        for sname, pset in s669_sets.items()
    }
    s669_singlebb_eval = {
        sname: evaluate_bidirectional_stratum(
            df_s669[df_s669["prot_id"].isin(pset)],
            cluster_col="prot_id",
            y_dir_col="y_dir",
            y_inv_col="y_inv",
            models_cols=s669_singlebb_models,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        for sname, pset in s669_sets.items()
    }
    ssym_dual_eval = {
        sname: evaluate_bidirectional_stratum(
            df_ssym[df_ssym["prot_id_dir"].isin(pset)],
            cluster_col="prot_id_dir",
            y_dir_col="ddG_dir",
            y_inv_col="ddG_inv",
            models_cols=ssym_dual_models,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        for sname, pset in ssym_sets.items()
    }
    fp_eval = {
        sname: evaluate_unidirectional_stratum(
            df_fp_preds[df_fp_preds["prot_id"].isin(pset)],
            cluster_col="prot_id",
            y_col="ddG",
            models_cols=fp_models,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        for sname, pset in fp_sets.items()
    }
    mega_eval = {
        sname: evaluate_unidirectional_stratum(
            df_mega_preds[df_mega_preds["prot_id"].isin(pset)],
            cluster_col="prot_id",
            y_col="ddG",
            models_cols=mega_models,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        for sname, pset in mega_sets.items()
    }
    tp53_eval = {
        sname: evaluate_unidirectional_stratum(
            df_tp53_comp[df_tp53_comp["prot_id"].isin(pset)],
            cluster_col="prot_id",
            y_col="ddG",
            models_cols=tp53_models,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        for sname, pset in tp53_sets.items()
    }

    # 6. Parity check against manuscript Tables 1 & 3 and Supplementary Table S4
    parity_specs = [
        ("S669 ThermoState r_bar", s669_dual3d_eval["All"]["models"], "ThermoState_5Fold", "r_bar", 0.50381),
        ("S669 SPURS r_bar", s669_dual3d_eval["All"]["models"], "SPURS", "r_bar", 0.47212),
        ("S669 ThermoMPNN r_bar", s669_dual3d_eval["All"]["models"], "ThermoMPNN", "r_bar", 0.43401),
        ("Ssym ThermoState r_bar", ssym_dual_eval["All"]["models"], "ThermoState_5Fold", "r_bar", 0.68777),
        ("Ssym SPURS r_bar", ssym_dual_eval["All"]["models"], "SPURS", "r_bar", 0.68639),
        ("Ssym ThermoMPNN r_dir", ssym_dual_eval["All"]["models"], "ThermoMPNN", "r_dir", 0.71210),
        ("Ssym ThermoMPNN r_inv", ssym_dual_eval["All"]["models"], "ThermoMPNN", "r_inv", 0.59964),
        ("FireProt ThermoState r", fp_eval["All"]["models"], "ThermoState_5Fold", "r", 0.60695),
        ("FireProt SPURS r", fp_eval["All"]["models"], "SPURS", "r", 0.59496),
        ("FireProt ThermoMPNN r", fp_eval["All"]["models"], "ThermoMPNN", "r", 0.59070),
        ("Mega ThermoState r", mega_eval["All"]["models"], "ThermoState_5Fold", "r", 0.77666),
        ("Mega ThermoMPNN r", mega_eval["All"]["models"], "ThermoMPNN", "r", 0.75397),
        ("TP53 ThermoState r", tp53_eval["All"]["models"], "ThermoState_5Fold", "r", 0.79863),
    ]
    n_parity_warn = 0
    for label_p, mdict_p, mkey_p, stat_k, exp_v in parity_specs:
        if mkey_p not in mdict_p:
            continue
        obs_v = float(mdict_p[mkey_p][stat_k])
        delta_p = abs(obs_v - exp_v)
        if delta_p >= 1e-4:
            n_parity_warn += 1
            msg_p = f"[5/6][WARN] {label_p} parity delta={delta_p:.5f} (obs={obs_v:.5f}, manuscript={exp_v:.5f})"
            if args.strict_manuscript_parity:
                raise AssertionError(msg_p)
            print(msg_p)
    if n_parity_warn == 0:
        print("[5/6] All baseline parity assertions against manuscript Tables 1 & 3 and Table S4 passed (tol < 1e-4)!")

    output_payload: Dict[str, Any] = {
        "metadata": {
            "task_id": "R3-M6-S2",
            "title": (
                "Complete Pairwise Sequence-Identity and 3D TM-align Structural-Similarity Audit "
                "Between the 243 Mega-Scale Development Scaffolds and External Evaluation Benchmarks "
                "(S669, Ssym, FireProt-HF, TP53, and Mega-Scale Test) with Dual-Independence "
                "Protein-Cluster Bootstrap Evaluations"
            ),
            "development_scaffolds": {
                "n_scaffolds": 243,
                "mega_train_scaffolds": 214,
                "mega_train_mutations": 191617,
                "mega_val_scaffolds": 29,
                "mega_val_mutations": 25420,
                "total_development_mutations": 217037,
                "verified_match_with_fold_scaffolds_5fold_json": True,
                "length_distribution_aa": summarize_1d_distribution(
                    np.array(dev_lengths, dtype=np.float64), thresholds_lt=()
                ),
            },
            "evaluation_cohorts_evaluated": {
                "S669": {"n_proteins": 94, "n_mutations": 669, "n_pairs_vs_dev": 94 * 243},
                "Ssym": {
                    "n_wildtype_scaffolds": 15,
                    "n_paired_crystal_mutations": 342,
                    "n_pairs_vs_dev": 15 * 243,
                    "n_mutant_crystals_cross_checked": 342,
                },
                "FireProt_HF": {"n_proteins": 70, "n_mutations": 1696, "n_pairs_vs_dev": 70 * 243},
                "TP53": {"n_proteins": 1, "n_mutations": 42, "n_pairs_vs_dev": 1 * 243},
                "MegaScale_Test": {"n_proteins": 28, "n_mutations": 28172, "n_pairs_vs_dev": 28 * 243},
                "total_primary_query_proteins": 208,
                "total_primary_pairs": 208 * 243,
            },
            "sequence_identity_definitions": {
                "aligner": "Bio.Align.PairwiseAligner (Biopython exact dynamic programming)",
                "substitution_matrix": "BLOSUM62",
                "gap_penalties": "NCBI BLASTP standard affine gap penalties: open_gap_score = -11.0, extend_gap_score = -1.0",
                "seqid_global_query": (
                    "Needleman-Wunsch global alignment (`mode='global'`): `N_ident_global / L_q`, where `L_q` is "
                    "the external evaluation query chain length. Primary query-normalized global sequence identity."
                ),
                "seqid_global_aln_cols": (
                    "Needleman-Wunsch global alignment (`mode='global'`): `N_ident_global / L_aln_cols_global`, "
                    "where `L_aln_cols_global = L_q + L_t - N_aligned_pairs_global` is the total number of global "
                    "alignment columns including internal and terminal gaps (standard EMBOSS `needle` convention)."
                ),
                "seqid_local_sw_domain": (
                    "Smith-Waterman local alignment (`mode='local'`): `N_ident_local / max(q_end - q_start, t_end - t_start)` "
                    "for non-trivial domain-scale local alignments (`SW_score >= 45.0` and `max(q_span, t_span) >= 30` aa; "
                    "`0.0` otherwise). Exact local domain-homology criterion used in `src/prepare_s669_dual3d_and_fireprot.py`, "
                    "catching any homologous >=30-aa domain embedded inside a multi-domain query enzyme without false-positive "
                    "4-12 aa micro-motif noise."
                ),
                "seqid_strict_dual_max": (
                    "`max(seqid_global_query, seqid_local_sw_domain)` for each `(q, t)` pair. Requiring "
                    "`max_t seqid_strict_dual_max(q, t) < 0.25` simultaneously enforces BOTH query-normalized global "
                    "sequence identity `< 25%` AND local domain-level sequence identity `< 25%`."
                ),
                "seqid_tmalign_struct_shorter": (
                    "`N_ident_tmalign / min(L_q, L_t)`, where `N_ident_tmalign` counts identical residue pairs in the "
                    "3D `TM-align` structural superposition, normalized by the shorter chain length `min(L_q, L_t)`. "
                    "Provides a physically superposed shorter-chain sequence identity immune to 1D gap-scattering."
                ),
                "diagnostic_unthresholded_shorter_chain_note": (
                    "Unthresholded 1D shorter-chain ratios (`seqid_global_shorter_raw = N_ident_global / min(L_q, L_t)` "
                    "and `seqid_local_shorter_raw = N_ident_local / min(L_q, L_t)`) are also reported in full for "
                    "completeness. Because Mega-Scale development scaffolds are 32-72 aa miniproteins (median 46 aa), "
                    "globally aligning a 43-aa sequence across a 300-450 aa enzyme scatters terminal/internal gaps to "
                    "match ~18-27 isolated residues (`N_ident_global / L_t ~ 0.43`), and taking the maximum over 243 "
                    "independent 43-aa trials in unthresholded local alignment yields ~12/43 (~0.28, raw BLOSUM62 score "
                    "26-34 < 45) by extreme-value chance even when 3D superposed shorter-chain identity (`N_ident_tmalign / "
                    "min(L_q, L_t)`) is < 0.15."
                ),
            },
            "structural_similarity_definitions": {
                "algorithm": "Exact C++ TM-align (Zhang & Skolnick, Nucleic Acids Res. 2005) via `tmtools`",
                "startup_normalization_unit_test": unit_test_info,
                "tm_norm_query": (
                    "`tm_align(q, t).tm_norm_chain1`: TM-score normalized by external evaluation query chain length `L_q` "
                    "(standard global fold similarity of the test protein)."
                ),
                "tm_norm_train": (
                    "`tm_align(q, t).tm_norm_chain2`: TM-score normalized by Mega-Scale development domain length `L_t` "
                    "(32-72 aa). Detects whether a multi-domain or large globular query protein contains a sub-domain or "
                    "supersecondary-structure motif (e.g. 35-45 aa HHH / EHEE / HEEH bundle) geometrically similar to any "
                    "Mega-Scale miniprotein."
                ),
                "tm_max": (
                    "`max(TM_norm_query, TM_norm_train)` for each `(q, t)` pair. Because 35-45 aa alpha-hairpin (`HHH`) "
                    "and beta-alpha-beta (`EHEE`) supersecondary motifs occur ubiquitously inside unrelated 150-540 aa "
                    "globular enzymes (`d_0(40) = 1.82 A`), `max_t TM_norm_train < 0.50` is an ultra-stringent motif-level "
                    "filter (retaining 13/94 S669, 1/15 Ssym [`5PTI_A`], and 12/70 FireProt-HF scaffolds), whereas "
                    "`max_t TM_norm_query < 0.50` measures standard whole-chain fold independence (retaining 82/94 S669, "
                    "15/15 Ssym, 68/70 FireProt-HF, and 1/1 TP53)."
                ),
                "symmetrized_order_check": (
                    "Evaluates both `tm_align(q, t)` and `tm_align(t, q)` across all 50,544 pairs to verify that "
                    "TM-align heuristic seed-order differences never alter Stratum 1 or Stratum 2 conclusions."
                ),
            },
            "bootstrap_and_statistical_protocol": {
                "primary_inference": (
                    "2,000-replicate paired wild-type protein-cluster bootstrap 95% percentile confidence intervals "
                    "(`seed = 2027`), resampling wild-type protein clusters (`prot_id`; `prot_id_dir` [15 WT scaffolds] "
                    "on Ssym) with replacement and preserving forward/reverse pairing within each cluster."
                ),
                "small_cluster_handling": (
                    "When a stratum contains fewer than 2 wild-type protein clusters (e.g., Ssym Stratum 2 where only "
                    "`5PTI_A` [P = 1, N = 5] has `max_t TM_max < 0.50`, or TP53 [P = 1, N = 42]), protein-cluster "
                    "bootstrap CIs are explicitly set to `[None, None]`."
                ),
                "wilcoxon_sensitivity_scope": (
                    "Descriptive paired Wilcoxon signed-rank tests are computed on per-mutation absolute errors; on "
                    "bidirectional S669 and Ssym, forward and reverse absolute errors are first collapsed per mutation "
                    "to `0.5 * (|y_dir - p_dir| + |y_inv - p_inv|)` over `N` mutations to avoid `2N` directional "
                    "pseudoreplication."
                ),
            },
            "runtime_seconds": round(time.time() - t_start, 2),
        },
        "exact_identifier_and_sequence_overlap_audit": exact_overlap_audit,
        "chain_remapping_and_modres_audit": {
            "single_chain_pdb_id_remappings": chain_remap_logs,
            "modres_polypeptide_chain_sensitivity": modres_sensitivity_report,
            "ssym_mutant_crystal_342_consistency": ssym_mutant_crystal_audit,
        },
        "similarity_distributions_vs_243_megascale_dev": dataset_distributions,
        "stratified_benchmark_evaluations": {
            "S669_Dual3D": s669_dual3d_eval,
            "S669_SingleBackbone_Control": s669_singlebb_eval,
            "Ssym_PairedCrystal_Dual": ssym_dual_eval,
            "FireProt_HF": fp_eval,
            "MegaScale_Test_Reference": mega_eval,
            "TP53_2OCJ_Reference": tp53_eval,
        },
        "per_protein_similarity_manifest": records_by_dataset,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    print(f"[6/6] Saved complete verified similarity audit JSON -> {out_json} ({out_json.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
