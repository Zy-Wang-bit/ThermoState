"""
Download experimental PDB crystal structures from RCSB, verify residue-level mutation
mapping across benchmark datasets (Mega-Scale, S669, Ssym-direct, Ssym-inverse,
and human TP53), compute experimental WT-vs-Mutant local 3D coordinate displacements
on Ssym, and apply local sequence-alignment and MMseqs2 `train_s669` scaffold filtering between
Mega-Scale training/validation scaffolds and held-out benchmark sets.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFParser, PDBIO, PDBParser
from Bio.SeqUtils import seq1

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
DATA_DIR = BASE_DIR / "data"
PDB_RCSB_DIR = BASE_DIR / "pdb" / "rcsb"
AF_PDB_DIR = BASE_DIR / "pdb" / "megascale" / "AlphaFold_model_PDBs"
PROC_DIR = BASE_DIR / "data" / "processed"

AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def download_one_pdb(pdb_id: str) -> Tuple[str, bool, str]:
    pdb_id = pdb_id.upper().strip()
    out_pdb = PDB_RCSB_DIR / f"{pdb_id}.pdb"
    if out_pdb.exists() and out_pdb.stat().st_size > 500:
        return pdb_id, True, "cached"

    # Try standard PDB format first
    url_pdb = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    try:
        req = urllib.request.Request(url_pdb, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            content = resp.read()
        if len(content) > 500 and b"ATOM" in content:
            out_pdb.write_bytes(content)
            return pdb_id, True, "pdb"
    except Exception:
        pass

    # Fallback: download mmCIF and convert to PDB
    url_cif = f"https://files.rcsb.org/download/{pdb_id}.cif"
    out_cif = PDB_RCSB_DIR / f"{pdb_id}.cif"
    try:
        req = urllib.request.Request(url_cif, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
        out_cif.write_bytes(content)
        parser = MMCIFParser(QUIET=True)
        struct = parser.get_structure(pdb_id, str(out_cif))
        io = PDBIO()
        io.set_structure(struct)
        io.save(str(out_pdb))
        return pdb_id, True, "cif_converted"
    except Exception as e:
        return pdb_id, False, str(e)


def parse_chain_residues(pdb_path: Path, chain_id: str) -> Tuple[str, List[str], List[np.ndarray]]:
    """
    Parse standard amino acid residues from a specific chain in a PDB file.
    Returns:
      seq_str: 1-letter sequence of resolved residues with CA atoms
      res_ids: list of author residue strings (e.g. '104', '104A')
      ca_coords: list of CA 3D coordinates
    """
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(pdb_path.stem, str(pdb_path))
    model = next(struct.get_models())

    target_chain = None
    if chain_id in model:
        target_chain = model[chain_id]
    else:
        for ch in model:
            if ch.id.upper() == chain_id.upper():
                target_chain = ch
                break
        if target_chain is None:
            chains = list(model.get_chains())
            if len(chains) == 1:
                target_chain = chains[0]
            else:
                raise KeyError(f"Chain {chain_id} not found in {pdb_path}")

    seq_chars = []
    res_ids = []
    ca_coords = []
    for res in target_chain:
        hetflag, resseq, icode = res.id
        if hetflag != " " and res.resname not in ("MSE",):
            continue
        if "CA" not in res:
            continue
        aa = "M" if res.resname == "MSE" else seq1(res.resname, custom_map={"MSE": "M"})
        if aa not in AA20:
            continue
        icode_s = icode.strip()
        rid = f"{resseq}{icode_s}"
        seq_chars.append(aa)
        res_ids.append(rid)
        ca_coords.append(res["CA"].coord.astype(np.float32))

    return "".join(seq_chars), res_ids, ca_coords


def map_mut_to_pdb_idx(
    seq_pdb: str,
    res_ids: List[str],
    mut_pdb_str: str,
    wt_seq_ref: Optional[str] = None,
    mut_seq_str: Optional[str] = None,
) -> Optional[int]:
    """
    Locate 0-based index in `seq_pdb` for a mutation string like 'C191Y' or 'S11A'.
    First checks exact author residue ID match (`res_ids`), then falls back to
    global sequence alignment with `wt_seq_ref` if provided.
    """
    wt_aa = mut_pdb_str[0]
    mt_aa = mut_pdb_str[-1]
    pos_label = mut_pdb_str[1:-1].strip()

    if pos_label in res_ids:
        idx = res_ids.index(pos_label)
        if seq_pdb[idx] == wt_aa:
            return idx

    # Try matching integer residue number if insertion code formatting differs
    for idx, rid in enumerate(res_ids):
        if rid == pos_label and seq_pdb[idx] == wt_aa:
            return idx

    # Fallback via sequence alignment when reference wt_sequence + 1-based mut_seq_str exist
    if wt_seq_ref and mut_seq_str:
        try:
            ref_pos = int(mut_seq_str[1:-1]) - 1
            if 0 <= ref_pos < len(wt_seq_ref) and wt_seq_ref[ref_pos] == wt_aa:
                aligner = PairwiseAligner()
                aligner.mode = "global"
                aligner.match_score = 2.0
                aligner.mismatch_score = -1.0
                aligner.open_gap_score = -5.0
                aligner.extend_gap_score = -0.5
                aln = aligner.align(wt_seq_ref, seq_pdb)[0]
                # Map ref_pos in target (0) to query (1)
                aligned_blocks_ref, aligned_blocks_pdb = aln.aligned
                for (r_start, r_end), (p_start, p_end) in zip(aligned_blocks_ref, aligned_blocks_pdb):
                    if r_start <= ref_pos < r_end:
                        cand_idx = p_start + (ref_pos - r_start)
                        if 0 <= cand_idx < len(seq_pdb) and seq_pdb[cand_idx] == wt_aa:
                            return int(cand_idx)
        except Exception:
            pass

    # Secondary fallback: ThermoMPNN gap-offset heuristic for S669
    try:
        pos_int = int(pos_label)
        for offset in (0, -1, 1):
            cand = pos_int + offset
            if 0 <= cand < len(seq_pdb) and seq_pdb[cand] == wt_aa:
                return cand
    except Exception:
        pass

    return None


def compute_max_seq_identity(seq_a: str, test_seqs: List[str], aligner: PairwiseAligner) -> Tuple[float, int]:
    max_id = 0.0
    best_j = -1
    len_a = len(seq_a)
    for j, seq_b in enumerate(test_seqs):
        len_b = len(seq_b)
        min_len = min(len_a, len_b)
        if min_len == 0:
            continue
        aln = aligner.align(seq_a, seq_b)[0]
        # Count exact identical aligned positions
        ident = 0
        aln_len = 0
        for (a0, a1), (b0, b1) in zip(*aln.aligned):
            span = a1 - a0
            aln_len += span
            sub_a = seq_a[a0:a1]
            sub_b = seq_b[b0:b1]
            ident += sum(1 for ca, cb in zip(sub_a, sub_b) if ca == cb)
        # Standard sequence identity normalized by shorter sequence or aligned region (if >=30 residues)
        if aln_len >= 25:
            sid = ident / float(min(min_len, max(aln_len, 30)))
            sid_global = ident / float(min_len)
            score = max(sid_global, ident / float(max(aln_len, 40)))
            if score > max_id:
                max_id = score
                best_j = j
    return max_id, best_j


def main():
    parser = argparse.ArgumentParser(
        description="Download RCSB PDB structures and build processed benchmark .parquet/.csv tables."
    )
    parser.parse_args()

    PDB_RCSB_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Collect all required RCSB PDB IDs across S669, Ssym (WT + Mutant), TP53, plus 2AC0 (TP53-DNA complex)
    df_s669_ab = pd.read_csv(DATA_DIR / "abyssal/datasets/S669.tsv", sep="\t")
    df_s669_tm = pd.read_csv(DATA_DIR / "ThermoMPNN/data_all/testing/s669_clean_dir.csv")
    df_ssym_ab = pd.read_csv(DATA_DIR / "abyssal/datasets/Ssym.tsv", sep="\t")
    df_ssym_dir_tm = pd.read_csv(DATA_DIR / "ThermoMPNN/data_all/testing/ssym-5fold_clean_dir.csv")
    df_ssym_inv_tm = pd.read_csv(DATA_DIR / "ThermoMPNN/data_all/testing/ssym-5fold_clean_inv.csv")
    df_p53_ab = pd.read_csv(DATA_DIR / "abyssal/datasets/p53.tsv", sep="\t")

    pdb_ids: Set[str] = {"2AC0", "2OCJ"}
    for p in df_s669_ab["pdb"].dropna():
        pdb_ids.add(str(p)[:4].upper())
    for p in df_s669_tm["PDB"].dropna():
        pdb_ids.add(str(p)[:4].upper())
    for p in df_ssym_ab["pdb"].dropna():
        pdb_ids.add(str(p)[:4].upper())
    for p in df_ssym_ab["pdb_mutant"].dropna():
        pdb_ids.add(str(p)[:4].upper())
    for p in df_ssym_dir_tm["PDB"].dropna():
        pdb_ids.add(str(p)[:4].upper())
    for p in df_ssym_inv_tm["PDB"].dropna():
        pdb_ids.add(str(p)[:4].upper())
    for p in df_p53_ab["pdb"].dropna():
        pdb_ids.add(str(p)[:4].upper())

    print(f"Downloading/verifying {len(pdb_ids)} unique RCSB PDB structures...")
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(download_one_pdb, pid) for pid in sorted(pdb_ids)]
        for fut in concurrent.futures.as_completed(futs):
            pid, ok, msg = fut.result()
            if not ok:
                failed.append((pid, msg))
    print(f"PDB download finished. Success: {len(pdb_ids) - len(failed)}/{len(pdb_ids)}. Failed: {failed[:10]}")

    # 2. Build standardized mutation tables (all unified to ddG_fold: + = destabilizing, - = stabilizing)
    chain_cache: Dict[Tuple[str, str], Tuple[str, List[str], List[np.ndarray]]] = {}

    def get_chain(pdb_file: Path, chain_id: str):
        key = (str(pdb_file), chain_id)
        if key not in chain_cache:
            chain_cache[key] = parse_chain_residues(pdb_file, chain_id)
        return chain_cache[key]

    # 2A. S669 benchmark (669 single-point mutations)
    s669_records = []
    for i, row in df_s669_ab.iterrows():
        pdb_id = str(row["pdb"]).upper()[:4]
        chain_id = str(row["chain"]).strip()
        pdb_path = PDB_RCSB_DIR / f"{pdb_id}.pdb"
        if not pdb_path.exists():
            continue
        try:
            seq_pdb, res_ids, _ = get_chain(pdb_path, chain_id)
        except Exception:
            continue
        mut_pdb = str(row["mutation_pdb"]).strip()
        mut_seq = str(row["mutation"]).strip()
        wt_aa, mt_aa = mut_pdb[0], mut_pdb[-1]
        pos_idx = map_mut_to_pdb_idx(seq_pdb, res_ids, mut_pdb, str(row["wt_sequence"]), mut_seq)
        if pos_idx is None or seq_pdb[pos_idx] != wt_aa:
            continue
        s669_records.append({
            "dataset": "S669",
            "row_idx": int(i),
            "prot_id": f"{pdb_id}_{chain_id}",
            "pdb_path": str(pdb_path),
            "chain": chain_id,
            "pos_idx": int(pos_idx),
            "wt_aa": wt_aa,
            "mt_aa": mt_aa,
            "mut_pdb": mut_pdb,
            "ddG": float(row["ddG"]),  # abyssal S669: + = destabilizing (mean +0.962)
            "seq": seq_pdb,
        })
    df_s669_clean = pd.DataFrame(s669_records)
    print(f"Mapped S669: {len(df_s669_clean)}/{len(df_s669_ab)} mutations across {df_s669_clean['prot_id'].nunique()} proteins")

    # 2B. Ssym direct (WT crystal) & Ssym inverse (Mutant crystal) + real experimental 3D local relaxation!
    ssym_dir_records = []
    ssym_inv_records = []
    for i, row in df_ssym_ab.iterrows():
        pdb_wt = str(row["pdb"]).upper()[:4]
        ch_wt = str(row["chain"]).strip()
        pdb_mt = str(row["pdb_mutant"]).upper()[:4]
        ch_mt = str(row["chain_mutant"]).strip()
        p_wt = PDB_RCSB_DIR / f"{pdb_wt}.pdb"
        p_mt = PDB_RCSB_DIR / f"{pdb_mt}.pdb"
        if not (p_wt.exists() and p_mt.exists()):
            continue
        try:
            seq_wt, res_wt, ca_wt = get_chain(p_wt, ch_wt)
            seq_mt, res_mt, ca_mt = get_chain(p_mt, ch_mt)
        except Exception:
            continue
        mut_pdb = str(row["mutation_pdb"]).strip()
        mut_seq = str(row["mutation"]).strip()
        wt_aa, mt_aa = mut_pdb[0], mut_pdb[-1]
        idx_wt = map_mut_to_pdb_idx(seq_wt, res_wt, mut_pdb, str(row["wt_sequence"]), mut_seq)
        if idx_wt is None or seq_wt[idx_wt] != wt_aa:
            continue

        # Find corresponding mutated position in mutant crystal structure
        # Build inverse mutation label at the aligned/matching residue
        inv_mut_seq = f"{mt_aa}{mut_seq[1:-1]}{wt_aa}"
        inv_mut_pdb = f"{mt_aa}{mut_pdb[1:-1]}{wt_aa}"
        idx_mt = map_mut_to_pdb_idx(seq_mt, res_mt, inv_mut_pdb, str(row["mutant_sequence"]), inv_mut_seq)
        if idx_mt is None:
            # Align seq_wt (with wt->mt at idx_wt) directly to seq_mt
            seq_wt_mutated = seq_wt[:idx_wt] + mt_aa + seq_wt[idx_wt + 1:]
            idx_mt = map_mut_to_pdb_idx(seq_mt, res_mt, inv_mut_pdb, seq_wt_mutated, f"{mt_aa}{idx_wt+1}{wt_aa}")
        if idx_mt is None or seq_mt[idx_mt] != mt_aa:
            continue

        # Compute experimental local C_alpha relaxation RMSD within 10A shell between WT and Mutant crystals!
        ca_wt_arr = np.stack(ca_wt, axis=0)
        ca_mt_arr = np.stack(ca_mt, axis=0)
        exp_local_rmsd = np.nan
        try:
            # Match common residues by sequence alignment and Kabsch-superimpose 10A shell
            aligner_loc = PairwiseAligner()
            aligner_loc.mode = "global"
            aligner_loc.match_score = 2.0
            aligner_loc.mismatch_score = -1.0
            aligner_loc.open_gap_score = -6.0
            aligner_loc.extend_gap_score = -1.0
            aln = aligner_loc.align(seq_wt, seq_mt)[0]
            pairs_wt, pairs_mt = [], []
            for (a0, a1), (b0, b1) in zip(*aln.aligned):
                for ka, kb in zip(range(a0, a1), range(b0, b1)):
                    pairs_wt.append(ka)
                    pairs_mt.append(kb)
            pts_wt = ca_wt_arr[pairs_wt]
            pts_mt = ca_mt_arr[pairs_mt]
            d_focal = np.linalg.norm(pts_wt - ca_wt_arr[idx_wt], axis=-1)
            shell = (d_focal > 0.1) & (d_focal <= 10.0)
            if shell.sum() >= 5:
                P = pts_wt[shell] - pts_wt[shell].mean(axis=0)
                Q = pts_mt[shell] - pts_mt[shell].mean(axis=0)
                H = P.T @ Q
                U, S, Vt = np.linalg.svd(H)
                d_sign = np.sign(np.linalg.det(U @ Vt))
                R_row = U @ np.diag([1.0, 1.0, d_sign]) @ Vt
                P_rot = P @ R_row
                exp_local_rmsd = float(np.sqrt(np.mean(np.sum((P_rot - Q) ** 2, axis=-1))))
        except Exception:
            pass

        ddg_val = float(row["ddG"])
        ssym_dir_records.append({
            "dataset": "Ssym_dir",
            "pair_id": int(i),
            "prot_id": f"{pdb_wt}_{ch_wt}",
            "pdb_path": str(p_wt),
            "chain": ch_wt,
            "pos_idx": int(idx_wt),
            "wt_aa": wt_aa,
            "mt_aa": mt_aa,
            "mut_pdb": mut_pdb,
            "ddG": ddg_val,
            "exp_local_rmsd": exp_local_rmsd,
            "seq": seq_wt,
        })
        ssym_inv_records.append({
            "dataset": "Ssym_inv",
            "pair_id": int(i),
            "prot_id": f"{pdb_mt}_{ch_mt}",
            "pdb_path": str(p_mt),
            "chain": ch_mt,
            "pos_idx": int(idx_mt),
            "wt_aa": mt_aa,
            "mt_aa": wt_aa,
            "mut_pdb": inv_mut_pdb,
            "ddG": -ddg_val,
            "exp_local_rmsd": exp_local_rmsd,
            "seq": seq_mt,
        })
    df_ssym_dir = pd.DataFrame(ssym_dir_records)
    df_ssym_inv = pd.DataFrame(ssym_inv_records)
    print(f"Mapped Ssym paired (WT & Mutant crystals): {len(df_ssym_dir)}/{len(df_ssym_ab)} pairs")

    # 2C. Human TP53 (42 mutations on 2OCJ_A)
    def build_ext_df(df_in: pd.DataFrame, name: str) -> pd.DataFrame:
        recs = []
        for i, row in df_in.iterrows():
            pdb_id = str(row["pdb"]).upper()[:4]
            chain_id = str(row["chain"]).strip()
            p_path = PDB_RCSB_DIR / f"{pdb_id}.pdb"
            if not p_path.exists():
                continue
            seq_p, res_p, _ = get_chain(p_path, chain_id)
            mut_pdb = str(row["mutation_pdb"]).strip()
            mut_seq = str(row["mutation"]).strip()
            wt_aa, mt_aa = mut_pdb[0], mut_pdb[-1]
            pos_idx = map_mut_to_pdb_idx(seq_p, res_p, mut_pdb, str(row["wt_sequence"]), mut_seq)
            if pos_idx is None or seq_p[pos_idx] != wt_aa:
                continue
            recs.append({
                "dataset": name,
                "row_idx": int(i),
                "prot_id": f"{pdb_id}_{chain_id}",
                "pdb_path": str(p_path),
                "chain": chain_id,
                "pos_idx": int(pos_idx),
                "wt_aa": wt_aa,
                "mt_aa": mt_aa,
                "mut_pdb": mut_pdb,
                "res_num": res_p[pos_idx],
                "ddG": float(row["ddG"]),
                "seq": seq_p,
            })
        return pd.DataFrame(recs)

    df_p53 = build_ext_df(df_p53_ab, "TP53")
    print(f"Mapped TP53: {len(df_p53)}/{len(df_p53_ab)}")

    # 3. Parse Mega-Scale splits & apply local sequence-alignment + MMseqs2 train_s669 scaffold filtering
    with open(DATA_DIR / "ThermoMPNN/dataset_splits/mega_splits.pkl", "rb") as f:
        mega_splits = pickle.load(f)

    def load_mega_csv(rel_path: str, split_label: str) -> pd.DataFrame:
        df = pd.read_csv(DATA_DIR / "ThermoMPNN/data_all" / rel_path, low_memory=False)
        df = df[df["ddG_ML"] != "-"].copy()
        df = df[~df["mut_type"].astype(str).str.contains("ins|del|:", regex=True)].copy()
        df_wt = df[df["mut_type"] == "wt"].drop_duplicates("WT_name").set_index("WT_name")
        df_mut = df[df["mut_type"] != "wt"].copy()

        recs = []
        for wt_name, grp in df_mut.groupby("WT_name"):
            clean_name = str(wt_name).split(".pdb")[0].replace("|", ":")
            pdb_path = AF_PDB_DIR / f"{clean_name}.pdb"
            if not pdb_path.exists():
                continue
            seq_p, res_p, _ = get_chain(pdb_path, "A")
            wt_seq = str(df_wt.loc[wt_name, "aa_seq"]) if wt_name in df_wt.index else str(grp["wt_seq"].iloc[0])
            if len(seq_p) != len(wt_seq):
                continue
            for _, r in grp.iterrows():
                mt_str = str(r["mut_type"]).strip()
                wt_aa, mt_aa = mt_str[0], mt_str[-1]
                pos_idx = int(mt_str[1:-1]) - 1
                if not (0 <= pos_idx < len(wt_seq)) or wt_seq[pos_idx] != wt_aa:
                    continue
                # Negate ddG_ML to match folding ddG (+ = destabilizing), identical to ThermoMPNN line 282
                ddg_fold = -float(r["ddG_ML"])
                recs.append({
                    "dataset": f"MegaScale_{split_label}",
                    "WT_name": str(wt_name),
                    "prot_id": clean_name,
                    "pdb_path": str(pdb_path),
                    "chain": "A",
                    "pos_idx": int(pos_idx),
                    "wt_aa": wt_aa,
                    "mt_aa": mt_aa,
                    "mut_pdb": mt_str,
                    "ddG": ddg_fold,
                    "seq": wt_seq,
                })
        return pd.DataFrame(recs)

    df_mega_train_raw = load_mega_csv("training/mega_train.csv", "train")
    df_mega_val_raw = load_mega_csv("training/mega_val.csv", "val")
    df_mega_test = load_mega_csv("testing/mega_test.csv", "test")
    print(
        f"Loaded Mega-Scale raw: train={len(df_mega_train_raw)} ({df_mega_train_raw['prot_id'].nunique()} prots), "
        f"val={len(df_mega_val_raw)} ({df_mega_val_raw['prot_id'].nunique()} prots), "
        f"test={len(df_mega_test)} ({df_mega_test['prot_id'].nunique()} prots)"
    )

    # Collect ALL unique blind test protein sequences
    blind_test_seqs_dict: Dict[str, str] = {}
    for df_t in (df_mega_test, df_s669_clean, df_ssym_dir, df_ssym_inv, df_p53):
        for pid, s in df_t[["prot_id", "seq"]].drop_duplicates().itertuples(index=False):
            blind_test_seqs_dict[f"{df_t['dataset'].iloc[0]}:{pid}"] = s

    blind_keys = list(blind_test_seqs_dict.keys())
    blind_seqs = [blind_test_seqs_dict[k] for k in blind_keys]

    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5

    # Also enforce ThermoMPNN's MMseqs2 s669 homolog exclusion list (`train_s669`)
    allowed_s669_train = set(mega_splits.get("train_s669", mega_splits["train"]))

    excluded_scaffolds = []
    clean_train_prots = set()
    for wt_name, pid, seq_a in df_mega_train_raw[["WT_name", "prot_id", "seq"]].drop_duplicates().itertuples(index=False):
        max_sid, best_idx = compute_max_seq_identity(seq_a, blind_seqs, aligner)
        if wt_name not in allowed_s669_train or max_sid >= 0.25:
            excluded_scaffolds.append({
                "split": "train",
                "WT_name": wt_name,
                "prot_id": pid,
                "max_seq_id": round(max_sid, 4),
                "closest_test": blind_keys[best_idx] if best_idx >= 0 else "mmseqs_s669",
            })
        else:
            clean_train_prots.add(pid)

    clean_val_prots = set()
    for wt_name, pid, seq_a in df_mega_val_raw[["WT_name", "prot_id", "seq"]].drop_duplicates().itertuples(index=False):
        max_sid, best_idx = compute_max_seq_identity(seq_a, blind_seqs, aligner)
        if max_sid >= 0.25:
            excluded_scaffolds.append({
                "split": "val",
                "WT_name": wt_name,
                "prot_id": pid,
                "max_seq_id": round(max_sid, 4),
                "closest_test": blind_keys[best_idx] if best_idx >= 0 else "none",
            })
        else:
            clean_val_prots.add(pid)

    df_mega_train = df_mega_train_raw[df_mega_train_raw["prot_id"].isin(clean_train_prots)].reset_index(drop=True)
    df_mega_val = df_mega_val_raw[df_mega_val_raw["prot_id"].isin(clean_val_prots)].reset_index(drop=True)

    print(f"Local alignment + MMseqs2 train_s669 filtering removed {len(excluded_scaffolds)} train/val scaffolds:")
    for ex_item in excluded_scaffolds:
        print("  removed:", ex_item)
    print(
        f"Final Leak-Free Mega-Scale: train={len(df_mega_train)} ({df_mega_train['prot_id'].nunique()} scaffolds), "
        f"val={len(df_mega_val)} ({df_mega_val['prot_id'].nunique()} scaffolds)"
    )

    # Save all processed benchmark tables (.parquet + .csv) and summary metadata
    for stem, df_out in (
        ("mega_train", df_mega_train),
        ("mega_val", df_mega_val),
        ("mega_test", df_mega_test),
        ("s669", df_s669_clean),
        ("ssym_dir", df_ssym_dir),
        ("ssym_inv", df_ssym_inv),
        ("tp53", df_p53),
    ):
        df_out.to_parquet(PROC_DIR / f"{stem}.parquet", index=False)
        df_out.to_csv(PROC_DIR / f"{stem}.csv", index=False)

    summary = {
        "mega_train": {"mutations": len(df_mega_train), "proteins": int(df_mega_train["prot_id"].nunique())},
        "mega_val": {"mutations": len(df_mega_val), "proteins": int(df_mega_val["prot_id"].nunique())},
        "mega_test": {"mutations": len(df_mega_test), "proteins": int(df_mega_test["prot_id"].nunique())},
        "s669": {"mutations": len(df_s669_clean), "proteins": int(df_s669_clean["prot_id"].nunique())},
        "ssym_dir": {"mutations": len(df_ssym_dir), "proteins": int(df_ssym_dir["prot_id"].nunique())},
        "ssym_inv": {"mutations": len(df_ssym_inv), "proteins": int(df_ssym_inv["prot_id"].nunique())},
        "tp53": {"mutations": len(df_p53), "proteins": int(df_p53["prot_id"].nunique())},
        "excluded_homologous_scaffolds": excluded_scaffolds,
    }
    (PROC_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved all processed datasets and dataset_summary.json successfully!")


if __name__ == "__main__":
    main()
