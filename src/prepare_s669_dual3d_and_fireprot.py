"""
Preparation pipeline for:
  1. Held-out `FireProt-HF` benchmark (70 non-homologous FireProtDB proteins, N = 1,696 variants
     across 928 loci, annotated with catalytic-pocket, tunnel-bottleneck, and <5.0 A biological
     ligand/cofactor heavy-atom contacts).
  2. `S669 Dual-3D` modeled mutant structures constructed via FoldX 5.1 `BuildModel` (with
     `PDBFixer` fallback) followed by two-zone harmonic C_alpha-restrained all-atom Amber14/GBn2
     energy minimization in OpenMM 8.2 (0.5 vs. 25 kJ mol^-1 A^-2 inside vs. outside 10 A).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(BASE_DIR / "src"))

from download_and_prepare_benchmarks import download_one_pdb
from geometry_utils import AA_TO_IDX, parse_protein_geometry

CRYSTAL_BUFFER_HETATMS = {
    "HOH", "DOD", "WAT", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "PG4", "1PE",
    "P6G", "DMS", "ACT", "ACY", "FMT", "EPE", "TRS", "MES", "CIT", "MPD", "MRD",
    "TLA", "TAR", "BME", "DTT", "SUL", "NO3", "CL", "BR", "IOD", "NA", "K", "LI",
    "CS", "RB", "UNX", "UNL", "MSE", "ACE", "NME", "NH2", "IPA", "EOH", "MOH",
}
BIO_METALS_AND_COFACTORS = {
    "ZN", "MG", "MN", "FE", "FE2", "CU", "CO", "CA", "NI", "HEM", "HEC", "FAD",
    "FMN", "NAD", "NAP", "NDP", "ATP", "ADP", "AMP", "GTP", "GDP", "SAH", "SAM",
    "PLP", "TPP", "COA", "ACO", "MTX", "FOL", "DHF", "SF4", "FES", "CU1",
}


def compute_holo_contact_distances(pdb_path: str, chain_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """Compute minimum heavy-atom distance [A] per residue to biological ligands/cofactors and partner chains."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("holo", pdb_path)
    model = next(struct.get_models())

    target_chain = model[chain_id] if chain_id in model else None
    if target_chain is None:
        for ch in model:
            if ch.id.upper() == chain_id.upper():
                target_chain = ch
                break
        if target_chain is None:
            target_chain = list(model.get_chains())[0]

    lig_coords, ppi_coords = [], []
    for ch in model:
        for res in ch:
            het = res.id[0].strip()
            rname = res.resname.strip().upper()
            if rname in ("DA", "DT", "DG", "DC", "A", "T", "G", "C", "U"):
                for at in res:
                    if (at.element or at.name[0]).strip().upper() not in ("H", "D"):
                        lig_coords.append(at.coord)
            elif het != "" and rname not in CRYSTAL_BUFFER_HETATMS:
                heavy_ats = [at.coord for at in res if (at.element or at.name[0]).strip().upper() not in ("H", "D")]
                if rname in BIO_METALS_AND_COFACTORS or len(heavy_ats) >= 6:
                    lig_coords.extend(heavy_ats)
            elif (het == "" or rname == "MSE") and ch.id != target_chain.id:
                for at in res:
                    if (at.element or at.name[0]).strip().upper() not in ("H", "D"):
                        ppi_coords.append(at.coord)

    lig_arr = np.stack(lig_coords, axis=0) if lig_coords else None
    ppi_arr = np.stack(ppi_coords, axis=0) if ppi_coords else None

    res_heavy_list = []
    for res in target_chain:
        het = res.id[0]
        rname = res.resname.strip()
        if (het != " " and rname != "MSE") or "CA" not in res:
            continue
        aa = "M" if rname == "MSE" else seq1(rname, custom_map={"MSE": "M"})
        if aa not in AA_TO_IDX:
            continue
        pts = np.stack(
            [at.coord for at in res if (at.element or at.name[0]).strip().upper() not in ("H", "D")],
            axis=0,
        )
        res_heavy_list.append(pts)

    L = len(res_heavy_list)
    d_lig = np.full(L, 99.0, dtype=np.float32)
    d_ppi = np.full(L, 99.0, dtype=np.float32)
    for i, pts in enumerate(res_heavy_list):
        if lig_arr is not None:
            d_lig[i] = float(np.linalg.norm(pts[:, None, :] - lig_arr[None, :, :], axis=-1).min())
        if ppi_arr is not None:
            d_ppi[i] = float(np.linalg.norm(pts[:, None, :] - ppi_arr[None, :, :], axis=-1).min())
    return d_lig, d_ppi


def curate_fireprot_hf() -> pd.DataFrame:
    """Curate held-out non-homologous (<25% sequence identity) FireProt-HF benchmark."""
    proc_dir = BASE_DIR / "data" / "processed"
    pdb_dir = BASE_DIR / "pdb" / "rcsb"
    df_tr = pd.read_parquet(proc_dir / "mega_train.parquet")
    df_va = pd.read_parquet(proc_dir / "mega_val.parquet")
    trainval_seqs = sorted(set(df_tr["seq"].unique()) | set(df_va["seq"].unique()))

    df_fp = pd.read_csv(BASE_DIR / "data/ThermoMPNN/data_all/testing/fireprot_HF.csv")
    df_fp = df_fp.dropna(subset=["ddG", "pdb_id_corrected", "chain", "wild_type", "mutation"]).copy()
    df_fp["pdb_clean"] = df_fp["pdb_id_corrected"].astype(str).str.strip().str.upper().str[:4]
    df_fp["chain_clean"] = df_fp["chain"].astype(str).str.strip()
    df_fp = df_fp[~df_fp["pdb_clean"].isin({"2OCJ", "2AC0", "1TUP", "2XWR"})].reset_index(drop=True)

    needed_pdbs = sorted(df_fp["pdb_clean"].unique())
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(download_one_pdb, needed_pdbs))

    m8_path = BASE_DIR / "data/ThermoMPNN/dataset_splits/megascale_vs_fireprot_homologues.m8"
    mmseqs_homol_pdbs: Set[str] = set()
    if m8_path.exists():
        m8_df = pd.read_csv(m8_path, sep="\t", header=None)
        mmseqs_homol_pdbs = set(m8_df[1].astype(str).str.upper().str[:4])

    sw_aligner = PairwiseAligner()
    sw_aligner.mode = "local"
    sw_aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    sw_aligner.open_gap_score = -11.0
    sw_aligner.extend_gap_score = -1.0

    def compute_sw_local_homol_identity(seq_q: str, ref_seqs: List[str]) -> float:
        best_sid = 0.0
        for sr in ref_seqs:
            aln = sw_aligner.align(seq_q, sr)[0]
            if aln.score < 45.0:
                continue
            q_blk, r_blk = aln.aligned
            if len(q_blk) == 0:
                continue
            span = max(int(q_blk[-1][1] - q_blk[0][0]), int(r_blk[-1][1] - r_blk[0][0]))
            if span < 30:
                continue
            ident = sum(
                sum(1 for ca, cb in zip(seq_q[a0:a1], sr[b0:b1]) if ca == cb)
                for (a0, a1), (b0, b1) in zip(q_blk, r_blk)
            )
            best_sid = max(best_sid, ident / float(span))
        return best_sid

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5

    chain_info: Dict[Tuple[str, str], Dict] = {}
    for (pid, ch), grp in df_fp.groupby(["pdb_clean", "chain_clean"]):
        if pid in mmseqs_homol_pdbs:
            continue
        pdb_path = pdb_dir / f"{pid}.pdb"
        if not pdb_path.exists():
            continue
        try:
            pg = parse_protein_geometry(str(pdb_path), ch)
        except Exception:
            continue
        if len(pg["seq"]) < 40:
            continue
        max_sid = compute_sw_local_homol_identity(pg["seq"], trainval_seqs)
        if max_sid >= 0.25:
            continue
        d_lig, d_ppi = compute_holo_contact_distances(str(pdb_path), ch)
        chain_info[(str(pdb_path), ch)] = {
            "pdb_id": pid,
            "chain": ch,
            "protein_name": str(grp["protein_name"].iloc[0]),
            "uniprot_id": str(grp["uniprot_id"].iloc[0]),
            "max_seq_id_to_trainval": float(max_sid),
            "prot_geom": pg,
            "d_lig": d_lig,
            "d_ppi": d_ppi,
        }

    records = []
    for _, r in df_fp.iterrows():
        pdb_path = str(pdb_dir / f"{r['pdb_clean']}.pdb")
        ch = r["chain_clean"]
        if (pdb_path, ch) not in chain_info:
            continue
        info = chain_info[(pdb_path, ch)]
        pg = info["prot_geom"]
        seq_pdb, res_ids = pg["seq"], pg["res_ids"]
        wt = str(r["wild_type"]).strip().upper()
        mt = str(r["mutation"]).strip().upper()
        if wt not in AA_TO_IDX or mt not in AA_TO_IDX or wt == mt:
            continue

        pos_idx: Optional[int] = None
        fp_pseq = str(r.get("pdb_sequence", ""))
        if pd.notna(r.get("pdb_position")) and len(fp_pseq) > 10:
            ppos = int(r["pdb_position"])
            if 0 <= ppos < len(fp_pseq) and fp_pseq[ppos] == wt:
                aln = aligner.align(fp_pseq.replace("X", "-"), seq_pdb)[0]
                for (a0, a1), (b0, b1) in zip(*aln.aligned):
                    if a0 <= ppos < a1:
                        cand = b0 + (ppos - a0)
                        if 0 <= cand < len(seq_pdb) and seq_pdb[cand] == wt:
                            pos_idx = int(cand)
                        break

        if pos_idx is None and pd.notna(r.get("position")):
            for cand_str in [str(int(r["position"])), str(int(r.get("pdb_position", -99)) + 1)]:
                if cand_str in res_ids:
                    c_i = res_ids.index(cand_str)
                    if seq_pdb[c_i] == wt:
                        pos_idx = int(c_i)
                        break
        if pos_idx is None:
            continue

        in_cat = bool(r.get("is_in_catalytic_pocket", False) is True or str(r.get("is_in_catalytic_pocket", "")).lower() == "true")
        in_tun = bool(r.get("is_in_tunnel_bottleneck", False) is True or str(r.get("is_in_tunnel_bottleneck", "")).lower() == "true")
        dl = float(info["d_lig"][pos_idx])
        dp = float(info["d_ppi"][pos_idx])
        rsa = float(pg["geom_16"][pos_idx, 0])
        is_func = in_cat or in_tun or (dl < 5.0)
        if is_func:
            site_class = "Functional_Catalytic_Ligand_Site"
        elif rsa <= 0.35:
            site_class = "Buried_Structural_Core"
        else:
            site_class = "Solvent_Exposed_Surface"

        records.append({
            "dataset": "FireProt_HF",
            "pdb_id": info["pdb_id"],
            "chain": ch,
            "prot_id": f"{info['pdb_id']}_{ch}",
            "protein_name": info["protein_name"],
            "uniprot_id": info["uniprot_id"],
            "pdb_path": pdb_path,
            "pos_idx": pos_idx,
            "res_id_pdb": res_ids[pos_idx],
            "wt_aa": wt,
            "mt_aa": mt,
            "ddG": float(r["ddG"]),
            "is_in_catalytic_pocket": in_cat,
            "is_in_tunnel_bottleneck": in_tun,
            "dist_to_bio_ligand": round(dl, 3),
            "dist_to_ppi": round(dp, 3),
            "rsa_proxy": round(rsa, 4),
            "is_functional_site": is_func,
            "site_class": site_class,
            "max_seq_id_to_trainval": round(info["max_seq_id_to_trainval"], 4),
            "seq": seq_pdb,
        })

    df_raw = pd.DataFrame(records)
    grp_cols = ["dataset", "pdb_id", "chain", "prot_id", "protein_name", "uniprot_id", "pdb_path", "pos_idx", "res_id_pdb", "wt_aa", "mt_aa", "seq"]
    df_dedup = (
        df_raw.groupby(grp_cols, as_index=False)
        .agg({
            "ddG": "mean",
            "is_in_catalytic_pocket": "max",
            "is_in_tunnel_bottleneck": "max",
            "dist_to_bio_ligand": "min",
            "dist_to_ppi": "min",
            "rsa_proxy": "first",
            "is_functional_site": "max",
            "site_class": "first",
            "max_seq_id_to_trainval": "first",
        })
        .reset_index(drop=True)
    )
    out_pq = proc_dir / "fireprot_hf.parquet"
    df_dedup.to_parquet(out_pq, index=False)
    print(f"Saved FireProt-HF ({len(df_dedup)} variants across {df_dedup['prot_id'].nunique()} proteins) -> {out_pq}")
    return df_dedup


def write_clean_single_chain_pdb(pdb_path: str, chain_id: str, out_pdb: Path) -> str:
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("wt", pdb_path)
    model = next(struct.get_models())
    target_chain = model[chain_id] if chain_id in model else list(model.get_chains())[0]

    lines, seq_chars = [], []
    atom_serial, res_num = 1, 0
    for res in target_chain:
        hetflag, rname = res.id[0], res.resname.strip()
        if (hetflag != " " and rname != "MSE") or "CA" not in res:
            continue
        aa = "M" if rname == "MSE" else seq1(rname, custom_map={"MSE": "M"})
        if aa not in AA_TO_IDX:
            continue
        res_num += 1
        seq_chars.append(aa)
        out_rname = "MET" if rname == "MSE" else rname
        seen_anames = set()
        for atom in res:
            if atom.is_disordered():
                atom = atom.disordered_get()
            aname = atom.get_name().strip()
            elem = (atom.element or aname[0]).strip().upper()
            if elem in ("H", "D"):
                continue
            if rname == "MSE" and aname == "SE":
                aname, elem = "SD", "S"
            if aname in seen_anames:
                continue
            seen_anames.add(aname)
            x, y, z = atom.coord
            bfac = float(atom.get_bfactor()) if atom.get_bfactor() is not None else 20.0
            occ = float(atom.get_occupancy()) if atom.get_occupancy() is not None else 1.0
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:4s}"
            lines.append(
                f"ATOM  {atom_serial:5d} {aname_fmt} {out_rname:>3s} A{res_num:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}          {elem:>2s}\n"
            )
            atom_serial += 1
    lines.append("TER\nEND\n")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("".join(lines))
    return "".join(seq_chars)


def build_s669_dual3d_structures(foldx_bin: str, gpu_id: int = 0, workers: int = 16) -> pd.DataFrame:
    """Build FoldX 5.1 mutant models and relax locally in OpenMM 8.2 (Amber14/GBn2)."""
    try:
        import openmm
        import openmm.app as app
        import openmm.unit as unit
        import pdbfixer
    except ImportError as exc:
        raise ImportError(
            "Building S669 Dual-3D relaxed mutant structures requires `openmm` and `pdbfixer` "
            "(optional dependencies in requirements.txt). Install via conda/pip (`conda install -c conda-forge openmm pdbfixer`) "
            "or re-run with `--skip_s669_openmm` to curate FireProt-HF only."
        ) from exc
    from Bio.Data.IUPACData import protein_letters_1to3

    proc_dir = BASE_DIR / "data" / "processed"
    df_s669 = pd.read_parquet(proc_dir / "s669.parquet")
    s669_dir = BASE_DIR / "pdb" / "s669_dual3d"
    clean_wt_dir = s669_dir / "clean_wt"
    foldx_dir = s669_dir / "foldx_raw"
    relaxed_dir = s669_dir / "openmm_relaxed"
    for d in (clean_wt_dir, foldx_dir, relaxed_dir):
        d.mkdir(parents=True, exist_ok=True)

    for pid, grp in df_s669.groupby("prot_id"):
        r0 = grp.iloc[0]
        wt_out = clean_wt_dir / f"{pid}.pdb"
        if not wt_out.exists():
            write_clean_single_chain_pdb(r0["pdb_path"], r0["chain"], wt_out)

    def _run_foldx(row_i: int) -> None:
        r = df_s669.iloc[row_i]
        out_p = foldx_dir / f"row_{row_i:03d}.pdb"
        if out_p.exists() and out_p.stat().st_size > 1000:
            return
        clean_wt_pdb = str(clean_wt_dir / f"{r['prot_id']}.pdb")
        pos_1 = int(r["pos_idx"]) + 1
        with tempfile.TemporaryDirectory(prefix=f"fx_{row_i}_") as tmpd:
            tmp_p = Path(tmpd)
            shutil.copy(clean_wt_pdb, tmp_p / "wt.pdb")
            (tmp_p / "individual_list.txt").write_text(f"{r['wt_aa']}A{pos_1}{r['mt_aa']};\n")
            subprocess.run(
                [foldx_bin, "--command=BuildModel", "--pdb=wt.pdb", "--mutant-file=individual_list.txt", "--numberOfRuns=1", "--out-pdb=true"],
                cwd=str(tmp_p),
                capture_output=True,
                text=True,
                timeout=120,
            )
            cand = tmp_p / "wt_1.pdb"
            if cand.exists():
                shutil.copy(cand, out_p)
                return
        fixer = pdbfixer.PDBFixer(filename=clean_wt_pdb)
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        t_wt = protein_letters_1to3[r["wt_aa"]].upper()
        t_mt = protein_letters_1to3[r["mt_aa"]].upper()
        fixer.applyMutations([f"{t_wt}-{pos_1}-{t_mt}"], "A")
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        with open(out_p, "w") as fh:
            app.PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_run_foldx, range(len(df_s669))))

    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    try:
        platform = openmm.Platform.getPlatformByName("CUDA")
        prop = {"DeviceIndex": str(gpu_id), "Precision": "mixed"}
    except Exception:
        platform = openmm.Platform.getPlatformByName("CPU")
        prop = {}

    wt_bb_cache = {
        pid: parse_protein_geometry(str(clean_wt_dir / f"{pid}.pdb"), "A")["backbone_coords"]
        for pid in df_s669["prot_id"].unique()
    }

    inv_rows = []
    for i, r in df_s669.iterrows():
        fx_p = foldx_dir / f"row_{i:03d}.pdb"
        out_p = relaxed_dir / f"row_{i:03d}.pdb"
        pos_idx = int(r["pos_idx"])
        wt_bb = wt_bb_cache[r["prot_id"]]
        in_10a = np.linalg.norm(wt_bb[:, 1, :] - wt_bb[pos_idx, 1][None, :], axis=-1) <= 10.0

        if not (out_p.exists() and out_p.stat().st_size > 1000):
            fixer = pdbfixer.PDBFixer(filename=str(fx_p))
            fixer.missingResidues = {}
            fixer.findNonstandardResidues()
            fixer.replaceNonstandardResidues()
            fixer.findMissingAtoms()
            fixer.addMissingAtoms()
            fixer.addMissingHydrogens(7.0)

            system = ff.createSystem(
                fixer.topology,
                nonbondedMethod=app.CutoffNonPeriodic,
                nonbondedCutoff=1.0 * unit.nanometer,
                constraints=app.HBonds,
            )
            restraint = openmm.CustomExternalForce("0.5 * k * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)")
            for pname in ("k", "x0", "y0", "z0"):
                restraint.addPerParticleParameter(pname)
            pos_nm = fixer.positions.value_in_unit(unit.nanometer)
            for res_i, res in enumerate(fixer.topology.residues()):
                k_val = 50.0 if (res_i < len(in_10a) and in_10a[res_i]) else 2500.0  # kJ/(mol*nm^2) = 0.5 vs 25 kJ/(mol*A^2)
                for atom in res.atoms():
                    if atom.name == "CA":
                        p_xyz = pos_nm[atom.index]
                        restraint.addParticle(atom.index, [k_val, p_xyz[0], p_xyz[1], p_xyz[2]])
            system.addForce(restraint)
            integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
            ctx = openmm.Context(system, integrator, platform, prop)
            ctx.setPositions(fixer.positions)
            openmm.LocalEnergyMinimizer.minimize(ctx, tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=150)
            min_pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            del ctx, integrator, system

            lines = []
            serial = 1
            for res_i, res in enumerate(fixer.topology.residues(), start=1):
                for atom in res.atoms():
                    elem = atom.element.symbol.upper() if atom.element is not None else atom.name[0].upper()
                    if elem in ("H", "D"):
                        continue
                    aname = atom.name.strip()
                    aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:4s}"
                    x, y, z = min_pos[atom.index]
                    lines.append(
                        f"ATOM  {serial:5d} {aname_fmt} {res.name:>3s} A{res_i:4d}    "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}\n"
                    )
                    serial += 1
            lines.append("TER\nEND\n")
            out_p.write_text("".join(lines))

        pg_mut = parse_protein_geometry(str(out_p), "A")
        rec = dict(r)
        rec["dataset"] = "S669_Dual3D_Inv"
        rec["pdb_path"] = str(out_p)
        rec["chain"] = "A"
        rec["seq"] = pg_mut["seq"]
        inv_rows.append(rec)

    df_inv = pd.DataFrame(inv_rows)
    out_pq = proc_dir / "s669_inv.parquet"
    df_inv.to_parquet(out_pq, index=False)
    print(f"Saved S669 Dual-3D relaxed mutant table ({len(df_inv)} structures) -> {out_pq}")
    return df_inv


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FireProt-HF and S669 Dual-3D benchmarks.")
    parser.add_argument("--skip_s669_openmm", action="store_true", help="Only curate FireProt-HF.")
    parser.add_argument("--foldx_bin", type=str, default=os.environ.get("FOLDX_BIN", shutil.which("foldx") or "foldx"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    curate_fireprot_hf()
    if not args.skip_s669_openmm:
        build_s669_dual3d_structures(foldx_bin=args.foldx_bin, gpu_id=args.gpu)


if __name__ == "__main__":
    main()
