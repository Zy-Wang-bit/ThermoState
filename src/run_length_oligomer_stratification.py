"""
Empirical Stratification of ThermoState, SPURS, and ThermoMPNN by Protein Chain Length
(<150 aa, 150-300 aa, >300 aa) and Authoritative Biological Oligomeric State / Inter-Subunit
Interface Proximity (<5.0 A and <8.0 A sensitivity) across Blind S669 (N = 669, 94 proteins)
and Held-Out FireProt-HF (N = 1,696, 70 proteins).

Reproducible evaluation script for Supplementary Note S4 and Table S5:
  1. Parses full RCSB PDB files (ATOM/HETATM coordinates, MODRES modified polypeptide residues,
     highest-occupancy alternate conformations excluding H/D, and REMARK 350 BIOMOLECULE / BIOMT
     4x4 symmetry operators) and cross-verifies against the authoritative RCSB PDB GraphQL Data
     API using instance-level `polymer_entity_instances` (`auth_asym_id <-> asym_id` bijection),
     SEQRES construct length, UniProt sequence mappings, and `pdbx_struct_assembly` metadata.
  2. Includes covalently incorporated modified amino-acid residues (e.g., PTR phosphotyrosines
     1158/1162/1163 in 1IR3_A: 300 -> 303 aa; TRO 21 in 1G3P_A: 191 -> 192 aa; SNN 332 in
     3K82_A: 97 -> 98 aa; PCA 1 in 4HE7_A: 53 -> 54 aa and 1ONC_A: 103 -> 104 aa) in resolved
     polypeptide chain length `L_resolved` and 3D heavy-atom distance KD-trees while preserving
     the exact `pos_idx -> model_to_resolved_idx` mapping from the canonical (20-AA + MSE)
     model-input sequence (`L_model_canonical`).
  3. Matches REMARK 350 BIOMOLECULE simultaneously by selected RCSB assembly ID and resolved
     target author chain, verifying unique target copy and subunit count parity, and preserving
     raw assembly copy counts alongside monomer overrides (e.g., 4WAA_A: 2 copies in assembly 1,
     explicit author & software MONOMERIC designation, min mutated inter-chain distance 14.687 A).
  4. Evaluates ThermoState (5-Fold), SPURS, and ThermoMPNN across every chain-length and
     oligomeric/interface stratum on Dual-3D S669 (and Single-Backbone S669 control) and
     FireProt-HF, reporting point metrics alongside primary 2,000-replicate wild-type
     protein-cluster bootstrap 95% confidence intervals (seed = 2027), secondary mutation-level
     bootstrap 95% CIs, and descriptive per-mutation paired Wilcoxon signed-rank tests (collapsing
     bidirectional S669 errors to per-mutation mean absolute error `0.5*(|err_dir|+|err_inv|)`
     over N mutations to eliminate 2N directional pseudoreplication).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import ssl
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from Bio.Data.PDBData import protein_letters_3to1, protein_letters_3to1_extended
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
RES_DIR = BASE_DIR / "results"
PDB_RCSB_DIR = BASE_DIR / "pdb" / "rcsb"

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
STD_AA3_TO_1 = {k.strip().upper(): v.strip().upper() for k, v in protein_letters_3to1.items()}
STD_AA3_TO_1["MSE"] = "M"
EXT_AA3_TO_1 = {
    k.strip().upper(): v.strip().upper()
    for k, v in protein_letters_3to1_extended.items()
    if v.strip().upper() in AA20
}
NA_RESNAMES = {"DA", "DT", "DG", "DC", "A", "T", "G", "C", "U", "DU", "DI"}

RCSB_GRAPHQL_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    struct { title }
    exptl { method }
    polymer_entities {
      rcsb_id
      rcsb_polymer_entity { pdbx_description }
      entity_poly {
        type
        rcsb_sample_sequence_length
      }
      rcsb_polymer_entity_container_identifiers {
        entity_id
        asym_ids
        auth_asym_ids
        uniprot_ids
      }
      polymer_entity_instances {
        rcsb_polymer_entity_instance_container_identifiers {
          entity_id
          asym_id
          auth_asym_id
        }
      }
      uniprots {
        rcsb_id
        rcsb_uniprot_protein {
          sequence
        }
      }
    }
    assemblies {
      rcsb_id
      pdbx_struct_assembly {
        id
        details
        method_details
        oligomeric_details
        oligomeric_count
      }
      pdbx_struct_assembly_gen {
        asym_id_list
        oper_expression
      }
      rcsb_assembly_info {
        assembly_id
        polymer_composition
        polymer_entity_instance_count
        polymer_entity_instance_count_protein
        polymer_entity_instance_count_nucleic_acid
      }
    }
  }
}
"""


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    for ca_candidate in ("/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/certs/ca-certificates.crt"):
        if Path(ca_candidate).exists():
            return ssl.create_default_context(cafile=ca_candidate)
    return ssl.create_default_context()


def _load_cached_rcsb_entries_from_r2_json(cache_json: Path, pdb_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Reconstruct minimal RCSB entry metadata dicts from cached `r2_length_oligomer_stratification.json` for offline fallback."""
    if not cache_json.exists():
        return {}
    raw = json.loads(cache_json.read_text())
    manifest = raw.get("per_protein_manifest") or {}
    by_pdb: Dict[str, List[Dict[str, Any]]] = {}
    for cohort_recs in manifest.values():
        if not isinstance(cohort_recs, list):
            continue
        for rec in cohort_recs:
            pid = str(rec.get("pdb_id") or "").upper()[:4]
            if pid:
                by_pdb.setdefault(pid, []).append(rec)

    entries_map: Dict[str, Dict[str, Any]] = {}
    for pid in sorted({p.strip().upper()[:4] for p in pdb_ids}):
        recs = by_pdb.get(pid)
        if not recs:
            continue
        r0 = recs[0]
        polymer_entities = []
        assemblies = []
        seen_asm: set = set()
        for idx_r, rec in enumerate(recs):
            auth_ch = str(rec.get("chain_resolved") or rec.get("chain_requested") or "A")
            asym_id = str(rec.get("asym_id") or auth_ch)
            ups = [
                {
                    "rcsb_id": str(u.get("uniprot_id") or ""),
                    "rcsb_uniprot_protein": {"sequence": "A" * int(u.get("sequence_length") or 0)},
                }
                for u in (rec.get("all_uniprot_entries") or [])
            ]
            polymer_entities.append(
                {
                    "rcsb_polymer_entity_container_identifiers": {
                        "auth_asym_ids": [auth_ch],
                        "asym_ids": [asym_id],
                        "uniprot_ids": list(rec.get("uniprot_ids") or []),
                    },
                    "entity_poly": {
                        "rcsb_sample_sequence_length": rec.get("L_seqres"),
                        "pdbx_strand_id": auth_ch,
                    },
                    "rcsb_polymer_entity": {"pdbx_description": str(rec.get("entity_description") or "")},
                    "uniprots": ups,
                    "polymer_entity_instances": [
                        {
                            "rcsb_polymer_entity_instance_container_identifiers": {
                                "auth_asym_id": auth_ch,
                                "asym_id": asym_id,
                            }
                        }
                    ],
                }
            )
            asm_id = rec.get("rcsb_assembly_id")
            if asm_id is not None and str(asm_id) not in seen_asm:
                seen_asm.add(str(asm_id))
                n_prot = int(rec.get("n_bioassembly_polypeptide_subunits") or 1)
                n_na = int(rec.get("n_bioassembly_na_subunits") or 0)
                assemblies.append(
                    {
                        "rcsb_id": f"{pid}-{asm_id}",
                        "rcsb_assembly_info": {
                            "polymer_entity_instance_count_protein": n_prot,
                            "polymer_entity_instance_count_nucleic_acid": n_na,
                            "polymer_entity_instance_count": n_prot + n_na,
                            "polymer_composition": rec.get("rcsb_polymer_composition"),
                        },
                        "pdbx_struct_assembly": {
                            "id": str(asm_id),
                            "oligomeric_details": str(rec.get("rcsb_oligomeric_details") or ""),
                            "details": str(rec.get("rcsb_assembly_details") or ""),
                            "method_details": str(rec.get("rcsb_assembly_method_details") or ""),
                        },
                        "pdbx_struct_assembly_gen": [{"asym_id_list": [asym_id]}],
                    }
                )
            if rec.get("has_secondary_software_oligomer"):
                sec_methods = rec.get("secondary_software_oligomer_methods") or ["software"]
                for m_i, m_str in enumerate(sec_methods):
                    sec_id = str(90 + m_i)
                    if sec_id not in seen_asm:
                        seen_asm.add(sec_id)
                        assemblies.append(
                            {
                                "rcsb_id": f"{pid}-{sec_id}",
                                "rcsb_assembly_info": {
                                    "polymer_entity_instance_count_protein": 2,
                                    "polymer_entity_instance_count_nucleic_acid": 0,
                                    "polymer_entity_instance_count": 2,
                                    "polymer_composition": "homomeric protein",
                                },
                                "pdbx_struct_assembly": {
                                    "id": sec_id,
                                    "oligomeric_details": "dimeric",
                                    "details": "software_defined_assembly",
                                    "method_details": str(m_str),
                                },
                                "pdbx_struct_assembly_gen": [{"asym_id_list": [asym_id]}],
                            }
                        )
        entries_map[pid] = {
            "rcsb_id": pid,
            "struct": {"title": str(r0.get("pdb_title") or "")},
            "exptl": [{"method": str(r0.get("experimental_method") or "")}],
            "polymer_entities": polymer_entities,
            "assemblies": assemblies,
        }
    return entries_map


def fetch_rcsb_graphql_metadata(
    pdb_ids: List[str],
    batch_size: int = 50,
    cache_json: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Fetch authoritative polymer entity, instance mapping, UniProt, and assembly metadata from RCSB GraphQL (with local cache fallback)."""
    entries_map: Dict[str, Dict[str, Any]] = {}
    uniq_ids = sorted({p.strip().upper()[:4] for p in pdb_ids})
    try:
        ssl_ctx = _build_ssl_context()
        for i in range(0, len(uniq_ids), batch_size):
            batch = uniq_ids[i : i + batch_size]
            payload = json.dumps({"query": RCSB_GRAPHQL_QUERY, "variables": {"ids": batch}}).encode("utf-8")
            req = urllib.request.Request(
                "https://data.rcsb.org/graphql",
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "ThermoState-Stratification-Audit/1.1"},
            )
            with urllib.request.urlopen(req, timeout=30, context=ssl_ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("errors"):
                raise RuntimeError(f"RCSB GraphQL returned errors: {data['errors']}")
            for ent in data.get("data", {}).get("entries", []) or []:
                if ent and ent.get("rcsb_id"):
                    entries_map[ent["rcsb_id"].upper()] = ent
    except Exception as exc:
        fallback_p = cache_json if cache_json is not None else (RES_DIR / "r2_length_oligomer_stratification.json")
        cached = _load_cached_rcsb_entries_from_r2_json(fallback_p, uniq_ids)
        if cached:
            print(
                f"[WARN] Live RCSB GraphQL query unavailable ({exc}); "
                f"falling back to cached assembly metadata ({len(cached)}/{len(uniq_ids)} PDBs) from {fallback_p}."
            )
            for pid, ent in cached.items():
                entries_map.setdefault(pid, ent)
        else:
            raise RuntimeError(
                f"RCSB GraphQL query failed ({exc}) and no cached metadata found at {fallback_p}."
            ) from exc
    return entries_map


def parse_modres_and_ter(
    pdb_path: Path,
) -> Tuple[Dict[Tuple[str, str, int, str], str], Dict[Tuple[str, str, int, str], str], Dict[str, int]]:
    """
    Parse PDB MODRES header records and polymer TER serial cutoffs:
      - modres_aa: (chain_id, resname, seqnum, icode) -> parent 1-letter canonical AA
      - modres_na: (chain_id, resname, seqnum, icode) -> parent standard nucleotide code
      - ter_max_line_by_chain: chain_id -> last line index of TER record for that chain
    """
    modres_aa: Dict[Tuple[str, str, int, str], str] = {}
    modres_na: Dict[Tuple[str, str, int, str], str] = {}
    ter_max_seq_by_chain: Dict[str, int] = {}

    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line_idx, line in enumerate(fh):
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
                icode = line[22] if len(line) > 22 else " "
                std_name = line[24:27].strip().upper()
                if std_name in STD_AA3_TO_1:
                    modres_aa[(ch_m, rname, seqnum, icode)] = STD_AA3_TO_1[std_name]
                elif std_name in NA_RESNAMES:
                    modres_na[(ch_m, rname, seqnum, icode)] = std_name
            elif line.startswith("TER"):
                if len(line) >= 22:
                    ch_t = line[21].strip()
                    if ch_t:
                        ter_max_seq_by_chain[ch_t] = line_idx
    return modres_aa, modres_na, ter_max_seq_by_chain


def extract_heavy_atoms_highest_occ(res: Any) -> Optional[np.ndarray]:
    """
    Extract heavy-atom coordinates (excluding H and D) for a Bio.PDB Residue, explicitly
    selecting the highest-occupancy conformer (breaking ties by first/lowest altloc ID)
    on disordered atoms.
    """
    coords: List[np.ndarray] = []
    for atom in res.get_list():
        if atom.is_disordered():
            candidates = list(atom.child_dict.values())
            candidates.sort(
                key=lambda a: (
                    -(float(a.get_occupancy()) if a.get_occupancy() is not None else 0.0),
                    (a.get_altloc() or " "),
                )
            )
            chosen = candidates[0]
        else:
            chosen = atom
        el = (chosen.element or chosen.get_name().strip()[:1]).strip().upper()
        if el in ("H", "D"):
            continue
        coords.append(np.asarray(chosen.coord, dtype=np.float64))
    if not coords:
        return None
    return np.stack(coords, axis=0)


def parse_remark350(pdb_path: Path) -> List[Dict[str, Any]]:
    """Parse all BIOMOLECULE blocks and 4x4 BIOMT symmetry operators from REMARK 350 headers."""
    biomols: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    cur_chains: Optional[List[str]] = None
    cur_ops: Dict[int, np.ndarray] = {}

    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("REMARK 350"):
                continue
            txt = line[10:].strip()
            m_bm = re.match(r"BIOMOLECULE:\s*(\d+)", txt)
            if m_bm:
                if cur is not None:
                    if cur_chains is not None and cur_ops:
                        cur["transforms"].append((cur_chains, [(k, cur_ops[k]) for k in sorted(cur_ops)]))
                    biomols.append(cur)
                cur = {
                    "id": int(m_bm.group(1)),
                    "author_unit": None,
                    "software_unit": None,
                    "transforms": [],
                }
                cur_chains = None
                cur_ops = {}
                continue
            if cur is None:
                continue
            if txt.startswith("AUTHOR DETERMINED BIOLOGICAL UNIT:"):
                cur["author_unit"] = txt.split(":", 1)[1].strip()
            elif txt.startswith("SOFTWARE DETERMINED QUATERNARY STRUCTURE:"):
                cur["software_unit"] = txt.split(":", 1)[1].strip()
            elif txt.startswith("APPLY THE FOLLOWING TO CHAINS:"):
                if cur_chains is not None and cur_ops:
                    cur["transforms"].append((cur_chains, [(k, cur_ops[k]) for k in sorted(cur_ops)]))
                    cur_ops = {}
                ch_str = txt.split(":", 1)[1].strip()
                cur_chains = [c.strip() for c in ch_str.split(",") if c.strip()]
            elif txt.startswith("AND CHAINS:"):
                ch_str = txt.split(":", 1)[1].strip()
                if cur_chains is None:
                    cur_chains = []
                cur_chains.extend([c.strip() for c in ch_str.split(",") if c.strip()])
            elif txt.startswith("BIOMT"):
                parts = line[10:].split()
                row_i = int(parts[0][-1]) - 1
                op_id = int(parts[1])
                vals = [float(x) for x in parts[2:6]]
                if op_id not in cur_ops:
                    cur_ops[op_id] = np.eye(4, dtype=np.float64)
                cur_ops[op_id][row_i, :3] = vals[:3]
                cur_ops[op_id][row_i, 3] = vals[3]

    if cur is not None:
        if cur_chains is not None and cur_ops:
            cur["transforms"].append((cur_chains, [(k, cur_ops[k]) for k in sorted(cur_ops)]))
        biomols.append(cur)
    return biomols


def length_stratum_label(length_val: Optional[int]) -> str:
    if length_val is None or (isinstance(length_val, float) and math.isnan(length_val)):
        return "Unmapped"
    lv = int(length_val)
    if lv < 150:
        return "<150 aa"
    if lv <= 300:
        return "150-300 aa"
    return ">300 aa"


def analyze_protein_structure_and_assembly(
    prot_id: str,
    pdb_id: str,
    chain_req: str,
    pdb_path: Path,
    rcsb_entry: Dict[str, Any],
    parser: PDBParser,
    folded_min_len: int = 25,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Parse PDB coordinates (including modified polypeptide amino acids), match RCSB polymer
    entity & biological assembly via authoritative instance-level `auth_asym_id <-> asym_id`
    identifiers, and compute per-residue inter-subunit heavy-atom distances:
      - d_inter_bio: minimum heavy-atom distance [A] to any partner polypeptide chain in the
        authoritative biological assembly (99.0 for biological monomers).
      - d_inter_folded_bio: minimum heavy-atom distance [A] to any folded partner protein
        subunit (>= folded_min_len resolved residues) in the biological assembly.
      - d_inter_asu: minimum heavy-atom distance [A] to any other polypeptide chain in the
        crystallographic asymmetric unit.
      - d_inter_raw_assembly: unoverridden inter-subunit distance in the selected assembly
        record even when explicit monomer designation applies (e.g., 4WAA_A).
    """
    # Build authoritative instance-level mappings from RCSB `polymer_entity_instances`
    auth_to_asym: Dict[str, str] = {}
    asym_to_auth: Dict[str, str] = {}
    auth_to_entity: Dict[str, str] = {}
    auth_to_pe: Dict[str, Dict[str, Any]] = {}

    for pe in rcsb_entry.get("polymer_entities") or []:
        cids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        eid_fallback = str(cids.get("entity_id") or pe.get("rcsb_id") or "")
        inst_list = pe.get("polymer_entity_instances") or []
        if inst_list:
            for pi in inst_list:
                ic = pi.get("rcsb_polymer_entity_instance_container_identifiers") or {}
                a_ch = str(ic.get("auth_asym_id") or "").strip()
                l_ch = str(ic.get("asym_id") or "").strip()
                eid = str(ic.get("entity_id") or eid_fallback)
                if a_ch:
                    auth_to_asym[a_ch] = l_ch
                    auth_to_entity[a_ch] = eid
                    auth_to_pe[a_ch] = pe
                if l_ch:
                    asym_to_auth[l_ch] = a_ch
        else:
            for a_ch in cids.get("auth_asym_ids") or []:
                auth_to_entity[str(a_ch)] = eid_fallback
                auth_to_pe[str(a_ch)] = pe

    struct = parser.get_structure(pdb_id, str(pdb_path))
    model = next(struct.get_models())
    avail_chains = [ch.id for ch in model]

    # Resolve target chain deterministically without blind unconditional fallback to chains[0]
    target_chain = None
    chain_resolution_mode = "exact_auth_asym_id"
    if chain_req in model:
        target_chain = model[chain_req]
    else:
        for ch in model:
            if ch.id.upper() == chain_req.upper():
                target_chain = ch
                chain_resolution_mode = "case_insensitive_auth_asym_id"
                break
        if target_chain is None and chain_req in asym_to_auth and asym_to_auth[chain_req] in model:
            mapped_auth = asym_to_auth[chain_req]
            target_chain = model[mapped_auth]
            chain_resolution_mode = f"mapped_via_rcsb_label_asym_id_{chain_req}_to_auth_{mapped_auth}"
    if target_chain is None:
        raise ValueError(
            f"Cannot resolve requested chain '{chain_req}' for {prot_id} ({pdb_id}); "
            f"available PDB auth chains={avail_chains}, RCSB asym_to_auth={asym_to_auth}"
        )
    actual_ch = target_chain.id

    modres_aa, modres_na, _ = parse_modres_and_ter(pdb_path)

    chain_resolved_seqs: Dict[str, str] = {}
    chain_model_seqs: Dict[str, str] = {}
    chain_model_to_resolved_idx: Dict[str, List[int]] = {}
    chain_model_to_auth_resid: Dict[str, List[str]] = {}
    chain_modified_residues: Dict[str, List[Dict[str, Any]]] = {}
    chain_res_pts: Dict[str, List[np.ndarray]] = {}
    chain_all_pts: Dict[str, np.ndarray] = {}
    na_chain_pts: Dict[str, np.ndarray] = {}

    for ch in model:
        r_pts: List[np.ndarray] = []
        res_seq_chars: List[str] = []
        mod_seq_chars: List[str] = []
        mod_to_res_idx: List[int] = []
        mod_to_auth_id: List[str] = []
        mod_res_records: List[Dict[str, Any]] = []
        na_pts: List[np.ndarray] = []

        for res in ch:
            het, seqnum, icode = res.id
            rname = res.resname.strip().upper()
            mod_key = (ch.id, rname, int(seqnum), icode)

            # Nucleic acid residues (including modified nucleotides from MODRES such as 8OG, 5CM)
            if rname in NA_RESNAMES or mod_key in modres_na:
                pts_na = extract_heavy_atoms_highest_occ(res)
                if pts_na is not None:
                    na_pts.append(pts_na)
                continue

            if "CA" not in res:
                continue

            is_canonical_or_mse = False
            is_modified_polypeptide_aa = False
            aa_one = ""

            if het == " " or rname == "MSE":
                aa_cand = "M" if rname == "MSE" else seq1(rname, custom_map={"MSE": "M"})
                if aa_cand in AA20:
                    is_canonical_or_mse = True
                    aa_one = aa_cand
            elif mod_key in modres_aa:
                is_modified_polypeptide_aa = True
                aa_one = modres_aa[mod_key]
            elif rname in EXT_AA3_TO_1 and "N" in res and "C" in res:
                is_modified_polypeptide_aa = True
                aa_one = EXT_AA3_TO_1[rname]

            if not (is_canonical_or_mse or is_modified_polypeptide_aa):
                continue

            pts = extract_heavy_atoms_highest_occ(res)
            if pts is None:
                continue

            resolved_idx = len(r_pts)
            r_pts.append(pts)
            res_seq_chars.append(aa_one)
            auth_label = f"{int(seqnum)}{icode.strip()}"

            if is_canonical_or_mse:
                mod_seq_chars.append(aa_one)
                mod_to_res_idx.append(resolved_idx)
                mod_to_auth_id.append(auth_label)
            else:
                mod_res_records.append(
                    {
                        "resname": rname,
                        "auth_seq_id": int(seqnum),
                        "icode": icode.strip(),
                        "parent_aa": aa_one,
                        "resolved_idx": int(resolved_idx),
                    }
                )

        if r_pts:
            chain_resolved_seqs[ch.id] = "".join(res_seq_chars)
            chain_model_seqs[ch.id] = "".join(mod_seq_chars)
            chain_model_to_resolved_idx[ch.id] = mod_to_res_idx
            chain_model_to_auth_resid[ch.id] = mod_to_auth_id
            chain_modified_residues[ch.id] = mod_res_records
            chain_res_pts[ch.id] = r_pts
            chain_all_pts[ch.id] = np.concatenate(r_pts, axis=0)
        if na_pts:
            na_chain_pts[ch.id] = np.concatenate(na_pts, axis=0)

    target_resolved_seq = chain_resolved_seqs[actual_ch]
    target_model_seq = chain_model_seqs[actual_ch]
    target_model_to_res_idx = chain_model_to_resolved_idx[actual_ch]
    target_model_to_auth = chain_model_to_auth_resid[actual_ch]
    target_mod_records = chain_modified_residues[actual_ch]
    target_res_list = chain_res_pts[actual_ch]

    L_resolved = len(target_resolved_seq)
    L_model_canonical = len(target_model_seq)

    # Instance-level lookup for polymer entity and label asym_id (fixes 4N6V_0: auth '0' -> asym 'I')
    matched_pe = auth_to_pe.get(actual_ch)
    matched_asym = auth_to_asym.get(actual_ch)
    if matched_pe is None:
        for a_k, pe_v in auth_to_pe.items():
            if a_k.upper() == actual_ch.upper():
                matched_pe = pe_v
                matched_asym = auth_to_asym.get(a_k)
                break

    L_seqres: Optional[int] = None
    L_uniprot: Optional[int] = None
    uniprot_ids: List[str] = []
    all_uniprot_entries: List[Dict[str, Any]] = []
    entity_desc = ""
    if matched_pe is not None:
        ep = matched_pe.get("entity_poly") or {}
        if ep.get("rcsb_sample_sequence_length") is not None:
            L_seqres = int(ep["rcsb_sample_sequence_length"])
        cids = matched_pe.get("rcsb_polymer_entity_container_identifiers") or {}
        uniprot_ids = list(cids.get("uniprot_ids") or [])
        entity_desc = str((matched_pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "")
        ups = matched_pe.get("uniprots") or []
        for u_obj in ups:
            u_id = str(u_obj.get("rcsb_id") or "")
            u_seq = ((u_obj.get("rcsb_uniprot_protein") or {}).get("sequence")) or ""
            if u_id or len(u_seq) > 0:
                all_uniprot_entries.append({"uniprot_id": u_id, "sequence_length": int(len(u_seq))})
        if all_uniprot_entries and all_uniprot_entries[0]["sequence_length"] > 0:
            L_uniprot = int(all_uniprot_entries[0]["sequence_length"])

    # Match RCSB assembly containing instance-level matched_asym
    asms = rcsb_entry.get("assemblies") or []
    cand_asms = []
    for a in asms:
        gens = a.get("pdbx_struct_assembly_gen") or []
        if matched_asym and any(matched_asym in (g.get("asym_id_list") or []) for g in gens):
            cand_asms.append(a)
    if not cand_asms and asms:
        cand_asms = list(asms)

    def _asm_rank(a: Dict[str, Any]) -> Tuple[int, int]:
        det = str((a.get("pdbx_struct_assembly") or {}).get("details") or "").lower()
        aid = int((a.get("pdbx_struct_assembly") or {}).get("id") or 99)
        if "author_and_software" in det:
            return (0, aid)
        if "author_defined" in det:
            return (1, aid)
        if "software_defined" in det:
            return (2, aid)
        return (3, aid)

    cand_asms.sort(key=_asm_rank)
    best_asm = cand_asms[0] if cand_asms else None
    psa = (best_asm.get("pdbx_struct_assembly") or {}) if best_asm else {}
    rai = (best_asm.get("rcsb_assembly_info") or {}) if best_asm else {}
    selected_asm_id_int = int(psa["id"]) if psa.get("id") is not None else None

    has_secondary_software_oligomer = False
    secondary_software_methods: List[str] = []
    for a in cand_asms[1:]:
        a_psa = a.get("pdbx_struct_assembly") or {}
        a_det = str(a_psa.get("details") or "").lower()
        a_pcount = int((a.get("rcsb_assembly_info") or {}).get("polymer_entity_instance_count_protein") or 1)
        if "software_defined" in a_det and a_pcount >= 2:
            has_secondary_software_oligomer = True
            m_det = str(a_psa.get("method_details") or "software").strip()
            if m_det and m_det not in secondary_software_methods:
                secondary_software_methods.append(m_det)

    # Parse REMARK 350 and match BOTH selected RCSB assembly ID AND target chain actual_ch (fixes S3)
    bms = parse_remark350(pdb_path)
    chosen_bm = None
    bm_match_mode = "no_remark350_identity_singleton"
    if selected_asm_id_int is not None:
        for bm in bms:
            bm_chs = [c for chs, _ in bm["transforms"] for c in chs]
            if bm["id"] == selected_asm_id_int and actual_ch in bm_chs:
                chosen_bm = bm
                bm_match_mode = "matched_rcsb_assembly_id_and_auth_chain"
                break
    if chosen_bm is None:
        for bm in bms:
            bm_chs = [c for chs, _ in bm["transforms"] for c in chs]
            if actual_ch in bm_chs:
                chosen_bm = bm
                bm_match_mode = f"fallback_first_biomolecule_containing_chain_bm{bm['id']}"
                break

    rem_au = chosen_bm["author_unit"] if chosen_bm else None
    rem_su = chosen_bm["software_unit"] if chosen_bm else None
    rcsb_oligo_details = str(psa.get("oligomeric_details") or "").strip()
    rcsb_asm_details = str(psa.get("details") or "").strip()
    rcsb_asm_method = psa.get("method_details")
    rcsb_expected_prot_count = (
        int(rai["polymer_entity_instance_count_protein"])
        if rai.get("polymer_entity_instance_count_protein") is not None
        else None
    )

    # Reconstruct 3D biological assembly polypeptide & nucleic-acid subunits
    polypeptide_subunits: List[Tuple[str, int, bool, int, np.ndarray]] = []
    na_subunits: List[np.ndarray] = []
    if chosen_bm is not None:
        for chs, ops in chosen_bm["transforms"]:
            for c in chs:
                if c in chain_all_pts:
                    raw_xyz = chain_all_pts[c]
                    c_len = len(chain_resolved_seqs[c])
                    for op_id, mat in ops:
                        is_ident = bool(np.allclose(mat, np.eye(4), atol=1e-4))
                        xyz_t = (raw_xyz @ mat[:3, :3].T) + mat[:3, 3][None, :]
                        polypeptide_subunits.append((c, op_id, is_ident, c_len, xyz_t))
                elif c in na_chain_pts:
                    raw_na = na_chain_pts[c]
                    for _, mat in ops:
                        na_subunits.append((raw_na @ mat[:3, :3].T) + mat[:3, 3][None, :])
    else:
        polypeptide_subunits.append((actual_ch, 1, True, L_resolved, chain_all_pts[actual_ch]))

    # Verify target copy uniqueness and subunit count parity against RCSB rcsb_assembly_info (S3)
    n_target_ident_copies = sum(1 for c, _, is_ident, _, _ in polypeptide_subunits if c == actual_ch and is_ident)
    raw_n_bio_poly_subunits = len(polypeptide_subunits)
    raw_n_bio_folded_subunits = sum(1 for _, _, _, clen, _ in polypeptide_subunits if clen >= folded_min_len)
    if n_target_ident_copies != 1:
        raise RuntimeError(
            f"Assembly target copy verification failed for {prot_id} ({pdb_id}, chain={actual_ch}): "
            f"found {n_target_ident_copies} identity copies in BIOMOLECULE {chosen_bm['id'] if chosen_bm else None}"
        )
    if rcsb_expected_prot_count is not None and raw_n_bio_poly_subunits != rcsb_expected_prot_count:
        raise RuntimeError(
            f"Assembly protein subunit count mismatch for {prot_id} ({pdb_id}): "
            f"reconstructed={raw_n_bio_poly_subunits} vs RCSB={rcsb_expected_prot_count}"
        )

    # Compute unoverridden assembly inter-subunit distances first (so 4WAA_A's 2-chain assembly distance is preserved)
    d_inter_raw_assembly = np.full(L_resolved, 99.0, dtype=np.float64)
    raw_partner_all_list: List[np.ndarray] = []
    raw_partner_folded_list: List[np.ndarray] = []
    if raw_n_bio_poly_subunits >= 2:
        target_claimed = False
        for c, _, is_ident, clen, xyz_t in polypeptide_subunits:
            if c == actual_ch and is_ident and not target_claimed:
                target_claimed = True
                continue
            raw_partner_all_list.append(xyz_t)
            if clen >= folded_min_len:
                raw_partner_folded_list.append(xyz_t)
        if raw_partner_all_list:
            raw_partner_xyz = np.concatenate(raw_partner_all_list, axis=0)
            tree_raw = cKDTree(raw_partner_xyz)
            for i, pts in enumerate(target_res_list):
                d_inter_raw_assembly[i] = float(tree_raw.query(pts, k=1)[0].min())

    # Authoritative monomer designation when both author & software explicitly declare MONOMERIC
    # (e.g. PDB 4WAA where 2 chains in ASU are listed in assembly 1 with MONOMERIC designation; S6)
    explicit_monomer = (
        (rem_au is not None and rem_au.upper() == "MONOMERIC" and (rem_su is None or rem_su.upper() == "MONOMERIC"))
        or rcsb_oligo_details.lower() == "monomeric"
    )
    monomer_override_applied = bool(explicit_monomer and raw_n_bio_poly_subunits >= 2)
    monomer_override_reason: Optional[str] = None
    if monomer_override_applied:
        monomer_override_reason = (
            f"Assembly {psa.get('id')} contains {raw_n_bio_poly_subunits} polypeptide copies in coordinate generation, "
            f"but REMARK 350 (AUTHOR={rem_au}, SOFTWARE={rem_su}) and RCSB oligomeric_details "
            f"('{rcsb_oligo_details}') explicitly designate a biological monomer; raw assembly copy count "
            f"({raw_n_bio_poly_subunits}) is preserved alongside the biological monomer classification."
        )

    if explicit_monomer:
        is_oligomer_rcsb = False
        n_effective_bio_subunits = 1
    else:
        is_oligomer_rcsb = raw_n_bio_poly_subunits >= 2
        n_effective_bio_subunits = raw_n_bio_poly_subunits

    is_oligomer_strict_folded = bool(is_oligomer_rcsb and raw_n_bio_folded_subunits >= 2)

    # Determine oligomer subtype (Homomer vs Heteromer) using authoritative RCSB polymer entity IDs
    if not is_oligomer_rcsb:
        if len(na_subunits) > 0 or int(rai.get("polymer_entity_instance_count_nucleic_acid") or 0) > 0:
            oligo_subtype = "Monomer (protein-NA complex)"
            homo_hetero = "Monomer"
        else:
            oligo_subtype = "Monomer"
            homo_hetero = "Monomer"
    else:
        partner_entities = {auth_to_entity.get(c, chain_resolved_seqs[c]) for c, _, _, _, _ in polypeptide_subunits}
        is_homo = len(partner_entities) == 1
        if not is_oligomer_strict_folded:
            oligo_subtype = "Monomer + short peptide (<25 aa)"
            homo_hetero = "Heteromer"
        else:
            homo_hetero = "Homomer" if is_homo else "Heteromer"
            stoich_map = {2: "dimer", 3: "trimer", 4: "tetramer", 5: "pentamer", 6: "hexamer"}
            st_word = stoich_map.get(raw_n_bio_poly_subunits, f"{raw_n_bio_poly_subunits}-mer")
            prefix = "Homo" if is_homo else "Hetero"
            oligo_subtype = f"{prefix}{st_word}"

    # Compute per-residue inter-subunit heavy-atom distances
    d_inter_bio = np.full(L_resolved, 99.0, dtype=np.float64)
    d_inter_folded_bio = np.full(L_resolved, 99.0, dtype=np.float64)
    d_inter_asu = np.full(L_resolved, 99.0, dtype=np.float64)
    min_complex_dist_bio: Optional[float] = None

    if is_oligomer_rcsb and raw_partner_all_list:
        d_inter_bio = d_inter_raw_assembly.copy()
        partner_all_xyz = np.concatenate(raw_partner_all_list, axis=0)
        tree_bio = cKDTree(partner_all_xyz)
        min_complex_dist_bio = float(tree_bio.query(chain_all_pts[actual_ch], k=1)[0].min())

        if is_oligomer_strict_folded and raw_partner_folded_list:
            partner_folded_xyz = np.concatenate(raw_partner_folded_list, axis=0)
            tree_fold = cKDTree(partner_folded_xyz)
            for i, pts in enumerate(target_res_list):
                d_inter_folded_bio[i] = float(tree_fold.query(pts, k=1)[0].min())

    # Crystallographic asymmetric-unit partner chains (regardless of biological assembly)
    asu_partner_list = [xyz for cid, xyz in chain_all_pts.items() if cid != actual_ch]
    if asu_partner_list:
        asu_partner_xyz = np.concatenate(asu_partner_list, axis=0)
        tree_asu = cKDTree(asu_partner_xyz)
        for i, pts in enumerate(target_res_list):
            d_inter_asu[i] = float(tree_asu.query(pts, k=1)[0].min())

    exptl_list = rcsb_entry.get("exptl") or []
    exp_method = str(exptl_list[0].get("method") or "") if exptl_list else ""
    struct_title = str((rcsb_entry.get("struct") or {}).get("title") or "")

    meta = {
        "prot_id": prot_id,
        "pdb_id": pdb_id,
        "chain_requested": chain_req,
        "chain_resolved": actual_ch,
        "chain_resolution_mode": chain_resolution_mode,
        "asym_id": matched_asym,
        "entity_description": entity_desc,
        "pdb_title": struct_title,
        "experimental_method": exp_method,
        "uniprot_ids": uniprot_ids,
        "all_uniprot_entries": all_uniprot_entries,
        "L_resolved": int(L_resolved),
        "L_model_canonical": int(L_model_canonical),
        "n_modified_polypeptide_residues_resolved": int(len(target_mod_records)),
        "modified_polypeptide_residues": target_mod_records,
        "L_seqres": int(L_seqres) if L_seqres is not None else None,
        "L_uniprot": int(L_uniprot) if L_uniprot is not None else None,
        "length_stratum_resolved": length_stratum_label(L_resolved),
        "length_stratum_model_canonical": length_stratum_label(L_model_canonical),
        "length_stratum_seqres": length_stratum_label(L_seqres),
        "length_stratum_uniprot": length_stratum_label(L_uniprot),
        "rcsb_assembly_id": psa.get("id"),
        "rcsb_assembly_details": rcsb_asm_details,
        "rcsb_assembly_method_details": rcsb_asm_method,
        "rcsb_oligomeric_details": rcsb_oligo_details,
        "rcsb_polymer_composition": rai.get("polymer_composition"),
        "remark350_biomolecule_id": int(chosen_bm["id"]) if chosen_bm else None,
        "remark350_match_mode": bm_match_mode,
        "remark350_author_unit": rem_au,
        "remark350_software_unit": rem_su,
        "has_secondary_software_oligomer": bool(has_secondary_software_oligomer),
        "secondary_software_oligomer_methods": secondary_software_methods,
        "n_asu_polypeptide_chains": int(len(chain_all_pts)),
        "n_bioassembly_polypeptide_subunits": int(raw_n_bio_poly_subunits),
        "n_bioassembly_folded_subunits_ge25aa": int(raw_n_bio_folded_subunits),
        "n_bioassembly_effective_biological_subunits": int(n_effective_bio_subunits),
        "n_bioassembly_na_subunits": int(len(na_subunits)),
        "monomer_override_applied": monomer_override_applied,
        "monomer_override_reason": monomer_override_reason,
        "oligomeric_state_rcsb": "Oligomer" if is_oligomer_rcsb else "Monomer",
        "oligomeric_homo_hetero": homo_hetero,
        "oligomeric_subtype": oligo_subtype,
        "oligomeric_state_strict_folded": "Oligomer" if is_oligomer_strict_folded else "Monomer",
        "min_complex_intersubunit_dist_A": round(min_complex_dist_bio, 3) if min_complex_dist_bio is not None else None,
    }
    dists = {
        "resolved_seq": target_resolved_seq,
        "model_seq": target_model_seq,
        "model_to_resolved_idx": target_model_to_res_idx,
        "model_to_auth_resid": target_model_to_auth,
        "d_inter_bio": d_inter_bio,
        "d_inter_folded_bio": d_inter_folded_bio,
        "d_inter_asu": d_inter_asu,
        "d_inter_raw_assembly": d_inter_raw_assembly,
    }
    return meta, dists


def safe_paired_wilcoxon(err_comp: np.ndarray, err_full: np.ndarray) -> Dict[str, Any]:
    """
    Descriptive paired Wilcoxon signed-rank test on per-mutation error reduction
    d = err_comp - err_full over N mutations (eliminating 2N directional pseudoreplication).
    """
    d = np.asarray(err_comp, dtype=np.float64) - np.asarray(err_full, dtype=np.float64)
    n_units = int(len(d))
    d_nz = d[np.abs(d) > 1e-12]
    n_nz = len(d_nz)
    if n_nz < 2:
        return {
            "n_mutations_tested": n_units,
            "n_nonzero": int(n_nz),
            "mean_reduction": round(float(np.mean(d)) if n_units else 0.0, 5),
            "p_one_sided_greater": 1.0,
            "p_two_sided": 1.0,
        }

    res_gt = wilcoxon(d_nz, alternative="greater", method="approx")
    res_2s = wilcoxon(d_nz, alternative="two-sided", method="approx")
    return {
        "n_mutations_tested": n_units,
        "n_nonzero": int(n_nz),
        "mean_reduction": round(float(np.mean(d)), 5),
        "p_one_sided_greater": float(res_gt.pvalue),
        "p_two_sided": float(res_2s.pvalue),
    }


def safe_pcc(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt(np.dot(dx, dx) * np.dot(dy, dy)))
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(dx, dy) / denom)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-10 or np.std(y) < 1e-10:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def evaluate_s669_stratum(
    df_sub: pd.DataFrame,
    models_cols: List[Tuple[str, str, str]],
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Compute exact bidirectional S669 metrics (r_dir, r_inv, r_bar, RMSE_dir, RMSE_inv, RMSE_mean,
    MAE_dir, MAE_inv, MAE_mean, <|delta|>) with primary 2,000-replicate wild-type protein-cluster
    bootstrap 95% CIs (and secondary mutation-level bootstrap CIs) plus paired differences and
    per-mutation (N, not 2N) descriptive Wilcoxon tests.
    """
    n_mut = len(df_sub)
    n_prot = int(df_sub["prot_id"].nunique()) if n_mut > 0 else 0
    if n_mut == 0:
        return {"n_mutations": 0, "n_proteins": 0, "models": {}, "paired_comparisons": {}}

    yd = df_sub["y_dir"].to_numpy(dtype=np.float64)
    yi = df_sub["y_inv"].to_numpy(dtype=np.float64)
    cids = df_sub["prot_id"].to_numpy()
    uniq_c, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq_c)
    c_to_idx = [np.where(inv == ci)[0] for ci in range(n_c)]

    preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for m_name, col_d, col_i in models_cols:
        preds[m_name] = (
            df_sub[col_d].to_numpy(dtype=np.float64),
            df_sub[col_i].to_numpy(dtype=np.float64),
        )

    def _calc_metrics(y_d: np.ndarray, y_i: np.ndarray, p_d: np.ndarray, p_i: np.ndarray) -> Dict[str, float]:
        rd = safe_pcc(y_d, p_d)
        ri = safe_pcc(y_i, p_i)
        rb = 0.5 * (rd + ri) if not (math.isnan(rd) or math.isnan(ri)) else float("nan")
        rmd = float(np.sqrt(np.mean((y_d - p_d) ** 2)))
        rmi = float(np.sqrt(np.mean((y_i - p_i) ** 2)))
        rmm = 0.5 * (rmd + rmi)
        maed = float(np.mean(np.abs(y_d - p_d)))
        maei = float(np.mean(np.abs(y_i - p_i)))
        maem = 0.5 * (maed + maei)
        hyst = float(np.mean(np.abs(p_d + p_i)))
        return {
            "r_dir": rd,
            "r_inv": ri,
            "r_bar": rb,
            "rmse_dir": rmd,
            "rmse_inv": rmi,
            "rmse_mean": rmm,
            "mae_dir": maed,
            "mae_inv": maei,
            "mae_mean": maem,
            "hysteresis_mean_abs_delta": hyst,
        }

    point_metrics = {m: _calc_metrics(yd, yi, pd_v, pi_v) for m, (pd_v, pi_v) in preds.items()}

    rng_cl = np.random.default_rng(seed)
    W_cl: Optional[np.ndarray] = None
    if n_c >= 2:
        W_cl = np.zeros((n_boot, n_c), dtype=np.float64)
        for b in range(n_boot):
            sampled = rng_cl.integers(0, n_c, size=n_c)
            W_cl[b] = np.bincount(sampled, minlength=n_c)

    rng_mut = np.random.default_rng(seed + 10000)
    W_mut: Optional[np.ndarray] = None
    if n_mut >= 3:
        W_mut = np.zeros((n_boot, n_mut), dtype=np.float64)
        for b in range(n_boot):
            sampled_m = rng_mut.integers(0, n_mut, size=n_mut)
            W_mut[b] = np.bincount(sampled_m, minlength=n_mut)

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

    def _weighted_boot_metrics(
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
            sq_d = (yd - pd_v) ** 2
            sq_i = (yi - pi_v) ** 2
            ab_m = 0.5 * (np.abs(yd - pd_v) + np.abs(yi - pi_v))
            hy = np.abs(pd_v + pi_v)
            if group_idx_list is not None:
                u_pd = np.array([pd_v[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_pd2 = np.array([(pd_v[ix] ** 2).sum() for ix in group_idx_list], dtype=np.float64)
                u_ydpd = np.array([(yd[ix] * pd_v[ix]).sum() for ix in group_idx_list], dtype=np.float64)
                u_pi = np.array([pi_v[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_pi2 = np.array([(pi_v[ix] ** 2).sum() for ix in group_idx_list], dtype=np.float64)
                u_yipi = np.array([(yi[ix] * pi_v[ix]).sum() for ix in group_idx_list], dtype=np.float64)
                u_sqd = np.array([sq_d[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_sqi = np.array([sq_i[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_abm = np.array([ab_m[ix].sum() for ix in group_idx_list], dtype=np.float64)
                u_hy = np.array([hy[ix].sum() for ix in group_idx_list], dtype=np.float64)
            else:
                u_pd, u_pd2, u_ydpd = pd_v, pd_v ** 2, yd * pd_v
                u_pi, u_pi2, u_yipi = pi_v, pi_v ** 2, yi * pi_v
                u_sqd, u_sqi, u_abm, u_hy = sq_d, sq_i, ab_m, hy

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

    cl_acc = _weighted_boot_metrics(W_cl, c_to_idx)
    mut_acc = _weighted_boot_metrics(W_mut, None)

    def _ci_arr(arr: np.ndarray) -> List[Optional[float]]:
        v = arr[~np.isnan(arr)]
        if len(v) < 20:
            return [None, None]
        return [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]

    models_out: Dict[str, Any] = {}
    for m in preds:
        pm = {k: (round(v, 5) if not math.isnan(v) else None) for k, v in point_metrics[m].items()}
        ci_cl = {k: _ci_arr(cl_acc[m][k]) for k in metric_keys}
        ci_mut = {k: _ci_arr(mut_acc[m][k]) for k in metric_keys}
        n_val_cl = int(np.sum(~np.isnan(cl_acc[m]["r_bar"])))
        models_out[m] = {
            **pm,
            "cluster_boot_ci95": ci_cl,
            "n_valid_cluster_boot": n_val_cl,
            "mutation_boot_ci95": ci_mut,
        }

    # Paired comparisons: ThermoState vs SPURS & ThermoMPNN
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
        # Per-mutation bidirectional mean absolute error over N mutations (fixes S2 2N pseudoreplication)
        err_comp_mut = 0.5 * (np.abs(yd - pc_d) + np.abs(yi - pc_i))
        err_full_mut = 0.5 * (np.abs(yd - pf_d) + np.abs(yi - pf_i))
        wx_err = safe_paired_wilcoxon(err_comp_mut, err_full_mut)
        wx_hyst = safe_paired_wilcoxon(np.abs(pc_d + pc_i), np.abs(pf_d + pf_i))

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

    return {
        "n_mutations": int(n_mut),
        "n_proteins": int(n_prot),
        "mean_D_KL_site": round(float(df_sub["D_KL_site"].mean()), 4) if "D_KL_site" in df_sub.columns else None,
        "mean_alpha_wt_dir": round(float(df_sub["alpha_wt_dir"].mean()), 4)
        if "alpha_wt_dir" in df_sub.columns
        else None,
        "models": models_out,
        "paired_comparisons": paired_out,
    }


def evaluate_joint_pool_s669_stratum_difference(
    df_pool: pd.DataFrame,
    mask_a_col_fn: Any,
    models_cols: List[Tuple[str, str, str]],
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Paired protein-cluster bootstrap over a joint protein pool (e.g., all 38 S669 oligomers,
    of which 12 contribute mutations to both <5 A interface and >=5 A non-interface groups),
    computing within-resample differences metric(Group A) - metric(Group B).
    """
    mask_a = np.asarray(mask_a_col_fn(df_pool), dtype=bool)
    mask_b = ~mask_a
    cids = df_pool["prot_id"].to_numpy()
    uniq_c = np.unique(cids)
    n_c = len(uniq_c)
    c_idx = [np.where(cids == c)[0] for c in uniq_c]
    shared_prots = sorted(set(df_pool.loc[mask_a, "prot_id"]) & set(df_pool.loc[mask_b, "prot_id"]))

    yd = df_pool["y_dir"].to_numpy(dtype=np.float64)
    yi = df_pool["y_inv"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot_picks = [rng.integers(0, n_c, size=n_c) for _ in range(n_boot)]

    out_models: Dict[str, Any] = {}
    for m_name, col_d, col_i in models_cols:
        p_d = df_pool[col_d].to_numpy(dtype=np.float64)
        p_i = df_pool[col_i].to_numpy(dtype=np.float64)

        def _grp_stat(ix: np.ndarray) -> Tuple[float, float, float]:
            if len(ix) < 3:
                return float("nan"), float("nan"), float("nan")
            rb = 0.5 * (safe_pcc(yd[ix], p_d[ix]) + safe_pcc(yi[ix], p_i[ix]))
            rm = 0.5 * (
                float(np.sqrt(np.mean((yd[ix] - p_d[ix]) ** 2)))
                + float(np.sqrt(np.mean((yi[ix] - p_i[ix]) ** 2)))
            )
            hy = float(np.mean(np.abs(p_d[ix] + p_i[ix])))
            return rb, rm, hy

        ia0, ib0 = np.where(mask_a)[0], np.where(mask_b)[0]
        rba, rma, hya = _grp_stat(ia0)
        rbb, rmb, hyb = _grp_stat(ib0)

        dr_l, drm_l, dhy_l = [], [], []
        for pick in boot_picks:
            idx_all = np.concatenate([c_idx[j] for j in pick])
            ia = idx_all[mask_a[idx_all]]
            ib = idx_all[mask_b[idx_all]]
            ra_b, rma_b, hya_b = _grp_stat(ia)
            rb_b, rmb_b, hyb_b = _grp_stat(ib)
            if not (math.isnan(ra_b) or math.isnan(rb_b)):
                dr_l.append(ra_b - rb_b)
                drm_l.append(rma_b - rmb_b)
                dhy_l.append(hya_b - hyb_b)

        out_models[m_name] = {
            "delta_r_bar_A_minus_B": round(rba - rbb, 5),
            "delta_r_bar_joint_cluster_ci95": [
                round(float(np.percentile(dr_l, 2.5)), 5),
                round(float(np.percentile(dr_l, 97.5)), 5),
            ],
            "delta_rmse_mean_A_minus_B": round(rma - rmb, 5),
            "delta_rmse_mean_joint_cluster_ci95": [
                round(float(np.percentile(drm_l, 2.5)), 5),
                round(float(np.percentile(drm_l, 97.5)), 5),
            ],
            "delta_hysteresis_A_minus_B": round(hya - hyb, 5),
            "delta_hysteresis_joint_cluster_ci95": [
                round(float(np.percentile(dhy_l, 2.5)), 5),
                round(float(np.percentile(dhy_l, 97.5)), 5),
            ],
            "n_valid_joint_cluster_boot": int(len(dr_l)),
        }

    return {
        "n_pool_proteins": int(n_c),
        "n_group_A_mutations": int(mask_a.sum()),
        "n_group_B_mutations": int(mask_b.sum()),
        "n_shared_proteins_in_both_groups": int(len(shared_prots)),
        "shared_protein_ids": shared_prots,
        "models": out_models,
    }


def evaluate_fireprot_stratum(
    df_sub: pd.DataFrame,
    models_cols: List[Tuple[str, str]],
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Compute exact unidirectional FireProt-HF metrics (r, Spearman rho, RMSE, MAE)
    with primary 2,000-replicate wild-type protein-cluster bootstrap 95% CIs (and secondary
    mutation-level bootstrap CIs) plus paired differences.
    """
    n_mut = len(df_sub)
    n_prot = int(df_sub["prot_id"].nunique()) if n_mut > 0 else 0
    if n_mut == 0:
        return {"n_mutations": 0, "n_proteins": 0, "models": {}, "paired_comparisons": {}}

    yt = df_sub["ddG"].to_numpy(dtype=np.float64)
    cids = df_sub["prot_id"].to_numpy()
    uniq_c, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq_c)
    c_to_idx = [np.where(inv == ci)[0] for ci in range(n_c)]

    preds = {m_name: df_sub[col].to_numpy(dtype=np.float64) for m_name, col in models_cols}

    def _calc_metrics(y_v: np.ndarray, p_v: np.ndarray) -> Dict[str, float]:
        return {
            "r": safe_pcc(y_v, p_v),
            "spearman_rho": safe_spearman(y_v, p_v),
            "rmse": float(np.sqrt(np.mean((y_v - p_v) ** 2))),
            "mae": float(np.mean(np.abs(y_v - p_v))),
        }

    point_metrics = {m: _calc_metrics(yt, pv) for m, pv in preds.items()}

    rng_cl = np.random.default_rng(seed)
    W_cl: Optional[np.ndarray] = None
    if n_c >= 2:
        W_cl = np.zeros((n_boot, n_c), dtype=np.float64)
        for b in range(n_boot):
            sampled = rng_cl.integers(0, n_c, size=n_c)
            W_cl[b] = np.bincount(sampled, minlength=n_c)

    rng_mut = np.random.default_rng(seed + 10000)
    W_mut: Optional[np.ndarray] = None
    if n_mut >= 3:
        W_mut = np.zeros((n_boot, n_mut), dtype=np.float64)
        for b in range(n_boot):
            sampled_m = rng_mut.integers(0, n_mut, size=n_mut)
            W_mut[b] = np.bincount(sampled_m, minlength=n_mut)

    metric_keys = ["r", "rmse", "mae"]

    def _weighted_fp_boot(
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

    cl_acc = _weighted_fp_boot(W_cl, c_to_idx)
    mut_acc = _weighted_fp_boot(W_mut, None)

    def _ci_arr(arr: np.ndarray) -> List[Optional[float]]:
        v = arr[~np.isnan(arr)]
        if len(v) < 20:
            return [None, None]
        return [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]

    models_out: Dict[str, Any] = {}
    for m in preds:
        pm = {k: (round(v, 5) if not math.isnan(v) else None) for k, v in point_metrics[m].items()}
        ci_cl = {k: _ci_arr(cl_acc[m][k]) for k in metric_keys}
        ci_mut = {k: _ci_arr(mut_acc[m][k]) for k in metric_keys}
        models_out[m] = {
            **pm,
            "cluster_boot_ci95": ci_cl,
            "n_valid_cluster_boot": int(np.sum(~np.isnan(cl_acc[m]["r"]))),
            "mutation_boot_ci95": ci_mut,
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
        wx_err = safe_paired_wilcoxon(np.abs(yt - pc), np.abs(yt - pf))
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

    return {
        "n_mutations": int(n_mut),
        "n_proteins": int(n_prot),
        "mean_D_KL_site": round(float(df_sub["kl_evol_struct"].mean()), 4)
        if "kl_evol_struct" in df_sub.columns
        else None,
        "mean_alpha_wt": round(float(df_sub["alpha_wt"].mean()), 4) if "alpha_wt" in df_sub.columns else None,
        "models": models_out,
        "paired_comparisons": paired_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stratify ThermoState, SPURS, and ThermoMPNN by chain length and oligomeric state."
    )
    ap.add_argument("--pdb-dir", type=str, default=str(PDB_RCSB_DIR))
    ap.add_argument("--res-dir", type=str, default=str(RES_DIR))
    ap.add_argument("--out-json", type=str, default=str(RES_DIR / "r2_length_oligomer_stratification.json"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument(
        "--strict_manuscript_parity",
        action="store_true",
        help="Raise AssertionError if benchmark metrics differ from locked manuscript values by >=1e-4.",
    )
    args = ap.parse_args()

    res_dir = Path(args.res_dir)
    pdb_dir = Path(args.pdb_dir)
    out_path = Path(args.out_json)

    # Load S669 predictions & merge single-backbone SPURS control column spurs_inv_seqswap
    df_s669 = pd.read_csv(res_dir / "preds_thermostate_s669_dual3d.csv")
    df_s669_2026 = pd.read_csv(res_dir / "preds_2025_2026_s669.csv")
    assert len(df_s669) == 669 and len(df_s669_2026) == 669
    assert np.allclose(df_s669["spurs_dir"].values, df_s669_2026["spurs_dir"].values, atol=1e-6)
    df_s669["spurs_inv_seqswap"] = df_s669_2026["spurs_inv_seqswap"].values

    # Load FireProt-HF predictions
    df_fp = pd.read_csv(res_dir / "preds_thermostate_fireprot_hf.csv")
    assert len(df_fp) == 1696

    s669_prots = df_s669[["prot_id", "chain"]].drop_duplicates("prot_id").copy()
    s669_prots["pdb_id"] = s669_prots["prot_id"].str[:4].str.upper()

    fp_prots = df_fp[["prot_id", "pdb_id", "chain", "protein_name", "uniprot_id"]].drop_duplicates("prot_id").copy()
    fp_prots["pdb_id"] = fp_prots["pdb_id"].astype(str).str[:4].str.upper()

    all_pdb_ids = sorted(set(s669_prots["pdb_id"]) | set(fp_prots["pdb_id"]))
    print(f"Fetching authoritative RCSB GraphQL metadata for {len(all_pdb_ids)} unique PDB entries...")
    rcsb_map = fetch_rcsb_graphql_metadata(all_pdb_ids, cache_json=res_dir / "r2_length_oligomer_stratification.json")
    assert len(rcsb_map) == len(all_pdb_ids), f"Expected {len(all_pdb_ids)} RCSB entries, got {len(rcsb_map)}"

    parser = PDBParser(QUIET=True)

    # Annotate all 94 S669 proteins
    print("Parsing 94 S669 PDB structures and reconstructing 3D biological assemblies...")
    s669_meta_map: Dict[str, Dict[str, Any]] = {}
    s669_dist_map: Dict[str, Dict[str, Any]] = {}
    for _, r in s669_prots.sort_values("prot_id").iterrows():
        pid = r["prot_id"]
        pdb_id = r["pdb_id"]
        ch = str(r["chain"]).strip()
        pdb_path = pdb_dir / f"{pdb_id}.pdb"
        meta, dists = analyze_protein_structure_and_assembly(pid, pdb_id, ch, pdb_path, rcsb_map[pdb_id], parser)
        s669_meta_map[pid] = meta
        s669_dist_map[pid] = dists

    # Annotate all 70 FireProt-HF proteins
    print("Parsing 70 FireProt-HF PDB structures and reconstructing 3D biological assemblies...")
    fp_meta_map: Dict[str, Dict[str, Any]] = {}
    fp_dist_map: Dict[str, Dict[str, Any]] = {}
    for _, r in fp_prots.sort_values("prot_id").iterrows():
        pid = r["prot_id"]
        pdb_id = r["pdb_id"]
        ch = str(r["chain"]).strip()
        pdb_path = pdb_dir / f"{pdb_id}.pdb"
        meta, dists = analyze_protein_structure_and_assembly(pid, pdb_id, ch, pdb_path, rcsb_map[pdb_id], parser)
        meta["fireprot_protein_name"] = str(r["protein_name"])
        fp_meta_map[pid] = meta
        fp_dist_map[pid] = dists

    # Attach per-mutation structural annotations and map canonical model `pos_idx` -> `resolved_idx` (S1)
    for col in [
        "L_resolved",
        "L_model_canonical",
        "L_seqres",
        "L_uniprot",
        "length_stratum_resolved",
        "length_stratum_model_canonical",
        "length_stratum_seqres",
        "length_stratum_uniprot",
        "oligomeric_state_rcsb",
        "oligomeric_homo_hetero",
        "oligomeric_subtype",
        "oligomeric_state_strict_folded",
        "has_secondary_software_oligomer",
    ]:
        df_s669[col] = df_s669["prot_id"].map(lambda p, c=col: s669_meta_map[p][c])
        df_fp[col] = df_fp["prot_id"].map(lambda p, c=col: fp_meta_map[p][c])

    s669_d_bio, s669_d_fold, s669_d_asu, s669_d_raw = [], [], [], []
    for _, r in df_s669.iterrows():
        dm = s669_dist_map[r["prot_id"]]
        pidx = int(r["pos_idx"])
        assert dm["model_seq"][pidx] == r["wt_aa"], f"S669 WT mismatch at {r['prot_id']} pos_idx={pidx}"
        ridx = int(dm["model_to_resolved_idx"][pidx])
        assert dm["resolved_seq"][ridx] == r["wt_aa"], f"S669 resolved WT mismatch at {r['prot_id']} ridx={ridx}"
        s669_d_bio.append(float(dm["d_inter_bio"][ridx]))
        s669_d_fold.append(float(dm["d_inter_folded_bio"][ridx]))
        s669_d_asu.append(float(dm["d_inter_asu"][ridx]))
        s669_d_raw.append(float(dm["d_inter_raw_assembly"][ridx]))
    df_s669["d_inter_bio"] = s669_d_bio
    df_s669["d_inter_folded_bio"] = s669_d_fold
    df_s669["d_inter_asu"] = s669_d_asu
    df_s669["d_inter_raw_assembly"] = s669_d_raw

    fp_d_bio, fp_d_fold, fp_d_asu, fp_d_raw = [], [], [], []
    for _, r in df_fp.iterrows():
        dm = fp_dist_map[r["prot_id"]]
        pidx = int(r["pos_idx"])
        assert dm["model_seq"][pidx] == r["wt_aa"], f"FireProt-HF WT mismatch at {r['prot_id']} pos_idx={pidx}"
        ridx = int(dm["model_to_resolved_idx"][pidx])
        assert dm["resolved_seq"][ridx] == r["wt_aa"], f"FireProt-HF resolved WT mismatch at {r['prot_id']} ridx={ridx}"
        fp_d_bio.append(float(dm["d_inter_bio"][ridx]))
        fp_d_fold.append(float(dm["d_inter_folded_bio"][ridx]))
        fp_d_asu.append(float(dm["d_inter_asu"][ridx]))
        fp_d_raw.append(float(dm["d_inter_raw_assembly"][ridx]))
    df_fp["d_inter_bio"] = fp_d_bio
    df_fp["d_inter_folded_bio"] = fp_d_fold
    df_fp["d_inter_asu"] = fp_d_asu
    df_fp["d_inter_raw_assembly"] = fp_d_raw

    # Update per-protein mutation & interface counts in protein manifests
    for pid, meta in s669_meta_map.items():
        sub = df_s669[df_s669["prot_id"] == pid]
        meta["n_mutations"] = int(len(sub))
        meta["n_interface_bio_lt5A"] = int((sub["d_inter_bio"] < 5.0).sum())
        meta["n_interface_bio_lt8A"] = int((sub["d_inter_bio"] < 8.0).sum())
        meta["min_mutated_d_inter_bio_A"] = round(float(sub["d_inter_bio"].min()), 3)
        if meta["monomer_override_applied"]:
            meta["raw_unoverridden_min_mutated_d_inter_A"] = round(float(sub["d_inter_raw_assembly"].min()), 3)

    for pid, meta in fp_meta_map.items():
        sub = df_fp[df_fp["prot_id"] == pid]
        meta["n_mutations"] = int(len(sub))
        meta["n_interface_bio_lt5A"] = int((sub["d_inter_bio"] < 5.0).sum())
        meta["n_asu_contact_lt5A"] = int((sub["d_inter_asu"] < 5.0).sum())
        meta["n_asu_contact_lt8A"] = int((sub["d_inter_asu"] < 8.0).sum())

    # Model column specs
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
    fp_models = [
        ("ThermoState_5Fold", "pred_full"),
        ("SPURS", "pred_spurs"),
        ("ThermoMPNN", "pred_thermompnn"),
    ]

    def build_strata_dict(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        return {
            "All": df,
            # Primary Chain Length: Resolved PDB Target Polypeptide Chain Length (including modified AA residues)
            "Length_Resolved_lt150": df[df["length_stratum_resolved"] == "<150 aa"],
            "Length_Resolved_150_300": df[df["length_stratum_resolved"] == "150-300 aa"],
            "Length_Resolved_gt300": df[df["length_stratum_resolved"] == ">300 aa"],
            # Sensitivity Chain Length: Canonical Model-Input Length (standard 20 AA + MSE only)
            "Length_ModelCanonical_lt150": df[df["length_stratum_model_canonical"] == "<150 aa"],
            "Length_ModelCanonical_150_300": df[df["length_stratum_model_canonical"] == "150-300 aa"],
            "Length_ModelCanonical_gt300": df[df["length_stratum_model_canonical"] == ">300 aa"],
            # Sensitivity Chain Length: SEQRES Construct Length
            "Length_SEQRES_lt150": df[df["length_stratum_seqres"] == "<150 aa"],
            "Length_SEQRES_150_300": df[df["length_stratum_seqres"] == "150-300 aa"],
            "Length_SEQRES_gt300": df[df["length_stratum_seqres"] == ">300 aa"],
            # Sensitivity Chain Length: Linked Primary UniProt Sequence Length + Explicit Unmapped Partition (S4)
            "Length_UniProt_lt150": df[df["length_stratum_uniprot"] == "<150 aa"],
            "Length_UniProt_150_300": df[df["length_stratum_uniprot"] == "150-300 aa"],
            "Length_UniProt_gt300": df[df["length_stratum_uniprot"] == ">300 aa"],
            "Length_UniProt_Unmapped": df[df["length_stratum_uniprot"] == "Unmapped"],
            # Authoritative Biological Assembly Oligomeric State & Inter-Subunit Proximity
            "BioAssembly_Monomer": df[df["oligomeric_state_rcsb"] == "Monomer"],
            "BioAssembly_Oligomer_All": df[df["oligomeric_state_rcsb"] == "Oligomer"],
            "BioAssembly_Oligomer_Homomer": df[
                (df["oligomeric_state_rcsb"] == "Oligomer") & (df["oligomeric_homo_hetero"] == "Homomer")
            ],
            "BioAssembly_Oligomer_Heteromer": df[
                (df["oligomeric_state_rcsb"] == "Oligomer") & (df["oligomeric_homo_hetero"] == "Heteromer")
            ],
            "BioAssembly_Oligomer_Intra_ge5A": df[
                (df["oligomeric_state_rcsb"] == "Oligomer") & (df["d_inter_bio"] >= 5.0)
            ],
            "BioAssembly_Oligomer_Interface_lt5A": df[
                (df["oligomeric_state_rcsb"] == "Oligomer") & (df["d_inter_bio"] < 5.0)
            ],
            "BioAssembly_Oligomer_Intra_ge8A": df[
                (df["oligomeric_state_rcsb"] == "Oligomer") & (df["d_inter_bio"] >= 8.0)
            ],
            "BioAssembly_Oligomer_NearInterface_lt8A": df[
                (df["oligomeric_state_rcsb"] == "Oligomer") & (df["d_inter_bio"] < 8.0)
            ],
            # Strict Folded-Subunit Oligomer Sensitivity (partner chain >= 25 aa)
            "StrictFolded_Monomer": df[df["oligomeric_state_strict_folded"] == "Monomer"],
            "StrictFolded_Oligomer_All": df[df["oligomeric_state_strict_folded"] == "Oligomer"],
            "StrictFolded_Oligomer_Intra_ge5A": df[
                (df["oligomeric_state_strict_folded"] == "Oligomer") & (df["d_inter_folded_bio"] >= 5.0)
            ],
            "StrictFolded_Oligomer_Interface_lt5A": df[
                (df["oligomeric_state_strict_folded"] == "Oligomer") & (df["d_inter_folded_bio"] < 5.0)
            ],
            "StrictFolded_Oligomer_Intra_ge8A": df[
                (df["oligomeric_state_strict_folded"] == "Oligomer") & (df["d_inter_folded_bio"] >= 8.0)
            ],
            "StrictFolded_Oligomer_NearInterface_lt8A": df[
                (df["oligomeric_state_strict_folded"] == "Oligomer") & (df["d_inter_folded_bio"] < 8.0)
            ],
            # Crystallographic Asymmetric-Unit Multi-Chain Contact Sensitivity
            "ASU_NoContact_or_Distal_ge5A": df[df["d_inter_asu"] >= 5.0],
            "ASU_MultiChain_Contact_lt5A": df[df["d_inter_asu"] < 5.0],
            "ASU_NoContact_or_Distal_ge8A": df[df["d_inter_asu"] >= 8.0],
            "ASU_MultiChain_Contact_lt8A": df[df["d_inter_asu"] < 8.0],
        }

    print(f"Running {args.n_boot}-replicate protein-cluster bootstrap across S669 strata...")
    s669_strata = build_strata_dict(df_s669)
    s669_dual3d_res = {
        k: evaluate_s669_stratum(sub, s669_dual3d_models, n_boot=args.n_boot, seed=args.seed)
        for k, sub in s669_strata.items()
    }
    s669_singlebb_res = {
        k: evaluate_s669_stratum(sub, s669_singlebb_models, n_boot=args.n_boot, seed=args.seed)
        for k, sub in s669_strata.items()
    }

    # Joint-pool paired cluster bootstrap comparing <5 A interface vs >=5 A non-interface within S669 oligomers
    df_s669_oligo = df_s669[df_s669["oligomeric_state_rcsb"] == "Oligomer"].reset_index(drop=True)
    s669_interface_vs_intra_joint_boot = evaluate_joint_pool_s669_stratum_difference(
        df_s669_oligo,
        lambda d: d["d_inter_bio"] < 5.0,
        s669_dual3d_models,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    # Dominant-protein leave-one-out diagnostics for S669 >300 aa (`2JIE_A` share = 51/64)
    df_s669_gt300 = df_s669[df_s669["length_stratum_resolved"] == ">300 aa"]
    df_s669_gt300_no_2jie = df_s669_gt300[df_s669_gt300["prot_id"] != "2JIE_A"]
    df_s669_2jie_only = df_s669_gt300[df_s669_gt300["prot_id"] == "2JIE_A"]
    s669_long_composition_audit = {
        "n_mutations_gt300_resolved": int(len(df_s669_gt300)),
        "n_proteins_gt300_resolved": int(df_s669_gt300["prot_id"].nunique()),
        "per_protein_mutation_counts": {
            k: int(v) for k, v in df_s669_gt300["prot_id"].value_counts().sort_index().items()
        },
        "dominant_protein_id": "2JIE_A",
        "dominant_protein_mutations": int(len(df_s669_2jie_only)),
        "dominant_protein_share": round(float(len(df_s669_2jie_only) / max(len(df_s669_gt300), 1)), 5),
        "dominant_protein_2JIE_A_only_dual3d": evaluate_s669_stratum(
            df_s669_2jie_only, s669_dual3d_models, n_boot=args.n_boot, seed=args.seed
        )["models"],
        "leave_out_2JIE_A_remaining_gt300_dual3d": evaluate_s669_stratum(
            df_s669_gt300_no_2jie, s669_dual3d_models, n_boot=args.n_boot, seed=args.seed
        ),
    }

    print(f"Running {args.n_boot}-replicate protein-cluster bootstrap across FireProt-HF strata...")
    fp_strata = build_strata_dict(df_fp)
    # Neutral factual strata naming for presence/absence of secondary software-defined oligomeric assemblies (fixes S5)
    fp_strata["Secondary_Software_Oligomer_Present"] = df_fp[df_fp["has_secondary_software_oligomer"]]
    fp_strata["No_Secondary_Software_Oligomer"] = df_fp[~df_fp["has_secondary_software_oligomer"]]
    fp_res = {
        k: evaluate_fireprot_stratum(sub, fp_models, n_boot=args.n_boot, seed=args.seed)
        for k, sub in fp_strata.items()
    }

    # Dominant-protein & small-cluster diagnostics for FireProt-HF >300 aa (P = 5, N = 25)
    df_fp_gt300 = df_fp[df_fp["length_stratum_resolved"] == ">300 aa"]
    fp_long_composition_audit = {
        "n_mutations_gt300_resolved": int(len(df_fp_gt300)),
        "n_proteins_gt300_resolved": int(df_fp_gt300["prot_id"].nunique()),
        "per_protein_mutation_counts": {
            k: int(v) for k, v in df_fp_gt300["prot_id"].value_counts().sort_index().items()
        },
        "top2_proteins_1E0W_A_and_3PGK_A_mutations": int(
            df_fp_gt300["prot_id"].isin(["1E0W_A", "3PGK_A"]).sum()
        ),
        "top2_proteins_share": round(
            float(df_fp_gt300["prot_id"].isin(["1E0W_A", "3PGK_A"]).sum() / max(len(df_fp_gt300), 1)), 5
        ),
        "leave_out_1E0W_A_remaining_gt300": evaluate_fireprot_stratum(
            df_fp_gt300[df_fp_gt300["prot_id"] != "1E0W_A"], fp_models, n_boot=args.n_boot, seed=args.seed
        )["models"],
        "leave_out_3PGK_A_remaining_gt300": evaluate_fireprot_stratum(
            df_fp_gt300[df_fp_gt300["prot_id"] != "3PGK_A"], fp_models, n_boot=args.n_boot, seed=args.seed
        )["models"],
    }

    # Sanity-check overall metrics and stratum sample counts
    for label_p, obs_v, exp_v in (
        ("S669 Dual-3D ThermoState r_bar", float(s669_dual3d_res["All"]["models"]["ThermoState_5Fold"]["r_bar"]), 0.50381),
        ("FireProt-HF ThermoState r", float(fp_res["All"]["models"]["ThermoState_5Fold"]["r"]), 0.60695),
    ):
        delta_p = abs(obs_v - exp_v)
        if delta_p >= 1e-4:
            msg_p = f"[WARN] {label_p} parity delta={delta_p:.5f} (obs={obs_v:.5f}, manuscript={exp_v:.5f})"
            if args.strict_manuscript_parity:
                raise AssertionError(msg_p)
            print(msg_p)
    assert s669_dual3d_res["Length_Resolved_gt300"]["n_mutations"] == 64
    assert s669_dual3d_res["Length_Resolved_gt300"]["n_proteins"] == 7
    assert s669_dual3d_res["Length_Resolved_150_300"]["n_mutations"] == 100
    assert s669_dual3d_res["Length_Resolved_150_300"]["n_proteins"] == 27

    s669_meta_list = [s669_meta_map[k] for k in sorted(s669_meta_map)]
    fp_meta_list = [fp_meta_map[k] for k in sorted(fp_meta_map)]

    fp_pref_asm_counts: Dict[str, int] = {}
    for m in fp_meta_list:
        d_key = m["rcsb_assembly_details"] or "unspecified"
        fp_pref_asm_counts[d_key] = fp_pref_asm_counts.get(d_key, 0) + 1

    output_payload = {
        "metadata": {
            "task_id": "R2-3-S1",
            "audit_revision": "v1.0-verified",
            "description": (
                "Exact empirical stratification of ThermoState (5-Fold), SPURS, and ThermoMPNN by "
                "protein chain length (<150 aa, 150-300 aa, >300 aa) and authoritative RCSB PDB "
                "biological assembly oligomeric state / inter-subunit heavy-atom interface proximity "
                "(<5.0 A and <8.0 A sensitivity) across blind Dual-3D S669 (N = 669, 94 proteins) "
                "and held-out FireProt-HF (N = 1,696, 70 proteins)."
            ),
            "bootstrap_protocol": {
                "n_replicates": args.n_boot,
                "seed": args.seed,
                "primary_unit": "wild-type protein cluster (prot_id), preserving forward/reverse pairing on S669",
                "secondary_unit": (
                    "paired mutation-level bootstrap (reported as descriptive precision reference only; "
                    "cannot substitute for small independent protein-cluster counts P)"
                ),
            },
            "statistical_inference_notes": {
                "primary_inference": (
                    "Wild-type protein-cluster paired bootstrap 95% confidence intervals (B = 2,000, seed = 2027) "
                    "are the primary inferential summaries for all point metrics and inter-model differences."
                ),
                "wilcoxon_sensitivity_scope": (
                    "Per-mutation paired Wilcoxon signed-rank statistics are reported solely as descriptive "
                    "sensitivity checks. On bidirectional S669, directional errors are first collapsed per mutation "
                    "to `0.5 * (|y_dir - p_dir| + |y_inv - p_inv|)` over N mutations (N = 669 overall; p_two_sided = "
                    "0.003554 for Dual-3D ThermoState vs SPURS, mean bidirectional MAE reduction = +0.04443 kcal/mol, "
                    "protein-cluster 95% CI [+0.00636, +0.07887]), eliminating 2N forward+reverse pseudoreplication. "
                    "Because Wilcoxon tests do not model within-protein clustering and p-values are unadjusted across "
                    "strata, inferential conclusions rely strictly on protein-cluster CIs."
                ),
                "descriptive_scope_and_dominant_cluster_notes": (
                    "All stratified metrics are mutation-weighted descriptive summaries clustered by structural chain "
                    "`prot_id` and do not establish causal effects of chain length or oligomeric interface proximity. "
                    f"In S669 `L_resolved > 300 aa` (N = {s669_long_composition_audit['n_mutations_gt300_resolved']}, "
                    f"P = {s669_long_composition_audit['n_proteins_gt300_resolved']} proteins: 1BA3_A [4], 1F8I_A [1], "
                    "1IR3_A [1], 1NM1_A [2], 1OSI_A [4], 1PRE_A [1], 2JIE_A [51]), a single scaffold (`2JIE_A`, "
                    f"beta-glucosidase B) contributes {s669_long_composition_audit['dominant_protein_mutations']}/"
                    f"{s669_long_composition_audit['n_mutations_gt300_resolved']} "
                    f"({s669_long_composition_audit['dominant_protein_share'] * 100:.2f}%) of mutations "
                    f"(overall stratum r_bar = {s669_dual3d_res['Length_Resolved_gt300']['models']['ThermoState_5Fold']['r_bar']:.5f}, "
                    f"RMSE = {s669_dual3d_res['Length_Resolved_gt300']['models']['ThermoState_5Fold']['rmse_mean']:.5f}; "
                    "leaving out `2JIE_A` leaves N = 13 across P = 6 proteins with "
                    f"r_bar = {s669_long_composition_audit['leave_out_2JIE_A_remaining_gt300_dual3d']['models']['ThermoState_5Fold']['r_bar']:.5f}, "
                    f"RMSE = {s669_long_composition_audit['leave_out_2JIE_A_remaining_gt300_dual3d']['models']['ThermoState_5Fold']['rmse_mean']:.5f}). "
                    f"In FireProt-HF `L_resolved > 300 aa`, sample size is small (P = {fp_long_composition_audit['n_proteins_gt300_resolved']} "
                    f"proteins, N = {fp_long_composition_audit['n_mutations_gt300_resolved']} mutations, of which "
                    "`1E0W_A` [12] and `3PGK_A` [9] account for 21/25 = 84.0%), yielding wide protein-cluster "
                    f"uncertainty (ThermoState r = {fp_res['Length_Resolved_gt300']['models']['ThermoState_5Fold']['r']:.5f}, "
                    f"cluster 95% CI {fp_res['Length_Resolved_gt300']['models']['ThermoState_5Fold']['cluster_boot_ci95']['r']}; "
                    f"leave-`1E0W_A`-out r = {fp_long_composition_audit['leave_out_1E0W_A_remaining_gt300']['ThermoState_5Fold']['r']:.5f}; "
                    f"leave-`3PGK_A`-out r = {fp_long_composition_audit['leave_out_3PGK_A_remaining_gt300']['ThermoState_5Fold']['r']:.5f})."
                ),
            },
            "length_definitions": {
                "primary": (
                    "L_resolved: exact resolved target polypeptide chain length in experimental PDB coordinates, "
                    "including both standard 20 amino acids + MSE and covalently incorporated modified polypeptide "
                    "amino-acid residues with resolved CA atoms (MODRES: 1IR3_A 3x PTR [300->303], 1G3P_A 1x TRO "
                    "[191->192], 3K82_A 1x SNN [97->98], 4HE7_A 1x PCA [53->54], 1ONC_A 1x PCA [103->104]), while "
                    "indexing mutations through the exact `model_to_resolved_idx` map."
                ),
                "sensitivity_model_canonical": (
                    "L_model_canonical: model-visible canonical polypeptide chain length counting standard 20 amino "
                    "acids + MSE with resolved CA atoms (differs from L_resolved by 1-3 modified residues on 5 chains; "
                    "only 1IR3_A W1175F crosses the 300-aa boundary: 300 vs 303 aa)."
                ),
                "sensitivity_seqres": "L_seqres: RCSB polymer entity SEQRES construct sequence length.",
                "sensitivity_uniprot": (
                    "L_uniprot: sequence length of the primary (first) RCSB-linked UniProt entry for the target "
                    "polymer entity. Explicit `Length_UniProt_Unmapped` records unmapped chains (S669 `1FH5_H`, "
                    "engineered antibody heavy chain, N = 1, P = 1; effective mapped S669 denominator = 668/669 "
                    "mutations across 93/94 proteins; FireProt-HF = 1696/1696 across 70/70 proteins). Multi-UniProt "
                    "entities (S669 `5JXB_A`: J3QQ18 [1308 aa] and P78352 [724 aa], both >300 aa) list all linked "
                    "accessions in `all_uniprot_entries`."
                ),
            },
            "oligomer_definitions": {
                "primary": (
                    "Authoritative RCSB PDB biological assembly (`polymer_entity_instances` auth_asym_id -> asym_id "
                    "mapping + `pdbx_struct_assembly` + REMARK 350 BIOMOLECULE/BIOMT 3D reconstruction matched by "
                    "assembly ID and target chain): Monomer vs Oligomer (>=2 polypeptide subunits without explicit "
                    "author & software MONOMERIC override). For `4WAA_A`, assembly 1 contains 2 protein chains in "
                    "coordinate generation while author, software (PISA), and RCSB oligomeric_details designate "
                    "`Monomeric`; both raw copy count (2) and unoverridden min mutated distance (14.687 A, >=8 A "
                    "non-interface) are recorded."
                ),
                "interface_distance": (
                    "Minimum heavy-atom distance d_inter_bio [A] (highest-occupancy conformer, excluding H/D, "
                    "including modified polypeptide residues) from the wild-type mutated residue to any partner "
                    "polypeptide subunit in the reconstructed 3D biological assembly (<5.0 A direct contact; "
                    "<8.0 A near-interface sensitivity). Because 12 of 38 S669 oligomeric proteins contribute "
                    "mutations to both <5.0 A and >=5.0 A groups, paired joint-cluster-pool bootstrap CIs are "
                    "also reported in `cohort_structural_overview.S669.oligomer_interface_joint_pool_comparison`."
                ),
                "strict_folded_sensitivity": (
                    "Excludes short synthetic peptide substrates/ligands (<25 aa) so monomer+peptide complexes "
                    "(1D5G_A, 1LVM_A, 2RPN_A; 9 S669 mutations) are grouped with Monomers."
                ),
                "asu_sensitivity": (
                    "Minimum heavy-atom distance d_inter_asu [A] to any other polypeptide chain in the raw "
                    "crystallographic asymmetric unit (crystal-packing contacts in multi-copy monomeric crystals "
                    "do not constitute biological oligomeric interface validation)."
                ),
            },
        },
        "cohort_structural_overview": {
            "S669": {
                "n_proteins": len(s669_meta_list),
                "n_mutations": int(len(df_s669)),
                "L_resolved_min_median_max": [
                    int(min(m["L_resolved"] for m in s669_meta_list)),
                    float(np.median([m["L_resolved"] for m in s669_meta_list])),
                    int(max(m["L_resolved"] for m in s669_meta_list)),
                ],
                "modified_residue_chains": [
                    {
                        "prot_id": m["prot_id"],
                        "L_model_canonical": m["L_model_canonical"],
                        "L_resolved": m["L_resolved"],
                        "L_seqres": m["L_seqres"],
                        "modified_polypeptide_residues": m["modified_polypeptide_residues"],
                    }
                    for m in s669_meta_list
                    if m["n_modified_polypeptide_residues_resolved"] > 0
                ],
                "long_chain_composition_audit": s669_long_composition_audit,
                "oligomer_interface_joint_pool_comparison_lt5A_minus_ge5A": s669_interface_vs_intra_joint_boot,
                "proteins_gt300_resolved": [m for m in s669_meta_list if m["L_resolved"] > 300],
                "proteins_gt300_seqres_only": [
                    m for m in s669_meta_list if (m["L_seqres"] or 0) > 300 and m["L_resolved"] <= 300
                ],
            },
            "FireProt_HF": {
                "n_proteins": len(fp_meta_list),
                "n_mutations": int(len(df_fp)),
                "L_resolved_min_median_max": [
                    int(min(m["L_resolved"] for m in fp_meta_list)),
                    float(np.median([m["L_resolved"] for m in fp_meta_list])),
                    int(max(m["L_resolved"] for m in fp_meta_list)),
                ],
                "preferred_assembly_provenance_counts": fp_pref_asm_counts,
                "modified_residue_chains": [
                    {
                        "prot_id": m["prot_id"],
                        "L_model_canonical": m["L_model_canonical"],
                        "L_resolved": m["L_resolved"],
                        "L_seqres": m["L_seqres"],
                        "modified_polypeptide_residues": m["modified_polypeptide_residues"],
                    }
                    for m in fp_meta_list
                    if m["n_modified_polypeptide_residues_resolved"] > 0
                ],
                "chain_id_mapping_notes": [
                    {
                        "prot_id": m["prot_id"],
                        "chain_requested": m["chain_requested"],
                        "chain_resolved": m["chain_resolved"],
                        "asym_id": m["asym_id"],
                        "chain_resolution_mode": m["chain_resolution_mode"],
                    }
                    for m in fp_meta_list
                    if m["chain_requested"] != m["chain_resolved"]
                ],
                "note_on_oligomeric_state": (
                    "All 70/70 held-out FireProt-HF target chains have monomeric preferred biological assemblies "
                    "in RCSB PDB (60 author_defined_assembly, 9 author_and_software_defined_assembly, and 1 "
                    "software_defined_assembly [1QJP_A, PQS, 11 mutations]), so biological oligomeric interface "
                    "effects are not estimable under primary rules in FireProt-HF. 17/70 monomeric entries contain "
                    ">=2 polypeptide copies in the crystallographic asymmetric unit (53 mutations across 6 proteins "
                    "with crystal-packing d_inter_asu < 5.0 A; 136 across 9 proteins with < 8.0 A), which represent "
                    "crystal contacts rather than biological interfaces. 4/70 entries have secondary software-defined "
                    "oligomeric candidate assemblies (1HZ6_A [PISA], 1KCQ_A [PQS], 1WQ5_A [PISA], 2TRX_A [PISA,PQS]; "
                    f"{fp_res['Secondary_Software_Oligomer_Present']['n_mutations']} mutations), while the remaining "
                    f"66 entries ({fp_res['No_Secondary_Software_Oligomer']['n_mutations']} mutations) have no "
                    "secondary software-defined oligomeric assembly (`No_Secondary_Software_Oligomer`)."
                ),
                "long_chain_composition_audit": fp_long_composition_audit,
                "proteins_gt300_resolved": [m for m in fp_meta_list if m["L_resolved"] > 300],
            },
        },
        "s669_dual3d_stratification": s669_dual3d_res,
        "s669_single_backbone_stratification": s669_singlebb_res,
        "fireprot_hf_stratification": fp_res,
        "per_protein_manifest": {
            "S669": s669_meta_list,
            "FireProt_HF": fp_meta_list,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved complete stratification audit JSON -> {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
