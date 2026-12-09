"""
3D Protein Geometry & Microenvironment Graph Builder for ThermoState.
Extracts backbone coordinates (N, CA, C, O), idealized tetrahedral virtual CB,
Gram-Schmidt SO(3) local rigid frames, backbone dihedrals (phi, psi, omega),
multi-shell packing densities, solvent exposure (RSA proxy & Half-Sphere Exposure),
and K-nearest-neighbor focal-masked 3D subgraphs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}

# Same 20 x 8 physicochemical table as thermostate_model.py
AA_PHYS_NP = np.array([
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
], dtype=np.float32)


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-6:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    nv, nw = np.linalg.norm(v), np.linalg.norm(w)
    if nv < 1e-6 or nw < 1e-6:
        return 0.0
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.arctan2(y, x))


def compute_virtual_cb(N: np.ndarray, CA: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Idealized tetrahedral C_beta coordinates from backbone N, CA, C (AlphaFold/ProteinMPNN)."""
    b = CA - N
    c = C - CA
    a = np.cross(b, c)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA


def compute_local_frames(N: np.ndarray, CA: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Gram-Schmidt SO(3) rigid frames [L, 3, 3] per residue."""
    v1 = C - CA
    v1 = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-7)
    v2 = N - CA
    u2 = v2 - np.sum(v2 * v1, axis=-1, keepdims=True) * v1
    e2 = u2 / (np.linalg.norm(u2, axis=-1, keepdims=True) + 1e-7)
    e3 = np.cross(v1, e2)
    return np.stack([v1, e2, e3], axis=-1).astype(np.float32)


def parse_protein_geometry(pdb_path: str, chain_id: str) -> Dict[str, np.ndarray]:
    """
    Parse full chain backbone geometry and per-residue structural descriptors.
    Strictly uses backbone (N, CA, C, O) and virtual CB so geometric scalars at
    focal site i NEVER leak the wild-type sidechain volume/identity!
    """
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(Path(pdb_path).stem, pdb_path)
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

    seq_chars: List[str] = []
    res_ids: List[str] = []
    coords_N, coords_CA, coords_C, coords_O = [], [], [], []

    for res in target_chain:
        hetflag, resseq, icode = res.id
        if hetflag != " " and res.resname not in ("MSE",):
            continue
        if "CA" not in res:
            continue
        aa = "M" if res.resname == "MSE" else seq1(res.resname, custom_map={"MSE": "M"})
        if aa not in AA_TO_IDX:
            continue
        ca = res["CA"].coord.astype(np.float32)
        n_c = res["N"].coord.astype(np.float32) if "N" in res else ca + np.array([-1.45, 0.0, 0.0], dtype=np.float32)
        c_c = res["C"].coord.astype(np.float32) if "C" in res else ca + np.array([1.52, 0.0, 0.0], dtype=np.float32)
        o_c = res["O"].coord.astype(np.float32) if "O" in res else c_c + np.array([0.0, 1.23, 0.0], dtype=np.float32)

        seq_chars.append(aa)
        res_ids.append(f"{resseq}{icode.strip()}")
        coords_N.append(n_c)
        coords_CA.append(ca)
        coords_C.append(c_c)
        coords_O.append(o_c)

    L = len(seq_chars)
    N_arr = np.stack(coords_N, axis=0)
    CA_arr = np.stack(coords_CA, axis=0)
    C_arr = np.stack(coords_C, axis=0)
    O_arr = np.stack(coords_O, axis=0)
    # Use virtual CB everywhere so geometry is 100% invariant to WT vs Mutant sidechain!
    CB_arr = compute_virtual_cb(N_arr, CA_arr, C_arr).astype(np.float32)
    frames = compute_local_frames(N_arr, CA_arr, C_arr)  # [L, 3, 3]

    # Pairwise CA and virtual-CB distances [L, L]
    diff_ca = CA_arr[:, None, :] - CA_arr[None, :, :]
    dist_ca = np.linalg.norm(diff_ca, axis=-1)
    np.fill_diagonal(dist_ca, 999.0)

    diff_cb = CB_arr[:, None, :] - CB_arr[None, :, :]
    dist_cb = np.linalg.norm(diff_cb, axis=-1)
    np.fill_diagonal(dist_cb, 999.0)

    # Multi-shell packing counts (normalized)
    c6 = (dist_ca < 6.0).sum(axis=-1) / 8.0
    c8 = (dist_ca < 8.0).sum(axis=-1) / 15.0
    c10 = (dist_ca < 10.0).sum(axis=-1) / 25.0
    c12 = (dist_ca < 12.0).sum(axis=-1) / 40.0
    cb8 = (dist_cb < 8.0).sum(axis=-1) / 15.0

    # Half-Sphere Exposure (HSE_up along CA->CB vector vs HSE_down) within 12A
    ca_to_cb = CB_arr - CA_arr
    ca_to_cb_unit = ca_to_cb / (np.linalg.norm(ca_to_cb, axis=-1, keepdims=True) + 1e-6)
    # Vector from i to j: CA_j - CA_i = -diff_ca
    vec_ij = -diff_ca  # [L, L, 3]
    dot_hse = np.einsum("ijc,ic->ij", vec_ij, ca_to_cb_unit)
    in_12 = dist_ca < 12.0
    hse_up = (in_12 & (dot_hse >= 0.0)).sum(axis=-1) / 25.0
    hse_down = (in_12 & (dot_hse < 0.0)).sum(axis=-1) / 25.0
    # Smooth sidechain-independent Relative Solvent Accessibility (RSA) proxy in [0, 1]
    # Calibrated sigmoid of CB coordination number + HSE_up
    rsa_proxy = np.exp(-((cb8 * 15.0 + hse_up * 12.0) / 18.0)).astype(np.float32)

    # Backbone dihedral angles (sin/cos phi, psi, omega) -> 6 dims
    dihedrals = np.zeros((L, 6), dtype=np.float32)
    for i in range(L):
        if i > 0:
            phi = _dihedral(C_arr[i - 1], N_arr[i], CA_arr[i], C_arr[i])
            omg = _dihedral(CA_arr[i - 1], C_arr[i - 1], N_arr[i], CA_arr[i])
            dihedrals[i, 0] = np.sin(phi)
            dihedrals[i, 1] = np.cos(phi)
            dihedrals[i, 4] = np.sin(omg)
            dihedrals[i, 5] = np.cos(omg)
        if i < L - 1:
            psi = _dihedral(N_arr[i], CA_arr[i], C_arr[i], N_arr[i + 1])
            dihedrals[i, 2] = np.sin(psi)
            dihedrals[i, 3] = np.cos(psi)

    # Relative sequence position & chain terminus proximity (2 dims)
    rel_pos = np.linspace(0.0, 1.0, L, dtype=np.float32)
    term_dist = np.minimum(np.arange(L), np.arange(L)[::-1]).astype(np.float32) / 20.0
    term_dist = np.clip(term_dist, 0.0, 1.0)

    # 16-dim focal/node geometric feature vector (100% sidechain-identity free!)
    geom_16 = np.concatenate([
        np.stack([rsa_proxy, hse_up, hse_down, c6, c8, c10, c12, cb8], axis=-1).astype(np.float32),
        dihedrals,
        np.stack([rel_pos, term_dist], axis=-1),
    ], axis=-1)  # [L, 16]

    aa_idx = np.array([AA_TO_IDX[a] for a in seq_chars], dtype=np.int64)
    backbone_coords = np.stack([N_arr, CA_arr, C_arr, O_arr], axis=1)  # [L, 4, 3]

    return {
        "seq": "".join(seq_chars),
        "res_ids": res_ids,
        "aa_idx": aa_idx,
        "backbone_coords": backbone_coords,
        "pos_ca": CA_arr,
        "pos_cb": CB_arr,
        "rot_frames": frames,
        "geom_16": geom_16,
    }


def extract_site_subgraph(
    prot_geom: Dict[str, np.ndarray],
    pos_idx: int,
    max_nodes: int = 32,
    cutoff: float = 12.0,
) -> Dict[str, np.ndarray]:
    """
    Extract the K-nearest-neighbor 3D microenvironment subgraph centered at `pos_idx`.
    Node m=0 is ALWAYS focal site `pos_idx` with its amino acid identity strictly masked!
    """
    CA_arr = prot_geom["pos_ca"]
    CB_arr = prot_geom["pos_cb"]
    frames = prot_geom["rot_frames"]
    geom_16 = prot_geom["geom_16"]
    aa_idx = prot_geom["aa_idx"]
    L = len(aa_idx)

    focal_ca = CA_arr[pos_idx]
    dists = np.linalg.norm(CA_arr - focal_ca[None, :], axis=-1)
    order = np.argsort(dists)
    # Keep focal node first (dist=0), plus neighbors within cutoff up to max_nodes
    selected = [pos_idx]
    for j in order:
        if j == pos_idx:
            continue
        if dists[j] <= cutoff and len(selected) < max_nodes:
            selected.append(int(j))

    K = len(selected)
    pos_ca_out = np.zeros((max_nodes, 3), dtype=np.float32)
    pos_cb_out = np.zeros((max_nodes, 3), dtype=np.float32)
    frames_out = np.repeat(np.eye(3, dtype=np.float32)[None, :, :], max_nodes, axis=0)
    node_feats_out = np.zeros((max_nodes, 36), dtype=np.float32)
    seq_sep_out = np.zeros((max_nodes, 4), dtype=np.float32)
    node_mask = np.zeros((max_nodes,), dtype=bool)

    eye20 = np.eye(20, dtype=np.float32)
    for m, j in enumerate(selected):
        pos_ca_out[m] = CA_arr[j] - focal_ca
        pos_cb_out[m] = CB_arr[j] - focal_ca
        frames_out[m] = frames[j]
        node_mask[m] = True

        # Node features: [one_hot(20) + phys(8) + geom_8(8)] = 36 dims
        # CRITICAL: mask amino acid identity at m=0 so state potentials have zero WT bias!
        if m > 0:
            a = aa_idx[j]
            node_feats_out[m, :20] = eye20[a]
            node_feats_out[m, 20:28] = AA_PHYS_NP[a]
        node_feats_out[m, 28:36] = geom_16[j, :8]

        s_diff = j - pos_idx
        abs_d = abs(s_diff)
        seq_sep_out[m, 0] = np.sign(s_diff)
        seq_sep_out[m, 1] = 1.0 if abs_d == 1 else 0.0
        seq_sep_out[m, 2] = 1.0 if 2 <= abs_d <= 5 else 0.0
        seq_sep_out[m, 3] = np.log1p(abs_d) / 5.0

    return {
        "focal_geom": geom_16[pos_idx].copy(),   # [16]
        "pos_ca": pos_ca_out,                    # [M, 3]
        "pos_cb": pos_cb_out,                    # [M, 3]
        "rot_frames": frames_out,                # [M, 3, 3]
        "node_feats": node_feats_out,            # [M, 36]
        "seq_sep": seq_sep_out,                  # [M, 4]
        "node_mask": node_mask,                  # [M]
        "neighbor_seq_indices": np.array(selected, dtype=np.int32),
    }
