"""
Independent Physical Frustration Validation, Stability-Function Trade-Off Analysis,
and Crystallographic Quality / Calibration / Exposure Confounder Control for ThermoState.

Reproducible evaluation pipeline for Reviewer 3 Major Comment 4 (R3-M4-S1, R3-M4-S2, R3-M4-S3):
  1. Validation A (R3-M4-S1a) — Established Structure-Based Physical Frustration Indices:
     - All-atom physical mutational frustration Z-scores via PyRosetta-4 `ref2015` (Alford et al.,
       J. Chem. Theory Comput. 2017) across all 20 canonical amino-acid decoy substitutions at
       each site (`ex1/ex2` rotamer packing; both pre-repacked WT pocket and unmodified raw PDB
       pocket, plus physical folded energy excluding empirical `ref` weights).
     - Official Wolynes-lab AWSEM-MD Frustratometer (`AWSEM_2015`; Ferreiro, Hegler, Komives &
       Wolynes, PNAS 2007; Parra et al., NAR 2016; Rausch et al., Bioinformatics 2021) single-residue
       mutational frustration, pairwise contact mutational frustration, and configurational frustration.
     - Classic Miyazawa-Jernigan (1996, J. Mol. Biol. 256:623-644; AAindex3 `MIYS960101`) 20-state
       local mutational frustration across `<5.0 A` heavy-atom and `<6.5 A` C_beta contacts.
     - Post-hoc optimal NLL temperature recalibration of frozen ESM-2 3B and frozen hollow-diagonal
       ProteinMPNN (0.20 A) on Mega-Scale wild-type sequence recovery (`12,151` unique dev sites across
       `243` scaffolds; plus in-domain oracle NLL calibration, entropy-matched scaling, and symmetric
       Jensen-Shannon divergence), directly testing Reviewer 3's model-calibration hypothesis.
  2. Validation B (R3-M4-S1b) — Experimentally Characterized Stability-Function Trade-Off Loci:
     - Site-level (eliminating multi-variant pseudoreplication across `928` unique FireProt-HF sites)
       and variant-level (`1,696` FireProt-HF variants; `42` human TP53 core-domain variants across
       `194` domain residues) evaluation of evolutionarily conserved and/or functionally annotated loci
       where experimental mutation stabilizes (`ddG_exp <= 0.0 kcal/mol`) or is neutral/stabilizing
       (`ddG_exp <= +0.5 kcal/mol`) versus conserved structural loci where mutation strongly destabilizes
       the native fold (`ddG_exp > +1.0 kcal/mol`).
  3. Validation C (R3-M4-S2) — Crystallographic Quality, Calibration, & Exposure Confounder Control:
     - Cross-verified PDB/mmCIF header + RCSB GraphQL extraction of experimental method (`61` diffraction
       crystal structures vs `9` Solution NMR ensembles), exact crystallographic resolution (`0.95-2.90 A`),
       R-work (`56` crystals) and R-free (`24` crystals), within-chain normalized local crystallographic
       B-factor `Z_B` (`59` crystals with non-constant refined B-factors; uniform-zero B depositions and
       NMR ensembles strictly excluded rather than zero-imputed), and exact all-atom Shrake-Rupley relative
       solvent accessibility `r_ASA` (Tien et al., PLOS ONE 2013 normalization; monomer & holo).
     - Partial Spearman/Pearson correlations and multivariable OLS regressions (with exact Cameron-Miller
       CR1 protein-cluster-robust standard errors, `t_{G-1}` inference, 2,000-replicate protein-cluster
       bootstrap 95% CIs, VIF diagnostics, and within-protein fixed-effects `areg` specifications absorbing
       all scaffold-level confounders).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr, t as student_t

BASE_DIR = Path(os.environ.get("THERMO_BASE_DIR", Path(__file__).resolve().parent.parent))
RES_DIR = BASE_DIR / "results"
FEAT_DIR = BASE_DIR / "features"
DATA_DIR = BASE_DIR / "data" / "processed"
PDB_RCSB_DIR = BASE_DIR / "pdb" / "rcsb"
PDB_CLEAN_DIR = BASE_DIR / "pdb" / "clean_all_1toL"

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}

# Tien et al. (2013) PLOS ONE 8(11):e80635, Table 1 maximum allowed ASA [A^2]
TIEN_2013_THEORETICAL_MAX_ASA: Dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
TIEN_2013_EMPIRICAL_MAX_ASA: Dict[str, float] = {
    "A": 121.0, "R": 265.0, "N": 187.0, "D": 187.0, "C": 148.0,
    "Q": 214.0, "E": 214.0, "G": 97.0,  "H": 216.0, "I": 195.0,
    "L": 191.0, "K": 230.0, "M": 203.0, "F": 228.0, "P": 154.0,
    "S": 143.0, "T": 163.0, "W": 264.0, "Y": 255.0, "V": 165.0,
}

CRYSTAL_BUFFER_HETATMS = {
    "HOH", "DOD", "WAT", "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "PG4", "1PE",
    "P6G", "DMS", "ACT", "ACY", "FMT", "EPE", "TRS", "MES", "CIT", "MPD", "MRD",
    "TLA", "TAR", "BME", "DTT", "SUL", "NO3", "CL", "BR", "IOD", "NA", "K", "LI",
    "CS", "RB", "UNX", "UNL", "MSE", "ACE", "NME", "NH2", "IPA", "EOH", "MOH",
}

# Verbatim AAindex3 MIYS960101 (Miyazawa & Jernigan, J. Mol. Biol. 256, 623-644, 1996, Table 3; PMID:8604144)
# Lower-triangular entries in order ARNDCQEGHILKMFPSTWYV (210 entries; negative = attractive contact energy in RT)
MIYS960101_ALPHABET = "ARNDCQEGHILKMFPSTWYV"
MIYS960101_LOWER_TRI: List[List[float]] = [
    [-2.72],
    [-1.83, -1.55],
    [-1.84, -1.64, -1.68],
    [-1.70, -2.29, -1.68, -1.21],
    [-3.57, -2.57, -2.59, -2.41, -5.44],
    [-1.89, -1.80, -1.71, -1.46, -2.85, -1.54],
    [-1.51, -2.27, -1.51, -1.02, -2.27, -1.42, -0.91],
    [-2.31, -1.72, -1.74, -1.59, -3.16, -1.66, -1.22, -2.24],
    [-2.41, -2.16, -2.08, -2.32, -3.60, -1.98, -2.15, -2.15, -3.05],
    [-4.58, -3.63, -3.24, -3.17, -5.50, -3.67, -3.27, -3.78, -4.14, -6.54],
    [-4.91, -4.03, -3.74, -3.40, -5.83, -4.04, -3.59, -4.16, -4.54, -7.04, -7.37],
    [-1.31, -0.59, -1.21, -1.68, -1.95, -1.29, -1.80, -1.15, -1.35, -3.01, -3.37, -0.12],
    [-3.94, -3.12, -2.95, -2.57, -4.99, -3.30, -2.89, -3.39, -3.98, -6.02, -6.41, -2.48, -5.46],
    [-4.81, -3.98, -3.75, -3.48, -5.80, -4.10, -3.56, -4.13, -4.77, -6.84, -7.28, -3.36, -6.56, -7.26],
    [-2.03, -1.70, -1.53, -1.33, -3.07, -1.73, -1.26, -1.87, -2.25, -3.76, -4.20, -0.97, -3.45, -4.25, -1.75],
    [-2.01, -1.62, -1.58, -1.63, -2.86, -1.49, -1.48, -1.82, -2.11, -3.52, -3.92, -1.05, -3.03, -4.02, -1.57, -1.67],
    [-2.32, -1.90, -1.88, -1.80, -3.11, -1.90, -1.74, -2.08, -2.42, -4.03, -4.34, -1.31, -3.51, -4.28, -1.90, -1.96, -2.12],
    [-3.82, -3.41, -3.07, -2.84, -4.95, -3.11, -2.99, -3.42, -3.98, -5.78, -6.14, -2.69, -5.55, -6.16, -3.73, -2.99, -3.22, -5.06],
    [-3.36, -3.16, -2.76, -2.76, -4.16, -2.97, -2.79, -3.01, -3.52, -5.25, -5.67, -2.60, -4.91, -5.66, -3.19, -2.78, -3.01, -4.66, -4.17],
    [-4.04, -3.07, -2.83, -2.48, -4.96, -3.07, -2.67, -3.38, -3.58, -6.05, -6.48, -2.49, -5.32, -6.29, -3.32, -3.05, -3.46, -5.18, -4.62, -5.52],
]

# Verbatim Wolynes-lab AWSEM-MD(2015) Frustratometer gamma parameters (1,260 values:
# Burial [3 x 20], Direct [20 x 20], Protein-mediated [20 x 20], Water-mediated [20 x 20])
AWSEM_2015_ALPHABET = "ARNDCQEGHILKMFPSTWYV"
AWSEM_2015_CHARGES = np.array([0, 1, 0, -1, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
AWSEM_2015_GAMMA_ARRAY: List[float] = [
    0.839477, 0.937289, 0.957784, 0.975863, 0.674794, 0.956183, 0.966898, 0.937239, 0.921287, 0.777337,
    0.784304, 0.983039, 0.815739, 0.809499, 0.965914, 0.943312, 0.924437, 0.853591, 0.834249, 0.766891,
    0.877743, 0.832808, 0.787425, 0.752419, 0.942934, 0.791729, 0.777267, 0.809261, 0.852423, 0.924703,
    0.936113, 0.747093, 0.915572, 0.937816, 0.762021, 0.79487, 0.819165, 0.905143, 0.919286, 0.9292,
    0.574228, 0.128733, 0.247626, 0.203863, 0.657798, 0.2371, 0.159117, 0.342555, 0.127282, 0.545743,
    0.459918, 0.00137667, 0.458737, 0.333302, 0.252445, 0.38093, 0.402452, 0.341284, 0.344424, 0.548487,
    0.72008, -0.27029, -0.25968, -0.40222, 0.62053, -0.24469, -0.34851, -0.11391, -0.12511, 1.0,
    1.0, -0.45156, 0.50732, 0.56857, -0.53459, -0.20625, 0.08004, 0.39663, 0.11183, 0.91795,
    -0.27029, -0.64172, -0.28113, 0.40922, -0.40038, -0.20918, -0.03378, -0.32864, -0.53414, -0.13629,
    -0.25104, -0.95588, -0.01696, -0.17514, -0.82493, -0.33109, -0.23446, -0.29973, 0.14087, -0.1696,
    -0.25968, -0.28113, 0.16403, 0.02484, -0.09217, -0.19376, -0.56236, -0.14493, -0.0691, -0.72436,
    -0.57835, -0.45476, -0.595, -0.52234, -0.694, -0.02171, -0.31412, -0.3731, -0.2746, -0.59115,
    -0.40222, 0.40922, 0.02484, -0.57284, -0.3696, -0.3936, -0.84744, -0.30437, -0.08457, -0.72113,
    -0.78262, 0.10559, -0.57866, -0.76253, -0.81675, -0.03443, -0.21979, -0.73946, -0.78187, -0.73631,
    0.62053, -0.40038, -0.09217, -0.3696, 0.97765, -0.43436, -0.35792, 0.43392, 0.6941, 0.70292,
    0.97765, -0.57523, 0.29784, 0.85108, 0.08583, 0.47182, -0.17514, 0.10047, 0.86535, 0.95044,
    -0.24469, -0.20918, -0.19376, -0.3936, -0.43436, -0.28707, -0.49166, -0.36915, -0.7175, -0.43182,
    -0.29462, -0.49136, -0.33239, -0.34518, -0.59608, -0.34194, -0.03212, -0.55603, -0.20566, -0.27501,
    -0.34851, -0.03378, -0.56236, -0.84744, -0.35792, -0.49166, -0.85794, -0.54838, -0.50342, -0.49386,
    -0.55673, 0.13018, -0.7682, -0.74976, -0.7771, -0.30794, 0.04786, -0.45995, -0.31565, -0.38175,
    -0.11391, -0.32864, -0.14493, -0.30437, 0.43392, -0.36915, -0.54838, 0.37036, -0.42355, 0.0371,
    -0.21921, -0.4828, 0.13361, -0.05223, -0.41565, 0.0233, -0.13835, 0.03861, 0.1491, -0.11307,
    -0.12511, -0.53414, -0.0691, -0.08457, 0.6941, -0.7175, -0.50342, -0.42355, -0.15836, -0.29507,
    0.0825, -0.5531, 0.19609, 0.36832, -0.60334, -0.02873, -0.09281, -0.01218, 0.26084, 0.15548,
    1.0, -0.13629, -0.72436, -0.72113, 0.70292, -0.43182, -0.49386, 0.0371, -0.29507, 0.97765,
    0.97765, -0.71005, 0.74411, 0.87776, -0.43051, -0.43115, -0.02432, 0.81944, 0.89623, 0.97765,
    1.0, -0.25104, -0.57835, -0.78262, 0.97765, -0.29462, -0.55673, -0.21921, 0.0825, 0.97765,
    0.97765, -0.66247, 0.85247, 0.79269, -0.54303, -0.34118, 0.01057, 0.97765, 0.69317, 0.97765,
    -0.45156, -0.95588, -0.45476, 0.10559, -0.57523, -0.49136, 0.13018, -0.4828, -0.5531, -0.71005,
    -0.66247, -0.9679, -0.70482, -0.66343, -1.0, -0.62154, -0.54786, -0.39795, -0.18036, -0.61803,
    0.50732, -0.01696, -0.595, -0.57866, 0.29784, -0.33239, -0.7682, 0.13361, 0.19609, 0.74411,
    0.85247, -0.70482, 0.51748, 0.68871, -0.49677, -0.33441, -0.09307, 0.11672, 0.635, 0.62808,
    0.56857, -0.17514, -0.52234, -0.76253, 0.85108, -0.34518, -0.74976, -0.05223, 0.36832, 0.87776,
    0.79269, -0.66343, 0.68871, 0.97765, -0.21792, -0.26722, -0.15505, 0.66996, 0.61528, 0.78365,
    -0.53459, -0.82493, -0.694, -0.81675, 0.08583, -0.59608, -0.7771, -0.41565, -0.60334, -0.43051,
    -0.54303, -1.0, -0.49677, -0.21792, -0.50719, -0.56169, -0.47021, 0.01161, 0.05892, -0.32755,
    -0.20625, -0.33109, -0.02171, -0.03443, 0.47182, -0.34194, -0.30794, 0.0233, -0.02873, -4.3115e-01,
    -0.34118, -0.62154, -0.33441, -0.26722, -0.56169, -0.10439, -0.09587, -0.32055, -0.29943, -0.24936,
    0.08004, -0.23446, -0.31412, -0.21979, -0.17514, -0.03212, 0.04786, -0.13835, -0.09281, -0.02432,
    0.01057, -0.54786, -0.09307, -0.15505, -0.47021, -0.09587, 0.16054, -0.43765, -0.2237, 0.18128,
    0.39663, -0.29973, -0.3731, -0.73946, 0.10047, -0.55603, -0.45995, 0.03861, -0.01218, 0.81944,
    0.97765, -0.39795, 0.11672, 0.66996, 0.01161, -0.32055, -0.43765, 0.07486, 0.21218, 0.51734,
    0.11183, 0.14087, -0.2746, -0.78187, 0.86535, -0.20566, -0.31565, 0.1491, 0.26084, 0.89623,
    0.69317, -0.18036, 0.635, 0.61528, 0.05892, -0.29943, -0.2237, 0.21218, 0.54587, 0.61731,
    0.91795, -0.1696, -0.59115, -0.73631, 0.95044, -0.27501, -0.38175, -0.11307, 0.15548, 0.97765,
    0.97765, -0.61803, 0.62808, 0.78365, -0.32755, -0.24936, 0.18128, 0.51734, 0.61731, 0.97765,
    0.09168, 0.04172, 0.00931, 0.00036, 0.26783, -0.02057, 0.02101, 0.04674, 0.02595, 0.12023,
    0.0957, 0.02313, 0.15822, 0.31208, -0.00205, -0.00069, 0.05192, 0.08883, 0.18832, 0.32605,
    0.04172, -0.04869, -0.05079, 0.02325, 0.42805, -0.03706, -0.03115, -0.00622, -0.0564, -0.03572,
    -0.07229, -0.08426, -0.1634, -0.13308, 0.01419, 0.01089, -0.01449, -0.20227, 0.1462, 0.01291,
    0.00931, -0.05079, -0.03299, -0.00743, 0.16216, -0.02015, -0.03036, 0.00794, 0.00489, -0.22039,
    -0.13181, -0.05056, -0.09872, -0.11238, -0.00625, 7e-05, -0.02141, 0.0805, 0.13627, -0.10581,
    0.00036, 0.02325, -0.00743, 0.00461, -0.23788, -0.03122, -0.04083, -0.0221, 0.005, -0.18409,
    -0.19722, -0.02541, -0.18331, -0.19372, -0.02007, -0.004, -0.00634, -0.12595, 0.04922, -0.14811,
    0.26783, 0.42805, 0.16216, -0.23788, 0.38611, 0.16404, 0.15268, 0.38917, 0.02643, 0.32574,
    0.31063, -0.01157, 0.73057, 0.88146, 0.39347, 0.52128, 0.33504, 0.58496, 0.51531, 0.62084,
    -0.02057, -0.03706, -0.02015, -0.03122, 0.16404, 0.03029, -0.03565, 0.01126, 0.03821, -0.09131,
    -0.13304, -0.06926, -0.12827, 0.04265, 0.01203, -0.01623, -0.03444, -0.05508, -0.09834, 0.09008,
    0.02101, -0.03115, -0.03036, -0.04083, 0.15268, -0.03565, -0.04226, -0.01285, -0.04891, -0.10557,
    -0.25627, -0.03084, -0.23276, -0.15693, -0.02257, -0.01138, -0.00866, 0.00273, -0.04156, -0.12008,
    0.04674, -0.00622, 0.00794, -0.0221, 0.38917, 0.01126, -0.01285, 0.08672, -0.02869, -0.05236,
    -0.05367, -0.03122, 0.21474, -0.08094, 0.06179, 0.03004, 0.01617, -0.03213, 0.07927, 0.05467,
    0.02595, -0.0564, 0.00489, 0.005, 0.02643, 0.03821, -0.04891, -0.02869, 0.1126, -0.00369,
    -0.00163, -0.10221, 0.08697, 0.38729, 0.03257, 0.0507, 0.022, 0.48095, 0.34534, 0.02981,
    0.12023, -0.03572, -0.22039, -0.18409, 0.32574, -0.09131, -0.10557, -0.05236, -0.00369, 1.0,
    1.0, -0.09048, 0.72131, 0.93015, -0.18864, 0.01804, 0.10788, 0.34258, 0.22988, 0.68971,
    0.0957, -0.07229, -0.13181, -0.19722, 0.31063, -0.13304, -0.25627, -0.05367, -0.00163, 1.0,
    1.0, -0.07158, 0.74094, 0.69849, -0.15156, -0.13211, 0.12924, 0.38452, 0.34923, 0.63974,
    0.02313, -0.08426, -0.05056, -0.02541, -0.01157, -0.06926, -0.03084, -0.03122, -0.10221, -0.09048,
    -0.07158, -0.0565, -0.14329, -0.16603, -0.02564, -0.03336, -0.0325, -0.20581, -0.28954, -0.13343,
    0.15822, -0.1634, -0.09872, -0.18331, 0.73057, -0.12827, -0.23276, 0.21474, 0.08697, 0.72131,
    0.74094, -0.14329, 0.32095, 0.71604, 0.01398, 0.07114, 0.05906, 0.50299, 0.27452, 0.40293,
    0.31208, -0.13308, -0.11238, -0.19372, 0.88146, 0.04265, -0.15693, -0.08094, 0.38729, 0.93015,
    0.69849, -0.16603, 0.71604, 1.0, -0.20807, 0.00999, 0.12129, 0.65582, 0.27499, 0.82719,
    -0.00205, 0.01419, -0.00625, -0.02007, 0.39347, 0.01203, -0.02257, 0.06179, 0.03257, -0.18864,
    -0.15156, -0.02564, 0.01398, -0.20807, -0.00838, -0.00118, -0.01429, 0.47054, -0.0746, -0.1019,
    -0.00069, 0.01089, 7e-05, -0.004, 0.52128, -0.01623, -0.01138, 0.03004, 0.0507, 0.01804,
    -0.13211, -0.03336, 0.07114, 0.00999, -0.00118, 0.02469, -0.01105, 0.10647, -0.03315, -0.00259,
    0.05192, -0.01449, -0.02141, -0.00634, 0.33504, -0.03444, -0.00866, 0.01617, 0.022, 0.10788,
    0.12924, -0.0325, 0.05906, 0.12129, -0.01429, -0.01105, -0.01447, 0.12667, -0.05899, -0.10044,
    0.08883, -0.20227, 0.0805, -0.12595, 0.58496, -0.05508, 0.00273, -0.03213, 0.48095, 0.34258,
    0.38452, -0.20581, 0.50299, 0.65582, 0.47054, 0.10647, 0.12667, 0.42645, 0.15157, 0.43719,
    0.18832, 0.1462, 0.13627, 0.04922, 0.51531, -0.09834, -0.04156, 0.07927, 0.34534, 0.22988,
    0.34923, -0.28954, 0.27452, 0.27499, -0.0746, -0.03315, -0.05899, 0.15157, 0.2109, 0.59308,
    0.32605, 0.01291, -0.10581, -0.14811, 0.62084, 0.09008, -0.12008, 0.05467, 0.02981, 0.68971,
    0.63974, -0.13343, 0.40293, 0.82719, -0.1019, -0.00259, -0.10044, 0.43719, 0.59308, 0.73327,
    0.01971, -0.00265, -0.00416, -0.06961, 0.28627, -0.12221, -0.08538, -0.04455, -0.16184, 0.21363,
    0.26278, 0.07795, 0.05856, 0.30876, -0.00099, 0.03733, 0.02963, -0.08093, 0.13976, 0.25316,
    -0.00265, 0.62133, 0.63629, 1.0, 0.45705, 0.43106, 0.97413, 0.31941, 0.32466, 0.07138,
    -0.04424, 0.46701, 0.13845, -0.11221, 0.43081, 0.31717, 0.35008, -0.05277, -0.46995, 0.11317,
    -0.00416, 0.63629, 0.58397, 0.27845, 0.16908, 0.3881, 0.27099, 0.0976, 0.1276, 0.24435,
    0.18526, 0.44123, -0.09956, 0.10395, 0.56738, 0.30513, 0.29989, -0.30401, -0.4461, -0.00081,
    -0.06961, 1.0, 0.27845, 0.22901, 0.52074, 0.30599, 0.19971, 0.2486, 0.61427, 0.26583,
    0.24256, 0.83757, -0.01554, 0.0032, 0.47514, 0.08583, 0.17689, -0.13552, -0.42531, 0.17517,
    0.28627, 0.45705, 0.16908, 0.52074, 0.63835, 0.65605, -0.1467, -0.0826, -0.0399, 0.90614,
    0.25002, 0.2981, -0.5182, 0.76621, 0.02427, 0.15151, -0.10703, 1.0, 0.42311, 0.00167,
    -0.12221, 0.43106, 0.3881, 0.30599, 0.65605, 0.32206, 0.59396, 0.11363, 0.57454, 0.10601,
    0.02398, 0.44387, -0.07137, -0.07603, 0.46469, 0.3304, 0.36691, -0.26826, -0.691, -0.02081,
    -0.08538, 0.97413, 0.27099, 0.19971, -0.1467, 0.59396, 0.38492, 0.09418, 0.39851, 0.22422,
    0.13249, 1.0, 0.22423, -0.07425, 0.47513, 0.17862, 0.14485, -0.29366, -0.47184, 0.14413,
    -0.04455, 0.31941, 0.0976, 0.2486, -0.0826, 0.11363, 0.09418, -0.07866, 0.28506, 0.16505,
    0.17486, 0.2708, 0.05113, 0.32009, 0.36564, 0.14266, 0.18392, 0.12688, 0.00108, 0.19745,
    -0.16184, 0.32466, 0.1276, 0.61427, -0.0399, 0.57454, 0.39851, 0.28506, 0.76384, 0.37434,
    -0.00163, 0.63247, -0.11858, -0.11165, 0.52936, 0.13439, 0.41306, -0.29164, -0.28368, 0.03383,
    0.21363, 0.07138, 0.24435, 0.26583, 0.90614, 0.10601, 0.22422, 0.16505, 0.37434, 1.0,
    0.3817, 0.20014, 0.73786, 0.34815, 0.26721, 0.30641, 0.24452, 0.36712, 0.3688, 0.77012,
    0.26278, -0.04424, 0.18526, 0.24256, 0.25002, 0.02398, 0.13249, 0.17486, -0.00163, 0.3817,
    0.36602, 0.06835, 0.27221, 0.25339, 0.11224, 0.29302, 0.25816, 0.7551, 0.31774, 0.42603,
    0.07795, 0.46701, 0.44123, 0.83757, 0.2981, 0.44387, 1.0, 0.2708, 0.63247, 0.20014,
    0.06835, 0.41892, 0.05839, -0.2643, 0.54741, 0.33327, 0.4673, -0.62141, -0.57989, 0.03403,
    0.05856, 0.13845, -0.09956, -0.01554, -0.5182, -0.07137, 0.22423, 0.05113, -0.11858, 0.73786,
    0.27221, 0.05839, -1.0, 0.30385, 0.12774, -0.03057, 0.22068, -0.85004, -0.13545, 0.62437,
    0.30876, -0.11221, 0.10395, 0.0032, 0.76621, -0.07603, -0.07425, 0.32009, -0.11165, 0.34815,
    0.25339, -0.2643, 0.30385, 0.52044, 0.25628, 0.13243, 0.15776, 0.53726, -0.10814, 0.1998,
    -0.00099, 0.43081, 0.56738, 0.47514, 0.02427, 0.46469, 0.47513, 0.36564, 0.52936, 0.26721,
    0.11224, 0.54741, 0.12774, 0.25628, 0.33271, 0.51953, 0.0721, -0.5602, -0.34442, 0.20677,
    0.03733, 0.31717, 0.30513, 0.08583, 0.15151, 0.3304, 0.17862, 0.14266, 0.13439, 0.30641,
    0.29302, 0.33327, -0.03057, 0.13243, 0.51953, 0.22964, 0.18616, 0.04839, -0.08735, 0.10424,
    0.02963, 0.35008, 0.29989, 0.17689, -0.10703, 0.36691, 0.14485, 0.18392, 0.41306, 0.24452,
    0.25816, 0.4673, 0.22068, 0.15776, 0.0721, 0.18616, 0.37492, -0.12819, -0.36672, 0.1948,
    -0.08093, -0.05277, -0.30401, -0.13552, 1.0, -0.26826, -0.29366, 0.12688, -0.29164, 0.36712,
    0.7551, -0.62141, -0.85004, 0.53726, -0.5602, 0.04839, -0.12819, -1.0, -0.94841, 1.0,
    0.13976, -0.46995, -0.4461, -0.42531, 0.42311, -0.691, -0.47184, 0.00108, -0.28368, 0.3688,
    0.31774, -0.57989, -0.13545, -0.10814, -0.34442, -0.08735, -0.36672, -0.94841, -0.44608, 0.37531,
    0.25316, 0.11317, -0.00081, 0.17517, 0.00167, -0.02081, 0.14413, 0.19745, 0.03383, 0.77012,
    0.42603, 0.03403, 0.62437, 0.1998, 0.20677, 0.10424, 0.1948, 1.0, 0.37531, 0.86844,
]


def _clean_json(obj: Any) -> Any:
    """Recursively sanitize NumPy scalars/arrays and non-finite values for strict RFC-8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_clean_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def build_mj96_matrix_alphabet20() -> np.ndarray:
    """Construct symmetric 20x20 Miyazawa-Jernigan (1996) MIYS960101 matrix in ACDEFGHIKLMNPQRSTVWY order."""
    assert len(MIYS960101_LOWER_TRI) == 20
    mat_raw = np.zeros((20, 20), dtype=np.float64)
    for r_i, row_vals in enumerate(MIYS960101_LOWER_TRI):
        assert len(row_vals) == r_i + 1
        for c_i, val in enumerate(row_vals):
            mat_raw[r_i, c_i] = val
            mat_raw[c_i, r_i] = val
    perm = [MIYS960101_ALPHABET.index(aa) for aa in AA_ALPHABET]
    mat = mat_raw[np.ix_(perm, perm)]
    assert np.allclose(mat, mat.T, atol=1e-12)
    assert math.isclose(mat[AA_TO_IDX["A"], AA_TO_IDX["A"]], -2.72, abs_tol=1e-9)
    assert math.isclose(mat[AA_TO_IDX["C"], AA_TO_IDX["C"]], -5.44, abs_tol=1e-9)
    assert math.isclose(mat[AA_TO_IDX["L"], AA_TO_IDX["L"]], -7.37, abs_tol=1e-9)
    assert math.isclose(mat[AA_TO_IDX["K"], AA_TO_IDX["K"]], -0.12, abs_tol=1e-9)
    assert math.isclose(mat[AA_TO_IDX["V"], AA_TO_IDX["V"]], -5.52, abs_tol=1e-9)
    return mat


def verify_awsem_parameters() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Verify segment shapes and matrix symmetry of embedded Wolynes-lab AWSEM_2015 gamma array."""
    g = np.array(AWSEM_2015_GAMMA_ARRAY, dtype=np.float64)
    assert g.size == 1260
    burial_g = g[:60].reshape(3, 20).T          # (20, 3) in AWSEM_2015_ALPHABET order
    direct_g = g[60:460].reshape(20, 20)        # (20, 20)
    protein_g = g[460:860].reshape(20, 20)      # (20, 20)
    water_g = g[860:1260].reshape(20, 20)       # (20, 20)
    assert np.allclose(direct_g, direct_g.T, atol=1e-12)
    assert np.allclose(protein_g, protein_g.T, atol=1e-12)
    assert np.allclose(water_g, water_g.T, atol=1e-12)
    return burial_g, direct_g, protein_g, water_g


def compute_virtual_cb(N: np.ndarray, CA: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Idealized tetrahedral C_beta coordinates from backbone N, CA, C."""
    b = CA - N
    c = C - CA
    a = np.cross(b, c)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA


# ==============================================================================
# PyRosetta-4 `ref2015` All-Atom Physical Mutational Frustration Subprocess Mode
# ==============================================================================

_PYROSETTA_SFXN = None


def _init_pyrosetta_worker() -> None:
    global _PYROSETTA_SFXN
    import pyrosetta
    pyrosetta.init(
        "-mute all -ex1 -ex2 -use_input_sc false -flip_HNQ false -no_optH true "
        "-detect_disulf false -constant_seed true -jran 2027"
    )
    _PYROSETTA_SFXN = pyrosetta.create_score_function("ref2015")


def _score_one_protein_pyrosetta(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate all-atom `ref2015` 20-amino-acid decoy energy spectra at every target site of a protein:
      1. `repackenv`: First repack all wild-type sidechains once on the fixed backbone to relieve any
         raw crystallographic/NMR steric clashes uniformly, then for each focal site `i` and EVERY
         candidate amino acid `a in ACDEFGHIKLMNPQRSTVWY` (including `a == wt_aa`), repack focal site `i`
         over the identical Dunbrack `ex1/ex2` rotamer library with neighbor sidechains fixed.
      2. `rawenv`: Perform the identical 20-state focal rotamer scan directly against the unmodified
         experimental neighbor heavy-atom coordinates.
      3. Record both total `ref2015` folding score and pure physical interaction score (`ref2015 - ref`,
         subtracting Rosetta's empirical unfolded amino-acid reference term `ref`).
    """
    global _PYROSETTA_SFXN
    import pyrosetta

    sfxn = _PYROSETTA_SFXN
    tf_cls = pyrosetta.rosetta.core.pack.task.TaskFactory
    pack_rotamers = pyrosetta.rosetta.core.pack.pack_rotamers
    aa_from_1 = pyrosetta.rosetta.core.chemical.aa_from_oneletter_code
    ref_st = pyrosetta.rosetta.core.scoring.ref

    prot_id = job["prot_id"]
    pdb_path = job["clean_pdb_path"]
    seq_expected = job["seq"]
    positions = job["positions"]  # 0-indexed into seq_expected

    pose_raw = pyrosetta.pose_from_file(pdb_path)
    assert pose_raw.total_residue() == len(seq_expected), (
        f"PyRosetta length mismatch on {prot_id}: {pose_raw.total_residue()} vs {len(seq_expected)}"
    )
    pose_seq = "".join(pose_raw.residue(r).name1() for r in range(1, pose_raw.total_residue() + 1))
    assert pose_seq == seq_expected, f"PyRosetta sequence mismatch on {prot_id}"
    sfxn(pose_raw)

    # Pre-repacked wild-type pocket reference pose
    pose_repack = pose_raw.clone()
    task_wt = tf_cls.create_packer_task(pose_repack)
    task_wt.initialize_from_command_line()
    task_wt.restrict_to_repacking()
    pack_rotamers(pose_repack, sfxn, task_wt)
    sfxn(pose_repack)

    L = pose_raw.total_residue()
    n_sites = len(positions)
    e_repack_tot = np.zeros((n_sites, 20), dtype=np.float64)
    e_repack_noref = np.zeros((n_sites, 20), dtype=np.float64)
    e_raw_tot = np.zeros((n_sites, 20), dtype=np.float64)
    e_raw_noref = np.zeros((n_sites, 20), dtype=np.float64)

    for s_idx, pos0 in enumerate(positions):
        res_num = int(pos0) + 1
        for aa_i, aa_ch in enumerate(AA_ALPHABET):
            aa_enum_int = int(aa_from_1(aa_ch))

            # (a) Pre-repacked neighbor environment
            w1 = pose_repack.clone()
            t1 = tf_cls.create_packer_task(w1)
            t1.initialize_from_command_line()
            for r in range(1, L + 1):
                if r == res_num:
                    keep = pyrosetta.rosetta.utility.vector1_bool(20)
                    for k in range(1, 21):
                        keep[k] = False
                    keep[aa_enum_int] = True
                    t1.nonconst_residue_task(r).restrict_absent_canonical_aas(keep)
                else:
                    t1.nonconst_residue_task(r).prevent_repacking()
            pack_rotamers(w1, sfxn, t1)
            tot1 = float(sfxn(w1))
            ref1 = float(w1.energies().total_energies()[ref_st])
            e_repack_tot[s_idx, aa_i] = tot1
            e_repack_noref[s_idx, aa_i] = tot1 - ref1

            # (b) Unmodified experimental neighbor environment
            w2 = pose_raw.clone()
            t2 = tf_cls.create_packer_task(w2)
            t2.initialize_from_command_line()
            for r in range(1, L + 1):
                if r == res_num:
                    keep = pyrosetta.rosetta.utility.vector1_bool(20)
                    for k in range(1, 21):
                        keep[k] = False
                    keep[aa_enum_int] = True
                    t2.nonconst_residue_task(r).restrict_absent_canonical_aas(keep)
                else:
                    t2.nonconst_residue_task(r).prevent_repacking()
            pack_rotamers(w2, sfxn, t2)
            tot2 = float(sfxn(w2))
            ref2 = float(w2.energies().total_energies()[ref_st])
            e_raw_tot[s_idx, aa_i] = tot2
            e_raw_noref[s_idx, aa_i] = tot2 - ref2

    return {
        "prot_id": prot_id,
        "positions": np.array(positions, dtype=np.int32),
        "e_repack_tot": e_repack_tot,
        "e_repack_noref": e_repack_noref,
        "e_raw_tot": e_raw_tot,
        "e_raw_noref": e_raw_noref,
    }


def run_pyrosetta_worker_cli(jobs_json: Path, out_npz: Path, n_workers: int) -> None:
    jobs = json.loads(jobs_json.read_text())
    results: Dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_pyrosetta_worker
    ) as ex:
        futs = [ex.submit(_score_one_protein_pyrosetta, jb) for jb in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            pid = res["prot_id"]
            results[f"{pid}__positions"] = res["positions"]
            results[f"{pid}__e_repack_tot"] = res["e_repack_tot"]
            results[f"{pid}__e_repack_noref"] = res["e_repack_noref"]
            results[f"{pid}__e_raw_tot"] = res["e_raw_tot"]
            results[f"{pid}__e_raw_noref"] = res["e_raw_noref"]
    np.savez_compressed(out_npz, **results)


# ==============================================================================
# Structure, Quality, SASA, AWSEM Frustratometer, and MJ96 Extraction
# ==============================================================================

RCSB_QUALITY_GRAPHQL = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    exptl { method }
    rcsb_entry_info {
      experimental_method
      resolution_combined
    }
    refine {
      ls_R_factor_R_free
      ls_R_factor_R_work
      ls_R_factor_obs
      ls_d_res_high
    }
  }
}
"""


def fetch_rcsb_quality_metadata(pdb_ids: Sequence[str], res_dir: Path = RES_DIR) -> Dict[str, Dict[str, Any]]:
    uniq = sorted({p.strip().upper()[:4] for p in pdb_ids})
    out: Dict[str, Dict[str, Any]] = {}
    try:
        payload = json.dumps({"query": RCSB_QUALITY_GRAPHQL, "variables": {"ids": uniq}}).encode("utf-8")
        req = urllib.request.Request(
            "https://data.rcsb.org/graphql",
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "ThermoState-R3M4-Audit/1.0"},
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        for ent in (raw.get("data") or {}).get("entries") or []:
            if ent and ent.get("rcsb_id"):
                out[ent["rcsb_id"].upper()] = ent
    except Exception as exc:
        print(f"[WARN] RCSB GraphQL query unavailable ({exc}); checking cached JSON metadata and local PDB/mmCIF headers.")
        r2_p = res_dir / "r2_length_oligomer_stratification.json"
        if r2_p.exists():
            try:
                r2_raw = json.loads(r2_p.read_text())
                for recs in (r2_raw.get("per_protein_manifest") or {}).values():
                    if not isinstance(recs, list):
                        continue
                    for rec in recs:
                        pid = str(rec.get("pdb_id") or "").upper()[:4]
                        meth = str(rec.get("experimental_method") or "").strip()
                        if pid and pid in uniq and meth:
                            out.setdefault(pid, {"rcsb_id": pid, "exptl": [{"method": meth}]})
            except Exception:
                pass
        r3_p = res_dir / "r3_frustration_physical_validation.json"
        if r3_p.exists():
            try:
                r3_raw = json.loads(r3_p.read_text())
                nmr_ids = (
                    (r3_raw.get("metadata") or {})
                    .get("structural_provenance_notes", {})
                    .get("fireprot_hf_nmr_prot_ids")
                    or []
                )
                for prot_id in nmr_ids:
                    pid = str(prot_id)[:4].upper()
                    if pid in uniq:
                        out.setdefault(pid, {"rcsb_id": pid, "exptl": [{"method": "SOLUTION NMR"}]})
            except Exception:
                pass
    return out


def _write_clean_1toL_single_chain_pdb(src_pdb: Path, requested_chain: str, out_pdb: Path) -> str:
    """Extract target chain heavy atoms and renumber standard (+ MSE->MET) resolved residues 1..L."""
    from Bio.PDB import PDBParser
    from Bio.SeqUtils import seq1

    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("wt", str(src_pdb))
    model = next(struct.get_models())
    target_chain = None
    if requested_chain in model:
        target_chain = model[requested_chain]
    else:
        for ch in model:
            if ch.id.upper() == requested_chain.upper():
                target_chain = ch
                break
        if target_chain is None:
            target_chain = list(model.get_chains())[0]

    lines, seq_chars = [], []
    atom_serial, res_num = 1, 0
    for res in target_chain:
        hetflag, rname = res.id[0], res.resname.strip().upper()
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


def parse_pdb_or_cif_quality_headers(pdb_id: str, rcsb_dir: Path) -> Dict[str, Any]:
    """Parse experimental method, resolution [A], R-free, and R-work from local PDB + mmCIF headers."""
    pdb_path = rcsb_dir / f"{pdb_id}.pdb"
    cif_path = rcsb_dir / f"{pdb_id}.cif"
    txt = pdb_path.read_text(errors="ignore") if pdb_path.exists() else ""

    m_exp = re.search(r"^EXPDTA\s+(.*)$", txt, re.M)
    exp_method = m_exp.group(1).strip() if m_exp else None

    m_res = re.search(r"^REMARK\s+2\s+RESOLUTION\.\s+([0-9]+(?:\.[0-9]+)?)\s+ANGSTROMS", txt, re.M)
    resolution = float(m_res.group(1)) if m_res else None

    m_rf = re.search(r"^REMARK\s+3\s+FREE R VALUE(?:\s*\(NO CUTOFF\))?\s*:\s*([0-9]+\.[0-9]+)", txt, re.M)
    r_free = float(m_rf.group(1)) if m_rf else None

    m_rw = re.search(
        r"^REMARK\s+3\s+R VALUE\s*(?:\(WORKING SET\)|\(WORKING \+ TEST SET\)|\(NO CUTOFF\)|\(WORKING SET, NO CUTOFF\))?\s*:\s*([0-9]+\.[0-9]+)",
        txt,
        re.M,
    )
    r_work = float(m_rw.group(1)) if m_rw else None

    # Fallback to local mmCIF if PDB lacks REMARK headers (e.g., 1HK0 converted from 1HK0.cif)
    if cif_path.exists() and (exp_method is None or resolution is None):
        cif_txt = cif_path.read_text(errors="ignore")
        if exp_method is None:
            mc = re.search(r"_exptl\.method\s+['\"]([^'\"]+)['\"]", cif_txt)
            if mc:
                exp_method = mc.group(1).strip()
        if resolution is None:
            mr = re.search(r"_refine\.ls_d_res_high\s+([0-9]+\.[0-9]+)", cif_txt)
            if mr:
                resolution = float(mr.group(1))
        if r_free is None:
            mrf = re.search(r"_refine\.ls_R_factor_R_free\s+([0-9]+\.[0-9]+)", cif_txt)
            if mrf:
                r_free = float(mrf.group(1))
        if r_work is None:
            mrw = re.search(r"_refine\.ls_R_factor_R_work\s+([0-9]+\.[0-9]+)", cif_txt)
            if mrw:
                r_work = float(mrw.group(1))

    return {
        "header_method": exp_method,
        "header_resolution": resolution,
        "header_r_free": r_free,
        "header_r_work": r_work,
    }


def compute_awsem_frustration_for_protein(
    seq_str: str,
    cb_coords: np.ndarray,
    ca_coords: np.ndarray,
    burial_g: np.ndarray,
    direct_g: np.ndarray,
    protein_g: np.ndarray,
    water_g: np.ndarray,
    k_elec_kcal: float = 4.15,
    n_config_decoys: int = 20000,
    seed: int = 2027,
) -> Dict[str, np.ndarray]:
    """
    Exact analytical + seeded-configurational Wolynes-lab AWSEM-MD (`AWSEM_2015`) Frustratometer:
      - `F_awsem_singleres_seqw` / `Z_frust_awsem_singleres_seqw`: Frustratometer 2 server convention
        (sequence amino-acid composition decoy prior; F = (<E_decoy> - E_native)/SD, Z_frust = -F).
      - `F_awsem_singleres_unif20` / `Z_frust_awsem_singleres_unif20`: Uniform 20-AA decoy prior.
      - `F_awsem_pair_mut_site` / `Z_frust_awsem_pair_mut_site`: Mean pairwise contact mutational
        frustration across all native contacts (`|i - j| >= 2`, `r_ij <= 9.5 A`) incident to residue `i`,
        plus fraction of highly frustrated pairwise mutational contacts (`F_ij < -1.0`) within 5 A.
      - `F_awsem_config_site` / `Z_frust_awsem_config_site`: Mean configurational frustration across
        all native contacts incident to residue `i` (20,000 seeded configurational decoys), plus
        fraction of highly frustrated configurational contacts (`F_ij < -1.0`) within 5 A.
    """
    L = len(seq_str)
    dm = np.linalg.norm(cb_coords[:, None, :] - cb_coords[None, :, :], axis=-1)
    dm_ca = np.linalg.norm(ca_coords[:, None, :] - ca_coords[None, :, :], axis=-1)
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])

    k_contact = 4.184
    k_elec = k_elec_kcal * 4.184
    mask_rho = sep >= 2
    mask_contact = (sep >= 2) & (dm <= 9.5)
    mask_elec = sep >= 1

    rho_mat = 0.25 * (1.0 + np.tanh(5.0 * (dm - 4.5))) * (1.0 + np.tanh(5.0 * (6.5 - dm))) * mask_rho
    rho_r = rho_mat.sum(axis=1)
    sigma_water = 0.25 * (1.0 - np.tanh(7.0 * (rho_r[None, :] - 2.6))) * (1.0 - np.tanh(7.0 * (rho_r[:, None] - 2.6)))
    sigma_prot = 1.0 - sigma_water
    theta = 0.25 * (1.0 + np.tanh(5.0 * (dm - 4.5))) * (1.0 + np.tanh(5.0 * (6.5 - dm)))
    thetaII = 0.25 * (1.0 + np.tanh(5.0 * (dm - 6.5))) * (1.0 + np.tanh(5.0 * (9.5 - dm)))
    ro_min = np.array([[0.0, 3.0, 6.0]])
    ro_max = np.array([[3.0, 6.0, 9.0]])
    burial_ind = np.tanh(4.0 * (rho_r[:, None] - ro_min)) + np.tanh(4.0 * (ro_max - rho_r[:, None]))

    # Physical burial energy [L, 20] in kJ/mol (AWSEM_2015_ALPHABET order)
    e_burial = -0.5 * k_contact * np.einsum("qw,iw->iq", burial_g, burial_ind)
    seq_q = np.array([AWSEM_2015_ALPHABET.index(a) for a in seq_str], dtype=np.int64)

    # 1. Single-residue 20-AA decoy spectrum [L, 20] in kcal/mol
    e_single = e_burial.copy()
    for i in range(L):
        nbrs = np.where(mask_contact[i])[0]
        if nbrs.size > 0:
            qj = seq_q[nbrs]
            pair_iq = -k_contact * (
                theta[i, nbrs][:, None] * direct_g[:, qj].T
                + (thetaII[i, nbrs] * sigma_water[i, nbrs])[:, None] * water_g[:, qj].T
                + (thetaII[i, nbrs] * sigma_prot[i, nbrs])[:, None] * protein_g[:, qj].T
            )
            e_single[i] += pair_iq.sum(axis=0)
        if k_elec > 0.0:
            enbrs = np.where(mask_elec[i])[0]
            if enbrs.size > 0:
                qje = seq_q[enbrs]
                e_ind = np.exp(-dm[i, enbrs] / 10.0) / (dm[i, enbrs] + 1e-6)
                elec_iq = k_elec * e_ind[:, None] * (AWSEM_2015_CHARGES[None, :] * AWSEM_2015_CHARGES[qje][:, None])
                e_single[i] += elec_iq.sum(axis=0)

    e_single_kcal = e_single / 4.184
    e_nat_single = e_single_kcal[np.arange(L), seq_q]

    w_seq = np.array([(seq_q == q).sum() for q in range(20)], dtype=np.float64)
    w_seq /= w_seq.sum()
    mu_seq = (e_single_kcal * w_seq[None, :]).sum(axis=1)
    sd_seq = np.sqrt(((e_single_kcal - mu_seq[:, None]) ** 2 * w_seq[None, :]).sum(axis=1))
    f_single_seqw = np.where(sd_seq > 1e-12, (mu_seq - e_nat_single) / sd_seq, np.nan)

    mu_u20 = e_single_kcal.mean(axis=1)
    sd_u20 = e_single_kcal.std(axis=1, ddof=0)
    f_single_unif20 = np.where(sd_u20 > 1e-12, (mu_u20 - e_nat_single) / sd_u20, np.nan)

    # 2. Pairwise mutational frustration on native contacts (|i - j| >= 2, dm <= 9.5 A)
    # Using exact Frustratometer decomposition:
    #   dE_ij(q1, q2) = [e_single(i, q1) - e_single(i, s_i)] + [e_single(j, q2) - e_single(j, s_j)]
    #                   - E_int(i, j, q1, s_j) - E_int(i, j, s_i, q2) + E_int(i, j, s_i, s_j) + E_int(i, j, q1, q2)
    de_single = e_single - e_single[np.arange(L), seq_q][:, None]  # (L, 20) in kJ/mol
    iu, ju = np.where(np.triu(mask_contact, k=1))
    n_c = iu.size
    f_pair_mut_mat = np.full((L, L), np.nan, dtype=np.float64)
    w_pair = (w_seq[:, None] * w_seq[None, :]).ravel()

    if n_c > 0:
        for idx_c in range(n_c):
            i, j = int(iu[idx_c]), int(ju[idx_c])
            si, sj = int(seq_q[i]), int(seq_q[j])
            e_int_mat = -k_contact * (
                theta[i, j] * direct_g
                + thetaII[i, j] * sigma_water[i, j] * water_g
                + thetaII[i, j] * sigma_prot[i, j] * protein_g
            )
            if k_elec > 0.0 and abs(i - j) >= 1:
                e_ind_ij = math.exp(-dm[i, j] / 10.0) / (dm[i, j] + 1e-6)
                e_int_mat = e_int_mat + k_elec * e_ind_ij * (AWSEM_2015_CHARGES[:, None] * AWSEM_2015_CHARGES[None, :])

            de_2d = (
                de_single[i][:, None]
                + de_single[j][None, :]
                - e_int_mat[:, sj][:, None]
                - e_int_mat[si, :][None, :]
                + e_int_mat[si, sj]
                + e_int_mat
            ) / 4.184
            flat_de = de_2d.ravel()
            mu_p = float(np.dot(flat_de, w_pair))
            sd_p = float(math.sqrt(np.dot((flat_de - mu_p) ** 2, w_pair)))
            f_val = mu_p / sd_p if sd_p > 1e-12 else np.nan
            f_pair_mut_mat[i, j] = f_val
            f_pair_mut_mat[j, i] = f_val

    # 3. Configurational frustration on native contacts (exact Wolynes AWSEM.py formulation)
    f_config_mat = np.full((L, L), np.nan, dtype=np.float64)
    if n_c > 0:
        c_dists = dm[iu, ju]
        theta_c = 0.25 * (1.0 + np.tanh(5.0 * (c_dists - 4.5))) * (1.0 + np.tanh(5.0 * (6.5 - c_dists)))
        thetaII_c = 0.25 * (1.0 + np.tanh(5.0 * (c_dists - 6.5))) * (1.0 + np.tanh(5.0 * (9.5 - c_dists)))
        elec_c = np.exp(-c_dists / 10.0) / c_dists

        rng = np.random.default_rng(seed)
        rc = rng.integers(0, n_c, size=n_config_decoys)
        rn1 = rng.integers(0, L, size=n_config_decoys)
        rn2 = rng.integers(0, L, size=n_config_decoys)
        rq1 = seq_q[rng.integers(0, L, size=n_config_decoys)]
        rq2 = seq_q[rng.integers(0, L, size=n_config_decoys)]

        dec_e = (
            e_burial[rn1, rq1]
            + e_burial[rn2, rq2]
            - k_contact * (
                theta_c[rc] * direct_g[rq1, rq2]
                + sigma_water[rn1, rn2] * thetaII_c[rc] * water_g[rq1, rq2]
                + sigma_prot[rn1, rn2] * thetaII_c[rc] * protein_g[rq1, rq2]
            )
            + k_elec * elec_c[rc] * AWSEM_2015_CHARGES[rq1] * AWSEM_2015_CHARGES[rq2]
        )
        mu_conf = float(np.mean(dec_e))
        sd_conf = float(np.std(dec_e, ddof=0))

        for idx_c in range(n_c):
            i, j = int(iu[idx_c]), int(ju[idx_c])
            si, sj = int(seq_q[i]), int(seq_q[j])
            e_nat_c = (
                e_burial[i, si]
                + e_burial[j, sj]
                - k_contact * (
                    theta_c[idx_c] * direct_g[si, sj]
                    + sigma_water[i, j] * thetaII_c[idx_c] * water_g[si, sj]
                    + sigma_prot[i, j] * thetaII_c[idx_c] * protein_g[si, sj]
                )
                + k_elec * elec_c[idx_c] * AWSEM_2015_CHARGES[si] * AWSEM_2015_CHARGES[sj]
            )
            f_c = -(e_nat_c - mu_conf) / sd_conf if sd_conf > 1e-12 else np.nan
            f_config_mat[i, j] = f_c
            f_config_mat[j, i] = f_c

    # Project contact matrices onto each residue i (incident contact mean & 5 A sphere high-frustration fraction)
    f_pair_mut_site = np.full(L, np.nan, dtype=np.float64)
    f_config_site = np.full(L, np.nan, dtype=np.float64)
    frac_high_mut = np.full(L, np.nan, dtype=np.float64)
    frac_high_conf = np.full(L, np.nan, dtype=np.float64)
    n_awsem_contacts = np.zeros(L, dtype=np.int32)

    for i in range(L):
        vals_m = f_pair_mut_mat[i, np.isfinite(f_pair_mut_mat[i])]
        vals_c = f_config_mat[i, np.isfinite(f_config_mat[i])]
        n_awsem_contacts[i] = int(vals_m.size)
        if vals_m.size > 0:
            f_pair_mut_site[i] = float(np.mean(vals_m))
            frac_high_mut[i] = float(np.mean(vals_m < -1.0))
        if vals_c.size > 0:
            f_config_site[i] = float(np.mean(vals_c))
            frac_high_conf[i] = float(np.mean(vals_c < -1.0))

    return {
        "awsem_density_rho": rho_r,
        "n_awsem_contacts": n_awsem_contacts,
        "F_awsem_singleres_seqw": f_single_seqw,
        "Z_frust_awsem_singleres_seqw": -f_single_seqw,
        "F_awsem_singleres_unif20": f_single_unif20,
        "Z_frust_awsem_singleres_unif20": -f_single_unif20,
        "F_awsem_pair_mut_site": f_pair_mut_site,
        "Z_frust_awsem_pair_mut_site": -f_pair_mut_site,
        "F_awsem_config_site": f_config_site,
        "Z_frust_awsem_config_site": -f_config_site,
        "frac_highly_frustrated_mut_contacts": frac_high_mut,
        "frac_highly_frustrated_config_contacts": frac_high_conf,
    }


def compute_mj96_frustration_for_protein(
    seq_str: str,
    res_heavy_coords: List[np.ndarray],
    cb_coords: np.ndarray,
    mj_mat: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute classic Miyazawa-Jernigan (1996, AAindex3 MIYS960101) local mutational frustration
    across all 20 amino-acid decoy substitutions at site `i` under two standard contact definitions:
      1. `<5.0 A` minimum heavy-atom contact (`|i - j| >= 2`),
      2. `<6.5 A` C_beta-C_beta (C_alpha for Gly) contact (`|i - j| >= 2`).
    Sites with 0 non-local contacts have `SD(E_decoy) == 0` and are explicitly assigned `NaN`.
    """
    L = len(seq_str)
    seq_idx = np.array([AA_TO_IDX[a] for a in seq_str], dtype=np.int64)
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])

    # Minimum heavy-atom distance matrix [L, L]
    d_heavy = np.full((L, L), 999.0, dtype=np.float64)
    for i in range(L):
        pi = res_heavy_coords[i]
        for j in range(i + 2, L):
            pj = res_heavy_coords[j]
            dmin = float(np.linalg.norm(pi[:, None, :] - pj[None, :, :], axis=-1).min())
            d_heavy[i, j] = dmin
            d_heavy[j, i] = dmin

    d_cb = np.linalg.norm(cb_coords[:, None, :] - cb_coords[None, :, :], axis=-1)
    mask_h5 = (sep >= 2) & (d_heavy < 5.0)
    mask_cb65 = (sep >= 2) & (d_cb < 6.5)

    out: Dict[str, np.ndarray] = {}
    for tag, cmask in [("heavy5A", mask_h5), ("cb65A", mask_cb65)]:
        z_u20 = np.full(L, np.nan, dtype=np.float64)
        z_19 = np.full(L, np.nan, dtype=np.float64)
        n_nbr = np.zeros(L, dtype=np.int32)
        for i in range(L):
            nbrs = np.where(cmask[i])[0]
            n_nbr[i] = int(nbrs.size)
            if nbrs.size == 0:
                continue
            e_20 = mj_mat[:, seq_idx[nbrs]].sum(axis=1)  # (20,)
            wt_i = int(seq_idx[i])
            e_nat = float(e_20[wt_i])
            sd20 = float(np.std(e_20, ddof=0))
            if sd20 > 1e-12:
                z_u20[i] = (e_nat - float(np.mean(e_20))) / sd20
            dec19 = np.delete(e_20, wt_i)
            sd19 = float(np.std(dec19, ddof=0))
            if sd19 > 1e-12:
                z_19[i] = (e_nat - float(np.mean(dec19))) / sd19
        out[f"n_contacts_mj96_{tag}"] = n_nbr
        out[f"Z_frust_mj96_{tag}"] = z_u20
        out[f"F_mut_mj96_{tag}"] = -z_u20
        out[f"Z_frust_mj96_{tag}_19decoy"] = z_19
    return out


def extract_all_structural_descriptors_for_chain(
    pdb_id: str,
    requested_chain: str,
    rcsb_dir: Path,
    graphql_map: Dict[str, Dict[str, Any]],
    mj_mat: np.ndarray,
    awsem_params: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, Any]:
    """
    Parse target chain from Model 0 of `rcsb/{pdb_id}.pdb`, cross-verify quality metadata against
    local PDB/mmCIF headers & RCSB GraphQL, compute exact Shrake-Rupley all-atom `r_ASA` (monomer
    and holo), within-chain normalized crystallographic B-factors `Z_B` (strictly `NaN` for NMR
    or uniform-B crystal entries), AWSEM-MD frustration indices, and MJ96 frustration indices.
    """
    import copy
    from Bio.PDB import PDBParser
    from Bio.PDB.Model import Model
    from Bio.PDB.SASA import ShrakeRupley
    from Bio.PDB.Structure import Structure
    from Bio.SeqUtils import seq1

    pdb_path = rcsb_dir / f"{pdb_id}.pdb"
    parser = PDBParser(QUIET=True)
    full_struct = parser.get_structure(pdb_id, str(pdb_path))
    model0 = next(full_struct.get_models())

    target_chain = model0[requested_chain] if requested_chain in model0 else None
    chain_fallback_note = None
    if target_chain is None:
        for ch in model0:
            if ch.id.upper() == requested_chain.upper():
                target_chain = ch
                break
        if target_chain is None:
            chains = list(model0.get_chains())
            target_chain = chains[0]
            chain_fallback_note = f"Requested chain '{requested_chain}' resolved to sole chain '{target_chain.id}' in {pdb_id}.pdb"

    actual_chain_id = target_chain.id

    # Reconcile experimental method, resolution, R-free, R-work between PDB/mmCIF header & RCSB GraphQL
    hdr = parse_pdb_or_cif_quality_headers(pdb_id, rcsb_dir)
    gent = graphql_map.get(pdb_id.upper(), {})
    g_info = gent.get("rcsb_entry_info") or {}
    g_res_list = g_info.get("resolution_combined") or []
    g_res = float(g_res_list[0]) if g_res_list else None
    g_exptl = "; ".join(x.get("method", "") for x in (gent.get("exptl") or []) if x and x.get("method")) or None
    g_refines = gent.get("refine") or []
    g_rfree = next((float(r["ls_R_factor_R_free"]) for r in g_refines if r and r.get("ls_R_factor_R_free") is not None), None)
    g_rwork = next(
        (
            float(r["ls_R_factor_R_work"] if r.get("ls_R_factor_R_work") is not None else r["ls_R_factor_obs"])
            for r in g_refines
            if r and (r.get("ls_R_factor_R_work") is not None or r.get("ls_R_factor_obs") is not None)
        ),
        None,
    )

    exp_method = (g_exptl or hdr["header_method"] or "UNKNOWN").upper()
    is_nmr = "NMR" in exp_method
    is_crystal = ("X-RAY" in exp_method) or ("NEUTRON" in exp_method) or ("DIFFRACTION" in exp_method)
    resolution = (g_res if g_res is not None else hdr["header_resolution"]) if is_crystal else None
    r_free = (g_rfree if g_rfree is not None else hdr["header_r_free"]) if is_crystal else None
    r_work = (g_rwork if g_rwork is not None else hdr["header_r_work"]) if is_crystal else None

    # Identify canonical (+ MSE) residues matching parse_protein_geometry, plus audit any modified AA HETATMs
    canonical_residues = []
    modified_hetatm_residues_with_ca = []
    for res in target_chain:
        hetflag, resseq, icode = res.id
        rname = res.resname.strip().upper()
        if hetflag != " " and rname != "MSE":
            if "CA" in res and rname not in CRYSTAL_BUFFER_HETATMS:
                modified_hetatm_residues_with_ca.append(f"{rname}:{resseq}{icode.strip()}")
            continue
        if "CA" not in res:
            continue
        aa = "M" if rname == "MSE" else seq1(rname, custom_map={"MSE": "M"})
        if aa not in AA_TO_IDX:
            continue
        canonical_residues.append((res, aa, f"{resseq}{icode.strip()}"))

    L = len(canonical_residues)
    seq_str = "".join(x[1] for x in canonical_residues)
    res_ids = [x[2] for x in canonical_residues]

    # Build clean isolated-monomer Bio.PDB Structure (Model 0, target chain heavy atoms only) for Shrake-Rupley SASA
    mono_struct = Structure(f"{pdb_id}_mono")
    mono_model = Model(0)
    mono_chain = copy.deepcopy(target_chain)
    keep_ids = {x[0].id for x in canonical_residues}
    for r_id in [r.id for r in list(mono_chain)]:
        if r_id not in keep_ids:
            mono_chain.detach_child(r_id)
        else:
            r_obj = mono_chain[r_id]
            for a_id in [a.id for a in list(r_obj)]:
                at = r_obj[a_id]
                el = (at.element or at.name.strip()[0]).strip().upper()
                if el in ("H", "D"):
                    r_obj.detach_child(a_id)
    mono_model.add(mono_chain)
    mono_struct.add(mono_model)

    sr = ShrakeRupley(probe_radius=1.40, n_points=960)
    sr.compute(mono_struct, level="R")
    asa_mono = np.array([float(mono_chain[x[0].id].sasa) for x in canonical_residues], dtype=np.float64)

    # Build holo complex Structure (Model 0, all polymer chains & bio ligands, stripping waters/crystal buffers & H/D)
    holo_struct = Structure(f"{pdb_id}_holo")
    holo_model = copy.deepcopy(model0)
    for ch_obj in list(holo_model):
        for r_id in [r.id for r in list(ch_obj)]:
            r_obj = ch_obj[r_id]
            het = r_obj.id[0].strip()
            rn = r_obj.resname.strip().upper()
            if het != "" and rn in CRYSTAL_BUFFER_HETATMS and rn != "MSE":
                ch_obj.detach_child(r_id)
                continue
            for a_id in [a.id for a in list(r_obj)]:
                at = r_obj[a_id]
                el = (at.element or at.name.strip()[0]).strip().upper()
                if el in ("H", "D"):
                    r_obj.detach_child(a_id)
    holo_struct.add(holo_model)
    sr.compute(holo_struct, level="R")
    holo_tchain = holo_model[actual_chain_id]
    asa_holo = np.array([float(holo_tchain[x[0].id].sasa) for x in canonical_residues], dtype=np.float64)

    max_asa_theo = np.array([TIEN_2013_THEORETICAL_MAX_ASA[aa] for aa in seq_str], dtype=np.float64)
    max_asa_emp = np.array([TIEN_2013_EMPIRICAL_MAX_ASA[aa] for aa in seq_str], dtype=np.float64)
    r_asa_sr_mono = asa_mono / max_asa_theo
    r_asa_sr_mono_emp = asa_mono / max_asa_emp
    r_asa_sr_holo = asa_holo / max_asa_theo

    # Extract coordinates (CA, CB with virtual-CB fallback, heavy atoms) and residue B-factors
    ca_coords = np.zeros((L, 3), dtype=np.float64)
    cb_coords = np.zeros((L, 3), dtype=np.float64)
    res_heavy_coords: List[np.ndarray] = []
    bfac_bb_res = np.zeros(L, dtype=np.float64)
    bfac_heavy_res = np.zeros(L, dtype=np.float64)
    n_virtual_cb = 0

    for idx, (res, aa, _) in enumerate(canonical_residues):
        ca = res["CA"].coord.astype(np.float64)
        n_c = res["N"].coord.astype(np.float64) if "N" in res else ca + np.array([-1.45, 0.0, 0.0])
        c_c = res["C"].coord.astype(np.float64) if "C" in res else ca + np.array([1.52, 0.0, 0.0])
        ca_coords[idx] = ca
        if aa == "G":
            cb_coords[idx] = ca
        elif "CB" in res:
            cb_coords[idx] = res["CB"].coord.astype(np.float64)
        else:
            cb_coords[idx] = compute_virtual_cb(n_c, ca, c_c)
            n_virtual_cb += 1

        heavy_pts = []
        bb_b, hv_b = [], []
        for at in res:
            el = (at.element or at.name.strip()[0]).strip().upper()
            if el in ("H", "D"):
                continue
            heavy_pts.append(at.coord.astype(np.float64))
            hv_b.append(float(at.get_bfactor()))
            if at.name.strip() in ("N", "CA", "C", "O"):
                bb_b.append(float(at.get_bfactor()))
        res_heavy_coords.append(np.stack(heavy_pts, axis=0))
        bfac_heavy_res[idx] = float(np.mean(hv_b))
        bfac_bb_res[idx] = float(np.mean(bb_b)) if bb_b else float(np.mean(hv_b))

    # Within-chain normalized crystallographic B-factors: ONLY defined on diffraction crystals with non-constant B
    std_bb = float(np.std(bfac_bb_res, ddof=0))
    std_hv = float(np.std(bfac_heavy_res, ddof=0))
    has_valid_bfactor = bool(is_crystal and std_bb > 1e-6 and std_hv > 1e-6)
    if has_valid_bfactor:
        z_bfac_bb = (bfac_bb_res - float(np.mean(bfac_bb_res))) / std_bb
        z_bfac_hv = (bfac_heavy_res - float(np.mean(bfac_heavy_res))) / std_hv
    else:
        z_bfac_bb = np.full(L, np.nan, dtype=np.float64)
        z_bfac_hv = np.full(L, np.nan, dtype=np.float64)

    awsem_res = compute_awsem_frustration_for_protein(
        seq_str, cb_coords, ca_coords, *awsem_params, k_elec_kcal=4.15
    )
    awsem_noelec = compute_awsem_frustration_for_protein(
        seq_str, cb_coords, ca_coords, *awsem_params, k_elec_kcal=0.0
    )
    mj_res = compute_mj96_frustration_for_protein(seq_str, res_heavy_coords, cb_coords, mj_mat)

    return {
        "pdb_id": pdb_id,
        "requested_chain": requested_chain,
        "actual_chain": actual_chain_id,
        "chain_fallback_note": chain_fallback_note,
        "experimental_method": exp_method,
        "is_crystal": is_crystal,
        "is_nmr": is_nmr,
        "resolution_A": resolution,
        "r_free": r_free,
        "r_work": r_work,
        "has_valid_crystallographic_bfactor": has_valid_bfactor,
        "raw_bfactor_bb_chain_mean": float(np.mean(bfac_bb_res)),
        "raw_bfactor_bb_chain_std": std_bb,
        "length_canonical_resolved": L,
        "modified_hetatm_residues_with_ca": modified_hetatm_residues_with_ca,
        "n_virtual_cb_fallback": n_virtual_cb,
        "seq": seq_str,
        "res_ids": res_ids,
        "asa_sr_monomer_A2": asa_mono,
        "asa_sr_holo_A2": asa_holo,
        "r_asa_sr_monomer": r_asa_sr_mono,
        "r_asa_sr_monomer_empirical_norm": r_asa_sr_mono_emp,
        "r_asa_sr_holo": r_asa_sr_holo,
        "bfactor_bb_raw": bfac_bb_res,
        "bfactor_heavy_raw": bfac_heavy_res,
        "z_bfactor_bb": z_bfac_bb,
        "z_bfactor_heavy": z_bfac_hv,
        **awsem_res,
        "Z_frust_awsem_singleres_noelec": awsem_noelec["Z_frust_awsem_singleres_seqw"],
        **mj_res,
    }


# ==============================================================================
# Calibration, Statistical Bootstrap, Partial Correlation, and Clustered OLS
# ==============================================================================

def compute_ece_multiclass(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Standard top-1 confidence vs accuracy Expected Calibration Error (Guo et al., ICML 2017)."""
    conf = np.max(probs, axis=-1)
    pred = np.argmax(probs, axis=-1)
    acc = (pred == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(targets))
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf >= b0) & (conf <= b1 if b1 == 1.0 else conf < b1)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def fit_temperature_nll(logp: np.ndarray, wt_indices: np.ndarray) -> Dict[str, float]:
    """
    Fit post-hoc NLL-optimal temperature scalar T* > 0 on 20-state log-probabilities.
    Note: softmax(log_p / T) == softmax((raw_logits - c*1) / T) == softmax(raw_logits / T)
    by translation invariance of softmax.
    """
    n = len(wt_indices)
    rows = np.arange(n)

    def nll_fn(log_t: float) -> float:
        t = math.exp(log_t)
        lsm = log_softmax(logp / t, axis=-1)
        return -float(np.mean(lsm[rows, wt_indices]))

    opt = minimize_scalar(nll_fn, bounds=(-3.0, 3.0), method="bounded")
    t_star = float(math.exp(opt.x))

    p_raw = softmax(logp, axis=-1)
    p_cal = softmax(logp / t_star, axis=-1)
    eye = np.eye(20, dtype=np.float64)[wt_indices]

    return {
        "temperature_star": t_star,
        "n_sites": int(n),
        "nll_unscaled": -float(np.mean(log_softmax(logp, axis=-1)[rows, wt_indices])),
        "nll_calibrated": float(opt.fun),
        "wt_top1_acc": float(np.mean(np.argmax(p_raw, axis=-1) == wt_indices)),
        "brier_unscaled": float(np.mean(np.sum((p_raw - eye) ** 2, axis=-1))),
        "brier_calibrated": float(np.mean(np.sum((p_cal - eye) ** 2, axis=-1))),
        "ece15_unscaled": compute_ece_multiclass(p_raw, wt_indices),
        "ece15_calibrated": compute_ece_multiclass(p_cal, wt_indices),
    }


def compute_kl_and_divergence_variants(
    evol_lp: np.ndarray,
    ref_lp: np.ndarray,
    t_evol_mega: float,
    t_ref_mega: float,
    t_evol_indomain: float,
    t_ref_indomain: float,
) -> Dict[str, Any]:
    """Compute raw KL, Mega-Scale NLL-calibrated KL, in-domain NLL-calibrated KL, entropy-matched KL, and JS."""
    def _kl(lp_a: np.ndarray, lp_b: np.ndarray, ta: float = 1.0, tb: float = 1.0) -> np.ndarray:
        pa = np.clip(softmax(lp_a / ta, axis=-1), 1e-7, 1.0)
        qb = np.clip(softmax(lp_b / tb, axis=-1), 1e-7, 1.0)
        return np.sum(pa * (np.log(pa) - np.log(qb)), axis=-1)

    p_e0 = np.clip(softmax(evol_lp, axis=-1), 1e-7, 1.0)
    p_r0 = np.clip(softmax(ref_lp, axis=-1), 1e-7, 1.0)
    h_evol = -np.sum(p_e0 * np.log(p_e0), axis=-1)
    h_ref = -np.sum(p_r0 * np.log(p_r0), axis=-1)
    target_h = float(np.mean(h_ref))

    # Match global mean evolutionary entropy to mean structural reference entropy
    def _ent_diff_sq(log_t: float) -> float:
        pt = np.clip(softmax(evol_lp / math.exp(log_t), axis=-1), 1e-7, 1.0)
        ht = -float(np.mean(np.sum(pt * np.log(pt), axis=-1)))
        return (ht - target_h) ** 2

    opt_ent = minimize_scalar(_ent_diff_sq, bounds=(-3.0, 3.0), method="bounded")
    t_evol_ent_match = float(math.exp(opt_ent.x))

    m = 0.5 * (p_e0 + p_r0)
    js_div = 0.5 * np.sum(p_e0 * (np.log(p_e0) - np.log(m)), axis=-1) + 0.5 * np.sum(
        p_r0 * (np.log(p_r0) - np.log(m)), axis=-1
    )

    return {
        "kl_raw": _kl(evol_lp, ref_lp, 1.0, 1.0),
        "kl_cal_megascale_nll": _kl(evol_lp, ref_lp, t_evol_mega, t_ref_mega),
        "kl_cal_indomain_nll": _kl(evol_lp, ref_lp, t_evol_indomain, t_ref_indomain),
        "kl_entropy_matched": _kl(evol_lp, ref_lp, t_evol_ent_match, 1.0),
        "js_divergence": js_div,
        "H_evol": h_evol,
        "H_ref": h_ref,
        "t_evol_entropy_match": t_evol_ent_match,
    }


def correlation_with_cluster_bootstrap(
    x: np.ndarray,
    y: np.ndarray,
    clusters: Optional[np.ndarray],
    expected_sign: int = 1,
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Compute Spearman rho and Pearson r with exact two-sided & directional one-sided p-values,
    plus 2,000-replicate wild-type protein-cluster percentile bootstrap 95% CIs (or site-level
    bootstrap when single-protein `clusters` has 1 unique scaffold).
    """
    mask = np.isfinite(x) & np.isfinite(y)
    xv = np.asarray(x[mask], dtype=np.float64)
    yv = np.asarray(y[mask], dtype=np.float64)
    n = int(xv.size)
    if n < 5:
        return {"n": n, "status": "insufficient_sample"}

    r_val, p_r_two = pearsonr(xv, yv)
    rho_val, p_rho_two = spearmanr(xv, yv)
    alt = "greater" if expected_sign >= 0 else "less"
    _, p_r_one = pearsonr(xv, yv, alternative=alt)
    _, p_rho_one = spearmanr(xv, yv, alternative=alt)

    rng = np.random.default_rng(seed)
    boot_r, boot_rho = [], []
    if clusters is not None:
        cv = np.asarray(clusters[mask])
        uniq_c = np.array(sorted(set(cv.tolist())))
    else:
        uniq_c = np.array([])

    if clusters is not None and uniq_c.size >= 5:
        c_to_idx = [np.where(cv == c)[0] for c in uniq_c]
        n_c = uniq_c.size
        boot_mode = f"protein_cluster_bootstrap_{n_c}_clusters"
        for _ in range(n_boot):
            drawn = rng.integers(0, n_c, size=n_c)
            idx = np.concatenate([c_to_idx[d] for d in drawn])
            xb, yb = xv[idx], yv[idx]
            if np.std(xb) > 1e-12 and np.std(yb) > 1e-12:
                boot_r.append(float(np.corrcoef(xb, yb)[0, 1]))
                rx, ry = rankdata(xb), rankdata(yb)
                boot_rho.append(float(np.corrcoef(rx, ry)[0, 1]))
    else:
        n_c = int(uniq_c.size) if clusters is not None else 1
        boot_mode = "site_level_bootstrap_single_scaffold"
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            xb, yb = xv[idx], yv[idx]
            if np.std(xb) > 1e-12 and np.std(yb) > 1e-12:
                boot_r.append(float(np.corrcoef(xb, yb)[0, 1]))
                rx, ry = rankdata(xb), rankdata(yb)
                boot_rho.append(float(np.corrcoef(rx, ry)[0, 1]))

    return {
        "n_sites": n,
        "n_clusters": int(n_c),
        "bootstrap_mode": boot_mode,
        "spearman_rho": float(rho_val),
        "spearman_ci95": [float(np.percentile(boot_rho, 2.5)), float(np.percentile(boot_rho, 97.5))],
        "spearman_p_two_sided": float(p_rho_two),
        "spearman_p_one_sided_expected": float(p_rho_one),
        "pearson_r": float(r_val),
        "pearson_ci95": [float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))],
        "pearson_p_two_sided": float(p_r_two),
        "pearson_p_one_sided_expected": float(p_r_one),
    }


def two_group_comparison(
    pos_vals: np.ndarray,
    neg_vals: np.ndarray,
    pos_clusters: Optional[np.ndarray] = None,
    neg_clusters: Optional[np.ndarray] = None,
    alternative: str = "greater",
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Mann-Whitney U test, AUROC (U / (n1 * n0)), group means/medians/IQRs, and 2,000-replicate
    protein-cluster bootstrap 95% CIs on the group mean difference & AUROC.
    """
    v1 = np.asarray(pos_vals[np.isfinite(pos_vals)], dtype=np.float64)
    v0 = np.asarray(neg_vals[np.isfinite(neg_vals)], dtype=np.float64)
    n1, n0 = int(v1.size), int(v0.size)
    if n1 < 2 or n0 < 2:
        return {"n_pos": n1, "n_neg": n0, "status": "insufficient_sample"}

    u_greater, p_one = mannwhitneyu(v1, v0, alternative=alternative)
    _, p_two = mannwhitneyu(v1, v0, alternative="two-sided")
    u_pos = float(mannwhitneyu(v1, v0, alternative="greater").statistic)
    auroc = u_pos / float(n1 * n0)
    diff_mean = float(np.mean(v1) - np.mean(v0))

    # Joint protein-cluster bootstrap across the union of clusters
    rng = np.random.default_rng(seed)
    boot_diff, boot_auc = [], []
    if pos_clusters is not None and neg_clusters is not None:
        c1 = np.asarray(pos_clusters[np.isfinite(pos_vals)])
        c0 = np.asarray(neg_clusters[np.isfinite(neg_vals)])
        all_c = np.array(sorted(set(c1.tolist()) | set(c0.tolist())))
    else:
        all_c = np.array([])

    if all_c.size >= 5:
        m1 = [v1[c1 == c] for c in all_c]
        m0 = [v0[c0 == c] for c in all_c]
        nc = all_c.size
        boot_mode = f"joint_protein_cluster_bootstrap_{nc}_clusters"
        for _ in range(n_boot):
            drawn = rng.integers(0, nc, size=nc)
            b1_list = [m1[d] for d in drawn if m1[d].size > 0]
            b0_list = [m0[d] for d in drawn if m0[d].size > 0]
            if not b1_list or not b0_list:
                continue
            b1 = np.concatenate(b1_list)
            b0 = np.concatenate(b0_list)
            boot_diff.append(float(np.mean(b1) - np.mean(b0)))
            ranks = rankdata(np.concatenate([b1, b0]))
            u_b = float(np.sum(ranks[: b1.size]) - b1.size * (b1.size + 1) / 2.0)
            boot_auc.append(u_b / float(b1.size * b0.size))
    else:
        nc = int(all_c.size) if all_c.size > 0 else 1
        boot_mode = "element_stratified_bootstrap"
        for _ in range(n_boot):
            b1 = v1[rng.integers(0, n1, size=n1)]
            b0 = v0[rng.integers(0, n0, size=n0)]
            boot_diff.append(float(np.mean(b1) - np.mean(b0)))
            ranks = rankdata(np.concatenate([b1, b0]))
            u_b = float(np.sum(ranks[:n1]) - n1 * (n1 + 1) / 2.0)
            boot_auc.append(u_b / float(n1 * n0))

    return {
        "n_pos": n1,
        "n_neg": n0,
        "n_pos_clusters": int(len(set(pos_clusters[np.isfinite(pos_vals)].tolist()))) if pos_clusters is not None else 1,
        "n_neg_clusters": int(len(set(neg_clusters[np.isfinite(neg_vals)].tolist()))) if neg_clusters is not None else 1,
        "n_joint_clusters": int(nc),
        "bootstrap_mode": boot_mode,
        "pos_mean": float(np.mean(v1)),
        "pos_sd": float(np.std(v1, ddof=1)),
        "pos_median": float(np.median(v1)),
        "pos_iqr": [float(np.percentile(v1, 25)), float(np.percentile(v1, 75))],
        "neg_mean": float(np.mean(v0)),
        "neg_sd": float(np.std(v0, ddof=1)),
        "neg_median": float(np.median(v0)),
        "neg_iqr": [float(np.percentile(v0, 25)), float(np.percentile(v0, 75))],
        "mean_diff_pos_minus_neg": diff_mean,
        "mean_diff_ci95": [float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))],
        "auroc": float(auroc),
        "auroc_ci95": [float(np.percentile(boot_auc, 2.5)), float(np.percentile(boot_auc, 97.5))],
        "mannwhitney_u": float(u_greater),
        "mannwhitney_p_one_sided": float(p_one),
        "mannwhitney_p_two_sided": float(p_two),
    }


def partial_correlation_with_cluster_bootstrap(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    covar_cols: List[str],
    cluster_col: str = "prot_id",
    method: str = "spearman",
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Exact residualized partial Spearman (rank-transformed OLS residuals) or partial Pearson
    correlation controlling for `covar_cols`, reporting exact t_{N - k - 2} two-sided & one-sided
    p-values alongside 2,000-replicate protein-cluster bootstrap 95% CIs.
    """
    cols = [x_col, y_col] + list(covar_cols)
    sub = df[cols + [cluster_col]].dropna().reset_index(drop=True)
    n = len(sub)
    k = len(covar_cols)
    if n <= k + 5:
        return {"n": n, "status": "insufficient_sample"}

    def _pcorr_arrays(mat: np.ndarray) -> float:
        work = np.column_stack([rankdata(mat[:, j]) for j in range(mat.shape[1])]) if method == "spearman" else mat
        x_v = work[:, 0]
        y_v = work[:, 1]
        z_m = np.column_stack([np.ones(len(x_v)), work[:, 2:]])
        bx, _, _, _ = np.linalg.lstsq(z_m, x_v, rcond=None)
        by, _, _, _ = np.linalg.lstsq(z_m, y_v, rcond=None)
        rx = x_v - z_m @ bx
        ry = y_v - z_m @ by
        if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
            return np.nan
        return float(np.corrcoef(rx, ry)[0, 1])

    raw_mat = sub[cols].to_numpy(dtype=np.float64)
    r_part = _pcorr_arrays(raw_mat)
    dof = n - k - 2
    t_stat = r_part * math.sqrt(dof / max(1e-15, 1.0 - r_part ** 2))
    p_two = float(2.0 * student_t.sf(abs(t_stat), df=dof))
    p_pos_one = float(student_t.sf(t_stat, df=dof))

    clusters = sub[cluster_col].to_numpy()
    uniq_c = np.array(sorted(set(clusters.tolist())))
    c_to_idx = [np.where(clusters == c)[0] for c in uniq_c]
    nc = uniq_c.size
    rng = np.random.default_rng(seed)
    boot_vals = []
    for _ in range(n_boot):
        drawn = rng.integers(0, nc, size=nc)
        idx = np.concatenate([c_to_idx[d] for d in drawn])
        val = _pcorr_arrays(raw_mat[idx])
        if np.isfinite(val):
            boot_vals.append(val)

    return {
        "method": f"partial_{method}",
        "x": x_col,
        "y": y_col,
        "covariates": covar_cols,
        "n_sites": int(n),
        "n_clusters": int(nc),
        "dof": int(dof),
        "partial_corr": float(r_part),
        "ci95_cluster_bootstrap": [float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))],
        "t_stat": float(t_stat),
        "p_two_sided": p_two,
        "p_one_sided_greater": p_pos_one,
    }


def fit_clustered_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    cluster_col: str = "prot_id",
    absorb_protein_fe: bool = False,
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """
    Multivariable OLS with exact Cameron-Miller CR1 protein-cluster-robust covariance matrix,
    `t_{G-1}` inference, Variance Inflation Factors (VIF), and 2,000-replicate protein-cluster
    bootstrap 95% CIs. When `absorb_protein_fe=True`, fits exact within-protein fixed-effects
    (`areg`) absorbing all `G` scaffold intercepts with exact DOF adjustment `N - (G + p)`.
    """
    sub = df[[y_col, cluster_col] + list(x_cols)].dropna().copy().reset_index(drop=True)
    if absorb_protein_fe:
        # Drop singleton clusters only if needed? No: in `areg`, singleton clusters have e_g = 0 and still count in N, G
        pass

    n = len(sub)
    clusters = sub[cluster_col].to_numpy()
    uniq_c = np.array(sorted(set(clusters.tolist())))
    g_cnt = int(uniq_c.size)
    p_slopes = len(x_cols)

    y_raw = sub[y_col].to_numpy(dtype=np.float64)
    x_raw = sub[x_cols].to_numpy(dtype=np.float64)

    # Compute VIF on uncentered design matrix (with intercept)
    vifs: Dict[str, float] = {}
    for j, col_name in enumerate(x_cols):
        others = [i for i in range(p_slopes) if i != j]
        if not others or np.std(x_raw[:, j]) < 1e-12:
            vifs[col_name] = 1.0
        else:
            z_o = np.column_stack([np.ones(n), x_raw[:, others]])
            b_o, _, _, _ = np.linalg.lstsq(z_o, x_raw[:, j], rcond=None)
            pred_j = z_o @ b_o
            ss_res = float(np.sum((x_raw[:, j] - pred_j) ** 2))
            ss_tot = float(np.sum((x_raw[:, j] - np.mean(x_raw[:, j])) ** 2))
            r2_j = max(0.0, min(0.999999, 1.0 - ss_res / max(ss_tot, 1e-15)))
            vifs[col_name] = float(1.0 / (1.0 - r2_j))

    if absorb_protein_fe:
        # Within-cluster demeaning (Frisch-Waugh-Lovell exact projection for protein fixed effects)
        y_use = y_raw.copy()
        x_use = x_raw.copy()
        for c_val in uniq_c:
            m = clusters == c_val
            y_use[m] -= np.mean(y_use[m])
            x_use[m] -= np.mean(x_use[m], axis=0, keepdims=True)
        param_names = list(x_cols)
        k_total = g_cnt + p_slopes
    else:
        y_use = y_raw
        x_use = np.column_stack([np.ones(n), x_raw])
        param_names = ["intercept"] + list(x_cols)
        k_total = 1 + p_slopes

    xtx = x_use.T @ x_use
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (x_use.T @ y_use)
    resid = y_use - x_use @ beta

    ss_res = float(np.sum(resid ** 2))
    ss_tot_within = float(np.sum((y_use - np.mean(y_use)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot_within, 1e-15)

    # Exact CR1 cluster-robust meat & sandwich covariance
    meat = np.zeros((x_use.shape[1], x_use.shape[1]), dtype=np.float64)
    c_to_idx = [np.where(clusters == c)[0] for c in uniq_c]
    for idx_g in c_to_idx:
        score_g = x_use[idx_g].T @ resid[idx_g]  # (p,)
        meat += np.outer(score_g, score_g)

    dof_scale = (g_cnt / max(1.0, float(g_cnt - 1))) * ((n - 1.0) / max(1.0, float(n - k_total)))
    cov_cr1 = dof_scale * (xtx_inv @ meat @ xtx_inv)
    se_cr1 = np.sqrt(np.maximum(np.diag(cov_cr1), 0.0))

    # Classical homoscedastic OLS SEs for comparison
    sigma2_ols = ss_res / max(1.0, float(n - k_total))
    se_ols = np.sqrt(np.maximum(np.diag(sigma2_ols * xtx_inv), 0.0))

    # Standardized beta weights (SD_x / SD_y * beta) for effect-size comparability
    sd_y_raw = float(np.std(y_raw, ddof=1))
    sd_x_map = {col: float(np.std(x_raw[:, j], ddof=1)) for j, col in enumerate(x_cols)}

    # 2,000-replicate protein-cluster bootstrap for non-parametric 95% CIs
    rng = np.random.default_rng(seed)
    boot_betas = []
    for _ in range(n_boot):
        drawn = rng.integers(0, g_cnt, size=g_cnt)
        if absorb_protein_fe:
            # Demean each resampled cluster copy independently (preventing duplicate-draw fixed-effect merging)
            yb_chunks, xb_chunks = [], []
            for d in drawn:
                id_g = c_to_idx[d]
                yg = y_raw[id_g] - np.mean(y_raw[id_g])
                xg = x_raw[id_g] - np.mean(x_raw[id_g], axis=0, keepdims=True)
                yb_chunks.append(yg)
                xb_chunks.append(xg)
            yb = np.concatenate(yb_chunks)
            xb = np.concatenate(xb_chunks, axis=0)
        else:
            idx_b = np.concatenate([c_to_idx[d] for d in drawn])
            yb = y_use[idx_b]
            xb = x_use[idx_b]
        bb, _, _, _ = np.linalg.lstsq(xb, yb, rcond=None)
        boot_betas.append(bb)
    boot_arr = np.stack(boot_betas, axis=0)

    df_t = max(1, g_cnt - 1)
    coef_table: Dict[str, Any] = {}
    for j, pname in enumerate(param_names):
        b_val = float(beta[j])
        se_val = float(se_cr1[j])
        t_val = b_val / se_val if se_val > 1e-15 else np.nan
        p_two = float(2.0 * student_t.sf(abs(t_val), df=df_t)) if np.isfinite(t_val) else np.nan
        t_crit = float(student_t.ppf(0.975, df=df_t))
        b_col = boot_arr[:, j]
        entry: Dict[str, Any] = {
            "beta": b_val,
            "se_cluster_cr1": se_val,
            "se_homoscedastic_ols": float(se_ols[j]),
            "t_cluster": float(t_val),
            "p_two_sided_cluster_t": p_two,
            "ci95_cluster_cr1": [b_val - t_crit * se_val, b_val + t_crit * se_val],
            "ci95_cluster_bootstrap": [float(np.percentile(b_col, 2.5)), float(np.percentile(b_col, 97.5))],
        }
        if pname in sd_x_map and sd_y_raw > 1e-15:
            entry["standardized_beta"] = float(b_val * sd_x_map[pname] / sd_y_raw)
            entry["vif"] = vifs[pname]
        coef_table[pname] = entry

    return {
        "dependent_variable": y_col,
        "absorb_protein_fixed_effects": absorb_protein_fe,
        "n_sites": int(n),
        "n_protein_clusters": int(g_cnt),
        "k_total_parameters": int(k_total),
        "cluster_df_t": int(df_t),
        "r_squared_within" if absorb_protein_fe else "r_squared": float(r2),
        "coefficients": coef_table,
    }


# ==============================================================================
# Main Validation Pipeline
# ==============================================================================

def load_or_reconstruct_fireprot_sites(fp_mut_df: pd.DataFrame) -> pd.DataFrame:
    """Load `results/fireprot_site_frustration.csv` (or reconstruct identically from `preds_thermostate_fireprot_hf.csv`)."""
    site_csv = RES_DIR / "fireprot_site_frustration.csv"
    agg_sites = (
        fp_mut_df.sort_values(["prot_id", "pos_idx", "mt_aa"])
        .groupby(["pdb_id", "chain", "prot_id", "protein_name", "pos_idx", "res_id_pdb", "wt_aa"], as_index=False)
        .agg(
            rsa_proxy=("rsa_proxy", "first"),
            is_functional_site=("is_functional_site", "first"),
            site_class=("site_class", "first"),
            kl_evol_struct=("kl_evol_struct", "first"),
            alpha_wt=("alpha_wt", "first"),
            frustration_index=("frustration_index", "first"),
        )
    )
    if site_csv.exists():
        df_s = pd.read_csv(site_csv)
        chk = df_s.merge(agg_sites, on=["prot_id", "pos_idx"], suffixes=("_csv", "_mut"))
        assert len(chk) == 928
        assert float(np.max(np.abs(chk["kl_evol_struct_csv"] - chk["kl_evol_struct_mut"]))) < 1e-6
        assert float(np.max(np.abs(chk["alpha_wt_csv"] - chk["alpha_wt_mut"]))) < 1e-6
        return df_s
    return agg_sites


def main() -> None:
    ap = argparse.ArgumentParser(description="Run R3-M4 Physical Frustration & Confounder Audit.")
    ap.add_argument("--pyrosetta_worker", action="store_true", help="Internal PyRosetta subprocess entrypoint.")
    ap.add_argument("--jobs_json", type=str, default="")
    ap.add_argument("--out_npz", type=str, default="")
    ap.add_argument(
        "--pyrosetta_python",
        type=str,
        default=os.environ.get("PYROSETTA_PYTHON", sys.executable),
        help="Path to Python interpreter with PyRosetta-4 installed (default: $PYROSETTA_PYTHON or current interpreter).",
    )
    ap.add_argument("--n_workers", type=int, default=24)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument(
        "--out_json",
        type=str,
        default=str(RES_DIR / "r3_frustration_physical_validation.json"),
    )
    args = ap.parse_args()

    if args.pyrosetta_worker:
        run_pyrosetta_worker_cli(Path(args.jobs_json), Path(args.out_npz), args.n_workers)
        return

    t_start = time.time()
    sys.path.insert(0, str(BASE_DIR / "src"))
    from geometry_utils import parse_protein_geometry

    mj_mat = build_mj96_matrix_alphabet20()
    burial_g, direct_g, protein_g, water_g = verify_awsem_parameters()
    awsem_params = (burial_g, direct_g, protein_g, water_g)

    # 1. Load datasets and cached pretrained logits
    fp_mut_df = pd.read_csv(RES_DIR / "preds_thermostate_fireprot_hf.csv")
    fp_site_df = load_or_reconstruct_fireprot_sites(fp_mut_df)
    assert len(fp_mut_df) == 1696 and len(fp_site_df) == 928 and fp_site_df["prot_id"].nunique() == 70

    tp_ssm = np.load(RES_DIR / "tp53_2ocj_ssm_landscape.npz", allow_pickle=True)
    tp_site_csv = RES_DIR / "tp53_domain_frustration.csv"
    tp_mut_csv = RES_DIR / "tp53_42muts_comparison.csv"
    assert tp_site_csv.exists() and tp_mut_csv.exists(), "Missing TP53 reference CSVs in results/"
    tp_site_df = pd.read_csv(tp_site_csv)
    tp_mut_df = pd.read_csv(tp_mut_csv)
    assert len(tp_site_df) == 194 and len(tp_mut_df) == 42

    # Wild-type ESFD gate alpha_WT on all 194 TP53 residues from tp53_2ocj_ssm_landscape.npz
    tp_wt_idx = np.array([AA_TO_IDX[a] for a in tp_site_df["wt_aa"]], dtype=np.int64)
    tp_site_df["pos_idx"] = np.arange(194, dtype=np.int32)
    tp_site_df["prot_id"] = "2OCJ_A"
    tp_site_df["alpha_wt"] = tp_ssm["alpha_gate"][np.arange(194), tp_wt_idx].astype(np.float64)
    tp_site_df["is_functional_site"] = tp_site_df["region_class"] == "Functional_DNA_Zn_Site"

    # Load Mega-Scale dev (12,151 unique WT sites, 243 proteins) & test (1,562 unique WT sites, 28 proteins)
    site_keys = json.load((FEAT_DIR / "site_keys.json").open())
    sk2i = {k: i for i, k in enumerate(site_keys)}
    sk_parent_k2i: Dict[Tuple[str, str, str, int], int] = {}
    sk_base_k2i: Dict[Tuple[str, str, int], int] = {}
    for i, k in enumerate(site_keys):
        parts = k.rsplit("|", 2)
        if len(parts) == 3:
            p_k = Path(parts[0].replace("\\", "/"))
            sk_parent_k2i.setdefault((p_k.parent.name, p_k.name, parts[1], int(parts[2])), i)
            sk_base_k2i.setdefault((p_k.name, parts[1], int(parts[2])), i)

    def _lookup_site_idx(
        exact_map: Dict[str, int],
        parent_map: Dict[Tuple[str, str, str, int], int],
        base_map: Dict[Tuple[str, str, int], int],
        pdb_path_str: str,
        chain_s: str,
        pos_i: int,
    ) -> int:
        skey = f"{pdb_path_str}|{chain_s}|{pos_i}"
        if skey in exact_map:
            return exact_map[skey]
        p_q = Path(pdb_path_str.replace("\\", "/"))
        p_key = (p_q.parent.name, p_q.name, chain_s, pos_i)
        if p_key in parent_map:
            return parent_map[p_key]
        return base_map[(p_q.name, chain_s, pos_i)]

    all_feat = np.load(FEAT_DIR / "all_sites_features.npz")
    all_ref_logp = all_feat["struct_logp"] if "struct_logp" in all_feat.files else all_feat["ms_logp"][:, 2, :]

    df_tr = pd.read_parquet(DATA_DIR / "mega_train.parquet")
    df_va = pd.read_parquet(DATA_DIR / "mega_val.parquet")
    df_te = pd.read_parquet(DATA_DIR / "mega_test.parquet")
    mega_dev_sites = pd.concat([df_tr, df_va], ignore_index=True)[
        ["prot_id", "pdb_path", "chain", "pos_idx", "wt_aa"]
    ].drop_duplicates().reset_index(drop=True)
    mega_test_sites = df_te[
        ["prot_id", "pdb_path", "chain", "pos_idx", "wt_aa"]
    ].drop_duplicates().reset_index(drop=True)

    dev_idx = [
        _lookup_site_idx(sk2i, sk_parent_k2i, sk_base_k2i, str(r.pdb_path), str(r.chain), int(r.pos_idx))
        for _, r in mega_dev_sites.iterrows()
    ]
    dev_wt = np.array([AA_TO_IDX[r.wt_aa] for _, r in mega_dev_sites.iterrows()], dtype=np.int64)
    dev_evol_lp = all_feat["evol_logp"][dev_idx].astype(np.float64)
    dev_ref_lp = all_ref_logp[dev_idx].astype(np.float64)

    test_idx = [
        _lookup_site_idx(sk2i, sk_parent_k2i, sk_base_k2i, str(r.pdb_path), str(r.chain), int(r.pos_idx))
        for _, r in mega_test_sites.iterrows()
    ]
    test_wt = np.array([AA_TO_IDX[r.wt_aa] for _, r in mega_test_sites.iterrows()], dtype=np.int64)
    test_evol_lp = all_feat["evol_logp"][test_idx].astype(np.float64)
    test_ref_lp = all_ref_logp[test_idx].astype(np.float64)

    cal_evol_dev = fit_temperature_nll(dev_evol_lp, dev_wt)
    cal_ref_dev = fit_temperature_nll(dev_ref_lp, dev_wt)
    t_evol_mega = cal_evol_dev["temperature_star"]
    t_ref_mega = cal_ref_dev["temperature_star"]

    # Evaluate Mega-Scale Dev temperatures on held-out Mega-Scale Test
    p_te_e_raw, p_te_e_cal = softmax(test_evol_lp, axis=-1), softmax(test_evol_lp / t_evol_mega, axis=-1)
    p_te_r_raw, p_te_r_cal = softmax(test_ref_lp, axis=-1), softmax(test_ref_lp / t_ref_mega, axis=-1)
    rows_te = np.arange(len(test_wt))
    mega_test_eval = {
        "n_sites": int(len(test_wt)),
        "evol_nll_unscaled": -float(np.mean(log_softmax(test_evol_lp, axis=-1)[rows_te, test_wt])),
        "evol_nll_calibrated": -float(np.mean(log_softmax(test_evol_lp / t_evol_mega, axis=-1)[rows_te, test_wt])),
        "evol_ece15_unscaled": compute_ece_multiclass(p_te_e_raw, test_wt),
        "evol_ece15_calibrated": compute_ece_multiclass(p_te_e_cal, test_wt),
        "ref_nll_unscaled": -float(np.mean(log_softmax(test_ref_lp, axis=-1)[rows_te, test_wt])),
        "ref_nll_calibrated": -float(np.mean(log_softmax(test_ref_lp / t_ref_mega, axis=-1)[rows_te, test_wt])),
        "ref_ece15_unscaled": compute_ece_multiclass(p_te_r_raw, test_wt),
        "ref_ece15_calibrated": compute_ece_multiclass(p_te_r_cal, test_wt),
    }

    # FireProt-HF 928 site logits & divergence variants (fall back to unified all_sites cache if split cache absent)
    fp_keys_p = FEAT_DIR / "fireprot_nonhomol_keys.json"
    fp_feat_p = FEAT_DIR / "fireprot_nonhomol_features.npz"
    if fp_keys_p.exists() and fp_feat_p.exists():
        fp_keys = json.load(fp_keys_p.open())
        fp_feat = np.load(fp_feat_p)
        fp_k2i = {k: i for i, k in enumerate(fp_keys)}
        fp_parent_k2i: Dict[Tuple[str, str, str, int], int] = {}
        fp_base_k2i: Dict[Tuple[str, str, int], int] = {}
        for i, k in enumerate(fp_keys):
            parts = k.rsplit("|", 2)
            if len(parts) == 3:
                p_k = Path(parts[0].replace("\\", "/"))
                fp_parent_k2i.setdefault((p_k.parent.name, p_k.name, parts[1], int(parts[2])), i)
                fp_base_k2i.setdefault((p_k.name, parts[1], int(parts[2])), i)
    else:
        fp_feat = all_feat
        fp_k2i, fp_parent_k2i, fp_base_k2i = sk2i, sk_parent_k2i, sk_base_k2i

    fp_ref_logp_all = fp_feat["struct_logp"] if "struct_logp" in fp_feat.files else fp_feat["ms_logp"][:, 2, :]
    fp_idx_928 = [
        _lookup_site_idx(
            fp_k2i,
            fp_parent_k2i,
            fp_base_k2i,
            str(BASE_DIR / "pdb" / "rcsb" / f"{r.pdb_id}.pdb"),
            str(r.chain),
            int(r.pos_idx),
        )
        for _, r in fp_site_df.iterrows()
    ]
    fp_wt_928 = np.array([AA_TO_IDX[r.wt_aa] for _, r in fp_site_df.iterrows()], dtype=np.int64)
    fp_evol_lp = fp_feat["evol_logp"][fp_idx_928].astype(np.float64)
    fp_ref_lp = fp_ref_logp_all[fp_idx_928].astype(np.float64)

    cal_evol_fp_oracle = fit_temperature_nll(fp_evol_lp, fp_wt_928)
    cal_ref_fp_oracle = fit_temperature_nll(fp_ref_lp, fp_wt_928)
    fp_divs = compute_kl_and_divergence_variants(
        fp_evol_lp,
        fp_ref_lp,
        t_evol_mega,
        t_ref_mega,
        cal_evol_fp_oracle["temperature_star"],
        cal_ref_fp_oracle["temperature_star"],
    )
    max_fp_kl_repro_diff = float(np.max(np.abs(fp_divs["kl_raw"] - fp_site_df["kl_evol_struct"].to_numpy())))
    assert max_fp_kl_repro_diff < 1e-5, f"FireProt KL mismatch: {max_fp_kl_repro_diff}"

    p_fp_e0 = np.clip(softmax(fp_evol_lp, axis=-1), 1e-7, 1.0)
    p_fp_r0 = np.clip(softmax(fp_ref_lp, axis=-1), 1e-7, 1.0)
    fp_site_df["kl_raw"] = fp_site_df["kl_evol_struct"].astype(np.float64)
    fp_site_df["kl_cal_megascale_nll"] = fp_divs["kl_cal_megascale_nll"]
    fp_site_df["kl_cal_indomain_nll"] = fp_divs["kl_cal_indomain_nll"]
    fp_site_df["kl_entropy_matched"] = fp_divs["kl_entropy_matched"]
    fp_site_df["js_divergence"] = fp_divs["js_divergence"]
    fp_site_df["H_evol"] = fp_divs["H_evol"]
    fp_site_df["H_ref"] = fp_divs["H_ref"]
    fp_site_df["p_evol_wt"] = p_fp_e0[np.arange(928), fp_wt_928]
    fp_site_df["p_ref_wt"] = p_fp_r0[np.arange(928), fp_wt_928]

    # TP53 194 site logits & divergence variants
    tp_idx_194 = [
        _lookup_site_idx(
            sk2i,
            sk_parent_k2i,
            sk_base_k2i,
            str(BASE_DIR / "pdb" / "rcsb" / "2OCJ.pdb"),
            "A",
            i,
        )
        for i in range(194)
    ]
    tp_evol_lp = all_feat["evol_logp"][tp_idx_194].astype(np.float64)
    tp_ref_lp = all_ref_logp[tp_idx_194].astype(np.float64)
    cal_evol_tp_oracle = fit_temperature_nll(tp_evol_lp, tp_wt_idx)
    cal_ref_tp_oracle = fit_temperature_nll(tp_ref_lp, tp_wt_idx)
    tp_divs = compute_kl_and_divergence_variants(
        tp_evol_lp,
        tp_ref_lp,
        t_evol_mega,
        t_ref_mega,
        cal_evol_tp_oracle["temperature_star"],
        cal_ref_tp_oracle["temperature_star"],
    )
    tp_kl_cached_vs_ssm_max_diff = float(np.max(np.abs(tp_divs["kl_raw"] - tp_site_df["kl_evol_struct"].to_numpy())))
    tp_kl_cached_vs_ssm_r = float(pearsonr(tp_divs["kl_raw"], tp_site_df["kl_evol_struct"].to_numpy())[0])

    p_tp_e0 = np.clip(softmax(tp_evol_lp, axis=-1), 1e-7, 1.0)
    p_tp_r0 = np.clip(softmax(tp_ref_lp, axis=-1), 1e-7, 1.0)
    # Keep canonical manuscript Figure 3b / tp53_domain_frustration.csv vector as primary `kl_raw`,
    # and also store `kl_raw_cached_bf16` + calibrated variants
    tp_site_df["kl_raw"] = tp_site_df["kl_evol_struct"].astype(np.float64)
    tp_site_df["kl_raw_cached_features"] = tp_divs["kl_raw"]
    tp_site_df["kl_cal_megascale_nll"] = tp_divs["kl_cal_megascale_nll"]
    tp_site_df["kl_cal_indomain_nll"] = tp_divs["kl_cal_indomain_nll"]
    tp_site_df["kl_entropy_matched"] = tp_divs["kl_entropy_matched"]
    tp_site_df["js_divergence"] = tp_divs["js_divergence"]
    tp_site_df["H_evol"] = tp_divs["H_evol"]
    tp_site_df["H_ref"] = tp_divs["H_ref"]
    tp_site_df["p_evol_wt"] = p_tp_e0[np.arange(194), tp_wt_idx]
    tp_site_df["p_ref_wt"] = p_tp_r0[np.arange(194), tp_wt_idx]

    # 2. Parse PDB/mmCIF structures, RCSB GraphQL metadata, Shrake-Rupley SASA, B-factors, AWSEM, and MJ96
    fp_prots = sorted(
        fp_site_df[["pdb_id", "chain", "prot_id"]].drop_duplicates().to_dict("records"),
        key=lambda d: d["prot_id"],
    )
    all_prots = fp_prots + [{"pdb_id": "2OCJ", "chain": "A", "prot_id": "2OCJ_A"}]
    graphql_map = fetch_rcsb_quality_metadata([p["pdb_id"] for p in all_prots])

    struct_cache: Dict[str, Dict[str, Any]] = {}
    pyrosetta_jobs: List[Dict[str, Any]] = []

    for p in all_prots:
        pid, ch, prot_id = p["pdb_id"], p["chain"], p["prot_id"]
        pg_check = parse_protein_geometry(str(PDB_RCSB_DIR / f"{pid}.pdb"), ch)
        desc = extract_all_structural_descriptors_for_chain(
            pid, ch, PDB_RCSB_DIR, graphql_map, mj_mat, awsem_params
        )
        assert desc["seq"] == pg_check["seq"], f"Sequence mismatch on {prot_id}"
        struct_cache[prot_id] = desc

        if prot_id == "2OCJ_A":
            pos_list = list(range(194))
        else:
            pos_list = sorted(fp_site_df.loc[fp_site_df["prot_id"] == prot_id, "pos_idx"].astype(int).tolist())

        clean_pdb = PDB_CLEAN_DIR / f"{prot_id}.pdb"
        if not (clean_pdb.exists() and clean_pdb.stat().st_size > 500):
            _write_clean_1toL_single_chain_pdb(PDB_RCSB_DIR / f"{pid}.pdb", ch, clean_pdb)
        assert clean_pdb.exists(), f"Missing clean single-chain PDB: {clean_pdb}"
        pyrosetta_jobs.append(
            {
                "prot_id": prot_id,
                "clean_pdb_path": str(clean_pdb),
                "seq": desc["seq"],
                "positions": pos_list,
            }
        )

    print(f"[1/4] Extracted SASA, B-factors, AWSEM-MD, and MJ96 across {len(all_prots)} structures ({time.time()-t_start:.1f}s)")

    # 3. Run PyRosetta-4 `ref2015` 20-AA all-atom physical frustration across all 928 + 194 = 1,122 sites
    t_pyr = time.time()
    with tempfile.TemporaryDirectory(prefix="r3_m4_pyrosetta_") as tmpd:
        jobs_p = Path(tmpd) / "jobs.json"
        npz_p = Path(tmpd) / "pyrosetta_out.npz"
        jobs_p.write_text(json.dumps(pyrosetta_jobs))
        cmd = [
            args.pyrosetta_python,
            str(Path(__file__).resolve()),
            "--pyrosetta_worker",
            "--jobs_json",
            str(jobs_p),
            "--out_npz",
            str(npz_p),
            "--n_workers",
            str(args.n_workers),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(cmd, check=True, env=env)
        pyr_npz = dict(np.load(npz_p))

    print(f"[2/4] Completed PyRosetta-4 ref2015 20-AA decoy scoring across 1,122 sites ({time.time()-t_pyr:.1f}s)")

    # Attach per-site structural, quality, AWSEM, MJ96, and PyRosetta columns to fp_site_df and tp_site_df
    site_attach_cols = [
        "asa_sr_monomer_A2",
        "asa_sr_holo_A2",
        "r_asa_sr_monomer",
        "r_asa_sr_monomer_empirical_norm",
        "r_asa_sr_holo",
        "bfactor_bb_raw",
        "bfactor_heavy_raw",
        "z_bfactor_bb",
        "z_bfactor_heavy",
        "awsem_density_rho",
        "n_awsem_contacts",
        "F_awsem_singleres_seqw",
        "Z_frust_awsem_singleres_seqw",
        "F_awsem_singleres_unif20",
        "Z_frust_awsem_singleres_unif20",
        "Z_frust_awsem_singleres_noelec",
        "F_awsem_pair_mut_site",
        "Z_frust_awsem_pair_mut_site",
        "F_awsem_config_site",
        "Z_frust_awsem_config_site",
        "frac_highly_frustrated_mut_contacts",
        "frac_highly_frustrated_config_contacts",
        "n_contacts_mj96_heavy5A",
        "Z_frust_mj96_heavy5A",
        "F_mut_mj96_heavy5A",
        "Z_frust_mj96_heavy5A_19decoy",
        "n_contacts_mj96_cb65A",
        "Z_frust_mj96_cb65A",
        "F_mut_mj96_cb65A",
        "Z_frust_mj96_cb65A_19decoy",
    ]

    def _enrich_site_df(df_in: pd.DataFrame) -> pd.DataFrame:
        df = df_in.copy().reset_index(drop=True)
        n_rows = len(df)
        for col in site_attach_cols:
            df[col] = np.nan
        df["experimental_method"] = ""
        df["is_crystal"] = False
        df["is_nmr"] = False
        df["resolution_A"] = np.nan
        df["r_free"] = np.nan
        df["r_work"] = np.nan
        df["has_valid_crystallographic_bfactor"] = False

        z_pyr_rep = np.full(n_rows, np.nan, dtype=np.float64)
        z_pyr_rep_19 = np.full(n_rows, np.nan, dtype=np.float64)
        z_pyr_rep_noref = np.full(n_rows, np.nan, dtype=np.float64)
        z_pyr_raw = np.full(n_rows, np.nan, dtype=np.float64)
        z_pyr_raw_noref = np.full(n_rows, np.nan, dtype=np.float64)

        for r_i, row in df.iterrows():
            pid = str(row["prot_id"])
            pos0 = int(row["pos_idx"])
            wt_i = AA_TO_IDX[str(row["wt_aa"])]
            sc = struct_cache[pid]

            df.at[r_i, "experimental_method"] = sc["experimental_method"]
            df.at[r_i, "is_crystal"] = bool(sc["is_crystal"])
            df.at[r_i, "is_nmr"] = bool(sc["is_nmr"])
            df.at[r_i, "resolution_A"] = sc["resolution_A"] if sc["resolution_A"] is not None else np.nan
            df.at[r_i, "r_free"] = sc["r_free"] if sc["r_free"] is not None else np.nan
            df.at[r_i, "r_work"] = sc["r_work"] if sc["r_work"] is not None else np.nan
            df.at[r_i, "has_valid_crystallographic_bfactor"] = bool(sc["has_valid_crystallographic_bfactor"])
            for col in site_attach_cols:
                df.at[r_i, col] = float(sc[col][pos0])

            p_positions = pyr_npz[f"{pid}__positions"]
            loc_idx = int(np.where(p_positions == pos0)[0][0])
            for arr_key, out_vec, out_19 in [
                ("e_repack_tot", z_pyr_rep, z_pyr_rep_19),
                ("e_repack_noref", z_pyr_rep_noref, None),
                ("e_raw_tot", z_pyr_raw, None),
                ("e_raw_noref", z_pyr_raw_noref, None),
            ]:
                e20 = pyr_npz[f"{pid}__{arr_key}"][loc_idx]
                sd20 = float(np.std(e20, ddof=0))
                if sd20 > 1e-12:
                    out_vec[r_i] = (float(e20[wt_i]) - float(np.mean(e20))) / sd20
                if out_19 is not None:
                    dec19 = np.delete(e20, wt_i)
                    sd19 = float(np.std(dec19, ddof=0))
                    if sd19 > 1e-12:
                        out_19[r_i] = (float(e20[wt_i]) - float(np.mean(dec19))) / sd19

        df["Z_frust_rosetta_ref2015"] = z_pyr_rep
        df["F_phys_rosetta_ref2015"] = -z_pyr_rep
        df["Z_frust_rosetta_ref2015_19decoy"] = z_pyr_rep_19
        df["Z_frust_rosetta_phys_noref"] = z_pyr_rep_noref
        df["F_phys_rosetta_phys_noref"] = -z_pyr_rep_noref
        df["Z_frust_rosetta_rawenv"] = z_pyr_raw
        df["F_phys_rosetta_rawenv"] = -z_pyr_raw
        df["Z_frust_rosetta_rawenv_noref"] = z_pyr_raw_noref
        return df

    fp_sites = _enrich_site_df(fp_site_df)
    tp_sites = _enrich_site_df(tp_site_df)

    # ==========================================================================
    # VALIDATION A: Association Between D_KL (Raw & Calibrated) and Physical Frustration
    # ==========================================================================
    phys_metrics = [
        ("rosetta_ref2015_allatom", "Z_frust_rosetta_ref2015", "F_phys_rosetta_ref2015"),
        ("rosetta_phys_noref_allatom", "Z_frust_rosetta_phys_noref", "F_phys_rosetta_phys_noref"),
        ("rosetta_rawenv_allatom", "Z_frust_rosetta_rawenv", "F_phys_rosetta_rawenv"),
        ("awsem_singleres_seqw", "Z_frust_awsem_singleres_seqw", "F_awsem_singleres_seqw"),
        ("awsem_singleres_unif20", "Z_frust_awsem_singleres_unif20", "F_awsem_singleres_unif20"),
        ("awsem_pair_mutational", "Z_frust_awsem_pair_mut_site", "F_awsem_pair_mut_site"),
        ("awsem_configurational", "Z_frust_awsem_config_site", "F_awsem_config_site"),
        ("mj96_heavy5A", "Z_frust_mj96_heavy5A", "F_mut_mj96_heavy5A"),
        ("mj96_cb65A", "Z_frust_mj96_cb65A", "F_mut_mj96_cb65A"),
    ]

    def _run_validation_a_cohort(df_coh: pd.DataFrame, cohort_label: str) -> Dict[str, Any]:
        h_med = float(np.median(df_coh["H_evol"]))
        conserved_mask = (df_coh["H_evol"] <= h_med).to_numpy()
        clusters = df_coh["prot_id"].to_numpy()

        assoc_all: Dict[str, Any] = {}
        assoc_conserved: Dict[str, Any] = {}
        regime_contrasts: Dict[str, Any] = {}
        functional_vs_core_physical: Dict[str, Any] = {}

        is_func = df_coh["is_functional_site"].to_numpy(dtype=bool)
        if "site_class" in df_coh.columns:
            is_core = (df_coh["site_class"] == "Buried_Structural_Core").to_numpy()
        else:
            is_core = (df_coh["region_class"] == "Buried_Structural_Core").to_numpy()

        for m_name, z_col, f_col in phys_metrics:
            zv = df_coh[z_col].to_numpy(dtype=np.float64)
            fv = df_coh[f_col].to_numpy(dtype=np.float64)

            assoc_all[m_name] = {
                "vs_kl_raw": correlation_with_cluster_bootstrap(
                    df_coh["kl_raw"].to_numpy(), zv, clusters, expected_sign=1, n_boot=args.n_boot, seed=args.seed
                ),
                "vs_kl_cal_megascale_nll": correlation_with_cluster_bootstrap(
                    df_coh["kl_cal_megascale_nll"].to_numpy(), zv, clusters, expected_sign=1, n_boot=args.n_boot, seed=args.seed
                ),
                "vs_kl_cal_indomain_nll": correlation_with_cluster_bootstrap(
                    df_coh["kl_cal_indomain_nll"].to_numpy(), zv, clusters, expected_sign=1, n_boot=args.n_boot, seed=args.seed
                ),
                "vs_js_divergence": correlation_with_cluster_bootstrap(
                    df_coh["js_divergence"].to_numpy(), zv, clusters, expected_sign=1, n_boot=args.n_boot, seed=args.seed
                ),
            }

            assoc_conserved[m_name] = {
                "h_evol_threshold_median": h_med,
                "vs_kl_raw": correlation_with_cluster_bootstrap(
                    df_coh["kl_raw"].to_numpy()[conserved_mask],
                    zv[conserved_mask],
                    clusters[conserved_mask],
                    expected_sign=1,
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "vs_kl_cal_megascale_nll": correlation_with_cluster_bootstrap(
                    df_coh["kl_cal_megascale_nll"].to_numpy()[conserved_mask],
                    zv[conserved_mask],
                    clusters[conserved_mask],
                    expected_sign=1,
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
            }

            # Compare D_KL and ESFD gate alpha_WT across physically frustrated vs minimally frustrated loci:
            # (i) Canonical Ferreiro-Wolynes cutoffs (F < -1.0 highly frustrated vs F > +0.78 minimally frustrated;
            #     plus F < 0 frustrated vs F > +0.78 minimally frustrated when F < -1.0 is sparse)
            # (ii) Quartile contrast (top quartile Q75 Z_frust vs bottom quartile Q25 Z_frust)
            valid_f = np.isfinite(fv)
            high_fw = valid_f & (fv < -1.0)
            frust_neg_fw = valid_f & (fv < 0.0)
            min_fw = valid_f & (fv > 0.78)
            q75_z = float(np.nanpercentile(zv, 75))
            q25_z = float(np.nanpercentile(zv, 25))
            top_q = valid_f & (zv >= q75_z)
            bot_q = valid_f & (zv <= q25_z)

            regime_contrasts[m_name] = {
                "canonical_FW_F_lt_minus1_vs_F_gt_0p78_kl_raw": two_group_comparison(
                    df_coh["kl_raw"].to_numpy()[high_fw],
                    df_coh["kl_raw"].to_numpy()[min_fw],
                    clusters[high_fw],
                    clusters[min_fw],
                    alternative="greater",
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "canonical_FW_F_lt_minus1_vs_F_gt_0p78_kl_cal_megascale": two_group_comparison(
                    df_coh["kl_cal_megascale_nll"].to_numpy()[high_fw],
                    df_coh["kl_cal_megascale_nll"].to_numpy()[min_fw],
                    clusters[high_fw],
                    clusters[min_fw],
                    alternative="greater",
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "frustrated_F_lt_0_vs_minimal_F_gt_0p78_kl_raw": two_group_comparison(
                    df_coh["kl_raw"].to_numpy()[frust_neg_fw],
                    df_coh["kl_raw"].to_numpy()[min_fw],
                    clusters[frust_neg_fw],
                    clusters[min_fw],
                    alternative="greater",
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "upper_vs_lower_quartile_Z_frust_kl_raw": two_group_comparison(
                    df_coh["kl_raw"].to_numpy()[top_q],
                    df_coh["kl_raw"].to_numpy()[bot_q],
                    clusters[top_q],
                    clusters[bot_q],
                    alternative="greater",
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "upper_vs_lower_quartile_Z_frust_alpha_wt_attenuation": two_group_comparison(
                    df_coh["alpha_wt"].to_numpy()[bot_q],
                    df_coh["alpha_wt"].to_numpy()[top_q],
                    clusters[bot_q],
                    clusters[top_q],
                    alternative="greater",
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
            }

            functional_vs_core_physical[m_name] = two_group_comparison(
                zv[is_func],
                zv[is_core],
                clusters[is_func],
                clusters[is_core],
                alternative="greater",
                n_boot=args.n_boot,
                seed=args.seed,
            )

        return {
            "cohort": cohort_label,
            "n_sites": int(len(df_coh)),
            "n_proteins": int(df_coh["prot_id"].nunique()),
            "correlations_all_sites": assoc_all,
            "correlations_evolutionarily_conserved_half": assoc_conserved,
            "physical_frustration_regime_contrasts": regime_contrasts,
            "physical_frustration_functional_vs_buried_core": functional_vs_core_physical,
        }

    val_a_fireprot = _run_validation_a_cohort(fp_sites, "FireProt_HF_928_sites_70_proteins")
    val_a_tp53 = _run_validation_a_cohort(tp_sites, "TP53_2OCJ_A_194_domain_sites")

    # ==========================================================================
    # VALIDATION B: Experimentally Characterized Stability-Function Trade-Off Loci
    # ==========================================================================
    # Aggregate experimental mutation outcomes onto the 928 unique FireProt-HF sites
    fp_site_exp = (
        fp_mut_df.groupby(["prot_id", "pos_idx"], as_index=False)
        .agg(
            n_exp_variants=("ddG", "count"),
            min_ddG_exp=("ddG", "min"),
            mean_ddG_exp=("ddG", "mean"),
            max_ddG_exp=("ddG", "max"),
            mean_zs_esm2_3b=("pred_zs_esm2_3b", "mean"),
            mean_abs_err_thermostate=("ddG_pred", lambda s: np.nan),
        )
    )
    # Compute per-site mean absolute prediction error for ThermoState vs no_esfd_gateonly vs seq_only
    fp_mut_df["abs_err_full"] = np.abs(fp_mut_df["ddG_pred"] - fp_mut_df["ddG"])
    fp_mut_df["abs_err_no_esfd_gate"] = np.abs(fp_mut_df["pred_no_esfd_gateonly"] - fp_mut_df["ddG"])
    fp_mut_df["abs_err_seq_only"] = np.abs(fp_mut_df["pred_seq_only"] - fp_mut_df["ddG"])
    site_errs = (
        fp_mut_df.groupby(["prot_id", "pos_idx"], as_index=False)
        .agg(
            mae_thermostate_full=("abs_err_full", "mean"),
            mae_no_esfd_gate=("abs_err_no_esfd_gate", "mean"),
            mae_seq_only=("abs_err_seq_only", "mean"),
        )
    )
    fp_sites_b = fp_sites.merge(fp_site_exp.drop(columns=["mean_abs_err_thermostate"]), on=["prot_id", "pos_idx"]).merge(
        site_errs, on=["prot_id", "pos_idx"]
    )

    h_med_fp = float(np.median(fp_sites_b["H_evol"]))
    h_q33_fp = float(np.quantile(fp_sites_b["H_evol"], 1.0 / 3.0))

    def _summarize_tradeoff_contrast(
        df_pool: pd.DataFrame,
        mask_tradeoff: np.ndarray,
        mask_destab: np.ndarray,
        label: str,
    ) -> Dict[str, Any]:
        c_arr = df_pool["prot_id"].to_numpy()
        d_to = df_pool.loc[mask_tradeoff]
        d_de = df_pool.loc[mask_destab]
        return {
            "definition": label,
            "n_tradeoff": int(np.sum(mask_tradeoff)),
            "n_tradeoff_proteins": int(d_to["prot_id"].nunique()),
            "n_destabilizing_control": int(np.sum(mask_destab)),
            "n_destabilizing_proteins": int(d_de["prot_id"].nunique()),
            "kl_raw_discrimination": two_group_comparison(
                df_pool["kl_raw"].to_numpy()[mask_tradeoff],
                df_pool["kl_raw"].to_numpy()[mask_destab],
                c_arr[mask_tradeoff],
                c_arr[mask_destab],
                alternative="greater",
                n_boot=args.n_boot,
                seed=args.seed,
            ),
            "kl_cal_megascale_discrimination": two_group_comparison(
                df_pool["kl_cal_megascale_nll"].to_numpy()[mask_tradeoff],
                df_pool["kl_cal_megascale_nll"].to_numpy()[mask_destab],
                c_arr[mask_tradeoff],
                c_arr[mask_destab],
                alternative="greater",
                n_boot=args.n_boot,
                seed=args.seed,
            ),
            "esfd_alpha_wt_attenuation_destab_gt_tradeoff": two_group_comparison(
                df_pool["alpha_wt"].to_numpy()[mask_destab],
                df_pool["alpha_wt"].to_numpy()[mask_tradeoff],
                c_arr[mask_destab],
                c_arr[mask_tradeoff],
                alternative="greater",
                n_boot=args.n_boot,
                seed=args.seed,
            ),
            "physical_rosetta_ref2015_Z_frust": two_group_comparison(
                df_pool["Z_frust_rosetta_ref2015"].to_numpy()[mask_tradeoff],
                df_pool["Z_frust_rosetta_ref2015"].to_numpy()[mask_destab],
                c_arr[mask_tradeoff],
                c_arr[mask_destab],
                alternative="greater",
                n_boot=args.n_boot,
                seed=args.seed,
            ),
            "physical_awsem_singleres_Z_frust": two_group_comparison(
                df_pool["Z_frust_awsem_singleres_seqw"].to_numpy()[mask_tradeoff],
                df_pool["Z_frust_awsem_singleres_seqw"].to_numpy()[mask_destab],
                c_arr[mask_tradeoff],
                c_arr[mask_destab],
                alternative="greater",
                n_boot=args.n_boot,
                seed=args.seed,
            ),
            "physical_mj96_heavy5A_Z_frust": two_group_comparison(
                df_pool["Z_frust_mj96_heavy5A"].to_numpy()[mask_tradeoff],
                df_pool["Z_frust_mj96_heavy5A"].to_numpy()[mask_destab],
                c_arr[mask_tradeoff],
                c_arr[mask_destab],
                alternative="greater",
                n_boot=args.n_boot,
                seed=args.seed,
            ),
            "tradeoff_mean_ddG_exp": float(d_to["min_ddG_exp"].mean()) if "min_ddG_exp" in d_to else float(d_to["ddG"].mean()),
            "destab_mean_ddG_exp": float(d_de["min_ddG_exp"].mean()) if "min_ddG_exp" in d_de else float(d_de["ddG"].mean()),
        }

    cons_half = (fp_sites_b["H_evol"] <= h_med_fp).to_numpy()
    cons_q33 = (fp_sites_b["H_evol"] <= h_q33_fp).to_numpy()
    cons_pwt80 = (fp_sites_b["p_evol_wt"] >= 0.80).to_numpy()
    is_func_s = fp_sites_b["is_functional_site"].to_numpy(dtype=bool)
    is_core_s = (fp_sites_b["site_class"] == "Buried_Structural_Core").to_numpy()
    min_ddg = fp_sites_b["min_ddG_exp"].to_numpy()
    mean_ddg = fp_sites_b["mean_ddG_exp"].to_numpy()

    fireprot_site_tradeoffs = {
        "conservation_thresholds": {
            "H_evol_median_nats": h_med_fp,
            "H_evol_top_tertile_Q33_nats": h_q33_fp,
            "p_evol_wt_strict": 0.80,
        },
        "primary_conserved_half_stabilizing_le0_vs_destabilizing_gt1_min_ddG": _summarize_tradeoff_contrast(
            fp_sites_b,
            cons_half & (min_ddg <= 0.0),
            cons_half & (min_ddg > 1.0),
            "Conserved sites (H_evol <= median): stabilizing trade-off (min ddG_exp <= 0.0) vs destabilizing (min ddG_exp > +1.0)",
        ),
        "primary_conserved_half_neutral_stabilizing_le0p5_vs_destabilizing_gt1_min_ddG": _summarize_tradeoff_contrast(
            fp_sites_b,
            cons_half & (min_ddg <= 0.5),
            cons_half & (min_ddg > 1.0),
            "Conserved sites (H_evol <= median): neutral/stabilizing trade-off (min ddG_exp <= +0.5) vs destabilizing (min ddG_exp > +1.0)",
        ),
        "sensitivity_site_mean_ddG_conserved_half_le0_vs_gt1": _summarize_tradeoff_contrast(
            fp_sites_b,
            cons_half & (mean_ddg <= 0.0),
            cons_half & (mean_ddg > 1.0),
            "Conserved sites (H_evol <= median): site-mean ddG_exp <= 0.0 vs site-mean ddG_exp > +1.0",
        ),
        "sensitivity_top_tertile_conserved_Q33_stabilizing_le0_vs_destabilizing_gt1": _summarize_tradeoff_contrast(
            fp_sites_b,
            cons_q33 & (min_ddg <= 0.0),
            cons_q33 & (min_ddg > 1.0),
            "Top-tertile conserved sites (H_evol <= Q33): stabilizing trade-off (min ddG_exp <= 0.0) vs destabilizing (min ddG_exp > +1.0)",
        ),
        "sensitivity_p_evol_wt_ge0p80_stabilizing_le0_vs_destabilizing_gt1": _summarize_tradeoff_contrast(
            fp_sites_b,
            cons_pwt80 & (min_ddg <= 0.0),
            cons_pwt80 & (min_ddg > 1.0),
            "Strictly conserved WT sites (p_evol(WT) >= 0.80): stabilizing trade-off (min ddG_exp <= 0.0) vs destabilizing (min ddG_exp > +1.0)",
        ),
        "annotated_functional_tradeoff_le0p5_vs_conserved_buried_core_destab_gt1": _summarize_tradeoff_contrast(
            fp_sites_b,
            cons_half & is_func_s & (min_ddg <= 0.5),
            cons_half & is_core_s & (min_ddg > 1.0),
            "Conserved annotated catalytic/ligand trade-off sites (ddG_exp <= +0.5) vs conserved buried core destabilizing sites (ddG_exp > +1.0)",
        ),
        "within_conserved_functional_sites_tradeoff_le0p5_vs_destab_gt1": _summarize_tradeoff_contrast(
            fp_sites_b,
            cons_half & is_func_s & (min_ddg <= 0.5),
            cons_half & is_func_s & (min_ddg > 1.0),
            "Within conserved annotated functional pockets: neutral/stabilizing trade-off (<= +0.5) vs destabilizing (> +1.0)",
        ),
        "continuous_ddG_vs_kl_within_conserved_half": correlation_with_cluster_bootstrap(
            fp_sites_b.loc[cons_half, "kl_raw"].to_numpy(),
            -fp_sites_b.loc[cons_half, "min_ddG_exp"].to_numpy(),
            fp_sites_b.loc[cons_half, "prot_id"].to_numpy(),
            expected_sign=1,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
    }

    # Variant-level FireProt-HF (1,696 variants, clustered by 70 proteins)
    fp_mut_enriched = fp_mut_df.merge(
        fp_sites[
            [
                "prot_id",
                "pos_idx",
                "kl_raw",
                "kl_cal_megascale_nll",
                "H_evol",
                "p_evol_wt",
                "Z_frust_rosetta_ref2015",
                "Z_frust_awsem_singleres_seqw",
                "Z_frust_mj96_heavy5A",
            ]
        ],
        on=["prot_id", "pos_idx"],
    )
    vm_cons = (fp_mut_enriched["H_evol"] <= h_med_fp).to_numpy()
    vm_ddg = fp_mut_enriched["ddG"].to_numpy()
    fireprot_variant_tradeoffs = {
        "conserved_variants_stabilizing_le0_vs_destabilizing_gt1": _summarize_tradeoff_contrast(
            fp_mut_enriched,
            vm_cons & (vm_ddg <= 0.0),
            vm_cons & (vm_ddg > 1.0),
            "Variant-level conserved substitutions (H_evol <= site median): stabilizing (ddG_exp <= 0.0) vs destabilizing (ddG_exp > +1.0)",
        ),
        "conserved_variants_neutral_stabilizing_le0p5_vs_destabilizing_gt1": _summarize_tradeoff_contrast(
            fp_mut_enriched,
            vm_cons & (vm_ddg <= 0.5),
            vm_cons & (vm_ddg > 1.0),
            "Variant-level conserved substitutions (H_evol <= site median): neutral/stabilizing (ddG_exp <= +0.5) vs destabilizing (ddG_exp > +1.0)",
        ),
    }

    # TP53 experimental stability-function trade-off analysis (42 variants across 37 sites)
    tp_mut_enriched = tp_mut_df.merge(
        tp_sites[
            [
                "pos_idx",
                "kl_raw",
                "kl_cal_megascale_nll",
                "H_evol",
                "p_evol_wt",
                "r_asa_sr_monomer",
                "Z_frust_rosetta_ref2015",
                "Z_frust_awsem_singleres_seqw",
                "Z_frust_mj96_heavy5A",
            ]
        ],
        on="pos_idx",
    )
    h_med_tp = float(np.median(tp_sites["H_evol"]))
    tp_cons_or_func = ((tp_mut_enriched["H_evol"] <= h_med_tp) | (tp_mut_enriched["region_class"] == "Functional_DNA_Zn_Site")).to_numpy()
    tp_strict_cons = (tp_mut_enriched["H_evol"] <= h_med_tp).to_numpy()
    tp_ddg = tp_mut_enriched["ddG"].to_numpy()

    tp53_tradeoffs = {
        "tp53_domain_H_evol_median_nats": h_med_tp,
        "conserved_or_DNA_Zn_neutral_stabilizing_le0p5_vs_destabilizing_gt1": _summarize_tradeoff_contrast(
            tp_mut_enriched,
            tp_cons_or_func & (tp_ddg <= 0.5),
            tp_cons_or_func & (tp_ddg > 1.0),
            "TP53 conserved or DNA/Zn variants: neutral/stabilizing trade-off & rescue (ddG_exp <= +0.5) vs destabilizing (ddG_exp > +1.0)",
        ),
        "strict_conserved_H_le_median_neutral_stabilizing_le0p5_vs_destabilizing_gt1": _summarize_tradeoff_contrast(
            tp_mut_enriched,
            tp_strict_cons & (tp_ddg <= 0.5),
            tp_strict_cons & (tp_ddg > 1.0),
            "TP53 strictly conserved variants (H_evol <= domain median): neutral/stabilizing (ddG_exp <= +0.5) vs destabilizing (ddG_exp > +1.0)",
        ),
        "conserved_or_DNA_Zn_stabilizing_le0_vs_destabilizing_gt1": _summarize_tradeoff_contrast(
            tp_mut_enriched,
            tp_cons_or_func & (tp_ddg <= 0.0),
            tp_cons_or_func & (tp_ddg > 1.0),
            "TP53 conserved or DNA/Zn variants: strictly stabilizing (ddG_exp <= 0.0) vs destabilizing (ddG_exp > +1.0)",
        ),
    }

    # Representative experimentally characterized biophysical trade-off & core exemplars
    top_fp_tradeoff_rows = (
        fp_mut_enriched.loc[vm_cons & (fp_mut_enriched["ddG"] <= -1.0)]
        .sort_values(["kl_raw", "ddG"], ascending=[False, True])
        .drop_duplicates(subset=["prot_id", "pos_idx"])
        .head(10)
    )
    exemplar_fireprot = [
        {
            "prot_id": str(r.prot_id),
            "protein_name": str(r.protein_name),
            "mutation": f"{r.wt_aa}{r.res_id_pdb}{r.mt_aa}",
            "site_class": str(r.site_class),
            "is_functional_site": bool(r.is_functional_site),
            "ddG_exp_kcal_mol": float(r.ddG),
            "ddG_pred_thermostate": float(r.ddG_pred),
            "zs_esm2_3b_score": float(r.pred_zs_esm2_3b),
            "H_evol_nats": float(r.H_evol),
            "D_KL_raw_nats": float(r.kl_raw),
            "D_KL_cal_megascale_nats": float(r.kl_cal_megascale_nll),
            "alpha_wt": float(r.alpha_wt),
            "Z_frust_rosetta_ref2015": float(r.Z_frust_rosetta_ref2015),
            "Z_frust_awsem_singleres": float(r.Z_frust_awsem_singleres_seqw),
        }
        for _, r in top_fp_tradeoff_rows.iterrows()
    ]

    tp_key_muts = ["N239Y", "R273H", "T123A", "M133L", "N268D", "R248Q", "C242S", "V143A", "Y220C", "I195T", "F134L", "P151S"]
    exemplar_tp53 = []
    for m_lbl in tp_key_muts:
        sub_m = tp_mut_enriched.loc[tp_mut_enriched["mut_pdb"] == m_lbl]
        if len(sub_m) == 1:
            r = sub_m.iloc[0]
            exemplar_tp53.append(
                {
                    "mutation": str(r.mut_pdb),
                    "region_class": str(r.region_class),
                    "ddG_exp_kcal_mol": float(r.ddG),
                    "ddG_pred_thermostate": float(r.ddG_pred),
                    "zs_esm2_3b_score": float(r.zs_esm2_3b),
                    "H_evol_nats": float(r.H_evol),
                    "D_KL_raw_nats": float(r.kl_raw),
                    "D_KL_cal_megascale_nats": float(r.kl_cal_megascale_nll),
                    "alpha_wt": float(r.alpha_wt),
                    "Z_frust_rosetta_ref2015": float(r.Z_frust_rosetta_ref2015),
                    "Z_frust_awsem_singleres": float(r.Z_frust_awsem_singleres_seqw),
                }
            )

    # ==========================================================================
    # VALIDATION C: Structural Quality, Calibration, & Exposure Confounder Control
    # ==========================================================================
    fp_reg = fp_sites_b.copy()
    fp_reg["is_func_num"] = fp_reg["is_functional_site"].astype(np.float64)
    fp_reg["is_nmr_num"] = fp_reg["is_nmr"].astype(np.float64)
    fp_reg["neg_min_ddG_exp"] = -fp_reg["min_ddG_exp"].astype(np.float64)
    fp_reg["is_stabilizing_tradeoff_num"] = ((fp_reg["H_evol"] <= h_med_fp) & (fp_reg["min_ddG_exp"] <= 0.0)).astype(np.float64)

    # Summarize structural quality strata across the 70 FireProt-HF structures
    prot_meta_rows = [struct_cache[p["prot_id"]] for p in fp_prots]
    n_cryst_prots = sum(1 for x in prot_meta_rows if x["is_crystal"])
    n_nmr_prots = sum(1 for x in prot_meta_rows if x["is_nmr"])
    n_valid_bfac_prots = sum(1 for x in prot_meta_rows if x["has_valid_crystallographic_bfactor"])
    n_rwork_prots = sum(1 for x in prot_meta_rows if x["r_work"] is not None)
    n_rfree_prots = sum(1 for x in prot_meta_rows if x["r_free"] is not None)
    res_vals = [x["resolution_A"] for x in prot_meta_rows if x["resolution_A"] is not None]
    rfree_vals = [x["r_free"] for x in prot_meta_rows if x["r_free"] is not None]
    rwork_vals = [x["r_work"] for x in prot_meta_rows if x["r_work"] is not None]
    constant_b_crystals = [
        x["pdb_id"] + "_" + x["requested_chain"]
        for x in prot_meta_rows
        if x["is_crystal"] and not x["has_valid_crystallographic_bfactor"]
    ]
    nmr_prots_list = [x["pdb_id"] + "_" + x["requested_chain"] for x in prot_meta_rows if x["is_nmr"]]

    # Partial Spearman & Partial Pearson correlations on the 59-crystal complete quality cohort
    cryst_bfac_df = fp_reg.loc[fp_reg["has_valid_crystallographic_bfactor"]].copy().reset_index(drop=True)
    cryst_bfac_conserved = cryst_bfac_df.loc[cryst_bfac_df["H_evol"] <= h_med_fp].copy().reset_index(drop=True)

    partial_corrs = {
        "functional_site_vs_kl_raw_ctrl_rASA_ZB_Resolution_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "is_func_num", "kl_raw", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
        "functional_site_vs_kl_raw_ctrl_rASA_ZB_Resolution_pearson": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "is_func_num", "kl_raw", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A"],
            method="pearson", n_boot=args.n_boot, seed=args.seed,
        ),
        "functional_site_vs_kl_raw_ctrl_rASA_ZB_Resolution_Hevol_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "is_func_num", "kl_raw", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
        "functional_site_vs_kl_cal_megascale_ctrl_rASA_ZB_Resolution_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "is_func_num", "kl_cal_megascale_nll", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
        "rosetta_ref2015_Z_frust_vs_kl_raw_ctrl_rASA_ZB_Resolution_Hevol_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "Z_frust_rosetta_ref2015", "kl_raw", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
        "rosetta_ref2015_Z_frust_vs_kl_raw_ctrl_rASA_ZB_Resolution_Hevol_pearson": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "Z_frust_rosetta_ref2015", "kl_raw", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            method="pearson", n_boot=args.n_boot, seed=args.seed,
        ),
        "awsem_singleres_Z_frust_vs_kl_raw_ctrl_rASA_ZB_Resolution_Hevol_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "Z_frust_awsem_singleres_seqw", "kl_raw", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
        "mj96_heavy5A_Z_frust_vs_kl_raw_ctrl_rASA_ZB_Resolution_Hevol_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "Z_frust_mj96_heavy5A", "kl_raw", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
        "rosetta_ref2015_Z_frust_vs_kl_cal_megascale_ctrl_rASA_ZB_Resolution_Hevol_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "Z_frust_rosetta_ref2015", "kl_cal_megascale_nll", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
        "conserved_tradeoff_neg_min_ddG_vs_kl_raw_ctrl_rASA_ZB_Resolution_Hevol_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_conserved, "neg_min_ddG_exp", "kl_raw", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
        "conserved_tradeoff_neg_min_ddG_vs_kl_cal_ctrl_rASA_ZB_Resolution_Hevol_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_conserved, "neg_min_ddG_exp", "kl_cal_megascale_nll", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
        "rfree_subset_functional_site_vs_kl_raw_ctrl_rASA_ZB_Resolution_Rfree_spearman": partial_correlation_with_cluster_bootstrap(
            cryst_bfac_df, "is_func_num", "kl_raw", ["r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "r_free"],
            method="spearman", n_boot=args.n_boot, seed=args.seed,
        ),
    }

    # Multivariable Protein-Cluster-Robust OLS & Within-Protein Fixed-Effects Regressions
    ols_models = {
        "M1_all70_prots_928sites_rosetta_rASA_isNMR_Hevol": fit_clustered_ols(
            fp_reg,
            "kl_raw",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "is_nmr_num", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M2_61crystals_resolution_rosetta_rASA_Hevol": fit_clustered_ols(
            fp_reg.loc[fp_reg["is_crystal"]],
            "kl_raw",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "resolution_A", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M3a_59crystals_primary_quality_ctrl_without_Hevol": fit_clustered_ols(
            cryst_bfac_df,
            "kl_raw",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "z_bfactor_bb", "resolution_A"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M3b_59crystals_primary_quality_ctrl_with_Hevol": fit_clustered_ols(
            cryst_bfac_df,
            "kl_raw",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M3c_59crystals_awsem_singleres_with_Hevol": fit_clustered_ols(
            cryst_bfac_df,
            "kl_raw",
            ["is_func_num", "Z_frust_awsem_singleres_seqw", "r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M3d_59crystals_allheavy_bfactor_holo_rASA_sensitivity": fit_clustered_ols(
            cryst_bfac_df,
            "kl_raw",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_holo", "z_bfactor_heavy", "resolution_A", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M4a_crystals_with_Rwork_ZB_Resolution": fit_clustered_ols(
            cryst_bfac_df,
            "kl_raw",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "r_work", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M4b_crystals_with_Rfree_ZB_Resolution": fit_clustered_ols(
            cryst_bfac_df,
            "kl_raw",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "r_free", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M5a_all70_within_protein_fixed_effects_rosetta_rASA_Hevol": fit_clustered_ols(
            fp_reg,
            "kl_raw",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "H_evol"],
            absorb_protein_fe=True,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M5b_59crystals_within_protein_fixed_effects_rosetta_rASA_ZB_Hevol": fit_clustered_ols(
            cryst_bfac_df,
            "kl_raw",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "z_bfactor_bb", "H_evol"],
            absorb_protein_fe=True,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M6a_calibrated_KL_megascale_59crystals_primary_ctrl": fit_clustered_ols(
            cryst_bfac_df,
            "kl_cal_megascale_nll",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M6b_calibrated_KL_indomain_oracle_59crystals_primary_ctrl": fit_clustered_ols(
            cryst_bfac_df,
            "kl_cal_indomain_nll",
            ["is_func_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "M7_conserved_sites_tradeoff_effect_ctrl_quality_exposure_calibration": fit_clustered_ols(
            cryst_bfac_conserved,
            "kl_cal_megascale_nll",
            ["is_stabilizing_tradeoff_num", "Z_frust_rosetta_ref2015", "r_asa_sr_monomer", "z_bfactor_bb", "resolution_A", "H_evol"],
            absorb_protein_fe=False,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
    }

    # Also test bivariate association of crystallographic resolution & B-factor with D_KL directly
    direct_quality_checks = {
        "resolution_vs_kl_raw_61crystals": correlation_with_cluster_bootstrap(
            fp_reg.loc[fp_reg["is_crystal"], "resolution_A"].to_numpy(),
            fp_reg.loc[fp_reg["is_crystal"], "kl_raw"].to_numpy(),
            fp_reg.loc[fp_reg["is_crystal"], "prot_id"].to_numpy(),
            expected_sign=1,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "r_free_vs_kl_raw_24crystals": correlation_with_cluster_bootstrap(
            fp_reg["r_free"].to_numpy(),
            fp_reg["kl_raw"].to_numpy(),
            fp_reg["prot_id"].to_numpy(),
            expected_sign=1,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "z_bfactor_bb_vs_kl_raw_59crystals": correlation_with_cluster_bootstrap(
            cryst_bfac_df["z_bfactor_bb"].to_numpy(),
            cryst_bfac_df["kl_raw"].to_numpy(),
            cryst_bfac_df["prot_id"].to_numpy(),
            expected_sign=1,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "r_asa_sr_monomer_vs_kl_raw_all70": correlation_with_cluster_bootstrap(
            fp_reg["r_asa_sr_monomer"].to_numpy(),
            fp_reg["kl_raw"].to_numpy(),
            fp_reg["prot_id"].to_numpy(),
            expected_sign=1,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        "r_asa_sr_monomer_vs_rsa_proxy_all70": correlation_with_cluster_bootstrap(
            fp_reg["r_asa_sr_monomer"].to_numpy(),
            fp_reg["rsa_proxy"].to_numpy(),
            fp_reg["prot_id"].to_numpy(),
            expected_sign=1,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
    }

    # TP53 single-crystal confounder check (2OCJ chain A, 2.05 A X-ray, R-free = 0.246)
    tp_reg = tp_sites.copy()
    tp_reg["is_func_num"] = tp_reg["is_functional_site"].astype(np.float64)
    tp53_confounder_checks = {
        "pdb_id": "2OCJ_A",
        "experimental_method": struct_cache["2OCJ_A"]["experimental_method"],
        "resolution_A": struct_cache["2OCJ_A"]["resolution_A"],
        "r_free": struct_cache["2OCJ_A"]["r_free"],
        "r_work": struct_cache["2OCJ_A"]["r_work"],
        "partial_spearman_functional_vs_kl_raw_ctrl_rASA_ZB": (
            lambda sub: {
                "n_sites": len(sub),
                "partial_spearman": float(
                    np.corrcoef(
                        rankdata(sub["is_func_num"])
                        - np.column_stack([np.ones(len(sub)), rankdata(sub["r_asa_sr_monomer"]), rankdata(sub["z_bfactor_bb"])])
                        @ np.linalg.lstsq(
                            np.column_stack([np.ones(len(sub)), rankdata(sub["r_asa_sr_monomer"]), rankdata(sub["z_bfactor_bb"])]),
                            rankdata(sub["is_func_num"]),
                            rcond=None,
                        )[0],
                        rankdata(sub["kl_raw"])
                        - np.column_stack([np.ones(len(sub)), rankdata(sub["r_asa_sr_monomer"]), rankdata(sub["z_bfactor_bb"])])
                        @ np.linalg.lstsq(
                            np.column_stack([np.ones(len(sub)), rankdata(sub["r_asa_sr_monomer"]), rankdata(sub["z_bfactor_bb"])]),
                            rankdata(sub["kl_raw"]),
                            rcond=None,
                        )[0],
                    )[0, 1]
                ),
            }
        )(tp_reg),
        "partial_spearman_rosetta_ref2015_vs_kl_raw_ctrl_rASA_ZB_Hevol": (
            lambda sub: (
                lambda rx, ry: {
                    "n_sites": len(sub),
                    "partial_spearman": float(np.corrcoef(rx, ry)[0, 1]),
                    "p_two_sided": float(
                        2.0
                        * student_t.sf(
                            abs(np.corrcoef(rx, ry)[0, 1])
                            * math.sqrt((len(sub) - 5) / max(1e-15, 1.0 - np.corrcoef(rx, ry)[0, 1] ** 2)),
                            df=len(sub) - 5,
                        )
                    ),
                }
            )(
                rankdata(sub["Z_frust_rosetta_ref2015"])
                - np.column_stack(
                    [np.ones(len(sub)), rankdata(sub["r_asa_sr_monomer"]), rankdata(sub["z_bfactor_bb"]), rankdata(sub["H_evol"])]
                )
                @ np.linalg.lstsq(
                    np.column_stack(
                        [np.ones(len(sub)), rankdata(sub["r_asa_sr_monomer"]), rankdata(sub["z_bfactor_bb"]), rankdata(sub["H_evol"])]
                    ),
                    rankdata(sub["Z_frust_rosetta_ref2015"]),
                    rcond=None,
                )[0],
                rankdata(sub["kl_raw"])
                - np.column_stack(
                    [np.ones(len(sub)), rankdata(sub["r_asa_sr_monomer"]), rankdata(sub["z_bfactor_bb"]), rankdata(sub["H_evol"])]
                )
                @ np.linalg.lstsq(
                    np.column_stack(
                        [np.ones(len(sub)), rankdata(sub["r_asa_sr_monomer"]), rankdata(sub["z_bfactor_bb"]), rankdata(sub["H_evol"])]
                    ),
                    rankdata(sub["kl_raw"]),
                    rcond=None,
                )[0],
            )
        )(tp_reg),
    }

    output_payload = {
        "metadata": {
            "experiment": "R3-M4 Independent Physical Frustration Validation, Stability-Function Trade-Offs, & Confounder Control",
            "covers_suggestions": ["R3-M4-S1", "R3-M4-S2", "R3-M4-S3"],
            "script": "src/run_frustration_physical_validation.py",
            "seed": int(args.seed),
            "bootstrap_replicates": int(args.n_boot),
            "runtime_seconds": round(time.time() - t_start, 2),
            "sign_conventions": {
                "Z_frust": "(E_native - <E_decoy>) / SD(E_decoy); positive Z_frust > 0 denotes energetically frustrated native contacts/pocket.",
                "F_Ferreiro_Wolynes": "(<E_decoy> - E_native) / SD(E_decoy) = -Z_frust; F < -1.0 highly frustrated, F > +0.78 minimally frustrated.",
                "ddG_folding": "G_folded(MT) - G_folded(WT) in kcal/mol; ddG > 0 destabilizing, ddG <= 0 stabilizing.",
            },
            "structural_provenance_notes": {
                "fireprot_hf_total_proteins": 70,
                "fireprot_hf_total_unique_sites": 928,
                "fireprot_hf_total_variants": 1696,
                "fireprot_hf_diffraction_crystals": n_cryst_prots,
                "fireprot_hf_solution_nmr_ensembles": n_nmr_prots,
                "fireprot_hf_nmr_prot_ids": nmr_prots_list,
                "fireprot_hf_crystals_with_nonconstant_bfactors": n_valid_bfac_prots,
                "fireprot_hf_crystals_with_uniform_zero_bfactors_excluded_from_ZB": constant_b_crystals,
                "1HK0_note": "1HK0.pdb converted from 1HK0.cif uses author chain 'X' (label_asym_id 'A'); experimental method X-RAY DIFFRACTION, resolution 1.25 A, R-free 0.207, R-work 0.164 verified from 1HK0.cif and RCSB GraphQL.",
                "modified_hetatm_residues_with_ca_in_chains": {
                    pid: struct_cache[pid]["modified_hetatm_residues_with_ca"]
                    for pid in sorted(struct_cache)
                    if struct_cache[pid]["modified_hetatm_residues_with_ca"]
                },
                "n_virtual_cb_fallback_residues_across_71_structures": int(
                    sum(struct_cache[pid]["n_virtual_cb_fallback"] for pid in struct_cache)
                ),
                "fireprot_kl_reproduction_max_abs_diff": max_fp_kl_repro_diff,
                "tp53_cached_vs_ssm_kl_pearson_r": tp_kl_cached_vs_ssm_r,
                "tp53_cached_vs_ssm_kl_max_abs_diff_bf16_vs_fp32": tp_kl_cached_vs_ssm_max_diff,
            },
        },
        "temperature_calibration_audit": {
            "megascale_dev_fit_12151_sites_243_proteins": {
                "esm2_3b_focal_masked": cal_evol_dev,
                "proteinmpnn_020_hollow_focal": cal_ref_dev,
            },
            "megascale_test_heldout_eval_1562_sites_28_proteins": mega_test_eval,
            "fireprot_hf_indomain_oracle_fit_928_sites": {
                "esm2_3b_focal_masked": cal_evol_fp_oracle,
                "proteinmpnn_020_hollow_focal": cal_ref_fp_oracle,
                "t_evol_entropy_matched_to_Href": fp_divs["t_evol_entropy_match"],
            },
            "fireprot_kl_agreement_before_vs_after_calibration": {
                "raw_vs_megascale_calibrated": correlation_with_cluster_bootstrap(
                    fp_sites["kl_raw"].to_numpy(),
                    fp_sites["kl_cal_megascale_nll"].to_numpy(),
                    fp_sites["prot_id"].to_numpy(),
                    expected_sign=1,
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "raw_vs_indomain_oracle_calibrated": correlation_with_cluster_bootstrap(
                    fp_sites["kl_raw"].to_numpy(),
                    fp_sites["kl_cal_indomain_nll"].to_numpy(),
                    fp_sites["prot_id"].to_numpy(),
                    expected_sign=1,
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "raw_vs_entropy_matched": correlation_with_cluster_bootstrap(
                    fp_sites["kl_raw"].to_numpy(),
                    fp_sites["kl_entropy_matched"].to_numpy(),
                    fp_sites["prot_id"].to_numpy(),
                    expected_sign=1,
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "functional_vs_buried_core_raw_kl": two_group_comparison(
                    fp_sites.loc[fp_sites["site_class"] == "Functional_Catalytic_Ligand_Site", "kl_raw"].to_numpy(),
                    fp_sites.loc[fp_sites["site_class"] == "Buried_Structural_Core", "kl_raw"].to_numpy(),
                    fp_sites.loc[fp_sites["site_class"] == "Functional_Catalytic_Ligand_Site", "prot_id"].to_numpy(),
                    fp_sites.loc[fp_sites["site_class"] == "Buried_Structural_Core", "prot_id"].to_numpy(),
                    alternative="greater",
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "functional_vs_buried_core_megascale_calibrated_kl": two_group_comparison(
                    fp_sites.loc[fp_sites["site_class"] == "Functional_Catalytic_Ligand_Site", "kl_cal_megascale_nll"].to_numpy(),
                    fp_sites.loc[fp_sites["site_class"] == "Buried_Structural_Core", "kl_cal_megascale_nll"].to_numpy(),
                    fp_sites.loc[fp_sites["site_class"] == "Functional_Catalytic_Ligand_Site", "prot_id"].to_numpy(),
                    fp_sites.loc[fp_sites["site_class"] == "Buried_Structural_Core", "prot_id"].to_numpy(),
                    alternative="greater",
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
                "functional_vs_buried_core_indomain_oracle_calibrated_kl": two_group_comparison(
                    fp_sites.loc[fp_sites["site_class"] == "Functional_Catalytic_Ligand_Site", "kl_cal_indomain_nll"].to_numpy(),
                    fp_sites.loc[fp_sites["site_class"] == "Buried_Structural_Core", "kl_cal_indomain_nll"].to_numpy(),
                    fp_sites.loc[fp_sites["site_class"] == "Functional_Catalytic_Ligand_Site", "prot_id"].to_numpy(),
                    fp_sites.loc[fp_sites["site_class"] == "Buried_Structural_Core", "prot_id"].to_numpy(),
                    alternative="greater",
                    n_boot=args.n_boot,
                    seed=args.seed,
                ),
            },
        },
        "validation_A_physical_frustration_indices": {
            "fireprot_hf_928_sites": val_a_fireprot,
            "tp53_2ocj_194_sites": val_a_tp53,
        },
        "validation_B_stability_function_tradeoffs": {
            "fireprot_hf_site_level_928_sites": fireprot_site_tradeoffs,
            "fireprot_hf_variant_level_1696_variants": fireprot_variant_tradeoffs,
            "tp53_variant_level_42_variants": tp53_tradeoffs,
            "representative_fireprot_stabilizing_tradeoff_loci": exemplar_fireprot,
            "representative_tp53_hotspots": exemplar_tp53,
        },
        "validation_C_structural_quality_and_exposure_confounders": {
            "fireprot_structural_quality_summary": {
                "n_total_proteins": 70,
                "n_diffraction_crystals": n_cryst_prots,
                "n_solution_nmr": n_nmr_prots,
                "n_crystals_with_valid_bfactors": n_valid_bfac_prots,
                "n_crystals_with_r_work": n_rwork_prots,
                "n_crystals_with_r_free": n_rfree_prots,
                "resolution_A_min_median_max": [float(min(res_vals)), float(np.median(res_vals)), float(max(res_vals))],
                "r_work_min_median_max": [float(min(rwork_vals)), float(np.median(rwork_vals)), float(max(rwork_vals))],
                "r_free_min_median_max": [float(min(rfree_vals)), float(np.median(rfree_vals)), float(max(rfree_vals))],
                "n_sites_in_61_crystals": int(fp_reg["is_crystal"].sum()),
                "n_sites_in_59_crystals_with_ZB": int(len(cryst_bfac_df)),
                "n_sites_in_crystals_with_Rwork_and_ZB": int(cryst_bfac_df["r_work"].notna().sum()),
                "n_sites_in_crystals_with_Rfree_and_ZB": int(cryst_bfac_df["r_free"].notna().sum()),
            },
            "direct_bivariate_quality_and_exposure_checks": direct_quality_checks,
            "partial_correlations_59_crystals_with_ZB_Resolution_rASA": partial_corrs,
            "multivariable_cluster_robust_and_fixed_effects_regressions": ols_models,
            "tp53_2ocj_single_crystal_confounder_control": tp53_confounder_checks,
        },
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _clean_json(output_payload)
    out_p.write_text(json.dumps(sanitized, indent=2) + "\n")
    print(f"[4/4] Wrote verified JSON ({out_p.stat().st_size:,} bytes) -> {out_p} in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
