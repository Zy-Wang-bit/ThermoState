# ThermoState: Thermodynamically Consistent Multimodal Deep Learning for Protein Stability Prediction

<p align="center">
  <img src="figures/fig1_architecture.png" alt="ThermoState Architecture" width="98%">
</p>

## Overview

**ThermoState** is a multimodal deep-learning framework for predicting single-site mutation-induced protein folding free-energy changes ($\Delta\Delta G = \Delta G_{\mathrm{MT}} - \Delta G_{\mathrm{WT}}$ in kcal/mol; $\Delta\Delta G > 0$ destabilizing, $\Delta\Delta G < 0$ stabilizing) from protein sequence and 3D backbone coordinates. By masking the mutated residue across ESM-2 evolutionary representations and task-adapted multi-scale ProteinMPNN inverse-folding features, ThermoState combines evolutionary–structural frustration gating and multi-scale conformational strain with an antisymmetric pairwise operator and zero-parameter Helmholtz–Hodge projection to output conservative 20-state free-energy potentials and full site-saturation $\Delta\Delta G$ matrices in a single pass.

## Installation

Requires Python $\ge 3.10$ and PyTorch $\ge 2.4.0$ (CUDA recommended for training and GPU audits):

```bash
pip install -r requirements.txt
```

For inference (`src/predict.py`) and feature extraction (`src/extract_features.py`), place the `ThermoMPNN` utility module (which includes `alt_parse_PDB`, required by both inference and downstream audits) and the four official ProteinMPNN checkpoints in:

- `data/ThermoMPNN/protein_mpnn_utils.py` (from [Kuhlman-Lab/ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN/blob/main/protein_mpnn_utils.py))
- `data/ThermoMPNN/vanilla_model_weights/v_48_{002,010,020,030}.pt` (from [ProteinMPNN](https://github.com/dauparas/ProteinMPNN/tree/main/vanilla_model_weights) / ThermoMPNN)

Quick setup for `data/ThermoMPNN/`:

```bash
mkdir -p data/ThermoMPNN/vanilla_model_weights
curl -fLo data/ThermoMPNN/protein_mpnn_utils.py \
  https://raw.githubusercontent.com/Kuhlman-Lab/ThermoMPNN/main/protein_mpnn_utils.py
for w in v_48_002 v_48_010 v_48_020 v_48_030; do
  curl -fLo data/ThermoMPNN/vanilla_model_weights/${w}.pt \
    https://raw.githubusercontent.com/dauparas/ProteinMPNN/main/vanilla_model_weights/${w}.pt
done
```

ESM-2 (`esm2_t36_3B_UR50D`) weights download automatically via `fair-esm` on first run (or set `ESM2_3B_CKPT=/path/to/esm2_t36_3B_UR50D.pt`).

## 1. Quick Start: Out-of-the-Box Inference (`src/predict.py`)

Inference requires only the pretrained 5-fold ensemble weights and an input PDB structure (no raw training datasets needed). Download the 5-fold checkpoints (`checkpoints/thermostate_fold0..4.pt`) and example human TP53 core-domain structure (`example_2OCJ.pdb`) from the [`v1.0.0` GitHub Release](https://github.com/Zy-Wang-bit/ThermoState/releases/tag/v1.0.0):

```bash
curl -fL https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/thermostate_checkpoints_v1.0.0.tar.gz | tar -xz
curl -fLO https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/example_2OCJ.pdb
```

Run conservative Helmholtz–Hodge predictions (pass `--raw` to inspect unprojected pairwise $M_{ij}$):

```bash
# Predict specific point mutations (PDB residue numbering) on example_2OCJ.pdb (TP53 chain A)
python src/predict.py \
  --pdb example_2OCJ.pdb \
  --chain A \
  --mutations R273H,Y220C,N239Y \
  --ckpt checkpoints/ \
  --out tp53_predictions.csv

# Full site-saturation scan (all 19 substitutions per resolved residue) by omitting --mutations
python src/predict.py \
  --pdb example_2OCJ.pdb \
  --chain A \
  --ckpt checkpoints/ \
  --out tp53_ssm.csv
```

## 2. Fast CPU Reproduction of Statistical Audits & Figures 1–3

To reproduce the manuscript's statistical audits (Tables S4a, S4b) and Figures 1–3 directly on CPU without re-downloading raw training datasets or retraining on GPU, extract the benchmark prediction & reference results bundle from Release `v1.0.0`:

```bash
curl -fL https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/thermostate_benchmark_results_v1.0.0.tar.gz | tar -xz

# Reproduce Table S4a (48-test BH-FDR), Table S4b (10-test BH-FDR), and site D_KL Mann-Whitney checks (read-only)
python src/statistical_bootstrap_audit.py

# Reproduce full BH-FDR & Holm-Bonferroni sensitivity audit
python src/run_bh_fdr_audit.py

# Regenerate Figures 1–3 in figures/
python src/generate_figures.py
```

## 3. Full GPU Training & Benchmark Reproduction Pipeline

### Step 1: Benchmark Inputs & Preparation

1. Clone [Kuhlman-Lab/ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN) into `data/ThermoMPNN/` (providing `data_all/{training,testing}/*.csv`, `dataset_splits/{mega_splits.pkl,megascale_vs_fireprot_homologues.m8}`, `transfer_model.py`, `models/thermoMPNN_default.pt`, and `protein_mpnn_utils.py`).
2. Download the Tsuboyama et al. Mega-Scale AlphaFold PDB archive (`AlphaFold_model_PDBs.zip`) from [Zenodo 7992926](https://zenodo.org/records/7992926) into `pdb/megascale/AlphaFold_model_PDBs/`.
3. Place the public benchmark TSVs (`S669.tsv`, `Ssym.tsv`, `p53.tsv`, and optionally `S2648.tsv` for overlap diagnostics) under `data/abyssal/datasets/` (standard ProTherm/S669/Ssym/p53 compilations from [Pancotti et al. / ACDC-NN](https://github.com/compbiomed-unito/acdc-nn) and [ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN)).
4. Download the 243-scaffold 5-fold split manifest from Release `v1.0.0` and prepare processed `.parquet`/`.csv` tables:

```bash
mkdir -p results
curl -fLo results/fold_scaffolds_5fold.json https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/fold_scaffolds_5fold.json

python src/download_and_prepare_benchmarks.py
python src/prepare_s669_dual3d_and_fireprot.py  # requires openmm + pdbfixer (+ optional foldx); pass --skip_s669_openmm to curate FireProt-HF only
```

### Step 2: Feature Extraction, 5-Fold Training & Prediction Export

```bash
python src/extract_features.py --gpus 0

# Evaluate the released 5-fold ThermoState checkpoints (without retraining) and export predictions:
python src/train_and_evaluate.py --variant full --eval_only --ckpt_dir checkpoints --out_dir results --device cuda:0 --export_preds

# Or train all 10 architectural variants from scratch and export all downstream CSVs + preds_all_variants_blind.npz:
python src/train_and_evaluate.py --all_variants --ckpt_dir checkpoints_retrain --out_dir results --device cuda:0 --export_preds
```

Note: Release `v1.0.0` bundles the 5-fold `full` ensemble (`checkpoints/thermostate_fold0..4.pt`, also used by `pairwise_antisym`). Passing `--all_variants --eval_only` skips any unbundled ablation variants with a warning and merges available predictions into `preds_all_variants_blind.npz`; to run all 10 variants without training, extract `thermostate_benchmark_results_v1.0.0.tar.gz` above.

### Step 3: Downstream Audit Execution Order & Optional Dependencies

When running the full supplementary audit suite from scratch on retrained checkpoints, pass `--ckpt_dir checkpoints_retrain` (default: `checkpoints`) and follow these inter-script dependencies:

1. Run `src/run_omega_subset_sensitivity.py` **before** `src/run_residual_curl_practical_audit.py` and `src/run_transitivity_and_fireprot_ci.py` (it produces `checkpoints/omega_subset_sensitivity/*.pt`).
2. Run `src/run_transitivity_and_fireprot_ci.py` **before** `src/run_bh_fdr_audit.py` (it produces `results/r3_fireprot_subsets_bootstrap.json`).
3. Stage-specific optional dependencies (listed in `requirements.txt`):
   - `openmm` + `pdbfixer` (S669 Dual-3D OpenMM relaxation in `prepare_s669_dual3d_and_fireprot.py`);
   - `tmtools` (3D TM-align audit in `run_dataset_similarity_audit.py`);
   - `biotite` plus external baseline repos under `data/baselines_2025_2026/{SPURS,JanusDDG}` (full external 20×20 matrix extraction in `run_residual_curl_practical_audit.py` and `run_transitivity_and_fireprot_ci.py`);
   - `pyrosetta` (all-atom `ref2015` frustration validation in `run_frustration_physical_validation.py`);
   - `pymol-open-source-whl` (re-rendering `render_tp53_pymol.py`; pre-rendered PNGs/coordinates are included in `thermostate_benchmark_results_v1.0.0.tar.gz`).

### Manuscript & Supplementary Table Mapping

| Script | Scope | Manuscript / SI Target |
| :--- | :--- | :--- |
| `src/train_and_evaluate.py`, `src/ablation_models.py` | 243-scaffold 5-fold training, 10 architectural/modality variants (`--variant`), and S669 FP64 cycle audit | Tables 1–3; Tables S1–S3, S6 |
| `src/statistical_bootstrap_audit.py` | Read-only 2,000-replicate protein-cluster bootstrap 95% CIs (`seed=2027`), 48-test (`S4a`) & 10-test (`S4b`) BH-FDR, and site $D_{\mathrm{KL}}$ Mann–Whitney tests | Table S4a, Table S4b |
| `src/run_bh_fdr_audit.py` | Full BH-FDR & Holm–Bonferroni sensitivity audit across per-block, per-benchmark, and global families | Table S4a |
| `src/run_length_oligomer_stratification.py` | Chain-length and RCSB biological-assembly / interface stratification on S669 and FireProt-HF | Table S5 |
| `src/run_omega_subset_sensitivity.py` | Per-site $|\Omega_i|$ coverage, Direct 20-state scalar potential control, and inference-time $\mathcal{A}_K$ subset sensitivity | Table S7a, Table S7c |
| `src/run_residual_curl_practical_audit.py` | Exhaustive S669 $20\times 20$ cycle-closure and fixed-graph multi-step re-anchoring curl audit | Table S7b |
| `src/run_dataset_similarity_audit.py` | Pairwise sequence-identity and 3D TM-align similarity audit against the 243 development scaffolds | Table S8 |
| `src/run_transitivity_and_fireprot_ci.py` | Derived single-site mutant-to-mutant ($A \to B$) transitivity audit and 5-stratum FireProt-HF cluster CIs | Table S4b, Table S9 |
| `src/run_frustration_physical_validation.py` | Temperature calibration, Rosetta/AWSEM physical frustration correlates, conserved-site AUROC, and crystallographic controls | Table S10 |
| `src/run_stabilizing_enrichment_audit.py` | Retrospective stabilizing-mutation prioritization, Top-5%/10% enrichment factors, and within-scaffold hit rates | Table S11a, Table S11b |
| `src/run_tp53_h100_timing_audit.py` | Single-H100 stage-by-stage timing breakdown of the 194-site TP53 saturation scan | Section 2.5 |
| `src/generate_figures.py` | Regenerates Figures 1–3 (`make_fig1.py`, `make_fig2.py`, `make_fig3.py`, `render_tp53_pymol.py`) | Figures 1–3 |

## License

This project is released under the [MIT License](LICENSE).
