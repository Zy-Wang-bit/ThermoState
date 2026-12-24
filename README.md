# ThermoState: Thermodynamically Consistent Multimodal Deep Learning for Protein Stability Prediction

<p align="center">
  <img src="figures/fig1_architecture.png" alt="ThermoState Architecture" width="98%">
</p>

## Overview

**ThermoState** is a multimodal deep-learning framework for predicting single-site mutation-induced protein folding free-energy changes ($\Delta\Delta G = \Delta G_{\mathrm{MT}} - \Delta G_{\mathrm{WT}}$ in kcal/mol; $\Delta\Delta G > 0$ destabilizing, $\Delta\Delta G < 0$ stabilizing) from protein sequence and 3D backbone coordinates. By masking the mutated residue across ESM-2 evolutionary representations and task-adapted multi-scale ProteinMPNN inverse-folding features, ThermoState combines evolutionary–structural frustration gating and multi-scale conformational strain with an antisymmetric pairwise operator and zero-parameter Helmholtz–Hodge projection to output conservative 20-state free-energy potentials and full site-saturation $\Delta\Delta G$ matrices in a single pass.

## Installation

Requires Python $\ge 3.10$ and PyTorch $\ge 2.4.0$ (CUDA recommended):

```bash
pip install -r requirements.txt
```

Place the official [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) / [ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN) utility module and pretrained weights in the following layout (used by both `src/predict.py` and `src/extract_features.py`):

- `data/ThermoMPNN/protein_mpnn_utils.py`
- `data/ThermoMPNN/vanilla_model_weights/v_48_{002,010,020,030}.pt`

ESM-2 (`esm2_t36_3B_UR50D`) weights download automatically via `fair-esm` on first run (or set `ESM2_3B_CKPT=/path/to/esm2_t36_3B_UR50D.pt`).

## 1. Quick Start: Out-of-the-Box Inference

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

## 2. Training & Benchmark Reproduction Scripts

### End-to-End Pipeline

1. **Benchmark Inputs & Preparation**: Download the 243-scaffold 5-fold split manifest from Release `v1.0.0`, place the public source tables/structures from Mega-Scale, ThermoMPNN, S669/Ssym, and FireProtDB under `data/ThermoMPNN/` (`data_all/`, `dataset_splits/mega_splits.pkl`), `data/abyssal/datasets/`, and `pdb/megascale/AlphaFold_model_PDBs/`, and prepare processed tables:

```bash
mkdir -p results
curl -fLo results/fold_scaffolds_5fold.json https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/fold_scaffolds_5fold.json

python src/download_and_prepare_benchmarks.py
python src/prepare_s669_dual3d_and_fireprot.py  # pass --skip_s669_openmm to curate FireProt-HF only
```

2. **Feature Extraction, 5-Fold Training & Prediction Export**:

```bash
python src/extract_features.py --gpus 0
python src/train_and_evaluate.py --variant full --ckpt_dir checkpoints_retrain --device cuda:0 --export_preds
# Train/evaluate all 10 architectural variants and export all prediction CSVs + preds_all_variants_blind.npz for downstream audits:
python src/train_and_evaluate.py --all_variants --ckpt_dir checkpoints_retrain --out_dir results --device cuda:0 --export_preds
```

Passing `--eval_only --ckpt_dir checkpoints` evaluates existing checkpoints without retraining (combine with `--export_preds --all_variants` to regenerate downstream prediction CSVs and `preds_all_variants_blind.npz`).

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
