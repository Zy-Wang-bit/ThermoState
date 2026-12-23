# ThermoState: Thermodynamically Consistent Multimodal Deep Learning for Protein Stability Prediction

<p align="center">
  <img src="figures/fig1_architecture.png" alt="ThermoState Architecture" width="98%">
</p>

## Overview

**ThermoState** is a multimodal deep-learning framework for predicting single-site mutation-induced protein folding free-energy changes ($\Delta\Delta G = \Delta G_{\mathrm{fold}}(\mathrm{MT}) - \Delta G_{\mathrm{fold}}(\mathrm{WT})$ in kcal/mol; $\Delta\Delta G > 0$ destabilizing, $\Delta\Delta G < 0$ stabilizing) from protein sequence and 3D backbone coordinates. By masking the mutated residue across ESM-2 evolutionary representations and task-adapted multi-scale ProteinMPNN inverse-folding features, ThermoState combines evolutionary–structural frustration gating and local conformational strain with an antisymmetric pairwise operator and zero-parameter Helmholtz–Hodge projection to output conservative 20-state free-energy potentials and full site-saturation $\Delta\Delta G$ matrices in a single pass.

## Installation

Requires Python $\ge 3.10$ and PyTorch (CUDA recommended):

```bash
pip install -r requirements.txt
```

Place the official [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) / [ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN) utility script (`protein_mpnn_utils.py`) and pretrained weights (`v_48_002.pt`, `v_48_010.pt`, `v_48_020.pt`, `v_48_030.pt`) under `data/ThermoMPNN/vanilla_model_weights/`. ESM-2 (`esm2_t36_3B_UR50D`) weights are downloaded automatically via `fair-esm` on first run (or specified via `ESM2_3B_CKPT`).

Download and extract the pretrained 5-fold ThermoState ensemble weights (`checkpoints/thermostate_fold0..4.pt`) and the 243-scaffold 5-fold split manifest (`fold_scaffolds_5fold.json`) from the [`v1.0.0` GitHub Release](https://github.com/Zy-Wang-bit/ThermoState/releases/tag/v1.0.0):

```bash
mkdir -p results && curl -fL https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/thermostate_checkpoints_v1.0.0.tar.gz | tar -xz
curl -fLo results/fold_scaffolds_5fold.json https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/fold_scaffolds_5fold.json
```

## Usage

### 1. Point-Mutation & Site-Saturation Inference (`src/predict.py`)

```bash
# Predict specific point mutations (PDB residue numbering)
python src/predict.py \
  --pdb path/to/protein.pdb \
  --chain A \
  --mutations R273H,Y220C,N239Y \
  --ckpt checkpoints/ \
  --out predictions.csv

# Run full site-saturation scan (all 19 substitutions per resolved residue) by omitting --mutations
python src/predict.py \
  --pdb path/to/protein.pdb \
  --chain A \
  --ckpt checkpoints/ \
  --out ssm_predictions.csv
```

### 2. Data Preparation, Feature Extraction, & 5-Fold Training

```bash
# Step 1: Prepare core benchmark datasets and fetch PDB coordinates
python src/download_and_prepare_benchmarks.py

# Step 1b: Curate held-out FireProt-HF and build/relax S669 Dual-3D mutant structures (requires FoldX 5.1 & OpenMM 8.2; pass --skip_s669_openmm to curate FireProt-HF only)
python src/prepare_s669_dual3d_and_fireprot.py

# Step 2: Extract focal-masked ESM-2 3B, 4-scale focal-masked ProteinMPNN, and steric/cavity features
python src/extract_features.py --gpus 0

# Step 3: Train and evaluate 5-fold ThermoState (or controlled ablations via --variant)
python src/train_and_evaluate.py --variant full --ckpt_dir checkpoints --device cuda:0

# Step 4: Run paired protein-cluster bootstrap CIs, Wilcoxon tests, and reproduce figures
python src/statistical_bootstrap_audit.py
python src/generate_figures.py
```

## License

This project is released under the [MIT License](LICENSE).
