# ThermoState: Thermodynamically Consistent Multimodal Deep Learning for Protein Stability Prediction

<p align="center">
  <img src="figures/fig1_architecture.png" alt="ThermoState Architecture" width="98%">
</p>

## Overview

**ThermoState** predicts single-site mutation-induced protein folding free-energy changes ($\Delta\Delta G = \Delta G_{\mathrm{MT}} - \Delta G_{\mathrm{WT}}$ in kcal/mol; $\Delta\Delta G > 0$ destabilizing, $\Delta\Delta G < 0$ stabilizing) directly from protein sequence and 3D backbone coordinates. By strictly masking the focal residue across frozen ESM-2 3B evolutionary representations and task-adapted multi-scale hollow-diagonal ProteinMPNN features, ThermoState combines evolutionary–structural frustration gating and multi-scale conformational strain with an antisymmetric pairwise operator and zero-parameter Helmholtz–Hodge projection to output conservative 20-state free-energy potentials and complete site-saturation $\Delta\Delta G$ matrices in a single pass.

## Installation

Requires Python $\ge 3.10$ and PyTorch $\ge 2.4.0$ (CUDA recommended for training and feature extraction):

```bash
pip install -r requirements.txt
```

Download the ProteinMPNN utility module (`protein_mpnn_utils.py`) and the four official ProteinMPNN noise-level checkpoints (`v_48_{002,010,020,030}.pt`):

```bash
mkdir -p data/ThermoMPNN/vanilla_model_weights
curl -fLo data/ThermoMPNN/protein_mpnn_utils.py \
  https://raw.githubusercontent.com/Kuhlman-Lab/ThermoMPNN/main/protein_mpnn_utils.py
for w in v_48_002 v_48_010 v_48_020 v_48_030; do
  curl -fLo data/ThermoMPNN/vanilla_model_weights/${w}.pt \
    https://raw.githubusercontent.com/dauparas/ProteinMPNN/main/vanilla_model_weights/${w}.pt
done
```

(`vanilla_model_weights/` in the repository root is also automatically detected as a fallback path.) ESM-2 (`esm2_t36_3B_UR50D`) weights download automatically via `fair-esm` on first run, or point `ESM2_3B_CKPT=/path/to/esm2_t36_3B_UR50D.pt` to a local checkpoint.

## Quick Start: Out-of-the-Box Inference

Download the pretrained 5-fold ThermoState ensemble (`checkpoints/thermostate_fold0..4.pt`) and the example human TP53 core-domain structure (`example_2OCJ.pdb`) from the [`v1.0.0` GitHub Release](https://github.com/Zy-Wang-bit/ThermoState/releases/tag/v1.0.0):

```bash
curl -fL https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/thermostate_checkpoints_v1.0.0.tar.gz | tar -xz
curl -fLO https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/example_2OCJ.pdb
```

Run conservative Helmholtz–Hodge predictions (pass `--raw` to inspect unprojected pairwise transitions $M_{ij}$):

```bash
# Predict specific point mutations (PDB residue numbering) on example_2OCJ.pdb (TP53 chain A)
python src/predict.py \
  --pdb example_2OCJ.pdb \
  --chain A \
  --mutations R248Q,Y220C,N239Y \
  --ckpt checkpoints/ \
  --out tp53_predictions.csv

# Full site-saturation scan (all 19 substitutions per resolved residue) by omitting --mutations
python src/predict.py \
  --pdb example_2OCJ.pdb \
  --chain A \
  --ckpt checkpoints/ \
  --out tp53_ssm.csv
```

## Dataset Preparation & 5-Fold Training / Ablations

1. **Benchmark Inputs & Preparation**: Clone [Kuhlman-Lab/ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN) into `data/ThermoMPNN/`, download the Tsuboyama Mega-Scale AlphaFold PDBs from [Zenodo 7992926](https://zenodo.org/records/7992926) into `pdb/megascale/AlphaFold_model_PDBs/`, place benchmark TSVs (`S669.tsv`, `Ssym.tsv`, `p53.tsv`) in `data/abyssal/datasets/`, download `fold_scaffolds_5fold.json` from Release `v1.0.0`, and build processed `.parquet` tables:

```bash
mkdir -p results
curl -fLo results/fold_scaffolds_5fold.json https://github.com/Zy-Wang-bit/ThermoState/releases/download/v1.0.0/fold_scaffolds_5fold.json

python src/download_and_prepare_benchmarks.py
python src/prepare_s669_dual3d_and_fireprot.py  # requires openmm + pdbfixer (+ optional foldx); pass --skip_s669_openmm for FireProt-HF only
```

2. **Feature Extraction & 5-Fold Training / Evaluation**:

```bash
python src/extract_features.py --gpus 0

# Train the full 5-fold ThermoState ensemble and optionally export clean per-benchmark prediction CSVs:
python src/train_and_evaluate.py --variant full --ckpt_dir checkpoints_retrain --save_preds_dir preds_out --device cuda:0

# Evaluate released checkpoints without retraining:
python src/train_and_evaluate.py --variant full --eval_only --ckpt_dir checkpoints --device cuda:0
```

Supported `--variant` architectures: `full`, `no_mpnn_ft`, `no_multiscale`, `no_esfd_gateonly` (`no_esfd`), `no_esfd_naive`, `struct_only`, `mpnn_hollow_state`, `seq_only`, `pairwise_antisym`, `unconstrained_mlp`, and `direct_scalar_20`.

## Repository Structure

| File | Description |
| :--- | :--- |
| `src/thermostate_model.py` | Core `ThermoStateNet` architecture (task-adapted hollow MPNN, multi-scale strain, ESFD gate, antisymmetric & direct-scalar heads, exact Helmholtz–Hodge projection) |
| `src/ablation_models.py` | Unified architectural ablation registry (`ABLATION_VARIANTS`) |
| `src/geometry_utils.py` | Sidechain-free 3D backbone geometry, virtual-$C_\beta$ frames, and focal-masked $K$-NN subgraphs |
| `src/predict.py` | Out-of-the-box single-mutation and full site-saturation $\Delta\Delta G$ inference CLI |
| `src/download_and_prepare_benchmarks.py` | RCSB PDB downloader, residue mapping, and leak-free Mega-Scale / S669 / Ssym / TP53 preparation |
| `src/prepare_s669_dual3d_and_fireprot.py` | Held-out non-homologous FireProt-HF curation and FoldX/OpenMM S669 Dual-3D relaxation |
| `src/extract_features.py` | Multi-GPU focal-masked ESM-2 3B + 4-scale hollow-diagonal ProteinMPNN feature extraction |
| `src/train_and_evaluate.py` | 243-scaffold 5-fold training, ablation benchmarking, and IEEE FP64 cycle-closure auditing |

## License

This project is released under the [MIT License](LICENSE).
