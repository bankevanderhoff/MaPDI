# MaPDI: Missingness-Aware Physics–Data Dual-Branch Multivariate Time Series Imputation

Official PyTorch implementation of **MaPDI** (*Missingness-Aware Physics–Data Dual-Branch Multivariate Time Series Imputation*).

## Overview

Real-world multivariate time series (MTS) from urban traffic, air-quality monitoring, and ocean remote sensing frequently exhibit heterogeneous missingness mixing scattered point drops with multi-hour block outages. **MaPDI** explicitly tracks *observation support* across four coupled stages:

1. **Support-Constrained Multi-Source Initialization:** Convex routing restricted to positively supported candidates (temporal proximity, visible neighbors, bilateral anchor interpolation, in-phase history, and fallback mean), producing explicit support and local missingness-density summaries.
2. **Observation-Conditioned Window Graph:** Asymmetric sender–receiver trajectory projections extracted from observed entries, combined with post-normalization relative co-visibility shrinkage over Top-$k$ neighborhoods.
3. **Error-Proxy-Guided Dual-Branch Dynamics:** Parallel latent advection–diffusion–reaction–source/sink (ADR) physics and convolutional graph-attention data dynamics fused channel-wise via auxiliary-supervised branch error proxies.
4. **Support-Scaled Residual Reconstruction:** Single-pass deterministic target-window reconstruction combining a linear base readout with a support-modulated nonlinear residual.

## Repository Structure

```text
MaPDI/
├── model.py              # MaPDI architecture (initialization, window graph, ADR & data branches, fusion)
├── phio_loss.py          # Joint Smooth-L1 reconstruction, auxiliary branch, error-proxy & gate losses
├── train.py              # Unified dataset preparation, training, and evaluation entrypoint
├── ablations.py          # Architectural ablation variants (P2, G1, B1, B2, B3)
├── ema.py                # Exponential moving average (EMA) weight tracker
├── training_resume.py    # Checkpoint saving and resumption utilities
├── utils.py              # Grouped temporal convolution building blocks
├── lib/
│   ├── grin_datasets.py  # Benchmark loaders, splits, masking protocols, and evaluation metrics
│   └── mask_replay.py    # Self-supervised training-mask sampler
├── configs/              # Benchmark & missing-rate JSON configurations
└── requirements.txt      # Python package dependencies
```

## Installation

Python 3.10+ and PyTorch 2.1+ are recommended:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Datasets are expected under `Dataset/<domain>/` (`raw/` and `processed/`):

- **Road Traffic (`METR-LA`, `PEMS-BAY`):** Automatically downloaded and prepared on first run via `--mode prepare`:
  ```bash
  python train.py --dataset-name pems_bay_block --mode prepare
  python train.py --dataset-name metr_la_point --mode prepare
  ```
- **Air Quality (`AIR`, `AIR36`):** Place `full437.h5` and `small36.h5` from the [GRIN benchmark](https://github.com/Graph-Machine-Learning-Group/grin) under `Dataset/air_quality/raw/grin_air_quality_data/`, then run:
  ```bash
  python train.py --dataset-name air36 --mode prepare
  python train.py --dataset-name air --mode prepare
  ```
- **Marine Chlorophyll-*a* (`Bohai`, `Nanhai`):** Place gridded daily chlorophyll-*a* CSV files (`bohai_300.csv`, `nanhai_265.csv`) under `Dataset/chlorophyll/raw/bohai/` and `Dataset/chlorophyll/raw/nanhai/`, then run `--mode prepare`.

## Training and Evaluation

### Train on Standard Benchmarks

Each benchmark setting is specified by a JSON configuration in `configs/`:

```bash
# Air quality (Empirical missingness)
python train.py --config configs/air36.json
python train.py --config configs/air.json

# Road traffic (Block & Point missingness)
python train.py --config configs/bay_block.json
python train.py --config configs/bay_point.json
python train.py --config configs/la_block.json
python train.py --config configs/la_point.json

# Marine chlorophyll-a (Block & Point missingness)
python train.py --config configs/bohai_block.json
python train.py --config configs/bohai_point.json
python train.py --config configs/nanhai_block.json
python train.py --config configs/nanhai_point.json
```

### Evaluate a Saved Checkpoint

```bash
python train.py --config configs/bay_block.json --mode eval --checkpoint runs/traffic/pems_bay_block/bay_block_seed3210/best_model.pt
```

### High-Sparsity (10%–90%) & Ablation Experiments

```bash
# Missing-rate robustness configs (10%, 50%, 70%, 90%)
python train.py --config configs/bay_point_eff90.json

# Architectural ablations (Table VI: P2, G1, B1, B2, B3)
python train.py --config configs/air36.json --ablation-variant linear_prefill
python train.py --config configs/air36.json --ablation-variant static_prior_graph
python train.py --config configs/air36.json --ablation-variant physics_only
python train.py --config configs/air36.json --ablation-variant data_only
python train.py --config configs/air36.json --ablation-variant data_data
```

## License

This project is released under the [MIT License](LICENSE).
