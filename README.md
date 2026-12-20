# [BubbleNet](https://doi.org/10.1063/5.0079602)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.4769081.svg)](https://doi.org/10.5281/zenodo.4769081) [![arXiv](https://img.shields.io/badge/physics.flu_dyn-arXiv%3A2105.07179-B31B1B.svg)](https://arxiv.org/abs/2105.07179)

BubbleNet is a physics-informed neural network framework for modeling microfluidic bubble flow.

## Overview

BubbleNet combines three components:

1. Separate coordinate neural networks for the stream function ψ, pressure p, and phase field φ.
2. Exact divergence-free velocity fields derived through automatic differentiation: u = ∂ψ/∂y and v = -∂ψ/∂x, with optional two-phase Navier-Stokes and conservative phase-field PDE residuals (`mode="pinn_v2"`).
3. A time-discretized normalizer (`TimeStepNormalizer`) that scales each snapshot column by its peak magnitude.

![BubbleNet overview](/Documents/figures/fig6.jpg)

![Single bubble predictions compared with CFD reference](/Documents/figures/phil.png)

![Multiple bubble predictions compared with CFD reference](/Documents/figures/phi_sys.png)

## Modern PyTorch 2 Package

The repository now provides a clean, installable PyTorch 2 package (`bubblenet/`) alongside the original archival TensorFlow 1 and MATLAB scripts in `Code/`.

### Installation

```bash
pip install -e .
```

### Quick Start

```bash
python -m bubblenet.cli --data Data/singlebubbledata_TDN.mat --mode semi_pinn --samples 2000 --adam-steps 500 --lbfgs-steps 50
```

Available modes are `dnn`, `semi_pinn` (stream-function formulation), and `pinn_v2` (stream function plus two-phase Navier-Stokes and phase-field residuals).

### Run Tests

```bash
pytest -v
```

## Repository Layout

- `bubblenet/`: modern PyTorch 2 package (`config.py`, `data.py`, `models.py`, `physics.py`, `trainer.py`, `cli.py`).
- `tests/`: automated unit tests verifying divergence-free velocity fields, per-step normalization, training convergence, and `.mat` data loading.
- `Code/`: archival TensorFlow 1 scripts and MATLAB post-processing files.
- `Data/`: single-bubble and multi-bubble `.mat` datasets.
- `Documents/`: preprint PDFs and figures.

## Citation

If you use BubbleNet in your research, please cite:

```bibtex
@article{Zhai2022BubbleNet,
  author  = {Hanfeng Zhai and Quan Zhou and Guohui Hu},
  title   = {Predicting micro-bubble dynamics with semi-physics-informed deep learning},
  journal = {AIP Advances},
  volume  = {12},
  pages   = {035153},
  year    = {2022},
  doi     = {10.1063/5.0079602}
}
```
