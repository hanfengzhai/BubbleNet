# BubbleNet

BubbleNet is a physics-informed neural network framework for modeling 2D isothermal incompressible air-water microfluidic bubble flows.

## Overview

BubbleNet combines three components:
- Separate coordinate neural networks for the stream function `ψ`, pressure `p`, and Level Set phase field `φ` (`0` = liquid water, `1` = air).
- Exact divergence-free velocity fields derived through automatic differentiation (`u = ∂ψ/∂y`, `v = -∂ψ/∂x`), with optional room-temperature (`293.15 K`) two-phase variable-viscosity Navier-Stokes, pressure Poisson, and Olsson-Kreiss conservative Level Set residuals (`mode="pinn_v2"`).
- Both divergence-preserving shared-velocity normalization (`SharedVelocityNormalizer`) and archival per-step normalization (`TimeStepNormalizer`).

## PyTorch 2 Package

The repository provides an installable PyTorch 2 package (`bubblenet/`) alongside the archival TensorFlow 1 and MATLAB scripts in `Code/`.

### Installation

```bash
pip install -e .
```

### Quick Start

Physical-unit training with divergence-preserving normalization:

```bash
python -m bubblenet.cli \
  --data Data/singlebubble_noNorm.mat \
  --mode semi_pinn \
  --to-si \
  --normalization shared_velocity \
  --samples 2000 \
  --adam-steps 500 \
  --lbfgs-steps 50
```

Full physical-unit PDE training (`pinn_v2`, SI coordinates in `float64`):

```bash
python -m bubblenet.cli \
  --data Data/multibubble_noNorm.mat \
  --mode pinn_v2 \
  --to-si \
  --dtype float64 \
  --split-mode time \
  --samples 2000 \
  --adam-steps 500 \
  --lbfgs-steps 50
```

Available modes are `dnn`, `semi_pinn` (stream-function formulation), and `pinn_v2` (stream function plus two-phase Navier-Stokes and conservative Level Set residuals).

### Run Tests

```bash
pytest -v
```

## Repository Layout

- `bubblenet/`: PyTorch 2 package (`config.py`, `data.py`, `models.py`, `physics.py`, `trainer.py`, `cli.py`).
- `tests/`: Automated unit tests verifying room-temperature fluid constants, analytical PDE zero-residuals, divergence-free velocities, dataset unit parity, and training convergence.
- `Data/`: Canonical physical-unit (`singlebubble_noNorm.mat`, `multibubble_noNorm.mat`) and lossless invertible TDN (`singlebubbledata_TDN.mat`, `MultiBubbleData_TDN.mat`) COMSOL datasets (see `Data/README.md`).
- `Code/`: Archival TensorFlow 1 scripts and MATLAB post-processing files.
- `Documents/`: Preprint and reference documents.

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
