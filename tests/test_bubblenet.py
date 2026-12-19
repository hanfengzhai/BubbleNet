from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from bubblenet.config import BubbleNetConfig
from bubblenet.data import BubbleFieldDataset, TimeStepNormalizer
from bubblenet.models import BubbleNetModel
from bubblenet.physics import BubblePhysicsResidual
from bubblenet.trainer import BubbleNetTrainer


def _synthetic_dataset(n_pts: int = 32, n_steps: int = 4) -> BubbleFieldDataset:
    rng = np.random.default_rng(7)
    spatial = rng.uniform(-1.0, 1.0, size=(n_pts, 2))
    times = np.linspace(0.0, 1.0, n_steps).reshape(-1, 1)
    xx = np.tile(spatial[:, 0:1], (1, n_steps))
    yy = np.tile(spatial[:, 1:2], (1, n_steps))
    tt = np.tile(times.T, (n_pts, 1))
    # Divergence-free velocity from stream function psi = sin(x) * cos(y) * (1 + 0.1 * t)
    factor = 1.0 + 0.1 * tt
    u_mat = -np.sin(xx) * np.sin(yy) * factor
    v_mat = -np.cos(xx) * np.cos(yy) * factor
    p_mat = 0.5 * (xx ** 2 + yy ** 2)
    phi_mat = 1.0 / (1.0 + np.exp(-3.0 * xx))
    return BubbleFieldDataset.from_grid_matrices(spatial, times, u_mat, v_mat, p_mat, phi_mat)


def test_time_step_normalizer_round_trip() -> None:
    arr = np.array([[2.0, 0.0, -4.0], [1.0, 0.0, 2.0]], dtype=np.float64)
    norm = TimeStepNormalizer()
    scaled = norm.fit_transform(arr)
    assert np.allclose(np.max(np.abs(scaled[:, [0, 2]]), axis=0), 1.0)
    assert np.allclose(norm.inverse_transform(scaled), arr)


def test_stream_function_is_identically_divergence_free() -> None:
    ds = _synthetic_dataset()
    lb, ub = ds.bounds()
    model = BubbleNetModel("semi_pinn", (16, 16), lb, ub)
    x = torch.tensor(ds.coords[:24, 0:1], dtype=torch.float32, requires_grad=True)
    y = torch.tensor(ds.coords[:24, 1:2], dtype=torch.float32, requires_grad=True)
    t = torch.tensor(ds.coords[:24, 2:3], dtype=torch.float32, requires_grad=True)
    pred = model.predict_fields(x, y, t, create_graph=True)
    div = BubblePhysicsResidual(BubbleNetConfig().fluid).divergence(pred["u"], pred["v"], x, y)
    assert torch.max(torch.abs(div)).item() < 1e-5


@pytest.mark.parametrize("mode", ["dnn", "semi_pinn", "pinn_v2"])
def test_trainer_reduces_loss_across_all_modes(mode: str) -> None:
    ds = _synthetic_dataset(n_pts=20, n_steps=3)
    lb, ub = ds.bounds()
    cfg = BubbleNetConfig(
        mode=mode,
        hidden_layers=(16, 16),
        adam_steps=15,
        adam_lr=5e-3,
        lbfgs_steps=0,
        pde_weight=1e-4 if mode == "pinn_v2" else 0.0,
        device="cpu",
    )
    trainer = BubbleNetTrainer(cfg, lb, ub)
    summary = trainer.fit(ds)
    assert np.isfinite(summary.final_loss)
    assert summary.final_loss < summary.initial_loss
    metrics = trainer.evaluate(ds)
    assert all(np.isfinite(val) for val in metrics.values())


def test_loads_real_single_bubble_mat_dataset() -> None:
    mat_path = Path("Data/singlebubbledata_TDN.mat")
    if not mat_path.is_file():
        pytest.skip("Repository MAT dataset not present")
    ds = BubbleFieldDataset.from_mat(mat_path)
    assert ds.coords.shape == (2419 * 126, 3)
    sub = ds.sample_subset(64, seed=42)
    assert sub.u.shape == (64, 1)
