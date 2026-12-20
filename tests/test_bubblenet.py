from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from bubblenet.config import BubbleNetConfig
from bubblenet.data import BubbleFieldDataset, TimeStepNormalizer
from bubblenet.models import BubbleNetModel
from bubblenet.physics import BubblePhysicsResidual
from bubblenet.trainer import BubbleNetTrainer, PhysicsInformedNN


def _synthetic_dataset(n_pts: int = 32, n_steps: int = 4) -> BubbleFieldDataset:
    rng = np.random.default_rng(7)
    spatial = rng.uniform(-1.0, 1.0, size=(n_pts, 2))
    times = np.linspace(0.0, 1.0, n_steps).reshape(-1, 1)
    xx = np.tile(spatial[:, 0:1], (1, n_steps))
    yy = np.tile(spatial[:, 1:2], (1, n_steps))
    tt = np.tile(times.T, (n_pts, 1))
    factor = 1.0 + 0.1 * tt
    u_mat = -np.sin(xx) * np.sin(yy) * factor
    v_mat = -np.cos(xx) * np.cos(yy) * factor
    p_mat = 0.5 * (xx ** 2 + yy ** 2)
    phi_mat = 1.0 / (1.0 + np.exp(-3.0 * xx))
    return BubbleFieldDataset.from_grid_matrices(spatial, times, u_mat, v_mat, p_mat, phi_mat)


@pytest.mark.parametrize("mode", ["max", "abs_max"])
def test_time_step_normalizer_round_trip(mode: str) -> None:
    arr = np.array([[2.0, 0.0, 2.0], [1.0, 0.0, -4.0]], dtype=np.float64)
    norm = TimeStepNormalizer(mode=mode)
    scaled = norm.fit_transform(arr)
    assert np.allclose(norm.inverse_transform(scaled), arr)
    if mode == "max":
        assert scaled[0, 2] == pytest.approx(1.0)
        assert scaled[1, 2] == pytest.approx(-2.0)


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


def test_legacy_physics_informed_nn_adapter() -> None:
    ds = _synthetic_dataset(n_pts=12, n_steps=2)
    pinn = PhysicsInformedNN(
        ds.coords[:, 0:1], ds.coords[:, 1:2], ds.coords[:, 2:3],
        ds.u, ds.v, ds.p, ds.phi,
        layers=[3, 12, 12, 1],
        device="cpu",
    )
    summary = pinn.train(n_iter=10)
    assert summary.final_loss < summary.initial_loss
    assert pinn.predict_u(ds.coords[:4, 0:1], ds.coords[:4, 1:2], ds.coords[:4, 2:3]).shape == (4, 1)


def test_loads_both_single_and_multi_bubble_mat_datasets() -> None:
    for rel in ("Data/singlebubbledata_TDN.mat", "Data/MultiBubbleData_TDN.mat"):
        mat_path = Path(rel)
        if not mat_path.is_file():
            continue
        ds = BubbleFieldDataset.from_mat(mat_path)
        assert ds.coords.shape[1] == 3
        train_set, eval_set = ds.split_train_eval(32, 16, seed=42)
        assert train_set.u.shape == (32, 1) and eval_set.u.shape == (16, 1)
