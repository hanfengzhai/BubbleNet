from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from bubblenet.config import BubbleNetConfig, FluidProperties
from bubblenet.data import BubbleFieldDataset, SharedVelocityNormalizer, TimeStepNormalizer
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


def test_fluid_properties_are_physically_valid_air_water() -> None:
    f = FluidProperties()
    f.validate()
    assert f.density_liquid > f.density_gas > 0.0
    assert f.viscosity_liquid > f.viscosity_gas > 0.0
    assert 990.0 <= f.density_liquid <= 1005.0
    assert 1.0 <= f.density_gas <= 1.4
    assert 5e-4 <= f.viscosity_liquid <= 2e-3
    assert 1e-5 <= f.viscosity_gas <= 3e-5
    with pytest.raises(ValueError):
        FluidProperties(viscosity_gas=-1.0).validate()


def test_phase_mixture_convention_zero_liquid_one_gas() -> None:
    f = FluidProperties()
    phys = BubblePhysicsResidual(f)
    phi = torch.tensor([[-0.1], [0.0], [0.5], [1.0], [1.1]], dtype=torch.float64)
    rho, mu = phys.mixture_properties(phi)
    assert rho[0].item() == pytest.approx(f.density_liquid)
    assert rho[1].item() == pytest.approx(f.density_liquid)
    assert rho[3].item() == pytest.approx(f.density_gas)
    assert rho[4].item() == pytest.approx(f.density_gas)
    assert mu[1].item() == pytest.approx(f.viscosity_liquid)
    assert mu[3].item() == pytest.approx(f.viscosity_gas)


def test_analytical_exact_solutions_give_zero_pde_residuals() -> None:
    # 1. Exact stationary 1D Olsson-Kreiss Level Set profile: phi(x) = 1 / (1 + exp(-x / eps))
    #    with u = v = 0 satisfies div(eps * grad phi - phi(1-phi) grad phi / |grad phi|) = 0 identically.
    eps = 0.25
    fluid = FluidProperties(
        density_liquid=10.0,
        density_gas=2.0,
        viscosity_liquid=0.5,
        viscosity_gas=0.1,
        reinit_gamma=1.0,
        interface_epsilon=eps,
        grad_eps=1e-24,
    )
    phys = BubblePhysicsResidual(fluid)
    x = torch.linspace(-0.5, 0.5, 25, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
    y = torch.linspace(-0.3, 0.3, 25, dtype=torch.float64).reshape(-1, 1).requires_grad_(True)
    t = torch.zeros_like(x).requires_grad_(True)

    phi = torch.sigmoid(x / eps)
    # 2. Exact steady 2D plane Poiseuille flow in pure liquid (phi=0): u = (G / (2 mu_l)) * (1 - y^2), v = 0, p = -G * x
    u0 = torch.zeros_like(x)
    v0 = torch.zeros_like(y)
    p0 = torch.zeros_like(x)
    res_ls = phys.compute_residuals(u0, v0, p0, phi, x, y, t)
    assert torch.max(torch.abs(res_ls["phase"])).item() < 1e-10

    g_grad = 1.5
    u_pois = (g_grad / (2.0 * fluid.viscosity_liquid)) * (1.0 - y * y)
    v_pois = torch.zeros_like(y)
    p_pois = -g_grad * x
    phi_liq = torch.zeros_like(x)
    res_ns = phys.compute_residuals(u_pois, v_pois, p_pois, phi_liq, x, y, t)
    assert torch.max(torch.abs(res_ns["momentum_x"])).item() < 1e-10
    assert torch.max(torch.abs(res_ns["momentum_y"])).item() < 1e-10
    pois_res = phys.pressure_poisson(u_pois, v_pois, p_pois, phi_liq, x, y)
    assert torch.max(torch.abs(pois_res)).item() < 1e-10


@pytest.mark.parametrize("mode", ["max", "abs_max"])
def test_time_step_normalizer_round_trip(mode: str) -> None:
    arr = np.array([[2.0, 0.0, 2.0], [1.0, 0.0, -4.0]], dtype=np.float64)
    norm = TimeStepNormalizer(mode=mode)
    scaled = norm.fit_transform(arr)
    assert np.allclose(norm.inverse_transform(scaled), arr)
    if mode == "max":
        assert scaled[0, 2] == pytest.approx(1.0)
        assert scaled[1, 2] == pytest.approx(-2.0)
    else:
        assert scaled[1, 2] == pytest.approx(-1.0)


def test_shared_velocity_normalizer_preserves_divergence_free() -> None:
    x = np.linspace(0.0, 1.0, 17)
    y = np.linspace(0.0, 1.0, 17)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    u_t0 = np.sin(np.pi * xx) * np.cos(np.pi * yy)
    v_t0 = -np.cos(np.pi * xx) * np.sin(np.pi * yy)
    u_mat = np.stack([u_t0.ravel(), 3.0 * u_t0.ravel()], axis=1)
    v_mat = np.stack([v_t0.ravel(), 3.0 * v_t0.ravel()], axis=1)
    norm = SharedVelocityNormalizer()
    u_s, v_s = norm.fit_transform(u_mat, v_mat)
    assert np.allclose(norm.scales_, np.array([[1.0, 3.0]]), atol=1e-2)
    u_rec, v_rec = norm.inverse_transform(u_s, v_s)
    assert np.allclose(u_rec, u_mat) and np.allclose(v_rec, v_mat)


def test_stream_function_is_identically_divergence_free() -> None:
    ds = _synthetic_dataset()
    lb, ub = ds.bounds()
    model = BubbleNetModel("semi_pinn", (16, 16), lb, ub, dtype=torch.float64)
    x = torch.tensor(ds.coords[:24, 0:1], dtype=torch.float64, requires_grad=True)
    y = torch.tensor(ds.coords[:24, 1:2], dtype=torch.float64, requires_grad=True)
    t = torch.tensor(ds.coords[:24, 2:3], dtype=torch.float64, requires_grad=True)
    pred = model.predict_fields(x, y, t, create_graph=True)
    div = BubblePhysicsResidual(BubbleNetConfig().fluid).divergence(pred["u"], pred["v"], x, y)
    assert torch.max(torch.abs(div)).item() < 1e-12


@pytest.mark.parametrize("mode", ["dnn", "semi_pinn", "pinn_v2"])
def test_trainer_reduces_loss_and_eval_is_immutable(mode: str) -> None:
    ds = _synthetic_dataset(n_pts=20, n_steps=3)
    lb, ub = ds.bounds()
    cfg = BubbleNetConfig(
        mode=mode,
        hidden_layers=(16, 16),
        adam_steps=15,
        adam_lr=5e-3,
        lbfgs_steps=0,
        pde_weight=1e-4 if mode == "pinn_v2" else 0.0,
        dtype="float64" if mode == "pinn_v2" else "float32",
        device="cpu",
    )
    trainer = BubbleNetTrainer(cfg, lb, ub)
    summary = trainer.fit(ds)
    assert np.isfinite(summary.final_loss)
    assert summary.final_loss < summary.initial_loss

    before = [p.detach().clone() for p in trainer.model.parameters()]
    metrics = trainer.evaluate(ds)
    after = [p.detach().clone() for p in trainer.model.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    for k in ("rel_l2_u", "r2_u", "max_abs_divergence", "rms_divergence"):
        assert np.isfinite(metrics[k])
    if mode != "dnn":
        assert metrics["max_abs_divergence"] < 1e-5


def test_pinn_v2_rejects_normalized_dataset() -> None:
    ds = _synthetic_dataset(n_pts=16, n_steps=3)
    ds_norm = BubbleFieldDataset.from_grid_matrices(
        ds.spatial_coords,
        ds.time_values,
        ds.u.reshape(16, 3),
        ds.v.reshape(16, 3),
        ds.p.reshape(16, 3),
        ds.phi.reshape(16, 3),
        is_normalized=True,
        normalization_mode="independent_tdn",
    )
    cfg = BubbleNetConfig(mode="pinn_v2", hidden_layers=(8,), adam_steps=2, lbfgs_steps=0, device="cpu")
    trainer = BubbleNetTrainer(cfg, *ds_norm.bounds())
    with pytest.raises(ValueError, match="un-normalized"):
        trainer.fit(ds_norm)


def test_legacy_physics_informed_nn_preserves_custom_config() -> None:
    ds = _synthetic_dataset(n_pts=12, n_steps=2)
    custom = BubbleNetConfig(mode="semi_pinn", adam_lr=3e-3, seed=99, device="cpu")
    pinn = PhysicsInformedNN(
        ds.coords[:, 0:1], ds.coords[:, 1:2], ds.coords[:, 2:3],
        ds.u, ds.v, ds.p, ds.phi,
        layers=[3, 12, 12, 1],
        config=custom,
    )
    summary = pinn.train(n_iter=10)
    assert pinn.trainer.config.seed == 99
    assert pinn.trainer.config.adam_lr == pytest.approx(3e-3)
    assert summary.final_loss < summary.initial_loss
    assert pinn.predict_u(ds.coords[:4, 0:1], ds.coords[:4, 1:2], ds.coords[:4, 2:3]).shape == (4, 1)


def test_canonical_mat_datasets_units_and_lossless_tdn_round_trip() -> None:
    pairs = [
        ("Data/singlebubble_noNorm.mat", "Data/singlebubbledata_TDN.mat", 2419, 126, 5000.0),
        ("Data/multibubble_noNorm.mat", "Data/MultiBubbleData_TDN.mat", 3766, 101, 3000.0),
    ]
    for raw_rel, tdn_rel, n_pts, n_steps, t_max_us in pairs:
        raw_p, tdn_p = Path(raw_rel), Path(tdn_rel)
        if not (raw_p.is_file() and tdn_p.is_file()):
            continue
        raw_ds = BubbleFieldDataset.from_mat(raw_p, to_si=True)
        tdn_restored = BubbleFieldDataset.from_mat(tdn_p, restore_physical=True, to_si=True)
        assert not raw_ds.is_normalized
        assert not tdn_restored.is_normalized
        assert raw_ds.spatial_coords.shape == (n_pts, 2)
        assert raw_ds.time_values.shape == (n_steps, 1)
        assert raw_ds.time_values.min() == pytest.approx(0.0)
        assert raw_ds.time_values.max() == pytest.approx(t_max_us * 1e-6)
        assert np.allclose(raw_ds.u, tdn_restored.u, atol=1e-12)
        assert np.allclose(raw_ds.v, tdn_restored.v, atol=1e-12)
        assert np.allclose(raw_ds.p, tdn_restored.p, atol=1e-12)
        assert np.allclose(raw_ds.phi, tdn_restored.phi, atol=1e-12)

        tr, ev = raw_ds.split_by_time(eval_fraction=0.2, max_train=64, max_eval=32, seed=42)
        assert tr.coords[:, 2].max() < ev.coords[:, 2].min()
