from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from bubblenet.config import BubbleNetConfig
from bubblenet.data import BubbleFieldDataset
from bubblenet.models import BubbleNetModel
from bubblenet.physics import BubblePhysicsResidual


@dataclass
class TrainingSummary:
    initial_loss: float
    final_loss: float
    loss_history: list[float]


def _r2_score(target: np.ndarray, pred: np.ndarray) -> float:
    y_true = np.asarray(target, dtype=np.float64).ravel()
    y_pred = np.asarray(pred, dtype=np.float64).ravel()
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-24:
        return 1.0 if ss_res <= 1e-24 else 0.0
    return 1.0 - ss_res / ss_tot


class BubbleNetTrainer:
    """Train and evaluate BubbleNet models with Adam and optional L-BFGS refinement."""

    def __init__(self, config: BubbleNetConfig, lower_bound: np.ndarray, upper_bound: np.ndarray) -> None:
        config.validate()
        self.config = config
        self.device = self._resolve_device(config.device)
        self.dtype = torch.float64 if config.dtype == "float64" else torch.float32
        self.lower_bound = np.asarray(lower_bound, dtype=np.float64).ravel()
        self.upper_bound = np.asarray(upper_bound, dtype=np.float64).ravel()
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        self.model = BubbleNetModel(
            mode=config.mode,
            hidden_layers=config.hidden_layers,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            dtype=self.dtype,
        ).to(self.device)
        self.physics = BubblePhysicsResidual(config.fluid)
        self._residual_scales: dict[str, float] = {"phase": 1.0, "momentum": 1.0, "poisson": 1.0}

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(requested)

    def _compute_residual_scales(self, dataset: BubbleFieldDataset) -> dict[str, float]:
        span = np.maximum(self.upper_bound - self.lower_bound, 1e-12)
        l_ref = max(float(span[0]), float(span[1]), 1e-12)
        t_ref = max(float(span[2]), 1e-12)
        u_ref = max(float(np.max(np.abs(dataset.u))), float(np.max(np.abs(dataset.v))), 1e-12)
        p_span = max(float(np.max(dataset.p) - np.min(dataset.p)), float(np.max(np.abs(dataset.p))), 1e-12)
        f = self.config.fluid
        rho_ref = max(f.density_liquid, f.density_gas)
        mu_ref = max(f.viscosity_liquid, f.viscosity_gas)

        phase_scale = max(1.0 / t_ref, u_ref / l_ref, f.reinit_gamma * f.interface_epsilon / (l_ref ** 2), 1e-12)
        mom_scale = max(
            rho_ref * u_ref / t_ref,
            rho_ref * (u_ref ** 2) / l_ref,
            p_span / l_ref,
            mu_ref * u_ref / (l_ref ** 2),
            1e-12,
        )
        poisson_scale = max(p_span / (l_ref ** 2), rho_ref * (u_ref ** 2) / (l_ref ** 2), 1e-12)
        return {"phase": phase_scale, "momentum": mom_scale, "poisson": poisson_scale}

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        use_pde = self.config.mode == "pinn_v2" and self.config.pde_weight > 0.0
        use_poisson = self.config.poisson_weight > 0.0
        needs_xy_grad = self.config.mode != "dnn" or use_pde or use_poisson
        x = batch["x"].detach().requires_grad_(needs_xy_grad)
        y = batch["y"].detach().requires_grad_(needs_xy_grad)
        t = batch["t"].detach().requires_grad_(use_pde)

        pred = self.model.predict_fields(x, y, t, create_graph=needs_xy_grad)
        u_s = self.model.velocity_scale
        p_s = self.model.pressure_scale
        data_loss = (
            torch.mean(((pred["u"] - batch["u"]) / u_s) ** 2)
            + torch.mean(((pred["v"] - batch["v"]) / u_s) ** 2)
            + torch.mean(((pred["p"] - batch["p"]) / p_s) ** 2)
            + torch.mean((pred["phi"] - batch["phi"]) ** 2)
        )
        total_loss = data_loss

        if use_pde:
            res = self.physics.compute_residuals(
                pred["u"],
                pred["v"],
                pred["p"],
                pred["phi"],
                x,
                y,
                t,
                residual_scales=self._residual_scales,
            )
            pde_loss = (
                torch.mean(res["phase"] ** 2)
                + torch.mean(res["momentum_x"] ** 2)
                + torch.mean(res["momentum_y"] ** 2)
            )
            total_loss = total_loss + self.config.pde_weight * pde_loss

        if use_poisson:
            pois = self.physics.pressure_poisson(pred["u"], pred["v"], pred["p"], pred["phi"], x, y)
            pois = pois / max(self._residual_scales.get("poisson", 1.0), 1e-12)
            total_loss = total_loss + self.config.poisson_weight * torch.mean(pois ** 2)

        return total_loss

    def fit(self, dataset: BubbleFieldDataset) -> TrainingSummary:
        if self.config.mode == "pinn_v2" and self.config.pde_weight > 0.0 and dataset.is_normalized:
            raise ValueError(
                "mode='pinn_v2' physical PDE residuals require un-normalized physical-unit data "
                "(load Data/singlebubble_noNorm.mat, Data/multibubble_noNorm.mat, or pass restore_physical=True)."
            )
        if self.config.mode != "dnn" and dataset.normalization_mode == "independent_tdn":
            # Independent per-step u/v normalization breaks du/dx + dv/dy = 0 whenever s_u(t) != s_v(t).
            pass
        u_ref = max(float(np.max(np.abs(dataset.u))), float(np.max(np.abs(dataset.v))), 1e-12)
        p_mean = float(np.mean(dataset.p))
        p_std = float(np.std(dataset.p))
        p_ref = p_std if p_std > 1e-12 else max(float(np.max(np.abs(dataset.p))), 1.0)
        self.model.set_output_scales(velocity_scale=u_ref, pressure_offset=p_mean, pressure_scale=p_ref)
        self._residual_scales = self._compute_residual_scales(dataset)
        batch = dataset.to_tensors(self.device, dtype=self.dtype)
        history: list[float] = []
        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.adam_lr)
        for _ in range(self.config.adam_steps):
            optimizer.zero_grad()
            loss = self.compute_loss(batch)
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach().cpu().item()))

        if self.config.lbfgs_steps > 0:
            lbfgs = torch.optim.LBFGS(
                self.model.parameters(),
                max_iter=self.config.lbfgs_steps,
                line_search_fn="strong_wolfe",
            )

            def closure() -> torch.Tensor:
                lbfgs.zero_grad()
                loss_val = self.compute_loss(batch)
                loss_val.backward()
                return loss_val

            lbfgs.step(closure)
            post_lbfgs = float(self.compute_loss(batch).detach().cpu().item())
            history.append(post_lbfgs)

        if not history:
            history.append(float(self.compute_loss(batch).detach().cpu().item()))
        return TrainingSummary(
            initial_loss=history[0],
            final_loss=history[-1],
            loss_history=history,
        )

    def predict(self, coords: np.ndarray) -> dict[str, np.ndarray]:
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected coords shape (M, 3), got {arr.shape}")
        self.model.eval()
        if self.config.mode == "dnn":
            with torch.no_grad():
                x = torch.tensor(arr[:, 0:1], dtype=self.dtype, device=self.device)
                y = torch.tensor(arr[:, 1:2], dtype=self.dtype, device=self.device)
                t = torch.tensor(arr[:, 2:3], dtype=self.dtype, device=self.device)
                pred = self.model.predict_fields(x, y, t, create_graph=False)
                return {k: v.detach().cpu().numpy() for k, v in pred.items() if k in {"u", "v", "p", "phi"}}

        x = torch.tensor(arr[:, 0:1], dtype=self.dtype, device=self.device, requires_grad=True)
        y = torch.tensor(arr[:, 1:2], dtype=self.dtype, device=self.device, requires_grad=True)
        t = torch.tensor(arr[:, 2:3], dtype=self.dtype, device=self.device)
        pred = self.model.predict_fields(x, y, t, create_graph=False)
        return {k: v.detach().cpu().numpy() for k, v in pred.items() if k in {"u", "v", "p", "phi"}}

    def compute_divergence(self, coords: np.ndarray) -> np.ndarray:
        """Compute predicted velocity divergence du/dx + dv/dy at query coordinates."""
        arr = np.asarray(coords, dtype=np.float64)
        self.model.eval()
        x = torch.tensor(arr[:, 0:1], dtype=self.dtype, device=self.device, requires_grad=True)
        y = torch.tensor(arr[:, 1:2], dtype=self.dtype, device=self.device, requires_grad=True)
        t = torch.tensor(arr[:, 2:3], dtype=self.dtype, device=self.device)
        pred = self.model.predict_fields(x, y, t, create_graph=True)
        div = self.physics.divergence(pred["u"], pred["v"], x, y, create_graph=False)
        return div.detach().cpu().numpy()

    def evaluate(self, dataset: BubbleFieldDataset) -> dict[str, float]:
        pred = self.predict(dataset.coords)
        targets = {"u": dataset.u, "v": dataset.v, "p": dataset.p, "phi": dataset.phi}
        metrics: dict[str, float] = {}
        for name, target in targets.items():
            denom = float(np.linalg.norm(target))
            err = float(np.linalg.norm(target - pred[name])) / (denom if denom > 1e-12 else 1.0)
            metrics[f"rel_l2_{name}"] = err
            metrics[f"r2_{name}"] = _r2_score(target, pred[name])
        div = self.compute_divergence(dataset.coords)
        span = np.maximum(self.upper_bound - self.lower_bound, 1e-12)
        l_ref = max(float(min(span[0], span[1])), 1e-12)
        u_ref = max(float(self.model.velocity_scale.item()), 1e-12)
        div_scale = u_ref / l_ref
        metrics["max_abs_divergence"] = float(np.max(np.abs(div)))
        metrics["rms_divergence"] = float(np.sqrt(np.mean(div ** 2)))
        metrics["norm_max_divergence"] = float(np.max(np.abs(div)) / div_scale)
        return metrics


class PhysicsInformedNN:
    """Backward-compatible adapter matching Code/bubble_PhysNet.py in PyTorch 2."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        p: np.ndarray,
        phil: np.ndarray,
        layers: list[int] | tuple[int, ...],
        mode: str = "semi_pinn",
        device: str = "auto",
        config: BubbleNetConfig | None = None,
    ) -> None:
        coords = np.concatenate(
            [
                np.asarray(x, dtype=np.float64).reshape(-1, 1),
                np.asarray(y, dtype=np.float64).reshape(-1, 1),
                np.asarray(t, dtype=np.float64).reshape(-1, 1),
            ],
            axis=1,
        )
        self.dataset = BubbleFieldDataset(
            coords=coords,
            u=np.asarray(u, dtype=np.float64).reshape(-1, 1),
            v=np.asarray(v, dtype=np.float64).reshape(-1, 1),
            p=np.asarray(p, dtype=np.float64).reshape(-1, 1),
            phi=np.asarray(phil, dtype=np.float64).reshape(-1, 1),
            spatial_coords=coords[:, :2],
            time_values=coords[:, 2:3],
        )
        hidden = tuple(int(w) for w in layers[1:-1]) if len(layers) > 2 else (30,)
        lb, ub = self.dataset.bounds()
        if config is None:
            self.config = BubbleNetConfig(mode=mode, hidden_layers=hidden, adam_steps=0, lbfgs_steps=0, device=device)
        else:
            self.config = replace(config, hidden_layers=hidden)
        self.trainer = BubbleNetTrainer(self.config, lb, ub)

    def train(self, n_iter: int, lbfgs_steps: int = 0) -> TrainingSummary:
        self.config = replace(self.config, adam_steps=int(n_iter), lbfgs_steps=int(lbfgs_steps))
        self.trainer.config = self.config
        return self.trainer.fit(self.dataset)

    def _predict_all(self, x_star: np.ndarray, y_star: np.ndarray, t_star: np.ndarray) -> dict[str, np.ndarray]:
        coords = np.concatenate(
            [
                np.asarray(x_star, dtype=np.float64).reshape(-1, 1),
                np.asarray(y_star, dtype=np.float64).reshape(-1, 1),
                np.asarray(t_star, dtype=np.float64).reshape(-1, 1),
            ],
            axis=1,
        )
        return self.trainer.predict(coords)

    def predict_u(self, x_star: np.ndarray, y_star: np.ndarray, t_star: np.ndarray) -> np.ndarray:
        return self._predict_all(x_star, y_star, t_star)["u"]

    def predict_v(self, x_star: np.ndarray, y_star: np.ndarray, t_star: np.ndarray) -> np.ndarray:
        return self._predict_all(x_star, y_star, t_star)["v"]

    def predict_p(self, x_star: np.ndarray, y_star: np.ndarray, t_star: np.ndarray) -> np.ndarray:
        return self._predict_all(x_star, y_star, t_star)["p"]

    def predict_phil(self, x_star: np.ndarray, y_star: np.ndarray, t_star: np.ndarray) -> np.ndarray:
        return self._predict_all(x_star, y_star, t_star)["phi"]
