from __future__ import annotations

from dataclasses import dataclass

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


class BubbleNetTrainer:
    """Train and evaluate BubbleNet models with Adam and optional L-BFGS refinement."""

    def __init__(self, config: BubbleNetConfig, lower_bound: np.ndarray, upper_bound: np.ndarray) -> None:
        config.validate()
        self.config = config
        self.device = self._resolve_device(config.device)
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        self.model = BubbleNetModel(
            mode=config.mode,
            hidden_layers=config.hidden_layers,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        ).to(self.device)
        self.physics = BubblePhysicsResidual(config.fluid)

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(requested)

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        needs_grad = self.config.mode != "dnn"
        x = batch["x"].detach().requires_grad_(needs_grad)
        y = batch["y"].detach().requires_grad_(needs_grad)
        t = batch["t"].detach().requires_grad_(self.config.mode == "pinn_v2")

        pred = self.model.predict_fields(x, y, t, create_graph=needs_grad)
        data_loss = (
            torch.mean((pred["u"] - batch["u"]) ** 2)
            + torch.mean((pred["v"] - batch["v"]) ** 2)
            + torch.mean((pred["p"] - batch["p"]) ** 2)
            + torch.mean((pred["phi"] - batch["phi"]) ** 2)
        )
        if self.config.mode != "pinn_v2" or self.config.pde_weight == 0.0:
            return data_loss

        res = self.physics.compute_residuals(
            pred["u"], pred["v"], pred["p"], pred["phi"], x, y, t
        )
        pde_loss = (
            torch.mean(res["phase"] ** 2)
            + torch.mean(res["momentum_x"] ** 2)
            + torch.mean(res["momentum_y"] ** 2)
        )
        return data_loss + self.config.pde_weight * pde_loss

    def fit(self, dataset: BubbleFieldDataset) -> TrainingSummary:
        batch = dataset.to_tensors(self.device)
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
        arr = np.asarray(coords, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected coords shape (M, 3), got {arr.shape}")
        self.model.eval()
        needs_grad = self.config.mode != "dnn"
        x = torch.tensor(arr[:, 0:1], device=self.device, requires_grad=needs_grad)
        y = torch.tensor(arr[:, 1:2], device=self.device, requires_grad=needs_grad)
        t = torch.tensor(arr[:, 2:3], device=self.device)
        pred = self.model.predict_fields(x, y, t, create_graph=False)
        return {k: v.detach().cpu().numpy() for k, v in pred.items() if k in {"u", "v", "p", "phi"}}

    def evaluate(self, dataset: BubbleFieldDataset) -> dict[str, float]:
        pred = self.predict(dataset.coords)
        targets = {"u": dataset.u, "v": dataset.v, "p": dataset.p, "phi": dataset.phi}
        metrics: dict[str, float] = {}
        for name, target in targets.items():
            denom = float(np.linalg.norm(target))
            err = float(np.linalg.norm(target - pred[name])) / (denom if denom > 1e-12 else 1.0)
            metrics[f"rel_l2_{name}"] = err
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
    ) -> None:
        coords = np.concatenate(
            [np.asarray(x, dtype=np.float64).reshape(-1, 1), np.asarray(y, dtype=np.float64).reshape(-1, 1), np.asarray(t, dtype=np.float64).reshape(-1, 1)],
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
        self.config = BubbleNetConfig(mode=mode, hidden_layers=hidden, adam_steps=0, lbfgs_steps=0, device=device)
        self.trainer = BubbleNetTrainer(self.config, lb, ub)

    def train(self, n_iter: int, lbfgs_steps: int = 0) -> TrainingSummary:
        self.trainer.config = BubbleNetConfig(
            mode=self.config.mode,
            hidden_layers=self.config.hidden_layers,
            adam_steps=int(n_iter),
            lbfgs_steps=int(lbfgs_steps),
            device=self.config.device,
        )
        return self.trainer.fit(self.dataset)

    def _predict_all(self, x_star: np.ndarray, y_star: np.ndarray, t_star: np.ndarray) -> dict[str, np.ndarray]:
        coords = np.concatenate(
            [np.asarray(x_star).reshape(-1, 1), np.asarray(y_star).reshape(-1, 1), np.asarray(t_star).reshape(-1, 1)],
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
