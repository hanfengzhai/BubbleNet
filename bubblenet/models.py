from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class CoordinateMLP(nn.Module):
    """Tanh multilayer perceptron with input normalization to [-1, 1]."""

    def __init__(
        self,
        in_dim: int,
        hidden_layers: tuple[int, ...],
        out_dim: int,
        lower_bound: np.ndarray,
        upper_bound: np.ndarray,
    ) -> None:
        super().__init__()
        lb = np.asarray(lower_bound, dtype=np.float32).reshape(1, in_dim)
        ub = np.asarray(upper_bound, dtype=np.float32).reshape(1, in_dim)
        span = np.where(np.abs(ub - lb) > 1e-12, ub - lb, 1.0)
        self.register_buffer("lb", torch.from_numpy(lb))
        self.register_buffer("span", torch.from_numpy(span.astype(np.float32)))

        dims = [in_dim, *hidden_layers, out_dim]
        layers: list[nn.Module] = []
        for idx in range(len(dims) - 1):
            linear = nn.Linear(dims[idx], dims[idx + 1])
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if idx < len(dims) - 2:
                layers.append(nn.Tanh())
        self.network = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        scaled = 2.0 * (coords - self.lb) / self.span - 1.0
        return self.network(scaled)


class BubbleNetModel(nn.Module):
    """BubbleNet model supporting direct DNN, stream-function semi-PINN, and PINN v2."""

    def __init__(
        self,
        mode: str,
        hidden_layers: tuple[int, ...],
        lower_bound: np.ndarray,
        upper_bound: np.ndarray,
    ) -> None:
        super().__init__()
        if mode not in {"dnn", "semi_pinn", "pinn_v2"}:
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.mode = mode
        if mode == "dnn":
            self.u_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound)
            self.v_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound)
            self.psi_net = None
        else:
            self.u_net = None
            self.v_net = None
            self.psi_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound)
        self.p_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound)
        self.phi_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound)

    def predict_fields(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
        create_graph: bool = False,
    ) -> dict[str, torch.Tensor]:
        coords = torch.cat([x, y, t], dim=1)
        p_val = self.p_net(coords)
        phi_val = self.phi_net(coords)
        if self.mode == "dnn":
            if self.u_net is None or self.v_net is None:
                raise RuntimeError("Velocity subnetworks are not initialized for dnn mode")
            return {"u": self.u_net(coords), "v": self.v_net(coords), "p": p_val, "phi": phi_val}

        if self.psi_net is None:
            raise RuntimeError("Stream-function subnetwork is not initialized")
        psi = self.psi_net(coords)
        ones = torch.ones_like(psi)
        u_val = torch.autograd.grad(psi, y, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        v_val = -torch.autograd.grad(psi, x, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        return {"psi": psi, "u": u_val, "v": v_val, "p": p_val, "phi": phi_val}
