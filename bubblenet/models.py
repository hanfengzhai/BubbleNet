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
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        lb = np.asarray(lower_bound, dtype=np.float64).reshape(1, in_dim)
        ub = np.asarray(upper_bound, dtype=np.float64).reshape(1, in_dim)
        span = np.where(np.abs(ub - lb) > 1e-12, ub - lb, 1.0)
        self.register_buffer("lb", torch.tensor(lb, dtype=dtype))
        self.register_buffer("span", torch.tensor(span, dtype=dtype))

        dims = [in_dim, *hidden_layers, out_dim]
        layers: list[nn.Module] = []
        for idx in range(len(dims) - 1):
            linear = nn.Linear(dims[idx], dims[idx + 1], dtype=dtype)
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
    """BubbleNet model supporting direct DNN, stream-function semi-PINN, and PINN v2.

    Uses dimensional output scaling (psi = L_ref * U_ref * psi_hat, p = p_offset + p_scale * p_hat)
    so SI-scale microchannel domains (10^-5 m, 800 Pa) stay O(1)-conditioned while preserving
    du/dx + dv/dy = 0 identically.
    """

    def __init__(
        self,
        mode: str,
        hidden_layers: tuple[int, ...],
        lower_bound: np.ndarray,
        upper_bound: np.ndarray,
        dtype: torch.dtype = torch.float32,
        velocity_scale: float = 1.0,
        pressure_offset: float = 0.0,
        pressure_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if mode not in {"dnn", "semi_pinn", "pinn_v2"}:
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.mode = mode
        lb = np.asarray(lower_bound, dtype=np.float64).ravel()
        ub = np.asarray(upper_bound, dtype=np.float64).ravel()
        span_x = max(float(abs(ub[0] - lb[0])), 1e-12)
        span_y = max(float(abs(ub[1] - lb[1])), 1e-12)
        l_ref = 0.5 * min(span_x, span_y)
        u_ref = max(float(velocity_scale), 1e-12)
        p_ref = max(float(pressure_scale), 1e-12)

        self.register_buffer("velocity_scale", torch.tensor(u_ref, dtype=dtype))
        self.register_buffer("psi_scale", torch.tensor(l_ref * u_ref, dtype=dtype))
        self.register_buffer("pressure_offset", torch.tensor(float(pressure_offset), dtype=dtype))
        self.register_buffer("pressure_scale", torch.tensor(p_ref, dtype=dtype))

        if mode == "dnn":
            self.u_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound, dtype=dtype)
            self.v_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound, dtype=dtype)
            self.psi_net = None
        else:
            self.u_net = None
            self.v_net = None
            self.psi_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound, dtype=dtype)
        self.p_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound, dtype=dtype)
        self.phi_net = CoordinateMLP(3, hidden_layers, 1, lower_bound, upper_bound, dtype=dtype)

    def set_output_scales(
        self,
        velocity_scale: float,
        pressure_offset: float,
        pressure_scale: float,
    ) -> None:
        u_ref = max(float(velocity_scale), 1e-12)
        p_ref = max(float(pressure_scale), 1e-12)
        ref_net = self.p_net
        span = ref_net.span.detach().cpu().numpy().ravel()
        l_ref = 0.5 * min(max(float(span[0]), 1e-12), max(float(span[1]), 1e-12))
        self.velocity_scale.fill_(u_ref)
        self.psi_scale.fill_(l_ref * u_ref)
        self.pressure_offset.fill_(float(pressure_offset))
        self.pressure_scale.fill_(p_ref)

    def predict_fields(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
        create_graph: bool = False,
    ) -> dict[str, torch.Tensor]:
        coords = torch.cat([x, y, t], dim=1)
        p_val = self.pressure_offset + self.pressure_scale * self.p_net(coords)
        phi_val = self.phi_net(coords)
        if self.mode == "dnn":
            if self.u_net is None or self.v_net is None:
                raise RuntimeError("Velocity subnetworks are not initialized for dnn mode")
            u_val = self.velocity_scale * self.u_net(coords)
            v_val = self.velocity_scale * self.v_net(coords)
            return {"u": u_val, "v": v_val, "p": p_val, "phi": phi_val}

        if self.psi_net is None:
            raise RuntimeError("Stream-function subnetwork is not initialized")
        psi = self.psi_scale * self.psi_net(coords)
        ones = torch.ones_like(psi)
        u_val = torch.autograd.grad(psi, y, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        v_val = -torch.autograd.grad(psi, x, grad_outputs=ones, create_graph=create_graph, retain_graph=True)[0]
        return {"psi": psi, "u": u_val, "v": v_val, "p": p_val, "phi": phi_val}
