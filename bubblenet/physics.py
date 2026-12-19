from __future__ import annotations

import torch

from bubblenet.config import FluidProperties


class BubblePhysicsResidual:
    """Two-phase incompressible Navier-Stokes and conservative phase-field residuals."""

    def __init__(self, fluid: FluidProperties) -> None:
        fluid.validate()
        self.fluid = fluid

    @staticmethod
    def _grad(field: torch.Tensor, coord: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
        return torch.autograd.grad(
            field,
            coord,
            grad_outputs=torch.ones_like(field),
            create_graph=create_graph,
            retain_graph=True,
        )[0]

    def divergence(self, u: torch.Tensor, v: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        u_x = self._grad(u, x, create_graph=False)
        v_y = self._grad(v, y, create_graph=False)
        return u_x + v_y

    def compute_residuals(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        phi: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        u_t = self._grad(u, t)
        u_x = self._grad(u, x)
        u_y = self._grad(u, y)
        u_xx = self._grad(u_x, x)
        u_yy = self._grad(u_y, y)

        v_t = self._grad(v, t)
        v_x = self._grad(v, x)
        v_y = self._grad(v, y)
        v_xx = self._grad(v_x, x)
        v_yy = self._grad(v_y, y)

        p_x = self._grad(p, x)
        p_y = self._grad(p, y)

        phi_t = self._grad(phi, t)
        phi_x = self._grad(phi, x)
        phi_y = self._grad(phi, y)
        phi_xx = self._grad(phi_x, x)
        phi_yy = self._grad(phi_y, y)

        f = self.fluid
        rho = f.density_gas + phi * (f.density_liquid - f.density_gas)
        mu = f.viscosity_gas + phi * (f.viscosity_liquid - f.viscosity_gas)

        grad_phi_norm = torch.sqrt(phi_x * phi_x + phi_y * phi_y + f.grad_eps)
        phase_res = (
            (1.0 / f.interface_epsilon) * (phi_t + u * phi_x + v * phi_y)
            - (phi_xx + phi_yy) * (1.0 - (phi * (1.0 - phi)) / (f.interface_epsilon * grad_phi_norm))
        )
        mom_x = rho * (u_t + u * u_x + v * u_y) + p_x - mu * (u_xx + u_yy)
        mom_y = rho * (v_t + u * v_x + v * v_y) + p_y - mu * (v_xx + v_yy)
        return {"phase": phase_res, "momentum_x": mom_x, "momentum_y": mom_y}
