from __future__ import annotations

import torch

from bubblenet.config import FluidProperties


class BubblePhysicsResidual:
    """Two-phase incompressible Navier-Stokes, pressure Poisson, and Level Set PDE residuals."""

    def __init__(self, fluid: FluidProperties) -> None:
        fluid.validate()
        self.fluid = fluid

    @staticmethod
    def _grad(field: torch.Tensor, coord: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
        if not field.requires_grad:
            return torch.zeros_like(coord)
        grad = torch.autograd.grad(
            field,
            coord,
            grad_outputs=torch.ones_like(field),
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=True,
        )[0]
        return torch.zeros_like(coord) if grad is None else grad

    def mixture_properties(self, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute local mixture density and viscosity (phi=0 liquid, phi=1 gas)."""
        f = self.fluid
        phi_c = torch.clamp(phi, 0.0, 1.0)
        rho = f.density_liquid + phi_c * (f.density_gas - f.density_liquid)
        mu = f.viscosity_liquid + phi_c * (f.viscosity_gas - f.viscosity_liquid)
        return rho, mu

    def divergence(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        create_graph: bool = False,
    ) -> torch.Tensor:
        u_x = self._grad(u, x, create_graph=create_graph)
        v_y = self._grad(v, y, create_graph=create_graph)
        return u_x + v_y

    def pressure_poisson(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        phi: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        create_graph: bool = True,
    ) -> torch.Tensor:
        """Incompressible pressure Poisson residual: laplacian(p) + rho * (u_x^2 + 2 u_y v_x + v_y^2)."""
        u_x = self._grad(u, x, create_graph=create_graph)
        u_y = self._grad(u, y, create_graph=create_graph)
        v_x = self._grad(v, x, create_graph=create_graph)
        v_y = self._grad(v, y, create_graph=create_graph)
        p_x = self._grad(p, x, create_graph=True)
        p_y = self._grad(p, y, create_graph=True)
        p_xx = self._grad(p_x, x, create_graph=create_graph)
        p_yy = self._grad(p_y, y, create_graph=create_graph)
        rho, _ = self.mixture_properties(phi)
        return (p_xx + p_yy) + rho * (u_x * u_x + 2.0 * u_y * v_x + v_y * v_y)

    def compute_residuals(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        phi: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
        residual_scales: dict[str, float] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute conservative Level Set and variable-viscosity Navier-Stokes momentum residuals."""
        u_t = self._grad(u, t)
        u_x = self._grad(u, x)
        u_y = self._grad(u, y)

        v_t = self._grad(v, t)
        v_x = self._grad(v, x)
        v_y = self._grad(v, y)

        p_x = self._grad(p, x)
        p_y = self._grad(p, y)

        phi_t = self._grad(phi, t)
        phi_x = self._grad(phi, x)
        phi_y = self._grad(phi, y)

        f = self.fluid
        rho, mu = self.mixture_properties(phi)

        # Exact Olsson-Kreiss conservative Level Set flux divergence
        grad_phi_norm = torch.sqrt(phi_x * phi_x + phi_y * phi_y + f.grad_eps)
        flux_x = f.interface_epsilon * phi_x - phi * (1.0 - phi) * (phi_x / grad_phi_norm)
        flux_y = f.interface_epsilon * phi_y - phi * (1.0 - phi) * (phi_y / grad_phi_norm)
        div_flux = self._grad(flux_x, x) + self._grad(flux_y, y)
        phase_res = (phi_t + u * phi_x + v * phi_y) - f.reinit_gamma * div_flux

        # Exact variable-viscosity incompressible stress divergence div(mu * (grad u + grad u^T))
        tau_xx = 2.0 * mu * u_x
        tau_xy = mu * (u_y + v_x)
        tau_yy = 2.0 * mu * v_y
        visc_x = self._grad(tau_xx, x) + self._grad(tau_xy, y)
        visc_y = self._grad(tau_xy, x) + self._grad(tau_yy, y)

        mom_x = rho * (u_t + u * u_x + v * u_y) + p_x - visc_x
        mom_y = rho * (v_t + u * v_x + v * v_y) + p_y - visc_y

        if residual_scales:
            phase_scale = max(float(residual_scales.get("phase", 1.0)), 1e-12)
            mom_scale = max(float(residual_scales.get("momentum", 1.0)), 1e-12)
            phase_res = phase_res / phase_scale
            mom_x = mom_x / mom_scale
            mom_y = mom_y / mom_scale

        return {"phase": phase_res, "momentum_x": mom_x, "momentum_y": mom_y}
