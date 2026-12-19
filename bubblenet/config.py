from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FluidProperties:
    """Two-phase density, viscosity, and interface width parameters."""

    density_gas: float = 0.25
    density_liquid: float = 958.0
    viscosity_gas: float = 5.5
    viscosity_liquid: float = 0.0002
    interface_epsilon: float = 0.4301026842320369
    grad_eps: float = 1e-12

    def validate(self) -> None:
        if self.interface_epsilon <= 0.0:
            raise ValueError("interface_epsilon must be positive")
        if self.grad_eps <= 0.0:
            raise ValueError("grad_eps must be positive")


@dataclass(frozen=True)
class BubbleNetConfig:
    """Configuration for BubbleNet training and inference."""

    mode: str = "semi_pinn"
    hidden_layers: tuple[int, ...] = (30, 30, 30, 30, 30, 30, 30, 30, 30, 30)
    adam_steps: int = 2000
    adam_lr: float = 1e-3
    lbfgs_steps: int = 200
    pde_weight: float = 1.0
    seed: int = 1234
    device: str = "auto"
    fluid: FluidProperties = field(default_factory=FluidProperties)

    def validate(self) -> None:
        valid_modes = {"dnn", "semi_pinn", "pinn_v2"}
        if self.mode not in valid_modes:
            raise ValueError(f"mode must be one of {sorted(valid_modes)}, got {self.mode!r}")
        if not self.hidden_layers or any(w <= 0 for w in self.hidden_layers):
            raise ValueError("hidden_layers must contain positive integers")
        if self.adam_steps < 0 or self.lbfgs_steps < 0:
            raise ValueError("adam_steps and lbfgs_steps must be non-negative")
        if self.adam_lr <= 0.0:
            raise ValueError("adam_lr must be positive")
        if self.pde_weight < 0.0:
            raise ValueError("pde_weight must be non-negative")
        self.fluid.validate()
