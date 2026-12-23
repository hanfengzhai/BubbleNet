from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FluidProperties:
    """Two-phase air-water density, viscosity, and Level Set interface parameters (SI, 293.15 K).

    Phase convention matches the COMSOL Level Set datasets and AIP Advances 12, 035153 (2022):
    phi = 0 is the liquid phase (water) and phi = 1 is the gas phase (air).
    """

    density_liquid: float = 998.2
    density_gas: float = 1.204
    viscosity_liquid: float = 1.002e-3
    viscosity_gas: float = 1.813e-5
    reinit_gamma: float = 1.0
    interface_epsilon: float = 0.43e-6
    grad_eps: float = 1e-12

    def validate(self) -> None:
        for name in ("density_liquid", "density_gas", "viscosity_liquid", "viscosity_gas"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.reinit_gamma < 0.0:
            raise ValueError("reinit_gamma must be non-negative")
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
    poisson_weight: float = 0.0
    dtype: str = "float32"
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
        if self.poisson_weight < 0.0:
            raise ValueError("poisson_weight must be non-negative")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError(f"dtype must be 'float32' or 'float64', got {self.dtype!r}")
        self.fluid.validate()
