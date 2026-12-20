from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import torch


class TimeStepNormalizer:
    """Normalize each 2D field matrix (N_space, N_time) column-by-column.

    Default mode='max' divides by the signed column maximum to match
    Code/TimeDiscretizedNormalizer.m exactly; mode='abs_max' divides by max(|col|).
    """

    def __init__(self, mode: str = "max", eps: float = 1e-12) -> None:
        if mode not in {"max", "abs_max"}:
            raise ValueError(f"mode must be 'max' or 'abs_max', got {mode!r}")
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        self.mode = mode
        self.eps = float(eps)
        self.scales_: np.ndarray | None = None

    def fit(self, field: np.ndarray) -> TimeStepNormalizer:
        arr = np.asarray(field, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N_space, N_time), got shape {arr.shape}")
        ref = np.max(arr, axis=0, keepdims=True) if self.mode == "max" else np.max(np.abs(arr), axis=0, keepdims=True)
        self.scales_ = np.where(np.abs(ref) > self.eps, ref, 1.0)
        return self

    def transform(self, field: np.ndarray) -> np.ndarray:
        if self.scales_ is None:
            raise ValueError("TimeStepNormalizer must be fitted before transform")
        return np.asarray(field, dtype=np.float64) / self.scales_

    def fit_transform(self, field: np.ndarray) -> np.ndarray:
        return self.fit(field).transform(field)

    def inverse_transform(self, field: np.ndarray) -> np.ndarray:
        if self.scales_ is None:
            raise ValueError("TimeStepNormalizer must be fitted before inverse_transform")
        return np.asarray(field, dtype=np.float64) * self.scales_


@dataclass
class BubbleFieldDataset:
    """Container for space-time coordinates and bubble flow fields (u, v, p, phi)."""

    coords: np.ndarray
    u: np.ndarray
    v: np.ndarray
    p: np.ndarray
    phi: np.ndarray
    spatial_coords: np.ndarray
    time_values: np.ndarray

    @classmethod
    def from_mat(
        cls,
        mat_path: str | Path,
        normalize_per_step: bool = False,
        norm_mode: str = "max",
    ) -> BubbleFieldDataset:
        path = Path(mat_path)
        if not path.is_file():
            raise ValueError(f"Dataset file not found: {path}")
        raw = scipy.io.loadmat(str(path))

        x_key = next((k for k in ("X", "X_star") if k in raw), None)
        phi_key = next((k for k in ("phil", "phi") if k in raw), None)
        missing = [k for k in ("t", "u", "v", "p") if k not in raw]
        if x_key is None:
            missing.append("X/X_star")
        if phi_key is None:
            missing.append("phil/phi")
        if missing:
            raise ValueError(f"Missing keys in {path}: {missing}")

        spatial = np.asarray(raw[x_key], dtype=np.float64)
        if spatial.ndim == 2 and spatial.shape[0] == 2 and spatial.shape[1] != 2:
            spatial = spatial.T
        t_vec = np.asarray(raw["t"], dtype=np.float64).reshape(-1, 1)
        u_mat = np.asarray(raw["u"], dtype=np.float64)
        v_mat = np.asarray(raw["v"], dtype=np.float64)
        p_mat = np.asarray(raw["p"], dtype=np.float64)
        phi_mat = np.asarray(raw[phi_key], dtype=np.float64)

        if normalize_per_step:
            u_mat = TimeStepNormalizer(mode=norm_mode).fit_transform(u_mat)
            v_mat = TimeStepNormalizer(mode=norm_mode).fit_transform(v_mat)
            p_mat = TimeStepNormalizer(mode=norm_mode).fit_transform(p_mat)
            phi_mat = TimeStepNormalizer(mode=norm_mode).fit_transform(phi_mat)

        return cls.from_grid_matrices(spatial, t_vec, u_mat, v_mat, p_mat, phi_mat)

    @classmethod
    def from_grid_matrices(
        cls,
        spatial_coords: np.ndarray,
        time_values: np.ndarray,
        u_mat: np.ndarray,
        v_mat: np.ndarray,
        p_mat: np.ndarray,
        phi_mat: np.ndarray,
    ) -> BubbleFieldDataset:
        spatial = np.asarray(spatial_coords, dtype=np.float64)
        t_vec = np.asarray(time_values, dtype=np.float64).reshape(-1, 1)
        n_pts = spatial.shape[0]
        n_steps = t_vec.shape[0]
        if spatial.ndim != 2 or spatial.shape[1] != 2:
            raise ValueError(f"spatial_coords must have shape (N, 2), got {spatial.shape}")
        for name, mat in (("u", u_mat), ("v", v_mat), ("p", p_mat), ("phi", phi_mat)):
            if mat.shape != (n_pts, n_steps):
                raise ValueError(f"Field {name} shape {mat.shape} does not match ({n_pts}, {n_steps})")

        xx = np.tile(spatial[:, 0:1], (1, n_steps)).reshape(-1, 1)
        yy = np.tile(spatial[:, 1:2], (1, n_steps)).reshape(-1, 1)
        tt = np.tile(t_vec.T, (n_pts, 1)).reshape(-1, 1)
        coords = np.concatenate([xx, yy, tt], axis=1)

        return cls(
            coords=coords,
            u=u_mat.reshape(-1, 1),
            v=v_mat.reshape(-1, 1),
            p=p_mat.reshape(-1, 1),
            phi=phi_mat.reshape(-1, 1),
            spatial_coords=spatial,
            time_values=t_vec,
        )

    def sample_subset(self, n_samples: int, seed: int = 1234) -> BubbleFieldDataset:
        total = self.coords.shape[0]
        if n_samples <= 0 or n_samples > total:
            raise ValueError(f"n_samples must be in [1, {total}], got {n_samples}")
        rng = np.random.default_rng(seed)
        idx = rng.choice(total, size=n_samples, replace=False)
        return self._slice(idx)

    def split_train_eval(
        self, n_train: int, n_eval: int, seed: int = 1234
    ) -> tuple[BubbleFieldDataset, BubbleFieldDataset]:
        total = self.coords.shape[0]
        if n_train <= 0 or n_eval <= 0 or (n_train + n_eval) > total:
            raise ValueError(f"Invalid split ({n_train}, {n_eval}) for dataset size {total}")
        rng = np.random.default_rng(seed)
        perm = rng.choice(total, size=n_train + n_eval, replace=False)
        return self._slice(perm[:n_train]), self._slice(perm[n_train:])

    def _slice(self, idx: np.ndarray) -> BubbleFieldDataset:
        return BubbleFieldDataset(
            coords=self.coords[idx],
            u=self.u[idx],
            v=self.v[idx],
            p=self.p[idx],
            phi=self.phi[idx],
            spatial_coords=self.spatial_coords,
            time_values=self.time_values,
        )

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.coords.min(axis=0), self.coords.max(axis=0)

    def to_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        dtype = torch.float32
        return {
            "x": torch.tensor(self.coords[:, 0:1], dtype=dtype, device=device),
            "y": torch.tensor(self.coords[:, 1:2], dtype=dtype, device=device),
            "t": torch.tensor(self.coords[:, 2:3], dtype=dtype, device=device),
            "u": torch.tensor(self.u, dtype=dtype, device=device),
            "v": torch.tensor(self.v, dtype=dtype, device=device),
            "p": torch.tensor(self.p, dtype=dtype, device=device),
            "phi": torch.tensor(self.phi, dtype=dtype, device=device),
        }
