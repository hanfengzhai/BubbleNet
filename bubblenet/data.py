from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io
import torch


class TimeStepNormalizer:
    """Normalize a 2D field matrix (N_space, N_time) column-by-column.

    Default mode='abs_max' divides by max(|col|) to stay sign-preserving even on
    all-negative columns; mode='max' divides by the signed column maximum to match
    archival Code/TimeDiscretizedNormalizer.m.
    """

    def __init__(self, mode: str = "abs_max", eps: float = 1e-12) -> None:
        if mode not in {"max", "abs_max"}:
            raise ValueError(f"mode must be 'max' or 'abs_max', got {mode!r}")
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        self.mode = mode
        self.eps = float(eps)
        self.scales_: np.ndarray | None = None

    def fit(self, field_mat: np.ndarray) -> TimeStepNormalizer:
        arr = np.asarray(field_mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N_space, N_time), got shape {arr.shape}")
        ref = np.max(arr, axis=0, keepdims=True) if self.mode == "max" else np.max(np.abs(arr), axis=0, keepdims=True)
        self.scales_ = np.where(np.abs(ref) > self.eps, ref, 1.0)
        return self

    def transform(self, field_mat: np.ndarray) -> np.ndarray:
        if self.scales_ is None:
            raise ValueError("TimeStepNormalizer must be fitted before transform")
        return np.asarray(field_mat, dtype=np.float64) / self.scales_

    def fit_transform(self, field_mat: np.ndarray) -> np.ndarray:
        return self.fit(field_mat).transform(field_mat)

    def inverse_transform(self, field_mat: np.ndarray) -> np.ndarray:
        if self.scales_ is None:
            raise ValueError("TimeStepNormalizer must be fitted before inverse_transform")
        return np.asarray(field_mat, dtype=np.float64) * self.scales_


class SharedVelocityNormalizer:
    """Divergence-preserving per-step velocity normalizer.

    Uses one shared scalar scale s_vel(t) = max(max|u(:,t)|, max|v(:,t)|) per time step so
    du_tilde/dx + dv_tilde/dy = (1 / s_vel(t)) * (du/dx + dv/dy) = 0 identically.
    """

    def __init__(self, eps: float = 1e-12) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        self.eps = float(eps)
        self.scales_: np.ndarray | None = None

    def fit(self, u_mat: np.ndarray, v_mat: np.ndarray) -> SharedVelocityNormalizer:
        u_arr = np.asarray(u_mat, dtype=np.float64)
        v_arr = np.asarray(v_mat, dtype=np.float64)
        if u_arr.ndim != 2 or u_arr.shape != v_arr.shape:
            raise ValueError(f"Expected matching 2D velocity arrays, got {u_arr.shape} and {v_arr.shape}")
        ref = np.maximum(np.max(np.abs(u_arr), axis=0, keepdims=True), np.max(np.abs(v_arr), axis=0, keepdims=True))
        self.scales_ = np.where(ref > self.eps, ref, 1.0)
        return self

    def transform(self, u_mat: np.ndarray, v_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.scales_ is None:
            raise ValueError("SharedVelocityNormalizer must be fitted before transform")
        return np.asarray(u_mat, dtype=np.float64) / self.scales_, np.asarray(v_mat, dtype=np.float64) / self.scales_

    def fit_transform(self, u_mat: np.ndarray, v_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.fit(u_mat, v_mat).transform(u_mat, v_mat)

    def inverse_transform(self, u_mat: np.ndarray, v_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.scales_ is None:
            raise ValueError("SharedVelocityNormalizer must be fitted before inverse_transform")
        return np.asarray(u_mat, dtype=np.float64) * self.scales_, np.asarray(v_mat, dtype=np.float64) * self.scales_


def _read_scalar(raw: dict, key: str, default: float) -> float:
    if key not in raw:
        return default
    arr = np.asarray(raw[key], dtype=np.float64).ravel()
    return float(arr[0]) if arr.size else default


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
    coord_scale_m: float = 1.0
    time_scale_s: float = 1.0
    is_normalized: bool = False
    normalization_mode: str = "none"
    field_scales: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_mat(
        cls,
        mat_path: str | Path,
        normalize_per_step: bool = False,
        norm_mode: str = "abs_max",
        normalization: str | None = None,
        to_si: bool = False,
        restore_physical: bool = False,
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

        coord_scale_m = _read_scalar(raw, "coord_scale_m", 1e-6)
        time_scale_s = _read_scalar(raw, "time_scale_s", 1e-6)

        stored_scales: dict[str, np.ndarray] = {}
        for field_name, scale_key in (("u", "u_scale"), ("v", "v_scale"), ("p", "p_scale"), ("phi", "phil_scale")):
            if scale_key in raw:
                stored_scales[field_name] = np.asarray(raw[scale_key], dtype=np.float64).reshape(1, -1)

        if "is_normalized" in raw:
            file_is_normalized = bool(int(np.asarray(raw["is_normalized"]).ravel()[0]))
        else:
            file_is_normalized = "tdn" in path.stem.lower()

        if restore_physical and file_is_normalized:
            required = {"u", "v", "p", "phi"}
            if not required.issubset(stored_scales.keys()):
                raise ValueError(f"Cannot restore physical units from {path}: missing scale arrays {sorted(required - stored_scales.keys())}")
            u_mat = u_mat * stored_scales["u"]
            v_mat = v_mat * stored_scales["v"]
            p_mat = p_mat * stored_scales["p"]
            phi_mat = phi_mat * stored_scales["phi"]
            file_is_normalized = False
            stored_scales = {}

        if to_si:
            spatial = spatial * coord_scale_m
            t_vec = t_vec * time_scale_s
            coord_scale_m = 1.0
            time_scale_s = 1.0

        if normalization is None:
            if normalize_per_step:
                normalization = "independent_tdn" if norm_mode == "max" else "shared_velocity"
            else:
                normalization = "none"

        if normalization not in {"none", "shared_velocity", "independent_tdn"}:
            raise ValueError(f"Unsupported normalization: {normalization!r}")

        is_normalized = file_is_normalized
        norm_label = "independent_tdn" if file_is_normalized else "none"
        scales_out = dict(stored_scales)

        if normalization == "shared_velocity":
            vel_norm = SharedVelocityNormalizer()
            u_mat, v_mat = vel_norm.fit_transform(u_mat, v_mat)
            p_norm = TimeStepNormalizer(mode="abs_max")
            p_mat = p_norm.fit_transform(p_mat)
            is_normalized = True
            norm_label = "shared_velocity"
            scales_out = {
                "u": vel_norm.scales_.copy(),
                "v": vel_norm.scales_.copy(),
                "p": p_norm.scales_.copy(),
                "phi": np.ones((1, t_vec.shape[0]), dtype=np.float64),
            }
        elif normalization == "independent_tdn":
            u_norm = TimeStepNormalizer(mode=norm_mode)
            v_norm = TimeStepNormalizer(mode=norm_mode)
            p_norm = TimeStepNormalizer(mode=norm_mode)
            phi_norm = TimeStepNormalizer(mode=norm_mode)
            u_mat = u_norm.fit_transform(u_mat)
            v_mat = v_norm.fit_transform(v_mat)
            p_mat = p_norm.fit_transform(p_mat)
            phi_mat = phi_norm.fit_transform(phi_mat)
            is_normalized = True
            norm_label = "independent_tdn"
            scales_out = {
                "u": u_norm.scales_.copy(),
                "v": v_norm.scales_.copy(),
                "p": p_norm.scales_.copy(),
                "phi": phi_norm.scales_.copy(),
            }

        return cls.from_grid_matrices(
            spatial,
            t_vec,
            u_mat,
            v_mat,
            p_mat,
            phi_mat,
            coord_scale_m=coord_scale_m,
            time_scale_s=time_scale_s,
            is_normalized=is_normalized,
            normalization_mode=norm_label,
            field_scales=scales_out,
        )

    @classmethod
    def from_grid_matrices(
        cls,
        spatial_coords: np.ndarray,
        time_values: np.ndarray,
        u_mat: np.ndarray,
        v_mat: np.ndarray,
        p_mat: np.ndarray,
        phi_mat: np.ndarray,
        coord_scale_m: float = 1.0,
        time_scale_s: float = 1.0,
        is_normalized: bool = False,
        normalization_mode: str = "none",
        field_scales: dict[str, np.ndarray] | None = None,
    ) -> BubbleFieldDataset:
        spatial = np.asarray(spatial_coords, dtype=np.float64)
        t_vec = np.asarray(time_values, dtype=np.float64).reshape(-1, 1)
        n_pts = spatial.shape[0]
        n_steps = t_vec.shape[0]
        if spatial.ndim != 2 or spatial.shape[1] != 2:
            raise ValueError(f"spatial_coords must have shape (N, 2), got {spatial.shape}")
        for name, arr in (("spatial", spatial), ("t", t_vec), ("u", u_mat), ("v", v_mat), ("p", p_mat), ("phi", phi_mat)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Field {name} contains non-finite values")
        for name, mat in (("u", u_mat), ("v", v_mat), ("p", p_mat), ("phi", phi_mat)):
            if mat.shape != (n_pts, n_steps):
                raise ValueError(f"Field {name} shape {mat.shape} does not match ({n_pts}, {n_steps})")

        xx = np.tile(spatial[:, 0:1], (1, n_steps)).reshape(-1, 1)
        yy = np.tile(spatial[:, 1:2], (1, n_steps)).reshape(-1, 1)
        tt = np.tile(t_vec.T, (n_pts, 1)).reshape(-1, 1)
        coords = np.concatenate([xx, yy, tt], axis=1)

        return cls(
            coords=coords,
            u=np.asarray(u_mat, dtype=np.float64).reshape(-1, 1),
            v=np.asarray(v_mat, dtype=np.float64).reshape(-1, 1),
            p=np.asarray(p_mat, dtype=np.float64).reshape(-1, 1),
            phi=np.asarray(phi_mat, dtype=np.float64).reshape(-1, 1),
            spatial_coords=spatial,
            time_values=t_vec,
            coord_scale_m=float(coord_scale_m),
            time_scale_s=float(time_scale_s),
            is_normalized=bool(is_normalized),
            normalization_mode=str(normalization_mode),
            field_scales=dict(field_scales) if field_scales else {},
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

    def split_by_time(
        self, eval_fraction: float = 0.2, max_train: int | None = None, max_eval: int | None = None, seed: int = 1234
    ) -> tuple[BubbleFieldDataset, BubbleFieldDataset]:
        """Chronological train/eval split across distinct time steps (zero temporal leakage)."""
        if not (0.0 < eval_fraction < 1.0):
            raise ValueError(f"eval_fraction must be in (0, 1), got {eval_fraction}")
        unique_t = np.sort(np.unique(self.coords[:, 2]))
        if unique_t.size < 2:
            raise ValueError("Need at least 2 distinct time steps for split_by_time")
        n_eval_t = max(1, int(round(unique_t.size * eval_fraction)))
        n_eval_t = min(n_eval_t, unique_t.size - 1)
        cutoff = unique_t[-n_eval_t]
        train_idx = np.flatnonzero(self.coords[:, 2] < cutoff)
        eval_idx = np.flatnonzero(self.coords[:, 2] >= cutoff)
        rng = np.random.default_rng(seed)
        if max_train is not None and train_idx.size > max_train:
            train_idx = rng.choice(train_idx, size=max_train, replace=False)
        if max_eval is not None and eval_idx.size > max_eval:
            eval_idx = rng.choice(eval_idx, size=max_eval, replace=False)
        return self._slice(train_idx), self._slice(eval_idx)

    def _slice(self, idx: np.ndarray) -> BubbleFieldDataset:
        return BubbleFieldDataset(
            coords=self.coords[idx],
            u=self.u[idx],
            v=self.v[idx],
            p=self.p[idx],
            phi=self.phi[idx],
            spatial_coords=self.spatial_coords,
            time_values=self.time_values,
            coord_scale_m=self.coord_scale_m,
            time_scale_s=self.time_scale_s,
            is_normalized=self.is_normalized,
            normalization_mode=self.normalization_mode,
            field_scales=dict(self.field_scales),
        )

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.coords.min(axis=0), self.coords.max(axis=0)

    def to_tensors(self, device: torch.device, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        return {
            "x": torch.tensor(self.coords[:, 0:1], dtype=dtype, device=device),
            "y": torch.tensor(self.coords[:, 1:2], dtype=dtype, device=device),
            "t": torch.tensor(self.coords[:, 2:3], dtype=dtype, device=device),
            "u": torch.tensor(self.u, dtype=dtype, device=device),
            "v": torch.tensor(self.v, dtype=dtype, device=device),
            "p": torch.tensor(self.p, dtype=dtype, device=device),
            "phi": torch.tensor(self.phi, dtype=dtype, device=device),
        }
