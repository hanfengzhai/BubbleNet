# BubbleNet Datasets

## Canonical Datasets

All four canonical `.mat` files store coordinates in micrometers (`μm`), time in microseconds (`μs`), velocities in `m/s`, pressure in `Pa`, and Level Set phase fraction `φ` (`0` = water, `1` = air), together with unit metadata (`coord_scale_m = 1e-6`, `time_scale_s = 1e-6`, `is_normalized`):

| File | Case | Points × Steps | Time Span | Scaling |
| --- | --- | --- | --- | --- |
| `singlebubble_noNorm.mat` | Single 4 μm bubble in 15 μm × 5 μm channel | 2,419 × 126 | 0 to 5000 μs (`Δt = 40 μs`) | Physical SI fields |
| `multibubble_noNorm.mat` | 60 bubbles (3 μm) in 100 μm × 50 μm channel | 3,766 × 101 | 0 to 3000 μs (`Δt = 30 μs`) | Physical SI fields |
| `singlebubbledata_TDN.mat` | Single bubble (column-max TDN) | 2,419 × 126 | 0 to 5000 μs (`Δt = 40 μs`) | Per-step TDN + saved `*_scale` vectors |
| `MultiBubbleData_TDN.mat` | 60-bubble system (column-max TDN) | 3,766 × 101 | 0 to 3000 μs (`Δt = 30 μs`) | Per-step TDN + saved `*_scale` vectors |

### Physical Units and Divergence Preservation

- Use `singlebubble_noNorm.mat` or `multibubble_noNorm.mat` (or pass `restore_physical=True` on `*_TDN.mat`) with `to_si=True` whenever enforcing `∇·u = 0` or full two-phase Navier-Stokes / Level Set residuals (`pinn_v2`).
- Independent per-step normalization of `u` and `v` (`*_TDN.mat`) uses different scales `s<sub>u</sub>(t) ≠ s<sub>v</sub>(t)`, which breaks `∂u/∂x + ∂v/∂y = 0`. Use `normalization="shared_velocity"` when normalized velocities must remain divergence-free.

## Archival Files

Older MATLAB workspace exports (`singlebubbledata.mat`, `u.mat`, `v.mat`, `p.mat`, `phi.mat`, `t.mat`, and `backup/`) are retained only for historical reference and should not be used for new benchmarks.
