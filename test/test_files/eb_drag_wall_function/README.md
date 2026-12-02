# eb_drag_wall_function

## Purpose
Closed-form check of the log-law wall model of `EBDragForcing`
(`EBDragForcing.wall_model = log_law`). A solid slab, built by `EBDrag` from an
`eb2` box, fills the periodic x-y plane for 100 m < z < 203 m on a mesh with
Δz = 10 m. Its lower face lies on a cell face. Its upper face cuts cell
k = 20, where `eb_blank` = 0.3. The flow starts at u = 10 m/s everywhere. With
no viscosity and u = u(z), advection and pressure vanish, so only the sources
act.

The wall model acts in the first mostly-fluid cell at each face, with the
surface stress u*² = (κ u / ln(h/z0))² spread over the cell height:

| Cell | Wall distance h | Equation | Closed form |
|---|---|---|---|
| k = 9 (face on the cell face) | Δz/2 = 5 m | du/dt = -a₉ u² | u = U₀ / (1 + a₉ U₀ t) |
| k = 20 (cut cell, b = 0.3) | (1 - b) Δz/2 = 3.5 m | du/dt = -λ u - a₂₀ u² | u = λ U₀ e / (λ + a₂₀ U₀ (1 - e)), e = e^{-λt} |

with a = (κ / ln(h/z0))² / Δz, κ = 0.41, z0 = 0.1 m and λ = b C_d / Δz =
0.03 1/s, the drag of the solid part of the cut cell. Inside the slab
du/dt = -(C_d / Δz) u, and elsewhere in the fluid u stays at U₀.

Advection is zero in this case, so it checks the source term alone and not
how the Godunov scheme carries it.

## Files
- `eb_drag_wall_function.inp`: 8 x 8 x 32 cells, Δz = 10 m, Δt = 0.5 s,
  100 steps, `drag_coefficient` = 1 m/s, `wall_roughness_length` = 0.1 m.
  Four 8 x 8 x 8 boxes, so the regression test runs with one box per rank.
- `compare_wall_function.py`: extracts u(z) at the domain center from a plot
  file with `amrex_fextract` and checks the statements under Expected Results.

## Data and acknowledgements
No external data are used.

## How to run
```
kynema_sgf eb_drag_wall_function.inp
python3 compare_wall_function.py --fextract <build>/submods/amrex/Tools/Plotfile/amrex_fextract --plotfile plt00100
```
The build needs `KYNEMA_SGF_ENABLE_EB=ON` and `KYNEMA_SGF_ENABLE_FCOMPARE=ON`
(for `amrex_fextract`). For a run with another time step, pass it with
`--dt`, for example `--dt 0.25` after `time.fixed_dt = 0.25 time.max_step = 200`.

## Expected Results
At t = 50 s:

| Quantity | Value |
|---|---|
| `eb_blank` in the slab / in k = 20 / elsewhere | 1 / 0.3 / 0 |
| u in the fluid away from the slab | 10 m/s, exactly |
| u in k = 9 | 6.444861952855, the forward Euler update to round-off |
| u in k = 20 | 1.631663829010, the forward Euler update to round-off |
| closed form, k = 9 / k = 20 | 6.454921361352 / 1.659732668746 |

The difference from the closed form is first order in Δt:

| Δt (s) | u in k = 9 | error | u in k = 20 | error |
|---|---|---|---|---|
| 1.0 | 6.434716724895 | -0.0202 | 1.603366055153 | -0.0564 |
| 0.5 | 6.444861952855 | -0.0101 | 1.631663829010 | -0.0281 |
| 0.25 | 6.449902300587 | -0.0050 | 1.645726703843 | -0.0140 |

The script also checks that the error lies within the forward Euler bound
Δt t max|u''| / 2.

## CTest
- `eb_drag_wall_function`: regression test (6 steps, plot file compared with
  `fcompare` when golds are used). Registered with
  `KYNEMA_SGF_ENABLE_EB=ON`.
- `eb_drag_wall_function_closed_form`: runs the 100 steps and then
  `compare_wall_function.py`. Registered with `KYNEMA_SGF_ENABLE_EB=ON`,
  `KYNEMA_SGF_TEST_WITH_PYTHON=ON`, `KYNEMA_SGF_ENABLE_FCOMPARE=ON` and
  `KYNEMA_SGF_USE_INTERNAL_AMREX=ON` (for the path to `amrex_fextract`).
