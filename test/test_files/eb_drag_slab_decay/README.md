# eb_drag_slab_decay

## Purpose
Closed-form check of `EBDragForcing`. A solid slab, built by `EBDrag` from an
`eb2` box, fills the periodic x-y plane for 100 m < z < 200 m. The flow starts
at u = 10 m/s everywhere. With no viscosity and u = u(z), advection and
pressure vanish, so only the drag acts. Inside the slab

$$
\frac{du}{dt} = -\lambda u, \qquad \lambda = \frac{C_d}{\Delta z} = \frac{10}{10\ \mathrm{m}} = 1\ \mathrm{s}^{-1},
$$

for |u| > C_d / 1000. The explicit update gives u_n = U_0 (1 - λ Δt)^n, which
tends to U_0 e^{-λt} as Δt → 0. Outside the slab u stays at U_0.

Advection is zero in this case, so it checks the source term alone and not
how the Godunov scheme carries it.

## Files
- `eb_drag_slab_decay.inp`: 8 x 8 x 32 cells, Δz = 10 m, Δt = 0.01 s, 100
  steps. The slab faces lie on cell faces, so `eb_blank` is exactly 1 in
  cells k = 10 to 19 and 0 elsewhere.
- `compare_slab_decay.py`: extracts u(z) at the domain center from a plot file
  with `amrex_fextract` and checks the four statements under Expected Results.

## Data and acknowledgements
No external data are used.

## How to run
```
kynema_sgf eb_drag_slab_decay.inp
python3 compare_slab_decay.py --fextract <build>/submods/amrex/Tools/Plotfile/amrex_fextract --plotfile plt00100
```
The build needs `KYNEMA_SGF_ENABLE_EB=ON` and `KYNEMA_SGF_ENABLE_FCOMPARE=ON`
(for `amrex_fextract`). For a run with another time step, pass it with
`--dt`, for example `--dt 0.02` after `time.fixed_dt = 0.02 time.max_step = 50`.

## Expected Results
At t = 1 s:

| Quantity | Value |
|---|---|
| `eb_blank` in / out of the slab | 1 / 0, exactly |
| u outside the slab | 10 m/s, exactly |
| u inside the slab | 3.660323412732 = 10 (0.99)^100, to round-off |
| U_0 e^{-1} | 3.678794411714 |

The difference from U_0 e^{-λt} is first order in Δt:

| Δt (s) | u in the slab | error vs U_0 e^{-λt} |
|---|---|---|
| 0.02 | 3.641696800871 | -1.008 % |
| 0.01 | 3.660323412732 | -0.502 % |
| 0.005 | 3.669578217262 | -0.251 % |

The explicit update is unstable when λ Δt ≥ 2. With `time.fixed_dt = 2.0` the
run aborts with `EBDragForcing: drag_coefficient / dz * dt = 2.000000 on
level 0; the explicit drag is unstable at 2 or more`. At `time.fixed_dt = 1.9`
it runs.

## CTest
- `eb_drag_slab_decay`: regression test (6 steps, plot file compared with
  `fcompare` when golds are used). Registered with
  `KYNEMA_SGF_ENABLE_EB=ON`.
- `eb_drag_slab_decay_closed_form`: runs the 100 steps and then
  `compare_slab_decay.py`. Registered with `KYNEMA_SGF_ENABLE_EB=ON`,
  `KYNEMA_SGF_TEST_WITH_PYTHON=ON`, `KYNEMA_SGF_ENABLE_FCOMPARE=ON` and
  `KYNEMA_SGF_USE_INTERNAL_AMREX=ON` (for the path to `amrex_fextract`).
