# eb_drag_torus

## Purpose
Regression test of `EBDrag`, `EBDragForcing` and `EBDragTempForcing` (constant
soil temperature) on one level. A solid torus is held above the ground in an
ABL flow. The torus is built with `eb2.geom_type = parser`; it exercises cut
cells on a curved body and `eb2.cover_multiple_cuts`.

## Files
- `eb_drag_torus.inp`: ABL settings of `abl_godunov` (Smagorinsky, wall
  model, Coriolis and ABL forcing) on 32 x 32 x 16 cells of 31.25 m, plus the
  torus (ring radius 250 m, tube radius 90 m, center 200 m above ground).

`eb2.geom_type = torus` is not used: AMReX builds that torus solid outside
the ring, and `EBDrag` aborts on it.

## Data and acknowledgements
No external data are used.

## How to run
```
kynema_sgf eb_drag_torus.inp
```
The build needs `KYNEMA_SGF_ENABLE_EB=ON`.

## Expected Results
These were seen in a manual run of 10 steps; the CTest compares plot files
only.

- `eb_blank` is 1 inside the tube, 0 outside and between 0 and 1 in cut
  cells; the field is symmetric about the torus axis.
- The flow comes to rest inside the tube and a wake forms behind it.
- Each nodal projection converges in about 6 iterations.

## CTest
`eb_drag_torus`: regression test (6 steps, plot file compared with `fcompare`
when golds are used). Registered with `KYNEMA_SGF_ENABLE_EB=ON`.
