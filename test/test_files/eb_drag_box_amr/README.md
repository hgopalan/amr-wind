# eb_drag_box_amr

## Purpose
Regression test of `EBDrag`, `EBDragForcing` and `EBDragTempForcing` on two
AMR levels. A building stands on the ground in an ABL flow. Level 1 is tagged
from `eb_blank` (`FieldRefinement`) and regridded every 2 steps, so the test
covers the blanking built as each level is made and rebuilt after regrids. The
soil temperature is the inverse-distance weighted mean of two points.

## Files
- `eb_drag_box_amr.inp`: ABL settings of `abl_godunov` on 32 x 32 x 16 cells
  of 31.25 m (15.625 m on level 1), the box 405-575 m x 435-565 m x 0-150 m
  (`eb2.geom_type = box`, faces that cut cells) and two soil-temperature
  points at 296 K and 304 K.

## Data and acknowledgements
No external data are used.

## How to run
```
kynema_sgf eb_drag_box_amr.inp
```
The build needs `KYNEMA_SGF_ENABLE_EB=ON`.

## Expected Results
These were seen in a manual run; the CTest compares plot files only.

- Level 1 covers the building and one cell layer around it (2.9 % of the
  domain) at every regrid.
- `eb_blank` is 1 inside the building on both levels and fractional in the
  cells its faces cut.
- The flow comes to rest inside the building and a wake forms downstream.

## CTest
`eb_drag_box_amr`: regression test (6 steps, plot file compared with
`fcompare` when golds are used). Registered with `KYNEMA_SGF_ENABLE_EB=ON`.
