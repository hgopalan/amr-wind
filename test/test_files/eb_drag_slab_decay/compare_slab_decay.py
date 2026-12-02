#!/usr/bin/env python3
"""Check eb_drag_slab_decay against its closed-form solution.

The slab (eb_blank = 1 for 100 m < z < 200 m) fills the periodic x-y plane
and the flow starts at u = U0 everywhere. With no viscosity and u = u(z), only
EBDragForcing acts. Inside the slab

    du/dt = -lam u,   lam = drag_coefficient / dz,

which the explicit update integrates as u_n = U0 (1 - lam dt)^n. Outside the
slab u stays at U0. The script extracts u(z) at the domain center with
amrex_fextract and checks:

  1. eb_blank is 1 inside the slab and 0 outside, exactly;
  2. u outside the slab equals U0 exactly;
  3. u inside the slab equals U0 (1 - lam dt)^n to round-off;
  4. u inside the slab is within the first-order error of U0 exp(-lam t).

Usage:
    compare_slab_decay.py --fextract <amrex_fextract> --plotfile plt00100 \
        [--dt 0.01]

The slab has u = u(z) and w = 0, so advection is zero: the case checks the
source term alone, not how the Godunov scheme carries it.
"""

import argparse
import math
import pathlib
import subprocess
import sys
import tempfile

U0 = 10.0
DRAG_COEFFICIENT = 10.0
DZ = 10.0
SLAB = (100.0, 200.0)


def extract(fextract, plotfile):
    """Return a list of (z, u, eb_blank) along z at the domain center."""
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "slice.dat"
        subprocess.run(
            [
                fextract,
                "-d",
                "2",
                "-v",
                "velocityx eb_blank",
                "-e",
                "-p",
                "16",
                "-s",
                str(out),
                plotfile,
            ],
            check=True,
            cwd=tmp,
            stdout=subprocess.DEVNULL,
        )
        time = None
        rows = []
        for line in out.read_text().splitlines():
            if line.startswith("# time"):
                time = float(line.split("=")[1])
            elif not line.startswith("#") and line.strip():
                rows.append(tuple(float(v) for v in line.split()))
    return time, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fextract", required=True)
    parser.add_argument("--plotfile", required=True)
    parser.add_argument(
        "--dt", type=float, default=0.01, help="time.fixed_dt of the run (s)"
    )
    args = parser.parse_args()
    dt = args.dt

    # amrex_fextract runs in a temporary directory: pass absolute paths
    time, rows = extract(
        str(pathlib.Path(args.fextract).resolve()),
        str(pathlib.Path(args.plotfile).resolve()),
    )
    nsteps = round(time / dt)
    lam = DRAG_COEFFICIENT / DZ
    u_euler = U0 * (1.0 - lam * dt) ** nsteps
    u_exact = U0 * math.exp(-lam * time)

    failures = []
    for z, u, blank in rows:
        inside = SLAB[0] < z < SLAB[1]
        if blank != (1.0 if inside else 0.0):
            failures.append(f"z = {z}: eb_blank = {blank}")
        if inside:
            if abs(u - u_euler) > 1.0e-12 * U0:
                failures.append(
                    f"z = {z}: u = {u:.15f}, U0 (1 - lam dt)^n = {u_euler:.15f}"
                )
            # First-order error: |u_n / u(t) - 1| ~ lam^2 dt t / 2
            if abs(u / u_exact - 1.0) > lam * lam * dt * time:
                failures.append(
                    f"z = {z}: u = {u:.6f} too far from U0 exp(-lam t) = "
                    f"{u_exact:.6f}"
                )
        elif u != U0:
            failures.append(f"z = {z}: u = {u!r} outside the slab, not {U0}")

    print(f"t = {time}, steps = {nsteps}")
    print(f"U0 (1 - lam dt)^n = {u_euler:.12f}")
    print(f"U0 exp(-lam t)    = {u_exact:.12f}")
    inside = [u for z, u, _ in rows if SLAB[0] < z < SLAB[1]]
    print(f"u in the slab     = {min(inside):.12f} to {max(inside):.12f}")
    if failures:
        print("FAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
