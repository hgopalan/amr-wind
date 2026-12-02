#!/usr/bin/env python3
"""Check eb_drag_wall_function against its closed-form solutions.

A solid slab fills the periodic x-y plane for 100 m < z < 203 m, on a mesh with
dz = 10 m. Its lower face lies on a cell face; its upper face cuts cell k = 20,
where eb_blank = 0.3. The flow starts at u = U0 everywhere. With no viscosity
and u = u(z), only EBDragForcing acts. With the log-law wall model, the cells
with a wall face are k = 9 and k = 20:

    k = 9:  du/dt = -a9 u^2,             u(t) = U0 / (1 + a9 U0 t),
    k = 20: du/dt = -lam20 u - a20 u^2,
            u(t) = lam20 U0 e / (lam20 + a20 U0 (1 - e)),  e = exp(-lam20 t),

with a = (kappa / ln(h / z0))^2 / dz, h = 5 m in k = 9 (face on the cell face)
and h = (1 - 0.3) dz / 2 = 3.5 m in k = 20 (fluid centroid), and
lam20 = 0.3 Cd / dz. Inside the slab du/dt = -(Cd / dz) u, and elsewhere in
the fluid u stays at U0. The script extracts u(z) at the domain center with
amrex_fextract and checks:

  1. eb_blank is 1 inside the slab, 0.3 in k = 20 and 0 elsewhere;
  2. u in the fluid away from the slab equals U0 exactly;
  3. u in k = 9, k = 20 and the slab equals the explicit (forward Euler)
     update of its equation to round-off;
  4. u in k = 9 and k = 20 lies within the forward Euler error bound
     dt t max|u''| / 2 of the closed-form solution.

Usage:
    compare_wall_function.py --fextract <amrex_fextract> --plotfile plt00100 \
        [--dt 0.5]
"""

import argparse
import math
import pathlib
import subprocess
import sys
import tempfile

U0 = 10.0
DRAG_COEFFICIENT = 1.0
DZ = 10.0
Z0 = 0.1
KAPPA = 0.41
SLAB = (100.0, 203.0)
B_CUT = 0.3
K_FACE = 9  # wall cell below the slab, face on the cell face
K_CUT = 20  # cut cell at the top of the slab


def coefficient(h):
    """(kappa / ln(h / z0))^2 / dz"""
    return (KAPPA / math.log(h / Z0)) ** 2 / DZ


A9 = coefficient(0.5 * DZ)
A20 = coefficient(0.5 * (1.0 - B_CUT) * DZ)
LAM20 = B_CUT * DRAG_COEFFICIENT / DZ
LAM_SLAB = DRAG_COEFFICIENT / DZ


def euler(f, dt, nsteps):
    u = U0
    for _ in range(nsteps):
        u = u + dt * f(u)
    return u


def extract(fextract, plotfile):
    """Return the time and a list of (z, u, eb_blank) at the domain center."""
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
        "--dt", type=float, default=0.5, help="time.fixed_dt of the run (s)"
    )
    args = parser.parse_args()
    dt = args.dt

    # amrex_fextract runs in a temporary directory: pass absolute paths
    time, rows = extract(
        str(pathlib.Path(args.fextract).resolve()),
        str(pathlib.Path(args.plotfile).resolve()),
    )
    nsteps = round(time / dt)

    def f9(u):
        return -A9 * u * abs(u)

    def f20(u):
        return -LAM20 * u - A20 * u * abs(u)

    def fslab(u):
        return -LAM_SLAB * u

    euler9 = euler(f9, dt, nsteps)
    euler20 = euler(f20, dt, nsteps)
    euler_slab = euler(fslab, dt, nsteps)
    exact9 = U0 / (1.0 + A9 * U0 * time)
    e = math.exp(-LAM20 * time)
    exact20 = LAM20 * U0 * e / (LAM20 + A20 * U0 * (1.0 - e))
    # u'' = f'(u) f(u) is largest at u = U0 for both equations (u decreases)
    bound9 = 0.5 * dt * time * abs(-2.0 * A9 * U0 * f9(U0))
    bound20 = 0.5 * dt * time * abs((-LAM20 - 2.0 * A20 * U0) * f20(U0))

    failures = []
    for z, u, blank in rows:
        k = int(z // DZ)
        if k == K_CUT:
            b_exact, u_euler = B_CUT, euler20
        elif SLAB[0] < z < SLAB[1]:
            b_exact, u_euler = 1.0, euler_slab
        elif k == K_FACE:
            b_exact, u_euler = 0.0, euler9
        else:
            b_exact, u_euler = 0.0, None
        if abs(blank - b_exact) > 1.0e-12:
            failures.append(f"z = {z}: eb_blank = {blank}, not {b_exact}")
        if u_euler is None:
            if u != U0:
                failures.append(f"z = {z}: u = {u!r} in the fluid, not {U0}")
        elif abs(u - u_euler) > 1.0e-12 * U0:
            failures.append(
                f"z = {z}: u = {u:.15f}, forward Euler {u_euler:.15f}"
            )
        if k == K_FACE and abs(u - exact9) > bound9:
            failures.append(
                f"k = 9: u = {u:.9f}, closed form {exact9:.9f}, "
                f"bound {bound9:.3e}"
            )
        if k == K_CUT and abs(u - exact20) > bound20:
            failures.append(
                f"k = 20: u = {u:.9f}, closed form {exact20:.9f}, "
                f"bound {bound20:.3e}"
            )

    u9 = [u for z, u, _ in rows if int(z // DZ) == K_FACE]
    u20 = [u for z, u, _ in rows if int(z // DZ) == K_CUT]
    print(f"t = {time}, steps = {nsteps}")
    print(f"a9 = {A9:.12e} 1/m, a20 = {A20:.12e} 1/m, lam20 = {LAM20} 1/s")
    print(
        f"k = 9:  u = {u9[0]:.12f}, forward Euler {euler9:.12f}, "
        f"closed form {exact9:.12f}"
    )
    print(
        f"k = 20: u = {u20[0]:.12f}, forward Euler {euler20:.12f}, "
        f"closed form {exact20:.12f}"
    )
    if failures:
        print("FAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
