"""Write the made-up field maps of this example into its folder.

    python examples/superposed_groups/make_maps.py

``quad``: a quadrupole of 60 mm effective length, gradient 1 T/m; ``steerer``: a corrector of 60 mm effective length,
vertical field 1 mT (so it bends horizontally); both three-dimensional (``.bsx .bsy .bsz``, FIELD_MAP 70).  ``gap``:
the electric field on the axis of a cavity with one gap, 1 MV/m at its middle (``.edz``, FIELD_MAP 100).  The factors
on the FIELD_MAP cards of ``line.dat`` scale them.

The magnets' fields are the gradient of a scalar potential, the multipole's with its fringe, so they satisfy Maxwell's
equations: a profile g(z) along the axis, a box with ends rounded over ``edge``, and the terms with its derivatives
that follow from it away from the axis.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def profile(z, length: float, edge: float, order: int):
    """The derivative of order ``order`` of g(z) = (erf((z + length/2) / edge) - erf((z - length/2) / edge)) / 2."""
    if order == 0:
        erf = np.vectorize(math.erf)
        return 0.5 * (erf((z + 0.5 * length) / edge) - erf((z - 0.5 * length) / edge))
    hermite = np.polynomial.hermite.Hermite.basis(order - 1)
    out = 0.0
    for sign, u in ((1.0, (z + 0.5 * length) / edge), (-1.0, (z - 0.5 * length) / edge)):
        out = out + sign * (-1.0) ** (order - 1) * hermite(u) * np.exp(-u * u)
    return out / (math.sqrt(math.pi) * edge ** order)


def multipole(x, y, z, poles: int, length: float, edge: float, terms: int = 5):
    """(B_x, B_y, B_z) of a magnet with ``poles`` pole pairs (1: vertical dipole field, 2: quadrupole), 1 on the axis
    (field, or gradient per mm).  Potential: p(x, y) * sum over n of c_n g^(2n)(z) r^(2n), p = y or x y."""
    r2 = x * x + y * y
    p, px, py = (y, 0.0, 1.0) if poles == 1 else (x * y, y, x)
    bx = by = bz = 0.0
    for n in range(terms):
        c = (-1) ** n * math.factorial(poles) / (4.0 ** n * math.factorial(n) * math.factorial(n + poles))
        g, slope = profile(z, length, edge, 2 * n), profile(z, length, edge, 2 * n + 1)
        rn, d_rn = r2 ** n, (2 * n * r2 ** (n - 1) if n else 0.0)               # d r^(2n)/dx = x d_rn
        bx = bx + c * g * (px * rn + p * x * d_rn)
        by = by + c * g * (py * rn + p * y * d_rn)
        bz = bz + c * slope * p * rn
    return bx, by, bz


def write_3d(path: Path, field, x, y, z) -> None:
    """One component in TraceWin's text format: x changes fastest, then y, then z; lengths in m, z from 0."""
    head = [f"{len(z) - 1} {(z[-1] - z[0]) * 1e-3:.6f}", f"{len(x) - 1} {x[0] * 1e-3:.6f} {x[-1] * 1e-3:.6f}",
            f"{len(y) - 1} {y[0] * 1e-3:.6f} {y[-1] * 1e-3:.6f}", "1.0"]
    path.write_text("\n".join(head + [f"{v:.5g}" for v in np.asarray(field).ravel()]) + "\n", encoding="utf-8")


def write(folder) -> None:
    """The seven files, into ``folder``."""
    folder = Path(folder)
    x = y = np.linspace(-15.0, 15.0, 13)
    z = np.linspace(-80.0, 80.0, 33)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    for name, poles, scale in (("quad", 2, 1e-3), ("steerer", 1, 1e-3)):          # T/m per mm; mT
        for suffix, b in zip(("bsx", "bsy", "bsz"), multipole(X, Y, Z, poles, 60.0, 20.0), strict=True):
            write_3d(folder / f"{name}.{suffix}", scale * b, x, y, z)
    s = np.linspace(-50.0, 50.0, 101)
    lines = ["100 0.100000", "1.0", *(f"{v:.6g}" for v in np.exp(-((s / 14.0) ** 2)))]
    (folder / "gap.edz").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(Path(__file__).resolve().parent)
    print("quad.bsx/.bsy/.bsz, steerer.bsx/.bsy/.bsz and gap.edz are written")
