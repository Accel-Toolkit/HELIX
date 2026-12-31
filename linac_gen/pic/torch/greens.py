"""Torch (autograd) Green's functions for the differentiable PIC Poisson solver.

A direct PyTorch translation of the numpy builders in
:mod:`linac_gen.pic.poisson_solver` — the Integrated Green Function (Qiang
et al., PRSTAB 9, 044204, 2006) and the legacy point-source kernel. The
math is identical; only the array module changes, so the torch result
matches the numpy result to floating-point round-off.

The builders are differentiable with respect to the grid spacing ``dx`` —
needed because the differentiable space-charge kick sizes its grid from the
(differentiable) beam distribution.
"""
from __future__ import annotations

import torch

from linac_gen.core.constants import EPSILON_0, PI
from linac_gen.parallel.threads import sync_torch as _sync_torch
from linac_gen.pic.torch import cpu_kernels as _cpu

# a run that loads torch here keeps its CPU work on one thread
_sync_torch()

__all__ = [
    "torch_antideriv_igf",
    "build_integrated_greens_torch",
    "build_integrated_greens_symmetric_torch",
    "build_point_greens_torch",
]


def torch_antideriv_igf(x: torch.Tensor, y: torch.Tensor,
                        z: torch.Tensor) -> torch.Tensor:
    """Closed-form antiderivative ``F`` with ``d3 F / (dx dy dz) = 1/r``.

    Torch mirror of :func:`linac_gen.pic.poisson_solver._antideriv_igf` — the
    Cheetah atan + asinh formulation, odd under ``(x,y,z) -> (-x,-y,-z)`` so
    the Hockney kernel stays reflection-symmetric.
    """
    r = torch.sqrt(x * x + y * y + z * z)
    # Corners sit at +/- half-integer multiples of (dx, dy, dz), so x, y, z
    # are never simultaneously zero; ``eps`` is only a defensive guard and
    # matches the numpy implementation bit-for-bit.
    eps = 1e-300
    return (
        -0.5 * z * z * torch.arctan(x * y / (z * r + eps))
        - 0.5 * y * y * torch.arctan(x * z / (y * r + eps))
        - 0.5 * x * x * torch.arctan(y * z / (x * r + eps))
        + y * z * torch.arcsinh(x / (torch.sqrt(y * y + z * z) + eps))
        + x * z * torch.arcsinh(y / (torch.sqrt(x * x + z * z) + eps))
        + x * y * torch.arcsinh(z / (torch.sqrt(x * x + y * y) + eps))
    )


def _wrapped_index(n: int, dtype, device) -> torch.Tensor:
    """Doubled-grid index coordinate: 0..n-1, then -n..-1 (Hockney wrap)."""
    idx = torch.arange(2 * n, dtype=dtype, device=device)
    return torch.where(idx < n, idx, idx - 2 * n)


def build_integrated_greens_torch(n_grid, dx, *,
                                  dtype: torch.dtype = torch.float64,
                                  device=None) -> torch.Tensor:
    """Cell-integrated Green's function on the doubled (2n) grid.

    Torch mirror of ``PoissonSolverFFT._build_integrated_greens``. ``n_grid``
    is the (nx, ny, nz) physical grid size; ``dx`` is the (3,) cell spacing
    (may carry ``requires_grad``). Returns a ``(2nx, 2ny, 2nz)`` tensor.

    The shared-vertex construction is used, with or without a gradient
    through ``dx``: one antiderivative evaluation per cell vertex instead
    of eight per cell.  The values are those of the per-corner construction
    to the last bit.  The derivatives with respect to the spacing are the
    same sums taken in another order: they agree with the per-corner
    graph's to the rounding of the terms summed (about 1e-14 of their
    sum), not bit for bit; a derivative that is a small remainder of those
    terms (a far cell, a sum that cancels, very flat cells) agrees to
    fewer digits, and neither graph is the more accurate one there.  Up to
    release 1.26.1 a spacing that required grad took the per-corner graph,
    which cost most of the time and memory of a matching Jacobian.
    """
    dx = torch.as_tensor(dx, dtype=dtype, device=device)
    return _igf_torch_vertex(n_grid, dx, dtype=dtype, device=device)


#: Points per vertex plane below which the antiderivative is one call:
#: smaller slabs cost more in overhead than they save.
_SLAB_PLANE_POINTS = 1024


def _igf_torch_vertex(n_grid, dx, *, dtype, device) -> torch.Tensor:
    """Shared-vertex IGF: same doubles and term order as the per-corner form."""
    nx, ny, nz = (int(n) for n in n_grid)
    dxx, dyy, dzz = dx[0], dx[1], dx[2]
    vx = (torch.arange(-nx, nx + 1, dtype=dtype, device=device) - 0.5) * dxx
    vy = (torch.arange(-ny, ny + 1, dtype=dtype, device=device) - 0.5) * dyy
    vz = (torch.arange(-nz, nz + 1, dtype=dtype, device=device) - 0.5) * dzz
    vol = dxx * dyy * dzz
    # Broadcastable axes (same per-element operations as full meshes).
    if (_cpu.enabled() and _cpu.plain(vx, vy, vz)
            and (2 * ny + 1) * (2 * nz + 1) >= _SLAB_PLANE_POINTS):
        # no gradient: slabs of 16 planes on HELIX's threads, each computed
        # exactly as in one call (cpu_kernels.parallel)
        F = torch.empty((2 * nx + 1, 2 * ny + 1, 2 * nz + 1), dtype=dtype,
                        device=vx.device)

        def antideriv(a, b):
            F[a:b] = torch_antideriv_igf(vx[a:b, None, None],
                                         vy[None, :, None],
                                         vz[None, None, :])
        _cpu.parallel(antideriv, 2 * nx + 1, 16)
        G = torch.empty((2 * nx, 2 * ny, 2 * nz), dtype=dtype,
                        device=vx.device)

        def cells(a, b):
            lo, hi = F[a:b], F[a + 1:b + 1]
            G[a:b] = (
                hi[:, 1:, 1:] - lo[:, 1:, 1:] - hi[:, :-1, 1:]
                - hi[:, 1:, :-1] + lo[:, :-1, 1:] + lo[:, 1:, :-1]
                + hi[:, :-1, :-1] - lo[:, :-1, :-1]
            ) / vol
        _cpu.parallel(cells, 2 * nx, 16)
    else:
        F = torch_antideriv_igf(vx[:, None, None], vy[None, :, None],
                                vz[None, None, :])
        G = (
            F[1:, 1:, 1:] - F[:-1, 1:, 1:] - F[1:, :-1, 1:] - F[1:, 1:, :-1]
            + F[:-1, :-1, 1:] + F[:-1, 1:, :-1] + F[1:, :-1, :-1]
            - F[:-1, :-1, :-1]
        ) / vol
    # Natural displacement order (-n ... n-1) -> Hockney wrap.
    G = torch.roll(G, shifts=(-nx, -ny, -nz), dims=(0, 1, 2))
    return G * (1.0 / (4.0 * PI * EPSILON_0))


def build_integrated_greens_symmetric_torch(n_grid, dx, *,
                                            dtype: torch.dtype = torch.float64,
                                            device=None) -> torch.Tensor:
    """The cell-integrated Green's function from the non-negative
    displacements only, mirrored into the doubled (2n) grid.

    Torch mirror of ``PoissonSolverFFT._build_integrated_greens_symmetric``
    (``green_build="symmetric"``).  The cell average of 1/r over a box
    centred at displacement (i, j, k)·d is even in each of i, j and k, so
    the cells 0 … n of every axis determine the kernel: the antiderivative
    is evaluated on the (n+2)³ vertices (v − 0.5)·d, v = 0 … n+1, instead
    of the (2n+1)³ of :func:`build_integrated_greens_torch`, about seven
    times fewer, and each cell is copied to its mirror places (index m
    holds displacement m for m < n and |m − 2n| for m ≥ n) by slices and
    flips.

    The vertices, the antiderivative and the eight-term cell difference
    are those of the exact build for the cells with i, j, k ≥ 0.  A
    mirrored cell takes its partner's value where the exact build
    evaluates the corners on the negative side; the two differ by the
    rounding of that difference (about 2e-13 of the kernel's peak at 32³,
    1e-12 at 64³).  The kernel is exactly even.

    Differentiable with respect to ``dx`` like the exact build: the
    derivative of a mirrored cell is that of its partner.  Without a
    gradient the antiderivative and the cell differences run in fixed
    pieces on HELIX's threads, as in the exact build, and give the values
    of the single call bit for bit, at any thread count.
    """
    dx = torch.as_tensor(dx, dtype=dtype, device=device)
    return _igf_torch_octant(n_grid, dx, dtype=dtype, device=device)


def _igf_torch_octant(n_grid, dx, *, dtype, device) -> torch.Tensor:
    """One octant of the shared-vertex IGF, mirrored into the Hockney layout."""
    nx, ny, nz = (int(n) for n in n_grid)
    dxx, dyy, dzz = dx[0], dx[1], dx[2]
    vx = (torch.arange(0, nx + 2, dtype=dtype, device=device) - 0.5) * dxx
    vy = (torch.arange(0, ny + 2, dtype=dtype, device=device) - 0.5) * dyy
    vz = (torch.arange(0, nz + 2, dtype=dtype, device=device) - 0.5) * dzz
    vol = dxx * dyy * dzz
    if (_cpu.enabled() and _cpu.plain(vx, vy, vz)
            and (ny + 2) * (nz + 2) >= _SLAB_PLANE_POINTS):
        # no gradient: slabs of 16 planes on HELIX's threads, each computed
        # exactly as in one call (cpu_kernels.parallel)
        F = torch.empty((nx + 2, ny + 2, nz + 2), dtype=dtype,
                        device=vx.device)

        def antideriv(a, b):
            F[a:b] = torch_antideriv_igf(vx[a:b, None, None],
                                         vy[None, :, None],
                                         vz[None, None, :])
        _cpu.parallel(antideriv, nx + 2, 16)
        G = torch.empty((nx + 1, ny + 1, nz + 1), dtype=dtype,
                        device=vx.device)

        def cells(a, b):
            lo, hi = F[a:b], F[a + 1:b + 1]
            G[a:b] = (
                hi[:, 1:, 1:] - lo[:, 1:, 1:] - hi[:, :-1, 1:]
                - hi[:, 1:, :-1] + lo[:, :-1, 1:] + lo[:, 1:, :-1]
                + hi[:, :-1, :-1] - lo[:, :-1, :-1]
            ) / vol
        _cpu.parallel(cells, nx + 1, 16)
    else:
        F = torch_antideriv_igf(vx[:, None, None], vy[None, :, None],
                                vz[None, None, :])
        G = (
            F[1:, 1:, 1:] - F[:-1, 1:, 1:] - F[1:, :-1, 1:] - F[1:, 1:, :-1]
            + F[:-1, :-1, 1:] + F[:-1, 1:, :-1] + F[1:, :-1, :-1]
            - F[:-1, :-1, :-1]
        ) / vol
    # G[i, j, k] for the displacements 0 … n of every axis; index m of the
    # Hockney layout holds displacement m (m < n) or m − 2n (m ≥ n), whose
    # cell is that of |m − 2n| = 2n − m: the cells 0 … n−1, then n … 1.
    # Slices and flips only, so the backward pass adds slices, in a fixed
    # order on every device.
    for axis, n in enumerate((nx, ny, nz)):
        G = torch.cat([G.narrow(axis, 0, n),
                       G.narrow(axis, 1, n).flip(axis)], dim=axis)
    return G * (1.0 / (4.0 * PI * EPSILON_0))


def _igf_torch_corners(n_grid, dx, *, dtype, device) -> torch.Tensor:
    """Per-corner IGF (the original construction).  Not used by the solver:
    kept as the reference the tests hold the shared-vertex build against,
    in value (bit for bit) and in the derivatives (to rounding)."""
    nx, ny, nz = (int(n) for n in n_grid)
    dxx, dyy, dzz = dx[0], dx[1], dx[2]

    ii = _wrapped_index(nx, dtype, device)
    jj = _wrapped_index(ny, dtype, device)
    kk = _wrapped_index(nz, dtype, device)

    # Cell-corner positions — low and high in each axis.
    xL, xH = (ii - 0.5) * dxx, (ii + 0.5) * dxx
    yL, yH = (jj - 0.5) * dyy, (jj + 0.5) * dyy
    zL, zH = (kk - 0.5) * dzz, (kk + 0.5) * dzz

    XL, YL, ZL = torch.meshgrid(xL, yL, zL, indexing="ij")
    XH, YH, ZH = torch.meshgrid(xH, yH, zH, indexing="ij")

    # 8-point inclusion-exclusion of the antiderivative over each cell.
    G = (
        torch_antideriv_igf(XH, YH, ZH)
        - torch_antideriv_igf(XL, YH, ZH)
        - torch_antideriv_igf(XH, YL, ZH)
        - torch_antideriv_igf(XH, YH, ZL)
        + torch_antideriv_igf(XL, YL, ZH)
        + torch_antideriv_igf(XL, YH, ZL)
        + torch_antideriv_igf(XH, YL, ZL)
        - torch_antideriv_igf(XL, YL, ZL)
    ) / (dxx * dyy * dzz)
    return G * (1.0 / (4.0 * PI * EPSILON_0))


def build_point_greens_torch(n_grid, dx, *,
                             dtype: torch.dtype = torch.float64,
                             device=None) -> torch.Tensor:
    """Point-source ``1/(4 pi eps0 r)`` Green's function with the
    self-potential regulariser at ``r = 0``.

    Torch mirror of ``PoissonSolverFFT._build_point_greens``.
    """
    nx, ny, nz = (int(n) for n in n_grid)
    dx = torch.as_tensor(dx, dtype=dtype, device=device)
    dxx, dyy, dzz = dx[0], dx[1], dx[2]

    ii = _wrapped_index(nx, dtype, device)
    jj = _wrapped_index(ny, dtype, device)
    kk = _wrapped_index(nz, dtype, device)
    II, JJ, KK = torch.meshgrid(ii, jj, kk, indexing="ij")
    # The origin cell has arg == 0; sqrt(0) has an infinite backward and
    # 0·inf = NaN poisons every gradient that flows through the grid
    # spacing (adaptive-grid case: dxx/dyy/dzz are differentiable).
    # Masking AFTER the sqrt cannot save it — guard the argument itself:
    # the origin cell's r is replaced by the where() below anyway, so the
    # forward values are bit-identical for every cell (2026-07-25 review:
    # point-kernel gradients were NaN while igf's were finite).
    arg = (II * dxx) ** 2 + (JJ * dyy) ** 2 + (KK * dzz) ** 2
    origin = arg > 0
    r = torch.sqrt(torch.where(origin, arg, torch.ones_like(arg)))

    coul = 1.0 / (4.0 * PI * EPSILON_0)
    self_pot = coul / (0.5 * torch.sqrt(dxx * dxx + dyy * dyy + dzz * dzz))
    # Select on the PRE-guard mask (``origin``): after the sqrt guard the
    # origin cell's r is 1.0, so testing ``r > 0`` here would hand it the
    # coul/r branch instead of the self-potential.
    return torch.where(origin, coul / r, self_pot * torch.ones_like(r))
