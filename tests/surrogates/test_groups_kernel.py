"""The particles of a group of superposed field maps through one slice of its network: the compiled loop
(linac_gen._slice_map_kernels.slice_push) gives the numpy loop's particles (surrogates.groups._push_numpy) BIT FOR BIT,
at any thread count: with and without an RF field, with the exact slopes of static magnets and without, lost,
diverged and not-a-number particles, particles outside the trained range left as they are and marked."""
from __future__ import annotations

import math

import numpy as np
import pytest

try:  # noqa: SIM105  -- on macOS the kernel needs torch's OpenMP runtime
    import torch as _torch_runtime  # type: ignore  # noqa: F401
except Exception:                                     # pragma: no cover
    pass
from linac_gen.surrogates import groups as G

KERNEL = G._kernel_lookup()
needs_kernel = pytest.mark.skipif(KERNEL is None, reason="built without _slice_map_kernels")
MASS = 938.272
LENGTH, W0, WAVELENGTH = 12.5, 5.0, 856.5
COS_80 = math.cos(math.radians(80.0))


def _slice(rng, rf: bool, slopes: float, n: int = 6000):
    """A made-up slice: particles, which of them are lost, the series, cosines and sines of their phases."""
    P = rng.normal(size=(n, 6)) * [4.0, slopes, 4.0, slopes, 25.0, 0.1]
    P[5, 0], P[6, 1], P[7, 5], P[8, 4] = math.nan, 1e200, math.inf, math.nan
    lost = rng.random(n) < 0.03
    lost[:9] = False
    coef = rng.normal(size=(15 if rf else 3, G.N_OUT)) * 0.02
    d = 1e-3 * LENGTH                                 # near a real one: a lens of 0.3 mrad/mm and a drift
    coef[0, 6:30] += [1, d, 0, 0, -0.3, 1, 0, 0, 0, 0, 1, d, 0, 0, 0.3, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    a = np.radians(P[:, 4] + 7.0)
    return P, lost, coef, (np.cos(a), np.sin(a)) if rf else (None, None)


def _same(a, b) -> bool:
    """The same numbers to the last bit, and not-a-number in the same places (its sign is the processor's business)."""
    nan = np.isnan(a)
    return np.array_equal(nan, np.isnan(b)) and np.where(nan, 0.0, a).tobytes() == np.where(nan, 0.0, b).tobytes()


def _args(coef, cs, exact: bool, *, w_max=1.0, r_max=10.0, cos_min=COS_80):
    return (coef, *cs, 0.35, w_max, 0.004, 1.3, 0.002, LENGTH, W0, WAVELENGTH, MASS, exact, r_max, cos_min)


@needs_kernel
@pytest.mark.parametrize("rf", [False, True])
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("slopes", [3.0, 60.0, 900.0])
def test_the_compiled_loop_is_the_numpy_loop(rf, exact, slopes):
    rng = np.random.default_rng(int(slopes) + 2 * rf + exact)
    P, lost, coef, cs = _slice(rng, rf, slopes)
    for limits in ({}, {"w_max": math.inf, "r_max": math.inf, "cos_min": -2.0}):       # both outside rules
        A, B = P.copy(), P.copy()
        a, b = np.zeros(len(P), bool), np.ones(len(P), bool)
        n = KERNEL(A, lost, *_args(coef, cs, exact, **limits), a)
        assert n == G._push_numpy(B, lost, *_args(coef, cs, exact, **limits), b)
        assert _same(A, B)
        assert np.array_equal(a, b) and np.count_nonzero(a) == n > 0
        # what is left for the field maps, and what is lost, stays as it was; everything else has moved
        assert A[a | lost].tobytes() == P[a | lost].tobytes()
        assert not np.any(A[~(a | lost), 0] == P[~(a | lost), 0])
        assert not (a & lost).any()


@needs_kernel
def test_a_particle_at_the_edge_of_the_range_is_inside():
    """At the trained distance, energy and phase themselves the network still answers; a hair further out it does not."""
    P = np.zeros((6, 6))
    P[0, [0, 2]] = P[1, [0, 2]] = 6.0, -8.0
    P[1, 0] = np.nextafter(6.0, 7.0)
    P[2, 5], P[3, 5] = 0.25, np.nextafter(0.25, 1.0)
    cos = np.ones(6)
    cos[4], cos[5] = 0.5, np.nextafter(0.5, 0.0)
    coef = np.random.default_rng(5).normal(size=(15, G.N_OUT)) * 1e-3
    args = (coef, cos, np.sqrt(1.0 - cos * cos), 0.25, 1.0, 0.0, 0.0, 0.0, LENGTH, W0, WAVELENGTH, MASS, True, 10.0, 0.5)
    for push in (KERNEL, G._push_numpy):
        mark = np.zeros(6, bool)
        assert push(P.copy(), np.zeros(6, bool), *args, mark) == 3
        assert mark.tolist() == [False, True, False, True, False, True]


@needs_kernel
def test_the_number_of_threads_does_not_matter():
    from linac_gen import _slice_map_kernels as K
    P, lost, coef, cs = _slice(np.random.default_rng(3), True, 20.0, n=20_000)
    before, out = K.get_num_threads(), []
    try:
        for threads in (1, 2, 7, 14):
            K.set_num_threads(threads)
            A, mark = P.copy(), np.zeros(len(P), bool)
            KERNEL(A, lost, *_args(coef, cs, True), mark, 1.0)          # (1.0: all of them, however few particles)
            out.append((A.tobytes(), mark.tobytes()))
    finally:
        K.set_num_threads(before)
    assert len(set(out)) == 1


@needs_kernel
def test_it_refuses_arrays_it_cannot_take():
    P, lost, coef, cs = _slice(np.random.default_rng(4), True, 3.0, n=50)
    mark = np.zeros(50, bool)
    args = _args(coef, cs, False)
    for bad in (np.zeros_like(P, np.float32), P[:, :5], np.asfortranarray(P)):
        with pytest.raises(ValueError, match="particles"):
            KERNEL(bad, lost, *args, mark)
    with pytest.raises(ValueError, match="lost"):
        KERNEL(P, lost[:49], *args, mark)
    with pytest.raises(ValueError, match="coef needs"):
        KERNEL(P, lost, *_args(coef[:3], cs, False), mark)
    with pytest.raises(ValueError, match="outside"):
        KERNEL(P, lost, *args, mark[:49])


def test_the_switch_keeps_numpy(monkeypatch):
    monkeypatch.setattr(G, "_kernel", None)
    monkeypatch.setenv("LINAC_GEN_SLICE_KERNEL", "0")
    assert G._kernel_lookup() is None


@pytest.mark.parametrize("exact", [False, True])
def test_an_empty_slice_is_a_drift(exact):
    """With the numbers of a field-free slice a particle drifts, at any slope, and its phase slips as
    ``momentum.phase_slip_deg`` has it: the slice's own length, energy and way against the reference's."""
    from types import SimpleNamespace

    from linac_gen.core import momentum
    rng = np.random.default_rng(8)
    P = rng.normal(size=(400, 6)) * [3.0, 60.0, 3.0, 60.0, 20.0, 0.1]
    start = P.copy()
    d = 1e-3 * LENGTH
    coef = np.zeros((3, G.N_OUT))
    coef[0, 6:22] = [1, d, 0, 0, 0, 1, 0, 0, 0, 0, 1, d, 0, 0, 0, 1]
    mark = np.zeros(len(P), bool)
    n = G._push_numpy(P, np.zeros(len(P), bool), coef, None, None, 0.35, math.inf, 0.0, 0.0, 0.0, LENGTH, W0,
                      WAVELENGTH, MASS, exact, math.inf, -2.0, mark)
    assert n == 0 and not mark.any()
    assert np.allclose(P[:, [1, 3, 5]], start[:, [1, 3, 5]], rtol=1e-13, atol=0)
    assert np.allclose(P[:, 0], start[:, 0] + d * start[:, 1], rtol=0, atol=1e-13)
    assert np.allclose(P[:, 2], start[:, 2] + d * start[:, 3], rtol=0, atol=1e-13)
    ref = SimpleNamespace(w_kin=W0, wavelength=WAVELENGTH, species=SimpleNamespace(mass=MASS))
    a = (start[:, 1] ** 2 + start[:, 3] ** 2) * 1e-6
    slip = momentum.phase_slip_deg(ref, start[:, 5], LENGTH, a)
    assert np.allclose(P[:, 4] - start[:, 4], slip, rtol=1e-9, atol=1e-12)


# ---- the definition of a slice's numbers, written once more ----------------------------------------------------------------------
def _by_the_definition(p, coef, cos, sin, *, exact, w_range, dw_ref, ref_phase, ref_energy):
    """One particle through one slice as the manual defines its 62 numbers, in plain Python and with HELIX's own time of
    flight (``momentum.phase_slip_deg``): ``(x, x', y, y', phase, energy)`` behind it, or None for one whose slope the
    slice cannot turn back into x', y'."""
    from types import SimpleNamespace

    from linac_gen.core import momentum
    x, xp, y, yp, phase, energy = (float(v) for v in p)
    # the numbers at the particle's own energy and phase: a series in both
    w = (dw_ref + energy) / w_range
    terms = [1.0] if cos is None else [1.0, cos, sin, cos * cos, cos * sin]
    basis = [t * e for t in terms for e in (1.0, w, w * w)]
    g = [sum(b * float(row[n]) for b, row in zip(basis, coef, strict=True)) for n in range(G.N_OUT)]
    # its direction: x', y' (mrad), or p_x/p, p_y/p where a static magnet acts
    half = 0.5 * LENGTH * 1e-3
    norm = math.sqrt(1.0 + (xp * xp + yp * yp) * 1e-6) if exact else 1.0
    u, v = xp / norm, yp / norm
    xm, ym = x + half * xp, y + half * yp                         # where it is in the middle, on a straight line
    start = (xm - half * u, u, ym - half * v, v)
    linear = [g[k] + sum(g[6 + 4 * k + j] * start[j] for j in range(4)) for k in range(6)]
    cubic = (xm, ym, xm * xm, xm * ym, ym * ym, xm ** 3, xm * xm * ym, xm * ym * ym, ym ** 3)
    kick_x, kick_y, gain = (sum(g[first + j] * cubic[j] for j in range(9)) for first in (30, 39, 48))
    turn = sum(g[57 + j] * cubic[j] for j in range(5))
    if exact:
        turn = turn * norm + 0.5 * (g[13] - g[19]) * (norm - 1.0)
    kick_x, kick_y = kick_x + 0.5 * turn * (v + linear[3]), kick_y - 0.5 * turn * (u + linear[1])
    u1, v1 = linear[1] + kick_x, linear[3] + kick_y
    x1, y1 = linear[0] + half * kick_x, linear[2] + half * kick_y
    if exact:                                                      # back to x', y'
        left = 1.0 - (u1 * u1 + v1 * v1) * 1e-6
        if not left > G.Q_MIN:
            return None
        back = 1.0 / math.sqrt(left)
        x1, y1 = x1 + half * (back - 1.0) * u1, y1 + half * (back - 1.0) * v1
        u1, v1 = u1 * back, v1 * back
    slopes = 0.5 * ((xp * xp + yp * yp) + (u1 * u1 + v1 * v1)) * 1e-6          # the mean of before and behind
    clock = SimpleNamespace(w_kin=W0, wavelength=WAVELENGTH, species=SimpleNamespace(mass=MASS))
    slip = float(momentum.phase_slip_deg(clock, dw_ref + energy, LENGTH, slopes))
    return (x1, u1, y1, v1, phase - ref_phase + linear[4] + slip, energy - ref_energy + linear[5] + gain)


@pytest.mark.parametrize("rf", [False, True])
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("slopes", [8.0, 300.0, 900.0])
def test_the_loop_does_what_the_numbers_are_defined_to_do(rf, exact, slopes):
    """Every particle by itself, by the definition: where it is behind the slice, and which are left for the field maps.
    The run's reference is off the training's in energy and in what it gains and how its clock goes in the slice."""
    rng = np.random.default_rng(31 + int(slopes) + 2 * rf + exact)
    n = 300
    P = rng.normal(size=(n, 6)) * [4.0, slopes, 4.0, slopes, 40.0, 0.12]
    lost = rng.random(n) < 0.05
    coef = rng.normal(size=(15 if rf else 3, G.N_OUT)) * 0.02
    d = 1e-3 * LENGTH
    coef[0, 6:30] += [1, d, 0, 0, -0.3, 1, 0, 0, 0, 0, 1, d, 0, 0, 0.3, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    angle = np.radians(P[:, 4] + 7.0)
    cos, sin = (np.cos(angle), np.sin(angle)) if rf else (None, None)
    numbers = {"w_range": 0.35, "dw_ref": 0.04, "ref_phase": 1.3, "ref_energy": 0.02}
    limits = {"w_max": 0.9, "r_max": 9.0, "cos_min": COS_80}
    want, left = P.copy(), np.zeros(n, bool)
    for i in np.flatnonzero(~lost):
        inside = (P[i, 0] ** 2 + P[i, 2] ** 2 <= limits["r_max"] ** 2
                  and abs(numbers["dw_ref"] + P[i, 5]) <= limits["w_max"] * numbers["w_range"]
                  and (not rf or cos[i] >= limits["cos_min"]))
        end = _by_the_definition(P[i], coef, cos[i] if rf else None, sin[i] if rf else None, exact=exact,
                                 **numbers) if inside else None
        if end is None:
            left[i] = True
        else:
            want[i] = end
    for push in (G._push_numpy, KERNEL):
        if push is None:
            continue
        got, mark = P.copy(), np.ones(n, bool)                         # (marks of the slice before)
        count = push(got, lost, coef, cos, sin, numbers["w_range"], limits["w_max"], numbers["dw_ref"],
                     numbers["ref_phase"], numbers["ref_energy"], LENGTH, W0, WAVELENGTH, MASS, exact, limits["r_max"],
                     limits["cos_min"], mark)
        assert np.array_equal(mark, left) and count == left.sum() and not (mark & lost).any()
        assert got[left | lost].tobytes() == P[left | lost].tobytes()
        scale = np.maximum(np.abs(want), [1.0, slopes, 1.0, slopes, 1.0, 0.1])
        assert np.abs((got - want) / scale).max() < 1e-12
    assert 10 < left.sum() < 0.8 * n
    if exact and slopes > 500:                                         # some are too steep behind it
        assert (left & (P[:, 0] ** 2 + P[:, 2] ** 2 <= 81.0) & (np.abs(0.04 + P[:, 5]) <= 0.315)
                & (cos >= COS_80 if rf else True)).any()
