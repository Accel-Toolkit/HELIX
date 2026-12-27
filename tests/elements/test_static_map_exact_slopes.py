"""The multiparticle push through a static magnetic field map follows the exact equation of motion

    x'' = (q/p) w [y' Bz - (1 + x'^2) By + x' y' Bx],   y'' = (q/p) w [-x' Bz + (1 + y'^2) Bx - x' y' By],
    w = sqrt(1 + x'^2 + y'^2)

not its small-angle form (w = 1, no squares).  In the solenoids of a 30 keV line the particles spiral with angles of
some 100 mrad, where the small-angle form changes the beam size by per cents.  An electric field in the same map acts by
the whole Lorentz force too: E_z changes p_z, the transverse field leaves p_z alone and does work on the particle.

The expected values come from closed forms (a uniform field: a helix, a circle, a hyperbola) and from an integration of
the vector equation dn/ds = (q/p) n x B along the particle's own path, or of dp/dt = q (E + v x B), which know no slopes
at all -- never from HELIX's step.  All fields are synthetic."""
from __future__ import annotations

import functools

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from linac_gen.core import momentum
from linac_gen.core.beam import Beam
from linac_gen.core.particle import ELECTRON, H_MINUS, PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements import field_map as fm_mod
from linac_gen.elements.field_map import FieldMap
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.io.field_map_data import FieldChannel, FieldMapData
from linac_gen.io.tracewin_geom import Channel

C = 299.792458                                   # MeV per T m
KINDS = ("1d", "3d", "3d_dkd", "superposed")


# ---------------------------------------------------------------------------------------------- maps and beams
def _grid_map(L, bx=0.0, by=0.0, bz=0.0, half=150.0, n_z=5, e=None):
    """A 3-D map of a uniform field, with a uniform electric field ``e`` (MV/m) beside it when given."""
    x = y = np.linspace(-half, half, 3)
    z = np.linspace(0.0, L, n_z)
    one = np.ones((3, 3, n_z))
    fd = FieldMapData(z=z, frequency=0.0)
    fd.channels[Channel.STAT_B] = FieldChannel(geometry=7, z=z, x=x, y=y, Fx=bx * one, Fy=by * one, Fz=bz * one)
    if e is not None:
        fd.channels[Channel.STAT_E] = FieldChannel(geometry=7, z=z, x=x, y=y, Fx=e[0] * one, Fy=e[1] * one, Fz=e[2] * one)
    return fd


def _of_kind(kind, el):
    """A 3-D map as it is, with the drift-kick-drift step, or in a superposed cluster."""
    if kind == "3d_dkd":
        el.integrator_kind = "dkd"
    elif kind == "superposed":
        el = SuperposedFieldMap(name="C", children=[(0.0, el)], n_steps=el.n_steps)
    return el


B0, WIDTH, CENTRE, LENGTH = 0.47, 45.0, 150.0, 300.0       # T, mm: a short strong solenoid


def _bz(z):
    return B0 * np.exp(-((z - CENTRE) / WIDTH) ** 2)


def _dbz(z):
    return -2.0 * (z - CENTRE) / WIDTH ** 2 * _bz(z)


def _solenoid(kind, n_steps, electric=False):
    """The solenoid of :func:`_bz` with the radial field -r/2 dBz/dz: a 1-D map (which takes the radial field that way
    itself), a 3-D map tabulated from the same formula, or the 1-D map in a superposed cluster.  ``electric``: with a
    static electric field of some 20 kV/m beside it, longitudinal and transverse."""
    z = np.linspace(0.0, LENGTH, 6001)
    fd = FieldMapData(z=z, frequency=0.0)
    e = 0.02 * np.exp(-((z - CENTRE) / 60.0) ** 2)                 # MV/m
    if kind == "3d" or kind == "3d_dkd":
        x = y = np.linspace(-24.0, 24.0, 5)      # linear in x and y: the trilinear table is exact there
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        fd.channels[Channel.STAT_B] = FieldChannel(
            geometry=7, z=z, x=x, y=y, Fx=-0.5 * X * _dbz(Z), Fy=-0.5 * Y * _dbz(Z), Fz=_bz(Z))
        if electric:
            one = np.ones((5, 5, 1))
            fd.channels[Channel.STAT_E] = FieldChannel(geometry=7, z=z, x=x, y=y, Fx=0.1 * one * e, Fy=-0.3 * one * e,
                                                       Fz=one * e)
        el = FieldMap3D(name="S", length=LENGTH, field_data=fd, frequency=0.0, n_steps=n_steps)
        if kind == "3d_dkd":
            el.integrator_kind = "dkd"
        return el
    fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=_bz(z))
    if electric:
        fd.channels[Channel.STAT_E] = FieldChannel(geometry=1, z=z, Fz=e)
    el = FieldMap(name="S", length=LENGTH, field_data=fd, frequency=0.0, n_steps=n_steps)
    if kind == "superposed":
        el = SuperposedFieldMap(name="C", children=[(0.0, el)], n_steps=n_steps)
    return el


def _beam(species, w, P, dW=None):
    ref = ReferenceParticle(species=species, w_kin=w, frequency=162.5)
    b = Beam(ref=ref, n_particles=len(P), current=0.0)
    b.particles[:, :4] = P
    if dW is not None:
        b.particles[:, 5] = dW
    return b


def _track(el, b, n):
    el._step_idx = 0
    if hasattr(el, "_z_cursor"):
        el._z_cursor = 0.0
    for _ in range(n):
        el.track_rk4(b, el.length / n)
    return b.particles


def _q_over_p(species, w, dW=0.0):
    """q/p in 1/(T m) of particles of kinetic energy w + dW (MeV)."""
    W = w + np.asarray(dW, dtype=float)
    return species.charge * C / np.sqrt(W * (W + 2.0 * species.mass))


def _large_angles(n=60, seed=3, r=9.0, angle=40.0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(n, 4)) * [r, angle, r, angle]


def _vector_solution(species, w, P, dW, field, L):
    """The particles behind a field ``field(x, y, z)`` (T, mm) of length L: dn/ds = (q/p) n x B, dr/ds = n along each
    particle's own path, until z = L.  Returns x, x', y, y' in mm and mrad."""
    out = np.empty((len(P), 4))
    k = np.broadcast_to(_q_over_p(species, w, dW) * 1e-3, (len(P),))        # 1/(T mm)
    for i, (x, xp, y, yp) in enumerate(P):
        n0 = np.array([xp * 1e-3, yp * 1e-3, 1.0])
        n0 /= np.linalg.norm(n0)

        def rhs(_s, q, k=k[i]):
            b = field(q[0], q[1], q[2])
            nx, ny, nz = q[3], q[4], q[5]
            return [nx, ny, nz, k * (ny * b[2] - nz * b[1]), k * (nz * b[0] - nx * b[2]), k * (nx * b[1] - ny * b[0])]

        def end(_s, q):
            return q[2] - L
        end.terminal, end.direction = True, 1.0
        sol = solve_ivp(rhs, (0.0, 3.0 * L), [x, y, 0.0, *n0], method="DOP853", rtol=1e-12, atol=1e-13, events=end)
        q = sol.y_events[0][0]
        out[i] = q[0], q[3] / q[5] * 1e3, q[1], q[4] / q[5] * 1e3
    return out


def _solenoid_field(x, y, z):
    g = -0.5 * _dbz(z)
    return g * x, g * y, _bz(z)


# ---------------------------------------------------------------------------------------------- closed forms
@pytest.mark.parametrize("dkd", [False, True])
@pytest.mark.parametrize("species, w", [(PROTON, 0.03), (H_MINUS, 0.03), (ELECTRON, 0.02)])
def test_uniform_bz_turns_by_the_length_of_the_path(species, w, dkd):
    """In a field along z the slopes turn by (q/p) Bz times the particle's own path, L sqrt(1 + x'^2 + y'^2): with
    200 mrad that is 2 % more than (q/p) Bz L."""
    bz, L, n = 0.05 if species is not ELECTRON else 1e-3, 120.0, 60
    el = FieldMap3D(name="B", length=L, field_data=_grid_map(L, bz=bz), frequency=0.0, n_steps=n)
    if dkd:
        el.integrator_kind = "dkd"
    P = np.array([[1.0, 200.0, -2.0, 0.0], [0.0, -90.0, 3.0, 120.0], [4.0, 0.0, 0.0, 0.0]])
    got = _track(el, _beam(species, w, P), n)
    a, b = P[:, 1], P[:, 3]
    path = np.sqrt(1.0 + (a * a + b * b) * 1e-6)
    th = _q_over_p(species, w) * bz * L * 1e-3 * path
    # the step turns by 2 atan(half the angle): the same to third order in the step's angle
    step = 2.0 * np.arctan(th / n / 2.0) * n
    want = np.column_stack([np.cos(step) * a + np.sin(step) * b, -np.sin(step) * a + np.cos(step) * b])
    assert np.max(np.abs(got[:, [1, 3]] - want)) < 1e-10
    assert np.max(np.abs(step - th)) < 1e-5
    # the length of (x', y') does not change in a field along z
    np.testing.assert_allclose(np.hypot(got[:, 1], got[:, 3]), np.hypot(a, b), rtol=1e-13)


@pytest.mark.parametrize("dkd", [False, True])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_uniform_by_bends_on_a_circle(sign, dkd):
    """In a field along y the particle runs on a circle: p_x / p falls linearly along z, p_y / p stays."""
    w, L, n, by = 0.03, 100.0, 4000, sign * 0.04
    P = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, 150.0, 1.0, -80.0], [-3.0, -220.0, 0.5, 60.0]])
    el = FieldMap3D(name="B", length=L, field_data=_grid_map(L, by=by), frequency=0.0, n_steps=n)
    if dkd:
        el.integrator_kind = "dkd"
    got = _track(el, _beam(PROTON, w, P), n)
    a, b = P[:, 1] * 1e-3, P[:, 3] * 1e-3
    s = np.sqrt(1.0 + a * a + b * b)
    u0, v = a / s, b / s
    k = _q_over_p(PROTON, w) * by * 1e-3                          # 1/mm
    u1 = u0 - k * L
    r0, r1 = np.sqrt(1.0 - u0 ** 2 - v ** 2), np.sqrt(1.0 - u1 ** 2 - v ** 2)
    x = P[:, 0] + (r1 - r0) / k                                   # the integral of u / sqrt(1 - u^2 - v^2) over z
    y = P[:, 2] + v / k * (np.arcsin(u0 / np.sqrt(1.0 - v ** 2)) - np.arcsin(u1 / np.sqrt(1.0 - v ** 2)))
    np.testing.assert_allclose(got[:, 1], u1 / r1 * 1e3, rtol=1e-11, atol=1e-9)
    np.testing.assert_allclose(got[:, 3], v / r1 * 1e3, rtol=1e-11, atol=1e-9)
    tol = 2e-8 if dkd else 2e-2                                   # second order; first order in the 0.025 mm step
    np.testing.assert_allclose(got[:, 0], x, atol=tol * 10)
    np.testing.assert_allclose(got[:, 2], y, atol=tol * 10)


@pytest.mark.parametrize("kind", ["3d", "3d_dkd", "superposed"])
def test_uniform_field_in_any_direction(kind):
    """All three components at once: the direction of flight turns about the field."""
    w, L, n, B = 0.03, 100.0, 2000, (0.02, -0.03, 0.05)
    P = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, 150.0, 1.0, -80.0], [-3.0, -120.0, 0.5, 60.0]])
    el = FieldMap3D(name="B", length=L, field_data=_grid_map(L, *B), frequency=0.0, n_steps=n)
    if kind == "3d_dkd":
        el.integrator_kind = "dkd"
    elif kind == "superposed":                                    # the axial and the transverse field in two maps
        a = FieldMap3D(name="A", length=L, field_data=_grid_map(L, bz=B[2]), frequency=0.0, n_steps=n)
        c = FieldMap3D(name="C", length=L, field_data=_grid_map(L, bx=B[0], by=B[1]), frequency=0.0, n_steps=n)
        el = SuperposedFieldMap(name="S", children=[(0.0, a), (0.0, c)], n_steps=n)
    want = _vector_solution(PROTON, w, P, 0.0, lambda x, y, z: B, L)
    got = _track(el, _beam(PROTON, w, P), n)[:, :4]
    tol = 1e-5 if kind == "3d_dkd" else 1e-2
    assert np.max(np.abs(got[:, [0, 2]] - want[:, [0, 2]])) < tol                  # mm
    assert np.max(np.abs(got[:, [1, 3]] - want[:, [1, 3]])) < 10.0 * tol           # mrad
    with momentum.setting(False):                                 # 1 mm and 10 mrad without the terms
        old = _track(el, _beam(PROTON, w, P), n)[:, :4]
    assert np.max(np.abs(old[:, 1] - want[:, 1])) > 1.0


# ---------------------------------------------------------------------------------------------- a solenoid at 30 keV
@pytest.fixture(scope="module")
def spiral():
    """60 particles of a 30 keV H- beam behind the solenoid, from the vector equation; two of them with 3 % more and
    2 % less energy."""
    P = _large_angles()
    dW = np.zeros(len(P))
    dW[0], dW[1] = 9e-4, -6e-4
    return P, dW, _vector_solution(H_MINUS, 0.03, P, dW, _solenoid_field, LENGTH)


def _solenoid_error(kind, spiral, n, flag=True):
    P, dW, want = spiral
    with momentum.setting(flag):
        got = _track(_solenoid(kind, n), _beam(H_MINUS, 0.03, P, dW), n)
    return np.sqrt(np.mean((got[:, :4] - want) ** 2, axis=0)), want


@pytest.mark.parametrize("kind", KINDS)
def test_solenoid_map_follows_the_exact_equation(kind, spiral):
    """At the tracker's step (0.2 mm) every map class agrees with the vector equation to 0.1 um and 0.5 urad rms (measured
    0.04 and 0.2); the small-angle push misses by 30 um and 180 urad, whatever the step (see below)."""
    err, want = _solenoid_error(kind, spiral, 1500)
    assert np.max(np.hypot(want[:, 1], want[:, 3])) > 50.0         # mrad at the exit; up to 150 mrad inside
    assert err[0] < 1e-4 and err[2] < 1e-4                         # mm
    assert err[1] < 5e-4 and err[3] < 5e-4                         # mrad


@pytest.mark.parametrize("kind", KINDS)
def test_solenoid_map_converges_to_the_exact_equation(kind, spiral):
    """What is left is the step's own error: it falls with the step, fourfold per halving in the second-order step
    (drift-kick-drift) and at least twofold in the others.  A missing term would stay."""
    P, dW, want = spiral
    e = []
    for n in (750, 1500, 3000):
        got = _track(_solenoid(kind, n), _beam(H_MINUS, 0.03, P, dW), n)[:, :4]
        e.append(np.sqrt(np.mean((got - want) ** 2)))
    least = 3.8 if kind == "3d_dkd" else 2.0
    assert e[0] > least * e[1] and e[1] > least * e[2], e
    assert e[2] < 1e-4, e


def test_the_small_angle_push_is_not_enough(spiral):
    """The same solenoid with the setting off (one momentum, small angles): the beam of a particle at the reference
    energy is off by a thousand times the new push's error -- the tests above can tell the two apart."""
    P, dW, want = spiral
    at_ref = np.flatnonzero(dW == 0.0)
    with momentum.setting(False):
        old = _track(_solenoid("3d_dkd", 1500), _beam(H_MINUS, 0.03, P, dW), 1500)[at_ref, :4]
    new = _track(_solenoid("3d_dkd", 1500), _beam(H_MINUS, 0.03, P, dW), 1500)[at_ref, :4]
    e_old = np.sqrt(np.mean((old - want[at_ref]) ** 2))
    e_new = np.sqrt(np.mean((new - want[at_ref]) ** 2))
    assert e_old > 300.0 * e_new, (e_old, e_new)


def test_canonical_angular_momentum_is_conserved():
    """In a field that is symmetric about the axis, (x p_y - y p_x)/p + (q/p) r^2 Bz / 2 of each particle stays."""
    P = _large_angles(n=200, seed=8)
    k = _q_over_p(H_MINUS, 0.03)

    def canonical(q, z):                                           # mm mrad
        own = (q[:, 0] * q[:, 3] - q[:, 2] * q[:, 1]) / np.sqrt(1.0 + (q[:, 1] ** 2 + q[:, 3] ** 2) * 1e-6)
        return own + 0.5 * k * _bz(z) * (q[:, 0] ** 2 + q[:, 2] ** 2)
    b, el = _beam(H_MINUS, 0.03, P), _solenoid("3d_dkd", 1500)
    start = canonical(P, 0.0)
    assert np.max(np.abs(start)) > 100.0
    el._step_idx = 0
    for i in range(1500):
        el.track_rk4(b, LENGTH / 1500)
        if i in (700, 749, 900):                                   # inside, where r^2 Bz / 2 is hundreds of mm mrad
            assert np.sqrt(np.mean((canonical(b.particles, (i + 1) * LENGTH / 1500) - start) ** 2)) < 5e-3
    assert np.sqrt(np.mean((canonical(b.particles, LENGTH) - start) ** 2)) < 2e-4


# ---------------------------------------------------------------------------------------------- limits and settings
@pytest.mark.parametrize("kind", KINDS)
def test_small_angles_give_the_old_push(kind):
    """The new terms are of third order: a hundred times smaller particle is off a million times less."""
    P = _large_angles(n=40, seed=5)
    n = 300

    def diff(scale):
        a = _track(_solenoid(kind, n), _beam(H_MINUS, 0.03, P * scale), n)[:, :4].copy()
        with momentum.setting(False):
            b = _track(_solenoid(kind, n), _beam(H_MINUS, 0.03, P * scale), n)[:, :4].copy()
        return np.sqrt(np.mean((a - b) ** 2))
    big, small = diff(1.0), diff(0.05)
    assert big > 1e-2
    assert small < 2.0 * big * 0.05 ** 3


def test_setting_off_is_the_old_step():
    """Without the setting the step is the old one, bit for bit: a turn and a kick of the slopes themselves."""
    P = _large_angles(n=30, seed=9)
    n, L = 40, 80.0
    fd = _grid_map(L, bx=0.01, by=-0.02, bz=0.05)
    with momentum.setting(False):
        got = _track(FieldMap3D(name="B", length=L, field_data=fd, frequency=0.0, n_steps=n), _beam(H_MINUS, 0.03, P), n)
    ref = ReferenceParticle(species=H_MINUS, w_kin=0.03, frequency=162.5)
    ds_m = L / n * 1e-3
    fb = ds_m * C / (ref.gamma * ref.beta * H_MINUS.mass)
    c, s = fm_mod.bz_turn(H_MINUS.charge * (fb * 0.05))
    x, xp, y, yp = (P[:, i].copy() for i in range(4))
    for _ in range(n):
        ax, ay = H_MINUS.charge * (0.0 - fb * -0.02), H_MINUS.charge * (0.0 + fb * 0.01)
        xp, yp = (c * xp + s * yp) + ax * 1e3, (-s * xp + c * yp) + ay * 1e3
        x, y = x + xp * ds_m, y + yp * ds_m
    np.testing.assert_allclose(got[:, :4], np.column_stack([x, xp, y, yp]), rtol=1e-13)


@pytest.mark.parametrize("kind", KINDS)
def test_the_envelope_matrix_does_not_move(kind):
    """The matrix of a map is its derivative on the axis, where the terms vanish: the probe particles keep the
    small-angle step, so the envelope's matrices are the same bits with the terms as before them."""
    el = _solenoid(kind, 200)
    ref = ReferenceParticle(species=H_MINUS, w_kin=0.03, frequency=162.5)
    M = el.fitted_matrix(ref)
    b = _beam(H_MINUS, 0.03, np.zeros((1, 4)))
    b.linear_probe = True
    P = np.array([[3.0, 40.0, -2.0, 25.0]])
    a = _beam(H_MINUS, 0.03, P)
    a.linear_probe = True
    n = 1500
    lin = _track(_solenoid(kind, n), a, n)[0, :4]
    assert np.allclose(M[:4, :4] @ P[0], lin, rtol=5e-3, atol=5e-2)        # a linear push of a large amplitude
    twice = _beam(H_MINUS, 0.03, 2.0 * P)
    twice.linear_probe = True
    np.testing.assert_allclose(_track(_solenoid(kind, n), twice, n)[0, :4], 2.0 * lin, rtol=1e-9)


# ---------------------------------------------------------------------------------------------- the compiled steps
def _bits(a):
    return np.ascontiguousarray(a).view(np.uint64)


@pytest.mark.parametrize("kind", ["1d", "3d"])
@pytest.mark.parametrize("electric", [False, True])
def test_compiled_step_gives_the_same_bits(kind, electric, monkeypatch):
    """The compiled steps and the numpy steps agree to the last bit, with large angles, with an electric channel
    beside the magnetic one, for lost and for diverged particles."""
    pytest.importorskip("torch")
    from linac_gen.elements import field_map_3d as f3
    kernels = pytest.importorskip("linac_gen._fieldmap_kernels")
    if not getattr(kernels, "exact_kick", False):
        pytest.fail("the compiled module was built before the exact kick: rebuild it")
    n = 50
    P = np.vstack([_large_angles(n=300, seed=1, angle=90.0), [[1.0, 990.0, 0.0, 0.0], [20.0, 5e3, 3.0, -4e3]]])

    def run(compiled):
        el = _solenoid(kind, n, electric)
        b = _beam(H_MINUS, 0.03, P, np.linspace(-3e-4, 3e-4, len(P)))
        b.lost[5:9] = True
        calls = []
        if kind == "1d":
            monkeypatch.setenv("LINAC_GEN_FIELDMAP1D_KERNEL", "1" if compiled else "0")
            if compiled:
                real = fm_mod._fm1d_lookup()
                monkeypatch.setattr(fm_mod, "_fm1d_kernel", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
        else:
            monkeypatch.setattr(f3, "_USE_STEP", compiled)
            if compiled:
                real3 = f3._kd_step
                monkeypatch.setattr(f3, "_kd_step", lambda *a, **k: (calls.append(1), real3(*a, **k))[1])
        with np.errstate(all="ignore"):
            out = _track(el, b, n).copy()
        assert len(calls) == (n if compiled else 0)
        return out
    a, b = run(False), run(True)
    assert np.array_equal(_bits(a), _bits(b))
    assert np.max(np.abs(a[:300, 1] - P[:300, 1])) > 10.0


# ---------------------------------------------------------------------------------------------- an electric field beside it
def _time_solution(species, w, P, e, b, L, dW=0.0, clock=None):
    """The particles behind the fields e (MV/m) and b (T) of length L, each three numbers or a function of x, y, z (mm)
    that gives them: dp/dt = q (e + v x b), dr/dt = v, momentum and energy as they change, until z = L.  With ``clock``
    (MHz, deg) the functions get the RF phase (rad) as well, the given one when the particle enters.  Returns x, x', y,
    y' in mm and mrad and the kinetic energy in MeV."""
    e_at = e if callable(e) else lambda *_r: np.asarray(e)
    b_at = b if callable(b) else lambda *_r: np.asarray(b)
    out = np.empty((len(P), 5))
    W = np.broadcast_to(w + np.asarray(dW, dtype=float), (len(P),))
    for i, (x, xp, y, yp) in enumerate(P):
        n = np.array([xp * 1e-3, yp * 1e-3, 1.0])
        p0 = np.sqrt(W[i] * (W[i] + 2.0 * species.mass))

        def rhs(t, q):                                             # t in ns, C mm/ns; 1 MV/m gives 1e-3 C MeV/c per ns
            v = q[3:] / np.sqrt(species.mass ** 2 + q[3:] @ q[3:])
            at = q[:3] if clock is None else [*q[:3], 2e-3 * np.pi * clock[0] * t + np.radians(clock[1])]
            return [*(v * C), *(species.charge * (e_at(*at) + np.cross(v, b_at(*at)) * C) * 1e-3 * C)]

        def end(_t, q):
            return q[2] - L
        end.terminal, end.direction = True, 1.0
        beta = p0 / np.sqrt(p0 ** 2 + species.mass ** 2)
        sol = solve_ivp(rhs, (0.0, 6.0 * L / (beta * C)), [x, y, 0.0, *(p0 * n / np.linalg.norm(n))], method="DOP853",
                        rtol=1e-12, atol=1e-13, events=end)
        q = sol.y_events[0][0]
        out[i] = (q[0], q[3] / q[5] * 1e3, q[1], q[4] / q[5] * 1e3,
                  (q[3:] @ q[3:]) / (np.sqrt(species.mass ** 2 + q[3:] @ q[3:]) + species.mass))
    return out


@pytest.mark.parametrize("species", [PROTON, H_MINUS])
@pytest.mark.parametrize("kind", KINDS)
def test_transverse_electric_kick_of_a_thin_slice(kind, species):
    """Beside a static magnetic channel (of no field here) a transverse electric field changes the slopes of each
    particle by (1 + x'^2 + y'^2) q (Ex, Ey) dz / (p v): it stays sqrt(1 + x'^2 + y'^2) dz / v in the slice, and p_z,
    by which p_x is divided, is shorter than p by the same root.  The particle gains the work q (Ex dx + Ey dy)."""
    ds, w = 0.01, 0.03                                            # mm, MeV
    P = _large_angles(n=60, seed=17, r=6.0, angle=300.0)
    dW = np.linspace(-1e-3, 1e-3, len(P))
    if kind.startswith("3d"):
        ex, ey = np.full(len(P), 3.0), np.full(len(P), -2.0)      # MV/m
        el = _of_kind(kind, FieldMap3D(name="B", length=1.0, field_data=_grid_map(1.0, e=(3.0, -2.0, 0.0)), frequency=0.0,
                                       n_steps=100))
    else:                                                         # Ez = 0 in the middle of the slice, dEz/dz not
        g, z = 1000.0, np.array([0.0, 0.5, 1.0])                  # MV/m^2
        fd = FieldMapData(z=z, frequency=0.0)
        fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=np.zeros(3))
        fd.channels[Channel.STAT_E] = FieldChannel(geometry=1, z=z, Fz=g * (z - 0.5 * ds) * 1e-3)
        ex, ey = -0.5 * g * P[:, 0] * 1e-3, -0.5 * g * P[:, 2] * 1e-3
        el = _of_kind(kind, FieldMap(name="B", length=1.0, field_data=fd, frequency=0.0, n_steps=100))
    b = _beam(species, w, P, dW)
    el._step_idx = 0
    el.track_rk4(b, ds)
    W = w + dW
    pv = W * (W + 2.0 * species.mass) / (W + species.mass)
    k = species.charge * ds * (1.0 + (P[:, 1] ** 2 + P[:, 3] ** 2) * 1e-6) / pv                 # mrad per MV/m
    assert np.max(np.abs(k * ex)) > 0.4 and np.max(np.abs(k * ey)) > 0.3
    np.testing.assert_allclose(b.particles[:, 1] - P[:, 1], k * ex, atol=6e-4)       # without the factor 0.05 off
    np.testing.assert_allclose(b.particles[:, 3] - P[:, 3], k * ey, atol=6e-4)
    mean = 0.5 * (b.particles + np.column_stack([P, 0.0 * dW, dW]))                  # the slopes half way
    work = species.charge * ds * 1e-6 * (ex * mean[:, 1] + ey * mean[:, 3])
    assert np.max(np.abs(work)) > 8e-6
    np.testing.assert_allclose(b.ref.w_kin + b.particles[:, 5] - W, work, rtol=1e-6, atol=1e-15)


@pytest.mark.parametrize("species, w, e0", [(PROTON, 0.03, 0.1), (PROTON, 0.03, 0.5), (H_MINUS, 2.1, -20.0),
                                            (ELECTRON, 0.05, 0.4), (ELECTRON, 5.0, 40.0)])
@pytest.mark.parametrize("kind", ["3d", "3d_dkd", "superposed"])
def test_a_transverse_electric_field_deflects_as_in_closed_form(kind, species, w, e0):
    """A uniform field across the axis, beside a static magnetic channel of no field: the total energy and the momentum
    along the field turn hyperbolically, E = E0 cosh(k z), p_x = E0 sinh(k z) with k = q e0 / p_z, and p_z stays.  A slow
    proton then has x' = q e0 L / (p v), not the tangent of it, and arrives with x' = 1.6 rad as well."""
    L, n = 190.0, 950
    el = _of_kind(kind, FieldMap3D(name="B", length=L, field_data=_grid_map(L, e=(e0, 0.0, 0.0), half=900.0), frequency=0.0,
                                   n_steps=n))
    b = _beam(species, w, np.zeros((1, 4)))
    got = _track(el, b, n)[0]
    pz, total = np.sqrt(w * (w + 2.0 * species.mass)), w + species.mass
    k = species.charge * e0 * L * 1e-3 / pz
    assert not b.lost.any()
    assert got[1] == pytest.approx(total / pz * np.sinh(k) * 1e3, rel=1e-6)
    assert got[5] == pytest.approx(total * (np.cosh(k) - 1.0), rel=1e-6)
    assert got[0] == pytest.approx(total / pz * (np.cosh(k) - 1.0) / k * L, rel=1e-5 if kind == "3d_dkd" else 2e-3)
    assert got[2] == 0.0 and got[3] == 0.0
    if species is PROTON:
        assert abs(got[1] - 1e3 * species.charge * e0 * L * 1e-3 * total / pz ** 2) < 0.1
        assert abs(got[1]) > (1500.0 if e0 > 0.4 else 300.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("species", [PROTON, H_MINUS])
@pytest.mark.parametrize("kind", ["3d", "3d_dkd", "superposed"])
def test_crossed_fields(kind, species, sign):
    """An electric field along y and a magnetic one along x that cancel for a particle on the axis (a velocity filter),
    or, with the other sign, bend it the same way.  They do not cancel for a particle with a slope x': v_z, by which the
    magnetic force goes, is lower, the electric force is not, and it is turned to y' = +(q Ey L / (p v)) x'^2 / 2; nor
    for one with a slope y', which the electric field speeds up or slows down on its way."""
    w, L, ey, n = 0.03, 200.0, 0.05, 1000 if kind == "3d_dkd" else 4000
    p = np.sqrt(w * (w + 2.0 * species.mass))
    beta = p / (w + species.mass)
    b = (-sign * ey / (beta * C), 0.0, 0.0)
    P = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 200.0, 1.0, 0.0], [2.0, -150.0, -1.0, 0.0], [1.0, 100.0, 0.0, 0.0],
                  [0.0, 30.0, 0.0, 120.0], [-2.0, 0.0, 1.0, -90.0]])
    el = _of_kind(kind, FieldMap3D(name="B", length=L, field_data=_grid_map(L, *b, e=(0.0, ey, 0.0)), frequency=0.0,
                                   n_steps=n))
    beam = _beam(species, w, P)
    got = _track(el, beam, n)
    want = _time_solution(species, w, P, (0.0, ey, 0.0), b, L)
    turn = species.charge * ey * L / (p * beta)                    # mrad: 0.167 rad
    if sign > 0:
        assert abs(want[0, 3]) < 1e-9 and want[1, 3] / turn == pytest.approx(0.5 * 0.2 ** 2, rel=0.05)
    else:
        assert want[0, 3] / turn > 1.9
    tol = 2e-4 if kind == "3d_dkd" else 1.5e-2                     # mrad; mm; of 40 to 340 mrad
    np.testing.assert_allclose(got[:, [1, 3]], want[:, [1, 3]], atol=tol)
    np.testing.assert_allclose(got[:, [0, 2]], want[:, [0, 2]], atol=tol)
    np.testing.assert_allclose(beam.ref.w_kin + got[:, 5], want[:, 4], rtol=1e-7 if kind == "3d_dkd" else 5e-5)
    assert np.max(np.abs(got[4:, 5])) > 1e-4                       # some 0.5 keV of work


@pytest.mark.parametrize("ez", [0.6, -0.1])
@pytest.mark.parametrize("kind", ["3d", "3d_dkd", "superposed"])
def test_all_six_components(kind, ez):
    """Static fields in any direction, accelerating (30 to 150 keV) and slowing down (to 10 keV), large angles and
    different energies; and the energy each particle has gained is q E times its way."""
    w, L, e, b = 0.03, 200.0, (0.03, -0.02, ez), (0.003, -0.004, 0.05)
    n = 2000 if kind == "3d_dkd" else 8000
    P = _large_angles(n=12, seed=2, r=5.0, angle=120.0)
    dW = np.linspace(-1e-3, 1e-3, len(P))
    el = _of_kind(kind, FieldMap3D(name="B", length=L, field_data=_grid_map(L, *b, e=e), frequency=0.0, n_steps=n))
    beam = _beam(PROTON, w, P, dW)
    got = _track(el, beam, n)
    want = _time_solution(PROTON, w, P, e, b, L, dW)
    tol = 2e-4 if kind == "3d_dkd" else 4e-2
    assert np.max(np.abs(want[:, [1, 3]] - P[:, [1, 3]])) > 50.0
    np.testing.assert_allclose(got[:, [1, 3]], want[:, [1, 3]], atol=tol)                         # mrad
    np.testing.assert_allclose(got[:, [0, 2]], want[:, [0, 2]], atol=tol)                         # mm
    W = beam.ref.w_kin + got[:, 5]
    np.testing.assert_allclose(W, want[:, 4], rtol=1e-6 if kind == "3d_dkd" else 3e-5)
    way = (got[:, [0, 2]] - P[:, [0, 2]]) @ np.array(e[:2]) + L * e[2]                            # mm MV/m = keV
    np.testing.assert_allclose(W - w - dW, way * 1e-3, atol=1e-10 if kind == "3d_dkd" else 1e-7)


@pytest.mark.parametrize("ez", [2.0, -0.12])
@pytest.mark.parametrize("kind", KINDS)
def test_an_axial_field_leaves_the_transverse_momentum(kind, ez):
    """E_z alone, whatever the number of slices: p_x and p_y stay, p_z has what is left of p."""
    w, L = 0.03, 200.0
    P = _large_angles(n=40, seed=6, r=2.0, angle=350.0)
    dW = np.linspace(-1e-3, 1e-3, len(P))
    p = np.sqrt((w + dW) * (w + dW + 2.0 * PROTON.mass))
    root = np.sqrt(1.0 + (P[:, 1] ** 2 + P[:, 3] ** 2) * 1e-6)
    W1 = w + dW + ez * L * 1e-3
    p1 = np.sqrt(W1 * (W1 + 2.0 * PROTON.mass))
    pz1 = np.sqrt(p1 ** 2 - p ** 2 * (1.0 - 1.0 / root ** 2))
    for n in (1, 7, 400):
        if kind.startswith("3d"):
            el = _of_kind(kind, FieldMap3D(name="B", length=L, field_data=_grid_map(L, e=(0.0, 0.0, ez)), frequency=0.0,
                                           n_steps=n))
        else:
            z = np.array([0.0, 0.5 * L, L])
            fd = FieldMapData(z=z, frequency=0.0)
            fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=np.zeros(3))
            fd.channels[Channel.STAT_E] = FieldChannel(geometry=1, z=z, Fz=np.full(3, ez))
            el = _of_kind(kind, FieldMap(name="B", length=L, field_data=fd, frequency=0.0, n_steps=n))
        b = _beam(PROTON, w, P, dW)
        got = _track(el, b, n)
        np.testing.assert_allclose(got[:, 1], P[:, 1] * p / root / pz1, rtol=1e-11)
        np.testing.assert_allclose(got[:, 3], P[:, 3] * p / root / pz1, rtol=1e-11)
        np.testing.assert_allclose(b.ref.w_kin + got[:, 5], W1, rtol=1e-12)
    assert np.max(np.abs(got[:, 1])) > (900.0 if ez < 0.0 else 50.0)


SLOW = (PROTON, 0.03, 60.0, 60.0)                # species, energy (MeV), width of the bell of E_z (mm), angles (mrad)
BUNCHER = (H_MINUS, 2.1, 22.0, 10.0)


def _bell(ez, z, width):
    """E_z on the axis and its first and second derivative along z."""
    t = (z - CENTRE) / width
    f = ez * np.exp(-t * t)
    return f, -2.0 * t / width * f, (4.0 * t * t - 2.0) / width ** 2 * f


def _around_beam(case=SLOW):
    P = _large_angles(n=30, seed=14, r=6.0, angle=case[3])
    P[0] = 0.0                                   # one on the axis
    return P


@functools.cache
def _solenoid_around(kind, ez, phase, n, case=SLOW):
    """x, x', y, y' and the kinetic energy behind the solenoid with E_z (and the radial field that goes with it) inside:
    static, or RF where a ``phase`` (deg) is given.  The 3-D table has the same E_z all over the cross-section."""
    rf = phase is not None
    z = np.linspace(0.0, LENGTH, 3001)
    chan = Channel.RF_E if rf else Channel.STAT_E
    fd = FieldMapData(z=z, frequency=162.5 if rf else 0.0)
    if kind.startswith("3d"):
        x = y = np.linspace(-60.0, 60.0, 5)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        e, de, _ = _bell(ez, Z, case[2])
        fd.channels[Channel.STAT_B] = FieldChannel(
            geometry=7, z=z, x=x, y=y, Fx=-0.5 * X * _dbz(Z), Fy=-0.5 * Y * _dbz(Z), Fz=_bz(Z))
        fd.channels[chan] = FieldChannel(geometry=7, z=z, x=x, y=y, Fx=-0.5 * X * de, Fy=-0.5 * Y * de, Fz=e)
    else:
        fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=_bz(z))
        fd.channels[chan] = FieldChannel(geometry=1, z=z, Fz=_bell(ez, z, case[2])[0])
    cls = FieldMap3D if kind.startswith("3d") else FieldMap
    el = _of_kind(kind, cls(name="S", length=LENGTH, field_data=fd, frequency=fd.frequency, phase=phase or 0.0, n_steps=n))
    b = _beam(case[0], case[1], _around_beam(case))
    out = _track(el, b, n)
    return np.column_stack([out[:, :4], b.ref.w_kin + out[:, 5]])


@functools.cache
def _around_truth(ez, phase, curl=False, n=30, case=SLOW):
    """The same, integrated in time through the fields a 1-D map stands for near its axis: E_r = -(r/2) E', E_z = E -
    (r^2/4) (E'' + (w/c)^2 E), B_theta = -(w r/2c^2) E (this one with sin(w t), the others with cos).  ``curl``: E_z = E."""
    clock = None if phase is None else (162.5, phase + _beam(*case[:2], np.zeros((1, 4))).ref.phi_s)
    k = 0.0 if phase is None else 2e-3 * np.pi * 162.5 / C                        # w / c in 1/mm

    def e(x, y, z, wt=0.0):
        f, d, d2 = _bell(ez, z, case[2])
        return np.array([-0.5 * x * d, -0.5 * y * d, f if curl else f - 0.25 * (x * x + y * y) * (d2 + k * k * f)]) * np.cos(wt)

    def b(x, y, z, wt=0.0):
        t = 0.5 * k * _bell(ez, z, case[2])[0] * np.sin(wt) / C                   # -B_theta / r
        return np.array([-0.5 * x * _dbz(z) + t * y, -0.5 * y * _dbz(z) - t * x, _bz(z)])
    return _time_solution(*case[:2], _around_beam(case)[:n], e, b, LENGTH, clock=clock)


@pytest.mark.parametrize("ez, phase", [(0.6, None), (-0.05, None), (0.6, -30.0)])
@pytest.mark.parametrize("kind", KINDS)
def test_a_solenoid_around_an_accelerating_field(kind, ez, phase):
    """The steps come closer to the finest one of the 3-D table, a map given on the axis only to the integration in time
    through the fields it stands for, as fast as they should."""
    fine = _solenoid_around("3d_dkd", ez, phase, 6000) if kind.startswith("3d") else _around_truth(ez, phase)
    err = [np.sqrt(np.mean((_solenoid_around(kind, ez, phase, n) - fine)[:, :4] ** 2)) for n in (375, 750, 1500)]
    # (the clock of an RF map advances by the reference's speed at one end of the slice: first order in every step)
    first = kind != "3d_dkd" or phase is not None
    assert err[2] < (0.16 if kind != "3d_dkd" else 8e-3 if phase is not None else 8e-4), err
    assert err[0] > (1.8 if first else 3.6) * err[1] > (3.2 if first else 12.0) * err[2], err


@pytest.mark.parametrize("ez", [0.6, -0.05])
def test_a_solenoid_around_an_accelerating_gap_against_the_integration(ez):
    """The finest step of the test above against the integration in time through the fields of the 3-D table."""
    want = _around_truth(ez, None, curl=True, n=6)
    got = _solenoid_around("3d_dkd", ez, None, 6000)[:6]
    assert np.max(np.abs(want[:, :4] - _around_beam()[:6])) > 30.0
    np.testing.assert_allclose(got[:, :4], want[:, :4], atol=2e-3)                # mm, mrad
    np.testing.assert_allclose(got[:, 4], want[:, 4], atol=1e-8)                  # MeV


ON_AXIS = ("1d", "1d compiled", "superposed")    # the ways a map given on the axis only is tracked


@pytest.mark.parametrize("volts, species", [(0.02, PROTON), (-0.02, PROTON), (-0.02, H_MINUS)])
@pytest.mark.parametrize("kind", ON_AXIS)
def test_an_electrostatic_lens_gives_the_energy_back(kind, volts, species, monkeypatch):
    """A lens of +-20 kV, given on the axis only, inside a solenoid.  In its middle a particle has the energy of the
    potential V - (r^2/4) V'' at its place, behind it the energy it came with, whatever its path: the radial field of
    the map does work, and E_z has the part off the axis that belongs to it (without it some 100 eV are left)."""
    monkeypatch.setenv("LINAC_GEN_FIELDMAP1D_KERNEL", "1" if kind == "1d compiled" else "0")
    width, n, w = 40.0, 1500, 0.03
    z = np.linspace(0.0, LENGTH, 1201)
    fd = FieldMapData(z=z, frequency=0.0)
    fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=0.4 * _bz(z))
    fd.channels[Channel.STAT_E] = FieldChannel(
        geometry=1, z=z, Fz=volts * 1e3 * 2.0 * (z - CENTRE) / width ** 2 * np.exp(-((z - CENTRE) / width) ** 2))      # MV/m
    el = _of_kind(kind, FieldMap(name="L", length=LENGTH, field_data=fd, frequency=0.0, n_steps=n))
    b = _beam(species, w, _large_angles(n=60, seed=8, r=7.0, angle=30.0))
    el._step_idx = 0
    for i in range(n):
        el.track_rk4(b, LENGTH / n)
        if i == n // 2 - 1:
            r2 = b.particles[:, 0] ** 2 + b.particles[:, 2] ** 2
            middle = b.particles[:, 5] - species.charge * r2 / 4.0 * (-2.0 * volts / width ** 2)
            assert np.max(np.abs(b.particles[:, 5])) > 5e-4 and np.max(np.abs(middle)) < 2e-6
    assert not b.lost.any() and abs(b.ref.w_kin - w) < 1e-12
    assert np.max(np.abs(b.particles[:, 5])) < 1e-6                                # 1 eV


@pytest.mark.parametrize("kind", ["1d", "superposed"])
@pytest.mark.parametrize("phase", [90.0, -20.0])
def test_an_rf_gap_inside_a_solenoid_gives_more_energy_off_the_axis(phase, kind):
    """2.1 MeV H- in a gap of 0.1 MV given on the axis only, on the rising field and near its top: a particle off the
    axis gains by the field at its place, some 0.5 keV more or less than one on it."""
    want = _around_truth(2.5, phase, case=BUNCHER)[:, 4]
    got = _solenoid_around(kind, 2.5, phase, 3000, case=BUNCHER)[:, 4]
    assert np.std(want - want[0]) > 5e-4 and abs(got[0] - want[0]) < 5e-6          # MeV
    assert np.sqrt(np.mean(((got - got[0]) - (want - want[0])) ** 2)) < 5e-7


@pytest.mark.parametrize("way", ["setting off", "matrix probe"])
@pytest.mark.parametrize("kind", ON_AXIS)
def test_the_small_angle_push_keeps_the_field_on_the_axis(kind, way, monkeypatch):
    """With --one-matrix, and for the particles that give the envelope its matrices, E_z of a map given on the axis only
    is the same at every radius and the radial field does no work, forward and backward: every particle of one energy
    keeps the energy of the one on the axis."""
    monkeypatch.setenv("LINAC_GEN_FIELDMAP1D_KERNEL", "1" if kind == "1d compiled" else "0")
    z = np.linspace(0.0, LENGTH, 601)
    fd = FieldMapData(z=z, frequency=0.0)
    fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=0.4 * _bz(z))
    fd.channels[Channel.STAT_E] = FieldChannel(geometry=1, z=z, Fz=_bell(0.3, z, 40.0)[0])
    n = 200
    el = _of_kind(kind, FieldMap(name="L", length=LENGTH, field_data=fd, frequency=0.0, n_steps=n))
    b = _beam(PROTON, 0.03, _large_angles(n=30, seed=8, r=7.0, angle=30.0))
    b.linear_probe = way == "matrix probe"
    with momentum.setting(way == "matrix probe"):
        refs = _there(el, b, n)
        assert b.ref.w_kin > 0.045 and np.max(np.abs(b.particles[:, 5])) < 1e-13
        _back(el, b, refs)
    assert np.max(np.abs(b.particles[:, 5])) < 1e-13


def test_electric_kicks_are_exact_and_undone_by_the_same_kick():
    """One slice of the transverse field: p_z stays to rounding, the total energy and the momentum along the field turn by
    k = q E dz / p_z, to 1e-5 of it for a kick as large as p_z; a kick and its negative cancel; so do an axial kick and
    its negative, whose size is exact in one slice.  A particle at the limit is left there."""
    rng = np.random.default_rng(4)
    n, mass, w = 500, PROTON.mass, 0.03
    xp, yp = rng.uniform(-400.0, 400.0, (2, n))
    off = rng.uniform(-5e-3, 5e-3, n)
    ex, ey, ez = rng.uniform(-1e-3, 1e-3, (3, n))

    def momenta(a, b, o):                                          # p_x, p_y, p_z, the total energy
        pt = np.sqrt((w + o) * (w + o + 2.0 * mass))
        r = np.sqrt(1.0 + (a * a + b * b) * 1e-6)
        return pt * a * 1e-3 / r, pt * b * 1e-3 / r, pt / r, w + o + mass
    px, py, pz, total = momenta(xp, yp, off)
    a, b, o = fm_mod.electric_kick(xp, yp, off, ex, ey, w, mass)
    qx, qy, qz, total1 = momenta(a, b, o)
    np.testing.assert_allclose(qz, pz, rtol=1e-12)
    field = np.hypot(ex, ey)
    along, along1 = (px * ex + py * ey) / field, (qx * ex + qy * ey) / field
    np.testing.assert_allclose(qx * ey - qy * ex, px * ey - py * ex, atol=1e-14)        # across the field: unchanged
    np.testing.assert_allclose(np.arctanh(along1 / total1) - np.arctanh(along / total),
                               field / pz, rtol=1e-9)
    back = fm_mod.electric_kick(a, b, o, -ex, -ey, w, mass)
    np.testing.assert_allclose(back[:2], [xp, yp], atol=1e-10)
    np.testing.assert_allclose(back[2], off, atol=1e-16)

    a, b, stop = fm_mod.axial_kick(xp, yp, off, ez, w, mass)
    qx, qy, _, total1 = momenta(a, b, off + ez)
    assert not stop.any()
    np.testing.assert_allclose([qx, qy], [px, py], rtol=1e-12)
    np.testing.assert_allclose(fm_mod.axial_kick(a, b, off + ez, -ez, w, mass)[:2], [xp, yp], atol=1e-10)

    one = np.ones(1)
    a, b, o = fm_mod.electric_kick(1e6 * one, 0.0 * one, 0.0 * one, 1e-3 * one, 1e-3 * one, w, mass)
    assert a[0] == 1e6 and b[0] == 0.0 and o[0] == 0.0
    p = np.sqrt(w * (w + 2.0 * mass))
    for k, tol in ((0.3, 1e-8), (1.0, 2e-5), (2.0, 2e-3), (4.0, 0.5)):
        a, b, o = fm_mod.electric_kick(0.0 * one, 0.0 * one, 0.0 * one, k * p * one, 0.0 * one, w, mass)
        assert (w + o[0] + mass) / (w + mass) == pytest.approx(np.cosh(k), rel=tol)
        assert a[0] * 1e-3 * p / (w + mass) == pytest.approx(np.sinh(k), rel=tol) and b[0] == 0.0
    a, b, o = fm_mod.electric_kick(0.0 * one, 5.0 * one, 0.0 * one, 5.0 * p * one, 0.0 * one, w, mass)
    assert fm_mod.turned_back(a, b).all() and o[0] == 0.0                         # more than one slice can follow


@pytest.mark.parametrize("over", ["far", "just"])
@pytest.mark.parametrize("kind", ["forward dkd", "backward kd"])
def test_a_particle_at_the_limit_of_the_kick_stays_there(kind, over):
    """The sideways kick takes a particle to the limit of a slice: it is lost there, with the energy it came with, also
    where the magnetic field of the same slice would turn it on to a finite slope.  Just over the limit (a kick of
    4.8 p_z on a particle with a slope of 0.9): the turn may leave it so much more p_z that the second half of a
    drift-kick-drift kick alone would not take it there again."""
    rng = np.random.default_rng(9)
    n, w, m = 300, 0.05, ELECTRON.mass
    p = np.sqrt(w * (w + 2.0 * m))
    zero = np.zeros(n)
    y1 = zero if over == "far" else np.full(n, 900.0)
    kick = 15.0 * p if over == "far" else 4.8 * p / np.sqrt(1.0 + 0.9**2)
    B = rng.uniform(-1.0, 1.0, (3, n)) * p / C                                    # turns of up to 1 rad, kicks of up to p
    E = (np.full(n, -kick * (2.0 if kind == "forward dkd" else 1.0)), zero, zero)
    if kind == "forward dkd":
        xp, yp, off = fm_mod.exact_kick_mid(zero, y1, zero, E, B, ELECTRON.charge, 1.0, m, w)
    else:
        xp, yp, off = fm_mod.exact_unkick(zero, y1, zero, E, B, ELECTRON.charge, 1.0, m, w, 0.0)
    assert fm_mod.turned_back(xp, yp).all() and np.all(off == 0.0)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("n", [1, 3, 20])
@pytest.mark.parametrize("kind", KINDS)
def test_an_electron_does_not_come_out_below_no_energy(kind, n, compiled, monkeypatch):
    """20 MV/m over 200 mm stop a 50 keV electron beside a 5 MeV one, in one slice as in many: a slice that takes more
    than twice its total energy would leave it a momentum again, the one of a negative energy."""
    from linac_gen.elements import field_map_3d as f3
    monkeypatch.setattr(f3, "_USE_STEP", compiled and f3._kd_step is not None)
    monkeypatch.setenv("LINAC_GEN_FIELDMAP1D_KERNEL", "1" if compiled else "0")
    L = 200.0
    if kind.startswith("3d"):
        el = _of_kind(kind, FieldMap3D(name="B", length=L, field_data=_grid_map(L, bz=1e-3, e=(0.0, 0.0, 20.0)), frequency=0.0,
                                       n_steps=n))
    else:
        z = np.array([0.0, 0.5 * L, L])
        fd = FieldMapData(z=z, frequency=0.0)
        fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=np.full(3, 1e-3))
        fd.channels[Channel.STAT_E] = FieldChannel(geometry=1, z=z, Fz=np.full(3, 20.0))
        el = _of_kind(kind, FieldMap(name="B", length=L, field_data=fd, frequency=0.0, n_steps=n))
    b = _beam(ELECTRON, 5.0, np.array([[1.0, 5.0, 0.0, 0.0], [1.0, 5.0, 0.0, 0.0]]), np.array([0.0, 0.05 - 5.0]))
    _track(el, b, n)
    assert b.lost.tolist() == [False, True]
    assert b.ref.w_kin == pytest.approx(1.0, rel=1e-12)
    assert b.loss_table["energy"][0] == pytest.approx(0.05, rel=1e-9) and b.loss_table["s"][0] == pytest.approx(L / n)


@pytest.mark.parametrize("kind", KINDS)
def test_a_particle_stopped_by_the_field_is_lost_there(kind):
    """An axial field takes 5 keV over 100 mm: the 30 keV reference goes on, particles of some 2 and 3 keV stop after
    40 and 60 mm (one with a slope of 0.5 earlier, when the energy of its motion along z is used up) and are lost there,
    with the energy they had in front of the slice that stops them (10 eV), not one below nothing."""
    L, n, w = 100.0, 500, 0.03
    bz = 1e-3
    if kind.startswith("3d"):
        el = _of_kind(kind, FieldMap3D(name="B", length=L, field_data=_grid_map(L, bz=bz, e=(0.0, 0.0, -0.05)), frequency=0.0,
                                       n_steps=n))
    else:
        z = np.array([0.0, 0.5 * L, L])
        fd = FieldMapData(z=z, frequency=0.0)
        fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=np.full(3, bz))
        fd.channels[Channel.STAT_E] = FieldChannel(geometry=1, z=z, Fz=np.full(3, -0.05))
        el = _of_kind(kind, FieldMap(name="B", length=L, field_data=fd, frequency=0.0, n_steps=n))
    P = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 500.0], [1.0, 10.0, 1.0, 0.0]])
    b = _beam(PROTON, w, P, np.array([-0.028003, -0.027004, -0.027, 0.0]))
    _track(el, b, n)
    assert b.lost.tolist() == [True, True, True, False]
    assert np.all(np.isfinite(b.particles))
    table = np.sort(b.loss_table, order="particle_id")
    np.testing.assert_allclose(table["s"], [40.0, 60.0, 60.0 / 1.25], atol=0.5)
    np.testing.assert_allclose(table["energy"], [7e-6, 6e-6, 0.003 * 0.2], rtol=0.02)
    np.testing.assert_allclose(table["x"][:2], [1.0, 0.0], atol=0.02)
    np.testing.assert_allclose(table["y"][:2], [0.0, 2.0], atol=0.02)
    assert abs(table["y"][2]) > 30.0


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("kind", ["3d", "3d_dkd", "superposed"])
def test_a_kick_that_a_slice_cannot_follow_is_a_loss(kind, compiled, monkeypatch):
    """A particle of 1 ueV in a transverse field that gives it 140 p_z c in one slice: it is taken as turned to 90
    degrees, with the energy it had, and the others go on."""
    from linac_gen.elements import field_map_3d as f3
    monkeypatch.setattr(f3, "_USE_STEP", compiled and f3._kd_step is not None)
    L, n, w = 20.0, 10, 0.03
    el = _of_kind(kind, FieldMap3D(name="B", length=L, field_data=_grid_map(L, bz=1e-3, e=(3.0, -1.0, 0.0)), frequency=0.0,
                                   n_steps=n))
    b = _beam(PROTON, w, np.zeros((3, 4)), np.array([0.0, 1e-12 - w, 1e-3]))
    _track(el, b, n)
    assert b.lost.tolist() == [False, True, False]
    assert np.all(np.isfinite(b.particles))
    assert b.loss_table["energy"][0] == pytest.approx(1e-12, abs=1e-17) and b.loss_table["s"][0] == L / n
    assert np.all(b.particles[[0, 2], 1] > 900.0)


@pytest.mark.parametrize("kind", ["1d", "3d"])
def test_compiled_step_with_strong_fields_gives_the_same_bits(kind, monkeypatch):
    """Static and RF fields together, some of the particles stopped, turned back, slower than nothing or not finite."""
    pytest.importorskip("torch")
    pytest.importorskip("linac_gen._fieldmap_kernels")
    from linac_gen.elements import field_map_3d as f3
    n, L = 60, 120.0
    z = np.linspace(0.0, L, 41)
    s = np.sin(np.pi * z / L)
    rng = np.random.default_rng(31)
    P = _large_angles(n=400, seed=30, r=12.0, angle=400.0)
    P[:4] = [[1.0, np.nan, 0.0, 0.0], [1.0, np.inf, 0.0, 0.0], [np.nan, 0.0, 1.0, 0.0], [1.0, 2e6, 0.0, 0.0]]
    dW = rng.uniform(-0.03, 0.03, len(P))
    dW[4:6] = [-0.03, -0.05]

    def run(compiled):
        fd = FieldMapData(z=z, frequency=162.5)
        if kind == "1d":
            for c, amp in ((Channel.STAT_B, 0.2), (Channel.STAT_E, -0.15), (Channel.RF_B, 0.02)):
                fd.channels[c] = FieldChannel(geometry=1, z=z, Fz=amp * s)
            el = FieldMap(name="S", length=L, field_data=fd, frequency=162.5, phase=20.0, n_steps=n)
        else:
            x = y = np.linspace(-90.0, 90.0, 4)
            for c, amp in ((Channel.STAT_B, 0.2), (Channel.STAT_E, 0.3), (Channel.RF_E, 0.3), (Channel.RF_B, 0.02)):
                f = np.random.default_rng(int(1e3 * amp)).normal(size=(3, 4, 4, 1)) * amp * s
                fd.channels[c] = FieldChannel(geometry=7, z=z, x=x, y=y, Fx=f[0], Fy=f[1], Fz=f[2])
            el = FieldMap3D(name="S", length=L, field_data=fd, frequency=162.5, phase=20.0, n_steps=n)
        monkeypatch.setenv("LINAC_GEN_FIELDMAP1D_KERNEL", "1" if compiled else "0")
        monkeypatch.setattr(f3, "_USE_STEP", compiled and f3._kd_step is not None)
        b = _beam(PROTON, 0.03, P, dW)
        with np.errstate(all="ignore"):
            _track(el, b, n)
        return b
    a, b = run(False), run(True)
    stopped = a.particles[a.lost][:, 1] == 1e6
    assert np.count_nonzero(stopped) > 5 and 30 < np.count_nonzero(a.lost) < 380
    assert np.array_equal(a.lost, b.lost)
    assert np.array_equal(a.loss_table, b.loss_table)
    same = (_bits(a.particles) == _bits(b.particles)) | (np.isnan(a.particles) & np.isnan(b.particles))
    assert same.all()


# ---------------------------------------------------------------------------------------------- backwards
def _there(el, b, n):
    """Forward through ``el`` in n slices; the reference in front of each."""
    el._step_idx = 0
    if hasattr(el, "_z_cursor"):
        el._z_cursor = 0.0
    if hasattr(el, "_z_history"):
        del el._z_history[:]
    refs = []
    for _ in range(n):
        refs.append(b.ref.copy())
        el.track_rk4(b, el.length / n)
    return refs


def _back(el, b, refs):
    for i in range(len(refs) - 1, -1, -1):
        el.untrack_rk4(b, el.length / len(refs), refs[i], i)


@pytest.mark.parametrize("species, w", [(PROTON, 0.03), (H_MINUS, 2.1), (ELECTRON, 0.05), (ELECTRON, 5.0)])
@pytest.mark.parametrize("dkd", [False, True])
def test_backward_step_with_strong_electric_fields(species, w, dkd):
    """All six components, with an electric force as strong as the magnetic one: every particle that arrives comes back
    to where it started, and nobody is lost on the way back only."""
    n, L = 60, 120.0
    p = np.sqrt(w * (w + 2.0 * species.mass))
    pv = p * p / (w + species.mass)
    b3 = np.array([0.1, -0.15, 0.6]) * p / (0.1 * C)                 # some 0.1 to 0.6 rad over 100 mm
    e3 = np.array([-0.3, 0.2, 0.25]) * pv / 0.1
    el = _of_kind("3d_dkd" if dkd else "3d", FieldMap3D(
        name="B", length=L, field_data=_grid_map(L, *b3, half=900.0, e=tuple(e3)), frequency=0.0, n_steps=n))
    P = _large_angles(n=300, seed=19, r=5.0, angle=700.0)
    dW = np.random.default_rng(20).uniform(-0.2, 0.2, len(P)) * w
    b = _beam(species, w, P, dW)
    start = b.particles.copy()
    refs = _there(el, b, n)
    lost = b.lost.copy()
    assert np.count_nonzero(~lost) > 200 and np.max(np.abs(b.particles[~lost, 1] - start[~lost, 1])) > 300.0
    _back(el, b, refs)
    assert np.array_equal(b.lost, lost)
    slope = np.hypot(*b.particles[~lost][:, [1, 3]].T)
    np.testing.assert_allclose(b.particles[~lost, :4], start[~lost, :4], atol=1e-6)
    assert slope.max() > 700.0
    np.testing.assert_allclose(b.particles[~lost, 5], start[~lost, 5], atol=1e-11 * w)


@pytest.mark.parametrize("electric", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_backward_step_undoes_the_forward_step(kind, electric):
    """Slice by slice back to the start, large angles and different energies included, to rounding."""
    n = 300
    P = _large_angles(n=80, seed=12, angle=80.0)
    dW = np.linspace(-1e-3, 1e-3, len(P))
    el = _solenoid(kind, n, electric)
    b = _beam(H_MINUS, 0.03, P, dW)
    start = b.particles.copy()
    refs = _there(el, b, n)
    assert np.max(np.abs(b.particles[:, 1] - start[:, 1])) > 20.0
    assert (abs(b.ref.w_kin - 0.03) > 1e-3) is electric
    _back(el, b, refs)
    np.testing.assert_allclose(b.particles[:, :4], start[:, :4], atol=2e-10)
    np.testing.assert_allclose(b.particles[:, 5], start[:, 5], atol=1e-15)


@pytest.mark.parametrize("kind", KINDS)
def test_back_from_a_beam_given_at_the_exit(kind):
    """A beam given behind the solenoid and followed back: the particles that can have come through arrive as given
    when they are tracked forward again; the ones that cannot (the radial field of the 1-D map grows without end, a 3
    keV particle far out is reflected) are lost on the way back, with the map's name, and nothing is infinite."""
    n, w = 600, 0.003
    el = _solenoid(kind, n)
    refs = _there(el, _beam(H_MINUS, w, np.zeros((1, 4))), n)
    given = np.random.default_rng(6).normal(size=(1000, 4)) * [12.0, 150.0, 12.0, 150.0]
    b = _beam(H_MINUS, w, given)
    _back(el, b, refs)
    if kind in ("1d", "superposed"):
        assert 50 < np.count_nonzero(b.lost) < 700
        table = b.loss_table
        assert set(table["element_name"]) == {el.name} and np.all((table["s"] > 0.0) & (table["s"] < LENGTH))
    assert np.all(np.isfinite(b.particles))
    again = _beam(H_MINUS, w, b.particles[~b.lost, :4])
    _there(el, again, n)
    assert not again.lost.any()
    np.testing.assert_allclose(again.particles[:, :4], given[~b.lost], atol=2e-5)


@pytest.mark.parametrize("kind", ["3d", "3d_dkd", "superposed"])
def test_nobody_comes_through_a_strong_transverse_field(kind):
    """30 keV protons in 0.32 T run on circles of 79 mm: none gets to the end of 200 mm along z, and none can have come
    from there.  All are lost, forward and backward, where they stop going along z -- also in the drift-kick-drift
    step, whose second half-kick can turn a stopped particle on."""
    P = np.random.default_rng(3).normal(size=(1000, 4)) * [0.0, 20.0, 0.0, 20.0]
    for n, left in ((200, 5), (1000, 0)):
        el = _of_kind(kind, FieldMap3D(name="B", length=200.0, field_data=_grid_map(200.0, by=0.3, bz=0.1, half=500.0),
                                       frequency=0.0, n_steps=n))
        refs = _there(el, _beam(PROTON, 0.03, np.zeros((1, 4))), n)
        for backward in (False, True):
            b = _beam(PROTON, 0.03, P)
            _back(el, b, refs) if backward else _there(el, b, n)
            assert np.count_nonzero(~b.lost) <= left
            table = b.loss_table
            assert set(table["element_name"]) == {el.name}
            turn = table["s"] if not backward else 200.0 - table["s"]
            assert abs(np.median(turn) - 85.0) < 3.0
            # recorded a circle's radius off the axis, not where a drift with a slope of 1000 would take them
            assert abs(np.median(np.hypot(table["x"], table["y"])) - 82.0) < 3.0
            assert np.all(np.isfinite(b.particles))


@pytest.mark.parametrize("kind", KINDS)
def test_a_loss_on_the_way_back_has_the_energy_of_its_place(kind):
    """A beam given behind a solenoid whose map also accelerates, 3 to 33 keV: a particle that cannot have come through is
    recorded with the energy it has where it turns (3 keV and 0.1 MV/m times the way in), not with one counted from the
    reference at the exit."""
    n, w, ez = 600, 0.003, 0.1
    z = np.linspace(0.0, LENGTH, 3001)
    fd = FieldMapData(z=z, frequency=0.0)
    if kind.startswith("3d"):
        x = np.linspace(-400.0, 400.0, 5)                          # wide enough to turn particles back
        X, Y, Z = np.meshgrid(x, x, z, indexing="ij")
        fd.channels[Channel.STAT_B] = FieldChannel(
            geometry=7, z=z, x=x, y=x, Fx=-0.5 * X * _dbz(Z), Fy=-0.5 * Y * _dbz(Z), Fz=_bz(Z))
        fd.channels[Channel.STAT_E] = FieldChannel(geometry=7, z=z, x=x, y=x, Fx=0.0 * X, Fy=0.0 * X, Fz=0.0 * X + ez)
    else:
        fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=z, Fz=_bz(z))
        fd.channels[Channel.STAT_E] = FieldChannel(geometry=1, z=z, Fz=np.full(len(z), ez))
    cls = FieldMap3D if kind.startswith("3d") else FieldMap
    el = _of_kind(kind, cls(name="S", length=LENGTH, field_data=fd, frequency=0.0, n_steps=n))
    refs = _there(el, _beam(PROTON, w, np.zeros((1, 4))), n)
    given = np.random.default_rng(6).normal(size=(2000, 4)) * [10.0, 250.0, 10.0, 250.0]
    b = _beam(PROTON, w + ez * LENGTH * 1e-3, given)                # beam.ref stands at the exit all the way
    b.ref.s = LENGTH
    _back(el, b, refs)
    table = b.loss_table
    assert 30 < len(table) < 1970
    np.testing.assert_allclose(table["energy"], w + ez * table["s"] * 1e-3, atol=2.0 * ez * LENGTH / n * 1e-3)


def test_the_backtracker_says_how_many_cannot_have_come_through():
    """Through the real entry: a beam given at the exit of a line with a solenoid map."""
    from linac_gen.core.lattice import Lattice
    from linac_gen.elements.drift import Drift
    from linac_gen.tracking.backtrack import BacktrackWarning, backtrack_distribution
    from linac_gen.tracking.tracker import Tracker
    line = Lattice()
    for el in (Drift("D1", length=30.0), _solenoid("1d", 300), Drift("D2", length=20.0)):
        line.add(el)
    given = np.random.default_rng(6).normal(size=(500, 4)) * [12.0, 150.0, 12.0, 150.0]

    def at_exit():
        b = _beam(H_MINUS, 0.003, np.zeros((500, 4)))
        Tracker(line, b).run()                                     # the reference at the exit; the particles on the axis
        assert not b.lost.any()
        b.particles[:, :4] = given
        return b
    b = at_exit()
    with pytest.warns(BacktrackWarning, match=r"(\d+) of 500 particles cannot have come through .*'S'"):
        backtrack_distribution(line, b, ReferenceParticle(species=H_MINUS, w_kin=0.003, frequency=162.5))
    assert 20 < np.count_nonzero(b.lost) < 400
    table = b.loss_table
    assert set(table["element_name"]) == {"S"} and np.all((table["s"] > 30.0) & (table["s"] < 330.0))
    again = _beam(H_MINUS, 0.003, b.particles[~b.lost, :4])
    Tracker(line, again).run()
    np.testing.assert_allclose(again.particles[~again.lost, :4], given[~b.lost][~again.lost], atol=2e-5)
    assert np.count_nonzero(again.lost) == 0


# ---------------------------------------------------------------------------------------------- particles turned back
@pytest.mark.parametrize("kind", KINDS)
def test_a_particle_turned_back_is_lost_where_it_turns(kind):
    """A strong field reflects a particle far from the axis (a magnetic mirror).  It has no slope then and does not
    reach the exit: it is recorded as lost there, finite, and the others go on as without it."""
    n, w = 600, 0.0005
    P = np.array([[1.0, 2.0, 3.0, 4.0], [14.7, 88.0, -9.7, 86.0], [0.5, -20.0, 2.0, 10.0], [15.8, -145.3, 11.3, 99.5]])
    b = _beam(H_MINUS, w, P)
    _track(_solenoid(kind, n), b, n)
    assert b.lost.tolist() == [False, True, False, True]
    assert np.all(np.isfinite(b.particles))
    table = b.loss_table
    assert set(table["element_name"]) == {_solenoid(kind, n).name}
    assert sorted(table["particle_id"].tolist()) == [1, 3]
    assert np.all((table["s"] > 90.0) & (table["s"] < CENTRE))     # where the field still rises: a mirror
    assert np.all(np.hypot(table["x"], table["y"]) < 60.0)         # where it was, before the step's drift
    alone = _beam(H_MINUS, w, P[[0, 2]])
    _track(_solenoid(kind, n), alone, n)
    np.testing.assert_array_equal(b.particles[[0, 2]], alone.particles)


@pytest.mark.parametrize("kind", KINDS)
def test_a_slope_of_a_thousand_counts_as_turned_back(kind):
    """Only there (89.94 degrees) a particle is taken off; a slope of 900 is tracked on, its length kept."""
    P = np.zeros((4, 4))
    P[:, 1] = [3e3, 3e4, 9e5, 1.2e6]
    if kind.startswith("3d"):
        el = _of_kind(kind, FieldMap3D(name="B", length=1.0, field_data=_grid_map(1.0, bz=1e-3), frequency=0.0))
    else:
        fd = FieldMapData(z=np.array([0.0, 0.5, 1.0]), frequency=0.0)
        fd.channels[Channel.STAT_B] = FieldChannel(geometry=1, z=fd.z, Fz=np.full(3, 1e-3))
        el = _of_kind(kind, FieldMap(name="B", length=1.0, field_data=fd, frequency=0.0))
    b = _beam(PROTON, 0.03, P)
    el._step_idx = 0
    el.track_rk4(b, 1e-4)
    assert b.lost.tolist() == [False, False, False, True]
    np.testing.assert_allclose(np.hypot(b.particles[:3, 1], b.particles[:3, 3]), P[:3, 1], rtol=1e-8)


@pytest.mark.parametrize("kind", ["1d", "3d"])
def test_compiled_step_loses_the_same_particles(kind, monkeypatch):
    from linac_gen.elements import field_map_3d as f3
    n, w = 600, 0.0005
    P = _large_angles(n=400, seed=21, r=16.0, angle=250.0)

    def run(compiled):
        monkeypatch.setenv("LINAC_GEN_FIELDMAP1D_KERNEL", "1" if compiled else "0")
        monkeypatch.setattr(f3, "_USE_STEP", compiled and f3._kd_step is not None)
        b = _beam(H_MINUS, w, P)
        _track(_solenoid(kind, n), b, n)
        return b
    a, b = run(False), run(True)
    assert 20 < np.count_nonzero(a.lost) < 380
    assert np.array_equal(a.lost, b.lost)
    assert np.array_equal(a.loss_table, b.loss_table)
    assert np.array_equal(_bits(a.particles), _bits(b.particles))
