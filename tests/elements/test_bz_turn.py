"""The B_z turn of static magnetic field maps is an exact rotation (2026-12-14).

Every field-map step (FieldMap, FieldMap3D kick-drift and drift-kick-drift,
SuperposedFieldMap, and the compiled kd_step / fm1d_step) used to turn the
angles with the explicit kick x' += theta y', y' -= theta x', which also
stretches (x', y') by sqrt(1 + theta**2) every slice: a first-order error that
adds up through a solenoid (an H- LEBT: eps_n,y at the RFQ entrance moved
by 2.3 % between the 0.2 mm step and zero step).  Maps with a static
magnetic channel now turn the angles with the Cayley (Boris) rotation of
field_map.bz_turn; maps with electric and RF channels only keep the explicit
kick bit for bit (tests/elements/fixtures/fieldmap_matrix_baseline.npz: 54
arrays of its solenoid elements were re-pinned; the other 284 -- every RF
element's, and the solenoid elements' walk-state arrays -- are unchanged).

Measured 2026-12-14 (3 MeV protons; the numbers each test pins sit 50x or
more below the old code and 3x or more above the new):
  uniform B_z = 1 T, 150 steps of 2 mm: |(x', y')| moves by 4.8e-3 (old),
    1.0e-14 (new), every path;
  a complete solenoid (1 T peak, 0 at both ends, div B = 0), 300 steps:
    per particle |change of x y' - y x'| 0.096 mm mrad (old), 7.6e-7 (new,
    1-D map and cluster), 4.6e-4 (new, 3-D grid: its trilinear field is not
    exactly divergence free).
Since 2026-12-26 the push with each particle's own momentum follows the exact
equation of motion (field_map.static_b_step).  What a solenoid keeps is then
(x p_y - y p_x) / p, for any angle: it changes by 2.6e-6 mm mrad here (1-D
map, cluster), x y' - y x' by 3.2e-4 mm mrad; for 30 keV H- the first changes
by 6e-6 of itself, the second by 2e-4 of itself.  The one-matrix push has the
small-angle equation and keeps x y' - y x' as before.
"""
import warnings

import numpy as np
import pytest

from linac_gen.core import momentum
from linac_gen.core.beam import Beam
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements import field_map_3d as f3
from linac_gen.elements.drift import Drift
from linac_gen.elements.field_map import FieldMap, bz_turn, has_static_b
from linac_gen.elements.field_map_3d import FieldMap3D
from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.io.field_map_data import FieldChannel, FieldMapData
from linac_gen.io.tracewin_geom import Channel

# ---------------------------------------------------------------------------
# synthetic maps: a 1 T solenoid, flat or zero at both ends (div B = 0)
# ---------------------------------------------------------------------------
L = 300.0


def _profile(z, flat):
    if flat:
        return np.ones_like(z), np.zeros_like(z)
    return 0.5 - 0.5 * np.cos(2 * np.pi * z / L), (np.pi / L) * np.sin(2 * np.pi * z / L)


def _sol_1d(flat, bz=1.0, nz=601):
    z = np.linspace(0.0, L, nz)
    return FieldMapData(z=z, Bz=bz * _profile(z, flat)[0], symmetry="1d")


def _sol_3d(flat, bz=1.0, nz=601, half=20.0, n=41):
    """the paraxial field of _sol_1d on a 3-D grid: Bz(z), Bx = -x/2 Bz',
    By = -y/2 Bz' (linear in x and y, so trilinear interpolation keeps it)"""
    z = np.linspace(0.0, L, nz)
    prof, dprof = _profile(z, flat)
    x = np.linspace(-half, half, n)
    X, Y, _ = np.meshgrid(x, x, z, indexing="ij")
    fd = FieldMapData(z=z, frequency=0.0)
    fd.channels[Channel.STAT_B] = FieldChannel(
        geometry=7, x=x, y=x.copy(), z=z,
        Fx=-0.5 * X * bz * dprof[None, None, :],
        Fy=-0.5 * Y * bz * dprof[None, None, :],
        Fz=np.broadcast_to(bz * prof, X.shape).copy())
    return fd


def _ref():
    return ReferenceParticle(species=PROTON, w_kin=3.0, frequency=352.21)


def _beam(n=400, seed=5):
    b = Beam(ref=_ref(), n_particles=n, current=0.0)
    rng = np.random.default_rng(seed)
    for j, s in enumerate([2.0, 3.0, 2.0, 3.0]):
        b.particles[:, j] = rng.normal(0.0, s, n)
    return b


PATHS = ["fm1d", "fm1d_numpy", "fm3d_kd", "fm3d_kd_numpy", "fm3d_dkd", "cluster"]


def _element(path, flat, n_steps):
    if path.startswith("fm1d"):
        return FieldMap("S", length=L, field_data=_sol_1d(flat), n_steps=n_steps)
    if path.startswith("fm3d"):
        el = FieldMap3D("S", length=L, field_data=_sol_3d(flat), n_steps=n_steps)
        if path == "fm3d_dkd":
            el.integrator_kind = "dkd"
        return el
    return SuperposedFieldMap("SUP", [(0.0, FieldMap("c", length=L, field_data=_sol_1d(flat),
                                                     n_steps=n_steps))])


def _walk(path, flat, n_steps, monkeypatch):
    if path == "fm1d_numpy":
        monkeypatch.setenv("LINAC_GEN_FIELDMAP1D_KERNEL", "0")
    if path == "fm3d_kd_numpy":
        monkeypatch.setattr(f3, "_USE_STEP", False)
    el = _element(path, flat, n_steps)
    el.reset_run_state()
    b = _beam()
    p0 = b.particles.copy()
    for _ in range(n_steps):
        el.track_rk4(b, L / n_steps)
    return p0, b.particles.copy()


def _ang_mom(p, each):
    """What a solenoid gives back to each particle (Busch's theorem), mm mrad: (x p_y - y p_x) / p; with the
    small-angle equation of the one-matrix push (each = False) x y' - y x'."""
    w = np.sqrt(1.0 + (p[:, 1] * 1e-3) ** 2 + (p[:, 3] * 1e-3) ** 2) if each else 1.0
    return (p[:, 0] * p[:, 3] - p[:, 2] * p[:, 1]) / w


# ---------------------------------------------------------------------------
def test_bz_turn_is_an_exact_rotation():
    th = np.concatenate([np.linspace(-0.5, 0.5, 2001), [1e-12, -3e-9, 2.0, -7.0]])
    c, s = bz_turn(th)
    assert np.max(np.abs(c * c + s * s - 1.0)) < 1e-15     # a few ulp of 1.0
    np.testing.assert_allclose(np.arctan2(s, c), 2.0 * np.arctan(0.5 * th), rtol=1e-13, atol=1e-16)
    small = np.abs(th) <= 0.05                      # (c, s) -> (cos, sin) to third order
    assert np.max(np.abs(np.arctan2(s, c)[small] - th[small]) - np.abs(th[small]) ** 3 / 12.0) < 1e-12
    assert bz_turn(0.0) == (1.0, 0.0)


def test_only_static_magnetic_channels_take_the_rotation():
    assert has_static_b([Channel.STAT_B])
    assert has_static_b([Channel.RF_E, Channel.STAT_B])
    assert not has_static_b([Channel.RF_E, Channel.RF_B])
    assert not has_static_b([Channel.STAT_E])
    assert not has_static_b([])


@pytest.mark.parametrize("path", PATHS)
def test_uniform_bz_keeps_the_length_of_the_angles(path, monkeypatch):
    p0, p1 = _walk(path, True, 150, monkeypatch)
    r0, r1 = np.hypot(p0[:, 1], p0[:, 3]), np.hypot(p1[:, 1], p1[:, 3])
    assert np.max(np.abs(r1 / r0 - 1.0)) < 1e-12          # old explicit kick: 4.8e-3


@pytest.mark.parametrize("each", [True, False], ids=["own_momentum", "one_matrix"])
@pytest.mark.parametrize("path", PATHS)
def test_busch_through_a_complete_solenoid(path, each, monkeypatch):
    """B_z = 0 at both ends and div B = 0: each particle's angular momentum
    comes back (Busch's theorem) up to the step and the field model."""
    with momentum.setting(each):
        p0, p1 = _walk(path, False, 300, monkeypatch)
    tol = 2e-3 if path.startswith("fm3d") else 1e-5     # old explicit kick: 0.096 everywhere
    assert np.max(np.abs(_ang_mom(p1, each) - _ang_mom(p0, each))) < tol


@pytest.mark.parametrize("each", [True, False], ids=["own_momentum", "one_matrix"])
@pytest.mark.parametrize("path", ["fm1d", "fm3d_kd", "cluster"])
def test_busch_holds_for_h_minus_too(path, each, monkeypatch):
    """the turn changes sign with the charge (H-, 30 keV as in a LEBT, 0.27 T peak)"""
    from linac_gen.core.particle import H_MINUS
    if path == "fm1d":
        el = FieldMap("S", length=L, field_data=_sol_1d(False, bz=0.27), n_steps=300)
    elif path == "fm3d_kd":
        el = FieldMap3D("S", length=L, field_data=_sol_3d(False, bz=0.27), n_steps=300)
    else:
        el = SuperposedFieldMap("SUP", [(0.0, FieldMap("c", length=L, field_data=_sol_1d(False, bz=0.27),
                                                       n_steps=300))])
    el.reset_run_state()
    b = Beam(ref=ReferenceParticle(species=H_MINUS, w_kin=0.03, frequency=162.5), n_particles=400, current=0.0)
    rng = np.random.default_rng(11)
    for j, s in enumerate([2.0, 10.0, 2.0, 10.0]):
        b.particles[:, j] = rng.normal(0.0, s, 400)
    p0 = b.particles.copy()
    with momentum.setting(each):
        for _ in range(300):
            el.track_rk4(b, L / 300)
    change = {q: np.max(np.abs(_ang_mom(b.particles, q) - _ang_mom(p0, q))) / np.max(np.abs(_ang_mom(p0, q)))
              for q in (True, False)}
    assert change[each] < (2e-3 if path == "fm3d_kd" else 2e-5)
    if path != "fm3d_kd":                              # the angles are large enough to tell the two equations apart
        assert change[not each] > 1e-4


@pytest.mark.parametrize("path", ["fm1d", "fm3d_kd"])
def test_compiled_and_numpy_steps_agree_bit_for_bit(path, monkeypatch):
    from linac_gen.elements import field_map as fm1
    if path == "fm3d_kd" and not f3.fused_step_available():
        pytest.skip("compiled kd_step not available")
    if path == "fm1d" and fm1._fm1d_lookup() is None:
        pytest.skip("compiled fm1d_step not available")
    turns = []                                 # a spy: the compiled step ran, with turn=True

    def spied(real):
        return lambda *a, **k: (turns.append(k.get("turn", False)), real(*a, **k))[1]
    if path == "fm1d":
        monkeypatch.setattr(fm1, "_fm1d_kernel", spied(fm1._fm1d_lookup()))
    else:
        monkeypatch.setattr(f3, "_kd_step", spied(f3._kd_step))
    _, fast = _walk(path, False, 60, monkeypatch)
    assert len(turns) == 60 and all(turns)
    _, slow = _walk(path + "_numpy", False, 60, monkeypatch)
    assert len(turns) == 60                    # the numpy path did not call it
    assert np.array_equal(fast, slow)


@pytest.mark.parametrize("path", ["fm1d", "fm3d_kd", "fm3d_dkd", "cluster"])
def test_backtracking_undoes_the_rotation(path, monkeypatch):
    from linac_gen.tracking.backtrack import backtrack_distribution
    from linac_gen.tracking.tracker import Tracker
    lat = Lattice()
    lat.add(Drift("D0", 50.0, aperture=40.0))
    lat.add(_element(path, False, 100))
    lat.add(Drift("D1", 50.0, aperture=40.0))
    b = _beam(200, seed=7)
    tracker = Tracker(lat, b)
    tracker._track_element(lat.elements[0])
    snap = b.particles.copy()
    for el in lat.elements[1:]:
        tracker._track_element(el)
    moved = np.max(np.abs(b.particles - snap))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        backtrack_distribution(lat, b, _ref(), start=1, end=2, field_map_mode="rk4")
    alive = b.alive_mask
    assert alive.all() and moved > 1.0
    assert np.max(np.abs(b.particles[alive] - snap[alive])) < 1e-11
