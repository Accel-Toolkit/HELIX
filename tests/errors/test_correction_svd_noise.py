"""SVD orbit correction with monitor noise: the response matrix is noise-free.

The response of every monitor to a probe kick is the difference of two tracked orbits.  Monitor noise belongs to
the one measured orbit that the correction acts on (the right-hand side of the solve), not to the response.  With
the noise added to the baseline before the differences are formed, every response row is shifted by
``-noise / probe kick`` (0.05 mm of noise against a 0.01 mrad probe is 5 mm/mrad).

Tuple noise seeds are used throughout: a tuple is the generator's entropy as given.
"""
import numpy as np

from linac_gen.core.beam import Beam
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.aperture import Aperture
from linac_gen.elements.drift import Drift
from linac_gen.elements.marker import Marker
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.elements.steerer import Steerer
from linac_gen.errors.correction import _live_bpm_reading, apply_correction
from linac_gen.tracking.tracker import Tracker
from linac_gen.units import SVD_RCOND_DEFAULT

NOISE = 0.05          # mm
SEED = (7,)


def _lattice():
    """Three steerers, four monitors, three misaligned quadrupoles (a FODO-like line, zero current)."""
    lat = Lattice()
    lat.add(Drift("D0", 200.0, aperture=30.0))
    for i, (g, dx, dy) in enumerate(((8.0, 0.30, -0.20), (-8.0, -0.25, 0.35), (8.0, 0.15, 0.10)), start=1):
        q = Quadrupole(f"QUAD_{i}", length=100.0, gradient=g, aperture=20.0)
        q.dx, q.dy = dx, dy
        lat.add(q)
        lat.add(Drift(f"DA_{i}", 150.0, aperture=30.0))
        lat.add(Steerer(f"STEER_{i}", bx_l=0.0, by_l=0.0))
        lat.add(Drift(f"DB_{i}", 150.0, aperture=30.0))
        lat.add(Marker(f"BPM_{i}"))
        lat.add(Drift(f"DC_{i}", 100.0, aperture=30.0))
    lat.add(Drift("D9", 300.0, aperture=30.0))
    lat.add(Marker("BPM_4"))
    lat.add(Drift("D10", 50.0, aperture=30.0))
    return lat


def _factory(n=300, seed=42):
    def make():
        ref = ReferenceParticle(species=PROTON, w_kin=3.0, frequency=352.21)
        beam = Beam(ref=ref, n_particles=n, current=0.0)
        rng = np.random.default_rng(seed)
        beam.particles[:, 0] = rng.normal(0.4, 0.5, n)
        beam.particles[:, 1] = rng.normal(0.0, 0.2, n)
        beam.particles[:, 2] = rng.normal(-0.3, 0.5, n)
        beam.particles[:, 3] = rng.normal(0.0, 0.2, n)
        return beam
    return make


def _parts(lat):
    return ([e for e in lat.elements if isinstance(e, Steerer)],
            [e for e in lat.elements if isinstance(e, Marker) and e.name.startswith("BPM_")])


def _correct(monkeypatch, bpm_noise, lat=None, factory=None, **kw):
    """One SVD pass; returns the lattice, the matrices handed to the SVD (x, then y) and the kicks."""
    lat = _lattice() if lat is None else lat
    steerers, bpms = _parts(lat)
    seen, real = [], np.linalg.svd

    def spy(a, *args, **kwargs):
        seen.append(np.array(a, dtype=float, copy=True))
        return real(a, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(np.linalg, "svd", spy)
        kicks = apply_correction(lat, factory or _factory(), method="svd", n_iter=1, bpm_noise=bpm_noise,
                                 noise_seed=SEED, steerers=steerers, bpms=bpms, **kw)
    return lat, seen, kicks


def _orbit(lat):
    """Noise-free readings (x, y) of the lattice as it is, and the rigidity the correction uses."""
    _, bpms = _parts(lat)
    beam = _factory()()
    rec = Tracker(lat, beam).run()
    r = np.array([_live_bpm_reading(lat, rec, b) for b in bpms], float)
    return r[:, 0], r[:, 1], beam.ref.brho


def _pinv(R, rcond=SVD_RCOND_DEFAULT):
    return np.linalg.pinv(R, rcond)       # (positional: the keyword's name differs between numpy versions)


def test_response_matrices_do_not_carry_the_monitor_noise(monkeypatch):
    _, clean, _ = _correct(monkeypatch, 0.0)
    _, noisy, _ = _correct(monkeypatch, NOISE)
    assert len(clean) == len(noisy) == 2
    assert clean[0].shape == (4, 3)
    for a, b in zip(clean, noisy, strict=True):
        assert np.array_equal(a, b)


def test_the_noise_acts_on_the_measured_orbit_only(monkeypatch):
    x0, y0, brho = _orbit(_lattice())
    lat_clean, (Rx, Ry), _ = _correct(monkeypatch, 0.0)
    lat_noisy, _, _ = _correct(monkeypatch, NOISE)
    rng = np.random.default_rng(SEED)
    nx, ny = rng.normal(0, NOISE, 4), rng.normal(0, NOISE, 4)          # x vector first, then y
    want_x = -_pinv(Rx) @ (x0 + nx) * brho / 1e3                        # T m on by_l
    want_y = -_pinv(Ry) @ (y0 + ny) * brho / 1e3                        # T m on bx_l
    got_x = np.array([s.by_l for s in _parts(lat_noisy)[0]])
    got_y = np.array([s.bx_l for s in _parts(lat_noisy)[0]])
    np.testing.assert_allclose(got_x, want_x, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(got_y, want_y, rtol=1e-9, atol=1e-15)
    clean_x = np.array([s.by_l for s in _parts(lat_clean)[0]])
    assert np.max(np.abs(got_x - clean_x)) > 1e-3 * np.max(np.abs(clean_x))     # and the noise does act


def test_noise_free_kicks_follow_the_clean_solve(monkeypatch):
    x0, y0, brho = _orbit(_lattice())
    lat, (Rx, Ry), _ = _correct(monkeypatch, 0.0)
    np.testing.assert_allclose([s.by_l for s in _parts(lat)[0]], -_pinv(Rx) @ x0 * brho / 1e3, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose([s.bx_l for s in _parts(lat)[0]], -_pinv(Ry) @ y0 * brho / 1e3, rtol=1e-9, atol=1e-15)


def test_targets_shift_the_right_hand_side_only(monkeypatch):
    targets = {"BPM_1": (0.2, -0.1), "BPM_2": (0.0, 0.0), "BPM_3": (-0.3, 0.25), "BPM_4": (0.1, 0.0)}
    x0, y0, brho = _orbit(_lattice())
    _, (Rx0, Ry0), _ = _correct(monkeypatch, 0.0)
    lat, (Rx, Ry), _ = _correct(monkeypatch, NOISE, targets=targets)
    assert np.array_equal(Rx, Rx0) and np.array_equal(Ry, Ry0)
    rng = np.random.default_rng(SEED)
    nx, ny = rng.normal(0, NOISE, 4), rng.normal(0, NOISE, 4)
    tx = np.array([targets[f"BPM_{i}"][0] for i in range(1, 5)])
    ty = np.array([targets[f"BPM_{i}"][1] for i in range(1, 5)])
    np.testing.assert_allclose([s.by_l for s in _parts(lat)[0]], -_pinv(Rx) @ (x0 + nx - tx) * brho / 1e3, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose([s.bx_l for s in _parts(lat)[0]], -_pinv(Ry) @ (y0 + ny - ty) * brho / 1e3, rtol=1e-9, atol=1e-15)


def test_an_excluded_target_plane_loses_its_row_and_nothing_else_with_noise(monkeypatch):
    x0, y0, brho = _orbit(_lattice())
    _, (Rx0, Ry0), _ = _correct(monkeypatch, 0.0)
    lat, (Rx, Ry), _ = _correct(monkeypatch, NOISE, targets={"BPM_2": (None, 0.0)})
    want = Rx0.copy()
    want[1, :] = 0.0
    assert np.array_equal(Rx, want) and np.array_equal(Ry, Ry0)
    rng = np.random.default_rng(SEED)
    nx, ny = rng.normal(0, NOISE, 4), rng.normal(0, NOISE, 4)
    ex = x0 + nx
    ex[1] = 0.0                                           # the excluded plane has no error entry either
    np.testing.assert_allclose([s.by_l for s in _parts(lat)[0]], -_pinv(want) @ ex * brho / 1e3, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose([s.bx_l for s in _parts(lat)[0]], -_pinv(Ry) @ (y0 + ny) * brho / 1e3, rtol=1e-9, atol=1e-15)


def test_a_masked_steerer_plane_loses_its_column_and_nothing_else_with_noise(monkeypatch):
    _, (Rx0, Ry0), _ = _correct(monkeypatch, 0.0)
    lat, (Rx, Ry), _ = _correct(monkeypatch, NOISE, planes={"STEER_3": (False, True)})
    want = Rx0.copy()
    want[:, 2] = 0.0
    assert np.array_equal(Rx, want) and np.array_equal(Ry, Ry0)
    assert _parts(lat)[0][2].by_l == 0.0 and _parts(lat)[0][2].bx_l != 0.0


def _pencil():
    """300 identical particles: the whole beam passes or is lost together."""
    def make():
        ref = ReferenceParticle(species=PROTON, w_kin=3.0, frequency=352.21)
        beam = Beam(ref=ref, n_particles=300, current=0.0)
        beam.particles[:, 0] = 0.4
        beam.particles[:, 2] = -0.3
        return beam
    return make


def _line_with_a_scraper():
    """The same line with a slit just before BPM_2 that the baseline orbit clears by 0.5 micrometre in x:
    a horizontal probe kick upstream (a few micrometres at the slit) loses the whole pencil beam there."""
    lat = _lattice()
    rec = Tracker(lat, _pencil()()).run()
    bpm2 = [e for e in lat.elements if e.name == "BPM_2"][0]
    x_there = _live_bpm_reading(lat, rec, bpm2)[0]
    assert x_there > 0.0
    lat.elements.insert(lat.elements.index(bpm2), Aperture("SLIT", dx=x_there + 5e-4, dy=50.0, aperture_type=0))
    return lat


def test_a_monitor_dead_only_in_a_probe_pass_is_left_out_of_both_planes_with_noise(monkeypatch):
    """BPM_2 to BPM_4 read a live beam in the baseline pass and a dead one in a horizontal probe pass: their
    rows leave both planes, their noise is discarded, and the surviving row carries no noise."""
    _, clean, _ = _correct(monkeypatch, 0.0, lat=_line_with_a_scraper(), factory=_pencil())
    lat, noisy, _ = _correct(monkeypatch, NOISE, lat=_line_with_a_scraper(), factory=_pencil())
    for R in clean + noisy:
        assert not R[1:, :].any()                         # the three dead monitors: zero rows, both planes
    assert clean[0][0, 0] != 0.0 and clean[1][0, 0] != 0.0
    assert np.array_equal(noisy[0], clean[0]) and np.array_equal(noisy[1], clean[1])
    fresh, beam = _line_with_a_scraper(), _pencil()()
    rec = Tracker(fresh, beam).run()
    x0, y0 = _live_bpm_reading(fresh, rec, [e for e in fresh.elements if e.name == "BPM_1"][0])
    brho = beam.ref.brho
    rng = np.random.default_rng(SEED)
    nx, ny = rng.normal(0, NOISE, 4), rng.normal(0, NOISE, 4)      # drawn for all four monitors
    ex, ey = np.zeros(4), np.zeros(4)
    ex[0], ey[0] = x0 + nx[0], y0 + ny[0]
    np.testing.assert_allclose([s.by_l for s in _parts(lat)[0]], -_pinv(clean[0]) @ ex * brho / 1e3, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose([s.bx_l for s in _parts(lat)[0]], -_pinv(clean[1]) @ ey * brho / 1e3, rtol=1e-9, atol=1e-15)


def test_the_generator_is_used_in_the_same_order(monkeypatch):
    """Two vectors for the measured orbit (x, then y), then two scalars per monitor for the reported rms."""
    calls, real = [], np.random.default_rng

    class Recorder:
        def __init__(self, gen):
            self._g = gen

        def normal(self, *a, **k):
            calls.append(a[2] if len(a) > 2 else k.get("size"))
            return self._g.normal(*a, **k)

        def __getattr__(self, name):
            return getattr(self._g, name)

    lat = _lattice()
    steerers, bpms = _parts(lat)
    def factory(*a, **k):
        gen = real(*a, **k)
        return Recorder(gen) if a and a[0] == SEED else gen      # the beam factory makes its own

    with monkeypatch.context() as m:
        m.setattr(np.random, "default_rng", factory)
        apply_correction(lat, _factory(), method="svd", n_iter=1, bpm_noise=NOISE, noise_seed=SEED,
                         steerers=steerers, bpms=bpms)
    assert calls == [4, 4] + [None] * 8


def _line_with_a_wall():
    """The same line with a slit just before BPM_2 that the baseline pencil beam already hits: BPM_2 to BPM_4
    read a dead beam in every pass, the baseline one included."""
    lat = _lattice()
    rec = Tracker(lat, _pencil()()).run()
    bpm2 = [e for e in lat.elements if e.name == "BPM_2"][0]
    x_there = _live_bpm_reading(lat, rec, bpm2)[0]
    assert x_there > 0.1
    lat.elements.insert(lat.elements.index(bpm2), Aperture("WALL", dx=0.5 * x_there, dy=50.0, aperture_type=0))
    return lat


def test_monitors_dead_in_the_baseline_pass_still_take_their_noise_draws(monkeypatch):
    """The noise vectors are drawn for all four monitors, dead ones included: the one live monitor's y noise
    is the fifth number of the stream (after four x draws), not the second."""
    calls, real = [], np.random.default_rng

    class Recorder:
        def __init__(self, gen):
            self._g = gen

        def normal(self, *a, **k):
            calls.append(a[2] if len(a) > 2 else k.get("size"))
            return self._g.normal(*a, **k)

        def __getattr__(self, name):
            return getattr(self._g, name)

    def factory(*a, **k):
        gen = real(*a, **k)
        return Recorder(gen) if a and a[0] == SEED else gen

    _, clean, _ = _correct(monkeypatch, 0.0, lat=_line_with_a_wall(), factory=_pencil())
    with monkeypatch.context() as m:
        m.setattr(np.random, "default_rng", factory)
        lat, noisy, _ = _correct(monkeypatch, NOISE, lat=_line_with_a_wall(), factory=_pencil())
    assert calls == [4, 4] + [None] * 8
    for R in clean + noisy:
        assert not R[1:, :].any()
    assert np.array_equal(noisy[0], clean[0]) and np.array_equal(noisy[1], clean[1])
    fresh, beam = _line_with_a_wall(), _pencil()()
    rec = Tracker(fresh, beam).run()
    x0, y0 = _live_bpm_reading(fresh, rec, [e for e in fresh.elements if e.name == "BPM_1"][0])
    rng = np.random.default_rng(SEED)
    nx, ny = rng.normal(0, NOISE, 4), rng.normal(0, NOISE, 4)
    ex, ey = np.zeros(4), np.zeros(4)
    ex[0], ey[0] = x0 + nx[0], y0 + ny[0]
    brho = beam.ref.brho
    np.testing.assert_allclose([s.by_l for s in _parts(lat)[0]], -_pinv(clean[0]) @ ex * brho / 1e3, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose([s.bx_l for s in _parts(lat)[0]], -_pinv(clean[1]) @ ey * brho / 1e3, rtol=1e-9, atol=1e-15)
