"""Networks for groups of other kinds than the example's: two cavities that accelerate, without a magnet; a solenoid with a
corrector on it.  Each is trained in a few seconds and run against the field maps, with space charge."""
from __future__ import annotations

import copy
import functools
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.surrogates import group_training as T
from linac_gen.surrogates import groups as G
from linac_gen.surrogates import registry
from tests.surrogates.groups_helpers import (
    BUNCHER,
    EXAMPLE,
    load,
    make_maps,
    network,
    places,
    run,
    said_of,
    same_particles,
    size_error,
)


@pytest.fixture(autouse=True)
def _outside_rule(monkeypatch):
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")


def _compare(lattice, beam, sc, net, group):
    """The run through the field maps and the one with the network: the largest error of an rms size, the largest shift of
    the beam's centre in parts of the size, and what the results say of the group."""
    registry.clear()
    _r, a = run(lattice, beam, sc)
    registry.register_group(net, group.name)
    r, b = run(lattice, beam, sc)
    assert (a.ref.w_kin, a.ref.phi_s, a.ref.s) == (b.ref.w_kin, b.ref.phi_s, b.ref.s)
    p, q = same_particles(a, b)
    shift = np.abs(p.mean(0) - q.mean(0)) / p.std(0)
    return size_error(b, a), float(shift[[0, 2, 4, 5]].max()), said_of(r, group.name), a


# ---- two cavities --------------------------------------------------------------------------------------------------------------
def _cavities():
    """The example with two cavities, 3 MV/m each and overlapping, in the place of its second group."""
    lattice, beam, sc = load()
    gap = lattice.elements[BUNCHER].children[0][1]
    first, second = copy.copy(gap), copy.copy(gap)
    for c, name, phase in ((first, "GAP_1", -60.0), (second, "GAP_2", -120.0)):
        c.name, c.ke, c.phase, c.p_flag = name, 30.0, phase, 0                    # (the line's clock)
    group = SuperposedFieldMap("CAVITIES", [(0.0, first), (60.0, second)])
    group.aperture = 15.0
    lattice.elements[BUNCHER] = group
    return lattice, beam, sc, group, first, second


@functools.lru_cache(maxsize=1)
def _network_of_the_cavities():
    lattice, beam, *_rest = _cavities()
    place = next(p for p in places(lattice, beam) if p.index == BUNCHER)
    return T.GroupTraining(place, samples=700, test_samples=30, epochs=300).run()


def test_two_cavities_that_accelerate():
    lattice, beam, sc, group, first, second = _cavities()
    net = _network_of_the_cavities()
    assert [(s.kind, s.phase) for s in net.settings] == [("rf", 0.0), ("rf", 40.0)] and not net.meta.get("failed")
    assert 0 < net.meta["test"]["beam"]["refused"] < 16                 # settings that lead out of the trained energies
    error, shift, note, a = _compare(lattice, beam, sc, net, group)
    assert note["used"] and error < 0.005 and shift < 0.02
    design = a.ref.w_kin
    # other settings: another energy behind the group, by more than the beam's own spread
    first.ke, first.phase = 33.0, -45.0
    error, shift, note, a = _compare(lattice, beam, sc, net, group)
    assert note["used"] and error < 0.005 and shift < 0.03 and a.ref.w_kin > design + 0.15
    first.ke, first.phase, second.ke, second.phase = 30.0, -60.0, 27.0, -140.0
    error, shift, note, a = _compare(lattice, beam, sc, net, group)
    assert note["used"] and error < 0.005 and shift < 0.02 and a.ref.w_kin > design + 0.15


def test_the_phases_of_two_cavities_by_every_rule():
    """The network sees the RF, not the rule that set it: the same phases from the line's clock, or as the reference enters
    each map, are the same run; synchronous phases another one."""
    lattice, beam, sc, group, first, second = _cavities()
    net = _network_of_the_cavities()
    _e, _s, _n, clock = _compare(lattice, beam, sc, net, group)
    place = next(p for p in places(lattice, beam) if p.index == BUNCHER)
    for (z0, c), phase in zip(group.children, (-60.0, -120.0), strict=True):
        c.p_flag = 2
        c.phase = float(G.wrap(phase + place.ref.phi_s + 360.0 * z0 / (place.ref.beta * place.ref.wavelength)))
    error, shift, note, a = _compare(lattice, beam, sc, net, group)
    assert note["used"] and error < 0.005 and shift < 0.02
    assert a.ref.w_kin == pytest.approx(clock.ref.w_kin, abs=1e-9)
    for c, phase in ((first, -100.0), (second, 40.0)):
        c.p_flag, c.phase, c._sync_offset_deg = 1, phase, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                                 # (the one is set against the other)
        error, shift, note, a = _compare(lattice, beam, sc, net, group)
    assert note["used"] and error < 0.005 and shift < 0.03


def test_a_cavity_too_far_from_the_other_goes_through_the_maps():
    lattice, beam, sc, group, _first, second = _cavities()
    second.phase = -170.0
    registry.register_group(_network_of_the_cavities(), group.name)
    with pytest.warns(UserWarning, match=r"the phase between GAP_2 \(gap\) and the group's first cavity is -50.0 deg off"):
        r, _end = run(lattice, beam, sc)
    assert not said_of(r, group.name)["used"]


def test_the_slopes_are_exact_where_there_is_a_magnet():
    """As through the maps: the exact equation of motion where there is a static magnetic field, else not."""
    from linac_gen.core.beam import Beam
    lattice, beam, _sc, group, *_maps = _cavities()
    for place in places(lattice, beam):
        cavities = place.index == BUNCHER
        net = _network_of_the_cavities() if cavities else network(place.index)
        b = Beam(ref=place.ref.copy(), n_particles=1, current=0.0)
        walk = G.GroupWalk(net, G.copy_group(place.group), b, place.steps, place.ds)
        assert walk.exact is (not cavities) and T.GroupTraining(place, samples=1).exact is (not cavities)


# ---- a solenoid ----------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _solenoid_deck() -> str:
    """A line with one group: a solenoid, 2 T on its axis and up to 5 % off that at 8 mm, and the example's corrector."""
    folder = Path(tempfile.mkdtemp(prefix="helix-test-solenoid-"))
    for f in EXAMPLE.glob("steerer.*"):
        shutil.copy(f, folder / f.name)
    x, z, width = np.linspace(-15.0, 15.0, 13), np.linspace(-80.0, 80.0, 65), 25.0
    Z, Y, X = np.meshgrid(z, x, x, indexing="ij")
    r2 = X * X + Y * Y

    def slope(n):                                                         # the n-th derivative of exp(-(z / width)^2)
        return (-1.0 / width) ** n * np.polynomial.hermite.Hermite.basis(n)(Z / width) * np.exp(-((Z / width) ** 2))

    radial = -slope(1) / 2 + r2 / 16 * slope(3) - r2 ** 2 / 384 * slope(5)              # over the radius
    for suffix, field in (("bsx", X * radial), ("bsy", Y * radial),
                          ("bsz", slope(0) - r2 / 4 * slope(2) + r2 ** 2 / 64 * slope(4))):
        make_maps().write_3d(folder / f"sol.{suffix}", field, x, x, z)
    (folder / "sol.dat").write_text(
        "FREQ 350\nDRIFT 80 15 0\nSUPERPOSE_MAP 0\nFIELD_MAP 70 160 0 15 2 0 0 0 sol\n"
        "SUPERPOSE_MAP 40\nFIELD_MAP 70 160 0 15 0 0 0 0 steerer\nDRIFT 80 15 0\nEND\n")
    return str(folder / "sol.dat")


def _solenoid():
    from linac_gen.io.tracewin_parser import parse_tracewin
    example, beam, sc = load()
    lattice, _ = parse_tracewin(_solenoid_deck())
    lattice.step_config = example.step_config
    (place,) = places(lattice, beam)
    return lattice, beam, sc, place


def test_the_slices_of_a_solenoid():
    """The turn by the longitudinal field, stronger or weaker away from the axis: particles through the slices with the
    numbers of their own energy, against HELIX's push through the maps."""
    _lattice, _beam, _sc, place = _solenoid()
    assert [T.kind_of(c) for _z, c in place.group.children] == ["solenoid", "corrector"]
    t = T.GroupTraining(place, samples=1, test_samples=0)
    rng, n = np.random.default_rng(6), 40
    start = rng.uniform(-1, 1, (n, 6)) * [6.0, 6.0, 6.0, 6.0, 0.0, 0.2]
    X = np.column_stack([np.zeros(n), start[:, 5], np.ones(n), np.zeros(n)])
    y = t.numbers(X)
    g, beam, states = t._walker(X, 1)
    P, Q, mark = beam.particles, start.copy(), np.zeros(1, bool)
    P[:] = start
    j = np.concatenate([[0], np.cumsum(np.repeat(place.steps, 2))])
    for k in range(len(t.edges) - 1):
        for i in range(n):
            coef = np.zeros((3, G.N_OUT))
            coef[0] = y[i, k]
            G._push_numpy(Q[i:i + 1], np.zeros(1, bool), coef, None, None, 1.0, np.inf, 0.0, 0.0, 0.0,
                          float(t.edges[k + 1] - t.edges[k]), float(states[j[k], 0]), float(beam.ref.wavelength),
                          float(beam.ref.species.mass), t.exact, np.inf, -2.0, mark)
        t._slice(g, beam, states, k, lambda part: None)
    off = np.abs(P - Q)
    assert np.abs(P[:, [1, 3]] - start[:, [1, 3]]).max() > 2.0                    # (mrad) it does focus
    assert off[:, [0, 2]].max() < 3e-3 and off[:, [1, 3]].max() < 0.035            # without that turn 0.009 mm, 0.07 mrad
    assert off[:, 4].max() < 2e-3 and off[:, 5].max() < 1e-12


def test_a_solenoid_with_a_corrector():
    lattice, beam, sc, place = _solenoid()
    net = T.GroupTraining(place, samples=250, test_samples=30, epochs=200).run()
    assert not net.meta.get("failed") and net.meta["test"]["largest_size_error"] < 0.002
    group = lattice.elements[place.index]
    solenoid, corrector = (c for _z, c in group.children)
    solenoid.kb, corrector.kb = 2.25, 15.0
    error, shift, note, a = _compare(lattice, beam, sc, net, group)
    assert note["used"] and error < 0.002 and shift < 0.005
    assert np.abs(a.particles[~a.lost].mean(0)[[0, 2]]).max() > 0.1                # (mm) and it steers
