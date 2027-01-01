"""One pass of a beam through a group of superposed field maps with a network that has no error of its own: it answers with
the training's numbers at whatever it is asked (``perfect``).  What is left between the pass and the field maps, particle by
particle, is then what the pass itself does: the reference and its clock, the particles outside the trained range, the pipe
and the diagnostics inside a slice."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from linac_gen.core.beam import Beam
from linac_gen.surrogates import group_training as T
from linac_gen.surrogates import groups as G
from linac_gen.surrogates import registry
from tests.surrogates.groups_helpers import (
    BUNCHER,
    CORRECTOR,
    PLAIN,
    load,
    network,
    perfect,
    places,
    run,
)

UNIT = np.random.default_rng(5).uniform(-1.0, 1.0, (300, 6))
#: close to the axis, where a slice's numbers leave nothing out (its phase has no term in x^2)
NEAR = np.array([0.2, 0.2, 0.2, 0.2, 5.0, 0.02])


@pytest.fixture(autouse=True)
def _outside_rule(monkeypatch):
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")


def _accelerating(**beam_changes):
    """The example's second group with its cavity at 4 MV/m, 40 deg before the crest: ``(lattice, beam config, place)``."""
    lattice, beam, _sc = load(10, **beam_changes)
    cavity = lattice.elements[BUNCHER].children[0][1]
    cavity.ke, cavity.phase, cavity.p_flag = 40.0, -40.0, 0
    return lattice, beam, next(p for p in places(lattice, beam) if p.index == BUNCHER)


def _place(index):
    lattice, beam, _sc = load(10)
    return next(p for p in places(lattice, beam) if p.index == index)


def _both(place, net, start, *, group=None, ref=None, outside="maps"):
    """The particles ``start`` through the group's field maps in the run's own steps, and with the network:
    ``(beam, beam, walk, the group after the maps)``."""
    group, ref = place.group if group is None else group, place.ref if ref is None else ref
    a, b = (Beam(ref=ref.copy(), n_particles=len(start), current=0.0) for _ in range(2))
    a.particles[:] = b.particles[:] = start
    maps = G.copy_group(group)
    for _ in range(2 * int(sum(place.steps))):
        maps.track_rk4(a, 0.5 * place.ds)
    walk = G.GroupWalk(net, G.copy_group(group), b, place.steps, place.ds, outside=outside)
    for k in range(len(net.edges) - 1):
        walk.half(k)
    return a, b, walk, maps


def _off(a, b) -> np.ndarray:
    """The largest differences of the same particles: x or y (mm), slope (mrad), phase (deg), energy (keV)."""
    assert np.array_equal(a.lost, b.lost)
    d = np.abs(a.particles - b.particles)[~a.lost].max(0)
    return np.array([max(d[0], d[2]), max(d[1], d[3]), d[4], 1e3 * d[5]])


def _same_reference(a, b) -> bool:
    return (a.ref.w_kin, a.ref.phi_s, a.ref.s, a.ref.frequency) == (b.ref.w_kin, b.ref.phi_s, b.ref.s, b.ref.frequency)


# ---- the reference and the clock -------------------------------------------------------------------------------------------
def test_the_design_and_other_settings():
    """At the training's own settings and at others, with another energy at the entrance: the reference then gains another
    energy than the training's, and its clock runs away from the training's."""
    _lattice, _beam, place = _accelerating()
    net = perfect(place)
    a, b, walk, _g = _both(place, net, UNIT * NEAR)
    assert _same_reference(a, b) and not walk.dw_ref.any() and np.abs(walk.behind).max() < 1e-12
    assert np.all(_off(a, b) < [5e-5, 3e-4, 1e-3, 8e-3])
    group, ref = G.copy_group(place.group), place.ref.copy()
    cavity, quad = group.children[0][1], group.children[1][1]
    cavity.ke, cavity.phase, quad.kb, ref.w_kin = 1.1 * cavity.ke, cavity.phase + 5.0, 1.06 * quad.kb, ref.w_kin + 0.03
    a, b, walk, _g = _both(place, net, UNIT * NEAR, group=group, ref=ref)
    assert _same_reference(a, b) and np.ptp(walk.dw_ref) > 0.08 and np.ptp(walk.dphi_ref) > 2.0            # (MeV, deg)
    assert np.all(_off(a, b) < [1e-4, 4e-4, 0.02, 0.15])            # (the maps' own steps: at 0.5 mm half of that)


def test_the_first_cavity_sets_another_frequency():
    """A beam that comes at half the cavity's frequency: its phases double at the group's entrance, as through the maps."""
    lattice, beam, _sc = load(10, frequency=175.0)
    lattice.elements = [e for e in lattice.elements if type(e).__name__ != "Freq"]
    i = next(i for i, e in enumerate(lattice.elements) if G.is_group(e) and len(e.children) == 4 and e.name == "SUPERP_002")
    cavity = lattice.elements[i].children[0][1]
    cavity.ke, cavity.phase, cavity.p_flag = 40.0, -40.0, 0
    place = next(p for p in places(lattice, beam) if p.index == i)
    assert place.ref.frequency == 175.0
    a, b, walk, _g = _both(place, perfect(place), UNIT * NEAR)
    assert a.ref.frequency == 350.0 and _same_reference(a, b)
    assert np.all(_off(a, b) < [5e-5, 3e-4, 1e-3, 8e-3])


def test_magnets_serve_a_beam_of_any_frequency():
    """A group of magnets only: its network has no RF in it; the phases are counted on the run's own clock."""
    place = _place(PLAIN)
    net, ref = perfect(place), place.ref.copy()
    ref.switch_clock(175.0, quiet=True)
    start = UNIT * [2.0, 4.0, 2.0, 4.0, 30.0, 0.1]
    a, b, walk, _g = _both(place, net, start, ref=ref)
    assert a.ref.frequency == 175.0 and _same_reference(a, b)
    slip = np.abs(a.particles[:, 4] - start[:, 4]).max()
    assert slip > 3.0 and np.all(_off(a, b) < [2e-3, 0.02, 2e-3, 1e-9])
    # what a slice adds to a phase beyond the time of flight (nothing to speak of here) is a time as well
    numbers = np.random.default_rng(1).normal(size=(3, G.N_OUT))
    net.series = lambda values, between: [numbers.copy() for _ in net.rf]
    walk = G.GroupWalk(net, G.copy_group(place.group), Beam(ref=ref, n_particles=1, current=0.0), place.steps, place.ds)
    ratio = walk.coef[4] / numbers
    assert np.allclose(ratio[:, [4, 22, 23, 24, 25]], 0.5) and np.allclose(np.delete(ratio, [4, 22, 23, 24, 25], 1), 1.0)


def test_a_detuned_cavity():
    """A cavity that runs a little beside its frequency (an error of a study): the network still serves; far beside it the
    group goes through its maps."""
    _lattice, _beam, place = _accelerating()
    net, group = perfect(place), G.copy_group(place.group)
    group.frequency_offset = 0.1                                            # MHz, of 350
    a, b, _walk, _g = _both(place, net, UNIT * NEAR, group=group)
    assert _same_reference(a, b) and a.ref.frequency == pytest.approx(350.1)
    assert np.all(_off(a, b) < [1e-4, 4e-4, 0.02, 0.15])
    group.frequency_offset = 0.5
    with pytest.raises(G.NotTrained, match="its RF frequency is not that of the training"):
        _both(place, net, UNIT * NEAR, group=group)


def test_the_same_phase_some_periods_later():
    """The RF phase counts, not how many periods the clock has gone through before the group."""
    assert np.allclose(G.wrap([190.0, -190.0, 360.0, 725.0, -540.5]), [-170.0, 170.0, 0.0, 5.0, 179.5])
    _lattice, _beam, place = _accelerating()
    ref = place.ref.copy()
    ref.phi_s += 3 * 360.0
    a, b, walk, _g = _both(place, perfect(place), UNIT * NEAR, ref=ref)
    assert _same_reference(a, b) and np.abs(walk.dphi_ref).max() < 1e-6
    assert np.all(_off(a, b) < [5e-5, 3e-4, 1e-3, 8e-3])


def test_a_beam_without_a_clock_goes_through_the_maps():
    place = _place(PLAIN)
    beam = Beam(ref=place.ref.copy(), n_particles=1, current=0.0)
    beam.ref.wavelength = 0.0
    with pytest.raises(G.NotTrained, match="no RF clock"):
        G.GroupWalk(network(PLAIN), G.copy_group(place.group), beam, place.steps, place.ds)


@pytest.mark.parametrize("index", [CORRECTOR, BUNCHER, PLAIN])
def test_the_group_is_left_as_the_maps_leave_it(index):
    """... also where some particles went through the maps inside the pass: whoever looks at the group after the run (the way
    back, a second run) finds the same clocks and places in it."""
    place = _accelerating()[2] if index == BUNCHER else _place(index)
    start = UNIT[:20] * NEAR
    start[:3, 0] = 11.0
    _a, _b, walk, maps = _both(place, perfect(place), start)
    group = walk.group
    assert np.count_nonzero(walk.through) >= 3
    assert group._z_cursor == pytest.approx(maps._z_cursor, abs=1e-9) and group._step_idx == maps._step_idx
    assert np.allclose(group._z_history, maps._z_history, rtol=0, atol=1e-9)
    assert group._phi_s_at_entrance == maps._phi_s_at_entrance
    for (_z, a), (_y, b) in zip(maps.children, group.children, strict=True):
        assert a._phi_s_at_entrance == pytest.approx(b._phi_s_at_entrance, abs=1e-9), a.name


# ---- the particles outside the trained range -------------------------------------------------------------------------------
def test_outside_the_range_of_a_cavity_a_particle_goes_where_the_maps_put_it():
    """Far from the axis, off in energy, off in phase: in the run's own steps, so to the last digits as long as it stays
    outside, also where the reference gains another energy than in the training."""
    _lattice, _beam, place = _accelerating()
    net, group, ref = perfect(place), G.copy_group(place.group), place.ref.copy()
    cavity = group.children[0][1]
    cavity.ke, cavity.phase, ref.w_kin = 1.1 * cavity.ke, cavity.phase + 5.0, ref.w_kin + 0.03
    start = UNIT[:60] * NEAR
    start[:20, 5] = 1.0                                                       # (MeV; trained to 0.35)
    start[20:40, 4] = 130.0                                                   # (deg; trained to 80: outside where RF acts)
    start[40:, 0] = 11.0                                                      # (mm; trained to 10)
    a, b, walk, _g = _both(place, net, start, group=group, ref=ref)
    rf = int(np.count_nonzero(net.rf))
    assert walk.passages["energy"] >= 20 * len(net.rf) and walk.passages["phase"] >= 20 * (rf - 2) and walk.passages["radius"] > 40
    assert np.count_nonzero(walk.through) == 60 == walk.report()["through_maps"]
    off = np.abs(a.particles - b.particles)
    assert off[:20].max() < 1e-8                                              # outside all the way
    assert off[20:40, [0, 2]].max() < 1e-4 and off[20:40, 4].max() < 0.02 and off[20:40, 5].max() < 1.5e-4
    # with fine steps through a cavity as well
    assert not G.magnets_only(place.group) and G.magnets_only(_place(PLAIN).group)


def test_outside_the_range_of_a_cavity_in_fine_steps():
    """Where a run's steps are shorter than half a millimetre, a group with an electric field still gets the run's own for
    the particles outside: only groups of magnets are pushed in longer ones."""
    from dataclasses import replace
    lattice, beam, _place = _accelerating()
    lattice.step_config = replace(lattice.step_config, integration_steps_per_metre=4000.0)
    place = next(p for p in places(lattice, beam) if p.index == BUNCHER)
    assert 0.5 * place.ds < G.FINE_STEP
    start = UNIT[:20] * NEAR
    start[:, 5] = 1.0                                                         # (MeV; trained to 0.35)
    a, b, walk, _g = _both(place, perfect(place), start)
    assert np.count_nonzero(walk.through) == 20 and np.abs(a.particles - b.particles).max() < 1e-8


def test_magnets_that_are_nearly_off_leave_the_slopes_alone():
    """The numbers of a slice are for p_x/p and p_y/p where there are magnets: without a field these stay as they are,
    at any slope, and so do x' and y'."""
    lattice, beam, _sc = load(10)
    for _z, c in lattice.elements[PLAIN].children:
        c.kb *= 1e-9
    place = next(p for p in places(lattice, beam) if p.index == PLAIN)
    start = UNIT[:40] * [1.0, 10.0, 1.0, 10.0, 5.0, 0.02]
    a, b, walk, _g = _both(place, perfect(place), start)
    assert not walk.through.any() and np.abs(start[:, [1, 3]]).max() > 9.0
    for end in (a, b):
        assert np.abs(end.particles[:, [1, 3]] - start[:, [1, 3]]).max() < 1e-5      # (mrad)
    assert np.abs(b.particles[:, [0, 2]] - a.particles[:, [0, 2]]).max() < 1e-5      # (mm)


def test_a_slope_that_the_slice_cannot_turn():
    """A particle nearly across the line: the exact slope behind the slice would have no forward momentum left."""
    place = _place(PLAIN)
    start = np.zeros((3, 6))
    start[0, 1] = 2.0e4                                                       # (mrad: 87 deg)
    start[1, 0] = 1.0
    b = Beam(ref=place.ref.copy(), n_particles=3, current=0.0)
    b.particles[:] = start
    walk = G.GroupWalk(network(PLAIN), G.copy_group(place.group), b, place.steps, place.ds, outside="maps")
    walk.half(0)
    assert walk.passages == {"radius": 0, "energy": 0, "phase": 0, "slope": 1} and walk.through.tolist() == [True, False, False]
    # the same in the loop itself: left as it was, and marked
    particles, mark = start.copy(), np.zeros(3, bool)
    n = G._push_numpy(particles, np.zeros(3, bool), walk.coef[0], None, None, 1.0, np.inf, 0.0, 0.0, 0.0, 12.0, 5.0, 856.5,
                      938.272, True, np.inf, -2.0, mark)
    assert n == 1 and mark.tolist() == [True, False, False] and np.array_equal(particles[0], start[0])
    assert not np.array_equal(particles[1], start[1])


def test_a_particle_with_no_energy_left_is_the_maps_in_any_case():
    """With the rule "network" too: the network would go on with no velocity.  In a cavity the maps stop it."""
    start = np.zeros((4, 6))
    start[:, 0] = 1.0
    start[:3, 5] = -5.0, -4.9995, -4.9                                         # (MeV, of 5: the third is far outside, and moves)
    a, b, walk, _g = _both(_place(BUNCHER), network(BUNCHER), start, outside="network")
    assert a.lost.tolist() == b.lost.tolist() == [True, True, False, False]
    assert [q[:2] for q in a._loss_list] == [q[:2] for q in b._loss_list] and walk.through.tolist() == [True, True, False, False]
    assert {k: v for k, v in walk.passages.items() if v} == {"energy": walk.passages["energy"]}
    a, b, walk, _g = _both(_place(PLAIN), network(PLAIN), start, outside="network")
    assert walk.through.tolist() == [True, True, False, False] and np.allclose(a.particles[0], b.particles[0], rtol=1e-6)


def test_the_lost_ones_in_any_array():
    """Particles and losses in arrays the compiled loop does not take (every second row of a larger one, single
    precision): the same beam."""
    place, start = _place(PLAIN), UNIT[:40] * [3.0, 3.0, 3.0, 3.0, 10.0, 0.1]
    net, ends = network(PLAIN), []
    for kind in ("plain", "strided", "fortran"):
        b = Beam(ref=place.ref.copy(), n_particles=40, current=0.0)
        if kind == "strided":
            b.lost, b.particles = np.zeros(80, bool)[::2], np.zeros((80, 6))[::2]
        if kind == "fortran":
            b.particles = np.asfortranarray(b.particles)
        b.particles[:], b.lost[7] = start, True
        walk = G.GroupWalk(net, G.copy_group(place.group), b, place.steps, place.ds)
        for k in range(len(net.edges) - 1):
            walk.half(k)
        assert np.array_equal(b.particles[7], start[7]) and not np.array_equal(b.particles[8], start[8])
        ends.append(np.array(b.particles))
    assert np.array_equal(ends[0], ends[1]) and np.array_equal(ends[0], ends[2])


# ---- the pipe and the diagnostics inside a group -----------------------------------------------------------------------------
def _with_a_pipe(z, rx, ry, marks=()):
    """Runs of the example's last triplet with a pipe that changes along it, through the maps and with the network."""
    from linac_gen.elements.marker import Marker
    lattice, beam, _sc = load(2000, current=0.0)
    lattice.elements = lattice.elements[PLAIN:]
    group = lattice.elements[0] = copy.deepcopy(lattice.elements[0])
    group.field_data.pipe_radius_profile = tuple(np.array(q, float) for q in (z, rx, ry))
    group.interior_markers = [(float(q), Marker(f"AT_{q:g}")) for q in marks]
    start = np.random.default_rng(3).normal(size=(2000, 6)) * [2.0, 6.0, 2.0, 6.0, 5.0, 0.01]
    _r, a = maps = run(lattice, beam, None, start=start)
    registry.register_group(perfect(_place(PLAIN)), group.name)
    _r, b = nets = run(lattice, beam, None, start=start)
    assert nets[0].group_networks[0]["used"]
    inside = [[q for q in e._loss_list if q[5] == group.name] for e in (a, b)]
    return maps, nets, inside


def test_a_pipe_that_is_narrow_one_way():
    z = [0.0, 100.0, 100.001, 140.0, 140.001, 200.0, 200.001, 240.0, 240.001, 360.0]
    _maps, _nets, (a, b) = _with_a_pipe(z, [15, 15, 15, 15, 15, 15, 5, 5, 15, 15], [15, 15, 4, 4, 15, 15, 15, 15, 15, 15])
    assert len(a) > 200 and {q[0] for q in a} == {q[0] for q in b}
    for q, p in zip(sorted(a), sorted(b), strict=True):
        assert abs(q[1] - p[1]) < 1.01 and np.allclose(q[2:4], p[2:4], atol=0.05)     # the place; x and y there (mm)
    # in the first one they are lost in y, in the second in x; in the order they are lost in; each once
    y, x = [q for q in b if q[1] < 150.0], [q for q in b if q[1] > 150.0]
    assert min(len(x), len(y)) > 10
    assert all((q[2] / 15.0) ** 2 + (q[3] / 4.0) ** 2 > 1.0 for q in y) and all((q[2] / 5.0) ** 2 + (q[3] / 15.0) ** 2 > 1.0 for q in x)
    assert [q[1] for q in b] == sorted(q[1] for q in b) and len({q[0] for q in b}) == len(b)
    # and each stays where it was lost
    for beam, lost in ((_maps[1], a), (_nets[1], b)):
        assert all(beam.particles[q[0], 0] == q[2] and beam.particles[q[0], 2] == q[3] for q in lost)


def test_a_steep_path_that_leaves_the_pipe_inside_a_slice():
    """Both ends well inside the pipe, the path between them not: such a particle is looked at as well, and lost at the
    first half step where it is outside."""
    place = _place(PLAIN)
    z, r = np.array([0.0, place.group.length]), np.array([6.0, 6.0])
    b = Beam(ref=place.ref.copy(), n_particles=3, current=0.0)
    walk = G.GroupWalk(network(PLAIN), G.copy_group(place.group), b, place.steps, place.ds, outside="maps", pipe=(z, r, r))
    k = next(k for k in range(len(walk.j) - 1) if walk.j[k + 1] - walk.j[k] >= 2)
    turn = 10.0 / (1e-3 * float(walk.network.edges[k + 1] - walk.network.edges[k]))    # (mrad: 2 mm and more off the line)
    before = np.zeros((3, 6))
    before[:, 0] = 4.5                                                    # (0.75 of the pipe)
    before[0, 1], before[1, 1] = turn, 0.01 * turn
    b.particles[:] = before
    b.particles[:, 1] = -before[:, 1]
    places = {}
    walk._check_pipe(k, before, places)
    assert b.lost.tolist() == [True, False, False] and list(places) == [0]
    assert b.particles[0, 0] > 6.0 and b._loss_list[0][1] == float(walk.states[places[0], 2])


def test_no_pipe_where_the_file_has_none():
    z = [0.0, 120.0, 120.001, 200.0, 200.001, 360.0]
    _maps, _nets, (a, b) = _with_a_pipe(z, [15, 15, 0, 0, 7, 7], [15, 15, 0, 0, 7, 7])
    assert len(a) > 20 and {q[0] for q in a} == {q[0] for q in b}
    assert min(q[1] for q in b) >= 200.0


def test_the_rows_of_diagnostics_beside_losses():
    """Diagnostics a millimetre apart where the pipe closes: each counts the particles that are still there, and has the
    reference's energy and clock at its place."""
    marks = [130.0, 138.2, 139.5, 140.0, 140.4, 141.0, 142.0, 143.0, 144.0, 150.0, 222.3, 360.0]
    (a, _e), (b, _f), _inside = _with_a_pipe([0.0, 138.0, 144.0, 360.0], [15, 15, 4, 4], [15, 15, 4, 4], marks)
    assert a.element_names == b.element_names
    rows = [i for i, n in enumerate(a.element_names) if n.startswith("AT_")]
    assert len(rows) == len(marks)
    left = np.asarray(a.transmission)[rows]
    assert np.array_equal(left, np.asarray(b.transmission)[rows]) and np.count_nonzero(np.diff(left)) > 5
    for name in ("s", "ref_w_kin", "ref_phi_s"):
        assert np.array_equal(np.asarray(getattr(a, name))[rows], np.asarray(getattr(b, name))[rows]), name
    sizes = [np.sqrt(np.asarray(r.sigma_matrix)[rows][:, [0, 1, 2, 3], [0, 1, 2, 3]]) for r in (a, b)]
    assert np.abs(sizes[1] / sizes[0] - 1.0).max() < 2e-3


def test_a_diagnostic_at_the_end_of_a_step_has_the_beam_there():
    """... to the last bit: the row the tracker writes there itself (``record_substeps``)."""
    from linac_gen.elements.marker import Marker
    lattice, beam, _sc = load(200, current=0.0)
    lattice.elements = lattice.elements[PLAIN:]
    group = lattice.elements[0]
    ends = _place(PLAIN).edges[2::2]
    group.interior_markers = [(float(ends[4]), Marker("AT"))]
    registry.register_group(network(PLAIN), group.name)
    r, _end = run(lattice, beam, None, record_substeps=True)
    i = r.element_names.index("AT")
    (row,) = [j for j in range(len(r.s)) if j != i and abs(r.s[j] - r.s[i]) < 1e-6]
    assert np.array_equal(np.asarray(r.sigma_matrix)[i], np.asarray(r.sigma_matrix)[row])


def test_diagnostics_at_the_ends_of_steps_far_along_a_line():
    """Far along a line the reference's position, added up step by step, is rounded by more than the 1e-9 mm once allowed
    for it.  The half step of a diagnostic is found by its number: one at the end of a step has the beam of the tracker's
    own row there (to the last bit, with the network as through the maps), one at the group's exit is written at all,
    and one at the entrance has the beam that arrives.  Up to 1.28.1 the first kind came half a step late and the
    second never."""
    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import create_beam
    from linac_gen.elements.marker import Marker
    lattice, beam, _sc = load(200, current=0.0)
    lattice.elements = lattice.elements[PLAIN:]
    group = lattice.elements[0] = copy.deepcopy(lattice.elements[0])
    place = _place(PLAIN)
    ends = [float(q) for q in place.edges[2::2]]
    marks = [0.0, *ends[:-1], 3.0 * place.ds, 7.0 * place.ds, float(place.edges[-1])]
    group.interior_markers = [(q, Marker(f"AT{i}")) for i, q in enumerate(sorted(set(marks)))]
    n_marks = len(group.interior_markers)

    def far(**options):
        b = create_beam(beam, seed=11)
        b.ref.s = 31234.567
        return Simulation(copy.deepcopy(lattice), b, space_charge=None, record_substeps=True, **options).run()

    maps = far()
    registry.register_group(network(PLAIN), group.name)
    nets = far()
    assert nets.group_networks[0]["used"]
    for r in (maps, nets):
        names, s, sigma = list(r.element_names), np.asarray(r.s), np.asarray(r.sigma_matrix)
        rows = [names.index(f"AT{i}") for i in range(n_marks)]
        assert np.allclose(s[rows] - 31234.567, [q for q, _m in group.interior_markers], rtol=0.0, atol=1e-6)
        compared = 0
        for i in rows[1:-1]:                                  # at the ends of steps: the tracker's own row there
            twins = [j for j in range(len(s)) if abs(s[j] - s[i]) < 1e-6 and not names[j].startswith("AT")]
            if twins:
                assert np.array_equal(sigma[i], sigma[twins[0]]), names[i]
                compared += 1
        assert compared >= len(ends) - 1
        assert np.array_equal(sigma[rows[0]], sigma[0])                           # the entrance: the beam as it starts
        assert np.array_equal(sigma[rows[-1]], sigma[r.element_exit_idx[0]])      # the exit: the group's own last row
    both = [[(n, float(q)) for n, q in zip(r.element_names, r.s, strict=True) if n.startswith("AT")] for r in (maps, nets)]
    assert both[0] == both[1] and len(both[0]) == n_marks


def test_a_diagnostic_at_the_entrance_of_a_group_that_sets_another_clock():
    """The group's cavity runs at twice the frequency the beam comes with, and no FREQ card stands in front: the group
    switches the clock as it begins, which doubles every phase.  A diagnostic at the entrance shows the beam that
    arrives, in the clock it arrives with, through the maps and with the network alike (the network's walk switches
    the clock when it is made, so the row has to be written before that)."""
    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import create_beam
    from linac_gen.elements.marker import Marker
    lattice, beam, _sc = load(200, current=0.0, frequency=175.0)
    lattice.elements = [e for e in lattice.elements if type(e).__name__ != "Freq"]
    i = next(i for i, e in enumerate(lattice.elements) if G.is_group(e) and e.name == "SUPERP_002")
    group = lattice.elements[i]
    cavity = group.children[0][1]
    cavity.ke, cavity.phase, cavity.p_flag = 40.0, -40.0, 0
    place = next(p for p in places(lattice, beam) if p.index == i)
    group.interior_markers = [(0.0, Marker("AT_ENTRANCE")), (float(place.edges[2]), Marker("AT_STEP_END")),
                              (float(place.edges[-1]), Marker("AT_EXIT"))]
    net = perfect(place)

    def rows(with_network):
        registry.clear()
        if with_network:
            registry.register_group(net, group.name)
        r = Simulation(copy.deepcopy(lattice), create_beam(beam, seed=11), space_charge=None).run()
        assert any(q["used"] and q["element"] == group.name for q in getattr(r, "group_networks", ())) == with_network
        names = list(r.element_names)
        return {n: (float(np.asarray(r.ref_phi_s)[names.index(n)]),
                    float(np.sqrt(np.asarray(r.sigma_matrix)[names.index(n)][4, 4])), names.index(n))
                for n in ("AT_ENTRANCE", "AT_STEP_END", "AT_EXIT")}, r

    (maps, r_maps), (nets, _r) = rows(False), rows(True)
    before = r_maps.element_exit_idx[i - 1]                           # the row behind the drift in front of the group
    assert maps["AT_ENTRANCE"][1] == float(np.sqrt(np.asarray(r_maps.sigma_matrix)[before][4, 4]))
    assert nets["AT_ENTRANCE"][:2] == maps["AT_ENTRANCE"][:2]
    assert maps["AT_STEP_END"][1] > 1.9 * maps["AT_ENTRANCE"][1]      # (behind it the phases are in the doubled clock)
    for name in ("AT_STEP_END", "AT_EXIT"):
        assert nets[name][0] == maps[name][0] and abs(nets[name][1] / maps[name][1] - 1.0) < 2e-3


def test_the_way_between_the_ends_of_a_slice():
    """x and y between two places with their slopes: the cubic through them, exact for a constant force; phase and energy
    straight."""
    walk = SimpleNamespace(network=SimpleNamespace(edges=np.array([0.0, 20.0])))
    force = np.array([3.0, -1.0])                                          # (mrad per m, divided by 1e-3)
    start = np.array([[1.0, 4.0, -2.0, 5.0, 10.0, 0.2]])

    def at(s):                                                               # (s in m)
        out = start.copy()
        for j, f in zip((0, 2), force * 100.0, strict=True):
            out[:, j], out[:, j + 1] = start[:, j] + s * start[:, j + 1] + 0.5 * f * s * s, start[:, j + 1] + f * s
        out[:, 4], out[:, 5] = 10.0 + 50.0 * s, 0.2 - s
        return out

    for part in (0.0, 0.3, 0.5, 1.0):
        got = G.GroupWalk._between(walk, 0, at(0.0), at(0.02), np.full((1, 1), part))
        assert np.allclose(got, at(0.02 * part), rtol=0, atol=1e-12)


# ---- the check at the first use ----------------------------------------------------------------------------------------------
def test_which_networks_are_checked_at_their_first_use(monkeypatch):
    """This version's own were tested after their training; one that was not is checked like another version's."""
    from linac_gen import __version__
    place = _place(PLAIN)
    called = []
    check = G.GroupWalk._through_maps
    monkeypatch.setattr(G.GroupWalk, "_through_maps", lambda *a: called.append(1) or check(*a))
    for change, checked in (({}, False), ({"helix_version": "0.0.1"}, True), ({"test": None}, True), ({"test": {}}, True)):
        net = network(PLAIN)
        assert net.meta["helix_version"] == __version__
        net.meta.update(change)
        net.folder = None
        called.clear()
        G.first_use(net, place.group, place.ref, place.steps, place.ds)
        assert bool(called) is checked and bool(net.checked) is checked, change
        called.clear()
        G.first_use(net, place.group, place.ref, place.steps, place.ds)
        assert not called                                                    # once


def test_the_numbers_of_a_trained_network_are_the_perfect_ones():
    """The helper of this file: what it answers is what the networks learn."""
    place = _place(CORRECTOR)
    net, good = network(CORRECTOR), perfect(place)
    ask = np.random.default_rng(0).uniform(0.9, 1.1, (5, net.arrays["in_mean"].size))
    ask[:, 0] = np.linspace(-0.5, 0.5, 5)
    a, b = net.ask(ask), good.ask(ask)
    assert np.abs(a - b)[:, :, 6:22].max() < 0.02 and T.GroupTraining(place, samples=1).settings == net.settings
