"""Multiparticle runs with the networks of groups of superposed field maps (surrogates.groups) against the same runs
through the field maps, on the public example: the same reference to the last bit, the same beam within the networks'
error, the field maps wherever a network was not trained for what the run has, and the particles outside its range."""
from __future__ import annotations

import copy
import json
import warnings

import numpy as np
import pytest

from linac_gen.surrogates import groups as G
from linac_gen.surrogates import registry
from tests.surrogates.groups_helpers import (
    BUNCHER,
    CORRECTOR,
    FAULTS,
    PLAIN,
    faulty,
    load,
    network,
    places,
    run,
    said_of,
    same_particles,
    size_error,
    use,
)

#: what the quickly trained networks are good to (the largest rms size, relative)
GOOD = 0.01


def _maps(group, name):
    return next(c for _z, c in group.children if c.name == name)


@pytest.fixture(autouse=True)
def _outside_rule(monkeypatch):
    monkeypatch.setenv(G.OUTSIDE_ENV, "maps")                       # (and what a test sets is undone after it)


# ---- the same beam ----------------------------------------------------------------------------------------------------------
def test_a_run_with_networks_gives_the_field_maps_beam():
    lattice, beam, sc = load()
    a, end_a = run(lattice, beam, sc)
    use(lattice)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # (no group falls back)
        b, end_b = run(lattice, beam, sc)
    # the reference, the rows and their places: to the last bit
    assert a.element_names == b.element_names
    for name in ("s", "ref_w_kin", "ref_phi_s", "ref_beta", "ref_frequency"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    for name in ("w_kin", "phi_s", "s", "frequency"):
        assert getattr(end_a.ref, name) == getattr(end_b.ref, name), name
    assert np.array_equal(end_a.lost, end_b.lost)
    sizes = [np.sqrt(np.asarray(r.sigma_matrix)[:, [0, 2, 4, 5], [0, 2, 4, 5]]) for r in (a, b)]
    assert np.abs(sizes[1] / sizes[0] - 1.0).max() < GOOD
    p, q = same_particles(end_a, end_b)
    assert np.abs(p - q).std(0)[[0, 2]].max() < 0.02 * p.std(0)[[0, 2]].min()        # particle by particle too
    # what the results say
    assert a.group_networks == ()
    assert [(n["element"], n["used"]) for n in b.group_networks] == [
        ("SUPERP_001", True), ("SUPERP_002", True), ("SUPERP_003", True)]
    assert G.summary(b.group_networks).startswith("networks for 3 of 3 groups of superposed field maps")


def test_the_rows_inside_a_group_are_among_those_of_the_maps():
    """With ``record_substeps``: through the maps a row per integration step, with a network one at the end of every
    space-charge step; the same beam there."""
    lattice, beam, sc = load(1000)
    a, _end = run(lattice, beam, sc, record_substeps=True)
    use(lattice)
    b, _end = run(lattice, beam, sc, record_substeps=True)
    kicks = sum(len(p.steps) for p in places(lattice, beam))
    assert len(b.s) >= kicks > 40 and len(a.s) > len(b.s)
    at = np.searchsorted(np.asarray(a.s) + 1e-6, b.s)
    assert np.abs(np.asarray(a.s)[at] - b.s).max() < 1e-6
    assert np.abs(np.asarray(a.ref_w_kin)[at] - b.ref_w_kin).max() < 1e-12
    sizes = [np.sqrt(np.asarray(r.sigma_matrix)[:, [0, 2, 4, 5], [0, 2, 4, 5]]) for r in (a, b)]
    assert np.abs(sizes[1] / sizes[0][at] - 1.0).max() < GOOD


def test_networks_switched_off_change_nothing():
    lattice, beam, sc = load(400)
    _r, a = run(lattice, beam, sc)
    use(lattice)
    with registry.suspended():
        r, b = run(lattice, beam, sc)
    assert a.particles.tobytes() == b.particles.tobytes() and r.group_networks == ()
    registry.clear()
    assert registry.list_groups() == {}
    _r, c = run(lattice, beam, sc)
    assert a.particles.tobytes() == c.particles.tobytes()


def test_other_settings_inside_the_ranges_need_no_training():
    lattice, beam, sc = load()
    for index, name, factor in ((CORRECTOR, "FMAP_001", 1.1), (CORRECTOR, "FMAP_002", 0.93), (BUNCHER, "FMAP_005", 1.15),
                                (BUNCHER, "FMAP_007", 1.08), (PLAIN, "FMAP_010", 0.95)):
        child = _maps(lattice.elements[index], name)
        child.kb, child.ke = factor * child.kb, factor * child.ke
    _maps(lattice.elements[CORRECTOR], "FMAP_003").kb = 9.0            # the corrector, at zero in the training
    _maps(lattice.elements[BUNCHER], "FMAP_005").phase = 290.0            # (-70: the bunch gains energy)
    a, end_a = run(lattice, beam, sc)
    use(lattice)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b, end_b = run(lattice, beam, sc)
    assert size_error(end_b, end_a) < GOOD
    centre = [np.asarray(r.centroid)[:, 0] for r in (a, b)]
    assert np.abs(centre[0]).max() > 0.3                                  # (mm) the corrector does steer
    assert np.abs(centre[1] - centre[0]).max() < 0.02
    p, q = same_particles(end_a, end_b)
    assert end_a.ref.w_kin - beam.energy > 0.03                          # (MeV) in the training it gained none
    assert np.all(np.abs(p.mean(0) - q.mean(0))[[4, 5]] < 0.02 * p.std(0)[[4, 5]])


def test_the_maps_own_factors_count():
    """A map's scale and its own error of the field, beside the factor on its card."""
    lattice, beam, sc = load()
    _maps(lattice.elements[PLAIN], "FMAP_009").scale = 1.12
    _maps(lattice.elements[PLAIN], "FMAP_010").voltage_rel = -0.06
    _maps(lattice.elements[BUNCHER], "FMAP_005").scale = 0.9
    _r, a = run(lattice, beam, sc)
    use(lattice)
    r, b = run(lattice, beam, sc)
    assert all(n["used"] for n in r.group_networks)
    assert size_error(b, a) < GOOD
    _maps(lattice.elements[PLAIN], "FMAP_010").voltage_rel = 0.3
    with pytest.warns(UserWarning, match=r"FMAP_010 \(quad\) is at 1.3 of"):
        run(lattice, beam, sc)


def test_misalignments_and_cavity_errors_act_as_through_the_maps():
    lattice, beam, sc = load()
    lattice.elements[CORRECTOR].dx, lattice.elements[CORRECTOR].dy = 0.6, -0.4
    lattice.elements[PLAIN].tilt_deg = 2.0
    lattice.elements[BUNCHER].voltage_rel, lattice.elements[BUNCHER].phase_offset = 0.05, 8.0
    _r, a = run(lattice, beam, sc)
    use(lattice)
    r, b = run(lattice, beam, sc)
    assert all(n["used"] for n in r.group_networks)
    assert size_error(b, a) < GOOD
    p, q = same_particles(a, b)
    assert np.abs(p.mean(0)[[0, 2]]).min() > 0.05                         # off the axis
    assert np.abs(p.mean(0) - q.mean(0))[[0, 2]].max() < 0.01
    assert a.ref.w_kin == b.ref.w_kin


# ---- where the group keeps its field maps ------------------------------------------------------------------------------------
def _quad(lattice):
    _maps(lattice.elements[CORRECTOR], "FMAP_001").kb *= 1.3


def _corrector(lattice):
    _maps(lattice.elements[CORRECTOR], "FMAP_003").kb = 500.0


def _amplitude(lattice):
    _maps(lattice.elements[BUNCHER], "FMAP_005").ke *= 0.5


def _phase(lattice):
    _maps(lattice.elements[BUNCHER], "FMAP_005").phase_offset = 100.0


def _moved(lattice):
    group = lattice.elements[PLAIN]
    group.children[1] = (group.children[1][0] + 1.0, group.children[1][1])


def _edited(lattice):
    child = _maps(lattice.elements[PLAIN], "FMAP_009")
    child.field_data = copy.deepcopy(child.field_data)
    for channel in child.field_data.channels.values():
        channel.Fy[3, 4, 5] += 1e-6


def _frequency(lattice):
    child = _maps(lattice.elements[BUNCHER], "FMAP_005")
    child.frequency = 1.01 * child.frequency


@pytest.mark.parametrize("change, index, why", [
    (_quad, CORRECTOR, r"FMAP_001 \(quad\) is at 1.3 of the training lattice's; trained from 0.8 to 1.2"),
    (_corrector, CORRECTOR, r"FMAP_003 \(steerer\) is at 500; trained from"),
    (_amplitude, BUNCHER, r"FMAP_005 \(gap.edz\) is at 0.5 of|FMAP_005 \(gap\) is at 0.5 of"),
    (_phase, BUNCHER, "the RF phase is"),
    (_moved, PLAIN, "its field maps, their places or their frequency"),
    (_edited, PLAIN, "its field maps, their places or their frequency"),
    (_frequency, BUNCHER, "its field maps, their places or their frequency"),
])
def test_outside_its_training_a_group_goes_through_its_maps(change, index, why):
    """... and says why, and the run is then the one without a network, to the last bit."""
    lattice, beam, sc = load(400)
    change(lattice)
    _r, a = run(lattice, beam, sc)
    use(lattice, index)
    with pytest.warns(UserWarning, match=f"through its field maps, not its network: .*({why})"):
        r, b = run(lattice, beam, sc)
    assert a.particles.tobytes() == b.particles.tobytes()
    assert not said_of(r, lattice.elements[index].name)["used"] and len(r.group_networks) == 3
    assert all(q["why"] == "no network is in use for it" for q in r.group_networks if q["element"] != lattice.elements[index].name)


def test_other_steps_another_particle_and_one_matrix_go_through_the_maps():
    from dataclasses import replace

    from linac_gen.core import momentum
    lattice, beam, sc = load(300)
    use(lattice, PLAIN)
    for step, why in (({"sc_steps_per_metre": 50.0}, "space-charge kicks in it, the training had"),
                      ({"integration_steps_per_metre": 10_000.0}, "integration steps in it, the training had")):
        other = copy.deepcopy(lattice)
        other.step_config = replace(lattice.step_config, **step)
        with pytest.warns(UserWarning, match=why):
            run(other, beam, sc)
    config = copy.deepcopy(beam)
    config.species = "deuteron"
    with pytest.warns(UserWarning, match="another particle"):
        run(lattice, config, sc)
    # the same mass with the other charge; as many kicks at other places
    net, place = network(PLAIN), next(p for p in places(lattice, beam) if p.index == PLAIN)
    steps, ref = int(sum(place.steps)), place.ref.copy()
    net.check(place.group, ref, place.edges, steps)
    ref.species = replace(ref.species, charge=-1)
    with pytest.raises(G.NotTrained, match="another particle"):
        net.check(place.group, ref, place.edges, steps)
    edges = place.edges.copy()
    edges[1:-1] += 0.1
    with pytest.raises(G.NotTrained, match="not where they were in the training"):
        net.check(place.group, place.ref, edges, steps)
    kept = momentum.enabled()
    try:
        momentum.set_enabled(False)
        with pytest.warns(UserWarning, match="the reference's momentum"):
            run(lattice, beam, sc)
    finally:
        momentum.set_enabled(kept)


def test_an_energy_off_the_training_goes_through_the_maps():
    lattice, beam, sc = load(300, energy=5.6)
    use(lattice, PLAIN)
    with pytest.warns(UserWarning, match="the reference energy is .* keV off the training's"):
        run(lattice, beam, sc)


def test_the_same_maps_in_another_file_keep_their_network(tmp_path):
    """The network is found by the maps themselves: a copy of the example under other file names has it."""
    import shutil

    from linac_gen.io.tracewin_parser import parse_tracewin
    from tests.surrogates.groups_helpers import EXAMPLE
    for f in EXAMPLE.iterdir():
        if f.is_file():
            shutil.copy(f, tmp_path / f.name.replace("quad", "lens"))
    deck = tmp_path / "line.dat"
    deck.write_text(deck.read_text().replace(" quad", " lens"))
    other, _ = parse_tracewin(str(deck))
    lattice, _beam, _sc = load()
    for i in (CORRECTOR, BUNCHER, PLAIN):
        assert G.identity(other.elements[i]) == G.identity(lattice.elements[i]) == network(i).meta["identity"]
    assert len({G.identity(lattice.elements[i]) for i in (CORRECTOR, BUNCHER, PLAIN)}) == 3


def test_a_changed_map_is_another_map():
    """The maps are recognised by their values, also when these change after they were read once."""
    lattice, _beam, _sc = load()
    group = lattice.elements[PLAIN]
    before = G.identity(group)
    channel = next(ch for ch in group.children[0][1].field_data.channels.values() if ch.Fy is not None)
    kept = channel.Fy
    channel.Fy = 1.001 * kept
    assert G.identity(group) != before
    channel.Fy = kept
    assert G.identity(group) == before


# ---- single particles outside the trained range ------------------------------------------------------------------------------
def test_particles_outside_the_range_go_through_the_field_maps():
    """A particle further from the axis than the training went: where the maps put it, not where the network's series
    would, and counted; without space charge, so that nothing else moves it."""
    lattice, beam, _sc = load(300, current=0.0)
    lattice = copy.deepcopy(lattice)
    lattice.elements = lattice.elements[PLAIN:]                      # the last triplet alone
    rng = np.random.default_rng(2)
    start = rng.normal(size=(300, 6)) * [1.0, 2.0, 1.0, 2.0, 5.0, 0.01]
    start[:40, 0] = 14.0 + 0.5 * rng.random(40)                       # trained to 10 mm; the pipe is at 15 mm
    start[:40, 1] = start[:40, 2] = 0.0
    start[40:60, 5] = 1.2                                             # trained to 0.35 MeV
    _r, a = run(lattice, beam, None, start=start)
    registry.register_group(network(PLAIN), lattice.elements[0].name)
    r, b = run(lattice, beam, None, start=start)
    (note,) = r.group_networks
    assert note["used"] and note["through_maps"] >= 60
    assert note["passages"]["radius"] >= 40 and note["passages"]["energy"] >= 20 and note["passages"]["phase"] == 0
    assert np.array_equal(a.lost, b.lost)
    off = np.abs(a.particles - b.particles)
    assert off[40:60, :4].max() < 1e-3                                # the maps all the way: only their steps differ
    G.set_outside("network")
    r, c = run(lattice, beam, None, start=start)
    assert r.group_networks[0]["through_maps"] == 0 and r.group_networks[0]["outside"] == "network"
    worse = np.abs(a.particles - c.particles)
    alive = ~a.lost & ~c.lost
    assert np.median(worse[:40][alive[:40], 0]) > 4.0 * np.median(off[:40][alive[:40], 0])
    assert worse[40:60, :4].max() > 4.0 * off[40:60, :4].max()


def test_the_rule_for_particles_outside(monkeypatch):
    """Without a word from the user the field maps; a word that is neither rule is an error, not one of the two."""
    monkeypatch.delenv(G.OUTSIDE_ENV)
    assert G.outside_rule() == "maps"
    monkeypatch.setenv(G.OUTSIDE_ENV, "")
    assert G.outside_rule() == "maps"
    monkeypatch.setenv(G.OUTSIDE_ENV, " Network ")
    assert G.outside_rule() == "network"
    G.set_outside("maps")
    assert G.outside_rule() == "maps"
    with pytest.raises(ValueError, match="neither 'maps' nor 'network'"):
        G.set_outside("networks")
    assert G.outside_rule() == "maps"
    monkeypatch.setenv(G.OUTSIDE_ENV, "networks")
    with pytest.raises(ValueError, match="'maps' or 'network'"):
        G.outside_rule()


def test_the_beam_is_lost_where_the_maps_lose_it():
    lattice, beam, _sc = load(3000, current=0.0, emit_nx=4.0, emit_ny=4.0)
    a, end_a = run(lattice, beam, None)
    use(lattice)
    b, end_b = run(lattice, beam, None)
    lost = [{q[0]: q for q in e._loss_list} for e in (end_a, end_b)]
    assert len(lost[0]) > 150
    assert len(set(lost[0]) ^ set(lost[1])) <= 0.05 * len(lost[0])
    both = set(lost[0]) & set(lost[1])
    assert np.median([abs(lost[0][i][1] - lost[1][i][1]) for i in both]) < 1.0             # mm
    assert np.mean([lost[0][i][5] == lost[1][i][5] for i in both]) > 0.95                      # the same element


def test_a_pipe_profile_is_checked_along_the_group():
    """An aperture map of the group (.ouv): particles are lost inside the slices, at the maps' places."""
    lattice, beam, _sc = load(2000, current=0.0)
    lattice = copy.deepcopy(lattice)
    lattice.elements = lattice.elements[PLAIN:]
    group = lattice.elements[0]
    z = np.array([0.0, 140.0, 141.0, 180.0, 181.0, group.length])
    r = np.array([15.0, 15.0, 4.0, 4.0, 15.0, 15.0])
    group.field_data.pipe_radius_profile = (z, r, r)
    start = np.random.default_rng(3).normal(size=(2000, 6)) * [2.0, 6.0, 2.0, 6.0, 5.0, 0.01]
    _r, a = run(lattice, beam, None, start=start)
    registry.register_group(network(PLAIN), group.name)
    _r, b = run(lattice, beam, None, start=start)
    inside = [{q[0]: q for q in e._loss_list if q[5] == group.name} for e in (a, b)]
    assert len(inside[0]) > 150
    assert len(set(inside[0]) ^ set(inside[1])) <= 0.03 * len(inside[0])
    both = sorted(set(inside[0]) & set(inside[1]))
    s = np.array([[inside[0][i][1], inside[1][i][1]] for i in both])
    assert np.abs(s[:, 0] - s[:, 1]).max() < 6.0 and np.median(np.abs(s[:, 0] - s[:, 1])) < 0.2


def test_diagnostics_inside_a_group():
    from linac_gen.elements.marker import Marker
    lattice, beam, sc = load(1000)
    marks = [(50.0, Marker("IN_1")), (222.3, Marker("IN_2")), (360.0, Marker("IN_3"))]
    lattice.elements[PLAIN].interior_markers = marks
    a, _end = run(lattice, beam, sc)
    use(lattice)
    b, _end = run(lattice, beam, sc)
    names = [n for n in a.element_names if n.startswith("IN_")]
    assert names == ["IN_1", "IN_2", "IN_3"] and a.element_names == b.element_names
    assert np.array_equal(a.s, b.s)
    row = [i for i, n in enumerate(a.element_names) if n.startswith("IN_")]
    sizes = [np.sqrt(np.asarray(r.sigma_matrix)[row][:, [0, 2], [0, 2]]) for r in (a, b)]
    assert np.abs(sizes[1] / sizes[0] - 1.0).max() < GOOD


def test_a_continuous_beam():
    """A beam without bunches through the group without a cavity, with the network of the bunched beam's run."""
    lattice, beam, _sc = load(1000, current=0.0)
    lattice = copy.deepcopy(lattice)
    lattice.elements = lattice.elements[PLAIN:]
    start = np.random.default_rng(4).normal(size=(1000, 6)) * [1.5, 3.0, 1.5, 3.0, 0.0, 0.01]
    start[:, 4] = np.random.default_rng(5).uniform(-180.0, 180.0, 1000)
    _r, a = run(lattice, beam, None, start=start)
    registry.register_group(network(PLAIN), lattice.elements[0].name)
    r, b = run(lattice, beam, None, start=start)
    assert r.group_networks[0]["used"] and r.group_networks[0]["passages"]["phase"] == 0
    assert size_error(b, a) < GOOD


# ---- files and results ---------------------------------------------------------------------------------------------------------
def test_a_network_is_saved_and_read_back(tmp_path):
    net = network(BUNCHER)
    net.meta["note"] = {"none": float("nan"), "all": [np.float64("inf"), np.int64(3)]}
    folder = net.save(tmp_path / "a")
    text = (folder / "metadata.json").read_text()                       # (JSON has no word for these numbers)
    assert json.loads(text, parse_constant=pytest.fail)["note"] == {"none": None, "all": [None, 3]}
    back = G.load_network(folder)
    values, between = np.array([1.1, 0.9, 1.0, 1.05]), np.zeros(1)
    for p, q in zip(net.series(values, between), back.series(values, between), strict=True):
        assert p.tobytes() == q.tobytes()
    assert back.settings == net.settings and back.nominal == net.nominal and back.stamp == net.stamp
    # a file changed on disk, one of another layout, a folder that was not finished
    data = bytearray((folder / "network.npz").read_bytes())
    data[len(data) // 2] ^= 1
    (folder / "network.npz").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="not the file"):
        G.load_network(folder)
    meta = json.loads((folder / "metadata.json").read_text())
    (folder / "metadata.json").write_text(json.dumps({**meta, "format": 99}))
    with pytest.raises(ValueError, match="format 99"):
        G.load_network(folder)
    (folder / "metadata.json").unlink()
    with pytest.raises(OSError):
        G.load_network(folder)


def test_a_network_of_another_version_is_checked_once(tmp_path, monkeypatch):
    lattice, beam, _sc = load(200, current=0.0)
    name = lattice.elements[PLAIN].name
    good = network(PLAIN)
    good.meta["helix_version"] = "0.0.1"
    good = G.load_network(good.save(tmp_path / "good"))
    registry.register_group(good, name)
    r, _end = run(lattice, beam, None)
    assert said_of(r, name)["used"]
    found = json.loads((tmp_path / "good" / "checked.json").read_text())
    (sizes,) = found.values()
    assert sizes.pop("network") == good.stamp
    assert 0.0 < max(v for v in sizes.values() if v is not None) < G.SIZE_LIMIT
    # not again: neither in this process nor in one that reads the folder
    monkeypatch.setattr(G.GroupWalk, "_through_maps", lambda *a: pytest.fail("checked again"))
    registry.register_group(G.load_network(tmp_path / "good"), name)
    r, _end = run(lattice, beam, None)
    assert said_of(r, name)["used"]
    monkeypatch.undo()
    # one that no longer gives what the field maps give is refused, and the run goes through the maps
    bad = network(PLAIN)
    bad.meta["helix_version"] = "0.0.1"
    bad.arrays["linear"] = bad.arrays["linear"].copy()
    bad.arrays["linear"][0, 6 * 1 + 4::G.N_OUT] += 0.01                     # (dx'/dx of every slice)
    bad = G.load_network(bad.save(tmp_path / "bad"))
    registry.register_group(bad, name)
    with pytest.warns(UserWarning, match="HELIX 0.0.1 trained it.*train it again"):
        r, _end = run(lattice, beam, None)
    assert not said_of(r, name)["used"]


@pytest.mark.parametrize("fault", FAULTS)
def test_the_check_of_another_versions_network_sees_its_faults(fault):
    lattice, beam, _sc = load(200, current=0.0)
    _maps(lattice.elements[CORRECTOR], "FMAP_003").kb = 18.0
    index, wrong, why = FAULTS[fault]
    good, bad = network(index), faulty(network(index), wrong)
    for net in (good, bad):
        net.meta["helix_version"], net.folder = "0.0.1", None
    registry.register_group(good, lattice.elements[index].name)
    r, _end = run(lattice, beam, None)
    assert said_of(r, lattice.elements[index].name)["used"]
    registry.register_group(bad, lattice.elements[index].name)
    with pytest.warns(UserWarning, match=f"HELIX 0.0.1 trained it.*({why}).*train it again"):
        r, _end = run(lattice, beam, None)
    assert not said_of(r, lattice.elements[index].name)["used"]


def test_a_network_that_failed_its_test_is_not_used():
    lattice, beam, _sc = load(200, current=0.0)
    net = network(PLAIN)
    net.meta["failed"] = "its test after the training gave an error of 3.9 % in the rms beam size, more than 1 %"
    registry.register_group(net, lattice.elements[PLAIN].name)
    with pytest.warns(UserWarning, match="its test after the training gave an error of 3.9 %"):
        r, _end = run(lattice, beam, None)
    assert not said_of(r, lattice.elements[PLAIN].name)["used"]


def test_the_results_file_names_the_networks(tmp_path):
    import h5py

    from linac_gen.io.hdf5_output import save_results_hdf5
    lattice, beam, sc = load(200)
    use(lattice)
    _maps(lattice.elements[CORRECTOR], "FMAP_001").kb *= 1.3
    with pytest.warns(UserWarning, match="FMAP_001"):
        r, _end = run(lattice, beam, sc)
    save_results_hdf5(r, str(tmp_path / "r.h5"), beam_config=beam, lattice=lattice)
    with h5py.File(tmp_path / "r.h5", "r") as f:
        notes = json.loads(f["provenance"].attrs["group_networks"])
    assert [n["used"] for n in notes] == [False, True, True]
    assert "FMAP_001" in notes[0]["why"] and len(notes[1]["sha256"]) == 16


# ---- what else runs through a group ----------------------------------------------------------------------------------------------
def test_the_way_back_uses_the_maps_and_says_so():
    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import create_beam
    from linac_gen.tracking.backtrack import BacktrackWarning, backtrack_distribution
    lattice, beam, _sc = load(200, current=0.0)
    b = create_beam(beam, seed=1)                                         # through the maps: nothing to say
    entrance = b.ref.copy()
    Simulation(lattice, b).run()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        backtrack_distribution(lattice, b, entrance)
    assert not [w for w in said if "network" in str(w.message)]
    use(lattice)
    b = create_beam(beam, seed=1)
    start, entrance = b.particles.copy(), b.ref.copy()
    Simulation(lattice, b).run()
    with pytest.warns(BacktrackWarning, match="its network pushed the beam in the forward run"):
        backtrack_distribution(lattice, b, entrance)
    ok = ~b.lost
    assert np.count_nonzero(ok) > 190
    assert np.abs(b.particles[ok, 0] - start[ok, 0]).std() < 0.01 * start[ok, 0].std()


def test_envelope_runs_and_matrices_do_not_ask_the_networks():
    from linac_gen.cli import common
    lattice, beam, _sc = load(current=0.0)
    a = common.run_envelope_sim(copy.deepcopy(lattice), beam)
    use(lattice)
    b = common.run_envelope_sim(copy.deepcopy(lattice), beam)
    assert np.array_equal(np.asarray(a.sigma_matrix), np.asarray(b.sigma_matrix))


def test_only_straight_groups_can_have_one():
    lattice, _beam, _sc = load()
    assert [i for i, e in enumerate(lattice.elements) if G.is_group(e)] == [CORRECTOR, BUNCHER, PLAIN]
    from linac_gen.elements.curved_field_map import CurvedFieldMapCluster
    assert not G.is_group(object.__new__(CurvedFieldMapCluster))


def test_a_copy_of_the_lattice_shares_the_fields():
    lattice, _beam, _sc = load()
    other = G.copy_lattice(lattice)
    for i in (CORRECTOR, BUNCHER, PLAIN):
        for (za, a), (zb, b) in zip(lattice.elements[i].children, other.elements[i].children, strict=True):
            assert za == zb and a is not b and a.field_data is b.field_data
    _maps(other.elements[PLAIN], "FMAP_009").kb = 1.0
    assert _maps(lattice.elements[PLAIN], "FMAP_009").kb == 17.0
