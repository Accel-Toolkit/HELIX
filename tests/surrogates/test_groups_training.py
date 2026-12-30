"""The training of the networks for groups of superposed field maps (surrogates.group_training): which settings a group
has and how far they are varied, the numbers of a slice against HELIX's own push and matrices, the test after it, the
processes, stopping."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from linac_gen.surrogates import group_training as T
from linac_gen.surrogates import groups as G
from tests.surrogates.groups_helpers import (
    BUNCHER,
    CORRECTOR,
    FAULTS,
    NO_NUMBER,
    PLAIN,
    QUICK,
    faulty,
    load,
    network,
    places,
)


def _place(index, **ranges):
    lattice, beam, _sc = load()
    return next(p for p in places(lattice, beam) if p.index == index), T.Ranges(**ranges)


# ---- the settings ---------------------------------------------------------------------------------------------------------------
def test_the_settings_follow_from_the_maps():
    place, ranges = _place(CORRECTOR)
    assert [T.kind_of(c) for _z, c in place.group.children] == ["quadrupole", "quadrupole", "corrector", "quadrupole"]
    s = T.settings_of(place, ranges)
    assert [(q.kind, q.maps) for q in s] == [("relative", (0,)), ("relative", (1,)), ("relative", (3,)), ("factor", (2,))]
    assert [(q.low, q.high) for q in s[:3]] == [(0.8, 1.2)] * 3
    # the corrector, at zero in the lattice: from minus to plus the factor that gives 4 mrad (1 mT over 60 mm at factor 1,
    # 0.3238 T m), rounded up to two digits
    beta_rho = np.sqrt(5.0 * (5.0 + 2 * 938.272)) / 299.792458
    kick = 1e-3 * 0.060 / beta_rho * 1e3
    assert s[3].high == -s[3].low and 4.0 <= s[3].high * kick < 4.0 * 1.1
    place, ranges = _place(BUNCHER)
    s = T.settings_of(place, ranges)
    assert [q.kind for q in s] == ["rf", "relative", "relative", "relative"] and s[0].maps == (0,)
    assert s[0].phase == 0.0                                          # (there is no second cavity)


def test_ranges_can_be_set():
    place, ranges = _place(CORRECTOR, magnets=0.1, corrector_mrad=8.0, limits={"FMAP_002": (0.5, 1.6)})
    s = T.settings_of(place, ranges)
    assert [(q.low, q.high) for q in s[:3]] == [(0.9, 1.1), (0.5, 1.6), (0.9, 1.1)]
    small = T.settings_of(*_place(CORRECTOR))[3].high
    assert 1.8 * small < s[3].high < 2.2 * small
    assert T.settings_of(*_place(CORRECTOR, corrector_factor=2.0))[3].high == 2.0
    with pytest.raises(ValueError, match="a range from 1.2 to 0.8"):
        T.settings_of(*_place(PLAIN, limits={"FMAP_009": (1.2, 0.8)}))


def test_a_corrector_that_is_on_reaches_twice_its_setting():
    lattice, beam, _sc = load()
    lattice.elements[CORRECTOR].children[2][1].kb = -90.0
    place = places(lattice, beam)[0]
    assert T.settings_of(place, T.Ranges())[3].high == 180.0


def test_magnets_on_one_supply_are_one_setting():
    place, ranges = _place(PLAIN, tied=(("FMAP_009", "FMAP_011"),))
    s = T.settings_of(place, ranges)
    assert [(q.kind, q.maps) for q in s] == [("relative", (0, 2)), ("relative", (1,))]
    with pytest.raises(ValueError, match="cannot be tied"):
        T.settings_of(*_place(CORRECTOR, tied=(("FMAP_001", "FMAP_003"),)))
    with pytest.raises(ValueError, match="cannot be tied"):
        T.settings_of(*_place(BUNCHER, tied=(("FMAP_005", "FMAP_006"),)))


def test_tied_maps_must_be_set_together():
    """The network of a triplet whose outer magnets share a supply answers when both have the same factor, and not when
    one is changed alone."""
    place, ranges = _place(PLAIN, tied=(("FMAP_009", "FMAP_011"),))
    net = T.GroupTraining(place, ranges, samples=60, test_samples=0, epochs=2).run()
    group = G.copy_group(place.group)
    for i in (0, 2):
        group.children[i][1].kb *= 1.1
    assert np.allclose(net.values(group), [1.1, 1.0])
    group.children[0][1].kb /= 1.1
    with pytest.raises(G.NotTrained, match="are not set together"):
        net.values(group)


def test_a_magnet_at_zero_is_held_there():
    lattice, beam, _sc = load()
    group = lattice.elements[PLAIN]
    group.children[1][1].kb = 0.0
    place = next(p for p in places(lattice, beam) if p.index == PLAIN)
    assert [q.maps for q in T.settings_of(place, T.Ranges())] == [(0,), (2,)]
    net = T.GroupTraining(place, samples=60, test_samples=0, epochs=2).run()
    group.children[1][1].kb = -1.0
    with pytest.raises(G.NotTrained, match="FMAP_010 was held in the training at another setting"):
        net.values(group)


def test_a_corrector_cut_in_two_is_one_magnet():
    """The same corrector's map, its first part at the end of one group and the rest at the start of the next (as decks
    have it where a group ends inside a magnet's field): one setting, one range, the kick of both parts together."""
    import copy

    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    lattice, beam, _sc = load()
    steerer = lattice.elements[CORRECTOR].children[2][1]
    quad = lattice.elements[PLAIN].children[0][1]
    first, rest = copy.copy(steerer), copy.copy(steerer)
    first.name, rest.name = "HEAD", "TAIL"
    first.length = 70.0
    a = SuperposedFieldMap("A", [(0.0, quad), (90.0, first)])
    b = SuperposedFieldMap("B", [(-70.0, rest), (20.0, copy.copy(quad))])
    a.aperture = b.aperture = 15.0
    assert abs(a.length - 160.0) < 1e-9
    lattice.elements = [a, b]
    pa, pb = places(lattice, beam)
    assert pa.correctors[1] == pb.correctors[0]                       # the same magnet, the same kick
    (whole,) = _place(CORRECTOR)[0].correctors.values()
    assert pa.correctors[1][1] == pytest.approx(whole[1], rel=0.03)   # (as if it were not cut)
    alone = T.settings_of(*_place(CORRECTOR))[3].high
    for p in (pa, pb):
        assert T.settings_of(p, T.Ranges())[-1].high == pytest.approx(alone, rel=0.05)
    # another factor on the second part: two magnets
    rest.kb = 5.0
    pa, pb = places(lattice, beam)
    assert pa.correctors[1][0] != pb.correctors[0][0]


def test_what_cannot_have_a_network():
    lattice, beam, _sc = load()
    assert T.why_not(lattice.elements[1]) == "not a group of superposed maps on a straight axis"
    assert [T.why_not(lattice.elements[i]) for i in (CORRECTOR, BUNCHER, PLAIN)] == ["", "", ""]
    for _z, c in lattice.elements[PLAIN].children:
        c.kb = 0.0
    place = next(p for p in places(lattice, beam) if p.index == PLAIN)
    with pytest.raises(ValueError, match="every map of it stands at zero"):
        T.GroupTraining(place)


def test_the_places_of_a_lattice():
    """Those of the named groups where names are given, in the lattice's order; and the groups are left as before a run."""
    from linac_gen.cli import common
    lattice, beam, _sc = load()
    ref = common.build_ref(beam)
    assert [q.group.name for q in T.places_of(lattice, ref)] == ["SUPERP_001", "SUPERP_002", "SUPERP_003"]
    assert [q.group.name for q in T.places_of(lattice, ref, names=["SUPERP_003", "SUPERP_001"])] == ["SUPERP_001", "SUPERP_003"]
    assert T.places_of(lattice, ref, names=[]) == []
    for q in T.places_of(lattice, ref):
        g = q.group
        assert (g._z_cursor, g._z_history, g._ref_entry, g._step_idx, g._phi_s_at_entrance) == (0.0, [], None, 0, 0.0)


def test_a_range_that_is_empty():
    place, ranges = _place(PLAIN)
    ranges.limits["FMAP_010"] = (1.0, 1.0)                               # (put in behind the check of ``Ranges`` itself)
    with pytest.raises(ValueError, match="^FMAP_010: a range from 1 to 1$"):
        T.settings_of(place, ranges)


def test_a_name_in_the_ranges_that_no_map_has(tmp_path):
    """Said before the first group is trained (here the training is stopped as it begins)."""
    from linac_gen.core.cancelled import OperationCancelled
    place, _r = _place(PLAIN)
    ranges = T.Ranges(limits={"NOPE": (0.5, 1.5), "FMAP_010": (0.9, 1.1)})
    assert T.unknown_maps([place], ranges) == ["NOPE"]
    said = "^NOPE: no field map of the groups to train; what the ranges say of it is not used$"
    with pytest.warns(UserWarning, match=said), pytest.raises(OperationCancelled):
        T.train_groups([place], ranges, workers=1, root=tmp_path, should_stop=lambda: True, **QUICK)


def test_maps_that_no_network_is_for():
    """RF and static fields in one map; maps without any field."""
    import copy
    lattice, _beam, _sc = load()
    group = G.copy_group(lattice.elements[BUNCHER])
    gap, quad = group.children[0][1], group.children[1][1]
    gap.field_data = copy.copy(gap.field_data)
    gap.field_data.channels = {**gap.field_data.channels, **quad.field_data.channels}
    assert T.kind_of(gap) == "mixed" and T.why_not(group) == "FMAP_005 has RF and static fields in one map"
    empty = G.copy_group(lattice.elements[PLAIN])
    for _z, c in empty.children:
        c.field_data = copy.copy(c.field_data)
        c.field_data.channels = {key: copy.copy(ch) for key, ch in c.field_data.channels.items()}
        for ch in c.field_data.channels.values():
            ch.Fx, ch.Fy, ch.Fz = (np.zeros_like(q) for q in (ch.Fx, ch.Fy, ch.Fz))
    assert [T.kind_of(c) for _z, c in empty.children] == ["", "", ""] and T.why_not(empty) == "its maps have no field"
    assert T.why_not(lattice.elements[PLAIN]) == "" and T.why_not(lattice.elements[BUNCHER]) == ""


# ---- the numbers of a slice -------------------------------------------------------------------------------------------------------
def test_the_slices_multiplied_are_the_groups_matrix():
    """The linear maps of the slices at the lattice's own settings, multiplied: the transverse matrix HELIX's envelope
    has for the group (``fitted_matrix``, from its own probe particles), and the determinant of a map that does not
    accelerate, one; with the buncher, (p_in / p_out)^2."""
    for index in (CORRECTOR, BUNCHER, PLAIN):
        place, _r = _place(index)
        t = T.GroupTraining(place, samples=1, test_samples=0)
        now = G.settings_record(place.group)
        own = [1.0 if s.kind != "factor" else now[s.maps[0]][1] for s in t.settings]
        y = t.numbers(np.array([[0.0, 0.0, *own]]))[0]
        M = np.eye(4)
        for k in range(len(y)):
            M = y[k, 6:22].reshape(4, 4) @ M
        group = G.copy_group(place.group)
        want = np.asarray(group.fitted_matrix(place.ref.copy()))[:4, :4]
        assert np.abs(M - want).max() < 4e-3 * np.abs(want).max()
        assert np.linalg.det(M) == pytest.approx(1.0, abs=2e-3)
        assert np.linalg.det(M[:2, :2]) == pytest.approx(np.linalg.det(M[2:, 2:]), abs=1e-3)


def test_the_linear_part_of_a_sextupole_is_a_drift():
    """The linear numbers of a slice come from particles on both sides of the axis: a field that grows with the square of
    the distance leaves nothing in them."""
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    from linac_gen.io.field_map_data import FieldChannel, FieldMapData
    from linac_gen.io.tracewin_geom import Channel
    x, z = np.linspace(-15.0, 15.0, 31), np.linspace(0.0, 100.0, 41)
    X, Y, Z = np.meshgrid(x, x, z, indexing="ij")
    rise = 1e-3 * np.sin(np.pi * Z / 100.0) ** 2                          # (T/mm^2: 0.1 T at 10 mm in the middle)
    channel = FieldChannel(geometry=7, x=x, y=x, z=z, Fx=2.0 * rise * X * Y, Fy=rise * (X * X - Y * Y), Fz=0.0 * Z)
    magnet = FieldMap3D("S1", 100.0, FieldMapData(z=z, channels={Channel.STAT_B: channel}), ke=0.0, kb=1.0, aperture=15.0,
                        n_steps=40)
    lattice, beam, _sc = load(10)
    lattice.elements[PLAIN] = SuperposedFieldMap("GROUP", [(0.0, magnet)], aperture=15.0, clock_at_start=True)
    place = next(q for q in places(lattice, beam) if q.index == PLAIN)
    t = T.GroupTraining(place, samples=1, test_samples=0)
    y = t.numbers(np.array([[0.0, 0.0, 1.0]]))[0]
    assert np.abs(y[:, 30:57]).max() > 1e-3                              # the magnet is there
    for k in range(len(y)):
        length = 1e-3 * float(t.edges[k + 1] - t.edges[k])
        drift = np.array([[1, length, 0, 0], [0, 1, 0, 0], [0, 0, 1, length], [0, 0, 0, 1]])
        assert np.abs(y[k, 6:22].reshape(4, 4) - drift).max() < 1e-4, k         # (from one side: 0.01 and more)


def test_the_last_sample_is_the_lattices_own_setting():
    lattice, beam, _sc = load()
    steerer = next(c for _z, c in lattice.elements[CORRECTOR].children if c.name == "FMAP_003")
    steerer.kb = 7.0
    place = next(q for q in places(lattice, beam) if q.index == CORRECTOR)
    t = T.GroupTraining(place, samples=10, test_samples=1, epochs=1)
    t.data()
    assert [s.kind for s in t.settings] == ["relative", "relative", "relative", "factor"] and len(t.X) == 12
    assert t.X[-1].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 7.0]


def test_the_size_error_of_the_slices_is_a_part_of_the_size():
    """Numbers that make the beam 3 % wider in x behind the group: an error of 0.03 in x, none in y."""
    from types import SimpleNamespace
    place, _r = _place(PLAIN)
    t = T.GroupTraining(place, samples=10, test_samples=3, epochs=1)
    t.data()
    truth = t.Y[10:13]
    wrong = truth.copy()
    wrong[:, -1, 6:10] *= 1.03                                           # (the last slice: x behind it from all four)
    found = t._test_slices(SimpleNamespace(ask=lambda _features: wrong), t.X[10:13], truth, t._beam_sigma()[:4, :4])
    assert found["settings"] == 3 and found["size_x"] == pytest.approx(0.03, rel=1e-6) and found["size_y"] < 1e-12
    assert G.failure(network(PLAIN), {"size_x": found["size_x"], "size_y": found["size_y"], "centre": 0.0}).startswith(
        "an error of 3.0 % in the rms beam size")


def test_the_beam_of_the_test_is_compared_without_its_lost_particles(monkeypatch):
    place, _r = _place(PLAIN)
    t = T.GroupTraining(place, samples=10, test_samples=1, epochs=1)
    t.X = np.array([[0.0, 0.0, 1.0, 1.0, 1.0]])                           # (the lattice's own setting, as ``data`` ends)
    seen, errors, half = [], G.beam_errors, G.GroupWalk.half

    def half_and_three_lost(self, k):
        half(self, k)
        self.beam.lost[:3] = True

    def counted(net, beam, truth):
        seen.append((len(beam), len(truth)))
        return errors(net, beam, truth)

    monkeypatch.setattr(G.GroupWalk, "half", half_and_three_lost)
    monkeypatch.setattr(G, "beam_errors", counted)
    out = t._test_beam(network(PLAIN), t._beam_sigma(), 2, 50)
    # (the network's check at its first use, where this is it, has a beam of its own, of 300)
    assert out["settings"] == 2 and seen[-2:] == [(47, 47), (47, 47)] and set(seen) <= {(47, 47), (297, 297)}


def test_the_cavities_of_a_test_beam_are_set_from_the_clock():
    """Whatever rule the lattice has for their phases; and the reference meets them at the phases asked for."""
    place, _r = _place(BUNCHER)
    t = T.GroupTraining(place, samples=1, test_samples=0)
    group = G.copy_group(place.group)
    gap = group.children[t.cavities[0]][1]
    gap.p_flag, amplitude = 1, gap.ke                                    # (a synchronous phase)
    X = np.array([[20.0, 0.0, 1.05, 1.0, 1.0, 1.0]])
    t._walker(X, 1)                                                      # (the reference's phases in the lattice)
    t._set(group, X[0, 2:], 20.0, t._between(X)[0], place.ref.copy())
    assert gap.p_flag == T.P_CLOCK and gap.ke == pytest.approx(1.05 * amplitude)
    probe = G.copy_group(group)
    states = G.reference_states(probe, place.ref, 2 * int(sum(place.steps)), 0.5 * place.ds)
    end = place.ref.copy()
    probe._propagate_frequency_to_ref(end)
    end.w_kin, end.phi_s, end.s = (float(q) for q in states[-1])
    met = G.cavity_phases(probe, t.cavities, end, float(states[0, 1]))
    assert np.abs(G.wrap(met - t.ref_phase - 20.0)).max() < 1e-6


def test_a_beam_through_the_slices_goes_where_the_maps_take_it():
    """The numbers themselves, without a network: particles over the whole trained range through ``_push_numpy`` with the
    numbers of their own phase and energy, against HELIX's push through the maps with the same steps."""
    place, _r = _place(BUNCHER)
    t = T.GroupTraining(place, samples=1, test_samples=0)
    now = G.settings_record(place.group)
    own = [1.0 if s.kind != "factor" else now[s.maps[0]][1] for s in t.settings]
    rng = np.random.default_rng(6)
    n = 60
    X = np.column_stack([rng.uniform(-60, 60, n), rng.uniform(-0.25, 0.25, n), np.tile(own, (n, 1))])
    y = t.numbers(X)                                                     # (each particle's own: no series between)
    g, beam, states = t._walker(X, 1)
    start = rng.uniform(-1, 1, (n, 6)) * [4.0, 6.0, 4.0, 6.0, 0.0, 0.0]
    start[:, 4], start[:, 5] = X[:, 0], X[:, 1]
    P = beam.particles
    P[:] = start
    Q = start.copy()
    mark = np.zeros(1, bool)
    j = np.concatenate([[0], np.cumsum(np.repeat(place.steps, 2))])
    for k in range(len(t.edges) - 1):
        # one particle at a time with the numbers at its own phase and energy *at the group's entrance*, as long as those
        # hardly change over the group: they are asked again from where it is
        X[:, 0], X[:, 1] = Q[:, 4], Q[:, 5]
        y = t.numbers(X)[:, k] if k else y[:, 0]
        for i in range(n):
            coef = np.zeros((3, G.N_OUT))
            coef[0] = y[i]
            G._push_numpy(Q[i:i + 1], np.zeros(1, bool), coef, None, None, 1.0, np.inf, 0.0, 0.0, 0.0,
                          float(t.edges[k + 1] - t.edges[k]), float(states[j[k], 0]), float(beam.ref.wavelength),
                          float(beam.ref.species.mass), t.exact, np.inf, -2.0, mark)
        if k > 6:
            break                                                        # (the buncher and half of the first quadrupole)
    for q in range(k + 1):
        t._slice(g, beam, states, q, lambda part: None)
    assert not beam.lost.any()
    off = np.abs(P - Q)
    assert off[:, [0, 2]].max() < 2e-3 and off[:, [1, 3]].max() < 0.05          # mm, mrad
    assert off[:, 4].max() < 0.02 and off[:, 5].max() < 2e-4                     # deg, MeV


# ---- the training -----------------------------------------------------------------------------------------------------------------
def test_a_quick_training_passes_its_test():
    for index in (CORRECTOR, BUNCHER, PLAIN):
        meta = network(index).meta
        test = meta["test"]
        assert "failed" not in meta and 0.0 < test["largest_size_error"] <= G.SIZE_LIMIT
        assert test["slices"]["settings"] == QUICK["test_samples"] and test["beam"]["settings"] == 8
        assert meta["samples"] == QUICK["samples"] and meta["species"] == "proton"
        assert test["beam"]["refused"] == 0 and max(test["beam"]["centre"], test["slices"]["centre"]) < 0.2 * G.CENTRE_LIMIT
        assert max(test["beam"][k] for k in ("bunch_length", "energy_spread")) < G.SIZE_LIMIT


@pytest.mark.parametrize("fault", [*FAULTS, "a number that is none"])
def test_a_network_with_a_fault_does_not_pass(fault):
    index, wrong, why = FAULTS.get(fault, NO_NUMBER)
    t = T.GroupTraining(_place(index)[0], samples=1, test_samples=30)
    t.data()
    good, bad = network(index), faulty(network(index), wrong)
    t.test(good, beams=8, particles=300)
    t.test(bad, beams=8, particles=300)
    assert "failed" not in good.meta
    assert re.search(f"its test after the training gave .*({why})", bad.meta["failed"])


def test_the_beams_of_the_test_have_the_phase_and_the_settings_asked_for():
    """... where the lattice has a synchronous phase, which turns the RF at the entrance by another angle than its own."""
    place, _r = _place(BUNCHER)
    assert place.group.children[0][1].p_flag == 1
    t = T.GroupTraining(place, samples=1, test_samples=0)
    t.numbers(np.array([[0.0, 0.0, 1.0, 1.0, 1.0, 1.0]]))
    for phase in (-60.0, 20.0, 75.0):
        group, ref = G.copy_group(place.group), place.ref.copy()
        ref.w_kin += 0.15
        t._set(group, [1.1, 0.9, 1.05, 1.0], phase, np.zeros(1), ref)
        now = G.settings_record(group)
        assert [round(q[0] / q0[0] if q[0] is not None else q[1] / q0[1], 9)
                for q, q0 in zip(now, G.settings_record(place.group), strict=True)] == [1.1, 0.9, 1.05, 1.0]
        end = ref.copy()
        states = G.reference_states(group, ref, 2 * int(sum(place.steps)), 0.5 * place.ds)
        end.w_kin, end.phi_s, end.s = (float(q) for q in states[-1])
        got = G.cavity_phases(group, t.cavities, end, float(states[0, 1])) - t.ref_phase
        assert abs(float(G.wrap(got[0] - phase))) < 1e-6


def test_a_network_beyond_the_limit_is_marked(monkeypatch):
    monkeypatch.setattr(G, "SIZE_LIMIT", 1e-9)
    place, ranges = _place(PLAIN)
    net = T.GroupTraining(place, ranges, samples=60, test_samples=5, epochs=2).run()
    assert "gave an error of" in net.meta["failed"] and "more than" in net.meta["failed"]
    with pytest.raises(G.NotTrained, match="gave an error of"):
        net.check(place.group, place.ref, place.edges, int(sum(place.steps)))


def test_the_same_seed_gives_the_same_network():
    place, ranges = _place(PLAIN)
    a, b, c = (T.GroupTraining(place, ranges, samples=60, test_samples=0, epochs=3, seed=s).run() for s in (1, 1, 2))
    assert all(np.array_equal(a.arrays[k], b.arrays[k]) for k in a.arrays)
    assert not np.array_equal(a.arrays["w0"], c.arrays["w0"])


def test_groups_are_trained_in_processes_and_found_again(tmp_path):
    lattice, beam, _sc = load()
    there = places(lattice, beam)
    options = {"samples": 60, "test_samples": 5, "epochs": 3}
    parts = []
    done = T.train_groups(there, workers=2, root=tmp_path, progress=parts.append, **options)
    assert [p.index for p, _n, _w in done] == [CORRECTOR, BUNCHER, PLAIN]
    assert all(n is not None and not w for _p, n, w in done) and parts[-1] == [1.0, 1.0, 1.0]
    alone = T.train_groups(there, workers=1, root=tmp_path / "alone", **options)
    for (_p, n, _w), (_q, m, _v) in zip(done, alone, strict=True):
        ask = np.random.default_rng(0).uniform(0.9, 1.1, (4, n.arrays["in_mean"].size))
        assert np.allclose(n.ask(ask), m.ask(ask), rtol=1e-5, atol=1e-6)
        assert json.loads((tmp_path / n.folder.rsplit("/", 1)[-1] / "metadata.json").read_text())["format"] == G.FORMAT
    kept = T.kept_networks(tmp_path)
    for p in there:
        found, why = T.find_network(p, kept=kept)
        assert found is not None and not why and found.meta["name"] == p.group.name
    # a setting outside the ranges: the network is there and does not stand for it
    lattice.elements[PLAIN].children[0][1].kb *= 1.5
    p = next(q for q in places(lattice, beam) if q.index == PLAIN)
    found, why = T.find_network(p, kept=kept)
    assert found is None and "FMAP_009 (quad) is at 1.5" in why


def test_a_stopped_training_keeps_what_is_ready(tmp_path):
    from linac_gen.core.cancelled import OperationCancelled
    lattice, beam, _sc = load()
    there = places(lattice, beam)[1:]
    seen = []

    def stop():
        return len(seen) > 0 and seen[-1][0] >= 1.0 and seen[-1][1] > 0.0

    with pytest.raises(OperationCancelled):
        T.train_groups(there, workers=1, root=tmp_path, progress=seen.append, should_stop=stop,
                       samples=60, test_samples=5, epochs=3)
    assert len(T.kept_networks(tmp_path)) == 1


def test_no_training_with_the_references_momentum():
    from linac_gen.core import momentum
    place, ranges = _place(PLAIN)
    kept = momentum.enabled()
    try:
        momentum.set_enabled(False)
        with pytest.raises(ValueError, match="own momentum"):
            T.GroupTraining(place, ranges)
    finally:
        momentum.set_enabled(kept)
