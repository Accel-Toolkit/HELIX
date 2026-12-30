"""What the training of a group's network varies, and how far: corrector magnets in pieces and one behind the other, what
electric fields do to the energy, ranges that cannot be; particles that are turned back; the beam of its test."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.surrogates import group_training as T
from linac_gen.surrogates import groups as G
from tests.surrogates.groups_helpers import (
    BUNCHER,
    CORRECTOR,
    PLAIN,
    corrector,
    load,
    perfect,
    places,
)

#: magnetic rigidity of the example's 5 MeV protons (T m)
RIGIDITY = np.sqrt(5.0 * (5.0 + 2 * 938.272)) / 299.792458


def _with(*children, index=PLAIN) -> T.GroupPlace:
    """A group of the maps ``children``, ``(start in mm, map)``, in the place of one of the example's."""
    lattice, beam, _sc = load(300)
    lattice.elements[index] = SuperposedFieldMap("GROUP", list(children), aperture=15.0, clock_at_start=True)
    return next(p for p in places(lattice, beam) if p.index == index)


def _place(index):
    lattice, beam, _sc = load(300)
    return next(p for p in places(lattice, beam) if p.index == index)


# ---- corrector magnets --------------------------------------------------------------------------------------------------------------
def _correctors(place) -> dict:
    """``{maps that are set together: (kick at factor 1 in mrad, largest factor of the training)}``"""
    return {s.maps: (place.correctors[s.maps[0]][1], s.high) for s in T.settings_of(place, T.Ranges()) if s.kind == "factor"}


@pytest.mark.parametrize("half", [80.0, 45.0])
def test_two_correctors_one_behind_the_other(half):
    """Like magnets, set alike: where one map ends and the next begins the field is the same -- nothing, or with short maps
    the same part of it, which falls in the first and rises in the second.  They are two all the same, and so are one that
    bends to the side and one that bends up, and two with different factors."""
    single = next(iter(_correctors(_with((0.0, corrector("C1", -half, half)))).values()))
    assert single[0] == pytest.approx(0.060 / RIGIDITY, rel=0.01 if half > 60 else 0.04)               # 1 mT over 60 mm
    for second in ({}, {"turn": True}, {"kb": 2.0}):
        place = _with((0.0, corrector("C1", -half, half)), (2 * half, corrector("C2", -half, half, **second)))
        found = _correctors(place)
        assert list(found) == [(0,), (1,)] and all(q == pytest.approx(single) for q in found.values())


def test_a_correctors_map_with_a_norm():
    """A map file can give its field in parts of a norm: the kick is that of the field itself."""
    place = _with((0.0, corrector("C")))
    (plain,) = _correctors(place).values()
    (channel,) = place.group.children[0][1].field_data.channels.values()
    channel.norm_factor = 2.0
    (halved,) = _correctors(_with((0.0, place.group.children[0][1]))).values()
    assert halved[0] == pytest.approx(0.5 * plain[0]) and halved[1] == pytest.approx(2.0 * plain[1], rel=0.05)


def test_a_corrector_in_three_pieces():
    whole = next(iter(_correctors(_with((0.0, corrector("C")))).values()))
    pieces = [(0.0, corrector("C1", -80.0, -20.0)), (60.0, corrector("C2", -20.0, 10.0)), (90.0, corrector("C3", 10.0, 80.0))]
    place = _with(*pieces)
    (maps, one), = _correctors(place).items()
    assert maps == (0, 1, 2) and one == pytest.approx(whole)
    assert T.settings_of(place, T.Ranges())[0].name == "C1+C2+C3"
    # not where there is a gap between them, nor where one is set by itself
    assert list(_correctors(_with(*pieces[:2], (95.0, pieces[2][1])))) == [(0, 1), (2,)]
    pieces[2][1].kb = 1.0
    assert list(_correctors(_with(*pieces))) == [(0, 1), (2,)]


def test_correctors_that_only_touch():
    """Maps that meet where there is no field at all are two magnets; and a map is no further piece of the one before it
    when its field is another one where they meet."""
    def padded(name):                                                    # (no field in its outer 40 mm, as some files have)
        magnet = corrector(name, -80.0, 80.0)
        (channel,) = magnet.field_data.channels.values()
        for part in ("Fx", "Fy", "Fz"):
            field = np.array(getattr(channel, part))
            field[..., :17], field[..., -17:] = 0.0, 0.0
            setattr(channel, part, field)
        return magnet

    assert list(_correctors(_with((0.0, padded("C1")), (160.0, padded("C2"))))) == [(0,), (1,)]
    half = corrector("C2", 10.0, 80.0, parts=((0.0, 60.0, 0.5),))        # cut inside the field, where it has half of C1's
    assert list(_correctors(_with((0.0, corrector("C1", -80.0, 10.0)), (90.0, half)))) == [(0,), (1,)]


def test_a_corrector_whose_kicks_cancel():
    """Three magnets in one map, +1, -2, +1: no kick behind it, but inside it the beam goes by as much as behind the
    first one alone.  That is what its range is taken from."""
    place = _with((0.0, corrector("BUMP", -120.0, 120.0, edge=10.0, parts=((-60.0, 30.0, 1.0), (0.0, 30.0, -2.0),
                                                                           (60.0, 30.0, 1.0)))))
    ((kick, most),) = _correctors(place).values()
    assert kick == pytest.approx(0.030 / RIGIDITY, rel=0.02) and 4.0 <= most * kick < 4.4
    end = T.GroupTraining(place, samples=1, test_samples=0).numbers(np.array([[0.0, 0.0, most]]))[0]
    slope = np.cumsum(end[:, 1])
    assert np.abs(slope).max() == pytest.approx(most * kick, rel=0.03) and abs(slope[-1]) < 0.02 * np.abs(slope).max()


# ---- what the electric fields do -----------------------------------------------------------------------------------------------------
def _lens(ke: float):
    """An electrostatic lens on the axis: its field takes the energy of a positive particle away and gives it back."""
    from linac_gen.elements.field_map import FieldMap
    from linac_gen.io.field_map_data import FieldChannel, FieldMapData
    from linac_gen.io.tracewin_geom import Channel
    z = np.linspace(0.0, 160.0, 321)
    field = np.exp(-(((z - 60.0) / 14.0) ** 2)) - np.exp(-(((z - 100.0) / 14.0) ** 2))
    return FieldMap("LENS", 160.0, FieldMapData(z=z, channels={Channel.STAT_E: FieldChannel(geometry=1, z=z, Fz=field)}),
                    ke=ke, aperture=15.0, n_steps=320)


def _cavity(name: str, ke: float, phase: float):
    gap = copy.copy(load(10)[0].elements[BUNCHER].children[0][1])
    gap.name, gap.ke, gap.phase, gap.p_flag = name, ke, phase, 0
    return gap


ELECTRIC = {
    "the example's buncher": lambda: _place(BUNCHER),
    "a cavity": lambda: _with((0.0, _cavity("G1", 60.0, 25.0))),
    "two cavities against each other": lambda: _with((0.0, _cavity("G1", 60.0, 25.0)), (150.0, _cavity("G2", 60.0, 40.0))),
    "a cavity and a lens": lambda: _with((0.0, _cavity("G1", 30.0, 25.0)), (100.0, _lens(-40.0))),
    "a lens": lambda: _with((0.0, _lens(-40.0))),
}


@pytest.mark.parametrize("what", ELECTRIC)
def test_the_range_of_energies_follows_from_the_fields(what):
    """0.3 of the most they change the reference's energy, anywhere in the group and at any phase; 7 % of the energy where
    that is more."""
    place = ELECTRIC[what]()
    most = 0.0
    for turn in range(0, 360, 5):
        g = G.copy_group(place.group)
        g.phase_offset = float(turn)
        w = G.reference_states(g, place.ref, 2 * int(sum(place.steps)), 0.5 * place.ds)[:, 0]
        most = max(most, float(np.abs(w - w[0]).max()))
    assert most > 0.07 and most * 0.99 <= T._swing(place) <= most
    reach = T.GroupTraining(place, samples=1).energy_range
    assert max(0.35, 0.3 * most) * 0.99 <= reach <= max(0.35, 0.3 * most) * 1.1
    if what == "a lens":                                                 # behind it nothing is left of it
        assert abs(w[-1] - w[0]) < 1e-3 * most
    if what == "the example's buncher":        # the voltage of its field exp(-(z / 14 mm)^2) times the transit-time factor
        voltage, wave = 4.0 * 0.014 * np.sqrt(np.pi), place.ref.beta * place.ref.wavelength
        assert most == pytest.approx(voltage * np.exp(-((np.pi * 14.0 / wave) ** 2)), rel=0.01)


def test_fields_that_can_stop_the_reference():
    """A cavity stronger than the beam's energy: the range is 0.3 of all of it."""
    lattice, beam, _sc = load(300, energy=0.1)
    lattice.elements = [SuperposedFieldMap("GROUP", [(0.0, _cavity("G1", 60.0, 25.0))], aperture=15.0, clock_at_start=True)]
    (place,) = places(lattice, beam)
    assert T._swing(place) >= 0.1 and T._swing(place) < 2.0
    assert 0.03 <= T.GroupTraining(place, samples=1).energy_range < 0.1


def test_a_reference_that_the_fields_turn_back():
    """Where the push of the reference fails (the root of an energy below zero), it has lost all it had."""
    lattice, beam, _sc = load(300, energy=0.1)
    lattice.elements = [SuperposedFieldMap("GROUP", [(0.0, _cavity("G1", 60.0, 25.0))], aperture=15.0, clock_at_start=True)]
    (place,) = places(lattice, beam)
    place.group.children[0][1].ke *= 10.0
    with pytest.raises(ValueError, match="math domain error"):
        for turn in range(0, 360, 15):
            g = G.copy_group(place.group)
            g.phase_offset = g.phase_offset + turn
            G.reference_states(g, place.ref, 2 * int(sum(place.steps)), 0.5 * place.ds)
    assert T._swing(place) >= float(place.ref.w_kin)


def test_cavities_and_magnets_have_their_own_ranges():
    found = {s.name: (s.kind, s.low, s.high) for s in T.settings_of(_place(BUNCHER), T.Ranges(magnets=0.3, cavities=0.1))}
    assert len(found) == 4 and found["FMAP_005 (gap)"] == ("rf", pytest.approx(0.9), pytest.approx(1.1))
    assert all(q == ("relative", pytest.approx(0.7), pytest.approx(1.3)) for name, q in found.items() if "quad" in name)


def test_no_electric_field():
    assert T._swing(_place(PLAIN)) == 0.0 and T.GroupTraining(_place(PLAIN), samples=1).energy_range == 0.35
    # a lens has one, though it leaves the energy as it was behind it: its group is not one "of magnets only"
    assert G.magnets_only(_place(PLAIN).group) and G.magnets_only(_place(CORRECTOR).group)
    assert not G.magnets_only(_place(BUNCHER).group) and not G.magnets_only(_with((0.0, _lens(-40.0))).group)


# ---- ranges that cannot be --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("ranges", "why"), [
    ({"magnets": 0.0}, r"the range of the magnets, .*: 0; it can be from 0.001 to 0.999"),
    ({"magnets": 1.0}, "the range of the magnets"),
    ({"cavities": 1.5}, "the range of the cavities' amplitudes"),
    ({"phase_deg": 0.0}, "the range of the RF phase: 0 deg; it can be from 1 to 180 deg"),
    ({"phase_deg": float("nan")}, "the range of the RF phase"),
    ({"between_deg": 200.0}, "the range of the phase between two cavities"),
    ({"corrector_mrad": 0.0}, "the correctors' kick: 0; it has to be more than zero"),
    ({"corrector_factor": -2.0}, "the correctors' factor"),
    ({"energy_MeV": float("inf")}, "the energy range"),
    ({"radius_mm": 0.0}, "the distance from the axis"),
    ({"limits": {"Q1": (1.2, 0.8)}}, "Q1: a range from 1.2 to 0.8"),
    ({"limits": {"Q1": (0.8, float("inf"))}}, "Q1: a range from 0.8 to inf"),
    ({"tied": (("Q1",),)}, "a tie is of two maps or more"),
    ({"tied": (("Q1", "Q1"),)}, "a tie is of two maps or more"),
    ({"tied": (("Q1", "Q2"), ("Q2", "Q3"))}, "Q2: tied twice"),
])
def test_ranges_that_cannot_be(ranges, why):
    with pytest.raises(ValueError, match=why):
        T.Ranges(**ranges)


def test_ranges_that_cannot_be_for_a_group():
    place = _place(CORRECTOR)
    for ranges, why in (({"energy_MeV": 6.0}, "an energy range of 6 MeV at 5 MeV"),
                        ({"radius_mm": 15.5}, "trained to 15.5 mm from the axis, but its field maps end at 15 mm"),
                        ({"tied": (("FMAP_001", "FMAP_002"),), "limits": {"FMAP_001": (0.9, 1.1), "FMAP_002": (0.8, 1.2)}},
                         "FMAP_001 and FMAP_002 are set together: one range for them, not 0.8 to 1.2 and 0.9 to 1.1")):
        with pytest.raises(ValueError, match=why):
            T.GroupTraining(place, T.Ranges(**ranges))
    place.group.children[1][1].kb = 0.0
    with pytest.raises(ValueError, match="no range can be set for FMAP_002: it stands at zero in the lattice"):
        T.GroupTraining(place, T.Ranges(limits={"FMAP_002": (0.9, 1.1)}))
    for options, why in (({"samples": 0}, "0 samples: at least 1"), ({"test_samples": -1}, "-1 samples for the test"),
                         ({"epochs": 0}, "0 epochs"), ({"seed": -1}, "-1 as the seed"),
                         ({"seed": 2 ** 32}, "4294967296 as the seed: below 4294967296")):
        with pytest.raises(ValueError, match=why):
            T.GroupTraining(place, **options)
    with pytest.raises(ValueError, match="9 samples: a training takes 10"):
        T.GroupTraining(place, samples=9).run()


def test_a_tie_over_two_groups_is_no_tie():
    """Every network has its own settings; the maps are then varied each by itself."""
    lattice, beam, _sc = load(300)
    there = places(lattice, beam)
    ranges = T.Ranges(tied=(("FMAP_001", "FMAP_009"), ("FMAP_010", "FMAP_011"), ("FMAP_002", "FMAP_099")))
    assert T.loose_ties(there, ranges) == [("FMAP_001", "FMAP_009")] and T.unknown_maps(there, ranges) == ["FMAP_099"]
    assert [s.maps for s in T.settings_of(there[2], ranges)] == [(0,), (1, 2)]
    assert [s.maps for s in T.settings_of(there[0], ranges)] == [(0,), (1,), (3,), (2,)]


# ---- particles that are turned back ----------------------------------------------------------------------------------------------------
def _slow_beam(ke: float) -> T.GroupPlace:
    """30 keV protons through a lens that takes 24 keV per MV/m from them in its middle, and a weak quadrupole (groups with a
    magnet are pushed by the exact equation of motion, which knows particles that come to a stop)."""
    lattice, beam, _sc = load(300, energy=0.030, frequency=162.5)
    quadrupole = copy.copy(lattice.elements[PLAIN].children[0][1])
    quadrupole.kb = 0.05
    lattice.elements = [SuperposedFieldMap("LENS", [(0.0, _lens(ke)), (60.0, quadrupole)], aperture=15.0, clock_at_start=True)]
    (place,) = places(lattice, beam)
    place.sigma = np.diag(np.square([1.0, 5.0, 1.0, 5.0, 30.0, 0.003]))
    return place


def test_a_training_that_turns_particles_back_says_so():
    with pytest.raises(ValueError, match="LENS: a particle of the training was turned back in the group; smaller ranges"):
        T.GroupTraining(_slow_beam(-1.0), samples=30, test_samples=0).data()


def test_a_beam_of_the_test_may_lose_particles(monkeypatch):
    """The slowest of the test's beam are turned back, through the maps and beside the network alike: the others are
    compared."""
    place, turned, real = _slow_beam(-0.8), [], T.GroupTraining._slice

    def push(self, g, beam, states, k, tell, gone=None):
        real(self, g, beam, states, k, tell, gone)
        if gone is not None:
            turned.append(int(gone.sum()))

    monkeypatch.setattr(T.GroupTraining, "_slice", push)
    training = T.GroupTraining(place, samples=100, test_samples=0, epochs=50)
    training.data()
    net = training.fit()
    out = training.test(net, beams=8, particles=300)["beam"]
    assert 0 < turned[-1] < 0.2 * 8 * 300 and out["settings"] == 8
    assert all(np.isfinite(out[k]) for k in ("size_x", "size_y", "bunch_length", "energy_spread", "centre"))


# ---- the test's beam ---------------------------------------------------------------------------------------------------------------------
def test_the_beam_of_a_group_that_begins_the_line():
    """The test takes the lattice's beam at the group: the one given where the group is the first element."""
    from linac_gen.distributions.factory import create_beam
    lattice, beam, _sc = load(20000)
    lattice.elements = lattice.elements[CORRECTOR:]
    there = places(lattice, beam)
    assert [p.index for p in there] == [0, BUNCHER - CORRECTOR, PLAIN - CORRECTOR]
    assert T.add_beam(there, lattice, beam) == ""
    given = create_beam(beam, seed=1).particles
    assert np.allclose(np.sqrt(np.diag(there[0].sigma)), given.std(0), rtol=0.03)
    assert not np.allclose(there[1].sigma, there[0].sigma, rtol=0.05)
    # where none is known the test takes a round one of its own, and so it does where the lattice's does not fit in
    wrong = T.add_beam(there[:1], lattice, None)
    assert wrong and ": " in wrong
    training = T.GroupTraining(there[0], samples=1)
    assert np.array_equal(training._beam_sigma(), there[0].sigma)
    for sigma in (None, 100.0 * there[0].sigma, there[0].sigma * np.nan):
        there[0].sigma = sigma
        assert np.allclose(np.sqrt(np.diag(training._beam_sigma()))[[0, 2]], 0.25 * training.radius)


@pytest.mark.parametrize("frequency", [700.0, 175.0])
def test_a_cavity_at_another_frequency_than_the_lines(frequency):
    """Without a FREQ card in front of it the group changes the clock at its entrance, and with it every particle's
    phase.  A network without an error of its own passes the test; its beams follow the change."""
    lattice, beam, _sc = load(300)
    old = lattice.elements[BUNCHER]
    cavity = copy.copy(old.children[0][1])
    cavity.frequency = frequency
    lattice.elements[BUNCHER] = SuperposedFieldMap(old.name, [(0.0, cavity), *old.children[1:]], aperture=15.0,
                                                   clock_at_start=True)
    place = next(p for p in places(lattice, beam) if p.index == BUNCHER)
    training, net = T.GroupTraining(place, samples=1, test_samples=0), perfect(place)
    training.data()
    assert net.meta["frequency_MHz"] == frequency and place.ref.frequency == 350.0
    errors = training.test(net, beams=6, particles=300)["errors"]
    assert "failed" not in net.meta and max(errors.values()) < 1.5e-3


def test_ranges_that_keep_hardly_a_setting_in():
    """Settings that take the reference out of the trained energies are not used in a run, and not counted in the test: with
    ranges that leave hardly any the network does not pass."""
    lattice, beam, _sc = load(300)
    cavity = lattice.elements[BUNCHER].children[0][1]
    cavity.ke, cavity.phase, cavity.p_flag = 40.0, -40.0, 0
    place = next(p for p in places(lattice, beam) if p.index == BUNCHER)
    training = T.GroupTraining(place, T.Ranges(energy_MeV=0.02), samples=1, test_samples=0)
    training.data()
    net = perfect(place, energy_MeV=0.02)
    beam_test = training.test(net, beams=10, particles=100)["beam"]
    assert beam_test["settings"] < T.FEWEST and beam_test["settings"] + beam_test["refused"] == 40
    assert net.meta["failed"] == (f"only {beam_test['settings']} of 40 settings of its test keep the reference within the "
                                  "trained 0.02 MeV and 80 deg: train it with larger ranges")
