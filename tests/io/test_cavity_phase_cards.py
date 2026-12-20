"""The phase flag of FIELD_MAP cards and the charge of GAP cards, read and written back.

The rules themselves are pinned against TraceWin in ``test_tracewin_phase_rules.py``; here: each card gets its rule,
and a deck HELIX writes reads back with the same rules, in HELIX and in TraceWin — a map at its synchronous phase
keeps a SET_SYNC_PHASE of its own (TraceWin ignores P behind one), and a gap that takes the signed charge (what the
MAD-X and MAD8 importers build) is written half a turn away for a negative beam, since a GAP card takes |q|.
"""
import copy
import warnings

import numpy as np
import pytest

from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import H_MINUS, PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.field_map import P_CLOCK, P_ENTRANCE, P_SYNC, FieldMap, has_rf_channel
from linac_gen.elements.lattice_commands import SetSyncPhase
from linac_gen.elements.ncells import NCells
from linac_gen.elements.rf_gap import RFGap
from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.io.madx_parser import parse_madx
from linac_gen.io.madx_writer import write_madx
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.io.tracewin_writer import write_tracewin
from linac_gen.tracking.matrix_tracking import reference_at


def _write_1d(path, vals, zmax_m):
    path.write_text("\n".join([f"{len(vals) - 1} {zmax_m:.6f}", "1.0", *(f"{v:.9g}" for v in vals)]) + "\n")


@pytest.fixture()
def maps(tmp_path):
    z = np.linspace(0.0, 0.3, 31)
    _write_1d(tmp_path / "sol.bsz", 0.4 * (0.5 - 0.5 * np.cos(2 * np.pi * z / 0.3)), 0.3)
    _write_1d(tmp_path / "cav.edz", 2.0 * np.sin(np.pi * z / 0.3), 0.3)
    return tmp_path


def _parse(folder, text, name="deck.dat", **kw):
    (folder / name).write_text(text)
    return parse_tracewin(str(folder / name), **kw)


def _maps_of(lat):
    """(p_flag, phase) of every field map, the maps of a group in card order."""
    out = []
    for e in lat.elements:
        for c in ([c for _z, c in e.children] if isinstance(e, SuperposedFieldMap) else [e]):
            if isinstance(c, FieldMap):
                out.append((c.p_flag, c.phase))
    return out


def _kinds(lat):
    return [type(e).__name__ for e in lat.elements]


def _round_trip(folder, lat, name="out.dat"):
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # the writer has nothing to say
        write_tracewin(lat, str(folder / name))
    return (folder / name).read_text(encoding="latin-1"), parse_tracewin(str(folder / name))[0]


# ------------------------------------------------------------------ reading
CAV = "FIELD_MAP 100 300 -30 16 0 1.0 0 0 cav"


@pytest.mark.parametrize("card, flag", [(CAV, P_ENTRANCE), (CAV + " 0", P_ENTRANCE), (CAV + " 1", P_CLOCK),
                                        ("SET_SYNC_PHASE\n" + CAV, P_SYNC), ("SET_SYNC_PHASE\n" + CAV + " 1", P_SYNC)])
def test_each_card_gets_its_rule_and_keeps_it(maps, card, flag):
    lat, meta = _parse(maps, f"FREQ 162.5\nDRIFT 50 16 0\n{card}\nDRIFT 50 16 0\nEND\n")
    assert _maps_of(lat) == [(flag, -30.0)]
    assert any("P = 1 is an absolute phase" in w for w in meta["warnings"]) == (flag == P_CLOCK)
    text, back = _round_trip(maps, lat)
    assert _maps_of(back) == [(flag, -30.0)] and _kinds(back) == _kinds(lat)
    assert _round_trip(maps, back, "again.dat")[0] == text
    line = next(ln for ln in text.splitlines() if ln.startswith("FIELD_MAP "))
    assert line.endswith("cav") == (flag == P_ENTRANCE)          # P = 0 is the card's default


def test_the_absolute_phase_is_said_once_and_a_strict_read_takes_it(maps):
    text = f"FREQ 162.5\n{CAV} 1\n{CAV} 1\nEND\n"
    _, meta = _parse(maps, text)
    assert sum("P = 1 is an absolute phase" in w for w in meta["warnings"]) == 1
    _parse(maps, text, strict=True)


def test_a_p_tracewin_does_not_define_is_refused_or_read_as_0(maps):
    lat, meta = _parse(maps, f"FREQ 162.5\n{CAV} 2\nEND\n")
    assert _maps_of(lat) == [(P_ENTRANCE, -30.0)] and any("FIELD_MAP P = 2" in w for w in meta["warnings"])
    with pytest.raises(ValueError, match="^Line 2: FIELD_MAP P = 2 is not in TraceWin's manual"):
        _parse(maps, f"FREQ 162.5\n{CAV} 2\nEND\n", strict=True)
    lat, meta = _parse(maps, f"FREQ 162.5\nSET_SYNC_PHASE\n{CAV} 2\nEND\n", strict=True)     # P is ignored there
    assert _maps_of(lat) == [(P_SYNC, -30.0)] and meta["warnings"] == []


def test_an_absolute_phase_inside_a_group_counts_from_the_groups_start(maps):
    """P = 1 on a map 100 mm into a group: the phase it has with P = 1 at the group's start, less the clock's gain over
    the 100 mm.  A group built in Python runs its maps on the plain clock, and the writer says that a card cannot."""
    late = "FREQ 162.5\nSUPERPOSE_MAP 0\nFIELD_MAP 10 300 0 16 2.0 0 0 0 sol 1\nSUPERPOSE_MAP 100\n{} 1\nEND\n"
    lat, meta = _parse(maps, late.format(CAV), strict=True)
    group = lat.elements[-1]
    assert group.clock_at_start and [f for f, _ in _maps_of(lat)] == [1, P_CLOCK]
    assert len(meta["warnings"]) == 1                       # P = 1 is an absolute phase
    assert _round_trip(maps, lat)[1].elements[-1].clock_at_start
    ref = ReferenceParticle(PROTON, 10.0, 162.5, phi_s=40.0)
    lead = 360.0 * 100.0 / (ref.beta * ref.wavelength)

    def gain(lattice, clock_at_start):
        lattice.elements[-1].clock_at_start = clock_at_start
        return reference_at(lattice, ref, len(lattice.elements)).w_kin - ref.w_kin

    shifted = _parse(maps, late.format(f"FIELD_MAP 100 300 {-30 - lead!r} 16 0 1.0 0 0 cav"))[0]
    assert gain(lat, True) == pytest.approx(gain(shifted, False), rel=1e-9)
    assert abs(gain(lat, True) - gain(lat, False)) > 1e-2 * abs(gain(lat, True))
    group.clock_at_start = False
    with pytest.warns(UserWarning, match="FMAP_002 in 'SUPERP_001' runs on the line's clock"):
        write_tracewin(lat, str(maps / "python.dat"))


def test_a_static_map_has_no_phase_rule(maps):
    lat, meta = _parse(maps, "FREQ 162.5\nFIELD_MAP 10 300 0 16 2.0 0 0 0 sol\n"
                             "FIELD_MAP 10 300 0 16 2.0 0 0 0 sol 1\nEND\n")
    assert [f for f, _ in _maps_of(lat)] == [0, 1] and meta["warnings"] == []
    assert [f for f, _ in _maps_of(_round_trip(maps, lat)[1])] == [0, 1]


# ------------------------------------------------------------------ SET_SYNC_PHASE in a group
def _group(*cards):
    body = "".join(f"{sync}SUPERPOSE_MAP {100 * i}\n{card}\n" for i, (sync, card) in enumerate(cards))
    return f"FREQ 162.5\nDRIFT 50 16 0\n{body}DRIFT 50 16 0\nEND\n"


S, N = "SET_SYNC_PHASE\n", ""
A, B = (f"FIELD_MAP 100 300 {p} 16 0 1.0 0 0 cav" for p in (-30, -70))
SOL = "FIELD_MAP 10 300 0 16 2.0 0 0 0 sol"


@pytest.mark.parametrize("cards, flags", [
    ([(S, A), (S, B)], [P_SYNC, P_SYNC]),                 # each map its own card
    ([(N, A), (S, B)], [P_ENTRANCE, P_SYNC]),             # the first map must not take the second's
    ([(S, A), (N, B)], [P_SYNC, P_ENTRANCE]),
    ([(S, SOL), (N, A), (S, B)], [0, P_ENTRANCE, P_SYNC]),    # a static map takes one, for nothing
    ([(N, A), (N, SOL), (S, B)], [P_ENTRANCE, 0, P_SYNC]),
    ([(S + S, A), (N, B)], [P_SYNC, P_ENTRANCE]),         # one card too many: it stays with the first
    ([(N, A), (S + S, B)], [P_ENTRANCE, P_SYNC]),
])
def test_the_maps_of_a_group_keep_their_own_rule(maps, cards, flags):
    lat, meta = _parse(maps, _group(*cards))
    assert [f for f, _ in _maps_of(lat)] == flags
    # the group's field has one phase: two cavities with the card cannot both have theirs
    assert any("on 2 cavities of one SUPERPOSE_MAP group" in w for w in meta["warnings"]) == (flags.count(P_SYNC) == 2)
    text, back = _round_trip(maps, lat)
    assert _maps_of(back) == _maps_of(lat)
    assert _kinds(back) == _kinds(lat)                    # no card gained or lost
    assert _round_trip(maps, back, "again.dat")[0] == text


@pytest.mark.parametrize("cards, flags, first", [
    ([(N, A + " 1"), (N, B)], [P_CLOCK, P_CLOCK], "1"),
    ([(N, A), (N, B + " 1")], [P_ENTRANCE, P_ENTRANCE], "0"),
    ([(N, SOL + " 1"), (N, A)], [1, P_CLOCK], "1"),
    ([(N, SOL), (N, A + " 1")], [0, P_ENTRANCE], "0"),
    ([(S, A + " 1"), (N, B)], [P_SYNC, P_CLOCK], "1"),
    ([(S, A), (N, B + " 1")], [P_SYNC, P_ENTRANCE], "0"),
])
def test_the_p_of_a_groups_first_card_holds_for_all_its_maps(maps, cards, flags, first):
    """TraceWin 2.28's rule (its numbers: test_tracewin_phase_rules.py), in the deck HELIX saves as well."""
    lat, meta = _parse(maps, _group(*cards))
    assert [f for f, _ in _maps_of(lat)] == flags
    said = [w for w in meta["warnings"] if "the P of the first card" in w]
    assert len(said) == 1 and f"(here {first})" in said[0]
    text, back = _round_trip(maps, lat)
    assert _maps_of(back) == _maps_of(lat)
    card = next(line.split() for line in text.splitlines() if line.startswith("FIELD_MAP "))
    assert dict(enumerate(card)).get(10, "0") == first
    assert _round_trip(maps, back, "again.dat")[0] == text


@pytest.mark.parametrize("first", ["SUPERPOSE_MAP 0\n" + A + " 1", "SUPERPOSE_MAP 0\nFIELD_MAP 100 300 0 16 0 0 0 0 nofile 1"])
def test_one_groups_p_is_not_the_next_ones(maps, first):
    lat, meta = _parse(maps, "\n".join(["FREQ 162.5", first, "DRIFT 50 16 0", _group(("", A), ("", B)).split("\n", 2)[2]]))
    assert [f for f, _ in _maps_of(lat)][-2:] == [P_ENTRANCE, P_ENTRANCE]
    assert not any("the P of the first card" in w for w in meta["warnings"])


def test_touching_groups_stay_apart_in_the_deck(maps):
    """Two groups with nothing between them, or FREQ and command cards only, which do not end a group in TraceWin: the
    writer puts a drift of no length there, which does (2.28: the line is 0.85 m long with it, 0.61 m without)."""
    from linac_gen.elements.lattice_commands import Freq
    lat, _ = _parse(maps, _group((N, A + " 1"), (N, SOL)).replace("END\n", "") + _group((N, A), (N, B)).split("\n", 1)[1])
    one, two = (e for e in lat.elements if isinstance(e, SuperposedFieldMap))
    lone = _parse(maps, f"FREQ 162.5\nSUPERPOSE_MAP 0\n{B}\nDRIFT 50 16 0\nEND\n", "lone.dat")[0].elements[1]
    assert isinstance(lone, FieldMap) and _maps_of(_parse(maps, f"FREQ 162.5\n{B}\nEND\n", "plain.dat")[0])
    freq = Freq("F", frequency_mhz=162.5)
    for parts in ([one, two], [one, freq, two], [one, lone], [lone, two], [lone, freq, lone]):
        touching = Lattice()
        for e in parts:
            touching.add(copy.deepcopy(e))
        text, back = _round_trip(maps, touching)
        assert [f for f, _ in _maps_of(back)] == [f for f, _ in _maps_of(touching)]
        assert sum(e.length for e in back.elements) == pytest.approx(sum(getattr(e, "length", 0.0) for e in parts))
        assert text.count("DRIFT 0 ") == 1
        ref = ReferenceParticle(H_MINUS, 10.0, 162.5)
        assert reference_at(back, ref, len(back.elements)).w_kin == reference_at(touching, ref, len(touching.elements)).w_kin
        assert _round_trip(maps, back, "again.dat")[0] == text
    assert "DRIFT 0 " not in _round_trip(maps, lat)[0]                    # (apart already)


def test_a_group_tracewin_cannot_write_is_said(maps):
    """Built in Python, every map of a group may have its own rule; a deck has one for all."""
    lat, _ = _parse(maps, _group((N, SOL), (N, A), (N, B)))
    group = next(e for e in lat.elements if isinstance(e, SuperposedFieldMap))
    sol, a, b = (c for _z, c in group.children)
    a.p_flag = b.p_flag = P_CLOCK
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text, back = _round_trip(maps, lat)                   # one rule: the solenoid map's card carries it
    assert [f for f, _ in _maps_of(back)] == [1, P_CLOCK, P_CLOCK]
    b.p_flag = P_ENTRANCE
    with pytest.warns(UserWarning, match=f"{b.name} reads back at another phase"):
        write_tracewin(lat, str(maps / "mixed.dat"))
    assert [f for f, _ in _maps_of(parse_tracewin(str(maps / "mixed.dat"))[0])] == [1, P_CLOCK, P_CLOCK]


@pytest.mark.parametrize("cards", [[(N, SOL), (S, A)], [(N, SOL), (N, SOL), (S, A), (S, B)]])
def test_a_card_is_written_right_before_the_map_that_takes_it(maps, cards):
    """The next map takes a card, a solenoid map too; HELIX's lattice lists a group's cards before the group."""
    lines = _round_trip(maps, _parse(maps, _group(*cards))[0])[0].splitlines()
    for i, line in enumerate(lines):
        if line == "SET_SYNC_PHASE":
            assert lines[i + 1].startswith("SUPERPOSE_MAP") and lines[i + 2].startswith("FIELD_MAP 100 ")
    assert lines.count("SET_SYNC_PHASE") == sum(sync == S for sync, _ in cards)


NC = "NCELLS 1 2 0.146 1e6 -60 20 0"
GAP, D = "GAP 60000 -30 16", "DRIFT 50 16 0"


def _rules(lat):
    """What sets the phase of each cavity map and NCELLS, in order."""
    out = []
    for e in lat.elements:
        for m in ([c for _z, c in e.children] if isinstance(e, SuperposedFieldMap) else [e]):
            if isinstance(m, NCells):
                out.append("sync" if m.sync_phase else m.p_flag)
            elif isinstance(m, FieldMap) and has_rf_channel(m.field_data.channels):
                out.append("sync" if m.p_flag == P_SYNC else m.p_flag)
    return out


def _as_tracewin(text):
    """The same from a deck's text, with a SET_SYNC_PHASE for the very next map, NCELLS or gap, as TraceWin 2.28 gives it."""
    out, sync = [], False
    for card in (line.split() for line in text.splitlines()):
        if card[0] == "SET_SYNC_PHASE":
            sync = True
        elif card[0] in ("FIELD_MAP", "NCELLS", "GAP"):
            p = int(dict(enumerate(card)).get(7 if card[0] == "NCELLS" else 10, 0))
            if card[0] == "NCELLS" or card[1] == "100":
                out.append("sync" if sync else p if card[0] == "NCELLS" else P_CLOCK if p == 1 else P_ENTRANCE)
            sync = False
    return out


def _g(*cards):
    return "\n".join(f"SUPERPOSE_MAP {100 * i}\n{card}" for i, card in enumerate(cards))


@pytest.mark.parametrize("line, rules", [
    ([_g(SOL, A), "SET_SYNC_PHASE", D, B], [P_ENTRANCE, "sync"]),           # behind a group: for the next cavity
    ([_g(SOL, A), "SET_SYNC_PHASE", NC], [P_ENTRANCE, "sync"]),
    (["SET_SYNC_PHASE", _g(SOL, A), "SET_SYNC_PHASE", B], [P_ENTRANCE, "sync"]),       # a solenoid map takes it
    (["SET_SYNC_PHASE", _g(SOL, SOL), D, A], [P_ENTRANCE]),
    (["SET_SYNC_PHASE", GAP, D, A], [P_ENTRANCE]),                          # so does a gap
    (["SET_SYNC_PHASE", GAP, D, "SET_SYNC_PHASE", A], ["sync"]),
    (["SUPERPOSE_MAP 0\n" + A, "SET_SYNC_PHASE\nSUPERPOSE_MAP 100\n" + SOL, D, B], [P_ENTRANCE, P_ENTRANCE]),
    (["SET_SYNC_PHASE", "FIELD_MAP 100 300 0 16 0 0 0 0 nofile", A], [P_ENTRANCE]),    # a map that is not there took it
    (["SET_SYNC_PHASE", SOL, D, A], [P_ENTRANCE]),
    ([NC, "SET_SYNC_PHASE", NC, A], [0, "sync", P_ENTRANCE]),
])
def test_a_saved_deck_keeps_every_cavitys_rule(maps, line, rules):
    """A deck and the one HELIX saves have the same rules for HELIX and for TraceWin; saving again changes nothing."""
    source = "\n".join(["FREQ 162.5", D, *line, D, "END\n"])
    lat, _ = _parse(maps, source)
    assert _rules(lat) == rules == (_as_tracewin(source) if "nofile" not in source else rules)
    text, back = _round_trip(maps, lat)
    assert _rules(back) == _as_tracewin(text) == rules
    assert _round_trip(maps, back, "again.dat")[0] == text


@pytest.mark.parametrize("first, taker", [(GAP, "GAP_001"), (_g(SOL), "FMAP_001"), (_g(SOL, SOL), "FMAP_001"),
                                          ("FIELD_MAP 100 300 0 16 0 0 0 0 nofile", "nofile"),
                                          ("CAVSIN 300 2 1e6 -30 16 0", "the unsupported CAVSIN")])
def test_a_cavity_that_no_longer_gets_the_card_is_named(maps, first, taker):
    """HELIX passed a card over a gap and over a group's solenoid maps to the next cavity until 1.24.1."""
    def said(*line):
        lat, meta = _parse(maps, "\n".join(["FREQ 162.5", D, *line, D, "END\n"]))
        return _rules(lat), [w for w in meta["warnings"] if "not set to its synchronous phase" in w]

    rules, notes = said("SET_SYNC_PHASE", first, D, A, D, B)
    assert rules == [P_ENTRANCE, P_ENTRANCE] and len(notes) == 1
    assert f"goes to {taker}" in notes[0] or f"unpowered map {taker}" in notes[0]
    assert said("SET_SYNC_PHASE", first, D, "SET_SYNC_PHASE", A, D, B) == (["sync", P_ENTRANCE], [])
    assert said(first, D, A) == ([P_ENTRANCE], []) and said("SET_SYNC_PHASE", first, D) == ([], [])


def test_a_copied_ncells_gets_a_card_of_its_own(maps):
    lat, _ = _parse(maps, f"FREQ 162.5\n{D}\nSET_SYNC_PHASE\n{NC}\n{D}\nEND\n")
    at = next(i for i, e in enumerate(lat.elements) if isinstance(e, NCells))
    lat.elements.insert(at + 1, copy.deepcopy(lat.elements[at]))
    assert _rules(lat) == _rules(_round_trip(maps, lat)[1]) == ["sync", "sync"]


def test_a_card_before_a_cavity_at_another_phase_is_kept_with_a_warning(maps):
    """A card put in by hand, or left behind by a cavity taken out: it stays, and it will set the next cavity's rule."""
    lat, _ = _parse(maps, f"FREQ 162.5\n{D}\nSET_SYNC_PHASE\n{A}\n{D}\n{B}\nEND\n")
    del lat.elements[next(i for i, e in enumerate(lat.elements) if isinstance(e, FieldMap))]
    with pytest.warns(UserWarning, match="SET_SYNC_PHASE stands before 'FMAP_002'"):
        write_tracewin(lat, str(maps / "left.dat"))
    assert _rules(lat) == [P_ENTRANCE] and _rules(parse_tracewin(str(maps / "left.dat"))[0]) == ["sync"]


def test_a_map_set_to_its_synchronous_phase_gets_the_card(maps):
    """A lattice whose SET_SYNC_PHASE is missing (a map changed in Python): the writer adds it, P alone is not enough."""
    lat, _ = _parse(maps, _group((N, A), (N, B)) .replace("END\n", "") + f"{CAV}\nEND\n")
    group = next(e for e in lat.elements if isinstance(e, SuperposedFieldMap))
    plain = next(e for e in lat.elements if isinstance(e, FieldMap))
    group.children[1][1].p_flag = plain.p_flag = P_SYNC
    text, back = _round_trip(maps, lat)
    assert [f for f, _ in _maps_of(back)] == [P_ENTRANCE, P_SYNC, P_SYNC]
    assert sum(isinstance(e, SetSyncPhase) for e in back.elements) == text.count("SET_SYNC_PHASE") == 2
    assert _round_trip(maps, back, "again.dat")[0] == text


def test_a_label_stays_on_its_card(maps):
    lat, _ = _parse(maps, _group((N, A), ("PHI2: SET_SYNC_PHASE\n", B)))
    text, back = _round_trip(maps, lat)
    lines = text.splitlines()
    assert lines.index("PHI2: SET_SYNC_PHASE") > lines.index(next(ln for ln in lines if ln.startswith("FIELD_MAP ")))
    assert [getattr(e, "label", None) for e in back.elements if isinstance(e, SetSyncPhase)] == ["PHI2"]


# ------------------------------------------------------------------ GAP
def _gain(lat, species, w=10.0):
    return reference_at(lat, ReferenceParticle(species, w, 162.5), len(lat.elements)).w_kin - w


def test_a_gap_card_accelerates_either_charge(tmp_path):
    lat, meta = _parse(tmp_path, "FREQ 162.5\nGAP 60000 -30 20 0\nEND\n")
    want = 0.06 * np.cos(np.radians(-30.0))
    assert _gain(lat, PROTON) == pytest.approx(want) and _gain(lat, H_MINUS) == pytest.approx(want)
    text, back = _round_trip(tmp_path, lat)
    assert "GAP 60000 -30 20" in text and _gain(back, H_MINUS) == pytest.approx(want)


def _signed(phase, charge):
    lat = Lattice()
    lat.reference_charge = charge
    lat.add(RFGap("G", voltage=0.06, phase=phase, frequency=162.5))
    return lat


@pytest.mark.parametrize("species", [PROTON, H_MINUS])
@pytest.mark.parametrize("phase", [-30.0, 150.0, 90.0, -90.0, 200.0])
def test_a_gap_with_the_signed_charge_keeps_its_kick_in_a_deck(tmp_path, species, phase):
    lat = _signed(phase, species.charge)
    text, back = _round_trip(tmp_path, lat)
    assert back.elements[-1].abs_charge
    assert _gain(back, species) == pytest.approx(_gain(lat, species), abs=1e-12)
    ref = ReferenceParticle(species, 10.0, 162.5)
    np.testing.assert_allclose(back.elements[-1].kick_matrix(ref), lat.elements[-1].kick_matrix(ref), atol=1e-12)


def test_a_gap_of_unknown_charge_is_written_for_a_positive_beam_with_a_warning(tmp_path):
    with pytest.warns(UserWarning, match="take the signed charge.*'G'.*positive beam"):
        write_tracewin(_signed(-30.0, None), str(tmp_path / "g.dat"))
    assert "GAP 60000 -30 0" in (tmp_path / "g.dat").read_text(encoding="latin-1")
    quiet = _signed(-30.0, None)
    quiet.elements[0].voltage = 0.0                       # nothing to get wrong
    _round_trip(tmp_path, quiet)


# ------------------------------------------------------------------ between MAD-X and TraceWin, H-
MADX = """beam, particle=h_minus, mass=0.939294, charge=-1, energy=0.949294;
c1: rfcavity, l=0, volt=-0.06, lag={lag}, freq=162.5;
d: drift, l=0.1;
s: sequence, refer=centre, l=0.3; c1, at=0.15; endsequence;
use, sequence=s;
"""


def test_an_h_minus_madx_cavity_keeps_its_gain_through_a_deck(tmp_path):
    (tmp_path / "a.madx").write_text(MADX.format(lag=0.3))
    lat, meta = parse_madx(str(tmp_path / "a.madx"))
    assert lat.reference_charge == -1
    gain = _gain(lat, H_MINUS)
    assert gain == pytest.approx(-0.06 * np.sin(2 * np.pi * 0.3), rel=1e-9)     # MAD-X's own rule
    _, back = _round_trip(tmp_path, lat)
    assert _gain(back, H_MINUS) == pytest.approx(gain, abs=1e-12)


def test_an_h_minus_deck_exports_the_gain_it_has(tmp_path):
    lat, _ = _parse(tmp_path, "FREQ 162.5\nDRIFT 100 20\nGAP 60000 -30 20\nDRIFT 100 20\nEND\n")
    ref = ReferenceParticle(H_MINUS, 10.0, 162.5)
    write_madx(lat, tmp_path / "a.madx", ref)
    back, _ = parse_madx(str(tmp_path / "a.madx"))
    assert _gain(lat, H_MINUS) == pytest.approx(0.06 * np.cos(np.radians(30.0)))
    assert _gain(back, H_MINUS) == pytest.approx(_gain(lat, H_MINUS), rel=1e-9)
