"""The `python -m linac_gen backtrack` subcommand."""

from tests.dataguard import needs, require  # noqa: E402
import re
from pathlib import Path

import numpy as np
import pytest

from linac_gen.__main__ import main

_REPO = Path(__file__).resolve().parents[2]
_DAT = _REPO / "examples" / "pipii" / "mebt" / "mebt.dat"

# Real PIP-II MEBT entrance Twiss (examples/pipii/mebt/mebt.lgproj) —
# unmatched defaults debunch the beam and push the bunchers far outside
# their linear range, so a matched beam is load-bearing here.
_TW = ["--species", "H-", "--energy", "2.1", "--freq", "162.5",
       "--beam", "emit_nx=0.21", "--beam", "alpha_x=1.228",
       "--beam", "beta_x=0.316", "--beam", "emit_ny=0.21",
       "--beam", "alpha_y=-0.095394", "--beam", "beta_y=0.113",
       "--beam", "emit_z=0.06231832", "--beam", "alpha_z=0.0",
       "--beam", "beta_z=819.05492"]


def test_backtrack_registered():
    with pytest.raises(SystemExit) as exc:
        main(["backtrack", "--help"])
    assert exc.value.code == 0


@needs("examples/pipii/mebt/mebt.dat")
def test_backtrack_design_mode(tmp_path):
    rc = main(["backtrack", str(_DAT), *_TW,
               "--n-particles", "300", "--seed", "5",
               "--out", str(tmp_path), "-q"])
    assert rc == 0
    assert list(tmp_path.glob("*_backtrack.h5"))


@needs("examples/pipii/mebt/mebt.dat")
def test_backtrack_envelope_mode(tmp_path):
    rc = main(["backtrack", str(_DAT), "--mode", "envelope", *_TW,
               "--out", str(tmp_path), "-q"])
    assert rc == 0
    assert list(tmp_path.glob("*_backtrack.h5"))


@needs("examples/pipii/mebt/mebt.dat")
def test_backtrack_dst_roundtrip_with_validate(tmp_path):
    """Forward run → .dst → backtrack → --validate closure must pass."""
    rc = main(["run", str(_DAT), "--mode", "mp", *_TW,
               "--n-particles", "500", "--seed", "11",
               "--write-dst", "--out", str(tmp_path), "-q"])
    assert rc == 0
    dst = tmp_path / "mebt_final.dst"
    assert dst.is_file()
    out_dst = tmp_path / "entrance.dst"
    rc = main(["backtrack", str(_DAT), "--dst", str(dst), *_TW,
               "--write-dst", str(out_dst), "--validate",
               "--out", str(tmp_path), "-q"])
    assert rc == 0                      # validate exits 1 on closure FAIL
    assert out_dst.is_file()

    # The reconstructed entrance must resemble the design entrance beam
    # (same Twiss family): sigma_x within the buncher fidelity floor.
    from linac_gen.io.tracewin_dst import load_dst
    particles, header = load_dst(str(out_dst))
    assert header["w_kin_ref"] == pytest.approx(2.1, rel=1e-3)
    sig_x = float(np.std(particles[:, 0]))
    assert 0.2 < sig_x < 2.0            # sane physical scale, not blown up


@needs("examples/pipii/mebt/mebt.dat")
def test_backtrack_subrange(tmp_path):
    rc = main(["backtrack", str(_DAT), *_TW,
               "--n-particles", "200", "--from-element", "2",
               "--to-element", "30", "--out", str(tmp_path), "-q"])
    assert rc == 0


def test_backtrack_bad_range_exits_2(tmp_path):
    rc = main(["backtrack", str(_DAT), *_TW,
               "--from-element", "50", "--to-element", "10",
               "--out", str(tmp_path), "-q"])
    assert rc == 2


def test_backtrack_missing_dst_exits_2(tmp_path):
    rc = main(["backtrack", str(_DAT), *_TW,
               "--dst", str(tmp_path / "nope.dst"),
               "--out", str(tmp_path), "-q"])
    assert rc == 2


def _drift_deck_and_exit_dst(tmp_path, n_outside):
    """A 100 mm drift with a 20 mm aperture and an exit beam of 100
    particles, ``n_outside`` of them beyond the aperture: the backward walk
    applies no cuts, the forward re-track loses exactly those."""
    from linac_gen.core.particle import H_MINUS
    from linac_gen.io.tracewin_dst import write_dst
    deck = tmp_path / "drift.dat"
    deck.write_text("DRIFT 100 20\nEND\n")
    rng = np.random.default_rng(4)
    p = rng.normal(size=(100, 6)) * [1.0, 0.5, 1.0, 0.5, 2.0, 1e-3]
    p[:n_outside, 0] = 30.0 + rng.uniform(0.0, 5.0, n_outside)
    dst = tmp_path / "exit.dst"
    write_dst(str(dst), p, current_mA=0.0, frequency_MHz=162.5,
              mass_MeV=H_MINUS.mass, w_kin_ref=2.1)
    return deck, dst, p


def test_validate_compares_the_same_particles(tmp_path, capsys):
    """One particle in a hundred is lost in the re-track: the closure is
    measured on the 99 that survive (round-off for a drift), and the loss
    is reported, not mixed into the sigmas (sigma_x of the survivors against
    that of all 100 differed by ~3x)."""
    deck, dst, p = _drift_deck_and_exit_dst(tmp_path, 1)
    rc = main(["backtrack", str(deck), "--dst", str(dst), *_TW[:6],
               "--validate", "--out", str(tmp_path), "-q"])
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert "99 of 100 exit particles survive the re-track" in out.out
    assert "field-map inverse: rk4" in out.out
    rels = [float(line.rsplit("rel=", 1)[1]) for line in out.out.splitlines()
            if "rel=" in line]
    assert len(rels) == 4 and max(rels) < 1e-9
    # particle by particle too, dW included: the loader references dW to the
    # bunch mean, the backward walk to the design exit energy
    res = next(line for line in out.out.splitlines() if "per-particle" in line)
    assert [float(v.split("=")[1]) < 1e-9 for v in res.split(":")[1].split()] == [True] * 4
    assert abs(np.std(p[1:, 0]) - np.std(p[:, 0])) > 1.0       # what the old check compared
    assert "1 of 100 lost in the re-track" in out.out


def test_validate_says_where_particles_were_lost(tmp_path, capsys):
    """Behind a solenoid map an exit beam with particles that cannot have come through it (the field turns them back on
    the way): they are lost on the way back, not in the re-track, and count towards the 5 %."""
    from linac_gen.core.particle import H_MINUS
    from linac_gen.io.tracewin_dst import write_dst
    z = np.linspace(0.0, 0.3, 1001)
    bz = 0.47 * np.exp(-((z - 0.15) / 0.045) ** 2)
    (tmp_path / "sol.bsz").write_text("\n".join(["1000 0.3", "1.0", *(f"{q:.9g}" for q in bz)]) + "\n")

    def check(name, aperture, angle):
        deck = tmp_path / f"{name}.dat"
        deck.write_text(f"FREQ 162.5\nDRIFT 30 {aperture} 0\nFIELD_MAP 10 300 0 0 1.0 0 0 0 sol\nDRIFT 30 0 0\nEND\n")
        p = np.random.default_rng(4).normal(size=(400, 6)) * [12.0, angle, 12.0, angle, 5.0, 1e-5]
        write_dst(str(tmp_path / f"{name}.dst"), p, current_mA=0.0, frequency_MHz=162.5, mass_MeV=H_MINUS.mass,
                  w_kin_ref=0.03)
        with pytest.warns(Warning, match="cannot have come through"):
            rc = main(["backtrack", str(deck), "--dst", str(tmp_path / f"{name}.dst"), "--species", "H-", "--energy",
                       "0.03", "--freq", "162.5", "--validate", "--out", str(tmp_path), "-q"])
        return rc, capsys.readouterr()

    rc, out = check("few", 0, 200.0)
    assert rc == 0, out.err
    lost = int(re.search(r"; (\d+) of 400 lost on the way back\)", out.out).group(1))
    assert 0 < lost <= 20
    assert f"{400 - lost} of 400 exit particles survive the way back and the re-track" in out.out
    rc, out = check("many", 60, 250.0)                         # and an aperture that the walk back does not know
    assert rc == 1
    n, back, again = map(int, re.search(r"(\d+) of 400 exit particles \([\d.]+ %\) are lost \((\d+) on the way back, "
                                        r"(\d+) in the re-track\)", out.err).groups())
    assert n == back + again and back > 20 and again > 0


def _dc_there_and_back(tmp_path, capsys, deck, *more, current="20", sc=True, n="2000"):
    """Forward run of a continuous beam, exit .dst, way back across the first
    RF and re-track (``--validate``): exit code, the four closures, messages."""
    beam = ["--species", "proton", "--energy", "0.5", "--freq", "162.5", "--n-particles", n, "--seed", "3",
            "--current", current, "--beam", "emit_nx=0.1", "--beam", "emit_ny=0.1", "--beam", "alpha_x=0",
            "--beam", "alpha_y=0", "--beam", "beta_x=1", "--beam", "beta_y=1", "--beam", "emit_z=0"]
    stated = [a for m in more if m.startswith("bunch_frequency_MHz") for a in ("--beam", m)]
    more = [m for m in more if not m.startswith("bunch_frequency_MHz")]
    assert main(["run", str(deck), "--mode", "mp", *beam, *stated, "--beam", "continuous=true", "--write-dst",
                 "--out", str(tmp_path), "-q"]) == 0
    capsys.readouterr()
    rc = main(["backtrack", str(deck), "--dst", str(tmp_path / f"{deck.stem}_final.dst"), *beam, *stated, "--beam",
               "continuous=false", *more, "--allow-dc-crossing", "--validate", *(["--sc-on"] if sc else []),
               "--out", str(tmp_path), "-q"])
    out = capsys.readouterr()
    rels = [float(line.rsplit("rel=", 1)[1]) for line in out.out.splitlines() if "rel=" in line]
    assert len(rels) == 4, out.out + out.err
    return rc, max(rels), out.err


@pytest.mark.parametrize("sc", [False, True], ids=["0 mA", "20 mA"])
@pytest.mark.parametrize("first, front", [("FREQ 162.5\n", ""), ("FREQ 162.5\n", "FREQ 325\n"), ("FREQ 162.5\n", "FREQ 81.25\n"),
                                          ("", "")], ids=["one frequency", "FREQ 325", "FREQ 81.25", "no card"])
def test_validate_of_a_beam_that_was_continuous(tmp_path, capsys, first, front, sc):
    """The re-track must end the continuous beam where the run does, and give
    the gap one of its periods.  Up to 1.26.4 it kept the beam continuous: at
    20 mA the energy spread came out 1-5 % off.  (A deck without any FREQ card
    has its gaps at 352.21 MHz, whatever the beam's frequency.)"""
    deck = tmp_path / "line.dat"
    deck.write_text(f"{first}DRIFT 60 500\n{front}GAP 20000 -90 500 0 0 0 0 0 0 0\n" + "DRIFT 60 500\n" * 4 + "END\n")
    rc, worst, err = _dc_there_and_back(tmp_path, capsys, deck, current="20" if sc else "0", sc=sc)
    assert rc == 0, err
    assert worst < (5e-3 if sc else 1e-9)      # (the re-track's grid is a fixed one)


@pytest.mark.parametrize("rate", ["81.25", "325", "162.5"], ids=["a sub-harmonic", "the gap's", "the beam's own"])
def test_validate_of_a_beam_that_was_continuous_with_a_stated_rate(tmp_path, capsys, rate):
    """``bunch_frequency_MHz``: the re-track runs with the same charge as the
    run (with the one of the file's frequency, sigma_W came out 19 % off)."""
    deck = tmp_path / "line.dat"
    deck.write_text("FREQ 162.5\nDRIFT 60 500\nFREQ 325\nGAP 20000 -90 500 0 0 0 0 0 0 0\n" + "DRIFT 60 500\n" * 4 + "END\n")
    rc, worst, err = _dc_there_and_back(tmp_path, capsys, deck, f"bunch_frequency_MHz={rate}")
    assert rc == 0, err
    assert worst < 5e-3


@pytest.mark.parametrize("first", ["0", "2", "3"], ids=["whole line", "from behind the lens", "from behind the card"])
@pytest.mark.parametrize("card", ["FREQ 325\n", "FREQ 81.25\n"], ids=["FREQ 325", "FREQ 81.25"])
def test_validate_with_an_electrostatic_lens(tmp_path, capsys, first, card):
    """Also back to between the lens and the first RF, where the beam is no
    longer treated as continuous but not bunched either: the re-track starts
    with that beam."""
    (tmp_path / "lens.esz").write_text("\n".join(["20 0.02", "1.0", *["1e-9"] * 21]) + "\n")
    deck = tmp_path / "line.dat"
    deck.write_text(f"FREQ 162.5\nFIELD_MAP 1 20 0 500 0 1.0 0 0 lens\nDRIFT 60 500\n{card}DRIFT 20 500\n"
                    "GAP 20000 -90 500 0 0 0 0 0 0 0\nDRIFT 60 500\nEND\n")
    rc, worst, err = _dc_there_and_back(tmp_path, capsys, deck, "--from-element", first, current="0", sc=False, n="500")
    assert rc == 0, err
    assert worst < 1e-9


def test_validate_fails_when_the_re_track_loses_particles(tmp_path, capsys):
    deck, dst, _ = _drift_deck_and_exit_dst(tmp_path, 10)
    rc = main(["backtrack", str(deck), "--dst", str(dst), *_TW[:6],
               "--validate", "--fieldmap-inverse", "linear",
               "--out", str(tmp_path), "-q"])
    out = capsys.readouterr()
    assert rc == 1
    assert "10 of 100 exit particles (10.0 %) are lost in the re-track" in out.err
    assert "worst relative sigma residual" not in out.err      # the survivors close
    assert "field-map inverse: linear" in out.err
