"""Rows of diagnostics inside a group of field maps (SHIFT_IN_FIELD_MAP).

The row of a diagnostic is written behind the first half integration step
that ends at or behind it.  Up to 1.28.1 that half step was found from the
reference particle's position, which is added up step by step; far along a
line its rounding is larger than the 1e-9 mm that were allowed for it, so a
diagnostic exactly at the end of a step was written half a step late, and
one at the exit of the group never.  Now the half step is found by its
number.  The maps here are made up.
"""
import numpy as np
import pytest

from linac_gen.core.beam import Beam
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.simulation import Simulation
from linac_gen.diagnostics.recorder import DiagnosticRecorder
from linac_gen.elements.drift import Drift
from linac_gen.elements.field_map import FieldMap
from linac_gen.elements.marker import Marker
from linac_gen.elements.superposed_field_map import SuperposedFieldMap
from linac_gen.io.field_map_reader import FieldMapData
from linac_gen.tracking.tracker import marker_half_step

LENGTH, STEPS = 300.0, 1500          # the group: 0.2 mm steps, half steps of 0.1 mm
HALF = 0.5 * LENGTH / STEPS
#: where the diagnostics stand (mm from the group's entrance) and the end of the half step that has their row
PLACES = {0.0: 0.0, 0.05: 0.1, 0.1: 0.1, 30.0: 30.0, 60.0: 60.0, 60.04: 60.1, 90.0: 90.0,
          120.0: 120.0, 150.0: 150.0, 180.0: 180.0, 210.0: 210.0, 240.0: 240.0, 270.0: 270.0,
          299.9: 299.9, 300.0: 300.0}


def test_the_half_step_of_a_place():
    n = 2 * STEPS
    assert marker_half_step(0.0, 2 * HALF, n) == 0                  # the entrance
    assert marker_half_step(1e-10, 2 * HALF, n) == 0
    assert marker_half_step(0.05, 2 * HALF, n) == 1
    assert marker_half_step(LENGTH, 2 * HALF, n) == n               # the exit
    assert marker_half_step(LENGTH + 1e-6, 2 * HALF, n) is None     # beyond it: never reached
    for k in range(0, n + 1):
        assert marker_half_step(k * HALF, 2 * HALF, n) == k         # the end of half step k
        assert marker_half_step(k * HALF - 1e-6, 2 * HALF, n) == k  # a little in front of it
        if k < n:
            assert marker_half_step(k * HALF + 1e-6, 2 * HALF, n) == k + 1


def test_the_half_step_with_steps_that_are_no_round_numbers():
    """Steps of 300/7000 mm: k steps times that length is not exactly the
    place a deck gives, in either direction."""
    ds, n = 300.0 / 7000.0, 14000
    for k in (1, 2, 3, 699, 700, 6999, 7000, 13999, 14000):
        assert marker_half_step(k * (0.5 * ds), ds, n) == k
        assert marker_half_step(round(k * 0.5 * ds, 9), ds, n) == k


def _line():
    z = np.linspace(0.0, LENGTH, 151)
    magnet = FieldMap("SOL", length=LENGTH, aperture=30.0, n_steps=STEPS, field_data=FieldMapData(
        z=z, Bz=0.35 * (0.5 - 0.5 * np.cos(2.0 * np.pi * z / LENGTH)), symmetry="1d"))
    zc = np.linspace(0.0, 120.0, 121)
    cavity = FieldMap("CAV", length=120.0, phase=-25.0, frequency=352.21, aperture=30.0, n_steps=600,
                      field_data=FieldMapData(z=zc, Ez=2.0 * np.sin(np.pi * zc / 120.0), symmetry="1d"))
    group = SuperposedFieldMap("GRP", [(0.0, magnet), (90.0, cavity)], interior_markers=[
        (dz, Marker(f"AT{i}", snapshot=False)) for i, dz in enumerate(PLACES)])
    lat = Lattice()
    lat.add(Drift("D1", length=50.0, aperture=30.0))
    lat.add(group)
    lat.add(Drift("D2", length=50.0, aperture=30.0))
    return lat


def _rows(s_start, monkeypatch, **options):
    """A run that begins at ``s_start``: where the reference stood when each
    diagnostic's row was written (mm behind the group's entrance), and the
    recorder."""
    ref = ReferenceParticle(species=PROTON, w_kin=3.0, frequency=352.21)
    ref.s = s_start
    beam = Beam(ref=ref, n_particles=64, current=0.0)
    rng = np.random.default_rng(11)
    for c, width in enumerate((1.5, 0.8, 1.5, 0.8, 4.0, 0.008)):
        beam.particles[:, c] = rng.normal(0.0, width, 64)
    written = {}
    record = DiagnosticRecorder.record

    def spy(self, b, s_position, element_name="INPUT"):
        if element_name.startswith("AT"):
            written[element_name] = float(b.ref.s) - (s_start + 50.0)
        return record(self, b, s_position, element_name)

    monkeypatch.setattr(DiagnosticRecorder, "record", spy)
    return written, Simulation(_line(), beam, **options).run()


@pytest.mark.parametrize("s_start", [0.0, 20000.3, 123456.789])
def test_every_row_is_written_at_the_end_of_its_half_step(s_start, monkeypatch):
    """At the start of a line and far along it: the same half steps."""
    written, rec = _rows(s_start, monkeypatch)
    assert len(written) == len(PLACES)                   # the one at the exit too
    for i, (dz, end) in enumerate(PLACES.items()):
        assert written[f"AT{i}"] == pytest.approx(end, abs=1e-6), dz
        row = rec.element_names.index(f"AT{i}")
        assert rec.s[row] == pytest.approx(s_start + 50.0 + dz, abs=1e-6)


def test_a_row_at_the_end_of_a_step_is_the_tracker_s_own_row_there(monkeypatch):
    """With rows at every integration step, a diagnostic at the end of a
    step has the beam of the tracker's own row there, to the last bit; one
    at the entrance the beam that arrives; one at the exit the beam that
    leaves."""
    _written, rec = _rows(20000.3, monkeypatch, record_substeps=True)
    names, sigma = list(rec.element_names), np.asarray(rec.sigma_matrix)
    s = np.asarray(rec.s)
    compared = 0
    for i, dz in enumerate(PLACES):
        steps = dz / (2 * HALF)
        if dz in (0.0, LENGTH) or abs(steps - round(steps)) > 1e-9:
            continue                                     # (not at the end of a whole step)
        row = names.index(f"AT{i}")
        twins = [j for j in range(len(s)) if j != row and abs(s[j] - s[row]) < 1e-6
                 and not names[j].startswith("AT")]
        assert twins, dz
        assert np.array_equal(sigma[row], sigma[twins[0]]), dz
        compared += 1
    assert compared == 9
    first, last = names.index("AT0"), names.index(f"AT{len(PLACES) - 1}")
    assert np.array_equal(sigma[first], sigma[rec.element_exit_idx[0]])     # behind the drift in front
    assert np.array_equal(sigma[last], sigma[rec.element_exit_idx[1]])      # the group's own exit
