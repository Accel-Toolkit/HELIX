"""Small loss-free lines for the differentiable step tracker's tests (not a test module).

Every case is a function that returns a fresh lattice.  They cover what the step tracker supports: drifts,
quadrupoles (both signs, skew, zero gradient), a solenoid (and one with no field), sector bends (both signs of the
angle and of the radius, vertical ones, pole-face elements beside the body, the element's own e1/e2, a field error,
the field off, a field index with and without field), gradient and field errors, a drift and magnets of negative
length, the cards that set the reference, and a step grid that leaves sub-steps after the last space-charge bundle.  ``tests/tracking/fixtures/make_step_tracker_reference.py`` runs them on a release to freeze its results.
"""
import numpy as np

from linac_gen.core.beam import Beam
from linac_gen.core.config import SpaceChargeConfig
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.core.step_config import StepConfig
from linac_gen.elements.dipole import Dipole
from linac_gen.elements.drift import Drift
from linac_gen.elements.edge import Edge
from linac_gen.elements.lattice_commands import Freq, SetReferenceEnergy
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.elements.solenoid import Solenoid

SC = SpaceChargeConfig(nx=16, ny=16, nz=16, grid_extent=4.0, use_gpu="cpu", grid_mode="adaptive")
CURRENT_MA = 12.0


def ref(species=PROTON):
    return ReferenceParticle(species=species, w_kin=3.0, frequency=352.21)


def bunch(n=200, seed=7, current=CURRENT_MA, species=PROTON):
    """200 protons at 3 MeV: 1 mm, 0.6 mrad, 5 degrees and 0.5 % in momentum (rms)."""
    beam = Beam(ref=ref(species), n_particles=n, current=current)
    rng = np.random.default_rng(seed)
    for column, sigma in enumerate((1.0, 0.6, 1.0, 0.6, 5.0, 0.03)):
        beam.particles[:, column] = rng.normal(0.0, sigma, n)
    return beam


def macro_charge(beam):
    return (beam.current * 1e-3) / (beam.bunch_frequency * 1e6) / beam.n_particles


def _line(*elements, steps=None):
    lat = Lattice()
    for e in elements:
        lat.add(e)
    if steps is not None:
        lat.step_config = StepConfig(*steps)
    return lat


def fodo():
    return _line(Drift("D1", 200.0), Quadrupole("QF", 100.0, gradient=8.0), Drift("D2", 400.0),
                 Quadrupole("QD", 100.0, gradient=-8.0), Drift("D3", 200.0))


def fodo_skew():
    return _line(Drift("D1", 150.0), Quadrupole("QS", 120.0, gradient=6.0, skew_angle=30.0), Drift("D2", 300.0),
                 Quadrupole("QD", 100.0, gradient=-7.0), Drift("D3", 150.0))


def fodo_steps():
    """step1 / step2 = 150 / 50: the drifts leave sub-steps after their last space-charge bundle."""
    return _line(Drift("D0", 42.0), Quadrupole("QF", 100.0, gradient=8.0), Drift("D1", 41.91),
                 Quadrupole("QD", 80.0, gradient=-9.0), Drift("D2", 263.7), steps=(150, 50))


def solenoid():
    return _line(Drift("D1", 150.0), Solenoid("SOL", 200.0, field=0.4), Drift("D2", 300.0),
                 Quadrupole("QF", 80.0, gradient=5.0), Drift("D3", 150.0))


def no_field():
    """A quadrupole with no gradient and a solenoid with no field: both are drifts."""
    return _line(Drift("D1", 100.0), Quadrupole("Q0", 100.0, gradient=0.0), Drift("D2", 100.0),
                 Solenoid("S0", 150.0, field=0.0), Drift("D3", 100.0), Quadrupole("QF", 80.0, gradient=6.0),
                 Drift("D4", 120.0))


def bend():
    """A sector bend toward -x with a pole-face element on each side."""
    return _line(Drift("D1", 150.0), Edge("E1", pole_rotation=5.0, rho=800.0, gap=20.0),
                 Dipole("B1", angle=20.0, rho=800.0), Edge("E2", pole_rotation=5.0, rho=800.0, gap=20.0),
                 Drift("D2", 300.0), Quadrupole("QF", 80.0, gradient=5.0), Drift("D3", 200.0))


def bend_negative():
    return _line(Drift("D1", 150.0), Dipole("B1", angle=-15.0, rho=700.0), Drift("D2", 250.0),
                 Quadrupole("QD", 80.0, gradient=-5.0), Drift("D3", 150.0))


def bend_vertical():
    return _line(Drift("D1", 150.0), Edge("E1", pole_rotation=4.0, rho=600.0, hv=1),
                 Dipole("BV", angle=-12.0, rho=600.0, hv=1), Edge("E2", pole_rotation=4.0, rho=600.0, hv=1),
                 Drift("D2", 250.0), Quadrupole("QF", 80.0, gradient=5.0), Drift("D3", 150.0))


def bend_own_faces_and_error():
    """The element's own e1 / e2 and a field error of 0.1 %."""
    return _line(Drift("D1", 150.0), Dipole("B1", angle=12.0, rho=700.0, e1=4.0, e2=6.0, field_rel=1e-3),
                 Drift("D2", 300.0), Quadrupole("QF", 80.0, gradient=4.0), Drift("D3", 150.0))


def bend_field_off():
    """A bend of 10 degrees with its field switched off: straight to the rotated exit face."""
    return _line(Drift("D1", 100.0), Dipole("B0", angle=10.0, rho=1000.0, field_rel=-1.0), Drift("D2", 150.0))


def bend_field_index():
    """A combined-function bend (field index 0.3) with a field error: one matrix for every particle."""
    return _line(Drift("D1", 150.0), Dipole("BN", angle=10.0, rho=900.0, field_index=0.3, field_rel=2e-3),
                 Drift("D2", 250.0), Quadrupole("QF", 80.0, gradient=4.0), Drift("D3", 150.0))


def mixed(strength=1.0):
    """A quadrupole, a solenoid and a bend in one line (for a beam of another charge); ``strength`` scales the
    gradients and the solenoid's field (an electron of 3 MeV has a twentieth of the proton's rigidity)."""
    return _line(Drift("D1", 150.0), Quadrupole("QF", 100.0, gradient=7.0 * strength), Drift("D2", 200.0),
                 Solenoid("SOL", 150.0, field=0.35 * strength), Drift("D3", 200.0),
                 Dipole("B1", angle=15.0, rho=700.0), Drift("D4", 200.0),
                 Quadrupole("QD", 100.0, gradient=-6.0 * strength), Drift("D5", 150.0))


def negative_drift():
    """A drift of negative length (a deck that steps back) between two quadrupoles."""
    return _line(Drift("D1", 200.0), Quadrupole("QF", 100.0, gradient=7.0), Drift("D2", 180.0), Drift("DB", -60.0),
                 Drift("D3", 120.0), Quadrupole("QD", 100.0, gradient=-6.0), Drift("D4", 150.0))


def negative_magnets():
    """A quadrupole and a solenoid of negative length, on a step grid that leaves sub-steps."""
    return _line(Drift("D1", 300.0), Quadrupole("QF", 100.0, gradient=5.0), Drift("D2", 200.0),
                 Quadrupole("QN", -80.0, gradient=-4.0), Drift("D3", 150.0), Solenoid("SN", -60.0, field=0.3),
                 Drift("D4", 200.0), steps=(150, 50))


def magnet_errors():
    """A quadrupole with a gradient error and a solenoid with a field error."""
    return _line(Drift("D1", 150.0), Quadrupole("QE", 100.0, gradient=7.0, gradient_rel=0.03), Drift("D2", 200.0),
                 Solenoid("SE", 150.0, field=0.35, field_rel=-0.04), Drift("D3", 200.0),
                 Quadrupole("QD", 100.0, gradient=-6.0), Drift("D4", 150.0))


def bend_vertical_up():
    """A vertical bend of positive angle."""
    return _line(Drift("D1", 150.0), Dipole("BU", angle=12.0, rho=600.0, hv=1), Drift("D2", 250.0),
                 Quadrupole("QF", 80.0, gradient=5.0), Drift("D3", 150.0))


def bend_negative_radius():
    """A bend whose radius is given negative."""
    return _line(Drift("D1", 150.0), Dipole("BR", angle=15.0, rho=-700.0), Drift("D2", 250.0),
                 Quadrupole("QD", 80.0, gradient=-5.0), Drift("D3", 150.0))


def bend_field_index_off():
    """A combined-function bend with its field switched off: one matrix and the orbit offset of the missing field."""
    return _line(Drift("D1", 150.0), Dipole("BX", angle=8.0, rho=900.0, field_index=0.3, field_rel=-1.0),
                 Drift("D2", 200.0), Quadrupole("QF", 80.0, gradient=4.0), Drift("D3", 150.0))


def cards():
    """A change of the clock and two of the reference energy inside a line."""
    return _line(Drift("D1", 200.0), Freq("F", frequency_mhz=704.42), Quadrupole("QF", 100.0, gradient=8.0),
                 Drift("D2", 200.0), SetReferenceEnergy("E1", energy_MeV=3.2), Quadrupole("QD", 100.0, gradient=-8.0),
                 Drift("D3", 150.0), SetReferenceEnergy("E2", energy_MeV=0.1, shift=True),
                 Solenoid("SOL", 150.0, field=0.3), Drift("D4", 200.0))


CASES = {f.__name__: f for f in (fodo, fodo_skew, fodo_steps, solenoid, no_field, bend, bend_negative,
                                 bend_vertical, bend_own_faces_and_error, bend_field_off, bend_field_index, cards,
                                 negative_drift, magnet_errors, bend_vertical_up, bend_negative_radius,
                                 bend_field_index_off, negative_magnets)}

# the tunable element of a case (its name), for the runs with the design value handed in as a tensor
KNOBS = {"fodo": ("QF", "QD"), "fodo_skew": ("QS",), "solenoid": ("SOL",), "bend": ("B1",), "bend_negative": ("B1",),
         "bend_vertical": ("BV",), "bend_own_faces_and_error": ("B1",), "no_field": ("Q0", "S0"),
         "negative_drift": ("QF",), "magnet_errors": ("QE", "SE"), "bend_vertical_up": ("BU",),
         "bend_negative_radius": ("BR",), "bend_field_index_off": ("BX",), "negative_magnets": ("QN", "SN")}
