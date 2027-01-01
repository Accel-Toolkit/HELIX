"""The differentiable step tracker follows the per-particle setting, as the Tracker does.

Until release 1.26.0 this tracker gave every particle the reference particle's matrix whatever
``linac_gen.core.momentum`` said, while the Tracker's default became each particle's own momentum: a gradient
match with space charge then optimised a model the Tracker no longer used.  Pinned here:

* with the push on (the default) the step tracker lands on the Tracker's particles to rounding, on lines without
  losses that hold every supported element, with and without space charge (so also: the momenta are taken again
  after every kick, and the kicks sit where the Tracker puts them);
* with the push off it gives the results of release 1.26.0 (``fixtures/step_tracker_release_1_26_0.npz``, made on
  that release by ``fixtures/make_step_tracker_reference.py``): the particles to the last bit, the derivatives to the
  last bit without space charge and to rounding with it;
* its derivatives with respect to a quadrupole gradient, a solenoid field and a bend angle are those of the
  function it computes (central differences), through space charge, for sizes and for the phase;
* checkpointing and the vectorised Jacobian of the matcher do not change them, and the push chosen at the start
  holds for the replay of checkpointed segments.
"""
import platform
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from linac_gen.core import momentum  # noqa: E402
from linac_gen.core.lattice import Lattice  # noqa: E402
from linac_gen.core.simulation import Simulation  # noqa: E402
from linac_gen.elements.dipole import Dipole  # noqa: E402
from linac_gen.elements.drift import Drift  # noqa: E402
from linac_gen.tracking.torch_step_tracker import (  # noqa: E402
    DifferentiableStepTracker,
    track_beam_torch_stepwise,
)
from tests.tracking import step_tracker_cases as C  # noqa: E402

REFERENCE = np.load(Path(__file__).parent / "fixtures" / "step_tracker_release_1_26_0.npz")
ATTR = {"Quadrupole": "gradient", "Solenoid": "field", "Dipole": "angle"}
SC_IDS = ["no_sc", "sc"]


def _kw(sc):
    return dict(sc_cfg=C.SC if sc else None, macro_charge=C.macro_charge(C.bunch()) if sc else None)


def _knobs(lat, names, requires_grad=True):
    overrides, tensors = {}, []
    for el in lat.elements:
        if el.name in names:
            t = torch.tensor(float(getattr(el, ATTR[type(el).__name__])), dtype=torch.float64,
                             requires_grad=requires_grad)
            overrides[id(el)] = t
            tensors.append(t)
    return overrides, tensors


def _tracker(case, sc, each):
    """The numpy Tracker's particles at the end of a line, with the per-particle push on or off."""
    beam = C.bunch(current=C.CURRENT_MA if sc else 0.0)
    with momentum.setting(each):
        Simulation(C.CASES[case](), beam, space_charge=C.SC if sc else None).run()
    assert beam.n_alive == beam.n_particles, "the comparison needs a line without losses"
    return beam.particles


def _alpha_and_size(P):
    """(alpha_x, alpha_y, sigma_x, sigma_y) of an (N, 6) array of particles."""
    c = P - P.mean(axis=0)
    out = []
    for i in (0, 2):
        xx, xpxp, xxp = np.mean(c[:, i] ** 2), np.mean(c[:, i + 1] ** 2), np.mean(c[:, i] * c[:, i + 1])
        out.append(-xxp / np.sqrt(xx * xpxp - xxp ** 2))
    return out[0], out[1], np.sqrt(np.mean(c[:, 0] ** 2)), np.sqrt(np.mean(c[:, 2] ** 2))


# ----------------------------------------------------------------------------------------------------------------------
# the push on: the Tracker's default push
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sc", [False, True], ids=SC_IDS)
@pytest.mark.parametrize("case", sorted(C.CASES))
def test_own_momentum_lands_on_the_trackers_particles(case, sc):
    want = _tracker(case, sc, True)
    got = track_beam_torch_stepwise(C.CASES[case](), C.ref(), C.bunch().particles.copy(), per_particle=True,
                                    **_kw(sc)).detach().numpy()
    # coordinates of order 1 to 200 (mm, mrad, degrees); measured: 2e-15 to 7e-13
    assert np.abs(got - want).max() < 5e-12
    ax, ay, sx, sy = _alpha_and_size(got)
    bx, by, tx, ty = _alpha_and_size(want)
    assert abs(ax - bx) < 1e-9 and abs(ay - by) < 1e-9          # the paper's thresholds for the exit observables
    assert abs(sx - tx) < 1e-9 and abs(sy - ty) < 1e-9          # mm: 1e-6 um


@pytest.mark.parametrize("sc", [False, True], ids=SC_IDS)
@pytest.mark.parametrize("case", sorted(C.CASES))
def test_the_two_pushes_differ_and_one_matrix_is_not_the_trackers_default(case, sc):
    """What the fix is about: the one-matrix result is far from the Tracker's default push on every line."""
    one = track_beam_torch_stepwise(C.CASES[case](), C.ref(), C.bunch().particles.copy(), per_particle=False,
                                    **_kw(sc)).detach().numpy()
    assert np.abs(one - _tracker(case, sc, True)).max() > 0.1


@pytest.mark.parametrize("sc", [False, True], ids=SC_IDS)
@pytest.mark.parametrize("species", ["H-", "electron"])
def test_own_momentum_for_a_negative_charge(species, sc):
    """The sign of the charge turns a quadrupole's and a solenoid's focusing around; the reference follows the
    bend's design arc whatever its charge."""
    from linac_gen.core.particle import ELECTRON, H_MINUS
    sp, strength = {"H-": (H_MINUS, 1.0), "electron": (ELECTRON, 0.05)}[species]
    beam = C.bunch(current=(C.CURRENT_MA if sc else 0.0), species=sp)
    x0 = beam.particles.copy()
    with momentum.setting(True):
        Simulation(C.mixed(strength), beam, space_charge=C.SC if sc else None).run()
    assert beam.n_alive == beam.n_particles
    kw = dict(sc_cfg=C.SC if sc else None, macro_charge=C.macro_charge(C.bunch(species=sp)) if sc else None)
    got = track_beam_torch_stepwise(C.mixed(strength), C.ref(sp), x0, per_particle=True, **kw)
    assert np.abs(got.detach().numpy() - beam.particles).max() < 5e-12
    one = track_beam_torch_stepwise(C.mixed(strength), C.ref(sp), x0, per_particle=False, **kw)
    assert np.abs(one.detach().numpy() - beam.particles).max() > 1e-3


def _set(element, value):
    """Give a magnet another design value, as a deck would (a bend's arc follows its angle by itself)."""
    setattr(element, ATTR[type(element).__name__], value)


@pytest.mark.parametrize("sc", [False, True], ids=SC_IDS)
@pytest.mark.parametrize("case, knob, factor", [
    ("fodo", "QF", 1.13), ("fodo_skew", "QS", 0.9), ("solenoid", "SOL", 1.2), ("magnet_errors", "QE", 1.1),
    ("magnet_errors", "SE", 0.85), ("bend", "B1", 1.07), ("bend_negative", "B1", 0.9), ("bend_vertical_up", "BU", 1.1),
    ("bend_negative_radius", "BR", 1.05), ("bend_own_faces_and_error", "B1", 1.08), ("bend_field_index", "BN", 0.93)])
def test_a_knob_handed_in_at_another_value_is_the_tracker_with_that_value(case, knob, factor, sc):
    """What the matcher does at every step: the variable's value comes in as a tensor.  The result is the Tracker's
    for a lattice that has that value (a gradient or field error of the magnet still on top of it)."""
    lat = C.CASES[case]()
    el = next(e for e in lat.elements if e.name == knob)
    value = factor * float(getattr(el, ATTR[type(el).__name__]))
    got = track_beam_torch_stepwise(lat, C.ref(), C.bunch().particles.copy(), per_particle=True,
                                    overrides={id(el): torch.tensor(value, dtype=torch.float64, requires_grad=True)},
                                    **_kw(sc)).detach().numpy()
    other = C.CASES[case]()
    _set(next(e for e in other.elements if e.name == knob), value)
    beam = C.bunch(current=C.CURRENT_MA if sc else 0.0)
    with momentum.setting(True):
        Simulation(other, beam, space_charge=C.SC if sc else None).run()
    assert beam.n_alive == beam.n_particles
    assert np.abs(got - beam.particles).max() < 5e-12


@pytest.mark.parametrize("sc", [False, True], ids=SC_IDS)
@pytest.mark.parametrize("requires_grad", [True, False], ids=["in_the_graph", "plain_tensor"])
def test_a_variable_that_stands_at_zero_is_the_trackers_drift(requires_grad, sc):
    """A gradient or a solenoid field of exactly zero, handed in as a tensor: the Tracker pushes such a magnet as
    a drift (a solenoid then with the path of the particle's slope, which it leaves out when there is a field)."""
    lat = C.no_field()
    overrides, _ = _knobs(lat, ("Q0", "S0"), requires_grad=requires_grad)
    got = track_beam_torch_stepwise(lat, C.ref(), C.bunch().particles.copy(), per_particle=True, overrides=overrides,
                                    **_kw(sc)).detach().numpy()
    assert np.abs(got - _tracker("no_field", sc, True)).max() < 5e-12


@pytest.mark.parametrize("field", [9.99e-13, -5e-13])
def test_a_field_below_the_threshold_handed_in_as_a_variable_is_the_drift(field):
    """The Tracker takes a solenoid below 1e-12 T as a drift.  As a variable such a field keeps its derivative, and
    the particles are the drift's: to the bit on macOS, and within a unit in the last place on Linux, where torch
    and numpy round the phase of a few particles differently (2 of 200 here; the test asked for equal bits up to
    1.28.1 and failed there)."""
    from linac_gen.elements.solenoid import Solenoid
    lat = C._line(Drift("D1", 100.0), Solenoid("S0", 150.0, field=0.0), Drift("D2", 100.0))
    knob = torch.tensor(field, dtype=torch.float64, requires_grad=True)
    got = track_beam_torch_stepwise(lat, C.ref(), C.bunch().particles.copy(), per_particle=True,
                                    overrides={id(lat.elements[1]): knob})
    beam = C.bunch(current=0.0)
    with momentum.setting(True):
        Simulation(lat, beam).run()
    np.testing.assert_array_max_ulp(got.detach().numpy(), beam.particles, maxulp=2)
    assert float(torch.autograd.grad((got[:, 0] * got[:, 3]).mean(), knob)[0]) != 0.0


def _steep_bunch():
    """The test bunch with slopes of 5 mrad: the path of a particle's slope is then a visible part of its phase."""
    x0 = C.bunch().particles.copy()
    x0[:, [1, 3]] *= 8.0
    return x0


def _zero_line():
    from linac_gen.elements.drift import Drift
    from linac_gen.elements.quadrupole import Quadrupole
    from linac_gen.elements.solenoid import Solenoid
    return C._line(Drift("D1", 100.0), Quadrupole("QF", 80.0, gradient=6.0), Drift("D2", 100.0),
                   Solenoid("S0", 150.0, field=0.0), Drift("D3", 100.0), Quadrupole("Q0", 100.0, gradient=0.0),
                   Drift("D4", 100.0), Quadrupole("QD", 80.0, gradient=-6.0), Drift("D5", 120.0))


def _zero_line_run(knob, sc):
    """The line with a solenoid field and a gradient standing at zero as variables, ``knob`` being varied: a
    function value -> (observables, the tensor)."""
    lat, x0 = _zero_line(), _steep_bunch()
    el = {e.name: e for e in lat.elements}

    def run(value, requires_grad=False):
        t = torch.tensor(value, dtype=torch.float64, requires_grad=requires_grad)
        ov = {id(el[n]): torch.tensor(0.0, dtype=torch.float64, requires_grad=True) for n in ("S0", "Q0")}
        ov[id(el[knob])] = t
        out = track_beam_torch_stepwise(lat, C.ref(), x0, overrides=ov, per_particle=True, **_kw(sc))
        return _observables(out), t

    return run, float(el[knob].gradient)


def _against_central_differences(run, v0):
    obs, t = run(v0, True)
    worst = {}
    for name, value in obs.items():
        auto = float(torch.autograd.grad(value, t, retain_graph=True)[0])
        assert np.isfinite(auto) and auto != 0.0
        worst[name] = min(abs((float(run(v0 + h)[0][name]) - float(run(v0 - h)[0][name])) / (2.0 * h) / auto - 1.0)
                          for h in (1e-4, 1e-5, 1e-6))
    return worst


@pytest.mark.parametrize("sc", [False, True], ids=SC_IDS)
def test_derivatives_with_other_variables_standing_at_zero(sc):
    """Two variables stand at zero (a solenoid field and a gradient) while a third is varied.  The Tracker pushes
    a magnet without strength as a drift, so the phase behind it carries the path of each particle's slope, and
    its dependence on the particles must be in the graph.  The bunch has slopes of 5 mrad to make that path count."""
    worst = _against_central_differences(*_zero_line_run("QF", sc))
    assert max(worst.values()) < 2e-6, worst


@pytest.mark.parametrize("sc", [False, True], ids=SC_IDS)
def test_the_derivative_with_respect_to_a_gradient_that_stands_at_zero(sc):
    """In the dependence on the gradient itself the lens is taken at the particles as they are.  For the transverse
    beam that is the derivative of the tracked beam.  For the phase it is so up to the square of the slopes: at
    exactly zero gradient the Tracker's phase is the drift's exact one, off the curve of the lens's path (second
    order in the slopes), and a difference quotient across zero sees the lens on both sides.  Measured at 5 mrad:
    2e-5 in the mean phase and 5e-4 in its spread (on the ``no_field`` line with its 0.6 mrad: 7e-8)."""
    worst = _against_central_differences(*_zero_line_run("Q0", sc))
    assert worst["mean_x2"] < 2e-6 and worst["sigma_y2"] < 2e-6, worst
    assert worst["mean_phase"] < 2e-4 and worst["sigma_phi2"] < 3e-3, worst


def test_forward_mode_gives_the_same_jacobian_also_at_zero_strength():
    """A forward-mode variable does not ask for a gradient; it is a variable all the same."""
    lat, x0 = _zero_line(), C.bunch().particles.copy()
    el = {e.name: e for e in lat.elements}

    def residual(x):
        out = track_beam_torch_stepwise(lat, C.ref(), x0, per_particle=True,
                                        overrides={id(el["Q0"]): x[0], id(el["S0"]): x[1], id(el["QF"]): x[2]})
        c = out - out.mean(dim=0, keepdim=True)
        return torch.stack(((out[:, 0] ** 2).mean(), (c[:, 2] ** 2).mean(), (c[:, 0] * c[:, 3]).mean(), out[:, 4].mean()))

    x = torch.tensor([0.0, 0.0, 6.0], dtype=torch.float64)
    reverse = torch.autograd.functional.jacobian(residual, x, vectorize=True)
    forward = torch.autograd.functional.jacobian(residual, x, vectorize=True, strategy="forward-mode")
    assert float(reverse[:3].abs().min()) > 0.0                 # every variable moves the transverse beam
    assert torch.allclose(forward, reverse, rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("case", ["fodo", "solenoid", "bend_negative"])
def test_a_particle_without_kinetic_energy_takes_the_trackers_linear_slip(case):
    beam = C.bunch(current=0.0)
    beam.particles[3, 5] = -3.0                       # no kinetic energy left
    beam.particles[7, 5] = -3.4                       # below it
    x0 = beam.particles.copy()
    with momentum.setting(True):
        Simulation(C.CASES[case](), beam).run()
    assert beam.n_alive == beam.n_particles
    got = track_beam_torch_stepwise(C.CASES[case](), C.ref(), x0, per_particle=True).detach().numpy()
    assert np.isfinite(got).all() and np.abs(got - beam.particles).max() < 5e-12


def test_a_bend_with_its_field_off_goes_straight_to_its_rotated_exit_face():
    """A 10 degree bend of 1 m radius with no field is not a drift: a particle on the axis comes out at
    rho (1 / cos theta - 1) with the slope tan theta, as in the Tracker."""
    lat = Lattice()
    lat.add(Dipole("B0", angle=10.0, rho=1000.0, field_rel=-1.0))
    X = np.zeros((2, 6))
    out = track_beam_torch_stepwise(lat, C.ref(), X, per_particle=True).detach().numpy()
    theta = np.radians(10.0)
    assert out[0, 0] == pytest.approx(1000.0 * (1.0 / np.cos(theta) - 1.0), rel=1e-12)     # 15.427 mm
    assert out[0, 1] == pytest.approx(1000.0 * np.tan(theta), rel=1e-12)                   # 176.327 mrad
    drift = Lattice()
    drift.add(Drift("D", lat.elements[0].length))
    assert np.abs(track_beam_torch_stepwise(drift, C.ref(), X, per_particle=True).detach().numpy()).max() == 0.0


# ----------------------------------------------------------------------------------------------------------------------
# the push off: release 1.26.0 (particles bit for bit; derivatives through space charge to rounding)
# ----------------------------------------------------------------------------------------------------------------------
# The stored numbers are release 1.26.0's.  The space-charge kick goes through torch's FFT, whose rounding belongs to
# the torch build: with the torch and the machine that made the file (recorded in it) the same bits are asked for
# in the particles; with others the numbers to rounding (torch 2.16 against the file's 2.10: 4e-14 in the particles,
# 2e-15 in the derivatives).  The derivatives are asked for to rounding everywhere: since release 1.26.2 the Green
# function under a gradient is the shared-vertex build, which sums the same terms in another order (2e-15 here).
# That the RELEASES give the same bits in the particles was checked by running them side by side in one environment.
STORED = ("release", "torch", "machine")
SAME_LIBRARIES = (str(REFERENCE["torch"]) == torch.__version__
                  and str(REFERENCE["machine"]) == f"{platform.system()} {platform.machine()}")


def test_the_reference_file_is_release_1_26_0_and_holds_every_case():
    want = set()
    for case in C.CASES:
        for sc in ("nosc", "sc"):
            want.add(f"{case}__{sc}__plain")
            if case in C.KNOBS:
                want |= {f"{case}__{sc}__knob", f"{case}__{sc}__knob__grad"}
    assert str(REFERENCE["release"]) == "1.26.0"
    assert set(REFERENCE.files) - set(STORED) == want


@pytest.mark.parametrize("key", sorted(k for k in REFERENCE.files if k not in STORED and not k.endswith("__grad")))
def test_one_matrix_is_release_1_26_0(key):
    case, sc, knob = key.split("__")
    lat = C.CASES[case]()
    overrides, tensors = _knobs(lat, C.KNOBS[case]) if knob == "knob" else (None, [])
    got = track_beam_torch_stepwise(lat, C.ref(), C.bunch().particles.copy(), overrides=overrides,
                                    per_particle=False, **_kw(sc == "sc"))
    values = got.detach().numpy()
    grads = np.array([float(g) for g in torch.autograd.grad((got * got).sum(), tensors)]) if tensors else None
    apart = np.abs(values - REFERENCE[key]).max()
    if SAME_LIBRARIES:
        assert np.array_equal(values, REFERENCE[key]), f"not the stored bits; largest difference {apart:.1e}"
        if grads is not None and sc == "nosc":
            assert np.array_equal(grads, REFERENCE[key + "__grad"])              # no Green function in these
        elif grads is not None:
            assert np.allclose(grads, REFERENCE[key + "__grad"], rtol=1e-12, atol=0.0)   # measured: 1.2e-15
    else:
        # coordinates up to 160 (mm, mrad, degrees), derivatives of 90 to 6000
        assert apart < 1e-10
        assert grads is None or np.allclose(grads, REFERENCE[key + "__grad"], rtol=1e-9, atol=0.0)


# ----------------------------------------------------------------------------------------------------------------------
# the setting
# ----------------------------------------------------------------------------------------------------------------------
def test_the_default_follows_the_setting_and_an_argument_overrides_it():
    lat, x0 = C.fodo(), C.bunch().particles.copy()
    on = track_beam_torch_stepwise(lat, C.ref(), x0, per_particle=True, **_kw(True))
    off = track_beam_torch_stepwise(lat, C.ref(), x0, per_particle=False, **_kw(True))
    assert not torch.equal(on, off)
    with momentum.setting(True):
        assert torch.equal(track_beam_torch_stepwise(lat, C.ref(), x0, **_kw(True)), on)
        assert torch.equal(track_beam_torch_stepwise(lat, C.ref(), x0, per_particle=False, **_kw(True)), off)
    with momentum.setting(False):
        assert torch.equal(track_beam_torch_stepwise(lat, C.ref(), x0, **_kw(True)), off)
        assert torch.equal(track_beam_torch_stepwise(lat, C.ref(), x0, per_particle=True, **_kw(True)), on)
        tracker = DifferentiableStepTracker(lat, C.ref())
        assert torch.equal(tracker.track(x0, **_kw(True)), off)
        assert torch.equal(tracker.track(x0, per_particle=True, **_kw(True)), on)


def test_the_push_chosen_at_the_start_holds_for_the_replay_of_checkpointed_segments():
    """Checkpointed segments are run again in the backward pass: with the push they were run with, whatever the
    setting says by then."""
    lat, x0 = C.fodo(), C.bunch().particles.copy()

    def gradient(switch_before_backward):
        overrides, (qf, qd) = _knobs(lat, ("QF", "QD"))
        with momentum.setting(True):
            out = track_beam_torch_stepwise(lat, C.ref(), x0, overrides=overrides, checkpoint=True, **_kw(True))
            loss = (out[:, 0] ** 2).mean() + out[:, 4].mean()
            if not switch_before_backward:
                return torch.autograd.grad(loss, (qf, qd))
        with momentum.setting(False):
            return torch.autograd.grad(loss, (qf, qd))

    for a, b in zip(gradient(False), gradient(True), strict=True):
        assert float(a) == float(b)


def test_the_same_call_gives_the_same_bits():
    lat, x0 = C.bend(), C.bunch().particles.copy()
    first = track_beam_torch_stepwise(lat, C.ref(), x0, per_particle=True, **_kw(True))
    assert torch.equal(first, track_beam_torch_stepwise(C.bend(), C.ref(), x0, per_particle=True, **_kw(True)))


# ----------------------------------------------------------------------------------------------------------------------
# derivatives
# ----------------------------------------------------------------------------------------------------------------------
def _observables(out):
    c = out - out.mean(dim=0, keepdim=True)
    return {"mean_x2": (out[:, 0] ** 2).mean(), "sigma_y2": (c[:, 2] ** 2).mean(),
            "mean_phase": out[:, 4].mean(), "sigma_phi2": (c[:, 4] ** 2).mean()}


@pytest.mark.parametrize("sc", [False, True], ids=SC_IDS)
@pytest.mark.parametrize("case, knob", [("fodo", "QF"), ("fodo_skew", "QS"), ("solenoid", "SOL"), ("bend", "B1"),
                                        ("bend_vertical", "BV"), ("bend_own_faces_and_error", "B1"),
                                        ("no_field", "Q0"), ("negative_drift", "QF"), ("magnet_errors", "QE"),
                                        ("magnet_errors", "SE"), ("bend_vertical_up", "BU"),
                                        ("bend_negative_radius", "BR"), ("negative_magnets", "QN"),
                                        ("negative_magnets", "SN")])
def test_derivatives_are_those_of_the_tracked_beam(case, knob, sc):
    """Reverse mode against central differences, for sizes and for the phase.  The step is swept: with space
    charge the mesh makes the function rough at large steps, and rounding takes over at small ones, so the best
    of the sweep is asked to agree.  The bound is the difference quotient's own noise, not the derivative's
    error: measured 2e-12 to 2.4e-9 for the sizes; up to 1.6e-6 for the phase (the mean phase's derivative with
    respect to a solenoid field is small against the rounding of the phase itself)."""
    lat = C.CASES[case]()
    el = next(e for e in lat.elements if e.name == knob)
    v0 = float(getattr(el, ATTR[type(el).__name__]))
    x0 = C.bunch().particles.copy()

    def run(value, requires_grad=False):
        t = torch.tensor(value, dtype=torch.float64, requires_grad=requires_grad)
        out = track_beam_torch_stepwise(lat, C.ref(), x0, overrides={id(el): t}, per_particle=True, **_kw(sc))
        return _observables(out), t

    obs, t = run(v0, True)
    scale = max(abs(v0), 1.0)
    for name, value in obs.items():
        auto = float(torch.autograd.grad(value, t, retain_graph=True)[0])
        assert np.isfinite(auto) and auto != 0.0
        best = np.inf
        for h in (1e-4, 1e-5, 1e-6):
            fd = (float(run(v0 + h * scale)[0][name]) - float(run(v0 - h * scale)[0][name])) / (2.0 * h * scale)
            best = min(best, abs(fd / auto - 1.0))
        assert best < (2e-5 if "ph" in name else 2e-7), (name, auto, best)


def test_a_field_index_bend_keeps_its_derivative():
    """A bend with a field index is one matrix (and its field error's orbit offset) in both pushes: the angle
    knob's derivative through its slices."""
    lat = C.bend_field_index()
    el = next(e for e in lat.elements if e.name == "BN")
    x0 = C.bunch().particles.copy()

    def run(value, requires_grad=False):
        t = torch.tensor(value, dtype=torch.float64, requires_grad=requires_grad)
        out = track_beam_torch_stepwise(lat, C.ref(), x0, overrides={id(el): t}, per_particle=True, **_kw(True))
        return (out[:, 0] ** 2).mean() + out[:, 4].mean(), t

    loss, t = run(10.0, True)
    auto = float(torch.autograd.grad(loss, t)[0])
    best = min(abs((float(run(10.0 + h)[0]) - float(run(10.0 - h)[0])) / (2.0 * h) / auto - 1.0)
               for h in (1e-3, 1e-4, 1e-5))
    assert best < 2e-6


@pytest.mark.parametrize("setting", [True, False], ids=["setting_on", "setting_off"])
def test_checkpointing_does_not_change_the_derivatives(setting):
    """Also with the push asked for in the call against the setting: the checkpointed segments take the call's."""
    lat, x0 = C.solenoid(), C.bunch().particles.copy()

    def gradient(checkpoint):
        overrides, tensors = _knobs(lat, ("SOL",))
        out = track_beam_torch_stepwise(lat, C.ref(), x0, overrides=overrides, checkpoint=checkpoint,
                                        per_particle=True, **_kw(True))
        return float(torch.autograd.grad((out[:, 0] ** 2).mean() + out[:, 4].mean(), tensors)[0])

    with momentum.setting(setting):
        plain = gradient(False)
        assert plain != 0.0
        assert gradient(True) == pytest.approx(plain, rel=1e-12)


def test_the_matchers_vectorised_jacobian_is_the_plain_one():
    """The gradient matcher takes its Jacobian with batched reverse passes through checkpointed segments."""
    lat, x0 = C.fodo(), C.bunch().particles.copy()
    qf, qd = (next(e for e in lat.elements if e.name == n) for n in ("QF", "QD"))

    def residual(x):
        out = track_beam_torch_stepwise(lat, C.ref(), x0, overrides={id(qf): x[0], id(qd): x[1]},
                                        checkpoint=True, per_particle=True, **_kw(True))
        c = out - out.mean(dim=0, keepdim=True)
        return torch.stack(((c[:, 0] ** 2).mean().sqrt(), (c[:, 2] ** 2).mean().sqrt(),
                            (c[:, 0] * c[:, 1]).mean(), out[:, 4].mean()))

    x = torch.tensor([8.0, -8.0], dtype=torch.float64)
    plain = torch.autograd.functional.jacobian(residual, x, vectorize=False)
    batched = torch.autograd.functional.jacobian(residual, x, vectorize=True)
    assert plain.shape == (4, 2) and float(plain.abs().min()) > 0.0
    assert torch.allclose(batched, plain, rtol=1e-11, atol=0.0)
