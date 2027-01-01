"""The differentiable step tracker follows ``green_build`` of the space-charge configuration.

With ``"symmetric"`` every kick builds its Green's function from one octant and mirrors it: the particles and the
derivatives of the exact build within rounding, and the multiparticle tracker's with the same configuration.
"""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from linac_gen.core import momentum  # noqa: E402
from linac_gen.core.beam import Beam  # noqa: E402
from linac_gen.core.config import SpaceChargeConfig  # noqa: E402
from linac_gen.core.lattice import Lattice  # noqa: E402
from linac_gen.core.particle import PROTON  # noqa: E402
from linac_gen.core.reference import ReferenceParticle  # noqa: E402
from linac_gen.core.simulation import Simulation  # noqa: E402
from linac_gen.elements.drift import Drift  # noqa: E402
from linac_gen.elements.quadrupole import Quadrupole  # noqa: E402
from linac_gen.pic.macrocharge import macro_charge_for  # noqa: E402
from linac_gen.pic.torch import poisson, sc_kick  # noqa: E402
from linac_gen.tracking.torch_step_tracker import (  # noqa: E402
    DifferentiableStepTracker,
    track_beam_torch_stepwise,
)


def _ref():
    return ReferenceParticle(species=PROTON, w_kin=3.0, frequency=352.21)


def _line(quad_first=False):
    lat = Lattice()
    if not quad_first:
        lat.add(Drift("D1", length=200.0))
    lat.add(Quadrupole("QF", length=100.0, gradient=8.0))
    lat.add(Drift("D2", length=400.0))
    lat.add(Quadrupole("QD", length=100.0, gradient=-8.0))
    lat.add(Drift("D3", length=200.0))
    return lat


def _beam(n=200, current=12.0, seed=7):
    beam = Beam(ref=_ref(), n_particles=n, current=current)
    rng = np.random.default_rng(seed)
    for column, sigma in enumerate([1.0, 0.1, 1.0, 0.1, 5.0, 0.01]):
        beam.particles[:, column] = rng.normal(0.0, sigma, n)
    return beam


def _cfg(build, n=16, **more):
    return SpaceChargeConfig(nx=n, ny=n, nz=n, grid_extent=4.0, use_gpu="cpu", grid_mode="adaptive",
                             green_build=build, **more)


def _track(build, *, quad_first=False, gradient=None, checkpoint=False, beam=None, **more):
    lat = _line(quad_first)
    beam = _beam() if beam is None else beam
    overrides = None if gradient is None else {id(next(e for e in lat.elements if e.name == "QF")): gradient}
    return track_beam_torch_stepwise(lat, _ref(), beam.particles.copy(), overrides=overrides, sc_cfg=_cfg(build, **more),
                                     macro_charge=macro_charge_for(beam), checkpoint=checkpoint)


def _bits(t):
    return np.ascontiguousarray(t.detach().numpy()).view(np.uint64)


@pytest.fixture(autouse=True)
def _empty_cache():
    sc_kick.clear_solver_cache()
    yield
    sc_kick.clear_solver_cache()


def _count_builds(monkeypatch):
    built = []
    for name in ("build_integrated_greens_torch", "build_integrated_greens_symmetric_torch"):
        real = getattr(poisson, name)
        monkeypatch.setattr(poisson, name, lambda *a, _n=name, _f=real, **k: (built.append(_n), _f(*a, **k))[1])
    return built


@pytest.mark.parametrize("build", ["exact", "symmetric"])
def test_every_kick_of_a_pass_builds_what_the_configuration_names(monkeypatch, build):
    built = _count_builds(monkeypatch)
    g = torch.tensor(8.0, dtype=torch.float64, requires_grad=True)
    _track(build, gradient=g, quad_first=True)                 # with a gradient no built solver is reused
    want = "build_integrated_greens_symmetric_torch" if build == "symmetric" else "build_integrated_greens_torch"
    assert len(built) > 4 and set(built) == {want}


@pytest.mark.parametrize("kernel", ["cic", "tsc"])
def test_the_mirrored_kernel_gives_the_particles_of_the_exact_one(kernel):
    one, other = _track("exact", kernel=kernel), _track("symmetric", kernel=kernel)
    assert float((one - other).abs().max()) < 1e-11 * float(one.abs().max())


@pytest.mark.parametrize("build", ["exact", "symmetric"])
@pytest.mark.parametrize("each", [True, False], ids=["own momentum", "one matrix"])
def test_the_pass_is_the_multiparticle_trackers_with_the_same_setting(build, each):
    """One configuration means one build in both trackers (up to 1.27.0 the differentiable one built "exact"
    whatever the configuration said)."""
    with momentum.setting(each):
        beam = _beam()
        tracked = copy.deepcopy(beam)
        Simulation(_line(), tracked, space_charge=_cfg(build)).run()
        assert tracked.n_alive == beam.n_particles, "no particles should be lost"
        out = _track(build).detach().numpy()
    assert np.abs(out - tracked.particles).max() < 1e-11 * float(np.abs(tracked.particles).max())


def test_the_tracker_class_follows_the_setting(monkeypatch):
    built = _count_builds(monkeypatch)
    beam = _beam()
    out = DifferentiableStepTracker(_line(), _ref()).track(beam.particles.copy(), sc_cfg=_cfg("symmetric"),
                                                           macro_charge=macro_charge_for(beam))
    assert set(built) == {"build_integrated_greens_symmetric_torch"}
    assert np.array_equal(_bits(out), _bits(_track("symmetric")))


@pytest.mark.parametrize("quad_first", [False, True])
def test_a_recorded_pass_gives_the_unrecorded_particles_bit_for_bit(quad_first):
    with torch.no_grad():
        plain = _track("symmetric", gradient=torch.tensor(8.0, dtype=torch.float64), quad_first=quad_first)
    g = torch.tensor(8.0, dtype=torch.float64, requires_grad=True)
    for checkpoint in (False, True):
        recorded = _track("symmetric", gradient=g, quad_first=quad_first, checkpoint=checkpoint)
        assert recorded.requires_grad
        assert np.array_equal(_bits(recorded), _bits(plain))


QUANTITIES = {"x size": lambda out: out[:, 0].pow(2).mean(),
              "energy spread": lambda out: out[:, 5].pow(2).mean()}


def _derivative(build, quantity, *, quad_first, checkpoint=False):
    g = torch.tensor(8.0, dtype=torch.float64, requires_grad=True)
    out = _track(build, gradient=g, quad_first=quad_first, checkpoint=checkpoint, beam=_beam(n=1500))
    QUANTITIES[quantity](out).backward()
    return float(g.grad)


@pytest.mark.parametrize("quantity", list(QUANTITIES))
@pytest.mark.parametrize("quad_first", [False, True], ids=["quadrupole behind the first kick", "first kick in the quadrupole"])
def test_the_derivative_is_that_of_the_calculation(quantity, quad_first):
    """Against central differences of the unrecorded pass; the mesh of every kick behind the quadrupole, and with
    it the mirrored Green's function, depends on the gradient."""
    def value(gradient):
        with torch.no_grad():
            out = _track("symmetric", gradient=torch.tensor(gradient, dtype=torch.float64), quad_first=quad_first,
                         beam=_beam(n=1500))
        return float(QUANTITIES[quantity](out))
    h = 1e-6
    central = (value(8.0 + h) - value(8.0 - h)) / (2 * h)
    mine = _derivative("symmetric", quantity, quad_first=quad_first)
    # The pass is only piecewise smooth in the gradient (particles change cells), so the step has to stay small and
    # the difference carries its rounding: at this step up to 5e-8 on macOS and 1.3e-6 on Linux (the energy spread
    # with the first kick in the quadrupole), and 1e-5 at a ten times smaller or larger step.  What this line is
    # for is far larger: without the kernel's own derivative the four cases are off by 0.25 to 110.
    assert mine == pytest.approx(central, rel=1e-4)
    assert mine == pytest.approx(_derivative("exact", quantity, quad_first=quad_first), rel=1e-8)


@pytest.mark.parametrize("quad_first", [False, True])
def test_checkpointing_gives_the_same_derivative(quad_first):
    plain = _derivative("symmetric", "x size", quad_first=quad_first)
    assert plain != 0.0
    assert _derivative("symmetric", "x size", quad_first=quad_first, checkpoint=True) == pytest.approx(plain, rel=1e-11)
