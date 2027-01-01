"""M5 — gradient-based matching THROUGH non-linear PIC space charge.

The ``gradient`` algorithm with ``space_charge=True`` runs a Levenberg-
Marquardt solve whose residual is a macro-particle bunch tracked through
the differentiable PIC step tracker. It must recover a known quad gradient
from a wrong start.
"""
import pytest

torch = pytest.importorskip("torch")

from linac_gen.core.config import BeamConfig, SpaceChargeConfig
from linac_gen.core.lattice import Lattice
from linac_gen.distributions.factory import create_beam
from linac_gen.elements.drift import Drift
from linac_gen.elements.lattice_commands import Adjust, SetSize
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.matching import match
from linac_gen.matching.constraints import collect_constraints
from linac_gen.matching.engine import _link_group_index
from linac_gen.matching.torch_objective import build_torch_residual_sc
from linac_gen.matching.variables import collect_variables

_TRUE_GRADIENT = 6.0

# The exact SC config match()'s gradient path builds internally — kept in
# sync so the target computed here matches what the matcher optimises.
_SC = SpaceChargeConfig(nx=32, ny=32, nz=32, grid_extent=4.0,
                        use_gpu="cpu", grid_mode="adaptive",
                        green_build="symmetric")


def _bcfg():
    # emit_z 0.3 pi deg MeV with beta_z 10 deg/MeV is 1.73 deg by 173 keV rms: an energy spread of 5.8 % at 3 MeV.
    # That is far more than a linac bunch has; it is kept because it makes the two pushes differ visibly (0.2 % in
    # the rms size on the line below; the difference is about proportional to the spread).
    return BeamConfig(species="proton", energy=3.0, frequency=352.21,
                      n_particles=10, distribution="waterbag", current=5.0,
                      emit_nx=0.25, alpha_x=0.0, beta_x=2.0,
                      emit_ny=0.25, alpha_y=0.0, beta_y=2.0,
                      emit_z=0.3, alpha_z=0.0, beta_z=10.0)


def _fodo(quad_gradient, set_size_x_mm, aperture=10.0):
    lat = Lattice()
    lat.add(Drift("D1", length=200.0, aperture=aperture))
    lat.add(Adjust("CMD1", target="QUAD", param_idx=2, link_group=0,
                    vmin=-30, vmax=30, start_step=0.5))
    lat.add(Quadrupole("QUAD_001", length=100.0, gradient=quad_gradient,
                       aperture=aperture))
    lat.add(Drift("D2", length=200.0, aperture=aperture))
    lat.add(SetSize("CSET", k=1.0, x_mm=set_size_x_mm, y_mm=0.0,
                    phi_or_z=0.0))
    return lat


def _sigma_x_at(gradient, aperture=10.0):
    """End-of-lattice sigma_x at a quad gradient, with non-linear PIC SC —
    computed through the exact residual match() uses internally."""
    bcfg = _bcfg()
    lat = _fodo(quad_gradient=gradient, set_size_x_mm=1.0, aperture=aperture)
    ref = create_beam(bcfg, seed=42).ref
    variables = collect_variables(lat, bcfg)
    constraints = collect_constraints(lat)
    col, ncol = _link_group_index(variables)
    r = build_torch_residual_sc(lat, bcfg, ref, variables, constraints,
                                col, ncol, sc_cfg=_SC)
    # SetSize residual is sigma_x - x_mm, with x_mm = 1.0 here.
    return float(r(torch.tensor([gradient], dtype=torch.float64))[0]) + 1.0


def _sigma_x_in_the_tracker(gradient):
    """The same bunch the matcher's residual tracks, through the numpy Tracker with the same space-charge mesh:
    sigma_x at the end of the line.  Without a pipe: the matcher's tracker has none, and the Tracker would lose
    the bunch's tail on this line's 10 mm."""
    import numpy as np

    from linac_gen.core.beam import Beam
    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import geometric_emittances, input_dispersion
    from linac_gen.matching.torch_objective import _build_sigma_matrix, _sample_bunch
    bcfg = _bcfg()
    ref = create_beam(bcfg, seed=42).ref
    ex, ey, ez = geometric_emittances(bcfg, max(float(ref.bg), 1e-9))
    sigma_in = _build_sigma_matrix(bcfg.alpha_x, bcfg.beta_x, ex, bcfg.alpha_y, bcfg.beta_y, ey,
                                   bcfg.alpha_z, bcfg.beta_z, ez, **input_dispersion(bcfg))
    beam = Beam(ref=ref.copy(), n_particles=1500, current=bcfg.current)
    beam.particles[:] = _sample_bunch(sigma_in, 1500, 42)
    Simulation(_fodo(quad_gradient=gradient, set_size_x_mm=1.0, aperture=0.0), beam, space_charge=_SC).run()
    assert beam.n_alive == beam.n_particles
    x = beam.particles[:, 0]
    return float(np.sqrt(np.mean((x - x.mean()) ** 2)))


@pytest.mark.parametrize("each", [True, False], ids=["own_momentum", "one_matrix"])
def test_the_matchers_model_is_the_trackers(each):
    """What a gradient match with space charge optimises is what the Tracker gives for the same bunch, with the
    push that is set: in release 1.26.0 it was the one-matrix push even when the Tracker's was each particle's
    own momentum, so a matched solution missed its targets when it was tracked."""
    from linac_gen.core import momentum
    with momentum.setting(each):
        matcher = _sigma_x_at(_TRUE_GRADIENT, aperture=0.0)
        tracker = _sigma_x_in_the_tracker(_TRUE_GRADIENT)
    assert matcher == pytest.approx(tracker, abs=1e-9)             # mm: 1e-6 um


def test_a_residual_keeps_the_push_it_was_built_with():
    """One match, one model: a change of the setting while a match runs does not reach its residual."""
    from linac_gen.core import momentum
    bcfg = _bcfg()
    lat = _fodo(quad_gradient=_TRUE_GRADIENT, set_size_x_mm=1.0)
    ref = create_beam(bcfg, seed=42).ref
    variables, constraints = collect_variables(lat, bcfg), collect_constraints(lat)
    col, ncol = _link_group_index(variables)
    x = torch.tensor([_TRUE_GRADIENT], dtype=torch.float64)
    with momentum.setting(True):
        r = build_torch_residual_sc(lat, bcfg, ref, variables, constraints, col, ncol, sc_cfg=_SC)
        built = float(r(x)[0])
    with momentum.setting(False):
        assert float(r(x)[0]) == built


def test_a_quadrupole_with_higher_multipoles_is_refused():
    """The step tracker has no G3..G6 kicks: a match through them would optimise another beam than the Tracker's."""
    lat = _fodo(quad_gradient=_TRUE_GRADIENT, set_size_x_mm=1.0)
    next(e for e in lat.elements if e.name == "QUAD_001").g3 = 40.0
    with pytest.raises(ValueError, match="higher multipoles of 'QUAD_001'"):
        match(lat, _bcfg(), algorithm="gradient", space_charge=True, max_iter=3)


def _thin_kick(kind, strength):
    import numpy as np

    from linac_gen.elements.matrix_element import MatrixElement
    from linac_gen.elements.multipole import Multipole
    from linac_gen.elements.steerer import Steerer
    if kind == "sextupole":
        return Multipole("KICK", knl=[0.0, 0.0, 40.0 * strength])
    if kind == "skew octupole":
        return Multipole("KICK", ksl=[0.0, 0.0, 0.0, 4.0e4 * strength])
    if kind == "steerer, by":
        return Steerer("KICK", by_l=1e-3 * strength)
    if kind == "steerer, bx":
        return Steerer("KICK", bx_l=-2e-3 * strength)
    offset = np.zeros(6)
    offset[5] = 0.03 * strength                      # an energy offset, MeV
    return MatrixElement("KICK", np.eye(6), offset=offset)


@pytest.mark.parametrize("kind, named", [("sextupole", "thin multipole 'KICK'"), ("skew octupole", "thin multipole 'KICK'"),
                                         ("steerer, by", "steerer 'KICK'"), ("steerer, bx", "steerer 'KICK'"),
                                         ("matrix offset", "matrix element 'KICK'")])
def test_a_thin_kick_the_step_tracker_does_not_have_is_refused(kind, named):
    """A thin multipole, a steerer or the offset of a matrix element leaves the matrix the identity, so the gradient
    algorithm's gate lets it pass; with space charge the bunch is tracked, and the step tracker would leave the
    kick out.  Without strength the element does nothing and the match runs."""
    lat = _fodo(quad_gradient=_TRUE_GRADIENT, set_size_x_mm=1.0)
    lat.elements.insert(3, _thin_kick(kind, 1.0))
    with pytest.raises(ValueError, match=named):
        match(lat, _bcfg(), algorithm="gradient", space_charge=True, max_iter=3)
    lat.elements[3] = _thin_kick(kind, 0.0)
    assert match(lat, _bcfg(), algorithm="gradient", space_charge=True, max_iter=2) is not None


def _residual_with_lattice(lat, sc_cfg):
    bcfg = _bcfg()
    variables = collect_variables(lat, bcfg)
    col, ncol = _link_group_index(variables)
    return build_torch_residual_sc(lat, bcfg, create_beam(bcfg, seed=42).ref, variables, collect_constraints(lat),
                                   col, ncol, sc_cfg=sc_cfg)


def _residual_with(sc_cfg):
    return _residual_with_lattice(_fodo(quad_gradient=_TRUE_GRADIENT, set_size_x_mm=1.0), sc_cfg)


def test_a_fixed_grid_gets_the_adaptive_only_warning():
    """The matcher's space-charge kick re-fits its grid to the beam at every kick.  A configuration that asks for a
    fixed grid is matched in the adaptive model all the same, and says so, as the torch backend of the Tracker
    does; the Tracker with the fixed grid gives another beam (1.8 % in the rms size on this line)."""
    import warnings

    from linac_gen.pic.torch.solver import AdaptiveOnlyBackendWarning
    fixed = SpaceChargeConfig(nx=32, ny=32, nz=32, grid_extent=4.0, use_gpu="cpu", grid_mode="fixed",
                              green_build="symmetric")           # the build of _SC, so that the two are one model
    with pytest.warns(AdaptiveOnlyBackendWarning, match="grid_mode='fixed'"):
        r = _residual_with(fixed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AdaptiveOnlyBackendWarning)
        adaptive = _residual_with(_SC)
    x = torch.tensor([_TRUE_GRADIENT], dtype=torch.float64)
    assert float(r(x)[0]) == float(adaptive(x)[0])             # the same model in both


def test_a_solve_kept_for_several_kicks_gets_the_warning_too():
    """With ``reuse_every`` above 1 the Tracker keeps one field solve for several kicks.  The matcher's kick solves
    at every kick: a configuration that asks for the reuse is matched in that model all the same, and says so, like a
    fixed grid.  Called from a script it said nothing up to 1.28.1."""
    import warnings

    from linac_gen.pic.torch.solver import AdaptiveOnlyBackendWarning
    kept = SpaceChargeConfig(nx=32, ny=32, nz=32, grid_extent=4.0, use_gpu="cpu", grid_mode="adaptive",
                             green_build="symmetric", reuse_every=3)
    with pytest.warns(AdaptiveOnlyBackendWarning, match="reuse_every=3"):
        r = _residual_with(kept)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AdaptiveOnlyBackendWarning)
        every = _residual_with(_SC)
    x = torch.tensor([_TRUE_GRADIENT], dtype=torch.float64)
    assert float(r(x)[0]) == float(every(x)[0])                # the same model in both


def test_a_continuous_beam_is_refused_by_the_residual_itself():
    """The matcher's bunch is a bunch: it has no space charge of a continuous beam.  ``match`` refuses such a beam
    for the gradient algorithm; the residual, built by a script, now does too (it tracked it as a bunch)."""
    lat = _fodo(quad_gradient=_TRUE_GRADIENT, set_size_x_mm=1.0)
    bcfg = _bcfg()
    bcfg.continuous = True
    variables = collect_variables(lat, bcfg)
    col, ncol = _link_group_index(variables)
    ref = create_beam(_bcfg(), seed=42).ref
    with pytest.raises(ValueError, match="continuous"):
        build_torch_residual_sc(lat, bcfg, ref, variables, collect_constraints(lat), col, ncol, sc_cfg=_SC)


def test_a_grid_card_the_step_tracker_does_not_follow_is_refused():
    """A HELIX_SC_GRID card changes the Tracker's space-charge grid from its place on; the step tracker keeps one
    grid.  The match is refused unless the configuration tells the Tracker to ignore the card too."""
    from linac_gen.core.config import SpaceChargeConfig
    from linac_gen.elements.sc_grid import ScGridDirective
    lat = _fodo(quad_gradient=_TRUE_GRADIENT, set_size_x_mm=1.0)
    lat.elements.insert(3, ScGridDirective("GRID", 12.0))
    with pytest.raises(ValueError, match="grid card 'GRID'"):
        match(lat, _bcfg(), algorithm="gradient", space_charge=True, max_iter=3)
    auto = SpaceChargeConfig(nx=32, ny=32, nz=32, grid_extent=4.0, use_gpu="cpu", grid_mode="adaptive", grid_card="auto")
    assert _residual_with_lattice(lat, auto) is not None       # "auto" on an adaptive grid ignores the card as well
    ignore = SpaceChargeConfig(nx=32, ny=32, nz=32, grid_extent=4.0, use_gpu="cpu", grid_mode="adaptive",
                               grid_card="ignore")          # the matcher's own mesh; only the card's policy differs
    assert match(lat, _bcfg(), algorithm="gradient", space_charge=True, max_iter=2, mp_sc_config=ignore) is not None


def test_the_two_pushes_give_the_matcher_different_beams():
    from linac_gen.core import momentum
    with momentum.setting(True):
        own = _sigma_x_at(_TRUE_GRADIENT)
    with momentum.setting(False):
        one = _sigma_x_at(_TRUE_GRADIENT)
    assert abs(own - one) > 1e-6


def test_gradient_sc_recovers_known_quad():
    """Set the SET_SIZE target to sigma_x at a known quad gradient, start
    the quad wrong, and let gradient+SC matching recover the known value."""
    target = _sigma_x_at(_TRUE_GRADIENT)
    lat = _fodo(quad_gradient=9.0, set_size_x_mm=target)   # wrong start
    result = match(lat, _bcfg(), algorithm="gradient", space_charge=True,
                   max_iter=60)
    assert result.success, f"matching failed: cost={result.cost:.3e}"
    assert result.x_final[0] == pytest.approx(_TRUE_GRADIENT, abs=3e-3)
    assert result.cost < 1e-9


def test_the_result_names_the_green_function_build_of_its_model():
    """A match through space charge says how its model built the Green's function: the gradient algorithm's own
    default (symmetric, from 1.28.0), the build of a configuration that is handed in, and nothing without space
    charge.  Up to 1.28.1 the result did not say."""
    def result(**options):
        lat = _fodo(quad_gradient=_TRUE_GRADIENT + 0.01, set_size_x_mm=_sigma_x_at(_TRUE_GRADIENT))
        return match(lat, _bcfg(), algorithm="gradient", max_iter=2, **options)
    assert result(space_charge=True).sc_green_build == "symmetric"
    exact = SpaceChargeConfig(nx=32, ny=32, nz=32, grid_extent=4.0, use_gpu="cpu", grid_mode="adaptive",
                              green_build="exact")
    assert result(space_charge=True, mp_sc_config=exact).sc_green_build == "exact"
    assert result(space_charge=False).sc_green_build is None
    # without current no Green's function is built at all: no name
    lat = _fodo(quad_gradient=_TRUE_GRADIENT + 0.01, set_size_x_mm=_sigma_x_at(_TRUE_GRADIENT))
    still = _bcfg()
    still.current = 0.0
    assert match(lat, still, algorithm="gradient", max_iter=2, space_charge=True).sc_green_build is None
    # the point-charge Green function has one build, whatever the setting says
    point = SpaceChargeConfig(nx=32, ny=32, nz=32, grid_extent=4.0, use_gpu="cpu", grid_mode="adaptive",
                              green_kind="point", green_build="symmetric")
    assert result(space_charge=True, mp_sc_config=point).sc_green_build == "exact"
    # another algorithm: the multiparticle cost with a configuration handed in says its build; the envelope cost,
    # which does not use that configuration, says nothing
    def other(**options):
        lat = _fodo(quad_gradient=_TRUE_GRADIENT + 0.01, set_size_x_mm=_sigma_x_at(_TRUE_GRADIENT))
        return match(lat, _bcfg(), algorithm="least_squares", max_iter=2, space_charge=True, mp_sc_config=exact,
                     **options)
    assert other(cost_solver="mp", mp_n_particles=200).sc_green_build == "exact"
    assert other(cost_solver="envelope").sc_green_build is None


# ----------------------------------------------------------------------------------------------------------------------
# the Green function under a gradient: the shared-vertex build in place of release 1.26.1's per-corner graph
# ----------------------------------------------------------------------------------------------------------------------
def _per_corner_under_a_gradient(monkeypatch):
    """Release 1.26.1's choice, for comparison: the per-corner graph whenever the spacing carries a gradient.
    Returns the list the per-corner builds are counted in."""
    from linac_gen.pic.torch import greens as G
    from linac_gen.pic.torch import poisson as P
    used = []

    def as_in_1_26_1(n_grid, dx, *, dtype=torch.float64, device=None):
        dx = torch.as_tensor(dx, dtype=dtype, device=device)
        if torch.is_grad_enabled() and dx.requires_grad:
            used.append(1)
            return G._igf_torch_corners(n_grid, dx, dtype=dtype, device=device)
        return G._igf_torch_vertex(n_grid, dx, dtype=dtype, device=device)

    monkeypatch.setattr(P, "build_integrated_greens_torch", as_in_1_26_1)
    return used


def _two_knob_line(g1=6.0, g2=-5.0, x_mm=1.0, y_mm=1.3):
    lat = Lattice()
    lat.add(Drift("D1", length=200.0))
    lat.add(Adjust("CMD1", target="QUAD", param_idx=2, link_group=0, vmin=-30, vmax=30, start_step=0.5))
    lat.add(Quadrupole("QUAD_001", length=100.0, gradient=g1))
    lat.add(Drift("D2", length=150.0))
    lat.add(Adjust("CMD2", target="QUAD", param_idx=2, link_group=0, vmin=-30, vmax=30, start_step=0.5))
    lat.add(Quadrupole("QUAD_002", length=100.0, gradient=g2))
    lat.add(Drift("D3", length=200.0))
    lat.add(SetSize("CSET", k=1.0, x_mm=x_mm, y_mm=y_mm, phi_or_z=0.0))
    return lat


# A 16-cube mesh for the comparisons with the per-corner graph, which at the matcher's 32 cube needs 4.5 GB.
_SC16 = SpaceChargeConfig(nx=16, ny=16, nz=16, grid_extent=4.0, use_gpu="cpu", grid_mode="adaptive")


def _residual_and_jacobian(lat, x):
    """The matcher's residual with space charge (its step tracker checkpointed), and the Jacobian the engine asks for."""
    r = _residual_with_lattice(lat, _SC16)
    x = torch.tensor(x, dtype=torch.float64)
    return r(x).detach(), torch.autograd.functional.jacobian(r, x, vectorize=True)


def test_a_complete_jacobian_is_that_of_the_per_corner_green_function(monkeypatch):
    """Two gradients, two sizes, the checkpointed step tracker, the batched Jacobian: with the shared-vertex Green
    function the residual is the per-corner one to the last bit and the Jacobian to rounding (measured on this
    line: the same bits, in less than half the time), and no per-corner graph is built.  A Green function without
    its derivative would change this Jacobian by 1e-3."""
    from linac_gen.pic.torch import greens as G
    lat, x = _two_knob_line(), [6.0, -5.0]
    corners = []
    plain = G._igf_torch_corners
    monkeypatch.setattr(G, "_igf_torch_corners", lambda *a, **k: (corners.append(1), plain(*a, **k))[1])
    value, jac = _residual_and_jacobian(lat, x)
    assert value.shape == (2,) and jac.shape == (2, 2) and not corners
    used = _per_corner_under_a_gradient(monkeypatch)
    value_c, jac_c = _residual_and_jacobian(lat, x)
    assert used                                              # the comparison did take the per-corner graph
    assert torch.equal(value, value_c)
    assert float(torch.linalg.norm(jac - jac_c) / torch.linalg.norm(jac_c)) < 1e-12
    assert float(torch.linalg.norm(jac_c)) > 1e-3 and bool((jac_c.abs() > 1e-6).all())      # four real derivatives


def test_a_match_converges_alike_with_either_green_function(monkeypatch):
    """The optimisation from a wrong start ends at the same gradient and meets the same tolerance with both
    constructions.  (It shows that the matches agree, not that the Jacobian is right: a least-squares solve also
    converges with a poorer Jacobian.  The Jacobian itself is pinned by the test above.)"""
    def solve():
        lat = _fodo(quad_gradient=_TRUE_GRADIENT, set_size_x_mm=1.0)
        target = float(_residual_with_lattice(lat, _SC16)(torch.tensor([_TRUE_GRADIENT], dtype=torch.float64))[0]) + 1.0
        return match(_fodo(quad_gradient=9.0, set_size_x_mm=target), _bcfg(), algorithm="gradient", space_charge=True,
                     max_iter=60, mp_sc_config=_SC16)

    new = solve()
    used = _per_corner_under_a_gradient(monkeypatch)
    old = solve()
    assert used and new.success and old.success
    assert new.cost < 1e-9 and old.cost < 1e-9
    assert new.x_final[0] == pytest.approx(_TRUE_GRADIENT, abs=3e-3)
    assert new.x_final[0] == pytest.approx(old.x_final[0], abs=1e-9)


# ----------------------------------------------------------------------------------------------------------------------
# the Green function from one octant (green_build="symmetric"): the matcher's own setting from release 1.28.0
# ----------------------------------------------------------------------------------------------------------------------
def _spy_builders(monkeypatch):
    from linac_gen.pic.torch import poisson as P
    built = []
    for name in ("build_integrated_greens_torch", "build_integrated_greens_symmetric_torch"):
        real = getattr(P, name)
        monkeypatch.setattr(P, name, lambda *a, _n=name, _f=real, **k: (built.append(_n), _f(*a, **k))[1])
    return built


def test_the_settings_of_this_file_are_the_matchers_own(monkeypatch):
    """_SC above is "kept in sync" with what match() makes when no settings are handed in: checked here."""
    import dataclasses

    from linac_gen.matching import torch_objective
    seen = []
    real = torch_objective.build_torch_residual_sc

    def spy(*a, sc_cfg, **k):
        seen.append(sc_cfg)
        return real(*a, sc_cfg=sc_cfg, **k)
    monkeypatch.setattr(torch_objective, "build_torch_residual_sc", spy)     # match() imports it when it runs
    match(_fodo(quad_gradient=9.0, set_size_x_mm=1.2), _bcfg(), algorithm="gradient", space_charge=True, max_iter=1)
    assert len(seen) == 1 and dataclasses.asdict(seen[0]) == dataclasses.asdict(_SC)
    assert seen[0].green_build == "symmetric" and seen[0].grid_mode == "adaptive"


def test_the_matchers_own_settings_build_the_mirrored_kernel(monkeypatch):
    """Without mp_sc_config every Green function of a match is built from one octant; settings that are handed in
    keep the build they name (the exact one unless they say otherwise)."""
    built = _spy_builders(monkeypatch)
    match(_fodo(quad_gradient=9.0, set_size_x_mm=1.2), _bcfg(), algorithm="gradient", space_charge=True, max_iter=2)
    assert built and set(built) == {"build_integrated_greens_symmetric_torch"}
    del built[:]
    match(_fodo(quad_gradient=9.0, set_size_x_mm=1.2), _bcfg(), algorithm="gradient", space_charge=True, max_iter=2,
          mp_sc_config=_SC16)
    assert built and set(built) == {"build_integrated_greens_torch"}


def test_the_mirrored_kernel_gives_the_residual_and_the_jacobian_of_the_exact_one(monkeypatch):
    """Two gradients, two sizes, the checkpointed step tracker and the batched Jacobian, on one mesh size."""
    import dataclasses
    built = _spy_builders(monkeypatch)
    lat = _two_knob_line()
    x = torch.tensor([6.0, -5.0], dtype=torch.float64)
    mirrored = _residual_with_lattice(lat, dataclasses.replace(_SC16, green_build="symmetric"))
    exact = _residual_with_lattice(lat, _SC16)
    value = mirrored(x).detach()
    jac = torch.autograd.functional.jacobian(mirrored, x, vectorize=True)
    assert built and set(built) == {"build_integrated_greens_symmetric_torch"}     # every kernel from one octant
    del built[:]
    value_e = exact(x).detach()
    jac_e = torch.autograd.functional.jacobian(exact, x, vectorize=True)
    assert built and set(built) == {"build_integrated_greens_torch"}
    assert float((value - value_e).abs().max()) < 1e-10            # mm
    assert float(torch.linalg.norm(jac - jac_e) / torch.linalg.norm(jac_e)) < 1e-9
    assert torch.equal(mirrored(x.clone().requires_grad_(True)).detach(), value)     # recorded = unrecorded, the same bits
    h = 1e-6
    for j in range(2):
        e = torch.zeros(2, dtype=torch.float64)
        e[j] = h
        with torch.no_grad():
            central = (mirrored(x + e) - mirrored(x - e)) / (2 * h)
        assert torch.allclose(jac[:, j], central, rtol=1e-6, atol=1e-9)

