"""The PyTorch solver's cell-integrated Green's function from one octant
(``green_build="symmetric"``).

The non-negative displacements are evaluated, as in the exact build, and
mirrored: the same kernel within the exact build's own rounding, exactly
even, with the same derivative with respect to the cell widths, and the
same bits with and without a gradient and at any thread count.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from linac_gen.core.config import SpaceChargeConfig  # noqa: E402
from linac_gen.pic.poisson_solver import PoissonSolverFFT  # noqa: E402
from linac_gen.pic.torch import cpu_kernels, greens, poisson, sc_kick  # noqa: E402
from linac_gen.pic.torch.greens import (  # noqa: E402
    build_integrated_greens_symmetric_torch as symmetric,
)
from linac_gen.pic.torch.greens import (  # noqa: E402
    build_integrated_greens_torch as exact,
)
from linac_gen.pic.torch.poisson import TorchPoissonSolverFFT  # noqa: E402
from linac_gen.pic.torch.sc_kick import clear_solver_cache, torch_pic_sc_kick  # noqa: E402
from tests.helpers import kept_thread_setting  # noqa: E402

# Even and odd numbers of nodes, equal and unequal per axis, cubic and
# strongly unequal cell widths; the last two take the pieces on HELIX's
# threads (a vertex plane of 1024 points or more), the others the one call.
SHAPES = [((3, 3, 3), (1.0, 1.0, 1.0)),
          ((5, 4, 3), (1.0, 2.0, 0.5)),
          ((4, 7, 9), (0.3, 0.3, 2.4)),
          ((8, 8, 8), (0.7, 0.7, 0.7)),
          ((16, 16, 16), (0.31, 0.27, 0.9)),
          ((17, 24, 33), (0.5, 0.11, 1.7)),
          ((33, 31, 32), (0.05, 0.9, 0.2)),
          ((32, 32, 32), (0.31, 0.27, 0.9))]
IDS = ["x".join(map(str, n)) for n, _ in SHAPES]
COUNTS = (1, 2, 3, 7, 14)


def _dx(d, grad=False):
    return torch.tensor(d, dtype=torch.float64, requires_grad=grad)


def _bits(t):
    return np.ascontiguousarray(t.detach().numpy()).view(np.uint64)


def _weights(n, seed=3):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand(tuple(2 * v for v in n), dtype=torch.float64, generator=gen) - 0.5


@pytest.fixture(autouse=True)
def _empty_cache():
    clear_solver_cache()
    yield
    clear_solver_cache()


# ---------------------------------------------------------------- the kernel
@pytest.mark.parametrize("n,d", SHAPES, ids=IDS)
def test_the_kernel_is_the_exact_one_within_its_rounding(n, d):
    g, ref = symmetric(n, _dx(d)), exact(n, _dx(d))
    assert g.shape == ref.shape == tuple(2 * v for v in n)
    assert float((g - ref).abs().max()) < 2e-12 * float(ref.abs().max())


@pytest.mark.parametrize("n,d", SHAPES, ids=IDS)
def test_the_cells_of_the_octant_are_those_of_the_exact_build(n, d):
    """Displacements 0 … n-1 of every axis: the same vertices, antiderivative and cell difference, the same bits."""
    nx, ny, nz = n
    g, ref = symmetric(n, _dx(d)), exact(n, _dx(d))
    assert np.array_equal(_bits(g[:nx, :ny, :nz]), _bits(ref[:nx, :ny, :nz]))


@pytest.mark.parametrize("n,d", SHAPES, ids=IDS)
def test_the_kernel_is_exactly_even(n, d):
    """Index m of an axis holds displacement m (m < n) or m - 2n: the cells of +i and -i are one value."""
    g = symmetric(n, _dx(d))
    for axis, size in enumerate(n):
        plus = g.narrow(axis, 1, size - 1)                         # displacements 1 … n-1
        minus = g.narrow(axis, size + 1, size - 1).flip(axis)      # displacements -1 … -(n-1)
        assert torch.equal(plus, minus)
    assert float(g[0, 0, 0]) == float(g.max()) > 0.0               # the peak is the cell at the origin


@pytest.mark.parametrize("n,d", SHAPES, ids=IDS)
def test_the_far_planes_are_the_displacement_n(n, d):
    """Index n is displacement -n, which the octant holds as +n: the exact build's value within rounding."""
    g, ref = symmetric(n, _dx(d)), exact(n, _dx(d))
    peak = float(ref.abs().max())
    for axis, size in enumerate(n):
        assert float((g.select(axis, size) - ref.select(axis, size)).abs().max()) < 2e-12 * peak


@pytest.mark.parametrize("n,d", [SHAPES[1], SHAPES[4], SHAPES[5]], ids=[IDS[1], IDS[4], IDS[5]])
def test_the_standard_solvers_symmetric_build_is_the_same_kernel(n, d):
    """numpy's functions and torch's round differently in the last bit; the mirrored cells are the same cells."""
    low = np.zeros(3)
    high = np.asarray(d) * (np.asarray(n) - 1)
    standard = PoissonSolverFFT(low, high, np.asarray(n), use_gpu="cpu", green_build="symmetric")
    ref = standard._build_integrated_greens_symmetric()
    g = symmetric(n, _dx(d)).numpy()
    assert np.abs(g - ref).max() < 5e-12 * np.abs(ref).max()


def test_float32_and_the_device_argument():
    g = symmetric((6, 5, 4), torch.tensor([1.0, 2.0, 0.5], dtype=torch.float32), dtype=torch.float32, device="cpu")
    assert g.dtype == torch.float32 and g.shape == (12, 10, 8)
    ref = exact((6, 5, 4), torch.tensor([1.0, 2.0, 0.5], dtype=torch.float32), dtype=torch.float32)
    assert torch.allclose(g, ref, rtol=1e-4, atol=1e-4 * float(ref.abs().max()))


# ---------------------------------------------------------------- its derivative with respect to the cell widths
@pytest.mark.parametrize("n,d", SHAPES, ids=IDS)
def test_the_derivative_is_that_of_the_exact_build(n, d):
    """Of a fixed linear functional of the kernel, with respect to all three cell widths."""
    w = _weights(n)
    a, b = _dx(d, grad=True), _dx(d, grad=True)
    mine = torch.autograd.grad((symmetric(n, a) * w).sum(), a)[0]
    ref = torch.autograd.grad((exact(n, b) * w).sum(), b)[0]
    assert torch.isfinite(mine).all()
    assert float((mine - ref).abs().max()) < 1e-9 * float(ref.abs().max())


@pytest.mark.parametrize("n,d", SHAPES[:6], ids=IDS[:6])
def test_the_derivative_agrees_with_central_differences(n, d):
    w = _weights(n)
    a = _dx(d, grad=True)
    mine = torch.autograd.grad((symmetric(n, a) * w).sum(), a)[0]
    for axis in range(3):
        # The step: the difference's rounding grows as 1/h, its truncation as h^2.  Against autograd the difference is
        # off by 1e-8 at 1e-4 of the cell width (the smallest), 1e-6 at 1e-3 and at 1e-6, 4e-5 at 1e-7; with 1e-6 this
        # test sat at half its tolerance on some machines and beyond it on others.
        h = 1e-4 * d[axis]
        up, down = list(d), list(d)
        up[axis] += h
        down[axis] -= h
        central = (float((symmetric(n, _dx(up)) * w).sum()) - float((symmetric(n, _dx(down)) * w).sum())) / (2 * h)
        assert float(mine[axis]) == pytest.approx(central, rel=2e-6, abs=2e-6 * float(mine.abs().max()))


@pytest.mark.parametrize("n,d", [SHAPES[1], SHAPES[4]], ids=[IDS[1], IDS[4]])
def test_forward_mode_gives_the_reverse_mode_derivative(n, d):
    import torch.autograd.forward_ad as fwAD
    w = _weights(n)
    a = _dx(d, grad=True)
    reverse = torch.autograd.grad((symmetric(n, a) * w).sum(), a)[0]
    for axis in range(3):
        tangent = torch.zeros(3, dtype=torch.float64)
        tangent[axis] = 1.0
        with fwAD.dual_level():
            out = (symmetric(n, fwAD.make_dual(_dx(d), tangent)) * w).sum()
            forward = float(fwAD.unpack_dual(out).tangent)
        assert forward == pytest.approx(float(reverse[axis]), rel=1e-9, abs=1e-9 * float(reverse.abs().max()))


def test_a_mirrored_cell_has_its_partners_derivative():
    """The derivative of the kernel itself, cell by cell: even like the kernel."""
    n, d = (5, 4, 3), (1.0, 2.0, 0.5)
    a = _dx(d, grad=True)
    g = symmetric(n, a)
    for axis, size in enumerate(n):
        index = [1, 1, 1]
        index[axis] = size - 1                                      # displacement n-1 …
        partner = list(index)
        partner[axis] = size + 1                                    # … and -(n-1)
        da = torch.autograd.grad(g[tuple(index)], a, retain_graph=True)[0]
        db = torch.autograd.grad(g[tuple(partner)], a, retain_graph=True)[0]
        assert torch.equal(da, db) and float(da.abs().max()) > 0.0


# ---------------------------------------------------------------- the same bits however it is computed
@pytest.mark.parametrize("n,d", SHAPES, ids=IDS)
def test_with_and_without_a_gradient_the_same_bits(n, d):
    """Finite differences use the unrecorded kernel and reverse mode the recorded one."""
    plain = symmetric(n, _dx(d))
    recorded = symmetric(n, _dx(d, grad=True))
    assert recorded.requires_grad and not plain.requires_grad
    assert np.array_equal(_bits(plain), _bits(recorded))


@pytest.mark.parametrize("n,d", SHAPES[4:], ids=IDS[4:])
def test_any_thread_count_gives_the_same_bits(n, d, monkeypatch):
    monkeypatch.setenv(cpu_kernels.ENV, "0")                       # torch's own code, in one call
    ref = symmetric(n, _dx(d))
    monkeypatch.delenv(cpu_kernels.ENV)
    with kept_thread_setting() as threads:
        for count in COUNTS:
            threads.set_threads(count)
            assert np.array_equal(_bits(symmetric(n, _dx(d))), _bits(ref)), count


def test_the_pieces_run_on_helixs_threads_only_without_a_gradient(monkeypatch):
    calls = []
    real = cpu_kernels.parallel

    def spy(fn, count, step, *a, **k):
        calls.append((count, step))
        return real(fn, count, step, *a, **k)
    monkeypatch.setattr(cpu_kernels, "parallel", spy)
    symmetric((32, 32, 32), _dx((0.3, 0.3, 0.3)))
    assert calls == [(34, 16), (33, 16)]                           # the vertex planes, then the cell planes
    del calls[:]
    symmetric((32, 32, 32), _dx((0.3, 0.3, 0.3), grad=True))       # with a gradient: torch's code, one call
    symmetric((8, 8, 8), _dx((0.3, 0.3, 0.3)))                     # small planes: one call
    monkeypatch.setenv(cpu_kernels.ENV, "0")
    symmetric((32, 32, 32), _dx((0.3, 0.3, 0.3)))                  # the kill switch: one call
    assert calls == []


def test_about_seven_times_fewer_evaluations(monkeypatch):
    points = []
    real = greens.torch_antideriv_igf

    def spy(x, y, z):
        points.append(x.shape[0] * y.shape[1] * z.shape[2])
        return real(x, y, z)
    monkeypatch.setattr(greens, "torch_antideriv_igf", spy)
    monkeypatch.setenv(cpu_kernels.ENV, "0")
    symmetric((32, 32, 32), _dx((0.3, 0.3, 0.3)))
    assert points == [34 ** 3]
    del points[:]
    exact((32, 32, 32), _dx((0.3, 0.3, 0.3)))
    assert points == [65 ** 3]


# ---------------------------------------------------------------- the solver
def _solvers(n=(16, 16, 16), kind="igf"):
    low = torch.tensor([-3.0, -3.5, -2.0], dtype=torch.float64)
    high = torch.tensor([3.1, 3.2, 2.4], dtype=torch.float64)
    return (TorchPoissonSolverFFT(low, high, n, green_kind=kind, green_build="exact"),
            TorchPoissonSolverFFT(low, high, n, green_kind=kind, green_build="symmetric"))


def test_the_solver_takes_the_build_it_is_asked_for(monkeypatch):
    built = []
    for name in ("build_integrated_greens_torch", "build_integrated_greens_symmetric_torch",
                 "build_point_greens_torch"):
        real = getattr(poisson, name)
        monkeypatch.setattr(poisson, name, lambda *a, _n=name, _f=real, **k: (built.append(_n), _f(*a, **k))[1])
    one, other = _solvers()
    assert built == ["build_integrated_greens_torch", "build_integrated_greens_symmetric_torch"]
    assert (one.green_build, other.green_build) == ("exact", "symmetric")
    other.update_grid(other.grid_min, other.grid_max * 1.1)        # a refit builds the same kind again
    assert built[-1] == "build_integrated_greens_symmetric_torch"
    assert TorchPoissonSolverFFT(one.grid_min, one.grid_max, (8, 8, 8)).green_build == "exact"   # the default
    del built[:]
    _solvers(kind="point")                                         # the point kernel has one build
    assert built == ["build_point_greens_torch"] * 2


def test_the_fields_are_those_of_the_exact_build_within_rounding():
    one, other = _solvers((16, 12, 20))
    gen = torch.Generator().manual_seed(5)
    rho = torch.rand((16, 12, 20), dtype=torch.float64, generator=gen)
    for a, b in zip(one.solve(rho), other.solve(rho), strict=True):
        assert float((a - b).abs().max()) < 1e-11 * float(a.abs().max())


def test_an_unknown_build_is_refused():
    low, high = torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)
    with pytest.raises(ValueError, match="green_build"):
        TorchPoissonSolverFFT(low, high, (8, 8, 8), green_build="mirrored")


# ---------------------------------------------------------------- the kick follows the configuration
GAMMA = 1.0 + 3.0 / 938.27208816
BETA = float(np.sqrt(1.0 - 1.0 / GAMMA ** 2))
KIN = dict(ds_mm=20.0, gamma=GAMMA, beta=BETA, mass_mev=938.27208816, wavelength_mm=851.2, macro_charge=2.0e-14)


def _cfg(build=None, **more):
    return SpaceChargeConfig(nx=16, ny=16, nz=16, grid_extent=4.0, use_gpu="cpu", grid_mode="adaptive",
                             **({} if build is None else {"green_build": build}), **more)


def _bunch(n=400, seed=3):
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.normal(size=(n, 6)) * [1.0, 0.1, 1.3, 0.1, 6.0, 0.01], dtype=torch.float64)


def _spy_builders(monkeypatch):
    built = []
    for name in ("build_integrated_greens_torch", "build_integrated_greens_symmetric_torch"):
        real = getattr(poisson, name)
        monkeypatch.setattr(poisson, name, lambda *a, _n=name, _f=real, **k: (built.append(_n), _f(*a, **k))[1])
    return built


@pytest.mark.parametrize("kernel", ["cic", "tsc"])
def test_the_kick_is_the_exact_builds_within_rounding(kernel):
    p = _bunch()
    one = torch_pic_sc_kick(p, _cfg("exact", kernel=kernel), **KIN)
    other = torch_pic_sc_kick(p, _cfg("symmetric", kernel=kernel), **KIN)
    kick = (one - p).abs().max()
    assert float(kick) > 0.0
    assert float((one - other).abs().max()) < 1e-10 * float(kick)


def test_the_kick_builds_what_the_configuration_names(monkeypatch):
    import types
    built = _spy_builders(monkeypatch)
    p = _bunch()
    for cfg, want in ((_cfg("symmetric"), "build_integrated_greens_symmetric_torch"),
                      (_cfg("exact"), "build_integrated_greens_torch"),
                      (_cfg(), "build_integrated_greens_torch"),                    # the class default
                      (types.SimpleNamespace(nx=16, ny=16, nz=16, grid_extent=4.0, kernel="cic", green_kind="igf"),
                       "build_integrated_greens_torch"),                            # an object without the setting
                      (types.SimpleNamespace(nx=16, ny=16, nz=16, grid_extent=4.0, kernel="cic", green_kind="igf",
                                             green_build=None), "build_integrated_greens_torch")):
        clear_solver_cache()
        del built[:]
        torch_pic_sc_kick(p, cfg, **KIN)
        assert built == [want]


def test_the_exact_kick_is_what_it_was_whatever_ran_before():
    """One mesh, both builds: the cache keeps them apart."""
    p = _bunch()
    alone = torch_pic_sc_kick(p, _cfg("exact"), **KIN)
    clear_solver_cache()
    mirrored = torch_pic_sc_kick(p, _cfg("symmetric"), **KIN)
    after = torch_pic_sc_kick(p, _cfg("exact"), **KIN)             # the same mesh, the other build in the cache
    again = torch_pic_sc_kick(p, _cfg("symmetric"), **KIN)
    assert np.array_equal(_bits(after), _bits(alone))
    assert np.array_equal(_bits(again), _bits(mirrored))
    assert len(sc_kick._SOLVER_CACHE) == 2
    assert sorted(solver.green_build for solver, _ in sc_kick._SOLVER_CACHE.values()) == ["exact", "symmetric"]


def test_a_built_solver_is_reused_for_its_own_build_only(monkeypatch):
    built = _spy_builders(monkeypatch)
    p = _bunch()
    for build in ("symmetric", "symmetric", "exact", "exact", "symmetric"):
        torch_pic_sc_kick(p, _cfg(build), **KIN)
    assert built == ["build_integrated_greens_symmetric_torch", "build_integrated_greens_torch"]


def test_the_kick_with_a_gradient_is_the_kick_without(monkeypatch):
    p = _bunch()
    plain = torch_pic_sc_kick(p, _cfg("symmetric"), **KIN)
    recorded = torch_pic_sc_kick(p.clone().requires_grad_(True), _cfg("symmetric"), **KIN)
    assert recorded.requires_grad
    assert np.array_equal(_bits(plain), _bits(recorded))


def test_the_kicks_derivative_is_that_of_the_exact_build():
    def derivative(build):
        p = _bunch().requires_grad_(True)
        out = torch_pic_sc_kick(p, _cfg(build), **KIN)
        return torch.autograd.grad(out[:, 1].pow(2).sum() + out[:, 5].pow(2).sum(), p)[0]
    one, other = derivative("exact"), derivative("symmetric")
    assert float((one - other).abs().max()) < 1e-9 * float(one.abs().max())


def test_the_standard_solver_with_the_same_setting_gives_the_same_kick():
    """One configuration, one build in both solvers (up to 1.27.0 the PyTorch solver built "exact" whatever it said)."""
    import copy

    from linac_gen.core.beam import Beam
    from linac_gen.core.particle import PROTON
    from linac_gen.core.reference import ReferenceParticle
    from linac_gen.pic.pic_solver import PicSolver
    from linac_gen.pic.torch.solver import TorchPicSolver
    beam = Beam(ref=ReferenceParticle(species=PROTON, w_kin=3.0, frequency=352.21), n_particles=300, current=10.0)
    beam.particles[:] = _bunch(300).numpy()
    for build in ("exact", "symmetric"):
        standard, mine = copy.deepcopy(beam), copy.deepcopy(beam)
        PicSolver(_cfg(build)).kick(standard, ds=50.0)
        TorchPicSolver(_cfg(build)).kick(mine, ds=50.0)
        kick = np.abs(standard.particles - beam.particles).max()
        assert np.abs(mine.particles - standard.particles).max() < 1e-9 * kick, build


def test_the_kernel_on_a_64_cube():
    """The size of the finer model; the rounding of the far cells grows with the grid (2.6e-12 at 96 cube)."""
    n, d = (64, 64, 64), (0.2, 0.25, 0.4)
    g, ref = symmetric(n, _dx(d)), exact(n, _dx(d))
    assert float((g - ref).abs().max()) < 5e-12 * float(ref.abs().max())
    assert np.array_equal(_bits(g[:64, :64, :64]), _bits(ref[:64, :64, :64]))
    assert np.array_equal(_bits(g), _bits(symmetric(n, _dx(d, grad=True))))


def test_the_trackers_torch_engine_builds_what_its_settings_name(monkeypatch):
    """TorchPicSolver, the PyTorch solver inside the multiparticle tracker: each build when it is named, the
    mirrored one with the engine's own method, the exact one for settings that name neither a method nor a build."""
    import copy
    import warnings

    from linac_gen.core.beam import Beam
    from linac_gen.core.particle import PROTON
    from linac_gen.core.reference import ReferenceParticle
    from linac_gen.pic.torch.solver import TorchPicSolver
    built = _spy_builders(monkeypatch)
    beam = Beam(ref=ReferenceParticle(species=PROTON, w_kin=3.0, frequency=352.21), n_particles=300, current=10.0)
    beam.particles[:] = _bunch(300).numpy()
    mirrored, every_vertex = "build_integrated_greens_symmetric_torch", "build_integrated_greens_torch"
    cases = ((_cfg("symmetric", sc_backend="torch"), mirrored),
             (_cfg("exact", sc_backend="torch"), every_vertex),
             (SpaceChargeConfig(method="differentiable_pic", nx=16, ny=16, nz=16, use_gpu="cpu"), mirrored),
             (SpaceChargeConfig(method="differentiable_pic", nx=16, ny=16, nz=16, use_gpu="cpu", green_build="exact"),
              every_vertex),
             (SpaceChargeConfig(nx=16, ny=16, nz=16, use_gpu="cpu", sc_backend="torch", grid_mode="adaptive"),
              every_vertex))
    for cfg, want in cases:
        clear_solver_cache()
        del built[:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            TorchPicSolver(cfg).kick(copy.deepcopy(beam), ds=50.0)
        assert built == [want], (cfg.method, cfg.green_build)


# ---------------------------------------------------------------- larger meshes, other modes (review of 2026-12-31)
@pytest.mark.parametrize("n,d", [((48, 48, 48), (0.31, 0.27, 0.9)), ((40, 41, 57), (0.5, 0.11, 1.7)),
                                 ((64, 40, 48), (0.05, 0.9, 0.2))], ids=["48x48x48", "40x41x57", "64x40x48"])
def test_the_kernel_on_meshes_of_the_methods_size_and_larger(n, d):
    """The method's own mesh is 48 cube: four and five pieces of 16 planes, mirror indices beyond 33."""
    nx, ny, nz = n
    g, ref = symmetric(n, _dx(d)), exact(n, _dx(d))
    assert float((g - ref).abs().max()) < 5e-12 * float(ref.abs().max())
    assert np.array_equal(_bits(g[:nx, :ny, :nz]), _bits(ref[:nx, :ny, :nz]))
    for axis, size in enumerate(n):
        assert torch.equal(g.narrow(axis, 1, size - 1), g.narrow(axis, size + 1, size - 1).flip(axis))
        assert float((g.select(axis, size) - ref.select(axis, size)).abs().max()) < 5e-12 * float(ref.abs().max())
    assert np.array_equal(_bits(g), _bits(symmetric(n, _dx(d, grad=True))))   # pieces = one call, the same bits


@pytest.mark.parametrize("n,d", [SHAPES[1], SHAPES[5], ((48, 48, 48), (0.31, 0.27, 0.9))], ids=[IDS[1], IDS[5], "48x48x48"])
def test_inference_mode_gives_the_same_bits(n, d):
    ref = symmetric(n, _dx(d))
    with torch.inference_mode():
        g = symmetric(n, torch.tensor(d, dtype=torch.float64))
        assert np.array_equal(np.ascontiguousarray(g.numpy()).view(np.uint64), _bits(ref))


@pytest.mark.parametrize("n,d", [SHAPES[1], SHAPES[4]], ids=[IDS[1], IDS[4]])
def test_forward_mode_and_vmap_build_the_mirrored_kernel(n, d, monkeypatch):
    """Under a dual tensor or a torch.func transform the kernel is the mirrored one too: the same bits, exactly even."""
    import torch.autograd.forward_ad as fwAD
    points = []
    real = greens.torch_antideriv_igf

    def spy(x, y, z):
        points.append(x.shape[-3] * y.shape[-2] * z.shape[-1])
        return real(x, y, z)
    monkeypatch.setattr(greens, "torch_antideriv_igf", spy)
    ref = symmetric(n, _dx(d))
    octant = (n[0] + 2) * (n[1] + 2) * (n[2] + 2)
    del points[:]
    with fwAD.dual_level():
        dual = symmetric(n, fwAD.make_dual(_dx(d), torch.ones(3, dtype=torch.float64)))
        primal = fwAD.unpack_dual(dual).primal
        assert np.array_equal(_bits(primal), _bits(ref))
    assert points == [octant]
    del points[:]
    widths = torch.stack([_dx(d), _dx(d) * 1.5])
    both = torch.func.vmap(lambda w: symmetric(n, w))(widths)
    assert points == [octant]                                       # one octant for the batch, not the full grid
    assert torch.allclose(both[0], ref, rtol=1e-13, atol=0.0)
    for axis, size in enumerate(n):
        assert torch.equal(both[1].narrow(axis, 1, size - 1), both[1].narrow(axis, size + 1, size - 1).flip(axis))


def test_the_methods_own_kick_at_48_cube_is_the_exact_builds(monkeypatch):
    """SpaceChargeConfig(method="differentiable_pic"): 48 cube, +-6 rms, mirrored."""
    built = _spy_builders(monkeypatch)
    own = SpaceChargeConfig(method="differentiable_pic", use_gpu="cpu")
    assert (own.nx, own.green_build) == (48, "symmetric")
    p = _bunch(2000)
    mirrored = torch_pic_sc_kick(p, own, **KIN)
    assert built == ["build_integrated_greens_symmetric_torch"]
    import dataclasses
    one = torch_pic_sc_kick(p, dataclasses.replace(own, green_build="exact"), **KIN)
    kick = (one - p).abs().max()
    assert float((one - mirrored).abs().max()) < 1e-10 * float(kick)


def test_a_kick_under_forward_mode_builds_the_mirrored_kernel(monkeypatch):
    built = _spy_builders(monkeypatch)
    p = _bunch(200)

    def out(scale):
        return torch_pic_sc_kick(p * scale, _cfg("symmetric"), **KIN)[:, 1].pow(2).sum()
    value, tangent = torch.func.jvp(out, (torch.ones((), dtype=torch.float64),), (torch.ones((), dtype=torch.float64),))
    assert built == ["build_integrated_greens_symmetric_torch"]
    s = torch.ones((), dtype=torch.float64, requires_grad=True)
    reverse = torch.autograd.grad(out(s), s)[0]
    assert float(tangent) == pytest.approx(float(reverse), rel=1e-9)


def test_the_point_kernel_has_one_cache_entry_whatever_the_build():
    p = _bunch()
    a = torch_pic_sc_kick(p, _cfg("exact", green_kind="point"), **KIN)
    b = torch_pic_sc_kick(p, _cfg("symmetric", green_kind="point"), **KIN)
    assert np.array_equal(_bits(a), _bits(b))
    assert len(sc_kick._SOLVER_CACHE) == 1
