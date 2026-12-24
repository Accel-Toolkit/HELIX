"""The monitor noise of an orbit correction has a random stream of its own.

An integer ``noise_seed`` used to be the generator's entropy as given.  ``ErrorStudy`` draws the element errors of
seed ``s`` from ``default_rng((s, 0))``, and numpy gives the same numbers for ``(s, 0)`` and ``s``: the monitor
noise repeated the element errors' draws.  An integer seed now selects a tagged stream.
"""
import numpy as np
import pytest

from linac_gen.core.beam import Beam
from linac_gen.core.lattice import Lattice
from linac_gen.core.particle import PROTON
from linac_gen.core.reference import ReferenceParticle
from linac_gen.elements.drift import Drift
from linac_gen.elements.marker import Marker
from linac_gen.elements.steerer import Steerer
from linac_gen.errors.correction import apply_correction


def _line():
    lat = Lattice()
    lat.add(Drift("D0", 100.0))
    lat.add(Steerer("STEER_1", bx_l=0.0, by_l=0.0))
    lat.add(Drift("D1", 200.0))
    lat.add(Marker("BPM_1"))
    lat.add(Drift("D2", 100.0))
    return lat


def _factory(n=200):
    """A beam without random numbers, so that the correction's generator is the only one made."""
    def make():
        ref = ReferenceParticle(species=PROTON, w_kin=3.0, frequency=352.21)
        beam = Beam(ref=ref, n_particles=n, current=0.0)
        beam.particles[:, 0] = 1.0 + np.linspace(-1.0, 1.0, n)
        beam.particles[:, 2] = -1.0 + np.linspace(-1.0, 1.0, n)
        return beam
    return make


def _entropies(monkeypatch, **kw):
    """Every entropy a correction call hands to numpy's generator factory."""
    seen, real = [], np.random.default_rng

    def spy(*a, **k):
        seen.append(a[0] if a else k.get("seed"))
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(np.random, "default_rng", spy)
        apply_correction(_line(), _factory(), bpm_noise=0.05, **kw)
    return seen


def _first(entropy, n=16):
    return np.random.default_rng(entropy).normal(size=n)


def test_the_old_coincidence_this_guards_against():
    """numpy pads entropy with zeros: (s, 0) and s are one stream.  This is why a bare seed must not be used."""
    for s in (0, 7, 12345):
        assert np.array_equal(_first((s, 0)), _first(s))


@pytest.mark.parametrize("seed", [0, 7, 12345, np.int64(7), np.int32(12345)])
def test_an_integer_seed_selects_the_tagged_noise_stream(monkeypatch, seed):
    from linac_gen.errors.error_model import _BPM_NOISE_STREAM, stream_entropy
    seen = _entropies(monkeypatch, noise_seed=seed)
    assert seen == [stream_entropy(int(seed), _BPM_NOISE_STREAM)]


def test_python_and_numpy_integers_give_one_stream(monkeypatch):
    assert _entropies(monkeypatch, noise_seed=7) == _entropies(monkeypatch, noise_seed=np.int64(7))


def test_a_tuple_is_used_as_given_and_none_stays_fresh(monkeypatch):
    assert _entropies(monkeypatch, noise_seed=(7,)) == [(7,)]
    assert _entropies(monkeypatch, noise_seed=(3, 0, 9)) == [(3, 0, 9)]
    assert _entropies(monkeypatch, noise_seed=None) == [None]


def test_the_default_seed_still_reproduces():
    a, b = _line(), _line()
    apply_correction(a, _factory(), bpm_noise=0.05)
    apply_correction(b, _factory(), bpm_noise=0.05)
    assert a.elements[1].by_l == b.elements[1].by_l and a.elements[1].by_l != 0.0


def test_noise_streams_are_disjoint_from_every_other_stream_of_a_study():
    """For seeds 0..1999: the noise stream of seed s differs from the element stream, the beam-error stream, the
    beam sampling and the phase-error stream of EVERY seed in the range (not only of s itself)."""
    from linac_gen.errors.error_model import _BPM_NOISE_STREAM, _PHASE_ERROR_STREAM, stream_entropy
    n = 2000
    head = lambda e: tuple(np.random.default_rng(e).integers(0, 2**63 - 1, size=2).tolist())   # noqa: E731
    noise = {head(stream_entropy(s, _BPM_NOISE_STREAM)) for s in range(n)}
    assert len(noise) == n
    others = set()
    for s in range(n):
        others.add(head((s, 0)))                    # element errors
        others.add(head((s, 2)))                    # beam errors
        others.add(head(s + 1000))                  # the particles of the tracked beam
        others.add(head(s))                         # a bare integer (the old noise stream)
        others.add(head(stream_entropy(s, _PHASE_ERROR_STREAM, 0, 0)))
    assert not (noise & others)


def test_the_reserved_key_is_its_own():
    from linac_gen.errors import error_model as em
    assert em._BPM_NOISE_STREAM != em._PHASE_ERROR_STREAM
    noise, phase = em.stream_entropy(5, em._BPM_NOISE_STREAM), em.stream_entropy(5, em._PHASE_ERROR_STREAM)
    assert noise != phase and not np.array_equal(_first(noise), _first(phase))        # the streams, not only the keys
    # the keyed stream of a study with its own key is another stream again (a trailing zero counts)
    assert not np.array_equal(_first(noise), _first(em.stream_entropy(5, em._BPM_NOISE_STREAM, 0)))


def test_the_helpers_own_fallback_is_the_tagged_stream_too(monkeypatch):
    """Called without a generator, the two solvers make their own: seed 0's tagged stream, not numpy's stream
    0 (which is an error study's element stream of seed 0)."""
    from linac_gen.errors import correction as corr
    from linac_gen.errors.error_model import _BPM_NOISE_STREAM, stream_entropy
    from linac_gen.tracking.tracker import Tracker
    for solver in (corr._one_to_one, corr._svd_correction):
        lat = _line()
        make = _factory()
        beam = make()
        Tracker(lat, beam).run()
        seen, real = [], np.random.default_rng

        def spy(*a, _seen=seen, _real=real, **k):
            _seen.append(a[0] if a else k.get("seed"))
            return _real(*a, **k)

        with monkeypatch.context() as m:
            m.setattr(np.random, "default_rng", spy)
            solver(lat, lambda _l=lat, _m=make: Tracker(_l, _m()).run(), [lat.elements[1]], [lat.elements[3]],
                   beam.ref.brho, bpm_noise=0.05)
        assert seen == [stream_entropy(0, _BPM_NOISE_STREAM)]
        assert lat.elements[1].by_l != 0.0


# ---------------------------------------------------------------------------
# through the callers that pass the seed on: an error study, a reliability draw
# ---------------------------------------------------------------------------
def _study_line():
    from linac_gen.elements.lattice_commands import AdjustSteerer
    from linac_gen.elements.quadrupole import Quadrupole
    lat = Lattice()
    for n in (1, 2):
        lat.add(Drift(f"DA{n}", 100.0))
        lat.add(Quadrupole(f"QF_{n}", length=100.0, gradient=8.0, aperture=20.0, n_steps=2))
        lat.add(Drift(f"DB{n}", 50.0))
        lat.add(AdjustSteerer(f"ADJ_{n}", diag_n=n, vmax=0.05, first_step=1e-4))
        lat.add(Steerer(f"STEER_{n}", bx_l=0.0, by_l=0.0))
        lat.add(Drift(f"DC{n}", 50.0))
        lat.add(Marker(f"BPM_{n}", is_bpm=True))
        lat.add(Drift(f"DD{n}", 50.0))
    return lat


def _study_entropies(monkeypatch, **study_kw):
    from linac_gen.core.config import BeamConfig
    from linac_gen.errors.error_model import ErrorStudy
    cfg = BeamConfig(species="proton", energy=5.0, frequency=352.21, current=0.0, n_particles=200,
                     distribution="gaussian", cutoff=4.0, emit_nx=0.05, emit_ny=0.05, emit_z=0.10,
                     alpha_x=0.0, beta_x=2.0, alpha_y=0.0, beta_y=2.0, alpha_z=0.0, beta_z=1.0)
    study = ErrorStudy(_study_line(), cfg, n_seeds=2, base_seed=40, **study_kw)
    study.add_error("QF_*", "dx", "gaussian", sigma=0.1)
    study.enable_correction(method="one_to_one", n_iter=1, bpm_noise=0.05)
    seen, real = [], np.random.default_rng

    def spy(*a, **k):
        seen.append(a[0] if a else k.get("seed"))
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(np.random, "default_rng", spy)
        study.run()
    return seen


def test_an_error_study_gives_each_seed_its_noise_stream(monkeypatch):
    from linac_gen.errors.error_model import _BPM_NOISE_STREAM, stream_entropy
    seen = _study_entropies(monkeypatch)
    for seed in (40, 41):
        assert stream_entropy(seed, _BPM_NOISE_STREAM) in seen     # the noise
        assert (seed, 0) in seen                                  # the element errors, as always
        assert seed not in seen                                   # no bare seed: that is (seed, 0) again


@pytest.mark.parametrize("key", [3, (5, 0), (0, 0)])
def test_the_noise_follows_a_study_s_own_stream_key(monkeypatch, key):
    from linac_gen.errors.error_model import _BPM_NOISE_STREAM, stream_entropy
    seen = _study_entropies(monkeypatch, rng_stream=key)
    k = key if isinstance(key, tuple) else (key,)
    for seed in (40, 41):
        assert stream_entropy(seed, _BPM_NOISE_STREAM, *k) in seen
        assert stream_entropy(seed, _BPM_NOISE_STREAM) not in seen
        assert seed not in seen
    assert len({stream_entropy(40, _BPM_NOISE_STREAM, *k), stream_entropy(40, _BPM_NOISE_STREAM)}) == 2


@pytest.mark.parametrize("pairing", ["cards", "auto"])
def test_a_reliability_draw_gives_its_seed_the_noise_stream(monkeypatch, tmp_path, pairing):
    import shutil
    from dataclasses import asdict
    from pathlib import Path

    from linac_gen.errors.error_model import _BPM_NOISE_STREAM, stream_entropy
    from linac_gen.io.project import load_project
    from linac_gen.reliability.errors import draw_seed
    demo = Path(__file__).resolve().parents[2] / "examples" / "reliability_demo"
    for name in ("reliability_demo.dat", "reliability_demo.lgproj"):
        shutil.copy2(demo / name, tmp_path / name)
    inp = tmp_path / "reliability_demo.lgproj"
    budget = {"element": [{"pattern": "SOL_*", "parameter": "dx", "sigma": 0.2, "kind": "Solenoid"}], "beam": []}
    corr = {"enabled": True, "method": None, "n_iter": 1, "tol_mm": 1e-3, "bpm_noise": 0.05,
            "reading_backend": "envelope", "pairing": pairing}
    seen, real = [], np.random.default_rng

    def spy(*a, **k):
        seen.append(a[0] if a else k.get("seed"))
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(np.random, "default_rng", spy)
        out = draw_seed({"lattice_path": str(inp), "beam_config": asdict(load_project(inp).beam), "budget": budget,
                         "seed": 3, "base_seed": 0, "correction": corr})
    assert out["error"] is None and out["correction"]["method"] != "none"
    assert stream_entropy(3, _BPM_NOISE_STREAM) in seen and 3 not in seen
