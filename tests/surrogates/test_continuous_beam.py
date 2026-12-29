"""A continuous beam that a cavity at another frequency bunches, with
surrogate weights standing for that cavity.  At a jump of the clock the native
cavity takes over (``test_frequency_jump``); what the first RF changes in
front of itself (one of its periods, with the charge of one) must neither
bring the weights back in nor differ for a surrogate placed in the lattice."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from linac_gen.core.beam import Beam
from linac_gen.elements.drift import Drift
from linac_gen.surrogates import registry
from linac_gen.tracking.backtrack import backtrack_distribution
from linac_gen.tracking.envelope import EnvelopeSolver
from linac_gen.tracking.tracker import Tracker
from tests.surrogates.accuracy_helpers import W, native, pinned
from tests.surrogates.test_frequency_jump import (  # noqa: F401
    F_NEW,
    F_OLD,
    _cavity,
    _lattice,
    _ref,
    fast_path,
)


def _dc_beam(f, n=200):
    b = Beam(ref=_ref(f, W), n_particles=n, current=0.0)
    rng = np.random.default_rng(5)
    b.particles[:, :4] = rng.normal(size=(n, 4)) * 0.3
    b.particles[:, 4] = rng.uniform(-180.0, 180.0, n)
    b.continuous = True
    return b


def _pinned(el):
    return pinned(el, native(el), w=(W - 0.1, W + 0.5))


@pytest.mark.parametrize("allow", [True, False], ids=["allow_dc_crossing", "straight from the run"])
def test_the_native_cavity_makes_the_first_bunch(fast_path, allow):     # noqa: F811
    """There and back: the weights are never asked, as without the change."""
    el = _cavity(p_flag=1)
    lat = _lattice(Drift("D0", 50.0), el, Drift("D1", 50.0))
    b, created = _dc_beam(F_OLD), _dc_beam(F_NEW)
    before = b.particles.copy()
    registry.clear()
    Tracker(_lattice(Drift("D0", 50.0), _cavity(p_flag=1), Drift("D1", 50.0)), created).run()
    surrogate = _pinned(el)
    registry.register(surrogate)
    asked, real = [], type(surrogate).fitted_matrix
    with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mp.setattr(type(surrogate), "fitted_matrix", lambda self, *a, **k: asked.append(1) or real(self, *a, **k))
        Tracker(lat, b).run()
        assert b.bunch_frequency == F_NEW
        # (but for the lag of the particles at an angle in D0, on another clock)
        np.testing.assert_allclose(b.particles[:, [0, 1, 2, 3, 5]], created.particles[:, [0, 1, 2, 3, 5]], rtol=0, atol=1e-6)
        np.testing.assert_allclose(b.particles[:, 4], created.particles[:, 4], rtol=0, atol=0.01)
        backtrack_distribution(lat, b, _ref(F_OLD, W), allow_dc_crossing=allow)
    assert not asked
    assert b.bunch_frequency == b.ref.frequency == F_OLD
    np.testing.assert_allclose(b.particles, before, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("f", [F_OLD, F_NEW], ids=["another frequency", "the cavity's"])
def test_a_surrogate_placed_in_the_lattice(f):
    """The element the first RF is recognised by is the one behind it."""
    out = []
    for placed in (False, True):
        el = _cavity(p_flag=1)
        lat = _lattice(Drift("D0", 1e-6), _pinned(el) if placed else el, Drift("D1", 50.0))
        b = _dc_beam(f)
        solver = EnvelopeSolver(lat, _ref(f, W), dict(alpha_x=0.0, beta_x=1.0, emit_x=0.2, alpha_y=0.0, beta_y=1.0,
                                                      emit_y=0.2, continuous=True, dc_energy_spread_keV=2.0), current=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Tracker(lat, b).run()
            env = solver.run()
        assert b.bunch_frequency == solver._bunch_freq == F_NEW and not b.continuous
        out.append((np.ptp(b.particles[:, 4]), np.asarray(env.sigma_matrix[-1])))
    assert out[1][0] == pytest.approx(out[0][0], rel=0.05)
    np.testing.assert_allclose(out[1][1], out[0][1], rtol=1e-6, atol=1e-9)
