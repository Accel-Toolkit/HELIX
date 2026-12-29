"""A bunch train of a beam that is injected continuous at another frequency
than the cavity's: the driver states the bunch rate, so the first RF does not
set it.  The charge per bunch is I / (train rate) in both modes."""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from linac_gen.core.config import BeamConfig
from linac_gen.core.lattice import Lattice
from linac_gen.elements.drift import Drift
from linac_gen.elements.lattice_commands import Freq
from linac_gen.elements.rf_gap import RFGap
from linac_gen.train import PulsePattern, TrainConfig, TrainPhysics
from linac_gen.train.driver import run_train

F0, UP, R_OVER_Q, I_MA = 162.5, 325.0, 200.0, 5.0


@pytest.mark.parametrize("f_train", [F0, UP], ids=["the beam's frequency", "the cavity's"])
@pytest.mark.parametrize("card", [True, False], ids=["FREQ card", "no card"])
@pytest.mark.parametrize("mode", ["mp", "fast"])
def test_the_beam_loading_of_a_continuous_beam(tmp_path, mode, card, f_train):
    lat = Lattice()
    for e in (Drift("D0", 50.0, aperture=500.0), *([Freq("CARD", UP)] if card else []),
              RFGap("CAV1", voltage=0.02, phase=-90.0, frequency=UP, ttf=1.0, aperture=500.0),
              Drift("D1", 50.0, aperture=500.0)):
        lat.add(e)
    sidecar = tmp_path / "cav.json"
    sidecar.write_text(json.dumps({"CAV*": dict(r_over_q=R_OVER_Q, q_loaded=5.0e6, phi_s_deg=-90.0, v_design_MV=0.02)}))
    beam = BeamConfig(species="proton", energy=0.5, frequency=F0, current=I_MA, n_particles=200, distribution="waterbag",
                      emit_nx=0.25, alpha_x=0.0, beta_x=0.4, emit_ny=0.25, alpha_y=0.0, beta_y=0.4, emit_z=0.0,
                      continuous=True)
    train = TrainConfig(bunch_frequency_MHz=f_train, pattern=PulsePattern.uniform(4), mode=mode,
                        physics=TrainPhysics(beam_loading=True), cavity_params=str(sidecar))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_train(lat, beam, train, sc_config=None)
    if mode == "mp":
        v = [abs(x) for _key, x in sorted(r.v_beam_loading.items())]
    else:
        v = np.abs(r.fast.cavities[0].v_beam_MV)
    charge = I_MA * 1e-3 / (f_train * 1e6)
    one = 2 * math.pi * UP * 1e6 * R_OVER_Q * charge / 2 * 1e-6
    np.testing.assert_allclose(v, one * np.arange(1, 5), rtol=1e-3)
