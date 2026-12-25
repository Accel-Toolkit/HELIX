#!/usr/bin/env python3
"""make_step_tracker_reference.py TREE OUT.npz: freeze the differentiable step tracker's results on a release.

TREE is a source tree of the release whose results are frozen: release 1.26.0 (commit b6be0696), where the step
tracker pushed every particle with the reference particle's matrices whatever the per-particle setting said.
``test_torch_step_tracker_own_momentum.py`` asks later releases for the same numbers with the per-particle push switched
off: the same bits where torch and the machine are those recorded here (the derivatives through space charge to
rounding, since release 1.26.2), to rounding elsewhere.
The lines are those of ``tests/tracking/step_tracker_cases.py`` (taken from the folder this script is in, since the
release does not have that file): each without and with space charge, and where a line has a tunable magnet also with
its design value handed in as a tensor, with the derivative of a scalar of the exit beam with respect to it.
"""
import importlib.util
import os
import platform
import sys

TREE, OUT = os.path.realpath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in (type(f).__module__ + type(f).__name__).lower()]
sys.dont_write_bytecode = True
sys.path.insert(0, TREE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import linac_gen  # noqa: E402
from linac_gen.tracking.torch_step_tracker import track_beam_torch_stepwise  # noqa: E402

assert os.path.realpath(linac_gen.__file__).startswith(TREE + os.sep), linac_gen.__file__
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("step_tracker_cases", os.path.join(here, os.pardir, "step_tracker_cases.py"))
cases = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cases)

ATTR = {"Quadrupole": "gradient", "Solenoid": "field", "Dipole": "angle"}
out = {}
for name, make in cases.CASES.items():
    for sc in (False, True):
        for knob in ((False, True) if name in cases.KNOBS else (False,)):
            lat = make()
            beam = cases.bunch()
            x0 = beam.particles.copy()
            overrides, knobs = None, []
            if knob:
                overrides = {}
                for el in lat.elements:
                    if el.name in cases.KNOBS[name]:
                        t = torch.tensor(float(getattr(el, ATTR[type(el).__name__])), dtype=torch.float64, requires_grad=True)
                        overrides[id(el)] = t
                        knobs.append(t)
            got = track_beam_torch_stepwise(lat, cases.ref(), x0, overrides=overrides,
                                            sc_cfg=cases.SC if sc else None,
                                            macro_charge=cases.macro_charge(beam) if sc else None)
            key = f"{name}__{'sc' if sc else 'nosc'}__{'knob' if knob else 'plain'}"
            out[key] = got.detach().numpy()
            if knob:
                grads = torch.autograd.grad((got * got).sum(), knobs)
                out[key + "__grad"] = np.array([float(g) for g in grads])
# the libraries that made the numbers: the space-charge kick goes through torch's FFT, whose rounding belongs to the
# torch build, so only the same torch on the same kind of machine can be asked for the same bits
np.savez_compressed(OUT, release=np.array(linac_gen.__version__), torch=np.array(torch.__version__),
                    machine=np.array(f"{platform.system()} {platform.machine()}"), **out)
print(f"HELIX {linac_gen.__version__} from {TREE}: {len(out)} arrays -> {OUT}")
