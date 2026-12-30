"""The public example's line (examples/superposed_groups: three groups of superposed, made-up field maps) and networks
trained for it in a few seconds, for the tests of the networks of groups (surrogates.groups)."""
from __future__ import annotations

import copy
import functools
import tempfile
from pathlib import Path

import numpy as np

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "superposed_groups"
#: the groups' places in the line: three quadrupoles and a corrector; a buncher and three quadrupoles; three quadrupoles
CORRECTOR, BUNCHER, PLAIN = 2, 5, 7
#: a training of about five seconds a group: rms sizes behind it within two tenths of a per cent
QUICK = {"samples": 200, "test_samples": 30, "epochs": 300}


def load(n: int = 1500, **beam_changes):
    """``(lattice, beam config, space charge)`` of the example with ``n`` particles, a coarse mesh and its own steps."""
    from linac_gen.cli import common
    lattice, beam, project = common.load_input(str(EXAMPLE / "line.lgproj"))
    lattice.step_config = common.make_step_config(project, {})
    beam.n_particles = n
    for name, value in beam_changes.items():
        setattr(beam, name, value)
    return lattice, beam, common.make_sc_config(beam, project, {"nx": 16})


@functools.lru_cache(maxsize=1)
def make_maps():
    """The module that wrote the example's maps."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_maps", EXAMPLE / "make_maps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def corrector(name: str, start: float = -80.0, end: float = 80.0, *, parts=((0.0, 60.0, 1.0),), edge: float = 20.0,
              turn: bool = False, kb: float = 0.0):
    """A corrector's map as a deck has it, from ``start`` to ``end`` (mm): 1 mT over the magnets ``parts``, ``(middle,
    length, part of the field)``; ``turn``: horizontal field, so it bends vertically."""
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.io.field_map_data import FieldChannel, FieldMapData
    from linac_gen.io.tracewin_geom import Channel
    x, z = np.linspace(-15.0, 15.0, 7), np.linspace(start, end, round((end - start) / 2.5) + 1)
    X, Y, Z = np.meshgrid(x, x, z, indexing="ij")
    bx, by, bz = sum(1e-3 * part * np.array(make_maps().multipole(X, Y, Z - middle, 1, length, edge))
                     for middle, length, part in parts)
    if turn:                                                             # (the field over y, x is the one over x, y)
        bx, by, bz = (np.swapaxes(b, 0, 1) for b in (by, bx, bz))
    data = FieldMapData(z=z - z[0], channels={Channel.STAT_B: FieldChannel(geometry=7, x=x, y=x, z=z - z[0], Fx=bx, Fy=by,
                                                                           Fz=bz)})
    return FieldMap3D(name, end - start, data, ke=0.0, kb=kb, aperture=15.0, n_steps=len(z) - 1)


def places(lattice, beam) -> list:
    from linac_gen.cli import common
    from linac_gen.surrogates.group_training import places_of
    return places_of(lattice, common.build_ref(beam))


@functools.lru_cache(maxsize=1)
def _trained() -> dict:
    from linac_gen.surrogates.group_training import GroupTraining
    lattice, beam, _sc = load()
    root, out = Path(tempfile.mkdtemp(prefix="helix-test-groups-")), {}
    for place in places(lattice, beam):
        training = GroupTraining(place, **QUICK)
        training.data()
        net = training.fit()
        training.test(net, beams=8, particles=300)
        out[place.index] = net.save(root / place.stem())
    return out


def network(index: int):
    """The network of the example's element ``index``, read from its folder."""
    from linac_gen.surrogates.groups import load_network
    return load_network(_trained()[index])


def perfect(place, **ranges):
    """A network of the group at ``place`` without an error of its own: whatever it is asked, it answers with the numbers
    the training would have there (``GroupTraining.numbers``)."""
    from linac_gen.surrogates.group_training import GroupTraining, Ranges
    training = GroupTraining(place, Ranges(**ranges), samples=12, test_samples=0, epochs=1)
    training.data()
    net = training.fit()
    n, rf = len(training.settings), len(training.cavities)

    def ask(inputs):
        """(``groups.features`` the other way round)"""
        cos, sin = inputs[:, 1:1 + 2 * rf:2], inputs[:, 2:1 + 2 * rf:2]
        phase = np.degrees(np.arctan2(sin, cos))
        x = np.zeros((len(inputs), 2 + n + max(0, rf - 1)))
        x[:, 1] = inputs[:, 0] * training.energy_range
        x[:, 2:2 + rf] = np.hypot(cos, sin)
        x[:, 2 + rf:2 + n] = inputs[:, 1 + 2 * rf:]
        if rf:
            x[:, 0], x[:, 2 + n:] = phase[:, 0], phase[:, 1:] - phase[:, :1]
        return training.numbers(x)

    net.ask, net.meta["test"] = ask, {"errors": {}}
    return net


def said_of(recorder, name: str) -> dict:
    """What the results ``recorder`` say of the group ``name`` (``recorder.group_networks``)."""
    (found,) = [q for q in recorder.group_networks if q["element"] == name]
    return found


def use(lattice, *indices) -> list:
    """Register the networks of the elements ``indices`` (default: all three groups)."""
    from linac_gen.surrogates import registry
    out = []
    for i in indices or (CORRECTOR, BUNCHER, PLAIN):
        out.append(network(i))
        registry.register_group(out[-1], lattice.elements[i].name)
    return out


def run(lattice, beam, sc, *, seed: int = 11, start=None, **options):
    """``(recorder, beam)`` of a multiparticle run of a copy of ``lattice``; ``start``: its particles, (N, 6)."""
    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import create_beam
    b = create_beam(beam, seed=seed)
    if start is not None:
        b.particles[:] = start
    recorder = Simulation(copy.deepcopy(lattice), b, space_charge=sc, **options).run()
    return recorder, b


def same_particles(a, b):
    """The particles of two beams that are in both of them at the end."""
    both = ~a.lost & ~b.lost
    return a.particles[both], b.particles[both]


def size_error(a, b) -> float:
    """The largest relative difference of an rms size (x, y, phase, energy) of the same particles of two beams."""
    p, q = same_particles(a, b)
    return float(np.abs(p.std(0) / q.std(0) - 1.0)[[0, 2, 4, 5]].max())


def write_deck(folder, *, n: int = 600) -> Path:
    """The example's files in ``folder`` with a weak quadrupole magnet in each of the two drifts between the groups, for
    the studies that vary or switch off elements; ``n`` particles.  Returns the project file."""
    import json
    import shutil
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for f in EXAMPLE.iterdir():
        if f.is_file():
            shutil.copy(f, folder / f.name)
    first, second, third = (EXAMPLE / "line.dat").read_text().split("DRIFT 120 15 0\n")
    half = "DRIFT 35 15 0\n"
    (folder / "line.dat").write_text(f"{first}{half}Q1 : QUAD 50 0.8 15\n{half}{second}{half}Q2 : QUAD 50 -0.8 15\n{half}{third}")
    project = json.loads((EXAMPLE / "line.lgproj").read_text())
    project["beam"]["n_particles"] = n
    project["convergence"]["grid_nx"] = 16
    (folder / "line.lgproj").write_text(json.dumps(project))
    return folder / "line.lgproj"


def faulty(net, fault):
    """``net`` with a fault in what it answers: ``fault(inputs, ask)`` in place of ``ask(inputs)``, (n, inputs) ->
    (n, slices, 62)."""
    ask = net.ask
    net.ask = lambda inputs: fault(inputs, ask)
    return net


def _corrector_reversed(inputs, ask):
    inputs = inputs.copy()
    inputs[:, -1] *= -1.0                                             # (the correctors are the last inputs)
    return ask(inputs)


def _energy_from_the_cavity(part):
    def fault(inputs, ask):
        y = ask(inputs)
        y[:, :, 5] *= part
        return y
    return fault


def _a_number_that_is_none(inputs, ask):
    y = ask(inputs)
    y[:, 3, 40] = np.nan
    return y


#: faults a network's test has to notice: the group, the fault, what is found
FAULTS = {
    "the corrector the wrong way round": (CORRECTOR, _corrector_reversed, "the beam's centre"),
    "no energy from the cavity": (BUNCHER, _energy_from_the_cavity(0.0), "the bunch length|the energy spread"),
    "energy 5 % too small from the cavity": (BUNCHER, _energy_from_the_cavity(0.95), "the bunch length|the energy spread"),
}
#: ... and one only the test after the training sees: such a slice goes through the field maps
NO_NUMBER = (PLAIN, _a_number_that_is_none, "no number for the rms beam size")


def networks_folder() -> Path:
    """The folder with the networks of the example's three groups."""
    return next(iter(_trained().values())).parent
