"""Before a study uses surrogates: its design lattice, run natively and with them.

A study compares many runs with its own baseline, and weights that answer off their native
element would bias every one of them.  Weights loaded from a file pass their own accuracy
check before they answer (``SurrogateFieldMap._accuracy_refusal``; weights built in memory
are not checked there); this one checks the line as a whole, on the study's own beam: the
design lattice is run natively and with the registered surrogates, and the study uses them
only when every exit rms size and emittance of the two runs agrees within
``DESIGN_TOLERANCE``.  Otherwise, or with the Sacherer envelope (which never asks them), the
study runs native in its thread (``registry.suspended``) and says so.

A multiparticle study never uses the weights of single maps (their path is linear inside a
cavity, a few per cent off, and no faster).  It uses the networks of groups of superposed maps
(``surrogates.groups``) after the same kind of check: the design lattice is tracked through
the field maps and with the networks, the same particles, with the study's steps and space
charge, and both the exit values and the part of the beam that is left must agree within
``GROUP_TOLERANCE``.  The study then uses the networks of the groups that used theirs on the
design lattice, the very ones the check saw, and no others (``DesignCheck.groups``).

``runs_native`` is the same for a study the check does not cover yet.  The check counts what
the weights do in its own thread (``base.tally``), whatever another run does meanwhile.
"""
from __future__ import annotations

import contextlib
import copy
import math
from dataclasses import dataclass, field

import numpy as np

from linac_gen.surrogates import registry

__all__ = ["CHECK_PARTICLES", "DESIGN_TOLERANCE", "GROUP_TOLERANCE", "DesignCheck", "check_design",
           "exit_values", "runs_native", "study_surrogates", "refusal_text"]

#: the largest relative difference of an exit rms size or emittance allowed between the
#: design lattice run natively and with the registered surrogates
DESIGN_TOLERANCE = 5e-3

#: the same for a multiparticle study with networks of groups of superposed maps, and the
#: largest difference of the part of the beam that is left
GROUP_TOLERANCE = 1e-2

#: the most particles the check of a multiparticle study tracks
CHECK_PARTICLES = 10_000

#: what the check compares at the exit: the rms sizes, and the rms emittances as the
#: square roots of the determinants of the 2x2 blocks of Σ
EXIT_KEYS = ("sigma_x", "sigma_y", "sigma_phi", "sigma_w", "eps_x", "eps_y", "eps_z")


@dataclass
class DesignCheck:
    """What a study does with the registered surrogates (``use``), and the line it says
    about them (``note``, empty when none is registered).  ``nn_calls`` and ``refused``: the
    network answers and the refusals by reason on the design lattice run with them; its
    exit values natively and with them (``native``, ``surrogate``) when the check ran.
    ``groups``: in a multiparticle study, the networks it uses, by the name of their group of
    superposed maps; ``outside``: what its runs do with a particle outside their trained range
    (``groups.outside_rule``), as in the check."""
    use: bool
    note: str
    worst: float | None = None
    worst_key: str | None = None
    nn_calls: int = 0
    diffs: dict = field(default_factory=dict)
    refused: dict = field(default_factory=dict)
    native: dict = field(default_factory=dict)
    surrogate: dict = field(default_factory=dict)
    groups: dict = field(default_factory=dict)
    outside: str | None = None


def exit_values(results) -> dict:
    """``{key: value}`` of ``EXIT_KEYS`` at the exit of an envelope run."""
    sigma = np.asarray(results.sigma_matrix)[-1]
    out = {k: float(np.asarray(getattr(results, k))[-1])
           for k in ("sigma_x", "sigma_y", "sigma_phi", "sigma_w")}
    for key, i in (("eps_x", 0), ("eps_y", 2), ("eps_z", 4)):
        out[key] = float(np.sqrt(max(np.linalg.det(sigma[i:i + 2, i:i + 2]), 0.0)))
    return out


def refusal_text(refused: dict) -> str:
    """``{reason: count}`` as "reason count, ...", the commonest first."""
    return ", ".join(f"{k} {n}" for k, n in sorted(refused.items(), key=lambda kv: (-kv[1], kv[0])))


def _mp_exit_values(recorder) -> dict:
    """``exit_values`` of a multiparticle run (normalised emittances), and the part of the
    beam that is left (``left``)."""
    def last(name):
        q = getattr(recorder, name, None)
        return float(q[-1]) if q is not None and len(q) else 0.0

    out = {k: last(k) for k in ("sigma_x", "sigma_y", "sigma_phi", "sigma_w")}
    out.update(eps_x=last("emit_nx"), eps_y=last("emit_ny"), eps_z=last("emit_nz"),
               left=last("transmission") / 100.0)
    return out


def _check_groups(lattice, beam_config, sc_config, tolerance: float, should_stop,
                  track) -> DesignCheck:
    """``check_design`` of a multiparticle study: the design lattice through the field maps
    and with the networks of its groups of superposed maps."""
    table = registry.networks_in_use()
    if not table:
        return runs_native("this calculation goes through the field maps" if registry.list_groups() else
                           "a multiparticle study runs native (the surrogate path is linear "
                           "inside a cavity)")
    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import create_beam
    from linac_gen.surrogates.base import tally
    from linac_gen.surrogates.groups import copy_lattice, is_group, outside_rule
    mine = {el.name: table[el.name] for el in lattice.elements
            if is_group(el) and el.name in table}
    if not mine:
        return DesignCheck(use=False, note=(
            "surrogates not used: no network is registered for a group of superposed maps of "
            "this lattice"))
    config = copy.deepcopy(beam_config)
    config.n_particles = min(int(config.n_particles), CHECK_PARTICLES)

    def run():
        design, beam = copy_lattice(lattice), _part_of(create_beam(config, seed=42), CHECK_PARTICLES)
        if track is not None:
            return track(design, beam)
        return Simulation(design, beam, should_abort=should_stop,
                          space_charge=copy.deepcopy(sc_config) or "off").run()

    def stopped() -> bool:
        return should_stop is not None and bool(should_stop())

    stop_note = DesignCheck(use=False, note="surrogates not used: the study was stopped")
    if stopped():
        return stop_note
    outside = outside_rule()                        # (the study's, from here on)
    with registry.suspended():
        through_maps = run()
    if stopped() or through_maps is None:
        return stop_note
    native = _mp_exit_values(through_maps)
    with registry.networks_only(mine, outside), tally() as counted:
        recorder = run()
    if stopped() or recorder is None:
        return stop_note
    said = getattr(recorder, "group_networks", ())
    used = {q["element"]: mine[q["element"]] for q in said if q["used"]}
    others = "; ".join(f"{q['element']}: {q['why']}" for q in said if not q["used"])
    refused = dict(counted.refused)
    if not used:
        return DesignCheck(use=False, refused=refused, note=(
            "surrogates not used: no group of superposed maps used its network on the design "
            f"lattice ({others or 'the beam reached none'})"))
    surr = _mp_exit_values(recorder)
    if not native["left"] > 0.0:
        return DesignCheck(False, "surrogates not used: the design lattice loses the whole beam",
                           refused=refused, native=native, surrogate=surr)
    # (below 1e-9 mm, deg or MeV there is none of it: a continuous beam without energy spread)
    diffs = {k: _apart(native[k], surr[k]) if max(abs(native[k]), abs(surr[k])) > 1e-9 else 0.0
             for k in EXIT_KEYS}
    diffs["left"] = abs(surr["left"] - native["left"])
    worst_key = max(diffs, key=lambda k: diffs[k])
    worst = diffs[worst_key]
    rest = f"; through their field maps: {others}" if others else ""
    if worst <= tolerance:
        return DesignCheck(True, (
            f"surrogates used: networks for {len(used)} of {len(said)} groups of superposed maps; "
            f"with them the design lattice has every exit rms size and emittance and the part of "
            f"the beam that is left within {worst:.2g} of the run through the field maps (largest: "
            f"{worst_key}; limit {tolerance:g}){rest}"), worst, worst_key, counted.calls, diffs,
            refused, native, surr, used, outside)
    return DesignCheck(False, (
        f"surrogates not used: on the design lattice the exit {worst_key} with the networks of "
        f"{len(used)} groups of superposed maps differs from the run through the field maps by "
        f"{worst:.2g} (limit {tolerance:g}){rest}"), worst, worst_key, counted.calls, diffs,
        refused, native, surr)


def _part_of(beam, n: int):
    """``beam`` with ``n`` of its particles, taken at random (the same ones every time): a
    distribution from a file has as many as the file."""
    if beam.n_particles > n:
        keep = np.sort(np.random.default_rng(42).choice(beam.n_particles, n, replace=False))
        beam.particles, beam.lost = beam.particles[keep], beam.lost[keep]
    return beam


def _apart(a: float, b: float) -> float:
    """How far ``b`` is from ``a``, relative; a NaN is no agreement."""
    d = abs(b - a) / abs(a) if a != 0.0 else (0.0 if b == a else math.inf)
    return d if math.isfinite(d) else math.inf


def check_design(lattice, beam_config, *, mode: str = "envelope", env_solver: str = "matrix",
                 tolerance: float | None = None, should_stop=None, sc_config=None,
                 track=None) -> DesignCheck:
    """Whether a study of ``lattice`` with ``beam_config`` in ``mode`` ("envelope" or "mp")
    uses the registered surrogates: single maps' weights in an envelope study, the networks of
    groups of superposed maps in a multiparticle one.  ``env_solver`` is the study's envelope
    solver, ``sc_config`` a multiparticle study's space charge (None: off), its steps those of
    ``lattice.step_config``; or ``track(lattice, beam)`` tracks as the study does and returns
    the recorder (None: it was stopped).  ``tolerance``: default ``DESIGN_TOLERANCE``,
    ``GROUP_TOLERANCE`` for a multiparticle study.  ``should_stop`` (a zero-argument callable)
    stops the check at the next element, and the study then runs native."""
    if mode != "envelope":
        return _check_groups(lattice, beam_config, sc_config,
                             GROUP_TOLERANCE if tolerance is None else tolerance, should_stop, track)
    tolerance = DESIGN_TOLERANCE if tolerance is None else tolerance
    if not registry.list_registered():
        return DesignCheck(use=False, note="")
    if str(env_solver).lower() == "sacherer":
        return DesignCheck(use=False, note=(
            "surrogates not used: the Sacherer envelope does not use them"))
    from linac_gen.cli.common import run_envelope_sim
    from linac_gen.surrogates.base import tally
    def stopped() -> bool:
        return should_stop is not None and bool(should_stop())

    stop_note = DesignCheck(use=False, note="surrogates not used: the study was stopped")
    if stopped():
        return stop_note
    with registry.suspended():
        native_run = run_envelope_sim(copy.deepcopy(lattice), copy.deepcopy(beam_config),
                                      env_solver, should_abort=should_stop)
    if stopped():
        return stop_note
    native = exit_values(native_run)
    with tally() as counted:
        surr_run = run_envelope_sim(copy.deepcopy(lattice), copy.deepcopy(beam_config),
                                    env_solver, should_abort=should_stop)
    if stopped():
        return stop_note
    surr = exit_values(surr_run)
    calls, refused = counted.calls, dict(counted.refused)
    if calls == 0:
        why = (f"left native: {refusal_text(refused)}" if refused else
               "none was asked: with space charge the envelope steps through each field map "
               "in slices")
        return DesignCheck(use=False, note=(
            f"surrogates not used: none answered on the design lattice ({why})"),
            refused=refused)
    diffs = {key: _apart(native[key], surr[key]) for key in EXIT_KEYS}
    worst_key = max(EXIT_KEYS, key=lambda k: diffs[k])
    worst = diffs[worst_key]
    if worst <= tolerance:
        return DesignCheck(True, (
            f"surrogates used: with them the design lattice ({calls} network answers) has every "
            f"exit rms size and emittance within {worst:.2g} of the native run (largest: "
            f"{worst_key}; limit {tolerance:g})"), worst, worst_key, calls, diffs, refused,
            native, surr)
    return DesignCheck(False, (
        f"surrogates not used: on the design lattice the exit {worst_key} with them differs "
        f"from the native run by {worst:.2g} (limit {tolerance:g})"),
        worst, worst_key, calls, diffs, refused, native, surr)


def runs_native(why: str) -> DesignCheck:
    """A study that runs native, with the line it says when surrogates are registered."""
    if not registry.list_registered() and not registry.list_groups():
        return DesignCheck(use=False, note="")
    return DesignCheck(use=False, note=f"surrogates not used: {why}")


@contextlib.contextmanager
def study_surrogates(check: DesignCheck):
    """A study's runs: with the registered surrogates if ``check`` uses them (a multiparticle
    study: the networks of ``check.groups`` and nothing else, whatever is registered
    meanwhile), else with none of them in this thread."""
    groups = getattr(check, "groups", None)
    if check.use and groups:
        with registry.networks_only(groups, getattr(check, "outside", None)):
            yield
    elif check.use:
        yield
    else:
        with registry.suspended():
            yield
