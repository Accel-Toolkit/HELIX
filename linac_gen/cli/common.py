"""Shared, GUI-free building blocks for the HELIX batch-mode CLI.

This module is the config-resolution layer behind ``run`` / ``scan`` /
``batch``: load a lattice or ``.lgproj`` project, apply scalar and
element-parameter overrides, build the solver configs, run an
envelope / multi-particle / matrix simulation, and write results.

It mirrors the GUI's run wiring (``app.py:_run_mp`` / ``_run_envelope``)
without importing any GUI code.  All heavy / optional imports are
deferred to call time so importing this module stays cheap.
"""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

__all__ = [
    "load_lattice", "load_input", "coerce_like", "parse_assignments",
    "apply_beam_overrides", "apply_element_override",
    "build_ref", "run_envelope_sim", "run_mp_sim", "run_matrix",
    "make_step_config", "make_sc_config", "apply_fieldmap_settings",
    "write_results", "write_final_dst", "result_summary",
    "build_scan_point",
]


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def _first(*vals):
    """First argument that is not None (else None)."""
    for v in vals:
        if v is not None:
            return v
    return None


def _as_bool(value) -> bool:
    """Coerce an on/off setting from the CLI, a project file or a study
    spec: bool, int, or one of on/off, true/false, yes/no, 1/0."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("on", "true", "yes", "1"):
        return True
    if text in ("off", "false", "no", "0"):
        return False
    raise ValueError(f"expected on/off (or true/false), got {value!r}")


def coerce_like(old, raw: str):
    """Coerce a string ``raw`` to the type of an existing value ``old``."""
    if isinstance(old, bool):
        return str(raw).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(old, int):
        v = float(raw)
        if not v.is_integer():
            raise ValueError(f"an integer attribute takes a whole number, got '{raw}'")
        return int(v)
    if isinstance(old, float):
        return float(raw)
    return raw


def parse_assignments(items) -> dict:
    """Parse a list of ``name=value`` strings into a dict (values as str)."""
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected name=value, got '{item}'")
        key, val = item.split("=", 1)
        out[key.strip()] = val.strip()
    return out


# ---------------------------------------------------------------------------
# input loading
# ---------------------------------------------------------------------------
def load_lattice(path, *, fallback_beam=None):
    """Parse a lattice file → ``Lattice``: TraceWin ``.dat``, MAD-X
    ``.madx``/``.seq``, MAD8 ``.lat``/``.flat``, Elegant ``.lte`` natively;
    Bmad ``.bmad``, SciBmad ``.jl``/``.scibmad``, PALS ``.pals.yaml``/
    ``.pals.json`` and ``.lattix.json`` through the optional ``lattix``
    translator (see :mod:`linac_gen.io.formats`).
    Parse warnings (downgraded cards, dropped elements,
    approximations, an unrecognised suffix parsed as TraceWin) are echoed
    to stderr — they used to be silently discarded on every CLI path.
    ``fallback_beam`` supplies a MAD8 file's rigidity when the file declares
    none (see :func:`linac_gen.io.formats.parse_lattice_file`)."""
    import sys
    from linac_gen.io.formats import parse_lattice_file
    lat, meta = parse_lattice_file(str(path), fallback_beam=fallback_beam)
    warns = meta.get("warnings", []) if isinstance(meta, dict) else []
    for w in warns:
        print(f"parse warning: {w}", file=sys.stderr)
    # Carry the downgrade ledger with the lattice so the HDF5
    # provenance/ group can record WHICH physics downgrades the parse
    # accepted (previously echoed to stderr and lost).
    lat.parse_warnings = list(warns)
    # The beam the importer scaled the magnets with (a deck's BEAM, or the
    # importer's default when the deck states none — "declared" False): ring
    # mode keeps the magnets' normalized strengths from it and runs at a
    # declared one; nothing on the linac side reads it (an imported MATRIX
    # records the clock it was converted on, MatrixElement.clock_mhz).
    ref = meta.get("reference") if isinstance(meta, dict) else None
    if ref is not None:
        with contextlib.suppress(AttributeError, TypeError, ValueError):
            lat.ring_reference_beam = {"species": ref.species.name,
                                       "energy": float(ref.w_kin),
                                       "frequency": float(ref.frequency),
                                       "declared": bool(meta.get("reference_declared", True))}
    return lat


def load_input(path, *, tracewin_ini=None):
    """Load a CLI input — a ``.lgproj`` project *or* a bare lattice file.

    Returns ``(lattice, beam_config, convergence_dict)``.  For a bare
    lattice the beam is a default ``BeamConfig`` — or, with
    ``tracewin_ini`` (``"auto"``/``True`` for the sibling ``<deck>.ini``,
    or an explicit path), beam 1 of the deck's TraceWin options file —
    and convergence is empty.  A project refuses ``tracewin_ini``: its
    saved beam always wins.
    """
    p = Path(path)
    if p.suffix.lower() == ".lgproj":
        if tracewin_ini:
            raise ValueError(_TW_INI_PROJECT_MSG.format(name=p.name))
        from linac_gen.io.project import load_project
        proj = load_project(p)
        if _APPLY_PROJECT_SETTINGS:
            # the command-line parent only: a worker keeps the setting it inherited, the GUI its checkbox
            apply_momentum_setting(proj.convergence)
        return (load_lattice(proj.lattice_path, fallback_beam=proj.beam),
                proj.beam, proj.convergence)
    from linac_gen.core.config import BeamConfig
    lat = load_lattice(str(p))
    if tracewin_ini:
        return lat, beam_from_tracewin_ini(p, tracewin_ini, lattice=lat), {}
    return lat, BeamConfig(), {}


# ---------------------------------------------------------------------------
# TraceWin .ini beam for a bare lattice (shared by every input-taking command)
# ---------------------------------------------------------------------------
_TW_INI_PROJECT_MSG = (
    "--tracewin-ini cannot be combined with a project file ({name}): the "
    "project's saved beam always wins.  Convert the .ini with "
    "`python -m linac_gen twini` and save a new project instead.")
# Paths whose "beam from X.ini" note has been printed in this process — a
# scan builds one point per swept value from the same deck and must not
# repeat the note (and its warnings) per point.
_TW_INI_ANNOUNCED: set = set()


def add_tracewin_ini_argument(p) -> None:
    """The ``--tracewin-ini [INI]`` option shared by the input-taking
    subcommands (``nargs="?"``: bare flag → the sibling ``<deck>.ini``)."""
    p.add_argument("--tracewin-ini", nargs="?", const="auto", default=None,
                   dest="tracewin_ini", metavar="INI",
                   help="bare lattice file only: take the beam from the "
                        "deck's TraceWin options file (<deck>.ini next to "
                        "it, or INI); scalar overrides such as --energy "
                        "still apply on top.  A .lgproj input keeps its "
                        "saved beam and refuses this flag")


_TW_INI_OVERRIDE_KEYS = ("energy", "frequency", "freq", "species")


def note_tracewin_ini_overrides(tracewin_ini, overrides) -> None:
    """Warn (once per process) when a ``--tracewin-ini`` beam is combined
    with an energy / frequency / species override: ``emit_z`` and
    ``beta_z`` were converted at the .ini values and are NOT re-derived
    for the overridden ones (beta_z scales as 1/(beta*gamma)^3 and both
    scale with the frequency)."""
    import sys
    if not tracewin_ini or not overrides:
        return
    hit = [k for k in _TW_INI_OVERRIDE_KEYS
           if k in overrides and overrides[k] is not None]
    if hit and "overrides" not in _TW_INI_ANNOUNCED:
        _TW_INI_ANNOUNCED.add("overrides")
        print(f"warning: {', '.join(hit)} overridden on top of the .ini beam: "
              f"emit_z and beta_z were converted at the .ini energy, frequency "
              f"and species and are not re-derived (beta_z ~ 1/(beta*gamma)^3, "
              f"emit_z and beta_z ~ f)", file=sys.stderr)


def beam_from_tracewin_ini(lattice_path, spec, *, lattice=None, base=None):
    """Beam 1 of the TraceWin ``.ini`` selected by ``spec`` for a bare
    lattice (see :func:`linac_gen.io.tracewin_ini.resolve_tracewin_ini`),
    announced once per file on stderr together with its warnings."""
    import sys
    from linac_gen.core.config import BeamConfig
    from linac_gen.io.tracewin_ini import (load_tracewin_ini,
                                           resolve_tracewin_ini,
                                           to_beam_config)
    ini_path = resolve_tracewin_ini(lattice_path, spec)
    if ini_path is None:
        return base if base is not None else BeamConfig()
    if ini_path.suffix.lower() != ".ini":
        raise ValueError(
            f"--tracewin-ini expects a TraceWin .ini options file, got "
            f"{ini_path.name} (put the flag after the input, or pass the "
            f".ini path explicitly)")
    ini = load_tracewin_ini(ini_path)
    cfg, warns = to_beam_config(ini, lattice=lattice, base=base)
    key = str(ini_path.resolve())
    if key not in _TW_INI_ANNOUNCED:
        _TW_INI_ANNOUNCED.add(key)
        print(f"beam from {ini_path.name}: {cfg.species}, {cfg.energy:g} MeV, "
              f"{cfg.frequency:g} MHz, {cfg.current:g} mA, {cfg.n_particles} "
              f"particles (replaces the BeamConfig default)", file=sys.stderr)
        for w in list(ini.warnings) + list(warns):
            print(f"warning: {w}", file=sys.stderr)
    return cfg


# ---------------------------------------------------------------------------
# overrides
# ---------------------------------------------------------------------------
def apply_beam_overrides(cfg, overrides: dict) -> None:
    """Apply ``name=value`` beam overrides onto a ``BeamConfig`` in place."""
    for key, raw in (overrides or {}).items():
        if not hasattr(cfg, key):
            raise ValueError(f"unknown beam parameter '{key}'")
        setattr(cfg, key, coerce_like(getattr(cfg, key), str(raw)))


def apply_element_override(lattice, selector: str, value) -> None:
    """Set one element parameter from a ``--set`` selector.

    Selector forms:
      * ``NAME.attr`` — the element whose ``.name`` equals ``NAME``;
      * ``@N.attr``   — the N-th element (1-based, over ``lattice.elements``);
      * ``@N.J.attr`` — the J-th map (1-based, in card order) of the
        SUPERPOSE_MAP group that is the N-th element.

    The new value is coerced to the type of the CURRENT value.  A
    None-valued attribute (an unarmed optional slot, e.g. the multibunch
    ``sync_phase_pin``) carries no type to coerce to: it is parsed as a
    float when the string is numeric, else kept as a string — the M6
    hybrid replay transports float pins through exactly this path.
    """
    if "." not in selector:
        raise ValueError(
            f"--set selector '{selector}' must be NAME.attr or @N.attr")
    target, attr = selector.rsplit(".", 1)
    elem = selected_element(lattice, target, selector)
    if not hasattr(elem, attr):
        raise ValueError(
            f"--set: element '{target}' has no attribute '{attr}'")
    current = getattr(elem, attr)
    if current is None:
        try:
            new = float(str(value))
        except ValueError:
            new = str(value)
        setattr(elem, attr, new)
        return
    try:
        setattr(elem, attr, coerce_like(current, str(value)))
    except AttributeError as exc:            # a parameter that follows from others
        raise ValueError(f"--set: {exc}") from None


def selected_element(lattice, target: str, selector: str | None = None):
    """The element of an :func:`apply_element_override` selector without its
    attribute: ``NAME``, ``@N`` or ``@N.J``."""
    selector = selector or target
    elements = list(lattice.elements)
    if target.startswith("@"):
        number, in_group, map_number = target[1:].partition(".")
        try:
            idx = int(number)
            j = int(map_number) if in_group else 0
        except ValueError:
            raise ValueError(f"--set: bad element index in '{selector}'")
        if not (1 <= idx <= len(elements)):
            raise ValueError(
                f"--set: element index {idx} out of range (1..{len(elements)})")
        elem = elements[idx - 1]
        if in_group:
            maps = [m for _z0, m in (getattr(elem, "children", None) or ())]
            if not (1 <= j <= len(maps)):
                raise ValueError(f"--set: element {idx} has no map {j} (it holds {len(maps)})")
            elem = maps[j - 1]
    else:
        matches = [e for e in elements
                   if getattr(e, "name", None) == target]
        if not matches:
            raise ValueError(f"--set: no element named '{target}'")
        if len(matches) > 1:
            raise ValueError(
                f"--set: element name '{target}' is ambiguous "
                f"({len(matches)} matches) — use @index")
        elem = matches[0]
    return elem


# ---------------------------------------------------------------------------
# config builders
# ---------------------------------------------------------------------------
def rfq_settings(conv: dict, cli: dict) -> dict:
    """The RFQ solver fields of ``StepConfig`` — CLI override > project
    value (``convergence`` keys of the same names) > default.  Checked and
    normalised by ``StepConfig``: a bad value raises ``ValueError`` here,
    before anything runs."""
    from linac_gen.core.step_config import StepConfig
    d = StepConfig()
    conv = conv or {}
    s = StepConfig(
        rfq_solver=str(_first(cli.get("rfq_solver"), conv.get("rfq_solver"),
                              d.rfq_solver)),
        rfq_td_steps_per_period=int(_first(
            cli.get("rfq_td_steps"), conv.get("rfq_td_steps_per_period"),
            d.rfq_td_steps_per_period)),
        rfq_td_sc_every=int(_first(cli.get("rfq_td_sc_every"),
                                   conv.get("rfq_td_sc_every"),
                                   d.rfq_td_sc_every)),
        rfq_stats_accelerated=_first(
            _rfq_stats(cli.get("rfq_stats")),
            None if conv.get("rfq_stats_accelerated") is None
            else _as_bool(conv["rfq_stats_accelerated"]),
            d.rfq_stats_accelerated))
    return dict(rfq_solver=s.rfq_solver,
                rfq_td_steps_per_period=s.rfq_td_steps_per_period,
                rfq_td_sc_every=s.rfq_td_sc_every,
                rfq_stats_accelerated=s.rfq_stats_accelerated)


def _rfq_stats(value):
    """``--rfq-stats``: "accelerated" -> True, "all" -> False (a bool or an
    on/off word is taken as it is); None stays None."""
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("accelerated", "all"):
        return text == "accelerated"
    try:
        return _as_bool(value)
    except ValueError:
        raise ValueError("rfq_stats must be 'accelerated' or 'all', got "
                         f"{value!r}") from None


def make_step_config(conv: dict, cli: dict):
    """Build a ``StepConfig`` — CLI override > project value > default."""
    from linac_gen.core.step_config import StepConfig
    d = StepConfig()
    step1 = _first(cli.get("step1"), (conv or {}).get("step1_per_m"),
                   d.integration_steps_per_metre)
    step2 = _first(cli.get("step2"), (conv or {}).get("step2_per_m"),
                   d.sc_steps_per_metre)
    single = _first(cli.get("drift_single_push"),
                    (conv or {}).get("drift_single_push"),
                    d.drift_single_push)
    return StepConfig(integration_steps_per_metre=float(step1),
                      sc_steps_per_metre=float(step2),
                      drift_single_push=_as_bool(single),
                      **rfq_settings(conv, cli))


def check_sc_choice(cli: dict, conv: dict | None = None) -> None:
    """Raise ``ValueError`` for an unknown method name on the command line
    (``--sc-method`` or ``--sc method=``), two different names there, or an
    unknown project ``sc_method``, so the run fails before any tracking."""
    from linac_gen.pic import methods
    methods.cli_method(cli or {})
    methods.check_name((conv or {}).get("sc_method"))


def print_sc_methods() -> None:
    """Print the named space-charge methods (``--sc-method list``)."""
    from linac_gen.pic import methods
    print(methods.table())


class ScMethodAction(argparse.Action):
    """``--sc-method NAME``; ``--sc-method list`` prints the methods and
    exits at once, so no input file or other required option is needed."""

    def __call__(self, parser, namespace, values, option_string=None):
        if values == "list":
            print_sc_methods()
            parser.exit(0)
        setattr(namespace, self.dest, values)


def make_sc_config(cfg, conv: dict, cli: dict):
    """Build a ``SpaceChargeConfig`` (or ``None`` when ``cfg.current<=0``).

    Resolved by :func:`linac_gen.pic.methods.resolve_sc`: the method named
    by ``cli["sc_method"]`` (or ``cli["sc"]["method"]``) or the project's
    ``sc_method``; a project without ``sc_method`` resolves exactly as it
    always did (CLI override > project ``convergence`` value > classic
    value).  ``cli`` may carry ``nx`` / ``grid_extent`` / ``kernel`` /
    ``backend`` and a nested ``sc`` dict of generic ``name=value``
    overrides.
    """
    if cfg.current <= 0:
        return None
    import sys

    from linac_gen.pic import methods
    notes: list = []
    sc = methods.resolve_sc(conv or {}, cli or {}, notes=notes)
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    return sc


def apply_fieldmap_settings(conv: dict, cli: dict) -> None:
    """Apply 3-D field-map integrator / interpolation kinds (class attrs).

    Only sets them when explicitly given (CLI or project) — otherwise the
    FieldMap3D class defaults stand."""
    integ = _first((cli or {}).get("integrator"),
                   (conv or {}).get("integrator_kind"))
    interp = _first((cli or {}).get("interp"),
                    (conv or {}).get("interp_kind"))
    sampling = _first((cli or {}).get("fieldmap_sampling"),
                      (conv or {}).get("fieldmap_sampling"),
                      (conv or {}).get("fieldmap_kernel"))
    if integ is None and interp is None and sampling is None:
        return
    from linac_gen.elements import field_map_3d
    # helper mirrors into env vars so spawned scan/batch workers inherit
    field_map_3d.set_fieldmap_numerics(integrator=integ, interp=interp)
    if sampling is not None:
        # bool (project "fieldmap_kernel") or "kernel"/"scipy" (CLI flag).
        # Both sampling paths are bitwise identical; "scipy" exists for
        # verification/debugging.
        if isinstance(sampling, bool):
            enabled = sampling
        else:
            val = str(sampling).strip().lower()
            _false = ("0", "false", "off", "scipy", "legacy")
            _true = ("1", "true", "on", "kernel")
            if val not in _false + _true:
                import warnings
                warnings.warn(
                    f"unrecognized fieldmap_sampling value {sampling!r} — "
                    f"defaulting to the kernel (results are identical "
                    f"either way)", stacklevel=2)
            enabled = val not in _false
        field_map_3d.use_fused_kernel(enabled)
        # Propagate to spawned scan/batch workers (fresh re-imports).
        import os
        os.environ["LINAC_GEN_FIELDMAP_KERNEL"] = "1" if enabled else "0"


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------
def build_ref(cfg):
    """Build a ``ReferenceParticle`` from a ``BeamConfig``: for a beam read from a
    TraceWin .dst file, the file's energy and frequency, as a multiparticle run takes
    them (``factory.reference_config``)."""
    from linac_gen.core.particle import PROTON, SPECIES_BY_NAME
    from linac_gen.core.reference import ReferenceParticle
    from linac_gen.distributions.factory import reference_config
    cfg = reference_config(cfg)
    sp = SPECIES_BY_NAME.get(cfg.species, PROTON)
    return ReferenceParticle(species=sp, w_kin=cfg.energy,
                             frequency=cfg.frequency)


def _envelope_initial(cfg, ref) -> dict:
    """The envelope-solver ``initial`` dict — mirrors app.py:_run_envelope
    (normalised emittance → geometric via βγ, mismatch applied, the input
    dispersion); for a beam read from a TraceWin .dst file, the file's emittances
    and Twiss parameters."""
    from linac_gen.distributions.factory import (
        geometric_emittances,
        input_dispersion,
        reference_config,
    )
    cfg = reference_config(cfg)
    emit_x, emit_y, emit_z = geometric_emittances(cfg, ref.bg)
    return dict(
        alpha_x=cfg.alpha_x, beta_x=cfg.beta_x, emit_x=emit_x,
        alpha_y=cfg.alpha_y, beta_y=cfg.beta_y, emit_y=emit_y,
        alpha_z=cfg.alpha_z, beta_z=cfg.beta_z, emit_z=emit_z,
        **input_dispersion(cfg),
        continuous=bool(getattr(cfg, "continuous", False)),
        dc_energy_spread_keV=float(getattr(cfg, "dc_energy_spread_keV", 0.0)),
        # First-moment seed — mirrors create_beam's centroid offsets so
        # envelope and MP runs of the same config launch the same orbit.
        centroid=[float(getattr(cfg, "centroid_x", 0.0) or 0.0),
                  float(getattr(cfg, "centroid_xp", 0.0) or 0.0),
                  float(getattr(cfg, "centroid_y", 0.0) or 0.0),
                  float(getattr(cfg, "centroid_yp", 0.0) or 0.0),
                  float(getattr(cfg, "centroid_dphi", 0.0) or 0.0),
                  float(getattr(cfg, "centroid_dw", 0.0) or 0.0)],
    )


def run_envelope_sim(lattice, cfg, env_solver: str = "matrix", should_abort=None):
    """Run an envelope simulation; returns an ``EnvelopeResults``.  ``should_abort``
    (a zero-argument callable) stops the matrix envelope at the next element."""
    ref = build_ref(cfg)
    initial = _envelope_initial(cfg, ref)
    if env_solver == "sacherer":
        from linac_gen.tracking.sacherer import SachererSolver
        return SachererSolver(lattice, ref, initial,
                              current=cfg.current).run()
    from linac_gen.tracking.envelope import EnvelopeSolver
    f_bunch = float(getattr(cfg, "bunch_frequency_MHz", 0.0) or 0.0) or None
    return EnvelopeSolver(lattice, ref, initial, current=cfg.current,
                          bunch_frequency=f_bunch, should_abort=should_abort).run()


def run_mp_sim(lattice, cfg, sc_config, step_config, *, seed: int = 42,
               progress_callback=None, record_action_scan: bool = False,
               pic_setup_hook=None):
    """Run a multi-particle simulation.

    ``record_action_scan`` opts in to the per-step halo action scan
    (``Simulation(record_action_scan=True)``).  ``pic_setup_hook(solver)``
    is called with the space-charge solver once it is built (the
    ``Simulation`` hook), e.g. to instrument its kicks.

    Returns ``(recorder, beam)`` — after the run ``beam.particles`` holds
    the final distribution (used for ``.dst`` export)."""
    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import create_beam
    lattice.step_config = step_config
    beam = create_beam(cfg, seed=seed)
    sim = Simulation(lattice, beam, space_charge=sc_config,
                     progress_callback=progress_callback,
                     record_action_scan=record_action_scan,
                     pic_setup_hook=pic_setup_hook)
    recorder = sim.run()
    return recorder, beam


def run_backtrack_sim(lattice, cfg, sc_config, step_config, *,
                      seed: int = 42, dst_path=None, start: int = 0,
                      end=None, allow_dc_crossing: bool = False,
                      approximate_backtracking: bool = False,
                      energy_tolerance: float = 1e-3,
                      energy_hard_limit: float = 5e-2,
                      field_map_mode: str = "rk4",
                      progress_callback=None, keep_exit: bool = False):
    """Backtrack a distribution from the exit of ``elements[end]`` to the
    entrance of ``elements[start]``.

    ``dst_path`` given → the measured/exported exit distribution is
    loaded from it (the file is authoritative for energy + frequency,
    matching forward ``.dst`` semantics).  ``dst_path`` omitted → design
    mode: the project's Twiss/emittance describe the DESIRED EXIT beam,
    generated at the design exit energy/frequency from the forward
    replay of the entrance reference.

    Returns ``(recorder, beam)`` — after the walk ``beam.particles``
    holds the reconstructed upstream distribution (usable for ``.dst``
    export) and ``recorder`` is the reversed-to-increasing-s record with
    ``direction == "backward"``.  ``keep_exit`` also keeps a copy of the
    exit beam as ``recorder.backtrack_exit`` for ``backtrack --validate``.
    """
    import copy

    from linac_gen.core.simulation import Simulation
    from linac_gen.distributions.factory import create_beam
    from linac_gen.tracking.backtrack import build_replay_table

    lattice.step_config = step_config
    entrance_ref = build_ref(cfg)
    if end is None:
        end = len(lattice.elements) - 1
    if dst_path is not None:
        cfg_file = copy.copy(cfg)
        cfg_file.source = "file"
        cfg_file.distribution_file = str(dst_path)
        # the exit beam as it is: re-shaping applies to the user's input
        cfg_file.reshape_to_twiss = False
        beam = create_beam(cfg_file, seed=seed)
    else:
        table = build_replay_table(lattice, entrance_ref, end=end)
        cfg_exit = copy.copy(cfg)
        cfg_exit.energy = table[-1].w_kin
        cfg_exit.frequency = table[-1].frequency
        beam = create_beam(cfg_exit, seed=seed)
    # the exit beam as given (dW relative to its own reference energy, which
    # the backward walk re-centres on the design exit), for ``backtrack
    # --validate`` to compare its forward re-track with particle by particle
    exit_given = ((beam.particles.copy(), beam.alive_mask.copy(),
                   beam.ref.w_kin) if keep_exit else None)
    sim = Simulation(lattice, beam, space_charge=sc_config,
                     progress_callback=progress_callback)
    recorder = sim.run_backtrack(
        entrance_ref=entrance_ref, start=start, end=end,
        allow_dc_crossing=allow_dc_crossing,
        approximate_backtracking=approximate_backtracking,
        energy_tolerance=energy_tolerance,
        energy_hard_limit=energy_hard_limit,
        field_map_mode=field_map_mode)
    if exit_given is not None:
        recorder.backtrack_exit = exit_given
    return recorder, beam


def run_matrix(lattice, cfg):
    """Linear matrix tracking; returns ``(M, twiss)`` where ``twiss`` maps
    plane → Twiss dict (or ``{'error': …}`` for a coupled/unstable plane)."""
    from linac_gen.tracking.matrix_tracking import (
        compute_transfer_matrix, compute_twiss,
    )
    ref = build_ref(cfg)
    M = compute_transfer_matrix(lattice, ref)
    twiss = {}
    for plane in ("x", "y"):
        try:
            twiss[plane] = compute_twiss(M, plane)
        except ValueError as exc:
            twiss[plane] = {"error": str(exc)}
    return M, twiss


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
def write_results(results, out_path, fmt: str, beam_cfg, lattice, *,
                  lattice_path=None, seed=None, sc_config=None) -> str:
    """Write one run's results in ``fmt`` (hdf5 / openpmd / partran).

    The optional keyword args feed the HDF5 ``provenance/`` group
    (lattice hash, beam seed, effective SC backend) — pass whatever the
    call site has in scope."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Imported-beam provenance: when the run consumed a .dst (or other
    # distribution file), its hash belongs in the results file — the
    # lattice hash alone cannot reproduce a file-sourced beam.
    beam_file = (getattr(beam_cfg, "distribution_file", None)
                 if getattr(beam_cfg, "source", "generate") == "file"
                 else None)
    if fmt == "hdf5":
        from linac_gen.io.hdf5_output import save_results_hdf5
        save_results_hdf5(results, str(out), beam_config=beam_cfg,
                          lattice=lattice, lattice_path=lattice_path,
                          seed=seed, sc_config=sc_config,
                          input_beam_path=beam_file)
    elif fmt == "openpmd":
        from linac_gen.io.openpmd_output import save_results_openpmd
        save_results_openpmd(results, str(out), beam_config=beam_cfg,
                             lattice=lattice)
    elif fmt == "partran":
        from linac_gen.io.tracewin_outputs import write_partran_out
        write_partran_out(results, lattice, beam_cfg, str(out))
    else:
        raise ValueError(f"unknown output format '{fmt}' "
                         f"(use hdf5 / openpmd / partran)")
    return str(out)


def write_final_dst(beam, out_path) -> str:
    """Write the final particle distribution to a TraceWin ``.dst``.

    ALIVE particles only: lost particles sit frozen at their
    aperture-strike coordinates in ``beam.particles``, and writing them
    would (a) corrupt any moment/shape analysis of the file and (b)
    resurrect them as live beam on re-import (2026-07-26 finding — a
    treaty-point capture carried 2.7 % dead strikes whose frozen x'
    values inflated the geometric emittance 7.5x).  The header holds the
    current those particles carry, I × N_alive / N_launched, as TraceWin's
    own export after losses does."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    from linac_gen.io.tracewin_dst import (write_dst,
                                           warn_if_nonstandard_dst_header)
    parts = getattr(beam, "alive_particles", None)
    if parts is None:
        parts = beam.particles
    warn_if_nonstandard_dst_header(beam)
    write_dst(str(out), parts,
              current_mA=float(beam.alive_current),
              # KNOWN MISMATCH, deliberately left as-is — see the
              # DEFERRED FIX block in io/tracewin_dst.py.  write_dst
              # documents this parameter as the BUNCH frequency and
              # TraceWin writes the bunch rate here, but changing it
              # alone would break the clock: write_dst does no frequency
              # conversion, so the phase column must be rescaled in the
              # same change.  Blocked on one TraceWin round-trip.
              frequency_MHz=float(beam.ref.frequency),
              mass_MeV=float(beam.ref.species.mass),
              w_kin_ref=float(beam.ref.w_kin))
    return str(out)


def result_summary(results) -> dict:
    """End-of-lattice scalar metrics for the run report and exit-code logic."""
    def last(name):
        arr = getattr(results, name, None)
        try:
            return float(arr[-1]) if arr is not None and len(arr) else None
        except (TypeError, IndexError, ValueError):
            return None
    return {
        "sigma_x": last("sigma_x"), "sigma_y": last("sigma_y"),
        "sigma_phi": last("sigma_phi"), "sigma_w": last("sigma_w"),
        "emit_x": last("emit_x"), "emit_y": last("emit_y"),
        "emit_z": last("emit_z"),
        "transmission": last("transmission"),
        "ref_w_kin": last("ref_w_kin"),
    }


# ---------------------------------------------------------------------------
# scan-point construction (shared by the `scan` and `batch` subcommands)
# ---------------------------------------------------------------------------
def lattice_file_of(input_path) -> str:
    """The lattice file of a CLI input: a project's own, else the input itself (what a
    surrogate's weights folder is keyed by, ``registry.hash_lattice_file``)."""
    p = Path(input_path)
    if p.suffix.lower() == ".lgproj":
        from linac_gen.io.project import load_project
        return str(load_project(p).lattice_path)
    return str(p.resolve())


def _folder_list(text: str) -> list:
    return [p.strip() for p in str(text).split(",") if p.strip()]


def add_surrogates_argument(p, *, study: bool = True) -> None:
    """``--surrogates DIR[,DIR...]|auto`` of a single run, or of a study run through the scan
    pool (``study``), whose design lattice is checked first (one value, so it cannot take the
    input path for a folder)."""
    p.add_argument(
        "--surrogates", type=_folder_list, default=None, metavar="DIR[,DIR...]|auto",
        help="use surrogates" + (", where the design lattice with them agrees with the native "
                                 "run" if study else "")
             + ": in envelope runs the weights of single field maps (each DIR a set's folder or "
               "a folder of sets named by element, 'auto' the lattice's own weights folder), in "
               "multiparticle runs the networks of groups of superposed field maps (each DIR a "
               "network's folder or a folder of them, 'auto' where train-groups puts them); "
               "comma-separated")


def use_surrogates(points, design, folders, tag: str, quiet: bool = False) -> list:
    """The scan points ``points`` of a study with the surrogates of ``folders``, if they agree
    with the native run on its design run, the point ``design`` (``transport.study_spec``);
    prints what was decided, as ``[tag]`` (``quiet``: only why they are not used).  Each point
    registers them by itself, in a pool's worker and in this process alike
    (``ScanPoint.in_pool``): run them inside ``registry.kept()``."""
    import sys
    from dataclasses import replace

    from linac_gen.core.config import BeamConfig
    from linac_gen.parallel.scan_pool import worker_lattice
    from linac_gen.surrogates import registry
    from linac_gen.surrogates.transport import study_spec
    with registry.kept():
        registry.clear()
        check, spec, notes = study_spec(
            worker_lattice(design), BeamConfig(**design.beam_config), design.lattice_path,
            folders, mode=design.mode, env_solver=design.env_solver, point=design)
    for note in notes:
        print(f"[{tag}] surrogates: {note}", file=sys.stderr)
    if not (quiet and spec):
        print(f"[{tag}] {check.note}", file=sys.stderr if quiet else sys.stdout)
    return [replace(p, surrogates=spec, in_pool=True) for p in points] if spec else list(points)


def build_scan_point(input_path, *, beam_overrides=None, element_overrides=(),
                     sc_overrides=None, mode="mp", env_solver="matrix",
                     seed: int = 42, cli: dict | None = None,
                     tracewin_ini=None, notes: list | None = None, surrogates=None):
    """Resolve a CLI input + overrides into a :class:`ScanPoint`.

    Used by both ``scan`` (one point per swept value) and ``batch`` (one
    point per job).  ``cli`` may carry fixed ``nx`` / ``grid_extent`` /
    ``step1`` / ``step2`` / ``drift_single_push`` / ``backend`` /
    ``sc_method`` overrides; ``beam_overrides`` and
    ``sc_overrides`` are ``name=value`` dicts; ``element_overrides`` is an
    iterable of ``(selector, value)`` pairs.  ``tracewin_ini`` has the
    :func:`load_input` meaning (bare lattice only; the beam of the deck's
    TraceWin options file before ``beam_overrides`` are applied).  Notes of
    the space-charge resolution (a method replacing the project's settings)
    are appended to ``notes``, or issued as warnings when ``notes`` is None.
    ``surrogates`` (a ``surrogates.transport.SurrogateSpec``) is what a pool worker registers
    for the point: the weights the study's design check accepted.
    """
    from dataclasses import asdict
    from linac_gen.core.config import BeamConfig
    from linac_gen.core.step_config import StepConfig
    from linac_gen.parallel.scan_pool import ScanPoint

    cli = cli or {}
    p = Path(input_path)
    if p.suffix.lower() == ".lgproj":
        if tracewin_ini:
            raise ValueError(_TW_INI_PROJECT_MSG.format(name=p.name))
        from linac_gen.io.project import load_project
        proj = load_project(p)
        lattice_path, beam_cfg, conv = (
            proj.lattice_path, proj.beam, proj.convergence)
    else:
        lattice_path, conv = str(p.resolve()), {}
        beam_cfg = (beam_from_tracewin_ini(p, tracewin_ini) if tracewin_ini
                    else BeamConfig())

    # The beam a rigidity-less MAD8 deck is converted with: the project's,
    # captured BEFORE the --beam overrides (a scan over energy must not
    # rescale the magnets); none for a bare lattice (load_input refuses too).
    lattice_beam = asdict(beam_cfg) if p.suffix.lower() == ".lgproj" else {}
    apply_beam_overrides(beam_cfg, beam_overrides or {})
    note_tracewin_ini_overrides(tracewin_ini, beam_overrides)

    sd = StepConfig()
    step1 = float(_first(cli.get("step1"), conv.get("step1_per_m"),
                         sd.integration_steps_per_metre))
    step2 = float(_first(cli.get("step2"), conv.get("step2_per_m"),
                         sd.sc_steps_per_metre))
    single = _as_bool(_first(cli.get("drift_single_push"),
                             conv.get("drift_single_push"),
                             sd.drift_single_push))

    # The full space-charge configuration, resolved once here and carried
    # by the point: the worker rebuilds exactly this config, and builds and
    # checks it only when the point runs with space charge (mp, current >
    # 0), as before.  As before, only the grid size, extent and backend
    # (and now a method name) are read from ``cli``; a kernel choice
    # arrives through ``sc_overrides``.
    from linac_gen.pic import methods
    sc_cli = {k: cli.get(k)
              for k in ("nx", "grid_extent", "backend", "sc_method")}
    sc_cli["sc"] = dict(sc_overrides or {})
    sc_notes: list = [] if notes is None else notes
    sc_kw = methods.filled_kwargs(
        methods.resolve_sc_kwargs(conv, sc_cli, notes=sc_notes))
    if notes is None:
        import warnings
        for note in sc_notes:
            warnings.warn(f"space charge: {note}", stacklevel=2)

    return ScanPoint(
        lattice_path=lattice_path,
        beam_config=asdict(beam_cfg),
        nx=int(sc_kw["nx"]), grid_extent=float(sc_kw["grid_extent"]),
        step1=step1, step2=step2,
        seed=int(seed), use_gpu=str(sc_kw.get("use_gpu", "auto")),
        mode=mode, env_solver=env_solver,
        element_overrides=tuple(element_overrides),
        sc_overrides=tuple((k, v) for k, v in sc_kw.items()
                           if k not in ("nx", "grid_extent", "use_gpu")),
        drift_single_push=single,
        lattice_beam=lattice_beam,
        surrogates=surrogates or None,
        per_particle_momentum=momentum_for(conv),
        **rfq_settings(conv, cli),
    )


def _threads_value(text: str) -> str:
    from linac_gen.parallel.threads import parse_threads
    try:
        parse_threads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return text


def add_threads_argument(p: argparse.ArgumentParser) -> None:
    """``--threads N|all`` (see :mod:`linac_gen.parallel.threads`)."""
    p.add_argument(
        "--threads", metavar="N|all", type=_threads_value, default=None,
        help="CPU threads for the space-charge FFT, field maps and charge "
             "deposition (default: $HELIX_THREADS, else $OMP_NUM_THREADS, "
             "else every CPU).  Results are identical for any number.")


def threads_parent() -> argparse.ArgumentParser:
    """Parent parser that gives a subcommand ``--threads N|all``."""
    p = argparse.ArgumentParser(add_help=False)
    add_threads_argument(p)
    return p


_ONE_MATRIX_FROM_CLI = False
#: set by ``python -m linac_gen`` (the command-line parent): a project it loads sets the push.  Never in a worker
#: process or the GUI, which keep what they were given.
_APPLY_PROJECT_SETTINGS = False


def momentum_parent() -> argparse.ArgumentParser:
    """Parent parser that gives a subcommand ``--one-matrix`` (``linac_gen.core.momentum``)."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--one-matrix", action="store_true", dest="one_matrix",
                   help="push every particle through magnets and field maps with the reference particle's "
                        "matrix and beta, gamma, and static magnetic maps in the small-angle form, as HELIX "
                        "did before the per-particle push (default: each particle's own momentum, as TraceWin; "
                        "a project's per_particle_momentum: false does the same)")
    return p


def apply_momentum_arg(args) -> None:
    """Apply ``--one-matrix`` when it was given; a project loaded afterwards does not switch it back on."""
    global _ONE_MATRIX_FROM_CLI
    if getattr(args, "one_matrix", False):
        _ONE_MATRIX_FROM_CLI = True
        from linac_gen.core import momentum
        momentum.set_enabled(False)


def momentum_for(conv) -> bool:
    """The push a project's convergence settings ask for: --one-matrix wins, then the project's
    ``per_particle_momentum``, then the setting of this process (a scan or batch point carries it to its worker)."""
    if _ONE_MATRIX_FROM_CLI:
        return False
    value = (conv or {}).get("per_particle_momentum")
    if value is None:
        from linac_gen.core import momentum
        return momentum.enabled()
    return _as_bool(value)


def static_map_slopes_of(results_h5) -> str | None:
    """The equation of motion a multiparticle results file's particles had in static magnetic field maps (its
    ``provenance``): "exact" in the slopes or "small-angle" (--one-matrix, and HELIX up to 1.26.2, whose files do
    not name it); None: the file does not say which HELIX wrote it."""
    import h5py
    with h5py.File(results_h5, "r") as f:
        says = f["provenance"].attrs if "provenance" in f else {}
        return str(says.get("static_map_slopes", "small-angle")) if "linac_gen_version" in says else None


def mixed_static_map_slopes(what: str, input_path, results, *, conv=None, more: bool = False) -> tuple | None:
    """(what to say, the names of the results that are not like the others) when the finished multiparticle results of
    ``what`` (a study, a campaign) have not all the same equation of motion in static magnetic field maps
    (:func:`static_map_slopes_of`), or, with ``more`` runs about to be made, not the one those will have (``conv``: the
    project's convergence settings); None when they agree or the lattice of ``input_path`` has no such map.
    ``results``: (name, results file) pairs."""
    made: dict = {}
    for name, path in results:
        try:
            slopes = static_map_slopes_of(path)
        except OSError:                              # not readable: it says nothing
            continue
        if slopes is not None:
            made.setdefault(slopes, []).append(str(name))
    now = ("exact" if momentum_for(conv) else "small-angle") if more else None
    if len(set(made) | ({now} if now else set())) < 2 or not made or not _has_static_magnetic_map(input_path):
        return None
    odd = [q for q in made if q != now] if now else ["small-angle"]
    names = [name for q in odd for name in made[q]]
    listed = ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")
    return (f"{what}: {len(names)} of its finished multiparticle runs took the static magnetic field maps with the "
            f"{odd[0]} equation of motion ({listed}), {'the runs to be made take' if now else 'the others took'} the "
            f"{now or 'exact'} one: they do not belong together.  (Small angles: HELIX up to 1.26.2, and "
            "--one-matrix.)"), names


def _has_static_magnetic_map(input_path) -> bool:
    """Whether the lattice has a straight field map, alone or in a cluster, with a static magnetic field."""
    from linac_gen.elements.field_map import has_static_b
    from linac_gen.elements.superposed_field_map import SuperposedFieldMap
    for el in load_input(input_path)[0].elements:
        fd = getattr(el, "field_data", None)
        if (el._static_b if isinstance(el, SuperposedFieldMap)
                else fd is not None and has_static_b(getattr(fd, "channels", ()))):
            return True
    return False


def apply_momentum_setting(conv) -> None:
    """A project's ``per_particle_momentum`` (its convergence settings), unless ``--one-matrix`` was given.  A
    project without the key leaves the setting as it is (on, unless the environment says otherwise)."""
    if _ONE_MATRIX_FROM_CLI:
        return
    value = (conv or {}).get("per_particle_momentum")
    if value is None:
        return
    from linac_gen.core import momentum
    momentum.set_enabled(_as_bool(value))


def apply_threads_arg(args) -> None:
    """Apply ``--threads`` when it was given."""
    value = getattr(args, "threads", None)
    if value is not None:
        from linac_gen.parallel.threads import set_threads
        set_threads(value)


def make_console_encoding_safe() -> None:
    """Degrade non-encodable console characters instead of crashing.

    CLI reports contain arrows/box glyphs outside cp1252; on a stock
    Windows console (locale cp1252) printing them raised
    UnicodeEncodeError (external Windows report, issue 3).  On utf-8
    platforms the error handler is never consulted, so output is
    unchanged there.
    """
    import sys as _sys
    for stream in (_sys.stdout, _sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if reconf is not None:
            try:
                reconf(errors="replace")
            except Exception:                                # noqa: BLE001
                pass


def cpp_kernels_built() -> bool:
    """Cheap probe: was the C++ PIC extension built for this install?

    Uses find_spec so neither torch nor the kernels are imported — safe
    at CLI/GUI startup.  A no-compiler install degrades to the pure-
    Python PIC path silently (~20x slower; external Windows report,
    issue 18): callers surface this ONCE so users learn why runs crawl.
    """
    import importlib.util
    try:
        return importlib.util.find_spec("linac_gen._pic_kernels") is not None
    except (ImportError, ValueError):                        # broken pkg
        return False


def warn_if_no_cpp_kernels() -> None:
    """One stderr line when the C++ PIC kernels are missing (CLI)."""
    if not cpp_kernels_built():
        import sys as _sys
        print("[linac_gen] C++ PIC kernels not built — using the pure-"
              "Python space-charge path (~20x slower). Rebuild with "
              "`pip install -e .` (needs a C++ compiler) to regain speed.",
              file=_sys.stderr)
