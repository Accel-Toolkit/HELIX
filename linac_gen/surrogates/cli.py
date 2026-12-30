"""HELIX surrogate-element CLI (M5).

Single field maps (:mod:`linac_gen.surrogates.training`,
:mod:`linac_gen.surrogates.compare`), in envelope runs:

* ``train``        — train a surrogate for one element of a lattice.
* ``compare``      — baseline vs. surrogate-enabled envelope diff.
* ``run-envelope`` — run the envelope once with surrogates engaged.

Groups of superposed field maps (:mod:`linac_gen.surrogates.groups`), in
multiparticle runs; each takes a project or a lattice file, like
``python -m linac_gen run``:

* ``groups``         — the groups of a lattice, their maps and networks.
* ``train-groups``   — train a network for each group.
* ``compare-groups`` — a run with the networks against the field maps.

Invoke with::

    python -m linac_gen.surrogates.cli <subcommand> [options]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Default initial Twiss for the PIP-II MEBT entry (H-, 2.12 MeV).  Used by
# the compare and run-envelope subcommands when --beam-config is not
# supplied; override via the per-arg flags if your lattice is different.
_MEBT_INIT_TWISS = {
    "alpha_x": 1.228,    "beta_x": 0.316,    "emit_x_n": 0.21,
    "alpha_y": -0.095394, "beta_y": 0.113,   "emit_y_n": 0.21,
    "alpha_z": 0.0,      "beta_z": 819.05492, "emit_z": 0.06231832,
}


def _format_scope(scope) -> str:
    """One-line human summary of a Scope (input_names / input_lo /
    input_hi — the actual dataclass fields)."""
    try:
        return ", ".join(
            f"{name}∈[{float(lo):.4g}, {float(hi):.4g}]"
            for name, lo, hi in zip(scope.input_names,
                                    scope.input_lo, scope.input_hi))
    except Exception:                                       # noqa: BLE001
        return "(unreadable scope)"


def _resolve_element(lattice, key: str):
    """Find an element by name or 0-based index."""
    try:
        return lattice.elements[int(key)]
    except (ValueError, IndexError):
        pass
    for elem in lattice.elements:
        if elem.name == key:
            return elem
    raise SystemExit(f"element '{key}' not found in lattice "
                     f"(by name or index)")


def _build_ref(species: str, w_kin_mev: float, frequency_mhz: float):
    from linac_gen.core.reference import ReferenceParticle
    from linac_gen.distributions.factory import SPECIES_MAP
    if species not in SPECIES_MAP:
        raise SystemExit(f"unknown species {species!r} (one of {', '.join(sorted(SPECIES_MAP))})")
    return ReferenceParticle(species=SPECIES_MAP[species], w_kin=w_kin_mev,
                              frequency=frequency_mhz)


def _load_weights(lattice, dirs) -> list:
    """``(weights_dir, mlp, meta, element)`` for each weights folder whose element is in
    the lattice; a line on stderr for each one that is not."""
    from linac_gen.surrogates.training import load_surrogate
    out = []
    for w in dirs:
        mlp, meta = load_surrogate(Path(w))
        element = next((e for e in lattice.elements if e.name == meta.element_key), None)
        if element is None:
            print(f"warning: surrogate '{meta.element_key}' (from {w}) "
                  f"not in lattice; skipping", file=sys.stderr)
            continue
        out.append((Path(w), mlp, meta, element))
    return out


def _beam_species(asked: str | None, loaded) -> str:
    """The species to run: the one asked for, else the one the weights record (a file that
    records none counts as H⁻), else H⁻.  Weights for several species need ``--species``.
    Each weight that cannot engage for the beam says so on stderr."""
    from linac_gen.distributions.factory import SPECIES_MAP
    trained = sorted({meta.trained_species for _w, _m, meta, _e in loaded if meta.trained_species})
    if asked is None:
        if len(trained) > 1:
            raise SystemExit(f"the weights are for several species ({', '.join(trained)}): "
                             "name the beam's with --species")
        asked = trained[0] if trained else "H-"
        if asked not in SPECIES_MAP:
            raise SystemExit(f"the weights are for {asked!r}, a species HELIX has no reference "
                             f"particle for: name the beam with --species "
                             f"(one of {', '.join(sorted(SPECIES_MAP))})")
    for w, _mlp, meta, _e in loaded:
        if meta.trained_species and meta.trained_species != asked:
            print(f"warning: surrogate '{meta.element_key}' (from {w}) is for "
                  f"{meta.trained_species} and the beam is {asked}: it will not engage",
                  file=sys.stderr)
    return asked


def _build_default_init_twiss(ref, alpha_x: float, beta_x: float,
                               emit_x_n: float, alpha_y: float,
                               beta_y: float, emit_y_n: float,
                               alpha_z: float, beta_z: float,
                               emit_z: float) -> dict:
    bg = max(float(ref.bg), 1e-9)
    return dict(
        alpha_x=alpha_x, beta_x=beta_x, emit_x=emit_x_n / bg,
        alpha_y=alpha_y, beta_y=beta_y, emit_y=emit_y_n / bg,
        alpha_z=alpha_z, beta_z=beta_z, emit_z=emit_z,
    )


# ---------------------------------------------------------------------------
def _cmd_train(args) -> int:
    """Train a FieldMap3D surrogate (envelope-mode 6x6 matrix)."""
    from linac_gen.elements.field_map_3d import FieldMap3D
    from linac_gen.io.tracewin_parser import parse_tracewin
    from linac_gen.surrogates import registry
    from linac_gen.surrogates.training import train_surrogate_for_element, weights_folder

    lat, _ = parse_tracewin(args.lattice)
    element = _resolve_element(lat, args.element)
    if not isinstance(element, FieldMap3D):
        raise SystemExit(
            f"element '{args.element}' is {type(element).__name__}, "
            f"not FieldMap3D (only FieldMap3D supported in M2)")

    hidden_dims = tuple(int(h) for h in args.hidden.split(","))
    w_lo, w_hi = (float(v) for v in args.w_kin_range.split(","))
    ke0 = float(element.ke)
    phase0 = float(element.phase)
    param_ranges = {
        "ke": (ke0 * (1.0 - args.ke_rel), ke0 * (1.0 + args.ke_rel)),
        "phase": (phase0 - args.phase_rel_deg, phase0 + args.phase_rel_deg),
    }

    ref_template = _build_ref(args.species, args.ref_w_kin, args.frequency)
    lattice_hash = registry.hash_lattice_file(args.lattice)
    out_dir = (Path(args.out) if args.out
               else weights_folder(lattice_hash, ref_template.species.name) / element.name)

    print(f"Training surrogate for element '{element.name}'  "
          f"({args.samples} samples, {args.epochs} epochs, {ref_template.species.name})")
    print(f"  ke      range: [{param_ranges['ke'][0]:.4f}, "
          f"{param_ranges['ke'][1]:.4f}]")
    print(f"  phase   range: [{param_ranges['phase'][0]:.1f}, "
          f"{param_ranges['phase'][1]:.1f}] deg")
    print(f"  w_kin   range: [{w_lo}, {w_hi}] MeV")
    print(f"  out_dir:       {out_dir}")

    _, meta = train_surrogate_for_element(
        element=element,
        ref_template=ref_template,
        n_samples=args.samples,
        ref_w_kin_range=(w_lo, w_hi),
        param_ranges=param_ranges,
        hidden_dims=hidden_dims,
        activation="silu",
        epochs=args.epochs,
        lr=3e-3,
        batch_size=min(64, max(8, args.samples // 8)),
        val_frac=0.2,
        seed=args.seed,
        out_dir=out_dir,
        lattice_hash=lattice_hash,
        element_key=element.name,
        verbose=True,
        n_workers=args.workers,
    )
    print(f"\nval MAPE: {meta.val_mape:.4e}")
    print(f"saved:    {out_dir}")
    return 0


def _cmd_compare(args) -> int:
    """Baseline vs surrogate-enabled envelope diff."""
    from linac_gen.io.tracewin_parser import parse_tracewin
    from linac_gen.surrogates.base import SurrogateFieldMap
    from linac_gen.surrogates.compare import (
        compare_envelope, plot_compare_report,
    )

    lat, _ = parse_tracewin(args.lattice)

    loaded = _load_weights(lat, args.weights)
    surrogates = []
    for weights_dir, mlp, meta, element in loaded:
        surr = SurrogateFieldMap(element, mlp, meta)
        surr.weights_dir = str(weights_dir)     # provenance: weights hash
        surrogates.append(surr)
        print(f"loaded surrogate '{meta.element_key}' "
              f"(val MAPE {meta.val_mape:.2e})")

    ref = _build_ref(_beam_species(args.species, loaded), args.ref_w_kin, args.frequency)
    twiss = _build_default_init_twiss(
        ref,
        alpha_x=args.alpha_x, beta_x=args.beta_x, emit_x_n=args.emit_x_n,
        alpha_y=args.alpha_y, beta_y=args.beta_y, emit_y_n=args.emit_y_n,
        alpha_z=args.alpha_z, beta_z=args.beta_z, emit_z=args.emit_z,
    )

    print(f"\nRunning baseline vs surrogate-enabled envelope...")
    report = compare_envelope(lat, ref, twiss, current=args.current,
                              surrogates=surrogates)
    print()
    print(report.summary_text())

    if args.out:
        path = plot_compare_report(report, args.out)
        print(f"\nplot saved to: {path}")
    return 0


def _cmd_register_multi(args) -> int:
    """Register a single trained surrogate under N element names.

    Use case: a cryomodule of cavities all backed by the same field
    file, with different per-element settings.  The weights answer for
    an element only where its settings are theirs: its inputs within
    the trained range, every other setting (``kb`` when only ``ke`` and
    ``phase`` were swept, say) equal to what they hold
    (``SurrogateFieldMap._settings_reason``).  So one set serves the
    cavities whose held settings equal the training cavity's; for the
    others this prints a WARN with the setting, and they run native --
    train with that setting (or ``scale``) as an input to share it.
    TRACKING looks surrogates
    up by element name (last registration wins) GUARDED by the element
    in hand (identity / structural fingerprint; a same-named element
    from a different lattice is skipped with a warning), so each
    element name needs an explicit registration; the lattice hash only
    scopes weight paths and GUI bookkeeping.

    Quick check before registering: the trained metadata's scope is
    printed alongside each element's current ``(ke, phase)`` so the
    user can spot OOD risks before they bite at match time.
    """
    from linac_gen.io.tracewin_parser import parse_tracewin
    from linac_gen.surrogates import registry
    from linac_gen.surrogates.base import SurrogateFieldMap
    from linac_gen.surrogates.registry import hash_lattice_file
    from linac_gen.surrogates.training import load_surrogate

    src = Path(args.source)
    if not (src / "weights.pt").is_file():
        print(f"error: source '{src}' is not a saved surrogate "
              f"(no weights.pt).", file=sys.stderr)
        return 1
    mlp, meta = load_surrogate(src)

    lat, _ = parse_tracewin(args.lattice)
    lattice_hash = hash_lattice_file(args.lattice)
    print(f"lattice hash: {lattice_hash[:16]}", file=sys.stderr)
    print(f"source surrogate: {src.resolve()}", file=sys.stderr)
    # (The old f-string read meta.scope.w_kin_lo — an attribute Scope
    # never had — and crashed with AttributeError before registering
    # anything.)
    print(f"  scope: {_format_scope(meta.scope)}", file=sys.stderr)

    n_ok = 0
    n_skip = 0
    n_native = 0
    for name in args.names:
        element = next((e for e in lat.elements if e.name == name), None)
        if element is None:
            print(f"  SKIP {name}: not in lattice", file=sys.stderr)
            n_skip += 1
            continue
        try:
            surr = SurrogateFieldMap(element, mlp, meta)
            surr.weights_dir = str(src)         # provenance: weights hash
        except Exception as exc:    # noqa: BLE001
            print(f"  SKIP {name}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            n_skip += 1
            continue
        registry.register(surr, lattice_hash, element_key=name)
        # Cosmetic: log this element's current params alongside the
        # surrogate's trained range, so OOD risk is visible at a glance.
        info_bits = []
        for attr in ("ke", "kb", "phase"):
            if hasattr(element, attr):
                info_bits.append(f"{attr}={float(getattr(element, attr)):+.4g}")
        info = "  " + " ".join(info_bits) if info_bits else ""
        held = surr._settings_reason()
        if held is not None:
            # registered, but its weights hold another setting: every query refuses
            print(f"  WARN {name}{info}: runs native — {held[1]}", file=sys.stderr)
            n_native += 1
        else:
            print(f"  OK   {name}{info}", file=sys.stderr)
        n_ok += 1

    print(f"registered {n_ok} of {len(args.names)} requested "
          f"(skipped {n_skip}"
          + (f"; {n_native} run native: a setting their weights hold differs" if n_native
             else "") + ")", file=sys.stderr)
    # Honesty: the registry is an in-process singleton and this CLI
    # process exits right here — nothing is persisted.
    print("note: registration is IN-PROCESS only (no persistence); "
          "as a standalone command this only VALIDATES that the "
          "surrogate loads and which named elements it answers for.  For runs, "
          "register from the GUI Surrogates tab or call "
          "linac_gen.surrogates.registry.register() in the same "
          "process as the tracking.", file=sys.stderr)
    return 0 if n_ok > 0 else 1


def _cmd_run_envelope(args) -> int:
    """Run the envelope once with the given surrogates engaged."""
    from linac_gen.io.tracewin_parser import parse_tracewin
    from linac_gen.surrogates import registry
    from linac_gen.surrogates.base import SurrogateFieldMap
    from linac_gen.tracking.envelope import EnvelopeSolver

    lat, _ = parse_tracewin(args.lattice)

    loaded = _load_weights(lat, args.use_surrogates)
    species = _beam_species(args.species, loaded)
    n_registered = 0
    for weights_dir, mlp, meta, element in loaded:
        surr = SurrogateFieldMap(element, mlp, meta)
        surr.weights_dir = str(weights_dir)     # provenance: weights hash
        registry.register(surr)
        n_registered += 1
        print(f"registered surrogate '{meta.element_key}' "
              f"(val MAPE {meta.val_mape:.2e})")
    print(f"\nregistered {n_registered} surrogates total.")

    ref = _build_ref(species, args.ref_w_kin, args.frequency)
    twiss = _build_default_init_twiss(
        ref,
        alpha_x=args.alpha_x, beta_x=args.beta_x, emit_x_n=args.emit_x_n,
        alpha_y=args.alpha_y, beta_y=args.beta_y, emit_y_n=args.emit_y_n,
        alpha_z=args.alpha_z, beta_z=args.beta_z, emit_z=args.emit_z,
    )
    res = EnvelopeSolver(lat, ref, twiss, current=args.current).run()
    print(f"\nEnd-of-line:  "
          f"sigma_x={res.sigma_x[-1]:.4f} mm  "
          f"sigma_y={res.sigma_y[-1]:.4f} mm  "
          f"W={res.ref_w_kin[-1]:.4f} MeV  "
          f"sigma_phi={res.sigma_phi[-1]:.3f} deg")
    nn_calls = sum(
        getattr(registry.get(lh, ek), "nn_calls", 0) or 0
        for (lh, ek) in registry.list_registered())
    print(f"NN full-element queries: {nn_calls}")
    if n_registered and nn_calls == 0:
        print("note: surrogates registered but never queried — at "
              "current > 0 the envelope slice-walks FieldMaps with RK4; "
              "surrogates serve the full-element matrix at current = 0 "
              "only (or every query fell outside the trained scope)")
    return 0


# ---- groups of superposed field maps ----------------------------------------
def _add_deck_args(p) -> None:
    """The input of the commands for groups, and what of it can be changed, as for ``run``."""
    from linac_gen.cli import common
    p.add_argument("input", help="a .lgproj project or a lattice file")
    common.add_tracewin_ini_argument(p)
    p.add_argument("--energy", type=float, help="kinetic energy (MeV)")
    p.add_argument("--current", type=float, help="beam current (mA)")
    p.add_argument("--freq", type=float, help="beam frequency (MHz)")
    p.add_argument("--species", help="proton / deuteron / H- / electron")
    p.add_argument("--beam", action="append", default=[], metavar="NAME=VALUE",
                   help="generic beam-config override (repeatable)")
    p.add_argument("--set", action="append", default=[], dest="set_", metavar="ELEM.attr=VALUE",
                   help="element-parameter override (repeatable)")
    p.add_argument("--step1", type=float,
                   help="integration steps / metre: a network is for the steps of its training")
    p.add_argument("--step2", type=float, help="space-charge kicks / metre (the same)")
    p.add_argument("--dir", default=None, dest="root",
                   help="the folder of the networks (default linac_gen/surrogates/weights/groups "
                        "in the working directory, where --surrogates auto looks)")
    p.add_argument("--groups", default=None, metavar="NAME[,NAME...]",
                   help="only these groups (default: all)")


def _load_deck(args):
    """``(lattice, beam config, project settings)`` as ``run`` has them, the lattice with its
    step setting."""
    import math

    from linac_gen.cli import common
    from linac_gen.core.particle import SPECIES_BY_NAME
    for what, v, least in (("--energy", args.energy, "more than zero"), ("--freq", args.freq, "more than zero"),
                           ("--current", args.current, "zero or more"), ("--step1", args.step1, "more than zero"),
                           ("--step2", args.step2, "more than zero")):
        if v is not None and not (math.isfinite(v) and (v > 0.0 or v == 0.0 and least.startswith("zero"))):
            raise ValueError(f"{what} {v:g}: a number, {least}")
    if args.species is not None and args.species not in SPECIES_BY_NAME:
        raise ValueError(f"--species {args.species}: one of {', '.join(SPECIES_BY_NAME)}")
    lattice, config, conv = common.load_input(args.input, tracewin_ini=args.tracewin_ini)
    beam = {k: v for k, v in (("energy", args.energy), ("current", args.current),
                              ("frequency", args.freq), ("species", args.species)) if v is not None}
    beam.update(common.parse_assignments(args.beam))
    common.apply_beam_overrides(config, beam)
    common.note_tracewin_ini_overrides(args.tracewin_ini, beam)
    for item in args.set_:
        selector, sign, value = item.partition("=")
        if not sign:
            raise ValueError(f"--set expects ELEM.attr=VALUE, got '{item}'")
        common.apply_element_override(lattice, selector.strip(), value.strip())
    common.apply_fieldmap_settings(conv, {})
    lattice.step_config = common.make_step_config(conv, {"step1": args.step1, "step2": args.step2})
    return lattice, config, conv


def _group_names(args) -> set:
    names = {q.strip() for q in (args.groups or "").split(",") if q.strip()}
    if args.groups and not names:
        raise ValueError(f"--groups {args.groups}: no name of a group")
    return names


def _known(names, groups) -> None:
    unknown = sorted(set(names) - set(groups))
    if unknown:
        raise ValueError(f"{', '.join(unknown)}: no group of superposed maps of this lattice that a "
                         "network can be trained for")


def _places(args, lattice, config) -> list:
    from linac_gen.cli.common import build_ref
    from linac_gen.surrogates.group_training import places_of
    places = places_of(lattice, build_ref(config))
    if args.groups:
        names = _group_names(args)
        _known(names, [p.group.name for p in places])
        places = [p for p in places if p.group.name in names]
    return places


def _cmd_groups(args) -> int:
    """The groups of superposed field maps of a lattice and their networks."""
    from linac_gen.cli.common import build_ref
    from linac_gen.surrogates.group_training import kind_of, states_of
    from linac_gen.surrogates.groups import errors_text
    lattice, config, _conv = _load_deck(args)
    states = states_of(lattice, build_ref(config), args.root)
    if args.groups:
        names = _group_names(args)
        _known(names, [q.group.name for q in states])
        states = [q for q in states if q.group.name in names]
    for q in states:
        e = q.group
        print(f"{e.name}  (element {q.index}, {e.length:.1f} mm, {len(e.children)} maps)")
        print("  maps:    " + ", ".join(f"{c.name} ({kind_of(c) or 'no field'})" for _z, c in e.children))
        print("  network: " + (
            f"none possible: {q.why}" if q.place is None else
            f"largest error: {errors_text(q.network)}; {q.network.folder}"
            if q.network is not None else q.why or "none: train-groups"))
    print(f"{len(states)} group{'s' * (len(states) != 1)} of superposed field maps" if states else
          "no group of superposed field maps in this lattice")
    return 0


def _named(items, what: str) -> dict:
    out = {}
    for item in items:
        name, sign, span = item.partition("=")
        low, colon, high = span.partition(":")
        if not (sign and colon):
            raise ValueError(f"{what} expects NAME=LOW:HIGH, got '{item}'")
        if name.strip() in out:
            raise ValueError(f"{what} {name.strip()} is given twice")
        try:
            out[name.strip()] = (float(low), float(high))
        except ValueError:
            raise ValueError(f"{what} expects NAME=LOW:HIGH, got '{item}'") from None
    return out


def _cmd_train_groups(args) -> int:
    """Train a network for every group of superposed field maps of a lattice.  1 when a group is
    left without one."""
    import time
    from dataclasses import replace

    from linac_gen.surrogates.group_training import (
        SEEDS,
        Ranges,
        add_beam,
        check_ranges,
        find_network,
        kept_networks,
        loose_ties,
        stands_for,
        train_groups,
        unknown_maps,
    )
    from linac_gen.surrogates.groups import errors_text
    for what, given, least in (("--samples", args.samples, 10), ("--epochs", args.epochs, 1),
                               ("--seed", args.seed, 0)):
        if given is not None and given < least:
            raise ValueError(f"{what} {given}: at least {least}")
    if args.seed >= SEEDS:
        raise ValueError(f"--seed {args.seed}: below {SEEDS}")
    for what, given in (("--magnets", args.magnets), ("--cavities", args.cavities)):
        if not 0.1 <= given <= 99.9:
            raise ValueError(f"{what} {given:g}: from 0.1 to 99.9 per cent")
    lattice, config, _conv = _load_deck(args)
    ranges = Ranges(magnets=args.magnets / 100.0, cavities=args.cavities / 100.0,
                    phase_deg=args.phase, between_deg=args.between,
                    corrector_mrad=args.corrector_mrad, corrector_factor=args.corrector_factor,
                    energy_MeV=args.energy_range, radius_mm=args.radius,
                    limits=_named(args.limit, "--limit"),
                    tied=tuple(tuple(q.strip() for q in t.split(",") if q.strip()) for t in args.tie))
    places = _places(args, lattice, config)
    if not places:
        print("no group of superposed field maps in this lattice that a network can stand for",
              file=sys.stderr)
        return 1
    unknown = unknown_maps(places, ranges)
    if unknown:
        raise ValueError(f"{', '.join(unknown)}: no field map of the groups to train (see the command groups)")
    for p in places:
        check_ranges(p, ranges)                    # (a range or a tie that cannot be is said before the training)
    for tie in loose_ties(places, ranges):
        print(f"note: {', '.join(tie)} are in different groups, so each is varied by itself, which "
              "covers what they do together", file=sys.stderr)
    if not args.again:
        kept, wanted = kept_networks(args.root), []
        for p in places:
            network, _why = find_network(p, kept=kept)
            if network is None:
                wanted.append(p)
            else:
                print(f"{p.group.name}: has a network already ({network.folder})")
        places = wanted
        if not places:
            print("nothing to train (--again trains them once more)")
            return 0
    there = {c.name for p in places for _z, c in p.group.children}         # (not of groups that have a network)
    ties = (tuple(n for n in t if n in there) for t in ranges.tied)
    ranges = replace(ranges, limits={n: r for n, r in ranges.limits.items() if n in there},
                     tied=tuple(t for t in ties if len(t) > 1))
    wrong = add_beam(places, lattice, config)
    if wrong:
        print(f"note: no beam sizes from an envelope run ({wrong}): the networks are tested with "
              "round beams of a quarter of the trained distance from the axis", file=sys.stderr)
    print(f"training networks for {len(places)} group{'s' * (len(places) != 1)}: "
          f"{', '.join(p.group.name for p in places)}",
          flush=True)
    t0, last = time.time(), [time.time()]

    def tell(parts):
        if not args.quiet and time.time() - last[0] > 15.0:
            last[0] = time.time()
            print(f"  {time.time() - t0:5.0f} s: " + "  ".join(
                f"{p.group.name} {100 * q:.0f} %" for p, q in zip(places, parts, strict=True)),
                flush=True)

    options = {k: v for k, v in (("samples", args.samples), ("epochs", args.epochs)) if v is not None}
    try:
        done = train_groups(places, ranges, workers=args.workers, root=args.root, progress=tell,
                            seed=args.seed, **options)
    except KeyboardInterrupt:
        print("stopped; networks that were ready are kept", file=sys.stderr)
        return 130
    bad, without = 0, 0
    for p, network, why in done:
        name = p.group.name
        failed = None if network is None else network.meta.get("failed")
        if network is None:
            print(f"{name}: no network: {why}")
        else:
            print(f"{name}: largest error: {errors_text(network)}; {network.folder}")
        if network is None or failed:
            bad += 1
            before, _why = find_network(p, args.root)            # (a failed one does not replace it)
            without += before is None
            if failed:
                print(f"  not used: {failed}")
            print("  the group keeps its field maps" if before is None else
                  f"  the group has the network in {before.folder}")
            continue
        beams = network.meta["test"].get("beam") or {}
        part = beams.get("through_maps", 0) / max(beams.get("settings", 0) * beams.get("particles", 0), 1)
        if part > 0.01:
            print(f"  {100 * part:.0f} % of its test's particles went through the field maps "
                  "somewhere: they reach beyond the trained range")
        apart = stands_for(network, p)
        if apart:
            print(f"  as the lattice stands the group goes through its field maps: {apart}")
    print(f"{len(done) - bad} of {len(done)} networks can be used; {time.time() - t0:.0f} s")
    return 1 if without else 0


def _cmd_compare_groups(args) -> int:
    """A multiparticle run with the networks of the groups of superposed maps against the same
    run through the field maps.  1 when no group used a network."""
    from linac_gen.cli import common
    from linac_gen.surrogates import registry
    from linac_gen.surrogates.compare import compare_groups, plot_compare_groups
    from linac_gen.surrogates.groups import is_group, outside_held
    from linac_gen.surrogates.transport import load_networks
    if args.n_particles < 100:
        raise ValueError(f"--n-particles {args.n_particles}: at least 100")
    lattice, config, conv = _load_deck(args)
    config.n_particles = args.n_particles
    cli = {"nx": args.nx, "sc_method": args.sc_method, "sc": common.parse_assignments(args.sc)}
    common.check_sc_choice(cli, conv)
    with registry.kept(), outside_held(args.outside_range):
        registry.clear()
        if args.groups:
            _known(_group_names(args), [e.name for e in lattice.elements if is_group(e)])
        for note in load_networks(lattice, config, [args.root or "auto"]):
            print(f"note: {note}", file=sys.stderr)
        if args.groups:
            for name in set(registry.list_groups()) - _group_names(args):
                registry.unregister_group(name)
        if not registry.list_groups():
            print(f"no group of {args.groups or 'this lattice'} has a network that stands for it: "
                  "train-groups", file=sys.stderr)
            return 1
        report = compare_groups(lattice, config, sc_config=common.make_sc_config(config, conv, cli),
                                seed=args.seed)
    print(report.summary_text())
    if not report.used():
        return 1
    if args.out:
        print(f"figure: {plot_compare_groups(report, args.out, Path(args.input).name)}")
    return 0


# ---------------------------------------------------------------------------
def _add_common_beam_args(p, defaults):
    p.add_argument("--species", choices=("H-", "proton", "deuteron", "electron"), default=None,
                   help="the beam's species (default: the one the weights record; a "
                        "file that records none counts as H-)")
    p.add_argument("--ref-w-kin", type=float, default=2.12,
                   help="reference particle kinetic energy (MeV)")
    p.add_argument("--frequency", type=float, default=162.5,
                   help="reference RF frequency (MHz)")
    p.add_argument("--alpha-x", type=float, default=defaults["alpha_x"])
    p.add_argument("--beta-x", type=float, default=defaults["beta_x"])
    p.add_argument("--emit-x-n", type=float, default=defaults["emit_x_n"])
    p.add_argument("--alpha-y", type=float, default=defaults["alpha_y"])
    p.add_argument("--beta-y", type=float, default=defaults["beta_y"])
    p.add_argument("--emit-y-n", type=float, default=defaults["emit_y_n"])
    p.add_argument("--alpha-z", type=float, default=defaults["alpha_z"])
    p.add_argument("--beta-z", type=float, default=defaults["beta_z"])
    p.add_argument("--emit-z", type=float, default=defaults["emit_z"])
    p.add_argument("--current", type=float, default=0.0,
                   help="beam current in mA (for envelope SC).  0 (the "
                        "default) engages registered surrogates on the "
                        "full-element matrix; > 0 exercises the RK4 "
                        "slice walk — zero NN queries and zero diff "
                        "expected")


def main(argv=None) -> int:
    from linac_gen.cli.common import make_console_encoding_safe
    make_console_encoding_safe()     # ∈ in scope strings kills cp1252 consoles
    from linac_gen.cli.common import add_threads_argument, apply_threads_arg
    parser = argparse.ArgumentParser(
        prog="linac_gen.surrogates",
        description="HELIX surrogate-element CLI (M5).")
    add_threads_argument(parser)
    sub = parser.add_subparsers(dest="cmd", required=True)

    # -- train ----------------------------------------------------------
    p_train = sub.add_parser(
        "train", help="train a FieldMap3D surrogate for one element")
    p_train.add_argument("--lattice", required=True,
                          help="TraceWin .dat file")
    p_train.add_argument("--element", required=True,
                          help="element name or 0-based index")
    p_train.add_argument("--samples", type=int, default=200,
                          help="LHS samples (smoke: 200, production: 5000)")
    p_train.add_argument("--epochs", type=int, default=40)
    p_train.add_argument("--hidden", default="64,64",
                          help="hidden dims, comma-separated")
    p_train.add_argument("--w-kin-range", default="2.0,2.5",
                          help="ref kinetic energy MeV range (lo,hi)")
    p_train.add_argument("--ke-rel", type=float, default=0.20,
                          help="ke fractional sweep range")
    p_train.add_argument("--phase-rel-deg", type=float, default=20.0,
                          help="phase sweep range deg")
    p_train.add_argument("--ref-w-kin", type=float, default=2.12)
    p_train.add_argument("--frequency", type=float, default=162.5)
    p_train.add_argument("--species", choices=("H-", "proton", "deuteron", "electron"), default="H-",
                         help="the species the maps are sampled with (default H-); "
                              "another species' weights go to <hash16>_<species>/")
    p_train.add_argument("--out", default=None)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument(
        "--workers", type=int, default=1,
        help="CPU worker processes for data generation "
             "(default 1 = serial; >=2 uses multiprocessing.spawn).")
    p_train.set_defaults(fn=_cmd_train)

    # -- compare --------------------------------------------------------
    p_compare = sub.add_parser(
        "compare", help="baseline vs surrogate-enabled envelope diff")
    p_compare.add_argument("--lattice", required=True)
    p_compare.add_argument("--weights", nargs="+", required=True,
                            help="surrogate weights directories")
    p_compare.add_argument("--out", default=None,
                            help="optional PNG output path")
    _add_common_beam_args(p_compare, _MEBT_INIT_TWISS)
    p_compare.set_defaults(fn=_cmd_compare)

    # -- run-envelope ---------------------------------------------------
    p_run = sub.add_parser(
        "run-envelope", help="run envelope with surrogates engaged")
    p_run.add_argument("--lattice", required=True)
    p_run.add_argument("--use-surrogates", nargs="*", default=[],
                       help="weights directories to register")
    _add_common_beam_args(p_run, _MEBT_INIT_TWISS)
    p_run.set_defaults(fn=_cmd_run_envelope)

    # -- register-multi -------------------------------------------------
    p_multi = sub.add_parser(
        "register-multi",
        help="register one trained surrogate under multiple element "
             "names (e.g. share one HWR-cavity surrogate across all 8 "
             "cavities in the cryomodule).  Useful when the underlying "
             ".map file is the same and the per-element operating "
             "ranges overlap.")
    p_multi.add_argument("--source", required=True,
                          help="weights directory of an already-trained "
                               "surrogate (the one to share).")
    p_multi.add_argument("--lattice", required=True,
                          help="TraceWin .dat -- used to compute the "
                               "lattice hash for weight-path/GUI "
                               "bookkeeping (tracking resolves "
                               "surrogates by element name, last "
                               "registration wins, guarded against "
                               "cross-lattice name collisions by an "
                               "element identity/fingerprint check).")
    p_multi.add_argument("--names", nargs="+", required=True,
                          help="element names under which to register "
                               "this surrogate.")
    p_multi.set_defaults(fn=_cmd_register_multi)

    # -- groups of superposed field maps ----------------------------------
    p_groups = sub.add_parser(
        "groups", help="the groups of superposed field maps of a lattice and their networks")
    _add_deck_args(p_groups)
    p_groups.set_defaults(fn=_cmd_groups)

    p_tg = sub.add_parser(
        "train-groups", help="train a network for every group of superposed field maps, for "
                             "multiparticle runs")
    _add_deck_args(p_tg)
    p_tg.add_argument("--workers", type=int, default=None,
                      help="processes, one group each (default: the threads setting less two)")
    p_tg.add_argument("--again", action="store_true",
                      help="also the groups that have a network")
    p_tg.add_argument("--samples", type=int, default=None,
                      help="random settings, 10 or more (default 1000, and 1500 more per cavity)")
    p_tg.add_argument("--epochs", type=int, default=None, help="(default 500)")
    p_tg.add_argument("--seed", type=int, default=0)
    p_tg.add_argument("--magnets", type=float, default=20.0,
                      help="range of quadrupoles and solenoids: +- this many per cent of the "
                           "lattice's value (default 20)")
    p_tg.add_argument("--cavities", type=float, default=20.0,
                      help="range of the cavities' amplitudes, per cent (default 20)")
    p_tg.add_argument("--phase", type=float, default=80.0,
                      help="range of a particle's RF phase, +- deg (default 80)")
    p_tg.add_argument("--between", type=float, default=40.0,
                      help="range of the phase between two cavities of a group, +- deg (default 40)")
    p_tg.add_argument("--corrector-mrad", type=float, default=4.0, dest="corrector_mrad",
                      help="range of a corrector: +- this kick, or twice its setting where that "
                           "is more (default 4)")
    p_tg.add_argument("--corrector-factor", type=float, default=None, dest="corrector_factor",
                      help="range of a corrector: +- this factor instead")
    p_tg.add_argument("--energy-range", type=float, default=None, dest="energy_range",
                      help="range of a particle's energy, +- MeV (default 7 %%, more where the "
                           "group's cavities change it by much)")
    p_tg.add_argument("--radius", type=float, default=None,
                      help="trained distance from the axis, mm (default two thirds of the pipe's "
                           "radius, not more than five sixths of the maps' half width)")
    p_tg.add_argument("--limit", action="append", default=[], metavar="MAP=LOW:HIGH",
                      help="range of one map's setting: of the lattice's value, a corrector's "
                           "as its factor (repeatable)")
    p_tg.add_argument("--tie", action="append", default=[], metavar="MAP,MAP[,...]",
                      help="maps on one power supply, set together (repeatable)")
    p_tg.add_argument("-q", "--quiet", action="store_true")
    p_tg.set_defaults(fn=_cmd_train_groups)

    p_cg = sub.add_parser(
        "compare-groups", help="a multiparticle run with the networks of the groups against the "
                               "same run through the field maps")
    _add_deck_args(p_cg)
    p_cg.add_argument("--n-particles", type=int, default=10_000, dest="n_particles",
                      help="macroparticles (default 10000)")
    p_cg.add_argument("--nx", type=int, help="space-charge grid size")
    p_cg.add_argument("--sc-method", dest="sc_method", metavar="NAME",
                      help="named space-charge method, as for run")
    p_cg.add_argument("--sc", action="append", default=[], metavar="NAME=VALUE",
                      help="generic SpaceChargeConfig override (repeatable)")
    p_cg.add_argument("--seed", type=int, default=42)
    p_cg.add_argument("--outside-range", choices=("maps", "network"), default=None,
                      dest="outside_range",
                      help="a particle outside the trained range goes through the field maps "
                           "(default), or the network answers for it too")
    p_cg.add_argument("--out", default=None, help="also a figure, into this PNG file")
    p_cg.set_defaults(fn=_cmd_compare_groups)

    args = parser.parse_args(argv)
    apply_threads_arg(args)
    if args.cmd in ("groups", "train-groups", "compare-groups"):
        try:
            return args.fn(args)
        except (OSError, ValueError, KeyError, RuntimeError, ArithmeticError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:                   # (before a training has begun, or in a comparison)
            print("stopped", file=sys.stderr)
            return 130
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
