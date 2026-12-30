"""``python -m linac_gen run`` — one headless tracking simulation.

Loads a ``.lgproj`` project or a bare lattice file, applies scalar and
element-parameter overrides, runs an envelope / multi-particle / matrix
simulation, and writes the results.
"""
from __future__ import annotations

import sys
from pathlib import Path

from linac_gen.cli import common
from linac_gen.core.step_config import RFQ_SOLVERS

_EXT = {"hdf5": ".h5", "openpmd": ".opmd.h5", "partran": ".txt"}


def add_arguments(p) -> None:
    """Populate the ``run`` sub-parser."""
    p.add_argument("input", help="a .lgproj project or a lattice file (.dat, .madx, .lat, .lte; .bmad/.jl/.pals.yaml via lattix)")
    common.add_tracewin_ini_argument(p)
    p.add_argument("--mode", choices=("envelope", "mp", "matrix"),
                   default="envelope", help="solver mode (default envelope)")
    p.add_argument("--out", default=".", help="output directory (default .)")
    p.add_argument("--format", choices=("hdf5", "openpmd", "partran"),
                   default="hdf5", help="results format (default hdf5)")
    p.add_argument("--write-dst", action="store_true",
                   help="also write the final distribution as a .dst (mp only)")
    # common beam overrides
    p.add_argument("--energy", type=float, help="kinetic energy (MeV)")
    p.add_argument("--current", type=float, help="beam current (mA)")
    p.add_argument("--freq", type=float, help="beam frequency (MHz)")
    p.add_argument("--n-particles", type=int, dest="n_particles",
                   help="number of macroparticles")
    p.add_argument("--species", help="proton / deuteron / H- / electron")
    p.add_argument("--beam", action="append", default=[], metavar="NAME=VALUE",
                   help="generic beam-config override (repeatable)")
    # element + convergence overrides
    p.add_argument("--set", action="append", default=[], dest="set_",
                   metavar="ELEM.attr=VALUE",
                   help="element-parameter override (repeatable)")
    p.add_argument("--nx", type=int, help="PIC grid size (mp)")
    p.add_argument("--grid-extent", type=float, dest="grid_extent",
                   help="PIC grid extent in sigma (mp)")
    p.add_argument("--step1", type=float, help="integration steps / metre")
    p.add_argument("--step2", type=float, help="space-charge kicks / metre")
    p.add_argument("--drift-single-push", choices=("on", "off"), default=None,
                   dest="drift_single_push",
                   help="push a field-free drift once when no space charge, "
                        "sub-step diagnostics or aperture bookkeeping sits "
                        "between its sub-steps (losses located analytically); "
                        "default on, project value or off")
    p.add_argument("--rfq-solver", choices=RFQ_SOLVERS,
                   default=None, dest="rfq_solver",
                   help="RFQ model for multiparticle runs: auto (the "
                        "default: time_domain whenever that solver can run "
                        "the lattice and beam, else cells, with a notice "
                        "saying why), cells (one RFQ_CELL at a time along "
                        "z) or time_domain (the whole RFQ tracked in time "
                        "through the 3-D field of its vanes: the RFQ_GEOM "
                        "vane file, else vanes built from the RFQ_CELL "
                        "cards; a case it cannot run is an error)")
    p.add_argument("--rfq-td-steps", type=int, default=None,
                   dest="rfq_td_steps",
                   help="time-domain RFQ: leapfrog steps per RF period "
                        "(default 48)")
    p.add_argument("--rfq-stats", choices=("accelerated", "all"),
                   default=None, dest="rfq_stats",
                   help="time-domain RFQ: whom the statistics describe -- "
                        "accelerated (the default: a particle that leaves "
                        "the RFQ unaccelerated stays in the beam and the "
                        "transmission but not in sizes, emittances and "
                        "energy spread, from where it falls behind the "
                        "bunch) or all surviving particles")
    p.add_argument("--kernel", help="PIC deposit kernel (cic / tsc)")
    p.add_argument("--sc-method", dest="sc_method", metavar="NAME",
                   action=common.ScMethodAction,
                   help="named space-charge method (mp), e.g. tsc_adaptive; "
                        "'list' prints them")
    p.add_argument("--backend", help="compute backend (auto / cpu / gpu)")
    p.add_argument("--fieldmap-sampling", choices=("kernel", "scipy"),
                   default=None, dest="fieldmap_sampling",
                   help="3-D field-map sampling path: fused C++ kernel "
                        "(default when built) or the legacy scipy "
                        "interpolator — bitwise-identical results, "
                        "scipy is slower (verification/debugging)")
    p.add_argument("--sc", action="append", default=[], metavar="NAME=VALUE",
                   help="generic SpaceChargeConfig override (repeatable)")
    p.add_argument("--env-solver", choices=("matrix", "sacherer"),
                   default="matrix", dest="env_solver",
                   help="envelope solver kind (default matrix)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed")
    common.add_surrogates_argument(p, study=False)
    p.add_argument("--outside-range", choices=("maps", "network"), default=None,
                   dest="outside_range",
                   help="with the networks of groups of superposed field maps: a particle "
                        "outside their trained range goes through the field maps for that "
                        "slice (maps, the default), or the network answers for it too")
    p.add_argument("--action-scan", action="store_true", dest="action_scan",
                   help="record the halo action scan (particles outside "
                        "the n x eps_rms ellipses, per step and plane) into "
                        "the hdf5 results (mp mode only; the project's "
                        "record_action_scan setting is not read)")
    p.add_argument("--fail-under-transmission", type=float, default=None,
                   dest="fail_under",
                   help="exit non-zero if final transmission < this %%")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="suppress the run report")


def _beam_overrides(args) -> dict:
    d: dict = {}
    for name, val in (("energy", args.energy), ("current", args.current),
                      ("frequency", args.freq),
                      ("n_particles", args.n_particles),
                      ("species", args.species)):
        if val is not None:
            d[name] = val
    d.update(common.parse_assignments(args.beam))
    return d


def _cli_overrides(args) -> dict:
    return {
        "nx": args.nx, "grid_extent": args.grid_extent,
        "step1": args.step1, "step2": args.step2,
        "drift_single_push": (None if args.drift_single_push is None
                              else args.drift_single_push == "on"),
        "rfq_solver": args.rfq_solver, "rfq_td_steps": args.rfq_td_steps,
        "rfq_stats": args.rfq_stats,
        "kernel": args.kernel, "backend": args.backend,
        "sc_method": args.sc_method,
        "fieldmap_sampling": args.fieldmap_sampling,
        "sc": common.parse_assignments(args.sc),
    }


def run(args) -> int:
    """Execute the ``run`` subcommand; return a process exit code."""
    if not args.surrogates:
        if args.outside_range:
            print("note: --outside-range does nothing without --surrogates", file=sys.stderr)
        return _run(args)
    from linac_gen.surrogates import registry
    from linac_gen.surrogates.base import tally
    from linac_gen.surrogates.groups import outside_held, outside_rule
    try:
        rule = args.outside_range or outside_rule()
    except ValueError as exc:                    # (HELIX_GROUP_OUTSIDE with a word that is no rule)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    # what this run registers and sets is its own
    with registry.kept(), outside_held(rule), tally() as counted:
        registry.clear()
        return _run(args, counted)


def _use_surrogates(args, lattice, beam_cfg) -> None:
    """Register the surrogates of ``--surrogates`` for this run (``surrogates.transport``)."""
    if not args.surrogates:
        return
    from linac_gen.surrogates.transport import load_folders, load_networks
    for note in (load_networks(lattice, beam_cfg, args.surrogates) if args.mode == "mp" else
                 load_folders(lattice, common.lattice_file_of(args.input), args.surrogates,
                              species=beam_cfg.species)):
        print(f"[run] surrogates: {note}", file=sys.stderr)


def _report_surrogates(results, counted) -> None:
    """What the surrogates did in the run."""
    from linac_gen.surrogates.groups import summary
    from linac_gen.surrogates.study_check import refusal_text
    said = getattr(results, "group_networks", ())
    text = summary(said) if said else (
        f"{counted.calls} network answers"
        + (f"; left native: {refusal_text(counted.refused)}" if counted.refused else ""))
    print(f"[run] surrogates: {text}")


def _run(args, counted=None) -> int:
    if not Path(args.input).is_file():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 2
    try:
        lattice, beam_cfg, conv = common.load_input(
            args.input, tracewin_ini=args.tracewin_ini)
        common.apply_beam_overrides(beam_cfg, _beam_overrides(args))
        common.note_tracewin_ini_overrides(args.tracewin_ini, _beam_overrides(args))
        for item in args.set_:
            if "=" not in item:
                raise ValueError(f"--set expects ELEM.attr=VALUE, got '{item}'")
            sel, val = item.split("=", 1)
            common.apply_element_override(lattice, sel.strip(), val.strip())
        cli = _cli_overrides(args)
        common.check_sc_choice(cli, conv)
        common.rfq_settings(conv, cli)          # a bad value fails here
        common.apply_fieldmap_settings(conv, cli)
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.action_scan and args.mode != "mp":
        print("warning: --action-scan ignored (no particles in "
              f"{args.mode} mode)", file=sys.stderr)
    elif args.action_scan and args.format != "hdf5":
        print("warning: --action-scan ignored (only the hdf5 format "
              f"carries it, not {args.format})", file=sys.stderr)

    if args.surrogates and args.mode == "matrix":
        print("warning: --surrogates ignored in matrix mode", file=sys.stderr)

    out_dir = Path(args.out)
    stem = Path(args.input).stem
    sc = None                       # bound only on the mp branch below
    try:
        if args.mode == "matrix":
            return _run_matrix(args, lattice, beam_cfg, out_dir, stem)
        if args.mode == "envelope":
            _use_surrogates(args, lattice, beam_cfg)
            results = common.run_envelope_sim(lattice, beam_cfg,
                                              env_solver=args.env_solver)
            final_beam = None
        else:  # mp
            step_cfg = common.make_step_config(conv, cli)
            sc = common.make_sc_config(beam_cfg, conv, cli)
            lattice.step_config = step_cfg          # (the networks are for these steps)
            _use_surrogates(args, lattice, beam_cfg)
            results, final_beam = common.run_mp_sim(
                lattice, beam_cfg, sc, step_cfg, seed=args.seed,
                record_action_scan=(args.action_scan
                                    and args.format == "hdf5"))
    except Exception as exc:                                # noqa: BLE001
        print(f"error: simulation failed: {exc}", file=sys.stderr)
        return 1

    out_path = out_dir / f"{stem}_results{_EXT[args.format]}"
    written = [common.write_results(results, out_path, args.format,
                                    beam_cfg, lattice,
                                    lattice_path=args.input,
                                    seed=args.seed,
                                    sc_config=sc)]
    if args.write_dst:
        if final_beam is None:
            print("warning: --write-dst ignored (no particles in "
                  f"{args.mode} mode)", file=sys.stderr)
        else:
            written.append(common.write_final_dst(
                final_beam, out_dir / f"{stem}_final.dst"))

    summary = common.result_summary(results)
    if not args.quiet:
        _report(args, summary, written)
        if counted is not None and args.mode != "matrix":
            _report_surrogates(results, counted)
        _report_loss_power(results, beam_cfg, summary)

    trans = summary.get("transmission")
    if args.fail_under is not None and trans is not None \
            and trans < args.fail_under:
        print(f"FAIL: final transmission {trans:.2f}% < "
              f"{args.fail_under:.2f}%", file=sys.stderr)
        return 1
    return 0


def _run_matrix(args, lattice, beam_cfg, out_dir, stem) -> int:
    import numpy as np
    M, twiss = common.run_matrix(lattice, beam_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stem}_matrix.txt"
    lines = ["# HELIX linear transfer matrix (6x6)"]
    for row in np.asarray(M):
        lines.append("  ".join(f"{v: .16e}" for v in row))
    lines.append("")
    for plane in ("x", "y"):
        tw = twiss[plane]
        if "error" in tw:
            lines.append(f"# Twiss {plane}: {tw['error']}")
        else:
            lines.append(f"# Twiss {plane}: alpha={tw['alpha']:.6f}  "
                         f"beta={tw['beta']:.6f}  mu={tw['mu']:.4f} deg")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not args.quiet:
        print("\n".join(lines))
        print(f"\n[run] wrote {out_path}")
    return 0


def _fmt_w(w: float) -> str:
    return f"{w/1e3:.2f} kW" if abs(w) >= 1e3 else f"{w:.3g} W"


def _report_loss_power(results, beam_cfg, summary: dict) -> None:
    """Beam-power block for mp runs: average current, delivered power,
    and the per-element loss table in watts (energies at the LOSS
    point — a particle scraped at 2 MeV costs 2 MeV-scale power)."""
    lt = getattr(results, "loss_table", None)
    n_macro = int(getattr(results, "n_macro", 0) or 0)
    if lt is None or n_macro <= 0:
        return                                   # not an mp run
    from linac_gen.analysis.loss_power import loss_power_summary
    duty = float(getattr(beam_cfg, "duty_cycle", 100.0) or 100.0)
    cur = float(getattr(beam_cfg, "current", 0.0) or 0.0)
    if cur <= 0:
        return                                   # zero-current run
    w_exit = summary.get("ref_w_kin")
    trans = summary.get("transmission")
    n_alive = (int(round(n_macro * trans / 100.0))
               if trans is not None else None)
    s = loss_power_summary(lt, current_mA=cur, duty_pct=duty,
                           n_macro=n_macro, w_exit_mev=w_exit,
                           n_alive=n_alive)
    line = (f"[power] I_avg = {s['i_avg_ma']:.4g} mA "
            f"({cur:g} mA x {duty:g}% duty)")
    if "delivered_w" in s:
        line += f"  delivered = {_fmt_w(s['delivered_w'])}"
    print(line)
    print(f"[power] lost = {_fmt_w(s['lost_w'])} over {s['n_lost']} "
          f"macroparticles" + ("" if s["top"] else " (no losses)"))
    for name, watts, n in s["top"]:
        if watts > 0:
            print(f"[power]   {name:<24s} {_fmt_w(watts):>10s}  (n={n})")


def _report(args, summary: dict, written: list) -> None:
    print(f"[run] mode={args.mode}  input={args.input}")
    for k in ("transmission", "sigma_x", "sigma_y", "emit_x", "emit_y",
              "emit_z", "ref_w_kin"):
        v = summary.get(k)
        if v is not None:
            print(f"  {k:<14}= {v:.6g}")
    for w in written:
        print(f"[run] wrote {w}")
