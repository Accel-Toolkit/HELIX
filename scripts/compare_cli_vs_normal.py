"""Verify the batch-mode CLI reproduces a normal HELIX run.

For each mode this runs a lattice **twice**:

  * the *normal* way — the direct Python API the GUI uses internally
    (app.py:_run_envelope / _run_mp), built here independently of the
    CLI code;
  * through ``python -m linac_gen run`` (a real subprocess), reading
    back the HDF5 it writes.

Every per-step diagnostic array is then compared.  They must agree to
machine precision — the CLI drives the very same EnvelopeSolver /
Simulation engines, so any difference is a CLI-layer bug.

Run from the repo root::

    python scripts/compare_cli_vs_normal.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from linac_gen.core.config import SpaceChargeConfig                # noqa: E402
from linac_gen.core.particle import PROTON, DEUTERON, H_MINUS      # noqa: E402
from linac_gen.core.reference import ReferenceParticle             # noqa: E402
from linac_gen.core.simulation import Simulation                   # noqa: E402
from linac_gen.core.step_config import StepConfig                  # noqa: E402
from linac_gen.distributions.factory import create_beam            # noqa: E402
from linac_gen.io.hdf5_output import load_results_hdf5             # noqa: E402
from linac_gen.io.project import load_project                      # noqa: E402
from linac_gen.io.tracewin_parser import parse_tracewin            # noqa: E402
from linac_gen.tracking.envelope import EnvelopeSolver             # noqa: E402
from linac_gen.tracking.matrix_tracking import compute_transfer_matrix  # noqa: E402

_SPECIES = {"proton": PROTON, "deuteron": DEUTERON, "H-": H_MINUS}
_ARRAYS = ["s", "sigma_x", "sigma_y", "sigma_phi", "sigma_w",
           "emit_x", "emit_y", "emit_z", "alpha_x", "beta_x",
           "alpha_y", "beta_y", "transmission"]
_ATOL = 1e-9


# --------------------------------------------------------------------------
# the "normal run" reference paths — independent of the CLI code
# --------------------------------------------------------------------------
def normal_envelope(lattice, cfg):
    """A normal envelope run — exactly what app.py:_run_envelope does."""
    ref = ReferenceParticle(species=_SPECIES[cfg.species],
                            w_kin=cfg.energy, frequency=cfg.frequency)
    bg = ref.bg
    initial = dict(
        alpha_x=cfg.alpha_x, beta_x=cfg.beta_x, emit_x=cfg.emit_nx / bg,
        alpha_y=cfg.alpha_y, beta_y=cfg.beta_y, emit_y=cfg.emit_ny / bg,
        alpha_z=cfg.alpha_z, beta_z=cfg.beta_z, emit_z=cfg.emit_z,
    )
    return EnvelopeSolver(lattice, ref, initial, current=cfg.current).run()


def normal_mp(lattice, cfg, conv, nx, backend):
    """A normal multi-particle run — exactly what app.py:_run_mp does."""
    lattice.step_config = StepConfig(
        integration_steps_per_metre=float(conv.get("step1_per_m", 100.0)),
        sc_steps_per_metre=float(conv.get("step2_per_m", 50.0)))
    sc = None
    if cfg.current > 0:
        sc = SpaceChargeConfig(
            nx=nx, ny=nx, nz=nx,
            grid_extent=float(conv.get("grid_extent_sigma", 5.0)),
            kernel=conv.get("kernel", "cic"),
            green_kind=conv.get("green_kind", "igf"),
            grid_mode=conv.get("grid_mode", "fixed"),
            dc_kernel=conv.get("dc_kernel", "uniform"),
            use_gpu=backend,
            csr_enabled=bool(conv.get("csr_enabled", False)),
        )
    beam = create_beam(cfg, seed=42)
    return Simulation(lattice, beam, space_charge=sc).run()


# --------------------------------------------------------------------------
def _cli(*argv) -> int:
    env = dict(os.environ, PYTHONPATH=str(REPO))
    return subprocess.run([sys.executable, "-m", "linac_gen", *argv],
                          cwd=str(REPO), env=env,
                          capture_output=True, text=True).returncode


def _compare(name, ref_results, h5_path) -> bool:
    loaded = load_results_hdf5(str(h5_path))
    print(f"\n  {name}")
    ok = True
    for key in _ARRAYS:
        a = getattr(ref_results, key, None)
        b = loaded.get(key)
        if a is None or b is None or len(a) == 0:
            continue
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        if a.shape != b.shape:
            print(f"    {key:13s} SHAPE {a.shape} vs {b.shape}  FAIL")
            ok = False
            continue
        d = float(np.max(np.abs(a - b)))
        flag = "OK" if d <= _ATOL else "FAIL"
        ok &= d <= _ATOL
        print(f"    {key:13s} max|diff| = {d:.2e}   {flag}")
    return ok


def main() -> int:
    lgproj = REPO / "examples" / "csr_chicane.lgproj"
    proj = load_project(lgproj)
    print("=" * 70)
    print("CLI batch run  vs  normal HELIX run  —  csr_chicane")
    print("=" * 70)
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        # --- envelope --------------------------------------------------
        lat, _ = parse_tracewin(proj.lattice_path)
        ref_env = normal_envelope(lat, proj.beam)
        rc = _cli("run", str(lgproj), "--mode", "envelope",
                  "--out", str(td), "-q")
        assert rc == 0, f"CLI envelope exited {rc}"
        all_ok &= _compare("ENVELOPE", ref_env,
                           td / "csr_chicane_results.h5")

        # --- multi-particle (reduced size, CPU for determinism) --------
        nx, npart = 24, 3000
        cfg_mp = proj.beam
        cfg_mp.n_particles = npart
        lat2, _ = parse_tracewin(proj.lattice_path)
        ref_mp = normal_mp(lat2, cfg_mp, proj.convergence, nx, "cpu")
        rc = _cli("run", str(lgproj), "--mode", "mp",
                  "--n-particles", str(npart), "--nx", str(nx),
                  "--backend", "cpu", "--out", str(td), "-q")
        assert rc == 0, f"CLI mp exited {rc}"
        all_ok &= _compare("MULTI-PARTICLE", ref_mp,
                           td / "csr_chicane_results.h5")

        # --- matrix ----------------------------------------------------
        lat3, _ = parse_tracewin(proj.lattice_path)
        ref = ReferenceParticle(species=_SPECIES[proj.beam.species],
                                w_kin=proj.beam.energy,
                                frequency=proj.beam.frequency)
        M_normal = np.asarray(compute_transfer_matrix(lat3, ref))
        rc = _cli("run", str(lgproj), "--mode", "matrix",
                  "--out", str(td), "-q")
        assert rc == 0, f"CLI matrix exited {rc}"
        rows = []
        for line in (td / "csr_chicane_matrix.txt").read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append([float(v) for v in line.split()])
        M_cli = np.asarray(rows)
        dM = float(np.max(np.abs(M_normal - M_cli)))
        ok = dM <= _ATOL
        all_ok &= ok
        print(f"\n  MATRIX\n    transfer 6x6  max|diff| = {dM:.2e}   "
              f"{'OK' if ok else 'FAIL'}")

    print("\n" + "=" * 70)
    print("RESULT:", "CLI reproduces the normal run to machine precision"
          if all_ok else "MISMATCH — see FAIL rows above")
    print("=" * 70)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
