"""A continuous beam created at another frequency than the buncher's, through
the window's own buttons: it must carry the charge of the buncher's period, as
a beam created at the buncher's frequency does (2026-12-27; at twice the
frequency it carried twice the charge)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PyQt6")

F0, UP = 162.5, 325.0
DECK = ("FREQ {first}\nDRIFT 60 500\n{card}GAP 20000 -90 500 0 0 0 0 0 0 0\n" + "DRIFT 60 500\n" * 3 + "END\n")


def _load(win, tmp_path, first, card=""):
    from linac_gen.core.config import BeamConfig
    deck = tmp_path / f"line_{first:g}_{len(card)}.dat"
    deck.write_text(DECK.format(first=first, card=card))
    win.open_lattice(str(deck))
    cfg = BeamConfig(species="proton", energy=0.5, frequency=first, current=20.0, n_particles=2000, emit_nx=0.1,
                     emit_ny=0.1, beta_x=1.0, beta_y=1.0, emit_z=0.0, continuous=True)
    win.beam_tab.set_beam_config(cfg)
    win.state.set_beam_config(cfg)


def test_the_run_buttons_and_the_way_back(win, tmp_path, monkeypatch):
    mp, env = {}, {}
    for name, first, card in (("created", UP, ""), ("card", F0, f"FREQ {UP:g}\n")):
        _load(win, tmp_path, first, card)
        win._run_envelope()
        win.wait_worker(win._envelope_worker)
        env[name] = win.state.results
        win._run_mp()
        win.wait_worker(win._mp_worker)
        mp[name] = win.state.results
        assert mp[name].beam.bunch_frequency == UP and not mp[name].beam.continuous
    for a, b in ((env["card"], env["created"]), (mp["card"], mp["created"])):
        assert a.sigma_x[-1] == pytest.approx(b.sigma_x[-1], rel=1e-3)
        assert a.sigma_y[-1] == pytest.approx(b.sigma_y[-1], rel=1e-3)
        assert a.sigma_w[-1] == pytest.approx(b.sigma_w[-1], rel=1e-3)

    # Simulate > Backtrack Distribution..., from the results of the last run
    from linac_gen_gui.interphase.dialogs import backtrack_dialog as bd
    monkeypatch.setattr(bd.BacktrackDialog, "exec", lambda self: True)
    monkeypatch.setattr(bd.BacktrackDialog, "get_settings",
                        lambda self: {"source": "results", "dst_path": None, "start": 0,
                                      "end": len(win.state.lattice.elements) - 1, "field_map_mode": "rk4",
                                      "space_charge": True, "write_dst": None})
    win._run_backtrack()
    win.wait_worker(win._backtrack_worker)
    back = win.state.results
    assert getattr(back, "direction", None) == "backward"
    assert back.beam.bunch_frequency == F0
    phases = back.beam.particles[back.beam.alive_mask, 4]
    assert np.abs(phases).max() == pytest.approx(180.0, abs=1.0)      # one period again (it was half of one)
    assert back.sigma_x[0] == pytest.approx(mp["card"].sigma_x[0], rel=0.01)
