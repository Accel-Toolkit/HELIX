"""--mp-grid / --mp-extent: PIC mesh override for particle-based costs.

2026-07-25 review, claim 8: the CLI exposed --mp-n-particles but no way
to set the SC mesh, so the MP cost solver and the gradient+SC bunch
always fell back to the engine's 32^3 / +-4 sigma defaults.
"""
from __future__ import annotations


def test_parser_accepts_mp_mesh_flags():
    from linac_gen.matching.__main__ import _make_parser
    p = _make_parser()
    a = p.parse_args(["deck.dat", "--mp-grid", "48", "--mp-extent", "6.0"])
    assert a.mp_grid == 48
    assert a.mp_extent == 6.0


def test_parser_mp_mesh_flags_default_to_none():
    from linac_gen.matching.__main__ import _make_parser
    a = _make_parser().parse_args(["deck.dat"])
    assert a.mp_grid is None
    assert a.mp_extent is None


def test_a_mesh_flag_keeps_the_gradient_matchers_own_build():
    """--mp-grid / --mp-extent stand for the engine's own settings with another mesh: for the gradient algorithm
    the mirrored Green's function, as without the flag (from 1.28.0); naming the default values changes nothing."""
    from linac_gen.matching.__main__ import _make_parser, _mp_sc_config
    p = _make_parser()
    cfg = _mp_sc_config(p.parse_args(["deck.dat", "--algorithm", "gradient", "--mp-grid", "32", "--mp-extent", "4.0"]))
    assert (cfg.nx, cfg.ny, cfg.nz, cfg.grid_extent, cfg.grid_mode, cfg.green_build) == (32, 32, 32, 4.0, "adaptive",
                                                                                      "symmetric")
    cfg = _mp_sc_config(p.parse_args(["deck.dat", "--algorithm", "gradient", "--mp-extent", "6.0"]))
    assert (cfg.nx, cfg.grid_extent, cfg.green_build) == (32, 6.0, "symmetric")
    assert _mp_sc_config(p.parse_args(["deck.dat", "--algorithm", "gradient"])) is None


def test_a_mesh_flag_leaves_the_multiparticle_cost_its_build():
    """The other algorithms track with the standard solver, whose runs do not change."""
    from linac_gen.matching.__main__ import _make_parser, _mp_sc_config
    p = _make_parser()
    cfg = _mp_sc_config(p.parse_args(["deck.dat", "--cost-solver", "mp", "--mp-grid", "48"]))
    assert (cfg.nx, cfg.grid_extent, cfg.grid_mode, cfg.green_build) == (48, 4.0, "adaptive", "exact")
