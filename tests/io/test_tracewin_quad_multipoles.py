"""TraceWin QUAD G3..G6 into HELIX's g3..g6 and back (tracewin_parser.tracewin_multipoles_to_helix): TraceWin's are
plain field coefficients, B = G_n r^(n-1), HELIX's MAD-X's, g_n = (n-1)! G_n (TraceWin manual, "Gradient
definition"); with a good-field radius GFR (mm) the card holds u_n in units of 1e-4 of the main field at GFR,
G_n = u_n 1e-4 G / GFR^(n-2).  Against TraceWin's own particles: tests/elements/test_tracewin_one_element_anchor.py."""
import pytest

from linac_gen.core.lattice import Lattice
from linac_gen.elements.quadrupole import Quadrupole
from linac_gen.io.tracewin_parser import parse_tracewin
from linac_gen.io.tracewin_writer import write_tracewin


def _quads(path):
    lat = parse_tracewin(str(path))
    lat = lat[0] if isinstance(lat, tuple) else lat
    return [e for e in lat.elements if isinstance(e, Quadrupole)]


def test_plain_coefficients_take_the_factorial(tmp_path):
    p = tmp_path / "q.dat"
    p.write_text("QUAD 100 0 20 0 50 2000 100000 5000000 0\nEND\n")
    (q,) = _quads(p)
    assert (q.g3, q.g4, q.g5, q.g6) == pytest.approx((100.0, 12000.0, 2.4e6, 6.0e8), rel=1e-15)
    assert q.gradient == 0.0


def test_relative_components_scale_with_the_gradient_at_the_good_field_radius(tmp_path):
    p = tmp_path / "q.dat"
    p.write_text("QUAD 100 5 20 0 3000 3000 10 20 20\nEND\n")
    (q,) = _quads(p)
    r = 0.020
    want = [f * u * 1e-4 * 5.0 / r ** (n - 2) for f, n, u in ((2, 3, 3000), (6, 4, 3000), (24, 5, 10), (120, 6, 20))]
    assert (q.g3, q.g4, q.g5, q.g6) == pytest.approx(want, rel=1e-14)
    assert q.gfr == 20.0


@pytest.mark.parametrize("gfr", [0.0, 15.0])
def test_written_and_read_back_the_multipoles_are_the_same(tmp_path, gfr):
    lat = Lattice()
    lat.add(Quadrupole("Q", length=120.0, gradient=-6.5, aperture=20.0, g3=31.0, g4=-700.0, g5=1.5e4, g6=-2.0e6,
                       gfr=gfr))
    p = tmp_path / "w.dat"
    write_tracewin(lat, str(p))
    (q,) = _quads(p)
    assert (q.g3, q.g4, q.g5, q.g6) == pytest.approx((31.0, -700.0, 1.5e4, -2.0e6), rel=1e-9)
    assert q.gfr == gfr
