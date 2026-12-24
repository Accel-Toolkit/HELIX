"""Every attribute the element inspector lists must exist on the element it
describes — a misspelt attribute (``n_index`` for ``field_index``, 2026-09-06)
is skipped silently by the inspector and the field becomes invisible."""
import pytest

pytest.importorskip("PyQt6")


def _instances():
    from linac_gen.elements.aperture import Aperture
    from linac_gen.elements.dipole import Dipole
    from linac_gen.elements.drift import Drift
    from linac_gen.elements.marker import Marker
    from linac_gen.elements.multipole import Multipole
    from linac_gen.elements.quadrupole import Quadrupole
    from linac_gen.elements.rf_gap import RFGap
    from linac_gen.elements.solenoid import Solenoid
    from linac_gen.elements.steerer import Steerer
    from linac_gen.elements.thin_lens import ThinLens
    return {
        "Drift": Drift("d", length=100.0),
        "Quadrupole": Quadrupole("q", length=50.0, gradient=5.0),
        "Multipole": Multipole("m", knl=[0.0, 0.1]),
        "Dipole": Dipole("b", angle=10.0, rho=1000.0),
        "Solenoid": Solenoid("s", length=100.0, field=0.5),
        "RFGap": RFGap("g", voltage=0.1, phase=-30.0, frequency=352.21),
        "Aperture": Aperture("a", dx=10.0, dy=10.0),
        "Marker": Marker("mk"),
        "Steerer": Steerer("st"),
        "ThinLens": ThinLens("tl"),
    }


def test_schema_attrs_exist_on_elements():
    from linac_gen_gui.interphase.panels.element_inspector import _SCHEMA
    missing = []
    for cls_name, el in _instances().items():
        for attr, label, unit in _SCHEMA.get(cls_name, []):
            if not hasattr(el, attr):
                missing.append(f"{cls_name}.{attr} ({label})")
    assert not missing, "inspector rows without a backing attribute: " + ", ".join(missing)


def test_dipole_rows_use_degrees():
    from linac_gen_gui.interphase.panels.element_inspector import _SCHEMA
    units = {attr: unit for attr, _label, unit in _SCHEMA["Dipole"]}
    assert units["angle"] == "deg" and units["e1"] == "deg" and units["e2"] == "deg"
    assert "field_index" in units and "rho" in units


# ---------------------------------------------------------------------------
# An aperture's dx/dy rows say what the numbers are for the card's shape
# ---------------------------------------------------------------------------
def _row_labels(inspector):
    from PyQt6.QtWidgets import QLabel
    return {w.text() for w in inspector.findChildren(QLabel)}


def test_a_finger_aperture_shows_centre_and_full_width(qapp):
    """A finger (TraceWin types 4 and 5) is a one-sided plate: dx is its centre and dy its full
    width.  The rows say so, for a finger only; they follow the shape when it is changed in the
    inspector itself (its own commits do not rebuild the rows) and from outside (undo)."""
    from linac_gen_gui.interphase.commands import ParamChangeCommand
    from linac_gen_gui.interphase.panels.element_inspector import ElementInspector
    from linac_gen_gui.interphase.state import AppState
    from PyQt6.QtCore import QEvent
    from PyQt6.QtWidgets import QApplication, QComboBox

    from linac_gen.core.lattice import Lattice
    from linac_gen.elements.aperture import Aperture
    from linac_gen.elements.drift import Drift

    lat = Lattice()
    lat.add(Drift(name="D1", length=100.0, aperture=10.0))
    lat.add(Aperture("RECT", dx=12.0, dy=8.0, aperture_type=0))
    lat.add(Aperture("FING", dx=7.5, dy=3.0, aperture_type=5))
    st = AppState()
    st.set_lattice(lat, None)
    insp = ElementInspector(st)
    plain = {"Half-width / radius (dx)", "Half-height (dy)"}
    finger = {"Centre (dx)", "Full width (dy)"}
    try:
        st.set_selected(st.lattice.elements[1])
        assert plain <= _row_labels(insp) and not finger & _row_labels(insp)
        st.set_selected(st.lattice.elements[2])
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert finger <= _row_labels(insp) and not plain & _row_labels(insp)

        # the shape changed in the inspector's own combo: the two rows are relabelled in place
        combo = [c for c in insp.findChildren(QComboBox) if c.count() == 7][0]
        combo.setCurrentIndex(combo.findData(0))
        assert st.lattice.elements[2].aperture_type == 0
        assert plain <= _row_labels(insp) and not finger & _row_labels(insp)
        combo.setCurrentIndex(combo.findData(4))
        assert st.lattice.elements[2].aperture_type == 4
        assert finger <= _row_labels(insp) and not plain & _row_labels(insp)

        # and from outside (another view, undo): the rows are rebuilt with the shape's labels
        elem = st.lattice.elements[2]
        st.bus.do(ParamChangeCommand(elem, "aperture_type", 4, 1))
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert plain <= _row_labels(insp) and not finger & _row_labels(insp)
        st.bus.do(ParamChangeCommand(elem, "aperture_type", 1, 5))
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert finger <= _row_labels(insp) and not plain & _row_labels(insp)
    finally:
        insp.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
