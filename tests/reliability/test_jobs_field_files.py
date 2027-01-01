"""A job exported with ``--bundle-fields`` holds the files the lattice is read from, at the places where the copied input
looks for them, so it loads on a machine that has nothing but the job folder.

The copies of the deck and of the project file are the originals byte for byte, so every file has to lie at the same place
RELATIVE to them as in the project; where a name climbs above the input's folder, the job keeps those folders too.

Up to 1.28.1 the export looked for attributes that no element has and copied no field file at all.  The lattice here is the
public example with groups of superposed maps (made-up maps)."""
from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from linac_gen.cli import common
from linac_gen.reliability import jobs
from linac_gen.reliability.campaign import ReliabilityCampaign
from linac_gen.reliability.spec import default_spec

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "superposed_groups"
INI = Path(__file__).resolve().parents[1] / "io" / "fixtures" / "tracewin_ini" / "ads.ini"
MAPS = ("gap.edz", "quad.bsx", "quad.bsy", "quad.bsz", "steerer.bsx", "steerer.bsy", "steerer.bsz")
ONLY_FAULTS = {"faults": True, "availability": False, "imperfections": False, "foil": False}
N_MAPS = 11                                       # maps in the example's three groups


def _deck(maps_path: str | None = None, change=None) -> str:
    """The example's deck; ``maps_path``: what a FIELD_MAP_PATH card in it says (none without)."""
    deck = (EXAMPLE / "line.dat").read_text()
    if maps_path is not None:
        assert deck.count("FREQ 350\n") == 1
        deck = deck.replace("FREQ 350\n", f"FREQ 350\nFIELD_MAP_PATH {maps_path}\n")
    return change(deck) if change else deck


def _maps_into(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in MAPS:
        shutil.copy2(EXAMPLE / name, folder / name)


def _project(folder: Path, *, deck_in: str = "", maps_in: str = "", maps_path: str | None = None, change=None) -> Path:
    """The example in ``folder``: the project file at its top, the deck in ``deck_in`` and the maps in ``maps_in`` below
    it; ``maps_path``: what a FIELD_MAP_PATH card in the deck says."""
    (folder / deck_in).mkdir(parents=True, exist_ok=True)
    _maps_into(folder / maps_in)
    (folder / deck_in / "line.dat").write_text(_deck(maps_path, change))
    doc = json.loads((EXAMPLE / "line.lgproj").read_text())
    doc["lattice_path"] = f"{deck_in}/line.dat" if deck_in else "line.dat"
    (folder / "line.lgproj").write_text(json.dumps(doc, indent=2))
    return folder / "line.lgproj"


def _campaign(tmp_path: Path, given: Path, **spec_changes) -> ReliabilityCampaign:
    spec = default_spec(str(given), preset="quick", name="t", legs=ONLY_FAULTS)
    for key, value in spec_changes.items():
        setattr(spec, key, value)
    return ReliabilityCampaign.create(tmp_path / "run", spec)


def _maps_of(lattice) -> list:
    return [Path(str(c.field_file)) for e in lattice.elements for _z, c in getattr(e, "children", None) or ()]


def _loads_alone(job: Path, *gone: Path) -> list:
    """The maps of the job's lattice once the folders ``gone`` are gone (the compute machine has the job only)."""
    for i, folder in enumerate(gone):
        folder.rename(folder.with_name(f"gone{i}"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                # a map that is not found is a warning of the parser
        maps = _maps_of(ReliabilityCampaign.load(job)._load()[0])
    assert all(job.resolve() in m.resolve().parents for m in maps)
    return maps


def _held(job: Path) -> list:
    return sorted(p.relative_to(job / "lattice").as_posix() for p in (job / "lattice").rglob("*") if p.is_file())


# ----------------------------------------------------------------------------------------------------------------------
# which files
# ----------------------------------------------------------------------------------------------------------------------
def test_the_files_of_a_lattice(tmp_path):
    """Every map of every group, each file once; the tables that carry a map's name; an RFQ's vane file."""
    project = _project(tmp_path / "proj")
    lat = common.load_input(str(project))[0]
    assert sorted(p.name for p in jobs.lattice_files(lat)) == sorted(MAPS)
    (tmp_path / "proj" / "quad.ouv").write_text("made up\n")
    (tmp_path / "proj" / "gap.scc").write_text("made up\n")
    (tmp_path / "proj" / "vanes.txt").write_text("made up\n")
    (tmp_path / "proj" / "quad.py").write_text("# not a file of the map\n")
    lat.rfq_geom_file = str(tmp_path / "proj" / "vanes.txt")
    assert sorted(p.name for p in jobs.lattice_files(lat)) == sorted((*MAPS, "quad.ouv", "gap.scc", "vanes.txt"))


def test_a_map_named_with_one_of_its_endings(tmp_path):
    """A deck may name a map as ``quad.bsx``: the reader takes all components of ``quad``, and so does the job."""
    def with_endings(deck):
        for a, b in ((" quad\n", " quad.bsx\n"), (" steerer\n", " steerer.bsy\n"), (" gap\n", " gap.edz\n")):
            assert a in deck
            deck = deck.replace(a, b)
        return deck
    c = _campaign(tmp_path, _project(tmp_path / "proj", change=with_endings))
    assert len(_maps_of(c._load()[0])) == N_MAPS
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == sorted((*MAPS, "line.dat", "line.lgproj"))
    assert len(_loads_alone(job, tmp_path / "proj")) == N_MAPS


def test_the_vane_file_and_the_tables_go_along(tmp_path):
    """An RFQ's vane file that the deck names, and a map's aperture and compensation tables."""
    project = _project(tmp_path / "proj", deck_in="decks", maps_in="decks/maps", maps_path="maps",
                       change=lambda deck: deck.replace("FREQ 350\n", "FREQ 350\nRFQ_GEOM 1 rfq/vanes.txt\n"))
    (tmp_path / "proj" / "decks" / "rfq").mkdir()
    (tmp_path / "proj" / "decks" / "rfq" / "vanes.txt").write_text("made up\n")
    lat, cfg, conv = common.load_input(str(project))[:3]
    (tmp_path / "proj" / "decks" / "maps" / "quad.ouv").write_text("made up\n")      # (as if the maps had them)
    (tmp_path / "proj" / "decks" / "maps" / "gap.scc").write_text("made up\n")
    stand_in = SimpleNamespace(input_path=project, _load=lambda: (lat, cfg, conv))
    rel, copied, left, _ini = jobs._relative_lattice_layout(stand_in, tmp_path / "job", True)
    assert rel == "lattice/line.lgproj" and not left and len(copied) == 10
    held = _held(tmp_path / "job")
    assert {"decks/rfq/vanes.txt", "decks/maps/quad.ouv", "decks/maps/gap.scc", "decks/line.dat"} <= set(held)


def test_the_parser_notes_what_a_deck_names_by_an_absolute_path(tmp_path):
    """A map or a vane file named with its whole path is found at that one place by any copy of the deck; named
    relative to the deck, or through a relative FIELD_MAP_PATH, it moves with the deck."""
    from linac_gen.io.tracewin_parser import parse_tracewin
    _maps_into(tmp_path)
    (tmp_path / "vanes.txt").write_text("made up\n")

    def files(*cards):
        (tmp_path / "deck.dat").write_text("FREQ 350\n" + "\n".join(cards) + "\nDRIFT 80 15 0\nEND\n")
        lat, _meta = parse_tracewin(tmp_path / "deck.dat")
        return {f.name: fixed for f, fixed in jobs.lattice_files(lat, how=True)}

    gap_here = "B1 : FIELD_MAP 100 100 -90 15 0 4 0 0 gap"
    assert files(gap_here, "RFQ_GEOM 1 vanes.txt") == {"gap.edz": False, "vanes.txt": False}
    assert files(gap_here, f"RFQ_GEOM 1 {tmp_path / 'vanes.txt'}") == {"gap.edz": False, "vanes.txt": True}
    assert files(f"B1 : FIELD_MAP 100 100 -90 15 0 4 0 0 {tmp_path / 'gap'}") == {"gap.edz": True}
    assert files("FIELD_MAP_PATH .", gap_here) == {"gap.edz": False}
    assert files(f"FIELD_MAP_PATH {tmp_path}", gap_here) == {"gap.edz": True}
    # the card holds for the maps behind it only, and a later card decides anew
    quad = "Q1 : FIELD_MAP 70 160 0 15 17 0 0 0 quad"
    mixed = files(quad, f"FIELD_MAP_PATH {tmp_path}", gap_here, "FIELD_MAP_PATH .", "C1 : FIELD_MAP 70 160 0 15 0 0 0 0 steerer")
    assert mixed == {**{f"quad.bs{c}": False for c in "xyz"}, "gap.edz": True, **{f"steerer.bs{c}": False for c in "xyz"}}


# ----------------------------------------------------------------------------------------------------------------------
# where they go
# ----------------------------------------------------------------------------------------------------------------------
def test_a_job_with_its_files_loads_where_the_project_is_gone(tmp_path):
    """Maps next to the deck: the job has them next to its copy of the deck, and loads without the project."""
    c = _campaign(tmp_path, _project(tmp_path / "proj"))
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == sorted((*MAPS, "line.dat", "line.lgproj"))
    text = (job / "README.txt").read_text()
    assert "Files of the lattice in this folder" in text and ": 7, at the places" in text and "NOT in this folder" not in text
    assert len(_loads_alone(job, tmp_path / "proj")) == N_MAPS


def test_the_option_is_needed(tmp_path):
    """Without ``--bundle-fields`` the job has the deck and the project file only, as it always had."""
    c = _campaign(tmp_path, _project(tmp_path / "proj"))
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"])
    assert _held(job) == ["line.dat", "line.lgproj"]
    assert "Files of the lattice" not in (job / "README.txt").read_text()
    assert json.loads((job / "campaign.json").read_text())["input"] == "lattice/line.lgproj"


def test_maps_in_a_folder_of_their_own(tmp_path):
    """The deck one folder below the project file, the maps in a folder beside it that a FIELD_MAP_PATH card names: the
    job keeps all three places."""
    c = _campaign(tmp_path, _project(tmp_path / "proj", deck_in="decks", maps_in="maps", maps_path="../maps"))
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == sorted(("decks/line.dat", "line.lgproj", *(f"maps/{m}" for m in MAPS)))
    assert len(_loads_alone(job, tmp_path / "proj")) == N_MAPS


def test_maps_two_folders_above_a_deck_given_by_itself(tmp_path):
    """A deck in ``site/area/line`` that takes its maps from a folder shared by the site (``../../Fields``).  The job
    keeps the two folders above the deck, under their names, so that the place of the maps lies inside it."""
    (tmp_path / "site" / "area" / "line").mkdir(parents=True)
    _maps_into(tmp_path / "site" / "Fields")
    deck = tmp_path / "site" / "area" / "line" / "line.dat"
    deck.write_text(_deck("../../Fields"))
    c = _campaign(tmp_path, deck)
    job = jobs.export_job(c, tmp_path / "out" / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == sorted(("area/line/line.dat", *(f"Fields/{m}" for m in MAPS)))
    assert json.loads((job / "campaign.json").read_text())["input"] == "lattice/area/line/line.dat"
    assert "NOT in this folder" not in (job / "README.txt").read_text()
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["job"]        # nothing beside the job folder
    assert len(_loads_alone(job, tmp_path / "site")) == N_MAPS


@pytest.mark.parametrize("bundle", [False, True])
def test_a_project_file_two_folders_below_its_deck(tmp_path, bundle):
    """``lattice_path = ../../decks/line.dat``.  Up to 1.28.1 the copy of the deck was written two folders above
    ``lattice/``, outside the job folder.  The project file now goes two folders below ``lattice/``."""
    (tmp_path / "site" / "studies" / "one").mkdir(parents=True)
    (tmp_path / "site" / "decks").mkdir()
    _maps_into(tmp_path / "site" / "decks")
    (tmp_path / "site" / "decks" / "line.dat").write_text(_deck())
    doc = json.loads((EXAMPLE / "line.lgproj").read_text())
    doc["lattice_path"] = "../../decks/line.dat"
    project = tmp_path / "site" / "studies" / "one" / "p.lgproj"
    project.write_text(json.dumps(doc, indent=2))
    c = _campaign(tmp_path, project)
    job = jobs.export_job(c, tmp_path / "out" / "deep" / "job", legs=["faults"], bundle_fields=bundle)
    want = ["decks/line.dat", "studies/one/p.lgproj"] + ([f"decks/{m}" for m in MAPS] if bundle else [])
    assert _held(job) == sorted(want)
    assert [p.name for p in (tmp_path / "out").rglob("*") if p.is_file() and job not in p.parents] == []
    if bundle:
        assert len(_loads_alone(job, tmp_path / "site")) == N_MAPS


# ----------------------------------------------------------------------------------------------------------------------
# links
# ----------------------------------------------------------------------------------------------------------------------
def _link(link: Path, to, *, folder: bool) -> None:
    try:
        link.symlink_to(to, target_is_directory=folder)
    except OSError:
        pytest.skip("no links on this file system")


def test_a_linked_folder_of_maps_is_copied_as_files(tmp_path):
    """A folder of maps that is a link inside the project (as a shared folder of field maps often is): the job gets the
    files themselves, under the folder's name."""
    kept = tmp_path / "shared"
    project = _project(tmp_path / "proj", maps_in="here", maps_path="Maps")
    (tmp_path / "proj" / "here").rename(kept)
    _link(tmp_path / "proj" / "Maps", kept, folder=True)
    c = _campaign(tmp_path, project)
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    copies = [job / "lattice" / "Maps" / name for name in MAPS]
    assert all(p.is_file() and not p.is_symlink() for p in copies) and not (job / "lattice" / "Maps").is_symlink()
    assert len(_loads_alone(job, tmp_path / "proj", kept)) == N_MAPS


def test_a_project_reached_through_a_linked_folder(tmp_path):
    """The project is named through a folder that is a link (a home folder on another disk, a temporary folder on
    macOS).  The loader resolves the link for the maps and not for the project file: they are the same place."""
    real = tmp_path / "real"
    _project(real / "proj")
    _link(tmp_path / "via", real, folder=True)
    c = _campaign(tmp_path, tmp_path / "via" / "proj" / "line.lgproj")
    assert "via" in c.input_path.parts                                # (named through the link, as given)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == sorted((*MAPS, "line.dat", "line.lgproj"))


def test_a_deck_in_a_linked_folder_with_its_maps_above(tmp_path):
    """The project names its deck through a linked folder (``cur -> archive/2026/v2``), and the deck its maps as
    ``../maps``: that is ``archive/2026/maps`` here, and ``maps`` beside ``cur`` in the job, where ``cur`` is a plain
    folder."""
    proj = tmp_path / "proj"
    (proj / "archive" / "2026" / "v2").mkdir(parents=True)
    _maps_into(proj / "archive" / "2026" / "maps")
    (proj / "archive" / "2026" / "v2" / "line.dat").write_text(_deck("../maps"))
    _link(proj / "cur", Path("archive") / "2026" / "v2", folder=True)
    doc = json.loads((EXAMPLE / "line.lgproj").read_text())
    doc["lattice_path"] = "cur/line.dat"
    (proj / "line.lgproj").write_text(json.dumps(doc, indent=2))
    c = _campaign(tmp_path, proj / "line.lgproj")
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == sorted(("cur/line.dat", "line.lgproj", *(f"maps/{m}" for m in MAPS)))
    assert len(_loads_alone(job, proj)) == N_MAPS


def test_maps_that_are_links(tmp_path):
    """The maps in ``../maps`` are links to files kept elsewhere: the job gets files, at the place the deck names."""
    proj = tmp_path / "proj"
    project = _project(proj, deck_in="decks", maps_in="decks/store", maps_path="../maps")
    (proj / "maps").mkdir()
    for name in MAPS:
        _link(proj / "maps" / name, Path("..") / "decks" / "store" / name, folder=False)
    c = _campaign(tmp_path, project)
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == sorted(("decks/line.dat", "line.lgproj", *(f"maps/{m}" for m in MAPS)))
    assert not any(p.is_symlink() for p in (job / "lattice" / "maps").iterdir())
    assert len(_loads_alone(job, proj)) == N_MAPS


def test_a_deck_that_is_a_link(tmp_path):
    """``line.dat -> store/v3/line.dat`` with the maps beside the real deck: the loader reads them from there, and the
    job's deck, a plain file, has them beside it."""
    proj = tmp_path / "proj"
    (proj / "store" / "v3").mkdir(parents=True)
    _maps_into(proj / "store" / "v3")
    (proj / "store" / "v3" / "line.dat").write_text(_deck())
    _link(proj / "line.dat", Path("store") / "v3" / "line.dat", folder=False)
    doc = json.loads((EXAMPLE / "line.lgproj").read_text())
    (proj / "line.lgproj").write_text(json.dumps(doc, indent=2))
    c = _campaign(tmp_path, proj / "line.lgproj")
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == sorted((*MAPS, "line.dat", "line.lgproj")) and not (job / "lattice" / "line.dat").is_symlink()
    assert len(_loads_alone(job, proj)) == N_MAPS


# ----------------------------------------------------------------------------------------------------------------------
# what cannot go along, and the other files of an input
# ----------------------------------------------------------------------------------------------------------------------
def test_maps_named_absolutely_are_listed_not_taken(tmp_path):
    """A deck that names its maps by an absolute path finds them only there: the job says which files it lacks."""
    far = tmp_path / "far"
    c = _campaign(tmp_path, _project(tmp_path / "proj", maps_in="../far", maps_path=str(far)))
    with pytest.warns(UserWarning, match="7 file.s. of the input are not in the job"):
        job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == ["line.dat", "line.lgproj"]
    text = (job / "README.txt").read_text()
    assert ": 0, at the places" in text and "NOT in this folder" in text
    assert all(f"{name}\n" in text for name in MAPS)
    assert not [p for p in tmp_path.rglob("quad.bsx") if "far" not in p.parts]       # nowhere else either


def test_a_project_that_names_its_deck_absolutely(tmp_path):
    """A project saved on another disk than its deck names the deck with its whole path.  The copy of the project file
    reads the deck, and the deck its maps, at that place: the job says so, and copies no map to where nothing looks."""
    decks = tmp_path / "decks"
    _maps_into(decks)
    (decks / "line.dat").write_text(_deck())
    (tmp_path / "proj").mkdir()
    doc = json.loads((EXAMPLE / "line.lgproj").read_text())
    doc["lattice_path"] = str(decks / "line.dat")
    (tmp_path / "proj" / "line.lgproj").write_text(json.dumps(doc, indent=2))
    c = _campaign(tmp_path, tmp_path / "proj" / "line.lgproj")
    with pytest.warns(UserWarning, match="8 file.s. of the input are not in the job"):
        job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert _held(job) == ["line.lgproj"]
    text = (job / "README.txt").read_text()
    assert f"    {decks / 'line.dat'}\n" in text and all(f"{name}\n" in text for name in MAPS)
    with pytest.warns(UserWarning, match="1 file.s. of the input are not in the job"):     # without the option: the deck
        jobs.export_job(c, tmp_path / "job2", legs=["faults"])


@pytest.mark.parametrize("named", ["auto", "elsewhere"])
def test_the_options_file_of_a_deck_goes_along(tmp_path, named):
    """A campaign on a deck given by itself takes its beam from the deck's TraceWin options file: the file next to the
    deck, or one that is named.  The job has it next to its deck, and its campaign names that one."""
    proj = tmp_path / "proj"
    _maps_into(proj)
    (proj / "line.dat").write_text(_deck())
    if named == "auto":
        shutil.copy2(INI, proj / "line.ini")
        given = "auto"
    else:
        (tmp_path / "other").mkdir()
        shutil.copy2(INI, tmp_path / "other" / "beam_of_march.ini")
        given = str(tmp_path / "other" / "beam_of_march.ini")
    c = _campaign(tmp_path, proj / "line.dat", tracewin_ini=given)
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"])                       # (with or without the option)
    assert _held(job) == ["line.dat", "line.ini"]
    assert (job / "lattice" / "line.ini").read_bytes() == INI.read_bytes()
    assert json.loads((job / "campaign.json").read_text())["tracewin_ini"] == "auto"
    full = jobs.export_job(c, tmp_path / "full", legs=["faults"], bundle_fields=True)
    gone = [proj] + ([tmp_path / "other"] if named != "auto" else [])
    assert len(_loads_alone(full, *gone)) == N_MAPS


def test_an_export_begun_again_replaces_a_map_cut_short(tmp_path):
    """An export that was stopped while it copied a map leaves a part of the file and no ``job.json``.  Begun again into
    the same folder, it copies the whole file."""
    c = _campaign(tmp_path, _project(tmp_path / "proj"))
    (tmp_path / "job" / "lattice").mkdir(parents=True)
    (tmp_path / "job" / "lattice" / "quad.bsx").write_bytes((EXAMPLE / "quad.bsx").read_bytes()[:1000])
    job = jobs.export_job(c, tmp_path / "job", legs=["faults"], bundle_fields=True)
    assert (job / "lattice" / "quad.bsx").read_bytes() == (EXAMPLE / "quad.bsx").read_bytes()
    assert len(_loads_alone(job, tmp_path / "proj")) == N_MAPS


def test_the_beam_file_goes_along_beside_the_project_file(tmp_path):
    """A distribution file that the project names by a relative path: the same place relative to the project file,
    where the job's copy of the project file finds it.  Named absolutely, or given another way, it is listed."""
    from linac_gen.io.project import load_project
    project = _project(tmp_path / "proj", deck_in="decks", maps_in="decks")
    (tmp_path / "proj" / "beam").mkdir()
    (tmp_path / "proj" / "beam" / "in.dst").write_bytes(b"made up")
    doc = json.loads(project.read_text())
    doc["beam"]["distribution_file"] = "beam/in.dst"
    project.write_text(json.dumps(doc, indent=2))
    lat, cfg, conv = common.load_input(str(project))[:3]
    assert Path(cfg.distribution_file) == (tmp_path / "proj" / "beam" / "in.dst").resolve()
    stand_in = SimpleNamespace(input_path=project, _load=lambda: (lat, cfg, conv))
    rel, copied, left, _ini = jobs._relative_lattice_layout(stand_in, tmp_path / "job", True)
    assert rel == "lattice/line.lgproj" and not left and len(copied) == 8
    assert (tmp_path / "job" / "lattice" / "beam" / "in.dst").read_bytes() == b"made up"
    in_job = Path(load_project(tmp_path / "job" / "lattice" / "line.lgproj").beam.distribution_file)
    assert in_job == (tmp_path / "job" / "lattice" / "beam" / "in.dst").resolve()
    # named by an absolute path in the project file, the job's copy of that file would not look beside itself
    doc["beam"]["distribution_file"] = str(tmp_path / "proj" / "beam" / "in.dst")
    project.write_text(json.dumps(doc, indent=2))
    _rel, copied, left, _ini = jobs._relative_lattice_layout(stand_in, tmp_path / "job2", True)
    assert [f.name for f in left] == ["in.dst"] and len(copied) == 7 and not (tmp_path / "job2" / "lattice" / "beam").exists()
    # another file than the project names (the campaign's own setting): listed too
    doc["beam"]["distribution_file"] = "beam/in.dst"
    project.write_text(json.dumps(doc, indent=2))
    (tmp_path / "proj" / "beam" / "other.dst").write_bytes(b"another")
    cfg.distribution_file = str(tmp_path / "proj" / "beam" / "other.dst")
    _rel, copied, left, _ini = jobs._relative_lattice_layout(stand_in, tmp_path / "job3", True)
    assert [f.name for f in left] == ["other.dst"] and len(copied) == 7
