"""Job export / import: run the heavy waves of a campaign elsewhere.

``export_job`` writes ``job.json`` (the spec, both hashes, the expected
items), the manifests, pins, circuits, draws and a copy of the deck at
the same relative depth (``--bundle-fields`` also copies the files the
lattice is read from besides its deck -- field maps with their aperture
and compensation tables, an RFQ's vane file, the beam's distribution file
-- to the places where the copied deck and project look for them; the
folders above the input that a relative name reaches go into the job too).
``reliability run <job dir>`` on the remote executes the pending
items with resume.  ``import_results`` checks both hashes and every
item's status / results file before copying into the campaign, never
overwrites an ``ok`` item, and writes ``import.json``.

A campaign whose forward runs use surrogates (``reliability run
--surrogates``) says so in ``surrogates.json``; the job takes that along,
and an import refuses runs that were made otherwise than the campaign's.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
import warnings
from pathlib import Path

from linac_gen.reliability.spec import spec_sha256

__all__ = ["export_job", "import_results", "surrogate_model", "surrogate_words", "surrogates_record"]

_JOB_KIND = "linac_gen_reliability_job"


def surrogates_record(folder) -> dict | None:
    """What ``reliability run --surrogates`` wrote of its choice into a campaign's or a job's folder; None without."""
    try:
        choice = json.loads((Path(folder) / "surrogates.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return choice if isinstance(choice, dict) else None


def surrogate_model(choice) -> tuple:
    """What a recorded choice makes a campaign's forward runs: the weights they use, or none (native)."""
    if not choice or not choice.get("use"):
        return ()
    return tuple(tuple(w) for w in choice.get("weights") or ())


def surrogate_words(choice) -> str:
    if not surrogate_model(choice):
        return "natively"
    return f"with the surrogates of {','.join(choice.get('surrogates') or ())}"


def lattice_files(lattice, *, how: bool = False) -> list:
    """The files a lattice is read from besides its deck, as absolute paths,
    each once, in the lattice's order: for every field map -- also each map
    of a group of superposed maps -- the files that carry the map's name
    (its field components, its aperture table ``.ouv`` and its compensation
    table ``.scc`` where they exist), and the vane file of an ``RFQ_GEOM``
    card.  A deck may name a map with one of its endings (``quad.bsx``): the
    reader takes the name without it, and so does this list.  ``how``: pairs
    ``(path, fixed)`` instead, ``fixed`` true for a file that the deck names
    by an absolute path (the parser's ``lattice.absolute_files``): a copy of
    the deck elsewhere looks for it at that one place."""
    from linac_gen.io.tracewin_fieldmap_reader import _KNOWN_SUFFIXES, _strip_known_suffix
    fixed_names = {os.path.abspath(str(p)) for p in getattr(lattice, "absolute_files", None) or ()}
    found, seen = [], set()

    def take(path, fixed: bool) -> None:
        path = os.path.abspath(str(path))
        if path not in seen and os.path.isfile(path):
            seen.add(path)
            found.append((Path(path), fixed))

    def of(element) -> None:
        named = getattr(element, "field_file", None)
        if named:
            fixed = os.path.abspath(str(named)) in fixed_names
            take(named, fixed)                     # a file of its own (a table with another ending)
            prefix = _strip_known_suffix(str(named))
            for suffix in (*_KNOWN_SUFFIXES, ".scc"):
                take(prefix + suffix, fixed)
        for _z, child in getattr(element, "children", None) or ():
            of(child)

    for element in lattice.elements:
        of(element)
    vanes = getattr(lattice, "rfq_geom_file", None)
    if vanes:
        take(vanes, os.path.abspath(str(vanes)) in fixed_names)
    return found if how else [f for f, _fixed in found]


def _climbs(rel: str) -> int:
    """How many folders a relative path goes up before it goes down."""
    n = 0
    for part in Path(rel).parts:
        if part != "..":
            break
        n += 1
    return n


def _relative_lattice_layout(campaign, job_dir: Path, bundle_fields: bool) -> tuple:
    """Copy the campaign's input into the job below ``lattice/``: the deck or
    the project file, a project's deck, and the TraceWin options file of a
    deck given by itself.  The copies are byte for byte the originals (the
    digest is of the deck), so every file has to lie where the unchanged
    input looks for it: at the same place RELATIVE to the input as here.

    ``bundle_fields``: also the files of :func:`lattice_files`, which the
    deck names relative to its own folder (next to it, or where a relative
    ``FIELD_MAP_PATH`` points), and the beam's distribution file where a
    project names it by a relative path.

    Where a name climbs above the input's folder (a deck two folders below
    the project file's ``../../decks``, maps in ``../../Fields``), the input
    goes as many folders below ``lattice/`` as the highest climb, under the
    names those folders have here, so that every place lies inside
    ``lattice/``.  Without a climb the input is ``lattice/<name>``, as it
    always was.

    Not taken along, because the copied input would not look in the job: a
    file that the deck names by an absolute path; a beam file that is named
    absolutely or given outside the project file; everything, where a project
    names its deck by an absolute path (or the deck is not beside the project
    file).  These are returned and reported.

    Returns ``(the job-relative input path, the lattice's files and beam file
    that were copied, what could not be taken along, whether the options file
    went along as the deck's sibling)``.

    Up to 1.28.1 the field files were looked for under attributes that no
    element has (``field_path``, ``field_data.path``), so none was copied;
    and a project's deck path that climbs two folders was written outside the
    job folder."""
    src = Path(campaign.input_path)
    top = Path(os.path.abspath(job_dir)) / "lattice"
    here = Path(os.path.abspath(src.parent))       # the input's folder: every place is relative to it
    wanted = []                                    # (file, its path relative to the input's folder, is it one of the lattice's)
    left = []
    deck_rel = src.name                            # where the deck is, seen from the input's folder
    base = here                                    # where the deck's relative names start, as the loader has it
    beam_named = None
    sibling_ini = False
    if src.suffix.lower() == ".lgproj":
        deck_rel, base, named = None, None, ""
        try:
            doc = json.loads(src.read_text(encoding="utf-8"))
            named = str(doc.get("lattice_path", "") or "")
            beam_named = (doc.get("beam") or {}).get("distribution_file")
        except (OSError, json.JSONDecodeError):
            pass
        if named and not os.path.isabs(named) and (src.parent / named).is_file():
            deck_rel = os.path.normpath(named)
            wanted.append((src.parent / named, deck_rel, False))
            base = (src.parent / named).resolve().parent       # the project loader resolves the deck's path
        elif named:
            # named absolutely, or found from the working folder only: the copy of the project
            # file names the same place, and that is where its deck and the deck's files are read
            left.append(Path(named) if os.path.isabs(named) else Path(os.path.abspath(named)))
    else:
        ini = getattr(getattr(campaign, "spec", None), "tracewin_ini", None)
        if ini:
            try:
                from linac_gen.io.tracewin_ini import resolve_tracewin_ini
                found = resolve_tracewin_ini(str(src), ini)
            except (ValueError, OSError):
                found = None
            if found is not None:                  # as the deck's sibling, whatever its name here
                wanted.append((Path(found), str(Path(src.name).with_suffix(".ini")), False))
                sibling_ini = True
    if bundle_fields:
        lat, cfg, _v = campaign._load()
        for f, fixed in lattice_files(lat, how=True):
            rel = None
            if deck_rel is not None and not fixed:
                try:                               # as the deck spells it: the parser joins the name to the deck's folder
                    rel = os.path.normpath(os.path.join(os.path.dirname(deck_rel),
                                                        os.path.relpath(f, os.path.abspath(base))))
                except ValueError:                 # another drive
                    rel = None
            if rel is None:
                left.append(f)
            else:
                wanted.append((f, rel, True))
        beam_file = getattr(cfg, "distribution_file", None)
        if beam_file and Path(beam_file).is_file():
            beam_file = Path(os.path.abspath(str(beam_file)))
            named_here = (src.parent / str(beam_named)) if beam_named and not os.path.isabs(str(beam_named)) else None
            if named_here is not None and named_here.is_file() and named_here.resolve() == beam_file.resolve():
                wanted.append((named_here, os.path.normpath(str(beam_named)), True))
            else:                                  # an absolute name, or a file given outside the project file
                left.append(beam_file)
    # the folders above the input that a relative name reaches go into the job with it
    depth = len(here.parts) - 1
    fits = [w for w in wanted if _climbs(w[1]) <= depth]
    left += [w[0] for w in wanted if _climbs(w[1]) > depth]
    above = max([_climbs(rel) for _f, rel, _is in fits], default=0)
    under = top.joinpath(*here.parts[len(here.parts) - above:]) if above else top
    under.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, under / src.name)
    copied = []
    for f, rel, of_the_lattice in fits:
        place = Path(os.path.normpath(os.path.join(under, rel)))
        place.relative_to(top)                     # (inside lattice/ by construction)
        place.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(shutil.SameFileError):
            shutil.copy2(f, place)                 # always anew: a copy cut short by an interrupted export must not stay
        if of_the_lattice:
            copied.append(place)
    return (under / src.name).relative_to(top.parent).as_posix(), copied, left, sibling_ini


def export_job(campaign, job_dir, *, legs=None, bundle_fields: bool = False) -> Path:
    job_dir = Path(job_dir)
    if (job_dir / "job.json").exists():
        raise FileExistsError(f"{job_dir}/job.json already exists")
    job_dir.mkdir(parents=True, exist_ok=True)
    plan = campaign.plan(legs)
    legs = list(plan)
    expected = [{"id": it["id"], "leg": it["leg"], "kind": it.get("kind", "point")}
                for items in plan.values() for it in items]
    rel, bundled, left_out, sibling_ini = _relative_lattice_layout(campaign, job_dir, bundle_fields)
    if left_out:
        warnings.warn(
            f"{len(left_out)} file(s) of the input are not in the job {job_dir.name}, because the input names them "
            f"by an absolute path ({', '.join(str(f) for f in left_out[:3])}"
            f"{', ...' if len(left_out) > 3 else ''}). The compute machine needs them at the same path.", stacklevel=2)
    # completed items of the exported legs travel with the job, so the
    # remote resumes instead of re-running them
    for items in plan.values():
        for it in items:
            if campaign._is_complete(it):
                src = campaign._status_path(it)
                dst = job_dir / src.relative_to(campaign.dir)
                if it.get("kind") == "point":
                    shutil.copytree(src.parent, dst.parent, dirs_exist_ok=True)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
    spec = campaign.spec
    (job_dir / "plan").mkdir(exist_ok=True)
    for p in campaign.plan_dir.glob("manifest*.json"):
        if p.name != "manifest.json" and not json.loads(p.read_text(encoding="utf-8")):
            continue                              # an empty dynamic wave is not a plan
        shutil.copy2(p, job_dir / "plan" / p.name)
    for name in ("pins.json", "circuits.json", "surrogates.json"):
        if (campaign.dir / name).exists():
            shutil.copy2(campaign.dir / name, job_dir / name)
    draws = campaign.legs_dir / "imperfections" / "draws"
    if draws.exists():
        shutil.copytree(draws, job_dir / "legs" / "imperfections" / "draws", dirs_exist_ok=True)
    blocks = campaign.legs_dir / "availability" / "blocks.csv"
    if blocks.exists():                           # the campaign's pinned block table
        (job_dir / "legs" / "availability").mkdir(parents=True, exist_ok=True)
        shutil.copy2(blocks, job_dir / "legs" / "availability" / "blocks.csv")
    # the job's spec is the campaign's DOCUMENT with only the relocated paths
    # patched (paths are outside the identity), never a re-serialisation of
    # the preset-filled spec: a default key added since the campaign was
    # created would change the stored hash and the remote would refuse it
    doc = json.loads((campaign.dir / "campaign.json").read_text(encoding="utf-8"))
    doc["input"] = rel
    if sibling_ini:
        doc["tracewin_ini"] = "auto"               # the options file went along as the deck's sibling
    doc["circuits"] = None
    # availability.blocks stays as written (it is part of the identity); the
    # remote reads the pinned copy above first and never needs that path
    doc["lattice_sha256"] = spec.lattice_sha256
    doc["spec_sha256"] = spec.spec_sha256
    (job_dir / "campaign.json").write_text(json.dumps(doc, indent=2, default=str) + "\n", encoding="utf-8")
    job = {"__kind__": _JOB_KIND, "__version__": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "campaign_dir": str(campaign.dir), "name": spec.name, "legs": legs,
           "lattice_sha256": spec.lattice_sha256, "spec_sha256": spec.spec_sha256,
           "expected": expected}
    (job_dir / "job.json").write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
    legs_opt = ",".join(legs)
    choice = surrogates_record(campaign.dir)
    with_them, needed = "", ""
    if surrogate_model(choice):
        with_them = f" --surrogates {','.join(choice.get('surrogates') or ('auto',))}"
        needed = ("The campaign's runs use surrogates, so the job's have to: --surrogates names their folders, which\n"
                  "the compute machine needs as they are here.  Runs made without them are not imported.\n\n")
    files = ""
    if bundle_fields:
        files = (f"Files of the lattice in this folder (field maps and their tables, RFQ and beam files): "
                 f"{len(bundled)}, at the places where the deck looks for them.\n")
    if left_out:
        files += ("NOT in this folder, because the input names them by an absolute path; the compute machine needs\n"
                  "them at the same path:\n" + "".join(f"    {f}\n" for f in left_out))
    if files:
        files += "\n"
    (job_dir / "README.txt").write_text(
        "HELIX reliability job\n\n"
        f"Legs: {legs_opt}\n\n{files}"
        f"Run on the compute machine (resume-by-default; the legs above are the default):\n"
        f"    PYTHONPATH=.:gui python -m linac_gen reliability run {job_dir.name} --legs {legs_opt} --parallel N"
        f"{with_them}\n\n{needed}"
        f"Then copy the folder back and import into the campaign:\n"
        f"    python -m linac_gen reliability import {job_dir.name} --into {campaign.dir}\n",
        encoding="utf-8")
    return job_dir


def import_results(job_dir, campaign, *, allow_partial: bool = False) -> dict:
    job_dir = Path(job_dir)
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    if job.get("__kind__") != _JOB_KIND:
        raise ValueError(f"{job_dir}/job.json is not a {_JOB_KIND}")
    spec = campaign.spec
    if job.get("lattice_sha256") != spec.lattice_sha256:
        raise RuntimeError("job lattice sha differs from the campaign's -- refusing")
    if job.get("spec_sha256") != spec.spec_sha256 or spec_sha256(spec) != spec.spec_sha256:
        raise RuntimeError("job spec sha differs from the campaign's -- refusing")
    # the job's NON-EMPTY dynamic manifests join the campaign's plan (an
    # empty one means the wave had nothing to plan from over there)
    for p in (job_dir / "plan").glob("manifest_*.json"):
        dst = campaign.plan_dir / p.name
        if not dst.exists() and json.loads(p.read_text(encoding="utf-8")):
            shutil.copy2(p, dst)
    plan = campaign.plan()
    by_id = {it["id"]: it for items in plan.values() for it in items}
    from linac_gen.reliability.campaign import ReliabilityCampaign, deck_sha256
    deck_sha = deck_sha256(campaign.input_path)
    remote = ReliabilityCampaign.__new__(ReliabilityCampaign)
    remote.dir = job_dir
    remote.spec = spec
    remote.legs_dir = job_dir / "legs"
    remote.plan_dir = job_dir / "plan"
    # everything the job's own plan lists for its legs — the waves it
    # planned while running are part of it, not only the items frozen at
    # export time
    job_legs = job.get("legs") or sorted({e["leg"] for e in job.get("expected", [])})
    remote_items = {}
    for exp in job.get("expected", []):
        remote_items[exp["id"]] = exp
    for p in (job_dir / "plan").glob("manifest_*.json"):
        for it in json.loads(p.read_text(encoding="utf-8")) or []:
            if it.get("leg") in job_legs:
                remote_items.setdefault(it["id"], {"id": it["id"], "leg": it["leg"],
                                                   "kind": it.get("kind", "point")})
    imported, skipped, missing, bad, to_copy = [], [], [], [], []
    for exp in remote_items.values():
        it = by_id.get(exp["id"])
        if it is None:
            bad.append(f"{exp['id']}: not in the campaign plan")
            continue
        src_status = remote._status_path(it)
        if not src_status.exists():
            missing.append(exp["id"])
            continue
        if it.get("kind") == "point":
            if not (remote.item_dir(it) / "results.h5").exists() or (remote.item_dir(it) / "results.h5.part").exists():
                bad.append(f"{exp['id']}: no complete results.h5")
                continue
            try:
                from linac_gen.study.observables import read_provenance
                prov = read_provenance(str(remote.item_dir(it) / "results.h5"))
            except Exception:                     # noqa: BLE001
                prov = {}
            sha = prov.get("lattice_sha256")
            if sha and sha != deck_sha:
                bad.append(f"{exp['id']}: results.h5 provenance sha differs")
                continue
        cur = campaign.item_status(it)
        if cur is not None and not cur.get("error") and cur.get("status", "ok") == "ok":
            skipped.append(exp["id"])
            continue
        to_copy.append((it, src_status))
    # one equation of motion in static magnetic maps for the job's multiparticle results and those the campaign has
    # already
    from linac_gen.cli.common import mixed_static_map_slopes
    took = {it["id"] for it, _src in to_copy}
    files = [(it["id"], (remote if it["id"] in took else campaign).item_dir(it) / "results.h5")
             for items in plan.values() for it in items if campaign._is_multiparticle(it)
             and (it["id"] in took or campaign._is_complete(it))]
    mixed = took and mixed_static_map_slopes("the campaign with this job", campaign.input_path,
                                             [f for f in files if f[1].exists()])
    if mixed:
        bad.append(f"{mixed[0]}  Run the job with the HELIX and the options that made the campaign's own runs.")
    # and one way of making the forward runs, with the campaign's surrogates or natively
    mp = (spec.forward or {}).get("mode") == "mp"

    def forward(it) -> bool:
        return it.get("kind") == "point" and campaign._is_multiparticle(it) == mp

    theirs, ours = surrogates_record(job_dir), surrogates_record(campaign.dir)
    other = any(forward(it) for it, _src in to_copy) and surrogate_model(theirs) != surrogate_model(ours)
    if other and any(forward(it) and campaign._is_complete(it) for it in by_id.values()):
        bad.append(f"its runs were made {surrogate_words(theirs)}, the campaign's own {surrogate_words(ours)}")
    # validate everything first: a refused import copies nothing
    if bad:
        raise RuntimeError("job results refused:\n  - " + "\n  - ".join(bad))
    if missing and not allow_partial:
        raise RuntimeError(f"{len(missing)} expected item(s) missing from the job "
                           f"(use --allow-partial to import the rest): {', '.join(missing[:8])}")
    if other:                                     # the campaign has none of these runs yet: it goes on as the job began
        (campaign.dir / "surrogates.json").write_text(json.dumps(theirs or {"use": False}, indent=1) + "\n",
                                                      encoding="utf-8")
    for it, src_status in to_copy:
        dst_status = campaign._status_path(it)
        dst_status.parent.mkdir(parents=True, exist_ok=True)
        if it.get("kind") == "point":
            shutil.copytree(remote.item_dir(it), campaign.item_dir(it), dirs_exist_ok=True)
        else:
            shutil.copy2(src_status, dst_status)
        imported.append(it["id"])
    rec = {"job": str(job_dir), "imported": imported, "skipped_ok": skipped, "missing": missing,
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (campaign.dir / "import.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    return rec
