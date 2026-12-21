"""Pack the finished mesh of a cohort heart from its accepted run folder (``ct-pack-v1``, mesh).

    uv run python scripts/ct_inputs.py pack --case N --from RUN_FOLDER \\
        [--accepted TEXT ...] [--fit-folder FIT] [--rebuild DIR] [--beat-config JSON] [OUT_DIR]

writes ``bootstrap/ct<N>-mesh`` (or ``OUT_DIR``) in the format and with the tools of
``ct_inputs``: the finished heart, the epicardial fat, the seated coronary trees with their
registry, the whole-model configuration of the beat and the two small records of the
build that the later stages of the chain read (``coronary-selection.json``, the record of the heart
scale the trees were screened at, and ``build-record.json``, the numbers and labels of the build and
of the fit that the chain's receipts and caption draft report), each as an xz payload with the
sha256 of the payload and of the decoded file. A clone then runs the whole model without the
build::

    uv run python scripts/ct_inputs.py unpack --case N --pack mesh     # -> data/ct<N>-mesh
    uv run python -m cardioforger.components.ct_mesh.whole_model run --case N --output DIR

Nothing is read from the CT, and no seed pack is written: the pack is derived mesh only.

The run folder is the one that holds the build and the one-beat test of the heart: a rebuild
output (``rebuild/rebuild.json``: ``RUN/build/<case>/rebuild``, ``RUN/batch/<case>/rebuild``,
``RUN/<case>/rebuild`` or ``RUN/rebuild``), the whole-model configuration the beat ran with
(``RUN/beat/whole-model-config-*.json`` or ``RUN/whole-model-config-*.json``) and that beat's
output (``stages/`` and ``source-pin/`` next to the configuration or in ``RUN/run``). A folder
with another layout names its parts with ``--rebuild``, ``--beat-config`` and ``--beat-run``;
more than one candidate is a named error, never a guess.

The identity of the heart is tied, and a break is a named :class:`ct_inputs.PackError`:

* the build record (``rebuild.json``, no error) names the sha256 of the heart, fat, both coronary
  graphs and the registry, and the files packed are those files;
* the whole-model configuration of the beat names the same heart and fat by sha256 (and the file
  it names, when still on disk, has that hash);
* the beat completed (``beats`` stage exit 0).
"""

from __future__ import annotations

import datetime
import json
import shlex
import tempfile
from pathlib import Path

from cardioforger.core.hashing import file_sha256

from . import cohort_chain_report as report
from . import ct_inputs
from .ct_inputs import PackError

CONFIG_NAME = "whole-model-config.json"
HEART_NAME = "heart.npz"
FAT_NAME = "fat-best.npz"
TREES = ("arterial-graph.npz", "venous-graph.npz", "vessel-registry.json")
SELECTION_NAME = "coronary-selection.json"
BUILD_RECORD_NAME = "build-record.json"
BUILD_RECORD_SCHEMA = "ct-pack-build-record-v1"
BUILD_RECORD_NAMES = (SELECTION_NAME, BUILD_RECORD_NAME)
IDENTITY_KEYS = {
    HEART_NAME: "heart",
    FAT_NAME: "fat",
    "trees/arterial-graph.npz": "arterial_graph",
    "trees/venous-graph.npz": "venous_graph",
    "trees/vessel-registry.json": "registry",
}


# ---------------------------------------------------------------------------- locating


def _one(candidates, what, hint):
    found = [Path(c) for c in candidates]
    if len(found) == 1:
        return found[0]
    if not found:
        raise PackError(f"RunLayoutUnknown: no {what} found; name it with {hint}")
    listing = ", ".join(str(c) for c in found)
    raise PackError(
        f"RunLayoutAmbiguous: {len(found)} candidates for the {what} ({listing}); name it with {hint}"
    )


def find_rebuild(run, case):
    """The rebuild output of the run folder (holds ``rebuild.json``)."""
    run = Path(run)
    places = (
        run / "rebuild",
        run / "build" / str(case) / "rebuild",
        run / "batch" / str(case) / "rebuild",
        run / str(case) / "rebuild",
    )
    return _one(
        [p for p in places if (p / "rebuild.json").is_file()], "rebuild output", "--rebuild"
    )


def find_beat_config(run):
    """The whole-model configuration of the beat."""
    run = Path(run)
    found = sorted(run.glob("beat/whole-model-config-*.json")) + sorted(
        run.glob("whole-model-config-*.json")
    )
    return _one(found, "beat whole-model configuration", "--beat-config")


def find_beat_run(config_path, run):
    """The output directory of the beat run (``stages/`` and ``source-pin/``)."""
    places = (Path(config_path).parent / "run", Path(run) / "run")
    found = []
    for place in places:
        if (place / "stages").is_dir() and place not in found:
            found.append(place)
    return _one(found, "beat run output", "--beat-run")


# ---------------------------------------------------------------------------- identity


def tool_identity():
    """What wrote the pack, in terms that survive a rebase: the format version and the sha256 of
    the packing code (this module, the pack/unpack tool and its command-line wrapper)."""
    from cardioforger.core.artifacts import source_root

    files = {
        "ct_mesh/cohort_pack.py": Path(__file__),
        "ct_mesh/ct_inputs.py": Path(ct_inputs.__file__),
        "scripts/ct_inputs.py": source_root() / "scripts" / "ct_inputs.py",
    }
    return {
        "format": ct_inputs.FORMAT,
        "sha256": {
            name: file_sha256(path) if path.is_file() else None for name, path in files.items()
        },
    }


def _check_identity(case, rebuild_dir, files, config):
    """Tie the packed files to the build record and the beat configuration; the tie is returned."""
    record = report.load(Path(rebuild_dir) / "rebuild.json")
    if record is None:
        raise PackError(f"BuildRecordMissing: {Path(rebuild_dir) / 'rebuild.json'}")
    if str(record.get("case")) != str(case):
        raise PackError(f"BuildRecordOfAnotherCase: {rebuild_dir} is case {record.get('case')}")
    if record.get("error"):
        raise PackError(f"BuildFailed: {rebuild_dir} records the error {record['error']!r}")
    tie = {}
    for name, key in IDENTITY_KEYS.items():
        built = report.dig(record, "identity", key, "built")
        actual = file_sha256(files[name])
        if built is None:
            raise PackError(f"BuildIdentityMissing: rebuild.json has no identity for {key}")
        if built != actual:
            raise PackError(f"BuildIdentityMismatch: {name} is {actual}, the build record {built}")
        tie[name] = {"sha256": actual, "equals_build_record": True}
    for key, name in (("heart", HEART_NAME), ("fat", FAT_NAME)):
        wanted = config[key]["sha256"]
        if wanted != tie[name]["sha256"]:
            raise PackError(
                f"BeatConfigMismatch: the beat configuration names the {key} {wanted}, "
                f"the build record {tie[name]['sha256']}"
            )
        tie[name]["equals_beat_config"] = True
        named = Path(config[key]["path"])
        if named.is_absolute() and named.is_file():
            on_disk = file_sha256(named)
            if on_disk != wanted:
                raise PackError(
                    f"BeatInputChanged: {named} is {on_disk}, the configuration {wanted}"
                )
            tie[name]["beat_input_file_equals"] = True
        else:
            tie[name]["beat_input_file_equals"] = None  # no longer on disk: unknown
    return tie, record


def _beat_source(beat_run):
    pin = report.load(Path(beat_run) / "source-pin" / "pinned-source.json")
    if pin is None:
        return {"commit": None, "source_tree_sha256": None}
    return {
        "commit": pin.get("commit"),
        "dirty": bool(pin.get("uncommitted_in_source")),
        "source_tree_sha256": pin.get("source_tree_sha256"),
    }


# ---------------------------------------------------------------------------- the record


def _fit_record(build_dir, case, fit_folder):
    """Status of the fit (``cohort_batch.fit_status``): the explicit folder, else the row of the
    build's ``batch.json``; neither is unknown."""
    from .cohort_batch import fit_status

    if fit_folder:
        return fit_status(fit_folder)
    batch = report.load(Path(build_dir) / "batch.json") or {}
    row = next((c for c in batch.get("cases", []) if str(c.get("case")) == str(case)), {})
    fit = row.get("fit")
    if fit:
        return {k: v for k, v in fit.items() if k != "pack"}
    return {"stage_status": "unknown (no batch.json row and no --fit-folder)"}


def _withheld_items(fit):
    gates = fit.get("refused_gates") or {}
    items = []
    for name, value in gates.items():
        if isinstance(value, dict):
            items.append(f"{name}: " + ", ".join(sorted(value)))
        elif isinstance(value, list):
            items.append(f"{name}: " + ", ".join(str(v) for v in value))
        else:
            items.append(f"{name}: {value}")
    return items


def _repository_name(value):
    """A recorded config path as ``configs/<name>`` (the machine-specific directory dropped)."""
    if not value or not str(value).startswith("/"):
        return value
    path = Path(value)
    return f"configs/{path.name}" if path.parent.name == "configs" else path.name


def heart_record(case, run, rebuild_dir, beat_run, config, fit_folder, accepted, notes, tie):
    """The manifest block ``heart``: provenance, identity ties, labels and key numbers."""
    rebuild_dir = Path(rebuild_dir)
    build_dir = rebuild_dir.parent.parent
    build = report.build_numbers(case, build_dir)
    beat = report.beat_numbers(beat_run)
    selection = report.load(rebuild_dir / "coronary" / "coronary-selection.json")
    qa = (report.chosen_outcome(selection) or {}).get("qa") or {}
    exit_warnings = report.dig(qa, "ostia", "warnings")
    fit = _fit_record(build_dir, case, fit_folder)
    records = report.stage_records(beat_run)
    beats = records.get("beats") or {}
    if beats.get("exit_code") != 0:
        raise PackError(
            f"BeatNotComplete: the beats stage of {beat_run} has exit code {beats.get('exit_code')}"
        )
    flags = beat["realism_flags"]
    rebuild = report.load(rebuild_dir / "rebuild.json") or {}
    return {
        "case": str(case),
        "source_run": str(Path(run).resolve()),
        "source_parts": {
            "rebuild": str(rebuild_dir.resolve()),
            "beat_config": str(Path(config["_path"]).resolve()),
            "beat_run": str(Path(beat_run).resolve()),
        },
        "source_commit": {
            "build": rebuild.get("source", {}).get("head"),
            "build_dirty": rebuild.get("source", {}).get("dirty"),
            "beat": _beat_source(beat_run),
        },
        "rebuild_config": _repository_name(
            rebuild.get("config_resolved_from") or rebuild.get("config")
        ),
        "identity": tie,
        "labels": {
            "fit_status": fit.get("stage_status"),
            "fit_withheld_items": _withheld_items(fit),
            "fit_mesh_gates": fit.get("mesh_gates"),
            "realism_flags": flags,
            "realism_status": "flags" if flags else "no flags",
            "coronary_exit_warnings": exit_warnings,
            "build_warnings": build["warnings"],
            "owner_accepted": list(accepted),
            "notes": list(notes),
        },
        "numbers": {
            "lv": beat["volumes_ml"]["LV"],
            "rv": beat["volumes_ml"]["RV"],
            "e_over_a": beat["e_over_a"],
            "left_atrial_pressure_peak_mmhg": beat["left_atrial_pressure_peak_mmhg"],
            "min_det_f": beat["beat"]["min_det_f"],
            "sac_crossed_area_fraction_max": beat["beat"]["sac_crossed_area_fraction_max"],
            "beat_retries": beat["beat"]["retries"],
            "invalid_cells_max": beat["beat"]["invalid_cells_max"],
            "preparation_contract": beat["preparation"]["contract"],
            "preflight": beat["preflight"],
            "fat_ml": build["fat"]["delivered_ml"],
            "mesh": build["mesh"],
            "coronary": {
                "generator": build["coronary"].get("generator"),
                "seed": build["coronary"].get("seed"),
                "relaxed_level": build["coronary"].get("relaxed_level"),
                "lift": build["coronary"].get("lift"),
            },
            "pad": {
                k: build["pad"].get(k) for k in ("rule", "contact_coverage", "pairs_above_4mm")
            },
            "beat_steps_in_config": config["beats"]["steps"],
            "beat1_steps": beat["beat"]["steps"],
        },
    }


# ---------------------------------------------------------------------------- build records


def fit_folder_of(build_dir, case, explicit=None):
    """The fit folder of the build: the explicit one, else the folder of the build's ``batch.json``
    row; ``None`` when neither names one (unknown)."""
    if explicit:
        return Path(explicit)
    batch = report.load(Path(build_dir) / "batch.json") or {}
    row = next((c for c in batch.get("cases", []) if str(c.get("case")) == str(case)), {})
    folder = (row.get("fit") or {}).get("folder")
    return Path(folder) if folder else None


def build_record(case, rebuild_dir, fit_folder=None):
    """The record ``build-record.json``: what the driver's adopted ``build`` receipt holds as its
    numbers (``cohort_chain_report.build_numbers`` with the fit's ``fit_numbers`` and the
    configuration the build ran), read from the build folder the heart was made in. A fit folder
    that cannot be found is recorded as unknown, never as a pass. The verdict is the driver's own
    (``build_verdict``, or ``rebuild_record_verdict`` for a build with no ``batch.json``); a build
    that is not ``complete`` is not packed."""
    from . import cohort_chain

    rebuild_dir = Path(rebuild_dir)
    build_dir = rebuild_dir.parent.parent
    if (build_dir / "batch.json").is_file():
        verdict, problem = report.build_verdict(case, build_dir)
    else:
        verdict, problem = report.rebuild_record_verdict(case, build_dir)
    if verdict != "complete":
        raise PackError(f"BuildNotComplete: the build in {build_dir} is {verdict}: {problem}")
    numbers = report.build_numbers(case, build_dir)
    fit = fit_folder_of(build_dir, case, fit_folder)
    if fit is not None and fit.is_dir():
        numbers["fit"] = report.fit_numbers(fit)
        fit_source = str(fit)
    else:
        numbers["fit"] = {"stage_status": "unknown (no fit folder found for this build)"}
        fit_source = None
    rebuild_json = rebuild_dir / "rebuild.json"
    numbers["config_source"] = {
        **cohort_chain.build_config_source(rebuild_json),
        **cohort_chain.rebuild_config_record(rebuild_json),
    }
    return {
        "schema": BUILD_RECORD_SCHEMA,
        "case": str(case),
        "verdict": verdict,
        "source": {
            "rebuild": str(rebuild_dir.resolve()),
            "fit_folder": fit_source,
            "rebuild_json_sha256": file_sha256(rebuild_json),
        },
        "numbers": numbers,
    }


def build_record_sources(case, rebuild_dir, scratch, fit_folder=None):
    """``{name: (path, role, record)}`` of the two build records, written into ``scratch``
    (``coronary-selection.json`` as the build wrote it)."""
    rebuild_dir, scratch = Path(rebuild_dir), Path(scratch)
    selection = rebuild_dir / "coronary" / SELECTION_NAME
    if not selection.is_file():
        raise PackError(f"SourceFileMissing: {SELECTION_NAME}: {selection}")
    record_file = scratch / BUILD_RECORD_NAME
    record_file.write_text(
        json.dumps(build_record(case, rebuild_dir, fit_folder), indent=1, default=float) + "\n"
    )
    return {
        SELECTION_NAME: (
            selection,
            "coronary selection of the build: the heart scale the coronary trees were screened at "
            "(0.90 in builds before 6 December 2026; kept for the record only: every heart is "
            "screened, fitted and imaged at heart scale 1.0, anatomy.merged)",
            f"{rebuild_dir.name}: coronary/{SELECTION_NAME}",
        ),
        BUILD_RECORD_NAME: (
            record_file,
            "numbers and labels of the build and of the fit as the chain's build receipt holds "
            "them (stage table, caption draft)",
            f"{rebuild_dir.name}: batch.json, rebuild.json, the coronary and fat records and the "
            "fit folder, read by cohort_chain_report.build_numbers and fit_numbers",
        ),
    }


def _check_manifest_identity(case, rebuild_dir, manifest):
    """The files of an existing pack are the ones the build record names (sha256 of each)."""
    record = report.load(Path(rebuild_dir) / "rebuild.json")
    if record is None:
        raise PackError(f"BuildRecordMissing: {Path(rebuild_dir) / 'rebuild.json'}")
    if str(record.get("case")) != str(case) or record.get("error"):
        raise PackError(f"BuildRecordOfAnotherCase: {rebuild_dir} is case {record.get('case')}")
    by_name = {e["name"]: e["sha256"] for e in manifest["files"]}
    for name, key in IDENTITY_KEYS.items():
        built = report.dig(record, "identity", key, "built")
        if built is None or by_name.get(name) != built:
            raise PackError(
                f"BuildIdentityMismatch: {name} in the pack is {by_name.get(name)}, the build "
                f"record {built}"
            )


def add_build_records(case, output=None, *, rebuild=None, fit_folder=None, version=None, log=print):
    """Add ``coronary-selection.json`` and ``build-record.json`` to the existing mesh pack of the
    heart (``output``, default ``bootstrap/ct<case>-mesh``) from the build folder its manifest
    records (``heart.source_parts.rebuild``; ``rebuild`` names another). Every existing payload and
    manifest entry stays as it was; the version is the date of this step and the manifest's
    ``heart`` block records the previous version and where the records came from."""
    from cardioforger.core.artifacts import source_root

    case = str(case)
    output = (
        Path(output) if output else source_root() / "bootstrap" / ct_inputs.data_name(case, "mesh")
    )
    manifest = ct_inputs.verify(output, "mesh", case)
    if "heart" not in manifest:
        raise PackError(f"NotACohortPack: {output} has no heart block")
    rebuild_dir = Path(rebuild or manifest["heart"]["source_parts"]["rebuild"])
    _check_manifest_identity(case, rebuild_dir, manifest)
    previous = manifest["version"]
    version = version or f"ct{case}-mesh-{datetime.date.today():%Y%m%d}"
    if version == previous:
        raise PackError(f"VersionUnchanged: {version}; the added files need a new pack version")

    def update(document):
        document["heart"]["build_records"] = {
            "added": f"{datetime.date.today():%Y-%m-%d}",
            "previous_version": previous,
            "rebuild": str(rebuild_dir.resolve()),
            "files": list(BUILD_RECORD_NAMES),
            "pack_tool": tool_identity(),
            "note": "added to the pack of the previous version; its payloads are unchanged",
        }

    with tempfile.TemporaryDirectory(prefix="cohort-pack-") as scratch:
        sources = build_record_sources(case, rebuild_dir, scratch, fit_folder)
        manifest = ct_inputs.append(
            output, sources, kind="mesh", case=case, version=version, update=update, log=log
        )
    manifest = ct_inputs.verify(output, "mesh", case)
    (output / "README.md").write_text(readme(manifest))
    return manifest


def replace_fat(case, chain, fat_dir, output=None, *, version=None, note=None, log=print):
    """Replace the epicardial fat of the existing mesh pack of the heart by a rebuilt one.

    ``chain``: the ``cohort_chain --pack`` folder of the heart run on the rebuilt fat (its beat
    configuration and beat output); ``fat_dir``: the fat chain output that made the fat
    (``fat-best.npz``, ``fat-chain.json``, ``gates/gates.json``). The heart and the trees stay as
    packed (the fat chain read them from the pack); the fat, the beat configuration, the beat's
    numbers and the fat part of the build record are replaced, and the manifest's ``heart`` block
    records the previous version and the source of the new fat. The version is the date of this
    step."""
    from cardioforger.core.artifacts import source_root

    case = str(case)
    output = (
        Path(output) if output else source_root() / "bootstrap" / ct_inputs.data_name(case, "mesh")
    )
    manifest = ct_inputs.verify(output, "mesh", case)
    if "heart" not in manifest:
        raise PackError(f"NotACohortPack: {output} has no heart block")
    previous = manifest["version"]
    version = version or f"ct{case}-mesh-{datetime.date.today():%Y%m%d}"
    if version == previous:
        raise PackError(f"VersionUnchanged: {version}; the new fat needs a new pack version")
    fat = Path(fat_dir) / "fat-best.npz"
    config_path = find_beat_config(chain)
    beat_dir = find_beat_run(config_path, chain)
    config = json.loads(config_path.read_text())
    config["_path"] = str(config_path)
    by_name = {e["name"]: e for e in manifest["files"]}
    fat_sha = file_sha256(fat)
    heart_sha = by_name[HEART_NAME]["sha256"]
    if config["fat"]["sha256"] != fat_sha or config["heart"]["sha256"] != heart_sha:
        raise PackError(
            f"BeatConfigMismatch: {config_path} does not name the packed heart and the fat {fat_sha}"
        )
    if (report.stage_records(beat_dir).get("beats") or {}).get("exit_code") != 0:
        raise PackError(f"BeatNotComplete: the beats stage of {beat_dir} has not exit code 0")
    fat_chain = report.load(Path(fat_dir) / "fat-chain.json") or {}
    gates = (report.load(Path(fat_dir) / "gates" / "gates.json") or {}).get("fat") or {}
    beat = report.beat_numbers(beat_dir)
    old = manifest["heart"]
    numbers = {
        **old["numbers"],
        "lv": beat["volumes_ml"]["LV"],
        "rv": beat["volumes_ml"]["RV"],
        "e_over_a": beat["e_over_a"],
        "left_atrial_pressure_peak_mmhg": beat["left_atrial_pressure_peak_mmhg"],
        "min_det_f": beat["beat"]["min_det_f"],
        "sac_crossed_area_fraction_max": beat["beat"]["sac_crossed_area_fraction_max"],
        "beat_retries": beat["beat"]["retries"],
        "invalid_cells_max": beat["beat"]["invalid_cells_max"],
        "preparation_contract": beat["preparation"]["contract"],
        "preflight": beat["preflight"],
        "fat_ml": gates.get("ml"),
        "beat1_steps": beat["beat"]["steps"],
    }
    flags = beat["realism_flags"]
    heart = {
        **old,
        "numbers": numbers,
        "labels": {
            **old["labels"],
            "realism_flags": flags,
            "realism_status": "flags" if flags else "no flags",
        },
        "source_parts": {
            **old["source_parts"],
            "beat_config": str(config_path.resolve()),
            "beat_run": str(Path(beat_dir).resolve()),
        },
        "source_commit": {**old["source_commit"], "beat": _beat_source(beat_dir)},
        "identity": {
            **old["identity"],
            FAT_NAME: {
                "sha256": fat_sha,
                "equals_build_record": True,
                "equals_beat_config": True,
                "beat_input_file_equals": True,
            },
        },
        "fat_rebuilt": {
            "date": f"{datetime.date.today():%Y-%m-%d}",
            "previous_version": previous,
            "previous_fat_sha256": by_name[FAT_NAME]["sha256"],
            "fat_chain": str(Path(fat_dir).resolve()),
            "chain": str(Path(chain).resolve()),
            "fat_tets": gates.get("tets"),
            "note": note
            or "the fat is rebuilt by the shell construction on the packed heart and trees; the "
            "beat, its numbers and the identity of the fat are those of the rebuilt run; the "
            "notes and labels above are those of the previous version's build",
        },
        "pack_tool": tool_identity(),
    }
    metadata = {
        k: v for k, v in manifest.items() if k not in ("format", "version", "case", "pack", "files")
    }
    metadata["heart"] = heart
    with tempfile.TemporaryDirectory(prefix="cohort-pack-") as scratch:
        scratch = Path(scratch)
        sources = {}
        for name, entry in by_name.items():
            if name in (FAT_NAME, CONFIG_NAME, BUILD_RECORD_NAME):
                continue
            target = scratch / "old" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(ct_inputs._decode(output, entry))
            sources[name] = (target, entry["role"], entry["source_record"])
        config_file = scratch / CONFIG_NAME
        config_file.write_text(json.dumps(packed_config(config, case), indent=1) + "\n")
        record = json.loads(ct_inputs._decode(output, by_name[BUILD_RECORD_NAME]))
        record["numbers"]["fat"] = {
            "delivered_ml": gates.get("ml"),
            "tets": gates.get("tets"),
            "min_dihedral_deg": gates.get("min_dihedral"),
            "min_ratio": gates.get("min_ratio"),
            "negative_tets": gates.get("negative"),
            "method": "shell",
        }
        record["numbers"]["identity"]["fat"] = fat_sha
        record["numbers"].setdefault("stage_wall_s", {})["fat"] = fat_chain.get("wall_s_total")
        record_file = scratch / BUILD_RECORD_NAME
        record_file.write_text(json.dumps(record, indent=1) + "\n")
        sources[FAT_NAME] = (
            fat,
            by_name[FAT_NAME]["role"],
            f"ct_mesh.fat_chain (shell fat, fat_chain/configs/fat.json) of case {case}",
        )
        sources[CONFIG_NAME] = (
            config_file,
            by_name[CONFIG_NAME]["role"],
            f"{config_path.name} of {Path(chain).name}, heart and fat named as the unpacked pack",
        )
        sources[BUILD_RECORD_NAME] = (
            record_file,
            by_name[BUILD_RECORD_NAME]["role"],
            by_name[BUILD_RECORD_NAME]["source_record"] + "; fat part of the rebuilt fat",
        )
        ordered = {e["name"]: sources[e["name"]] for e in manifest["files"]}
        ct_inputs.pack(
            ordered, output, metadata=metadata, version=version, case=case, kind="mesh", log=log
        )
    manifest = ct_inputs.verify(output, "mesh", case)
    (output / "README.md").write_text(readme(manifest))
    return manifest


# ---------------------------------------------------------------------------- the pack


PATH_KEYS = ("path", "trees")  # keys whose string value is a file or folder of the run


def check_self_contained(config, case):
    """Refuse, by key, a configuration that names an absolute path or a path outside its pack.

    A packed heart runs from the repository alone: every ``path``, ``trees`` or ``reuse`` value
    must lie under ``data/ct<case>-mesh/`` (resolved against the data root at load time, like
    the heart and fat), no string anywhere may be absolute, and ``pad.reuse`` (a shortcut to the
    preparation folder of another run on this machine) is not allowed at all."""
    directory = f"data/{ct_inputs.data_name(case, 'mesh')}"

    def walk(value, where):
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{where}/{key}")
        elif isinstance(value, list):
            for number, item in enumerate(value):
                walk(item, f"{where}/{number}")
        elif isinstance(value, str):
            last = where.rsplit("/", 1)[-1]
            if where == "/pad/reuse":
                raise PackError(
                    f"ConfigPathNotPackable: {where} is {value!r}, a machine-local path"
                )
            parts = Path(value).parts
            if value.startswith(("/", "~")) or ".." in parts:
                raise PackError(f"ConfigPathNotPackable: {where} is {value!r}, not a pack path")
            if last in PATH_KEYS and parts[:2] != tuple(directory.split("/")):
                raise PackError(
                    f"ConfigPathNotPackable: {where} is {value!r}, outside the pack {directory}"
                )

    walk(config, "")


def packed_config(config, case):
    """The beat's whole-model configuration made self-contained: the heart and fat named as the
    unpacked files, the lift preflight's coronary trees (when the beat ran it) as the unpacked
    ``trees`` folder of the pack, and the machine-local ``pad.reuse`` shortcut removed. A path that
    is still absolute or outside the pack is refused by key (``check_self_contained``)."""
    if config.get("settings"):
        raise PackError("SettingsFileNotPackable: the beat configuration names a settings file")
    clean = {k: v for k, v in config.items() if k != "_path"}
    directory = f"data/{ct_inputs.data_name(case, 'mesh')}"
    clean["heart"] = {"path": f"{directory}/{HEART_NAME}", "sha256": config["heart"]["sha256"]}
    clean["fat"] = {"path": f"{directory}/{FAT_NAME}", "sha256": config["fat"]["sha256"]}
    if clean.get("coronary_lift_preflight"):
        clean["coronary_lift_preflight"] = {
            **clean["coronary_lift_preflight"],
            "trees": f"{directory}/trees",
        }
    if "reuse" in clean.get("pad", {}):
        clean["pad"] = {k: v for k, v in clean["pad"].items() if k != "reuse"}
    check_self_contained(clean, case)
    return clean


def check_preflight_trees(config, files):
    """The trees the beat's lift preflight read must be the trees packed (sha256 of each file)."""
    settings = config.get("coronary_lift_preflight")
    if not settings:
        return
    folder = Path(settings["trees"])
    for name in TREES:
        packed, read = files[f"trees/{name}"], folder / name
        if not read.is_file() or file_sha256(read) != file_sha256(packed):
            raise PackError(
                f"LiftPreflightTreesDiffer: coronary_lift_preflight/trees {folder}: {name} is "
                "missing or differs from the packed tree file"
            )


def licence_block(case):
    return {
        "status": (
            'publication of the derived mesh requested by the owner ("At 10 hearts, '
            'ensure they are packed in git and easily runnable"; packs as built meshes, no seed '
            "packs); the repository is private (owner); no licence is asserted for the "
            "derived files because the sources state none"
        ),
        "repository_licence": "see the repository LICENSE; it does not by itself state a licence for data derived from the datasets below",
        "derived_from": [
            f"Raw CT case {case} (exposed case of the cohort) through the raw-ct-heart front end "
            "(TotalSegmentator-based segmentation and the template250 fit recipe, "
            "docs/raw-ct-heart.md). The source dataset terms of this case are recorded with the "
            "case, not here.",
            "Contents: the heart mesh fitted to this case from the case 250 template and built by "
            "the rebuild stages, the simulated epicardial fat, the generated coronary trees and "
            "the whole-model configuration of the accepted beat. Not CT: no image, label map or mask.",
        ],
        "contains_ct_image": False,
        "original_ct_images": "never in Git",
    }


def pack_run(
    case,
    run,
    output=None,
    *,
    rebuild=None,
    beat_config=None,
    beat_run=None,
    fit_folder=None,
    accepted=(),
    notes=(),
    add_lift_preflight=False,
    version=None,
    command=None,
    log=print,
):
    """Write ``bootstrap/ct<case>-mesh`` (or ``output``) from a run folder and verify it."""
    from cardioforger.core.artifacts import source_root

    case = str(case)
    run = Path(run)
    if not run.is_dir():
        raise PackError(f"RunMissing: {run}")
    rebuild_dir = Path(rebuild) if rebuild else find_rebuild(run, case)
    config_path = Path(beat_config) if beat_config else find_beat_config(run)
    beat_dir = Path(beat_run) if beat_run else find_beat_run(config_path, run)
    config = json.loads(config_path.read_text())
    if config.get("schema") != "ct-whole-model-config-v1" or str(config.get("case")) != case:
        raise PackError(
            f"BeatConfigOfAnotherCase: {config_path} is not a case {case} configuration"
        )
    config["_path"] = str(config_path)
    config_added = {}
    if add_lift_preflight and not config.get("coronary_lift_preflight"):
        config["coronary_lift_preflight"] = {"trees": str(rebuild_dir / "coronary" / "trees")}
        config_added["coronary_lift_preflight"] = (
            f"added at re-pack on {datetime.date.today():%Y-%m-%d} (--add-lift-preflight): the beat "
            "configuration of the source run has none; the entry names the packed trees"
        )
    files = {
        HEART_NAME: rebuild_dir / "heart" / "heart.npz",
        FAT_NAME: rebuild_dir / "fat" / "fat-best.npz",
        **{f"trees/{name}": rebuild_dir / "coronary" / "trees" / name for name in TREES},
    }
    for name, path in files.items():
        if not path.is_file():
            raise PackError(f"SourceFileMissing: {name}: {path}")
    tie, _ = _check_identity(case, rebuild_dir, files, config)
    check_preflight_trees(config, files)
    heart = heart_record(case, run, rebuild_dir, beat_dir, config, fit_folder, accepted, notes, tie)
    heart["pack_tool"] = tool_identity()
    if config_added:
        heart["config_added"] = config_added
    if command:
        heart["pack_command"] = command
    version = version or f"ct{case}-mesh-{datetime.date.today():%Y%m%d}"
    output = (
        Path(output) if output else source_root() / "bootstrap" / ct_inputs.data_name(case, "mesh")
    )
    roles = {
        HEART_NAME: "finished heart (whole-model heart)",
        FAT_NAME: "finished epicardial fat (whole-model fat)",
        "trees/arterial-graph.npz": "seated, pruned coronary artery graph on the finished heart",
        "trees/venous-graph.npz": "seated, pruned coronary vein graph on the finished heart",
        "trees/vessel-registry.json": "registry of the coronary trees",
    }
    with tempfile.TemporaryDirectory(prefix="cohort-pack-") as scratch:
        config_file = Path(scratch) / CONFIG_NAME
        config_file.write_text(json.dumps(packed_config(config, case), indent=1) + "\n")
        sources = {
            name: (
                path,
                roles[name],
                f"{rebuild_dir.name} of {run.name}: {path.relative_to(rebuild_dir)}",
            )
            for name, path in files.items()
        }
        sources[CONFIG_NAME] = (
            config_file,
            "whole-model configuration of the accepted beat (heart and fat named as the unpacked files)",
            f"{config_path.name} of {run.name}, heart, fat and lift-preflight trees named as the unpacked "
            "pack, pad.reuse removed" + ("; lift-preflight entry added" if config_added else ""),
        )
        sources.update(build_record_sources(case, rebuild_dir, scratch, fit_folder))
        metadata = {
            "level": 1,
            "status": "experimental",
            "description": (
                f"Finished case {case} mesh of a cohort heart: the heart, the epicardial fat and the "
                "seated coronary trees with their registry, and the whole-model configuration the "
                "accepted one-beat test ran with, so that a clone runs the whole model without the "
                "build. Derived mesh, not CT; no seed pack."
            ),
            "unpacks_to": f"data/{ct_inputs.data_name(case, 'mesh')}",
            "consumers": {
                HEART_NAME: f"{CONFIG_NAME} (heart)",
                FAT_NAME: f"{CONFIG_NAME} (fat)",
                CONFIG_NAME: "whole_model run --case N (or --config data/ct<N>-mesh/whole-model-config.json)",
                "trees/*": "viewer vessel registry, fat chain inputs (the rebuild makes them itself)",
            },
            "licence": licence_block(case),
            "heart": heart,
        }
        output.mkdir(parents=True, exist_ok=True)
        ct_inputs.pack(
            sources, output, metadata=metadata, version=version, case=case, kind="mesh", log=log
        )
    manifest = ct_inputs.verify(output, "mesh", case)
    (output / "README.md").write_text(readme(manifest))
    return manifest


def _g(value, spec=".1f"):
    if isinstance(value, dict):  # a flag measured by several sources (cavity, valve flow)
        return ", ".join(f"{k} {_g(v, spec)}" for k, v in value.items())
    return "unknown" if value is None else format(value, spec)


def readme(manifest):
    """The README of a pack, written from its manifest (labels and numbers as recorded)."""
    case, heart = manifest["case"], manifest["heart"]
    labels, numbers = heart["labels"], heart["numbers"]
    lv, rv, filling = numbers["lv"], numbers["rv"], numbers["e_over_a"]
    flags = [
        f"{f['name']} ({_g(f['value'], '.3g')} against {_g(f['threshold'], '.3g')})"
        for f in labels["realism_flags"]
    ]
    rows = "\n".join(
        f"| `{e['name']}` | {e['role']} | {e['bytes']:,} | `{e['sha256'][:12]}...` |"
        for e in manifest["files"]
    )

    def items(values):
        return "\n".join(f"- {v}" for v in values) or "- none recorded"

    payload = sum(e["payload"]["bytes"] for e in manifest["files"])
    added = ""
    if heart.get("config_added"):
        added = (
            "\nConfiguration entries added at re-pack (not in the beat's own configuration):\n"
            + items(f"{key}: {text}" for key, text in heart["config_added"].items())
            + "\n"
        )
    return f"""# Case {case} finished mesh

Pack `ct{case}-mesh` (`{manifest["format"]}`, version `{manifest["version"]}`, status {manifest["status"]},
{payload / 1e6:.1f} MB of payload): the finished heart, fat and coronary trees of the cohort heart {case}
and the whole-model configuration of its accepted one-beat test, stored byte for byte as xz payloads
with their sha256 in `manifest.json`. Derived mesh, not CT; no seed pack.

```bash
uv run python scripts/data_package.py unpack                          # the reference data, once
uv run python scripts/ct_inputs.py unpack --case {case} --pack mesh        # data/ct{case}-mesh
uv run python -m cardioforger.components.ct_mesh.whole_model run --case {case} --output DIR --to preparation
```

`--to preparation` stops after the preparation (contract and preflight); without `--to` the run goes on
to the aortic wall, sac, valves, the beat ({numbers["beat_steps_in_config"]} steps) and the replay. The whole
chain (beat, replay, replay screen, coronary screen, imaging) of the packed heart is one command:
`python -m cardioforger.components.ct_mesh.cohort_chain --pack {case} --output DIR`
([running.md](../../docs/running.md#9-cohort-hearts-from-git-alone-experimental)); `coronary-selection.json`
and `build-record.json` are the two small records of the build that its screen, imaging and report read.

| file | role | bytes | sha256 |
|---|---|---|---|
{rows}

Source run `{heart["source_run"]}`; build commit `{heart["source_commit"]["build"]}`, beat commit
`{heart["source_commit"]["beat"]["commit"]}`. The build record, the beat configuration and the files
packed name the same heart and fat by sha256 (`heart.identity` in the manifest).

Labels: fit status {labels["fit_status"]}; realism {", ".join(flags) if flags else "no flags"}.

Fit items withheld (report only):
{items(labels["fit_withheld_items"])}

Coronary exit warnings:
{items(labels["coronary_exit_warnings"] or [])}

Build warnings:
{items(f"{k}: {v}" for k, v in labels["build_warnings"].items())}

Owner-accepted items:
{items(labels["owner_accepted"])}

Notes:
{items(labels["notes"])}
{added}
Key numbers of the accepted beat: LV EDV {_g(lv["edv_ml"])} mL, ESV {_g(lv["esv_ml"])} mL, EF {_g(lv["ejection_fraction"] and lv["ejection_fraction"] * 100)} %;
RV EF {_g(rv["ejection_fraction"] and rv["ejection_fraction"] * 100)} %; E/A mitral {_g(filling["mitral"], ".2f")}, tricuspid {_g(filling["tricuspid"], ".2f")};
minimum det F {_g(numbers["min_det_f"], ".3f")}; preflight {_g(numbers["preflight"]["steps"], "d")} steps, minimum Jacobian
{_g(numbers["preflight"]["minimum_jacobian_min"], ".3f")}, {_g(numbers["preflight"]["max_solver_retry_count"], "d")} solver retries.
"""


def command_line(case, run, **options):
    """The pack command as a shell line (recorded in the manifest)."""
    parts = ["scripts/ct_inputs.py", "pack", "--case", str(case), "--from", str(run)]
    for flag, key in (
        ("--rebuild", "rebuild"),
        ("--beat-config", "beat_config"),
        ("--beat-run", "beat_run"),
        ("--fit-folder", "fit_folder"),
    ):
        if options.get(key):
            parts += [flag, str(options[key])]
    for flag, key in (("--accepted", "accepted"), ("--note", "notes")):
        for text in options.get(key) or ():
            parts += [flag, text]
    if options.get("add_lift_preflight"):
        parts.append("--add-lift-preflight")
    return "uv run python " + " ".join(shlex.quote(p) for p in parts)
