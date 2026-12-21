"""Versioned, strict imaging requests. Resolution performs no CUDA allocation."""

import copy
import hashlib
import json
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from cardioforger.core.artifacts import artifact_root
from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.execution import (
    contains_scanner_jobs,
    fast_numpy_allocations,
    prefetch_cuda_kernels,
)
from cardioforger.imaging.inputs import open_record
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.scene.layer import (
    default_scene_redirect,
    packaged_scene_position,
)

# These declarations also generate the editor schema. Component numerical schemas
# remain owned by the existing modality loaders, not another parameter registry.
FIELDS = {
    "root": "schema name source window roles scenes views execution jobs output",
    "source": "simulation_run run case flow flow_provenance anatomy vessel_flow",
    "window": "start_s end_s",
    "execution": "device cache_budget_bytes device_memory_limit_bytes workspace_reserve_bytes",
    "output": "directory playback_speed",
    "job": (
        "id modality scene view seed timing execution output acquisition protocol "
        "materials raster reconstruction modes effects gating property_refinement volume preset"
    ),
    "timing": (
        "start_s frames phases volumes frame_interval_s phase_schedule source_padding_s "
        "phase_duration_s"
    ),
    "raster": "spacing_m bounds_m roi_margin_m background_role",
    "reconstruction": (
        "weights slabs projection_dtype projector_backend "
        "reconstruction_bounds_m reconstruction_spacing_m"
    ),
    "job_execution": (
        "deposit_backend reference_blood_motion blood_without_flow "
        "no_shell_leaflets shell_min_thickness_mm shell_thickness_mm_by_valve"
    ),
    "job_output": "previews rf_directory",
    "schedule": "centres_s start_s end_s step_s placement",
    "placement": "kind acquisition_end_s end_guard_s round_digits source_padding_s",
    "gating": "r_peaks_s phase_window prospective_phase",
    "view": "origin_m axis lateral_axis center_m normal readout_axis kind fraction",
}
INPUT_VALIDATION = "structure_and_declared_provenance; input_file_checksums_not_revalidated"
US_NATIVE_DEVICE_MEMORY_LIMIT_BYTES = 30_000_000_000

MODES = {"bmode"}


MODE_FIELDS = {"bmode": {"kind"}}


FIELDS["mode"] = " ".join(sorted(set.union(*MODE_FIELDS.values())))


def _object(value, kind, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field}: expected an object")
    extra = value.keys() - set(FIELDS[kind].split())
    if extra:
        raise ValueError(f"{field}: unknown fields {sorted(extra)}")
    return value


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def pinned_digest(path):
    """Use the beat writer's canonical tree digest for economic Zarr chunks."""
    path = Path(path)
    if path.is_dir():
        from cardioforger.core.beat_record import _zarr_tree_digest

        return _zarr_tree_digest(path)
    return file_sha256(path)


def read_json(path):
    try:
        return json.loads(
            Path(path).read_text(),
            object_pairs_hook=_pairs,
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Non-finite {x}")),
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _finite(value):
    if isinstance(value, dict):
        for v in value.values():
            _finite(v)
    elif isinstance(value, list):
        for v in value:
            _finite(v)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Settings must contain finite numbers")


def path_ref(value, base):
    if isinstance(value, dict):
        if set(value) == {"artifact"}:
            suffix = Path(value["artifact"])
            if suffix.is_absolute() or ".." in suffix.parts:
                raise ValueError("Artifact paths must be relative and cannot contain '..'")
            return (artifact_root() / suffix).resolve()
        if set(value) == {"config"} and Path(value["config"]).name == value["config"]:
            return default_config_path(value["config"]).resolve()
        raise ValueError("Path must be a string, {'artifact': ...} or {'config': ...}")
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a nonempty path")
    p = Path(value)
    return (p if p.is_absolute() else base / p).resolve()


def schema():
    """Editor schema for request ownership; runtime component loaders check physics."""
    definitions = {
        name: {
            "type": "object",
            "additionalProperties": False,
            "properties": {key: {} for key in fields.split()},
        }
        for name, fields in FIELDS.items()
    }
    definitions["root"]["required"] = ["schema", "name", "source", "roles", "jobs", "output"]
    for name in ("source", "window", "execution", "output"):
        definitions["root"]["properties"][name] = {"$ref": f"#/$defs/{name}"}
    definitions["root"]["properties"]["schema"] = {"const": 1}
    definitions["root"]["properties"]["jobs"] = {
        "type": "array",
        "minItems": 1,
        "items": {"$ref": "#/$defs/job"},
    }
    for field, kind in (
        ("timing", "timing"),
        ("raster", "raster"),
        ("reconstruction", "reconstruction"),
        ("execution", "job_execution"),
        ("gating", "gating"),
        ("output", "job_output"),
    ):
        definitions["job"]["properties"][field] = {"$ref": f"#/$defs/{kind}"}
    definitions["job"]["required"] = ["id", "modality", "materials"]
    definitions["job"]["properties"]["modality"] = {"enum": ["ct", "mr", "us"]}
    definitions["job"]["properties"]["modes"] = {"type": "array", "items": {"$ref": "#/$defs/mode"}}
    definitions["mode"]["properties"]["kind"] = {"enum": sorted(MODES)}
    definitions["mode"] = {
        "oneOf": [
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind"],
                "properties": {key: {"const": kind} if key == "kind" else {} for key in fields},
            }
            for kind, fields in MODE_FIELDS.items()
        ]
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$ref": "#/$defs/root",
        "$defs": definitions,
    }


def implementation_identity():
    root = Path(__file__).parent
    identity = {
        str(p.relative_to(root)): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in (".py", ".cu", ".cuh")
    }
    anatomy = root.parent / "anatomy"
    identity.update(
        {
            "anatomy/" + str(p.relative_to(anatomy)): file_sha256(p)
            for p in sorted(anatomy.rglob("*.py"))
            if p.is_file()
        }
    )
    return identity


def semantic_identity(document):
    value = {
        k: v
        for k, v in document.items()
        if k not in ("pins", "request", "output", "execution", "identity")
    }
    value["source"] = {"declared_inputs": sorted(document["pins"].items())}
    value["components"] = {k: v["text"] for k, v in document["components"].items()}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ResolvedRequest:
    document: dict

    @property
    def jobs(self):
        return self.document["jobs"]

    def verify(self):
        if "input_validation" not in self.document:
            raise ValueError(
                "Resolved imaging settings predate the fast input policy; resolve anew"
            )
        expected = {
            "schema",
            "name",
            "resolved",
            "source",
            "roles",
            "execution",
            "output",
            "jobs",
            "components",
            "pins",
            "request",
            "window",
            "identity",
            "implementation",
            "input_validation",
        }
        if set(self.document) != expected or self.document.get("schema") != 1:
            raise ValueError("Invalid resolved imaging settings schema")
        if self.document["identity"] != semantic_identity(self.document):
            raise ValueError("Resolved imaging settings were modified; resolve a new request")
        if self.document["implementation"] != implementation_identity():
            raise ValueError("Imaging implementation changed; use the pinned code or resolve anew")
        for key, value in self.document["components"].items():
            if hashlib.sha256(value["text"].encode()).hexdigest() != key:
                raise ValueError("Resolved component content differs from its identity")
        if self.document["input_validation"] != INPUT_VALIDATION:
            raise ValueError("Unsupported imaging input validation policy")
        for path in self.document["pins"]:
            if not Path(path).exists():
                raise FileNotFoundError(f"Imaging input missing: {path}")

    def write(self, path):
        Path(path).write_text(json.dumps(self.document, indent=2, allow_nan=False) + "\n")


def source_paths(raw, base, *, pin=None):
    """Locate the source run and case using the same fidelity pointer for every frontend."""
    value = _object(copy.deepcopy(raw), "source", "source")
    source = {k: path_ref(v, base) for k, v in value.items()}
    if "simulation_run" in source:
        folder = source.pop("simulation_run")
        manifest = folder / "fidelity-run.json"
        if pin is not None:
            pin(manifest)
        run = read_json(manifest)
        if run.get("status") != "complete":
            raise ValueError("Simulation fidelity-run.json is not complete")
        heart = [s for s in run["stages"] if s["kind"] == "heart"][-1]
        source.setdefault("run", Path(heart["plan"]["commands"][-1]["output"]))
        source.setdefault("case", Path(run["data"]) / "prepared/mechanics")
        replay = [s for s in run["stages"] if s["kind"] == "replay"]
        if replay:
            replay_dir = Path(replay[-1]["output"])
            source.setdefault("flow", replay_dir)
            source.setdefault("flow_provenance", replay_dir / "metrics.json")
    if not {"run", "case"} <= source.keys():
        raise ValueError("source requires simulation_run or matching run and case")
    return source


def _source(raw, base, pin, load_model):
    source = source_paths(raw, base, pin=pin)
    record = open_record(source["run"], source["case"])
    if record.provenance.get("status") != "complete":
        raise ValueError("Imaging requires a completed beat record")
    case_file = source["case"]
    pin(
        case_file if case_file.is_file() else case_file / "case.npz",
        record.provenance.get("provenance", {}).get("case_npz_sha256"),
    )
    # Producer digests are provenance declarations, not reread/verified payloads.
    pin(source["run"] / "beat-manifest.json")
    for chunk in record.chunks:
        pin(source["run"] / chunk["file"], chunk["sha256"])
    pin(source["run"] / "beat-static.npz")
    metadata = case_file.parent / "case.json" if case_file.is_file() else case_file / "case.json"
    if metadata.exists():
        pin(metadata)
    if "anatomy" in source:
        load_model(source["anatomy"])
    if "flow_provenance" in source:
        pin(source["flow_provenance"])
    if "vessel_flow" in source:
        from cardioforger.anatomy.vessel_flow import ARRAYS_FILE, MANIFEST_FILE

        directory = source["vessel_flow"]
        directory = directory if directory.is_dir() else directory.parent
        source["vessel_flow"] = directory
        pin(directory / MANIFEST_FILE)
        pin(directory / ARRAYS_FILE)
    return {k: str(v) for k, v in source.items()}, record


def _pin_flow_field(field, pins, pin, scanned_stores):
    """Record each replay store root once, without walking or hashing payload chunks."""
    field = Path(field)
    if field.is_file():
        if str(field.resolve()) not in pins:
            pin(field)
    else:
        store = field.parent / "replay.zarr"
        if not store.is_dir():
            raise FileNotFoundError(field)
        if store not in scanned_stores:
            pin(store)
            scanned_stores.add(store)
    static = field.parent / "flow-static.npz"
    if static.exists() and str(static.resolve()) not in pins:
        pin(static)


def resolve(path, *, device=None, output=None):
    """Resolve once, pin all inputs and snapshot effective components for replay."""
    path = Path(path).resolve()
    original = read_json(path)
    scanner = contains_scanner_jobs(original)
    if scanner:
        # Scanner renderers load many CUDA kernels on first use; start reading them now.
        prefetch_cuda_kernels()
    with fast_numpy_allocations() if scanner else nullcontext():
        return _resolve(path, original, device=device, output=output)


def _resolve(path, original, *, device=None, output=None):
    _finite(original)
    if original.get("resolved") is True:
        resolved = ResolvedRequest(copy.deepcopy(original))
        resolved.verify()
        if device is not None:
            resolved.document["execution"]["device"] = device
        if output is not None:
            resolved.document["output"]["directory"] = str(Path(output).resolve())
        return resolved
    raw = _object(original, "root", str(path))
    if type(raw.get("schema")) is not int or raw["schema"] != 1:
        raise ValueError("Unsupported imaging schema; expected schema: 1")
    if not isinstance(raw.get("name"), str) or not raw["name"]:
        raise ValueError("Imaging settings require a name")
    pins, components, anatomy_models = {}, {}, {}

    def pin(p, digest=None):
        p = Path(p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Imaging input missing: {p}")
        pins[str(p)] = digest
        return p

    def load_model(selected):
        """One validated immutable anatomy snapshot per path in this resolution only."""
        from cardioforger.anatomy.model import AnatomicalModel

        selected = Path(selected).resolve()
        if selected not in anatomy_models:
            model = AnatomicalModel.load(selected)
            for dependency in model.dependencies():
                pin(dependency)
            anatomy_models[selected] = model
        return anatomy_models[selected]

    def prepared_anatomy():
        """Pin the source's ``@prepared`` anatomy once to the registry default for its case."""
        from cardioforger.anatomy.model import prepared_model_path

        source["anatomy"] = str(
            prepared_model_path(source.get("anatomy"), case_path=source["case"])
        )
        return source["anatomy"]

    def component(ref, base=path.parent, *, scene=False, inline=None, anatomy=None):
        p = pin(path_ref(ref, base))
        value = read_json(p) if inline is None else copy.deepcopy(inline)
        if "checkpoint" in value and "strength" in value:
            value["checkpoint"] = str(pin(path_ref(value["checkpoint"], p.parent)))
        if scene and isinstance(value, dict) and ("model" in value and "position" in value):
            from cardioforger.anatomy.model import Position

            Position(value["position"])
            selected = value["model"]
            if selected == "@prepared":
                selected = prepared_anatomy()
            else:
                selected = path_ref(selected, p.parent)
            model = load_model(selected)
            value["model"] = str(model.path)
            value.setdefault(
                "materials", str(default_config_path("anatomy_materials_default.json"))
            )
            if "regions" not in value:
                region_path = pin(default_config_path("anatomy_regions_default.json"))
                value["regions"] = read_json(region_path)["regions"]
            if "materials" in value:
                value["materials"] = str(pin(path_ref(value["materials"], p.parent)))
            if value.get("chest_interior"):
                from cardioforger.anatomy.chest_interior import MANIFEST, OVERLAY_FILE

                interior = path_ref(value["chest_interior"], p.parent)
                pin(interior / MANIFEST)
                pin(interior / OVERLAY_FILE)
                value["chest_interior"] = str(interior)
        if (
            scene
            and isinstance(value, dict)
            and ("context" in value or ("directory" in value and "regions" in value))
        ):
            raise ValueError("Independent chest geometry is retired; export a fitted anatomy model")
        if scene and inline is None and packaged_scene_position(p) is not None:
            redirect = default_scene_redirect(p, load_model(prepared_anatomy()))
            if redirect is not None:
                return component(str(redirect), scene=True)
        if scene and isinstance(value, dict) and "layers" in value:
            for layer in value["layers"]:
                if layer.get("layer") in ("thorax", "chest"):
                    raise ValueError(
                        "Independent thorax/chest fitting is retired; select fitted anatomy"
                    )
                if layer.get("layer") == "anatomy" and isinstance(layer.get("spec"), dict):
                    # Canonical layer refs are materialized as pinned components, including inline
                    # @prepared selectors.
                    spec = dict(layer["spec"])
                    if spec.get("model") == "@prepared":
                        spec["model"] = prepared_anatomy()
                    elif "model" in spec:
                        spec["model"] = str(path_ref(spec["model"], p.parent))
                    if "materials" in spec:
                        spec["materials"] = str(path_ref(spec["materials"], p.parent))
                    layer["spec"] = component(str(p), p.parent, scene=True, inline=spec)[1]
                    continue
                if isinstance(layer.get("spec"), str):
                    layer["spec"] = component(layer["spec"], p.parent, scene=True)[1]
        if "pulmonary" in value:
            from cardioforger.imaging.mr.defaults import bind_sources

            bind_sources(
                value,
                run=source["run"],
                case=source["case"],
                anatomy=anatomy or source.get("anatomy"),
            )
            block = value["pulmonary"]
            block["waveforms"] = str(pin(path_ref(block["waveforms"], p.parent)))
            directory = path_ref(block["tree_directory"], p.parent)
            for filename in ("manifest.json", "lung-vessels.npz.xz"):
                pin(directory / filename)
            block["tree_directory"] = str(directory)
        rewritten = (
            scene
            or inline is not None
            or "pulmonary" in value
            or ("checkpoint" in value and "strength" in value)
        )
        off_resonance = value.get("off_resonance")
        if isinstance(off_resonance, dict) and off_resonance.get("map_path"):
            original_map = off_resonance["map_path"]
            map_path = pin(path_ref(original_map, p.parent))
            record = map_path.with_suffix(".record.json")
            if record.is_file():
                pin(record)
            if str(map_path) != original_map:
                off_resonance["map_path"] = str(map_path)
                rewritten = True
        content = json.dumps(value, indent=2) if rewritten else p.read_text()
        key = hashlib.sha256(content.encode()).hexdigest()
        components[key] = {"text": content, "source": str(p), "original_sha256": pins[str(p)]}
        return key, value

    source, record = _source(raw["source"], path.parent, pin, load_model)
    roles, _ = component(raw["roles"])
    scenes = {name: component(ref, scene=True)[0] for name, ref in raw.get("scenes", {}).items()}
    views = {
        name: _object(
            read_json(pin(path_ref(ref, path.parent)))
            if not isinstance(ref, dict) or set(ref) <= {"artifact", "config"}
            else ref,
            "view",
            f"views.{name}",
        )
        for name, ref in raw.get("views", {}).items()
    }
    execution = {
        "device": "cuda:0",
        "cache_budget_bytes": 2 << 30,
        "device_memory_limit_bytes": 20_000_000_000,
        "workspace_reserve_bytes": 1 << 30,
        **_object(raw.get("execution", {}), "execution", "execution"),
    }
    if device is not None:
        execution["device"] = device
    for key in ("cache_budget_bytes", "device_memory_limit_bytes", "workspace_reserve_bytes"):
        if type(execution[key]) is not int or execution[key] < 0:
            raise ValueError(f"execution.{key}: expected nonnegative integer bytes")
    if execution["workspace_reserve_bytes"] >= execution["device_memory_limit_bytes"]:
        raise ValueError("Device memory cap must exceed workspace reserve")
    target = _object(raw["output"], "output", "output")
    target = {
        "playback_speed": 1.0,
        **target,
        "directory": str(
            Path(output).resolve()
            if output is not None
            else path_ref(target["directory"], path.parent)
        ),
    }
    if not isinstance(target["playback_speed"], (float, int)) or target["playback_speed"] <= 0:
        raise ValueError("output.playback_speed must be positive")
    window = _object(raw.get("window", {}), "window", "window")
    if window and not window.get("start_s", math.inf) < window.get("end_s", -math.inf):
        raise ValueError("window requires start_s < end_s")
    if window and (
        window["start_s"] < record.times[0] - 1e-9 or window["end_s"] > record.times[-1] + 1e-9
    ):
        raise ValueError("Requested window is outside saved geometry")
    jobs, names = [], set()
    if not isinstance(raw["jobs"], list) or not raw["jobs"]:
        raise ValueError("jobs must be a nonempty array")
    from cardioforger.imaging.session import ImagingSession

    preflight_session = ImagingSession(cache_budget_bytes=0)
    for item in raw["jobs"]:
        job = copy.deepcopy(_object(item, "job", "jobs"))
        name = job.get("id")
        if not isinstance(name, str) or not name or not all(c.isalnum() or c in "-_" for c in name):
            raise ValueError("Job id must contain only letters, digits, '-' and '_'")
        if name in names:
            raise ValueError(f"Duplicate job id: {name}")
        names.add(name)
        kind = job.get("modality")
        if kind not in ("ct", "mr", "us"):
            raise ValueError(f"{name}: unsupported modality")
        if type(job.get("seed", 7)) is not int or not 0 <= job.get("seed", 7) < (1 << 63) - 10000:
            raise ValueError(f"{name}.seed: invalid integer seed")
        job.setdefault("seed", 7)
        for key, spec in (
            ("timing", "timing"),
            ("raster", "raster"),
            ("reconstruction", "reconstruction"),
            ("execution", "job_execution"),
            ("output", "job_output"),
            ("gating", "gating"),
        ):
            _object(job.get(key, {}), spec, f"{name}.{key}")
        if "scene" in job:
            if job["scene"] not in scenes:
                raise ValueError(f"{name}: unknown scene")
            job["scene"] = scenes[job["scene"]]
        if "view" in job:
            if job["view"] not in views:
                raise ValueError(f"{name}: unknown view")
            job["view"] = copy.deepcopy(views[job["view"]])
        exclusive = {
            "ct": {"protocol", "modes", "effects", "volume", "preset"},
            "mr": {
                "acquisition",
                "modes",
                "effects",
                "reconstruction",
                "gating",
                "property_refinement",
                "volume",
            },
            "us": {
                "acquisition",
                "raster",
                "reconstruction",
                "gating",
                "property_refinement",
                "preset",
            },
        }[kind]
        if job.keys() & exclusive:
            raise ValueError(f"{name}: fields invalid for {kind}: {sorted(job.keys() & exclusive)}")
        allowed_shell = {"shell_min_thickness_mm"}
        if kind == "ct":
            allowed_shell.add("shell_thickness_mm_by_valve")
        if kind != "us" and set(job.get("execution", {})) - allowed_shell:
            raise ValueError(f"{name}: invalid execution fields for {kind}")
        per_valve = job.get("execution", {}).get("shell_thickness_mm_by_valve")
        if per_valve is not None:
            if kind != "ct" or not isinstance(per_valve, dict):
                raise ValueError(f"{name}: per-valve thickness requires a CT mapping")
            if set(per_valve) - {"mitral", "aortic", "tricuspid", "pulmonary"}:
                raise ValueError(f"{name}: unknown valve in thickness mapping")
            if any(
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value <= 0
                for value in per_valve.values()
            ):
                raise ValueError(f"{name}: valve thickness must be finite and positive")
        thickness = job.get("execution", {}).get("shell_min_thickness_mm")
        if thickness is not None and (
            isinstance(thickness, bool)
            or not isinstance(thickness, (int, float))
            or not math.isfinite(thickness)
            or thickness < 0
        ):
            raise ValueError(f"{name}: shell_min_thickness_mm must be finite and nonnegative")
        raster = job.get("raster", {})
        if kind != "us" and (
            isinstance(raster.get("spacing_m"), bool)
            or not isinstance(raster.get("spacing_m"), (int, float))
            or raster["spacing_m"] <= 0
        ):
            raise ValueError(f"{name}.raster.spacing_m: positive spacing required")
        if "bounds_m" in raster:
            bounds = raster["bounds_m"]
            if (
                not isinstance(bounds, list)
                or len(bounds) != 6
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bounds)
                or any(a >= b for a, b in zip(bounds[:3], bounds[3:], strict=True))
            ):
                raise ValueError(f"{name}.raster.bounds_m: ordered six-value bounds required")
        if "previews" in job.get("output", {}) and type(job["output"]["previews"]) is not bool:
            raise ValueError(f"{name}.output.previews: expected boolean")
        job["materials"], material_values = component(job["materials"])
        if "property_refinement" in job:
            from cardioforger.imaging.property_refinement import validate_spec

            job["property_refinement"], refinement_spec = component(job["property_refinement"])
            validate_spec(refinement_spec)
        from cardioforger.imaging.materials import (
            AcousticMaterials,
            CTMaterials,
            MRMaterials,
        )

        properties = {"ct": CTMaterials, "mr": MRMaterials, "us": AcousticMaterials}[
            kind
        ].from_dict(material_values)

        key = "acquisition" if kind == "ct" else "protocol"
        mr_anatomy = source.get("anatomy")
        if kind == "mr" and key not in job:
            from cardioforger.imaging.mr import realism

            preset = job.pop("preset", realism.default_preset())
            if not isinstance(preset, str):
                raise ValueError(f"{name}.preset: expected a named MR preset")
            spec = realism.resolve(preset)
            if "scene" not in job:
                job["scene"], _ = component({"config": "scene_full_default.json"}, scene=True)
            scene_component = components[job["scene"]]
            effective_scene, protocol, _ = realism.acquisition_values(
                json.loads(scene_component["text"]),
                spec,
                anatomy_model=source.get("anatomy"),
                case=source["case"],
            )
            mr_anatomy = next(
                (
                    layer["spec"]["model"]
                    for layer in effective_scene.get("layers", [])
                    if layer["layer"] == "anatomy"
                ),
                source.get("anatomy"),
            )
            pin(default_config_path(realism.PRESETS_FILE))
            job["scene"], _ = component(
                scene_component["source"], scene=True, inline=effective_scene
            )
            job[key], _ = component(
                {"config": realism.BASES[spec["base"]]}, inline=protocol, anatomy=mr_anatomy
            )
        else:
            if "preset" in job:
                raise ValueError(f"{name}: supply an MR preset or protocol")
            job[key], _ = component(job[key])
        if kind == "us" and job.get("view", {}).get("kind") == "prepared_apical":
            from cardioforger.imaging.us.probe import prepared_apical_view

            protocol = json.loads(components[job[key]]["text"])
            if protocol.get("probe") is not None:
                job["view"] = protocol["probe"]
            else:
                scene = json.loads(components[job["scene"]]["text"]) if "scene" in job else {}
                anatomy = [
                    layer["spec"]
                    for layer in scene.get("layers", [])
                    if layer["layer"] == "anatomy"
                ]
                if len(anatomy) != 1 or anatomy[0]["position"] != "us":
                    raise ValueError("Prepared apical view requires one canonical US anatomy layer")
                model = load_model(anatomy[0]["model"])
                audit, source_frame = prepared_apical_view(model, source["case"], protocol)
                pin(source_frame, model.document["source_frame"]["source_frame_sha256"])
                view_policy = default_config_path("us_view_default.json")
                pin(view_policy, file_sha256(view_policy))
                job["view"] = audit["probe"]
                job["prepared_apical_contact"] = audit
        if "volume" in job:
            job["volume"], _ = component(job["volume"])
        from cardioforger.imaging.schedules import resolve_job

        model = (
            load_model(mr_anatomy)
            if kind == "mr" and job.get("view", {}).get("kind") == "a4c" and mr_anatomy
            else None
        )
        with preflight_session.activate():
            expanded = resolve_job(
                job, components, record, source, window, roles=roles, anatomy_model=model
            )
        for concrete in expanded:
            values = json.loads(components[concrete[key]]["text"])
            if "volume" in concrete:
                from cardioforger.imaging.us.protocol import USProtocol
                from cardioforger.imaging.us.volume_request import VolumeRequest

                volume = VolumeRequest.from_dict(json.loads(components[concrete["volume"]]["text"]))
                volume.require_protocol(USProtocol.from_dict(values))
                volume.spec.require_saved_times(record.times)
            if kind == "ct" and values["kvp"] != properties.kvp:
                raise ValueError(f"{name}: acquisition/material kVp mismatch")
            if kind == "mr" and values["field_t"] != properties.field_t:
                raise ValueError(f"{name}: protocol/material field strength mismatch")
        jobs.extend(expanded)
    # Inventory only required flow fields. Producer identities remain declared;
    # setup does not read their payloads to recompute content hashes.
    if "flow" in source:
        import numpy as np

        from cardioforger.imaging.frames import flow_index
        from cardioforger.imaging.us.flow_provenance import validate_blood_flow

        rows = times = None
        scanned_stores = set()
        for job in jobs:
            values = json.loads(components[job.get("protocol", job.get("acquisition"))]["text"])
            if job["modality"] == "ct" or (
                job["modality"] == "mr" and values["sequence"] not in ("bssfp_flow", "pc", "pulse")
            ):
                continue
            if rows is None:
                rows = flow_index(source["flow"])
                times = np.asarray([t for t, _ in rows])
            if "flow_provenance" not in source:
                raise ValueError("Saved-flow imaging requires source.flow_provenance")
            interval = job["source_interval_s"]
            provenance = validate_blood_flow(
                *interval,
                flow_directory=Path(source["flow"]),
                flow_provenance=Path(source["flow_provenance"]),
                run=Path(source["run"]),
                case=Path(source["case"]),
                device="cpu",
            )
            for filename, expected in provenance["identity"]["source_frame_sha256"].items():
                if filename == "beat-manifest.json":
                    continue  # Stored manifest identity is declared, not recomputed.
                actual = pins.get(str((Path(source["run"]) / filename).resolve()))
                if actual != expected:
                    raise ValueError(f"Flow source chunk binding differs: {filename}")
            a = max(0, int(np.searchsorted(times, interval[0], side="right")) - 1)
            b = min(len(rows) - 1, int(np.searchsorted(times, interval[1])))
            for _, field in rows[a : b + 1]:
                _pin_flow_field(field, pins, pin, scanned_stores)
    document = {
        "input_validation": INPUT_VALIDATION,
        "schema": 1,
        "name": raw["name"],
        "resolved": True,
        "source": source,
        "roles": roles,
        "execution": execution,
        "output": target,
        "jobs": jobs,
        "components": components,
        "pins": pins,
        "request": original,
        "window": window,
    }
    document["implementation"] = implementation_identity()
    ids = [job["id"] for job in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("Expanded job ids collide")
    document["identity"] = semantic_identity(document)
    return ResolvedRequest(document)
