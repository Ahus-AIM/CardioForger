"""Scenario overlays on the default model launch (``scenarios/*.json`` at the repository root).

A scenario is a small, hashed overlay on the default launch: a partial conduction config
(bundle-branch or fascicular block by branch name), settings element overrides and
profile run-option overrides. Nothing in ``prepared/`` or in the source settings is
edited: an EP-only scenario re-prepares only the conduction/EP copy into a cached derived
directory ``<data>/scenarios/<conduction overlay hash>/`` (mechanics, mapping, feedback,
valves and the ECG weights are shared with the base, the EP mesh and its node order being
unchanged), and settings overrides write a derived settings.json beside the run. The ``healthy``
scenario is the empty overlay and resolves to exactly the default launch identity.
Scenarios stack (``lbbb+high-afterload``) in order. The launcher records
``scenario: {name, sha256, resolved}`` next to the profile and anatomy identities.
"""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

import numpy as np

from cardioforger.core.hashing import file_sha256
from cardioforger.core.settings_tree import (
    validate_override_key,
    validate_physical_override,
    write_derived_settings,
)
from cardioforger.core.shape_spec import ShapeSpec

SCHEMA = 1
DEFAULT_SCENARIO = "healthy"
SCENARIO_ROOT = Path(__file__).resolve().parents[3] / "scenarios"
OVERLAY_KINDS = ("conduction", "settings", "profile", "shape", "stimulation")
ELECTRICAL_KINDS = ("conduction", "stimulation")
PROFILE_GROUPS = ("seed_options", "run_options", "run_flags")
MANIFEST = "scenario-prepared.json"
MODEL = "scenario-ep-v1"
DERIVED_DIRECTORY = "scenarios"


def canonical_json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def canonical_sha256(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _deep_merge(base, overlay):
    """Dictionaries merge recursively; everything else is replaced by the overlay."""
    if not (isinstance(base, dict) and isinstance(overlay, dict)):
        return json.loads(json.dumps(overlay))
    merged = dict(base)
    for key, value in overlay.items():
        if key == "exclude_seed_branches":
            merged[key] = sorted(set(base.get(key, [])) | set(value))
        else:
            merged[key] = (
                _deep_merge(base.get(key), value) if key in base else _deep_merge(None, value)
            )
    return merged


def scenario_path(name):
    """``scenarios/<name>.json`` by name, or an explicit ``.json`` path."""
    if str(name).endswith(".json"):
        return Path(name).resolve()
    if not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in name):
        raise ValueError(f"Scenario names are lower-case [a-z0-9-_]: {name!r}")
    return SCENARIO_ROOT / f"{name}.json"


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_scenario(name):
    """One validated scenario file."""
    path = scenario_path(name)
    if not path.is_file():
        raise ValueError(f"Unknown scenario {name!r}: {path} does not exist")
    spec = json.loads(path.read_text(), object_pairs_hook=_unique_keys)
    if not isinstance(spec, dict):
        raise ValueError("Scenario document must be an object")
    allowed = {
        "schema",
        "name",
        "title",
        "description",
        "clinical_intent",
        "overlays",
        "expected_signature",
        "references",
        "override_policy",
        "notes",
        "sources",
    }
    if set(spec) - allowed:
        raise ValueError(f"Unknown scenario keys: {sorted(set(spec) - allowed)}")
    if spec.get("override_policy", "reject") not in ("reject", "replace"):
        raise ValueError("override_policy must be reject or replace")
    refs = spec.get("references", [])
    if not isinstance(refs, list) or not all(
        isinstance(ref, str)
        and ref
        and all(c in "abcdefghijklmnopqrstuvwxyz0123456789-_/" for c in ref)
        and all(part for part in ref.split("/"))
        for ref in refs
    ):
        raise ValueError("references must be relative JSON names without extensions or traversal")
    if spec.get("schema") != SCHEMA:
        raise ValueError(f"Scenario {path} needs schema {SCHEMA}")
    for key in ("name", "description", "clinical_intent"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError(f"Scenario {path} needs a non-empty string {key!r}")
    if "title" in spec and (not isinstance(spec["title"], str) or not spec["title"].strip()):
        raise ValueError(f"Scenario {path} title must be a non-empty string (the lay name)")
    if spec["name"] != path.stem:
        raise ValueError(f"Scenario name {spec['name']!r} must match the file {path.name}")
    overlays = spec.get("overlays", {})
    spec["overlays"] = overlays
    if not isinstance(overlays, dict) or set(overlays) - set(OVERLAY_KINDS):
        raise ValueError(f"Scenario overlays are a dict with keys among {OVERLAY_KINDS}")
    for kind, value in overlays.items():
        if not isinstance(value, dict):
            raise ValueError(f"Scenario overlay {kind!r} must be a dict")
    conduction = overlays.get("conduction", {})
    for group in ("branches", "distal"):
        entries = conduction.get(group, {})
        if not isinstance(entries, dict) or not all(
            isinstance(k, str) and isinstance(v, dict) for k, v in entries.items()
        ):
            raise ValueError(f"Conduction overlay {group!r} maps names to partial entries")
    if conduction:
        validate_conduction_overlay(conduction)
    settings = overlays.get("settings", {})
    normalized = {}
    for key, value in settings.items():
        key = key.replace("/", ".")
        if key in normalized:
            raise ValueError(f"Duplicate settings target: {key}")
        normalized[key] = value
    if settings:
        overlays["settings"] = normalized
    for key, value in normalized.items():
        validate_override_key(key)
        validate_physical_override(key, value)
        if isinstance(value, dict):
            continue
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Settings value must be finite: {key!r}")
        if not isinstance(value, str | int | float) or isinstance(value, bool):
            raise ValueError(f"Settings override {key!r} must be a string or a number")
    profile = overlays.get("profile", {})
    if set(profile) - set(PROFILE_GROUPS):
        raise ValueError(f"Profile overlay keys are among {PROFILE_GROUPS}")
    if "run_flags" in profile and not isinstance(profile["run_flags"], list):
        raise ValueError("Profile overlay run_flags is a list")
    for group in ("seed_options", "run_options"):
        if group in profile and not isinstance(profile[group], dict):
            raise ValueError(f"Profile overlay {group} is a dict")
    if "shape" in overlays:
        ShapeSpec.from_dict(overlays["shape"])
    if "stimulation" in overlays:
        from cardioforger.electrical.activation import validate_stimulation_overlay

        validate_stimulation_overlay(overlays["stimulation"])
    if not isinstance(spec.get("expected_signature", {}), dict):
        raise ValueError("expected_signature is a dict")
    spec["path"] = str(path)
    spec["sha256"] = file_sha256(path)
    return spec


def _merge_overlays(resolved, overlays):
    merged = json.loads(json.dumps(resolved))
    if "conduction" in overlays:
        merged["conduction"] = _deep_merge(merged.get("conduction", {}), overlays["conduction"])
    if "settings" in overlays:
        merged["settings"] = {**merged.get("settings", {}), **overlays["settings"]}
    if "shape" in overlays:
        merged["shape"] = {**merged.get("shape", {}), **overlays["shape"]}
    if "stimulation" in overlays:
        current = merged.get("stimulation", {})
        stimulation = {
            "sinus": {**current.get("sinus", {}), **overlays["stimulation"].get("sinus", {})}
        }
        foci = list(current.get("ventricular_foci", []))
        foci.extend(overlays["stimulation"].get("ventricular_foci", []))
        names = [focus["name"] for focus in foci]
        if len(set(names)) != len(names):
            raise ValueError(f"Stacked scenarios repeat a ventricular focus name: {names}")
        if foci:
            stimulation["ventricular_foci"] = foci
        if not stimulation["sinus"]:
            del stimulation["sinus"]
        merged["stimulation"] = stimulation
    if "profile" in overlays:
        profile = dict(merged.get("profile", {}))
        for group in ("seed_options", "run_options"):
            if group in overlays["profile"]:
                profile[group] = {**profile.get(group, {}), **overlays["profile"][group]}
        if "run_flags" in overlays["profile"]:
            flags = list(profile.get("run_flags", []))
            flags.extend(f for f in overlays["profile"]["run_flags"] if f not in flags)
            profile["run_flags"] = flags
        merged["profile"] = profile
    return merged


@dataclass(frozen=True)
class Scenario:
    """A resolved (possibly stacked) scenario: canonical overlays and their hash."""

    name: str
    names: tuple
    resolved: dict
    sha256: str
    sources: tuple
    expected_signature: dict = field(default_factory=dict)

    @property
    def conduction(self):
        return self.resolved.get("conduction") or None

    @property
    def settings(self):
        return self.resolved.get("settings") or None

    @property
    def profile(self):
        return self.resolved.get("profile") or None

    @property
    def shape(self):
        return self.resolved.get("shape") or None

    @property
    def stimulation(self):
        return self.resolved.get("stimulation") or None

    @property
    def electrical(self):
        """The overlays that need a derived EP copy (conduction and stimulation), or None."""
        if self.conduction is None and self.stimulation is None:
            return None
        return {kind: self.resolved[kind] for kind in ELECTRICAL_KINDS if self.resolved.get(kind)}

    @property
    def electrical_sha256(self):
        """Identity of the derived EP copy: the conduction hash alone when no stimulation
        overlay is present, so existing conduction-only copies keep their folders; with one,
        the hash of the electrical overlays and the effective focus schedules (defaults filled
        in), so a changed stimulus default prepares a new copy instead of overwriting the one
        that saved runs still bind to."""
        if self.stimulation is None:
            return self.conduction_sha256
        from cardioforger.electrical.activation import focus_schedules

        return canonical_sha256(
            {**self.electrical, "focus_schedules": focus_schedules(self.stimulation)}
        )

    @property
    def is_default(self):
        return not any(self.resolved.get(kind) for kind in OVERLAY_KINDS)

    @property
    def conduction_sha256(self):
        return canonical_sha256(self.conduction or {})

    def record(self):
        """The identity block recorded by the launcher."""
        return {
            "name": self.name,
            "sha256": self.sha256,
            "resolved": json.loads(canonical_json(self.resolved)),
            "sources": [dict(source) for source in self.sources],
            "expected_signature": dict(self.expected_signature),
        }

    def derived_directory(self, data):
        """Cached EP copy of this conduction/stimulation overlay under the prepared data."""
        if self.electrical is None:
            raise ValueError(f"Scenario {self.name} has no conduction or stimulation overlay")
        return Path(data).resolve() / DERIVED_DIRECTORY / self.electrical_sha256[:16]

    def apply_profile(self, spec):
        """Profile run/seed options and flags with this scenario's overrides."""
        if self.profile is None:
            return spec
        profile = json.loads(json.dumps(spec))
        for group in ("seed_options", "run_options"):
            profile[group] = {**profile.get(group, {}), **self.profile.get(group, {})}
        flags = list(profile.get("run_flags", []))
        flags.extend(f for f in self.profile.get("run_flags", []) if f not in flags)
        profile["run_flags"] = flags
        return profile


def resolve_scenario(spec=DEFAULT_SCENARIO):
    """``NAME[+NAME...]`` (or paths) applied in order; the hash covers the resolved overlays."""
    if isinstance(spec, Scenario):
        return spec
    parts = [part for part in str(spec).split("+") if part]
    if not parts:
        raise ValueError("A scenario spec is NAME[+NAME...]")
    resolved, sources, signature, names = {}, [], {}, []

    def visit(path, root, active):
        nonlocal resolved
        path = Path(path).resolve()
        if path in active:
            raise ValueError(f"Cyclic scenario reference: {path}")
        scenario = load_scenario(str(path))
        for ref in scenario.get("references", []):
            visit(root / (ref + ".json"), root, (*active, path))
        overlays = scenario["overlays"]
        if scenario.get("override_policy", "reject") == "reject":
            _reject_conflicts(resolved, overlays)
        resolved = _merge_overlays(resolved, overlays)
        signature.update(scenario.get("expected_signature", {}))
        sources.append(
            {"name": scenario["name"], "path": scenario["path"], "sha256": scenario["sha256"]}
        )

    for part in parts:
        path = scenario_path(part)
        visit(path, path.parent, ())
        names.append(path.stem)
    resolved = {kind: resolved[kind] for kind in OVERLAY_KINDS if resolved.get(kind)}
    return Scenario(
        name="+".join(names),
        names=tuple(names),
        resolved=resolved,
        sha256=canonical_sha256(resolved),
        sources=tuple(sources),
        expected_signature=signature,
    )


def with_shape(scenario, assignments):
    """``scenario`` with ``KEY=VALUE`` shape parameters from the command line on top of its own.

    Each assignment replaces the scenario's value; the name and the hash record the result.
    """
    if not assignments:
        return scenario
    values = {}
    for assignment in assignments:
        key, separator, text = assignment.partition("=")
        if not separator:
            raise ValueError(f"A shape parameter is KEY=VALUE, not {assignment!r}")
        try:
            number = [float(v) for v in text.split(",")]
        except ValueError as error:
            raise ValueError(f"Shape parameter {key} needs numbers: {text!r}") from error
        values[key] = number if len(number) > 1 else number[0]
    shape = {**(scenario.shape or {}), **values}
    if "random_seed" in shape:
        if shape["random_seed"] != int(shape["random_seed"]):
            raise ValueError(f"random_seed must be an integer, not {shape['random_seed']!r}")
        shape["random_seed"] = int(shape["random_seed"])
    spec = ShapeSpec.from_dict(shape)
    resolved = {**scenario.resolved, "shape": shape}
    resolved = {kind: resolved[kind] for kind in OVERLAY_KINDS if resolved.get(kind)}
    return replace(
        scenario,
        name=f"{scenario.name}+shape-{spec.sha256()[:8]}",
        resolved=resolved,
        sha256=canonical_sha256(resolved),
    )


def shape_directory(data, scenario):
    """Prepared shape of ``scenario``: beside ``data``, whose own content stays as it is, or under
    ``$CARDIOFORGER_SHAPE_DATA``. A shape takes as much disk as a data version (2.4 GB)."""
    data = Path(data).resolve()
    spec = ShapeSpec.from_dict(scenario.shape)
    root = os.environ.get("CARDIOFORGER_SHAPE_DATA")
    parent = Path(root) if root else data.with_name(f"{data.name}.shapes")
    return parent / spec.sha256()[:16]


def prepare_scenario_shape(data, scenario, *, device="cuda:0", workers=8):
    """The data version of ``scenario``'s shape, prepared once in its own process (the launcher
    stays free of its imports); returns the directory."""
    target = shape_directory(data, scenario)
    if (target / "shape-variant.json").is_file():  # written last
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    spec = target.with_name(f"{target.name}.spec.json")
    spec.write_text(json.dumps(scenario.shape, indent=1) + "\n")
    script = SCENARIO_ROOT.parent / "scripts/prepare_shape_variant.py"
    print(f"Preparing shape {scenario.shape} in {target}", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--base",
            str(Path(data).resolve()),
            "--output",
            str(target),
            "--spec",
            str(spec),
            "--device",
            str(device),
            "--workers",
            str(workers),
        ],
        check=True,
    )
    return target


def _reject_conflicts(base, incoming, path=""):
    for key in base.keys() & incoming.keys():
        left, right = base[key], incoming[key]
        here = f"{path}.{key}" if path else key
        if isinstance(left, dict) and isinstance(right, dict):
            # A physical descriptor is an atomic assignment, not two mergeable leaves.
            if "multiply" in left or "multiply" in right:
                if left != right:
                    raise ValueError(
                        f"Conflicting composition at {here}; use override_policy replace"
                    )
            else:
                _reject_conflicts(left, right, here)
        elif left != right and key not in (
            "run_flags",
            "exclude_seed_branches",
            "ventricular_foci",
        ):
            raise ValueError(f"Conflicting composition at {here}; use override_policy replace")


def validate_conduction_overlay(overlay):
    """Only supported physical controls, checked against the shipped graph and calibration."""
    from cardioforger.core.main_preparation import CONFIG_NAMES, CONFIGS
    from cardioforger.electrical.conduction import class_conductivity

    base = json.loads((CONFIGS / CONFIG_NAMES[0]).read_text())
    if set(overlay) - {"branches", "distal", "class_velocity_m_s"}:
        raise ValueError("Unknown conduction overlay keys")
    branch_names = {b["name"] for b in base["branches"]}
    for name, entry in overlay.get("branches", {}).items():
        if name not in branch_names or set(entry) != {"enabled"}:
            raise ValueError(f"unknown branches target or keys: {name}")
        if not isinstance(entry["enabled"], bool):
            raise ValueError("Branch enabled must be boolean")
    for chamber, entry in overlay.get("distal", {}).items():
        if chamber not in {d["chamber"] for d in base["distal"]} or set(entry) - {
            "enabled",
            "exclude_seed_branches",
        }:
            raise ValueError(f"Unknown distal target or keys: {chamber}")
        if "enabled" in entry and not isinstance(entry["enabled"], bool):
            raise ValueError("Distal enabled must be boolean")
        excluded = entry.get("exclude_seed_branches", [])
        seeds = {s["branch"] for d in base["distal"] if d["chamber"] == chamber for s in d["seeds"]}
        if not isinstance(excluded, list) or any(
            not isinstance(name, str) or name not in seeds for name in excluded
        ):
            raise ValueError(f"Unknown distal seed exclusion: {chamber}")
    velocities = overlay.get("class_velocity_m_s", {})
    if not isinstance(velocities, dict):
        raise ValueError("class_velocity_m_s must be a dict")
    for name, speed in velocities.items():
        if (
            name not in base["classes"]
            or isinstance(speed, bool)
            or not isinstance(speed, int | float)
            or not math.isfinite(speed)
        ):
            raise ValueError(f"Invalid cable class/velocity: {name}")
        class_conductivity(
            {**base["classes"][name], "conduction_velocity_m_s": speed}, base["calibration"]
        )


def apply_conduction_overlay(config, overlay):
    """The base conduction config with ``branches``/``distal`` entries merged by name.

    Branches are matched by ``name``, distal blocks by ``chamber``. Seed exclusions
    remove the corresponding distal connections. Unknown names are errors.
    Disabling a parent branch does not disable its children or the seeds on
    them (``conduction.load_config`` refuses such a config), so a block lists them.
    """
    validate_conduction_overlay(overlay)
    config = json.loads(json.dumps(config))
    overlay = dict(overlay)
    overlay.pop("class_velocity_m_s", None)  # Applied by the fixed-graph property owner below.
    for group, key in (("branches", "name"), ("distal", "chamber")):
        entries = overlay.pop(group, {})
        existing = {entry[key]: entry for entry in config.get(group, [])}
        unknown = set(entries) - set(existing)
        if unknown:
            raise ValueError(f"Conduction overlay names unknown {group}: {sorted(unknown)}")
        for name, partial in entries.items():
            partial = dict(partial)
            excluded = partial.pop("exclude_seed_branches", [])
            if excluded:
                existing[name]["seeds"] = [
                    seed for seed in existing[name]["seeds"] if seed["branch"] not in excluded
                ]
            existing[name].update(_deep_merge(existing[name], partial))
    return _deep_merge(config, overlay)


def write_settings(source, overrides, output):
    """A derived ``settings.json`` with leaf values replaced; the source is never edited.

    Keys are dotted element paths into the settings tree (``/`` also separates), e.g.
    ``Plugins.Circulation.Circs.Circ_1.CircParameters.SysPerResist``; each must match
    exactly one leaf. ``source`` is a settings.json (or the inherited XML). Returns the
    settings fingerprint of the written file (the canonical tree hash).
    """
    return write_derived_settings(source, overrides, output)


def read_scenario_manifest(directory, data=None, scenario=None):
    """The derived EP copy's manifest; optionally checked against its data and overlay."""
    directory = Path(directory).resolve()
    record = json.loads((directory / MANIFEST).read_text())
    if (
        record.get("schema") != 1
        or record.get("status") != "complete"
        or record.get("model") != MODEL
    ):
        raise ValueError("Unsupported or incomplete scenario EP manifest")
    electrical = directory / record.get("electrical", "")
    if not (electrical / "manifest.json").is_file():
        raise ValueError(f"Scenario EP copy lacks its electrical directory: {directory}")
    if data is not None:
        manifest = Path(data).resolve() / "main-prepared.json"
        if file_sha256(manifest) != record["main_manifest_sha256"]:
            raise ValueError("Scenario EP copy was prepared from a different main model")
    if scenario is not None:
        recorded = record.get("electrical_overlay_sha256", record["conduction_overlay_sha256"])
        if recorded != scenario.electrical_sha256:
            raise ValueError("Scenario EP copy belongs to another conduction/stimulation overlay")
        if scenario.stimulation is not None:
            from cardioforger.electrical.activation import focus_schedules

            report = record.get("stimulation_report") or {}
            recorded_schedules = [
                {k: focus[k] for k in ("name", "amplitude", "period_s", "duration_s", "offset_s")}
                for focus in report.get("ventricular_foci", [])
            ]
            if recorded_schedules != focus_schedules(scenario.stimulation):
                raise ValueError(
                    "Scenario EP copy was prepared with another focus schedule (a default "
                    f"changed); remove {directory} to prepare it again"
                )
    return record


def prepare_scenario_electrical(data, scenario, *, workers=None):
    """Prepare (or reuse) the cached conduction/EP copy of a scenario's conduction overlay.

    The same three preparation steps as the main preparation (His-Purkinje network,
    AV node, cable properties) run from the upstream ``prepared/electrical`` of the data
    with the overlaid conduction config; the output is keyed by the overlay hash and
    checked against the main manifest. ECG weights are shared with the base (same EP
    points, checked by the ECG projector at load).
    """
    from cardioforger.core.main_preparation import (
        CONFIG_NAMES,
        CONFIGS,
        read_main_manifest,
    )
    from cardioforger.electrical.av_node_prepare import prepare_av_node
    from cardioforger.electrical.conduction import prepare_conduction
    from cardioforger.electrical.conduction_parameters import (
        prepare_conduction_parameters,
    )

    scenario = resolve_scenario(scenario)
    data = Path(data).resolve()
    main_record = read_main_manifest(data)
    target = scenario.derived_directory(data)
    if target.exists():
        return read_scenario_manifest(target, data, scenario)
    base_config = CONFIGS / CONFIG_NAMES[0]
    config = apply_conduction_overlay(
        json.loads(base_config.read_text()), scenario.conduction or {}
    )
    config["name"] = f"{config['name']}+scenario-{scenario.electrical_sha256[:16]}"
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.with_name(f".{target.name}.preparing-{uuid4().hex}")
    stage.mkdir()
    try:
        resolved = stage / "conduction-config.json"
        resolved.write_text(json.dumps(config, indent=2) + "\n")
        case = data / "prepared/mechanics/case.npz"
        print(f"Preparing scenario conduction {scenario.name} in {stage}", flush=True)
        report = prepare_conduction(
            data / "prepared/electrical", case, resolved, stage / "electrical-conduction"
        )
        prepare_av_node(
            stage / "electrical-conduction",
            case,
            CONFIGS / CONFIG_NAMES[1],
            stage / "electrical-av",
        )
        properties = CONFIGS / CONFIG_NAMES[2]
        if (scenario.conduction or {}).get("class_velocity_m_s"):
            spec = json.loads(properties.read_text())
            spec["class_velocity_m_s"].update(scenario.conduction["class_velocity_m_s"])
            properties = stage / "conduction-properties.json"
            properties.write_text(json.dumps(spec, indent=2) + "\n")
        prepare_conduction_parameters(
            stage / "electrical-av", resolved, properties, stage / "electrical-main"
        )
        stimulation_report = None
        if scenario.stimulation is not None:
            stimulation_report = _apply_stimulation_overlay(
                stage / "electrical-main", case, scenario.stimulation
            )
        record = {
            "schema": 1,
            "status": "complete",
            "model": MODEL,
            "scenario": scenario.name,
            "conduction_overlay": json.loads(canonical_json(scenario.conduction or {})),
            "conduction_overlay_sha256": scenario.conduction_sha256,
            "stimulation_overlay": json.loads(canonical_json(scenario.stimulation or {})),
            "stimulation_report": stimulation_report,
            "electrical_overlay_sha256": scenario.electrical_sha256,
            "conduction_config": "conduction-config.json",
            "conduction_config_sha256": file_sha256(resolved),
            "base_config_sha256": file_sha256(base_config),
            "main_data": str(data),
            "main_model": main_record["model"],
            "main_manifest_sha256": file_sha256(data / "main-prepared.json"),
            "electrical": "electrical-main",
            "ecg": "shared with the base: " + main_record["ecg"],
            "shared": ["mechanics", "mapping", "feedback", "valves", "ring-valves", "ecg"],
            "junctions_by_chamber": report["junctions_by_chamber"],
            "branches": sorted(report["branches"]),
            "network_sha256": report["network_sha256"],
        }
        temporary = stage / (MANIFEST + ".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(stage / MANIFEST)
        read_scenario_manifest(stage, data, scenario)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    if target.exists():
        shutil.rmtree(stage, ignore_errors=True)
        return read_scenario_manifest(target, data, scenario)
    stage.rename(target)
    return record


def _apply_stimulation_overlay(electrical, case_npz, overlay):
    """Rewrite ``stimulation.npy`` of a derived EP copy in place (its own file, never the base)."""
    from cardioforger.electrical.activation import (
        VentricularCoordinates,
        stimulation_overlay_table,
    )

    electrical = Path(electrical)
    material = np.load(electrical / "material.npy")
    coordinates = VentricularCoordinates(case_npz, np.load(electrical / "points.npy"), material)
    source = np.load(electrical / "stimulation.npy")
    table, report = stimulation_overlay_table(source, coordinates, overlay)
    target = electrical / "stimulation.npy"
    target.unlink()  # a hard link from the conduction stage; the base keeps its own file
    np.save(target, table)
    manifest = electrical / "manifest.json"
    record = json.loads(manifest.read_text())
    # Inside activation_sequence: the ECG projector and checkpoint identity treat that block as
    # the stimulus description (lead fields do not depend on stimulus sites).
    activation = dict(record.get("activation_sequence") or {})
    record["activation_sequence"] = activation
    activation["stimulation_overlay"] = {
        "overlay": json.loads(canonical_json(overlay)),
        "source_stimulation_sha256": _sha256_bytes(source.tobytes()),
        "stimulation_sha256": file_sha256(target),
        "report": report,
    }
    manifest.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"stimulation_overlay": report}), flush=True)
    return report


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def default_output(data, scenario):
    """``runs/<data version>/<scenario>`` relative to the working directory."""
    return Path("runs") / Path(data).resolve().name / resolve_scenario(scenario).name
