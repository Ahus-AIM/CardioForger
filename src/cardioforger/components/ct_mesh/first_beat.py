"""First coupled electromechanical attempts on a prepared CT-mesh candidate (experimental)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from cardioforger.components.ct_mesh import cycle
from cardioforger.core.hashing import file_sha256
from cardioforger.core.main_model import reference_data_directory

REFERENCE_DATA = reference_data_directory()
COHORT = "cardiac/ct-mesh-cohort"
CHAMBERS = ("LV", "RA", "RV", "LA")  # circulation / cavity_volumes order
CAVITY_SURFACES = {"LV": 131, "RA": 132, "RV": 130, "LA": 133}

# Options of the default launch profile (main_simulation_full_stack_v1, run_options) that act on
# the solver inputs available to a candidate; the right-valve inertia and venous resistance are
# the default launch's circulation tunings (unmodified circulation, no volume scaling).
LAUNCH_OPTIONS = {
    "systemic-venous-resistance": 0.01,
    "right-valve-inertia-coefficient": 2.09,
    "contact-minimum-cosine": 0.1,
    "newmark-mode": "damped",
    "record-detail": "economic",
    "export-every": 2,
    "voltage-frames-every-ms": 2,
    "invalid-deformation-policy": "log",
    # every contact start-up solve must meet the mechanical acceptance, else no launch
    "startup-acceptance": "require",
}


OUTPUT_ROOT = None  # set by ``--root``: attempt directories go there instead of first-beat/


def artifact_directory():
    from cardioforger.core.artifacts import artifact_root

    return OUTPUT_ROOT or Path(artifact_root()) / COHORT / "first-beat"


def case_inputs(case_dir, prepared_layout=False, electrical=None):
    """Inputs of a pipeline case.

    ``electrical``: another electrical folder than the case's own ``ep/prepared/electrical-main``
    (the derived copy of an electrical overlay, ``electrical_variant``); everything else is the
    case's.

    ``prepared_layout`` passes ``<case_dir>/launch-prepared/{mechanics,mapping}`` as ``--case`` and
    ``--mapping``: real sibling directories of the same case and mapping files, which is what the
    saved-run viewer's source binding requires (``prepare_launch_directory`` makes them). The
    pipeline's own ``ep/prepared/mechanics`` is a symlink to ``case/`` and cannot be used.
    """
    case_dir = Path(case_dir).resolve()
    ep = case_dir / "ep/prepared"
    launch = case_dir / LAUNCH_PREPARED
    return {
        "case": launch / "mechanics" if prepared_layout else case_dir / "case",
        "electrical": Path(electrical) if electrical else ep / "electrical-main",
        "mapping": launch / "mapping" if prepared_layout else ep / "mapping",
        "feedback": ep / "feedback",
        "settings": case_dir / "export/settings/ultrasound_IV.xml",
    }


def _git(*arguments):
    root = Path(__file__).resolve().parents[4]
    try:
        return subprocess.run(
            ["git", "-C", str(root), *arguments], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return f"unavailable: {error}"


def source_record():
    """Commit and uncommitted state of the solver source this launch imports."""
    import cardioforger

    # A pinned copy of the source (a directory ``<pin>/src`` with ``<pin>/pinned-source.json``)
    # names its own commit; ``git`` below then describes the checkout that contains the copy.
    pin_file = Path(cardioforger.__file__).resolve().parents[2] / "pinned-source.json"
    pinned = json.loads(pin_file.read_text()) if pin_file.is_file() else None
    return {
        **({} if pinned is None else {"pinned_source": {**pinned, "tree": str(pin_file.parent)}}),
        "import_path": str(Path(cardioforger.__file__).resolve().parent),
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "solver_source_status": _git("status", "--porcelain", "--", "src/cardioforger") or "clean",
        "ct_mesh_status": _git(
            "status", "--porcelain", "--", "src/cardioforger/components/ct_mesh"
        ),
        "first_beat_sha256": file_sha256(__file__),
    }


def gpu_record(device):
    index = int(str(device).split(":")[-1])
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {"device": device, "index": index, "nvidia_smi_all_gpus_at_launch": query.splitlines()}


def input_identity(inputs):
    files = {
        "case.npz": inputs["case"] / "case.npz",
        "case.json": inputs["case"] / "case.json",
        "settings": inputs["settings"],
        "electrical manifest": inputs["electrical"] / "manifest.json",
        "electrical points": inputs["electrical"] / "points.npy",
        "mapping": inputs["mapping"] / "mapping.npz",
        "mapping.json": inputs["mapping"] / "mapping.json",
        "feedback": inputs["feedback"] / "feedback.json",
    }
    return {name: {"path": str(path), "sha256": file_sha256(path)} for name, path in files.items()}


LAUNCH_PREPARED = "launch-prepared"
PREPARED_MANIFEST = "ct-launch-prepared.json"
PRODUCER = "cardioforger.components.ct_mesh.first_beat (CT-mesh study driver)"
RECEIPT_SCHEMA = "ct-mesh-first-beat-main-run-v1"


def prepare_launch_directory(case_dir):
    """``launch-prepared/{mechanics,mapping}``: hard links (else copies) of the case and mapping.

    The files are those of ``case/`` and ``ep/prepared/mapping``; each is hashed against its
    source after linking. An existing launch directory is only accepted when it agrees.
    """

    case_dir = Path(case_dir).resolve()
    sources = {
        "mechanics": (
            case_dir / "case",
            ("case.npz", "case.json")
            + (("sac_field.npz",) if (case_dir / "case/sac_field.npz").exists() else ()),
        ),
        "mapping": (case_dir / "ep/prepared/mapping", ("mapping.npz", "mapping.json")),
    }
    for part, (source, names) in sources.items():
        target = case_dir / LAUNCH_PREPARED / part
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            if not (target / name).exists():
                try:
                    os.link(source / name, target / name)
                except OSError:
                    shutil.copy2(source / name, target / name)
            if (target / name).is_symlink() or file_sha256(target / name) != file_sha256(
                source / name
            ):
                raise ValueError(f"{target / name} is not the file {source / name}")


def prepared_files(inputs):
    """The five files the viewer's source binding hashes, in its order."""
    return [
        inputs["case"] / "case.npz",
        inputs["mapping"] / "mapping.npz",
        inputs["mapping"] / "mapping.json",
        inputs["electrical"] / "manifest.json",
        inputs["electrical"] / "points.npy",
    ]


def write_prepared_manifest(case_dir, inputs):
    """Study preparation manifest next to ``ep/``: sha256 of the files this launch reads.

    It describes only this candidate's preparation (no reference-model identity). An existing
    manifest must agree with the files; it is never rewritten, because receipts pin its hash.
    """

    case_dir = Path(case_dir).resolve()
    document = {
        "schema": "ct-mesh-prepared-v1",
        "producer": PRODUCER,
        "model": f"ct-mesh candidate {case_dir.name}",
        "scope": "hashes of the preparation files read by the launch; no reference model",
        # a file outside the case folder (the derived electrical copy of an overlay) by its path
        "files_sha256": {
            (str(path.relative_to(case_dir)) if path.is_relative_to(case_dir) else str(path)): (
                file_sha256(path)
            )
            for path in prepared_files(inputs)
        },
    }
    path = case_dir / PREPARED_MANIFEST
    if path.exists():
        if json.loads(path.read_text()) != document:
            raise ValueError(f"{path} exists and differs from the files on disk")
    else:
        write_json(path, document)
    return path


def _receipt_path(output):
    return output.with_name(output.name + ".main-run.json")


def owner_pending_settings(circulation_areas):
    """The study settings of a valve run that are not production defaults and await the owner."""
    return [
        {
            "status": "owner decision pending",
            "setting": "circulation reference areas RavValveAreaRef and PulArtValveAreaRef set "
            "from the patient's tricuspid and pulmonary orifice disks",
            "why": "the right shells' disk areas exceed the volume-scaled reference areas of the "
            "periodic-circulation rule, which the shell coupling rejects "
            "(right_shell_hydraulics.hydraulic_parameters); the guard is unchanged",
            "rule": circulation_areas["rule"],
            "areas": circulation_areas["areas"],
            "settings_output_sha256": circulation_areas["output_sha256"],
            "scope": "study settings text only (Circ_1 of the settings XML); no production code, "
            "default, tolerance or guard changed; the left valves' areas are unchanged",
        }
    ]


def valve_launch_options(valves_dir):
    """``shell-*`` run options and flags of the default launch profile, with the ring-fit shells
    of ``valves_dir`` (the profile's ``@stack/ring-valves``). The other run options of the profile
    are ``LAUNCH_OPTIONS``; ``checkpoint-every`` is an argument."""
    from cardioforger.core.main_simulation import DEFAULT_PROFILE

    profile = json.loads(Path(DEFAULT_PROFILE).read_text())
    options = {k: v for k, v in profile["run_options"].items() if k.startswith("shell-")}
    if options.get("shell-right-valves") != "@stack/ring-valves":
        raise ValueError("the default profile no longer names @stack/ring-valves")
    options["shell-right-valves"] = str(Path(valves_dir).resolve() / "ring-valves")
    flags = [f for f in profile["run_flags"] if f.startswith("shell-")]
    return options, flags


# options of ``LAUNCH_OPTIONS`` that belong to the beat record: the seed run writes none
RECORD_OPTIONS = ("record-detail", "export-every", "voltage-frames-every-ms")


def seed_argv(inputs, output, device, options, settings, valves_dir):
    """Two-step seed run with the reduced passive valves (``run_main_simulation``'s seed stage:
    2 steps, checkpoint at 2, no beat record), same solver policy as the coupled stage."""
    seed_options = {k: v for k, v in options.items() if k not in RECORD_OPTIONS}
    argv = build_argv(inputs, output, 2, device, seed_options, 2, settings)
    argv += ["--passive-valves", str(Path(valves_dir).resolve() / "valves")]
    argv += ["--export-every", "1", "--no-beat-record"]
    return argv


def aortic_lumen_argv(args, inputs, valves_dir, settings, record):
    """``--aortic-lumen REFERENCE_MMHG WALL_COMPLIANCE`` of a case with a stiffened aortic wall.

    The compliance is the converged measurement recorded with the stiffened case
    (``aortic_wall.prepare``); the reference pressure is the one of the circulation's initial
    systemic arterial volume in the settings of this launch. Both are copied to ``record``."""
    from cardioforger.components.ct_mesh import aortic_wall, aortic_wave

    if valves_dir is None:
        raise ValueError("--aortic-lumen needs --valves (coarse flow)")
    stiffening = aortic_wall.case_record(inputs["case"] / "case.json")
    if stiffening is None:
        raise ValueError("--aortic-lumen needs a case with a recorded aortic wall stiffening")
    reference = aortic_wall.circulation_reference_mmhg(settings or inputs["settings"])
    compliance = stiffening["measured_wall_compliance_ml_per_mmhg"]
    record["aortic_lumen"] = {
        "reference_mmhg": reference,
        "wall_compliance_ml_per_mmhg": compliance,
        "stiffening": {k: v for k, v in stiffening.items() if k != "calibration"},
    }
    argv = ["--aortic-lumen", repr(reference), repr(compliance)]
    # A case prepared with the segment geometry runs the wave lumen; --aortic-uniform selects the
    # uniform-pressure lumen explicitly (comparison runs, checkpoints of the uniform model).
    case = Path(inputs["case"])  # <dir>/case or <dir>/launch-prepared/mechanics (absolute)
    wave = next(
        (c for c in (d / aortic_wave.GEOMETRY_FILE for d in case.parents[:2]) if c.is_file()), None
    )
    if not getattr(args, "aortic_uniform", False) and wave is not None:
        record["aortic_lumen"]["wave_geometry"] = {
            "file": str(wave),
            "sha256": aortic_wave.file_sha256(wave),
        }
        argv += ["--aortic-wave", str(wave)]
    return argv


def valve_argv(argv, valves_dir, seed_checkpoint=None):
    """Add prepared valves and coarse flow, resuming the older seed when supplied."""
    options, flags = valve_launch_options(valves_dir)
    valves_dir = Path(valves_dir).resolve()
    extra = [
        "--passive-valves",
        str(valves_dir / "valves"),
    ]
    if seed_checkpoint is not None:
        extra += [
            "--resume",
            str(seed_checkpoint),
            "--resume-sha256",
            "pending",  # ``launch`` replaces this with the completed seed file's hash.
            "--initialize-coarse-flow",
        ]
    extra += ["--coarse-flow", str(valves_dir / "coarse-flow.npz")]
    for key, value in options.items():
        extra += ["--" + key, str(value)]
    extra += ["--" + flag for flag in flags]
    return argv + extra


def write_launch_receipt(path, record, output, manifest, status, results=()):
    """Sibling ``<output>.main-run.json`` of a CT launch: the fields the saved-run viewer reads.

    Written with the main launcher's atomic writer and hashing. It carries the actual command,
    the study preparation manifest and the EP manifest hash; there is no scenario, profile,
    seed, passive-valve or reference-model entry, because this launch has none of them.
    """
    from cardioforger.core.main_simulation import _write_record

    argv = record["argv"]
    source = record["source"]
    pinned = source.get("pinned_source") or {}
    inputs = record["prepared_inputs"]
    _write_record(
        Path(path),
        {
            "schema": RECEIPT_SCHEMA,
            "producer": PRODUCER,
            "status": status,
            "commands": [
                *(
                    [
                        {
                            "stage": "seed",
                            "output": str(record["seed_output"]),
                            "argv": record["seed_argv"],
                        }
                    ]
                    if "seed_argv" in record
                    else []
                ),
                {"stage": "coupled", "output": str(output), "argv": argv},
            ],
            "prepared_model": {
                "model": f"ct-mesh candidate {Path(manifest).parent.name}",
                "manifest": str(manifest),
                "manifest_sha256": file_sha256(manifest),
                "producer": PRODUCER,
            },
            "electrical_manifest_sha256": file_sha256(Path(inputs["electrical"]) / "manifest.json"),
            "source_commit": pinned.get("commit") or source["commit"],
            "source_tree": pinned.get("tree") or source["import_path"],
            "launch_options": record["launch_options"],
            "circulation": record["circulation"],
            "launch_record": str(Path(record["attempt"]) / "run.json"),
            "results": list(results),
            **(
                {"owner_pending_study_settings": record["owner_pending_study_settings"]}
                if "owner_pending_study_settings" in record
                else {}
            ),
            **(
                {"electrical_overlay": record["electrical_overlay"]}
                if "electrical_overlay" in record
                else {}
            ),
            **({"valves": record["valves"]} if "valves" in record else {}),
            **({"aortic_lumen": record["aortic_lumen"]} if "aortic_lumen" in record else {}),
            **(
                {"pericardial_sac": record["pericardial_sac"]}
                if "pericardial_sac" in record
                else {}
            ),
            "not_applicable": [
                "scenario, conduction/stimulation overlay, launch profile (no main-model scenario)",
                *(
                    ["rest checkpoint (the seed run starts from the CT geometry), ECG"]
                    if "seed_argv" in record
                    else ["legacy seed checkpoint, ECG"]
                    if "pericardial_sac" in record
                    else ["seed/rest checkpoint, passive valves, coarse flow, shell valves"]
                ),
                "reference-model manifest main-prepared.json and its data identity",
            ],
        },
    )


def new_attempt(name):
    directory = artifact_directory() / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def write_json(path, document):
    Path(path).write_text(json.dumps(document, indent=1, default=str, allow_nan=True) + "\n")


# --------------------------------------------------------------------------------------------
# Circulation scaling by the existing similarity rule
# --------------------------------------------------------------------------------------------


def chamber_volumes_ml(case_file):
    """Cavity-surface volumes (ml) of a prepared ``case.npz`` at its initial position; LV, RA, RV,
    LA. Closed surfaces include the cell-less caps (the solver's own ``cavity_volumes``)."""
    import torch

    from cardioforger.mechanics.boundary import cavity_volumes

    with np.load(case_file) as data:
        nodes = torch.tensor(data["initial_position"], dtype=torch.float64)
        triangles, ids = data["triangles"], data["surface_ids"]
    surfaces = {s: torch.tensor(triangles[ids == s]) for s in CAVITY_SURFACES.values()}
    values = cavity_volumes(nodes, surfaces) * 1e6
    return dict(zip(CHAMBERS, [float(v) for v in values], strict=False))


# ``--circulation`` values of ``periodic_circulation_settings`` and their ``basis``.
PERIODIC_BASES = {
    "periodic-lv": "LV",
    "periodic-lv-similar": "LV",
    "periodic-sum": "sum",
    "periodic-split": "split",
    "periodic-own": "own",
}


def scaled_settings(candidate_case_file, settings_file, output_file):
    """Settings with the circulation similarity-scaled to the candidate's total chamber volume:
    s = (sum of the four candidate cavity volumes / sum of root12's)^(1/3), applied through the
    existing ``heart_scale.scale_settings`` (volumes, compliances, flows x s^3, resistances / s^3,
    valve reference areas x s^2; pressures and times unchanged)."""
    from cardioforger.components.chest_fit.heart_scale import scale_settings

    candidate = chamber_volumes_ml(candidate_case_file)
    reference = chamber_volumes_ml(REFERENCE_DATA / "prepared/mechanics/case.npz")
    scale = (sum(candidate.values()) / sum(reference.values())) ** (1 / 3)
    text, powers = scale_settings(Path(settings_file).read_text(), scale)
    Path(output_file).write_text(text)
    return {
        "scale": scale,
        "rule": "s = (sum of four cavity volumes, candidate / root12)^(1/3); scale_settings",
        "candidate_volumes_ml": candidate,
        "root12_volumes_ml": reference,
        "per_chamber_ratio": {k: candidate[k] / reference[k] for k in CHAMBERS},
        "powers": powers,
        "output": str(output_file),
        "output_sha256": file_sha256(output_file),
    }


def periodic_circulation_settings(
    candidate_case_file,
    settings_file,
    output_file,
    basis="LV",
    similar=False,
    reference_lv_ml=None,
):
    """Circulation settings from mesh quantities only (a labeled study, settings text only).

    Rule: (1) a similarity with the factor ``sigma`` = candidate / root12 cavity volume (``basis``:
    ``LV``, ``sum`` of the four, ``split``: the systemic side from the LV and the pulmonary
    side from the RV ratio, or ``own``: the reservoirs that fill or load each ventricle from that
    ventricle's ratio, flows and resistances from the LV), at constant pressures and times:
    volumes, compliances and flows x sigma, resistances / sigma, valve reference areas x
    sigma^(2/3). (2) The total blood volume is then set so that the circulation starts in rest
    equilibrium with the candidate's own chambers: the four cavity volumes of the CT mesh plus
    the three scaled reservoirs at their initial volumes plus the systemic veins at the
    right-atrial initial pressure (``SysVenVolumeUnstr + SysVenCompli * RaPressure``);
    ``CoupledHeart`` fills the veins with whatever the total leaves. Returns the record of the
    factors and the resulting pressures.

    ``reference_lv_ml`` (basis ``LV`` only; ``--circulation-reference-lv-ml``, the overlay key
    ``circulation_reference_lv_ml``) takes the left ventricular cavity volume of the similarity
    factor from this number instead of the candidate's own: a shape study that holds the circulation
    of its parent heart. Step (2) still uses the candidate's own four cavity volumes.

    ``similar=True`` (``--circulation periodic-lv-similar``, bases ``LV`` and ``sum`` only) adds
    the two corrections that make the similarity hold for the valve dynamics as well, at the
    same pressures and times. The valve inertance ``6.28 rho / sqrt(A)`` (``circulation.py``) and
    the Borda loss ``rho / (2 A^2)`` follow from the area alone; with the areas x sigma^(2/3)
    (a geometric similarity) they scale as sigma^(-1/3) and sigma^(-4/3), but flows x sigma at the
    same time scale need inertance / sigma and Borda / sigma^2, i.e. a smaller heart's valves
    were too permissive by sigma^(2/3). Both are exact with ``BloodDensity`` x sigma^(-2/3) (the
    density enters the lumped circulation only through the valves). Second, the default launch's
    systemic venous resistance (``LAUNCH_OPTIONS``, an absolute override of the scaled
    ``SysVenResist``) is divided by sigma like every other resistance (``similar_options``)."""
    text = Path(settings_file).read_text()
    candidate = chamber_volumes_ml(candidate_case_file)
    reference = chamber_volumes_ml(REFERENCE_DATA / "prepared/mechanics/case.npz")
    if reference_lv_ml is not None and (basis != "LV" or not float(reference_lv_ml) > 0):
        raise ValueError("reference_lv_ml is a positive volume and goes with the LV basis only")
    if basis == "own":
        # volumes and compliances of the reservoirs that fill or load a ventricle follow that
        # ventricle's own cavity ratio; flows are common to both sides (a series circuit) and
        # scale with the left output, so resistances (pressure per flow) divide by that factor
        sigma_left = candidate["LV"] / reference["LV"]
        sigma_right = candidate["RV"] / reference["RV"]
    elif basis == "split":
        # systemic side (Sys*, Lav*) from the LV, pulmonary side (Pul*, Rav*) from the RV
        sigma_left = candidate["LV"] / reference["LV"]
        sigma_right = candidate["RV"] / reference["RV"]
    elif basis == "LV":
        scale_lv = candidate["LV"] if reference_lv_ml is None else float(reference_lv_ml)
        sigma_left = sigma_right = scale_lv / reference["LV"]
    else:
        sigma_left = sigma_right = sum(candidate.values()) / sum(reference.values())
    sigma = sigma_left
    if similar and basis not in ("LV", "sum"):
        raise ValueError("the valve similarity needs one factor: basis LV or sum")
    start, end = text.index("<Circ_1>"), text.index("</Circ_1>")
    values = {}
    scaled, inherited = {}, []

    def edit(match):
        tag, value = match.group(1), float(match.group(2))
        factor = sigma_right if tag.startswith(("Pul", "Rav")) else sigma_left
        if basis == "own":
            right_owned = tag.startswith(("SysVen", "Rav", "PulArt"))
            factor = sigma_right if right_owned else sigma_left
            if re.fullmatch(r"\w*(Resist|Flow)", tag):
                factor = sigma_left
        if re.fullmatch(r"\w*Resist", tag):
            new = value / factor
            scaled[tag] = {"rule": "divided by sigma", "factor": factor}
        elif re.fullmatch(r"\w*AreaRef", tag):
            new = value * factor ** (2 / 3)
            scaled[tag] = {"rule": "times sigma^(2/3)", "factor": factor}
        elif re.fullmatch(r"\w*(Compli|Volume\w*|Flow)", tag) and tag != "TotalVolume":
            new = value * factor
            scaled[tag] = {"rule": "times sigma", "factor": factor}
        else:
            values[tag] = value
            if tag != "TotalVolume":
                inherited.append(tag)
            return match.group(0)
        values[tag] = scaled[tag]["value"] = new
        return match.group(0).replace(match.group(2), repr(new), 1)

    def edit_density(match):
        if similar and match.group(1) == "BloodDensity":
            new = float(match.group(2)) * sigma ** (-2 / 3)
            values["BloodDensity"] = new
            scaled["BloodDensity"] = {"rule": "times sigma^(-2/3)", "factor": sigma, "value": new}
            return match.group(0).replace(match.group(2), repr(new), 1)
        return edit(match)

    block = re.sub(r"<(\w+)>\s*([-+0-9.eE]+)\s*</\1>", edit_density, text[start:end])
    total = (
        sum(candidate.values())
        + values["SysArtVolume"]
        + values["PulArtVolume"]
        + values["PulVenVolume"]
        + values["SysVenVolumeUnstr"]
        + values["SysVenCompli"] * values["RaPressure"]
    )
    block = re.sub(
        r"(<TotalVolume>\s*)([-+0-9.eE]+)(\s*</TotalVolume>)",
        lambda m: m.group(1) + repr(total) + m.group(3),
        block,
    )
    Path(output_file).write_text(text[:start] + block + text[end:])
    pressures = {
        "SysArt": (values["SysArtVolume"] - values["SysArtVolumeUnstr"]) / values["SysArtCompli"],
        "PulArt": (values["PulArtVolume"] - values["PulArtVolumeUnstr"]) / values["PulArtCompli"],
        "PulVen": (values["PulVenVolume"] - values["PulVenVolumeUnstr"]) / values["PulVenCompli"],
        "SysVen": (
            total
            - sum(candidate.values())
            - values["SysArtVolume"]
            - values["PulArtVolume"]
            - values["PulVenVolume"]
            - values["SysVenVolumeUnstr"]
        )
        / values["SysVenCompli"],
    }
    similarity = None
    if similar:
        similarity = {
            "blood_density": values["BloodDensity"],
            "rule": "BloodDensity x sigma^(-2/3): valve inertance / sigma and Borda / sigma^2 "
            "with the areas x sigma^(2/3)",
            "systemic_venous_resistance": similar_options(sigma)["systemic-venous-resistance"],
        }
    return {
        "rule": f"sigma = cavity volume ratio ({basis}); linear similarity; total volume from the "
        "CT chambers and the reservoirs at the initial pressures",
        "valve_dynamics_similarity": similarity,
        "sigma": sigma,
        "sigma_left_right": [sigma_left, sigma_right],
        "reference_lv_ml": None if reference_lv_ml is None else float(reference_lv_ml),
        "candidate_volumes_ml": candidate,
        "root12_volumes_ml": reference,
        "total_volume_ml": total,
        "total_volume_root12_ml": 5500.0,
        # which values follow this heart and which are the settings file's own (case 250's):
        # the scaled ones by the factor named, ``TotalVolume`` from the heart's four cavities, the
        # inherited ones (pressures, times, valve limits and rates, initial valve states, and
        # ``BloodDensity`` unless ``similar``) unchanged
        "circulation_values": {
            "scaled_with_sigma": scaled,
            "total_volume": "four cavity volumes + the scaled reservoirs at their initial "
            "volumes + the systemic veins at the right-atrial initial pressure",
            "inherited_unchanged_from_the_settings_file": inherited,
        },
        "initial_reservoir_pressures_mmhg": pressures,
        "output": str(output_file),
        "output_sha256": file_sha256(output_file),
    }


def similar_options(sigma):
    """Launch options of ``--circulation periodic-lv-similar``: the default launch's absolute
    systemic venous resistance is a resistance and follows the similarity (divided by sigma)."""
    options = dict(LAUNCH_OPTIONS)
    options["systemic-venous-resistance"] = LAUNCH_OPTIONS["systemic-venous-resistance"] / sigma
    return options


# --------------------------------------------------------------------------------------------
# run: coupled attempt through the production entry point
# --------------------------------------------------------------------------------------------


def build_argv(inputs, output, steps, device, options, checkpoint_every, settings=None):
    argv = [sys.executable, "-m", "cardioforger.cli", "simulate"]
    for flag, value in (
        ("case", inputs["case"]),
        ("electrical", inputs["electrical"]),
        ("mapping", inputs["mapping"]),
        ("feedback", inputs["feedback"]),
        ("settings", settings or inputs["settings"]),
        ("output", output),
        ("device", device),
        ("steps", steps),
        ("checkpoint-every", checkpoint_every),
    ):
        argv += ["--" + flag, str(value)]
    for key, value in options.items():
        argv += ["--" + key, str(value)]
    return argv


def launch(args):
    prepared = getattr(args, "case_layout", "case") == "prepared"
    if prepared:
        prepare_launch_directory(args.case_dir)
    output = Path(args.output).resolve() if getattr(args, "output", None) else None
    if prepared and output is not None and _receipt_path(output).exists():
        raise FileExistsError(_receipt_path(output))
    attempt = new_attempt(args.name)
    overlay_record = derived_electrical = None
    if getattr(args, "electrical_overlay", None):
        from cardioforger.components.ct_mesh import electrical_variant

        overlay_record = electrical_variant.derive(
            electrical_variant.prepared_folder(args.case_dir),
            json.loads(Path(args.electrical_overlay).read_text()),
            attempt / "electrical",
        )
        derived_electrical = overlay_record["directory"]
    inputs = case_inputs(args.case_dir, prepared_layout=prepared, electrical=derived_electrical)
    output = output or attempt / "run"
    receipt_path = _receipt_path(output) if prepared else None
    options = LAUNCH_OPTIONS  # replaced by ``similar_options`` for periodic-lv-similar
    record = {
        "schema": "ct-mesh-first-beat-run-v1",
        "stage": args.stage,
        "attempt": str(attempt),
        "case_dir": str(Path(args.case_dir).resolve()),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "steps": args.steps,
        "launch_options": dict(LAUNCH_OPTIONS),
        "circulation": args.circulation,
        "source": source_record(),
        "gpu": gpu_record(args.device),
        "inputs": input_identity(inputs),
        **({"electrical_overlay": overlay_record} if overlay_record else {}),
        "not_used_because_candidate_has_none": [
            "--passive-valves (frozen leaflet definitions fitted to the root12 mesh)",
            "--coarse-flow (root12 coarse-flow ports) and with it the shell valves and the "
            "right-valve shells (they need coarse flow and passive valves)",
            "--resume (rest/seed checkpoint; the run starts from the CT geometry at zero stress)",
            "unloaded/inflated states (case without LoadUnloadedState)",
        ]
        if not getattr(args, "valves", None)
        else [
            "root12 leaflet definitions, coarse-flow ports and ring-fit shells (the valves of "
            f"{Path(args.valves).resolve()} are generated on this case's rings)",
            "rest checkpoint (the two-step seed run starts from the CT geometry)",
        ],
    }
    valves_dir = Path(args.valves).resolve() if getattr(args, "valves", None) else None
    sac = json.loads((inputs["case"] / "case.json").read_text()).get("pericardial_sac")
    added_fluid = getattr(args, "added_pericardial_fluid_ml", None)
    if added_fluid is not None and sac is None:
        raise ValueError("Added pericardial fluid requires a prepared sealed sac case")
    if sac is not None:
        if valves_dir is None or getattr(args, "no_contact", False):
            raise ValueError("A prepared sac needs --valves and its signed contact")
        fluid_source = "prepared case" if added_fluid is None else "launch override"
        added_fluid = (
            float(sac.get("added_pericardial_fluid_ml", 0.0))
            if added_fluid is None
            else added_fluid
        )
        if not np.isfinite(added_fluid) or added_fluid < 0:
            raise ValueError("Added pericardial fluid must be finite and nonnegative")
        ramp = getattr(args, "sac_compliance_ramp", None)
        record["pericardial_sac"] = dict(
            sac,
            added_pericardial_fluid_ml=added_fluid,
            added_fluid_source=fluid_source,
            case_metadata_sha256=record["inputs"]["case.json"]["sha256"],
            **({"sac_compliance_ramp_launch_override": ramp} if ramp is not None else {}),
        )
        record["not_used_because_candidate_has_none"] = [
            "legacy epicardial pad and its seed checkpoint",
            "root12 leaflet definitions, coarse-flow ports and ring-fit shells",
        ]
    if valves_dir is not None:
        if not prepared:
            raise ValueError("--valves needs the prepared case layout")
        record["valves"] = {
            "directory": str(valves_dir),
            "receipt": json.loads((valves_dir / "ct-valves.json").read_text()),
            "case_npz_sha256_of_run": file_sha256(inputs["case"] / "case.npz"),
        }
        if (
            record["valves"]["receipt"]["case_npz_sha256"]
            != record["valves"]["case_npz_sha256_of_run"]
        ):
            raise ValueError("the valves were prepared on another mechanics case")
    settings = None
    if getattr(args, "settings_file", None):
        # a circulation study: a settings XML that differs from the case's only in ``Circ_1``
        settings = Path(args.settings_file).resolve()
        record["settings_file"] = {"path": str(settings), "sha256": file_sha256(settings)}
    elif args.circulation.startswith("periodic-"):
        settings = attempt / "settings-periodic-circulation.xml"
        similar = args.circulation == "periodic-lv-similar"
        record["circulation_rule"] = periodic_circulation_settings(
            inputs["case"] / "case.npz",
            inputs["settings"],
            settings,
            basis=PERIODIC_BASES[args.circulation],
            similar=similar,
            reference_lv_ml=getattr(args, "circulation_reference_lv_ml", None),
        )
        if similar:
            options = similar_options(record["circulation_rule"]["sigma"])
            record["launch_options"] = dict(options)
        # launch values that replace the scaled settings and are not scaled by sigma, unless
        # ``similar`` divides the systemic venous resistance by it
        record["circulation_rule"]["launch_option_overrides"] = {
            "systemic-venous-resistance": {
                "value": options["systemic-venous-resistance"],
                "replaces_settings_SysVenResist": record["circulation_rule"]["circulation_values"][
                    "scaled_with_sigma"
                ]["SysVenResist"]["value"],
                "follows_sigma": similar,
            },
            "right-valve-inertia-coefficient": {
                "value": options["right-valve-inertia-coefficient"],
                "follows_sigma": False,
            },
        }
    elif args.circulation == "scaled":
        settings = attempt / "settings-heart-scale.xml"
        record["circulation_scaling"] = scaled_settings(
            inputs["case"] / "case.npz", inputs["settings"], settings
        )
    globalization = getattr(args, "newton_globalization", "none")
    if globalization != "none":
        # geometry-safe residual backtracking (the solver's ``--newton-globalization``): an
        # infeasible predicted position falls back to the accepted one; no acceptance change.
        # Without it the launch options, record and argv of every launch are unchanged.
        options = {**options, "newton-globalization": globalization}
        record["launch_options"] = dict(options)
    if valves_dir is not None:
        from cardioforger.components.ct_mesh import valves as valve_stage

        base = settings or inputs["settings"]
        settings = attempt / "settings-valves.xml"
        record["valves"]["circulation_areas"] = valve_stage.right_valve_area_references(
            base, settings, valves_dir
        )
        record["settings_file_valves"] = {"path": str(settings), "sha256": file_sha256(settings)}
        record["owner_pending_study_settings"] = owner_pending_settings(
            record["valves"]["circulation_areas"]
        )
        print("Study setting:", record["owner_pending_study_settings"][0]["setting"])
    argv = build_argv(
        inputs,
        output,
        args.steps,
        args.device,
        options,
        args.checkpoint_every,
        settings,
    )
    if getattr(args, "resume", None) and valves_dir is not None and sac is None:
        raise ValueError("--valves starts from its own seed run; --resume cannot be combined")
    if sac is not None:
        argv = valve_argv(argv, valves_dir)
        argv += ["--added-pericardial-fluid-ml", str(added_fluid)]
        if getattr(args, "sac_compliance_ramp", None) is not None:
            argv += ["--sac-compliance-ramp", *map(str, args.sac_compliance_ramp)]
    elif valves_dir is not None:
        seed_output = output.with_name(output.name + "-seed")
        record["seed_output"] = str(seed_output)
        record["seed_argv"] = seed_argv(
            inputs, seed_output, args.device, options, settings, valves_dir
        )
        argv = valve_argv(argv, valves_dir, seed_output / "checkpoint.pt")
    if getattr(args, "aortic_lumen", False):
        argv += aortic_lumen_argv(args, inputs, valves_dir, settings, record)
    if getattr(args, "resume", None):
        # continue an earlier attempt of the same case and settings from its accepted checkpoint
        checkpoint = Path(args.resume).resolve()
        argv += ["--resume", str(checkpoint), "--resume-sha256", file_sha256(checkpoint)]
        record["resume"] = {"checkpoint": str(checkpoint), "sha256": file_sha256(checkpoint)}
    argv.append("--export-circulation")  # output only: the lumped circulation state per frame
    if getattr(args, "no_contact", False):
        argv.append("--no-contact")
        record["deviation"] = "--no-contact (the solver's experimental option): no pad contact"
    record["argv"] = argv
    if prepared:
        record["case_layout"] = (
            "prepared: --case/--mapping are launch-prepared/{mechanics,mapping}, "
            "links of the same files as case/ and ep/prepared/mapping"
        )
    write_json(attempt / "run.json", record)
    if receipt_path is not None:
        manifest = write_prepared_manifest(args.case_dir, inputs)
        record["prepared_inputs"] = {k: str(v) for k, v in inputs.items()}
        write_launch_receipt(receipt_path, record, output, manifest, "running")
        record["receipt"] = str(receipt_path)
        write_json(attempt / "run.json", record)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[3])
    environment.setdefault("OMP_NUM_THREADS", "2")
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "2")
    started = time.perf_counter()
    results = []
    if "seed_argv" in record:
        with open(attempt / "seed.log", "w") as log:
            seeded = subprocess.run(
                record["seed_argv"],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                cwd=attempt,
            )
        initialization = Path(record["seed_output"]) / "passive-valve-initialization.json"
        if initialization.is_file():
            # stage residuals, iteration counts and margins per valve, also after a refusal
            record["seed_passive_valve_initialization"] = json.loads(initialization.read_text())
        results.append(
            {
                "stage": "seed",
                "exit_code": seeded.returncode,
                "wall_s": time.perf_counter() - started,
                "log": str(attempt / "seed.log"),
                "passive_valve_initialization": str(initialization)
                if initialization.is_file()
                else None,
            }
        )
        if seeded.returncode != 0:
            record["exit_code"] = seeded.returncode
            record["wall_seconds"] = time.perf_counter() - started
            write_json(attempt / "run.json", record)
            write_launch_receipt(receipt_path, record, output, manifest, "failed", results)
            print(f"{attempt}: seed stage exit {seeded.returncode}")
            return seeded.returncode
        # the checkpoint hash is of the finished seed run
        argv[argv.index("--resume-sha256") + 1] = file_sha256(seed_output / "checkpoint.pt")
        record["argv"] = argv
        write_json(attempt / "run.json", record)
    coupled_started = time.perf_counter()
    with open(attempt / "simulate.log", "w") as log:
        process = subprocess.run(
            argv, stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=attempt
        )
    record["exit_code"] = process.returncode
    record["wall_seconds"] = time.perf_counter() - started
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(attempt / "run.json", record)
    if receipt_path is not None:
        write_launch_receipt(
            receipt_path,
            record,
            output,
            manifest,
            "complete" if process.returncode == 0 else "failed",
            [
                *results,
                {
                    "stage": "coupled",
                    "exit_code": process.returncode,
                    "wall_s": time.perf_counter() - coupled_started,
                    "log": str(attempt / "simulate.log"),
                },
            ],
        )
    print(f"{attempt}: exit {process.returncode}, {record['wall_seconds']:.1f} s")
    return process.returncode


# --------------------------------------------------------------------------------------------
# Shared in-process construction (mirrors cli._simulate for the pieces the mechanics needs)
# --------------------------------------------------------------------------------------------


def build_heart(inputs, device, settings=None, contact=True):
    """``CoupledHeart`` with the built-in ``simulate`` policy (``EXECUTION_DEFAULTS``) and the
    launch options of ``LAUNCH_OPTIONS``; no valves, no coarse flow, no EP pipeline."""
    import torch

    from cardioforger.core.case import load_case
    from cardioforger.core.simulate_defaults import (
        AUDITED_ELECTRICAL_TOLERANCE,
    )
    from cardioforger.core.simulate_defaults import (
        EXECUTION_DEFAULTS as D,
    )
    from cardioforger.coupling.coupled import CoupledHeart
    from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances
    from cardioforger.coupling.invalid_deformation import InvalidDeformationPolicy
    from cardioforger.coupling.mapping import load_ep_mapping
    from cardioforger.electrical.electrophysiology import Electrophysiology
    from cardioforger.mechanics.newmark_options import NewmarkOptions
    from cardioforger.solvers.linear_options import LinearSolveOptions
    from cardioforger.solvers.newton_options import NewtonSolveOptions

    torch.cuda.set_device(device)
    electrical = Electrophysiology.from_prepared(
        inputs["electrical"],
        device,
        cg_iterations=32,
        input_execution="reference",
        ionic_execution=D["ionic-execution"],
        diffusion_solver=D["electrical-solver"],
        purkinje_solver=D["purkinje-solver"],
        diffusion_refresh=D["electrical-fp32-refresh"],
        purkinje_iterations=32,
    )
    heart = CoupledHeart(
        load_case(inputs["case"], device),
        electrical,
        load_ep_mapping(inputs["mapping"], device),
        settings or inputs["settings"],
        contact=contact,
        contact_force_mode="balanced",
        contact_minimum_cosine=LAUNCH_OPTIONS["contact-minimum-cosine"],
        systemic_venous_resistance=LAUNCH_OPTIONS["systemic-venous-resistance"],
        right_valve_inertia_coefficient=LAUNCH_OPTIONS["right-valve-inertia-coefficient"],
        coupling_iterations=D["coupling-iterations"],
        acceptance_tolerances=AcceptanceTolerances(
            electrical_relative=AUDITED_ELECTRICAL_TOLERANCE
        ),
        fiber_stretch_backend=D["fiber-stretch-backend"],
        invalid_deformation_policy=InvalidDeformationPolicy.from_options("log", None),
    )
    mech = heart.mechanics
    mech.newmark_options = NewmarkOptions("damped")
    mech.linear_iterations = 240
    mech.newton_iterations = 4
    mech.use_cuda_graph = D["cuda-graphs"]
    mech.newton_solve_options = NewtonSolveOptions(
        initial_guess="predictor",
        globalization="none",
        force_only_residuals=D["force-only-residuals"],
        exit_when_converged=D["newton-exit-when-converged"],
    )
    mech.linear_solve_options = LinearSolveOptions(
        termination=D["linear-termination"],
        operator_backend=D["linear-operator"],
        vector_backend=D["mechanical-vector-backend"],
        preconditioner=D["preconditioner"],
        preconditioner_reuse=D["preconditioner-reuse"],
        inexact_newton=D["inexact-newton"],
        skip_converged_linear_solves=D["skip-converged-linear-solves"],
    )
    heart.enable_feedback(inputs["feedback"])
    return heart


# --------------------------------------------------------------------------------------------
# Element quality and contact statistics (post-hoc, from positions)
# --------------------------------------------------------------------------------------------


def tet_quality(position, cells, reference_sign):
    """Mean-ratio quality 12 (3 V)^(2/3) / sum(l^2) of deformed tetrahedra, signed volumes."""
    import torch

    x = position[cells]
    a, b, c = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]
    volume = (torch.linalg.cross(a, b) * c).sum(1) / 6 * reference_sign
    edges = torch.stack(
        [x[:, i] - x[:, j] for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], 1
    )
    length2 = (edges**2).sum((1, 2))
    ratio = 12 * (3 * volume.abs()) ** (2 / 3) / length2
    return torch.where(volume > 0, ratio, -ratio), volume


def reference_sign_of(case):
    import torch

    x = case.initial_position if case.initial_position is not None else case.nodes
    return torch.sign(tet_quality(x, case.cells, 1.0)[1])


def contact_statistics(contact, position, case_nodes=None):
    """Active match fraction, gap (distance to the matched slave plane) and penalty regime of the
    pad contact at ``position`` (the same geometry as ``_contact_pair_force``)."""
    import torch

    from cardioforger.mechanics.boundary import _geometry

    contact.update(position)
    active = contact.pair_active
    coords = position[contact.pair_indices]
    mx, sx = coords[:, :3], coords[:, 3:]
    mn, _ = _geometry(mx)
    sn, _ = _geometry(sx)
    gp = (mx * contact.pair_shape[..., None]).sum(1)
    dist = ((gp - sx[:, 0]) * sn).sum(1).abs()
    other = ((gp + dist[:, None] * mn - sx[:, 0]) * sn).sum(1).abs()
    mn = torch.where((other > dist)[:, None], -mn, mn)
    t = ((sx[:, 0] - gp) * sn).sum(1) / (mn * sn).sum(1)
    gap = (t.abs())[active]
    force = contact.force(position)
    transition = contact.transition_distance
    return {
        "pairs": int(active.numel()),
        "active_fraction": float(active.float().mean()),
        "gap_mm_median": float(gap.median() * 1e3) if len(gap) else None,
        "gap_mm_p95": float(torch.quantile(gap, 0.95) * 1e3) if len(gap) else None,
        "gap_mm_max": float(gap.max() * 1e3) if len(gap) else None,
        "fraction_in_penalty_regime": float((gap > transition).float().mean())
        if len(gap)
        else None,
        "force_sum_norm_N": float(torch.linalg.vector_norm(force, dim=1).sum()),
        "force_max_node_N": float(torch.linalg.vector_norm(force, dim=1).max()),
    }


# --------------------------------------------------------------------------------------------
# mechanics: in-process, no EP stepping, no activation, no circulation integration
# --------------------------------------------------------------------------------------------


def mechanics_attempt(args):
    import torch

    from cardioforger.mechanics.boundary import cavity_volumes
    from cardioforger.solvers.linear_reporting import report_work, snapshot_work

    inputs = case_inputs(args.case_dir)
    attempt = new_attempt(args.name)
    record = {
        "schema": "ct-mesh-first-beat-mechanics-v1",
        "stage": "mechanics-only",
        "case_dir": str(Path(args.case_dir).resolve()),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "steps": args.steps,
        "launch_options": dict(LAUNCH_OPTIONS),
        "source": source_record(),
        "gpu": gpu_record(args.device),
        "inputs": input_identity(inputs),
        "description": (
            "CoupledHeart.initial_state() (6 start-up solves, contact ramp, zero pressure), then "
            "Mechanics.advance with the circulation's initial chamber pressures held constant, "
            "no active tension, contact and pad on; retry on a failed acceptance = the "
            "RetryController's conservative budgets (newton 6, bicgstab 240) from the same start"
        ),
        "rows": [],
    }
    write_json(attempt / "run.json", record)
    try:
        heart = build_heart(inputs, args.device)
        case = heart.case
        sign = reference_sign_of(case)
        q0, v0 = tet_quality(case.nodes, case.cells, sign)
        record["reference_state"] = {
            "nodes": len(case.nodes),
            "cells": len(case.cells),
            "min_mean_ratio": float(q0.min()),
            "inverted_cells": int((v0 <= 0).sum()),
        }
        started = time.perf_counter()
        before = snapshot_work(heart.mechanics)
        heart.startup_retry_on_failure = True
        state = heart.initial_state()
        torch.cuda.synchronize()
        record["initial_state"] = {
            "wall_seconds": time.perf_counter() - started,
            "startup_diagnostics_relative_residual_minJ": heart.startup_diagnostics.cpu().tolist(),
            "linear_work": report_work(heart.mechanics, before),
            "last_newton_residuals": heart.mechanics.last_newton_residuals.cpu().tolist(),
            "volumes_ml": dict(
                zip(
                    CHAMBERS,
                    (cavity_volumes(state.mechanics.position, case.surfaces) * 1e6).tolist(),
                    strict=False,
                )
            ),
        }
        pressures = heart.circulation.initial_pressures_mmhg.clone()
        record["pressures_mmhg_applied"] = dict(
            zip(CHAMBERS, pressures.cpu().tolist(), strict=False)
        )
        pressure_pa = heart.circulation.pressure_pa_by_surface(pressures)
        mech = heart.mechanics
        dt = 0.001
        mechanical = state.mechanics
        reference = case.nodes if case.initial_position is None else case.initial_position
        failed = None
        for step in range(args.steps):
            heart.contact.update(mechanical.position)
            start_state = mechanical
            budgets = (4, 240)
            attempts = []
            for _ in range(2):
                mech.newton_iterations, mech.linear_iterations = budgets
                work = snapshot_work(mech)
                begin = time.perf_counter()
                candidate, diagnostics = mech.advance(
                    start_state, dt, pressure_pa, tension=None, boundary=heart.contact
                )
                values = diagnostics.cpu().tolist()
                wall = time.perf_counter() - begin
                accepted = bool(np.isfinite(values).all() and values[0] <= 1e-7 and values[1] > 0)
                attempts.append(
                    {
                        "budgets_newton_bicgstab": budgets,
                        "relative_residual": values[0],
                        "minimum_jacobian": values[1],
                        "newton_residual_norms": mech.last_newton_residuals.cpu().tolist(),
                        "linear_relative_residuals": mech.last_linear_residuals.cpu().tolist(),
                        "linear_work": report_work(mech, work),
                        "wall_seconds": wall,
                        "accepted": accepted,
                    }
                )
                if accepted:
                    break
                budgets = (6, 240)
            mech.newton_iterations, mech.linear_iterations = 4, 240
            row = {
                "time_s": (step + 1) * dt,
                "attempts": attempts,
                "volumes_ml": dict(
                    zip(
                        CHAMBERS,
                        (cavity_volumes(candidate.position, case.surfaces) * 1e6).tolist(),
                        strict=False,
                    )
                ),
                "max_displacement_mm": float(
                    torch.linalg.vector_norm(candidate.position - reference, dim=1).max() * 1e3
                ),
            }
            quality, volume = tet_quality(candidate.position, case.cells, sign)
            row["min_mean_ratio"] = float(quality.min())
            row["inverted_cells"] = int((volume <= 0).sum())
            if step % 10 == 0 or not attempts[-1]["accepted"]:
                row["contact"] = contact_statistics(heart.contact, candidate.position)
            record["rows"].append(row)
            if not attempts[-1]["accepted"]:
                failed = step
                record["failure"] = diagnose_failure(heart, start_state, candidate, sign, attempts)
                break
            mechanical = candidate
        record["status"] = "failed" if failed is not None else "completed"
        torch.save(
            {"position": mechanical.position.cpu(), "velocity": mechanical.velocity.cpu()},
            attempt / "final-state.pt",
        )
    except Exception as error:
        record["status"] = "error"
        record["error"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(attempt / "run.json", record)
    print(f"{attempt}: {record['status']}")
    return 0 if record["status"] == "completed" else 1


def diagnose_failure(heart, start_state, candidate, sign, attempts):
    """Offending cells/nodes of a failed mechanical step (labels, location, quality)."""
    import torch

    case = heart.case
    quality, volume = tet_quality(candidate.position, case.cells, sign)
    bad = torch.nonzero((volume <= 0) | (quality < 0.01)).flatten()
    labels = case.parameters[:, 10].cpu().numpy()  # material label column
    centroids = candidate.position[case.cells].mean(1)
    info = {
        "n_bad_cells": len(bad),
        "n_inverted": int((volume <= 0).sum()),
        "attempts": attempts,
        "worst": [],
    }
    order = torch.argsort(quality)[:20]
    for cell in order.tolist():
        info["worst"].append(
            {
                "cell": cell,
                "mean_ratio": float(quality[cell]),
                "centroid_mm": (centroids[cell] * 1e3).tolist(),
                "label": None if labels is None else int(labels[cell]),
            }
        )
    return info


# --------------------------------------------------------------------------------------------
# check-frame
# --------------------------------------------------------------------------------------------


def check_frame(args):
    from scipy.spatial import cKDTree

    inputs = case_inputs(args.case_dir)
    attempt = new_attempt(args.name)
    case = np.load(inputs["case"] / "case.npz")
    nodes_mm = case["nodes"] * 1e3
    triangles, ids = case["triangles"], case["surface_ids"]
    centroids = {s: nodes_mm[triangles[ids == s]].mean(1) for s in set(ids.tolist())}
    trees = {s: cKDTree(c) for s, c in centroids.items()}
    points = np.load(inputs["electrical"] / "points.npy")
    network = np.load(inputs["electrical"] / "conduction-system.npz")
    cable = network["points_mm"]
    his = cable[network["stimulus_nodes"]]
    junction = cable[network["junction_nodes"]]
    to_lv = trees[131].query(junction)[0]
    to_rv = trees[130].query(junction)[0]
    report = {
        "units": "mechanics nodes in m (x1e3 here), EP points and cable points_mm in mm",
        "mechanics_bbox_mm": [nodes_mm.min(0).tolist(), nodes_mm.max(0).tolist()],
        "ep_bbox_mm": [points.min(0).tolist(), points.max(0).tolist()],
        "cable_bbox_mm": [cable.min(0).tolist(), cable.max(0).tolist()],
        "ep_node_to_nearest_mechanics_node_mm_median_max_sample": [
            float(np.median(cKDTree(nodes_mm).query(points[::50])[0])),
            float(cKDTree(nodes_mm).query(points[::50])[0].max()),
        ],
        "cavity_centroids_mm": {
            CHAMBERS[i]: centroids[s].mean(0).tolist() for i, s in enumerate((131, 132, 130, 133))
        },
        "His_centroid_mm": his.mean(0).tolist(),
        "His_distance_to_cavity_surface_mm": {
            name: float(trees[s].query(his)[0].min())
            for name, s in (
                ("RV", 130),
                ("LV", 131),
                ("RA", 132),
                ("LA", 133),
                ("tricuspid 172", 172),
            )
        },
        "junction_to_nearest_ventricular_cavity_mm_median_p95_max": [
            float(np.median(np.minimum(to_lv, to_rv))),
            float(np.percentile(np.minimum(to_lv, to_rv), 95)),
            float(np.minimum(to_lv, to_rv).max()),
        ],
        "junction_fraction_nearer_LV": float((to_lv < to_rv).mean()),
        "contract_source_frame": next(
            (
                c
                for c in json.loads((Path(args.case_dir) / "contract.json").read_text())["checks"]
                if c["name"] == "source_frame"
            ),
            None,
        ),
    }
    write_json(attempt / "frame-check.json", report)
    if args.ep_ms > 0:
        from cardioforger.components.ct_mesh.ep_check import ep_only_activation

        view = attempt / "ep-view"
        view.mkdir()
        (view / "prepared").symlink_to(Path(args.case_dir).resolve() / "ep/prepared")
        report["ep_only"] = ep_only_activation(
            view, Path(args.case_dir).resolve(), args.device, duration_ms=args.ep_ms, log=print
        )
        write_json(attempt / "frame-check.json", report)
    print(json.dumps(report, indent=1, default=str)[:3000])
    return 0


# --------------------------------------------------------------------------------------------
# preloaded: in-process coupled run from a quasi-statically loaded start (protocol deviation)
# --------------------------------------------------------------------------------------------

ROOT12_BEAT = "cardiac/main-root12-default-beat/run"  # recorded default beat (not re-run)
CIRCULATION_INDEX = {"LV": 0, "RA": 3, "RV": 4, "LA": 7}
CIRCULATION_NAMES = [
    "LvVolume",
    "SysArtVolume",
    "SysVenVolume",
    "RaVolume",
    "RvVolume",
    "PulArtVolume",
    "PulVenVolume",
    "LaVolume",
    "SysArtFlow",
    "RavFlow",
    "PulArtFlow",
    "LavFlow",
    "SysArtValveState",
    "RavValveState",
    "PulArtValveState",
    "LavValveState",
    "StrokeVolumeDiff",
]
ACTIVATION_THRESHOLD_V = -0.02  # IV.aclt ActivationThreshold, as ep_check


def preload(heart, state0, log, hold_steps=100, stages=40, per_stage=3):
    """Quasi-static loading of the CT geometry (stress-free by the case's own definition) to the
    equilibrium under the circulation's initial pressures and the full pad contact: pressures and
    the contact penalty are raised together in ``stages`` increments (``per_stage`` 1 ms steps
    each, Newton budget 6), then held ``hold_steps`` steps; velocity and acceleration are zeroed.
    This replaces missing unloaded/inflated state files (a case with ``LoadUnloadedState``
    false); it is not part of the production launch. Returns ``(mechanical state, record)``."""
    import torch

    from cardioforger.mechanics.boundary import cavity_volumes

    mech, case = heart.mechanics, heart.case
    base = heart.circulation.initial_pressures_mmhg.clone()
    mech.newton_iterations, mech.linear_iterations = 6, 240
    state = state0.mechanics
    sign = reference_sign_of(case)
    record = {"stages": stages, "per_stage": per_stage, "hold_steps": hold_steps, "rows": []}
    schedule = [(i + 1) / stages for i in range(stages) for _ in range(per_stage)]
    schedule += [1.0] * hold_steps
    for index, fraction in enumerate(schedule):
        if heart.contact is not None:
            heart.contact.alpha = heart.contact_alpha * fraction
            heart.contact.update(state.position)
        pressure_pa = heart.circulation.pressure_pa_by_surface(base * fraction)
        new, diagnostics = mech.advance(
            state, 0.001, pressure_pa, tension=None, boundary=heart.contact
        )
        values = diagnostics.cpu().tolist()
        row = {
            "index": index,
            "fraction": fraction,
            "relative_residual": values[0],
            "min_jacobian": values[1],
            "newton_residuals": [float(v) for v in mech.last_newton_residuals.cpu()],
        }
        record["rows"].append(row)
        if not (np.isfinite(values).all() and values[0] <= 1e-7 and values[1] > 0):
            record["failed_at"] = row
            record["status"] = "failed"
            log(f"preload failed at {row}")
            mech.newton_iterations = 4
            return state, record
        state = new
        if index % 20 == 0 or index == len(schedule) - 1:
            volumes = (cavity_volumes(state.position, case.surfaces) * 1e6).tolist()
            quality, _ = tet_quality(state.position, case.cells, sign)
            row["volumes_ml"] = dict(zip(CHAMBERS, volumes, strict=False))
            row["min_mean_ratio"] = float(quality.min())
            row["max_speed_m_s"] = float(torch.linalg.vector_norm(state.velocity, dim=1).max())
            log(
                f"preload {index}/{len(schedule)} f={fraction:.3f} res={values[0]:.1e} "
                f"vol={[round(v, 1) for v in volumes]}"
            )
    mech.newton_iterations = 4
    record["status"] = "completed"
    record["final_max_speed_m_s"] = float(torch.linalg.vector_norm(state.velocity, dim=1).max())
    return (
        type(state)(
            state.position,
            torch.zeros_like(state.velocity),
            torch.zeros_like(state.acceleration),
            damping=state.damping,
        ),
        record,
    )


def preloaded_run(args):
    """Coupled run of ``args.steps`` accepted 1 ms steps by the solver's own ``CoupledHeart.step``
    (``retry_on_failure=True``, the CLI loop without its writers), from the preloaded state."""
    import dataclasses

    import torch

    from cardioforger.core.checkpoint import save_checkpoint
    from cardioforger.mechanics.boundary import cavity_volumes
    from cardioforger.solvers.linear_reporting import report_work, snapshot_work

    inputs = case_inputs(args.case_dir)
    attempt = new_attempt(args.name)
    record = {
        "schema": "ct-mesh-first-beat-preloaded-run-v1",
        "stage": args.stage,
        "protocol_deviation": (
            "start state = quasi-static loading of the stress-free CT geometry to the initial "
            "pressures and full contact (preload); production starts from unloaded/inflated state "
            "files or a rest checkpoint, which the candidate lacks"
        ),
        "case_dir": str(Path(args.case_dir).resolve()),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "steps": args.steps,
        "launch_options": dict(LAUNCH_OPTIONS),
        "circulation": args.circulation,
        "contact": not args.no_contact,
        "source": source_record(),
        "gpu": gpu_record(args.device),
        "inputs": input_identity(inputs),
        "not_used_because_candidate_has_none": [
            "passive valves, coarse flow, shell valves (0-D circulation valves only)",
            "unloaded/inflated states, rest checkpoint",
        ],
    }
    settings = None
    if args.circulation == "scaled":
        settings = attempt / "settings-heart-scale.xml"
        record["circulation_scaling"] = scaled_settings(
            inputs["case"] / "case.npz", inputs["settings"], settings
        )
    write_json(attempt / "run.json", record)
    logfile = open(attempt / "run.log", "w")  # noqa: SIM115

    def log(message):
        print(message, flush=True)
        logfile.write(message + "\n")
        logfile.flush()

    try:
        heart = build_heart(inputs, args.device, settings=settings, contact=not args.no_contact)
        if args.contact_max_distance_mm is not None:
            # diagnostic only: a ContactBoundary with a shorter match range than the solver's 8 mm
            from cardioforger.mechanics.boundary import (
                ContactBoundary,
                contact_master_surface,
            )

            heart.contact = ContactBoundary(
                heart.case.initial_position,
                contact_master_surface(heart.case),
                heart.case.surfaces[161],
                fixed=heart.case.fixed,
                force_mode="balanced",
                minimum_cosine=LAUNCH_OPTIONS["contact-minimum-cosine"],
                max_distance=args.contact_max_distance_mm * 1e-3,
            )
            record["contact_max_distance_mm_deviation"] = args.contact_max_distance_mm
        case = heart.case
        sign = reference_sign_of(case)
        state = heart.initial_state(prepare=False)
        started = time.perf_counter()
        mechanical, preload_record = preload(heart, state, log)
        record["preload"] = preload_record
        record["preload_wall_seconds"] = time.perf_counter() - started
        write_json(attempt / "run.json", record)
        if preload_record["status"] != "completed":
            record["status"] = "preload_failed"
            record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            write_json(attempt / "run.json", record)
            return 1
        state = dataclasses.replace(state, mechanics=mechanical)
        reference = case.initial_position
        material = np.load(inputs["electrical"] / "material.npy")
        first_crossing = torch.full(
            (heart.electrical.count,), float("nan"), dtype=torch.float64, device=args.device
        )
        series = {
            k: []
            for k in (
                "time_s",
                "circulation",
                "pressure_mmhg",
                "chamber_volume_ml",
                "min_mean_ratio",
                "inverted_cells",
            )
        }
        position_times, positions = [], []
        contact_rows = []
        rows_file = open(attempt / "rows.jsonl", "w")  # noqa: SIM115
        torch.cuda.synchronize()
        record["setup_complete_wall_seconds"] = time.perf_counter() - started
        for step in range(args.steps):
            before = snapshot_work(heart.mechanics)
            begin = time.perf_counter()
            try:
                new_state = heart.step(state, retry_on_failure=True)
            except Exception as error:
                record["status"] = "failed"
                record["failure"] = {
                    "step_index": step,
                    "last_accepted_time_s": state.time_s,
                    "error": f"{type(error).__name__}: {error}",
                    "interface_failures": getattr(heart, "last_step_interface_failures", None),
                    "half_step_retry": heart.half_step_report(),
                    "invalid_deformation_stop": getattr(
                        heart, "last_step_invalid_deformation_stop", None
                    ),
                    "traceback": traceback.format_exc(),
                }
                quality, volume = tet_quality(state.mechanics.position, case.cells, sign)
                record["failure"]["last_accepted_state"] = diagnose_state(
                    case, state.mechanics.position, quality, volume
                )
                try:
                    save_checkpoint(attempt / "checkpoint-last-accepted.pt", heart, state)
                except Exception as checkpoint_error:
                    record["failure"]["checkpoint_error"] = repr(checkpoint_error)
                break
            state = new_state
            torch.cuda.synchronize()
            wall = time.perf_counter() - begin
            diagnostics = heart.last_diagnostics.detach().cpu().tolist()
            volumes = (cavity_volumes(state.mechanics.position, case.surfaces) * 1e6).cpu().numpy()
            quality, volume = tet_quality(state.mechanics.position, case.cells, sign)
            invalid = getattr(heart, "last_step_invalid_deformation_cells", None)
            new = (heart.electrical.voltage > ACTIVATION_THRESHOLD_V) & torch.isnan(first_crossing)
            first_crossing = torch.where(
                new, torch.full_like(first_crossing, state.time_s), first_crossing
            )
            row = {
                "time_s": state.time_s,
                "wall_seconds": wall,
                "mechanical_relative_residual": diagnostics[0],
                "minimum_jacobian": diagnostics[1],
                "volume_mismatch_ml": diagnostics[2],
                "electrical_relative_residual": diagnostics[3],
                "maximum_tension_pa": diagnostics[4],
                "postdamping_volume_mismatch_ml": float(heart.postdamping_volume_mismatch),
                "pressure_mmhg_lv_ra_rv_la": state.pressure_mmhg.cpu().tolist(),
                "solver_retry_count": getattr(heart, "last_step_retry_count", 0),
                "linear_work": report_work(heart.mechanics, before),
                "invalid_deformation_cells": len(invalid or ()),
                "max_displacement_mm": float(
                    torch.linalg.vector_norm(state.mechanics.position - reference, dim=1).max()
                    * 1e3
                ),
                "min_mean_ratio": float(quality.min()),
                "inverted_cells": int((volume <= 0).sum()),
            }
            if row["solver_retry_count"]:
                row["attempt_strategies"] = heart.last_step_attempt_strategies
                row["attempt_diagnostics"] = heart.last_step_attempt_diagnostics
            if getattr(heart, "last_step_half_step", None):
                row["half_step_retry"] = heart.last_step_half_step
            rows_file.write(json.dumps(row) + "\n")
            rows_file.flush()
            series["time_s"].append(state.time_s)
            series["circulation"].append(state.circulation.cpu().numpy())
            series["pressure_mmhg"].append(state.pressure_mmhg.cpu().numpy())
            series["chamber_volume_ml"].append(volumes)
            series["min_mean_ratio"].append(row["min_mean_ratio"])
            series["inverted_cells"].append(row["inverted_cells"])
            if (step + 1) % 5 == 0:
                position_times.append(state.time_s)
                positions.append(state.mechanics.position.float().cpu().numpy())
            if (step + 1) % 50 == 0 and heart.contact is not None:
                matches = heart.contact.matches.clone()
                contact_rows.append(
                    {
                        "time_s": state.time_s,
                        **contact_statistics(heart.contact, state.mechanics.position),
                    }
                )
                heart.contact.matches = matches
                heart.contact.update(state.mechanics.position)
            if (step + 1) % 10 == 0:
                log(
                    f"t={state.time_s * 1e3:.0f} ms wall/step={wall:.2f}s "
                    f"p={[round(p, 1) for p in row['pressure_mmhg_lv_ra_rv_la']]} "
                    f"V={[round(float(v), 1) for v in volumes]} retries={row['solver_retry_count']}"
                )
            if (step + 1) % args.checkpoint_every == 0:
                save_checkpoint(attempt / "checkpoint.pt", heart, state)
        else:
            record["status"] = "completed"
        np.savez(
            attempt / "series.npz",
            **{k: np.asarray(v) for k, v in series.items()},
            first_crossing_s=first_crossing.cpu().numpy(),
            ep_material=material,
        )
        if positions:
            np.save(attempt / "positions-every-5ms.npy", np.stack(positions))
            np.save(attempt / "positions-times.npy", np.asarray(position_times))
        record["contact_statistics"] = contact_rows
    except Exception as error:
        record["status"] = "error"
        record["error"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(attempt / "run.json", record)
    log(f"{attempt}: {record['status']}")
    return 0 if record["status"] == "completed" else 1


def diagnose_state(case, position, quality, volume, count=20):
    """Worst cells of a state: mean ratio, label, centroid (mm), volume ratio to the reference."""
    import torch

    labels = case.parameters[:, 10].cpu().numpy()
    centroids = position[case.cells].mean(1)
    reference = torch.abs(case.volume)
    out = {
        "min_mean_ratio": float(quality.min()),
        "inverted": int((volume <= 0).sum()),
        "worst": [],
    }
    for cell in torch.argsort(quality)[:count].tolist():
        out["worst"].append(
            {
                "cell": cell,
                "label": int(labels[cell]),
                "mean_ratio": float(quality[cell]),
                "volume_ratio": float(volume[cell].abs() / reference[cell]),
                "centroid_mm": (centroids[cell] * 1e3).tolist(),
            }
        )
    return out


# --------------------------------------------------------------------------------------------
# analyze (preloaded-run format)
# --------------------------------------------------------------------------------------------


def read_run_rows(directory):
    return [json.loads(line) for line in (Path(directory) / "rows.jsonl").read_text().splitlines()]


def summarize_rows(rows):
    def col(f):
        return np.array([f(r) for r in rows], dtype=float)

    def stat(v):
        v = v[np.isfinite(v)]
        return (
            None
            if not len(v)
            else {
                "median": float(np.median(v)),
                "mean": float(v.mean()),
                "p95": float(np.percentile(v, 95)),
                "max": float(v.max()),
                "sum": float(v.sum()),
            }
        )

    work = [r.get("linear_work") or {} for r in rows]
    iterations = np.array([w.get("iterations", np.nan) for w in work], dtype=float)
    solves = np.array([w.get("solves", np.nan) for w in work], dtype=float)
    pressure = np.array([r["pressure_mmhg_lv_ra_rv_la"] for r in rows], dtype=float)
    return {
        "steps": len(rows),
        "wall_s": stat(col(lambda r: r["wall_seconds"])),
        "krylov_iterations_per_step": stat(iterations),
        "linear_solves_per_step": stat(solves),
        "mechanical_relative_residual": stat(col(lambda r: r["mechanical_relative_residual"])),
        "volume_mismatch_ml": stat(col(lambda r: r["volume_mismatch_ml"])),
        "max_displacement_mm_final": float(rows[-1]["max_displacement_mm"])
        if rows[-1].get("max_displacement_mm") is not None
        else None,
        "min_jacobian": float(col(lambda r: r["minimum_jacobian"]).min()),
        "retried_steps": int((col(lambda r: r["solver_retry_count"]) > 0).sum()),
        "half_step_retried_steps": sum(bool(r.get("half_step_retry")) for r in rows),
        "invalid_cell_steps": int((col(lambda r: r.get("invalid_deformation_cells", 0)) > 0).sum()),
        "invalid_cells_worst": int(col(lambda r: r.get("invalid_deformation_cells", 0)).max()),
        "min_mean_ratio_min": float(col(lambda r: r.get("min_mean_ratio", np.nan)).min())
        if "min_mean_ratio" in rows[0]
        else None,
        "inverted_cells_max": int(col(lambda r: r.get("inverted_cells", 0)).max()),
        "peak_pressure_mmhg": dict(zip(CHAMBERS, pressure.max(0).tolist(), strict=False)),
        "min_pressure_mmhg": dict(zip(CHAMBERS, pressure.min(0).tolist(), strict=False)),
    }


def reference_record(window_s=None):
    """Recorded root12 default beat (metrics.json rows and the beat record); not re-run."""
    from cardioforger.core.beat_record import BeatRecord

    run = artifact_directory().parents[2] / ROOT12_BEAT
    metrics = json.loads((run / "metrics.json").read_text())["steps"]
    rec = BeatRecord.open(run)
    circulation = np.asarray(rec.series("circulation"), dtype=float)
    out = {
        "rows": metrics,
        "time_s": np.asarray(rec.times, dtype=float),
        "circulation": circulation,
        "pressure_mmhg": np.asarray(rec.series("pressure_mmhg_lv_ra_rv_la"), dtype=float),
        "volume_ml": {c: circulation[:, CIRCULATION_INDEX[c]] for c in CHAMBERS},
        "activation_time_s": np.asarray(rec.activation_time_s, dtype=float),
    }
    return out


def chamber_metrics(time_s, volume, pressure):
    """Window numbers (an ejection fraction needs a complete beat: here max-min over the window)."""
    result = {}
    for index, name in enumerate(CHAMBERS):
        v, p = volume[name], pressure[:, index]
        result[name] = {
            "volume_ml_first_max_min_last": [
                float(v[0]),
                float(v.max()),
                float(v.min()),
                float(v[-1]),
            ],
            "window_ejection_fraction": float((v.max() - v.min()) / v.max()),
            "peak_pressure_mmhg": float(p.max()),
            "time_of_peak_pressure_ms": float(time_s[int(np.argmax(p))] * 1e3),
            "min_pressure_mmhg": float(p.min()),
            "time_of_max_volume_ms": float(time_s[int(np.argmax(v))] * 1e3),
            "time_of_min_volume_ms": float(time_s[int(np.argmin(v))] * 1e3),
        }
    return result


def activation_by_label(material, first_crossing_s):
    """First-crossing time (ms) of the EP nodes by material: 1-3 ventricles, 32 RA, 33 LA."""
    out = {}
    for name, ids in (("ventricles (1,2,3)", (1, 2, 3)), ("RA (32)", (32,)), ("LA (33)", (33,))):
        t = first_crossing_s[np.isin(material, ids)]
        done = t[np.isfinite(t)]
        out[name] = {"nodes": len(t), "activated": len(done)}
        if len(done):
            out[name] |= {
                "first_ms": float(done.min() * 1e3),
                "p50_ms": float(np.median(done) * 1e3),
                "p95_ms": float(np.percentile(done, 95) * 1e3),
                "last_ms": float(done.max() * 1e3),
            }
    return out


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.titleweight": "normal",
            "font.size": 9,
        }
    )
    return plt


def plot_loops(t, volume, pressure, reference, out_file, title):
    plt = _style()
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    ref_keep = None if reference is None else reference["time_s"] <= t[-1] + 1e-9
    for column, name in enumerate(CHAMBERS):
        loop, series = axes[0, column], axes[1, column]
        for source, style in (
            (("ref",), {"color": "0.75", "lw": 1.0}),
            (("cand",), {"color": "0.15", "lw": 1.2}),
        ):
            if source[0] == "ref":
                if reference is None:
                    continue
                tt, v, p = (
                    reference["time_s"][ref_keep],
                    reference["volume_ml"][name][ref_keep],
                    reference["pressure_mmhg"][ref_keep, column],
                )
            else:
                tt, v, p = t, volume[name], pressure[:, column]
            loop.plot(v, p, **style)
            loop.plot(v[:1], p[:1], "o", color=style["color"], ms=3)
        loop.set_title(f"{name}: pressure-volume")
        loop.set_xlabel("volume (ml)")
        loop.set_ylabel("pressure (mmHg)")
        twin = series.twinx()
        for source, style in (
            (("ref",), {"color": "0.75", "lw": 1.0}),
            (("cand",), {"color": "0.15", "lw": 1.2}),
        ):
            if source[0] == "ref":
                if reference is None:
                    continue
                tt, v, p = (
                    reference["time_s"][ref_keep],
                    reference["volume_ml"][name][ref_keep],
                    reference["pressure_mmhg"][ref_keep, column],
                )
            else:
                tt, v, p = t, volume[name], pressure[:, column]
            series.plot(tt * 1e3, v, **style)
            twin.plot(tt * 1e3, p, ls="--", **style)
        series.set_title(f"{name}: volume (solid), pressure (dashed)")
        series.set_xlabel("time (ms)")
        series.set_ylabel("volume (ml)")
        twin.set_ylabel("pressure (mmHg)")
        series.set_xlim(0, t[-1] * 1e3)
    fig.suptitle(title + "  (dark: candidate; light grey: root12 default beat, same clock)")
    fig.tight_layout()
    fig.savefig(out_file, dpi=130)
    plt.close(fig)


def plot_solver(rows, ref_rows, out_file, title):
    plt = _style()
    fig, axes = plt.subplots(2, 4, figsize=(15, 6))
    t = np.array([r["time_s"] for r in rows]) * 1e3
    n = len(rows)
    panels = (
        (
            "Krylov iterations per step",
            lambda r: (r.get("linear_work") or {}).get("iterations", np.nan),
            True,
        ),
        ("wall time per step (s)", lambda r: r["wall_seconds"], True),
        ("mechanical relative residual", lambda r: r["mechanical_relative_residual"], True),
        ("minimum det F", lambda r: r["minimum_jacobian"], False),
        ("pressure-volume mismatch (ml)", lambda r: r["volume_mismatch_ml"], True),
        ("max displacement from CT geometry (mm)", lambda r: r["max_displacement_mm"], False),
        ("minimum element mean ratio", lambda r: r.get("min_mean_ratio", np.nan), False),
        ("max active tension (kPa)", lambda r: r["maximum_tension_pa"] / 1e3, False),
    )
    for ax, (label, f, log) in zip(axes.ravel(), panels, strict=False):
        if ref_rows is not None and label not in ("minimum element mean ratio",):
            with contextlib.suppress(KeyError):
                ax.plot(
                    [r["time_s"] for r in ref_rows[:n]],
                    [f(r) for r in ref_rows[:n]],
                    color="0.8",
                    lw=0.8,
                )
        ax.plot(t / 1e3, [f(r) for r in rows], color="0.15", lw=0.9)
        if log:
            ax.set_yscale("log")
        ax.set_title(label)
        ax.set_xlabel("time (s)")
    fig.suptitle(title + "  (dark: candidate; light grey: root12 default beat)")
    fig.tight_layout()
    fig.savefig(out_file, dpi=130)
    plt.close(fig)


def quality_contact_summary(attempt, case_dir, device):
    import torch

    from cardioforger.core.case import load_case

    case = load_case(case_inputs(case_dir)["case"], device)
    sign = reference_sign_of(case)
    positions = np.load(attempt / "positions-every-5ms.npy")
    times = np.load(attempt / "positions-times.npy")
    out = []
    for index in range(0, len(times), 4):
        x = torch.tensor(positions[index], dtype=torch.float64, device=device)
        q, v = tet_quality(x, case.cells, sign)
        out.append(
            {
                "time_s": float(times[index]),
                "min_mean_ratio": float(q.min()),
                "p0.1_mean_ratio": float(torch.quantile(q[:: max(1, len(q) // 200000)], 0.001)),
                "inverted_cells": int((v <= 0).sum()),
            }
        )
    return out


def analyze(args):
    attempt = artifact_directory() / args.name
    document = {"attempt": str(attempt), "case_dir": str(Path(args.case_dir).resolve())}
    run = json.loads((attempt / "run.json").read_text())
    document["run_status"] = run.get("status")
    rows = read_run_rows(attempt)
    document["steps"] = summarize_rows(rows)
    reference = reference_record()
    n = len(rows)
    document["root12_recorded_same_window"] = summarize_rows(reference["rows"][:n])
    document["root12_recorded_full_beat"] = summarize_rows(reference["rows"])
    document["root12_scope"] = (
        "recorded default beat main-root12-default-beat (full stack: ring-fit shell "
        "valves, coarse flow, from the rest checkpoint; its steps run with the EP pipeline and "
        "shell overlap); not re-run"
    )
    data = np.load(attempt / "series.npz") if (attempt / "series.npz").is_file() else None
    if data is not None:
        t = data["time_s"]
        circulation = data["circulation"]
        volume = {c: circulation[:, CIRCULATION_INDEX[c]] for c in CHAMBERS}
        pressure = data["pressure_mmhg"]
        document["chambers_circulation_volume"] = chamber_metrics(t, volume, pressure)
        document["chambers_mechanical_cavity_volume"] = chamber_metrics(
            t, dict(zip(CHAMBERS, data["chamber_volume_ml"].T, strict=False)), pressure
        )
        keep = reference["time_s"] <= t[-1] + 1e-9
        document["root12_chambers_same_window"] = chamber_metrics(
            reference["time_s"][keep],
            {c: reference["volume_ml"][c][keep] for c in CHAMBERS},
            reference["pressure_mmhg"][keep],
        )
        period = args.period
        beats = int(np.ceil(t[-1] / period - 1e-9))
        if beats > 1:
            document["per_beat"] = {}
            for beat in range(beats):
                window = (t > beat * period + 1e-9) & (t <= (beat + 1) * period + 1e-9)
                document["per_beat"][f"beat {beat + 1}"] = chamber_metrics(
                    t[window] - beat * period,
                    {c: v[window] for c, v in volume.items()},
                    pressure[window],
                )
        document["circulation_first_state"] = dict(
            zip(CIRCULATION_NAMES, circulation[0].tolist(), strict=False)
        )
        document["circulation_last_state"] = dict(
            zip(CIRCULATION_NAMES, circulation[-1].tolist(), strict=False)
        )
        document["activation_ep_nodes"] = activation_by_label(
            data["ep_material"], data["first_crossing_s"]
        )
        document["root12_activation_note"] = (
            "root12 activation from its record (mechanics cells, first upstroke at 2 ms cadence): "
            "see root12_activation_cells"
        )
        ref_case = np.load(REFERENCE_DATA / "prepared/mechanics/case.npz")
        labels = ref_case["parameters"][:, 10]
        act = reference["activation_time_s"]
        document["root12_activation_cells"] = (
            {
                name: {
                    "first_ms": float(np.nanmin(act[np.isin(labels, ids)]) * 1e3),
                    "p50_ms": float(np.nanmedian(act[np.isin(labels, ids)]) * 1e3),
                    "last_ms": float(np.nanmax(act[np.isin(labels, ids)]) * 1e3),
                }
                for name, ids in (("ventricles (30,31)", (30, 31)),)
            }
            if np.isfinite(act[np.isin(labels, (30, 31))]).any()
            else None
        )
        figure = attempt / "pv-loops-and-traces.png"
        plot_loops(
            t,
            volume,
            pressure,
            reference,
            figure,
            f"{args.name}: four chambers, circulation volumes",
        )
        document["figure_pv"] = str(figure)
        document["quality_contact"] = {
            "quality": quality_contact_summary(attempt, args.case_dir, args.device)
            if (attempt / "positions-every-5ms.npy").is_file()
            else None,
            "contact": run.get("contact_statistics"),
        }
    figure = attempt / "solver-traces.png"
    plot_solver(rows, reference["rows"], figure, f"{args.name}: solver")
    document["figure_solver"] = str(figure)
    write_json(attempt / "analysis.json", document)
    print(
        json.dumps(
            {k: document[k] for k in ("steps", "chambers_circulation_volume") if k in document},
            indent=1,
        )[:4000]
    )
    return 0


# --------------------------------------------------------------------------------------------
# beats: per-beat numbers and figures of a ``run`` attempt (CLI record with --export-circulation)
# --------------------------------------------------------------------------------------------

STROKE_VOLUME_DIFF_INDEX = 16


def beat_table(time_s, circulation, pressure, rows, period=cycle.DEFAULT_CYCLE_S):
    """Per beat (windows of ``period`` from t = 0): end-diastolic (window max) and end-systolic
    (window min) volume, stroke volume, peak pressure of the four chambers, the beat's increment
    of the circulation's StrokeVolumeDiff (left minus right ejected volume), the minimum Jacobian
    and the retries of the solver rows."""
    time_s = np.asarray(time_s, float)
    out = []
    n = int(np.floor(time_s[-1] / period + 1e-9))
    for beat in range(max(n, 1)):
        low, high = beat * period, (beat + 1) * period
        inside = (time_s >= low - 1e-9) & (time_s < high - 1e-9)
        if inside.sum() < 2:
            continue
        end = np.where(inside)[0][-1]
        entry = {"beat": beat + 1, "t_end_s": float(time_s[end]), "chambers": {}}
        for name, column in CIRCULATION_INDEX.items():
            volume = circulation[inside, column]
            pressure_column = pressure[inside, CHAMBERS.index(name)]
            entry["chambers"][name] = {
                "edv_ml": float(volume.max()),
                "esv_ml": float(volume.min()),
                "stroke_ml": float(volume.max() - volume.min()),
                "volume_first_last_ml": [float(volume[0]), float(volume[-1])],
                "peak_pressure_mmhg": float(pressure_column.max()),
            }
        # the circulation's StrokeVolumeDiff integrates (systemic - pulmonary arterial outflow)
        # from t = 0; its increment over the beat is what the SteadyStateCheck (1 ml) tests
        start = np.where(inside)[0][0]
        cumulative = circulation[:, STROKE_VOLUME_DIFF_INDEX]
        entry["stroke_volume_diff_cumulative_ml"] = float(cumulative[end])
        entry["stroke_volume_diff_ml"] = float(
            cumulative[end] - (cumulative[start - 1] if start else 0.0)
        )
        step_rows = [r for r in rows if low - 1e-9 <= r["time_s"] < high - 1e-9]
        entry["min_jacobian"] = min(r["minimum_jacobian"] for r in step_rows)
        entry["retries"] = int(sum(r.get("solver_retry_count", 0) for r in step_rows))
        entry["half_step_retries"] = sum(bool(r.get("half_step_retry")) for r in step_rows)
        entry["max_residual"] = max(r["mechanical_relative_residual"] for r in step_rows)
        out.append(entry)
    return out


def analyze_run(args):
    """``beats`` command: tables and figures of a ``run`` attempt and the root12 record."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cardioforger.core.beat_record import BeatRecord

    attempt = artifact_directory() / args.name
    run = attempt / "run"
    parts = [Path(q) / "run" for q in (args.prepend or [])] + [run]  # earlier segments first
    rows, times, circ, press = [], [], [], []
    for index, part in enumerate(parts):
        part_rows = json.loads((part / "metrics.json").read_text())["steps"]
        record = BeatRecord.open(part)
        t = np.asarray(record.times, float)
        c = np.asarray(record.series("circulation"), float)
        q = np.asarray(record.series("pressure_mmhg_lv_ra_rv_la"), float)
        if index + 1 < len(parts):
            # a segment that failed ran past its last checkpoint: the next one restarts there
            following = BeatRecord.open(parts[index + 1])
            stop = float(np.asarray(following.times, float)[0]) - 1e-9
            t_keep = t < stop
            t, c, q = t[t_keep], c[t_keep], q[t_keep]
            part_rows = [r for r in part_rows if r["time_s"] < stop]
        rows += part_rows
        times.append(t)
        circ.append(c)
        press.append(q)
    time_s, circulation, pressure = (np.concatenate(x) for x in (times, circ, press))
    period = args.period
    table = beat_table(time_s, circulation, pressure, rows, period)
    reference = reference_record()
    reference_table = beat_table(
        reference["time_s"], reference["circulation"], reference["pressure_mmhg"], reference["rows"]
    )
    document = {
        "attempt": str(attempt),
        "run": json.loads((attempt / "run.json").read_text()).get("exit_code"),
        "beats": table,
        "root12_recorded_beats": reference_table,
        "steps": summarize_rows(rows),
        "ep_pipeline_counts": (rows[-1].get("ep_pipeline") or {}).get("counts"),
    }
    grey = tuple(str(g) for g in np.linspace(0.8, 0.05, max(len(table), 2)))
    figure, axes = plt.subplots(2, 3, figsize=(15, 8))
    for beat in range(len(table)):
        low, high = beat * period, (beat + 1) * period
        inside = (time_s >= low - 1e-9) & (time_s < high - 1e-9)
        colour = grey[min(beat, len(grey) - 1)]
        axes[0, 0].plot(
            circulation[inside, 0],
            pressure[inside, 0],
            color=colour,
            lw=1,
            label=f"beat {beat + 1}",
        )
        for name in CHAMBERS:
            row_axes = axes[0, 1] if name in ("LV", "RV") else axes[1, 1]
            row_axes.plot(
                time_s[inside] - low,
                circulation[inside, CIRCULATION_INDEX[name]],
                color=colour,
                lw=1,
                ls="-" if name in ("LV", "LA") else "--",
            )
        axes[0, 2].plot(time_s[inside] - low, pressure[inside, 0], color=colour, lw=1)
        axes[1, 2].plot(time_s[inside] - low, pressure[inside, 2], color=colour, lw=1)
    rt, rc, rp = reference["time_s"], reference["circulation"], reference["pressure_mmhg"]
    first = rt < cycle.DEFAULT_CYCLE_S
    axes[0, 0].plot(rc[first, 0], rp[first, 0], color="tab:blue", lw=1, label="root12 beat")
    for name in ("LV", "RV"):
        axes[0, 1].plot(rt[first], rc[first, CIRCULATION_INDEX[name]], color="tab:blue", lw=0.8)
    for name in ("LA", "RA"):
        axes[1, 1].plot(rt[first], rc[first, CIRCULATION_INDEX[name]], color="tab:blue", lw=0.8)
    axes[0, 2].plot(rt[first], rp[first, 0], color="tab:blue", lw=0.8)
    axes[1, 2].plot(rt[first], rp[first, 2], color="tab:blue", lw=0.8)
    for key, title, xl, yl in (
        ((0, 0), "LV pressure-volume", "LV volume (ml)", "LV pressure (mmHg)"),
        ((0, 1), "LV (solid), RV (dashed) volume", "time in beat (s)", "ml"),
        ((1, 1), "LA (solid), RA (dashed) volume", "time in beat (s)", "ml"),
        ((0, 2), "LV pressure", "time in beat (s)", "mmHg"),
        ((1, 2), "RV pressure", "time in beat (s)", "mmHg"),
    ):
        axes[key].set_title(title, fontweight="normal")
        axes[key].set_xlabel(xl)
        axes[key].set_ylabel(yl)
    axes[0, 0].legend(fontsize=8)
    ax = axes[1, 0]
    for name in CHAMBERS:
        ax.plot(
            [t["beat"] for t in table],
            [t["chambers"][name]["edv_ml"] for t in table],
            marker="o",
            ms=3,
            lw=1,
            color="0.3",
            ls={"LV": "-", "RV": "--", "LA": ":", "RA": "-."}[name],
            label=name,
        )
    ax.set_title("end-diastolic volume per beat", fontweight="normal")
    ax.set_xlabel("beat")
    ax.set_ylabel("ml")
    ax.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(attempt / "beats.png", dpi=110)
    document["figure"] = str(attempt / "beats.png")
    plt.close(figure)
    trend, panels = plt.subplots(2, 3, figsize=(15, 7))
    numbers = [e["beat"] for e in table]
    styles = {"LV": "-", "RV": "--", "LA": ":", "RA": "-."}
    plotted = (
        ("edv_ml", "end-diastolic volume (ml)"),
        ("esv_ml", "end-systolic volume (ml)"),
        ("stroke_ml", "stroke volume (ml)"),
        ("peak_pressure_mmhg", "peak pressure (mmHg)"),
        ("ratio", "dSVD per beat (ml) against the 1 ml check"),
    )
    for ax, (key, title) in zip(panels.ravel()[:5], plotted, strict=True):
        if key == "ratio":
            ax.plot(
                numbers,
                [e["stroke_volume_diff_ml"] for e in table],
                color="0.2",
                marker="o",
                ms=3,
                lw=1,
            )
            ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
        else:
            for name in CHAMBERS:
                ax.plot(
                    numbers,
                    [e["chambers"][name][key] for e in table],
                    color="0.3",
                    ls=styles[name],
                    lw=1,
                    label=name,
                )
        ax.set_title(title, fontweight="normal")
        ax.set_xlabel("beat")
    panels[0, 0].legend(fontsize=8)
    panels[1, 2].plot(numbers, [e["min_jacobian"] for e in table], color="0.3", lw=1)
    panels[1, 2].set_title("minimum Jacobian", fontweight="normal")
    panels[1, 2].set_xlabel("beat")
    trend.tight_layout()
    trend.savefig(attempt / "beats-trend.png", dpi=110)
    document["figure_trend"] = str(attempt / "beats-trend.png")
    write_json(attempt / "beats.json", document)
    for entry in table:
        print(
            entry["beat"],
            {k: round(v["edv_ml"], 1) for k, v in entry["chambers"].items()},
            {k: round(v["stroke_ml"], 1) for k, v in entry["chambers"].items()},
            "dSVD",
            round(entry["stroke_volume_diff_ml"], 2),
            "minJ",
            round(entry["min_jacobian"], 3),
            "retries",
            entry["retries"],
            "half-step retries",
            entry["half_step_retries"],
        )
    return 0


# --------------------------------------------------------------------------------------------
# activation: AV timing and ventricular activation of a coupled record
# --------------------------------------------------------------------------------------------

ROOT12_NATIVE_TIMING = {  # ``ep_check.ep_only_activation`` reference (EP alone, candidate 4)
    "AH_ms": 80.71,
    "HV_ms": 36.19,
    "RV_minus_LV_onset_ms": 4.86,
    "total_ventricular_activation_ms": 76.26,
}


def activation_report(run, case_file, period=cycle.DEFAULT_CYCLE_S):
    """Landmarks of the first beat of a coupled record ``run`` (a ``simulate`` output directory):
    the AV node model's first sensed atrial input and His pulse (``av_node`` of the step rows), and
    the first upstroke of every ventricular cell (``activation_time_s``, 2 ms cadence). AH is the
    AV model's delay (pulse minus input), HV the His pulse to the first ventricular upstroke,
    total activation first to last ventricular cell, LV/RV by the nearer cavity surface
    (131/130)."""
    from scipy.spatial import cKDTree

    from cardioforger.core.beat_record import BeatRecord

    run = Path(run)
    rows = json.loads((run / "metrics.json").read_text())["steps"]
    first = next(
        r["av_node"] for r in rows if r.get("av_node", {}).get("pulse_start_s") is not None
    )
    with np.load(case_file) as data:
        labels = data["parameters"][:, 10].round().astype(int)
        cells = data["cells"]
        nodes = data["initial_position"]
        triangles, ids = data["triangles"], data["surface_ids"]
    activation = np.asarray(BeatRecord.open(run).activation_time_s, float)
    activation = np.where(activation < period, activation, np.nan)
    ventricular = np.isin(labels, (30, 31)) & np.isfinite(activation)
    centroid = nodes[cells].mean(1)
    lv_tree = cKDTree(nodes[np.unique(triangles[ids == 131])])
    rv_tree = cKDTree(nodes[np.unique(triangles[ids == 130])])
    is_lv = lv_tree.query(centroid)[0] <= rv_tree.query(centroid)[0]

    def span(mask):
        t = activation[mask & ventricular] * 1e3
        return (
            None
            if not len(t)
            else {
                "cells": len(t),
                "first_ms": float(t.min()),
                "p50_ms": float(np.median(t)),
                "last_ms": float(t.max()),
            }
        )

    ventricles, lv, rv = span(np.ones_like(is_lv)), span(is_lv), span(~is_lv)
    atrial = np.isin(labels, (32, 33)) & np.isfinite(activation)
    report = {
        "av_sensor_first_input_ms": float(first["last_input_s"] * 1e3),
        "his_pulse_ms": float(first["pulse_start_s"] * 1e3),
        "AH_ms": float((first["pulse_start_s"] - first["last_input_s"]) * 1e3),
        "atrial_first_upstroke_ms": float(activation[atrial].min() * 1e3),
        "ventricles": ventricles,
        "LV": lv,
        "RV": rv,
        "ventricular_cells_activated_of": [
            int(ventricular.sum()),
            int(np.isin(labels, (30, 31)).sum()),
        ],
        "time_resolution_ms": 2.0,
    }
    if ventricles:
        report["HV_ms"] = ventricles["first_ms"] - report["his_pulse_ms"]
        report["total_ventricular_activation_ms"] = ventricles["last_ms"] - ventricles["first_ms"]
    if lv and rv:
        report["RV_minus_LV_onset_ms"] = rv["first_ms"] - lv["first_ms"]
    return report


def analyze_activation(args):
    """``activation`` command: the same landmarks for a ``run`` attempt and for the recorded root12
    beat (coupled record, same function), beside the EP-only native root12 numbers."""
    attempt = artifact_directory() / args.name
    inputs = case_inputs(args.case_dir)
    document = {
        "attempt": str(attempt),
        "candidate": activation_report(attempt / "run", inputs["case"] / "case.npz", args.period),
        "root12_recorded_beat": activation_report(
            artifact_directory().parents[2] / ROOT12_BEAT,
            REFERENCE_DATA / "prepared/mechanics/case.npz",
        ),
        "root12_native_ep_only": ROOT12_NATIVE_TIMING,
    }
    write_json(attempt / "activation.json", document)
    for key in ("candidate", "root12_recorded_beat"):
        r = document[key]
        print(
            key,
            {
                k: (round(v, 1) if isinstance(v, float) else v)
                for k, v in r.items()
                if k.endswith("_ms")
            },
        )
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check-frame", "mechanics", "run", "preloaded", "analyze", "beats", "activation"):
        sub = commands.add_parser(name)
        sub.add_argument("case_dir", type=Path, help="pipeline case directory (e.g. .../case1)")
        sub.add_argument("--name", required=True, help="fresh attempt directory name")
        sub.add_argument("--device", default="cuda:0")
        sub.add_argument("--root", type=Path, default=None, help="attempt directory root")
        if name == "check-frame":
            sub.add_argument("--ep-ms", type=float, default=0.0)
        if name == "mechanics":
            sub.add_argument("--steps", type=int, default=100)
        if name == "preloaded":
            sub.add_argument(
                "--contact-max-distance-mm",
                type=float,
                default=None,
                help="diagnostic deviation: contact match range (solver default 8 mm)",
            )
        if name in ("run", "preloaded"):
            sub.add_argument(
                "--no-contact",
                action="store_true",
                help="the solver's --no-contact (no pad contact boundary)",
            )
            sub.add_argument("--steps", type=int, required=True)
            sub.add_argument("--stage", default="coupled")
            if name == "run":
                sub.add_argument(
                    "--case-layout",
                    choices=("prepared", "case"),
                    default="prepared",
                    help="prepared: --case launch-prepared/mechanics, --mapping "
                    "launch-prepared/mapping and a receipt for the saved-run viewer; "
                    "case: --case <dir>/case, no receipt",
                )
                sub.add_argument(
                    "--output",
                    type=Path,
                    default=None,
                    help="run directory (default: <attempt>/run); the receipt is its sibling",
                )
            sub.add_argument(
                "--circulation",
                choices=(
                    "unmodified",
                    "scaled",
                    "periodic-lv",
                    "periodic-lv-similar",
                    "periodic-sum",
                    "periodic-split",
                    "periodic-own",
                ),
                default="unmodified",
            )
            sub.add_argument(
                "--circulation-reference-lv-ml",
                type=float,
                default=None,
                help="periodic-lv only: the left ventricular cavity volume (mL) the similarity "
                "factor of the circulation is taken from, instead of the case's own (a shape study "
                "that holds the circulation of its parent heart)",
            )
            sub.add_argument("--checkpoint-every", type=int, default=200)
            sub.add_argument("--settings-file", type=Path, default=None, help="circulation study")
            sub.add_argument("--resume", type=Path, default=None, help="saved checkpoint.pt")
            if name == "run":
                sub.add_argument(
                    "--newton-globalization",
                    choices=("none", "backtracking"),
                    default="none",
                    help="the solver's geometry-safe residual backtracking (default none)",
                )
                sub.add_argument(
                    "--valves",
                    type=Path,
                    default=None,
                    help="valve preparation of this case (ct_mesh.valves prepare): runs a seed "
                    "stage and the coupled stage with passive valves, coarse flow and shell valves",
                )
                sub.add_argument(
                    "--aortic-lumen",
                    action="store_true",
                    help="couple the aortic lumen: needs "
                    "--valves and a case stiffened by ct_mesh.aortic_wall; the wall compliance "
                    "is the one recorded with that case, the reference pressure the "
                    "circulation's",
                )
                sub.add_argument(
                    "--electrical-overlay",
                    type=Path,
                    default=None,
                    help="an electrical overlay (conduction block, ventricular foci; "
                    "electrical_variant): the run takes a derived copy of the case's "
                    "electrical-main instead of the case's own; the overlay and the copy's "
                    "hashes are in the record",
                )
                sub.add_argument(
                    "--aortic-uniform",
                    action="store_true",
                    help="with --aortic-lumen: the uniform-pressure lumen even when the case has "
                    "segment geometry (aortic-wave.npz beside the stiffened case)",
                )
                sub.add_argument(
                    "--added-pericardial-fluid-ml",
                    type=float,
                    help="Additional sealed fluid on the same prepared baseline sac",
                )
                sub.add_argument(
                    "--sac-compliance-ramp",
                    type=float,
                    nargs="+",
                    metavar="START_FRACTION DURATION_S [CONTACT_START_FRACTION]",
                    help="soft start of the prepared sac",
                )
        if name == "analyze":
            sub.add_argument("--reference", type=Path, default=None)
        if name in ("analyze", "beats", "activation"):
            sub.add_argument(
                "--period",
                type=float,
                default=cycle.DEFAULT_CYCLE_S,
                help="the candidate's cycle length (the root12 reference keeps its own 0.8 s)",
            )
        if name == "beats":
            sub.add_argument(
                "--prepend", type=Path, nargs="*", help="earlier attempts of a resumed run"
            )
    args = parser.parse_args(argv)
    global OUTPUT_ROOT
    OUTPUT_ROOT = args.root
    if args.command == "check-frame":
        return check_frame(args)
    if args.command == "mechanics":
        return mechanics_attempt(args)
    if args.command == "run":
        return launch(args)
    if args.command == "preloaded":
        return preloaded_run(args)
    if args.command == "beats":
        return analyze_run(args)
    if args.command == "activation":
        return analyze_activation(args)
    return analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
