"""Pair acquired B-mode with a synchronized native tissue-class diagnostic.

Class sections use the canonical raster and scene at the B-mode geometry clock.
They are model diagnostics, without acoustic blur or elevation integration.
"""

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cardioforger.diagnostics.imaging_videos import encode, to_uint8
from cardioforger.imaging.frames import beat_frame_to_imaging
from cardioforger.imaging.inputs import load_inputs
from cardioforger.imaging.materials import (
    MaterialSet,
    load_acoustic_materials,
    load_role_assignment,
)
from cardioforger.imaging.parts import part_ids
from cardioforger.imaging.publication import require_scanner_result
from cardioforger.imaging.scene.layer import load_scene
from cardioforger.imaging.scene.shell_leaflets import (
    PARTS as SHELL_PARTS,
)
from cardioforger.imaging.scene.shell_leaflets import (
    AcceptedShellLayer,
    append_shell_scene,
)
from cardioforger.imaging.us.ground_truth import cartesian_geometry
from cardioforger.imaging.us.motion import saved_state_plan
from cardioforger.imaging.us.protocol import USProbe, USProtocol
from cardioforger.imaging.volume import VoxelGrid, rasterize_grid

PALETTE = {
    "background": "#10141b",
    "myocardium": "#b63c52",
    "atrial myocardium": "#df7792",
    "blood": "#2165b4",
    "valve": "#ffd34d",
    "papillary muscle": "#d1713f",
    "chordae": "#f5ec9a",
    "closure_unknown": "#18b6b6",
    "vessel stub wall (proxy)": "#c9672f",
    "vessel_wall": "#d78036",
    "connective": "#8b63bc",
    "fibrous curtain": "#ad83cf",
    "fat": "#efc27b",
    "serous_fluid": "#9edbe7",
    "pericardial_surface": "#e4e6ee",
    "skin": "#cfa68e",
    "muscle": "#9b6c62",
    "lung": "#53637f",
    "air": "#05090e",
    "bone": "#f4e5bc",
    "rib": "#e8d9a8",
    "liver": "#a8643c",
    "gut (stomach, bowel, esophagus)": "#7f9b4a",
    "spinal canal / cord": "#c9c9e0",
    "other organ": "#8b7d75",
    "body fluid": "#7fb4c4",
    "soft_tissue": "#b0a79f",
    "mechanics surround (v1 proxy)": "#3b4252",
    "unknown": "#e42bd1",
}
"""Class colours by display label (the legend shows the label, underscores as spaces).

``unknown`` is a failure signal only: a part whose role has no entry in ``ROLE_LABELS``.
The names and colours of the chest classes (bone, rib, liver, gut, spinal canal / cord,
other organ) are those of the same-plane MR and CT class maps."""

# Acoustic/material role of a part -> display label. Every role that can occur in a scene of
# the registered default models has an entry (tests/test_imaging_class_video.py); the v1
# native stub proxies (labels 38 and 39) keep their blood-passage / lateral-wall distinction.
ROLE_LABELS = {
    "myocardium": "myocardium",
    "blood": "blood",
    "valve": "valve",
    "fat": "fat",
    "chest_adipose": "fat",
    "muscle": "muscle",
    "skin": "skin",
    "vessel_wall": "vessel_wall",
    "connective": "connective",
    "lung": "lung",
    "air": "air",
    "pericardial_surface": "pericardial_surface",
    "serous_fluid": "serous_fluid",
    "fluid": "body fluid",
    "soft_tissue": "soft_tissue",
    "closure_unknown": "closure_unknown",
    "vessel_unknown": "vessel stub wall (proxy)",
    "surround_unknown": "mechanics surround (v1 proxy)",
    "rib": "rib",
    "bone": "bone",
    "bone_effective": "bone",
    "bone_cortex": "bone",
    "bone_marrow": "bone",
    # roles of the chest interior overlay (anatomy_materials_chest_interior.json)
    "marrow_water_rich": "bone",
    "marrow_fatty": "bone",
    "costal_cartilage": "connective",
    **{f"lung_density_{k}": "lung" for k in range(8)},
    "us_water": "bone",  # bone replaced by water in the US acoustic policy: the class is bone
    "liver": "liver",
    "gut_wall": "gut (stomach, bowel, esophagus)",
    "csf": "spinal canal / cord",
    "cord": "spinal canal / cord",
    "spleen": "other organ",
    "kidney_cortex": "other organ",
    "kidney_medulla": "other organ",
    "kidney_effective": "other organ",
    "pancreas": "other organ",
    "adrenal": "other organ",
    "breast": "other organ",
}


class _ClassShellSource:
    """Explicit linear reference geometry; preserve the scanner's exact default."""

    def __init__(self, source, thickness_add_m=0.0, thickness_scale=1.0):
        if (
            isinstance(thickness_add_m, bool)
            or not isinstance(thickness_add_m, int | float)
            or not np.isfinite(thickness_add_m)
            or thickness_add_m < 0
        ):
            raise ValueError("Valve display thickness addition must be finite and nonnegative")
        if (
            isinstance(thickness_scale, bool)
            or not isinstance(thickness_scale, int | float)
            or not np.isfinite(thickness_scale)
            or thickness_scale <= 0
        ):
            raise ValueError("Valve display thickness scale must be finite and positive")
        self.source = source
        self.thickness_add_m = thickness_add_m
        self.thickness_scale = thickness_scale

    def __getattr__(self, name):
        return getattr(self.source, name)

    def sample(self, time_s, positions_m, *, policy="exact", source_frame=None):
        surfaces = self.source.sample(
            time_s, positions_m, policy="linear", source_frame=source_frame
        )
        if not self.thickness_add_m and self.thickness_scale == 1:
            return surfaces
        return tuple(
            dataclasses.replace(
                surface,
                triangle_thickness_m=(
                    np.asarray(surface.triangle_thickness_m) * self.thickness_scale
                    + self.thickness_add_m
                ),
            )
            for surface in surfaces
        )


def class_label(pid, roles, names=None):
    """Display label (a ``PALETTE`` key) of canonical part ID ``pid``; ``unknown`` if unmapped."""
    if names is None:
        names = {value: key for key, value in part_ids().items()}
    pid = int(pid)
    part_name = names.get(pid, "")
    part = roles.parts.get(part_name)
    if pid == 0:
        return "background"
    if pid in (60, 61) and part is not None and part.role == "us_water":
        return "background"
    if pid in (32, 33):
        return "atrial myocardium"
    if pid == 42:
        return "fibrous curtain"
    if part_name in SHELL_PARTS.values():
        return "valve"
    if part_name == "scene:papillary_muscle":
        return "papillary muscle"
    if part_name == "scene:chordae":
        return "chordae"
    label = ROLE_LABELS.get(part.role) if part is not None else None
    if label == "bone" and part_name.split(":")[-1].startswith("Rib"):
        label = "rib"
    return label if label in PALETTE else "unknown"


def colour_classes(ids, roles, sector):
    """Color cached canonical class IDs with the same palette as live sections."""
    names = {value: key for key, value in part_ids().items()}
    seen = set()
    rgb = np.zeros((*ids.shape, 3), dtype=np.uint8)
    for pid in np.unique(ids):
        label = class_label(pid, roles, names)
        rgb[ids == pid] = tuple(bytes.fromhex(PALETTE[label][1:]))
        if np.any((ids == pid) & sector):
            seen.add(label)
    rgb[~sector] = tuple(bytes.fromhex(PALETTE["background"][1:]))
    return rgb, seen


def unmapped_parts(ids, roles, sector):
    """``{part name: voxels}`` of the visible parts the palette draws as ``unknown``."""
    names = {value: key for key, value in part_ids().items()}
    return {
        names.get(int(pid), str(int(pid))): int(((ids == pid) & sector).sum())
        for pid in np.unique(ids[sector])
        if class_label(pid, roles, names) == "unknown"
    }


def compose(
    echo,
    echo_times,
    classes_rgb,
    class_times,
    *,
    view,
    legend,
    class_title="Model tissue classes (diagnostic)",
):
    """One encoded frame owns both panels; reject offsets or dropped references."""
    echo, classes_rgb = np.asarray(echo), np.asarray(classes_rgb)
    if echo.ndim != 3 or classes_rgb.shape != (*echo.shape, 3):
        raise ValueError("Echo and class frames must have identical count and geometry")
    echo_times, class_times = np.asarray(echo_times), np.asarray(class_times)
    if (
        echo_times.shape != (len(echo),)
        or class_times.shape != echo_times.shape
        or not np.isfinite(echo_times).all()
        or not np.isfinite(class_times).all()
        or not np.allclose(echo_times, class_times, atol=1e-10, rtol=0)
    ):
        raise ValueError("Echo and class clocks must match for every frame")
    if echo.dtype != np.uint8 or classes_rgb.dtype != np.uint8:
        raise ValueError("Composition requires uint8 panels")
    height, width = echo.shape[1:]
    font = ImageFont.load_default(size=14)
    texts = [label.replace("_", " ") for label in legend]
    # Four columns when every label fits one; fewer for long plain-word class names.
    need = max((font.getlength(text) for text in texts), default=0) + 24
    columns = max(1, min(4, int(width * 2 // need))) if texts else 4
    rows = (len(legend) + columns - 1) // columns
    result = []
    for i, time in enumerate(echo_times):
        canvas = Image.new("RGB", (width * 2, height + 52 + rows * 20), "#10141b")
        canvas.paste(Image.fromarray(echo[i]).convert("RGB"), (0, 38))
        canvas.paste(Image.fromarray(classes_rgb[i]), (width, 38))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), f"{view} B-mode   t={time:.6f} s", fill="white", font=font)
        draw.text((width + 8, 8), class_title, fill="white", font=font)
        for j, label in enumerate(legend):
            x = (j % columns) * (width * 2 // columns) + 8
            y = height + 44 + (j // columns) * 20
            draw.rectangle((x, y, x + 11, y + 11), fill=PALETTE[label])
            draw.text((x + 16, y - 2), texts[j], fill="white", font=font)
        result.append(np.asarray(canvas))
    return np.stack(result)


def snapshot_reference_time(metadata):
    """Read native/fast scanner clocks, rejecting absent or conflicting policies."""
    frames = metadata.get("frames", {})
    policies = [
        value
        for value in (
            metadata.get("execution", {}).get("bmode_source_time_policy"),
            frames.get("source_time_policy"),
        )
        if value is not None
    ]
    if not policies or any(value != "frame_snapshot" for value in policies):
        raise ValueError("A single class section requires frame_snapshot B-mode geometry")
    geometry = np.asarray(frames.get("source_geometry_times_s", []), dtype=float)
    if (
        geometry.ndim != 2
        or not geometry.size
        or not np.isfinite(geometry).all()
        or np.max(np.ptp(geometry, axis=1)) > 1e-10
    ):
        raise ValueError("Class geometry requires one declared source clock per B-mode frame")
    reference = float(frames.get("reference_frame_time_s", geometry[0, 0]))
    if not np.isfinite(reference):
        raise ValueError("Class reference clock must be finite")
    return reference


STUB_PARTS = ("38", "39", "lumen:38", "lumen:39")
"""Native venous-stub parts (labels 38 and 39 and their lumen proxies). A layered model v2 leaves
them out (``NativeExclusion``); the v1 model keeps them as blood passages and a lateral wall."""


def stub_voxels(ids, sector):
    """``{part name: voxels}`` of the native-stub parts visible in the class section."""
    wanted = {part_ids()[name]: name for name in STUB_PARTS}
    return {
        wanted[int(pid)]: int(((ids == pid) & sector).sum())
        for pid in np.unique(ids[sector])
        if int(pid) in wanted
    }


def native_stubs_excluded(scene_config_path):
    """Whether the anatomy layer of the scene is a layered model v2 that leaves the stubs out."""
    config = json.loads(Path(scene_config_path).read_text())
    for layer in config.get("layers", []):
        spec = layer.get("spec") if layer.get("layer") == "anatomy" else None
        if isinstance(spec, dict) and spec.get("model"):
            document = json.loads(Path(spec["model"]).read_text())
            return bool(document.get("native", {}).get("excluded"))
    return False


def warn_stubs(root, job_id, stubs, *, record=True):
    """Named warning: native-stub voxels in the scene of a model that declares them excluded."""
    stubs = {name: count for name, count in stubs.items() if count}
    if not stubs:
        return []
    warning = {
        "name": "native_stub_voxels_in_layered_scene",
        "job": job_id,
        "parts": stubs,
        "message": (
            f"{job_id}: the layered model excludes the native venous stubs (labels 38 and 39) "
            "but the scanner's native raster still draws them; the panel shows what the "
            "renderer sees (stub wall as 'vessel stub wall (proxy)', passage blood as "
            "blood)"
        ),
    }
    return [_record_warning(root, warning, record)]


def _record_warning(root, warning, record=True):
    print(f"WARNING {warning['name']}: {warning['message']}", file=sys.stderr)
    generation = Path(root).parent.parent / "generation.json"
    if record and generation.exists():
        document = json.loads(generation.read_text())
        known = document.setdefault("warnings", [])
        if warning not in known:
            known.append(warning)
            generation.write_text(json.dumps(document, indent=2) + "\n")
    return warning


def warn_unmapped(root, job_id, unmapped, *, record=True):
    """Named warning for parts the panel draws as ``unknown``: printed, returned for the panel
    report and appended to the ``generation.json`` of a ``generate-us-view`` output folder (the
    run directory is ``<output>/<view>/scanner``) when one exists. Never silent."""
    if not unmapped:
        return []
    warning = {
        "name": "class_panel_unmapped_class",
        "job": job_id,
        "parts": unmapped,
        "message": (
            f"{job_id}: the tissue-class panel draws {sorted(unmapped)} as 'unknown' (no palette "
            "entry for the role of the part); add the role to ROLE_LABELS"
        ),
    }
    return [_record_warning(root, warning, record)]


def section_grid(protocol, probe):
    """``(grid, sector)``: the one-voxel-thick oriented grid of the B-mode image plane of
    ``probe`` (one voxel per pixel, ``grid.shape = (width, 1, height)``) and the valid-sector mask
    ``(height, width)``."""
    x, z, _world, sector = cartesian_geometry(protocol, probe)
    spacing = (x[-1] - x[0]) / (len(x) - 1)
    if np.max(abs(z - z[0] - np.arange(len(z)) * spacing)) > 2e-8:
        raise ValueError("Class video currently requires equal Cartesian x/depth spacing")
    rotation = probe.rotation().T
    origin = np.asarray(probe.origin_m) + rotation @ np.array(
        [x[0] - spacing / 2, -spacing / 2, z[0] - spacing / 2]
    )
    return VoxelGrid(
        tuple(origin), spacing, (len(x), 1, len(z)), tuple(map(tuple, rotation))
    ), sector


def render(
    run_directory,
    job_id,
    output,
    *,
    device="cuda:0",
    valve_thickness_add_m=0.0,
    valve_thickness_scale=1.0,
):
    """Use immutable scanner metadata and its exact source/component snapshots."""
    root, output = Path(run_directory), Path(output)
    folder = require_scanner_result(root, job_id)
    metadata = json.loads((folder / "metadata.json").read_text())
    reference_time = snapshot_reference_time(metadata)
    protocol = USProtocol.from_dict(metadata["protocol"])
    probe = USProbe(**metadata["probe"]["pose"])
    source = json.loads((root / "imaging-run.json").read_text())["source"]
    resolved = json.loads((root / "settings.resolved.json").read_text())
    role_path = root / "components" / (resolved["roles"] + ".json")
    roles = load_role_assignment(role_path)
    case, record, parts = load_inputs(source["run"], source["case"], roles, device)
    scene = load_scene(metadata["scene_config_path"], parts, case.nodes)
    times = np.asarray(record.times)
    anchor_index = int(np.argmin(abs(times - reference_time)))
    anchor = beat_frame_to_imaging(record, anchor_index, parts.node_count, parts.mesh_identity)
    scene = append_shell_scene(
        scene,
        SimpleNamespace(
            run=source["run"], case=source["case"], beat_record=record, roles=role_path
        ),
        anchor,
        device,
        parts=parts,
    )
    from cardioforger.imaging.anatomy_properties import bind_anatomy_properties

    material_path = (
        root / "components" / (metadata["config_hashes"]["acoustic_materials_sha256"] + ".json")
    )
    bound = bind_anatomy_properties(
        MaterialSet(roles, load_acoustic_materials(material_path)), scene
    )
    roles = bound.assignment
    if roles.sha256 != metadata["config_hashes"]["role_assignment_sha256"]:
        raise ValueError("Diagnostic anatomical role binding differs from scanner")
    for layer in scene.layers:
        if isinstance(layer, AcceptedShellLayer):
            layer.source = _ClassShellSource(
                layer.source, valve_thickness_add_m, valve_thickness_scale
            )
    with np.load(folder / "bmode.npz") as data:
        echoes = to_uint8(data["frames"], 0, 1)
        echo_times = data["frame_times_s"]
    geometry = np.asarray(metadata["frames"]["source_geometry_times_s"])
    if geometry.shape[0] != len(echoes) or np.max(np.ptp(geometry, axis=1)) > 1e-10:
        raise ValueError("Class geometry requires one declared source clock per B-mode frame")
    geometry_times = geometry[:, 0]
    lower, upper, weight = saved_state_plan(geometry_times, times, 0)
    grid, sector = section_grid(protocol, probe)
    labels, brackets = [], []
    cache = {}
    for q, left, right, alpha in zip(geometry_times, lower, upper, weight, strict=True):
        cache = {i: frame for i, frame in cache.items() if i in (left, right)}
        for i in (left, right):
            if i not in cache:
                cache[i] = beat_frame_to_imaging(
                    record, int(i), parts.node_count, parts.mesh_identity
                )
        frame = cache[left]
        if left != right:
            positions = frame.positions_m * (1 - alpha) + cache[right].positions_m * alpha
            identity = hashlib.sha256(
                f"{frame.source_identity}:{cache[right].source_identity}:{alpha:.17g}".encode()
            ).hexdigest()
            frame = dataclasses.replace(
                frame, positions_m=positions, time_s=float(q), source_identity=identity
            )
        raw = rasterize_grid(frame, scene.native_parts(parts), grid, device)
        painted, _counts = scene.paint(raw.part_id, grid, frame)
        ids = painted[:, 0, :].T.cpu().numpy()
        labels.append(ids)
        brackets.append(
            {"time_s": float(q), "left_s": times[left], "right_s": times[right], "weight": alpha}
        )
    return _write_panel(
        root,
        job_id,
        output,
        metadata,
        protocol,
        roles,
        echoes,
        echo_times,
        np.stack(labels),
        geometry_times,
        sector,
        brackets,
        valve_thickness_add_m,
        valve_thickness_scale,
    )


def _write_panel(
    root,
    job_id,
    output,
    metadata,
    protocol,
    roles,
    echoes,
    echo_times,
    labels,
    geometry_times,
    sector,
    brackets,
    valve_thickness_add_m,
    valve_thickness_scale,
    *,
    recoloured_from=None,
):
    """Color the class IDs, compose the paired movie and write the report; shared by the live
    render and the replay of cached class IDs."""
    coloured, seen, unmapped = [], set(), {}
    for ids in labels:
        rgb, visible = colour_classes(ids, roles, sector)
        coloured.append(rgb)
        seen.update(visible)
        for name, count in unmapped_parts(ids, roles, sector).items():
            unmapped[name] = max(unmapped.get(name, 0), count)
    stubs = {}
    if native_stubs_excluded(metadata["scene_config_path"]):
        for ids in labels:
            for name, count in stub_voxels(ids, sector).items():
                stubs[name] = max(stubs.get(name, 0), count)
    legend = [label for label in PALETTE if label in seen and label != "background"]
    # Labels follow the geometry clock, while the two panels share the displayed
    # acquisition-frame clock. Both arrays are retained to make nearest-state
    # policies distinguishable from linear saved-state interpolation.
    frames = compose(
        echoes,
        echo_times,
        np.stack(coloured),
        echo_times,
        view=job_id.upper(),
        legend=legend,
        class_title=(
            f"Diagnostic classes: valves x{valve_thickness_scale:g} "
            f"+{valve_thickness_add_m * 1000:g} mm"
            if valve_thickness_scale != 1
            else (
                f"Model classes (diagnostic; valves +{valve_thickness_add_m * 1000:g} mm)"
                if valve_thickness_add_m
                else "Model tissue classes (diagnostic)"
            )
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".roles.json").write_text(json.dumps(roles.to_dict(), indent=2) + "\n")
    encode(frames, 1 / protocol.frame_interval_s, output, scale=1)
    np.savez_compressed(
        output.with_suffix(".classes.npz"),
        part_id=labels,
        frame_times_s=echo_times,
        geometry_times_s=geometry_times,
        sector=sector,
    )
    report = {
        "kind": "scanner_with_model_diagnostic",
        "source_run": str(Path(root).resolve()),
        "job_id": job_id,
        "frames": len(frames),
        "frame_times_s": echo_times.tolist(),
        "source_brackets": brackets,
        "class_shell_sampling": "explicit linear accepted-shell world geometry",
        "valve_thickness_add_m": valve_thickness_add_m,
        "valve_thickness_scale": valve_thickness_scale,
        "valve_thickness_rule": "native thickness * scale + addition",
        "valve_thickness_scope": "Class display only; scanner and mechanical geometry unchanged",
        "interpolation": (
            "same nodal endpoint interpolation as linear saved-state B-mode; "
            "class occupancy evaluated on intermediate mesh"
        ),
        "palette": PALETTE,
        "unmapped_parts_max_voxels_per_frame": unmapped,
        "native_stub_voxels_max_per_frame": stubs,
        # A replay reports in its own file; the generation record of the earlier run stays as is.
        "warnings": warn_unmapped(root, job_id, unmapped, record=recoloured_from is None)
        + warn_stubs(root, job_id, stubs, record=recoloured_from is None),
        "limits": (
            "Medial voxel class section, no acoustic PSF/elevation integration; "
            "not independent clinical annotation. Bone is drawn as its anatomical class; in the "
            "default ultrasound acoustic policy bone is modelled as water."
        ),
        **({} if recoloured_from is None else {"recoloured_from": recoloured_from}),
        "movie_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    output.with_suffix(".reference.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def render_cached(run_directory, job_id, previous, output):
    """Replay the class IDs of an earlier paired movie (``previous`` is its path; no CUDA).

    The part IDs, source brackets and valve display settings of ``previous`` are kept exactly;
    only the coloring, legend and composition are redone with the current palette, against
    the B-mode frames of the same verified scanner result."""
    root, output, previous = Path(run_directory), Path(output), Path(previous)
    folder = require_scanner_result(root, job_id)
    metadata = json.loads((folder / "metadata.json").read_text())
    protocol = USProtocol.from_dict(metadata["protocol"])
    old = json.loads(previous.with_suffix(".reference.json").read_text())
    if old["job_id"] != job_id or Path(old["source_run"]).resolve() != root.resolve():
        raise ValueError("The previous class movie belongs to a different scanner result")
    roles = load_role_assignment(previous.with_suffix(".roles.json"))
    with np.load(previous.with_suffix(".classes.npz")) as cached:
        labels = cached["part_id"]
        cached_times, geometry_times = cached["frame_times_s"], cached["geometry_times_s"]
        sector = cached["sector"]
    with np.load(folder / "bmode.npz") as data:
        echoes = to_uint8(data["frames"], 0, 1)
        echo_times = data["frame_times_s"]
    if not np.array_equal(echo_times, cached_times) or len(echoes) != len(labels):
        raise ValueError("Cached class frames do not match the scanner's B-mode frames")
    return _write_panel(
        root,
        job_id,
        output,
        metadata,
        protocol,
        roles,
        echoes,
        echo_times,
        labels,
        geometry_times,
        sector,
        old["source_brackets"],
        old["valve_thickness_add_m"],
        old["valve_thickness_scale"],
        recoloured_from={
            "movie": str(previous),
            "movie_sha256": old["movie_sha256"],
            "classes_npz_sha256": hashlib.sha256(
                previous.with_suffix(".classes.npz").read_bytes()
            ).hexdigest(),
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--recolour",
        type=Path,
        help="previous paired movie whose cached class IDs are replayed with the current palette "
        "(no CUDA, no valve options)",
    )
    parser.add_argument("--valve-thickness-add-mm", type=float, default=0.0)
    parser.add_argument("--valve-thickness-scale", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.recolour is not None:
        render_cached(args.run_directory, args.job_id, args.recolour, args.output)
        return
    render(
        args.run_directory,
        args.job_id,
        args.output,
        device=args.device,
        valve_thickness_add_m=args.valve_thickness_add_mm / 1000,
        valve_thickness_scale=args.valve_thickness_scale,
    )


if __name__ == "__main__":
    main()
