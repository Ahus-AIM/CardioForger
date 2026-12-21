"""``render-us``: saved frames -> B-mode frames, polar envelopes, previews, metadata."""

import json
import math
import os
from collections import OrderedDict
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from cardioforger.imaging.execution import fast_numpy_allocations
from cardioforger.imaging.inputs import add_input_arguments, load_inputs
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.previews import figure_writer
from cardioforger.imaging.scene.shell_leaflets import (
    append_shell_scene,
)
from cardioforger.imaging.us.probe import DEFAULT_STANDOFF_M


def resolve_scene_path(args):
    """Use the matching prepared model by default; native-only is explicit."""
    from cardioforger.imaging.scene.selection import resolve_cli_scene

    return resolve_cli_scene(args, modality="us")


def add_arguments(parser):
    add_input_arguments(parser)
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="render the heart alone, without the chest (implied when no chest model is installed)",
    )
    parser.add_argument(
        "--anatomy",
        type=Path,
        help="Prepared fitted anatomical model (default: matching current model, US position)",
    )
    parser.add_argument("run", type=Path, help="run directory with a beat record")
    parser.add_argument(
        "--case", type=Path, help="prepared mechanics directory (default: the data of the run)"
    )
    parser.add_argument(
        "--roles", type=Path, help="tissue roles JSON (default: roles_karlsruhe_default.json)"
    )
    parser.add_argument(
        "--materials",
        type=Path,
        help="acoustic materials JSON (default: acoustic_materials_default.json with "
        "--native-only, else acoustic_materials_realism.json)",
    )

    parser.add_argument(
        "--protocol",
        type=Path,
        help="acquisition JSON (default: us_phased_array_default.json with --native-only, "
        "else us_realism_default.json)",
    )
    parser.add_argument(
        "--us-effect",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="independent effect control; repeat for multiple effects. "
        "myocardial_delay stays off by default; "
        "enabling it costs about 72 s per A4C frame",
    )
    parser.add_argument(
        "--output", type=Path, help="output directory (default: render-us beside the run)"
    )
    parser.add_argument("--volume-spec", type=Path, help="Explicit LV volume scanner request")
    parser.add_argument(
        "--rf-export-directory",
        type=Path,
        help="Optional single-frame native analytic channel RF export before DAS",
    )
    parser.add_argument("--seed", type=int, help="scatterer seed (default 1)")
    parser.add_argument(
        "--flow",
        type=Path,
        help="directory with flow-<group>-<ms>.npz blood velocity fields (moves blood scatterers)",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path("@prepared"),
        help="scene JSON (default: prepared US scene; --native-only retains the reference)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--start-time", type=float, help="first B-mode frame start (default: protocol)"
    )
    parser.add_argument(
        "--end-time",
        type=float,
        help="last saved frame used (default: start + frames * interval + one repetition interval)",
    )
    parser.add_argument("--limit", type=int, help="render at most this many B-mode frames")
    parser.add_argument(
        "--blood-without-flow",
        choices=("wall", "static"),
        default="wall",
        help="blood in chambers without a flow field: follows the wall (default) or stays where "
        "it was seeded (no Doppler shift from wall-following steps between saved frames)",
    )
    parser.add_argument(
        "--reference-blood-motion",
        action="store_true",
        help="repeat the original per-transmit blood scene queries instead of exact frame reuse",
    )
    parser.add_argument(
        "--deposit-backend",
        choices=("auto", "fused", "torch"),
        default="auto",
        help="execution of the RF simulation: fused CUDA kernels (auto on CUDA) or the Torch "
        "reference; same acoustic model",
    )
    parser.add_argument(
        "--apical-standoff-m",
        type=float,
        default=None,
        help="probe distance beyond the apex when the protocol has no explicit probe (default: "
        f"the thorax layer's chest_wall_gap + wall thickness (probe at the skin) when the scene "
        f"has one, else {DEFAULT_STANDOFF_M} m)",
    )


def _previews(output, result, prepared, metadata):
    plt = figure_writer(metadata)
    if plt is None:
        return
    frames = result.bmode.cpu().numpy()
    shown = sorted({0, len(frames) // 3, (2 * len(frames)) // 3, len(frames) - 1})
    left, right, bottom, top = (1000 * v for v in result.cartesian_extent_m)
    names = []
    for index in shown:
        figure, axis = plt.subplots(figsize=(5, 4))
        axis.imshow(
            frames[index],
            cmap="gray",
            vmin=0,
            vmax=1,
            extent=(left, right, bottom, top),
            interpolation="nearest",
        )
        axis.set_xlabel("lateral (mm; RV on the left)")
        axis.set_ylabel("depth (mm)")
        axis.set_title(f"frame {index}, t={result.frame_times_s[index]:.3f} s (synthetic)")
        figure.tight_layout()
        figure.savefig(output / f"preview-frame-{index:03d}.png", dpi=120)
        plt.close(figure)
        names.append(f"preview-frame-{index:03d}.png")
    scene = prepared.scene
    if scene is not None:
        import torch

        probe, tissue, blood = scene["probe"], scene["tissue"], scene["blood"]
        device = prepared.device
        rotation = torch.tensor(probe.rotation(), dtype=torch.float64, device=device)
        origin = torch.tensor(probe.origin_m, dtype=torch.float64, device=device)
        vertices = torch.as_tensor(np.array(scene["frame"].positions_m), device=device)
        figure, axis = plt.subplots(figsize=(5, 5))
        for cloud, colour, label, limit in (
            (tissue.positions(vertices), "tab:red", "tissue", 30000),
            (blood.seed_positions, "tab:blue", "blood", 15000),
        ):
            local = ((cloud - origin) @ rotation.T).cpu().numpy()
            keep = np.abs(local[:, 1]) < 0.003  # a 6 mm slab around the scan plane
            local = local[keep]
            local = local[:: max(1, len(local) // limit)]
            axis.scatter(1000 * local[:, 0], 1000 * local[:, 2], s=0.3, c=colour, label=label)
        half = math.radians(prepared.protocol.sector_angle_deg) / 2
        depth = 1000 * prepared.protocol.depth_m
        angles = np.linspace(-half, half, 60)
        axis.plot(
            [0, *(depth * np.sin(angles)), 0], [0, *(depth * np.cos(angles)), 0], "k-", lw=0.8
        )
        axis.set_xlim(-depth, depth)
        axis.set_ylim(depth, -5)
        axis.set_aspect("equal")
        axis.legend(markerscale=12, loc="lower right")
        axis.set_xlabel("lateral (mm)")
        axis.set_ylabel("depth (mm)")
        axis.set_title("scatterer cloud (6 mm slab) and sector at the reference frame")
        figure.tight_layout()
        figure.savefig(output / "preview-geometry.png", dpi=120)
        plt.close(figure)
        names.append("preview-geometry.png")
    metadata["previews"] = names


class USPreparationInputs:
    """Protocol-independent inputs for repeated candidates of one resolved request."""

    def __init__(self, args):
        self.args = args
        self._scene_key = None
        self._scene = None
        self._frame_window = None
        self._saved_tensors = OrderedDict()

    def frames_for(self, start, end):
        from cardioforger.imaging.frames import frame_sequence

        key = (start, end)
        if self._frame_window is None or self._frame_window[0] != key:
            _, record, parts = self.source
            self._frame_window = (
                key,
                frame_sequence(record, parts.node_count, parts.mesh_identity, start=start, end=end),
            )
        return self._frame_window[1]

    def saved_tensor(self, array, device):
        """Reuse a few read-only geometry endpoints across scanner candidates."""
        if array.flags.writeable or array.size * 8 > 8 * 1024**2:
            return torch.as_tensor(np.array(array, dtype=np.float64), device=device)
        key = (id(array), str(device))
        entry = self._saved_tensors.get(key)
        if entry is not None:
            self._saved_tensors.move_to_end(key)
            return entry[1]
        value = torch.as_tensor(np.array(array, dtype=np.float64), device=device)
        self._saved_tensors[key] = (array, value)
        if len(self._saved_tensors) > 4:
            self._saved_tensors.popitem(last=False)
        return value

    @cached_property
    def material_path(self):
        return self.args.materials or default_config_path("acoustic_materials_realism.json")

    @cached_property
    def scene_path(self):
        return resolve_scene_path(self.args)

    @cached_property
    def materials(self):
        from cardioforger.imaging.materials import (
            MaterialSet,
            load_acoustic_materials,
            load_role_assignment,
        )

        return MaterialSet(
            load_role_assignment(self.args.roles), load_acoustic_materials(self.material_path)
        )

    @cached_property
    def source(self):
        args = self.args
        return load_inputs(args.run, args.case, self.materials.assignment, args.device)

    def scene_for(self, frame):
        from cardioforger.imaging.scene.selection import load_render_scene

        args = self.args
        case, _, parts = self.source
        key = (frame.source_identity, frame.mesh_identity, frame.time_s)
        if key != self._scene_key:
            scene = load_render_scene(
                self.scene_path,
                parts,
                case.nodes,
                modality="us",
                anatomy_model=getattr(args, "anatomy", None),
            )
            self._scene = append_shell_scene(scene, args, frame, args.device, parts=parts)
            self._scene_key = key
        return self._scene


@fast_numpy_allocations()
def prepare(args, *, retain_pose_seed=False, acoustic_scales=None, inputs=None):
    from cardioforger.imaging import frames as imaging_frames
    from cardioforger.imaging.us.motion import source_end_time
    from cardioforger.imaging.us.protocol import load_protocol
    from cardioforger.imaging.us.renderer import USRenderer

    inputs = USPreparationInputs(args) if inputs is None else inputs
    protocol = load_protocol(args.protocol)
    from cardioforger.imaging.us.realism import apply_overrides

    protocol = apply_overrides(protocol, getattr(args, "us_effect", ()))
    volume = None
    if getattr(args, "volume_spec", None) is not None:
        from .volume_request import VolumeRequest

        volume = VolumeRequest.load(args.volume_spec)
        volume.require_protocol(protocol)
        if getattr(args, "rf_export_directory", None) is not None:
            raise ValueError("Coherent volume formation does not emit native channel RF")
        if args.limit is not None and args.limit != volume.spec.volumes:
            raise ValueError("Set the volume frame count in its explicit request")
    _, record, parts = inputs.source
    args.beat_record = record
    start = protocol.start_time_s if args.start_time is None else args.start_time
    count = protocol.frames if args.limit is None else min(protocol.frames, args.limit)
    end = (
        start
        + protocol.frame_interval_s * (count - 1)
        + protocol.pulse_repetition_interval_s * protocol.transmits
        if args.end_time is None
        else args.end_time
    )
    if protocol.snapshot_clock == "nearest_saved" and args.end_time is None:
        rows = imaging_frames.record_index(record)
        source_times = np.asarray([time for time, _ in rows])
        # Include the extra source-clock half-step before bracketing the listen packet.
        end += float(np.max(np.diff(source_times)))
    source_start = start
    if protocol.motion_sampling == "linear_saved_state":
        rows = imaging_frames.record_index(record)
        source_times = np.asarray([time for time, _ in rows])
        if start < source_times[0] or start > source_times[-1]:
            raise ValueError("Saved echo states do not bracket the B-mode start")
        source_start = float(
            source_times[max(0, np.searchsorted(source_times, start, side="right") - 1)]
        )
        if args.end_time is None:
            end = source_end_time(source_times, end)
    frames = inputs.frames_for(source_start, end)
    if args.start_time is not None:
        import dataclasses

        protocol = dataclasses.replace(protocol, start_time_s=args.start_time)
    renderer = USRenderer(
        args.seed,
        flow_directory=args.flow,
        apical_standoff_m=args.apical_standoff_m,
        max_frames=args.limit,
        deposit=args.deposit_backend,
        blood_without_flow=args.blood_without_flow,
        cache_static_blood=not getattr(args, "reference_blood_motion", False),
        saved_tensor=inputs.saved_tensor if retain_pose_seed else None,
    )
    prepared = renderer.prepare(
        parts,
        inputs.materials,
        protocol,
        args.device,
        reference_frame=frames[0],
        scene=inputs.scene_for(frames[0]),
        retain_pose_seed=retain_pose_seed,
        acoustic_scales=acoustic_scales,
    )
    from cardioforger.imaging.acquisitions import Acquisition

    return Acquisition(
        renderer,
        prepared,
        frames,
        {
            "scene_path": inputs.scene_path,
            "material_path": inputs.material_path,
        },
    )


@torch.no_grad()
def run(args, *, acquisition=None):
    acquisition = prepare(args) if acquisition is None else acquisition
    if getattr(args, "volume_spec", None) is not None:
        from .volume_fast import run_volume
        from .volume_request import VolumeRequest

        return run_volume(acquisition, args, VolumeRequest.load(args.volume_spec))
    renderer, prepared, frames = acquisition.renderer, acquisition.prepared, acquisition.frames
    protocol = prepared.protocol
    scene_path = acquisition.context["scene_path"]
    material_path = acquisition.context["material_path"]
    from .rf_export import capture_native_rf, write_source_inventory

    if getattr(args, "rf_export_directory", None) is not None or int(
        os.environ.get("CARDIAC_US_HARMONIC_HOST_CACHE_BYTES", "0")
    ):
        if prepared.scene is None:
            renderer._seed(prepared, frames[0])
        write_source_inventory(prepared, args.output / "source-inventory.json")
    with capture_native_rf(prepared, frames, getattr(args, "rf_export_directory", None)):
        result = renderer.render(prepared, frames)
    args.output.mkdir(parents=True, exist_ok=True)
    # Explicit export boundary: the only host reads.
    np.savez_compressed(
        args.output / "bmode.npz",
        frames=result.bmode.cpu().numpy().astype(np.float32),
        frame_times_s=result.frame_times_s,
        transmit_times_s=result.transmit_times_s,
        source_geometry_times_s=np.asarray(result.metadata()["frames"]["source_geometry_times_s"]),
        frame_index=result.frame_index,
        extent_m_left_right_bottom_top=np.array(result.cartesian_extent_m),
    )
    np.savez_compressed(
        args.output / "envelope.npz",
        envelope=result.envelope.cpu().numpy().astype(np.float32),
        exposure_reference=float(result.exposure_reference),
        frame_times_s=result.frame_times_s,
    )
    metadata = result.metadata()
    metadata["display_exposure"] = {
        "reference": float(result.exposure_reference),
        "policy": "explicit shared reference"
        if protocol.exposure_reference is not None
        else "first frame percentile",
    }
    metadata["protocol_sha256_file"] = protocol.sha256
    metadata["scene_config_path"] = None if scene_path is None else str(scene_path)
    metadata["material_config_path"] = str(material_path)
    if getattr(args, "previews", True):
        _previews(args.output, result, prepared, metadata)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    return 0
