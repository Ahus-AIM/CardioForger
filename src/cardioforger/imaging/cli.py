"""``render-ct``: saved frames -> projections, FDK reconstruction, previews, metadata."""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from cardioforger.imaging.ct.npz_writer import save_ct_npz
from cardioforger.imaging.execution import fast_numpy_allocations, prefetch_cuda_kernels
from cardioforger.imaging.inputs import add_input_arguments
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.previews import figure_writer
from cardioforger.imaging.scene.shell_leaflets import (
    append_shell_scene,
)
from cardioforger.imaging.session import shared_cache


def add_arguments(parser):
    add_input_arguments(parser)
    parser.add_argument(
        "--anatomy", type=Path, help="Prepared fitted anatomical model (ct_mr position)"
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="render the heart alone, without the chest (implied when no chest model is installed)",
    )
    parser.add_argument("run", type=Path, help="run directory with a beat record")
    parser.add_argument(
        "--case", type=Path, help="prepared mechanics directory (default: the data of the run)"
    )
    parser.add_argument(
        "--roles", type=Path, help="tissue roles JSON (default: roles_karlsruhe_default.json)"
    )
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--acquisition", type=Path, required=True)
    parser.add_argument("--property-refinement", type=Path)
    parser.add_argument("--output", type=Path, help="output directory (default: beside the run)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start-time", type=float)
    parser.add_argument("--end-time", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--spacing-m", type=float, required=True)
    parser.add_argument(
        "--reconstruction-bounds-m",
        type=float,
        nargs=6,
        help="Output box; attenuation still uses full raster bounds",
    )
    parser.add_argument("--reconstruction-spacing-m", type=float)
    parser.add_argument(
        "--bounds-m",
        type=float,
        nargs=6,
        metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
        help="raster box; omitted: derived from the acquisition cone-beam cylinder",
    )
    parser.add_argument(
        "--roi-margin-m",
        type=float,
        help="margin added to a derived box (default: widest wall band + two voxels)",
    )
    parser.add_argument("--seed", type=int, help="Poisson noise seed (default 1)")
    parser.add_argument(
        "--background-role",
        default="surround_unknown",
        help="material role filling voxels outside every mesh part (must exist in the materials)",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path("@prepared"),
        help="Scene JSON; default matching fitted anatomy. --native-only selects reference.",
    )
    parser.add_argument("--r-peaks-s", type=float, nargs="+")
    parser.add_argument("--phase-window", type=float, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument(
        "--weights",
        choices=("none", "parker"),
        default="none",
        help="FDK redundancy weighting (parker needs a short-scan acquisition)",
    )
    parser.add_argument(
        "--slabs",
        type=int,
        default=1,
        help="rasterise and project in this many z-slabs (bounded raster memory); 1 = original",
    )
    parser.add_argument("--projector-backend", choices=("torch", "fused", "auto"), default="torch")
    parser.add_argument(
        "--projection-dtype",
        choices=("float64", "float32"),
        default="float64",
        help="storage of the projection stack; float32 halves its device memory",
    )
    parser.add_argument(
        "--prospective-phase",
        type=float,
        help="start the scan at this R-R phase of the beat containing --start-time (default: "
        "the acquisition start_time_s); needs --r-peaks-s, replaces retrospective gating and "
        "moves the scan start (frames are then read from --start-time or the scan start)",
    )


def _previews(output, result, metadata):
    plt = figure_writer(metadata)
    if plt is None:
        return
    hu = result.reconstruction_hu.cpu().numpy()
    shape = hu.shape
    views = {
        "axial": hu[:, :, shape[2] // 2].T,
        "coronal": hu[:, shape[1] // 2, :].T,
        "sagittal": hu[shape[0] // 2, :, :].T,
    }
    names = []
    for name, image in views.items():
        figure, axis = plt.subplots(figsize=(4, 4))
        axis.imshow(image, origin="lower", cmap="gray", vmin=-200, vmax=400)
        axis.set_title(f"{name} HU (synthetic, assumed priors)")
        figure.savefig(output / f"preview-{name}.png", dpi=120)
        plt.close(figure)
        names.append(f"preview-{name}.png")
    figure, axis = plt.subplots(figsize=(5, 3))
    axis.imshow(result.projections[:, result.projections.shape[1] // 2].cpu().numpy().T)
    axis.set_title("central-row sinogram (line integrals)")
    figure.savefig(output / "preview-sinogram.png", dpi=120)
    plt.close(figure)
    metadata["previews"] = [*names, "preview-sinogram.png"]


@fast_numpy_allocations()
def prepare_ct(args):
    prefetch_cuda_kernels()
    from cardioforger.imaging import frames as imaging_frames
    from cardioforger.imaging.ct.acquisition import load_acquisition
    from cardioforger.imaging.materials import (
        MaterialSet,
        load_ct_materials,
        load_role_assignment,
    )
    from cardioforger.imaging.renderers import CTRenderer
    from cardioforger.imaging.scene.selection import load_render_scene, resolve_cli_scene

    roles = load_role_assignment(args.roles)
    materials = MaterialSet(roles, load_ct_materials(args.materials))
    acquisition, _ = load_acquisition(args.acquisition)
    from cardioforger.imaging.inputs import load_inputs

    case, record, parts = load_inputs(args.run, args.case, roles, args.device)
    args.beat_record = record
    r_peaks, phase_window = args.r_peaks_s, args.phase_window
    if args.prospective_phase is not None:
        import dataclasses

        from cardioforger.imaging.ct import gating

        if args.r_peaks_s is None or args.phase_window is not None:
            raise SystemExit("--prospective-phase needs --r-peaks-s and excludes --phase-window")
        window = gating.prospective_window(
            acquisition, args.r_peaks_s, args.prospective_phase, args.start_time
        )
        acquisition = dataclasses.replace(acquisition, start_time_s=window.start_s)
        r_peaks = None
    start = acquisition.start_time_s if args.start_time is None else args.start_time
    end = (
        acquisition.start_time_s + acquisition.scan_duration_s
        if args.end_time is None
        else args.end_time
    )

    load_start = start - acquisition.exposure.duration_s / 2
    load_end = end + acquisition.exposure.duration_s / 2
    if acquisition.exposure.duration_s:
        # Keep actual saved geometry bracketing the full exposure. Merely selecting
        # inside the expanded interval can drop the needed preceding/following frame.
        available = np.array([time for time, _ in imaging_frames.record_index(record)])
        left = max(0, int(np.searchsorted(available, load_start, side="right")) - 1)
        right = min(len(available) - 1, int(np.searchsorted(available, load_end)))
        load_start, load_end = float(available[left]), float(available[right])
    frames = imaging_frames.frame_sequence(
        record,
        parts.node_count,
        parts.mesh_identity,
        start=load_start,
        end=load_end,
        limit=args.limit,
        velocities=False,
    )
    bounds = None if args.bounds_m is None else (tuple(args.bounds_m[:3]), tuple(args.bounds_m[3:]))
    refiner = None
    if getattr(args, "property_refinement", None) is not None:
        from cardioforger.imaging.property_refinement import CTPropertyRefiner

        refiner = CTPropertyRefiner(args.property_refinement, args.device)
    renderer = CTRenderer(
        args.spacing_m,
        bounds,
        args.seed,
        r_peaks_s=r_peaks,
        phase_window=None if phase_window is None else tuple(phase_window),
        background_role=args.background_role,
        margin_m=args.roi_margin_m,
        weights=args.weights,
        slabs=args.slabs,
        projection_dtype=args.projection_dtype,
        projector_backend=getattr(args, "projector_backend", "torch"),
        property_refiner=refiner,
        reconstruction_bounds_m=(
            None
            if getattr(args, "reconstruction_bounds_m", None) is None
            else (tuple(args.reconstruction_bounds_m[:3]), tuple(args.reconstruction_bounds_m[3:]))
        ),
        reconstruction_spacing_m=getattr(args, "reconstruction_spacing_m", None),
    )
    scene = load_render_scene(
        resolve_cli_scene(args, modality="ct"),
        parts,
        case.nodes,
        modality="ct",
        anatomy_model=getattr(args, "anatomy", None),
    )
    scene = append_shell_scene(scene, args, frames[0], args.device, parts=parts)
    prepared = renderer.prepare(
        parts, materials, acquisition, args.device, scene=scene, cache=shared_cache(args.device)
    )
    from cardioforger.imaging.acquisitions import Acquisition

    return Acquisition(renderer, prepared, frames)


def run(args, *, acquisition=None):
    acquisition = prepare_ct(args) if acquisition is None else acquisition
    renderer, prepared, frames = acquisition.renderer, acquisition.prepared, acquisition.frames
    result = renderer.render(prepared, frames)
    args.output.mkdir(parents=True, exist_ok=True)
    # Explicit export boundary: the only host reads.
    save_ct_npz(
        args.output / "projections.npz",
        projections=result.projections.cpu().numpy().astype(np.float32, copy=False),
        line_integrals=result.line_integrals.cpu().numpy().astype(np.float32, copy=False),
        angles_rad=result.angles_rad,
        projection_times_s=result.projection_times_s,
        frame_index=result.frame_index,
        selected=result.selected,
    )
    save_ct_npz(
        args.output / "reconstruction.npz",
        hu=result.reconstruction_hu.cpu().numpy(),
        origin_m=np.array(result.grid.origin_m),
        spacing_m=result.grid.spacing_m,
    )
    metadata = result.metadata()
    if getattr(args, "previews", True):
        _previews(args.output, result, metadata)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    return 0


def add_mr_arguments(parser):
    add_input_arguments(parser)
    parser.add_argument(
        "--anatomy", type=Path, help="Prepared fitted anatomical model (ct_mr position)"
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="render the heart alone, without the chest (implied when no chest model is installed)",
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
        default=default_config_path("mr_materials_default.json"),
        help="MR materials JSON",
    )
    acquisition = parser.add_mutually_exclusive_group()
    acquisition.add_argument("--protocol", type=Path, help="Explicit MR protocol JSON")
    acquisition.add_argument(
        "--preset", help="Named MR preset; defaults to realism for fitted anatomy"
    )
    parser.add_argument("--output", type=Path, help="output directory (default: beside the run)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start-time", type=float)
    parser.add_argument("--end-time", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--spacing-m",
        type=float,
        required=True,
        help="raster spacing; 1 mm is adequate for 1.5 mm in-plane pixels and 8 mm slices",
    )
    parser.add_argument(
        "--bounds-m",
        type=float,
        nargs=6,
        metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
        help="raster box; omitted: derived at render time from the slab",
    )
    parser.add_argument(
        "--roi-margin-m",
        type=float,
        help="margin added to a derived box (default: widest wall band + two voxels)",
    )
    parser.add_argument("--seed", type=int, help="k-space noise seed (default 1)")
    parser.add_argument(
        "--background-role",
        default="surround_unknown",
        help="material role filling voxels outside every mesh part (must exist in the materials)",
    )
    parser.add_argument(
        "--short-axis-fraction",
        type=float,
        help="derive a short-axis plane at this base (0) to apex (1) fraction; overrides the "
        "protocol plane",
    )
    parser.add_argument(
        "--four-chamber-fraction",
        type=float,
        help="derive an apical four-chamber plane centered at this base (0) to apex (1) "
        "fraction along the LV long axis; overrides the protocol plane",
    )
    parser.add_argument(
        "--flow",
        type=Path,
        help="directory with flow-<LH|RH|FH>-*.npz solver velocity fields at the frame times; "
        "required for the bssfp_flow and pc sequences and rejected otherwise",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path("@prepared"),
        help="Scene JSON; default matching fitted anatomy. --native-only selects reference.",
    )
    parser.add_argument(
        "--vessel-flow",
        type=Path,
        help="vessel-flow-v2 record (cardioforger vessel-flow): velocity of the blood of the "
        "vessels of a layered anatomical model; omitted: the pressure-area forest velocity",
    )


def _mr_previews(output, result, metadata):
    plt = figure_writer(metadata)
    if plt is None:
        return
    cine = result.cine.cpu().numpy()
    shown = sorted({0, len(cine) // 3, (2 * len(cine)) // 3, len(cine) - 1})
    names = []
    for phase in shown:
        figure, axis = plt.subplots(figsize=(4, 4))
        axis.imshow(cine[phase], origin="upper", cmap="gray")  # row 0 at the top, col 0 left
        axis.set_title(f"phase {phase} (synthetic, assumed priors)")
        axis.axis("off")
        figure.savefig(output / f"preview-phase-{phase:03d}.png", dpi=120)
        plt.close(figure)
        names.append(f"preview-phase-{phase:03d}.png")
    metadata["previews"] = names


@contextmanager
def mr_acquisition_inputs(args):
    """Lower the direct command to the same scene and protocol as a scanner request."""
    from cardioforger.anatomy.model import AnatomicalModel
    from cardioforger.imaging.mr import realism
    from cardioforger.imaging.scene.layer import (
        default_scene_redirect,
        packaged_scene_position,
    )
    from cardioforger.imaging.scene.selection import resolve_cli_scene

    preset = getattr(args, "preset", None)
    if args.protocol is not None or (getattr(args, "native_only", False) and preset is None):
        yield (
            args.protocol or default_config_path("mr_cine_default.json"),
            resolve_cli_scene(args, modality="mr"),
        )
        return
    scene_path = resolve_cli_scene(args, modality="mr")
    anatomy = getattr(args, "anatomy", None)
    if scene_path is not None and anatomy is not None and packaged_scene_position(scene_path):
        scene_path = default_scene_redirect(scene_path, AnatomicalModel.load(anatomy)) or scene_path
    scene, protocol, _ = realism.acquisition_values(
        realism.read_scene(scene_path),
        realism.resolve(realism.default_preset() if preset is None else preset),
        anatomy_model=anatomy,
        case=args.case,
    )
    for layer in scene.get("layers", []):
        if layer["layer"] == "anatomy":
            args.anatomy = layer["spec"]["model"]
    with tempfile.TemporaryDirectory(prefix="mr-acquisition-") as tmp:
        protocol_path = Path(tmp) / "protocol.json"
        protocol_path.write_text(json.dumps(protocol, indent=2))
        if "layers" in scene:
            scene_path = Path(tmp) / "scene.json"
            scene_path.write_text(json.dumps(scene, indent=2))
        yield protocol_path, scene_path


@fast_numpy_allocations()
def prepare_mr(args, *, first_frame_only=False):
    """The prepared acquisition of an MR request. ``first_frame_only`` decodes the cine's first
    frame (geometry, no flow field) and no other: the scene and its painters are prepared as for
    the cine, for a consumer that paints the scene itself (the echo views) and renders no cine."""
    from cardioforger.imaging.materials import (
        MaterialSet,
        load_mr_materials,
        load_role_assignment,
    )
    from cardioforger.imaging.mr.protocol import load_protocol

    roles = load_role_assignment(args.roles)
    materials = MaterialSet(roles, load_mr_materials(args.materials))
    with mr_acquisition_inputs(args) as (protocol_path, scene_path):
        protocol = load_protocol(
            protocol_path,
            run=args.run,
            case=args.case,
            anatomy=getattr(args, "anatomy", None),
            vessel_flow=getattr(args, "vessel_flow", None),
        )
        return _prepare_mr(args, roles, materials, protocol, scene_path, first_frame_only)


def _prepare_mr(args, roles, materials, protocol, scene_path, first_frame_only=False):
    from cardioforger.imaging import frames as imaging_frames
    from cardioforger.imaging.renderers import MRRenderer
    from cardioforger.imaging.scene.selection import load_render_scene

    if not first_frame_only and protocol.needs_flow_source != (args.flow is not None):
        raise ValueError(
            "--flow is required for the bssfp_flow and pc sequences and rejected otherwise"
        )
    from cardioforger.imaging.inputs import load_inputs

    case, record, parts = load_inputs(args.run, args.case, roles, args.device)
    args.beat_record = record
    start = protocol.start_time_s if args.start_time is None else args.start_time
    end = (
        protocol.start_time_s + protocol.phases * protocol.phase_duration_s
        if args.end_time is None
        else args.end_time
    )
    if first_frame_only:
        frames = imaging_frames.frame_sequence(
            record,
            parts.node_count,
            parts.mesh_identity,
            start=start,
            end=end,
            limit=1,
            flow_directory=None,
        )
    elif protocol.cine_history is None:
        frames = imaging_frames.frame_sequence(
            record,
            parts.node_count,
            parts.mesh_identity,
            start=start,
            end=end,
            limit=args.limit,
            flow_directory=args.flow,
        )
    else:
        from cardioforger.imaging.mr.cine_inputs import load_cine_frames

        frames = load_cine_frames(
            record,
            parts.node_count,
            parts.mesh_identity,
            protocol,
            start=start,
            end=end,
            limit=args.limit,
            flow_directory=args.flow,
        )
    bounds = None if args.bounds_m is None else (tuple(args.bounds_m[:3]), tuple(args.bounds_m[3:]))
    renderer = MRRenderer(
        args.spacing_m,
        bounds,
        args.seed,
        short_axis_fraction=args.short_axis_fraction,
        four_chamber_fraction=args.four_chamber_fraction,
        background_role=args.background_role,
        margin_m=args.roi_margin_m,
    )
    scene = load_render_scene(
        scene_path,
        parts,
        case.nodes,
        modality="mr",
        anatomy_model=getattr(args, "anatomy", None),
    )
    scene = append_shell_scene(scene, args, frames[0], args.device, parts=parts)
    prepared = renderer.prepare(
        parts, materials, protocol, args.device, scene=scene, cache=shared_cache(args.device)
    )
    from cardioforger.imaging.acquisitions import Acquisition

    return Acquisition(renderer, prepared, frames)


@fast_numpy_allocations()
def run_mr(args, *, acquisition=None):
    acquisition = prepare_mr(args) if acquisition is None else acquisition
    renderer, prepared, frames = acquisition.renderer, acquisition.prepared, acquisition.frames
    result = renderer.render(prepared, frames)
    args.output.mkdir(parents=True, exist_ok=True)
    # Explicit export boundary: the only host reads.
    np.savez(
        args.output / "cine.npz",
        magnitude=result.cine.cpu().numpy(),
        phase_times_s=result.phase_times_s,
        frame_index=result.frame_index,
        line_times_s=result.line_times_s,
        **{name: array.cpu().numpy() for name, array in result.arrays.items()},
    )
    np.savez(args.output / "kspace.npz", kspace=result.kspace.cpu().numpy())
    metadata = result.metadata()
    metadata["array_storage"] = "npz_stored"
    if getattr(args, "previews", True):
        _mr_previews(args.output, result, metadata)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    return 0
