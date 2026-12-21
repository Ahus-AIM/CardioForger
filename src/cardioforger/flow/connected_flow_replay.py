"""One connected LA--mitral-passage--LV prescribed-wall replay."""

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.fft import next_fast_len

from cardioforger.core.beat_record import open_source_run, shell_histories
from cardioforger.diagnostics.gpu_profile import region
from cardioforger.flow.connected_flow_boundary import CORONARY_VENOUS_SHARE
from cardioforger.flow.replay_fields import split_static, write_static
from cardioforger.flow.replay_setup_worker import ReplaySetupWorker
from cardioforger.flow.vortical_audit import SurfaceLocator
from cardioforger.flow.vortical_flow import VorticalFlow
from cardioforger.flow.vortical_replay import (
    _write_json,
    field_grid_arrays,
    output_times,
)

LEAFLET_NAMES = {"aortic": "AV", "mitral": "MV", "tricuspid": "TV", "pulmonary": "PV"}
RIGHT_LEAFLETS = {"TV", "PV"}
# Grid box padding (x, y, z) in mm and the boundary PCG relative stopping tolerance of the connected
# replay. Over a full beat the padding stays below the difference of a 0.04-cell grid shift of a
# uniform 15 mm box; tolerance 1e-2 against 1e-4: kinetic energy 8e-4, peak speed 4.6e-3. Earlier
# runs record their values in the report's ``arguments``.
PADDING_MM = (6.0, 6.0, 15.0)
BOUNDARY_RTOL = 1e-2


def _millimetres(value):
    """Type of --padding-mm: one token, or a whole recorded list (restored replay settings
    apply an option's type to its recorded value)."""
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return float(value)


def replay_padding_m(args):
    """Per-axis grid padding (x, y, z) in metres from --padding-mm (one or three values)."""
    value = np.atleast_1d(np.asarray(getattr(args, "padding_mm", PADDING_MM), dtype=float))
    if value.shape == (1,):
        value = np.repeat(value, 3)
    if value.shape != (3,) or not np.all(np.isfinite(value) & (value > 0)):
        raise ValueError("--padding-mm needs one or three finite positive values")
    return value / 1000


def add_arguments(parser):
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--case", type=Path)
    parser.add_argument(
        "--source-flow",
        choices=("interpolated", "interval-endpoint"),
        default="interpolated",
        help=(
            "Interpolated reference, or q_(n+1) held per verified native step; "
            "requires linear motion"
        ),
    )
    parser.add_argument(
        "--source-motion",
        choices=("hermite", "linear"),
        default="hermite",
        help="Wall interpolation: Hermite reference, or linear positions/segment rates; "
        "shared linear leaflets require matching native clocks",
    )
    parser.add_argument(
        "--boundary-geometry", type=Path, help="Exact matching coarse-flow boundary NPZ"
    )
    parser.add_argument(
        "--fluid-domain",
        type=Path,
        help="valve fluid-domain map (prepare-fluid-domain): sinuses/valve lumens that "
        "contain the open shell leaflets; tissue and coarse-flow data unchanged",
    )
    parser.add_argument(
        "--leaflet-directory",
        type=Path,
        help="Shell frames; enables material leaflet constraints",
    )
    parser.add_argument("--leaflet-initial-state", type=Path)
    parser.add_argument(
        "--diagnostic-allow-outside-leaflets",
        action="store_true",
        help="Diagnostic only: retain outside triangles without a check",
    )
    parser.add_argument(
        "--aortic-root",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include the source aortic valve/root segment; disable only for reference comparisons",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--spacing-mm", type=float, default=1.5)
    parser.add_argument(
        "--padding-mm",
        type=_millimetres,
        nargs="+",
        default=list(PADDING_MM),
        metavar="MM",
        help="Periodic grid box: bounding box of all replayed boundary nodes plus this padding, "
        "one value for every axis or three (x y z). Default 6 6 15: the aortic and pulmonary "
        "outflow jets leave the heart near +z and wrap through the periodic box, so z keeps "
        "15 mm (less z padding returns them to the right-heart wall); 6 mm in x and y keeps "
        "the full-beat differences below those of a 0.04-cell grid shift of the 15 mm box",
    )
    parser.add_argument("--max-dt-ms", type=float, default=0.25)
    parser.add_argument("--start-offset-ms", type=float, default=0)
    parser.add_argument("--duration-ms", type=float, default=20)
    parser.add_argument("--field-interval-ms", type=int, default=2)
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument(
        "--foreground-setup-checks",
        action="store_true",
        help="run the source geometry audit, boundary files and leaflet screen before stepping "
        "(default: alongside it, in a CPU worker; a failure still stops the run)",
    )
    parser.add_argument("--boundary-iterations", type=int, default=512)
    parser.add_argument("--boundary-regularization", type=float, default=1e-4)
    parser.add_argument(
        "--boundary-rtol",
        type=float,
        default=BOUNDARY_RTOL,
        help="Boundary PCG stopping: regularized residual relative to its initial value "
        "(registry flow.relative; connected-flow-replay default 1e-2, the v1 value "
        "1e-4 remains an explicit choice)",
    )
    parser.add_argument(
        "--boundary-preconditioner",
        choices=("diagonal", "normal-block", "normal-block-cached", "spatial-patch"),
        default="normal-block-cached",
    )
    parser.add_argument(
        "--boundary-initial-guess",
        choices=("zero", "previous-guarded", "projected-guarded", "extrapolated-guarded"),
        default="projected-guarded",
        help="Initial multiplier guess; guarded modes verify the true residual. zero disables "
        "warm starts; extrapolated-guarded linearly extrapolates the last two multiplier rates",
    )
    parser.add_argument(
        "--boundary-guess-vectors",
        type=int,
        default=8,
        help="Recent multipliers combined by projected-guarded",
    )
    parser.add_argument(
        "--heart",
        choices=("left", "both"),
        default="left",
        help="Fluid domain: left heart only, or left plus right heart (RA-TV-RV) in one solver",
    )
    parser.add_argument(
        "--port-extension-mm",
        type=float,
        default=0.0,
        help="Straight tube length that moves every bare inflow/outflow cap away from its chamber "
        "wall (0 = caps cut at the wall)",
    )
    parser.add_argument(
        "--port-extension-spec",
        default=None,
        help='JSON per-port lengths in mm, e.g. \'{"left": {"4": 30}, "right": {"2": 0}}\'; '
        "overrides --port-extension-mm, 0 removes a tube",
    )
    parser.add_argument(
        "--port-extension-fit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Shorten each automatic tube until it keeps --port-extension-clearance-mm from other "
        "structures (ports named in --port-extension-spec are never changed)",
    )
    parser.add_argument("--port-extension-clearance-mm", type=float, default=4.0)
    parser.add_argument(
        "--port-extension-search-axis",
        action="store_true",
        help="A port that cannot keep its full length along the cap normal also tries nearby axes",
    )
    parser.add_argument(
        "--pcg-execution",
        choices=("graph", "eager"),
        default="graph",
        help="Replay captured blocks of PCG iterations from a CUDA graph, or launch each one",
    )
    parser.add_argument(
        "--geometry-checks",
        choices=("substep", "interval"),
        default="interval",
        help="AND wall-geometry validity flags on the device and raise at the interval's "
        "dense audit (default; each substep's wall geometry/marker construction "
        "then replays from one CUDA graph), or read them every fluid substep (original, one "
        "host sync each, eager construction)",
    )
    parser.add_argument(
        "--initial-field",
        type=Path,
        help="Diagnostic restart from a saved flow-*.npz of a run on the same grid at the "
        "start time (outside its crop at rest), then the usual projected correction",
    )
    parser.add_argument(
        "--substep-log",
        type=Path,
        help="Append one JSON line per fluid substep (iterations, residual, "
        "restarts, max speed overall and within 10 mm of the MV)",
    )
    parser.add_argument(
        "--pcg-block-size",
        type=int,
        default=8,
        help="Graph-replayed PCG iterations between host polls of the device latch. Masked "
        "iterations after convergence still pay for the operator, so small blocks (1-2) are "
        "faster at 1.0 mm; identical arithmetic",
    )
    parser.add_argument(
        "--compress-fields",
        action="store_true",
        help="Deflate the per-interval field files (6.1 vs 7.3 MB, about 25x slower to write)",
    )
    parser.add_argument(
        "--field-format",
        choices=("npz", "zarr"),
        default="npz",
        help="npz: one flow-<G>-<ms>.npz per output clock (layout 2 and earlier); zarr: the "
        "quantised replay.zarr store (layout 3, velocity on the fluid mask grown by two cells; "
        "readers see the same keys through replay_fields.open_flow_file)",
    )
    parser.add_argument(
        "--field-dtype",
        choices=("float32", "float16"),
        default="float32",
        help="Storage of the exported MAC face velocity: float32 (default, the solver values) or "
        "float16 (half the field size for 1 ms imaging cadence; rounding about 5e-4 relative, "
        "subnormal below 6e-5 m/s). Only the export is rounded; the solver state is unchanged",
    )
    parser.add_argument("--max-actual-cfl", type=float, default=0.45)
    parser.add_argument("--cfl", type=float, default=0.35, help="Target advective CFL per step")
    parser.add_argument(
        "--boundary-atol",
        type=float,
        default=1e-6,
        help="Absolute regularized boundary residual tolerance (m/s)",
    )
    parser.add_argument(
        "--boundary-tolerance-mode",
        choices=("absolute", "relative"),
        default="relative",
        help="relative: also stop at --boundary-relative-tolerance * "
        "||target|| (RMS weighted trace target); absolute: original max(atol, "
        "rtol*||target - J u||) reference rule",
    )
    parser.add_argument(
        "--boundary-spectral-vectors",
        type=int,
        default=0,
        help="Recycled Ritz vectors in a two-level spectral boundary preconditioner (0: off, "
        "original preconditioner only); requires fused float32 PCG",
    )
    parser.add_argument(
        "--boundary-guess-acceptance",
        choices=("residual", "energy"),
        default="energy",
        help="Keep a warm multiplier guess if it lowers the CG energy (A-norm error; default "
        ") or the residual RMS (original) relative to the zero guess",
    )
    parser.add_argument(
        "--boundary-spectral-keep",
        type=int,
        default=96,
        help="Lanczos steps recorded per boundary solve for Ritz extraction",
    )
    parser.add_argument(
        "--boundary-relative-tolerance",
        type=float,
        default=1e-4,
        help="Relative regularized residual tolerance for --boundary-tolerance-mode relative",
    )
    parser.add_argument(
        "--valve-patch-spacing-mm",
        type=float,
        default=0.0,
        help="Optional one-way nested refinement cube around each leaflet valve at this "
        "spacing (0: off); requires --leaflet-directory",
    )
    parser.add_argument("--valve-patch-half-width-mm", type=float, default=16.0)
    parser.add_argument("--valve-patches", default="AV,MV", help="Comma-separated valve names")
    parser.add_argument(
        "--wall-marker-spacing-cells",
        type=float,
        default=0.0,
        help="Refined normal-only wall quadrature: per-facet subdivision with marker spacing "
        "below this many fluid cells (0: original three points per facet)",
    )
    parser.add_argument(
        "--leaflet-marker-spacing-cells",
        type=float,
        default=0.5,
        help="Leaflet material quadrature spacing in fluid cells (0.5: original)",
    )
    parser.add_argument(
        "--leaflet-treatment",
        choices=("constraint", "penalty"),
        default="constraint",
        help="Leaflets as normal-velocity constraint rows (original reference) or as a "
        "diffuse-interface penalty band (walls/ports stay constraint rows)",
    )
    parser.add_argument("--leaflet-penalty-scale", type=float, default=1.5)
    parser.add_argument(
        "--leaflet-penalty-iterations",
        type=int,
        default=1,
        help="Relax-project sweeps of the leaflet penalty per fluid substep",
    )
    parser.add_argument(
        "--leaflet-domain-policy",
        choices=("refuse", "park"),
        default="refuse",
        help="refuse (original): stop when leaflet centroids leave the fluid domain; "
        "park: per native interval, give leaflet rows outside the closed fluid surface or "
        "within --leaflet-park-wall-cells of it a 1e-4 weight (tissue is already no-flow)",
    )
    parser.add_argument(
        "--replay-pulmonary-leaflets",
        action="store_true",
        help="also constrain the right domain with the recorded pulmonary shell "
        "cusps (needs --heart both and the trunk pulmonary port: lumen 178 + port 177); "
        "off (original): the PV cusps are not replayed",
    )
    parser.add_argument(
        "--leaflet-domain-preflight-every-ms",
        type=float,
        default=0.0,
        help="Host leaflet-domain preflight report cadence: 0 (original) audits every source "
        "clock of the window; N > 0 audits the window ends and one clock every N ms. With "
        "--leaflet-domain-policy park the report is diagnostic only (rows are parked on the "
        "device per native interval)",
    )
    parser.add_argument(
        "--leaflet-park-wall-cells",
        type=float,
        default=0.5,
        help="Inside rows closer than this many cells to the wall are parked (park policy)",
    )
    parser.add_argument(
        "--leaflet-coaptation",
        choices=("off", "merge"),
        default="off",
        help="merge: per native interval, rows of different cusps (or opposed normals on one "
        "cusp) closer than --leaflet-coaptation-cells collapse to one row at their mean "
        "position/target; the partner is parked. off is the original",
    )
    parser.add_argument("--leaflet-coaptation-cells", type=float, default=1.0)
    parser.add_argument(
        "--leaflet-penalty-coaptation-cells",
        type=float,
        default=0.0,
        help="Penalty path: blend each band marker's velocity toward the mean with its "
        "nearest opposing-cusp marker when closer than this many cells (fully at half), "
        "decided once per native interval; removes the squeeze-film jet at closure. "
        "0 keeps the original band velocities",
    )
    parser.add_argument(
        "--leaflet-penalty-porosity",
        type=float,
        default=None,
        help="With --leaflet-penalty-coaptation-cells: make the paired band porous (indicator "
        "x this factor, fully at half the radius) instead of blending velocities",
    )
    parser.add_argument(
        "--leaflet-hydraulic-porosity",
        type=float,
        default=None,
        help="Penalty path: porous leaflet bands whose open area is G times the hydraulic area "
        "of the coupled record (shell_*_area_m2) at the replay clock: the band of a valve "
        "transmits phi = min(1, G A_hydraulic / A_sheet) of the velocity relative to the "
        "leaflet per substep, so the recorded valve flux can pass the recorded hydraulic "
        "orifice instead of the resolved gap. Default (omitted): 1, the consistent value, "
        "with --leaflet-directory and --leaflet-treatment penalty; 0 otherwise. 0 is the "
        "impermeable bands of replays made before 5 December 2026",
    )
    parser.add_argument(
        "--coronary-venous-share",
        type=float,
        default=None,
        help="Right heart: the fraction of the right-atrial venous return that the coronary "
        f"vein mouth(s) together receive (split by area among several); the caval inlets share "
        f"the rest by area. Default {CORONARY_VENOUS_SHARE:g}: resting coronary flow is about "
        "4 to 5 percent of cardiac output (a pragmatic prescription; there is no coronary "
        "compartment). Without a mouth it has no effect. Replays made before 6 December 2026 "
        "gave the mouth its cap-area share of the return",
    )
    parser.add_argument(
        "--leaflet-penalty-closing-speed",
        type=float,
        default=0.0,
        help="Apply the penalty coaptation rule only to pairs approaching each other, ramped "
        "in over [0, this speed] m/s; 0 applies it to every pair in range",
    )
    parser.add_argument(
        "--leaflet-coaptation-ramp-cells",
        type=float,
        default=0.0,
        help="With merge: pairs within this radius share their mean target and the "
        "partner's weight ramps from 1 here to 1e-4 at --leaflet-coaptation-cells "
        "(squeeze-film rule). 0 keeps the switched merge",
    )
    parser.add_argument(
        "--leaflet-wall-exclusion-cells",
        type=float,
        default=0.0,
        help="Drop leaflet rows within this many fluid cells of a wall/port row at the start "
        "(fixed material identities; 0: keep all, original)",
    )
    parser.add_argument(
        "--mask-backend",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Export blood mask: device ray parity (default) or the original CPU locator with "
        "its exact winding fallback for edge-grazing rays",
    )
    parser.add_argument("--profile-nvtx", action="store_true", help="Enable named NVTX stages")
    parser.add_argument(
        "--profile-last-interval",
        action="store_true",
        help="CUDA profiler capture of the final output interval, after preceding warm-up",
    )
    follow = parser.add_argument_group("follow a running heart (flow/replay_follow.py)")
    follow.add_argument(
        "--follow",
        action="store_true",
        help="Follow --source while the heart run is still writing it: step only over committed "
        "(renamed) record chunks, wait for the frame after each output clock, stop with an "
        "error if the heart run fails or stalls. Needs --envelope-from; the source checks run "
        "at the end. Same flow as a finished replay with the same --envelope-from",
    )
    follow.add_argument("--follow-poll-s", type=float, default=1.0)
    follow.add_argument(
        "--follow-timeout-s",
        type=float,
        default=900.0,
        help="Give up when no new frame was committed for this long",
    )
    follow.add_argument(
        "--envelope-from",
        type=Path,
        help="Finished heart run whose record sets the grid box and the leaflet edge envelope "
        "instead of --source (for --follow, e.g. the previous beat); every replayed frame must "
        "stay inside them",
    )
    follow.add_argument(
        "--envelope-edge-allowance",
        type=float,
        default=1.0,
        help="Factor on the reference leaflet edge envelope (more markers; >= 1)",
    )
    follow.add_argument(
        "--envelope-min-margin-mm",
        type=float,
        help="Clearance every replayed boundary node keeps to the grid faces "
        "(default: half of --padding-mm on each axis)",
    )


def executed_modules():
    """Source files hashed into every replay report, by report key."""
    flow_directory = Path(__file__).parent
    modules = {
        name: flow_directory / name
        for name in (
            "connected_flow_replay.py",
            "connected_flow_geometry.py",
            "connected_flow_boundary.py",
            "replay_flux.py",
            "leaflet_flow_boundary.py",
            "leaflet_domain.py",
            "valve_interface.py",
            "combined_heart_boundary.py",
            "right_heart_geometry.py",
            "port_extensions.py",
            "vortical_flow.py",
            "vortical_patch.py",
            "vortical_pcg.py",
            "vortical_recycle.py",
            "mask_cuda.py",
            "valve_patch.py",
            "vortical_transfer.py",
            "vortical_kernels.py",
            "vortical_audit.py",
        )
    }
    modules["shell_frames.py"] = flow_directory.parent / "valves" / "shell_frames.py"
    modules["gpu_profile.py"] = flow_directory.parent / "diagnostics" / "gpu_profile.py"
    return modules


def select_source_motion(replay, mode):
    """Select the existing motion law before profiles/extensions; preserve the default."""
    if mode not in ("hermite", "linear"):
        raise ValueError("Source motion must be hermite or linear")
    if mode == replay.motion_mode:
        return replay
    from cardioforger.flow.connected_flow_geometry import ConnectedReplay, with_metadata

    provenance = {
        **replay.provenance,
        "preparation_geometry_screen_motion": replay.motion_mode,
        "motion": "Piecewise linear accepted source positions; exact segment derivative",
        "replay_derivative_contract": (
            "Linear walls/material leaflets require matched native clocks; "
            "saved source velocities retained but unused"
        ),
    }
    if isinstance(replay, ConnectedReplay):
        return with_metadata(replay, motion_mode=mode, provenance=provenance)
    return replace(replay, motion_mode=mode, provenance=provenance)


def validate_shared_linear_clocks(heart_times_s, records, start, end, *, tolerance_s=1e-9):
    """Require both endpoint brackets and every intermediate native clock to match."""
    heart = np.asarray(heart_times_s, dtype=np.float64)
    if (
        heart.ndim != 1
        or len(heart) < 2
        or not np.isfinite(heart).all()
        or np.any(np.diff(heart) <= 0)
        or not math.isfinite(start)
        or not math.isfinite(end)
        or start > end
        or start < heart[0] - tolerance_s
        or end > heart[-1] + tolerance_s
    ):
        raise ValueError(
            "Shared linear replay requires an interval inside finite native heart clocks"
        )
    first = max(0, int(np.searchsorted(heart, start + tolerance_s, side="right")) - 1)
    last = min(len(heart) - 1, int(np.searchsorted(heart, end - tolerance_s, side="left")))
    if last < len(heart) - 1 and abs(heart[last] - end) <= tolerance_s:
        # Existing linear sampling is right-sided at internal native clocks.
        # The final boundary evaluation also needs that next endpoint.
        last += 1
    required = heart[first : last + 1]
    report = {}
    for name, record in records.items():
        stamps = np.asarray(record["times_s"], dtype=np.float64)
        if (
            stamps.ndim != 1
            or len(stamps) < 2
            or not np.isfinite(stamps).all()
            or np.any(np.diff(stamps) <= 0)
        ):
            raise ValueError(f"{name} shared linear leaflet clocks must increase strictly")
        relevant = stamps[
            (stamps >= required[0] - tolerance_s) & (stamps <= required[-1] + tolerance_s)
        ]
        if len(relevant) != len(required) or not np.allclose(
            relevant, required, rtol=0, atol=tolerance_s
        ):
            raise ValueError(
                f"{name} shared linear wall/leaflet native clocks differ over requested interval"
            )
        report[name] = {
            "matched_clocks": len(required),
            "first_time_s": float(required[0]),
            "last_time_s": float(required[-1]),
            "tolerance_s": tolerance_s,
        }
    return report


def pulmonary_trunk_included(right):
    """Require consistent provenance from the existing 178/177 trunk preparation."""
    if right is None:
        return False
    provenance = right.provenance
    port = provenance.get("pulmonary_port", {})
    trunk = provenance.get("pulmonary_trunk", {})
    promised = port.get("mode") == "trunk" or trunk.get("included", False)
    if promised and (
        port.get("mode") != "trunk"
        or trunk.get("included") is not True
        or ("trunk" in port and port["trunk"] != trunk)
    ):
        raise ValueError(
            "PV replay requires consistent pulmonary trunk lumen178/port177 provenance"
        )
    return bool(promised)


def select_leaflet_records(records, left, right=None, *, record_provenance=None):
    """Include PV only inside a matching trunk; preserve the older disk-port domain.

    A trunk with material leaflets promises all four histories. It must not silently
    become a valve-free PV passage when a promised sample is missing.
    """
    selected = {}
    for name, record in records.items():
        name = LEAFLET_NAMES.get(name, name)
        if name in selected:
            raise ValueError(f"Duplicate accepted leaflet history for {name}")
        selected[name] = record
    if not {"AV", "MV"} <= selected.keys() or selected.keys() - set(LEAFLET_NAMES.values()):
        raise ValueError("Shared connected replay requires both AV and MV accepted histories")
    trunk = pulmonary_trunk_included(right)
    if trunk:
        left_case = left.provenance.get("source_case_sha256")
        right_case = right.provenance.get("source_case_sha256")
        if not left_case or left_case != right_case:
            raise ValueError("PV trunk and left-heart replay must have the same source case")
        source = (
            record_provenance.get("provenance", {}) if isinstance(record_provenance, dict) else {}
        )
        recorded_case = source.get("case_npz_sha256") if isinstance(source, dict) else None
        if recorded_case != left_case:
            raise ValueError("PV trunk geometry must match the recorded source case identity")
        missing = RIGHT_LEAFLETS - selected.keys()
        if missing:
            raise ValueError(
                f"Pulmonary trunk replay requires accepted {', '.join(sorted(missing))} history"
            )
    excluded = {}
    for name in RIGHT_LEAFLETS:
        if name in selected and (right is None or (name == "PV" and not trunk)):
            selected.pop(name)
            excluded[name] = (
                "Right heart not selected"
                if right is None
                else "Legacy pulmonary disk port; PV lies outside this replay domain"
            )
    return selected, {"included": list(selected), "excluded": excluded, "pulmonary_trunk": trunk}


def leaflet_domain_reports(boundary, left, right, histories, stamps):
    """Screen each material sheet against its own closed heart domain, including PV."""
    from cardioforger.flow.leaflet_domain import leaflet_domain_report

    if RIGHT_LEAFLETS & histories.keys() and right is None:
        raise ValueError("TV/PV leaflet containment requires the right-heart domain")
    if "PV" in histories and not pulmonary_trunk_included(right):
        raise ValueError("PV leaflet containment requires the pulmonary trunk domain")
    reports = []
    for stamp in stamps:
        pose = boundary.source_pose(stamp)[0].cpu().numpy()
        right_pose = (
            boundary.right_source_pose(stamp)[0].cpu().numpy()
            if RIGHT_LEAFLETS & histories.keys()
            else None
        )
        for name, history in histories.items():
            use_right = name in RIGHT_LEAFLETS
            vertices = history.sample(stamp)[0].cpu().numpy()
            audit = leaflet_domain_report(
                right_pose if use_right else pose,
                right.boundary_triangles if use_right else left.boundary_triangles,
                vertices,
                history.triangles,
                fixed_vertex_ids=history.fixed_vertex_ids,
                triangle_thickness_m=history.triangle_thickness_m,
            )
            reports.append({"time_s": stamp, "valve": name, **audit})
    return reports


def _domain_surface(boundary, triangles, *, right=False):
    faces = torch.as_tensor(np.asarray(triangles), dtype=torch.long)

    def surface(stamp):
        source_pose = boundary.right_source_pose if right else boundary.source_pose
        pose = torch.as_tensor(source_pose(stamp)[0], dtype=torch.float64)
        return pose[faces.to(pose.device)]

    return surface


def _union_domain_surface(boundary, left_triangles, right_triangles):
    """Both closed, disjoint chamber domains: an inside test of either one."""
    left = torch.as_tensor(np.array(left_triangles), dtype=torch.long)
    right = torch.as_tensor(np.array(right_triangles), dtype=torch.long)

    def surface(stamp):
        pose = torch.as_tensor(boundary.source_pose(stamp)[0], dtype=torch.float64)
        pose_right = torch.as_tensor(boundary.right_source_pose(stamp)[0], dtype=torch.float64)
        return torch.cat(
            (pose[left.to(pose.device)], pose_right[right.to(pose_right.device)].to(pose.device))
        )

    return surface


def resolve_hydraulic_porosity(args):
    """Set ``args.leaflet_hydraulic_porosity`` to its effective value and return it.

    Omitted, it is 1 where the replay has leaflet bands (``--leaflet-directory`` with the
    ``penalty`` treatment, the production replay) and 0 for the constraint-row reference
    treatment and for a replay without leaflets. An explicit positive value without bands is an
    error. The resolved value is what the replay's metrics record."""
    bands = (
        getattr(args, "leaflet_directory", None) is not None
        and getattr(args, "leaflet_treatment", "constraint") == "penalty"
    )
    value = getattr(args, "leaflet_hydraulic_porosity", None)
    if value is None:
        value = 1.0 if bands else 0.0
    if not math.isfinite(value) or value < 0:
        raise ValueError("leaflet_hydraulic_porosity must be finite and not negative")
    if value > 0 and not bands:
        raise ValueError(
            "leaflet_hydraulic_porosity needs --leaflet-directory with --leaflet-treatment penalty"
        )
    args.leaflet_hydraulic_porosity = float(value)
    return args.leaflet_hydraulic_porosity


def resolve_coronary_venous_share(args):
    """Set ``args.coronary_venous_share`` (default ``CORONARY_VENOUS_SHARE``) and return it."""
    value = getattr(args, "coronary_venous_share", None)
    value = CORONARY_VENOUS_SHARE if value is None else value
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("coronary_venous_share must be a finite fraction in [0, 1]")
    args.coronary_venous_share = float(value)
    return args.coronary_venous_share


def _hydraulic_porosity(beat, histories, gain):
    """{valve: phi(stamp)}, phi = min(1, gain * A_hydraulic(stamp) / A_sheet).

    A_hydraulic is the recorded ``shell_<valve>_area_m2`` of the coupled model (the area its
    valve law passed the recorded flow through); A_sheet is the reference midsurface area of
    the replayed leaflet triangles. The recorded area is interpolated linearly in time. Samples
    that are missing or not finite (the first row of a record has NaN shell areas) are skipped,
    so before the first valid sample the open fraction holds that sample's value."""
    keys = {name: key for key, name in LEAFLET_NAMES.items()}
    fields = [f"shell_{keys[name]}_area_m2" for name in histories]
    times, series = [], {name: [] for name in histories}
    for row in beat.iter_arrays(fields):
        values = [row[field] for field in fields]
        if any(value is None or not np.isfinite(value) for value in values):
            continue
        times.append(row["time_s"])
        for name, value in zip(histories, values, strict=True):
            series[name].append(float(value))
    if len(times) < 2:
        raise ValueError("The beat record holds no hydraulic valve areas for the porous leaflets")
    result = {}
    for name, history in histories.items():
        vertices = np.asarray(history.reference_vertices.detach().cpu(), dtype=np.float64)
        tri = vertices[np.asarray(history.triangles)]
        sheet = (
            0.5
            * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
        )
        phi = np.clip(gain * np.asarray(series[name]) / sheet, 0.0, 1.0)
        result[name] = lambda stamp, phi=phi: float(np.interp(stamp, times, phi))
    return result


def _cusp_ids(record, histories):
    """Per-triangle cusp ids from the record's shells, only if its topology matches."""
    shells = record.static.shells
    result = {}
    for key, name in LEAFLET_NAMES.items():
        if name not in histories or key not in shells:
            continue
        triangles = np.asarray(histories[name].triangles)
        if np.array_equal(shells[key].triangles, triangles):
            result[name] = np.asarray(shells[key].leaflet, dtype=np.int64)
    return result


def _select_leaflet_records(beat, args, both, right):
    """The recorded shell histories the replay constrains, keyed AV/MV/TV/PV."""
    records = shell_histories(beat)
    records = {
        {"aortic": "AV", "mitral": "MV", "tricuspid": "TV", "pulmonary": "PV"}.get(
            name, name
        ): record
        for name, record in records.items()
    }
    if getattr(args, "replay_pulmonary_leaflets", False):
        port = (right.provenance or {}).get("pulmonary_port", {}) if both else {}
        if port.get("mode") != "trunk" or "PV" not in records:
            raise ValueError(
                "--replay-pulmonary-leaflets needs --heart both, a trunk pulmonary port "
                "(lumen 178 + port 177) and a recorded pulmonary shell"
            )
    else:
        records.pop("PV", None)
    if not both:
        records.pop("TV", None)
    if not {"AV", "MV"} <= set(records) or set(records) - {"AV", "MV", "TV", "PV"}:
        raise ValueError("Shared connected replay requires both AV and MV accepted histories")
    return records


def _domain_audit_stamps(times_s, start, end, preflight_ms, args):
    """Clocks of the leaflet-domain preflight: native clocks in [start, end], strided."""
    audit_stamps = sorted(set([start, end, *[float(t) for t in times_s if start <= t <= end]]))
    if preflight_ms < 0:
        raise ValueError("Leaflet domain preflight cadence must be nonnegative")
    if preflight_ms > 0:
        if getattr(args, "leaflet_domain_policy", "refuse") != "park":
            raise ValueError("A strided leaflet-domain preflight requires the park policy")
        kept, next_time = [], -math.inf
        for stamp in audit_stamps:
            if stamp in (start, end) or stamp >= next_time - 1e-9:
                kept.append(stamp)
                if stamp >= next_time - 1e-9:
                    next_time = stamp + preflight_ms / 1000
        audit_stamps = kept
    return audit_stamps


def _check_follow_arguments(args):
    """--follow supports the frame-local replay setup only (see flow/replay_follow.py)."""
    unsupported = {
        "--envelope-from (required)": getattr(args, "envelope_from", None) is None,
        "--port-extension-mm/--port-extension-spec": bool(
            getattr(args, "port_extension_mm", 0.0) or getattr(args, "port_extension_spec", None)
        ),
        "--fluid-domain": getattr(args, "fluid_domain", None) is not None,
        "--source-flow interval-endpoint": getattr(args, "source_flow", "interpolated")
        != "interpolated",
        "--wall-marker-spacing-cells": getattr(args, "wall_marker_spacing_cells", 0.0) > 0,
        "--profile-last-interval": getattr(args, "profile_last_interval", False),
        "--valve-patch-spacing-mm": getattr(args, "valve_patch_spacing_mm", 0.0) > 0,
        "--foreground-setup-checks": getattr(args, "foreground_setup_checks", False),
        "a leaflet-domain policy other than park": getattr(args, "leaflet_directory", None)
        is not None
        and getattr(args, "leaflet_domain_policy", "refuse") != "park",
        "--leaflet-wall-exclusion-cells": getattr(args, "leaflet_wall_exclusion_cells", 0.0) > 0,
    }
    bad = [name for name, problem in unsupported.items() if problem]
    if bad:
        raise ValueError(f"--follow does not support: {', '.join(bad)}")


def _rounded(values):
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in values.items()}


def _finish_follow(
    args,
    output,
    report,
    follower,
    follow_stats,
    *,
    sides,
    beat,
    both,
    right,
    boundary,
    leaflet_histories,
    start,
    end,
    source_motion,
):
    """The checks a finished replay runs in its setup worker, over the followed source.

    Same code as ``ReplaySetupWorker`` (geometry audit, prepared boundary files, content
    fingerprints, park-policy leaflet-domain screen) and the shared-clock preflight, on the
    frames the replay consumed. They run after stepping, in this process: the screened poses
    are sampled on the GPU first, then the two sides and the screen run in three threads (the
    compression and most NumPy work release the GIL; about 2x faster than in sequence)."""
    from concurrent.futures import ThreadPoolExecutor

    from cardioforger.flow.connected_flow_geometry import save_connected_replay
    from cardioforger.flow.replay_setup_worker import (
        POSES_NAME,
        _leaflet_domain,
        _sides,
    )

    began = time.perf_counter()
    # The span may end before the heart closes its record: take its final state if it has one
    # now (then the manifest cross-check runs), without waiting for it.
    follower.refresh()
    screen = None
    if leaflet_histories is not None:
        records = _select_leaflet_records(beat, args, both, right)
        if source_motion == "linear":
            _write_json(
                output / "leaflet-clock-preflight.json",
                {
                    "status": "matched-native-clocks",
                    "source_motion": source_motion,
                    "valves": validate_shared_linear_clocks(
                        sides[0][3].times_s, records, start, end
                    ),
                    "follow": "checked over the followed frames after stepping",
                },
            )
        preflight_ms = getattr(args, "leaflet_domain_preflight_every_ms", 0.0)
        stamps = _domain_audit_stamps(sides[0][3].times_s, start, end, preflight_ms, args)
        screened = {}
        for index, stamp in enumerate(stamps):
            screened[f"left_{index}"] = boundary.source_pose(stamp)[0].cpu().numpy()
            if {"TV", "PV"} & set(leaflet_histories):
                screened[f"right_{index}"] = boundary.right_source_pose(stamp)[0].cpu().numpy()
            for name, history in leaflet_histories.items():
                screened[f"{name}_{index}"] = history.sample(stamp)[0].cpu().numpy()
        for name, history in leaflet_histories.items():
            screened[f"{name}_triangles"] = np.asarray(history.triangles)
            screened[f"{name}_fixed"] = np.asarray(history.fixed_vertex_ids, dtype=int)
            screened[f"{name}_thickness"] = np.asarray(history.triangle_thickness_m)
        np.savez(output / POSES_NAME, **screened)
        screen = (
            output,
            {"stamps": stamps, "valves": list(leaflet_histories), "every_ms": preflight_ms},
            sides[0][3].boundary_triangles,
            right.boundary_triangles if right is not None else None,
        )
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(_sides, [side], output, save=save_connected_replay) for side in sides
        ]
        if screen is not None:
            futures.append(pool.submit(_leaflet_domain, *screen))
        results = [future.result() for future in futures]
    finished = {name: value for result in results[: len(sides)] for name, value in result.items()}
    left_side = finished["left"]
    report["source_provenance"] = left_side["provenance"]
    report["source_content_fingerprint"] = left_side["content_fingerprint"]
    report["prepared_sha256"] = left_side["prepared_sha256"]
    if both:
        report["right_heart_provenance"] = finished["right"]["provenance"]
    report["background_setup_checks_wall_seconds"] = time.perf_counter() - began
    report["follow"] = {
        **follower.report(),
        **_rounded(follow_stats),
        "frames_in_replay": len(sides[0][3].times_s),
        "source_checks_after_stepping_s": round(time.perf_counter() - began, 3),
        "equivalence": "every extension rebuilt the replay from the longer record and required "
        "it to extend the stepped arrays bit for bit; a finished replay of this source with "
        "the same --envelope-from steps the same inputs; fingerprints cover frames_in_replay",
    }


def run(args):
    from cardioforger.flow.combined_heart_boundary import CombinedHeartBoundary
    from cardioforger.flow.connected_flow_boundary import ConnectedDeviceBoundary
    from cardioforger.flow.connected_flow_geometry import (
        prepare_connected_cap_profile,
        prepare_connected_replay,
        save_connected_replay,
    )
    from cardioforger.flow.port_extensions import (
        cross_heart_clearance,
        extend_ports,
        extension_clearance,
        fit_port_extensions,
        resolve_port_extensions,
    )
    from cardioforger.flow.right_heart_geometry import (
        FIRST_STUB_INLET_GROUP_ID,
        prepare_right_heart_replay,
    )
    from cardioforger.flow.vortical_boundary import save_rim_cap_profile

    for key in ("spacing_mm", "max_dt_ms", "duration_ms"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    resolve_hydraulic_porosity(args)
    resolve_coronary_venous_share(args)
    padding = replay_padding_m(args)
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Connected flow qualification requires CUDA")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Preserve previous runs; choose a new empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    profile_capture = getattr(args, "profile_last_interval", False)
    nvtx_enabled = getattr(args, "profile_nvtx", False) or profile_capture
    follow = getattr(args, "follow", False)
    follower = envelope = None
    if follow:
        from cardioforger.flow.replay_follow import FollowedSource

        _check_follow_arguments(args)
        follower = FollowedSource(
            args.source,
            poll_s=getattr(args, "follow_poll_s", 1.0),
            timeout_s=getattr(args, "follow_timeout_s", 900.0),
        )
        follower.wait(lambda source: source.frames > 0)
        follower.require_beyond(follower.chunks[0]["t_first"] + args.start_offset_ms / 1000)
        # One BeatRecord view over the committed chunks; extended while stepping.
        beat = follower.record()
    else:
        # One BeatRecord feeds the wall motion, the port flows and the leaflet source.
        beat = open_source_run(args.source)
    # The audit needs the unselected motion law; with port tubes it stays in the foreground.
    # A follower audits the final source at the end instead (no worker, no early audit).
    background = not (
        getattr(args, "foreground_setup_checks", False)
        or getattr(args, "port_extension_mm", 0.0)
        or getattr(args, "port_extension_spec", None)
        or follow
    )
    validate_now = not background and not follow
    unvalidated = replay = prepare_connected_replay(
        args.source,
        case_path=args.case,
        include_aortic_root=args.aortic_root,
        boundary_path=getattr(args, "boundary_geometry", None),
        fluid_domain=getattr(args, "fluid_domain", None),
        record=beat,
        validate=validate_now,
    )
    source_motion = getattr(args, "source_motion", "hermite")
    replay = select_source_motion(replay, source_motion)
    both = getattr(args, "heart", "left") == "both"
    source_flow = getattr(args, "source_flow", "interpolated")
    if source_flow == "interval-endpoint" and both:
        raise ValueError(
            "Interval-endpoint flux is qualified only for coarse left-heart source flows"
        )
    from cardioforger.flow.replay_flux import select_source_flow

    replay = select_source_flow(replay, source_flow, args.source)
    overrides = (
        json.loads(args.port_extension_spec) if getattr(args, "port_extension_spec", None) else {}
    )
    unknown_sides = set(overrides) - {"left", "right"}
    if unknown_sides:
        raise ValueError(
            f"Port extension spec sides must be left/right, got {sorted(unknown_sides)}"
        )
    if overrides.get("right") and not both:
        raise ValueError("Right-heart port extensions need --heart both")
    extension_report = {}
    right = right_profile = None
    if both:
        unvalidated_right = prepare_right_heart_replay(
            args.source, case_path=args.case, record=beat, validate=validate_now
        )
        right = select_source_motion(unvalidated_right, source_motion)
        if len(right.times_s) != len(replay.times_s) or not np.allclose(
            right.times_s, replay.times_s, rtol=0, atol=1e-12
        ):
            raise ValueError("Left and right replays must use the same accepted source frames")
    sides = {"left": replay, "right": right}
    requested, explicit, fit_report = {}, {}, {}
    for side, original in sides.items():
        if original is not None:
            requested[side], explicit[side] = resolve_port_extensions(
                original,
                length_mm=getattr(args, "port_extension_mm", 0.0),
                overrides=overrides.get(side),
            )
    if any(requested.values()):
        if getattr(args, "port_extension_fit", True):
            automatic = {
                side: {g: e for g, e in ports.items() if g not in explicit[side]}
                for side, ports in requested.items()
            }
            fitted, fit_report = fit_port_extensions(
                {side: rep for side, rep in sides.items() if rep is not None},
                automatic,
                clearance_m=getattr(args, "port_extension_clearance_mm", 4.0) / 1000,
                search_axes=getattr(args, "port_extension_search_axis", False),
            )
            for side, ports in requested.items():
                fitted.setdefault(side, {}).update(
                    {g: e for g, e in ports.items() if g in explicit[side]}
                )
            requested = fitted
        for side, original in list(sides.items()):
            if original is None or not requested.get(side):
                continue
            extended = extend_ports(original, requested[side])
            inside = extension_clearance(original, extended, frames=range(len(extended.times_s)))
            if any(inside.values()):
                raise ValueError(
                    f"{side}-heart port tubes enter the original fluid domain "
                    f"(frames with nodes inside: { {k: v for k, v in inside.items() if v} }); "
                    "shorten or remove them (--port-extension-mm / --port-extension-spec)"
                )
            sides[side] = extended
            extension_report[side] = {
                str(g): value.length_m * 1000 for g, value in requested[side].items()
            }
    replay, right = sides["left"], sides["right"]
    if both and extension_report:
        crossing = cross_heart_clearance(replay, right, frames=range(len(replay.times_s)))
        if any(crossing.values()):
            raise ValueError(f"Left/right heart geometry intersects after port tubes: {crossing}")
    for port, entry in fit_report.items():
        print(
            json.dumps(
                {"port_extension": port, **{k: v for k, v in entry.items() if k != "axis_vector"}}
            ),
            flush=True,
        )
    prepared = output / "prepared-connected-boundary.npz"
    worker = None
    if background:
        worker = ReplaySetupWorker(
            output,
            [
                ("left", prepared.name, unvalidated, replay),
                *(
                    [("right", "prepared-right-heart-boundary.npz", unvalidated_right, right)]
                    if both
                    else []
                ),
            ],
            save=save_connected_replay,
        )
    elif not follow:
        save_connected_replay(prepared, replay)
    # After the fork: the worker never inherits a CUDA context.
    torch.cuda.set_device(args.device)
    profile = prepare_connected_cap_profile(replay)
    profile_path = output / "cap-profile.npz"
    save_rim_cap_profile(profile_path, profile)
    if both:
        if not background and not follow:
            save_connected_replay(output / "prepared-right-heart-boundary.npz", right)
        right_profile = prepare_connected_cap_profile(right)
        save_rim_cap_profile(output / "cap-profile-right.npz", right_profile)
    start = float(replay.times_s[0] + args.start_offset_ms / 1000)
    # A follower knows only the target end; the finished-record rule min(last, target) is
    # applied when the followed record completes (replay_follow.certain_stamps).
    target_end = start + args.duration_ms / 1000
    end = min(float(replay.times_s[-1]), target_end)
    if start < replay.times_s[0] or start > replay.times_s[-1] or end <= start:
        raise ValueError("Requested interval must lie inside the saved source history")
    stamps = None if follow else output_times(replay.times_s, start, end, args.field_interval_ms)
    spacing = args.spacing_mm / 1000
    if getattr(args, "envelope_from", None) is not None:
        from cardioforger.flow import replay_follow

        envelope = replay_follow.reference_envelope(
            args,
            both=both,
            leaflet_names={v: k for k, v in LEAFLET_NAMES.items()},
            padding_m=padding,
        )
        replay_follow.check_reference(envelope, replay)
        replay_follow.check_box(
            envelope, spacing, replay_follow.boundary_points((replay, right)), replay.times_s
        )
        origin, shape = envelope["origin"], envelope["shape"]
    else:
        points = replay.source_positions_m[:, np.unique(replay.boundary_triangles)]
        if both:
            points = np.concatenate(
                (points, right.source_positions_m[:, np.unique(right.boundary_triangles)]), axis=1
            )
        origin = points.min(axis=(0, 1)) - padding
        extent = points.max(axis=(0, 1)) + padding - origin
        shape = tuple(next_fast_len(math.ceil(length / spacing)) for length in extent)
    grid_report = {
        "shape": shape,
        "origin_corner_m": np.asarray(origin).tolist(),
        "spacing_m": spacing,
        "padding_mm": (padding * 1000).tolist(),
        "box": "bounding box of every replayed boundary node plus padding_mm per axis"
        if envelope is None
        else "the --envelope-from reference box (its boundary nodes plus padding_mm per axis)",
    }
    wall_cells = getattr(args, "wall_marker_spacing_cells", 0.0)
    wall_spacing = wall_cells * spacing if wall_cells > 0 else None
    # Interval geometry checks (the default) replay each substep's wall geometry and marker
    # construction from one CUDA graph; substep checks keep the eager construction.
    geometry_checks = getattr(args, "geometry_checks", "substep")
    boundary = ConnectedDeviceBoundary(
        replay,
        profile,
        spacing_m=spacing,
        device=args.device,
        dtype=getattr(torch, args.precision),
        wall_marker_spacing_m=wall_spacing,
        geometry_checks=geometry_checks,
        sample_graph=geometry_checks == "interval",
    )
    if both:
        right_boundary = ConnectedDeviceBoundary(
            right,
            right_profile,
            spacing_m=spacing,
            device=args.device,
            dtype=getattr(torch, args.precision),
            wall_marker_spacing_m=wall_spacing,
            geometry_checks=geometry_checks,
            sample_graph=geometry_checks == "interval",
            coronary_groups=tuple(
                g for g in right.external_group_ids if g >= FIRST_STUB_INLET_GROUP_ID
            ),
            coronary_venous_share=args.coronary_venous_share,
        )
        boundary = CombinedHeartBoundary(boundary, right_boundary)
    else:
        boundary = CombinedHeartBoundary(boundary)
    combined = boundary  # the follower extends its device histories
    leaflet_histories = None
    leaflet_selection = None
    if getattr(args, "leaflet_directory", None) is not None:
        if not args.aortic_root:
            raise ValueError("Shared AV leaflet replay requires the aortic-root domain")
        from cardioforger.flow.leaflet_flow_boundary import (
            LeafletFlowBoundary,
            LinearLeafletHistory,
        )

        if getattr(args, "leaflet_initial_state", None) is not None:
            raise ValueError(
                "--leaflet-initial-state is no longer read: a unified beat record carries the "
                "live shell pose at its first frame"
            )
        records = _select_leaflet_records(beat, args, both, right)
        leaflet_selection = {"included": list(records)}
        if source_motion == "linear":
            try:
                matched = validate_shared_linear_clocks(replay.times_s, records, start, end)
            except ValueError as error:
                _write_json(
                    output / "leaflet-clock-preflight.json",
                    {
                        "status": "rejected",
                        "source_motion": source_motion,
                        "error": str(error),
                    },
                )
                raise
            _write_json(
                output / "leaflet-clock-preflight.json",
                {
                    "status": "matched-native-clocks",
                    "source_motion": source_motion,
                    "valves": matched,
                },
            )
        else:
            _write_json(
                output / "leaflet-clock-preflight.json",
                {
                    "status": "diagnostic-mixed-derivatives",
                    "source_motion": source_motion,
                    "limits": (
                        "Hermite source velocities and linear leaflet rates may disagree "
                        "even at native clocks; no shared derivative qualification"
                    ),
                },
            )
        leaflet_histories = {
            name: LinearLeafletHistory(
                record,
                device=args.device,
                clock_reference_s=replay.times_s if source_motion == "linear" else None,
            )
            for name, record in records.items()
        }
        if envelope is not None:
            for name, history in leaflet_histories.items():
                bound = envelope["edge_bounds"][name]
                if np.shape(bound) != np.shape(history.edge_length_bound_m):
                    raise ValueError(f"--envelope-from has another {name} shell mesh")
                if np.any(history.edge_length_bound_m > bound):
                    raise ValueError(
                        f"{name} leaflet edges of the source exceed the --envelope-from edge "
                        "envelope; raise --envelope-edge-allowance or use another reference"
                    )
                history.edge_length_bound_m = bound
                history.metadata["edge_envelope"] = (
                    f"per-face maximum of {envelope['reference']} times "
                    f"{envelope['edge_allowance']} (--envelope-from)"
                )
        from cardioforger.flow.leaflet_domain import leaflet_domain_report

        domain_reports = []
        preflight_ms = getattr(args, "leaflet_domain_preflight_every_ms", 0.0)
        audit_stamps = _domain_audit_stamps(replay.times_s, start, end, preflight_ms, args)
        domain_policy = getattr(args, "leaflet_domain_policy", "refuse")
        if follow:
            pass  # screened over the final source after stepping (park policy only)
        elif worker is not None and domain_policy == "park":
            # The park policy never stops on this screen, so nothing waits for it. The poses
            # come from the same GPU boundary as below; only the screen moves to the worker.
            screened = {}
            for index, stamp in enumerate(audit_stamps):
                screened[f"left_{index}"] = boundary.source_pose(stamp)[0].cpu().numpy()
                if {"TV", "PV"} & set(leaflet_histories):
                    screened[f"right_{index}"] = boundary.right_source_pose(stamp)[0].cpu().numpy()
                for name, history in leaflet_histories.items():
                    screened[f"{name}_{index}"] = history.sample(stamp)[0].cpu().numpy()
            for name, history in leaflet_histories.items():
                screened[f"{name}_triangles"] = np.asarray(history.triangles)
                screened[f"{name}_fixed"] = np.asarray(history.fixed_vertex_ids, dtype=int)
                screened[f"{name}_thickness"] = np.asarray(history.triangle_thickness_m)
            worker.leaflet_domain(
                {
                    "stamps": audit_stamps,
                    "valves": list(leaflet_histories),
                    "every_ms": preflight_ms,
                },
                screened,
            )
        else:
            for stamp in audit_stamps:
                pose = boundary.source_pose(stamp)[0].cpu().numpy()
                right_pose = (
                    boundary.right_source_pose(stamp)[0].cpu().numpy()
                    if {"TV", "PV"} & set(leaflet_histories)
                    else None
                )
                for name, history in leaflet_histories.items():
                    vertices = history.sample(stamp)[0].cpu().numpy()
                    side = name in ("TV", "PV")
                    audit = leaflet_domain_report(
                        right_pose if side else pose,
                        right.boundary_triangles if side else replay.boundary_triangles,
                        vertices,
                        history.triangles,
                        fixed_vertex_ids=history.fixed_vertex_ids,
                        triangle_thickness_m=history.triangle_thickness_m,
                    )
                    domain_reports.append({"time_s": stamp, "valve": name, **audit})
            _write_json(
                output / "leaflet-domain-preflight.json",
                {
                    "every_ms": preflight_ms,
                    "status": "withheld"
                    if any(not r["shared_domain_supported"] for r in domain_reports)
                    else "centroid-screen-passed",
                    "samples": domain_reports,
                },
            )
        if (
            any(not r["shared_domain_supported"] for r in domain_reports)
            and not getattr(args, "diagnostic_allow_outside_leaflets", False)
            and domain_policy != "park"
        ):
            raise ValueError(
                "Accepted leaflet triangles extend outside the connected fluid domain; "
                "see leaflet-domain-preflight.json"
            )
        leaflet_cells = getattr(args, "leaflet_marker_spacing_cells", 0.5)
        boundary = LeafletFlowBoundary(
            boundary,
            leaflet_histories,
            spacing_m=spacing,
            dtype=getattr(torch, args.precision),
            marker_spacing_m=None if leaflet_cells == 0.5 else leaflet_cells * spacing,
            wall_exclusion_m=getattr(args, "leaflet_wall_exclusion_cells", 0.0) * spacing,
            exclusion_time_s=start,
            treatment=getattr(args, "leaflet_treatment", "constraint"),
            penalty_scale=getattr(args, "leaflet_penalty_scale", 1.5),
            penalty_iterations=getattr(args, "leaflet_penalty_iterations", 1),
            domain_policy="park" if domain_policy == "park" else "off",
            domain_surface=(
                _union_domain_surface(boundary, replay.boundary_triangles, right.boundary_triangles)
                if {"TV", "PV"} & set(leaflet_histories)
                else _domain_surface(boundary, replay.boundary_triangles)
            ),
            park_wall_m=getattr(args, "leaflet_park_wall_cells", 0.5) * spacing,
            coaptation=getattr(args, "leaflet_coaptation", "off"),
            coaptation_distance_m=getattr(args, "leaflet_coaptation_cells", 1.0) * spacing,
            coaptation_ramp_m=getattr(args, "leaflet_coaptation_ramp_cells", 0.0) * spacing,
            cusp_ids=_cusp_ids(beat, leaflet_histories)
            if getattr(args, "leaflet_coaptation", "off") == "merge"
            or getattr(args, "leaflet_penalty_coaptation_cells", 0.0) > 0
            else None,
            penalty_coaptation_m=getattr(args, "leaflet_penalty_coaptation_cells", 0.0) * spacing,
            penalty_porosity=getattr(args, "leaflet_penalty_porosity", None),
            penalty_closing_speed=getattr(args, "leaflet_penalty_closing_speed", 0.0),
            hydraulic_porosity=(
                _hydraulic_porosity(beat, leaflet_histories, args.leaflet_hydraulic_porosity)
                if args.leaflet_hydraulic_porosity > 0
                else None
            ),
        )
    boundary.profile_ranges = nvtx_enabled
    solver = VorticalFlow(
        shape,
        origin,
        spacing,
        device=args.device,
        dtype=getattr(torch, args.precision),
        numerical_policy=getattr(args, "numerical_policy", None),
        max_timestep_s=args.max_dt_ms / 1000,
        boundary_max_iterations=args.boundary_iterations,
        boundary_regularization=args.boundary_regularization,
        boundary_rtol=args.boundary_rtol,
        boundary_preconditioner=args.boundary_preconditioner,
        boundary_initial_guess=getattr(args, "boundary_initial_guess", "projected-guarded"),
        boundary_guess_vectors=getattr(args, "boundary_guess_vectors", 8),
        interpolation_kernel="cbs4-3",
        max_actual_cfl=args.max_actual_cfl,
        cfl=getattr(args, "cfl", 0.35),
        boundary_atol_m_s=getattr(args, "boundary_atol", 1e-6),
        boundary_tolerance_mode=getattr(args, "boundary_tolerance_mode", "absolute"),
        boundary_relative_tolerance=getattr(args, "boundary_relative_tolerance", 1e-4),
        boundary_spectral_vectors=getattr(args, "boundary_spectral_vectors", 0),
        boundary_spectral_keep=getattr(args, "boundary_spectral_keep", 96),
        boundary_guess_acceptance=getattr(args, "boundary_guess_acceptance", "residual"),
        profile_ranges=nvtx_enabled,
        pcg_cuda_graph=getattr(args, "pcg_execution", "graph") == "graph",
        # The explicit RK3 stages of every substep replay from one CUDA graph; CBS marker
        # finiteness/margin flags are ORed on the device and raised once per output interval.
        explicit_cuda_graph=True,
        deferred_marker_checks=True,
        pcg_block=getattr(args, "pcg_block_size", 8),
    )
    solver.time_s = start
    patches = []
    try:
        initial_markers = boundary.sample(start)
        initial_field = getattr(args, "initial_field", None)
        if initial_field is not None:
            # Diagnostic restart: a saved (cropped) field of a run on the same grid; the
            # region outside the crop starts at rest, then the usual projected correction.
            with np.load(initial_field, allow_pickle=False) as saved:
                lower = saved["crop_lower_index"]
                expected = np.asarray(origin) + spacing / 2 + lower * spacing
                if tuple(saved["full_grid_shape"]) != tuple(solver.shape) or not np.allclose(
                    saved["origin_m"], expected, rtol=0, atol=1e-9
                ):
                    raise ValueError("--initial-field must come from a run on the same grid")
                if abs(float(saved["time_s"]) - start) > 1e-9:
                    raise ValueError("--initial-field time must equal the replay start")
                full = np.zeros((3, *solver.shape), dtype=np.float32)
                crop = saved["velocity_m_s"]
                window = tuple(
                    slice(int(a), int(a) + n) for a, n in zip(lower, crop.shape[1:], strict=True)
                )
                full[(slice(None), *window)] = crop
            solver.set_velocity(full)
        if getattr(boundary, "row_policy_log", None):
            _write_json(output / "leaflet-row-policy.json", {"clocks": boundary.row_policy_log})
        initialization = solver.initialize_boundary(initial_markers)
        if getattr(args, "valve_patch_spacing_mm", 0.0) > 0:
            if leaflet_histories is None:
                raise ValueError("Valve patches require --leaflet-directory")
            from cardioforger.flow.valve_patch import ValvePatch

            for name in [v.strip() for v in args.valve_patches.split(",") if v.strip()]:
                history = leaflet_histories[name]
                vertices = history.sample(start)[0]
                fixed = history.fixed_vertex_ids
                center = (vertices[fixed] if len(fixed) else vertices).mean(0)
                patch = ValvePatch(
                    name,
                    solver,
                    center,
                    half_width_m=args.valve_patch_half_width_mm / 1000,
                    spacing_m=args.valve_patch_spacing_mm / 1000,
                    initial_markers=initial_markers,
                    leaflets=list(leaflet_histories.items()),
                    leaflet_treatment=getattr(args, "leaflet_treatment", "constraint"),
                    penalty_scale=getattr(args, "leaflet_penalty_scale", 1.5),
                    penalty_iterations=getattr(args, "leaflet_penalty_iterations", 1),
                )
                patch.initialization = patch.initialize(initial_markers)
                patches.append(patch)

            def advance_patches(begin, finish, markers):
                for patch in patches:
                    patch(begin, finish, markers)

            solver.substep_callback = advance_patches
        substep_log = getattr(args, "substep_log", None)
        if substep_log is not None:
            inner_callback = solver.substep_callback
            log_path = Path(substep_log)
            near_centre = None
            if leaflet_histories is not None and "MV" in leaflet_histories:
                history = leaflet_histories["MV"]
                vertices = history.sample(start)[0]
                fixed = history.fixed_vertex_ids
                near_centre = (vertices[fixed] if len(fixed) else vertices).mean(0)

            def log_substep(begin, finish, markers):
                if inner_callback is not None:
                    inner_callback(begin, finish, markers)
                report = solver.last_boundary_solve or {}
                speed = solver.cell_center_velocity_m_s().norm(dim=0)
                values = [speed.max()]
                if near_centre is not None:
                    centre = (
                        (near_centre.to(solver.dtype) - solver.origin_m) / solver.spacing_m
                    ).long()
                    radius = math.ceil(0.010 / spacing)
                    box = tuple(slice(max(int(c) - radius, 0), int(c) + radius + 1) for c in centre)
                    values.append(speed[box].max())
                flat = int(speed.argmax())
                index = np.unravel_index(flat, tuple(speed.shape))
                chi = getattr(solver, "last_penalty", None)
                chi_here = None
                if chi is not None:
                    chi_here = float(chi["chi"][(slice(None), *index)].max())
                values = torch.stack(values).tolist()
                record = {
                    "max_speed_index": [int(i) for i in index],
                    "max_speed_position_m": (
                        solver.origin_m
                        + solver.spacing_m * torch.tensor(index, device=speed.device)
                    ).tolist(),
                    "penalty_chi_at_max": chi_here,
                    "t0_s": begin,
                    "t1_s": finish,
                    "dt_s": finish - begin,
                    "iterations": report.get("iterations"),
                    "regularized_residual_rms_m_s": report.get("regularized_residual_rms_m_s"),
                    "tolerance_m_s": report.get("regularized_tolerance_m_s"),
                    "zero_restart": report.get("previous_guess_restarted_zero"),
                    "reliable_restarts": report.get("reliable_residual_restarts"),
                    "normal_only_error_max_m_s": report.get("normal_only_error_max_m_s"),
                    "max_speed_m_s": values[0],
                    "max_speed_within_10mm_of_mv_m_s": values[1] if len(values) > 1 else None,
                }
                with log_path.open("a") as log:
                    log.write(json.dumps(record) + "\n")

            solver.substep_callback = log_substep
    except (Exception, KeyboardInterrupt) as error:
        if worker is not None:
            worker.cancel()
        _write_json(
            output / "metrics.json",
            {
                "complete": False,
                "stage": "initialization",
                "numerical_policy": solver.numerical_policy_snapshot(),
                "failure": {"state_time_s": start, "error": str(error) or type(error).__name__},
                "arguments": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                    if key != "numerical_policy"
                },
                "source_provenance": replay.provenance,
                "boundary_metadata": boundary.metadata,
                "grid": grid_report,
                "setup_wall_seconds": time.perf_counter() - started,
                "executed_module_sha256": {
                    name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for name, path in executed_modules().items()
                },
            },
        )
        raise
    report = {
        "numerical_policy": solver.numerical_policy_snapshot(),
        "scope": (
            "Connected prescribed-wall left plus right heart viscous 3D flow qualification"
            if both
            else "Connected prescribed-wall left-heart viscous 3D flow qualification"
        ),
        "heart": "both" if both else "left",
        "source_motion": source_motion,
        "source_flow": source_flow,
        "source_content_fingerprint": None if worker or follow else replay.content_fingerprint(),
        "replay_derivative_contract": (
            "Matched native-clock piecewise-linear source walls and material leaflets"
            if source_motion == "linear" and leaflet_histories
            else "Hermite source velocities; linear leaflet rates are diagnostic only"
            if leaflet_histories
            else "Source wall law only; no material leaflet histories"
        ),
        "port_extensions_mm": extension_report,
        "port_extension_fit": fit_report,
        "aortic_root_included": args.aortic_root,
        "resolved_aortic_leaflets": False,
        "aortic_leaflet_constraints": leaflet_histories is not None,
        "fluid_domain_connected": True,
        "mitral_section_flow_is_prescribed": False,
        "resolved_two_way_fluid_structure_coupling": False,
        "resolved_mitral_leaflets": False,
        "mitral_leaflet_constraints": leaflet_histories is not None,
        "tricuspid_leaflet_constraints": bool(leaflet_histories and "TV" in leaflet_histories),
        "pulmonary_leaflet_constraints": bool(leaflet_histories and "PV" in leaflet_histories),
        "leaflet_selection": leaflet_selection,
        "pulmonary_cusps": (
            "recorded shell cusps constrain the right domain (trunk lumen 178, port 177)"
            if leaflet_histories and "PV" in leaflet_histories
            else "recorded shell beyond the pulmonary port; outside the replay domain"
            if leaflet_histories is not None and "pulmonary" in beat.static.shells
            else None
        ),
        "leaflet_impermeability_qualified": False,
        "leaflet_boundary": boundary.metadata if leaflet_histories is not None else None,
        "connector_assumption": (
            "Native solid material37 block space is reclassified as an assumed fluid connector "
            "for this replay only; source mechanics is unchanged. "
            + (
                "Actual material leaflet constraints."
                if leaflet_histories
                else "Valve-free passage."
            )
        ),
        "right_connector": (
            None
            if not both
            else "RA-RV ring lumen constrained by the recorded tricuspid shell leaflets"
            if leaflet_histories and "TV" in leaflet_histories
            else "Valve-free RA-RV passage (assumed fluid connector)"
        ),
        "pressure_scope": (
            "Periodic zero-mean projection pressure; no pressure convergence or independent "
            "source-pressure agreement claim"
        ),
        "source": str(args.source.resolve()),
        "source_provenance": replay.provenance,
        "right_heart_provenance": right.provenance if both else None,
        "device": torch.cuda.get_device_name(args.device),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "numerical_policy"
        },
        "grid": grid_report,
        "prepared_sha256": None
        if worker or follow
        else hashlib.sha256(prepared.read_bytes()).hexdigest(),
        "boundary_profile_path": str(profile_path),
        "boundary_profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        "initialization": initialization,
        "initialization_scope": (
            "Minimum-norm constraint of zero velocity; no developed-flow history"
        ),
        "steps": [],
        "complete": False,
        "setup_wall_seconds": time.perf_counter() - started,
        "profiling_scope": (
            "Final saved output interval and its audit/export only; no graph or solver changes"
            if profile_capture
            else "No CUDA profiler capture requested"
        ),
    }
    report["executed_module_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in executed_modules().items()
    }
    if envelope is not None:
        from cardioforger.flow import replay_follow

        report["envelope"] = replay_follow.envelope_report(envelope)
        report["executed_module_sha256"]["replay_follow.py"] = hashlib.sha256(
            Path(replay_follow.__file__).read_bytes()
        ).hexdigest()
    follow_stats = {"extensions": 0, "rebuild_s": 0.0, "frames_at_start": len(replay.times_s)}

    def extend_source():
        """Wait for newly committed heart frames and append them to every device history.

        The replay arrays are rebuilt from the longer record by the same preparation as the
        setup, then required to extend the current ones bit for bit (static topology,
        clocks, positions, velocities, port flows, leaflet surfaces)."""
        nonlocal beat, replay, right, unvalidated, unvalidated_right
        from cardioforger.flow import replay_follow

        if not follower.wait_for_more():
            return False
        began = time.perf_counter()
        beat = follower.record()
        new_unvalidated = prepare_connected_replay(
            args.source,
            case_path=args.case,
            include_aortic_root=args.aortic_root,
            boundary_path=getattr(args, "boundary_geometry", None),
            record=beat,
            validate=False,
        )
        new_left = select_source_motion(new_unvalidated, source_motion)
        replay_follow.check_extension(replay, new_left, "left")
        new_right = new_unvalidated_right = None
        if both:
            new_unvalidated_right = prepare_right_heart_replay(
                args.source, case_path=args.case, record=beat, validate=False
            )
            new_right = select_source_motion(new_unvalidated_right, source_motion)
            replay_follow.check_extension(right, new_right, "right")
        count = len(replay.times_s)
        replay_follow.check_box(
            envelope,
            spacing,
            replay_follow.boundary_points((new_left, new_right), slice(count, None)),
            new_left.times_s[count:],
        )
        replay_follow.extend_device_boundary(combined.left, replay, new_left)
        if both:
            replay_follow.extend_device_boundary(combined.right, right, new_right)
        combined.times = combined.left.times
        if leaflet_histories is not None:
            boundary.times = combined.times
            records = _select_leaflet_records(beat, args, both, new_right)
            if set(records) != set(leaflet_histories):
                raise replay_follow.FollowError("The followed leaflet selection changed")
            for name, history in leaflet_histories.items():
                fresh = LinearLeafletHistory(
                    records[name],
                    device=args.device,
                    clock_reference_s=new_left.times_s if source_motion == "linear" else None,
                )
                replay_follow.extend_leaflet_history(history, fresh, name)
            if source_motion == "linear":
                validate_shared_linear_clocks(
                    new_left.times_s, records, start, min(target_end, new_left.times_s[-1])
                )
        replay, right = new_left, new_right
        unvalidated, unvalidated_right = new_unvalidated, new_unvalidated_right
        follow_stats["extensions"] += 1
        follow_stats["rebuild_s"] += time.perf_counter() - began
        return True

    def followed_stamps():
        """Output clocks as the followed record makes them certain (see certain_stamps)."""
        from cardioforger.flow.replay_follow import FollowError, certain_stamps

        done = []
        while True:
            stamps_now, final = certain_stamps(
                replay.times_s,
                start,
                target_end,
                args.field_interval_ms,
                final=follower.final and follower.status == "complete",
            )
            if not np.array_equal(stamps_now[: len(done)], done):
                raise FollowError("Followed output clocks changed after they were stepped")
            if len(stamps_now) > len(done):
                done.append(float(stamps_now[len(done)]))
                yield done[-1]
            elif final:
                return
            else:
                # More frames, or the record completed (then the next pass is final).
                extend_source()

    exporter = ThreadPoolExecutor(max_workers=1)
    pending = []

    def blood_mask(positions, positions_right):
        """Blood cells of the grid at one clock (left plus right heart surfaces)."""
        cell_origin = origin + spacing / 2
        if getattr(args, "mask_backend", "cpu") == "cuda":
            from cardioforger.flow.mask_cuda import grid_mask

            mask = grid_mask(
                positions,
                replay.boundary_triangles,
                shape,
                cell_origin,
                spacing,
                device=args.device,
            )
            if both:
                mask = mask | grid_mask(
                    positions_right,
                    right.boundary_triangles,
                    shape,
                    cell_origin,
                    spacing,
                    device=args.device,
                )
            return mask
        locator = SurfaceLocator(positions, replay.boundary_triangles, replay.boundary_group_ids)
        mask = locator.grid_mask(shape, cell_origin, spacing)
        if both:
            right_locator = SurfaceLocator(
                positions_right, right.boundary_triangles, right.boundary_group_ids
            )
            mask = mask | right_locator.grid_mask(shape, cell_origin, spacing)
        return mask

    def export_interval(
        stamp,
        positions,
        positions_right,
        centered,
        curl,
        velocity,
        metrics,
        audit,
        phases,
        leaflet_arrays,
    ):
        phase_started = time.perf_counter()
        with region("fluid.export.mask_and_diagnostics", nvtx_enabled):
            cell_origin = origin + spacing / 2
            mask = blood_mask(positions, positions_right)
        phases["mask_and_diagnostics"] = time.perf_counter() - phase_started
        metrics.update(
            {
                "source_time_s": stamp,
                "dense_surface": audit,
                "kinetic_energy_blood_j": float(
                    0.5 * solver.density_kg_m3 * (centered[:, mask] ** 2).sum() * spacing**3
                ),
                "vorticity_blood_rms_s_inv": float(
                    np.sqrt(np.mean(np.sum(curl[:, mask] ** 2, axis=0)))
                ),
                "voxel_blood_volume_ml": float(mask.sum() * spacing**3 * 1e6),
            }
        )
        field = f"flow-{'FH' if both else 'LH'}-{round(stamp * 1000):06d}.npz"
        crop_points = positions[np.unique(replay.boundary_triangles)]
        right_arrays = {}
        if both:
            crop_points = np.concatenate(
                (crop_points, positions_right[np.unique(right.boundary_triangles)])
            )
            right_arrays = {
                "right_source_position_m": positions_right,
                "right_source_triangles": right.boundary_triangles,
                "right_source_group_ids": right.boundary_group_ids,
                "right_original_tv_triangles_rv": right.original_mv_triangles[0],
                "right_original_tv_triangles_ra": right.original_mv_triangles[1],
            }
        phase_started = time.perf_counter()
        with region("fluid.export.field", nvtx_enabled):
            save = np.savez_compressed if getattr(args, "compress_fields", False) else np.savez
            grid_arrays = field_grid_arrays(
                velocity, mask, cell_origin, spacing, crop_points=crop_points
            )
            storage = {}
            if getattr(args, "field_dtype", "float32") == "float16":
                grid_arrays["velocity_m_s"] = grid_arrays["velocity_m_s"].astype(np.float16)
                storage["velocity_storage"] = (
                    "float16 rounding of the float32 solver face velocity (export only)"
                )
            arrays = dict(
                time_s=stamp,
                **grid_arrays,
                **storage,
                velocity_layout="mac-lower-faces",
                interpolation_kernel="cbs4-3",
                source_position_m=positions,
                source_triangles=replay.boundary_triangles,
                source_group_ids=replay.boundary_group_ids,
                **(
                    {"original_mv_triangles": replay.original_mv_triangles}
                    if len(replay.original_mv_triangles[0]) == len(replay.original_mv_triangles[1])
                    else {
                        "original_mv_triangles_lv": replay.original_mv_triangles[0],
                        "original_mv_triangles_la": replay.original_mv_triangles[1],
                    }
                ),
                **right_arrays,
                **leaflet_arrays,
            )
            # Constants (boundary/leaflet topology, thickness) once in flow-static.npz;
            # the per-clock file keeps only what changes (replay_fields.py).
            static, per_step = split_static(arrays)
            if "static" not in static_written:
                write_static(output, static)
                static_written["static"] = static
            elif set(static) != set(static_written["static"]) or any(
                not np.array_equal(static[k], static_written["static"][k]) for k in static
            ):
                raise RuntimeError("A replay constant changed between fields; refusing to merge")
            if getattr(args, "field_format", "npz") == "zarr":
                if "writer" not in zarr_state:
                    from cardioforger.flow.replay_zarr import ReplayZarrWriter

                    zarr_state["writer"] = ReplayZarrWriter(output, group="FH" if both else "LH")
                zarr_state["writer"].add(round(stamp * 1000), per_step)
            else:
                save(output / field, **per_step)
        phases["field_export"] = time.perf_counter() - phase_started
        metrics["phase_wall_seconds"] = phases
        metrics["field_file"] = field
        report["steps"].append(metrics)
        report["wall_seconds"] = time.perf_counter() - started
        _write_json(output / "metrics.json", report)
        print(
            json.dumps(
                {
                    "time_s": stamp,
                    "elapsed_s": report["wall_seconds"],
                    "wall_normal_rms_m_s": audit.get("wall_normal_rms_m_s"),
                    "connected": True,
                    "mitral_flow_prescribed": False,
                }
            ),
            flush=True,
        )

    capturing = False
    static_written = {}
    zarr_state = {}
    try:
        for index, stamp in enumerate(followed_stamps() if follow else stamps):
            if profile_capture and index == len(stamps) - 1:
                torch.cuda.profiler.start()
                capturing = True
                torch.cuda.nvtx.range_push("fluid.measured_interval")
                report["profile_window_source_time_s"] = [solver.time_s, float(stamp)]
            phase_started = time.perf_counter()
            audit_boundary = boundary
            if source_flow == "interval-endpoint" and stamp > solver.time_s + 1e-10:
                from cardioforger.flow.replay_flux import (
                    advance_native_intervals,
                    boundary_for_native_interval,
                )

                metrics, audit_boundary = advance_native_intervals(
                    solver,
                    float(stamp - solver.time_s),
                    replay.times_s,
                    lambda interval: boundary_for_native_interval(boundary, interval),
                )
            else:
                metrics = (
                    solver.advance(float(stamp - solver.time_s), boundary=boundary.sample)
                    if stamp > solver.time_s + 1e-10
                    else solver.diagnostics()
                )
            phases = {"advance": time.perf_counter() - phase_started}
            phase_started = time.perf_counter()
            audit = audit_boundary.dense_audit(solver, float(stamp), order=4)
            phases["dense_audit"] = time.perf_counter() - phase_started
            phase_started = time.perf_counter()
            with region("fluid.export.snapshot", nvtx_enabled):
                positions, _, _ = audit_boundary.source_pose(float(stamp))
                positions = positions.cpu().numpy()
                positions_right = (
                    audit_boundary.right_source_pose(float(stamp))[0].cpu().numpy()
                    if both
                    else None
                )
                centered = solver.cell_center_velocity_m_s().cpu().numpy()
                curl = solver.vorticity_s_inv().cpu().numpy()
                velocity = solver.velocity.cpu().numpy()
                leaflet_arrays = {}
                if leaflet_histories:
                    for name, history in audit_boundary.histories.items():
                        vertices, rate = history.sample(float(stamp))
                        leaflet_arrays.update(
                            {
                                f"leaflet_{name}_position_m": vertices.cpu().numpy(),
                                f"leaflet_{name}_velocity_m_s": rate.cpu().numpy(),
                                f"leaflet_{name}_triangles": history.triangles,
                                f"leaflet_{name}_triangle_thickness_m": (
                                    history.triangle_thickness_m
                                ),
                            }
                        )
            phases["snapshot"] = time.perf_counter() - phase_started
            if patches:
                phase_started = time.perf_counter()
                patch_reports = {}
                for patch in patches:
                    patch_reports[patch.name] = {
                        **patch.summary(),
                        "leaflet_dense_audit": patch.leaflet_audit()
                        if patch.failure is None
                        else None,
                    }
                    if patch.failure is None:
                        torch.save(
                            {
                                "time_s": float(stamp),
                                "origin_corner_m": patch.solver.origin_m.tolist(),
                                "spacing_m": patch.spacing_m,
                                "cell_center_velocity_m_s": patch.solver.cell_center_velocity_m_s()
                                .cpu()
                                .half(),
                            },
                            output / f"patch-{patch.name}-{round(stamp * 1000):06d}.pt",
                        )
                metrics["valve_patches"] = patch_reports
                phases["valve_patches"] = time.perf_counter() - phase_started
            # CPU-only mask, diagnostics and compression run while the GPU advances the
            # next interval. One worker keeps the files, metrics and JSON in order.
            pending.append(
                exporter.submit(
                    export_interval,
                    float(stamp),
                    positions,
                    positions_right,
                    centered,
                    curl,
                    velocity,
                    metrics,
                    audit,
                    phases,
                    leaflet_arrays,
                )
            )
            while pending and pending[0].done():
                pending.pop(0).result()
            if worker is not None:
                worker.poll()
        for future in pending:
            future.result()
        if worker is not None:
            finished = worker.join()
            left_side = finished["sides"]["left"]
            report["source_provenance"] = left_side["provenance"]
            report["source_content_fingerprint"] = left_side["content_fingerprint"]
            report["prepared_sha256"] = left_side["prepared_sha256"]
            if both:
                report["right_heart_provenance"] = finished["sides"]["right"]["provenance"]
            report["background_setup_checks_wall_seconds"] = finished["wall_s"]
        if follow:
            _finish_follow(
                args,
                output,
                report,
                follower,
                follow_stats,
                sides=[
                    ("left", prepared.name, unvalidated, replay),
                    *(
                        [("right", "prepared-right-heart-boundary.npz", unvalidated_right, right)]
                        if both
                        else []
                    ),
                ],
                beat=beat,
                both=both,
                right=right,
                boundary=boundary,
                leaflet_histories=leaflet_histories,
                start=start,
                end=float(solver.time_s),
                source_motion=source_motion,
            )
    except (Exception, KeyboardInterrupt) as error:
        if worker is not None:
            worker.cancel()
        if follow:
            report["follow"] = {**follower.report(), **_rounded(follow_stats)}
        report["failure"] = {
            "state_time_s": solver.time_s,
            "error": str(error) or type(error).__name__,
            "interval_rollback_enabled": args.max_actual_cfl is not None,
        }
        _write_json(output / "metrics.json", report)
        raise
    finally:
        exporter.shutdown(wait=True)
        if "writer" in zarr_state:
            report["field_store"] = zarr_state["writer"].close()
        if capturing:
            torch.cuda.nvtx.range_pop()
            torch.cuda.profiler.stop()
        if getattr(boundary, "row_policy_log", None):
            _write_json(output / "leaflet-row-policy.json", {"clocks": boundary.row_policy_log})
        if getattr(boundary, "penalty_coaptation_log", None):
            _write_json(
                output / "leaflet-penalty-coaptation.json",
                {"clocks": boundary.penalty_coaptation_log},
            )
        torch.save(
            {
                "velocity": solver.velocity,
                "pressure_pa": solver.pressure_pa,
                "time_s": solver.time_s,
                "step_count": solver.step_count,
                "arguments": report["arguments"],
                "grid": report["grid"],
                "prepared_sha256": report["prepared_sha256"],
                "source_flow": source_flow,
                "source_content_fingerprint": report["source_content_fingerprint"],
                "complete": "failure" not in report,
            },
            output / "checkpoint-last-state.pt",
        )
    report["complete"] = True
    report["wall_seconds"] = time.perf_counter() - started
    _write_json(output / "metrics.json", report)
    if "writer" in zarr_state:
        from cardioforger.flow.port_passage_report import write_port_passage_report

        write_port_passage_report(output)
    return 0
