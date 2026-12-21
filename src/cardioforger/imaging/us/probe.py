"""Derived apical probe pose (geometry derived from one frame, not an anatomical landmark)."""

from pathlib import Path

import numpy as np

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.mr.planes import four_chamber_plane
from cardioforger.imaging.us.protocol import USProbe

DEFAULT_STANDOFF_M = 0.01


def apical_probe(parts, frame, standoff_m=DEFAULT_STANDOFF_M, fraction=0.25):
    """Probe on the LV long axis beyond the apex, looking at the base.

    The scan plane is the four-chamber plane of ``four_chamber_plane`` (it contains the
    LV long axis and the mitral-to-tricuspid direction). The long axis points toward the
    apex; the probe origin is ``standoff_m`` beyond the farthest myocardial vertex along
    that axis (measured from the plane center, which lies on the axis), so it is outside
    the heart. The beam axis points from the apex toward the base. The image x axis is the
    in-plane direction perpendicular to the beam, signed so that the RV centroid lies at
    smaller x than the LV centroid: with x to the viewer's right and depth downward this
    is the standard apical display (apex at the top, RV left, atria at the bottom).
    Reads the frame and parts on the host once. Returns ``(probe, provenance)``.
    """
    if not np.isfinite(standoff_m) or standoff_m < 0:
        raise ValueError("apical standoff must be finite non-negative metres")
    plane, plane_text = four_chamber_plane(parts, frame, fraction)
    positions = np.asarray(frame.positions_m, dtype=float)
    # The four-chamber plane's phase axis (normal x readout) points from apex to base so
    # the apex is displayed at the top; the apex direction is its negative.
    phase_axis = np.cross(np.array(plane.normal), np.array(plane.readout_axis))
    to_apex = -phase_axis / np.linalg.norm(phase_axis)
    centre = np.array(plane.center_m)
    cells = parts.cells.cpu().numpy()
    labels = parts.labels.cpu().numpy()
    wall = np.unique(cells[np.isin(labels, mesh_parts.MYOCARDIUM_LABELS)])
    if len(wall) == 0:  # no myocardial elements (synthetic meshes): use the LV cavity surface
        wall = np.unique(parts.cavity_triangles["LV"].cpu().numpy())
    apex_distance = float(((positions[wall] - centre) @ to_apex).max())
    origin = centre + (apex_distance + standoff_m) * to_apex
    axis = -to_apex
    lateral = np.cross(np.array(plane.normal), axis)
    lateral /= np.linalg.norm(lateral)

    def cavity_centroid(name):
        return positions[np.unique(parts.cavity_triangles[name].cpu().numpy())].mean(0)

    rv_side = (cavity_centroid("RV") - cavity_centroid("LV")) @ lateral
    if rv_side > 0:
        lateral = -lateral
    probe = USProbe(tuple(origin.tolist()), tuple(axis.tolist()), tuple(lateral.tolist()))
    provenance = (
        f"DERIVED geometry from frame t={frame.time_s} s: apical probe. Scan plane from the "
        f"four-chamber plane ({plane_text}) Probe origin {standoff_m} m beyond the farthest "
        "myocardial vertex along the LV long axis (outside the heart); beam axis from apex "
        "toward base; lateral axis in the plane, signed so the RV lies at negative x (viewer's "
        "left; apex at the top, atria at the bottom). The probe is fixed for the whole run."
    )
    return probe, {
        "probe": probe.to_dict(),
        "apical_standoff_m": standoff_m,
        "apex_distance_from_plane_centre_m": apex_distance,
        "rv_minus_lv_along_lateral_m": float(abs(rv_side)),
        "provenance": provenance,
    }


def prepared_apical_view(model, case_path, protocol):
    """Choose the ordinary A4C prescription on the exact fitted US model and source frame."""
    from cardioforger.anatomy.model import Position
    from cardioforger.core.hashing import file_sha256
    from cardioforger.imaging.us.generate_view import preset
    from cardioforger.imaging.us.pose_sampler import (
        FaceSpec,
        PoseSampler,
        find_source_frame,
        load_source_frame,
    )

    case = Path(case_path)
    if case.is_dir():
        case /= "case.npz"
    if model.document.get("native", {}).get("case_sha256") != file_sha256(case):
        raise ValueError("Prepared apical probe belongs to a different native case")
    model.require_position(Position.US)
    source_frame = find_source_frame(model)
    sampler = PoseSampler(
        model,
        load_source_frame(model, source_frame),
        sector_deg=protocol["sector_angle_deg"],
        depth_mm=1000 * protocol["depth_m"],
        face=FaceSpec.from_protocol(protocol),
        face_bin_mm=(preset().get("pose_selection") or {}).get("face_air_bin_mm"),
    )
    result = sampler.describe("A4C", sampler.nominal("A4C"))
    if (
        result["status"] != "clear_central_ray"
        or not result["apex_in_sector"]
        or not result["fan"]["heart_reached_fraction"]
    ):
        raise ValueError(
            "Prepared US anatomy has no supported nominal A4C probe for this acquisition"
        )
    return result, source_frame
