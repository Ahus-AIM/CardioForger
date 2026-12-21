"""Derived scan planes. These are geometry derived from one frame, not anatomy labels."""

import numpy as np

from cardioforger.imaging.mr.protocol import MRPlane

MITRAL_BLOCK_LABEL = 37  # inferred from block position (see roles_karlsruhe_default.json)
TRICUSPID_BLOCK_LABEL = 36  # inferred likewise

ARRAY_CONVENTION = (
    "image array [row, col]; row 0 is displayed at the top and col 0 at the left (no "
    "transposition); row index increases along the plane phase_axis (normal x readout_axis), "
    "col index along readout_axis"
)
FOUR_CHAMBER_CONVENTION = (
    ARRAY_CONVENTION + "; apical four-chamber: apex at the top (apex direction = decreasing row), "
    "atria at the bottom, right ventricle on the viewer's left (RV cavity centroid at a lower "
    "column than the LV cavity centroid)"
)
PATIENT_UP_CONVENTION = (
    ARRAY_CONVENTION + "; patient anterior projects upward (decreasing row), posterior/back "
    "downward; centre and oriented slice normal are unchanged; no display interpolation"
)
SHORT_AXIS_CONVENTION = (
    ARRAY_CONVENTION + "; short axis: right ventricle on the viewer's left (RV cavity centroid at "
    "a lower column than the LV cavity centroid); anterior-up is not derivable and is not fixed"
)
EXPLICIT_CONVENTION = (
    ARRAY_CONVENTION + "; explicit plane: anatomical orientation is whatever the supplied axes give"
)


def short_axis_plane(parts, frame, fraction):
    """Short-axis plane at ``fraction`` (0 base .. 1 apex) of the LV long axis.

    Long axis: principal axis of the LV cavity surface points of ``frame``, oriented from the
    centroid of the label-37 block (mitral, inferred) toward the apex. The center lies on the
    line through the LV point centroid along that axis, at ``fraction`` between the extreme
    projections of the LV points (base at 0). The readout axis is the in-plane part of the
    RV-to-LV centroid direction, so the RV has the lower column index (viewer's left; see
    ``SHORT_AXIS_CONVENTION``). Reads parts and frame on the host (one explicit small read).
    Returns ``(plane, provenance)``.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must lie in [0, 1] (0 base, 1 apex)")
    positions = np.asarray(frame.positions_m, dtype=float)

    def cavity_points(name):
        return positions[np.unique(parts.cavity_triangles[name].cpu().numpy())]

    lv, rv = cavity_points("LV"), cavity_points("RV")
    labels = parts.labels.cpu().numpy()
    block = np.unique(parts.cells.cpu().numpy()[labels == MITRAL_BLOCK_LABEL])
    if len(block) == 0:
        raise ValueError(f"No elements with label {MITRAL_BLOCK_LABEL} to orient the long axis")
    mitral = positions[block].mean(0)
    centroid = lv.mean(0)
    axis = np.linalg.svd(lv - centroid, full_matrices=False)[2][0]
    if axis @ (centroid - mitral) < 0:
        axis = -axis
    along = (lv - centroid) @ axis
    centre = centroid + (along.min() + fraction * (along.max() - along.min())) * axis
    toward_rv = rv.mean(0) - centroid
    toward_rv -= (toward_rv @ axis) * axis
    if np.linalg.norm(toward_rv) == 0:
        raise ValueError("The RV centroid lies on the LV long axis; the readout is undefined")
    readout = -toward_rv  # RV -> LV: increasing column runs from the RV to the LV
    plane = MRPlane(tuple(centre.tolist()), tuple(axis.tolist()), tuple(readout.tolist()))
    provenance = (
        f"DERIVED geometry from frame t={frame.time_s} s: short-axis plane at fraction "
        f"{fraction} from base to apex; long axis = principal axis of the LV cavity surface "
        f"points oriented from the label-{MITRAL_BLOCK_LABEL} block centroid; readout "
        "perpendicular to the long axis and to the LV-to-RV direction. Not an anatomical "
        f"landmark definition. Display convention: {SHORT_AXIS_CONVENTION}."
    )
    return plane, provenance


def _block_centroid(parts, positions, label):
    labels = parts.labels.cpu().numpy()
    block = np.unique(parts.cells.cpu().numpy()[labels == label])
    if len(block) == 0:
        raise ValueError(f"No elements with label {label} to define the view")
    return positions[block].mean(0)


def patient_up_plane(plane, anterior):
    """Orient acquisition axes within the unchanged slice using patient anterior.

    Preserves the oriented normal (and therefore handedness), not just the plane
    up to sign. A nearly normal anterior direction cannot define image up.
    """
    anterior = np.asarray(anterior, dtype=float)
    if anterior.shape != (3,) or not np.isfinite(anterior).all():
        raise ValueError("Patient anterior must be a finite three-vector")
    length = np.linalg.norm(anterior)
    if length <= 1e-12:
        raise ValueError("Patient anterior must be nonzero")
    normal = np.asarray(plane.normal)
    up = anterior - np.dot(anterior, normal) * normal
    if np.linalg.norm(up) <= 1e-8 * length:
        raise ValueError("Patient anterior is normal to the slice; image up is undefined")
    phase = -up / np.linalg.norm(up)
    readout = np.cross(phase, normal)
    return MRPlane(plane.center_m, plane.normal, tuple(readout.tolist()))


def four_chamber_plane(parts, frame, fraction=0.25, *, anterior=None):
    """Apical four-chamber plane containing the LV long axis and both AV orifices.

    Long axis as in :func:`short_axis_plane`. The plane contains that axis and the
    direction from the mitral (label 37) to the tricuspid (label 36) block centroid, so
    it cuts both ventricles and both atria. The center lies on the long-axis line through
    the LV centroid at ``fraction`` from base (0) to apex (1); 0.25 leaves room for the
    atria within a 240 mm field. Display convention (``FOUR_CHAMBER_CONVENTION``): the
    phase-encode (row) axis is the negative apex direction, so the apex is at the top and the
    atria at the bottom; the readout (column) axis lies in the plane, perpendicular to the long
    axis, signed so that it points from the RV cavity centroid toward the LV cavity centroid
    (RV on the viewer's left). The normal is ``readout x phase``.
    If ``anterior`` is supplied in native coordinates, only the in-plane basis is
    reoriented to patient anterior-up; the center and normal are retained.
    Returns ``(plane, provenance)``.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must lie in [0, 1] (0 base, 1 apex)")
    positions = np.asarray(frame.positions_m, dtype=float)
    lv = positions[np.unique(parts.cavity_triangles["LV"].cpu().numpy())]
    mitral = _block_centroid(parts, positions, MITRAL_BLOCK_LABEL)
    tricuspid = _block_centroid(parts, positions, TRICUSPID_BLOCK_LABEL)
    centroid = lv.mean(0)
    axis = np.linalg.svd(lv - centroid, full_matrices=False)[2][0]
    if axis @ (centroid - mitral) < 0:
        axis = -axis
    along = (lv - centroid) @ axis
    centre = centroid + (along.min() + fraction * (along.max() - along.min())) * axis
    across = tricuspid - mitral
    across -= (across @ axis) * axis
    if np.linalg.norm(across) == 0:
        raise ValueError("The tricuspid centroid lies on the LV long axis; the view is undefined")
    rv = positions[np.unique(parts.cavity_triangles["RV"].cpu().numpy())]
    readout = across - (across @ axis) * axis  # in the plane, perpendicular to the long axis
    if readout @ (centroid - rv.mean(0)) < 0:
        readout = -readout  # increasing column runs from the RV toward the LV
    phase = -axis  # increasing row runs from the apex toward the base
    normal = np.cross(readout, phase)
    plane = MRPlane(tuple(centre.tolist()), tuple(normal.tolist()), tuple(readout.tolist()))
    provenance = (
        f"DERIVED geometry from frame t={frame.time_s} s: four-chamber plane containing the LV "
        f"long axis (principal axis of the LV cavity surface points, oriented from the "
        f"label-{MITRAL_BLOCK_LABEL} block centroid) and the mitral-to-tricuspid "
        f"(label {MITRAL_BLOCK_LABEL} to {TRICUSPID_BLOCK_LABEL} block centroid) direction; "
        f"centre at fraction {fraction} from base to apex; phase axis opposite the apex "
        "direction, readout in the plane from the RV toward the LV cavity centroid. "
        f"Not an anatomical landmark definition. Display convention: {FOUR_CHAMBER_CONVENTION}."
    )
    if anterior is not None:
        plane = patient_up_plane(plane, anterior)
        provenance = (
            f"DERIVED geometry from frame t={frame.time_s} s: same four-chamber centre "
            f"at fraction {fraction} and same oriented slice normal; acquisition axes "
            "use the projected fitted-patient anterior direction as image up. "
            f"Patient anterior in native coordinates: {np.asarray(anterior).tolist()}. "
            f"Display convention: {PATIENT_UP_CONVENTION}."
        )
    return plane, provenance
