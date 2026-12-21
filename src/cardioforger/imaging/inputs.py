"""Current unified beat records and their matching prepared imaging geometry."""

from pathlib import Path

import numpy as np

from cardioforger.core.case import load_case
from cardioforger.imaging import frames
from cardioforger.imaging.native_arterial_lumens import validate_record_case
from cardioforger.imaging.parts import MeshParts
from cardioforger.imaging.scene.shell_leaflets import add_shell_arguments


def add_input_arguments(parser):
    """Expose current shell controls without older registration/layout options."""
    add_shell_arguments(parser)


def open_record(run, case_directory):
    """Require the complete recorded mesh and its exact prepared-case fingerprint."""
    record = frames.open_record(run)
    static = record.static
    required = {"cells", "cell_labels", "triangles", "surface_ids"}
    if static.node_count is None or required - static.mesh.keys():
        raise ValueError("Imaging requires the complete mesh in beat-static.npz")
    validate_record_case(record, case_directory)
    return record


def load_inputs(run, case_directory, roles, device):
    """Load topology from the record and fibre/reference arrays from its exact case.

    Required provenance is checked before device allocation; decoded topology
    and surfaces must match after loading. No case-only topology fallback,
    per-step older reader or separately registered valve archive is selected.
    """
    from cardioforger.imaging.session import current_session

    session = current_session()
    if session is not None:
        return session.load(run, case_directory, roles, device)
    return _load_inputs(run, case_directory, roles, device)


def _load_inputs(run, case_directory, roles, device):
    case_directory = Path(case_directory)
    if case_directory.is_file():
        case_directory = case_directory.parent
    record = open_record(run, case_directory)
    case = load_case(Path(case_directory), device)
    mesh = record.static.mesh
    triangles, ids = np.asarray(mesh["triangles"]), np.asarray(mesh["surface_ids"])
    if (
        case.nodes.shape != (record.static.node_count, 3)
        or not np.array_equal(np.asarray(mesh["cells"]), case.cells.detach().cpu().numpy())
        or not np.array_equal(
            np.asarray(mesh["cell_labels"]), case.parameters[:, 10].detach().cpu().numpy()
        )
    ):
        raise ValueError("Prepared case topology/labels differ from the recorded imaging mesh")
    if set(np.unique(ids)) != set(case.surfaces) or any(
        not np.array_equal(triangles[ids == sid], faces.detach().cpu().numpy())
        for sid, faces in case.surfaces.items()
    ):
        raise ValueError("Prepared case surfaces differ from the recorded imaging mesh")
    parts = MeshParts.from_record(record.static, roles.wall_bands_m(), case)
    return case, record, parts
