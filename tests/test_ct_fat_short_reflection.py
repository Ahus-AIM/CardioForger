"""Measured short outlets use their exact material-backed exterior rim."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import vessel_table as VT
from cardioforger.components.ct_mesh.fat_chain import reflection as R
from cardioforger.flow.coarse_flow_geometry import _closed_oriented


def terminal_fixture():
    points = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [0.0, 0.0, -2.0],
        ]
    )
    dry_wall = np.array([[0, 4, 1], [1, 4, 2], [2, 4, 3], [3, 4, 0]])
    measured_cap = np.array([[0, 1, 2], [0, 2, 3]])
    anatomy = {
        "triangles": np.vstack((measured_cap, measured_cap[:, ::-1])),
        "surface_ids": np.full(4, 176),
        "closure_copy": np.array([False, False, True, True]),
    }
    return points, dry_wall, measured_cap, anatomy


def test_short_rim_reuses_physical_edges_and_original_disk():
    points, exterior, cap, anatomy = terminal_fixture()
    rim = R._terminal_rim(points, exterior, anatomy, VT.DEFAULT.get("AO"))

    np.testing.assert_array_equal(rim["ring"], [0, 1, 2, 3])
    np.testing.assert_array_equal(rim["outlet_cap"], cap)
    np.testing.assert_array_equal(rim["normal"], [0, 0, 1])
    assert rim["station_reference"] == "measured_outlet_cap"
    assert len(R.wall_angles(points, exterior, rim)) == 4

    result = R.heart_envelope(points, exterior, np.full(4, 160), np.full(4, 31), {"AO": rim})
    assert result["cap_names"] == ["AO"]
    np.testing.assert_array_equal(result["caps"][0], cap)
    _closed_oriented(np.vstack((result["envelope"], result["caps"][0])))


def test_short_rim_refuses_a_cap_without_complete_exterior_support():
    points, exterior, _, anatomy = terminal_fixture()
    with pytest.raises(R.NoReflectionStation, match="complete exterior outlet rim"):
        R._terminal_rim(points, exterior[1:], anatomy, VT.DEFAULT.get("AO"))


@pytest.mark.parametrize("group", ["SVC", "other"])
def test_short_vein_without_an_exterior_component_needs_a_terminal_station(group):
    x, wall, _, anatomy = terminal_fixture()
    anatomy["surface_ids"][:] = VT.DEFAULT.get("SVC").cap
    with pytest.raises(R.NoReflectionStation, match="SVC: no exterior wall"):
        R.vessel_root(
            x,
            np.array([[0, 1, 2, 4]]),
            np.array([40]),
            np.array([group]),
            "SVC",
            wall,
            np.full(len(wall), 31),
        )
    rim = R._terminal_rim(x, wall, anatomy, VT.DEFAULT.get("SVC"))
    assert rim["station_reference"] == "measured_outlet_cap"


def test_boundary_faces_keep_owner_and_outward_orientation_after_removing_shared_faces():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    faces, owners = R.boundary_faces(x, cells)
    assert owners.tolist() == [0, 0, 0, 1, 1, 1]
    for face, i in zip(faces, owners, strict=True):
        a, b, c = x[face]
        d = x[np.setdiff1d(cells[i], face).item()]
        assert np.dot(np.cross(b - a, c - a), d - a) < 0
