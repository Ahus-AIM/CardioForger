"""GV1 pulmonary trunk: vessel profiles and the prepared data version."""

from pathlib import Path

import numpy as np

from cardioforger.core import pulmonary_trunk as pt
from cardioforger.core import root_continuity as rc
from cardioforger.core import root_continuity_wall as rw

DATA = Path(__file__).resolve().parents[1] / "data/main-root8"


def test_aortic_vessel_profile_keeps_the_3b_defaults():
    aortic = rw.VESSELS["aortic"]
    assert aortic["groups"] == rw.GROUPS and aortic["band"] is True
    assert (aortic["orifice_surface"], aortic["lumen_surface"], aortic["port_surface"]) == (
        173,
        175,
        176,
    )
    assert "wall" not in aortic and rw.WALL["overlap_drop_m"] == 3.0e-3  # 3b build_plc value
    pulmonary = rw.VESSELS["pulmonary"]
    assert (pulmonary["orifice_surface"], pulmonary["lumen_surface"]) == (174, 178)
    assert pulmonary["port_surface"] == pt.TRUNK_PORT == 177 and pulmonary["band"] is False


def test_winding_number_separates_inside_and_outside_of_a_closed_surface():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    w = rw.winding_number(np.array([[0.1, 0.1, 0.1], [2.0, 2.0, 2.0]]), x, faces)
    assert abs(abs(w[0]) - 1) < 1e-9 and abs(w[1]) < 1e-9


def test_relax_states_recovers_a_rigid_motion_of_a_free_interior_node():
    corners = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
        float,
    )
    x = np.vstack([corners, [[0.5, 0.5, 0.5]]]) * 1e-3
    faces = [(0, 1, 4, 2), (0, 1, 5, 3), (0, 2, 6, 3), (1, 4, 7, 5), (2, 4, 7, 6), (3, 5, 7, 6)]
    cells = []
    for a, b, c, d in faces:  # each cube face split in two triangles, coned to the center
        cells += [[a, b, c, 8], [a, c, d, 8]]
    cells = np.array(cells)
    vol = rc.signed_volumes(x, cells)
    cells[vol < 0] = cells[vol < 0][:, [1, 0, 2, 3]]
    angle = 0.3
    rot = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    moved = x @ rot.T + 2e-3
    moved[8] += [0.3e-3, -0.2e-3, 0.1e-3]  # the free center node starts off its rigid image
    mesh = {"cells": cells, "states": {"inflated": x, "unloaded": moved}}
    free = np.zeros(9, bool)
    free[8] = True
    states, report = pt.relax_states(mesh, free, log=lambda _: None)
    target = x[8] @ rot.T + 2e-3
    assert np.linalg.norm(states["unloaded"][8] - target) < 1e-8
    assert np.array_equal(states["inflated"], x) and report["unloaded"]["J_min_max_after"][0] > 0.99


def test_sliver_removal_flips_a_flat_pair_and_keeps_the_hull():
    # a 2-3 flip: two flat tets (21.7 deg) on a shared face become three around the axis (43.5)
    x = np.array([[0, 0, 0.2], [0, 0, -0.2], [1, 0, 0], [-0.5, 0.87, 0], [-0.5, -0.87, 0]])
    x = x * 1e-3
    cells = np.array([[2, 3, 4, 0], [2, 4, 3, 1]])
    vol = rc.signed_volumes(x, cells)
    cells[vol < 0] = cells[vol < 0][:, [1, 0, 2, 3]]
    mesh = {
        "cells": cells,
        "labels": np.array([40, 40]),
        "bases": np.zeros((2, 3, 3)),
        "cell_map": np.array([-1, -1]),
        "triangles": np.zeros((0, 3), int),
        "surface_ids": np.zeros(0, int),
        "states": {"inflated": x, "unloaded": x.copy()},
    }
    out, parent, _report = pt.improve_new_cells(
        mesh,
        np.ones(2, bool),
        np.zeros(5, bool),
        options={"threshold_deg": 30.0},
        log=lambda _: None,
    )
    assert len(out["cells"]) == 3 and set(parent.tolist()) <= {0, 1}
    assert np.isclose(rc.signed_volumes(x, out["cells"]).sum(), rc.signed_volumes(x, cells).sum())
    assert (rc.signed_volumes(x, out["cells"]) > 0).all()


def test_tangential_relaxation_keeps_a_surface_node_in_its_plane():
    # the center node of a flat patch on surface 7 relaxes in the patch plane only
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]) * 1e-3
    x = x.astype(float)
    cells = np.array([[0, 1, 2, 5], [0, 2, 3, 5], [0, 3, 4, 5], [0, 4, 1, 5]])
    vol = rc.signed_volumes(x, cells)
    cells[vol < 0] = cells[vol < 0][:, [1, 0, 2, 3]]
    moved = x.copy()
    moved[0] += [0.2e-3, 0.1e-3, 0.0]
    mesh = {
        "cells": cells,
        "triangles": np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]),
        "states": {"inflated": x, "unloaded": moved},
    }
    free = np.zeros(6, bool)
    free[0] = True
    states, _ = pt.relax_states(mesh, free, tangential=free, log=lambda _: None)
    assert abs(states["unloaded"][0, 2]) < 1e-12
    assert np.linalg.norm(states["unloaded"][0]) < 1e-8


def test_sliver_removal_peels_a_flat_boundary_cap_onto_its_surface():
    # a flat new cell filling a shallow valley between old cells: removed, and its two uncovered
    # faces join surface 178 (the lumen stays closed, no node goes)
    x = np.array(
        [[0, 0, 0], [1, 0, 0], [0.5, 1, 0.05], [0.5, -1, 0.05], [0.5, 0.5, -1], [0.5, -0.5, -1]]
    )
    x = x * 1e-3
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 3, 5], [0, 1, 4, 5]])
    vol = rc.signed_volumes(x, cells)
    cells[vol < 0] = cells[vol < 0][:, [1, 0, 2, 3]]
    faces, owner = rc.boundary_faces(cells)
    mesh = {
        "cells": cells,
        "labels": np.array([40, 41, 41, 41]),
        "bases": np.zeros((4, 3, 3)),
        "cell_map": np.array([-1, 0, 1, 2]),
        "triangles": faces,
        "surface_ids": np.where(owner == 0, 178, 1),
        "states": {"inflated": x, "unloaded": x.copy()},
    }
    out, parent, report = pt.improve_new_cells(
        mesh, np.array([True, False, False, False]), np.zeros(6, bool), log=lambda _: None
    )
    assert parent.tolist() == [1, 2, 3] and report["peeled_cells_surface"] == [[0, 178]]
    assert (out["surface_ids"] == 178).sum() == 2
    edges = np.sort(out["triangles"][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    new, _ = rc.boundary_faces(out["cells"])
    key = lambda f: set(map(tuple, np.sort(f, 1).tolist()))  # noqa: E731
    assert key(new) == key(out["triangles"])
