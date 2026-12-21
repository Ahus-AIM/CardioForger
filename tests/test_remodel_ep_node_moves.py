"""Hand moves of EP nodes go through the normal EP remodeling: found by position, operators follow."""

import numpy as np
import pytest
from scipy import sparse

from cardioforger.core.root_continuity_prepare import remodel_ep
from cardioforger.electrical.coarse_prepare import assemble_operators


def _case():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float64)
    cells = np.array([[0, 1, 2, 3], [1, 2, 4, 3]], dtype=np.int64)
    if np.linalg.det(points[cells[1, 1:]] - points[cells[1, :1]]) < 0:
        cells[1, [0, 1]] = cells[1, [1, 0]]
    basis = np.tile(np.eye(3), (2, 1, 1))
    material = np.array([1, 1])
    conductivity = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.2]])
    mass, stiffness = assemble_operators(points, cells, basis, material, conductivity)
    fine = {
        "points": points,
        "cells": cells,
        "cell_data": {
            "Fiber": basis[:, :, 0],
            "Sheet": basis[:, :, 1],
            "Sheetnormal": basis[:, :, 2],
            "Material": material,
        },
    }
    mech_points = (
        np.array([[-5, -5, -5], [9, -5, -5], [-5, 9, -5], [-5, -5, 9]], dtype=np.float64) * 1e-3
    )
    mech_cells = np.array([[0, 1, 2, 3]])
    mapping = {
        "reverse_elements": np.zeros(5, np.int64),
        "reverse_points": np.tile(mech_cells[0], (5, 1)),
        "reverse_weights": np.tile(np.array([1.0, 0, 0, 0]), (5, 1)),
    }
    built = {
        "mesh": {
            "cells": mech_cells,
            "labels": np.array([31]),
            "states": {"original": mech_points},
        },
        "node_root5": np.arange(4),
        "cell_root5": np.array([0]),
    }
    return dict(
        fine=fine,
        nodal_labels=np.ones(5),
        mapping=mapping,
        root5_original_m=mech_points,
        root5_cells=mech_cells,
        root5_labels=np.array([31]),
        built=built,
        conductivity=conductivity,
        stiffness=sparse.csr_matrix(stiffness),
        mass=sparse.csr_matrix(mass),
        stimulation=np.array([[0, 1.0]]),
    )


def test_listed_node_moves_and_operators_follow():
    case = _case()
    target = np.array([[1.0, 1.0, 1.2]])
    out = remodel_ep(**case, final_node_moves=(case["fine"]["points"][[4]], target))
    assert np.array_equal(out["points"][4], target[0])
    assert np.array_equal(out["points"][:4], case["fine"]["points"][:4])
    moved = case["fine"]["points"].copy()
    moved[4] = target[0]
    mass, stiffness = assemble_operators(
        moved,
        case["fine"]["cells"],
        np.tile(np.eye(3), (2, 1, 1)),
        np.array([1, 1]),
        case["conductivity"],
    )
    assert abs(sparse.csr_matrix(stiffness) - out["stiffness"]).max() < 1e-12
    assert abs(sparse.csr_matrix(mass) - out["mass"]).max() < 1e-12


def test_no_moves_leaves_the_points_alone():
    case = _case()
    out = remodel_ep(**case)
    assert np.array_equal(out["points"], case["fine"]["points"])


def test_a_node_not_at_its_listed_position_stops_the_build():
    case = _case()
    with pytest.raises(ValueError, match="not at its listed position"):
        remodel_ep(**case, final_node_moves=(np.array([[0.5, 0.5, 0.5]]), np.zeros((1, 3))))


def test_which_cells_drop_does_not_depend_on_the_moves():
    """A cell flat before the hand move is dropped as before, even if the move would round it out."""
    case = _case()
    flat_before = case["fine"]["points"].copy()
    case["built"]["mesh"]["states"]["original"] = case["root5_original_m"]
    moves = (flat_before[[4]], np.array([[1.0, 1.0, 1.2]]))
    plain = remodel_ep(**case, drop_inverted=True, min_volume_ratio=0.1)
    moved = remodel_ep(**case, drop_inverted=True, min_volume_ratio=0.1, final_node_moves=moves)
    assert np.array_equal(plain["cells"], moved["cells"])


def test_ep_cells_with_a_node_in_a_non_excitable_cell_go():
    case = _case()
    # a small mechanical cell around EP node 4 only: node 4 and the one EP cell using it go
    corner = np.array([0.9, 0.9, 0.9])
    small = np.vstack(
        [
            corner,
            corner + np.array([0.5, 0, 0]),
            corner + np.array([0, 0.5, 0]),
            corner + np.array([0, 0, 0.5]),
        ]
    ).astype(np.float64)
    mesh = case["built"]["mesh"]
    extended = {
        **mesh,
        "cells": np.vstack([mesh["cells"], np.array([[4, 5, 6, 7]])]),
        "labels": np.array([31, 42]),
        "states": {"original": np.vstack([mesh["states"]["original"], small * 1e-3])},
    }
    case["built"] = {
        **case["built"],
        "mesh": extended,
        "node_root5": np.r_[np.arange(4), [-1] * 4],
        "cell_root5": np.array([0, -1]),
    }
    out = remodel_ep(**case, drop_nodes_in_cells=[1])
    assert len(out["cells"]) == 1
    assert len(out["points"]) == 4
    assert np.array_equal(out["points"], case["fine"]["points"][:4])
