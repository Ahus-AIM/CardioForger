from pathlib import Path

import numpy as np
import pytest

from cardioforger.core import root_continuity as rc

KUHN = ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7))


def _grid(nx, ny, nz, h=1e-3):
    """Conforming Kuhn tetrahedra of an nx x ny x nz block of cubes (positive volumes)."""
    index = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    points = np.stack(np.meshgrid(*(np.arange(n + 1) for n in (nx, ny, nz)), indexing="ij"), -1)
    cells, centres = [], []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                corner = [
                    index[i + a, j + b, k + c] for a in (0, 1) for b in (0, 1) for c in (0, 1)
                ]
                for tet in KUHN:
                    cells.append([corner[t] for t in tet])
                    centres.append((i, j, k))
    x = points.reshape(-1, 3) * h
    cells = np.asarray(cells)
    flip = rc.signed_volumes(x, cells) < 0
    cells[flip] = cells[flip][:, [0, 2, 1, 3]]
    return x, cells, np.asarray(centres)


def test_kuhn_grid_and_boundary_faces_are_outward():
    x, cells, _ = _grid(2, 2, 2)
    assert (rc.signed_volumes(x, cells) > 0).all()
    faces, _ = rc.boundary_faces(cells)
    assert len(faces) == 6 * 4 * 2
    rc._check_closed(faces, "grid")
    assert rc.surface_volume_ml(x, faces) == pytest.approx(8e-9 * 1e6)


def test_triangulate_loop_reproduces_the_loop_and_its_orientation():
    angle = np.linspace(0, 2 * np.pi, 13)[:-1]
    loop_points = np.c_[10e-3 * np.cos(angle), 7e-3 * np.sin(angle), 0.2e-3 * np.cos(3 * angle)]
    x = np.vstack([np.zeros((3, 3)), loop_points])
    loop = np.arange(3, 15)
    disk, normal, planarity = rc.triangulate_loop(x, loop)
    assert len(disk) == len(loop) - 2
    edges = {tuple(sorted(e)) for t in disk for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    assert all(tuple(sorted((loop[i], loop[(i + 1) % 12]))) in edges for i in range(12))
    cross = np.cross(x[disk[:, 1]] - x[disk[:, 0]], x[disk[:, 2]] - x[disk[:, 0]])
    assert (cross @ np.array([0, 0, 1.0]) > 0).all() and normal[2] > 0
    assert planarity == pytest.approx(0.2e-3, rel=0.05)
    reversed_disk, reversed_normal, _ = rc.triangulate_loop(x, loop[::-1])
    assert reversed_normal[2] < 0 and len(reversed_disk) == 10


def test_hinge_inside_and_signed_distance():
    angle = np.linspace(0, 2 * np.pi, 37)[:-1]
    hinge = np.c_[12e-3 * np.cos(angle), 12e-3 * np.sin(angle), np.zeros_like(angle)]
    inside, offset = rc._hinge_inside(np.array([[0, 0, 1e-3], [13e-3, 0, 0]]), hinge)
    assert inside.tolist() == [True, False]
    assert offset[1] == pytest.approx(1e-3, abs=1e-5)
    x, cells, _ = _grid(4, 4, 4)
    distance = rc.signed_distance_to_material(
        np.array([[2e-3, 2e-3, 2e-3], [6e-3, 2e-3, 2e-3]]), x, cells, np.ones(len(cells), bool)
    )
    assert distance[0] == pytest.approx(-2e-3) and distance[1] == pytest.approx(2e-3)


def test_root_wall_feasibility_reports_overlap_and_deficit():
    x, cells, _ = _grid(4, 4, 4)
    labels = np.full(len(cells), 33)
    root = np.array([[2e-3, 2e-3, 2e-3], [6e-3, 2e-3, 2e-3], [20e-3, 2e-3, 2e-3]])
    local = np.c_[np.zeros(3), np.ones(3) * 1e-3, np.arange(3) * 1e-3]
    report = rc.root_wall_feasibility(
        {"inflated": x},
        cells,
        labels,
        {"inflated": root},
        local,
        wall_m=2e-3,
        gap_m=1.9e-3,
        neighbours=(33,),
    )
    row = report["states"]["inflated"]["33"]
    assert not report["feasible"]
    assert row["vertices_inside_tissue"] == 1 and row["vertices_short"] == 2
    assert row["deficit_mm_p50_p95_max"][2] == pytest.approx(5.9, abs=1e-6)
    zero = rc.root_wall_feasibility(
        {"inflated": x},
        cells,
        labels,
        {"inflated": root[2:]},
        local[2:],
        wall_m=0,
        gap_m=0,
        neighbours=(33,),
    )
    assert zero["feasible"]


def test_aortic_stub_is_the_vessel_component_on_the_aortic_block():
    _x, cells, centre = _grid(6, 1, 1)
    labels = np.where(centre[:, 0] < 2, 35, 39)
    labels[centre[:, 0] == 3] = 31  # a separate vessel piece beyond myocardium
    stub = rc.aortic_stub(cells, labels)
    assert set(np.unique(centre[stub, 0])) == {2}


def test_compact_renumbers_and_drops_orphans():
    x, cells, centre = _grid(3, 1, 1)
    removed = centre[:, 0] == 2
    states = {"original": x}
    faces, _ = rc.boundary_faces(cells, ~removed)
    out = rc.compact(
        states,
        cells,
        np.full(len(cells), 31),
        faces,
        np.full(len(faces), 131),
        np.zeros(len(x), int),
        np.zeros((len(cells), 3, 3)),
        removed,
    )
    assert len(out["states"]["original"]) == 12 and len(out["cells"]) == 12
    rc._check_closed(out["triangles"], "kept")
    assert (rc.signed_volumes(out["states"]["original"], out["cells"]) > 0).all()


DATA = Path("data")
