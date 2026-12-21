"""Point ownership matches pericardial painting, without raster/nearest-k shortcuts."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.layer import PericardiumLayer
from cardioforger.imaging.scene.pericardium_query import _assign_torch, material_at

IDS = [mesh_parts.SCENE_PART_IDS[name] for name in mesh_parts.SCENE_PART_NAMES]


def plane(contact=None):
    xyz = np.array([[-0.01, -0.01, 0.0], [0.01, -0.01, 0.0], [0.0, 0.01, 0.0]])
    scene = NS(
        triangles=torch.tensor([[0, 1, 2]]),
        cumulative_m=torch.tensor([[0.001, 0.002, 0.003, 0.004]] * 3, dtype=torch.float64),
        surface=NS(node_count=3),
        interatrial_contact=contact,
    )
    return scene, NS(positions_m=xyz)


def query(z, base=None, contact=None, backend="auto"):
    scene, frame = plane(contact)
    points = torch.tensor([[0.0, 0.0, value] for value in z], dtype=torch.float64)
    base = torch.tensor(base or [60] * len(z), dtype=torch.int32)
    return material_at(points, frame, base, scene, backend=backend)


def test_thresholds_side_and_base_labels():
    z = [-0.001, 0.0005, 0.0015, 0.0025, 0.0035, 0.0045]
    assert query(z).tolist() == [60, *IDS, 60]
    assert query([0.0035] * 5, [0, 60, 61, 30, 2001]).tolist() == [0, IDS[3], IDS[3], 30, 2001]
    for base in [0, 60, 61]:
        assert query([0.0005, 0.0015, 0.0025], [base] * 3).tolist() == IDS[:3]
    assert query([0.0035], [0], torch.tensor([True, False, False])).item() == IDS[3]
    # Exact binary-representable thresholds isolate strict inequality from
    # world-origin rounding; this is the same assignment law as the painter.
    positions = torch.tensor([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    bounds = torch.tensor([[0.125, 0.25, 0.375, 0.5]] * 3)
    normals = torch.tensor([[0.0, 0.0, 1.0]] * 3)
    points = torch.tensor([[0.0, 0.0, z] for z in [0.0, 0.125, 0.25, 0.375, 0.5]])
    assigned, _ = _assign_torch(
        points,
        torch.arange(1),
        torch.tensor([[0, 1, 2]]),
        positions,
        normals,
        bounds,
        torch.tensor(IDS, dtype=torch.int32),
        None,
    )
    assert assigned.tolist() == [*IDS, 0]


def test_wrapper_returns_same_device_int32_and_preserves_inputs():
    scene, frame = plane()
    layer = object.__new__(PericardiumLayer)
    layer.scene = scene
    points = torch.tensor([[0.0, 0.0, 0.0015], [0.3, 0.1, 0.2]], dtype=torch.float64)
    base = torch.tensor([61, 61], dtype=torch.int32)
    before = points.clone(), base.clone()
    result = layer.material_at(points, frame, base)
    assert result.dtype == torch.int32 and result.device == points.device
    assert result.tolist() == [IDS[1], 61]
    assert torch.equal(points, before[0]) and torch.equal(base, before[1])


def test_rigid_motion_and_deformation_use_current_vertices():
    scene, frame = plane()
    points = torch.tensor([[0.0, 0.0, 0.0005], [0.0, 0.0, 0.0035]], dtype=torch.float64)
    base = torch.tensor([60, 61], dtype=torch.int32)
    expected = material_at(points, frame, base, scene, backend="reference")
    # Rotate into a tilted plane and translate, including negative world coords.
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, -0.8], [0.0, 0.8, 0.6]])
    offset = np.array([-0.12, 0.03, -0.2])
    moved = NS(positions_m=frame.positions_m @ rotation.T + offset)
    transformed = points @ torch.tensor(rotation.T) + torch.tensor(offset)
    assert torch.equal(material_at(transformed, moved, base, scene), expected)
    # A non-rigid planar stretch changes material geometry, not layer thickness.
    deformed = frame.positions_m.copy()
    deformed[:, 0] *= 1.7
    deformed[:, 1] *= 0.7
    deformed[:, 2] = 0.5 * deformed[:, 0]
    warped = NS(positions_m=deformed)
    normal = np.cross(deformed[1] - deformed[0], deformed[2] - deformed[0])
    normal /= np.linalg.norm(normal)
    samples = torch.tensor(deformed.mean(0)[None] + np.array([[0.0005], [0.0035]]) * normal)
    assert torch.equal(material_at(samples, warped, base, scene), expected)


def test_ties_choose_lowest_triangle_id_and_edges_use_euclidean_distance():
    scene, frame = plane(torch.tensor([False] * 3 + [True] * 3))
    frame.positions_m = np.concatenate([frame.positions_m, frame.positions_m])
    scene.triangles = torch.tensor([[0, 1, 2], [3, 4, 5]])
    scene.surface.node_count = 6
    scene.cumulative_m = torch.tensor(
        [[0.001, 0.002, 0.003, 0.004]] * 3 + [[0.002, 0.003, 0.004, 0.005]] * 3, dtype=torch.float64
    )
    points = torch.tensor(
        [[0.0, 0.0, 0.0015], [0.0, 0.0, 0.0035], [0.0, 0.011, 0.0005]], dtype=torch.float64
    )
    base = torch.tensor([60, 0, 60], dtype=torch.int32)
    # The coincident second triangle has a different threshold/contact policy;
    # deterministic lowest-ID selection is observable, not an arbitrary tie.
    expected = material_at(points, frame, base, scene, backend="reference")
    assert expected[:2].tolist() == [IDS[1], 0]
    assert torch.equal(material_at(points, frame, base, scene, backend="torch"), expected)
    # This point is beyond the triangle tip; Euclidean distance, not its .5mm
    # normal offset alone, determines the fluid band.
    assert expected[2] == IDS[1]


def test_blocked_query_matches_dense_reference_with_variable_thickness():
    generator = torch.Generator().manual_seed(20261026)
    # Disconnected patches exercise conservative block lists and empty blocks.
    origins = torch.rand((24, 3), generator=generator, dtype=torch.float64) * 0.08 - 0.04
    local = torch.tensor(
        [[-0.004, -0.004, 0.0], [0.004, -0.004, 0.0], [0.0, 0.004, 0.0]], dtype=torch.float64
    )
    xyz = (origins[:, None] + local).reshape(-1, 3)
    tri = torch.arange(len(xyz)).reshape(-1, 3)
    cumulative = (
        torch.tensor([0.001, 0.002, 0.003, 0.004], dtype=torch.float64).expand(len(xyz), 4).clone()
    )
    cumulative *= torch.linspace(0.7, 1.3, len(xyz))[:, None]
    scene = NS(
        triangles=tri,
        cumulative_m=cumulative,
        surface=NS(node_count=len(xyz)),
        interatrial_contact=torch.arange(len(xyz)) % 5 == 0,
    )
    frame = NS(positions_m=xyz.numpy())
    random = torch.rand((100, 3), generator=generator, dtype=torch.float64) * 0.1 - 0.05
    near = xyz + torch.tensor([0.0, 0.0, 0.0025])
    points = torch.cat([random, near])
    base = torch.tensor([0, 60, 61, 30, 2001], dtype=torch.int32).repeat((len(points) + 4) // 5)[
        : len(points)
    ]
    dense = material_at(points, frame, base, scene, backend="reference")
    assert torch.equal(material_at(points, frame, base, scene, backend="torch"), dense)
    assert torch.equal(material_at(points, frame, base, scene), dense)
    assert torch.equal(dense[(base == 30) | (base == 2001)], base[(base == 30) | (base == 2001)])


def test_empty_invalid_and_all_unwritable_queries():
    scene, frame = plane()
    empty = material_at(torch.empty((0, 3)), frame, torch.empty(0, dtype=torch.int32), scene)
    assert empty.shape == (0,) and empty.dtype == torch.int32
    assert query([0.0005], [30]).item() == 30
    with pytest.raises(ValueError, match="backend"):
        query([0.0], backend="nearest_k")
    with pytest.raises(ValueError, match="CUDA"):
        query([0.0], backend="csr")
    with pytest.raises(ValueError, match="int32"):
        material_at(torch.zeros((1, 3)), frame, torch.zeros(1, dtype=torch.int64), scene)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pericardial CSR requires CUDA")
def test_cuda_csr_matches_dense_reference_and_current_stream():
    scene, frame = plane(torch.tensor([True, False, False]))
    points = torch.tensor(
        [[0.0, 0.0, z] for z in [-0.001, 0.0005, 0.0015, 0.0025, 0.0035, 0.0045]],
        dtype=torch.float64,
        device="cuda:0",
    )
    base = torch.tensor([60, 0, 61, 60, 0, 61], dtype=torch.int32, device="cuda:0")
    stream = torch.cuda.Stream(device="cuda:0")
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dense = material_at(points, frame, base, scene, backend="reference")
        accelerated = material_at(points, frame, base, scene, backend="csr")
        assert torch.equal(accelerated, dense)
    stream.synchronize()


def test_point_query_matches_actual_painter_at_voxel_centres():
    from cardioforger.imaging.scene.paint import paint_pericardium
    from cardioforger.imaging.volume import VoxelGrid

    scene, frame = plane(torch.tensor([True, False, False]))
    grid = VoxelGrid((-0.004, -0.004, -0.001), 0.0005, (16, 16, 12))
    points = grid.world_centres("cpu")
    base = torch.full(grid.shape, 60, dtype=torch.int32)
    # Raster candidate construction expects the underlying myocardial support.
    base[:, :, :2] = 30
    base[0, :, :] = 0
    base[-1, :, :] = 61
    painted, _ = paint_pericardium(base, grid, scene, frame.positions_m, "cpu", backend="torch")
    query = material_at(points.reshape(-1, 3), frame, base.flatten(), scene)
    assert torch.equal(query.reshape(grid.shape), painted)
    # A nonwritable faraway query must not change the common geometric origin,
    # block keys or the classification of any original point.
    joined = torch.cat([points.reshape(-1, 3), torch.tensor([[-1000.0, -2000.0, -3000.0]])])
    joined_base = torch.cat([base.flatten(), torch.tensor([30], dtype=torch.int32)])
    assert torch.equal(material_at(joined, frame, joined_base, scene)[:-1], query)
