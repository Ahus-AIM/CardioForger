"""Chamber blood stays blood: the opening of an artery tube, the collar station of a bent stub and
the heart envelope check (``imaging/scene/heart_envelope.py``)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.anatomy import vessel_tubes_heart as vh
from cardioforger.imaging.scene import heart_envelope as he
from cardioforger.imaging.scene.anatomy_layered import LayeredAnatomyLayer
from cardioforger.imaging.volume import VoxelGrid


def _tube(path, radius, ring=12):
    """Lateral triangles of a tube of ``radius`` (m) about the polyline ``path`` (m); nodes
    [n * ring, 3] in order along the path; and the triangles of its first ring as a cap."""
    path = np.asarray(path, float)
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    nodes = []
    for p, t in zip(path, tangent, strict=True):
        helper = np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(t, helper)
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        angle = np.linspace(0, 2 * np.pi, ring, endpoint=False)
        nodes.append(p + radius * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v))
    nodes = np.concatenate(nodes)
    faces = []
    for k in range(len(path) - 1):
        for j in range(ring):
            a, b = k * ring + j, k * ring + (j + 1) % ring
            c, d = (k + 1) * ring + j, (k + 1) * ring + (j + 1) % ring
            faces += [(a, b, c), (b, d, c)]
    cap = [(0, j, (j + 1) % ring) for j in range(1, ring - 1)]
    return nodes, np.array(faces), np.array(cap)


def _arched_stub():
    """An aortic stub like the template route's: up 90 mm, over an arch, down 150 mm."""
    up = [(0.0, 0.0, 0.003 * k) for k in range(31)]
    arch = [
        (0.03 * (1 - np.cos(a)), 0.0, 0.09 + 0.03 * np.sin(a))
        for a in np.linspace(0, np.pi, 24)[1:]
    ]
    down = [(0.06, 0.0, 0.09 - 0.003 * k) for k in range(1, 50)]
    return _tube(up + arch + down, 0.012)


def test_a_straight_stub_keeps_its_chord_stations_exactly():
    nodes, faces, cap = _tube([(0.0, 0.0, 0.003 * k) for k in range(30)], 0.012)
    proximal, distal = nodes[cap].reshape(-1, 3).mean(0), nodes[-12:].mean(0)
    found, station, straight, _ = vh.stub_stations(nodes, faces, cap, proximal, distal, 1000.0)
    axis = (distal - proximal) / np.linalg.norm(distal - proximal)
    assert straight
    np.testing.assert_array_equal(station, (nodes[found] - proximal) @ axis * 1000.0)


def test_the_collar_of_a_bent_stub_is_on_the_ascending_limb_not_where_the_chord_points():
    nodes, faces, cap = _arched_stub()
    proximal, distal = nodes[cap].reshape(-1, 3).mean(0), nodes[-12:].mean(0)
    found, station, straight, _ = vh.stub_stations(nodes, faces, cap, proximal, distal, 1000.0)
    assert not straight
    frames = nodes[None]
    centre, axis, radius, _ = vh.station_ring(
        frames, nodes, found, proximal, distal, 25.0, scale=1000.0, stations_mm=station
    )
    up = np.array([0.0, 0.0, 1.0])
    # 25 mm above the valve, going up, one lumen wide: the collar of the design
    assert 20e-3 < np.linalg.norm(centre[0] - proximal) < 30e-3
    assert float(axis[0] @ up) > 0.95
    assert radius[0] == pytest.approx(0.012, rel=0.05)
    # the chord of this stub points down, and a station by projection onto it is the wrong limb
    centre_old, axis_old, _, _ = vh.station_ring(
        frames, nodes, found, proximal, distal, 25.0, scale=1000.0
    )
    assert np.linalg.norm(centre_old[0] - proximal) > 45e-3 or float(axis_old[0] @ up) < 0
    # a flipped collar axis is caught by the invariant the build relies on: the axis goes away
    # from the valve (positive along the way from the proximal center to the collar center)
    assert float(axis[0] @ (centre[0] - proximal)) > 0
    assert not float((-axis[0]) @ (centre[0] - proximal)) > 0


def test_nodes_beyond_the_collar_follow_the_bent_stub_not_the_chord():
    nodes, faces, cap = _arched_stub()
    proximal, distal = nodes[cap].reshape(-1, 3).mean(0), nodes[-12:].mean(0)
    found, station, straight, _ = vh.stub_stations(nodes, faces, cap, proximal, distal, 1000.0)
    drop = vh.nodes_beyond_station(
        nodes, found, station, 25.0, 15.0, 1000.0, straight, proximal, distal
    )
    z = nodes[:, 2]
    ascending = nodes[:, 0] < 0.01
    assert not (ascending[drop] & (z[drop] < 0.02)).any()  # nothing below the collar
    assert len(drop) > 0.85 * len(nodes)  # the arch and the descending limb go


def _cube(origin, size):
    corner = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    nodes = np.asarray(origin) + corner * size
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = [t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
    return nodes, np.array(faces)


def test_a_vessel_scene_opens_chamber_blood_only_inside_the_native_root_lumen():
    """The trim mask is a geometric half-cylinder; with a mask true everywhere (any axis, right or
    wrong) the ventricular blood outside the closed root lumen stays."""
    layer = object.__new__(LayeredAnatomyLayer)
    nodes, faces = _cube((0.004, 0.004, 0.004), 0.008)
    layer._root_lumens = {
        "aortic": SimpleNamespace(chamber="LV", triangles=torch.as_tensor(faces, dtype=torch.long))
    }
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.001, (16, 16, 16))
    frame = SimpleNamespace(positions_m=nodes)
    raster = torch.full((16**3,), 131, dtype=torch.int32)
    raster[:100] = 40  # root wall: not chamber blood, the mask keeps it
    mask = torch.ones(16**3, dtype=torch.bool)
    kept = layer._root_blood_ok(mask, raster.long(), grid, frame)
    inside = layer._root_lumen_volumes(grid, frame, raster.device)[131]
    assert bool(inside.any()) and not bool(inside.all())
    assert bool((kept[raster == 131] == inside[raster == 131]).all())
    assert bool(kept[raster == 40].all())
    # ids of the other ventricle are not the aortic root's: 130 outside any pulmonary root stays
    raster[:] = 130
    assert not bool(layer._root_blood_ok(mask, raster.long(), grid, frame).any())


def test_a_mesh_without_native_root_lumens_keeps_the_mask():
    layer = object.__new__(LayeredAnatomyLayer)
    layer._root_lumens = {}
    mask = torch.ones(8, dtype=torch.bool)
    out = layer._root_blood_ok(mask, torch.full((8,), 131), None, None)
    assert bool(out.all())


def _scene_volumes():
    native = np.zeros((40, 40, 40), np.uint16)
    z, y, x = np.mgrid[:40, :40, :40]
    ball = (x - 20) ** 2 + (y - 20) ** 2 + (z - 20) ** 2 < 14**2
    native[ball] = 30
    native[(x - 20) ** 2 + (y - 20) ** 2 + (z - 20) ** 2 < 9**2] = 131
    return native


def test_a_chest_class_inside_the_envelope_is_a_foreign_voxel_and_a_clean_scene_is_not():
    from cardioforger.imaging import parts as mp

    owned = he.heart_owned_table(mp.part_ids())
    ids = mp.part_ids()
    native = _scene_volumes()
    clean = native.copy()
    assert he.measure(native, clean, 0.0015, owned)["foreign_voxels"] == 0
    bad = native.copy()
    bad[18:22, 18:22, 18:22] = ids["scene:fitted_chest:Subcutaneous tissue"]
    found = he.measure(native, bad, 0.0015, owned)
    assert found["foreign_voxels"] == 64
    assert found["foreign_by_class"] == {str(ids["scene:fitted_chest:Subcutaneous tissue"]): 64}
    assert found["lumen"]["LV"]["not_heart_voxels"] == 64
    # pericardial fluid deep in the heart is foreign too; at its surface it is not (the eroded hull)
    fluid = native.copy()
    fluid[20, 20, 20] = ids["scene:pericardial_fluid"]
    fluid[20, 20, 34] = ids["scene:pericardial_fluid"]  # the epicardial surface, 14 voxels out
    assert he.measure(native, fluid, 0.0015, owned)["foreign_voxels"] == 1
    # a vessel class (the tube that replaced a native wall) is the heart's
    vessel = native.copy()
    vessel[18:22, 18:22, 18:22] = ids["scene:fitted_chest:Aorta"]
    assert he.measure(native, vessel, 0.0015, owned)["foreign_voxels"] == 0


def test_the_root_lumen_is_not_part_of_the_envelope():
    from cardioforger.imaging import parts as mp

    owned = he.heart_owned_table(mp.part_ids())
    native = _scene_volumes()
    native[:, :, 34:40] = 131  # a long native root beyond the heart
    roots = np.zeros(native.shape, bool)
    roots[:, :, 34:40] = True
    painted = native.copy()
    painted[:, :, 34:40] = mp.part_ids()["scene:fitted_chest:Mediastinum"]  # replaced by design
    assert he.measure(native, painted, 0.0015, owned, roots)["foreign_voxels"] == 0
    assert he.measure(native, painted, 0.0015, owned, None)["foreign_voxels"] > 0


def test_cavity_volume_is_the_divergence_theorem_volume():
    nodes, faces = _cube((0.0, 0.0, 0.0), 0.01)
    assert he.cavity_volume_ml(nodes, faces) == pytest.approx(1.0)


def _layer_with_stations(collar=25.0):
    """A layer whose one native root runs along +x from the valve (nodes 5 mm apart)."""
    layer = object.__new__(LayeredAnatomyLayer)
    layer.device = "cpu"
    ids = torch.arange(20)
    station = torch.arange(20, dtype=torch.float64) * 5.0
    layer.__dict__["_root_stations"] = {"aortic": (ids, station, collar)}
    return layer


def test_a_native_root_beyond_its_collar_is_opened_by_station_not_by_half_space():
    layer = _layer_with_stations()
    # the root runs out along x and comes back along y = 0.02 (an arch): node k at x = 0.005 k for
    # k < 10, then back along x
    x = np.concatenate([0.005 * np.arange(10), 0.045 - 0.005 * np.arange(10)])
    y = np.concatenate([np.zeros(10), np.full(10, 0.02)])
    nodes = np.stack([x, y, np.zeros(20)], 1)
    points = torch.tensor(
        [[0.010, 0.0, 0.0], [0.040, 0.0, 0.0], [0.040, 0.02, 0.0], [0.010, 0.02, 0.0]]
    )
    # points 1 and 3 are near the first limb at station 40 and the second at station 55 / 85
    got = layer._root_beyond(points.double(), nodes)
    assert got.tolist() == [False, True, True, True]
    # a point far from the root is nobody's
    assert not bool(layer._root_beyond(torch.tensor([[0.2, 0.2, 0.2]]).double(), nodes).any())


def test_a_root_beyond_open_keeps_ventricular_blood_and_opens_wall_and_root_blood_beyond():
    layer = _layer_with_stations()
    layer._root_lumens = {}  # no closed lumen to test against: blood opens as the mask says
    nodes = np.stack([0.005 * np.arange(20), np.zeros(20), np.zeros(20)], 1)
    points = torch.tensor([[0.010, 0.0, 0.0], [0.080, 0.0, 0.0]]).double()
    raster = torch.tensor([40, 40])
    frame = SimpleNamespace(positions_m=nodes)
    assert layer._root_beyond_open(raster, points, None, frame).tolist() == [False, True]


def test_root_blood_takes_the_class_of_its_vessel_and_the_ventricle_keeps_its_lumen():
    layer = object.__new__(LayeredAnatomyLayer)
    nodes, faces = _cube((0.004, 0.004, 0.004), 0.008)
    layer._root_lumens = {
        "aortic": SimpleNamespace(chamber="LV", triangles=torch.as_tensor(faces, dtype=torch.long))
    }
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.001, (16, 16, 16))
    frame = SimpleNamespace(positions_m=nodes)
    raster = torch.full((16, 16, 16), 131, dtype=torch.int32)
    out = layer.relabel_root_blood(raster, grid, frame)
    inside = layer._root_lumen_volumes(grid, frame, raster.device)[131].reshape(16, 16, 16)
    assert bool((out[inside] == 2830).all())
    assert bool((out[~inside] == 131).all())
    assert bool((raster == 131).all())  # a copy


def test_the_verdict_names_each_fault_and_passes_a_clean_scene():
    from cardioforger.imaging import parts as mp

    owned = he.heart_owned_table(mp.part_ids())
    native = _scene_volumes()
    clean = he.measure(native, native.copy(), 0.0015, owned, mesh_ml={"LV": 1.0})
    clean["lumen"]["LV"]["painted_over_mesh"] = 1.0
    assert he.verdict([clean])["worst_foreign_voxels"] == 0
    painted = native.copy()
    painted[18:22, 18:22, 18:22] = mp.part_ids()["scene:fitted_chest:Mediastinum"]
    bad = he.measure(native, painted, 0.0015, owned, mesh_ml={"LV": 1.0})
    bad["lumen"]["LV"]["painted_over_mesh"] = 0.9
    with pytest.raises(AssertionError, match=r"foreign voxels"):
        he.verdict([bad])
    # the raster against the mesh is a measure with a flag: it refuses nothing
    off = he.measure(native, native.copy(), 0.0015, owned, mesh_ml={"LV": 1.0})
    off["lumen"]["LV"]["painted_over_mesh"] = 1.0044
    got = he.verdict([off])
    assert got["worst_lumen_relative_difference"] == pytest.approx(0.0044)
    assert "painting cannot change it" in got["flags"][0] and "LV, frame 0" in got["flags"][0]
    assert he.verdict([clean])["flags"] == []
    # the painted lumen must equal the native raster's: a native lumen voxel painted in a class
    # of no heart refuses, whatever the mesh volume says
    lost = he.measure(native, painted, 0.0015, owned)
    lost["foreign_voxels"] = 0
    with pytest.raises(AssertionError, match="painted lumen must equal the native raster's"):
        he.verdict([lost])
    stray = he.measure(native, native.copy(), 0.0015, owned, mesh_ml={"LV": 1.0})
    stray["lumen"]["LV"]["painted_over_mesh"] = 1.0
    stray["lumen"]["LV"]["label_outside_cavity_ml"] = 3.0
    with pytest.raises(AssertionError, match="outside its cavity"):
        he.verdict([stray])


def test_root_wall_beside_the_blood_of_another_chamber_is_never_opened():
    layer = object.__new__(LayeredAnatomyLayer)
    nodes, faces = _cube((0.002, 0.002, 0.002), 0.004)  # a root lumen in the corner
    layer._root_lumens = {
        "aortic": SimpleNamespace(chamber="LV", triangles=torch.as_tensor(faces, dtype=torch.long))
    }
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.001, (12, 12, 12))
    frame = SimpleNamespace(positions_m=nodes)
    raster = torch.zeros((12, 12, 12), dtype=torch.int32)
    raster[8:11, 8:11, 8:11] = 132  # right atrial blood, away from the root lumen
    raster[7, 8:11, 8:11] = 40  # root wall against it
    raster[2:6, 2:6, 1] = 40  # root wall under the root lumen, against nothing
    protected = layer.wall_beside_chamber_blood(raster, grid, frame).reshape(12, 12, 12)
    assert bool(protected[7, 8:11, 8:11].all())
    assert not bool(protected[2:6, 2:6, 1].any())
    # blood of the root lumen itself does not protect a wall
    raster[:] = 0
    raster[3:5, 3:5, 3:5] = 131
    raster[3:5, 3:5, 2] = 40
    assert not bool(layer.wall_beside_chamber_blood(raster, grid, frame).any())


def test_root_wall_between_the_two_root_lumens_is_never_opened():
    layer = object.__new__(LayeredAnatomyLayer)
    a_nodes, a_faces = _cube((0.001, 0.001, 0.001), 0.004)  # voxels 1 to 4 along x
    b_nodes, b_faces = _cube((0.006, 0.001, 0.001), 0.004)  # voxels 6 to 9
    layer._root_lumens = {
        "aortic": SimpleNamespace(chamber="LV", triangles=torch.as_tensor(a_faces)),
        "pulmonary": SimpleNamespace(chamber="RV", triangles=torch.as_tensor(b_faces + 8)),
    }
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.001, (11, 6, 6))
    frame = SimpleNamespace(positions_m=np.concatenate([a_nodes, b_nodes]))
    raster = torch.zeros((11, 6, 6), dtype=torch.int32)
    raster[1:5, 1:5, 1:5] = 131
    raster[6:10, 1:5, 1:5] = 130
    raster[5, 1:5, 1:5] = 40  # one wall voxel thick between the two lumens
    raster[0, 1:5, 1:5] = 40  # wall on the outer face of the first lumen only
    protected = layer.wall_beside_chamber_blood(raster, grid, frame).reshape(11, 6, 6)
    assert bool(protected[5, 1:5, 1:5].all())
    assert not bool(protected[0, 1:5, 1:5].any())


def test_a_root_wall_voxel_belongs_to_the_root_whose_surface_is_nearest_not_whose_valve():
    # the aortic root runs along x from 0 to 0.07 m; the pulmonary valve sits beside its far end
    aortic = np.stack([np.linspace(0.0, 0.07, 15), np.zeros(15), np.zeros(15)], axis=1)
    pulmonary = np.array([[0.065, 0.03, 0.0], [0.065, 0.05, 0.0]])
    points = np.array([[0.060, 0.004, 0.0], [0.065, 0.04, 0.0]])
    owner = he.root_owner(points, [aortic, pulmonary])
    np.testing.assert_array_equal(owner, [0, 1])
    # by valve distance (aortic valve at the origin, pulmonary valve at 0.065, 0.03) the first
    # point is 60 mm from the aortic valve and 27 mm from the pulmonary one: the wrong root
    valves = np.array([[0.0, 0.0, 0.0], [0.065, 0.03, 0.0]])
    by_valve = np.argmin(np.linalg.norm(points[:, None] - valves[None], axis=2), axis=1)
    assert by_valve[0] == 1


def _envelope_by_argwhere(heart, closing=he.CLOSING_VOXELS, erosion=he.EROSION_VOXELS):
    """The envelope as it was written before its box came from the three projections."""
    from scipy import ndimage as ndi

    out = np.zeros_like(heart)
    if not heart.any():
        return out
    low = np.maximum(np.argwhere(heart).min(0) - closing - 1, 0)
    high = np.minimum(np.argwhere(heart).max(0) + closing + 2, heart.shape)
    box = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
    ball = ndi.generate_binary_structure(3, 1)
    hull = heart[box]
    if closing:
        hull = ndi.binary_closing(hull, ball, iterations=closing, border_value=0)
    hull = ndi.binary_fill_holes(hull)
    if erosion:
        hull = ndi.binary_erosion(hull, ball, iterations=erosion, border_value=0)
    out[box] = hull
    return out


def test_the_envelope_box_from_projections_is_the_box_of_every_true_voxel():
    rng = np.random.default_rng(3)
    cases = [
        rng.random(shape) < density
        for shape in ((9, 12, 7), (20, 16, 18), (5, 5, 5))
        for density in (0.02, 0.2, 0.7)
    ]
    shell = np.zeros((16, 16, 16), bool)  # a hollow ball touching the volume's faces
    grid = np.indices(shell.shape).reshape(3, -1).T - 7.5
    radius = np.linalg.norm(grid, axis=1).reshape(shell.shape)
    shell[(radius < 8.0) & (radius > 5.0)] = True
    cases += [shell, np.ones((4, 5, 6), bool), np.zeros((4, 5, 6), bool)]
    single = np.zeros((7, 7, 7), bool)
    single[0, 6, 3] = True  # one voxel in a corner region
    cases.append(single)
    for heart in cases:
        for closing, erosion in ((0, 1), (0, 0), (1, 1), (2, 1)):
            expected = _envelope_by_argwhere(heart, closing, erosion)
            found = he.envelope(heart, closing, erosion)
            assert found.dtype == expected.dtype and np.array_equal(found, expected)
        if heart.any():
            first, last = he._extent(heart)
            where = np.argwhere(heart)
            assert (first == where.min(0)).all() and (last == where.max(0)).all()


def test_a_table_lookup_answers_isin_for_every_volume_it_takes_and_isin_for_the_rest():
    from cardioforger.imaging import parts as mp

    rng = np.random.default_rng(5)
    palette = np.array([0, 30, 33, 40, 130, 131, 2001, 2830, 65535])
    wanted_sets = [(131,), (130, 131, 2830, 2831), {30, 33}, [65535], [0], [], [70000], [-1, 30]]
    for dtype in (np.uint16, np.int32, np.int64, np.uint8):
        volume = rng.choice(palette, size=(7, 9, 5)).astype(dtype, casting="unsafe")
        if dtype == np.uint8:
            volume = (volume % 251).astype(np.uint8)
        for wanted in wanted_sets:
            found = mp.ids_in(volume, wanted)
            expected = np.isin(volume, list(wanted))
            assert found.dtype == bool and found.shape == volume.shape
            assert np.array_equal(found, expected)
    # values the table cannot hold go to isin itself
    for volume in (
        np.array([[-3, 4, 70000]], np.int64),
        np.array([[0.5, 4.0]]),
        np.zeros((0, 3), np.int32),
        np.array([[1, 2**40]], np.int64),
    ):
        assert np.array_equal(mp.ids_in(volume, (4, 70000)), np.isin(volume, [4, 70000]))
    # the answer is a new array: callers combine it in place
    volume = np.full((3, 3), 131, np.int32)
    first = mp.ids_in(volume, (131,))
    first &= False
    assert mp.ids_in(volume, (131,)).all()
