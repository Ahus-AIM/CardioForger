import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork
from cardioforger.imaging.scene import coronary_tree


def fixture(tmp_path, monkeypatch):
    reference = torch.tensor(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=torch.float64
    )
    points = [[0.01, 0.01, 0.003], [0.02, 0.01, 0.003], [0.03, 0.02, 0.003], [0.03, 0.005, 0.003]]
    nodes = {str(i): Junction(str(i), np.array(p), str(i)) for i, p in enumerate(points)}
    edges = {}
    for name, a, b in [("main", 0, 1), ("daughter1", 1, 2), ("daughter2", 1, 3)]:
        edges[name] = Segment(
            name,
            name,
            name,
            "coronary_artery",
            str(a),
            str(b),
            np.array([points[a], points[b]]),
            np.array([0.001, 0.0008]),
            0.0003,
            "analytic test",
        )
    network = VascularNetwork(nodes, edges, {"geometry_screen": {"status": "verified_limited"}})
    bundle = tmp_path / "network"
    network.save(bundle)
    manifest = bundle / "vascular.json"
    spec = dict(
        format=coronary_tree.FORMAT,
        network=str(manifest),
        network_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        reference_sha256=hashlib.sha256(reference.numpy().tobytes()).hexdigest(),
        plaque=[],
        provenance="analytic test",
    )
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(spec))
    parts = SimpleNamespace(
        cells=torch.zeros((0, 4), dtype=torch.long), mesh_identity="analytic", node_count=3
    )
    surface = SimpleNamespace(triangles=torch.tensor([[0, 1, 2]]))
    monkeypatch.setattr(coronary_tree, "epicardial_surface", lambda *_: surface)
    return parts, reference, recipe, spec


def test_branch_motion_preserves_reference_shared_endpoints_and_rigid_rotation(
    tmp_path, monkeypatch
):
    parts, ref, recipe, _ = fixture(tmp_path, monkeypatch)
    layer = coronary_tree.CoronaryTreeLayer.build(parts, ref, recipe)
    reference = layer.controls(SimpleNamespace(positions_m=ref))
    for control, tube in zip(reference, layer.tubes, strict=True):
        torch.testing.assert_close(control, tube.control_ref, atol=1e-14, rtol=0)
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    shift = torch.tensor([0.03, -0.02, 0.01], dtype=torch.float64)
    moved = layer.controls(SimpleNamespace(positions_m=ref @ rotation.T + shift))
    for x, y in zip(reference, moved, strict=True):
        torch.testing.assert_close(y, x @ rotation.T + shift, atol=1e-14, rtol=0)
    torch.testing.assert_close(moved[0][-1], moved[1][0], atol=1e-14, rtol=0)
    torch.testing.assert_close(moved[0][-1], moved[2][0], atol=1e-14, rtol=0)


def test_prepared_tree_rejects_different_reference_and_out_of_range_plaque(tmp_path, monkeypatch):
    parts, ref, recipe, spec = fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="reference nodes"):
        coronary_tree.CoronaryTreeLayer.build(parts, ref + 0.01, recipe)
    spec["plaque"] = [dict(vessel="main", start_m=0.009, length_m=0.01, thickness_m=0.0002)]
    recipe.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="exceeds"):
        coronary_tree.CoronaryTreeLayer.build(parts, ref, recipe)


def test_approximating_spline_rejects_pointwise_jitter_and_keeps_junctions():
    s = np.linspace(0, 0.08, 161)
    fit = coronary_tree._approximation(s)
    trend = np.c_[0.002 * np.sin(np.pi * s / s[-1]), s * 0.03, s * 0]
    noisy = trend.copy()
    noisy[1:-1, 0] += 0.0005 * (-1.0) ** np.arange(len(s) - 2)
    smooth = fit @ noisy
    np.testing.assert_allclose(smooth[[0, -1]], noisy[[0, -1]], atol=1e-14)
    assert np.max(np.abs(smooth - trend)) < 0.00008
    assert np.max(np.abs(smooth - noisy)) > 0.0004


def test_prepared_coronaries_share_surrounding_tissue_motion(tmp_path, monkeypatch):
    parts, ref, recipe, _ = fixture(tmp_path, monkeypatch)
    layer = coronary_tree.CoronaryTreeLayer.build(parts, ref, recipe)
    shift = torch.tensor([0.003, -0.002, 0.001], dtype=ref.dtype)
    motion = SimpleNamespace(forward=lambda points, positions: points + shift)
    anatomy = SimpleNamespace(
        _source_positions=lambda: ref,
        motion=motion,
        model=SimpleNamespace(identity="analytic"),
        surroundings_motion="heart_attached",
    )
    layer.bind_anatomy(anatomy)
    moved = layer.controls(SimpleNamespace(positions_m=ref + 0.02))
    for source, current in zip(layer.source_controls, moved, strict=True):
        torch.testing.assert_close(current, source + shift, atol=1e-14, rtol=0)
    torch.testing.assert_close(moved[0][-1], moved[1][0], atol=1e-14, rtol=0)
    anatomy.motion = None
    for source, current in zip(layer.source_controls, layer.controls(None), strict=True):
        torch.testing.assert_close(current, source, atol=0, rtol=0)


@pytest.mark.parametrize("nonrigid", [False, True])
def test_rf_certificate_contains_cloud_and_interfaces_and_invalidates_static_cache(
    tmp_path, monkeypatch, nonrigid
):
    parts, ref, recipe, _ = fixture(tmp_path, monkeypatch)
    layer = coronary_tree.CoronaryTreeLayer.build(parts, ref, recipe)
    layer.node_count = 100000
    shift = torch.tensor([0.012, -0.008, 0.003], dtype=ref.dtype)

    def forward(points, positions):
        return points + shift * (torch.sin(points * 100) if nonrigid else 1)

    motion = SimpleNamespace(forward=forward)
    anatomy = SimpleNamespace(
        _source_positions=lambda: ref,
        motion=motion,
        model=SimpleNamespace(identity="analytic"),
        surroundings_motion="heart_attached",
    )
    layer.bind_anatomy(anatomy)
    frame = SimpleNamespace(positions_m=ref)
    origin = torch.tensor([0.01, -0.02, 0.01], dtype=ref.dtype)
    cloud = layer.scatterers(0.1, 41)
    reach = float(shift.norm())
    bound = cloud.rf_record_radius_bound([frame], origin, motion_reach=lambda _: reach)
    assert bound is not None
    actual = [cloud.move(frame), *(interface.positions for interface in layer.interfaces(frame))]
    assert max(float((points - origin).norm(dim=1).max()) for points in actual) <= bound
    assert layer.rf_record_radius_bound([frame], origin) is None
    assert layer.rf_record_radius_bound([frame], origin, motion_reach=lambda _: None) is None
    assert (
        layer.rf_record_radius_bound([frame], origin, motion_reach=lambda _: float("nan")) is None
    )
    previous = layer.rf_record_radius_bound([frame], origin, motion_reach=lambda _: reach)
    origin.add_(0.1)
    assert layer.rf_record_radius_bound([frame], origin, motion_reach=lambda _: reach) > previous
    for source in layer.source_controls:
        source.add_(0.1)
    assert layer.rf_record_radius_bound([frame], origin, motion_reach=lambda _: reach) != previous


@pytest.mark.parametrize("numpy_input", [False, True])
def test_legacy_coronary_attachment_certificate_contains_deformed_cloud_and_interfaces(
    tmp_path, monkeypatch, numpy_input
):
    from cardioforger.imaging.scene.coronaries import CoronaryLayer

    parts, ref, recipe, _ = fixture(tmp_path, monkeypatch)
    reference = coronary_tree.CoronaryTreeLayer.build(parts, ref, recipe)
    layer = object.__new__(CoronaryLayer)
    layer.__dict__.update(reference.__dict__)
    layer.node_count = 100000
    layer.surface = SimpleNamespace(triangles=torch.tensor([[0, 1, 2]]), node_count=3)
    attached = []
    for tube in layer.tubes:
        xy = tube.control_ref[:, :2] / 0.1
        bary = torch.cat((1 - xy.sum(1, keepdim=True), xy), dim=1)
        attached.append((torch.zeros(len(xy), dtype=torch.long), bary, tube.control_ref[:, 2]))
    layer.scene = SimpleNamespace(attach=attached)
    frame = SimpleNamespace(positions_m=ref + torch.tensor([0.02, 0.01, -0.003]))
    frame.positions_m[2, 2] += 0.007
    origin = torch.tensor([0.01, -0.02, 0.01], dtype=ref.dtype)
    if numpy_input:
        frame.positions_m = frame.positions_m.numpy()
    cloud = layer.scatterers(0.1, 41)
    bound = cloud.rf_record_radius_bound([frame], origin)
    positions = torch.as_tensor(frame.positions_m)
    reference_bound = [float(origin.norm())]
    for (tri_id, bary, lift), tube in zip(layer.scene.attach, layer.tubes, strict=True):
        base = (bary[..., None] * positions[layer.surface.triangles[tri_id]]).sum(1)
        reference_bound.append(
            float(
                1.25 * ((base - origin).norm(dim=1) + lift.abs()).max()
                + 12 * (tube.radius.max() + tube.wall_m)
            )
        )
    assert abs(bound - (max(reference_bound) + 1e-6)) < 1e-14
    actual = [cloud.move(frame), *(item.positions for item in layer.interfaces(frame))]
    assert max(float((points - origin).norm(dim=1).max()) for points in actual) <= bound
    context = SimpleNamespace(native_vertex_radius=(positions - origin).norm(dim=1).max())
    reused = cloud.rf_record_radius_bound([frame], origin, motion_reach=context)
    assert max(float((points - origin).norm(dim=1).max()) for points in actual) <= reused
    context.native_vertex_radius.fill_(float("nan"))
    assert cloud.rf_record_radius_bound([frame], origin, motion_reach=context) is None


def _bound_ostium(tmp_path, monkeypatch, forward):
    """A layer with one ostium connector of three control points whose root end lies in a cloud
    of mesh nodes, and an anatomy whose pericardial transport is ``forward``."""
    parts, ref, recipe, _ = fixture(tmp_path, monkeypatch)
    layer = coronary_tree.CoronaryTreeLayer.build(parts, ref, recipe)
    rng = np.random.default_rng(3)
    nodes = torch.as_tensor(rng.uniform(-0.006, 0.006, (60, 3)) + np.array([0.03, 0.0, 0.0]))
    control = torch.tensor(
        [[0.034, 0.012, 0.0], [0.032, 0.006, 0.0], [0.03, 0.0, 0.0]], dtype=torch.float64
    )
    layer.ostial_source = [control]
    layer.ostial_smoothers = [torch.eye(3, dtype=torch.float64)]
    layer.ostial_root_patch = layer._root_patches(nodes)
    layer.anatomy = SimpleNamespace(motion=SimpleNamespace(forward=forward))
    return layer, nodes, control


def test_the_root_end_of_an_ostium_follows_the_native_mesh_where_the_transport_does_not(
    tmp_path, monkeypatch
):
    # the root moves 5 mm; the pericardial transport leaves the connector where it was (the root
    # end lies outside the sac band): the end must still be carried by the nodes around it
    layer, nodes, control = _bound_ostium(tmp_path, monkeypatch, lambda points, positions: points)
    shift = torch.tensor([0.005, 0.0, 0.0], dtype=torch.float64)
    controls = layer.ostial_controls(SimpleNamespace(positions_m=nodes + shift))[0]
    torch.testing.assert_close(controls[-1], control[-1] + shift, atol=1e-9, rtol=0)
    torch.testing.assert_close(controls[0], control[0], atol=1e-12, rtol=0)  # the tube's end stays
    middle = controls[1] - control[1]
    assert 0.0005 < float(middle[0]) < 0.0045  # carried part of the way (arc length)


def test_a_root_end_that_the_transport_already_moves_with_the_mesh_is_unchanged(
    tmp_path, monkeypatch
):
    shift = torch.tensor([0.003, -0.002, 0.001], dtype=torch.float64)
    layer, nodes, control = _bound_ostium(tmp_path, monkeypatch, lambda p, positions: p + shift)
    controls = layer.ostial_controls(SimpleNamespace(positions_m=nodes + shift))[0]
    torch.testing.assert_close(controls, control + shift, atol=1e-9, rtol=0)
