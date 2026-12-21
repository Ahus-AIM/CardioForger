"""Independent transfer checks, including deliberate nearest-centroid extrapolation."""

import numpy as np
import pytest
import torch

from cardioforger.coupling.mapping import (
    EPMapping,
    barycentric,
    nearest_centroid_mapping,
    reverse_point_mapping,
)


def test_nearest_cell_centroid_extrapolates_and_reproduces_affine_field():
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [3.0, 0.0, 1.0],
        ]
    )
    cells = np.arange(8).reshape(2, 4)
    queries = np.array([[0.1, 0.2, 0.3], [2.9, 0.2, 0.4], [1.4, 0.2, 0.3]])
    points, weights, selected, _ = nearest_centroid_mapping(nodes, cells, queries)
    expected = ((queries[:, None] - nodes[cells].mean(1)) ** 2).sum(2).argmin(1)
    np.testing.assert_array_equal(selected, expected)
    assert (weights < 0).any(), "outside coordinates must not be clipped"
    values = nodes @ np.array([2.0, -3.0, 5.0]) + 7
    np.testing.assert_allclose((values[points] * weights).sum(1), queries @ [2.0, -3.0, 5.0] + 7)
    np.testing.assert_allclose(weights.sum(1), 1)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_mapping_apply_on_device(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    points = torch.tensor([[0, 1, 2, 3]], device=device)
    weights = torch.tensor([[-0.1, 0.2, 0.3, 0.6]], dtype=torch.float64, device=device)
    mapping = EPMapping(points, weights, {})
    values = torch.tensor([3.0, 5.0, 7.0, 11.0], dtype=torch.float64, device=device)
    actual = mapping.interpolate(values)
    torch.testing.assert_close(actual, actual.new_tensor([9.4]))
    assert actual.device == values.device


def test_barycentric_permuted_tetrahedron():
    tet = np.array([[[2.0, 1.0, 3.0], [4.0, 2.0, 3.0], [2.0, 4.0, 4.0], [1.0, 1.0, 6.0]]])
    weight = np.array([[0.4, -0.2, 0.3, 0.5]])
    point = (tet * weight[..., None]).sum(1)
    np.testing.assert_allclose(barycentric(point, tet), weight, atol=1e-14)


def test_reverse_serial_owner_priority_and_gpu_application():
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
    queries = np.array([[0.2, 0.3, 0.1], [-0.05, 0.2, 0.3], [3.0, 3.0, 3.0]]) * 1000
    owner, points, weights, mapped = reverse_point_mapping(
        queries, nodes, cells, np.ones(2, dtype=bool)
    )
    # Last containing cell, first tolerance-only cell, then explicit unmapped.
    np.testing.assert_array_equal(owner[:2], [1, 0])
    np.testing.assert_array_equal(mapped, [True, True, False])
    mapping = EPMapping(
        torch.zeros((1, 4), dtype=torch.int64),
        torch.zeros((1, 4)),
        {},
        torch.as_tensor(points),
        torch.as_tensor(weights),
        torch.as_tensor(owner),
        torch.as_tensor(mapped),
    )
    moved = torch.as_tensor(nodes) * 2 + 3
    torch.testing.assert_close(
        mapping.positions(moved)[:2], torch.as_tensor(queries[:2] / 1000 * 2 + 3)
    )
    torch.testing.assert_close(
        mapping.stretch(torch.tensor([1.1, 1.2])), torch.tensor([1.2, 1.1, 0.0])
    )


def _offset_cells():
    base = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    nodes = np.concatenate((base + np.array([0.04, 0, 0]), base))
    return nodes, np.arange(8).reshape(2, 4)


def test_minimum_extrapolation_replaces_first_tolerated_owner_without_clipping():
    nodes, cells = _offset_cells()
    query = np.array([[-5e-6, 0.2, 0.3]]) * 1000
    old_owner, _, _, _ = reverse_point_mapping(query, nodes, cells, np.ones(2, bool))
    owner, points, weights, mapped = reverse_point_mapping(
        query, nodes, cells, np.ones(2, bool), policy="minimum-extrapolation"
    )
    np.testing.assert_array_equal(old_owner, [0])
    np.testing.assert_array_equal(owner, [1])
    assert mapped.all()
    assert weights.min() < 0, "the source point must not be clipped or projected"
    np.testing.assert_allclose(weights.sum(1), 1)
    np.testing.assert_allclose((nodes[points] * weights[..., None]).sum(1), query / 1000)
    values = nodes @ np.array([2.0, -3.0, 4.0]) + 7
    np.testing.assert_allclose((values[points] * weights).sum(1), query / 1000 @ [2, -3, 4] + 7)


def test_robust_ownership_is_independent_of_cell_order_and_worker_count():
    nodes, cells = _offset_cells()
    queries = np.array([[-5e-6, 0.2, 0.3], [0.1, 0.2, 0.3]]) * 1000
    # The deepest interior beats the upstream last-containing-cell convention.
    first = reverse_point_mapping(
        queries, nodes, cells, np.ones(2, bool), policy="minimum-extrapolation", workers=1
    )
    second = reverse_point_mapping(
        queries,
        nodes,
        cells[::-1],
        np.ones(2, bool),
        policy="minimum-extrapolation",
        workers=2,
    )
    np.testing.assert_array_equal(first[1], second[1])
    np.testing.assert_array_equal(first[2], second[2])
    np.testing.assert_array_equal(first[3], second[3])
    # Geometrically duplicate cells tie by sorted vertex IDs, rather than row order.
    duplicate_nodes = np.concatenate((nodes[4:], nodes[4:]))
    duplicate = reverse_point_mapping(
        queries,
        duplicate_nodes,
        cells[::-1],
        np.ones(2, bool),
        policy="minimum-extrapolation",
    )
    np.testing.assert_array_equal(duplicate[1], np.tile([0, 1, 2, 3], (2, 1)))


def test_robust_tolerance_is_explicit_and_unmapped_nodes_are_not_widened():
    nodes, cells = _offset_cells()
    queries = np.array([[-5e-6, 0.2, 0.3], [-2e-5, 0.2, 0.3]]) * 1000
    result = reverse_point_mapping(
        queries, nodes, cells, np.ones(2, bool), policy="minimum-extrapolation"
    )
    np.testing.assert_array_equal(result[3], [True, False])
    np.testing.assert_array_equal(result[2][1], np.zeros(4))
    widened = reverse_point_mapping(
        queries,
        nodes,
        cells,
        np.ones(2, bool),
        policy="minimum-extrapolation",
        tolerance=3e-5,
    )
    assert widened[3].all()
    inactive = reverse_point_mapping(
        queries, nodes, cells, np.array([True, False]), policy="minimum-extrapolation"
    )
    assert not inactive[3].any()


@pytest.mark.parametrize("tolerance", [-1, np.nan, np.inf, 0.10001])
def test_robust_tolerance_rejects_invalid_values(tolerance):
    nodes, cells = _offset_cells()
    with pytest.raises(ValueError, match="tolerance"):
        reverse_point_mapping(
            nodes[:1] * 1000,
            nodes,
            cells,
            np.ones(2, bool),
            policy="minimum-extrapolation",
            tolerance=tolerance,
        )


def test_upstream_default_and_explicit_mode_remain_identical():
    nodes, cells = _offset_cells()
    queries = np.array([[-0.05, 0.2, 0.3], [0.1, 0.2, 0.3]]) * 1000
    default = reverse_point_mapping(queries, nodes, cells, np.ones(2, bool))
    explicit = reverse_point_mapping(queries, nodes, cells, np.ones(2, bool), policy="upstream")
    for actual, expected in zip(default, explicit, strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(default[0], [0, 1])
    with pytest.raises(ValueError, match="fixed"):
        reverse_point_mapping(queries, nodes, cells, np.ones(2, bool), tolerance=1e-5)


def test_preparation_records_distinct_reference_policy_and_mapping_hash(tmp_path):
    import hashlib
    import json

    import meshio

    from cardioforger.coupling.mapping import prepare_ep_mapping

    nodes, cells = _offset_cells()
    case = tmp_path / "case"
    case.mkdir()
    parameters = np.zeros((2, 11))
    parameters[:, 10] = 31
    np.savez(
        case / "case.npz",
        nodes=nodes * 0.9,
        original_nodes=nodes,
        cells=cells,
        parameters=parameters,
    )
    ep = tmp_path / "ep.vtu"
    meshio.write(ep, meshio.Mesh(nodes[4:] * 1000, [("tetra", [[0, 1, 2, 3]])]))
    upstream = prepare_ep_mapping(ep, case, tmp_path / "upstream", reverse=True)
    robust = prepare_ep_mapping(
        ep, case, tmp_path / "robust", reverse=True, reverse_policy="minimum-extrapolation"
    )
    assert "reverse_policy" not in upstream, "preserve upstream checkpoint metadata"
    assert robust["reverse_policy"] == "minimum-extrapolation-v1"
    assert robust["reverse_barycentric_tolerance"] == 1e-5
    assert robust["reverse_unmapped_nodes"] == 0
    assert "incompatible" in robust["reverse_reference_geometry"]
    assert "not physiologically validated" in robust["validation_scope"]
    with (tmp_path / "robust" / "mapping.npz").open("rb") as stream:
        assert robust["mapping_sha256"] == hashlib.file_digest(stream, "sha256").hexdigest()
    assert json.loads((tmp_path / "robust" / "mapping.json").read_text()) == robust
    with (
        np.load(tmp_path / "upstream" / "mapping.npz") as old,
        np.load(tmp_path / "robust" / "mapping.npz") as new,
    ):
        for key in ("points", "weights", "ep_cells", "coupled"):
            np.testing.assert_array_equal(old[key], new[key])


def test_preparation_rejects_incomplete_robust_mapping_before_publication(tmp_path):
    import meshio

    from cardioforger.coupling.mapping import prepare_ep_mapping

    nodes, cells = _offset_cells()
    case = tmp_path / "case"
    case.mkdir()
    parameters = np.zeros((2, 11))
    parameters[:, 10] = 31
    np.savez(case / "case.npz", nodes=nodes, cells=cells, parameters=parameters)
    ep = tmp_path / "outside.vtu"
    meshio.write(
        ep, meshio.Mesh((nodes[4:] + np.array([-2e-5, 0, 0])) * 1000, [("tetra", [[0, 1, 2, 3]])])
    )
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="nodes unmapped; no mapping was published"):
        prepare_ep_mapping(ep, case, output, reverse=True, reverse_policy="minimum-extrapolation")
    assert not (output / "mapping.npz").exists()
    assert not (output / "mapping.json").exists()


def test_robust_tolerance_checks_upper_coordinate_bound_too():
    base = np.eye(4, 3, k=-1)
    cells = np.array([[0, 1, 2, 3]])
    # Every negative weight is within 1.5e-5, but the positive coordinate is not.
    query = np.array([[1.00002, -1e-5, -1e-5]]) * 1000
    result = reverse_point_mapping(
        query,
        base,
        cells,
        np.ones(1, bool),
        policy="minimum-extrapolation",
        tolerance=1.5e-5,
    )
    assert not result[3].any()


def test_load_rejects_changed_arrays_with_unchanged_mapping_identity(tmp_path):
    import hashlib
    import json

    from cardioforger.coupling.mapping import load_ep_mapping

    archive = tmp_path / "mapping.npz"
    np.savez(archive, points=np.array([[0, 1, 2, 3]]), weights=np.full((1, 4), 0.25))
    metadata = {"mapping_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
    (tmp_path / "mapping.json").write_text(json.dumps(metadata))
    loaded = load_ep_mapping(tmp_path, "cpu")
    assert loaded.metadata == metadata
    np.savez(archive, points=np.array([[0, 1, 2, 3]]), weights=np.full((1, 4), 0.5))
    with pytest.raises(ValueError, match="fingerprint"):
        load_ep_mapping(tmp_path, "cpu")


def _containing_problem():
    # The tiny exterior tet has the nearer centroid; only the large tet contains
    # the query near its tip. A fixed nearest-k locator has no coverage guarantee.
    large = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], dtype=float)
    small = np.eye(4, 3, k=-1) * 0.1 + [0.3, 0, 0]
    return np.r_[large, small], np.arange(8).reshape(2, 4)


def test_containing_search_finds_distant_centroid_and_preserves_affine_positive_fields():
    from cardioforger.coupling.forward_mapping import containing_tetrahedron_mapping

    nodes, cells = _containing_problem()
    query = np.array([[0.05, 0.05, 0.05], [30, 0, 0]])
    old = nearest_centroid_mapping(nodes, cells, query)
    assert old[2][0] == 1 and old[1][0].min() < 0
    result = containing_tetrahedron_mapping(nodes, cells, query, [2, 2], [30, 30])
    np.testing.assert_array_equal(result.mapped, [True, False])
    assert result.elements[0] == 0 and result.elements[1] == -1
    weights, points = result.weights[:1], result.points[:1]
    assert weights.min() >= 0
    np.testing.assert_allclose(weights.sum(1), 1)
    np.testing.assert_allclose((nodes[points] * weights[..., None]).sum(1), query[:1])
    values = 3 + nodes @ [1.0, 2.0, 3.0]
    interpolated = (values[points] * weights).sum(1)
    np.testing.assert_allclose(interpolated, 3 + query[:1] @ [1, 2, 3])
    assert values[points].min() <= interpolated[0] <= values[points].max()
    assert result.summary["no_containing_tetrahedron"] == 1


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    (
        ([32, 32], 30, "incompatible_only"),
        ([999, 999], 30, "unknown_material_queries"),
        ([2, 2], 999, "unknown_material_queries"),
    ),
)
def test_containing_search_blocks_incompatible_and_unknown_tissues(source, target, expected):
    from cardioforger.coupling.forward_mapping import containing_tetrahedron_mapping

    nodes, cells = _containing_problem()
    result = containing_tetrahedron_mapping(nodes, cells, [[1, 1, 1]], source, [target])
    assert not result.mapped.any()
    assert result.summary[expected] == 1


def test_containing_search_blocks_material_ambiguity_even_inside_compatible_family():
    from cardioforger.coupling.forward_mapping import containing_tetrahedron_mapping

    nodes, _ = _containing_problem()
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
    result = containing_tetrahedron_mapping(nodes, cells, [[1, 1, 1]], [1, 2], [30])
    assert result.containing_count.tolist() == [2]
    assert result.compatible_count.tolist() == [2]
    assert result.ambiguous.all() and not result.mapped.any()


def test_containing_ties_are_canonical_and_tolerance_is_signed_not_clipped():
    from cardioforger.coupling.forward_mapping import containing_tetrahedron_mapping

    nodes, cells = _offset_cells()
    queries = np.array([[-5e-11, 0.2, 0.3], [0.1, 0.2, 0.3]])
    first = containing_tetrahedron_mapping(nodes, cells, queries, [2, 2], [31, 31])
    second = containing_tetrahedron_mapping(
        nodes, cells[::-1], queries, [2, 2], [31, 31], workers=2
    )
    np.testing.assert_array_equal(first.points, second.points)
    np.testing.assert_array_equal(first.weights, second.weights)
    assert first.mapped.all() and first.weights[0].min() < 0
    np.testing.assert_allclose((nodes[first.points] * first.weights[..., None]).sum(1), queries)
    strict = containing_tetrahedron_mapping(nodes, cells, queries, [2, 2], [31, 31], tolerance=0)
    assert not strict.mapped[0]


@pytest.mark.parametrize("tolerance", [-1, np.nan, np.inf, 1.00001e-5])
def test_containing_tolerance_rejects_unbounded_or_nonfinite_values(tolerance):
    from cardioforger.coupling.forward_mapping import containing_tetrahedron_mapping

    nodes, cells = _containing_problem()
    with pytest.raises(ValueError, match="tolerance"):
        containing_tetrahedron_mapping(nodes, cells, [[1, 1, 1]], [2, 2], [30], tolerance=tolerance)


def _prepare_containing_case(tmp_path, source_material=2, target_material=30):
    import meshio

    nodes = np.eye(4, 3, k=-1)
    case = tmp_path / "case"
    case.mkdir()
    parameters = np.zeros((1, 11))
    parameters[:, 10] = target_material
    np.savez(
        case / "case.npz",
        nodes=nodes,
        original_nodes=nodes,
        cells=[[0, 1, 2, 3]],
        parameters=parameters,
    )
    ep = tmp_path / "ep.vtu"
    meshio.write(
        ep,
        meshio.Mesh(
            nodes * 1000,
            [("tetra", [[0, 1, 2, 3]])],
            cell_data={"Material": [np.array([source_material])]},
        ),
    )
    return ep, case


def test_corrected_forward_preparation_has_fresh_hash_flags_and_unchanged_default(tmp_path):
    import json

    from cardioforger.coupling.mapping import load_ep_mapping, prepare_ep_mapping

    ep, case = _prepare_containing_case(tmp_path)
    old = prepare_ep_mapping(ep, case, tmp_path / "old")
    assert "forward_policy" not in old and "mapping_sha256" not in old
    new = prepare_ep_mapping(ep, case, tmp_path / "new", forward_policy="containing-tissue")
    assert new["forward_policy"] == "containing-tissue-v1"
    assert "centroid_ties" not in new
    assert "global vertex IDs" in new["forward_ties"]
    assert new["forward_coverage"]["unmatched"] == 0
    assert new["forward_barycentric_tolerance"] == 1e-10
    assert "incompatible" in new["forward_reference_geometry"]
    mapping = load_ep_mapping(tmp_path / "new", "cpu")
    np.testing.assert_allclose(mapping.interpolate(torch.ones(4)).numpy(), [1])
    with np.load(tmp_path / "new" / "mapping.npz") as d:
        arrays = {k: d[k] for k in d.files}
    arrays["forward_ambiguous"][0] = True
    np.savez(tmp_path / "new" / "mapping.npz", **arrays)
    with pytest.raises(ValueError, match="fingerprint"):
        load_ep_mapping(tmp_path / "new", "cpu")
    import hashlib

    # A matching archive hash is not a coverage certificate.
    new["mapping_sha256"] = hashlib.sha256(
        (tmp_path / "new" / "mapping.npz").read_bytes()
    ).hexdigest()
    (tmp_path / "new" / "mapping.json").write_text(json.dumps(new))
    with pytest.raises(ValueError, match="unresolved"):
        load_ep_mapping(tmp_path / "new", "cpu")
    with pytest.raises(FileExistsError, match="fresh"):
        prepare_ep_mapping(ep, case, tmp_path / "old", forward_policy="containing-tissue")


def test_corrected_forward_promotes_float32_cm_before_centroid_and_unit_conversion(tmp_path):
    import meshio

    from cardioforger.coupling.mapping import prepare_ep_mapping

    # The exact centroid lies between float32 coordinate values. Averaging in
    # float32 first, or converting large coordinates to mm first, loses it.
    nodes = (np.eye(4, 3, k=-1) * 0.0234375 + 100000).astype(np.float32)
    case = tmp_path / "case"
    case.mkdir()
    parameters = np.zeros((1, 11))
    parameters[:, 10] = 30
    np.savez(
        case / "case.npz",
        nodes=nodes,
        original_nodes=nodes,
        cells=[[0, 1, 2, 3]],
        parameters=parameters,
    )
    ep = tmp_path / "ep.vtu"
    meshio.write(
        ep,
        meshio.Mesh(
            nodes.astype(np.float64) * 1000,
            [("tetra", [[0, 1, 2, 3]])],
            cell_data={"Material": [np.array([2])]},
        ),
    )
    prepare_ep_mapping(ep, case, tmp_path / "map", forward_policy="containing-tissue")
    with np.load(tmp_path / "map" / "mapping.npz") as d:
        np.testing.assert_allclose(d["weights"], np.full((1, 4), 0.25), rtol=0, atol=1e-13)


def test_corrected_forward_preparation_blocks_missing_tissue_before_map_publication(tmp_path):
    from cardioforger.coupling.mapping import prepare_ep_mapping

    ep, case = _prepare_containing_case(tmp_path, source_material=32)
    output = tmp_path / "blocked"
    with pytest.raises(ValueError, match="no map published"):
        prepare_ep_mapping(ep, case, output, forward_policy="containing-tissue")
    assert (output / "forward-diagnostics.npz").exists()
    assert (output / "forward-diagnostics.json").exists()
    assert not (output / "mapping.npz").exists()
    assert not (output / "mapping.json").exists()


def test_changed_forward_policy_cannot_load_a_legacy_checkpoint(tmp_path):
    from test_checkpoint import accepted_state, fake_heart

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint

    heart = fake_heart()
    state = accepted_state()
    checkpoint = tmp_path / "legacy.pt"
    save_checkpoint(checkpoint, heart, state)
    original_voltage = heart.electrical.voltage.clone()
    heart.mapping.metadata = {
        **heart.mapping.metadata,
        "forward_policy": "containing-tissue-v1",
        "mapping_sha256": "new-complete-forward-and-reverse-array-identity",
    }
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(checkpoint, heart)
    torch.testing.assert_close(heart.electrical.voltage, original_voltage, rtol=0, atol=0)
