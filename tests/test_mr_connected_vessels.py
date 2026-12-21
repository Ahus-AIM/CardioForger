import numpy as np
import pytest
import torch

from cardioforger.imaging.mr.connected_vessels import (
    ConnectedWaveforms,
    chain_directions,
    conservative_coefficients,
    lumen_sections,
    murray_radii,
    owning_segments,
    shell_forest,
)


def test_storage_and_branch_conservation():
    parent = np.array([-1, 0, 0, -1, -1])
    cls = np.array([0, 0, 0, 1, 1])
    radius = np.array([0.01, 0.006, 0.008, 0.01, 0.008])
    weight, volume, prefix = conservative_coefficients(
        parent, radius, np.ones(5) * 0.01, cls, [0.1, 1, 1, 0.65, 0.35]
    )
    rate = 0.2
    qin = weight * 0.0001 - prefix * rate
    qout = qin - volume * rate
    np.testing.assert_allclose(qin - qout, volume * rate)
    np.testing.assert_allclose(qout[0], qin[1] + qin[2])
    np.testing.assert_allclose(weight[3:], [0.65, 0.35])


def test_shell_forest_stays_in_distinct_lumen():
    mask = np.zeros((9, 9, 20), bool)
    mask[3:6, 3:6, 1:19] = True
    c, r, parent = shell_forest(mask, 0.001, np.array([0.004, 0.004, 0]))
    assert len(c) > 5
    assert np.all(parent < np.arange(len(parent)))
    assert (r > 0).all()
    np.testing.assert_allclose(c[:, :2], 0.004)


def test_waveform_response_differentiates_aorta_and_cava():
    wave = ConnectedWaveforms(
        {
            "time_s": [0.0, 1.0],
            "connected_vessels": {
                "pressure_mmhg": [[80, 5, 15, 8], [120, 7, 22, 10]],
                "root_flow_m3_s": [
                    [0.0001, 0.00005, 0.0001, 0.00005],
                    [0.0002, 0.00006, 0.0002, 0.00006],
                ],
                "reference_pressure_mmhg": [100, 6, 18, 9],
            },
        },
        "cpu",
    )
    d = torch.tensor([0.003, 0.02, 0.01, 0.015], requires_grad=True)
    controls = {
        "delay_s": torch.zeros(4),
        "flow_scale": torch.tensor(1.0),
        "distensibility_per_mmhg": d,
        "excursion_limit": torch.tensor(0.25),
        "external_pressure_offset_mmhg": torch.zeros(4),
    }
    area, rate, q = wave.sample(0.75, controls)
    assert (area > 1).all() and (area < 1.25).all()
    assert (rate > 0).all() and (q > 0).all()
    area.sum().backward()
    assert (d.grad > 0).all()


def test_raster_covers_aorta_cava_and_preserves_native(tmp_path):
    import json
    from types import SimpleNamespace

    from cardioforger.anatomy.chest_labels import ChestLabels
    from cardioforger.imaging import parts
    from cardioforger.imaging.mr.connected_vessels import LUMENS, ConnectedVesselRaster
    from cardioforger.imaging.mr.pulmonary import PulmonarySpec

    labels = np.zeros((23, 9, 9), np.uint16)
    names, roles = {1: "native"}, {1: "heart"}
    labels[0, 4, 4] = 1
    for i, (name, (cls, _)) in enumerate(LUMENS.items()):
        label = 307 + i
        labels[2 + 4 * i : 5 + 4 * i, 3:6, 1:9] = label
        names[label] = name
        roles[label] = "left_blood" if cls in (0, 3) else "right_blood"
    labels[0, 0, 0] = 307  # disconnected one-voxel segmentation artifact
    v = ChestLabels(labels, np.zeros(3), 1.0, names, roles, {})
    document = {
        "time_s": [0.0, 1.0],
        "connected_vessels": {
            "pressure_mmhg": [[80, 5, 15, 8], [120, 7, 22, 10]],
            "root_flow_m3_s": [[0.0001] * 4, [0.0002] * 4],
            "reference_pressure_mmhg": [100, 6, 18, 9],
        },
    }
    path = tmp_path / "wave.json"
    path.write_text(json.dumps(document))
    chest = SimpleNamespace(name="chest", volume=v, A=np.eye(3), b=np.zeros(3))
    xyz = torch.tensor(np.indices(labels.shape).reshape(3, -1).T * 0.001).double()
    ids = torch.zeros(labels.shape, dtype=torch.int32)
    for label, role in roles.items():
        if role.endswith("blood"):
            ids[torch.tensor(labels == label)] = parts.CHEST_PART_IDS["scene:fitted_chest_" + role]
    ids[0, 4, 4] = 130
    job = SimpleNamespace(
        protocol=SimpleNamespace(
            pulmonary=PulmonarySpec("tree", str(path), connected_vessels=True)
        ),
        device="cpu",
        prepared=SimpleNamespace(scene=chest),
        grid=SimpleNamespace(world_centres=lambda device: xyz, spacing_m=0.001, rotation=np.eye(3)),
    )
    raster = ConnectedVesselRaster(job, [SimpleNamespace(part_id=ids)])
    assert not raster.audit["absent_lumens"]
    assert 0 not in raster.index.tolist()
    assert any(c["status"].startswith("withheld") for c in raster.audit["aorta"]["components"])
    assert all(raster.audit[name]["active_voxels"] > 0 for _, name in LUMENS.values())
    materials = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.0, 0.0]])
    fields = torch.zeros((*labels.shape, 5))
    velocity = torch.zeros((3, *labels.shape))
    _, changed, _ = raster.fields(
        0.75,
        fields,
        materials,
        {"blood": 0, "soft_tissue": 1},
        velocity,
        torch.zeros_like(ids, dtype=torch.bool),
    )
    assert torch.equal(changed[:, 0, 4, 4], velocity[:, 0, 4, 4])
    for territory in ["aorta", "ivc", "svc"]:
        segment = torch.tensor(raster.territories[raster.segment] == territory)
        assert changed.reshape(3, -1)[:, raster.index[segment]].abs().sum() > 0
    assert (raster.state(0.75)["radius"] != raster.state(0.25)["radius"]).all()
    reference_controls = raster.controls()
    reference_controls["distensibility_per_mmhg"] = torch.zeros(4)
    source_fields = materials[1].expand(*labels.shape, 5).clone()
    source_fields[
        torch.isin(
            ids,
            torch.tensor(
                [
                    parts.CHEST_PART_IDS["scene:fitted_chest_left_blood"],
                    parts.CHEST_PART_IDS["scene:fitted_chest_right_blood"],
                ]
            ),
        )
    ] = materials[0]
    filled, transporting, _ = raster.fields(
        0.75,
        source_fields,
        materials,
        {"blood": 0, "soft_tissue": 1},
        velocity,
        torch.zeros_like(ids, dtype=torch.bool),
        reference_controls,
    )
    # Exact source material preservation, including noncircular corner voxels.
    assert torch.equal(filled, source_fields)
    # Surroundings moved with the heart can paint wall where the reference lumen
    # was. Retraction then stays a bounded mixture, never past the wall (the
    # former form gave nonpositive T2 and a NaN cine).
    moved = materials[1].expand(*labels.shape, 5).clone()
    retracted, _, _ = raster.fields(
        0.05,
        moved,
        materials,
        {"blood": 0, "soft_tissue": 1},
        velocity,
        torch.zeros_like(ids, dtype=torch.bool),
    )
    assert (raster.fraction(raster.state(0.05), raster.controls()) < 1).any()
    torch.testing.assert_close(retracted, moved)
    owned_blood = raster.baseline_fraction.bool()
    driven = transporting.reshape(3, -1)[:, raster.index[owned_blood]]
    assert (driven.abs().sum(0) > 0).all()
    live = raster.controls()
    live["distensibility_per_mmhg"].requires_grad_()
    live["flow_scale"].requires_grad_()
    _, moving, _ = raster.fields(
        0.25,
        source_fields,
        materials,
        {"blood": 0, "soft_tissue": 1},
        velocity,
        torch.zeros_like(ids, dtype=torch.bool),
        live,
    )
    moving.square().sum().backward()
    gradient = live["distensibility_per_mmhg"].grad
    assert torch.isfinite(gradient).all() and (gradient.abs() > 0).all()
    assert torch.isfinite(live["flow_scale"].grad) and live["flow_scale"].grad.abs() > 0
    for key, component, step in [("distensibility_per_mmhg", 0, 3e-5), ("flow_scale", None, 1e-3)]:
        scores = []
        for sign in [-1, 1]:
            perturb = {name: value.detach().clone() for name, value in live.items()}
            if component is None:
                perturb[key] += sign * step
            else:
                perturb[key][component] += sign * step
            _, candidate_velocity, _ = raster.fields(
                0.25,
                source_fields,
                materials,
                {"blood": 0, "soft_tissue": 1},
                velocity,
                torch.zeros_like(ids, dtype=torch.bool),
                perturb,
            )
            scores.append(candidate_velocity.square().sum())
        finite_difference = (scores[1] - scores[0]) / (2 * step)
        autodiff = live[key].grad if component is None else live[key].grad[component]
        torch.testing.assert_close(autodiff, finite_difference, rtol=0.015, atol=1e-3)


def test_root_front_retains_opening_area_without_radius_floor():
    mask = np.zeros((9, 9, 20), bool)
    mask[3:6, 3:6, 1:18] = True
    opening = np.array([[x, y, 0] for x in range(3, 6) for y in range(3, 6)]) * 0.001
    _, radius, parent = shell_forest(mask, 0.001, opening.mean(0), opening)
    np.testing.assert_allclose(radius[parent < 0], np.sqrt(9 / np.pi) * 0.001)
    np.testing.assert_allclose(radius, np.sqrt(9 / np.pi) * 0.001)


def test_pulmonary_gain_changes_only_connected_pa_pv_with_gradient():
    from types import SimpleNamespace

    from cardioforger.imaging.mr.connected_vessels import ConnectedVesselRaster

    model = ConnectedVesselRaster.__new__(ConnectedVesselRaster)
    model.waveforms = SimpleNamespace(
        sample=lambda t, c: (torch.ones(4), torch.zeros(4), torch.ones(4) * 1e-4)
    )
    model.cls = torch.arange(4)
    model.weight = torch.ones(4)
    model.prefix = torch.zeros(4)
    model.radius = torch.ones(4) * 0.01
    model.volume = torch.ones(4) * 1e-6
    gain = torch.tensor(1.2, requires_grad=True)
    state = model.state(0.2, {"pulmonary_flow_scale": gain})
    torch.testing.assert_close(state["q_mid"], torch.tensor([1e-4, -1e-4, 1.2e-4, -1.2e-4]))
    state["q_mid"][2].backward()
    torch.testing.assert_close(gain.grad, torch.tensor(1e-4))


@pytest.mark.parametrize("order", ["C", "F", "reversed"])
def test_label_groups_preserve_dense_argwhere_order_with_overlapping_groups(order):
    from cardioforger.imaging.mr.connected_vessels import label_group_points

    labels = np.array(
        np.random.default_rng(9).choice([0, 1, 9, 65535], (7, 4, 5)),
        dtype=np.uint16,
        order="F" if order == "F" else "C",
    )
    if order == "reversed":
        labels = labels[::-1]
    groups = {"heart": [1, 9], "attachment": [9], "empty": [], "unknown": [65535]}
    actual = label_group_points(labels, groups)
    for name, values in groups.items():
        np.testing.assert_array_equal(actual[name], np.argwhere(np.isin(labels, values)))
    assert label_group_points(labels, {"none": []})["none"].shape == (0, 3)


@pytest.mark.parametrize("shape", [(1, 1, 1), (7, 9, 8), (18, 13, 15)])
@pytest.mark.parametrize("kind", ["full", "holes", "random"])
def test_sparse_signed_distance_matches_original_dense_edt_at_every_voxel(shape, kind):
    from scipy import ndimage

    from cardioforger.imaging.mr.connected_vessels import VoxelSignedDistance

    source = np.ones(shape, dtype=bool)
    if kind != "full":
        source = np.random.default_rng(37).random(shape) > (0.1 if kind == "holes" else 0.8)
        source.flat[0] = True
    padded = np.pad(source, 1)
    reference = ndimage.distance_transform_edt(padded) - ndimage.distance_transform_edt(~padded)
    reference = (reference - 0.5 * np.sign(reference)) * 0.995312511920929 * 0.001
    reference = reference[1:-1, 1:-1, 1:-1].astype(np.float32)
    field = VoxelSignedDistance(source, 0.995312511920929)
    index = np.column_stack(np.unravel_index(np.arange(source.size), shape))
    np.testing.assert_array_equal(field.at(index), reference.ravel())
    assert field.at(np.empty((0, 3), dtype=int)).shape == (0,)


def test_vectorized_shell_parent_preserves_scalar_norm_and_stable_ties():
    from cardioforger.imaging.mr.connected_vessels import nearest_parents

    rng = np.random.default_rng(73)
    for size in [1, 2, 7, 31]:
        points = rng.normal(size=(size, 3))
        previous = (3 + np.arange(size))[::-1].tolist()
        for centre in rng.normal(size=(10, 3)):
            expected = min(range(size), key=lambda i: np.linalg.norm(points[i] - centre))
            assert nearest_parents(previous, points, centre[None])[0] == previous[expected]
    points = np.array([[1, 1, 0], [-1, -1, 0], [1, 1 + 1e-15, 0]], dtype=float)
    assert nearest_parents([8, 3, 1], points, np.zeros((1, 3)))[0] == 8


def test_canonical_native_names_select_actual_arterial_roots_and_atria():
    from cardioforger.anatomy.vessel_ownership import attachment_labels

    names = {
        2175: "Native aortic root lumen",
        2178: "Native pulmonary root lumen",
        2132: "Native RA blood cavity",
        2133: "Native LA blood cavity",
        307: "blood: aorta lumen",
    }
    assert attachment_labels(names, "aorta") == [2175]
    assert attachment_labels(names, "pulmonary_artery") == [2178]
    assert attachment_labels(names, "ivc") == [2132]
    assert attachment_labels(names, "pulmonary_vein") == [2133]
    assert attachment_labels({1: "blood: aortic root lumen (source)"}, "aorta") == [1]


def test_subvoxel_wall_excursion_survives_sharp_interface():
    """A wall smaller than one raster cell must still change acquired blood volume."""
    from cardioforger.imaging.mr.connected_vessels import ConnectedVesselRaster
    from cardioforger.imaging.mr.voxel_occupancy import voxel_quadrature

    raster = object.__new__(ConnectedVesselRaster)
    centres = torch.zeros((1, 3))
    offset, weight = voxel_quadrature(centres, 0.0015, np.eye(3))
    raster.voxel_signed_distance = -0.0005 + offset[:, 0][None]
    raster.voxel_weight = weight
    raster.segment = torch.tensor([0])
    raster.radius = torch.tensor([0.01])
    raster.baseline_fraction = torch.tensor([0.0])
    width = torch.tensor(0.000075)
    reference = raster.fraction({"radius": raster.radius}, {"interface_width_m": width})
    assert torch.equal(reference, raster.baseline_fraction)
    displacement = torch.tensor(0.00015, requires_grad=True)
    expanded = raster.fraction(
        {"radius": raster.radius + displacement}, {"interface_width_m": width}
    )
    centre_only = torch.sigmoid((-0.0005 + displacement) / width) - torch.sigmoid(
        torch.tensor(-0.0005) / width
    )
    assert centre_only < 0.01
    assert expanded > 0.05
    expanded.sum().backward()
    assert displacement.grad > 0


def test_sparse_signed_distance_subvoxel_samples_match_dense_edt():
    from scipy import ndimage

    from cardioforger.imaging.mr.connected_vessels import VoxelSignedDistance

    rng = np.random.default_rng(37)
    source = rng.random((9, 12, 7)) > 0.65
    source[3:7, 4:8, 2:6] = True
    padded = np.pad(source, 1)
    dense = ndimage.distance_transform_edt(padded) - ndimage.distance_transform_edt(~padded)
    dense = ((dense - 0.5 * np.sign(dense)) * 0.0013)[1:-1, 1:-1, 1:-1].astype(np.float32)
    points = rng.uniform(-2, np.array(source.shape) + 2, size=(131, 64, 3))
    expected = ndimage.map_coordinates(
        dense, points.reshape(-1, 3).T, order=1, mode="nearest"
    ).reshape(131, 64)
    actual = VoxelSignedDistance(source, 1.3).sample(points)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_interface_bound_accepts_own_default_and_rejects_next_representable_width(dtype):
    from types import SimpleNamespace

    from cardioforger.imaging.mr.connected_vessels import ConnectedVesselRaster
    from cardioforger.imaging.mr.pulmonary import PulmonarySpec

    raster = ConnectedVesselRaster.__new__(ConnectedVesselRaster)
    raster.job = SimpleNamespace(device="cpu")
    raster.spec = PulmonarySpec(
        tree_directory="unused", waveforms="unused", interface_width_m=7.5e-5
    )
    controls = {k: v.to(dtype).requires_grad_() for k, v in raster.controls().items()}
    # Match the actual declared limit at the caller's precision.
    controls["interface_width_m"] = torch.tensor(7.5e-5, dtype=dtype, requires_grad=True)
    raster.validate_controls(controls)
    controls["interface_width_m"] = torch.nextafter(
        controls["interface_width_m"].detach(), torch.tensor(float("inf"), dtype=dtype)
    )
    with pytest.raises(ValueError, match="bounds"):
        raster.validate_controls(controls)


def _spur_forest():
    """A 26 mm trunk whose continuation ends in four thin last shells (as the forest of a label
    volume does at the end of the lumen), beside two thin spurs of one shell."""
    parent = np.array([-1, 0, 0, 0, 1, 1, 1, 1])
    cls = np.zeros(8, int)
    radius = np.array([27.7, 26.4, 1.65, 0.88, 1.2, 1.2, 1.2, 1.2]) * 1e-3
    length = np.full(8, 0.0022)
    return parent, cls, radius, length


def test_a_thin_spur_beside_the_continuation_of_a_large_vessel_takes_flow_by_its_own_section():
    parent, cls, radius, length = _spur_forest()
    weight, _, _ = conservative_coefficients(parent, radius, length, cls, np.ones(8))
    q = 166e-6  # the flow in the trunk, m3/s
    assert weight[2] + weight[3] < 1e-3  # the spurs: 0.03 mL/s, not a third of the flow
    assert weight[1] > 0.999
    assert weight[2] * q / (np.pi * radius[2] ** 2) < 0.01  # a spur no longer jets (it was 6.9 m/s)
    np.testing.assert_allclose(weight[1:4].sum(), weight[0])  # conserved at the junction
    np.testing.assert_allclose(weight[4:8].sum(), weight[1])


def test_daughters_split_their_parents_flow_by_radius_cubed_whatever_lies_below_them():
    # two daughters of equal radius: one has a fan of thin leaves below it, the other none
    parent = np.array([-1, 0, 0, 1, 1, 1, 1, 1])
    cls = np.zeros(8, int)
    radius = np.array([10.0, 8.0, 8.0, 0.5, 0.5, 0.5, 0.5, 0.5]) * 1e-3
    weight, _, _ = conservative_coefficients(parent, radius, np.full(8, 0.01), cls, np.ones(8))
    np.testing.assert_allclose(weight[1], weight[2])
    np.testing.assert_allclose(weight[1], 0.5)


def test_a_voxel_belongs_to_the_segment_whose_section_it_lies_in_not_to_the_nearest_thin_axis():
    # segment 0: a trunk of radius 25 mm along x (axis through the origin); segment 1: a spur of
    # radius 1.6 mm, parallel, 9 mm from the trunk's axis, inside the trunk's lumen
    centres = np.array([[0.02, 0.0, 0.0], [0.02, 0.009, 0.0]])
    start = np.array([[0.0, 0.0, 0.0], [0.0, 0.009, 0.0]])
    delta = centres - start
    length = np.linalg.norm(delta, axis=1)
    radius = np.array([0.025, 0.0016])
    points = np.array(
        [
            [0.01, 0.0095, 0.0],  # inside the spur's section (0.5 mm from its axis)
            [0.01, 0.014, 0.0],  # 5 mm from the spur's axis, 14 mm from the trunk's: the trunk's
            [0.01, 0.0, 0.0],  # on the trunk's axis
        ]
    )
    chosen, distance, _ = owning_segments(
        points, np.arange(2), centres, start, delta, length, radius
    )
    assert chosen.tolist() == [1, 0, 0]
    np.testing.assert_allclose(distance, [0.0005, 0.014, 0.0], atol=1e-12)
    # the nearest axis in metres would have given the second voxel to the spur
    assert abs(points[1, 1] - 0.009) < abs(points[1, 1] - 0.0)


def test_a_parent_is_never_thinner_than_the_section_its_daughters_need():
    # a parent shell of 3 mm radius with two daughters of 3 mm (they need 3.78 mm together), whose
    # own daughter is a 1 mm leaf; the root is wide enough already
    parent = np.array([-1, 0, 1, 1, 2])
    radius = np.array([0.02, 0.003, 0.003, 0.003, 0.001])
    out = murray_radii(parent, radius)
    np.testing.assert_allclose(out[1], (2 * 0.003**3) ** (1 / 3))  # raised to the daughters' need
    np.testing.assert_allclose(out[2], 0.003)  # its daughter of 1 mm needs less than it has
    np.testing.assert_allclose(out[[0, 3, 4]], radius[[0, 3, 4]])
    # raising a parent raises what its own parent needs, children first
    deeper = murray_radii(np.array([-1, 0, 1, 1]), np.array([0.004, 0.003, 0.003, 0.003]))
    assert deeper[1] > 0.003 and deeper[0] >= (deeper[1] ** 3) ** (1 / 3)


def test_flow_directions_follow_the_vessel_axis_not_the_zigzag_of_shell_centres():
    # shell centers of a wide vessel along x, every 3 mm, scattering 3 mm off the axis alternately
    n = 30
    centres = np.column_stack([np.arange(n) * 0.003, 0.003 * (-1.0) ** np.arange(n), np.zeros(n)])
    parent = np.arange(n) - 1
    raw = np.diff(centres, axis=0, prepend=centres[:1] - [0.003, 0, 0])
    raw /= np.linalg.norm(raw, axis=1)[:, None]
    assert abs(raw[10, 0]) < 0.5  # the raw chord of one step is mostly sideways
    axis = chain_directions(parent, centres, np.full(n, 0.012), np.full(n, 0.012), raw)
    assert (axis[4:-4, 0] > 0.97).all()  # a chord of one diameter is along the vessel
    assert np.allclose(np.linalg.norm(axis, axis=1), 1.0)
    # a segment without neighbors keeps its own direction; the thicker daughter leads at a junction
    lone = chain_directions(
        np.array([-1]), np.zeros((1, 3)), np.ones(1), np.ones(1), [[0.0, 1.0, 0.0]]
    )
    assert np.allclose(lone, [[0.0, 1.0, 0.0]])
    fork = np.array([[0, 0, 0], [0.01, 0, 0], [0.02, 0.01, 0], [0.02, -0.01, 0]], float)
    lead = chain_directions(
        np.array([-1, 0, 1, 1]),
        fork,
        np.array([3.0, 3.0, 2.0, 1.0]),
        np.full(4, 0.02),
        np.tile([1.0, 0, 0], (4, 1)),
    )
    assert lead[0, 1] > 0.3 and lead[1, 1] > 0.3  # towards the thicker branch (+y)


class _Cylinder:
    """Analytic lumen: radius ``radius`` m about the x axis, wall distance positive inside."""

    def __init__(self, radius):
        self.radius = radius

    def inside(self, points):
        return np.hypot(points[:, 1], points[:, 2]) <= self.radius

    def signed(self, points):
        return self.radius - np.hypot(points[:, 1], points[:, 2])


def test_the_lumen_section_is_what_the_plane_meets_whatever_the_shell_says():
    lumen = _Cylinder(0.010)
    step = 0.0005
    area_true = np.pi * 0.010**2
    centres = np.array([[0, 0, 0], [0, 0.007, 0], [0, 0.0105, 0], [0, 0.05, 0]], float)
    axes = np.tile([1.0, 0, 0], (4, 1))
    # a thin spur against the wall (1), a shell center just outside the wall (2), one far from any
    # lumen (3)
    area, segment, distance, wall = lumen_sections(centres, axes, np.full(4, 0.03), step, lumen)
    np.testing.assert_allclose(area[:3], area_true, rtol=0.03)
    assert np.isnan(area[3])
    assert set(segment) == {0, 1, 2}
    # the pixels of a section carry the distance to the center and to the wall
    first = segment == 0
    assert distance[first].max() <= 0.0105 and wall[first].min() >= -0.001
    # tilted by 40 degrees the plane perpendicular to the axis meets the same lumen section
    tilt = np.array([[np.cos(np.radians(40)), np.sin(np.radians(40)), 0.0]])

    class Tilted(_Cylinder):
        def inside(self, p):
            q = p - (p @ tilt[0])[:, None] * tilt[0]
            return np.linalg.norm(q, axis=1) <= self.radius

        def signed(self, p):
            q = p - (p @ tilt[0])[:, None] * tilt[0]
            return self.radius - np.linalg.norm(q, axis=1)

    area, *_ = lumen_sections(np.zeros((1, 3)), tilt, np.full(1, 0.03), step, Tilted(0.010))
    np.testing.assert_allclose(area, area_true, rtol=0.03)


def _tube_raster(tmp_path, tilt, radius, shape=(80, 56, 28), flat=None):
    import json
    from types import SimpleNamespace

    from cardioforger.anatomy.chest_labels import ChestLabels
    from cardioforger.imaging import parts
    from cardioforger.imaging.mr.connected_vessels import LUMENS, ConnectedVesselRaster
    from cardioforger.imaging.mr.pulmonary import PulmonarySpec

    axis = np.array([np.cos(np.radians(tilt)), np.sin(np.radians(tilt)), 0.0])
    origin = np.array([4.0, shape[1] / 2 - 25 * axis[1], shape[2] / 2])
    grid = np.indices(shape).reshape(3, -1).T - origin
    along = grid @ axis
    across = np.linalg.norm(grid - along[:, None] * axis, axis=1)
    lumen = ((across <= radius) & (along >= 0)).reshape(shape)
    if flat is not None:  # a ribbon: wide across y, `flat` voxels either side of the plane in z
        lumen = (
            (np.abs(grid[:, 1]) <= radius) & (np.abs(grid[:, 2]) <= flat) & (along >= 0)
        ).reshape(shape)
    label = 307
    labels = np.zeros(shape, np.uint16)
    labels[lumen] = label
    aorta = next(name for name in LUMENS if "ort" in name)
    names, roles = {1: "native", label: aorta}, {1: "heart", label: "left_blood"}
    labels[0, 0, 0] = 1
    volume = ChestLabels(labels, np.zeros(3), 1.0, names, roles, {})
    document = {
        "time_s": [0.0, 1.0],
        "connected_vessels": {
            "pressure_mmhg": [[80, 5, 15, 8], [120, 7, 22, 10]],
            "root_flow_m3_s": [[0.0001] * 4, [0.0002] * 4],
            "reference_pressure_mmhg": [100, 6, 18, 9],
        },
    }
    path = tmp_path / "wave.json"
    path.write_text(json.dumps(document))
    chest = SimpleNamespace(name="chest", volume=volume, A=np.eye(3), b=np.zeros(3))
    xyz = torch.tensor(np.indices(shape).reshape(3, -1).T * 0.001).double()
    ids = torch.zeros(shape, dtype=torch.int32)
    ids[torch.tensor(labels == label)] = parts.CHEST_PART_IDS["scene:fitted_chest_left_blood"]
    job = SimpleNamespace(
        protocol=SimpleNamespace(
            pulmonary=PulmonarySpec("tree", str(path), connected_vessels=True)
        ),
        device="cpu",
        prepared=SimpleNamespace(scene=chest),
        grid=SimpleNamespace(world_centres=lambda device: xyz, spacing_m=0.001, rotation=np.eye(3)),
    )
    return ConnectedVesselRaster(job, [SimpleNamespace(part_id=ids)]), labels, axis, origin, ids


@pytest.mark.parametrize("tilt,radius", [(0.0, 8.0), (35.0, 8.0), (60.0, 5.0)])
def test_the_voxel_field_carries_the_segment_flow_through_every_section_of_a_tube(
    tmp_path, tilt, radius
):
    raster, labels, axis, origin, ids = _tube_raster(tmp_path, tilt, radius)
    assert raster.audit["aorta"]["section_segments"]["from_label_volume"] == len(raster.radius)
    controls = raster.controls()
    controls["distensibility_per_mmhg"] = torch.zeros(4)
    materials = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.0, 0.0]])
    velocity = torch.zeros((3, *labels.shape))
    for time in (0.25, 0.75):
        _, moving, _ = raster.fields(
            time,
            torch.zeros((*labels.shape, 5)),
            materials,
            {"blood": 0, "soft_tissue": 1},
            velocity,
            torch.zeros_like(ids, dtype=torch.bool),
            controls,
        )
        flow = raster.state(time, controls)["q_mid"].numpy()
        owner = raster.segment.numpy()
        points = np.stack(np.unravel_index(raster.index.numpy(), labels.shape), 1).astype(float)
        speed = moving.reshape(3, -1)[:, raster.index].T.numpy()
        along = (points - origin) @ axis
        for centre in range(16, 52, 6):  # planes clear of the end where the shells are caps
            plane = np.abs(along - centre) <= 1.5
            flux = (speed[plane] @ axis).sum() * 1e-9 / 3e-3
            assert flux == pytest.approx(flow[owner[plane]].mean(), rel=0.15)
    # the field follows the axis in the interior
    inner = np.abs(np.arange(len(raster.radius)) - len(raster.radius) // 2) < 4
    assert (raster.direction.numpy()[inner] @ axis > 0.95).all()


def test_the_flow_splits_by_the_capacity_radius_while_storage_stays_with_the_shell_radius():
    parent = np.array([-1, 0, 0])
    shell = np.array([0.010, 0.010, 0.010])
    length = np.array([0.003, 0.003, 0.003])
    cls = np.zeros(3, int)
    same = conservative_coefficients(parent, shell, length, cls, np.ones(3))
    split = conservative_coefficients(
        parent, shell, length, cls, np.ones(3), np.array([0.01, 0.01, 0.005])
    )
    np.testing.assert_allclose(same[0], [1.0, 0.5, 0.5])
    np.testing.assert_allclose(split[0], [1.0, 8 / 9, 1 / 9])  # by the cube of the capacity radius
    np.testing.assert_allclose(split[1], same[1])  # the storage volume is the shell's


def test_a_flat_lumen_has_a_profile_across_its_thin_direction(tmp_path):
    # a ribbon 2 x 2 voxels thick and 18 wide: the profile peaks at 1.5 times the mean, not at the
    # several times a distance to the axis would give
    raster, labels, axis, origin, ids = _tube_raster(tmp_path, 0.0, 9.0, flat=2.0)
    controls = raster.controls()
    controls["distensibility_per_mmhg"] = torch.zeros(4)
    materials = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.0, 0.0]])
    _, moving, _ = raster.fields(
        0.75,
        torch.zeros((*labels.shape, 5)),
        materials,
        {"blood": 0, "soft_tissue": 1},
        torch.zeros((3, *labels.shape)),
        torch.zeros_like(ids, dtype=torch.bool),
        controls,
    )
    flow = raster.state(0.75, controls)["q_mid"].numpy()
    owner = raster.segment.numpy()
    points = np.stack(np.unravel_index(raster.index.numpy(), labels.shape), 1).astype(float)
    speed = moving.reshape(3, -1)[:, raster.index].T.numpy()
    plane = np.abs((points - origin) @ axis - 40) <= 1.5
    flux = (speed[plane] @ axis).sum() * 1e-9 / 3e-3
    assert flux == pytest.approx(flow[owner[plane]].mean(), rel=0.15)
    mean = flow[owner[plane]].mean() / (plane.sum() * 1e-9 / 3e-3)
    assert np.linalg.norm(speed[plane], axis=1).max() < 2.0 * mean


def test_no_section_is_thinner_than_one_voxel_of_the_grid(tmp_path):
    # a branch one voxel wide: its section is the voxel's, however small the shell or the plane
    raster, *_ = _tube_raster(tmp_path, 0.0, 0.7)
    assert (raster.section_area >= 1e-6 * (1 - 1e-6)).all()
