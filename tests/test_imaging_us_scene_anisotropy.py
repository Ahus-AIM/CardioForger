"""Independent owner-material controls for optional scene myocardial backscatter."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from imaging_support import CavityShellLayer, make_frame
from test_imaging_texture import hollow
from test_imaging_us import roles_and_materials, small_protocol
from test_imaging_us_tissue import reference_gradient

from cardioforger.imaging.materials import AcousticMaterials, MaterialSet
from cardioforger.imaging.scene.fibres import (
    LayerFibreAttachment,
    unique_myocardial_face_owners,
)
from cardioforger.imaging.scene.layer import LayerScatterers, Scene
from cardioforger.imaging.us.protocol import USProbe, USProtocol
from cardioforger.imaging.us.renderer import USRenderer
from cardioforger.imaging.us.scatterers import TissueScatterers
from cardioforger.imaging.us.scene_anisotropy import SceneFibreAnisotropy
from cardioforger.imaging.volume import VoxelGrid, rasterize_grid


def unit_parts(fibre=(1.0, 0.0, 0.0)):
    return SimpleNamespace(
        cells=torch.tensor([[0, 1, 2, 3]]),
        labels=torch.tensor([30]),
        fibre_reference=torch.tensor(np.asarray([fibre]), dtype=torch.float64),
        reference_gradient=torch.tensor(
            [[[-1.0, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]], dtype=torch.float64
        ),
    )


def helper(parts, *, owners=(0,), db=21.3, model="yociss_fei_2021", provider=None):
    _, acoustic = roles_and_materials()
    myo = replace(
        acoustic.roles["myocardium"],
        backscatter_anisotropy_db=db,
        backscatter_anisotropy_model=model,
    )
    owners = torch.tensor(owners)
    provider = provider or (lambda: LayerFibreAttachment(owners, parts))
    cloud = LayerScatterers(torch.full((len(owners),), 2501), {}, 7, lambda frame: None, provider)
    prepared = SimpleNamespace(
        materials=SimpleNamespace(
            properties=SimpleNamespace(roles={"myocardium": myo, "fat": acoustic.roles["fat"]}),
            assignment=SimpleNamespace(
                parts={"scene:trabeculae": SimpleNamespace(role="myocardium")}
            ),
        ),
        scene={
            "tissue": SimpleNamespace(count=5),
            "blood": SimpleNamespace(count=2),
            "layer_clouds": [(cloud, torch.arange(len(owners)), torch.ones(len(owners)))],
        },
        imaging_scene=SimpleNamespace(layers=[SimpleNamespace(part_names=("scene:trabeculae",))]),
    )
    return SceneFibreAnisotropy(prepared), prepared


def expected_paper(fibre, point, origin, loss=21.3):
    f = np.asarray(fibre) / np.linalg.norm(fibre)
    b = np.asarray(origin) - np.asarray(point)
    b /= np.linalg.norm(b)
    c2 = np.dot(f, b) ** 2
    intensity_db = -14.2 + 14.2 * (1 - c2) ** 3 - 7.1 * c2**3
    return 10 ** ((loss / 21.3) * intensity_db / 20)


X = torch.eye(4, dtype=torch.float64)[:, 1:]  # origin then Cartesian unit vertices
POINT = torch.tensor([[0.2, 0.3, 0.4]], dtype=torch.float64)
ORIGIN = torch.tensor([0.1, -0.3, -1.0], dtype=torch.float64)


def test_optional_protocol_preserves_reference_identity():
    p = small_protocol()
    values = p.to_dict()
    values["scattering"] = {"scene_fibre_anisotropy": False}
    explicit = USProtocol.from_dict(values)
    assert explicit.to_dict() == p.to_dict()
    assert explicit.identity() == p.identity()
    enabled = replace(p, scene_fibre_anisotropy=True)
    assert enabled.identity() != p.identity()
    assert USProtocol.from_dict(enabled.to_dict()).identity() == enabled.identity()
    with pytest.raises(ValueError, match="scene_fibre_anisotropy"):
        replace(p, scene_fibre_anisotropy=1)


@pytest.mark.parametrize("sign", [1, -1])
def test_owner_affine_transport_matches_independent_law_and_fibre_sign(sign):
    f0 = np.array([1.0, 0.7, -0.2]) * sign
    parts = unit_parts(f0)
    scene, _ = helper(parts)
    affine = np.array([[1.8, 0.3, 0], [0.1, 0.7, 0.2], [0, -0.1, 1.2]])
    vertices = X @ torch.tensor(affine.T)
    updates = scene.factors(vertices, [POINT], ORIGIN, 0)
    actual = float(updates[0][1][0])
    assert actual == pytest.approx(expected_paper(affine @ f0, POINT[0], ORIGIN), abs=2e-7)
    metadata = scene.describe()["per_saved_frame"]["0"][0]
    assert metadata["requested"] == metadata["valid_transported"] == 1
    assert metadata["unavailable_unity"] == 0


def test_joint_rigid_rotation_and_equivalent_tet_order_are_invariant():
    angle = 0.73
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]],
        dtype=torch.float64,
    )
    a, _ = helper(unit_parts())
    original = a.factors(X, [POINT], ORIGIN, 0)[0][1]
    # Rotate the current material pose and probe together; owner F transports f0.
    moved = a.factors(X @ rotation.T, [POINT @ rotation.T], ORIGIN @ rotation.T, 1)[0][1]
    torch.testing.assert_close(moved, original, atol=1e-7, rtol=0)
    parts = unit_parts()
    order = [2, 0, 3, 1]
    parts.cells = parts.cells[:, order]
    parts.reference_gradient = parts.reference_gradient[:, order]
    b, _ = helper(parts)
    torch.testing.assert_close(b.factors(X, [POINT], ORIGIN, 0)[0][1], original, atol=0, rtol=0)


def test_scene_and_mesh_use_identical_material_angle_law():
    parts = unit_parts((1.0, 0.7, -0.2))
    scene, _ = helper(parts)
    tissue = TissueScatterers(
        parts.cells.clone(),
        torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float64),
        torch.ones(1),
        torch.tensor([0]),
        7,
        {"myocardium": 1},
        aniso_index=torch.tensor([0]),
        aniso_db=torch.tensor([21.3], dtype=torch.float64),
        aniso_reference=(parts.fibre_reference, parts.reference_gradient, parts.cells),
        aniso_paper=torch.tensor([True]),
    )
    affine = torch.tensor([[1.3, 0.2, 0], [0, 0.8, 0.1], [0.1, 0, 1.1]], dtype=torch.float64)
    vertices = X @ affine.T
    mesh_factor, _ = tissue.anisotropy_factor(vertices, POINT, ORIGIN)
    scene_factor = scene.factors(vertices, [POINT], ORIGIN, 0)[0][1]
    assert torch.equal(mesh_factor, scene_factor)


def test_unique_owner_ignores_caps_and_rejects_duplicate_myocardial_owners():
    parts = unit_parts()
    face = torch.tensor([[0, 1, 2], [1, 2, 4]])
    assert unique_myocardial_face_owners(parts, face).tolist() == [0, -1]
    parts.cells = torch.cat([parts.cells, parts.cells])
    parts.labels = torch.tensor([30, 34])
    assert unique_myocardial_face_owners(parts, face).tolist() == [0, -1]
    parts.labels[1] = 31
    assert unique_myocardial_face_owners(parts, face).tolist() == [-1, -1]


@pytest.mark.parametrize(
    "failure", ["owner", "missing_fibre", "missing_gradient", "zero", "nan", "collapse"]
)
def test_unavailable_directions_are_counted_unity(failure):
    parts = unit_parts()
    owners = (-1,) if failure == "owner" else (0,)
    if failure == "missing_fibre":
        parts.fibre_reference = None
    if failure == "missing_gradient":
        parts.reference_gradient = None
    if failure == "zero":
        parts.fibre_reference.zero_()
    if failure == "nan":
        parts.fibre_reference[:] = float("nan")
    scene, _ = helper(parts, owners=owners)
    vertices = torch.zeros_like(X) if failure == "collapse" else X
    updates = scene.factors(vertices, [POINT], ORIGIN, 0)
    assert not updates or torch.equal(updates[0][1], torch.ones(1))
    row = scene.describe()["per_saved_frame"]["0"][0]
    assert row["unavailable_unity"] == 1
    assert row["valid_transport_and_beam"] == 0


def test_zero_strength_skips_provider_and_mixed_layer_kept_mapping_is_exact():
    def forbidden():
        raise AssertionError("A=0 must not query a fibre provider")

    scene, prepared = helper(unit_parts(), db=0, provider=forbidden)
    assert scene.factors(X, [POINT], ORIGIN, 0) == []
    active, prepared = helper(unit_parts(), owners=(0, -1, 0))
    cloud, _, _ = prepared.scene["layer_clouds"][0]
    # A preceding non-anisotropic layer and a kept-order permutation must not
    # shift or reorder factors onto another source's amplitude rows.
    other = LayerScatterers(torch.tensor([2001]), {}, 9, lambda frame: None, forbidden)
    prepared.materials.assignment.parts["scene:epicardial_fat"] = SimpleNamespace(role="fat")
    prepared.imaging_scene.layers.insert(0, SimpleNamespace(part_names=("scene:epicardial_fat",)))
    prepared.scene["layer_clouds"] = [
        (other, torch.tensor([0]), torch.ones(1)),
        (cloud, torch.tensor([1, 2, 0]), torch.ones(3)),
    ]
    active = SceneFibreAnisotropy(prepared)
    points = POINT.expand(3, 3)
    rows, factors = active.factors(X, [POINT, points], ORIGIN, 0)[0]
    assert rows.tolist() == [8, 9, 10]
    assert factors[0] == 1  # original cloud row1 has no owner
    assert factors[1] == factors[2] < 1


def actual_fixture():
    parts, points = hollow("cpu")
    points = bounded_unused_cavities(parts, points)
    parts.reference_gradient = torch.tensor(
        reference_gradient(np.asarray(points), parts.cells.numpy())
    )
    return parts, points, CavityShellLayer(parts, points)


def bounded_unused_cavities(parts, points):
    # The voxel-only hollow fixture puts unused unit-metre cavities100m away.
    # Keep them tiny for a renderer that genuinely seeds blood in every chamber.
    points = np.array(points, copy=True)
    for k, (name, triangles) in enumerate(parts.cavity_triangles.items()):
        if name != "LV":
            ids = torch.unique(triangles).cpu().numpy()
            points[ids] = (0.2 + 0.01 * k, 0, 0) + 0.002 * (points[ids] - points[ids].min(0))
    return points


def test_actual_scene_provider_preserves_cloud_geometry_identity_and_voxel_paint():
    parts, points, layer = actual_fixture()
    frame = make_frame(points, 0)
    a, b = layer.scatterers(0.04, 9), layer.scatterers(0.04, 9)
    original = a.move(frame).clone()
    grid = VoxelGrid((0.02, 0.02, 0.02), 0.002, (20, 20, 20))
    native = rasterize_grid(frame, parts, grid, "cpu").part_id
    before, _ = layer.paint(native, grid, frame)
    identity = layer.identity
    attachment = a.fibre_attachment()
    assert len(attachment.element) == len(a.part_id) > 0
    assert bool((attachment.element >= 0).all())
    after, _ = layer.paint(native, grid, frame)
    assert torch.equal(before, after)  # shared CT/MR scene painting unchanged
    assert layer.identity == identity
    assert torch.equal(a.part_id, b.part_id)
    assert torch.equal(a.move(frame), original)
    assert torch.equal(b.move(frame), original)  # seed/positions untouched


def test_renderer_default_and_zero_strength_are_bitwise_reference(monkeypatch):
    parts, points, layer = actual_fixture()
    roles, acoustic = roles_and_materials()
    parts.wall_band_m = roles.wall_bands_m()
    material = replace(acoustic.roles["myocardium"], backscatter_anisotropy_db=0)
    materials = MaterialSet(roles, AcousticMaterials({**acoustic.roles, "myocardium": material}))
    protocol = small_protocol(
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
        frames=1,
        transmits=1,
        lines=8,
        samples_axial=32,
        scatterers_per_mm3=0.01,
        blood_scatterers_per_mm3=0.01,
    )

    def forbidden(self):
        raise AssertionError("default/A=0 must bypass provider")

    monkeypatch.setattr(LayerScatterers, "fibre_attachment", forbidden)
    frames = [make_frame(points, t) for t in (0, 0.004)]
    outputs = []
    for enabled in (False, True):
        renderer = USRenderer(seed=7, max_frames=1)
        prepared = renderer.prepare(
            parts,
            materials,
            replace(protocol, scene_fibre_anisotropy=enabled),
            "cpu",
            frames[0],
            scene=Scene([layer]),
        )
        outputs.append(renderer.render(prepared, frames))
    assert torch.equal(outputs[0].envelope, outputs[1].envelope)
    assert torch.equal(outputs[0].bmode, outputs[1].bmode)


def render_actual_scene(enabled, device="cpu", strength=21.3):
    """Small actual trabecular-scene phantom, never a native-heart run."""
    parts, points = hollow(device)
    points = bounded_unused_cavities(parts, points)
    parts.reference_gradient = torch.tensor(
        reference_gradient(np.asarray(points), parts.cells.cpu().numpy()), device=device
    )
    layer = CavityShellLayer(parts, points)
    roles, acoustic = roles_and_materials()
    parts.wall_band_m = roles.wall_bands_m()
    material = replace(
        acoustic.roles["myocardium"],
        backscatter_anisotropy_db=strength,
        backscatter_anisotropy_model="yociss_fei_2021",
    )
    materials = MaterialSet(roles, AcousticMaterials({**acoustic.roles, "myocardium": material}))
    protocol = small_protocol(
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
        frames=1,
        transmits=1,
        lines=16,
        samples_axial=64,
        scatterers_per_mm3=0.04,
        blood_scatterers_per_mm3=0.01,
        scene_fibre_anisotropy=enabled,
    )
    frames = [make_frame(points, t) for t in (0, 0.004)]
    renderer = USRenderer(seed=7, max_frames=1)
    prepared = renderer.prepare(parts, materials, protocol, device, frames[0], scene=Scene([layer]))
    capture = []
    original = prepared.engine.simulate_transmit

    def saved(tx, positions, amplitude):
        capture.append((positions.clone(), amplitude.clone()))
        return original(tx, positions, amplitude)

    prepared.engine.simulate_transmit = saved
    result = renderer.render(prepared, frames)
    return result, prepared, capture


def test_enabled_renderer_changes_only_scene_amplitudes_and_has_nonzero_coverage():
    before, a, old_input = render_actual_scene(False)
    after, b, new_input = render_actual_scene(True)
    assert torch.equal(old_input[0][0], new_input[0][0])
    offset = a.scene["tissue"].count + a.scene["blood"].count
    assert torch.equal(old_input[0][1][:offset], new_input[0][1][:offset])
    assert not torch.equal(old_input[0][1][offset:], new_input[0][1][offset:])
    assert torch.equal(a.scene["layer_clouds"][0][0].part_id, b.scene["layer_clouds"][0][0].part_id)
    assert torch.equal(a.scene["amplitude"], b.scene["amplitude"])
    assert torch.isfinite(after.envelope).all()
    assert not torch.equal(before.envelope, after.envelope)
    row = after.metadata()["scatterers"]["scene_fibre_anisotropy"]["per_saved_frame"]["0"][0]
    assert row["requested"] == row["valid_reference"] == row["valid_transported"] > 0
    assert row["unavailable_unity"] == 0
