"""Material-coordinate texture (fields, scene.texture; imaging only)."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from imaging_scene_cases import COMMANDS, REFERENCES, SCENE_SPEC, output_summary, summaries_close
from imaging_support import devices, hollow_block, make_frame, make_parts

from cardioforger.cli import main
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.fields import smooth_field
from cardioforger.imaging.materials import default_config_path, load_role_assignment
from cardioforger.imaging.raster_cache import RasterCache
from cardioforger.imaging.scene.layer import Scene
from cardioforger.imaging.scene.texture import TextureLayer, TextureSpec, bind
from cardioforger.imaging.volume import VoxelGrid, rasterize_grid

TEXTURE = {
    "schema": 1,
    "provenance": "synthetic test texture",
    "seed": 3,
    "roles": {
        "myocardium": [
            {"kind": "fibre", "correlation_m": 0.002, "fibre_ratio": 3.0, "ultrasound_db": 4.0},
            {
                "kind": "isotropic",
                "correlation_m": 0.006,
                "ultrasound_db": 2.0,
                "ct_hu": 200.0,
                "mr_pd": 0.2,
                "mr_t1": 0.1,
                "mr_t2": 0.2,
            },
        ]
    },
}
ROLES = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))


# ------------------------------------------------------------------------------ fields


def test_smooth_field_statistics_and_determinism():
    generator = torch.Generator().manual_seed(0)
    points = torch.rand(40000, 3, generator=generator, dtype=torch.float64) * 0.1
    length = 0.003
    n = smooth_field(points, correlation_m=length, seed=4)
    assert abs(float(n.mean())) < 0.05 and abs(float(n.var()) - 1) < 0.06
    shifted = smooth_field(points + torch.tensor([0, length, 0]), correlation_m=length, seed=4)
    assert abs(float(torch.corrcoef(torch.stack([n, shifted]))[0, 1]) - math.exp(-0.5)) < 0.06
    assert torch.equal(n, smooth_field(points, correlation_m=length, seed=4))  # same seed
    other = smooth_field(points, correlation_m=length, seed=5)
    assert abs(float(torch.corrcoef(torch.stack([n, other]))[0, 1])) < 0.05
    # anisotropic: ratio 4 along x
    axis = torch.tensor([1.0, 0, 0], dtype=torch.float64).expand(len(points), 3)
    a = smooth_field(points, correlation_m=length, seed=4, anisotropy=(axis, 4.0))
    assert abs(float(a.var()) - 1) < 0.06
    for step, expected in (([length, 0, 0], math.exp(-1 / 32)), ([0, length, 0], math.exp(-0.5))):
        b = smooth_field(
            points + torch.tensor(step), correlation_m=length, seed=4, anisotropy=(axis, 4.0)
        )
        assert abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1]) - expected) < 0.07
    # an axis tensor f f^T is the same as the direction; the sign of f does not matter
    tensor = axis[:, :, None] * axis[:, None, :]
    assert torch.allclose(
        a, smooth_field(points, correlation_m=length, seed=4, anisotropy=(tensor, 4.0))
    )
    assert torch.allclose(
        a, smooth_field(points, correlation_m=length, seed=4, anisotropy=(-axis, 4.0))
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_smooth_field_same_features_on_cuda():
    points = torch.rand(1000, 3, dtype=torch.float64) * 0.05
    cpu = smooth_field(points, correlation_m=0.004, seed=9)
    cuda = smooth_field(points, correlation_m=0.004, seed=9, device="cuda:0")
    assert torch.allclose(cpu, cuda.cpu(), atol=1e-9)


def test_texture_spec_knobs_and_validation():
    spec = TextureSpec.from_dict({**TEXTURE, "strength": 2.0, "grain": 0.5})
    fibre, regional = spec.components()
    assert (fibre.seed, regional.seed) == (3000, 3001)
    assert regional.correlation_m == pytest.approx(0.003) and fibre.fibre_ratio == 3.0
    assert regional.strength("ct_hu") == 400.0 and fibre.strength("ct_hu") == 0.0
    assert TextureSpec.from_dict({**TEXTURE, "seed": 4}).components()[0].seed == 4000
    pinned = {
        **TEXTURE,
        "roles": {
            "liver": [{"kind": "isotropic", "correlation_m": 0.012, "mr_pd": 0.04, "seed": 9}],
            "myocardium": [
                {**item, "seed": component.seed}
                for item, component in zip(
                    TEXTURE["roles"]["myocardium"], spec.components(), strict=True
                )
            ],
        },
    }
    liver, *myocardium = TextureSpec.from_dict(pinned).components()
    assert liver.seed == 9
    assert [component.seed for component in myocardium] == [3000, 3001]
    for bad in (
        {**TEXTURE, "seed": 1.5},
        {**TEXTURE, "roles": {"bogus": TEXTURE["roles"]["myocardium"]}},
        {**TEXTURE, "roles": {"myocardium": [{"kind": "isotropic", "correlation_m": 0.0}]}},
        {
            **TEXTURE,
            "roles": {
                "myocardium": [{"kind": "isotropic", "correlation_m": 1e-3, "fibre_ratio": 2.0}]
            },
        },
        {
            **TEXTURE,
            "roles": {"liver": [{"kind": "isotropic", "correlation_m": 0.012, "seed": True}]},
        },
        {**TEXTURE, "extra": 1},
    ):
        with pytest.raises(ValueError):
            TextureSpec.from_dict(bad)
    default = json.loads(default_config_path("scene_texture_default.json").read_text())
    assert TextureSpec.from_dict(default).components()


# --------------------------------------------------------------------- voxel texture


def hollow(device, fibre=(1.0, 0.0, 0.0)):
    points, cells, labels, cavity = hollow_block()
    parts, positions = make_parts(points, cells, labels, cavity=cavity, device=device)
    parts.fibre_reference = torch.tensor(fibre, dtype=torch.float64, device=device).expand(
        len(cells), 3
    )
    return parts, positions


def texture_layer(parts, positions, values=TEXTURE):
    return TextureLayer(TextureSpec.from_dict(values), parts, positions)


@pytest.mark.parametrize("device", devices())
def test_element_tracking_keeps_part_ids_and_contains_voxels(device):
    parts, positions = hollow(device)
    frame = make_frame(positions, 0.0)
    grid = VoxelGrid.from_bounds(((0.005, 0.005, 0.005), (0.075, 0.075, 0.075)), 0.002)
    plain = rasterize_grid(frame, parts, grid, device)
    tracked = rasterize_grid(frame, parts, grid, device, element_labels=(30,))
    assert plain.elements is None and torch.equal(plain.part_id, tracked.part_id)
    index, element = tracked.elements
    assert len(index) == int((plain.part_id == 30).sum()) and len(torch.unique(index)) == len(index)
    shape = grid.shape
    ijk = torch.stack(
        [index // (shape[1] * shape[2]), (index // shape[2]) % shape[1], index % shape[2]], 1
    )
    centre = grid.to_world((ijk.double() + 0.5) * grid.spacing_m)
    corners = torch.as_tensor(positions, device=device)[parts.cells[element]]
    edges = (corners[:, 1:] - corners[:, :1]).transpose(1, 2)
    local = torch.linalg.solve(edges, (centre - corners[:, 0])[..., None])[..., 0]
    weights = torch.cat([1 - local.sum(1, keepdim=True), local], 1)
    assert float(weights.min()) > -1e-4


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(0.4), -math.sin(0.4)], [0.0, math.sin(0.4), math.cos(0.4)]]
    )


@pytest.mark.parametrize("device", devices())
def test_voxel_texture_follows_a_rigid_motion(device):
    parts, positions = hollow(device)
    layer = texture_layer(parts, positions)
    bound = layer.bind(ROLES, "ct")
    scene = Scene([layer])
    grid = VoxelGrid((0.005, 0.005, 0.005), 0.002, (35, 35, 35))
    first = RasterCache(device).get(make_frame(positions, 0.0), parts, grid, scene, bound)
    r, t = rotation(0.7), np.array([0.013, -0.021, 0.008])
    moved = positions @ r.T + t
    grid_b = VoxelGrid(
        tuple(r @ np.array(grid.origin_m) + t), 0.002, grid.shape, tuple(map(tuple, r))
    )
    second = RasterCache(device).get(make_frame(moved, 0.1), parts, grid_b, scene, bound)
    a, b = first.texture, second.texture
    common, ia, ib = np.intersect1d(a.index.cpu(), b.index.cpu(), return_indices=True)
    assert len(common) > 0.99 * max(len(a.index), len(b.index))
    assert torch.allclose(a.fields[ia], b.fields[ib], atol=1e-4)
    assert a.counts["untextured_voxels_of_textured_roles"] == 0
    assert abs(float(a.fields.std()) - 1) < 0.3  # a 2 cm block holds a few correlation lengths


@pytest.mark.parametrize("device", devices())
def test_bind_per_modality_and_identity(device):
    parts, positions = hollow(device)
    layer = texture_layer(parts, positions)
    ct, mr, us = (layer.bind(ROLES, m) for m in ("ct", "mr", "ultrasound"))
    assert len(ct.components) == 1 and len(mr.components) == 1 and len(us.components) == 2
    assert 30 in ct.mesh_labels and ct.part_roles[mesh_parts.part_ids()["scene:trabeculae"]]
    assert len({ct.identity, mr.identity, us.identity}) == 3
    only_us = {**TEXTURE, "roles": {"myocardium": [TEXTURE["roles"]["myocardium"][0]]}}
    assert texture_layer(parts, positions, only_us).bind(ROLES, "ct") is None
    assert bind(None, ROLES, "ct") is None


def test_ultrasound_factor_keeps_mean_power():
    parts, positions = hollow("cpu")
    bound = texture_layer(parts, positions).bind(ROLES, "ultrasound")
    points = torch.rand(200000, 3, dtype=torch.float64) * 0.5  # many correlation lengths
    axis = torch.zeros(len(points), 3, 3, dtype=torch.float64)
    axis[:, 0, 0] = 1
    factor = bound.amplitude_factor(points, axis, torch.full((len(points),), 30, dtype=torch.int32))
    assert abs(float(factor.square().mean()) - 1) < 0.03
    db = 20 * torch.log10(factor)
    assert float(db.std()) == pytest.approx(math.hypot(4.0, 2.0), rel=0.05)


# --------------------------------------------------------------------- command lines


def scene_file(tmp_path, *extra):
    path = tmp_path / "layers.json"
    layers = [{"layer": "pericardium", "spec": SCENE_SPEC}, *extra]
    path.write_text(json.dumps({"schema": 1, "layers": layers}))
    return path


@pytest.mark.parametrize("kind", ["ct", "mr", "us"])
def test_cli_scene_without_new_layers_matches_the_recorded_output(kind, tmp_path):
    args, out = COMMANDS[kind](tmp_path)
    assert main([*args, "--scene", str(scene_file(tmp_path))]) == 0
    assert summaries_close(output_summary(kind, out), REFERENCES["scene"][kind])
    assert "texture" not in json.loads((out / "metadata.json").read_text())


@pytest.mark.parametrize("kind", ["ct", "mr", "us"])
def test_cli_texture_changes_output_deterministically(kind, tmp_path):
    texture = {"layer": "texture", "spec": TEXTURE}
    summaries = []
    for name, seed in (("a", 3), ("b", 3), ("c", 4)):
        folder = tmp_path / name
        folder.mkdir()
        args, out = COMMANDS[kind](folder)
        spec = {**texture, "spec": {**TEXTURE, "seed": seed}}
        assert main([*args, "--scene", str(scene_file(folder, spec))]) == 0
        summaries.append(output_summary(kind, out))
    assert not summaries_close(summaries[0], REFERENCES["scene"][kind])
    assert not summaries_close(summaries[2], summaries[0])
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["texture"]["components"] and summaries_close(summaries[1], summaries[0])
    if kind != "us":
        assert meta["texture"]["voxels_over_frames"]["textured_voxels"]["min"] > 0
    else:
        assert meta["texture"]["scaled"]["tissue"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("kind", ["ct", "mr", "us"])
def test_cli_texture_on_cuda(kind, tmp_path):
    args, out = COMMANDS[kind](tmp_path)
    args = [("cuda:0" if a == "cpu" else a) for a in args]
    extra = [{"layer": "texture", "spec": TEXTURE}]
    assert main([*args, "--scene", str(scene_file(tmp_path, *extra))]) == 0
    assert "texture" in json.loads((out / "metadata.json").read_text())


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("kind", ["isotropic", "fibre"])
@pytest.mark.parametrize("modality,quantity", [("ct", "ct_hu"), ("mr", "mr_pd")])
def test_axis_elision_preserves_texture_and_fibre_specs(device, kind, modality, quantity):
    parts, positions = hollow(device)
    component = {"kind": kind, "correlation_m": 0.006, quantity: 0.2}
    if kind == "fibre":
        component["fibre_ratio"] = 3.0
    layer = texture_layer(parts, positions, {**TEXTURE, "roles": {"myocardium": [component]}})
    bound = layer.bind(ROLES, modality)
    assert bound.needs_axis == (kind == "fibre")
    frame = make_frame(positions, 0.0)
    grid = VoxelGrid((0.005, 0.005, 0.005), 0.002, (35, 35, 35))
    raster = rasterize_grid(frame, parts, grid, device, element_labels=bound.mesh_labels)
    actual = bound.voxel_fields(raster, frame, grid, Scene([layer]), device)
    # Retain the original axis-producing path as the exact control; fiber CT must
    # continue using it, while isotropic CT must produce the same field without it.
    bound.needs_axis = True
    expected = bound.voxel_fields(raster, frame, grid, Scene([layer]), device)
    assert torch.equal(actual.index, expected.index)
    assert torch.equal(actual.part_id, expected.part_id)
    assert torch.equal(actual.fields, expected.fields)
    assert actual.counts == expected.counts


@pytest.mark.parametrize("scale,clipped", [(1.04, False), (0.8, True), (1.3, True)])
def test_cyclic_texture_volume_gradients_match_analytic_and_independent_differences(scale, clipped):
    from cardioforger.imaging.scene.texture import cavity_volume

    parts, positions = hollow("cpu")
    cyclic = {"role": "myocardium", "chamber": "LV", "db_per_relative_volume": 8.0, "max_db": 2.5}
    bound = texture_layer(parts, positions, {**TEXTURE, "cyclic": cyclic}).bind(ROLES, "ultrasound")
    # Explicit consistently oriented closed tetrahedron. The hollow-block fixture
    # stores unoriented cavity faces, which do not define this divergence integral.
    reference = torch.tensor(
        [[0.01, 0.02, 0.03], [0.03, 0.02, 0.03], [0.01, 0.05, 0.03], [0.01, 0.02, 0.07]],
        dtype=torch.float64,
    )
    parts = SimpleNamespace(
        cavity_triangles={
            "LV": torch.tensor([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], dtype=torch.long)
        }
    )
    parameter = torch.tensor(scale, dtype=torch.float64, requires_grad=True)
    vertices = reference * parameter
    gain, db = bound.cyclic_gain(parts, vertices, reference)
    (gradient,) = torch.autograd.grad(gain, (parameter,))
    expected_db = min(max(8 * (scale**3 - 1), -2.5), 2.5)
    expected_gain = 10 ** (expected_db / 20)
    expected_gradient = 0.0 if clipped else expected_gain * math.log(10) / 20 * 24 * scale**2
    torch.testing.assert_close(gain, gain.new_tensor(expected_gain), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        gradient, gradient.new_tensor(expected_gradient), rtol=1e-12, atol=1e-12
    )
    assert (float(gradient.abs()) == 0) == clipped
    # The independent finite difference uses the earlier scalar forward path.
    step = 1e-5
    with torch.no_grad():
        upper, _ = bound.cyclic_gain(parts, reference * (scale + step), reference)
        lower, _ = bound.cyclic_gain(parts, reference * (scale - step), reference)
        historical_gain, historical_db = bound.cyclic_gain(parts, reference * scale, reference)
    assert isinstance(historical_gain, float) and isinstance(historical_db, float)
    assert float(db.detach()) == historical_db
    assert float(gain.detach()) == pytest.approx(historical_gain, rel=2e-15)
    assert float(gradient) == pytest.approx((upper - lower) / (2 * step), rel=1e-8, abs=1e-10)
    # Volume derivatives remain available independently of the display/source gain.
    parameter = torch.tensor(scale, dtype=torch.float64, requires_grad=True)
    volume = cavity_volume(parts.cavity_triangles["LV"], reference * parameter)
    (volume_gradient,) = torch.autograd.grad(volume, (parameter,))
    initial = cavity_volume(parts.cavity_triangles["LV"], reference)
    assert float(volume_gradient) == pytest.approx(3 * initial * scale**2, rel=1e-12)
