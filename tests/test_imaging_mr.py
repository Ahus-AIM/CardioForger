import json

import numpy as np
import pytest
import torch
from imaging_support import IDENTITY, cube_mesh, devices, make_frame, make_parts
from test_imaging_frames_cli import write_frame

from cardioforger.cli import main
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.materials import (
    CORE_ROLES,
    MaterialSet,
    MRMaterials,
    MRRole,
    default_config_path,
    load_mr_materials,
    load_role_assignment,
)
from cardioforger.imaging.mr import kspace, planes, protocol, signal, slice
from cardioforger.imaging.mr.protocol import MRPlane, MRProtocol, load_protocol
from cardioforger.imaging.renderers import MRRenderer
from cardioforger.imaging.volume import VoxelGrid, rasterize

PLANE = {"center_m": [0, 0, 0], "normal": [0, 0, 1], "readout_axis": [1, 0, 0]}
BOUNDS = ((-0.03, -0.03, -0.03), (0.03, 0.03, 0.03))


def protocol_values(**changes):
    values = json.loads(default_config_path("mr_bssfp_cine_default_reference.json").read_text())
    values.update(
        matrix=[16, 16],
        fov_m=[0.06, 0.06],
        slice_thickness_m=0.006,
        slice_subsamples=3,
        plane=PLANE,
        phases=2,
        start_time_s=0.0,
        phase_duration_s=0.016,
        views_per_segment=16,
        noise_relative=0.0,
    )
    values.update(changes)
    return values


def make_protocol(**changes):
    return MRProtocol.from_dict(protocol_values(**changes))


def mr_set():
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    return roles, MaterialSet(
        roles, load_mr_materials(default_config_path("mr_materials_default.json"))
    )


def test_default_materials_and_protocol_load():
    mr = load_mr_materials(default_config_path("mr_materials_default.json"))
    assert mr.field_t == 1.5 and set(mr.roles) >= set(CORE_ROLES) and len(mr.sha256) == 64
    assert MRMaterials.from_dict(mr.to_dict()) == mr
    assert all("PRIOR" in r.provenance for r in mr.roles.values())
    assert mr_set()[1].properties.roles["blood"].t1_ms == 1441
    default = load_protocol(default_config_path("mr_bssfp_cine_default.json"))
    assert default.plane is None and len(default.sha256) == 64 and default.matrix == (160, 160)


def test_material_validation():
    values = json.loads(default_config_path("mr_materials_default.json").read_text())
    for edit in (
        lambda v: v["roles"]["blood"].update(pd_relative=1.2),
        lambda v: v["roles"]["blood"].update(t1_ms=-1),
        lambda v: v["roles"]["blood"].update(t2star_ms=1000),
        lambda v: v["roles"]["blood"].pop("provenance"),
        lambda v: v["roles"]["blood"].update(extra=1),
        lambda v: v.update(field_t=7.0),
        lambda v: v.update(modality="ct"),
        lambda v: v["roles"].update(plasma=v["roles"]["blood"]),
    ):
        broken = json.loads(json.dumps(values))
        edit(broken)
        with pytest.raises(ValueError):
            MRMaterials.from_dict(broken)
    assert MRRole(0.5, 1, 1, 1, "x").chemical_shift_ppm == 0.0
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    partial = MRMaterials(1.5, {"blood": MRRole(0.8, 1400, 250, 50, "x")})
    with pytest.raises(ValueError, match="lack properties"):
        MaterialSet(roles, partial)


def test_protocol_validation():
    base = protocol_values()
    assert make_protocol().plane.phase_axis == pytest.approx((0, 1, 0))
    bad = [
        {"plane": {**PLANE, "readout_axis": [1, 0, 1]}},
        {"plane": {**PLANE, "normal": [0, 0, 0]}},
        {"sequence": "tse"},
        {"views_per_segment": 8},
        {"te_ms": 5.0},
        {"matrix": [16, 0]},
        {"extra": 1},
    ]
    for change in bad:
        with pytest.raises(ValueError):
            MRProtocol.from_dict({**base, **change})
    with pytest.raises(ValueError, match="segmented multi-beat acquisition is not implemented"):
        MRProtocol.from_dict({**base, "views_per_segment": 8})
    unnormalised = make_protocol(plane={**PLANE, "normal": [0, 0, 5]})
    assert unnormalised.plane.normal == (0.0, 0.0, 1.0)
    assert tuple(signal.SIGNAL_MODELS) == protocol.SEQUENCES


def test_bssfp_formula_and_contrast():
    tr, te, flip, t1, t2, pd = 3.0, 1.5, 60.0, 1000.0, 200.0, 0.8
    e1, e2, a = np.exp(-tr / t1), np.exp(-tr / t2), np.deg2rad(flip)
    expected = pd * np.sin(a) * (1 - e1) / (1 - (e1 - e2) * np.cos(a) - e1 * e2) * np.exp(-te / t2)
    got = signal.SIGNAL_MODELS["bssfp"](pd, t1, t2, tr, te, flip)
    assert float(got) == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(0.1732, abs=5e-4)  # hand-evaluated value
    roles = load_mr_materials(default_config_path("mr_materials_default.json")).roles
    default = load_protocol(default_config_path("mr_bssfp_cine_default.json"))

    def level(name):
        r = roles[name]
        return float(
            signal.bssfp_steady_state(
                r.pd_relative, r.t1_ms, r.t2_ms, default.tr_ms, default.te_ms, default.flip_deg
            )
        )

    assert level("blood") > 2 * level("myocardium") > level("lung")


@pytest.mark.parametrize("device", devices())
def test_slab_uniform_cube_and_box_profile(device):
    grid = VoxelGrid.from_bounds(BOUNDS, 0.002)
    uniform = torch.zeros(grid.shape, device=device)
    uniform[5:25, 5:25, 5:25] = 1.0  # x, y, z in [-0.02, 0.02)
    # centre-inside samples are exact; samples beyond the grid are zero
    image = slice.sample_slab(uniform, grid, MRPlane(**PLANE), make_protocol(), device)
    assert image.shape == (16, 16)
    assert image[8, 8].item() == pytest.approx(1.0)
    assert image[0, 0].item() == 0.0  # at (-0.0281, -0.0281) outside the cube
    wide = make_protocol(fov_m=[0.2, 0.2])
    far = slice.sample_slab(
        torch.ones(grid.shape, device=device), grid, MRPlane(**PLANE), wide, device
    )
    assert far[0, 0].item() == 0.0 and far[8, 8].item() == pytest.approx(1.0)
    # step in z: voxels with center below z = 0 are 1; slab 16 voxels thick, 8 sub-planes
    step = torch.zeros(grid.shape, device=device)
    step[:, :, :15] = 1.0
    thick = make_protocol(slice_thickness_m=0.016, slice_subsamples=8)
    half = slice.sample_slab(step, grid, MRPlane(**PLANE), thick, device)
    assert half[8, 8].item() == pytest.approx(0.5, abs=1e-6)


def phantom(frames_x_shifts, device):
    points, cells, _ = cube_mesh(2, 0.04, origin=(-0.02, -0.02, -0.02))
    roles, materials = mr_set()
    parts, positions = make_parts(
        points, cells, np.full(len(cells), 30), wall_band_m=roles.wall_bands_m(), device=device
    )
    frames = []
    for k, shift in enumerate(frames_x_shifts):
        moved = positions.copy()
        moved[: len(points), 0] += shift
        frames.append(make_frame(moved, 0.004 * k))
    return parts, materials, frames


@pytest.mark.parametrize("device", devices())
def test_static_kspace_reconstructs_direct_slab(device):
    parts, materials, frames = phantom([0.0] * 9, device)
    proto = make_protocol()
    renderer = MRRenderer(0.002, BOUNDS, seed=1)
    prepared = renderer.prepare(parts, materials, proto, device)
    result = renderer.render(prepared, frames)
    table, background, _ = renderer._signal_table(prepared)
    volume = rasterize(frames[0], parts, 0.002, BOUNDS, device).property_volume(table, background)
    direct = slice.sample_slab(volume, prepared.grid, proto.plane, proto, device)
    assert result.cine.shape == (2, 16, 16) and result.kspace.dtype == torch.complex64
    for phase in range(2):
        assert torch.allclose(result.cine[phase], direct, rtol=1e-4, atol=1e-5)
    myocardium = result.cine[0, 8, 8].item()
    assert myocardium == pytest.approx(table[30], rel=1e-4)
    assert result.cine[0, 0, 0].item() == pytest.approx(background, rel=1e-4)
    meta = result.metadata()
    assert meta["clinical_realism_validated"] is False and meta["modality"] == "mr"
    assert set(meta["timing_s"]["stages_s"]) == {"rasterise", "slab", "kspace"}
    assert "exp(-TE/T2)" in meta["signal_model"]["formula"]
    assert meta["config_hashes"]["mr_materials_sha256"] == materials.properties.sha256


def test_noise_is_reproducible_and_scaled():
    parts, materials, frames = phantom([0.0] * 9, "cpu")
    proto = make_protocol(noise_relative=0.1)
    a = MRRenderer(0.002, BOUNDS, seed=5)
    prepared = a.prepare(parts, materials, proto, "cpu")
    first, again = a.render(prepared, frames), a.render(prepared, frames)
    other = MRRenderer(0.002, BOUNDS, seed=6).render(prepared, frames)
    assert torch.equal(first.cine, again.cine) and not torch.equal(first.cine, other.cine)
    assert first.metadata()["noise"]["sigma_per_component"] > 0


def test_lines_use_several_frames_when_phantom_moves():
    parts, materials, frames = phantom([0.001 * k for k in range(9)], "cpu")
    proto = make_protocol()
    renderer = MRRenderer(0.002, BOUNDS, seed=1)
    result = renderer.render(renderer.prepare(parts, materials, proto, "cpu"), frames)
    assert len(np.unique(result.frame_index[0])) >= 3
    assert result.frame_index[1].min() >= result.frame_index[0].max()
    assert (np.diff(result.frame_index.ravel()) >= 0).all()
    static_frames = phantom([0.0] * 9, "cpu")[2]
    static = renderer.render(renderer.prepare(parts, materials, proto, "cpu"), static_frames)
    assert not torch.allclose(result.kspace, static.kspace)
    assert len(result.metadata()["frames"]["used"]) == len(np.unique(result.frame_index))
    # linear order: the center row is acquired by line ny // 2
    assert kspace.line_rows(16)[8] == 0 and kspace.line_rows(16)[0] == 8


def test_frames_must_cover_every_line():
    parts, materials, frames = phantom([0.0] * 3, "cpu")
    renderer = MRRenderer(0.002, BOUNDS, seed=1)
    with pytest.raises(ValueError, match="more than"):
        renderer.render(renderer.prepare(parts, materials, make_protocol(), "cpu"), frames)


def test_prepare_refuses_inconsistent_inputs():
    parts, materials, _ = phantom([0.0], "cpu")
    renderer = MRRenderer(0.002, BOUNDS, seed=1)
    with pytest.raises(ValueError, match="no plane"):
        renderer.prepare(parts, materials, make_protocol(plane=None), "cpu")
    with pytest.raises(ValueError, match="field strength"):
        renderer.prepare(parts, materials, make_protocol(field_t=3.0), "cpu")


def test_short_axis_plane_from_synthetic_lv():
    rng = np.random.default_rng(0)
    axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    side = np.array([0.0, 0.0, 1.0])
    third = np.cross(axis, side)
    local = rng.normal(size=(200, 3))
    local /= np.linalg.norm(local, axis=1, keepdims=True)
    lv = local * np.array([0.04, 0.012, 0.012])  # long along axis
    lv = lv[:, :1] * axis + lv[:, 1:2] * side + lv[:, 2:3] * third
    rv = lv[:6] * 0.3 + 0.03 * third  # RV cluster offset along `third`
    base = np.array([-0.05, -0.05, 0.0])  # mitral block lies at the -axis end
    block = base + 0.004 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    positions = np.vstack([lv, rv, block, rv[:4] + 1.0, rv[:4] + 2.0])
    n_lv, n_rv = len(lv), len(rv)
    lv_ids = np.arange(n_lv)
    tri = lambda ids: np.stack([ids[:-2], ids[1:-1], ids[2:]], 1)  # noqa: E731
    rv_ids = n_lv + np.arange(n_rv)
    block_ids = n_lv + n_rv + np.arange(4)
    extra = n_lv + n_rv + 4
    surfaces = {
        131: tri(lv_ids),
        130: tri(rv_ids),
        132: tri(extra + np.arange(4)),
        133: tri(extra + 4 + np.arange(4)),
    }
    parts = mesh_parts.MeshParts.from_arrays(
        block_ids[None], np.array([37]), surfaces, len(positions), IDENTITY, {}
    )
    frame = make_frame(positions, 1.5)
    centre0, text = planes.short_axis_plane(parts, frame, 0.0)
    centre1, _ = planes.short_axis_plane(parts, frame, 1.0)
    plane = planes.short_axis_plane(parts, frame, 0.5)[0]
    assert float(np.dot(plane.normal, axis)) > 0.99  # base -> apex orientation
    assert (np.array(centre1.center_m) - np.array(centre0.center_m)) @ axis > 0.06
    assert abs(float(np.dot(plane.readout_axis, plane.normal))) < 1e-9
    toward_rv = positions[n_lv : n_lv + n_rv].mean(0) - lv.mean(0)
    assert abs(float(np.dot(plane.readout_axis, plane.normal))) < 1e-9
    assert float(np.dot(plane.readout_axis, toward_rv)) < 0  # RV at the lower column (left)
    assert "DERIVED" in text and planes.SHORT_AXIS_CONVENTION in text
    with pytest.raises(ValueError):
        planes.short_axis_plane(parts, frame, 1.5)
    # Four-chamber: add a tricuspid block (label 36) offset from the mitral block along `third`.
    tric = block + 0.03 * third
    positions4 = np.vstack([positions, tric])
    tric_ids = len(positions) + np.arange(4)
    parts4 = mesh_parts.MeshParts.from_arrays(
        np.stack([block_ids, tric_ids]), np.array([37, 36]), surfaces, len(positions4), IDENTITY, {}
    )
    a4c, text4 = planes.four_chamber_plane(parts4, make_frame(positions4, 1.5), 0.25)
    # The fitted long axis differs from the nominal one by a fraction of a degree.
    assert abs(float(np.dot(a4c.normal, axis))) < 0.01  # plane contains the long axis
    assert abs(float(np.dot(a4c.normal, third))) < 0.01  # and the mitral-to-tricuspid direction
    assert abs(float(np.dot(a4c.normal, a4c.readout_axis))) < 1e-9
    assert abs(float(np.dot(a4c.readout_axis, axis))) < 0.03  # columns across the long axis
    assert float(np.dot(a4c.phase_axis, axis)) < -0.999  # apex direction = decreasing row
    rv_centroid = positions[n_lv : n_lv + n_rv].mean(0)
    assert float(np.dot(a4c.readout_axis, lv.mean(0) - rv_centroid)) > 0.01  # RV left of LV
    assert "four-chamber" in text4 and planes.FOUR_CHAMBER_CONVENTION in text4

    # Rendered orientation: blobs at the apex side, the LV and the RV centroids in the slab image.
    grid = VoxelGrid.from_bounds(((-0.08,) * 3, (0.08,) * 3), 0.004)
    coordinates = np.stack(
        np.meshgrid(*(np.asarray(grid.centres_1d(a, "cpu")) for a in range(3)), indexing="ij")
    )

    def pixel(plane, point):
        blob = np.exp(-(((coordinates - np.reshape(point, (3, 1, 1, 1))) ** 2).sum(0)) / 0.004**2)
        wide = make_protocol(
            matrix=[32, 32],
            views_per_segment=32,
            fov_m=[0.16, 0.16],
            slice_thickness_m=0.12,
            slice_subsamples=7,
        )
        image = slice.sample_slab(torch.tensor(blob), grid, plane, wide, "cpu").numpy()
        return np.unravel_index(image.argmax(), image.shape)

    lv_centre, apex_side = lv.mean(0), lv.mean(0) + 0.03 * axis
    for plane in (a4c,):
        assert pixel(plane, apex_side)[0] < pixel(plane, lv_centre)[0]  # apex above the LV
        assert pixel(plane, rv_centroid)[1] < pixel(plane, lv_centre)[1]  # RV left of LV
    sa = planes.short_axis_plane(parts, frame, 0.5)[0]
    assert pixel(sa, rv_centroid)[1] < pixel(sa, lv_centre)[1]
    with pytest.raises(ValueError, match="label 36"):
        planes.four_chamber_plane(parts, frame, 0.25)


def test_render_mr_cli_on_synthetic_case(tmp_path):
    points, cells, _ = cube_mesh(2, 0.04, origin=(-0.02, -0.02, -0.02))
    parts, positions = make_parts(points, cells, np.full(len(cells), 30))
    case = tmp_path / "case"
    case.mkdir()
    surfaces = np.vstack([parts.cavity_triangles[n].numpy() for n in ("LV", "RA", "RV", "LA")])
    params = np.zeros((len(cells), 12))
    params[:, 10] = 30
    np.savez(
        case / "case.npz",
        nodes=positions,
        initial_position=positions,
        cells=cells,
        gradient=np.zeros((len(cells), 4, 3)),
        volume=np.ones(len(cells)),
        basis=np.zeros((len(cells), 3, 3)),
        parameters=params,
        fixed=np.zeros((len(positions), 3), bool),
        triangles=surfaces,
        surface_ids=np.repeat([131, 132, 130, 133], 4),
    )
    (case / "case.json").write_text(
        json.dumps({"settings_sha256": "s", "source_sha256": {"Nodes": "n"}})
    )
    run = tmp_path / "run"
    run.mkdir()
    for k in range(9):
        write_frame(run / f"frame-{k * 4:06d}.npz", positions, k * 0.004)
    from beat_record_support import write_case_run

    write_case_run(run, case, [{"time_s": k * 0.004, "position": positions} for k in range(9)])
    proto = tmp_path / "protocol.json"
    proto.write_text(json.dumps(protocol_values(noise_relative=0.05)))
    out = tmp_path / "out"
    args = [
        "render-mr",
        "--native-only",
        str(run),
        "--case",
        str(case),
        "--roles",
        str(default_config_path("roles_karlsruhe_default.json")),
        "--materials",
        str(default_config_path("mr_materials_default.json")),
        "--protocol",
        str(proto),
        "--output",
        str(out),
        "--device",
        "cpu",
        "--spacing-m",
        "0.002",
        "--bounds-m",
        *map(str, (*BOUNDS[0], *BOUNDS[1])),
        "--seed",
        "1",
    ]
    code = main(args)
    assert code == 0
    for name in ("cine.npz", "kspace.npz", "metadata.json"):
        assert (out / name).exists()
    cine = np.load(out / "cine.npz")
    assert cine["magnitude"].shape == (2, 16, 16) and cine["frame_index"].shape == (2, 16)
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["device"] == "cpu" and meta["config_hashes"]["protocol_sha256"] == (
        __import__("hashlib").sha256(proto.read_bytes()).hexdigest()
    )
    assert meta["plane"]["provenance"] == "explicit plane from the protocol"
    derived = tmp_path / "derived"
    at = args.index("--bounds-m")
    skipped = [*args[:at], *args[at + 7 :], "--roi-margin-m", "0.004"]
    skipped[skipped.index(str(out))] = str(derived)
    assert main(skipped) == 0
    derived_meta = json.loads((derived / "metadata.json").read_text())
    assert derived_meta["grid"]["bounds_source"] == "derived"
    assert meta["grid"]["bounds_source"] == "explicit"
    assert derived_meta["raster_cache"]["rasterisations"] >= 1


@pytest.mark.parametrize("device", devices())
def test_owned_slab_sampler_reuses_exact_coordinates_for_rotated_strided_volumes(device):
    from types import SimpleNamespace

    from cardioforger.imaging.mr.extensions import Extensions

    proto = make_protocol()
    plane = MRPlane((0.004, -0.003, 0.002), (1, 2, 3), (2, -1, 0))
    grid = VoxelGrid((-0.04, -0.04, -0.04), 0.002, (39, 41, 43))
    sampler = slice.SlabSampler(grid, plane, proto, device)
    cached = sampler.coords.clone()
    job = SimpleNamespace(grid=grid, plane=plane, protocol=proto, device=device, frames=[])
    ext, reference = Extensions(job), Extensions(job, cache_slab=False)
    for offset in [0.0, 0.3]:
        vol = (
            torch.arange(39 * 41 * 86, device=device, dtype=torch.float32).reshape(39, 41, 86)[
                ..., ::2
            ]
            / 10000
            + offset
        )
        before = vol.clone()
        expected = slice.sample_slab(vol, grid, plane, proto, device)
        assert torch.equal(sampler(vol), expected)
        assert torch.equal(ext.sample(vol), reference.sample(vol))
        complex_vol = torch.complex(vol, vol * 0.25)
        assert torch.equal(ext.sample(complex_vol), reference.sample(complex_vol))
        assert torch.equal(vol, before) and torch.equal(sampler.coords, cached)
    other = VoxelGrid((-0.039, -0.04, -0.04), 0.002, (39, 41, 43))
    new_sampler = slice.SlabSampler(other, plane, proto, device)
    assert not torch.equal(new_sampler.coords, sampler.coords)
    assert torch.equal(new_sampler(vol), slice.sample_slab(vol, other, plane, proto, device))


def test_patient_up_basis_preserves_slice_and_handedness():
    original = MRPlane((0.012, -0.023, 0.034), (0.2, -0.5, 0.7), (0.5, 0.2, 0.0))
    anterior = np.array([0.1, 0.9, -0.3])
    got = planes.patient_up_plane(original, anterior)
    assert got.center_m == original.center_m
    assert got.normal == pytest.approx(original.normal, abs=1e-15)
    assert np.dot(got.readout_axis, anterior) == pytest.approx(0, abs=1e-14)
    assert np.dot(got.phase_axis, anterior) < 0
    assert np.cross(got.readout_axis, got.phase_axis) == pytest.approx(got.normal)
    assert planes.patient_up_plane(got, anterior).readout_axis == pytest.approx(got.readout_axis)
    # Any point in the old plane remains in the new one, including off-center points.
    point = np.array(original.center_m) + 0.04 * np.array(original.readout_axis)
    assert np.dot(point - got.center_m, got.normal) == pytest.approx(0, abs=1e-14)


@pytest.mark.parametrize("anterior", [(0, 0, 0), (0, 0, 1), (0, 0, 0.001), (np.nan, 0, 1)])
def test_patient_up_rejects_undefined_direction(anterior):
    plane = MRPlane((0, 0, 0), (0, 0, 1), (1, 0, 0))
    with pytest.raises(ValueError, match="Patient anterior"):
        planes.patient_up_plane(plane, anterior)
