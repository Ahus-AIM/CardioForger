"""Anisotropic myocardial backscatter and epicardial/endocardial interface scatterers."""

import dataclasses
import json
import math

import numpy as np
import pytest
import torch
from beat_record_support import write_case_run
from imaging_support import cube_mesh, devices, make_frame
from test_imaging_us import (
    DEFAULT,
    roles_and_materials,
    small_protocol,
    us_mesh,
    us_parts,
    write_case,
)

from cardioforger.cli import main
from cardioforger.imaging.materials import (
    AcousticMaterials,
    MaterialSet,
    default_config_path,
    load_acoustic_materials,
)
from cardioforger.imaging.us import anisotropy, surfaces
from cardioforger.imaging.us.protocol import USProbe, USProtocol, USSurfaces
from cardioforger.imaging.us.renderer import USRenderer
from cardioforger.imaging.us.scatterers import TissueScatterers


def reference_gradient(points, cells):
    """Shape-function gradients (E, 4, 3) as ``core.case`` builds them."""
    edges = (points[cells[:, 1:]] - points[cells[:, :1]]).transpose(0, 2, 1)
    inverse = np.linalg.inv(edges)
    return np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1)


def rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# -------------------------------------------------------------- anisotropy


@pytest.mark.parametrize("device", devices())
def test_anisotropy_factor_parallel_perpendicular_and_45_degrees(device):
    db = torch.full((3,), 8.0, dtype=torch.float64, device=device)
    beam = torch.tensor([[0.0, 0.0, 1.0]] * 3, dtype=torch.float64, device=device)
    s = math.sqrt(0.5)
    fibre = torch.tensor([[0, 0, 1.0], [1.0, 0, 0], [s, 0, s]], dtype=torch.float64, device=device)
    factor = anisotropy.anisotropy_factor(fibre, beam, db).cpu().numpy()
    assert factor[0] == pytest.approx(10 ** (-8 / 20))  # parallel: A dB weaker in amplitude
    assert factor[1] == pytest.approx(1.0)  # perpendicular unchanged
    assert factor[2] == pytest.approx(10 ** (-8 / 40))  # cos^2 = 1/2
    flipped = anisotropy.anisotropy_factor(-fibre, beam, db).cpu().numpy()
    assert np.allclose(flipped, factor)  # fiber sign is immaterial


@pytest.mark.parametrize("device", devices())
def test_fibre_transport_rotation_and_stretch(device):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]) * 0.01
    cells = np.array([[0, 1, 2, 3]])
    gradient = torch.tensor(reference_gradient(points, cells), device=device)
    f0 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64, device=device)
    cells_t = torch.tensor(cells, device=device)
    rotated = torch.tensor(points @ rotation_z(0.7).T, device=device)
    f = anisotropy.transport_fibre(rotated, cells_t, gradient, f0)
    assert np.allclose(f.cpu().numpy(), [[math.cos(0.7), math.sin(0.7), 0]], atol=1e-12)
    shear = torch.tensor(points @ np.array([[1.0, 0.0, 0], [0.6, 1.0, 0], [0, 0, 3.0]]).T)
    sheared = anisotropy.transport_fibre(shear.to(device), cells_t, gradient, f0)
    assert sheared.norm().item() == pytest.approx(1.0)
    assert np.allclose(sheared.cpu().numpy(), [[1, 0.6, 0]] / np.hypot(1, 0.6))
    stretched = torch.tensor(points * np.array([2.0, 0.5, 4.0]), device=device)
    assert np.allclose(
        anisotropy.transport_fibre(stretched, cells_t, gradient, f0).cpu().numpy(), [[1, 0, 0]]
    )
    collapsed = torch.zeros_like(rotated)
    assert not anisotropy.transport_fibre(collapsed, cells_t, gradient, f0).any()


# ----------------------------------------------------------------- materials


def test_role_anisotropy_is_optional_nonnegative_and_set_for_myocardium():
    values = json.loads(default_config_path("acoustic_materials_default.json").read_text())
    assert values["roles"]["myocardium"]["backscatter_anisotropy_db"] == 8.0
    assert "ASSUMED" in values["roles"]["myocardium"]["provenance"]
    del values["roles"]["myocardium"]["backscatter_anisotropy_db"]  # old files stay valid
    assert AcousticMaterials.from_dict(values).roles["myocardium"].backscatter_anisotropy_db == 0
    values["roles"]["myocardium"]["backscatter_anisotropy_db"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        AcousticMaterials.from_dict(values)


def test_protocol_surfaces_block_is_optional_and_validated():
    values = json.loads(DEFAULT.read_text())
    protocol = USProtocol.from_dict(values)
    assert protocol.surfaces.enabled and protocol.surfaces.outside_role == "pericardial_surface"
    assert USProtocol.from_dict(protocol.to_dict()).identity() == protocol.identity()
    del values["surfaces"]
    old = USProtocol.from_dict(values)
    assert old.surfaces == USSurfaces() and not old.surfaces.enabled
    assert "surfaces" not in old.to_dict()  # files without the block keep their identity
    values["surfaces"] = {"enabled": True, "density_per_mm2": 0}
    with pytest.raises(ValueError, match="missing"):
        USProtocol.from_dict(values)
    with pytest.raises(ValueError, match="positive"):
        USSurfaces(density_per_mm2=0)


# ------------------------------------------------------------------ surfaces


def test_reflection_coefficient_from_roles():
    _, materials = roles_and_materials()
    roles = materials.roles
    z = lambda r: r.density_kg_m3 * r.sound_speed_m_s  # noqa: E731
    mine, outside = roles["myocardium"], roles["pericardial_surface"]
    expected = abs(z(mine) - z(outside)) / (z(mine) + z(outside))
    assert surfaces.reflection_coefficient(mine, outside) == pytest.approx(expected)
    assert surfaces.reflection_coefficient(outside, mine) == pytest.approx(expected)
    assert surfaces.reflection_coefficient(mine, mine) == 0
    assert (
        surfaces.reflection_coefficient(mine, roles["blood"])
        < surfaces.reflection_coefficient(mine, outside)
        < 1
    )


def test_lobe_is_maximal_at_normal_incidence_and_monotone():
    angle = torch.linspace(0, math.pi / 2, 50, dtype=torch.float64)
    values = surfaces.lobe(angle.cos(), 2.0)
    assert values[0] == 1.0 and values[-1] < 1e-12
    assert bool((values[1:] <= values[:-1]).all())
    steeper = surfaces.lobe(angle.cos(), 6.0)
    assert bool((steeper <= values + 1e-15).all())


def test_epicardial_faces_on_hollow_block_exclude_the_cavity():
    positions, cells, labels, faces = us_mesh()
    roles, _ = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    epicardium = surfaces.epicardial_faces(parts)
    assert len(epicardium) == 6 * 8 * 8 * 2  # outer skin: 6 sides x 8 x 8 squares x 2 triangles
    cavity = {tuple(sorted(t)) for t in faces[131].tolist()}
    assert len(cavity) == 6 * 2 * 2 * 2
    assert not cavity & {tuple(sorted(t)) for t in epicardium.tolist()}
    coordinates = positions[epicardium.numpy()]
    on_skin = (np.isclose(coordinates, 0) | np.isclose(coordinates, 0.08)).any(2)
    assert on_skin.all()  # every vertex of a skin face lies on the block boundary


@pytest.mark.parametrize("device", devices())
def test_surface_scatterers_lie_on_their_triangles_and_move_with_the_mesh(device):
    positions, cells, labels, faces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    settings = USSurfaces(enabled=True, density_per_mm2=0.2, lobe_power=2.0, interface_gain=5.0)
    scatterers = surfaces.SurfaceScatterers.sample(
        parts, materials.roles, positions, settings, seed=4, device=device
    )
    summary = scatterers.summary
    assert summary["epicardium"]["samples"] == round(summary["epicardium"]["area_mm2"] * 0.2)
    assert summary["epicardium"]["area_mm2"] == pytest.approx(6 * 80 * 80, rel=1e-9)
    assert summary["endocardium:LV"]["area_mm2"] == pytest.approx(6 * 20 * 20, rel=1e-9)
    assert summary["epicardium"]["other_side_role"] == "pericardial_surface"
    assert summary["endocardium:LV"]["other_side_role"] == "blood"
    vertices = torch.tensor(positions, dtype=torch.float64, device=device)
    origin = torch.tensor([0.04, 0.04, -0.05], dtype=torch.float64, device=device)
    point, amplitude = scatterers.evaluate(vertices, origin)
    triangle = vertices[scatterers.vertex_ids]
    normal = torch.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0], dim=1)
    normal = normal / normal.norm(dim=1, keepdim=True)
    assert (((point - triangle[:, 0]) * normal).sum(1)).abs().max() < 1e-12  # in the plane
    assert torch.allclose(scatterers.barycentric.sum(1), torch.ones_like(point[:, 0]))
    assert float(scatterers.barycentric.min()) >= 0
    shift = torch.tensor([0.01, -0.02, 0.03], dtype=torch.float64, device=device)
    moved, again = scatterers.evaluate(vertices + shift, origin + shift)
    assert torch.allclose(moved, point + shift, atol=1e-12)
    assert torch.allclose(again, amplitude, rtol=1e-5, atol=1e-9)
    epi = scatterers.group == 0
    assert float(amplitude[epi].mean()) > float(amplitude[~epi].mean())  # R: wall/pericardium
    twice = surfaces.SurfaceScatterers.sample(
        parts, materials.roles, positions, settings, seed=4, device=device
    )
    assert torch.equal(twice.vertex_ids, scatterers.vertex_ids)  # persistent and seeded


# --------------------------------------------------------------- end to end


def slab_scene(
    device,
    *,
    fibre_axis,
    anisotropy_db,
    fibres=True,
    surfaces_on=False,
    anisotropy_model="cosine_squared",
):
    points, cells, _ = cube_mesh(4, 0.04, origin=(-0.02, -0.02, 0.03))
    roles, materials = roles_and_materials()
    extra, chambers = [], {}
    for k, sid in enumerate((131, 132, 130, 133)):  # four tiny chambers far from the slab
        a = len(points) + len(extra)
        corner = np.array([0.3 + 0.05 * k, 0.0, 0.0])
        extra.extend(corner + 0.02 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]))
        chambers[sid] = np.array(
            [[a, a + 1, a + 2], [a, a + 1, a + 3], [a, a + 2, a + 3], [a + 1, a + 2, a + 3]]
        )
    positions = np.vstack([points, *extra])
    parts = us_parts(positions, cells, np.full(len(cells), 30), chambers, roles.wall_bands_m())
    myocardium = dataclasses.replace(
        materials.roles["myocardium"],
        backscatter_anisotropy_db=anisotropy_db,
        backscatter_anisotropy_model=anisotropy_model,
    )
    materials = AcousticMaterials({**materials.roles, "myocardium": myocardium})
    if fibres:
        parts.fibre_reference = torch.zeros(len(cells), 3, dtype=torch.float64)
        parts.fibre_reference[:, fibre_axis] = 1
        parts.reference_gradient = torch.tensor(reference_gradient(positions, cells))
    frames = [make_frame(positions, 0.01 * k, tag="ab"[k]) for k in range(2)]
    protocol = small_protocol(
        probe=USProbe((0, 0, 0), (0, 0, 1), (1, 0, 0)),
        transmits=2,
        frames=1,
        scatterers_per_mm3=0.5,
        blood_scatterers_per_mm3=0.05,
        surfaces=USSurfaces(enabled=surfaces_on, density_per_mm2=2.0, interface_gain=50.0),
    )
    renderer = USRenderer(seed=7, blood_without_flow="static")
    prepared = renderer.prepare(
        parts, MaterialSet(roles, materials), protocol, device,
        reference_frame=frames[0],
    )  # fmt: skip
    return renderer.render(prepared, frames), protocol


def slab_mean(result, protocol):
    radius = torch.linspace(
        protocol.near_m, protocol.depth_m, protocol.samples_axial, device=result.envelope.device
    )[:, None]
    angle = torch.linspace(-math.pi / 4, math.pi / 4, protocol.lines, device=radius.device)[None]
    region = (radius > 0.04) & (radius < 0.06) & ((radius * angle.sin()).abs() < 0.01)
    assert region.sum() > 200
    return float(result.envelope[0][region].mean())


@pytest.mark.parametrize("device", devices())
def test_slab_is_brighter_when_fibres_are_perpendicular_to_the_beam(device):
    across, protocol = slab_scene(device, fibre_axis=0, anisotropy_db=8.0)
    along, _ = slab_scene(device, fibre_axis=2, anisotropy_db=8.0)
    plain, _ = slab_scene(device, fibre_axis=2, anisotropy_db=0.0)
    mean_across, mean_along, mean_plain = (slab_mean(r, protocol) for r in (across, along, plain))
    assert mean_across > mean_along
    assert mean_along / mean_across < 0.7  # 8 dB is a factor 0.4 in amplitude along the beam
    assert mean_across == pytest.approx(mean_plain, rel=0.15)  # perpendicular is unmodulated
    stats = along.metadata()["scatterers"]["anisotropy"]
    assert stats["enabled"] and len(stats["fraction_modulated_per_frame"]) == 1
    assert stats["fraction_modulated_per_frame"][0] > 0.9
    assert stats["mean_factor_per_frame"][0] < 0.55
    assert stats["mean_factor_per_frame"][0] == pytest.approx(10 ** (-8 / 20), rel=0.2)
    mild = across.metadata()["scatterers"]["anisotropy"]["mean_factor_per_frame"][0]
    assert mild > 0.95


@pytest.mark.parametrize("device", devices())
def test_disabled_features_reproduce_the_isotropic_output(device):
    reference, _ = slab_scene(device, fibre_axis=2, anisotropy_db=0.0)
    unavailable, _ = slab_scene(device, fibre_axis=2, anisotropy_db=8.0, fibres=False)
    scale = float(reference.envelope.abs().max())
    assert torch.allclose(unavailable.envelope, reference.envelope, rtol=1e-4, atol=1e-5 * scale)
    meta = unavailable.metadata()["scatterers"]
    assert not meta["anisotropy"]["enabled"] and meta["anisotropy"]["unavailable_scatterers"] > 0
    assert meta["surface_count"] == 0 and meta["surfaces"] == {"enabled": False}
    assert reference.metadata()["scatterers"]["anisotropy"]["enabled"] is False
    modulated, _ = slab_scene(device, fibre_axis=2, anisotropy_db=8.0)
    assert not torch.allclose(modulated.envelope, reference.envelope, rtol=1e-2, atol=1e-3 * scale)


@pytest.mark.parametrize("device", devices())
def test_enabling_surfaces_adds_a_bright_skin_to_the_slab(device):
    plain, _ = slab_scene(device, fibre_axis=0, anisotropy_db=0.0)
    skinned, _ = slab_scene(device, fibre_axis=0, anisotropy_db=0.0, surfaces_on=True)
    meta = skinned.metadata()["scatterers"]
    assert meta["surface_count"] > 0 and meta["surfaces"]["count"] == meta["surface_count"]
    assert meta["surfaces"]["by_family"]["epicardium"]["faces"] == 6 * 16 * 2
    assert float(skinned.envelope.max()) > float(plain.envelope.max())


def write_fibre_case(directory, positions, cells, labels, surfaces_by_id):
    write_case(directory, positions, cells, labels, surfaces_by_id)
    with np.load(directory / "case.npz") as data:
        values = dict(data)
    basis = np.zeros((len(cells), 3, 3))
    basis[:] = np.eye(3)  # columns f, s, n: the fiber is x
    values["basis"] = basis
    values["gradient"] = reference_gradient(positions, cells)
    np.savez(directory / "case.npz", **values)


def test_render_us_cli_with_anisotropy_and_surfaces(tmp_path):
    positions, cells, labels, faces = us_mesh()
    case = tmp_path / "case"
    write_fibre_case(case, positions, cells, labels, faces)
    run = write_case_run(
        tmp_path / "run", case, [{"time_s": k * 0.002, "position": positions} for k in range(3)]
    )
    values = small_protocol().to_dict()
    values["probe"] = {
        "origin_m": [0.04, 0.04, -0.01],
        "axis": [0, 0, 1],
        "lateral_axis": [1, 0, 0],
    }
    values["surfaces"] = USSurfaces(
        enabled=True, density_per_mm2=0.5, interface_gain=20.0
    ).to_dict()
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(values))
    out = tmp_path / "out"
    code = main(
        [
            "render-us", str(run), "--native-only", "--case", str(case),
            "--roles", str(default_config_path("roles_karlsruhe_default.json")),
            "--materials", str(default_config_path("acoustic_materials_default.json")),
            "--protocol", str(protocol), "--output", str(out), "--device", "cpu",
            "--seed", "1", "--end-time", "0.0045",
        ]
    )  # fmt: skip
    assert code == 0
    meta = json.loads((out / "metadata.json").read_text())
    scatterers = meta["scatterers"]
    assert scatterers["anisotropy"]["enabled"] and scatterers["surface_count"] > 0
    frames = meta["frames"]["bmode_frames_rendered"]
    assert len(scatterers["anisotropy"]["mean_factor_per_frame"]) == frames
    assert scatterers["surfaces"]["outside_role"] == "pericardial_surface"
    envelope = np.load(out / "envelope.npz")["envelope"]
    assert np.isfinite(envelope).all() and envelope.max() > 0


def test_tissue_scatterers_without_fibre_data_record_unavailable():
    positions, cells, labels, faces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    tissue = TissueScatterers.sample(parts, roles, materials.roles, positions, 0.02, 1, "cpu")
    assert tissue.aniso_index is None and tissue.anisotropy_unavailable == tissue.count
    assert load_acoustic_materials(default_config_path("acoustic_materials_default.json"))


@pytest.mark.parametrize("device", devices())
def test_yociss_fei_paper_angles_scaling_sign_and_legacy_parity(device):
    theta = (
        torch.tensor([0.0, 30.0, 45.0, 60.0, 90.0], dtype=torch.float64, device=device)
        * math.pi
        / 180
    )
    fibre = torch.stack([theta.sin(), torch.zeros_like(theta), theta.cos()], dim=1)
    beam = torch.zeros_like(fibre)
    beam[:, 2] = 1
    intensity_db = -14.2 + 14.2 * theta.sin().pow(6) - 7.1 * theta.cos().pow(6)
    paper = anisotropy.anisotropy_factor(fibre, beam, 21.3, "yociss_fei_2021")
    torch.testing.assert_close(paper, 10 ** (intensity_db / 20), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        paper[[0, -1]], torch.tensor([10 ** (-21.3 / 20), 1.0], dtype=torch.float64, device=device)
    )
    torch.testing.assert_close(
        anisotropy.anisotropy_factor(-fibre, -beam, 21.3, "yociss_fei_2021"), paper
    )
    torch.testing.assert_close(
        anisotropy.anisotropy_factor(fibre, beam, 10.65, "yociss_fei_2021"), paper.sqrt()
    )
    assert torch.equal(
        anisotropy.anisotropy_factor(fibre, beam, 0.0, "yociss_fei_2021"), torch.ones_like(theta)
    )
    old = 10 ** (-(8.0 / 20) * (fibre * beam).sum(1).square())
    assert torch.equal(anisotropy.anisotropy_factor(fibre, beam, 8.0), old)
    select = torch.tensor([True, False, True, False, True], device=device)
    mixed = anisotropy.anisotropy_factor(fibre, beam, 21.3, select)
    torch.testing.assert_close(
        mixed, torch.where(select, paper, anisotropy.anisotropy_factor(fibre, beam, 21.3))
    )


@pytest.mark.parametrize("device", devices())
def test_paper_invalid_fibres_are_unavailable_and_factors_are_unity(device):
    fibre = torch.tensor(
        [[0.0, 0.0, 0.0], [float("nan"), 0.0, 1.0], [float("inf"), 0.0, 0.0]],
        dtype=torch.float64,
        device=device,
    )
    beam = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64, device=device).expand(3, -1)
    assert torch.equal(
        anisotropy.anisotropy_factor(fibre, beam, 21.3, "yociss_fei_2021"),
        torch.ones(3, dtype=torch.float64, device=device),
    )
    cells = torch.tensor([[0, 1, 2, 3]], device=device)
    vertices = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
        device=device,
    )
    gradient = torch.tensor(
        [[[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float64,
        device=device,
    )
    moved = anisotropy.transport_fibre(vertices, cells, gradient, fibre[1:2])
    assert torch.equal(moved, torch.zeros_like(moved))


def test_paper_model_does_not_change_seeded_scatterer_cloud_and_records_invalid_fibres():
    positions, cells, labels, faces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    parts.fibre_reference = torch.ones(len(cells), 3, dtype=torch.float64)
    parts.reference_gradient = torch.tensor(reference_gradient(positions, cells))
    original = TissueScatterers.sample(parts, roles, materials.roles, positions, 0.02, 17, "cpu")
    paper_roles = {
        name: dataclasses.replace(role, backscatter_anisotropy_model="yociss_fei_2021")
        for name, role in materials.roles.items()
    }
    paper = TissueScatterers.sample(parts, roles, paper_roles, positions, 0.02, 17, "cpu")
    for field in ("vertex_ids", "barycentric", "amplitude", "element", "aniso_index", "aniso_db"):
        assert torch.equal(getattr(original, field), getattr(paper, field))
    assert paper.aniso_paper.all() and not original.aniso_paper.any()
    parts.fibre_reference[:] = float("nan")
    invalid = TissueScatterers.sample(parts, roles, paper_roles, positions, 0.02, 17, "cpu")
    assert invalid.aniso_index is None
    assert invalid.anisotropy_unavailable == len(original.aniso_index)


@pytest.mark.parametrize("device", devices())
def test_paper_law_reaches_existing_rf_envelope_pipeline(device):
    paper, protocol = slab_scene(
        device, fibre_axis=2, anisotropy_db=21.3, anisotropy_model="yociss_fei_2021"
    )
    isotropic, _ = slab_scene(
        device, fibre_axis=2, anisotropy_db=0.0, anisotropy_model="yociss_fei_2021"
    )
    assert slab_mean(paper, protocol) < 0.2 * slab_mean(isotropic, protocol)
    meta = paper.metadata()["scatterers"]["anisotropy"]
    assert meta["laws"]["roles"]["myocardium"]["model"] == "yociss_fei_2021"
    assert meta["laws"]["yociss_fei_2021"]["coefficients_db"] == [-14.2, 14.2, -7.1]
    assert meta["unavailable_scatterers"] == 0


def test_tissue_draw_of_a_mesh_without_tetrahedra_keeps_every_other_source():
    positions, cells, labels, faces = us_mesh()
    roles, materials = roles_and_materials()
    full = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    keep = np.ones(len(cells), bool)
    keep[np.arange(0, len(cells), 7)] = False
    kept = us_parts(positions, cells[keep], labels[keep], faces, roles.wall_bands_m())
    args = (roles, materials.roles, positions, 0.02, 5, "cpu")
    whole = TissueScatterers.sample(full, *args)
    partial = TissueScatterers.sample(kept, *args, source=(full, torch.as_tensor(keep)))
    stays = torch.as_tensor(keep)[whole.element]
    assert partial.count == int(stays.sum())
    assert torch.equal(partial.amplitude, whole.amplitude[stays])
    assert torch.equal(partial.barycentric, whole.barycentric[stays])
    assert torch.equal(partial.vertex_ids, whole.vertex_ids[stays])
    renumber = torch.cumsum(torch.as_tensor(keep), 0) - 1
    assert torch.equal(partial.element, renumber[whole.element[stays]])


def test_surface_draw_silences_samples_on_the_opening_and_keeps_the_stream():
    from cardioforger.anatomy.native_exclusion import OPENING_KEYS

    positions, cells, labels, faces = us_mesh()
    roles, materials = roles_and_materials()
    settings = USSurfaces(enabled=True, density_per_mm2=0.2, lobe_power=2.0, interface_gain=5.0)

    def draw(parts):
        return surfaces.SurfaceScatterers.sample(
            parts, materials.roles, positions, settings, seed=4, device="cpu"
        )

    plain = draw(us_parts(positions, cells, labels, faces, roles.wall_bands_m()))
    assert not any("silenced_native_opening_samples" in v for v in plain.summary.values())
    parts = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    opening = torch.as_tensor(faces[131][:6], dtype=torch.int64)
    parts.derived[OPENING_KEYS] = surfaces._keys(opening, parts.node_count)
    silenced = draw(parts)
    assert torch.equal(silenced.vertex_ids, plain.vertex_ids)  # the random stream is the same
    assert torch.equal(silenced.barycentric, plain.barycentric)
    off = silenced.weight == 0
    assert int(off.sum()) > 0 and int((plain.weight == 0).sum()) == 0
    assert silenced.summary["endocardium:LV"]["silenced_native_opening_samples"] == int(off.sum())
    assert torch.equal(silenced.weight[~off], plain.weight[~off])
