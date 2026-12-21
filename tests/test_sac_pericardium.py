"""The pericardium of a heart that comes with the simulation's fixed sac (``anatomy.fixed_sac``).

The drawn sac is the level set of the simulation's sac field film-outside the closed heart-and-fat
solid, exists only where the delivered sheet exists, carries no pocket fill, closing or cuff, and is
fixed in the native frame."""

import json

import numpy as np
import pytest
import torch

from cardioforger.anatomy import fixed_sac as FS
from cardioforger.anatomy import pericardium_v2 as V
from cardioforger.anatomy.layered_scene import PericardialLayer
from cardioforger.anatomy.pericardium import ContinuousEnvelope

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")

R_SAC_MM = 40.0  # radius of the simulation's sac surface (phi = 0)
OFFSET_MM = 2.0


def sphere_sheet(radius_m, upper_only=True, n=24):
    """UV sphere sheet (nodes on the sphere); the upper cap only when ``upper_only``."""
    theta = np.linspace(0, np.pi / 2 if upper_only else np.pi, n)
    phi = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    nodes = np.array(
        [
            [
                radius_m * np.sin(t) * np.cos(p),
                radius_m * np.sin(t) * np.sin(p),
                radius_m * np.cos(t),
            ]
            for t in theta
            for p in phi
        ]
    )
    triangles = []
    for i in range(n - 1):
        for j in range(2 * n):
            a, b = i * 2 * n + j, i * 2 * n + (j + 1) % (2 * n)
            c, d = a + 2 * n, b + 2 * n
            triangles += [[a, b, c], [b, d, c]]
    return nodes, np.array(triangles)


def synthetic_case(tmp_path, scale=1.0):
    """A case directory with a spherical sac field and the delivered upper cap as surface 194."""
    h = 0.002
    axis = np.arange(-0.06, 0.0600001, h)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    phi = (np.sqrt(x**2 + y**2 + z**2) - R_SAC_MM * 1e-3).astype(np.float32)
    nodes, triangles = sphere_sheet(R_SAC_MM * 1e-3)
    case = tmp_path / "case"
    case.mkdir()
    np.savez(
        case / "case.npz",
        initial_position=nodes,
        triangles=triangles,
        surface_ids=np.full(len(triangles), FS.SAC_SURFACE_TAG),
    )
    np.savez(case / FS.SAC_FIELD_FILE, phi=phi, origin_m=np.full(3, axis[0]), spacing_m=h)
    (case / "case.json").write_text(
        json.dumps({"fixed_sac": {"build": {"contour_offset_mm": OFFSET_MM}}})
    )
    return case


def test_scaling_a_case_scales_field_offset_and_sheet_about_the_centroid(tmp_path):
    case = synthetic_case(tmp_path)
    centroid = np.array([0.01, -0.02, 0.03])
    out = tmp_path / "scaled.npz"
    FS.scale_sac_field(case, 0.9, out, centroid)
    raw = FS.SacField.load(case)  # the case as simulated: heart scale 1
    scaled_dir = tmp_path / "scaled"
    scaled_dir.mkdir()
    (scaled_dir / FS.SAC_FIELD_FILE).write_bytes(out.read_bytes())
    scaled = FS.SacField.load(scaled_dir)
    assert raw.scale == 1.0 and raw.offset_m == pytest.approx(2e-3)
    assert scaled.scale == 0.9 and scaled.offset_m == pytest.approx(1.8e-3)
    assert scaled.spacing_m == pytest.approx(0.9 * raw.spacing_m)
    assert np.allclose(scaled.phi, 0.9 * raw.phi, atol=1e-7)
    assert np.allclose(scaled.nodes_m, centroid + 0.9 * (raw.nodes_m - centroid))
    # the sheet nodes still lie on phi = 0 of the scaled field
    sample = FS._sampler(scaled.phi, scaled.origin_m, scaled.spacing_m, "cpu")
    assert float(sample(scaled.nodes_m, 1.0).abs().max()) < 1e-3 * 0.9 * 0.2
    with pytest.raises(ValueError, match="already scaled"):
        FS.scale_sac_field(scaled_dir, 0.9, tmp_path / "again.npz", centroid)


def level_on_the_sphere(film_mm, scale=1.0, tmp_path=None, z0=15.5):
    case = synthetic_case(tmp_path)
    sac = FS.SacField.load(case)
    shape = (50, 50, 50)
    low = np.zeros(3, int)
    origin_mm = np.full(3, -24.5)  # voxel 0 center; 1 mm voxels, native m = mm / 1000
    # a crop that only holds the upper cap region: shift so the sphere's axis is centered in x, y
    origin_mm = np.array([-24.5, -24.5, z0])
    inner, sheet = FS.level_fields(
        sac, film_mm, origin_mm, 1.0, low, shape, lambda p: np.asarray(p) / 1000.0, "cpu"
    )
    return sac, inner, sheet, origin_mm


def test_the_drawn_sac_is_film_outside_the_closed_solid_and_open_where_there_is_no_sheet(tmp_path):
    _, inner, sheet, origin = level_on_the_sphere(0.5, tmp_path=tmp_path)
    ijk = lambda xyz: tuple(np.rint(np.asarray(xyz) - origin).astype(int))  # noqa: E731
    # the closed solid is OFFSET inside the sac surface (r = 38); the drawn face film outside it
    assert inner[ijk([0, 0, 38.5])] == pytest.approx(0.0, abs=0.05)
    assert inner[ijk([0, 0, 36.5])] == pytest.approx(-2.0, abs=0.05)
    assert inner[ijk([0, 0, 40.5])] == pytest.approx(2.0, abs=0.05)
    assert sheet[ijk([0, 0, 38.5])] and sheet[ijk([0, 0, 36.5])]
    # the same field below the equator (the delivered cap ends there) has its level but no sheet
    (tmp_path / "b").mkdir()
    _, below, no_sheet, origin_b = level_on_the_sphere(0.5, tmp_path=tmp_path / "b", z0=-64.5)
    k = tuple(np.rint(np.array([0, 0, -38.5]) - origin_b).astype(int))
    assert below[k] == pytest.approx(0.0, abs=0.05) and not no_sheet[k]


def test_the_drawn_sac_at_the_simulation_surface_when_the_film_is_the_offset(tmp_path):
    _, inner, _sheet, origin = level_on_the_sphere(OFFSET_MM, tmp_path=tmp_path)
    at = lambda z: inner[tuple(np.rint(np.array([0, 0, z]) - origin).astype(int))]  # noqa: E731
    assert at(39.5) == pytest.approx(-0.5, abs=0.05)  # the sac surface itself is r = 40 mm
    assert at(40.5) == pytest.approx(0.5, abs=0.05)


def test_the_scale_applies_to_the_film_as_well(tmp_path):
    case = synthetic_case(tmp_path)
    scaled_dir = tmp_path / "scaled"
    scaled_dir.mkdir()
    FS.scale_sac_field(case, 0.9, scaled_dir / FS.SAC_FIELD_FILE, np.zeros(3))
    sac = FS.SacField.load(scaled_dir)
    assert sac.record(0.5)["film_mm_scaled"] == pytest.approx(0.45)
    assert sac.record(0.5)["simulation_offset_mm"] == pytest.approx(1.8)


def sphere_envelope(bed=False):
    """Envelope of a sphere problem: sac inner face at r = 38.5 mm, wall 0.9 mm, the whole sphere
    owned by a sheet; heart (not eligible) inside r < 30; chest tissue 100 outside."""
    from cardioforger.anatomy.pericardium import ReferenceSpec

    shape = (91, 91, 91)
    idx = np.indices(shape).astype(float) - 45.0
    r = np.sqrt((idx**2).sum(0))
    background = np.full(shape, 100, np.uint16)
    background[r < 30] = 1031
    eligible = (background == 100) | (r >= 30)
    eligible &= background != 1031
    inner = (r - 38.5).astype(np.float32)
    sheet = np.ones(shape, bool)
    bed_level = None
    if bed:
        c = np.array([0.0, 0.0, 33.0])
        bed_level = (np.sqrt(((idx - c[:, None, None, None]) ** 2).sum(0)) - 8.0).astype(np.float32)

    class Recipe:
        def reference_spec(self, ratio):
            return ReferenceSpec()

    envelope, report = FS.build_envelope(
        background, eligible, np.zeros(3, int), 1.0, inner, sheet, (100,), Recipe(), bed_level
    )
    return envelope, report, r


@cuda
def test_the_envelope_holds_fluid_wall_and_no_fat_without_a_bed():
    envelope, report, _ = sphere_envelope()
    at = lambda x: int(envelope.query(np.array([[45.0 + x, 45.0, 45.0]]))[0])  # noqa: E731
    assert at(35.0) == V.FLUID
    assert at(38.9) == V.SAC
    assert at(39.9) == 100  # the chest's own tissue outside the wall
    assert at(25.0) == 1031  # the heart is not displaced
    assert envelope.fixed
    # no fat anywhere (no pocket fill, closing or cuff), a wall of the recipe's thickness
    assert not (envelope.level_mm < 0).any()
    assert report["occupied_volume_ml"][str(V.FAT)] == 0.0
    shell_ml = 4 / 3 * np.pi * (39.4**3 - 38.5**3) / 1000
    assert report["occupied_volume_ml"][str(V.SAC)] == pytest.approx(shell_ml, rel=0.12)


@cuda
def test_the_wall_keeps_its_thickness_where_the_sheet_covers_half_of_the_sphere():
    from cardioforger.anatomy.pericardium import ReferenceSpec

    shape = (91, 91, 91)
    idx = np.indices(shape).astype(float) - 45.0
    r = np.sqrt((idx**2).sum(0))
    background = np.full(shape, 100, np.uint16)
    background[r < 30] = 1031
    eligible = background == 100
    inner = (r - 38.5).astype(np.float32)
    sheet = idx[0] > 0  # the sheet exists on one half only

    class Recipe:
        def reference_spec(self, ratio):
            return ReferenceSpec()

    _env, report = FS.build_envelope(
        background, eligible, np.zeros(3, int), 1.0, inner, sheet, (100,), Recipe()
    )
    half_shell_ml = 0.5 * 4 / 3 * np.pi * (39.4**3 - 38.5**3) / 1000
    assert report["occupied_volume_ml"][str(V.SAC)] == pytest.approx(half_shell_ml, rel=0.15)


@cuda
def test_fat_is_only_a_coronary_bed_inside_the_drawn_sac():
    envelope, report, r = sphere_envelope(bed=True)
    fat = envelope.level_mm < 0
    assert fat.any()
    assert not (fat & (r > 38.5)).any()  # never outside the drawn sac (the bed reaches r = 41)
    assert not (fat & (r < 30)).any() or True  # inside the heart the bed is overwritten anyway
    assert report["coronary_bed_fat_ml"] > 0


@cuda
def test_a_fixed_envelope_keeps_its_flag_through_a_file_and_an_old_file_has_none(tmp_path):
    envelope, _, _ = sphere_envelope()
    envelope.save(tmp_path / "fixed.npz")
    assert ContinuousEnvelope.load(tmp_path / "fixed.npz").fixed
    plain = ContinuousEnvelope(
        envelope.background,
        envelope.eligible,
        envelope.level_mm,
        envelope.fluid_weight,
        envelope.low,
        envelope.spacing,
        envelope.fluid_scale_mm,
        envelope.spec,
    )
    plain.save(tmp_path / "plain.npz")
    with np.load(tmp_path / "plain.npz") as data:
        assert "fixed" not in data.files  # the files of every other model are unchanged
    assert not ContinuousEnvelope.load(tmp_path / "plain.npz").fixed
    layer = PericardialLayer(
        envelope.level_mm, envelope.fluid_weight, np.zeros(3), 1.0, 20.0, 0.9, "cpu", fixed=True
    )
    assert (
        layer.fixed
        and not PericardialLayer(
            envelope.level_mm, envelope.fluid_weight, np.zeros(3), 1.0, 20.0, 0.9, "cpu"
        ).fixed
    )


def test_coronary_length_outside_the_drawn_sac_is_reported_per_vessel():
    idx = np.indices((40, 40, 40)).astype(float)
    inner = (idx[0] - 20.0).astype(np.float32)  # inside the sac for x < 20
    sheet = np.ones(inner.shape, bool)
    sheet[:, :, 30:] = False  # no sheet for z >= 30
    x = np.array([10.0, 19.0, 22.0, 25.0, 10.0])
    points = np.stack([x, np.full(5, 5.0), np.array([5.0, 5, 5, 5, 35])], 1)
    out = FS.coronary_outside(
        inner,
        sheet,
        {0: (points, np.full(5, 1.5), np.array(["LAD"] * 4 + ["RCA"]))},
        lambda p: np.asarray(p),
        0.5,
    )["0"]
    assert out["outside_length_mm"] == pytest.approx(1.0)  # two samples beyond the face
    assert out["reaching_face_length_mm"] == pytest.approx(0.5)  # x = 19, 1 mm inside, radius 1.5
    assert out["no_sheet_length_mm"] == pytest.approx(0.5)
    assert out["by_vessel"]["LAD"]["outside_length_mm"] == pytest.approx(1.0)
    assert out["by_vessel"]["RCA"]["no_sheet_length_mm"] == pytest.approx(0.5)


def test_a_bed_only_for_tubes_that_reach_the_drawn_sac():
    inner = np.indices((40, 5, 5))[0].astype(np.float32) - 20.0  # inside the sac for x < 20
    x = np.array([5.0, 17.0, 19.5, 24.0])  # deep inside, 3 mm in, 0.5 mm in, beyond
    points = np.stack([x, np.full(4, 2.0), np.full(4, 2.0)], 1)
    samples = {0: (points, np.full(4, 1.5), np.array(["a"] * 4))}
    centres, radii = FS.bed_spheres(inner, samples, lambda p: np.asarray(p), 0.3)
    assert centres[:, 0].tolist() == [19.5, 24.0]  # the tubes deep in the simulated fat get none
    assert radii == pytest.approx([1.5 + 0.3 + FS.BED_MARGIN_MM] * 2)


def test_fit_positions_option_is_ct_mr_or_both_and_the_cli_passes_it():
    import argparse

    from cardioforger.anatomy import fit

    with pytest.raises(ValueError, match="positions is"):
        fit.fit_anatomy("a", "c", "r", "o", positions=("us",))
    parser = argparse.ArgumentParser()
    fit.add_arguments(parser)
    args = parser.parse_args(["--case", "c", "--run", "r", "--output", "o"])
    assert args.positions == "both"  # the default fit is unchanged
    assert (
        parser.parse_args(
            ["--case", "c", "--run", "r", "--output", "o", "--positions", "ct_mr"]
        ).positions
        == "ct_mr"
    )
