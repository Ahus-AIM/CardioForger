"""Parametric aortic root: profile law, watertight stitching, motion, storage."""

import numpy as np
import pytest

from cardioforger.flow.parametric_root import (
    RootParameters,
    _flip_for_angle,
    _min_angles,
    build_root,
    is_root_file,
    load_root,
    profile_radius,
    save_root,
)
from tests.test_connected_flow_geometry import synthetic_connected_replay


def test_profile_hits_annulus_sinus_and_stj():
    p = RootParameters(annulus_mm=23, sinus_mm=32, stj_mm=28, scale=1.11, cusp_height_mm=18.0)
    ra, rs, rstj = p.radii()
    h = p.cusp_height_mm / 1e3
    assert (2e3 * ra, 2e3 * rs, 2e3 * rstj) == pytest.approx((25.53, 35.52, 31.08))
    lobes = np.radians([90.0, 210.0, 330.0])
    commissures = np.radians(p.commissure_deg)
    assert profile_radius(p, lobes, h / 2) == pytest.approx(np.full(3, rs))
    assert profile_radius(p, commissures, h / 2) == pytest.approx(np.full(3, (ra + rstj) / 2))
    assert profile_radius(p, lobes, 0.0) == pytest.approx(np.full(3, ra))
    assert profile_radius(p, lobes, 3 * h) == pytest.approx(np.full(3, rstj))
    theta = np.linspace(0, 2 * np.pi, 361)
    assert np.all(profile_radius(p, theta, h / 2) >= (ra + rstj) / 2 - 1e-12)


def _synthetic(tmp_path):
    replay = synthetic_connected_replay()
    np.savez(tmp_path / "case.npz", parameters=np.zeros((1, 11)))
    times = replay.times_s
    # The root grows out of the LV cube's bottom cap (group 2): local z = -world z.
    centres = np.tile([0.5, 0.5, 0.0], (len(times), 1))
    bases = np.tile(np.diag([1.0, -1.0, -1.0]), (len(times), 1, 1))
    p = RootParameters(
        annulus_mm=700,
        sinus_mm=1000,
        stj_mm=800,
        scale=1.0,
        cusp_height_mm=600,
        ascending_diameters=0.5,
        z_cut_mm=-100,
        edge_mm=150,
        blend_top_mm=300,
        ear_passes=0,
    )
    return replay, (centres, bases), p


def test_build_root_is_closed_and_moves_with_the_tissue(tmp_path):
    replay, frames, p = _synthetic(tmp_path)
    out, report, layout = build_root(replay, frames, p, case_path=tmp_path / "case.npz")
    assert report["removed_root_faces"] == 2
    assert report["stitch_loop_nodes"] == 4
    out.validation_report()  # closed, genus 0, consistent connected identities
    assert (out.boundary_group_ids == 2).sum() == report["cap_faces"]
    before = replay.volume_ledger(0.5)["connected_volume_m3"]
    assert out.volume_ledger(0.5)["connected_volume_m3"] > before + 0.3
    count0 = layout["count0"]
    new = np.any(out.boundary_triangles >= count0, axis=1)
    # A 4-node square loop is far coarser than the rings; the real loop is audited at >= 15 deg.
    assert _min_angles(out.source_positions_m, out.boundary_triangles[new]).min() > 10
    # Saved velocities are the time derivative of the saved positions.
    epsilon = 1e-6
    for time in (0.25, 0.75):
        plus = out.interpolate_source_motion(time + epsilon)[0]
        minus = out.interpolate_source_motion(time - epsilon)[0]
        np.testing.assert_allclose(
            (plus - minus) / (2 * epsilon), out.interpolate_source_motion(time)[1], atol=2e-3
        )
    # Parametric rings are rigid in the (static) annular frame; tissue nodes are unchanged.
    top = layout["ring_ids"][-1]
    np.testing.assert_allclose(out.source_velocities_m_s[:, top], 0, atol=1e-12)
    np.testing.assert_array_equal(out.source_positions_m[:, :count0], replay.source_positions_m)


def test_root_file_roundtrip(tmp_path):
    _, _, p = _synthetic(tmp_path)
    p = RootParameters(**{**p.__dict__, "reduction": np.full((3, 8), 1e-3)})
    save_root(tmp_path / "root.npz", p, {"new_faces": 1}, {"scope": "test"})
    assert is_root_file(tmp_path / "root.npz")
    loaded, record, mitral = load_root(tmp_path / "root.npz")
    assert mitral is None
    assert loaded.commissure_deg == p.commissure_deg
    np.testing.assert_array_equal(loaded.reduction, p.reduction)
    assert record["provenance"] == {"scope": "test"}
    with pytest.raises(FileExistsError):
        save_root(tmp_path / "root.npz", p, {}, {})


def test_edge_flip_raises_the_worst_angle():
    points = np.array([[0, 0, 0], [4, 0, 0], [2, 0.3, 0], [2, -3, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    flipped, flips = _flip_for_angle(faces, points[None])
    assert flips == 1
    assert _min_angles(points[None], flipped).min() > _min_angles(points[None], faces).min()
    assert {tuple(sorted(f)) for f in flipped.tolist()} == {(0, 2, 3), (1, 2, 3)}
