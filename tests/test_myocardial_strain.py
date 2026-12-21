"""Myocardial strain extraction: known synthetic deformations and AHA segmentation sanity."""

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import Delaunay, cKDTree

from cardioforger.diagnostics import myocardial_strain as ms

FIXTURE_RUN = Path(
    os.environ.get(
        "CARDIAC_STRAIN_FIXTURE_RUN",
        "/nonexistent/external-fixture",
    )
)


@pytest.fixture(scope="module")
def block():
    rng = np.random.default_rng(3)
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    x = np.vstack([corners, rng.uniform(-1, 1, (300, 3))]) * 0.02
    cells = Delaunay(x).simplices
    edges = ms.tetra_edges(x, cells)
    keep = np.abs(np.linalg.det(edges)) > 1e-12
    cells = cells[keep]
    return x, cells, np.linalg.inv(ms.tetra_edges(x, cells))


def cylindrical(x, cells):
    c = x[cells].mean(1)
    radial = c * [1, 1, 0]
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    longitudinal = np.tile([0.0, 0.0, 1.0], (len(c), 1))
    circumferential = np.cross(longitudinal, radial)
    return np.stack([longitudinal, circumferential, radial], axis=1)


def rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def tensor(block, mapped, directions=None):
    x, cells, inverse = block
    e = ms.green_lagrange(inverse, mapped, cells)
    return ms.directional_components(e, cylindrical(x, cells) if directions is None else directions)


def test_tensor_axial_stretch(block):
    x = block[0]
    lam = 1.1
    ll, c, r = tensor(block, x * [1, 1, lam])
    np.testing.assert_allclose(ll, (lam**2 - 1) / 2, atol=1e-12)
    np.testing.assert_allclose(c, 0, atol=1e-12)
    np.testing.assert_allclose(r, 0, atol=1e-12)


def test_tensor_uniform_circumferential_contraction(block):
    x = block[0]
    alpha = 0.85
    ll, c, r = tensor(block, x * [alpha, alpha, 1])
    np.testing.assert_allclose(c, (alpha**2 - 1) / 2, atol=1e-12)
    np.testing.assert_allclose(r, (alpha**2 - 1) / 2, atol=1e-12)  # isotropic in-plane scaling
    np.testing.assert_allclose(ll, 0, atol=1e-12)


def test_tensor_wall_thickening(block):
    x, cells, _ = block
    beta = 1.4
    directions = np.tile(np.array([[0, 0, 1.0], [0, 1.0, 0], [1.0, 0, 0]]), (len(cells), 1, 1))
    ll, c, r = tensor(block, x * [beta, 1, 1], directions)
    np.testing.assert_allclose(r, (beta**2 - 1) / 2, atol=1e-12)
    np.testing.assert_allclose(ll, 0, atol=1e-12)
    np.testing.assert_allclose(c, 0, atol=1e-12)


def test_tensor_rigid_rotation_is_zero(block):
    x = block[0]
    mapped = x @ rotation([1, 2, 3], 0.7).T + [0.01, -0.02, 0.03]
    np.testing.assert_allclose(tensor(block, mapped), 0, atol=1e-12)


def material(block, points):
    x, cells, _ = block
    ids, weights = ms._locate(points, x, cells, cKDTree(x[cells].mean(1)))
    assert np.all(ids >= 0)
    np.testing.assert_allclose(ms.embed_points(x, cells[ids], weights), points, atol=1e-12)
    return cells[ids], weights


def length_strain(block, ids, weights, pairs, mapped):
    x = block[0]
    reference = ms.segment_lengths(ms.embed_points(x, ids, weights), pairs)
    current = ms.segment_lengths(ms.embed_points(mapped, ids, weights), pairs)
    return ms.pooled_length_strain(current, reference, np.zeros(len(pairs), int), 1)[0]


@pytest.fixture(scope="module")
def lines(block):
    angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.c_[0.012 * np.cos(angle), 0.012 * np.sin(angle), np.full(24, 0.004)]
    meridian = np.c_[np.full(9, 0.008), np.zeros(9), np.linspace(-0.015, 0.015, 9)]
    chord = np.array([[0.004, 0.003, -0.002], [0.016, 0.003, -0.002]])  # along x (radial)
    points = np.vstack([ring, meridian, chord])
    ids, weights = material(block, points)
    pairs = {
        "circumferential": np.c_[np.arange(24), np.roll(np.arange(24), -1)],
        "longitudinal": np.c_[np.arange(24, 32), np.arange(25, 33)],
        "radial": np.array([[33, 34]]),
    }
    return ids, weights, pairs


@pytest.mark.parametrize(
    "scale, expected",
    [
        ([1, 1, 1.1], {"longitudinal": 0.1, "circumferential": 0.0, "radial": 0.0}),
        ([0.85, 0.85, 1], {"longitudinal": 0.0, "circumferential": -0.15, "radial": -0.15}),
        ([1.4, 1, 1], {"longitudinal": 0.0, "radial": 0.4}),
    ],
    ids=["axial-stretch", "circumferential-contraction", "wall-thickening"],
)
def test_length_strain_known_answers(block, lines, scale, expected):
    ids, weights, pairs = lines
    mapped = block[0] * scale
    for component, value in expected.items():
        assert length_strain(block, ids, weights, pairs[component], mapped) == pytest.approx(
            value, abs=1e-12
        )


def test_length_strain_rigid_rotation_is_zero(block, lines):
    ids, weights, pairs = lines
    mapped = block[0] @ rotation([0.3, -1, 0.5], 1.1).T + [0.05, 0.0, -0.01]
    for component in pairs:
        assert length_strain(block, ids, weights, pairs[component], mapped) == pytest.approx(
            0, abs=1e-12
        )


def test_pooled_global_differs_from_segment_mean():
    reference = np.array([1.0, 3.0])
    current = np.array([0.8, 3.0])  # -20 % on a short segment, 0 on a long one
    per = ms.pooled_length_strain(current, reference, np.array([0, 1]), 2)
    pooled = ms.pooled_length_strain(current, reference, np.zeros(2, int), 1)[0]
    np.testing.assert_allclose(per, [-0.2, 0.0])
    assert pooled == pytest.approx(-0.05)
    assert per.mean() == pytest.approx(-0.1)


def test_aha_segment_layout():
    phi = np.array([90, 30, -30, -90, -150, 150])
    np.testing.assert_array_equal(ms.aha_segment(np.full(6, 0.1), phi), [1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(ms.aha_segment(np.full(6, 0.5), phi), np.arange(7, 13))
    np.testing.assert_array_equal(
        ms.aha_segment(np.full(4, 0.8), [90, 0, -90, 180]), [13, 14, 15, 16]
    )
    assert ms.aha_segment(1.02, 0.0) == 17
    assert ms.aha_segment(-0.05, 90.0) == 1  # above the base plane counts as basal
    assert ms.aha_segment(0.1, 270.0) == 4  # angles wrap


# ------------------------------------------------------------------------------ real record
@pytest.fixture(scope="module")
def healthy():
    if not (FIXTURE_RUN / "beat-manifest.json").is_file():
        pytest.skip(f"external strain fixture missing: {FIXTURE_RUN}")
    from cardioforger.core.beat_record import BeatRecord

    record = BeatRecord.open(FIXTURE_RUN)
    mesh = ms.load_case_mesh(record.provenance["provenance"]["case_npz"])
    ed, events, _, _ = ms.cardiac_events(record)
    reference = np.asarray(record._arrays(ed, ["position"])["position"], float)
    return record, ms.LVModel(mesh, reference, levels=16, angles=36), reference, events
