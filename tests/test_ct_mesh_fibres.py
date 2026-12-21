"""Rule-based fiber frames on analytic confocal-spheroid shells (no external data)."""

import numpy as np
import pytest
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

from cardioforger.components.ct_mesh import fibres as F
from cardioforger.components.ct_mesh import fibres_validation as V

PARAMS = F.FibreParameters()


@pytest.fixture(scope="module")
def phantom():
    return V.spheroid_phantom(1200, 5)


@pytest.fixture(scope="module")
def solved(phantom):
    return F.generate_fibres(*phantom, PARAMS)


def _assert_valid(basis):
    quality = F.basis_quality(basis)
    assert quality["max_orthonormality_error"] < 1e-10
    assert quality["n_left_handed"] == 0
    assert quality["n_nonfinite"] == 0


def test_phantom_is_a_closed_two_surface_shell(phantom):
    nodes, cells, labels, _, ids = phantom
    assert set(np.unique(labels)) == {31, 34}
    assert set(np.unique(ids)) == {131, 160}
    vol = np.abs(np.linalg.det(nodes[cells[:, 1:]] - nodes[cells[:, :1]])) / 6
    assert vol.min() > 0


def test_basis_is_orthonormal_right_handed_and_finite(solved):
    _assert_valid(solved.basis)


def test_helix_and_sheet_angles_match_the_exact_spheroid_solution(phantom, solved):
    errors = V.analytic_frame_errors(*phantom[:3], solved.basis, PARAMS)
    assert errors["n_elements"] > 20000
    # helix: exact 60 -> -60 degrees on the harmonic depth of confocal spheroids
    assert errors["helix_error_deg"]["median"] < 1.5
    assert errors["helix_error_deg"]["p95"] < 6.0
    assert errors["helix_error_deg"]["p99"] < 15.0
    assert errors["sheet_error_deg"]["median"] < 1.0
    assert errors["sheet_error_deg"]["p95"] < 4.0
    # the depth coordinate itself is the analytic harmonic one
    mask = phantom[2] == 31
    xi, _ = V.spheroidal(phantom[0][phantom[1][mask]].mean(axis=1))
    numeric = solved.element_fields["depth_lv"][mask]
    assert np.median(np.abs(numeric - V.analytic_depth(xi))) < 0.02


def test_default_sheet_is_transmural_and_literature_angles_are_an_option(phantom, solved):
    assert (PARAMS.beta_endo_lv, PARAMS.beta_epi_lv) == (0.0, 0.0)
    m = phantom[2] == 31
    transmural = solved.element_fields["transmural_axis_lv"][m]
    sheet = solved.basis[m][:, :, 1]
    assert np.median(np.abs((sheet * transmural).sum(1))) > 0.97
    literature = F.FibreParameters(**F.LITERATURE_SHEET_ANGLES)
    other = F.generate_fibres(*phantom, literature)
    errors = V.analytic_frame_errors(*phantom[:3], other.basis, literature)
    assert errors["sheet_error_deg"]["median"] < 1.5
    # the fiber does not depend on the sheet angle
    assert np.allclose(other.basis[:, :, 0], solved.basis[:, :, 0], atol=1e-12)
    assert np.median(np.abs((other.basis[m][:, :, 1] * transmural).sum(1))) < 0.97


def test_endocardial_and_epicardial_extremes(phantom, solved):
    labels = phantom[2]
    m = labels == 31
    depth = solved.element_fields["depth_lv"][m]
    ec, el, et, _ = F._axes(
        solved.element_fields["long_axis"][m],
        solved.element_fields["transmural_axis_lv"][m],
        np.array([0.0, 0.0, 1.0]),
    )
    fibre = solved.basis[m][:, :, 0]
    helix = np.degrees(np.arctan2((fibre * el).sum(1), (fibre * ec).sum(1)))
    helix = np.where(helix > 90, helix - 180, np.where(helix <= -90, helix + 180, helix))
    assert 50 < np.median(helix[depth < 0.1]) < 62
    assert -62 < np.median(helix[depth > 0.9]) < -50
    # fibers lie in the wall tangent plane
    assert np.median(np.abs((fibre * et).sum(1))) < 0.02


def test_deterministic(phantom, solved):
    again = F.generate_fibres(*phantom, PARAMS)
    assert np.array_equal(solved.basis, again.basis)
    assert np.array_equal(
        np.nan_to_num(solved.fields["psi_ab"]), np.nan_to_num(again.fields["psi_ab"])
    )


def test_ventricular_cell_labels_do_not_decide_the_frames(phantom, solved):
    nodes, cells, labels, triangles, ids = phantom
    swapped = labels.copy()
    side = nodes[cells].mean(axis=1)[:, 0] > 0
    swapped[(labels == 31) & side] = 30  # a different split of the wall between labels 30 and 31
    other = F.generate_fibres(nodes, cells, swapped, triangles, ids, PARAMS)
    assert np.array_equal(solved.basis, other.basis)


def test_two_cavity_wall_uses_surface_ids_and_blends_in_the_septum(phantom):
    nodes, cells, labels, triangles, ids = phantom
    # a patch of the epicardium on the +x side acts as the RV cavity surface
    centre = nodes[triangles].mean(axis=1)
    patch = (ids == 160) & (centre[:, 0] > 0.03) & (np.abs(centre[:, 2]) < 0.04)
    two = ids.copy()
    two[patch] = 130
    result = F.generate_fibres(nodes, cells, labels, triangles, two, PARAMS)
    _assert_valid(result.basis)
    assert {F.REGION_LV, F.REGION_RV} <= set(np.unique(result.region))
    lv = result.element_fields["lv_fraction"]
    vent = labels == 31
    assert np.nanmin(lv[vent]) >= 0 and np.nanmax(lv[vent]) <= 1
    assert result.element_fields["bislerp_weight_lv"][vent].min() == 0
    assert result.element_fields["bislerp_weight_lv"][vent].max() == 1
    # RV-type depth is 0 on the RV surface, LV-type depth 0 on the cavity
    on_rv = np.unique(triangles[patch])
    assert np.nanmax(np.abs(result.fields["d_rv"][on_rv])) < 1e-9
    # exchanging the two cavity ids exchanges the roles but keeps frames valid
    flipped = np.where(two == 130, 131, np.where(two == 131, 130, two))
    swapped = F.generate_fibres(nodes, cells, labels, triangles, flipped, PARAMS)
    _assert_valid(swapped.basis)
    assert np.allclose(
        np.nan_to_num(swapped.element_fields["lv_fraction"]),
        np.nan_to_num(1.0 - result.element_fields["lv_fraction"]),
        atol=1e-9,
    )


def test_missing_surfaces_raise(phantom):
    nodes, cells, labels, triangles, ids = phantom
    with pytest.raises(ValueError):
        F.generate_fibres(nodes, cells, labels, triangles, np.where(ids == 160, 999, ids), PARAMS)


def test_atrial_rule_turns_from_longitudinal_to_circumferential(phantom):
    nodes, cells, labels, triangles, ids = phantom
    _, eta = V.spheroidal(nodes[cells].mean(axis=1))
    atrial = np.where(labels == 31, 32, 36)  # right atrium wall, ring = annulus above
    atrial[(labels == 31) & (eta < -0.8)] = 38  # vein stub at the apex of the shell
    atrial_ids = np.where(ids == 131, 132, ids)
    result = F.generate_fibres(nodes, cells, atrial, triangles, atrial_ids, PARAMS)
    _assert_valid(result.basis)
    ra = result.region == F.REGION_RA
    assert ra.sum() > 10000
    depth = result.element_fields["atrial_depth"]
    fibre = result.basis[:, :, 0]
    centre = nodes[cells].mean(axis=1)
    xi_c, eta_c = V.spheroidal(centre)
    phi = np.arctan2(centre[:, 1], centre[:, 0])
    h = 1e-6
    e_eta = V.spheroidal_position(xi_c, eta_c + h, phi) - V.spheroidal_position(
        xi_c, eta_c - h, phi
    )
    e_eta /= np.linalg.norm(e_eta, axis=1, keepdims=True)
    along = np.abs((fibre * e_eta).sum(1))
    mid = ra & (eta_c > -0.6) & (eta_c < 0.2)
    assert np.median(along[mid & (depth < 0.15)]) > 0.9  # endocardium: annulus to vein
    assert np.median(along[mid & (depth > 0.85)]) < 0.3  # epicardium: circumferential


def test_atrial_mouths_come_from_vein_caps_else_an_explicit_fallback(phantom):
    nodes, cells, labels, triangles, ids = phantom
    atrial = np.where(labels == 31, 32, 36)
    atrial_ids = np.where(ids == 131, 132, ids)
    _, eta = V.spheroidal(nodes[triangles].mean(axis=1))
    caps = (atrial_ids == 132) & (eta < -0.8)
    capped = np.where(caps, 181, atrial_ids)
    result = F.generate_fibres(nodes, cells, atrial, triangles, capped, PARAMS)
    info = result.diagnostics["atria"]["ra"]
    assert info["mouths_from"] == "vein_caps" and not info["mouths_from_geometric_fallback"]
    assert info["n_mouth_nodes_from_caps"] > 0
    _assert_valid(result.basis)
    plain = F.generate_fibres(nodes, cells, atrial, triangles, atrial_ids, PARAMS)
    info = plain.diagnostics["atria"]["ra"]
    assert info["mouths_from"] == "geometric_fallback" and info["mouths_from_geometric_fallback"]


def test_atrial_fibres_stop_at_passive_vessel_wall(phantom):
    nodes, cells, labels, triangles, ids = phantom
    _, depth = V.spheroidal(nodes[cells].mean(axis=1))
    atrial = np.where(labels == 31, 32, 36)
    atrial[(labels == 31) & (depth < -0.8)] = 40
    atrial_ids = np.where(ids == 131, 132, ids)

    result = F.generate_fibres(nodes, cells, atrial, triangles, atrial_ids, PARAMS)

    info = result.diagnostics["atria"]["ra"]
    assert info["mouths_from"] == "passive_vein_attachments"
    assert info["n_mouth_nodes"] > 0
    assert not info["mouths_from_geometric_fallback"]
    _assert_valid(result.basis)


def test_bislerp_endpoints_symmetry_and_equivalence():
    rng = np.random.default_rng(3)
    a = Rotation.random(50, random_state=rng).as_matrix()
    b = Rotation.random(50, random_state=rng).as_matrix()
    for w, target in ((0.0, a), (1.0, b)):
        out = F.bislerp(a, b, np.full(50, w))
        _assert_valid(out)
        # equal to the target up to the orthotropic sign flips (fiber axis sign etc.)
        assert np.allclose(V.frame_angle(out, target), 0, atol=1e-6)
    # a turn about one axis halves
    rz = lambda t: np.array(  # noqa: E731
        [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]
    )
    mid = F.bislerp(rz(0.0)[None], rz(np.radians(60))[None], np.array([0.5]))
    assert np.allclose(mid[0], rz(np.radians(30)), atol=1e-12)
    # equivalent representation of b (flipped fiber and normal) gives the same interpolant
    flip = np.diag([-1.0, 1.0, -1.0])
    mid2 = F.bislerp(rz(0.0)[None], (rz(np.radians(60)) @ flip)[None], np.array([0.5]))
    assert np.allclose(mid2[0], rz(np.radians(30)), atol=1e-12)


def test_ring_and_root_frames_follow_the_tube_axis():
    # hollow cylinder along x: root wall (label 40) with circumferential, axial, radial columns
    rng = np.random.default_rng(1)
    z = np.linspace(0, 0.03, 7)
    pts = []
    for radius in (0.010, 0.012, 0.014):
        for xz in z:
            ang = np.linspace(0, 2 * np.pi, 24, endpoint=False) + 0.3 * xz * 50
            pts.append(
                np.stack([np.full_like(ang, xz), radius * np.cos(ang), radius * np.sin(ang)], 1)
            )
    pts = np.concatenate(pts) + rng.normal(0, 1e-6, (3 * 7 * 24, 3))
    cells = Delaunay(pts).simplices
    centre = pts[cells].mean(1)
    radius = np.hypot(centre[:, 1], centre[:, 2])
    keep = (radius > 0.0105) & (radius < 0.0135)
    cells = cells[keep]
    labels = np.full(len(cells), 40)
    params = F.FibreParameters()
    basis, region, _ = F.isotropic_frames(pts, cells, labels, params)
    _assert_valid(basis)
    assert np.all(region == F.REGION_ROOT)
    c = pts[cells].mean(1)
    radial = c[:, 1:] / np.linalg.norm(c[:, 1:], axis=1, keepdims=True)
    assert np.median(np.abs(basis[:, 0, 1])) > 0.95  # sheet column is axial (along x)
    assert np.median(np.abs(basis[:, 0, 0])) < 0.1  # fiber column circumferential, no x component
    assert np.median(np.abs((basis[:, 1:, 2] * radial).sum(1))) > 0.95


def test_laplace_matches_a_linear_field_on_a_cube():
    # two opposite faces held at 0 and 1: the P1 solution is exactly linear (Kuhn tetrahedra)
    n = 5
    g = np.linspace(0, 1, n + 1)
    nodes = np.array([[x, y, z] for x in g for y in g for z in g])
    index = np.arange(len(nodes)).reshape(n + 1, n + 1, n + 1)
    cells = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
                    corner = np.array([i, j, k])
                    path = [corner.copy()]
                    for axis in order:
                        corner = corner.copy()
                        corner[axis] += 1
                        path.append(corner)
                    cells.append([index[tuple(c)] for c in path])
    cells = np.array(cells)
    gradient, volume = F._tet_geometry(nodes, cells)
    assert np.isclose(volume.sum(), 1.0)
    fixed = np.flatnonzero((nodes[:, 0] == 0) | (nodes[:, 0] == 1))
    lap = F._Laplace(len(nodes), cells, gradient, volume, fixed)
    u = lap.solve((nodes[fixed, 0] == 1).astype(float))
    assert np.allclose(u, nodes[:, 0], atol=1e-10)
