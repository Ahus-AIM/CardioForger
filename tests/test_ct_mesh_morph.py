"""Template morphing route: numerical building blocks (no external data)."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cardioforger.components.ct_mesh import contract, morph  # noqa: E402
from cardioforger.components.ct_mesh import morph_audit as AU  # noqa: E402
from cardioforger.components.ct_mesh import morph_clean as MC  # noqa: E402
from cardioforger.components.ct_mesh import morph_fit as F  # noqa: E402
from cardioforger.components.ct_mesh import morph_target as G  # noqa: E402
from cardioforger.components.ct_mesh import morph_template as MT  # noqa: E402
from cardioforger.components.ct_mesh import tetmesh as T  # noqa: E402


@pytest.fixture(autouse=True)
def restore_torch_global_flags():
    """The fit sets process-wide determinism and TF32 flags; later test files must not see them."""
    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    yield
    torch.use_deterministic_algorithms(before[0])
    (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    ) = before[1:]


def _random_tets(n=200, seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    pts = []
    for _ in range(n):
        p = base + 0.15 * rng.standard_normal((4, 3))
        if np.linalg.det(p[1:] - p[0]) < 0:
            p[[1, 2]] = p[[2, 1]]
        pts.append(p)
    pts = np.concatenate(pts)
    cells = np.arange(4 * n).reshape(n, 4)
    return pts, cells


def test_repair_boundary_clearance_backtracks_only_movable_crossing_patch():
    pytest.importorskip("pymeshlab")
    from cardioforger.components.ct_mesh import joint_remesh as J

    tet = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    offsets = np.array([[0.0, 0, 0], [1.5, 0.1, 0.1], [6.0, 0, 0]])
    reference = (tet[None] + offsets[:, None]).reshape((-1, 3))
    proposal = reference.copy()
    proposal[4:8, 0] -= 0.8
    proposal[8:] += 0.25
    cells = np.arange(12).reshape((3, 4))
    boundary, _ = J.boundary_faces(cells)
    assert len(J.surface_self_intersections(proposal, boundary))

    mesh = {
        "nodes": proposal * 1e-3,
        "cells": cells,
        "labels": np.full(3, 40),
        "triangles": boundary,
        "surface_ids": np.full(len(boundary), 160),
        "vessel_end_nodes": np.arange(8),
    }
    corrected, report = MC.restore_boundary_clearance(reference, mesh)
    assert not report["accepted"]
    np.testing.assert_array_equal(corrected, mesh["nodes"])

    mesh["vessel_end_nodes"] = np.array([0])
    corrected, report = MC.restore_boundary_clearance(reference, mesh)
    assert report["accepted"]
    json.dumps(report)
    assert not len(J.surface_self_intersections(corrected * 1e3, boundary))
    unchanged = [0, 8, 9, 10, 11]
    np.testing.assert_array_equal(corrected[unchanged], mesh["nodes"][unchanged])


def test_guarded_fit_preflights_boundary_checker(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pymeshlab", None)
    output = tmp_path / "unstarted"
    with pytest.raises(RuntimeError, match="uv run --extra joint-remesh"):
        morph.run_case("unneeded-target", output)
    assert not output.exists()


def test_end_polish_refuses_new_crossings_and_reports_saved_surface(monkeypatch):
    pytest.importorskip("pymeshlab")
    from cardioforger.components.ct_mesh import joint_remesh as J
    from cardioforger.components.ct_mesh import morph_ends as ME

    tet = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    open_surface = np.concatenate((tet, tet + np.array([1.5, 0.1, 0.1])))
    crossing = open_surface.copy()
    crossing[4:, 0] -= 0.8
    tpl = SimpleNamespace(cells=np.arange(8).reshape((-1, 4)))
    original = J.boundary_self_intersections(
        {"nodes": crossing * 1e-3, "cells": tpl.cells}
    ).tolist()
    assert original
    state = {"inherited_faces": original, "remaining_faces": [], "accepted": True}

    monkeypatch.setattr(ME, "polish_ends", lambda *_: (crossing, {}))
    final, rep = morph._polish_ends(tpl, open_surface, state)
    np.testing.assert_array_equal(final, open_surface)
    assert not rep["accepted"]
    assert rep["new_crossing_faces"] == original
    assert state["remaining_faces"] == []

    state["remaining_faces"] = original
    monkeypatch.setattr(ME, "polish_ends", lambda *_: (open_surface, {}))
    final, rep = morph._polish_ends(tpl, crossing, state)
    assert rep["accepted"]
    np.testing.assert_array_equal(final, open_surface)
    assert state["remaining_faces"] == []


def _crossing_tets():
    pytest.importorskip("pymeshlab")
    from cardioforger.components.ct_mesh import joint_remesh as J

    tet = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    offsets = np.array([[0.0, 0, 0], [1.5, 0.1, 0.1], [6.0, 0, 0]])
    proposal = (tet[None] + offsets[:, None]).reshape((-1, 3))
    proposal[4:8, 0] -= 0.8
    cells = np.arange(12).reshape((3, 4))
    boundary, _ = J.boundary_faces(cells)
    mesh = {
        "nodes": proposal * 1e-3,
        "cells": cells,
        "labels": np.full(3, 40),
        "triangles": boundary,
        "surface_ids": np.full(len(boundary), 160),
        "vessel_end_nodes": np.array([0]),
    }
    return J, mesh


def test_untangle_neighbour_rings_widen_the_relaxed_vertex_set():
    J, mesh = _crossing_tets()
    moved = {}
    for rings in (0, 1):
        trial, _ = J.untangle_boundary(mesh, rounds=1, neighbour_rings=rings)
        moved[rings] = set(np.flatnonzero(np.any(trial["nodes"] != mesh["nodes"], axis=1)))
    assert moved[0] <= moved[1]
    assert 0 not in moved[1]  # a required vertex never moves
    assert J.untangle_boundary(mesh, rounds=1)[0]["nodes"].shape == mesh["nodes"].shape


def test_boundary_clearance_widens_to_neighbours_only_when_the_crossing_stays(monkeypatch):
    J, mesh = _crossing_tets()
    base = mesh["nodes"] * 1e3
    calls = []

    def untangle(mesh_, *, max_displacement_mm, neighbour_rings):
        calls.append((max_displacement_mm, neighbour_rings))
        return dict(mesh_, nodes=mesh_["nodes"] + 1e-4 * (neighbour_rings + 1)), {}

    def crossings(points_mm, _boundary):
        # the proposal (offset 0) and the first trial (0.1 mm) cross, the neighbor trial
        # (0.2 mm) and the distant reference do not
        offset = np.abs(points_mm - base).max()
        return np.array([3, 4]) if offset < 0.15 else np.array([], int)

    monkeypatch.setattr(J, "untangle_boundary", untangle)
    monkeypatch.setattr(J, "surface_self_intersections", crossings)
    corrected, report = MC.restore_boundary_clearance(base + 5.0, mesh, max_correction_mm=1.5)
    assert calls == [(1.5, 0), (1.5, 1)]
    assert report["accepted"]
    assert report["neighbour_rings"] == 1
    assert report["remaining_faces"] == []
    np.testing.assert_allclose(corrected, mesh["nodes"] + 2e-4)

    calls.clear()
    monkeypatch.setattr(
        J,
        "surface_self_intersections",
        lambda points_mm, _b: (
            np.array([3, 4]) if np.abs(points_mm - base).max() < 1 else np.array([], int)
        ),
    )
    corrected, report = MC.restore_boundary_clearance(base + 5.0, mesh)
    assert calls == [(1.5, 0), (1.5, 1)]
    assert not report["accepted"]
    np.testing.assert_array_equal(corrected, mesh["nodes"])


def test_guard_patch_lumping_preserves_exact_accumulation_order():
    cells = np.array(
        [
            [19, 889, 2003, 9981],
            [19, 223, 889, 1801],
            [19, 1801, 17811, 889],
            [889, 223, 19, 17811],
        ],
    )
    free = np.array([19, 889, 9981])
    reducer = MC._PatchLumpedVolume(cells, free)
    for volume in (np.array([1e16, 5, -1e16, 2.5]), np.array([0.01, 0.002, -0.5, 0.07])):
        reference = np.zeros(19000)
        for corner in range(4):
            np.add.at(reference, cells[:, corner], volume / 4.0)
        for floor in (0.0, 0.07):
            expected = (np.maximum(floor - reference[free] / 0.2, 0.0) ** 2).sum()
            assert reducer.deficit(volume, 0.2, floor).tobytes() == expected.tobytes()


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(1)
    src = rng.standard_normal((10, 3)) * 20
    ang = 0.7
    r = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    dst = 1.3 * src @ r.T + np.array([5.0, -3.0, 2.0])
    s, rr, t = F.umeyama(src, dst)
    assert s == pytest.approx(1.3, rel=1e-9)
    assert np.allclose(rr, r, atol=1e-9)
    assert np.allclose(s * src @ rr.T + t, dst, atol=1e-8)


def test_closest_point_on_triangles_matches_dense_sampling():
    rng = np.random.default_rng(2)
    a, b, c = (rng.standard_normal((50, 3)) for _ in range(3))
    p = rng.standard_normal((50, 3)) * 2
    q, w = MT.closest_point_on_triangles(p, a, b, c)
    assert np.allclose(w.sum(1), 1.0) and (w >= -1e-9).all()
    assert np.allclose(q, w[:, :1] * a + w[:, 1:2] * b + w[:, 2:] * c)
    # no sampled point of the triangle is closer
    n = 40
    lam = [(i / n, j / n, 1 - i / n - j / n) for i in range(n + 1) for j in range(n + 1 - i)]
    lam = np.asarray(lam)
    for k in range(50):
        pts = lam[:, :1] * a[k] + lam[:, 1:2] * b[k] + lam[:, 2:] * c[k]
        assert np.linalg.norm(q[k] - p[k]) <= np.linalg.norm(pts - p[k], axis=1).min() + 1e-9


def test_tet_measures_agree_with_the_mesher():
    pts, cells = _random_tets()
    vol, q, dmin, _dmax = T.tet_quality(pts, cells)
    tq, tdmin, tvol = F.tet_measures(torch.as_tensor(pts), torch.as_tensor(cells))
    assert np.allclose(tvol.numpy(), vol, atol=1e-9)
    assert np.allclose(tq.numpy(), q, atol=1e-9)
    assert np.allclose(tdmin.numpy(), dmin, atol=1e-6)


def test_tet_energy_zero_for_similarity_positive_for_stretch_and_barrier_for_flat():
    pts, cells = _random_tets(50)
    p0 = torch.as_tensor(pts)
    ct = torch.as_tensor(cells)
    q = p0[ct]
    dm = torch.stack([q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]], dim=2)
    dm_inv = torch.linalg.inv(dm)
    v0 = torch.linalg.det(dm).abs() / 6
    wc = torch.ones(len(cells), dtype=torch.float64)
    cfg = F.FitConfig()
    ang = 0.4
    rot = torch.tensor([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    y = 1.7 * p0 @ rot.T + 3.0
    f, j = F.cell_jacobians(y, ct, dm_inv)
    shape, _shape4, _logv, _bar = F.tet_energy(f, j, v0, wc, cfg)
    assert float(shape) == pytest.approx(0.0, abs=1e-3)  # smooth-Jacobian bias eps^2/J
    stretched = p0 * torch.tensor([1.5, 1.0, 1.0], dtype=torch.float64)
    f, j = F.cell_jacobians(stretched, ct, dm_inv)
    assert float(F.tet_energy(f, j, v0, wc, cfg)[0]) > 0.01
    flat = p0.clone()
    flat[:, 2] *= 1e-3
    f, j = F.cell_jacobians(flat, ct, dm_inv)
    assert float(F.tet_energy(f, j, v0, wc, cfg)[3]) > 100.0


def test_signed_distance_of_a_ball():
    h = 0.5
    ax = np.arange(-20, 21) * h
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    r = np.sqrt(x**2 + y**2 + z**2)
    sd = G.signed_distance(r <= 6.0, h)
    assert sd[20, 20, 20] == pytest.approx(-6.0, abs=0.6)
    assert sd[20 + 16, 20, 20] == pytest.approx(8.0 - 6.0, abs=0.6) or sd[36, 20, 20] > 0
    assert (sd[r <= 6.0] < 0).all() and (sd[r > 6.5] > 0).all()
    # the zero level sits on the voxel faces: the nearest outside voxel is +h/2 away
    assert np.abs(sd).min() == pytest.approx(0.5 * h, abs=1e-6)


def test_velocity_field_flow_identity_and_gradient():
    pts = torch.as_tensor(
        np.random.default_rng(3).standard_normal((100, 3)) * 5, dtype=torch.float32
    )
    vf = F.VelocityField(np.array([-20.0] * 3), np.array([20.0] * 3), (8.0,), "cpu")
    vf.active[0] = True
    assert torch.equal(vf.flow(pts, 4), pts)
    with torch.no_grad():
        vf.params[0].fill_(0.5)
    moved = vf.flow(pts, 4)
    assert torch.allclose(moved - pts, torch.full_like(pts, 0.5), atol=1e-5)
    vf.params[0].grad = None
    vf.flow(pts, 4).sum().backward()
    assert torch.isfinite(vf.params[0].grad).all() and float(vf.params[0].grad.abs().sum()) > 0


def test_fixed_border_scatter_matches_clamped_grid_with_repeated_corners():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    F.set_deterministic()
    field = F.VelocityField([-6.0] * 3, [6.0] * 3, (1.0,), dev, boxes=[([-4.0] * 3, [4.0] * 3)])
    points = torch.tensor(
        [[1.0, 2.0, -2.0], [-5.0, 0.0, 1.0], [6.0, 8.0, 9.0], [-2.7, 1.2, -3.1]], device=dev
    )
    points = points.repeat(128, 1).requires_grad_()
    p = field.params[0]
    with torch.no_grad():
        p.copy_(torch.arange(p.numel(), device=dev).reshape_as(p).sin())

    def evaluate(local):
        x = F._gather_trilinear(
            p * field.masks[0],
            field.shapes[0],
            points - field.los[0],
            field.bounds[0],
            zero_border=local,
        )[0]
        return x, *torch.autograd.grad(x.sum(), (points, p))

    for actual, expected in zip(evaluate(True), evaluate(False), strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.filterwarnings("error:The AccumulateGrad node.*")
@pytest.mark.parametrize("polish", [False, True])
def test_stage_flow_reuses_inputs_and_preserves_gradients(polish):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    F.set_deterministic()
    rng = np.random.default_rng(9)
    pts = torch.tensor(rng.normal(size=(80, 3)) * 12, device=dev, dtype=torch.float32)
    vf = F.VelocityField(
        np.full(3, -30.0),
        np.full(3, 30.0),
        (8.0, 4.0),
        dev,
        boxes=[None, (np.full(3, -20.0), np.full(3, 20.0))],
    )
    vf.active[:] = [True, True]
    vf.params[0].requires_grad_(polish)
    smooth = () if polish else (1,)
    stage = vf.stage_flow(pts, 2, smooth)
    original = pts.clone()
    for i in range(2):
        with torch.no_grad():
            for param in vf.params:
                param.add_(torch.tensor(rng.normal(size=param.shape) * 0.1, device=dev))
        source = (pts + i).requires_grad_()
        inputs = (source, *(p for p in vf.params if p.requires_grad))
        y, terms = stage(source)
        loss = y.square().sum() + sum(2 * term for term in terms)
        actual = torch.autograd.grad(loss, inputs)
        expected = vf.flow(source, 2)
        reference = expected.square().sum() + sum(2 * vf.smoothness(k) for k in smooth)
        assert torch.equal(y, expected)
        for g, h in zip(actual, torch.autograd.grad(reference, inputs), strict=True):
            assert torch.equal(g, h)
    assert torch.equal(original, pts)


def test_flow_gradient_is_bitwise_reproducible():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    F.set_deterministic()
    pts = torch.as_tensor(
        np.random.default_rng(4).standard_normal((5000, 3)) * 10, dtype=torch.float32, device=dev
    )
    grads = []
    for _ in range(2):
        vf = F.VelocityField(np.array([-30.0] * 3), np.array([30.0] * 3), (6.0,), dev)
        vf.active[0] = True
        with torch.no_grad():
            vf.params[0].copy_(
                torch.sin(
                    torch.arange(vf.params[0].numel(), device=dev, dtype=torch.float32)
                ).reshape(vf.params[0].shape)
            )
        (vf.flow(pts, 4) ** 2).sum().backward()
        grads.append(vf.params[0].grad.clone().cpu().numpy())
    assert np.array_equal(grads[0], grads[1])


def test_sdf_sampling_matches_analytic_plane():
    h = 1.0
    vol = np.tile((np.arange(30, dtype=np.float32) - 12.5)[:, None, None], (1, 30, 30)) * h
    origin = np.zeros(3)
    centre = np.zeros(3)
    sdf = F.SDF(vol, origin, h, "cpu", centre)
    # mesh frame y = RAS * LPS; the sampler converts back, so use RAS points through LPS
    ras = torch.tensor([[5.25, 10.0, 10.0], [12.5, 3.0, 7.0]])
    y = ras * torch.as_tensor(G.LPS, dtype=torch.float32)
    val = sdf(y)
    assert torch.allclose(val, torch.tensor([5.25 - 12.5 + 0.0, 0.0]), atol=1e-4)


def test_blur_keeps_a_plane_distance_field():
    h = 1.0
    vol = (np.arange(40, dtype=np.float32) - 19.5)[:, None, None] * np.ones((1, 40, 40), np.float32)
    out = F._blur_sdf(vol, 2.0, h, "cpu")
    assert np.allclose(out[10:30, 10:30, 10:30], vol[10:30, 10:30, 10:30], atol=1e-4)


def test_sdf_cache_keeps_only_the_current_level_and_shares_blurs(monkeypatch):
    raw = {"AO": np.arange(128, dtype=np.float32).reshape(4, 4, 8)}
    args = np.zeros(3), 1.0, "cpu", np.zeros(3)
    calls = []
    blur = F._blur_sdf

    def record(volume, sigma, *args):
        calls.append(sigma)
        return blur(volume, sigma, *args)

    monkeypatch.setattr(F, "_blur_sdf", record)
    fields, first = F._level_sdfs(raw, {"AO": ("AO", 2), "AOROOT": ("AO", 2)}, {}, *args)
    assert first["AO"] is first["AOROOT"]
    scales = {"AO": ("AO", 1), "AOROOT": ("AO", 2)}
    fields, second = F._level_sdfs(raw, scales, fields, *args)
    assert first["AO"] is second["AOROOT"]
    fields, third = F._level_sdfs(raw, {"AO": ("AO", 1)}, fields, *args)
    assert set(fields) == {("AO", 1)}
    assert second["AO"] is third["AO"]
    assert calls == [2, 1]
    assert torch.equal(third["AO"].flat, blur(raw["AO"], 1, 1.0, "cpu").reshape(1, -1))


def test_velocity_field_box_level_vanishes_outside_and_on_its_border():
    box = (np.array([-10.0] * 3), np.array([10.0] * 3))
    vf = F.VelocityField(
        np.array([-40.0] * 3), np.array([40.0] * 3), (8.0, 2.0), "cpu", boxes=[None, box]
    )
    vf.active[1] = True
    with torch.no_grad():
        vf.params[1].fill_(1.0)
    inside = torch.zeros(1, 3)
    outside = torch.tensor([[30.0, 0.0, 0.0], [0.0, -25.0, 3.0], [14.0, 14.0, 14.0]])
    assert float(vf(inside).detach().abs().min()) > 0.5  # the interior carries the parameter
    assert torch.allclose(vf(outside), torch.zeros_like(outside), atol=1e-6)
    assert vf.smoothness(1) > 0


def test_project_to_surface_moves_boundary_voxel_centres_half_a_voxel_out():
    h = 0.5
    ax = np.arange(-20, 21) * h
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    mask = np.sqrt(x**2 + y**2 + z**2) <= 6.0

    class Tgt:
        def __init__(self):
            self._sd = G.signed_distance(mask, h)
            self.h = h

        def sdf(self, _name):
            return self._sd

        def mesh_to_voxel(self, p):
            return np.asarray(p, float) * 1e3 / h + 20.0

        def voxel_to_mesh(self, v):
            return (np.asarray(v, float) - 20.0) * h * 1e-3

    t = Tgt()
    er = np.sqrt(x**2 + y**2 + z**2)
    inner = (mask & (er > 5.3)).nonzero()
    idx = np.stack(inner, 1).astype(float)
    pts = t.voxel_to_mesh(idx)
    moved = F.project_to_surface(t, "ball", pts)
    r0 = np.linalg.norm(pts, axis=1) * 1e3
    r1 = np.linalg.norm(moved, axis=1) * 1e3
    assert (r1 >= r0 - 1e-6).all()
    assert np.median(np.abs(r1 - 6.0)) < np.median(np.abs(r0 - 6.0))


def test_project_to_surface_follows_a_target_whose_pool_changed():
    """The cached distance field belongs to the pool as it is now: ``fill_thin_cavity`` rewrites a
    pool and clears the target's own field, and the projection must not use the old one."""
    blood = np.zeros((40, 40, 40), np.uint8)
    blood[5:25, 5:25, 5:25] = 2
    blood[25:38, 14:16, 14:16] = 2  # a thin rod on the cube
    tissue = np.where(blood > 0, 0, 30).astype(np.uint8)
    target = _tiny_target(blood.copy(), tissue.copy())
    rod = np.argwhere(blood[25:38] == 2)[:, :3] + [25, 0, 0]
    points = target.voxel_to_mesh(rod.astype(float))
    before = F.project_to_surface(target, "RV", points)
    target.fill_thin_cavity("RV", 4.0, max_fraction=0.2)
    assert (target.blood[28:36, 14:16, 14:16] == 0).all()  # the rod is gone
    after = F.project_to_surface(target, "RV", points)
    fresh = _tiny_target(target.blood.copy(), target.tissue.copy())
    expected = F.project_to_surface(fresh, "RV", points)
    assert not np.allclose(before, expected)  # the change matters at these points
    np.testing.assert_allclose(after, expected)


def _grid_tets(n=4, seed=0):
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(*[np.arange(n, dtype=float)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = g + 0.08 * rng.standard_normal(g.shape)
    tet = Delaunay(g).simplices
    p = g[tet]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    tet[vol < 0] = tet[vol < 0][:, [0, 2, 1, 3]]
    faces = np.sort(
        np.concatenate([tet[:, f] for f in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])]), 1
    )
    u, _inv, cnt = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    return g, tet, u[cnt == 1]


def test_weak_nodes_definition():
    g, tet, _bf = _grid_tets()
    weak, info = MC.weak_nodes(g, tet)
    lump, cnt = MC.lumped_volume(g, tet)
    assert info["n_weak"] == int(weak.sum())
    med = np.median(lump)
    assert weak.sum() == int(((cnt <= 3) | (lump < 0.05 * med)).sum())
    # an extra node placed almost on a face of its single cell is weak
    p = np.vstack([g, g[tet[0]].mean(0) + 0.01 * np.ones(3)])
    cells = np.vstack([tet[1:], [[tet[0, 0], tet[0, 1], tet[0, 2], len(g)]]])
    weak2, _ = MC.weak_nodes(p, cells)
    assert weak2[len(g)]


def test_edge_collapse_keeps_orientation_and_removes_the_node():
    g, tet, bf = _grid_tets()
    m = MC.Mesh(
        g, tet, np.full(len(tet), 31), bf, np.full(len(bf), 160), np.zeros(len(bf), bool), []
    )
    interior = np.setdiff1d(np.arange(len(g)), np.unique(bf))
    done = 0
    for u in interior:
        for v in m.candidates(int(u)):
            if not m.link_ok(int(u), v):
                continue
            ok, _why, _nm = m.collapse_report(int(u), v, 1.0)
            if ok:
                vol0 = m.alive_c.sum()
                m.collapse(int(u), v)
                assert m.removed[u] and not m.inc[u]
                assert m.alive_c.sum() < vol0
                done += 1
                break
        if done:
            break
    assert done == 1
    out = m.compact()
    vol, _q, _d, _ = T.tet_quality(out["nodes"], out["cells"])
    assert (vol > 0).all()
    assert out["cells"].max() < len(out["nodes"])


def test_link_condition_rejects_a_pinching_collapse():
    # two tetrahedra touching only through the edge-less vertex pair (a, b) of the boundary
    g, tet, bf = _grid_tets()
    m = MC.Mesh(
        g, tet, np.full(len(tet), 31), bf, np.full(len(bf), 160), np.zeros(len(bf), bool), []
    )
    bnd = np.unique(bf)
    # two boundary nodes that are not joined by an edge of the mesh: merging them would pinch
    nb = {int(b): m.neighbours(int(b)) for b in bnd[:60]}
    pair = next((a, b) for a in nb for b in nb if a < b and b not in nb[a])
    assert not m.link_ok(*pair)


def test_fold_pairs_and_cosines():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0], [0.5, 0.5, 1.0]])
    tris = np.array([[0, 1, 2], [1, 3, 2], [1, 3, 4]])
    ids = np.array([131, 131, 131])
    pairs = MC.surface_pairs(tris, ids, np.zeros(3, bool))
    assert len(pairs) == 2
    cos = MC.fold_cosines(nodes, tris, pairs)
    assert cos.shape == (2,) and (cos <= 1.0 + 1e-12).all()
    flat = pairs[(pairs == [0, 1]).all(1)]
    assert MC.fold_cosines(nodes, tris, flat)[0] == pytest.approx(1.0)
    # the third triangle folds back over the second: cosine below zero
    back = np.array([[1, 3, 2], [1, 2, 4]])
    nodes2 = nodes.copy()
    nodes2[4] = [0.5, 0.5, -1.0]
    assert MC.fold_cosines(nodes2, back, np.array([[0, 1]]))[0] < 1.0


def test_guard_quality_raises_a_flat_cell_without_inverting():
    g, tet, bf = _grid_tets(n=3, seed=2)
    x = g.copy()
    c = tet[len(tet) // 2]
    # flatten one interior cell's apex nearly into its base plane
    interior = [v for v in c if v not in set(np.unique(bf).tolist())]
    if not interior:
        pytest.skip("no interior apex in this draw")
    v = interior[0]
    others = [w for w in c if w != v]
    base = x[others].mean(0)
    x[v] = base + 0.05 * (x[v] - base)
    q0 = contract.element_quality(x, tet)[0].min()
    out, rep = MC.guard_quality(
        x, tet, bf, np.full(len(bf), 160), np.zeros(len(bf), bool), [], log=lambda *_: None
    )
    q1 = contract.element_quality(out, tet)[0].min()
    assert q1 >= q0 - 1e-12
    assert (T.tet_quality(out, tet)[0] > 0).all()
    assert rep["after"]["max_node_move_mm"] <= 1.5 + 1e-9


def test_tet_index_finds_the_containing_cell_label():
    g, tet, _bf = _grid_tets(n=4, seed=3)
    labels = (np.arange(len(tet)) % 5) + 30
    idx = AU.TetIndex(g, tet, labels)
    cen = g[tet].mean(1)
    assert (idx.label_at(cen) == labels).all()
    assert (idx.label_at(np.array([[100.0, 100.0, 100.0], [-50.0, 0.0, 0.0]])) == 0).all()


def test_surface_checks_flag_a_large_atrial_misfit_and_unknown_when_missing():
    ok = {
        "template_to_target": {"p95": 1.0, "max": 5.0},
        "target_to_template": {"p95": 1.0, "max": 4.0},
    }
    bad = {
        "template_to_target": {"p95": 7.6, "max": 17.4},
        "target_to_template": {"p95": 3.1, "max": 7.5},
    }
    out = AU.surface_checks({"LV": ok, "RA": bad})
    assert out["surface_LV"]["status"] == "pass"
    assert out["surface_RA"]["status"] == "fail"
    assert out["surface_LA"]["status"] == "unknown"


def test_checks_report_missing_measurements_as_unknown_not_pass():
    rec = {
        "patency": [],
        "openings": [],
        "tissue_in_blood": {
            "depth_2mm": {"labels_31_35_37_in_LV_LA_AO": {"volume_ml": 0.0}, "volume_ml": 0.0}
        },
        "lv_wall": {"volume_ratio": 1.0, "myo_coverage": 0.96},
    }
    c = AU.checks(rec)
    assert c["outflow_patency"]["status"] == "unknown"
    assert c["represented_vessel_patency"]["status"] == "unknown"
    assert c["lv_wall_volume_ratio"]["status"] == "pass"
    rec["lv_wall"]["myo_coverage"] = 0.8
    assert AU.checks(rec)["lv_myo_coverage"]["status"] == "fail"


def test_tissue_in_blood_counts_cells_deep_inside_a_pool():
    from cardioforger.components.ct_mesh import morph_eval as E

    h = 1.0
    shape = (30, 30, 30)
    mask = np.zeros(shape, bool)
    mask[5:25, 5:25, 5:25] = True

    class Tgt:
        origin = np.zeros(3)

        def __init__(self):
            self._sd = G.signed_distance(mask, h)

        def sdf(self, _name):
            return self._sd

        def mesh_to_voxel(self, p_m):
            return np.asarray(p_m, float) * 1e3 * np.array([-1.0, -1.0, 1.0]) / h

    t = Tgt()
    nodes = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    # a unit tetrahedron whose centroid maps to voxel (15, 15, 15) in the middle of the pool
    shift = np.array([-15.0, -15.0, 15.0])
    n_in = nodes + shift - nodes.mean(0)
    r = E.tissue_in_blood(n_in, np.array([[0, 1, 2, 3]]), np.array([31]), t)
    assert r["depth_2mm"]["cells"] == 1 and r["depth_2mm"]["by_label_ml"][31] > 0
    n_out = n_in + np.array([40.0, 0, 0])
    assert (
        E.tissue_in_blood(n_out, np.array([[0, 1, 2, 3]]), np.array([31]), t)["depth_2mm"]["cells"]
        == 0
    )


def test_tet_overlap_and_penetration():
    from cardioforger.components.ct_mesh import morph_audit as AU

    base = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    shifted = base + np.array([0.2, 0.2, 0.2])
    far = base + np.array([3.0, 0, 0])
    touching = base + np.array([1.0, 1.0, 1.0])
    pa = np.stack([base, base, base])
    pb = np.stack([shifted, far, touching])
    hit, depth, axis = AU._tet_overlap(pa, pb, 1e-6, penetration=True)
    assert hit.tolist() == [True, False, False]
    assert depth[0] > 0
    # the axis points from A towards B: moving B along it by the depth separates the pair
    assert not AU._tet_overlap(pa[:1], (pb[:1] + (depth[0] + 1e-3) * axis[0]), 1e-6)[0]


@pytest.mark.parametrize("threads", [1, 4])
def test_overlap_scan_matches_exhaustive_axes(monkeypatch, threads):
    from cardioforger.anatomy import fixed_sac

    monkeypatch.setattr(fixed_sac, "allowed_cores", lambda: threads)
    monkeypatch.setattr(AU, "_BOX_BLOCK", 7)
    rng = np.random.default_rng(75)
    p = rng.normal(size=(66, 4, 3))
    p *= rng.uniform(0.05, 3, size=(len(p), 1, 1))
    p[0, 0] = p[0, 1]  # degenerate faces
    p[1] = p[2]  # identical boxes and parallel edges
    p += 73.0
    i, j = np.triu_indices(len(p), 1)
    eps = 1e-3
    low, high = p.min(1), p.max(1)
    centre, half = 0.5 * (low + high), 0.5 * (high - low)
    candidate = (np.abs(centre[i] - centre[j]) < half[i] + half[j] - eps).all(1)
    hit, _, _ = AU._tet_overlap(p[i], p[j], eps, penetration=True)
    pairs, count = AU._scan_overlaps(p, eps, chunk=13)
    assert count == candidate.sum()
    np.testing.assert_array_equal(pairs, np.column_stack([i, j])[candidate & hit])


def test_incremental_overlap_tracks_both_sides_of_edits():
    # Mixed box sizes, unchanged hits, moved-vs-fixed in either order,
    # and two cells sharing a moved vertex. Reuse the input array in place.
    rng = np.random.default_rng(66)
    nodes = rng.normal(size=(70, 3))
    cells = np.stack([rng.choice(len(nodes), 4, replace=False) for _ in range(50)])
    tracker = AU.OverlapTracker(cells)
    for moved in ([], [0], [1, 2, 3], list(range(70)), [25, 41], []):
        nodes[moved] += rng.normal(size=(len(moved), 3)) * 5
        expected = AU.overlap_pairs(nodes, cells)[0]
        np.testing.assert_array_equal(tracker.pairs(nodes), expected)


def test_self_intersections_counts_interpenetrating_cells():
    from cardioforger.components.ct_mesh import morph_audit as AU

    base = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    nodes = np.vstack([base, base + 0.2, base + 5.0])
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
    out = AU.self_intersections(nodes, cells)
    assert out["pairs"] == 1 and out["cells"] == 2
    out = AU.self_intersections(
        nodes[[0, 1, 2, 3, 8, 9, 10, 11]], np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    )
    assert out["pairs"] == 0


@pytest.mark.parametrize(("offset", "iterations", "scans"), [(3.0, 4, 1), (0.2, 0, 1), (0.2, 1, 2)])
def test_overlap_report_measures_final_coordinates(monkeypatch, offset, iterations, scans):
    base = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    nodes = np.vstack([base, base + offset])
    cells = np.arange(8).reshape(2, 4)
    measure = AU.OverlapTracker.pairs
    samples = []

    def record(self, x):
        samples.append(x.copy())
        return measure(self, x)

    monkeypatch.setattr(AU.OverlapTracker, "pairs", record)
    result, report = MC.resolve_overlaps(
        nodes,
        cells,
        np.empty((0, 3), int),
        np.array([], int),
        np.array([], bool),
        np.array([], int),
        iterations=iterations,
    )
    assert len(samples) == scans
    np.testing.assert_array_equal(samples[-1], result)
    assert report["pairs_after"] == len(AU.overlap_pairs(result, cells)[0])


def _tiny_target(blood, tissue, h=1.0):
    return G.Target(
        "t", {}, np.zeros(blood.shape, np.uint8), blood, tissue, np.zeros(1), np.zeros(3), h
    )


def test_fill_thin_cavity_removes_a_sheet_and_keeps_the_pool():
    blood = np.zeros((40, 40, 40), np.uint8)
    tissue = np.zeros_like(blood)
    tissue[:, :, :] = 30
    blood[5:25, 5:25, 5:25] = 2  # a 20 mm cube: stays
    blood[25:38, 14:16, 14:16] = 2  # a 2 mm rod attached to it: thinner than 4 mm
    tissue[blood > 0] = 0
    t = _tiny_target(blood, tissue)
    v0 = (blood == 2).sum()
    rec = t.fill_thin_cavity("RV", 4.0, max_fraction=0.2)
    assert rec["opening_radius_mm"] == 2.0 and rec["removed_ml"] > 0
    assert (t.blood[10:20, 10:20, 10:20] == 2).all()
    assert (t.blood[28:36, 14:16, 14:16] == 0).all() and (t.tissue[28:36, 14:16, 14:16] == 30).all()
    assert (t.blood == 2).sum() < v0
    # the pool is not eaten up by a radius that would remove most of it
    blood2 = np.zeros((30, 30, 30), np.uint8)
    blood2[10:12, 5:25, 5:25] = 2  # a 2 mm slab only
    t2 = _tiny_target(blood2, np.where(blood2 > 0, 0, 30).astype(np.uint8))
    rec2 = t2.fill_thin_cavity("RV", 8.0, max_fraction=0.06)
    assert rec2["opening_radius_mm"] == 0.0 and (t2.blood == 2).sum() == (blood2 == 2).sum()


def test_fill_thin_cavity_keeps_voxels_next_to_another_pool():
    blood = np.zeros((30, 30, 30), np.uint8)
    blood[5:25, 5:25, 5:25] = 2
    blood[24:27, 12:14, 12:14] = 4  # another pool touching the first
    blood[10:12, 5:25, 5:6] = 2  # thin sheet of the first pool on its face
    t = _tiny_target(blood, np.where(blood > 0, 0, 31).astype(np.uint8))
    t.fill_thin_cavity("RV", 4.0, max_fraction=0.2)
    assert (t.blood == 4).sum() == (blood == 4).sum()


def test_pick_template_takes_the_nearest_aortic_cut():
    from cardioforger.components.ct_mesh import morph as M

    t = SimpleNamespace(meta={})
    assert M.pick_template(t)[1] == 40.0
    t = SimpleNamespace(meta={"aorta_extent": {"cut_aorta_mm": 57.0}})
    assert M.pick_template(t)[1] == 60.0
    t = SimpleNamespace(meta={"aorta_extent": {"cut_aorta_mm": 90.0}})
    assert M.pick_template(t)[1] == 70.0


def test_add_cavae_fills_only_background(monkeypatch, tmp_path):
    from cardioforger.components.ct_mesh import labels as L

    data = np.zeros((6, 6, 6), np.uint8)
    data[0, 0, 0] = int(L.Canon.RA)
    vol = L.LabelVolume(data, np.ones(3), np.zeros(3), {})
    ts = np.zeros((6, 6, 6), np.uint8)
    ts[0, 0, 0:2] = 62  # superior vena cava: one voxel on the RA label, one free
    ts[3, 3, 3] = 63
    monkeypatch.setattr(L, "read_nifti", lambda _p: SimpleNamespace(data=ts, affine=np.eye(4)))
    out, rec = G.add_cavae(vol, tmp_path)
    assert out.data[0, 0, 0] == int(L.Canon.RA) and out.data[0, 0, 1] == int(L.Canon.SVC)
    assert out.data[3, 3, 3] == int(L.Canon.IVC)
    assert rec["SVC_ml"] == pytest.approx(1e-3) and data[0, 0, 1] == 0  # input untouched


def test_extend_vein_cuts_fills_a_straight_cylinder_and_moves_the_cut():
    blood = np.zeros((80, 60, 60), np.int16)
    tissue = np.zeros_like(blood)
    cuts = [
        {
            "name": "pulmonary_vein",
            "centre_mm": [30.0, 30.0, 30.0],
            "normal": [1.0, 0.0, 0.0],
            "equivalent_radius_mm": 4.0,
            "cut_distance_mm": 4.0,
            "stopped_by": "bifurcation",
        },
        {"name": "aorta", "centre_mm": [5.0, 5.0, 5.0], "normal": [0, 0, 1.0]},
    ]
    rec = G.extend_vein_cuts(cuts, blood, tissue, np.zeros(3), 1.0, 10.0, 2.0, 4.0)
    assert len(rec) == 1 and abs(rec[0]["extrapolated_mm"] - 6.0) < 1e-9
    assert cuts[0]["cut_distance_mm"] == 10.0 and abs(cuts[0]["centre_mm"][0] - 36.0) < 1e-9
    assert "supported_mm" not in cuts[1]
    expected = np.pi * 16.0 * 6.0
    assert abs((blood > 0).sum() - expected) < 0.25 * expected
    assert (tissue > 0).sum() > 0 and not ((blood > 0) & (tissue > 0)).any()


def test_extend_vein_cuts_respects_the_scan_margin():
    blood = np.zeros((40, 40, 40), np.int16)
    tissue = np.zeros_like(blood)
    cut = {
        "name": "pulmonary_vein",
        "centre_mm": [20.0, 20.0, 20.0],
        "normal": [1.0, 0.0, 0.0],
        "equivalent_radius_mm": 3.0,
        "cut_distance_mm": 2.0,
    }
    G.extend_vein_cuts([cut], blood, tissue, np.zeros(3), 1.0, 30.0, 2.0, 6.0)
    assert cut["centre_mm"][0] <= 40 - 6.0 - 2.0 - 1.0 - 3.0 + 1e-6


def test_venous_wall_labels_relabel_only_the_distal_stub_cells():
    nodes = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 20],
            [1, 0, 20],
            [0, 1, 20],
            [0, 0, 21],
        ],
        float,
    )
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    # the cap plane at z = 0, normal pointing out of the chamber (-z): inward is +z
    stub = SimpleNamespace(
        name="PV1",
        centre=np.zeros(3),
        normal=np.array([0.0, 0.0, -1.0]),
        nodes=np.arange(8),
    )
    tpl = SimpleNamespace(nodes=nodes, cells=cells, labels=np.array([33, 33]), stubs={"PV1": stub})
    labels, rec = MT.venous_wall_labels(tpl, 43, {"PV": 8.0})
    assert labels.tolist() == [43, 33] and rec["PV1"]["cells"] == 1
    assert tpl.labels.tolist() == [33, 33]


def test_epicardial_target_retains_tissue_exterior_and_reports_exposed_blood():
    from cardioforger.components.ct_mesh import labels, morph_eval, walls

    shape = (8, 8, 8)
    canon = np.zeros(shape, dtype=np.uint8)
    tissue = np.zeros(shape, dtype=np.uint8)
    blood = np.zeros(shape, dtype=np.uint8)
    canon[2, 2, 2] = labels.Canon.LV_MYO
    tissue[2, 2, 2] = walls.LAB_LV
    canon[5, 5, 5] = labels.Canon.LV
    blood[5, 5, 5] = walls.CH_LV
    target = G.Target("fixture", {"orifices": {}}, canon, blood, tissue, tissue, np.zeros(3), 1.0)

    old = morph_eval.target_surfaces(target)["EPI"]
    supported = morph_eval.target_surfaces(target, tissue_owned_epicardium=True)["EPI"]
    exposed = morph_eval.exposed_lv_blood(target)

    assert len(old) == 12
    assert len(supported) == 6
    np.testing.assert_allclose(supported.mean(0), [-2, -2, 2])
    assert exposed["unresolved_face_count"] == exposed["face_count"] == 6
    assert exposed["unresolved_area_mm2"] == 6.0


def test_rigid_residual_is_zero_for_a_rigid_motion_and_differentiable_otherwise():
    rng = np.random.default_rng(3)
    p = torch.as_tensor(rng.normal(size=(40, 3)), dtype=torch.float64)
    p = p - p.mean(0)
    angle = 0.7
    rot = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0, 0, 1.0]],
        dtype=torch.float64,
    )
    moved = p @ rot.T + torch.tensor([3.0, -2.0, 5.0], dtype=torch.float64)
    assert float(F.rigid_residual(p, moved)) < 1e-18
    # a reflection is not a rotation
    assert (
        float(F.rigid_residual(p, moved * torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64)))
        > 0.1
    )
    # uniform scaling and shear are penalized
    assert float(F.rigid_residual(p, 0.7 * moved)) > 0.05
    sheared = moved.clone()
    sheared[:, 0] += 0.5 * moved[:, 1]
    assert float(F.rigid_residual(p, sheared)) > 0.05
    q = sheared.clone().requires_grad_(True)
    F.rigid_residual(p, q).backward()
    assert torch.isfinite(q.grad).all() and float(q.grad.abs().max()) > 0


def test_repair_fixes_feature_nodes_only_when_the_fit_holds_the_features():
    tpl = SimpleNamespace(vessel_end_nodes=np.array([5, 9]), protected_nodes=np.array([2, 9, 11]))
    off = F.FitConfig()
    on = F.FitConfig(w_feature=100.0)
    np.testing.assert_array_equal(morph.repair_fixed_nodes(tpl, off), [5, 9])
    np.testing.assert_array_equal(morph.repair_fixed_nodes(tpl, None), [5, 9])
    np.testing.assert_array_equal(morph.repair_fixed_nodes(tpl, on), [2, 5, 9, 11])
    plain = SimpleNamespace(vessel_end_nodes=np.array([5, 9]))
    np.testing.assert_array_equal(morph.repair_fixed_nodes(plain, on), [5, 9])


def _two_tets(offset):
    a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    return np.vstack([a, a + offset]), cells


def test_boundary_crossings_counts_pairs_of_faces_that_cross_and_ignores_neighbours():
    from cardioforger.components.ct_mesh import morph_apart as AP

    apart, cells = _two_tets(np.array([3.0, 0, 0]))
    inside, _ = _two_tets(np.array([0.2, 0.2, 0.1]))
    checker = AP.BoundaryCrossings(cells, 8)
    assert checker.prepare(apart).count(apart, np.arange(8)) == 0
    assert checker.prepare(inside).count(inside, np.arange(8)) > 0
    # the faces around nodes far from the crossing are not asked
    assert checker.count(inside, [0]) >= 0
    # tetrahedra that share a vertex touch there: not a crossing
    corner = np.vstack([apart[:4], [[-1, 0, 0], [0, -1, 0], [0, 0, -1.0]]])
    checker = AP.BoundaryCrossings(np.array([[0, 1, 2, 3], [0, 4, 5, 6]]), len(corner))
    assert checker.prepare(corner).count(corner, np.arange(len(corner))) == 0


def test_clearances_keep_a_surface_node_on_its_side_of_the_opposing_face():
    from cardioforger.components.ct_mesh import morph_apart as AP

    base = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    other = base * [1, 1, -1] + [0.3, 0.3, -0.5]  # a second tetrahedron 0.5 mm below the first
    x = np.vstack([base, other])
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    checker = AP.BoundaryCrossings(cells, 8).prepare(x)
    rows, point, normal, limit = checker.clearances(x, [0])
    assert len(rows) >= 1 and (rows == 0).all()
    assert np.allclose(np.linalg.norm(normal, axis=1), 1.0)
    assert (limit <= 0.25 + 1e-12).all() and (limit > 0).all()
    gap = np.einsum("ij,ij->i", x[0] - point, normal)
    assert np.allclose(gap, np.linalg.norm(x[0] - point, axis=1))
    far = x.copy()
    far[4:] += [20.0, 0, 0]
    assert checker.prepare(far).clearances(far, [0]) is None


def test_triangles_cross_detects_a_piercing_edge():
    from cardioforger.components.ct_mesh import morph_apart as AP

    flat = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0.0]])
    pierce = np.array([[0.5, 0.5, -1], [0.5, 0.5, 1], [3, 3, 1.0]])
    miss = pierce + np.array([5.0, 5.0, 0.0])
    hit = AP.triangles_cross(np.stack([flat, flat]), np.stack([pierce, miss]))
    assert hit.tolist() == [True, False]


def test_guard_with_keep_apart_shortens_or_drops_a_move_that_crosses():
    g, tet, bf = _grid_tets(n=3, seed=2)
    c = tet[len(tet) // 2]
    interior = [v for v in c if v not in set(np.unique(bf).tolist())]
    if not interior:
        pytest.skip("no interior apex in this draw")
    v = interior[0]
    others = [w for w in c if w != v]
    x = g.copy()
    base = x[others].mean(0)
    x[v] = base + 0.05 * (x[v] - base)
    args = (x, tet, bf, np.full(len(bf), 160), np.zeros(len(bf), bool), [])

    class Wall:
        """Counts a crossing whenever the node has moved farther than ``limit`` from its start."""

        def __init__(self, limit):
            self.limit = limit

        def prepare(self, _x):
            return self

        def clearances(self, _x, _nodes):
            return None

        def count(self, positions, _nodes):
            return int(np.linalg.norm(positions[v] - x[v]) > self.limit)

    free, free_rep = MC.guard_quality(*args, log=lambda *_: None)
    moved = np.linalg.norm(free[v] - x[v])
    assert moved > 0.1
    short, short_rep = MC.guard_quality(*args, log=lambda *_: None, keep_apart=Wall(0.7 * moved))
    assert 0 < np.linalg.norm(short[v] - x[v]) <= 0.7 * moved + 1e-12
    assert short_rep["move_shortened"] >= 1
    stuck, stuck_rep = MC.guard_quality(*args, log=lambda *_: None, keep_apart=Wall(0.0))
    np.testing.assert_array_equal(stuck[v], x[v])
    assert stuck_rep["move_dropped_for_crossing"] >= 1
    assert (T.tet_quality(short, tet)[0] > 0).all()
    assert "move_shortened" not in free_rep


def test_repair_builds_the_crossing_check_only_when_the_recipe_asks():
    assert F.FitConfig().repair_keep_apart is False
    recipe = json.loads(
        __import__(
            "cardioforger.components.ct_mesh.raw_ct_heart", fromlist=["x"]
        ).TEMPLATE250_PRESET.read_text()
    )
    fit = recipe["stages"]["geometry"]["config"]["fit"]
    assert fit["repair_keep_apart"] is True
    assert F.FitConfig().w_tube_length == 0.0 and fit["w_tube_length"] > 0


def test_template250_recipe_holds_the_rings_and_unmatched_stubs_with_rigid_terms():
    fit = json.loads(
        __import__(
            "cardioforger.components.ct_mesh.raw_ct_heart", fromlist=["x"]
        ).TEMPLATE250_PRESET.read_text()
    )["stages"]["geometry"]["config"]["fit"]
    assert fit["w_ring"] > 0 and fit["stub_pose_depth_mm"] > 0
    assert fit["stub_pose_matched"] is True and fit["outlet_length_mm"] > 0
    assert fit["w_port_size"] > 0 and fit["w_outlet_area"] > 0
    assert fit["pa_ct_size"] is True and fit["pulmonary_trunk_mm"] > 0
    assert fit["w_face_growth"] > 0 and F.FitConfig().w_face_growth == 0.0
    assert fit["w_wall_clearance"] == 1.0 and F.FitConfig().w_wall_clearance == 0.0
    assert F.FitConfig().w_ring == 0.0 and F.FitConfig().stub_pose_depth_mm == 0.0


def test_boundary_clearance_untangles_the_fits_own_crossings_only_when_asked(monkeypatch):
    J, mesh = _crossing_tets()
    base = mesh["nodes"] * 1e3
    calls = []

    def untangle(mesh_, *, max_displacement_mm, neighbour_rings):
        calls.append(neighbour_rings)
        return dict(mesh_, nodes=mesh_["nodes"] + 1e-4 * (neighbour_rings + 1)), {}

    def crossings(points_mm, _boundary):
        # the fit output (offset 0) and the repaired mesh cross at face 3; a moved mesh does not
        return np.array([3]) if np.abs(points_mm - base).max() < 0.05 else np.array([], int)

    monkeypatch.setattr(J, "untangle_boundary", untangle)
    monkeypatch.setattr(J, "surface_self_intersections", crossings)
    # reference = the repaired mesh itself: the crossing is inherited, nothing is new
    corrected, report = MC.restore_boundary_clearance(base, mesh)
    assert calls == [] and report["new_faces"] == []
    np.testing.assert_array_equal(corrected, mesh["nodes"])
    corrected, report = MC.restore_boundary_clearance(base, mesh, resolve_inherited=True)
    assert calls == [0] and report["accepted"] and report["remaining_faces"] == []
    np.testing.assert_allclose(corrected, mesh["nodes"] + 1e-4)


def test_every_template250_fit_rule_is_inert_in_the_default_configuration():
    """The universal recipe and the released fits are unchanged: a rule needs its setting."""
    cfg = F.FitConfig()
    assert cfg.w_feature == 0 and cfg.w_ring == 0 and cfg.w_tube_length == 0
    assert cfg.w_outlet_area == 0 and cfg.w_port_size == 0
    assert cfg.outlet_length_mm == 0 and cfg.pulmonary_trunk_mm == 0
    assert cfg.stub_pose_depth_mm == 0 and not cfg.stub_pose_matched and not cfg.stub_pose_veins
    assert not cfg.pa_ct_size and not cfg.repair_keep_apart and cfg.w_face_growth == 0
    assert cfg.w_wall_clearance == 0 and cfg.wall_clearance_pairs == ((33, 40),)
    # the repair without the switch calls the guard and the clearance as before
    import inspect

    assert inspect.signature(MC.guard_quality).parameters["keep_apart"].default is None
    assert (
        inspect.signature(MC.restore_boundary_clearance).parameters["resolve_inherited"].default
        is False
    )


def test_polish_after_untangling_keeps_the_result_only_without_new_crossings(monkeypatch):
    from cardioforger.components.ct_mesh import joint_remesh as J

    MO = morph

    tpl = SimpleNamespace(
        cells=None, tris=None, ids=None, closure=None, vessel_end_nodes=np.array([0])
    )
    keep_apart = SimpleNamespace(faces=np.zeros((1, 3), int))
    nodes = np.zeros((3, 3))
    lifted = nodes + 1.0
    crossings = {"n": np.array([4, 5])}
    monkeypatch.setattr(MC, "guard_quality", lambda x, *a, **k: (lifted, {}))
    monkeypatch.setattr(
        J,
        "surface_self_intersections",
        lambda x, f: np.array([4, 5]) if x is nodes else crossings["n"],
    )
    rec = {}
    assert MO._polish_after_untangling(tpl, nodes, rec, print, keep_apart) is lifted
    assert rec["guard_untangled"]["accepted"]
    crossings["n"] = np.array([4, 5, 9])  # a new crossing: the polish is dropped
    rec = {}
    assert MO._polish_after_untangling(tpl, nodes, rec, print, keep_apart) is nodes
    assert not rec["guard_untangled"]["accepted"]


def _flat_apex_mesh(seed=2, squash=0.05):
    """A jittered grid with one interior apex pressed nearly into its base plane."""
    g, tet, bf = _grid_tets(n=3, seed=seed)
    x = g.copy()
    c = tet[len(tet) // 2]
    boundary = set(np.unique(bf).tolist())
    apex = [v for v in c if v not in boundary]
    if not apex:
        pytest.skip("no interior apex in this draw")
    others = [w for w in c if w != apex[0]]
    base = x[others].mean(0)
    x[apex[0]] = base + squash * (x[apex[0]] - base)
    tpl = SimpleNamespace(
        cells=tet,
        tris=bf,
        ids=np.full(len(bf), 160),
        closure=np.zeros(len(bf), bool),
        vessel_end_nodes=np.array([], dtype=np.int64),
    )
    return tpl, x


def test_repair_margin_lies_above_the_contract_floors_and_the_template_floor():
    import inspect

    from cardioforger.components.ct_mesh import contract

    check = inspect.signature(contract.check_mesh).parameters
    assert check["min_dihedral_deg"].default < morph.REPAIR_MARGIN_DIHEDRAL_DEG
    assert check["min_mean_ratio"].default < morph.REPAIR_MARGIN_MEAN_RATIO
    # the margin asks for what the finished template's worst cell met, not more
    assert morph.REPAIR_MARGIN_DIHEDRAL_DEG <= 5.0 and morph.REPAIR_MARGIN_MEAN_RATIO <= 0.05


def test_lift_to_margin_raises_the_cells_under_the_margin_by_small_moves():
    tpl, x = _flat_apex_mesh()
    q0, d0, _ = contract.element_quality(x, tpl.cells)
    assert (q0 < morph.REPAIR_MARGIN_MEAN_RATIO).any()
    out, report = morph._lift_cells(tpl, x, lambda *_: None, None)
    q1, d1, _ = contract.element_quality(out, tpl.cells)
    assert report["accepted"] and report["cells_below_before"] >= 1
    assert report["cells_lifted"] == report["cells_below_before"] - report["cells_below_after"]
    assert 0 < report["max_move_mm"] < 0.5
    assert report["cells_below_after"] < report["cells_below_before"]
    assert q1.min() > q0.min() and d1.min() >= d0.min()
    assert (T.tet_quality(out, tpl.cells)[0] > 0).all()
    assert report["targets"] == {
        "min_dihedral_deg": morph.REPAIR_MARGIN_DIHEDRAL_DEG,
        "min_mean_ratio": morph.REPAIR_MARGIN_MEAN_RATIO,
    }


def test_lift_to_margin_leaves_a_mesh_above_the_margin_untouched(monkeypatch):
    x = np.array([[0, 0, 0], [1, 0, 0], [0.5, 3**0.5 / 2, 0], [0.5, 3**0.5 / 6, (2 / 3) ** 0.5]])
    tpl = SimpleNamespace(
        cells=np.arange(4)[None],
        tris=np.array([[0, 1, 2]]),
        ids=np.array([160]),
        closure=np.zeros(1, bool),
        vessel_end_nodes=np.array([], dtype=np.int64),
    )
    monkeypatch.setattr(MC, "guard_quality", lambda *a, **k: pytest.fail("guard must not run"))
    out, report = morph._lift_cells(tpl, x, print, None)
    assert out is x
    assert report["cells_below_before"] == 0 and not report["accepted"]


def test_lift_to_margin_drops_a_lift_that_adds_a_boundary_crossing(monkeypatch):
    from cardioforger.components.ct_mesh import joint_remesh as J

    tpl, x = _flat_apex_mesh()
    keep_apart = SimpleNamespace(
        faces=np.zeros((1, 3), int),
        prepare=lambda _x: None,
        clearances=lambda _x, _nodes: None,
        count=lambda _x, _nodes: 0,
    )
    crossings = {"after": np.array([], dtype=np.int64)}
    monkeypatch.setattr(
        J,
        "surface_self_intersections",
        lambda y, f: crossings["after"] if y is not x else np.array([], dtype=np.int64),
    )
    # the lift is accepted while it adds no crossing ...
    lifted, report = morph._lift_cells(tpl, x, lambda *_: None, keep_apart)
    assert lifted is not x and report["accepted"]
    # ... and dropped, with the input returned, as soon as it adds one
    crossings["after"] = np.array([7])
    kept, report = morph._lift_cells(tpl, x, lambda *_: None, keep_apart)
    assert kept is x and not report["accepted"] and "cells_lifted" not in report


def _two_walls(gap):
    """Two single-tetrahedron walls, B above A; returns (cells, labels, nodes)."""
    a = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 1.0]])
    b = np.array([[0, 0, 1 + gap], [4, 0, 1 + gap], [0, 4, 1 + gap], [0, 0, 4 + gap]])
    nodes = np.concatenate([a, b])
    cells = np.array([[0, 1, 2, 3], [4, 6, 5, 7]])  # B listed so that both have positive volume
    return cells, np.array([33, 40]), nodes


def test_wall_clearance_is_zero_on_the_template_and_pushes_a_penetrating_wall_back():
    import torch

    from cardioforger.components.ct_mesh import morph_clearance as MCL

    cells, labels, nodes = _two_walls(1.5)
    pc = MCL.PairClearance(cells, labels, (33, 40), nodes, "cpu", g0_mm=0.5, every=1)
    y = torch.as_tensor(nodes, dtype=torch.float32)
    assert float(pc.penalty(y)) == 0.0  # inert on the template by construction
    squeezed = torch.as_tensor(nodes, dtype=torch.float32)
    squeezed[4:] -= torch.tensor([0.0, 0.0, 1.2])  # B comes within 0.3 mm of A: below g = 0.5
    squeezed = squeezed.clone().requires_grad_(True)
    assert float(pc.penalty(squeezed).detach()) > 0.0
    pc.penalty(squeezed).backward()
    assert squeezed.grad[3, 2] > 0  # moving the top node of A up (towards B) raises the penalty
    through = torch.as_tensor(nodes, dtype=torch.float32)
    through[4:] -= torch.tensor([0.0, 0.0, 2.0])  # B passes into A
    deeper = float(pc.penalty(through).detach())
    assert deeper > float(pc.penalty(squeezed).detach())
    report = pc.report(through)
    assert report[0]["inside"] + report[1]["inside"] > 0 and report[0]["min_clearance_mm"] < 0


def test_wall_clearance_leaves_shared_nodes_and_is_off_by_default():
    import torch

    from cardioforger.components.ct_mesh import morph_clearance as MCL

    nodes = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 3.0], [0, 0, -3.0]])
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])  # the two walls share the face 0-1-2
    pc = MCL.PairClearance(cells, np.array([33, 40]), (33, 40), nodes, "cpu", every=1)
    assert all(len(d.nodes) == 1 for d in pc.directions)  # only the two apexes, not the shared face
    y = torch.as_tensor(nodes, dtype=torch.float32)
    assert float(pc.penalty(y)) == 0.0
    assert F.FitConfig().w_wall_clearance == 0.0


def test_single_full_fit_preserves_the_coarse_topology_settings():
    cfg = F.FitConfig(
        prefit_quality_norm=0,
        prefit_ring_from_level=1,
        quality_norm=2000,
        quality_retry_norms=(),
        ring_from_level=0,
    )
    pre = cfg.topology_prefit()
    assert (pre.quality_norm, pre.stop_after, pre.iters_level) == (0, "level0", (100, 0, 0, 0))
    assert (cfg.quality_norm, cfg.stop_after, cfg.quality_retry_norms) == (2000, "", ())
    assert (pre.ring_from_level, cfg.ring_from_level) == (1, 0)
    assert cfg.as_dict()["prefit_quality_norm"] == 0
    assert cfg.as_dict()["prefit_ring_from_level"] == 1
    with pytest.raises(ValueError, match="prefit_ring_from_level"):
        F.FitConfig(prefit_ring_from_level=2)
    inherited = F.FitConfig(quality_norm=500)
    assert inherited.topology_prefit().quality_norm == 500
    assert "prefit_quality_norm" not in inherited.as_dict()
    assert "prefit_ring_from_level" not in inherited.as_dict()
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="prefit_quality_norm"):
            F.FitConfig(prefit_quality_norm=bad)


def test_weighted_vessel_costs_distinguish_inactive_and_zero():
    cfg = F.FitConfig(w_ring=100, w_port_size=300, w_tube_length=300)
    row = {"loss": 1400, "ring": 12.0, "port_size": 0.5, "tube_length": 0.0}
    assert F._vessel_costs(row, cfg) == {"ring": 1200, "port_size": 150, "tube_length": 0}


def test_failed_deformation_restores_unconditioned_template(monkeypatch):
    nodes = np.zeros((2, 3))
    tpl = SimpleNamespace(nodes=nodes)

    def fail(template, *args, **kwargs):
        assert (template.nodes == 1).all()
        raise RuntimeError("failed during deformation")

    monkeypatch.setattr(morph.F, "fit", fail)
    with pytest.raises(RuntimeError, match="during deformation"):
        morph._fit_attempts(tpl, None, F.FitConfig(), {}, nodes + 1, nodes, {}, print)
    assert tpl.nodes is nodes


def _stub_attempts(monkeypatch, min_js, failed_by_attempt, calls, lift=None):
    """A fit and a repair that return numbers identifying their attempt; ``lift`` stubs the margin
    lift (default: a lift that changes nothing)."""
    fits = iter(range(len(min_js)))

    def fit(tpl_, tgt_, cfg_, topology=None, log=None):
        k = next(fits)
        return F.FitResult(
            nodes_mm=np.full((2, 3), 10.0 * (k + 1)),
            min_j=min_js[k],
            seconds=1.0,
            stages=[{"stage": "affine", "rejected_steps": k}],
        )

    def repair(tpl_, nodes, rec_, log_, cfg_):
        calls.append(float(nodes[0, 0]))
        rec_["guard"] = {"attempt_nodes": float(nodes[0, 0])}
        return nodes + 0.5

    def no_lift(tpl_, nodes, log_, cfg_):
        return nodes, {"accepted": False}

    reports = iter(failed_by_attempt)
    monkeypatch.setattr(morph.F, "fit", fit)
    monkeypatch.setattr(morph, "_repair", repair)
    monkeypatch.setattr(morph, "_lift_to_margin", lift or no_lift)
    monkeypatch.setattr(morph.E, "contract_report", lambda tpl_, nodes: {"failed": next(reports)})


def _run_attempts(retry_norms):
    cfg = F.FitConfig(quality_retry_norms=retry_norms)
    tpl = SimpleNamespace(nodes=np.zeros((2, 3)))
    rec = {}
    nodes, res, attempts = morph._fit_attempts(
        tpl, None, cfg, {}, np.zeros((2, 3)), tpl.nodes, rec, lambda *_: None
    )
    return nodes, res, attempts, rec


def test_a_stalled_attempt_followed_by_a_retry_is_not_repaired(monkeypatch):
    calls = []
    _stub_attempts(monkeypatch, [0.001, 0.2], [["element_quality"]], calls)
    nodes, _res, attempts, rec = _run_attempts((2000.0,))
    assert calls == [20.0]  # only the retry was repaired
    np.testing.assert_allclose(nodes, 20.5)  # the delivered mesh is the retry's repaired one
    assert attempts[0]["contract_failed"] is None and attempts[0]["stalled"] is True
    assert attempts[0]["repair"].startswith("not evaluated")
    assert [a["fit"]["stages"][0]["rejected_steps"] for a in attempts] == [0, 1]
    assert attempts[0]["repair_seconds"] == attempts[0]["contract_seconds"] == 0
    assert attempts[1]["contract_failed"] == ["element_quality"] and "repair" not in attempts[1]
    assert rec["fit"]["attempt"] == 1 and rec["guard"] == {"attempt_nodes": 20.0}


def _full_flow(tpl, tgt_fit, cfg, topo, nodes_start, nodes_template, rec, log):
    """The attempt loop as it was before the skip: every attempt is repaired and checked."""
    from dataclasses import replace

    attempts = []
    for attempt, qn in enumerate((cfg.quality_norm, *cfg.quality_retry_norms)):
        res = morph.F.fit(tpl, tgt_fit, replace(cfg, quality_norm=qn), topology=topo, log=log)
        rec["fit"] = {"min_j": res.min_j, "quality_norm": qn, "attempt": attempt}
        nodes = morph._repair(tpl, res.nodes_mm, rec, log, cfg)
        rec["contract"] = morph.E.contract_report(tpl, nodes)
        failed = rec["contract"]["failed"]
        attempts.append({"quality_norm": qn, "contract_failed": failed})
        if "element_quality" not in failed and not res.min_j < 0.01:
            break
    return nodes, res, attempts


def test_the_skip_delivers_the_mesh_and_record_of_the_full_flow(monkeypatch):
    cfg = F.FitConfig()
    tpl = SimpleNamespace(nodes=np.zeros((2, 3)))
    out = {}
    for name, flow, failed in (
        ("skip", morph._fit_attempts, [["element_quality"]]),
        ("full", _full_flow, [[], ["element_quality"]]),
    ):
        calls = []
        _stub_attempts(monkeypatch, [0.001, 0.2], failed, calls)
        rec = {}
        nodes, _res, attempts = flow(
            tpl, None, cfg, {}, np.zeros((2, 3)), tpl.nodes, rec, lambda *_: None
        )
        out[name] = (nodes, rec["contract"], rec["guard"], attempts[-1]["contract_failed"], calls)
    np.testing.assert_allclose(out["skip"][0], out["full"][0])  # the same delivered mesh
    assert out["skip"][1:4] == out["full"][1:4]  # the same contract, repair record, verdict
    assert out["skip"][4] == [20.0] and out["full"][4] == [10.0, 20.0]


def test_an_unstalled_attempt_is_repaired_and_decides_the_retry(monkeypatch):
    calls = []
    _stub_attempts(monkeypatch, [0.05, 0.2], [["element_quality"], []], calls)
    _nodes, _res, attempts, _rec = _run_attempts((2000.0,))
    assert calls == [10.0, 20.0]
    assert _rec["repair_seconds"] == sum(a["repair_seconds"] for a in attempts)
    assert all(a["contract_seconds"] >= 0 for a in attempts)
    assert attempts[0]["contract_failed"] == ["element_quality"]
    assert attempts[0]["stalled"] is False and attempts[1]["contract_failed"] == []
    calls.clear()
    _stub_attempts(monkeypatch, [0.05, 0.2], [[]], calls)
    assert len(_run_attempts((2000.0,))[2]) == 1 and calls == [10.0]


def test_a_stalled_last_attempt_is_repaired_and_delivered(monkeypatch):
    calls = []
    _stub_attempts(monkeypatch, [0.001], [[]], calls)
    nodes, _res, attempts, _rec = _run_attempts(())
    assert calls == [10.0] and attempts[0]["contract_failed"] == []
    np.testing.assert_allclose(nodes, 10.5)


def test_outlet_size_record_gives_plan_cap_and_delivered_area():
    from cardioforger.components.ct_mesh import morph_template as MT

    def disc(radius):
        # a square of side 2 * radius as two triangles: area 4 * radius ** 2
        pts = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float) * radius
        return pts, np.array([[0, 1, 2], [0, 2, 3]])

    nodes, tris, ids, base = [], [], [], 0
    for sid, radius in (
        (MT.ART_OUT["AO"], 1.0),
        (MT.DISKS["aortic"], 2.0),
        (MT.ART_OUT["PA"], 1.0),
        (MT.DISKS["pulmonary"], 2.0),
    ):
        pts, tri = disc(radius)
        nodes.append(pts)
        tris.append(tri + base)
        ids += [sid] * len(tri)
        base += len(pts)
    all_nodes = np.concatenate(nodes)
    tpl = SimpleNamespace(
        nodes=all_nodes,
        tris=np.concatenate(tris),
        ids=np.array(ids),
        rings={"AO": np.arange(4)},  # the aortic cap's square doubles as its ring
    )
    delivered = all_nodes * 1.5  # every disc 1.5 times wider: areas times 2.25
    plan = {"PA": {"target_scale": 2.0, "planned_from_scan_scale": 3.0, "source": "capped"}}
    rec = {
        "fit": {"init": {"port_size": plan}},
        "topology": {
            "matches": {
                "PA_outlet": {"target_radius_mm": 1.0},
                "AO_outlet": {"target_radius_mm": 3.0},
            }
        },
        "orifices": {"aortic": {"equivalent_radius_mm_target": 1.0}},
    }
    out = morph.outlet_size_record(tpl, delivered, rec, SimpleNamespace(plan_cap_scale=2.0))
    assert out["PA"]["planned_from_scan_mm2"] == pytest.approx(9.0 * 4.0)  # 3^2 times the cap 4
    assert out["PA"]["planned_mm2"] == pytest.approx(4.0 * 4.0)
    assert out["PA"]["plan_cap_scale"] == 2.0
    assert out["PA"]["delivered_mm2"] == pytest.approx(4.0 * 2.25)
    assert out["PA"]["delivered_over_plan"] == pytest.approx(9.0 / 16.0)
    assert out["PA"]["delivered_over_scan"] is None
    # the aortic plan belongs to the cap; the label needs the scan's section
    assert out["AO"]["planned_mm2"] == pytest.approx(np.pi * 1.0 * (4.0 / 16.0))
    assert out["AO"]["delivered_mm2"] == pytest.approx(4.0 * 2.25)
    assert out["AO"]["delivered_over_scan"] is None
    assert out["AO"]["delivered_over_scan_status"].startswith("unknown")
    assert out["AO"]["recorded_cut_mm2"] == pytest.approx(9.0 * np.pi)
    assert out["AO"]["ring_area_mm2"] == pytest.approx(4.0 * 2.25)
    del tpl.rings
    compact = morph.outlet_size_record(tpl, delivered, rec, SimpleNamespace(plan_cap_scale=2.0))
    assert "ring_area_mm2" not in compact["AO"]
    assert compact["AO"]["delivered_mm2"] == out["AO"]["delivered_mm2"]
    good = {"usable": True, "scan_section_mm2": 10.0, "fitted_section_mm2": 7.5}
    bad = {"usable": False, "reason": "scan section at the nearest plane is below the minimum"}
    both = morph.outlet_size_record(
        tpl, delivered, rec, SimpleNamespace(plan_cap_scale=2.0), {"AO": good, "PA": bad}
    )
    assert both["AO"]["delivered_over_scan"] == pytest.approx(0.75)
    assert both["AO"]["delivered_over_scan_status"].startswith("ok")
    assert both["PA"]["delivered_over_scan"] is None
    assert both["PA"]["delivered_over_scan_status"].startswith("not given: scan section")
    assert F.FitConfig().plan_cap_scale == 0.0


def _recording_lift(seen, accept=True):
    def lift(tpl_, nodes, log_, cfg_):
        seen.append(float(nodes[0, 0]))
        report = {"accepted": accept, "cells_lifted": 3, "max_move_mm": 0.01}
        return (nodes + 0.25 if accept else nodes), report

    return lift


def test_the_margin_lift_runs_only_on_a_last_attempt_that_fails_element_quality(monkeypatch):
    seen = []
    # the first attempt fails and the retry passes: nothing is lifted, the loop decides as before
    _stub_attempts(
        monkeypatch, [0.05, 0.2], [["element_quality"], []], [], lift=_recording_lift(seen)
    )
    _nodes, _res, attempts, _rec = _run_attempts((2000.0,))
    assert seen == [] and all("margin_lift" not in a for a in attempts)
    # a first attempt that passes by itself: nothing is lifted
    _stub_attempts(monkeypatch, [0.05], [[]], [], lift=_recording_lift(seen))
    _run_attempts((2000.0,))
    assert seen == []
    # the failure of a stalled attempt that is not the last one is not lifted either
    _stub_attempts(monkeypatch, [0.001, 0.2], [[]], [], lift=_recording_lift(seen))
    _run_attempts((2000.0,))
    assert seen == []


def test_the_margin_lift_of_the_last_failing_attempt_is_recorded_and_rechecked(monkeypatch):
    seen = []
    _stub_attempts(
        monkeypatch,
        [0.05, 0.2],
        [["element_quality"], ["element_quality"], []],
        [],
        lift=_recording_lift(seen),
    )
    nodes, _res, attempts, rec = _run_attempts((2000.0,))
    assert seen == [20.5]  # the second attempt's repaired nodes, once
    np.testing.assert_allclose(nodes, 20.75)
    assert "margin_lift" not in attempts[0]
    assert attempts[1]["margin_lift"] == {"accepted": True, "cells_lifted": 3, "max_move_mm": 0.01}
    assert attempts[1]["contract_failed_before_margin_lift"] == ["element_quality"]
    assert attempts[1]["contract_failed"] == [] and rec["contract"]["failed"] == []


def test_a_refused_margin_lift_keeps_the_failure_and_the_nodes(monkeypatch):
    seen = []
    _stub_attempts(
        monkeypatch, [0.05], [["element_quality"]], [], lift=_recording_lift(seen, accept=False)
    )
    nodes, _res, attempts, _rec = _run_attempts(())
    assert seen == [10.5] and attempts[0]["contract_failed"] == ["element_quality"]
    assert attempts[0]["margin_lift"]["accepted"] is False
    np.testing.assert_allclose(nodes, 10.5)


def test_the_repair_itself_does_not_lift_to_the_margin():
    import inspect

    assert "_lift_to_margin" not in inspect.getsource(morph._repair)


def test_lumen_section_at_plane_is_the_area_of_the_tube_cut_by_the_plane():
    n_a = 24
    ang = 2 * np.pi * np.arange(n_a) / n_a
    ring0 = np.stack([5 * np.cos(ang), 5 * np.sin(ang), np.zeros(n_a)], 1)
    nodes = np.concatenate([ring0, ring0 + np.array([0, 0, 10.0])])
    tris = []
    for k in range(n_a):
        k2 = (k + 1) % n_a
        tris += [[k, k2, n_a + k], [k2, n_a + k2, n_a + k]]
    centre = np.array([0.0, 0.0, 4.0])
    area = morph.lumen_section_at_plane(nodes, np.array(tris), centre, [0.0, 0.0, 1.0])
    assert area == pytest.approx(0.5 * n_a * 25 * np.sin(2 * np.pi / n_a), rel=1e-6)
    # a plane beside the tube cuts nothing
    assert (
        morph.lumen_section_at_plane(
            nodes, np.array(tris), centre + np.array([0, 0, 20.0]), [0, 0, 1]
        )
        is None
    )


def _mask_target(radius_at, h=0.7, length_mm=40.0):
    """A target whose class ``AO`` is a tube along z ending at z = 20 mm; ``radius_at(z)`` in mm."""
    n = 80
    grid = np.indices((n, n, int(length_mm / h))).reshape(3, -1).T
    pos = grid * h - np.array([n * h / 2, n * h / 2, 0.0])
    z = pos[:, 2]
    inside = (np.hypot(pos[:, 0], pos[:, 1]) <= radius_at(z)) & (z <= 20.0)
    voxels = grid[inside]
    mask = np.zeros((n, n, int(length_mm / h)), bool)
    mask[tuple(voxels.T)] = True
    return SimpleNamespace(
        h=h,
        mask=lambda name: mask,
        voxel_to_mesh=lambda idx: (idx * h - np.array([n * h / 2, n * h / 2, 0.0])) * 1e-3,
    )


def test_scan_section_gives_the_planes_the_nearest_value_and_the_flare_as_numbers():
    cut = {"name": "aorta", "centre_mm": [0.0, 0.0, 20.0], "normal": [0.0, 0.0, 1.0]}
    tgt = _mask_target(lambda z: np.full_like(z, 8.0))
    section = morph.scan_section(tgt, "AO", cut)
    assert section["usable"] and section["scan_section_mm2"] == pytest.approx(np.pi * 64, rel=0.06)
    assert [p["distance_from_cut_mm"] for p in section["planes"]] == [4.0, 8.0, 12.0]
    assert section["flare_ratio"] == pytest.approx(1.0, abs=0.1)
    assert not section["cut_by_scan_border"]
    # a vessel that widens away from the cut is given with its flare, not rejected
    flared = morph.scan_section(_mask_target(lambda z: 4.0 + (20.0 - z) * 0.5), "AO", cut)
    assert flared["usable"] and flared["flare_ratio"] > 2.0
    assert flared["scan_section_mm2"] == flared["planes"][0]["scan_mm2"]
    # a cut at the scan border is recorded as a fact and still has its section
    border = morph.scan_section(tgt, "AO", {**cut, "name": "border_z+"})
    assert border["cut_by_scan_border"] and border["usable"]
    # no lumen at the nearest plane: not usable, with the condition named
    empty = morph.scan_section(_mask_target(lambda z: np.full_like(z, 0.1)), "AO", cut)
    assert not empty["usable"] and "minimum" in empty["reason"]


def _slab_and_edge(lower_z):
    """A flat wall A (a pyramid, 1 mm thick, faces of 20 mm) and a wall B above it whose vertical
    edge reaches down to ``lower_z``; returns (cells, labels, nodes)."""
    a = np.array([[-10, -10, -1], [10, -10, -1], [0, 10, -1], [0, 0, 0.0]])
    b = np.array([[0.5, 0.5, 2.0], [0.5, 0.5, lower_z], [1.5, 0.5, 2.5], [0.5, 1.5, 2.5]])
    nodes = np.concatenate([a, b])
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    return cells, np.array([33, 40]), nodes


def test_wall_clearance_edge_probes_catch_an_edge_through_a_face_that_nodes_miss():
    import torch

    from cardioforger.components.ct_mesh import morph_clearance as MCL

    template = _slab_and_edge(4.0)[2]
    cells, labels, nodes = _slab_and_edge(-2.6)  # the edge of B passes through the wall A
    y = torch.as_tensor(nodes, dtype=torch.float32)
    y0 = torch.as_tensor(template, dtype=torch.float32)
    by_nodes = MCL.PairClearance(cells, labels, (33, 40), template, "cpu", every=1)
    by_edges = MCL.PairClearance(cells, labels, (33, 40), template, "cpu", every=1, probes="edges")
    # every node of B keeps its distance (1.6 mm and more): the node-only term does not see the pass
    assert float(by_nodes.penalty(y)) == 0.0
    assert float(by_edges.penalty(y0)) == 0.0  # zero on the template
    assert float(by_edges.penalty(y)) > 0.0
    y_req = y.clone().requires_grad_(True)
    by_edges.penalty(y_req).backward()
    # the midpoint of the edge (0.3 mm below the roof of A) is pushed up: both ends move up
    # to lower the penalty (negative gradient in z)
    assert y_req.grad[4, 2] < 0 and y_req.grad[5, 2] < 0
    stepped = (y_req - 0.05 * y_req.grad).detach()
    assert float(by_edges.penalty(stepped)) < float(by_edges.penalty(y))
    rep = by_edges.report(y)
    assert rep[1]["inside"] > 0 and rep[1]["probes"]["edges"] > rep[1]["probes"]["nodes"]


def test_wall_clearance_probes_keep_shared_nodes_out_and_probe_their_edges_to_free_nodes():
    import torch

    from cardioforger.components.ct_mesh import morph_clearance as MCL

    nodes = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 3.0], [0, 0, -3.0]])
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])  # the two walls share the face 0-1-2
    y = torch.as_tensor(nodes, dtype=torch.float32)
    pc = MCL.PairClearance(
        cells, np.array([33, 40]), (33, 40), nodes, "cpu", every=1, probes="edges"
    )
    for d in pc.directions:
        ids, kinds = d.ids.numpy(), d.kinds.numpy()
        assert d.counts() == {"nodes": 1, "edges": 3, "faces": 0}
        assert not np.isin(ids[kinds == 0], (0, 1, 2)).any()  # no shared node as a probe
        for row in ids[kinds == 1]:  # apex to shared node, never two shared nodes
            assert len({int(v) for v in row} & {3, 4}) == 1
    assert float(pc.penalty(y)) == 0.0
    faces = MCL.PairClearance(cells, np.array([33, 40]), (33, 40), nodes, "cpu", probes="faces")
    assert faces.directions[0].counts()["faces"] == 3  # the faces with the apex, not the shared one
    with pytest.raises(ValueError, match="probes"):
        MCL.PairClearance(cells, np.array([33, 40]), (33, 40), nodes, "cpu", probes="midpoints")


def test_wall_clearance_probes_setting_is_nodes_unless_a_recipe_selects_edges():
    """Edge probes changed the fits of 532 and 143 by up to 3.4 mm p95 (record
    fit-clearance-edge-probes): the recipe keeps the node-only term until decided."""
    from cardioforger.components.ct_mesh import morph_clearance as MCL
    from cardioforger.components.ct_mesh import raw_ct_heart as R

    assert F.FitConfig().wall_clearance_probes == "nodes"
    fit = json.loads(R.TEMPLATE250_PRESET.read_text())["stages"]["geometry"]["config"]["fit"]
    assert fit.get("wall_clearance_probes", "nodes") in MCL.PROBES


def test_wall_clearance_node_only_setting_is_the_unchanged_term():
    """``probes="nodes"`` samples ``y[nodes]``, ranks candidates by centroid distance and sums the
    squared relative shortfall: re-derived here without the probe machinery."""
    import torch

    from cardioforger.components.ct_mesh import morph_clearance as MCL

    template = _slab_and_edge(4.0)[2]
    cells, labels, nodes = _slab_and_edge(-2.6)
    y = torch.as_tensor(nodes, dtype=torch.float32)
    pc = MCL.PairClearance(cells, labels, (33, 40), template, "cpu", every=1)
    assert all(d.ids is None and d.kinds is None for d in pc.directions)
    expected = 0.0
    for d in pc.directions:
        pts = y[d.nodes]
        near = (
            torch.cdist(pts, y[d.faces].mean(1)).topk(min(8, len(d.faces)), largest=False).indices
        )
        near_cells = (
            torch.cdist(pts, y[d.cells].mean(1)).topk(min(24, len(d.cells)), largest=False).indices
        )
        s = MCL._signed_clearance(pts, d.faces, y, near, d.cells, near_cells)
        expected += float((torch.relu(d.g - s) / 0.5).pow(2).sum())
    assert float(pc.penalty(y)) == expected


def _cava_match(monkeypatch, ivc_cuts, svc_distance=12.0):
    """``TP.match`` on a stub-only template: the IVC mouth at the origin, the SVC mouth 100 mm up;
    ``ivc_cuts``: (name, distance to the mouth along -z mm, radius mm) of the inferior cuts."""
    from cardioforger.components.ct_mesh import morph_topology as TP

    def stub(name, z):
        nodes = np.array([[x, y, z] for x, y in ((8.7, 0), (-8.7, 0), (0, 8.7), (0, -8.7))], float)
        return SimpleNamespace(
            name=name, radius=8.7, cap_nodes=np.arange(4) + (0 if name == "IVC" else 4), nodes=nodes
        )

    ivc, svc = stub("IVC", 0.0), stub("SVC", 100.0)
    pos = np.concatenate([ivc.nodes, svc.nodes])

    def cut(index, name, pool, z, radius):
        return {
            "index": index,
            "name": name,
            "pool": pool,
            "centre_mm": np.array([0.0, 0.0, z]),
            "normal": np.array([0.0, 0.0, 1.0]),
            "radius_mm": radius,
        }

    cuts = [cut(0, "superior_vena_cava", "RA", 100.0 - svc_distance, 10.0)]
    cuts += [cut(1 + i, n, "RA", -d, r) for i, (n, d, r) in enumerate(ivc_cuts)]
    monkeypatch.setattr(TP, "target_cuts", lambda tgt: cuts)
    tpl = SimpleNamespace(
        stubs={"IVC": ivc, "SVC": svc},
        centroid={"RA": np.array([0.0, 0.0, 50.0])},
        node_sets={"outlet_AO": np.arange(1), "outlet_PA": np.arange(1)},
        nodes=pos,
        rows=lambda surface: np.zeros((0, 3), int),
    )
    tgt = SimpleNamespace(meta={"canonical_ml": {}}, blood=None)
    return TP.match(tpl, tgt, pos)


@pytest.mark.parametrize("distance", [9.5, 29.9, 31.0, 38.3, 44.0])
def test_named_caval_cut_matches_up_to_the_named_gate(monkeypatch, distance):
    record = _cava_match(monkeypatch, [("inferior_vena_cava", distance, 10.0)])
    assert "IVC" not in record["unmatched_template_stubs"]
    match = record["matches"]["IVC"]
    assert match["cut_name"] == "inferior_vena_cava"
    assert match["gate_mm"] == 45.0
    assert match["distance_after_similarity_mm"] == pytest.approx(distance)
    assert not record["unrepresented_target"]


def test_named_caval_cut_beyond_the_named_gate_stays_unmatched_and_recorded(monkeypatch):
    record = _cava_match(monkeypatch, [("inferior_vena_cava", 46.0, 10.0)])
    assert "IVC" in record["unmatched_template_stubs"]
    assert [u["cut"] for u in record["unrepresented_target"]] == ["inferior_vena_cava"]


def test_a_scan_margin_caval_cut_keeps_the_thirty_millimetre_gate(monkeypatch):
    record = _cava_match(monkeypatch, [("border_z-", 38.0, 10.0)])
    assert "IVC" in record["unmatched_template_stubs"]
    record = _cava_match(monkeypatch, [("border_z-", 29.0, 10.0)])
    assert record["matches"]["IVC"]["gate_mm"] == 30.0


def test_the_named_caval_cut_wins_over_a_nearer_margin_cut(monkeypatch):
    record = _cava_match(
        monkeypatch, [("border_z-", 26.0, 10.0), ("inferior_vena_cava", 36.0, 10.0)]
    )
    assert record["matches"]["IVC"]["cut_name"] == "inferior_vena_cava"
    assert [u["cut"] for u in record["unrepresented_target"]] == ["border_z-"]


def test_unmatched_caval_stub_with_a_named_cut_is_sized_from_it_with_a_reason(monkeypatch):
    record = _cava_match(monkeypatch, [("inferior_vena_cava", 50.0, 12.0)])
    sized = record["unmatched_sized"]
    assert list(sized) == ["IVC"]
    assert sized["IVC"]["target_radius_mm"] == pytest.approx(12.0)
    assert sized["IVC"]["distance_after_similarity_mm"] == pytest.approx(50.0)
    assert "45 mm" in sized["IVC"]["reason"]


def test_caval_stub_without_a_usable_named_cut_is_not_sized(monkeypatch):
    # only a margin cut, and a named cut whose radius is outside the admitted ratio of the stub's
    assert _cava_match(monkeypatch, [("border_z-", 40.0, 10.0)])["unmatched_sized"] == {}
    assert _cava_match(monkeypatch, [("inferior_vena_cava", 20.0, 2.0)])["unmatched_sized"] == {}
    assert _cava_match(monkeypatch, [("inferior_vena_cava", 20.0, 10.0)])["unmatched_sized"] == {}


def test_fit_config_sizes_a_caval_stub_only_with_the_matched_stub_switches():
    # the sizing of an unmatched stub reuses the matched stubs' switches: off by default
    cfg = F.FitConfig()
    assert cfg.w_port_size == 0.0 and not cfg.stub_pose_matched
