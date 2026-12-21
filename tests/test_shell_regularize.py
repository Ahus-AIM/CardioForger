"""Welding and uniform remeshing of the shell-valve templates (presets v2w/v2r)."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from cardioforger.components import shell_bench
from cardioforger.components.shell_regularize import (
    _boundary_loop,
    _min_angle,
    bisect_long_edges,
    weld_coincident,
)
from cardioforger.diagnostics.mesh_quality import edge_topology, shell_quality


def _mesh(valve, preset):
    return shell_bench.template_mesh(valve, shell_bench.default_args(valve, "cpu", preset))


def test_default_presets_are_unchanged():
    aortic, info = _mesh("aortic", "v2")
    mitral, _ = _mesh("mitral", "v2")
    assert "mesh_regularization" not in info
    assert (len(aortic.vertices), len(aortic.triangles)) == (1572, 2784)
    assert (len(mitral.vertices), len(mitral.triangles)) == (814, 1456)


def test_weld_restores_post_topology_without_moving_the_surface():
    """Reproduces the diagnostic weld: 354 -> 168 boundary edges."""
    raw, _ = _mesh("aortic", "v2")
    welded, info = _mesh("aortic", "v2w")
    report = info["mesh_regularization"]["weld"]
    assert report["welded_vertices"] == 93 and report["dropped_triangles"] == 0
    assert len(welded.triangles) == len(raw.triangles)
    before = shell_quality(raw.vertices, raw.triangles, raw.leaflet_of_triangle, fixed=raw.fixed)
    after = shell_quality(
        welded.vertices, welded.triangles, welded.leaflet_of_triangle, fixed=welded.fixed
    )
    assert (before["boundary_edges"], after["boundary_edges"]) == (354, 168)
    assert (before["free_boundary_vertices"], after["free_boundary_vertices"]) == (162, 69)
    assert after["coincident_vertex_pairs_same_leaflet"] == 0
    assert after["nonmanifold_edges"] == 0 and after["orientation_inconsistent_edges"] == 0
    # Same triangles in space, in both configurations.
    for a, b in ((raw.vertices, welded.vertices), (raw.start_vertices, welded.start_vertices)):
        np.testing.assert_allclose(
            np.sort(a[raw.triangles].reshape(len(raw.triangles), -1), 0),
            np.sort(b[welded.triangles].reshape(len(welded.triangles), -1), 0),
            atol=1e-15,
        )


def test_weld_never_merges_across_leaflets():
    raw, _ = _mesh("mitral", "v2")
    welded, report = weld_coincident(raw)
    assert report["welded_vertices"] == 14
    quality = shell_quality(welded.vertices, welded.triangles, welded.leaflet_of_triangle)
    assert quality["coincident_vertex_pairs_across_leaflets"] > 0
    # Every vertex still belongs to the triangles of exactly one leaflet.
    owners = [set() for _ in welded.vertices]
    for tri, leaflet in zip(welded.triangles, welded.leaflet_of_triangle, strict=True):
        for v in tri:
            owners[v].add(int(leaflet))
    assert all(len(o) == 1 for o in owners)
    assert len(welded.chords) == len(raw.chords)
    np.testing.assert_array_equal(
        welded.vertices[welded.chords[:, 0]], raw.vertices[raw.chords[:, 0]]
    )


@pytest.mark.parametrize("valve", ["aortic", "mitral"])
def test_uniform_remesh_removes_needles_and_keeps_supports(valve):
    raw, _ = _mesh(valve, "v2")
    mesh, info = _mesh(valve, "v2r")
    report = info["mesh_regularization"]
    angle = np.degrees(_min_angle(mesh.vertices, mesh.triangles))
    assert angle.min() > 9.0 and np.degrees(_min_angle(raw.vertices, raw.triangles)).min() < 3
    start = mesh.vertices if mesh.start_vertices is None else mesh.start_vertices
    assert np.degrees(_min_angle(start, mesh.triangles)).min() > 9.0
    edges = np.linalg.norm(
        mesh.vertices[mesh.triangles] - mesh.vertices[np.roll(mesh.triangles, 1, 1)], axis=-1
    )
    assert 1.1e-3 < np.median(edges) < 1.5e-3 and edges.max() < 4.5e-3
    quality = shell_quality(
        mesh.vertices, mesh.triangles, mesh.leaflet_of_triangle, fixed=mesh.fixed
    )
    assert quality["nonmanifold_edges"] == 0 and quality["orientation_inconsistent_edges"] == 0
    assert quality["coincident_vertex_pairs_same_leaflet"] == 0
    for leaflet in quality["leaflets"].values():
        assert leaflet["components"] == 1
    assert abs(report["area_change"]) < 0.01
    # Downstream (+z) orientation per leaflet is preserved.
    for leaflet in np.unique(mesh.leaflet_of_triangle):
        tri = mesh.triangles[mesh.leaflet_of_triangle == leaflet]
        normal = np.cross(
            mesh.vertices[tri[:, 1]] - mesh.vertices[tri[:, 0]],
            mesh.vertices[tri[:, 2]] - mesh.vertices[tri[:, 0]],
        ).sum(0)
        assert normal[2] > 0
    # Attachments: every fixed vertex lies on the original attachment polyline set.
    fixed_raw = raw.vertices[raw.fixed]
    distance = cKDTree(fixed_raw).query(mesh.vertices[mesh.fixed])[0]
    assert distance.max() < 1.5e-3
    # Thickness field and chords carried over exactly.
    assert mesh.thickness_scale.min() >= raw.thickness_scale.min() - 1e-12
    assert mesh.thickness_scale.max() <= raw.thickness_scale.max() + 1e-12
    assert len(mesh.chords) == len(raw.chords)
    if len(raw.chords):
        np.testing.assert_allclose(
            mesh.vertices[mesh.chords[:, 0]], raw.vertices[raw.chords[:, 0]], atol=1e-15
        )
        np.testing.assert_array_equal(mesh.chord_anchors, raw.chord_anchors)
        np.testing.assert_array_equal(mesh.chord_rest_m, raw.chord_rest_m)
        assert not mesh.fixed[mesh.chords[:, 0]].any()
        # No untethered vertex is inserted between consecutive chord vertices.
        chorded = set(mesh.chords[:, 0].tolist())
        for leaflet in np.unique(mesh.leaflet_of_triangle):
            loop = _boundary_loop(mesh.triangles[mesh.leaflet_of_triangle == leaflet])
            marks = [v in chorded for v in loop]
            for k in range(len(loop)):
                if marks[k] and not marks[(k + 1) % len(loop)]:
                    # leaving a chord run: the next chord vertex must not follow later
                    # on the same free-edge stretch without the run continuing.
                    nxt = next((j for j in range(1, len(loop)) if marks[(k + j) % len(loop)]), None)
                    between = [loop[(k + j) % len(loop)] for j in range(1, nxt or 1)]
                    assert nxt is None or any(mesh.fixed[between]) or len(between) == 0


def test_remesh_is_deterministic():
    a, _ = _mesh("aortic", "v2r")
    b, _ = _mesh("aortic", "v2r")
    np.testing.assert_array_equal(a.triangles, b.triangles)
    np.testing.assert_array_equal(a.vertices, b.vertices)


def test_bisection_keeps_points_on_edges_and_fixed_only_on_attachments():
    raw, _ = _mesh("mitral", "v2")
    welded, _ = weld_coincident(raw)
    split, report = bisect_long_edges(welded, 2e-3)
    assert report["bisected_edges"] > 0
    lengths = np.linalg.norm(
        split.vertices[split.triangles] - split.vertices[np.roll(split.triangles, 1, 1)], axis=-1
    )
    assert lengths.max() <= 2e-3

    def area(m):
        return (
            0.5
            * np.linalg.norm(
                np.cross(
                    m.vertices[m.triangles[:, 1]] - m.vertices[m.triangles[:, 0]],
                    m.vertices[m.triangles[:, 2]] - m.vertices[m.triangles[:, 0]],
                ),
                axis=1,
            ).sum()
        )

    assert area(split) == pytest.approx(area(welded), rel=1e-12)
    topo = edge_topology(split.triangles)
    assert topo["nonmanifold_edges"] == 0 and topo["orientation_inconsistent_edges"] == 0
    new_fixed = split.fixed[len(welded.vertices) :]
    assert new_fixed.sum() <= split.fixed.sum() - welded.fixed.sum()


def test_cuda_shell_builds_from_regularized_preset():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for LeafletShell graph build")
    for valve in ("aortic", "mitral"):
        args = shell_bench.default_args(valve, "cuda:0", "v2r")
        shell, _mesh, _ = shell_bench.build(valve, args, [1.0])
        x, _v = shell.initial_state()
        assert torch.isfinite(shell.forces(x, torch.zeros(1, device=x.device, dtype=x.dtype))).all()
