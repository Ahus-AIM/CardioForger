"""Neighbour-list rule of the native wall: a query whose candidate certificate is spent is rebuilt
by the exact search at its current position and then equals the dense search; a query inside its
margin is not touched."""

import numpy as np
import pytest
import torch

from cardioforger.components.shell_wall_contact import NativeShellWall


def subdivide(vertices, faces, cache, refined):
    def midpoint(a, b):
        key = tuple(sorted((a, b)))
        if key not in cache:
            m = vertices[a] + vertices[b]
            vertices.append(m / np.linalg.norm(m))
            cache[key] = len(vertices) - 1
        return cache[key]

    for a, b, c in faces:
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        refined += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return refined


def inward_sphere(radius=0.01, levels=2):
    """Closed octahedron subdivided ``levels`` times, projected to a sphere, inward winding."""
    vertices = [
        np.array(p, float)
        for p in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    ]
    faces = [
        (0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
        (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5),
    ]  # fmt: skip
    for _ in range(levels):
        cache, refined = {}, []
        faces = subdivide(vertices, faces, cache, refined)
    v = radius * np.array(vertices)
    f = np.array(faces)
    outward = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()
    return v, (f[:, ::-1] if outward > 0 else f)


DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def make_wall(device, backend, candidates=6, queries=5):
    vertices, faces = inward_sphere()
    wall = NativeShellWall(
        vertices,
        faces,
        np.ones(len(faces), bool),
        device=device,
        dtype=torch.float64,
        node_count=queries,
        candidates=candidates,
    )
    if backend != "reference":
        pytest.importorskip("cupy")
        wall.set_execution_backend(backend)
    return wall


BACKENDS = [("cpu", "reference"), ("cuda:0", "reference"), ("cuda:0", "static_closest_cached")]


def queries(device):
    """Five nodes inside the sphere, 0.5 to 1.5 mm from the wall, spread in direction."""
    rng = np.random.default_rng(3)
    d = rng.normal(size=(5, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    r = np.array([0.0085, 0.009, 0.0092, 0.0088, 0.0095])[:, None]
    return torch.tensor((r * d)[None], dtype=torch.float64, device=device)


def skip_unavailable(device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")


@pytest.mark.parametrize(("device", "backend"), BACKENDS)
def test_spent_certificate_is_rebuilt_and_equals_the_dense_search(device, backend):
    skip_unavailable(device)
    wall = make_wall(device, backend)
    x0 = queries(device)
    wall.update_candidates(x0)
    # Drive query 0 around the sphere, far past half its margin.
    x1 = x0.clone()
    angle = 1.3
    c, s = np.cos(angle), np.sin(angle)
    rotation = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float64, device=device)
    x1[0, 0] = rotation @ x0[0, 0]
    wall.accumulate_motion(x0, x1, 1e-5)
    assert bool(wall.exhausted()[0, 0])
    assert not bool(wall.exhausted()[0, 1:].any())
    stale = wall._pairs(x1)
    dense = wall._pairs(x1, dense=True)
    assert not torch.equal(stale[2][0, 0], dense[2][0, 0])  # the old candidates miss the face
    before = {k: t.clone() for k, t in wall.state_dict().items()}
    assert wall.rebuild_exhausted(x1) == 1
    signed, normal, ids, weights = wall._pairs(x1)
    dense = wall._pairs(x1, dense=True)
    assert torch.equal(signed, dense[0]) and torch.equal(ids, dense[2])
    assert torch.equal(normal, dense[1]) and torch.equal(weights, dense[3])
    assert wall.candidate_coverage()
    assert float(wall.path_bound[0, 0]) == 0
    # The other queries are untouched, bit for bit.
    after = wall.state_dict()
    for name in ("candidates", "margin", "path_bound", "start_distance", "start_inside"):
        assert torch.equal(after[name][:, 1:], before[name][:, 1:]), name
    # Nothing is left to rebuild.
    assert wall.rebuild_exhausted(x1) == 0


@pytest.mark.parametrize(("device", "backend"), BACKENDS)
def test_query_within_its_margin_takes_the_unchanged_path(device, backend):
    skip_unavailable(device)
    wall = make_wall(device, backend)
    x0 = queries(device)
    wall.update_candidates(x0)
    margin = wall.margin.clone()
    step = 0.2 * float(margin.min())  # path well under half the smallest margin
    x1 = x0.clone()
    x1[..., 2] += step
    wall.accumulate_motion(x0, x1, 1e-5)
    assert not bool(wall.exhausted().any())
    before = {k: t.clone() for k, t in wall.state_dict().items()}
    assert wall.rebuild_exhausted(x1) == 0
    after = wall.state_dict()
    for name, value in before.items():
        assert torch.equal(after[name], value), name
    assert wall.candidate_coverage()


@pytest.mark.parametrize("device", DEVICES)
def test_dense_wall_has_nothing_to_rebuild(device):
    wall = make_wall(device, "reference", candidates=None)
    x0 = queries(device)
    wall.update_candidates(x0)
    wall.accumulate_motion(x0, x0 + 0.01, 1e-5)
    assert not bool(wall.exhausted().any()) and wall.rebuild_exhausted(x0 + 0.01) == 0
