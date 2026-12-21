"""Fused scene geometry against the unchanged Torch candidate search."""

import pytest
import torch

from cardioforger.imaging.scene.paint import closest_point_barycentric

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scene query control")


def reference(points, triangles, near, incident):
    cand = incident[near].reshape(len(points), -1)
    safe = cand.clamp(min=0)
    a, b, c = (triangles[safe][:, :, i] for i in range(3))
    w = closest_point_barycentric(points[:, None], a, b, c, backend="torch")
    q = w[..., 0:1] * a + w[..., 1:2] * b + w[..., 2:3] * c
    d2 = ((points[:, None] - q) ** 2).sum(-1).masked_fill(cand < 0, float("inf"))
    best = d2.argmin(1)
    rows = torch.arange(len(points), device=points.device)
    return safe[rows, best], w[rows, best], d2[rows, best].sqrt()


@pytest.mark.parametrize("translated", [False, True])
def test_nearest_candidates_match_reference_including_ties_and_stream(translated):
    from cardioforger.imaging.scene.query_fused import nearest_incident

    device = "cuda:0"
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        generator = torch.Generator(device=device).manual_seed(623)
        triangles = torch.randn(120, 3, 3, dtype=torch.float64, device=device, generator=generator)
        points = torch.randn(1027, 3, dtype=torch.float64, device=device, generator=generator)
        if translated:
            triangles = triangles * 0.001 + 0.15
            points = points * 0.001 + 0.15
        incident = torch.randint(120, (80, 11), device=device, generator=generator)
        incident[:, -3:] = -1
        # Repeated triangles preserve the first candidate, including exact on-vertex queries.
        incident[0] = 5
        near = torch.randint(80, (len(points), 4), device=device, generator=generator)
        near[:3] = 0
        points[:3] = triangles[5]
        original = tuple(t.clone() for t in (points, triangles, near, incident))
        expected = reference(points, triangles, near, incident)
        actual = nearest_incident(points, triangles, near, incident)
        assert torch.equal(actual[0], expected[0])
        torch.testing.assert_close(actual[1], expected[1], rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(actual[2], expected[2], rtol=1e-13, atol=1e-15)
        for value, before in zip((points, triangles, near, incident), original, strict=True):
            assert torch.equal(value, before)
        empty = nearest_incident(points[:0], triangles, near[:0], incident)
        assert [tuple(t.shape) for t in empty] == [(0,), (0, 3), (0,)]
    stream.synchronize()


@pytest.mark.parametrize("shift", [0.0, 0.173])
def test_fused_cavity_parity_matches_reference_with_reversed_faces(shift):
    from imaging_support import hollow_block

    from cardioforger.imaging.scene.solids import cavity_contains

    points, _, _, cavity = hollow_block(n=4, size_m=0.08, core=(1, 3))
    triangles = torch.as_tensor(points[cavity], dtype=torch.float64, device="cuda:0")
    generator = torch.Generator(device="cuda:0").manual_seed(23)
    query = torch.rand(2051, 3, dtype=torch.float64, device="cuda:0", generator=generator) * 0.1
    # Include projected vertices, diagonals and interior/exterior x along those rays.
    query[:3] = query.new_tensor([[0.04] * 3, [0.01, 0.04, 0.04], [0.07, 0.04, 0.04]])
    query, triangles = query + shift, triangles + shift
    for tri in (triangles, triangles[:, [0, 2, 1]]):
        expected = cavity_contains(query, tri, backend="torch")
        assert torch.equal(cavity_contains(query, tri, backend="fused"), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("broadcast", [False, True])
def test_fused_barycentric_matches_original_regions_and_strided_inputs(dtype, broadcast):
    generator = torch.Generator(device="cuda:0").manual_seed(72)
    tri = torch.randn(513, 3, 3, dtype=dtype, device="cuda:0", generator=generator)
    points = torch.randn(513, 3, dtype=dtype, device="cuda:0", generator=generator)
    points[:3] = tri[0]
    a, b, c = tri.unbind(1)  # deliberately strided
    if broadcast:
        points = points[:19, None]
        a, b, c = a[None], b[None], c[None]
    actual = closest_point_barycentric(points, a, b, c, backend="fused")
    expected = closest_point_barycentric(points, a, b, c, backend="torch")
    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-6 if dtype == torch.float32 else 1e-13,
        atol=2e-6 if dtype == torch.float32 else 1e-13,
    )
