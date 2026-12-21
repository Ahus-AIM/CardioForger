"""Certified streaming selection against the complete dense Torch calculation."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA vertex-search control")


def test_incident_triangle_proof_preserves_order_sensitive_ties():
    import itertools

    from cardioforger.imaging.scene.query_fused import (
        incident_order_safe,
        nearest_incident,
    )

    generator = torch.Generator(device="cuda:0").manual_seed(759)
    triangles = torch.rand((8, 3, 3), generator=generator, device="cuda:0", dtype=torch.float64)
    triangles[1] = triangles[0]
    triangles[2:] += 10
    points = triangles[0].mean(0)[None].repeat(33, 1)
    near = torch.arange(4, device="cuda:0").repeat(len(points), 1)
    incident = torch.tensor([[0, 4], [1, 5], [2, 6], [3, 7]], device="cuda:0")
    membership = torch.ones(len(points), dtype=torch.bool, device="cuda:0")
    unknown = torch.zeros_like(membership)
    winners = set()
    for order in itertools.permutations(range(4)):
        indices = near[:, order].contiguous()
        actual = nearest_incident(points, triangles, indices, incident)
        assert not incident_order_safe(
            points, triangles, indices, incident, membership, unknown
        ).any()
        winners.add(int(actual[0][0]))
    assert winners == {0, 1}  # Unordered sets alone must not change first-candidate ties.
    assert incident_order_safe(points, triangles, near, incident, membership, membership).all()
    assert not incident_order_safe(points, triangles, near, incident, unknown, membership).any()
    triangles[1] += 1
    for order in ((0, 1, 2, 3), (3, 2, 1, 0)):
        assert incident_order_safe(
            points, triangles, near[:, order].contiguous(), incident, membership, unknown
        ).all()


@pytest.mark.parametrize("count", [0, 1023, 1024, 1025, 8193])
@pytest.mark.parametrize("density", ["none", "sparse", "all"])
def test_compact_order_proof_keeps_sparse_dense_and_partial_tiles(count, density, monkeypatch):
    from cardioforger.imaging.scene.query_fused import incident_order_safe

    generator = torch.Generator(device="cuda:0").manual_seed(861)
    triangles = torch.rand((8, 3, 3), generator=generator, device="cuda:0", dtype=torch.float64)
    triangles[1] = triangles[0]
    triangles[2:] += 10
    points = triangles[0].mean(0)[None].repeat(count, 1)
    points[1::2] += 12
    near = torch.arange(4, device="cuda:0").repeat(count, 1)
    incident = torch.tensor([[0, 4], [1, 5], [2, 6], [3, 7]], device="cuda:0")
    membership = torch.ones(count, dtype=torch.bool, device="cuda:0")
    known = torch.ones_like(membership)
    if density == "all":
        known.zero_()  # A complete 1024-row queue must fit, without overflow.
    else:
        if density == "sparse":
            known[::17] = False
        membership[::19] = False
        near[~membership] = -1  # Invalid rows must not dereference incident faces.
    inputs = (points, triangles, near, incident, membership, known)
    before = tuple(x.clone() for x in inputs)
    if count == 8193:
        from cardioforger.imaging.scene import query_fused

        launch = query_fused._launch

        def single_block(name, work, like, args, **kwargs):
            # Exercise repeated shared-queue reuse without allocating millions
            # of rows merely to reach the production grid-size cap.
            return launch(
                name, 1 if name == "incident_order_safe_compact" else work, like, args, **kwargs
            )

        monkeypatch.setattr(query_fused, "_launch", single_block)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reference = incident_order_safe(*inputs, compact=False)
        actual = incident_order_safe(*inputs, compact=True)
    stream.synchronize()
    assert torch.equal(actual, reference)
    assert all(torch.equal(x, y) for x, y in zip(inputs, before, strict=True))
    if density == "none":
        assert torch.equal(actual, membership)
