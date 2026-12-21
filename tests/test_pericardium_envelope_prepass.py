"""Bounded nearest ownership preserves the original continuous envelope query."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cardioforger.anatomy import pericardium as owner
from cardioforger.anatomy.pericardium import ContinuousEnvelope, ReferenceSpec


def original_query(envelope, indices):
    """Original operator, including full selected FP64/sample batches."""
    arrays = {
        name: torch.as_tensor(
            np.ascontiguousarray(getattr(envelope, name)),
            device=indices.device,
            dtype=(
                torch.int32
                if name == "background"
                else torch.bool
                if name == "eligible"
                else torch.float32
            ),
        )
        for name in ("background", "eligible", "level_mm", "fluid_weight")
    }
    q = indices.double() - indices.new_tensor(envelope.low)
    shape = q.new_tensor(envelope.background.shape)
    inside = ((q >= -0.5) & (q < shape - 0.5)).all(-1)
    cell = torch.minimum(torch.floor(q + 0.5).long().clamp_min(0), (shape - 1).long())
    base = arrays["background"][cell[:, 0], cell[:, 1], cell[:, 2]].long()
    allowed = inside & arrays["eligible"][cell[:, 0], cell[:, 1], cell[:, 2]].bool()
    result = torch.where(inside, base, 65535)
    if bool(allowed.any()):
        low = envelope.low if envelope.level_low is None else envelope.level_low
        xyz = (
            indices[allowed].double() @ indices.new_tensor(envelope.query_matrix).double()
            + indices.new_tensor(envelope.query_offset).double()
            - indices.new_tensor(low)
        )
        n = xyz.new_tensor(envelope.level_mm.shape)
        grid = (2 * xyz / (n - 1) - 1)[:, [2, 1, 0]].float().reshape(1, 1, 1, -1, 3)
        values = [
            F.grid_sample(
                arrays[name].float()[None, None],
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).flatten()
            for name in ("level_mm", "fluid_weight")
        ]
        level, fluid = values[0], values[1] * envelope.fluid_scale_mm
        current = result[allowed]
        current = torch.where(level < 0, 2001, current)
        current = torch.where((level >= 0) & (level < fluid), 2002, current)
        current = torch.where(
            (level >= fluid) & (level < fluid + envelope.spec.sac_mm), 2003, current
        )
        result[allowed] = current
    return result


@pytest.fixture(params=["cpu", "cuda:0"])
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def envelope_fixture(eligibility, transformed):
    raw = np.arange(36, dtype=np.uint16).reshape(4, 3, 3)
    raw[0, 0, 0], raw[1, 1, 1] = 40000, 65535
    eligible = np.ones(raw.shape, bool)
    if eligibility == "none":
        eligible[:] = False
    elif eligibility == "sparse":
        eligible = (np.indices(raw.shape).sum(0) % 3 == 0) & (raw != 65535)
    low = np.array([2.0, -3.0, 5.0])
    level = (np.indices((9, 7, 8))[0] * 0.25 - 0.5).astype(np.float32)
    return ContinuousEnvelope(
        raw,
        eligible,
        level,
        np.full(level.shape, 0.75, np.float32),
        low,
        1.0,
        0.25,
        ReferenceSpec(sac_mm=0.25),
        level_low=np.array([-1.0, 0.5, 1.0]) if transformed else low,
        query_matrix=(
            np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
            if transformed
            else np.eye(3)
        ),
        query_offset=np.array([1.0, -2.0, 0.25]) if transformed else np.zeros(3),
    )


def check_exact_query(envelope, points, monkeypatch):
    before = points.clone()
    calls = []
    sample = F.grid_sample

    def capture(field, grid, **kwargs):
        calls.append((tuple(field.shape), grid.detach().clone(), kwargs))
        return sample(field, grid, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(F, "grid_sample", capture)
        expected = original_query(envelope, points)
        reference_calls = calls.copy()
        calls.clear()
        actual = envelope.torch_query(points)
    assert actual.dtype == torch.long and actual.device == points.device
    assert torch.equal(actual, expected)
    assert torch.equal(points, before)
    assert len(calls) == len(reference_calls)
    for (shape, grid, options), (ref_shape, ref_grid, ref_options) in zip(
        calls, reference_calls, strict=True
    ):
        assert shape == ref_shape and options == ref_options
        assert grid.dtype == ref_grid.dtype and grid.shape == ref_grid.shape
        assert torch.equal(grid, ref_grid)  # Same selected order and full @/sample batch.
    return actual


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("eligibility", ["none", "sparse", "all"])
@pytest.mark.parametrize("transformed", [False, True])
def test_original_ownership_interpolation_and_coverage(
    device, dtype, eligibility, transformed, monkeypatch
):
    envelope = envelope_fixture(eligibility, transformed)
    centres = np.array(list(np.ndindex(envelope.background.shape)), dtype=np.float64)
    # Adjacent representable global coordinates at coverage/nearest-cell limits.
    edges = []
    scalar = np.float32 if dtype == torch.float32 else np.float64
    for axis, size in enumerate(envelope.background.shape):
        for boundary in (-0.5, 0.5, size - 0.5):
            boundary = scalar(envelope.low[axis] + boundary)
            for value in (
                np.nextafter(boundary, scalar(-np.inf)),
                boundary,
                np.nextafter(boundary, scalar(np.inf)),
            ):
                point = envelope.low.copy()
                point[axis] = value
                edges.append(point)
    points = torch.tensor(
        np.concatenate((centres + envelope.low, edges)), dtype=dtype, device=device
    )
    monkeypatch.setattr(owner, "_TORCH_OWNER_CHUNK", 7)
    actual = check_exact_query(envelope, points, monkeypatch)
    if eligibility == "none":
        assert actual[0].item() == 40000
        assert actual[13].item() == 65535


@pytest.mark.parametrize("boundary", [0.0, 0.25, 0.5])
def test_thin_film_thresholds_and_adjacent_float32_values(device, boundary, monkeypatch):
    values = np.array(
        [
            np.nextafter(np.float32(boundary), np.float32(-np.inf)),
            boundary,
            np.nextafter(np.float32(boundary), np.float32(np.inf)),
        ],
        dtype=np.float32,
    )
    # Query source nodes exactly, so independent expected labels isolate the
    # strict fat/fluid/sac predicates from interpolation-coordinate rounding.
    level = np.broadcast_to(values[:, None, None], (3, 3, 3)).copy()
    envelope = ContinuousEnvelope(
        np.full(level.shape, 40000, np.uint16),
        np.ones(level.shape, bool),
        level,
        np.ones(level.shape, np.float32),
        np.zeros(3),
        1.0,
        0.25,
        ReferenceSpec(sac_mm=0.25),
    )
    points = torch.tensor([[0, 1, 1], [1, 1, 1], [2, 1, 1]], dtype=torch.float64, device=device)
    monkeypatch.setattr(owner, "_TORCH_OWNER_CHUNK", 2)
    actual = check_exact_query(envelope, points, monkeypatch)
    expected = {0.0: [2001, 2002, 2002], 0.25: [2002, 2003, 2003], 0.5: [2003, 40000, 40000]}
    assert actual.tolist() == expected[boundary]


@pytest.mark.parametrize("count", [0, 6, 7, 8, 15])
def test_empty_chunk_boundaries_and_tail(device, count, monkeypatch):
    envelope = envelope_fixture("sparse", True)
    points = torch.tensor(envelope.low, device=device).expand(count, 3).clone()
    monkeypatch.setattr(owner, "_TORCH_OWNER_CHUNK", 7)
    check_exact_query(envelope, points, monkeypatch)


def test_production_prepass_scratch_is_bounded(device, monkeypatch):
    envelope = envelope_fixture("none", False)
    count = owner._TORCH_OWNER_CHUNK + 3
    points = torch.tensor(envelope.low, device=device).expand(count, 3).clone()
    expected = original_query(envelope, points)
    sizes = []
    floor = torch.floor

    def record(value):
        sizes.append(len(value))
        return floor(value)

    monkeypatch.setattr(torch, "floor", record)
    assert torch.equal(envelope.torch_query(points), expected)
    assert sizes == [owner._TORCH_OWNER_CHUNK, 3]
