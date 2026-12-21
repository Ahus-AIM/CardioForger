"""Exact modulo-two prefix with no full-sized integer prefix temporaries."""

import math

import pytest
import torch

from cardioforger.imaging.volume_cuda import cavity_prefix

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA raster prefix control")


@pytest.mark.parametrize("shape", [(7, 5, 9), (246, 246, 14), (494, 97, 99)])
def test_cavity_prefix_matches_integer_reference_on_current_stream(shape):
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        generator = torch.Generator(device="cuda:0").manual_seed(305)
        count = torch.randint(-5, 6, shape, dtype=torch.int32, device="cuda:0", generator=generator)
        before = count.clone()
        expected = (count.cumsum(0) % 2).bool()
        actual = cavity_prefix(count)
        assert torch.equal(actual, expected)
        assert torch.equal(count, before)
    stream.synchronize()


def test_large_integer_counts_and_invalid_layouts():
    count = torch.tensor(
        [2147483647, -2147483648, 2147483647, 1, 0, 2, -3], dtype=torch.int32, device="cuda:0"
    ).reshape(7, 1, 1)
    assert torch.equal(cavity_prefix(count), (count.cumsum(0) % 2).bool())
    with pytest.raises(ValueError, match="contiguous CUDA int32"):
        cavity_prefix(count.long())
    with pytest.raises(ValueError, match="contiguous CUDA int32"):
        cavity_prefix(torch.zeros(5, 3, 7, device="cuda:0", dtype=torch.int32).transpose(0, 1))


@pytest.mark.parametrize("shape", [(1, 2, 3), (7, 9, 11), (28, 31, 36)])
@pytest.mark.parametrize("dense", [False, True])
def test_proxy_conversion_matches_joint_erosion_on_current_stream(shape, dense):
    from cardioforger.imaging.volume import _erode
    from cardioforger.imaging.volume_cuda import convert_proxy_labels

    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        generator = torch.Generator(device="cuda:0").manual_seed(104)
        labels = torch.randint(
            30, 40, shape, dtype=torch.int32, device="cuda:0", generator=generator
        )
        if dense:
            labels.fill_(34)
            labels[:, ::3] = 35
        proxy = torch.isin(labels, torch.arange(34, 40, device="cuda:0"))
        before = proxy.clone()
        bands = [(34, 0.001), (35, 0.002), (39, 0.004)]
        expected = labels.clone()
        for label, band in bands:
            radius = math.ceil(band / 0.001)
            expected[_erode(proxy, radius) & (expected == label)] = 1000 + label
        convert_proxy_labels(labels, proxy, bands, 0.001, 1000)
        assert torch.equal(labels, expected)
        assert torch.equal(proxy, before)
    stream.synchronize()


def test_proxy_conversion_rejects_incompatible_layouts():
    from cardioforger.imaging.volume_cuda import convert_proxy_labels

    labels = torch.zeros((5, 3, 7), dtype=torch.int32, device="cuda:0")
    proxy = labels.bool()
    for part, occupancy in ((labels.long(), proxy), (labels, proxy.transpose(0, 1))):
        with pytest.raises(ValueError, match="contiguous CUDA int32"):
            convert_proxy_labels(part, occupancy, [(34, 0.001)], 0.001, 1000)


@pytest.mark.parametrize("elements,box", [(1, (1, 1, 1)), (8, (2, 2, 2)), (128, (4, 8, 2))])
def test_tet_relative_keeps_original_rounding_on_current_stream(elements, box):
    from cardioforger.imaging.volume import _offsets
    from cardioforger.imaging.volume_cuda import tet_relative

    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        generator = torch.Generator(device="cuda:0").manual_seed(519)
        first = torch.randint(0, 12, (elements, 3), device="cuda:0", generator=generator)
        corner = (
            torch.randn((elements, 3), dtype=torch.float64, device="cuda:0", generator=generator)
            * 0.02
        )
        before = first.clone(), corner.clone()
        index = first[:, None] + _offsets(box, "cuda:0")[None]
        expected = (((index.double() + 0.5) * 0.00075) - corner[:, None]).float()
        actual = tet_relative(first, corner, box, 0.00075)
        assert torch.equal(actual, expected)
        assert actual.stride() == expected.stride()
        assert torch.equal(first, before[0]) and torch.equal(corner, before[1])
    stream.synchronize()


@pytest.mark.parametrize("sizes", [[1, 31, 33], [3, 129, 8]])
@pytest.mark.parametrize("empty", [False, True])
def test_batched_tet_hits_keep_labels_element_ties_and_partial_words(sizes, empty):
    from cardioforger.imaging.tet_hits import TetHitCollector
    from cardioforger.imaging.volume import _element_pairs
    from cardioforger.imaging.volume_cuda import tet_scatter

    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        shape, box = (5, 6, 7), (1, 2, 3)
        expected = torch.zeros(shape, dtype=torch.int32, device="cuda:0")
        actual = torch.zeros_like(expected)
        collector = TetHitCollector(shape, "cuda:0", [n * 6 for n in sizes])
        pairs = ([], [])
        generator = torch.Generator(device="cuda:0").manual_seed(1506)
        for n in sizes:
            first = torch.zeros((n, 3), dtype=torch.int64, device="cuda:0")
            last = first + torch.tensor([0, 1, 2], device="cuda:0")
            last[::3, 2] = 1  # padded offsets must not be collected
            bary = torch.rand((n, 3, 6), device="cuda:0", generator=generator).transpose(1, 2)
            if empty:
                bary.fill_(-1)
            else:
                bary[::2].fill_(0.125)
                bary[0, 0, 0] = float("nan")
            lam0 = 1 - bary.sum(-1)
            labels = torch.arange(n, dtype=torch.int32, device="cuda:0") + 30
            tracked = torch.arange(n, device="cuda:0") % 3 != 1
            elements = torch.arange(n, device="cuda:0") + 2**40
            before = [t.clone() for t in (first, last, bary, lam0, labels, tracked, elements)]
            x, y = tet_scatter(
                expected, first, last, bary, lam0, labels, box, 1e-5, tracked, elements
            )
            pairs[0].append(x)
            pairs[1].append(y)
            mask, count = collector.reserve(first, elements, box)
            tet_scatter(
                actual,
                first,
                last,
                bary,
                lam0,
                labels,
                box,
                1e-5,
                tracked,
                elements,
                bitmask=mask,
                hit_count=count,
            )
            for value, saved in zip(
                (first, last, bary, lam0, labels, tracked, elements), before, strict=True
            ):
                torch.testing.assert_close(value, saved, rtol=0, atol=0, equal_nan=True)
        x, y = collector.finish()
        got = _element_pairs(([x], [y]), actual.device)
        want = _element_pairs(pairs, expected.device)
        assert torch.equal(actual, expected)
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
        with pytest.raises(ValueError, match="already finished"):
            collector.finish()
    stream.synchronize()


def test_batched_tet_hits_reject_incomplete_or_changed_chunks():
    from cardioforger.imaging.tet_hits import TetHitCollector

    with pytest.raises(ValueError, match="INT32_MAX"):
        TetHitCollector((2, 2, 2), "cuda:0", [2**31])
    collector = TetHitCollector((2, 2, 2), "cuda:0", [1])
    first = torch.zeros((1, 3), dtype=torch.int64, device="cuda:0")
    elements = torch.ones(1, dtype=torch.int64, device="cuda:0")
    with pytest.raises(ValueError, match="incomplete"):
        collector.finish()
    with pytest.raises(ValueError, match="candidate count"):
        collector.reserve(first, elements, (2, 1, 1))
    empty = TetHitCollector((2, 2, 2), "cuda:0", [])
    assert all(t.numel() == 0 for t in empty.finish())
