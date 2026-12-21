"""Batched host reads and the deferred output holder."""

import pytest
import torch

from cardioforger.core.host_reads import (
    DeferredOutput,
    batched_tolist,
    batched_tree,
)


def _tensors(device):
    return [
        torch.tensor(1.25, dtype=torch.float64, device=device),
        torch.arange(6, dtype=torch.float64, device=device).reshape(2, 3) / 7,
        torch.tensor([True, False], device=device),
        torch.tensor(3, dtype=torch.int64, device=device),
        torch.ones(2, 3, dtype=torch.float64, device=device).T,  # non-contiguous
        torch.tensor([0.1, float("nan"), float("inf")], dtype=torch.float32, device=device),
        torch.zeros(0, dtype=torch.float64, device=device),
        torch.tensor(False, device=device),
    ]


def _same(a, b):
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_same, a, b))
    if type(a) is not type(b):
        return False
    return a == b or (a != a and b != b)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_batched_tolist_equals_individual_reads(device):
    tensors = _tensors(device)
    expected = [t.detach().cpu().tolist() for t in tensors]
    assert _same(batched_tolist(tensors), expected)
    tree = {"a": tensors[0], "b": 4, "c": tensors[2], "d": "text", "e": tensors[5]}
    reference = {
        k: v.detach().cpu().tolist() if isinstance(v, torch.Tensor) else v for k, v in tree.items()
    }
    result = batched_tree(tree)
    assert list(result) == list(reference)
    assert all(_same(result[k], reference[k]) for k in tree)


def test_deferred_output_keeps_order_and_reraises():
    log = []
    holder = DeferredOutput()
    holder.submit(lambda: log.append(1))
    holder.submit(lambda: log.append(2))  # flushes the first one before queuing
    assert log == [1]
    holder.run()
    holder.run()  # nothing pending
    assert log == [1, 2]

    def fail():
        raise RuntimeError("writer failed")

    holder.submit(fail)
    holder.run()  # inside a step: the error is kept, not raised
    with pytest.raises(RuntimeError, match="writer failed"):
        holder.flush()  # at the output boundary
    holder.flush()  # error consumed
