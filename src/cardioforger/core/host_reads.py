"""Batched device-to-host reads for reporting and deferred host output.

``batched_tolist(tensors)`` equals ``[t.detach().cpu().tolist() for t in tensors]``
value for value (same dtypes, exact copies) but performs one transfer and one
stream synchronization per (device, dtype) group instead of one per tensor.

``DeferredOutput`` holds at most one host-only output task (the beat-record append
of an accepted step) and runs it later, at a point where the host would otherwise
wait for queued GPU work. The task's inputs are host copies made at the accepted
step, so the written record is unchanged; only when the host work runs moves.
"""

import torch


def batched_tolist(tensors):
    """Python values of ``tensors`` (list) with one D2H copy per device/dtype group."""
    out = [None] * len(tensors)
    groups = {}
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("batched_tolist expects tensors")
        if tensor.device.type == "cpu":
            out[index] = tensor.detach().tolist()
        else:
            groups.setdefault((tensor.device, tensor.dtype), []).append(index)
    for indices in groups.values():
        parts = [tensors[i].detach().reshape(-1) for i in indices]
        host = torch.cat(parts).cpu() if len(parts) > 1 else parts[0].cpu()
        offset = 0
        for i, part in zip(indices, parts, strict=True):
            count = part.numel()
            out[i] = host[offset : offset + count].reshape(tensors[i].shape).tolist()
            offset += count
    return out


def batched_tree(mapping):
    """``{key: value.detach().cpu().tolist() if tensor else value}`` with batched reads."""
    keys = [key for key, value in mapping.items() if isinstance(value, torch.Tensor)]
    values = batched_tolist([mapping[key] for key in keys])
    result = dict(mapping)
    result.update(zip(keys, values, strict=True))
    return result


class DeferredOutput:
    """One pending host-output task, run late on a side CUDA stream."""

    def __init__(self, device=None):
        self.pending = None
        self.error = None
        self.stream = (
            torch.cuda.Stream(device=device)
            if device is not None and torch.device(device).type == "cuda"
            else None
        )

    def submit(self, work):
        self.flush()  # keep the record order: never more than one step pending
        self.pending = work

    def run(self):
        """Run the pending task now; keep (do not raise) its error for ``flush``."""
        work, self.pending = self.pending, None
        if work is None:
            return
        try:
            if self.stream is None:
                work()
            else:
                # Output-only GPU helpers (shell registration) upload host inputs and
                # must not queue behind the solver stream: their host reads would wait
                # for its whole backlog. Tasks therefore take host inputs only.
                with torch.cuda.stream(self.stream):
                    work()
        except BaseException as error:  # re-raised at the output boundary by flush()
            self.error = error

    def flush(self):
        self.run()
        if self.error is not None:
            error, self.error = self.error, None
            raise error
