"""Prepared categorical material lookup with a grouped, graph-fresh transpose.

Ownership is an explicitly discrete source input, not differentiable anatomy.
Only indices are cached. Grouped partial sums avoid millions of competing
gradient atomics into the small material table; changing parameters always builds
a fresh graph. Continuous geometry uses separate density/attachment operators.
"""

import torch


class _Lookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, ids, blocks, block_roles, role_count):
        ctx.save_for_backward(blocks, block_roles)
        ctx.role_count = role_count
        return values[ids]

    @staticmethod
    def backward(ctx, gradient):
        blocks, block_roles = ctx.saved_tensors
        flat = gradient.reshape(-1, gradient.shape[-1])
        padded = torch.cat((flat, flat.new_zeros((1, flat.shape[1]))))
        partials = padded[blocks].sum(1)
        result = flat.new_zeros((ctx.role_count, flat.shape[1]))
        result = result.index_add(0, block_roles, partials)
        return result, None, None, None, None


class RoleLookup:
    """Owned integer role map; callable on a fresh ``(roles, parameters)`` tensor.

    Construct after topology/ownership checks, not inside a timed fitting iteration.
    ``backend='torch'`` retains ordinary gather/atomic autograd as an independent reference. This
    cache never accepts moving anatomy as fixed.
    """

    def __init__(self, role_ids, role_count, *, block_size=1024):
        if role_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("material role IDs must be integers")
        if isinstance(role_count, bool) or not isinstance(role_count, int) or role_count <= 0:
            raise ValueError("positive role count required")
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
            raise ValueError("positive block size required")
        if role_ids.numel() and (role_ids.min() < 0 or role_ids.max() >= role_count):
            raise ValueError("material role ID outside table")
        self._ids = role_ids.detach().clone().long()
        self.role_count = role_count
        self.device = role_ids.device
        self.shape = role_ids.shape
        flat = self._ids.flatten()
        blocks, block_roles = [], []
        for role in range(role_count):
            rows = torch.nonzero(flat == role).flatten()
            count = (len(rows) + block_size - 1) // block_size
            if count:
                padded = torch.full(
                    (count * block_size,), len(flat), device=self.device, dtype=torch.long
                )
                padded[: len(rows)] = rows
                blocks.append(padded.reshape(count, block_size))
                block_roles.append(torch.full((count,), role, device=self.device, dtype=torch.long))
        self._blocks = (
            torch.cat(blocks)
            if blocks
            else torch.empty((0, block_size), device=self.device, dtype=torch.long)
        )
        self._block_roles = (
            torch.cat(block_roles)
            if block_roles
            else torch.empty(0, device=self.device, dtype=torch.long)
        )
        self._versions = tuple(t._version for t in (self._ids, self._blocks, self._block_roles))
        self._ready = None
        if self.device.type == "cuda":
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(self.device))

    def __call__(self, parameters, *, backend="grouped"):
        if parameters.ndim != 2 or parameters.shape[0] != self.role_count:
            raise ValueError("parameters must have shape (role_count, columns)")
        if parameters.device != self.device or not parameters.is_floating_point():
            raise ValueError("material parameters must be floating tensors on the prepared device")
        if (
            tuple(t._version for t in (self._ids, self._blocks, self._block_roles))
            != self._versions
        ):
            raise RuntimeError("prepared role ownership was mutated; rebuild RoleLookup")
        if self._ready is not None:
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self._ready)
            for value in (self._ids, self._blocks, self._block_roles):
                value.record_stream(stream)
        if backend == "torch":
            return parameters[self._ids]
        if backend != "grouped":
            raise ValueError("role lookup backend must be grouped or torch")
        return _Lookup.apply(
            parameters, self._ids, self._blocks, self._block_roles, self.role_count
        )
