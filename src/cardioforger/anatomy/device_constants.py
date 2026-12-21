"""Device copies of the constants that a query of the vessel layers reads on every call."""

from types import SimpleNamespace

import torch

_MODULE_CONSTANTS = SimpleNamespace()


def device_constant(owner, name, source, device, dtype=None):
    """``torch.as_tensor(source, dtype=dtype, device=device)``, made once per ``owner``, ``name``,
    device and dtype for as long as ``owner.<name>`` is given the same ``source`` object. The
    result is read only."""
    store = owner.__dict__.setdefault("_device_constants", {})
    key = (name, str(torch.device(device)), dtype)
    held = store.get(key)
    if held is not None and held[0] is source:
        return held[1]
    tensor = torch.as_tensor(source, dtype=dtype, device=device)
    store[key] = (source, tensor)
    return tensor


def module_table(name, source, device, dtype=None):
    """``device_constant`` of a module level table (the class codes): ``name`` tells tables of one
    module apart."""
    return device_constant(_MODULE_CONSTANTS, name, source, device, dtype)


def cupy_view(owner, name, tensor):
    """``cupy.from_dlpack(tensor)`` of a static query buffer of ``owner`` (it keeps its memory and
    is not written after it is built), made once while ``owner.<name>`` is the same tensor. Call
    it where ``cupy.from_dlpack`` was called: inside the cupy device and external stream context of
    the launch."""
    import cupy

    store = owner.__dict__.setdefault("_cupy_views", {})
    held = store.get(name)
    if held is not None and held[0] is tensor:
        return held[1]
    view = cupy.from_dlpack(tensor)
    store[name] = (tensor, view)
    return view
