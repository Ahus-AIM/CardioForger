"""Stream-safe point-texture Joseph coefficients with bounded numerical admission.

The original CUDA path handles unsupported arithmetic and memory admission.
Resource retirement follows CUDA events on every stream that used the texture.
"""

import contextlib
import contextvars
import math
import threading
import weakref
from collections import Counter
from pathlib import Path

import torch

_CAP = contextvars.ContextVar("ct_texture_process_cap", default=None)
_LOCK = threading.RLock()
_OWNERS = {}
_RETIRED = []
_MODULES = {}
_FAST_MODULES = {}
STATS = Counter()


@contextlib.contextmanager
def memory_budget(limit):
    token = _CAP.set(int(limit))
    try:
        yield
    finally:
        _CAP.reset(token)


def _retire(key, reference):
    with _LOCK:
        entry = _OWNERS.get(key)
        if entry is not None and entry[0] is reference:
            _RETIRED.append(entry[2])
            del _OWNERS[key]


def _reap():
    for owner in _RETIRED[:]:
        with torch.cuda.device(owner.device):
            if owner.ready.query() and all(event.query() for event in owner.events.values()):
                _RETIRED.remove(owner)
                STATS["live_array_bytes"] -= owner.bytes
                STATS["completed_pack_ms"] += owner.timing[0].elapsed_time(owner.timing[1])


def _module(index):
    import cupy

    if index not in _MODULES:
        _MODULES[index] = cupy.RawModule(
            code="#define AFFINE_K 0\n#define USE_Q61 1\n#define WARP_COLS 4\n"
            + Path(__file__).with_name("projector_texture.cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
    return _MODULES[index]


def _fast_eligible(arguments):
    """Prove the bounded geometry used by the register-light exact kernel.

    The box clip includes one voxel plus at most 2.5 sample steps per side.
    With step <= spacing/2 and dimensions >=16, active endpoint normalized
    coordinates have magnitude <=1+4.5/16 plus roundoff, far below 3.75.
    Their normalized step is <=1/16, strictly below the Q61 guard's 0.125.
    The conservative coordinate/spacing bound keeps binary64 setup roundoff
    below 1e-4 voxel; finite bounded geometry makes z(k) monotonic and finite.
    Unsupported metadata retain the existing guarded generic kernel.
    """
    if min(int(v) for v in arguments[2:5]) < 16 or not 0 < int(arguments[8]) < (1 << 20):
        return False
    values = tuple(float(v) for v in arguments[9:23])
    if not all(math.isfinite(v) for v in values):
        return False
    ox, oy, oz, spacing, sx, sy, sz, c, s, sdd, pu, pv, start, step = values
    if not (1e-9 <= spacing <= 1e3 and 0 < step <= spacing / 2 and 1e-6 <= sdd <= 1e6):
        return False
    if pu <= 0 or pv <= 0 or max(pu * int(arguments[6]), pv * int(arguments[5])) > 1e6:
        return False
    if not 0.999999 <= c * c + s * s <= 1.000001:
        return False
    magnitude = max(
        abs(v) for v in (ox, oy, oz, sx, sy, sz, start, start + int(arguments[8]) * step)
    )
    return (
        magnitude <= 1e6
        and magnitude / spacing <= 1e9
        and not math.isnan(float(arguments[23]))
        and not math.isnan(float(arguments[24]))
    )


def _fast_module(index, *, packed=True):
    import cupy

    key = index, packed
    if key not in _FAST_MODULES:
        _FAST_MODULES[key] = cupy.RawModule(
            code=f"#define PACKED_TEXTURES {int(packed)}\n"
            + "#define AFFINE_K 0\n#define USE_Q61 1\n#define WARP_COLS 4\n"
            + Path(__file__).with_name("projector_texture_fast.cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
    return _FAST_MODULES[key]


class _Owner:
    def __init__(self, data, stream, cap, *, packed=False):
        import cupy
        import numpy as np
        from cupy.cuda import runtime, texture

        self.device = data.device.index
        self.packed = packed
        self.events = {}
        self.arrays, self.handles = [], []
        self.bytes = 0
        x, y, z = data.shape[-3:]
        module = _module(self.device)
        module.get_function("build_zero_cells")
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record(stream)
        flags = torch.empty((x + 1, y + 1, z + 1), dtype=torch.uint8, device=data.device)
        module.get_function("build_zero_cells")(
            ((flags.numel() + 255) // 256,),
            (256,),
            (cupy.from_dlpack(data), cupy.from_dlpack(flags), *(np.int32(n) for n in (x, y, z))),
        )
        # Each padded fine cell covers all eight original corners. Zero skipping
        # stays exact. Packed nonnegative coefficients use FP32 nested
        # FMAs; scalar textures retain the original interpolation arithmetic.
        try:
            for channel in range(4):
                if channel < 3 and packed:
                    values = torch.empty(
                        (x, y + 1, z + 1, 4), dtype=torch.int32, device=data.device
                    )
                    _fast_module(self.device).get_function("pack_yz_quartets")(
                        ((x * (y + 1) * (z + 1) + 255) // 256,),
                        (256,),
                        (
                            cupy.from_dlpack(data[channel]).view(cupy.uint32),
                            cupy.from_dlpack(values).view(cupy.uint32),
                            *(np.int32(n) for n in (x, y, z)),
                        ),
                    )
                    bits, components = 32, 4
                else:
                    values = data[channel] if channel < 3 else flags
                    bits, components = (32, 1) if channel < 3 else (8, 1)
                descriptor = texture.ChannelFormatDescriptor(
                    *(bits if i < components else 0 for i in range(4)),
                    runtime.cudaChannelFormatKindUnsigned,
                )
                free = runtime.memGetInfo()[0]
                array = texture.CUDAarray(
                    descriptor, values.shape[2], values.shape[1], values.shape[0]
                )
                self.bytes += free - runtime.memGetInfo()[0]
                source = cupy.from_dlpack(values).view(cupy.uint8 if bits == 8 else cupy.uint32)
                if channel < 3 and packed:
                    source = source.reshape(x, y + 1, (z + 1) * 4)
                array.copy_from(source, stream=cupy.cuda.get_current_stream())
                values.record_stream(stream)
                resource = texture.ResourceDescriptor(runtime.cudaResourceTypeArray, cuArr=array)
                options = texture.TextureDescriptor(
                    addressModes=(runtime.cudaAddressModeBorder,) * 3,
                    filterMode=runtime.cudaFilterModePoint,
                    readMode=runtime.cudaReadModeElementType,
                    normalizedCoords=0,
                )
                self.arrays.append(array)
                self.handles.append(texture.TextureObject(resource, options))
                del source, values
        except BaseException:
            stream.synchronize()
            raise
        flags.record_stream(stream)
        self.ready = torch.cuda.Event()
        self.ready.record(stream)
        end.record(stream)
        self.timing = begin, end
        used = runtime.memGetInfo()[1] - runtime.memGetInfo()[0]
        STATS["peak_observed_device_used_bytes"] = max(
            STATS["peak_observed_device_used_bytes"], used
        )
        if used > cap:
            self.ready.synchronize()
            raise MemoryError("CT texture allocation exceeded the admitted process cap")
        STATS["packs"] += 1
        STATS["live_array_bytes"] += self.bytes
        STATS["peak_live_array_bytes"] = max(
            STATS["peak_live_array_bytes"], STATS["live_array_bytes"]
        )


def launch(volume, data, output, arguments, stream):
    """Return False for exact native fallback, otherwise launch the local prototype."""
    import cupy
    from cupy.cuda import runtime

    channels = volume.shape[0] if volume.ndim == 4 else 1
    if volume.dtype != torch.float32 or channels != 3 or not int(arguments[-1]):
        STATS["unsupported_fallbacks"] += 1
        return False
    try:
        version = volume._version
    except RuntimeError:
        STATS["version_fallbacks"] += 1
        return False
    key = id(volume)
    with _LOCK:
        _reap()
        entry = _OWNERS.get(key)
        signature = (version, volume.data_ptr(), tuple(volume.shape), tuple(volume.stride()))
        if entry is not None and (entry[0]() is not volume or entry[1] != signature):
            _RETIRED.append(entry[2])
            del _OWNERS[key]
            entry = None
        if entry is None:
            free, total = runtime.memGetInfo()
            cap = _CAP.get()
            if cap is None:
                cap = int(torch.cuda.get_per_process_memory_fraction(data.device) * total)
            logical = data.numel() * data.element_size()
            mask_bytes = (data.shape[-3] + 1) * (data.shape[-2] + 1) * (data.shape[-1] + 1)
            # Includes the padded mask temporary, conservatively rounded component
            # and mask arrays, and a fixed driver workspace margin. Device-wide used is a strict
            # upper bound on this process's resident bytes, including non-Torch.
            required = logical * 11 // 10 + mask_bytes * 5 // 2 + (64 << 20)
            if total - free + required > cap or required + (256 << 20) > free:
                STATS["memory_fallbacks"] += 1
                return False
            packed = False
            if _fast_eligible(arguments):
                minimum, maximum = torch.aminmax(data)
                if not (0 <= float(minimum) <= float(maximum) <= 1e6):
                    STATS["domain_fallbacks"] += 1
                    return False
                packed_required = logical * 6 + mask_bytes * 5 // 2 + (64 << 20)
                packed = (
                    total - free + packed_required <= cap and packed_required + (256 << 20) <= free
                )
            try:
                owner = _Owner(data, stream, cap, packed=packed)
            except (MemoryError, torch.OutOfMemoryError, cupy.cuda.memory.OutOfMemoryError):
                STATS["memory_fallbacks"] += 1
                return False
            except cupy.cuda.runtime.CUDARuntimeError as error:
                if error.status != 2:
                    raise
                STATS["memory_fallbacks"] += 1
                return False
            reference = weakref.ref(volume, lambda ref: _retire(key, ref))
            entry = reference, signature, owner
            _OWNERS[key] = entry
        else:
            STATS["cache_hits"] += 1
        owner = entry[2]
        cap = _CAP.get()
        if cap is not None:
            free, total = runtime.memGetInfo()
            if total - free > cap:
                STATS["memory_fallbacks"] += 1
                return False
        stream.wait_event(owner.ready)
        index = data.device.index
        rows, cols = int(arguments[5]), int(arguments[6])
        fast = _fast_eligible(arguments)
        if owner.packed and not fast:
            STATS["unsupported_geometry_fallbacks"] += 1
            return False
        if fast:
            module = _fast_module(index, packed=owner.packed)
            STATS["specialized_launches"] += 1
        else:
            module = _module(index)
            STATS["generic_launches"] += 1
        module.get_function("joseph_forward_material_tile")(
            (((cols + 7) // 8) * ((rows + 7) // 8),),
            (64,),
            (*arguments, *owner.handles),
        )
        event = torch.cuda.Event()
        event.record(stream)
        owner.events[stream.cuda_stream] = event
        STATS["launches"] += 1
        return True


def collect():
    """Release completed expired owners and report bounded local experiment use."""
    with _LOCK:
        _reap()
        return dict(STATS, owners=len(_OWNERS), retired=len(_RETIRED))
