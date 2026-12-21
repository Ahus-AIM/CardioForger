"""Explicit fixed-frame geometry reuse for material fitting.

A cache owns only detached geometric quantities. It never retains a material
parameter, an evaluated FMC bank, or an autograd graph from an earlier iteration.
The general scene entry point remains the geometry-gradient reference.
"""

import hashlib
import weakref
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
import torch

_MODULES = {}


def cuda_module(index):
    import cupy

    if index not in _MODULES:
        _MODULES[index] = cupy.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
    return _MODULES[index]


class FixedTensorUSGeometry:
    """Reusable frame geometry with bounded, opt-in path storage.

    ``cache_device='cpu'`` bounds persistent device storage independently of the
    native FMC bank. Cache misses compute on the source device. Stored FP64
    lengths preserve the reference path precision; fresh controls are applied
    on that device at every call. In-place mutations invalidate this object.
    Geometry gradients require the ordinary scene ``prepare`` method.

    Optional ``max_device_cache_bytes`` spills eligible ``host=True`` entries
    to pinned CPU storage once the persistent device quota is full. Cache builds
    and all model arithmetic remain on the source device. Unspillable providers
    and tensors count toward this quota and raise if they cannot fit. Temporary
    uploads, scene inputs and non-Tensor provider arrays are outside this cache
    quota; it is not a peak-VRAM limit. None preserves the original placement.
    """

    schema_version = 1

    def __init__(
        self,
        scene,
        args,
        kwargs,
        *,
        cache_device="cpu",
        max_cache_bytes=16 << 30,
        max_device_cache_bytes=None,
        formation_execution="receiver_fast",
        formation_block=256,
        formation_conversion="row",
        formation_interpolator="auto",
        allow_cpu_ray_fallback=False,
    ):
        if cache_device not in ("cpu", "device"):
            raise ValueError("cache_device must be cpu or device")
        if max_cache_bytes < 0:
            raise ValueError("max_cache_bytes must be nonnegative")
        if max_device_cache_bytes is not None and (
            type(max_device_cache_bytes) is not int or max_device_cache_bytes < 0
        ):
            raise ValueError("max_device_cache_bytes must be a nonnegative integer or None")
        if formation_execution not in ("reference", "receiver_fast"):
            raise ValueError("formation_execution must be reference or receiver_fast")
        if formation_block not in (128, 256, 512):
            raise ValueError("formation_block must be 128, 256 or 512")
        if not isinstance(allow_cpu_ray_fallback, bool):
            raise ValueError("allow_cpu_ray_fallback must be boolean")
        self._allow_cpu_ray_fallback = allow_cpu_ray_fallback
        if formation_conversion not in ("row", "full"):
            raise ValueError("formation_conversion must be row or full")
        if formation_interpolator not in ("kb6", "auto"):
            raise ValueError("Formation interpolator must be kb6 or auto")
        self.formation_interpolator = formation_interpolator
        self.formation_conversion = formation_conversion
        self.formation_execution = formation_execution
        self.formation_block = formation_block
        self.scene, self.args, self.kwargs = scene, args, kwargs
        self.supports_amplitude_scale = hasattr(scene, "prepared")
        self.cache_device, self.max_cache_bytes = cache_device, int(max_cache_bytes)
        self.max_device_cache_bytes = max_device_cache_bytes
        self.cache_elementary = False
        self._values = {}
        self._cached_tensors = {}
        self._offload = None
        self._tensors = []
        self._arrays = []
        self._objects = []
        self._seen = {}
        self._track((args, kwargs))
        base = getattr(scene, "scene", scene)
        self._base = base
        self._track(
            (
                base.tissue,
                base.surfaces,
                base.myocardial_cells,
                base.shadow_alphas,
                base.myocardial_speed_m_s,
            )
        )
        self._bindings = self._binding_signature()
        self._track(base.shadow_layer)
        self._engine = base.engine
        self._protocol = repr(base.engine.protocol)
        self._track(
            (
                base.engine.element_x,
                base.engine.elements,
                base.engine.scheme,
                base.engine.elevation,
                base.engine.class_pulse,
            )
        )
        screen = base.engine.delay_screen
        if screen is not None:
            self._track(screen)
        if hasattr(scene, "prepared"):
            self._track(scene.reference_frame)
            state = scene.prepared.scene
            self._track((state["blood"], state["layer_clouds"], state.get("cyclic_index")))
            self._track((scene.amplitude, scene.final_multiplier, scene.source_keep))
            self._track((scene.blood_amplitude, scene.blood_keep, scene.shell_vertices_world))
        self.metadata = dict(
            schema=self.schema_version,
            geometry_gradients=False,
            cache_device=cache_device,
            formation_execution=formation_execution,
            formation_block=formation_block,
            formation_conversion=formation_conversion,
            formation_interpolator=formation_interpolator,
            cpu_ray_reference_mode=base.engine.device.type != "cuda",
            cpu_ray_fallback_allowed=allow_cpu_ray_fallback or base.engine.device.type != "cuda",
            cpu_ray_fallback_rays=0,
            max_cache_bytes=self.max_cache_bytes,
            max_device_cache_bytes=max_device_cache_bytes,
            cache_bytes=0,
            device_cache_bytes=0,
            host_cache_bytes=0,
            device_cache_unspillable_bytes=0,
            device_cache_spill_entries=0,
            cache_storage_accounting=(
                "per-entry unique tensor storage, including provider tensors; shared storage "
                "across entries is conservatively counted per entry; source/NumPy arrays and "
                "temporary uploads are outside the device quota"
            ),
            hits=0,
            misses=0,
            uncached_values=0,
            parameter_graphs_retained=0,
        )

    @property
    def allow_cpu_ray_fallback(self):
        """Fixed numerical policy; rebuild the cache to change its oracle mode."""
        return self._allow_cpu_ray_fallback

    def _track(self, value):
        if id(value) in self._seen:
            return
        # Keep the owner, not only its integer id: constructor wrapper tuples
        # are temporary and CPython can recycle their ids during this walk.
        # Reuse must not silently skip a later acquisition/geometry subtree.
        self._seen[id(value)] = value
        if isinstance(value, torch.Tensor):
            if value.requires_grad:
                raise ValueError("Fixed geometry cannot require gradients; use ordinary prepare")
            if value.is_inference():
                raise ValueError("Fixed geometry requires versioned tensors outside inference_mode")
            self._tensors.append((value, value._version, value.data_ptr()))
        elif isinstance(value, np.ndarray):
            self._arrays.append((value, self._array_signature(value)))
        elif isinstance(value, dict):
            self._objects.append((value, tuple((k, id(v)) for k, v in value.items())))
            for item in value.values():
                self._track(item)
        elif isinstance(value, (list, tuple)):
            if isinstance(value, list):
                self._objects.append((value, tuple(id(v) for v in value)))
            for item in value:
                self._track(item)
        elif is_dataclass(value):
            names = tuple(f.name for f in fields(value))
            self._objects.append((value, tuple((name, id(getattr(value, name))) for name in names)))
            for name in names:
                self._track(getattr(value, name))
        elif value is not None and hasattr(value, "__dict__"):
            # Scene layers carry geometry outside dataclass fields.
            self._objects.append((value, self._object_signature(value)))
            for name, item in vars(value).items():
                if not self._runtime_cache_field(name):
                    self._track(item)

    @staticmethod
    def _array_signature(value):
        return (value.shape, value.dtype.str, hashlib.sha256(value.tobytes()).digest())

    @staticmethod
    def _runtime_cache_field(name):
        # These providers lazily memoize compiled/device representations without
        # changing their model or geometry. Their actual specifications and
        # numerical backend switches remain tracked independently.
        return name in {"_shadow_cuda_cache", "_paint_cache", "_interfaces"}

    @classmethod
    def _object_signature(cls, value):
        return tuple(
            (name, id(item))
            for name, item in vars(value).items()
            if not cls._runtime_cache_field(name)
        )

    def _binding_signature(self):
        base = self._base
        signature = tuple(
            id(getattr(base, name))
            for name in (
                "tissue",
                "surfaces",
                "myocardial_cells",
                "shadow_layer",
                "shadow_alphas",
            )
        )
        signature += tuple(
            id(getattr(base.engine, name))
            for name in (
                "element_x",
                "elements",
                "scheme",
                "elevation",
                "delay_screen",
                "class_pulse",
            )
        )
        signature += (base.engine.samples, base.engine.classes, base.engine.max_path_m)
        if hasattr(self.scene, "prepared"):
            signature += tuple(
                id(getattr(self.scene, name))
                for name in (
                    "amplitude",
                    "final_multiplier",
                    "source_keep",
                    "blood_amplitude",
                    "blood_keep",
                    "shell_vertices_world",
                    "reference_frame",
                )
            )
            state = self.scene.prepared.scene
            signature += (id(state),)
            signature += tuple(
                id(state.get(name))
                for name in (
                    "tissue",
                    "blood",
                    "surfaces",
                    "layer_clouds",
                    "cyclic_index",
                    "probe",
                    "scene_anisotropy",
                    "frame",
                )
            )
        return signature

    def validate(self):
        """Reject stale geometry before any cached quantity enters a fresh graph."""
        if self._base.engine is not self._engine or repr(self._engine.protocol) != self._protocol:
            raise RuntimeError("Fixed geometry acquisition changed; rebuild the cache")
        if self._binding_signature() != self._bindings:
            raise RuntimeError("Fixed geometry bindings changed; rebuild the cache")
        for tensor, version, pointer in (*self._tensors, *self._cached_tensors.values()):
            if tensor.requires_grad or tensor._version != version or tensor.data_ptr() != pointer:
                raise RuntimeError("Fixed geometry tensor changed; rebuild the cache")
        for value, signature in self._arrays:
            if self._array_signature(value) != signature:
                raise RuntimeError("Fixed geometry array changed; rebuild the cache")
        for value, signature in self._objects:
            if isinstance(value, dict):
                current = tuple((k, id(v)) for k, v in value.items())
            elif isinstance(value, list):
                current = tuple(id(v) for v in value)
            elif is_dataclass(value):
                current = tuple((f.name, id(getattr(value, f.name))) for f in fields(value))
            else:
                current = self._object_signature(value)
            if current != signature:
                old = dict(signature) if signature and isinstance(signature[0], tuple) else None
                new = dict(current) if current and isinstance(current[0], tuple) else None
                changed = ""
                if old is not None and new is not None:
                    changed = ": " + ", ".join(
                        str(k) for k in old.keys() | new.keys() if old.get(k) != new.get(k)
                    )
                raise RuntimeError(
                    f"Fixed geometry bindings changed ({type(value).__name__}{changed}); "
                    "rebuild the cache"
                )

    def get(self, key, build, *, host=False):
        """Return immutable cached tensors; parameter-dependent work belongs outside."""
        if key in self._values:
            self.metadata["hits"] += 1
            stored = self._values[key]
            value = self._move(stored, self._engine.device) if host else stored
            if host:
                self._register_host_pairs(value, stored)
            return value
        self.metadata["misses"] += 1
        with torch.no_grad():
            value = build()
        size = self._bytes(value)
        if self.metadata["cache_bytes"] + size > self.max_cache_bytes:
            self.metadata["uncached_values"] += 1
            return value
        device_bytes, _ = self._storage_bytes(value)
        over_quota = (
            self.max_device_cache_bytes is not None
            and self.metadata["device_cache_bytes"] + device_bytes > self.max_device_cache_bytes
        )
        # Only entries explicitly requested with host=True support exact
        # upload-on-access. Providers and other unspillable CUDA state remain
        # resident and count toward the quota; never silently exceed it.
        spill = host and (self.cache_device == "cpu" or over_quota)
        stored = self._move(value, "cpu") if spill else value
        stored_device_bytes, stored_host_bytes = self._storage_bytes(stored)
        if (
            self.max_device_cache_bytes is not None
            and self.metadata["device_cache_bytes"] + stored_device_bytes
            > self.max_device_cache_bytes
        ):
            raise RuntimeError(
                "Unspillable fixed-geometry storage exceeds device cache quota "
                f"({self.metadata['device_cache_bytes'] + stored_device_bytes} > "
                f"{self.max_device_cache_bytes}); increase the quota or rebuild the cache"
            )
        self._values[key] = stored
        if host:
            self._register_host_pairs(value, stored)
        for tensor in self._all_tensors(stored):
            self._cached_tensors[id(tensor)] = (tensor, tensor._version, tensor.data_ptr())
        if self._offload is not None and self._offload() is not None and self._offload().is_active:
            self._register(self._offload(), stored)
        self.metadata["cache_bytes"] += size
        self.metadata["device_cache_bytes"] += stored_device_bytes
        self.metadata["host_cache_bytes"] += stored_host_bytes
        if not host:
            self.metadata["device_cache_unspillable_bytes"] += stored_device_bytes
        if spill and self.cache_device == "device" and device_bytes:
            self.metadata["device_cache_spill_entries"] += 1
        return value

    def owns_device_tensors(self, tensors):
        """Whether every basis is this cache's unchanged resident CUDA storage."""
        for tensor in tensors:
            state = self._cached_tensors.get(id(tensor))
            if (
                not tensor.is_cuda
                or state is None
                or state[0] is not tensor
                or state[1] != tensor._version
                or state[2] != tensor.data_ptr()
            ):
                return False
        return True

    @staticmethod
    def _all_tensors(value, seen=None):
        seen = set() if seen is None else seen
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from FixedTensorUSGeometry._all_tensors(item, seen)
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from FixedTensorUSGeometry._all_tensors(item, seen)
        elif hasattr(value, "__dict__"):
            for item in vars(value).values():
                yield from FixedTensorUSGeometry._all_tensors(item, seen)

    @staticmethod
    def _storage_bytes(value):
        # Include BVH/provider tensor storage, not only plain cache entries.
        storage = {}
        for tensor in FixedTensorUSGeometry._all_tensors(value):
            block = tensor.untyped_storage()
            storage[(tensor.device, block._cdata)] = block.nbytes()
        device = sum(size for (where, _), size in storage.items() if where.type != "cpu")
        host = sum(size for (where, _), size in storage.items() if where.type == "cpu")
        return device, host

    @staticmethod
    def _bytes(value):
        return sum(FixedTensorUSGeometry._storage_bytes(value))

    def _register_host_pairs(self, value, stored):
        offload = None if self._offload is None else self._offload()
        if offload is None or not offload.is_active:
            return
        if isinstance(value, torch.Tensor) and isinstance(stored, torch.Tensor):
            if (
                value.is_cuda
                and stored.device.type == "cpu"
                and value.is_contiguous()
                and stored.is_contiguous()
                and value.storage_offset() == stored.storage_offset() == 0
                and value.untyped_storage().nbytes() == value.numel() * value.element_size()
                and stored.untyped_storage().nbytes() == stored.numel() * stored.element_size()
            ):
                offload.register_host_backing(value, stored)
        elif isinstance(value, (tuple, list)):
            for item, backing in zip(value, stored, strict=True):
                self._register_host_pairs(item, backing)

    def _register(self, offload, value):
        tensors = [t for t in self._all_tensors(value) if t.is_cuda]
        if tensors:
            offload.register_resident(tensors)

    def register_saved_geometry(self, offload):
        """Keep owned CUDA cache storage resident through saved-tensor hooks.

        Register before building the iteration graph. Newly filled device cache
        entries register immediately, with the offloader's independent cap.
        """
        self.validate()
        self._offload = weakref.ref(offload)
        for value in self._values.values():
            self._register(offload, value)

    @staticmethod
    def _move(value, device):
        if isinstance(value, torch.Tensor):
            result = value.to(device, non_blocking=value.device.type == "cpu" and value.is_pinned())
            if value.is_cuda and torch.device(device).type == "cpu" and not result.is_pinned():
                result = result.pin_memory()
            return result
        if isinstance(value, tuple):
            return tuple(FixedTensorUSGeometry._move(v, device) for v in value)
        if isinstance(value, list):
            return [FixedTensorUSGeometry._move(v, device) for v in value]
        return value

    def elementary(self, points, element_x, directivity, key):
        """FP64 distances/FP32 directivities, shared by scalar and pressure rows."""
        import cupy

        def build():
            index = points.device.index or 0
            shape = (len(points), len(element_x))
            ranges = torch.empty(shape, dtype=torch.float64, device=points.device)
            ports = torch.empty(shape, dtype=torch.float32, device=points.device)
            count = ranges.numel()
            with (
                torch.cuda.device(index),
                cupy.cuda.Device(index),
                cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
            ):
                args = (
                    cupy.from_dlpack(points),
                    cupy.from_dlpack(element_x),
                    np.int64(len(points)),
                    np.int32(len(element_x)),
                    np.float32(directivity),
                    cupy.from_dlpack(ranges),
                    cupy.from_dlpack(ports),
                )
                cuda_module(index).get_function("elementary_geometry")(
                    (min((count + 255) // 256, 1 << 20),),
                    (256,),
                    args,
                )
            return ranges, ports

        return self.get(("elementary", key), build, host=True)

    def anisotropy_factor(self, tissue, vertices, positions, origin, strength, law_mix):
        """Reuse transported fibre/beam geometry, preserving the original dB law."""
        from . import anisotropy
        from .scatterers import CHUNK

        if tissue.aniso_index is None:
            return None
        fibre, gradient, cells = tissue.aniso_reference
        paper = tissue.aniso_paper
        if paper is None:
            paper = torch.zeros_like(tissue.aniso_db, dtype=torch.bool)
        factors = []
        for number, (index, db, model) in enumerate(
            zip(
                tissue.aniso_index.split(CHUNK),
                tissue.aniso_db.split(CHUNK),
                paper.split(CHUNK),
                strict=True,
            )
        ):

            def ingredients(index=index):
                element = tissue.element[index]
                return (
                    anisotropy.transport_fibre(
                        vertices, cells[element], gradient[element], fibre[element]
                    ),
                    anisotropy.insonification_direction(positions[index], origin),
                )

            f, b = self.get(("fibre_geometry", number), ingredients)
            mix = law_mix[index] if isinstance(law_mix, torch.Tensor) and law_mix.ndim else law_mix
            factors.append(
                anisotropy.anisotropy_factor(
                    f, b, db.double(), model=model, strength=strength, law_mix=mix
                ).float()
            )
        return torch.cat(factors)

    def prepare(self, **controls):
        """Build fresh physical controls and a fresh graph at the frozen endpoint."""
        self.validate()
        overlap = self.kwargs.keys() & controls.keys()
        if overlap:
            raise ValueError(f"Cannot replace frozen inputs {sorted(overlap)}; rebuild geometry")
        forbidden = {
            "vertices_world",
            "origin_world",
            "rotation",
            "additional_positions_world",
            "blood_positions_world",
            "layer_positions_world",
            "scene_vertices",
            "shell_vertices_world",
            "fibre_reference",
            "myocardial_mask",
            "time_s",
        }
        if forbidden & controls.keys():
            raise ValueError("Geometry controls require ordinary prepare or a rebuilt cache")
        result = self.scene.prepare(*self.args, **self.kwargs, **controls, _geometry_cache=self)
        provider = result.propagation.operator.delay_provider
        provider = getattr(provider, "reference", provider)
        if provider is not None:
            self.metadata["cpu_ray_fallback_rays"] = provider.metadata.get(
                "tetrahedral_fallback_rays", 0
            )
        return result
