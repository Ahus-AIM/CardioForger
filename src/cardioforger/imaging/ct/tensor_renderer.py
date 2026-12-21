"""Differentiable CT with explicit fixed-anatomy and observation contracts.

All numerical work uses Torch tensors on the prepared device. Geometry basis
caches contain only detached ray integrals, never a material/scanner graph.
Integer anatomy, saved-frame selection and acquisition topology are constants.
"""

import copy
import dataclasses
import hashlib
import math
import mmap
import os
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.ct import (
    projector,
    reconstruction,
    stream_scan,
    tensor_effects,
    tensor_materials,
)
from cardioforger.imaging.ct.acquisition import mu_to_hu, mu_water_per_m
from cardioforger.imaging.ct.tensor_controls import (
    CTMaterialControls,
    control_scope,
    has_overrides,
    has_trainable,
    scalar,
    scanner_value,
)


@contextmanager
def _paired_reconstruction_context(math_policy, gaussian_policy):
    """Replay the forward execution policy, then restore the caller's policy."""
    previous = (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )

    def apply(policy):
        torch.set_float32_matmul_precision(policy[0])
        # Rewriting allow_tf32=True after setting "medium" corrupts the mixed
        # older/new PyTorch policy. Only repair a genuinely different flag.
        if torch.backends.cuda.matmul.allow_tf32 != policy[1]:
            torch.backends.cuda.matmul.allow_tf32 = policy[1]
        if torch.backends.cudnn.allow_tf32 != policy[2]:
            torch.backends.cudnn.allow_tf32 = policy[2]

    apply(math_policy)
    try:
        with (
            control_scope(),
            tensor_effects.gaussian_precision(gaussian_policy[0]),
            tensor_effects.gaussian_execution(gaussian_policy[1]),
        ):
            yield
    finally:
        apply(previous)


class _ReusablePairedReconstructionContext:
    """Checkpoint re-enters its context for independent VJPs and full backward."""

    def __init__(self, math_policy, gaussian_policy):
        self.math_policy, self.gaussian_policy = math_policy, gaussian_policy
        self.stack = []

    def __enter__(self):
        context = _paired_reconstruction_context(self.math_policy, self.gaussian_policy)
        self.stack.append(context)
        return context.__enter__()

    def __exit__(self, *exception):
        return self.stack.pop().__exit__(*exception)


def _checkpoint_paired_reconstruction(
    measured,
    model,
    acquisition,
    scanner_controls,
    grid,
    renderer,
    selected,
    operator_policy,
    *,
    return_projection,
    linearized_transform=None,
    return_pre_transform=False,
):
    """Recompute water calibration/FDK saved tensors only for the optional pair."""
    from torch.utils.checkpoint import checkpoint

    math_policy = (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    gaussian_policy = (
        tensor_effects._GAUSSIAN_PRECISION.get(),
        tensor_effects._GAUSSIAN_EXECUTION.get(),
    )

    def branch(values):
        projection = tensor_effects._paired_water_linearise(
            values, model, acquisition, scanner_controls
        )
        pre_transform = projection
        if linearized_transform is not None:
            projection = linearized_transform(projection)
            if (
                projection.shape != pre_transform.shape
                or projection.device != pre_transform.device
                or projection.dtype != pre_transform.dtype
                or not all(torch.isfinite(part).all() for part in projection.split(16))
            ):
                raise ValueError("CT linearized transform must preserve finite shape/device/dtype")
        # Resolve on the same POST-water storage/domain as the original renderer.
        # The physical branch reuses the disturbed branch's chosen operator.
        if return_projection or "precision" not in operator_policy:
            precision, backend = renderer.fdk_precision, operator_policy["initial_backend"]
            if precision == "auto":
                precision = reconstruction.execution_precision(
                    projection.detach(), acquisition, grid, "auto"
                )
                if precision == "torch":
                    precision, backend = "mixed", "torch"
            if "precision" in operator_policy and (
                precision != operator_policy["precision"] or backend != operator_policy["backend"]
            ):
                raise RuntimeError("Paired CT reconstruction operator changed on recompute")
            operator_policy.update(precision=precision, backend=backend)
        hu = mu_to_hu(
            reconstruction.fdk(
                projection,
                acquisition,
                grid,
                renderer.window,
                selected=selected,
                weights=renderer.weights,
                precision=operator_policy["precision"],
                backend=operator_policy["backend"],
            ),
            acquisition.kvp,
        )
        if return_pre_transform:
            return projection, hu, pre_transform
        return (projection, hu) if return_projection else hu

    def contexts():
        return (
            _ReusablePairedReconstructionContext(math_policy, gaussian_policy),
            _ReusablePairedReconstructionContext(math_policy, gaussian_policy),
        )

    return checkpoint(
        branch,
        measured,
        use_reentrant=False,
        preserve_rng_state=False,
        context_fn=contexts,
    )


@dataclass
class TensorCTResult:
    """Live outputs; expectations are not the mean of noisy logarithms.

    Electronic noise variance is exposed separately because electronic noise has
    zero mean. Its scale can be fitted with a noise likelihood/moment objective
    or conditional sampled pathwise gradients, rather than the deterministic
    mean image alone.
    """

    line_integrals: torch.Tensor
    expected_counts: torch.Tensor
    air_reference: torch.Tensor
    projections: torch.Tensor
    reconstruction_hu: torch.Tensor | None
    electronic_noise_variance_counts2: torch.Tensor
    metadata: dict
    fidelity_reference_hu: torch.Tensor | None = None
    pre_transform_projections: torch.Tensor | None = None


def _mapped_file(array, owner):
    """File identity of a view into a read-only file map, which this process cannot write."""
    if not (isinstance(owner.base, mmap.mmap) and getattr(owner, "mode", None) == "r"):
        return None
    status = os.stat(owner.filename)
    return (
        "read-only file map",
        os.fspath(owner.filename),
        owner.offset,
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        array.__array_interface__["data"][0] - owner.__array_interface__["data"][0],
        array.strides,
    )


def _digest(array, frozen):
    """Content hash; an array whose whole ownership chain is read-only is hashed once.

    A view into a read-only file map is identified by its file and layout instead,
    so validation neither rereads the file nor hashes its whole content.
    """
    owner = array
    while isinstance(owner, np.ndarray) and not owner.flags.writeable:
        if isinstance(owner, np.memmap):
            mapped = _mapped_file(array, owner)
            if mapped is not None:
                return mapped
        owner = owner.base
    if owner is not None:  # writable somewhere, or memory from a foreign buffer
        return hashlib.sha256(array.tobytes()).digest()
    if id(array) not in frozen:
        # Holding the array keeps its id from being reused during this geometry's life.
        frozen[id(array)] = (array, hashlib.sha256(array.tobytes()).digest())
    return frozen[id(array)][1]


def _fingerprint(value, seen=None, frozen=None):
    """Check public fixed inputs, including mutable array contents/tensor versions.

    Private implementation caches are excluded. The raster and geometry caches are
    owned by this object and are not themselves geometry inputs.
    """
    seen = set() if seen is None else seen
    frozen = {} if frozen is None else frozen
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, torch.Tensor):
        if value.requires_grad:
            raise ValueError("Fixed CT geometry cannot contain trainable geometry tensors")
        if value.is_inference():
            raise ValueError("Fixed CT geometry needs ordinary versioned input tensors")
        return (id(value), value.data_ptr(), value._version, value.shape, value.dtype, value.device)
    if isinstance(value, np.ndarray):
        return (id(value), value.shape, str(value.dtype), _digest(value, frozen))
    if id(value) in seen:
        return ("shared", id(value))
    seen.add(id(value))
    if isinstance(value, dict):
        return tuple(
            (str(k), _fingerprint(v, seen, frozen))
            for k, v in sorted(value.items(), key=lambda x: str(x[0]))
        )
    if isinstance(value, list | tuple):
        return tuple(_fingerprint(v, seen, frozen) for v in value)
    if hasattr(value, "__dict__"):
        return (
            id(value),
            tuple(
                (k, _fingerprint(v, seen, frozen))
                for k, v in sorted(vars(value).items())
                if not k.startswith("_") and not callable(v)
            ),
        )
    return repr(value)


class FixedCTGeometry:
    """Prepared scan with optional bounded geometry-only path-length storage.

    ``cache_basis=False`` rebuilds live material volumes and uses the native projector adjoint. The
    cached path factors fixed ownership into role/compartment indicator projections plus texture
    projections. This reorders floating-point arithmetic and is tested separately against the direct
    volume reference. The quota bounds persistent basis storage, not total GPU peak allocation.
    Oversized scans use the bounded streamed basis where its fused execution applies, and otherwise
    retain the direct path, without reducing samples.
    """

    def __init__(
        self,
        renderer,
        prepared,
        frames,
        *,
        cache_basis=True,
        max_cache_bytes=2 << 30,
        projector_backend="fused",
        fdk_backend="native_grad",
        sample_batch_size=16,
        basis_precision="auto",
        scatter_precision="auto",
        cache_projector="auto",
        cache_coordinate_precision="float64",
        cache_workers=4,
    ):
        if getattr(renderer, "property_refiner", None) is not None:
            raise ValueError(
                "Experimental property refinement uses the canonical volume CT path; "
                "tensor basis caching is not yet qualified"
            )
        if type(max_cache_bytes) is not int or max_cache_bytes < 0:
            raise ValueError("max_cache_bytes must be a nonnegative integer")
        if type(sample_batch_size) is not int or sample_batch_size < 1:
            raise ValueError("sample_batch_size must be a positive integer")
        if basis_precision not in ("auto", "float32", "float64"):
            raise ValueError("Basis precision must be auto, float32 or float64")
        if scatter_precision not in ("auto", "float32", "float64"):
            raise ValueError("Scatter precision must be auto, float32 or float64")
        if cache_projector not in ("auto", "reference", "shared"):
            raise ValueError("Cache projector must be auto, reference or shared")
        if cache_coordinate_precision not in ("float64", "float32"):
            raise ValueError("Cache coordinate precision must be float32 or float64")
        if type(cache_workers) is not int or not 1 <= cache_workers <= 8:
            raise ValueError("Cache workers must be an integer from 1 to 8")
        self.cache_workers, self._raster_workers_used = cache_workers, 1
        self.cache_projector = cache_projector
        self.cache_coordinate_precision = cache_coordinate_precision
        cuda = torch.device(prepared.device).type == "cuda"
        if basis_precision == "auto":
            basis_precision = (
                "float32" if cuda and not torch.backends.cuda.matmul.allow_tf32 else "float64"
            )
        if scatter_precision == "auto":
            scatter_precision = "float32" if cuda else "float64"
        if cuda and basis_precision == "float32" and torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("FP32 CT basis contraction requires IEEE FP32 matmul (disable TF32)")
        self.basis_precision, self.scatter_precision = basis_precision, scatter_precision
        self.renderer, self.prepared, self.frames = renderer, prepared, tuple(frames)
        self.device = torch.device(prepared.device)
        self.projector_backend = projector_backend if self.device.type == "cuda" else "torch"
        self.fdk_backend = fdk_backend if self.device.type == "cuda" else "torch"
        self.max_cache_bytes, self.sample_batch_size = max_cache_bytes, sample_batch_size
        self.cache_basis = bool(cache_basis)
        job = renderer.start(prepared, self.frames)
        self.selected = np.array(job.selected, copy=True)
        self.sample_frames = np.array(job.sample_frames, copy=True)
        self.sample_angles = np.array(job.sample_angles, copy=True)
        self.sample_times = np.array(job.sample_times, copy=True)
        for values in (self.selected, self.sample_frames, self.sample_angles, self.sample_times):
            values.setflags(write=False)
        self.groups = [(i, tuple(int(s) for s in slots)) for i, slots in job.groups]
        self.slab_plan = job.slab_plan or [(prepared.grid, None)]
        del job
        self._slot_ids = tuple(
            int(i)
            for i in np.flatnonzero(np.repeat(self.selected, prepared.acquisition.exposure.samples))
        )
        self._slot_offset = {slot: i for i, slot in enumerate(self._slot_ids)}
        self._components, self._representatives = self._material_components()
        self._texture_roles = (
            tuple(sorted({c.role for c in prepared.texture.components}))
            if prepared.texture is not None
            else ()
        )
        self._basis = None
        self._stream = None
        self._cache_attempted = False
        self._cache_reason = "not built" if cache_basis else "disabled"
        self._builds = 0
        self._cache_execution = "unbuilt"
        self._frozen_digests = {}
        self._signature = self._input_signature()

    def _input_signature(self):
        p, r = self.prepared, self.renderer
        return _fingerprint(
            (
                p.parts,
                p.materials,
                p.acquisition,
                p.grid,
                p.scene,
                p.texture,
                self.frames,
                (
                    r.background_role,
                    r.slabs,
                    r.weights,
                    r.window,
                    r.fdk_precision,
                    r.projection_dtype,
                    r.r_peaks_s,
                    r.phase_window,
                    r.max_gap_s,
                    r.guard_tets,
                    p.cache.guard_tets,
                    p.cache.raster_backend,
                    p.cache.device,
                ),
                (
                    self.projector_backend,
                    self.cache_projector,
                    self.cache_workers,
                    self.cache_coordinate_precision,
                    projector.STEP_FRACTION,
                    str(self.device),
                    self.basis_precision,
                    self.scatter_precision,
                ),
                (
                    torch.backends.cuda.matmul.allow_tf32,
                    torch.backends.cudnn.allow_tf32,
                    torch.get_float32_matmul_precision(),
                ),
                (
                    self.selected,
                    self.sample_frames,
                    self.sample_angles,
                    self.sample_times,
                    self.groups,
                    self.slab_plan,
                ),
            ),
            frozen=self._frozen_digests,
        )

    def _validate(self):
        if self._signature != self._input_signature():
            raise ValueError("Fixed CT geometry inputs changed; prepare a new geometry object")
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise ValueError("Fixed CT geometry rendering does not support CUDA graph capture")

    def _material_components(self):
        p = self.prepared
        groups = {("background",): [mesh_parts.BACKGROUND_ID]}
        representatives = [None]
        ids = mesh_parts.part_ids()
        for name, part in p.materials.assignment.parts.items():
            compartment = part.contrast_compartment or part.chamber
            if name.startswith("lumen:") and name[6:] in mesh_parts.CHAMBERS:
                compartment = part.contrast_compartment or name[6:]
            # Preserve compartment identities even when their current values agree.
            key = (part.role, compartment)
            if key not in groups:
                groups[key] = []
                representatives.append(name)
            groups[key].append(ids[name])
        return tuple(tuple(v) for v in groups.values()), tuple(representatives)

    def _raster(self, frame_index, grid):
        p = self.prepared
        return p.cache.get(self.frames[frame_index], p.parts, grid, p.scene, p.texture)

    def _project(self, volume, grid, angle, z_range):
        return projector.project(
            volume,
            grid,
            self.prepared.acquisition,
            angle,
            sample_grid=self.prepared.grid,
            z_range_m=z_range,
            backend=self.projector_backend,
        )

    def prepare_basis(self):
        """Build detached lengths once, or select the direct path if over quota."""
        if self._cache_attempted or not self.cache_basis:
            return self
        self._validate()
        self._cache_attempted = True
        acq = self.prepared.acquisition
        components = len(self._components) + len(self._texture_roles)
        shape = (len(self._slot_ids), components, acq.detector_rows, acq.detector_cols)
        needed = math.prod(shape) * (4 if self.basis_precision == "float32" else 8)
        if needed > self.max_cache_bytes:
            if stream_scan.eligible(self):
                self._stream = stream_scan.StreamedBasis(self)
                self._cache_execution = "streamed"
                self._builds += 1
                self._cache_reason = "byte quota exceeded; streamed basis"
                self._validate()
                return self
            self._cache_reason = "byte quota exceeded; direct projection retained"
            return self
        ownership_ids = [i for group in self._components for i in group]
        shared = (
            self.cache_projector != "reference"
            and self.device.type == "cuda"
            and self.projector_backend in ("fused", "auto")
            and components <= 32
            and len(ownership_ids) == len(set(ownership_ids))
        )
        if self.cache_projector == "shared" and not shared:
            raise ValueError("Shared CT cache requires CUDA fused, <=32 disjoint components")
        with torch.inference_mode(False), torch.no_grad():
            if shared:
                from cardioforger.imaging.ct.basis_projector_cuda import project_basis

                lookup = torch.full(
                    (1 + max(i for group in self._components for i in group),),
                    -1,
                    dtype=torch.int32,
                    device=self.device,
                )
                for column, group in enumerate(self._components):
                    lookup[list(group)] = column
            basis = torch.zeros(
                shape, dtype=getattr(torch, self.basis_precision), device=self.device
            )
            from cardioforger.imaging.ct.cache_rasters import prepared_rasters

            for _frame_index, slots, grid, z_range, raster in prepared_rasters(
                self, parallel=shared
            ):
                # Unknown raster IDs must never disappear from a factorization.
                ids = [value for component in self._components for value in component]
                known = torch.isin(
                    raster.part_id,
                    torch.tensor(ids, device=self.device, dtype=raster.part_id.dtype),
                )
                if not bool(known.all()):
                    raise ValueError("Raster contains part IDs absent from CT material assignment")
                texture = tensor_materials.texture_basis(raster, self.prepared)
                if shared:
                    textures = (
                        torch.stack([texture[role] for role in self._texture_roles])
                        if self._texture_roles
                        else torch.empty((0, *grid.shape), device=self.device, dtype=torch.float32)
                    )
                    project_basis(
                        raster.part_id.contiguous(),
                        textures,
                        lookup,
                        grid,
                        self.prepared.grid,
                        acq,
                        [self.sample_angles.flat[slot] for slot in slots],
                        torch.tensor(
                            [self._slot_offset[slot] for slot in slots],
                            device=self.device,
                            dtype=torch.int64,
                        ),
                        basis,
                        coordinate_precision=self.cache_coordinate_precision,
                        z_range_m=z_range,
                    )
                    continue
                # Bound materialized indicator channels independently of the
                # persistent path quota. One voxel volume is irreducible here;
                # callers can use the existing slab option for larger grids.
                channels = max(1, min(4, (128 << 20) // (math.prod(grid.shape) * 4)))
                for first in range(0, components, channels):
                    fields = []
                    for column in range(first, min(first + channels, components)):
                        if column < len(self._components):
                            ids = torch.tensor(
                                self._components[column],
                                device=self.device,
                                dtype=raster.part_id.dtype,
                            )
                            fields.append(torch.isin(raster.part_id, ids).float())
                        else:
                            fields.append(
                                texture[self._texture_roles[column - len(self._components)]]
                            )
                    volume = torch.stack(fields)
                    for slot in slots:
                        index, sample = divmod(slot, acq.exposure.samples)
                        basis[self._slot_offset[slot], first : first + len(fields)] += (
                            self._project(
                                volume, grid, float(self.sample_angles[index, sample]), z_range
                            )
                        )
                    del fields, volume
            self._basis = basis
        self._cache_execution = "shared" if shared else "reference"
        self._builds += 1
        self._cache_reason = "ready"
        # Native preparation may populate private implementation caches, which
        # are deliberately outside the public geometry signature.
        self._validate()
        return self

    def stats(self):
        return dict(
            cache_basis=self.cache_basis,
            cache_projector=self.cache_projector,
            cache_execution=self._cache_execution,
            cache_workers=self.cache_workers,
            streamed_pose_storage=(
                "host" if self._stream is not None and self._stream.host_storage else "device"
            ),
            raster_workers_used=self._raster_workers_used,
            cache_coordinate_precision=self.cache_coordinate_precision,
            basis_precision=self.basis_precision,
            scatter_precision=self.scatter_precision,
            cache_state=self._cache_reason,
            cache_bytes=0
            if self._basis is None
            else self._basis.numel() * self._basis.element_size(),
            max_cache_bytes=self.max_cache_bytes,
            builds=self._builds,
            geometry_gradients=False,
            parameter_graphs_retained=0,
            basis_components=len(self._components),
            texture_components=len(self._texture_roles),
            sample_slots=len(self._slot_ids),
        )

    def _frame_coefficients(self, controls):
        """One row per pose; without contrast timing every pose has the same values."""
        frames = self._stream.frames
        roles = self.prepared.materials.properties.roles.values()
        if all(role.contrast is None for role in roles):
            return self._coefficients(frames[0], controls).expand(len(frames), -1, -1)
        return torch.stack([self._coefficients(i, controls) for i in frames])

    def _coefficients(self, frame_index, controls):
        p, acq = self.prepared, self.prepared.acquisition
        controls = CTMaterialControls() if controls is None else controls
        hu, iodine = tensor_materials.part_values(
            p.materials,
            p.materials.assignment,
            self.frames[frame_index].time_s,
            controls,
            device=self.device,
        )
        background = p.materials.properties.roles[self.renderer.background_role]
        h = [
            scalar(
                controls.hu_by_role.get(self.renderer.background_role),
                background.hu,
                device=self.device,
                minimum=-1024,
                maximum=4000,
            )
        ]
        i = [
            scalar(
                controls.iodine_mg_ml_by_role.get(self.renderer.background_role),
                background.iodine_mg_ml or 0,
                device=self.device,
                minimum=0,
            )
        ]
        h.extend(hu[name] for name in self._representatives[1:])
        i.extend(iodine[name] for name in self._representatives[1:])
        h, i = torch.stack(h), torch.stack(i)
        water = mu_water_per_m(acq.kvp)
        if acq.spectrum == "mono":
            if tensor_materials.has_iodine(p.materials, controls):
                raise ValueError("Explicit iodine requires a polychromatic spectrum")
            rows = [water * (1 + h / 1000)]
        else:
            soft = water * (1 + h.clamp(max=100) / 1000)
            rows = [soft, water * (1 + h / 1000) - soft]
            if tensor_materials.has_iodine(p.materials, controls):
                rows.append(i)
        # The original property LUT is FP32. Preserve its quantized values and
        # cast derivative before applying the factorization.
        result = torch.stack(rows).float().double()
        if self._texture_roles:
            scales = torch.stack(
                [
                    scalar(controls.texture_scales.get(role), 1, device=self.device)
                    for role in self._texture_roles
                ]
            )
            texture = torch.cat(
                (
                    scales[None],
                    torch.zeros(len(rows) - 1, len(scales), dtype=result.dtype, device=self.device),
                )
            )
            result = torch.cat((result, texture), dim=1)
        return result

    def _sample_integrals(self, controls):
        acq = self.prepared.acquisition
        if self._basis is not None:
            coefficients = {i: self._coefficients(i, controls) for i, _ in self.groups}
            for first in range(0, len(self._slot_ids), self.sample_batch_size):
                slots = self._slot_ids[first : first + self.sample_batch_size]
                values = torch.stack(
                    [coefficients[int(self.sample_frames.flat[slot])] for slot in slots]
                )
                lengths = self._basis[first : first + len(slots)]
                # The declared FP32 policy must not inherit FP16/BF16 autocast.
                with torch.autocast(device_type=self.device.type, enabled=False):
                    integrals = (
                        torch.bmm(values.to(lengths.dtype), lengths.flatten(2))
                        .double()
                        .reshape(len(slots), values.shape[1], acq.detector_rows, acq.detector_cols)
                    )
                yield slots, integrals.movedim(1, 0)
            return
        p = self.prepared
        prepared = dataclasses.replace(p)
        prepared.background_role = self.renderer.background_role
        for frame_index, slots in self.groups:
            partials = {}
            for grid, z_range in self.slab_plan:
                volume = tensor_materials.property_volumes(
                    self._raster(frame_index, grid), prepared, controls
                )
                for slot in slots:
                    index, sample = divmod(slot, acq.exposure.samples)
                    partial = self._project(
                        volume, grid, float(self.sample_angles[index, sample]), z_range
                    )
                    partials[slot] = partial if slot not in partials else partials[slot] + partial
                del volume
            for first in range(0, len(slots), self.sample_batch_size):
                batch = slots[first : first + self.sample_batch_size]
                integrals = [partials.pop(slot) for slot in batch]
                yield batch, torch.stack(integrals, dim=1)

    def render(
        self,
        material_controls=None,
        scanner_controls=None,
        *,
        observation=False,
        reconstruct=True,
        seed=None,
        counts_transform=None,
        linearized_transform=None,
    ):
        """Evaluate deterministic, reference or fast sampled counts.

        ``counts_transform`` is an optional positive expected-counts map before
        detector response/logarithms. It supports expectations or the explicit
        Gaussian approximation and returns
        both live disturbed and undisturbed physical reconstructions. The paired
        FDK graphs increase native memory; no cached counts derivative is implied.

        True preserves the older seeded reference. 'fast' samples on the cached
        tensor path; expectation roundoff can change seeded draws. 'conditional'
        permits blur/read-noise gradients conditional on fixed Poisson counts,
        rejecting trainable upstream physics.
        """
        self._validate()
        gaussian = observation == "gaussian_reparameterized"
        paired = counts_transform is not None or linearized_transform is not None
        if paired and observation is not False and not gaussian:
            raise ValueError("Learned CT transforms require expectation or Gaussian observations")
        if paired and not reconstruct:
            raise ValueError("Paired CT counts transforms require reconstruction")
        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not -(1 << 63) <= seed < (1 << 64) - 1
        ):
            raise ValueError("CT noise seed must be an integer valid for seed and seed + 1")
        noise_seed = self.renderer.seed if seed is None else seed
        if not (
            isinstance(observation, bool)
            or (
                isinstance(observation, str)
                and observation in ("fast", "conditional", "gaussian_reparameterized")
            )
        ):
            raise ValueError("Invalid CT observation mode")
        conditional = observation == "conditional"
        upstream = scanner_controls
        if conditional and scanner_controls is not None:
            upstream = dataclasses.replace(
                scanner_controls, blur_sigma_px=None, electronic_noise_counts=None
            )
        if (
            observation
            and not gaussian
            and (has_trainable(material_controls) or has_trainable(upstream))
        ):
            raise ValueError(
                "Sampled Poisson observations have no pathwise gradient; use expectation"
            )
        if (
            observation is True
            and not has_overrides(material_controls)
            and not has_overrides(scanner_controls)
        ):
            # A tiny reordered expected-count difference can change Poisson's
            # rejection sampling and hence later draws from the same seed. Keep
            # the original default observation path exactly, rather than claiming
            # seeded image equivalence from a close deterministic signal alone.
            reference_renderer = self.renderer
            if seed is not None:
                reference_renderer = copy.copy(self.renderer)
                reference_renderer.seed = noise_seed
            result = reference_renderer.render(self.prepared, self.frames)
            acq = self.prepared.acquisition
            with control_scope():
                model = tensor_effects.build_spectrum(
                    acq,
                    iodine=tensor_materials.has_iodine(self.prepared.materials),
                    device=self.device,
                )
                air = torch.as_tensor(acq.photons_per_ray, device=self.device, dtype=torch.float64)
                if model is not None:
                    air = air * model.air_transmission
                variance = tensor_effects.electronic_variance(acq, device=self.device)
            return TensorCTResult(
                result.line_integrals,
                air * torch.exp(-result.line_integrals),
                air,
                result.projections,
                result.reconstruction_hu if reconstruct else None,
                variance,
                dict(
                    renderer="TensorCTRenderer",
                    geometry=self.stats(),
                    observation="original seeded reference",
                    seed=noise_seed,
                    reference=result.metadata(),
                ),
            )
        self.prepare_basis()
        with control_scope(), tensor_effects.gaussian_precision(self.scatter_precision):
            return self._render(
                material_controls,
                scanner_controls,
                observation,
                reconstruct,
                noise_seed,
                counts_transform,
                linearized_transform,
            )

    def reconstruct_linearized(self, projections, scanner_controls=None):
        """Canonical fixed-geometry FDK for live post-water projections (full HU)."""
        self._validate()
        acquisition, renderer = self.prepared.acquisition, self.renderer
        grid = renderer.reconstruction_grid(self.prepared)
        precision, backend = renderer.fdk_precision, self.fdk_backend
        if precision == "auto":
            precision = reconstruction.execution_precision(
                projections.detach(), acquisition, grid, "auto"
            )
            if precision == "torch":
                precision, backend = "mixed", "torch"
        # If native paired reconstruction has already selected an operator, cached
        # reconstruction must use that same policy, not silently drift.
        policy = getattr(self, "_linearized_operator_policy", None)
        if policy is not None and (precision, backend) != policy:
            raise RuntimeError("Cached CT reconstruction operator differs from native")
        with control_scope():
            return mu_to_hu(
                reconstruction.fdk(
                    projections,
                    acquisition,
                    grid,
                    renderer.window,
                    selected=self.selected.copy(),
                    weights=renderer.weights,
                    precision=precision,
                    backend=backend,
                ),
                acquisition.kvp,
            )

    def render_spectral(self, **kwargs):
        """Ideal energy-window counts and known-material mono projections; opt-in."""
        from cardioforger.imaging.ct.spectral import render_spectral

        return render_spectral(self, **kwargs)

    def _render(
        self,
        material_controls,
        scanner_controls,
        observation,
        reconstruct,
        seed,
        counts_transform=None,
        linearized_transform=None,
    ):
        p, r, acq = self.prepared, self.renderer, self.prepared.acquisition
        model = tensor_effects.build_spectrum(
            acq,
            scanner_controls,
            iodine=tensor_materials.has_iodine(p.materials, material_controls),
            device=self.device,
        )
        count_domain = (
            acq.exposure.samples > 1
            or acq.scatter.strength > 0
            or acq.fluence_profile.active
            or (
                scanner_controls is not None
                and any(
                    getattr(scanner_controls, name) is not None
                    for name in ("scatter_strength", "bowtie_mm_al", "heel_mm_al")
                )
            )
        )
        if self._stream is not None and count_domain:
            coefficients = self._frame_coefficients(material_controls)
            counts, air = self._stream.expected_counts(
                coefficients,
                scanner_controls,
                tensor_materials.has_iodine(p.materials, material_controls),
            )
        else:
            sample_counts, raw_attenuation, offsets = [], [], []
            air = None
            for slots, integrals in self._sample_integrals(material_controls):
                attenuation, air = tensor_effects.spectral_projection(
                    integrals, model, acq, scanner_controls
                )
                counts = tensor_effects.scatter_counts(
                    air * torch.exp(-attenuation), air, attenuation, acq, scanner_controls
                )
                sample_counts.append(counts)
                if not count_domain:
                    raw_attenuation.append(attenuation)
                offsets.extend(slots)
            counts = torch.cat(sample_counts)
            order = np.argsort(offsets)
            counts = counts[torch.as_tensor(order, device=self.device)]
            # Average each exposure only after its spectral exponential and scatter.
            counts = counts.reshape(
                -1, acq.exposure.samples, acq.detector_rows, acq.detector_cols
            ).mean(1)
        air = torch.as_tensor(air, device=self.device, dtype=counts.dtype)
        if self.selected.all():
            expected = counts
        else:
            expected = air.expand(acq.projections, acq.detector_rows, acq.detector_cols).clone()
            expected[torch.tensor(self.selected, device=self.device)] = counts
        if count_domain:
            line_integrals = -torch.log((expected / air).clamp(min=torch.finfo(counts.dtype).tiny))
        else:
            line_integrals = torch.zeros_like(expected, dtype=getattr(torch, r.projection_dtype))
            values = torch.cat(raw_attenuation)[torch.as_tensor(order, device=self.device)]
            line_integrals[torch.tensor(self.selected, device=self.device)] = values.to(
                line_integrals.dtype
            )
        ideal = acq.detector.blur_sigma_px == 0 and (
            scanner_controls is None or scanner_controls.blur_sigma_px is None
        )
        noise_diagnostics = {}
        if not count_domain and ideal and not (observation and acq.noise):
            electronic = scanner_value(
                acq, scanner_controls, "electronic_noise_counts", device=self.device
            )
            measured = line_integrals + electronic * 0
        else:
            with tensor_effects.gaussian_precision("float64"):
                measured = tensor_effects.apply_detector(
                    expected,
                    air,
                    acq,
                    scanner_controls,
                    seed=seed,
                    observation=observation,
                    floor_counts=None if count_domain else 1.0,
                    conditional=observation == "conditional",
                    diagnostics=noise_diagnostics,
                )
        physical_measured = None
        if counts_transform is not None:
            transformed = counts_transform(expected)
            if (
                transformed.shape != expected.shape
                or transformed.device != expected.device
                or transformed.dtype != expected.dtype
            ):
                raise ValueError("CT counts transform must preserve shape, device and dtype")
            if not torch.isfinite(transformed).all() or bool((transformed <= 0).any()):
                raise ValueError("CT transformed expected counts must be finite and positive")
            physical_measured = measured
            with tensor_effects.gaussian_precision("float64"):
                disturbed_detector = tensor_effects.apply_detector(
                    transformed,
                    air,
                    acq,
                    scanner_controls,
                    seed=seed,
                    observation=observation,
                    floor_counts=None if count_domain else 1.0,
                )
                if not count_domain and ideal and observation is False:
                    # Preserve the ideal shortcut bitwise at unit gain.
                    physical_detector = tensor_effects.apply_detector(
                        expected,
                        air,
                        acq,
                        scanner_controls,
                        seed=seed,
                        observation=False,
                        floor_counts=1.0,
                    )
                    measured = measured + (disturbed_detector - physical_detector)
                else:
                    measured = disturbed_detector
        if linearized_transform is not None and physical_measured is None:
            physical_measured = measured
        pre_transform_projections = None
        if physical_measured is not None:
            # Native paired path only: both references stay live, with nonreentrant
            # recomputation instead of retaining both complete water/FDK graphs.
            output_grid = r.reconstruction_grid(p)
            operator_policy = {"initial_backend": self.fdk_backend}
            arguments = (
                model,
                acq,
                scanner_controls,
                output_grid,
                r,
                self.selected.copy(),
                operator_policy,
            )
            measured, hu, pre_transform_projections = _checkpoint_paired_reconstruction(
                measured.to(line_integrals.dtype),
                *arguments,
                return_projection=True,
                linearized_transform=linearized_transform,
                return_pre_transform=True,
            )
            fidelity_reference_hu = _checkpoint_paired_reconstruction(
                physical_measured.to(line_integrals.dtype),
                *arguments,
                return_projection=False,
            )
            fdk_backend = operator_policy["backend"]
            self._linearized_operator_policy = (operator_policy["precision"], fdk_backend)
        else:
            measured = measured.to(line_integrals.dtype)
            measured = tensor_effects.water_linearise(measured, model, acq, scanner_controls)
            hu = None
            fidelity_reference_hu = None
            fdk_backend = self.fdk_backend
            if reconstruct:
                output_grid = r.reconstruction_grid(p)
                if r.fdk_precision == "auto":
                    precision = reconstruction.execution_precision(
                        measured.detach(), acq, output_grid, "auto"
                    )
                    if precision == "torch":
                        precision, fdk_backend = "mixed", "torch"
                else:
                    precision = r.fdk_precision
                hu = mu_to_hu(
                    reconstruction.fdk(
                        measured,
                        acq,
                        output_grid,
                        r.window,
                        selected=self.selected.copy(),
                        weights=r.weights,
                        precision=precision,
                        backend=fdk_backend,
                    ),
                    acq.kvp,
                )
        variance = tensor_effects.electronic_variance(acq, scanner_controls, device=self.device)
        return TensorCTResult(
            line_integrals,
            expected,
            air,
            measured,
            hu,
            variance,
            dict(
                renderer="TensorCTRenderer",
                geometry=self.stats(),
                observation=(
                    "Gaussian reparameterized approximation"
                    if observation == "gaussian_reparameterized"
                    else "conditional sampled"
                    if observation == "conditional"
                    else "fast sampled"
                    if observation == "fast"
                    else "sampled"
                    if observation
                    else "deterministic expected counts"
                ),
                noise_derivatives=(
                    "Live dose-dependent Gaussian variance; hard floor derivative zero when clipped"
                    if observation == "gaussian_reparameterized"
                    else "Fixed Poisson draws; conditional blur/read-noise pathwise derivatives"
                    if observation == "conditional"
                    else "Poisson draws excluded; electronic variance exposed separately"
                ),
                seed=seed,
                gaussian_noise=noise_diagnostics,
                count_domain=count_domain,
                projector_backend=self.projector_backend,
                fdk_backend=fdk_backend,
                acquisition_sha256=acq.identity(),
                native_times_s=self.sample_times.tolist(),
                sample_frame_indices=self.sample_frames.tolist(),
                selected=self.selected.tolist(),
            ),
            fidelity_reference_hu,
            pre_transform_projections,
        )
