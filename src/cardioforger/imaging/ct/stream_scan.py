"""Bounded-memory expected counts and VJP for scans beyond the basis cache quota.

Forward keeps only FP32 channel integrals. Backward replays the unchanged spectral and
scatter laws from them batch by batch and transposes through fixed anatomy, so its graph
never spans the scan. Coefficients stay linear controls of the fixed component basis.
"""

import dataclasses
import math
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from cardioforger.imaging.ct import (
    stream_projector_cuda,
    tensor_effects,
    tensor_materials,
)
from cardioforger.imaging.ct.cache_rasters import prepared_rasters
from cardioforger.imaging.ct.tensor_controls import control_scope

_BATCH_VIEWS = 16


def eligible(geometry):
    p = geometry.prepared
    ids = [i for group in geometry._components for i in group]
    return (
        geometry.device.type == "cuda"
        and geometry.projector_backend in ("fused", "auto")
        and geometry.cache_projector != "reference"
        and len(geometry.slab_plan) == 1
        and geometry.slab_plan[0][1] is None
        and len(ids) == len(set(ids))
        and len(geometry._components) + len(geometry._texture_roles)
        <= stream_projector_cuda.MAX_COLUMNS
        and p.grid.shape[0] * p.grid.shape[1] * p.grid.shape[2] < 1 << 31
    )


def _host_storage_required(geometry):
    """Keep scan working memory separate from retained, immutable pose tensors."""
    voxels = math.prod(geometry.prepared.grid.shape)
    retained = voxels * (2 + 4 * len(geometry._texture_roles)) * len(geometry.groups)
    free, _ = torch.cuda.mem_get_info(geometry.device)
    return retained > 0.4 * max(0, free - geometry.prepared.cache.budget_bytes)


def _check_host_capacity(geometry):
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    needed = (
        math.prod(geometry.prepared.grid.shape)
        * (2 + 4 * len(geometry._texture_roles))
        * len(geometry.groups)
    )
    if needed > 0.6 * available:
        raise MemoryError(f"CT pose cache needs {needed} host bytes; available {available}")


def _host_tensor(value):
    result = torch.empty_like(value, device="cpu", pin_memory=True)
    result.copy_(value)
    return result


class StreamedBasis:
    """Fixed per-pose owners/textures; contains no material or scanner values."""

    def __init__(self, geometry):
        p = geometry.prepared
        p.grid.require_axis_aligned("Streamed CT basis")
        self.geometry, self.materials = geometry, len(geometry._components)
        lookup = torch.full(
            (1 + max(i for group in geometry._components for i in group),),
            -1,
            dtype=torch.int32,
            device=geometry.device,
        )
        for column, group in enumerate(geometry._components):
            lookup[list(group)] = column
        self.poses, self.pose_slots = [], []
        self.host_storage = _host_storage_required(geometry)
        if self.host_storage:
            _check_host_capacity(geometry)
        samples = p.acquisition.exposure.samples
        with torch.inference_mode(False), torch.no_grad():
            for frame_index, slots, grid, _z, raster in prepared_rasters(
                geometry, parallel=not self.host_storage
            ):
                if int(raster.part_id.max()) >= len(lookup) or int(raster.part_id.min()) < 0:
                    raise ValueError("Raster contains part IDs absent from CT material assignment")
                owners = lookup[raster.part_id.long()]
                if int(owners.min()) < 0:
                    raise ValueError("Raster contains part IDs absent from CT material assignment")
                texture = tensor_materials.texture_basis(raster, p)
                if geometry._texture_roles:
                    fields = torch.stack([texture[r] for r in geometry._texture_roles])
                    owners = owners | (
                        (fields != 0).any(0).int() * stream_projector_cuda.TEXTURE_FLAG
                    )
                else:
                    fields = torch.empty((0, *grid.shape), device=geometry.device)
                owners = owners.to(torch.uint8).contiguous()
                del raster, texture
                dense_slots = tuple(geometry._slot_offset[slot] for slot in slots)
                self.pose_slots.append(dense_slots)
                cells = stream_projector_cuda.uniform_cells(owners).contiguous()
                fields = fields.contiguous()
                if self.host_storage:
                    owners, cells, fields = map(_host_tensor, (owners, cells, fields))
                self.poses.append(
                    (
                        frame_index,
                        [
                            float(geometry.sample_angles[slot // samples, slot % samples])
                            for slot in slots
                        ],
                        torch.tensor(
                            dense_slots,
                            device=geometry.device,
                            dtype=torch.int64,
                        ),
                        owners,
                        cells,
                        fields,
                    )
                )
        p.cache.clear()  # Owners and textures now hold everything this basis reads.

    def _device_fields(self, owners, cells, fields):
        if self.host_storage:
            return tuple(
                value.to(self.geometry.device, non_blocking=True)
                for value in (owners, cells, fields)
            )
        return owners, cells, fields

    def expected_counts(self, coefficients, scanner_controls, iodine):
        """Selected-view expected counts and air, differentiable in both control sets."""
        names, leaves = [], []
        if scanner_controls is not None:
            for field in dataclasses.fields(scanner_controls):
                value = getattr(scanner_controls, field.name)
                if isinstance(value, torch.Tensor):
                    names.append(field.name)
                    leaves.append(value)
        return _Scan.apply(self, scanner_controls, iodine, tuple(names), coefficients, *leaves)

    def integrals(self, coefficients):
        geometry = self.geometry
        acq = geometry.prepared.acquisition
        output = torch.empty(
            len(geometry._slot_ids),
            coefficients.shape[1],
            acq.detector_rows,
            acq.detector_cols,
            dtype=torch.float32,
            device=geometry.device,
        )
        for row, (_frame, angles, slots, owners, cells, fields) in enumerate(self.poses):
            owners, cells, fields = self._device_fields(owners, cells, fields)
            stream_projector_cuda.forward(
                owners,
                cells,
                fields,
                coefficients[row],
                geometry.prepared.grid,
                acq,
                angles,
                slots,
                output,
                materials=self.materials,
            )
        return output

    @property
    def frames(self):
        return tuple(frame for frame, *_ in self.poses)

    def transpose(self, cotangent, shape, first_slot=0):
        """Transpose a contiguous slot range with local kernel indices, in FP64."""
        geometry = self.geometry
        last_slot = first_slot + len(cotangent)
        if first_slot < 0 or last_slot > len(geometry._slot_ids):
            raise ValueError("Streamed CT transpose slot range is outside the acquisition")
        result = torch.zeros(shape, dtype=torch.float64, device=geometry.device)
        for row, (_frame, angles, _slots, owners, cells, fields) in enumerate(self.poses):
            positions = [
                i for i, slot in enumerate(self.pose_slots[row]) if first_slot <= slot < last_slot
            ]
            if not positions:
                continue
            slots = torch.tensor(
                [self.pose_slots[row][i] - first_slot for i in positions],
                device=geometry.device,
                dtype=torch.int64,
            )
            owners, cells, fields = self._device_fields(owners, cells, fields)
            result[row] = stream_projector_cuda.adjoint(
                owners,
                cells,
                fields,
                cotangent,
                geometry.prepared.grid,
                geometry.prepared.acquisition,
                [angles[i] for i in positions],
                slots,
                materials=self.materials,
            )
        return result


def _counts(integrals, model, acq, controls):
    """The unchanged per-exposure spectral and scatter laws, averaged by view."""
    attenuation, air = tensor_effects.spectral_projection(integrals, model, acq, controls)
    counts = tensor_effects.scatter_counts(
        air * torch.exp(-attenuation), air, attenuation, acq, controls
    )
    return (
        counts.reshape(-1, acq.exposure.samples, acq.detector_rows, acq.detector_cols).mean(1),
        air,
    )


def _fused(model, acq, controls):
    """Whether the primary-only spectral sum applies: the scatter identity and a spectrum."""
    return (
        model is not None
        and acq.scatter.strength == 0
        and (controls is None or controls.scatter_strength is None)
    )


def _spectral_inputs(model, air, integrals):
    """FP32 (channels, bins) ratios, (bins, rows, cols) log weights and (rows, cols) air."""
    channels = [model.water_ratio, model.bone_ratio]
    if model.iodine_ratio is not None:
        channels.append(model.iodine_ratio)
    if len(channels) != integrals.shape[1]:
        raise ValueError("CT spectral basis channel count differs from its material model")
    shape = integrals.shape[-2:]
    bins = len(model.weights)
    ratios = torch.stack([channel.detach().float() for channel in channels]).contiguous()
    log_weights = model.profile_log_weights.detach().float().expand(bins, *shape).contiguous()
    return ratios, log_weights, air.detach().float().expand(*shape).contiguous()


def _fused_backward(ctx, gradient, air_gradient, model, air):
    """Fused closed-form transpose; control cotangents gather once in FP64."""
    acq = ctx.basis.geometry.prepared.acquisition
    channels = [model.water_ratio, model.bone_ratio]
    if model.iodine_ratio is not None:
        channels.append(model.iodine_ratio)
    ratios, log_weights, air32 = _spectral_inputs(model, air, ctx.integrals)
    coefficient_gradient = torch.zeros(ctx.shape, dtype=torch.float64, device=ctx.integrals.device)
    logw_gradient, ratio_gradient = None, None
    batch = _BATCH_VIEWS * acq.exposure.samples
    with torch.no_grad():
        for first in range(0, len(ctx.integrals), batch):
            values = ctx.integrals[first : first + batch]
            views = slice(
                first // acq.exposure.samples, (first + len(values)) // acq.exposure.samples
            )
            cotangent = torch.empty_like(values)
            logw_chunk, ratio_chunk = stream_projector_cuda.spectral_backward(
                values,
                gradient[views].detach().double().contiguous(),
                ratios,
                log_weights,
                air32,
                acq.exposure.samples,
                cotangent,
            )
            coefficient_gradient += ctx.basis.transpose(cotangent, ctx.shape, first)
            if logw_gradient is None:
                logw_gradient, ratio_gradient = logw_chunk, ratio_chunk
            else:
                logw_gradient += logw_chunk
                ratio_gradient += ratio_chunk
            del cotangent
    if not any(value.requires_grad for value in (model.profile_log_weights, air, *channels)):
        return coefficient_gradient
    logw_gradient = logw_gradient.reshape(model.profile_log_weights.shape)
    air_cotangent = (logw_gradient.sum(0, keepdim=False) / air).reshape(air.shape)
    if air_gradient is not None:
        air_cotangent = air_cotangent + air_gradient
    outputs = [(model.profile_log_weights, logw_gradient), (air, air_cotangent)]
    outputs.extend(zip(channels, ratio_gradient, strict=True))
    outputs = [(value, grad) for value, grad in outputs if value.requires_grad]
    torch.autograd.backward([o for o, _ in outputs], [g for _, g in outputs])
    return coefficient_gradient


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, basis, scanner_controls, iodine, names, coefficients, *leaves):
        geometry = basis.geometry
        acq = geometry.prepared.acquisition
        integrals = basis.integrals(coefficients.detach())
        ctx.basis, ctx.scanner_controls, ctx.iodine, ctx.names = (
            basis,
            scanner_controls,
            iodine,
            names,
        )
        ctx.integrals, ctx.shape = integrals, coefficients.shape
        ctx.leaves = tuple(leaf.detach() for leaf in leaves)
        controls = _replace(scanner_controls, names, ctx.leaves)
        model = tensor_effects.build_spectrum(acq, controls, iodine=iodine, device=geometry.device)
        batch = _BATCH_VIEWS * acq.exposure.samples
        counts, air = [], None
        if _fused(model, acq, controls):
            air = tensor_effects.scanner_value(
                acq, controls, "photons_per_ray", device=geometry.device
            )
            air = air * model.air_transmission
            ratios, log_weights, air32 = _spectral_inputs(model, air, integrals)
            counts = stream_projector_cuda.spectral_counts(
                integrals, ratios, log_weights, air32, acq.exposure.samples
            )
            return counts, air
        for first in range(0, len(integrals), batch):
            values = integrals[first : first + batch].double().movedim(1, 0)
            view_counts, air = _counts(values, model, acq, controls)
            counts.append(view_counts)
        return torch.cat(counts), air

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient, air_gradient):
        basis, acq = ctx.basis, ctx.basis.geometry.prepared.acquisition
        device = basis.geometry.device
        coefficient_gradient = torch.zeros(ctx.shape, dtype=torch.float64, device=device)
        with torch.enable_grad():
            leaves = [leaf.clone().requires_grad_() for leaf in ctx.leaves]
            controls = _replace(ctx.scanner_controls, ctx.names, leaves)
            with control_scope():
                model = tensor_effects.build_spectrum(
                    acq, controls, iodine=ctx.iodine, device=device
                )
                if _fused(model, acq, controls):
                    air = tensor_effects.scanner_value(
                        acq, controls, "photons_per_ray", device=device
                    )
                    air = air * model.air_transmission
                    coefficient_gradient = _fused_backward(ctx, gradient, air_gradient, model, air)
                    totals = [
                        torch.zeros_like(leaf) if leaf.grad is None else leaf.grad.detach()
                        for leaf in leaves
                    ]
                    return (
                        None,
                        None,
                        None,
                        None,
                        coefficient_gradient,
                        *totals,
                    )
                totals = [torch.zeros_like(leaf) for leaf in ctx.leaves]
                views = 0
                batch = _BATCH_VIEWS * acq.exposure.samples
                for first in range(0, len(ctx.integrals), batch):
                    values = ctx.integrals[first : first + batch].double().movedim(1, 0)
                    values.requires_grad_()
                    counts, air = _counts(values, model, acq, controls)
                    loss = (counts * gradient[views : views + len(counts)]).sum()
                    if first == 0 and air_gradient is not None:
                        loss = loss + (air * air_gradient).sum()
                    grads = torch.autograd.grad(
                        loss, [values, *leaves], retain_graph=True, allow_unused=True
                    )
                    cotangent = grads[0].movedim(0, 1).float().contiguous()
                    coefficient_gradient += basis.transpose(cotangent, ctx.shape, first)
                    del cotangent
                    for index, value in enumerate(grads[1:]):
                        if value is not None:
                            totals[index] += value
                    views += len(counts)
        return (None, None, None, None, coefficient_gradient, *totals)


def _replace(controls, names, leaves):
    if controls is None:
        return None
    return dataclasses.replace(controls, **dict(zip(names, leaves, strict=True)))
