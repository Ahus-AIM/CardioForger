"""Opt-in, sampled actual-material attenuation relative to the frozen medium.

The baseline spectral operator remains intact. Signed carrier-frequency path
corrections cancel its excess loss in known blood/water and add loss in denser
tissues. Unknown coverage keeps the reference law. Harmonic generation uses the
same sampled ray's ordered material segments; coherent TX-pair build-up is a
declared separable approximation, not a heterogeneous nonlinear wave solver.
"""

import copy
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.autograd.function import once_differentiable

DB_CM_TO_NP_M = 100 * math.log(10) / 20
_KERNELS = {}


class _MaterialRayAdjoint(torch.autograd.Function):
    """Recompute owned rays locally and hold the sampled labels and count fixed."""

    @staticmethod
    def forward(ctx, tracer, points, element_x, coefficients):
        ctx.tracer = copy.copy(tracer)
        integrals = tracer._cuda(points, element_x)
        totals = integrals[:2] if coefficients.requires_grad else ()
        ctx.save_for_backward(
            points,
            element_x,
            tracer.native,
            tracer.environment,
            tracer.affine,
            coefficients,
            *totals,
        )
        return integrals

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_a1, grad_a2, grad_b, grad_length):
        points, element_x, native, environment, affine, coefficients, *totals = ctx.saved_tensors
        tracer = copy.copy(ctx.tracer)
        tracer.native, tracer.environment = native, environment
        tracer.affine, tracer.coefficients = affine, coefficients
        grad_table = None
        table_arguments = ()
        if totals:
            grad_table = torch.zeros_like(coefficients)
            table_arguments = (
                *totals,
                grad_a1.contiguous(),
                grad_a2.contiguous(),
                grad_b.contiguous(),
                grad_table,
            )
        slope_a1, slope_a2, slope_b, length = tracer._cuda(
            points, element_x, length_derivative=True, table_arguments=table_arguments
        )
        if not any(ctx.needs_input_grad[1:3]):
            return None, None, None, grad_table
        total = grad_length + grad_a1 * slope_a1 + grad_a2 * slope_a2 + grad_b * slope_b
        # At the ray origin use the zero subgradient of the Euclidean norm.
        ratio = total / torch.where(length > 0, length, 1.0)
        dx = points[:, :1].double() - torch.nn.functional.pad(element_x.double(), (1, 0))
        grad_x = ratio * dx
        grad_points = None
        if ctx.needs_input_grad[1]:
            grad_points = torch.cat(
                (grad_x.sum(1, keepdim=True), points[:, 1:] * ratio.sum(1, keepdim=True)),
                dim=1,
            ).to(points.dtype)
        grad_elements = None
        if ctx.needs_input_grad[2]:
            grad_elements = -grad_x[:, 1:].sum(0).to(element_x.dtype)
        return None, grad_points, grad_elements, grad_table


def reference_buildup(length_m, alpha1_np_m, alpha2_np_m):
    """B=P2/P1(endpoint)^2 in metres, with constant unit generation density."""
    difference = float(alpha2_np_m) - 2 * float(alpha1_np_m)
    length = float(length_m)
    return length if difference == 0 else -math.expm1(-difference * length) / difference


def integrate_segments(alpha1_np_m, alpha2_np_m, lengths_m):
    """Ordered slab oracle: return (A1, A2, B metres), without r_ref scaling."""
    total1 = total2 = buildup = 0.0
    for a1, a2, length in zip(alpha1_np_m, alpha2_np_m, lengths_m, strict=True):
        a1, a2, length = float(a1), float(a2), float(length)
        if not all(math.isfinite(x) and x >= 0 for x in (a1, a2, length)):
            raise ValueError("Finite nonnegative attenuation and segment lengths required")
        difference = a2 - 2 * a1
        buildup = buildup * math.exp(-difference * length) + reference_buildup(length, a1, a2)
        total1 += a1 * length
        total2 += a2 * length
    return total1, total2, buildup


class MaterialPathAttenuation:
    """Piecewise constant ownership, midpoint rays, exact integration per slab.

    Native grid and static environment contain canonical part IDs. ``affine``
    maps probe metres directly to static voxel coordinates (row vector, 3x4).
    A negative/unbound part ID retains reference attenuation, never water.
    """

    allow_reference_cancellation = True
    execution_policy = "reference"

    def __init__(
        self,
        native,
        low_m,
        spacing_m,
        environment,
        affine,
        coefficients,
        reference,
        *,
        frequency_hz,
        fundamental_hz,
        receive_hz,
        step_m=0.0005,
        harmonic=True,
        metadata=None,
    ):
        self.native = native.to(dtype=torch.int32).contiguous()
        environment_dtype = torch.int16 if environment.dtype == torch.int16 else torch.int32
        self.environment = environment.to(
            device=native.device, dtype=environment_dtype
        ).contiguous()
        self.low = tuple(float(x) for x in low_m)
        self.spacing = float(spacing_m)
        self.step = float(step_m)
        if min(self.spacing, self.step) <= 0:
            raise ValueError("Positive material voxel and path step required")
        self.affine = torch.as_tensor(
            affine, device=native.device, dtype=torch.float64
        ).contiguous()
        self.coefficients = torch.as_tensor(
            coefficients, device=native.device, dtype=torch.float64
        ).contiguous()
        if (
            self.native.ndim != 3
            or self.environment.ndim != 3
            or self.affine.shape != (3, 4)
            or self.coefficients.ndim != 2
            or self.coefficients.shape[1] != 2
            or not bool(torch.isfinite(self.coefficients).all())
            or bool((self.coefficients < 0).any())
        ):
            raise ValueError(
                "Finite nonnegative paired material laws and3D ownership grids required"
            )
        self.reference = tuple(float(x) for x in reference)
        self._reference_row = None
        self.frequency = float(frequency_hz)
        self.fundamental = float(fundamental_hz)
        self.receive = float(receive_hz)
        self.harmonic = bool(harmonic)
        self.calls = 0
        self.metadata = dict(
            metadata or {},
            model="actual material carrier-frequency path cancellation",
            path_step_m=self.step,
            native_voxel_m=self.spacing,
            cuda_precision=(
                "FP32 midpoint traversal and normal-range buildup; FP64 attenuation sums, "
                "extreme buildup, ray length/count and ambiguous voxel-face ownership; "
                "independent FP64 CUDA oracle retained"
            ),
            unknown_policy="reference medium, no negative/zero-material inference",
            spectral_scope=(
                "Existing baseline band tilt retained; tissue corrections at actual f1/f2 carriers"
            ),
            harmonic_buildup=(
                "ordered sampled-ray recurrence; separable geometric-mean TX-pair approximation"
            ),
        )

    def at_frequency(self, frequency_hz):
        if frequency_hz not in (self.fundamental, self.receive):
            raise ValueError("Material path view supports the configured TX/RX frequencies only")
        view = copy.copy(self)
        view.frequency = float(frequency_hz)
        view.metadata = dict(self.metadata, frequency_hz=float(frequency_hz))
        return view

    def reference_provider(self):
        return self

    def with_coefficients(self, coefficients):
        """Rebind paired attenuation coefficients while retaining sampled ownership."""
        if (
            not isinstance(coefficients, torch.Tensor)
            or coefficients.shape != self.coefficients.shape
            or coefficients.device != self.native.device
            or not coefficients.is_floating_point()
            or not bool(torch.isfinite(coefficients).all())
            or bool((coefficients < 0).any())
        ):
            raise ValueError("Expected finite nonnegative coefficients for the owned material IDs")
        tracer = copy.copy(self)
        tracer.metadata = dict(self.metadata, material_coefficients="runtime tensor values")
        tracer.coefficients = coefficients.to(torch.float64).contiguous()
        return tracer

    def with_reference(self, reference):
        """Bind the live bulk law for unassigned IDs and uncovered path samples."""
        if not hasattr(self, "role_by_id") or self._reference_row is not None:
            raise ValueError("Live reference attenuation requires canonical material owners")
        if reference.shape != (2,) or reference.device != self.coefficients.device:
            raise ValueError("Reference attenuation requires two device coefficients")
        assigned = getattr(self, "_live_reference_assigned", None)
        if assigned is None:
            assigned = torch.zeros(
                len(self.coefficients), dtype=torch.bool, device=reference.device
            )
            assigned[list(self.role_by_id)] = True
            self._live_reference_assigned = assigned
        tracer = copy.copy(self)
        tracer._reference_row = len(self.coefficients)
        reference = reference.to(self.coefficients)
        tracer.coefficients = torch.cat(
            (torch.where(assigned[:, None], self.coefficients, reference), reference[None])
        )
        return tracer

    def with_role_scales(self, scales, material_roles):
        """Rebind the native role attenuation amplitude and power multipliers."""
        from .tensor_appearance import scalar_control

        baseline = self.coefficients
        attenuation = "attenuation_db_cm_at_1mhz"
        power = "attenuation_power"
        roles = tuple(sorted(set(self.role_by_id.values())))
        allowed = {(role, field) for role in roles for field in (attenuation, power)}
        unknown = scales.keys() - allowed
        if unknown:
            raise ValueError(f"Unknown material path scales: {sorted(unknown)}")

        basis = getattr(self, "_role_attenuation_basis", None)
        if basis is None:
            index = {role: i for i, role in enumerate(roles, start=1)}
            groups = baseline.new_tensor(
                [index.get(self.role_by_id.get(i), 0) for i in range(len(baseline))],
                dtype=torch.long,
            )
            exponents = baseline.new_tensor([material_roles[r].attenuation_power for r in roles])
            frequency = baseline.new_tensor((self.fundamental, self.receive)) / 1e6
            basis = self._role_attenuation_basis = (groups, exponents, frequency)
        groups, exponents, frequency = basis
        unit = baseline.new_ones(())

        def values(field):
            return torch.stack(
                [
                    scalar_control(scales.get((r, field), unit), baseline, f"{r}.{field}")
                    for r in roles
                ]
            )

        if not roles:
            return self
        exponent = exponents * (values(power) - 1)
        factors = values(attenuation)[:, None] * frequency.pow(exponent[:, None])
        factors = torch.cat((baseline.new_ones(1, 2), factors))
        return self.with_coefficients(baseline * factors[groups])

    def part_ids(self, points):
        """The same midpoint ownership as the ray kernel, for thin path audits."""
        q = points.double()
        index = torch.floor((q - q.new_tensor(self.low)) / self.spacing).long()
        shape = index.new_tensor(self.native.shape)
        inside = ((index >= 0) & (index < shape)).all(-1)
        result = torch.full((len(q),), -1, device=q.device, dtype=torch.int32)
        selected = index[inside]
        result[inside] = self.native[selected[:, 0], selected[:, 1], selected[:, 2]]
        outside = (~inside).nonzero().flatten()
        index = torch.floor(q[outside] @ self.affine[:, :3].T + self.affine[:, 3]).long()
        valid = ((index >= 0) & (index < index.new_tensor(self.environment.shape))).all(-1)
        selected = index[valid]
        result[outside[valid]] = self.environment[
            selected[:, 0], selected[:, 1], selected[:, 2]
        ].to(result.dtype)
        return result

    def _part_cpu(self, point):
        index = np.floor((point - np.asarray(self.low)) / self.spacing).astype(int)
        if all(0 <= index[k] < self.native.shape[k] for k in range(3)):
            return int(self.native[tuple(index)])
        affine = self.affine.cpu().numpy()
        index = np.floor(affine[:, :3] @ point + affine[:, 3]).astype(int)
        if all(0 <= index[k] < self.environment.shape[k] for k in range(3)):
            return int(self.environment[tuple(index)])
        return -1

    def integrate(self, points, element_x):
        """Actual dimensionless A1/A2 and B metres, plus geometric ray length."""
        if self.affine.requires_grad:
            raise NotImplementedError("Material ownership transform gradients are unavailable")
        if torch.is_grad_enabled() and (
            points.requires_grad or element_x.requires_grad or self.coefficients.requires_grad
        ):
            if not points.is_cuda:
                raise NotImplementedError("Material ray backward requires CUDA")
            return _MaterialRayAdjoint.apply(self, points, element_x, self.coefficients)
        if points.is_cuda:
            return self._cuda(points, element_x)
        arrays = [np.zeros((len(points), len(element_x) + 1)) for _ in range(4)]
        table = self.coefficients.detach().cpu().numpy()
        fallback = self.reference if self._reference_row is None else table[self._reference_row]
        for i, q in enumerate(points.detach().double().numpy()):
            for j, x in enumerate([0.0, *element_x.detach().double().tolist()]):
                start = np.array([x, 0.0, 0.0])
                delta = q - start
                length = float(np.linalg.norm(delta))
                count = max(1, math.ceil(length / self.step))
                rows = []
                for k in range(count):
                    part = self._part_cpu(start + (k + 0.5) / count * delta)
                    rows.append(table[part] if 0 <= part < len(table) else fallback)
                a = np.asarray(rows)
                values = integrate_segments(a[:, 0], a[:, 1], np.full(count, length / count))
                for target, value in zip(arrays, (*values, length), strict=True):
                    target[i, j] = value
        return tuple(torch.from_numpy(a).to(points.device) for a in arrays)

    def _cuda(
        self, points, element_x, *, reference=False, length_derivative=False, table_arguments=()
    ):
        import cupy

        index = points.device.index or 0
        compact_environment = self.environment.dtype == torch.int16
        key = (index, reference, length_derivative, bool(table_arguments), compact_environment)
        if key not in _KERNELS:
            with cupy.cuda.Device(index):
                options = ("--std=c++17", "--fmad=false")
                if reference:
                    options += ("-DMATERIAL_REFERENCE",)
                if length_derivative:
                    options += ("-DMATERIAL_LENGTH_DERIVATIVE",)
                if compact_environment:
                    options += ("-DMATERIAL_COMPACT_ENVIRONMENT",)
                if table_arguments:
                    options += ("-DMATERIAL_COEFFICIENT_ADJOINT",)
                _KERNELS[key] = cupy.RawKernel(
                    Path(__file__).with_suffix(".cu").read_text(),
                    "material_rays",
                    options=options,
                )
        q = points.detach().double().contiguous()
        x = element_x.detach().double().contiguous()
        result = torch.empty((4, len(q), len(x) + 1), device=q.device, dtype=torch.float64)
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
        ):
            tensor = cupy.from_dlpack
            count = len(q) * (len(x) + 1)
            args = (
                tensor(q),
                tensor(x),
                np.int32(len(q)),
                np.int32(len(x)),
                tensor(self.native),
                *(np.int32(v) for v in self.native.shape),
                *(np.float64(v) for v in self.low),
                np.float64(self.spacing),
                tensor(self.environment),
                *(np.int32(v) for v in self.environment.shape),
                tensor(self.affine.detach()),
                tensor(self.coefficients.detach()),
                np.int32(len(self.coefficients)),
                np.int32(-1 if self._reference_row is None else self._reference_row),
                *(np.float64(v) for v in self.reference),
                np.float64(self.step),
                tensor(result),
                *(tensor(value.detach()) for value in table_arguments),
            )
            _KERNELS[key](((count + 127) // 128,), (128,), args)
        return tuple(result.unbind(0))

    def __call__(self, points, element_x):
        return self._factors(self.integrate(points, element_x))

    def paired_factors(self, other, points, element_x):
        """Evaluate two frequency views from one ray pass, with no persistent cache.

        Only canonical providers sharing the complete integration inputs qualify.
        Independently configured or overridden providers keep their separate paths.
        """
        if type(self) is not MaterialPathAttenuation or type(other) is not MaterialPathAttenuation:
            return None
        arrays = ("native", "environment", "affine", "coefficients")
        parameters = (
            "low",
            "spacing",
            "step",
            "reference",
            "_reference_row",
            "fundamental",
            "receive",
        )
        if any(getattr(self, key) is not getattr(other, key) for key in arrays) or any(
            getattr(self, key) != getattr(other, key) for key in parameters
        ):
            return None
        integrals = self.integrate(points, element_x)
        return self._factors(integrals), other._factors(integrals)

    def _factors(self, integrals):
        a1, a2, buildup, length = integrals
        reference_pair = (
            self.reference
            if self._reference_row is None
            else self.coefficients[self._reference_row]
        )
        ref1, ref2 = reference_pair
        if self.frequency == self.fundamental:
            log_factor = ref1 * length - a1
            if self.harmonic:
                difference = ref2 - 2 * ref1
                if self._reference_row is None:
                    reference = (
                        length
                        if difference == 0
                        else -torch.expm1(-difference * length) / difference
                    )
                else:
                    u = difference * length
                    small = u.abs() < 1e-4
                    safe = torch.where(small, 1.0, u)
                    series = 1 - u / 2 + u.square() / 6 - u.pow(3) / 24
                    reference = length * torch.where(small, series, -torch.expm1(-u) / safe)
                ratio = torch.where(
                    length > 0, buildup / reference.clamp_min(1e-300), torch.ones_like(length)
                )
                log_factor = log_factor + 0.5 * ratio.clamp_min(1e-300).log()
        elif self.frequency == self.receive:
            log_factor = ref2 * length - a2
        else:
            raise ValueError("Unconfigured material attenuation frequency")
        if not bool(torch.isfinite(log_factor).all()) or bool((log_factor > 80).any()):
            raise ValueError(
                "Nonfinite or unrepresentable reference cancellation; no clipped fallback"
            )
        self.calls += 1
        return log_factor.exp().float()


def prepare_material_paths(prepared, engine, vertices_world, time_s, layer):
    """Bind native dynamic ownership plus every configured canonical scene paint."""
    from cardioforger.imaging import parts as mp
    from cardioforger.imaging.volume import VoxelGrid, rasterize_grid

    probe = prepared.scene["probe"]
    host_vertices = (
        np.asarray(vertices_world, dtype=np.float64)
        if isinstance(vertices_world, np.ndarray)
        else None
    )
    vertices = (
        torch.tensor(host_vertices, dtype=torch.float64, device=engine.device)
        if host_vertices is not None
        else torch.as_tensor(vertices_world, dtype=torch.float64, device=engine.device)
    )
    rotation = np.asarray(probe.rotation())
    origin = np.asarray(probe.origin_m)
    local = (vertices - vertices.new_tensor(origin)) @ vertices.new_tensor(rotation.T)
    spacing = float(engine.protocol.realism.voxel_m)
    low = local.amin(0).cpu().numpy() - 2 * spacing
    high = local.amax(0).cpu().numpy() + 2 * spacing
    shape = tuple(int(v) for v in np.ceil((high - low) / spacing))
    if math.prod(shape) > 128_000_000:
        raise ValueError(
            "Actual native material grid exceeds128million voxels; no silent coarsening"
        )
    grid = VoxelGrid(
        tuple(origin + low @ rotation), spacing, shape, rotation=tuple(map(tuple, rotation.T))
    )
    frame = replace(
        prepared.scene["frame"],
        positions_m=vertices.cpu().numpy() if host_vertices is None else host_vertices,
        time_s=float(time_s),
    )
    volume = rasterize_grid(frame, prepared.parts, grid, engine.device)
    ids = volume.part_id
    # Meshing closure38 has no biological membrane.39's canonical layer restores
    # its lateral wall after first classifying the raw block as blood.
    for label in mp.NATIVE_BLOOD_PASSAGE_LABELS:
        ids[ids == label] = mp.PROXY_ID_OFFSET + label
    ids, counts = prepared.imaging_scene.paint(ids, grid, frame)
    p = engine.protocol
    f1, f2 = p.center_frequency_hz, p.receive_frequency_hz
    reference = tuple(
        p.attenuation_db_cm_mhz * (f / 1e6) ** p.attenuation_power * DB_CM_TO_NP_M for f in (f1, f2)
    )
    identifiers = mp.part_ids()
    size = max(identifiers.values()) + 1
    table = np.broadcast_to(reference, (size, 2)).copy()
    for name, assignment in prepared.materials.assignment.parts.items():
        if name not in identifiers or name.endswith(("Heart (fitted)", "HOLE")):
            continue
        role = prepared.materials.properties.roles[assignment.role]
        table[identifiers[name]] = [
            role.attenuation_db_cm_at_1mhz * (f / 1e6) ** role.attenuation_power * DB_CM_TO_NP_M
            for f in (f1, f2)
        ]
    matrix = rotation @ layer._matrix.cpu().numpy() / layer._spacing
    offset = (
        origin @ layer._matrix.cpu().numpy()
        + layer._offset.cpu().numpy()
        - layer._origin.cpu().numpy()
    ) / layer._spacing + 0.5
    affine = np.column_stack((matrix.T, offset))
    result = MaterialPathAttenuation(
        ids,
        low,
        spacing,
        layer.environment_ids(frame.positions_m)
        if callable(getattr(layer, "environment_ids", None))
        else layer._ids,
        affine,
        table,
        reference,
        frequency_hz=f2,
        fundamental_hz=f1,
        receive_hz=f2,
        step_m=p.realism.path_step_m,
        harmonic=p.harmonic == 2,
        metadata=dict(
            source_time_s=float(time_s),
            native_grid_shape=list(shape),
            painted_counts=counts,
            anatomy_identity=layer.anatomy_identity,
            effective_material_identity=prepared.materials.properties.sha256,
            native_source_identity=frame.source_identity,
        ),
    )
    result.role_by_id = {
        identifiers[name]: assignment.role
        for name, assignment in prepared.materials.assignment.parts.items()
        if name in identifiers and not name.endswith(("Heart (fitted)", "HOLE"))
    }
    return result
