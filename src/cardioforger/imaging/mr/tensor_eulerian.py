"""Exact stencil/pointwise execution of the illustrative Eulerian MR flow laws.

The explicit Torch reference remains ``tensor_flow.eulerian_flow_factors``.
This module changes execution only: central/one-sided differences, inflow clamp,
velocity spread, masking and instantaneous PC encoding retain their equations.
No velocity, stencil, scalar-control value or autograd graph is cached. Compiled
functions cache executable code only and always run on the caller's CUDA stream.
"""

from functools import lru_cache

import torch

from cardioforger.imaging.mr.tensor_flow import eulerian_flow_factors as _reference


def _difference(value, axis):
    """Unit-cell ``torch.gradient(..., edge_order=1)`` without its temporary lists."""
    size = value.shape[axis]
    first = value.narrow(axis, 1, 1) - value.narrow(axis, 0, 1)
    middle = (value.narrow(axis, 2, size - 2) - value.narrow(axis, 0, size - 2)) / 2
    last = value.narrow(axis, size - 1, 1) - value.narrow(axis, size - 2, 1)
    return torch.cat((first, middle, last), axis)


def _transpose_difference(value, axis):
    """Exact transpose of the central/one-sided stencil, including two-cell axes."""
    size = value.shape[axis]
    first, last = value.narrow(axis, 0, 1), value.narrow(axis, size - 1, 1)
    middle = value.narrow(axis, 1, size - 2)
    empty = torch.zeros_like(middle)
    two = torch.cat((torch.zeros_like(first), torch.zeros_like(first)), axis)
    central = torch.cat((-middle / 2, two), axis) + torch.cat((two, middle / 2), axis)
    boundary = torch.cat((-first, first, empty), axis) + torch.cat((empty, -last, last), axis)
    return central + boundary


def _spread(velocity):
    # Match the reference component/axis accumulation order. Spacing cancels
    # between the physical gradient and its voxel-width multiplier.
    output = torch.zeros_like(velocity.select(-4, 0))
    for component in range(3):
        field = velocity.select(-4, component)
        for axis in (-3, -2, -1):
            output = output + _difference(field, axis).square()
    return output


def _spread_transpose(velocity, gradient):
    result = []
    for component in range(3):
        field = velocity.select(-4, component)
        output = torch.zeros_like(field)
        for axis in (-3, -2, -1):
            derivative = _difference(field, axis)
            output = output + _transpose_difference(2 * derivative * gradient, axis)
        result.append(output)
    return torch.stack(result, -4)


@lru_cache(maxsize=2)
def _compiled_stencil(transpose):
    function = _spread_transpose if transpose else _spread
    # Native grid shape is a discrete topology. Fixed-shape specialization avoids
    # reusing a tiny reduction schedule for a larger stencil; compilation is setup.
    return torch.compile(
        function, fullgraph=True, dynamic=False, options={"emulate_precision_casts": True}
    )


class _Spread(torch.autograd.Function):
    @staticmethod
    def forward(ctx, velocity, backend):
        ctx.save_for_backward(velocity)
        ctx.backend = backend
        function = _compiled_stencil(False) if backend == "compiled" else _spread
        return function(velocity)

    @staticmethod
    def backward(ctx, gradient):
        (velocity,) = ctx.saved_tensors
        function = _compiled_stencil(True) if ctx.backend == "compiled" else _spread_transpose
        return function(velocity, gradient), None


def _pointwise(
    signal, squared_spread, v0, v1, v2, n0, n1, n2, inflow, thickness, dephase, fresh, mask
):
    component = n0 * v0 + n1 * v1 + n2 * v2
    fraction = (component.abs() * inflow / thickness).clamp(0, 1)
    replaced = signal + (fresh - signal) * fraction
    return torch.where(mask, replaced * torch.exp(-squared_spread / dephase), signal)


def _pointwise_pc(
    signal,
    squared_spread,
    v0,
    v1,
    v2,
    n0,
    n1,
    n2,
    inflow,
    thickness,
    dephase,
    fresh,
    mask,
    a0,
    a1,
    a2,
    venc,
):
    magnitude = _pointwise(
        signal, squared_spread, v0, v1, v2, n0, n1, n2, inflow, thickness, dephase, fresh, mask
    )
    phase = torch.pi * (a0 * v0 + a1 * v1 + a2 * v2) / venc * mask
    return magnitude, torch.cos(phase), torch.sin(phase)


@lru_cache(maxsize=2)
def _compiled_pointwise(encoded):
    function = _pointwise_pc if encoded else _pointwise
    return torch.compile(
        function, fullgraph=True, dynamic=False, options={"emulate_precision_casts": True}
    )


def _tensor(value, signal):
    return torch.as_tensor(value, dtype=signal.dtype, device=signal.device)


def _field(value, signal, *, dtype=None):
    # Broadcast transposes stay in ordinary Torch. The compiled pointwise
    # adjoint is elementwise and independent of first-call population size.
    target = signal.dtype if dtype is None else dtype
    tensor = torch.as_tensor(value, dtype=target, device=signal.device)
    return torch.broadcast_to(tensor, signal.shape).contiguous()


def _promote(dtype, value):
    # A non-scalar placeholder preserves PyTorch's weak 0D/Python scalar rule.
    # Only metadata is consulted; no field or GPU scalar is copied/read.
    return torch.result_type(torch.empty((0,), dtype=dtype), value)


def _square_control(value):
    # Python floats and 0D FP64 tensors MUST square before weak promotion into a
    # FP32 field (notably .05**2). Spatial tensor controls retain their precision.
    return value.square() if isinstance(value, torch.Tensor) else value**2


def _control_arguments(signal, inflow, thickness, dephase, fresh, select):
    inflow_dtype = _promote(signal.dtype, inflow)
    thickness_dtype = _promote(inflow_dtype, thickness)
    squared = _square_control(dephase)
    return (
        select(inflow, dtype=inflow_dtype),
        select(thickness, dtype=thickness_dtype),
        select(squared, dtype=_promote(signal.dtype, squared)),
        select(fresh, dtype=_promote(signal.dtype, fresh)),
    )


def _axes(axis, signal):
    axis = _tensor(axis, signal)
    if axis.shape[-1:] != (3,):
        raise ValueError("flow/encoding axes must end in three components")
    return tuple(_field(axis[..., component, None, None, None], signal) for component in range(3))


def _reference_batch(signal, velocity, mask, normal, thickness, inflow, dephase, fresh):
    """Independent original calls retaining each original control's dtype/rank."""
    shape, batch = signal.shape[-3:], signal.shape[:-3]
    signal_values = signal.reshape(-1, *shape)
    velocity_values = velocity.reshape(-1, 3, *shape)
    masks = mask.reshape(-1, *shape)
    normal = torch.broadcast_to(normal, (*batch, 3)).reshape(-1, 3)

    def at_frame(value, index):
        if not isinstance(value, torch.Tensor) or value.ndim <= 3:
            return value  # exact same Python/0D/spatial control object
        return torch.broadcast_to(value, signal.shape).reshape(-1, *shape)[index]

    values = []
    for index, (image, field, has_flow) in enumerate(
        zip(signal_values, velocity_values, masks, strict=True)
    ):
        values.append(
            _reference(
                image,
                field,
                has_flow,
                normal[index],
                spacing_m=1.0,
                slice_thickness_m=at_frame(thickness, index),
                t_inflow_s=at_frame(inflow, index),
                v_dephase_m_s=at_frame(dephase, index),
                fresh_signal=at_frame(fresh, index),
            )
        )
    return torch.stack(values).reshape(signal.shape)


def _fast_eulerian_flow(
    signal,
    velocity,
    has_flow,
    plane_normal,
    *,
    slice_thickness_m,
    t_inflow_s,
    v_dephase_m_s,
    fresh_signal,
    spacing_m=None,
    encoding_axis=None,
    venc_m_s=None,
    backend="torch",
):
    """Return ``(reference_signal, PC_encoded_signal_or_None)`` from fresh tensors.

    Real/complex ``signal`` is ``(...,X,Y,Z)``; world-component-first ``velocity``
    is ``(...,3,X,Y,Z)``. Optional leading batch dimensions identify independent
    frames. Axes are ``(...,3)``; scalar controls may broadcast over the signal
    (per-frame scalar fields use explicit trailing singleton spatial axes).
    Complex input phase is retained by the renderer's magnitude-scaling equation.
    PC additionally multiplies by exp(i*pi*(v.axis)/venc) only in ``has_flow``.

    ``backend='torch'`` calls the independent original function for each frame. ``'stencil'`` uses
    the explicit stencil and gather transpose on CPU/CUDA; ``'compiled'`` fuses those kernels and
    the magnitude/PC pointwise expressions on CUDA. Stationary spread derivatives are finite without
    sqrt(0). The first gradient is supported for every backend; stencil/Torch also support higher
    derivatives. No precision conversion is performed on velocity or signal.

    ``spacing_m`` is retained for the original callable contract: isotropic cell
    width cancels exactly from the reference spread expression and has no effect.
    Discrete masks, grid shape and central/one-sided branch identities are fixed.
    """
    if backend not in ("torch", "stencil", "compiled"):
        raise ValueError("Eulerian backend must be torch, stencil or compiled")
    if signal.ndim < 3 or velocity.shape != (*signal.shape[:-3], 3, *signal.shape[-3:]):
        raise ValueError("signal (...,X,Y,Z) and velocity (...,3,X,Y,Z) required")
    if min(signal.shape[-3:]) < 2 or has_flow.shape != signal.shape or has_flow.dtype != torch.bool:
        raise ValueError(
            "boolean matching flow mask and at least two cells per spatial axis required"
        )
    dtype = signal.real.dtype
    if (
        velocity.dtype != dtype
        or velocity.device != signal.device
        or has_flow.device != signal.device
    ):
        raise ValueError("signal, velocity and mask must share device and real precision")
    if backend == "compiled" and not signal.is_cuda:
        raise ValueError("compiled Eulerian execution requires CUDA")
    if (encoding_axis is None) != (venc_m_s is None):
        raise ValueError("encoding_axis and venc_m_s must be supplied together")
    magnitude = signal.abs() if signal.is_complex() else signal
    normal = _tensor(plane_normal, magnitude)
    if backend == "torch":
        scaled = _reference_batch(
            magnitude,
            velocity,
            has_flow,
            normal,
            slice_thickness_m,
            t_inflow_s,
            v_dephase_m_s,
            fresh_signal,
        )
        phase_cos = phase_sin = None
        if encoding_axis is not None:
            axis = _tensor(encoding_axis, magnitude)
            projected = (velocity * axis[..., :, None, None, None]).sum(-4)
            phase = torch.pi * projected / venc_m_s * has_flow
            phase_cos, phase_sin = torch.cos(phase), torch.sin(phase)
    else:
        squared_spread = _Spread.apply(velocity, backend)
        components = velocity.unbind(-4)
        normal_fields = _axes(normal, magnitude)
        controls = _control_arguments(
            magnitude,
            t_inflow_s,
            slice_thickness_m,
            v_dephase_m_s,
            fresh_signal,
            lambda value, dtype: _field(value, magnitude, dtype=dtype),
        )
        arguments = (magnitude, squared_spread, *components, *normal_fields, *controls, has_flow)
        encoded = encoding_axis is not None
        function = (
            _compiled_pointwise(encoded)
            if backend == "compiled"
            else (_pointwise_pc if encoded else _pointwise)
        )
        if encoded:
            scaled, phase_cos, phase_sin = function(
                *arguments, *_axes(encoding_axis, magnitude), _field(venc_m_s, magnitude)
            )
        else:
            scaled = function(*arguments)
            phase_cos = phase_sin = None
    output = (
        signal * (scaled / magnitude.clamp_min(torch.finfo(torch.float32).tiny))
        if signal.is_complex()
        else scaled
    )
    encoded = None if phase_cos is None else output * torch.complex(phase_cos, phase_sin)
    return output, encoded


def _original_projection(axis, velocity):
    """Use exactly the original per-pose contraction, including CUDA rounding."""
    axis = torch.as_tensor(axis, device=velocity.device, dtype=velocity.dtype)
    batch, shape = velocity.shape[:-4], velocity.shape[-3:]
    fields = velocity.reshape(-1, 3, *shape)
    axes = torch.broadcast_to(axis, (*batch, 3)).reshape(-1, 3)
    values = [torch.einsum("c,cxyz->xyz", axes[index], field) for index, field in enumerate(fields)]
    return torch.stack(values).reshape(*batch, *shape)


def _projected_pointwise(
    signal, squared_spread, normal_velocity, inflow, thickness, denominator, fresh, mask
):
    fraction = (normal_velocity.abs() * inflow / thickness).clamp(0, 1)
    replaced = signal + (fresh - signal) * fraction
    return torch.where(mask, replaced * torch.exp(-squared_spread / denominator), signal)


@lru_cache(maxsize=1)
def _compiled_projected():
    return torch.compile(
        _projected_pointwise,
        fullgraph=True,
        dynamic=False,
        options={"emulate_precision_casts": True},
    )


def eulerian_flow(
    signal,
    velocity,
    has_flow,
    plane_normal,
    *,
    slice_thickness_m,
    t_inflow_s,
    v_dephase_m_s,
    fresh_signal,
    spacing_m=None,
    encoding_axis=None,
    venc_m_s=None,
    backend="torch",
):
    """Original-rounded reference/stencil flow and experimental compiled execution.

    The Torch reference calls the original per-pose flow function. Stencil and compiled execution
    retain its exact per-pose einsum normal/PC projections, scalar-vs-field promotion, complex
    rescale and Torch phase functions. Compiled kernels emulate operation precision and disable
    fused multiply-add changes, but remaining stencil/division/exp rounding fails the native
    end-to-end gradient check. Only the Torch/stencil routes retain native rounding.
    ``compiled_fast`` retains the earlier explicit-dot/fused-PC experiment, whose native end-to-end
    velocity-gradient check failed despite local VJP agreement.
    """
    if backend == "compiled_fast":
        return _fast_eulerian_flow(
            signal,
            velocity,
            has_flow,
            plane_normal,
            slice_thickness_m=slice_thickness_m,
            t_inflow_s=t_inflow_s,
            v_dephase_m_s=v_dephase_m_s,
            fresh_signal=fresh_signal,
            spacing_m=spacing_m,
            encoding_axis=encoding_axis,
            venc_m_s=venc_m_s,
            backend="compiled",
        )
    if backend not in ("torch", "stencil", "compiled"):
        raise ValueError("Eulerian backend must be torch, stencil, compiled or compiled_fast")
    if signal.ndim < 3 or velocity.shape != (*signal.shape[:-3], 3, *signal.shape[-3:]):
        raise ValueError("signal (...,X,Y,Z) and velocity (...,3,X,Y,Z) required")
    if min(signal.shape[-3:]) < 2 or has_flow.shape != signal.shape or has_flow.dtype != torch.bool:
        raise ValueError(
            "boolean matching flow mask and at least two cells per spatial axis required"
        )
    if (
        velocity.dtype != signal.real.dtype
        or velocity.device != signal.device
        or has_flow.device != signal.device
    ):
        raise ValueError("signal, velocity and mask must share device and real precision")
    if backend == "compiled" and not signal.is_cuda:
        raise ValueError("compiled Eulerian execution requires CUDA")
    if (encoding_axis is None) != (venc_m_s is None):
        raise ValueError("encoding_axis and venc_m_s must be supplied together")
    magnitude = signal.abs() if signal.is_complex() else signal
    normal = torch.as_tensor(plane_normal, device=velocity.device, dtype=velocity.dtype)
    if backend == "torch":
        scaled = _reference_batch(
            magnitude,
            velocity,
            has_flow,
            normal,
            slice_thickness_m,
            t_inflow_s,
            v_dephase_m_s,
            fresh_signal,
        )
    else:
        squared_spread = _Spread.apply(velocity, backend)
        projected = _original_projection(normal, velocity)
        controls = _control_arguments(
            magnitude,
            t_inflow_s,
            slice_thickness_m,
            v_dephase_m_s,
            fresh_signal,
            lambda value, dtype: _field(value, magnitude, dtype=dtype),
        )
        function = _compiled_projected() if backend == "compiled" else _projected_pointwise
        scaled = function(magnitude, squared_spread, projected, *controls, has_flow)
    output = (
        signal * (scaled / magnitude.clamp_min(torch.finfo(torch.float32).tiny))
        if signal.is_complex()
        else scaled
    )
    encoded = None
    if encoding_axis is not None:
        phase = torch.pi * _original_projection(encoding_axis, velocity) / venc_m_s * has_flow
        encoded = output * torch.complex(torch.cos(phase), torch.sin(phase))
    return output, encoded


def eulerian_flow_factors(signal, velocity, has_flow, plane_normal, *, backend="torch", **controls):
    """Drop-in magnitude/reference-signal callable; optional joint PC uses eulerian_flow."""
    return eulerian_flow(signal, velocity, has_flow, plane_normal, backend=backend, **controls)[0]


def _selected_spread(neighbors, weights):
    result = torch.zeros_like(neighbors[0, 0, 0])
    for component in range(3):
        for axis in range(3):
            difference = (neighbors[component, axis, 1] - neighbors[component, axis, 0]) * weights[
                axis
            ]
            result = result + difference.square()
    return result


def _selected_pointwise(signal, squared_spread, normal_velocity, inflow, thickness, dephase, fresh):
    fraction = (normal_velocity.abs() * inflow / thickness).clamp(0, 1)
    replaced = signal + (fresh - signal) * fraction
    return replaced * torch.exp(-squared_spread / dephase)


@lru_cache(maxsize=2)
def _compiled_selected(spread):
    function = _selected_spread if spread else _selected_pointwise
    return torch.compile(
        function, fullgraph=True, dynamic=False, options={"emulate_precision_casts": True}
    )


class PreparedEulerian:
    """Immutable active-cell/stencil topology; fresh signal/velocity/control values.

    Preparation records active outputs and every required neighbor on the same
    grid, including neighbors outside the flow mask. It never stores signal,
    velocity, magnitudes, normal or physical control values. Changing the grid or
    mask requires new preparation. An optional fresh ``has_flow`` is checked for
    exact equality; mutating the original mask or owned topology is rejected.

    ``backend='stencil'`` retains ordinary Torch arithmetic on the sparse stencil;
    ``'compiled'`` experimentally fuses spread/magnitude expressions on CUDA;
    its changed forward rounding fails the native end-to-end gradient check.
    The original full-volume Torch/stencil/compiled functions remain available as
    independent execution references through ``eulerian_flow``.

    Complex inputs always retain the FULL original magnitude-rescale chain, also
    outside the mask and at zero/subnormal signal. PC similarly retains the full
    complex multiplication by its phase field (exact zero phase outside the mask).
    Only stencil and physical-control evaluation are sparse; this is no changed
    outside-mask gradient policy and no anatomy/flow-mask derivative.
    """

    def __init__(self, has_flow, *, backend="stencil"):
        if has_flow.dtype != torch.bool or has_flow.ndim < 3 or min(has_flow.shape[-3:]) < 2:
            raise ValueError(
                "boolean (...,X,Y,Z) flow mask with at least two cells per axis required"
            )
        if backend not in ("stencil", "compiled"):
            raise ValueError("prepared Eulerian backend must be stencil or compiled")
        if backend == "compiled" and not has_flow.is_cuda:
            raise ValueError("compiled Eulerian execution requires CUDA")
        self.backend = backend
        self.shape, self.device = tuple(has_flow.shape), has_flow.device
        self._source_mask, self._source_version = has_flow, has_flow._version
        self.mask = has_flow.detach().clone().contiguous()
        self.active = torch.nonzero(self.mask.reshape(-1)).flatten()
        self.zero_index = torch.zeros_like(self.active)
        # Source component-first layout: batch,component,x,y,z. Scalar/output
        # storage omits the component axis; keep all batch identities explicit.
        size = self.shape[-3] * self.shape[-2] * self.shape[-1]
        local, batch = self.active % size, self.active // size
        components = torch.arange(3, device=self.device, dtype=torch.long)
        self.center_index = batch[None] * (3 * size) + components[:, None] * size + local[None]
        low, high, weights = [], [], []
        strides = (self.shape[-2] * self.shape[-1], self.shape[-1], 1)
        for count, stride in zip(self.shape[-3:], strides, strict=True):
            coordinate = (local // stride) % count
            low.append(torch.where(coordinate == 0, local, local - stride))
            high.append(torch.where(coordinate == count - 1, local, local + stride))
            weights.append(torch.where((coordinate == 0) | (coordinate == count - 1), 1.0, 0.5))
        pair = torch.stack((torch.stack(low), torch.stack(high)), 1)
        self.neighbor_index = (
            batch[None, None, None] * (3 * size)
            + components[:, None, None, None] * size
            + pair[None]
        )
        self.weights = torch.stack(weights)
        # Coordinates let broadcast controls be gathered from their ORIGINAL
        # storage, avoiding a full expanded tensor and its full-field adjoint.
        coordinates = []
        remainder = self.active
        for count in reversed(self.shape):
            coordinates.append(remainder % count)
            remainder = remainder // count
        self.coordinates = tuple(reversed(coordinates))
        self._static = (
            self.mask,
            self.active,
            self.zero_index,
            self.center_index,
            self.neighbor_index,
            self.weights,
            *self.coordinates,
        )
        self._versions = tuple(value._version for value in self._static)
        self._ready = None
        if self.device.type == "cuda":
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(self.device))

    def _validate(self, signal, velocity, has_flow, backend):
        if signal.shape != self.shape or signal.device != self.device:
            raise ValueError("changed signal grid/device requires new Eulerian preparation")
        expected = (*self.shape[:-3], 3, *self.shape[-3:])
        if (
            velocity.shape != expected
            or velocity.device != self.device
            or velocity.dtype != signal.real.dtype
        ):
            raise ValueError(
                "fresh velocity must match prepared grid/device and signal real precision"
            )
        current = (
            self.mask,
            self.active,
            self.zero_index,
            self.center_index,
            self.neighbor_index,
            self.weights,
            *self.coordinates,
        )
        if (
            self._source_mask._version != self._source_version
            or len(current) != len(self._static)
            or any(
                value is not owned or value._version != version
                for value, owned, version in zip(current, self._static, self._versions, strict=True)
            )
        ):
            raise RuntimeError("flow mask/stencil topology changed; rebuild Eulerian preparation")
        if backend not in ("stencil", "compiled"):
            raise ValueError("prepared Eulerian backend must be stencil or compiled")
        if backend == "compiled" and self.device.type != "cuda":
            raise ValueError("compiled Eulerian execution requires CUDA")
        if self._ready is not None:
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self._ready)
            for value in self._static:
                value.record_stream(stream)
        if has_flow is not None:
            if (
                has_flow.shape != self.shape
                or has_flow.dtype != torch.bool
                or has_flow.device != self.device
            ):
                raise ValueError("fresh flow mask must match prepared shape/device/type")
            # This is recoverable topology validation, not a device invariant:
            # a CUDA assertion would poison the context and prevent rebuilding.
            # An explicitly supplied fresh mask incurs this synchronization inside
            # the call; the ordinary source-mask version guard stays on the host.
            if not bool((has_flow == self.mask).all()):
                raise RuntimeError("flow mask values changed; rebuild Eulerian preparation")

    def _select_field(self, value, signal, *, dtype=None):
        value = torch.as_tensor(
            value, dtype=signal.dtype if dtype is None else dtype, device=signal.device
        )
        if value.ndim > len(self.shape):
            raise ValueError("control does not broadcast to prepared signal")
        padding = len(self.shape) - value.ndim
        if any(
            count not in (1, target)
            for count, target in zip(value.shape, self.shape[padding:], strict=True)
        ):
            raise ValueError("control does not broadcast to prepared signal")
        if value.numel() == 1:
            return value.reshape(()).expand(len(self.active)).contiguous()
        indices = tuple(
            self.zero_index if count == 1 else self.coordinates[padding + axis]
            for axis, count in enumerate(value.shape)
        )
        return value[indices]

    def _projection(self, axis, centers, signal):
        axis = _tensor(axis, signal)
        if axis.shape == (3,):
            # Retain the original Torch projection rather than reassociating it into compiled scalar
            # FMAs. Native weak adjoints need their own check.
            return torch.einsum("c,cm->m", axis, centers)
        if axis.shape[-1:] != (3,):
            raise ValueError("flow/encoding axes must end in three components")
        selected = torch.stack(
            [
                self._select_field(axis[..., component, None, None, None], signal)
                for component in range(3)
            ]
        )
        return torch.einsum("cm,cm->m", selected, centers)

    def __call__(
        self,
        signal,
        velocity,
        plane_normal,
        *,
        slice_thickness_m,
        t_inflow_s,
        v_dephase_m_s,
        fresh_signal,
        spacing_m=None,
        encoding_axis=None,
        venc_m_s=None,
        has_flow=None,
        backend=None,
    ):
        """Fresh selected-cell flow and original full complex/PC algebra.

        Return ``(reference_signal, encoded_signal_or_None)``. Scalar and spatial
        controls follow ``eulerian_flow`` broadcasting, including spatial fresh
        signal/B1 fields. Optional ``has_flow`` validates an independently supplied
        mask without replacing the prepared topology or accepting new values.
        Supplying a fresh mask synchronizes CUDA for recoverable validation;
        omitting it retains the host-side source/version check.
        """
        backend = self.backend if backend is None else backend
        self._validate(signal, velocity, has_flow, backend)
        if (encoding_axis is None) != (venc_m_s is None):
            raise ValueError("encoding_axis and venc_m_s must be supplied together")
        magnitude = signal.abs() if signal.is_complex() else signal
        flat = magnitude.reshape(-1)
        selected = torch.index_select(flat, 0, self.active)
        phase_selected = None
        use_compiled = backend == "compiled" and self.active.numel() > 0
        source = velocity.reshape(-1)
        neighbors = torch.index_select(source, 0, self.neighbor_index.reshape(-1)).reshape(
            3, 3, 2, -1
        )
        spread_function = _compiled_selected(True) if use_compiled else _selected_spread
        pointwise_function = _compiled_selected(False) if use_compiled else _selected_pointwise
        squared_spread = spread_function(neighbors, self.weights.to(dtype=velocity.dtype))
        normal_velocity = torch.index_select(
            _original_projection(plane_normal, velocity).reshape(-1), 0, self.active
        )
        controls = _control_arguments(
            magnitude,
            t_inflow_s,
            slice_thickness_m,
            v_dephase_m_s,
            fresh_signal,
            lambda value, dtype: self._select_field(value, magnitude, dtype=dtype),
        )
        selected = pointwise_function(selected, squared_spread, normal_velocity, *controls)
        if encoding_axis is not None:
            encoded_velocity = torch.index_select(
                _original_projection(encoding_axis, velocity).reshape(-1), 0, self.active
            )
            phase_selected = (
                torch.pi
                * encoded_velocity
                / self._select_field(venc_m_s, magnitude, dtype=_promote(magnitude.dtype, venc_m_s))
            )
        scaled = flat.to(selected.dtype).index_copy(0, self.active, selected).reshape(self.shape)
        output = (
            signal * (scaled / magnitude.clamp_min(torch.finfo(torch.float32).tiny))
            if signal.is_complex()
            else scaled
        )
        encoded = None
        if encoding_axis is not None:
            phase = torch.zeros_like(magnitude, dtype=phase_selected.dtype)
            if phase_selected is not None:
                phase = (
                    phase.reshape(-1).index_copy(0, self.active, phase_selected).reshape(self.shape)
                )
            # Keep the ORIGINAL full complex product even outside the mask. In
            # particular, do not substitute a bare identity derivative there.
            encoded = output * torch.complex(torch.cos(phase), torch.sin(phase))
        return output, encoded
