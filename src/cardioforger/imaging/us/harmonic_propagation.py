"""First-order tissue harmonic propagation with coherent physical carrier fields.

The actual fundamental point-element field is squared before receiving at 2 f0.
Its finite-band envelope follows the protocol's Gaussian-wavefront path. This is
an explicit carrier-coherent, quasi-linear model, not a nonlinear full-wave or
all-frequency transmit-pair convolution. The fundamental FMC implementation is
unchanged. Pressure sources keep separate incident half-spaces before squaring.
"""

import copy
import math
import os

import torch

from .pressure_boundary import PressureBoundarySources
from .realism_propagation import PropagationFrame, _enabled, _endpoint
from .transmit import REFERENCE_DISTANCE_M, FocusedBeams, PlaneWaves, arrival_path


def _has_gradient(value):
    if isinstance(value, torch.Tensor):
        return (
            value.requires_grad or torch.autograd.forward_ad.unpack_dual(value).tangent is not None
        )
    if isinstance(value, dict):
        return any(_has_gradient(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(_has_gradient(v) for v in value)
    return False


def _available_device_bytes(device):
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    reserved = stats.get("reserved_bytes.all.current", 0)
    allocated = stats.get("allocated_bytes.all.current", 0)
    split = stats.get("inactive_split_bytes.all.current", 0)
    reusable = max(0, reserved - allocated - split)
    process_limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
    return reusable + max(0, min(free, process_limit - reserved))


def _transmit_block_width(transmits, bytes_per_transmit, available, point_cache_bytes):
    """Balance resident carrier columns while reserving room for receiver work."""
    if not bytes_per_transmit or transmits < 2:
        return 1
    budget = min(3 << 30, (available - point_cache_bytes) // 3)
    capacity = min(transmits, budget // bytes_per_transmit)
    if capacity < 2:
        return 1
    blocks = (transmits + capacity - 1) // capacity
    return (transmits + blocks - 1) // blocks


def source_path_chunks(count, chunk_size, path_tiles):
    """Match source rows to the stored path partition when one exists."""
    if path_tiles is None:
        for start in range(0, count, chunk_size):
            yield slice(start, min(start + chunk_size, count)), None
        return
    start = 0
    for tile in path_tiles:
        end = start + len(tile[0])
        yield slice(start, end), tile
        start = end


def generation_build_up(engine, ranges):
    """Build-up relative to the already attenuated fundamental field squared.

    B(r)=(1-exp(-D*r))/(D*r_ref); exp(-2*a1*r)*B equals the old
    exp(-a2*r)*G(r), including the D=0 limit. No attenuation is counted twice.
    """
    difference = engine.harmonic_excess_np_m
    u = difference * ranges
    small = u.abs() < 1e-4
    safe = torch.where(small, torch.ones_like(u), u)
    ratio = -torch.expm1(-u) / safe
    series = 1 - u / 2 + u.square() / 6 - u.pow(3) / 24
    return ranges / REFERENCE_DISTANCE_M * torch.where(small, series, ratio)


def _envelope_compensation(engine, tx, q, chief, build_up):
    p = engine.protocol
    path = arrival_path(engine.scheme, tx, q).double()
    return build_up * torch.exp(
        engine.alpha_np_m * path
        + 2j * math.pi * p.receive_frequency_hz * (path / p.speed_of_sound_m_s + chief)
    )


def carrier_coefficients(engine, tx, q, delay, chief, shadow, vectors=None):
    """Coherent physical fundamental field, compensating the envelope propagator.

    At the harmonic carrier, the compensation cancels the chosen TX envelope
    path/phase. Thus the physical element paths, delays and shadows determine
    the incident carrier exactly; the receiver supplies its own physical path.
    """
    p = engine.protocol
    coordinates = q.double()
    distance = (coordinates[:, None] - engine.elements.double()[None]).norm(dim=-1).clamp_min(1e-6)
    drive_delay, apodization = engine.scheme.delays_and_apodization(tx)
    weights = apodization.double() / apodization.double().sum()
    direction = (coordinates[:, None] - engine.elements.double()[None]) / distance[..., None]
    directivity = torch.sinc(
        p.center_frequency_hz * p.element_width_m / p.speed_of_sound_m_s * direction[..., 0]
    )
    alpha1 = getattr(engine, "alpha_fundamental_np_m", engine.alpha_np_m / (2**p.attenuation_power))
    arrival = distance / p.speed_of_sound_m_s + delay + drive_delay.double()[None]
    field = (
        weights[None]
        * directivity
        * (REFERENCE_DISTANCE_M / distance)
        * torch.exp(-alpha1 * distance)
        * shadow[:, 1:].double()
        * torch.exp(-2j * math.pi * p.center_frequency_hz * arrival)
    )
    ranges = coordinates.norm(dim=-1)
    compensation = _envelope_compensation(engine, tx, q, chief, generation_build_up(engine, ranges))
    if vectors is None:
        return (field.sum(1).square() * compensation,)
    projection = (direction * vectors.double()[:, None]).sum(-1)
    return tuple(
        (field * visible).sum(1).square() * compensation
        for visible in (projection > 0, projection < 0)
    )


def _carrier_drives(engine):
    """Each column is the normalized complex drive for one actual transmit."""
    omega = 2 * math.pi * engine.protocol.center_frequency_hz
    drives = []
    for tx in range(engine.scheme.count):
        delay, apodization = engine.scheme.delays_and_apodization(tx)
        weight = apodization.double()
        drives.append(weight / weight.sum() * torch.exp(-1j * omega * delay.double()))
    return torch.stack(drives, dim=1).to(torch.complex64)


def _one_way_carrier(engine, q, delay, shadow, receive_ranges=None):
    p = engine.protocol
    offset = q.double()[:, None] - engine.elements.double()[None]
    distance = offset.norm(dim=-1)
    if receive_ranges is not None:
        receive_ranges.copy_(distance)
    distance = distance.clamp_min(1e-6)
    direction = offset / distance[..., None]
    scale = p.center_frequency_hz * p.element_width_m / p.speed_of_sound_m_s
    alpha = getattr(engine, "alpha_fundamental_np_m", engine.alpha_np_m / (2**p.attenuation_power))
    arrival = distance / p.speed_of_sound_m_s + delay
    transfer = (
        torch.sinc(scale * direction[..., 0])
        * (REFERENCE_DISTANCE_M / distance)
        * torch.exp(-alpha * distance)
        * shadow[:, 1:].double()
        * torch.exp(-2j * math.pi * p.center_frequency_hz * arrival)
    ).to(torch.complex64)
    return transfer, direction


def _carrier_fields(engine, q, delay, shadow, drives, vectors, receive_ranges=None):
    """Evaluate a source tile against every drive using one one-way field."""
    transfer, direction = _one_way_carrier(engine, q, delay, shadow, receive_ranges)
    if vectors is None:
        return (transfer @ drives,)
    projection = (direction * vectors.double()[:, None]).sum(-1)
    return tuple(
        torch.where(visible, transfer, 0) @ drives for visible in (projection > 0, projection < 0)
    )


class HarmonicPropagationFrame:
    """One actual source state, with bounded geometry reuse across its pulses."""

    def __init__(self, operator, positions, amplitude, mask, payload, pre_amplitude, pre_payload):
        if operator.fixed_geometry is not None:
            raise NotImplementedError("Harmonic fixed-geometry fitting cache is not qualified")
        if getattr(operator, "source_material_vjps", ()):
            raise NotImplementedError("Harmonic compact material descriptors are not qualified")
        self.operator, self.engine = operator, operator.engine
        self.base = PropagationFrame(
            operator,
            positions,
            amplitude,
            mask,
            payload,
            pre_amplitude,
            pre_payload,
            _defer_fmc=True,
        )
        self.chunk = min(operator.chunk, 32768)
        self.cache = {}
        self.host_cache_bytes = 0
        self.host_cache_limit = int(os.environ.get("CARDIAC_US_HARMONIC_HOST_CACHE_BYTES", "0"))
        configured_device_limit = os.environ.get("CARDIAC_US_HARMONIC_DEVICE_POINT_CACHE_BYTES")
        self.device_point_cache_limit = int(configured_device_limit or 0)
        if self.host_cache_limit < 0 or self.device_point_cache_limit < 0:
            raise ValueError("Harmonic host cache bytes must be nonnegative")
        self.cache_statistics = {"computed": 0, "device_hits": 0, "host_hits": 0}
        self.material_pair_statistics = {"paired_queries": 0, "separate_queries": 0}
        operator.metadata["harmonic_material_pair_statistics"] = self.material_pair_statistics
        self.cache_bytes = 0
        self.cache_limit = getattr(self.engine, "harmonic_geometry_cache_bytes", 4 << 30)
        if type(self.cache_limit) is not int or self.cache_limit < 0:
            raise ValueError("Harmonic geometry cache bytes must be a nonnegative integer")
        self.tx_operator = copy.copy(operator)
        if operator.shadow_provider is not None and not operator.calibration:
            factory = getattr(operator.shadow_provider, "at_frequency", None)
            if factory is None:
                raise NotImplementedError(
                    "Harmonic shadows require an explicit one-way frequency provider"
                )
            self.tx_operator.shadow_provider = factory(self.engine.protocol.center_frequency_hz)
        self.formation = {
            "scalar": {"backend": "coherent harmonic carrier / KB6 receiver", "failures": [0, 0]},
        }
        if self.base.source_W is not None:
            self.formation["pressure"] = {
                "backend": "incident-side harmonic field / directed KB6 receiver",
                "failures": [0, 0],
            }
        operator.metadata.update(
            harmonic_model=(
                "first-order physical carrier field squared; configured Gaussian-wavefront envelope"
            ),
            transmit_frequency_hz=self.engine.protocol.center_frequency_hz,
            received_frequency_hz=self.engine.protocol.receive_frequency_hz,
            harmonic_pressure=(
                "separate incident half-space carrier sums squared before RX visibility"
            ),
            harmonic_envelope_limit=(
                "carrier-coherent model, not all-frequency TX-pair convolution "
                "or nonlinear full-wave propagation"
            ),
            harmonic_shadow="fundamental one-way TX, then squared; harmonic one-way RX",
            harmonic_geometry_cache_bytes=self.cache_limit,
            harmonic_geometry_host_cache_bytes=self.host_cache_limit,
            harmonic_geometry_cache_statistics=self.cache_statistics,
            harmonic_geometry_host_cache_policy="Lossless values, exact point equality, no fitting",
        )
        p = self.engine.protocol
        q = self.base.q
        active = q[:, 2] > 0
        lens = self.engine.elevation.response(q[:, 1], self.engine.elevation_coordinate(q)).square()
        active &= lens != 0
        if operator.elevation_power_floor:
            active &= lens >= operator.elevation_power_floor
        a = self.base.source_A
        scalar = active if a.requires_grad else active & (a != 0)
        w = self.base.source_W
        pressure = None
        if w is not None:
            # The padding from _vectors is constant even when the surface
            # coefficients are trainable. Keep zero trainable surface rows.
            source_payload = (
                pre_payload if _enabled(operator.shadow) and not operator.calibration else payload
            )
            first_pressure = source_payload.source_start
            if source_payload.fixed_zero_scalar is not None:
                scalar = scalar.clone()
                scalar[first_pressure:] &= ~source_payload.fixed_zero_scalar
            pressure = active.clone()
            pressure[:first_pressure] = False
            if not w.requires_grad:
                pressure &= (w != 0).any(1)
        self.scalar = (q[scalar], a[scalar], self.base.mask[scalar])
        self.shared_path_tiles = None
        self.shared_carrier_drives = None
        share_support = False
        live_material_paths = False
        if q.is_cuda and torch.is_grad_enabled() and pressure is not None:
            from .material_attenuation import MaterialPathAttenuation

            live_material_paths = isinstance(operator.shadow_provider, MaterialPathAttenuation)
            if live_material_paths:
                share_support = torch.equal(scalar[first_pressure:], pressure[first_pressure:])
        self.pressure = None if w is None else (q[pressure], w[pressure])
        controls = [
            q,
            a,
            w,
            self.engine.element_x,
            operator.physical,
            operator.material,
            operator.shadow,
            getattr(self.engine, "tensor_harmonic_attenuation", None),
        ]
        for provider in (
            operator.delay_provider,
            operator.shadow_provider,
            self.engine.delay_screen,
            self.engine.elevation,
            self.engine.receive_elevation,
            self.engine.scheme,
        ):
            if provider is not None:
                controls.extend(getattr(provider, "__dict__", {}).values())
        self.cache_enabled = not any(_has_gradient(v) for v in controls)
        scalar_count = len(self.scalar[0])
        pressure_count = 0 if self.pressure is None else len(self.pressure[0])
        transmit_count = self.engine.scheme.count
        self.transmit_block_size = transmit_count
        self.transmit_block_start = None
        self.aligned_receive_paths = False
        self.cache_receive_ranges = False
        if (
            configured_device_limit is None
            and not self.host_cache_limit
            and self.cache_enabled
            and q.is_cuda
            and not torch.is_grad_enabled()
            and q.dtype == a.dtype == torch.float32
            and (w is None or w.dtype == torch.float32)
            and type(self.engine.scheme) in (FocusedBeams, PlaneWaves)
            and not hasattr(self.engine, "tensor_fmc_constants")
            and "transmit_path_and_gain" not in vars(self.engine)
            and transmit_count > 1
        ):
            field_bytes = (scalar_count + 2 * pressure_count) * transmit_count * 8
            path_bytes = (scalar_count + pressure_count) * (12 * p.elements + 12)
            range_bytes = (scalar_count + pressure_count) * (8 * p.elements)
            free = _available_device_bytes(q.device)
            budget = min(8 << 30, free // 2)
            self.aligned_receive_paths = field_bytes + path_bytes <= budget
            self.cache_receive_ranges = field_bytes + path_bytes + range_bytes <= budget
        operator.metadata.update(
            harmonic_aligned_receive_paths=self.aligned_receive_paths,
            harmonic_cached_receive_ranges=self.cache_receive_ranges,
        )
        if (
            configured_device_limit is None
            and not self.host_cache_limit
            and not self.aligned_receive_paths
            and self.cache_enabled
            and q.is_cuda
            and not operator.calibration
            and self.engine.scheme.count > 1
            and _enabled(operator.shadow)
            and operator.shadow_provider is not None
        ):
            free = _available_device_bytes(q.device)
            # Two FP32 path factors per element and a lossless coordinate index.
            needed = (scalar_count + pressure_count) * (41 + 8 * (p.elements + 1))
            if 0 < needed <= min(6 << 30, free // 2):
                self.device_point_cache_limit = needed
        operator.metadata["harmonic_geometry_device_point_cache_bytes"] = (
            self.device_point_cache_limit
        )
        self.point_cache = None
        if (
            self.cache_enabled
            and (self.host_cache_limit or self.device_point_cache_limit)
            and not operator.calibration
        ):
            from .harmonic_geometry_cache import PointGeometryCache

            supports = [self.scalar[0]]
            if self.pressure is not None:
                supports.append(self.pressure[0])
            active_points = torch.cat(supports)
            if self.device_point_cache_limit:
                from .harmonic_device_cache import DevicePointGeometryCache

                self.point_cache = DevicePointGeometryCache(
                    active_points, self.device_point_cache_limit
                )
            else:
                self.point_cache = PointGeometryCache(active_points, self.host_cache_limit)
            support_metadata = {
                "base_points": len(self.base.q),
                "active_scalar_points": len(self.scalar[0]),
                "active_pressure_points": 0 if self.pressure is None else len(self.pressure[0]),
                "scalar_beyond_image_depth": int((self.scalar[0].norm(dim=-1) > p.depth_m).sum()),
                "pressure_beyond_image_depth": 0
                if self.pressure is None
                else int((self.pressure[0].norm(dim=-1) > p.depth_m).sum()),
            }
            operator.metadata["harmonic_source_support"] = support_metadata
            print("Native harmonic source support", support_metadata, flush=True)
            operator.metadata["harmonic_point_cache_statistics"] = self.point_cache.statistics
        self.carrier_fields = None
        self.carrier_fields_enabled = self.aligned_receive_paths
        if (
            self.point_cache is not None
            and self.device_point_cache_limit
            and not self.point_cache.disabled
            and q.is_cuda
            and not torch.is_grad_enabled()
            and type(self.engine.scheme) in (FocusedBeams, PlaneWaves)
        ):
            # Index storage is already allocated. Reserve the pending fields,
            # including the unfilled part of a user-specified cache limit.
            pending = max(0, self.device_point_cache_limit - self.point_cache.bytes)
            self.transmit_block_size = _transmit_block_width(
                transmit_count,
                8 * (scalar_count + 2 * pressure_count),
                _available_device_bytes(q.device),
                pending,
            )
            self.carrier_fields_enabled = self.transmit_block_size > 1
        operator.metadata["harmonic_batched_carrier"] = self.carrier_fields_enabled
        operator.metadata["harmonic_transmit_block_size"] = (
            self.transmit_block_size if self.carrier_fields_enabled else 1
        )
        self.fused_receiver = (
            (self.carrier_fields_enabled or (torch.is_grad_enabled() and not self.cache_enabled))
            and q.is_cuda
            and q.dtype == a.dtype == torch.float32
            and (w is None or w.dtype == torch.float32)
            and (
                not hasattr(self.engine, "tensor_fmc_constants")
                or hasattr(self.engine, "tensor_harmonic_attenuation")
            )
            and "transmit_path_and_gain" not in vars(self.engine)
        )
        operator.metadata["harmonic_fused_receiver"] = self.fused_receiver
        if live_material_paths and self.fused_receiver:
            scalar_only = None
            if share_support:
                scalar_only = scalar_count - pressure_count
                self.pressure = (self.scalar[0][scalar_only:], self.pressure[1])
            self._prepare_shared_path_tiles(scalar_only)
        self.legacy = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _query(self, q):
        if self.point_cache is not None and not self.point_cache.disabled:
            delta, chief = self.operator._paths(q)
            receive, transmit = self._point_shadows(q)
            return delta, chief, receive, transmit
        return self._chunk_query(q)

    def _point_shadows(self, q):
        values = self.point_cache.get(q, self._compute_shadows)
        self.host_cache_bytes = self.point_cache.bytes
        return values

    def _compute_shadows(self, q):
        pair = getattr(self.operator.shadow_provider, "paired_factors", None)
        if (
            pair is not None
            and _enabled(self.operator.shadow)
            and _enabled(self.tx_operator.shadow)
        ):
            values = pair(self.tx_operator.shadow_provider, q, self.engine.element_x)
            if values is not None:
                self.material_pair_statistics["paired_queries"] += 1
                return (
                    self.operator._shadow_factors(q, values[0]),
                    self.tx_operator._shadow_factors(q, values[1]),
                )
        self.material_pair_statistics["separate_queries"] += 1
        return self.operator._shadows(q), self.tx_operator._shadows(q)

    def _prepare_shared_path_tiles(self, scalar_only):
        """Hold one differentiable trace per source row, shared across transmits and channels."""
        from torch.utils.checkpoint import checkpoint

        from .propagation import DelayScreen
        from .tensor_acoustics import TensorDelayScreen

        points = self.scalar[0]
        elements = len(self.engine.element_x)
        screen = self.engine.delay_screen
        # These screens compute FP32 delays for FP32 inputs. With no second
        # medium delay term, storing them before widening loses no value.
        compact_screen = (
            self.operator.screen_only_paths
            and self.engine.element_x.dtype == torch.float32
            and (screen is None or type(screen) in (DelayScreen, TensorDelayScreen))
        )
        delay_bytes = 4 if compact_screen else 8
        pressure_points, pressure_vectors = self.pressure
        point_count = len(points) + (len(pressure_points) if scalar_only is None else 0)
        path_bytes = point_count * (delay_bytes + 8) * (elements + 1)
        available = _available_device_bytes(points.device)
        budget = available - (3 << 30)
        # The transmit carrier is independent of steering. Reuse its complex64
        # transfer (the same precision as the batched scanner) in backward too.
        carrier_bytes = point_count * (delay_bytes + 4 + 8) * (elements + 1)
        carrier_bytes += len(pressure_points) * elements
        reuse_carrier = (
            point_count > self.chunk
            and carrier_bytes <= min(7 << 30, budget)
            and type(self.engine.scheme) in (FocusedBeams, PlaneWaves)
        )
        bytes_needed = carrier_bytes if reuse_carrier else path_bytes
        if not point_count or (not reuse_carrier and path_bytes > min(6 << 30, budget)):
            return

        def build(q, vectors):
            delay, chief = self.operator._paths(q, compact_screen=compact_screen)
            receive, transmit = self._compute_shadows(q)
            incidence = None
            if reuse_carrier:
                transmit, direction = _one_way_carrier(self.engine, q, delay, transmit)
                if vectors is not None:
                    with torch.no_grad():
                        projection = (direction * vectors.double()[:, None]).sum(-1)
                        incidence = (projection > 0).to(torch.int8) - (projection < 0).to(
                            torch.int8
                        )
            return delay, chief, receive, transmit, incidence

        def trace(rows, vectors=None):
            return tuple(
                checkpoint(
                    build,
                    rows[start : start + self.chunk],
                    None if vectors is None else vectors[start : start + self.chunk],
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                for start in range(0, len(rows), self.chunk)
            )

        if scalar_only is None:
            self.shared_path_tiles = (trace(points), trace(pressure_points, pressure_vectors))
        else:
            pressure = trace(points[scalar_only:], pressure_vectors)
            self.shared_path_tiles = (trace(points[:scalar_only]) + pressure, pressure)
        self.shared_carrier_drives = _carrier_drives(self.engine) if reuse_carrier else None
        self.operator.metadata["harmonic_shared_material_path_bytes"] = bytes_needed
        self.operator.metadata["harmonic_shared_carrier"] = reuse_carrier

    def _chunk_query(self, q):
        if not self.cache_enabled:
            self.cache_statistics["computed"] += 1
            delta, chief = self.operator._paths(q)
            receive, transmit = self._compute_shadows(q)
            return delta, chief, receive, transmit
        key = (len(q), tuple(q[0].detach().cpu().tolist()), tuple(q[-1].detach().cpu().tolist()))
        if key in self.cache:
            old, values = self.cache[key]
            if torch.equal(old, q):
                self.cache_statistics["device_hits"] += 1
                return values
        self.cache_statistics["computed"] += 1
        delta, chief = self.operator._paths(q)
        receive, transmit = self._compute_shadows(q)
        values = delta, chief, receive, transmit
        size = q.numel() * q.element_size() + sum(v.numel() * v.element_size() for v in values)
        if size <= self.cache_limit:
            if self.cache_bytes + size > self.cache_limit:
                self.cache.clear()
                self.cache_bytes = 0
            self.cache[key] = q.clone(), values
            self.cache_bytes += size
        return values

    def _batched_fields(self, q, vectors, drives):
        # Transmit-major storage makes each receiver pass read contiguous fields.
        result = tuple(
            torch.empty((drives.shape[1], len(q)), dtype=drives.dtype, device=q.device)
            for _ in range(1 if vectors is None else 2)
        )
        chief = torch.empty(len(q), dtype=torch.float64, device=q.device)
        paths = None
        protocol = self.engine.protocol
        if self.aligned_receive_paths:
            elements = protocol.elements
            delay = chief.new_empty((len(q), elements))
            shadow = q.new_empty((len(q), elements + 1))
            ranges = torch.empty_like(delay) if self.cache_receive_ranges else None
            paths = (delay, chief, shadow, ranges)
        for start in range(0, len(q), self.chunk):
            rows = slice(start, start + self.chunk)
            part = q[rows]
            if paths is None:
                delta, chief_delay, _, transmit = self._query(part)
            else:
                delta, chief_delay = self.operator._paths(part)
                receive, transmit = self._compute_shadows(part)
            chief[rows] = chief_delay
            normals = None if vectors is None else vectors[rows]
            tile = _carrier_fields(
                self.engine,
                part,
                delta,
                transmit,
                drives,
                normals,
                ranges[rows] if self.cache_receive_ranges else None,
            )
            if paths is not None:
                delay[rows] = delta
                shadow[rows] = receive
                if self.cache_receive_ranges:
                    c = protocol.speed_of_sound_m_s
                    fs = 2 * protocol.sampling_rate_hz
                    distance = ranges[rows]
                    delay[rows] = (distance / c + delta) * fs
                    x = part[:, :1] - self.engine.element_x
                    scale = protocol.receive_frequency_hz * protocol.element_width_m / c
                    spread = REFERENCE_DISTANCE_M / distance.float()
                    shadow[rows, 1:] *= torch.sinc(scale * x / distance.float()) * spread
            for target, value in zip(result, tile, strict=True):
                target[:, rows] = value.T
        source_range = q.double().norm(dim=-1)
        radius = None
        if paths is not None and len(q):
            radius = float(source_range.amax() + self.engine.element_x.abs().amax())
        return result, chief, generation_build_up(self.engine, source_range), paths, radius

    def _batched_coefficients(self, tx, q, vectors):
        block_start = tx - tx % self.transmit_block_size
        if self.carrier_fields is None or self.transmit_block_start != block_start:
            block_end = block_start + self.transmit_block_size
            drives = _carrier_drives(self.engine)[:, block_start:block_end].contiguous()
            # Release the old fields before allocating the next block. The
            # point cache owns the material paths independently of the fields.
            self.carrier_fields = None
            self.carrier_fields = (
                self._batched_fields(self.scalar[0], None, drives),
                None if self.pressure is None else self._batched_fields(*self.pressure, drives),
            )
            self.transmit_block_start = block_start
        fields, chief, build_up, _, _ = self.carrier_fields[int(vectors is not None)]
        compensation = _envelope_compensation(self.engine, tx, q, chief, build_up)
        offset = tx - block_start
        return tuple(field[offset].to(torch.complex128).square() * compensation for field in fields)

    def _coefficients(self, tx, q, vectors=None):
        if self.carrier_fields_enabled:
            fields = self._batched_coefficients(tx, q, vectors)
            if not all(bool(torch.isfinite(field).all()) for field in fields):
                raise ValueError("Nonfinite physical harmonic source coefficient")
            return fields
        results = [[] for _ in range(1 if vectors is None else 2)]
        shared_tiles = (
            None
            if self.shared_path_tiles is None
            else self.shared_path_tiles[int(vectors is not None)]
        )
        if shared_tiles is not None:
            from torch.utils.checkpoint import checkpoint

        reuse_carrier = shared_tiles is not None and self.shared_carrier_drives is not None
        drive = self.shared_carrier_drives[:, tx] if reuse_carrier else None

        def coefficients(part, delay, chief, transmit, normals, incidence):
            if drive is None:
                return carrier_coefficients(self.engine, tx, part, delay, chief, transmit, normals)
            buildup = generation_build_up(self.engine, part.double().norm(dim=-1))
            compensation = _envelope_compensation(self.engine, tx, part, chief, buildup)
            fields = (
                (transmit @ drive,)
                if normals is None
                else tuple(
                    torch.where(mask, transmit, 0) @ drive
                    for mask in (incidence > 0, incidence < 0)
                )
            )
            return tuple(field.to(torch.complex128).square() * compensation for field in fields)

        for rows, path_tile in source_path_chunks(len(q), self.chunk, shared_tiles):
            part = q[rows]
            normals = None if vectors is None else vectors[rows]
            if path_tile is None:
                delta, chief, _receive, transmit = self._query(part)
                incidence = None
            else:
                delta, chief, _receive, transmit, incidence = path_tile
            fields = (
                coefficients(part, delta, chief, transmit, normals, incidence)
                if shared_tiles is None
                else checkpoint(
                    coefficients,
                    part,
                    delta,
                    chief,
                    transmit,
                    normals,
                    incidence,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            )
            for target, value in zip(results, fields, strict=True):
                target.append(value)
        fields = [torch.cat(parts) for parts in results]
        # Preserve validation while checking once per source band rather than
        # synchronizing the device between every carrier tile.
        if not bool(torch.stack([torch.isfinite(value).all() for value in fields]).all()):
            raise ValueError("Nonfinite physical harmonic source coefficient")
        return fields

    def _receiver_operator(self, side=None, normals=None):
        receiver = copy.copy(self.operator)
        receiver.physical = 0.0
        receiver.chunk = self.chunk
        receiver.fixed_geometry = None
        receiver.source_material_vjps = ()
        receiver._path_material_vjps = []
        receiver._path_delay_replay = None
        receiver.engine = copy.copy(self.engine)
        receiver.engine.spectral_receiver_tile = 16

        def path_and_gain(tx, q):
            engine = self.engine
            if "transmit_path_and_gain" in vars(engine):
                path, _gain, lens = engine.transmit_path_and_gain(tx, q)
                return path, torch.ones_like(path), lens
            path = arrival_path(engine.scheme, tx, q)
            return path, torch.ones_like(path), engine.transmit_receive_lens(tx, q)

        def paths(q, cache_key=None):
            if self.point_cache is not None:
                return self.operator._paths(q)
            delta, chief, _rx, _tx = self._query(q)
            return delta, chief

        def shadows(q, cache_key=None):
            if self.point_cache is not None and not self.point_cache.disabled:
                rx, _tx = self._point_shadows(q)
            else:
                _delta, _chief, rx, _tx = self._query(q)
            return torch.cat((torch.ones_like(rx[:, :1]), rx[:, 1:]), 1)

        receiver.engine.transmit_path_and_gain = path_and_gain
        receiver._paths, receiver._shadows = paths, shadows
        if side is not None:
            receiver.pressure_incident_directions = side * normals
        return receiver

    def _form_component(self, tx, q, amplitude, mask, *, vectors=None, side=None, normals=None):
        if not len(q):
            return None
        receiver = self._receiver_operator(side, normals)
        payload = None if vectors is None else PressureBoundarySources(0, vectors.contiguous())
        frame = PropagationFrame(
            receiver,
            q,
            amplitude.contiguous(),
            mask,
            payload,
            amplitude.contiguous(),
            payload,
            _defer_fmc=True,
        )
        if vectors is not None and q.is_cuda:
            # Pressure has its own two channels and the scalar input is zero.
            band, information = frame._form_cuda(tx, kind="pressure")
        else:
            band, information = frame._form(tx)

        def collect(value):
            if not isinstance(value, dict):
                return
            if "failures" in value:
                target = self.formation["pressure" if vectors is not None else "scalar"]
                target["failures"] = [
                    a + int(b) for a, b in zip(target["failures"], value["failures"], strict=True)
                ]
            for child in value.values():
                collect(child)

        collect(information)
        return band[0]

    def _form_fused(self, tx, q, amplitude, mask, coefficients):
        if not self.fused_receiver:
            return None
        from .harmonic_receiver import form_harmonic_receiver

        receive_paths, radius = None, None
        if self.carrier_fields is not None:
            _, _, _, receive_paths, radius = self.carrier_fields[int(amplitude.ndim == 2)]
        return form_harmonic_receiver(
            self,
            q,
            amplitude,
            mask,
            coefficients,
            arrival_path(self.engine.scheme, tx, q),
            self.engine.transmit_receive_lens(tx, q),
            receive_paths,
            radius,
            shared_path_tiles=None
            if self.shared_path_tiles is None
            else self.shared_path_tiles[int(amplitude.ndim == 2)],
        )

    def _add_source_band(self, spectrum, tx, q, amplitude, mask):
        if amplitude.ndim == 1:
            coefficients = self._coefficients(tx, q)
            band = self._form_fused(tx, q, amplitude, mask, coefficients)
            if band is not None:
                spectrum = spectrum + band
            else:
                coefficient = coefficients[0]
                for imaginary in (False, True):
                    weight = coefficient.imag if imaginary else coefficient.real
                    value = self._form_component(tx, q, amplitude * weight.float(), mask)
                    spectrum = spectrum + (1j if imaginary else 1) * value
        else:
            vectors = amplitude
            coefficients = self._coefficients(tx, q, vectors)
            band = self._form_fused(tx, q, vectors, mask, coefficients)
            if band is not None:
                spectrum = spectrum + band
            else:
                normals = vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-30)
                amplitude = q.new_zeros(len(q))
                for side, coefficient in zip((1, -1), coefficients, strict=True):
                    for imaginary in (False, True):
                        weight = coefficient.imag if imaginary else coefficient.real
                        value = self._form_component(
                            tx,
                            q,
                            amplitude,
                            mask,
                            vectors=vectors * weight.float()[:, None],
                            side=side,
                            normals=normals,
                        )
                        spectrum = spectrum + (1j if imaginary else 1) * value
        return spectrum

    def simulate_transmit(self, tx):
        p = self.engine.protocol
        spectrum = torch.zeros(
            (p.elements, self.engine.samples // 2 + 1),
            dtype=torch.complex64,
            device=self.base.q.device,
        )
        add_band = self._add_source_band
        if self.shared_path_tiles is not None and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            # Replay each bank independently. Rebuilding both inside one outer
            # checkpoint can keep the scalar FFT workspace live during pressure.
            def add_band(*inputs):
                return checkpoint(
                    self._add_source_band, *inputs, use_reentrant=False, preserve_rng_state=False
                )

        q, amplitude, mask = self.scalar
        if len(q):
            spectrum = add_band(spectrum, tx, q, amplitude, mask)
        if self.pressure is not None and len(self.pressure[0]):
            q, vectors = self.pressure
            mask = torch.zeros(len(q), dtype=torch.bool, device=q.device)
            spectrum = add_band(spectrum, tx, q, vectors, mask)
        if self.point_cache is not None and tx == self.engine.scheme.count - 1:
            print(
                "Harmonic transmit",
                tx + 1,
                "/",
                self.engine.scheme.count,
                "point_cache",
                self.point_cache.statistics,
                "point_cache_bytes",
                self.point_cache.bytes,
                flush=True,
            )
        # DC/Nyquist must remain real in the discrete analytic-signal convention.
        spectrum = torch.nn.functional.pad(spectrum, (0, self.engine.samples - spectrum.shape[-1]))
        spectrum = spectrum.clone()
        spectrum[:, 0] = spectrum[:, 0].real.clone()
        if self.engine.samples % 2 == 0:
            spectrum[:, self.engine.samples // 2] = spectrum[
                :, self.engine.samples // 2
            ].real.clone()
        output = torch.fft.ifft(spectrum, dim=-1)
        self.formation["scalar"]["transmits"] = self.formation["scalar"].get("transmits", 0) + 1
        if tx == self.engine.scheme.count - 1 and self.cache_enabled:
            self.cache.clear()
            self.cache_bytes = 0
            self.host_cache_bytes = 0
            self.point_cache = None
            self.carrier_fields = None
            self.transmit_block_start = None
        if _endpoint(self.operator.physical, 1):
            return output
        if self.legacy is None:
            legacy_operator = copy.copy(self.operator)
            legacy_operator.physical = 0.0
            self.legacy = PropagationFrame(
                legacy_operator,
                self.base.q,
                self.base.A,
                self.base.mask,
                self.base.payload,
                self.base.source_A,
                self.base.payload
                if self.base.source_W is None
                else PressureBoundarySources(
                    self.base.payload.source_start,
                    self.base.source_W[self.base.payload.source_start :],
                ),
                _defer_fmc=True,
            )
        legacy = self.legacy.simulate_transmit(tx)
        return legacy + self.operator.physical * (output - legacy)
