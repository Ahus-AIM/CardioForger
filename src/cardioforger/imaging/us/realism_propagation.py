"""Experimental physical-element propagation with bounded source-chunk formation.

0 is the engine's own forward path. 1 is the evaluated physical point-element
model: 64 focused drives synthesized from an FMC matrix, existing carrier
lateral directivity and source Gaussian elevation retained. Material delays and
per-element shadowing compose BEFORE the TX sum, including directional pressure
sources. No image interpolation is used. Frame snapshots neglect intra-frame
motion; callers must label that approximation, and may use per-transmit states.
"""

import math
from pathlib import Path

import numpy as np
import torch

BETA = 13.855100346124816
_MODULES = {}


def _require_bank_memory(required_bytes, device):
    """Keep the memory margin, but release unused allocator cache before rejecting.

    CUDA driver free memory excludes Torch's reusable reserve. Only reclaim on
    a failing guard; ordinary allocations keep the existing fast cached path.
    Re-query actual free memory instead of assuming all reserved bytes can form
    one contiguous allocation.
    """
    margin = 512 * 1024**2
    free, _ = torch.cuda.mem_get_info(device)
    if required_bytes > free - margin:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(device)
        if required_bytes > free - margin:
            raise RuntimeError(
                "PhysicalFMC impulsebank exceedsavailableGPUmemory; no silentphysicsfallback "
                f"(required={required_bytes}, free_after_cache_release={free}, margin={margin})"
            )


_KB_LUTS = {}
_RECEIVER_MODULES = {}
_CUBIC_MODULES = {}


def _cuda_module(index):
    import cupy

    if index not in _MODULES:
        _MODULES[index] = cupy.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
    return _MODULES[index]


def _receiver_module(index):
    import cupy

    if index not in _RECEIVER_MODULES:
        _RECEIVER_MODULES[index] = cupy.RawModule(
            code=Path(__file__).with_name("fmc_receiver_fast.cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
    return _RECEIVER_MODULES[index]


def _cubic_module(index):
    import cupy

    if index not in _CUBIC_MODULES:
        _CUBIC_MODULES[index] = cupy.RawModule(
            code=Path(__file__).with_name("fmc_cubic4.cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
    return _CUBIC_MODULES[index]


def _canonical_impulse_bank(bank, sizes, offsets, channels, classes, samples, *, conversion="row"):
    """Convert receiver-fast storage with one bounded row of CUDA scratch.

    ``full`` retains the previous whole-bank conversion as a parity/debug oracle.
    Raw impulse banks have no graph yet; the discrete adjoint attaches afterwards.
    """
    if conversion not in ("row", "full"):
        raise ValueError("Impulse layout conversion must be row or full")
    lengths = [channels * classes * receivers * samples for receivers in sizes]
    scratch_count = max(lengths, default=0) if conversion == "row" else bank.numel()
    _require_bank_memory(scratch_count * bank.element_size(), bank.device)
    scratch = torch.empty(scratch_count, dtype=bank.dtype, device=bank.device)
    for receivers, first, length in zip(sizes, offsets, lengths, strict=True):
        target = scratch[:length] if conversion == "row" else scratch[first : first + length]
        target.reshape(channels, classes, receivers, samples).copy_(
            bank[first : first + length]
            .reshape(channels, classes, samples, receivers)
            .permute(0, 1, 3, 2)
        )
        if conversion == "row":
            bank[first : first + length].copy_(target)
    return bank if conversion == "row" else scratch


def _kb_lut(device):
    # Immutable device table; repeated frames must not rebuild the identical I0 table.
    if device not in _KB_LUTS:
        x = np.linspace(0, 3, 65537)
        _KB_LUTS[device] = torch.as_tensor(
            (np.i0(BETA * np.sqrt(np.maximum(0, 1 - (x / 3) ** 2))) / np.i0(BETA)).astype(
                np.float32
            ),
            device=device,
        )
    return _KB_LUTS[device]


def _bounded_finite(tensor):
    return all(bool(torch.isfinite(part).all()) for part in tensor.split(16384))


def _strength(config, name, upper):
    raw = getattr(config, name, 0.0)
    trainable = isinstance(raw, torch.Tensor) and raw.requires_grad
    if isinstance(raw, torch.Tensor) and raw.ndim != 0:
        raise ValueError(f"realism.{name} must be scalar")
    value = float(raw.detach()) if trainable else float(raw)
    if not math.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f"realism.{name} must be finite in[0,{upper}]")
    return raw if trainable else value


def _enabled(value):
    # A trainable zero still needs both endpoints in its continuous model.
    return (isinstance(value, torch.Tensor) and value.requires_grad) or bool(value)


def _endpoint(value, target):
    return not (isinstance(value, torch.Tensor) and value.requires_grad) and value == target


def _record_value(value):
    return float(value.detach()) if isinstance(value, torch.Tensor) else value


def _kb_correction(engine):
    f = torch.arange(engine.samples // 2 + 1, dtype=torch.float64, device=engine.device)
    f *= engine.protocol.sampling_rate_hz / engine.samples
    nu = f / (2 * engine.protocol.sampling_rate_hz)
    root = (BETA**2 - (math.pi * 6 * nu) ** 2).sqrt()
    phi = 6 / np.i0(BETA) * torch.sinh(root) / root
    return f, (torch.exp(2j * math.pi * f * 6 / (2 * engine.protocol.sampling_rate_hz)) / phi).to(
        torch.complex64
    )


def _vectors(payload, points):
    if payload is None:
        return None
    payload.validate(points)
    result = torch.zeros_like(points)
    result[payload.source_start :] = payload.coefficient_vectors
    return result


class PropagationOperator:
    """Reusable forward operator; providers are rebuilt at actual saved-frame pose.

    ``delay_provider(q,element_x)`` returns FP64 one-way excessseconds[N,E].
    ``shadow_provider(q,element_x)`` returns nonnegative one-way factors[N,E+1],
    chief first. Providers receive probe coordinates and must preserve source order.
    With shadow enabled, pre-shadow scalar/vector source data are REQUIRED, never
    recovered by dividing stored factors. At0, actual old shadowed arrays are used.
    """

    def __init__(
        self,
        engine,
        realism=None,
        *,
        delay_provider=None,
        shadow_provider=None,
        calibration=False,
        chunk_sources=262144,
        gradient_checkpoint=True,
        gradient_support="forward",
        fixed_geometry=None,
        elevation_power_floor=None,
        support_execution="global",
    ):
        self.engine = engine
        self.fixed_geometry = fixed_geometry
        self.config = realism or getattr(engine.protocol, "realism", None)
        self.physical = _strength(self.config, "physical_transmit", 1)
        self.material = _strength(self.config, "myocardial_delay", 2)
        self.shadow = _strength(self.config, "receive_shadow", 1)
        self.finite = _strength(self.config, "finite_elevation", 1)
        if isinstance(self.finite, torch.Tensor) and self.finite.requires_grad:
            raise NotImplementedError("Finite-elevation tensor control has no native model")
        if self.finite:
            raise NotImplementedError(
                "Finite elevation has a coherent small-cloud reference only; "
                "no native compression. Use finite_strip_response explicitly."
            )
        if _enabled(self.physical) and not hasattr(engine.scheme, "delays_and_apodization"):
            raise ValueError("Physical transmit needs a coherent aperture scheme with drive delays")
        self.calibration = bool(calibration)
        self.delay_provider = None if calibration else delay_provider
        self.shadow_provider = None if calibration else shadow_provider
        self.legacy = engine.simulate_transmit
        self.chunk = max(1, int(chunk_sources))
        self.gradient_checkpoint = bool(gradient_checkpoint)
        if support_execution not in ("global", "chunk_reference"):
            raise ValueError("support_execution must be global or chunk_reference")
        self.support_execution = support_execution
        if gradient_support not in ("forward", "full"):
            raise ValueError("gradient_support must be forward or full")
        self.gradient_support = gradient_support
        floor = (
            getattr(engine, "fmc_elevation_power_floor", 1e-6)
            if elevation_power_floor is None
            else elevation_power_floor
        )
        if isinstance(floor, torch.Tensor) and floor.requires_grad:
            raise ValueError("Elevation support floor is a fixed numerical policy")
        floor = float(floor)
        if not math.isfinite(floor) or not 0 <= floor < 1:
            raise ValueError("Elevation support floor must be finite in [0, 1)")
        self.elevation_power_floor = 0.0 if calibration or gradient_support == "full" else floor
        self._last = None
        self.metadata = dict(
            model="physical point-element TX/RX; carrier directivity; current Gaussian elevation",
            physical_transmit=_record_value(self.physical),
            myocardial_delay=_record_value(self.material),
            receive_shadow=_record_value(self.shadow),
            temporal_mode=getattr(self.config, "temporal_mode", "per_transmit"),
            calibration_homogeneous=self.calibration,
            elevation_power_floor=self.elevation_power_floor,
            known_focused_1e_5_failure_retained=True,
            frame_snapshot_neglects_intraframe_motion=True,
            Gaussian_material_branch=(
                "straight-chief TX plus element RX material delay; "
                "Gaussian-wavefront perturbation prior, not exact eikonal"
            ),
            physical_material_branch="Same reciprocal element delay on TX and RX",
            physical_transmit_strength="coherent RF homotopy, not a fitted image mix",
            finite_elevation="small-cloud reference only; native pending",
        )
        if any(_enabled(x) for x in (self.physical, self.material, self.shadow)) and (
            engine.attenuation_model != "power_law" or engine.protocol.spectrum_support != "full"
        ):
            raise ValueError("Enabled propagation requires full-spectrum/power-law acquisition")
        if _enabled(self.material) and not calibration and delay_provider is None:
            raise ValueError(
                "Enabled myocardial delay needs a frame-specific native myocardial path provider"
            )
        if _enabled(self.shadow) and not calibration and shadow_provider is None:
            raise ValueError(
                "Enabled receive shadow needs the actual frame-specific shadow provider"
            )

    def prepare_frame(
        self,
        positions,
        amplitude,
        *,
        myocardial_mask=None,
        pressure_boundary=None,
        pre_shadow_amplitude=None,
        pre_shadow_pressure=None,
        readout_only=False,
    ):
        if self.engine.protocol.image_formation == "coherent_psf" and not self.calibration:
            from .fast import validate_protocol

            validate_protocol(self.engine.protocol)
            return PropagationFrame(
                self,
                positions,
                amplitude,
                myocardial_mask,
                pressure_boundary,
                pre_shadow_amplitude,
                pre_shadow_pressure,
                _defer_fmc=True,
            )
        if self.engine.protocol.harmonic == 2 and _enabled(self.physical):
            from .harmonic_propagation import HarmonicPropagationFrame

            return HarmonicPropagationFrame(
                self,
                positions,
                amplitude,
                myocardial_mask,
                pressure_boundary,
                pre_shadow_amplitude,
                pre_shadow_pressure,
            )
        frame = PropagationFrame(
            self,
            positions,
            amplitude,
            myocardial_mask,
            pressure_boundary,
            pre_shadow_amplitude,
            pre_shadow_pressure,
            _defer_fmc=readout_only,
        )
        if readout_only:
            from .readout_support import restrict_readout_frame

            frame, info = restrict_readout_frame(frame)
            frame.readout_support_info = info
            if _enabled(self.physical):
                frame.FMC, frame.formation = frame._form(None)
            frame.formation["readout_support"] = info
        return frame

    def simulate_transmit(self, tx, positions, amplitude, **kwargs):
        # This cache is one source STATE, not a moving-heart reuse assumption.
        key = (
            id(positions),
            positions.data_ptr(),
            positions._version,
            id(amplitude),
            amplitude._version,
            tuple((k, id(v)) for k, v in kwargs.items()),
        )
        if self._last is None or self._last[0] != key:
            self._last = (key, self.prepare_frame(positions, amplitude, **kwargs))
        return self._last[1].simulate_transmit(tx)

    def clear(self):
        self._last = None

    @property
    def screen_only_paths(self):
        return self.fixed_geometry is None and (
            not _enabled(self.material) or self.delay_provider is None
        )

    def _paths(self, q, cache_key=None, *, compact_screen=False):
        self._path_material_vjps = []
        self._path_delay_replay = None
        replay_bases = {}
        replay_safe = self.fixed_geometry is not None and cache_key is not None and q.is_cuda
        E = len(self.engine.element_x)
        screen_only = compact_screen and self.screen_only_paths
        dtype = torch.float32 if screen_only else torch.float64
        delay = torch.zeros((len(q), E), dtype=dtype, device=q.device)
        chief = delay.new_zeros(len(q))
        if _enabled(self.material) and self.delay_provider is not None:
            # Query chief andallphysicalelements together; no separate enormous cache.
            origins = torch.cat([self.engine.element_x.new_zeros(1), self.engine.element_x])
            if self.fixed_geometry is not None and cache_key is not None:

                def chord_geometry():
                    chord = self.delay_provider.chord(q, origins)
                    return chord[:, 0].contiguous(), chord[:, 1:].contiguous()

                chief_chord, element_chord = self.fixed_geometry.get(
                    ("chord", cache_key), chord_geometry, host=True
                )
                replay_safe = replay_safe and self.fixed_geometry.owns_device_tensors(
                    (chief_chord, element_chord)
                )
                replay_bases.update(
                    chief_chord=chief_chord,
                    element_chord=element_chord,
                    delta_s=self.delay_provider.delta_s,
                    material=self.material,
                )
                # The cached contiguous elements are also the scalar VJP basis.
                # Build chief/element primals independently; concatenating them
                # here would create another large FP64 autograd-saved storage.
                contrast = self.material * self.delay_provider.delta_s
                compact = q.is_cuda
                if compact:
                    with torch.no_grad():
                        chief_value = chief_chord * self.delay_provider.delta_s
                        element_value = element_chord * self.delay_provider.delta_s
                        chief += self.material * chief_value.double()
                        delay += self.material * element_value.double()
                else:
                    chief_value = chief_chord * self.delay_provider.delta_s
                    element_value = element_chord * self.delay_provider.delta_s
                    chief += self.material * chief_value.double()
                    delay += self.material * element_value.double()
                if (
                    chief_value.shape != (len(q),)
                    or element_value.shape != (len(q), E)
                    or not _bounded_finite(chief_value)
                    or not _bounded_finite(element_value)
                ):
                    raise ValueError("Invalid myocardial delay layout/values")
                if compact and isinstance(contrast, torch.Tensor) and contrast.requires_grad:
                    self._path_material_vjps.extend(
                        ((5, contrast, element_chord), (6, contrast, chief_chord))
                    )
            else:
                replay_safe = False
                value = self.delay_provider(q, origins)
                if value.shape != (len(q), E + 1) or not _bounded_finite(value):
                    raise ValueError("Invalid myocardial delay layout/values")
                chief += self.material * value[:, 0].double()
                delay += self.material * value[:, 1:].double()
        if self.engine.delay_screen is not None:
            screen = self.engine.delay_screen
            screen_delay = screen.delay
            if (
                self.gradient_checkpoint
                and torch.is_grad_enabled()
                and any(
                    isinstance(x, torch.Tensor) and x.requires_grad
                    for x in (
                        q,
                        self.engine.element_x,
                        getattr(screen, "rms", None),
                        getattr(screen, "frequency", None),
                        getattr(screen, "screen_depth", None),
                    )
                )
            ):
                from torch.utils.checkpoint import checkpoint

                # Sixteen Fourier modes otherwise retain sixteen source-by-port
                # phase arrays per chunk. Replay them locally in backward; the
                # screen identity/draw stays fixed and the forward is unchanged.
                def screen_delay(points, elements):
                    return checkpoint(
                        screen.delay,
                        points,
                        elements,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )

            if self.fixed_geometry is not None and cache_key is not None:
                from .tensor_acoustics import TensorDelayScreen

                unit = TensorDelayScreen(screen, q.new_tensor(1.0))

                def screen_geometry():
                    normalized = unit.delay(
                        q, torch.cat([self.engine.element_x.new_zeros(1), self.engine.element_x])
                    )
                    return normalized[:, 0].contiguous(), normalized[:, 1:].contiguous()

                chief_draw, element_draw = self.fixed_geometry.get(
                    ("screen", cache_key),
                    screen_geometry,
                    host=True,
                )
                rms = getattr(screen, "rms", screen.config.delay_rms_s)
                replay_safe = replay_safe and self.fixed_geometry.owns_device_tensors(
                    (chief_draw, element_draw)
                )
                replay_bases.update(chief_draw=chief_draw, element_draw=element_draw, rms=rms)
                if q.is_cuda and isinstance(rms, torch.Tensor) and rms.requires_grad:
                    self._path_material_vjps.extend(((5, rms, element_draw), (6, rms, chief_draw)))
                delay += (element_draw * rms).double()
                chief += (chief_draw * rms).double()
            else:
                replay_safe = False
                elements = screen_delay(q, self.engine.element_x)
                center = screen_delay(q, self.engine.element_x.new_zeros(1))[:, 0]
                if screen_only:
                    if elements.dtype != dtype or center.dtype != dtype:
                        raise ValueError("Compact screen paths require float32 screen delays")
                    return elements, center
                delay += elements.double()
                chief += center.double()
        if self._path_material_vjps:
            # Scalar descriptors carry all requested derivatives; eliminate the
            # dense slowness/screen Torch graph before the custom material VJP.
            delay, chief = delay.detach(), chief.detach()
        if replay_safe and replay_bases:
            from .fmc_autograd import MaterialDelayReplay

            self._path_delay_replay = MaterialDelayReplay(**replay_bases)
        return delay, chief

    def _shadows(self, q, cache_key=None):
        E = len(self.engine.element_x)
        if not _enabled(self.shadow) or self.shadow_provider is None:
            return torch.ones((len(q), E + 1), dtype=torch.float32, device=q.device)
        fitting_auto_shadow = torch.is_grad_enabled() and (
            getattr(self.shadow_provider, "execution_policy", "reference") == "auto"
        )
        if self.fixed_geometry is not None and cache_key is not None:
            provider = (
                self.shadow_provider.reference_provider()
                if fitting_auto_shadow
                else self.shadow_provider
            )
            namespace = "shadow_canonical" if fitting_auto_shadow else "shadow"
            value = self.fixed_geometry.get(
                (namespace, cache_key),
                lambda: provider(q, self.engine.element_x),
                host=True,
            )
        else:
            value = self.shadow_provider(q, self.engine.element_x)
        return self._shadow_factors(q, value)

    def _shadow_factors(self, q, value):
        """Validate and apply shadow strength to an already integrated path field."""
        E = len(self.engine.element_x)
        if (
            value.shape != (len(q), E + 1)
            or not _bounded_finite(value)
            or bool((value < 0).any())
            or (
                not getattr(self.shadow_provider, "allow_reference_cancellation", False)
                and bool((value > 1).any())
            )
        ):
            raise ValueError(
                "One-way factors must be finite/nonnegative; factors above1 require "
                "explicit material reference cancellation"
            )
        # Positive-strength endpoint interpolation in attenuation (log factors).
        # No stored source amplitude is divided; zeros remain opaque at endpoint1.
        if _endpoint(self.shadow, 1):
            return value.float()
        chief = value[:, :1].double()
        # Opaque rays are a fixed visibility branch. Avoid log(0) producing
        # NaN parameter derivatives while retaining exact zeros at endpoint one.
        receive_value = value[:, 1:].double()
        tiny = torch.finfo(torch.float64).tiny
        receive = torch.exp(
            (1 - self.shadow) * torch.log(chief.clamp_min(tiny))
            + self.shadow * torch.log(receive_value.clamp_min(tiny))
        )
        receive = torch.where(
            ((chief == 0) & (self.shadow < 1)) | ((receive_value == 0) & (self.shadow > 0)),
            0.0,
            receive,
        )
        return torch.cat([chief, receive], 1).float()


class PropagationFrame:
    def __init__(
        self,
        operator,
        positions,
        amplitude,
        mask,
        payload,
        pre_amplitude,
        pre_payload,
        *,
        _defer_fmc=False,
    ):
        self.operator = operator
        self.engine = operator.engine
        if positions.ndim != 2 or positions.shape[1] != 3 or amplitude.shape != (len(positions),):
            raise ValueError("Source layout differs")
        self.q = positions
        self.A = amplitude
        self.mask = (
            torch.zeros(len(positions), dtype=torch.bool, device=positions.device)
            if mask is None
            else mask
        )
        if self.mask.shape != amplitude.shape or self.mask.dtype != torch.bool:
            raise ValueError("Myocardial mask must align source rows")
        self.payload = payload
        self.W = _vectors(payload, positions)
        if self.W is not None and bool((self.mask & (self.W != 0).any(1)).any()):
            raise ValueError("Pressure rows cannot receive myocardial BSC transfer")
        if _enabled(operator.shadow) and not operator.calibration:
            if pre_amplitude is None or pre_amplitude.shape != amplitude.shape:
                raise ValueError("Pre-shadow source amplitudes required")
            self.source_A = pre_amplitude
            if payload is not None and pre_payload is None:
                raise ValueError("Pre-shadow canonical pressure vectors required")
            same_vectors = (
                payload is not None
                and payload.source_start == pre_payload.source_start
                and payload.coefficient_vectors is pre_payload.coefficient_vectors
            )
            self.source_W = self.W if same_vectors else _vectors(pre_payload, positions)
        else:
            self.source_A = self.A
            self.source_W = self.W
        self.FMC = None
        self.formation = {}
        if _enabled(operator.physical) and not _defer_fmc:
            self.FMC, self.formation = self._form(None)

    def simulate_transmit(self, tx):
        op = self.operator
        physical = None
        if _enabled(op.physical):
            delay, apod = self.engine.scheme.delays_and_apodization(tx)
            f = (
                torch.arange(
                    self.engine.samples // 2 + 1, dtype=torch.float64, device=self.q.device
                )
                * self.engine.protocol.sampling_rate_hz
                / self.engine.samples
            )
            drive = (
                apod.double()[:, None]
                / apod.double().sum()
                * torch.exp(-2j * math.pi * delay.double()[:, None] * f)
            )
            band = drive.to(self.FMC.dtype)[:, None, :] * self.FMC
            band = band.sum(0)
            physical = torch.fft.ifft(
                torch.nn.functional.pad(band, (0, self.engine.samples - band.shape[-1])), dim=-1
            )
            if _endpoint(op.physical, 1):
                return physical
        if _enabled(op.material) or _enabled(op.shadow):
            band, _ = self._form(tx)
            band = band[0]
            legacy = torch.fft.ifft(
                torch.nn.functional.pad(band, (0, self.engine.samples - band.shape[-1])), dim=-1
            )
        else:
            kw = {}
            if bool(self.mask.any()):
                kw["myocardial_mask"] = self.mask
            if self.payload is not None:
                kw["pressure_boundary"] = self.payload
            legacy = op.legacy(tx, self.q, self.A, **kw)
        if physical is None:
            return legacy
        if isinstance(op.physical, torch.Tensor) and op.physical.requires_grad:
            # Preserve either forward endpoint exactly while retaining its local
            # coherent RF derivative. Generic interior values use the old law.
            value = op.physical.detach()
            if value == 1:
                return physical + (op.physical - value) * (physical - legacy)
            if value == 0:
                return legacy + op.physical * (physical - legacy)
        return legacy + op.physical * (physical - legacy)

    def _form(self, gaussian_tx):
        if self.q.is_cuda:
            return self._form_cuda(gaussian_tx)
        return self._form_reference(gaussian_tx)

    def _form_reference(self, gaussian_tx):
        """Continuous Fourier source/pair sum; bounded CPU/debug reference."""
        engine = self.engine
        op = self.operator
        p = engine.protocol
        E = len(engine.element_x)
        F = engine.samples // 2 + 1
        if len(self.q) * E * E * F > 20_000_000:
            raise ValueError(
                "Continuous CPU reference limited to20million pair-frequency events; useCUDA"
            )
        f = (
            torch.arange(F, dtype=torch.float64, device=self.q.device)
            * p.sampling_rate_hz
            / engine.samples
        )
        output = torch.zeros(
            (E if gaussian_tx is None else 1, E, F), dtype=torch.complex128, device=self.q.device
        )
        cp = engine.class_pulse.to(torch.complex128)
        H = getattr(engine, "myocardial_transfer", None)
        for start in range(0, len(self.q), op.chunk):
            q = self.q[start : start + op.chunk]
            A = self.source_A[start : start + op.chunk].double()
            W = None if self.source_W is None else self.source_W[start : start + op.chunk].double()
            cache_key = ("reference", start, len(q)) if op.fixed_geometry is not None else None
            delta, chief = op._paths(q, cache_key if gaussian_tx is None else None)
            shadow = op._shadows(q, cache_key).double()
            R = (q.double()[:, None] - engine.elements.double()[None]).norm(dim=2).clamp_min(1e-6)
            port = torch.sinc(
                p.receive_frequency_hz
                * p.element_width_m
                / p.speed_of_sound_m_s
                * (q.double()[:, None, 0] - engine.element_x.double()[None])
                / R
            ) * (0.05 / R)
            if gaussian_tx is None:
                lens = engine.elevation.response(q[:, 1], q[:, 2]).double() ** 2
                js = range(E)
            else:
                path, gain, lens = engine.transmit_path_and_gain(gaussian_tx, q)
                incident = (
                    (
                        op.pressure_incident_directions[start : start + len(q)]
                        if hasattr(op, "pressure_incident_directions")
                        else engine.scheme.incident_direction(gaussian_tx, q)
                    )
                    if W is not None
                    else None
                )
                js = [0]
            for j in js:
                for e in range(E):
                    if gaussian_tx is None:
                        total = R[:, j] + R[:, e]
                        extra = delta[:, j] + delta[:, e]
                        txgain = port[:, j]
                        sh = shadow[:, j + 1] * shadow[:, e + 1]
                        incoming = (
                            ((q.double() - engine.elements[j].double()) / R[:, j, None] * W).sum(1)
                            if W is not None
                            else None
                        )
                    else:
                        total = path.double() + R[:, e]
                        extra = chief + delta[:, e]
                        txgain = gain.double()
                        sh = shadow[:, 0] * shadow[:, e + 1]
                        incoming = (incident.double() * W).sum(1) if W is not None else None
                    loss = torch.exp(
                        -engine.alpha_np_m * total
                        + 0.5 * (engine.alpha_slope_np_m_hz * engine.sigma * total) ** 2
                    )
                    common = lens * txgain * port[:, e] * sh * loss * (q[:, 2] > 0)
                    if gaussian_tx is None and op.elevation_power_floor:
                        common = torch.where(lens >= op.elevation_power_floor, common, 0)
                    position = (total / engine.max_path_m).clamp(0, 1) * (engine.classes - 1)
                    lower = position.floor().long().clamp(max=engine.classes - 2)
                    upper = position - lower
                    pulse = (1 - upper[:, None]) * cp[lower] + upper[:, None] * cp[lower + 1]
                    scalar = A[:, None] * pulse
                    if H is not None:
                        scalar = scalar * torch.where(
                            self.mask[start : start + len(q), None],
                            H[:F].to(torch.complex128)[None],
                            1.0,
                        )
                    if W is not None:
                        direction = (engine.elements[e].double() - q.double()) / R[:, e, None]
                        projection = (direction * W).sum(1)
                        visible = ((incoming > 0) & (projection < 0)) | (
                            (incoming < 0) & (projection > 0)
                        )
                        pressure = (
                            projection[:, None]
                            * visible[:, None]
                            * (
                                1
                                / (
                                    2
                                    * math.pi
                                    * p.receive_frequency_hz
                                    / p.speed_of_sound_m_s
                                    * R[:, e, None]
                                )
                                + 1j * f[None] / p.receive_frequency_hz
                            )
                        )
                        scalar = scalar + pressure * pulse
                    arrival = total / p.speed_of_sound_m_s + extra
                    wave = torch.exp(-2j * math.pi * arrival[:, None] * f)
                    # The existing finite causal echo train, with the SAMEsample quantization.
                    reverb = getattr(engine, "tensor_reverberation", p.reverberation)
                    if _enabled(reverb.strength):
                        step = round(reverb.delay_s * p.sampling_rate_hz) / p.sampling_rate_hz
                        train = torch.ones_like(wave)
                        for echo in range(1, reverb.echoes + 1):
                            valid = (arrival + echo * step < engine.samples / p.sampling_rate_hz)[
                                :, None
                            ]
                            train += (
                                reverb.strength
                                * (1 - reverb.decay)
                                * reverb.decay ** (echo - 1)
                                * torch.exp(-2j * math.pi * f[None] * echo * step)
                                * valid
                            )
                        wave *= train
                    output[j, e] += (common[:, None] * scalar * wave).sum(0)
        return output, dict(
            backend="continuous CPU reference",
            source_pairs=len(self.q) * output.shape[0] * E,
            pressure_directed=self.W is not None,
        )

    def _form_cuda(self, gaussian_tx, kind="all", *, _row_range=None):
        from dataclasses import replace

        import cupy

        from .propagation import reverberate

        engine = self.engine
        op = self.operator
        p = engine.protocol
        tensor_constants = getattr(engine, "tensor_fmc_constants", None)
        for name, value in (
            ("speed_of_sound_m_s", p.speed_of_sound_m_s),
            ("sampling_rate_hz", p.sampling_rate_hz),
            ("receive_frequency_hz", p.receive_frequency_hz),
            ("center_frequency_hz", p.center_frequency_hz),
            ("element_width_m", p.element_width_m),
            ("alpha_np_m", engine.alpha_np_m),
            ("alpha_slope_np_m_hz", engine.alpha_slope_np_m_hz),
            ("sigma", engine.sigma),
            ("max_path_m", engine.max_path_m),
        ):
            if (
                isinstance(value, torch.Tensor)
                and value.requires_grad
                and (tensor_constants is None or name not in ("alpha_np_m", "alpha_slope_np_m_hz"))
            ):
                raise NotImplementedError(f"CUDA FMC does not differentiate scalar setting {name}")
        if tensor_constants is None:
            constants = (
                p.speed_of_sound_m_s,
                p.receive_frequency_hz * p.element_width_m / p.speed_of_sound_m_s,
                engine.alpha_np_m,
                engine.alpha_slope_np_m_hz * engine.sigma,
                engine.max_path_m,
                2 * math.pi * p.receive_frequency_hz / p.speed_of_sound_m_s,
            )
            tensor_constants = torch.tensor(constants, dtype=torch.float64, device=self.q.device)
        else:
            # Only the explicitly packed alpha/slope inputs are trainable. The
            # custom discrete VJP reconnects these scalar launch arguments.
            if tensor_constants.shape != (6,) or tensor_constants.device != self.q.device:
                raise ValueError("FMC constants must be six device scalars")
            constants = tensor_constants.detach().cpu().tolist()
        E = len(engine.element_x)
        C = engine.classes
        has_pressure = self.source_W is not None and (
            (
                torch.is_grad_enabled()
                and (
                    self.source_W.requires_grad
                    or any(item[0] == 4 for item in getattr(op, "source_material_vjps", ()))
                )
            )
            or bool(torch.count_nonzero(self.source_W))
        )
        if kind == "all" and has_pressure:
            scalar, scalar_info = self._form_cuda(gaussian_tx, kind="scalar")
            boundary, boundary_info = self._form_cuda(gaussian_tx, kind="pressure")
            return scalar + boundary, dict(
                scalar=scalar_info,
                pressure=boundary_info,
                banks="sequential, scalar bank released before directed pressure bank",
            )
        pressure = kind == "pressure"
        from .pressure_stream import should_stream_pressure

        if (
            pressure
            and gaussian_tx is None
            and _row_range is None
            and should_stream_pressure(engine, E)
        ):
            from .pressure_stream import streamed_pressure_rows

            return streamed_pressure_rows(self, E)
        pressure_flag = 2 if pressure else 0
        source_start = self.payload.source_start if pressure else 0
        source_q = self.q[source_start:]
        source_A = (
            self.source_A[source_start:]
            if not pressure
            else self.source_A[source_start:].new_zeros(len(source_q))
        )
        source_mask = (
            self.mask[source_start:]
            if not pressure
            else torch.zeros(len(source_q), dtype=torch.bool, device=self.q.device)
        )
        from .class_bank import select_class_bank, spectral_engine

        global_C = C
        class_window = None
        if gaussian_tx is None and op.fixed_geometry is None:
            class_cache = getattr(self, "_class_bank_windows", None)
            if class_cache is None:
                class_cache = self._class_bank_windows = {}
            class_window = select_class_bank(
                engine,
                source_q,
                self.source_A,
                self.source_W,
                tensor_constants,
                maxpath=constants[4],
                cache=class_cache,
            )
        if class_window is not None:
            C = class_window.count
        spectral_view = spectral_engine(engine, class_window)
        class_arguments = (
            ()
            if class_window is None
            else (
                np.int32(class_window.first),
                np.int32(C),
            )
        )
        triangular = gaussian_tx is None and not pressure
        channels = 2
        rows = E if gaussian_tx is None else 1
        row_start = 0
        if _row_range is not None:
            if not pressure or gaussian_tx is not None:
                raise ValueError("Row streaming requires directed physical pressure FMC")
            row_start, row_stop = _row_range
            if not 0 <= row_start < row_stop <= E:
                raise ValueError("Pressure row tile lies outside the physical aperture")
            rows = row_stop - row_start
        nfft = 2 * engine.samples
        sizes = [E - j if triangular else E for j in range(rows)]
        total = sum(channels * C * R * nfft for R in sizes)
        _require_bank_memory(total * 4, self.q.device)
        bank = torch.zeros(total, dtype=torch.float32, device=self.q.device)
        offsets = []
        offset = 0
        for R in sizes:
            offsets.append(offset)
            offset += channels * C * R * nfft
        lut = _kb_lut(self.q.device)
        errors = torch.zeros(2, dtype=torch.int32, device=self.q.device)
        index = self.q.device.index or 0
        receiver_fast = (
            op.fixed_geometry is not None
            and op.fixed_geometry.formation_execution == "receiver_fast"
        )
        from .interpolation_policy import select_interpolator

        interpolator = select_interpolator(
            engine, "kb6" if op.fixed_geometry is None else op.fixed_geometry.formation_interpolator
        )
        # The cubic adjoint is tested for fixed scalar material contractions.
        described = {item[0] for item in getattr(op, "source_material_vjps", ())}
        if (
            gaussian_tx is not None
            or (source_A.requires_grad and 1 not in described)
            or (pressure and self.source_W.requires_grad and 4 not in described)
            or (op.fixed_geometry is not None and op.fixed_geometry.cache_elementary)
        ):
            interpolator = "kb6"
        op.metadata["formation_interpolator"] = interpolator
        geometry_execution = getattr(engine, "fmc_geometry_execution", "reference")
        if geometry_execution not in ("auto", "reference", "precompute"):
            raise ValueError("FMC geometry execution must be auto, reference or precompute")
        precompute_geometry = (
            geometry_execution in ("auto", "precompute")
            and not receiver_fast
            and interpolator == "kb6"
            and not (op.fixed_geometry is not None and op.fixed_geometry.cache_elementary)
        )
        op.metadata["formation_geometry_execution"] = (
            "precompute" if precompute_geometry else "reference"
        )
        block = 256 if op.fixed_geometry is None else op.fixed_geometry.formation_block
        fn = (
            _receiver_module(index).get_function("form_row_receiver_fast")
            if receiver_fast
            else _cuda_module(index).get_function("form_row")
        )
        if interpolator == "cubic4":
            fn = _cubic_module(index).get_function(
                "form_row_receiver_fast_cubic4" if receiver_fast else "form_row_cubic4"
            )
        if class_window is not None:
            from .class_bank import cuda_module as class_module

            fn = class_module(index).get_function("form_row_compact")
        # Acquisition metadata and row layouts are fixed across source chunks.
        row_layouts = [
            (
                R,
                offsets[j],
                channels * C * R * nfft,
                (np.int32(row_start + j), np.int32(j if triangular else 0), np.int32(R)),
            )
            for j, R in enumerate(sizes)
        ]
        scalar_tail = (
            np.int32(nfft),
            np.int32(global_C),
            np.int32(len(lut)),
            np.int32(pressure_flag),
            np.int32(gaussian_tx is not None),
            np.float64(constants[0]),
            np.float64(p.sampling_rate_hz),
            np.float32(constants[1]),
            np.float32(constants[2]),
            np.float32(constants[3]),
            np.float32(constants[4]),
            np.float64(constants[5]),
        )
        element_count = np.int32(E)
        exact_skipped = 0
        lens_skipped = 0
        adjoint_records, adjoint_inputs, material_vjps, delay_replays = [], [], [], []
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
        ):
            bank_view = cupy.from_dlpack(bank)
            errors_view = cupy.from_dlpack(errors)
            chunk_exports = elementary_exports = None
            from .formation_support import formation_chunks

            source_specs = tuple(
                (input_index, control, basis if pressure else basis[source_start:])
                for input_index, control, basis in getattr(op, "source_material_vjps", ())
                if input_index == (4 if pressure else 1)
            )
            source_vectors = (
                self.source_W[source_start:] if pressure else torch.zeros_like(source_q)
            )
            chunks_formed = retained_rows = 0

            def build_source_chunks():
                return formation_chunks(
                    op,
                    source_q,
                    source_A,
                    source_mask,
                    source_vectors,
                    gaussian_tx,
                    tensor_constants,
                    (pressure, source_specs),
                )

            source_cache = (
                getattr(self, "_pressure_source_cache", None)
                if pressure and geometry_execution == "auto" and not torch.is_grad_enabled()
                else None
            )
            packed_chunks = (
                source_cache.chunks((kind, source_start), build_source_chunks, E)
                if source_cache is not None
                else build_source_chunks()
            )
            for chunk_number, chunk_values in enumerate(packed_chunks):
                values, packed_specs, source_indices, skipped, floor_skipped = chunk_values
                exact_skipped += skipped
                lens_skipped += floor_skipped
                q, A, mask, W, L, path, gain, incident = values
                if pressure and hasattr(op, "pressure_incident_directions"):
                    incident = op.pressure_incident_directions.index_select(
                        0, source_indices
                    ).contiguous()
                if not len(q):
                    continue
                chunks_formed += 1
                retained_rows += len(q)
                cache_key = None
                if op.fixed_geometry is not None:
                    cache_key = (
                        "formation_support",
                        source_start,
                        op.support_execution,
                        source_indices.detach().cpu().numpy().tobytes(),
                    )
                # The Gaussian debug path retains exact screen evaluation: a
                # weak self-energy loss can amplify normalized-screen FP32
                # roundoff in its phase derivatives. The native physical FMC
                # fitting path uses the compact geometry bases.
                path_cache_key = cache_key if gaussian_tx is None else None
                if source_cache is not None:
                    # Eligibility excludes all AD/custom providers. Clear the
                    # per-chunk derivative descriptors even on a cache hit.
                    op._path_material_vjps = []
                    op._path_delay_replay = None
                    delta, chief, shadow = source_cache.get(
                        ("providers", kind, source_start, chunk_number),
                        lambda q=q, path_cache_key=path_cache_key, cache_key=cache_key: (
                            *op._paths(q, path_cache_key),
                            op._shadows(q, cache_key),
                        ),
                        provider_rows=len(q),
                        provider_row_bytes=12 * E + 12,
                    )
                else:
                    delta, chief = op._paths(q, path_cache_key)
                    shadow = op._shadows(q, cache_key)
                elementary = None
                if op.fixed_geometry is not None and op.fixed_geometry.cache_elementary:
                    if receiver_fast:
                        raise ValueError(
                            "Cached elementary geometry needs formation_execution=reference"
                        )
                    elementary = op.fixed_geometry.elementary(
                        q, engine.element_x, constants[1], cache_key
                    )
                if precompute_geometry:
                    from .one_way_geometry import elementary_geometry

                    elementary = (
                        source_cache.get(
                            ("elementary", kind, source_start, chunk_number),
                            lambda q=q: elementary_geometry(q, engine.element_x, constants[1]),
                            optional=True,
                        )
                        if source_cache is not None
                        else elementary_geometry(q, engine.element_x, constants[1])
                    )
                descriptors = ()
                if op._path_material_vjps:
                    from .fmc_autograd import ScalarMaterialVJP

                    descriptors = tuple(ScalarMaterialVJP(*item) for item in op._path_material_vjps)
                if source_specs:
                    from .fmc_autograd import ScalarMaterialVJP

                    descriptors += tuple(
                        ScalarMaterialVJP(input_index, control, basis.contiguous())
                        for input_index, control, basis in packed_specs
                    )
                # The same thirteen source tensors feed every FMC row. Export
                # them once, retaining the identical Torch inputs for the VJP.
                tensors = (
                    q,
                    A,
                    L.float().contiguous(),
                    mask,
                    W,
                    delta.contiguous(),
                    chief.contiguous(),
                    shadow.contiguous(),
                    engine.element_x,
                    lut,
                    path.float().contiguous(),
                    gain.float().contiguous(),
                    incident.float().contiguous(),
                )
                chunk_exports = tuple(
                    cupy.from_dlpack(t.detach() if t.requires_grad else t) for t in tensors
                )
                chunk_adjoint = torch.is_grad_enabled() and (
                    bool(descriptors) or any(t.requires_grad for t in (*tensors, tensor_constants))
                )
                if chunk_adjoint:
                    adjoint_inputs.extend((*tensors, tensor_constants))
                source_count = np.int64(len(q))
                launch = fn
                elementary_exports = ()
                if elementary is not None:
                    from .fixed_geometry import cuda_module

                    if precompute_geometry:
                        from .one_way_geometry import cuda_module as one_way_module

                        launch = (
                            class_module(index, True).get_function("form_row_compact_precomputed")
                            if class_window is not None
                            else one_way_module(index).get_function("form_row_precomputed")
                        )
                    else:
                        launch = cuda_module(index).get_function("form_row_fixed")
                    elementary_exports = tuple(cupy.from_dlpack(t) for t in elementary)
                chunk_rows = []
                for R, first, length, row_scalars in row_layouts:
                    scalars = (source_count, element_count, *row_scalars, *scalar_tail)
                    if chunk_adjoint:
                        chunk_rows.append((first, length, scalars))
                    work = len(q) * R
                    if work:
                        args = (
                            *chunk_exports,
                            bank_view[first : first + length],
                            errors_view,
                            *scalars,
                            *elementary_exports,
                            *class_arguments,
                        )
                        launch((min((work + block - 1) // block, 1 << 20),), (block,), args)
                if chunk_rows:
                    adjoint_records.append(chunk_rows)
                    material_vjps.append(descriptors)
                    delay_replays.append(
                        op._path_delay_replay if getattr(engine, "fmc_delay_replay", True) else None
                    )
        if receiver_fast:
            # Launch wrappers must not retain the old bank after conversion;
            # the adjoint receives only the canonical bank and source metadata.
            args = tensors = row = None
            bank_view = errors_view = chunk_exports = elementary_exports = None
            bank = _canonical_impulse_bank(
                bank,
                sizes,
                offsets,
                channels,
                C,
                nfft,
                conversion=op.fixed_geometry.formation_conversion,
            )
        from .fmc_autograd import attach_impulse_adjoint

        interpolator_options = {"interpolator": interpolator} if interpolator == "cubic4" else {}
        general_precision = getattr(engine, "fmc_general_precision", "fp32")
        if any(material_vjps) or interpolator == "cubic4":
            bank = attach_impulse_adjoint(
                bank,
                adjoint_records,
                adjoint_inputs,
                material_vjps=material_vjps,
                material_precision="fp64" if gaussian_tx is not None else "fp32",
                delay_replays=delay_replays,
                general_precision=general_precision,
                **interpolator_options,
            )
        else:
            bank = attach_impulse_adjoint(
                bank, adjoint_records, adjoint_inputs, general_precision=general_precision
            )
        # Saved-tensor hooks now own every requested backward value. Keeping
        # these forward lists through the FFT would unnecessarily retain all
        # active chunks on CUDA even when their saved state is on the host.
        adjoint_inputs = material_vjps = delay_replays = None
        op._path_delay_replay = None
        args = tensors = row = descriptors = elementary = None
        bank_view = errors_view = chunk_exports = elementary_exports = None
        q = A = W = L = path = gain = incident = delta = chief = shadow = None
        if interpolator == "cubic4":
            from .interpolation_policy import cubic_correction

            f, correction = cubic_correction(engine)
        else:
            f, correction = _kb_correction(engine)
        F = len(f)
        from .spectral_material import compact_spectral_bank

        if gaussian_tx is not None and hasattr(engine, "spectral_receiver_tile"):
            from .spectral_material import compact_spectral_row

            # One receiver bank is sufficient. Bound FFT temporaries as well,
            # rather than expanding every receiver/class spectrum together.
            row = bank.reshape(channels, C, E, nfft)
            pieces = []
            receiver_tile = getattr(engine, "spectral_receiver_tile", 16)
            for first_receiver in range(0, E, receiver_tile):
                piece = compact_spectral_row(
                    row[:, :, first_receiver : first_receiver + receiver_tile],
                    spectral_view,
                    f,
                    correction,
                    pressure=pressure,
                )
                if piece is None:
                    pieces = []
                    break
                pieces.append(piece)
            output = torch.cat(pieces)[None] if pieces else None
        else:
            output = compact_spectral_bank(
                bank,
                spectral_view,
                sizes,
                offsets,
                rows=rows,
                elements=E,
                triangular=triangular,
                pressure=pressure,
                frequency=f,
                correction=correction,
            )
        whole_bank_spectral = output is not None
        if output is None:
            output = torch.empty((rows, E, F), dtype=torch.complex64, device=self.q.device)
            H = getattr(engine, "myocardial_transfer", None)
            H = torch.ones(F, dtype=torch.complex64, device=self.q.device) if H is None else H[:F]
            cp = spectral_view.class_pulse
            for j, R in enumerate(sizes):
                first = j if triangular else 0
                row = bank[offsets[j] : offsets[j] + channels * C * R * nfft].reshape(
                    channels, C, R, nfft
                )
                from .spectral_material import compact_spectral_row

                result = compact_spectral_row(row, spectral_view, f, correction, pressure=pressure)
                if result is None:
                    reverb = getattr(engine, "tensor_reverberation", p.reverberation)
                    if _enabled(reverb.strength):
                        row = reverberate(
                            row,
                            replace(
                                reverb,
                                delay_s=round(reverb.delay_s * p.sampling_rate_hz)
                                / p.sampling_rate_hz,
                            ),
                            2 * p.sampling_rate_hz,
                            p.harmonic,
                        )
                    spectrum = torch.fft.rfft(row, dim=-1)[..., :F] * correction
                    if pressure:
                        result = (
                            (
                                spectrum[0]
                                + 1j * f[None, None] / p.receive_frequency_hz * spectrum[1]
                            )
                            * cp[:, None]
                        ).sum(0)
                    else:
                        result = ((spectrum[0] + spectrum[1] * H[None, None]) * cp[:, None]).sum(0)
                output[j, first:] = result
                if triangular:
                    output[first:, j] = result
        flags = errors.cpu().tolist()
        if flags != [0, 0]:
            error = RuntimeError(
                f"PhysicalFMC bounds/nonfinite failures:{flags}; "
                f"out_of_record_arrivals={flags[0]}, nonfinite_failures={flags[1]}, "
                f"kind={kind}, samples={engine.samples}, rate_hz={p.sampling_rate_hz}"
            )
            error.scanner_diagnostics = dict(
                flags=flags,
                out_of_record_arrivals=flags[0],
                nonfinite_failures=flags[1],
                kind=kind,
                row_range=_row_range,
                samples=engine.samples,
                sampling_rate_hz=p.sampling_rate_hz,
            )
            raise error
        return output, dict(
            backend="KB2/J6/FP32 weights and atomics/FP64 paths",
            impulse_bytes=total * 4,
            global_attenuation_classes=global_C,
            stored_attenuation_classes=C,
            stored_class_first=0 if class_window is None else class_window.first,
            class_bank_execution="full_global"
            if class_window is None
            else "exact_global_grid_window",
            impulse_layout="receiver_fast then canonical transpose"
            if receiver_fast
            else "canonical",
            formation_block=block,
            formation_interpolator=interpolator,
            layout_conversion_bytes=total
            * 4
            * (2 if op.fixed_geometry.formation_conversion == "row" else 1)
            if receiver_fast
            else 0,
            layout_scratch_bytes=(
                channels * C * max(sizes) * nfft * 4
                if receiver_fast and op.fixed_geometry.formation_conversion == "row"
                else total * 4
                if receiver_fast
                else 0
            ),
            material_path_execution=(
                "exact provider replay / FP64 adjoint"
                if gaussian_tx is not None
                else "fixed geometry bases"
                if op.fixed_geometry is not None
                else "general provider"
            ),
            spectral_adjoint="whole_bank" if whole_bank_spectral else "row_or_torch_reference",
            FFT_streams=channels * C * sum(sizes),
            FFT_length=nfft,
            pressure_directed=pressure,
            triangular=triangular,
            source_chunk=op.chunk,
            support_execution=op.support_execution,
            formation_chunks=chunks_formed,
            formation_row_launches=chunks_formed * len(row_layouts),
            source_rows_retained=retained_rows,
            source_rows_input=len(source_q),
            source_rows_skipped_exact_zero=exact_skipped,
            source_rows_skipped_lens_floor=lens_skipped,
            elevation_power_floor=op.elevation_power_floor if gaussian_tx is None else 0.0,
            path_cache=(
                "source chunks retained for requested first derivatives"
                if adjoint_records
                else "one bounded sourcechunk only"
            ),
            autograd="discrete CUDA KB/class-interpolation VJP"
            if adjoint_records
            else "not requested",
            failures=flags,
            known_focused_1e_5_failure_retained=True,
        )


def finite_strip_response(
    points,
    element_x,
    frequency_hz,
    *,
    focus_m=0.08,
    waist_m=0.002,
    speed_m_s=1540.0,
    reference_frequency_hz=2.5e6,
    nodes=64,
):
    """Coherent finite-height lens Qrelative to ALREADYmodeled centerGreen.

    Small CPU/debug reference only. Fixed focal normalization, complete phase;
    no replacement by an amplitude-only Gaussian. Native compressed model pending.
    """
    q = np.asarray(points, dtype=float)
    xe = np.asarray(element_x, dtype=float)
    f = np.asarray(frequency_hz, dtype=float)
    if len(q) * len(xe) * len(f) > 8_000_000:
        raise ValueError("Finite strip reference limited to8millionpoint/RX/frequency values")
    height = (
        2.199123071161498 * (speed_m_s / reference_frequency_hz) * focus_m / (math.pi * waist_m)
    )
    x, w = np.polynomial.legendre.leggauss(nodes)
    eta = x * height / 2
    weights = w * height / 2
    lens = np.sqrt(focus_m**2 + eta**2) - focus_m
    normalization = 1 / np.sum(weights * focus_m / np.sqrt(focus_m**2 + eta**2))
    rho = np.sqrt((q[:, None, 0] - xe[None]) ** 2 + q[:, None, 2] ** 2)
    centre = np.sqrt(rho**2 + q[:, None, 1] ** 2)
    output = np.empty((len(q), len(xe), len(f)), dtype=np.complex128)
    radius = np.sqrt(rho[..., None] ** 2 + (q[:, None, 1, None] - eta) ** 2)
    tau = (radius - centre[..., None] - lens) / speed_m_s
    for first in range(0, len(f), 128):
        last = min(first + 128, len(f))
        output[..., first:last] = normalization * np.sum(
            (weights * centre[..., None] / radius)[..., None]
            * np.exp(-2j * math.pi * tau[..., None] * f[None, None, None, first:last]),
            axis=2,
        )
    return output
