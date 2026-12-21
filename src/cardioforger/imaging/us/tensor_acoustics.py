"""Explicit continuous acoustic overrides of an immutable configured engine.

The copied engine shares its fixed acquisition/protocol, stochastic screen draw,
geometry and exposure calibration. Rebind on every optimization step. Tensor
controls never enter serialized configuration or change sampling/FFT identities.
"""

import copy
import math
from dataclasses import dataclass

import torch

from .propagation import DelayScreen


def _scalar(value, engine, name, lower=0, upper=None):
    if not isinstance(value, torch.Tensor):
        value = torch.tensor(value, device=engine.device, dtype=torch.float64)
    if value.ndim or value.device != engine.device or not value.is_floating_point():
        raise ValueError(f"{name} must be a floating scalar on the engine device")
    if not bool(torch.isfinite(value)) or bool(value < lower):
        raise ValueError(f"{name} must be finite and at least {lower}")
    if upper is not None and bool(value > upper):
        raise ValueError(f"{name} must be at most {upper}")
    return value


def myocardial_transfer(engine, power):
    """Existing amplitude law (f/f0)^(power/2), with finite exponent derivatives.

    DC follows the original branch: unity at power zero and zero above zero.
    Its local derivative is zero; the isolated DC jump at zero is a discrete
    branch, not a derivative of a continuous spectral family. All positive
    frequency bins retain their ordinary exponent derivatives, including zero.
    """
    p = engine.protocol
    frequency = torch.arange(engine.samples // 2 + 1, device=engine.device, dtype=torch.float64)
    frequency = frequency * (p.sampling_rate_hz / engine.samples)
    frequency = frequency / p.center_frequency_hz
    safe = torch.where(frequency > 0, frequency, 1)
    transfer = safe.pow(power / 2)
    transfer = torch.where(frequency > 0, transfer, (power == 0).to(transfer.dtype))
    transfer = transfer.float()
    if not bool(torch.isfinite(transfer).all()):
        raise ValueError("Myocardial spectral power is not representable in float32")
    return torch.nn.functional.pad(transfer, (0, engine.samples - len(transfer)))


def receiver_response(frequency, rolloff):
    """Original receiver law with a finite zero-control branch.

    At zero the original all-pass DC value is retained with zero local
    derivative. Positive frequency bins are locally flat below their threshold.
    The DC jump when enabling a rolloff is a fixed discrete branch.
    """
    safe = torch.where(rolloff > 0, rolloff, torch.ones_like(rolloff))
    response = torch.sin((frequency / safe).clamp(0, 1) * (math.pi / 2)).square()
    return torch.where(rolloff > 0, response, torch.ones_like(response))


class TensorDelayScreen(DelayScreen):
    """Same Fourier draws with trainable RMS, spatial scale and screen depth."""

    def __init__(self, reference, rms, correlation=None, depth=None):
        self.__dict__.update(reference.__dict__)
        self.rms = rms
        if correlation is not None:
            self.frequency = self.standard_frequency / correlation
        if depth is not None:
            self.screen_depth = depth

    def at(self, x):
        value = torch.zeros_like(x)
        for w, phase in zip(self.frequency.unbind(), self.phase.unbind(), strict=True):
            value = value + torch.cos(w * x + phase)
        bound = 3 * self.rms
        scale = self.rms * math.sqrt(2 / self.modes)
        safe = torch.where(bound != 0, bound, torch.ones_like(bound))
        argument = value * scale / safe
        argument = torch.where(bound != 0, argument, value * (math.sqrt(2 / self.modes) / 3))
        return bound * torch.tanh(argument)


@dataclass(frozen=True)
class TensorReverberation:
    """Runtime echo coefficients; fixed delay/count retain ordinary scalar types."""

    strength: object
    delay_s: float
    decay: object
    echoes: int
    harmonic_ratio: object


def _prepare_engine(
    engine,
    *,
    myocardial_power=None,
    attenuation_db_cm_mhz=None,
    attenuation_power=None,
    receiver_rolloff_hz=None,
    aberration_rms_s=None,
    aberration_correlation_m=None,
    aberration_screen_depth_m=None,
    elevation_focus_m=None,
    elevation_waist_m=None,
    focus_depth_m=None,
    transmit_span_deg=None,
    receive_f_number=None,
    fractional_bandwidth=None,
    reverberation_strength=None,
    reverberation_decay=None,
    reverberation_harmonic_ratio=None,
):
    """Copy/rebind the production engine with explicit scalar tensor controls.

    Canonical ``protocol`` remains identical. Reverberation delay/echo count,
    stochastic screen draws and spectral support remain fixed.
    The fused harmonic and physical FMC receivers accept live attenuation
    constants. Attenuation class spectra change on the fixed frequency bins
    and class-path anchors. Calibration and supplied fixed exposure are shared,
    never recomputed from an optimization image.
    """
    result = copy.copy(engine)
    result._receive_workspace = None
    p = engine.protocol
    if fractional_bandwidth is not None:
        if p.spectrum_support != "full":
            raise ValueError("Live pulse bandwidth requires full sampled spectrum support")
        bandwidth = _scalar(fractional_bandwidth, engine, "fractional_bandwidth", upper=1.5)
        if not bool(bandwidth > 0):
            raise ValueError("fractional_bandwidth must be positive")
        result.tensor_fractional_bandwidth = bandwidth
        result.sigma = (
            p.receive_frequency_hz
            * (bandwidth / math.sqrt(p.harmonic))
            / (2 * math.sqrt(2 * math.log(2)))
        )
    if focus_depth_m is not None or transmit_span_deg is not None:
        from .transmit import FocusedBeams

        if type(engine.scheme) is not FocusedBeams:
            raise ValueError("Live focus and steering require the focused transmit scheme")
        focus_depth = (
            None
            if focus_depth_m is None
            else _scalar(focus_depth_m, engine, "focus_depth_m", upper=p.depth_m)
        )
        span = (
            None
            if transmit_span_deg is None
            else _scalar(transmit_span_deg, engine, "transmit_span_deg", upper=p.sector_angle_deg)
        )
        if span is not None and (p.transmits < 2 or not bool(span > 0)):
            raise ValueError("Live focused steering requires more than one beam and positive span")
        result.scheme = FocusedBeams(
            p,
            result.element_x,
            result.device,
            focus_depth_m=focus_depth,
            transmit_span_deg=span,
        )
        result._beamformer_plan = []
        result._live_beamformer_geometry = bool(
            (focus_depth is not None and focus_depth.requires_grad)
            or (span is not None and span.requires_grad)
        )
    if elevation_focus_m is not None or elevation_waist_m is not None:
        from .elevation import create_profile

        if p.elevation_profile == "uniform":
            raise ValueError("Elevation controls require a nonuniform scanner profile")
        focus = (
            None
            if elevation_focus_m is None
            else _scalar(elevation_focus_m, engine, "elevation_focus_m")
        )
        waist = (
            None
            if elevation_waist_m is None
            else _scalar(elevation_waist_m, engine, "elevation_waist_m")
        )
        if waist is not None and not bool(waist > 0):
            raise ValueError("elevation_waist_m must be positive")
        if p.elevation_profile == "gaussian_matrix" and focus is not None and not bool(focus > 0):
            raise ValueError("Matrix transmit elevation focus must be positive")
        result.elevation = create_profile(p, focus_m=focus, waist_m=waist)
        result.receive_elevation = (
            result.elevation
            if p.harmonic == 1
            else create_profile(p, p.harmonic, focus_m=focus, waist_m=waist)
        )
    if receive_f_number is not None:
        from .beamform import create_beamformer
        from .elevation import MatrixReceiveElevation

        if (
            not p.receive_dynamic_aperture
            or p.beamformer != "delay_and_sum"
            or engine._beamformer_factory is not create_beamformer
        ):
            raise ValueError("A live f-number requires dynamic delay-and-sum receive aperture")
        f_number = _scalar(receive_f_number, engine, "receive_f_number")
        if not bool(f_number > 0):
            raise ValueError("receive_f_number must be positive")
        result.tensor_receive_f_number = f_number
        result._beamformer_plan = []
        result._live_beamformer_geometry = bool(
            getattr(result, "_live_beamformer_geometry", False) or f_number.requires_grad
        )
        if isinstance(result.receive_elevation, MatrixReceiveElevation):
            result.receive_elevation = copy.copy(result.receive_elevation)
            result.receive_elevation.f_number = f_number
    if myocardial_power is not None:
        value = _scalar(myocardial_power, engine, "myocardial_power")
        result.tensor_myocardial_power = value
        result.myocardial_transfer = myocardial_transfer(engine, value)
    live_attenuation = attenuation_db_cm_mhz is not None or attenuation_power is not None
    if live_attenuation:
        value = _scalar(
            p.attenuation_db_cm_mhz if attenuation_db_cm_mhz is None else attenuation_db_cm_mhz,
            engine,
            "attenuation_db_cm_mhz",
        ).double()
        power = _scalar(
            p.attenuation_power if attenuation_power is None else attenuation_power,
            engine,
            "attenuation_power",
        ).double()
        if not bool(power > 0):
            raise ValueError("attenuation_power must be positive")
        coefficient = math.log(10) / 20 * 100
        alpha0 = coefficient * value * (p.center_frequency_hz / 1e6) ** power
        alpha = coefficient * value * (p.receive_frequency_hz / 1e6) ** power
        result.alpha_fundamental_np_m = alpha0
        result.alpha_np_m = alpha
        result.alpha_slope_np_m_hz = power * alpha / p.receive_frequency_hz
        result.harmonic_excess_np_m = 0.0 if p.harmonic == 1 else alpha - p.harmonic * alpha0
        result.tensor_reference_attenuation = torch.stack((alpha0, alpha))

    if fractional_bandwidth is not None or live_attenuation:
        alpha = torch.as_tensor(result.alpha_np_m, dtype=torch.float64, device=engine.device)
        slope_sigma = result.alpha_slope_np_m_hz * result.sigma

        def fixed(x):
            return alpha.new_tensor(x)

        result.tensor_harmonic_attenuation = torch.stack((alpha, slope_sigma)).float()
        result.tensor_fmc_constants = torch.stack(
            [
                fixed(p.speed_of_sound_m_s),
                fixed(p.receive_frequency_hz * p.element_width_m / p.speed_of_sound_m_s),
                alpha.double(),
                slope_sigma.double(),
                fixed(engine.max_path_m),
                fixed(2 * math.pi * p.center_frequency_hz / p.speed_of_sound_m_s),
            ]
        )
        result.deposit = "torch"
    if (
        fractional_bandwidth is not None or live_attenuation
    ) and engine.attenuation_model == "power_law":
        result.max_downshift_hz = result.alpha_slope_np_m_hz * result.sigma**2 * engine.max_path_m
        result.class_shift_hz = (
            -torch.linspace(0, 1, engine.classes, device=engine.device, dtype=torch.float64)
            * result.max_downshift_hz
        )
    if receiver_rolloff_hz is not None or live_attenuation or fractional_bandwidth is not None:
        value = _scalar(
            p.receive_low_frequency_rolloff_hz
            if receiver_rolloff_hz is None
            else receiver_rolloff_hz,
            engine,
            "receiver_rolloff_hz",
        )
        sigma = result.sigma
        df = p.sampling_rate_hz / engine.samples
        frequency = torch.arange(engine.first_bin, engine.last_bin + 1, device=engine.device) * df
        pulse = (torch.exp(-0.5 * ((frequency - p.receive_frequency_hz) / sigma).square()) * 2).to(
            torch.complex64
        )
        if p.spectrum_support == "full":
            pulse[[0, -1]] *= 0.5
        result.pulse = pulse * receiver_response(frequency, value)
        if engine.attenuation_model == "power_law":
            frequency = (
                torch.arange(engine.power_first_bin, engine.last_bin + 1, device=engine.device) * df
            )
            pulse = (
                torch.exp(
                    -0.5
                    * (
                        (frequency[None] - p.receive_frequency_hz - result.class_shift_hz[:, None])
                        / sigma
                    ).square()
                )
                * 2
            ).to(torch.complex64)
            if p.spectrum_support == "full":
                pulse[:, [0, -1]] *= 0.5
            result.class_pulse = pulse * receiver_response(frequency, value)
    if any(
        x is not None
        for x in (aberration_rms_s, aberration_correlation_m, aberration_screen_depth_m)
    ):
        rms = _scalar(
            p.aberration.delay_rms_s if aberration_rms_s is None else aberration_rms_s,
            engine,
            "aberration_rms_s",
            upper=0.5e-6,
        )
        correlation = depth = None
        if aberration_correlation_m is not None:
            correlation = _scalar(aberration_correlation_m, engine, "aberration_correlation_m")
            if not bool(correlation > 0):
                raise ValueError("aberration_correlation_m must be positive")
        if aberration_screen_depth_m is not None:
            depth = _scalar(aberration_screen_depth_m, engine, "aberration_screen_depth_m")
            if not bool((depth > 0) & (depth < p.near_m)):
                raise ValueError(
                    "Aberration screen depth must be positive and before the near range"
                )
        reference = engine.delay_screen or DelayScreen(p.aberration, engine.device)
        result.delay_screen = TensorDelayScreen(reference, rms, correlation, depth)
        # Fused scalar receive treats stochastic screen parameters as constants.
        # The explicit tensor path retains the established CUDA Torch reference.
        result.deposit = "torch"
    if any(
        x is not None
        for x in (reverberation_strength, reverberation_decay, reverberation_harmonic_ratio)
    ):
        reverb = TensorReverberation(**vars(p.reverberation))
        for name, value in (
            ("strength", reverberation_strength),
            ("decay", reverberation_decay),
            ("harmonic_ratio", reverberation_harmonic_ratio),
        ):
            if value is not None:
                object.__setattr__(reverb, name, _scalar(value, engine, name, upper=1))
        # Keep even a scalar zero strength active when another echo parameter is
        # trainable, preserving that graph without changing any zero output.
        if not isinstance(reverb.strength, torch.Tensor):
            object.__setattr__(reverb, "strength", _scalar(reverb.strength, engine, "strength"))
        result.tensor_reverberation = reverb
    return result


def prepare_engine(
    engine,
    *,
    myocardial_power=None,
    attenuation_db_cm_mhz=None,
    attenuation_power=None,
    receiver_rolloff_hz=None,
    aberration_rms_s=None,
    aberration_correlation_m=None,
    aberration_screen_depth_m=None,
    elevation_focus_m=None,
    elevation_waist_m=None,
    focus_depth_m=None,
    transmit_span_deg=None,
    receive_f_number=None,
    fractional_bandwidth=None,
    reverberation_strength=None,
    reverberation_decay=None,
    reverberation_harmonic_ratio=None,
):
    """Rebind continuous controls and prepare compact scalar spectral adjoints."""
    from .spectral_material import prepare_metadata

    arguments = dict(
        myocardial_power=myocardial_power,
        attenuation_db_cm_mhz=attenuation_db_cm_mhz,
        attenuation_power=attenuation_power,
        receiver_rolloff_hz=receiver_rolloff_hz,
        aberration_rms_s=aberration_rms_s,
        aberration_correlation_m=aberration_correlation_m,
        aberration_screen_depth_m=aberration_screen_depth_m,
        elevation_focus_m=elevation_focus_m,
        elevation_waist_m=elevation_waist_m,
        focus_depth_m=focus_depth_m,
        transmit_span_deg=transmit_span_deg,
        receive_f_number=receive_f_number,
        fractional_bandwidth=fractional_bandwidth,
        reverberation_strength=reverberation_strength,
        reverberation_decay=reverberation_decay,
        reverberation_harmonic_ratio=reverberation_harmonic_ratio,
    )
    result = _prepare_engine(engine, **arguments)
    result.__dict__.pop("_spectral_material_metadata", None)
    prepare_metadata(engine, result, arguments, _prepare_engine)
    return result
