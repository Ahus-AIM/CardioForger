"""GPU single-scattering ultrasound with optional phase-screen/echo-train priors.

Port of the linear point-scatterer model validated in an earlier prototype. Probe coordinates: the array lies on
the x axis at z = 0, x is lateral, y elevation and z the depth (beam center). SI units.

Pipeline: transmit scheme (``transmit.py``: when each scatterer is insonified and how
strongly, selected by ``protocol.scheme``) -> elevation profile (``elevation.py``) ->
per-element impulse deposition (optional shared transmit/receive delay screen; cubic
fractional delays, ``scatter_add``) -> optional causal channel echo train -> Gaussian
pulse by FFT (one shifted pulse per attenuation class with the power-law model) -> analytic
RF -> receive beamformer (``beamform.py``, ``protocol.beamformer``) on the polar grid ->
coherent compounding -> envelope, TGC, fixed-exposure log compression -> scan conversion.

Tissue harmonic imaging (``protocol.imaging == "tissue_harmonic"``, default ``fundamental``)
is the first-order (quasi-linear) weak nonlinearity in the same single-scattering model: only
the second-harmonic echo is simulated (ideal filtering). Its transmit amplitude is the square
of the fundamental transmit field and elevation lens times a build-up with range,
``G(r) = (exp(D r) - 1) / D / r_ref`` with ``D = alpha(2 f0) - 2 alpha(f0)`` (``r / r_ref`` for
a linear attenuation law), so that with the engine's ``exp(-alpha(2 f0) path)`` the transmit
leg is the plane-wave quasi-linear solution ``(exp(-2 alpha(f0) r) - exp(-alpha(2 f0) r)) /
D``: linear growth near the probe, limited by the attenuation of the fundamental. Receive
(pulse center and bandwidth, element directivity, elevation lens, demodulation, beamformer)
runs at 2 f0 with the harmonic bandwidth ``fractional_bandwidth / sqrt(2)``. B/A is uniform
(a constant factor of the arbitrary display scale); see docs/imaging.md for the limits.

Transmit scheme, elevation profile and beamformer are separate objects with small
interfaces so a variant replaces one without touching the others. No method reads device
data on the host, and nothing is normalized per frame: the
exposure reference is a device scalar supplied by the caller. ``scatter_add_`` uses
floating-point atomics on CUDA, so repeated runs agree only to rounding.
"""

import math

import torch

from cardioforger.imaging.us import beamform, depth_gain, elevation, fused, transmit
from cardioforger.imaging.us.propagation import DelayScreen, reverberate
from cardioforger.imaging.us.transmit import REFERENCE_DISTANCE_M

CUBIC_OFFSETS = (-1, 0, 1, 2)
ATTENUATION_CLASSES = 8
SPECTRUM_FLOOR_DB = -45.0


def _cubic_weights(u):
    """Four-tap Lagrange interpolation at sample offsets -1, 0, 1, 2."""
    return (
        -u * (u - 1) * (u - 2) / 6,
        (u + 1) * (u - 1) * (u - 2) / 2,
        -(u + 1) * u * (u - 2) / 2,
        (u + 1) * u * (u - 1) / 6,
    )


def alpha_np_m(protocol, frequency_hz):
    """One-way pressure attenuation (Np/m) of the declared global law at ``frequency_hz``."""
    db = protocol.attenuation_db_cm_mhz
    if protocol.attenuation_power == 1.0:
        return math.log(10) / 20 * db * 100 * frequency_hz / 1e6
    return math.log(10) / 20 * db * 100 * (frequency_hz / 1e6) ** protocol.attenuation_power


def low_frequency_response(frequency_hz, rolloff_hz):
    """Real receiver amplitude response, zero at DC and unity from ``rolloff_hz``.

    This optional smooth response suppresses the nonlocal analytic tails of a
    nonzero low-frequency spectral endpoint. It is an illustrative receiver
    transfer function, not a measured transducer response. Zero is the reference.
    """
    if rolloff_hz == 0:
        return torch.ones_like(frequency_hz)
    return torch.sin((frequency_hz / rolloff_hz).clamp(0, 1) * (math.pi / 2)).square()


class USEngine:
    """Fixed acquisition geometry on one device; all inputs are device tensors."""

    def __init__(
        self,
        protocol,
        device,
        *,
        scheme=None,
        beamformer_factory=None,
        chunk=32768,
        attenuation_classes=ATTENUATION_CLASSES,
        deposit="auto",
        fused_chunk=1 << 20,
        receive_accumulation="auto",
        fmc_geometry_execution="auto",
        minimum_record_duration_s=0.0,
        defer_depth_gain=False,
        defer_beamformer=False,
    ):
        """``deposit`` selects the execution of the receive-side impulse deposition:
        ``"fused"`` (CUDA kernels in ``kernels.cu``, also for the aperture transmit field),
        ``"torch"`` (the reference Torch implementation, chunked by ``chunk`` scatterers) or
        ``"auto"`` (fused on CUDA). Both evaluate the same float32 model; atomics make
        either agree with the other, and with itself, only to rounding.

        ``receive_accumulation="auto"`` reuses owned sample bins for large chunks
        without a delay screen. ``"direct"`` keeps the original per-pair atomic
        kernel. ``"binned"`` also uses bins for small chunks when supported.
        Unsupported configurations and gradient-bearing calls retain direct accumulation.
        The fused forward has optional bounded CUDA Torch recomputation for first
        derivatives of source positions/amplitudes and tensor path/gain inputs.
        Protocol constants, screen identity and source topology remain fixed.
        """
        self.protocol = p = protocol
        self.device = torch.device(device)
        self.deposit = fused.resolve(deposit, self.device)
        if receive_accumulation not in ("auto", "direct", "binned"):
            raise ValueError("receive_accumulation must be auto, direct or binned")
        self.receive_accumulation = receive_accumulation
        if fmc_geometry_execution not in ("auto", "reference", "precompute"):
            raise ValueError("FMC geometry execution must be auto, reference or precompute")
        self.fmc_geometry_execution = fmc_geometry_execution
        self._receive_workspace = None
        self.delay_screen = (
            DelayScreen(p.aberration, self.device) if p.aberration.delay_rms_s > 0 else None
        )
        self.chunk = int(chunk)
        self.fused_chunk = int(fused_chunk)
        c, fs, f0 = p.speed_of_sound_m_s, p.sampling_rate_hz, p.center_frequency_hz
        dev = self.device
        self.element_x = (torch.arange(p.elements, device=dev) - (p.elements - 1) / 2) * p.pitch_m
        self.elements = torch.zeros(p.elements, 3, device=dev)
        self.elements[:, 0] = self.element_x
        self.scheme = scheme or transmit.create_scheme(
            p, self.element_x, dev, field_backend=self.deposit
        )
        self.elevation = elevation.create_profile(p)  # at f0 (the transmit)
        self.receive_elevation = (
            self.elevation if p.harmonic == 1 else elevation.create_profile(p, p.harmonic)
        )
        duration = (3.5 * p.depth_m + 2 * p.virtual_source_depth_m) / c + 8 / f0
        if not math.isfinite(minimum_record_duration_s) or minimum_record_duration_s < 0:
            raise ValueError("minimum_record_duration_s must be finite and nonnegative")
        self.base_samples = 2 ** math.ceil(math.log2(duration * fs))
        self.samples = 2 ** math.ceil(math.log2(max(duration, minimum_record_duration_s) * fs))
        self.record_expansion = self.samples // self.base_samples
        f_rx = p.receive_frequency_hz  # f0, or 2 f0 for tissue harmonic imaging
        sigma = f_rx * p.receive_fractional_bandwidth / (2 * math.sqrt(2 * math.log(2)))
        cutoff = sigma * math.sqrt(-2 * math.log(10 ** (SPECTRUM_FLOOR_DB / 20)))
        df = fs / self.samples
        if p.spectrum_support == "full":
            self.first_bin, self.last_bin = 0, self.samples // 2
        else:
            self.first_bin = max(1, math.ceil((f_rx - cutoff) / df))
            self.last_bin = min(self.samples // 2, math.floor((f_rx + cutoff) / df))
        if self.last_bin <= self.first_bin:
            raise ValueError("Acoustic pulse has no representable frequency bins")
        freq = torch.arange(self.first_bin, self.last_bin + 1, device=dev) * df
        self.pulse = (torch.exp(-0.5 * ((freq - f_rx) / sigma).square()) * 2).to(torch.complex64)
        if p.spectrum_support == "full":
            # Hilbert analytic spectrum: double interior positive frequencies;
            # DC and Nyquist remain single real coefficients.
            self.pulse[[0, -1]] *= 0.5
        if p.receive_low_frequency_rolloff_hz > 0:
            self.pulse *= low_frequency_response(freq, p.receive_low_frequency_rolloff_hz)
        t = torch.arange(self.samples, device=dev, dtype=torch.float64) / fs
        self.demodulator = torch.polar(
            torch.ones_like(t), -2 * math.pi * f_rx * t % (2 * math.pi)
        ).to(torch.complex64)
        radial = torch.linspace(p.near_m, p.depth_m, p.samples_axial, device=dev)
        half = math.radians(p.sector_angle_deg) / 2
        angle = torch.linspace(-half, half, p.lines, device=dev)
        rr, aa = torch.meshgrid(radial, angle, indexing="ij")
        self.polar_depth = rr
        self.pixels = torch.stack((rr * aa.sin(), torch.zeros_like(rr), rr * aa.cos()), -1).flatten(
            0, 1
        )
        self._beamformer_factory = beamformer_factory or beamform.create_beamformer
        # Probe-only copies share the plan for the same acquisition coordinates.
        self._beamformer_plan = [] if defer_beamformer else [self._build_beamformer()]
        self._setup_scan_conversion()
        # Retain the original attenuation-class spacing and every original knot.
        classes = (int(attenuation_classes) - 1) * self.record_expansion + 1
        self._setup_attenuation(sigma, df, classes)
        if p.myocardial_backscatter_power:
            frequency = torch.arange(self.samples // 2 + 1, device=dev, dtype=torch.float64)
            frequency *= fs / self.samples
            transfer = (
                (frequency / p.center_frequency_hz).pow(p.myocardial_backscatter_power / 2).float()
            )
            if not bool(torch.isfinite(transfer).all()):
                raise ValueError("Myocardial spectral power is not representable in float32")
            self.myocardial_transfer = torch.nn.functional.pad(
                transfer, (0, self.samples - len(transfer))
            )
        self._depth_gain = None
        self._depth_gain_info = {"model": "geometric"} if p.depth_gain != "phantom" else None
        self.calibration_forward = None
        if p.realism.physical_transmit:
            from cardioforger.imaging.us.realism_propagation import PropagationOperator

            self.calibration_forward = PropagationOperator(self, calibration=True)
        if not defer_depth_gain:
            self._initialize_depth_gain()

        from .readout_support import mark_generated_response

        mark_generated_response(self)

    def _build_beamformer(self):
        options = (
            {"live_geometry": True} if getattr(self, "_live_beamformer_geometry", False) else {}
        )
        if hasattr(self, "tensor_receive_f_number"):
            options["receive_f_number"] = self.tensor_receive_f_number
        return self._beamformer_factory(
            self.protocol, self.element_x, self.scheme, self.pixels, self.samples, **options
        )

    @property
    def beamformer(self):
        if not self._beamformer_plan:
            self._beamformer_plan.append(self._build_beamformer())
        return self._beamformer_plan[0]

    @beamformer.setter
    def beamformer(self, plan):
        self._beamformer_plan = [plan]

    def _initialize_depth_gain(self):
        if self._depth_gain_info is None:
            self._depth_gain, self._depth_gain_info = depth_gain.phantom_depth_gain(self)

    @property
    def depth_gain(self):
        self._initialize_depth_gain()
        return self._depth_gain

    @property
    def depth_gain_info(self):
        self._initialize_depth_gain()
        return self._depth_gain_info

    @classmethod
    def display_only(cls, protocol, device="cpu"):
        """Build only the Cartesian display grid; no RF or phantom calibration."""
        engine = cls.__new__(cls)
        engine.protocol, engine.device = protocol, torch.device(device)
        engine._setup_scan_conversion()
        return engine

    def _setup_scan_conversion(self):
        p, dev = self.protocol, self.device
        half = math.radians(p.sector_angle_deg) / 2
        # Cartesian sector for scan conversion: depth down, lateral to the right.
        width = 2 * p.depth_m * math.sin(min(half, math.pi / 2))
        nx = max(2, round(width * 1e3 * p.pixels_per_mm))
        nz = max(2, round(p.depth_m * 1e3 * p.pixels_per_mm))
        z, x = torch.meshgrid(
            torch.linspace(0, p.depth_m, nz, device=dev),
            torch.linspace(-width / 2, width / 2, nx, device=dev),
            indexing="ij",
        )
        radius, theta = (x.square() + z.square()).sqrt(), torch.atan2(x, z)
        self.cartesian_mask = (radius >= p.near_m) & (radius <= p.depth_m) & (theta.abs() <= half)
        self.scan_grid = torch.stack(
            (theta / half, 2 * (radius - p.near_m) / (p.depth_m - p.near_m) - 1), -1
        )[None]
        self.cartesian_extent_m = (
            -width / 2,
            width / 2,
            p.depth_m,
            0.0,
        )  # left, right, bottom, top

    def _setup_attenuation(self, sigma, df, classes):
        """Attenuation per path length: ``centre_frequency`` (one factor at f0, the original
        model) or ``power_law`` (declared global ``alpha(f) = alpha_1 f^y``).

        Power law: ``exp(-alpha(f) d)`` is linearized about the received center frequency
        ``f0`` (``2 f0`` for tissue harmonic imaging, where the squared fundamental on the
        transmit leg follows the same linear law exactly when y = 1),
        ``alpha(f) = alpha(f0) + alpha'(f0) (f - f0)``, ``alpha' = y alpha(f0) / f0``. On the
        Gaussian pulse spectrum (std ``sigma``) this is exact: the pulse keeps its Gaussian
        shape, its center moves to ``f0 - alpha' sigma^2 d`` (the downshift with path ``d``)
        and its amplitude is ``exp(-alpha(f0) d + (alpha' sigma d)^2 / 2)``. The downshift is
        discretized into ``classes`` evenly spaced values up to the longest path of the
        time window; each scatterer is split between the two neighboring classes with
        linear weights, each class has its own pulse and impulse array (one FFT each).
        """
        p = self.protocol
        f0 = p.receive_frequency_hz
        self.attenuation_model = p.attenuation_model
        # Neper per metre of one-way pressure loss at the received center frequency.
        self.alpha_np_m = alpha_np_m(p, f0)
        # Harmonic transmit leg: the n-th power of the fundamental decays at n alpha(f0), the
        # engine applies alpha(n f0) on the whole path; the build-up carries the difference.
        self.harmonic_excess_np_m = (
            0.0
            if p.harmonic == 1
            else self.alpha_np_m - p.harmonic * alpha_np_m(p, p.center_frequency_hz)
        )
        self.alpha_slope_np_m_hz = p.attenuation_power * self.alpha_np_m / f0
        self.classes = 1
        self.max_path_m = self.samples / p.sampling_rate_hz * p.speed_of_sound_m_s
        self.max_downshift_hz = 0.0
        if p.attenuation_model != "power_law":
            return
        if classes < 2:
            raise ValueError("attenuation_classes must be at least 2")
        self.classes = classes
        self.max_downshift_hz = self.alpha_slope_np_m_hz * sigma**2 * self.max_path_m
        shifts = -torch.linspace(0, 1, classes, device=self.device, dtype=torch.float64) * (
            self.max_downshift_hz
        )
        self.class_shift_hz = shifts
        cutoff = sigma * math.sqrt(-2 * math.log(10 ** (SPECTRUM_FLOOR_DB / 20)))
        self.power_first_bin = (
            0
            if p.spectrum_support == "full"
            else max(1, math.ceil((f0 - cutoff - self.max_downshift_hz) / df))
        )
        freq = torch.arange(self.power_first_bin, self.last_bin + 1, device=self.device) * df
        self.class_pulse = (
            torch.exp(-0.5 * ((freq[None] - f0 - shifts[:, None]) / sigma).square()) * 2
        ).to(torch.complex64)
        if p.spectrum_support == "full":
            self.class_pulse[:, [0, -1]] *= 0.5
        if p.receive_low_frequency_rolloff_hz > 0:
            self.class_pulse *= low_frequency_response(freq, p.receive_low_frequency_rolloff_hz)
        self.sigma = sigma

    def elevation_response(self, y, z):
        """One-way elevation sensitivity of the declared profile (see ``elevation.py``)."""
        return self.elevation.response(y, z)

    def elevation_coordinate(self, points):
        """Radial matrix focus or the Gaussian lens's axial depth, on the input device."""
        if self.protocol.elevation_profile == "gaussian_matrix":
            return points.norm(dim=1)
        return points[:, 2]

    def transmit_path_and_gain(self, tx, q):
        """Transmit path (m) and per-scatterer amplitude of the received band at points ``q``.

        Fundamental: the scheme's ``path_and_gain`` and the two-way elevation lens ``s^2``.
        Harmonic ``n``: the n-th power of the fundamental field and lens, the receive lens at
        ``n f0`` and the build-up ``G(|q|)`` (module docstring); same arrival path.
        """
        p = self.protocol
        path, gain = self.scheme.path_and_gain(tx, q)
        if p.harmonic != 1:
            gain = gain.pow(p.harmonic) * self.harmonic_build_up(q.square().sum(-1).sqrt())
        return path, gain, self.transmit_receive_lens(tx, q)

    def transmit_receive_lens(self, tx, q):
        """Combined finite-elevation response without evaluating aperture gain."""
        p = self.protocol
        elevation_depth = self.elevation_coordinate(q)
        lens = self.elevation.response(q[:, 1], elevation_depth, tx)
        if p.harmonic == 1:
            return lens**2
        receive = self.receive_elevation.response(q[:, 1], elevation_depth, tx)
        return lens.pow(p.harmonic) * receive

    def harmonic_build_up(self, r):
        """``G(r) = (exp(D r) - 1) / D / r_ref`` (``r / r_ref`` for D = 0), 1 at r_ref for a
        linear attenuation law; ``r`` the range from the array center (m)."""
        excess = self.harmonic_excess_np_m
        if isinstance(excess, torch.Tensor):
            u = excess * r
            small = u.abs() < 1e-4
            safe = torch.where(small, torch.ones_like(u), u)
            ratio = torch.expm1(u) / safe
            series = 1 + u / 2 + u.square() / 6 + u.pow(3) / 24
            return r / REFERENCE_DISTANCE_M * torch.where(small, series, ratio)
        if abs(excess) < 1e-9:  # linear law: D vanishes up to rounding
            return r / REFERENCE_DISTANCE_M
        return torch.expm1(excess * r) / (excess * REFERENCE_DISTANCE_M)

    def simulate_transmit(
        self, tx, positions, amplitude, *, myocardial_mask=None, pressure_boundary=None
    ):
        """Analytic RF (elements, samples) complex64 from one transmit.

        A supplied material mask selects the optional myocardial spectral law;
        ungrouped calls (including calibration) retain the flat source response.
        """
        p = self.protocol
        if positions.ndim != 2 or positions.shape[1] != 3 or amplitude.shape != positions.shape[:1]:
            raise ValueError("positions (N, 3) and one amplitude per scatterer are required")
        if positions.device != self.device or positions.dtype != torch.float32:
            raise ValueError("float32 positions on the engine device are required")
        if (
            hasattr(self, "tensor_myocardial_power") or self.protocol.myocardial_backscatter_power
        ) and myocardial_mask is not None:
            if (
                not isinstance(myocardial_mask, torch.Tensor)
                or myocardial_mask.dtype != torch.bool
                or myocardial_mask.shape != amplitude.shape
                or myocardial_mask.device != self.device
            ):
                raise ValueError("Myocardial mask must be bool (N,) on the engine device")
            if pressure_boundary is None:
                full = self.simulate_transmit(tx, positions, amplitude)
            else:
                full = self.simulate_transmit(
                    tx, positions, amplitude, pressure_boundary=pressure_boundary
                )
            if not bool(myocardial_mask.any()):
                return full
            myocardial = self.simulate_transmit(
                tx, positions[myocardial_mask], amplitude[myocardial_mask]
            )
            coloured = torch.fft.ifft(
                torch.fft.fft(myocardial, dim=-1) * self.myocardial_transfer, dim=-1
            )
            return full + (coloured - myocardial)
        power_law = self.attenuation_model == "power_law"
        if self.deposit == "fused":
            impulses = self._deposit_fused(tx, positions, amplitude)
        else:
            impulses = self._deposit_torch(tx, positions, amplitude)
        impulses = impulses.reshape(self.classes, p.elements, self.samples)
        reverb = getattr(self, "tensor_reverberation", p.reverberation)
        if isinstance(reverb.strength, torch.Tensor) or reverb.strength > 0:
            impulses = reverberate(impulses, reverb, p.sampling_rate_hz, p.harmonic)
        spectrum = torch.fft.rfft(impulses, dim=-1)
        if power_law:
            band = (
                spectrum[..., self.power_first_bin : self.last_bin + 1]
                * self.class_pulse[:, None, :]
            ).sum(0)
            first = self.power_first_bin
        else:
            band = spectrum[0, :, self.first_bin : self.last_bin + 1] * self.pulse
            first = self.first_bin
        full = torch.nn.functional.pad(band, (first, self.samples - self.last_bin - 1))
        rf = torch.fft.ifft(full, dim=-1)
        if pressure_boundary is not None:
            rf = rf + self._pressure_boundary_rf(tx, positions, pressure_boundary)
        return rf

    def _pressure_boundary_rf(self, tx, positions, sources):
        """Exact pressure-boundary receive kernel, within existing TX/ray model.

        Relative to r0/r, deposit W.u/(k_ref*r) and W.u separately, then apply
        i*f/f_ref to the latter. All propagation/pulse factors are shared; surface
        and volume analytic RF combine before receiver noise and beamforming.
        """
        p = self.protocol
        if p.realism.pressure_boundary <= 0:
            raise ValueError("Pressure sources require pressure_boundary protocol")
        sources.validate(positions)
        points = positions[sources.source_start :]
        if self.deposit == "fused":
            impulses = self._deposit_pressure_fused(tx, points, sources.coefficient_vectors)
        else:
            impulses = self._deposit_torch(
                tx,
                points,
                points.new_ones(len(points)),
                pressure_vectors=sources.coefficient_vectors,
            )
        impulses = impulses.reshape(2, self.classes, p.elements, self.samples)
        reverb = getattr(self, "tensor_reverberation", p.reverberation)
        if isinstance(reverb.strength, torch.Tensor) or reverb.strength > 0:
            impulses = reverberate(impulses, reverb, p.sampling_rate_hz, p.harmonic)
        spectrum = torch.fft.rfft(impulses, dim=-1)
        if self.attenuation_model == "power_law":
            first = self.power_first_bin
            band = (
                spectrum[..., first : self.last_bin + 1] * self.class_pulse[None, :, None, :]
            ).sum(1)
        else:
            first = self.first_bin
            band = spectrum[:, 0, :, first : self.last_bin + 1] * self.pulse
        frequency = torch.arange(first, self.last_bin + 1, device=self.device) * (
            p.sampling_rate_hz / self.samples
        )
        combined = band[0] + 1j * (frequency / p.receive_frequency_hz) * band[1]
        full = torch.nn.functional.pad(combined, (first, self.samples - self.last_bin - 1))
        return torch.fft.ifft(full, dim=-1)

    def _deposit_pressure_fused(self, tx, positions, vectors):
        """Typed two-channel execution of the same pressure source model."""
        from cardioforger.imaging.us import pressure_fused

        p = self.protocol
        impulses = torch.zeros(2 * self.classes * p.elements * self.samples, device=self.device)
        constants = (
            p.speed_of_sound_m_s,
            p.sampling_rate_hz,
            p.receive_frequency_hz * p.element_width_m / p.speed_of_sound_m_s,
            REFERENCE_DISTANCE_M,
            self.alpha_np_m,
            self.alpha_slope_np_m_hz * self.sigma if self.attenuation_model == "power_law" else 0.0,
            self.max_path_m,
            self.attenuation_model == "power_law",
        )
        k_ref = 2 * math.pi * p.receive_frequency_hz / p.speed_of_sound_m_s
        for start in range(0, len(positions), self.fused_chunk):
            q = positions[start : start + self.fused_chunk]
            path, tx_gain, lens = self.transmit_path_and_gain(tx, q)
            impulses = pressure_fused.deposit_pressure_impulses(
                impulses,
                q,
                path,
                tx_gain * lens * (q[:, 2] > 0),
                vectors[start : start + len(q)],
                self.scheme.incident_direction(tx, q),
                self.element_x,
                samples=self.samples,
                classes=self.classes,
                constants=constants,
                reference_wavenumber=k_ref,
                screen=self.delay_screen,
                transmit_delay=(
                    self.delay_screen.delay(q, self.element_x.new_zeros(1))[:, 0]
                    if self.delay_screen is not None
                    else None
                ),
            )
        return impulses

    def receive_noise(self, generator):
        """Analytic channel noise (elements, samples) complex64 of unit spectral density:
        complex white Gaussian noise on the positive frequency bins of the received band,
        shaped by the receive pulse spectrum (the band the echoes occupy; the level is set
        by the caller, ``noise.py``)."""
        p = self.protocol
        shape = (p.elements, self.last_bin - self.first_bin + 1)
        white = torch.randn(shape, dtype=torch.complex64, device=self.device, generator=generator)
        if p.spectrum_support == "full":
            # These bins are self-conjugate for real channel noise. Complex
            # randn has real variance 1/2, so sqrt(2) restores unit variance.
            white[:, [0, -1]] = (white[:, [0, -1]].real * math.sqrt(2)).to(white.dtype)
        band = torch.nn.functional.pad(
            white * self.pulse, (self.first_bin, self.samples - self.last_bin - 1)
        )
        return torch.fft.ifft(band, dim=-1)

    def _deposit_fused(self, tx, positions, amplitude):
        """Impulse arrays (classes * elements * samples) by the fused CUDA kernel.

        Per-scatterer factors (amplitude, transmit path and gain, elevation lens, z > 0;
        harmonic powers and build-up included) are evaluated here in Torch with the same
        calls as ``_deposit_torch``; the kernel does
        the per-(scatterer, element) receive model and the deposition.
        """
        from .adjoint import requested as fused_grad_requested

        p = self.protocol
        impulses = torch.zeros(self.classes * p.elements * self.samples, device=self.device)
        power_law = self.attenuation_model == "power_law"
        constants = (
            p.speed_of_sound_m_s,
            p.sampling_rate_hz,
            p.receive_frequency_hz * p.element_width_m / p.speed_of_sound_m_s,
            REFERENCE_DISTANCE_M,
            self.alpha_np_m,
            self.alpha_slope_np_m_hz * self.sigma if power_law else 0.0,
            self.max_path_m,
            int(power_law),
        )
        for start in range(0, positions.shape[0], self.fused_chunk):
            q = positions[start : start + self.fused_chunk]
            a = amplitude[start : start + self.fused_chunk]
            path, tx_gain, lens = self.transmit_path_and_gain(tx, q)
            gain = a * tx_gain * lens * (q[:, 2] > 0)
            use_bins = (
                self.receive_accumulation != "direct"
                and self._receive_workspace is not False
                and self.delay_screen is None
                and not fused_grad_requested(q, path, gain, self.element_x)
                and (len(q) >= 65536 or self.receive_accumulation == "binned")
            )
            if use_bins and self._receive_workspace is None:
                from .receive_binned import BinnedReceive

                try:
                    self._receive_workspace = BinnedReceive(
                        self.fused_chunk,
                        self.samples,
                        p.elements,
                        self.classes,
                        (p.elements - 1) / 2 * p.pitch_m,
                        p.speed_of_sound_m_s,
                        p.sampling_rate_hz,
                        self.device,
                    )
                except ValueError:
                    self._receive_workspace = False
                    use_bins = False
            if use_bins:
                inputs = (q, path, gain, self.element_x)
                # no_grad may be used with existing grad-bearing leaf tensors;
                # DLPack cannot export their requires_grad metadata.
                if any(value.requires_grad for value in inputs):
                    inputs = tuple(value.detach() for value in inputs)
                self._receive_workspace.add(impulses, *inputs, constants=constants)
                continue
            impulses = fused.deposit_impulses(
                impulses,
                q,
                path,
                gain,
                self.element_x,
                samples=self.samples,
                classes=self.classes,
                constants=constants,
                screen=self.delay_screen,
                transmit_delay=(
                    self.delay_screen.delay(q, self.element_x.new_zeros(1))[:, 0]
                    if self.delay_screen is not None
                    else None
                ),
            )
        return impulses

    def _deposit_torch(self, tx, positions, amplitude, *, pressure_vectors=None):
        """Reference Torch deposition (chunks of ``chunk`` scatterers)."""
        p = self.protocol
        fs, c, f0 = p.sampling_rate_hz, p.speed_of_sound_m_s, p.receive_frequency_hz
        power_law = self.attenuation_model == "power_law"
        size = p.elements * self.samples
        channels = 1 if pressure_vectors is None else 2
        impulses = torch.zeros(channels * self.classes * size, device=self.device)
        rows = torch.arange(p.elements, device=self.device)[:, None] * self.samples
        for start in range(0, positions.shape[0], self.chunk):
            q = positions[start : start + self.chunk]
            a = amplitude[start : start + self.chunk]
            delta = q[:, None, :] - self.elements[None]  # (n, E, 3)
            receive = delta.square().sum(-1).clamp_min(1e-12).sqrt()
            path, tx_gain, lens = self.transmit_path_and_gain(tx, q)
            total = path[:, None] + receive
            if self.delay_screen is None:
                sample = (total / c * fs).T  # (E, n)
            else:
                tx_delay = self.delay_screen.delay(q, self.element_x.new_zeros(1))
                rx_delay = self.delay_screen.delay(q, self.element_x)
                # Delay phases are sensitive to a sub-sample float32 path rounding.
                # Accumulate arrival geometry/time in float64 only for this opt-in path,
                # then use the original float32 cubic deposition and geometric loss.
                precise_delta = q.double()[:, None, :] - self.elements.double()[None]
                precise_receive = precise_delta.square().sum(-1).clamp_min(1e-12).sqrt()
                arrival = (path.double()[:, None] + precise_receive) / c
                sample = ((arrival + tx_delay.double() + rx_delay.double()) * fs).float().T
            base = sample.floor().long()
            weights = _cubic_weights(sample - base)
            directivity = torch.sinc(f0 * p.element_width_m / c * delta[..., 0] / receive).T
            if power_law:
                loss = torch.exp(
                    -self.alpha_np_m * total.T
                    + 0.5 * (self.alpha_slope_np_m_hz * self.sigma * total.T).square()
                )
            else:
                loss = torch.exp(-self.alpha_np_m * total.T)
            gain = (
                a[None]
                * tx_gain[None]
                * lens[None]
                * directivity
                * (REFERENCE_DISTANCE_M / receive.T)
                * loss
                * (q[None, :, 2] > 0)
            )
            if pressure_vectors is not None:
                vector = pressure_vectors[start : start + len(q)]
                outward = -delta / receive[:, :, None]
                projection = (outward * vector[:, None, :]).sum(-1).T
                incoming = (self.scheme.incident_direction(tx, q) * vector).sum(-1)[None]
                # Compare signs without products (small area vectors may underflow).
                visible = ((incoming > 0) & (projection < 0)) | ((incoming < 0) & (projection > 0))
                gain = gain * torch.where(visible, projection, 0)
                k_ref = 2 * math.pi * p.receive_frequency_hz / c
            if power_law:
                position = (total.T / self.max_path_m).clamp(0, 1) * (self.classes - 1)
                lower = position.floor().clamp_max(self.classes - 2)
                upper_weight = position - lower
                split = (
                    (lower, gain * (1 - upper_weight)),
                    (lower + 1, gain * upper_weight),
                )
            else:
                split = ((torch.zeros_like(gain), gain),)
            for class_index, class_gain in split:
                offset = class_index.long() * size
                for cubic, weight in zip(CUBIC_OFFSETS, weights, strict=True):
                    index = base + cubic
                    valid = (index >= 0) & (index < self.samples)
                    index = index.clamp(0, self.samples - 1) + rows + offset
                    if pressure_vectors is None:
                        impulses.scatter_add_(
                            0, index.flatten(), (class_gain * weight * valid).flatten()
                        )
                    else:
                        # class_gain already contains the class weight; the extra
                        # receive-distance factor belongs only to the near term.
                        near_class_gain = class_gain / (k_ref * receive.T)
                        impulses.scatter_add_(
                            0, index.flatten(), (near_class_gain * weight * valid).flatten()
                        )
                        impulses.scatter_add_(
                            0,
                            (index + self.classes * size).flatten(),
                            (class_gain * weight * valid).flatten(),
                        )
        return impulses

    def beamform(self, tx, analytic_rf):
        """Polar complex image (samples_axial, lines) of one transmit."""
        p = self.protocol
        iq = analytic_rf * self.demodulator
        return self.beamformer(tx, iq).reshape(p.samples_axial, p.lines)

    def envelope(self, compounded, *, tgc=True, tgc_db_per_cm=None):
        """Magnitude of the compounded polar image with depth gain and TGC.

        ``depth_gain = "geometric"``: the ``(r / 5 cm)^2`` law that undoes the two 1/r factors;
        ``"phantom"``: the gain calibrated on a uniform phantom (``depth_gain.py``). The TGC
        adds ``tgc_db_per_cm`` per centimetre of depth in both cases.
        """
        result = compounded.abs()
        if tgc:
            result = result * self.display_gain(tgc_db_per_cm)
        return result

    def display_gain(self, tgc_db_per_cm=None):
        """Amplitude gain per polar pixel that ``envelope`` applies: depth gain times TGC."""
        p = self.protocol
        r = self.polar_depth
        if self.depth_gain is None:
            gain = (r / REFERENCE_DISTANCE_M).square()
        else:
            gain = self.depth_gain[:, None]
        slope = p.tgc_db_per_cm if tgc_db_per_cm is None else tgc_db_per_cm
        return gain * 10 ** (slope * r * 100 / 20)

    def exposure_reference(self, envelope):
        """Device scalar: the configured percentile of one envelope (calibrate once)."""
        k = max(1, round(envelope.numel() * self.protocol.exposure_percentile / 100))
        return envelope.flatten().kthvalue(k).values

    def scan_convert(self, polar):
        out = torch.nn.functional.grid_sample(
            polar[None, None], self.scan_grid.to(polar.dtype), mode="bilinear", align_corners=True
        )[0, 0]
        return out * self.cartesian_mask

    def bmode(
        self, envelope, reference, *, gain_db=None, dynamic_range_db=None, coupling_strength=None
    ):
        """Scan-convert the linear envelope, then 20 log10 with a fixed reference, to [0, 1]."""
        p = self.protocol
        strength = p.coupling_strength if coupling_strength is None else coupling_strength
        if isinstance(strength, torch.Tensor) or strength:
            from .coupling import apply, power

            key = (p.near_m, p.depth_m, p.sector_angle_deg, p.coupling_seed, envelope.shape)
            cached = getattr(self, "_coupling_field", None)
            if cached is None or cached[0] != key:
                with torch.no_grad():
                    field = power(
                        self.polar_depth,
                        envelope.shape[-1],
                        p.sector_angle_deg,
                        seed=p.coupling_seed,
                    )
                self._coupling_field = cached = (key, field)
            envelope = apply(
                envelope,
                self.polar_depth,
                p.sector_angle_deg,
                reference,
                strength,
                seed=p.coupling_seed,
                field=cached[1],
            )
        amplitude = self.scan_convert(envelope)
        db = 20 * torch.log10(amplitude.clamp_min(1e-12) / reference)
        db = db + (self.protocol.gain_db if gain_db is None else gain_db)
        width = self.protocol.dynamic_range_db if dynamic_range_db is None else dynamic_range_db
        image = (1 + db / width).clamp(0, 1)
        return image * self.cartesian_mask

    def image(self, positions, amplitude, *, tgc=True):
        """Static-scatterer convenience: every transmit sees the same scatterers.

        Returns the compounded complex polar image (samples_axial, lines).
        """
        total = 0
        forward = self.simulate_transmit
        if self.calibration_forward is not None:
            forward = self.calibration_forward.simulate_transmit
        for tx in range(self.scheme.count):
            total = total + self.beamform(tx, forward(tx, positions, amplitude))
        if self.calibration_forward is not None:
            self.calibration_forward.clear()
        return total

    def describe_imaging(self):
        p = self.protocol
        if p.harmonic == 1:
            return {"mode": p.imaging, "received_frequency_hz": p.receive_frequency_hz}
        return {
            "mode": p.imaging,
            "transmit_frequency_hz": p.center_frequency_hz,
            "received_frequency_hz": p.receive_frequency_hz,
            "received_fractional_bandwidth": p.receive_fractional_bandwidth,
            "model": "first-order (quasi-linear) second harmonic in single scattering: transmit "
            "amplitude |fundamental field|^2 x elevation lens(f0)^2 x G(r); receive lens, "
            "directivity, pulse, demodulation and beamformer at 2 f0",
            "build_up": "G(r) = (exp(D r) - 1) / (D r_ref), D = alpha(2 f0) - 2 alpha(f0), "
            "r the range from the array centre, r_ref = 0.05 m (r / r_ref for a linear law)",
            "build_up_excess_np_m": self.harmonic_excess_np_m,
            "nonlinearity": "uniform B/A (constant factor of the arbitrary display scale)",
            "limits": "no shock formation or saturation, no harmonic generated on the return "
            "path, ideal band filtering (no pulse inversion, no fundamental leakage), no "
            "resolved multiple scattering; optional effective channel reverberation is separate",
        }

    def describe(self):
        """Declared acoustic model of this engine for the run metadata."""
        p = self.protocol
        return {
            "record": {
                "samples": self.samples,
                "base_samples": self.base_samples,
                "duration_s": self.samples / p.sampling_rate_hz,
                "expansion": self.record_expansion,
                "attenuation_class_spacing_preserved": True,
            },
            "transmit": self.scheme.describe(),
            "beamformer": beamform.describe(p),
            "elevation": self.elevation.describe(),
            "pulse": {
                "shape": "gaussian-modulated; Gaussian amplitude spectrum, unit peak",
                "center_frequency_hz": p.receive_frequency_hz,
                "fractional_bandwidth_minus6db": p.receive_fractional_bandwidth,
                "spectrum_sigma_hz": p.receive_frequency_hz
                * p.receive_fractional_bandwidth
                / (2 * math.sqrt(2 * math.log(2))),
                "spectrum_floor_db": (None if p.spectrum_support == "full" else SPECTRUM_FLOOR_DB),
                "spectrum_support": p.spectrum_support,
                "analytic_endpoints": (
                    "full support: interior positive weights2; DC/Nyquist weights1; "
                    "DC/Nyquist noise real with unit variance before pulse shaping"
                    if p.spectrum_support == "full"
                    else "original retained positive-bin weights and complex noise"
                ),
                "nyquist_gaussian_amplitude": math.exp(
                    -0.5
                    * (
                        (p.sampling_rate_hz / 2 - p.receive_frequency_hz)
                        / (
                            p.receive_frequency_hz
                            * p.receive_fractional_bandwidth
                            / (2 * math.sqrt(2 * math.log(2)))
                        )
                    )
                    ** 2
                ),
                "receive_low_frequency_response": {
                    "rolloff_hz": p.receive_low_frequency_rolloff_hz,
                    "amplitude": "sin²(pi f / (2 fc)) for 0 <= f < fc; 1 for f >= fc; "
                    "fc=0 retains the reference spectra",
                    "applies_to": "echo spectra and receive-noise spectra before inverse FFT",
                    "calibrated_to_hardware": False,
                },
            },
            "imaging": self.describe_imaging(),
            "depth_gain": self.depth_gain_info,
            "aberration": (
                {"enabled": False}
                if self.delay_screen is None
                else {"enabled": True, **self.delay_screen.describe()}
            ),
            "reverberation": {
                "enabled": p.reverberation.strength > 0,
                "model": "finite causal channel impulse echo train before pulse filtering",
                "strength": p.reverberation.strength,
                "delay_s_requested": p.reverberation.delay_s,
                "delay_s_effective": round(p.reverberation.delay_s * p.sampling_rate_hz)
                / p.sampling_rate_hz,
                "decay": p.reverberation.decay,
                "echoes": p.reverberation.echoes,
                "harmonic_ratio": p.reverberation.harmonic_ratio,
                "limits": "target-dependent trailing echoes; no independent chest-wall scattering "
                "or calibrated harmonic suppression; receive-window tail truncated",
            },
            "attenuation": {
                "model": self.attenuation_model,
                "db_cm_mhz_power": p.attenuation_power,
                "alpha_at_center_np_m": self.alpha_np_m,
                "classes": self.classes,
                "max_downshift_hz": self.max_downshift_hz,
                "note": "power_law linearises alpha(f) about the centre frequency on the "
                "Gaussian spectrum (exact downshift for a linear law); centre_frequency applies "
                "alpha(f0) only",
            },
        }
