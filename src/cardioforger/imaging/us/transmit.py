"""Transmit schemes: when each scatterer is insonified and how strongly (probe coordinates).

A scheme object (built by ``create_scheme`` from the protocol through the ``SCHEMES``
registry) provides

* ``count``: number of transmit events per frame;
* ``delays_and_apodization(tx)``: per-element firing delays (s, time zero is the first
  firing element) and aperture weights ``(E,)`` that realise the wave;
* ``path_and_gain(tx, points)``: the geometric transmit-delay model used by the RF
  simulation, the path length (m) from time zero to each point and an amplitude gain
  ``(N,)`` (the engine and the beamformer consume only this);
* ``compounding_weight(tx, points)``: optional per-point weight of the transmit in the
  coherent compounding (``None`` = 1 everywhere), used by line-by-line schemes;
* ``describe()``: declared assumptions for the metadata.

Delay models. ``diverging_wave``: spherical wave from a virtual source behind the array
(unchanged original model). ``focused``: the focal-point model, the wave front reaches a
point at ``maxd + s |p - F|`` where ``F`` is the focus, ``maxd`` the largest element-focus
distance of the active aperture (that element fires first) and ``s = -1`` before and
``+1`` beyond the focal plane perpendicular to the beam. ``plane_wave``: a plane front
traveling along ``d = (sin a, 0, cos a)``, path ``p . d - min_e(e . d)``.

Amplitude. The focused and plane-wave gains are the narrowband (center frequency) coherent
aperture field ``|sum_i a_i D_i (r0 / r_i) exp(-i k (c tau_i + r_i))| / sum_i a_i`` with
element directivity ``D_i``, exact distances ``r_i`` (Fresnel and steering included) and the
declared apodisation ``a_i``: it yields the focal width, side lobes, near-field structure
and aperture shadowing of the beam. Only the magnitude is used (the pulse carries the
carrier phase), the pulse bandwidth does not smooth the nulls, and the convention is a unit
total aperture weight, so brightness between schemes is not calibrated. No refraction,
element crosstalk or nonlinear propagation.
"""

import math

import torch

from cardioforger.imaging.us import apodization, fused

REFERENCE_DISTANCE_M = 0.05
FIELD_CHUNK = 8192


def angles(count, span_deg, device):
    """Evenly spaced angles (rad) over ``span_deg``; one transmit is straight ahead."""
    if count > 1:
        if isinstance(span_deg, torch.Tensor):
            unit = torch.linspace(-0.5, 0.5, count, device=device, dtype=torch.float64)
            return unit * span_deg.deg2rad()
        span = math.radians(span_deg)
        return torch.linspace(-span / 2, span / 2, count, device=device, dtype=torch.float64)
    return torch.zeros(1, device=device, dtype=torch.float64)


class DivergingWaves:
    """Diverging-wave transmits from virtual sources behind the array.

    Source t sits at depth ``-virtual_source_depth_m`` and lateral ``d tan(theta_t)``,
    angles spread over ``transmit_span_deg``. Time zero is the firing of the first
    element. A point p is reached after ``|p - s| - origin`` metres of path; the
    insonified region is the cone through the array edges, tapered by a raised cosine in
    its outer 20 %. Spreading is spherical about the virtual source.
    """

    name = "diverging_wave"

    def __init__(self, protocol, element_x, device, field_backend="torch"):
        del field_backend  # no aperture field: the gain is a closed-form cone taper
        count, depth = protocol.transmits, protocol.virtual_source_depth_m
        angle = angles(count, protocol.transmit_span_deg, device)
        x = depth * angle.tan()
        sources = torch.stack((x, torch.zeros_like(x), torch.full_like(x, -depth)), -1)
        elements = torch.zeros(len(element_x), 3, device=device, dtype=torch.float64)
        elements[:, 0] = element_x.double()
        distance = torch.cdist(sources, elements)
        self.sources = sources.float()
        self.origin = distance.amin(-1).float()
        self.count = count
        self.speed = protocol.speed_of_sound_m_s
        self.element_distance = distance
        self.origin64 = distance.amin(-1)
        edge = float(element_x.abs().max())
        low = torch.atan2(-edge - x, torch.full_like(x, depth))
        high = torch.atan2(edge - x, torch.full_like(x, depth))
        self.cone_centre = ((low + high) / 2).float()
        self.half_cone = ((high - low) / 2).float()

    def delays_and_apodization(self, tx):
        delay = (self.element_distance[tx] - self.origin64[tx]) / self.speed
        return delay.float(), torch.ones_like(delay).float()

    def path_and_gain(self, tx, points):
        """Transmit path length (m) from time zero and amplitude gain, for points (N, 3)."""
        delta = points - self.sources[tx]
        distance = delta.square().sum(-1).sqrt().clamp_min(1e-9)
        angle = torch.atan2(delta[:, 0], delta[:, 2]) - self.cone_centre[tx]
        edge = self.half_cone[tx]
        ratio = (angle.abs() / edge).clamp(0, 1.5)
        taper = torch.where(
            ratio < 0.8,
            torch.ones_like(ratio),
            0.5 + 0.5 * torch.cos(math.pi * ((ratio - 0.8) / 0.2).clamp(0, 1)),
        )
        gain = taper * (REFERENCE_DISTANCE_M / distance) * (points[:, 2] > 0)
        return distance - self.origin[tx], gain

    def incident_direction(self, tx, points):
        """Unit gradient of the declared TX arrival path, not aperture phase."""
        delta = points - self.sources[tx]
        return delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def compounding_weight(self, tx, points):
        return None

    def describe(self):
        return {
            "scheme": self.name,
            "delay_model": "spherical wave from a virtual source behind the array",
            "gain_model": "cone taper and spherical spreading about the virtual source",
        }


class _ApertureScheme:
    """Shared machinery of the coherent-aperture schemes (focused, plane wave)."""

    def __init__(
        self, protocol, element_x, device, field_backend="torch", *, transmit_span_deg=None
    ):
        self.device = device
        self.field_backend = field_backend
        self.count = protocol.transmits
        self.speed = c = protocol.speed_of_sound_m_s
        self.wavenumber = 2 * math.pi * protocol.center_frequency_hz / c
        self.directivity_scale = protocol.center_frequency_hz * protocol.element_width_m / c
        self.element_x = element_x.double()
        self.elements = torch.zeros(len(element_x), 3, device=device, dtype=torch.float64)
        self.elements[:, 0] = self.element_x
        span = protocol.transmit_span_deg if transmit_span_deg is None else transmit_span_deg
        self.angle = angles(self.count, span, device)
        self.window, self.tukey_alpha = protocol.transmit_apodization, protocol.transmit_tukey_alpha
        self.f_number = protocol.transmit_f_number
        self.half_array = float(self.element_x.abs().max())
        self._delay = []
        self._apod = []
        self._reference = []
        self._scale = []

    def _build(self, half_aperture, delay_of):
        for tx in range(self.count):
            xi = self.element_x.abs() / half_aperture(tx)
            apod = apodization.window(self.window, xi, self.tukey_alpha)
            if not bool((apod > 0).any()):
                raise ValueError("Transmit aperture contains no active element")
            active = apod > 0
            delay, reference = delay_of(tx, active)
            self._delay.append(delay * active)
            self._apod.append(apod)
            live_reference = isinstance(reference, torch.Tensor) and reference.requires_grad
            self._reference.append(reference if live_reference else float(reference))
            scale = apod.float().sum()
            self._scale.append(scale if scale.requires_grad else float(scale))

    def delays_and_apodization(self, tx):
        return self._delay[tx].float(), self._apod[tx].float()

    def _field_gain(self, tx, points):
        """Narrowband coherent aperture field magnitude, normalized by the total weight.

        ``field_backend="fused"`` evaluates the same float32 sum in one CUDA kernel
        (``fused.aperture_field``); ``"torch"`` is the reference below.
        """
        delay, apod = self._delay[tx].float(), self._apod[tx].float()
        if self.field_backend == "fused":
            return fused.aperture_field(
                points,
                self.element_x,
                delay,
                apod,
                wavenumber=self.wavenumber,
                speed=self.speed,
                directivity=self.directivity_scale,
                reference=REFERENCE_DISTANCE_M,
                scale=self._scale[tx],
            )
        elements = self.elements.float()
        scale = self._scale[tx]
        out = []
        for q in points.split(FIELD_CHUNK):
            delta = q[:, None, :] - elements[None]
            r = delta.square().sum(-1).clamp_min(1e-12).sqrt()
            phase = -self.wavenumber * (self.speed * delay[None] + r)
            directivity = torch.sinc(self.directivity_scale * delta[..., 0] / r)
            amplitude = apod[None] * directivity * (REFERENCE_DISTANCE_M / r)
            field = torch.polar(amplitude, phase).sum(-1)
            out.append(field.abs() / scale)
        return torch.cat(out) * (points[:, 2] > 0)

    def compounding_weight(self, tx, points):
        return None


class FocusedBeams(_ApertureScheme):
    """One steered, focused transmit per beam; beams span ``transmit_span_deg``.

    Beam ``t`` points at angle ``a_t`` from the array center and is focused at
    ``F_t = focus_depth_m (sin a_t, 0, cos a_t)`` (a range from the array center).
    The active aperture is the whole array, or the part within
    ``focus_depth_m / (2 f_number)`` of the center when ``transmit_f_number > 0``, weighted
    by the declared window. Receive lines are formed from the nearest beams: a polar line
    at angle ``phi`` takes the transmits whose beam angle is within one beam spacing, with
    linear (hat) weights that sum to 1 (the identity when beams and lines coincide, so
    ``transmits == lines`` is one transmit per line and fewer transmits interpolate the
    receive lines between beams). The weight does not depend on depth, so away from the
    focus interpolated lines blend two broad beams: a limit of the single-focus design.

    Transmit arrival (``focus_model``), with ``a`` the axial and ``l`` the lateral distance of
    a point from the focus along the beam:

    - ``virtual_source``: ``maxd + sign(a) |p - F|``, a spherical wave converging on and
      diverging from the focal point. Off the axis it jumps by ``2 l`` at the focal plane,
      which shows as rings and arcs in a band at the focal depth.
    - ``gaussian_wavefront``: ``maxd + a sqrt(1 + l^2 / (a^2 + z_R^2))``, the wavefront of a
      focused (Gaussian) beam with Rayleigh range ``z_R = pi lambda F#^2`` of the active
      aperture: planar at the focus, curvature ``a / (a^2 + z_R^2)`` near it (the paraxial
      Gaussian-beam result) and the virtual-source sphere far from it; continuous and smooth.
      The Gouy phase is not modeled.
    """

    name = "focused"

    def __init__(
        self,
        protocol,
        element_x,
        device,
        field_backend="torch",
        *,
        focus_depth_m=None,
        transmit_span_deg=None,
    ):
        super().__init__(
            protocol, element_x, device, field_backend, transmit_span_deg=transmit_span_deg
        )
        depth = protocol.focus_depth_m if focus_depth_m is None else focus_depth_m
        if not 0 < depth <= protocol.depth_m:
            raise ValueError("focused transmit needs 0 < focus_depth_m <= depth_m")
        self.focus_depth = depth
        direction = torch.stack(
            (self.angle.sin(), torch.zeros_like(self.angle), self.angle.cos()), -1
        )
        self.direction = direction
        self.focus = depth * direction  # (T, 3)
        self.spacing = 0.0
        if self.count > 1:
            span = (
                math.radians(protocol.transmit_span_deg)
                if transmit_span_deg is None
                else transmit_span_deg.deg2rad()
            )
            self.spacing = span / (self.count - 1)
        half = depth / (2 * self.f_number) if self.f_number > 0 else float("inf")
        half = min(half, self.half_array + 1e-12)
        # An odd/even array: the outermost element sits at the aperture edge; the window
        # reaches zero there for hanning, so widen by one pitch to keep it active.
        self._half = half + (protocol.pitch_m / 2 if half >= self.half_array else 0.0)

        def delay_of(tx, active):
            distance = (self.elements - self.focus[tx]).norm(dim=-1)
            maxd = distance[active].max()
            return (maxd - distance) / self.speed, maxd

        self._build(lambda tx: self._half, delay_of)
        self.focus_model = protocol.focus_model
        width = 2 * min(self._half, self.half_array + protocol.pitch_m / 2)
        wavelength = protocol.speed_of_sound_m_s / protocol.center_frequency_hz
        self.rayleigh_m = math.pi * wavelength * (depth / width) ** 2
        self.focus_f = self.focus.float()
        self.angle_f = self.angle.float()
        self.direction_f = direction.float()

    def path_and_gain(self, tx, points):
        return self.path(tx, points), self._field_gain(tx, points)

    def path(self, tx, points):
        delta = points - self.focus_f[tx]
        distance = delta.square().sum(-1).sqrt()
        if self.focus_model == "gaussian_wavefront":
            axial = (delta * self.direction_f[tx]).sum(-1)
            lateral2 = (distance.square() - axial.square()).clamp_min(0)
            curvature = lateral2 / (axial.square() + self.rayleigh_m**2)
            return self._reference[tx] + axial * (1 + curvature).sqrt()
        beyond = (delta * self.direction_f[tx]).sum(-1) >= 0
        sign = torch.where(beyond, torch.ones_like(distance), -torch.ones_like(distance))
        return self._reference[tx] + sign * distance

    def incident_direction(self, tx, points):
        """Unit gradient of the same virtual/Gaussian path used for arrival times.

        The aperture's complex local phase is not the engine's arrival model.
        At the singular virtual focus use the declared beam direction.
        """
        delta = points - self.focus_f[tx]
        axial = (delta * self.direction_f[tx]).sum(-1)
        if self.focus_model == "gaussian_wavefront":
            lateral = delta - axial[:, None] * self.direction_f[tx]
            lateral2 = lateral.square().sum(-1)
            denominator = axial.square() + self.rayleigh_m**2
            root = (1 + lateral2 / denominator).sqrt()
            gradient = (root - axial.square() * lateral2 / (root * denominator.square()))[
                :, None
            ] * self.direction_f[tx]
            gradient = gradient + (axial / (root * denominator))[:, None] * lateral
        else:
            sign = torch.where(axial >= 0, 1, -1)
            gradient = delta * sign[:, None]
            gradient = torch.where(
                delta.norm(dim=-1, keepdim=True) > 0, gradient, self.direction_f[tx]
            )
        return gradient / gradient.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def compounding_weight(self, tx, points):
        if self.count == 1:
            return torch.ones(len(points), device=points.device)
        phi = torch.atan2(points[:, 0], points[:, 2].clamp_min(1e-9))
        # Outside the beam span the nearest end beam carries the line (clamp), inside the
        # two neighboring beams share it with hat weights that sum to one.
        phi = (
            phi.clamp(self.angle_f[0], self.angle_f[-1])
            if self.angle.requires_grad
            else phi.clamp(float(self.angle[0]), float(self.angle[-1]))
        )
        return (1 - (phi - self.angle_f[tx]).abs() / self.spacing).clamp_min(0)

    def describe(self):
        return {
            "scheme": self.name,
            "delay_model": (
                "Gaussian-beam wavefront: path = maxd + a sqrt(1 + l^2 / (a^2 + z_R^2)), a/l the "
                f"axial/lateral distance from the focus, z_R = pi lambda F#^2 = "
                f"{self.rayleigh_m:.4f} m; element delays (maxd - d_i) / c"
                if self.focus_model == "gaussian_wavefront"
                else "focal-point model: path = maxd + s |p - F|, s = -1 before and +1 "
                "beyond the focal plane; element delays (maxd - d_i) / c"
            ),
            "focus_model": self.focus_model,
            "gain_model": "narrowband coherent aperture field magnitude (focal width, side "
            "lobes, element directivity), unit total aperture weight",
            "focus_depth_m": self.focus_depth,
            "transmit_f_number": self.f_number,
            "apodization": self.window,
            "beams": self.count,
            "beam_angles_deg": [math.degrees(a) for a in self.angle.tolist()],
            "line_formation": "hat-weighted interpolation between neighbouring beam angles, "
            "independent of depth",
            "limits": "single transmit focus per beam, no dynamic transmit focusing, "
            "amplitude-only field, no multiline reception",
        }


class PlaneWaves(_ApertureScheme):
    """Steered plane waves over ``transmit_span_deg`` for coherent compounding.

    Angle ``a_t`` gives direction ``d = (sin a, 0, cos a)``. Every pixel is covered by
    every transmit, weighted only by the aperture-limited field (shadow beyond the
    array edge cone) and ``compounding_weights`` of the receive block.
    """

    name = "plane_wave"

    def __init__(self, protocol, element_x, device, field_backend="torch"):
        super().__init__(protocol, element_x, device, field_backend)
        self.direction = torch.stack(
            (self.angle.sin(), torch.zeros_like(self.angle), self.angle.cos()), -1
        )

        def delay_of(tx, active):
            along = self.elements @ self.direction[tx]
            low = along[active].min()
            return (along - low) / self.speed, low

        self._build(lambda tx: self.half_array + protocol.pitch_m / 2, delay_of)
        self.direction_f = self.direction.float()

    def path_and_gain(self, tx, points):
        return self.path(tx, points), self._field_gain(tx, points)

    def path(self, tx, points):
        return points @ self.direction_f[tx] - self._reference[tx]

    def incident_direction(self, tx, points):
        """Unit gradient of the prescribed plane-wave arrival path."""
        return self.direction_f[tx].expand_as(points)

    def describe(self):
        return {
            "scheme": self.name,
            "delay_model": "plane front along (sin a, 0, cos a); path = p.d - min_e(e.d)",
            "gain_model": "narrowband coherent aperture field magnitude (shadow beyond the "
            "aperture, Fresnel structure), unit total aperture weight",
            "angles_deg": [math.degrees(a) for a in self.angle.tolist()],
            "apodization": self.window,
            "limits": "no refraction; amplitude-only field",
        }


SCHEMES = {
    "diverging_wave": DivergingWaves,
    "focused": FocusedBeams,
    "plane_wave": PlaneWaves,
}


def arrival_path(scheme, tx, points):
    """Evaluate the declared arrival geometry when aperture gain is unused."""
    if type(scheme) in (FocusedBeams, PlaneWaves) and "path_and_gain" not in vars(scheme):
        return scheme.path(tx, points)
    return scheme.path_and_gain(tx, points)[0]


def create_scheme(protocol, element_x, device, field_backend="torch"):
    """The protocol's transmit scheme; ``field_backend`` ("torch" or "fused") selects the
    execution of the aperture field of the coherent-aperture schemes (same model)."""
    try:
        factory = SCHEMES[protocol.scheme]
    except KeyError:
        raise ValueError(
            f"Unknown transmit scheme {protocol.scheme!r}; implemented: {tuple(SCHEMES)}"
        ) from None
    return factory(protocol, element_x, device, field_backend=field_backend)
