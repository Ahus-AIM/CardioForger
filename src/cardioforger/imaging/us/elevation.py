"""Elevation beam profiles: out-of-plane sensitivity of the array as a function of depth.

Probe coordinates: y is the elevation offset from the image plane, z the depth. A profile
returns the one-way amplitude sensitivity ``s(y, z)`` of a scatterer; the engine applies
``s^2`` (transmit times receive, the same lens both ways) per scatterer and per transmit.

``gaussian_lens`` (default, the original engine behavior): a paraxial Gaussian beam
focused at ``elevation_focus_m`` with waist ``elevation_waist_m`` (1/e amplitude
half-width at the focus), width ``w(z) = w0 sqrt(1 + ((z - z_f) / z_R)^2)`` with Rayleigh
range ``z_R = pi w0^2 / lambda``, amplitude ``(w0 / w(z))^(1/2) exp(-(y / w(z))^2)``
(2-D slice of the beam, so the peak falls as ``w^-1/2``). It diverges on both sides of the
focus; the focus is a fixed lens, not a dynamic elevation focus. ``elevation_focus_m = 0``
switches the lens off (``uniform``). The slice thickness (FWHM of the intensity ``s^4`` of
the two-way field) follows from the same width law, see ``slice_fwhm``.

Tissue harmonic imaging (``transmit.imaging``) receives at ``n f0``: the receive profile of the
same lens is the Gaussian beam with waist ``w0 / n`` and wavelength ``lambda / n`` (a fixed
aperture focuses ``n`` times tighter; the far-field width, set by the lens geometry, is
unchanged), and the engine applies ``s_f0^2`` (squared fundamental transmit) times ``s_nf0``.
"""

import math

import torch

PROFILES = ("gaussian_lens", "uniform", "gaussian_matrix")


def aperture_variance_fraction(apodization):
    """Second central moment / D² of a continuous full-width aperture.

    The Gaussian main lobe matches the quadratic term of the normalized
    aperture Fourier integral, not a measured cardiac-image correlation.
    """
    if apodization == "hanning":
        return 1 / 12 - 1 / (2 * math.pi**2)
    raise ValueError("Gaussian matrix elevation currently qualifies only hanning apertures")


def aperture_waist(wavelength_m, depth_m, aperture_m, apodization):
    """1/e amplitude radius from the aperture's normalized second moment."""
    factor = math.sqrt(2) * math.pi * math.sqrt(aperture_variance_fraction(apodization))
    return wavelength_m * depth_m / (factor * aperture_m)


class UniformElevation:
    name = "uniform"

    def response(self, y, z, tx=0):
        return torch.ones_like(y)

    def width(self, z):
        return torch.full_like(torch.as_tensor(z, dtype=torch.float32), float("inf"))

    def describe(self):
        return {"profile": self.name}


class GaussianElevation:
    name = "gaussian_lens"

    def __init__(self, focus_m, waist_m, wavelength_m):
        self.focus_m, self.waist_m, self.wavelength_m = focus_m, waist_m, wavelength_m
        self.rayleigh_m = math.pi * waist_m**2 / wavelength_m

    def width(self, z):
        """1/e amplitude half-width (m) of the one-way beam at depth ``z``."""
        z = torch.as_tensor(z)
        return self.waist_m * (1 + ((z - self.focus_m) / self.rayleigh_m).square()).sqrt()

    def response(self, y, z, tx=0):
        """One-way amplitude at elevation ``y`` and depth ``z`` (same shape); ``tx`` is
        accepted so a later per-transmit (steered or dynamic) profile fits the same call."""
        width = (1 + ((z - self.focus_m) / self.rayleigh_m).square()).sqrt()
        return width.rsqrt() * torch.exp(-((y / (self.waist_m * width)).square()))

    def slice_fwhm(self, z):
        """FWHM (m) of the two-way intensity ``s^4 ~ exp(-4 y^2 / w^2)`` at depth ``z``."""
        return 2 * self.width(z) * math.sqrt(math.log(2) / 4)

    def describe(self):
        return {
            "profile": self.name,
            "focus_m": self.focus_m,
            "waist_m": self.waist_m,
            "rayleigh_range_m": self.rayleigh_m,
        }


class MatrixTransmitElevation(GaussianElevation):
    """Focused Gaussian TX surrogate; its focal radius is an acquisition input."""

    name = "gaussian_matrix_transmit"


class MatrixReceiveElevation:
    """Dynamic receive focus with an expanding, finite elevation aperture.

    D(r) = min(Dmax, r/F#) when expanding aperture is enabled; otherwise
    the full aperture is used. The normalized one-way main-lobe amplitude
    is exp(-(y/w(r))²). This paraxial, continuous-aperture approximation
    has no grating lobes, element directivity or resolved matrix channels.
    """

    name = "gaussian_matrix_receive"

    def __init__(self, aperture_m, f_number, wavelength_m, apodization, dynamic):
        self.aperture_m, self.f_number = aperture_m, f_number
        self.wavelength_m, self.apodization = wavelength_m, apodization
        self.dynamic = dynamic
        aperture_variance_fraction(apodization)

    def width(self, z):
        # The positive floor provides the continuous r->0 limit for expanding
        # apertures. It does not prescribe a real sub-element near-field array.
        radius = torch.as_tensor(z).abs().clamp_min(1e-9)
        diameter = (
            (radius / self.f_number).clamp_max(self.aperture_m)
            if self.dynamic
            else torch.full_like(radius, self.aperture_m)
        )
        return aperture_waist(self.wavelength_m, radius, diameter, self.apodization)

    def response(self, y, z, tx=0):
        return torch.exp(-(y / self.width(z)).square())

    def describe(self):
        return {
            "profile": self.name,
            "maximum_aperture_m": self.aperture_m,
            "f_number": self.f_number,
            "apodization": self.apodization,
            "dynamic_aperture": self.dynamic,
            "wavelength_m": self.wavelength_m,
            "depth_coordinate": "radial distance from probe",
            "normalization": "unit on-axis receive amplitude",
            "approximation": "Gaussian main lobe matched to continuous-aperture second moment",
        }


def create_profile(protocol, harmonic=1, *, focus_m=None, waist_m=None):
    """The protocol's profile at the center frequency, or at ``harmonic * f0`` (see above)."""
    wavelength = protocol.speed_of_sound_m_s / protocol.center_frequency_hz
    name = protocol.elevation_profile
    focus = protocol.elevation_focus_m if focus_m is None else focus_m
    waist = protocol.elevation_waist_m if waist_m is None else waist_m
    if name == "gaussian_matrix":
        if harmonic == 1:
            return MatrixTransmitElevation(focus, waist, wavelength)
        return MatrixReceiveElevation(
            protocol.elevation_aperture_m,
            protocol.receive_f_number,
            wavelength / harmonic,
            protocol.receive_apodization,
            protocol.receive_dynamic_aperture,
        )
    if name == "uniform" or focus <= 0:
        return UniformElevation()
    if name == "gaussian_lens":
        return GaussianElevation(focus, waist / harmonic, wavelength / harmonic)
    raise ValueError(f"Unknown elevation profile {name!r}; implemented: {PROFILES}")
