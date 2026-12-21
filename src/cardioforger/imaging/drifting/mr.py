"""MR replay of the conditional proton-density and noise cache (``ConditionalPDCache``).

At a fixed acquisition the cached readout is linear in the receiver noise (exact, checked against
the native renderer). In the proton density it matches the native renderer for some materials
only; for the others the cause of the difference is not known.
Measured against the native renderer (proton density +30 %, one material at a time): blood,
myocardium, valve, vessel wall, pericardium, serous fluid, liver, bone cortex, gut wall, lung and
lung densities 1 and 5 agree to 1.2e-3 or better on three hearts; fat, marrow,
cerebrospinal fluid, muscle, connective tissue and lung densities 2 to 4 do not (up to 12 % of the
image maximum for fat, 4.5 % in L2). The explanation that proton density weights a mixed chemical
shift was tested and did not hold: with the chemical-shift effect switched off in the native
renderer and in the cache (the susceptibility effect was not enabled in that acquisition) the
errors stay (fat 0.10 / 0.039). The cause is unknown.
``Replay.verified_roles`` records the materials that passed. ``control_layout`` refuses the others
unless the caller names them in ``allow``.

Controls: a positive amplitude per material (a factor on the preset proton density), a positive
receiver-noise factor, and relative coil weights of the sum of squares. They are not T1, T2 or
receive-sensitivity changes. A global gain is left out: the encoder rescales every frame by its
extrema, so a gain has no effect.
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .replay import clip_features as replay_features

SOFTPLUS_ONE = math.log(math.expm1(1.0))
# network units to log-scale slope at 0 (the ultrasound replay's convention)
AMPLITUDE_SLOPE, NOISE_SLOPE, COIL_SLOPE = 0.4, 0.25, 0.2


@dataclass
class Replay:
    """The cached readout of one heart and view (tensors may sit on any device)."""

    basis: torch.Tensor  # (R, C, P, H, W) complex: k-space per unit proton density of a role
    reference: torch.Tensor  # (C, P, H, W) complex k-space at the preset
    noise_unit: torch.Tensor  # (C, P, H, W) complex noise at unit relative noise
    reference_pd: torch.Tensor  # (R,) preset proton density of each cached role
    reference_noise: float
    role_names: list
    fov_m: tuple  # (rows, columns) field of view
    flip_rows: bool  # canonical posterior-down row flip applied before cropping
    meta: dict
    # materials whose proton-density replay was compared with the native renderer and passed
    # (name -> evidence); the others are an approximation, see the module docstring
    verified_roles: dict = field(default_factory=dict)

    def to(self, device):
        names = ("basis", "reference", "noise_unit", "reference_pd")
        return Replay(**{**self.__dict__, **{n: getattr(self, n).to(device) for n in names}})


def build_replay(adapter, values, *, role_names, flip_rows, fov_m, meta=None, verified_roles=None):
    """Build the cache of one heart from the prepared adapter and the preset ``values``.

    ``values`` hold ``materials.table``, ``controls`` and optional ``pulmonary``/``connected``
    blocks exactly as the physical-parameter module returns them at its preset. ``role_names``
    names the material rows; ``verified_roles`` maps the materials checked against the native
    renderer to their evidence. Returns ``(Replay, native reference cine)``.
    """
    from cardioforger.imaging.mr.cine_pd_cache import prepare_pd_cache

    cache, reference = prepare_pd_cache(
        adapter,
        values["materials"]["table"],
        controls=values["controls"],
        pulmonary_controls=values.get("pulmonary"),
        connected_vessel_controls=values.get("connected"),
    )
    roles = list(cache.roles)
    replay = Replay(
        basis=cache.basis.detach(),
        reference=cache.reference.detach(),
        noise_unit=cache.noise_unit.detach(),
        reference_pd=cache.reference_pd.detach(),
        reference_noise=float(cache.reference_noise),
        role_names=[role_names[i] for i in roles],
        fov_m=tuple(float(v) for v in fov_m),
        flip_rows=bool(flip_rows),
        meta=dict(meta or {}, roles=roles),
        verified_roles=dict(verified_roles or {}),
    )
    return replay, reference.cine.detach()


def save_replay(replay, path):
    torch.save({**replay.__dict__, "basis": replay.basis.cpu()}, path)


def load_replay(path, mmap=True):
    data = torch.load(path, map_location="cpu", mmap=mmap, weights_only=False)
    return Replay(**data)


def verified_in_all(replays):
    """Materials verified on every replay (a dict or list of ``Replay``)."""
    sets = [
        set(r.verified_roles) for r in (replays.values() if hasattr(replays, "values") else replays)
    ]
    return sorted(set.intersection(*sets)) if sets else []


def positive(p, slope):
    """Smooth positive factor equal to 1 at ``p = 0`` with log-slope ``slope`` there."""
    return F.softplus(SOFTPLUS_ONE + p * slope / (1 - math.exp(-1)))


def bounded(p, factor, slope):
    """Smooth factor in ``[1/factor, factor]``, equal to 1 at ``p = 0`` with log-slope ``slope``."""
    return factor ** torch.tanh(p * slope / math.log(factor))


class UnverifiedRole(ValueError):
    """A material whose replay was not verified against the native renderer was requested."""


def control_layout(roles, coils, verified, allow=()):
    """Controls of one generator: an amplitude per requested material, noise, coils 2..C.

    ``verified`` names the materials that passed the native comparison (``Replay.verified_roles``,
    intersected over the hearts). Any other requested material raises ``UnverifiedRole`` unless it
    is named in ``allow``: its amplitude is then an approximation of the native renderer.
    """
    refused = [n for n in roles if n not in verified and n not in allow]
    if refused:
        raise UnverifiedRole(
            f"proton-density replay of {refused} was not verified against the native renderer; "
            "name them in allow to fit them as an approximation"
        )
    return [*roles, "noise", *[f"coil{i}" for i in range(1, coils)]]


def physical(p, layout, replay, bound=None):
    """Network outputs ``p`` (len(layout),) to amplitudes (R,), noise factor, coil weights (C,).

    A cached material that is not in ``layout`` keeps its preset amplitude 1 (it is not fitted);
    a layout name that this heart does not cache is ignored. The first coil weight is 1.
    ``bound`` (a factor above 1) limits every material amplitude to ``[1/bound, bound]`` smoothly.
    """
    one = p.new_ones(())
    if bound is None:

        def amplitude(x):
            return positive(x, AMPLITUDE_SLOPE)

    else:

        def amplitude(x):
            return bounded(x, bound, AMPLITUDE_SLOPE)

    amp = torch.stack(
        [amplitude(p[layout.index(n)]) if n in layout else one for n in replay.role_names]
    )
    noise = positive(p[layout.index("noise")], NOISE_SLOPE)
    rest = p[layout.index("noise") + 1 :]
    coil = torch.cat([p.new_ones(1), positive(rest, COIL_SLOPE)])
    return amp, noise, coil


def kspace(replay, amplitude, noise, coil):
    """Multicoil k-space (C, P, H, W) at the controls; exact linear replay of the native readout."""
    delta = (amplitude - 1) * replay.reference_pd
    change = torch.einsum("r,rcphw->cphw", delta.to(replay.basis.dtype), replay.basis)
    k = replay.reference + change + (noise - 1) * replay.reference_noise * replay.noise_unit
    return k * coil[:, None, None, None].to(k.dtype)


def render(replay, amplitude, noise, coil):
    """Magnitude cine (P, H, W) at the controls: inverse FFT, root sum of squares over coils."""
    images = torch.fft.ifft2(kspace(replay, amplitude, noise, coil), norm="ortho")
    return images.abs().square().sum(0).sqrt() if len(images) > 1 else images[0].abs()


def render_zero_filled(replay, amplitude, noise, coil, factor=2):
    """Display cine on a ``factor`` times finer grid: the scanner's zero-filled reconstruction."""
    from cardioforger.imaging.mr.kspace import combined_zero_filled

    return combined_zero_filled(kspace(replay, amplitude, noise, coil), factor)


def crop(images, fov_m, rotation_deg=0.0, shift_mm=(0.0, 0.0), *, size=256, spacing_m=0.001):
    """Centered physical crop of (P, rows, cols) images at ``spacing_m``; zero outside the FOV.

    ``rotation_deg`` and ``shift_mm`` (row, column) move the crop window in the acquired plane (a
    pose variant of the feature aperture, not a new scan). At the defaults it equals the existing
    centered physical crop.
    """
    q = torch.arange(size, device=images.device, dtype=images.dtype) - (size - 1) / 2
    y, x = torch.meshgrid(q * spacing_m, q * spacing_m, indexing="ij")
    a = math.radians(float(rotation_deg))
    c, s = math.cos(a), math.sin(a)
    yr = c * y - s * x + shift_mm[0] * 1e-3
    xr = s * y + c * x + shift_mm[1] * 1e-3
    grid = torch.stack((xr * (2 / fov_m[1]), yr * (2 / fov_m[0])), -1)[None].expand(
        len(images), -1, -1, -1
    )
    return F.grid_sample(images[:, None], grid, align_corners=False)[:, 0]


def clip_features(replays, layout, embed, params, draws, frames, bound=None):
    """Clip features (n, D) of ``draws = [(heart, rotation_deg, (dy_mm, dx_mm)), ...]``.

    ``embed`` maps (F, 256, 256) images to (F, D) frame embeddings; ``frames`` selects the phases.
    """

    def render_clip(p, draw):
        heart, rotation, shift = draw
        replay = replays[heart]
        cine = render(replay, *physical(p, layout, replay, bound))
        if replay.flip_rows:
            cine = cine.flip(-2)
        return crop(cine[frames], replay.fov_m, rotation, shift)

    return replay_features(render_clip, embed, params, draws)
