"""Scene-conditioned, causal complex-IQ delayed-return approximations (lung and chest wall).

Existing echoes inside a material-gated window seed delayed, angularly dispersed returns.
Their apparent range does not imply a propagation path at that displayed pixel. ``LUNG``
gates the window on the first lung entry of each polar ray (unresolved lung multipath);
``CHEST_WALL`` is the same operator gated on the near-field chest wall up to the first
pericardium/myocardium entry, a weaker and shorter tail that approximates chest-wall
reverberation haze inside the cavities. Both are explicit priors, not full-wave solutions.
The chest-wall seed leaves out echoes of bone (cortex, marrow): a rib surface is a specular return
that the shadow behind it removes, so it must not seed a tail that the shadow does not attenuate.
No image-dependent normalization, post-log noise or independent frame redraw.
"""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

SCENE_RECEIVE_KEYS = (
    "lung_clutter_strength",
    "lung_clutter_decay_m",
    "lung_clutter_seed",
    "chest_wall_haze_strength",
    "chest_wall_haze_decay_m",
    "noise_floor_db",
    "noise_floor_post_gain_db",
)


@dataclass(frozen=True)
class Gate:
    """Window and behind gates relative to the first entry of ``anchor_roles`` on each ray:
    the window covers ``window_m`` (relative range) with a Gaussian of ``sigma_m`` around
    ``centre_m`` (``None``: flat); the tail is added only behind the entry."""

    version: str
    anchor_roles: tuple
    window_m: tuple
    centre_m: float | None
    sigma_m: float
    strength: str
    decay: str
    seed_offset: int
    angular_sigma_lines: float | None = None  # None: the 3-tap spread
    # Echoes within ``exclude_margin_m`` (along the ray) of these roles do not seed the tail.
    exclude_roles: tuple = ()
    exclude_margin_m: float = 0.002


BONE_ROLES = ("bone_cortex", "bone_effective", "bone_marrow", "marrow_water_rich", "marrow_fatty")

# Kernel spans the full remaining sector depth (v1 capped the tail 80 mm past the entry).
LUNG = Gate(
    "lung_interface_iq_tail_v2_full_depth",
    ("lung",),
    (-0.01, 0.0),
    -0.002,
    0.0025,
    "lung_clutter_strength",
    "lung_clutter_decay_m",
    0,
)
CHEST_WALL = Gate(
    "chest_wall_iq_haze_v2_no_bone_seed",
    ("pericardial_surface", "myocardium"),
    (-math.inf, 0.004),
    None,
    0.001,
    "chest_wall_haze_strength",
    "chest_wall_haze_decay_m",
    1,
    8.0,
    BONE_ROLES,
)
VERSION = LUNG.version


def scanner_receive(values):
    """Scene-dependent effects do not belong in unit-point calibration kernels."""
    return {key: value for key, value in values.items() if key not in SCENE_RECEIVE_KEYS}


def angular_spread(values, sigma_lines=None):
    """Unit-energy coherent angular filter of complex (samples, lines) values: the 3-tap
    [1, 2, 1] kernel, or a Gaussian of ``sigma_lines`` truncated at 3 sigma."""
    packed = torch.view_as_real(values).permute(2, 0, 1)[None].contiguous()
    if sigma_lines is None:
        weights = values.real.new_tensor([0.25, 0.5, 0.25])
    else:
        offsets = torch.arange(-math.ceil(3 * sigma_lines), math.ceil(3 * sigma_lines) + 1)
        weights = torch.exp(-0.5 * (offsets / sigma_lines).square()).to(values.real)
    weights = weights / weights.square().sum().sqrt()
    half = len(weights) // 2
    filtered = F.conv2d(
        F.pad(packed, (half, half, 0, 0)),
        weights[None, None, None].expand(2, 1, 1, len(weights)),
        groups=2,
    )
    return torch.view_as_complex(filtered[0].permute(1, 2, 0).contiguous())


def radial_grid(protocol, device):
    p = protocol
    return torch.linspace(p.near_m, p.depth_m, p.samples_axial, device=device, dtype=torch.float32)


def carrier(protocol, device):
    k = 2 * math.pi * protocol.receive_frequency_hz / protocol.speed_of_sound_m_s
    return torch.exp(2j * k * radial_grid(protocol, device)[:, None])


@dataclass
class LungClutter:
    window: torch.Tensor
    behind: torch.Tensor
    angular_sigma_lines: float | None
    kernel_fft: torch.Tensor
    carrier: torch.Tensor
    fft_rows: int
    metadata: dict

    def tail(self, polar, strength):
        """Added delayed-return IQ (zero without gated rays or strength)."""
        if self.metadata["gated_rays"] == 0 or (
            not isinstance(strength, torch.Tensor) and strength == 0
        ):
            if isinstance(strength, torch.Tensor):
                return torch.zeros_like(polar) * strength
            return torch.zeros_like(polar)
        if polar.shape != self.window.shape or not torch.is_complex(polar):
            raise ValueError("Lung clutter needs complex IQ on its declared polar grid")
        # A small coherent angular spread models unresolved lateral return paths.
        seed = angular_spread(polar * self.carrier.conj() * self.window, self.angular_sigma_lines)
        tail = torch.fft.ifft(torch.fft.fft(seed, n=self.fft_rows, dim=0) * self.kernel_fft, dim=0)
        return strength * tail[: len(polar)] * self.behind * self.carrier

    def __call__(self, polar, strength):
        return (
            polar + self.tail(polar, strength)
            if isinstance(strength, torch.Tensor) or strength
            else polar
        )


def build(protocol, provider, pixels, *, seed=None, gate=LUNG, decay=None):
    """Prepare compact gates from the same live material owner as attenuation."""
    if provider is None or not hasattr(provider, "part_ids") or not hasattr(provider, "role_by_id"):
        raise ValueError("Lung clutter requires canonical actual-material ownership")
    p = protocol
    ids = provider.part_ids(pixels).reshape(p.samples_axial, p.lines)
    anchor_ids = [key for key, role in provider.role_by_id.items() if role in gate.anchor_roles]
    anchor = torch.isin(ids, ids.new_tensor(anchor_ids))
    present = anchor.any(0)
    first = anchor.to(torch.int32).argmax(0)
    radial = radial_grid(p, pixels.device)
    entry = radial[first]
    delta = radial[:, None] - entry[None]
    low, high = gate.window_m
    window = (delta >= low) & (delta <= high) & present[None]
    if gate.centre_m is not None:
        window = window * torch.exp(-0.5 * ((delta - gate.centre_m) / gate.sigma_m).square())
    else:  # flat band, smooth (sigma_m) towards its deep edge
        window = window * torch.sigmoid((high - gate.sigma_m - delta) / gate.sigma_m)
    excluded = [key for key, role in provider.role_by_id.items() if role in gate.exclude_roles]
    if excluded:
        bone = torch.isin(ids, ids.new_tensor(excluded)).to(torch.float32)
        reach = max(
            1, round(gate.exclude_margin_m / ((p.depth_m - p.near_m) / (p.samples_axial - 1)))
        )
        # along each ray: the bone samples and the echo of their surface just before them
        near_bone = F.max_pool1d(F.pad(bone.T[:, None], (reach, reach)), 2 * reach + 1, stride=1)[
            :, 0
        ].T
        window = window * (near_bone == 0)
    behind = torch.sigmoid((delta - 0.0015) / 0.001) * present[None] * (delta > 0)
    spacing = (p.depth_m - p.near_m) / (p.samples_axial - 1)
    count = p.samples_axial  # every delay that can still land inside the sector
    delays = torch.arange(count, device=pixels.device, dtype=torch.float32) * spacing
    generator = torch.Generator(device=pixels.device).manual_seed(
        (p.lung_clutter_seed if seed is None else seed) + gate.seed_offset
    )
    # The first 80 mm keep the v1 draw order; later delays continue the same stream.
    v1_rows = min(count, max(2, math.ceil(0.08 / spacing) + 1))
    draw = torch.cat(
        [
            torch.randn(1, 2, rows, p.lines, device=pixels.device, generator=generator)
            for rows in (v1_rows, count - v1_rows)
        ],
        2,
    )
    # Finite bandwidth and angular correlation; this kernel is scanner-fixed.
    smooth = draw.new_tensor([0.25, 0.5, 0.25])
    smooth = smooth[:, None] * smooth[None]
    draw = F.conv2d(F.pad(draw, (1, 1, 1, 1)), smooth[None, None].expand(2, 1, 3, 3), groups=2)
    kernel = torch.view_as_complex(draw[0].permute(1, 2, 0).contiguous())
    if decay is None:
        decay = getattr(p, gate.decay)
    taper = torch.exp(-delays / decay) / (1 + delays / 0.02)
    taper = taper * (delays >= 0.0015)
    kernel = kernel * taper[:, None]
    # Fixed operator energy, never normalization by this frame's echoes.
    kernel = kernel / kernel.abs().square().sum(0, keepdim=True).sqrt().clamp_min(1e-12)
    k = 2 * math.pi * p.receive_frequency_hz / p.speed_of_sound_m_s
    kernel = kernel * torch.exp(-2j * k * delays[:, None])
    fft_rows = 1 << (p.samples_axial + count - 2).bit_length()
    metadata = dict(
        version=gate.version,
        domain="coherent IQ before envelope/log",
        strength=getattr(p, gate.strength),
        decay_m=decay,
        maximum_extra_range_m=float(delays[-1]),
        seed=p.lung_clutter_seed + gate.seed_offset,
        anchor_roles=list(gate.anchor_roles),
        exclude_roles=list(gate.exclude_roles),
        exclude_margin_m=gate.exclude_margin_m,
        window_m=[low, high],
        angular_sigma_lines=gate.angular_sigma_lines,
        gated_rays=int(present.sum()),
        rays=p.lines,
        scope=(
            "Current material gates, gated echoes, fixed causal diffuse tail and angular spread"
        ),
        approximation=(
            "Unresolved multipath prior; no alveolar/full-wave/refraction/reverberation solution"
        ),
        sequence="Fixed scanner kernel, current-geometry gates; no frame redraw",
        image_normalization=False,
    )
    return LungClutter(
        window,
        behind,
        gate.angular_sigma_lines,
        torch.fft.fft(kernel, n=fft_rows, dim=0),
        carrier(p, pixels.device),
        fft_rows,
        metadata,
    )


def apply(polar, engine, provider, controls=None):
    """Add the enabled lung and chest-wall tails, both seeded by the incoming echoes."""
    p = engine.protocol
    controls = {} if controls is None else controls
    gates = [g for g in (LUNG, CHEST_WALL) if g.strength in controls or getattr(p, g.strength)]
    if not gates:
        return polar, None
    # A provider belongs to one prepared geometry. Reuse gates for component/IQ
    # evaluations of that same state, not across moving anatomy/provider objects.
    cache = getattr(provider, "_lung_clutter_context", None)
    if not isinstance(cache, dict):
        cache = provider._lung_clutter_context = {}
    result, records = polar, {}
    for gate in gates:
        strength = controls.get(gate.strength, getattr(p, gate.strength))
        if gate.decay in controls:
            prepared = build(p, provider, engine.pixels, gate=gate, decay=controls[gate.decay])
        else:
            key = (
                p.samples_axial,
                p.lines,
                p.near_m,
                p.depth_m,
                p.receive_frequency_hz,
                p.speed_of_sound_m_s,
                getattr(p, gate.decay),
                p.lung_clutter_seed,
                str(polar.device),
            )
            cached = cache.get(gate.version)
            if cached is None or cached[0] != key:
                cache[gate.version] = cached = (key, build(p, provider, engine.pixels, gate=gate))
            prepared = cached[1]
        result = result + prepared.tail(polar, strength)
        records[gate.strength.removesuffix("_strength")] = dict(
            prepared.metadata, strength=strength
        )
    # The lung record stays the top-level metadata; the chest-wall record nests beside it.
    first = records.pop(gates[0].strength.removesuffix("_strength"))
    return result, {**first, **records}
