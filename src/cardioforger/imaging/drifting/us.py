"""Ultrasound replay of the plane renderer through the shared drifting interface.

The replay of the ultrasound fit (roles, control names and order, ``physical``,
``modify``, ``render``, ``pack``/``unpack``, the sector crop and the clip features). A cached plane
is a ``FixedView`` of the plane renderer with per-tissue responses; the generator's controls scale
the responses, the display and the posterior artifacts. Encoder and replay files are arguments.
Clip features use the mean of the raw frame embeddings (``normalize_frames=False``), as the
ultrasound fit does.
"""

import io
import math
import pickle
from dataclasses import replace

import torch
from torch.nn.functional import avg_pool2d

from .replay import clip_features

roles = [
    "myocardium",
    "lung",
    "fat",
    "muscle",
    "valve",
    "pericardial_surface",
    "connective",
    "vessel_wall",
    "liver",
]
artifact_names = ["aberration", "reverberation", "near_field", "shadow_db", "pleural_db"]
controls = [
    *roles,
    "noise_scale",
    "gain_db",
    "slope_db_cm",
    "floor_level",
    "axial",
    "lateral",
    "contrast",
    *artifact_names,
]
artifact_defaults = [1.0, 1.0, 1.0, 2.0, 16.0]


def pool(x, h, w):
    orig = x.shape
    return avg_pool2d(
        x.flatten(0, 1).unsqueeze(1), (h, w), 1, (h // 2, w // 2), count_include_pad=False
    ).reshape(orig)


def modify(signal, v):
    """Directional coherent filters at power-preserving strength; ``v`` are three controls."""
    ax, lat, strength = (v * 0.45).tanh().unbind()

    def smooth(z, h, w):
        return torch.complex(pool(z.real, h, w), pool(z.imag, h, w))

    z = signal + ax * (smooth(signal, 5, 1) - signal)
    z = z + lat * (smooth(z, 1, 7) - z)
    amp = z.abs()
    local = pool(amp, 9, 9)
    z = z * (1 + strength * (amp - local) / (amp + local).clamp_min(1e-15))

    def power(z):
        return z.abs().square().mean((-2, -1), keepdim=True).clamp_min(1e-25)

    return z * (power(signal) / power(z)).sqrt() - signal


def pack(obj):
    """Pickle ``obj`` with its tensors moved into one flat uint8 buffer: ``(bytes, flat)``."""
    buf = io.BytesIO()
    parts = []
    pos = 0

    def key(x):
        nonlocal pos
        if not isinstance(x, torch.Tensor):
            return None
        a = x.contiguous().reshape(-1).view(torch.uint8)
        descriptor = (pos, a.numel(), x.dtype, tuple(x.shape))
        parts.append(a)
        pad = (-a.numel()) % 64
        if pad:
            parts.append(a.new_zeros(pad))
        pos += a.numel() + pad
        return descriptor

    p = pickle.Pickler(buf, protocol=5)
    p.persistent_id = key
    p.dump(obj)
    return buf.getvalue(), torch.cat(parts).cpu()


def unpack(packed, device="cuda:0"):
    """Inverse of ``pack``. Replay files contain Python objects: load only trusted files."""
    buf, flat = packed
    data = flat.to(device, non_blocking=True)

    def load(desc):
        i, n, dtype, shape = desc
        return data[i : i + n].view(dtype).view(shape)

    p = pickle.Unpickler(io.BytesIO(buf))
    p.persistent_load = load
    return p.load()


def physical(p, floor):
    """Generator outputs (16 or 21) to positive amplitudes, display, filters and artifact gains."""
    if p.shape[-1] not in (16, len(controls)):
        raise ValueError("Unexpected number of scanner controls")
    # Positive amplitudes, keeping the initial control derivatives while allowing growth.
    amp = torch.nn.functional.softplus(
        math.log(math.expm1(1))
        + p[..., :10] * p.new_tensor([0.4] * 9 + [0.25]) / (1 - math.exp(-1))
    )
    display = p[..., 10:13] * p.new_tensor([3, 0.2, 0.04]) + p.new_tensor([0, 0, floor])
    values = [amp, display, (0.45 * p[..., 13:16]).tanh()]
    if p.shape[-1] == len(controls):
        # Smooth positive gains; at neutral input the derivatives are 0.2, 0.35, 0.15, 2 dB, 5 dB.
        scale = p.new_tensor([0.2, 0.35, 0.15, 1.0, 5 / 16])
        gains = torch.nn.functional.softplus(
            math.log(math.expm1(1)) + p[..., 16:] * scale / (1 - math.exp(-1))
        )
        values.append(gains * p.new_tensor(artifact_defaults))
    return torch.cat(values, dim=-1)


def render(fixed, p, *, tissue_applied=False, artifacts=None):
    """Render one ``FixedView`` at the generator outputs ``p``; returns the frames."""
    v = physical(p, fixed.settings.floor_level)
    if len(v) == len(controls):
        if artifacts is not None:
            raise ValueError("Artifact strengths already specified by network")
        if any(b.finish.interfaces is None for b in fixed.chunks):
            raise ValueError("Rebuild this replay with posterior fields")
        artifacts = dict(zip(artifact_names, v[16:], strict=True))
    blocks = []
    for b in fixed.chunks:
        noise = b.responses["noise_scale"]
        sig = b.base - noise
        for i, k in enumerate(() if tissue_applied else roles):
            sig = sig + (v[i] - 1) * b.responses[k]
        blocks.append(replace(b, base=sig + modify(sig, p[13:16]) + noise))
    return replace(fixed, chunks=blocks)(
        noise_scale=v[9],
        gain_db=v[10],
        slope_db_cm=v[11],
        floor_level=v[12],
        checkpoint_chunks=False,
        **(artifacts or {}),
    )


def resampling_weights(size, count, lo=0.0, hi=None):
    """Endpoint-aligned triangular antialias filter, matching the MAE crop convention."""
    hi = size - 1 if hi is None else hi
    if size < 2 or count < 2 or not 0 <= lo < hi <= size - 1 + 1e-6:
        raise ValueError("Crop must lie within the acquired grid")
    centres = torch.linspace(lo, min(hi, size - 1), count, dtype=torch.float64)
    scale = max((hi - lo) / (count - 1), 1.0)
    distance = (centres[:, None] - torch.arange(size, dtype=torch.float64)[None]).abs()
    weight = (1 - distance / scale).clamp_min(0)
    return (weight / weight.sum(1, keepdim=True)).float()


def sector_crop_weights(source_shape, native, target, shape):
    """Endpoint-aligned polar crop matrices ``(radial, angular)`` of a sector to ``shape``."""
    width, near, far = native
    target_width, target_near, target_far = target
    if (
        target_width > width + 1e-8
        or target_near < near - 1e-8
        or target_far > far + 1e-8
        or target_width <= 0
        or target_near >= target_far
    ):
        raise ValueError("Target expands the native field of view")
    h, w = source_shape
    radial = resampling_weights(
        h,
        shape[0],
        lo=(target_near - near) / (far - near) * (h - 1),
        hi=(target_far - near) / (far - near) * (h - 1),
    )
    angular_lo = (1 - target_width / width) * (w - 1) / 2
    angular = resampling_weights(w, shape[1], lo=angular_lo, hi=w - 1 - angular_lo)
    return radial, angular


def make_render_clip(cache, rows, device="cuda:0", crop_shape=(256, 128)):
    """``render_clip(p, draw)`` for ``draw = (plane index, (width, near, far))``.

    ``cache[i]`` is the packed ``FixedView`` of plane ``i``; ``rows[i]`` holds its ``shape`` and
    ``identity['geometry']`` (the native sector). The crop is the real data's physical crop.
    """
    last = {}

    def render_clip(p, draw):
        i, geo = draw
        if last.get("key") != (i, geo):
            a, b = sector_crop_weights(
                rows[i]["shape"][-2:], rows[i]["identity"]["geometry"], geo, crop_shape
            )
            last.update(key=(i, geo), fixed=unpack(cache[i], device=p.device), a=a, b=b)
        x = render(last["fixed"], p)
        return last["a"].to(p.device) @ x @ last["b"].to(p.device).T

    return render_clip


def features(cache, rows, embed, params, draws, device="cuda:0"):
    """Clip features (n, D) of generator outputs ``params`` for ``draws``.

    ``embed`` is the encoder's ``embedding`` on (F, 1, H, W) frames.
    """
    return clip_features(
        make_render_clip(cache, rows, device),
        lambda frames: embed(frames[:, None]),
        params,
        draws,
        normalize_frames=False,
    )
