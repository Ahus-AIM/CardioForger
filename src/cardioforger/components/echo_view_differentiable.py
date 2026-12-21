"""Differentiable repeated B-mode renders of one prepared plane cine.

Use prepare() once per immutable anatomy, pose and random draw. The coherent
response to a change of diffuse RMS is linear up to detection. Cache only the
selected responses and replay the nonlinear pipeline under autograd. See
docs/echo-view-differentiable.md for units, scope and examples.
"""

from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from cardioforger.components import echo_view_bmode as bm
from cardioforger.components.echo_view_bmode import Polar
from cardioforger.components.echo_view_us_layers import probe_of


def _responses(renderer, view, frames, tables, roles):
    """Form the base, receiver noise and isolated tissue signals together."""
    rows = [
        (base, noise, *diffuse)
        for t in frames
        for base, _, noise, diffuse in renderer.acquisitions(view, t, tables)
    ]
    base, *signals = (
        torch.stack(column).unflatten(0, (len(frames), len(view.angles)))
        for column in zip(*rows, strict=True)
    )
    return base, dict(zip(("noise_scale", *roles), signals, strict=True))


@dataclass
class Chunk:
    base: torch.Tensor
    responses: dict
    finish: bm.FinishChunk


@dataclass
class FixedView:
    settings: SimpleNamespace
    display: list
    ctx: SimpleNamespace
    polar: Polar
    chunks: list[Chunk]

    def _render(self, block, scales, gain_db, slope_db_cm, floor_level, depth_m, artifacts):
        r, ctx = self.settings, self.ctx
        iq = block.base
        for key, value in scales.items():
            iq = iq + (value - 1) * block.responses[key]
        env = iq.abs() * r.display_gain
        grey = total = 0
        for k, (grids, weight) in enumerate(self.display):
            level = bm.display_level(
                env[:, k],
                grids,
                r.exposure_reference,
                r.gain_db,
                r.extra_gain_db + gain_db,
                r.range_db,
            )
            grey = grey + level * weight
            total = total + weight
        level = torch.where(total > 0, grey / total.clamp_min(1e-6), 0)
        level = block.finish.apply(r, level, ctx, floor_level, slope_db_cm, **artifacts)
        return self.polar(bm.display_grey(r, level, ctx), depth_m)

    def __call__(
        self,
        *,
        tissue=None,
        noise_scale=1.0,
        gain_db=0.0,
        slope_db_cm=0.0,
        floor_level=None,
        depth_m=None,
        aberration=1.0,
        reverberation=1.0,
        near_field=1.0,
        shadow_db=0.0,
        pleural_db=0.0,
        checkpoint_chunks=True,
    ):
        """Float (frames, range, beams) gray in [0, 1]. All controls are scalars.

        tissue is a mapping of prepared acoustic roles to RMS multipliers. noise_scale
        multiplies both IQ receiver draws. gain_db and slope_db_cm are additive, floor_level
        and depth_m absolute. Aberration and reverberation scale redistributed
        power, near_field interpolates the surface fill. Positive shadow_db
        darkens blocked rays and pleural_db lifts directional lung returns.
        All five strengths are scalars for the fixed anatomy and draw.
        The end depth must lie inside the acquired fan.
        """
        depth_m = self.polar.end if depth_m is None else depth_m
        if floor_level is None:
            floor_level = self.settings.floor_level
        scales = dict(tissue or {})
        if "noise_scale" in scales or not scales.keys() <= self.chunks[0].responses.keys():
            raise ValueError("tissue must use acoustic roles selected at preparation")
        scales["noise_scale"] = noise_scale
        artifacts = dict(
            aberration=aberration,
            reverberation=reverberation,
            near_field=near_field,
            shadow_db=shadow_db,
            pleural_db=pleural_db,
        )
        controls = (
            *scales.values(),
            gain_db,
            slope_db_cm,
            floor_level,
            depth_m,
            *artifacts.values(),
        )
        if any(
            v.ndim != 0 if isinstance(v, torch.Tensor) else not np.isscalar(v) for v in controls
        ):
            raise ValueError("controls must be scalar")
        if not self.polar.start < depth_m <= self.polar.end:
            raise ValueError("depth_m must be within the prepared fan")
        track = torch.is_grad_enabled() and any(
            isinstance(v, torch.Tensor) and v.requires_grad for v in controls
        )
        result = []
        for block in self.chunks:
            fn = partial(self._render, block)
            params = (scales, gain_db, slope_db_cm, floor_level, depth_m, artifacts)
            if checkpoint_chunks and track:
                result.append(
                    checkpoint(fn, *params, use_reentrant=False, preserve_rng_state=False)
                )
            else:
                result.append(fn(*params))
        return torch.cat(result)


@torch.no_grad()
def prepare(renderer, heart, name, record, maps, times_s, *, roles=("myocardium",), chunk=4):
    """Prepare an immutable view using renderer.set_acoustics(parts) and load_maps data."""
    if renderer.coupling or renderer.use_tails or renderer.blood_noise is not None:
        raise ValueError("requires standard plane coupling, tails and receiver settings")
    if any(v is None for v in (renderer.shadow_fill, renderer.near_fill, renderer.floor_level)):
        raise ValueError("requires shadow, near-field and dark-floor stages")
    if chunk < 1 or chunk > bm.FINISH_CHUNK:
        raise ValueError(f"chunk must be between 1 and {bm.FINISH_CHUNK}")
    roles = tuple(dict.fromkeys(roles))
    unknown = set(roles) - set(renderer.acoustics.role_by_id.values())
    if "noise_scale" in roles:
        raise ValueError("noise_scale is reserved for receiver noise")
    if unknown:
        raise ValueError(f"unknown acoustic roles {unknown}")
    tables = [renderer.tab.rms]
    for role in roles:
        ids = [i for i, name in renderer.acoustics.role_by_id.items() if name == role]
        table = torch.zeros_like(renderer.tab.rms)
        table[ids] = renderer.tab.rms[ids]
        tables.append(table)
        if not torch.any(table):
            raise ValueError(f"role {role!r} has zero diffuse RMS")
    tables = torch.stack(tables)
    probe = probe_of(record)
    with bm.prepare_beat(renderer, heart, name, probe, maps, times_s, record.get("variant")) as (
        view,
        state,
    ):
        ctx = state.ctx
        # Form IQ while the CPU generates the finishing noise for the beat.
        frames = range(len(times_s))
        signals = [
            _responses(renderer, view, frames[lo : lo + chunk], tables, roles)
            for lo in range(0, len(frames), chunk)
        ]
        chunks = [
            Chunk(base, responses, finish)
            for (base, responses), (_, finish) in zip(
                signals, bm.finish_chunks(renderer, state, chunk, posterior=True), strict=True
            )
        ]
        polar = Polar(maps["x_m"], maps["z_m"], float(maps["pixel_m"]), probe, ctx.device)
        # Release the cloud, scanner, PSF kernels and preparation-only resamplers.
        settings = SimpleNamespace(
            display_gain=renderer.engine.display_gain(),
            exposure_reference=renderer.p.exposure_reference,
            gain_db=renderer.p.gain_db,
            extra_gain_db=renderer.extra_gain_db,
            range_db=renderer.range_db,
            floor_level=renderer.floor_level,
            law=dict(renderer.law),
            tissue_target=renderer.tissue_target,
            speckle_filter=renderer.speckle_filter,
            dark_level=renderer.dark_level,
        )
        del ctx.grain_to_image, ctx.grain, ctx.nearest
        return FixedView(settings, view.display, ctx, polar, chunks)
