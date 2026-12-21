"""Phase-encode wrap-around of static tissue outside the field of view, folded exactly.

A Cartesian acquisition samples k-space at dk = 1/FOV along the phase axis. The signal at those
k is the Fourier transform of the whole object, so on the pixel lattice it equals the transform of
the FOV image to which the object copies at ``j * FOV`` have been added (aliasing). The readout
axis needs no fold: oversampling with an anti-alias filter removes what lies outside its FOV, which
is what the existing readout (crop) already does.

The history simulates only the scan raster (FOV plus margin). To include the object outside it
without more spin history, the static tissue of the strips ``j = -n..-1, 1..n`` is taken in its
bSSFP steady state, the exact asymptote of the same RF train for stationary spins (the startup of
the schedule exceeds many relaxation times): per grid cell the fixed point of the two-pulse cycle
of the simulator's own RF rotation and relaxation primitives, evaluated with the strip's material,
off-resonance (declared field map, chemical shift), B1 and slice profile. The cells are sampled
at the pixel lattice shifted by ``j * FOV`` with the same slab mean as the main image, weighted by
the receive sensitivities at the shifted positions, and transformed once. The result is a static
term added to every acquired readout row before noise.

Declared approximation: tissue outside the FOV is static, so moving structures there (heart parts,
great vessels, pulmonary vessels) enter as stationary tissue; the receipt lists the voxel counts
of such roles in the strips. Surface texture is not applied in the strips; the in-slab
susceptibility effect of the protocol does not extend there (the declared field map does).
"""

from dataclasses import replace
from itertools import product

import numpy as np
import torch

from .cine_spin_history import rf_rotate
from .tensor_acquisition import grid_coordinates, sample_slab
from .tensor_flow import _relax


def steady_state_echo(pd, t1_ms, t2_ms, frequency_hz, flip_deg, excitation_scale, tr_s, te_s):
    """Complex demodulated echo signal of static spins in the alternating-RF bSSFP steady state.

    Fixed point of the two-pulse cycle (+x then -x pulse, each followed by free precession and
    relaxation over TR) built from the simulator's own ``rf_rotate`` and ``_relax``; the echo is
    read at TE after the even pulse and demodulated as ``cine_spin_history.echo_signal`` does.
    All tensors share one shape; the computation is FP64 and elementwise.
    """
    shape = torch.broadcast_shapes(
        *(torch.as_tensor(v).shape for v in (t1_ms, t2_ms, frequency_hz))
    )
    dtype = torch.float64
    t1, t2, df, scale = (
        torch.as_tensor(v, dtype=dtype, device=pd.device).expand(shape).reshape(-1)
        for v in (t1_ms, t2_ms, frequency_hz, excitation_scale)
    )
    n = t1.numel()
    tr_ms, te_ms = tr_s * 1e3, te_s * 1e3

    def cycle(state):
        after = rf_rotate(state, flip_deg, scale, pulse_index=0)
        echo = _relax(after, 1.0, t1, t2, te_ms, df)
        state = _relax(after, 1.0, t1, t2, tr_ms, df)
        state = rf_rotate(state, flip_deg, scale, pulse_index=1)
        return _relax(state, 1.0, t1, t2, tr_ms, df), echo

    zero = torch.zeros((n, 3), dtype=dtype, device=pd.device)
    base, _ = cycle(zero)
    columns = []
    for axis in range(3):
        unit = zero.clone()
        unit[:, axis] = 1.0
        columns.append(cycle(unit)[0] - base)
    matrix = torch.stack(columns, dim=-1)  # (n, 3, 3), M' = matrix M + base
    start = torch.linalg.solve(torch.eye(3, dtype=dtype, device=pd.device) - matrix, base)
    echo = cycle(start)[1]
    signal = torch.complex(-echo[:, 1], echo[:, 0]) * torch.as_tensor(
        pd, dtype=dtype, device=pd.device
    ).expand(shape).reshape(-1)
    return signal.reshape(shape)


def strip_grid(grid, side, fov_phase_m, extent_m, margin_m):
    """Grid of the object beyond the phase FOV on ``side`` (+1/-1), cell-aligned with ``grid``.

    Same rotation, spacing and readout/normal extent as the scan grid; along the phase axis it
    covers ``extent_m`` beyond the FOV edge plus ``margin_m`` on both sides.
    """
    spacing = grid.spacing_m
    half = 0.5 * grid.shape[1] * spacing  # the scan grid's phase half-extent
    count = int(np.ceil((extent_m + 2 * margin_m) / spacing - 1e-9))
    low = fov_phase_m / 2 - margin_m if side > 0 else -(fov_phase_m / 2 + extent_m + margin_m)
    axis = np.asarray(grid.rotation)[:, 1]  # phase axis in world coordinates
    origin = np.asarray(grid.origin_m) + (low + half) * axis
    shape = (grid.shape[0], count, grid.shape[2])
    return replace(grid, origin_m=tuple(float(v) for v in origin), shape=shape)


def trilinear_support(coordinates, shape):
    """Mark every in-grid voxel that can contribute to align_corners=False sampling."""
    sizes = torch.tensor(shape, dtype=coordinates.dtype, device=coordinates.device)
    xyz = ((coordinates.flip(-1).reshape(-1, 3) + 1) * sizes - 1) * 0.5
    # Include both sides of a near-integral index to cover GPU rounding and FMA.
    margin = torch.finfo(xyz.dtype).eps * (2 * max(shape))
    lower = torch.floor(xyz - margin).long()
    upper = torch.ceil(xyz + margin).long()
    needed = torch.zeros(shape, dtype=torch.bool, device=coordinates.device)
    for offset in product(range(3), repeat=3):
        indices = lower + lower.new_tensor(offset)
        used = ((indices >= 0) & (indices < sizes) & (indices <= upper)).all(-1)
        needed[tuple(indices[used].unbind(-1))] = True
    return needed


def moving_roles_in_strips(adapter, raster):
    """Voxel counts of roles that move in reality (blood, myocardium, valve, vessel wall)."""
    names = {
        name: assignment.role
        for name, assignment in adapter.job.prepared.materials.assignment.parts.items()
    }
    ids = adapter.job.ids
    counts = {}
    for name, role in names.items():
        if role in ("blood", "myocardium", "valve", "vessel_wall"):
            n = int((raster.part_id == ids[name]).sum())
            if n:
                counts[role] = counts.get(role, 0) + n
    return counts


def fold_kspace(adapter, controls, *, materials, points, pixels, sensitivities_at, spec, fat=None):
    """Static k-space (C, ny, nx) of the strips that fold into the FOV, plus its record.

    ``sensitivities_at(points)`` returns complex receive sensitivities (C, ny, nx) at plane points
    (ny, nx, 3); ``pixels`` are the main plane points and ``points`` the slab sample points
    (S, ny, nx, 3) of the main acquisition. ``fat`` = (FatMultiplier, fat shift ppm) applies the
    declared multi-peak spectrum to fat cells exactly as the history source does.
    """
    from .tensor_acquisition_effects import (
        chemical_shift_hz,
        excitation_flip_deg,
        prescribed_field_hz,
    )
    from .tensor_materials import RoleLookup

    job, p = adapter.job, adapter.protocol
    c, device = controls, adapter.device
    centre, axes = c["centre_m"], c["axes"]
    fov_phase = float(c["fov_m"][0])
    frame = job.frames[int(job.used[0])]
    role_lut = torch.full((job.id_count,), -1, dtype=torch.long, device=device)
    from cardioforger.imaging import parts as mesh_parts

    role_lut[mesh_parts.BACKGROUND_ID] = adapter.role_indices[job.renderer.background_role]
    for name, assignment in job.prepared.materials.assignment.parts.items():
        role_lut[job.ids[name]] = adapter.role_indices[assignment.role]
    total = None
    record = {"strips": [], "frame_time_s": float(frame.time_s)}
    for j in spec.sides:
        shift = (j * fov_phase) * axes[1]
        grid = strip_grid(
            job.grid, j, fov_phase, spec.extent_m, adapter.protocol.cine_history.transport_margin_m
        )
        coordinates = grid_coordinates(
            points + shift,
            torch.tensor(grid.origin_m, device=device, dtype=torch.float64),
            torch.tensor(grid.spacing_m, device=device, dtype=torch.float64),
            torch.tensor(grid.shape, device=device, dtype=torch.float64),
            torch.tensor(grid.rotation, device=device, dtype=torch.float64),
        ).float()
        centres = grid.world_centres(device)
        excited = ((centres - centre) @ axes[2]).abs() <= c["thickness_m"] * 0.5
        required = trilinear_support(coordinates, grid.shape) & excited
        raster = job.prepared.cache.get(
            frame, job.parts, grid, job.raster_scene, coverage_required=required
        )
        fields = RoleLookup(role_lut[raster.part_id.long()], adapter.role_count)(materials)
        pd, t1, t2 = fields[..., 0], fields[..., 1], fields[..., 2]
        frequency = torch.zeros(grid.shape, device=device, dtype=torch.float64)
        if "prescribed" in adapter.effects:
            frequency = prescribed_field_hz(
                centres,
                centre,
                axes,
                offset_hz=c["offres_offset_hz"],
                linear_hz_per_m=c["offres_linear_hz_per_m"],
                quadratic_hz_per_m2=c["offres_quadratic_hz_per_m2"],
                field_map=c.get("field_map_hz"),
                map_origin_m=c.get("map_origin_m"),
                map_spacing_m=c.get("map_spacing_m"),
            ).double()
        if "chemical" in adapter.effects:
            frequency = frequency + chemical_shift_hz(fields[..., 3], c["field_t"]).double()
        scale = torch.ones_like(frequency)
        if "excitation" in adapter.effects:
            scale = excitation_flip_deg(
                centres,
                centre,
                axes,
                c["thickness_m"],
                1.0,
                b1_scale=c["b1_scale"],
                linear_per_m=c["b1_linear_per_m"],
                minimum=c["b1_minimum"],
                maximum=c["b1_maximum"],
                slice_profile="box" if p.excitation is None else p.excitation.slice_profile,
                b1_map_relative=c.get("b1_map_relative"),
                map_origin_m=c.get("b1_map_origin_m"),
                map_spacing_m=c.get("b1_map_spacing_m"),
            ).double()
        scale = scale * excited
        if fat is not None:
            multiplier, fat_ppm = fat
            ppm = fields[..., 3]
            ratio = multiplier(
                frequency.float() - chemical_shift_hz(ppm, c["field_t"]).float(),
                scale.float(),
            )
            pd = torch.where(ppm == fat_ppm, pd * ratio.to(pd.dtype), pd)
        signal = steady_state_echo(
            pd.double(),
            t1.double(),
            t2.double(),
            frequency,
            float(c["flip_deg"]),
            scale,
            p.tr_ms * 1e-3,
            p.te_ms * 1e-3,
        ).to(torch.complex64)
        image = sample_slab(signal, coordinates)  # (ny, nx): the main image's slab mean
        sens = sensitivities_at(pixels + shift)  # (C, ny, nx)
        if sens is None:
            sens = torch.ones((1, *image.shape), dtype=image.dtype, device=image.device)
        term = image[None] * sens
        total = term if total is None else total + term
        record["strips"].append(
            {
                "index": j,
                "shift_m": [float(v) for v in shift],
                "moving_roles_voxels": moving_roles_in_strips(adapter, raster),
                "tissue_voxels": int((pd > 0.05).sum()),
                "required_signal_voxels": int(required.sum()),
            }
        )
    kspace = torch.fft.fft2(total, norm="ortho")
    record["approximation"] = (
        "outside the FOV the tissue is static in its bSSFP steady state; moving structures there "
        "(roles listed per strip) are treated as stationary tissue; no surface texture; the "
        "in-slab susceptibility effect does not extend into the strips"
    )
    return kspace, record
