"""Lagrangian blood model of ``MRRenderer``: seed, advect, bSSFP pulse train, per-readout deposit.

Particles are seeded at the start in the fluid mask of the first flow field (or the union of
all fields' masks, ``seed_domain``), advected through every loaded flow field and driven through
the bSSFP pulse train of the protocol (one pulse per TR from ``start_time_s`` over the whole
acquisition timeline). The default engine marches all particles of a chunk through time
together (each flow field is loaded once per chunk and no trajectory is stored): after every
saved flow time it applies the pulses whose positions are known, deposits the readouts, and
takes a particle census. Census blocks of the field's own fluid mask whose blood-particle count
has fallen below ``reseed_threshold`` of the seeded density (inflow through open boundaries,
fluid that a moving wall uncovers, particles lost at walls) are refilled to that density with
new particles, which start from the same ``initial_state`` rule as the seeded ones at their
first pulse; particles that leave the union mask are dropped. The particle-major reference
engine (``run(..., engine="particle")``, the original implementation: per particle chunk,
``spins.advect`` then ``spins.pulse_stream``) has no re-seeding.

For every readout the signals of the particles that are blood at that time (alive and inside
the fluid mask of the nearest saved field) are deposited onto the (ny, nx) slab plane together
with their kernel weights (``spins.deposit_into``). The blood image of a readout is

    W * (S + c0 * e) / (C + c0)

with ``S`` the deposited signal, ``C`` the deposited particle count, ``W`` the slab blood
fraction and ``e = S_voxel / W`` the voxel (Eulerian) blood signal per unit fraction of the
frame the readout's lines use, and ``c0 = PRIOR_PARTICLES``. Geometry (where blood is) therefore
comes from the frame's raster, as for every other tissue; the particles supply the
magnetisation history (inflow, flow dephasing) as a local mean, so the result does not depend on
the particle density, a wall covering a particle shows no blood, and a pixel without particles
falls back to the voxel signal. A k-space line takes the readout nearest its acquisition time;
the line interval (phase_duration / ny) is usually shorter than TR, so several lines can share
a readout (stated in the metadata).
"""

import math

import numpy as np
import torch

from cardioforger.imaging.mr import kspace as mr_kspace
from cardioforger.imaging.mr import pc as mr_pc
from cardioforger.imaging.mr import spins
from cardioforger.imaging.particles import Census

WORKING_BYTES_PER_PARTICLE = 512  # estimate of per-readout temporaries (particle-major)
MARCH_BYTES_PER_PARTICLE = 512  # estimate of the time-marching state and temporaries
PRIOR_PARTICLES = 1.0  # weight of the voxel blood signal, in particles, in each pixel's mean
COMPACT_FRACTION = 0.25  # drop particles that left the fluid once they exceed this share


def exclude_solids(job, points, frame_index, visible, *, stencil=None, query_stats=None):
    """Remove added scene solids from readout contributors; never modify fluid dynamics."""
    scene = job.prepared.scene
    if scene is None or not scene.has_solid_occupancy:
        return visible
    if query_stats is not None:
        query_stats["input_particles"] += len(points)
    if stencil is None:  # Retained full-cloud reference.
        if query_stats is not None:
            query_stats["queried_particles"] += len(points)
        return visible & ~scene.solid_occupancy(points, job.frames[frame_index])
    stencil.validate_positions(points)
    at = torch.nonzero(visible & stencil.support()).flatten()
    if query_stats is not None:
        query_stats["queried_particles"] += len(at)
    if not len(at):
        return visible
    out = visible.clone()
    out[at] = ~scene.solid_occupancy(points[at], job.frames[frame_index])
    return out


def readout_index(protocol):
    """(phases, ny) readout number of every line and the readout count.

    Readout k is the signal at start + k TR + TE; a line uses the nearest one (clamped at 0).
    """
    t = mr_kspace.line_times(protocol) - protocol.start_time_s - protocol.te_ms * 1e-3
    index = np.maximum(np.rint(t / (protocol.tr_ms * 1e-3)).astype(int), 0)
    return index, int(index.max()) + 1


class CommonFlowGrid:
    """Union of the (possibly different) cropped flow grids of a sequence, on one lattice.

    The saved solver fields are cropped around the fluid and the crop moves with the valves, so
    shape and origin may change from field to field while the spacing and the lattice stay the
    same. The common grid is the box of cell indices spanning all crops; ``fluid_mask`` is the
    union of the fields' masks embedded in it (the seeding and stopping domain; velocity is zero
    outside each field's own mask) and
    ``velocity(frame)`` embeds a field's velocity with zeros outside its crop. For identical grids
    this is the first field's grid and the arrays are passed through unchanged.
    """

    def __init__(self, frames):
        fields = [frame.flow for frame in frames]
        first = fields[0]
        self.spacing_m = first.spacing_m
        offsets = []
        for f in fields:
            if f.spacing_m != first.spacing_m:
                raise ValueError("Lagrangian blood needs all flow fields on one spacing")
            raw = (
                np.asarray(f.origin_m, dtype=float) - np.asarray(first.origin_m, dtype=float)
            ) / (first.spacing_m)
            index = np.rint(raw).astype(int)
            if np.abs(raw - index).max() > 1e-4:
                raise ValueError("Lagrangian blood needs all flow fields on one cell lattice")
            offsets.append(index)
        low = np.min(offsets, axis=0)
        high = np.max(
            [o + np.array(f.fluid_mask.shape) for o, f in zip(offsets, fields, strict=True)], axis=0
        )
        self._low, self._offsets, self.shape = low, offsets, tuple(int(x) for x in high - low)
        self.origin_m = tuple(
            float(o) + float(lo) * first.spacing_m
            for o, lo in zip(first.origin_m, low, strict=True)
        )
        self.identical = all(f.fluid_mask.shape == first.fluid_mask.shape for f in fields) and all(
            (o == 0).all() for o in offsets
        )
        self._fields = fields
        union = self._embed_mask(0, first.fluid_mask).copy()
        for k in range(1, len(fields)):
            union |= self._embed_mask(k, fields[k].fluid_mask)
        self.fluid_mask = union
        if len(fields) < 2:
            raise ValueError("Lagrangian blood needs at least two flow fields")

    def _slices(self, k, shape):
        start = self._offsets[k] - self._low
        return tuple(slice(int(a), int(a) + int(n)) for a, n in zip(start, shape, strict=True))

    def _embed_mask(self, k, mask):
        if self.identical:
            return np.asarray(mask)
        out = np.zeros(self.shape, dtype=bool)
        out[self._slices(k, mask.shape)] = mask
        return out

    def mask(self, k):
        """(nx, ny, nz) bool fluid mask of field ``k`` on the common grid."""
        return self._embed_mask(k, self._fields[k].fluid_mask)

    def velocity(self, k):
        """(3, nx, ny, nz) float32 velocity of field ``k`` on the common grid."""
        velocity = np.asarray(self._fields[k].velocity_m_s)
        if self.identical:
            return velocity
        out = np.zeros((3, *self.shape), dtype=np.float32)
        out[(slice(None), *self._slices(k, velocity.shape[1:]))] = velocity
        return out

    def describe(self):
        return {
            "shape": list(self.shape),
            "origin_m": list(self.origin_m),
            "spacing_m": self.spacing_m,
            "fields_on_identical_grid": bool(self.identical),
            "note": "union of the per-field crops on one lattice; zero velocity outside a "
            "field's own crop; seeding/stopping mask is the union of the fields' masks; a "
            "particle is blood at a time only inside that field's own mask",
        }


def run(job, spec, blood, field, engine="time", *, solid_query_support=True):
    """Blood images for every encoding and readout.

    ``engine`` "time" (time-marching, re-seeding) or "particle" (the particle-major reference,
    no re-seeding: requires ``spec.reseed_threshold == 0``). Returns
    ``(images, readout_per_line, stats)``: ``images`` complex64 (encodings, readouts, ny, nx)
    the blood signal of each readout (module docstring),
    ``readout_per_line`` int (phases, ny), ``stats`` a JSON-serializable dictionary.
    ``blood`` is ``(pd, t1_ms, t2_ms)``; ``field`` an off-resonance ``FieldModel`` or ``None``.
    """
    if engine == "time":
        return _run_time_major(job, spec, blood, field, solid_query_support=solid_query_support)
    if engine != "particle":
        raise ValueError("engine must be 'time' or 'particle'")
    if spec.reseed_threshold > 0:
        raise ValueError("the particle-major engine has no re-seeding (reseed_threshold 0)")
    protocol, plane, device, clock = job.protocol, job.plane, job.device, job.clock
    query_stats = {"input_particles": 0, "queried_particles": 0}
    frames = job.frames
    flow = CommonFlowGrid(frames)
    times = [f.flow.time_s for f in frames]
    low = tuple(o - 0.5 * flow.spacing_m for o in flow.origin_m)  # lower corner of cell 0
    mask = torch.as_tensor(np.array(flow.fluid_mask), device=device)
    # per-field fluid masks, built once on the device (1 byte per cell and field)
    masks = torch.stack(
        [torch.as_tensor(np.array(flow.mask(k)), device=device) for k in range(len(times))]
    )
    with clock.stage("lagrangian_seed"):
        positions, seed = spins.seed_particles(
            mask if spec.seed_domain == "union" else masks[0],
            low,
            flow.spacing_m,
            spec.density_per_voxel,
            spec.seed,
            device,
        )
    index, readouts = readout_index(protocol)
    encodings = 2 if protocol.pc is not None else 1
    geometry = spins.DepositGeometry(plane, protocol, device)
    ny, nx = protocol.matrix
    flat = torch.zeros((encodings, readouts, ny * nx, 2), dtype=torch.float32, device=device)
    count = torch.zeros((readouts, ny * nx), dtype=torch.float32, device=device)
    readout_times = (
        protocol.start_time_s + np.arange(readouts) * protocol.tr_ms * 1e-3 + protocol.te_ms * 1e-3
    )
    nearest = np.abs(np.asarray(times)[None, :] - readout_times[:, None]).argmin(1).tolist()
    axis = None if protocol.pc is None else mr_pc.encoding_axis(protocol.pc, plane).to(device)
    per_particle = (
        len(times) * (12 + 2 + (12 if protocol.pc is not None else 0)) + WORKING_BYTES_PER_PARTICLE
    )
    chunk = max(1, int(spec.budget_bytes) // per_particle)
    pd, t1, t2 = blood
    stopped = torch.zeros((), dtype=torch.int64, device=device)
    visible_sum = torch.zeros((), dtype=torch.float32, device=device)
    chunks = 0
    for start in range(0, seed.count, chunk):
        sl = slice(start, min(start + chunk, seed.count))
        with clock.stage("lagrangian_advect"):
            advection = spins.advect(
                positions[sl],
                flow.velocity,
                times,
                origin_m=low,
                spacing_m=flow.spacing_m,
                mask=mask,
                substeps=spec.substeps,
                return_velocity=protocol.pc is not None,
                mask_at=masks.__getitem__,
            )
            visible_sum += advection.visible.float().mean(0).sum()
            stopped += (~advection.inside[-1]).sum()
        with clock.stage("lagrangian_signal"):
            stream = spins.pulse_stream(
                advection.trajectories,
                times,
                slice(0, sl.stop - sl.start),
                plane=plane,
                slice_thickness_m=protocol.slice_thickness_m,
                tr_ms=protocol.tr_ms,
                te_ms=protocol.te_ms,
                flip_deg=protocol.flip_deg,
                readouts=readouts,
                start_time_s=protocol.start_time_s,
                pd=pd,
                t1_ms=t1,
                t2_ms=t2,
                catalysation=spec.catalysation,
                off_resonance_hz=field,
                initial=spec.initial_state,
                velocities=advection.velocities,
                readout_positions=True,
                excitation_model=job.ext.excitation,
            )
            for k, x, signal, v in stream:
                stencil = spins.prepare_deposit(x, geometry)
                seen = exclude_solids(
                    job,
                    x,
                    nearest[k],
                    advection.visible[nearest[k]],
                    stencil=stencil if solid_query_support else None,
                    query_stats=query_stats,
                )
                spins.deposit_into(
                    flat[0, k], signal, x, geometry, weight=seen, count=count[k], stencil=stencil
                )
                if encodings == 2:
                    phase = mr_pc.particle_phase(v, axis, protocol.pc.venc_m_s)
                    encoded = signal * torch.complex(torch.cos(phase), torch.sin(phase))
                    spins.deposit_into(
                        flat[1, k], encoded, x, geometry, weight=seen, stencil=stencil
                    )
        chunks += 1
        del advection
    images, fallback = blood_images(
        torch.view_as_complex(flat.contiguous()).reshape(encodings, readouts, ny, nx),
        count.reshape(readouts, ny, nx),
        readout_slots(index, job.position, readouts),
        job,
    )
    coverage = particle_coverage(
        count.reshape(readouts, ny, nx), index, readout_slots(index, job.position, readouts), job
    )
    span = (min(times), max(times))
    pulse_end = (
        protocol.start_time_s + (readouts - 1) * protocol.tr_ms * 1e-3 + protocol.te_ms * 1e-3
    )
    stats = {
        "engine": "particle-major (spins.advect, spins.pulse_stream), no re-seeding",
        "solid_query_particles": query_stats,
        "solid_query_execution": "deposition-support"
        if solid_query_support
        else "full-cloud-reference",
        "stopped_tensor": stopped,
        "visible_fraction_tensor": visible_sum / max(seed.count, 1),
        "voxel_fallback_fraction_tensor": fallback,
        "coverage_tensor": coverage,
        "image": "W (S + c0 e) / (C + c0): slab blood fraction W of the readout's frame, mean "
        "signal of the particles that are blood at that time, voxel signal e as a prior of "
        "c0 particles (see imaging.mr.lagrangian)",
        "prior_particles": PRIOR_PARTICLES,
        "particles": seed.count,
        "density_per_voxel": seed.density_per_voxel,
        "density_per_m3": seed.density_per_m3,
        "seed": seed.seed,
        "chunks": chunks,
        "chunk_particles": chunk,
        "readouts": readouts,
        "flow_times_s": list(span),
        "flow_fields": len(times),
        "flow_grid": flow.describe(),
        "timeline_s": [protocol.start_time_s, pulse_end],
        "timeline_outside_flow_data": bool(
            protocol.start_time_s < span[0] - 1e-9 or pulse_end > span[1] + 1e-9
        ),
        "max_line_readout_offset_s": float(
            np.abs(
                mr_kspace.line_times(protocol)
                - (protocol.start_time_s + index * protocol.tr_ms * 1e-3 + protocol.te_ms * 1e-3)
            ).max()
        ),
    }
    return images, index, stats


def _run_time_major(job, spec, blood, field, *, solid_query_support=True):
    """Time-marching engine of ``run`` (module docstring)."""
    protocol, plane, device, clock = job.protocol, job.plane, job.device, job.clock
    query_stats = {"input_particles": 0, "queried_particles": 0}
    frames = job.frames
    flow = CommonFlowGrid(frames)
    times = [f.flow.time_s for f in frames]
    count_t = len(times)
    low_list = tuple(o - 0.5 * flow.spacing_m for o in flow.origin_m)  # lower corner of cell 0
    low = torch.tensor(low_list, dtype=torch.float32, device=device)
    mask = torch.as_tensor(np.array(flow.fluid_mask), device=device)
    maskf = mask.float()
    size = torch.tensor(mask.shape, dtype=torch.float32, device=device) * flow.spacing_m
    masks = torch.stack(
        [torch.as_tensor(np.array(flow.mask(k)), device=device) for k in range(count_t)]
    )
    with clock.stage("lagrangian_seed"):
        seeded, seed = spins.seed_particles(
            mask if spec.seed_domain == "union" else masks[0],
            low_list,
            flow.spacing_m,
            spec.density_per_voxel,
            spec.seed,
            device,
        )
    index, readouts = readout_index(protocol)
    encodings = 2 if protocol.pc is not None else 1
    geometry = spins.DepositGeometry(plane, protocol, device)
    ny, nx = protocol.matrix
    flat = torch.zeros((encodings, readouts, ny * nx, 2), dtype=torch.float32, device=device)
    count = torch.zeros((readouts, ny * nx), dtype=torch.float32, device=device)
    readout_times = (
        protocol.start_time_s + np.arange(readouts) * protocol.tr_ms * 1e-3 + protocol.te_ms * 1e-3
    )
    nearest = np.abs(np.asarray(times)[None, :] - readout_times[:, None]).argmin(1).tolist()
    axis = None if protocol.pc is None else mr_pc.encoding_axis(protocol.pc, plane).to(device)
    catalysation = spec.catalysation
    pulses = readouts + catalysation
    times_t = torch.as_tensor(times, dtype=torch.float64, device=device)
    lo, frac = spins._timeline(
        times_t, protocol.start_time_s, protocol.tr_ms, 0.0, pulses, -catalysation
    )
    lo_r, frac_r = spins._timeline(
        times_t, protocol.start_time_s, protocol.tr_ms, protocol.te_ms, readouts, 0
    )
    lo, frac, lo_r, frac_r = lo.tolist(), frac.tolist(), lo_r.tolist(), frac_r.tolist()
    chunks = max(1, math.ceil(seed.count * MARCH_BYTES_PER_PARTICLE / int(spec.budget_bytes)))
    pd, t1, t2 = (torch.tensor(float(v), device=device) for v in blood)
    sequence = spins.BSSFPSequence(
        plane=plane,
        slice_thickness_m=protocol.slice_thickness_m,
        tr_ms=protocol.tr_ms,
        te_ms=protocol.te_ms,
        flip_deg=protocol.flip_deg,
        catalysation=catalysation,
        pd=pd,
        t1_ms=t1,
        t2_ms=t2,
        off_resonance_hz=field,
        excitation_model=job.ext.excitation,
        start_time_s=protocol.start_time_s,
        device=device,
    )
    pc = protocol.pc is not None

    def load(k):
        field_k = torch.as_tensor(np.array(flow.velocity(k)), device=device, dtype=torch.float32)
        return (field_k * maskf)[None]

    def lerp(ring, k, table_lo, table_frac, n=None):
        a, b = ring[table_lo[k]], ring[table_lo[k] + 1]
        if n is None:
            n = b.shape[0]
            if a.shape[0] != n:
                raise RuntimeError("pulse interval spans a re-seeding census")
        return a[:n] + table_frac[k] * (b[:n] - a[:n])

    totals = {"visible": 0.0, "present": 0.0, "dropped": 0, "born": 0, "final": 0}
    for chunk_index in range(chunks):
        part = slice(chunk_index * seed.count // chunks, (chunk_index + 1) * seed.count // chunks)
        census = None
        if spec.reseed_threshold > 0:
            census = Census(
                spec.density_per_voxel / chunks,
                spec.reseed_threshold,
                spec.seed + 1 + chunk_index,
                device,
            )
        pos = seeded[part].clone()
        alive = spins._in_mask(pos, mask, low, flow.spacing_m)
        ring = {0: pos}
        seen = {0: alive & spins._in_mask(pos, masks[0], low, flow.spacing_m)}
        f0 = load(0)
        speeds = {0: spins._sample(f0, pos, low, size) * alive[:, None]} if pc else None
        m, next_pulse, pending = None, 0, []  # pending: (readout, signal, particles)
        visible_sum = seen[0].float().sum()
        present_sum = float(pos.shape[0])
        born = dropped = 0
        for j in range(1, count_t):
            with clock.stage("lagrangian_advect"):
                f1 = load(j)
                dt = (times[j] - times[j - 1]) / spec.substeps
                pos, alive = spins.advance(
                    pos, alive, f0, f1, dt, spec.substeps, mask, low, size, flow.spacing_m
                )
                ring[j] = pos
                seen[j] = alive & spins._in_mask(pos, masks[j], low, flow.spacing_m)
                if pc:
                    speeds[j] = spins._sample(f1, pos, low, size) * alive[:, None]
                f0 = f1
            with clock.stage("lagrangian_signal"):
                # pulses whose position interval ends at j (all particles exist at both ends)
                while next_pulse < pulses and lo[next_pulse] + 1 <= j:
                    k = next_pulse
                    x = lerp(ring, k, lo, frac)
                    if m is None:
                        m = sequence.initial(x, k, spec.initial_state)
                    m, df = sequence.excite(m, x, k)
                    if k >= catalysation:
                        pending.append((k - catalysation, sequence.signal(m, k), x.shape[0]))
                    m = sequence.recover(m, df)
                    next_pulse += 1
                # readouts whose position interval ends by j
                while pending and lo_r[pending[0][0]] + 1 <= j:
                    r, signal, n = pending.pop(0)
                    x = lerp(ring, r, lo_r, frac_r, n)
                    stencil = spins.prepare_deposit(x, geometry)
                    blood_now = exclude_solids(
                        job,
                        x,
                        nearest[r],
                        seen[nearest[r]][:n],
                        stencil=stencil if solid_query_support else None,
                        query_stats=query_stats,
                    )
                    spins.deposit_into(
                        flat[0, r],
                        signal,
                        x,
                        geometry,
                        weight=blood_now,
                        count=count[r],
                        stencil=stencil,
                    )
                    if encodings == 2:
                        v = lerp(speeds, r, lo_r, frac_r, n)
                        phase = mr_pc.particle_phase(v, axis, protocol.pc.venc_m_s)
                        encoded = signal * torch.complex(torch.cos(phase), torch.sin(phase))
                        spins.deposit_into(
                            flat[1, r], encoded, x, geometry, weight=blood_now, stencil=stencil
                        )
            # keep only the saved times a later pulse, readout or visibility test reads
            needed = lo[next_pulse] if next_pulse < pulses else j
            for r, _, _ in pending:
                needed = min(needed, lo_r[r], nearest[r])
            for table in (ring, seen) + ((speeds,) if pc else ()):
                for key in [key for key in table if key < min(needed, j)]:
                    del table[key]
            if census is not None and j < count_t - 1:
                with clock.stage("lagrangian_census"):
                    new = census.spawn(pos, seen[j], masks[j], low, flow.spacing_m)
                    if new.shape[0]:
                        born += new.shape[0]
                        # first pulse of the newborns: the next unprocessed one (time >= t_j)
                        state = sequence.initial(new, next_pulse, spec.initial_state)
                        if m is not None:
                            m = torch.cat((m, state))
                        pos = torch.cat((pos, new))
                        alive = torch.cat((alive, torch.ones_like(new[:, 0], dtype=torch.bool)))
                        ring[j] = pos
                        seen[j] = torch.cat((seen[j], alive[-new.shape[0] :]))
                        if pc:
                            speeds[j] = torch.cat((speeds[j], spins._sample(f0, new, low, size)))
                    gone = int((~alive).sum())  # host read
                    if gone > COMPACT_FRACTION * pos.shape[0] and not pending and m is not None:
                        keep = alive.nonzero()[:, 0]
                        dropped += gone
                        pos, alive, m = pos[keep], alive[keep], m[keep]
                        ring = {j: pos}
                        seen = {j: seen[j][keep]}
                        if pc:
                            speeds = {j: speeds[j][keep]}
            visible_sum += seen[j].float().sum()
            present_sum += float(pos.shape[0])
        if next_pulse < pulses or pending:
            raise RuntimeError("time-marching engine left pulses or readouts unprocessed")
        totals["visible"] += float(visible_sum)
        totals["present"] += present_sum
        totals["dropped"] += dropped + int((~alive).sum())
        totals["born"] += born
        totals["final"] += pos.shape[0]
        del ring, seen, speeds, pos, m
    images, fallback = blood_images(
        torch.view_as_complex(flat.contiguous()).reshape(encodings, readouts, ny, nx),
        count.reshape(readouts, ny, nx),
        readout_slots(index, job.position, readouts),
        job,
    )
    coverage = particle_coverage(
        count.reshape(readouts, ny, nx), index, readout_slots(index, job.position, readouts), job
    )
    span = (min(times), max(times))
    pulse_end = (
        protocol.start_time_s + (readouts - 1) * protocol.tr_ms * 1e-3 + protocol.te_ms * 1e-3
    )
    stats = {
        "engine": "time-marching: all particles of a chunk advance together through the saved "
        "flow fields; pulses and readouts are applied as their positions become known; census "
        "re-seeding after each saved time (imaging.mr.lagrangian)",
        "solid_query_particles": query_stats,
        "solid_query_execution": "deposition-support"
        if solid_query_support
        else "full-cloud-reference",
        "stopped_tensor": torch.tensor(totals["dropped"]),
        "visible_fraction_tensor": torch.tensor(totals["visible"] / max(totals["present"], 1)),
        "voxel_fallback_fraction_tensor": fallback,
        "coverage_tensor": coverage,
        "image": "W (S + c0 e) / (C + c0): slab blood fraction W of the readout's frame, mean "
        "signal of the particles that are blood at that time, voxel signal e as a prior of "
        "c0 particles (see imaging.mr.lagrangian)",
        "prior_particles": PRIOR_PARTICLES,
        "particles": seed.count,
        "reseeded_particles": totals["born"],
        "final_particles": totals["final"],
        "census_block_cells": None if spec.reseed_threshold == 0 else census.edge,
        "density_per_voxel": seed.density_per_voxel,
        "density_per_m3": seed.density_per_m3,
        "seed": seed.seed,
        "chunks": chunks,
        "chunk_particles": -(-seed.count // chunks),
        "readouts": readouts,
        "flow_times_s": list(span),
        "flow_fields": count_t,
        "flow_grid": flow.describe(),
        "timeline_s": [protocol.start_time_s, pulse_end],
        "timeline_outside_flow_data": bool(
            protocol.start_time_s < span[0] - 1e-9 or pulse_end > span[1] + 1e-9
        ),
        "max_line_readout_offset_s": float(
            np.abs(
                mr_kspace.line_times(protocol)
                - (protocol.start_time_s + index * protocol.tr_ms * 1e-3 + protocol.te_ms * 1e-3)
            ).max()
        ),
    }
    return images, index, stats


def readout_slots(index, position, readouts):
    """Frame slot (``job.position``) of each readout: that of the first line using it.

    Readouts no line uses keep slot 0 (they never reach k-space).
    """
    slots = np.zeros(readouts, dtype=int)
    used, first = np.unique(index.ravel(), return_index=True)
    slots[used] = position.ravel()[first]
    return slots


def particle_coverage(count, index, slots, job, prior=PRIOR_PARTICLES):
    """(phases, ny, nx) float32 particle share ``C / (C + c0)`` of the blood image, averaged
    over the lines of each phase (1: particles only, 0: voxel signal only); NaN where a phase
    has no blood. A diagnostic of depletion (``blood_particle_coverage`` output array)."""
    device = count.device
    fraction = torch.stack(job.blood_fraction)[torch.as_tensor(slots, device=device)]
    blood = (fraction > 1e-6).float()
    weights = torch.zeros((index.shape[0], count.shape[0]), dtype=torch.float32, device=device)
    rows = torch.as_tensor(np.repeat(np.arange(index.shape[0]), index.shape[1]), device=device)
    weights.index_put_(
        (rows, torch.as_tensor(index.ravel(), device=device)),
        torch.ones(index.size, device=device),
        accumulate=True,
    )
    share = torch.einsum("pr,rij->pij", weights, count / (count + prior) * blood)
    seen = torch.einsum("pr,rij->pij", weights, blood)
    return torch.where(seen > 0, share / seen.clamp_min(1e-12), torch.nan)


def blood_images(signal, count, slots, job, prior=PRIOR_PARTICLES):
    """``W (S + c0 e) / (C + c0)`` per encoding and readout, and the mean voxel-fallback weight.

    ``signal`` (E, R, ny, nx) deposited particle signal, ``count`` (R, ny, nx) deposited
    particle count, ``slots`` (R,) the frame slot of each readout; ``W``, ``S_voxel`` (and its
    encoded version) come from ``job.blood_fraction`` / ``blood_signal`` / ``blood_signal_enc``.
    """
    index = torch.as_tensor(slots, device=signal.device)
    fraction = torch.stack(job.blood_fraction)[index]  # (R, ny, nx)
    voxel = [torch.stack(job.blood_signal)[index]]
    if signal.shape[0] == 2:
        voxel.append(torch.stack(job.blood_signal_enc)[index])
    tiny = torch.finfo(torch.float32).tiny
    denominator = count + prior
    out = torch.empty_like(signal)
    for e in range(signal.shape[0]):
        per_unit = voxel[e] / fraction.clamp_min(tiny) * (fraction > 1e-6)
        out[e] = fraction * (signal[e] + prior * per_unit) / denominator
    blood = fraction > 1e-6
    fallback = ((prior / denominator) * blood).sum() / blood.sum().clamp_min(1)
    return out, fallback
