"""Saved blood velocity fields (``flow-<GROUP>-<ms>.npz``, "mac-lower-faces" layout).

Each file holds ``velocity_m_s`` (3, nx, ny, nz) on lower cell faces, ``fluid_mask``,
``origin_m`` (center of cell [0, 0, 0]) and ``spacing_m``. Cell-centered velocity is the mean
of the lower and upper face of each cell per direction (the last cell has no upper face
in the file and keeps its lower-face value). Velocity is zero outside the fluid mask and
outside the grid. The loader is independent of the sibling project.

Optional temporal decorrelation of the advected blood (``protocol.blood``, off by default):
``SubgridMotion`` adds an unresolved velocity to every advection step and ``Refill`` re-seeds
depleted fluid once per B-mode frame with the shared census (``imaging.particles``).
"""

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cardioforger.imaging import flow_groups
from cardioforger.imaging.flow_groups import group_chambers
from cardioforger.imaging.frames import flow_index
from cardioforger.imaging.particles import Census


@dataclass
class FlowField:
    time_s: float
    velocity: torch.Tensor  # (3, nx, ny, nz) cell centered, masked, float32
    origin_m: torch.Tensor  # (3,) float64
    spacing_m: float
    shape: tuple
    fluid: torch.Tensor | None = None  # (nx, ny, nz) bool fluid mask
    augmented: torch.Tensor | None = None  # (4, ...) velocity and |S| (1/s), on first use

    def inside(self, points):
        """(N,) bool: ``points`` lie in a fluid cell of this field (cell-centered lattice)."""
        cell = torch.floor((points - self.origin_m) / self.spacing_m + 0.5).long()
        shape = torch.tensor(self.shape, device=points.device)
        ok = ((cell >= 0) & (cell < shape)).all(-1)
        cell = torch.minimum(cell.clamp(min=0), shape - 1)
        return ok & self.fluid[cell[:, 0], cell[:, 1], cell[:, 2]]


def cell_centred(velocity_faces, fluid_mask):
    """Average the two faces per direction and zero the solid cells."""
    v = velocity_faces.clone()
    for axis in range(3):
        upper = torch.roll(velocity_faces[axis], shifts=-1, dims=axis)
        last = [slice(None)] * 3
        last[axis] = -1
        upper[tuple(last)] = velocity_faces[axis][tuple(last)]
        v[axis] = 0.5 * (velocity_faces[axis] + upper)
    return v * fluid_mask[None].to(v.dtype)


def load_field(path, device):
    from cardioforger.imaging.flow_input import read_flow

    data = read_flow(path)
    layout = data.layout or "mac-lower-faces"
    if layout != "mac-lower-faces":
        raise ValueError(f"{Path(path).name}: unsupported velocity layout {layout!r}")
    faces = torch.as_tensor(data.faces, device=device)
    mask = torch.as_tensor(data.mask, device=device)
    origin = torch.tensor(data.origin_m, dtype=torch.float64, device=device)
    velocity = cell_centred(faces, mask)
    return FlowField(data.time_s, velocity, origin, data.spacing_m, tuple(mask.shape), mask)


def sample(field, points, volume=None):
    """Trilinear velocity (N, 3) in m/s of float64 ``points``; zero outside the grid.
    ``volume`` (C, nx, ny, nz) samples another cell-centered quantity instead, (N, C)."""
    coordinate = (points - field.origin_m) / field.spacing_m
    shape = torch.tensor(field.shape, device=points.device, dtype=points.dtype)
    inside = ((coordinate >= 0) & (coordinate <= shape - 1)).all(-1)
    norm = 2 * coordinate / (shape - 1) - 1
    grid = norm.flip(-1).float()[None, :, None, None, :]  # (x, y, z) order is (W, H, D)
    out = F.grid_sample(
        (field.velocity if volume is None else volume)[None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return out[0, :, :, 0, 0].T.double() * inside[:, None]


def strain_rate(field):
    """Resolved strain-rate magnitude ``|S| = sqrt(2 S_ij S_ij)`` (nx, ny, nz) in 1/s,
    ``S = (grad u + grad u^T) / 2`` by central differences of the cell-centered velocity
    (one-sided at the grid edge), zero outside the fluid; cached on the field next to the
    velocity (``field.augmented``, (4, nx, ny, nz)) so one trilinear sample reads both."""
    if field.augmented is None:
        gradient = torch.stack(
            torch.gradient(field.velocity, spacing=field.spacing_m, dim=(1, 2, 3))
        )
        symmetric = 0.5 * (gradient + gradient.transpose(0, 1))  # [d/dx_j, u_i] -> S_ij
        magnitude = (2 * symmetric.square().sum((0, 1))).sqrt()
        strain = magnitude * field.fluid.to(magnitude.dtype)
        field.augmented = torch.cat([field.velocity, strain[None]])
    return field.augmented[3]


class SubgridMotion:
    """Unresolved (sub-grid) blood velocity added to the resolved advection.

    The saved field resolves the flow on its grid spacing ``Delta``; the velocity variation
    inside a cell (shear, eddies) is modeled as in a Smagorinsky large-eddy closure: velocity
    scale ``sigma = C Delta |S|`` and Lagrangian time scale ``T = 1 / |S|`` from the resolved
    strain rate at the scatterer, i.e. an eddy diffusivity ``D = sigma^2 T = C^2 Delta^2 |S|``
    (the Smagorinsky eddy viscosity with turbulent Schmidt number 1). Each scatterer carries an
    Ornstein-Uhlenbeck velocity ``u'``: per step ``dt``, ``a = exp(-|S| dt)``,
    ``u' <- a u' + sigma sqrt(1 - a^2) N(0, I)`` and ``x += u' dt`` (exact OU update of the
    velocity, Euler for the position; steps are at most one saved-field interval). Ballistic
    for ``dt << T`` (scatterers keep their identity between neighboring transmits), diffusive
    with ``D`` over a frame interval; zero where the flow is uniform or at rest.
    ``velocity`` holds ``u'`` (M, 3) float32 of the advected rows, starting at the stationary
    draw; ``|S|`` is read at the RK2 midpoint together with the velocity (``FlowSeries.advect``).
    """

    def __init__(self, constant, generator):
        self.constant, self.generator = float(constant), generator
        self.velocity = None

    def _draw(self, scale):
        noise = torch.randn(scale.shape[0], 3, device=scale.device, generator=self.generator)
        return noise * scale[:, None]

    def step(self, field, points, dt, strain):
        """``points`` (M, 3) float64 after the resolved step, ``strain`` (M,) |S| there."""
        strain = strain.float()
        sigma = self.constant * field.spacing_m * strain
        if self.velocity is None:
            self.velocity = self._draw(sigma)
        decay = torch.exp(-strain * dt)
        self.velocity = decay[:, None] * self.velocity + self._draw(
            sigma * (1 - decay.square()).sqrt()
        )
        return points + self.velocity.double() * dt

    def append(self, field, points):
        """Stationary sub-grid velocity for newly seeded rows."""
        strain_rate(field)
        strain = sample(field, points, field.augmented[3:])[:, 0].float()
        self.velocity = torch.cat(
            [self.velocity, self._draw(self.constant * field.spacing_m * strain)]
        )

    def keep(self, index):
        self.velocity = self.velocity[index]


class FlowSeries:
    """Time-ordered field files of one group; loads lazily and keeps two fields on the device."""

    def __init__(self, directory, device, *, execution="auto"):
        if execution not in {"auto", "reference", "fused"}:
            raise ValueError("Flow execution must be auto, reference or fused")
        self.execution = execution
        rows = flow_index(directory)
        self.group = flow_groups.group_of(rows[0][1])
        self.times = np.array([t for t, _ in rows])
        if (np.diff(self.times) <= 0).any():
            raise ValueError("Flow field times must be strictly increasing")
        self.paths = [path for _, path in rows]
        self.chambers = group_chambers(self.group)
        self.device = device
        self._cache = {}

    def field(self, index):
        if index not in self._cache:
            if len(self._cache) >= 2:
                self._cache.pop(next(iter(self._cache)))
            self._cache[index] = load_field(self.paths[index], self.device)
        return self._cache[index]

    def covers(self, time_s):
        half = np.diff(self.times).max() / 2 if len(self.times) > 1 else 0.0
        return self.times[0] - half <= time_s <= self.times[-1] + half

    def segments(self, t_from, t_to):
        """``[(duration, field index)]`` partitioning ``[t_from, t_to]`` at field midpoints."""
        if t_to < t_from:
            raise ValueError("Blood can only be advected forward in time")
        edges = (self.times[:-1] + self.times[1:]) / 2
        cuts = [t_from, *[e for e in edges if t_from < e < t_to], t_to]
        segments = []
        for a, b in itertools.pairwise(cuts):
            if b > a:
                mid = (a + b) / 2
                segments.append((b - a, int(np.abs(self.times - mid).argmin())))
        return segments

    def nearest(self, time_s):
        return self.field(int(np.abs(self.times - time_s).argmin()))

    def advect(self, points, t_from, t_to, subgrid=None):
        """RK2 (midpoint) advection of float64 points through the saved fields; ``subgrid``
        (``SubgridMotion``) adds its unresolved velocity per segment."""
        for duration, index in self.segments(t_from, t_to):
            field = self.field(index)
            if self.execution in {"auto", "fused"}:
                from .flow_fused import advect_segment

                if subgrid is not None:
                    strain_rate(field)
                fused = advect_segment(field, points, duration, subgrid)
                if fused is not None:
                    points = fused
                    continue
            half = points + 0.5 * duration * sample(field, points)
            if subgrid is None:
                points = points + duration * sample(field, half)
                continue
            strain_rate(field)
            both = sample(field, half, field.augmented)  # velocity and |S| at the midpoint
            points = points + duration * both[:, :3]
            points = subgrid.step(field, points, duration, both[:, 3])
        return points


class Refill:
    """Census re-seeding of the flow-advected blood (``imaging.particles.Census``).

    Called once per B-mode frame with the cloud, the field nearest the frame's first transmit
    and the chamber lumens of the saved mesh frame on that field's grid. Scatterers outside the
    field's fluid mask (left through an open boundary or covered by the wall) are dropped; census
    blocks of ``fluid & lumen`` below ``threshold`` of the seeding density are refilled to it.
    New scatterers get blood amplitudes ``rms N(0, 1) / sqrt(density)`` like the seeded ones.
    Port extensions and orifices outside the mesh lumens are never seeded, as at the start.
    """

    def __init__(self, threshold, density_per_mm3, rms, spacing_m, seed, device):
        cell_mm3 = (spacing_m / 1e-3) ** 3
        self.census = Census(density_per_mm3 * cell_mm3, threshold, seed, device)
        self.amplitude_scale = rms / math.sqrt(density_per_mm3)
        self.density_per_mm3, self.spacing_m = density_per_mm3, spacing_m
        self.generator = torch.Generator(device=device).manual_seed(int(seed) + 1)
        self.next_identity = 0
        self.identity_stride = 1
        self.history = []  # per call: (present, dropped, born, target) device/host numbers

    def __call__(self, field, lumen, positions, amplitude, subgrid=None, *, identities=None):
        if field.spacing_m != self.spacing_m:
            raise ValueError("Blood re-seeding needs all flow fields on one spacing")
        kept = field.inside(positions)
        index = kept.nonzero().flatten()
        own = field.fluid & lumen
        low = field.origin_m - 0.5 * field.spacing_m
        new = self.census.spawn(positions, kept, own, low, field.spacing_m)  # host read
        positions = torch.cat([positions[index], new])
        noise = torch.randn(
            new.shape[0], dtype=torch.float64, device=new.device, generator=self.generator
        )
        amplitude = torch.cat([amplitude[index], (noise * self.amplitude_scale).float()])
        if subgrid is not None and subgrid.velocity is not None:
            subgrid.keep(index)
            subgrid.append(field, new)
        self.history.append(
            (
                kept.numel(),
                kept.numel() - index.numel(),
                new.shape[0],
                own.sum() * self.census.density,
            )
        )
        if identities is not None:
            if identities.shape != (kept.numel(),) or identities.dtype != torch.int64:
                raise ValueError("Blood identities must be one int64 per input source")
            self.next_identity = max(
                self.next_identity, int(identities.max()) + 1 if identities.numel() else 0
            )
            born = torch.arange(
                self.next_identity,
                self.next_identity + len(new) * self.identity_stride,
                self.identity_stride,
                dtype=torch.int64,
                device=positions.device,
            )
            self.next_identity += len(new) * self.identity_stride
            return positions, amplitude, torch.cat((identities[index], born))
        return positions, amplitude

    def describe(self):
        rows = [(a, b, c, float(d)) for a, b, c, d in self.history]
        return {
            "census_block_cells": self.census.edge,
            "density_per_cell": self.census.density,
            "present_before": [r[0] for r in rows],
            "dropped": [r[1] for r in rows],
            "born": [r[2] for r in rows],
            "target_in_lumen": [r[3] for r in rows],
        }


def wall_blood_grid(parts, frame, chamber, spacing_m, *, backend="auto"):
    """Rasterize the full seeded blood domain, including native vessel lumens."""
    from cardioforger.imaging.parts import CHAMBER_SURFACES
    from cardioforger.imaging.volume import VoxelGrid, rasterize_grid

    vertices = frame.positions_m
    ids = parts.blood_boundary_triangles(chamber).to(vertices.device).unique()
    wall = vertices[ids]
    low = torch.floor(wall.min(0).values / spacing_m) * spacing_m - 2 * spacing_m
    shape = torch.ceil((wall.max(0).values - low) / spacing_m).long() + 2
    grid = VoxelGrid(tuple(low.tolist()), spacing_m, tuple(shape.tolist()))
    raster = rasterize_grid(frame, parts, grid, vertices.device, backend=backend)
    return grid, raster.part_id == CHAMBER_SURFACES[chamber]


class WallFollowingRefill:
    """Persistent wall-attached blood with a census on each actual moving lumen.

    This is geometry coverage, not a resolved blood velocity model. New identities
    attach to the current cavity wall and subsequently use its saved displacement;
    retained rows keep their original anchors, amplitudes and identities. Raster
    occupancy has the same spatial approximation as the original lumen seeding.
    The caller supplies a per-chamber grid and mask from the actual saved geometry.
    """

    def __init__(
        self, blood, chamber_index, threshold, density_per_mm3, rms, spacing_m, seed, device
    ):
        if threshold <= 0:
            raise ValueError("Wall refill needs a positive census threshold")
        selected = (blood.chamber == chamber_index) & blood.wall_mask
        self.ids = torch.nonzero(selected).flatten().to(torch.int64)
        self.seed_positions = blood.seed_positions[selected].clone()
        self.amplitude = blood.amplitude[selected].clone()
        self.wall_vertices = blood.wall_vertices
        if self.wall_vertices is None:
            raise ValueError("Wall-following refill requires original wall attachments")
        neighbours = blood.wall_neighbours[selected]
        self.vertex_ids = self.wall_vertices[neighbours]
        self.weights = blood.wall_weights[selected].clone()
        self.anchor = blood.wall_rest[neighbours].clone()
        self.refill = Refill(threshold, density_per_mm3, rms, spacing_m, seed, device)
        # Reserve every original blood ID, including rows owned by other chambers.
        # Disjoint birth namespaces for four wall chambers and the flow cloud.
        self.refill.identity_stride = 5
        self.refill.next_identity = blood.count + int(chamber_index)
        self.history = []

    def positions(self, vertices):
        shift = ((vertices[self.vertex_ids] - self.anchor) * self.weights[..., None]).sum(1)
        return self.seed_positions + shift

    def update(self, vertices, grid, lumen):
        """Census once at a declared saved-frame boundary; return world q, A, IDs.

        ``grid.origin_m`` is the lower corner, matching VoxelGrid/rasterize. No
        flow field or velocity is synthesized. Source order is retained rows then
        births. The returned IDs make any source-count change explicit to callers.
        """
        positions = self.positions(vertices)
        device = positions.device
        low = torch.as_tensor(grid.origin_m, dtype=torch.float64, device=device)
        field = FlowField(
            0.0,
            torch.empty(0, device=device),
            low + 0.5 * grid.spacing_m,
            grid.spacing_m,
            tuple(lumen.shape),
            lumen,
        )
        kept = field.inside(positions).nonzero().flatten()
        positions, amplitude, ids = self.refill(
            field, lumen, positions, self.amplitude, identities=self.ids
        )
        born = len(positions) - len(kept)
        old_positions = self.seed_positions[kept]
        old_ids, old_weights, old_anchor = (
            self.vertex_ids[kept],
            self.weights[kept],
            self.anchor[kept],
        )
        if born:
            new = positions[len(kept) :]
            wall = vertices[self.wall_vertices]
            nearest_ids, weights = [], []
            # Same inverse-square four-neighbor wall law as seeded blood. Keep
            # the distance workspace bounded; no per-frame rebinding of survivors.
            for chunk in new.split(1024):
                distance = torch.cdist(chunk, wall)
                near = distance.topk(min(4, len(wall)), largest=False)
                w = near.values.clamp_min(1e-6).square().reciprocal()
                nearest_ids.append(self.wall_vertices[near.indices])
                weights.append(w / w.sum(1, keepdim=True))
            new_ids, new_weights = torch.cat(nearest_ids), torch.cat(weights)
            self.vertex_ids = torch.cat((old_ids, new_ids))
            self.weights = torch.cat((old_weights, new_weights))
            self.anchor = torch.cat((old_anchor, vertices[new_ids].clone()))
            self.seed_positions = torch.cat((old_positions, new))
        else:
            self.vertex_ids, self.weights, self.anchor = old_ids, old_weights, old_anchor
            self.seed_positions = old_positions
        self.amplitude, self.ids = amplitude, ids
        self.history.append({"retained": len(kept), "born": born, "sources": len(ids)})
        return positions, amplitude, ids

    def describe(self):
        return {
            **self.refill.describe(),
            "persistent_source_ids": True,
            "motion": "saved cavity-wall displacement from each source birth anchor",
            "resolved_blood_velocity": "unknown; no external flow supplied for these rows",
            "coverage": "moving raster lumen census; no weak-amplitude pruning",
            "updates": self.history,
        }
