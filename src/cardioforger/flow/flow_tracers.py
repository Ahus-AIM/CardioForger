"""Deterministic passive 3-D tracers, independently replayed from velocity fields.

Tracers do not affect physics. Every birth is explicit, terminal particles are
never recycled, and crossed walls are failures rather than reflected paths.
Positions, grid origins and spacing use metres; velocities use metres/second.
"""

from dataclasses import dataclass
from enum import IntEnum
from itertools import product

import numpy as np


class TracerStatus(IntEnum):
    ACTIVE = 0
    CAP_EXIT = 1
    WALL_CROSSING = 2
    GRID_EXIT = 3
    NONFINITE = 4


@dataclass(frozen=True)
class VelocityGrid:
    """Cell-centered Cartesian field with component-first (3, nx, ny, nz) layout."""

    velocity_m_s: np.ndarray
    fluid_mask: np.ndarray
    origin_m: np.ndarray
    spacing_m: np.ndarray

    @property
    def layout(self):
        return "cell-centered"

    @property
    def interpolation_kernel(self):
        return "trilinear"

    def __post_init__(self):
        velocity = np.asarray(self.velocity_m_s)
        mask = np.asarray(self.fluid_mask)
        origin = np.asarray(self.origin_m, dtype=float)
        spacing = np.broadcast_to(np.asarray(self.spacing_m, dtype=float), (3,)).copy()
        if velocity.ndim != 4 or velocity.shape[0] != 3 or min(velocity.shape[1:]) < 2:
            raise ValueError("Velocity must have shape (3, nx, ny, nz), all grid lengths >= 2")
        if mask.shape != velocity.shape[1:] or mask.dtype != np.bool_:
            raise ValueError("One Boolean fluid mask value per grid cell is required")
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("Finite three-dimensional grid origin required")
        if not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError("Finite positive grid spacing required")
        object.__setattr__(self, "velocity_m_s", velocity)
        object.__setattr__(self, "fluid_mask", mask)
        object.__setattr__(self, "origin_m", origin)
        object.__setattr__(self, "spacing_m", spacing)

    def coordinates(self, points_m):
        return (np.asarray(points_m) - self.origin_m) / self.spacing_m

    def inside_grid(self, points_m):
        coordinate = self.coordinates(points_m)
        return np.all((coordinate >= 0) & (coordinate <= np.array(self.fluid_mask.shape) - 1), -1)

    def contains(self, points_m):
        coordinate = self.coordinates(points_m)
        valid = self.inside_grid(points_m)
        # Outside and nonfinite points are never used as array indices.
        result = np.zeros(len(coordinate), dtype=bool)
        index = np.rint(coordinate[valid]).astype(int)
        result[valid] = self.fluid_mask[tuple(index.T)]
        return result

    def sample(self, points_m):
        """Trilinear interpolation; outside grid is NaN, never clamped/extrapolated."""
        points = np.asarray(points_m)
        valid = self.inside_grid(points)
        result = np.full((len(points), 3), np.nan)
        coordinate = self.coordinates(points[valid])
        lower = np.minimum(np.floor(coordinate).astype(int), np.array(self.fluid_mask.shape) - 2)
        fraction = coordinate - lower
        value = np.zeros((len(coordinate), 3))
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    offset = np.array([a, b, c])
                    weight = np.prod(np.where(offset, fraction, 1 - fraction), axis=1)
                    value += (
                        self.velocity_m_s[(slice(None), *tuple((lower + offset).T))].T
                        * weight[:, None]
                    )
        result[valid] = value
        return result


class MACVelocityGrid(VelocityGrid):
    """Unaveraged lower-face MAC data; origin still denotes mask cell centers."""

    @property
    def layout(self):
        return "mac-lower-faces"

    def inside_grid(self, points_m):
        coordinate = self.coordinates(points_m)
        # All components must have an interior trilinear stencil. No wrapping.
        maximum = np.array(self.fluid_mask.shape) - 1.5
        return np.all((coordinate >= 0) & (coordinate <= maximum), axis=-1)

    def sample(self, points_m):
        points = np.asarray(points_m)
        valid = self.inside_grid(points)
        result = np.full((len(points), 3), np.nan)
        coordinates = self.coordinates(points[valid])
        for component in range(3):
            coordinate = coordinates.copy()
            coordinate[:, component] += 0.5
            lower = np.minimum(
                np.floor(coordinate).astype(int), np.array(self.fluid_mask.shape) - 2
            )
            fraction = coordinate - lower
            value = np.zeros(len(coordinate))
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        offset = np.array([a, b, c])
                        weight = np.prod(np.where(offset, fraction, 1 - fraction), axis=1)
                        value += self.velocity_m_s[(component, *tuple((lower + offset).T))] * weight
            result[valid, component] = value
        return result


class CompositeBSplineVelocityGrid(MACVelocityGrid):
    """Native MAC CBS4/3: cubic component-normal and quadratic transverse bases.

    These are the same 36-neighbor tensor-product weights as the physical
    CompositeBSplineTransfer. This evaluates the native face degrees of freedom;
    it never constructs a cell-centered field. Exterior stencils return NaN.
    """

    @property
    def interpolation_kernel(self):
        return "cbs4-3"

    def inside_grid(self, points_m):
        coordinate = self.coordinates(points_m)
        return np.all(
            (coordinate >= 0.5) & (coordinate <= np.array(self.fluid_mask.shape) - 2.5), axis=-1
        )

    @staticmethod
    def _basis(distance, degree):
        r = np.abs(distance)
        if degree == 3:
            return np.where(r < 1, 2 / 3 - r**2 + 0.5 * r**3, np.where(r < 2, (2 - r) ** 3 / 6, 0))
        return np.where(r < 0.5, 0.75 - r**2, np.where(r < 1.5, 0.5 * (1.5 - r) ** 2, 0))

    def sample(self, points_m):
        points = np.asarray(points_m)
        valid = self.inside_grid(points)
        result = np.full((len(points), 3), np.nan)
        coordinates = self.coordinates(points[valid])
        for component in range(3):
            coordinate = coordinates.copy()
            coordinate[:, component] += 0.5
            base = np.floor(coordinate + 0.5).astype(int)
            base[:, component] = np.floor(coordinate[:, component]).astype(int)
            extents = [range(-1, 3) if axis == component else range(-1, 2) for axis in range(3)]
            corners = np.array(list(product(*extents)), dtype=int)
            indices = base[:, None] + corners
            weight = np.ones(indices.shape[:2])
            for axis in range(3):
                weight *= self._basis(
                    coordinate[:, None, axis] - indices[..., axis], 3 if axis == component else 2
                )
            # At exact support endpoints exterior indices can carry zero weight.
            # Clipping these unused addresses is not extrapolation or a boundary force.
            index = np.clip(indices, 0, np.array(self.fluid_mask.shape) - 1)
            value = self.velocity_m_s[(component, index[..., 0], index[..., 1], index[..., 2])]
            result[valid, component] = np.sum(value * weight, axis=1)
        return result


@dataclass(frozen=True)
class ExitClassification:
    """A bracket-refined event on the actual particle path, never a wall projection."""

    status: np.ndarray
    time_s: np.ndarray
    last_inside_m: np.ndarray


@dataclass
class TracerCloud:
    position_m: np.ndarray
    particle_id: np.ndarray
    birth_time_s: np.ndarray
    source: np.ndarray
    status: np.ndarray
    terminal_time_s: np.ndarray
    distance_m: np.ndarray
    advected_steps: np.ndarray

    @classmethod
    def empty(cls):
        return cls(
            np.empty((0, 3)),
            np.empty(0, np.int64),
            np.empty(0),
            np.empty(0, "U32"),
            np.empty(0, np.int8),
            np.empty(0),
            np.empty(0),
            np.empty(0, np.int64),
        )

    def inject(self, points_m, *, time_s, source, contains=None):
        """Append new identities. Injection is not a step or advected distance."""
        points = np.asarray(points_m, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Finite 3-D tracer birth positions required")
        if not np.isfinite(time_s) or not source or len(source) > 32:
            raise ValueError("Finite birth time and a source name of 1..32 characters required")
        if contains is not None and not np.all(contains(points)):
            raise ValueError("Every injected particle must start inside fluid")
        count, first = len(points), len(self.particle_id)
        self.position_m = np.concatenate((self.position_m, points))
        self.particle_id = np.r_[self.particle_id, np.arange(first, first + count)]
        self.birth_time_s = np.r_[self.birth_time_s, np.full(count, time_s)]
        self.source = np.r_[self.source, np.full(count, source, dtype="U32")]
        self.status = np.r_[self.status, np.zeros(count, np.int8)]
        self.terminal_time_s = np.r_[self.terminal_time_s, np.full(count, np.nan)]
        self.distance_m = np.r_[self.distance_m, np.zeros(count)]
        self.advected_steps = np.r_[self.advected_steps, np.zeros(count, np.int64)]
        return self.particle_id[-count:] if count else self.particle_id[:0]

    def snapshot(self):
        return {name: getattr(self, name).copy() for name in self.__dataclass_fields__}


def seed_uniform(grid, count, *, seed):
    """Uniform volume rejection sampling, not weighted by image/flow brightness."""
    if count < 0 or not grid.fluid_mask.any():
        raise ValueError("Nonnegative count and nonempty fluid mask required")
    random = np.random.default_rng(seed)
    accepted = []
    remaining = count
    for _ in range(10000):
        if not remaining:
            return np.concatenate(accepted) if accepted else np.empty((0, 3))
        sample = grid.origin_m + random.random((max(256, 4 * remaining), 3)) * (
            (np.array(grid.fluid_mask.shape) - 1) * grid.spacing_m
        )
        sample = sample[grid.contains(sample)][:remaining]
        accepted.append(sample)
        remaining -= len(sample)
    raise RuntimeError("Fluid volume too small for bounded tracer rejection sampling")


def sample_cap_injection(
    vertices_m,
    triangles,
    count,
    *,
    offset_m,
    rng,
    outward_normals=None,
    contains=None,
    nodal_profile=None,
):
    """Uniform or exact nonnegative P1-profile cap births in SI units.

    Triangle winding must point out of fluid unless explicit per-triangle
    outward normals are supplied. A positive offset moves births into fluid;
    it is an injection location, never an advected displacement. ``rng`` is an
    explicit numpy Generator. No invalid birth is silently replaced or moved.
    Volume per birth and the Q*dt injection accumulator belong to the producer.
    With nodal_profile, face probability is area*mean(w), and barycentric
    density is exactly sum(w_i*lambda_i): choose i with probability w_i/sum(w),
    then sample Dirichlet(2,1,1) with the 2 in position i.
    """
    vertices = np.asarray(vertices_m, dtype=float)
    faces = np.asarray(triangles)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not np.isfinite(vertices).all()
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not np.issubdtype(faces.dtype, np.integer)
        or np.any(faces < 0)
        or np.any(faces >= len(vertices))
        or not len(faces)
    ):
        raise ValueError("Finite vertices and valid triangular cap faces required")
    if count < 0 or int(count) != count or not np.isfinite(offset_m) or offset_m <= 0:
        raise ValueError("Nonnegative integer count and positive inward offset in metres required")
    points = vertices[faces]
    area_vector = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    twice_area = np.linalg.norm(area_vector, axis=1)
    if np.any(twice_area <= 0):
        raise ValueError("Degenerate cap triangle")
    normals = area_vector if outward_normals is None else np.asarray(outward_normals, dtype=float)
    if normals.shape != (len(faces), 3) or not np.isfinite(normals).all():
        raise ValueError("One finite outward normal per cap triangle required")
    normal_length = np.linalg.norm(normals, axis=1)
    if np.any(normal_length <= 0):
        raise ValueError("Nonzero outward normals required")
    normals = normals / normal_length[:, None]
    if nodal_profile is None:
        selected = rng.choice(len(faces), size=count, p=twice_area / twice_area.sum())
        random = rng.random((count, 2))
        root = np.sqrt(random[:, 0])
        barycentric = np.column_stack((1 - root, root * (1 - random[:, 1]), root * random[:, 1]))
    else:
        profile = np.asarray(nodal_profile, dtype=float)
        if (
            profile.shape != (len(vertices),)
            or not np.isfinite(profile).all()
            or np.any(profile < 0)
        ):
            raise ValueError("One finite nonnegative P1 profile value per source node required")
        face_profile = profile[faces]
        mass = twice_area * face_profile.mean(axis=1)
        if mass.sum() <= 0:
            raise ValueError("Positive integrated cap profile required")
        selected = rng.choice(len(faces), size=count, p=mass / mass.sum())
        weights = face_profile[selected]
        probabilities = np.cumsum(weights / weights.sum(axis=1, keepdims=True), axis=1)
        vertex = np.sum(rng.random(count)[:, None] > probabilities, axis=1).clip(max=2)
        alpha = np.ones((count, 3))
        alpha[np.arange(count), vertex] = 2
        barycentric = rng.standard_gamma(alpha)
        barycentric /= barycentric.sum(axis=1, keepdims=True)
    births = np.einsum("ni,nij->nj", barycentric, points[selected]) - offset_m * normals[selected]
    if contains is not None and not np.all(contains(births)):
        raise ValueError("Cap offset produced births outside fluid; inspect geometry and offset")
    return births


def advance_tracers(
    cloud,
    first,
    last,
    *,
    start_s,
    end_s,
    max_step_s=0.001,
    contains=None,
    classify_exit=None,
    sample_velocity=None,
    classify_exit_timed=None,
    check_deadline=None,
):
    """RK2 integration with linearly interpolated saved velocities.

    ``sample_velocity(points_m, time_s)`` can sample native staggered fields;
    otherwise saved cell-centered fields are interpolated in space and time.
    ``contains(points_m, time_s)`` may supply moving exact geometry. Without it,
    the nearest saved Boolean mask is used and crossings mean voxel-wall
    crossings. ``classify_exit(old, attempted, time_s)`` returns CAP_EXIT for
    verified cap crossings and WALL_CROSSING otherwise. Probe spacing is at most
    one quarter cell; terminal positions are the last verified interior probes.
    Only verified interior segment portions contribute to advected distance.
    ``classify_exit_timed(old, outside, old_time_s, outside_times_s)`` receives
    paired space-time endpoints. It may return ExitClassification to refine
    event times and the last verified interior point along the same path.
    ``check_deadline()`` may raise before expensive work or each integration
    substep. Only previously committed output frames are recoverable on expiry.
    """

    def checkpoint():
        if check_deadline is not None:
            check_deadline()

    checkpoint()
    if end_s <= start_s or max_step_s <= 0:
        raise ValueError("Positive integration interval and substep required")
    if (
        not np.array_equal(first.spacing_m, last.spacing_m)
        or first.layout != last.layout
        or first.interpolation_kernel != last.interpolation_kernel
    ):
        raise ValueError("Velocity snapshots must share physical spacing, layout and kernel")
    crop_offset = (last.origin_m - first.origin_m) / first.spacing_m
    if not np.allclose(crop_offset, np.rint(crop_offset), rtol=0, atol=1e-8):
        raise ValueError("Velocity snapshots must use integer-aligned crops of the physical grid")
    spacing = float(first.spacing_m.min())
    if not all(np.isfinite(g.velocity_m_s).all() for g in (first, last)):
        raise ValueError("Nonfinite source velocity field")
    # MAC components occupy different locations. Bound each component separately
    # before forming a vector bound; coindexed MAC triples are not physical vectors.
    speed = max(
        np.linalg.norm(np.max(np.abs(g.velocity_m_s), axis=(1, 2, 3))) for g in (first, last)
    )
    step = min(max_step_s, 0.25 * spacing / max(speed, 1e-30))
    steps = int(np.ceil((end_s - start_s) / step))
    dt = (end_s - start_s) / steps

    def velocity(points, time):
        checkpoint()
        if sample_velocity is not None:
            result = np.asarray(sample_velocity(points, time))
            if result.shape != (len(points), 3):
                raise ValueError("Velocity sampler must return one 3-D velocity per point")
            return result
        fraction = (time - start_s) / (end_s - start_s)
        return (1 - fraction) * first.sample(points) + fraction * last.sample(points)

    def inside(points, time):
        checkpoint()
        if contains is not None:
            return np.asarray(contains(points, time), dtype=bool)
        return (first if time < (start_s + end_s) / 2 else last).contains(points)

    def terminate(index, status, time):
        cloud.status[index] = status
        cloud.terminal_time_s[index] = time

    for iteration in range(steps):
        checkpoint()
        time = start_s + iteration * dt
        index = np.flatnonzero(
            (cloud.status == TracerStatus.ACTIVE) & (cloud.birth_time_s <= time + 1e-12)
        )
        if not len(index):
            continue
        old = cloud.position_m[index].copy()
        initial_inside = inside(old, time)
        terminate(index[~initial_inside], TracerStatus.WALL_CROSSING, time)
        index, old = index[initial_inside], old[initial_inside]
        midpoint = old + dt / 2 * velocity(old, time)
        attempted = old + dt * velocity(midpoint, time + dt / 2)
        finite = np.isfinite(attempted).all(1)
        covered_old = first.inside_grid(old[~finite]) & last.inside_grid(old[~finite])
        covered_mid = first.inside_grid(midpoint[~finite]) & last.inside_grid(midpoint[~finite])
        invalid_status = np.where(
            covered_old & (covered_mid | ~np.isfinite(midpoint[~finite]).all(1)),
            TracerStatus.NONFINITE,
            TracerStatus.GRID_EXIT,
        )
        terminate(index[~finite], invalid_status, time + dt / 2)
        index, old, attempted = index[finite], old[finite], attempted[finite]
        # Check RK2 midpoint too: an outside sample is not a valid streamline.
        midpoint = midpoint[finite]
        valid_midpoint = inside(midpoint, time + dt / 2)
        outside = ~valid_midpoint
        previous = old.copy()
        first_outside = midpoint.copy()
        crossing_time = np.full(len(index), time + dt / 2)
        probes = max(
            1,
            int(
                np.ceil(
                    np.max(np.linalg.norm(attempted - old, axis=1), initial=0) / (0.25 * spacing)
                )
            ),
        )
        for probe in range(1, probes + 1):
            fraction = probe / probes
            point = old + fraction * (attempted - old)
            valid = inside(point, time + fraction * dt)
            newly_outside = ~valid & ~outside
            first_outside[newly_outside] = point[newly_outside]
            crossing_time[newly_outside] = time + fraction * dt
            previous[valid & ~outside] = point[valid & ~outside]
            outside |= ~valid
        if np.any(outside):
            checkpoint()
            status = np.full(outside.sum(), TracerStatus.WALL_CROSSING, np.int8)
            beyond_grid = ~(
                first.inside_grid(first_outside[outside]) & last.inside_grid(first_outside[outside])
            )
            status[beyond_grid] = TracerStatus.GRID_EXIT
            if classify_exit_timed is not None:
                event = classify_exit_timed(
                    old[outside], first_outside[outside], time, crossing_time[outside]
                )
                if not isinstance(event, ExitClassification):
                    raise ValueError("Timed exit classifier must return ExitClassification")
                classified = np.asarray(event.status, dtype=np.int8)
                event_time = np.asarray(event.time_s)
                interior = np.asarray(event.last_inside_m)
                if (
                    classified.shape != (outside.sum(),)
                    or event_time.shape != classified.shape
                    or interior.shape != old[outside].shape
                    or not np.isfinite(event_time).all()
                    or not np.isfinite(interior).all()
                    or np.any(event_time < time - 1e-12)
                    or np.any(event_time > crossing_time[outside] + 1e-12)
                    or np.any(
                        ~np.isin(classified, [TracerStatus.CAP_EXIT, TracerStatus.WALL_CROSSING])
                    )
                ):
                    raise ValueError("Invalid bracket-refined timed exit")
                displacement = first_outside[outside] - old[outside]
                length_squared = np.sum(displacement**2, axis=1)
                fraction = np.divide(
                    np.sum((interior - old[outside]) * displacement, axis=1),
                    length_squared,
                    out=np.zeros_like(length_squared),
                    where=length_squared > 0,
                )
                deviation = interior - (old[outside] + fraction[:, None] * displacement)
                if np.any((fraction < -1e-8) | (fraction > 1 + 1e-8)) or np.any(
                    np.linalg.norm(deviation, axis=1) > 1e-10
                ):
                    raise ValueError(
                        "Timed exit may refine the trajectory, never project onto a wall"
                    )
                status[~beyond_grid] = classified[~beyond_grid]
                previous[outside] = interior
                crossing_time[outside] = event_time
            elif classify_exit is not None:
                classified = np.asarray(
                    classify_exit(old[outside], first_outside[outside], time + dt), dtype=np.int8
                )
                if np.any(
                    ~np.isin(classified, [TracerStatus.CAP_EXIT, TracerStatus.WALL_CROSSING])
                ):
                    raise ValueError(
                        "Exit classifier must distinguish cap exits from wall crossings"
                    )
                status[~beyond_grid] = classified[~beyond_grid]
            cloud.position_m[index[outside]] = previous[outside]
            interior_distance = np.linalg.norm(previous[outside] - old[outside], axis=1)
            cloud.distance_m[index[outside]] += interior_distance
            cloud.advected_steps[index[outside]] += interior_distance > 0
            cloud.status[index[outside]] = status
            cloud.terminal_time_s[index[outside]] = crossing_time[outside]
        accepted = ~outside
        cloud.position_m[index[accepted]] = attempted[accepted]
        cloud.distance_m[index[accepted]] += np.linalg.norm(
            attempted[accepted] - old[accepted], axis=1
        )
        cloud.advected_steps[index[accepted]] += 1
    checkpoint()
    return cloud


def project_slab(points_m, plane_mm, *, half_width_mm=4.0):
    """Project actual 3-D points; select a physical slab and fade with depth."""
    if half_width_mm <= 0:
        raise ValueError("Positive physical slab half-width required")
    delta_mm = np.asarray(points_m) * 1000 - np.asarray(plane_mm["origin"])
    depth = delta_mm @ np.asarray(plane_mm["normal"])
    selected = np.abs(depth) <= half_width_mm
    xy = np.stack((delta_mm @ plane_mm["u"], delta_mm @ plane_mm["v"]), -1)
    alpha = 0.2 + 0.8 * (1 - np.abs(depth[selected]) / half_width_mm)
    return selected, xy[selected], alpha
