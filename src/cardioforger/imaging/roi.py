"""Region-of-interest grids: axis-aligned boxes snapped outward, and an oriented slab grid.

Bounds are snapped to integer multiples of the spacing (absolute lattice), so a derived box
shares its voxel centers with any explicit box whose corner lies on that lattice.
"""

import math

import numpy as np


def snap_bounds(low, high, spacing_m):
    """Smallest lattice-aligned box containing [low, high]."""
    low = np.floor(np.asarray(low, dtype=float) / spacing_m + 1e-9) * spacing_m
    high = np.ceil(np.asarray(high, dtype=float) / spacing_m - 1e-9) * spacing_m
    return tuple(float(v) for v in low), tuple(float(v) for v in high)


def default_margin_m(parts, spacing_m):
    """Margin that keeps voxel results inside the box independent of the box edge.

    Wall-band erosion treats voxels outside the grid as outside the region, so the margin
    covers the widest band; two voxels more cover trilinear sampling and the gradient.
    """
    bands = list(parts.wall_band_m.values())
    return (max(bands) if bands else 0.0) + 2 * spacing_m


def slab_corners(plane, fov_m, slice_thickness_m):
    """The eight corners of the oblique slab (field of view x thickness), shape (8, 3)."""
    centre = np.asarray(plane.center_m, dtype=float)
    phase = np.asarray(plane.phase_axis, dtype=float)
    readout = np.asarray(plane.readout_axis, dtype=float)
    normal = np.asarray(plane.normal, dtype=float)
    fov_phase, fov_read = fov_m
    signs = (-0.5, 0.5)
    corners = [
        centre + a * fov_phase * phase + b * fov_read * readout + c * slice_thickness_m * normal
        for a in signs
        for b in signs
        for c in signs
    ]
    return np.array(corners)


def bounds_for_slab(plane, fov_m, slice_thickness_m, margin_m, spacing_m):
    """Axis-aligned box ((x0, y0, z0), (x1, y1, z1)) containing the slab plus ``margin_m``."""
    if margin_m < 0 or spacing_m <= 0:
        raise ValueError("margin_m must be non-negative and spacing_m positive")
    corners = slab_corners(plane, fov_m, slice_thickness_m)
    return snap_bounds(corners.min(0) - margin_m, corners.max(0) + margin_m, spacing_m)


def oriented_grid_for_slab(plane, fov_m, slice_thickness_m, margin_m, spacing_m):
    """Oriented grid hugging the slab: axes (readout, phase, normal), centered on the plane.

    Extents are the field of view in-plane and ``slice_thickness_m`` along the normal, each
    plus ``2 * margin_m`` (see :func:`default_margin_m`), rounded up to whole voxels.
    """
    from cardioforger.imaging.volume import VoxelGrid

    if margin_m < 0 or spacing_m <= 0:
        raise ValueError("margin_m must be non-negative and spacing_m positive")
    fov_phase, fov_read = fov_m
    axes = np.stack(
        [np.asarray(v, dtype=float) for v in (plane.readout_axis, plane.phase_axis, plane.normal)],
        axis=1,
    )  # columns are the grid axes in world coordinates
    extent = np.array([fov_read, fov_phase, slice_thickness_m]) + 2 * margin_m
    shape = tuple(int(n) for n in np.ceil(extent / spacing_m - 1e-9))
    half = np.array(shape) * spacing_m / 2
    origin = np.asarray(plane.center_m, dtype=float) - axes @ half
    return VoxelGrid(
        tuple(origin.tolist()), float(spacing_m), shape, tuple(map(tuple, axes.tolist()))
    )


def cone_beam_cylinder(acquisition):
    """(radius_m, half_height_m) of the reconstruction cylinder about the isocenter.

    A flat detector of width W at distance SDD from the source sees, over a full rotation,
    the disc of radius SID * sin(atan(W / 2 / SDD)) about the isocenter; the height is the
    detector height projected to the isocenter plane (the cone widens beyond it, but only the
    isocenter-plane height is seen at every angle).
    """
    sid, sdd = acquisition.source_to_isocenter_m, acquisition.source_to_detector_m
    half_width = acquisition.detector_cols * acquisition.detector_pitch_m[0] / 2
    half_height = acquisition.detector_rows * acquisition.detector_pitch_m[1] / 2
    radius = sid * math.sin(math.atan(half_width / sdd))
    return radius, half_height * sid / sdd


def bounds_for_cone_beam(acquisition, margin_m, spacing_m):
    """Box circumscribing the reconstruction cylinder of ``acquisition`` plus ``margin_m``."""
    if margin_m < 0 or spacing_m <= 0:
        raise ValueError("margin_m must be non-negative and spacing_m positive")
    radius, height = cone_beam_cylinder(acquisition)
    iso = np.asarray(acquisition.isocenter_m, dtype=float)
    half = np.array([radius, radius, height]) + margin_m
    return snap_bounds(iso - half, iso + half, spacing_m)
