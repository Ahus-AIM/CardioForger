"""Imaging-only great-vessel forest, retaining native fluid/heart ownership.

Geodesic shells of separately identified lumen labels provide an inexpensive
fixed centerline approximation. This is a kinematic surrogate, not solved CFD.
"""

import os
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from cardioforger.anatomy.vessel_ownership import LUMENS, attachment_labels
from cardioforger.imaging import parts
from cardioforger.imaging.mr.voxel_occupancy import voxel_quadrature


def label_group_points(labels, groups):
    """Exact C-order voxel coordinates for overlapping groups, in one volume scan.

    The old per-group isin/argwhere traversals all queried the same immutable
    categorical volume. Only requested labels enter the compact coordinate list.
    """
    requested = np.unique([code for values in groups.values() for code in values])
    if not len(requested):
        return {name: np.empty((0, 3), dtype=np.int64) for name in groups}
    # Anatomical labels have an explicit uint16 contract, including65535 unknown.
    if labels.dtype != np.uint16 or labels.ndim != 3:
        raise ValueError("native vessel indexing requires a3D uint16 label volume")
    selected = np.zeros(65536, dtype=bool)
    selected[requested] = True
    linear = np.flatnonzero(selected[labels])
    coordinates = np.column_stack(np.unravel_index(linear, labels.shape))
    values = labels[tuple(coordinates.T)]
    return {name: coordinates[np.isin(values, codes)] for name, codes in groups.items()}


class VoxelSignedDistance:
    """Exact original padded EDT values at requested categorical voxel centers.

    Only boundary voxel centers can be the nearest point of the opposite class.
    A six-neighbor erosion/dilation retains those points, including the padded
    exterior and internal holes. eps=0 KD queries preserve Euclidean distance;
    no distance interpolation, truncation or field approximation is introduced.
    """

    def __init__(self, source, spacing_mm):
        self.source = np.array(source, dtype=bool, copy=True)
        if self.source.ndim != 3 or not self.source.any():
            raise ValueError("signed vessel distance needs nonempty3D source support")
        self.source.setflags(write=False)
        self.spacing_mm = spacing_mm
        padded = np.pad(self.source, 1)
        structure = ndimage.generate_binary_structure(3, 1)
        inner = padded & ~ndimage.binary_erosion(padded, structure)
        outer = ~padded & ndimage.binary_dilation(padded, structure)
        self.inner = cKDTree(np.argwhere(inner))
        self.outer = cKDTree(np.argwhere(outer))

    @property
    def shape(self):
        return self.source.shape

    def at(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        inside = self.source[tuple(indices.T)]
        points = indices + 1  # original one-voxel padding
        distance = np.empty(len(indices), dtype=np.float64)
        distance[inside] = self.outer.query(points[inside], eps=0)[0]
        distance[~inside] = -self.inner.query(points[~inside], eps=0)[0]
        return ((distance - 0.5 * np.sign(distance)) * self.spacing_mm * 0.001).astype(np.float32)

    def sample(self, coordinates):
        """Trilinear samples of the original EDT, with nearest boundary extension.

        Query only the required integer vertices. Bounded chunks avoid restoring
        the dense whole-volume distance field removed by preparation optimization.
        """
        coordinates = np.asarray(coordinates, dtype=np.float64)
        shape = coordinates.shape[:-1]
        points = coordinates.reshape(-1, 3)
        result = np.empty(len(points), dtype=np.float32)
        corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
        maximum = np.array(self.shape) - 1
        for start in range(0, len(points), 8192):
            selected = np.clip(points[start : start + 8192], 0, maximum)
            lower = np.floor(selected).astype(np.int64)
            fraction = selected - lower
            index = np.minimum(lower[:, None] + corners, maximum)
            linear = np.ravel_multi_index(index.reshape(-1, 3).T, self.shape)
            unique, inverse = np.unique(linear, return_inverse=True)
            values = self.at(np.column_stack(np.unravel_index(unique, self.shape)))
            # The leading coordinate is integral. This batches independent 2³
            # cells through the reference interpolator, preserving its arithmetic
            # order instead of introducing a different NumPy weighted sum.
            cell = values[inverse].reshape(len(selected), 2, 2, 2)
            coordinate = np.vstack((np.arange(len(selected)), fraction.T))
            result[start : start + len(selected)] = ndimage.map_coordinates(
                cell, coordinate, order=1, mode="nearest"
            )
        return result.reshape(shape)


def nearest_parents(previous, previous_points, centres):
    """Batch Euclidean choices, retaining original scalar near-tie ordering."""
    parents = np.empty(len(centres), dtype=np.int64)
    batch = max(1, 65536 // len(previous))
    for start in range(0, len(centres), batch):
        points = centres[start : start + batch]
        distance = np.linalg.norm(points[:, None] - previous_points[None], axis=-1)
        slack = 16 * np.finfo(np.float64).eps * np.maximum(distance.max(1), np.finfo(float).tiny)
        near = distance <= distance.min(1)[:, None] + slack[:, None]
        selected = distance.argmin(1)
        for row in np.flatnonzero(near.sum(1) > 1):
            candidates = np.flatnonzero(near[row])
            selected[row] = min(
                candidates,
                key=lambda index: np.linalg.norm(previous_points[index] - points[row]),
            )
        parents[start : start + len(points)] = np.asarray(previous)[selected]
    return parents


def shell_forest(mask, spacing_m, anchor_m, attachment_points_m=None):
    """Connected geodesic shells; one centre/radius per shell component.

    Each disconnected represented component retains a separately declared root.
    No centerline interpolates through another organ or another blood label.
    Coordinates here are relative to the label-volume origin.
    """
    linear = np.flatnonzero(mask)
    if not len(linear):
        return np.empty((0, 3)), np.empty(0), np.empty(0, int)
    coordinates = np.asarray(np.unravel_index(linear, mask.shape))
    ij = coordinates.T
    lut = np.full(mask.size, -1, np.int32)
    lut[linear] = np.arange(len(linear), dtype=lut.dtype)
    strides = (mask.shape[1] * mask.shape[2], mask.shape[2], 1)
    edges = []
    # 26-neighbor connectivity retains diagonally sampled small vessels.
    offsets = [
        (a, b, c)
        for a in (-1, 0, 1)
        for b in (-1, 0, 1)
        for c in (-1, 0, 1)
        if (a, b, c) > (0, 0, 0)
    ]
    for offset in offsets:
        # Reject wrapped indices before applying the flattened 26-neighbor shift.
        valid = np.ones(len(linear), dtype=bool)
        for axis, step in enumerate(offset):
            if step < 0:
                valid &= coordinates[axis] > 0
            elif step > 0:
                valid &= coordinates[axis] < mask.shape[axis] - 1
        rows = np.flatnonzero(valid)
        shift = sum(step * stride for step, stride in zip(offset, strides, strict=True))
        other = lut[linear[rows] + shift]
        keep = other >= 0
        edges.append((rows[keep].astype(lut.dtype), other[keep]))
    a, b = (np.concatenate([e[k] for e in edges]) for k in (0, 1))
    graph = sparse.csr_matrix(
        (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(ij),) * 2
    )
    _, component = sparse.csgraph.connected_components(graph)
    attachment_tree = (
        cKDTree(attachment_points_m)
        if attachment_points_m is not None and len(attachment_points_m)
        else None
    )
    workers = min(4, getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    centres, radii, parents = [], [], []
    for label in np.unique(component):
        ids = np.flatnonzero(component == label)
        if attachment_tree is not None:
            proximity = attachment_tree.query(
                ij[ids] * spacing_m, workers=workers if len(ids) >= 32768 else 1
            )[0]
            sources = ids[proximity <= proximity.min() + 0.5 * spacing_m]
            distance = dijkstra(graph, indices=sources, unweighted=True, min_only=True)
        else:
            root = ids[np.argmin(np.linalg.norm(ij[ids] * spacing_m - anchor_m, axis=1))]
            distance = dijkstra(graph, indices=root, unweighted=True)
        # Two-voxel shells suppress the grid's checkerboard frontier.
        shell = np.floor(distance[ids] / 2).astype(int)
        previous = []
        for level in range(shell.max() + 1):
            selected = ids[shell == level]
            count, blobs = sparse.csgraph.connected_components(graph[selected][:, selected])
            current = []
            previous_points = np.asarray([centres[index] for index in previous])
            for blob in range(count):
                blob_ids = selected[blobs == blob]
                points = ij[blob_ids] * spacing_m
                shell_depth = float(np.ptp(distance[blob_ids]) + 1)
                centre = points.mean(0)
                parent = -1
                current.append(len(centres))
                centres.append(centre)
                radii.append(np.sqrt(len(points) * spacing_m**2 / (shell_depth * np.pi)))
                parents.append(parent)
            if previous:
                chosen = nearest_parents(
                    previous, previous_points, np.asarray([centres[index] for index in current])
                )
                for index, parent in zip(current, chosen, strict=True):
                    parents[index] = parent
            previous = current
    return np.asarray(centres), np.asarray(radii), np.asarray(parents)


def owning_segments(points, segments, centres, start, delta, length, radius, neighbours=64):
    """``(segment, distance to its axis, radial vector)`` of the segment each point belongs to.

    Of the ``neighbours`` segments whose centers lie nearest, a point belongs to the one in whose
    section it lies deepest: the distance to the segment's axis (the capsule from its parent's
    center to its own) over the segment's radius. The nearest axis in metres gave a spur of one
    shell, 1.7 mm thick, the lumen voxels up to 7 mm inside the aorta beside it, so that they took
    the speed of the spur; a voxel belongs to a thin segment only inside that segment's section.
    """
    tree = cKDTree(centres[segments])
    k = min(neighbours, len(segments))
    chosen = np.empty(len(points), dtype=np.int64)
    distance = np.empty(len(points))
    vector = np.empty((len(points), 3))
    for first in range(0, len(points), 16384):
        block = points[first : first + 16384]
        _, nearest = tree.query(block, k=k)
        candidate = segments[np.asarray(nearest).reshape(len(block), -1)]
        rel = block[:, None] - start[candidate]
        along = np.clip(
            (rel * delta[candidate]).sum(-1) / np.maximum(length[candidate] ** 2, 1e-20), 0, 1
        )
        offset = rel - along[..., None] * delta[candidate]
        axis_distance = np.linalg.norm(offset, axis=-1)
        pick = np.argmin(axis_distance / np.maximum(radius[candidate], 1e-12), axis=1)
        rows = np.arange(len(block))
        chosen[first : first + len(block)] = candidate[rows, pick]
        distance[first : first + len(block)] = axis_distance[rows, pick]
        vector[first : first + len(block)] = offset[rows, pick]
    return chosen, distance, vector


def murray_radii(parent, radius):
    """``radius`` with every parent at least as wide as the section its daughters need: the cube
    root of the sum of their radii cubed (Murray's law), children first. A parent that is thinner
    than that carries the flow of its daughters through a section too small for it."""
    parent = np.asarray(parent)
    radius = np.array(radius, dtype=float)
    cubed = np.zeros(len(radius))
    for i in range(len(radius) - 1, -1, -1):
        radius[i] = max(radius[i], cubed[i] ** (1 / 3))
        if parent[i] >= 0:
            cubed[parent[i]] += radius[i] ** 3
    return radius


def chain_directions(parent, centres, radius, scale, fallback):
    """Unit flow direction of every segment along the vessel axis, not along the zigzag of shell
    centers: the chord from the ancestor ``scale`` (m of arc along the parent chain) upstream to
    the descendant ``scale`` downstream, following the thickest daughter at every junction. A
    segment without both neighbors takes the chord it has; ``fallback`` where it has none."""
    parent = np.asarray(parent)
    kids = [[] for _ in range(len(parent))]
    for i, p in enumerate(parent):
        if p >= 0:
            kids[p].append(i)
    out = np.array(fallback, dtype=float)
    for i in range(len(parent)):
        up, arc, j = centres[i], 0.0, i
        while parent[j] >= 0 and arc < scale[i]:
            k = parent[j]
            arc += np.linalg.norm(centres[j] - centres[k])
            up, j = centres[k], k
        down, arc, j = centres[i], 0.0, i
        while kids[j] and arc < scale[i]:
            k = max(kids[j], key=lambda q: (radius[q], -q))
            arc += np.linalg.norm(centres[k] - centres[j])
            down, j = centres[k], k
        chord = down - up
        length = np.linalg.norm(chord)
        if length > 1e-12:
            out[i] = chord / length
    return out


class LumenLookup:
    """Lumen mask and distance to the lumen wall of one territory at world points: the label
    volume's own voxels (nearest voxel), ``sdf`` positive inside in metres."""

    def __init__(self, sdf, lo, volume, chest):
        self.sdf, self.lo, self.volume, self.chest = sdf, np.asarray(lo), volume, chest

    def _local(self, points):
        index, valid = self.volume.index((points @ self.chest.A + self.chest.b) * 1000)
        local = index - self.lo
        return local, valid & ((local >= 0) & (local < np.array(self.sdf.shape))).all(1)

    def inside(self, points):
        local, ok = self._local(points)
        result = np.zeros(len(points), dtype=bool)
        result[ok] = self.sdf.source[tuple(local[ok].T)]
        return result

    def signed(self, points):
        local, ok = self._local(points)
        result = np.zeros(len(points))
        result[ok] = self.sdf.at(local[ok])
        return result


def lumen_sections(centres, axes, window, step, lookup, samples=True):
    """The lumen section the flow of each segment passes: the connected part of the lumen mask in
    the plane through the segment's center perpendicular to its axis (sampled every ``step`` m
    within ``window`` m of the center; a center in the wall takes the nearest lumen pixel within
    three pixels). Returns the area (m^2, NaN where the plane meets no lumen) and, with ``samples``,
    for every pixel of the sections ``(segment, distance to the center, distance to the wall)``."""
    area = np.full(len(centres), np.nan)
    segment, distance, wall = [], [], []
    for i in range(len(centres)):
        axis = axes[i]
        helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(axis, helper)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        half = int(np.ceil(window[i] / step))
        grid = np.arange(-half, half + 1) * step
        u, w = np.meshgrid(grid, grid, indexing="ij")
        points = centres[i] + u[..., None] * e1 + w[..., None] * e2
        inside = lookup.inside(points.reshape(-1, 3)).reshape(u.shape)
        label, count = ndimage.label(inside)
        if not count:
            continue
        pick = label[half, half]
        if pick == 0:
            gap, nearest = ndimage.distance_transform_edt(~inside, return_indices=True)
            if gap[half, half] > 3:
                continue
            pick = label[nearest[0][half, half], nearest[1][half, half]]
        section = label == pick
        pixels = np.nonzero(section)
        area[i] = len(pixels[0]) * step**2
        if not samples:
            continue
        segment.append(np.full(len(pixels[0]), i))
        distance.append(np.hypot(u[pixels], w[pixels]))
        wall.append(lookup.signed(points[pixels]))
    if not segment:
        return area, np.empty(0, int), np.empty(0), np.empty(0)
    return area, np.concatenate(segment), np.concatenate(distance), np.concatenate(wall)


def conservative_coefficients(parent, radius, length, cls, root_shares, capacity_radius=None):
    """Explicit root shares; daughters share their parent's flow by their own radius cubed (Murray's
    law at every junction), conserved storage.

    The share of a daughter is its own section, never the sum over the leaves below it: the leaves
    of a forest cut from a label volume are the last shells before the lumen label ends, a few
    millimetres thick whatever the vessel above them, and a spur of one shell would take a third of
    the flow of a 26 mm aorta because its leaf is as large as the leaves of the real continuation.
    ``capacity_radius`` (default ``radius``) is the radius the share is taken by; storage is always
    that of ``radius``.
    """
    capacity = np.asarray(radius if capacity_radius is None else capacity_radius, dtype=float) ** 3
    child = parent >= 0
    sibling_sum = np.bincount(parent[child], weights=capacity[child], minlength=len(parent))
    weight = np.zeros(len(parent))
    prefix = np.zeros(len(parent))
    volume = np.pi * radius**2 * length
    roots = np.flatnonzero(parent < 0)
    for c in np.unique(cls):
        selected = roots[cls[roots] == c]
        shares = np.asarray(root_shares)[selected]
        if np.any(shares <= 0):
            raise ValueError("positive explicit root allocation required")
        weight[selected] = shares / shares.sum()
    for i, p in enumerate(parent):
        if p >= 0:
            weight[i] = weight[p] * capacity[i] / sibling_sum[p]
            prefix[i] = weight[i] / weight[p] * (prefix[p] + volume[p])
    return weight, volume, prefix


class ConnectedWaveforms:
    def __init__(self, document, device):
        raw = document["connected_vessels"]
        self.t = torch.tensor(document["time_s"], device=device, dtype=torch.float32)
        self.p = torch.tensor(raw["pressure_mmhg"], device=device, dtype=torch.float32)
        self.q = torch.tensor(raw["root_flow_m3_s"], device=device, dtype=torch.float32)
        self.reference = torch.tensor(
            raw["reference_pressure_mmhg"], device=device, dtype=torch.float32
        )
        if (
            self.p.shape != (len(self.t), 4)
            or self.q.shape != self.p.shape
            or self.reference.shape != (4,)
        ):
            raise ValueError("connected vessels require T x 4 aorta/cava/PA/PV waveforms")
        if (
            len(self.t) < 2
            or not bool((self.t.diff() > 0).all())
            or not all(
                bool(torch.isfinite(v).all()) for v in (self.t, self.p, self.q, self.reference)
            )
        ):
            raise ValueError("finite increasing connected-vessel waveforms required")

    def sample(self, time_s, c):
        t = torch.as_tensor(time_s, device=self.t.device) - c["delay_s"]
        if bool(((t < self.t[0]) | (t > self.t[-1])).any()):
            raise ValueError("connected-vessel query outside recorded support")
        hi = torch.searchsorted(self.t, t).clamp(1, len(self.t) - 1)
        lo, columns = hi - 1, torch.arange(4, device=t.device)
        dt = self.t[hi] - self.t[lo]
        slope = (self.p[hi, columns] - self.p[lo, columns]) / dt
        w = (t - self.t[lo]) / dt
        pressure = self.p[lo, columns] + slope * (t - self.t[lo])
        flow = (self.q[lo, columns] + w * (self.q[hi, columns] - self.q[lo, columns])) * c[
            "flow_scale"
        ]
        z = (
            c["distensibility_per_mmhg"]
            * (pressure - self.reference - c["external_pressure_offset_mmhg"])
            / c["excursion_limit"]
        )
        th = z.tanh()
        return (
            1 + c["excursion_limit"] * th,
            c["distensibility_per_mmhg"] * (1 - th.square()) * slope,
            flow,
        )


class PrescribedVesselFlow:
    """Velocity of the owned vessel voxels from a ``vessel-flow-v2`` record (layered models).

    ``blood`` flags the voxels that other sources know to be blood (the CT lumen labels of the
    connected-vessel raster, the occupied voxels of the intrapulmonary tree): those are lumen
    even when their center lies within ``COLLAR_MM`` outside the smooth body. ``used`` marks the
    voxels that get a velocity from the record; the others keep their own source's.

    The stencil of every owned voxel center (nearest segments, profile, direction) is fixed by
    the static vessels of the model and is built once; a call only forms the segment flows of the
    frame time and one weighted sum. The result is in the world frame of the raster, m/s."""

    COLLAR_MM = 0.75
    """A blood voxel whose centre lies outside the smooth lumen by less than this is still lumen
    (the body grid is 0.75 mm; the measured offset of the labelled voxels is at most 0.7 mm)."""

    def __init__(self, job, chest, centres, path, blood):
        from cardioforger.anatomy.vessel_flow import (
            VesselFlowField,
            VesselFlowRecord,
        )

        scene = getattr(getattr(chest, "scene", None), "vessels", None)
        if scene is None:
            raise ValueError("a vessel flow record needs a layered (v2) anatomical model")
        self.record = VesselFlowRecord.load(path)
        bindings = self.record.manifest["bindings"]
        graph = chest.model.vessel_graph()
        from cardioforger.anatomy.vessel_body import graph_sha256

        if bindings["graph_arrays_sha256"] != graph_sha256(graph):
            raise ValueError("the vessel flow record belongs to a different vessel graph")
        self.field = VesselFlowField(self.record, graph, scene.layer, job.device)
        ct_mm = (centres.cpu().numpy() @ chest.A + chest.b) * 1000
        collar = torch.where(
            torch.as_tensor(blood, device=job.device),
            torch.tensor(self.COLLAR_MM, device=job.device),
            torch.tensor(0.0, device=job.device),
        )
        stencil = self.field.stencil(ct_mm, collar_mm=collar)
        # chest-frame (CT RAS) velocity -> world: d(ct) = d(x) @ A
        inverse = torch.as_tensor(np.linalg.inv(chest.A), device=job.device, dtype=torch.float32)
        self.stencil = type(stencil)(stencil.index, stencil.coeff @ inverse)
        used = (stencil.coeff != 0).any(-1).any(-1)
        self.used = used
        blood = torch.as_tensor(blood, device=job.device)
        self.metadata = {
            "format": self.record.manifest["format"],
            "path": str(Path(path).resolve()),
            "identity": self.record.identity,
            "arrays_sha256": self.record.manifest["arrays_sha256"],
            "bindings": bindings,
            "profile": self.record.manifest["profile"],
            "split_rule": self.record.manifest["split_rule"],
            "owned_voxels": len(centres),
            "owned_voxels_with_lumen_velocity": int(used.sum()),
            "blood_voxels": int(blood.sum()),
            "blood_voxels_with_velocity": int((used & blood).sum()),
            "blood_collar_mm": self.COLLAR_MM,
            "limitations": self.record.manifest["limitations"],
        }

    def velocity(self, time_s):
        """World velocity [P, 3] of the owned voxels at ``time_s`` (a float or 0-d tensor)."""
        flow = self.field.segment_flow(float(time_s))
        return self.field.apply(self.stencil, flow)


class ConnectedVesselRaster:
    """Sparse great-vessel updates with immutable native and pulmonary ownership."""

    vessel_flow = None
    """A ``PrescribedVesselFlow`` when the protocol names a ``vessel_flow`` record."""

    def __init__(self, job, rasters, excluded_index=None):
        self.job, self.spec = job, job.protocol.pulmonary
        scene = job.prepared.scene
        chest = next(
            (x for x in getattr(scene, "layers", (scene,)) if getattr(x, "name", None) == "chest"),
            None,
        )
        if chest is None or chest.volume is None:
            raise ValueError("connected vessels require separately identified chest lumen labels")
        v = chest.volume
        centres, radii, parents, classes, territories, shares = [], [], [], [], [], []
        signed_volumes = {}
        self.audit = {}
        self.driven_source = np.zeros(v.labels.shape, bool)
        # Approximate attachment anchor is native heart center; topology thereafter
        # follows each individual lumen, never combined left/right blood masks.
        attachment_names = {
            "aorta": "blood: aortic root lumen",
            "ivc": "blood: RA cavity",
            "svc": "blood: RA cavity",
            "pulmonary_artery": "blood: pulmonary root lumen",
            "pulmonary_vein": "blood: LA cavity",
        }
        groups = {"heart": [k for k, role in v.parts.items() if role == "heart"]}
        for key, name in v.names.items():
            if name in LUMENS:
                territory = LUMENS[name][1]
                groups[f"lumen:{key}"] = [key]
                groups["attachment:" + territory] = attachment_labels(v.names, territory)
        points_by_group = label_group_points(v.labels, groups)
        heart = points_by_group["heart"]
        anchor = heart.mean(0) * v.spacing_mm * 0.001
        for label, name in v.names.items():
            if name not in LUMENS:
                continue
            cls, territory = LUMENS[name]
            points = points_by_group[f"lumen:{label}"]
            lo, hi = points.min(0), points.max(0) + 1
            crop = np.zeros(tuple(hi - lo), dtype=bool)
            crop_indices = tuple((points - lo).T)
            crop[crop_indices] = True
            attachment = attachment_names[territory]
            native_attachment = points_by_group["attachment:" + territory]

            local_anchor = (
                native_attachment.mean(0) * v.spacing_mm * 0.001
                if len(native_attachment)
                else anchor
            )
            component, count = ndimage.label(crop, np.ones((3, 3, 3)))
            component_ids = component[crop_indices]
            sizes = np.bincount(component_ids, minlength=count + 1)
            if len(native_attachment):
                workers = 4 if len(points) >= 32768 else 1
                distances, _ = cKDTree(native_attachment).query(points, workers=workers)
                gaps = np.full(count + 1, np.inf)
                np.minimum.at(gaps, component_ids, distances)
            else:
                gaps = None
            driven_components = np.zeros(count + 1, dtype=bool)
            component_audit = []
            for component_id in range(1, count + 1):
                n_voxels = int(sizes[component_id])
                gap = float(gaps[component_id] * v.spacing_mm * 0.001) if gaps is not None else None
                # At most a 10 mm unresolved collar gap; discard sub-64-voxel
                # segmentation flecks even when they touch an opening by chance.
                driven = n_voxels >= self.spec.connected_min_component_voxels and (
                    gap <= self.spec.connected_attachment_gap_m
                    if gap is not None
                    else n_voxels == sizes[1:].max()
                )
                driven_components[component_id] = driven
                component_audit.append(
                    {
                        "voxels": n_voxels,
                        "native_attachment_gap_m": gap,
                        "status": "driven"
                        if driven
                        else "withheld disconnected or subresolution fragment",
                    }
                )
            attached = np.zeros_like(crop)
            attached[crop_indices] = driven_components[component_ids]
            self.driven_source[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))] |= attached
            if not attached.any():
                self.audit[territory] = {
                    "label": int(label),
                    "source_voxels": len(points),
                    "active_voxels": 0,
                    "components": component_audit,
                    "status": "withheld: no supported native attachment",
                }
                continue
            c, r, p = shell_forest(
                attached,
                v.spacing_mm * 0.001,
                local_anchor - lo * v.spacing_mm * 0.001,
                (native_attachment - lo) * v.spacing_mm * 0.001 if len(native_attachment) else None,
            )
            c += (lo * v.spacing_mm + v.origin_mm) * 0.001
            c = (c - chest.b) @ chest.A.T
            margin = (
                int(
                    np.ceil(
                        (r.max() * (np.sqrt(1.5) - 1) + 4 * self.spec.interface_width_m)
                        / (v.spacing_mm * 0.001)
                    )
                )
                + 2
            )
            sdf_lo, sdf_hi = np.maximum(lo - margin, 0), np.minimum(hi + margin, v.labels.shape)
            source = self.driven_source[
                tuple(slice(a, b) for a, b in zip(sdf_lo, sdf_hi, strict=True))
            ] & (v.labels[tuple(slice(a, b) for a, b in zip(sdf_lo, sdf_hi, strict=True))] == label)
            signed_volumes[territory] = (VoxelSignedDistance(source, v.spacing_mm), sdf_lo)
            p = np.where(p < 0, -1, p + len(centres))
            # Explicit caval territory fractions; disconnected branches within a
            # territory use radius-cubed allocation, recorded in the audit.
            share = (
                self.spec.caval_ivc_fraction
                if territory == "ivc"
                else 1 - self.spec.caval_ivc_fraction
                if territory == "svc"
                else 1.0
            )
            root = p < 0
            root_capacity = r[root] ** 3
            s = np.ones(len(c))
            s[root] = share * root_capacity / root_capacity.sum()
            centres.extend(c)
            radii.extend(r)
            parents.extend(p)
            classes.extend([cls] * len(c))
            territories.extend([territory] * len(c))
            shares.extend(s)
            self.audit[territory] = {
                "label": int(label),
                "components": component_audit,
                "source_voxels": len(points),
                "segments": len(c),
                "disconnected_source_components": int(root.sum()),
                "attachment_anchor": attachment
                if len(native_attachment)
                else "heart-centre fallback",
                "territory_flow_fraction": share,
            }
        required = {territory for _, territory in LUMENS.values()}
        self.audit["absent_lumens"] = sorted(required - self.audit.keys())
        self.audit["unmapped_blood_labels"] = [
            {"label": int(key), "name": v.names[key], "status": "unsupported"}
            for key, role in v.parts.items()
            if role in ("left_blood", "right_blood") and v.names[key] not in LUMENS
        ]
        self.audit["native_ownership"] = (
            "Heart-owned labels and roots retain recorded geometry and velocity"
        )

        self.audit["unsupported_regions"] = [
            "Carotid artery L: represented region/wall without a separately segmented lumen",
            "Portal/splenic vein: no recorded portal circulation driver",
        ]
        c, r, p, cls = (
            np.asarray(centres),
            np.asarray(radii),
            np.asarray(parents),
            np.asarray(classes),
        )
        if not len(c):
            raise ValueError("No connected vessel component passes attachment/support gates")
        start = c[np.maximum(p, 0)].copy()
        start[p < 0] = c[p < 0]
        delta = c - start
        length = np.linalg.norm(delta, axis=1)
        direction = delta / np.maximum(length[:, None], 1e-12)
        # Root shells have finite storage and borrow their first daughter's tangent.
        for i in np.flatnonzero(p < 0):
            child = np.flatnonzero(p == i)
            if len(child):
                direction[i] = direction[child[0]]
            length[i] = v.spacing_mm * 0.002
        self.territories = np.asarray(territories)
        # The flow of a segment crosses the lumen section the label volume has at its center, along
        # the vessel axis; neither the shell's equivalent radius nor the chord between shell
        # centers, which zigzags in a wide vessel, is the vessel's.
        lookups = {t: LumenLookup(sdf, lo, v, chest) for t, (sdf, lo) in signed_volumes.items()}
        territory_rows = {t: np.flatnonzero(self.territories == t) for t in lookups}

        def sections(axes, samples):
            area = np.full(len(c), np.nan)
            pixels = []
            for t, lookup in lookups.items():
                rows = territory_rows[t]
                found = lumen_sections(
                    c[rows],
                    axes[rows],
                    np.clip(2 * r[rows], 0.012, 0.06),
                    job.grid.spacing_m,
                    lookup,
                    samples,
                )
                area[rows] = found[0]
                pixels.append((rows[found[1]], found[2], found[3]))
            return area, pixels

        # The axis is the chord of one lumen diameter along the chain (an arc of one equivalent
        # radius of the lumen to each side): the shell centers of a wide vessel scatter about a
        # radius across it, which a chord of that length averages to a few degrees. The first
        # pass measures the lumen with the shell radius as the arc, the second with the lumen's.
        first = chain_directions(p, c, r, r, direction)
        rough, _ = sections(first, False)
        lumen_radius_m = np.where(np.isfinite(rough), np.sqrt(rough / np.pi), r)
        direction = chain_directions(
            p, c, r, np.maximum(lumen_radius_m, v.spacing_mm * 0.001), direction
        )
        section, samples = sections(direction, True)
        for t, rows in territory_rows.items():
            self.audit[t]["section_segments"] = {
                "segments": len(rows),
                "from_label_volume": int(np.isfinite(section[rows]).sum()),
                "shell_equivalent_circle": int((~np.isfinite(section[rows])).sum()),
            }
        # no section is thinner than one voxel of the grid that represents it (a branch finer than
        # the grid is one voxel wide there)
        section = np.maximum(
            np.where(np.isfinite(section), section, np.pi * r**2), job.grid.spacing_m**2
        )
        # The section a segment has is the smaller of its shell's and the lumen's: a shell wider
        # than the lumen (at a root, where the shells are caps) or a thin lumen the label volume
        # has cut would otherwise carry the flow of its radius through a section it does not have.
        # The flow splits at every junction by the cube of that section (children first, a parent
        # at least as wide as its daughters need), and a segment owns voxels within it. Storage,
        # and with it the compliance closure, and the wall excursion stay with the shell radius.
        section_radius = np.minimum(r, np.sqrt(section / np.pi))
        capacity_radius = murray_radii(p, section_radius)
        owning_radius = section_radius
        weights, volume, prefix = conservative_coefficients(
            p, r, length, cls, shares, capacity_radius
        )
        self._prepare_waveforms(job, volume, cls)
        unit = dict(device=job.device, dtype=torch.float32)
        self.cls = torch.tensor(cls, device=job.device).long()
        self.radius, self.weight, self.volume, self.prefix, self.direction = (
            torch.tensor(x, **unit) for x in (r, weights, volume, prefix, direction)
        )
        self.section_area = torch.tensor(section, **unit)
        section_segment = np.concatenate([x[0] for x in samples])
        section_wall = np.concatenate([x[2] for x in samples])
        self.section_segment = torch.tensor(section_segment, device=job.device).long()
        self.section_signed = torch.tensor(section_wall, **unit)
        self.section_count = torch.bincount(self.section_segment, minlength=len(c)).to(
            torch.float32
        )
        # the deepest the lumen of a segment's section lies from its wall: the profile falls from
        # one there to zero at the wall, which for a round lumen is the distance to the axis over
        # the radius and for a flat one is across its thin direction
        deepest = np.full(len(c), np.nan)
        np.fmax.at(deepest, section_segment, section_wall)
        self.section_inscribed = torch.tensor(
            np.where(np.isfinite(deepest) & (deepest > 0), deepest, r), **unit
        )
        self.parent = torch.tensor(p, device=job.device)
        grid = job.grid.world_centres(job.device).reshape(-1, 3)
        wall_parts = ["Aorta", "Inferior vena cava", "Pulmonary artery", "Pulmonary vein"]
        blood_ids = torch.tensor(
            [parts.CHEST_PART_IDS[f"scene:fitted_chest_{side}_blood"] for side in ("left", "right")]
            + [parts.CHEST_PART_IDS["scene:fitted_chest:" + name] for name in wall_parts],
            device=job.device,
        )
        eligible = torch.stack([torch.isin(x.part_id, blood_ids) for x in rasters]).all(0).flatten()
        if excluded_index is not None:
            eligible[excluded_index] = False
        candidate = torch.nonzero(eligible).flatten()
        xyz = grid[candidate].cpu().numpy()
        ct = (xyz @ chest.A + chest.b) * 1000
        ix, valid = v.index(ct)
        label_at = v.labels[tuple(ix.T)]
        index, owner, distance, radial, signed_distance, baseline = [], [], [], [], [], []
        sampled_sdf = []
        offsets, voxel_weights = voxel_quadrature(grid, job.grid.spacing_m, job.grid.rotation)
        offsets_ct = offsets.cpu().numpy() @ chest.A * 1000 / v.spacing_mm
        for _, territory in LUMENS.values():
            if territory not in self.audit or not np.any(self.territories == territory):
                continue
            wall_names = {
                "aorta": "Aorta wall",
                "ivc": "IVC wall",
                "svc": "SVC wall",
                "pulmonary_artery": "Pulmonary artery wall",
                "pulmonary_vein": "Pulmonary vein wall",
            }
            label_ids = [self.audit[territory]["label"]] + [
                key for key, value in v.names.items() if value == wall_names[territory]
            ]
            driven_at = self.driven_source[tuple(ix.T)]
            is_wall = np.isin(label_at, label_ids[1:])
            rows = np.flatnonzero(valid & (driven_at | is_wall) & np.isin(label_at, label_ids))
            if not len(rows):
                self.audit[territory]["active_voxels"] = 0
                continue
            segments = np.flatnonzero(self.territories == territory)
            selected, d, rv = owning_segments(
                xyz[rows], segments, c, start, delta, length, owning_radius
            )
            sdf, sdf_lo = signed_volumes[territory]
            sdf_ix = ix[rows] - sdf_lo
            sdf_valid = ((sdf_ix >= 0) & (sdf_ix < np.array(sdf.shape))).all(1)
            sdf_ix = np.minimum(np.maximum(sdf_ix, 0), np.array(sdf.shape) - 1)
            signed = sdf.at(sdf_ix)
            original_blood = label_at[rows] == self.audit[territory]["label"]
            # Every actual driven lumen voxel remains owned, regardless of the
            # equivalent circular radius. Walls need bounded expansion support.
            support = original_blood | (
                sdf_valid
                & (signed > -(r[selected] * (np.sqrt(1.5) - 1) + 4 * self.spec.interface_width_m))
            )
            rows, selected, d, rv = rows[support], selected[support], d[support], rv[support]
            sample_index = ((ct[rows] - v.origin_mm) / v.spacing_mm - sdf_lo)[
                :, None, :
            ] + offsets_ct[None]
            sampled_sdf.extend(sdf.sample(sample_index))
            signed_distance.extend(signed[support])
            baseline.extend(original_blood[support])
            index.extend(candidate[torch.tensor(rows, device=job.device)].tolist())
            owner.extend(selected)
            distance.extend(d)
            radial.extend(rv / np.maximum(d[:, None], 1e-12))
            self.audit[territory]["active_voxels"] = len(rows)
        self.index = torch.tensor(index, device=job.device, dtype=torch.long)
        self.segment = torch.tensor(owner, device=job.device, dtype=torch.long)
        self.distance = torch.tensor(distance, **unit)
        self.signed_distance = torch.tensor(signed_distance, **unit)
        self.baseline_fraction = torch.tensor(baseline, **unit)
        self.voxel_signed_distance = torch.tensor(np.asarray(sampled_sdf).reshape(-1, 64), **unit)
        self.voxel_weight = voxel_weights.to(**unit)
        self.radial = torch.tensor(np.asarray(radial).reshape(-1, 3), **unit)
        self.vessel_flow = (
            None
            if self.spec.vessel_flow is None
            else PrescribedVesselFlow(
                job,
                chest,
                grid[self.index],
                self.spec.vessel_flow,
                (self.baseline_fraction > 0.5).cpu().numpy(),
            )
        )
        self.metadata = {
            "model": "experimental geodesic-shell pressure-area forest",
            "coverage": self.audit,
            "attachment_gap_limit_m": self.spec.connected_attachment_gap_m,
            "minimum_component_voxels": self.spec.connected_min_component_voxels,
            **(
                {}
                if getattr(self, "closure", None) is None
                else {"compliance_closure": self.closure}
            ),
            "limitations": [
                "Reference lumen shape is preserved; finite-voxel integration "
                "resolves wall excursion.",
                "The flow of a segment is spread over the lumen section of the label volume at its "
                "centre (mean over that section of the profile) along the smoothed vessel axis; "
                "face flux is not resolved.",
                "Area expansion is limited to explicit lumen and vessel-wall ownership.",
                "Unresolved native collar gaps within the declared limit are heuristic bridges.",
                "Fixed approximate centre lines; no resolved CFD or mechanics feedback",
                "Only separately segmented lumens supported; no invented missing anatomy",
                "Analytic forest conservation does not establish voxel flux conservation",
                "Caval IVC/SVC split is explicit heuristic; roots use radius cubed",
            ],
        }
        if self.vessel_flow is not None:
            self.metadata["vessel_flow"] = self.vessel_flow.metadata
            self.metadata["model"] = (
                "experimental geodesic-shell pressure-area forest; axial blood velocity of the "
                "owned vessel voxels from a prescribed vessel-flow-v2 record"
            )

    def _prepare_waveforms(self, job, volume, cls):
        """The prepared waveforms of the forest; with the closure the artery and vein compliance is
        the circulation's own over the volume of the forest (classes 2 and 3)."""
        from cardioforger.imaging.vessel_pulsation import (
            circulation_compliance,
            prepare,
        )

        spec = self.spec
        raw = Path(spec.waveforms).read_bytes()
        central = tuple(spec.connected_distensibility_per_mmhg)
        self.closure = None
        if spec.compliance_closure == "circulation":
            self.closure = circulation_compliance(
                raw, 1e6 * float(volume[cls == 2].sum()), 1e6 * float(volume[cls == 3].sum())
            )
            central = (
                *central[:2],
                self.closure["artery"]["distensibility_per_mmhg"],
                self.closure["vein"]["distensibility_per_mmhg"],
            )
        self.distensibility = central
        document = prepare(
            raw,
            spec.pulsatility_scale,
            tuple(spec.distensibility_per_mmhg),
            central,
            spec.excursion_limit,
            self.closure is not None,
        )
        self.waveforms = ConnectedWaveforms(document, job.device)

    def controls(self):
        return {
            k: torch.tensor(v, device=self.job.device, dtype=torch.float32)
            for k, v in {
                "distensibility_per_mmhg": getattr(
                    self, "distensibility", self.spec.connected_distensibility_per_mmhg
                ),
                "delay_s": (0.0,) * 4,
                "flow_scale": 1.0,
                "pulmonary_flow_scale": self.spec.flow_scale,
                "external_pressure_offset_mmhg": (0.0,) * 4,
                "excursion_limit": self.spec.excursion_limit,
                "interface_width_m": self.spec.interface_width_m,
                "profile_exponent": 2.0,
            }.items()
        }

    def validate_controls(self, controls):
        defaults = self.controls()
        if controls.keys() != defaults.keys():
            raise ValueError("connected controls must match declared keys")
        for key, value in controls.items():
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != defaults[key].shape
                or value.device != defaults[key].device
                or not bool(torch.isfinite(value).all())
            ):
                raise ValueError(f"invalid connected vessel control {key}")
        if (
            not bool((controls["distensibility_per_mmhg"] >= 0).all())
            or bool(controls["pulmonary_flow_scale"] <= 0)
            or not bool((controls["excursion_limit"] > 0) & (controls["excursion_limit"] < 0.5))
            or not bool(
                (controls["interface_width_m"] > 0)
                & (
                    controls["interface_width_m"]
                    <= controls["interface_width_m"].new_tensor(self.spec.interface_width_m)
                )
            )
            or bool(controls["profile_exponent"] <= 0)
        ):
            raise ValueError("invalid connected vessel area/interface/profile bounds")

    def state(self, time_s, controls=None):
        c = self.controls() if controls is None else controls
        area, rate, flow = self.waveforms.sample(time_s, c)
        flow = torch.cat((flow[:2], flow[2:] * c["pulmonary_flow_scale"]))
        signed = flow[self.cls] * torch.where((self.cls == 1) | (self.cls == 3), -1.0, 1.0)
        q_in = self.weight * signed - self.prefix * rate[self.cls]
        q_out = q_in - self.volume * rate[self.cls]
        return {
            "radius": self.radius * area[self.cls].sqrt(),
            "q_in": q_in,
            "q_out": q_out,
            "q_mid": (q_in + q_out) * 0.5,
            "volume_rate": self.volume * rate[self.cls],
            "area_scale": area,
            "area_rate": rate,
        }

    def fraction(self, state, controls):
        displacement = state["radius"][self.segment] - self.radius[self.segment]
        width = controls["interface_width_m"]
        return (
            self.baseline_fraction
            + (
                (
                    torch.sigmoid((self.voxel_signed_distance + displacement[:, None]) / width)
                    - torch.sigmoid(self.voxel_signed_distance / width)
                )
                * self.voxel_weight
            ).sum(-1)
        ).clamp(0, 1)

    def fields(self, time_s, fields, materials, role_indices, velocity, mask, controls=None):
        c = self.controls() if controls is None else controls
        state = self.state(time_s, c)
        segment = self.segment
        radius = state["radius"][segment]
        displacement = radius - self.radius[segment]
        width = c["interface_width_m"]
        fraction = self.fraction(state, c)
        original = fields.reshape(-1, fields.shape[-1])[self.index]
        blood = materials[role_indices["blood"]]
        wall = materials[role_indices.get("vessel_wall", role_indices["soft_tissue"])]
        # Convex lumen/background mixture. Reference-lumen voxels retract from their
        # painted material toward the wall; others fill from theirs toward blood.
        # Where the painted material of a reference-lumen voxel is not blood (prepared
        # surroundings moved with the heart), it stays a bounded mixture instead of
        # extrapolating past the wall to nonpositive relaxation times.
        lumen = self.baseline_fraction[:, None] > 0.5
        background = torch.where(lumen, wall, original)
        target = torch.where(lumen, original, blood)
        mixed = background + (target - background) * fraction[:, None]
        fields = (
            fields.reshape(-1, fields.shape[-1]).index_copy(0, self.index, mixed).reshape_as(fields)
        )
        # Actual distance to the segmented wall, rather than equivalent-circle
        # containment, keeps all original interior blood transporting at reference.
        interior = self.signed_distance + displacement
        deepest = self.section_inscribed + (state["radius"] - self.radius)
        rho = (1 - interior / deepest[segment].clamp_min(width)).clamp(0, 1)
        profile = 1 - rho.pow(c["profile_exponent"])
        numerator = torch.zeros_like(self.radius).scatter_add(0, segment, profile * fraction)
        denominator = torch.zeros_like(self.radius).scatter_add(0, segment, fraction)
        profile_mean = numerator / denominator.clamp_min(1e-12)
        # the mean over the whole lumen section the flow crosses, not over the voxels a segment
        # happens to own (which may all lie by the wall)
        if len(self.section_segment):
            moved = (state["radius"] - self.radius)[self.section_segment]
            rho_section = (
                1 - (self.section_signed + moved) / deepest[self.section_segment].clamp_min(width)
            ).clamp(0, 1)
            section_sum = torch.zeros_like(self.radius).scatter_add(
                0, self.section_segment, 1 - rho_section.pow(c["profile_exponent"])
            )
            profile_mean = torch.where(
                self.section_count > 0,
                section_sum / self.section_count.clamp_min(1),
                profile_mean,
            )
        # Material radial speed is dR/dt * r/R, consistent with area storage.
        radial_speed = (
            0.5
            * state["area_rate"][self.cls[segment]]
            / state["area_scale"][self.cls[segment]]
            * self.distance
            * fraction
        )
        if self.vessel_flow is None:
            section = self.section_area * (state["radius"] / self.radius).square()
            speed = (
                state["q_mid"][segment]
                / section[segment]
                * profile
                / profile_mean[segment].clamp_min(1e-12)
            )
            axial = speed[:, None] * self.direction[segment]
        else:
            # the prescribed record replaces the axial blood velocity of the forest; the
            # pressure-area fields and the radial wall speed above stay the appearance prior
            axial = self.vessel_flow.velocity(time_s)
        value = axial + radial_speed[:, None] * self.radial
        velocity = (
            velocity.reshape(3, -1)
            .index_copy(1, self.index, value.T.to(velocity.dtype))
            .reshape_as(velocity)
        )
        mask = mask.flatten().index_fill(0, self.index, True).reshape_as(mask)
        return fields, velocity, mask
