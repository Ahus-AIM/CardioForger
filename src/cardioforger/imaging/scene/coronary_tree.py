"""Explicit prepared branched coronary geometry attached to native heart triangles."""

import contextlib
import hashlib
import json
import math
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

from cardioforger.anatomy.vascular import VascularNetwork
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene import tubes
from cardioforger.imaging.scene.epicardium import device_positions, epicardial_surface

FORMAT = "prepared-coronary-tree-v1"
FORMAT_V2 = "prepared-coronary-tree-v2"
"""Version 2 adds ``ostia``: connector tubes through the native root wall (see ``paint``)."""
OSTIUM_WALL_PART = "40"
"""Native label 40, the wall of both great-artery roots: the only part an ostium may open."""
OSTIUM_ROOT_PATCH_M = 0.008
"""Radius of the native mesh patch that carries the root end of an ostium connector."""


def _approximation(s):
    """Endpoint-constrained cubic B-spline LS fit, nominal 8 mm knot spacing."""
    s = np.asarray(s)
    if len(s) < 5:
        return np.eye(len(s))
    count = min(max(1, int(np.ceil(s[-1] / 0.008))), len(s) - 3)
    knots = np.r_[np.zeros(4), np.linspace(0, s[-1], count + 1)[1:-1], np.full(4, s[-1])]
    basis = BSpline.design_matrix(s, knots, 3).toarray()
    boundary = np.zeros((basis.shape[1], len(s)))
    boundary[0, 0] = boundary[-1, -1] = 1
    # The fitted values need not pass through interior samples. Endpoints remain exact.
    boundary[1:-1] = np.linalg.pinv(basis[:, 1:-1]) @ (np.eye(len(s)) - basis @ boundary)
    return basis @ boundary


def _rigid(reference, moved, weight):
    ref_centre = (weight[..., None] * reference).sum(1)
    new_centre = (weight[..., None] * moved).sum(1)
    x, y = reference - ref_centre[:, None], moved - new_centre[:, None]
    covariance = x.transpose(1, 2) @ (weight[..., None] * y)
    u, _, vh = torch.linalg.svd(covariance)
    sign = torch.ones((len(u), 3), dtype=u.dtype, device=u.device)
    sign[:, -1] = torch.linalg.det(u @ vh)
    return (u * sign[:, None, :]) @ vh, ref_centre, new_centre


OSTIUM_NEIGHBOURHOOD_M = 0.004
ROOT_BLOOD_PARTS = ("scene:fitted_chest_left_blood",)
"""Part of the blood of the aortic root once the layered anatomy has relabelled it from the
ventricle's lumen (class 2830): the ostium neighbourhood is the root's blood by either name."""


def _near_mask(part_id, grid, ident, reach_m):
    """Voxels within ``reach_m`` (chebyshev, separable) of voxels holding ``ident``."""
    if not bool((part_id == ident).any()):
        return torch.zeros_like(part_id, dtype=torch.bool)
    radius = max(1, math.ceil(reach_m / grid.spacing_m))
    x = (part_id == ident).to(torch.float16)[None, None]
    for axis in range(3):
        kernel = [1, 1, 1]
        kernel[axis] = 2 * radius + 1
        padding = [0, 0, 0]
        padding[axis] = radius
        x = torch.nn.functional.max_pool3d(x, tuple(kernel), stride=1, padding=tuple(padding))
    return x[0, 0] > 0


def ostium_neighbourhood(part_id, grid, ids):
    """Voxels within ``OSTIUM_NEIGHBOURHOOD_M`` of the aortic root's blood: the native lumen of the
    ventricle (``lumen:LV``, the root's blood in a mesh without the relabel) and the root blood
    class of the layered anatomy (``ROOT_BLOOD_PARTS``). Only here may an ostium open the root
    wall."""
    near = _near_mask(part_id, grid, ids["lumen:LV"], OSTIUM_NEIGHBOURHOOD_M)
    for name in ROOT_BLOOD_PARTS:
        near |= _near_mask(part_id, grid, ids[name], OSTIUM_NEIGHBOURHOOD_M)
    return near


class CoronaryTreeLayer(tubes.TubeSceneLayer):
    name = "coronary_arteries"
    part_names = mesh_parts.CORONARY_PART_NAMES
    writable_lumen = ("background", "60", "61", "scene:epicardial_fat", "scene:pericardial_fluid")
    writable_wall = writable_lumen
    paint_step_m = 0.00025
    interface_step_m = 0.0005
    ring_points = 16

    @classmethod
    def build(cls, parts, reference_positions, spec_path):
        path = Path(spec_path)
        spec = json.loads(path.read_text())
        required = {
            "format",
            "network",
            "network_sha256",
            "reference_sha256",
            "plaque",
            "provenance",
        }
        if spec.get("format") == FORMAT_V2:
            required = required | {"ostia"}
        if set(spec) != required or spec["format"] not in (FORMAT, FORMAT_V2):
            raise ValueError("Invalid prepared coronary-tree recipe")
        network_path = Path(spec["network"])
        if not network_path.is_absolute():
            network_path = path.parent / network_path
        if hashlib.sha256(network_path.read_bytes()).hexdigest() != spec["network_sha256"]:
            raise ValueError("Prepared coronary network identity differs")
        network = VascularNetwork.load(network_path)
        reference = device_positions(reference_positions, parts.cells.device)
        fingerprint = hashlib.sha256(reference.cpu().numpy().tobytes()).hexdigest()
        if fingerprint != spec["reference_sha256"]:
            raise ValueError("Coronary tree reference nodes differ from this heart")
        return cls.from_network(parts, reference, spec, network)

    @classmethod
    def from_network(cls, parts, reference_positions, spec, network):
        """Layer of an in-memory network and recipe (``spec`` as in ``build``; the network and
        reference identities are the caller's; used by the file-free composition entry point)."""
        if network.metadata.get("geometry_screen", {}).get("status") != "verified_limited":
            raise ValueError("Coronary tree requires its recorded geometry screen")
        reference = device_positions(reference_positions, parts.cells.device)
        self = cls()
        self.spec, self.network = spec, network
        self.mesh_identity, self.node_count = parts.mesh_identity, parts.node_count
        self.surface = epicardial_surface(parts, reference)
        vertices = torch.unique(self.surface.triangles)
        ref_surface = reference[vertices]
        tree = cKDTree(ref_surface.cpu().numpy())
        self.tubes, self.attach, self.edges, self.smoothers = [], [], [], []
        for edge in network.segments.values():
            if edge.kind != "coronary_artery" or "takeoff" in edge.id:
                continue
            p = torch.as_tensor(edge.points_m, dtype=torch.float64, device=reference.device)
            distance, indices = tree.query(p.cpu().numpy(), k=min(128, len(vertices)))
            indices = vertices[torch.as_tensor(indices, device=reference.device)]
            h = np.maximum(distance[:, -1:] * 1.05, 0.008)
            q = np.minimum(distance / h, 1)
            weight = (1 - q) ** 4 * (4 * q + 1)
            weight = torch.as_tensor(weight / weight.sum(1, keepdims=True), device=reference.device)
            self.attach.append((indices, weight, reference[indices]))
            s = torch.cat(
                (p.new_zeros(1), torch.linalg.vector_norm(p[1:] - p[:-1], dim=1).cumsum(0))
            )
            self.smoothers.append(torch.as_tensor(_approximation(s.cpu().numpy()), device=p.device))
            radius = torch.as_tensor(edge.radius_m, dtype=torch.float64, device=reference.device)
            self.tubes.append(
                tubes.Tube(
                    edge.id,
                    "scene:coronary_lumen",
                    "scene:coronary_wall",
                    p,
                    s,
                    radius,
                    edge.wall_m,
                )
            )
            self.edges.append(edge)
        self.ostial, self.ostial_attach, self.ostial_smoothers = [], [], []
        for entry in spec.get("ostia", ()):
            if set(entry) != {
                "segment",
                "points_m",
                "radius_m",
                "wall_m",
                "opens",
                "last_root_sample",
            }:
                raise ValueError("Invalid coronary ostium entry")
            if entry["opens"] != "aortic_root_wall":
                raise ValueError("An ostium may open only the aortic root wall")
            if entry["segment"] not in {e.id for e in network.segments.values()}:
                raise ValueError("Coronary ostium names an unknown segment")
            p = torch.as_tensor(entry["points_m"], dtype=torch.float64, device=reference.device)
            if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
                raise ValueError("Coronary ostium needs at least two 3-vector points")
            distance, indices = tree.query(p.cpu().numpy(), k=min(128, len(vertices)))
            indices = vertices[torch.as_tensor(indices, device=reference.device)]
            h = np.maximum(distance[:, -1:] * 1.05, 0.008)
            q = np.minimum(distance / h, 1)
            weight = (1 - q) ** 4 * (4 * q + 1)
            weight = torch.as_tensor(weight / weight.sum(1, keepdims=True), device=reference.device)
            s = torch.cat(
                (p.new_zeros(1), torch.linalg.vector_norm(p[1:] - p[:-1], dim=1).cumsum(0))
            )
            self.ostial_attach.append((indices, weight, reference[indices]))
            self.ostial_smoothers.append(
                torch.as_tensor(_approximation(s.cpu().numpy()), device=p.device)
            )
            radius = torch.full(
                (len(p),), float(entry["radius_m"]), dtype=torch.float64, device=reference.device
            )
            self.ostial.append(
                tubes.Tube(
                    entry["segment"] + ":ostium",
                    "scene:coronary_lumen",
                    "scene:coronary_wall",
                    p,
                    s,
                    radius,
                    float(entry["wall_m"]),
                )
            )
        self.plaque = {}
        for lesion in spec["plaque"]:
            if set(lesion) != {"vessel", "start_m", "length_m", "thickness_m"}:
                raise ValueError("Plaque needs vessel, start_m, length_m and thickness_m")
            start, length, thickness = (
                float(lesion[k]) for k in ("start_m", "length_m", "thickness_m")
            )
            rows = [e for e in self.edges if e.vessel == lesion["vessel"]]
            if (
                not rows
                or not np.isfinite([start, length, thickness]).all()
                or start < 0
                or min(length, thickness) <= 0
            ):
                raise ValueError("Invalid coronary plaque location or dimensions")
            total = max(e.start_m + e.length_m for e in rows)
            if start + length > total:
                raise ValueError("Coronary plaque exceeds the vessel or closes its lumen")
            for edge in rows:
                low = max(start, edge.start_m)
                high = min(start + length, edge.start_m + edge.length_m)
                if high > low:
                    station = np.r_[
                        0.0, np.linalg.norm(np.diff(edge.points_m, axis=0), axis=1).cumsum()
                    ]
                    local_stations = np.r_[
                        low - edge.start_m,
                        station[(station > low - edge.start_m) & (station < high - edge.start_m)],
                        high - edge.start_m,
                    ]
                    if thickness >= np.interp(local_stations, station, edge.radius_m).min():
                        raise ValueError("Coronary plaque closes its local lumen")
                    self.plaque.setdefault(edge.id, []).append(
                        (low - edge.start_m, high - edge.start_m, thickness)
                    )
        self.identity = tubes.digest(
            {
                "layer": self.name,
                "spec": spec,
                "mesh": parts.mesh_identity,
                "motion": "local-patch128-wendland-spline8mm-v1",
            }
        )
        return self

    def _root_patches(self, source):
        """Per ostium the native mesh nodes (all of them, not only the epicardium) within
        ``OSTIUM_ROOT_PATCH_M`` of the root end of its connector at the source frame, with
        Wendland weights: ``(indices, weights, source positions)``. The root end lies on the wall of
        the aortic root, which moves with the native mesh and not with the pericardial complex."""
        patches = []
        for control in self.ostial_source:
            distance = torch.linalg.vector_norm(source - control[-1], dim=1)
            indices = torch.nonzero(distance < OSTIUM_ROOT_PATCH_M)[:, 0]
            if not len(indices):
                indices = torch.argmin(distance)[None]
            q = (distance[indices] / OSTIUM_ROOT_PATCH_M).clamp(max=1.0)
            weight = (1 - q) ** 4 * (4 * q + 1)
            weight = (
                weight / weight.sum() if float(weight.sum()) > 0 else torch.ones_like(q) / len(q)
            )
            patches.append((indices, weight[None], source[indices][None]))
        return patches

    def bind_anatomy(self, anatomy):
        """Keep coronary tubes in the same moving fat envelope as their prepared owner."""
        source = device_positions(anatomy._source_positions(), self.device)
        self.source_controls = self._local_controls(SimpleNamespace(positions_m=source))
        self.ostial_source = self._ostial_local(SimpleNamespace(positions_m=source))
        self.ostial_root_patch = self._root_patches(source)
        self.anatomy = anatomy
        identity = {
            "coronary": self.identity,
            "anatomy": anatomy.model.identity,
            "motion": "shared-envelope-spline8mm-v1",
            "ostium_root_end": f"native-patch-{OSTIUM_ROOT_PATCH_M}-v1",
            "surroundings_motion": anatomy.surroundings_motion,
        }
        yielding = tuple(getattr(anatomy, "yielding_part_names", ()))
        if yielding:  # a layered (v2) anatomy: its fitted vessels yield to the attached tree
            self.writable_lumen = self.writable_wall = (*self.writable_lumen, *yielding)
            identity["vessels_yield"] = list(yielding)
        self.identity = tubes.digest(identity)

    def scatterers(self, density_per_mm3, seed):
        cloud = super().scatterers(density_per_mm3, seed)
        cloud.rf_record_radius_bound = self.rf_record_radius_bound
        return cloud

    def rf_record_radius_bound(self, frames, origin, selection=None, *, motion_reach=None):
        """Certify all coronary cloud/interface vertices without constructing them.

        A bound never replaces the exact RF radius. The consumer may skip this
        provider only after another source actually attained a larger radius.
        ``motion_reach`` is a fresh per-query bound on the complete frame window.
        """
        if not hasattr(self, "anatomy") or not hasattr(self, "source_controls"):
            return None
        motion = self.anatomy.motion
        if motion is None:
            reach = 0.0
        elif motion_reach is not None:
            reach = motion_reach(motion)
        elif hasattr(motion, "forward_reach_m"):
            reach = max((motion.forward_reach_m(frame.positions_m) for frame in frames), default=0)
        else:
            return None
        if reach is None or not math.isfinite(reach) or reach < 0:
            return None
        # Cache only static reference algebra, bound to actual tensor mutation
        # counters and origin identity. No moving pose or per-frame radius is cached.
        tensors = (*self.source_controls, *self.smoothers, *(tube.radius for tube in self.tubes))
        key = None
        if isinstance(origin, torch.Tensor):
            with contextlib.suppress(RuntimeError):
                key = (
                    id(origin),
                    origin._version,
                    tuple((id(value), value._version) for value in tensors),
                    tuple(tube.wall_m for tube in self.tubes),
                )
        old = getattr(self, "_rf_reference_bound", None)
        if key is not None and old is not None and old[0]() is origin and old[1] == key:
            rows, padding = old[2:]
        else:
            camera = torch.as_tensor(origin, device=self.device, dtype=torch.float64)
            bounds = []
            for source, smoother, tube in zip(
                self.source_controls, self.smoothers, self.tubes, strict=True
            ):
                if len(source) > 65536 or smoother.shape != (len(source), len(source)):
                    return None
                mean = source.mean(0)
                residual = source - mean - smoother @ (source - mean)
                row_error = (1 - smoother.sum(1)).abs()
                # fitted = S source + (I-S)(source-mean) R + row_sum(I-S) new_mean + S displacement.
                # SVD rotation norm<=2 is deliberately loose. Uniform Catmull- Rom (including
                # extrapolated endpoints) has Lebesgue bound1.25.
                intercept = (
                    (smoother @ source - camera).norm(dim=1)
                    + 2 * residual.norm(dim=1)
                    + row_error * mean.norm()
                )
                slope = smoother.abs().sum(1) + row_error
                # Minimal-frame rotation has norm<6 even near the antipodal
                # clamp; two transverse unit vectors therefore give offset<=12r.
                offset = 12 * (tube.radius.max() + tube.wall_m)
                bounds.append(
                    torch.stack(
                        (1.25 * intercept.max() + offset, 1.25 * slope.max(), source.abs().max())
                    )
                )
            rows = torch.stack(bounds).detach().cpu().tolist()
            # Tube interfaces retain zero padding up to the native node count.
            padding = float(camera.norm())
            if key is not None:
                self._rf_reference_bound = (weakref.ref(origin), key, rows, padding)
        if any(
            not all(math.isfinite(v) for v in row) or row[1] > 125 or row[2] > 10 for row in rows
        ):
            return None
        bound = max([padding, *(a + b * reach for a, b, _ in rows)])
        if not math.isfinite(bound):
            return None
        # Outward margin dominates FP64 spline/SVD/normal-frame roundoff for
        # the bounded real-world model; non-anatomical scales use the fallback.
        if bound > 10:
            return None
        return math.nextafter(bound + 1e-6, math.inf)

    RECENT_CONTROL_FRAMES = 8

    def controls(self, frame):
        """Control points for one saved frame; the last few frames are kept.

        Interfaces, painting, scatterer motion and acquisition-window checks all ask for the same
        saved frame, so each is fitted once while it is recent. Only a frame carrying its source
        identity is retained, and only for the same vertex array.
        """
        identity = getattr(frame, "source_identity", None)
        if identity is None:
            return self._controls(frame)
        recent = self.__dict__.setdefault("_recent_controls", {})
        key = (float(frame.time_s), identity)
        held = recent.get(key)
        if held is not None and held[0] is frame.positions_m:
            return held[1]
        result = self._controls(frame)
        recent.pop(key, None)
        recent[key] = (frame.positions_m, result)
        while len(recent) > self.RECENT_CONTROL_FRAMES:
            del recent[next(iter(recent))]
        return result

    def _controls(self, frame):
        if not hasattr(self, "anatomy"):
            return self._local_controls(frame)
        motion = self.anatomy.motion
        if motion is None:
            return self.source_controls
        positions = device_positions(frame.positions_m, self.device)
        result = []
        for source, smoother in zip(self.source_controls, self.smoothers, strict=True):
            moved = motion.forward(source, positions)
            uniform = source.new_full((1, len(source)), 1 / len(source))
            rotation, old, new = _rigid(source[None], moved[None], uniform)
            rigid = (source - old[0]) @ rotation[0] + new[0]
            fitted = rigid + smoother @ (moved - rigid)
            fitted[0], fitted[-1] = moved[0], moved[-1]
            result.append(fitted)
        return result

    def _local_controls(self, frame):
        positions = device_positions(frame.positions_m, self.device)
        result = []
        for tube, (indices, weight, reference), smoother in zip(
            self.tubes, self.attach, self.smoothers, strict=True
        ):
            rotation, old_centre, new_centre = _rigid(reference, positions[indices], weight)
            p = tube.control_ref
            moved = ((p - old_centre)[:, None] @ rotation)[:, 0] + new_centre
            # Subtract a vessel-wide rigid motion before fitting deformation; this
            # preserves exact rigid transforms even when reference geometry is not a spline.
            uniform = p.new_full((1, len(p)), 1 / len(p))
            r, old, new = _rigid(p[None], moved[None], uniform)
            rigid = (p - old[0]) @ r[0] + new[0]
            fitted = rigid + smoother @ (moved - rigid)
            # Shared endpoints are computed from identical local patches, independent of edge.
            fitted[0], fitted[-1] = moved[0], moved[-1]
            result.append(fitted)
        return result

    def _ostial_local(self, frame):
        positions = device_positions(frame.positions_m, self.device)
        result = []
        for tube, (indices, weight, reference), smoother in zip(
            self.ostial, self.ostial_attach, self.ostial_smoothers, strict=True
        ):
            rotation, old_centre, new_centre = _rigid(reference, positions[indices], weight)
            p = tube.control_ref
            moved = ((p - old_centre)[:, None] @ rotation)[:, 0] + new_centre
            uniform = p.new_full((1, len(p)), 1 / len(p))
            r, old, new = _rigid(p[None], moved[None], uniform)
            rigid = (p - old[0]) @ r[0] + new[0]
            fitted = rigid + smoother @ (moved - rigid)
            fitted[0], fitted[-1] = moved[0], moved[-1]
            result.append(fitted)
        return result

    def ostial_controls(self, frame):
        """Connector control points of one frame, moved like the coronary tubes, except that the
        root end follows the native mesh: the pericardial transport is defined for the sac band
        around the epicardium, and a root end outside that band was left where it was while the
        root moved by up to 8 mm (853, 8 December 2026), so the connector no longer reached the
        root's blood. The correction is zero at the tube's end and grows linearly with the arc
        length to the root end, which is placed by the rigid motion of the native patch."""
        if not hasattr(self, "anatomy") or self.anatomy.motion is None:
            if hasattr(self, "anatomy"):
                return self.ostial_source
            return self._ostial_local(frame)
        positions = device_positions(frame.positions_m, self.device)
        result = []
        for source, smoother, (indices, weight, reference) in zip(
            self.ostial_source, self.ostial_smoothers, self.ostial_root_patch, strict=True
        ):
            moved = self.anatomy.motion.forward(source, positions)
            uniform = source.new_full((1, len(source)), 1 / len(source))
            rotation, old, new = _rigid(source[None], moved[None], uniform)
            rigid = (source - old[0]) @ rotation[0] + new[0]
            fitted = rigid + smoother @ (moved - rigid)
            fitted[0], fitted[-1] = moved[0], moved[-1]
            patch_rotation, patch_old, patch_new = _rigid(
                reference, positions[indices][None], weight
            )
            root = (source[-1] - patch_old[0]) @ patch_rotation[0] + patch_new[0]
            arc = torch.cat(
                (
                    source.new_zeros(1),
                    torch.linalg.vector_norm(source[1:] - source[:-1], dim=1).cumsum(0),
                )
            )
            fitted = fitted + (arc / arc[-1])[:, None] * (root - fitted[-1])
            result.append(fitted)
        return result

    def paint(self, part_id, grid, frame):
        """Paint the tubes, then open the aortic root wall at each ostium.

        The connector of an ostium is the straight course from the root lumen through the root
        wall to the start of the coronary tube. It writes the coronary lumen only over native
        label 40 that lies within ``OSTIUM_NEIGHBOURHOOD_M`` of the aortic root lumen, so the
        lumen passes through the root wall at the ostium and nowhere else; myocardium, chambers
        and valves are never writable.
        """
        out, counts = super().paint(part_id, grid, frame)
        if not self.ostial:
            return out, counts
        ids = mesh_parts.part_ids()
        wall = ids[OSTIUM_WALL_PART]
        items = []
        for tube, control in zip(self.ostial, self.ostial_controls(frame), strict=True):
            poly, radius = tube.sample(control, tube.dense(self.paint_step_m))
            items.append(tubes.PaintItem(poly, radius, tube.wall_m, ids[tube.lumen_part], 0))
        near = ostium_neighbourhood(out, grid, ids)
        sentinel = -1
        hidden = (out == wall) & ~near
        out = torch.where(hidden, torch.full_like(out, sentinel), out)
        out, by_id = tubes.paint_tubes(
            out,
            grid,
            items,
            torch.tensor([wall], dtype=out.dtype, device=out.device),
            torch.empty(0, dtype=out.dtype, device=out.device),
            self.device,
            margin_backend=self.margin_backend,
        )
        out = torch.where(out == sentinel, torch.full_like(out, wall), out)
        lumen = "scene:coronary_lumen"
        counts[lumen] = counts.get(lumen, 0) + int(by_id.get(ids[lumen], 0))
        return out, counts

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "spec": self.spec,
            "parts": list(self.part_names),
            "tubes": self.tube_summary(),
            "branches": [
                {
                    "segment": e.id,
                    "vessel": e.vessel,
                    "upstream": e.upstream,
                    "downstream": e.downstream,
                }
                for e in self.edges
            ],
            "geometry_screen": self.network.metadata["geometry_screen"],
            "motion": (
                (
                    "shared prepared-anatomy transport and endpoint-constrained approximating "
                    "B-spline deformation; fixed radius; no vessel mechanics or flow"
                )
                if hasattr(self, "anatomy")
                else (
                    "local rigid tissue patches and endpoint-constrained approximating B-spline "
                    "motion; fixed radius; no vessel mechanics or flow"
                )
            ),
        }
