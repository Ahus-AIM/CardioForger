"""Heart-attached motion of the prepared surroundings (imaging only, CUDA).

This module transports that prepared material with the heart. The driver is the
saved displacement of the native epicardial vertices relative to the pinned
source frame, ``u_i = x_i(t) - X_i``. It is extended to space on a coarse grid
in native coordinates by normalized Gaussian convolution, blending a fine
(``attached_sigma_mm``) and a broad (``far_sigma_mm``) scale, and multiplied by
a static weight field ``w``:

* ``w = 1`` inside the outer pericardial surface (native footprint, epicardial
  fat, fluid film, sac): attached material moves with the local epicardium;
* outside it, ``w`` tapers to 0 over ``drag_mm`` (cosine) so mediastinum, lung
  and great-vessel surroundings are dragged progressively less;
* fixed chest structures (bone, chest-wall muscle/skin/body soft tissue, air,
  abdominal organs, trachea/oesophagus) are anchors: ``w`` rises from 0 at an
  anchor over ``anchor_mm``. Attached material keeps ``w = 1`` even beside an
  anchor, so the sac slides along the chest wall instead of being pinned.

Ownership queries pull current points back, ``X = x + V(x)``, with the inverse
field ``V = -U(x + V)`` solved on demand per frame on the motion grid (fixed point);
scatterers and interface vertices move forward, ``x = X + U(X)``.
Each frame records the field's maximum displacement, the minimum Jacobian
determinant and the folded (det <= 0) fraction of the moving support outside
the source-pose heart footprint (which the moving native raster owns). Folding
concentrates where attached pericardium abuts an anchor: a declared sliding
contact, sampled by the pull-back without holes. Declared simplifications: the
heart slides inside the real sac, which moves less than the epicardium; here
everything inside the sac follows the local epicardial displacement. No
mechanics, saved state, prepared array or fitted chest changes; this is a
rendering transport, not a contact model.
"""

import hashlib
import math
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

VERSION = "heart-attached-surroundings-v1"


@dataclass(frozen=True)
class MotionSpec:
    grid_mm: float = 2.0
    attached_sigma_mm: float = 4.0
    far_sigma_mm: float = 12.0
    far_blend: float = 0.05
    drag_mm: float = 20.0
    anchor_mm: float = 8.0
    margin_mm: float = 36.0
    iterations: int = 3

    def __post_init__(self):
        values = asdict(self)
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Finite heart-motion parameters required")
        if not 0.5 <= self.grid_mm <= 4 or self.attached_sigma_mm < self.grid_mm:
            raise ValueError("Motion grid 0.5-4 mm with sigma at least one grid cell")
        if self.far_sigma_mm < self.attached_sigma_mm or not 0 < self.far_blend <= 1:
            raise ValueError("Broad scale must not be finer than the attached scale")
        if self.drag_mm <= 0 or self.anchor_mm <= 0 or self.margin_mm < self.drag_mm:
            raise ValueError("Positive drag/anchor ramps inside the grid margin required")
        if self.iterations not in (1, 2, 3, 4, 5):
            raise ValueError("Use 1-5 inverse fixed-point iterations")


def _taper(t):
    """1 at t <= 0, 0 at t >= 1, cosine in between."""
    return 0.5 * (1 + np.cos(np.pi * np.clip(t, 0, 1)))


def _gaussian_kernel(sigma_cells, *, device, dtype):
    radius = max(1, math.ceil(3 * sigma_cells))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (x / sigma_cells) ** 2)
    return kernel / kernel.sum()


def trilinear_corners(points, origin, spacing, shape, device):
    """Corner indices (N, 8) and trilinear weights (N, 8) of ``points`` on a regular grid;
    corners outside the grid carry weight zero (shared by the heart-motion and the pericardial
    transport grids)."""
    q = ((points - origin) / spacing).float()
    n = torch.tensor(shape, device=device)
    base = torch.floor(q).long()
    frac = q - base
    corners, weights = [], []
    for offset in np.ndindex(2, 2, 2):
        o = torch.tensor(offset, device=device)
        cell = base + o
        valid = ((cell >= 0) & (cell < n)).all(-1)
        w = torch.where(o.bool(), frac, 1 - frac).prod(-1) * valid
        cell = torch.minimum(cell.clamp_min(0), n - 1)
        corners.append((cell[:, 0] * n[1] + cell[:, 1]) * n[2] + cell[:, 2])
        weights.append(w)
    return torch.stack(corners, 1), torch.stack(weights, 1)


def _blur(volume, kernel):
    """Separable normalized Gaussian on (C, D, H, W), zero outside the grid."""
    if volume.is_cuda:
        from .heart_motion_cuda import blur, eligible

        if eligible(volume, kernel):
            return blur(volume, kernel)
    radius = len(kernel) // 2
    out = volume[:, None]
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = len(kernel)
        padding = [0, 0, 0]
        padding[axis] = radius
        out = F.conv3d(out, kernel.reshape(shape), padding=tuple(padding))
    return out[:, 0]


class HeartAttachedMotion:
    """Per-frame displacement of prepared surroundings; native coordinates, metres."""

    def __init__(self, source_positions, driver_ids, weight, origin_m, spec, summary):
        self.spec = spec
        self.device = weight.device
        self.driver_ids = torch.as_tensor(driver_ids, device=self.device, dtype=torch.long)
        self._driver_max = int(np.max(driver_ids))
        self.source = torch.as_tensor(
            np.asarray(source_positions)[np.asarray(driver_ids)],
            device=self.device,
            dtype=torch.float64,
        )
        self.weight = weight.float()
        self.origin = torch.as_tensor(origin_m, device=self.device, dtype=torch.float64)
        self.spacing = spec.grid_mm * 1e-3
        self.shape = tuple(weight.shape)
        self.summary = summary
        self._source_digest = hashlib.sha256(
            np.ascontiguousarray(source_positions, dtype=np.float64).tobytes()
        ).hexdigest()
        self._fields = OrderedDict()
        self.audited = self.weight > 0
        self._audit_index = None
        self.audit = {
            "frames": 0,
            "max_displacement_mm": 0.0,
            "min_jacobian": 1.0,
            "max_folded_support_fraction": 0.0,
        }
        # Source driver cells are fixed: splat weights are computed once.
        self._corners, self._splat = self._trilinear(self.source)
        den = torch.zeros(math.prod(self.shape), device=self.device, dtype=torch.float32)
        den.index_add_(0, self._corners.flatten(), self._splat.flatten())
        den = den.reshape(1, *self.shape)
        self._nodes = None
        self._fine_kernel = _gaussian_kernel(
            spec.attached_sigma_mm / spec.grid_mm, device=den.device, dtype=den.dtype
        )
        self._broad_kernel = _gaussian_kernel(
            spec.far_sigma_mm / (2 * spec.grid_mm), device=den.device, dtype=den.dtype
        )
        self._den = _blur(den, self._fine_kernel)[0] + spec.far_blend * self._broad(den)[0]
        self._supported = self._den > 1e-12
        self._normalizer = self._den.clamp_min(1e-12)
        # Bounding box of moving material in source coordinates (support dilated by the grid).
        rows = torch.nonzero(self.weight > 0)
        if len(rows):
            low = self.origin + rows.amin(0).double() * self.spacing
            high = self.origin + rows.amax(0).double() * self.spacing
            self.support_bounds_m = (low.cpu().numpy(), high.cpu().numpy())
        else:
            self.support_bounds_m = None

    @classmethod
    def build(cls, source_positions, driver_ids, classify, *, device, spec=None):
        """``classify(points_m) -> (footprint, attached, anchored)`` bool tensors on ``device``.

        ``footprint`` is the source-pose native heart (owned by the moving native
        raster, excluded from the fold audit); ``attached`` contains it.
        """
        spec = MotionSpec() if spec is None else spec
        source_positions = np.asarray(source_positions, dtype=np.float64)
        driver_ids = np.asarray(driver_ids, dtype=np.int64)
        if source_positions.ndim != 2 or source_positions.shape[1] != 3:
            raise ValueError("Source positions must be (N, 3) metres")
        if not len(driver_ids) or not np.isfinite(source_positions[driver_ids]).all():
            raise ValueError("Finite epicardial driver vertices required")
        drivers = source_positions[driver_ids]
        h = spec.grid_mm * 1e-3
        low = drivers.min(0) - spec.margin_mm * 1e-3
        high = drivers.max(0) + spec.margin_mm * 1e-3
        shape = tuple(int(n) for n in np.ceil((high - low) / h) + 1)
        index = np.indices(shape, dtype=np.float64).reshape(3, -1).T
        points = torch.as_tensor(low + index * h, device=device)
        footprint, attached, anchored = classify(points)
        attached = (attached | footprint).reshape(shape).cpu().numpy()
        anchored = anchored.reshape(shape).cpu().numpy() & ~attached
        outside = distance_transform_edt(~attached) * spec.grid_mm
        anchor = (
            distance_transform_edt(~anchored) * spec.grid_mm
            if anchored.any()
            else np.full(shape, np.inf)
        )
        weight = _taper(outside / spec.drag_mm) * (1 - _taper(anchor / spec.anchor_mm))
        weight[attached] = 1.0
        # The grid margin must contain the whole support: zero padding outside.
        border = np.zeros(shape, bool)
        border[[0, -1], :, :] = border[:, [0, -1], :] = border[:, :, [0, -1]] = True
        if (weight[border] > 0).any():
            raise ValueError("Heart-attached motion support reaches the motion grid border")
        summary = {
            "version": VERSION,
            "spec": asdict(spec),
            "driver": "outer native tissue vertices (epicardium, valve/root/stub blocks), "
            "displacement from the pinned source frame",
            "driver_vertices": len(driver_ids),
            "grid_shape": list(shape),
            "attached_ml": float(attached.sum() * spec.grid_mm**3 / 1000),
            "moving_support_ml": float((weight > 0).sum() * spec.grid_mm**3 / 1000),
            "anchored_cells_in_grid": int(anchored.sum()),
        }
        weight = torch.as_tensor(weight, device=device, dtype=torch.float32)
        motion = cls(source_positions, driver_ids, weight, low, spec, summary)
        motion.anchor_distance_mm = torch.as_tensor(
            np.minimum(anchor, 1e6), device=device, dtype=torch.float32
        )
        motion.audited = (weight > 0) & ~footprint.reshape(shape)
        motion._audit_index = None
        return motion

    def _trilinear(self, points):
        return trilinear_corners(points, self.origin, self.spacing, self.shape, self.device)

    def _key(self, positions):
        """Content key of one geometry; repeated queries with the same object reuse it.

        A strided checksum guards the identity shortcut against in-place reuse of
        one vertex buffer for another frame.
        """
        probe = positions[::37]
        probe = float(probe.sum()) if isinstance(probe, torch.Tensor) else float(np.sum(probe))
        last = getattr(self, "_last_key", None)
        if last is not None and last[0] is positions and last[2] == probe:
            return last[1]
        array = positions
        if isinstance(array, torch.Tensor):
            array = array.detach().double().cpu().numpy()
        array = np.ascontiguousarray(array, dtype=np.float64)
        key = hashlib.blake2b(array, digest_size=16).hexdigest()
        self._last_key = (positions, key, probe)
        return key

    def _broad(self, volume):
        """Broad-scale blur on a 2x coarser grid, trilinearly restored (smooth term only)."""
        coarse = F.avg_pool3d(volume[None], 2, ceil_mode=True)[0]
        coarse = _blur(coarse, self._broad_kernel)
        return F.interpolate(coarse[None], size=self.shape, mode="trilinear")[0]

    def field(self, positions):
        """Return the audited displacement and its inverse for one geometry frame."""
        return self._field(positions, with_inverse=True)

    def _field(self, positions, *, with_inverse):
        key = self._key(positions)
        cached = self._fields.get(key)
        if cached is not None:
            self._fields.move_to_end(key)
            if with_inverse and not isinstance(cached.inverse, torch.Tensor):
                inverse = self._inverse_displacement(cached)
                if inverse.is_cuda:
                    # Eager fields become visible after the synchronous audit.
                    # Publish a lazy inverse with the same cross-stream readiness.
                    torch.cuda.current_stream(self.device).synchronize()
                cached.inverse = inverse
            return cached
        displacement = self._forward_displacement(positions)
        if with_inverse:
            displacement.inverse = self._inverse_displacement(displacement)
        magnitude = self._record(displacement)
        displacement.reach_m = magnitude * 1e-3 + self.spacing
        self._fields[key] = displacement
        while len(self._fields) > 8:
            self._fields.popitem(last=False)
        return displacement

    def _forward_displacement(self, positions):
        if isinstance(positions, torch.Tensor):
            current = positions.detach().to(device=self.device, dtype=torch.float64)
        else:
            current = torch.as_tensor(np.array(positions, dtype=np.float64), device=self.device)
        if current.ndim != 2 or current.shape[1] != 3 or len(current) <= self._driver_max:
            raise ValueError("Frame positions do not cover the motion driver vertices")
        u = (current[self.driver_ids] - self.source).float()
        num = torch.zeros((3, math.prod(self.shape)), device=self.device, dtype=torch.float32)
        flat, w = self._corners.flatten(), self._splat.reshape(-1, 8)
        for axis in range(3):
            num[axis].index_add_(0, flat, (w * u[:, axis : axis + 1]).flatten())
        num = num.reshape(3, *self.shape)
        s = self.spec
        fine = _blur(num, self._fine_kernel)
        mean = (fine + s.far_blend * self._broad(num)) / self._normalizer
        mean = torch.where(self._supported, mean, 0.0)
        displacement = (mean * self.weight)[None]
        return displacement

    def _inverse_displacement(self, displacement):
        """Solve x + V(x) for the source point on the same motion grid."""
        if self._nodes is None:
            index = torch.meshgrid(
                *[torch.arange(n, device=self.device, dtype=torch.float64) for n in self.shape],
                indexing="ij",
            )
            self._nodes = self.origin + torch.stack(index, -1).reshape(-1, 3) * self.spacing
        inverse = -self.sample(displacement, self._nodes)
        for _ in range(self.spec.iterations - 1):
            inverse = -self.sample(displacement, self._nodes + inverse)
        return inverse.T.reshape(1, 3, *self.shape).float().contiguous()

    def _record(self, displacement):
        """Audit one field: maximum displacement, minimum Jacobian and folded fraction.

        Central differences (FP32) on the audited support cells only; the
        determinant is the explicit 3x3 cofactor expansion of I + grad U. One host
        read per field; returns the maximum displacement in millimetres.
        """
        magnitude = displacement[0].norm(dim=0).max() * 1e3
        if self._audit_index is None:
            self._audit_index = torch.nonzero(self.audited.flatten()).flatten()
        if len(self._audit_index):
            u = displacement[0] / self.spacing
            g = [torch.gradient(u[i], dim=(0, 1, 2)) for i in range(3)]
            a = [
                [g[i][j].flatten()[self._audit_index] + (i == j) for j in range(3)]
                for i in range(3)
            ]
            determinant = (
                a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
            )
            values = torch.stack(
                [magnitude, determinant.min(), (determinant <= 0).float().mean()]
            ).tolist()
        else:
            values = [float(magnitude), 1.0, 0.0]
        self._require_finite([values])
        self._update_audit(values)
        return values[0]

    @staticmethod
    def _require_finite(rows):
        """Refuse a frame whose field is not finite: the audit's ``max``/``min`` would drop a NaN
        and report a perfect frame (zero displacement, Jacobian 1)."""
        if not all(math.isfinite(v) for row in rows for v in row):
            raise ValueError("Frame positions give a non-finite motion field (NaN or infinite)")

    def _update_audit(self, values):
        self.audit["frames"] += 1
        self.audit["max_displacement_mm"] = max(self.audit["max_displacement_mm"], values[0])
        self.audit["min_jacobian"] = min(self.audit["min_jacobian"], values[1])
        self.audit["max_folded_support_fraction"] = max(
            self.audit["max_folded_support_fraction"], values[2]
        )

    def _record_many(self, displacement):
        """Audit every field with the scalar FP32 equations; one host publication."""
        magnitude = displacement.norm(dim=1).flatten(1).amax(1) * 1e3
        if self._audit_index is None:
            self._audit_index = torch.nonzero(self.audited.flatten()).flatten()
        if len(self._audit_index):
            g = self._selected_audit_gradients(displacement)
            a = [[g[j][:, i] + (i == j) for j in range(3)] for i in range(3)]
            determinant = (
                a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
            )
            values = torch.stack(
                (magnitude, determinant.amin(1), (determinant <= 0).float().mean(1)), 1
            ).tolist()
        else:
            values = torch.stack(
                (magnitude, torch.ones_like(magnitude), torch.zeros_like(magnitude)), 1
            ).tolist()
        self._require_finite(values)
        for value in values:
            self._update_audit(value)
        return [value[0] for value in values]

    def _selected_audit_gradients(self, displacement):
        """Apply the same central and one-sided differences at the audited cells."""
        shape = tuple(displacement.shape[2:])
        if min(shape) < 2:
            raise ValueError("A motion audit needs at least two cells per spatial axis")
        index = self._audit_index
        held = getattr(self, "_audit_stencils", None)
        if held is None or held[0] is not index or held[1] != shape:
            stencils = []
            for axis, length in enumerate(shape):
                stride = math.prod(shape[axis + 1 :])
                coordinate = index // stride % length
                has_left, has_right = coordinate > 0, coordinate < length - 1
                left = index - has_left * stride
                right = index + has_right * stride
                factor = torch.where(has_left & has_right, 0.5, 1.0).to(torch.float32)
                stencils.append((left, right, factor))
            held = (index, shape, stencils)
            if displacement.is_cuda:
                torch.cuda.current_stream(displacement.device).synchronize()
            self._audit_stencils = held
        points = displacement.flatten(2)
        return [
            (
                points.index_select(2, right) / self.spacing
                - points.index_select(2, left) / self.spacing
            )
            * factor
            for left, right, factor in held[2]
        ]

    def _forward_batch_limit(self, requested):
        if self.device.type != "cuda":
            return 1
        free, _ = torch.cuda.mem_get_info(self.device)
        # Conservative allowance for fields, gradients, determinants and CUDA
        # workspaces; the ordinary scalar path remains available under pressure.
        per_frame = 48 * 4 * math.prod(self.shape)
        affordable = max(1, (free - (64 << 20)) // per_frame)
        return min(8, requested, affordable)

    def _forward_window(self, poses, first_key, keys=None, device_inputs=None):
        # Pending fields stay private until every audit has completed. A shadow
        # LRU reproduces scalar eviction/duplicate semantics without exposing them.
        shadow = OrderedDict(self._fields)
        pending = []
        current = None
        for index, positions in enumerate(poses):
            key = (
                keys[index]
                if keys is not None
                else first_key
                if index == 0
                else self._key(positions)
            )
            field = shadow.pop(key, None)
            if field is None:
                field = self._forward_displacement(self._prepared_pose(positions, device_inputs))
                pending.append(field)
            shadow[key] = field
            while len(shadow) > 8:
                shadow.popitem(last=False)
            if index == 0:
                current = field
        magnitudes = (
            [self._record(pending[0])]
            if len(pending) == 1
            else self._record_many(torch.cat(pending))
        )
        for field, magnitude in zip(pending, magnitudes, strict=True):
            field.reach_m = magnitude * 1e-3 + self.spacing
        # _record_many's host read synchronizes the fields on the current stream,
        # just as _record does before the scalar cache publication.
        self._fields.clear()
        self._fields.update(shadow)
        return current.reach_m

    def _prepared_pose(self, positions, device_inputs):
        """Use only a matching immutable snapshot from this RF batch's storage."""
        if not device_inputs or not isinstance(positions, np.ndarray) or positions.flags.writeable:
            return positions
        held = device_inputs.get(id(positions))
        if held is None or held[0] is not positions:
            return positions
        points, version = held[1:]
        if (
            type(points) is not torch.Tensor
            or points.device != self.source.device
            or points.dtype != torch.float64
            or tuple(points.shape) != positions.shape
            or not points.is_contiguous()
        ):
            return positions
        try:
            if points._version != version:
                return positions
        except RuntimeError:
            return positions
        return points

    def _forward_reach_with_prefetched_keys_m(self, positions, following, keys, device_inputs):
        """Reuse the current bounded native batch; retain CPU fallback and content keys."""
        key = self._key(positions) if keys is None else keys[0]
        cached = self._fields.get(key)
        if cached is not None:
            self._fields.move_to_end(key)
            return cached.reach_m
        poses = (positions, *following)
        available = 0
        for pose in poses:
            if self._prepared_pose(pose, device_inputs) is pose:
                break
            available += 1
        if not available:
            return self._forward_reach_with_keys_m(positions, following, keys)
        count = min(available, self._forward_batch_limit(len(poses)))
        try:
            return self._forward_window(
                poses[:count], key, None if keys is None else keys[:count], device_inputs
            )
        except torch.OutOfMemoryError:
            pass  # Release pending fields before retrying the original window/scalar path.
        return self._forward_reach_with_keys_m(positions, following, keys)

    def _forward_reach_with_lookahead_m(self, positions, following):
        """RF-requested bounded lookahead; retain scalar lookup and fallback."""
        return self._forward_reach_with_keys_m(positions, following, None)

    def _forward_reach_with_keys_m(self, positions, following, keys):
        """Consume fresh RF-local content keys for immutable imaging snapshots."""
        key = self._key(positions) if keys is None else keys[0]
        cached = self._fields.get(key)
        if cached is not None:
            self._fields.move_to_end(key)
            return cached.reach_m
        count = self._forward_batch_limit(1 + len(following))
        if count > 1:
            try:
                return self._forward_window(
                    (positions, *following[: count - 1]),
                    key,
                    None if keys is None else keys[:count],
                )
            except torch.OutOfMemoryError:
                pass  # Nothing was published; release pending fields, then retry scalar.
        return self.forward_reach_m(positions)

    def sample(self, displacement, points):
        """Displacement (N, 3) float64 metres at native points (N, 3); zero off the grid."""
        q = (points.double() - self.origin) / self.spacing
        n = q.new_tensor(self.shape)
        grid = (2 * q / (n - 1) - 1)[:, [2, 1, 0]].float().reshape(1, 1, 1, -1, 3)
        value = F.grid_sample(
            displacement, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return value.reshape(3, -1).T.double()

    def current_bounds(self, positions):
        """Axis-aligned native box containing the moving support at ``positions``."""
        if self.support_bounds_m is None:
            return None
        reach = self.field(positions).reach_m
        low, high = self.support_bounds_m
        return low - reach, high + reach

    def forward_reach_m(self, positions):
        """Return the audited displacement bound in metres without building an inverse."""
        return self._field(positions, with_inverse=False).reach_m

    def current_support(self, points, positions):
        """Points that may hold moved material at ``positions`` (conservative box test)."""
        bounds = self.current_bounds(positions)
        if bounds is None:
            return torch.zeros(len(points), dtype=torch.bool, device=points.device)
        low, high = (points.new_tensor(b) for b in bounds)
        return ((points >= low) & (points <= high)).all(-1)

    def forward(self, points, positions):
        """Source-frame material points moved to the frame of ``positions``."""
        if not len(points):
            return points
        displacement = self._field(positions, with_inverse=False)
        return points + self.sample(displacement, points).to(points.dtype)

    def pull_back(self, points, positions):
        """Source-frame material coordinates of current points (precomputed inverse field).

        Points outside the current support box are returned unchanged (zero field).
        """
        if not len(points):
            return points
        displacement = self.field(positions)
        index = torch.nonzero(self.current_support(points, positions)).flatten()
        if not len(index):
            return points
        current = points[index].double()
        source = current + self.sample(displacement.inverse, current)
        result = points.clone()
        result[index] = source.to(points.dtype)
        return result

    def moving(self, points):
        """Whether source-frame points lie in the moving support (weight > 0)."""
        q = (points.double() - self.origin) / self.spacing
        n = q.new_tensor(self.shape)
        grid = (2 * q / (n - 1) - 1)[:, [2, 1, 0]].float().reshape(1, 1, 1, -1, 3)
        value = F.grid_sample(
            self.weight[None, None],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        return value.flatten() > 0

    def metadata(self):
        return {
            **self.summary,
            "source_positions_sha256": self._source_digest,
            "audit": dict(self.audit),
            "limits": [
                "Rendering transport of prepared material; mechanics and arrays unchanged.",
                "Everything inside the outer pericardial surface follows the local epicardium; "
                "real sac sliding and contact are not modelled.",
                "Drag/anchor ramps are illustrative modelling choices, not measured tissue "
                "mechanics.",
            ],
        }
