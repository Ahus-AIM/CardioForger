"""Transport of the pericardial complex with the epicardium (imaging only, CUDA).

The layered anatomical model (``layered_scene``) holds fat, fluid film and sac as one continuous
level field in the pinned source frame. Rendering another frame moves the native heart; this module
gives the pericardial complex the matching map. It replaces the damped, tapered pull-back field of
``heart_motion`` for a v2 model (that field folds: Jacobian down to -6.3 forward and -14.5 in
pull-back). Only the pericardial complex follows it; chest, vessels and the native heart do not.

Construction. The driver is the saved displacement of the outer native vertices (epicardium plus
valve/root/stub block faces) from the pinned source frame, ``u_i = x_i(t) - X_i``. The ownership
map is the pull-back ``X(x) = x + V(x)`` from the current frame to the source frame; ``V`` is the
normalized Gaussian extension (fine scale blended with a broad one, as in ``heart_motion``) of the
data ``V(x_i) = -u_i`` located at the *current* vertex positions, on a 2 mm grid. The extension
has no anchor weights and no taper. Ownership therefore samples ``V`` directly and a point of the
current frame is pulled back exactly, with no inverse to solve. The forward map used by scatterers,
interface vertices and coronary controls is the inverse of this map, solved by Newton steps on
the source-grid nodes of the band (quadratic convergence while the map has a positive Jacobian);
the residual of that inversion is recorded as the round-trip error of the frame.

Validity. The map has to be valid inside the transported sac (the preimage of the source band
``band_lower_mm < level < band_upper_mm`` of the level field) and injective there: every frame the
minimum Jacobian determinant of the pull-back and of the forward map, the number of folded cells
(determinant <= 0) in the band and in a collar of ``COLLAR_MM`` around it, the fit residual at the
driver vertices and the round-trip residual are recorded. A point outside the box that holds the
source and the transported band keeps its position (zero field); a point outside the transported
band cannot be pulled into the source band (the band is defined as the preimage), so no ghost
layer appears at the box edge.
"""

import hashlib
import math
from collections import OrderedDict
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cardioforger.anatomy.heart_motion import (
    _blur,
    _gaussian_kernel,
    trilinear_corners,
)

VERSION = "pericardial-transport-v1"
COLLAR_MM = 12.0  # forward map solved this far around the source band
AUDIT_COLLAR_MM = 8.0  # fold audit region around the band (inside the solved region)
NEWTON_STEPS = 6


@dataclass(frozen=True)
class TransportSpec:
    grid_mm: float = 2.0
    sigma_mm: float = 4.0
    far_sigma_mm: float = 12.0
    far_blend: float = 0.05
    margin_mm: float = 48.0
    steps: int = 8
    inverse_iterations: int = 14
    band_lower_mm: float = -12.0
    band_upper_mm: float = 6.0

    def __post_init__(self):
        values = asdict(self)
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Finite transport parameters required")
        if not 0.5 <= self.grid_mm <= 4 or self.sigma_mm < self.grid_mm:
            raise ValueError("Transport grid 0.5-4 mm with sigma at least one cell")
        if self.far_sigma_mm < self.sigma_mm or not 0 < self.far_blend <= 1:
            raise ValueError("Broad scale must not be finer than the fine scale")
        if self.steps < 1 or self.inverse_iterations < 4:
            raise ValueError("At least one transport step and four inversion iterations required")
        if self.margin_mm < 24 or self.band_lower_mm >= self.band_upper_mm:
            raise ValueError("Transport margin and band limits are inconsistent")


class TransportField:
    """The map of one frame: pull-back ``V``, lazily the forward ``U``, the bands and the audit."""

    def __init__(self, pull, band, bounds_m, reach_m):
        self.pull = pull  # (1, 3, nx, ny, nz) float32 metres on the transport grid
        self.band = band  # bool (nx, ny, nz): cells whose pull-back lies in the source band
        self.bounds_m = bounds_m  # (low, high) native metres of the source and transported bands
        self.reach_m = reach_m
        self.forward = None  # (1, 3, nx, ny, nz) float32, defined on the source collar
        self.audit = {}
        self.round_trip = None


class PericardialTransport:
    """Per-frame displacement of the pericardial complex; native coordinates, metres.

    ``band_level(points_m)`` gives the level (mm) of the pericardial field at native source-frame
    points (float64 CUDA tensor in, float32 out); it defines the source band of the audit.
    """

    def __init__(self, source_positions, driver_ids, band_level, spec, device, footprint=None):
        self.spec = spec
        self.device = torch.device(device)
        self.driver_ids = torch.as_tensor(driver_ids, device=self.device, dtype=torch.long)
        self._driver_max = int(np.max(driver_ids))
        source = np.asarray(source_positions, dtype=np.float64)
        self.source = torch.as_tensor(source[np.asarray(driver_ids)], device=self.device)
        self._source_digest = hashlib.sha256(np.ascontiguousarray(source).tobytes()).hexdigest()
        self.band_level = band_level
        self.footprint = footprint
        h = spec.grid_mm * 1e-3
        low = self.source.min(0).values.cpu().numpy() - spec.margin_mm * 1e-3
        high = self.source.max(0).values.cpu().numpy() + spec.margin_mm * 1e-3
        self.spacing = h
        self.shape = tuple(int(n) for n in np.ceil((high - low) / h) + 1)
        self.origin = torch.as_tensor(low, device=self.device)
        self._fine = _gaussian_kernel(
            spec.sigma_mm / spec.grid_mm, device=self.device, dtype=torch.float32
        )
        self._broad_kernel = _gaussian_kernel(
            spec.far_sigma_mm / (2 * spec.grid_mm), device=self.device, dtype=torch.float32
        )
        self._nodes = None
        self._fields = OrderedDict()
        self._last_key = None
        self.audit = {  # worst values over the frames seen (fit and round trip: 99th percentiles)
            "frames": 0,
            "max_displacement_mm": 0.0,
            "min_jacobian_pull_back": math.inf,
            "min_jacobian_forward": math.inf,
            "max_folded_cells_band": 0,
            "max_folded_cells_collar": 0,
            "max_fit_residual_mm": 0.0,
            "max_round_trip_mm": 0.0,
        }
        self._source_band()

    # ----------------------------------------------------------------------- source band
    def node_points(self):
        if self._nodes is None:
            index = torch.meshgrid(
                *[torch.arange(n, device=self.device, dtype=torch.float64) for n in self.shape],
                indexing="ij",
            )
            self._nodes = self.origin + torch.stack(index, -1).reshape(-1, 3) * self.spacing
        return self._nodes

    def _source_band(self):
        """Static source band and collar on the grid; the box holding them."""
        s = self.spec
        band = self._in_band(self.node_points()).reshape(self.shape)
        self.source_band = band
        radius = max(1, round(COLLAR_MM / s.grid_mm))
        self.source_collar = self._dilate(band, radius)
        self.source_audit_collar = self._dilate(band, max(1, round(AUDIT_COLLAR_MM / s.grid_mm)))
        self.source_collar_index = torch.nonzero(self.source_collar.flatten()).flatten()
        self.source_band_index = torch.nonzero(band.flatten()).flatten()
        if not len(self.source_band_index):
            raise ValueError("The source band of the pericardial level field is empty")
        border = torch.zeros_like(band)
        border[[0, -1], :, :] = border[:, [0, -1], :] = border[:, :, [0, -1]] = True
        if bool((self.source_collar & border).any()):
            raise ValueError("The pericardial source band reaches the transport grid border")
        self.source_bounds_m = self._box(band)
        self.ml_source_band = float(band.sum()) * s.grid_mm**3 / 1000
        self._band_in_collar = band.flatten()[self.source_collar_index]
        generator = torch.Generator(device=self.device).manual_seed(20261120)
        cells = self.source_band_index[
            torch.randint(
                len(self.source_band_index), (20000,), device=self.device, generator=generator
            )
        ]
        index = torch.stack(
            [
                cells // (self.shape[1] * self.shape[2]),
                (cells // self.shape[2]) % self.shape[1],
                cells % self.shape[2],
            ],
            1,
        ).double()
        jitter = (
            torch.rand((20000, 3), device=self.device, dtype=torch.float64, generator=generator)
            - 0.5
        )
        self._probe = self.origin + (index + jitter) * self.spacing

    def _in_band(self, points):
        """Source-frame points inside the band: in the level range and outside the native heart."""
        s = self.spec
        level = self.band_level(points)
        inside = (level > s.band_lower_mm) & (level < s.band_upper_mm)
        if self.footprint is not None:
            candidates = torch.nonzero(inside).flatten()
            if len(candidates):
                inside[candidates[self.footprint(points[candidates])]] = False
        return inside

    def _dilate(self, mask, radius):
        pooled = F.max_pool3d(mask[None, None].float(), 2 * radius + 1, stride=1, padding=radius)
        return pooled[0, 0] > 0

    def _box(self, mask, pad_cells=1):
        low, high = [], []
        for axis in range(3):
            other = tuple(a for a in range(3) if a != axis)
            present = torch.nonzero(mask.any(dim=other)).flatten()
            low.append(int(present[0]) - pad_cells)
            high.append(int(present[-1]) + pad_cells)
        origin = self.origin.cpu().numpy()
        return (
            origin + np.array(low) * self.spacing,
            origin + np.array(high) * self.spacing,
        )

    # ------------------------------------------------------------------------ frame key
    def _key(self, positions):
        """Content key of one geometry; repeated queries with the same object reuse it."""
        probe = positions[::37]
        probe = float(probe.sum()) if isinstance(probe, torch.Tensor) else float(np.sum(probe))
        last = self._last_key
        if last is not None and last[0] is positions and last[2] == probe:
            return last[1]
        array = positions
        if isinstance(array, torch.Tensor):
            array = array.detach().double().cpu().numpy()
        key = hashlib.blake2b(
            np.ascontiguousarray(array, dtype=np.float64), digest_size=16
        ).hexdigest()
        self._last_key = (positions, key, probe)
        return key

    # ---------------------------------------------------------------------- grid helpers
    def _trilinear(self, points):
        return trilinear_corners(points, self.origin, self.spacing, self.shape, self.device)

    def _broad(self, volume):
        coarse = F.avg_pool3d(volume[None], 2, ceil_mode=True)[0]
        coarse = _blur(coarse, self._broad_kernel)
        return F.interpolate(coarse[None], size=self.shape, mode="trilinear")[0]

    def sample(self, field, points):
        """Field (1, C, nx, ny, nz) at native points (N, 3): (N, C) float64; zero off the grid."""
        q = (points.double() - self.origin) / self.spacing
        n = q.new_tensor(self.shape)
        grid = (2 * q / (n - 1) - 1)[:, [2, 1, 0]].float().reshape(1, 1, 1, -1, 3)
        value = F.grid_sample(
            field, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return value.reshape(field.shape[1], -1).T.double()

    def _driver_positions(self, positions):
        if isinstance(positions, torch.Tensor):
            current = positions.detach().to(device=self.device, dtype=torch.float64)
        else:
            current = torch.as_tensor(np.array(positions, dtype=np.float64), device=self.device)
        if current.ndim != 2 or current.shape[1] != 3 or len(current) <= self._driver_max:
            raise ValueError("Frame positions do not cover the transport driver vertices")
        return current[self.driver_ids]

    # ------------------------------------------------------------------ the pull-back map
    def _extension(self, x, data):
        """Normalized Gaussian extension of ``data`` (N, 3) located at ``x`` (N, 3) to the grid."""
        s = self.spec
        corners, w = self._trilinear(x)
        count = math.prod(self.shape)
        num = torch.zeros((4, count), device=self.device, dtype=torch.float32)
        flat, w = corners.flatten(), w.reshape(-1, 8)
        num[3].index_add_(0, flat, w.flatten())
        for axis in range(3):
            num[axis].index_add_(0, flat, (w * data[:, axis : axis + 1]).flatten())
        num = num.reshape(4, *self.shape)
        # the three components and the density share one blur pass
        mean = _blur(num, self._fine) + s.far_blend * self._broad(num)
        density = mean[3].clamp_min(1e-12)
        return torch.where(mean[3] > 1e-12, mean[:3] / density, 0.0)[None].contiguous()

    def _pull_back_field(self, positions):
        """Pull-back ``V`` of one frame (``spec.steps`` composed small steps) and its forward map.

        Step ``k`` (of K) moves the vertices from ``X + (k-1)/K u`` to ``X + k/K u``; its own
        extension has a small gradient, so each step is a diffeomorphism and so is the composition
        (the plain single-step extension of the full displacement folds at end systole). The
        composed pull-back is stored on the grid; the forward map is the composition of the step
        inverses on the source collar, polished by Newton steps on the stored composite so that it
        is the inverse of the very field that owns material.
        """
        s = self.spec
        x = self._driver_positions(positions)
        shape = torch.tensor(self.shape, device=self.device)
        inner_low = self.origin + 2 * self.spacing
        inner_high = self.origin + (shape - 3) * self.spacing
        if bool(((x < inner_low) | (x > inner_high)).any()):
            raise ValueError("Current driver vertices leave the transport grid")
        u = x - self.source
        step_data = (-u / s.steps).float()
        nodes = self.node_points()
        pulled, steps = nodes, []
        for k in range(s.steps, 0, -1):
            v = self._extension(self.source + u * (k / s.steps), step_data)
            pulled = pulled + self.sample(v, pulled)
            steps.append(v)
        pull = (pulled - nodes).T.reshape(1, 3, *self.shape).float().contiguous()
        collar = self.node_points()[self.source_collar_index]
        y = collar
        for v in reversed(steps):  # step 1 first: the source frame moves towards the current one
            y_k, guess = y, y
            for _ in range(s.inverse_iterations):
                guess = y_k - self.sample(v, guess)
            y = guess
        del steps
        forward, residual = self._polish(pull, collar, y)
        return pull, x, forward, residual

    def _polish(self, pull, nodes, guess):
        """Newton steps on the composite pull-back: ``x + V(x) = X`` for the collar nodes ``X``."""
        both = torch.cat([pull, self._gradient(pull)], 1)
        x = guess
        for _ in range(2):
            values = self.sample(both, x)
            residual = x + values[:, :3] - nodes
            j = values[:, 3:].reshape(-1, 3, 3) + torch.eye(3, device=self.device, dtype=x.dtype)
            x = x - torch.linalg.solve(j, residual[..., None])[..., 0]
        residual = (x + self.sample(pull, x) - nodes).norm(dim=1) * 1e3
        displacement = torch.zeros((3, math.prod(self.shape)), device=self.device)
        displacement[:, self.source_collar_index] = (x - nodes).T.float()
        return displacement.reshape(1, 3, *self.shape).contiguous(), residual

    def _gradient(self, vector):
        """Central-difference gradient of a (1, 3, ...) field, (1, 9, ...) with d V_i / d x_j."""
        v = vector[0] / self.spacing
        rows = []
        for i in range(3):
            g = torch.gradient(v[i], dim=(0, 1, 2))
            rows.extend(g)
        return torch.stack(rows)[None]

    @staticmethod
    def _determinant(g):
        a = g[0].reshape(3, 3, *g.shape[2:])
        a = a + torch.eye(3, device=g.device).reshape(3, 3, *([1] * (g.ndim - 2)))
        return (
            a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
            - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
            + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
        )

    # --------------------------------------------------------------------------- frames
    def field(self, positions):
        key = self._key(positions)
        cached = self._fields.get(key)
        if cached is not None:
            self._fields.move_to_end(key)
            return cached
        pull, x, forward_field, residual = self._pull_back_field(positions)
        field = TransportField(pull, None, None, 0.0)
        field.forward = forward_field
        self._band_of(field)
        self._audit_field(field, x, residual)
        self._fields[key] = field
        while len(self._fields) > 8:
            self._fields.popitem(last=False)
        return field

    def _band_of(self, field):
        """Transported band: cells whose pull-back lies in the source band; its box."""
        nodes = self.node_points()
        pulled = nodes + self.sample(field.pull, nodes)
        in_band = self._in_band(pulled).reshape(self.shape)
        field.band = in_band
        low, high = self._box(in_band, pad_cells=2)
        low = np.minimum(low, self.source_bounds_m[0])
        high = np.maximum(high, self.source_bounds_m[1])
        field.bounds_m = (low, high)
        field.reach_m = float(field.pull.norm(dim=1)[0][self.source_collar].max()) + self.spacing

    def _audit_field(self, field, x, residual):
        s = self.spec
        collar = self._dilate(field.band, max(1, round(AUDIT_COLLAR_MM / s.grid_mm)))
        det = self._determinant(self._gradient(field.pull)).flatten()
        fit = (x + self.sample(field.pull, x) - self.source).norm(dim=1) * 1e3
        band, wide = field.band.flatten(), collar.flatten()
        det_f = self._determinant(self._gradient(field.forward)).flatten()
        sb, sc = self.source_band.flatten(), self.source_audit_collar.flatten()
        # round trip at arbitrary (off-node) source points: forward, then the owning pull-back
        p = self._probe
        moved = p + self.sample(field.forward, p)
        trip = (moved + self.sample(field.pull, moved) - p).norm(dim=1) * 1e3
        node_trip = residual[self._band_in_collar]
        values = torch.stack(
            [
                det[band].min(),
                (det[band] <= 0).sum().float(),
                det[wide].min(),
                (det[wide] <= 0).sum().float(),
                det_f[sb].min(),
                (det_f[sb] <= 0).sum().float(),
                det_f[sc].min(),
                (det_f[sc] <= 0).sum().float(),
                fit.median(),
                torch.quantile(fit, 0.99),
                fit.max(),
                field.pull.norm(dim=1).max() * 1e3,
                band.sum().float(),
                trip.median(),
                torch.quantile(trip, 0.99),
                trip.max(),
                node_trip.max(),
            ]
        ).tolist()
        names = [
            "min_jacobian_pull_back_band", "folded_cells_pull_back_band",
            "min_jacobian_pull_back_collar", "folded_cells_pull_back_collar",
            "min_jacobian_forward_band", "folded_cells_forward_band",
            "min_jacobian_forward_collar", "folded_cells_forward_collar",
            "fit_residual_median_mm", "fit_residual_p99_mm", "fit_residual_max_mm",
            "max_displacement_mm", "band_cells",
            "round_trip_median_mm", "round_trip_p99_mm", "round_trip_max_mm",
            "inversion_residual_max_mm",
        ]  # fmt: skip
        field.audit.update(dict(zip(names, values, strict=True)))
        for name in (
            "folded_cells_pull_back_band",
            "folded_cells_pull_back_collar",
            "folded_cells_forward_band",
            "folded_cells_forward_collar",
            "band_cells",
        ):
            field.audit[name] = int(field.audit[name])  # fmt: skip
        t, a = self.audit, field.audit
        t["frames"] += 1
        t["max_displacement_mm"] = max(t["max_displacement_mm"], a["max_displacement_mm"])
        t["min_jacobian_pull_back"] = min(
            t["min_jacobian_pull_back"], a["min_jacobian_pull_back_band"]
        )
        t["min_jacobian_forward"] = min(t["min_jacobian_forward"], a["min_jacobian_forward_band"])
        t["max_folded_cells_band"] = max(
            t["max_folded_cells_band"],
            a["folded_cells_pull_back_band"],
            a["folded_cells_forward_band"],
        )
        t["max_folded_cells_collar"] = max(
            t["max_folded_cells_collar"],
            a["folded_cells_pull_back_collar"],
            a["folded_cells_forward_collar"],
        )
        t["max_fit_residual_mm"] = max(t["max_fit_residual_mm"], a["fit_residual_p99_mm"])
        t["max_round_trip_mm"] = max(t["max_round_trip_mm"], a["round_trip_p99_mm"])

    # ---------------------------------------------------------------------------- API
    def current_bounds(self, positions):
        """Native box containing the source band and the transported band at ``positions``."""
        return self.field(positions).bounds_m

    def forward_reach_m(self, positions):
        """Audited displacement bound in metres (no forward solve)."""
        return self.field(positions).reach_m

    def current_support(self, points, positions):
        """Points that may hold different material at ``positions`` than at the source frame."""
        low, high = (points.new_tensor(b) for b in self.current_bounds(positions))
        return ((points >= low) & (points <= high)).all(-1)

    def pull_back(self, points, positions):
        """Source-frame coordinates of current points; points outside the support box stay."""
        if not len(points):
            return points
        field = self.field(positions)
        index = torch.nonzero(self.current_support(points, positions)).flatten()
        if not len(index):
            return points
        current = points[index].double()
        result = points.clone()
        result[index] = (current + self.sample(field.pull, current)).to(points.dtype)
        return result

    def forward(self, points, positions):
        """Source-frame material points moved to the frame of ``positions``."""
        if not len(points):
            return points
        field = self.field(positions)
        return points + self.sample(field.forward, points).to(points.dtype)

    def moving(self, points):
        """Whether source-frame points lie in the source band (the material that moves)."""
        q = (points.double() - self.origin) / self.spacing
        n = q.new_tensor(self.shape)
        grid = (2 * q / (n - 1) - 1)[:, [2, 1, 0]].float().reshape(1, 1, 1, -1, 3)
        value = F.grid_sample(
            self.source_collar[None, None].float(),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        return value.flatten() > 0.999

    def metadata(self):
        return {
            "version": VERSION,
            "spec": asdict(self.spec),
            "driver": "outer native tissue vertices (epicardium, valve/root/stub blocks), "
            "displacement from the pinned source frame",
            "driver_vertices": len(self.driver_ids),
            "construction": "normalised Gaussian extension of -u at the current vertex positions "
            "(pull-back), no anchor weights, no taper; forward map by Newton inversion",
            "grid_shape": list(self.shape),
            "source_band_ml": self.ml_source_band,
            "source_positions_sha256": self._source_digest,
            "audit": dict(self.audit),
            "limits": [
                "Rendering transport of the pericardial complex; mechanics and arrays unchanged.",
                "Everything inside the sac follows the local epicardium; real sac sliding and "
                "contact are not modelled.",
            ],
        }
