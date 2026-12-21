"""Canonical static pericardial envelope with continuous thin-layer queries.

The native heart, valves, vessels, organs and already chest ownership are immutable. Only old
procedural layers and explicitly declared generic surround can change. The source lattice still
limits anatomy accuracy; subvoxel integration does not turn a one-millimetre atlas into measured
microscopic anatomy.
"""

import json
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
)
from scipy.spatial import cKDTree

from cardioforger.anatomy import labels as vocab

PROCEDURAL_IDS = vocab.PROCEDURAL_PERICARDIUM
# Only myocardium and the four chambers seed the outer envelope. In particular,
# numerical outlet/closure proxies38/39 must never sprout a pericardial membrane.
# Valves and vessel walls retain their own protected ownership, not this seed.
HEART_IDS = vocab.ENVELOPE_SEED
INFERRED_SURROUND = vocab.PERICARDIAL_LAYER_CODES["inferred_surround"]
_TORCH_OWNER_CHUNK = 262144


def fat_prior_spec(recipe=None):
    """The shared fat prior for the envelope and attached coronary geometry."""
    import hashlib

    from cardioforger.imaging.scene.pericardium import PericardiumSpec

    path = (
        Path(__file__).with_name("configs") / "pericardium_envelope_default.json"
        if recipe is None
        else Path(recipe)
    )
    data = path.read_bytes()
    return PericardiumSpec.from_dict(
        json.loads(data)["fat_prior"], hashlib.sha256(data).hexdigest()
    )


@dataclass(frozen=True)
class ReferenceSpec:
    """Illustrative priors, not patient measurements or healthy-volume targets."""

    fluid_volume_ml: float = 25.0
    sac_mm: float = 0.9
    closing_mm: float = 3.0
    smoothing_mm: float = 0.7
    integration_samples: int = 3

    def __post_init__(self):
        if not 0 < self.fluid_volume_ml <= 50 or not 0 < self.sac_mm <= 2:
            raise ValueError("Normal-reference fluid/sac priors outside declared bounds")
        if not 0 <= self.closing_mm <= 5 or not 0 <= self.smoothing_mm <= 1:
            raise ValueError("Envelope regularization outside declared bounds")
        if self.integration_samples not in (2, 3, 4):
            raise ValueError("Use 2, 3 or 4 integration samples per voxel axis")


def signed_distance(mask, spacing):
    """Positive outside; the zero interface lies between source voxel centers."""
    return (distance_transform_edt(~mask) - distance_transform_edt(mask)) * spacing


def component_summary(mask):
    """Six-neighbor categorical connectivity; not a continuous-surface proof."""
    components, count = label(mask)
    sizes = np.bincount(components.ravel())[1:]
    return {
        "components_6_connected": int(count),
        "largest_component_fraction": float(sizes.max() / sizes.sum()) if len(sizes) else 0.0,
    }


@dataclass
class ContinuousEnvelope:
    background: np.ndarray
    eligible: np.ndarray
    level_mm: np.ndarray
    fluid_weight: np.ndarray
    low: np.ndarray
    spacing: float
    fluid_scale_mm: float
    spec: ReferenceSpec
    # Scalar geometry is shared across positions; only its rigid coordinates
    # change. Background and protected owners stay on each prepared pose grid.
    level_low: np.ndarray | None = None
    query_matrix: np.ndarray = field(default_factory=lambda: np.eye(3))
    query_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fixed: bool = False
    """The complex is fixed in the heart's native frame (a simulation's fixed sac, ``fixed_sac``):
    it does not follow the heart's motion. Stored only when True (older files have no key)."""
    _torch_cache: dict = field(default_factory=dict, init=False, repr=False)

    def save(self, path):
        np.savez_compressed(
            path,
            background=self.background,
            eligible=self.eligible,
            level_mm=self.level_mm,
            fluid_weight=self.fluid_weight,
            low=self.low,
            level_low=self.low if self.level_low is None else self.level_low,
            spacing=self.spacing,
            fluid_scale_mm=self.fluid_scale_mm,
            spec=json.dumps(asdict(self.spec)),
            query_matrix=self.query_matrix,
            query_offset=self.query_offset,
            **({"fixed": np.bool_(True)} if self.fixed else {}),
        )

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                data["background"],
                data["eligible"],
                data["level_mm"],
                data["fluid_weight"],
                data["low"],
                float(data["spacing"]),
                float(data["fluid_scale_mm"]),
                ReferenceSpec(**json.loads(str(data["spec"]))),
                data["level_low"],
                data["query_matrix"],
                data["query_offset"],
                bool(data["fixed"]) if "fixed" in data.files else False,
            )

    def _level_indices(self, indices):
        low = self.low if self.level_low is None else self.level_low
        return np.asarray(indices) @ self.query_matrix + self.query_offset - low

    def query(self, indices):
        """Query label ownership at continuous source indices, never interpolate IDs."""
        global_points = np.asarray(indices, float)
        points = global_points - self.low
        cells = np.floor(points + 0.5).astype(int)
        inside = ((points >= -0.5) & (points < np.array(self.background.shape) - 0.5)).all(-1)
        out = np.full(len(points), 65535, np.uint16)
        ix = cells[inside]
        base = self.background[tuple(ix.T)].copy()
        eligible = self.eligible[tuple(ix.T)]
        if eligible.any():
            q = self._level_indices(global_points[inside][eligible]).T
            level = map_coordinates(self.level_mm, q, order=1, mode="nearest")
            fluid = self.fluid_scale_mm * map_coordinates(
                self.fluid_weight, q, order=1, mode="nearest"
            )
            layers = base[eligible]
            layers[level < 0] = 2001
            layers[(level >= 0) & (level < fluid)] = 2002
            layers[(level >= fluid) & (level < fluid + self.spec.sac_mm)] = 2003
            base[eligible] = layers
        out[inside] = base
        return out

    def torch_query(self, indices):
        """The same continuous source owner on CUDA, including thin films."""
        import torch
        from torch.nn import functional as F

        key = str(indices.device)
        if key not in self._torch_cache:
            self._torch_cache[key] = {
                name: torch.as_tensor(
                    np.ascontiguousarray(getattr(self, name)),
                    device=indices.device,
                    dtype=(
                        torch.int32
                        if name == "background"
                        else torch.bool
                        if name == "eligible"
                        else torch.float32
                    ),
                )
                for name in ("background", "eligible", "level_mm", "fluid_weight")
            }
        arrays = self._torch_cache[key]
        # Bound only the pointwise nearest-owner scratch. The selected continuous
        # coordinates below retain their original order and full matrix/sample
        # batch shapes, including the FP64 arithmetic at categorical boundaries.
        low = indices.new_tensor(self.low)
        shape = torch.tensor(self.background.shape, dtype=torch.float64, device=indices.device)
        result = torch.empty(len(indices), dtype=torch.long, device=indices.device)
        allowed = torch.empty(len(indices), dtype=torch.bool, device=indices.device)
        for start in range(0, len(indices), _TORCH_OWNER_CHUNK):
            stop = start + _TORCH_OWNER_CHUNK
            q = indices[start:stop].double() - low
            inside = ((q >= -0.5) & (q < shape - 0.5)).all(-1)
            cell = torch.minimum(torch.floor(q + 0.5).long().clamp_min(0), (shape - 1).long())
            base = arrays["background"][cell[:, 0], cell[:, 1], cell[:, 2]].long()
            allowed[start:stop] = (
                inside & arrays["eligible"][cell[:, 0], cell[:, 1], cell[:, 2]].bool()
            )
            result[start:stop] = torch.where(inside, base, 65535)
            del q, inside, cell, base
        if bool(allowed.any()):
            low = self.low if self.level_low is None else self.level_low
            xyz = (
                indices[allowed].double() @ indices.new_tensor(self.query_matrix).double()
                + indices.new_tensor(self.query_offset).double()
                - indices.new_tensor(low)
            )
            n = xyz.new_tensor(self.level_mm.shape)
            grid = (2 * xyz / (n - 1) - 1)[:, [2, 1, 0]].float().reshape(1, 1, 1, -1, 3)
            values = [
                F.grid_sample(
                    arrays[name].float()[None, None],
                    grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                ).flatten()
                for name in ("level_mm", "fluid_weight")
            ]
            level, fluid = values[0], values[1] * self.fluid_scale_mm
            current = result[allowed]
            current = torch.where(level < 0, 2001, current)
            current = torch.where((level >= 0) & (level < fluid), 2002, current)
            current = torch.where(
                (level >= fluid) & (level < fluid + self.spec.sac_mm), 2003, current
            )
            result[allowed] = current
        return result

    def integrate(self, samples=None, *, return_support=False):
        """Bounded cell quadrature near interfaces; whole protected cells stay exact."""
        samples = self.spec.integration_samples if samples is None else samples
        if samples not in (2, 3, 4):
            raise ValueError("Use 2, 3 or 4 integration samples per voxel axis")
        # Away from interfaces the center classification is constant.
        rows = np.argwhere(self.eligible)
        counts = {code: 0.0 for code in (2001, 2002, 2003)}
        support = (
            {code: np.zeros(self.background.shape, bool) for code in counts}
            if return_support
            else {}
        )
        offsets = list(product((np.arange(samples) + 0.5) / samples - 0.5, repeat=3))
        centre = map_coordinates(
            self.level_mm, self._level_indices(rows + self.low).T, order=1, mode="nearest"
        )
        band = (centre > -self.spacing) & (
            centre < self.fluid_scale_mm * 2 + self.spec.sac_mm + self.spacing
        )
        counts[2001] = float((~band & (centre < 0)).sum())
        if return_support:
            support[2001][tuple(rows[~band & (centre < 0)].T)] = True
        near_rows = rows[band]
        for start in range(0, int(band.sum()), 32768):
            cells = near_rows[start : start + 32768]
            chunk = cells + self.low
            for offset in offsets:
                values = self.query(chunk + offset)
                for code in counts:
                    counts[code] += float((values == code).sum()) / len(offsets)
                    if return_support:
                        support[code][tuple(cells[values == code].T)] = True
        volume = {str(k): v * self.spacing**3 / 1000 for k, v in counts.items()}
        if return_support:
            return volume, {str(k): component_summary(mask) for k, mask in support.items()}
        return volume


def build_reference(field, spacing, surface_indices, fat_mm, generic_ids, restored, spec=None):
    """Construct an independent envelope in a bounded ROI, with explicit restoration.

    ``restored`` gives the source chest material under the old procedural labels.
    Unrecoverable donor-heart construction is code2006, explicitly inferred
    extrapericardial surround, never a newly measured tissue. No general chest
    relabeling occurs. Attachments2005 and all non-generic native owners survive.
    """
    spec = ReferenceSpec() if spec is None else spec
    field = np.asarray(field)
    points, thickness = np.asarray(surface_indices), np.asarray(fat_mm)
    if field.ndim != 3 or restored.shape != field.shape or not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Matching three-dimensional labels and positive spacing required")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(thickness) or not len(points):
        raise ValueError("Surface points and fat priors must agree")
    if not np.isfinite(points).all() or not np.isfinite(thickness).all() or (thickness < 0).any():
        raise ValueError("Finite points and nonnegative fat thickness required")
    heart = np.isin(field, HEART_IDS)
    support = heart | np.isin(field, PROCEDURAL_IDS)
    rows = np.argwhere(support)
    if not len(rows):
        raise ValueError("No native heart/procedural support")
    margin = int(np.ceil((thickness.max() + 6) / spacing))
    low = np.maximum(0, rows.min(0) - margin)
    high = np.minimum(field.shape, rows.max(0) + margin + 1)
    crop = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
    original = field[crop]
    old = np.isin(original, PROCEDURAL_IDS)
    background = original.copy()
    background[old] = restored[crop][old]
    eligible = old | np.isin(original, generic_ids)
    core = binary_fill_holes(heart[crop])
    radius = int(np.ceil(spec.closing_mm / spacing))
    grid = np.indices((2 * radius + 1,) * 3) - radius
    ball = (grid**2).sum(0) * spacing**2 <= spec.closing_mm**2
    if radius:
        core = binary_fill_holes(binary_closing(core, structure=ball))
    distance = signed_distance(core, spacing)
    # Interpolate a regional mesh thickness prior, rather than dilating every
    # source tissue separately (which would line internal crevices with sac).
    tree = cKDTree(points)
    fat = np.zeros(original.shape, np.float32)
    active = np.argwhere(eligible)
    for start in range(0, len(active), 131072):
        chunk = active[start : start + 131072]
        d, nearest = tree.query(chunk + low, k=min(4, len(points)), workers=1)
        if d.ndim == 1:
            d, nearest = d[:, None], nearest[:, None]
        w = 1 / np.maximum(d, 0.05) ** 2
        fat[tuple(chunk.T)] = (thickness[nearest] * w).sum(1) / w.sum(1)
    # Extend thickness smoothly across the complete heart exterior before
    # filtering: zero-valued protected cells must not pull an interface inward.
    _, nearest = distance_transform_edt(~eligible, return_indices=True)
    fat = fat[tuple(nearest)]
    level = gaussian_filter(distance - fat, spec.smoothing_mm / spacing)
    gradient = np.sqrt(sum(g**2 for g in np.gradient(level, spacing)))
    level = (level / np.maximum(gradient, 0.5)).astype(np.float32)
    # Recess-weighted film follows regional grooves, not a uniform thick ring.
    weight = (0.6 + 0.8 * np.clip(fat / 5, 0, 1)).astype(np.float32)
    envelope = ContinuousEnvelope(background, eligible, level, weight, low, spacing, 0.5, spec)
    # Continuous-cell quadrature enforces *occupied* fluid, not area*thickness.
    lo, hi = 0.02, 2.0
    for _ in range(11):
        envelope.fluid_scale_mm = (lo + hi) / 2
        volume = envelope.integrate(samples=2)["2002"]
        if volume < spec.fluid_volume_ml:
            lo = envelope.fluid_scale_mm
        else:
            hi = envelope.fluid_scale_mm
    envelope.fluid_scale_mm = (lo + hi) / 2
    volume, support = envelope.integrate(return_support=True)
    if abs(volume["2002"] - spec.fluid_volume_ml) > max(0.5, spec.fluid_volume_ml * 0.03):
        raise ValueError(
            "Requested occupied fluid volume cannot be realized within the film bounds"
        )
    new = field.copy()
    centre_rows = np.indices(original.shape).reshape(3, -1).T + low
    new[crop] = envelope.query(centre_rows).reshape(original.shape)
    if not np.array_equal(new[crop][~eligible], original[~eligible]):
        raise AssertionError("Protected ownership changed")
    summary = {
        "status": "experimental",
        "spec": asdict(spec),
        "roi_low": low.tolist(),
        "roi_shape": list(original.shape),
        "occupied_fraction_volume_ml": volume,
        "fractional_support_connectivity": support,
        "integration_4_per_axis_volume_ml": envelope.integrate(samples=4),
        "fluid_scale_mm": envelope.fluid_scale_mm,
        "fluid_local_thickness_range_mm": [
            float(envelope.fluid_scale_mm * weight.min()),
            float(envelope.fluid_scale_mm * weight.max()),
        ],
        "fat_mesh_prior_mm": {
            "min": float(thickness.min()),
            "mean": float(thickness.mean()),
            "max": float(thickness.max()),
        },
        "removed_uniform_connective_voxels": int((original == 2004).sum()),
        "retained_attachment_voxels": int((original == 2005).sum()),
        "inferred_surround_voxels": int((background == INFERRED_SURROUND).sum()),
        "remaining_inferred_surround_voxels": int((new == INFERRED_SURROUND).sum()),
        "centre_label_volume_ml": {
            str(k): int((new == k).sum()) * spacing**3 / 1000 for k in (2001, 2002, 2003)
        },
        "protected_voxels_changed": 0,
        "categorical_connectivity": {
            str(k): component_summary(new == k) for k in (2001, 2002, 2003)
        },
        "limits": [
            "Static diagnostic envelope; patient anatomy and dynamic contact are unqualified.",
            "Microscopic serosa are boundaries, not invented millimetre tissues.",
            "Closing bridges narrow crevices; true vessel reflections/recesses remain unqualified.",
            "Atlas resolution limits accuracy; quadrature does not recover missing anatomy.",
            "Regularized heart/fat envelope; no new ligaments or organ relabelling.",
        ],
    }
    return envelope, new, summary
