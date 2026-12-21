"""The ``us`` position of the chest field as an analytic map, not a second volume.

The accepted ultrasound anatomy moves lung and chest-wall tissue by one smooth Gaussian
translation (``gaussian_chest.GaussianChest``), the ribs and sternum by rigid poses
(``gaussian_scene.GaussianScene``) and leaves every other chest organ in place. This module
evaluates that same construction at query time on the GPU: a query point is classified in the
reference field (``chest_field.ChestField``) after the inverse Gaussian map, the inverse rigid
bone poses and the fixed-organ override, exactly the rules of ``GaussianScene.classify``.

Differences from the stored ``us`` volume, by construction and reported by the audit: the map is
sampled continuously (trilinear weights) where the volume holds nearest-voxel lookups; the layer
that lung and wall tissue move as is extended through fixed organs and bones by the nearest
movable class on a coarse (``HELPER_STEP`` voxel) helper lattice built once from the field; and the
heart footprint, the pericardial layers and the vessel layers are not part of this map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi
import torch
from scipy.spatial.transform import Rotation

from cardioforger.anatomy import labels as label_codes
from cardioforger.anatomy.chest_field import QUERY_CHUNK, ChestField

UNKNOWN = label_codes.UNKNOWN
INVERSE_TOLERANCE_MM = 1e-4
INVERSE_MAX_ITERATIONS = 128
HELPER_STEP = 2
"""Voxel stride of the nearest-movable-class lattice (about 2 mm)."""
BONE_MARGIN_MM = 2.0


@dataclass
class InverseReport:
    """Last inverse solve: iterations used and the residual ``max |F(x) - p|`` in mm."""

    iterations: int
    residual_mm: float


class UsChestMap:
    """Chest-field queries in the ``us`` position."""

    def __init__(
        self,
        field: ChestField,
        *,
        centre_mm,
        translation_mm,
        sigma_mm,
        bone_poses: dict,
        lung_codes,
        movable_wall_codes,
        bone_codes,
        device,
        bone_points=None,
        helper=None,
    ):
        """``bone_points`` (``{code: voxel centers [n,3] mm}``) and ``helper`` (``(codes, stride)``:
        the nearest movable class on a coarse lattice) are optional precomputed chest data (the
        chest asset); without them both are derived from the field's code volume, as before."""
        self.field = field
        self.device = torch.device(device)
        self.lung_codes = tuple(int(c) for c in lung_codes)
        self.wall_codes = tuple(int(c) for c in movable_wall_codes)
        self.bone_codes = tuple(int(c) for c in bone_codes)
        self.sigma_mm = float(sigma_mm)
        d = self.device
        self.centre = torch.tensor(np.asarray(centre_mm, float), dtype=torch.float32, device=d)
        self.translation = torch.tensor(
            np.asarray(translation_mm, float), dtype=torch.float32, device=d
        )
        if float(np.linalg.norm(translation_mm)) / (self.sigma_mm * np.sqrt(np.e)) >= 0.8:
            raise ValueError("Gaussian gradient is too large for a safely invertible field")
        self.report = InverseReport(0, 0.0)
        self._soft = torch.tensor(
            sorted({*self.lung_codes, *self.wall_codes}), dtype=torch.int32, device=d
        )
        self._bones = {}
        codes = field.code_volume() if bone_points is None or helper is None else None
        for code in self.bone_codes:
            pose = bone_poses.get(code)
            if pose is None:
                continue
            if bone_points is not None:
                mm = bone_points.get(code)
                if mm is None or not len(mm):
                    continue
            else:
                points = np.argwhere(codes == code)
                if not len(points):
                    continue
                mm = field.origin_mm + points * field.spacing_mm
            matrix = Rotation.from_rotvec(
                np.asarray(pose["rotation_vector_rad"], float)
            ).as_matrix()
            moved = (mm - pose["pivot_mm"]) @ matrix.T + pose["pivot_mm"] + pose["translation_mm"]
            self._bones[code] = {
                "pivot": torch.tensor(pose["pivot_mm"], dtype=torch.float32, device=d),
                "translation": torch.tensor(pose["translation_mm"], dtype=torch.float32, device=d),
                "matrix": torch.tensor(matrix, dtype=torch.float32, device=d),
                "low": torch.tensor(moved.min(0) - BONE_MARGIN_MM, dtype=torch.float32, device=d),
                "high": torch.tensor(moved.max(0) + BONE_MARGIN_MM, dtype=torch.float32, device=d),
            }
        if helper is None:
            self._build_helper(codes)
        else:
            self._set_helper(*helper)

    # ---------------------------------------------------------------- construction
    def _set_helper(self, nearest, stride):
        self._helper = torch.as_tensor(np.asarray(nearest, np.int32), device=self.device)
        self._helper_origin = torch.tensor(
            self.field.origin_mm, dtype=torch.float32, device=self.device
        )
        self._helper_step = float(self.field.spacing_mm * stride)

    def _build_helper(self, codes):
        """Nearest movable (lung or wall) class on a coarse lattice, for layer holes."""
        stride = HELPER_STEP
        coarse = codes[::stride, ::stride, ::stride]
        movable = np.isin(coarse, [*self.lung_codes, *self.wall_codes])
        _, where = ndi.distance_transform_edt(~movable, return_indices=True)
        nearest = coarse[tuple(where)].astype(np.int32)
        self._helper = torch.tensor(nearest, dtype=torch.int32, device=self.device)
        self._helper_origin = torch.tensor(
            self.field.origin_mm, dtype=torch.float32, device=self.device
        )
        self._helper_step = float(self.field.spacing_mm * stride)

    # ---------------------------------------------------------------- the Gaussian map
    def _weight(self, x):
        r = x - self.centre
        return torch.exp(-(r * r).sum(-1) / np.float32(2 * self.sigma_mm**2))

    def forward(self, points):
        """``F(x) = x + translation * exp(-|x - center|^2 / (2 sigma^2))`` (torch, FP32)."""
        return points + self._weight(points)[:, None] * self.translation

    def inverse(self, points):
        """Pre-image ``x`` with ``F(x) = p`` by fixed-point iteration on the GPU (FP32).

        The map is a contraction of factor ``|t| / (sigma sqrt(e))`` (below 0.8 by construction),
        so the iteration converges geometrically; it stops when the largest update is below
        ``INVERSE_TOLERANCE_MM`` and raises after ``INVERSE_MAX_ITERATIONS``. ``self.report``
        holds the iteration count and the residual ``max |F(x) - p|`` of the last call."""
        x = points.clone()
        iteration = 0
        while True:
            iteration += 1
            updated = points - self._weight(x)[:, None] * self.translation
            change = float((updated - x).abs().amax())
            x = updated
            if change < INVERSE_TOLERANCE_MM:
                break
            if iteration >= INVERSE_MAX_ITERATIONS:
                raise RuntimeError("Gaussian inverse did not converge")
        residual = float((self.forward(x) - points).abs().amax())
        self.report = InverseReport(iteration, residual)
        return x

    # ---------------------------------------------------------------- classification
    def _layer(self, q, refine_material=None):
        """Class of the movable layer at pre-image points: reference class where it is lung,
        wall or air, else the nearest movable class (through fixed organs and bones)."""
        reference = self.field.classify(q, self.device)
        movable = torch.isin(reference, self._soft) | (reference == label_codes.AIR)
        hole = ~movable & (reference != UNKNOWN)
        if refine_material is not None:
            # Helper-filled regions lack a direct classified material point.
            direct = ~hole
            reference[direct] = refine_material(reference[direct], q[direct])
        if hole.any():
            h = self._helper
            ix = torch.floor((q[hole] - self._helper_origin) / self._helper_step + 0.5).long()
            shape = torch.tensor(h.shape, device=self.device)
            ix = torch.minimum(torch.clamp(ix, min=0), shape - 1)
            reference[hole] = h[ix[:, 0], ix[:, 1], ix[:, 2]]
        return reference

    def _chunk(self, p, original=None, refine_material=None):
        if original is None:
            original = self.field.classify(p, self.device)
        q = self.inverse(p)
        moving = self._layer(q, refine_material)
        free = (
            (original == label_codes.AIR)
            | (original == UNKNOWN)
            | torch.isin(original, self._soft)
            | torch.isin(
                original, torch.tensor(self.bone_codes, dtype=torch.int32, device=self.device)
            )
        )
        fixed_material = original if refine_material is None else refine_material(original, p)
        moving = torch.where(free, moving, fixed_material)
        for code, bone in self._bones.items():
            active = ((p >= bone["low"]) & (p <= bone["high"])).all(-1) & free
            if not active.any():
                continue
            pre = (p[active] - bone["pivot"] - bone["translation"]) @ bone["matrix"] + bone["pivot"]
            owns = self.field.classify(pre, self.device) == code
            index = torch.nonzero(active)[:, 0][owns]
            moving[index] = (
                code
                if refine_material is None
                else refine_material(torch.full_like(index, code, dtype=torch.int32), pre[owns])
            )
        return moving

    def classify_with_material(self, points, refine_material):
        """Classify with source-coordinate material refinement."""
        return self.classify(points, refine_material=refine_material)

    def classify(self, points_mm, original=None, chunk=QUERY_CHUNK, *, refine_material=None):
        """Class code at points (mm) of the ``us`` position (65535 where unknown).

        ``original``: the reference-field classes at the same points (an int32 CUDA tensor), when
        the caller has them already (the same query would be repeated otherwise).

        ``chunk``: points per pass (the inverse stops when its largest update of a pass is below
        the tolerance; a larger pass trades device memory for fewer launches and host syncs).

        ``refine_material`` receives the winning base class and its patient-space reference
        point. It can refine directly sampled ownership on the fixed, Gaussian or rigid-bone
        paths without changing their geometric selection.

        numpy in gives uint16 out; a torch tensor in gives an int32 tensor on the device."""
        is_array = not isinstance(points_mm, torch.Tensor)
        pts = torch.as_tensor(points_mm).to(device=self.device, dtype=torch.float32).reshape(-1, 3)
        out = []
        with torch.no_grad():
            out.extend(
                self._chunk(
                    pts[s : s + chunk],
                    None if original is None else original[s : s + chunk],
                    refine_material,
                )
                for s in range(0, len(pts), chunk)
            )
        result = torch.cat(out)
        return result.cpu().numpy().astype(np.uint16) if is_array else result
