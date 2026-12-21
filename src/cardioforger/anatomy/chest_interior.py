"""The chest interior overlay (``chest-interior-v1``): a CT/MR material overlay on the chest field.

The chest field (``chest_field.py``) knows one class per bone, one chest-wall muscle class, the lung
lobes and the bowel organs. Inside those classes the source CT carries structure that the class
volume cannot: cortex against marrow in the bones, fat planes and cartilage in the wall, gas in
the bowel, the density of the lung. This module stores that structure as one companion array of
small codes on the grid of the chest field and applies it at query time.

* Geometry stays as it is: the class codes of the chest field, the pose fit, the bone distance
  fields and every geometry consumer never see an overlay code. Only the scanner layer
  (``imaging.scene.anatomy``) asks for ``InteriorChest``, and only when its spec declares
  ``chest_interior``; without that the layer is the one it always was.
* The overlay is declared for the ``ct_mr`` position (bone, wall and bowel never move there; lung
  class is read through the accommodation of the mediastinum, with the same pull-back as the class
  itself). The ``us`` position keeps the chest as it was: the rigid rib poses and the Gaussian chest
  map of that position would have to carry the overlay (open item, recorded by the layer).

Layout of a directory: ``manifest.json`` and ``overlay.npy`` (uint8 ``[nx, ny, nz]`` over the crop
``crop_lo``/``crop_shape`` of the field grid; 0 = no overlay, value ``v`` = overlay code
``CODE_BASE + v``; an overlay applies only where the class of the point is of its family
for). Built by ``cardioforger/components/chest_fit/chest_interior_build.py`` from the CT of the case.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

FORMAT = "chest-interior-v1"
CODE_BASE = 4000
MANIFEST, OVERLAY_FILE = "manifest.json", "overlay.npy"

BONE, WALL, BOWEL, LUNG, PORTAL, HEPATIC = 1, 2, 3, 4, 5, 6  # families of base classes
LUNG_LEVELS = 8

# overlay value -> (scanner part name, family of the base class it replaces)
VALUES = {
    1: ("scene:chest_interior:bone_cortex", BONE),
    2: ("scene:chest_interior:marrow_water_rich", BONE),
    3: ("scene:chest_interior:marrow_mixed", BONE),
    4: ("scene:chest_interior:marrow_fatty", BONE),
    5: ("scene:chest_interior:wall_fat", WALL),
    6: ("scene:chest_interior:costal_cartilage", WALL),
    7: ("scene:chest_interior:bowel_gas", BOWEL),
    8: ("scene:chest_interior:portal_splenic_lumen", PORTAL),
    9: ("scene:chest_interior:intrahepatic_lumen", HEPATIC),
    **{10 + k: (f"scene:chest_interior:lung_density_{k}", LUNG) for k in range(LUNG_LEVELS)},
}
WITHHELD = {
    6: "costal cartilage proxy (HU 80-220 next to ribs/sternum): withheld, it lands on the partial-"
    "volume halo of the whole rib length, not on cartilage; the overlay never applies it"
}
WALL_CLASS_NAMES = ("Muscle (other)",)
BOWEL_CLASS_NAMES = ("Stomach", "Small intestine", "Duodenum", "Colon", "Bowel space")


DEFAULT_FAMILY_NAMES = ("bone", "wall", "bowel", "lung")
FAMILY_NAMES = {
    "bone": BONE,
    "wall": WALL,
    "bowel": BOWEL,
    "lung": LUNG,
    "portal": PORTAL,
    "hepatic": HEPATIC,
}
PORTAL_SPLENIC_CLASS = "Portal vein and splenic vein"


def values_of_families(names=None):
    """Overlay values of the named families. Blood lumen families require explicit opt-in."""
    names = DEFAULT_FAMILY_NAMES if names is None else names
    unknown = set(names) - set(FAMILY_NAMES)
    if unknown or not names:
        raise ValueError(f"chest_interior_families: choose from {sorted(FAMILY_NAMES)}")
    wanted = {FAMILY_NAMES[n] for n in names}
    return tuple(v for v, (_, family) in VALUES.items() if family in wanted and v not in WITHHELD)


def normalized_families(names=None):
    """Sorted family names, with the earlier four families selected by default."""
    values_of_families(names)
    return tuple(sorted(DEFAULT_FAMILY_NAMES if names is None else names))


def code_of(value):
    return CODE_BASE + int(value)


def families(classes):
    """``{class code: family}`` of the model class table (bone, chest-wall muscle, bowel, lung)."""
    out = {}
    for key, entry in classes.items():
        code = int(key)
        if code >= CODE_BASE:
            continue
        if entry.get("category") == "bone":
            out[code] = BONE
        elif entry.get("category") == "lung":
            out[code] = LUNG
        elif entry["name"] in WALL_CLASS_NAMES:
            out[code] = WALL
        elif entry["name"] in BOWEL_CLASS_NAMES:
            out[code] = BOWEL
        elif entry["name"] == PORTAL_SPLENIC_CLASS:
            out[code] = PORTAL
        elif entry["name"] == "Liver":
            out[code] = HEPATIC
    return out


def overlay_codes(values=None):
    """Overlay class codes that a layer with this overlay owns (all, or those of ``values``)."""
    return [code_of(v) for v in (VALUES if values is None else values)]


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class ChestInterior:
    """The overlay array with its grid and the manifest that records how it was made."""

    overlay: np.ndarray  # uint8, the crop
    crop_lo: tuple
    spacing_mm: float
    origin_mm: tuple  # center of voxel 0 of the whole field grid
    manifest: dict
    directory: Path | None = None

    @property
    def identity(self):
        return self.manifest["overlay_sha256"]

    @staticmethod
    def load(directory, verify=True):
        directory = Path(directory)
        manifest = json.loads((directory / MANIFEST).read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError(f"{directory}: not a {FORMAT} directory")
        path = directory / OVERLAY_FILE
        if verify and file_digest(path) != manifest["overlay_sha256"]:
            raise ValueError(f"{path}: content differs from its manifest")
        overlay = np.load(path, mmap_mode="r")
        if tuple(overlay.shape) != tuple(manifest["crop_shape"]):
            raise ValueError(f"{path}: shape {overlay.shape} differs from the manifest")
        grid = manifest["grid"]
        return ChestInterior(
            overlay,
            tuple(manifest["crop_lo"]),
            float(grid["spacing_mm"]),
            tuple(grid["origin_mm"]),
            manifest,
            directory,
        )

    def require_matches(self, chest_field_sha256, grid):
        """Refuse, by name, an overlay built for another chest field or grid than the model's."""
        built = self.manifest["chest_field_decoded_sha256"]
        if chest_field_sha256 is not None and built != chest_field_sha256:
            raise ValueError(
                f"chest interior overlay {self.identity[:12]} was built for chest field "
                f"{built[:12]}, the model uses chest field {chest_field_sha256[:12]}: rebuild the "
                "overlay for this model (chest_interior_build) or render without it"
            )
        theirs = self.manifest["grid"]
        if (
            abs(theirs["spacing_mm"] - grid["spacing_mm"]) > 1e-9
            or list(theirs["shape"]) != list(grid["shape"])
            or any(
                abs(a - b) > 1e-6
                for a, b in zip(theirs["origin_mm"], grid["origin_mm"], strict=True)
            )
        ):
            raise ValueError(
                f"chest interior overlay {self.identity[:12]} is on another grid than the model's"
            )

    def with_chest_scale(self, similarity):
        """The overlay on the grid of a chest scaled by a similarity (``chest_scale.Similarity``, a
        model fitted with ``--chest-scale``): the voxel codes are shared, the grid is the scaled
        chest's (``origin' = c + s (origin - c)``, ``spacing' = s spacing``, as the chest asset
        scales its own grid). The overlay identity (its sha256) is the unscaled overlay's; the
        scale is recorded beside it. ``None``: the overlay as it is."""
        if similarity is None:
            return self
        grid = self.manifest["grid"]
        origin = [float(x) for x in similarity.point(np.asarray(grid["origin_mm"], float))]
        scaled = {
            **grid,
            "spacing_mm": similarity.scale * float(grid["spacing_mm"]),
            "origin_mm": origin,
        }
        manifest = {**self.manifest, "grid": scaled, "chest_scale": similarity.scale}
        return ChestInterior(
            self.overlay,
            self.crop_lo,
            scaled["spacing_mm"],
            tuple(origin),
            manifest,
            self.directory,
        )

    def digest_record(self):
        """What a layer identity and a receipt record about the overlay."""
        m = self.manifest
        return {
            "format": FORMAT,
            "overlay_sha256": m["overlay_sha256"],
            "chest_field_decoded_sha256": m["chest_field_decoded_sha256"],
            "rules": m["rules"],
            **({"chest_scale": m["chest_scale"]} if "chest_scale" in m else {}),
        }


class InteriorChest:
    """A chest object (the input of ``AccommodatedChest``) whose codes carry the overlay.

    ``classify(points)`` is the class of the wrapped chest, replaced by the overlay code where the
    overlay at the (nearest voxel of the) point is of the family of that class. Everything else of
    the wrapped chest (``leading``, ``surface``, ...) is passed through unchanged."""

    def __init__(self, chest, interior, classes, device="cuda:0", values=None):
        self.chest, self.interior = chest, interior
        self.device = torch.device(device)
        self.values = tuple(sorted(values_of_families() if values is None else values))
        fam = families(classes)
        self._family = torch.zeros(65536, dtype=torch.uint8, device=self.device)
        for code, family in fam.items():
            self._family[code] = family
        self._value_family = torch.zeros(256, dtype=torch.uint8, device=self.device)
        for value, (_, family) in VALUES.items():
            if value in self.values:
                self._value_family[value] = family
        self._overlay = torch.from_numpy(np.ascontiguousarray(interior.overlay)).to(self.device)
        self._lo = torch.tensor(interior.crop_lo, dtype=torch.int64, device=self.device)
        self._shape = torch.tensor(interior.overlay.shape, dtype=torch.int64, device=self.device)
        self._origin = torch.tensor(interior.origin_mm, dtype=torch.float64, device=self.device)

    def values_at(self, points):
        """Overlay value (uint8) at points (mm of the chest frame): 0 outside the crop."""
        p = torch.as_tensor(points).to(device=self.device).reshape(-1, 3).double()
        index = torch.round((p - self._origin) / self.interior.spacing_mm).long() - self._lo
        inside = ((index >= 0) & (index < self._shape)).all(1)
        index = torch.where(inside[:, None], index, torch.zeros_like(index))
        value = self._overlay[index[:, 0], index[:, 1], index[:, 2]]
        return torch.where(inside, value, torch.zeros_like(value))

    def refine_codes(self, codes, reference_points):
        """Refine only exact host classes at their selected patient-space reference points."""
        code = torch.as_tensor(codes, device=self.device).to(torch.int32)
        value = self.values_at(reference_points)
        replace = (value > 0) & (
            self._family[code.clamp(0, 65535).long()] == self._value_family[value.long()]
        )
        replace &= self._value_family[value.long()] > 0
        return torch.where(replace, CODE_BASE + value.to(torch.int32), code)

    def classify(self, points, *args, **kwargs):
        transported = getattr(self.chest, "classify_with_material", None)
        if transported is not None:
            return transported(points, self.refine_codes, *args, **kwargs)
        out = self.chest.classify(points, *args, **kwargs)
        code = self.refine_codes(out[0] if isinstance(out, tuple) else out, points)
        return (
            code.cpu().numpy().astype(np.uint16) if not isinstance(points, torch.Tensor) else code
        )

    def __getattr__(self, name):
        return getattr(self.chest, name)
