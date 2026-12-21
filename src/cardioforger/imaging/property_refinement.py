"""Experimental local property residuals, before scanner acquisition.

Labels remain shared anatomy; this first trained head predicts CT HU only.
No image-space corrections, coordinates, CT intensities or subject identifiers
are network inputs. Five 3-cubed convolutions have an 11-voxel receptive field.
"""

import hashlib
import itertools
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from cardioforger.imaging.property_anatomy import (
    CLASSES,
    SCALES_HU,
    neural_name,
)


def validate_spec(spec):
    required = {"schema", "checkpoint", "sha256", "strength", "tile", "provenance"}
    if (
        not isinstance(spec, dict)
        or required - spec.keys()
        or spec.keys() - required - {"reuse_tiles"}
    ):
        raise ValueError("Invalid property-refinement configuration")
    if "reuse_tiles" in spec and type(spec["reuse_tiles"]) is not bool:
        raise ValueError("reuse_tiles must be a boolean")
    strength = spec["strength"]
    if (
        type(spec["schema"]) is not int
        or spec["schema"] != 1
        or type(strength) not in (int, float)
        or not math.isfinite(strength)
        or not 0 <= strength <= 1
    ):
        raise ValueError("Property refinement requires schema 1 and strength 0..1")
    if type(spec["tile"]) is not int or spec["tile"] < 1:
        raise ValueError("Property refinement tile must be a positive integer")
    for key in ("checkpoint", "sha256", "provenance"):
        if not isinstance(spec[key], str) or not spec[key].strip():
            raise ValueError(f"Property refinement requires a nonempty {key}")
    if len(spec["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in spec["sha256"]):
        raise ValueError("Property refinement requires a SHA256 checkpoint hash")


class PropertyResidual(nn.Module):
    """Small FP32 network; zero final layer exactly preserves the input mapping."""

    halo = 5

    def __init__(self, width=8):
        super().__init__()
        self.width = width
        layers = []
        for i in range(5):
            layers.append(
                nn.Conv3d(
                    len(CLASSES) + 1 if i == 0 else width, 1 if i == 4 else width, 3, padding=1
                )
            )
            if i < 4:
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, labels, baseline_hu):
        features = F.one_hot(labels.long(), len(CLASSES)).movedim(-1, 1).float()
        features = torch.cat((features, baseline_hu[:, None] / 1000), dim=1)
        scale = torch.as_tensor(SCALES_HU, device=labels.device)[labels.long()]
        delta = scale * torch.tanh(self.net(features)[:, 0])
        # Never clip an existing configured prior when the residual is zero.
        lower = (-1000 - baseline_hu).clamp(max=0)
        upper = (3000 - baseline_hu).clamp(min=0)
        return baseline_hu + delta.clamp(min=lower, max=upper)

    def tiled(self, labels, baseline_hu, tile=64, *, cache=None):
        """Exact halo tiling, bounded feature storage, with autograd retained."""
        if labels.ndim != 3 or labels.shape != baseline_hu.shape or tile < 1:
            raise ValueError("Expected matching 3D labels/HU and positive tile size")
        if cache is not None:
            if baseline_hu.requires_grad or any(p.requires_grad for p in self.parameters()):
                raise ValueError("Property tile reuse requires frozen weights and inputs")
            stamp = (
                id(self),
                tuple(labels.shape),
                baseline_hu.dtype,
                baseline_hu.device,
                tile,
                tuple(p._version for p in self.parameters()),
            )
            if cache.get("identity") != stamp:
                cache.clear()
                cache["identity"] = stamp
        result = torch.empty_like(baseline_hu)
        for start in itertools.product(*(range(0, n, tile) for n in labels.shape)):
            end = tuple(min(a + tile, n) for a, n in zip(start, labels.shape, strict=True))
            lo = tuple(max(0, a - self.halo) for a in start)
            hi = tuple(min(n, b + self.halo) for n, b in zip(labels.shape, end, strict=True))
            read = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
            crop = tuple(slice(a - low, b - low) for a, b, low in zip(start, end, lo, strict=True))
            write = tuple(slice(a, b) for a, b in zip(start, end, strict=True))
            previous = None if cache is None else cache.get(start)
            if (
                previous is not None
                and torch.equal(labels[read], previous[0])
                and torch.equal(baseline_hu[read], previous[1])
            ):
                result[write] = previous[2]
                continue
            scales = torch.as_tensor(SCALES_HU, device=labels.device)[labels[write].long()]
            if bool((scales != 0).any()):
                value = self(labels[read][None], baseline_hu[read][None])[0][crop]
            else:
                value = baseline_hu[write]
            result[write] = value
            if cache is not None:
                cache[start] = (
                    labels[read].detach().clone(),
                    baseline_hu[read].detach().clone(),
                    value.detach().clone(),
                )
        return result


def anatomical_class(name, role):
    return neural_name(name)


class CTPropertyRefiner:
    """Pinned optional adapter for the canonical CT material-volume stage."""

    def __init__(self, config, device):
        path = Path(config)
        spec = json.loads(path.read_text())
        validate_spec(spec)
        checkpoint = path.parent / spec["checkpoint"]
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError("Property-refinement checkpoint hash mismatch")
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved["classes"] != list(CLASSES) or saved["schema"] != 1:
            raise ValueError("Property-refinement checkpoint vocabulary/schema differs")
        self.model = PropertyResidual(saved["width"]).to(device).eval()
        self.model.load_state_dict(saved["state_dict"], strict=True)
        self.model.requires_grad_(False)
        self.spec, self.spacing_m = spec, saved["spacing_m"]
        self._cache_key, self._tile_cache = None, {}
        self.metadata = {
            **spec,
            "checkpoint": str(checkpoint.resolve()),
            "spacing_m": self.spacing_m,
            "classes": list(CLASSES),
            "receptive_field_voxels": 11,
            "qualification": "experimental CT only",
            "tile_reuse": spec.get("reuse_tiles", True),
        }

    def refine(self, raster, hu, assignment):
        from cardioforger.imaging.parts import part_ids

        if abs(raster.grid.spacing_m - self.spacing_m) > 1e-9:
            raise ValueError("Property-refinement voxel spacing differs from training")
        lut = torch.zeros(max(part_ids().values()) + 1, device=hu.device, dtype=torch.long)
        for name, part in assignment.parts.items():
            lut[part_ids()[name]] = CLASSES.index(anatomical_class(name, part.role))
        labels = lut[raster.part_id.long()]
        if self.spec["strength"] == 0:
            return hu
        cache = None
        if (
            self.spec.get("reuse_tiles", True)
            and not hu.requires_grad
            and not any(p.requires_grad for p in self.model.parameters())
        ):
            key = (
                raster.grid,
                hu.dtype,
                hu.device,
                self.spec["tile"],
                tuple(p._version for p in self.model.parameters()),
            )
            if key != self._cache_key:
                self._cache_key, self._tile_cache = key, {}
            cache = self._tile_cache
        predicted = self.model.tiled(labels, hu, self.spec["tile"], cache=cache)
        return hu + self.spec["strength"] * (predicted - hu)
