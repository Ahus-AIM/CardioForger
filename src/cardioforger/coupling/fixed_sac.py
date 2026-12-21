"""Fixed pericardial sac: backstop contact, local film and global pressure on the heart patch.

The sac (surface 194) is a triangle surface of fixed nodes that belong to no cell; the heart faces it
through the patch (surface 195, the exposed outer surface of heart and fat). Three terms act on the patch:
the signed nearest-point contact of ``SlidingContactBoundary`` as a backstop (zero traction at positive
gap, compressive penalty on penetration, no tangential traction), the local film of stiffness ``k`` that
holds each point to its rest gap with free sliding, and one global pressure from a pressure-volume law of the
film volume (``fixed_sac_law.py``). With a prepared gap field the film and the pressure read the gap from the
field (``film_form`` "field", the default); without it, or with ``film_form`` "search", the film is the
nearest-point law of the contact (no global pressure). There is no fluid unknown.
"""

import math

import torch

from cardioforger.mechanics.sliding_contact import SlidingContactBoundary

SAC_FACE = 194
HEART_PATCH = 195
UNDER_FAT_PATCH = 196  # myocardium under the fat that the sac covers (film_patch 'epicardium')


HEART_LABELS = (30, 31, 32, 33, 34, 35, 36, 37, 40)
WALL_LABELS = (30, 31, 32, 33)  # myocardium: the labels of ``film_stiffness_by_label``
FAT_LABEL = 2001
CROSSED_GROUPS = ("wall", "fat", "wall_under_fat")


def _face_owners(case):
    """Sorted face keys of every cell face with the labels of its owners: (keys, first, second).

    ``second`` is -1 for a boundary face. A face of two cells appears once."""
    return face_owners(case.cells.cpu().numpy(), case.parameters[:, 10].cpu().numpy().astype(int))


def face_owners(cells, labels):
    """``_face_owners`` on arrays: tetrahedra [E, 4] and their material labels [E]."""
    import numpy as np

    pattern = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
    faces = cells[:, pattern]  # [E, 4, 3]
    keys = np.sort(faces.reshape(-1, 3), axis=1).astype(np.int64)
    n = np.int64(int(cells.max()) + 1)
    flat = (keys[:, 0] * n + keys[:, 1]) * n + keys[:, 2]
    owner_label = np.repeat(labels, 4)
    order = np.argsort(flat, kind="stable")
    flat, owner_label, face_rows = flat[order], owner_label[order], faces.reshape(-1, 3)[order]
    first = np.r_[True, flat[1:] != flat[:-1]]
    start = np.nonzero(first)[0]
    count = np.diff(np.r_[start, len(flat)])
    a = owner_label[start]
    b = np.where(count > 1, owner_label[np.minimum(start + 1, len(flat) - 1)], -1)
    return flat[start], a, b, face_rows[start]


def _owned_by_label(case, faces, label):
    """Mask of the surface ``faces`` whose single owning cell has material ``label``."""
    import numpy as np

    keys, a, _, _ = _face_owners(case)
    n = np.int64(int(case.cells.max()) + 1)
    query = np.sort(faces.cpu().numpy(), axis=1).astype(np.int64)
    query_key = (query[:, 0] * n + query[:, 1]) * n + query[:, 2]
    position = np.minimum(np.searchsorted(keys, query_key), len(keys) - 1)
    found = keys[position] == query_key
    return torch.as_tensor(found & (a[position] == label), device=faces.device)


def under_fat_faces(cells, labels):
    """Faces shared by a heart cell and a fat cell (the myocardium under the fat), triples [F, 3]."""
    import numpy as np

    _, a, b, rows = face_owners(cells, labels)
    heart = np.isin(a, HEART_LABELS)
    fat_side = (a == FAT_LABEL) | (b == FAT_LABEL)
    heart_side = heart | np.isin(b, HEART_LABELS)
    return rows[heart_side & fat_side & (a != b)]


class FixedSac:
    def __init__(self, case):
        record = case.metadata.get("fixed_sac")
        if not record:
            raise ValueError("A fixed sac requires prepared 'fixed_sac' case metadata")
        for label in (SAC_FACE, HEART_PATCH):
            if not len(case.surfaces.get(label, ())):
                raise ValueError(f"Fixed sac surface {label} is missing")
        material = case.parameters[:, 10]
        if 161 in case.surfaces or bool(((material == 60) | (material == 61)).any()):
            raise ValueError("Remove the pericardial pad before using a fixed sac")
        nodes = torch.unique(case.surfaces[SAC_FACE])
        used = torch.zeros(len(case.nodes), dtype=torch.bool, device=case.nodes.device)
        used[case.cells.reshape(-1)] = True
        if bool(used[nodes].any()) or not bool(case.fixed[nodes].all()):
            raise ValueError(
                "Fixed sac nodes must be fixed in all directions and belong to no cell"
            )
        self.record = record
        self.alpha = float(record["contact_penalty_pa_per_m"])
        self.search_m = float(record["contact_search_m"])
        self.maximum_penetration_m = float(record["maximum_contact_penetration_m"])
        if not all(
            math.isfinite(v) and v > 0
            for v in (self.alpha, self.search_m, self.maximum_penetration_m)
        ):
            raise ValueError("Fixed sac contact parameters must be positive and finite")
        self.backstop = record.get("backstop", "contact")
        if self.backstop not in ("contact", "none"):
            raise ValueError(f"SacBackstopUnknown: {self.backstop!r}, 'contact' or 'none'")
        self.film_damping = float(record.get("film_damping_pa_s_per_m", 0.0))
        if not (math.isfinite(self.film_damping) and self.film_damping >= 0):
            raise ValueError("The fixed sac film damping must be finite and not negative")
        self.crossed_area_limit = None
        if self.backstop == "none":
            limit = record.get("crossed_area_limit")
            if limit is None or not (math.isfinite(float(limit)) and 0 < float(limit) < 1):
                raise ValueError(f"SacCrossedAreaLimitInvalid: {limit!r} (need 0 < limit < 1)")
            self.crossed_area_limit = float(limit)
        # bilinear film: stiffness ratio below the rest gap (towards the sac), per face kind
        self.outward_ratio = float(record.get("film_outward_stiffness_ratio", 1.0))
        self.outward_ratio_fat = float(record.get("film_outward_stiffness_ratio_fat", 1.0))
        self.outward_width = record.get("film_outward_blend_width_m")
        for ratio in (self.outward_ratio, self.outward_ratio_fat):
            if not (math.isfinite(ratio) and ratio >= 1):
                raise ValueError(f"FilmOutwardRatioInvalid: {ratio} (finite, at least 1)")
        # film stiffness and outward ratio per myocardial wall label (empty: the uniform film)
        self.label_map = {}
        for label, entry in (record.get("film_stiffness_by_label") or {}).items():
            stiffness = float(entry["stiffness_pa_per_m"])
            ratio = float(entry.get("outward_ratio", 1.0))
            if not (
                int(label) in WALL_LABELS
                and math.isfinite(stiffness)
                and stiffness > 0
                and math.isfinite(ratio)
                and ratio >= 1
            ):
                raise ValueError(f"FilmStiffnessByLabelInvalid: {label!r}: {entry!r}")
            self.label_map[int(label)] = (stiffness, ratio)
        self.bilinear = (
            self.outward_ratio != 1.0
            or self.outward_ratio_fat != 1.0
            or any(ratio != 1.0 for _, ratio in self.label_map.values())
        )
        if self.bilinear:
            if self.outward_width is None or not (
                math.isfinite(float(self.outward_width)) and float(self.outward_width) > 0
            ):
                raise ValueError(f"FilmOutwardBlendWidthInvalid: {self.outward_width!r}")
            self.outward_width = float(self.outward_width)
        # Optional local liquid film: a two-sided normal spring about each point's rest gap.
        self.film_stiffness = record.get("film_stiffness_pa_per_m")
        if self.film_stiffness is not None:
            self.film_stiffness = float(self.film_stiffness)
            if not (math.isfinite(self.film_stiffness) and self.film_stiffness > 0):
                raise ValueError("The fixed sac film stiffness must be positive and finite")

    def contact_boundary(self, case):
        reference = case.initial_position if case.initial_position is not None else case.nodes
        field_form = (
            getattr(case, "sac_field", None) is not None
            and self.record.get("film_form", "field") == "field"
        )
        if self.record.get("film_form") == "field" and not field_form:
            raise ValueError("film_form 'field' needs the prepared case/sac_field.npz")
        search = self.search_m
        film = self.film_stiffness
        if self.film_stiffness is not None and not field_form:
            # Every film point keeps a partner: the range reaches the whole sac (bounding-box
            # diagonal). The device search starts from the previous match, so this costs nothing.
            sac_nodes = reference[torch.unique(case.surfaces[SAC_FACE])]
            search = max(
                search, float(torch.linalg.vector_norm(sac_nodes.amax(0) - sac_nodes.amin(0)))
            )
        contact = SlidingContactBoundary(
            reference,
            case.surfaces[HEART_PATCH],
            case.surfaces[SAC_FACE],
            fixed=case.fixed,
            alpha=self.alpha,
            max_distance=search,
            force_mode="balanced",
            free_boundary_normal_only=True,
            film_stiffness=None if field_form else film,
        )
        self.law = None
        if not field_form:
            if self.bilinear:
                raise ValueError(
                    "SacOutwardNeedsFieldForm: the bilinear film belongs to the field form"
                )
            if self.film_damping > 0:
                raise ValueError(
                    "SacDamperNeedsFieldForm: the film damper belongs to the field form"
                )
            if self.backstop == "none":
                raise ValueError(
                    "SacBackstopNeedsFieldForm: backstop 'none' needs the signed gap of the "
                    "prepared field (film_form 'field'), the search form is one-sided"
                )
            return contact
        from cardioforger.coupling.fixed_sac_law import (
            SacBoundary,
            SacLaw,
            SacPressureVolume,
        )
        from cardioforger.mechanics.sac_field import SacField

        if film is None:
            raise ValueError("The field form needs film_stiffness_pa_per_m")
        field = SacField(*case.sac_field, device=reference.device)
        patch, film_scale, volume_faces, face_group = self._film_faces(case, film)
        outward = None
        if self.bilinear:  # per face: the fat's outer faces (group 1) have their own ratio
            outward = torch.where(
                face_group == 1,
                torch.tensor(self.outward_ratio_fat, dtype=case.nodes.dtype, device=patch.device),
                torch.tensor(self.outward_ratio, dtype=case.nodes.dtype, device=patch.device),
            )
            if self.label_map:  # a labeled wall has its own ratio, bare and under the fat
                wall = self._wall_labels(case, patch)
                for label, (_, ratio) in self.label_map.items():
                    outward = outward.masked_fill(wall == label, ratio)
        self.law = SacLaw(
            field,
            patch,
            reference,
            case.fixed,
            film_stiffness_pa_per_m=film,
            film_direction=self.record.get("film_direction", "rest-normal"),
            film_area=self.record.get("film_area", "reference"),
            pressure_volume=SacPressureVolume(**self.record.get("sac_pressure_volume", {})),
            added_fluid_ml=float(self.record.get("added_fluid_ml", 0.0)),
            capacity_reduction_ml=float(self.record.get("capacity_reduction_ml", 0.0)),
            film_fading_half_volume_ml=float(self.record.get("film_fading_half_volume_ml", 100.0)),
            load_ramp_s=self.record.get("load_ramp_s"),
            film_damping_pa_s_per_m=self.film_damping,
            film_scale=film_scale,
            volume_faces=volume_faces,
            face_group=face_group,
            group_names=CROSSED_GROUPS,
            film_outward_stiffness_ratio=1.0 if outward is None else outward,
            film_outward_blend_width_m=self.outward_width,
        )
        return SacBoundary(contact, self.law, backstop=self.backstop == "contact")

    def _film_faces(self, case, film):
        """Faces of the film law, a stiffness factor per face and the faces of the volume term.

        ``film_patch`` 'all' (default): the whole exposed outer surface (tag 195) at the film
        stiffness. 'epicardium': the film acts on the myocardium under the fat (faces shared by a
        heart cell and a fat cell, each with its own rest gap to the sac through the fat) and on the
        bare outer wall, the outer faces of the fat carry ``film_stiffness_fat_pa_per_m`` (default
        0). The volume term and crossed-area measure stay on the exposed outer surface. A bare
        heart has only the outer wall faces."""
        outer = case.surfaces[HEART_PATCH]
        mode = self.record.get("film_patch", "all")
        # group of each face for the crossed-area report: 0 bare wall, 1 outer fat, 2 wall under fat
        on_fat = _owned_by_label(case, outer, FAT_LABEL)
        group = on_fat.to(torch.int64)
        if mode == "all":
            return outer, self._label_scale(case, outer, None, film), None, group
        if mode != "epicardium":
            raise ValueError("film_patch is 'all' or 'epicardium'")
        fat_stiffness = float(self.record.get("film_stiffness_fat_pa_per_m", 0.0))
        if not (math.isfinite(fat_stiffness) and 0.0 <= fat_stiffness <= film):
            raise ValueError("film_stiffness_fat_pa_per_m must be finite, in [0, film stiffness]")
        under = case.surfaces.get(UNDER_FAT_PATCH)
        if under is None or not len(under):
            if bool((case.parameters[:, 10] == FAT_LABEL).any()):
                raise ValueError("film_patch 'epicardium' found no myocardium face under fat")
            return outer, self._label_scale(case, outer, None, film), None, group
        under = under.to(torch.int64)
        scale = torch.cat(
            (
                torch.where(on_fat, fat_stiffness / film, 1.0).to(case.nodes.dtype),
                torch.ones(len(under), dtype=case.nodes.dtype, device=outer.device),
            )
        )
        volume = torch.cat(
            (
                torch.ones(len(outer), dtype=torch.bool, device=outer.device),
                torch.zeros(len(under), dtype=torch.bool, device=outer.device),
            )
        )
        group = torch.cat(
            (group, torch.full((len(under),), 2, dtype=torch.int64, device=group.device))
        )
        patch = torch.cat((outer, under))
        return patch, self._label_scale(case, patch, scale, film), volume, group

    def _wall_labels(self, case, faces):
        """Wall label of each patch face: the myocardial cell owning the face (bare wall, or the
        cell under the fat); -1 for an outer face of the fat."""
        import numpy as np

        keys, first, second, _ = _face_owners(case)
        n = np.int64(int(case.cells.max()) + 1)
        query = np.sort(faces.cpu().numpy(), axis=1).astype(np.int64)
        query_key = (query[:, 0] * n + query[:, 1]) * n + query[:, 2]
        position = np.minimum(np.searchsorted(keys, query_key), len(keys) - 1)
        found = keys[position] == query_key
        a, b = first[position], second[position]
        label = np.where(np.isin(a, WALL_LABELS), a, np.where(np.isin(b, WALL_LABELS), b, -1))
        return torch.as_tensor(np.where(found, label, -1), device=faces.device)

    def _label_scale(self, case, patch, scale, film):
        """The per-face stiffness factor with the labeled walls at their own stiffness over ``film``.

        ``scale`` is the factor of the film patch (None: all ones); without a label map it is
        returned unchanged, so a uniform film keeps its arithmetic."""
        if not self.label_map:
            return scale
        if scale is None:
            scale = torch.ones(len(patch), dtype=case.nodes.dtype, device=patch.device)
        wall = self._wall_labels(case, patch)
        scale = scale.clone()
        for label, (stiffness, _) in self.label_map.items():
            scale[wall == label] = stiffness / film
        return scale

    @property
    def identity(self):
        film = {}
        if self.film_stiffness is not None:
            film = {
                "film": "two-sided normal spring k (g - g0) about each point's rest gap at the "
                "loaded start state, g the plain distance to the fixed sac with the rest-state sign "
                "(no free-rim rule), along the sac's unit normal at the rest-state nearest point "
                "held fixed (Pfaller et al. 2019 pericardial boundary condition), unbounded "
                "nearest-point search",
                "film_stiffness_pa_per_m": self.film_stiffness,
            }
        law = getattr(self, "law", None)
        return (
            film
            | {
                "model": "fixed-hull-sac-sliding-contact-v3-free-boundary-normal-only",
                "contact": "signed frictionless penalty at the closest fixed sac triangle feature",
                "contact_penalty_pa_per_m": self.alpha,
                "contact_search_m": self.search_m,
                "maximum_contact_penetration_m": self.maximum_penetration_m,
                "surfaces_sac_heart": [SAC_FACE, HEART_PATCH],
                "fluid": "none",
            }
            | ({} if law is None else {"field_law": law.identity})
            | (
                {}
                if self.record.get("film_patch", "all") == "all"
                else {
                    "film_patch": self.record["film_patch"],
                    "film_stiffness_fat_pa_per_m": self.record.get(
                        "film_stiffness_fat_pa_per_m", 0.0
                    ),
                }
            )
            | (
                {
                    "film_stiffness_by_label": {
                        str(label): {"stiffness_pa_per_m": stiffness, "outward_ratio": ratio}
                        for label, (stiffness, ratio) in self.label_map.items()
                    },
                    "film_stiffness_by_label_damper": "scales with the face stiffness factor",
                }
                if self.label_map
                else {}
            )
            | (
                {
                    "film_outward_stiffness_ratio": self.outward_ratio,
                    "film_outward_stiffness_ratio_fat": self.outward_ratio_fat,
                    "film_outward_blend_width_m": self.outward_width,
                }
                if self.bilinear
                else {}
            )
            | (
                {"backstop": "none", "crossed_area_limit": self.crossed_area_limit}
                if self.backstop == "none"
                else {}
            )
        )

    def contact_valid(self, contact, position):
        law = getattr(self, "law", None)
        if self.backstop == "none":
            # no hard contact: the wall may cross the sac over at most ``crossed_area_limit`` of the
            # facing area; named refusal ``SacCrossedAreaExceeded``
            fraction, _ = law.crossed(position)
            return (fraction <= self.crossed_area_limit) & ~law.failed(position)
        gap, active = contact.signed_gaps(position)
        valid = active.any() & (gap.masked_fill(~active, 0) >= -self.maximum_penetration_m).all()
        law = getattr(self, "law", None)
        return valid if law is None else valid & ~law.failed(position)

    def report(self, position, contact):
        gap, active = contact.signed_gaps(position)
        masked = gap.masked_fill(~active, float("inf"))
        report = {
            "minimum_matched_gap_mm": masked.min() * 1000,
            "matched_contact_fraction": active.to(gap.dtype).mean(),
            "penetrating_contact_fraction": (active & (gap < 0)).to(gap.dtype).mean(),
        }
        law = getattr(self, "law", None)
        if law is not None and self.backstop == "none":
            fraction, depth = law.crossed(position)
            report |= {
                "sac_crossed_area_fraction": fraction,
                "sac_crossed_depth_mm": depth * 1000,
                **{
                    f"sac_crossed_{kind}_{name}": value * scale
                    for name, (share, deepest) in law.crossed_by_group(position).items()
                    for kind, value, scale in (
                        ("area_fraction", share, 1.0),
                        ("depth_mm", deepest, 1000.0),
                    )
                    if kind == "depth_mm" or name != "wall_under_fat"
                },
                "sac_crossed_area_exceeded": (fraction > self.crossed_area_limit).to(
                    fraction.dtype
                ),
            }
        if law is not None:
            return report | law.report(position)
        if self.film_stiffness is not None:
            traction = contact.film_traction(position)
            excess = (traction / self.film_stiffness).masked_fill(~active, 0)
            rest = contact.film_rest_gap.abs()
            report |= {
                # A loose sac shows here: points far from the sac sit near the medial axis of
                # its pockets, where the nearest sheet can change.
                "film_rest_gap_max_mm": rest.max() * 1000,
                "film_rest_gap_points_over_10mm": (rest > 0.010).sum(),
                "film_rest_gap_points_over_20mm": (rest > 0.020).sum(),
                "film_points": torch.as_tensor(rest.numel(), device=rest.device),
                "film_traction_mean_abs_pa": traction.abs().mean(),
                "film_traction_max_abs_pa": traction.abs().max(),
                "film_largest_opening_mm": excess.max() * 1000,
                "film_largest_closing_mm": -excess.min() * 1000,
            }
        return report
