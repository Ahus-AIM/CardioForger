"""Shared prepared anatomical geometry for CT, MR and US; no fitting in a renderer."""

import dataclasses
import json
import math
import operator
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from cardioforger.anatomy import chest_labels
from cardioforger.anatomy import labels as vocab
from cardioforger.anatomy.heart_motion import VERSION as MOTION_VERSION
from cardioforger.anatomy.heart_motion import HeartAttachedMotion
from cardioforger.anatomy.model import AnatomicalModel, Position
from cardioforger.imaging import parts as mp
from cardioforger.imaging.anatomy_materials import load_anatomy_materials
from cardioforger.imaging.scene.categorical import CategoricalVolume
from cardioforger.imaging.scene.layer import LayerInterface, LayerScatterers, _digest


def _native(code, part):
    return vocab.is_native(code) or part == chest_labels.HEART


def _rf_radius_certificate(fixed, moving, motion):
    """Reference-only certificate; moving vertices use an audited displacement reach."""
    fixed = tuple(fixed)
    cached = None
    # Reference identities belong to this certificate; only their mutation
    # counters need to be read again on each call.
    references = (*fixed, moving)
    version = operator.attrgetter("_version")

    def reference_radii(origin):
        nonlocal cached
        try:
            key = (
                id(origin),
                origin._version,
                tuple(map(version, references)),
            )
        except (AttributeError, RuntimeError):
            key = None
        if key is not None and cached is not None and cached[0] is origin and cached[1] == key:
            static_radius, mobile_radius = cached[2:]
        else:

            def radius(points):
                return float((points.double() - origin).norm(dim=1).max()) if len(points) else 0.0

            static_radii = [radius(points) for points in fixed]
            if any(not math.isfinite(value) for value in static_radii):
                return None
            static_radius = max(static_radii, default=0.0)
            mobile_radius = radius(moving)
            if key is not None:
                cached = (origin, key, static_radius, mobile_radius)
        return static_radius, mobile_radius

    def fixed_radius(origin):
        """Exact attained radius of stationary output vertices, with no margin."""
        radii = reference_radii(origin)
        if radii is None or not any(len(points) for points in fixed):
            return None
        static, mobile = radii
        return static if math.isfinite(static) and math.isfinite(mobile) else None

    def bound(frames, origin, selection=None, *, motion_reach=None):
        reach = 0.0
        if motion is not None and len(moving):
            if motion_reach is not None:
                reach = motion_reach(motion)
            elif callable(getattr(motion, "forward_reach_m", None)):
                reach = max((motion.forward_reach_m(f.positions_m) for f in frames), default=0)
            else:
                return None
            if reach is None or not math.isfinite(reach) or reach < 0:
                return None
        radii = reference_radii(origin)
        if radii is None:
            return None
        static_radius, mobile_radius = radii
        if (
            not math.isfinite(static_radius)
            or not math.isfinite(mobile_radius)
            or mobile_radius > 10
            or reach > 10
        ):
            return None
        # Fixed vertices are evaluated by the identical FP64 norm as the RF
        # maximum. Only displaced vertices need an outward arithmetic margin.
        mobile_bound = mobile_radius + reach + 1e-6 if len(moving) else 0.0
        return max(static_radius, mobile_bound)

    bound.fixed_radius = fixed_radius
    return bound


class AnatomyLayer(CategoricalVolume):
    """The existing categorical paint/scatter/shadow protocol, one pinned anatomy."""

    samples_vessel_blood = True  # Scene.scatterers passes the US blood density
    name = "chest"
    epicardial_outside_role = "fat"

    @classmethod
    def build(cls, parts, reference_positions, spec_path=None, *, model_path=None):
        if spec_path is None:
            raise ValueError("Fitted anatomy requires an explicit model/position spec")
        path = Path(spec_path)
        spec = json.loads(path.read_text())
        required = {"schema", "model", "position"}
        allowed = required | {
            "provenance",
            "regions",
            "materials",
            "max_scatterers",
            "disabled_categories",
            "acoustic_policy",
            "attenuation_policy",
            "surroundings_motion",
            "chest_interior",
            "chest_interior_families",
            "chest_interior_lung_chi",
        }
        if not required <= spec.keys() or spec.keys() - allowed or spec["schema"] != 1:
            raise ValueError("Anatomy spec requires schema1, model and ct_mr/us position")
        position = Position(spec["position"])
        selected = spec["model"]
        if selected == "@prepared":
            from cardioforger.anatomy.model import prepared_model_path

            selected = Path(prepared_model_path(model_path)).resolve()
        else:
            selected = Path(selected)
            if not selected.is_absolute():
                selected = path.parent / selected
            if model_path is not None and selected.resolve() != Path(model_path).resolve():
                raise ValueError("Scene and source select different anatomical models")
        model = AnatomicalModel.load(selected)
        reference = torch.as_tensor(reference_positions).detach().cpu().numpy()
        if reference.shape != model.context.case["nodes"].shape or not np.array_equal(
            reference, model.context.case["nodes"]
        ):
            raise ValueError("Anatomical model and simulation use different native reference nodes")
        if not np.array_equal(
            parts.cells.detach().cpu().numpy(), model.context.case["cells"]
        ) or not np.array_equal(
            parts.labels.detach().cpu().numpy(), model.context.case["parameters"][:, 10].astype(int)
        ):
            raise ValueError(
                "Anatomical model and simulation have different native topology/labels"
            )
        owner = cls
        if getattr(model, "layered_scene", None) is not None:
            # A layered (v2) model is queried continuously by its own layer; v1 stays as it is.
            from cardioforger.imaging.scene.anatomy_layered import LayeredAnatomyLayer

            owner = LayeredAnatomyLayer
        return owner(parts, model, position, spec, path.parent, reference_positions)

    def __init__(self, parts, model, position, spec, base, reference_positions=None):
        self.model, self.position, self.spec = model, Position(position), spec
        # Prepared surroundings follow the native heart from the pinned source
        # frame (``anatomy.heart_motion``); ``static`` is the explicit earlier
        # frozen-surround reference.
        self.surroundings_motion = spec.get("surroundings_motion", "heart_attached")
        if self.surroundings_motion not in ("heart_attached", "static"):
            raise ValueError("surroundings_motion is heart_attached or static")
        self.static_reason = (
            "explicit static source-pose reference"
            if self.surroundings_motion == "static"
            else None
        )
        if self.surroundings_motion == "heart_attached" and "source_frame" not in model.document:
            # Earlier/synthetic models pin no source geometry to move from.
            self.surroundings_motion = "static"
            self.static_reason = "model declares no pinned source frame"
        self._motion_inputs = (parts, reference_positions)
        self._motion = None
        self._bound_geometry = OrderedDict()
        self._active_positions = None
        self.anatomy_identity = model.identity
        self.chest = model.context.chest
        # MR vascular effects consume the same pinned reference volume.
        self.b = model.native_to_volume(np.zeros((1, 3)), position)[0] * 0.001
        self.A = model.native_to_volume(np.eye(3), position) * 0.001 - self.b
        self.volume = chest_labels.ChestLabels(
            model.volume(position),
            np.array(model.document["grid"]["origin_mm"]),
            model.document["grid"]["spacing_mm"],
            {int(k): v["name"] for k, v in model.document["classes"].items()},
            {
                int(k): model.context.labels.parts.get(
                    int(k), model.document["classes"][k].get("source_part", "heart")
                )
                for k in model.document["classes"]
            },
            {"decoded_sha256": model.identity},
        )
        self.node_count, self.device = parts.node_count, parts.cells.device
        self.mesh_identity = parts.mesh_identity
        # Optional CT/MR material overlay of the chest (anatomy/chest_interior.py); absent: the
        # layer is exactly what it was. In the ``us`` position it is declared as not applied.
        self.chest_interior, self.chest_interior_record, self._interior_values = None, None, None
        orphan = {"chest_interior_families", "chest_interior_lung_chi"} & spec.keys()
        if orphan and not spec.get("chest_interior"):
            raise ValueError(f"{sorted(orphan)} declared without chest_interior (would do nothing)")
        if spec.get("chest_interior"):
            from cardioforger.anatomy.chest_interior import (
                ChestInterior,
                normalized_families,
                values_of_families,
            )
            from cardioforger.imaging.mr.susceptibility_roles import check_lung_rule

            interior_path = Path(spec["chest_interior"])
            if not interior_path.is_absolute():
                interior_path = base / interior_path
            interior = ChestInterior.load(interior_path)
            if hasattr(model, "chest_similarity"):  # fitted in a scaled chest: the overlay with it
                interior = interior.with_chest_scale(model.chest_similarity())

            self._interior_values = values_of_families(spec.get("chest_interior_families"))
            self.chest_interior_record = {
                **interior.digest_record(),
                "families": spec.get("chest_interior_families", "all"),
                "families_resolved": list(normalized_families(spec.get("chest_interior_families"))),
                "lung_chi": check_lung_rule(spec.get("chest_interior_lung_chi", "protocol")),
                "directory": str(interior_path),
                "applied": self.position != Position.US,
                **(
                    {
                        "reason": "ct_mr overlay only: the us position moves ribs rigidly, warps "
                        "the chest by an analytic map that the overlay is not transported through "
                        "(open item); the us chest is the chest without the overlay"
                    }
                    if self.position == Position.US
                    else {}
                ),
            }
            if self.position != Position.US:
                self.chest_interior = interior
        prepared_organ = getattr(model, "organ_interior", lambda: None)()
        self.catalog = load_anatomy_materials(
            None if "materials" not in spec else (base / Path(spec["materials"])).resolve(),
            supplement=self.chest_interior is not None or prepared_organ is not None,
        )
        regions = spec.get("regions")
        if regions is None:
            regions = json.loads(
                (Path(__file__).parents[1] / "configs/anatomy_regions_default.json").read_text()
            )["regions"]
        self.spec = {**spec, "regions": regions}
        self.ids = {
            name: mp.CHEST_PART_IDS["scene:fitted_chest:" + name] for name in self.chest.names
        }
        self.label_roles = []
        self._roles = {}
        for name, pid in self.ids.items():
            entry = self.catalog.labels[name]
            if name in ("Air", "Heart (fitted)", "HOLE"):
                role = "air" if name == "Air" else "soft_tissue"
            elif "material" in entry:
                role = entry["material"]
            else:
                if name not in regions or regions[name] not in entry.get("regions", {}):
                    raise ValueError(f"Explicit material region required for {name}")
                role = entry["regions"][regions[name]]
            self.label_roles.append(role)
            self._roles[pid] = role
        self._roles.update(
            {
                2001: "fat",
                2002: "serous_fluid",
                2003: "pericardial_surface",
                2004: "connective",
                2305: "vessel_wall",
                2830: "blood",
                2831: "blood",
            }
        )
        self._interior_ids = {}
        sources = []
        if self.chest_interior is not None:
            sources.append((self.chest_interior, self._interior_values))
        if prepared_organ is not None:
            sources.append(prepared_organ)
        for overlay, values in sources:
            from cardioforger.anatomy import chest_interior as _ci

            for value in map(int, overlay.manifest["overlay_codes"]):
                if value not in values:
                    continue
                name = _ci.VALUES[value][0]
                self._interior_ids[_ci.code_of(value)] = mp.CHEST_INTERIOR_PART_IDS[name]
                self._roles[mp.CHEST_INTERIOR_PART_IDS[name]] = self.catalog.labels[name][
                    "material"
                ]
        self._native_roles = dict(self._roles)
        self.acoustic_policy = {
            "lung": "native",
            "bone": "native",
            **spec.get("acoustic_policy", {}),
        }
        if set(self.acoustic_policy) != {"lung", "bone"} or any(
            value not in ("native", "water") for value in self.acoustic_policy.values()
        ):
            raise ValueError("Acoustic policies require independent lung/bone native or water")
        if position != Position.US and any(v != "native" for v in self.acoustic_policy.values()):
            raise ValueError("Acoustic water replacement is restricted to the US position")
        self.attenuation_policy = spec.get("attenuation_policy", "excess_floor_reference")
        if self.attenuation_policy not in ("excess_floor_reference", "material_paths"):
            raise ValueError("Unknown anatomical attenuation policy")
        if position != Position.US and self.attenuation_policy != "excess_floor_reference":
            raise ValueError("Actual acoustic material paths are US-only")
        self.acoustic_replaced_ids = {}
        for code, entry in model.document["classes"].items():
            category = entry["category"]
            if self.acoustic_policy.get(category) == "water":
                name = model.context.labels.parts.get(int(code), entry.get("source_part"))
                if name in self.ids:
                    self._roles[self.ids[name]] = "us_water"
                    self.acoustic_replaced_ids[code] = name
        self.label_roles = [self._roles[pid] for pid in self.ids.values()]
        self.acoustic_part_overrides = {
            name: "us_water"
            for name, pid in mp.ADDED_SCENE_PART_IDS.items()
            if self._roles.get(pid) == "us_water"
        }
        self.label_ids = list(self.ids.values())
        self.max_scatterers = spec.get("max_scatterers", 250000)
        if type(self.max_scatterers) is not int or self.max_scatterers < 1:
            raise ValueError("Positive integer max_scatterers required")
        disabled = set(spec.get("disabled_categories", []))
        if disabled - {"bone", "skin"} or (disabled and self.position != Position.US):
            raise ValueError("Only US render-only bone/skin category toggles are supported")
        if "bone" in disabled and self.acoustic_policy["bone"] == "water":
            raise ValueError(
                "Choose bone visibility masking or acoustic water replacement separately"
            )
        raw = model.volume(position)
        lut = np.full(65536, -1, np.int32)
        native = np.zeros(65536, bool)
        special = {2001: 2001, 2002: 2002, 2003: 2003, 2004: 2004, 2005: 2004, 3039: 2305}
        parts_by_id = {v: k for k, v in mp.ADDED_SCENE_PART_IDS.items()}
        for value in model.document["classes"]:
            code = int(value)
            if code == 65535:
                continue
            part = model.context.labels.parts.get(
                code, model.document["classes"][str(code)].get("source_part")
            )
            if _native(code, part):
                pid = self.ids["Heart (fitted)"]
                native[code] = True
            elif code in special:
                pid = special[code]
            elif part == chest_labels.LEFT_BLOOD:
                pid = 2830
            elif part == chest_labels.RIGHT_BLOOD:
                pid = 2831
            elif part is not None:
                pid = mp.CHEST_PART_IDS["scene:fitted_chest:" + part]
            else:
                raise ValueError(f"Unsupported canonical anatomical class {code}")
            if model.document["classes"][str(code)]["category"] in disabled:
                pid = self.ids["Soft tissue (body)"]
            lut[code] = pid
        for code, pid in self._interior_ids.items():
            lut[code] = pid
        self.part_names = tuple(parts_by_id[i] for i in sorted(set(lut[lut >= 0])))
        self._host_code_to_part, self._host_code_is_native = lut, native
        self._codes = (
            torch.tensor(raw.view(np.int16), device=self.device)
            if self.position == Position.CT_MR
            else None
        )
        self._dense_ids = None
        if self._codes is None:
            # The acoustic ray marcher can read signed16 part IDs directly.
            # Keep the unknown sentinel and the full part-ID range when packing.
            dense_lut = lut
            bounds = np.iinfo(np.int16)
            if self.attenuation_policy == "material_paths" and (
                lut.min() >= bounds.min and lut.max() <= bounds.max
            ):
                dense_lut = lut.astype(np.int16)
            self._dense_ids = torch.as_tensor(dense_lut[raw], device=self.device)
        self._dense_heart = (
            None if self._codes is not None else torch.as_tensor(native[raw], device=self.device)
        )
        # The moving native raster owns current myocardium/blood/valves. Its
        # vacated reference footprint is declared pericardial fluid in every
        # position (CT, MR and US), never unknown material or a second, stationary
        # heart. Retain the footprint mask for source exclusion and never create a
        # reflector at its artificial edge.
        self.vacated_heart_fill = "serous_fluid"
        lut[native] = 2002
        if self._dense_ids is not None:
            # Compact CT/MR code queries read the updated LUT; only an already
            # dense id map needs the footprint rewritten.
            self._dense_ids[self._dense_heart] = 2002
        if "scene:pericardial_fluid" not in self.part_names:
            self.part_names += ("scene:pericardial_fluid",)
        self._code_to_part = torch.as_tensor(lut, device=self.device)
        self._code_is_native = torch.as_tensor(native, device=self.device)
        self.envelope = model.envelope(position)
        self._origin = torch.tensor(
            model.document["grid"]["origin_mm"], device=self.device, dtype=torch.float64
        )
        self._spacing = model.document["grid"]["spacing_mm"]
        origin = model.native_to_volume(np.zeros((1, 3)), position)[0]
        matrix = model.native_to_volume(np.eye(3), position) - origin
        self._matrix = torch.tensor(matrix, device=self.device, dtype=torch.float64)
        self._offset = torch.tensor(origin, device=self.device, dtype=torch.float64)
        shape = np.array(raw.shape)
        corners = (
            self._origin.cpu().numpy()
            + np.array(list(np.ndindex(2, 2, 2))) * (shape - 1) * self._spacing
        )
        self.vertices = model.volume_to_native(corners, position)
        self.identity = _digest(
            {
                "model": model.identity,
                "position": self.position.value,
                "render_options": self.spec,
                "materials": self.catalog.sha256,
                **(
                    {"surroundings_motion": MOTION_VERSION}
                    if self.surroundings_motion == "heart_attached"
                    else {}
                ),
                "vacated_heart_fill": self.vacated_heart_fill,
            }
        )
        self._interfaces = None
        self._cache = None
        self._grid_owners = None
        self._frame_owners = None
        self._previous_grid = None
        self._interface_motion = None
        self._environment = None

    @property
    def _ids(self):
        # Full volumes remain available to interface/shadow consumers on demand.
        # MR/CT point queries only transfer the original16-bit categorical codes.
        if self._dense_ids is None:
            self._dense_ids = torch.as_tensor(
                self._host_code_to_part[self.volume.labels], device=self.device
            )
        return self._dense_ids

    @_ids.setter
    def _ids(self, values):
        # Reference/interface diagnostics may explicitly replace the dense map.
        # Such an override takes precedence over compact categorical queries.
        self._dense_ids = values
        self._codes = None

    @property
    def _heart(self):
        if self._dense_heart is None:
            self._dense_heart = torch.as_tensor(
                self._host_code_is_native[self.volume.labels], device=self.device
            )
        return self._dense_heart

    # Fixed chest structures anchor the heart-attached surroundings motion.
    ANCHOR_PREFIXES = (
        "Air",
        "Spinal",
        "Vertebra",
        "Rib",
        "Sternum",
        "Bone",
        "Liver",
        "Spleen",
        "Kidney",
        "Gallbladder",
        "Stomach",
        "Pancreas",
        "Adrenal",
        "Portal vein",
        "Small intestine",
        "Duodenum",
        "Colon",
        "Bowel",
        "Deep muscle",
        "Iliopsoas",
        "Psoas",
        "Rectus",
        "Mammary",
        "Muscle",
        "Subcutaneous",
        "Soft tissue (body)",
        "Trachea",
        "Esophagus",
    )

    @property
    def motion(self):
        """The heart-attached surroundings transport, or None for the static reference."""
        # Partially constructed reference layers (tests) keep the static source pose.
        if getattr(self, "surroundings_motion", "static") != "heart_attached":
            return None
        if self._motion is None:
            self._motion = self._build_motion()
        return self._motion

    def _source_positions(self):
        """Native vertices of the model's pinned source frame (identity checked)."""
        from cardioforger.core.hashing import file_sha256

        expected = self.model.document["source_frame"]["source_frame_sha256"]
        candidates = [
            Path(name)
            for name, digest in self.model.document["files"].items()
            if digest == expected and str(name).endswith(".npz")
        ]
        if not candidates:
            from cardioforger.imaging.us.pose_sampler import find_source_frame

            candidates = [find_source_frame(self.model)]
        path = candidates[0]
        if not path.is_absolute():
            path = self.model.path.parent / path
        if file_sha256(path) != expected:
            raise ValueError("Pinned source frame differs from the anatomical model")
        with np.load(path, allow_pickle=False) as z:
            return np.asarray(z["position"], dtype=np.float64)

    def _build_motion(self):
        from cardioforger.imaging.scene.epicardium import epicardial_surface

        parts, reference = self._motion_inputs
        if parts is None or reference is None:
            raise ValueError("Heart-attached surroundings need the native mesh and reference")
        source = self._source_positions()
        if source.shape != (self.node_count, 3):
            raise ValueError("Pinned source frame and native mesh differ in vertex count")
        prior = getattr(self, "_attachment_prior", None)
        surface = (
            prior.surface
            if prior is not None and getattr(self, "_attachment_parts", None) is parts
            else epicardial_surface(parts, reference)
        )
        drivers = self._motion_drivers(parts, surface.vertex_ids)
        anchors = [pid for name, pid in self.ids.items() if name.startswith(self.ANCHOR_PREFIXES)]
        anchors = torch.tensor(anchors, device=self.device)
        attached_ids = torch.tensor([2001, 2002, 2003], device=self.device)

        def classify(points):
            ids = self._query(points, strict=False)
            heart = self._query(points, heart=True, strict=False)
            return heart, torch.isin(ids, attached_ids), torch.isin(ids, anchors)

        return HeartAttachedMotion.build(source, drivers, classify, device=self.device)

    @staticmethod
    def _motion_drivers(parts, epicardial):
        """Outer native tissue vertices: epicardium plus valve/root/stub block surfaces.

        Cavity (endocardial) faces and the mechanics surround band 60/61 are excluded.
        """
        from cardioforger.imaging.scene.epicardium import _cell_faces, _face_keys

        cells, labels = parts.cells, parts.labels
        native = cells[(labels >= 30) & (labels <= 42)]
        blocks = cells[(labels >= 34) & (labels <= 42)]
        n = parts.node_count
        keys = _face_keys(_cell_faces(native)[0], n)
        unique, count = torch.unique(keys, return_counts=True)
        outer = unique[count == 1]
        faces, _ = _cell_faces(blocks)
        block_keys = _face_keys(faces, n)
        cavity = torch.cat([t.to(cells.device) for t in parts.cavity_triangles.values()])
        keep = torch.isin(block_keys, outer) & ~torch.isin(block_keys, _face_keys(cavity, n))
        return torch.unique(torch.cat([epicardial, faces[keep].flatten()])).cpu().numpy()

    def bind_geometry(self, time_s, positions):
        """Declare the saved geometry of a time-only query (shadowing)."""
        if self.motion is None:
            return
        self._bound_geometry[float(time_s)] = positions
        self._bound_geometry.move_to_end(float(time_s))
        while len(self._bound_geometry) > 16:
            self._bound_geometry.popitem(last=False)

    def _frame_positions(self, frame):
        if getattr(frame, "positions_m", None) is None or self.motion is None:
            return None
        self.bind_geometry(frame.time_s, frame.positions_m)
        return frame.positions_m

    def _positions_at(self, time_s):
        if self.motion is None:
            return None
        positions = self._bound_geometry.get(float(time_s))
        if positions is None:
            raise ValueError(
                "Heart-attached anatomy needs the saved geometry of this time; "
                "bind_geometry(time_s, positions) first"
            )
        return positions

    def _query(self, points, *, heart=False, strict=True, positions=None):
        if positions is not None and self.motion is not None:
            points = self.motion.pull_back(points, positions)
        xyz = (points.double() @ self._matrix + self._offset - self._origin) / self._spacing
        ix = torch.floor(xyz + 0.5).long()
        shape = torch.tensor(
            self._codes.shape if self._codes is not None else self._ids.shape, device=points.device
        )
        valid = ((ix >= 0) & (ix < shape)).all(-1)
        # ``ix`` is a private integer allocation; validity was captured above.
        # Reuse it rather than retaining two additional whole-grid index arrays.
        ix.clamp_min_(0)
        torch.minimum(ix, shape - 1, out=ix)
        if self._codes is None:
            raw_codes = None
            ids = self._ids[ix[:, 0], ix[:, 1], ix[:, 2]]
            if ids.dtype == torch.int16:
                ids = ids.int()
        else:
            # Signed16 storage supports CUDA indexing; the mask exactly restores
            # the uint16 label range, including65535 unknown coverage.
            raw_codes = self._codes[ix[:, 0], ix[:, 1], ix[:, 2]].long() & 65535
            ids = self._code_to_part[raw_codes]
        codes = None
        if self.envelope is not None:
            codes = self.envelope.torch_query(xyz)
            owned = codes != 65535
            ids = torch.where(owned, self._code_to_part[codes], ids)
        valid &= ids >= 0
        if strict and not bool(valid.all()):
            raise ValueError(
                "Scanner query leaves prepared anatomy coverage; prepare a larger fitted model"
            )
        if heart:
            result = (
                self._heart[ix[:, 0], ix[:, 1], ix[:, 2]]
                if raw_codes is None
                else self._code_is_native[raw_codes]
            )
        else:
            result = ids
        if heart and codes is not None:
            result = torch.where(codes != 65535, self._code_is_native[codes], result)
        return torch.where(valid, result, False if heart else -1)

    def environment_ids(self, positions):
        """Dense prepared part ids with the moving support re-owned at ``positions``.

        Consumers of the whole 1 mm volume (US material paths outside the native
        grid) see heart-attached surroundings; only the support box is re-queried.
        """
        if self.motion is None or positions is None:
            return self._ids
        key = self.motion._key(positions)
        if self._environment is not None and self._environment[0] == key:
            return self._environment[1]
        bounds = self.motion.current_bounds(positions)
        if bounds is None:
            return self._ids
        corners = np.array(
            [[bounds[c][axis] for axis, c in enumerate(index)] for index in np.ndindex(2, 2, 2)]
        )
        index = (
            corners @ self._matrix.cpu().numpy()
            + self._offset.cpu().numpy()
            - self._origin.cpu().numpy()
        ) / self._spacing
        shape = np.array(self._ids.shape)
        low = np.clip(np.floor(index.min(0)).astype(int), 0, shape)
        high = np.clip(np.ceil(index.max(0)).astype(int) + 1, 0, shape)
        ids = self._ids.clone()
        if np.all(high > low):
            box = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
            cells = torch.stack(
                torch.meshgrid(
                    *[
                        torch.arange(a, b, device=self.device, dtype=torch.float64)
                        for a, b in zip(low, high, strict=True)
                    ],
                    indexing="ij",
                ),
                -1,
            ).reshape(-1, 3)
            volume = cells * self._spacing + self._origin
            native = (volume - self._offset) @ torch.linalg.inv(self._matrix)
            owner = self._query(native, strict=False, positions=positions)
            ids[box] = torch.where(owner >= 0, owner, ids[box].reshape(-1)).reshape(ids[box].shape)
        self._environment = (key, ids)
        return ids

    def pericardial_attachment_scene(self, parts, reference_positions):
        """Attached details share this model's prior; older is explicit by model."""
        from cardioforger.imaging.scene.pericardium import (
            build_pericardium,
            load_pericardium_spec,
        )

        if not hasattr(self, "_attachment_prior"):
            recipe = self.model.document.get("pericardium", {}).get("recipe")
            if recipe is None:
                spec = load_pericardium_spec()  # explicitly loaded earlier model
            else:
                from cardioforger.anatomy.pericardium import fat_prior_spec

                path = Path(recipe)
                if not path.is_absolute():
                    path = self.model.path.parent / path
                spec = fat_prior_spec(path)
            self._attachment_prior = build_pericardium(parts, reference_positions, spec)
            self._attachment_parts = parts
        return self._attachment_prior

    def _at(self, points, *, heart=False):
        return self._query(points, heart=heart, positions=getattr(self, "_active_positions", None))

    def material_at(self, points, frame, current_ids, *, backend="auto"):
        return self._query(points, positions=self._frame_positions(frame))

    def _time_bound(self, method, points, time_s, *args, **kwargs):
        previous = getattr(self, "_active_positions", None)
        self._active_positions = self._positions_at(time_s)
        try:
            return method(points, *args, **kwargs)
        finally:
            self._active_positions = previous

    def shadowing(self, points, origin, time_s, *args, **kwargs):
        return self._time_bound(
            lambda p, *a, **k: super(AnatomyLayer, self).shadowing(p, origin, time_s, *a, **k),
            points,
            time_s,
            *args,
            **kwargs,
        )

    def shadowing_batched(self, points, origins, time_s, *args, **kwargs):
        return self._time_bound(
            lambda p, *a, **k: super(AnatomyLayer, self).shadowing_batched(
                p, origins, time_s, *a, **k
            ),
            points,
            time_s,
            *args,
            **kwargs,
        )

    def _body(self, grid):
        if self._cache is None or self._cache[0] != grid:
            body = self._at(grid.world_centres(self.device).reshape(-1, 3)).reshape(grid.shape)
            self._cache = (grid, body)
        return self._cache[1]

    def _grid_owner(self, grid, frame=None):
        """The owner at every center of one grid; unowned centers stay -1 until read."""
        return self._grid_state(grid, frame)["owner"]

    def _static_grid_state(self, grid, points=None):
        """Frame-independent facts of one grid's source-pose owners, each computed once."""
        if self._grid_owners is None or self._grid_owners[0] != grid:
            if points is None:
                points = grid.world_centres(self.device).reshape(-1, 3)
            self._grid_owners = (grid, {"owner": self._query(points, strict=False)})
        return self._grid_owners[1]

    def _grid_state(self, grid, frame=None):
        """Owners of one grid at ``frame``; one frame's state is retained.

        Heart-attached surroundings are pulled back only inside the current support
        box. A grid reused across frames (CT/MR) keeps its source-pose owners and
        re-queries just that box; a per-frame grid (US material paths) is queried
        once, as before, with the moving points pulled back.
        """
        positions = self._frame_positions(frame)
        if positions is None:
            return self._static_grid_state(grid)
        key = (grid, self.motion._key(positions))
        if self._frame_owners is not None and self._frame_owners[0] == key:
            return self._frame_owners[1]
        reused = self._previous_grid == grid
        self._previous_grid = grid
        points = grid.world_centres(self.device).reshape(-1, 3)
        if reused:
            owner = self._static_grid_state(grid, points=points)["owner"].clone()
            index = torch.nonzero(self._current_support(grid, points, positions)).flatten()
            owner[index] = self._support_owner(grid, points, index, positions)
        else:
            owner = self._query(points, strict=False, positions=positions)
        del points
        state = {"owner": owner, "positions": positions}
        self._frame_owners = (key, state)
        return state

    def _current_support(self, grid, points, positions):
        """The grid centers whose owner may differ at ``positions`` from the source pose: the
        support box of the motion. A layer whose owners depend on the frame elsewhere (a vessel
        scene) widens it; a point outside it keeps its source-pose owner, so the reused grid must
        equal the full query at every point."""
        return self.motion.current_support(points, positions)

    def _support_owner(self, grid, points, index, positions):
        """Owners of the grid centers ``points[index]`` (the current support) at ``positions``."""
        return self._query(points[index], strict=False, positions=positions)

    def _covered(self, grid):
        state = self._grid_state(grid)
        if "covered" not in state:
            state["covered"] = bool((state["owner"] >= 0).all())
        return state["covered"]

    def _owned(self, owner):
        if not bool((owner >= 0).all()):
            raise ValueError(
                "Scanner query leaves prepared anatomy coverage; prepare a larger fitted model"
            )
        return owner

    def _part_ids(self):
        return torch.tensor(
            [mp.ADDED_SCENE_PART_IDS[name] for name in self.part_names], device=self.device
        )

    def paint(self, part_id, grid, frame, *, coverage_required=None):
        state = self._grid_state(grid, frame)
        owner = state["owner"]
        writable = ((part_id == 0) | (part_id == 60) | (part_id == 61)).flatten()
        if not bool((owner >= 0).all()):
            required = (
                writable if coverage_required is None else writable & coverage_required.flatten()
            )
            self._owned(owner[required])
            writable = writable & (owner >= 0)
        values = torch.where(writable, owner.to(part_id.dtype), part_id.flatten())
        values = values.reshape(grid.shape)
        # One histogram instead of one count and host read per scene part.
        histogram = torch.bincount(values.flatten().clamp(min=-1) + 1)
        ids = self._part_ids() + 1
        counts = torch.where(
            ids < len(histogram), histogram[ids.clamp(max=len(histogram) - 1)], 0
        ).tolist()
        return values, dict(zip(self.part_names, counts, strict=True))

    def material_points(self, part_id, grid, frame):
        """Prepared surroundings retain spatially persistent material texture.

        Heart-attached voxels use their source-pose coordinate, so texture moves
        with the tissue. A voxel must still match this model's owner. In particular,
        moving native fat partitions and papillary/trabecular additions must not
        inherit a chest coordinate merely because they share a material role.
        """
        state = self._grid_state(grid, frame)
        owned = state["owner"]
        if not bool((owned >= 0).all()):
            self._owned(owned)
        if "named" not in state:
            state["named"] = torch.isin(owned, self._part_ids())
        selected = (owned == part_id.flatten()) & state["named"]
        index = torch.nonzero(selected).flatten()
        if not grid.axis_aligned:
            points = grid.world_centres(self.device).reshape(-1, 3)[index]
        else:
            # The same per-axis center arithmetic as ``world_centres``, at selected voxels only.
            coordinates = torch.unravel_index(index, grid.shape)
            local = torch.stack(
                [
                    (coordinate.to(torch.float64) + 0.5) * grid.spacing_m
                    for coordinate in coordinates
                ],
                dim=-1,
            )
            points = grid.to_world(local)
        if state.get("positions") is not None and len(index):
            # Moving surroundings keep their source-pose texture coordinate.
            points = self._material_source_points(part_id, points, state["positions"])
        return index, points

    def _material_source_points(self, part_id, points, positions):
        """Texture coordinates of the voxels of one part at the frame of ``positions``."""
        return self.motion.pull_back(points, positions)

    def _blood_samples(self, density_per_mm3, seed):
        """Voxel-stratified persistent sources in non-heart vessel blood (uniform subvoxel)."""
        blood_ids = self._blood_ids()
        cells = torch.nonzero(torch.isin(self._ids, blood_ids) & ~self._heart)
        voxel_mm3 = self._spacing**3 / abs(float(torch.linalg.det(self._matrix))) * 1e9
        expected = density_per_mm3 * voxel_mm3
        whole = int(np.floor(expected))
        rng = torch.Generator(device=self.device).manual_seed(int(seed) * 1000 + 173)
        indices = torch.arange(len(cells), device=self.device).repeat_interleave(whole)
        if expected > whole:
            extra = torch.rand(len(cells), device=self.device, generator=rng) < expected - whole
            indices = torch.cat((indices, torch.nonzero(extra).flatten()))
        jitter = torch.rand(
            (len(indices), 3), device=self.device, dtype=torch.float64, generator=rng
        )
        volume_points = (cells[indices].double() + jitter - 0.5) * self._spacing + self._origin
        points = (volume_points - self._offset) @ torch.linalg.inv(self._matrix)
        ids = self._query(points, strict=False)
        valid = torch.isin(ids, blood_ids) & ~self._query(points, heart=True, strict=False)
        late = self._late_blood_rows(points, valid)
        order = torch.nonzero(valid if late is None else valid & ~late).flatten()
        if late is not None:  # places a layer opened in the native heart: after every other row
            order = torch.cat((order, torch.nonzero(late).flatten()))
        points, ids = points[order], ids[order]
        return (
            points,
            ids,
            {
                "requested_density_per_mm3": float(density_per_mm3),
                "occupied_reference_voxels": len(cells),
                "reference_volume_mm3": len(cells) * voxel_mm3,
                "active_sources": len(points),
                "counts_by_part_id": {str(int(pid)): int((ids == pid).sum()) for pid in blood_ids},
            },
        )

    def _late_blood_rows(self, points, valid):
        """Bool (N,) of the valid vessel-blood samples that follow all the others in the draw order
        (``None``: none do). A layer that opens places of the native heart lists its sources there
        last, so every other source keeps its place in the seeded draw."""
        return None

    def _blood_ids(self):
        return torch.tensor(
            [pid for pid, role in self._roles.items() if role == "blood"], device=self.device
        )

    def scatterers(self, density_per_mm3, seed, *, blood_density_per_mm3=None):
        low, high = self.vertices.min(0), self.vertices.max(0)
        volume = float(np.prod(high - low))
        count = min(self.max_scatterers, round(density_per_mm3 * volume / 1e-9))
        rng = torch.Generator(device=self.device).manual_seed(int(seed) * 1000 + 71)
        points = torch.rand((count, 3), device=self.device, dtype=torch.float64, generator=rng)
        points = points * torch.tensor(high - low, device=self.device) + torch.tensor(
            low, device=self.device
        )
        points, ids = self._cloud_rows(points)
        additional_start = amplitude_scale = sampling = None
        if blood_density_per_mm3 is not None:
            # Dense vessel blood replaces the sparse thorax-cloud blood slots. Those
            # slots stay in place with zero amplitude so other sources keep their
            # order, positions and amplitude draws.
            blood_points, blood_ids, sampling = self._blood_samples(blood_density_per_mm3, seed)
            additional_start = len(points)
            old_blood = torch.isin(ids, self._blood_ids())
            effective_density = count / volume * 1e-9
            dense = np.sqrt(effective_density / blood_density_per_mm3)  # blood RMS/sqrt(density)
            amplitude_scale = torch.cat(
                (
                    (~old_blood).double(),
                    torch.full(
                        (len(blood_points),), dense, device=self.device, dtype=torch.float64
                    ),
                )
            )
            points, ids = torch.cat((points, blood_points)), torch.cat((ids, blood_ids))
            sampling["replaced_sparse_blood_sources"] = int(old_blood.sum())
            self.scatterer_sampling = sampling
        counts = {
            name: int((ids == mp.ADDED_SCENE_PART_IDS[name]).sum()) for name in self.part_names
        }
        motion = self.motion
        mover = lambda frame: points  # noqa: E731
        if motion is not None:
            moving = torch.nonzero(self._moving_scatterers(points, ids)).flatten()
            anchored = points[moving]

            def mover(frame):
                positions = self._frame_positions(frame)
                moved = points.clone()
                moved[moving] = motion.forward(anchored, positions)
                return moved

        result = LayerScatterers(
            ids,
            counts,
            int(seed),
            mover,
            amplitude_scale=amplitude_scale,
            additional_source_start=additional_start,
            sampling_metadata=sampling,
            visible=self._cloud_visibility(ids, mover, points),
        )
        if motion is None:
            fixed, mobile = (points,), points[:0]
        else:
            static = torch.ones(len(points), device=points.device, dtype=torch.bool)
            static[moving] = False
            fixed, mobile = (points[static],), anchored
        certificate = _rf_radius_certificate(fixed, mobile, motion)
        selected_certificate = None

        def cloud_bound(frames, origin, selection=None, *, motion_reach=None):
            nonlocal selected_certificate
            method = certificate
            if selection is not None:
                try:
                    key = (id(selection), selection._version, points._version)
                except (AttributeError, RuntimeError):
                    key = None
                if (
                    key is not None
                    and selected_certificate is not None
                    and selected_certificate[0] is selection
                    and selected_certificate[1] == key
                ):
                    method = selected_certificate[2]
                else:
                    chosen = points[selection]
                    mask = (
                        torch.zeros(len(chosen), device=points.device, dtype=torch.bool)
                        if motion is None
                        else ~static[selection]
                    )
                    method = _rf_radius_certificate((chosen[~mask],), chosen[mask], motion)
                    if key is not None:
                        selected_certificate = (selection, key, method)
            return method(frames, origin, motion_reach=motion_reach)

        result.rf_record_radius_bound = cloud_bound
        result.effective_density_per_mm3 = count / volume * 1e-9
        result.density_fraction = count / max(density_per_mm3 * volume / 1e-9, 1)
        result.sampled_before_thinning = round(density_per_mm3 * volume / 1e-9)
        return result

    def _cloud_rows(self, points):
        """Rows ``(points, part ids)`` of the cloud from the uniform draw: the material of the
        source frame, outside the native heart, without air."""
        ids = self._query(points, strict=False)
        keep = (
            (ids >= 0) & (ids != self.ids["Air"]) & ~self._query(points, heart=True, strict=False)
        )
        return points[keep], ids[keep]

    def _cloud_visibility(self, ids, mover, points=None):
        """Per-frame visibility of the cloud rows (``None``: every row is always present)."""
        return None

    def _moving_scatterers(self, points, ids):
        """Which scatterers follow the transport: those inside its moving support."""
        return self.motion.moving(points)

    def attenuations_from_materials(self, materials):
        self._acoustic_roles = {
            name: materials.properties.roles[materials.assignment.parts[name].role]
            for name in self.part_names
        }
        return {name: role.attenuation_db_cm_at_1mhz for name, role in self._acoustic_roles.items()}

    def _shadow_table(self, points, frequency_hz, attenuation_db_cm_mhz):
        table = torch.zeros(max(mp.ADDED_SCENE_PART_IDS.values()) + 1, device=points.device)
        for name in self.part_names:
            pid = mp.ADDED_SCENE_PART_IDS[name]
            role = getattr(self, "_acoustic_roles", {}).get(name)
            if role is None:
                key = {
                    "serous_fluid": "fluid",
                    "pericardial_surface": "connective",
                    "vessel_wall": "vessel_wall",
                }.get(self._roles[pid], self._roles[pid])
                role = self.catalog.tissues[key].us
            alpha = (
                role.attenuation_db_cm_at_1mhz
                if attenuation_db_cm_mhz is None
                else attenuation_db_cm_mhz[name]
            )
            table[pid] = alpha * (frequency_hz / 1e6) ** role.attenuation_power
        return table

    def interfaces(self, frame):
        packets = self._source_interfaces()
        positions = self._frame_positions(frame)
        if positions is None:
            return packets
        if self._interface_motion is None or self._interface_motion[0] is not packets:
            self._interface_motion = (packets, *self._split_interfaces(packets))
            self._moved_interfaces = OrderedDict()
        _, fixed, moving, sources = self._interface_motion
        key = self.motion._key(positions)
        cached = self._moved_interfaces.get(key)
        if cached is not None:
            return cached
        moved = list(fixed)
        if moving:
            # One batched forward map per frame; each frame owns fresh vertex tensors.
            current = self.motion.forward(sources, positions)
            for item, (begin, count) in moving:
                moved.append(dataclasses.replace(item, positions=current[begin : begin + count]))
        self._moved_interfaces[key] = moved
        while len(self._moved_interfaces) > 2:
            self._moved_interfaces.popitem(last=False)
        return moved

    def _rf_interface_radius_certificate(self, *, establish=False):
        packets = self._source_interfaces()
        if self.motion is None:
            signature = (id(packets), None)
            fixed_packets = packets
            moving = (
                packets[0].positions[:0] if packets else torch.empty((0, 3), device=self.device)
            )
        else:
            if establish and (
                self._interface_motion is None or self._interface_motion[0] is not packets
            ):
                self._interface_motion = (packets, *self._split_interfaces(packets))
                self._moved_interfaces = OrderedDict()
            if self._interface_motion is None or self._interface_motion[0] is not packets:
                return None
            _, fixed_packets, _, moving = self._interface_motion
            signature = (id(packets), id(moving), id(self.motion))
            if moving is None:
                moving = (
                    packets[0].positions[:0] if packets else torch.empty((0, 3), device=self.device)
                )
        cached = getattr(self, "_rf_interface_certificate", None)
        if cached is None or cached[0] != signature:
            fixed = [item.positions for item in fixed_packets]
            if any(item.rf_record_include_origin for item in fixed_packets):
                fixed.append(moving.new_zeros((1, 3), dtype=torch.float64))
            cached = (signature, _rf_radius_certificate(fixed, moving, self.motion))
            self._rf_interface_certificate = cached
        return cached[1]

    def rf_record_fixed_radius(self, origin):
        """Attain the exact maximum of fixed vertices in every interface snapshot."""
        certificate = self._rf_interface_radius_certificate(establish=True)
        return None if certificate is None else certificate.fixed_radius(origin)

    def rf_record_radius_bound(self, frames, origin, selection=None, *, motion_reach=None):
        certificate = self._rf_interface_radius_certificate()
        if certificate is None:
            return None
        return certificate(frames, origin, selection=selection, motion_reach=motion_reach)

    # Bounded vertex count of one regrouped moving interface packet.
    MOVING_PACKET_VERTICES = 1 << 20

    def _moving_interface_vertices(self, item, vertices):
        """Vertices of one source packet that follow the transport."""
        return self.motion.moving(vertices)

    def _split_interfaces(self, packets):
        """Fixed packets unchanged; triangles touching the moving support regrouped.

        Source packets are chunked in voxel order, so many touch the support with only
        a few faces. Their untouched triangles become a static packet holding only the
        vertices it uses (no duplicated padding); touching triangles are regrouped by
        material contract into a few compact moving packets.
        """
        fixed, groups = [], OrderedDict()
        for item in packets:
            # Each triangle references at most three vertices in the used prefix.
            vertices = item.positions[: 3 * len(item.triangles)]
            inside = self._moving_interface_vertices(item, vertices)
            touching = inside[item.triangles].any(1)
            if not bool(touching.any()):
                fixed.append(item)
                continue
            if not bool(touching.all()):
                used, local = torch.unique(item.triangles[~touching], return_inverse=True)
                fixed.append(
                    dataclasses.replace(
                        item,
                        name=item.name + ":fixed",
                        positions=item.positions[used].contiguous(),
                        triangles=local.reshape(-1, 3),
                        rf_record_include_origin=False,
                    )
                )
            used, local = torch.unique(item.triangles[touching], return_inverse=True)
            contract = (
                item.first_role,
                item.second_role,
                item.normal_first_to_second,
                item.amplitude_scale,
                item.transmission_roles,
                item.outer_layer_gain,
                item.name.split(":")[1],
            )
            groups.setdefault(contract, []).append((item.positions[used], local.reshape(-1, 3)))
        moving, sources, begin = [], [], 0
        for contract, parts in groups.items():
            chunk, count = [], 0
            for vertices, local in [*parts, (None, None)]:
                full = vertices is None or count + len(vertices) > self.MOVING_PACKET_VERTICES
                if full and chunk:
                    first, second, normal, scale, transmission, outer, family = contract
                    offsets = torch.tensor([0, *[len(v) for v, _ in chunk]]).cumsum(0)
                    vertices_all = torch.cat([v for v, _ in chunk])
                    triangles = torch.cat(
                        [t + int(o) for (_, t), o in zip(chunk, offsets[:-1], strict=True)]
                    )
                    item = LayerInterface(
                        f"anatomy:moving:{family}:{first}:{second}:{len(moving)}",
                        vertices_all,
                        triangles,
                        first,
                        second,
                        normal_first_to_second=normal,
                        amplitude_scale=scale,
                        transmission_roles=transmission,
                        outer_layer_gain=outer,
                        static_geometry=False,
                    )
                    sources.append(vertices_all)
                    moving.append((item, (begin, len(vertices_all))))
                    begin += len(vertices_all)
                    chunk, count = [], 0
                if vertices is not None:
                    chunk.append((vertices, local))
                    count += len(vertices)
        sources = torch.cat(sources) if sources else None
        self.interface_motion_audit = {
            "fixed_packets": len(fixed),
            "moving_packets": len(moving),
            "moving_triangles": int(sum(len(item.triangles) for item, _ in moving)),
        }
        return fixed, moving, sources

    def _source_interfaces(self):
        if self._interfaces is not None:
            return self._interfaces
        on_device = self._ids.is_cuda
        field = self._ids if on_device else self._ids.cpu().numpy()
        heart = self._heart if on_device else self._heart.cpu().numpy()
        origin = self._origin.cpu().numpy()
        reflected = float(torch.linalg.det(self._matrix)) < 0
        packets = []
        limit = max(1, self.node_count // 4)
        offsets = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
        # Moving native surfaces supply the heart interface. Continuous
        # material interfaces replace the pericardial voxel faces below.
        eligible = ~heart
        eligible &= field >= 0
        eligible &= field != self.ids["Heart (fitted)"]
        if self.envelope is not None:
            for code in (2001, 2002, 2003, 2004):
                eligible &= field != code
        for axis in range(3):
            a = [slice(None)] * 3
            b = a.copy()
            a[axis] = slice(None, -1)
            b[axis] = slice(1, None)
            left, right = field[tuple(a)], field[tuple(b)]
            valid = left != right
            valid &= eligible[tuple(a)] & eligible[tuple(b)]
            if on_device:
                indices = valid.nonzero()
                lookup = indices.unbind(1)
                # Both nonzero operations enumerate C-order faces before sorting.
                faces = torch.column_stack((indices, left[lookup], right[lookup])).cpu().numpy()
                indices, first, second = faces[:, :3], faces[:, 3], faces[:, 4]
            else:
                indices = np.argwhere(valid)
                first, second = left[tuple(indices.T)], right[tuple(indices.T)]
            if not len(indices):
                continue
            # Stable lexicographic order preserves packet and source RNG order.
            order = np.lexsort((second, first))
            first, second = first[order], second[order]
            changes = (first[1:] != first[:-1]) | (second[1:] != second[:-1])
            starts = np.concatenate(([0], np.flatnonzero(changes) + 1))
            pairs = np.stack((first[starts], second[starts]), axis=1)
            bounds = np.concatenate((starts, [len(order)]))
            for pair, begin, end in zip(pairs, bounds[:-1], bounds[1:], strict=True):
                r1, r2 = (self._roles[int(k)] for k in pair)
                if self._native_roles[int(pair[0])] == self._native_roles[int(pair[1])]:
                    continue
                # Keep the native packet/sampling order across policies. A
                # water/water interface has exactly zero impedance contrast;
                # retaining its geometry prevents unrelated RNG draws shifting.
                selected = indices[order[begin:end]]
                tangent = [k for k in range(3) if k != axis]
                for start in range(0, len(selected), limit):
                    center = selected[start : start + limit].astype(float)
                    center[:, axis] += 0.5
                    vertices = np.repeat(center[:, None, :], 4, axis=1)
                    vertices[:, :, tangent] += offsets
                    ct = origin + vertices.reshape(-1, 3) * self._spacing
                    native = self.model.volume_to_native(ct, self.position)
                    positions = torch.as_tensor(native, device=self.device, dtype=torch.float64)
                    tri = (
                        np.arange(len(native))
                        .reshape(-1, 4)[:, [[0, 1, 2], [0, 2, 3]]]
                        .reshape(-1, 3)
                    )
                    if (axis == 1) != reflected:
                        tri = tri[:, [0, 2, 1]]
                    packets.append(
                        LayerInterface(
                            f"anatomy:{axis}:{pair.tolist()}:{start}",
                            positions,
                            torch.tensor(tri, device=self.device),
                            r1,
                            r2,
                            normal_first_to_second=True,
                            static_geometry=True,
                            rf_record_include_origin=len(native) < self.node_count,
                            outer_layer_gain={r1, r2} == {"pericardial_surface", "connective"},
                            amplitude_scale=(
                                getattr(self, "us_outer_layer_strength", 1.0)
                                if {r1, r2} == {"pericardial_surface", "connective"}
                                else 1.0
                            ),
                        )
                    )
        if self.envelope is not None:
            packets.extend(self._continuous_interfaces())
        self._interfaces = packets
        return packets

    def _continuous_interfaces(self):
        """Physical fluid/sac interfaces from the same level field as ownership."""
        path = Path(self.model.document["pericardium"]["interfaces"])
        if not path.is_absolute():
            path = self.model.path.parent / path
        packets = []
        self.interface_audit = {}
        with np.load(path, allow_pickle=False) as source:
            for boundary, expected in [
                ("fat", (2001, 2002)),
                ("fluid", (2002, 2003)),
                ("sac", None),
            ]:
                vertices = source[boundary + "_vertices_m"]
                faces = source[boundary + "_triangles"]
                xyz = vertices[faces]
                normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
                normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-30)
                centre = xyz.mean(1)
                p = torch.as_tensor(
                    np.concatenate([centre - normal * 0.00005, centre + normal * 0.00005]),
                    device=self.device,
                    dtype=torch.float64,
                )
                ids = self._query(p, strict=False).cpu().numpy().reshape(2, -1).T
                if expected is not None:
                    forward = np.all(ids == expected, axis=1)
                    reverse = np.all(ids == expected[::-1], axis=1)
                else:
                    forbidden = [2001, 2002, 2003, self.ids["Heart (fitted)"], -1]
                    # A face where the heart itself owns the far side (a native part: the fixed
                    # sac is crossed by the heart) is no chest interface and has no role.
                    known = np.fromiter(self._roles, dtype=ids.dtype)
                    forward = (
                        (ids[:, 0] == 2003)
                        & ~np.isin(ids[:, 1], forbidden)
                        & np.isin(ids[:, 1], known)
                    )
                    reverse = (
                        (ids[:, 1] == 2003)
                        & ~np.isin(ids[:, 0], forbidden)
                        & np.isin(ids[:, 0], known)
                    )
                keep = forward | reverse
                faces = faces[keep].copy()
                pairs = ids[keep].copy()
                flip = reverse[keep]
                faces[flip] = faces[flip][:, [0, 2, 1]]
                pairs[flip] = pairs[flip][:, ::-1]
                self.interface_audit[boundary] = {
                    "source_triangles": len(xyz),
                    "accepted_material_interface_triangles": len(faces),
                    "clipped_by_actual_ownership": int((~keep).sum()),
                }
                for pair in np.unique(pairs, axis=0):
                    selected = faces[np.all(pairs == pair, axis=1)]
                    first, second = (self._roles[int(k)] for k in pair)
                    for start in range(0, len(selected), max(1, self.node_count // 3)):
                        tri = selected[start : start + max(1, self.node_count // 3)]
                        unique, inverse = np.unique(tri, return_inverse=True)
                        positions = torch.as_tensor(
                            vertices[unique], device=self.device, dtype=torch.float64
                        )
                        packets.append(
                            LayerInterface(
                                f"anatomy:continuous:{boundary}:{pair.tolist()}:{start}",
                                positions,
                                torch.as_tensor(inverse.reshape(-1, 3), device=self.device),
                                first,
                                second,
                                normal_first_to_second=True,
                                static_geometry=True,
                                rf_record_include_origin=len(unique) < self.node_count,
                                # The layered layer always holds its strengths (class defaults,
                                # then the protocol's through ``prepare_scene``); the fallbacks
                                # are the unchanged v1 behavior of a layer no protocol reached.
                                outer_layer_gain=boundary == "sac",
                                amplitude_scale=(
                                    getattr(self, "us_outer_layer_strength", 1.0)
                                    if boundary == "sac"
                                    else getattr(self, "us_inner_layer_strength", 1.0)
                                ),
                            )
                        )
        return packets

    def metadata(self):
        result = {
            "name": self.name,
            "identity": self.identity,
            "anatomy": self.model.metadata(self.position),
            "render_options": {"disabled_categories": self.spec.get("disabled_categories", [])},
            "acoustic_policy": self.acoustic_policy,
            "attenuation_policy": self.attenuation_policy,
            "vacated_heart_fill": self.vacated_heart_fill,
            "acoustic_replaced_ids": self.acoustic_replaced_ids,
            "limits": self.model.document["limits"],
            "material_ownership": "continuous normal-envelope and protected source classes"
            if self.envelope is not None
            else "explicit categorical reference",
            "pericardial_interfaces": getattr(self, "interface_audit", None),
            "moving_interfaces": getattr(self, "interface_motion_audit", None),
            "surroundings_motion": (
                {"policy": "static source pose", "reason": self.static_reason}
                if self.surroundings_motion == "static"
                else {"policy": "heart_attached", **self.motion.metadata()}
            ),
        }
        sampling = getattr(self, "scatterer_sampling", None)
        if sampling is not None:  # absent before vessel blood was sampled (earlier metadata)
            result["vessel_blood_sampling"] = sampling
        if self.chest_interior_record is not None:  # declared, applied or not (named)
            result["chest_interior"] = self.chest_interior_record
        prepared_organ = self.model.document.get("source_organ_interior")
        if prepared_organ is not None:
            result["prepared_organ_interior"] = prepared_organ
        return result
