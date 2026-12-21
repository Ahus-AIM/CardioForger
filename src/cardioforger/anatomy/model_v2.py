"""``fitted-anatomical-model-v2``: the layered anatomical model written by the fast fit.

Every file of the model is listed in ``files`` with its sha256; ``load`` verifies the small ones and
the size of large arrays, ``verify`` hashes everything.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cardioforger.anatomy.model import (
    AnatomicalModel,
    Position,
    _digest,
    _path,
    absolute_document,
)
from cardioforger.core.hashing import file_sha256

FORMAT = "fitted-anatomical-model-v2"
CONTEXT_FORMAT = "fitted-anatomy-context-v2"
LARGE_FILE_BYTES = 64 * 1024 * 1024


class _ChestV2:
    """The chest a consumer of ``AnatomyContext`` reads: label names and the manifest of the heart
    it was fitted to (``heart_case_fingerprint`` of the case, read on first use)."""

    def __init__(self, context, names):
        self.names = names
        self._context = context
        self._manifest = None

    @property
    def manifest(self):
        if self._manifest is None:
            from cardioforger.anatomy.chest_mesh import case_fingerprint

            self._manifest = {"heart_case_fingerprint": case_fingerprint(self._context.case)}
        return self._manifest


class ContextV2:
    """What the consumers of ``AnatomyContext`` read, for a v2 model (no chest mesh or labels)."""

    def __init__(self, path, spec):
        self.path = Path(path)
        self.spec = spec
        self.identity = spec["identity"]
        self._case = None
        a = np.asarray(spec["placement"]["matrix"], float)
        b = np.asarray(spec["placement"]["offset_mm"], float)
        self._a, self._b = a, b
        self.chest = _ChestV2(self, list(spec["chest_names"]))
        grid = spec["grid"]
        self.labels = SimpleNamespace(
            parts={int(k): v for k, v in spec["label_parts"].items()},
            names={int(k): v for k, v in spec["label_names"].items()},
            origin_mm=np.asarray(grid["origin_mm"], float),
            spacing_mm=float(grid["spacing_mm"]),
        )

    @property
    def case(self):
        if self._case is None:
            with np.load(self.input_path("case"), allow_pickle=False) as z:
                self._case = {k: z[k] for k in z.files}
        return self._case

    def input_path(self, name):
        return _path(self.path.parent, self.spec[name])

    def to_ct_mm(self, points_m):
        return np.asarray(points_m) @ self._a.T + self._b

    def to_native_m(self, points_ct_mm):
        return (np.asarray(points_ct_mm) - self._b) @ np.linalg.inv(self._a).T

    def metadata(self):
        return {
            "format": CONTEXT_FORMAT,
            "name": self.spec["name"],
            "identity": self.identity,
            "contract": str(self.path),
            "identities": self.spec["identities"],
            "provenance": self.spec["provenance"],
            "coordinates": "native heart metres; CADS CT RAS millimetres; row-vector transforms",
            "position_state": "nominal placement; the position poses are in the model",
        }


def context_identity(spec):
    body = {k: v for k, v in spec.items() if k != "identity"}
    import hashlib

    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


@dataclass
class AnatomicalModelV2(AnatomicalModel):
    _scenes: dict = field(default_factory=dict, init=False, repr=False)

    # ----------------------------------------------------------------- v1 interface
    @property
    def context(self):
        if self._context is None:
            self._context = ContextV2(
                _path(self.path.parent, self.document["context"]),
                json.loads(_path(self.path.parent, self.document["context"]).read_text()),
            )
        return self._context

    def patient_direction_to_native(self, direction, position=Position.CT_MR):
        direction = np.asarray(direction, dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all():
            raise ValueError("Patient direction must be a finite three-vector")
        if np.linalg.norm(direction) <= 1e-12:
            raise ValueError("Patient direction must be nonzero")
        points = self.pose(position).inverse(np.stack((np.zeros(3), direction)))
        a = np.asarray(self.document["native"]["placement"]["matrix"], float)
        rotation = a / np.cbrt(abs(np.linalg.det(a)))
        return (points[1] - points[0]) @ rotation

    def organ_interior(self):
        """Optional same-chest stationary organ subdivision in native CT coordinates."""
        attached = self.document.get("source_organ_interior")
        if attached is None:
            return None
        from cardioforger.anatomy.chest_interior import (
            ChestInterior,
            values_of_families,
        )

        if not hasattr(self, "_source_organ_interior"):
            declared = set(attached["families"])
            if not declared or declared - {"portal", "hepatic", "bowel"}:
                raise ValueError(
                    "Prepared organ interior requires stationary portal, hepatic or bowel owners"
                )
            directory = Path(attached["directory"])
            interior = ChestInterior.load(directory).with_chest_scale(self.chest_similarity())
            if interior.identity != attached["overlay_sha256"]:
                raise ValueError("Prepared organ interior overlay differs from the model")
            self._source_organ_interior = (
                interior,
                values_of_families(attached["families"]),
            )
        return self._source_organ_interior

    def dependencies(self):
        return [self.path, *[_path(self.path.parent, n) for n in self.document["files"]]]

    def metadata(self, position):
        meta = super().metadata(position)
        meta["format"] = FORMAT
        return meta

    # ----------------------------------------------------------------- v2 additions
    def chest_similarity(self):
        """``chest_scale.Similarity`` of a model fitted in a scaled chest, else None."""
        record = self.document.get("chest_scale")
        if record is None:
            return None
        from cardioforger.anatomy.chest_scale import Similarity

        return Similarity.from_record(record)

    def _reference_graph(self):
        from cardioforger.anatomy.vessel_graph import VesselGraph

        return VesselGraph.load(_path(self.path.parent, self.document["vessels"]["graph"]))

    def vessel_graph(self):
        """The reference (CT) vessel graph: never deformed in a v2 model (scaled with the chest of
        a model fitted in a scaled chest)."""
        graph = self._reference_graph()
        similarity = self.chest_similarity()
        if similarity is not None:
            from cardioforger.anatomy.chest_scale import scale_graph

            graph = scale_graph(graph, similarity)
        return graph

    def vessel_layer(self, device="cuda:0"):
        """``VesselLayer`` of the reference graph and its bodies (checked by checksum)."""
        from cardioforger.anatomy.vessel_body import load_bodies
        from cardioforger.anatomy.vessel_layer import VesselLayer

        v = self.document["vessels"]
        similarity = self.chest_similarity()
        if similarity is None:
            graph = self.vessel_graph()
            bodies = (
                None
                if v["bodies"] is None
                else load_bodies(_path(self.path.parent, v["bodies"]), graph)
            )
            return VesselLayer(graph, bodies, device=device)
        from cardioforger.anatomy.chest_scale import scale_bodies

        graph = self.vessel_graph()
        bodies = (  # the stored bodies belong to the unscaled graph; scaled with it
            None
            if v["bodies"] is None
            else scale_bodies(
                load_bodies(_path(self.path.parent, v["bodies"]), self._reference_graph()),
                graph, similarity,
            )
        )  # fmt: skip
        return VesselLayer(graph, bodies, device=device)

    def native_exclusion(self):
        """``native_exclusion.NativeExclusion`` of the venous stubs this model leaves out of its
        native heart (``native.excluded`` of the document), checked against its record; None for a
        model that keeps them."""
        from cardioforger.anatomy.native_exclusion import NativeExclusion

        record = self.document["native"].get("excluded")
        if record is None:
            return None
        with np.load(_path(self.path.parent, record["file"]), allow_pickle=False) as z:
            excluded = NativeExclusion.from_arrays(
                {k: z[k] for k in z.files}, record.get("kind", "stubs")
            )
        excluded.check(record)
        return excluded

    def vessel_join(self, position):
        """Join record per port of one position (``bridge pending`` until the bridge lands)."""
        position = self.require_position(position)
        return self.document["positions"][position]["vessel_state"]["join"]

    def chest_asset(self):
        from cardioforger.anatomy.chest_asset import ChestAsset

        asset = ChestAsset.load(self.document["chest_asset"]["directory"])
        similarity = self.chest_similarity()
        return asset if similarity is None else asset.with_chest_scale(similarity)

    def verify(self):
        """Hash every listed file (the load only hashes the small ones)."""
        for name, digest in self.document["files"].items():
            if file_sha256(_path(self.path.parent, name)) != digest:
                raise ValueError(f"{name}: checksum differs from the model manifest")
        return True

    def layered_scene(self, position, *, device="cuda:0", chest=None):
        """The continuous layered query of ``position`` for the pinned source frame."""
        from cardioforger.anatomy.fit import build_scene_from_model

        position = self.require_position(position)
        if chest is not None:  # the cache holds the scene of the model's own chest only
            return build_scene_from_model(self, position, device, chest=chest)
        key = (position, str(device))
        if key not in self._scenes:
            self._scenes[key] = build_scene_from_model(self, position, device)
        return self._scenes[key]

    def query(self, points, position, *, frame="chest_mm", device="cuda:0"):
        """Class codes (uint16) at points of ``position``: chest millimetres or native metres of the
        source frame, by the layered priority (native, vessels, pericardium, chest)."""
        scene = self.layered_scene(position, device=device)
        if frame == "native_m":
            codes = scene.classify_native(points)
        elif frame == "chest_mm":
            codes = scene.classify(points)
        else:
            raise ValueError("frame is chest_mm or native_m")
        return codes.cpu().numpy().astype(np.uint16)


def check_accommodation(doc):
    """An accommodated model lists, per position, the two files that rebuild its per-frame fields
    (``accommodation_store``), both among the checksummed files; a model of the first layered fits
    has none and says so (``vessel_state.kind`` is ``reference``)."""
    from cardioforger.anatomy.accommodation_store import FORMAT as STORE_FORMAT

    for name, value in doc["positions"].items():
        kind = value.get("vessel_state", {}).get("kind")
        record = value.get("accommodation")
        if (kind == "accommodated") != (record is not None):
            raise ValueError(f"{name}: the vessel state and the accommodation record disagree")
        if record is None:
            continue
        if record.get("format") != STORE_FORMAT:
            raise ValueError(f"{name}: the accommodation record is not {STORE_FORMAT}")
        for key in ("document", "arrays"):
            if record.get(key) not in doc["files"]:
                raise ValueError(f"{name}: accommodation {key} is not a checksummed model file")


def check_native_exclusion(doc, base):
    """A model with venous entries (an accommodation of store format v2) leaves out the native
    venous stubs and says so: ``native.excluded`` lists its element sets (a checksummed file) and
    its checksum, and the sets agree with the record."""
    from cardioforger.anatomy.native_exclusion import NativeExclusion

    record = doc["native"].get("excluded")
    entries = any(
        "accommodation" in v and v["accommodation"].get("format", "").endswith("-v2")
        for v in doc["positions"].values()
    )
    if record is None:
        if entries:
            raise ValueError("a model with venous entries lists the native stubs it leaves out")
        return
    if record.get("file") not in doc["files"]:
        raise ValueError("native.excluded: the element sets are not a checksummed model file")
    with np.load(_path(base, record["file"]), allow_pickle=False) as z:
        NativeExclusion.from_arrays({k: z[k] for k in z.files}, record.get("kind", "stubs")).check(
            record
        )


def load_v2(path):
    path = Path(path).resolve()
    doc = json.loads(path.read_text())
    expected = set(doc.get("fitted_positions", Position))
    if (
        doc.get("format") != FORMAT
        or set(doc.get("positions", {})) != expected
        or not expected <= set(Position)
        or Position.CT_MR not in expected
    ):
        raise ValueError(
            "Anatomical model v2 requires exactly ct_mr and us fitted positions (or ct_mr only, "
            "declaring fitted_positions and positions_reason)"
        )
    if "fitted_positions" in doc and not doc.get("positions_reason"):
        raise ValueError("A model fitted without a position states why (positions_reason)")
    identity = doc.get("identity")
    if identity != _digest({k: v for k, v in doc.items() if k != "identity"}):
        raise ValueError("Anatomical model manifest identity differs")
    for name, digest in doc["files"].items():
        file = _path(path.parent, name)
        if not file.exists():
            raise FileNotFoundError(f"Anatomical model input missing: {name}")
        if file.stat().st_size <= LARGE_FILE_BYTES and file_sha256(file) != digest:
            raise ValueError(f"{name}: checksum differs from the model manifest")
    organ = doc.get("source_organ_interior")
    if organ is not None:
        directory = _path(path.parent, organ["directory"])
        from cardioforger.anatomy.chest_interior import MANIFEST, OVERLAY_FILE

        original = Path(organ["directory"])
        if any(str(original / name) not in doc["files"] for name in (MANIFEST, OVERLAY_FILE)):
            raise ValueError("Prepared organ interior files are not checksummed model inputs")
        if not (directory / MANIFEST).is_file():
            raise ValueError("missing_same_subject_organ_interior_mask")
        if organ["chest_asset_manifest_sha256"] != doc["chest_asset"]["manifest_sha256"]:
            raise ValueError("Prepared organ interior belongs to another source torso")
    check_accommodation(doc)
    check_native_exclusion(doc, path.parent)
    spec = json.loads(_path(path.parent, doc["context"]).read_text())
    if spec.get("format") != CONTEXT_FORMAT or context_identity(spec) != spec.get("identity"):
        raise ValueError("Anatomical model context identity differs")
    if spec["identity"] != doc["context_identity"]:
        raise ValueError("Anatomical model belongs to another fitted context")
    shape = tuple(doc["grid"]["shape"])
    for value in doc["positions"].values():
        array = np.load(_path(path.parent, value["volume"]), mmap_mode="r", allow_pickle=False)
        if array.shape != shape or array.dtype != np.uint16:
            raise ValueError("Anatomical position has a different grid or label dtype")
    return AnatomicalModelV2(path, absolute_document(doc, path.parent), None, identity)
