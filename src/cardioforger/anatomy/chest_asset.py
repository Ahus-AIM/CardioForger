"""The chest asset (``chest-asset-v1``): everything the fast fit needs from one chest, offline.

One directory per chest with a manifest that pins every input by checksum:

* the chest field (``chest_field.py``, pinned by path and decoded digest, not copied),
* the reference vessel graph (``vessel_graph.py``, copied),
* CT heart landmarks: the centroids of the CADS chambers (group 553, labels 3 to 7) and a signed
  distance field of the CT heart envelope (``ct_heart.npz``),
* obstacle fields of the placement (``obstacles.npz``, float16 on a box of the model grid): signed
  distance to bone, to the fixed chest-wall band of the ``us`` positioning, to the rigid set
  (``obstacle_sdf_mm``: bone and the chest wall, which the rigid pose must not enter) and to the
  yielding set (``yielding_sdf_mm``: diaphragm and the organs under it, the airway (trachea with
  the main bronchi, oesophagus) and the descending aorta of the vessel graph, which the
  accommodation of the mediastinum moves aside; the pose only prefers less overlap with them).
  The heart-shaped fill prior is in neither (lung and fat yield and are in neither),
* the ``us`` map preparation (``us_prep.npz``): rib and sternum voxel sets with their roots, the
  wall/lung interface points, the guard points of fixed organs under the skin, the distance below
  the exterior air, and the nearest-movable-class lattice of ``chest_field_us``,
* the ``us`` map records of the reference model (Gaussian field and rib poses), the named probe
  window poses, the placement of the native heart in the chest frame and the class table.

Everything that depends only on the chest is computed here (EDTs on the CPU, once), so that the fit
spends its 15 s on the heart. ``ChestAsset.load`` reads small arrays eagerly and the large chest
field lazily.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from cardioforger.anatomy import chest_field as chest_field_module
from cardioforger.anatomy import chest_imaging_pack
from cardioforger.anatomy import labels as label_codes
from cardioforger.anatomy.rigid_contact import fixed_chest_tissue_codes
from cardioforger.anatomy.vessel_graph import SYSTEMS, VesselGraph
from cardioforger.core.hashing import file_sha256

FORMAT = "chest-asset-v1"
LARGE_FILE_BYTES = 64 * 1024 * 1024
MANIFEST = "manifest.json"
HEART_PARTS = {"myocardium": 3, "LA": 4, "LV": 5, "RA": 6, "RV": 7}
"""CADS group 553 heart labels (TotalSegmentator heart parts)."""
ROI_MARGIN_MM = 90.0
FIXED_BAND_MM = 8.0
"""Chest-wall band of the us positioning (``anatomy_position_fit``): fixed chest tissue within this
distance of bone, together with bone."""
GUARD_DEPTH_MM = 33.0
AIR_DEPTH_STEP_MM = 0.25
INTERFACE_DEPTH_MM = 45.0
HELPER_STRIDE = 2
ORGAN_NAMES = ("Liver", "Spleen", "Stomach", "Diaphragm", "Pancreas", "Kidney R", "Kidney L")
AIRWAY_NAMES = ("Trachea", "Esophagus")
AORTA_VESSEL = "aorta"
FILL_PROVENANCE = 2


def _sdf(inside, spacing):
    """Signed distance (mm), negative inside, of a boolean volume."""
    if not inside.any():
        return np.full(inside.shape, 1e3, np.float32)
    return (
        ndi.distance_transform_edt(~inside, sampling=spacing)
        - ndi.distance_transform_edt(inside, sampling=spacing)
    ).astype(np.float32)


def descending_aorta_nodes(graph):
    """Nodes of the ``aorta`` vessel after the highest point of the arch (the descending aorta).

    The nodes of the vessel are ordered from the heart end (the aortic port) along the parent
    links; the arch apex is the node of largest z (CT RAS, superior)."""
    index = graph.vessel_names.index(AORTA_VESSEL)
    nodes = set(np.nonzero(graph.vessel == index)[0].tolist())
    children = {}
    for n in nodes:
        parent = int(graph.parent[n])
        if parent in nodes:
            children.setdefault(parent, []).append(n)
    roots = [n for n in nodes if int(graph.parent[n]) not in nodes]
    if len(roots) != 1:
        raise ValueError("the aorta vessel is not one run of nodes")
    order = [roots[0]]
    while order[-1] in children:
        order.append(sorted(children[order[-1]])[0])
    apex = int(np.argmax(graph.position_mm[order, 2]))
    return np.asarray(order[apex + 1 :], int)


def _tube_mask(graph, nodes, origin_mm, spacing_mm, shape):
    """Boolean volume of the union of spheres (lumen + wall radius) at graph nodes."""
    mask = np.zeros(shape, bool)
    reach = graph.radius_mm + graph.wall_mm
    for n in nodes:
        c = (graph.position_mm[n] - origin_mm) / spacing_mm
        r = float(reach[n]) / spacing_mm
        lo = np.maximum(np.floor(c - r - 1).astype(int), 0)
        hi = np.minimum(np.ceil(c + r + 2).astype(int), shape)
        if np.any(hi <= lo):
            continue
        grids = np.ogrid[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))]
        d2 = sum((g - ci) ** 2 for g, ci in zip(grids, c, strict=True))
        mask[tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))] |= d2 <= r * r
    return mask


def _save(path, **arrays):
    np.savez(path, **arrays)
    return file_sha256(path)


@dataclass
class ChestAsset:
    directory: Path
    manifest: dict
    arrays: dict = field(default_factory=dict, repr=False)
    _field: object = field(default=None, repr=False)
    similarity: object = None
    """``chest_scale.Similarity`` of a scaled view of the chest (None: the asset as prepared)."""
    base_arrays: dict = field(default_factory=dict, repr=False)
    """The npz files as prepared (unscaled), read once and shared by every view of this chest
    (placement, scale): a scaled view derives its arrays from these, it does not read the file
    again."""

    # ------------------------------------------------------------------- loading
    @classmethod
    def load(cls, directory):
        chest_imaging_pack.explain_missing(directory)  # a packed chest that is not unpacked
        directory = Path(directory).resolve()
        manifest = json.loads((directory / MANIFEST).read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError(f"{directory}: not a {FORMAT}")
        left_out = chest_imaging_pack.omitted_names(directory)  # an MR pack leaves out us_prep.npz
        for name, digest in manifest["files"].items():
            if name in left_out:
                continue
            file = directory / name
            if file.stat().st_size != manifest["sizes"][name]:
                raise ValueError(f"{name}: size differs from the chest asset manifest")
            if file.stat().st_size <= LARGE_FILE_BYTES and file_sha256(file) != digest:
                raise ValueError(f"{name}: checksum differs from the chest asset manifest")
        return cls(directory, manifest)

    def with_placement(self, matrix, offset_mm):
        """This asset (the same files and cached arrays) with another nominal placement of the
        native heart: ``x_ct_mm = x_native_m @ matrix.T + offset_mm``. For a heart whose native
        frame is not the one the asset was built with; the manifest on disk is unchanged."""
        # the native frame of the heart the asset was built with stays recorded: boxes that the
        # fit states in that frame (the scanner region) are carried into the new heart's frame
        built = self.manifest["placement"].get("asset_frame") or {
            "matrix": self.manifest["placement"]["matrix"],
            "offset_mm": self.manifest["placement"]["offset_mm"],
        }
        manifest = {
            **self.manifest,
            "placement": {
                "matrix": np.asarray(matrix, float).tolist(),
                "offset_mm": np.asarray(offset_mm, float).tolist(),
                "rule": "landmark_placement of the fit (the heart's own chamber centroids)",
                "asset_frame": built,
            },
        }
        return ChestAsset(
            self.directory, manifest, self.arrays, self._field, self.similarity, self.base_arrays
        )

    def with_chest_scale(self, similarity):
        """This chest scaled by ``similarity`` (``chest_scale``): the same files, every accessor
        returns the chest in scene millimetres (the heart is not scaled). The manifest on disk is
        unchanged; the view shares the voxel arrays with the unscaled asset."""
        from cardioforger.anatomy import chest_scale

        if self.similarity is not None:
            raise ValueError("the chest is already scaled")
        manifest = chest_scale.scale_manifest(self.manifest, similarity)
        return ChestAsset(self.directory, manifest, {}, None, similarity, self.base_arrays)

    def verify(self):
        """Hash the chest field files too (slow: about 1 GB); the fit only checks its manifest."""
        pinned = self.manifest["chest_field"]
        directory = chest_imaging_pack.field_directory(self.directory, pinned["directory"])
        if file_sha256(directory / "manifest.json") != pinned["manifest_sha256"]:
            raise ValueError("the pinned chest field manifest changed")
        return chest_field_module.load(directory, verify=True)

    def chest_field(self):
        if self._field is None:
            pinned = self.manifest["chest_field"]
            directory = chest_imaging_pack.field_directory(self.directory, pinned["directory"])
            if file_sha256(directory / "manifest.json") != pinned["manifest_sha256"]:
                raise ValueError("the pinned chest field manifest changed")
            field_ = chest_field_module.load(directory)
            if field_.manifest["decoded_sha256"] != pinned["decoded_sha256"]:
                raise ValueError("the pinned chest field content differs from the asset")
            if self.similarity is not None:
                from cardioforger.anatomy.chest_scale import scale_field

                field_ = scale_field(field_, self.similarity)
            self._field = field_
        return self._field

    def npz(self, name):
        chest_imaging_pack.require_present(self.directory, name)
        if name not in self.arrays:
            if name not in self.base_arrays:
                with np.load(self.directory / name, allow_pickle=False) as z:
                    self.base_arrays[name] = {k: z[k] for k in z.files}
            arrays = self.base_arrays[name]
            if self.similarity is not None:
                from cardioforger.anatomy.chest_scale import scale_npz

                arrays = scale_npz(name, arrays, self.similarity)
            self.arrays[name] = arrays
        return self.arrays[name]

    def vessel_graph(self):
        graph = VesselGraph.load(self.directory / "graph")
        if self.similarity is not None:
            from cardioforger.anatomy.chest_scale import scale_graph

            graph = scale_graph(graph, self.similarity)
        return graph

    def fat_pattern(self):
        """Fat volume (mL) and regional shares measured on the chest's own CT (None: not pinned)."""
        if "fat_pattern" not in self.manifest:
            return None
        return self.json("fat_pattern.json")

    def vessel_bodies(self, graph=None):
        """The pinned vessel bodies (``vessel_body``), checked against the graph; None if none."""
        if "vessel_bodies" not in self.manifest:
            return None
        from cardioforger.anatomy.vessel_body import load_bodies

        if self.similarity is None:
            return load_bodies(self.directory / "bodies", graph or self.vessel_graph())
        from cardioforger.anatomy.chest_scale import scale_bodies

        base = VesselGraph.load(self.directory / "graph")  # the bodies are checked against it
        return scale_bodies(
            load_bodies(self.directory / "bodies", base), graph or self.vessel_graph(),
            self.similarity,
        )  # fmt: skip

    def json(self, name):
        doc = json.loads((self.directory / name).read_text())
        if self.similarity is not None:
            from cardioforger.anatomy.chest_scale import scale_json

            doc = scale_json(name, doc, self.similarity)
        return doc

    def patient_directory(self):
        """The patient descriptor of the accommodation (``patient.json`` and ``patient.npz``,
        written by ``accommodation_prepare.prepare_patient``) when the asset carries it."""
        directory = self.directory / "patient"
        if not (directory / "patient.json").is_file() or not (directory / "patient.npz").is_file():
            raise FileNotFoundError(
                f"{self.directory}: the asset has no patient descriptor (patient/patient.json, "
                "patient.npz); rebuild the asset with build_chest_asset(total_directory=...), "
                "which runs accommodation_prepare.prepare_patient"
            )
        return directory

    @property
    def classes(self):
        return self.json("classes.json")

    @property
    def us_qualified(self):
        """False for a chest built from its CT alone: no us preparation or probe windows."""
        return bool(self.manifest.get("us_qualified", True))

    @property
    def has_nominal_placement(self):
        """False when the placement is only a translation to the CT heart's center."""
        return self.manifest["placement"].get("kind") != "ct_heart_centre"

    @property
    def grid(self):
        return self.manifest["grid"]

    @property
    def placement(self):
        """Affine ``x_ct_mm = x_native_m @ A.T + b`` of the native heart's nominal placement."""
        p = self.manifest["placement"]
        return np.asarray(p["matrix"], float), np.asarray(p["offset_mm"], float)

    def from_asset_frame(self, points_m):
        """Native-metre ``points_m`` stated in the native frame of the heart this asset was built
        with, as native metres of the heart of the current placement (the same chest positions).
        The identity for an asset that has not been given another placement."""
        points = np.asarray(points_m, float)
        built = self.manifest["placement"].get("asset_frame")
        if built is None:
            return points
        a0, b0 = np.asarray(built["matrix"], float), np.asarray(built["offset_mm"], float)
        a, b = self.placement
        return np.linalg.solve(a, (points @ a0.T + b0 - b).T).T


def _heart_landmarks(inputs, affine):
    origin, step = affine[:3, 3], float(affine[0, 0])
    out = {}
    union = np.zeros(inputs[553].shape, bool)
    for name, label in HEART_PARTS.items():
        mask = inputs[553] == label
        if not mask.any():
            raise ValueError(f"the CT heart has no voxel of {name} (group 553, label {label})")
        union |= mask
        idx = np.argwhere(mask)
        out[name] = {
            "centroid_mm": (origin + idx.mean(0) * step).tolist(),
            "volume_ml": float(mask.sum() * step**3 / 1000),
        }
    return out, union, origin, step


def _bounding_slices(mask, margin=0):
    """Bounding box slices of a boolean volume, widened by ``margin`` voxels; None if empty."""
    slices = []
    for axis in range(3):
        other = tuple(i for i in range(3) if i != axis)
        present = np.nonzero(mask.any(axis=other))[0]
        if not len(present):
            return None
        slices.append(
            slice(
                max(int(present[0]) - margin, 0),
                min(int(present[-1]) + 1 + margin, mask.shape[axis]),
            )
        )
    return tuple(slices)


def _distance_to_set_at(points_index, boundary_index, spacing, chunk=1_000_000):
    """Distance (mm) of lattice points to the nearest of the lattice points ``boundary_index``."""
    from scipy.spatial import cKDTree

    tree = cKDTree(boundary_index.astype(np.float64))
    out = np.empty(len(points_index), np.float64)
    for start in range(0, len(points_index), chunk):
        block = points_index[start : start + chunk].astype(np.float64)
        out[start : start + chunk] = tree.query(block, workers=4)[0]
    return out * spacing


def us_map_preparation(
    codes, origin_mm, spacing, table, crop_origin_mm, crop_shape, edt=None, outside_by="tree"
):
    """The ``us_prep.npz`` arrays of a chest: rib points and roots, the interface and guard points,
    the exact depth below the skin and the coarse helper fields.

    Everything is computed on the box that holds the body (voxels of any tissue class, one voxel
    of background around it). Outside it the distance to the body is zero and the exact
    Euclidean distance transform inside the box equals that of the whole grid (the box is convex
    and every voxel outside it is background no nearer than the box's border layer). The
    distance of the coarse lattice points outside the body to the body is a nearest-point query
    on the body's boundary voxels. The whole-grid original is the reference operator of
    ``tests/test_chest_asset_build.py``; the arrays are identical."""
    lung_codes = [k for k, v in table.items() if v["category"] == "lung"]
    movable_wall = fixed_chest_tissue_codes(table)
    rib_codes = [
        k for k, v in table.items() if v["name"].startswith("Rib ") or v["name"] == "Sternum"
    ]
    edt = edt or (lambda mask, sampling: ndi.distance_transform_edt(mask, sampling=sampling))
    shape = np.asarray(codes.shape)
    origin_mm = np.asarray(origin_mm)
    present = (codes != 0) & (codes != label_codes.UNKNOWN)
    box = _bounding_slices(present, margin=1)
    lo = np.array([sl.start for sl in box])
    exterior = present[box]
    if outside_by != "transform":
        del present
    c = codes[box]
    air_distance = edt(exterior, spacing).astype(np.float32)
    # the spine distance is read only at rib points; the nearest spine voxel lies in the spine's box
    spine = np.isin(c, [k for k, v in table.items() if v["name"].startswith("Vertebra")])
    rib_mask = np.isin(c, rib_codes)
    if not rib_mask.any():
        raise ValueError("the chest has no rib or sternum voxel: the us map has no bone to move")
    if not spine.any():  # the distance to an absent spine is no root of a rib
        raise ValueError("the chest has no vertebra voxel: the ribs have no posterior root")
    sbox = _bounding_slices(spine | rib_mask)
    spine_lo = lo + np.array([sl.start for sl in sbox])  # in grid indices
    spine_distance = edt(~spine[sbox], spacing)
    margin = int(np.ceil(32 / spacing))
    # v1 the Gaussian chest on its source crop (the review grid) and excluded the crop's
    # margin: the guard and bone-coverage sets are the voxels at least ``margin`` inside that crop.
    crop_lo = np.rint((np.asarray(crop_origin_mm) - origin_mm) / spacing).astype(int)
    crop_hi = crop_lo + np.asarray(crop_shape, int)
    inner_lo, inner_hi = crop_lo + margin, crop_hi - margin
    prep = {}
    names, roots, offsets, all_points, covered = [], [], [0], [], []
    for code in rib_codes:
        idx = np.argwhere(c == code) + lo
        if not len(idx):
            continue
        dist = spine_distance[tuple((idx - spine_lo).T)]
        points = origin_mm + idx * spacing
        names.append(code)
        roots.append(points[dist <= dist.min() + 2].mean(0))
        all_points.append(points.astype(np.float32))
        covered.append(np.all((idx >= inner_lo) & (idx < inner_hi), axis=1))
        offsets.append(offsets[-1] + len(idx))
    del spine_distance, spine, rib_mask
    prep["bone_codes"] = np.array(names, np.int32)
    prep["bone_roots_mm"] = np.array(roots)
    prep["bone_offsets"] = np.array(offsets, np.int64)
    prep["bone_points_mm"] = np.concatenate(all_points)
    prep["bone_covered"] = np.concatenate(covered)
    soft_lung = np.isin(c, lung_codes)
    wall_mask = np.isin(c, movable_wall)
    inner = wall_mask & ndi.binary_dilation(soft_lung)
    inner &= (air_distance < INTERFACE_DEPTH_MM) & (air_distance > spacing)
    prep["interface_points_mm"] = (origin_mm + (np.argwhere(inner) + lo) * spacing).astype(
        np.float32
    )
    del soft_lung, wall_mask, inner
    free = np.isin(c, [0, label_codes.UNKNOWN, *lung_codes, *movable_wall, *rib_codes])
    fixed_organ = ~free
    del free
    near = fixed_organ & (air_distance < GUARD_DEPTH_MM) & ndi.binary_dilation(~fixed_organ)
    idx = np.argwhere(near) + lo
    keep = np.all((idx >= inner_lo) & (idx < inner_hi), axis=1)
    prep["guard_points_mm"] = (origin_mm + idx[keep] * spacing).astype(np.float32)
    del near, fixed_organ
    prep["coverage_margin_mm"] = np.float64(margin * spacing)
    prep["source_crop_lo"], prep["source_crop_shape"] = crop_lo, np.asarray(crop_shape, int)
    stride = HELPER_STRIDE
    # the coarse lattice (global indices that are multiples of the stride) and its part in the box
    coarse_shape = tuple(int(-(-n // stride)) for n in shape)
    first = np.array(
        [-(-int(a) // stride) * stride for a in lo]
    )  # first lattice index at or after the box start
    last = np.array([sl.stop for sl in box])
    inside = [np.arange(f, h, stride) for f, h in zip(first, last, strict=True)]
    cut = tuple(slice(int(f - a), None, stride) for f, a in zip(first, lo, strict=True))
    cslice = tuple(
        slice(int(f) // stride, int(f) // stride + len(i))
        for f, i in zip(first, inside, strict=True)
    )
    coarse_air = np.zeros(coarse_shape, np.float32)
    coarse_air[cslice] = air_distance[cut]
    # exact depth below the surface for the coverage gates (0.25 mm steps, saturating at 63.75 mm)
    depth_q = np.zeros(codes.shape, np.uint8)
    depth_q[box] = np.minimum(np.rint(air_distance / AIR_DEPTH_STEP_MM), 255).astype(np.uint8)
    del air_distance
    prep["air_distance_mm"] = coarse_air.astype(np.float16)
    prep["air_depth_q"] = depth_q
    # signed distance to the body on the coarse lattice (negative inside by the depth)
    coarse_codes = codes[::stride, ::stride, ::stride]
    if outside_by == "transform":
        # the distance to the body of the whole grid, read on the coarse lattice (0 inside the body)
        outside = np.ascontiguousarray(edt(~present, spacing)[::stride, ::stride, ::stride])
        del present, exterior
    else:
        boundary = exterior & ~ndi.binary_erosion(
            exterior, ndi.generate_binary_structure(3, 1), border_value=1
        )
        boundary_index = np.argwhere(boundary) + lo
        del boundary, exterior
        in_body = (coarse_codes != 0) & (coarse_codes != label_codes.UNKNOWN)
        outside = np.zeros(coarse_shape, np.float64)
        where_out = np.argwhere(~in_body)
        outside[tuple(where_out.T)] = _distance_to_set_at(
            where_out * stride, boundary_index, spacing
        )
    prep["surface_sdf_mm"] = (outside - coarse_air).astype(np.float32).astype(np.float16)
    del outside, coarse_air
    coarse = coarse_codes
    movable = np.isin(coarse, [*lung_codes, *movable_wall])
    _, where = ndi.distance_transform_edt(~movable, return_indices=True)
    prep["helper_codes"] = coarse[tuple(where)].astype(np.uint16)
    prep["stride"] = np.int64(stride)
    prep["lung_codes"] = np.array(lung_codes, np.int32)
    prep["wall_codes"] = np.array(movable_wall, np.int32)
    return prep


def build_chest_asset(
    output,
    *,
    field_directory,
    graph_directory,
    bodies_directory=None,
    fat_pattern=None,
    model_json=None,
    thorax_input,
    window_poses=None,
    total_directory=None,
    chest_id=None,
    device="cuda:0",
    log=print,
    distance_transform=None,
    outside_by="tree",
):
    """Assemble ``chest-asset-v1`` for one chest from its prepared pieces (offline, once).

    ``model_json`` is the v1 model of the same chest and grid: it supplies the class table, the
    context labels (parts, names), the native placement, the reference ``us`` map records and the
    coverage grid. ``window_poses`` is the named-pose JSON (``configs/us_window_poses.json``).

    Without ``model_json`` (give ``chest_id``) the chest is built from its CT alone
    (``chest_source``):
    the class and label tables are the constants of ``configs/chest_class_table.json``, the nominal
    placement is a translation to the center of the CT heart, and the asset carries no ``us`` map
    preparation, review record or probe windows (manifest ``us_qualified: false``): ``fit-anatomy``
    fits ``ct_mr`` only.

    ``total_directory`` (the TotalSegmentator output of the chest: ``total.npy``, ``total.json``,
    ``lung_vessels.npy``) and ``bodies_directory`` make the asset carry the patient descriptor of
    the accommodation of the mediastinum (``patient/``, ``accommodation_prepare.prepare_patient``);
    ``fit-anatomy`` refuses an asset without it."""
    from cardioforger.anatomy.context import AnatomyContext

    output = Path(output)
    if output.exists():
        raise FileExistsError("chest assets are immutable; use a fresh directory")
    output.mkdir(parents=True)
    t0 = time.time()
    v1_free = model_json is None
    if v1_free:
        if chest_id is None:
            raise ValueError("a chest built without a v1 model needs a chest_id")
        from cardioforger.anatomy import chest_source

        table_doc = chest_source.load_table()
        doc = {"grid": dict(chest_source.LATTICE), "classes": table_doc["classes"]}
    else:
        model_json = Path(model_json)
        doc = json.loads(model_json.read_text())
    field_directory = Path(field_directory).resolve()
    chest = chest_field_module.load(field_directory)
    grid = {
        "shape": list(chest.shape),
        "spacing_mm": float(chest.spacing_mm),
        "origin_mm": [float(v) for v in chest.origin_mm],
        "order": "C; z fastest; origin = centre of voxel 0",
        # which part of the coverage is CT and which is inherited (v1) air padding; unknown
        # (no coverage) elsewhere: copied from the field's manifest when it records them
        **(chest.manifest.get("provenance", {}).get("coverage") or {}),
    }
    # the chest grid may differ from the v1 model's (it covers the CT crop) but not its lattice
    v1 = doc["grid"]
    shift = (np.asarray(grid["origin_mm"]) - np.asarray(v1["origin_mm"])) / chest.spacing_mm
    if (
        abs(float(v1["spacing_mm"]) - chest.spacing_mm) > 1e-9
        or np.abs(shift - np.rint(shift)).max() > 1e-6
    ):
        raise ValueError("chest field and v1 model use different voxel lattices")
    spacing = chest.spacing_mm
    files = {}

    # ---- class table, parts, placement (from the v1 context of the same chest)
    if v1_free:
        matrix = offset = None  # set from the CT heart's landmarks below
        classes_doc = {
            k: table_doc[k] for k in ("classes", "label_parts", "label_names", "chest_names")
        }
    else:
        context = AnatomyContext.load(doc["context"])
        matrix = np.zeros((3, 3))
        offset = context.to_ct_mm(np.zeros((1, 3)))[0]
        for i in range(3):
            e = np.zeros((1, 3))
            e[0, i] = 1.0
            matrix[:, i] = context.to_ct_mm(e)[0] - offset
        probe = np.random.default_rng(0).random((5, 3)) * 0.1
        if np.abs(context.to_ct_mm(probe) - (probe @ matrix.T + offset)).max() > 1e-6:
            raise ValueError("the native placement is not affine")
        classes_doc = {
            "classes": doc["classes"],
            "label_parts": {str(k): v for k, v in context.labels.parts.items()},
            "label_names": {str(k): v for k, v in context.labels.names.items()},
            "chest_names": list(context.chest.names),
        }
    (output / "classes.json").write_text(json.dumps(classes_doc, indent=1))
    files["classes.json"] = file_sha256(output / "classes.json")
    table = {int(k): v for k, v in doc["classes"].items()}

    # ---- vessel graph
    graph = VesselGraph.load(graph_directory)
    graph.save(output / "graph")
    files["graph/vessel-graph.json"] = file_sha256(output / "graph/vessel-graph.json")
    files["graph/vessel-graph.npz"] = file_sha256(output / "graph/vessel-graph.npz")
    cleaning_record = None
    cleaning_file = Path(graph_directory) / "component-cleaning.json"
    if cleaning_file.is_file():  # the tiny disconnected blobs the extraction dropped, per system
        import shutil

        shutil.copyfile(cleaning_file, output / "graph/component-cleaning.json")
        files["graph/component-cleaning.json"] = file_sha256(
            output / "graph/component-cleaning.json"
        )
        cleaning_record = component_cleaning_summary(json.loads(cleaning_file.read_text()))
    fat_record = None
    if fat_pattern is not None:
        pattern = json.loads(Path(fat_pattern).read_text())
        (output / "fat_pattern.json").write_text(json.dumps(pattern, indent=1))
        files["fat_pattern.json"] = file_sha256(output / "fat_pattern.json")
        fat_record = {"source": str(Path(fat_pattern).resolve()), "total_ml": pattern["total_ml"]}
    bodies_record = None
    if bodies_directory is not None:
        import shutil

        from cardioforger.anatomy.vessel_body import graph_sha256, load_bodies

        shutil.copytree(bodies_directory, output / "bodies")
        for f in sorted((output / "bodies").iterdir()):
            files[f"bodies/{f.name}"] = file_sha256(f)
        loaded = load_bodies(output / "bodies", graph)  # checks the graph checksum and shapes
        # the measured support of the bodies (the layer measures it again otherwise: ~1 s)
        from cardioforger.anatomy.vessel_body import save_support
        from cardioforger.anatomy.vessel_layer import VesselLayer

        layer = VesselLayer(graph, loaded, device=device)
        save_support(
            output / "bodies",
            {
                SYSTEMS[s]: data.support_record(3.0)  # VesselLayer's default node spacing
                for s, data in layer.bodies.items()
            },
        )
        files["bodies/support.npz"] = file_sha256(output / "bodies" / "support.npz")
        bodies_record = {
            "source": str(Path(bodies_directory).resolve()),
            "graph_sha256": graph_sha256(graph),
            "systems": {k: b.sha256() for k, b in loaded.bodies.items()},
        }

    # ---- CT heart landmarks and envelope (CADS group 553)
    thorax = Path(thorax_input)
    affine = np.load(thorax / "affine.npy")
    inputs = {553: np.load(thorax / "part_553.npy")}
    landmarks, union, ct_origin, ct_step = _heart_landmarks(inputs, affine)
    if v1_free:
        centres = np.array([landmarks[n]["centroid_mm"] for n in ("LV", "RV", "LA", "RA")])
        matrix, offset = 1000.0 * np.eye(3), centres.mean(0)
    union = ndi.binary_closing(union, iterations=2)
    union = ndi.binary_fill_holes(union)
    lo = np.maximum(np.argwhere(union).min(0) - 12, 0)
    hi = np.minimum(np.argwhere(union).max(0) + 13, union.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
    ct_heart_sdf = _sdf(union[box], ct_step)
    files["ct_heart.npz"] = _save(
        output / "ct_heart.npz",
        sdf_mm=ct_heart_sdf.astype(np.float16),
        origin_mm=ct_origin + lo * ct_step,
        spacing_mm=np.float64(ct_step),
    )
    (output / "landmarks.json").write_text(json.dumps({"ct_heart": landmarks}, indent=1))
    files["landmarks.json"] = file_sha256(output / "landmarks.json")
    heart_idx = np.argwhere(union)
    heart_lo_mm = ct_origin + heart_idx.min(0) * ct_step
    heart_hi_mm = ct_origin + heart_idx.max(0) * ct_step
    log(f"landmarks {time.time() - t0:.1f}s")

    # ---- obstacle fields on a box of the model grid
    codes = chest.code_volume()
    provenance = np.asarray(chest.provenance) if chest.provenance is not None else None
    roi_lo = np.maximum(np.floor((heart_lo_mm - ROI_MARGIN_MM - chest.origin_mm) / spacing), 0)
    roi_hi = np.minimum(
        np.ceil((heart_hi_mm + ROI_MARGIN_MM - chest.origin_mm) / spacing) + 1, chest.shape
    )
    roi = tuple(slice(int(a), int(b)) for a, b in zip(roi_lo, roi_hi, strict=True))
    block = np.asarray(codes[roi])
    fill = (
        np.zeros(block.shape, bool)
        if provenance is None
        else np.asarray(provenance[roi]) == FILL_PROVENANCE
    )
    bone_codes = [k for k, v in table.items() if v["category"] == "bone"]
    wall_codes = fixed_chest_tissue_codes(doc["classes"])
    organ_codes = [
        k
        for k, v in table.items()
        if any(v["name"].startswith(n) for n in (*ORGAN_NAMES, *AIRWAY_NAMES))
    ]
    bone = np.isin(block, bone_codes)
    bone_dist = ndi.distance_transform_edt(~bone, sampling=spacing)
    fixed = bone | ((bone_dist <= FIXED_BAND_MM) & np.isin(block, wall_codes) & ~fill)
    solid = bone | (np.isin(block, wall_codes) & ~fill)
    yielding = np.isin(block, organ_codes) & ~fill
    origin_roi = chest.origin_mm + roi_lo * spacing
    descending = descending_aorta_nodes(graph)
    yielding |= _tube_mask(graph, descending, origin_roi, spacing, block.shape)
    obstacle_files = {
        "bone_sdf_mm": _sdf(bone, spacing).astype(np.float16),
        "fixed_sdf_mm": _sdf(fixed, spacing).astype(np.float16),
        "obstacle_sdf_mm": _sdf(solid, spacing).astype(np.float16),
        "yielding_sdf_mm": _sdf(yielding, spacing).astype(np.float16),
    }
    files["obstacles.npz"] = _save(
        output / "obstacles.npz",
        origin_mm=origin_roi,
        spacing_mm=np.float64(spacing),
        **obstacle_files,
    )
    del bone_dist, fixed, solid, yielding
    log(f"obstacles {time.time() - t0:.1f}s")

    # ---- the patient descriptor of the accommodation (signed distances of the CT structures)
    patient_record = None
    if total_directory is not None:
        if bodies_directory is None:
            raise ValueError("the patient descriptor needs the vessel bodies (their layer)")
        from cardioforger.anatomy import accommodation_prepare as prepare

        t_patient = time.time()
        arrays, meta = prepare.prepare_patient(
            thorax_dir=thorax,
            total_dir=total_directory,
            layer=layer,
            obstacles_npz=output / "obstacles.npz",
            ct_heart_npz=output / "ct_heart.npz",
            device=device,
        )
        meta["total_directory"] = str(Path(total_directory).resolve())
        prepare.save_patient(output / "patient", arrays, meta)
        for name in ("patient.json", "patient.npz"):
            files[f"patient/{name}"] = file_sha256(output / "patient" / name)
        patient_record = {
            "total_directory": meta["total_directory"],
            "seconds": time.time() - t_patient,
        }
        del arrays
        log(f"patient descriptor {time.time() - t0:.1f}s")

    if not v1_free:
        # ---- us map preparation (the movable layer and its guards)
        crop = json.loads((_us_review(doc).parent / "model.json").read_text())["grid"]
        prep = us_map_preparation(
            codes,
            chest.origin_mm,
            spacing,
            table,
            np.asarray(crop["origin_mm"]),
            crop["shape"],
            edt=distance_transform,
            outside_by=outside_by,
        )
        files["us_prep.npz"] = _save(output / "us_prep.npz", **prep)
        log(f"us preparation {time.time() - t0:.1f}s")

        # ---- reference records and probe windows
        review = json.loads(_us_review(doc).read_text())
        (output / "us_map_reference.json").write_text(
            json.dumps(
                {
                    "us_field": doc["us_field"],
                    "rigid_bones": review["rigid_bones"],
                    "source_review": str(_us_review(doc)),
                    "note": "v1 reference records; the fit recomputes the push and the rib poses",
                },
                indent=1,
            )
        )
        files["us_map_reference.json"] = file_sha256(output / "us_map_reference.json")
        poses = json.loads(Path(window_poses).read_text())["contexts"][doc["context_identity"]]
        (output / "probe_windows.json").write_text(json.dumps(poses, indent=1))
        files["probe_windows.json"] = file_sha256(output / "probe_windows.json")

    manifest = {
        "format": FORMAT,
        "chest": chest_id if v1_free else doc["context_identity"],
        "grid": grid,
        "chest_field": {
            "directory": str(field_directory),
            "manifest_sha256": file_sha256(field_directory / "manifest.json"),
            "decoded_sha256": chest.manifest["decoded_sha256"],
        },
        "placement": {
            "matrix": matrix.tolist(),
            "offset_mm": offset.tolist(),
            **({"rule": chest_source.PLACEMENT_RULE, "kind": "ct_heart_centre"} if v1_free else {}),
        },
        "roi": {
            "origin_mm": origin_roi.tolist(),
            "shape": [int(b - a) for a, b in zip(roi_lo, roi_hi, strict=True)],
            "spacing_mm": float(spacing),
        },
        "ct_heart_bbox_mm": [heart_lo_mm.tolist(), heart_hi_mm.tolist()],
        **(
            {
                "source": {
                    "kind": "ct_frame",
                    "class_table": "anatomy/configs/chest_class_table.json",
                    "lattice": chest_source.LATTICE,
                    "air_margin_mm": (
                        chest.manifest.get("provenance", {}).get("ct_frame") or {}
                    ).get("air_margin_mm", chest_source.AIR_MARGIN_MM),
                },
                "us_qualified": False,
                "us_absent": "no us map preparation, review or probe windows (built from the CT)",
            }
            if v1_free
            else {"source_model_v1": str(model_json.resolve()), "source_model_v1_grid": v1}
        ),
        "descending_aorta_nodes": [int(descending.min()), int(descending.max()), len(descending)],
        "vessel_graph": {"directory": str(Path(graph_directory).resolve())},
        **({"vessel_component_cleaning": cleaning_record} if cleaning_record else {}),
        **({"vessel_bodies": bodies_record} if bodies_record else {}),
        **({"fat_pattern": fat_record} if fat_record else {}),
        **({"patient": patient_record} if patient_record else {}),
        "thorax_input": str(thorax.resolve()),
        "files": files,
        "sizes": {name: (output / name).stat().st_size for name in files},
        "build_seconds": time.time() - t0,
    }
    (output / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return ChestAsset.load(output)


def component_cleaning_summary(record):
    """Per vessel system, the components dropped from the mask and from the thick part of the body
    (count, mL) and the threshold, from the extraction's ``component-cleaning.json``."""

    def row(entry):
        return {
            "dropped_components": entry["dropped_components"],
            "dropped_ml": entry["dropped_ml"],
            "components_before": entry["distribution_before"]["components"],
        }

    return {
        "threshold_ml": record["threshold_ml"],
        "applied": record["applied"],
        "masks": {s: row(e) for s, e in record.get("masks", {}).items()},
        "bodies": {s: row(e) for s, e in record.get("bodies", {}).items()},
    }


def _us_review(doc):
    return (
        next(Path(p).parent for p in doc["files"] if Path(p).name == "us-labels.npy")
        / "review.json"
    )
