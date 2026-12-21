"""Packed CT chest mesh around the Karlsruhe reference heart (format ``chest-mesh-pack-v1``).

The chest fit (``cardioforger/components/chest_fit``) places the prepared heart in the CADS s0011 CT
chest as one conforming multi-label surface plus analytic vessel lumens. This module stores that
result compactly in Git (``bootstrap/chest-s0011``) and rebuilds it next to an installed data
version, without the CT download, CUDA or a compiler:

* chest partition: every triangle with its two labels (``front``: the side its normal points to,
  ``back``), vertices in the CT frame (mm);
* vessel layers (exact lumens, pulmonary-vein wall, blood pools) on a vertex space whose first
  ``n_heart`` vertices are the heart's mechanics nodes, so lumens continue the simulated outflow
  rings by node id and follow a deformed heart;
* the two rigid frames: ``scene_from_ct`` and ``scene_from_heart`` (heart model, m -> scene, mm).

Encoding: connectivity and labels are exact. Triangles are stored in a canonical order (each
rotated so its smallest vertex id comes first, orientation kept; chest triangles grouped by a
depth-first walk, vertices renumbered by first use, unused vertices dropped). Non-heart vertex
coordinates are quantized to ``quantum_mm`` (2^-10 mm; error at most half of it per axis),
delta-coded and xz-compressed. Blood-pool layers are stored as references to heart surface
triangles and to the other vessel layers. Heart vertices are not stored: they are the nodes of
the mechanics case, whose geometry fingerprint the package records and ``unpack`` checks.
"""

from __future__ import annotations

import hashlib
import io
import json
import lzma
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256, sha256_arrays

FORMAT = "chest-mesh-pack-v1"
PAYLOAD = "chest-mesh.npz.xz"
MANIFEST = "manifest.json"
QUANTUM_MM = 2.0**-10
POOL_PREFIX = "Blood pool"


# ----------------------------------------------------------------------------- frames and heart


# The data version whose heart the chest in bootstrap/chest-s0011 (and the lung vessel and label
# packages built on it) is fitted to. A chest cannot follow a new heart: the fingerprint check stops
# it until the chest is fitted again, and only then does this name change.
FITTED_DATA_VERSION = "main-root12"


def case_fingerprint(case) -> str:
    """sha256 over the case arrays the chest fit reads (positions, cells, triangles, surface ids,
    cell labels); equal to ``chest_fit/heart_raster.py``'s fingerprint."""
    h = hashlib.sha256()
    for key, a in [
        (k, case[k]) for k in ("initial_position", "cells", "triangles", "surface_ids")
    ] + [("labels", case["parameters"][:, 10])]:
        a = np.ascontiguousarray(a)
        h.update(key.encode())
        h.update(str(a.dtype).encode())
        if key != "labels":
            h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


FINGERPRINT_KEYS = ("initial_position", "cells", "triangles", "surface_ids", "parameters")
"""The arrays of a case file that ``case_fingerprint`` reads."""
_file_fingerprints = {}


def case_file_fingerprint(path) -> str:
    """``case_fingerprint`` of the ``case.npz`` at ``path`` (or of the folder that holds it),
    reading only the arrays it uses (a case file is 140 MB, those five 40) and computed once per
    process for an unchanged file (path, size, modification time)."""
    path = Path(path)
    path = path / "case.npz" if path.is_dir() else path
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _file_fingerprints:
        with np.load(path, allow_pickle=False) as z:
            _file_fingerprints[key] = case_fingerprint({k: z[k] for k in FINGERPRINT_KEYS})
    return _file_fingerprints[key]


@dataclass(frozen=True)
class Placement:
    """Rigid frames of the chest fit (row-vector convention ``p @ rotation + translation``)."""

    ct_rotation: np.ndarray  # scene_from_ct
    ct_translation_mm: np.ndarray
    heart_rotation: np.ndarray  # scene_from_heart (heart model positions in m)
    heart_translation_mm: np.ndarray

    @classmethod
    def from_json(cls, spec: dict) -> Placement:
        c, h = spec["scene_from_ct"], spec["scene_from_heart"]
        return cls(
            np.asarray(c["rotation"], float),
            np.asarray(c["translation_mm"], float),
            np.asarray(h["rotation"], float),
            np.asarray(h["translation_mm"], float),
        )

    def ct_to_scene(self, p_ct_mm):
        return np.asarray(p_ct_mm) @ self.ct_rotation + self.ct_translation_mm

    def scene_to_ct(self, p_scene_mm):
        return (np.asarray(p_scene_mm) - self.ct_translation_mm) @ self.ct_rotation.T

    def heart_to_scene(self, positions_m):
        """Heart model positions (m, any state of the simulation) -> scene frame (mm)."""
        return np.asarray(positions_m) * 1e3 @ self.heart_rotation + self.heart_translation_mm

    def heart_to_ct(self, positions_m):
        return self.scene_to_ct(self.heart_to_scene(positions_m))


# ----------------------------------------------------------------------------- encoding helpers


def _canonical(t: np.ndarray) -> np.ndarray:
    """Rotate each triangle so its smallest id comes first (orientation preserved)."""
    k = np.argmin(t, 1)
    return np.take_along_axis(t, (np.arange(3)[None, :] + k[:, None]) % 3, 1)


def _sorted_canonical(t: np.ndarray) -> np.ndarray:
    c = _canonical(np.asarray(t, np.int64))
    return c[np.lexsort((c[:, 2], c[:, 1], c[:, 0]))]


def _encode_triangles(t: np.ndarray) -> np.ndarray:
    """Sorted canonical triangles -> int32 (3, n): first-id deltas, then offsets of ids 2 and 3."""
    return np.stack([np.diff(t[:, 0], prepend=0), t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]]).astype(
        np.int32
    )


def _decode_triangles(code: np.ndarray) -> np.ndarray:
    first = np.cumsum(code[0].astype(np.int64))
    return np.stack([first, first + code[1], first + code[2]], 1)


def _encode_points(p: np.ndarray, quantum: float) -> tuple[np.ndarray, np.ndarray]:
    q = np.rint(np.asarray(p, np.float64) / quantum).astype(np.int64)
    if np.abs(q).max() >= 2**31:
        raise ValueError("coordinates exceed the int32 quantisation range")
    return np.diff(q, axis=0, prepend=0).T.astype(np.int32), q


def _decode_points(code: np.ndarray, quantum: float) -> np.ndarray:
    return np.cumsum(code.astype(np.int64), axis=1).T * quantum


def _depth_first_triangle_order(t: np.ndarray) -> np.ndarray:
    """Triangle order of a depth-first walk over shared edges (locality for the id coding)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import depth_first_order

    n = len(t)
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1).astype(np.int64)
    owner = np.tile(np.arange(n), 3)
    key = e[:, 0] * (int(t.max()) + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[o][1:] == key[o][:-1])
    graph = coo_matrix(
        (np.ones(len(same)), (owner[o][same], owner[o][same + 1])), shape=(n, n)
    ).tocsr()
    seen = np.zeros(n, bool)
    parts = []
    for seed in range(n):
        if not seen[seed]:
            walk = depth_first_order(graph, seed, directed=False, return_predecessors=False)
            seen[walk] = True
            parts.append(walk)
    return np.concatenate(parts)


def _first_use(t: np.ndarray, n_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    ids, first = np.unique(t.ravel(), return_index=True)
    order = ids[np.argsort(first)]
    new = np.full(n_vertices, -1, np.int64)
    new[order] = np.arange(len(order))
    return order, new


def _triangle_keys(t: np.ndarray, base: int) -> np.ndarray:
    """Orientation-free key per triangle (sorted ids packed into one int64, base ``base``)."""
    s = np.sort(np.asarray(t, np.int64), 1)
    if base**3 >= 2**63:
        raise ValueError("vertex ids too large for triangle keys")
    return (s[:, 0] * base + s[:, 1]) * base + s[:, 2]


def _orientation(t: np.ndarray) -> np.ndarray:
    """Orientation of each triangle against its sorted-ids form: 0 same, 1 reversed."""
    c = _canonical(np.asarray(t, np.int64))
    return (c[:, 1] > c[:, 2]).astype(np.int64)


# ----------------------------------------------------------------------------- canonical form


def canonical_chest(tri, front, back, n_vertices):
    """Chest partition in the packed order: (vertex order, triangles, front, back)."""
    tri = np.asarray(tri, np.int64)
    walk = _depth_first_triangle_order(tri)
    order, new = _first_use(tri[walk], n_vertices)
    t = _canonical(new[tri])
    o = np.lexsort((t[:, 2], t[:, 1], t[:, 0]))
    return order, t[o], np.asarray(front)[o], np.asarray(back)[o]


def canonical_layer(t):
    return _sorted_canonical(t)


# ----------------------------------------------------------------------------- pack / unpack


def pack(
    chest_mesh: Path,
    chest_final: Path,
    vessel_mesh: Path,
    placement: dict,
    case_path: Path,
    ct_grid: dict,
    out_dir: Path,
    provenance: dict,
    quantum_mm: float = QUANTUM_MM,
) -> dict:
    """Write ``out_dir/{chest-mesh.npz.xz, manifest.json}`` from a chest-fit work directory's
    outputs (``<page>.mesh.npz``, ``final.npz``, ``vessel_mesh.npz``) and verify by unpacking."""
    case = np.load(case_path)
    fingerprint = case_fingerprint(case)
    place = Placement.from_json(placement)
    m = np.load(chest_mesh, allow_pickle=False)
    v_ct32 = np.load(chest_final)["v_ct"]
    if not np.array_equal(place.ct_to_scene(v_ct32), m["v_scene"]):
        raise ValueError("final.npz v_ct does not map onto the page mesh v_scene")
    names, cls = [str(s) for s in m["names"]], [str(s) for s in m["cls"]]
    if len(names) > 255:
        raise ValueError("more than 255 labels")

    order, t, front, back = canonical_chest(m["tri"], m["front"], m["back"], len(v_ct32))
    pairs, pair_id = np.unique(np.stack([front, back], 1), axis=0, return_inverse=True)
    v_code, _ = _encode_points(v_ct32[order].astype(np.float64), quantum_mm)
    arrays = {
        "chest_vertices": v_code,
        "chest_triangles": _encode_triangles(t),
        "chest_label_pairs": pairs.astype(np.uint8),
        "chest_pair_id": pair_id.astype(np.uint16),
    }

    vm = np.load(vessel_mesh, allow_pickle=False)
    n_heart = int(vm["n_root9"])
    if n_heart != len(case["initial_position"]):
        raise ValueError("vessel mesh heart vertex count differs from the case")
    heart_ct = place.heart_to_ct(case["initial_position"])
    if np.abs(vm["v_ct"][:n_heart] - heart_ct).max() > 1e-9:
        raise ValueError("vessel mesh heart vertices are not the case nodes")
    extra_code, _ = _encode_points(vm["v_ct"][n_heart:], quantum_mm)
    arrays["vessel_vertices"] = extra_code
    layer_names = [str(s) for s in vm["layers"]]
    plain = [k for k in layer_names if not k.startswith(POOL_PREFIX)]
    pools = [k for k in layer_names if k.startswith(POOL_PREFIX)]
    decoded = {}
    for i, k in enumerate(plain):
        decoded[k] = canonical_layer(vm["tri_" + k])
        arrays[f"layer_{i}"] = _encode_triangles(decoded[k])
    # pool references: index into [case triangles | plain layers in order] and an orientation flag
    sources = [np.asarray(case["triangles"], np.int64)] + [decoded[k] for k in plain]
    source_t = np.concatenate(sources)
    base = len(vm["v_ct"])
    source_key = _triangle_keys(source_t, base)
    o = np.argsort(source_key, kind="stable")
    for i, k in enumerate(pools):
        pt = np.asarray(vm["tri_" + k], np.int64)
        key = _triangle_keys(pt, base)
        pos = np.searchsorted(source_key[o], key)
        pos = np.minimum(pos, len(o) - 1)
        if not np.array_equal(source_key[o][pos], key):
            raise ValueError(f"pool {k}: a triangle is in no source layer")
        ref = o[pos]
        flip = (_orientation(pt) != _orientation(source_t[ref])).astype(np.int64)
        code = np.sort(2 * ref + flip)
        arrays[f"pool_{i}"] = np.diff(code, prepend=0).astype(np.int32)

    buf = io.BytesIO()
    np.savez(buf, **arrays)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = out_dir / PAYLOAD
    payload.write_bytes(lzma.compress(buf.getvalue(), preset=9 | lzma.PRESET_EXTREME))
    manifest = {
        "format": FORMAT,
        "quantum_mm": quantum_mm,
        "payload": {
            "file": PAYLOAD,
            "bytes": payload.stat().st_size,
            "sha256": file_sha256(payload),
        },
        "heart_case_fingerprint": fingerprint,
        "names": names,
        "classes": cls,
        "plain_layers": plain,
        "pool_layers": pools,
        "counts": {
            "chest_vertices": len(order),
            "chest_vertices_unused_dropped": len(v_ct32) - len(order),
            "chest_triangles": len(t),
            "heart_nodes": n_heart,
            "vessel_extra_vertices": len(vm["v_ct"]) - n_heart,
            "vessel_triangles": {k: len(vm["tri_" + k]) for k in layer_names},
        },
        "placement": placement,
        "ct_grid": ct_grid,
        "provenance": provenance,
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")

    # verify: decode and compare with the canonical forms of the source
    got = decode(out_dir, case)
    errs = {
        "chest_max_abs_mm": float(np.abs(got.chest_v_ct - v_ct32[order]).max()),
        "vessel_max_abs_mm": float(np.abs(got.vessel_v_ct[n_heart:] - vm["v_ct"][n_heart:]).max()),
    }
    if not (np.array_equal(got.tri, t) and np.array_equal(got.front, front)):
        raise AssertionError("chest topology or labels differ after decoding")
    if not np.array_equal(got.back, back):
        raise AssertionError("chest back labels differ after decoding")
    for k in layer_names:
        src, dec = _sorted_canonical(vm["tri_" + k]), _sorted_canonical(got.vessel_layers[k])
        if not np.array_equal(src, dec):
            raise AssertionError(f"layer {k} differs after decoding")
    if max(errs.values()) > quantum_mm / 2 + 1e-9:
        raise AssertionError(f"quantisation error too large: {errs}")
    manifest["decoded_sha256"] = got.sha256()
    manifest["verified"] = {
        "topology_and_labels": "identical to the source in canonical order",
        "max_position_error_mm": errs,
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


@dataclass
class ChestMesh:
    """The chest partition and vessel layers around the heart, in the CT frame (mm).

    ``tri`` rows are oriented so their normal points to ``front``; ``names[label]`` and
    ``classes[label]`` describe each label. ``vessel_v_ct[:n_heart]`` are the heart nodes at the
    reference state; ``vessel_vertices_ct(positions_m)`` substitutes a deformed heart.
    """

    chest_v_ct: np.ndarray
    tri: np.ndarray
    front: np.ndarray
    back: np.ndarray
    names: list[str]
    classes: list[str]
    vessel_v_ct: np.ndarray
    n_heart: int
    vessel_layers: dict[str, np.ndarray]
    placement: Placement
    manifest: dict

    @property
    def chest_v_scene(self):
        return self.placement.ct_to_scene(self.chest_v_ct)

    def vessel_vertices_ct(self, heart_positions_m=None):
        if heart_positions_m is None:
            return self.vessel_v_ct
        v = self.vessel_v_ct.copy()
        v[: self.n_heart] = self.placement.heart_to_ct(heart_positions_m)
        return v

    def label_surface(self, name: str) -> np.ndarray:
        """Triangles bounding label ``name``, normals pointing out of it (into chest_v_ct)."""
        lab = self.names.index(name)
        m = (self.front == lab) | (self.back == lab)
        t = self.tri[m].copy()
        flip = self.front[m] == lab
        t[flip] = t[flip][:, [0, 2, 1]]
        return t

    def sha256(self) -> str:
        """Identity of the decoded integer content (quantized coordinates, topology, labels)."""
        q = self.manifest["quantum_mm"]
        arrays = {
            "chest_q": np.rint(self.chest_v_ct / q).astype(np.int64),
            "vessel_q": np.rint(self.vessel_v_ct[self.n_heart :] / q).astype(np.int64),
            "tri": self.tri,
            "front": self.front.astype(np.int64),
            "back": self.back.astype(np.int64),
        }
        arrays.update({"layer:" + k: v for k, v in self.vessel_layers.items()})
        return sha256_arrays(arrays)


def decode(package_dir: Path, case) -> ChestMesh:
    """Decode a package against a mechanics case (an ``np.load`` result or a path)."""
    package_dir = Path(package_dir)
    manifest = json.loads((package_dir / MANIFEST).read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{package_dir}: format {manifest.get('format')} is not {FORMAT}")
    payload = package_dir / manifest["payload"]["file"]
    if file_sha256(payload) != manifest["payload"]["sha256"]:
        raise ValueError(f"{payload}: sha256 differs from the manifest")
    if not hasattr(case, "files"):
        case = np.load(case)
    if case_fingerprint(case) != manifest["heart_case_fingerprint"]:
        raise ValueError(
            "the mechanics case is not the heart this chest was fitted to (fingerprint "
            f"{manifest['heart_case_fingerprint'][:16]}...)"
        )
    z = np.load(io.BytesIO(lzma.decompress(payload.read_bytes())))
    q = manifest["quantum_mm"]
    place = Placement.from_json(manifest["placement"])
    pairs = z["chest_label_pairs"].astype(np.int64)
    pid = z["chest_pair_id"].astype(np.int64)
    heart_ct = place.heart_to_ct(case["initial_position"])
    vessel_v = np.concatenate([heart_ct, _decode_points(z["vessel_vertices"], q)])
    layers = {}
    for i, k in enumerate(manifest["plain_layers"]):
        layers[k] = _decode_triangles(z[f"layer_{i}"])
    source_t = np.concatenate(
        [np.asarray(case["triangles"], np.int64)] + [layers[k] for k in manifest["plain_layers"]]
    )
    for i, k in enumerate(manifest["pool_layers"]):
        code = np.cumsum(z[f"pool_{i}"].astype(np.int64))
        t = source_t[code // 2].copy()
        flip = (code % 2).astype(bool)
        t[flip] = t[flip][:, [0, 2, 1]]
        layers[k] = t
    names = manifest["plain_layers"] + manifest["pool_layers"]
    return ChestMesh(
        chest_v_ct=_decode_points(z["chest_vertices"], q),
        tri=_decode_triangles(z["chest_triangles"]),
        front=pairs[pid, 0],
        back=pairs[pid, 1],
        names=list(manifest["names"]),
        classes=list(manifest["classes"]),
        vessel_v_ct=vessel_v,
        n_heart=len(heart_ct),
        vessel_layers={k: layers[k] for k in names},
        placement=place,
        manifest=manifest,
    )


def unpack(package_dir: Path, case_path: Path, out_dir: Path) -> ChestMesh:
    """Decode and write ``chest-mesh.npz``, ``vessel_mesh.npz``, ``placement.json`` and the
    manifest into ``out_dir``. The npz keys match the chest-fit outputs (``<page>.mesh.npz``,
    ``vessel_mesh.npz``), so ``chest_fit/render_check.py`` reads them directly."""
    chest = decode(package_dir, case_path)
    expected = chest.manifest.get("decoded_sha256")
    if expected and chest.sha256() != expected:
        raise ValueError("decoded content differs from the recorded identity")
    return _write_unpacked(chest, out_dir)


def rebind_surface_copies(package_dir, reference_case, target_case, out_dir):
    """Derive a fitted chest for reference-coincident surface node copies only.

    The packaged fit is verified against its original case. Positions, volume
    topology, material labels, surface order and every oriented reference face
    must remain exactly equal geometrically. Only named surface connectivity may
    select coincident copies. Unknown moving vessel attachments require a refit.
    No fingerprint check or reference package is changed.
    """
    chest = decode(package_dir, reference_case)
    source, target = np.load(reference_case), np.load(target_case)
    for key in ("initial_position", "cells", "surface_ids"):
        if not np.array_equal(source[key], target[key]):
            raise ValueError(f"Chest surface-copy rebind requires identical {key}; refit")
    if not np.array_equal(source["parameters"][:, 10], target["parameters"][:, 10]):
        raise ValueError("Chest surface-copy rebind requires identical material labels; refit")
    if ("nodes" in source.files or "nodes" in target.files) and (
        "nodes" not in source.files
        or "nodes" not in target.files
        or not np.array_equal(source["nodes"], target["nodes"])
    ):
        raise ValueError("Chest surface-copy rebind requires identical reference nodes; refit")
    old, new = source["triangles"], target["triangles"]
    if old.shape != new.shape or not np.array_equal(
        source["initial_position"][old], target["initial_position"][new]
    ):
        raise ValueError(
            "Chest surface-copy rebind requires identical oriented face geometry; refit"
        )
    changed = np.flatnonzero((old != new).any(1))
    changed_nodes = np.unique(old[old != new])
    updates = {}
    for name, triangles in chest.vessel_layers.items():
        triangles = triangles.copy()
        covered = np.zeros(len(triangles), dtype=bool)
        for index in changed:
            hit = (np.sort(triangles, axis=1) == np.sort(old[index])).all(1)
            if hit.any():
                mapping = dict(zip(old[index].tolist(), new[index].tolist(), strict=True))
                triangles[hit] = [[mapping[int(v)] for v in row] for row in triangles[hit]]
                covered |= hit
        affected = np.isin(chest.vessel_layers[name], changed_nodes).any(1)
        if (affected & ~covered).any():
            raise ValueError(f"Unknown changed-node attachment in {name}; refit")
        updates[name] = int(covered.sum())
        chest.vessel_layers[name] = triangles
    chest.manifest = json.loads(json.dumps(chest.manifest))
    chest.manifest["heart_case_fingerprint"] = case_fingerprint(target)
    chest.manifest["surface_copy_binding"] = {
        "reference_case_fingerprint": case_fingerprint(source),
        "changed_surface_rows": changed.tolist(),
        "updated_layer_faces": updates,
        "scope": "Exact coincident node copies only; chest and heart reference geometry unchanged",
    }
    chest.manifest["decoded_sha256"] = chest.sha256()
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError("Use a fresh derived chest output directory")
    return _write_unpacked(chest, out_dir)


def _write_unpacked(chest, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "chest-mesh.npz",
        v_ct=chest.chest_v_ct,
        v_scene=chest.chest_v_scene,
        tri=chest.tri,
        front=chest.front,
        back=chest.back,
        names=np.array(chest.names),
        cls=np.array(chest.classes),
    )
    np.savez_compressed(
        out_dir / "vessel_mesh.npz",
        v_ct=chest.vessel_v_ct,
        v_scene=chest.placement.ct_to_scene(chest.vessel_v_ct),
        n_root9=chest.n_heart,
        layers=np.array(list(chest.vessel_layers)),
        **{"tri_" + k: v for k, v in chest.vessel_layers.items()},
    )
    (out_dir / "placement.json").write_text(
        json.dumps(chest.manifest["placement"], indent=1) + "\n"
    )
    (out_dir / MANIFEST).write_text(json.dumps(chest.manifest, indent=1) + "\n")
    return chest


def load(out_dir: Path, case_path: Path | None = None) -> ChestMesh:
    """Load an unpacked chest directory (written by ``unpack``)."""
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / MANIFEST).read_text())
    c = np.load(out_dir / "chest-mesh.npz")
    v = np.load(out_dir / "vessel_mesh.npz")
    layers = [str(s) for s in v["layers"]]
    chest = ChestMesh(
        chest_v_ct=c["v_ct"],
        tri=c["tri"],
        front=c["front"],
        back=c["back"],
        names=[str(s) for s in c["names"]],
        classes=[str(s) for s in c["cls"]],
        vessel_v_ct=v["v_ct"],
        n_heart=int(v["n_root9"]),
        vessel_layers={k: v["tri_" + k] for k in layers},
        placement=Placement.from_json(manifest["placement"]),
        manifest=manifest,
    )
    if (
        case_path is not None
        and case_fingerprint(np.load(case_path)) != manifest["heart_case_fingerprint"]
    ):
        raise ValueError("the mechanics case is not the heart this chest was fitted to")
    return chest
