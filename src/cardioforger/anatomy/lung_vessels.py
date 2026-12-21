"""Lung vessel tree in the CT frame: piecewise-linear center lines with radii, stored thick, grown thin.

One forest of vessel nodes (CT frame, mm; parent index; radius; artery/vein class; origin). The thick part is stored:
the analytic pulmonary artery / vein center lines of the chest mesh (``origin`` 0, connected to the heart's outflow
rings and pulmonary-vein openings) and the thick branches extracted from the CT (``origin`` 1). The thin part
(``origin`` 2) is not stored; ``grow`` regenerates it deterministically from a seed, the stored tree and the lung mask
(coarse-to-fine, curved branches, Murray radii, kept inside the lung).

Package ``bootstrap/lung-vessels-s0011`` (format ``lung-vessel-pack-v2``): xz-compressed ``lung-vessels.npz`` with
node positions quantized to 2**-10 mm and delta-coded against the parent, parent offsets, radii at 0.01 mm, class and
origin bytes, and the lung mask on the CT grid (bit-packed); ``manifest.json`` carries the CT affine, the tube
attachments to the chest mesh, the growth parameters and sha256 of payload and decoded content.
"""

from __future__ import annotations

import hashlib
import io
import json
import lzma
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from cardioforger.anatomy.labels import LOBE_CODES
from cardioforger.core.hashing import sha256_arrays

FORMAT = "lung-vessel-pack-v2"
PAYLOAD = "lung-vessels.npz.xz"
MANIFEST = "manifest.json"
QUANTUM_MM = 2.0**-10
RADIUS_QUANTUM_MM = 0.01
ARTERY, VEIN = 0, 1
MESH_TUBE, EXTRACTED, GROWN = 0, 1, 2
ANCHOR_DECAY_MM = (
    30.0  # a vein follows its opening fully at the root and not at all this far along the tree
)
TRIM_MARGIN_MM = (
    4.0  # stub triangles within (vein outer radius + this) of the stub center line are superseded
)
GROW_DEFAULTS = {
    "seed": 1,
    "min_radius_mm": 0.75,
    "child_ratio": 0.8,
    "murray_exponent": 2.5,
    "spacing_mm": [14.0],
    "segment_mm": 1.6,
    "bend": 0.5,
    "wobble": 0.22,
    "margin_mm": 6.0,
    "class_mix_mm": 20.0,
    "class_seed": 7,
    # grown length counts as supplied length with weight
    # sum_roots (r_root / scale)^exponent / total tree length, so the roots supply what the
    # radius law was calibrated on (1.0: raw length, the original pack-v2 behavior)
    "supplied_length_weight": "calibrated",
    # minimum gap (mm) between a new branch and any vessel of the other class, beyond both
    # radii; 0 keeps the earlier recipe of packs that do not record it
    "class_clearance_mm": 0.0,
}


@dataclass
class LungVessels:
    points: np.ndarray  # (n, 3) CT frame, mm
    radius: np.ndarray  # (n,) mm
    parent: np.ndarray  # (n,) index, -1 for roots; parent < child
    cls: np.ndarray  # (n,) 0 artery, 1 vein
    origin: np.ndarray  # (n,) 0 mesh tube, 1 extracted from CT, 2 grown
    lung_mask: np.ndarray  # CT grid bool
    affine: np.ndarray  # (4, 4) grid index -> CT mm
    manifest: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.points)

    def segments(self):
        """(start, end, radius) per non-root node: the segment from its parent."""
        m = self.parent >= 0
        i = np.flatnonzero(m)
        return (
            self.points[self.parent[i]],
            self.points[i],
            0.5 * (self.radius[i] + self.radius[self.parent[i]]),
        )

    def length_mm(self):
        a, b, _ = self.segments()
        return float(np.linalg.norm(b - a, axis=1).sum())

    def volume_ml(self):
        a, b, r = self.segments()
        return float((np.pi * r**2 * np.linalg.norm(b - a, axis=1)).sum() / 1000.0)

    def stored(self):
        """the part that is packed: everything except grown nodes."""
        k = np.flatnonzero(self.origin != GROWN)
        return self._subset(k)

    def _subset(self, k):
        remap = -np.ones(len(self), np.int64)
        remap[k] = np.arange(len(k))
        p = self.parent[k]
        return LungVessels(
            self.points[k],
            self.radius[k],
            np.where(p >= 0, remap[np.maximum(p, 0)], -1),
            self.cls[k],
            self.origin[k],
            self.lung_mask,
            self.affine,
            self.manifest,
        )

    def grid_index(self, p):
        return np.rint((p - self.affine[:3, 3]) / self.affine[0, 0]).astype(np.int64)


def _check_order(parent):
    if len(parent) and (parent >= np.arange(len(parent))).any():
        raise ValueError("parent index must be smaller than the node index")


def encode(tree: LungVessels) -> dict:
    t = tree.stored()
    _check_order(t.parent)
    q = np.rint(t.points / QUANTUM_MM).astype(np.int64)
    base = np.where((t.parent >= 0)[:, None], q[np.maximum(t.parent, 0)], 0)
    return {
        "delta": (q - base).astype(np.int32),
        "parent_offset": np.where(t.parent >= 0, np.arange(len(t)) - t.parent, 0).astype(np.int32),
        "radius": np.rint(t.radius / RADIUS_QUANTUM_MM).astype(np.uint16),
        "cls": t.cls.astype(np.uint8),
        "origin": t.origin.astype(np.uint8),
        "lung_mask": np.packbits(t.lung_mask.ravel()),
    }


def decode_arrays(a: dict, shape, affine, manifest=None) -> LungVessels:
    n = len(a["radius"])
    parent = np.where(a["parent_offset"] > 0, np.arange(n) - a["parent_offset"], -1).astype(
        np.int64
    )
    q = np.zeros((n, 3), np.int64)
    for i in range(n):
        q[i] = a["delta"][i] + (q[parent[i]] if parent[i] >= 0 else 0)
    mask = np.unpackbits(a["lung_mask"], count=int(np.prod(shape))).reshape(shape).astype(bool)
    return LungVessels(
        q * QUANTUM_MM,
        a["radius"].astype(np.float64) * RADIUS_QUANTUM_MM,
        parent,
        a["cls"],
        a["origin"],
        mask,
        np.asarray(affine, float),
        manifest or {},
    )


def pack(tree: LungVessels, package_dir: Path, extra: dict) -> dict:
    """write the package for the stored part of `tree`; `extra` goes into the manifest (provenance, tubes, checks)."""
    package_dir = Path(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)
    arrays = encode(tree)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    payload = lzma.compress(buf.getvalue(), preset=9 | lzma.PRESET_EXTREME)
    (package_dir / PAYLOAD).write_bytes(payload)
    stored = tree.stored()
    manifest = {
        "format": FORMAT,
        "quantum_mm": QUANTUM_MM,
        "radius_quantum_mm": RADIUS_QUANTUM_MM,
        "payload": {
            "file": PAYLOAD,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        "decoded_sha256": sha256_arrays(arrays),
        "counts": {
            "stored_nodes": len(stored),
            "mesh_tube_nodes": int((stored.origin == MESH_TUBE).sum()),
            "extracted_nodes": int((stored.origin == EXTRACTED).sum()),
        },
        "ct_grid": {
            "shape": list(tree.lung_mask.shape),
            "affine": np.asarray(tree.affine).tolist(),
        },
        "grow_defaults": GROW_DEFAULTS,
        **extra,
    }
    (package_dir / MANIFEST).write_text(json.dumps(manifest, indent=1))
    back = load(package_dir)
    if not (
        np.array_equal(back.parent, stored.parent)
        and np.abs(back.points - stored.points).max() <= QUANTUM_MM
    ):
        raise RuntimeError("pack/decode round trip failed")
    return manifest


def load(package_dir: Path) -> LungVessels:
    """decode the stored tree (verifies the payload hash and the decoded-content hash)."""
    package_dir = Path(package_dir)
    manifest = json.loads((package_dir / MANIFEST).read_text())
    if manifest["format"] != FORMAT:
        raise ValueError(f"unsupported format {manifest['format']}")
    payload = (package_dir / manifest["payload"]["file"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["payload"]["sha256"]:
        raise ValueError("payload sha256 mismatch")
    with np.load(io.BytesIO(lzma.decompress(payload))) as z:
        arrays = {k: z[k] for k in z.files}
    if sha256_arrays(arrays) != manifest["decoded_sha256"]:
        raise ValueError("decoded content sha256 mismatch")
    grid = manifest["ct_grid"]
    return decode_arrays(arrays, tuple(grid["shape"]), grid["affine"], manifest)


def class_field(lung_mask, affine, scale_mm=20.0, seed=7):
    """Synthetic artery/vein class that interleaves through the whole lung, as a function of position.

    The CT has no artery/vein ground truth. ``grow`` gives each new terminal the color of its nearest seed in a
    random two-color Voronoi partition of the lung (about one seed per scale_mm cube, exactly half artery) and
    attaches it to a vessel of that class, so the thin arterial and venous trees interleave everywhere while each
    vessel keeps one class along its length. Plausible mixing, not the patient's real connectivity."""
    rng = np.random.default_rng(seed)
    step = float(affine[0, 0])
    pts = np.argwhere(lung_mask) * step + affine[:3, 3]
    n = max(int(len(pts) * step**3 / scale_mm**3), 2)
    seeds = pts[rng.choice(len(pts), n, replace=False)]
    colour = rng.permutation(np.arange(n) % 2).astype(np.uint8)
    tree = cKDTree(seeds)
    return lambda points: colour[tree.query(np.atleast_2d(points))[1]]


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def calibrated_length_weight(tree: LungVessels, law: dict, grown_length_mm: float) -> float:
    """weight of grown length in the radius law: the length the tube-end roots supply by the
    law (sum (r_root / scale)^exponent, the tracked forest the law was calibrated on) over the
    length of the stored lung tree plus the grown length; at most 1."""
    ends = [
        t["first_node"] + t["nodes"] - 1
        for t in tree.manifest.get("tubes", [])
        if t["name"] != "trunk"
    ]
    supplied = float(np.sum((tree.radius[ends] / law["scale"]) ** law["exponent"]))
    a, b, _ = tree.segments()
    child = np.flatnonzero(tree.parent >= 0)
    stored = float(np.linalg.norm(b - a, axis=1)[tree.origin[child] != MESH_TUBE].sum())
    return min(1.0, supplied / max(stored + grown_length_mm, 1e-9))


def restrict_lung_mask(tree, labels, origin, h, avoid=(), avoid_mm=0.0):
    """the tree's lung mask (its CT grid) restricted to lung-lobe voxels of the label volume;
    outside the volume's cube the tree's own mask stays. Lobe voxels within ``avoid_mm`` of a
    voxel holding an ``avoid`` code (other lumens, airway) are excluded, so grown branches
    route around them."""
    ii, ok = [], []
    for d, n in enumerate(tree.lung_mask.shape):
        x = tree.affine[d, 3] + tree.affine[d, d] * np.arange(n)
        k = np.rint((x - origin[d]) / h).astype(int)
        ok.append((k >= 0) & (k < labels.shape[d]))
        ii.append(np.clip(k, 0, labels.shape[d] - 1))
    sampled = labels[np.ix_(*ii)]
    lobe = np.isin(sampled, LOBE_CODES)
    if len(avoid) and avoid_mm > 0:
        near = ndi.distance_transform_edt(~np.isin(sampled, avoid), sampling=tree.affine[0, 0])
        lobe &= near > avoid_mm
    inside = ok[0][:, None, None] & ok[1][None, :, None] & ok[2][None, None, :]
    return tree.lung_mask & np.where(inside, lobe, True)


def capsule_mask(tree: LungVessels, keep, shape, origin, h, margin_mm=0.0):
    """voxels of a regular grid within (radius + margin) of a segment ending at a node in
    ``keep`` (bool per node); exact capsule distance per segment, CPU."""
    out = np.zeros(shape, bool)
    a, b, r = tree.segments()
    child = np.flatnonzero(tree.parent >= 0)
    origin = np.asarray(origin, float)
    for s in np.flatnonzero(np.asarray(keep)[child]):
        reach = r[s] + margin_mm
        lo = np.maximum(np.floor((np.minimum(a[s], b[s]) - reach - origin) / h).astype(int), 0)
        hi = np.minimum(
            np.ceil((np.maximum(a[s], b[s]) + reach - origin) / h).astype(int) + 1, shape
        )
        if (hi <= lo).any():
            continue
        g = np.stack(
            np.meshgrid(*[np.arange(p, q) for p, q in zip(lo, hi, strict=True)], indexing="ij"), -1
        )
        x = origin + g * h
        ab = b[s] - a[s]
        t = np.clip(((x - a[s]) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
        d = np.linalg.norm(x - (a[s] + t[..., None] * ab), axis=-1)
        out[tuple(slice(p, q) for p, q in zip(lo, hi, strict=True))] |= d <= reach
    return out


def corridor_mask(tree: LungVessels, shape, origin, h, radius_mm=25.0):
    """the hilum corridor: voxels within ``radius_mm`` of the chest-mesh trunk center lines
    (the pulmonary trunk/branches and the vein tubes from their atrial openings)."""
    keep = tree.origin == MESH_TUBE
    return capsule_mask(
        LungVessels(
            tree.points,
            np.zeros(len(tree)),
            tree.parent,
            tree.cls,
            tree.origin,
            tree.lung_mask,
            tree.affine,
        ),
        keep,
        shape,
        origin,
        h,
        margin_mm=radius_mm,
    )


class _CapsuleClearance:
    """Exact EDT threshold queries without an unused whole-volume distance field.

    Growth only asks whether integer path voxels are too close to an opposite
    class capsule. An exact nearest-neighbor query answers those distances.
    Near a floating-point threshold, retain SciPy's original dense decision,
    including its special convention for a volume with no zero voxel.
    """

    def __init__(self, capsules, spacing):
        self.capsules = np.array(capsules, dtype=bool, copy=True)
        self.spacing = spacing
        self.points = np.argwhere(self.capsules)
        self.tree = cKDTree(self.points * spacing) if len(self.points) else None
        self.dense = None

    def too_close(self, indices, cutoff):
        if not len(indices):
            return False
        if self.tree is not None:
            _, nearest = self.tree.query(indices * self.spacing, eps=0)
            delta = (indices - self.points[nearest]) * self.spacing
            distance = np.sqrt((delta * delta).sum(axis=1))
            # Bound coordinate/distance roundoff for the finite voxel domain.
            # This is only a trigger for the unchanged reference calculation,
            # never a relaxation of its physical clearance threshold.
            guard = (
                32
                * np.finfo(np.float64).eps
                * max(max(self.capsules.shape) * abs(self.spacing), abs(cutoff), 1.0)
            )
            ambiguous = np.any(np.abs(distance - cutoff) <= guard)
            if not ambiguous:
                return bool((distance < cutoff).any())
        if self.dense is None:
            self.dense = ndi.distance_transform_edt(~self.capsules, sampling=self.spacing)
        return bool((self.dense[tuple(indices.T)] < cutoff).any())


def grow(tree: LungVessels, **overrides) -> LungVessels:
    """append the thin branches: coarse-to-fine terminals, curved attachments, Murray radii, inside the lung.

    Deterministic for a given stored tree, lung mask and parameters (`seed`). Only nodes inside the lung mask
    can carry new branches; every new point stays at least `margin_mm` inside the lung surface (terminals) and
    inside the mask (path)."""
    # Stored packs retain their source recipe, but older spacing lists must not silently restore
    # fine passes.
    prm = {
        **GROW_DEFAULTS,
        **(tree.manifest.get("grow_defaults") or {}),
        "spacing_mm": GROW_DEFAULTS["spacing_mm"],
        **overrides,
    }
    rng = np.random.default_rng(prm["seed"])
    rmin, rho, gam = prm["min_radius_mm"], prm["child_ratio"], prm["murray_exponent"]
    step = float(tree.affine[0, 0])
    inner = ndi.binary_erosion(tree.lung_mask, iterations=max(round(prm["margin_mm"] / step), 1))
    shape = np.array(tree.lung_mask.shape)

    def inside(p, m):
        ix = tree.grid_index(p)
        ok = np.all((ix >= 0) & (ix < shape), axis=-1)
        out = np.zeros(len(p), bool)
        out[ok] = m[tuple(ix[ok].T)]
        return out

    mix = prm.get("class_mix_mm")
    field = class_field(tree.lung_mask, tree.affine, mix, prm["class_seed"]) if mix else None
    clear = float(prm.get("class_clearance_mm") or 0.0)
    if clear > 0:
        # Query clearance from stored opposite-class capsules only at sampled path voxels.
        # Grown points retain their separate exact index (radius rmin while growing).
        far = {
            c: _CapsuleClearance(
                capsule_mask(tree, tree.cls != c, shape, tree.affine[:3, 3], step), step
            )
            for c in (ARTERY, VEIN)
        }
        grown_at = {ARTERY: [], VEIN: []}
        indexed = {ARTERY: (0, None), VEIN: (0, None)}

    def clear_of_other_class(path, c):
        """a new branch of class c keeps ``clear`` mm beyond both radii from the other class."""
        ix = np.clip(tree.grid_index(path), 0, shape - 1)
        if far[c].too_close(ix, rmin + clear):
            return False
        other = grown_at[1 - c]
        built, kd = indexed[1 - c]
        if len(other) - built > 512:
            built, kd = len(other), cKDTree(np.array(other))
            indexed[1 - c] = (built, kd)
        reach = 2 * rmin + clear
        if kd is not None and np.isfinite(kd.query(path, distance_upper_bound=reach)[0]).any():
            return False
        tail = np.array(other[built:]).reshape(-1, 3)
        return not len(tail) or (np.linalg.norm(path[:, None] - tail[None], axis=-1).min() >= reach)

    P, R, par = list(tree.points), list(tree.radius), list(tree.parent)
    cls, org = list(tree.cls), list(tree.origin)
    n0 = len(P)
    # mesh tubes carry new branches only at their lung-side ends (not along the wall or the trunk)
    blocked = np.zeros(n0, bool)
    for tb in tree.manifest.get("tubes", []):
        blocked[tb["first_node"] : tb["first_node"] + tb["nodes"]] = True
        if tb["name"] != "trunk":
            blocked[tb["first_node"] + tb["nodes"] - 1] = False
    blocked = list(blocked)
    inner_pts = np.argwhere(inner) * step + tree.affine[:3, 3]
    for dmin in prm["spacing_mm"]:
        Pa = np.array(P)
        sel = np.flatnonzero(inside(Pa, tree.lung_mask) & ~np.array(blocked))
        if len(sel) == 0:
            break
        kt = cKDTree(Pa[sel])
        # arteries and veins are two trees: a terminal takes its class from the mixing field and
        # attaches only to a vessel of that class (when the lung has one), so classes interleave
        # without a vessel changing class
        ca = np.array(cls)[sel]
        by_cls = {
            c: (sel[ca == c], cKDTree(Pa[sel[ca == c]])) for c in (ARTERY, VEIN) if (ca == c).any()
        }
        cand = inner_pts[rng.integers(0, len(inner_pts), 120000)] + rng.uniform(
            -step / 2, step / 2, (120000, 3)
        )
        cand = cand[inside(cand, inner)]
        cand = cand[kt.query(cand)[0] > 0.9 * dmin]
        if len(cand) == 0:
            continue
        ct = cKDTree(cand)
        taken = np.zeros(len(cand), bool)
        keep = []
        for i in rng.permutation(len(cand)):
            if not taken[i]:
                keep.append(i)
                taken[ct.query_ball_point(cand[i], dmin)] = True
        cand = cand[keep]
        want = field(cand) if field else None
        for ci, c in enumerate(cand):
            if want is not None and int(want[ci]) in by_cls:
                s_c, kt_c = by_cls[int(want[ci])]
            else:
                s_c, kt_c = sel, kt
            ks = s_c[np.atleast_1d(kt_c.query(c, k=min(8, len(s_c)))[1])]
            best, bc = -1, 1e18
            for k in ks:
                chord = c - P[k]
                d = np.linalg.norm(chord)
                t0 = _unit(P[k] - P[par[k]]) if par[k] >= 0 else _unit(chord)
                cost = d * (1.3 - float(np.dot(t0, chord / max(d, 1e-9))))
                if cost < bc:
                    best, bc = int(k), cost
            k = best
            chord = c - P[k]
            L = float(np.linalg.norm(chord))
            u = chord / max(L, 1e-9)
            t0 = _unit(P[k] - P[par[k]]) if par[k] >= 0 else u
            rd = _unit(rng.normal(size=3))
            m0 = _unit(0.55 * t0 + 0.45 * u) * L
            m1 = _unit(u + prm["bend"] * (rd - np.dot(rd, u) * u)) * L
            ns = max(int(np.ceil(L / prm["segment_mm"])), 1)
            s_ = np.arange(1, ns + 1) / ns
            h00, h10, h01, h11 = (
                2 * s_**3 - 3 * s_**2 + 1,
                s_**3 - 2 * s_**2 + s_,
                -2 * s_**3 + 3 * s_**2,
                s_**3 - s_**2,
            )
            path = h00[:, None] * P[k] + h10[:, None] * m0 + h01[:, None] * c + h11[:, None] * m1
            walk = np.zeros(3)
            for j in range(ns - 1):
                walk = 0.8 * walk + prm["wobble"] * prm["segment_mm"] * rng.normal(size=3)
                path[j] += walk
            if not inside(path, tree.lung_mask).all():
                continue
            branch_cls = cls[k]
            if clear > 0:
                if not clear_of_other_class(path, int(branch_cls)):
                    continue
                grown_at[int(branch_cls)].extend(path)
            prev = k
            for pt in path:
                P.append(pt)
                R.append(rmin)
                par.append(prev)
                cls.append(branch_cls)
                org.append(GROWN)
                blocked.append(False)
                prev = len(P) - 1
    P, R, par = np.array(P), np.array(R), np.array(par)
    law = tree.manifest.get("radius_law")
    if law:  # same law as the extracted tree: radius from the vessel length supplied
        sub = np.zeros(len(P))
        for i in range(len(P) - 1, n0 - 1, -1):
            sub[i] += np.linalg.norm(P[i] - P[par[i]])
            sub[par[i]] += sub[i]
        weight = prm.get("supplied_length_weight", 1.0)
        if weight == "calibrated":
            weight = calibrated_length_weight(tree, law, float(sub[n0:].sum()))
        for i in range(n0, len(P)):
            R[i] = max(rmin, law["scale"] * (weight * sub[i]) ** (1.0 / law["exponent"]))
    else:
        acc = np.zeros(len(P))
        for i in range(len(P) - 1, n0 - 1, -1):  # Murray radii, bottom-up, grown nodes only
            R[i] = max(rmin, acc[i] ** (1 / gam)) if acc[i] > 0 else rmin
            acc[par[i]] += R[i] ** gam
    for i in range(n0, len(P)):  # never thicker than the vessel it hangs from
        R[i] = min(R[i], max(rmin, R[par[i]] * (1.0 if par[i] >= n0 else rho)))
    return LungVessels(
        P,
        R,
        par,
        np.array(cls, np.uint8),
        np.array(org, np.uint8),
        tree.lung_mask,
        tree.affine,
        tree.manifest,
    )


def _arc_length(tree: LungVessels) -> np.ndarray:
    s = np.zeros(len(tree))
    for i in np.flatnonzero(tree.parent >= 0):  # parents precede children
        s[i] = s[tree.parent[i]] + np.linalg.norm(tree.points[i] - tree.points[tree.parent[i]])
    return s


def _owner(tree: LungVessels) -> np.ndarray:
    top = np.arange(len(tree))
    for i in np.flatnonzero(tree.parent >= 0):
        top[i] = top[tree.parent[i]]
    return top


def heart_tubes(tree: LungVessels) -> list[dict]:
    """manifest records of the tubes the tree owns from a heart opening (the pulmonary veins)."""
    return [t for t in tree.manifest.get("tubes", []) if t.get("anchor_ref_ct") is not None]


def require_heart(tree: LungVessels, heart_ct=None, fingerprint: str | None = None) -> None:
    """Refuse a heart this tree was not built on. Its ``heart_ring`` entries are node numbers of
    one heart: on another they are valid indices of the wrong nodes, with no error of their own."""
    if not heart_tubes(tree):
        return
    manifest = tree.manifest
    if "heart_nodes" not in manifest or "heart_case_fingerprint" not in manifest:
        raise ValueError("lung vessel package records no heart: rebuild it with extract.py")
    if heart_ct is not None and len(heart_ct) != manifest["heart_nodes"]:
        raise ValueError(
            f"lung vessel package was built on a heart of {manifest['heart_nodes']} nodes, "
            f"not {len(heart_ct)}: rebuild it after a chest refit"
        )
    if fingerprint is not None and fingerprint != manifest["heart_case_fingerprint"]:
        raise ValueError(
            "lung vessel package was built on another heart (case fingerprint "
            f"{manifest['heart_case_fingerprint'][:16]}..., this one {fingerprint[:16]}...): "
            "rebuild it after a chest refit"
        )


def anchor(
    tree: LungVessels, heart_ct: np.ndarray, decay_mm: float = ANCHOR_DECAY_MM
) -> LungVessels:
    """the tree on a deformed heart: each vein (and everything hanging from it) moves with the centroid of its
    opening ring (``heart_ct`` = heart node positions in the CT frame, mm, e.g. ``chest.vessel_vertices_ct(x)``),
    fully at the opening and fading linearly to zero over ``decay_mm`` of path length. The rest stays fixed, like the
    chest mesh's own lumens."""
    require_heart(tree, heart_ct)
    s, top = _arc_length(tree), _owner(tree)
    pts = tree.points.copy()
    for t in heart_tubes(tree):
        d = np.asarray(heart_ct)[t["heart_ring"]].mean(0) - np.asarray(t["anchor_ref_ct"])
        m = top == top[t["first_node"]]
        w = np.clip(1.0 - (s[m] - s[t["first_node"]]) / decay_mm, 0.0, 1.0)
        pts[m] += w[:, None] * d
    out = LungVessels(
        pts,
        tree.radius,
        tree.parent,
        tree.cls,
        tree.origin,
        tree.lung_mask,
        tree.affine,
        tree.manifest,
    )
    return out


def trim_chest_layers(
    vessel_v_ct: np.ndarray, layers: dict, tree: LungVessels, margin_mm: float = TRIM_MARGIN_MM
) -> dict:
    """chest-mesh vessel layers without the pulmonary-vein stubs that the tree replaces.

    A triangle is removed from a superseded layer when all its vertices lie within (vein outer radius + margin) of a
    stub center line and project onto it beyond the collar; the collar (lumen vertices on the heart's opening ring)
    and the left atrium stay. Classify on the reference vertices so the topology does not depend on the heart state."""
    v = np.asarray(vessel_v_ct)
    drop = np.zeros(len(v), bool)
    names = set()
    # whole chest-mesh veins (no collar kept)
    for s in tree.manifest.get("superseded_chest_tubes", []):
        d, _ = cKDTree(np.asarray(s["centerline_2mm"], float)).query(
            v, distance_upper_bound=s["radius_mm"] + margin_mm
        )
        drop |= np.isfinite(d)
    for t in heart_tubes(tree):
        names.update(t.get("supersedes", {}).get("layers", []))
        if t.get("stub_centerline_2mm") is None:
            continue
        C = np.asarray(t["stub_centerline_2mm"], float)
        sC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        d, j = cKDTree(C).query(v, distance_upper_bound=t["radius_mm"] + 1.5 + margin_mm)
        near = np.isfinite(d)
        drop[near] |= sC[j[near]] > t["collar_mm"]
    out = {}
    for k, tri in layers.items():
        out[k] = tri[~drop[tri].all(axis=1)] if k in names else tri
    return out


def unify(chest, tree: LungVessels, heart_positions_m=None):
    """(vessel vertices CT mm, trimmed chest vessel layers, anchored tree) for a heart state
    (None = reference)."""
    require_heart(tree, fingerprint=chest.manifest["heart_case_fingerprint"])
    v = chest.vessel_vertices_ct(heart_positions_m)
    layers = trim_chest_layers(chest.vessel_v_ct, chest.vessel_layers, tree)
    return v, layers, anchor(tree, v[: chest.n_heart])


def centreline_core(tree: LungVessels, shape, origin, h):
    """Each class's center lines as face-connected one-voxel cores on the grid: (2,) + shape bool,
    (artery, vein). Segments are sampled every h/4 and consecutive voxels that differ in more than
    one index are joined one axis at a time, so each polyline is a 6-connected voxel path."""
    a, b, _ = tree.segments()
    cls = tree.cls[tree.parent >= 0]
    core = np.zeros((2, *shape), bool)
    n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / (0.25 * h)).astype(int), 1) + 1
    for k in range(len(a)):
        t = np.linspace(0.0, 1.0, n[k])[:, None]
        v = np.rint(((a[k] + (b[k] - a[k]) * t) - origin) / h).astype(np.intp)
        path = [v[0]]
        for w in v[1:]:
            for axis in np.flatnonzero(w != path[-1]):
                step = path[-1].copy()
                step[axis] = w[axis]
                path.append(step)
        path = np.asarray(path)
        path = path[np.all((path >= 0) & (path < shape), 1)]
        core[(int(cls[k]), *path.T)] = True
    return core


def rasterize_fill(
    tree: LungVessels, step_mm: float | None = None, device: str = "cuda", shape=None, origin=None
):
    """partial-volume vessel fraction on a regular grid (default: the CT grid of the package), by capsules: each
    segment is sampled every <= step/2 and every voxel within (radius + step) of a sample gets
    clip(0.5 + (radius - distance) / step, 0, 1), maximum over samples. Also returns the class of the vessel that
    fills each voxel most (0 artery, 1 vein; 255 empty): the smaller normalized distance distance / radius. Where an
    artery and a vein capsule overlap, the tracked radii overestimate both vessels (real vessels do not
    interpenetrate), so both lumens shrink to that boundary and every centre-line voxel (distance 0) keeps its own
    class (a clipped tie went to the artery, the absolute depth radius - distance to the thicker vessel);
    each class's `centreline_core` voxel keeps its class outright. Torch on ``device``."""
    import torch

    h = float(step_mm or tree.affine[0, 0])
    origin = np.asarray(tree.affine[:3, 3] if origin is None else origin, float)
    if shape is None:
        shape = tuple(int(np.ceil(n * tree.affine[0, 0] / h)) for n in tree.lung_mask.shape)
    a, b, r = tree.segments()
    child = np.flatnonzero(tree.parent >= 0)
    n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / (0.5 * h)).astype(int), 1)
    seg = np.repeat(np.arange(len(a)), n)
    tt = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[seg]
    pts = a[seg] + (b[seg] - a[seg]) * tt[:, None]
    rad = r[seg]
    cls = tree.cls[child][seg].astype(np.int64)
    dev = torch.device(device)
    shp = torch.tensor(shape, device=dev)
    fill = torch.zeros((2, int(np.prod(shape))), device=dev)  # per class (artery, vein)
    near = torch.full_like(fill, torch.inf)  # smallest distance / radius per class
    K = np.ceil((rad + h) / h).astype(int)
    for k in np.unique(K):
        sel = np.flatnonzero(k == K)
        o = torch.stack(
            torch.meshgrid(*[torch.arange(-k, k + 1, device=dev)] * 3, indexing="ij"), -1
        ).reshape(-1, 3)
        chunk = max(1, int(2e7 // len(o)))
        for c0 in range(0, len(sel), chunk):
            idx = sel[c0 : c0 + chunk]
            p = torch.as_tensor((pts[idx] - origin) / h, device=dev, dtype=torch.float32)
            rr = torch.as_tensor(rad[idx] / h, device=dev, dtype=torch.float32)
            vox = torch.round(p)[:, None, :].long() + o[None]
            d = torch.linalg.norm(vox.float() - p[:, None, :], dim=-1)
            f = torch.clamp(0.5 + rr[:, None] - d, 0, 1)  # radius and distance in voxels
            ok = (f > 0) & ((vox >= 0) & (vox < shp)).all(-1)
            lin = (vox[..., 0] * shp[1] + vox[..., 1]) * shp[2] + vox[..., 2]
            lin = torch.where(ok, lin, 0)
            cc = torch.as_tensor(cls[idx], device=dev)[:, None].expand(ok.shape)[ok]
            at = cc * fill.shape[1] + lin[ok]
            fill.view(-1).scatter_reduce_(0, at, f[ok], reduce="amax")
            rel = (d / rr[:, None].clamp_min(1e-6))[ok]
            near.view(-1).scatter_reduce_(0, at, rel, reduce="amin")
    total = fill.max(0).values
    which = near.argmin(0)
    vessel_cls = torch.where(
        total > 0, which.to(torch.uint8), torch.tensor(255, dtype=torch.uint8, device=dev)
    )
    vessel_cls = vessel_cls.reshape(shape).cpu().numpy()
    core = centreline_core(tree, shape, origin, h)
    own = core[0] ^ core[1]  # a voxel on one class's center line only keeps that class
    vessel_cls[own & (vessel_cls != 255)] = core[1][own & (vessel_cls != 255)].astype(np.uint8)
    return total.reshape(shape).cpu().numpy(), vessel_cls


def tube_mesh(tree: LungVessels, sides: int = 10, min_radius: float = 0.0):
    """triangle mesh of the tree for viewing: each branch (a chain following the child that supplies the most length)
    is swept with rotation-minimizing frames; returns (vertices (n, 3) mm, triangles (m, 3), node index per vertex)."""
    n = len(tree)
    sub = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if tree.parent[i] >= 0:
            sub[i] += np.linalg.norm(tree.points[i] - tree.points[tree.parent[i]])
            sub[tree.parent[i]] += sub[i]
    main = -np.ones(n, np.int64)
    best = -np.ones(n)
    for i in np.flatnonzero(tree.parent >= 0):
        p = tree.parent[i]
        if sub[i] > best[p]:
            best[p], main[p] = sub[i], i
    starts = [i for i in range(n) if tree.parent[i] < 0 or main[tree.parent[i]] != i]
    ang = 2 * np.pi * np.arange(sides) / sides
    V, T, NODE = [], [], []
    nv = 0
    for s0 in starts:
        chain = ([tree.parent[s0]] if tree.parent[s0] >= 0 else []) + [s0]
        while main[chain[-1]] >= 0:
            chain.append(int(main[chain[-1]]))
        if len(chain) < 2 or tree.radius[chain].max() < min_radius:
            continue
        P = tree.points[chain]
        Tg = np.gradient(P, axis=0)
        Tg /= np.maximum(np.linalg.norm(Tg, axis=1, keepdims=True), 1e-9)
        u = np.cross(Tg[0], [1.0, 0, 0] if abs(Tg[0, 0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        rings = []
        for j in range(len(P)):
            if j:
                u = u - np.dot(u, Tg[j]) * Tg[j]
                u /= max(np.linalg.norm(u), 1e-9)
            w = np.cross(Tg[j], u)
            rings.append(
                P[j] + tree.radius[chain[j]] * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w)
            )
        R_ = np.concatenate(rings)
        k = np.arange(sides)
        for j in range(len(P) - 1):
            a0, b0 = nv + j * sides + k, nv + (j + 1) * sides + k
            a1, b1 = nv + j * sides + (k + 1) % sides, nv + (j + 1) * sides + (k + 1) % sides
            T += [np.c_[a0, b0, b1], np.c_[a0, b1, a1]]
        V.append(R_)
        NODE.append(np.repeat(chain, sides))
        nv += len(R_)
    if not V:  # no branch reaches ``min_radius``: an empty mesh, not an error
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    return np.concatenate(V), np.concatenate(T), np.concatenate(NODE)
