"""The six venous stubs of the native heart, as element sets that a layered model v2 leaves out.

The native mesh carries each vein as a stub: a blood piece of label 39 (code 1039, with the declared
lateral wall 3039 of the imaging layer) standing on a plug of label 38 (code 1038) in the atrial
wall. A layered model v2 does not keep them: the patient's veins enter the atria directly
(``accommodation_entry``) and the aortic and pulmonary root stubs stay native. ``NativeExclusion``
names what is left out: per vein the tetrahedra of its label-39 piece and of the label-38 piece that
shares nodes with it, and the base ring of the stub on the atrial wall (the nodes of the label-39
piece that are also nodes of atrial myocardium, labels 32 and 33), which the entry follows through
the beat. The sets are element indices of the case's mesh; ``record`` gives the model document its
statement (codes, counts, checksum) and ``arrays`` / ``from_arrays`` the stored form.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from cardioforger.anatomy import labels

VEIN_PORTS = ("svc", "ivc", "pv_rs", "pv_ri", "pv_ls", "pv_li")
ATRIUM = {"svc": "RA", "ivc": "RA", "pv_rs": "LA", "pv_ri": "LA", "pv_ls": "LA", "pv_li": "LA"}
EXCLUDED_CODES = (1038, 1039, 3039)
"""Volume codes of the left-out parts: the label-38 plug, the label-39 stub blood and its declared
lateral wall."""
EXCLUDED_LABELS = (38, 39)
ATRIAL_WALL_LABELS = (32, 33)
ATRIAL_WALL_CODES = (1032, 1033)
"""The only native tissue an entry may carve: atrial myocardium."""
PROTECTED_CODES = (
    *labels.NATIVE_MYOCARDIUM[:2],
    *labels.NATIVE_VALVE_BLOCKS,
    *labels.NATIVE_ROOT_WALL,
    *labels.NATIVE_APPOSITION_BAND,
    *labels.NATIVE_FIBROUS_SKELETON,
    *labels.SAVED_LEAFLETS,
)
"""Native tissue an entry must never touch: ventricular myocardium and septum, the valve blocks and
curtain, the root wall, the coronary layer's host tissue and the leaflets."""
FORMAT = "native-exclusion-v1"
FORMAT_ROOTS = "native-exclusion-roots-v1"
FORMAT_TUBES = "native-exclusion-tubes-v1"
"""A mesh whose veins are native roots (``imaging.native_vein_roots``): only the label-39 lumen
pieces are left out of the native heart (no label 38 exists, the tube wall stays native atrial
muscle); the lumens come back as the atrium's blood through ``MeshParts.vein_lumen_triangles``."""
EXCLUDED_CODES_ROOTS = (1039,)
"""A mesh whose veins are wall tubes with caps (``imaging.native_vein_roots``, layout ``tubes``) has
nothing to leave out: the tube wall is native atrial muscle and its blood is a part of the atrium's
cavity surface. The exclusion then names no element; it only holds the ring of each vein's mouth,
which the entry follows through the beat."""
EXCLUDED_CODES_TUBES = ()
KINDS = ("stubs", "roots", "tubes")
MARK = "native_exclusion"
OPENING_KEYS = "native_exclusion_opening_keys"
BLOCKED_KEYS = "native_exclusion_blocked_keys"
_FACES = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
RULE_ROOTS = (
    "the label-39 lumen piece of each of the six native vein roots (the connected piece behind a "
    "vein lid, surface ids 181-186; the mesh has no label 38); ring nodes: the nodes of the lid; "
    "the tube wall (labels 32 and 33) stays native and the lumen is the atrium's blood"
)
RULE_TUBES = (
    "nothing: the veins are tubes of atrial wall (labels 32 and 33) closed by cell-less caps "
    "(surface ids 181-186) whose blood is part of the atrium's cavity surface; ring nodes: the "
    "nodes of the section where the tube opens into the atrial body"
)
RULE = (
    "all tetrahedra of labels 38 and 39 (each belongs to one of the six venous stubs: the label-39 "
    "connected piece nearest the port's rim and the label-38 piece that shares nodes with it); "
    "ring nodes: nodes of the label-39 piece that are also nodes of labels 32 and 33"
)


def _pieces(cells, labels, label, n_nodes):
    """Tetrahedron indices of ``label`` and the connected piece (shared nodes) of each."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    index = np.nonzero(labels == label)[0]
    tets = cells[index]
    incidence = coo_matrix(
        (np.ones(tets.size), (np.repeat(np.arange(len(tets)), 4), tets.ravel())),
        shape=(len(tets), n_nodes),
    ).tocsr()
    _, piece = connected_components(incidence @ incidence.T)
    return index, piece


def _face_keys(cells, node_count):
    faces = cells[:, list(_FACES)].reshape(-1, 3).sort(dim=1).values
    return (faces[:, 0] * node_count + faces[:, 1]) * node_count + faces[:, 2]


def _removed_keys(removed, node_count):
    """Packed sorted face keys of all faces of the ``removed`` tetrahedra."""
    import torch

    if not len(removed):
        return torch.zeros(0, dtype=torch.int64, device=removed.device)
    return torch.unique(_face_keys(removed, node_count))


@dataclass
class StubSet:
    """One venous stub: its tetrahedra (indices into the mesh's cells) and its base ring."""

    name: str
    tets_39: np.ndarray
    tets_38: np.ndarray
    ring_nodes: np.ndarray

    def tets(self):
        return np.union1d(self.tets_39, self.tets_38)


@dataclass
class NativeExclusion:
    """The stubs left out of a model v2, by port (``kind`` ``stubs``), the lumen pieces of its
    native vein roots (``kind`` ``roots``: no label-38 elements, ``ring_nodes`` the lid nodes) or
    nothing but the mouth rings of its wall-tube veins (``kind`` ``tubes``)."""

    ports: dict
    kind: str = "stubs"

    # ------------------------------------------------------------------------ the sets
    @classmethod
    def build(cls, cells, labels, positions_m, rim_centres_m):
        """The stub sets of the mesh (``cells`` (T, 4), ``labels`` (T,)); ``rim_centres_m``: port
        name -> rim center (native metres, any frame of ``positions_m``) of the six veins."""
        cells, labels = np.asarray(cells), np.asarray(labels)
        positions = np.asarray(positions_m, np.float64)
        n = len(positions)
        i39, c39 = _pieces(cells, labels, 39, n)
        i38, c38 = _pieces(cells, labels, 38, n)
        wall_nodes = np.unique(cells[np.isin(labels, ATRIAL_WALL_LABELS)])
        pieces39 = int(c39.max()) + 1 if len(c39) else 0
        pieces38 = int(c38.max()) + 1 if len(c38) else 0
        if pieces39 < len(VEIN_PORTS) or not pieces38:
            raise ValueError(
                f"the mesh has {pieces39} label-39 and {pieces38} label-38 pieces; "
                f"{len(VEIN_PORTS)} venous stubs with their closure plugs are required"
            )
        centres39 = [positions[np.unique(cells[i39[c39 == k]])].mean(0) for k in range(pieces39)]
        out, taken = {}, set()
        for name in VEIN_PORTS:
            rim = np.asarray(rim_centres_m[name], np.float64)
            k = min(
                (k for k in range(len(centres39)) if k not in taken),
                key=lambda k: float(np.linalg.norm(centres39[k] - rim)),
            )
            taken.add(k)
            t39 = i39[c39 == k]
            n39 = np.unique(cells[t39])
            k38 = next(
                (
                    j
                    for j in range(pieces38)
                    if np.intersect1d(np.unique(cells[i38[c38 == j]]), n39).size
                ),
                None,
            )
            if k38 is None:
                raise ValueError(f"{name}: no label-38 plug shares nodes with the stub")
            ring = np.intersect1d(n39, wall_nodes)
            if len(ring) < 3:
                raise ValueError(f"{name}: the stub does not touch the atrial wall")
            out[name] = StubSet(name, t39, i38[c38 == k38], ring)
        found = sum(len(s.tets_39) for s in out.values()), sum(len(s.tets_38) for s in out.values())
        expected = int((labels == 39).sum()), int((labels == 38).sum())
        if found != expected:
            raise ValueError(f"the stubs do not cover labels 38 and 39: {found} against {expected}")
        return cls(out)

    @classmethod
    def build_roots(cls, labels, positions_m, rim_centres_m, roots):
        """The sets of a mesh with native vein roots: per vein the label-39 lumen piece of the root
        whose port rim center is nearest ``rim_centres_m`` (name -> native metres, any frame of
        ``positions_m``), and the nodes of its lid as the ring that the vein's tube follows.
        ``roots``: ``native_vein_roots.VeinRoot`` list; of the layout ``tubes`` (wall tubes with
        caps: no lumen piece, so no element is left out) the kind is ``tubes``."""
        positions = np.asarray(positions_m, np.float64)
        labels = np.asarray(labels)
        centres = [positions[r.rim_nodes].mean(0) for r in roots]
        out, taken = {}, set()
        for name in VEIN_PORTS:
            rim = np.asarray(rim_centres_m[name], np.float64)
            k = min(
                (k for k in range(len(roots)) if k not in taken),
                key=lambda k: float(np.linalg.norm(centres[k] - rim)),
            )
            taken.add(k)
            out[name] = StubSet(
                name, np.asarray(roots[k].tets, np.int64), np.zeros(0, np.int64),
                np.asarray(roots[k].lid_nodes, np.int64),
            )  # fmt: skip
        found = sum(len(s.tets_39) for s in out.values())
        if found != int((labels == 39).sum()) or (labels == 38).any():
            raise ValueError("the roots do not cover label 39 of a mesh without label 38")
        layouts = {r.layout for r in roots}
        if len(layouts) != 1:
            raise ValueError(f"the vein roots are of several layouts: {sorted(layouts)}")
        return cls(out, layouts.pop())

    @property
    def tets(self):
        return np.unique(np.concatenate([s.tets() for s in self.ports.values()]))

    def keep_mask(self, n_cells):
        """Boolean per cell of the mesh: True where the cell stays in the model."""
        keep = np.ones(n_cells, bool)
        keep[self.tets] = False
        return keep

    # ---------------------------------------------------------------------- the record
    def arrays(self):
        out = {}
        for name, s in self.ports.items():
            out[f"{name}.tets_39"] = np.asarray(s.tets_39, np.int64)
            out[f"{name}.tets_38"] = np.asarray(s.tets_38, np.int64)
            out[f"{name}.ring_nodes"] = np.asarray(s.ring_nodes, np.int64)
        return out

    @classmethod
    def from_arrays(cls, arrays, kind="stubs"):
        if kind not in KINDS:
            raise ValueError(f"unknown native exclusion kind {kind!r}")
        return cls(
            {
                name: StubSet(
                    name,
                    np.asarray(arrays[f"{name}.tets_39"]),
                    np.asarray(arrays[f"{name}.tets_38"]),
                    np.asarray(arrays[f"{name}.ring_nodes"]),
                )
                for name in VEIN_PORTS
            },
            kind,
        )

    @property
    def native_veins(self):
        """Whether the veins are native (roots or wall tubes), not stubs left out of the heart."""
        return self.kind != "stubs"

    @property
    def codes(self):
        return {"roots": EXCLUDED_CODES_ROOTS, "tubes": EXCLUDED_CODES_TUBES}.get(
            self.kind, EXCLUDED_CODES
        )

    @property
    def _format(self):
        return {"roots": FORMAT_ROOTS, "tubes": FORMAT_TUBES}.get(self.kind, FORMAT)

    def checksum(self):
        digest = hashlib.sha256()
        for key, value in sorted(self.arrays().items()):
            digest.update(key.encode())
            digest.update(np.ascontiguousarray(value, dtype="<i8").tobytes())
        return digest.hexdigest()

    def record(self, file=None):
        """The statement of the model document: ``native.excluded``."""
        return {
            "format": self._format,
            "kind": self.kind,
            "codes": list(self.codes),
            "labels": {"roots": [39], "tubes": []}.get(self.kind, list(EXCLUDED_LABELS)),
            "rule": {"roots": RULE_ROOTS, "tubes": RULE_TUBES}.get(self.kind, RULE),
            "ports": {
                name: {
                    "atrium": ATRIUM[name],
                    "tets_39": len(s.tets_39),
                    "tets_38": len(s.tets_38),
                    "ring_nodes": len(s.ring_nodes),
                }
                for name, s in self.ports.items()
            },
            "tetrahedra": len(self.tets),
            "sha256": self.checksum(),
            **({} if file is None else {"file": str(file)}),
        }

    def parts_without(self, parts):
        """``parts`` (an ``imaging.parts.MeshParts``) without the left-out tetrahedra: the mesh
        the scanner's raster of a v2 model uses. Node count and mesh identity are kept, so the
        frames of the beat still fit.

        Applying it twice is harmless: the result carries ``derived[MARK]`` (this exclusion's
        checksum) and is returned unchanged; parts left out by another exclusion are refused.
        ``derived[BLOCKED_KEYS]`` and ``derived[OPENING_KEYS]`` hold the packed face keys of the
        left-out label-39 pieces and of the left-out label-38 plugs: a surface triangle on one of
        them lies inside the caps and vein sleeves of the model and is no tissue surface
        (``SurfaceScatterers`` leaves the first out as it left out label-39 block faces, and
        silences samples on the second)."""
        import dataclasses

        import torch

        digest = self.checksum()
        marked = parts.derived.get(MARK)
        if marked is not None:
            if marked != digest:
                raise ValueError("these mesh parts already leave out a different native exclusion")
            return parts
        if self.native_veins:  # find the roots while their lumen tetrahedra are still there
            from cardioforger.imaging import native_vein_roots

            native_vein_roots.roots_of(parts)
        n_cells = len(parts.cells)
        if len(self.tets) and int(self.tets.max()) >= n_cells:
            raise ValueError("the native exclusion names tetrahedra beyond the mesh")
        keep = torch.as_tensor(self.keep_mask(n_cells), device=parts.cells.device)
        fields = {"cells": parts.cells[keep], "labels": parts.labels[keep],
                  "element_chamber": parts.element_chamber[keep]}  # fmt: skip
        for name in ("fibre_reference", "reference_gradient"):
            value = getattr(parts, name)
            if value is not None:
                fields[name] = value[keep.to(value.device)]
        removed, removed_labels = parts.cells[~keep], parts.labels[~keep]
        kept = dataclasses.replace(parts, _derived={}, **fields)  # no cached stub decisions
        kept.derived[MARK] = digest
        if "vein_roots" in parts.derived:  # the roots of the full mesh (the lumens left out)
            kept.derived["vein_roots"] = parts.derived["vein_roots"]
        stub = removed_labels == 39
        if self.native_veins:
            # the faces of a root's lumen are real surfaces (the tube wall's endocardium, the
            # lids and the port cap): the ultrasound families take them from the lumen surfaces
            # of the parts, none is blocked
            empty = removed.new_zeros(0)
            kept.derived[BLOCKED_KEYS], kept.derived[OPENING_KEYS] = empty, empty
            return kept
        kept.derived[BLOCKED_KEYS] = _removed_keys(removed[stub], parts.node_count)
        kept.derived[OPENING_KEYS] = _removed_keys(removed[~stub], parts.node_count)
        return kept

    def check(self, record):
        """Raise when ``record`` (``native.excluded`` of a model document) does not describe this
        set: format, codes, per-port counts and checksum."""
        want = self._format
        if record.get("format") != want or tuple(record.get("codes", ())) != self.codes:
            raise ValueError(f"native.excluded is not a {want} record of {self.codes}")
        if set(record["ports"]) != set(VEIN_PORTS) or self.checksum() != record.get("sha256"):
            raise ValueError("native.excluded: the element sets differ from the model's checksum")
        for name, s in self.ports.items():
            want = record["ports"][name]
            if (len(s.tets_39), len(s.tets_38), len(s.ring_nodes)) != (
                want["tets_39"],
                want["tets_38"],
                want["ring_nodes"],
            ):
                raise ValueError(f"native.excluded: {name} counts differ from the record")
        every = np.concatenate([s.tets() for s in self.ports.values()])
        if len(np.unique(every)) != len(every):
            raise ValueError("native.excluded: a tetrahedron belongs to two stubs")
