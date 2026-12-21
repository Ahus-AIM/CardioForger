"""Mesh-only quantities of one mesh, computed once and handed to every user of that mesh.

The stub pose stage builds a coronary-sinus stub on the same pre-stub mesh up to 22 times (one
per candidate pose) and reads the boundary faces, the constraint arrays, the cell-less caps and the
vein bores of that mesh each time; none of them depends on the pose. A ``MeshReuse`` is created
for one mesh, passed down explicitly (``reuse=``) and computes each quantity at most once.

Nothing is looked up by name or by array identity: every use hands the mesh in again and its
content digest (the arrays the quantities are computed from) is compared with the digest taken
at creation. A mesh that differs in a single entry raises ``MeshChanged``; a changed mesh is never
served the values of the original. The served arrays are read-only, so an in-place edit of a
shared result raises instead of corrupting the next user. The object lives as long as the stage
that created it (it is a local variable, not a module cache)."""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

# the mesh entries every quantity below is computed from (``bores`` adds nothing: it reads the same)
KEYS = ("nodes", "cells", "labels", "triangles", "surface_ids", "closure_copy", "vessel_end_nodes")


class MeshChanged(ValueError):
    """The mesh handed in is not the one this ``MeshReuse`` was made for."""


def fingerprint(mesh):
    """Digest of the arrays the reused quantities are computed from (dtype, shape and bytes)."""
    h = hashlib.blake2b(digest_size=20)
    for key in KEYS:
        value = mesh.get(key)
        if value is None:
            h.update(f"{key}:absent;".encode())
            continue
        array = np.ascontiguousarray(value)
        h.update(f"{key}:{array.dtype.str}:{array.shape};".encode())
        h.update(array.data)
    return h.hexdigest()


def _freeze(value):
    """Mark every array inside ``value`` read-only (dict/list/tuple are walked); returns it."""
    if isinstance(value, np.ndarray):
        value.setflags(write=False)
    elif isinstance(value, dict):
        for item in value.values():
            _freeze(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _freeze(item)
    return value


class MeshReuse:
    """The constraint arrays, caps and bores of one mesh, each computed on first use.

    ``computed`` counts the computations by quantity and ``served`` the uses answered from the
    stored values (a record of how much work was shared)."""

    def __init__(self, mesh):
        self.digest = fingerprint(mesh)
        self.computed = {"constraints": 0, "caps": 0, "bores": 0}
        self.served = {"constraints": 0, "caps": 0, "bores": 0}
        self._constraints = None
        self._caps = None
        self._bores = {}
        self._below_floor = {}

    def check(self, mesh):
        """``MeshChanged`` unless ``mesh`` has the content this object was made for."""
        if fingerprint(mesh) != self.digest:
            raise MeshChanged("the mesh differs from the one these quantities were computed for")

    def constraints(self, mesh):
        """``joint_remesh.constraints(mesh)`` of this mesh."""
        self.check(mesh)
        return self._constraints_of(mesh)

    def caps(self, mesh):
        """``cap_rims.caps(mesh)`` of this mesh."""
        self.check(mesh)
        return list(self._caps_of(mesh))

    def bores(self, mesh, prm):
        """``bores.find_bores(mesh, prm)`` of this mesh (one value per parameter set)."""
        self.check(mesh)
        return list(self._bores_of(mesh, prm))

    def below_floor(self, mesh, min_dihedral_deg, min_ratio):
        """Quality failures of the unchanged cells, before the stub is attached."""
        from . import joint_remesh as J

        self.check(mesh)
        key = (min_dihedral_deg, min_ratio)
        if key not in self._below_floor:
            self._below_floor[key] = _freeze(
                J.below_floor(mesh["nodes"] * 1e3, mesh["cells"], *key)
            )
        return self._below_floor[key]

    # the computations below run after ``check`` (the public methods), once per quantity

    def _once(self, name, stored, make):
        if stored is None:
            self.computed[name] += 1
            return _freeze(make())
        self.served[name] += 1
        return stored

    def _constraints_of(self, mesh):
        from . import joint_remesh as J

        self._constraints = self._once(
            "constraints", self._constraints, lambda: J.constraints(mesh)
        )
        return self._constraints

    def _caps_of(self, mesh):
        from . import cap_rims as C

        self._caps = self._once(
            "caps", self._caps, lambda: C._caps(mesh, self._constraints_of(mesh))
        )
        return self._caps

    def _bores_of(self, mesh, prm):
        from . import bores as Bo

        key = repr(dataclasses.asdict(prm)) if dataclasses.is_dataclass(prm) else repr(prm)
        self._bores[key] = self._once(
            "bores",
            self._bores.get(key),
            lambda: Bo._measure_bores(mesh, prm, self._constraints_of(mesh), self._caps_of(mesh)),
        )
        return self._bores[key]
