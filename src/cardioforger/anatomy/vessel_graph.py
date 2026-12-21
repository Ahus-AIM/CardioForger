"""Vessel graph ``vessel-graph-v1``: arrays, manifest, validation and tree topology.

A chest's vessels are one forest of centerline nodes (RAS mm, CT frame). Node ``i`` with
``parent[i] >= 0`` closes the segment ``parent[i] -> i`` of vessel ``vessel[i]``; the radius and
wall at both ends are the node values, except that the first segment of a branch (its parent node
belongs to another vessel) is a cylinder of the branch's own radius and wall. Geometry queries
live in ``vessel_sdf``, motion in ``vessel_attachment``, surfaces in ``vessel_surface``.

On disk ``save(directory)`` writes ``vessel-graph.npz`` (the six arrays) and ``vessel-graph.json``
(manifest). The manifest records ``arrays_sha256`` over the arrays, checked on load.
"""

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from cardioforger.anatomy.labels import VESSEL_LUMENS, VESSEL_WALLS
from cardioforger.core.hashing import sha256_arrays

FORMAT = "vessel-graph-v1"
ARRAYS_FILE = "vessel-graph.npz"
MANIFEST_FILE = "vessel-graph.json"
SYSTEMS = tuple(VESSEL_LUMENS)
"""Vessel systems in the channel order of every per-system result."""
LUMEN_CODE = np.array([VESSEL_LUMENS[s] for s in SYSTEMS], np.int32)
WALL_CODE = np.array([VESSEL_WALLS[s] for s in SYSTEMS], np.int32)
ORIGINS = ("ct_label", "ct_intensity", "constructed", "procedural")
PORT_NAMES = ("aortic", "pulmonary", "svc", "ivc", "pv_rs", "pv_ri", "pv_ls", "pv_li")
ANCHOR_MM = {
    "aortic": 80.0,
    "pulmonary": 60.0,
    "svc": 50.0,
    "ivc": 50.0,
    "pv_rs": 30.0,
    "pv_ri": 30.0,
    "pv_ls": 30.0,
    "pv_li": 30.0,
}
"""Default anchor length of a port (contract values)."""
WALL_MM = {
    "aorta": 2.0,
    "pulmonary_trunk": 1.2,
    "cava": 1.0,
    "pulmonary_vein_trunk": 0.8,
}
"""Default wall thickness (contract values, literature recall, not verified here)."""
_ARRAY_DTYPES = {
    "position_mm": np.float32,
    "radius_mm": np.float32,
    "wall_mm": np.float32,
    "parent": np.int32,
    "vessel": np.int16,
    "origin": np.uint8,
}


@dataclass(frozen=True)
class Vessel:
    """A named run of nodes of one system; ``parent_vessel`` names the vessel it branches from."""

    name: str
    system: str
    parent_vessel: str | None = None


@dataclass(frozen=True)
class Port:
    """Heart connection: the node at the heart end, the unit axis pointing away from the heart."""

    name: str
    node: int
    axis: tuple[float, float, float]
    radius_mm: float
    anchor_mm: float


@dataclass(frozen=True, eq=False)
class VesselGraph:
    position_mm: np.ndarray
    radius_mm: np.ndarray
    wall_mm: np.ndarray
    parent: np.ndarray
    vessel: np.ndarray
    origin: np.ndarray
    vessels: tuple[Vessel, ...]
    ports: tuple[Port, ...] = ()
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        for name, dtype in _ARRAY_DTYPES.items():
            a = np.array(getattr(self, name), dtype, order="C")  # a copy: never the caller's array
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        object.__setattr__(self, "vessels", tuple(self.vessels))
        object.__setattr__(self, "ports", tuple(self.ports))
        self.validate()

    # ----------------------------------------------------------------- validation
    def validate(self):
        n = len(self.radius_mm)
        if self.position_mm.shape != (n, 3):
            raise ValueError("position_mm must have shape [N,3]")
        for name in ("wall_mm", "parent", "vessel", "origin"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape [N]")
        if not np.isfinite(self.position_mm).all():
            raise ValueError("non-finite node position")
        if not (np.isfinite(self.radius_mm).all() and (self.radius_mm > 0).all()):
            raise ValueError("radius_mm must be finite and positive")
        if not (np.isfinite(self.wall_mm).all() and (self.wall_mm >= 0).all()):
            raise ValueError("wall_mm must be finite and non-negative")
        if n and ((self.parent >= np.arange(n)).any() or (self.parent < -1).any()):
            raise ValueError("parent index must be -1 or smaller than the node index")
        if len(set(v.name for v in self.vessels)) != len(self.vessels):
            raise ValueError("duplicate vessel names")
        for v in self.vessels:
            if v.system not in SYSTEMS:
                raise ValueError(f"unknown system {v.system!r}; expected one of {SYSTEMS}")
            if v.parent_vessel is not None and v.parent_vessel not in self.vessel_names:
                raise ValueError(f"vessel {v.name!r}: unknown parent vessel {v.parent_vessel!r}")
        if n and (self.vessel.min() < 0 or self.vessel.max() >= len(self.vessels)):
            raise ValueError("vessel index outside the manifest vessels")
        if n and self.origin.max() >= len(ORIGINS):
            raise ValueError("origin code outside 0..3")
        linked = np.nonzero(self.parent >= 0)[0]
        system = self.node_system
        if (system[linked] != system[self.parent[linked]]).any():
            raise ValueError("a segment joins nodes of different systems")
        degree = self.degree
        seen = set()
        for p in self.ports:
            if p.name in seen:
                raise ValueError(f"duplicate port {p.name!r}")
            seen.add(p.name)
            if not 0 <= p.node < n:
                raise ValueError(f"port {p.name!r}: node {p.node} does not exist")
            if degree[p.node] > 1:
                raise ValueError(f"port {p.name!r}: node {p.node} is not a vessel end")
            axis = np.asarray(p.axis, np.float64)
            if axis.shape != (3,) or abs(np.linalg.norm(axis) - 1.0) > 1e-3:
                raise ValueError(f"port {p.name!r}: axis must be a unit vector")
            if not (np.isfinite(p.radius_mm) and p.radius_mm > 0):
                raise ValueError(f"port {p.name!r}: radius must be positive")
            if not (np.isfinite(p.anchor_mm) and p.anchor_mm > 0):
                raise ValueError(f"port {p.name!r}: anchor length must be positive")

    # ------------------------------------------------------------------- topology
    @property
    def n_nodes(self):
        return len(self.radius_mm)

    @cached_property
    def vessel_names(self):
        return tuple(v.name for v in self.vessels)

    @cached_property
    def vessel_system(self):
        """System index (into SYSTEMS) of every vessel."""
        return np.array([SYSTEMS.index(v.system) for v in self.vessels], np.int32)

    @cached_property
    def node_system(self):
        return self.vessel_system[self.vessel] if self.n_nodes else np.zeros(0, np.int32)

    @cached_property
    def degree(self):
        """Neighbor count (parent plus children) of every node."""
        d = (self.parent >= 0).astype(np.int32)
        np.add.at(d, self.parent[self.parent >= 0], 1)
        return d

    @cached_property
    def segment_nodes(self):
        """Child node index of every segment (``parent -> node``)."""
        return np.nonzero(self.parent >= 0)[0].astype(np.int32)

    @cached_property
    def edge_length_mm(self):
        """Length of the segment closed by each node (0 at roots)."""
        out = np.zeros(self.n_nodes)
        s = self.segment_nodes
        out[s] = np.linalg.norm(
            self.position_mm[s].astype(np.float64) - self.position_mm[self.parent[s]], axis=1
        )
        return out

    def port(self, name):
        for p in self.ports:
            if p.name == name:
                return p
        raise KeyError(name)

    def arclength_from(self, node):
        """Tree distance (mm) from ``node`` to every node; ``inf`` in other components."""
        n, parent, length = self.n_nodes, self.parent.tolist(), self.edge_length_mm.tolist()
        on_path = {}
        i, dist = int(node), 0.0
        while i >= 0:
            on_path[i] = dist
            if parent[i] >= 0:
                dist += length[i]
            i = parent[i]
        out = [np.inf] * n
        for i in range(n):
            if i in on_path:
                out[i] = on_path[i]
            elif parent[i] >= 0 and out[parent[i]] != np.inf:
                out[i] = out[parent[i]] + length[i]
        return np.array(out)

    def replace(self, **changes):
        """Copy with some arrays or tables replaced."""
        keys = (*_ARRAY_DTYPES, "vessels", "ports", "provenance")
        args = {k: changes.get(k, getattr(self, k)) for k in keys}
        return VesselGraph(**args)

    # ------------------------------------------------------------------------ I/O
    def arrays(self):
        return {k: getattr(self, k) for k in _ARRAY_DTYPES}

    def manifest(self):
        return {
            "format": FORMAT,
            "arrays_file": ARRAYS_FILE,
            "arrays_sha256": sha256_arrays(self.arrays()),
            "counts": {"nodes": self.n_nodes, "segments": len(self.segment_nodes)},
            "systems": {s: [int(VESSEL_LUMENS[s]), int(VESSEL_WALLS[s])] for s in SYSTEMS},
            "origin_codes": list(ORIGINS),
            "vessels": [
                {"name": v.name, "system": v.system, "parent_vessel": v.parent_vessel}
                for v in self.vessels
            ],
            "ports": [
                {
                    "name": p.name,
                    "node": int(p.node),
                    "axis": [float(x) for x in p.axis],
                    "radius_mm": float(p.radius_mm),
                    "anchor_mm": float(p.anchor_mm),
                }
                for p in self.ports
            ],
            "provenance": self.provenance,
        }

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / ARRAYS_FILE, **self.arrays())
        (directory / MANIFEST_FILE).write_text(json.dumps(self.manifest(), indent=1))
        return directory / MANIFEST_FILE

    @classmethod
    def load(cls, path):
        """Load a directory, the manifest, or the arrays file; verifies the checksum."""
        path = Path(path)
        directory = path if path.is_dir() else path.parent
        manifest = json.loads((directory / MANIFEST_FILE).read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError(f"unsupported format {manifest.get('format')!r}")
        with np.load(directory / manifest.get("arrays_file", ARRAYS_FILE)) as z:
            arrays = {k: z[k] for k in z.files}
        missing = sorted(set(_ARRAY_DTYPES) - set(arrays))
        if missing:
            raise ValueError(f"missing arrays {missing}")
        arrays = {k: arrays[k] for k in _ARRAY_DTYPES}
        recorded = manifest.get("arrays_sha256", manifest.get("decoded_sha256"))
        if recorded is None:
            raise ValueError("manifest records no arrays checksum")
        if sha256_arrays(arrays) != recorded:
            raise ValueError("arrays sha256 mismatch")
        vessels = tuple(
            Vessel(v["name"], v["system"], v.get("parent_vessel")) for v in manifest["vessels"]
        )
        ports = tuple(
            Port(
                p["name"],
                int(p["node"]),
                tuple(float(x) for x in p["axis"]),
                float(p.get("radius_mm", p.get("radius"))),
                float(p.get("anchor_mm", p.get("anchor_length_mm"))),
            )
            for p in manifest.get("ports", [])
        )
        return cls(
            **arrays, vessels=vessels, ports=ports, provenance=manifest.get("provenance", {})
        )
