"""Directed, spatial vascular graph for inspection.

Every segment is oriented in the nominal direction of blood flow. Arterial
branching and venous convergence therefore use exactly the same graph rules.
No resistance, perfusion, transport or ischemia is computed by this module.
"""

import hashlib
import json
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

SCHEMA = "cardiac-vascular-1"
KINDS = ("coronary_artery", "great_artery", "great_vein")


@dataclass(frozen=True)
class Junction:
    id: str
    position_m: np.ndarray
    label: str
    boundary: str | None = None


@dataclass(frozen=True)
class Segment:
    id: str
    vessel: str
    label: str
    kind: str
    upstream: str
    downstream: str
    points_m: np.ndarray
    radius_m: np.ndarray
    wall_m: float
    source: str
    territories: tuple[str, ...] = ()
    # Distance along this named vessel, oriented with nominal flow.
    start_m: float = 0.0

    @property
    def length_m(self):
        return float(np.linalg.norm(np.diff(self.points_m, axis=0), axis=1).sum())


@dataclass
class VascularNetwork:
    junctions: dict[str, Junction]
    segments: dict[str, Segment]
    metadata: dict = field(default_factory=dict)

    def validate(self):
        """Reject ambiguous identities, disconnected endpoints and invalid metric geometry."""
        if not self.junctions or not self.segments:
            raise ValueError("A vascular graph needs junctions and segments")
        for key, node in self.junctions.items():
            if key != node.id or not key or not node.label:
                raise ValueError("Junction identities and labels must be nonempty and agree")
            p = np.asarray(node.position_m)
            if p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError(f"Invalid junction position: {key}")
        used = set()
        for key, edge in self.segments.items():
            if key != edge.id or not key or not edge.vessel or not edge.label or not edge.source:
                raise ValueError("Segment identities, labels and source must be nonempty")
            if edge.kind not in KINDS:
                raise ValueError(f"Unknown vascular kind: {edge.kind}")
            if edge.upstream == edge.downstream:
                raise ValueError(f"A segment cannot connect a junction to itself: {key}")
            if not {edge.upstream, edge.downstream} <= self.junctions.keys():
                raise ValueError(f"Unknown junction on {key}")
            p, r = np.asarray(edge.points_m), np.asarray(edge.radius_m)
            if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or r.shape != (len(p),):
                raise ValueError(f"Invalid centreline/radius shape: {key}")
            if not np.isfinite(p).all() or not np.isfinite(r).all() or (r <= 0).any():
                raise ValueError(f"Nonfinite centreline or nonpositive radius: {key}")
            if not np.isfinite(edge.wall_m) or not 0 < edge.wall_m <= 0.01:
                raise ValueError(f"Wall thickness must be positive metres: {key}")
            if not np.isfinite(edge.start_m) or edge.start_m < 0:
                raise ValueError(f"Invalid vessel distance: {key}")
            if (np.linalg.norm(np.diff(p, axis=0), axis=1) <= 1e-12).any():
                raise ValueError(f"Duplicate centreline point: {key}")
            for endpoint, jid in ((p[0], edge.upstream), (p[-1], edge.downstream)):
                if np.linalg.norm(endpoint - self.junctions[jid].position_m) > 1e-9:
                    raise ValueError(f"Spatially disconnected junction {jid} on {key}")
            used.update((edge.upstream, edge.downstream))
        if used != self.junctions.keys():
            raise ValueError("Unconnected junctions are not allowed")
        self._validate_named_vessels()
        return self

    def _validate_named_vessels(self):
        for vessel in {edge.vessel for edge in self.segments.values()}:
            rows = sorted(
                (e for e in self.segments.values() if e.vessel == vessel), key=lambda e: e.start_m
            )
            if rows[0].start_m != 0:
                raise ValueError(f"Named vessel must start at zero metres: {vessel}")
            for before, after in pairwise(rows):
                if before.downstream != after.upstream or not np.isclose(
                    before.start_m + before.length_m, after.start_m, rtol=0, atol=1e-9
                ):
                    raise ValueError(f"Named vessel is discontinuous: {vessel}")

    def downstream(self, segment_id, *, include_self=True, blocked=()):
        """Reachable segment ids, with optional already-occluded segments removed.

        This is graph reachability, including any explicitly represented loops;
        it does not infer collaterals or tissue death. A blocked starting segment
        returns no reachable segments. Venous traversal follows drainage to heart.
        """
        if segment_id not in self.segments:
            raise KeyError(segment_id)
        blocked = set(blocked)
        if not blocked <= self.segments.keys():
            raise KeyError(sorted(blocked - self.segments.keys()))
        outgoing = {}
        for edge in self.segments.values():
            outgoing.setdefault(edge.upstream, []).append(edge.id)
        visited, pending = set(), [segment_id]
        while pending:
            current = pending.pop()
            if current in visited or current in blocked:
                continue
            visited.add(current)
            pending.extend(outgoing.get(self.segments[current].downstream, ()))
        if not include_self:
            visited.discard(segment_id)
        return tuple(sorted(visited))

    def at(self, vessel, distance_m=0.0):
        """Segment containing a position along a named vessel, in nominal flow order."""
        if not np.isfinite(distance_m) or distance_m < 0:
            raise ValueError("Vessel position must be finite nonnegative metres")
        rows = sorted(
            (e for e in self.segments.values() if e.vessel == vessel), key=lambda e: e.start_m
        )
        if not rows:
            raise KeyError(vessel)
        length = rows[-1].start_m + rows[-1].length_m
        if distance_m > length:
            raise ValueError(f"Position exceeds vessel length {length:g} m")
        # A lesion exactly at a side-branch junction affects both outlets.
        for edge in rows:
            if distance_m <= edge.start_m + edge.length_m + 1e-12:
                return edge.id
        return rows[-1].id

    def affected(self, vessel, distance_m=0.0):
        """Potentially affected geometry/regions downstream of a hypothetical lesion."""
        first = self.at(vessel, distance_m)
        ids = self.downstream(first)
        return {
            "vessel": vessel,
            "distance_m": float(distance_m),
            "segment": first,
            "segments": list(ids),
            "vessels": sorted({self.segments[k].vessel for k in ids}),
            "candidate_territories": sorted({t for k in ids for t in self.segments[k].territories}),
            "territory_scope": (
                "Qualitative whole-vessel associations; these cannot localize "
                "a distal lesion's myocardial supply."
            ),
            "scope": (
                "Nominal-flow graph reachability and qualitative template associations only; "
                "not perfusion, ischemic extent or a patient-specific supply map. Collaterals, "
                "microcirculation, septal perforators and autoregulation are unresolved."
            ),
        }

    def save(self, directory, *, context=None):
        """Portable JSON topology + compressed metric geometry; refuses overwrite."""
        self.validate()
        directory = Path(directory)
        if directory.exists():
            raise FileExistsError(directory)
        directory.mkdir(parents=True)
        arrays, rows = {}, []
        for i, edge in enumerate(self.segments.values()):
            arrays[f"points_{i}"] = edge.points_m
            arrays[f"radius_{i}"] = edge.radius_m
            rows.append(
                {
                    k: getattr(edge, k)
                    for k in (
                        "id",
                        "vessel",
                        "label",
                        "kind",
                        "upstream",
                        "downstream",
                        "wall_m",
                        "source",
                        "territories",
                        "start_m",
                    )
                }
                | {"array_index": i, "length_m": edge.length_m}
            )
        arrays.update({f"context_{key}": value for key, value in (context or {}).items()})
        geometry = directory / "geometry.npz"
        np.savez_compressed(geometry, **arrays)
        payload = {
            "schema": SCHEMA,
            "units": "metres",
            "flow_direction": "upstream junction -> downstream junction; includes venous return",
            "geometry": geometry.name,
            "geometry_sha256": hashlib.sha256(geometry.read_bytes()).hexdigest(),
            "junctions": [
                {
                    "id": n.id,
                    "position_m": np.asarray(n.position_m).tolist(),
                    "label": n.label,
                    "boundary": n.boundary,
                }
                for n in self.junctions.values()
            ],
            "segments": rows,
            "metadata": self.metadata,
        }
        (directory / "vascular.json").write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        path = Path(path)
        path = path / "vascular.json" if path.is_dir() else path
        data = json.loads(path.read_text())
        if data.get("schema") != SCHEMA or data.get("units") != "metres":
            raise ValueError("Unsupported vascular schema or units")
        geometry = Path(data["geometry"])
        if geometry.name != str(geometry) or geometry.suffix != ".npz":
            raise ValueError("Vascular geometry must be a sibling NPZ")
        geometry = path.parent / geometry
        if hashlib.sha256(geometry.read_bytes()).hexdigest() != data["geometry_sha256"]:
            raise ValueError("Vascular geometry hash mismatch")
        junctions = {}
        for row in data["junctions"]:
            node = Junction(row["id"], np.asarray(row["position_m"]), row["label"], row["boundary"])
            if node.id in junctions:
                raise ValueError("Duplicate junction identity")
            junctions[node.id] = node
        segments = {}
        with np.load(geometry, allow_pickle=False) as arrays:
            for row in data["segments"]:
                row = dict(row)
                i = row.pop("array_index")
                length = row.pop("length_m")
                row["territories"] = tuple(row["territories"])
                edge = Segment(
                    **row, points_m=arrays[f"points_{i}"], radius_m=arrays[f"radius_{i}"]
                )
                if edge.id in segments or not np.isclose(edge.length_m, length, rtol=0, atol=1e-12):
                    raise ValueError("Duplicate segment identity or changed recorded length")
                segments[edge.id] = edge
        return cls(junctions, segments, data["metadata"]).validate()
