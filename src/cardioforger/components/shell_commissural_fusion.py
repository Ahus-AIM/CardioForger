"""Explicit acute commissural nodal fusion; earlier shells remain unchanged.

Selected opposing triangle patches share mass-weighted positions/velocities.
This is an ideal kinematic bond, not a stiff penalty, grounded tip or calibrated
chronic stenosis. Initial projection is a measured physical intervention.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

SCHEMA = "aortic-commissural-fusion-v1"
LAW = "mass-weighted-nodal-identification-v1"


def reference_identity(vertices, triangles, leaflet_ids, fixed):
    digest = hashlib.sha256(b"commissural-fusion-reference-v1")
    for value, dtype in zip(
        (vertices, triangles, leaflet_ids, fixed), ("<f8", "<i8", "<i8", "?"), strict=True
    ):
        array = np.ascontiguousarray(value, dtype=dtype)
        digest.update(json.dumps([list(array.shape), dtype]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def select_fusion_patches(geometry, outer_segments=2):
    """Pair the first free band triangle inside each of all three commissures."""
    if outer_segments != 2:
        raise ValueError("This bounded candidate supports exactly two outer edge segments")
    reference, tri = geometry["reference_vertices_m"], geometry["triangles"]
    fixed, band, labels = (
        geometry["fixed_mask"],
        geometry["band_mask"],
        geometry["triangle_leaflet_ids"],
    )
    root_of = dict(
        zip(
            geometry["attachment_leaflet_vertex_ids"],
            geometry["attachment_root_vertex_ids"],
            strict=True,
        )
    )
    ends = {}
    for cusp in range(3):
        chain = geometry["free_edge_vertex_ids"][
            geometry["free_edge_offsets"][cusp] : geometry["free_edge_offsets"][cusp + 1]
        ]
        for oriented in (chain, chain[::-1]):
            post, first, second = map(int, oriented[:3])
            if not fixed[post] or fixed[[first, second]].any():
                raise ValueError("Expected fixed commissure followed by two free edge nodes")
            faces = np.flatnonzero(
                (labels == cusp)
                & np.isin(tri, [first, second]).sum(1).astype(bool)
                & (np.isin(tri, [first, second]).sum(1) == 2)
                & ~fixed[tri].any(1)
                & band[tri].all(1)
            )
            if len(faces) != 1:
                raise ValueError("Outer free edge needs exactly one wholly free band triangle")
            face = int(faces[0])
            nodes = tri[face]
            patch = np.flatnonzero(
                (labels == cusp)
                & (np.isin(tri, nodes) | fixed[tri]).all(1)
                & np.isin(tri, nodes).any(1)
            )
            ends.setdefault(int(root_of[post]), []).append(
                {
                    "cusp": cusp,
                    "post": post,
                    "triangle": face,
                    "nodes": nodes.tolist(),
                    "patch_triangles": patch.tolist(),
                    "outer_edge_nodes": [post, first, second],
                }
            )
    if len(ends) != 3 or any(len(sides) != 2 for sides in ends.values()):
        raise ValueError("Three shared root commissures with two cusp sides required")
    pairs, patches = [], []
    for root_id, sides in sorted(ends.items()):
        sides.sort(key=lambda side: side["cusp"])
        a, b = [np.asarray(side["nodes"]) for side in sides]
        row, col = linear_sum_assignment(
            np.linalg.norm(reference[a, None] - reference[b][None], axis=2)
        )
        selected = np.column_stack((a[row], b[col])).tolist()
        pairs.extend(selected)
        patches.append({"root_vertex_id": root_id, "sides": sides, "pairs": selected})
    flat = np.asarray(pairs).ravel()
    if len(np.unique(flat)) != len(flat):
        raise ValueError("Fusion candidate requires disjoint vertex pairs")
    return {
        "schema": SCHEMA,
        "law": LAW,
        "outer_edge_segments": 2,
        "reference_geometry_sha256": reference_identity(reference, tri, labels, fixed),
        "pairs": pairs,
        "commissures": patches,
        "contact_policy": "Exclude query faces incident to its exact equality counterpart",
        "interpretation": (
            "Acute ideal nodal fusion of three paired outer coaptation patches, "
            "not chronic or calibrated AS"
        ),
    }


class CommissuralFusion:
    def __init__(self, pairs, masses, identity):
        self.device = masses.device
        self.node_count = len(masses)
        self.pairs = torch.as_tensor(pairs, dtype=torch.long, device=self.device)
        self.identity = identity
        self.mass = masses.detach().to(torch.float64)
        if (
            self.pairs.ndim != 2
            or self.pairs.shape[1] != 2
            or not len(self.pairs)
            or self.pairs.min() < 0
            or self.pairs.max() >= self.node_count
            or len(torch.unique(self.pairs)) != self.pairs.numel()
        ):
            raise ValueError("Disjoint valid fusion vertex pairs required")
        if not bool(torch.isfinite(self.mass).all()) or bool((self.mass <= 0).any()):
            raise ValueError("Positive finite nodal masses required")
        self.pair_mass = self.mass[self.pairs]
        canonical = np.arange(self.node_count, dtype=np.int64)
        for a, b in self.pairs.cpu().numpy():
            canonical[max(a, b)] = min(a, b)
        self.canonical_vertex_ids = canonical
        self.last_impulse = torch.zeros(
            (1, self.node_count, 3), dtype=torch.float64, device=self.device
        )
        self.last_kinetic_work = torch.zeros(1, dtype=torch.float64, device=self.device)

    def _project(self, value):
        paired = value[:, self.pairs]
        average = (paired * self.pair_mass[None, :, :, None]).sum(2) / self.pair_mass.sum(1)[
            None, :, None
        ]
        result = value.clone()
        result.index_copy_(1, self.pairs[:, 0], average)
        result.index_copy_(1, self.pairs[:, 1], average)
        return result

    def project_positions(self, x):
        return self._project(x)

    def project_velocities(self, v):
        result = self._project(v)
        self.last_impulse.copy_((result - v) * self.mass[None, :, None])
        self.last_kinetic_work.copy_(
            0.5 * (self.mass[None, :, None] * (result.square() - v.square())).sum((1, 2))
        )
        return result

    def project_state(self, x, v):
        return self.project_positions(x), self.project_velocities(v)

    def reset_diagnostics(self):
        self.last_impulse.zero_()
        self.last_kinetic_work.zero_()


def _raw_det_c(shell, x):
    corners = shell.X64[shell.tri]
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    n = torch.linalg.cross(a, b)
    n /= n.norm(dim=-1, keepdim=True)
    u = a / a.norm(dim=-1, keepdim=True)
    v = torch.linalg.cross(n, u)
    chart = torch.stack(
        (
            torch.stack(((a * u).sum(-1), (b * u).sum(-1)), -1),
            torch.stack(((a * v).sum(-1), (b * v).sum(-1)), -1),
        ),
        -2,
    )
    y = x[:, shell.tri]
    ds = torch.stack((y[:, :, 1] - y[:, :, 0], y[:, :, 2] - y[:, :, 0]), -1)
    f = ds @ torch.linalg.inv(chart)
    c = f.transpose(-1, -2) @ f
    return torch.linalg.det(c)


def prepare_fusion(mesh, shell, closed_x, closed_v, specification, *, audit=True):
    """Configure equality adjacency; return pure projection operator and intervention audit.

    No input x/v is mutated. Parent must explicitly apply project_state after a
    strict original checkpoint load. Resume configuration can request audit=False.
    """
    spec = (
        json.loads(Path(specification).read_text())
        if isinstance(specification, (str, Path))
        else dict(specification)
    )
    if spec.get("schema") != SCHEMA or spec.get("law") != LAW:
        raise ValueError("Unsupported commissural fusion specification")
    expected = reference_identity(
        mesh.vertices, mesh.triangles, mesh.leaflet_of_triangle, mesh.fixed
    )
    if spec.get("reference_geometry_sha256") != expected:
        raise ValueError("Fusion specification belongs to another reference geometry")
    pairs = np.asarray(spec["pairs"])
    if (
        pairs.dtype.kind not in "iu"
        or pairs.ndim != 2
        or pairs.shape[1] != 2
        or pairs.min() < 0
        or pairs.max() >= len(mesh.vertices)
    ):
        raise ValueError("Integer valid fusion pairs required")
    if mesh.fixed[pairs].any():
        raise ValueError("Original fixed supports must not be fused or moved")
    vertex_leaf = np.full(len(mesh.vertices), -1)
    for label in np.unique(mesh.leaflet_of_triangle):
        vertex_leaf[np.unique(mesh.triangles[mesh.leaflet_of_triangle == label])] = label
    if np.any(vertex_leaf[pairs[:, 0]] == vertex_leaf[pairs[:, 1]]):
        raise ValueError("Fusion must join distinct cusps")
    identity = {
        "schema": SCHEMA,
        "law": LAW,
        "reference_geometry_sha256": expected,
        "pairs": pairs.tolist(),
        "outer_edge_segments": spec["outer_edge_segments"],
        "commissures": spec["commissures"],
        "contact_policy": spec["contact_policy"],
    }
    operator = CommissuralFusion(pairs, shell.mass64, identity)
    # Shared DOFs are genuine mesh adjacency, not an interleaflet contact pair.
    excluded = 0
    for a, b in pairs:
        for query, counterpart in ((int(a), int(b)), (int(b), int(a))):
            face = (shell.tri == counterpart).any(1)
            excluded += int(shell.contact_mask[query, face].sum())
            shell.contact_mask[query, face] = False
    shell.has_contact = bool(shell.contact_mask.any())
    shell.candidate_valid.zero_()
    info = {
        "identity": identity,
        "canonical_vertex_ids": operator.canonical_vertex_ids.tolist(),
        "excluded_directed_contact_entries": excluded,
        "initial_projection_applied": False,
        "scope": (
            "Configuration only; no state mutation. Ideal equality constraints "
            "add no spring potential."
        ),
    }
    if not audit:
        return operator, info
    if shell.device.type != "cuda":
        raise ValueError("Nonlinear intervention energy/quality audit requires CUDA")
    projected_x, projected_v = operator.project_state(closed_x, closed_v)
    with torch.no_grad():
        mass = shell.mass64[None, :, None]

        def totals(x, v):
            return {
                "kinetic_energy_j": float(0.5 * (mass * v.square()).sum()),
                "momentum_kg_m_s": (mass * v).sum((0, 1)).cpu().tolist(),
                "angular_momentum_kg_m2_s": torch.linalg.cross(x, mass * v)
                .sum((0, 1))
                .cpu()
                .tolist(),
                "center_of_mass_m": ((mass * x).sum((0, 1)) / mass.sum()).cpu().tolist(),
            }

        before, after = totals(closed_x, closed_v), totals(projected_x, projected_v)
        energies = {}
        for name in ("membrane_energy", "bending_energy", "chord_energy"):
            energies[name] = [
                float(getattr(shell, name)(pose.detach().to(shell.dtype)).sum())
                for pose in (closed_x, projected_x)
            ]
        raw = _raw_det_c(shell, projected_x)
        valid = (
            bool(
                torch.isfinite(projected_x).all()
                & torch.isfinite(projected_v).all()
                & torch.isfinite(raw).all()
            )
            and float(raw.min()) > 1e-12
            and all(np.isfinite(value).all() for value in energies.values())
        )
        moved = np.unique(pairs)
        info.update(
            before=before,
            after=after,
            kinetic_energy_change_j=after["kinetic_energy_j"] - before["kinetic_energy_j"],
            material_energy_before_after_j=energies,
            minimum_raw_det_c_after=float(raw.min()),
            finite_positive_quality=valid,
            projected_node_ids=moved.tolist(),
            per_node_offset_m=(projected_x - closed_x)[0, moved].cpu().tolist(),
            maximum_position_offset_m=float((projected_x - closed_x).norm(dim=-1).max()),
            fixed_position_max_change_m=float((projected_x - closed_x)[:, shell.fixed].abs().max()),
            scope=(
                "Acute mass-weighted position/velocity intervention. Material energies use "
                "actual force dtype; raw detC uses independent FP64 reference. Contact/wall "
                "energy change is not asserted without a new certified search. Angular "
                "momentum change is recorded, not assumed zero."
            ),
        )
    if not valid:
        raise ValueError("Initial fusion projection failed finite/positive-quality gate")
    operator.reset_diagnostics()
    return operator, info
