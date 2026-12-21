"""Pinned Karlsruhe EP/CM transfer, with CPU preparation and device-only application.

CBacCELLerate::MapElements chooses the nearest *cell centroid*, then evaluates
unclamped barycentric coordinates. This deliberately permits extrapolation and
is preserved by the default upstream mode. The optional reverse ownership policy
changes the reconstructed electrical reference mesh and requires a new run; it
is a numerical transfer alternative, not a physiologically validated mapping.
Optional containing-tissue forward preparation replaces centroid extrapolation
with explicit containment/coverage checks and also changes mapping identity.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cardioforger.core.hashing import file_sha256

UPSTREAM_COMMIT = "e8858d781ce12af1fca093a81a0a06522ad738bd"


def barycentric(points, tetrahedra):
    """Batched coordinates, including negative weights for exterior queries."""
    edges = (tetrahedra[:, 1:] - tetrahedra[:, :1]).transpose(0, 2, 1)
    tail = np.linalg.solve(edges, (points - tetrahedra[:, 0])[..., None])[..., 0]
    return np.concatenate((1 - tail.sum(1, keepdims=True), tail), axis=1)


def nearest_centroid_mapping(ep_nodes, ep_cells, mechanical_centers, workers=1):
    """All positions use the same units; retain EP cell ordering and tie provenance."""
    from scipy.spatial import cKDTree

    # Chunk this gather: the real mesh has over seven million tetrahedra.
    centers = np.empty((len(ep_cells), 3), dtype=np.float64)
    for start in range(0, len(ep_cells), 250_000):
        end = min(start + 250_000, len(ep_cells))
        centers[start:end] = ep_nodes[ep_cells[start:end]].mean(1)
    distance, selected = cKDTree(centers).query(mechanical_centers, workers=workers)
    points = ep_cells[selected]
    weights = barycentric(mechanical_centers, ep_nodes[points])
    return points, weights, selected, distance


def reverse_point_mapping(
    ep_nodes,
    mechanical_nodes,
    mechanical_cells,
    coupled,
    workers=1,
    *,
    policy="upstream",
    tolerance=None,
):
    """Reverse ownership: upstream serial fallback or optional minimum extrapolation.

    Original EP coordinates are mm, mechanical coordinates m. A containing cell
    overwrites earlier candidates; a tolerance-only candidate is retained only
    if no earlier candidate exists. MPI rank arbitration is not reproduced.
    """
    if policy == "minimum-extrapolation":
        return _minimum_extrapolation_mapping(
            ep_nodes,
            mechanical_nodes,
            mechanical_cells,
            coupled,
            workers,
            tolerance=1e-5 if tolerance is None else tolerance,
        )
    if policy != "upstream":
        raise ValueError("reverse policy must be upstream or minimum-extrapolation")
    if tolerance is not None:
        raise ValueError("upstream reverse tolerance is fixed at 0.1")
    from scipy.spatial import cKDTree

    tree = cKDTree(ep_nodes)
    inside_owner = np.full(len(ep_nodes), -1, dtype=np.int64)
    first_candidate = np.full(len(ep_nodes), len(mechanical_cells), dtype=np.int64)
    selected = np.flatnonzero(coupled)
    for begin in range(0, len(selected), 512):
        elements = selected[begin : begin + 512]
        tetrahedra = mechanical_nodes[mechanical_cells[elements]] * 1000
        centers = tetrahedra.mean(1)
        radius = np.linalg.norm(tetrahedra - centers[:, None], axis=-1).max(1)
        near = tree.query_ball_point(centers, radius * 1.4 * 1.001, workers=workers)
        counts = np.fromiter((len(points) for points in near), dtype=np.int64)
        if not counts.sum():
            continue
        point_ids = np.concatenate(near).astype(np.int64)
        local = np.repeat(np.arange(len(elements)), counts)
        inv = np.linalg.inv((tetrahedra[:, 1:] - tetrahedra[:, :1]).transpose(0, 2, 1))
        tail = np.einsum("nij,nj->ni", inv[local], ep_nodes[point_ids] - tetrahedra[local, 0])
        weights = np.concatenate((1 - tail.sum(1, keepdims=True), tail), axis=1)
        lo, hi = weights.min(1), weights.max(1)
        inside = (lo >= 0) & (hi <= 1)
        tolerated = (lo >= -0.1) & (hi <= 1.1)
        np.maximum.at(inside_owner, point_ids[inside], elements[local[inside]])
        np.minimum.at(first_candidate, point_ids[tolerated], elements[local[tolerated]])
    owner = np.where(inside_owner >= 0, inside_owner, first_candidate)
    mapped = owner < len(mechanical_cells)
    owner[~mapped] = 0
    points = mechanical_cells[owner]
    weights = barycentric(ep_nodes / 1000, mechanical_nodes[points])
    weights[~mapped] = 0
    return owner, points, weights, mapped


def _minimum_extrapolation_mapping(
    ep_nodes,
    mechanical_nodes,
    mechanical_cells,
    coupled,
    workers,
    *,
    tolerance,
):
    """Choose the least exterior owner; retain signed, affine-exact weights.

    Tolerance bounds every barycentric coordinate in [-tol, 1+tol]. The default
    1e-5 admits near-face roundoff at the source mesh's float32 coordinate
    precision; it is dimensionless, not a physical error bound. No wider fallback
    or clipping occurs. Among equal violations prefer the deepest interior,
    then lexicographically sorted global vertex IDs, independently of cell order.
    Unmapped nodes are explicit, with zero weights, as in upstream mode.
    """
    from scipy.spatial import cKDTree

    if not np.isfinite(tolerance) or tolerance < 0 or tolerance > 0.1:
        raise ValueError("reverse tolerance must be finite and between 0 and 0.1")
    ep_nodes = np.asarray(ep_nodes, dtype=np.float64)
    mechanical_nodes = np.asarray(mechanical_nodes, dtype=np.float64)
    selected = np.flatnonzero(coupled)
    canonical = np.sort(mechanical_cells, axis=1)
    order = np.lexsort(canonical.T[::-1])
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    # Duplicate connectivities have the same geometric identity.
    if len(order) > 1:
        groups = np.r_[0, np.cumsum(np.any(np.diff(canonical[order], axis=0), axis=1))]
        rank[order] = groups
    tree = cKDTree(ep_nodes)
    owner = np.full(len(ep_nodes), -1, dtype=np.int64)
    best_violation = np.full(len(ep_nodes), np.inf)
    best_depth = np.full(len(ep_nodes), -np.inf)
    best_rank = np.full(len(ep_nodes), np.iinfo(np.int64).max, dtype=np.int64)
    for begin in range(0, len(selected), 512):
        elements = selected[begin : begin + 512]
        tetrahedra = mechanical_nodes[mechanical_cells[elements]] * 1000
        centers = tetrahedra.mean(1)
        radius = np.linalg.norm(tetrahedra - centers[:, None], axis=-1).max(1)
        # sum(abs(weights)) <= 1+6*tol for four coordinates with sum(weights)=1.
        # The slightly wider bound also covers floating-point ball-edge ties.
        near = tree.query_ball_point(
            centers,
            radius * (1 + 8 * tolerance + 1e-12),
            workers=workers,
        )
        counts = np.fromiter((len(points) for points in near), dtype=np.int64)
        if not counts.sum():
            continue
        point_ids = np.concatenate(near).astype(np.int64)
        local = np.repeat(np.arange(len(elements)), counts)
        inv = np.linalg.inv((tetrahedra[:, 1:] - tetrahedra[:, :1]).transpose(0, 2, 1))
        tail = np.einsum("nij,nj->ni", inv[local], ep_nodes[point_ids] - tetrahedra[local, 0])
        weights = np.concatenate((1 - tail.sum(1, keepdims=True), tail), axis=1)
        depth, high = weights.min(1), weights.max(1)
        violation = np.maximum(np.maximum(-depth, high - 1), 0)
        allowed = np.isfinite(violation) & (violation <= tolerance)
        ids, candidates = point_ids[allowed], elements[local[allowed]]
        violation, depth = violation[allowed], depth[allowed]
        candidate_rank = rank[candidates]
        sorting = np.lexsort((candidate_rank, -depth, violation, ids))
        ids, candidates = ids[sorting], candidates[sorting]
        violation, depth, candidate_rank = (
            values[sorting] for values in (violation, depth, candidate_rank)
        )
        first = np.r_[True, np.diff(ids) != 0] if len(ids) else np.zeros(0, dtype=bool)
        ids, candidates = ids[first], candidates[first]
        violation, depth, candidate_rank = (
            values[first] for values in (violation, depth, candidate_rank)
        )
        equal_violation = violation == best_violation[ids]
        better = (violation < best_violation[ids]) | (
            equal_violation
            & (
                (depth > best_depth[ids])
                | ((depth == best_depth[ids]) & (candidate_rank < best_rank[ids]))
            )
        )
        ids = ids[better]
        owner[ids] = candidates[better]
        best_violation[ids], best_depth[ids], best_rank[ids] = (
            values[better] for values in (violation, depth, candidate_rank)
        )
    mapped = owner >= 0
    owner[~mapped] = 0
    points = mechanical_cells[owner]
    # Promote before the unit conversion; preserve the original point rather
    # than projecting or clipping its signed barycentric representation.
    weights = barycentric(ep_nodes / 1000, mechanical_nodes[points])
    weights[~mapped] = 0
    return owner, points, weights, mapped


def prepare_ep_mapping(
    ep_vtu,
    mechanical_case,
    output,
    workers=1,
    reverse=False,
    reverse_policy="upstream",
    reverse_tolerance=None,
    forward_policy="upstream",
    forward_tolerance=None,
    forward_fill_nearest=False,
):
    """Prepare the actual one-point T4 transfer; EP native mm -> mechanical m."""
    import meshio

    if forward_policy not in ("upstream", "containing-tissue"):
        raise ValueError("unknown forward policy")
    if forward_policy == "upstream" and forward_tolerance is not None:
        raise ValueError("upstream forward mapping has no containment tolerance")
    if reverse_policy not in ("upstream", "minimum-extrapolation"):
        raise ValueError("unknown reverse policy")
    if not reverse and (reverse_policy != "upstream" or reverse_tolerance is not None):
        raise ValueError("reverse policy options require reverse=True")
    if reverse_policy == "upstream" and reverse_tolerance is not None:
        raise ValueError("upstream reverse tolerance is fixed at 0.1")
    ep_vtu, mechanical_case, output = map(Path, (ep_vtu, mechanical_case, output))
    if forward_policy != "upstream" and any(
        (output / name).exists() for name in ("mapping.npz", "mapping.json")
    ):
        raise FileExistsError("Optional forward preparation requires a fresh mapping output")
    ep = meshio.read(ep_vtu)
    ep_cells = ep.get_cells_type("tetra")
    with np.load(mechanical_case / "case.npz") as case:
        original = case["original_nodes"] if "original_nodes" in case else case["nodes"]
        mechanical_cells = case["cells"]
        center_nodes = (
            original if forward_policy == "upstream" else np.asarray(original, dtype=np.float64)
        )
        cm_centers = center_nodes[mechanical_cells].mean(1) * 1000
        coupled = np.isin(case["parameters"][:, 10], (30, 31, 32, 33))
        target_materials = case["parameters"][:, 10].copy()
    forward = None
    if forward_policy == "upstream":
        points, weights, selected, distance = nearest_centroid_mapping(
            ep.points, ep_cells, cm_centers, workers=workers
        )
    else:
        from cardioforger.coupling.forward_mapping import containing_tetrahedron_mapping

        source_materials = ep.cell_data_dict.get("Material", {}).get("tetra")
        if source_materials is None:
            raise ValueError("Containing forward mapping requires EP cell Material tags")
        active = np.flatnonzero(coupled)
        forward = containing_tetrahedron_mapping(
            ep.points,
            ep_cells,
            cm_centers[active],
            source_materials,
            target_materials[active],
            tolerance=1e-10 if forward_tolerance is None else forward_tolerance,
            workers=workers,
        )
        if forward_fill_nearest and not forward.mapped.all():
            # rim variant: myocardium that was ring holds no EP cell; it takes the centroid of the
            # nearest EP cell of a compatible tissue, recorded in forward-fill.json
            from scipy.spatial import cKDTree

            from cardioforger.coupling.forward_mapping import FORWARD_COMPATIBILITY

            gaps = np.flatnonzero(~forward.mapped)
            centres = ep.points[ep_cells].mean(1)
            for label in np.unique(target_materials[active][gaps]):
                pool = np.flatnonzero(np.isin(source_materials, FORWARD_COMPATIBILITY[int(label)]))
                here = gaps[target_materials[active][gaps] == label]
                dist, hit = cKDTree(centres[pool]).query(cm_centers[active][here], workers=workers)
                forward.elements[here] = pool[hit]
                forward.points[here] = ep_cells[pool[hit]]
                forward.weights[here] = 0.25
                forward.distances[here] = dist
            output.mkdir(parents=True, exist_ok=True)
            (output / "forward-fill.json").write_text(
                json.dumps(
                    {
                        "filled_cells": len(gaps),
                        "of_active_cells": len(active),
                        "summary": forward.summary,
                        "largest_distance": float(forward.distances[gaps].max()),
                        "median_distance": float(np.median(forward.distances[gaps])),
                    },
                    indent=1,
                )
            )
            forward.mapped[gaps] = True
        if not forward.mapped.all():
            # Diagnostic publication is separate from a usable prepared map.
            output.mkdir(parents=True, exist_ok=True)
            (output / "forward-diagnostics.json").write_text(json.dumps(forward.summary, indent=2))
            np.savez(
                output / "forward-diagnostics.npz",
                mechanical_elements=active,
                candidate_elements=forward.elements,
                candidate_weights=forward.weights,
                mapped=forward.mapped,
                ambiguous=forward.ambiguous,
                unknown_material=forward.unknown_material,
                containing_count=forward.containing_count,
                compatible_count=forward.compatible_count,
            )
            raise ValueError(
                f"Containing forward mapping rejected: {forward.summary}; "
                "no map published; inspect forward-diagnostics files"
            )
        points = np.zeros((len(cm_centers), 4), dtype=np.int64)
        weights = np.zeros((len(cm_centers), 4), dtype=np.float64)
        selected = np.zeros(len(cm_centers), dtype=np.int64)
        distance = np.zeros(len(cm_centers))
        points[active], weights[active] = forward.points, forward.weights
        selected[active], distance[active] = forward.elements, forward.distances
    output.mkdir(parents=True, exist_ok=True)
    weights[~coupled] = 0
    arrays = dict(points=points, weights=weights, ep_cells=selected, coupled=coupled)
    if forward is not None:
        for name, values in (
            ("forward_mapped", forward.mapped),
            ("forward_ambiguous", forward.ambiguous),
            ("forward_unknown_material", forward.unknown_material),
            ("forward_containing_count", forward.containing_count),
            ("forward_compatible_count", forward.compatible_count),
        ):
            full = np.zeros(len(coupled), dtype=values.dtype)
            full[coupled] = values
            arrays[name] = full
    if reverse:
        owner, reverse_points, reverse_weights, mapped = reverse_point_mapping(
            ep.points,
            original,
            mechanical_cells,
            coupled,
            workers=workers,
            policy=reverse_policy,
            tolerance=reverse_tolerance,
        )
        if forward_fill_nearest and not mapped.all():
            # rim variant: an EP node outside all coupled tissue follows the nearest coupled cell
            # (weights clipped to the cell), recorded in reverse-fill.json
            from scipy.spatial import cKDTree

            gaps = np.flatnonzero(~mapped)
            ids = np.flatnonzero(coupled)
            corners = np.asarray(original, dtype=np.float64)[mechanical_cells[ids]]
            k = min(8, len(ids))
            dist, near = cKDTree(corners.mean(1)).query(
                ep.points[gaps] * 1e-3, k=k, workers=workers
            )
            best = []
            for g, row in zip(gaps, near, strict=True):
                tet = corners[row]
                edges = (tet[:, 1:] - tet[:, :1]).transpose(0, 2, 1)
                tail = np.linalg.solve(edges, (ep.points[g] * 1e-3 - tet[:, 0])[..., None])[..., 0]
                bary = np.column_stack((1 - tail.sum(1), tail))
                pick = int(np.argmax(bary.min(1)))
                w = np.clip(bary[pick], 0.0, None)
                w /= w.sum()
                owner[g] = ids[row[pick]]
                reverse_points[g] = mechanical_cells[ids[row[pick]]]
                reverse_weights[g] = w
                best.append(np.linalg.norm(w @ tet[pick] - ep.points[g] * 1e-3) * 1e3)
            output.mkdir(parents=True, exist_ok=True)
            (output / "reverse-fill.json").write_text(
                json.dumps(
                    {
                        "filled_nodes": len(gaps),
                        "of_ep_nodes": len(ep.points),
                        "largest_distance_mm": float(max(best)),
                        "median_distance_mm": float(np.median(best)),
                    },
                    indent=1,
                )
            )
            mapped[gaps] = True
        if reverse_policy != "upstream" and not mapped.all():
            raise ValueError(
                f"Robust reverse mapping leaves {int((~mapped).sum())} nodes unmapped; "
                "no mapping was published. Inspect geometry or explicitly choose a wider "
                "reverse_tolerance (at most 0.1); no automatic fallback is applied."
            )
        arrays.update(
            reverse_elements=owner,
            reverse_points=reverse_points,
            reverse_weights=reverse_weights,
            reverse_mapped=mapped,
        )
    np.savez(output / "mapping.npz", **arrays)
    metadata = {
        "upstream_commit": UPSTREAM_COMMIT,
        "method": "nearest EP tetrahedron centroid, unclamped barycentric weights",
        "mechanical_quadrature": "T4 one-point centroid",
        "ep_nodes": len(ep.points),
        "ep_tetrahedra": len(ep_cells),
        "mechanical_tetrahedra": len(cm_centers),
        "coupled_mechanical_tetrahedra": int(coupled.sum()),
        "coupled_material_ids": [30, 31, 32, 33],
        "uncoupled_values": "zero; these materials are not transferred by upstream",
        "mapping_geometry": "original Mesh coordinates before LoadUnloadedState",
        "ep_native_coordinates": "millimetres",
        "mechanical_native_coordinates": "metres",
        "ep_sha256": file_sha256(ep_vtu),
        "case_sha256": file_sha256(mechanical_case / "case.npz"),
        "extrapolated_coupled_centroids": int((weights[coupled].min(1) < 0).sum()),
        "largest_nearest_centroid_distance_mm": float(distance[coupled].max()),
        "centroid_ties": "SciPy cKDTree ordering; exact equidistant VTK ties unspecified",
    }
    if reverse:
        metadata.update(
            reverse_mapped_nodes=int(mapped.sum()),
            reverse_unmapped_nodes=int((~mapped).sum()),
            reverse_ownership=(
                "CBacCELLerate serial source element order; MPI rank arbitration differs"
            ),
        )
    if reverse and reverse_policy != "upstream":
        weights_reverse_min = reverse_weights[mapped].min(1)
        violation = np.maximum(
            np.maximum(-weights_reverse_min, reverse_weights[mapped].max(1) - 1), 0
        )
        metadata.update(
            reverse_policy="minimum-extrapolation-v1",
            reverse_barycentric_tolerance=1e-5 if reverse_tolerance is None else reverse_tolerance,
            reverse_ownership=(
                "minimum coordinate-bound violation, deepest interior, canonical vertex-ID tie"
            ),
            reverse_weights="signed and unclipped; float64 promotion before mm-to-m conversion",
            reverse_extrapolated_nodes=int((weights_reverse_min < 0).sum()),
            reverse_nodes_beyond_1e_5_barycentric_violation=int((violation > 1e-5).sum()),
            reverse_maximum_barycentric_violation=float(violation.max()),
            reverse_maximum_negative_weight=(
                float(max(0, -weights_reverse_min.min())) if len(weights_reverse_min) else 0.0
            ),
            mapping_sha256=file_sha256(output / "mapping.npz"),
            reverse_reference_geometry=(
                "Reconstructed unloaded EP reference positions and deformation operators change. "
                "Existing checkpoints are incompatible; start a new explicitly identified run."
            ),
            validation_scope=(
                "Numerical ownership policy only; not physiologically validated. "
                "Unmapped nodes remain explicit; no tolerance expansion or clipping."
            ),
        )
    if forward is not None:
        from cardioforger.coupling.forward_mapping import FORWARD_COMPATIBILITY

        metadata.pop("largest_nearest_centroid_distance_mm")
        metadata.pop("centroid_ties")
        metadata.update(
            method="containing EP tetrahedron with explicit tissue compatibility, signed weights",
            forward_policy="containing-tissue-v1",
            forward_barycentric_tolerance=(
                1e-10 if forward_tolerance is None else forward_tolerance
            ),
            forward_coverage=forward.summary,
            forward_material_compatibility={
                str(k): list(v) for k, v in FORWARD_COMPATIBILITY.items()
            },
            forward_material_scope=(
                "Atrial/ventricular anatomical families only; no LV/RV distinction. "
                "Multiple containing source material tags and unknown tags are blocking. "
                "Nodal ionic labeling and subregion physiology require separate validation."
            ),
            forward_ownership="deepest interior, then canonical vertex-ID tie; no nearest fallback",
            forward_ties="deepest minimum coordinate, then lexicographic sorted global vertex IDs",
            forward_weights=(
                "signed and unclipped; coordinates promoted to float64 before arithmetic"
            ),
            forward_reference_geometry=(
                "Original EP and CM mesh geometry. Forward interpolation changes; existing "
                "checkpoint mapping identity is incompatible; prepare a fresh validated candidate."
            ),
            largest_selected_centroid_distance_mm=float(distance[coupled].max()),
            mapping_sha256=file_sha256(output / "mapping.npz"),
            forward_preparation_source_sha256={
                p.name: file_sha256(p)
                for p in (Path(__file__), Path(__file__).with_name("forward_mapping.py"))
            },
            validation_scope="Numerical transfer preparation only; not physiologically validated.",
        )
    (output / "mapping.json").write_text(json.dumps(metadata, indent=2))
    return metadata


@dataclass
class EPMapping:
    points: torch.Tensor
    weights: torch.Tensor
    metadata: dict
    reverse_points: torch.Tensor | None = None
    reverse_weights: torch.Tensor | None = None
    reverse_elements: torch.Tensor | None = None
    reverse_mapped: torch.Tensor | None = None

    def interpolate(self, ep_values):
        """Device-only transfer; accept Torch or zero-copy CUDA DLPack arrays."""
        if not isinstance(ep_values, torch.Tensor):
            ep_values = torch.utils.dlpack.from_dlpack(ep_values)
        if ep_values.device != self.weights.device:
            raise ValueError("EP values and mapping must be on the same device")
        return (ep_values[self.points] * self.weights).sum(-1)

    def positions(self, mechanical_nodes):
        """Original barycentric transfer of current/reference mechanical m -> EP m."""
        if self.reverse_points is None:
            raise ValueError("prepare the mapping with reverse=True first")
        return (mechanical_nodes[self.reverse_points] * self.reverse_weights[..., None]).sum(1)

    def stretch(self, mechanical_element_stretch):
        """T4 has constant F at all quadrature points; upstream interpolation is constant."""
        if self.reverse_elements is None:
            raise ValueError("prepare the mapping with reverse=True first")
        return mechanical_element_stretch[self.reverse_elements].masked_fill(
            ~self.reverse_mapped, 0
        )


def load_ep_mapping(path, device="cuda:0"):
    path = Path(path)
    metadata = json.loads((path / "mapping.json").read_text())
    expected_hash = metadata.get("mapping_sha256")
    if expected_hash is not None and file_sha256(path / "mapping.npz") != expected_hash:
        raise ValueError("Prepared mapping arrays differ from their recorded fingerprint")
    with np.load(path / "mapping.npz") as data:
        policy = metadata.get("forward_policy")
        if policy not in (None, "containing-tissue-v1"):
            raise ValueError("Unknown prepared forward mapping policy")
        if policy is not None:
            if expected_hash is None:
                raise ValueError(
                    "Prepared containing forward mapping requires an array fingerprint"
                )
            required = (
                "forward_mapped",
                "forward_ambiguous",
                "forward_unknown_material",
                "forward_containing_count",
                "forward_compatible_count",
                "coupled",
            )
            if any(name not in data for name in required):
                raise ValueError("Prepared containing forward mapping lacks coverage flags")
            coupled = data["coupled"]
            if coupled.dtype != np.bool_ or coupled.ndim != 1:
                raise ValueError("Prepared forward mapping coupled flags must be Boolean vectors")
            if any(data[name].shape != coupled.shape for name in required):
                raise ValueError("Prepared forward mapping coverage shape mismatch")
            if any(
                data[name].dtype != np.bool_
                for name in ("forward_mapped", "forward_ambiguous", "forward_unknown_material")
            ):
                raise ValueError("Prepared forward mapping material/coverage flags must be Boolean")
            # the recorded nearest fill of a rim variant (forward-fill.json) accounts for exactly
            # its cells without a compatible containing EP cell; nothing else may lack one
            fill = path / "forward-fill.json"
            filled = json.loads(fill.read_text())["filled_cells"] if fill.exists() else 0
            if (
                not data["forward_mapped"][coupled].all()
                or data["forward_ambiguous"][coupled].any()
                or data["forward_unknown_material"][coupled].any()
                or int((data["forward_compatible_count"][coupled] < 1).sum()) != filled
            ):
                raise ValueError("Prepared forward mapping has unresolved coverage/material flags")
        reverse = {
            key: torch.as_tensor(data[key], device=device)
            for key in ("reverse_points", "reverse_weights", "reverse_elements", "reverse_mapped")
            if key in data
        }
        return EPMapping(
            torch.as_tensor(data["points"], dtype=torch.int64, device=device),
            torch.as_tensor(data["weights"], dtype=torch.float64, device=device),
            metadata,
            **reverse,
        )
