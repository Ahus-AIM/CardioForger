"""Opt-in static retained-nearest discovery; original global refresh is default."""

import hashlib
from pathlib import Path

import numpy as np
import torch

POLICY = "static-certified-nearest-strict-order-refresh-v2"
STATE_NAMES = (
    "search_margin",
    "search_distance",
    "search_inside",
    "search_anchor",
    "search_roundoff",
    "search_query_path",
    "search_wall_path",
    "search_epoch",
    "search_row_epoch",
    "search_mask",
    "refresh_reused",
    "refresh_tie_margin",
    "refresh_statistics",
    "search_path_invalid",
)
_KERNEL = None


def retained_distances(execution, x, face_ids):
    """Same FP64 closest routine as FULL discovery, evaluated on retained faces."""
    global _KERNEL
    wall = execution.wall
    query = x.detach().to(torch.float64).contiguous()
    ids = face_ids.contiguous()
    if query.device.type != "cuda":
        from cardioforger.valves.leaflet_wall_contact import _closest_on_triangles

        triangles = wall.positions[wall.triangles[ids]]
        foot = _closest_on_triangles(query[..., None, :], triangles)
        return (query[..., None, :] - foot).norm(dim=-1)
    import cupy

    directory = Path(__file__).parent
    with cupy.cuda.Device(wall.device.index):
        if _KERNEL is None:
            source = (directory / "shell_wall_execution.cu").read_text() + (
                directory / "shell_wall_refresh.cu"
            ).read_text()
            _KERNEL = cupy.RawKernel(
                source.replace("SCALAR_TYPE", "double"),
                "wall_retained_distances",
                options=("--std=c++17", "--fmad=false"),
            )
            _KERNEL.compile()
        count = ids.numel()
        k = ids.shape[-1]
        result = torch.empty_like(ids, dtype=torch.float64)
        stream = torch.cuda.current_stream(wall.device)
        with cupy.cuda.ExternalStream(stream.cuda_stream):
            _KERNEL(
                ((count + 255) // 256,),
                (256,),
                (
                    cupy.asarray(query),
                    cupy.asarray(execution._search_triangle),
                    cupy.asarray(ids),
                    cupy.asarray(result),
                    np.int32(count // k),
                    np.int32(k),
                ),
            )
    return result


def remaining_margin(
    anchor_margin, query_path, wall_path, anchor_roundoff, current_roundoff, *, path_growth=1
):
    """Distance gaps are 2-Lipschitz; charge increased force-coordinate roundoff."""
    return (
        anchor_margin
        - 2 * path_growth * (query_path + wall_path)
        - (current_roundoff - anchor_roundoff).clamp_min(0)
    )


def ambiguity_margin(sorted_distances, roundoff):
    """Distance to a tie group whose SLOT ordering may differ from FULL topk.

    Re-sorted strict distances preserve global ordering. Exact FP64 ties may
    have implementation-specific topk order; they must stay unable to win the
    FP32 nearest comparison throughout a reused block, or discovery is FULL.
    """
    if sorted_distances.shape[-1] == 1:
        return torch.full_like(sorted_distances[..., 0], float("inf"))
    tied = sorted_distances[..., 1:] == sorted_distances[..., :-1]
    first = torch.where(tied, sorted_distances[..., 1:], float("inf")).amin(-1)
    return first - sorted_distances[..., 0] - roundoff


class StaticSelectiveRefresh:
    def __init__(self, wall):
        if wall.execution_backend != "static_closest_cached" or bool((wall.velocities != 0).any()):
            raise ValueError("Selective refresh requires immutable static_closest_cached geometry")
        self.wall = wall
        shape = wall.path_bound.shape
        device = wall.device
        for name in (
            "search_margin",
            "search_distance",
            "search_roundoff",
            "search_query_path",
            "search_wall_path",
        ):
            setattr(wall, name, torch.zeros(shape, device=device, dtype=torch.float64))
        wall.search_inside = torch.zeros(shape, device=device, dtype=torch.bool)
        wall.search_anchor = torch.zeros((*shape, 3), device=device, dtype=torch.float64)
        wall.search_epoch = torch.zeros((), device=device, dtype=torch.int64)
        wall.search_row_epoch = torch.full(shape, -1, device=device, dtype=torch.int64)
        wall.search_mask = wall.active_nodes.clone()
        wall.refresh_reused = torch.zeros(shape, device=device, dtype=torch.bool)
        wall.refresh_tie_margin = torch.full(
            shape, float("inf"), device=device, dtype=torch.float64
        )
        wall.refresh_statistics = torch.zeros(4, device=device, dtype=torch.int64)
        wall.search_path_invalid = torch.zeros(shape, device=device, dtype=torch.bool)
        directory = Path(__file__).parent
        source = (directory / "shell_wall_execution.cu").read_bytes() + (
            directory / "shell_wall_refresh.cu"
        ).read_bytes()
        self.identity = dict(
            policy=POLICY,
            ledger="FULL every boundary",
            inactive_only_reuse=False,
            tie_rule="FULL if any retained exact FP64 distance tie exists",
            source_distance_kernel_sha256=hashlib.sha256(source).hexdigest(),
            source_refresh_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            domain="No closed-domain/cap classification inferred from physical-feature sign",
            retry="None; original end-coverage rejection remains fail-closed",
        )

    def invalidate(self):
        wall = self.wall
        wall.search_epoch.add_(1)
        wall.search_row_epoch.fill_(-1)
        wall.refresh_reused.zero_()

    def accumulate(self, query_increment, wall_increment=0):
        wall = self.wall
        wall.search_path_invalid.logical_or_(
            ~torch.isfinite(query_increment) | (query_increment < 0)
        )
        wall.path_bound.add_(query_increment)
        wall.search_query_path.add_(query_increment)
        if isinstance(wall_increment, torch.Tensor) or wall_increment != 0:
            if isinstance(wall_increment, torch.Tensor):
                wall.search_path_invalid.logical_or_(
                    ~torch.isfinite(wall_increment) | (wall_increment < 0)
                )
            elif not np.isfinite(wall_increment) or wall_increment < 0:
                wall.search_path_invalid.fill_(True)
            wall.path_bound.add_(wall_increment)
            wall.search_wall_path.add_(wall_increment)

    def coverage(self):
        wall = self.wall
        original = (wall.margin > 2 * wall.path_bound) | wall._inactive()
        growth = 1 + 8 * np.sqrt(3) * torch.finfo(wall.dtype).eps
        distance = 2 * growth * wall.path_bound
        reused = (wall.margin > distance) & (wall.refresh_tie_margin > distance)
        valid = wall.search_row_epoch == wall.search_epoch
        mask_same = (wall.search_mask == wall.active_nodes).all()
        return (
            torch.where(wall.refresh_reused, reused, original) & valid & ~wall.search_path_invalid
        ).all() & mask_same

    def validate_state(self, staged):
        for name in ("search_inside", "search_mask", "refresh_reused", "search_path_invalid"):
            if staged[name].dtype != torch.bool:
                raise ValueError("Selective mask state must be boolean")
        for name in ("search_epoch", "search_row_epoch", "refresh_statistics"):
            if staged[name].dtype != torch.int64:
                raise ValueError("Selective epoch/statistics must be integer")
        for name in (
            "search_distance",
            "search_roundoff",
            "search_query_path",
            "search_wall_path",
            "search_anchor",
        ):
            if not bool(torch.isfinite(staged[name]).all()):
                raise ValueError("Nonfinite selective history")
        for name in (
            "search_distance",
            "search_margin",
            "search_roundoff",
            "search_query_path",
            "search_wall_path",
            "refresh_tie_margin",
        ):
            if bool(torch.isnan(staged[name]).any() | (staged[name] < 0).any()):
                raise ValueError("Invalid selective coverage history")
        if bool((staged["search_epoch"] < 0).any() | (staged["refresh_statistics"] < 0).any()):
            raise ValueError("Invalid selective epoch/statistics")
        if bool(staged["search_path_invalid"].any()):
            raise ValueError("Unproved selective path cannot be restored")
        if not self.wall.all_faces and bool(torch.isinf(staged["search_margin"]).any()):
            raise ValueError("Unmasked selective margin must be finite")
        if bool((staged["refresh_reused"] & ~staged["search_mask"][None]).any()):
            raise ValueError("Ledger reuse is not enabled")
        if bool(
            (staged["search_row_epoch"] > staged["search_epoch"]).any()
            | (staged["search_row_epoch"] < -1).any()
        ):
            raise ValueError("Invalid selective cache epoch")

    def update(self, x):
        wall = self.wall
        wall._execution.refresh()  # Original exact immutable-geometry/zero-velocity guard.
        if bool(wall.search_path_invalid.any()):
            from cardioforger.components.shell_wall_contact import NativeWallCoverageError

            raise NativeWallCoverageError("Selective WORLD path is not a nonnegative finite bound")
        query = x.detach().to(torch.float64).contiguous()
        if query.shape != (*wall.path_bound.shape, 3) or query.device != wall.positions.device:
            raise ValueError("Selective query shape/device changed")
        if not bool(torch.isfinite(query).all()):
            raise FloatingPointError("Nonfinite selective query")
        changed = (wall.search_mask != wall.active_nodes).any()
        wall.search_epoch.add_(changed.to(torch.int64))
        wall.search_mask.copy_(wall.active_nodes)
        roundoff = (
            8
            * np.sqrt(3)
            * torch.finfo(wall.dtype).eps
            * torch.maximum(query.abs().max(), wall.positions.abs().max())
        )
        margin = remaining_margin(
            wall.search_margin,
            wall.search_query_path,
            wall.search_wall_path,
            wall.search_roundoff,
            roundoff,
            path_growth=1 + 8 * np.sqrt(3) * torch.finfo(wall.dtype).eps,
        )
        observed = (query - wall.search_anchor).norm(dim=-1)
        tracked = observed <= wall.search_query_path + wall.search_wall_path
        reusable = (
            (wall.search_row_epoch == wall.search_epoch)
            & tracked
            & (margin > 0)
            & wall.active_nodes[None]
            & (not wall.all_faces)
        )
        flat_ids = torch.nonzero(reusable.flatten(), as_tuple=False).flatten()
        n = wall.candidates.shape[-1]
        flat_candidates = wall.candidates.reshape(-1, n)
        nearest = torch.empty_like(wall.start_distance).flatten()
        tie = torch.full_like(nearest, float("inf"))
        tie_fallback = 0
        if flat_ids.numel():
            selected = query.reshape(-1, 3).index_select(0, flat_ids)[None]
            old_ids = flat_candidates.index_select(0, flat_ids)[None]
            distance = wall._execution.retained_candidate_distances(selected, old_ids)
            values, order = distance.topk(n, dim=-1, largest=False)
            ambiguity = ambiguity_margin(values, roundoff).flatten()
            accepted = torch.isinf(ambiguity)
            tie_fallback = (~accepted).sum()
            rejected_ids = flat_ids[~accepted]
            reusable.flatten()[rejected_ids] = False
            accepted_ids = flat_ids[accepted]
            flat_candidates[accepted_ids] = old_ids.gather(-1, order).reshape(-1, n)[accepted]
            nearest[accepted_ids] = values[..., 0].flatten()[accepted]
            tie[accepted_ids] = ambiguity[accepted]
        full_ids = torch.nonzero(~reusable.flatten(), as_tuple=False).flatten()
        if full_ids.numel():
            distance = wall._execution.candidate_distances(query, query_ids=full_ids)
            if distance is None:
                from cardioforger.valves.leaflet_wall_contact import (
                    _closest_on_triangles,
                )

                selected = query.reshape(-1, 3).index_select(0, full_ids)[None, :, None]
                chunks = []
                for triangle in wall._execution._search_triangle.split(256):
                    foot = _closest_on_triangles(selected, triangle[None, None])
                    chunks.append((selected - foot).norm(dim=-1))
                distance = torch.cat(chunks, -1)
            values, ids = distance.topk(min(n + 1, len(wall.triangles)), dim=-1, largest=False)
            flat_candidates[full_ids] = ids[..., :n].reshape(-1, n)
            raw = values[..., 0].flatten()
            nearest[full_ids] = raw
            unmasked = (
                torch.full_like(raw, float("inf"))
                if wall.all_faces
                else (values[..., -1].flatten() - raw - roundoff).clamp_min(0)
            )
            for name, value in (
                ("search_margin", unmasked),
                ("search_distance", raw),
                ("search_roundoff", roundoff.expand_as(raw)),
            ):
                getattr(wall, name).flatten()[full_ids] = value
            wall.search_anchor.reshape(-1, 3)[full_ids] = query.reshape(-1, 3)[full_ids]
            wall.search_query_path.flatten()[full_ids] = 0
            wall.search_wall_path.flatten()[full_ids] = 0
            wall.search_row_epoch.flatten()[full_ids] = wall.search_epoch
        # Older force-inactivity anchors are refreshed at precisely the original cadence.
        wall.start_distance.copy_((nearest.reshape_as(wall.start_distance) - roundoff).clamp_min(0))
        wall.start_inside.copy_(wall._pairs(x.to(wall.dtype))[0] > 0)
        wall.search_inside.flatten()[full_ids] = wall.start_inside.flatten()[full_ids]
        current_margin = torch.where(reusable, margin, wall.search_margin)
        wall.margin.copy_(current_margin.clamp_min(0))
        wall.margin.masked_fill_(~wall.active_nodes[None], float("inf"))
        wall.path_bound.zero_()
        wall.refresh_reused.copy_(reusable)
        wall.refresh_tie_margin.copy_(tie.reshape_as(wall.refresh_tie_margin))
        wall.refresh_statistics[0] = full_ids.numel()
        wall.refresh_statistics[1] = reusable.sum()
        wall.refresh_statistics[2] = (~wall.active_nodes).sum() * wall.path_bound.shape[0]
        wall.refresh_statistics[3] = tie_fallback
