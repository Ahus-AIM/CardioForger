"""Device-only cavity geometry and Karlsruhe triangle contact (GPL-3.0).

Ported from CBElementSurfaceT3 and CBContactHandling at the recorded upstream
commit. Contact forces are residual contributions with the upstream sign.
Correspondences remain fixed during a Newton linearization.
"""

from pathlib import Path

import numpy as np
import torch

CAVITY_ORDER = (131, 132, 130, 133)  # LV, RA, RV, LA: circulation model state order


def cavity_volumes(nodes, surfaces, order=CAVITY_ORDER, reference=None):
    """Signed m³; preserve source orientation and include all closure triangles."""
    origin = nodes.new_zeros(3) if reference is None else reference
    values = []
    for label in order:
        x = nodes[surfaces[label]]
        cross = torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        values.append(((x[:, 0] - origin) * cross).sum() / 6)
    return torch.stack(values)


def pressure_force(nodes, surfaces, pressures, fixed=None):
    """Upstream follower-pressure residual: -p times oriented area / 3 per node."""
    force = torch.zeros_like(nodes)
    for label, pressure in pressures.items():
        tri = surfaces[label]
        x = nodes[tri]
        f = -pressure * torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) / 6
        force.index_add_(0, tri.reshape(-1), f[:, None].expand(-1, 3, -1).reshape(-1, 3))
    return force if fixed is None else force.masked_fill(fixed, 0)


def pressure_jvp(nodes, direction, surfaces, pressures, fixed=None):
    force = torch.zeros_like(nodes)
    if fixed is not None:
        direction = direction.masked_fill(fixed, 0)
    for label, pressure in pressures.items():
        tri = surfaces[label]
        x, v = nodes[tri], direction[tri]
        f = (
            -pressure
            / 6
            * (
                torch.linalg.cross(v[:, 1] - v[:, 0], x[:, 2] - x[:, 0])
                + torch.linalg.cross(x[:, 1] - x[:, 0], v[:, 2] - v[:, 0])
            )
        )
        force.index_add_(0, tri.reshape(-1), f[:, None].expand(-1, 3, -1).reshape(-1, 3))
    return force if fixed is None else force.masked_fill(fixed, 0)


def _geometry(x):
    cross = torch.linalg.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    twice_area = torch.linalg.vector_norm(cross, dim=-1)
    return cross / twice_area[:, None], twice_area / 2


def _contact_pair_force(coords, shape, active, alpha, transition, scaling, force_mode="upstream"):
    """Six local nodal residuals, shared by global force and the CPU Jacobian oracle."""
    mx, sx = coords[:, :3], coords[:, 3:]
    mn, ma = _geometry(mx)
    sn, sa = _geometry(sx)
    gp = (mx * shape[..., None]).sum(1)
    dist = ((gp - sx[:, 0]) * sn).sum(1).abs()
    other_dist = ((gp + dist[:, None] * mn - sx[:, 0]) * sn).sum(1).abs()
    mn = torch.where((other_dist > dist)[:, None], -mn, mn)
    t = ((sx[:, 0] - gp) * sn).sum(1) / (mn * sn).sum(1)
    ip = gp + t[:, None] * mn
    d = torch.linalg.vector_norm(ip - gp, dim=-1)
    magnitude = torch.where(d < transition, d.square() / (2 * transition), d - transition / 2)
    contact = -ma[:, None] / 3 * mn * magnitude[:, None] * alpha * scaling
    contact = contact.masked_fill(~active[:, None], 0)
    # Preserve Triangle::GetFoot's plus sign, including its rounding behavior.
    foot = ip + ((ip - sx[:, 0]) * sn).sum(1)[:, None] * sn
    weights = []
    for a, b in ((1, 2), (2, 0), (0, 1)):
        cross = torch.linalg.cross(sx[:, a] - foot, sx[:, b] - foot)
        subarea = (
            (cross * sn).sum(-1)
            if force_mode == "balanced"
            else torch.linalg.vector_norm(cross, dim=-1)
        )
        weights.append(subarea / (2 * sa))
    sw = torch.stack(weights, 1)
    return torch.cat((contact[:, None] * shape[..., None], -contact[:, None] * sw[..., None]), 1)


def contact_master_surface(case):
    """Master triangles (surface 160) of the pad contact, without the faces a declared vessel
    opening's mouth zone names (``case.json`` ``contact_master_exclusion``; a vessel occupies
    the mouth, so no pad pair forms there). Every named face must exist: a stale record raises."""
    master = case.surfaces[160]
    exclusion = case.metadata.get("contact_master_exclusion")
    if not exclusion or not exclusion.get("triangles"):
        return master
    named = torch.as_tensor(exclusion["triangles"], dtype=master.dtype, device=master.device)
    base = int(max(int(master.max()), int(named.max())) + 1)

    def key(triangles):
        t = triangles.sort(dim=1).values
        return (t[:, 0] * base + t[:, 1]) * base + t[:, 2]

    excluded = torch.isin(key(master), key(named))
    if int(excluded.sum()) != len(named):
        raise ValueError(
            f"contact_master_exclusion names {len(named)} faces; "
            f"{int(excluded.sum())} are on the master surface"
        )
    return master[~excluded]


class ContactBoundary:
    """Actual case's unidirectional two-sided penalty contact on CUDA or CPU.

    Initial correspondence search follows upstream's first accepted source-order
    slave. On later refreshes, retain valid old matches; failed old matches use a
    complete source-order search rather than upstream's neighbor-ring ordering.
    That tie preference is the only intentional search departure. The force law
    and its differentiated JVP include both moving surfaces and follower normals.
    Initialization ramping is controlled explicitly through ``alpha`` by caller.
    ``force_mode="upstream"`` retains the CPU reference force law. ``"balanced"``
    uses signed barycentric slave weights to preserve pairwise force and torque
    balance before constrained reactions are removed. The unchanged search can
    tolerate exterior projections: these intentionally have negative extrapolation
    weights. Absolute-weight normalization would balance forces but lose moments.
    ``minimum_cosine`` refuses a match whose surfaces are nearly perpendicular: there the
    gap along the master normal is near-singular, and a tiny motion jumps it by millimetres.
    """

    def __init__(
        self,
        nodes,
        master,
        slave,
        fixed=None,
        alpha=1e7,
        transition_distance=1e-4,
        max_distance=8e-3,
        scaling=1.0,
        force_mode="upstream",
        minimum_cosine=0.0,
    ):
        if force_mode not in ("upstream", "balanced"):
            raise ValueError("force_mode must be 'upstream' or 'balanced'")
        if not 0 <= minimum_cosine < 1:
            raise ValueError("minimum_cosine must be in [0, 1)")
        self.force_mode = force_mode
        self.minimum_cosine = float(minimum_cosine)
        self.penalty_profile = None
        self.fixed = fixed
        master = master.to(dtype=torch.int64).contiguous()
        slave = slave.to(dtype=torch.int64).contiguous()
        if nodes.is_cuda and nodes.dtype != torch.float64:
            raise ValueError("CUDA contact requires float64 nodal coordinates")
        if fixed is not None:
            master = master[~fixed[master].any(dim=(1, 2))]
        self.master, self.slave = master, slave
        self.alpha, self.transition_distance = alpha, transition_distance
        self.max_distance, self.scaling = max_distance, scaling
        self.shape = nodes.new_full((3, 3), 1 / 6)
        self.shape.diagonal().fill_(2 / 3)
        self.matches = torch.full((len(master), 3), -1, dtype=torch.int64, device=nodes.device)
        self.pair_master = master[:, None].expand(-1, 3, -1).reshape(-1, 3).contiguous()
        self.pair_shape = self.shape[None].expand(len(master), -1, -1).reshape(-1, 3)
        self._search_kernel = None
        if nodes.is_cuda:
            import cupy

            self._cupy = cupy
            self._search_kernel = self._make_cuda_search(nodes)
        self.update(nodes)

    def _make_cuda_search(self, nodes):
        return self._cupy.RawKernel(
            Path(__file__).with_name("boundary_search.cu").read_text(),
            "search_contact",
            options=("--std=c++17", "--fmad=false"),
        )

    def _update_cuda(self, nodes, count):
        cp = self._cupy
        self._search_kernel(
            ((count + 127) // 128,),
            (128,),
            (
                np.int32(count),
                np.int32(len(self.slave)),
                cp.from_dlpack(nodes.contiguous()),
                cp.from_dlpack(self.master),
                cp.from_dlpack(self.slave),
                cp.from_dlpack(self.matches),
                np.float64(self.max_distance),
                np.float64(self.minimum_cosine),
            ),
        )

    def _valid(self, p, normal, triangle):
        # Broadcast leading query and slave dimensions; upstream's IsPointWithinTriangle
        # compares twice-area sums in m² with an absolute 1e-6 threshold.
        a, b, c = triangle.unbind(-2)
        sn = torch.linalg.cross(b - a, c - a)
        sn = sn / torch.linalg.vector_norm(sn, dim=-1, keepdim=True)
        denominator = (normal * sn).sum(-1)
        distance = ((a - p) * sn).sum(-1) / denominator
        ip = p + distance[..., None] * normal
        areas = (
            torch.linalg.vector_norm(torch.linalg.cross(a - ip, b - ip), dim=-1)
            + torch.linalg.vector_norm(torch.linalg.cross(b - ip, c - ip), dim=-1)
            + torch.linalg.vector_norm(torch.linalg.cross(a - ip, c - ip), dim=-1)
        )
        twice_area = torch.linalg.vector_norm(torch.linalg.cross(b - a, c - a), dim=-1)
        return (
            ((areas - twice_area).abs() < 1e-6)
            & (distance.abs() <= self.max_distance)
            & (denominator > self.minimum_cosine)
        )

    @torch.no_grad()
    def update(self, nodes, query_chunk=128, slave_chunk=1024):
        """Fixed-shape refresh; CUDA checks old matches before searching alternatives.

        There is no dynamic compaction, host scalar access or device-to-host
        transfer. The CPU tiled implementation remains an independent oracle.
        """
        if self._search_kernel is not None:
            cp = self._cupy
            count = self.matches.numel()
            if count:
                with (
                    torch.cuda.device(nodes.device),
                    cp.cuda.Device(nodes.device.index),
                    cp.cuda.ExternalStream(torch.cuda.current_stream(nodes.device).cuda_stream),
                ):
                    self._update_cuda(nodes, count)
        elif len(self.slave):
            self._update_cpu(nodes, query_chunk, slave_chunk)
        else:
            self.matches.fill_(-1)
        self.pair_active = self.matches.reshape(-1) >= 0
        # An inactive slot uses its own master triangle as a finite dummy. Its
        # zero gap has a finite zero JVP; no invalid plane division reaches force.
        if len(self.slave):
            selected = self.slave[self.matches.reshape(-1).clamp_min(0)]
            self.pair_slave = torch.where(self.pair_active[:, None], selected, self.pair_master)
        else:
            self.pair_slave = self.pair_master
        self.pair_indices = torch.cat((self.pair_master, self.pair_slave), dim=1).contiguous()
        return self.matches

    def _update_cpu(self, nodes, query_chunk, slave_chunk):
        mx, sx = nodes[self.master], nodes[self.slave]
        normals, _ = _geometry(mx)
        points = torch.einsum("qi,mic->mqc", self.shape, mx).reshape(-1, 3)
        normals = normals[:, None].expand(-1, 3, -1).reshape(-1, 3)
        old = self.matches.reshape(-1)
        old_valid = self._valid(points, normals, sx[old.clamp_min(0)]) & (old >= 0)
        result = torch.where(old_valid, old, torch.full_like(old, len(sx)))
        for begin in range(0, len(points), query_chunk):
            end = min(begin + query_chunk, len(points))
            best = torch.full_like(result[begin:end], len(sx))
            for first in range(0, len(sx), slave_chunk):
                last = min(first + slave_chunk, len(sx))
                valid = self._valid(
                    points[begin:end, None], normals[begin:end, None], sx[None, first:last]
                )
                ids = torch.arange(first, last, device=nodes.device)[None].expand(end - begin, -1)
                best = torch.minimum(best, ids.masked_fill(~valid, len(sx)).amin(1))
            result[begin:end] = torch.where(old_valid[begin:end], result[begin:end], best)
        self.matches = torch.where(result < len(sx), result, -1).reshape(-1, 3)

    def force(self, nodes):
        coordinates = nodes[self.pair_indices]
        local = _contact_pair_force(
            coordinates,
            self.pair_shape,
            self.pair_active,
            self.alpha,
            self.transition_distance,
            self.scaling,
            self.force_mode,
        )
        if self.penalty_profile is not None:
            local = (
                local
                * self.penalty_profile.multipliers(coordinates, self.pair_shape)[:, None, None]
            )
        force = torch.zeros_like(nodes)
        force.index_add_(0, self.pair_indices.reshape(-1), local.reshape(-1, 3))
        return force if self.fixed is None else force.masked_fill(self.fixed, 0)

    def linearize(self, nodes):
        """Assemble the consistent local follower Jacobian once per Newton point."""
        from cardioforger.mechanics.boundary_tangent import contact_linearize

        result = contact_linearize(self, nodes)
        if self.penalty_profile is not None:
            weights = self.penalty_profile.multipliers(nodes[self.pair_indices], self.pair_shape)
            result.matrix.mul_(weights[:, None, None])
        return result

    def jvp(self, nodes, direction):
        if self.fixed is not None:
            direction = direction.masked_fill(self.fixed, 0)
        return torch.func.jvp(self.force, (nodes,), (direction,))[1]
