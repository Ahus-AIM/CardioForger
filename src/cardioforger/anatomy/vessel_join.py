"""The join of the simulated stubs to the CT vessels, as the fit sees it.

Decision (measurements on the real case): vessels are not deformed onto the
stubs. Each CT vessel keeps its reference geometry (graph plus bodies, ``vessel_layer``), is cut at
a point of its centerline and joined to the stub rim by a constructed bridge vessel
(``vessel_bridge``, another package). Until the bridge module lands every port is reported as
``bridge pending`` and the heart end of the CT vessel stays as it is in the reference state; open
joins are never counted as passing.

This module holds the two things the fit needs from the join and that the bridge module will
replace or extend:

* ``CentrelineMatch``: the port term of the ``ct_mr`` pose objective. Per port the nearest point of
  the CT centerline to the stub rim (the match point), the lateral offset of the rim from the
  centerline there and the angle between the stub axis and the centerline tangent. The valve-level
  distance of the former objective is not used: the stub rim is the end of a stub that already
  contains the root, the CT vessel starts at the valve.
* ``pending_join``: the vessel layer state of one position and the per-port join record.
"""

from __future__ import annotations

import numpy as np
import torch

MATCH_REACH_MM = 80.0


def centreline(graph, port, reach_mm=MATCH_REACH_MM):
    """Nodes of the port's vessel from the port outward (arclength order), up to ``reach_mm``."""
    arc = graph.arclength_from(port.node)
    own = graph.vessel == graph.vessel[port.node]
    nodes = np.nonzero(own & np.isfinite(arc) & (arc <= reach_mm))[0]
    nodes = nodes[np.argsort(arc[nodes])]
    return nodes, arc[nodes]


class CentrelineMatch:
    """Match points of stub rims on the CT centerlines of ``graph`` (a swappable port term)."""

    def __init__(self, graph, names, device, reach_mm=MATCH_REACH_MM):
        self.names = list(names)
        self.device = torch.device(device)
        k = 0
        lines = []
        for name in self.names:
            nodes, arc = centreline(graph, graph.port(name), reach_mm)
            lines.append((graph.position_mm[nodes].astype(np.float64), arc))
            k = max(k, len(nodes))
        self.polylines = lines
        points = np.zeros((len(lines), k, 3))
        valid = np.zeros((len(lines), k - 1), bool)
        for i, (p, _) in enumerate(lines):
            points[i, : len(p)] = p
            points[i, len(p) :] = p[-1]
            valid[i, : len(p) - 1] = True
        kw = {"dtype": torch.float64, "device": self.device}
        self.a = torch.as_tensor(points[:, :-1], **kw)
        self.b = torch.as_tensor(points[:, 1:], **kw)
        self.valid = torch.as_tensor(valid, device=self.device)
        edge = self.b - self.a
        self.length2 = (edge**2).sum(-1).clamp_min(1e-12)
        self.tangent = edge / self.length2.sqrt()[..., None]
        arc = np.zeros((len(lines), k))
        for i, (_, a) in enumerate(lines):
            arc[i, : len(a)] = a
            arc[i, len(a) :] = a[-1]
        self.arc = torch.as_tensor(arc, **kw)

    def __call__(self, centre, axis):
        """Per port: (lateral offset mm, tangent at the match point, match record).

        ``centre`` and ``axis`` [P,3] are the stub rim centers and outward axes in the CT frame."""
        c = centre[:, None, :]
        u = (((c - self.a) * (self.b - self.a)).sum(-1) / self.length2).clamp(0.0, 1.0)
        q = self.a + u[..., None] * (self.b - self.a)
        d2 = ((c - q) ** 2).sum(-1).masked_fill(~self.valid, float("inf"))
        j = d2.argmin(1)
        row = torch.arange(len(j), device=self.device)
        m, t = q[row, j], self.tangent[row, j]
        rel = centre - m
        lateral = (rel - (rel * t).sum(-1, keepdim=True) * t).norm(dim=-1)
        record = {
            "match_point_mm": m,
            "distance_to_centreline_mm": rel.norm(dim=-1),
            "arclength_mm": self.arc[row, j]
            + u[row, j] * (self.arc[row, j + 1] - self.arc[row, j]),
            "at_vessel_start": (j == 0) & (u[row, j] <= 0.0),
        }
        return lateral, t, record


def pending_join(layer, ports, rims):
    """(layer state, join record) of one position until the bridge module provides the join.

    The CT vessels stay in their reference state (``layer.rest_state``); the record names every
    attached-or-missing port and marks it ``bridge pending``."""
    graph_ports = {p.name for p in layer.graph.ports}
    record = {}
    for name in ports:
        has_vessel = name in graph_ports
        record[name] = {
            "status": "bridge pending" if has_vessel else "no chest vessel for this stub",
            "stub_rim_centre_mm": [float(x) for x in rims[name]["centre_mm"]],
            "stub_radius_mm": float(rims[name]["radius_mm"]),
            "passing": False,
        }
    return layer.rest_state, record
