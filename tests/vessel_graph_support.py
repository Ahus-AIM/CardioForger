"""Synthetic vessel graphs with known geometry for the vessel-graph tests and scripts."""

import numpy as np

from cardioforger.anatomy.vessel_graph import Port, Vessel, VesselGraph


class GraphBuilder:
    """Collect vessels as polylines; a vessel may start at a node of an earlier one."""

    def __init__(self):
        self.pos, self.radius, self.wall, self.parent, self.vessel, self.vessels = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        self.ports = []

    def add(self, name, system, points, radius, wall, attach=None, parent_vessel=None):
        """Append ``points`` [K,3]; radius and wall scalars or [K]. Returns the node indices."""
        points = np.asarray(points, float)
        k = len(points)
        radius = np.broadcast_to(np.asarray(radius, float), (k,))
        wall = np.broadcast_to(np.asarray(wall, float), (k,))
        v = len(self.vessels)
        self.vessels.append(Vessel(name, system, parent_vessel))
        first = len(self.pos)
        for i in range(k):
            self.pos.append(points[i])
            self.radius.append(radius[i])
            self.wall.append(wall[i])
            self.parent.append((attach if attach is not None else -1) if i == 0 else first + i - 1)
            self.vessel.append(v)
        return np.arange(first, first + k)

    def port(self, name, node, axis, radius, anchor):
        axis = np.asarray(axis, float)
        self.ports.append(Port(name, int(node), tuple(axis / np.linalg.norm(axis)), radius, anchor))

    def build(self):
        n = len(self.pos)
        return VesselGraph(
            np.array(self.pos),
            np.array(self.radius),
            np.array(self.wall),
            np.array(self.parent),
            np.array(self.vessel),
            np.full(n, 2, np.uint8),
            self.vessels,
            self.ports,
        )


def line(a, b, step=1.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
    return a + (b - a) * np.linspace(0, 1, k + 1)[:, None]


def cylinder(length=40.0, radius=3.0, wall=1.0, system="aorta", step=1.0):
    b = GraphBuilder()
    b.add("v", system, line([0, 0, 0], [0, 0, length], step), radius, wall)
    return b.build()


def cone(length=40.0, r0=4.0, r1=2.0, wall=1.0, step=1.0):
    b = GraphBuilder()
    pts = line([0, 0, 0], [0, 0, length], step)
    b.add("v", "aorta", pts, np.linspace(r0, r1, len(pts)), wall)
    return b.build()


def torus_arc(major=20.0, radius=3.0, wall=1.0, sweep=np.pi, step=1.0):
    """Arc of the circle of radius ``major`` in the xy plane around the origin."""
    k = int(np.ceil(major * sweep / step))
    t = np.linspace(0, sweep, k + 1)
    b = GraphBuilder()
    b.add("arc", "aorta", np.stack([major * np.cos(t), major * np.sin(t), 0 * t], 1), radius, wall)
    return b.build()


def y_bifurcation(r_trunk=4.0, r_a=3.0, r_b=2.0, wall=1.0, step=0.5, system="pulmonary_artery"):
    """Trunk along +z to the origin of the split, then two branches at +-30 degrees in xz."""
    b = GraphBuilder()
    trunk = b.add("trunk", system, line([0, 0, -20], [0, 0, 0], step), r_trunk, wall)
    ang = np.deg2rad(30)
    da, db = np.array([np.sin(ang), 0, np.cos(ang)]), np.array([-np.sin(ang), 0, np.cos(ang)])
    b.add(
        "a",
        system,
        line(da * step, da * 20, step),
        r_a,
        wall,
        attach=trunk[-1],
        parent_vessel="trunk",
    )
    b.add(
        "b",
        system,
        line(db * step, db * 20, step),
        r_b,
        wall,
        attach=trunk[-1],
        parent_vessel="trunk",
    )
    return b.build()
