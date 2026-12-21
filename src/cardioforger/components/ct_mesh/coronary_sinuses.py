"""Aortic sinus landmarks of a fitted heart and where a coronary root lies in them.

The valves stage puts the rounded aortic root (``RoundedAorticSpec``, the three cusps and sinuses)
on the ring hinge of the heart mesh: valve frame ``right_valve_templates.native_frame`` (z along the
disk normal away from the ventricle, +x towards the mitral disk), cusps rolled by
``ROUNDED_ROLL_DEG["aortic"]``, heights scaled to the orifice (``valves.semilunar_adjustment``).
This module reads the same landmarks from the heart mesh alone, before any valve exists:

* the three commissures (azimuth ``roll + 30, 150, 270`` deg of the design) and the three cusp
  nadirs midway between them, the nadir height the ring hinge there (local z), the commissure tops
  at the scaled commissure height (also the top of the sinuses);
* the sector of each cusp: the right coronary cusp is the one opposite the mitral disk (nearest to
  180 deg), the non-coronary the remaining one nearer the right atrium, the left coronary the last
  (checked on the seven hearts against the pulmonary disk, which lies at the right-left commissure,
  and the tricuspid disk, which lies at the right-non-coronary commissure);
* ``locate``: for any point, its sector, azimuth from the sector center (the nadir azimuth) and from
  the nearest commissure, and height above that nadir as a fraction of the rise from the nadir to
  the commissure top.

The names follow the heart's landmarks, not the order of the valve template
(``LEAFLET_NAMES['aortic']`` = left, right, non-coronary at 90, 210, 330 deg before the roll).
On the fitted hearts and the case 250 mesh the cusp at 70 deg faces the right atrium and the atrial
septum (non-coronary) and the cusp at 310 deg lies between the mitral and the pulmonary disk (left),
the reverse of the template's names for those two (the right cusp, opposite the mitral disk,
agrees). The three cusps of the rounded root are equal, so the names affect records only; this
module is the one definition of sector, azimuth and height fraction that the generator and the QA
report use.

``lumen_point`` gives, for the left and the right tree, the point on the aortic lumen at the sector
center and a declared relative height (``ROOT_HEIGHT_FRACTION``) that ``coronary_atlas.generate``
takes as the prior of the ostium of the tree (generator ``sinus-roots-v2``).
"""

from __future__ import annotations

import math

import numpy as np

from cardioforger.valves import right_valve_templates as templates

# Height of a coronary ostium above the cusp nadir as a fraction of the rise from the nadir to the
# commissure top: CT series put the ostia at about 60 to 75 % of the sinus height, below the
# sinotubular junction (which is the commissure top here). A sinus whose wall is not exposed at that
# height in the heart mesh (the right one, covered by right ventricular muscle up to 1.1-1.5 of its
# height on all eight hearts) takes the lowest exposed wall instead (``coronary_atlas.generate``).
ROOT_HEIGHT_FRACTION = {"left": 0.65, "right": 0.65}


def _wrap(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def _case(mesh):
    parameters = np.zeros((len(mesh["cells"]), 12))
    parameters[:, 10] = mesh["labels"]
    return {
        "initial_position": np.asarray(mesh["nodes"], float),
        "cells": mesh["cells"],
        "parameters": parameters,
        "triangles": mesh["triangles"],
        "surface_ids": mesh["surface_ids"],
        "ring_sets": {},
    }


class SinusFrame:
    """The aortic root landmarks of a heart mesh in its valve frame (lengths in mm)."""

    def __init__(self, mesh, roll_deg=None):
        from . import valves

        case = _case(mesh)
        self.centre, self.basis = templates.native_frame(case, "aortic")
        roll = math.radians(templates.ROUNDED_ROLL_DEG["aortic"] if roll_deg is None else roll_deg)
        self.roll_deg = math.degrees(roll)
        self.commissures = roll + np.pi / 6 + 2 * np.pi / 3 * np.arange(3)
        self.nadirs = self.commissures + np.pi / 3
        report = templates.ring_hinge(case, "aortic", self.nadirs)
        self.nadir_z = np.asarray(report["local_m"], float)[:, 2] * 1e3
        area_mm2 = report["report"]["disk_planar_area_mm2"]
        diameter = 2 * float(np.sqrt(area_mm2 / np.pi))
        spec = valves.semilunar_adjustment("aortic", diameter)["spec"]
        self.top_z = float(spec["commissure_height_m"]) * 1e3
        self.annulus_radius_mm = diameter / 2
        self.names = self._names(mesh)

    def _names(self, mesh):
        """Cusp index -> side name: right = opposite the mitral disk, non-coronary = of the other
        two the nearer the right atrium (surface 132), left the last."""
        right = int(np.argmin(np.abs(_wrap(self.nadirs - np.pi))))
        atrium = np.asarray(mesh["nodes"], float)[
            np.unique(mesh["triangles"][mesh["surface_ids"] == 132])
        ].mean(0)
        a = (atrium - self.centre) @ self.basis
        others = [k for k in range(3) if k != right]
        distance = [
            np.linalg.norm(
                np.array([np.cos(self.nadirs[k]), np.sin(self.nadirs[k])]) * 1e-3 - a[:2]
            )
            for k in others
        ]
        non = others[int(np.argmin(distance))]
        names = {right: "right", non: "non-coronary"}
        names[next(k for k in others if k != non)] = "left"
        return names

    def sector_index(self, side):
        return next(k for k, name in self.names.items() if name == side)

    def local(self, points_mm):
        """Valve-frame coordinates (azimuth rad, height mm, plan radius mm) of points in mm."""
        q = (np.atleast_2d(points_mm) * 1e-3 - self.centre) @ self.basis * 1e3
        return np.arctan2(q[:, 1], q[:, 0]), q[:, 2], np.hypot(q[:, 0], q[:, 1])

    def locate_many(self, points_mm):
        """``locate`` for an (n, 3) array: dict of arrays (``sector`` is the cusp index)."""
        phi, z, radius = self.local(points_mm)
        k = np.argmin(np.abs(_wrap(phi[:, None] - self.nadirs[None])), axis=1)
        rise = self.top_z - self.nadir_z[k]
        return {
            "cusp": k,
            "azimuth_from_centre_deg": np.degrees(_wrap(phi - self.nadirs[k])),
            "azimuth_from_commissure_deg": np.degrees(
                np.min(np.abs(_wrap(phi[:, None] - self.commissures[None])), axis=1)
            ),
            "height_above_nadir_mm": z - self.nadir_z[k],
            "height_fraction": (z - self.nadir_z[k]) / rise,
            "height_above_commissure_top_mm": z - self.top_z,
            "plan_radius_mm": radius,
        }

    def locate(self, point_mm):
        """Where a point lies in the sinuses: sector name, azimuth from the sector center and from
        the nearest commissure (deg), height above the cusp nadir (mm) and as a fraction of the
        rise to the commissure top."""
        many = self.locate_many(np.asarray(point_mm, float)[None])
        row = {key: float(value[0]) for key, value in many.items() if key != "cusp"}
        return {"sector": self.names[int(many["cusp"][0])], **row}

    def in_window(self, points_mm, side, azimuth_deg, heights):
        """Mask of the points in the sector of ``side`` within ``azimuth_deg`` of its center
        and at a height fraction within ``heights`` (low, high)."""
        where = self.locate_many(points_mm)
        return (
            (where["cusp"] == self.sector_index(side))
            & (np.abs(where["azimuth_from_centre_deg"]) <= azimuth_deg)
            & (where["height_fraction"] >= heights[0])
            & (where["height_fraction"] <= heights[1])
        )

    def lumen_point(self, side, aorta, fraction=None, offset_deg=0.0):
        """The aortic lumen surface point (mm) in the sector center of ``side`` at the relative
        height ``fraction``: the first hit of the ray from the valve axis at that height outward
        along the sector azimuth on ``aorta`` (a ``pyvista`` surface of the lumen)."""
        k = self.sector_index(side)
        fraction = ROOT_HEIGHT_FRACTION[side] if fraction is None else fraction
        phi = self.nadirs[k] + math.radians(offset_deg)
        z = (self.nadir_z[k] + fraction * (self.top_z - self.nadir_z[k])) * 1e-3
        outward = np.array([np.cos(phi), np.sin(phi), 0.0])
        axis_point = self.centre + self.basis @ np.array([0.0, 0.0, z])
        far = axis_point + self.basis @ (outward * 0.08)
        hits, _ = aorta.ray_trace(axis_point * 1e3, far * 1e3)
        if not len(hits):
            raise ValueError(f"The sector of the {side} coronary has no aortic lumen wall")
        return hits[0]

    def lowest_exposed(self, centroids_mm, side, azimuth_deg):
        """Lowest height fraction of the exposed aortic wall (centroids of its outer faces) inside
        the sector of ``side`` within ``azimuth_deg`` of its center; None when there is none."""
        where = self.locate_many(centroids_mm)
        mask = (
            (where["cusp"] == self.sector_index(side))
            & (np.abs(where["azimuth_from_centre_deg"]) <= azimuth_deg)
            & (where["plan_radius_mm"] < 3 * self.annulus_radius_mm)
            & (where["height_fraction"] > -0.3)
            & (where["height_fraction"] < 2.6)
        )
        return float(where["height_fraction"][mask].min()) if mask.any() else None

    def target(self, side, fraction=None, offset_deg=0.0):
        """The point (mm, world frame) at the center of the sector of ``side`` at the relative
        height ``fraction`` of the sinus, on the plan radius of the annulus."""
        k = self.sector_index(side)
        fraction = ROOT_HEIGHT_FRACTION[side] if fraction is None else fraction
        phi = self.nadirs[k] + math.radians(offset_deg)
        z = self.nadir_z[k] + fraction * (self.top_z - self.nadir_z[k])
        local = np.array([np.cos(phi), np.sin(phi), 0.0]) * self.annulus_radius_mm
        local[2] = z
        return (self.centre + (self.basis @ (local * 1e-3))) * 1e3

    def record(self):
        return {
            "roll_deg": self.roll_deg,
            "commissure_azimuth_deg": np.degrees(_wrap(self.commissures)).tolist(),
            "cusp_azimuth_deg": np.degrees(_wrap(self.nadirs)).tolist(),
            "cusps": [self.names[k] for k in range(3)],
            "nadir_height_mm": self.nadir_z.tolist(),
            "commissure_top_height_mm": self.top_z,
            "annulus_radius_mm": self.annulus_radius_mm,
        }
