"""Rigid cardiac positioning and soft-tissue transport around a fixed skeleton.

The native heart is transformed analytically as a rigid object. Surrounding
material uses a blended rigid-body velocity; bones and declared chest-wall
anchors have zero velocity. No class is replaced to clear an acoustic window.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from cardioforger.core.hashing import file_sha256


def smooth(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 - 15 * x + 6 * x * x)


@dataclass
class RigidPose:
    pivot_mm: np.ndarray
    translation_mm: np.ndarray
    rotation_vector_rad: np.ndarray

    def forward(self, points, time=1.0):
        matrix = Rotation.from_rotvec(time * self.rotation_vector_rad).as_matrix()
        return (
            (np.asarray(points) - self.pivot_mm) @ matrix.T
            + self.pivot_mm
            + time * self.translation_mm
        )

    def inverse(self, points, time=1.0):
        matrix = Rotation.from_rotvec(time * self.rotation_vector_rad).as_matrix()
        return (
            np.asarray(points) - self.pivot_mm - time * self.translation_mm
        ) @ matrix + self.pivot_mm

    def velocity(self, points, time):
        return self.translation_mm + np.cross(
            self.rotation_vector_rad,
            np.asarray(points) - self.pivot_mm - time * self.translation_mm,
        )

    def metadata(self):
        return {
            "pivot_mm": self.pivot_mm.tolist(),
            "translation_mm": self.translation_mm.tolist(),
            "rotation_vector_rad": self.rotation_vector_rad.tolist(),
            "rotation_matrix": Rotation.from_rotvec(self.rotation_vector_rad).as_matrix().tolist(),
            "rotation_degrees": float(np.rad2deg(np.linalg.norm(self.rotation_vector_rad))),
            "translation_length_mm": float(np.linalg.norm(self.translation_mm)),
        }


@dataclass
class SoftTissueFlow:
    rigid: RigidPose
    origin_mm: np.ndarray
    spacing_mm: float
    heart_distance_mm: np.ndarray
    fixed_distance_mm: np.ndarray
    steps: int = 64
    support_mm: float = 80.0

    def sample(self, field, points, *, outside=0.0):
        shape = np.asarray(points).shape
        return map_coordinates(
            field,
            ((np.asarray(points).reshape(-1, 3) - self.origin_mm) / self.spacing_mm).T,
            order=1,
            mode="constant",
            cval=outside,
            prefilter=False,
        ).reshape(shape[:-1])

    def velocity(self, points, time):
        h = self.sample(
            self.heart_distance_mm, self.rigid.inverse(points, time), outside=self.support_mm * 2
        )
        b = self.sample(self.fixed_distance_mm, points)
        ratio = np.divide(b, b + h, out=np.zeros_like(b), where=b + h > 0)
        w = smooth(ratio) * (1 - smooth(h / self.support_mm))
        return w[..., None] * self.rigid.velocity(points, time)

    def flow(self, points, reverse=False):
        result = np.asarray(points, float).copy()
        dt = (-1 if reverse else 1) / self.steps
        for i in range(self.steps):
            time = 1 + i * dt if reverse else i * dt
            mid = result + self.velocity(result, time) * dt / 2
            result += self.velocity(mid, time + dt / 2) * dt
        return result

    def forward(self, points):
        return self.flow(points)

    def inverse(self, points):
        return self.flow(points, True)

    def metadata(self):
        return {
            "format": "fixed-skeleton-rigid-heart-v1",
            "flow_policy_sha256": file_sha256(Path(__file__)),
            "rigid": self.rigid.metadata(),
            "grid": {
                "origin_mm": self.origin_mm.tolist(),
                "spacing_mm": self.spacing_mm,
                "shape": list(self.heart_distance_mm.shape),
            },
            "integration_steps": self.steps,
            "support_mm": self.support_mm,
            "lung_replacement": False,
            "scope": "Analytic rigid cardiac geometry; smooth surrounding soft-tissue transport. "
            "Fixed skeleton and chest-wall anchor voxels. Not a contact-force model.",
        }
