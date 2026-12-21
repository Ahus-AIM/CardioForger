"""Explicit material-point bindings to deforming native source wall facets.

Host preparation fixes nearest facets/feet and records material offsets. Runtime
kinematics stay on the supplied device. This supplies prescribed supports only;
there is no automatic myocardial reaction, papillary body or contact force.
"""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.imaging.scene.paint import closest_point_barycentric


def _digest(arrays, text=""):
    digest = hashlib.sha256(text.encode())
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class NativeSurfaceBindings:
    source_node_ids: np.ndarray
    weights: np.ndarray
    offset_coordinates: np.ndarray
    reference_points_m: np.ndarray
    reference_source_sha256: str
    source_node_count: int
    source_wall_sha256: str
    rationale: str

    def __post_init__(self):
        specifications = {
            "source_node_ids": (np.int64, 3),
            "weights": (np.float64, 3),
            "offset_coordinates": (np.float64, 3),
            "reference_points_m": (np.float64, 3),
        }
        count = len(np.asarray(self.reference_points_m))
        for name, (dtype, columns) in specifications.items():
            original = np.asarray(getattr(self, name))
            if name == "source_node_ids" and original.dtype.kind not in "iu":
                raise ValueError("Native binding source indices must be integers")
            value = np.array(original, dtype=dtype, copy=True)
            if value.shape != (count, columns) or not np.isfinite(value).all() or not count:
                raise ValueError("Finite nonempty matching native binding arrays required")
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        if (
            not isinstance(self.source_node_count, (int, np.integer))
            or self.source_node_count <= 0
            or self.source_node_ids.min() < 0
            or self.source_node_ids.max() >= self.source_node_count
            or (self.weights < 0).any()
            or not np.allclose(self.weights.sum(1), 1, rtol=0, atol=1e-12)
            or not isinstance(self.rationale, str)
            or not self.rationale.strip()
            or any(
                len(x) != 64 or any(c not in "0123456789abcdef" for c in x)
                for x in (self.reference_source_sha256, self.source_wall_sha256)
            )
        ):
            raise ValueError("Invalid native source identity, weights or rationale")

    @classmethod
    def from_arrays(cls, arrays):
        metadata = json.loads(str(np.asarray(arrays["metadata_json"]).item()))
        if metadata["identity"] != "native-facet-material-offset-bindings-v1":
            raise ValueError("Unknown native surface binding schema")
        result = cls(
            *(
                arrays[key]
                for key in (
                    "source_node_ids",
                    "weights",
                    "offset_coordinates",
                    "reference_points_m",
                )
            ),
            metadata["reference_source_sha256"],
            metadata["source_node_count"],
            metadata["source_wall_sha256"],
            metadata["rationale"],
        )
        if result.fingerprint != str(np.asarray(arrays["fingerprint"]).item()):
            raise ValueError("Native support binding fingerprint differs")
        return result

    @classmethod
    def prepare(
        cls,
        reference_source_nodes_m,
        source_triangles,
        points_m,
        *,
        rationale,
        support_points_m=None,
    ):
        """Bind points to exact global wall triangles; optional feet preserve root proxies.

        ``support_points_m`` selects the source feet while ``points_m`` remain the
        actual proxy positions. Offsets are explicit, including tangential parts
        when the closest foot is on a source edge/vertex. No nearest-point search
        occurs during mechanics.
        """
        source = np.asarray(reference_source_nodes_m)
        faces = np.asarray(source_triangles)
        points = np.asarray(points_m)
        feet = points if support_points_m is None else np.asarray(support_points_m)
        if (
            source.dtype != np.float64
            or source.ndim != 2
            or source.shape[1] != 3
            or points.dtype != np.float64
            or points.ndim != 2
            or points.shape[1] != 3
            or feet.shape != points.shape
            or not len(points)
            or not all(np.isfinite(x).all() for x in (source, points, feet))
            or faces.dtype.kind not in "iu"
            or faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or faces.min() < 0
            or faces.max() >= len(source)
            or not isinstance(rationale, str)
            or not rationale.strip()
        ):
            raise ValueError(
                "Finite FP64 points/source, exact global triangles and rationale required"
            )
        triangles = torch.tensor(source[faces], dtype=torch.float64)
        cross = torch.linalg.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        if bool((cross.norm(dim=1) <= 1e-16).any()):
            raise ValueError("Native support facets must have positive area")
        selected, weights = [], []
        for start in range(0, len(points), 16):
            query = torch.tensor(feet[start : start + 16, None], dtype=torch.float64)
            bary = closest_point_barycentric(
                query,
                triangles[None, :, 0],
                triangles[None, :, 1],
                triangles[None, :, 2],
                backend="torch",
            )
            nearest = (bary[..., None] * triangles[None]).sum(2)
            choice = ((nearest - query) ** 2).sum(2).argmin(1)
            selected.extend(choice.tolist())
            weights.extend(bary[torch.arange(len(choice)), choice].numpy())
        ids = np.array(faces[selected], dtype=np.int64, copy=True)
        weights = np.asarray(weights, dtype=np.float64)
        tri = source[ids]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        normal = np.cross(e1, e2)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        frame = np.stack((e1, e2, normal), axis=2)
        foot = (weights[..., None] * tri).sum(1)
        offset = np.linalg.solve(frame, (points - foot)[..., None])[..., 0]
        return cls(
            ids,
            weights.copy(),
            offset,
            points.copy(),
            _digest([source]),
            len(source),
            _digest([np.asarray(faces, dtype=np.int64)]),
            rationale,
        )

    @property
    def fingerprint(self):
        return _digest(
            [self.source_node_ids, self.weights, self.offset_coordinates, self.reference_points_m],
            json.dumps(self.metadata, sort_keys=True),
        )

    @property
    def metadata(self):
        return {
            "identity": "native-facet-material-offset-bindings-v1",
            "reference_source_sha256": self.reference_source_sha256,
            "source_node_count": self.source_node_count,
            "source_wall_sha256": self.source_wall_sha256,
            "rationale": self.rationale,
            "offset_basis": (
                "reference e1,e2,unit normal; two strain-following coefficients and normal metres"
            ),
            "limits": "Prescribed supports only; no reactions or anatomical papillary bodies",
        }

    def export_arrays(self):
        return {
            "source_node_ids": self.source_node_ids.copy(),
            "weights": self.weights.copy(),
            "offset_coordinates": self.offset_coordinates.copy(),
            "reference_points_m": self.reference_points_m.copy(),
            "metadata_json": np.array(json.dumps(self.metadata, sort_keys=True)),
            "fingerprint": np.array(self.fingerprint),
        }

    def device(self, *, device, reference_source_nodes_m):
        source = np.asarray(reference_source_nodes_m)
        if (
            len(source) != self.source_node_count
            or _digest([source]) != self.reference_source_sha256
        ):
            raise ValueError("Native binding source reference identity differs")
        return DeviceNativeSurfaceBindings(self, device=device)


class DeviceNativeSurfaceBindings:
    def __init__(self, bindings, *, device):
        self.source_node_ids = torch.tensor(bindings.source_node_ids, device=device)
        self.weights = torch.tensor(bindings.weights, dtype=torch.float64, device=device)
        self.offset_coordinates = torch.tensor(
            bindings.offset_coordinates, dtype=torch.float64, device=device
        )
        self.source_node_count = bindings.source_node_count
        self.metadata = {**bindings.metadata, "fingerprint": bindings.fingerprint}

    def kinematics(self, source_position_m, source_velocity_m_s=None):
        """Position and exact chain-rule velocity of the fixed material offset."""
        source = source_position_m
        if (
            not isinstance(source, torch.Tensor)
            or source.dtype != torch.float64
            or source.device != self.weights.device
            or source.shape != (self.source_node_count, 3)
        ):
            raise ValueError("Native support source requires matching FP64 device layout")
        triangle = source[self.source_node_ids]
        e1, e2 = triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]
        vector = torch.linalg.cross(e1, e2)
        length = vector.norm(dim=1)
        if not bool(torch.isfinite(triangle).all() & (length > 1e-16).all()):
            raise ValueError("Nonfinite or degenerate deformed native support facet")
        normal = vector / length[:, None]
        offset = self.offset_coordinates
        position = (self.weights[..., None] * triangle).sum(1)
        position = position + offset[:, :1] * e1 + offset[:, 1:2] * e2 + offset[:, 2:3] * normal
        if source_velocity_m_s is None:
            return position
        rate = source_velocity_m_s
        if (
            not isinstance(rate, torch.Tensor)
            or rate.dtype != torch.float64
            or rate.device != source.device
            or rate.shape != source.shape
        ):
            raise ValueError("Native support rates require matching FP64 device layout")
        tri_rate = rate[self.source_node_ids]
        de1, de2 = tri_rate[:, 1] - tri_rate[:, 0], tri_rate[:, 2] - tri_rate[:, 0]
        vector_rate = torch.linalg.cross(de1, e2) + torch.linalg.cross(e1, de2)
        normal_rate = (vector_rate - normal * (normal * vector_rate).sum(1)[:, None]) / length[
            :, None
        ]
        velocity = (self.weights[..., None] * tri_rate).sum(1)
        velocity = (
            velocity + offset[:, :1] * de1 + offset[:, 1:2] * de2 + offset[:, 2:3] * normal_rate
        )
        if not bool(torch.isfinite(velocity).all()):
            raise ValueError("Nonfinite native support velocity")
        return position, velocity
