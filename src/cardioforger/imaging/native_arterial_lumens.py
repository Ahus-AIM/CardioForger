"""Exact native root8 arterial blood volumes, independent of optional CT context.

Only imaging consumes these surfaces. Caps close ownership queries; they are
never acoustic interfaces. The existing flow preparation owns pocket selection.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts

ROOT_SURFACES = mesh_parts.NATIVE_ARTERIAL_SURFACES
ROOT_CHAMBERS = {"aortic": "LV", "pulmonary": "RV"}


@dataclass(frozen=True)
class NativeArterialLumen:
    name: str
    chamber: str
    triangles: torch.Tensor
    lateral_triangles: torch.Tensor
    proximal_triangles: torch.Tensor
    distal_triangles: torch.Tensor
    identity: str
    summary: dict


def build_native_arterial_lumens(surfaces, reference_positions, mesh_identity, device):
    """only: require complete native roots and exact closed oriented topology.

    Earlier mesh versions keep their own paths. A partial pulmonary trunk is refused rather than
    silently interpreted as solid-stub anatomy.
    """
    if not (set(mesh_parts.NATIVE_TRUNK_SURFACES) & surfaces.keys()):
        return {}
    required = {sid for group in ROOT_SURFACES.values() for sid in group}
    required.update(mesh_parts.NATIVE_ORIFICE_SURFACES)
    if missing := required - surfaces.keys():
        raise ValueError(
            f"Native arterial lumens need complete root8 surfaces: missing {sorted(missing)}"
        )
    if reference_positions is None or not mesh_identity:
        raise ValueError("Native arterial lumens need reference positions and source mesh identity")
    reference = np.asarray(
        reference_positions.detach().cpu()
        if torch.is_tensor(reference_positions)
        else reference_positions,
        dtype=np.float64,
    )
    from cardioforger.flow.coarse_flow_geometry import _rim
    from cardioforger.flow.connected_flow_geometry import (
        _main_lumen,
        validate_closed_genus_zero,
    )

    orifices = {}
    for sid in mesh_parts.NATIVE_ORIFICE_SURFACES:
        disk = np.asarray(surfaces[sid].detach().cpu())
        rim = _rim(disk)
        edges = np.unique(np.sort(disk[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
        if len(np.unique(disk)) - len(edges) + len(disk) != 1:
            raise ValueError("Native hollow-ring orifice must be a topological disk")
        orifices[str(sid)] = {"faces": len(disk), "rim_vertices": len(rim)}

    result = {}
    for name, sids in ROOT_SURFACES.items():
        faces = [np.asarray(surfaces[sid].detach().cpu(), dtype=np.int64) for sid in sids]
        if any(f.ndim != 2 or f.shape[1] != 3 or not len(f) for f in faces):
            raise ValueError(f"Native {name} root needs nonempty lateral/proximal/distal surfaces")
        if any(f.min() < 0 or f.max() >= len(reference) for f in faces):
            raise ValueError(f"Native {name} root has nodes outside its source mesh")
        lateral, proximal, distal = faces
        source_lateral, source_proximal = lateral, proximal
        # Exactly the existing flow-domain component policy; no coarsening or
        # geometry edits. Tiny edge-touching pockets stay outside main blood.
        lateral, keep, pockets = _main_lumen(
            lateral, np.concatenate((distal, proximal[:, ::-1])), reference
        )
        if not keep[: len(distal)].all() or not keep[len(distal) :].any():
            raise ValueError(f"Native {name} root caps do not bound one physical lumen")
        proximal = proximal[keep[len(distal) :]][:, ::-1]
        kept_lateral = {tuple(sorted(face)) for face in lateral}
        excluded = {
            "lateral_source_face_ids": [
                index
                for index, face in enumerate(source_lateral)
                if tuple(sorted(face)) not in kept_lateral
            ],
            "proximal_source_face_ids": np.flatnonzero(~keep[len(distal) :]).tolist(),
            "proximal_source_triangles": source_proximal[~keep[len(distal) :]].tolist(),
        }
        closed = np.concatenate((lateral, distal, proximal))
        topology = validate_closed_genus_zero(closed)
        corners = reference[closed]
        volume = (
            np.einsum("ni,ni->n", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6
        )
        if not np.isfinite(volume) or abs(volume) <= 1e-18:
            raise ValueError(f"Native {name} lumen has invalid signed reference volume")
        if volume < 0:
            lateral, distal, proximal, closed = [
                f[:, ::-1].copy() for f in (lateral, distal, proximal, closed)
            ]
        payload = {
            "mesh": mesh_identity,
            "name": name,
            "surface_ids": sids,
            "triangles": closed.tolist(),
            "pockets": pockets,
            "excluded_source_faces": excluded,
            "reference_vertices_sha256": hashlib.sha256(
                reference[np.unique(closed)].tobytes()
            ).hexdigest(),
        }
        identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

        def convert(value):
            return torch.as_tensor(value.copy(), dtype=torch.int64, device=device)

        result[name] = NativeArterialLumen(
            name,
            ROOT_CHAMBERS[name],
            convert(closed),
            convert(lateral),
            convert(proximal),
            convert(distal),
            identity,
            {
                "surface_ids": dict(zip(("lateral", "proximal", "distal"), sids, strict=True)),
                "topology": topology,
                "reference_volume_ml": abs(volume) * 1e6,
                "pockets_excluded": pockets,
                "excluded_source_faces": excluded,
                "source_mesh_identity": mesh_identity,
                "validated_hollow_orifice_disks": orifices,
                "reference_vertices_sha256": payload["reference_vertices_sha256"],
                "blood_owner": f"lumen:{ROOT_CHAMBERS[name]}",
                "caps": "ownership closure only; no acoustic cap interfaces",
                "scope": "native main lumen; no added anatomy or inferred flow",
            },
        )
    return result


def validate_record_case(record, case_directory):
    """Require declared source provenance and the prepared case before image preparation."""
    expected = getattr(record, "provenance", {}).get("provenance", {}).get("case_npz_sha256")
    if expected is None:
        raise ValueError("Native arterial imaging requires recorded source case identity")
    path = Path(case_directory)
    path = path / "case.npz" if path.is_dir() else path
    if not path.is_file():
        raise FileNotFoundError(path)
    # Geometry is checked directly by imaging.inputs after decoding the case.
    # The producer's case digest remains provenance, not a read-time checksum.


class NativeArterialInterfaceLayer:
    """Actual lateral blood/wall interfaces; the blood is filled by MeshParts/raster."""

    name = "native_arterial_interfaces"
    part_names = ()
    epicardial_outside_role = None
    material_policy = "lumen_first"

    def __init__(self, parts, reference_frame, device, *, role_assignment=None):
        from cardioforger.imaging.materials import (
            default_config_path,
            load_role_assignment,
        )

        self.parts, self.device = parts, device
        assignment = role_assignment or load_role_assignment(
            default_config_path("roles_karlsruhe_default.json")
        )
        # A lumen surface may include native annulus or myocardial faces. Their
        # backing owner, not the surface number, determines acoustic contrast.
        cells = parts.cells.cpu().numpy()
        corners = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
        faces = np.sort(cells[:, corners].reshape(-1, 3), axis=1)
        base = parts.node_count
        if base**3 > np.iinfo(np.int64).max:
            raise ValueError("Native arterial owner lookup exceeds safe face-key range")

        def key(triangles):
            triangles = np.sort(triangles, axis=1)
            return (triangles[:, 0] * base + triangles[:, 1]) * base + triangles[:, 2]

        keys = key(faces)
        order = np.argsort(keys)
        sorted_keys = keys[order]
        labels = np.repeat(parts.labels.cpu().numpy(), 4)[order]
        self.interface_groups, backing = [], {}
        self.invalid_backing = {}
        for name, root in parts.native_arterial_lumens.items():
            triangles = root.lateral_triangles.cpu().numpy()
            query = key(triangles)
            first = np.searchsorted(sorted_keys, query, side="left")
            end = np.searchsorted(sorted_keys, query, side="right")
            valid = end - first == 1
            if not valid.all():
                # CT/MR consume actual tetrahedral material and closed blood
                # volumes, not these acoustic interfaces. Preserve the error
                # for the acoustic consumer rather than blocking voxel scanners.
                self.invalid_backing[name] = triangles[~valid].tolist()
                triangles, first = triangles[valid], first[valid]
            owners = labels[first]
            backing[name] = {}
            for label in np.unique(owners):
                selected = owners == label
                first_role = assignment.parts[f"lumen:{root.chamber}"].role
                second_role = assignment.parts[mesh_parts.native_part_name(label)].role
                self.interface_groups.append(
                    (
                        name,
                        int(label),
                        torch.tensor(triangles[selected].copy(), device=device),
                        first_role,
                        second_role,
                    )
                )
                backing[name][str(int(label))] = {
                    "faces": int(selected.sum()),
                    "role": second_role,
                }
        self.backing_materials = backing
        payload = {
            "roots": [root.identity for root in parts.native_arterial_lumens.values()],
            "backing_materials": backing,
            "blood_roles": {
                root.chamber: assignment.parts[f"lumen:{root.chamber}"].role
                for root in parts.native_arterial_lumens.values()
            },
        }
        if self.invalid_backing:
            payload["invalid_acoustic_backing"] = self.invalid_backing
        self.identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        self._check(reference_frame)

    def _check(self, frame):
        if (
            frame.mesh_identity != self.parts.mesh_identity
            or len(frame.positions_m) != self.parts.node_count
        ):
            raise ValueError("Native arterial interfaces and frame have different source meshes")

    def interfaces(self, frame):
        from cardioforger.imaging.scene.epicardium import device_positions
        from cardioforger.imaging.scene.layer import LayerInterface

        self._check(frame)
        if self.invalid_backing:
            counts = {name: len(faces) for name, faces in self.invalid_backing.items()}
            raise ValueError(
                f"Native arterial acoustic surfaces need exactly one tissue owner: {counts}"
            )
        points = device_positions(frame.positions_m, self.device)
        return [
            LayerInterface(
                f"native_arterial:{name}:material{label}",
                points,
                triangles,
                first_role,
                second_role,
                normal_first_to_second=True,
            )
            for name, label, triangles, first_role, second_role in self.interface_groups
        ]

    def paint(self, part_id, grid, frame):
        self._check(frame)
        return part_id, {}

    def contains_material(self, points, frame, *, include_wall=False):
        """Native blood exclusion for optional pericardial echo providers.

        Wall cells retain their original owner; this query never enlarges them.
        The existing reference-source exclusion contract remains reference-only.
        """
        from cardioforger.imaging.scene.epicardium import device_positions
        from cardioforger.imaging.scene.solids import cavity_contains

        self._check(frame)
        vertices = device_positions(frame.positions_m, points.device)
        inside = torch.zeros(len(points), dtype=torch.bool, device=points.device)
        for root in self.parts.native_arterial_lumens.values():
            inside |= cavity_contains(points, vertices[root.triangles.to(points.device)])
        return inside

    def scatterers(self, density_per_mm3, seed):
        from cardioforger.imaging.scene.layer import LayerScatterers

        # Wall volume samples already come from native40; blood samples come
        # from the shared lumen raster. Do not add a second cloud or consume RNG.
        return LayerScatterers(
            torch.empty(0, dtype=torch.int32, device=self.device),
            {},
            int(seed),
            lambda frame: torch.empty((0, 3), dtype=torch.float64, device=self.device),
        )

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "roots": {
                name: root.summary for name, root in self.parts.native_arterial_lumens.items()
            },
            "backing_materials": self.backing_materials,
            "invalid_acoustic_backing": self.invalid_backing,
            "motion": "exact saved native node positions; no inferred blood velocity",
            "limits": (
                "no CT-context join, flow feedback or differentiable MR partition qualification"
            ),
        }
