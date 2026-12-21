"""Shared categorical volume operations for prepared anatomy and CT source coverage.

This internal helper produces categorical materials, persistent scatterers and physical
interfaces. It never produces scanner pixels or modifies reconstructed images.
The native mechanics coordinate system is retained, including saved flow fields.
"""

import hashlib
import json

import numpy as np
import torch

from cardioforger.anatomy import chest_labels
from cardioforger.imaging import parts as mp
from cardioforger.imaging.scene.layer import LayerInterface, LayerScatterers
from cardioforger.imaging.volume import VoxelGrid, cavity_parity


class CategoricalVolume:
    name = "categorical_volume"
    part_names = tuple(mp.CHEST_PART_IDS)
    epicardial_outside_role = None

    def __init__(self, chest, catalog, spec, parts, volume=None):
        self.chest, self.catalog, self.spec = chest, catalog, spec
        self.node_count = parts.node_count
        self.device = parts.cells.device
        self.mesh_identity = parts.mesh_identity
        self.A = chest.placement.heart_rotation @ chest.placement.ct_rotation.T
        self.b = chest.placement.heart_to_ct(np.zeros((1, 3)))[0] * 0.001
        self.vertices = (chest.chest_v_ct * 0.001 - self.b) @ self.A.T
        self.ids = {n: mp.CHEST_PART_IDS["scene:fitted_chest:" + n] for n in chest.names}
        self.label_ids, self.label_roles = [], []
        for name in chest.names:
            if name in ("Heart (fitted)", "HOLE"):
                role = "soft_tissue"
            else:
                entry = catalog.labels[name]
                if "material" in entry:
                    role = entry["material"]
                else:
                    if name not in spec["regions"]:
                        raise ValueError(f"chest: {name} needs an explicit region interpretation")
                    role = entry["regions"][spec["regions"][name]]
            self.label_roles.append(role)
            self.label_ids.append(self.ids[name])
        self.spacing = float(spec.get("query_spacing_m", 0.0015))
        self.max_scatterers = spec.get("max_scatterers", 250000)
        if (
            not np.isfinite(self.spacing)
            or self.spacing <= 0
            or type(self.max_scatterers) is not int
            or self.max_scatterers < 1
        ):
            raise ValueError("chest: positive query spacing and integer max_scatterers required")
        # optional label volume (anatomy.chest_labels): inside its cube it replaces the mesh organs
        # and vessel lumens; the mesh still gives the body outside it, the simulation the heart
        self.volume = volume
        if volume is not None:
            special = {
                chest_labels.HEART: self.ids["Heart (fitted)"],
                chest_labels.LEFT_BLOOD: mp.CHEST_PART_IDS["scene:fitted_chest_left_blood"],
                chest_labels.RIGHT_BLOOD: mp.CHEST_PART_IDS["scene:fitted_chest_right_blood"],
            }
            lut = np.zeros(int(volume.labels.max()) + 1, np.int32)
            for value, part in volume.parts.items():
                lut[value] = special.get(part) or mp.CHEST_PART_IDS["scene:fitted_chest:" + part]
            self._volume_ids = torch.as_tensor(
                lut[volume.labels].astype(np.int32), device=self.device
            )
        self.identity = hashlib.sha256(
            json.dumps(
                {
                    "mesh": parts.mesh_identity,
                    "chest": chest.sha256(),
                    "labels": None if volume is None else volume.sha256(),
                    "materials": catalog.sha256,
                    "spec": spec,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self._vessel_names = [
            i for i, n in enumerate(chest.names) if n in chest_labels.SUPERSEDED_MESH_PARTS
        ]
        self._cache = None
        self._query = None
        self._interfaces = None

    def _fill(self, result, grid, vertices, triangles, value):
        if not len(triangles):
            return
        xyz = torch.as_tensor(
            np.ascontiguousarray(vertices[triangles]), device=self.device, dtype=torch.float64
        )
        local = grid.to_grid(xyz)
        lo = torch.floor(local.amin((0, 1)) / grid.spacing_m).long().cpu().numpy() - 1
        hi = torch.ceil(local.amax((0, 1)) / grid.spacing_m).long().cpu().numpy() + 1
        lo, hi = np.maximum(lo, 0), np.minimum(hi, grid.shape)
        if np.any(hi <= lo):
            return
        # Parity is evaluated in grid-local axes; global grid orientation stays intact.
        sub = VoxelGrid(tuple(lo * grid.spacing_m), grid.spacing_m, tuple(hi - lo))
        mask = cavity_parity(local, sub, 1 << 21)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
        result[sl] = torch.where(mask, value, result[sl])

    def _body(self, grid):
        if self._cache is not None and self._cache[0] == grid:
            return self._cache[1]
        result = torch.full(grid.shape, self.ids["Air"], dtype=torch.int32, device=self.device)
        for name, pid in zip(self.chest.names, self.label_ids, strict=True):
            if name in ("Air", "Heart (fitted)", "HOLE"):
                continue
            self._fill(result, grid, self.vertices, self.chest.label_surface(name), pid)
        self._fill(
            result,
            grid,
            self.vertices,
            self.chest.label_surface("Heart (fitted)"),
            self.ids["Heart (fitted)"],
        )
        if self.volume is not None:
            ids, inside = self._volume_at(grid.world_centres(self.device).reshape(-1, 3))
            result = torch.where(inside.reshape(grid.shape), ids.reshape(grid.shape), result)
        self._cache = (grid, result)
        return result

    def _volume_at(self, points):
        """part ids of the label volume at world points (m) and whether they lie inside it."""
        v = self.volume
        A = torch.as_tensor(self.A, device=points.device, dtype=torch.float64)
        b = torch.as_tensor(self.b, device=points.device, dtype=torch.float64)
        ct_mm = (points.double() @ A + b) * 1000.0
        origin = torch.as_tensor(v.origin_mm, device=points.device, dtype=torch.float64)
        ix = torch.round((ct_mm - origin) / v.spacing_mm).long()
        shape = torch.tensor(v.labels.shape, device=points.device)
        inside = ((ix >= 0) & (ix < shape)).all(1)
        ix = torch.minimum(ix.clamp_min(0), shape - 1)
        return self._volume_ids[ix[:, 0], ix[:, 1], ix[:, 2]], inside

    def paint(self, part_id, grid, frame):
        body = self._body(grid)
        writable = (part_id == 0) | (part_id == 60) | (part_id == 61)
        result = torch.where(writable, body, part_id)
        vessels = (self.chest.vessel_vertices_ct(frame.positions_m) * 0.001 - self.b) @ self.A.T
        lumens = torch.zeros_like(result)
        # with a label volume the blood is already in the body; the mesh lumens are superseded
        layers = {} if self.volume is not None else self.chest.vessel_layers
        for name, triangles in layers.items():
            if "lumen" in name.lower():
                pid = mp.CHEST_PART_IDS[
                    "scene:fitted_chest_left_blood"
                    if name.startswith(("Aorta", "Pulmonary vein"))
                    else "scene:fitted_chest_right_blood"
                ]
                self._fill(lumens, grid, vessels, triangles, pid)
        result = torch.where(writable & (lumens != 0), lumens, result)
        counts = {name: int((result == pid).sum()) for name, pid in mp.CHEST_PART_IDS.items()}
        return result, counts

    def _query_grid(self):
        if self._query is None:
            grid = VoxelGrid.from_bounds(
                (self.vertices.min(0) - self.spacing, self.vertices.max(0) + self.spacing),
                self.spacing,
            )
            field = self._body(grid)
            heart = torch.zeros_like(field)
            self._fill(heart, grid, self.vertices, self.chest.label_surface("Heart (fitted)"), 1)
            self._query = (grid, field, heart)
        return self._query

    def _at(self, points, *, heart=False):
        grid, field, fit = self._query_grid()
        if heart:
            field = fit
        ij = torch.floor((points - points.new_tensor(grid.origin_m)) / grid.spacing_m).long()
        shape = torch.tensor(grid.shape, device=points.device)
        valid = ((ij >= 0) & (ij < shape)).all(1)
        ij = torch.minimum(ij.clamp_min(0), shape - 1)
        values = field[ij[:, 0], ij[:, 1], ij[:, 2]]
        return torch.where(valid, values, 0 if heart else self.ids["Air"])

    def material_at(self, points, frame, current_ids, *, backend="auto"):
        return self._at(points)

    def material_points(self, part_id, grid, frame):
        index = torch.nonzero(
            torch.isin(
                part_id.flatten(),
                torch.tensor(list(mp.CHEST_PART_IDS.values()), device=part_id.device),
            )
        ).flatten()
        z = index % grid.shape[2]
        y = (index // grid.shape[2]) % grid.shape[1]
        x = index // (grid.shape[1] * grid.shape[2])
        points = grid.to_world((torch.stack([x, y, z], 1).double() + 0.5) * grid.spacing_m)
        return index, points

    def scatterers(self, density_per_mm3, seed):
        # Uniform sampling with an explicit density cap; persistent world coordinates.
        low, high = self.vertices.min(0), self.vertices.max(0)
        volume = float(np.prod(high - low))
        count = min(self.max_scatterers, round(density_per_mm3 * volume / 1e-9))
        generator = torch.Generator(device=self.device).manual_seed(int(seed) * 1000 + 71)
        points = torch.rand(
            (count, 3), device=self.device, dtype=torch.float64, generator=generator
        )
        points = points * torch.tensor(high - low, device=self.device) + torch.tensor(
            low, device=self.device
        )
        ids = self._at(points)
        # Native tissue/flow owns the fitted-heart space; no second diffuse cloud there.
        keep = (ids != self.ids["Air"]) & (self._at(points, heart=True) == 0)
        points, ids = points[keep], ids[keep]
        counts = {name: int((ids == pid).sum()) for name, pid in mp.CHEST_PART_IDS.items()}
        result = LayerScatterers(ids, counts, int(seed), lambda frame: points)
        result.effective_density_per_mm3 = count / volume * 1e-9
        result.density_fraction = count / max(density_per_mm3 * volume / 1e-9, 1)
        result.sampled_before_thinning = round(density_per_mm3 * volume / 1e-9)
        return result

    def interfaces(self, frame):
        if self._interfaces is None:
            packets = []
            roles = np.asarray(self.label_roles)
            pairs = np.stack([roles[self.chest.front], roles[self.chest.back]], 1)
            for first, second in sorted(set(map(tuple, pairs.tolist()))):
                if first == second:
                    continue
                selected = np.all(pairs == (first, second), axis=1)
                triangles = self.chest.tri[selected]
                # The fitted-heart construction interface is not a physical membrane.
                construction = np.isin(
                    self.chest.front,
                    [self.chest.names.index("Heart (fitted)"), self.chest.names.index("HOLE")],
                ) | np.isin(
                    self.chest.back,
                    [self.chest.names.index("Heart (fitted)"), self.chest.names.index("HOLE")],
                )
                if self.volume is not None:
                    # the label volume supersedes the mesh vessels: no reflectors from those walls
                    construction |= np.isin(self.chest.front, self._vessel_names) | np.isin(
                        self.chest.back, self._vessel_names
                    )
                triangles = self.chest.tri[selected & ~construction]
                for start in range(0, len(triangles), max(1, self.node_count // 3)):
                    tri = triangles[start : start + max(1, self.node_count // 3)]
                    unique, inverse = np.unique(tri, return_inverse=True)
                    positions = torch.zeros(
                        (self.node_count, 3), dtype=torch.float64, device=self.device
                    )
                    positions[: len(unique)] = torch.tensor(
                        self.vertices[unique], device=self.device
                    )
                    packets.append(
                        LayerInterface(
                            f"chest:{first}:{second}:{start}",
                            positions,
                            torch.tensor(inverse.reshape(-1, 3), device=self.device),
                            first,
                            second,
                            normal_first_to_second=False,
                        )
                    )
            self._interfaces = packets
        return self._interfaces

    def attenuations_from_materials(self, materials):
        self._acoustic_roles = {
            name: materials.properties.roles[
                materials.assignment.parts["scene:fitted_chest:" + name].role
            ]
            for name in self.ids
        }
        return {
            "scene:fitted_chest:" + name: role.attenuation_db_cm_at_1mhz
            for name, role in self._acoustic_roles.items()
        }

    def _shadow_table(self, points, frequency_hz, attenuation_db_cm_mhz):
        table = torch.zeros(max(mp.CHEST_PART_IDS.values()) + 1, device=points.device)
        f = frequency_hz / 1e6
        for name, pid in self.ids.items():
            role = getattr(self, "_acoustic_roles", {}).get(
                name, self.catalog.tissues[self.label_roles[self.chest.names.index(name)]].us
            )
            alpha = role.attenuation_db_cm_at_1mhz
            if attenuation_db_cm_mhz is not None:
                alpha = attenuation_db_cm_mhz["scene:fitted_chest:" + name]
            table[pid] = alpha * f**role.attenuation_power
        return table

    def shadowing_batched(
        self,
        points,
        origins,
        time_s,
        frequency_hz,
        attenuation_db_cm_mhz=None,
        baseline_db_cm_mhz=0.0,
        samples=32,
        *,
        output_dtype=torch.float64,
    ):
        """Same categorical straight-ray law, bounded tiles of physical elements.

        All material samples and path lengths are retained. ``shadowing`` remains
        the independent one-origin reference; no geometric or precision shortcut.
        """
        origins = torch.as_tensor(origins, device=points.device, dtype=points.dtype)
        table = self._shadow_table(points, frequency_hz, attenuation_db_cm_mhz)
        t = (torch.arange(samples, device=points.device) + 0.5) / samples
        result = torch.empty((len(points), len(origins)), device=points.device, dtype=output_dtype)
        for start in range(0, len(points), 8192):
            p = points[start : start + 8192]
            for first in range(0, len(origins), 8):
                origin = origins[first : first + 8]
                delta = p[:, None, :] - origin[None, :, :]
                query = origin[None, :, None, :] + delta[:, :, None, :] * t[None, None, :, None]
                ids = self._at(query.reshape(-1, 3)).reshape(len(p), len(origin), samples)
                excess = (
                    (table[ids.long()] - baseline_db_cm_mhz * frequency_hz / 1e6)
                    .clamp_min(0)
                    .mean(-1)
                )
                db = 2 * delta.norm(dim=-1) * 100 * excess
                result[start : start + len(p), first : first + len(origin)] = torch.pow(
                    10.0, -db / 20
                ).to(output_dtype)
        return result

    def shadowing(
        self,
        points,
        origin,
        time_s,
        frequency_hz,
        attenuation_db_cm_mhz=None,
        baseline_db_cm_mhz=0.0,
        samples=32,
        *,
        output_dtype=torch.float64,
    ):
        origin = torch.as_tensor(origin, device=points.device, dtype=points.dtype)
        f = frequency_hz / 1e6
        table = self._shadow_table(points, frequency_hz, attenuation_db_cm_mhz)
        factors = []
        for start in range(0, len(points), 8192):
            delta = points[start : start + 8192] - origin
            t = (torch.arange(samples, device=points.device) + 0.5) / samples
            ids = self._at((origin + delta[:, None] * t[None, :, None]).reshape(-1, 3))
            excess = (
                (table[ids.long()] - baseline_db_cm_mhz * f)
                .clamp_min(0)
                .reshape(-1, samples)
                .mean(1)
            )
            db = 2 * delta.norm(dim=1) * 100 * excess
            factors.append(torch.pow(10.0, -db / 20).to(output_dtype))
        return torch.cat(factors) if factors else points.new_empty(0, dtype=output_dtype)

    def metadata(self):
        result = {
            "name": self.name,
            "identity": self.identity,
            "chest_sha256": self.chest.sha256(),
            "labels_sha256": None if self.volume is None else self.volume.sha256(),
            "materials_sha256": self.catalog.sha256,
            "regions": self.spec["regions"],
            "query_spacing_m": self.spacing,
            "max_scatterers": self.max_scatterers,
            "limits": [
                "Static chest organs; native tissue and saved shell valves retain ownership.",
                "Coarse mixed labels; cortex/marrow unresolved unless supplied.",
                "US straight-ray attenuation through categorical anatomy; no wave-equation claim.",
            ],
        }
        if getattr(self, "context_metadata", None) is not None:
            result["anatomy_context"] = self.context_metadata
        return result
