"""Mesh parts of the Karlsruhe four-chamber tetrahedral mesh."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

CHAMBER_SURFACES = {"LV": 131, "RA": 132, "RV": 130, "LA": 133}
CHAMBERS = tuple(CHAMBER_SURFACES)
DISTAL_OUTLET_SURFACE = 159
NATIVE_ARTERIAL_SURFACES = {"aortic": (175, 173, 176), "pulmonary": (178, 174, 177)}
NATIVE_TRUNK_SURFACES = (178, 177)
NATIVE_ORIFICE_SURFACES = (171, 172, 173, 174)
# main-root12: cell-less caps of the open vein mouths; closed-cavity bookkeeping like the disks.
VEIN_CAP_SURFACES = (181, 182, 183, 184, 185, 186)
NATIVE_RING_LABELS = (34, 35, 36, 37)
MYOCARDIUM_LABELS = (30, 31, 32, 33)
LUMEN_PROXY_LABELS = (34, 35, 36, 37, 38, 39)
# Raw solid tetrahedral labels are meshing provenance, not biological tissue.
# Anatomical displays show these as BLOOD passages; label39's declared lateral
# vessel wall is separate. Label38 must not invent an atrial closure membrane.
NATIVE_CLOSURE_PROXY_LABEL = 38
NATIVE_VESSEL_PROXY_LABEL = 39
NATIVE_BLOOD_PASSAGE_LABELS = (NATIVE_CLOSURE_PROXY_LABEL, NATIVE_VESSEL_PROXY_LABEL)
# Proxy labels whose declared wall band may be 0: they never carry a raster wall.
WALL_FREE_PROXY_LABELS = (NATIVE_CLOSURE_PROXY_LABEL,)
# Identity of the proxy-lumen raster policy; bump whenever conversion semantics change.
PROXY_RASTER_POLICY = (
    "proxy-lumen-v3: 34-37 box erosion; 38 all lumen; 39 signed-distance lateral wall"
)
SURROUND_LABELS = (60, 61)
ROOT_CONTINUITY_LABELS = (40, 41)
TISSUE_LABELS = (42,)  # prepare-tissue-labels only: optional in a role assignment
PERICARDIAL_SOLID_LABELS = (43,)  # opt-in deformable pericardial sac
NATIVE_EPICARDIAL_FAT_LABEL = 2001
LABEL_DESCRIPTIONS = {
    30: "myocardium (ventricular ionic family; LV/RV not distinguished by label)",
    31: "myocardium (ventricular ionic family; LV/RV not distinguished by label)",
    32: "myocardium (atrial ionic family; LA/RA not distinguished by label)",
    33: "myocardium (atrial ionic family; LA/RA not distinguished by label)",
    34: "solid valve block",
    35: "solid valve block",
    36: "solid valve block",
    37: "solid valve block",
    38: "numerical atrial closure proxy; blood passage, not biological closure tissue",
    39: "vessel-stub meshing proxy; blood lumen with a separate lateral wall",
    40: "aortic root and ascending aortic wall (root continuity)",
    41: "aorto-atrial apposition band, connective tissue (root continuity)",
    42: "aorto-mitral curtain, fibrous skeleton (tissue labels)",
    60: "surround tissue",
    61: "surround tissue",
    43: "deformable pericardial sac",
    NATIVE_EPICARDIAL_FAT_LABEL: "simulated epicardial fat",
}
LABELS = tuple(LABEL_DESCRIPTIONS)
REQUIRED_LABELS = tuple(
    label
    for label in LABELS
    if label not in ROOT_CONTINUITY_LABELS + TISSUE_LABELS + PERICARDIAL_SOLID_LABELS
    and label != NATIVE_EPICARDIAL_FAT_LABEL
)
LABEL_FAMILY_PROVENANCE = (
    "Families 30/31 -> ventricular and 32/33 -> atrial follow the ionic-model "
    "compatibility table in coupling/forward_mapping.py (inference, not a label dictionary)."
)
BACKGROUND_ID = 0
CHAMBER_LUMEN_IDS = {f"lumen:{name}": surface for name, surface in CHAMBER_SURFACES.items()}
PROXY_ID_OFFSET = 1000
SCENE_PART_IDS = {
    "scene:epicardial_fat": NATIVE_EPICARDIAL_FAT_LABEL,
    "scene:pericardial_fluid": 2002,
    "scene:pericardium": 2003,
    "scene:connective": 2004,
}
SCENE_PART_NAMES = tuple(SCENE_PART_IDS)  # the pericardial region only
THORAX_PART_IDS = {  # painting priority, highest first
    "scene:rib": 2101,
    "scene:sternum": 2102,
    "scene:spine": 2103,
    "scene:lung_right": 2104,
    "scene:lung_left": 2105,
    "scene:liver": 2106,
    "scene:skin": 2107,
    "scene:subcutaneous_fat": 2108,
    "scene:chest_muscle": 2109,
    "scene:mediastinum": 2110,
    "scene:air": 2111,
}
THORAX_PART_NAMES = tuple(THORAX_PART_IDS)
VESSEL_PART_IDS = {
    "scene:vessel_lumen": 2301,  # aorta
    "scene:vessel_lumen_pulmonary_artery": 2302,
    "scene:vessel_lumen_vena_cava": 2303,
    "scene:vessel_lumen_pulmonary_vein": 2304,
    "scene:vessel_wall": 2305,
}
VESSEL_PART_NAMES = tuple(VESSEL_PART_IDS)
CORONARY_PART_IDS = {
    "scene:coronary_lumen": 2401,
    "scene:coronary_wall": 2402,
    "scene:coronary_plaque": 2403,
}
CORONARY_PART_NAMES = tuple(CORONARY_PART_IDS)
TRABECULAR_PART_IDS = {"scene:trabeculae": 2501}
SHELL_PASSAGE_LABELS = {"aortic": 35, "mitral": 37}
SHELL_PART_IDS = {
    "scene:aortic_leaflet": 2601,
    "scene:mitral_leaflet": 2602,
    "scene:tricuspid_leaflet": 2605,  # right shells
    "scene:pulmonary_leaflet": 2606,
}
SUBVALVULAR_PART_IDS = {"scene:papillary_muscle": 2603, "scene:chordae": 2604}
CHEST_MATERIAL_NAMES = (
    "air",
    "blood",
    "myocardium",
    "valve",
    "vessel_wall",
    "fat",
    "muscle",
    "skin",
    "connective",
    "bone_effective",
    "bone_cortex",
    "lung",
    "liver",
    "fluid",
    "soft_tissue",
    "spleen",
    "kidney_cortex",
    "kidney_medulla",
    "kidney_effective",
    "pancreas",
    "adrenal",
    "breast",
    "gut_wall",
    "csf",
    "cord",
    "bone_marrow",
    # roles of the chest interior overlay (anatomy_materials_chest_interior.json)
    "marrow_water_rich",
    "marrow_fatty",
    "costal_cartilage",
    *(f"lung_density_{k}" for k in range(8)),
)
# Preserve anatomical identity independently of inherited material properties.
CHEST_LABEL_NAMES = tuple(
    sorted(
        json.loads((Path(__file__).parent / "configs/anatomy_materials_default.json").read_text())[
            "labels"
        ]
    )
)
CHEST_PART_IDS = {
    f"scene:fitted_chest:{name}": 3000 + i for i, name in enumerate(CHEST_LABEL_NAMES)
}
CHEST_PART_IDS.update(
    {"scene:fitted_chest_left_blood": 2830, "scene:fitted_chest_right_blood": 2831}
)

# Material overlay of the chest (``anatomy/chest_interior.py``): scanner parts that only exist when
# a layer declares ``chest_interior``. Their names are not part of the neural property classes.
CHEST_INTERIOR_PART_IDS = {
    "scene:chest_interior:bone_cortex": 3400,
    "scene:chest_interior:marrow_water_rich": 3401,
    "scene:chest_interior:marrow_mixed": 3402,
    "scene:chest_interior:marrow_fatty": 3403,
    "scene:chest_interior:wall_fat": 3404,
    "scene:chest_interior:costal_cartilage": 3405,
    "scene:chest_interior:bowel_gas": 3406,
    "scene:chest_interior:portal_splenic_lumen": 3407,
    "scene:chest_interior:intrahepatic_lumen": 3408,
    **{f"scene:chest_interior:lung_density_{k}": 3410 + k for k in range(8)},
}

ADDED_SCENE_PART_IDS = {
    **CHEST_PART_IDS,
    **CHEST_INTERIOR_PART_IDS,
    **SHELL_PART_IDS,
    **SUBVALVULAR_PART_IDS,
    **SCENE_PART_IDS,
    **THORAX_PART_IDS,
    **VESSEL_PART_IDS,
    **CORONARY_PART_IDS,
    **TRABECULAR_PART_IDS,
}


def native_part_name(label):
    """Resolve native fat to the existing epicardial fat imaging part."""
    return "scene:epicardial_fat" if label == NATIVE_EPICARDIAL_FAT_LABEL else str(label)


def part_names():
    names = [str(label) for label in LABELS if label != NATIVE_EPICARDIAL_FAT_LABEL]
    names += list(CHAMBER_LUMEN_IDS)
    names += [f"lumen:{label}" for label in LUMEN_PROXY_LABELS]
    names += list(ADDED_SCENE_PART_IDS)
    return tuple(names)


def part_ids():
    """Name -> int32 voxel id. Background is id 0 and is not a assignable name."""
    table = {str(label): label for label in LABELS if label != NATIVE_EPICARDIAL_FAT_LABEL}
    table.update(CHAMBER_LUMEN_IDS)
    table.update({f"lumen:{label}": PROXY_ID_OFFSET + label for label in LUMEN_PROXY_LABELS})
    table.update(ADDED_SCENE_PART_IDS)
    return table


ID_LIMIT = 65536
"""Part ids are voxel values below this (the tables of ``heart_envelope`` are this long)."""


def ids_in(volume, ids):
    """``np.isin(volume, list(ids))`` of a volume of part ids, as one table lookup: comparing the
    volume with each id in turn costs a pass over it per id, a lookup one. Any volume whose values
    or wanted ids are not integers below ``ID_LIMIT`` is answered by ``np.isin`` itself."""
    volume = np.asarray(volume)
    wanted = np.fromiter(ids, dtype=np.int64)
    if (
        volume.dtype.kind in "ui"
        and volume.size
        and wanted.size
        and wanted.min() >= 0
        and wanted.max() < ID_LIMIT
        and volume.min() >= 0
        and volume.max() < ID_LIMIT
    ):
        table = np.zeros(ID_LIMIT, bool)
        table[wanted] = True
        return table[volume]
    return np.isin(volume, wanted)


def case_mesh_identity(metadata, node_count, element_count):
    """Hash of the recorded source-file hashes; refuses cases without them."""
    for key in ("settings_sha256", "source_sha256"):
        if key not in metadata:
            raise ValueError(f"Case metadata lacks {key}; mesh identity is unknown")
    payload = {
        "settings_sha256": metadata["settings_sha256"],
        "source_sha256": metadata["source_sha256"],
        "node_count": int(node_count),
        "element_count": int(element_count),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass
class MeshParts:
    """Topology and labels only; the geometry of a frame comes from ImagingFrame."""

    cells: torch.Tensor  # (E, 4) int64
    labels: torch.Tensor  # (E,) int32 element material label
    element_chamber: torch.Tensor  # (E,) int8 index into CHAMBERS, -1 unresolved/not myocardium
    cavity_triangles: dict  # chamber name -> (T, 3) int64
    outlet_triangles: torch.Tensor | None  # surface 159, kept for reference only
    surface_ids: tuple
    node_count: int
    mesh_identity: str
    wall_band_m: dict  # proxy label -> metres
    summary: dict
    # Optional reference-configuration fiber direction (E, 3) and shape-function gradients
    # (E, 4, 3) of the case; F_e = sum_i x_i (outer) gradient_e[i] maps them to any frame.
    fibre_reference: torch.Tensor | None = None
    reference_gradient: torch.Tensor | None = None
    native_arterial_lumens: dict = field(default_factory=dict)
    native_orifice_triangles: torch.Tensor | None = None
    # Declared reference positions (N, 3) for fixed topology decisions such as the
    # label39 lateral/open-end face split; ``derived`` caches those decisions. The cache
    # is private so geometry fingerprints (imaging.ct.tensor_renderer) ignore it.
    reference_positions_m: torch.Tensor | None = None
    # Cell-less lids of the vein mouths (``VEIN_CAP_SURFACES``): surface id -> (T, 3) triangles.
    # Each is part of its atrium's closed cavity surface; ``native_vein_roots`` reads them.
    vein_lid_triangles: dict = field(default_factory=dict, repr=False, compare=False)
    # Native vein roots (``native_vein_roots``): chamber name -> (T, 3) closed lumen surfaces
    # of that atrium's roots; empty for a mesh with stubs. Painted as the atrium's blood.
    vein_lumen_triangles: dict = field(default_factory=dict, repr=False, compare=False)
    _derived: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def derived(self):
        return self._derived

    @classmethod
    def from_arrays(
        cls,
        cells,
        labels,
        surfaces,
        node_count,
        mesh_identity,
        wall_band_m,
        device="cpu",
        *,
        reference_positions=None,
    ):
        """``surfaces`` maps surface id -> (T, 3) vertex indices (tensor or array)."""
        cells = torch.as_tensor(np.asarray(cells) if not torch.is_tensor(cells) else cells)
        cells = cells.to(device=device, dtype=torch.int64)
        labels = torch.as_tensor(np.asarray(labels) if not torch.is_tensor(labels) else labels).to(
            device=device
        )
        labels = labels.round().to(torch.int32)
        if cells.ndim != 2 or cells.shape[1] != 4 or labels.shape != (len(cells),):
            raise ValueError("Cells (E, 4) and one label per element are required")
        if int(cells.min()) < 0 or int(cells.max()) >= node_count:
            raise ValueError("Cell vertex outside the mesh")
        unknown = sorted(set(torch.unique(labels).tolist()) - set(LABELS))
        if unknown:
            raise ValueError(f"Element labels without a role-table entry: {unknown}")
        bands = {int(k): float(v) for k, v in dict(wall_band_m).items()}
        for label, band in bands.items():
            if label not in LUMEN_PROXY_LABELS or not np.isfinite(band) or band < 0:
                raise ValueError("Wall bands are positive metres for labels 34-39 only")
            if band == 0 and label not in WALL_FREE_PROXY_LABELS:
                raise ValueError("Wall bands are positive metres for labels 34-39 only")
        surfaces = {
            int(k): torch.as_tensor(np.asarray(v) if not torch.is_tensor(v) else v).to(
                device=device, dtype=torch.int64
            )
            for k, v in surfaces.items()
        }
        missing = [s for s in CHAMBER_SURFACES.values() if s not in surfaces]
        if missing:
            raise ValueError(f"Chamber cavity surfaces missing: {missing}")
        cavities = {name: surfaces[sid] for name, sid in CHAMBER_SURFACES.items()}
        from cardioforger.imaging.native_arterial_lumens import (
            build_native_arterial_lumens,
        )

        arterial = build_native_arterial_lumens(
            surfaces, reference_positions, mesh_identity, device
        )
        from cardioforger.imaging import native_vein_roots

        vein_lids = {sid: surfaces[sid] for sid in VEIN_CAP_SURFACES if sid in surfaces}
        vein_lumens = {
            chamber: torch.as_tensor(tri, dtype=torch.int64, device=device)
            for chamber, tri in native_vein_roots.lumen_surfaces(
                cells.cpu().numpy(), labels.cpu().numpy(), vein_lids,
                {k: v.cpu().numpy() for k, v in cavities.items()}, node_count,
            ).items()
        }  # fmt: skip
        counts = torch.stack(
            [_vertex_flag(cells, tri, node_count).sum(1) for tri in cavities.values()], dim=1
        )
        myocardium = torch.isin(labels, torch.tensor(MYOCARDIUM_LABELS, device=labels.device))
        best = counts.argmax(dim=1)
        resolved = myocardium & (counts.max(dim=1).values > 0)
        element_chamber = torch.where(resolved, best, torch.full_like(best, -1)).to(torch.int8)
        label_values, label_counts = torch.unique(labels, return_counts=True)
        summary = {
            "label_counts": dict(zip(label_values.tolist(), label_counts.tolist(), strict=True)),
            "label_descriptions": {str(k): v for k, v in LABEL_DESCRIPTIONS.items()},
            "label_family_provenance": LABEL_FAMILY_PROVENANCE,
            "myocardium_elements": int(myocardium.sum()),
            "myocardium_elements_with_chamber": int(resolved.sum()),
            "chamber_derivation": (
                "A myocardial element takes the chamber whose closed cavity surface shares the "
                "most of its vertices (ties: LV, RA, RV, LA order); elements touching no cavity "
                "surface stay unresolved (-1). Labels alone do not name a chamber."
            ),
            "wall_band_m": {str(k): v for k, v in bands.items()},
            "wall_band_scope": (
                "Labels34-37: interior erosion of the joint 34-39 region by a box of "
                "ceil(band/spacing) voxels (it also trims chamber caps). Label38 is all "
                "lumen (no wall). Label39 keeps its band only along its lateral faces; "
                "openings and cut ends are lumen."
            ),
            "proxy_raster_policy": PROXY_RASTER_POLICY,
            "distal_outlet_surface": DISTAL_OUTLET_SURFACE,
        }
        if arterial:
            summary["native_arterial_lumens"] = {
                name: root.summary for name, root in arterial.items()
            }
            summary["native_annular_labels_preserved"] = list(NATIVE_RING_LABELS)
            summary["wall_band_scope"] = (
                "Native hollow annular labels34-37 retain tissue ownership; label38 is all "
                "lumen and label39 keeps its band only along its lateral faces."
            )
        return cls(
            cells=cells,
            labels=labels,
            element_chamber=element_chamber,
            cavity_triangles=cavities,
            outlet_triangles=surfaces.get(DISTAL_OUTLET_SURFACE),
            surface_ids=tuple(sorted(surfaces)),
            node_count=int(node_count),
            mesh_identity=mesh_identity,
            wall_band_m=bands,
            summary=summary,
            native_arterial_lumens=arterial,
            native_orifice_triangles=torch.cat(
                [
                    surfaces[sid]
                    for sid in (*NATIVE_ORIFICE_SURFACES, *VEIN_CAP_SURFACES)
                    if sid in surfaces
                ]
            )
            if any(sid in surfaces for sid in NATIVE_ORIFICE_SURFACES)
            else None,
            reference_positions_m=None
            if reference_positions is None
            else torch.as_tensor(reference_positions, dtype=torch.float64, device=device),
            vein_lid_triangles=vein_lids,
            vein_lumen_triangles=vein_lumens,
        )

    @classmethod
    def from_case(cls, case, wall_band_m):
        """From a ``load_case`` result (or any object with the same attributes)."""
        device = case.cells.device
        parts = cls.from_arrays(
            case.cells,
            case.parameters[:, 10],
            case.surfaces,
            len(case.nodes),
            case_mesh_identity(case.metadata, len(case.nodes), len(case.cells)),
            wall_band_m,
            device,
            reference_positions=case.initial_position,
        )
        parts.fibre_reference = case.basis[:, :, 0].to(torch.float64)
        parts.reference_gradient = case.gradient.to(torch.float64)
        return parts

    @classmethod
    def from_record(cls, static, wall_band_m, case):
        """Topology and ownership labels from a beat record's ``static.mesh``.

        The record carries cells, element labels, surface triangles/ids and the node count,
        which are the whole of the lumen/wall/leaflet ownership. It lacks the case's
        mesh-identity hashes (``settings_sha256``/``source_sha256``), the fiber basis
        ``(E, 3, 3)`` and the shape-function gradient ``(E, 4, 3)``; those come from the
        prepared ``case`` (documented fallback) after checking that the case is the record's
        mesh. A record without ``static.mesh`` falls back to ``from_case`` entirely.
        """
        mesh = static.mesh
        if not mesh:
            return cls.from_case(case, wall_band_m)
        cells = np.asarray(mesh["cells"])
        if static.node_count is not None and static.node_count != len(case.nodes):
            raise ValueError("Beat record and prepared case have different node counts")
        if not np.array_equal(cells, case.cells.cpu().numpy()) or not np.array_equal(
            np.asarray(mesh["cell_labels"]).round(), case.parameters[:, 10].cpu().numpy().round()
        ):
            raise ValueError("Prepared case differs from the mesh recorded in the beat record")
        triangles, ids = np.asarray(mesh["triangles"]), np.asarray(mesh["surface_ids"])
        surfaces = {int(label): triangles[ids == label] for label in np.unique(ids)}
        if set(NATIVE_TRUNK_SURFACES) & (surfaces.keys() | case.surfaces.keys()):
            for sid in {
                *NATIVE_ORIFICE_SURFACES,
                *(sid for group in NATIVE_ARTERIAL_SURFACES.values() for sid in group),
            }:
                if (
                    sid not in surfaces
                    or sid not in case.surfaces
                    or not np.array_equal(surfaces[sid], case.surfaces[sid].cpu().numpy())
                ):
                    raise ValueError(
                        "Prepared arterial surfaces differ from the recorded source mesh"
                    )
        device = case.cells.device
        parts = cls.from_arrays(
            cells,
            mesh["cell_labels"],
            surfaces,
            len(case.nodes),
            case_mesh_identity(case.metadata, len(case.nodes), len(case.cells)),
            wall_band_m,
            device,
            reference_positions=case.initial_position,
        )
        parts.fibre_reference = case.basis[:, :, 0].to(torch.float64)
        parts.reference_gradient = case.gradient.to(torch.float64)
        return parts

    def blood_boundary_triangles(self, chamber):
        """Blood sampling bounds/attachment only; raw chamber anatomy is unchanged."""
        roots = [
            root.triangles
            for root in self.native_arterial_lumens.values()
            if root.chamber == chamber
        ]
        if chamber in self.vein_lumen_triangles:
            roots.append(self.vein_lumen_triangles[chamber])
        return (
            torch.cat([self.cavity_triangles[chamber], *roots])
            if roots
            else self.cavity_triangles[chamber]
        )

    def active_part_names(self):
        """Part names an assignment must cover for this mesh."""
        present = set(self.summary["label_counts"])
        names = [
            native_part_name(label)
            for label in LABELS
            if label in REQUIRED_LABELS or label in present
        ]
        names += list(CHAMBER_LUMEN_IDS)
        names += [f"lumen:{label}" for label in sorted(self.wall_band_m)]
        return tuple(names)

    def require_roles(self, assignment):
        """Refuse an assignment without a role for an element label of this mesh."""
        missing = [name for name in self.active_part_names() if name not in assignment.parts]
        if missing:
            raise ValueError(f"Role assignment lacks parts of this mesh: {missing}")


def _vertex_flag(cells, triangles, node_count):
    flag = torch.zeros(node_count, dtype=torch.bool, device=cells.device)
    flag[triangles.reshape(-1)] = True
    return flag[cells]
