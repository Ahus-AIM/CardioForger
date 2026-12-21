import json

import torch
from anatomy_reference.thorax import default_thorax_config_path

from cardioforger.core.artifacts import artifact_root
from cardioforger.imaging import materials as materials_module
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.materials import (
    default_config_path,
    load_acoustic_materials,
    load_ct_materials,
    load_mr_materials,
    load_role_assignment,
)
from cardioforger.imaging.volume import VoxelGrid

IDS = mesh_parts.THORAX_PART_IDS


def cdist(a, b):
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")


SPACING = 0.004
HEART_HALF = 0.03


def raw_spec():
    return json.loads(default_thorax_config_path().read_text())


def box_grid(half=0.2, spacing=SPACING):
    return VoxelGrid((-half,) * 3, spacing, (round(2 * half / spacing),) * 3)


# ---------------------------------------------------------------- bodies


def surface_samples(body, n=120000, seed=0):
    vertices, triangles = body.mesh(96)
    g = torch.Generator().manual_seed(seed)
    tri = triangles[torch.randint(len(triangles), (n,), generator=g)]
    w = torch.rand(n, 3, generator=g, dtype=torch.float64)
    w = w / w.sum(1, keepdim=True)
    return (vertices[tri] * w[..., None]).sum(1)


# ---------------------------------------------------------------- spec, parts, configs


def test_air_bone_liver_are_real_roles_in_all_catalogs_with_provenance():
    """``air``, ``bone`` and ``liver`` are in ``materials.ROLES``; every catalog carries them and
    the default role file maps the thorax parts to them (ribs keep ``rib``)."""
    assert {"air", "bone", "liver"} <= set(materials_module.ROLES)
    ct = load_ct_materials(default_config_path("ct_materials_default.json"))
    mr = load_mr_materials(default_config_path("mr_materials_default.json"))
    us = load_acoustic_materials(default_config_path("acoustic_materials_default.json"))
    for catalog in (ct, mr, us):
        for name in ("air", "bone", "liver"):
            assert catalog.roles[name].provenance
    assert ct.roles["air"].hu == -1000 and 500 <= ct.roles["bone"].hu <= 800
    assert 50 <= ct.roles["liver"].hu <= 65
    assert mr.roles["air"].pd_relative == 1e-6 and mr.roles["bone"].t2star_ms < 1.0
    assert (mr.roles["liver"].t1_ms, mr.roles["liver"].t2_ms) == (576, 46)
    assert us.roles["air"].density_kg_m3 == 1.2 and us.roles["air"].sound_speed_m_s == 343
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    for part, role in (
        ("scene:air", "air"),
        ("scene:sternum", "bone"),
        ("scene:spine", "bone"),
        ("scene:rib", "rib"),
        ("scene:liver", "liver"),
    ):
        assert roles.parts[part].role == role


# ---------------------------------------------------------------- painting


# ---------------------------------------------------------------- respiration


# ---------------------------------------------------------------- ultrasound


# ---------------------------------------------------------------- scene wiring


REAL_CASE = artifact_root() / "cardiac"
