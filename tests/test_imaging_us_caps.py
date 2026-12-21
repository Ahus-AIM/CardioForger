"""Numerical cavity closures must not become stationary acoustic valve tissue."""

import numpy as np
import torch
from test_imaging_us import roles_and_materials, us_mesh, us_parts

from cardioforger.imaging.us.protocol import USSurfaces
from cardioforger.imaging.us.surfaces import SurfaceScatterers, describe


def test_only_explicit_unbacked_caps_are_silent_and_closed_cavities_remain():
    xyz, cells, labels, faces = us_mesh()
    # Remote RA has no material tetrahedra: its first face is a known cap.
    cap = faces[132][:1].copy()
    # A real LV myocardial face sharing the same source-id table stays acoustic.
    tissue_face = faces[131][:1].copy()
    faces[171] = np.concatenate([cap, tissue_face])
    roles, materials = roles_and_materials()
    parts = us_parts(xyz, cells, labels, faces, roles.wall_bands_m())
    original = {k: v.clone() for k, v in parts.cavity_triangles.items()}
    settings = USSurfaces(enabled=True, density_per_mm2=0.01)
    sampled = SurfaceScatterers.sample(parts, materials.roles, xyz, settings, 7, "cpu")
    meta = describe(sampled, settings)
    assert meta["by_family"]["endocardium:RA"]["excluded_nonphysical_orifice_cap_faces"] == 1
    assert meta["by_family"]["endocardium:LV"]["excluded_nonphysical_orifice_cap_faces"] == 0
    # The same unsupported remote face remains a source when not declared a cap.
    parts.native_orifice_triangles = None
    legacy = SurfaceScatterers.sample(parts, materials.roles, xyz, settings, 7, "cpu")
    assert describe(legacy, settings)["by_family"]["endocardium:RA"]["faces"] == 4
    assert meta["by_family"]["endocardium:RA"]["faces"] == 3
    for name, value in original.items():
        assert torch.equal(parts.cavity_triangles[name], value)


def test_vein_mouth_caps_are_silent_like_the_valve_disks():
    xyz, cells, labels, faces = us_mesh()
    cap = faces[132][:1].copy()  # a cavity face without a tissue cell, as caps 181-186 are
    faces[171] = faces[132][1:2].copy()
    faces[181] = cap
    roles, materials = roles_and_materials()
    parts = us_parts(xyz, cells, labels, faces, roles.wall_bands_m())
    settings = USSurfaces(enabled=True, density_per_mm2=0.01)
    sampled = SurfaceScatterers.sample(parts, materials.roles, xyz, settings, 7, "cpu")
    assert (
        describe(sampled, settings)["by_family"]["endocardium:RA"][
            "excluded_nonphysical_orifice_cap_faces"
        ]
        == 2
    )


def test_fitted_chest_can_sample_more_than_127_material_interface_families():
    from cardioforger.imaging.scene.layer import LayerInterface

    xyz, cells, labels, faces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(xyz, cells, labels, faces, roles.wall_bands_m())
    points = torch.tensor(xyz, dtype=torch.float64)
    tri = torch.tensor(faces[131][:1])
    interfaces = [
        LayerInterface(f"material-pair-{i}", points, tri, "blood", "myocardium") for i in range(130)
    ]
    settings = USSurfaces(enabled=True, density_per_mm2=0.1)
    sampled = SurfaceScatterers.sample(
        parts, materials.roles, xyz, settings, 7, "cpu", scene_interfaces=interfaces
    )
    assert sampled.group.dtype == torch.int32
    assert int(sampled.group.max()) == 134
    assert len(sampled.summary) == 135
