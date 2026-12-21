"""Closed source hydraulic boundaries, exact volume and explicit port identities."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from cardioforger.components.ct_mesh import export, vessel_table
from cardioforger.components.ct_mesh.contract import CandidateMesh
from cardioforger.flow.coarse_flow_geometry import (
    PORT_NAMES,
    PULMONARY_VENOUS_CAPS,
    _closed_oriented,
    _rim,
    load_coarse_flow_geometry,
    prepare_left_heart_boundaries_orifice_disks,
    save_coarse_flow_geometry,
    surface_geometry,
    validate_boundary_pose,
)
from cardioforger.flow.vortical_geometry import (
    VorticalReplay,
    prepare_surface_quadrature,
)
from cardioforger.flow.vortical_replay import DeviceBoundaryReplay


def tetrahedron():
    nodes = np.array([[0.0, 0, 0], [0.01, 0, 0], [0, 0.02, 0], [0, 0, 0.03]])
    triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return nodes, triangles


def test_oriented_volume_centroid_and_divergence_moments_are_exact():
    nodes, triangles = tetrahedron()
    _closed_oriented(triangles)
    measured = surface_geometry(nodes, triangles)
    assert measured["volume_m3"] == pytest.approx(0.01 * 0.02 * 0.03 / 6, rel=1e-14)
    np.testing.assert_allclose(measured["centroid_m"], nodes.mean(0), atol=1e-16)
    np.testing.assert_allclose(measured["area_vectors_m2"].sum(0), 0, atol=1e-19)
    moments = np.einsum("fi,fj->ij", nodes[triangles].mean(1), measured["area_vectors_m2"])
    np.testing.assert_allclose(moments, np.eye(3) * measured["volume_m3"], atol=1e-21)
    offset = np.array([0.3, -0.4, 0.2])
    translated = surface_geometry(nodes + offset, triangles)
    assert translated["volume_m3"] == pytest.approx(measured["volume_m3"], rel=1e-13)
    np.testing.assert_allclose(translated["centroid_m"], measured["centroid_m"] + offset)


def test_open_reversed_or_nonmanifold_boundaries_are_rejected():
    nodes, triangles = tetrahedron()
    with pytest.raises(ValueError, match="closed"):
        _closed_oriented(triangles[:-1])
    inverted = triangles.copy()
    inverted[0] = inverted[0, ::-1]
    with pytest.raises(ValueError, match="oriented"):
        _closed_oriented(inverted)
    with pytest.raises(ValueError, match="positive"):
        surface_geometry(nodes, triangles[:, ::-1])
    with pytest.raises(ValueError, match="closed"):
        _closed_oriented(np.r_[triangles, triangles[:1]])


def test_port_disk_rim_preserves_source_winding_and_rejects_two_cycles():
    cap = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    np.testing.assert_array_equal(_rim(cap), [0, 1, 2, 3])
    with pytest.raises(ValueError, match="multiple boundary cycles"):
        _rim(np.r_[cap, cap + 5])


def prepared_three_venous_ports(tmp_path):
    points, lv_triangles = tetrahedron()
    nodes = [*points.tolist(), [0, 0, -0.025]]
    la_triangles = np.array([[0, 1, 2], [0, 4, 1], [0, 2, 4], [1, 4, 2]])
    triangles = [*lv_triangles.tolist(), la_triangles[0].tolist()]
    ids = [131] * len(lv_triangles) + [133]
    wall = [(face, 31) for face in lv_triangles[2:]]
    for cap_id, face in zip((183, 184, 186), la_triangles[1:], strict=True):
        xyz = np.asarray(nodes)[face]
        inner = list(range(len(nodes), len(nodes) + 3))
        nodes.extend((0.6 * xyz.mean(0) + 0.4 * xyz).tolist())
        for k, u in enumerate(face):
            j = (k + 1) % 3
            side = [(u, face[j], inner[j]), (u, inner[j], inner[k])]
            triangles.extend(side)
            ids.extend([133, 133])
            wall.extend((f, 33) for f in side)
        triangles.extend([inner, inner])
        ids.extend([133, cap_id])
    triangles.extend([lv_triangles[0], lv_triangles[1]])
    ids.extend([171, 173])
    cells, materials = [], []
    for face, material in wall:
        xyz = np.asarray(nodes)[list(face)]
        outward = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
        k = len(nodes)
        nodes.append((xyz.mean(0) + 0.001 * outward / np.linalg.norm(outward)).tolist())
        cells.append((*face, k))
        materials.append(material)
    path = tmp_path / "case.npz"
    parameters = np.zeros((len(materials), 11))
    parameters[:, 10] = materials
    np.savez(
        path,
        initial_position=nodes,
        triangles=triangles,
        surface_ids=ids,
        cells=cells,
        parameters=parameters,
    )
    table = vessel_table.VesselTable(v for v in vessel_table.DEFAULT.vessels if v.cap != 185)
    return path, table


def test_declared_three_native_inlets_bind_geometry_and_conserve_replay_flux(tmp_path, monkeypatch):
    case, table = prepared_three_venous_ports(tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        prepare_left_heart_boundaries_orifice_disks(case)
    binding = {
        "surface_ids": list(table.vein_caps(lumen=133)),
        "vessel_table_sha256": table.sha256(),
    }
    settings = tmp_path / "settings.xml"
    settings.write_text(
        "<Materials><Mat_31></Mat_31><Mat_33></Mat_33></Materials>"
        "<LoadUnloadedState>false</LoadUnloadedState>"
    )
    with np.load(case) as arrays:
        mesh = CandidateMesh(
            nodes=arrays["initial_position"],
            cells=arrays["cells"],
            labels=arrays["parameters"][:, 10].astype(int),
            triangles=arrays["triangles"],
            surface_ids=arrays["surface_ids"],
            basis=np.tile(np.eye(3), (len(arrays["cells"]), 1, 1)),
        )
    exported = tmp_path / "exported"
    manifest = export.export_candidate(mesh, exported, settings, check=False, vessels=table)
    assert manifest[PULMONARY_VENOUS_CAPS] == binding

    # Keep the already prepared exact arrays. The test exercises the export sidecar handoff.
    def retain_prepared_case(_settings, directory):
        (directory / "case.json").write_text("{}")

    monkeypatch.setattr("cardioforger.core.case.prepare_case", retain_prepared_case)
    export.prepare_exported(exported, tmp_path)
    assert json.loads(case.with_suffix(".json").read_text())[PULMONARY_VENOUS_CAPS] == binding
    geometry = prepare_left_heart_boundaries_orifice_disks(case)
    assert tuple(port.name for port in geometry.ports) == PORT_NAMES[:-1]
    assert geometry.provenance[PULMONARY_VENOUS_CAPS] == binding
    assert (
        len(validate_boundary_pose(geometry, geometry.reference_source_nodes_m)["LA"]["ports"]) == 4
    )
    boundary = tmp_path / "boundary.npz"
    save_coarse_flow_geometry(boundary, geometry)
    restored_geometry = load_coarse_flow_geometry(boundary)
    assert restored_geometry.fingerprint() == geometry.fingerprint()
    quad = prepare_surface_quadrature(
        restored_geometry.reference_nodes_m,
        restored_geometry.triangles,
        restored_geometry.chamber_ids,
        restored_geometry.boundary_group_ids,
        spacing_m=0.003,
    )
    positions = np.stack([geometry.reference_nodes_m, 1.05 * geometry.reference_nodes_m])
    evaluated = [quad.evaluate(position) for position in positions]
    replay = VorticalReplay(
        np.array([0.0, 0.01]),
        positions,
        np.tile([1e-6, 1e-6, 1e-6], (2, 1)),
        quad,
        np.stack([pose["positions_m"] for pose in evaluated]),
        np.stack([pose["area_vectors_m2"] for pose in evaluated]),
        {"port_names": list(PORT_NAMES[:-1])},
    )
    target = replay.sample(0.003)
    assert target.raw_port_flow_m3_s[3:].sum() == pytest.approx(-1e-6)
    assert target.port_correction_m3_s[0] == -target.port_correction_m3_s[2]
    np.testing.assert_allclose(target.corrected_compatibility_residual_m3_s, 0, atol=1e-18)
    device = DeviceBoundaryReplay(replay, device="cpu")
    device.sample(0.003, 1)
    np.testing.assert_allclose(
        device.last_geometry["port_flow_m3_s"], target.port_flow_m3_s, atol=1e-18
    )
    binding["surface_ids"] = [183, 184, 185]
    case.with_suffix(".json").write_text(json.dumps({PULMONARY_VENOUS_CAPS: binding}))
    with pytest.raises(ValueError, match="differ from the native mesh"):
        prepare_left_heart_boundaries_orifice_disks(case)


@pytest.fixture
def actual_case():
    path = Path(
        os.environ.get(
            "CARDIOFORGER_VALVE_CASE", "/tmp/karlsruhe-mechanics/work/gpu-full-case/case.npz"
        )
    )
    if not path.exists():
        pytest.skip("Optional external actual Karlsruhe cavity fixture unavailable")
    return path


def test_vein_cap_masks_find_caps_by_surface_id():
    import pytest

    from cardioforger.flow.coarse_flow_geometry import _keys, _vein_cap_masks

    triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [7, 8, 9], [4, 5, 6], [7, 8, 9]])
    ids = np.array([133, 133, 133, 133, 183, 184])
    keys = _keys(triangles[ids == 133], 10)
    masks = _vein_cap_masks(keys, triangles, ids, (183, 184), 10)
    assert [mask.tolist() for mask in masks] == [
        [False, False, True, False],
        [False, False, False, True],
    ]
    assert _vein_cap_masks(keys, triangles, np.full(6, 133), (183, 184), 10) == []
    with pytest.raises(ValueError, match="incomplete"):
        _vein_cap_masks(keys, triangles, np.array([133, 133, 133, 133, 183, 133]), (183, 184), 10)
    with pytest.raises(ValueError, match="not part of the cavity"):
        _vein_cap_masks(keys[:2], triangles, ids, (183, 184), 10)
