"""The opt-in shallow aortic fork changes actual reference/start geometry only."""

import hashlib

import numpy as np
import pytest

from cardioforger.components.shell_bench import (
    aortic_template_kwargs,
    default_args,
    template_mesh,
)
from cardioforger.components.shell_heart_valves import ShellHeartValves
from cardioforger.components.shell_regularize import template_quality
from cardioforger.components.valve_templates import aortic_template
from cardioforger.valves.shell_identity import (
    shell_geometry_arrays,
    shell_geometry_identity,
)


def mesh_hash(mesh):
    digest = hashlib.sha256()
    for value in (
        mesh.vertices,
        mesh.triangles,
        mesh.leaflet_of_triangle,
        mesh.fixed,
        mesh.start_vertices,
    ):
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def test_previous_root5_template_retains_exact_recorded_bytes_and_metadata():
    args = default_args("aortic", "cpu", "v2r-img-ch4-root5")
    kwargs = aortic_template_kwargs(args)
    mesh, info = aortic_template(args.annulus_radius_m, **kwargs)
    assert mesh_hash(mesh) == "05afddcc0083dc21baf4e977d97f2988f9f69d0dda2f8d860e171ef7afd77649"
    assert "axial_height_scale" not in info and "unscaled_labrosse_construction" not in info
    kwargs.pop("axial_height_scale")
    omitted, omitted_info = aortic_template(args.annulus_radius_m, **kwargs)
    assert mesh_hash(omitted) == mesh_hash(mesh) and omitted_info == info


def test_axial_scale_changes_reference_and_start_equally_preserving_xy_and_thickness():
    args = default_args("aortic", "cpu", "v2r-img-ch4-root5-shallow")
    kwargs = aortic_template_kwargs(args)
    shallow, info = aortic_template(args.annulus_radius_m, **kwargs)
    tall, tall_info = aortic_template(
        args.annulus_radius_m, **{**kwargs, "axial_height_scale": 1.0}
    )
    for field in ("triangles", "fixed", "leaflet_of_triangle", "thickness_scale"):
        np.testing.assert_array_equal(getattr(shallow, field), getattr(tall, field))
    for field in ("vertices", "start_vertices"):
        short, original = getattr(shallow, field), getattr(tall, field)
        np.testing.assert_array_equal(short[:, :2], original[:, :2])
        np.testing.assert_array_equal(short[:, 2], original[:, 2] * 0.5)
    assert info["coaptation_height_m"] == tall_info["coaptation_height_m"] * 0.5
    assert info["commissure_height_m"] == tall_info["commissure_height_m"] * 0.5
    assert args.annulus_radius_m == 0.0124 and args.aortic_root_profile == "main-root5"
    assert args.pocket_depth_m == 0 and args.aortic_axial_height_scale == 0.5
    assert np.ptp(shallow.vertices[shallow.fixed, 2]) == pytest.approx(
        np.ptp(tall.vertices[tall.fixed, 2]) * 0.5
    )


def meridian_body_departure(mesh, positions):
    # The generator's exact s=0 material column in cusp0, with its vertical band
    # excluded at the repeated radial endpoint. No fitted camera/PCA descriptor.
    ids = np.unique(mesh.triangles[mesh.leaflet_of_triangle == 0])
    column = positions[ids][abs(positions[ids, 0]) < 1e-12]
    top_y, bottom_y = column[:, 1].max(), column[:, 1].min()
    attachment = column[np.argmax(column[:, 1])]
    endpoint = column[np.isclose(column[:, 1], bottom_y, atol=1e-12, rtol=0)]
    band_bottom = endpoint[np.argmin(endpoint[:, 2])]
    interior = column[(column[:, 1] < top_y - 1e-12) & (column[:, 1] > bottom_y + 1e-12)]
    t = (interior[:, 1] - top_y) / (bottom_y - top_y)
    line_z = attachment[2] + t * (band_bottom[2] - attachment[2])
    return float(np.max(abs(interior[:, 2] - line_z)))


def test_zero_pocket_is_ruled_body_not_merely_reduced_bezier_depth():
    args = default_args("aortic", "cpu", "v2r-img-ch4-root5-shallow")
    kwargs = aortic_template_kwargs(args)
    shallow, _ = aortic_template(args.annulus_radius_m, **kwargs)
    curved, _ = aortic_template(args.annulus_radius_m, **{**kwargs, "pocket_depth_m": 0.001})
    for points in (shallow.vertices, shallow.start_vertices):
        assert meridian_body_departure(shallow, points) < 1e-12
    assert meridian_body_departure(curved, curved.vertices) > 1e-4


@pytest.mark.parametrize("value", [0.0, -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_axial_geometry_scale_is_rejected(value):
    with pytest.raises(ValueError, match="axial height scale"):
        aortic_template(0.0124, axial_height_scale=value)


def test_scaled_reference_is_remeshed_without_degenerate_coaptation_cells():
    args = default_args("aortic", "cpu", "v2r-img-ch4-root5-shallow")
    mesh, info = template_mesh("aortic", args)
    quality = template_quality(mesh)
    assert info["mesh_regularization"] and info["axial_height_scale"] == 0.5
    assert quality["min_altitude_m"] > 1e-5
    assert quality["min_angle_deg"] > 1
    assert np.isfinite(mesh.vertices).all() and np.isfinite(mesh.start_vertices).all()
    assert set(mesh.leaflet_of_triangle) == {0, 1, 2}


def test_shallow_geometry_fingerprint_rejects_previous_checkpoint():
    identities = []
    for preset in ("v2r-img-ch4-root5", "v2r-img-ch4-root5-shallow"):
        args = default_args("aortic", "cpu", preset)
        mesh, _ = aortic_template(args.annulus_radius_m, **aortic_template_kwargs(args))
        arrays = shell_geometry_arrays(mesh, args.thickness_m * mesh.thickness_scale)
        identities.append(shell_geometry_identity(arrays))
    assert identities[0] != identities[1]
    side = ShellHeartValves.__new__(ShellHeartValves)
    side.physical_configuration = {"geometry_identities": {"aortic": identities[1]}}
    with pytest.raises(ValueError, match="physical configuration differs"):
        side.load_state_dict(
            {
                "format": 2,
                "physical_configuration": {"geometry_identities": {"aortic": identities[0]}},
            },
            0.0,
        )
