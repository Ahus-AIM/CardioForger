"""Explicit replay interpolation choice and common wall/leaflet derivative clocks."""

import argparse
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.flow.connected_flow_boundary import CORONARY_VENOUS_SHARE
from cardioforger.flow.connected_flow_replay import (
    _cusp_ids,
    _domain_surface,
    _hydraulic_porosity,
    add_arguments,
    leaflet_domain_reports,
    pulmonary_trunk_included,
    resolve_coronary_venous_share,
    resolve_hydraulic_porosity,
    select_leaflet_records,
    select_source_motion,
    validate_shared_linear_clocks,
)
from cardioforger.flow.vortical_geometry import VorticalReplay


@dataclass(frozen=True)
class Replay:
    times_s: np.ndarray
    source_positions_m: np.ndarray
    source_velocities_m_s: np.ndarray
    provenance: dict
    motion_mode: str = "hermite"


def test_frozen_hermite_default_and_explicit_linear_derivative():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["--source", "source", "--output", "output"])
    assert args.source_motion == "hermite"
    assert args.source_flow == "interpolated"
    assert args.replay_pulmonary_leaflets is False
    replay = Replay(
        np.array([0.0, 1.0]),
        np.array([[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]]),
        np.full((2, 1, 3), 100.0),
        {"motion": "original"},
    )
    assert select_source_motion(replay, "hermite") is replay
    linear = select_source_motion(replay, "linear")
    assert replay.motion_mode == "hermite" and replay.provenance == {"motion": "original"}
    position, velocity = VorticalReplay.interpolate_source_motion(linear, 0.25)
    np.testing.assert_allclose(position, [[0.25, 0.0, 0.0]])
    np.testing.assert_allclose(velocity, [[1.0, 0.0, 0.0]])
    assert "segment derivative" in linear.provenance["motion"]


def test_shared_linear_clocks_require_native_cadence_and_endpoint_derivative():
    heart = np.arange(5, dtype=float) * 0.001
    records = {"AV": {"times_s": heart + 1e-12}, "MV": {"times_s": heart}}
    assert validate_shared_linear_clocks(heart, records, 0.001, 0.002)["AV"]["matched_clocks"] == 3
    sparse = {"AV": {"times_s": np.array([0.0, 0.004])}}
    with pytest.raises(ValueError, match="native clocks differ"):
        validate_shared_linear_clocks(heart, sparse, 0.001, 0.002)
    # Even with matching interval endpoints, the right-sided endpoint rate needs3ms.
    with pytest.raises(ValueError, match="native clocks differ"):
        validate_shared_linear_clocks(heart, {"MV": {"times_s": heart[:3]}}, 0.001, 0.002)
    assert (
        validate_shared_linear_clocks(heart, records, 0.0011, 0.0019)["MV"]["matched_clocks"] == 2
    )


def test_shared_linear_clocks_do_not_hide_extra_leaflet_subframes():
    heart = np.array([0.0, 0.001, 0.002])
    record = {"MV": {"times_s": np.array([0.0, 0.0005, 0.001, 0.002])}}
    with pytest.raises(ValueError, match="native clocks differ"):
        validate_shared_linear_clocks(heart, record, 0.0, 0.001)


def domains(*, trunk=True):
    left = SimpleNamespace(provenance={"source_case_sha256": "same-case"})
    pulmonary = {"included": True}
    right = SimpleNamespace(
        provenance={
            "source_case_sha256": "same-case",
            "pulmonary_port": {"mode": "trunk" if trunk else "disk"},
            **({"pulmonary_trunk": pulmonary} if trunk else {}),
        }
    )
    return left, right


def histories():
    return {
        name: {"times_s": np.arange(4) * 0.001}
        for name in ("aortic", "mitral", "tricuspid", "pulmonary")
    }


RECORD_PROVENANCE = {"provenance": {"case_npz_sha256": "same-case"}}


def test_root8_trunk_includes_all_four_material_histories_without_mutating_source():
    left, right = domains()
    source = histories()
    records, report = select_leaflet_records(
        source, left, right, record_provenance=RECORD_PROVENANCE
    )
    assert set(records) == {"AV", "MV", "TV", "PV"}
    assert records["PV"] is source["pulmonary"]
    assert set(source) == {"aortic", "mitral", "tricuspid", "pulmonary"}
    assert report == {"included": list(records), "excluded": {}, "pulmonary_trunk": True}
    assert (
        validate_shared_linear_clocks(np.arange(4) * 0.001, records, 0, 0.002)["PV"][
            "matched_clocks"
        ]
        == 4
    )
    records["PV"]["times_s"] = np.array([0.0, 0.002, 0.003])
    with pytest.raises(ValueError, match=r"PV.*native clocks differ"):
        validate_shared_linear_clocks(np.arange(4) * 0.001, records, 0, 0.002)


def test_legacy_disk_and_left_only_references_keep_their_original_leaflet_sets():
    left, right = domains(trunk=False)
    records, report = select_leaflet_records(histories(), left, right)
    assert set(records) == {"AV", "MV", "TV"}
    assert "Legacy pulmonary disk port" in report["excluded"]["PV"]
    records, report = select_leaflet_records(histories(), left)
    assert set(records) == {"AV", "MV"}
    assert set(report["excluded"]) == {"TV", "PV"}
    assert not pulmonary_trunk_included(None)


@pytest.mark.parametrize("missing", ["pulmonary", "tricuspid"])
def test_promised_trunk_history_must_not_be_silently_omitted(missing):
    left, right = domains()
    records = histories()
    records.pop(missing)
    with pytest.raises(ValueError, match=r"requires accepted.*history"):
        select_leaflet_records(records, left, right, record_provenance=RECORD_PROVENANCE)


@pytest.mark.parametrize("change", ["missing_trunk", "disk_port", "nested_trunk", "other_case"])
def test_trunk_provenance_and_source_case_must_agree(change):
    left, right = domains()
    if change == "missing_trunk":
        right.provenance.pop("pulmonary_trunk")
    elif change == "disk_port":
        right.provenance["pulmonary_port"]["mode"] = "disk"
    elif change == "nested_trunk":
        right.provenance["pulmonary_port"]["trunk"] = {"included": False}
    else:
        right.provenance["source_case_sha256"] = "other-case"
    with pytest.raises(ValueError, match=r"provenance|same source case"):
        select_leaflet_records(histories(), left, right, record_provenance=RECORD_PROVENANCE)


@pytest.mark.parametrize(
    "record_provenance",
    [None, {"provenance": {}}, {"provenance": {"case_npz_sha256": "other-case"}}],
)
def test_trunk_rejects_missing_or_wrong_beat_record_case_identity(record_provenance):
    left, right = domains()
    with pytest.raises(ValueError, match="recorded source case identity"):
        select_leaflet_records(histories(), left, right, record_provenance=record_provenance)


def test_unknown_and_duplicate_leaflet_history_names_are_rejected():
    left, _ = domains()
    for extra, message in [("aortic2", "requires both"), ("AV", "Duplicate")]:
        with pytest.raises(ValueError, match=message):
            select_leaflet_records({**histories(), extra: {}}, left)


def test_cusp_ids_include_right_valves_with_record_topology():
    triangles = np.array([[0, 1, 2]])
    names = {"aortic": "AV", "mitral": "MV", "tricuspid": "TV", "pulmonary": "PV"}
    shells = {
        key: SimpleNamespace(triangles=triangles, leaflet=np.array([i]))
        for i, key in enumerate(names)
    }
    record = SimpleNamespace(static=SimpleNamespace(shells=shells))
    material = {name: SimpleNamespace(triangles=triangles) for name in names.values()}
    result = _cusp_ids(record, material)
    assert set(result) == set(names.values())
    np.testing.assert_array_equal(result["PV"], [3])


def test_pv_preflight_uses_its_own_right_domain_and_rejects_no_trunk():
    from cardioforger.flow.leaflet_flow_boundary import LinearLeafletHistory

    points = np.array(
        [[x, y, z] for x in (-0.01, 0.01) for y in (-0.01, 0.01) for z in (-0.01, 0.01)]
    )
    faces = np.array(
        [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ]
    )
    left, right = domains()
    left.boundary_triangles = right.boundary_triangles = faces
    boundary = SimpleNamespace(
        source_pose=lambda _: (torch.tensor(points), None),
        right_source_pose=lambda _: (torch.tensor(points + np.array([0.05, 0, 0])), None),
    )

    def material(offset):
        vertices = np.array([[0.0, 0, 0], [0.002, 0, 0], [0, 0.002, 0]]) + offset
        return LinearLeafletHistory(
            {
                "times_s": [0.0, 0.001],
                "positions_m": np.stack([vertices, vertices]),
                "triangles": np.array([[0, 1, 2]]),
                "triangle_thickness_m": np.zeros(1),
            },
            device="cpu",
        )

    records = {"MV": material(0), "TV": material([0.05, 0, 0]), "PV": material([0.05, 0, 0])}
    reports = leaflet_domain_reports(boundary, left, right, records, [0.0, 0.001])
    assert all(row["shared_domain_supported"] for row in reports)
    records["PV"] = material(0)  # Inside the left heart, outside the owning pulmonary domain.
    reports = leaflet_domain_reports(boundary, left, right, records, [0.0])
    pv = next(row for row in reports if row["valve"] == "PV")
    assert pv["rejected_triangles"] == 1 and not pv["shared_domain_supported"]
    torch.testing.assert_close(
        _domain_surface(boundary, faces, right=True)(0.0),
        torch.tensor(points[faces] + [0.05, 0, 0]),
    )
    right.provenance.pop("pulmonary_trunk")
    right.provenance["pulmonary_port"]["mode"] = "disk"
    with pytest.raises(ValueError, match="pulmonary trunk domain"):
        leaflet_domain_reports(boundary, left, right, records, [0.0])


def test_hydraulic_porosity_skips_the_non_finite_first_area_sample():
    """The first row of a beat record has NaN shell areas: the open fraction must stay finite,
    holding the first valid sample's value before it (np.interp would give NaN there)."""
    vertices = torch.tensor(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]], dtype=torch.float64
    )
    history = SimpleNamespace(reference_vertices=vertices, triangles=np.array([[0, 1, 2]]))
    sheet = 0.5 * 0.01 * 0.01
    areas = [float("nan"), 0.2 * sheet, 0.4 * sheet, 0.4 * sheet]

    class Beat:
        def iter_arrays(self, fields):
            assert fields == ["shell_mitral_area_m2"]
            for index, area in enumerate(areas):
                yield {"time_s": 0.002 * (index + 1), "shell_mitral_area_m2": area}

    phi = _hydraulic_porosity(Beat(), {"MV": history}, 1.0)["MV"]
    assert phi(0.002) == pytest.approx(0.2)  # the NaN row: first valid value held
    assert phi(0.003) == pytest.approx(0.2)
    assert phi(0.005) == pytest.approx(0.3)  # linear between the valid samples
    assert phi(0.0) == pytest.approx(0.2)
    assert np.isfinite([phi(t) for t in np.linspace(0.0, 0.01, 11)]).all()
    assert _hydraulic_porosity(Beat(), {"MV": history}, 2.0)["MV"](0.006) == pytest.approx(0.8)


def test_hydraulic_porosity_default_is_one_where_penalty_bands_exist():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    required = ["--source", "source", "--output", "output"]
    bands = [*required, "--leaflet-directory", "leaflets", "--leaflet-treatment", "penalty"]
    assert resolve_hydraulic_porosity(parser.parse_args(bands)) == 1.0
    explicit = parser.parse_args([*bands, "--leaflet-hydraulic-porosity", "0"])
    assert resolve_hydraulic_porosity(explicit) == 0.0
    assert resolve_hydraulic_porosity(parser.parse_args(required)) == 0.0  # no leaflets
    constraint = [*required, "--leaflet-directory", "leaflets"]  # the constraint-row reference
    assert resolve_hydraulic_porosity(parser.parse_args(constraint)) == 0.0
    for argv in (
        [*constraint, "--leaflet-hydraulic-porosity", "1"],
        [*required, "--leaflet-hydraulic-porosity", "1"],
    ):
        with pytest.raises(ValueError, match="needs --leaflet-directory"):
            resolve_hydraulic_porosity(parser.parse_args(argv))
    with pytest.raises(ValueError, match="not negative"):
        resolve_hydraulic_porosity(
            parser.parse_args([*bands, "--leaflet-hydraulic-porosity", "-1"])
        )


def test_coronary_venous_share_default_resolution_and_validation():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    required = ["--source", "source", "--output", "output"]
    default = parser.parse_args(required)
    assert resolve_coronary_venous_share(default) == CORONARY_VENOUS_SHARE == 0.05
    assert vars(default)["coronary_venous_share"] == 0.05  # recorded in metrics `arguments`
    explicit = parser.parse_args([*required, "--coronary-venous-share", "0.08"])
    assert (
        resolve_coronary_venous_share(explicit) == vars(explicit)["coronary_venous_share"] == 0.08
    )
    for bad in ("-0.01", "1.01", "nan"):
        with pytest.raises(ValueError, match="fraction in"):
            resolve_coronary_venous_share(
                parser.parse_args([*required, "--coronary-venous-share", bad])
            )
