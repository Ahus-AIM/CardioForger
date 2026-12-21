"""heart_scale: a derived, isotropically scaled heart (case + layout-3 record), no re-solve."""

import hashlib
import json
import re

import numpy as np
import pytest

from cardioforger.anatomy.chest_mesh import case_fingerprint
from cardioforger.components.chest_fit import heart_scale as hs
from cardioforger.core import record_zarr
from cardioforger.core.beat_record import (
    COORDINATE_SYSTEM,
    MANIFEST,
    BeatRecord,
    BeatRecordWriter,
    source_digests,
)

NODES, CELLS, STEPS, SHELL = 10, 6, 9, 5


def write_case(directory, rng):
    directory.mkdir(parents=True)
    position = rng.normal(size=(NODES, 3)) * 0.03
    triangles = rng.integers(0, NODES, size=(8, 3))
    case = {
        "nodes": position + 1e-3,
        "original_nodes": position + 2e-3,
        "initial_position": position,
        "cells": rng.integers(0, NODES, size=(CELLS, 4)),
        "gradient": rng.normal(size=(CELLS, 4, 3)) * 100,
        "original_gradient": rng.normal(size=(CELLS, 4, 3)) * 100,
        "volume": rng.random(CELLS) * 1e-9,
        "original_volume": rng.random(CELLS) * 1e-9,
        "basis": rng.normal(size=(CELLS, 3, 3)),
        "original_basis": rng.normal(size=(CELLS, 3, 3)),
        "parameters": np.column_stack(
            [rng.random((CELLS, 10)), np.full(CELLS, 30.0), rng.random(CELLS)]
        ),
        "fixed": rng.random((NODES, 3)) < 0.5,
        "triangles": triangles,
        "surface_ids": np.array([130, 131, 132, 133, 160, 160, 131, 161]),
    }
    np.savez(directory / "case.npz", **case)
    (directory / "case.json").write_text(json.dumps({"units": "metres"}))
    return case


def write_run(directory, case_dir, rng):
    writer = BeatRecordWriter(
        directory,
        chunk_steps=4,
        static_arrays={
            "coordinate_system": np.str_(COORDINATE_SYSTEM),
            "mesh_node_count": np.int64(NODES),
            "shell_mitral_reference_vertices_m": rng.normal(size=(SHELL, 3)) * 0.01,
            "shell_mitral_triangles": np.array([[0, 1, 2], [2, 3, 4]]),
            "shell_mitral_leaflet": np.array([0, 1]),
            "shell_mitral_fixed": np.array([True, False, False, False, True]),
            "shell_mitral_chords": np.array([[1, 0]]),
            "shell_mitral_chord_anchors_m": rng.normal(size=(1, 3)) * 0.01,
            "shell_mitral_chord_rest_m": np.array([0.02]),
            "shell_mitral_triangle_thickness_m": np.array([4e-4, 5e-4], np.float32),
        },
        provenance={
            "case_npz_sha256": hashlib.sha256((case_dir / "case.npz").read_bytes()).hexdigest()
        },
        cadence={
            "export_every_steps": 2,
            "mechanical_dt_seconds": 0.001,
            "export_interval_s": 0.002,
        },
        record_detail="economic",
    )
    steps = []
    for k in range(STEPS):
        arrays = {
            "position": (rng.normal(size=(NODES, 3)) * 0.03 + 0.001 * k).astype(np.float32),
            "velocity": rng.normal(size=(NODES, 3)).astype(np.float32),
            "stretch": 1 + 0.1 * rng.random(CELLS),
            "tension_pa": 1e4 * rng.random(CELLS),
            "pressure_mmhg_lv_ra_rv_la": rng.random(4) * 100,
            "circulation": rng.random(17),
            "fluid_flow_m3_s_av_mv_pv": rng.normal(size=3) * 1e-4,
            "fluid_kinetic_energy_j": rng.random(2) * 1e-3,
            "fluid_LV_potential_coefficients": rng.normal(size=15),
        }
        extra = {
            "shell_valid": np.bool_(True),
            "shell_mitral_position_m": rng.normal(size=(SHELL, 3)) * 0.01,
            "shell_mitral_chord_anchor_m": rng.normal(size=(1, 3)) * 0.01,
            "shell_mitral_area_m2": np.float64(rng.random() * 1e-4),
            "shell_mitral_pressure_pa": np.float64(rng.random() * 1e3),
        }
        writer.append(0.002 * (k + 1), arrays, extra=extra, initial=k == 0)
        steps.append({**arrays, **extra})
    writer.close()
    return steps


@pytest.fixture
def source(tmp_path):
    rng = np.random.default_rng(3)
    case = write_case(tmp_path / "case", rng)
    write_run(tmp_path / "run", tmp_path / "case", rng)
    return tmp_path, case


def test_scale_one_and_invalid_scales_are_refused(source, tmp_path):
    root, _ = source
    for bad in (1.0, 0.0, -0.5, float("nan")):
        with pytest.raises(ValueError):
            hs.heart_scale(root / "case", root / "run", bad, tmp_path / "out")
    with pytest.raises(ValueError, match="scale 1 uses the original case and run"):
        hs.validate_scale(1.0)
    assert not (tmp_path / "out").exists()


def test_case_composition_fixes_the_centroid_and_scales_distances(source):
    root, case = source
    s = 0.8
    record = hs.heart_scale(root / "case", root / "run", s, root / "out")
    with np.load(root / "out/mechanics/case.npz") as z:
        derived = {k: z[k] for k in z.files}
    c = np.asarray(record["centroid_m"])
    cavity = np.unique(case["triangles"][np.isin(case["surface_ids"], hs.CAVITY_SURFACES)])
    assert np.allclose(c, case["initial_position"][cavity].mean(0), rtol=0, atol=1e-15)
    assert np.allclose(derived["initial_position"][cavity].mean(0), c, rtol=0, atol=1e-15)
    for key in ("nodes", "original_nodes", "initial_position"):
        assert np.allclose(derived[key] - c, s * (case[key] - c), rtol=0, atol=1e-15)
    x, y = case["initial_position"], derived["initial_position"]
    d0 = np.linalg.norm(x[:, None] - x[None], axis=-1)
    d1 = np.linalg.norm(y[:, None] - y[None], axis=-1)
    assert np.allclose(d1, s * d0, rtol=1e-12, atol=1e-15)
    assert np.allclose(derived["volume"], s**3 * case["volume"], rtol=1e-12, atol=0)
    assert np.allclose(derived["gradient"], case["gradient"] / s, rtol=1e-12, atol=0)
    for key in ("basis", "parameters", "cells", "triangles", "surface_ids", "fixed"):
        assert np.array_equal(derived[key], case[key])
    assert record["case"]["case_fingerprint"] == case_fingerprint(derived)
    assert record["case"]["case_fingerprint"] != case_fingerprint(case)
    assert hs.STATEMENT in (root / "out/heart-scale.json").read_text()


def test_quantised_re_encode_is_an_exact_affine_update(source):
    root, _ = source
    s = 0.7
    record = hs.heart_scale(root / "case", root / "run", s, root / "out")
    c = np.asarray(record["centroid_m"])
    a, b = BeatRecord.open(root / "run"), BeatRecord.open(root / "out/run")
    for chunk_a, chunk_b in zip(a.chunks, b.chunks, strict=True):
        for name in ("position", "velocity"):
            ga, gb = (
                record_zarr.ZarrChunk(r.run / ch["file"]) for r, ch in ((a, chunk_a), (b, chunk_b))
            )
            qa, qb = ga.array(name).all(), gb.array(name).all()
            assert np.array_equal(qa, qb)  # integers untouched
            sa, oa = (np.asarray(ga.attributes(name)[k]) for k in ("scale", "offset"))
            sb, ob = (np.asarray(gb.attributes(name)[k]) for k in ("scale", "offset"))
            expected = c + s * (oa - c) if name == "position" else s * oa
            assert np.allclose(sb, s * sa, rtol=1e-15, atol=0)
            assert np.allclose(ob, expected, rtol=1e-15, atol=1e-18)
            assert chunk_b["arrays"][name]["scale"] == sb.tolist()
            assert chunk_b["arrays"][name]["offset"] == ob.tolist()
            # exact in float64: x' = q s' + o' = c + s (x - c)
            xa, xb = qa * sa + oa, qb * sb + ob
            mapped = c + s * (xa - c) if name == "position" else s * xa
            assert np.allclose(xb, mapped, rtol=0, atol=1e-15)
    for index in (0, len(a) - 1):
        fa, fb = a.frame(index), b.frame(index)
        allowance = b.position_quantisation_allowance_m
        assert np.abs((fb.position - c) - s * (fa.position - c)).max() <= allowance
        assert np.allclose(fb.velocity, s * fa.velocity, rtol=1e-6, atol=1e-7)
        assert np.allclose(fb.shell_mitral_position_m - c, s * (fa.shell_mitral_position_m - c))
        assert np.isclose(fb.shell_mitral_area_m2, s**2 * fa.shell_mitral_area_m2)
        assert np.allclose(fb.fluid_flow_m3_s_av_mv_pv, s**3 * fa.fluid_flow_m3_s_av_mv_pv)
        assert np.allclose(fb.fluid_kinetic_energy_j, s**5 * fa.fluid_kinetic_energy_j)
        for same in ("stretch", "tension_pa", "pressure_mmhg_lv_ra_rv_la"):
            assert np.array_equal(getattr(fa, same), getattr(fb, same))
        powers = np.asarray(hs.CIRCULATION_POWERS, float)
        assert np.allclose(fb.circulation, fa.circulation * s**powers, rtol=1e-12)
        assert fb.shell_mitral_pressure_pa == fa.shell_mitral_pressure_pa
        assert fb.fluid_LV_potential_coefficients is None  # left out of the derived dataset
    with pytest.raises(KeyError, match=r"heart-scale 0\.7 derived dataset"):
        b.series("fluid_LV_potential_coefficients")
    shell_a, shell_b = a.static.shells["mitral"], b.static.shells["mitral"]
    assert np.allclose(shell_b.reference_vertices_m, s * shell_a.reference_vertices_m)
    assert np.allclose(shell_b.triangle_thickness_m, s * shell_a.triangle_thickness_m)
    assert np.allclose(shell_b.chord_rest_m, s * shell_a.chord_rest_m)


def test_manifest_hashes_and_bytes_are_consistent_after_scaling(source):
    root, _ = source
    record = hs.heart_scale(root / "case", root / "run", 1.15, root / "out")
    run = root / "out/run"
    manifest = json.loads((run / MANIFEST).read_text())
    record_ = BeatRecord.open(run)
    digests = source_digests(record_, run)  # raises on any chunk sha256 mismatch
    assert len(digests) == len(manifest["chunks"]) + 1
    for chunk in manifest["chunks"]:
        sha, size = record_zarr._tree_digest(run / chunk["file"])
        assert (chunk["sha256"], chunk["bytes"]) == (sha, size)
        for name, info in chunk["arrays"].items():
            files = [f for f in (run / chunk["file"] / name).rglob("*") if f.is_file()]
            assert info["bytes"] == sum(f.stat().st_size for f in files)
        assert "fluid_LV_potential_coefficients" not in chunk["arrays"]
    assert (
        hashlib.sha256((run / "beat-static.npz").read_bytes()).hexdigest()
        == (manifest["static"]["sha256"])
    )
    case_sha = hashlib.sha256((root / "out/mechanics/case.npz").read_bytes()).hexdigest()
    assert manifest["provenance"]["case_npz_sha256"] == case_sha
    assert "fluid_LV_potential_coefficients" not in manifest["arrays"]
    assert "fluid_LV_potential_coefficients" in manifest["dropped_arrays"]
    assert manifest["heart_scale"]["statement"] == hs.STATEMENT
    dropped = record["run"]["dropped"]
    assert "record.zarr/c*/fluid_LV_potential_coefficients" in dropped
    assert not any(p.name.startswith("checkpoint") for p in run.iterdir())
    assert record["untouched_files"]["hardlink"] + record["untouched_files"]["copy"] > 0
    with pytest.raises(FileExistsError):
        hs.heart_scale(root / "case", root / "run", 1.15, root / "out")


def test_write_like_round_trips_through_the_reader_and_zarr(tmp_path):
    import zarr

    from cardioforger.core.record_zarr import FastArray

    group = zarr.open_group(tmp_path / "g", mode="w", zarr_format=3)
    values = np.arange(23 * 4 * 3, dtype=np.float64).reshape(23, 4, 3)
    record_zarr._store_array(group, "a", values, 3, None, 10)
    hs.write_like(tmp_path / "g/a", tmp_path / "h/a", values * 2)
    assert np.array_equal(FastArray(tmp_path / "h/a").all(), values * 2)
    assert np.array_equal(zarr.open_array(tmp_path / "h/a", mode="r")[...], values * 2)


def test_circulation_volumes_and_flows_scale_by_s_cubed_and_valve_states_do_not():
    from cardioforger.coupling.circulation import STATE_NAMES

    rule = hs.chunk_rule("circulation")
    assert len(rule) == len(STATE_NAMES)
    state = np.arange(1.0, 18.0)[None].repeat(2, 0)
    scaled = hs.apply(rule, state, 0.8, np.zeros(3))
    for i, name in enumerate(STATE_NAMES):
        expected = 1.0 if name.endswith("ValveState") else 0.8**3
        assert scaled[0, i] == pytest.approx(state[0, i] * expected)


def test_flow_replay_arrays_scale_like_the_run():
    rule = hs.replay_rule
    for name in ("velocity_q", "mask_bits", "clock_ms", "time_s", "crop_lower_index"):
        assert rule(name) == "keep"
    for name in ("velocity_scale", "velocity_offset", "leaflet_MV_velocity_m_s"):
        assert rule(name) == "velocity"
    for name in (
        "origin_m",
        "source_position_m",
        "right_source_position_m",
        "leaflet_AV_position_m",
    ):
        assert rule(name) == "affine"
    assert rule("spacing_m") == 1
    assert rule("pressure_unknown") == "drop"


def test_circulation_settings_keep_pressures_under_the_similarity():
    text = (
        "<Other><SysArtCompli> 9.0 </SysArtCompli></Other>\n<Circ_1>\n"
        "<SysArtCompli>  2.5  </SysArtCompli><SysArtVolumeUnstr>800.0</SysArtVolumeUnstr>\n"
        "<SysVenResist>0.03</SysVenResist><RavValveAreaRef>15.0</RavValveAreaRef>\n"
        "<TotalVolume>5500.0</TotalVolume><LavFlow>100.0</LavFlow>\n"
        "<BloodDensity>0.000795</BloodDensity><RavValveRateOpening>20.0</RavValveRateOpening>\n"
        "</Circ_1>"
    )
    out, powers = hs.scale_settings(text, 0.5)
    values = dict(re.findall(r"<(\w+)>\s*([-+0-9.eE]+)\s*</\1>", out.split("<Circ_1>")[1]))
    assert float(values["SysArtCompli"]) == 2.5 / 8 and float(values["SysArtVolumeUnstr"]) == 100
    assert float(values["SysVenResist"]) == 0.03 * 8 and float(values["RavValveAreaRef"]) == 3.75
    assert float(values["TotalVolume"]) == 687.5 and float(values["LavFlow"]) == 12.5
    assert values["BloodDensity"] == "0.000795" and values["RavValveRateOpening"] == "20.0"
    assert "<SysArtCompli> 9.0 </SysArtCompli>" in out  # outside Circ_1: unchanged
    assert powers["SysVenResist"] == -3 and "BloodDensity" not in powers


def test_left_heart_replay_provenance_has_nothing_to_repoint_on_the_right(tmp_path):
    from cardioforger.components.chest_fit.heart_scale import replay_provenance

    metrics = {
        "source_provenance": {"keep": 1, "source_boundary_sha256": "x"},
        "right_heart_provenance": None,
    }
    record = {"case": {"case_npz_sha256": "abc"}}
    derived = replay_provenance(
        metrics, tmp_path / "run", tmp_path / "case.npz", record, {"f": "h"}
    )
    assert list(derived) == ["source_provenance"]
    assert derived["source_provenance"]["keep"] == 1
    assert "source_boundary_sha256" not in derived["source_provenance"]
    assert derived["source_provenance"]["source_case_sha256"] == "abc"
    both = replay_provenance(
        {**metrics, "right_heart_provenance": {"keep": 2}}, tmp_path, tmp_path, record, {}
    )
    assert list(both) == ["source_provenance", "right_heart_provenance"]
