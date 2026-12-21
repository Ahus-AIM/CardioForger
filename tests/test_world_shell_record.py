"""Typed WORLD export copies solved states and rejects false/mixed source history."""

import copy
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.core.beat_record import (
    MANIFEST,
    BeatRecord,
    BeatRecordWriter,
    ShellRegistrar,
    open_writer_for_run,
)
from cardioforger.core.world_shell_record import (
    VALVES,
    WorldShellRecordStatic,
    WorldShellSnapshot,
    WorldValveState,
    WorldValveStatic,
    from_static_arrays,
    pack_snapshot,
    static_arrays,
)

NODES = 12


def bundle_fixture():
    valves = {}
    for i, name in enumerate(VALVES):
        reference = np.array([[1.0, 2, 3], [1.001, 2, 3], [1.0, 2.001, 3]]) + i
        anchors = (
            np.array([[1.0, 2.0, 2.0]]) + i if name in ("mitral", "tricuspid") else np.zeros((0, 3))
        )
        h = np.array([0.00035, 0.00045, 0.000525]) if name == "pulmonary" else np.full(3, 0.00045)
        geometry = {
            "reference_vertices_m": reference,
            "triangles": np.array([[0, 1, 2]]),
            "leaflet": np.array([0]),
            "fixed": np.array([True, False, False]),
            "triangle_thickness_m": np.array([h.mean()]),
            "vertex_thickness_m": h,
            "nodal_mass_kg": np.full(3, 1e-6),
            "chords": np.array([[2, 0]]) if len(anchors) else np.zeros((0, 2), int),
            "chord_anchors_m": anchors,
            "chord_rest_m": np.array([1.0]) if len(anchors) else np.zeros(0),
        }
        wall = {
            "reference_world_vertices_m": np.eye(4, 3),
            "source_node_ids": np.arange(4),
            "boundary_triangles": np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
            "physical_face_mask": np.array([True, True, True, False]),
            "boundary_group_ids": np.array([0, 0, 0, 2]),
            "boundary_source_triangle_ids": np.arange(4),
        }
        valves[name] = WorldValveStatic(
            geometry,
            wall,
            f"prepared-{name}",
            {"material": {"c0_pa": 67000}, "options": {"dt_s": 2e-6}},
            {
                "kind": "experimental-phase-fork",
                "source_time_s": 0.536,
                "preconditioning_elapsed_s": 0.005,
                "actual_q1_shell_history": False,
            },
            reference + np.array([0.0, 0.002, 0.003]),
            np.full_like(reference, 0.01),
            {
                "role": "reference-scaffold-only",
                "vertices_world_m": reference + 100,
                "triangles": np.array([[0, 1, 2]]),
            },
        )
    return WorldShellRecordStatic("case-id", "prepared-cohort", "cohort-epoch", NODES, valves)


def heart(step):
    from test_beat_record import heart_arrays

    return heart_arrays(step, np.random.default_rng(23 + step))


def snapshot(bundle, source, time, epoch, *, initial=False):
    begin = None if initial else time - 0.001
    states = {}
    for i, name in enumerate(VALVES):
        entry = bundle.valves[name]
        a = entry.geometry["chord_anchors_m"]
        states[name] = WorldValveState(
            entry.phase_initial_vertices_world_m + time * 0.01,
            np.full_like(entry.phase_initial_vertices_world_m, 0.02 + i),
            a + time,
            np.full_like(a, 0.3),
            source[entry.native_wall["source_node_ids"]].copy(),
            (i + 1) * 1e-4,
            1000.0 + i,
            time,
            time,
            time,
            time,
            epoch,
            bundle.source_epoch_id,
            None if initial else (i + 1) * 1e-4 - 1e-6,
            None if initial else begin,
            None if initial else -100.0 - i,
            None if initial else begin,
        )
    return WorldShellSnapshot(
        time,
        time,
        epoch,
        bundle.source_epoch_id,
        bundle.case_identity,
        bundle.prepared_identity,
        states,
        initial,
        begin,
    )


def writer(path, bundle):
    from test_beat_record import static_arrays as heart_static

    static = heart_static()
    static["mesh_triangles"] = bundle.valves["aortic"].native_wall["boundary_triangles"]
    return BeatRecordWriter(
        path,
        chunk_steps=2,
        static_arrays=static,
        world_shells=bundle,
        provenance={"case_npz_sha256": bundle.case_identity},
    )


def write_world(path, bundle, *, split=False):
    expected = []
    with_writer = writer(path, bundle)
    for i, (time, epoch) in enumerate(((0.536, 100), (0.540, 104), (0.550, 114))):
        arrays = heart(i)
        s = snapshot(bundle, arrays["position"], time, epoch, initial=i == 0)
        with_writer.append(time, arrays, shell=s, initial=i == 0)
        expected.append((arrays, s))
        if split and i == 1:
            with_writer.flush()
    with_writer.close()
    return expected


def test_static_round_trip_keeps_world_rest_phase_prestress_native_wall_and_scaffold_separate():
    bundle = bundle_fixture()
    arrays, metadata = static_arrays(bundle)
    loaded, restored = from_static_arrays(arrays)
    assert restored == metadata
    for name in VALVES:
        old, new = bundle.valves[name], loaded.valves[name]
        np.testing.assert_array_equal(
            old.geometry["reference_vertices_m"], new.geometry["reference_vertices_m"]
        )
        np.testing.assert_array_equal(
            old.phase_initial_vertices_world_m, new.phase_initial_vertices_world_m
        )
        assert not np.array_equal(
            new.phase_initial_vertices_world_m, new.geometry["reference_vertices_m"]
        )
        np.testing.assert_array_equal(
            old.geometry["vertex_thickness_m"], new.geometry["vertex_thickness_m"]
        )
        assert new.reference_cage["role"] == "reference-scaffold-only"


def test_world_writer_reader_never_registers_or_postwarps_solved_bodies(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("WORLD must not call legacy registration")

    monkeypatch.setattr(ShellRegistrar, "register", forbidden)
    bundle = bundle_fixture()
    expected = write_world(tmp_path / "world", bundle)
    record = BeatRecord.open(tmp_path / "world")
    assert len(record) == 3
    for i, (source, s) in enumerate(expected):
        frame = record.frame(i)
        typed = record.world_shell_snapshot(i)
        assert frame.reduced_valves == {}
        assert typed.accepted_epoch == s.accepted_epoch
        for name in VALVES:
            state = s.valves[name]
            static = record.static.shells[name]
            np.testing.assert_array_equal(
                getattr(frame, f"shell_{name}_position_m"), state.position_world_m
            )
            np.testing.assert_array_equal(
                getattr(frame, f"shell_{name}_velocity_m_s"), state.velocity_world_m_s
            )
            np.testing.assert_array_equal(
                record.native_wall_world_positions(i, name), source["position"][:4]
            )
            np.testing.assert_array_equal(
                static.reference_vertices_m, bundle.valves[name].geometry["reference_vertices_m"]
            )
            assert static.coordinate_system == "world" and static.root == {}
            assert static.reference_cage["role"] == "reference-scaffold-only"
            assert typed.valves[name].current_pressure_pa == 1000.0 + VALVES.index(name)
            assert getattr(frame, f"shell_{name}_area_m2") == state.measured_area_m2
            if i:
                assert getattr(frame, f"shell_{name}_pressure_pa") == state.applied_pressure_pa
            else:
                assert np.isnan(getattr(frame, f"shell_{name}_pressure_pa"))
                assert (
                    typed.interval_start_s is None
                    and typed.valves[name].applied_pressure_pa is None
                )
        assert frame.shell_aortic_root_position_m is None
        assert frame.shell_pulmonary_root_position_m is None
    np.testing.assert_array_equal(
        record.frame(1).shell_mitral_chord_anchor_m,
        expected[1][1].valves["mitral"].chord_anchor_world_m,
    )
    assert record.series("shell_pulmonary_area_m2").shape == (3,)


@pytest.mark.parametrize(
    "bad",
    [
        "held",
        "missing_PV",
        "PVclock",
        "PVepoch",
        "wall",
        "case",
        "initial_interval",
        "initial_history",
        "prepared",
        "cohort",
        "PVsource_epoch",
        "nonfinite_pressure",
    ],
)
def test_malformed_or_mixed_four_valve_source_packet_is_refused(bad):
    b = bundle_fixture()
    source = heart(0)["position"]
    s = snapshot(b, source, 0.536, 100, initial=True)
    if bad == "held":
        s = replace(s, clock_kind="held-source-component", source_heart_time_s=0.531)
    elif bad == "missing_PV":
        s = replace(s, valves={k: v for k, v in s.valves.items() if k != "pulmonary"})
    elif bad == "case":
        s = replace(s, case_identity="wrong-case")
    elif bad == "prepared":
        s = replace(s, prepared_identity="wrong-preparation")
    elif bad == "cohort":
        s = replace(s, source_epoch_id="another-phase")
    elif bad == "initial_interval":
        s = replace(s, interval_start_s=0.535)
    else:
        values = dict(s.valves)
        pv = values["pulmonary"]
        if bad == "PVclock":
            pv = replace(pv, support_time_s=0.535)
        elif bad == "PVepoch":
            pv = replace(pv, accepted_epoch=99)
        elif bad == "wall":
            pv = replace(pv, native_wall_position_world_m=pv.native_wall_position_world_m + 0.0001)
        elif bad == "PVsource_epoch":
            pv = replace(pv, source_epoch_id="wrong-PV-phase")
        elif bad == "nonfinite_pressure":
            pv = replace(pv, current_pressure_pa=float("nan"))
        else:
            pv = replace(pv, used_area_m2=1e-4)
        values["pulmonary"] = pv
        s = replace(s, valves=values)
    with pytest.raises(ValueError):
        pack_snapshot(b, s, source, time_s=0.536, initial=True)


def test_export_epoch_gaps_are_allowed_but_reordered_epochs_and_false_load_clocks_are_not():
    b = bundle_fixture()
    source = heart(1)["position"]
    s = snapshot(b, source, 0.550, 114)
    pack_snapshot(
        b, s, source, time_s=0.550, initial=False, previous_time=0.540, previous_epoch=104
    )
    with pytest.raises(ValueError, match="epochs"):
        pack_snapshot(
            b,
            replace(s, accepted_epoch=104),
            source,
            time_s=0.550,
            initial=False,
            previous_time=0.540,
            previous_epoch=104,
        )
    states = dict(s.valves)
    states["pulmonary"] = replace(states["pulmonary"], applied_pressure_time_s=0.550)
    with pytest.raises(ValueError, match="interval clocks"):
        pack_snapshot(b, replace(s, valves=states), source, time_s=0.550, initial=False)


def test_resume_initial_is_explicit_and_does_not_fabricate_an_accepted_row(tmp_path):
    b = bundle_fixture()
    write_world(tmp_path / "world", b)
    w = writer(tmp_path / "world", b)
    arrays = heart(2)
    s = snapshot(b, arrays["position"], 0.550, 114, initial=True)
    altered = dict(s.valves)
    altered["pulmonary"] = replace(
        altered["pulmonary"], position_world_m=altered["pulmonary"].position_world_m + 0.001
    )
    with pytest.raises(ValueError, match="recorded physical state"):
        w.append(0.550, arrays, shell=replace(s, valves=altered), initial=True)
    w.append(0.550, arrays, shell=s, initial=True)
    assert w.skipped_duplicate_times == 1
    arrays = heart(3)
    s = snapshot(b, arrays["position"], 0.553, 117)
    w.append(0.553, arrays, shell=s)
    w.close()
    assert len(BeatRecord.open(tmp_path / "world")) == 4
    with pytest.raises(ValueError, match="protocols"):
        BeatRecordWriter(tmp_path / "world", static_arrays={})
    changed = copy.deepcopy(b)
    changed.valves["aortic"].phase_initial_vertices_world_m[0, 0] += 0.001
    with pytest.raises(ValueError, match="initialization"):
        writer(tmp_path / "world", changed)


@pytest.mark.parametrize("bad", ["PVclock", "missingPV", "heldkind", "marker"])
def test_unified_replay_rejects_corrupt_world_protocol_even_for_subset_reads(tmp_path, bad):
    b = bundle_fixture()
    write_world(tmp_path / "world", b)
    manifest_path = tmp_path / "world" / MANIFEST
    manifest = json.loads(manifest_path.read_text())
    if bad == "marker":
        del manifest["world_shell_protocol"]
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="marker"):
            BeatRecord.open(tmp_path / "world")
        return
    path = tmp_path / "world" / manifest["chunks"][0]["file"]
    with np.load(path) as saved:
        arrays = {k: saved[k] for k in saved.files}
    if bad == "PVclock":
        arrays["shell_pulmonary_support_time_s"][1] -= 0.001
    elif bad == "missingPV":
        del arrays["shell_pulmonary_position_m"]
    else:
        arrays["world_shell_clock_kind"][1] = "held-source"
    np.savez(path, **arrays)
    record = BeatRecord.open(tmp_path / "world")
    with pytest.raises(ValueError):
        list(record.iter_arrays(["shell_aortic_position_m"]))


def test_open_writer_uses_explicit_world_producer_and_checks_actual_case_identity(
    tmp_path, monkeypatch
):
    from test_beat_record import static_arrays as heart_static

    from cardioforger.core import beat_record

    case = tmp_path / "case"
    case.mkdir()
    (case / "case.npz").write_bytes(b"exact case bytes")
    b = replace(bundle_fixture(), case_identity=hashlib.sha256(b"exact case bytes").hexdigest())
    producer = SimpleNamespace(world_record_static=lambda: b, export_snapshot=lambda: None)
    heart_model = SimpleNamespace(coarse_flow=SimpleNamespace(area_override=producer))
    static = heart_static()
    static["mesh_triangles"] = b.valves["aortic"].native_wall["boundary_triangles"]
    monkeypatch.setattr(beat_record, "_static_mesh", lambda _: (static, {}))

    def forbidden(*args, **kwargs):
        raise AssertionError("WORLD must bypass ShellRegistrar")

    monkeypatch.setattr(ShellRegistrar, "from_override", forbidden)
    args = SimpleNamespace(
        case=case,
        output=tmp_path / "world",
        export_every=2,
        passive_valves=None,
        shell_aortic_root_registration="wall",
    )
    arrays = heart(0)
    state = SimpleNamespace(time_s=0.536)
    w = open_writer_for_run(args, heart_model, state, arrays, mechanical_dt_s=0.001)
    w.append(
        0.536, arrays, shell=snapshot(b, arrays["position"], 0.536, 100, initial=True), initial=True
    )
    w.close()
    assert BeatRecord.open(tmp_path / "world").frame(0).shell_pulmonary_position_m is not None
    producer.world_record_static = lambda: replace(b, case_identity="wrong-case")
    args.output = tmp_path / "wrong"
    with pytest.raises(ValueError, match="actual prepared heart case"):
        open_writer_for_run(args, heart_model, state, arrays, mechanical_dt_s=0.001)


def test_invented_ordinal_wall_face_ids_cannot_authenticate_wrong_source_faces(tmp_path):
    b = bundle_fixture()
    b.valves["pulmonary"].native_wall["boundary_source_triangle_ids"] = np.array([1, 0, 2, 3])
    with pytest.raises(ValueError, match="authenticated case rows"):
        writer(tmp_path / "wrong-faces", b)


def test_world_and_legacy_writer_inputs_are_mutually_exclusive(tmp_path):
    with pytest.raises(ValueError, match="mutually exclusive"):
        BeatRecordWriter(
            tmp_path / "mixed", static_arrays={}, registrar=object(), world_shells=bundle_fixture()
        )


def test_static_missing_fourth_valve_or_phase_rest_data_is_not_assumed_valid():
    b = bundle_fixture()
    missing = replace(b, valves={n: v for n, v in b.valves.items() if n != "pulmonary"})
    with pytest.raises(ValueError, match="exact four names"):
        static_arrays(missing)
    arrays, _ = static_arrays(b)
    del arrays["shell_pulmonary_phase_initial_vertices_world_m"]
    with pytest.raises(ValueError, match="arrays are missing"):
        from_static_arrays(arrays)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_world_point_arrays_keep_supported_actual_storage_dtype_losslessly(tmp_path, dtype):
    b = bundle_fixture()
    entries = {}
    for name, entry in b.valves.items():
        g = dict(entry.geometry)
        g["reference_vertices_m"] = g["reference_vertices_m"].astype(dtype)
        g["chord_anchors_m"] = g["chord_anchors_m"].astype(dtype)
        w = dict(entry.native_wall)
        w["reference_world_vertices_m"] = w["reference_world_vertices_m"].astype(dtype)
        entries[name] = replace(
            entry,
            geometry=g,
            native_wall=w,
            phase_initial_vertices_world_m=entry.phase_initial_vertices_world_m.astype(dtype),
            phase_initial_velocities_world_m_s=entry.phase_initial_velocities_world_m_s.astype(
                dtype
            ),
        )
    b = replace(b, valves=entries)
    arrays = heart(0)
    arrays["position"] = arrays["position"].astype(dtype)
    s = snapshot(b, arrays["position"], 0.536, 100, initial=True)
    states = {
        name: replace(
            v,
            position_world_m=v.position_world_m.astype(dtype),
            velocity_world_m_s=v.velocity_world_m_s.astype(dtype),
            chord_anchor_world_m=v.chord_anchor_world_m.astype(dtype),
            chord_anchor_velocity_world_m_s=v.chord_anchor_velocity_world_m_s.astype(dtype),
        )
        for name, v in s.valves.items()
    }
    s = replace(s, valves=states)
    w = writer(tmp_path / "dtype", b)
    w.append(0.536, arrays, shell=s, initial=True)
    w.close()
    record = BeatRecord.open(tmp_path / "dtype")
    for name in VALVES:
        actual = getattr(record.frame(0), f"shell_{name}_position_m")
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual, states[name].position_world_m)
        assert record.static.shells[name].reference_vertices_m.dtype == dtype
    assert record.world_shell_snapshot(0).valves["pulmonary"].current_pressure_pa == 1003.0
    assert record.world_shell_snapshot(0).pressure_clock_policy == "interval-start"


def test_nondefault_pressure_schema_cannot_silently_change_the_producer_load_policy():
    b = replace(bundle_fixture(), pressure_clock_policy="accepted-endpoint")
    with pytest.raises(ValueError, match="explicit physical configuration"):
        static_arrays(b)
    entries = {
        n: replace(
            v,
            physical_configuration={
                **v.physical_configuration,
                "applied_pressure_clock_policy": "accepted-endpoint",
            },
        )
        for n, v in b.valves.items()
    }
    b = replace(b, valves=entries)
    static_arrays(b)
    source = heart(1)["position"]
    s = snapshot(b, source, 0.540, 104)
    states = {n: replace(v, applied_pressure_time_s=0.540) for n, v in s.valves.items()}
    s = replace(s, valves=states, pressure_clock_policy="accepted-endpoint")
    step = pack_snapshot(b, s, source, time_s=0.540, initial=False)
    assert str(step["world_shell_pressure_clock_policy"]) == "accepted-endpoint"
    with pytest.raises(ValueError, match="identity/clocks"):
        pack_snapshot(
            b,
            replace(s, pressure_clock_policy="interval-start"),
            source,
            time_s=0.540,
            initial=False,
        )


def count_world_validations(monkeypatch):
    from cardioforger.core import world_shell_record

    calls = []
    original = world_shell_record.validate_stored_step

    def counted(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(world_shell_record, "validate_stored_step", counted)
    return calls


def replace_chunk_field(path, key, update):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    update(arrays[key])
    replacement = path.with_name("replacement.npz")
    np.savez(replacement, **arrays)
    replacement.replace(path)


def test_world_row_certificates_skip_repeated_full_state_validation(tmp_path, monkeypatch):
    write_world(tmp_path / "world", bundle_fixture(), split=True)
    record = BeatRecord.open(tmp_path / "world")
    calls = count_world_validations(monkeypatch)
    expected = record.series("shell_aortic_area_m2")
    assert len(calls) == 3
    for field in ("shell_pulmonary_area_m2", "shell_mitral_pressure_pa"):
        assert record.series(field).shape == (3,)
    record.frame(1)
    list(record.iter_arrays(["shell_aortic_position_m"]))
    first = record.world_shell_snapshot(1)
    first.valves["aortic"].position_world_m[:] = 0
    second = record.world_shell_snapshot(1)
    assert second.valves["aortic"].position_world_m.any()
    assert len(calls) == 3
    np.testing.assert_array_equal(record.series("shell_aortic_area_m2"), expected)
    assert len(record._cache.arrays["time_s"]) == 1  # only the last decoded chunk
    assert all(not a.flags.writeable for a in record._cache.arrays.values())
    assert len(record._cache._world_archives) == 2


def test_world_reload_requires_fresh_validation_and_rejects_changed_archive(tmp_path, monkeypatch):
    write_world(tmp_path / "world", bundle_fixture(), split=True)
    record = BeatRecord.open(tmp_path / "world")
    calls = count_world_validations(monkeypatch)
    record.frame(1)
    path = record.run / record.chunks[0]["file"]
    record._cache.invalidate(path)
    record.frame(1)
    assert len(calls) == 2
    replace_chunk_field(path, "shell_pulmonary_support_time_s", lambda a: a.__setitem__(1, -1))
    # The still-open immutable archive remains the old snapshot until reload.
    record.frame(1)
    record._cache.invalidate(path)
    for _ in range(2):
        with pytest.raises(ValueError):
            record.frame(1)
    assert len(calls) == 4  # failed validation never acquires a certificate
    with pytest.raises(ValueError):
        BeatRecord.open(record.run).frame(1)


def test_world_boundary_certificate_depends_on_previous_archive_generation(tmp_path):
    write_world(tmp_path / "world", bundle_fixture(), split=True)
    record = BeatRecord.open(tmp_path / "world")
    record.frame(2)
    previous = record.run / record.chunks[0]["file"]
    replace_chunk_field(previous, "world_shell_accepted_epoch", lambda a: a.__setitem__(1, 999))
    record._cache.invalidate(previous)
    with pytest.raises(ValueError):
        record.frame(2)


def test_world_archive_eviction_drops_row_certificates_and_keeps_one_decoded_chunk(tmp_path):
    write_world(tmp_path / "world", bundle_fixture(), split=True)
    record = BeatRecord.open(tmp_path / "world")
    record.frame(1)
    original = record.run / record.chunks[0]["file"]
    old_generation = record._cache._world_archives[original]["generation"]
    replace_chunk_field(original, "shell_pulmonary_support_time_s", lambda a: a.__setitem__(1, -1))
    for i in range(8):
        path = tmp_path / f"other-{i}.npz"
        np.savez(path, time_s=np.array([i]))
        record._cache.get(path, "time_s")
        assert len(record._cache._world_archives) <= 8
        assert set(record._cache.arrays) == {"time_s"}
    assert original not in record._cache._world_archives
    with pytest.raises(ValueError):
        record.frame(1)
    assert record._cache._world_archives[original]["generation"] is not old_generation
    record._cache.invalidate()
    assert not record._cache._world_archives
    assert record._cache.arrays == {}


def test_legacy_chunk_cache_still_keeps_one_archive_and_mutable_owned_arrays(tmp_path):
    from cardioforger.core.beat_record import _ChunkCache

    cache = _ChunkCache()
    previous = None
    for i in range(2):
        path = tmp_path / f"legacy-{i}.npz"
        np.savez(path, time_s=np.array([i]))
        # stored members are served as read-only memmaps; the loader copies the rows it returns
        assert np.array(cache.get(path, "time_s")).flags.writeable
        if i:
            assert previous.zip is None
        previous = cache.archive
    assert cache._world_archives is None


@pytest.mark.parametrize("target_ids", [[0, 0], [1, 0]])
def test_world_display_chords_keep_declared_shared_or_permuted_anchor_ids(tmp_path, target_ids):
    from cardioforger.core.beat_record import display_arrays

    b = bundle_fixture()
    entry = b.valves["mitral"]
    geometry = dict(entry.geometry)
    geometry["chords"] = np.column_stack(([1, 2], target_ids))
    geometry["chord_rest_m"] = np.ones(2)
    geometry["chord_anchors_m"] = np.array([[1.0, 2, 2], [3.0, 4, 4]])[: max(target_ids) + 1]
    valves = dict(b.valves)
    valves["mitral"] = replace(entry, geometry=geometry)
    b = replace(b, valves=valves)
    write_world(tmp_path / "world", b)
    record = BeatRecord.open(tmp_path / "world")
    frame = record.frame(1)
    source = display_arrays(frame, record.static)
    edges = source["valve_mitral_chord_edges"]
    np.testing.assert_array_equal(edges, np.column_stack(([1, 2], 3 + np.array(target_ids))))
    np.testing.assert_array_equal(
        source["valve_mitral_position_m"][edges[:, 1]],
        frame.shell_mitral_chord_anchor_m[target_ids],
    )
