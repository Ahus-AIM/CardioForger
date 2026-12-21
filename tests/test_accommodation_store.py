"""The stored accommodation of a model: the codec and the round trip through its two files."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vessel_graph_support import GraphBuilder, line

from cardioforger.anatomy import accommodation as ac
from cardioforger.anatomy import accommodation_entry as ae
from cardioforger.anatomy import accommodation_join as aj
from cardioforger.anatomy import accommodation_store as store
from cardioforger.anatomy.accommodation_fit import Built
from cardioforger.anatomy.vessel_layer import VesselLayer

DEVICE = "cuda:0"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def shifted_map(shift):
    lat = ac.Lattice.around(np.full(3, -30.0), np.full(3, 30.0), 3.0, 6.0)
    forward = torch.zeros((3, *lat.shape), device=DEVICE)
    forward[0] = shift
    inverse = -forward
    out = ac.Accommodation(lat, forward, inverse, ac.AccommodationSettings(), {"steps": 3}, DEVICE)
    out.visible_cells = torch.ones(lat.shape, dtype=torch.bool, device=DEVICE)
    return out


def grid(offset):
    values = torch.arange(8.0, device=DEVICE).reshape(2, 2, 2) + offset
    return ac.GridField(values, (-1.0, -2.0, -3.0), 20.0, DEVICE)


def port_join():
    return aj.PortJoin(
        name="svc", system=3, kind="artery", clip_path=np.arange(6.0).reshape(2, 3),
        clip_radius=np.array([1.0, 2.0]), clip_point=np.zeros(3), clip_normal=np.ones(3),
        far_point=np.ones(3), far_tangent=np.array([0.0, 0.0, 1.0]), far_radius=4.0,
        far_wall=1.0, cap_mm=0.0, blend_mm=2.5,
        record={"cut_station_mm": 7.0, "clearance_mm": float("inf")},
    )  # fmt: skip


def entry_plan():
    return ae.EntryPlan(
        name="pv_rs", system=2, clip_path=np.arange(6.0).reshape(2, 3),
        clip_radius=np.array([3.0, 3.5]), clip_point=np.zeros(3), clip_normal=np.ones(3),
        end_point=np.array([1.0, 2.0, 3.0]), end_tangent=np.array([0.0, 0.0, -1.0]),
        end_radius=4.0, record={"cut_station_mm": 9.0, "clearance_mm": float("inf")},
    )  # fmt: skip


def test_codec_keeps_arrays_tuples_non_finite_floats_and_the_plan_dataclasses():
    arrays = {}
    encoded = store._Encoder(arrays, "p")(
        {
            "join": port_join(),
            "entry": entry_plan(),
            "settings": aj.JoinSettings(),
            "n": np.int64(4),
            "k": [1, (2, 3)],
        }
    )
    text = json.dumps(encoded, allow_nan=False)
    decoded = store._decode(json.loads(text), arrays)
    got = decoded["join"]
    assert isinstance(got, aj.PortJoin) and got.record["clearance_mm"] == float("inf")
    np.testing.assert_array_equal(got.clip_path, port_join().clip_path)
    entry = decoded["entry"]
    assert isinstance(entry, ae.EntryPlan) and entry.record["clearance_mm"] == float("inf")
    np.testing.assert_array_equal(entry.end_point, [1.0, 2.0, 3.0])
    assert decoded["settings"] == aj.JoinSettings()  # the tuples of the settings stay tuples
    assert decoded["n"] == 4 and decoded["k"] == [1, (2, 3)]
    with pytest.raises(TypeError, match="cannot store"):
        store._Encoder({}, "p")(object())


def synthetic_built():
    b = GraphBuilder()
    b.add("v", "aorta", line([0, 0, -20], [0, 0, 30], 1.0), 3.0, 1.0)
    layer = VesselLayer(b.build(), None, device=DEVICE)
    rng = np.random.default_rng(2)
    d = rng.normal(size=(800, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    heart_level = grid(-30.0)
    anchors = torch.as_tensor((d[::5] * 52.0).astype(np.float32), device=DEVICE)
    rigid = grid(3.0)
    transform = ac.ChestMillimetres
    field = ac.FrameField(
        d * 20.0 / 1000.0, np.arange(len(d)), anchors, lambda p: heart_level.sample(p),
        transform, DEVICE, rigid=rigid,
    )  # fmt: skip
    plan = aj.JoinPlan({"svc": port_join()}, aj.JoinSettings(), grid(1.0))
    sections = [SimpleNamespace(name="aortic", rim_edges=np.array([[0, 1], [1, 2], [2, 0]]))]
    rims = SimpleNamespace(ports=SimpleNamespace(sections=sections), walls={"aortic": 1.5},
                           bands={"aortic": 0.0})  # fmt: skip
    frames = ac.AccommodationFrames(
        shifted_map(1.5), layer, 1.0, field, plan, rims, stage=shifted_map(-0.5)
    )
    entries = ae.EntryProvider(
        {"pv_rs": np.array([0, 1, 2])}, {"RA": np.array([[0, 1, 2]]), "LA": np.array([[1, 2, 3]])},
        transform, d * 20.0 / 1000.0, 3.0, DEVICE,
    )  # fmt: skip
    built = Built(frames, {"method": "accommodation", "ports": {"svc": {"x": 1.0}}}, rims,
                  entries, {"svc": 5.5}, heart_level, rigid, anchors)  # fmt: skip
    return built, layer, transform, d * 20.0 / 1000.0


def test_a_position_round_trips_through_its_two_files(tmp_path):
    built, layer, transform, source = synthetic_built()
    json_path, npz_path = store.save_position(tmp_path, "ct_mr", built)
    assert (json_path, npz_path) == store.files_of(tmp_path, "ct_mr")
    doc = json.loads(json_path.read_text())
    assert doc["format"] == store.FORMAT and doc["match_station_mm"] == {"svc": 5.5}
    loaded, _ = store.load_position(
        json_path, npz_path, layer=layer, transform=transform, source_positions_m=source,
        device=DEVICE,
    )  # fmt: skip
    for a, b in ((built.frames.map, loaded.map), (built.frames.stage.map, loaded.stage.map)):
        assert torch.equal(a.forward_field, b.forward_field)
        assert torch.equal(a.inverse_field, b.inverse_field)
        assert torch.equal(a.visible_cells, b.visible_cells)
        assert a.lattice == b.lattice and a.settings == b.settings and a.audit == b.audit
    assert loaded.joins.settings == built.frames.joins.settings
    np.testing.assert_array_equal(
        loaded.joins.ports["svc"].clip_path, built.frames.joins.ports["svc"].clip_path
    )
    assert loaded.joins.ports["svc"].record["clearance_mm"] == float("inf")
    assert torch.equal(loaded.joins.obstacle.values, built.frames.joins.obstacle.values)
    assert loaded.rims.walls == {"aortic": 1.5}
    assert loaded.entries.depth == 3.0
    np.testing.assert_array_equal(loaded.entries.ring_nodes["pv_rs"], [0, 1, 2])
    np.testing.assert_array_equal(loaded.entries.cavities["LA"], [[1, 2, 3]])
    np.testing.assert_array_equal(loaded.rims.ports.sections[0].rim_edges, [[0, 1], [1, 2], [2, 0]])
    # the per-frame field of the loaded frames is the field of the built ones
    frame = source + np.array([4.0, -3.0, 2.0]) / 1000.0
    p = torch.as_tensor(np.array([[18.0, 5.0, 3.0], [-20.0, 0.0, 0.0]], np.float32), device=DEVICE)
    a, b = built.frames.frames.at(frame), loaded.frames.at(frame)
    assert torch.allclose(a.pull_back(p), b.pull_back(p), atol=1e-4)
    np.testing.assert_array_equal(built.frames.frames.anchors, loaded.frames.anchors)


def test_a_document_of_another_format_is_refused(tmp_path):
    built, layer, transform, source = synthetic_built()
    json_path, npz_path = store.save_position(tmp_path, "us", built)
    doc = json.loads(json_path.read_text())
    doc["format"] = "other"
    json_path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="not an"):
        store.load_position(
            json_path, npz_path, layer=layer, transform=transform, source_positions_m=source,
            device=DEVICE,
        )  # fmt: skip


def test_plain_records_hold_json_values_only():
    got = store.plain({"a": np.float32(1.5), "b": [float("inf"), np.arange(2)], "c": (1, None)})
    assert got == {"a": 1.5, "b": ["inf", [0, 1]], "c": [1, None]}
    json.dumps(got, allow_nan=False)


def test_a_rigid_field_that_is_the_patients_own_is_read_from_the_asset(tmp_path):
    built, layer, transform, source = synthetic_built()
    built.rigid_of_patient = True
    patient = tmp_path / "patient"
    patient.mkdir()
    values = built.rigid.values.cpu().numpy() - 5.0  # negative inside rigid tissue: clamped to 0
    (patient / "patient.json").write_text(
        json.dumps({"rigid_origin_mm": list(built.rigid.origin), "rigid_spacing_mm": 20.0})
    )
    np.savez(patient / "patient.npz", rigid_distance=values.astype(np.float16))
    json_path, npz_path = store.save_position(tmp_path, "us", built)
    with np.load(npz_path) as z:
        assert not any(k.endswith("/rigid") for k in z.files)  # nothing of it is copied
    with pytest.raises(ValueError, match="chest asset"):
        store.load_position(json_path, npz_path, layer=layer, transform=transform,
                            source_positions_m=source, device=DEVICE)  # fmt: skip
    loaded, _ = store.load_position(
        json_path, npz_path, layer=layer, transform=transform, source_positions_m=source,
        patient_directory=patient, device=DEVICE,
    )  # fmt: skip
    np.testing.assert_array_equal(
        loaded.frames.rigid.values.cpu().numpy(), np.maximum(values, 0.0).astype(np.float32)
    )
