"""The fit's side of the accommodation seam: the fields of ``PositionInputs`` from loaded data."""

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.anatomy import accommodation_inputs as AI
from cardioforger.anatomy import native_ports as npt
from cardioforger.anatomy.chest_asset import ChestAsset


def fake_case():
    frames = [np.full((5, 3), float(i)) for i in range(4)]
    native = SimpleNamespace(
        record=SimpleNamespace(
            times=np.array([0.0, 0.1, 0.2, 0.3]),
            frame=lambda i: SimpleNamespace(position=frames[i]),
        ),
        frame_positions=lambda i: frames[i],
        sweep=SimpleNamespace(result=lambda: frames[:2]),
        parts=SimpleNamespace(
            cells=torch.tensor([[0, 1, 2, 3]]),
            labels=torch.tensor([39]),
            node_count=5,
            cavity_triangles={"RA": torch.tensor([[0, 1, 2]]), "LA": torch.tensor([[1, 2, 3]])},
        ),
        excluded=SimpleNamespace(ports={"pv_rs": SimpleNamespace(ring_nodes=np.array([0, 1, 2]))}),
        ports=SimpleNamespace(
            names=["aortic", "svc"],
            sections=[
                SimpleNamespace(name="aortic", source="lumen"),
                SimpleNamespace(name="svc", source=npt.SOURCE_OUTER),
            ],
        ),
        geometry=SimpleNamespace(ports={n: {"wall_m": 0.002} for n in ("aortic", "svc")}),
        positions=frames[2],
        layer="native-layer",
        case=SimpleNamespace(nodes=torch.zeros(5, 3)),
    )
    placement = SimpleNamespace(forward=lambda x: np.asarray(x) * 1000.0)

    def stubs(native, placement):
        return {
            n: {"centre_mm": np.zeros(3), "axis": np.array([0, 0, 1.0]), "radius_mm": 10.0}
            for n in native.ports.names
        }

    codes = torch.zeros((3, 3, 3), dtype=torch.int32)
    codes[1, 1, 1], codes[2, 2, 2] = 2175, 2178
    return native, {"ct_mr": placement}, stubs, {"ct_mr": (np.array([4, 5, 6]), None, codes)}


def test_position_fields_carry_every_input_the_fit_holds(monkeypatch):
    monkeypatch.setattr(AI, "_motion_drivers", lambda native: np.array([1, 2]))
    native, placements, stubs, rasters = fake_case()
    grid = {"origin_mm": [10.0, 20.0, 30.0], "spacing_mm": 2.0}
    fields = AI.position_fields(
        native=native, grid=grid, placements=placements, transforms={"ct_mr": "T"},
        rasters=rasters, vessel_layer="vessels", classes={"1": {}}, stubs_in_frame=stubs,
        device="cpu",
    )  # fmt: skip
    f = fields["ct_mr"]
    assert f["patient"] is None and f["rims"] is None and f["tubes"] is None
    assert f["vessel_layer"] == "vessels" and f["native_layer"] == "native-layer"
    assert f["classes"] == {"1": {}} and f["drivers"].tolist() == [1, 2]
    assert set(f["ports"]["aortic"]) >= {"centre", "axis", "radius", "centre_mm", "radius_mm"}
    assert f["ports"]["aortic"]["radius"] == 10.0
    assert len(f["beat_positions_m"]) == 2 and f["source_positions_m"] is native.positions
    np.testing.assert_array_equal(f["positions_at"](0.11), native.record.frame(1).position)
    tube = f["tube_arguments"]
    # the lumen points of the roots in chest millimetres: origin + (box low + index) * spacing
    np.testing.assert_allclose(tube["lumen_points"]["aortic"], [[20.0, 32.0, 44.0]])
    np.testing.assert_allclose(tube["lumen_points"]["pulmonary"], [[22.0, 34.0, 46.0]])
    rim = f["rim_arguments"]
    assert rim["walls_mm"] == {"aortic": 2.0, "svc": 2.0}
    assert rim["bands_mm"] == {"aortic": 0.0, "svc": 2.0}  # the outer-wall vein rim is inset
    assert rim["transform"] == "T" and rim["ports"] is native.ports
    entry = f["entry_arguments"]  # the veins: ring nodes of the excluded stubs, cavity surfaces
    np.testing.assert_array_equal(entry["ring_nodes"]["pv_rs"], [0, 1, 2])
    np.testing.assert_array_equal(entry["cavities"]["LA"], [[1, 2, 3]])
    assert entry["transform"] == "T" and entry["source_positions_m"] is native.positions


def test_accommodation_inputs_build_the_classes_of_the_accommodations_module(monkeypatch, tmp_path):
    monkeypatch.setattr(AI, "_motion_drivers", lambda native: np.array([1, 2]))
    made = {}

    def module(name, **members):
        mod = types.ModuleType(name)
        mod.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, mod)

    class Inputs:
        def __init__(self, **kw):
            made["inputs"] = kw

    module("cardioforger.anatomy.accommodation_fit", PositionInputs=Inputs)
    module(
        "cardioforger.anatomy.accommodation_join",
        RimProvider=lambda **kw: ("rims", sorted(kw)),
        JoinSettings=lambda: SimpleNamespace(entry_depth_mm=3.0),
    )
    module(
        "cardioforger.anatomy.accommodation_entry",
        EntryProvider=lambda **kw: ("entries", kw["depth_mm"], sorted(kw)),
    )
    module(
        "cardioforger.anatomy.accommodation_prepare",
        PatientFields=SimpleNamespace(
            load=lambda directory, device, similarity=None: ("patient", directory)
        ),
        stub_tubes=lambda **kw: ("tubes", sorted(kw)),
    )
    native, placements, stubs, rasters = fake_case()
    patient = tmp_path / "patient"
    patient.mkdir()
    (patient / "patient.json").write_text("{}")
    (patient / "patient.npz").write_bytes(b"")
    asset = ChestAsset(tmp_path, {})
    AI.accommodation_inputs(
        asset=asset, native=native, grid={"origin_mm": [0, 0, 0], "spacing_mm": 1.0},
        placements=placements, transforms={"ct_mr": "T"}, rasters=rasters, vessel_layer="v",
        classes={}, stubs_in_frame=stubs, device="cpu",
    )  # fmt: skip
    kw = made["inputs"]
    assert kw["patient"] == ("patient", patient)
    assert kw["tubes"][0] == "tubes" and kw["rims"][0] == "rims"
    assert kw["entries"][:2] == ("entries", 3.0)
    assert "tube_arguments" not in kw and "rim_arguments" not in kw and "entry_arguments" not in kw


def test_asset_without_a_patient_descriptor_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_patient"):
        ChestAsset(tmp_path, {}).patient_directory()
