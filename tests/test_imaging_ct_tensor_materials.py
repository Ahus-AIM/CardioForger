"""Material identity, contrast, texture and gradient controls for tensor CT."""

from types import SimpleNamespace

import pytest
import torch
from test_imaging_ct_realism import acquisition

from cardioforger.imaging import parts
from cardioforger.imaging.ct import spectrum, tensor_materials
from cardioforger.imaging.ct.tensor_controls import (
    CTMaterialControls,
    CTScannerControls,
    control_scope,
    has_overrides,
    scalar,
)
from cardioforger.imaging.materials import (
    CTContrast,
    CTMaterials,
    CTRole,
    PartRole,
)
from cardioforger.imaging.volume import RasterVolume, VoxelGrid


def _fixture(*, contrast=None, iodine=None, poly=True, texture=False):
    assignment = SimpleNamespace(
        parts={
            "30": PartRole("myocardium"),
            "lumen:LV": PartRole("blood"),
            "lumen:RV": PartRole("blood"),
            "35": PartRole("connective"),
        }
    )
    material = CTMaterials(
        120,
        {
            "myocardium": CTRole(40, "test"),
            "blood": CTRole(45, "test", contrast=contrast, iodine_mg_ml=iodine),
            "connective": CTRole(60, "test"),
            "surround_unknown": CTRole(0, "test"),
        },
    )
    grid = VoxelGrid((0, 0, 0), 0.001, (2, 2, 2))
    ids = parts.part_ids()
    label = torch.tensor(
        [
            0,
            ids["30"],
            ids["lumen:LV"],
            ids["lumen:RV"],
            ids["35"],
            ids["30"],
            ids["lumen:LV"],
            0,
        ],
        dtype=torch.int32,
    ).reshape(grid.shape)
    raster = RasterVolume(label, grid, 0.4, "test-source", {})
    prepared = SimpleNamespace(
        materials=SimpleNamespace(assignment=assignment, properties=material),
        acquisition=acquisition(spectrum="poly" if poly else "mono"),
        texture=None,
    )
    if texture:

        class Bound:
            components = (SimpleNamespace(role="myocardium"), SimpleNamespace(role="blood"))

            def strengths(self, quantity, device):
                return torch.tensor([3.0, 5.0], dtype=torch.float32, device=device)

        prepared.texture = Bound()
        raster.texture = SimpleNamespace(
            index=torch.tensor([1, 2, 5, 6]),
            fields=torch.tensor([[0.2, 0], [0, -0.3], [0.5, 0], [0, 0.1]], dtype=torch.float32),
        )
    return prepared, raster


@pytest.mark.parametrize("curve", ["linear", "gamma_variate"])
@pytest.mark.parametrize("time", [-0.1, 0.0, 0.4, 0.9, 2.0])
def test_tensor_part_values_preserve_contrast_compartments_and_curves(curve, time):
    contrast = (
        CTContrast(350, {"LV": 0.1}, rise_s=0.4)
        if curve == "linear"
        else CTContrast(350, {"LV": 0.1}, curve="gamma_variate", peak_time_s=0.8, washout_s=0.7)
    )
    prepared, _ = _fixture(contrast=contrast)
    material, assignment = prepared.materials.properties, prepared.materials.assignment
    values, concentrations = tensor_materials.part_values(material, assignment, time, device="cpu")
    expected = material.hu_by_part(assignment, time)
    for name in expected:
        assert float(values[name]) == pytest.approx(expected[name], rel=1e-14, abs=1e-13)
        assert concentrations[name] == 0
    assert values["lumen:RV"] == 45


@pytest.mark.parametrize("poly,iodine", [(False, None), (True, None), (True, 4.0)])
def test_tensor_property_volumes_retain_carrier_bone_iodine_and_texture(poly, iodine):
    prepared, raster = _fixture(poly=poly, iodine=iodine, texture=True)
    material, assignment = prepared.materials.properties, prepared.materials.assignment
    result = tensor_materials.property_volumes(raster, prepared)
    assert result.shape[0] == ((3 if iodine is not None else 2) if poly else 1)
    ids = parts.part_ids()
    hu = material.hu_by_part(assignment, raster.time_s)
    if poly:
        table = {ids[n]: spectrum.split_hu(v, 120) for n, v in hu.items()}
        expected = torch.stack(
            [
                raster.property_volume(
                    {n: value[i] for n, value in table.items()}, spectrum.split_hu(0, 120)[i]
                )
                for i in range(2)
            ]
        )
    else:
        expected = raster.property_volume(
            {ids[n]: 19.28 * (1 + v / 1000) for n, v in hu.items()}, 19.28
        )[None]
    expected[0].reshape(-1)[raster.texture.index] += (19.28 / 1000) * (
        raster.texture.fields @ prepared.texture.strengths("ct_hu", "cpu")
    )
    torch.testing.assert_close(result[: len(expected)], expected, rtol=0, atol=0)
    if iodine is not None:
        assert result[2][raster.part_id == ids["lumen:LV"]].eq(4).all()
    components = tensor_materials.texture_basis(raster, prepared)
    assert set(components) == {"myocardium", "blood"}


def test_material_and_texture_controls_have_independent_reusable_gradients():
    prepared, raster = _fixture(iodine=4, texture=True)
    hu = torch.tensor(40.0, requires_grad=True)
    iodine = torch.tensor(4.0, requires_grad=True)
    texture = torch.tensor(1.0, requires_grad=True)
    controls = CTMaterialControls(
        hu_by_role={"myocardium": hu},
        iodine_mg_ml_by_role={"blood": iodine},
        texture_scales={"myocardium": texture},
    )
    first = None
    for _ in range(2):
        with control_scope():
            result = tensor_materials.property_volumes(raster, prepared, controls)
            derivatives = torch.autograd.grad(result.sum(), (hu, iodine, texture))
        assert all(value.isfinite() and value > 0 for value in derivatives)
        if first is not None:
            for actual, reference in zip(derivatives, first, strict=True):
                torch.testing.assert_close(actual, reference)
        first = derivatives


@pytest.mark.parametrize("curve", ["linear", "gamma_variate"])
def test_contrast_control_derivatives_and_prearrival_stability(curve):
    contrast = (
        CTContrast(350, {"LV": 0.1}, rise_s=0.8)
        if curve == "linear"
        else CTContrast(350, {"LV": 0.1}, curve="gamma_variate", peak_time_s=0.8, washout_s=0.7)
    )
    prepared, _ = _fixture(contrast=contrast)
    material, assignment = prepared.materials.properties, prepared.materials.assignment
    names = (
        ("contrast_peak_hu", "contrast_rise_s")
        if curve == "linear"
        else ("contrast_peak_hu", "contrast_peak_time_s", "contrast_washout_s")
    )
    values = (350, 0.8) if curve == "linear" else (350, 0.8, 0.7)
    leaves = [torch.tensor(value, dtype=torch.float64, requires_grad=True) for value in values]
    delay = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)

    def compute(parameters, time):
        controls = CTMaterialControls(
            **dict(zip(names, parameters[:-1], strict=True)),
            contrast_delays_s={"LV": parameters[-1]},
        )
        return tensor_materials.part_values(material, assignment, time, controls, device="cpu")[0][
            "lumen:LV"
        ]

    parameters = [*leaves, delay]
    torch.autograd.gradcheck(lambda *args: compute(args, 0.4), tuple(parameters))
    prearrival = compute(parameters, -1)
    assert all(g.isfinite() and g == 0 for g in torch.autograd.grad(prearrival, parameters))


def test_role_errors_and_explicit_iodine_contrast_exclusion():
    prepared, raster = _fixture(contrast=CTContrast(350, {"LV": 0.1}, rise_s=0.4))
    with pytest.raises(ValueError, match="Unknown CT roles"):
        tensor_materials.property_volumes(
            raster, prepared, CTMaterialControls(hu_by_role={"unknown": torch.tensor(1)})
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        tensor_materials.property_volumes(
            raster, prepared, CTMaterialControls(iodine_mg_ml_by_role={"blood": torch.tensor(0)})
        )


def test_control_scope_reuses_only_current_graph_and_revalidates_next_forward():
    parameter = torch.tensor(1.0, requires_grad=True)
    with control_scope():
        first = scalar(parameter, 0, device="cpu")
        second = scalar(parameter, 0, device="cpu")
        assert first is second
        torch.autograd.grad(first.square(), parameter)
    with torch.no_grad():
        parameter.fill_(2)
    with control_scope():
        current = scalar(parameter, 0, device="cpu")
        assert current is not first
        assert torch.autograd.grad(current.square(), parameter)[0] == 4


@pytest.mark.parametrize(
    "kind,value,step", [("hu", 700.0, 1.0), ("iodine", 4.0, 0.01), ("texture", 1.0, 0.01)]
)
def test_material_basis_gradients_match_independent_finite_differences(kind, value, step):
    prepared, raster = _fixture(iodine=4, texture=True)
    parameter = torch.tensor(value, dtype=torch.float64, requires_grad=True)

    def evaluate(control):
        kwargs = {
            "hu": {"hu_by_role": {"myocardium": control}},
            "iodine": {"iodine_mg_ml_by_role": {"blood": control}},
            "texture": {"texture_scales": {"myocardium": control}},
        }[kind]
        volumes = tensor_materials.property_volumes(raster, prepared, CTMaterialControls(**kwargs))
        # Distinct physical channels avoid hiding an incorrect water/bone split
        # behind cancellation in a sum with equal basis coefficients.
        weights = torch.tensor([0.2, 0.7, 0.4], dtype=torch.float64)[:, None, None, None]
        return (volumes.double() * weights).sum()

    derivative = torch.autograd.grad(evaluate(parameter), parameter)[0]
    difference = (evaluate(parameter.detach() + step) - evaluate(parameter.detach() - step)) / (
        2 * step
    )
    torch.testing.assert_close(derivative, difference, rtol=1e-3, atol=1e-6)


def test_scalar_rejects_complex_boolean_and_non_scalar_containers_in_scope():
    for value in (torch.tensor(1j), torch.tensor(True), [1], torch.tensor([1, 2])):
        with control_scope(), pytest.raises(ValueError):
            scalar(value, 0, device="cpu")


def test_override_presence_distinguishes_empty_controls_from_declared_zero():
    for controls in (None, CTMaterialControls(), CTScannerControls()):
        assert not has_overrides(controls)
    for controls in (
        CTMaterialControls(hu_by_role={"myocardium": torch.tensor(0.0)}),
        CTMaterialControls(contrast_peak_hu=torch.tensor(0.0)),
        CTScannerControls(scatter_strength=torch.tensor(0.0)),
        CTScannerControls(blur_sigma_px=torch.tensor(0.0, requires_grad=True)),
    ):
        assert has_overrides(controls)


def test_compartment_iodine_has_physical_channels_and_explicit_role_override():
    prepared, raster = _fixture()
    props = prepared.materials.properties
    blood = CTRole(45, "compartment test", iodine_mg_ml_by_compartment={"LV": 15, "RV": 3})
    props = CTMaterials(120, {**props.roles, "blood": blood})
    prepared.materials.properties = props
    assignment = prepared.materials.assignment
    assert CTMaterials.from_dict(props.to_dict()).to_dict() == props.to_dict()
    assert tensor_materials.has_iodine(props)
    assert props.iodine_by_part(assignment) == {"30": 0.0, "lumen:LV": 15, "lumen:RV": 3, "35": 0.0}
    hu, iodine = tensor_materials.part_values(props, assignment, 0.4, device="cpu")
    assert hu["lumen:LV"] == hu["lumen:RV"] == 45
    assert iodine["lumen:LV"] == 15 and iodine["lumen:RV"] == 3
    volume = tensor_materials.property_volumes(raster, prepared)
    ids = parts.part_ids()
    assert volume.shape[0] == 3
    assert volume[2][raster.part_id == ids["lumen:LV"]].eq(15).all()
    assert volume[2][raster.part_id == ids["lumen:RV"]].eq(3).all()
    override = torch.tensor(7.0, dtype=torch.float64, requires_grad=True)
    controls = CTMaterialControls(iodine_mg_ml_by_role={"blood": override})
    _, live = tensor_materials.part_values(props, assignment, 0.4, controls, device="cpu")
    assert live["lumen:LV"] == live["lumen:RV"] == 7
    assert torch.autograd.grad(live["lumen:LV"] + live["lumen:RV"], override)[0] == 2
    prepared.acquisition = acquisition(spectrum="mono")
    with pytest.raises(ValueError, match="polychromatic"):
        tensor_materials.property_volumes(raster, prepared)


def test_compartment_iodine_resolves_proxy_and_unassigned_fallback():
    role = CTRole(45, "test", iodine_mg_ml=1, iodine_mg_ml_by_compartment={"aorta": 17})
    props = CTMaterials(120, {"blood": role})
    assignment = SimpleNamespace(
        parts={
            "lumen:35": PartRole("blood", contrast_compartment="aorta"),
            "lumen:38": PartRole("blood"),
            "scene:coronary_lumen": PartRole("blood", contrast_compartment="aorta"),
        }
    )
    assert props.iodine_by_part(assignment) == {
        "lumen:35": 17,
        "lumen:38": 1,
        "scene:coronary_lumen": 17,
    }
    _, values = tensor_materials.part_values(props, assignment, 0.4, device="cpu")
    assert {k: float(v) for k, v in values.items()} == props.iodine_by_part(assignment)


@pytest.mark.parametrize("mapping", [{"LV": -1}, {"LV": float("nan")}, {"Lvv": 1}, []])
def test_compartment_iodine_rejects_invalid_material(mapping):
    with pytest.raises(ValueError):
        CTRole(45, "test", iodine_mg_ml_by_compartment=mapping)


def test_compartment_iodine_cannot_double_count_legacy_contrast():
    with pytest.raises(ValueError, match="cannot be combined"):
        CTRole(
            45,
            "test",
            contrast=CTContrast(350, {"LV": 0}, rise_s=1),
            iodine_mg_ml_by_compartment={"LV": 10},
        )


def test_static_portal_and_untyped_intrahepatic_iodine_are_independent():
    portal = "scene:chest_interior:portal_splenic_lumen"
    hepatic = "scene:chest_interior:intrahepatic_lumen"
    assignment = SimpleNamespace(
        parts={
            portal: PartRole("blood", contrast_compartment="portal_splenic_lumen"),
            hepatic: PartRole("blood", contrast_compartment="intrahepatic_lumen_untyped"),
            "lumen:LV": PartRole("blood"),
            "scene:fitted_chest_left_blood": PartRole("blood", contrast_compartment="aorta"),
        }
    )
    blood = CTRole(
        45,
        "independent static-region test",
        iodine_mg_ml_by_compartment={
            "portal_splenic_lumen": 1.5,
            "intrahepatic_lumen_untyped": 2.5,
        },
    )
    materials = CTMaterials.from_dict(CTMaterials(120, {"blood": blood}).to_dict())
    expected = {portal: 1.5, hepatic: 2.5, "lumen:LV": 0, "scene:fitted_chest_left_blood": 0}
    assert materials.iodine_by_part(assignment) == expected
    assert set(materials.hu_by_part(assignment, 1.0).values()) == {45}
    control = CTMaterialControls(
        iodine_mg_ml_by_role_compartment={"blood": {"portal_splenic_lumen": 0}}
    )
    _, actual = tensor_materials.part_values(materials, assignment, 1.0, control, device="cpu")
    assert {name: float(value) for name, value in actual.items()} == expected | {portal: 0}
    with pytest.raises(ValueError, match="Unknown iodine compartment: hepatic_vein"):
        CTRole(45, "unknown subtype", iodine_mg_ml_by_compartment={"hepatic_vein": 3})
    with pytest.raises(ValueError, match="Unknown CT iodine compartment"):
        tensor_materials.part_values(
            materials,
            assignment,
            1.0,
            CTMaterialControls(iodine_mg_ml_by_role_compartment={"blood": {"hepatic_vein": 3}}),
            device="cpu",
        )
