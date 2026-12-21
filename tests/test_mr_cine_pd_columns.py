"""All PD directions use the same independent per-column vascular mixtures."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.imaging.mr.cine_pd_cache import _PDReadout
from cardioforger.imaging.mr.connected_vessels import ConnectedVesselRaster
from cardioforger.imaging.mr.pulmonary import PulmonaryRaster


@pytest.mark.parametrize("kind", ["pulmonary", "connected"])
@pytest.mark.parametrize("columns", [1, 5, 17])
def test_vascular_mixing_accepts_independent_parameter_columns(kind, columns):
    cls = PulmonaryRaster if kind == "pulmonary" else ConnectedVesselRaster
    model = object.__new__(cls)
    model.index = torch.tensor([1, 3])
    model.segment = torch.tensor([0, 0])
    model.radius = torch.tensor([0.01], dtype=torch.float64)
    model.distance = torch.tensor([0.008, 0.011], dtype=torch.float64)
    model.direction = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    model.signed_distance = torch.tensor([0.002, -0.001], dtype=torch.float64)
    model.baseline_fraction = torch.tensor([0.9, 0.2], dtype=torch.float64)
    model.radial = torch.zeros(2, 3, dtype=torch.float64)
    model.cls = torch.tensor([0])
    # the section the flow crosses: the shell's own, no lumen samples
    model.section_area = torch.pi * model.radius.square()
    model.section_inscribed = model.radius.clone()
    model.section_segment = torch.zeros(0, dtype=torch.long)
    model.section_signed = torch.zeros(0, dtype=torch.float64)
    model.section_count = torch.zeros(1, dtype=torch.float64)
    model.state = lambda time, c: {
        "radius": model.radius,
        "q_mid": model.radius * 0.001,
        "area_rate": torch.zeros(4),
        "area_scale": torch.ones(4),
    }
    model.fraction = lambda state, c: torch.sigmoid(model.signed_distance / c["interface_width_m"])
    width = torch.tensor(0.001, dtype=torch.float64, requires_grad=True)
    controls = {"interface_width_m": width, "profile_exponent": torch.tensor(2.0)}
    table = torch.arange(3 * columns, dtype=torch.float64).reshape(3, columns).requires_grad_()
    original = (
        torch.arange(4 * columns, dtype=torch.float64).reshape(2, 2, 1, columns).requires_grad_()
    )
    velocity = torch.zeros(3, 2, 2, 1, dtype=torch.float64)
    mask = torch.zeros(2, 2, 1, dtype=torch.bool)
    actual, _, _ = model.fields(
        0.2,
        original,
        table,
        {"blood": 0, "lung": 1, "vessel_wall": 2, "soft_tissue": 2},
        velocity,
        mask,
        controls,
    )
    fraction = torch.sigmoid(model.signed_distance / width)[:, None]
    if kind == "pulmonary":
        mixed = table[1] + (table[0] - table[1]) * fraction
    else:
        prior = original.reshape(4, columns)[model.index]
        lumen = model.baseline_fraction[:, None] > 0.5
        background = torch.where(lumen, table[2], prior)
        target = torch.where(lumen, prior, table[0])
        mixed = background + (target - background) * fraction
    expected = original.reshape(4, columns).index_copy(0, model.index, mixed).reshape_as(original)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probe = torch.linspace(-0.3, 0.7, actual.numel()).reshape_as(actual)
    got = torch.autograd.grad((actual * probe).sum(), (original, table, width), retain_graph=True)
    want = torch.autograd.grad((expected * probe).sum(), (original, table, width))
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_pd_coefficients_evaluate_all_roles_once_per_saved_frame():
    roles = 17
    ids = torch.arange(18).reshape(2, 3, 3) % roles
    expected = torch.nn.functional.one_hot(ids, roles).float()
    expected[0, 0, 1] = 0
    expected[0, 0, 1, 0] = 0.25
    expected[0, 0, 1, 1] = 0.75
    expected = expected.reshape(-1, roles)
    expected[7] *= 1.2
    calls = []

    def fields(index, table, **kwargs):
        calls.append((index, table.shape[1]))
        values = table[ids].reshape(-1, table.shape[1])
        values = values.index_copy(
            0, torch.tensor([1]), (table[1] + (table[0] - table[1]) * 0.25)[None]
        )
        return values.reshape(*ids.shape, table.shape[1]), None, None

    source = SimpleNamespace(
        role_count=roles,
        device="cpu",
        role_indices={"blood": 0, "lung": 1},
        protocol=SimpleNamespace(pulmonary=None),
        lookups=[SimpleNamespace(_ids=ids)],
        rasters=[None, None],
        source_fields=fields,
        texture=[(torch.tensor([7]), torch.tensor([[1.2, 1.0, 1.0]]))] * 2,
        texture_factor=lambda factors, controls: factors,
        job=SimpleNamespace(grid=SimpleNamespace(shape=ids.shape)),
    )
    with torch.no_grad():
        readout = _PDReadout(source, None, {}, None, None)
    assert calls == [(0, 17), (1, 17)]
    want = expected.T.reshape(roles, *ids.shape)
    torch.testing.assert_close(readout.coefficients, torch.stack([want, want]), rtol=0, atol=0)
