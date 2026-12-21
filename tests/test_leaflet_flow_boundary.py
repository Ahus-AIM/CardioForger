import numpy as np
import pytest
import torch

from cardioforger.flow.leaflet_flow_boundary import (
    LeafletFlowBoundary,
    LinearLeafletHistory,
)
from cardioforger.flow.vortical_flow import MarkerBoundary


def history():
    points = np.array([[0.0, 0.0, 0.0], [0.002, 0.0, 0.0], [0.0, 0.002, 0.0]])
    return LinearLeafletHistory(
        {
            "times_s": [1.0, 2.0],
            "positions_m": np.stack((points, points + np.array((0.0, 0.0, 0.001)))),
            "triangles": np.array([[0, 1, 2]]),
        },
        device="cpu",
    )


def test_material_rate_and_no_extrapolation():
    accepted = history()
    position, rate = accepted.sample(1.5)
    torch.testing.assert_close(rate[:, 2], torch.full((3,), 0.001, dtype=torch.float64))
    torch.testing.assert_close(position[:, 2], torch.full((3,), 0.0005, dtype=torch.float64))
    for stamp in (0.99, 2.01, float("nan")):
        with pytest.raises(ValueError):
            accepted.sample(stamp)


class Outer:
    times = np.array([1.0, 2.0])

    def __init__(self):
        self.metadata = {"outer": "preserved"}

    def sample(self, stamp):
        ones = torch.ones((1,), dtype=torch.float64)
        return MarkerBoundary(
            torch.zeros((1, 3), dtype=torch.float64),
            torch.zeros((1, 3), dtype=torch.float64),
            torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64),
            ones,
            torch.zeros((1, 3), dtype=torch.float64),
            torch.tensor([4]),
            torch.tensor([True]),
            ones,
        )

    def dense_audit(self, solver, stamp, *, order):
        return {"external_port": 4}


class MaterialVelocity:
    def sample_velocity(self, points):
        result = torch.zeros_like(points)
        result[:, 2] = 0.001
        return result


def test_sheet_is_solver_constraint_and_separate_flux_audit():
    boundary = LeafletFlowBoundary(Outer(), {"MV": history()}, spacing_m=0.002, dtype=torch.float64)
    rows = boundary.sample(1.5)
    assert rows.port_id[0] == 4
    assert (rows.port_id[1:] == -1).all()
    assert rows.normal_only.all()
    assert len(rows.position_m) > 1
    audit = boundary.dense_audit(MaterialVelocity(), 1.5)
    assert audit["external_port"] == 4
    assert audit["leaflet_interfaces"]["MV"]["absolute_relative_flux_m3_s"] < 1e-20


def static_history(points, triangles=None):
    points = np.asarray(points, dtype=np.float64)
    return LinearLeafletHistory(
        {
            "times_s": [1.0, 2.0],
            "positions_m": np.stack((points, points)),
            "triangles": np.array([[0, 1, 2]]) if triangles is None else np.asarray(triangles),
        },
        device="cpu",
    )


def test_four_valve_constraints_and_dense_flux_keep_pv_separate_from_outer_ports():
    points = np.array([[0.0, 0, 0], [0.002, 0, 0], [0, 0.002, 0]])
    histories = {
        name: static_history(points + np.array([i * 0.01, 0, 0]))
        for i, name in enumerate(("AV", "MV", "TV", "PV"))
    }
    boundary = LeafletFlowBoundary(Outer(), histories, spacing_m=0.002, dtype=torch.float64)
    rows = boundary.sample(1.5)
    assert set(rows.port_id.tolist()) == {4, -1, -2, -3, -4}
    assert set(boundary.metadata["leaflet_interfaces"]) == set(histories)

    class PVLeak:
        def sample_velocity(self, points):
            velocity = torch.zeros_like(points)
            velocity[:, 2] = (points[:, 0] >= 0.029).to(points.dtype) * 0.001
            return velocity

    audit = boundary.dense_audit(PVLeak(), 1.5)
    assert audit["external_port"] == 4
    assert set(audit["leaflet_interfaces"]) == set(histories)
    for name, result in audit["leaflet_interfaces"].items():
        assert result["absolute_relative_flux_m3_s"] == pytest.approx(
            2e-9 if name == "PV" else 0.0, abs=1e-18
        )


@pytest.mark.parametrize("configuration", ["closed", "open", "known_gap"])
def test_manufactured_closed_open_and_gap_flux_accounting(configuration):
    """Accounting oracles only: these prescribed fields are not pressure-driven seals."""
    half, gap = 0.002, 0.001
    if configuration == "known_gap":
        points = [
            [-half, -half, 0],
            [-gap / 2, -half, 0],
            [-half, half, 0],
            [-gap / 2, half, 0],
            [gap / 2, -half, 0],
            [half, -half, 0],
            [gap / 2, half, 0],
            [half, half, 0],
        ]
        faces = [[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]]
    elif configuration == "open":
        points = [
            [half, -half, -half],
            [half, half, -half],
            [half, -half, half],
            [half, half, half],
        ]
        faces = [[0, 1, 2], [1, 3, 2]]
    else:
        points = [[-half, -half, 0], [half, -half, 0], [-half, half, 0], [half, half, 0]]
        faces = [[0, 1, 2], [1, 3, 2]]

    class ManufacturedField:
        def sample_velocity(self, points):
            velocity = torch.zeros_like(points)
            if configuration == "open":
                velocity[:, 2] = 1.0
            elif configuration == "known_gap":
                velocity[:, 2] = (points[:, 0].abs() < gap / 2).to(points.dtype)
            return velocity

    boundary = LeafletFlowBoundary(
        Outer(), {"PV": static_history(points, faces)}, spacing_m=0.002, dtype=torch.float64
    )
    field = ManufacturedField()
    audit = boundary.dense_audit(field, 1.5)["leaflet_interfaces"]["PV"]
    assert audit["absolute_relative_flux_m3_s"] < 1e-18
    # Independent mid-point quadrature across the full passage: equal inlet/outlet
    # flux, with all nonzero gap-control flux confined to the declared aperture.
    axis = torch.linspace(-half + half / 200, half - half / 200, 200, dtype=torch.float64)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    port = torch.stack((x.flatten(), y.flatten(), torch.zeros(40000)), dim=1)
    q = field.sample_velocity(port)[:, 2].sum() * (2 * half / 200) ** 2
    expected = {"closed": 0.0, "open": (2 * half) ** 2, "known_gap": 2 * half * gap}
    assert float(q) == pytest.approx(expected[configuration], abs=1e-18)


def test_common_clock_roundoff_preserves_right_sided_linear_derivative():
    points = np.array([[0.0, 0.0, 0.0], [0.002, 0.0, 0.0], [0.0, 0.002, 0.0]])
    native = np.array([0.0, 1.0, 2.0])
    record = {
        "times_s": native + 1e-12,
        "positions_m": np.stack(
            (points, points + np.array([0.0, 0.0, 0.001]), points + np.array([0.0, 0.0, 0.004]))
        ),
        "triangles": np.array([[0, 1, 2]]),
    }
    history = LinearLeafletHistory(record, device="cpu", clock_reference_s=native)
    position, velocity = history.sample(1.0)
    np.testing.assert_array_equal(history.times_s, native)
    np.testing.assert_array_equal(record["times_s"], native + 1e-12)
    np.testing.assert_allclose(position.numpy(), record["positions_m"][1])
    np.testing.assert_allclose(velocity[:, 2].numpy(), [0.003] * 3)
    assert history.metadata["common_clock_alignment"]["maximum_adjustment_s"] <= 1e-9
    exact = LinearLeafletHistory(
        {**record, "times_s": native}, device="cpu", clock_reference_s=native
    )
    assert exact.metadata["common_clock_alignment"]["maximum_adjustment_s"] == 0.0


def _box(half=0.01):
    corners = np.array(
        [[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)]
    )
    faces = np.array(
        [
            [0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
            [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5],
        ]
    )  # fmt: skip
    return corners, faces


def test_named_domain_masks_do_not_accept_pv_inside_the_other_heart():
    points, faces = _box()
    left = torch.tensor(points[faces])
    right = left + torch.tensor([0.05, 0, 0])
    material = static_history([[0.0, 0, 0], [0.002, 0, 0], [0, 0.002, 0]])
    domains = {"AV": lambda _: left, "PV": lambda _: right}
    boundary = LeafletFlowBoundary(
        Outer(),
        {"AV": material, "PV": material},
        spacing_m=0.002,
        dtype=torch.float64,
        domain_policy="park",
        domain_surface=domains,
    )
    boundary.sample(1.5)
    row = boundary.row_policy_log[-1]
    assert row["AV"]["outside"] == 0
    assert row["PV"]["outside"] == row["PV"]["rows"]
    audit = boundary.dense_audit(MaterialVelocity(), 1.5)["leaflet_interfaces"]
    assert audit["AV"]["inside"]["triangles"] == 1
    assert audit["PV"]["inside"]["triangles"] == 0
    assert audit["PV"]["absolute_relative_flux_m3_s"] > 0
    assert audit["PV"]["inside"]["absolute_relative_flux_m3_s"] == 0
    with pytest.raises(ValueError, match="one surface callback per history"):
        LeafletFlowBoundary(
            Outer(),
            {"AV": material, "PV": material},
            spacing_m=0.002,
            dtype=torch.float64,
            domain_surface={"AV": domains["AV"]},
        )


def test_device_containment_and_distance_match_host_audit():
    from cardioforger.flow.leaflet_domain import surface_distance
    from cardioforger.flow.leaflet_flow_boundary import (
        surface_contains,
        surface_distance_torch,
    )
    from cardioforger.flow.vortical_audit import SurfaceLocator

    corners, faces = _box()
    points = np.random.default_rng(3).uniform(-0.015, 0.015, (400, 3))
    tri = torch.as_tensor(corners[faces])
    inside = surface_contains(torch.as_tensor(points), tri).numpy()
    np.testing.assert_array_equal(inside, SurfaceLocator(corners, faces).contains(points))
    np.testing.assert_allclose(
        surface_distance_torch(torch.as_tensor(points), tri).numpy(),
        surface_distance(points, corners, faces),
        rtol=1e-12,
        atol=1e-15,
    )


def test_coaptation_merge_keeps_one_row_per_close_opposing_pair():
    from cardioforger.flow.leaflet_flow_boundary import coaptation_merge

    grid = torch.stack(
        torch.meshgrid(torch.arange(4.0), torch.arange(4.0), indexing="ij"), -1
    ).reshape(-1, 2)
    sheet = torch.cat((grid * 0.002, torch.zeros(16, 1)), 1).double()
    position = torch.cat((sheet, sheet + torch.tensor([0.0, 0.0, 0.0005]).double()))
    normal = torch.tensor([[0.0, 0.0, 1.0]]).double().repeat(32, 1)
    area = torch.cat((torch.full((16,), 2.0), torch.full((16,), 1.0))).double()
    cusp = torch.cat((torch.zeros(16), torch.ones(16))).long()
    parked, keep, partner, stats = coaptation_merge(
        position, normal, area, cusp, 0.001, torch.zeros(32, dtype=torch.bool)
    )
    assert stats["merged"] == 16 and stats["coaptation_parked"] == 16
    assert parked[16:].all() and not parked[:16].any()
    torch.testing.assert_close(partner - keep, torch.full((16,), 16))
    # Same cusp, parallel normals: an ordinary sheet, no conflict.
    parked, keep, _, stats = coaptation_merge(
        position, normal, area, torch.zeros(32).long(), 0.001, torch.zeros(32, dtype=torch.bool)
    )
    assert not parked.any() and stats["merged"] == 0
    # Same cusp, opposed normals within one cell: a fold, merged.
    folded = normal.clone()
    folded[16:] *= -1
    parked, _, _, stats = coaptation_merge(
        position, folded, area, None, 0.001, torch.zeros(32, dtype=torch.bool)
    )
    assert stats["merged"] == 16


def test_row_policy_parks_outside_rows_without_changing_row_count():
    corners, faces = _box(0.0015)
    tri = torch.as_tensor(corners[faces])
    plain = LeafletFlowBoundary(Outer(), {"MV": history()}, spacing_m=0.002, dtype=torch.float64)
    parked = LeafletFlowBoundary(
        Outer(),
        {"MV": history()},
        spacing_m=0.002,
        dtype=torch.float64,
        domain_policy="park",
        domain_surface=lambda stamp: tri,
        park_wall_m=0.0002,
    )
    rows, policy_rows = plain.sample(1.5), parked.sample(1.5)
    assert len(rows.position_m) == len(policy_rows.position_m)
    live = policy_rows.constraint_weights[1:] == rows.constraint_weights[1:]
    record = parked.row_policy_log[0]
    assert record["time_s"] == 1.0
    assert record["MV"]["parked"] == int((~live).sum()) > 0
    assert record["MV"]["outside"] > 0
    torch.testing.assert_close(
        policy_rows.constraint_weights[1:][~live], rows.constraint_weights[1:][~live] * 1e-4
    )


def test_coaptation_ramp_pairs_sheets_and_blends_with_distance():
    from cardioforger.flow.leaflet_flow_boundary import coaptation_ramp

    grid = torch.stack(
        torch.meshgrid(torch.arange(4.0), torch.arange(4.0), indexing="ij"), -1
    ).reshape(-1, 2)
    sheet = torch.cat((grid * 0.002, torch.zeros(16, 1)), 1).double()
    for gap, expected in ((0.0005, 1.0), (0.002, 0.5), (0.004, None)):
        position = torch.cat((sheet, sheet + torch.tensor([0.0, 0.0, gap]).double()))
        normal = torch.tensor([[0.0, 0.0, 1.0]]).double().repeat(32, 1)
        cusp = torch.cat((torch.zeros(16), torch.ones(16))).long()
        ramp = coaptation_ramp(
            position, normal, cusp, 0.001, 0.003, torch.zeros(32, dtype=torch.bool)
        )
        if expected is None:
            assert len(ramp["rows"]) == 0
            continue
        assert len(ramp["rows"]) == 32 and int(ramp["kept"].sum()) == 16
        assert (ramp["rows"][ramp["kept"]] < 16).all()
        torch.testing.assert_close(ramp["blend"], torch.full((32,), expected).double())


def test_ramped_rows_share_mean_target_and_ramp_partner_weight():
    from cardioforger.flow.leaflet_flow_boundary import coaptation_ramp

    boundary = LeafletFlowBoundary(
        Outer(),
        {"MV": history()},
        spacing_m=0.002,
        dtype=torch.float64,
        coaptation="merge",
        coaptation_ramp_m=0.005,
    )
    position = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.003]]).double()
    normal = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]).double()
    target = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]).double()
    ramp = coaptation_ramp(
        position, normal, torch.tensor([0, 1]), 0.002, 0.005, torch.zeros(2, dtype=torch.bool)
    )
    ramp.pop("stats")
    ones = torch.ones(2).double()
    values = {
        "position_m": position,
        "target_velocity_m_s": target,
        "normal": normal,
        "area_m2": ones,
        "wall_velocity_m_s": target,
        "port_id": torch.tensor([-1, -1]),
        "normal_only": torch.tensor([True, True]),
        "constraint_weights": ones,
    }
    rows = boundary._apply_ramp(values, torch.zeros(2, dtype=torch.bool), ramp)
    torch.testing.assert_close(rows.target_velocity_m_s, torch.zeros(2, 3).double())
    blend = (0.005 - 0.003) / 0.003
    torch.testing.assert_close(
        rows.constraint_weights[1], torch.tensor(1 - blend * (1 - 1e-4)).double()
    )
    torch.testing.assert_close(rows.position_m[0, 2], torch.tensor(blend / 2 * 0.003).double())


def test_penalty_coaptation_blends_band_velocity_toward_pair_mean():
    points = np.array([[0.0, 0.0, 0.0], [0.002, 0.0, 0.0], [0.0, 0.002, 0.0]])
    lifted = points + np.array([0.0, 0.0, 0.002])
    record = {
        "times_s": [1.0, 2.0],
        # Two one-triangle cusps closing on each other along z at 1 mm/s.
        "positions_m": np.stack(
            (
                np.concatenate((points, lifted)),
                np.concatenate(
                    (points + np.array([0, 0, 0.001]), lifted - np.array([0, 0, 0.001]))
                ),
            )
        ),
        "triangles": np.array([[0, 1, 2], [3, 5, 4]]),
    }
    histories = {"MV": LinearLeafletHistory(record, device="cpu")}
    kwargs = {"spacing_m": 0.002, "dtype": torch.float64, "treatment": "penalty"}
    plain = LeafletFlowBoundary(Outer(), histories, **kwargs).sample(1.0)
    paired = LeafletFlowBoundary(
        Outer(),
        histories,
        cusp_ids={"MV": np.array([0, 1])},
        penalty_coaptation_m=0.008,
        **kwargs,
    ).sample(1.0)
    assert plain.penalty["velocity_m_s"][:, 2].abs().min() > 0.0009
    # Gap 2 mm <= half the 8 mm radius: both bands carry the pair mean (zero closing).
    torch.testing.assert_close(
        paired.penalty["velocity_m_s"], torch.zeros_like(paired.penalty["velocity_m_s"])
    )


def test_penalty_porosity_scales_paired_band_weight():
    points = np.array([[0.0, 0.0, 0.0], [0.002, 0.0, 0.0], [0.0, 0.002, 0.0]])
    lifted = points + np.array([0.0, 0.0, 0.002])
    both = np.concatenate((points, lifted))
    record = {
        "times_s": [1.0, 2.0],
        "positions_m": np.stack((both, both)),
        "triangles": np.array([[0, 1, 2], [3, 5, 4]]),
    }
    histories = {"MV": LinearLeafletHistory(record, device="cpu")}
    kwargs = {"spacing_m": 0.002, "dtype": torch.float64, "treatment": "penalty"}
    plain = LeafletFlowBoundary(Outer(), histories, **kwargs).sample(1.0)
    porous = LeafletFlowBoundary(
        Outer(),
        histories,
        cusp_ids={"MV": np.array([0, 1])},
        penalty_coaptation_m=0.008,
        penalty_porosity=0.1,
        **kwargs,
    ).sample(1.0)
    torch.testing.assert_close(porous.penalty["area_m2"], plain.penalty["area_m2"] * 0.1)


def test_hydraulic_porosity_adds_one_open_fraction_per_band_row_of_each_valve():
    points = np.array([[0.0, 0.0, 0.0], [0.002, 0.0, 0.0], [0.0, 0.002, 0.0]])
    both = np.concatenate((points, points + np.array([0.0, 0.0, 0.01])))
    record = {
        "times_s": [1.0, 2.0],
        "positions_m": np.stack((both, both)),
        "triangles": np.array([[0, 1, 2], [3, 4, 5]]),
    }
    histories = {"MV": LinearLeafletHistory(record, device="cpu")}
    kwargs = {"spacing_m": 0.002, "dtype": torch.float64, "treatment": "penalty"}
    plain = LeafletFlowBoundary(Outer(), histories, **kwargs).sample(1.0)
    porous = LeafletFlowBoundary(
        Outer(), histories, hydraulic_porosity={"MV": lambda stamp: 0.25 * stamp}, **kwargs
    ).sample(1.5)
    assert "open_fraction" not in plain.penalty
    torch.testing.assert_close(
        porous.penalty["open_fraction"],
        torch.full_like(porous.penalty["area_m2"], 0.375),
    )
    with pytest.raises(ValueError, match="penalty"):
        LeafletFlowBoundary(
            Outer(),
            histories,
            spacing_m=0.002,
            dtype=torch.float64,
            treatment="constraint",
            hydraulic_porosity={"MV": lambda stamp: 0.5},
        )


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="graphed leaflet rows need CUDA")


def _moving_histories(device="cuda"):
    """Two sheets with three native frames each (two intervals), moving and deforming."""
    rng = np.random.default_rng(1)
    grid = np.stack(np.meshgrid(np.arange(4), np.arange(4), indexing="ij"), -1).reshape(-1, 2)
    flat = np.column_stack((grid * 0.002, np.zeros(len(grid))))
    triangles = np.array(
        [[i * 4 + j, i * 4 + j + 1, (i + 1) * 4 + j + 1] for i in range(3) for j in range(3)]
        + [[i * 4 + j, (i + 1) * 4 + j + 1, (i + 1) * 4 + j] for i in range(3) for j in range(3)]
    )
    histories = {}
    for name, offset in (("AV", 0.0), ("MV", 0.01)):
        frames = [flat + np.array((offset, 0.0, 0.0))]
        for _ in range(2):
            frames.append(frames[-1] + rng.normal(scale=2e-4, size=flat.shape))
        histories[name] = LinearLeafletHistory(
            {"times_s": [1.0, 1.4, 2.0], "positions_m": np.stack(frames), "triangles": triangles},
            device=device,
        )
    return histories


@cuda
def test_graphed_penalty_rows_equal_the_eager_sample_across_intervals():
    graphed = LeafletFlowBoundary(
        Outer(), _moving_histories(), spacing_m=0.002, dtype=torch.float32, treatment="penalty"
    )
    eager = LeafletFlowBoundary(
        Outer(), _moving_histories(), spacing_m=0.002, dtype=torch.float32, treatment="penalty"
    )
    assert graphed.leaflet_graph
    eager.leaflet_graph = False  # the eager interface sample of the same rows
    for stamp in (1.0, 1.1, 1.4, 1.7, 2.0, 1.2):  # across, and back over, the native knot
        rows, expected = graphed.sample(stamp).penalty, eager.sample(stamp).penalty
        for key in ("position_m", "velocity_m_s", "area_m2"):
            assert torch.equal(rows[key], expected[key])
        assert (rows["scale"], rows["iterations"]) == (expected["scale"], expected["iterations"])
    graphed.verify_leaflets()
    assert graphed._leaflet_graph is not None
    for configuration in (
        {"treatment": "constraint"},
        {"treatment": "penalty", "penalty_coaptation_m": 0.001, "cusp_ids": None},
    ):
        other = LeafletFlowBoundary(
            Outer(), _moving_histories(), spacing_m=0.002, dtype=torch.float32, **configuration
        )
        assert not other.leaflet_graph
    cpu = LeafletFlowBoundary(
        Outer(), _moving_histories("cpu"), spacing_m=0.002, dtype=torch.float32, treatment="penalty"
    )
    assert not cpu.leaflet_graph


@cuda
def test_graphed_penalty_rows_raise_invalid_motion_at_the_dense_audit():
    histories = _moving_histories()
    boundary = LeafletFlowBoundary(
        Outer(), histories, spacing_m=0.002, dtype=torch.float32, treatment="penalty"
    )
    boundary.sample(1.1)
    boundary.verify_leaflets()
    # Stretch one vertex of the last frame far beyond the prepared edge envelope.
    histories["MV"].positions[2, 0] += 0.05
    boundary.sample(1.7)  # no host synchronization: the flag is only ANDed on the device
    with pytest.raises(ValueError, match="edge envelope"):
        boundary.dense_audit(None, 1.7)
    boundary.verify_leaflets()  # the flag is reset after it was reported


@cuda
def test_cuda_surface_parity_equals_the_reference_ray_test():
    from cardioforger.flow import vortical_kernels as kernels
    from cardioforger.flow.leaflet_flow_boundary import (
        surface_contains,
        surface_contains_reference,
    )

    generator = torch.Generator(device="cuda").manual_seed(5)
    # Faceted sphere with near-vertical faces, plus random slivers.
    theta = torch.linspace(0, torch.pi, 25, device="cuda", dtype=torch.float64)
    phi = torch.linspace(0, 2 * torch.pi, 41, device="cuda", dtype=torch.float64)[:-1]
    t, p = torch.meshgrid(theta, phi, indexing="ij")
    vertices = 0.02 * torch.stack((t.sin() * p.cos(), t.sin() * p.sin(), t.cos()), -1)
    faces = []
    for i in range(24):
        for j in range(40):
            a, b = vertices[i, j], vertices[i, (j + 1) % 40]
            c, d = vertices[i + 1, j], vertices[i + 1, (j + 1) % 40]
            faces += [torch.stack((a, b, d)), torch.stack((a, d, c))]
    sliver = torch.rand((200, 3, 3), device="cuda", dtype=torch.float64, generator=generator)
    sliver[:, 2, :2] = sliver[:, 0, :2] + 1e-13 * sliver[:, 2, :2]  # nearly vertical
    faces = torch.cat((torch.stack(faces), 0.03 * sliver))
    points = 0.025 * (
        2 * torch.rand((4000, 3), device="cuda", dtype=torch.float64, generator=generator) - 1
    )
    points[:100, :2] = vertices[5, :20, :2].repeat(5, 1)  # rays through mesh vertices/edges
    expected = surface_contains_reference(points, faces)
    assert expected.any() and not expected.all()
    assert torch.equal(kernels.surface_parity(points, faces), expected)
    assert torch.equal(surface_contains(points, faces), expected)
    # CPU and FP32 inputs keep the reference arithmetic.
    assert torch.equal(surface_contains(points.cpu(), faces.cpu()), expected.cpu())
