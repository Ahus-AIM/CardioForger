"""Exact native RV/main-pulmonary wall and explicit native P1 support validation."""

from cardioforger.valves.native_semilunar_wall import (
    NativeSemilunarContract,
    load_native_semilunar_wall,
    native_semilunar_boundary,
    native_semilunar_wall_arrays,
    save_native_semilunar_wall,
    validate_native_semilunar_hinge,
    validate_native_semilunar_wall,
)
from cardioforger.valves.pulmonary_connected_lumen import native_pulmonary_cuff_support

POLICY = "pulmonary-connected-native-face-hinge-v1"
WALL_POLICY = "native-pulmonary-RV-main-root-static-wall-v1"
RUNTIME_SCOPE = "case-reference-held-component-only"
CONTRACT = NativeSemilunarContract(
    name="pulmonary",
    hinge_policy=POLICY,
    wall_policy=WALL_POLICY,
    provenance_key="pulmonary_connected_lumen_provenance_json",
    chamber_surface=130,
    lateral_surface=178,
    external_valve_surface=172,
    external_valve_name="TV172",
    distal_surface=177,
    cap_labels=(("1", "external TV172"), ("2", "distal177")),
    runtime_scope=RUNTIME_SCOPE,
)


def _boundary(case):
    return native_semilunar_boundary(
        case, contract=CONTRACT, cuff_support=native_pulmonary_cuff_support
    )


def native_pulmonary_wall_arrays(case, shell_arrays, *, case_identity):
    """Prepare exact inward RV130/main178 geometry in the original shell frame."""
    return native_semilunar_wall_arrays(
        case,
        shell_arrays,
        case_identity=case_identity,
        contract=CONTRACT,
        boundary_builder=_boundary,
    )


def validate_native_pulmonary_wall(arrays, *, shell_arrays=None):
    """Validate static source mapping, inward topology and nonphysical caps."""
    return validate_native_semilunar_wall(arrays, contract=CONTRACT, shell_arrays=shell_arrays)


def validate_native_pulmonary_hinge(case, shell_arrays, *, case_identity, wall_arrays=None):
    """Require all fixed vertices/segments with exact common global P1 support.

    The old q1 PV has seated vertices but a recorded0.665mm continuous gap.
    Missing explicit native segment support is rejected, never inferred from
    rounded-root correspondence or the separate attachment point audit.
    """
    return validate_native_semilunar_hinge(
        case,
        shell_arrays,
        case_identity=case_identity,
        wall_arrays=wall_arrays,
        contract=CONTRACT,
        boundary_builder=_boundary,
    )


def save_native_pulmonary_wall(path, arrays):
    save_native_semilunar_wall(path, arrays, contract=CONTRACT)


def load_native_pulmonary_wall(path):
    return load_native_semilunar_wall(path, contract=CONTRACT)
