"""Exact native LV/main-aortic wall and opt-in direct P1 hinge validation.

The shared semilunar core retains the original AV validation and source-policy
semantics. AV source selection remains independent from the pulmonary domain.
"""

from cardioforger.valves.aortic_connected_lumen import native_aortic_cuff_support
from cardioforger.valves.native_semilunar_wall import (
    NativeSemilunarContract,
    load_native_semilunar_wall,
    native_semilunar_boundary,
    native_semilunar_wall_arrays,
    save_native_semilunar_wall,
    validate_native_semilunar_hinge,
    validate_native_semilunar_wall,
)

POLICY = "aortic-connected-native-face-hinge-v3"
WALL_POLICY = "native-aortic-LV-main-root-static-wall-v1"
RUNTIME_SCOPE = "case-reference-held-component-only"
CONTRACT = NativeSemilunarContract(
    name="aortic",
    hinge_policy=POLICY,
    wall_policy=WALL_POLICY,
    provenance_key="aortic_connected_lumen_provenance_json",
    chamber_surface=131,
    lateral_surface=175,
    external_valve_surface=171,
    external_valve_name="MV171",
    distal_surface=176,
    cap_labels=(("1", "external MV171"), ("2", "distal176")),
    runtime_scope=RUNTIME_SCOPE,
)


def _boundary(case):
    return native_semilunar_boundary(
        case, contract=CONTRACT, cuff_support=native_aortic_cuff_support
    )


def native_aortic_wall_arrays(case, shell_arrays, *, case_identity):
    """Prepare a static inward native wall without changing any source geometry."""
    return native_semilunar_wall_arrays(
        case,
        shell_arrays,
        case_identity=case_identity,
        contract=CONTRACT,
        boundary_builder=_boundary,
    )


def validate_native_aortic_wall(arrays, *, shell_arrays=None):
    """Validate portable source IDs, frame, inward topology and cap ownership."""
    return validate_native_semilunar_wall(arrays, contract=CONTRACT, shell_arrays=shell_arrays)


def validate_native_aortic_hinge(case, shell_arrays, *, case_identity, wall_arrays=None):
    """Validate complete native P1 support; never infer older cage correspondence."""
    return validate_native_semilunar_hinge(
        case,
        shell_arrays,
        case_identity=case_identity,
        wall_arrays=wall_arrays,
        contract=CONTRACT,
        boundary_builder=_boundary,
    )


def save_native_aortic_wall(path, arrays):
    save_native_semilunar_wall(path, arrays, contract=CONTRACT)


def load_native_aortic_wall(path):
    return load_native_semilunar_wall(path, contract=CONTRACT)
