"""Stack guard: the default model carries every accepted step, in order.

The default model is the launcher's default profile on the head of the data-version stack
(``main_model.REFERENCE_DATA_VERSION``). Identity strings come from the profile and the data
version's ``main-prepared.json``; nothing below names a data path. Steps that have not landed
are expected-pending (strict xfail): when one lands the test fails until its mark is removed,
and a later data version that drops an accepted step fails outright.
"""

import json
from pathlib import Path

import pytest

from cardioforger.core import main_model, main_simulation

DATA = Path(__file__).resolve().parents[1] / "data"
HEAD = DATA / main_model.REFERENCE_DATA_VERSION

# Data-version steps in stacking order (anatomy suffixes); the hand mesh stays last.
ACCEPTED = (
    "root-continuity-v1",
    "pulmonary-annulus-v1",
    "gv1-pulmonary-trunk-v1",
    "tissue-labels-v1",
    "la-apposition-v1",
    "fibre-q32-v1",
    "ep-canonical-v1",
    "hand-mesh-v1",
)
# Prepared on the head beside the anatomy: the four ring-fit shells (prepare-right-valves
# --all-valves, prepared/ring-valves) that the default stack profile runs.
SHELLS = "right-valve-shells-v1"
PENDING = ()


def _manifest():
    if not (HEAD / "main-prepared.json").is_file():
        pytest.skip(f"external fixture: data/{main_model.REFERENCE_DATA_VERSION} not prepared")
    from cardioforger.core.main_preparation import read_main_manifest

    return read_main_manifest(HEAD)


def _tokens(identity):
    return identity.split("+")


def test_head_identity_has_every_accepted_step_in_order():
    record = _manifest()
    for key in ("model", "anatomy"):
        tokens = _tokens(record[key])
        missing = [step for step in ACCEPTED if step not in tokens]
        assert not missing, f"{key} {record[key]} drops accepted steps {missing}"
        positions = [tokens.index(step) for step in ACCEPTED]
        assert positions == sorted(positions), f"{key} {record[key]} reorders the stack"
        assert tokens[-1] == ACCEPTED[-1] or tokens[-1] in PENDING, "hand-mesh must stay last"
    # The launch contract accepts the head (identity and model options).
    from cardioforger.core import default_stack

    options = json.loads(Path(main_simulation.DEFAULT_PROFILE).read_text())["run_options"]
    assert default_stack.resolve_stack_options(HEAD, record, options) is not None


def test_head_carries_the_ring_fit_shells():
    _manifest()
    from cardioforger.core import default_stack

    ring = HEAD / default_stack.RING_DIRECTORY / "right-valves.json"
    if not ring.is_file():
        pytest.skip("external fixture: prepare-right-valves --all-valves not run on the head")
    assert json.loads(ring.read_text())["schema"] == SHELLS
    assert default_stack.ring_identity(HEAD)["root_bindings"] == {"aortic": 175, "pulmonary": 178}


def test_launcher_default_is_the_stack_head():
    assert Path(main_simulation.REFERENCE_DATA_DIR).name == main_model.REFERENCE_DATA_VERSION
    profile = json.loads(Path(main_simulation.DEFAULT_PROFILE).read_text())
    assert profile["model"] == "default-stack-v1"
    assert main_simulation.FIDELITY_PROFILES["full"] == main_simulation.DEFAULT_PROFILE


def test_tissue_labels_is_idempotent_on_the_head():
    _manifest()
    from cardioforger.core import tissue_labels

    selected, report = tissue_labels.curtain_from_case(HEAD / "prepared/mechanics/case.npz")
    assert len(selected) == 0, report  # a second pass changes zero cells
    labels = json.loads((HEAD / tissue_labels.REPORT).read_text())
    assert labels["changed_cells"] > 0  # the head is the labeled version, not an unlabeled copy
