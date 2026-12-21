"""Launch refusal when a contact start-up solve is not accepted (startup acceptance require)."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.cli import StartupNotAcceptedError, require_accepted_startup
from cardioforger.components.ct_mesh.first_beat import LAUNCH_OPTIONS
from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances


def _heart(rows):
    return SimpleNamespace(
        startup_diagnostics=None if rows is None else torch.tensor(rows, dtype=torch.float64),
        acceptance_tolerances=AcceptanceTolerances(),
    )


def test_accepted_startup_passes():
    require_accepted_startup(_heart([[1.3e-8, 0.83], [1e-7, 0.84]]))
    require_accepted_startup(_heart(None))


@pytest.mark.parametrize(
    ("row", "solve"),
    [([3.32e-3, 0.84], 2), ([1.56e-7, 0.84], 2), ([1e-9, 0.0], 2), ([float("nan"), 0.8], 2)],
)
def test_unaccepted_startup_refuses_with_numbers(row, solve):
    with pytest.raises(StartupNotAcceptedError, match=rf"solves \[{solve}\]") as error:
        require_accepted_startup(_heart([[1e-8, 0.83], row, [1e-8, 0.84]]))
    assert "1.000e-08 / J 0.830" in str(error.value)


def test_ct_launch_requires_accepted_startup():
    assert LAUNCH_OPTIONS["startup-acceptance"] == "require"
