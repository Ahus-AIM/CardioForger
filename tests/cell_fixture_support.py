"""Explicit shared location of independently exported scalar ionic fixtures."""

import os
from pathlib import Path


def cell_fixture_directory():
    # Keep the earlier GHK override working; the common override takes precedence.
    return Path(
        os.environ.get("CARDIOFORGER_CELL_FIXTURES")
        or os.environ.get("CARDIAC_CELL_FIXTURES")
        or "/tmp/karlsruhe-ep-prepared"
    )
