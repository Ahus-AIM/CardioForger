"""What an accepted step does about electrical cells that went inside out.

The feedback kernel replaces an inverted cell's deformation by identity F (J=1) and
flags it (``invalid_elements`` code 1). ``strict`` rejects such a step, as public steps
always did. ``log`` accepts it, saves every cell with its time beside the run and stops
the run when too many cells fail at once. Only this one count is ever tolerated.

The limit is measured, not guessed. Most cells invalid at once in the saved diagnostic
runs: 57 at 295-298 ms on the older rims-v2 attempt (91 cells over the beat,
a worse mesh), 2 on the final mesh in each of the finished RBBB and reduced LV tension
runs (three beats each). 200 is 3.5 times the worst seen and 0.003 % of the 7.15 million
EP cells. It is a count of cells, so a coarse EP companion gets the same number on far
fewer cells.

Torch-free on purpose: the launcher and the catalog read these records without CUDA.
"""

import json
from dataclasses import dataclass
from pathlib import Path

INVALID_DEFORMATION_LABEL = "feedback_current_invalid_deformation_count"
DEFAULT_SIMULTANEOUS_LIMIT = 200
LOG_FILE = "invalid-deformation-cells.csv"
STOP_FILE = "invalid-deformation-stop.json"
LOG_HEADER = "time_s,cell\n"
IDENTITY_KEY = "invalid_deformation_policy"


@dataclass(frozen=True)
class InvalidDeformationPolicy:
    mode: str = "strict"
    limit: int | None = None

    def __post_init__(self):
        if self.mode not in ("strict", "log"):
            raise ValueError("Invalid-deformation policy must be strict or log")
        if self.mode == "strict" and self.limit is not None:
            raise ValueError("An invalid-deformation limit applies to the log policy only")
        if self.mode == "log" and (
            isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 0
        ):
            raise ValueError("The invalid-deformation limit must be a nonnegative whole number")

    @classmethod
    def from_options(cls, mode="strict", limit=None):
        if mode == "log" and limit is None:
            limit = DEFAULT_SIMULTANEOUS_LIMIT
        return cls(mode, limit)

    @property
    def logging(self):
        return self.mode == "log"

    def over_limit(self, count):
        return self.logging and count > self.limit

    def rejects(self, feedback_counts):
        """Decide on one step's transferred feedback counts (label to integer)."""
        return any(
            value != 0
            and not (self.logging and label == INVALID_DEFORMATION_LABEL and value <= self.limit)
            for label, value in feedback_counts.items()
        )

    def record(self):
        """Describe the policy for receipts; strict is explicit here, never assumed."""
        return (
            {"mode": "log", "max_simultaneous_cells": self.limit}
            if self.logging
            else {"mode": "strict"}
        )

    def identity(self):
        """Configuration identity; strict adds nothing, so old identities stay valid."""
        return self.record() if self.logging else None


STRICT_INVALID_DEFORMATION = InvalidDeformationPolicy()


def _read_rows(path, *, before_s=None):
    """Parse a saved log. A crash can only cut the last line, which is then dropped."""
    text = Path(path).read_text()
    lines = text.split("\n")
    complete, partial = lines[:-1], lines[-1]
    if not complete or complete[0] + "\n" != LOG_HEADER:
        if not complete and partial and LOG_HEADER.startswith(partial):
            return []
        raise ValueError(f"Not an invalid-deformation log: {path}")
    rows = []
    for number, line in enumerate(complete[1:], start=2):
        time_text, _, cell = line.partition(",")
        try:
            row = (time_text, int(cell), float(time_text))
        except ValueError:
            raise ValueError(f"Malformed row {number} in {path}") from None
        if before_s is None or row[2] < before_s - 1e-9:
            rows.append(row[:2])
    return rows


class _Tally:
    def __init__(self):
        self.cells = set()
        self.rows = 0
        self.steps = 0
        self.worst = 0
        self.worst_time = None
        self.first_time = None
        self.last_time = None

    def add(self, time_text, cells):
        count = len(cells)
        self.cells.update(cells)
        self.rows += count
        self.steps += 1
        if count > self.worst:
            self.worst, self.worst_time = count, float(time_text)
        if self.first_time is None:
            self.first_time = float(time_text)
        self.last_time = float(time_text)

    def fields(self):
        return {
            "total_cells": len(self.cells),
            "worst_simultaneous": self.worst,
            "worst_simultaneous_time_s": self.worst_time,
            "affected_steps": self.steps,
            "cell_steps": self.rows,
            "first_time_s": self.first_time,
            "last_time_s": self.last_time,
        }


def _tally(rows):
    grouped = {}
    for time_text, cell in rows:
        grouped.setdefault(time_text, []).append(cell)
    tally = _Tally()
    for time_text, cells in grouped.items():
        tally.add(time_text, cells)
    return tally


def _stop_summary(stop):
    return None if stop is None else {key: stop[key] for key in ("time_s", "count", "limit")}


def _header(policy):
    return {
        "policy": policy.mode,
        "limit": policy.limit,
        "log_file": LOG_FILE,
        "time_meaning": "start of the accepted step, whose geometry the flags describe",
    }


def read_summary(output, policy):
    """Summarize a run from its saved files; a missing log is unknown, not zero."""
    output = Path(output)
    path = output / LOG_FILE
    tally = _tally(_read_rows(path)) if path.is_file() else None
    fields = (
        tally.fields()
        if tally is not None
        else {
            key: None
            for key in (
                "total_cells",
                "worst_simultaneous",
                "worst_simultaneous_time_s",
                "affected_steps",
                "cell_steps",
                "first_time_s",
                "last_time_s",
            )
        }
    )
    stop_path = output / STOP_FILE
    stop = json.loads(stop_path.read_text()) if stop_path.is_file() else None
    return {**_header(policy), **fields, "hard_stop": _stop_summary(stop)}


class InvalidDeformationLog:
    """Accepted-step log beside a run; rejected attempts never reach it.

    ``resume_clock_s`` keeps saved rows of steps that began before the checkpoint clock
    and drops later ones, which the resumed run will produce again. A resume into a new
    directory continues the log next to its checkpoint (``carry_from``), so a run keeps
    the seed's cells and an earlier segment's. An electrical rest fork must not carry:
    its EP may be another mesh with other cell numbers.
    """

    def __init__(self, output, policy, *, resume_clock_s=None, carry_from=None):
        self.output, self.policy = Path(output), policy
        self.path = self.output / LOG_FILE
        existing = self.path.is_file()
        if existing and resume_clock_s is None:
            raise ValueError(f"Output already has an invalid-deformation log: {self.path}")
        source = self.path if existing else carry_from
        rows = (
            _read_rows(source, before_s=resume_clock_s)
            if source is not None and Path(source).is_file()
            else []
        )
        self.carried_from = (
            str(source) if rows and not existing and carry_from is not None else None
        )
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(LOG_HEADER + "".join(f"{t},{c}\n" for t, c in rows))
        temporary.replace(self.path)
        self.tally = _tally(rows)
        self.stop = None
        stale = self.output / STOP_FILE
        if stale.is_file():
            number = 1
            while stale.with_name(f"{stale.stem}.previous{number}.json").exists():
                number += 1
            stale.replace(stale.with_name(f"{stale.stem}.previous{number}.json"))

    def record(self, time_s, cells):
        """Append one accepted step. Called only on steps that have invalid cells."""
        key = f"{time_s:.6f}"
        with self.path.open("a") as stream:
            stream.write("".join(f"{key},{cell}\n" for cell in cells))
        self.tally.add(key, cells)

    def record_stop(self, stop):
        """Save the rejected step that broke the limit; its cells stay out of the log."""
        self.stop = dict(stop)
        temporary = self.output / (STOP_FILE + ".tmp")
        temporary.write_text(json.dumps(self.stop, indent=2) + "\n")
        temporary.replace(self.output / STOP_FILE)

    def summary(self):
        return {
            **_header(self.policy),
            **self.tally.fields(),
            "hard_stop": _stop_summary(self.stop),
            **({"carried_from": self.carried_from} if self.carried_from else {}),
        }
