"""Named conditions with a three-valued verdict (passed, failed, unknown).

A check that cannot be evaluated because the number is missing, not finite or was never
measured is ``unknown``; it is never ``passed``. ``summary`` lists every condition by verdict, so a
record names what was checked and what was not.
"""

import math

PASSED, FAILED, UNKNOWN = "passed", "failed", "unknown"


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def condition(value, *, at_least=None, at_most=None, basis):
    """One named condition: ``value`` against a lower and/or an upper limit.

    ``basis`` states where the limit comes from. A value that is absent, not a number or not
    finite gives ``unknown``."""
    number = _number(value)
    row = {"value": None if number is None else number, "basis": basis}
    if at_least is not None:
        row["at_least"] = float(at_least)
    if at_most is not None:
        row["at_most"] = float(at_most)
    if number is None:
        row["verdict"] = UNKNOWN
        row["reason"] = "not measured or not finite"
        return row
    ok = (at_least is None or number >= at_least) and (at_most is None or number <= at_most)
    row["verdict"] = PASSED if ok else FAILED
    return row


def series(values, *, expected_length=None, at_least=None, at_most=None, basis):
    """A condition on every entry of a list (one per frame): the worst entry is judged.

    A missing list, an entry that is not finite, or a length other than ``expected_length`` is
    ``unknown`` (a list that is too short never reads every frame)."""
    if values is None:
        return condition(None, basis=basis, at_least=at_least, at_most=at_most) | {
            "reason": "no value per frame was recorded"
        }
    numbers = [_number(v) for v in values]
    if not numbers or any(n is None for n in numbers):
        return condition(None, basis=basis, at_least=at_least, at_most=at_most) | {
            "reason": "an entry is missing or not finite"
        }
    if expected_length is not None and len(numbers) != expected_length:
        return condition(None, basis=basis, at_least=at_least, at_most=at_most) | {
            "reason": f"{len(numbers)} entries for {expected_length} frames"
        }
    worst = min(numbers) if at_least is not None else max(numbers)
    row = condition(worst, at_least=at_least, at_most=at_most, basis=basis)
    row["frames"] = len(numbers)
    return row


def flag(value, *, basis):
    """A recorded boolean: True passed, False failed, anything else (None) unknown."""
    if value is True:
        return {"verdict": PASSED, "basis": basis}
    if value is False:
        return {"verdict": FAILED, "basis": basis}
    return unknown("not recorded", basis=basis)


def unknown(reason, *, basis):
    return {"verdict": UNKNOWN, "reason": reason, "basis": basis}


def summary(conditions):
    """``{"verdict", "passed", "failed", "unknown"}`` over ``{name: condition}``: failed if any
    condition failed, else unknown if any is unknown, else passed."""
    names = {PASSED: [], FAILED: [], UNKNOWN: []}
    for name, row in conditions.items():
        names[row["verdict"]].append(name)
    verdict = FAILED if names[FAILED] else UNKNOWN if names[UNKNOWN] else PASSED
    return {"verdict": verdict, **names}
