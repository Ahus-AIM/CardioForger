"""Explicit native-table electrical timesteps and checkpoint clock forks."""

import math
from copy import deepcopy

TABLE_POLICY = "pinned C++ InitTable at the configured dt, without rescaling"
CLOCK_POLICY = "v1: add integer origin and update ticks before converting to seconds"


def electrical_clock_time(steps, dt_seconds, origin=0.0, *, clock_mode="endpoint"):
    """Add tick-aligned fork origins before conversion, preserving stimulus edges."""
    step_ticks = steps * round(dt_seconds * 1e10)
    if clock_mode == "upstream":
        return origin + step_ticks * 1e-10
    if clock_mode != "endpoint":
        raise ValueError("Electrical clock mode is unrecognized")
    if origin == 0:
        return step_ticks * 1e-10
    origin_ticks = round(origin * 1e10)
    if abs(origin - origin_ticks * 1e-10) <= 1e-12:
        return (origin_ticks + step_ticks) * 1e-10
    return origin + step_ticks * 1e-10


def electrical_study_options(args):
    """Keep 10 us unchanged; require native tables for the 5 us reference or 20 us step."""
    microseconds = getattr(args, "electrical_timestep_us", 10)
    fixtures = getattr(args, "electrical_cell_fixtures", None)
    if microseconds not in (5, 10, 20):
        raise ValueError("Electrical timestep study supports 5, 10 or 20 us")
    if microseconds == 10:
        if fixtures is not None:
            raise ValueError("Custom electrical cell fixtures require an explicit 5 or 20 us study")
        return (
            {"clock_mode": "endpoint"} if getattr(args, "electrical_endpoint_clock", False) else {}
        )
    if fixtures is None:
        raise ValueError(
            f"The {microseconds} us study requires independently generated electrical cell fixtures"
        )
    return {
        "dt_seconds": float(f"{microseconds}e-6"),
        "cell_fixtures": fixtures,
        "clock_mode": "endpoint",
    }


def without_electrical_integration(metadata):
    """Remove only declared time/table identity; retain all unrelated physics."""
    if metadata is None:
        return None
    result = dict(metadata)
    for name in ("dt_seconds", "prepared_dt_seconds", "cell_fixtures"):
        result.pop(name, None)
    integration = dict(result.pop("experimental_time_integration", {}))
    tables = integration.pop("tables", TABLE_POLICY)
    if tables != TABLE_POLICY:
        raise ValueError("Unrecognized electrical table integration policy")
    if integration.pop("clock_arithmetic", CLOCK_POLICY) != CLOCK_POLICY:
        raise ValueError("Unrecognized electrical clock arithmetic policy")
    for name in ("clock_mode", "time_origin_seconds"):
        integration.pop(name, None)
    if integration:
        result["experimental_time_integration"] = integration
    return result


def metadata_at_origin(metadata, origin):
    result = deepcopy(metadata)
    if result is not None and "experimental_time_integration" in result:
        result["experimental_time_integration"]["time_origin_seconds"] = origin
    return result


def checkpoint_electrical_time(electrical):
    """Read the accepted next-update timestamp using the source integration grid."""
    if electrical.get("clock_mode", "upstream") not in ("upstream", "endpoint"):
        raise ValueError("Checkpoint electrical clock mode is unrecognized")
    computed = electrical_clock_time(
        electrical["steps"],
        electrical["dt_seconds"],
        electrical.get("time_origin_seconds", 0.0),
        clock_mode=electrical.get("clock_mode", "upstream"),
    )
    timestamp = electrical.get("time_seconds", computed)
    if not math.isfinite(timestamp) or abs(timestamp - computed) > 1e-10:
        raise ValueError("Checkpoint electrical timestamp is inconsistent with its native clock")
    inclusive = electrical.get("clock_mode", "upstream") == "upstream"
    if electrical["steps"] != electrical["requested_steps"] + int(inclusive):
        raise ValueError("Electrical timestep fork requires a complete accepted coupling interval")
    return timestamp


DERIVED_TABLE_POLICY = (
    "v1: Courtemanche exptau_* tables at k*dt are the native C++ dt tables raised to the "
    "integer power k (exact identity exp(-k x) = exp(-x)^k, a few ulp of rounding); every "
    "other parameter/table/initial value is copied bitwise; OHara fixtures hold no "
    "timestep-dependent data. One-step reference records are set to NaN (not valid at k*dt)."
)


def derive_multiple_timestep_fixtures(source, output, multiple=2):
    """Write ionic fixtures for an integer multiple of the native 10 us tables.

    Only the 12 Courtemanche ``exptau_*`` lookup tables depend on the timestep
    (``CourtemancheParameters::InitTable``: ``exp(-tinc * rate(V))``); OHara's
    timestep tables are disabled upstream and its rates are evaluated in the
    kernel with the runtime step. Rather than re-running the C++ exporter, the
    dt-dependent tables are raised to ``multiple``; the result differs from a
    native ``InitTable`` at ``multiple*dt`` by rounding only. The sidecar records
    this derivation so it is never mistaken for an independent native export.
    """
    import hashlib
    import json
    from pathlib import Path

    import numpy as np

    from cardioforger.electrical.ep_prepare import CELL_MODELS
    from cardioforger.electrical.ionic import CellData, supported_ionic_timestep

    if type(multiple) is not int or multiple < 2:
        raise ValueError("Derived fixtures need an integer timestep multiple of at least 2")
    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new derived fixture directory")
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, model in sorted(set(CELL_MODELS.values())):
        path = source / f"{name}.bin"
        data = CellData.load(path, model)
        native = data.metadata["dt_seconds"]
        if native != 1e-5:
            raise ValueError("Derivation starts from native 10 us fixtures")
        dt = supported_ionic_timestep(native * multiple)
        values = np.fromfile(path, dtype="<f8")
        nparams = len(data.metadata["parameters"]) + len(data.metadata["scalar_members"])
        tables = data.metadata["tables"]
        start = 4 + nparams
        derived = []
        for index, table in enumerate(tables):
            if table.startswith("exptau_"):
                row = slice(start + index * 4000, start + (index + 1) * 4000)
                if not (np.isfinite(values[row]).all() and (values[row] >= 0).all()):
                    raise ValueError(f"Unexpected native table values in {name}:{table}")
                values[row] = values[row] ** multiple
                derived.append(table)
        if model == "courtemanche" and len(derived) != 12:
            raise ValueError("Courtemanche fixture table layout changed")
        if model == "ohara" and derived:
            raise ValueError("OHara fixtures unexpectedly contain timestep tables")
        references = start + len(tables) * 4000 + len(data.metadata["states"])
        values[references:] = np.nan
        values.astype("<f8").tofile(output / f"{name}.bin")
        sidecar = {
            "model": model,
            "source_revision": data.metadata["source_revision"],
            "source_sha256": data.metadata["source_sha256"],
            "dt_seconds": dt,
            "derivation": {
                "policy": DERIVED_TABLE_POLICY,
                "multiple": multiple,
                "native_fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "derived_tables": derived,
            },
        }
        (output / f"{name}.json").write_text(json.dumps(sidecar, indent=2) + "\n")
        report[name] = {"derived_tables": len(derived), "dt_seconds": dt}
    return report
