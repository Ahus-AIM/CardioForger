"""Grouped numerical controls, with explicit command and override provenance.

The resolved snapshot is reporting metadata, not a new checkpoint identity. Existing
subsystem configuration identities continue to own restart compatibility.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REGISTRY_PATH = Path(__file__).with_name("configs") / "numerical_policy.json"
# Identity anchor of version 1: editing registry definitions cannot erase a numerical fork.
_RUNTIME_IDENTITY_DEFAULTS = {
    ("coupling", "joint_mechanical_relative"): 1e-5,
    ("coupling", "joint_interface_fraction"): 0.5,
    ("coupling", "joint_secant_relative"): 1e-4,
    ("electrical", "relative"): 1e-10,
    ("electrical", "purkinje_relative"): 1e-12,
    ("electrical", "fp32_recursive_relative"): 1e-07,
    ("electrical", "fp32_true_relative"): 1e-06,
    ("mechanics", "linear_relative"): 1e-10,
    ("mechanics", "skip_relative"): 1e-08,
    ("mechanics", "sufficient_decrease"): 0.0001,
    ("mechanics", "newton_acceptance_factor"): 0.1,
    ("coupling", "interface_volume_acceptance_fraction"): 0.1,
    ("coupling", "interface_volume_ceiling_ml"): 1e-05,
    ("coupling", "momentum_tolerance_mmhg"): 0.1,
    ("coupling", "pressure_shrink_factor"): 0.5,
    ("coupling", "pressure_sufficient_decrease"): 0.0001,
    ("passive_valves", "newton_iterations"): 8,
    ("passive_valves", "relative_tolerance"): 1e-06,
    ("passive_valves", "absolute_tolerance_nm"): 1e-10,
    ("flow", "max_cfl_retries"): 12,
    ("flow", "max_substeps"): 10000,
}

_CONFIGURED_IDENTITY_DEFAULTS = {
    ("electrical", "iterations"): 32,
    ("electrical", "purkinje_iterations"): 20,
    ("electrical", "acceptance_relative"): 2e-10,
    ("mechanics", "linear_iterations"): 240,
    ("mechanics", "newton_iterations"): 4,
    ("mechanics", "acceptance_relative"): 1e-07,
    ("mechanics", "forcing_min"): 0.001,
    ("mechanics", "forcing_max"): 0.1,
    ("mechanics", "forcing_gamma"): 0.9,
    ("mechanics", "forcing_power"): 1.5,
    ("coupling", "iterations"): 8,
    ("coupling", "coarse_iterations"): 10,
    ("coupling", "joint_iterations"): 16,
    ("coupling", "cavity_volume_ml"): 1e-07,
    ("coupling", "joint_linear_relative"): 0.0001,
    ("coupling", "pressure_stopping"): "fixed",
    ("coupling", "pressure_max_increment_mmhg"): 10.0,
    ("coupling", "pressure_max_condition"): 1000000.0,
    ("flow", "iterations"): 512,
    ("flow", "relative"): 0.0001,
    ("flow", "absolute_m_s"): 1e-06,
    ("flow", "target_relative"): 0.0001,
    ("flow", "tolerance_mode"): "relative",
    ("flow", "regularization"): 0.0001,
    ("flow", "cfl"): 0.35,
    ("flow", "max_actual_cfl"): 0.45,
    ("flow", "max_timestep_ms"): 0.25,
}

SIMULATION_COMMANDS = {"simulate"}
FLOW_COMMANDS = {"connected-flow-replay", "connected-flow-video", "vortical-replay"}


@dataclass(frozen=True)
class NumericalCriterion:
    group: str
    name: str
    default: int | float | str
    kind: str
    unit: str
    owner: str
    status: str
    destination: str | None = None
    choices: tuple[str, ...] = ()
    command_defaults: tuple[tuple[str, Any], ...] = ()

    def validate(self, value):
        label = f"{self.group}.{self.name}"
        if self.group == "flow" and self.name == "max_actual_cfl" and value is None:
            return None
        if isinstance(self.default, str):
            if not isinstance(value, str) or value not in self.choices:
                raise ValueError(f"{label} must be one of {self.choices}")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be numeric (not Boolean)")
        elif not math.isfinite(value) or value < 0:
            raise ValueError(f"{label} must be finite and nonnegative")
        elif isinstance(self.default, int) and not isinstance(value, int):
            raise ValueError(f"{label} must be an integer")
        elif value == 0 and self.default > 0:
            raise ValueError(f"{label} must be positive")
        if (
            self.name
            in {"joint_mechanical_relative", "joint_interface_fraction", "joint_secant_relative"}
            and not 0 < value <= 1
        ):
            raise ValueError(f"{label} must be in (0, 1]")
        if self.name == "newton_acceptance_factor" and value > 1:
            raise ValueError(f"{label} must be at most 1")
        return value


def numerical_registry():
    """Read packaged definitions without importing CUDA-dependent subsystems."""
    payload = json.loads(REGISTRY_PATH.read_text())
    return tuple(
        NumericalCriterion(
            group,
            name,
            **{k: v for k, v in record.items() if k not in ("choices", "command_defaults")},
            choices=tuple(record.get("choices", ())),
            command_defaults=tuple(record.get("command_defaults", {}).items()),
        )
        for group, records in payload["groups"].items()
        for name, record in records.items()
    )


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate numerical configuration key: {key}")
        result[key] = value
    return result


def load_numerical_config(path):
    """Load a partial grouped override; reject typos, duplicates and unsafe values."""
    payload = json.loads(Path(path).read_text(), object_pairs_hook=_pairs)
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "groups"}:
        raise ValueError("Numerical config requires exactly schema_version and groups")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("Unsupported numerical config schema_version")
    groups = payload["groups"]
    if not isinstance(groups, dict):
        raise ValueError("Numerical config groups must be an object")
    registry = {(item.group, item.name): item for item in numerical_registry()}
    known_groups = {item.group for item in registry.values()}
    for group, values in groups.items():
        if group not in known_groups or not isinstance(values, dict):
            raise ValueError(f"Unknown or invalid numerical group: {group}")
        for key, value in values.items():
            criterion = registry.get((group, key))
            if criterion is None:
                raise ValueError(f"Unknown numerical criterion: {group}.{key}")
            if criterion.status == "inventory_only":
                raise ValueError(
                    f"{group}.{key} is inventory-only; its owning implementation is authoritative"
                )
            criterion.validate(value)
    return groups


def _applicable(group, command):
    return group == "admissibility" or (group == "flow") == (command in FLOW_COMMANDS)


@dataclass(frozen=True)
class ResolvedNumericalPolicy:
    command: str
    groups: dict
    sources: dict
    updates: dict
    configured_keys: tuple[tuple[str, str], ...] = ()
    inactive_groups: dict = field(default_factory=dict)

    def value(self, group, key):
        return self.groups[group][key]

    def apply(self, namespace):
        """Apply configured CLI fields only; preserve untouched None/restart intent."""
        for destination, value in self.updates.items():
            setattr(namespace, destination, value)
        return namespace

    def to_dict(self):
        return json.loads(
            json.dumps(
                {
                    "schema_version": 1,
                    "command": self.command,
                    "groups": self.groups,
                    "sources": self.sources,
                    "configured_keys": self.configured_keys,
                    "inactive_groups": self.inactive_groups,
                    "checkpoint_identity": "owned by existing subsystem configuration identities",
                }
            )
        )

    def to_config(self):
        """Export a runnable override file, excluding fixed inventory-only entries."""
        groups = {}
        for item in numerical_registry():
            if item.status != "inventory_only" and item.name in self.groups.get(item.group, {}):
                groups.setdefault(item.group, {})[item.name] = self.value(item.group, item.name)
        groups.update(json.loads(json.dumps(self.inactive_groups)))
        return {"schema_version": 1, "groups": json.loads(json.dumps(groups))}

    def with_actual_values(self, group, values):
        """Return an independent snapshot of actual constructor/prepared defaults."""
        groups = json.loads(json.dumps(self.groups))
        sources = json.loads(json.dumps(self.sources))
        registry = {(item.group, item.name): item for item in numerical_registry()}
        for key, value in values.items():
            item = registry.get((group, key))
            if item is None:
                raise ValueError(f"Unknown actual numerical criterion: {group}.{key}")
            item.validate(value)
            if sources.get(group, {}).get(key, "registry") in ("registry", "actual_instance"):
                groups.setdefault(group, {})[key] = value
                sources.setdefault(group, {})[key] = "actual_instance"
        return ResolvedNumericalPolicy(
            self.command,
            groups,
            sources,
            dict(self.updates),
            self.configured_keys,
            json.loads(json.dumps(self.inactive_groups)),
        )

    def overview(self):
        lines = [f"Numerical policy ({self.command}; schema 1)"]
        for item in numerical_registry():
            if item.name in self.groups.get(item.group, {}):
                value = self.value(item.group, item.name)
                source = self.sources[item.group][item.name]
                lines.append(
                    f"{item.group}.{item.name} = {value} [{item.unit}; "
                    f"{item.kind}; {source}; {item.status}] owner: {item.owner}"
                )
        if self.inactive_groups:
            lines.append(
                "Inactive configured groups for this stage: " + ", ".join(self.inactive_groups)
            )
        return "\n".join(lines)


def resolve_numerical_policy(command, namespace=None, *, config_path=None, explicit_options=()):
    """Precedence: registry < parsed command/profile < JSON < explicit CLI flags."""
    if command not in SIMULATION_COMMANDS | FLOW_COMMANDS:
        raise ValueError(f"Unsupported numerical policy command: {command}")
    overrides = load_numerical_config(config_path) if config_path is not None else {}
    explicit = {
        name.removeprefix("--").replace("-", "_").split("=")[0] for name in explicit_options
    }
    groups, sources, updates = {}, {}, {}
    for item in numerical_registry():
        if not _applicable(item.group, command):
            continue
        value = dict(item.command_defaults).get(command, item.default)
        source = "registry"
        parsed = getattr(namespace, item.destination, None) if item.destination else None
        if parsed is not None:
            value, source = parsed, "command/profile"
        configured = item.name in overrides.get(item.group, {})
        if configured:
            value, source = overrides[item.group][item.name], "config"
        if item.destination in explicit and parsed is not None:
            value, source = parsed, "explicit CLI"
        item.validate(value)
        groups.setdefault(item.group, {})[item.name] = value
        sources.setdefault(item.group, {})[item.name] = source
        if configured and item.destination and item.destination not in explicit:
            updates[item.destination] = value
    if groups.get("mechanics", {}).get("forcing_min", 0) > groups.get("mechanics", {}).get(
        "forcing_max", 1
    ):
        raise ValueError("mechanics.forcing_min must not exceed forcing_max")
    mechanics = groups.get("mechanics")
    if mechanics is not None and "skip_relative" not in overrides.get("mechanics", {}):
        mechanics["skip_relative"] = (
            mechanics["acceptance_relative"] * mechanics["newton_acceptance_factor"]
        )
        sources["mechanics"]["skip_relative"] = (
            "derived: acceptance_relative * newton_acceptance_factor"
        )
    return ResolvedNumericalPolicy(
        command,
        groups,
        sources,
        updates,
        tuple(
            (group, key)
            for group, values in overrides.items()
            for key in values
            if _applicable(group, command)
        ),
        {
            group: json.loads(json.dumps(values))
            for group, values in overrides.items()
            if not _applicable(group, command)
        },
    )


def apply_cli_policy(args, explicit_dests=()):
    policy = resolve_numerical_policy(
        args.command,
        args,
        config_path=getattr(args, "numerics_config", None),
        explicit_options=explicit_dests,
    )
    policy.apply(args)
    args.numerical_policy = policy
    args.numerical_policy_snapshot = policy.to_dict()
    return args.numerical_policy_snapshot


def numerical_value(owner, group, key, default):
    """Read per-instance policy, falling back for older and direct constructors."""
    policy = getattr(owner, "numerical_policy", None)
    if isinstance(policy, ResolvedNumericalPolicy):
        if policy.sources.get(group, {}).get(key) == "registry":
            return default
        return policy.groups.get(group, {}).get(key, default)
    if isinstance(policy, dict):
        if policy.get("sources", {}).get(group, {}).get(key) == "registry":
            return default
        return policy.get("groups", {}).get(group, {}).get(key, default)
    return default


def numerical_policy_identity(owner):
    """Only nondefault runtime controls extend older checkpoint identities."""
    policy = getattr(owner, "numerical_policy", None)
    groups = (
        policy.groups
        if isinstance(policy, ResolvedNumericalPolicy)
        else (policy.get("groups", {}) if isinstance(policy, dict) else {})
    )
    configured = set(
        policy.configured_keys
        if isinstance(policy, ResolvedNumericalPolicy)
        else (tuple(pair) for pair in policy.get("configured_keys", ()))
        if isinstance(policy, dict)
        else ()
    )
    changed = {}
    for item in numerical_registry():
        is_configured = (item.group, item.name) in configured
        if item.status == "runtime" or (item.status == "configurable" and is_configured):
            sources = (
                policy.sources
                if isinstance(policy, ResolvedNumericalPolicy)
                else (policy.get("sources", {}) if isinstance(policy, dict) else {})
            )
            if (
                not is_configured
                and sources.get(item.group, {}).get(item.name) == "actual_instance"
            ):
                continue
            value = groups.get(item.group, {}).get(item.name, item.default)
            baseline = {**_RUNTIME_IDENTITY_DEFAULTS, **_CONFIGURED_IDENTITY_DEFAULTS}.get(
                (item.group, item.name)
            )
            if baseline is None or value != baseline:
                changed.setdefault(item.group, {})[item.name] = item.validate(value)
    return {"policy": "numerical-stopping-v1", "groups": changed} if changed else None


def pop_numerical_policy(configuration):
    """Remove and validate the optional runtime-only checkpoint identity."""
    if "numerical_stopping" not in configuration:
        return None
    payload = configuration.pop("numerical_stopping")
    if (
        not isinstance(payload, dict)
        or set(payload) != {"policy", "groups"}
        or payload["policy"] != "numerical-stopping-v1"
        or not isinstance(payload["groups"], dict)
    ):
        raise ValueError("Invalid numerical stopping checkpoint identity")
    registry = {
        (item.group, item.name): item
        for item in numerical_registry()
        if item.status in ("runtime", "configurable")
    }
    for group, values in payload["groups"].items():
        if not isinstance(values, dict) or group not in {g for g, _ in registry}:
            raise ValueError("Invalid numerical stopping checkpoint group")
        for key, value in values.items():
            item = registry.get((group, key))
            if item is None:
                raise ValueError(f"Invalid numerical stopping checkpoint key: {group}.{key}")
            item.validate(value)

    class Saved:
        pass

    saved = Saved()
    saved.numerical_policy = {
        **payload,
        "configured_keys": [
            (group, key) for group, values in payload["groups"].items() for key in values
        ],
    }

    return numerical_policy_identity(saved)


def with_actual_numerical_values(owner, group, values):
    """Attach independent actual-value metadata without modifying a shared policy."""
    policy = getattr(owner, "numerical_policy", None)
    if isinstance(policy, dict):
        policy = ResolvedNumericalPolicy(
            policy.get("command", "direct"),
            policy.get("groups", {}),
            policy.get("sources", {}),
            {},
            tuple(tuple(pair) for pair in policy.get("configured_keys", ())),
            policy.get("inactive_groups", {}),
        )
    if policy is None:
        policy = ResolvedNumericalPolicy("direct", {}, {}, {})
    if not isinstance(policy, ResolvedNumericalPolicy):
        raise ValueError("Invalid attached numerical policy")
    owner.numerical_policy = policy.with_actual_values(group, values)
    return owner.numerical_policy.to_dict()


def format_numerical_overview(policy):
    """Render a grouped Markdown table without loading simulation modules."""
    lines = [
        f"# Numerical policy: {policy.command}",
        "",
        "Registry/command context; prepared constructor values are unknown until loaded.",
        "",
    ]
    if policy.inactive_groups:
        lines.extend(
            ["Inactive configured groups for this stage: " + ", ".join(policy.inactive_groups), ""]
        )
    for group, values in policy.groups.items():
        lines.extend(
            [
                f"## {group}",
                "",
                "| Criterion | Value | Unit | Kind | Status | Provenance | Owner |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in numerical_registry():
            if item.group == group and item.name in values:
                cells = [
                    item.name,
                    str(values[item.name]),
                    item.unit,
                    item.kind,
                    item.status,
                    policy.sources[group][item.name],
                    item.owner,
                ]
                lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    """CPU-only registry overview/export entry point."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--command", choices=sorted(SIMULATION_COMMANDS | FLOW_COMMANDS), default="simulate"
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--format", choices=("markdown", "json", "config"), default="markdown")
    args = parser.parse_args(argv)
    try:
        policy = resolve_numerical_policy(args.command, config_path=args.config)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.format == "markdown":
        print(format_numerical_overview(policy))
    else:
        print(
            json.dumps(
                policy.to_config() if args.format == "config" else policy.to_dict(),
                indent=2,
                allow_nan=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
