"""Retain ionic arithmetic-policy history apart from physical checkpoint inputs."""

from copy import deepcopy
from uuid import uuid4


def execution_metadata(heart):
    return [
        deepcopy(getattr(population, "execution_metadata", {}))
        for _, population in heart.electrical.populations
    ]


def _policy(item):
    if item.get("arithmetic_policy"):
        return item["arithmetic_policy"]
    if item.get("experimental_arithmetic_policy"):
        return item["experimental_arithmetic_policy"]
    if item.get("mixed_rate_arithmetic", False):
        return item["experimental_precision_policy"]
    return None


def precision_policy(metadata):
    return sorted({_policy(item) for item in metadata if _policy(item) is not None}) or ["fp64"]


def _fingerprint(metadata):
    return [
        (_policy(item), item.get("source_sha256"), item.get("parameter_sha256"))
        for item in (metadata or [])
        if _policy(item) is not None
    ]


def checkpoint_fields(heart):
    """Leave FP64 checkpoints unchanged; record non-FP64 arithmetic histories."""
    metadata = execution_metadata(heart)
    policy = precision_policy(metadata)
    history = getattr(heart, "ionic_precision_history", [])
    if policy == ["fp64"] and not history:
        return {}
    return {
        "ionic_precision_policy": policy,
        "ionic_execution_metadata": metadata,
        "ionic_precision_history": deepcopy(history),
    }


def _label_malformed(item, key):
    return key in item and (not isinstance(item[key], str) or not item[key])


def read_provenance(data):
    policy = data.get("ionic_precision_policy", ["fp64"])
    history = data.get("ionic_precision_history", [])
    metadata = data.get("ionic_execution_metadata")
    if (
        not isinstance(policy, list)
        or not policy
        or not all(isinstance(item, str) and item for item in policy)
        or not isinstance(history, list)
        or not all(isinstance(item, dict) for item in history)
        or (
            metadata is not None
            and (
                not isinstance(metadata, list)
                or not all(isinstance(item, dict) for item in metadata)
                or any(
                    (
                        item.get("mixed_rate_arithmetic", False)
                        and not isinstance(item.get("experimental_precision_policy"), str)
                    )
                    or _label_malformed(item, "experimental_arithmetic_policy")
                    or _label_malformed(item, "arithmetic_policy")
                    for item in metadata
                )
            )
        )
    ):
        raise ValueError("Checkpoint ionic precision provenance is malformed")
    if metadata is not None and precision_policy(metadata) != policy:
        raise ValueError("Checkpoint ionic precision policy and execution metadata disagree")
    if policy != ["fp64"] and metadata is None:
        raise ValueError("Checkpoint experimental ionic precision lacks execution metadata")
    if history and history[-1].get("target_policy") != policy:
        raise ValueError("Checkpoint ionic precision history and current policy disagree")
    return deepcopy((policy, history, metadata))


def restore_provenance(heart, data, source, source_configuration_hash, target_configuration_hash):
    """An arithmetic policy or kernel source change starts a new, traceable run."""
    source_policy, history, source_metadata = source
    target_metadata = execution_metadata(heart)
    target_policy = precision_policy(target_metadata)
    if source_policy != target_policy or _fingerprint(source_metadata) != _fingerprint(
        target_metadata
    ):
        heart.run_id = uuid4().hex
        history.append(
            {
                "source_run_id": data["run_id"],
                "target_run_id": heart.run_id,
                "time_s": data["time_s"],
                "electrical_time_s": heart.electrical.time_seconds,
                "source_policy": source_policy,
                "target_policy": target_policy,
                "source_execution_metadata": source_metadata,
                "target_execution_metadata": target_metadata,
                "source_configuration_sha256": source_configuration_hash,
                "target_configuration_sha256": target_configuration_hash,
                "scientific_histories_preserved": True,
                "scope": (
                    "Arithmetic policy changed; physical equations, state and clock retained"
                ),
            }
        )
    if history:
        heart.ionic_precision_history = history
    elif hasattr(heart, "ionic_precision_history"):
        del heart.ionic_precision_history
