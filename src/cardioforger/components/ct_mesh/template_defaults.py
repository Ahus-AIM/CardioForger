"""The default configuration set of a new heart on the template route.

A heart needs no per-case config file: ``configs/rebuild-template-default.json`` and the chain
configs it names (``coronary-template-default.json``, ``fat_chain/configs/template-default.json``,
``whole-model-template-default.json``) hold the settings of every new heart (stub pose stage,
opening readback, atlas trees in seed order 7, 2, 4 behind the QA gate with ``bounded_arc`` and the
``connect_or_trim`` fallback, opening field cap 30, shell fat, aortic wall target 0.80). The case
number is the one input, written wherever ``{case}`` stands (labels, registry text, pack names). The
fitted node positions come from the seed pack (``template_heart pack-from-fit``).

A per-case file ``configs/rebuild-case<N>-template.json`` takes precedence: it is how the accepted
hearts pin their identities. What can differ between hearts is therefore either a recorded output of
a stage or an input; the only value of a per-case file that is a choice is the aortic wall target
(146: 0.4253, set by hand for its smaller aorta; the default 0.80 has no per-heart rule), and
``fat_from_pack`` / ``recorded`` for hearts with accepted files.
"""

from __future__ import annotations

import json
from pathlib import Path

GENERIC_REBUILD = "configs/rebuild-template-default.json"
CHAIN_CONFIG_KEYS = (
    ("coronary_config", "coronary.json"),
    ("fat_config", "fat.json"),
    ("whole_model_config", "whole-model.json"),
)


class DefaultsError(ValueError):
    """The case number is not usable."""


def package_path(relative):
    return Path(__file__).parent / relative


def instantiate(value, case):
    """``value`` with ``{case}`` replaced by the case number in every string."""
    if isinstance(value, str):
        return value.replace("{case}", str(case))
    if isinstance(value, dict):
        return {k: instantiate(v, case) for k, v in value.items()}
    if isinstance(value, list):
        return [instantiate(v, case) for v in value]
    return value


def check_case(case):
    case = str(case)
    if not case.isdigit():
        raise DefaultsError(f"case must be a number, not {case!r}")
    return case


def default_set(case):
    """The four default configs of ``case`` as dicts: rebuild (chain config keys still name the
    package files), coronary, fat, whole model."""
    case = check_case(case)
    raw = json.loads(package_path(GENERIC_REBUILD).read_text())
    chains = {
        key: instantiate(json.loads(package_path(raw[key]).read_text()), case)
        for key, _ in CHAIN_CONFIG_KEYS
    }
    return instantiate(raw, case), chains


def write_default_set(case, folder):
    """Write the default set of ``case`` into ``folder`` (chain configs by absolute path in the
    rebuild config) and return the rebuild config path."""
    case = check_case(case)
    rebuild, chains = default_set(case)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for key, name in CHAIN_CONFIG_KEYS:
        (folder / name).write_text(json.dumps(chains[key], indent=2) + "\n")
        rebuild[key] = str(folder / name)
    rebuild["resolved_from"] = f"{GENERIC_REBUILD} for case {case}"
    path = folder / "rebuild.json"
    path.write_text(json.dumps(rebuild, indent=2) + "\n")
    return path
