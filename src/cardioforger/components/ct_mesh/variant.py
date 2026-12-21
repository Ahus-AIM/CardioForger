"""A named variant of a heart: the solver settings of a run that differ from the default ones.

The overlay is a JSON file (``ct-variant-v1``)::

    {"schema": "ct-variant-v1", "name": "afterload-up",
     "settings": {"Plugins.Circulation.Circs.Circ_1.CircParameters.SysPerResist":
                     {"multiply": 1.5, "unit": "mmHg*s/ml"}},
     "sac": {"added_fluid_ml": 20.0},
     "aortic_wall": {"target_share_of_sys_art_compli": 0.60},
     "cycle_length_s": 0.6,
     "circulation_reference_lv_ml": 75.7,
     "electrical": {"conduction": {...}, "ventricular_foci": [...]}}

``apply_settings`` writes the derived XML next to the run: the template text with the named leaves
replaced and every other byte unchanged; the file is read back through the settings tree and each
leaf is checked against its expected value. The overlay and its sha256 (``Variant.sha256``, the
canonical JSON of the overlay) go into every receipt of the run.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from . import cycle, electrical_variant

SCHEMA = "ct-variant-v1"
SAC_KEYS = ("added_fluid_ml", "capacity_reduction_ml")
WALL_KEYS = ("target_share_of_sys_art_compli",)
SETTING_PREFIXES = ("Plugins.Circulation.Circs.Circ_1.", "Materials.Mat_3")


class VariantError(ValueError):
    """A named refusal of an overlay."""


@dataclass(frozen=True)
class Variant:
    name: str
    overlay: dict
    sha256: str

    @property
    def settings(self):
        return self.overlay.get("settings") or {}

    @property
    def sac(self):
        return self.overlay.get("sac") or {}

    @property
    def aortic_wall(self):
        return self.overlay.get("aortic_wall") or {}

    @property
    def cycle_length_s(self):
        """The overlay's cycle length, or the default one when it names none."""
        return float(self.overlay.get("cycle_length_s", cycle.DEFAULT_CYCLE_S))

    @property
    def circulation_reference_lv_ml(self):
        """The overlay's left ventricular volume for the circulation scale, or ``None``."""
        value = self.overlay.get("circulation_reference_lv_ml")
        return None if value is None else float(value)

    @property
    def electrical(self):
        return self.overlay.get("electrical") or {}

    def check_heart(self, sha256):
        """A mesh-conditioned overlay applies only to the heart that provided its measurements."""
        expected = self.overlay.get("heart_sha256")
        if expected is not None and expected != sha256:
            raise VariantError(f"VariantHeart: {self.name} expects {expected}, got {sha256}")

    def record(self, path=None):
        """What a receipt carries: the name, the sha256 and the overlay itself."""
        return {
            "name": self.name,
            "sha256": self.sha256,
            **({"file": str(path)} if path else {}),
            "overlay": self.overlay,
        }


def canonical(overlay):
    return json.dumps(overlay, sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse(overlay):
    """The :class:`Variant` of an overlay document; a named :class:`VariantError` otherwise."""
    from cardioforger.core import settings_tree

    if not isinstance(overlay, dict) or overlay.get("schema") != SCHEMA:
        raise VariantError(f"VariantSchema: not a {SCHEMA} document")
    name = overlay.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise VariantError(f"VariantName: {name!r}")
    unknown = set(overlay) - {
        "schema",
        "name",
        "note",
        "heart_sha256",
        "settings",
        "sac",
        "aortic_wall",
        "cycle_length_s",
        "circulation_reference_lv_ml",
        "electrical",
    }
    if unknown:
        raise VariantError(f"VariantKeys: {sorted(unknown)}")
    if "heart_sha256" in overlay:
        sha = overlay["heart_sha256"]
        if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha):
            raise VariantError("VariantHeart: expected a lowercase SHA-256 digest")
    for key, value in (overlay.get("settings") or {}).items():
        if not key.startswith(SETTING_PREFIXES):
            raise VariantError(
                f"VariantSetting: {key} is not a circulation or chamber material leaf"
            )
        if isinstance(value, dict):
            try:
                settings_tree.validate_physical_override(key, value)
            except ValueError as error:
                raise VariantError(f"VariantSetting: {error}") from None
        elif key not in settings_tree.SETTING_UNITS:
            raise VariantError(f"VariantSetting: {key} is not a known physical leaf")
        elif isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            raise VariantError(f"VariantSetting: {key} = {value!r}")
    for key, value in (overlay.get("sac") or {}).items():
        if key not in SAC_KEYS:
            raise VariantError(f"VariantSac: {key}; one of {SAC_KEYS}")
        if isinstance(value, bool) or not isinstance(value, int | float) or not value >= 0:
            raise VariantError(f"VariantSac: {key} = {value!r}")
    for key, value in (overlay.get("aortic_wall") or {}).items():
        if key not in WALL_KEYS:
            raise VariantError(f"VariantAorticWall: {key}; one of {WALL_KEYS}")
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value < 1:
            raise VariantError(f"VariantAorticWall: {key} = {value!r}")
    reference = overlay.get("circulation_reference_lv_ml")
    if "circulation_reference_lv_ml" in overlay and (
        isinstance(reference, bool)
        or not isinstance(reference, int | float)
        or not math.isfinite(reference)
        or not 10.0 <= reference <= 500.0
    ):
        raise VariantError(f"VariantCirculationReference: {reference!r} (10 to 500 mL)")
    if "cycle_length_s" in overlay:
        try:
            cycle.validate(overlay["cycle_length_s"])
        except cycle.CycleError as error:
            raise VariantError(f"Variant{error}") from None
    if "electrical" in overlay:
        try:
            electrical_variant.validate(overlay["electrical"])
        except electrical_variant.ElectricalOverlayError as error:
            raise VariantError(f"Variant{error}") from None
    sha = hashlib.sha256(canonical(overlay).encode()).hexdigest()
    return Variant(name=name, overlay=overlay, sha256=sha)


def load(path):
    return parse(json.loads(Path(path).read_text()))


# ---------------------------------------------------------------------------- the XML text


def _spans(text, tag, start, end):
    pattern = re.compile(rf"<{tag}(?:\s[^>]*)?>(.*?)</{tag}>", re.S)
    for found in pattern.finditer(text, start, end):
        yield found.start(1), found.end(1)


def _leaves(text, parts, start, end):
    for inner_start, inner_end in _spans(text, parts[0], start, end):
        if len(parts) == 1:
            yield inner_start, inner_end
        else:
            yield from _leaves(text, parts[1:], inner_start, inner_end)


def leaf_span(text, key):
    """``(start, end)`` of the text content of the one element that the dotted path names."""
    found = list(_leaves(text, key.split("."), 0, len(text)))
    if len(found) != 1:
        raise VariantError(f"VariantSetting: {key} names {len(found)} elements of the settings")
    start, end = found[0]
    if "<" in text[start:end]:
        raise VariantError(f"VariantSetting: {key} is not a leaf")
    return start, end


CYCLE_LEAVES = (
    "Plugins.Circulation.Circs.Circ_1.SteadyStateCheck.Period",
    *(f"Materials.Mat_{label}.Land17.cycleLength" for label in (30, 31, 32, 33)),
)
"""The leaves of the settings that carry the cycle length (the steady-state check's period and the
Land17 ``cycleLength`` of the four chambers). No code of the solver reads them (checked by search:
the circulation's own steady-state check is not implemented and Land17 takes no cycle length), so a
change is a statement and not a physical edit; the derived file follows the declared cycle so that
no document names 0.8 s for a run of another cycle."""


def cycle_leaves(variant):
    """The cycle leaves to rewrite: none for the default cycle length."""
    if variant.cycle_length_s == cycle.DEFAULT_CYCLE_S:
        return {}
    return {key: variant.cycle_length_s for key in CYCLE_LEAVES}


def apply_settings(template, variant, output):
    """Write ``output``: the text of ``template`` with the overlay's leaves replaced.

    Returns the record: the edits (key, value before, value after, multiplier) and the sha256 of
    the template and of the derived file. The derived file is read back with the settings tree and
    every edited leaf compared with its expected value."""
    from cardioforger.core import settings_tree

    template, output = Path(template), Path(output)
    text = template.read_text()
    edits, replacements = [], []
    for key, value in {**variant.settings, **cycle_leaves(variant)}.items():
        start, end = leaf_span(text, key)
        before = float(text[start:end].strip())
        after = before * value["multiply"] if isinstance(value, dict) else float(value)
        if not math.isfinite(after) or after <= 0:
            raise VariantError(f"VariantSetting: {key} would become {after}")
        replacements.append((start, end, format(after, ".15g")))
        edits.append(
            {
                "key": key,
                "before": before,
                "after": float(format(after, ".15g")),
                "multiply": value.get("multiply") if isinstance(value, dict) else None,
                "unit": settings_tree.SETTING_UNITS.get(key),
            }
        )
    for start, end, new in sorted(replacements, reverse=True):
        text = text[:start] + new + text[end:]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    root = settings_tree.read_settings(output)
    for edit in edits:
        read = root.find(edit["key"].replace(".", "/"))
        if read is None or not math.isclose(float(read.text), edit["after"], rel_tol=1e-12):
            raise VariantError(
                f"VariantSetting: {edit['key']} did not read back as {edit['after']}"
            )
    return {
        "template_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
        "derived": str(output),
        "derived_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "edits": edits,
    }


def sac_arguments(variant):
    """The ``whole_model run`` options of the overlay's pericardial values."""
    flags = {
        "added_fluid_ml": "--added-fluid-ml",
        "capacity_reduction_ml": "--capacity-reduction-ml",
    }
    return [item for key, value in variant.sac.items() for item in (flags[key], repr(float(value)))]
