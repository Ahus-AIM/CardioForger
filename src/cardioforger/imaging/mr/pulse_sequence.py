"""Versioned ideal pulse programs: sequence descriptions, not parallel renderers.

Events use seconds, degrees and T/m. A scalar may name a declared parameter;
parameters remain live tensors during execution. One Cartesian ADC per shot is
currently supported. Additional contrast/encoding shots are explicit variants.
"""

import math
from dataclasses import dataclass

from cardioforger.imaging.materials import _keys

PC_AXES = ("readout", "phase", "slice")  # gradient components of an evolve event, in order

EVENT_FIELDS = {
    "rf": {"flip_deg", "phase_deg", "selective"},
    "evolve": {"duration_s", "gradient_t_m"},
    "spoil": set(),
    "adc": {"phase_deg"},
}


def scalar(value, parameters, field):
    if isinstance(value, str):
        if value not in parameters:
            raise ValueError(f"{field}: undeclared pulse parameter {value!r}")
        return parameters[value]
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{field}: finite scalar or declared parameter name required")
    return value


@dataclass(frozen=True)
class PulseEvent:
    kind: str
    values: tuple

    @classmethod
    def from_dict(cls, raw, parameters):
        if not isinstance(raw, dict) or raw.get("kind") not in EVENT_FIELDS:
            raise ValueError("Unknown MR pulse event")
        kind = raw["kind"]
        fields = EVENT_FIELDS[kind]
        required = (
            {"flip_deg", "phase_deg", "selective"}
            if kind == "rf"
            else ({"duration_s", "gradient_t_m"} if kind == "evolve" else fields)
        )
        _keys(raw, {"kind", *required}, fields - required, "pulse event")
        values = {k: v for k, v in raw.items() if k != "kind"}
        if kind == "evolve":
            gradient = values["gradient_t_m"]
            if not isinstance(gradient, (list, tuple)) or len(gradient) != 3:
                raise ValueError("gradient_t_m requires three scanner-axis components")
            values["gradient_t_m"] = tuple(gradient)
            for v in gradient:
                scalar(v, parameters, "gradient_t_m")
            if scalar(values["duration_s"], parameters, "duration_s") <= 0:
                raise ValueError("pulse evolution duration must be positive")
        if kind == "rf":
            if type(values["selective"]) is not bool:
                raise ValueError("RF selective must be boolean")
            if not 0 <= scalar(values["flip_deg"], parameters, "flip_deg") <= 360:
                raise ValueError("RF flip must be in [0,360] degrees")
        if "phase_deg" in values:
            scalar(values["phase_deg"], parameters, "phase_deg")
        return cls(kind, tuple(sorted(values.items())))

    def to_dict(self):
        return {"kind": self.kind, **dict(self.values)}


@dataclass(frozen=True)
class PulseVariant:
    name: str
    parameters: tuple

    def to_dict(self):
        return {"name": self.name, "parameters": dict(self.parameters)}


@dataclass(frozen=True)
class PulseSequence:
    name: str
    parameters: tuple
    events: tuple[PulseEvent, ...]
    variants: tuple[PulseVariant, ...]
    max_step_s: float = 0.02
    phase_increment_deg: float = 0.0
    velocity_encoding: tuple | None = None
    schema: int = 1

    @classmethod
    def from_dict(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("pulse_sequence must be an object")
        _keys(
            raw,
            ("schema", "name", "parameters", "events", "variants"),
            ("max_step_s", "phase_increment_deg", "velocity_encoding"),
            "pulse_sequence",
        )
        if raw["schema"] != 1 or not isinstance(raw["name"], str) or not raw["name"].strip():
            raise ValueError("pulse_sequence requires schema1 and a name")
        parameters = raw["parameters"]
        if not isinstance(parameters, dict):
            raise ValueError("pulse parameters must be a named scalar map")
        for key, value in parameters.items():
            if not isinstance(key, str) or not key:
                raise ValueError("pulse parameter names must be nonempty strings")
            scalar(value, {}, key)
        if not isinstance(raw["events"], (list, tuple)) or not isinstance(
            raw["variants"], (list, tuple)
        ):
            raise ValueError("Pulse events and variants must be lists")
        variants = []
        for variant in raw["variants"]:
            _keys(variant, ("name", "parameters"), (), "pulse variant")
            values = variant["parameters"]
            if not isinstance(values, dict) or values.keys() - parameters.keys():
                raise ValueError("Variant overrides an undeclared pulse parameter")
            for key, value in values.items():
                scalar(value, {}, key)
            if not isinstance(variant["name"], str) or not variant["name"]:
                raise ValueError("Pulse variant requires a nonempty name")
            variants.append(PulseVariant(variant["name"], tuple(sorted(values.items()))))
        if not variants or len({v.name for v in variants}) != len(variants):
            raise ValueError("Pulse variants need unique names")
        events = tuple(PulseEvent.from_dict(e, parameters) for e in raw["events"])
        if sum(e.kind == "adc" for e in events) != 1 or not any(e.kind == "rf" for e in events):
            raise ValueError("Pulse shot requires RF and exactly one ADC")
        referenced = set()
        for event in events:
            for key, value in event.values:
                if isinstance(value, str):
                    referenced.add(value)
                elif key == "gradient_t_m":
                    referenced.update(v for v in value if isinstance(v, str))
        if parameters.keys() - referenced:
            raise ValueError("Unused pulse parameters would create ignored fitting controls")
        for variant in variants:
            effective = {**parameters, **dict(variant.parameters)}
            for event in events:
                PulseEvent.from_dict(event.to_dict(), effective)
        step = raw.get("max_step_s", 0.02)
        if scalar(step, {}, "max_step_s") <= 0:
            raise ValueError("max_step_s must be positive")
        increment = scalar(raw.get("phase_increment_deg", 0.0), {}, "phase_increment_deg")
        encoding = raw.get("velocity_encoding")
        if encoding is not None:
            _keys(encoding, ("reference", "encoded", "venc_m_s"), ("axes",), "velocity encoding")
            encoded = encoding["encoded"]
            names = {v.name for v in variants}
            if isinstance(encoded, (list, tuple)):
                # Several encoded variants against one reference, e.g. three velocity directions
                # of a 4D-flow acquisition; ``axes`` names the encoding axis of each in order.
                if not encoded or len(set(encoded)) != len(encoded):
                    raise ValueError("Velocity encoding needs unique encoded variants")
                axes = encoding.get("axes")
                if axes is None or len(axes) != len(encoded) or set(axes) - set(PC_AXES):
                    raise ValueError(f"Velocity encoding axes must name each variant: {PC_AXES}")
                if len(set(axes)) != len(axes):
                    raise ValueError("Velocity encoding axes must be unique")
                encoding = {**encoding, "encoded": tuple(encoded), "axes": tuple(axes)}
            else:
                if "axes" in encoding:
                    raise ValueError("Velocity encoding axes accompany a list of encoded variants")
                encoded = (encoded,)
            if not {encoding["reference"], *encoded} <= names:
                raise ValueError("Velocity encoding must name existing variants")
            if encoding["reference"] in encoded:
                raise ValueError("Velocity encoding requires different reference/encoded variants")
            if scalar(encoding["venc_m_s"], {}, "venc_m_s") <= 0:
                raise ValueError("Velocity encoding requires positive venc")
            encoding = tuple(sorted(encoding.items()))
        return cls(
            raw["name"],
            tuple(sorted(parameters.items())),
            events,
            tuple(variants),
            float(step),
            float(increment),
            encoding,
        )

    def to_dict(self):
        return {
            "schema": self.schema,
            "name": self.name,
            "parameters": dict(self.parameters),
            "events": [e.to_dict() for e in self.events],
            "variants": [v.to_dict() for v in self.variants],
            "max_step_s": self.max_step_s,
            "phase_increment_deg": self.phase_increment_deg,
            **(
                {"velocity_encoding": dict(self.velocity_encoding)}
                if self.velocity_encoding is not None
                else {}
            ),
        }

    def controls(self, *, device, dtype):
        import torch

        return {
            key: torch.tensor(value, device=device, dtype=dtype) for key, value in self.parameters
        }

    def timing(self, variant):
        values = {**dict(self.parameters), **dict(variant.parameters)}
        elapsed = 0.0
        adc = None
        for event in self.events:
            v = dict(event.values)
            if event.kind == "evolve":
                elapsed += scalar(v["duration_s"], values, "duration_s")
            elif event.kind == "adc":
                adc = elapsed
        if adc is None or adc <= 0:
            raise ValueError("ADC must follow positive evolution")
        return elapsed, adc
