"""Opt-in acute-ischaemia cell populations for a prepared EP copy (experimental candidate).

A prepared EP directory may contain ``ischaemia/populations.json`` and
``ischaemia/node_bin.npy``. Without them nothing here runs and every population,
kernel source and parameter vector is the unchanged production one.

With them, the nodes of each ventricular cell fixture are split into bins. Bin 0 is the
unchanged fixture. Every other bin is a separate :class:`IonicPopulation` whose
parameter vector carries the bin's constant ischaemic values (hyperkalaemia through
``VT_K_o``, acidosis through the INa and L-type calcium permeabilities, ATP effect on
INaK through ``VT_MgATP``) and whose kernel source gains one ATP-sensitive K+ current
statement, ``I_KATP = g f_ATP (K_o/5.4)^0.24 (V - E_K)`` (Shaw & Rudy 1997 form),
added to ``I_K1`` so it enters the total current and the K_i balance. The constant
``g f_ATP`` is a literal per population (compile-time, like the existing flags); there
is no runtime selector in the kernel.
"""

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

ISCHAEMIA_POLICY = "acute-ischaemia-candidate-v1"
_PARAMETER = {
    "K_o": "VT_K_o",
    "INaF": "VT_INaF_Multiplier",
    "INaL": "VT_INaL_Multiplier",
    "INaK": "VT_INaK_Multiplier",
    "MgATP": "VT_MgATP",
}
_ICAL = (
    "VT_P_Ca",
    "VT_P_CaK",
    "VT_P_CaNa",
    "VT_P_Ca_CaMK",
    "VT_P_CaK_CaMK",
    "VT_P_CaNa_CaMK",
)
NEUTRAL = {
    "K_o_mM": None,
    "ina_scale": 1.0,
    "inal_scale": 1.0,
    "ical_scale": 1.0,
    "inak_scale": 1.0,
    "katp_conductance_mS_per_uF": 0.0,
    "f_atp": 0.0,
}
_K1_STATEMENT = re.compile(r"\n  I_K1 = [^;]*\* R_K1;\n")


def katp_conductance(cell, potassium_mM):
    """``g_max f_ATP (K_o/5.4)^0.24`` in mS/uF: constant for one population."""
    value = (
        float(cell["katp_conductance_mS_per_uF"])
        * float(cell["f_atp"])
        * (float(potassium_mM) / 5.4) ** 0.24
    )
    if not np.isfinite(value) or value < 0:
        raise ValueError("K-ATP conductance must be finite and non-negative")
    return value


def ischaemia_source(source, data):
    """Return ``source`` unchanged unless ``data`` is an ischaemic O'Hara population.

    Applied last, after every reviewed transform, so those keep matching pinned text.
    The added statement is ``I_K1 += G_KATP * (V_m - E_K)`` with the population's
    constant conductance as a hexadecimal literal; at zero conductance nothing is added.
    """
    if "ischaemia_per_node" in data.metadata:
        return _per_node_source(source, data)
    cell = data.metadata.get("ischaemia")
    if cell is None:
        return source
    if data.model != "ohara":
        raise ValueError("Acute ischaemia is defined only for O'Hara ventricular cells")
    matches = list(_K1_STATEMENT.finditer(source))
    if len(matches) != 1:
        raise ValueError("Pinned O'Hara I_K1 statement not found; ischaemia transform refused")
    names = data.metadata["parameters"]
    conductance = katp_conductance(cell, data.parameters[names.index("VT_K_o")])
    if conductance == 0.0:
        # A zero K-ATP term is omitted, as a compile-time flag would: emitting it adds an
        # exact signed zero, but under --use_fast_math the extra add changes FMA
        # contraction of the surrounding FP32 currents (measured 3e-6 mV, cell study).
        return source
    single = "float G_K1" in source
    literal = conductance.hex() + ("f" if single else "")
    voltage = "((float)V_m)" if single else "V_m"
    statement = f"  I_K1 += {literal} * ({voltage} - E_K);\n"
    end = matches[0].end()
    return source[:end] + statement + source[end:]


def ischaemic_cell_data(data, cell, initial=None):
    """Copy of ``data`` with one bin's constant ischaemic parameters (all keys required)."""
    if data.model != "ohara":
        raise ValueError(
            "Acute ischaemia is qualified only for O'Hara ventricular cells; "
            f"a bin reached {data.model} tissue"
        )
    missing = set(NEUTRAL) - set(cell)
    if missing:
        raise ValueError(f"Ischaemia bin lacks {sorted(missing)}")
    names = data.metadata["parameters"]
    parameters = data.parameters.copy()

    def scale(name, factor):
        parameters[names.index(name)] *= float(factor)

    if cell["K_o_mM"] is not None:
        parameters[names.index(_PARAMETER["K_o"])] = float(cell["K_o_mM"])
    scale(_PARAMETER["INaF"], cell["ina_scale"])
    scale(_PARAMETER["INaL"], cell["inal_scale"])
    scale(_PARAMETER["INaK"], cell["inak_scale"])
    for name in _ICAL:
        scale(name, cell["ical_scale"])
    metadata = {**data.metadata, "ischaemia": {**cell, "policy": ISCHAEMIA_POLICY}}
    voltage, state = data.initial_voltage, data.initial_state
    if initial is not None:
        initial = np.asarray(initial, dtype=np.float64)
        if initial.shape != (1 + len(state),):
            raise ValueError("Pre-paced ischaemic state has the wrong layout")
        voltage, state = float(initial[0]), initial[1:]
    return replace(
        data,
        parameters=parameters,
        initial_state=state.copy(),
        initial_voltage=voltage,
        metadata=metadata,
    )


class PreparedIschaemia:
    """Bins of one prepared EP copy; ``None`` from :meth:`load` when absent."""

    def __init__(self, root):
        self.root = Path(root) / "ischaemia"
        self.config = json.loads((self.root / "populations.json").read_text())
        if self.config.get("policy") != ISCHAEMIA_POLICY:
            raise ValueError("Unsupported ischaemia population policy")
        self.mode = self.config.get("mode", "bins")
        if self.mode == "per_node":
            self.node_fields = np.load(self.root / "node_fields.npy")
            if self.node_fields.shape[0] != len(NODE_FIELDS):
                raise ValueError("Per-node ischaemia fields need five rows")
            self.sha256 = hashlib.sha256(
                (self.root / "populations.json").read_bytes() + self.node_fields.tobytes()
            ).hexdigest()
            return
        if self.mode != "bins":
            raise ValueError("Ischaemia mode must be per_node or bins")
        self.node_bin = np.load(self.root / "node_bin.npy")
        self.bins = {int(k): v for k, v in self.config["bins"].items()}
        if 0 in self.bins:
            raise ValueError("Bin 0 is the unchanged fixture and cannot be configured")
        unknown = set(np.unique(self.node_bin).tolist()) - {0, *self.bins}
        if unknown:
            raise ValueError(f"Node bins {sorted(unknown)} have no configuration")
        self.sha256 = hashlib.sha256(
            (self.root / "populations.json").read_bytes() + self.node_bin.tobytes()
        ).hexdigest()

    @classmethod
    def load(cls, root):
        return cls(root) if (Path(root) / "ischaemia" / "populations.json").exists() else None

    def split(self, data, name, indices):
        """Yield ``(cell_data, node_indices)``; bin 0 keeps ``data`` itself."""
        if self.mode == "per_node":
            if len(self.node_fields[0]) <= int(indices.max(initial=-1)):
                raise ValueError("Ischaemia node fields do not cover the EP nodes")
            if data.model != "ohara":
                yield data, indices
                return
            per_node = per_node_cell_data(data, self.node_fields[:, indices])
            path = self.root / f"initial_{name}.npy"
            if path.exists():
                per_node.metadata["ischaemia_initial"] = np.load(path)
            yield per_node, indices
            return
        if len(self.node_bin) <= int(indices.max(initial=-1)):
            raise ValueError("Ischaemia node bins do not cover the EP nodes")
        bins = self.node_bin[indices]
        for number in np.unique(bins):
            selected = indices[bins == number]
            if number == 0:
                yield data, selected
                continue
            cell = self.bins[int(number)]
            state_path = self.root / f"initial_{name}_{int(number)}.npy"
            state = np.load(state_path) if state_path.exists() else None
            yield ischaemic_cell_data(data, cell, state), selected


# --- Per-node route --------------------------------------------------------------------
# Field rows of ``node_fields.npy`` (float64, shape (5, EP nodes)).
NODE_FIELDS = ("K_o_mM", "ina_scale", "ical_scale", "inak_scale", "katp_mS_per_uF")
_PER_NODE = {
    "VT_K_o": (0, "value"),
    "VT_INaF_Multiplier": (1, "scale"),
    "VT_INaK_Multiplier": (3, "scale"),
    **{name: (2, "scale") for name in _ICAL},
}
_HEX = r"0x[0-9a-f]\.[0-9a-f]+p[+-]\d+"


def _sentinel(value, k):
    """A parameter value with a unique bit pattern that marks its specialized literal."""
    return float(value) * (1.0 + (k + 1) * 2.0**-36)


def per_node_cell_data(data, fields):
    """Copy of ``data`` compiled for per-node ischaemia ``fields`` (shape (5, count)).

    Target parameters get sentinel values so their specialized literals can be found
    after the reviewed transform chain; :func:`ischaemia_source` replaces each with a
    per-cell read (``K_o``) or the original literal times a per-cell scale.
    """
    if data.model != "ohara":
        raise ValueError("Per-node ischaemia is defined only for O'Hara ventricular cells")
    fields = np.ascontiguousarray(fields, dtype=np.float64)
    if fields.ndim != 2 or fields.shape[0] != len(NODE_FIELDS) or not np.isfinite(fields).all():
        raise ValueError("Per-node ischaemia fields need shape (5, cells) and finite values")
    names = data.metadata["parameters"]
    parameters = data.parameters.copy()
    original = {}
    for k, name in enumerate(_PER_NODE):
        index = names.index(name)
        original[name] = float(parameters[index])
        parameters[index] = _sentinel(parameters[index], k)
    metadata = {
        **data.metadata,
        "ischaemia_per_node": {"policy": ISCHAEMIA_POLICY, "original": original},
        "ischaemia_fields": fields,
    }
    return replace(data, parameters=parameters, metadata=metadata)


def _per_node_source(source, data):
    spec = data.metadata["ischaemia_per_node"]
    names = data.metadata["parameters"]
    single = "float G_K1" in source
    for _k, name in enumerate(_PER_NODE):
        row, kind = _PER_NODE[name]
        marker = float(data.parameters[names.index(name)]).hex()
        pattern = re.compile(re.escape(marker) + "(f?)")
        read = f"isch[{row}*cell_count+cell_index]"
        if not pattern.search(source):
            generic = f"parameters[{names.index(name)}]"
            if generic not in source:
                raise ValueError(f"Literal or read of {name} not found; per-node transform refused")
            original = float(spec["original"][name]).hex()
            source = source.replace(generic, read if kind == "value" else f"({original}*{read})")
            continue

        def repl(match, name=name, read=read, kind=kind):
            cast = "(float)" if match[1] else ""
            if kind == "value":
                return f"{cast}{read}"
            return f"{float(spec['original'][name]).hex()}{match[1]}*{cast}{read}"

        source = pattern.sub(repl, source)
    signature = "double* out){"
    if source.count(signature) != 1:
        raise ValueError("Pinned ionic kernel signature not found")
    source = source.replace(signature, "double* out,const double* isch){")
    matches = list(_K1_STATEMENT.finditer(source))
    if len(matches) != 1:
        raise ValueError("Pinned O'Hara I_K1 statement not found; ischaemia transform refused")
    voltage = "((float)V_m)" if single else "V_m"
    cast = "(float)" if single else ""
    statement = f"  I_K1 += {cast}isch[4*cell_count+cell_index] * ({voltage} - E_K);\n"
    end = matches[0].end()
    return source[:end] + statement + source[end:]
