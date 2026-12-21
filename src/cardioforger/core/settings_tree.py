"""Runtime settings as JSON; the inherited XML stays only as source provenance.

``settings.json`` is a faithful tree of the upstream ``ultrasound_IV.xml`` fragment (several
top-level elements, no attributes in practice):

* an element is an object keyed by child tag, in document order; an element with a single
  text and nothing else is that text as a typed value (``int``, ``float``, ``bool`` for
  ``true``/``false``, otherwise a string; an empty element is ``null``);
* a tag repeated among siblings becomes a list (interleaving with other tags is grouped at
  the first occurrence); attributes are ``"@name"`` keys and mixed text ``"#text"``;
* comments and surrounding whitespace are dropped. Numbers are stored by value, so the
  spelling ``1e-3`` is read back as ``0.001``.

The document is ``{"schema", "source_xml", "source_xml_sha256", "tree_sha256", "tree"}``.
``settings_fingerprint`` is the identity that enters checkpoints: the sha256 of the source
XML bytes while the tree is untouched since conversion (so converting changes no identity),
otherwise the sha256 of the canonical tree.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

SCHEMA = 1
JSON_NAME = "settings.json"
_INT = re.compile(r"-?(0|[1-9][0-9]*)")
_FLOAT = re.compile(r"[+-]?((0|[1-9][0-9]*)(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def type_text(text):
    """The typed value of an element text (stripped); empty text is ``None``."""
    if text is None or not text.strip():
        return None
    text = text.strip()
    if text in ("true", "false"):
        return text == "true"
    if _INT.fullmatch(text):
        return int(text)
    if _FLOAT.fullmatch(text):
        return float(text)
    return text


def value_text(value):
    """The text a typed value stands for (what ``Element.text`` returned)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _element_value(element):
    children = list(element)
    text = type_text(element.text)
    if not children and not element.attrib:
        return text
    node = {f"@{k}": type_text(v) for k, v in element.attrib.items()}
    if text is not None:
        node["#text"] = text
    repeated = set()
    for child in children:
        value = _element_value(child)
        if child.tag not in node:
            node[child.tag] = value
        elif child.tag in repeated:
            node[child.tag].append(value)
        else:
            node[child.tag] = [node[child.tag], value]
            repeated.add(child.tag)
    return node


def parse_xml_text(text):
    """The tree of an XML fragment with several roots."""
    return _element_value(ET.fromstring("<root>" + text + "</root>")) or {}


def canonical_tree_sha256(tree):
    blob = json.dumps(tree, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(blob.encode())


def xml_to_document(xml_path):
    xml_path = Path(xml_path)
    data = xml_path.read_bytes()
    tree = parse_xml_text(data.decode())
    return {
        "schema": SCHEMA,
        "source_xml": xml_path.name,
        "source_xml_sha256": sha256_bytes(data),
        "tree_sha256": canonical_tree_sha256(tree),
        "tree": tree,
    }


def write_document(document, json_path):
    json_path = Path(json_path)
    temporary = json_path.with_name(json_path.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(json_path)


def convert_settings_xml(xml_path, json_path=None):
    """Write ``settings.json`` beside the XML (or at ``json_path``); returns the document."""
    json_path = Path(xml_path).with_name(JSON_NAME) if json_path is None else Path(json_path)
    document = xml_to_document(xml_path)
    write_document(document, json_path)
    return document


def _is_json(path):
    """JSON by content: a copy may keep an ``.xml`` name."""
    with Path(path).open("rb") as stream:
        return stream.read(64).lstrip()[:1] == b"{"


def load_document(path):
    """The settings document of a JSON or XML file (an XML is converted in memory)."""
    path = Path(path)
    if _is_json(path):
        document = json.loads(path.read_text())
        if document.get("schema") != SCHEMA or not isinstance(document.get("tree"), dict):
            raise ValueError(f"Unsupported settings document: {path}")
        return document
    return xml_to_document(path)


def settings_fingerprint(path):
    """Identity of a settings file; equal to the old XML sha while the content is unchanged."""
    path = Path(path)
    if not _is_json(path):
        return sha256_bytes(path.read_bytes())
    document = load_document(path)
    content = canonical_tree_sha256(document["tree"])
    if document.get("source_xml_sha256") and document.get("tree_sha256") == content:
        return document["source_xml_sha256"]
    return content


def resolve_settings(xml_path):
    """``settings.json`` beside an inherited XML if it was converted from that XML, else the XML.

    Preparation writes no ``settings.json``: a prepared data version is hashed file by file
    (``main-prepared.json``, ``core.data_identity``), so the runtime reads its XML as the same
    JSON tree in memory (``read_settings``; same fingerprint, the XML sha256). A
    ``settings.json`` made beside it with ``scripts/convert_settings_xml.py`` is used only while
    its ``source_xml_sha256`` is that XML's sha256; a stale one is ignored with a warning.
    """
    xml_path = Path(xml_path)
    candidate = xml_path.with_name(JSON_NAME)
    if candidate == xml_path or not candidate.is_file():
        return xml_path
    try:
        bound = load_document(candidate).get("source_xml_sha256")
    except (ValueError, json.JSONDecodeError):
        bound = None
    if bound == sha256_bytes(xml_path.read_bytes()):
        return candidate
    print(
        f"warning: {candidate} was not converted from {xml_path} (source_xml_sha256 differs); "
        "reading the XML",
        file=sys.stderr,
        flush=True,
    )
    return xml_path


class SettingsNode:
    """The read-only slice of ``xml.etree.Element`` the runtime uses, over a JSON tree."""

    def __init__(self, tag, value):
        self.tag, self._value = tag, value

    @property
    def attrib(self):
        if not isinstance(self._value, dict):
            return {}
        return {k[1:]: value_text(v) for k, v in self._value.items() if k.startswith("@")}

    @property
    def text(self):
        if isinstance(self._value, dict):
            return value_text(self._value.get("#text"))
        return value_text(self._value)

    def _children(self):
        if not isinstance(self._value, dict):
            return
        for key, value in self._value.items():
            if key[0] in "@#":
                continue
            for item in value if isinstance(value, list) else [value]:
                yield SettingsNode(key, item)

    def __iter__(self):
        return self._children()

    def __len__(self):
        return sum(1 for _ in self._children())

    def findall(self, path):
        nodes = [self]
        for part in path.split("/"):
            nodes = [c for n in nodes for c in n._children() if c.tag == part]
        return nodes

    def find(self, path):
        found = self.findall(path)
        return found[0] if found else None

    def findtext(self, path, default=None):
        node = self.find(path)
        if node is None:
            return default
        return node.text or ""


def read_settings(path):
    """The settings root (``find``/``findall``/``findtext``/iteration) of a JSON or XML file."""
    return SettingsNode("root", load_document(path)["tree"])


def _split_path(key):
    parts = key.replace("/", ".").split(".")
    if not key or any(not part for part in parts):
        raise ValueError(f"Settings override key must be an element path: {key!r}")
    return parts


def validate_override_key(key):
    _split_path(key)


def _matches(tree, parts):
    """(holder, key) pairs of every element the path names, lists expanded."""
    holders = [tree]
    for part in parts[:-1]:
        holders = [
            item
            for holder in holders
            if isinstance(holder, dict) and part in holder
            for item in (holder[part] if isinstance(holder[part], list) else [holder[part]])
        ]
    out = []
    for holder in holders:
        if isinstance(holder, dict) and parts[-1] in holder:
            count = len(holder[parts[-1]]) if isinstance(holder[parts[-1]], list) else 1
            out.extend([(holder, parts[-1])] * count)
    return out


# Units of the physical settings exposed by composable scenario components.
_CIRC = "Plugins.Circulation.Circs.Circ_1."
SETTING_UNITS = {
    **{
        _CIRC + "CircParameters." + key: unit
        for key, unit in (
            ("SysPerResist", "mmHg*s/ml"),
            ("PulPerResist", "mmHg*s/ml"),
            ("SysArtCompli", "ml/mmHg"),
            ("PulArtCompli", "ml/mmHg"),
            ("SysVenVolumeUnstr", "ml"),
        )
    },
    _CIRC + "InitialConditions.TotalVolume": "ml",
    "Materials.Mat_30.Land17.Tref": "kPa",
    "Materials.Mat_31.Land17.Tref": "kPa",
    "Materials.Mat_32.Land17.Tref": "kPa",
    "Materials.Mat_33.Land17.Tref": "kPa",
}


def validate_physical_override(key, value):
    """A positive multiplier of a known physical leaf, with explicit native units."""
    if not isinstance(value, dict):
        return
    if (
        set(value) != {"multiply", "unit"}
        or key not in SETTING_UNITS
        or value.get("unit") != SETTING_UNITS[key]
    ):
        raise ValueError(f"Unknown physical target or invalid units/keys: {key!r}")
    factor = value["multiply"]
    if (
        isinstance(factor, bool)
        or not isinstance(factor, int | float)
        or not math.isfinite(factor)
        or factor <= 0
    ):
        raise ValueError(f"Physical multiplier must be finite and positive: {key!r}")


def apply_overrides(tree, overrides):
    """A copy of ``tree`` with leaf values replaced; each key matches exactly one leaf.

    Keys are dotted element paths (``/`` also separates), e.g.
    ``Plugins.Circulation.Circs.Circ_1.CircParameters.SysPerResist``.
    """
    tree = json.loads(json.dumps(tree))
    for key, value in overrides.items():
        matches = _matches(tree, _split_path(key))
        if len(matches) != 1:
            raise ValueError(f"Settings override {key!r} matches {len(matches)} elements")
        holder, name = matches[0]
        validate_physical_override(key, value)
        if isinstance(value, dict):
            original = holder[name]
            if isinstance(original, bool) or not isinstance(original, int | float):
                raise ValueError(f"Physical target is not numeric: {key!r}")
            value = original * value["multiply"]
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid resolved physical value: {key!r}")
        typed = type_text(str(value))
        if isinstance(typed, float) and not math.isfinite(typed):
            raise ValueError(f"Settings value must be finite: {key!r}")
        if isinstance(holder[name], list):
            raise ValueError(f"Settings override {key!r} matches {len(holder[name])} elements")
        if isinstance(holder[name], dict):
            if "#text" not in holder[name]:
                raise ValueError(f"Settings override {key!r} is not a value element")
            holder[name]["#text"] = typed
        else:
            holder[name] = typed
    return tree


def write_derived_settings(source, overrides, output):
    """A derived ``settings.json`` with the overrides applied; returns its fingerprint."""
    document = load_document(source)
    tree = apply_overrides(document["tree"], overrides)
    derived = {
        "schema": SCHEMA,
        "source_xml": document.get("source_xml"),
        "source_xml_sha256": None,
        "tree_sha256": canonical_tree_sha256(tree),
        "derived_from": {
            "source_tree_sha256": document["tree_sha256"],
            "source_xml_sha256": document.get("source_xml_sha256"),
            "overrides": dict(overrides),
        },
        "tree": tree,
    }
    write_document(derived, output)
    return settings_fingerprint(output)
