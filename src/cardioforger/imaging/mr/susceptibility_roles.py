"""One source of truth for the susceptibility (ppm) of a material role.

Two consumers need chi per role: the in-slab per-role dipole field of the protocol
(``susceptibility.role_ppm``, read by the spin-history engine) and the whole-body B0 map generator
(``b0_map``). Both resolve through :func:`resolve_role_ppm`:

1. a role the protocol lists keeps the protocol value (an explicit statement wins);
2. a role of a declared chest-interior family that the protocol does not list takes the value of
   its parent role from the protocol (``lung_density_k`` -> ``lung``), or, with the declared
   alternative lung rule ``density``, the density-derived value;
3. the other roles of an active family take their own value from
   ``susceptibility_chest_interior.json`` (cortex, marrow levels);
4. every other role: whatever the protocol says (no entry: 0, tissue).

Roles of a family are active only when the scene declares that family. Without a chest interior
the resolved table is exactly the protocol table.
"""

import hashlib
import json
from importlib import resources

LUNG_RULES = ("protocol", "density")
TABLE_NAME = "susceptibility_chest_interior.json"


def table_path(path=None):
    if path is not None:
        return path
    return resources.files("cardioforger.imaging") / "configs" / TABLE_NAME


def load_table(path=None):
    """(table dict, sha256 of the file) of the chest interior susceptibility table."""
    text = table_path(path).read_text()
    return json.loads(text), hashlib.sha256(text.encode()).hexdigest()


def default_protocol_role_ppm():
    """The role priors of the default protocol, read live (never a copied constant)."""
    protocol = resources.files("cardioforger.imaging") / "configs" / "mr_cine_default.json"
    return dict(json.loads(protocol.read_text())["susceptibility"]["role_ppm"])


def check_lung_rule(rule):
    if rule not in LUNG_RULES:
        raise ValueError(f"chest_interior_lung_chi must be one of {LUNG_RULES}, not {rule!r}")
    return rule


def resolve_role_ppm(protocol_role_ppm, families=None, lung_rule="protocol", table=None):
    """``(role_ppm, source)``: the protocol table extended by the roles of the active families.

    ``families`` are the declared overlay family names (``None``/empty: no overlay, the protocol
    table is returned unchanged). ``source`` names, per added role, where its value came from.
    """
    check_lung_rule(lung_rule)
    role_ppm = dict(protocol_role_ppm)
    source = {}
    if not families:
        return role_ppm, source
    table = load_table()[0] if table is None else table
    active = set(families)
    for role, entry in table["role_chi"].items():
        if entry["family"] not in active or role in protocol_role_ppm:
            continue
        role_ppm[role] = float(entry["rel_water_ppm"])
        source[role] = f"{TABLE_NAME}: own value"
    lung = table["lung_density_roles"]
    if lung["family"] in active:
        for role, density_ppm in lung["density_rule_rel_water_ppm"].items():
            if role in protocol_role_ppm:
                continue
            if lung_rule == "density":
                role_ppm[role] = float(density_ppm)
                source[role] = f"{TABLE_NAME}: density rule (alternative, unverified)"
            else:
                role_ppm[role] = float(protocol_role_ppm.get(lung["inherits"], 0.0))
                source[role] = f"inherits protocol role {lung['inherits']}"
    return role_ppm, source


def interior_value_roles(catalog):
    """``{overlay value: material role}`` of the chest interior parts in an anatomy catalog."""
    from cardioforger.anatomy.chest_interior import VALUES

    return {value: catalog.labels[part]["material"] for value, (part, _) in VALUES.items()}


def scene_interior(scene):
    """``(families, lung_rule)`` of the chest interior declared by a scene's layers, or ``None``."""
    for layer in getattr(scene, "layers", ()):
        record = getattr(layer, "chest_interior_record", None)
        if record is not None and getattr(layer, "chest_interior", None) is not None:
            return tuple(record["families_resolved"]), record["lung_chi"]
    return None


def effective_role_ppm(job, spec=None):
    """Role -> ppm of the job: protocol table plus the roles of the scene's declared overlay.

    ``spec`` is the susceptibility block in use (default: the job protocol's). Equal to its
    ``role_ppm`` when the scene has no overlay (or there is no susceptibility block).
    """
    spec = job.protocol.susceptibility if spec is None else spec
    if spec is None:
        return {}
    declared = scene_interior(getattr(getattr(job, "prepared", None), "scene", None))
    if declared is None:
        return dict(spec.role_ppm)
    return resolve_role_ppm(spec.role_ppm, *declared)[0]
