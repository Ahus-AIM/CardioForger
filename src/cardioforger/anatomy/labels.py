"""The one owner of the prepared anatomical volume's integer vocabulary."""

from types import MappingProxyType

NATIVE_OFFSET = 1000
CAVITY_OFFSET = 2000


def _codes(*groups):
    return tuple(sorted({int(code) for group in groups for code in group}))


NATIVE_MYOCARDIUM = (1030, 1031, 1032, 1033)
"""Native myocardium: 30/31 ventricular and 32/33 atrial ionic families."""
NATIVE_VALVE_BLOCKS = (1034, 1035, 1036, 1037)
"""Native solid valve blocks (labels 34-37)."""
NATIVE_PASSAGE_PROXIES = (1038, 1039)
"""Blood-passage meshing proxies: 38 atrial closure plug, 39 vessel stub (not tissue)."""
NATIVE_ROOT_WALL = (1040,)
"""Native label 40: the wall of BOTH great-artery roots (aortic and pulmonary), despite its name."""
NATIVE_APPOSITION_BAND = (1041,)
"""Native label 41: aorto-atrial apposition band (absent from newer cases)."""
NATIVE_FIBROUS_SKELETON = (1042,)
"""Native label 42: aorto-mitral curtain / fibrous skeleton."""
NATIVE_TISSUE = _codes(range(1030, 1043))
"""Every native mesh label 30-42 as a volume code (tissue, blocks, proxies, walls)."""
NATIVE_CAVITIES = (2130, 2131, 2132, 2133)
"""Native blood cavities: 2130 RV, 2131 LV, 2132 RA, 2133 LA."""
NATIVE_ROOT_LUMEN_CODES = MappingProxyType({"aortic": 2175, "pulmonary": 2178})
"""Native closed root lumens by root."""
NATIVE_ROOT_LUMENS = _codes(NATIVE_ROOT_LUMEN_CODES.values())
"""Native closed root lumens 2175 (aortic) and 2178 (pulmonary)."""
NATIVE_SURFACE_CODES = _codes(range(2130, 2179))
"""Every native cavity/lumen surface code 2130-2178 (cavities, root lumens, intermediates)."""
SAVED_LEAFLETS = (3000, 3001, 3002, 3003)
"""Saved finite-thickness imaging leaflets: mitral, aortic, tricuspid, pulmonary."""
DECLARED_STUB_WALL = (3039,)
"""Declared 1 mm lateral wall of the label39 vessel stub (open ends)."""
NATIVE_HEART = _codes(NATIVE_TISSUE, NATIVE_SURFACE_CODES, SAVED_LEAFLETS)
"""The native heart footprint owned by the moving raster (excludes the declared stub wall)."""

RIGID_TRANSPORT = _codes(
    range(1030, 1039), NATIVE_APPOSITION_BAND, NATIVE_FIBROUS_SKELETON,
    NATIVE_CAVITIES, SAVED_LEAFLETS,
)  # fmt: skip
"""Codes transported rigidly with the native heart (historical membership; no 1039/1040)."""
ENVELOPE_SEED = _codes(NATIVE_MYOCARDIUM, NATIVE_CAVITIES)
"""Myocardium and the four cavities: the only seed of the outer pericardial envelope."""
PROBE_TARGET_HEART = _codes(NATIVE_TISSUE, NATIVE_CAVITIES)
"""Native tissue plus the four cavities: what a probe ray must reach."""
ATTACHMENT_ANCHORS = _codes(
    NATIVE_MYOCARDIUM, NATIVE_ROOT_WALL, NATIVE_APPOSITION_BAND, DECLARED_STUB_WALL
)
"""Solid native walls from which an inferred attachment gap may be continued."""
LEAFLET_PROTECTED = _codes(ATTACHMENT_ANCHORS, NATIVE_FIBROUS_SKELETON)
"""Solid native walls a painted imaging leaflet must never overwrite."""
STUB_CODES = _codes(NATIVE_PASSAGE_PROXIES, DECLARED_STUB_WALL)
"""Frozen native closure plug, stub blood and stub wall (1038/1039/3039)."""

PERICARDIAL_LAYER_CODES = MappingProxyType(
    {
        "epicardial_fat": 2001,
        "fluid": 2002,
        "sac": 2003,
        "connective": 2004,
        "attachment_connective": 2005,
        "inferred_surround": 2006,
    }
)
"""Pericardial owner layers by name."""
PERICARDIAL_LAYERS = _codes(PERICARDIAL_LAYER_CODES.values())
"""All pericardial owner codes 2001-2006."""
PROCEDURAL_PERICARDIUM = (2001, 2002, 2003, 2004)
"""Procedural envelope layers: fat, fluid film, fibrous sac, connective surround."""

SURROUND = (60, 61)
"""Native mechanics surround band (labels 60/61), never anatomical tissue."""
LOBES = MappingProxyType({13: 63, 14: 64, 15: 65, 16: 66, 17: 67})
"""Fitted lung lobe source label -> volume code (L upper, L lower, R upper, R middle, R lower)."""
LOBE_CODES = _codes(LOBES.values())
"""Lung lobe volume codes 63-67."""
LEFT_LOBE_CODES = (63, 64)
"""Left upper and lower lobe volume codes."""
VESSEL_LUMENS = MappingProxyType(
    {"aorta": 307, "pulmonary_artery": 308, "pulmonary_vein": 309, "ivc": 310, "svc": 311}
)
"""Chest great-vessel lumen codes by vessel."""
VESSEL_WALLS = MappingProxyType(
    {"aorta": 85, "ivc": 86, "pulmonary_artery": 87, "pulmonary_vein": 105, "svc": 106}
)
"""Chest great-vessel wall codes by vessel."""
VEIN_LUMENS = (309, 310, 311)
"""Venous lumens that end at an atrium: pulmonary veins, IVC, SVC."""
AIR, TRACHEA, OESOPHAGUS = 0, 68, 69
RETIRED = 9000
"""Retired code awaiting reassignment (never rendered)."""
UNKNOWN = 65535
"""Outside prepared coverage."""


EPICARDIAL_FAT_LABEL = 2001
"""Mesh label of simulated epicardial fat (CT whole-model hearts): the pericardial owner's fat."""
NATIVE_TET_LABEL_CODES = MappingProxyType(
    {
        **{label: NATIVE_OFFSET + label for label in range(30, 43)},
        EPICARDIAL_FAT_LABEL: PERICARDIAL_LAYER_CODES["epicardial_fat"],
    }
)
"""The one explicit map from a mesh tetrahedron label to its volume code: tissue labels 30-42 are
``1000 + label`` and the simulated epicardial fat is the epicardial-fat class 2001 (moving with
the heart). A label outside the map is refused (``native_tet_codes``): an offset convention would
send 2001 to 3001, the saved aortic-leaflet code."""
_RESERVED_AGAINST_NATIVE_TETS = frozenset(
    {*SAVED_LEAFLETS, *DECLARED_STUB_WALL, *NATIVE_SURFACE_CODES}
)
for _label, _code in NATIVE_TET_LABEL_CODES.items():
    if _code in _RESERVED_AGAINST_NATIVE_TETS:
        raise ValueError(f"Mesh label {_label} maps to the reserved volume code {_code}")


def native_tet_codes(labels):
    """Volume code per tetrahedron label (numpy int array in, int32 array out). A label that is
    not in ``NATIVE_TET_LABEL_CODES`` raises ``ValueError`` naming the labels (the surround 60/61
    are removed by the caller before)."""
    import numpy as np

    labels = np.asarray(labels)
    unknown = sorted(int(v) for v in np.unique(labels) if int(v) not in NATIVE_TET_LABEL_CODES)
    if unknown:
        raise ValueError(f"Mesh labels {unknown} have no native volume code (labels.py)")
    lut = np.zeros(int(labels.max()) + 1 if labels.size else 1, np.int32)
    for label, code in NATIVE_TET_LABEL_CODES.items():
        if label < len(lut):
            lut[label] = code
    return lut[labels]


def is_native(code):
    """Whether a volume code belongs to the native heart footprint."""
    return int(code) in NATIVE_HEART


def code_for_native_label(label):
    """Volume code of a native mesh tissue label (30 -> 1030)."""
    return NATIVE_OFFSET + int(label)


def cavity_code(surface_id):
    """Volume code of a native cavity/lumen surface id (130 -> 2130)."""
    return CAVITY_OFFSET + int(surface_id)
