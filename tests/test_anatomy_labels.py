import re
from pathlib import Path

import numpy as np
import pytest

from cardioforger.anatomy import labels as vocab

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = ROOT / "src/cardioforger"


def test_named_sets_are_sorted_immutable_and_disjoint_where_required():
    for name in dir(vocab):
        value = getattr(vocab, name)
        if name.isupper() and isinstance(value, tuple):
            assert list(value) == sorted(set(value)), name
    parts = [
        vocab.NATIVE_MYOCARDIUM,
        vocab.NATIVE_VALVE_BLOCKS,
        vocab.NATIVE_PASSAGE_PROXIES,
        vocab.NATIVE_ROOT_WALL,
        vocab.NATIVE_APPOSITION_BAND,
        vocab.NATIVE_FIBROUS_SKELETON,
    ]
    assert sum(len(p) for p in parts) == len(set().union(*parts))
    assert set().union(*parts) == set(vocab.NATIVE_TISSUE) == set(range(1030, 1043))
    groups = [
        vocab.NATIVE_TISSUE,
        vocab.NATIVE_SURFACE_CODES,
        vocab.SAVED_LEAFLETS,
        vocab.DECLARED_STUB_WALL,
        vocab.PERICARDIAL_LAYERS,
        vocab.LOBE_CODES,
        tuple(vocab.VESSEL_LUMENS.values()),
        tuple(vocab.VESSEL_WALLS.values()),
        vocab.SURROUND,
        (vocab.AIR, vocab.TRACHEA, vocab.OESOPHAGUS, vocab.RETIRED, vocab.UNKNOWN),
    ]
    assert sum(len(g) for g in groups) == len(set().union(*groups))
    assert set(vocab.NATIVE_CAVITIES) | set(vocab.NATIVE_ROOT_LUMENS) <= set(
        vocab.NATIVE_SURFACE_CODES
    )
    assert not set(vocab.NATIVE_HEART) & set(vocab.DECLARED_STUB_WALL)
    # Earlier rigid membership is preserved exactly (widening it is a separate decision).
    assert (
        *range(1030, 1039), 1041, 1042, 2130, 2131, 2132, 2133, 3000, 3001, 3002, 3003
    ) == vocab.RIGID_TRANSPORT  # fmt: skip
    assert vocab.ENVELOPE_SEED == (1030, 1031, 1032, 1033, 2130, 2131, 2132, 2133)
    assert (*range(1030, 1043), 2130, 2131, 2132, 2133) == vocab.PROBE_TARGET_HEART
    assert vocab.ATTACHMENT_ANCHORS == (1030, 1031, 1032, 1033, 1040, 1041, 3039)
    assert vocab.LEAFLET_PROTECTED == (1030, 1031, 1032, 1033, 1040, 1041, 1042, 3039)
    assert dict(vocab.LOBES) == {13: 63, 14: 64, 15: 65, 16: 66, 17: 67}
    assert np.isin(np.array([1035, 1039, 2131]), vocab.RIGID_TRANSPORT).tolist() == [
        True,
        False,
        True,
    ]
    with pytest.raises(TypeError):
        vocab.LOBES[18] = 68


def test_helpers_match_volume_code_conventions():
    assert vocab.code_for_native_label(40) == 1040
    assert vocab.cavity_code(133) == 2133
    assert vocab.is_native(2178) and vocab.is_native(3002) and vocab.is_native(1039)
    assert not vocab.is_native(3039) and not vocab.is_native(2001) and not vocab.is_native(309)


LITERAL = re.compile(
    r"range\(\s*(1030|2130|3000)\b"
    r"|\b(1030|2130)\s*<=\s*\w+"
    r"|\b1030,\s*1031,\s*1032"
    r"|\b2130,\s*2131,\s*2132"
    r"|\b3000,\s*3001,\s*3002"
    r"|\b63,\s*64,\s*65"
)


def test_no_production_module_hand_types_the_native_vocabulary():
    offenders = []
    for path in PRODUCTION.rglob("*.py"):
        if path.name == "labels.py" and path.parent.name == "anatomy":
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if LITERAL.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_mesh_labels_map_explicitly_to_native_codes_and_fat_is_not_a_leaflet():
    import numpy as np

    from cardioforger.anatomy import labels as L

    labels = np.array([30, 40, 42, 2001, 33])
    codes = L.native_tet_codes(labels)
    assert codes.tolist() == [1030, 1040, 1042, 2001, 1033]  # tissue is 1000 + label as before
    assert 3001 not in codes and L.NATIVE_TET_LABEL_CODES[2001] == 2001
    assert set(L.NATIVE_TET_LABEL_CODES.values()).isdisjoint(
        {*L.SAVED_LEAFLETS, *L.DECLARED_STUB_WALL, *L.NATIVE_SURFACE_CODES}
    )


def test_a_mesh_label_without_a_native_code_is_refused_by_name():
    import numpy as np
    import pytest

    from cardioforger.anatomy import labels as L

    with pytest.raises(ValueError, match=r"\[99, 2002\]"):
        L.native_tet_codes(np.array([30, 99, 2002]))
    with pytest.raises(ValueError, match="no native volume code"):
        L.native_tet_codes(np.array([60]))  # the surround is dropped by the caller, never mapped
