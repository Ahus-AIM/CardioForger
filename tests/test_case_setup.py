"""``prepare_case`` on a one-tetrahedron mesh: named refusals for incomplete material settings."""

import numpy as np
import pytest

from cardioforger.core.case import prepare_case

SETTINGS = """<Mesh><Tetgen><Unit>1e-3</Unit>
<Nodes>t.node</Nodes><Elements>t.ele</Elements><Bases>t.bases</Bases><Surfaces>t.sur</Surfaces>
</Tetgen></Mesh>
<Materials>
<Mat_Default><Density>1082</Density></Mat_Default>
{materials}
</Materials>
"""
NEO_HOOKE = "<Mat_34><Type>NeoHooke</Type><NeoHooke>{values}</NeoHooke></Mat_34>"


def write_mesh(directory, label=34):
    nodes = "5 3 0 1\n1 0 0 0 0\n2 10 0 0 0\n3 0 10 0 0\n4 0 0 10 0\n5 10 10 10 0\n"
    (directory / "t.node").write_text(nodes)
    (directory / "t.ele").write_text(f"2 4 1\n1 1 2 3 4 {label}\n2 2 3 4 5 {label}\n")
    (directory / "t.bases").write_text("2\n1 1 0 0 0 1 0 0 0 1\n2 1 0 0 0 1 0 0 0 1\n")
    (directory / "t.sur").write_text("2 4\n1 1 2 3 131\n2 2 3 5 131\n")


def settings_file(directory, materials):
    path = directory / "settings.xml"
    path.write_text(SETTINGS.format(materials=materials))
    return path


def test_complete_material_prepares(tmp_path):
    write_mesh(tmp_path)
    material = NEO_HOOKE.format(values="<a>1e6</a><k>650e3</k>")
    prepare_case(settings_file(tmp_path, material), tmp_path / "case")
    with np.load(tmp_path / "case/case.npz") as case:
        assert case["parameters"][0, 1] == 1e6 and case["parameters"][0, 2] == 650e3
        assert case["parameters"][0, 10] == 34


def test_a_label_without_material_is_named(tmp_path):
    write_mesh(tmp_path, label=77)
    material = NEO_HOOKE.format(values="<a>1e6</a><k>650e3</k>")
    with pytest.raises(ValueError, match="no Mat_77"):
        prepare_case(settings_file(tmp_path, material), tmp_path / "case")


def test_a_material_without_stiffness_is_named_not_nan(tmp_path):
    write_mesh(tmp_path)
    material = NEO_HOOKE.format(values="<a>1e6</a>")
    with pytest.raises(ValueError, match=r"Mat_34 .*no NeoHooke/k"):
        prepare_case(settings_file(tmp_path, material), tmp_path / "case")
