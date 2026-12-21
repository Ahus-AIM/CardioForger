"""CPU checks of the scaling rule of ``ct_mesh.valves`` (the valve templates of the CT hearts)."""

from cardioforger.components.ct_mesh import valves


def test_semilunar_spec_overrides_reach_build_rounded_shell():
    from cardioforger.valves import right_valve_templates as templates

    seen = {}

    def recorder(case, name, **kwargs):
        seen[name] = kwargs
        return "built"

    original = templates.build_rounded_shell
    templates.build_rounded_shell = recorder
    try:
        with valves._semilunar_specs({"aortic": {"spec": {"free_edge_centre_height_m": 0.003}}}):
            assert templates.build_rounded_shell(None, "aortic", roll_deg=-10.0) == "built"
            templates.build_rounded_shell(None, "pulmonary")
    finally:
        templates.build_rounded_shell = original
    assert seen["aortic"]["spec"] == {"free_edge_centre_height_m": 0.003}
    assert seen["aortic"]["roll_deg"] == -10.0
    assert "spec" not in seen["pulmonary"]
