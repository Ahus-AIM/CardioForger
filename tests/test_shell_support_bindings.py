from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.components.shell_support_bindings import prepare_shell_support_bindings
from cardioforger.valves.valve_geometry import SourceAttachment


def test_existing_root_feet_and_repeated_anchor_order_preserved():
    source = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [10.0, 1.0, 0.0],
        ]
    )
    roots = SourceAttachment(
        np.array([0, 1]), np.array([[0], [3]]), np.ones((2, 1)), "explicit generated root fixture"
    )
    definition = SimpleNamespace(reference_source_nodes_m=source, roots=roots)
    mesh = SimpleNamespace(
        vertices=np.array([[0.2, 0.2, 0.01], [0.3, 0.2, 0.02]]),
        fixed=np.array([True, False]),
        chord_anchors=np.array([[10.1, 0.1, 1.0], [0.1, 0.1, 1.0], [10.1, 0.1, 1.0]]),
    )
    kwargs = dict(world_center_m=np.zeros(3), world_frame_rows=np.eye(3))
    fixed, anchors, metadata = prepare_shell_support_bindings(
        mesh, definition, source, np.array([[0, 1, 2], [3, 4, 5]]), **kwargs
    )
    assert metadata["fixed_vertex_ids"] == [0]
    assert metadata["anchor_prepared_root_indices"] == [1, 0, 1]
    np.testing.assert_array_equal(anchors.reference_points_m, mesh.chord_anchors)
    assert fixed.reference_source_sha256 == anchors.reference_source_sha256
    with pytest.raises(ValueError, match="reference identity differs"):
        prepare_shell_support_bindings(
            mesh, definition, source + 0.001, np.array([[0, 1, 2], [3, 4, 5]]), **kwargs
        )
