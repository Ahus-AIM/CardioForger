"""Half-precision velocity exports (``connected-flow-replay --field-dtype float16``).

The option is off by default; readers widen float16 face velocities to float32.
"""

import argparse

import numpy as np

from cardioforger.flow.connected_flow_replay import add_arguments
from cardioforger.flow.vortical_tracer_replay import widen_half
from cardioforger.imaging import frames
from cardioforger.imaging.us.flow import load_field


def test_field_dtype_defaults_to_float32():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    assert parser.parse_args(["--source", "s", "--output", "o"]).field_dtype == "float32"
    args = parser.parse_args(["--source", "s", "--output", "o", "--field-dtype", "float16"])
    assert args.field_dtype == "float16"


def test_readers_widen_float16_faces(tmp_path):
    rng = np.random.default_rng(0)
    faces = rng.normal(0, 0.5, (3, 6, 5, 4)).astype(np.float32)
    path = tmp_path / "flow-LH-000002.npz"
    np.savez(
        path,
        time_s=0.002,
        velocity_m_s=faces.astype(np.float16),
        fluid_mask=np.ones((6, 5, 4), bool),
        origin_m=np.zeros(3),
        spacing_m=0.0015,
        velocity_layout="mac-lower-faces",
    )
    imaging = frames.load_flow_field(path)
    assert imaging.velocity_m_s.dtype == np.float32
    reference = frames.mac_to_cell_centres(faces, np.ones((6, 5, 4), bool))
    assert np.abs(imaging.velocity_m_s - reference).max() < 2e-3
    us = load_field(path, "cpu")
    assert str(us.velocity.dtype) == "torch.float32"
    widened = widen_half(faces.astype(np.float16))
    assert widened.dtype == np.float32 and np.abs(widened - faces).max() < 2e-3
    same = widen_half(faces)
    assert same.dtype == np.float32 and same is not faces and np.array_equal(same, faces)
