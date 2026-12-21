"""Exact allocation-policy parity against the original anatomical query operator."""

import copy
import json
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from anatomy_model_support import model_fixture, scene_spec

from cardioforger.anatomy.pericardium import ContinuousEnvelope, ReferenceSpec
from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.scene.anatomy import AnatomyLayer
from cardioforger.imaging.volume import VoxelGrid


def reference_query(self, points, *, heart=False, strict=True, positions=None):
    """Original operator; preserve its FP64 operation order."""
    if positions is not None and self.motion is not None:
        points = self.motion.pull_back(points, positions)
    xyz = (points.double() @ self._matrix + self._offset - self._origin) / self._spacing
    ix = torch.floor(xyz + 0.5).long()
    shape = torch.tensor(
        self._codes.shape if self._codes is not None else self._ids.shape, device=points.device
    )
    valid = ((ix >= 0) & (ix < shape)).all(-1)
    ix = torch.minimum(ix.clamp_min(0), shape - 1)
    if self._codes is None:
        raw_codes = None
        ids = self._ids[ix[:, 0], ix[:, 1], ix[:, 2]]
    else:
        raw_codes = self._codes[ix[:, 0], ix[:, 1], ix[:, 2]].long() & 65535
        ids = self._code_to_part[raw_codes]
    codes = None
    if self.envelope is not None:
        codes = self.envelope.torch_query(xyz)
        ids = torch.where(codes != 65535, self._code_to_part[codes], ids)
    valid &= ids >= 0
    if strict and not bool(valid.all()):
        raise ValueError(
            "Scanner query leaves prepared anatomy coverage; prepare a larger fitted model"
        )
    if heart:
        result = (
            self._heart[ix[:, 0], ix[:, 1], ix[:, 2]]
            if raw_codes is None
            else self._code_is_native[raw_codes]
        )
    else:
        result = ids
    if heart and codes is not None:
        result = torch.where(codes != 65535, self._code_is_native[codes], result)
    return torch.where(valid, result, False if heart else -1)


def reference_grid_state(self, grid, frame=None):
    """Original whole-grid query/cache path, including duplicate center allocation."""
    positions = self._frame_positions(frame)
    if positions is None:
        return self._static_grid_state(grid)
    key = (grid, self.motion._key(positions))
    if self._frame_owners is not None and self._frame_owners[0] == key:
        return self._frame_owners[1]
    reused = self._previous_grid == grid
    self._previous_grid = grid
    points = grid.world_centres(self.device).reshape(-1, 3)
    if reused:
        owner = self._static_grid_state(grid)["owner"].clone()
        index = torch.nonzero(self.motion.current_support(points, positions)).flatten()
        owner[index] = self._query(points[index], strict=False, positions=positions)
    else:
        owner = self._query(points, strict=False, positions=positions)
    state = {"owner": owner, "positions": positions}
    self._frame_owners = (key, state)
    return state


def categorical_layer(device, compact, envelope):
    layer = object.__new__(AnatomyLayer)
    raw = np.arange(27, dtype=np.uint16).reshape(3, 3, 3)
    raw[0, 1, 0], raw[1, 1, 1] = 40000, 65535
    lut = torch.arange(65536, device=device, dtype=torch.int32)
    lut[40000], lut[65535] = 2403, -1
    native = torch.zeros(65536, device=device, dtype=torch.bool)
    native[1:20:2] = True
    layer._codes = torch.tensor(raw.view(np.int16), device=device) if compact else None
    layer._dense_ids = None if compact else lut[torch.tensor(raw.astype(np.int64), device=device)]
    layer._dense_heart = native[torch.tensor(raw.astype(np.int64), device=device)]
    layer._code_to_part, layer._code_is_native = lut, native
    layer._matrix = torch.eye(3, dtype=torch.float64, device=device)
    layer._offset = layer._origin = torch.zeros(3, dtype=torch.float64, device=device)
    layer._spacing, layer.surroundings_motion = 1.0, "static"
    layer.envelope = None
    if envelope:
        eligible = raw != 65535
        layer.envelope = ContinuousEnvelope(
            raw.copy(),
            eligible,
            (np.indices(raw.shape)[0] - 0.8).astype(np.float32),
            np.ones(raw.shape, np.float32),
            np.zeros(3),
            1.0,
            0.2,
            ReferenceSpec(),
        )
    return layer


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("envelope", [False, True])
def test_owner_and_heart_match_original_at_boundaries(device, compact, envelope):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    layer = categorical_layer(device, compact, envelope)
    centres = np.array(list(np.ndindex(3, 3, 3)), dtype=np.float64)
    edges = [
        np.nextafter(v, direction) for v in (-0.5, 0.5, 2.5) for direction in (-np.inf, np.inf)
    ]
    points = torch.tensor(
        np.concatenate((centres, np.array([[v, 0.0, 0.0] for v in [*edges, -0.5, 0.5, 2.5]]))),
        device=device,
        dtype=torch.float64,
    )
    untouched = points.clone()
    for heart in (False, True):
        actual = layer._query(points, heart=heart, strict=False)
        expected = reference_query(layer, points, heart=heart, strict=False)
        assert torch.equal(actual, expected)
        assert torch.equal(points, untouched)
        for query in (layer._query, MethodType(reference_query, layer)):
            with pytest.raises(ValueError, match="coverage"):
                query(points, heart=heart)
        valid = torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=torch.float64)
        assert torch.equal(
            layer._query(valid, heart=heart), reference_query(layer, valid, heart=heart)
        )


def test_reused_moving_grid_matches_original_with_one_centres_buffer(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    frame_path = tmp_path / "source.npz"
    np.savez(frame_path, position=context.case["nodes"])
    document = json.loads(path.read_text())
    document["files"][str(frame_path)] = file_sha256(frame_path)
    document["source_frame"] = dict(source_frame_sha256=file_sha256(frame_path), time_s=0.2)
    from cardioforger.anatomy.model import _digest

    document.pop("identity")
    document["identity"] = _digest(document)
    path.write_text(json.dumps(document))
    parts.cavity_triangles = {"LV": torch.zeros((0, 3), dtype=torch.long)}
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path, "us"))
    assert layer.motion is not None
    reference = copy.copy(layer)
    reference._query = MethodType(reference_query, reference)
    reference._grid_state = MethodType(reference_grid_state, reference)
    grid = VoxelGrid((-0.006,) * 3, 0.001, (12, 12, 12))
    nodes = context.case["nodes"]
    frames = [
        SimpleNamespace(time_s=0.2, positions_m=nodes),
        SimpleNamespace(time_s=0.3, positions_m=nodes + np.array([0.0005, 0, 0])),
    ]
    calls = []
    original = VoxelGrid.world_centres

    def count_centres(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(VoxelGrid, "world_centres", count_centres)
    expected = [reference._grid_state(grid, frame)["owner"].clone() for frame in frames]
    assert len(calls) == 3
    calls.clear()
    actual = [layer._grid_state(grid, frame)["owner"].clone() for frame in frames]
    assert len(calls) == 2
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
