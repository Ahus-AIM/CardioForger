"""One anatomical scene selector for all scanner frontends."""

import json
import tempfile
from pathlib import Path

from cardioforger.anatomy.model import Position
from cardioforger.imaging.scene.layer import load_scene


def resolve_cli_scene(args, *, modality):
    """Direct scanner defaults select matching anatomy; native-only is explicit."""
    scene = getattr(args, "scene", None)
    if getattr(args, "native_only", False):
        if getattr(args, "anatomy", None) is not None or scene not in (None, Path("@prepared")):
            raise ValueError("--native-only cannot be combined with --anatomy or a custom --scene")
        return None
    if scene == Path("@prepared"):
        from cardioforger.anatomy.model import prepared_model_path
        from cardioforger.imaging.materials import default_config_path

        case = Path(args.case)
        args.anatomy = prepared_model_path(
            getattr(args, "anatomy", None),
            case_path=case if case.suffix == ".npz" else case / "case.npz",
        )
        return default_config_path(
            "scene_full_echo_close.json" if modality == "us" else "scene_full_default.json"
        )
    return scene


def load_render_scene(path, parts, reference_positions, *, modality, anatomy_model=None):
    expected = Position.US if modality == "us" else Position.CT_MR
    if path is None:
        if anatomy_model is None:
            return None  # native-only physics/reference render; no body fitting
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.json"
            path.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "layers": [
                            {
                                "layer": "anatomy",
                                "spec": {
                                    "schema": 1,
                                    "model": str(Path(anatomy_model).resolve()),
                                    "position": expected.value,
                                },
                            }
                        ],
                    }
                )
            )
            scene = load_scene(path, parts, reference_positions, anatomy_model=anatomy_model)
    else:
        scene = load_scene(path, parts, reference_positions, anatomy_model=anatomy_model)
    for layer in scene.layers:
        if hasattr(layer, "model") and hasattr(layer, "position") and layer.position != expected:
            raise ValueError(f"{modality} requires the canonical {expected.value} anatomy position")
    return scene
