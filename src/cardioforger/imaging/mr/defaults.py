"""Bind the single current cine acquisition to its actual prepared anatomy and beat.

Only source identities and fixed preparation are reusable. Live material, motion
and scanner controls are reconstructed by the tensor adapter for every call.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from cardioforger.anatomy.model import AnatomicalModel, prepared_model_path
from cardioforger.core.artifacts import cache_directory
from cardioforger.imaging.vessel_waveforms import export


def bind_sources(values, *, run, case=None, anatomy=None):
    """Resolve explicit source placeholders, never borrow a waveform from another beat."""
    block = values.get("pulmonary")
    if not block or not any(
        block.get(key) in ("@record", "@prepared") for key in ("waveforms", "tree_directory")
    ):
        return values
    if block.get("tree_directory") == "@prepared":
        model = AnatomicalModel.load(prepared_model_path(anatomy, case_path=case))
        tree = model.document.get("vessel_tree")
        if tree is not None:
            block["tree_directory"] = str((model.path.parent / tree).resolve())
        elif model.document.get("format") == "fitted-anatomical-model-v2":
            # A layered model owns its vessel graph and lung lobes: the tree is derived from them.
            from cardioforger.anatomy.lung_vessels_model import bind_package

            block["tree_directory"] = str(bind_package(model))
        else:
            raise ValueError(
                "Prepared anatomy has no source-bound vessel tree; prepare it before MR acquisition"
            )
    if block.get("waveforms") == "@record":
        run = Path(run).resolve()
        manifest = (run / "beat-manifest.json").read_bytes()
        document = json.loads(manifest)
        argv = document["provenance"].get("argv", [])
        if "--settings" not in argv:
            raise ValueError("Recorded effective --settings required for vessel waveforms")
        settings = Path(argv[argv.index("--settings") + 1])
        # Small source/implementation identities key the derived data. The exporter
        # verifies effective settings and refuses unavailable pressure/flow arrays.
        implementation = Path(__file__).parents[1] / "vessel_waveforms.py"
        key = hashlib.sha256(
            manifest + settings.read_bytes() + implementation.read_bytes()
        ).hexdigest()
        folder = cache_directory("cardiac/vessel-waveforms")
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / (key + ".json")
        if not target.exists():
            descriptor, name = tempfile.mkstemp(prefix=key, suffix=".json", dir=folder)
            os.close(descriptor)
            try:
                export(run, settings, Path(name))
                os.replace(name, target)
            finally:
                Path(name).unlink(missing_ok=True)
        block["waveforms"] = str(target)
    return values
