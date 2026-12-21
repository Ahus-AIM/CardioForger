"""The Karlsruhe reference heart in the cohort chain: beat, replay, replay screen, imaging.

The CT hearts of the cohort are CT hearts (a built mesh, a generated coronary tree, a beat of
``whole_model``, a coronary beat-frame screen). The Karlsruhe reference heart,
``data/main-root12`` (``--pack karlsruhe``), is not a CT heart: its beat and flow replay are the
launcher's (``scripts/run_main_simulation.py --heart karlsruhe``, one 800 ms beat from rest), its
coronaries are the model's own registry trees (``fit-anatomy`` inherits them), and no build or
screen exists for it. The chain therefore runs

``fit``, ``build``, ``screen``
    not applicable: registry heart (recorded as such, never as passed),
``beat``
    the launcher (heart stage and replay in one command),
``replay``
    the launcher's replay, recorded from the same command,
``replay_screen``
    ``beat_realism --replay``, the same screen and waivers as for the CT hearts,
``imaging``
    ``cohort_imaging`` with the marker ``registry-heart.json`` in the chain folder: the same stage
    code, the steps that need a registered arterial template recorded as not applicable.

The folder ``OUT/karlsruhe`` keeps the layout of a CT heart's chain so that every later stage reads
it unchanged: ``beat/main/{run,replay}`` is the launcher's output; ``beat/run/full-beat`` and
``replay/replay`` are links to its beat record and replay. The marker names the dataset and the
mechanics case the beat was made from. Folders made before the heart had this name carry the case
``250`` in their marker; a reader uses what the marker says, never the number.

The number 250 names the CT case 250 mesh (``data/ct250-mesh``, ``whole_model run``), not this
heart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

KARLSRUHE = "karlsruhe"
HEARTS = {KARLSRUHE: "main-root12"}
"""Name of a registry heart in the chain and the dataset under the data root that holds it."""
LABEL = "Karlsruhe reference heart"
NO_PACK = {
    "250": "there is no cohort pack of the CT case 250 mesh: bootstrap/ct250-mesh holds the "
    "finished mesh (joint-vessels-v5-cs.npz, fat-best.npz, trees) but not what the chain reads "
    "from a cohort pack (heart.npz, whole-model-config.json, coronary-selection.json, "
    "build-record.json, which come from a build and its fit and screen). The Karlsruhe reference "
    "heart is --pack karlsruhe; the CT case 250 mesh runs with: python -m "
    "cardioforger.components.ct_mesh.whole_model run --output DIR",
}
"""Case numbers that name no pack of the chain, and what to run instead."""
MARKER = "registry-heart.json"
NOT_APPLICABLE = "not applicable: registry heart"
NOT_APPLICABLE_VERDICT = "not_applicable"
NOT_APPLICABLE_STAGES = {
    "fit": "the heart is the registry's; its anatomy is fitted by the imaging stage "
    "(fit-anatomy) from the launcher's beat",
    "build": "the mesh is the Karlsruhe reference heart's (data/main-root12), not built from a CT",
    "screen": "the coronaries are the model's own registry trees, not a generated tree "
    "registered on the beat; the readback of the imaging stage checks them on the fitted model",
}
"""The chain stages that do not exist for a registry heart and why."""


def is_registry(case):
    return str(case) in HEARTS


def label(case):
    """How captions and movies name a heart of the chain: the Karlsruhe reference heart, else
    ``Case N``."""
    return LABEL if str(case) == KARLSRUHE else f"Case {case}"


def page_heading(case):
    """The heading of the gallery page of a heart's cines."""
    return (
        f"{LABEL} MR and anatomy"
        if str(case) == KARLSRUHE
        else f"{label(case)} template-route MR and anatomy"
    )


def fit_name(case):
    """The name of the anatomy fit of a registry heart's imaging stage (a marker of the earlier
    numbering names it ``case250-registry``)."""
    return f"{case}-registry" if str(case) == KARLSRUHE else f"case{case}-registry"


def dataset(case, data_root=None):
    """The unpacked dataset of a registry heart (``scripts/data_package.py unpack``)."""
    from cardioforger.core.artifacts import data_root as default_root

    return Path(data_root or default_root()) / HEARTS[str(case)]


def mechanics_of(data):
    """The prepared mechanics case the launcher simulates and every scanner reads."""
    return Path(data) / "prepared" / "mechanics"


def launcher_command(output, data, device):
    """The launcher of the default beat: one 800 ms beat of the default stack and its detailed flow
    replay, on ``data`` (absolute)."""
    from cardioforger.core.artifacts import source_root

    return [
        sys.executable,
        str(source_root() / "scripts" / "run_main_simulation.py"),
        "--heart",
        "karlsruhe",
        "--output",
        str(output),
        "--data-dir",
        str(data),
        "--device",
        device,
    ]


def read_marker(chain_dir):
    """The marker of a registry heart's chain folder, or ``None`` for a CT heart's."""
    path = Path(chain_dir) / MARKER
    return json.loads(path.read_text()) if path.is_file() else None


def link(target, source):
    """``target`` as a symbolic link to ``source`` (an existing link to it is left; another thing
    there is an error)."""
    target, source = Path(target), Path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        if target.resolve() != source.resolve():
            raise FileExistsError(f"{target} is not a link to {source}")
        return
    target.symlink_to(source)


def lay_out(heart_dir, launch):
    """Give the launcher's output ``launch`` (``beat/main``) the places the CT chain reads:
    ``beat/run/full-beat`` (the beat record) and ``replay/replay`` (the flow replay)."""
    heart_dir, launch = Path(heart_dir), Path(launch)
    link(heart_dir / "beat" / "run" / "full-beat", launch / "run")
    link(heart_dir / "replay" / "replay", launch / "replay")


def write_marker(heart_dir, case, data):
    """Record which dataset and mechanics case the chain folder's beat is made from."""
    document = {
        "schema": "registry-heart-v1",
        "case": str(case),
        "dataset": HEARTS[str(case)],
        "data": str(data),
        "mechanics": str(mechanics_of(data)),
        "stages_not_applicable": NOT_APPLICABLE_STAGES,
    }
    path = Path(heart_dir) / MARKER
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1) + "\n")
    return document


def beat_case_sha256(full_beat):
    """The sha256 of the mechanics ``case.npz`` the beat record says it was simulated on."""
    manifest = json.loads((Path(full_beat) / "beat-manifest.json").read_text())
    return manifest["provenance"]["case_npz_sha256"], manifest["provenance"]["case_npz"]


def fit_command(case, mechanics, run, prepared, device, chest, name=None):
    """``fit-anatomy`` of the Karlsruhe reference heart in the named ``chest``
    (``anatomy.merged.fit_arguments``: heart unscaled, chest scale ``auto``, the source frame and
    sweep window of ``fit-anatomy``'s defaults, the nominal initial pose, the inherited coronary
    template), stopped after the ``ct_mr`` position (``--positions ct_mr``: the chest pack of a
    clone carries the MR inputs only; the ultrasound position needs the artifact root's asset).
    ``name`` defaults to ``fit_name(case)``."""
    from cardioforger.anatomy import merged

    return merged.fit_process(
        merged.fit_arguments(
            mechanics,
            run,
            prepared,
            chest=chest,
            route=("--positions", "ct_mr"),
            device=device,
            name=name or fit_name(case),
        )
    )
