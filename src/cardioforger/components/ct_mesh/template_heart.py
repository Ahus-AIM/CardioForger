"""Heart of a case on the case 250 template route: the template plus the packed node positions.

A heart fitted to a case's surfaces keeps the finished case 250 heart's connectivity, labels,
surface ids and vessel end nodes; only node positions differ (``morph`` template route). The
rebuild therefore delivers such a heart as the template of the repository
(``bootstrap/ct250-mesh``) with the node positions of the seed pack of the case, and, for a heart
whose cap repair re-triangulated closure disks, the replacement rows of the surface triangles.
Nothing else is written, and the arrays of the result are the arrays of the accepted heart.

Maintainer: ``python -m cardioforger.components.ct_mesh.template_heart pack`` writes the
seed pack of a case from an accepted heart and its measured-opening and tree files, and verifies
that the rebuild of the heart reproduces the accepted file byte for byte.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from . import ct_inputs, template_defaults

NODES_NAME = "inputs/fitted-nodes.npy"
TRIANGLES_NAME = "inputs/closure-triangles.npz"
BORES_NAME = "inputs/bores.json"
CS_STUB_NAME = "inputs/cs_stub.json"
TREE_NAME = "inputs/tree.json"


class TemplateError(RuntimeError):
    """The template, the packed positions or the triangle rows do not form the accepted heart."""


def _load(path):
    with np.load(path, allow_pickle=True) as store:
        return {key: store[key] for key in store.files}


def build(template, nodes, target, *, triangles=None, template_sha256=None):
    """Write the heart: ``template`` with ``nodes`` (an ``.npy`` of float64 positions in metres)
    and, when given, the rows of ``triangles`` (an ``.npz`` with ``rows`` and ``triangles``)
    replaced. Returns the sha256 of ``target``."""
    template = Path(template)
    if template_sha256 and file_sha256(template) != template_sha256:
        raise TemplateError(f"the template {template} is not the pinned file {template_sha256}")
    mesh = _load(template)
    positions = np.load(nodes, allow_pickle=False)
    if positions.dtype != np.float64 or positions.shape != mesh["nodes"].shape:
        raise TemplateError(
            f"packed positions are {positions.dtype} {positions.shape}; the template has "
            f"float64 {mesh['nodes'].shape}"
        )
    if not np.isfinite(positions).all():
        raise TemplateError("packed positions are not finite")
    mesh["nodes"] = positions
    if triangles is not None:
        with np.load(triangles, allow_pickle=False) as store:
            rows, replacement = store["rows"], store["triangles"]
        if (
            rows.ndim != 1
            or replacement.shape != (len(rows), 3)
            or len(set(rows.tolist())) != len(rows)
        ):
            raise TemplateError("the triangle rows are not a unique list with three nodes each")
        if rows.min() < 0 or rows.max() >= len(mesh["triangles"]):
            raise TemplateError("a triangle row is outside the template surface")
        if replacement.min() < 0 or replacement.max() >= len(positions):
            raise TemplateError("a replacement triangle names a node outside the mesh")
        mesh["triangles"] = mesh["triangles"].copy()
        mesh["triangles"][rows] = replacement
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **mesh)
    return file_sha256(target)


def differences(template, heart):
    """What differs between the template and a fitted heart: the arrays that are not equal, and
    the surface rows that are not (a list)."""
    base, fitted = _load(template), _load(heart)
    if "groups" not in fitted:  # a fit output carries no per-cell groups: the template's apply
        fitted["groups"] = base["groups"]
    if list(base) != list(fitted):
        raise TemplateError(f"array names differ: {list(base)} against {list(fitted)}")
    changed = [key for key in base if not np.array_equal(base[key], fitted[key])]
    rows = np.flatnonzero((base["triangles"] != fitted["triangles"]).any(1))
    return changed, rows


def extract(template, heart, output):
    """Write the pack files of an accepted ``heart`` fitted from ``template`` into ``output``:
    ``fitted-nodes.npy`` and, when surface rows differ, ``closure-triangles.npz``. Arrays other
    than the nodes and triangles must equal the template's."""
    changed, rows = differences(template, heart)
    for key in changed:
        if key not in ("nodes", "triangles"):
            raise TemplateError(f"the fitted heart changes {key}: not a template-route heart")
    fitted = _load(heart)
    output = Path(output)
    (output / "inputs").mkdir(parents=True, exist_ok=True)
    np.save(output / NODES_NAME, fitted["nodes"])
    written = [NODES_NAME]
    if len(rows):
        np.savez(output / TRIANGLES_NAME, rows=rows, triangles=fitted["triangles"][rows])
        written.append(TRIANGLES_NAME)
    return written


def pack(case, config, template, accepted, output, *, log=print):
    """Maintainer step: the seed pack of ``case`` from the accepted files. ``accepted``:
    ``heart``, ``bores``, ``cs_stub`` and ``tree`` (paths).
    The rebuild of the heart from the new pack must reproduce the accepted heart byte for byte;
    otherwise nothing is kept."""
    cfg = json.loads(Path(config).read_text())
    if str(cfg["case"]) != str(case):
        raise TemplateError(f"{config} is the configuration of case {cfg['case']}")
    table = cfg["pack_sources"]["inputs"]
    sources = {
        "heart": accepted["heart"],
        "bores": accepted["bores"],
        "cs_stub": accepted["cs_stub"],
        "tree": accepted["tree"],
    }
    wanted = cfg["recorded"]
    for key, name in (("heart", "heart"), ("bores", "bores_json"), ("cs_stub", "cs_stub_json")):
        if file_sha256(sources[key]) != wanted[name]:
            raise TemplateError(f"the accepted {key} {sources[key]} is not the recorded {name}")
    if file_sha256(sources["tree"]) != cfg["coronary_inputs_sha256"]["tree"]:
        raise TemplateError("the accepted tree is not the pinned tree")
    with tempfile.TemporaryDirectory(dir=Path(output).parent) as scratch:
        stage = Path(scratch)
        written = extract(template, sources["heart"], stage)
        shutil.copyfile(sources["bores"], stage / BORES_NAME)
        shutil.copyfile(sources["cs_stub"], stage / CS_STUB_NAME)
        shutil.copyfile(sources["tree"], stage / TREE_NAME)
        written += [BORES_NAME, CS_STUB_NAME, TREE_NAME]
        rebuilt = stage / "rebuilt-heart.npz"
        digest = build(
            template,
            stage / NODES_NAME,
            rebuilt,
            triangles=stage / TRIANGLES_NAME if TRIANGLES_NAME in written else None,
        )
        if digest != wanted["heart"]:
            raise TemplateError(f"the packed heart rebuilds as {digest}, not {wanted['heart']}")
        files = {
            name: (stage / name, table["files"][name]["role"], table["files"][name]["record"])
            for name in written
        }
        missing = set(table["files"]) - set(written)
        if missing:
            raise TemplateError(f"the pack table names files not written: {sorted(missing)}")
        manifest = ct_inputs.pack(
            files,
            output,
            metadata=cfg["pack_metadata"],
            version=table["version"],
            case=case,
            kind="inputs",
            log=log,
        )
    ct_inputs.verify(output, "inputs", case)
    return manifest


def pack_new(case, config, template, fitted, output, *, log=print):
    """Maintainer step for a new heart: the seed pack that holds only the fitted node positions
    (and the closure rows when the fit re-triangulated any). The heart rebuilt from the pack must
    equal the fit's arrays (with the template's per-cell groups), array for array."""
    cfg = json.loads(Path(config).read_text())
    return _pack_new(case, cfg, template, fitted, output, log)


def fit_mesh_path(fit):
    """``fit`` is a mesh file, a fit folder with ``fit/mesh.npz``, or a folder with ``mesh.npz``."""
    fit = Path(fit)
    for candidate in (fit, fit / "fit" / "mesh.npz", fit / "mesh.npz"):
        if candidate.is_file():
            return candidate
    raise TemplateError(f"no fitted mesh in {fit} (expected fit/mesh.npz)")


def pack_from_fit(case, fit, output, *, template=None, log=print):
    """The seed pack of a new heart from its fit folder, with the default settings
    (``template_defaults``): nothing is written by hand. ``template`` defaults to the unpacked
    case 250 heart of the data root."""
    from cardioforger.core.artifacts import data_root

    mesh = fit_mesh_path(fit)
    cfg, _ = template_defaults.default_set(case)
    cfg["pack_sources"]["inputs"]["files"][NODES_NAME]["record"] += (
        f"; fit mesh sha256 {file_sha256(mesh)}"
    )
    template = Path(template or data_root() / "ct250-mesh" / cfg["template"]["file"])
    return _pack_new(case, cfg, template, mesh, output, log)


def _pack_new(case, cfg, template, fitted, output, log):
    if str(cfg["case"]) != str(case):
        raise TemplateError(f"the configuration is the one of case {cfg['case']}")
    table = cfg["pack_sources"]["inputs"]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=Path(output).parent) as scratch:
        stage = Path(scratch)
        written = extract(template, fitted, stage)
        rebuilt = stage / "rebuilt-heart.npz"
        build(
            template,
            stage / NODES_NAME,
            rebuilt,
            triangles=stage / TRIANGLES_NAME if TRIANGLES_NAME in written else None,
            template_sha256=cfg["template"]["sha256"],
        )
        expected, actual = _load(fitted), _load(rebuilt)
        expected.setdefault("groups", actual["groups"])
        if sorted(expected) != sorted(actual) or any(
            not np.array_equal(expected[key], actual[key]) for key in expected
        ):
            raise TemplateError("the heart rebuilt from the packed positions differs from the fit")
        if set(table["files"]) - set(written) or set(written) - set(table["files"]):
            table = dict(table, files={**table["files"]})
            for name in set(written) - set(table["files"]):
                table["files"][name] = {
                    "role": "surface triangle rows re-triangulated by the fit (rows, triangles)",
                    "record": "the fit mesh",
                }
            for name in set(table["files"]) - set(written):
                del table["files"][name]
        manifest = ct_inputs.pack(
            {
                name: (stage / name, table["files"][name]["role"], table["files"][name]["record"])
                for name in written
            },
            output,
            metadata=cfg["pack_metadata"],
            version=table["version"],
            case=case,
            kind="inputs",
            log=log,
        )
    ct_inputs.verify(output, "inputs", case)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pack_parser = commands.add_parser("pack", help="maintainer: write the seed pack of a case")
    pack_parser.add_argument("--case", required=True)
    pack_parser.add_argument("--config", type=Path, required=True)
    pack_parser.add_argument("--template", type=Path, required=True)
    for name in ("heart", "bores", "cs-stub", "tree"):
        pack_parser.add_argument(f"--accepted-{name}", type=Path, required=True)
    pack_parser.add_argument("--output", type=Path, required=True)
    new_parser = commands.add_parser(
        "pack-new", help="maintainer: the seed pack of a new heart (fitted positions only)"
    )
    new_parser.add_argument("--case", required=True)
    new_parser.add_argument("--config", type=Path, required=True)
    new_parser.add_argument("--template", type=Path, required=True)
    new_parser.add_argument("--fitted", type=Path, required=True)
    new_parser.add_argument("--output", type=Path, required=True)
    fit_parser = commands.add_parser(
        "pack-from-fit",
        help="maintainer: the seed pack of a new heart from its fit folder, default settings",
    )
    fit_parser.add_argument("--case", required=True)
    fit_parser.add_argument("--fit", type=Path, required=True, help="fit folder (fit/mesh.npz)")
    fit_parser.add_argument("--template", type=Path)
    fit_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "pack-from-fit":
        try:
            pack_from_fit(args.case, args.fit, args.output, template=args.template)
        except (TemplateError, ct_inputs.PackError, template_defaults.DefaultsError) as error:
            print(error, file=sys.stderr)
            return 1
        return 0
    if args.command == "pack-new":
        try:
            pack_new(args.case, args.config, args.template, args.fitted, args.output)
        except (TemplateError, ct_inputs.PackError) as error:
            print(error, file=sys.stderr)
            return 1
        return 0
    accepted = {
        "heart": args.accepted_heart,
        "bores": args.accepted_bores,
        "cs_stub": args.accepted_cs_stub,
        "tree": args.accepted_tree,
    }
    try:
        pack(args.case, args.config, args.template, accepted, args.output)
    except (TemplateError, ct_inputs.PackError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
