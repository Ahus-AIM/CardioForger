"""One command for the epicardial fat of a seated heart: heart mesh + seated coronary trees + the
fat config in, fat with gate report and per-stage wall times out. This is the only construction of
the epicardial fat (mesh label 2001).

    python -m cardioforger.components.ct_mesh.fat_chain \
        --heart HEART.npz --trees TREE_DIR --registry vessel-registry.json --out OUTDIR

``TREE_DIR`` holds ``arterial-graph.npz`` and ``venous-graph.npz`` (points, radius, edges);
``--config`` defaults to the shipped ``configs/fat.json``. Stages (each is skipped on a
rerun whose inputs and config are unchanged, its recorded time is kept):

1. ``tubes``: tube surfaces of the two graphs, ending flush on the roots declared by the registry
   record of this heart (``coronary_graph.tube_surface``);
2. ``reflection``: pericardial reflection rings and the tissue beyond them (``reflection``);
3. ``grid``: voxel fat region (``grid``), the guide of where the fat is wanted;
4. ``shell``: the shell fat, one layer of prisms extruded from the exterior faces of the heart
   along smoothed normals, with a smooth outer surface (``shell``); writes ``fat-best.npz``;
5. ``gates``: shell self-intersections, fat gates and cover, seated/floating cover, deliverable
   measures, wall-above-fat, and the report-only coverage and stub-cap report (``fat_gate_report``).

Writes ``OUTDIR/fat-best.npz``, ``OUTDIR/gates/*.json`` and ``OUTDIR/fat-chain.json`` (input and
output sha256, config, per-stage wall seconds, host load, thread settings). CPU only. Run with
``OMP_NUM_THREADS``/``MKL_NUM_THREADS``/``OPENBLAS_NUM_THREADS`` set (the case 250 run used 6).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from .. import coronary_graph as G
from .. import vessel_table as VT
from ..chain_stages import check_inputs, digest
from ..chain_stages import stage as run_stage
from .grid import build_grid
from .reflection import build_reflection, write_reflection

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "fat.json"
TREE_NAMES = ("arterial", "venous")


class FatChainError(RuntimeError):
    """An input does not match the config, or a stage cannot continue."""


def run(heart, trees, registry, config, out, log=print):
    """Build the fat; returns the receipt (also written to ``out``/fat-chain.json)."""
    out = Path(out)
    receipts = out / "stages"
    for d in (out, receipts, out / "trees", out / "reflection", out / "grid", out / "gates"):
        d.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(config).read_text())
    graphs = {n: Path(trees) / f"{n}-graph.npz" for n in TREE_NAMES}
    files = {
        "heart": Path(heart),
        "arterial_graph": graphs["arterial"],
        "venous_graph": graphs["venous"],
        "registry": Path(registry),
    }
    check_inputs(cfg, files, FatChainError)
    shas = {k: file_sha256(v) for k, v in files.items()}
    m = dict(np.load(heart, allow_pickle=True))
    ids = cfg["ids"]
    table = VT.from_params(cfg)  # the vessel table of the case (default: case 250's)
    tdir = out / "trees"
    for n in TREE_NAMES:
        shutil.copyfile(graphs[n], tdir / f"{n}-graph.npz")
    t_start = time.time()
    stages = {}

    # 1. tubes
    def tubes():
        reg = json.loads(Path(registry).read_text())
        rec = [e for e in reg["meshes"] if e["mesh_sha256"] == shas["heart"]]
        if not rec:
            raise FatChainError("the registry has no entry for this heart")
        roots = G.tube_roots_from_record(rec[0])
        info = {"roots": [[r.kind, r.centre_mm.round(2).tolist()] for r in roots]}
        for n in TREE_NAMES:
            z = np.load(graphs[n])
            gr = G.Graph(points=z["points"], radius=z["radius"], edges=z["edges"])
            s = G.tube_surface(gr, cfg["tubes"]["spacing_mm"], roots=roots)
            s.save(str(tdir / f"{n}.vtp"))
            info[n] = int(s.n_cells)
        return info

    key = digest(
        shas["heart"], shas["arterial_graph"], shas["venous_graph"], shas["registry"], cfg["tubes"]
    )
    stages["tubes"] = run_stage(
        receipts, "tubes", key, [tdir / "arterial.vtp", tdir / "venous.vtp"], tubes, log
    )

    # 2. reflection
    refl_json = out / "reflection" / "reflection.json"

    def reflection():
        arrays, vessels, parts = build_reflection(m, cfg["reflection"], log, table)
        write_reflection(refl_json, arrays, vessels, shas["heart"])
        return parts

    key = digest(shas["heart"], cfg["reflection"], table.sha256())
    stages["reflection"] = run_stage(
        receipts, "reflection", key, [refl_json, refl_json.with_suffix(".npz")], reflection, log
    )

    # 3. grid
    grid_base = out / "grid" / "fat"

    def grid():
        rep = build_grid(m, tdir, refl_json, cfg["grid"], ids, grid_base, log)
        return {"fat_ml": rep["fat_ml"], "grid": list(rep["grid"])}

    key = digest(
        stages["tubes"]["key"], stages["reflection"]["key"], shas["heart"], cfg["grid"], ids
    )
    grid_npz = Path(f"{grid_base}-grid.npz")
    stages["grid"] = run_stage(receipts, "grid", key, [grid_npz], grid, log)

    from .shell import run_shell_stage

    return run_shell_stage(
        out=out, receipts=receipts, cfg=cfg, heart=m, shas=shas, stages=stages, tdir=tdir,
        refl_json=refl_json, grid_npz=grid_npz, ids=ids, t_start=t_start, log=log,
    )  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--heart", required=True)
    ap.add_argument(
        "--trees", required=True, help="directory with arterial-graph.npz and venous-graph.npz"
    )
    ap.add_argument("--registry", required=True, help="vessel-registry.json (roots of the tubes)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    receipt = run(a.heart, a.trees, a.registry, a.config, a.out, lambda *s: print(*s, flush=True))
    return 0 if receipt else 1


if __name__ == "__main__":
    raise SystemExit(main())
