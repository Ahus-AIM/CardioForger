"""Shared parts of the one-command chains (``fat_chain``, ``coronary_chain``): file hashes, input
pins from the per-case config, and stages that are skipped on a rerun with unchanged inputs."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from cardioforger.core.hashing import file_sha256


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def check_inputs(config, files, error=ValueError):
    """Raise ``error`` when an input file differs from the sha256 the config pins for it (an
    entry that is null or absent is not pinned)."""
    for name, path in files.items():
        want = config.get("inputs_sha256", {}).get(name)
        if want and file_sha256(path) != want:
            raise error(f"{name} {path} does not match the config sha256 {want}")


def stage(receipts, name, key, outputs, work, log):
    """Run ``work()`` unless ``name`` was completed with the same ``key`` and ``outputs`` exist.
    Returns the stage receipt: ``key``, ``wall_s`` (of the run that made the outputs), load, and
    whatever ``work`` returned (a dict)."""
    path = Path(receipts) / f"{name}.json"
    if path.exists():
        done = json.loads(path.read_text())
        if done.get("key") == key and all(Path(o).exists() for o in outputs):
            log(f"stage {name}: reused ({done['wall_s']:.0f} s when it ran)")
            return done
    t0 = time.time()
    extra = work() or {}
    done = {"key": key, "wall_s": time.time() - t0, "load_1min": os.getloadavg()[0], **extra}
    path.write_text(json.dumps(done, indent=1, default=float))
    log(f"stage {name}: {done['wall_s']:.0f} s (load {done['load_1min']:.1f})")
    return done
