"""Replay setup work that needs no GPU and no answer before stepping, in a forked child.

The source geometry audit, the compressed boundary files and, under the ``park`` policy, the
leaflet-domain screen together take about half a minute of one CPU core. They run the same code
as ever, on the same arrays, while the parent starts stepping. The parent polls the child at
each output interval and stops at the first failure, and a run cannot finish as complete before
the child has passed. The fork happens before the parent starts CUDA; the child never touches
torch or the GPU.
"""

import ctypes
import hashlib
import json
import os
import signal
import sys
import time
import traceback
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

RESULT_NAME = ".replay-setup-worker.json"
POSES_NAME = ".replay-setup-worker-poses.npz"


def _atomic_json(path, value):
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def _sides(sides, output, *, save):
    results = {}
    for name, path, unvalidated, selected in sides:
        report = unvalidated.validation_report()
        final = replace(
            selected,
            provenance={
                **selected.provenance,
                "validation": {k: v for k, v in report.items() if k != "samples"},
            },
        )
        save(output / path, final)
        results[name] = {
            "provenance": final.provenance,
            "content_fingerprint": final.content_fingerprint(),
            "prepared_sha256": hashlib.sha256((output / path).read_bytes()).hexdigest(),
        }
    return results


def _leaflet_domain(output, request, left_triangles, right_triangles):
    """The screen of ``connected_flow_replay`` from poses the parent sampled on the GPU."""
    from cardioforger.flow.leaflet_domain import leaflet_domain_report

    reports = []
    with np.load(output / POSES_NAME, allow_pickle=False) as saved:
        for index, stamp in enumerate(request["stamps"]):
            for name in request["valves"]:
                side = name in ("TV", "PV")
                reports.append(
                    {
                        "time_s": stamp,
                        "valve": name,
                        **leaflet_domain_report(
                            saved[f"right_{index}" if side else f"left_{index}"],
                            right_triangles if side else left_triangles,
                            saved[f"{name}_{index}"],
                            saved[f"{name}_triangles"],
                            fixed_vertex_ids=saved[f"{name}_fixed"],
                            triangle_thickness_m=saved[f"{name}_thickness"],
                        ),
                    }
                )
    (output / POSES_NAME).unlink()
    partial = output / "leaflet-domain-preflight.json.partial"
    partial.write_text(
        json.dumps(
            {
                "every_ms": request["every_ms"],
                "status": "withheld"
                if any(not r["shared_domain_supported"] for r in reports)
                else "centroid-screen-passed",
                "samples": reports,
            },
            indent=2,
        )
        + "\n"
    )
    partial.replace(output / "leaflet-domain-preflight.json")


class ReplaySetupWorker:
    """``sides``: ``(name, file, replay before motion selection, replay used by the solver)``."""

    def __init__(self, output, sides, *, save):
        self.output = Path(output)
        self.pid = None
        self.result = None
        self.started = time.perf_counter()
        read, self._request = os.pipe()
        sys.stdout.flush()
        sys.stderr.flush()
        with warnings.catch_warnings():
            # The child runs only NumPy, hashing and file writes, never another thread's work.
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid:
            os.close(read)
            self.pid = pid
            return
        code = 1
        try:  # Child: no return to the caller, and no atexit or torch teardown on the way out.
            os.close(self._request)
            ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
            started = time.perf_counter()
            value = {"sides": _sides(sides, self.output, save=save)}
            with os.fdopen(read) as stream:
                request = stream.read()
            if request:
                triangles = {name: selected.boundary_triangles for name, _, _, selected in sides}
                _leaflet_domain(
                    self.output, json.loads(request), triangles["left"], triangles.get("right")
                )
            value["wall_s"] = time.perf_counter() - started
            _atomic_json(self.output / RESULT_NAME, value)
            code = 0
        except BaseException:
            _atomic_json(self.output / RESULT_NAME, {"error": traceback.format_exc()})
        finally:
            os._exit(code)

    def leaflet_domain(self, request, arrays):
        """Hand over the screen: ``arrays`` go through a file, ``request`` names what it holds."""
        partial = self.output / (POSES_NAME + ".partial.npz")
        np.savez(partial, **arrays)
        partial.replace(self.output / POSES_NAME)
        self._send(json.dumps(request))

    def _send(self, text):
        if self._request is not None:
            with os.fdopen(self._request, "w") as stream:
                stream.write(text)
            self._request = None

    def _finished(self, status):
        self.pid = None
        path = self.output / RESULT_NAME
        value = json.loads(path.read_text()) if path.is_file() else {}
        if status or "error" in value:
            raise RuntimeError(
                "Replay setup checks failed in the background: "
                + value.get("error", f"worker exit status {status}")
            )
        path.unlink()
        self.result = value

    def poll(self):
        """Raise as soon as the worker has failed; keep its result if it has finished."""
        if self.pid is not None:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self._finished(status)

    def join(self):
        """Wait for the worker: the checks passed, or this raises."""
        self._send("")
        if self.pid is not None:
            _, status = os.waitpid(self.pid, 0)
            self._finished(status)
        return self.result

    def cancel(self):
        if self.pid is not None:
            os.kill(self.pid, signal.SIGTERM)
            os.waitpid(self.pid, 0)
            self.pid = None
