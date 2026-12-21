"""Stages fork from the launcher only when that is safe; the metrics text stays the same."""

import json
import os
import signal
import sys
import time

from cardioforger.cli import _metrics_text
from cardioforger.core.stage_process import CLI_MODULE, _await_exit, _can_fork


def test_other_interpreter_or_module_is_a_subprocess(tmp_path):
    assert not _can_fork(["/other/python", "-m", CLI_MODULE, "simulate"], tmp_path)
    assert not _can_fork([sys.executable, "-m", "other.module"], tmp_path)
    assert not _can_fork([sys.executable, "-m", CLI_MODULE, "simulate"], tmp_path)  # other tree


def test_metrics_text_equals_a_full_encoding():
    rows = [{"a": 1, "b": [1.5, {"c": None}]}, {"a": 2, "b": []}]
    report = {"gpu": "x", "steps": rows, "nested": {"steps": []}, "end": 1}
    encoded = []
    assert _metrics_text(report, encoded) == json.dumps(report, indent=2)
    rows.append({"a": 3, "b": ["\n"]})
    assert _metrics_text(report, encoded) == json.dumps(report, indent=2)
    assert len(encoded) == 3
    assert _metrics_text({"steps": []}, []) == json.dumps({"steps": []}, indent=2)


def test_the_wait_for_a_reported_child_ends_when_it_exits():
    pid = os.fork()
    if not pid:
        time.sleep(0.1)
        os._exit(0)
    assert _await_exit(pid, timeout_s=30.0)


def test_the_wait_for_a_reported_child_is_bounded(capsys):
    pid = os.fork()
    if not pid:
        time.sleep(60)
        os._exit(0)
    started = time.monotonic()
    try:
        assert not _await_exit(pid, timeout_s=0.1)
        assert time.monotonic() - started < 10
        assert "still exiting" in capsys.readouterr().err
    finally:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
