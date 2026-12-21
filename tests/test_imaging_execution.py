"""Default allocation advice at normal imaging entry points, including nesting/threads."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from cardioforger.imaging.execution import fast_numpy_allocations


def test_nested_scopes_and_failures_restore_the_existing_numpy_setting():
    original = np._core.multiarray._set_madvise_hugepage(True)
    try:
        with fast_numpy_allocations():
            assert not np._core.multiarray._get_madvise_hugepage()
            with fast_numpy_allocations():
                assert not np._core.multiarray._get_madvise_hugepage()
            assert not np._core.multiarray._get_madvise_hugepage()
        assert np._core.multiarray._get_madvise_hugepage()
        with pytest.raises(RuntimeError, match="input error"), fast_numpy_allocations():
            raise RuntimeError("input error")
        assert np._core.multiarray._get_madvise_hugepage()
    finally:
        np._core.multiarray._set_madvise_hugepage(original)


def test_overlapping_thread_scopes_restore_only_after_both_finish():
    original = np._core.multiarray._set_madvise_hugepage(True)
    entered, exit_worker = Event(), Event()

    def worker():
        with fast_numpy_allocations():
            entered.set()
            assert exit_worker.wait(5)
            assert not np._core.multiarray._get_madvise_hugepage()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with fast_numpy_allocations():
                future = pool.submit(worker)
                assert entered.wait(5)
            assert not np._core.multiarray._get_madvise_hugepage()
            exit_worker.set()
            future.result(timeout=5)
        assert np._core.multiarray._get_madvise_hugepage()
    finally:
        exit_worker.set()
        np._core.multiarray._set_madvise_hugepage(original)


@pytest.mark.parametrize("modality", ["ct", "mr", "us"])
def test_normal_settings_and_runner_calls_apply_policy_after_numpy_import(
    monkeypatch, tmp_path, modality
):
    from cardioforger.imaging import runner, settings

    class Observed(RuntimeError):
        pass

    def observed(*args):
        assert not np._core.multiarray._get_madvise_hugepage()
        raise Observed("observed preparation")

    original = np._core.multiarray._set_madvise_hugepage(True)
    try:
        document = {
            "schema": 1,
            "name": "policy",
            "source": {},
            "roles": "unused",
            "jobs": [{"modality": modality}],
        }
        monkeypatch.setattr(settings, "read_json", lambda path: document)
        monkeypatch.setattr(settings, "_source", observed)
        with pytest.raises(Observed):
            settings.resolve(tmp_path / "request.json")
        assert np._core.multiarray._get_madvise_hugepage()
        monkeypatch.setattr(settings.ResolvedRequest, "verify", observed)
        with pytest.raises(Observed):
            runner.run(settings.ResolvedRequest(document))
        assert np._core.multiarray._get_madvise_hugepage()
    finally:
        np._core.multiarray._set_madvise_hugepage(original)


@pytest.mark.parametrize("entrypoint", ["plan", "prepare"])
def test_direct_us_preparation_scopes_restore_after_input_failure(monkeypatch, entrypoint):
    from types import SimpleNamespace

    from cardioforger.imaging.us import cli, generate_view, protocol

    class Observed(RuntimeError):
        pass

    def observed(*args):
        assert not np._core.multiarray._get_madvise_hugepage()
        raise Observed("input failure")

    monkeypatch.setattr(generate_view, "preset", observed)
    monkeypatch.setattr(protocol, "load_protocol", observed)
    original = np._core.multiarray._set_madvise_hugepage(True)
    try:
        call = generate_view.plan if entrypoint == "plan" else cli.prepare
        with pytest.raises(Observed):
            call(SimpleNamespace(protocol=None))
        assert np._core.multiarray._get_madvise_hugepage()
    finally:
        np._core.multiarray._set_madvise_hugepage(original)
