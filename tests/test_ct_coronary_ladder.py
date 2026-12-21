"""The coronary ladder tried ahead in workers: the order of the serial ladder decides everything.

The seeds are tried in threads of this process here (``_backend="thread"``) so that the functions
of the ladder can be replaced; one test uses real worker processes (a worker that cannot start).
"""

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from cardioforger.components.ct_mesh import (
    coronary_graph,
    coronary_ladder,
    coronary_qa,
)
from cardioforger.core.hashing import file_sha256

SEAT_RULES = ("envelope-v1", "wall-aware-v2")


class Rig:
    """Stand-ins for generation, the lift screen, the chain and the QA of one ladder, with a verdict
    per seed (or per seed and seat rule) and a way to hold a seed back until another is judged."""

    def __init__(
        self,
        monkeypatch,
        folder,
        verdicts,
        *,
        hold=None,
        boom=None,
        refuse=(),
        same=(),
        vein=(),
        vein_error=(),
    ):
        self.verdicts, self.hold, self.boom = verdicts, hold or {}, boom or {}
        self.refuse, self.same, self.vein = set(refuse), set(same), set(vein)
        self.vein_error = set(vein_error)
        self.vein_asked = []
        self.judged_order, self.judged_events = [], {}
        self.lock = threading.Lock()
        folder.mkdir(parents=True, exist_ok=True)
        self.out = folder / "out"
        self.atlas = folder / "atlas.json"
        self.atlas.write_text("{}")
        self.config = folder / "cfg.json"
        self.config.write_text(json.dumps({"seat_rule": "envelope-v1"}))
        module = coronary_qa
        # the number of workers must not depend on the cores of the machine that runs the tests
        monkeypatch.setattr("cardioforger.anatomy.fixed_sac.allowed_cores", lambda: 8)
        monkeypatch.setattr(module.atlas_module, "read_mesh", lambda path: {})
        monkeypatch.setattr(coronary_ladder, "prepare_shared_field", self.shared)
        monkeypatch.setattr(module.atlas_module, "generate", self.generate)
        monkeypatch.setattr(module.atlas_module, "_write_generation", self.write)
        monkeypatch.setattr(
            module, "prescreen_lift", lambda *a: {"evaluated": True, "failing_segments": []}
        )
        monkeypatch.setattr(module, "_vein_end_match", self.vein_end_match)
        monkeypatch.setattr(
            module.atlas_module,
            "exit_window_candidates",
            lambda mesh, level: {"left": True, "right": True},
        )
        monkeypatch.setattr(module.coronary_chain, "run", self.chain)
        monkeypatch.setattr(module, "qualify", self.qualify)

    def shared(self, ladder, log):
        (ladder.out / "seat").mkdir(parents=True, exist_ok=True)
        (ladder.out / "seat" / "field.npz").write_text("field")
        return ladder, None

    def vein_end_match(self, tree, bores, cs, config):
        """The venous end match of a tree: the seeds in ``vein`` refuse (the test makes it depend on
        the tree, which the real check does not)."""
        seed = int(Path(tree).parent.name.rsplit("-", 1)[1])
        with self.lock:
            self.vein_asked.append(seed)
        if seed in self.vein_error:
            raise RuntimeError(f"the venous graph of seed {seed} cannot be read")
        if seed in self.vein:
            row = {"index": 2, "kind": "bore", "nearest_mm": 14.8, "limit_mm": 10.0, "ok": False}
            return {"ok": False, "refused": [2], "openings": [row]}
        return {"ok": True, "refused": [], "openings": []}

    def generate(self, mesh, atlas, seed, generator=None, window_relax=0):
        return {"seed": seed, "generator": generator or "atlas-v1", "relax": window_relax}, 0, 0

    def write(self, folder, result, attachment, territory):
        folder.mkdir(parents=True, exist_ok=True)
        relax = 0 if result["seed"] in self.same else result["relax"]  # the nominal tree again
        body = {"variant": {"donor": 100 + result["seed"]}, "generator": result["generator"]}
        (folder / "tree.json").write_text(json.dumps({**body, "relax": relax}))
        (folder / "territories.npz").write_text("territory")

    def chain(self, heart, bores, cs, tree, config, out, log, **kwargs):
        info = json.loads(Path(tree).read_text())
        seed = int(Path(tree).parent.name.rsplit("-", 1)[1])
        rule = None
        if Path(config).name != "cfg.json":  # a rule's own configuration
            rule = json.loads(Path(config).read_text()).get("seat_rule")
        gate = self.hold.get(seed)
        if gate is not None and rule in (None, "envelope-v1"):
            assert gate.wait(10), f"seed {seed} was never released"
            time.sleep(0.3)  # the seed that released it has handed in its result by now
        log(f"chain {seed} {rule}")
        if seed in self.boom:
            raise self.boom[seed]
        if seed in self.refuse:
            raise RuntimeError(f"refused {seed}")
        out = Path(out)
        for name in ("trees", "seat", "stages", "raw"):
            (out / name).mkdir(parents=True, exist_ok=True)
        if not (
            out / "seat" / "field.npz"
        ).exists():  # the first chain of the serial ladder makes it
            (out / "seat" / "field.npz").write_text("field")
        (out / "trees" / "venous-graph.npz").write_text(f"{info['generator']} {seed} {rule}")
        (out / "trees" / "evaluation.json").write_text(
            json.dumps({"file": str(out / "trees" / "venous-graph.npz"), "seed": seed}, indent=1)
        )
        (out / "seat" / "seatcheck.json").write_text(json.dumps({"seat": str(out / "seat")}))
        (out / "stages" / "seat.json").write_text(json.dumps({"key": f"{seed}-{rule}"}))
        if rule == "wall-aware-v2":  # a file only this rule makes: stale in the serial layout
            (out / "raw" / "arterial-trim.json").write_text(json.dumps({"seed": seed}))
        (out / "coronary-chain.json").write_text(json.dumps({"last": f"{seed}-{rule}"}))

    def qualify(self, out, heart, bores, cs):
        generator, seed, rule = Path(out, "trees", "venous-graph.npz").read_text().split()
        seed = int(seed)
        verdict = self.verdicts.get(
            (seed, rule), self.verdicts.get((generator, seed), self.verdicts.get(seed, False))
        )
        with self.lock:
            self.judged_order.append(seed)
        if verdict == "withheld":
            record = {"pass": True, "sinus_connected": False, "criteria": {}}
        else:
            record = {
                "pass": bool(verdict),
                "sinus_connected": True,
                "criteria": {"cycles": {"pass": bool(verdict)}},
                "file": str(Path(out) / "trees" / "evaluation.json"),
            }
        if seed in self.judged_events:
            self.judged_events[seed].set()
        return record

    def select(self, workers, seeds, **options):
        options.setdefault("log", lambda *_: None)
        options.setdefault("generator", "sinus-roots-v2")
        return coronary_qa.select(
            "h", "b", "c", self.atlas, file_sha256(self.atlas), self.config, self.out,
            seeds=seeds, workers=workers, _backend="thread", **options,
        )  # fmt: skip


def _selection(rig):
    return json.loads((rig.out / "coronary-selection.json").read_text())


def _layout(rig):
    """Every file the stage leaves in ``out`` with its bytes, the folder of the run written as
    ``ROOT``, the selection record apart."""
    root = str(rig.out.parent).encode()
    return {
        str(p.relative_to(rig.out)): p.read_bytes().replace(root, b"ROOT")
        for p in sorted(rig.out.rglob("*"))
        if p.is_file() and not p.is_symlink() and p.name != "coronary-selection.json"
    }


def _record(rig):
    """The selection record without what differs by design: ``parallel`` and the seconds."""
    text = json.dumps(_selection(rig), sort_keys=True).replace(str(rig.out.parent), "ROOT")

    def drop(row):
        return {k: v for k, v in row.items() if k not in ("wall_s", "parallel")}

    return json.loads(text, object_hook=drop)


def _clean(value, rig):
    text = json.dumps(value, sort_keys=True, default=str).replace(str(rig.out.parent), "ROOT")
    return json.loads(text, object_hook=lambda row: {k: v for k, v in row.items() if k != "wall_s"})


def _twice(monkeypatch, tmp_path, verdicts, seeds, workers=3, **options):
    """The ladder serially and with ``workers`` from the same inputs, each in its own folder:
    ``[(rig, selection or exception), ...]``."""
    results, rig_options = [], options.pop("rig", {})
    for name, count in (("serial", 1), ("parallel", workers)):
        rig = Rig(monkeypatch, tmp_path / name, verdicts, **rig_options)
        try:
            outcome = rig.select(count, seeds, **options)
        except Exception as error:  # the error is what is compared
            outcome = error
        results.append((rig, outcome))
    return results


def _assert_same_as_serial(results):
    (serial, outcome_s), (parallel, outcome_p) = results
    assert type(outcome_s) is type(outcome_p)
    if isinstance(outcome_s, Exception):
        return outcome_s, outcome_p
    assert _record(serial) == _record(parallel)
    assert _layout(serial) == _layout(parallel)
    assert not (parallel.out / coronary_ladder.SCRATCH).exists()
    return outcome_s, outcome_p


def test_a_later_seed_finishing_first_never_wins(tmp_path, monkeypatch):
    rig = Rig(monkeypatch, tmp_path / "run", {1: True, 2: True, 3: True})
    release = threading.Event()  # seed 1 is held back until seed 2 has been judged
    rig.hold = {1: release}
    rig.judged_events = {2: release}
    selection = rig.select(2, (1, 2, 3))
    assert rig.judged_order.index(2) < rig.judged_order.index(1)  # seed 2 finished first ...
    assert selection["chosen_seed"] == 1  # ... and still lost
    assert [o["seed"] for o in selection["outcomes"]] == [1]
    assert not (rig.out / "seeds" / "seed-2").exists()  # nothing of the discarded seed is left
    speculative = {row["name"]: row for row in selection["parallel"]["speculative"]}
    assert set(speculative) == {"seed-2"}
    assert 3 not in rig.judged_order
    assert speculative["seed-2"]["state"] == "finished"
    assert "seed-1" not in speculative


def test_a_venous_end_match_refusal_ends_the_ladder_as_in_the_serial_ladder(tmp_path, monkeypatch):
    results = _twice(monkeypatch, tmp_path, {2: True}, (1, 2, 3), rig={"vein": (1, 2, 3)})
    (serial, error_s), (parallel, error_p) = results
    assert isinstance(error_p, coronary_qa.CoronaryQaError) and str(error_p) == str(error_s)
    assert "nearest vein end 14.8 mm" in str(error_p)
    assert _record(serial) == _record(parallel)
    record = _selection(parallel)
    assert record["vein_end_match"]["refused"] == [2] and len(record["outcomes"]) == 1
    assert record["outcomes"][0]["chain"] == "not run"
    assert not (parallel.out / coronary_ladder.SCRATCH).exists()


def test_a_refusal_made_on_a_later_tree_does_not_end_a_ladder_an_earlier_tree_passed(
    tmp_path, monkeypatch
):
    # seed 2 alone would refuse, but the first tree (seed 1) decided: the venous match is no longer
    # asked; the worker that asked on its own tree is overruled and the seed tried again
    results = _twice(monkeypatch, tmp_path, {1: False, 2: True}, (1, 2, 3), rig={"vein": (2,)})
    serial, parallel = _assert_same_as_serial(results)
    assert serial["chosen_seed"] == parallel["chosen_seed"] == 2
    assert results[0][0].vein_asked == [1]
    assert "vein_end_match" in parallel and parallel["vein_end_match"]["ok"]
    assert _selection(results[1][0])["parallel"]["tried_again"] == ["seed-2"]


def test_a_venous_end_match_that_could_not_be_evaluated_is_unknown_and_asked_again(
    tmp_path, monkeypatch
):
    results = _twice(
        monkeypatch, tmp_path, {1: False, 2: True}, (1, 2, 3), rig={"vein_error": (1,)}
    )
    serial, parallel = _assert_same_as_serial(results)
    assert serial["chosen_seed"] == parallel["chosen_seed"] == 2
    assert results[0][0].vein_asked == [1, 2]  # the unknown match of the first tree decided nothing
    assert parallel["vein_end_match"]["ok"] is True


def test_a_venous_end_match_that_is_never_evaluated_reads_unknown_in_the_record(
    tmp_path, monkeypatch
):
    results = _twice(monkeypatch, tmp_path, {1: True}, (1, 2), rig={"vein_error": (1, 2)})
    serial, parallel = _assert_same_as_serial(results)
    assert serial["chosen_seed"] == 1
    for selection in (serial, parallel):
        match = selection["vein_end_match"]
        assert match["evaluated"] is False and match["ok"] is None  # neither passed nor refused
        assert "cannot be read" in match["why"]


def test_the_generators_of_a_seed_are_tried_in_order_inside_the_seed(tmp_path, monkeypatch):
    v3, v2 = "sinus-roots-v3", "sinus-roots-v2"
    verdicts = {(v3, 1): False, (v2, 1): False, (v3, 2): False, (v2, 2): True, 3: True}
    results = _twice(
        monkeypatch, tmp_path, verdicts, (1, 2, 3), generators=[v3, v2], rig={"same": ()}
    )  # fmt: skip
    _, parallel = _assert_same_as_serial(results)
    assert parallel["chosen_seed"] == 2 and parallel["chosen_generator"] == v2
    assert [(o["generator"], o["seed"]) for o in parallel["outcomes"]] == [
        (v3, 1), (v2, 1), (v3, 2), (v2, 2),
    ]  # fmt: skip
    assert (results[1][0].out / "seeds" / "v2-seed-2" / "delivered").is_dir()
    assert not (results[1][0].out / "seeds" / "seed-3").exists()


def test_a_failing_earlier_seed_does_not_hide_a_passing_later_one(tmp_path, monkeypatch):
    results = _twice(monkeypatch, tmp_path, {1: False, 2: True, 3: True}, (1, 2, 3))
    serial, parallel = _assert_same_as_serial(results)
    assert serial["chosen_seed"] == parallel["chosen_seed"] == 2
    assert [o["seed"] for o in parallel["outcomes"]] == [1, 2]
    assert "parallel" not in serial and parallel["parallel"]["workers"] == 3
    assert all(
        row["name"] not in ("seed-1", "seed-2") for row in parallel["parallel"]["speculative"]
    )


def test_the_chosen_files_and_every_earlier_file_are_the_serial_ones_with_seat_rules(
    tmp_path, monkeypatch
):
    verdicts = {(1, "envelope-v1"): False, (1, "wall-aware-v2"): False}
    verdicts |= {(2, "envelope-v1"): False, (2, "wall-aware-v2"): False, 3: True, 4: True}
    results = _twice(monkeypatch, tmp_path, verdicts, (1, 2, 3, 4), seat_rules=SEAT_RULES)
    _, parallel = _assert_same_as_serial(results)
    assert parallel["chosen_seed"] == 3 and parallel["chosen_seat_rule"] == "envelope-v1"
    assert [(o["seed"], o.get("seat_rule")) for o in parallel["outcomes"]] == [
        (1, "envelope-v1"), (1, "wall-aware-v2"), (2, "envelope-v1"), (2, "wall-aware-v2"),
        (3, "envelope-v1"),
    ]  # fmt: skip
    # the file of an earlier seat rule that the winner's rule does not rewrite is there as well
    layout = _layout(results[1][0])
    assert json.loads(layout["raw/arterial-trim.json"])["seed"] == 2
    assert json.loads(layout["trees/evaluation.json"])["file"] == "ROOT/out/trees/venous-graph.npz"
    assert b"ROOT/out/trees" in layout["seeds/seed-3/delivered/evaluation.json"]


def test_a_chain_refusal_in_a_worker_is_recorded_as_the_serial_ladder_records_it(
    tmp_path, monkeypatch
):
    results = _twice(
        monkeypatch, tmp_path, {1: False, 3: True}, (1, 2, 3), rig={"refuse": (2,)}
    )  # fmt: skip
    _serial, parallel = _assert_same_as_serial(results)
    refused = next(o for o in parallel["outcomes"] if o["seed"] == 2)
    assert refused["chain"] == "refused" and refused["refused"] == "RuntimeError: refused 2"
    assert parallel["chosen_seed"] == 3


def test_an_exception_the_ladder_does_not_catch_is_raised_when_the_ladder_reaches_it(
    tmp_path, monkeypatch
):
    boom = {2: KeyError("surprise")}
    results = _twice(monkeypatch, tmp_path, {1: False, 3: True}, (1, 2, 3), rig={"boom": boom})
    (_serial, error_s), (parallel, error_p) = results
    assert isinstance(error_s, KeyError) and isinstance(error_p, KeyError)
    assert error_p.args == error_s.args == ("surprise",)
    assert "in the ladder worker for seed-2" in str(error_p.__cause__)
    assert not (parallel.out / coronary_ladder.SCRATCH).exists()
    # the same seed behind a winner is never reached: nothing is raised
    winner = _twice(monkeypatch, tmp_path / "again", {1: True}, (1, 2, 3), rig={"boom": boom})
    _assert_same_as_serial(winner)
    assert winner[1][1]["chosen_seed"] == 1


def test_a_tree_equal_to_a_judged_one_is_not_judged_again_and_leaves_no_files(
    tmp_path, monkeypatch
):
    # relax 1 of seed 2 is the nominal tree again (the rig writes it with relax 0)
    results = _twice(
        monkeypatch, tmp_path, {1: False, 2: False, 3: True}, (1, 2), workers=4, relax=(1, 2),
        fallback={"generator": "atlas-v1", "seeds": [3]}, rig={"same": (2,)},
    )  # fmt: skip
    _serial, parallel = _assert_same_as_serial(results)
    repeats = [o for o in parallel["outcomes"] if o.get("relax") and o["seed"] == 2]
    assert repeats and all("same_tree_as_outcome" in o for o in repeats)
    assert parallel["chosen_generator"] == "atlas-v1" and parallel["chosen_seed"] == 3
    assert not (results[1][0].out / "seeds" / "relax1-seed-2" / "delivered").exists()


def test_an_unconnected_pass_is_the_serial_choice_when_no_seed_connects(tmp_path, monkeypatch):
    results = _twice(monkeypatch, tmp_path, {1: False, 2: "withheld", 3: False}, (1, 2, 3))
    serial, _parallel = _assert_same_as_serial(results)
    assert serial["chosen_seed"] == 2
    results = _twice(
        monkeypatch, tmp_path / "second", {1: "withheld", 2: True, 3: True}, (1, 2, 3)
    )  # fmt: skip
    serial, _parallel = _assert_same_as_serial(results)
    assert serial["chosen_seed"] == 2  # a connected pass beats the earlier unconnected one


def test_no_seed_passing_is_the_serial_error_with_every_outcome(tmp_path, monkeypatch):
    results = _twice(monkeypatch, tmp_path, {}, (1, 2, 3, 4))
    (serial, error_s), (parallel, error_p) = results
    assert isinstance(error_p, coronary_qa.CoronaryQaError)
    assert str(error_p) == str(error_s)
    assert _clean(error_p.numbers, parallel) == _clean(error_s.numbers, serial)
    assert _record(serial) == _record(parallel) and _layout(serial) == _layout(parallel)


def test_one_worker_is_the_serial_path_and_the_count_is_bounded(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the serial ladder must not start workers")

    monkeypatch.setattr(coronary_ladder, "run_parallel", refuse)
    rig = Rig(monkeypatch, tmp_path / "serial", {1: False, 2: True})
    assert rig.select(1, (1, 2))["chosen_seed"] == 2
    assert "parallel" not in _selection(rig) and not (rig.out / coronary_ladder.SCRATCH).exists()
    assert coronary_qa.ladder_workers(None, 5) == coronary_qa.ladder_workers(1, 5) == 1
    monkeypatch.setattr(
        "cardioforger.anatomy.fixed_sac.allowed_cores", lambda: 2
    )  # the quota of the job
    assert coronary_qa.ladder_workers(3, 5) == 2 and coronary_qa.ladder_workers(8, 5) == 2
    assert coronary_qa.ladder_workers(3, 1) == 1  # one seed has nothing to try ahead


def test_a_field_that_cannot_be_prepared_ahead_leaves_the_serial_ladder(tmp_path, monkeypatch):
    rig = Rig(monkeypatch, tmp_path / "run", {1: False, 2: True})
    monkeypatch.setattr(coronary_ladder, "prepare_shared_field", lambda ladder, log: (None, "bad"))
    selection = rig.select(3, (1, 2))
    assert selection["chosen_seed"] == 2 and "parallel" not in selection


def test_the_shared_field_holds_the_values_of_the_saved_one(tmp_path):
    rng = np.random.default_rng(0)
    field = coronary_graph.SolidField.__new__(coronary_graph.SolidField)
    field.lo, field.h = np.array([1.0, 2.0, 3.0]), 0.3
    field.sd = rng.normal(size=(6, 7, 8)).astype(np.float32)
    saved = tmp_path / "field.npz"
    coronary_graph.save_field(saved, field)
    shared = coronary_graph.write_shared_field(saved, tmp_path / "shared")
    plain = coronary_graph.load_field(saved)
    mapped = coronary_graph.load_field(saved, shared=shared)
    assert isinstance(mapped.sd, np.memmap) and not mapped.sd.flags.writeable
    assert np.array_equal(plain.sd, mapped.sd) and np.array_equal(plain.grad, mapped.grad)
    assert np.array_equal(plain.lo, mapped.lo) and plain.h == mapped.h
    points = rng.uniform(1.0, 2.0, size=(20, 3)) + np.array([0.0, 1.0, 2.0])
    assert np.array_equal(plain(points), mapped(points))
    assert np.array_equal(plain.gradient(points), mapped.gradient(points))
    assert not hasattr(coronary_graph.load_field(saved, with_gradient=False, shared=shared), "grad")
    time.sleep(0.05)
    coronary_graph.save_field(saved, field)  # the saved file is replaced: the copy is stale
    with pytest.raises(ValueError, match="another file"):
        coronary_graph.load_field(saved, shared=shared)


def test_a_worker_that_cannot_start_is_a_named_error_not_an_outcome(tmp_path, monkeypatch):
    atlas = tmp_path / "atlas.json"
    atlas.write_text("{}")
    heart = tmp_path / "heart.npz"
    np.savez(
        heart, nodes=np.zeros((1, 3)), cells=np.zeros((1, 4), int), labels=np.zeros(1, int),
        triangles=np.zeros((1, 3), int), surface_ids=np.zeros(1, int),
    )  # fmt: skip
    config = tmp_path / "cfg.json"
    config.write_text("{}")

    def lose_the_atlas(ladder, log):  # after the caller read it: the spawned workers cannot
        atlas.unlink()
        return ladder, None

    monkeypatch.setattr(coronary_ladder, "prepare_shared_field", lose_the_atlas)
    with pytest.raises(coronary_ladder.CoronaryLadderError, match="could not start"):
        coronary_qa.select(
            heart, "b", "c", atlas, file_sha256(atlas), config, tmp_path / "out",
            seeds=(1, 2), generator="sinus-roots-v2", workers=2, log=lambda *_: None,
        )  # fmt: skip
    assert not (tmp_path / "out" / coronary_ladder.SCRATCH).exists()


def test_thread_limits_split_cores_and_preserve_smaller_requests(monkeypatch):
    from cardioforger.components.ct_mesh import coronary_ladder as ladder

    monkeypatch.setenv("OMP_NUM_THREADS", "4,2")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    settings = ladder.thread_settings(8, 3)
    assert settings == {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2"}


@pytest.mark.parametrize("second", [False, "withheld"])
def test_idle_worker_keeps_trying_after_a_failure_or_unconnected_pass(
    monkeypatch, tmp_path, second
):
    rig = Rig(monkeypatch, tmp_path / "run", {1: False, 2: second, 3: True, 4: True})
    release = threading.Event()
    rig.hold = {1: release}
    rig.judged_events = {3: release}
    selection = rig.select(2, (1, 2, 3, 4))
    assert rig.judged_order == [2, 3, 1]
    assert selection["chosen_seed"] == 3
    assert [o["seed"] for o in selection["outcomes"]] == [1, 2, 3]
