"""Tests that a failed run holds no result: an error after metrics.json is written leaves neither metrics.json nor DONE.

Both scripts write metrics.json, then the heartbeat "done", the attempts line and DONE. Each of those three later
writes is made to fail in turn; the run must then say "failed" and hold no metrics.json and no DONE of that attempt.

Reads: the helpers of test_train_stopping.py (a tiny training run) and eval_standin.py (a stand-in evaluation module).
Writes or returns: nothing outside pytest's temporary folders.
Used by: pytest, as part of the template's test suite.
"""
from pathlib import Path

import pytest

pytest.importorskip("torch")

import paths  # noqa: E402
import run_eval  # noqa: E402
import runlib  # noqa: E402
from eval_standin import StandIn, plates, settings, trained_model  # noqa: E402
from test_train_stopping import args_for, assert_failed_without_results, folder, improving, start  # noqa: E402

POINTS = ["heartbeat done", "finish line", "DONE"]   # the writes that follow metrics.json, in order


class DriveGone(OSError):
    """Stands for Google Drive going away in the middle of the last writes of a run."""


def fail_at(patch, point):
    """Makes the chosen write after metrics.json raise DriveGone, in either script."""
    if point == "heartbeat done":
        original_beat = runlib.write_heartbeat

        def beat(path, step, epoch, loss, last_checkpoint, status, **kwargs):
            """Writes the heartbeat, except the "done" one."""
            if status == "done":
                raise DriveGone("the heartbeat could not be written")
            return original_beat(path, step, epoch, loss, last_checkpoint, status, **kwargs)
        patch.setattr(runlib, "write_heartbeat", beat)
    elif point == "finish line":
        original_append = runlib.append_jsonl

        def append(path, payload):
            """Appends the line, except the one that says the run finished."""
            if payload.get("event") in ("finish", "stopped"):
                raise DriveGone("the attempts line could not be written")
            return original_append(path, payload)
        patch.setattr(runlib, "append_jsonl", append)
    else:
        original_text = Path.write_text

        def write_text(self, *args, **kwargs):
            """Writes the file, except DONE."""
            if self.name == "DONE":
                raise DriveGone("DONE could not be written")
            return original_text(self, *args, **kwargs)
        patch.setattr(Path, "write_text", write_text)


@pytest.mark.parametrize("point", POINTS)
def test_a_training_run_that_fails_after_metrics_json_keeps_no_result(tmp_path, monkeypatch, point):
    fail_at(monkeypatch, point)
    with pytest.raises(DriveGone):
        start(args_for(tmp_path, "--epochs", "1"), *improving())
    assert_failed_without_results(folder(tmp_path))
    assert runlib.read_jsonl(folder(tmp_path) / "attempts.jsonl")[-1]["event"] == "failed"


@pytest.mark.parametrize("point", POINTS)
def test_an_evaluation_run_that_fails_after_metrics_json_keeps_no_result(tmp_path, monkeypatch, point):
    code = tmp_path / "code"
    (code / "specs").mkdir(parents=True)
    monkeypatch.setattr(paths, "project_root", lambda: code)
    spec = tmp_path / "spec.toml"
    spec.write_text(settings([trained_model(tmp_path / "art")], role="validation", data=[("plates", "validation")],
                             targets=[]), encoding="utf-8")
    args = run_eval.parse_args(["--spec", str(spec), "--exp", "exp-002", "--run-id", "run-001",
                                "--artifact-root", str(tmp_path / "art")])
    fail_at(monkeypatch, point)
    with pytest.raises(DriveGone):
        run_eval.run(args, StandIn({("plates", "validation"): plates()}), say=lambda message: None)
    run = paths.run_dir("exp-002", "run-001", tmp_path / "art")
    assert_failed_without_results(run)
    assert runlib.read_jsonl(run / "attempts.jsonl")[-1]["event"] == "failed"
