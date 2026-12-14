"""Tests for how train.py ends a run by its written rules.

They cover the six settings checked at the start, the reason saved in metrics.json, the one model file kept at the
end (best.pt or final.pt, weights only), a failed run, and resumes that end where an uninterrupted run ends.
"""
import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

import callbacks  # noqa: E402
import models  # noqa: E402
import paths  # noqa: E402
import runlib  # noqa: E402
import runresult  # noqa: E402
import train  # noqa: E402
import trainer  # noqa: E402
from synthetic import NoisyDataset, make_dataset, split_rows  # noqa: E402
from train_settings import settings_file  # noqa: E402
from torch.utils.data import TensorDataset  # noqa: E402


class LostMachine(BaseException):
    """Stands for a Colab machine that disappears: nothing after the point where it is raised runs."""


def quiet(message):
    """Swallows the log lines so test output stays clean."""


def args_for(tmp_path, *extra, run_id="run-001"):
    """Returns the arguments of a run of at most three epochs of four steps, with a checkpoint every fifth step."""
    return train.parse_args(["--spec", settings_file(tmp_path), "--artifact-root", str(tmp_path), "--exp", "exp-001",
                             "--run-id", run_id, "--model", "mlp", "--epochs", "3", "--batch-size", "16",
                             "--checkpoint-every", "5", "--seed", "0", *extra])


def start(args, train_set, val_set, say=quiet):
    """Runs train.run on a training and a validation set and returns its metrics."""
    return train.run(args, train_set, val_set, say, rows=split_rows(train_set, val_set))


def folder(tmp_path, run_id="run-001"):
    """Returns the run folder of `run_id` in experiment exp-001."""
    return paths.run_dir("exp-001", run_id, tmp_path)


def improving():
    """Returns (training set, validation set) whose validation loss falls as the model learns."""
    data = make_dataset(64)
    return data, data


def rising():
    """Returns (training set, validation set) with swapped validation labels: the validation loss rises as the model
    learns, so the first measurement stays the best."""
    images, labels = make_dataset(64).tensors
    return TensorDataset(images, labels), TensorDataset(images, 1 - labels)


def weights(path, key=None):
    """Returns what a saved file holds, or the entry `key` of it."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return saved[key] if key else saved


def same(a, b):
    """True when two state dicts hold the same names and equal tensors."""
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


def sha256(path):
    """Returns the SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def events(tmp_path, run_id="run-001"):
    """Returns the events of the run's attempts.jsonl in order."""
    return [line["event"] for line in runlib.read_jsonl(folder(tmp_path, run_id) / "attempts.jsonl")]


def assert_failed_without_results(run):
    """The run folder says "failed" and claims no result."""
    assert runlib.read_heartbeat(run / "heartbeat.json")["status"] == "failed"
    assert not any((run / name).exists() for name in ("metrics.json", "DONE"))


# --- The settings, checked at the start ---


def test_an_unknown_watch_is_refused_before_anything_is_written_and_the_known_ones_are_listed(tmp_path):
    with pytest.raises(SystemExit) as refused:
        start(args_for(tmp_path, "--watch", "val_f1"), *improving())
    assert "val_f1" in str(refused.value) and "val_acc, val_loss" in str(refused.value)
    assert not folder(tmp_path).exists()


@pytest.mark.parametrize("line, name", [('final_model = "middle"', "final_model"), ("val_every = 0", "val_every"),
                                        ("wait = -1", "wait"), ("wait = 1.5", "wait"), ("min_change = -0.1", "min_change"),
                                        ("epochs = 0", "epochs")])
def test_a_rule_setting_out_of_range_is_refused_before_anything_is_written(tmp_path, line, name):
    spec = tmp_path / "spec.toml"
    spec.write_text(f"[train]\n{line}\n")
    args = train.parse_args(["--spec", str(spec), "--artifact-root", str(tmp_path), "--model", "mlp"])
    with pytest.raises(SystemExit, match=name):
        start(args, *improving())
    assert not folder(tmp_path).exists()


# --- The reason a run ends ---


@pytest.mark.parametrize("sets, extra, reason, epochs", [
    (improving, (), "maximum epochs", 3),
    (rising, ("--wait", "2", "--epochs", "10"), "no improvement", 3),
    (improving, ("--max-steps", "5"), "step limit", 1),
    (rising, ("--wait", "2"), "maximum epochs", 3),               # the maximum and the wait are reached at the same epoch
    (rising, ("--wait", "0", "--epochs", "4"), "maximum epochs", 4),  # a wait of 0 turns the rule off
], ids=["maximum", "wait", "step limit", "both at once", "wait off"])
def test_each_way_a_run_ends_saves_its_reason(tmp_path, sets, extra, reason, epochs):
    metrics = start(args_for(tmp_path, *extra), *sets())
    assert (metrics["reason"], metrics["epochs_completed"]) == (reason, epochs)
    assert "stopped_early" not in metrics
    assert json.loads((folder(tmp_path) / "metrics.json").read_text())["reason"] == reason


def test_a_target_in_the_settings_file_never_ends_the_run(tmp_path):
    spec = settings_file(tmp_path, "epochs = 3", extra='\n[stopping]\ntarget = "val_acc >= 0.5"\nask_if = "never"\n',
                         name="spec.toml")
    metrics = start(args_for(tmp_path, "--spec", spec), *improving())
    assert (metrics["reason"], metrics["epochs_completed"]) == ("maximum epochs", 3)


def test_an_epoch_without_validation_is_logged_with_its_training_loss_only(tmp_path):
    lines = []
    start(args_for(tmp_path, "--val-every", "2"), *improving(), say=lines.append)
    history = runlib.read_jsonl(folder(tmp_path) / "metrics_history.jsonl")
    assert sorted(history[0]) == ["epoch", "step", "time", "train_loss"]
    assert [row["epoch"] for row in history if "val_loss" in row] == [2, 3]  # the last epoch is always measured
    first = next(line for line in lines if line.startswith("epoch 1 done"))
    assert "train_loss" in first and "val_loss" not in first


# --- The one model kept at the end ---


def test_the_best_epoch_is_kept_as_best_pt_with_its_weights_only(tmp_path):
    metrics = start(args_for(tmp_path, "--wait", "0"), *rising())
    run = folder(tmp_path)
    assert metrics["model"] == {"file": "best.pt", "sha256": sha256(run / "best.pt"), "epoch": 1}
    assert not (run / "final.pt").exists()
    # The end of epoch 1 is step 4; equal names mean the file holds the model's weights and nothing else
    assert same(weights(run / "best.pt"), weights(runlib.checkpoint_path(run / "checkpoints", 4), "model"))


@pytest.mark.parametrize("max_steps, epochs", [(5, 1), (2, 0)])
def test_trial_before_first_measurement_saves_final_pt(tmp_path, max_steps, epochs):
    data = make_dataset(64)
    metrics = start(args_for(tmp_path, "--val-every", "3", "--max-steps", str(max_steps)), data, data)
    run = folder(tmp_path)
    assert metrics["reason"] == "step limit" and not (run / "best.pt").exists()
    assert metrics["model"] == {"file": "final.pt", "sha256": sha256(run / "final.pt"), "epoch": epochs}
    train.set_seeds(0)
    model = models.build_model("mlp")
    trainer.fit(model, torch.optim.Adam(model.parameters(), lr=1e-3), data, data, 3, 16, "cpu", seed=0,
                max_steps=max_steps, eval_train=False, val_every=3)
    assert same(weights(run / "final.pt"), model.state_dict())


def test_final_model_last_writes_final_pt_from_last_epoch(tmp_path):
    metrics = start(args_for(tmp_path, "--wait", "0", "--final-model", "last"), *rising())
    run, checkpoints = folder(tmp_path), folder(tmp_path) / "checkpoints"
    end = weights(runlib.latest_checkpoint(checkpoints))
    assert (end["epoch"], end["stop"]["best_epoch"]) == (3, 1)  # an earlier epoch was better
    assert metrics["model"] == {"file": "final.pt", "sha256": sha256(run / "final.pt"), "epoch": 3}
    assert not (run / "best.pt").exists()
    assert same(weights(run / "final.pt"), end["model"])
    assert not same(weights(run / "final.pt"), weights(runlib.checkpoint_path(checkpoints, 4), "model"))


# --- Resumes ---


def stop_after(patch, write):
    """Makes the chosen write at the end of epoch 1 the last thing the machine does."""
    if write == "history line":
        original_append = runlib.append_jsonl

        def lost(path, payload):
            """Appends the line, then stops the machine after the history line of epoch 1."""
            original_append(path, payload)
            if Path(path).name == "metrics_history.jsonl" and payload.get("epoch") == 1:
                raise LostMachine
        patch.setattr(runlib, "append_jsonl", lost)
    elif write == "epoch file":
        original_write = runlib.write_epoch_file

        def lost(run_dir, epoch, attempt, payload):
            """Writes the epoch file, then stops the machine after the file of epoch 1."""
            written = original_write(run_dir, epoch, attempt, payload)
            if epoch == 1:
                raise LostMachine
            return written
        patch.setattr(runlib, "write_epoch_file", lost)
    elif write == "checkpoint before clean-up":
        def lost(*args, **kwargs):
            """Stops the machine at the first clean-up of old checkpoints."""
            raise LostMachine
        patch.setattr(runlib, "prune_checkpoints", lost)  # the first clean-up follows the checkpoint at the end of epoch 1
    else:
        original_end = callbacks.CheckpointCallback.on_epoch_end

        def lost(self, state, metrics, model, optimizer):
            """Ends the epoch as the checkpoint callback does, then stops the machine after epoch 1."""
            original_end(self, state, metrics, model, optimizer)
            if state.epoch == 1:
                raise LostMachine
        patch.setattr(callbacks.CheckpointCallback, "on_epoch_end", lost)


@pytest.mark.parametrize("write", ["history line", "epoch file", "checkpoint before clean-up", "checkpoint after clean-up"])
def test_stop_after_each_write_at_epoch_end_resumes_correctly(tmp_path, write):
    reference = start(args_for(tmp_path, "--wait", "0"), *rising())
    with pytest.MonkeyPatch.context() as patch:
        stop_after(patch, write)
        with pytest.raises(LostMachine):
            start(args_for(tmp_path, "--wait", "0", run_id="run-002"), *rising())
    run = folder(tmp_path, "run-002")
    if write in ("history line", "epoch file"):
        assert not runlib.checkpoint_path(run / "checkpoints", 4).exists()  # an epoch's numbers come before its checkpoint
    metrics = start(args_for(tmp_path, "--wait", "0", run_id="run-002"), *rising())
    assert {row["epoch"] for row in runlib.read_jsonl(run / "metrics_history.jsonl")} == {1, 2, 3}
    assert {int(path.name[6:10]) for path in (run / "epochs").iterdir()} == {1, 2, 3}
    assert metrics["model"]["epoch"] == reference["model"]["epoch"] == 1
    assert same(weights(run / "best.pt"), weights(folder(tmp_path) / "best.pt"))


@pytest.mark.parametrize("augment", [False, True], ids=["plain", "random image changes"])
def test_stopped_during_wait_resumes_to_same_end(tmp_path, augment):
    def sets():
        """The rising sets, with fresh random noise on each training image when augment is on."""
        train_set, val_set = rising()
        return (NoisyDataset(train_set) if augment else train_set), val_set

    extra = ("--wait", "2", "--epochs", "10", "--checkpoint-every", "3")
    whole = start(args_for(tmp_path, *extra), *sets())
    # Step 10 lies in epoch 3, after the best measurement at epoch 1; the newest checkpoint is step 9, mid-epoch
    assert start(args_for(tmp_path, *extra, "--max-steps", "10", run_id="run-002"), *sets())["reason"] == "step limit"
    resumed = start(args_for(tmp_path, *extra, run_id="run-002"), *sets())
    assert resumed["reason"] == whole["reason"] == "no improvement"
    assert (resumed["epochs_completed"], resumed["steps"]) == (whole["epochs_completed"], whole["steps"])
    assert resumed["model"]["epoch"] == whole["model"]["epoch"]
    assert same(weights(folder(tmp_path, "run-002") / "best.pt"), weights(folder(tmp_path) / "best.pt"))
    ends = [weights(runlib.latest_checkpoint(folder(tmp_path, run) / "checkpoints"), "model") for run in ("run-001", "run-002")]
    assert same(*ends)


def snapshot(run):
    """Returns {path below the run folder: SHA-256} of every file in it, to show that a refused start changed nothing."""
    return {path.relative_to(run).as_posix(): sha256(path) for path in sorted(run.rglob("*")) if path.is_file()}


def test_resume_without_best_checkpoint_is_refused_before_it_trains_or_writes(tmp_path):
    original_step = callbacks.HeartbeatCallback.on_step

    def lost_at_step_7(self, state, loss, model, optimizer):
        """Takes the step, then the machine disappears at step 7, in epoch 2."""
        original_step(self, state, loss, model, optimizer)
        if state.step == 7:
            raise LostMachine
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(callbacks.HeartbeatCallback, "on_step", lost_at_step_7)
        with pytest.raises(LostMachine):
            start(args_for(tmp_path, "--wait", "0"), *rising())
    run = folder(tmp_path)
    best = runlib.checkpoint_path(run / "checkpoints", 4)   # the checkpoint of the best epoch, epoch 1
    best.unlink()
    before = snapshot(run)
    with pytest.raises(SystemExit, match=f"{best.name}.*best epoch 1"):
        start(args_for(tmp_path, "--wait", "0"), *rising())
    assert snapshot(run) == before                          # no epoch trained, no resume line, no status changed
    assert events(tmp_path) == ["start", "failed"]


def test_restarting_a_finished_run_without_its_best_checkpoint_keeps_its_results(tmp_path):
    start(args_for(tmp_path, "--wait", "0"), *rising())
    run = folder(tmp_path)
    best = runlib.checkpoint_path(run / "checkpoints", 4)   # the checkpoint of the best epoch, kept to the end
    best.unlink()
    before = snapshot(run)
    with pytest.raises(SystemExit, match=best.name):
        start(args_for(tmp_path, "--wait", "0"), *rising())
    assert snapshot(run) == before
    assert {"DONE", "metrics.json", "best.pt"} <= set(before)


def test_failed_while_writing_results_trains_nothing_when_started_again(tmp_path):
    def drive_gone(path, state_dict):
        """Stands in for Google Drive going away while the kept model is written."""
        raise OSError("Google Drive went away")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runresult, "write_weights", drive_gone)
        with pytest.raises(OSError):
            start(args_for(tmp_path), *improving())
    run = folder(tmp_path)
    assert_failed_without_results(run)
    history = (run / "metrics_history.jsonl").read_text()
    metrics = start(args_for(tmp_path), *improving())
    assert (run / "metrics_history.jsonl").read_text() == history
    assert sorted(path.name for path in (run / "epochs").iterdir()) == [f"epoch-000{e}.attempt-01.json" for e in (1, 2, 3)]
    assert (metrics["reason"], metrics["steps"]) == ("maximum epochs", 12)
    assert (run / "DONE").is_file() and events(tmp_path) == ["start", "failed", "resume", "finish"]


# --- Failed runs ---


def test_failed_run_has_no_metrics_or_done(tmp_path):
    images, labels = make_dataset(64).tensors
    broken = TensorDataset(torch.full_like(images, float("nan")), labels)  # the loss is not a number from the first step
    with pytest.raises(trainer.NonFiniteLoss):
        start(args_for(tmp_path), broken, broken)
    run = folder(tmp_path)
    failed = runlib.read_jsonl(run / "attempts.jsonl")[-1]
    assert sorted(failed) == ["epoch", "error", "event", "step", "time"]
    assert (failed["event"], failed["epoch"], failed["step"]) == ("failed", 1, 1) and "training loss" in failed["error"]
    assert_failed_without_results(run)


def test_an_error_after_the_start_is_saved_as_failed_and_raised_again(tmp_path, monkeypatch):
    original_step = callbacks.HeartbeatCallback.on_step

    def disk_full_at_step_6(self, state, loss, model, optimizer):
        """Beats the heartbeat as usual, but fails at step 6 as if the disk were full."""
        if state.step == 6:
            raise OSError("no space left on the disk")
        original_step(self, state, loss, model, optimizer)
    monkeypatch.setattr(callbacks.HeartbeatCallback, "on_step", disk_full_at_step_6)
    with pytest.raises(OSError, match="no space"):
        start(args_for(tmp_path), *improving())
    failed = runlib.read_jsonl(folder(tmp_path) / "attempts.jsonl")[-1]
    assert {key: failed[key] for key in ("event", "error", "epoch", "step")} == {
        "event": "failed", "error": "OSError: no space left on the disk", "epoch": 2, "step": 6}
    assert_failed_without_results(folder(tmp_path))
