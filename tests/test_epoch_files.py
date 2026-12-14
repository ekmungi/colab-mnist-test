"""Tests for the one small file per epoch that lets a running job be watched: its name, its content, and that a resume never changes it."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

import paths  # noqa: E402
import runlib  # noqa: E402
import train  # noqa: E402
from synthetic import make_dataset, split_rows  # noqa: E402
from train_settings import settings_file  # noqa: E402
from torch.utils.data import TensorDataset  # noqa: E402

def quiet(message):
    """Swallows the log lines so test output stays clean."""

def args_for(tmp_path, *extra):
    """Returns the arguments of a three-epoch run of four steps per epoch, with a checkpoint every fifth step."""
    return train.parse_args(["--spec", settings_file(tmp_path), "--artifact-root", str(tmp_path), "--exp", "exp-001",
                             "--run-id", "run-001", "--model", "mlp", "--epochs", "3", "--batch-size", "16",
                             "--checkpoint-every", "5", "--seed", "0", *extra])

def epoch_files(tmp_path):
    """Returns {file name: file bytes} for the run's epochs folder."""
    folder = paths.run_dir("exp-001", "run-001", tmp_path) / "epochs"
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir())}

def test_each_epoch_leaves_one_file_with_the_same_values_as_its_history_line(tmp_path):
    data = make_dataset(64)
    train.run(args_for(tmp_path), data, data, quiet, rows=split_rows(data, data))
    files = epoch_files(tmp_path)
    assert list(files) == ["epoch-0001.attempt-01.json", "epoch-0002.attempt-01.json", "epoch-0003.attempt-01.json"]
    history = runlib.read_jsonl(paths.run_dir("exp-001", "run-001", tmp_path) / "metrics_history.jsonl")
    assert [json.loads(content) for content in files.values()] == history

def test_an_epoch_file_holds_training_and_validation_numbers_and_nothing_about_the_test_data(tmp_path):
    data = make_dataset(64)
    train.run(args_for(tmp_path), data, data, quiet, rows=split_rows(data, data))
    first = json.loads(epoch_files(tmp_path)["epoch-0001.attempt-01.json"])
    assert set(first) == {"time", "epoch", "step", "train_loss", "val_loss", "val_acc"}

def rising():
    """Returns (training set, validation set) with swapped validation labels, so only epoch 1 improves the validation loss."""
    images, labels = make_dataset(64).tensors
    return TensorDataset(images, labels), TensorDataset(images, 1 - labels)

def test_a_run_whose_attempts_file_ends_in_a_cut_off_line_still_resumes_under_the_next_attempt(tmp_path):
    train_set, val_set = rising()
    train.run(args_for(tmp_path, "--max-steps", "9"), train_set, val_set, quiet, rows=split_rows(train_set, val_set))
    run_dir = paths.run_dir("exp-001", "run-001", tmp_path)
    with open(run_dir / "attempts.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"time": "2026-12-10T10:00:00", "event": "fai')   # the machine was lost while writing this line
    train.run(args_for(tmp_path), train_set, val_set, quiet, rows=split_rows(train_set, val_set))
    assert (run_dir / "DONE").exists()
    assert "epoch-0002.attempt-02.json" in epoch_files(tmp_path)

def test_a_resumed_run_repeats_an_epoch_under_the_next_attempt_and_leaves_the_first_files_unchanged(tmp_path):
    train_set, val_set = rising()
    # 9 steps finish epochs 1 and 2. Epoch 2 does not improve, so it has no checkpoint of its own and the newest is
    # step 5: the resume trains epoch 2 a second time.
    train.run(args_for(tmp_path, "--max-steps", "9"), train_set, val_set, quiet, rows=split_rows(train_set, val_set))
    before = epoch_files(tmp_path)
    assert list(before) == ["epoch-0001.attempt-01.json", "epoch-0002.attempt-01.json"]
    train.run(args_for(tmp_path), train_set, val_set, quiet, rows=split_rows(train_set, val_set))
    after = epoch_files(tmp_path)
    assert list(after) == ["epoch-0001.attempt-01.json", "epoch-0002.attempt-01.json", "epoch-0002.attempt-02.json",
                           "epoch-0003.attempt-02.json"]
    assert {name: after[name] for name in before} == before

def test_an_epoch_that_improves_is_not_trained_again_after_a_resume(tmp_path):
    data = make_dataset(64)
    # Epoch 2 improves the validation loss, so a checkpoint is written at its end, and the resume starts after it
    train.run(args_for(tmp_path, "--max-steps", "9"), data, data, quiet, rows=split_rows(data, data))
    train.run(args_for(tmp_path), data, data, quiet, rows=split_rows(data, data))
    assert list(epoch_files(tmp_path)) == ["epoch-0001.attempt-01.json", "epoch-0002.attempt-01.json",
                                           "epoch-0003.attempt-02.json"]

def test_the_training_loss_is_the_mean_of_the_losses_of_that_epochs_steps(tmp_path):
    log = train.LogCallback(quiet, tmp_path, attempt=1)
    for loss in (4.0, 2.0):
        log.on_step(None, loss, None, None)
    log.on_epoch_end(train.trainer.TrainState(step=2, epoch=1), {"val_loss": 1.0, "val_acc": 0.5}, None, None)
    log.on_step(None, 1.0, None, None)
    log.on_epoch_end(train.trainer.TrainState(step=3, epoch=2), {"val_loss": 0.9, "val_acc": 0.6}, None, None)
    assert [row["train_loss"] for row in runlib.read_jsonl(tmp_path / "metrics_history.jsonl")] == [3.0, 1.0]

def test_a_training_loss_measured_over_the_whole_training_set_is_kept(tmp_path):
    log = train.LogCallback(quiet, tmp_path, attempt=1)
    log.on_step(None, 4.0, None, None)
    log.on_epoch_end(train.trainer.TrainState(step=1, epoch=1), {"train_loss": 0.7, "val_loss": 1.0, "val_acc": 0.5}, None, None)
    assert runlib.read_jsonl(tmp_path / "metrics_history.jsonl")[0]["train_loss"] == 0.7

def test_an_existing_epoch_file_is_never_written_again(tmp_path):
    assert runlib.write_epoch_file(tmp_path, 7, 1, {"epoch": 7, "val_loss": 0.5}) is True
    assert runlib.write_epoch_file(tmp_path, 7, 1, {"epoch": 7, "val_loss": 9.9}) is False
    assert json.loads((tmp_path / "epochs" / "epoch-0007.attempt-01.json").read_text())["val_loss"] == 0.5

def test_the_attempt_counts_the_starts_and_resumes_of_a_run(tmp_path):
    path = tmp_path / "attempts.jsonl"
    assert runlib.attempt_number(path) == 0
    for event in ("start", "stopped", "resume", "finish"):
        runlib.append_jsonl(path, {"event": event})
    assert runlib.attempt_number(path) == 2

def test_an_epoch_finished_by_a_resume_without_a_single_step_has_no_training_loss(tmp_path):
    data = make_dataset(64)
    # Step 4 is the last step of epoch 1: the checkpoint is saved, and the run stops before the epoch is measured
    train.run(args_for(tmp_path, "--checkpoint-every", "4", "--max-steps", "4"), data, data, quiet,
              rows=split_rows(data, data))
    train.run(args_for(tmp_path, "--checkpoint-every", "4"), data, data, quiet, rows=split_rows(data, data))
    first = json.loads(epoch_files(tmp_path)["epoch-0001.attempt-02.json"])
    assert "train_loss" not in first and "val_loss" in first
