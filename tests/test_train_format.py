"""Tests for the run format of a training run: run.json at the start, the refusals of a second start, the scores of
the kept model at the end, and a training run that never touches the test data."""
import json
import re
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

import cards  # noqa: E402
import data  # noqa: E402
import paths  # noqa: E402
import rundata  # noqa: E402
import runformat  # noqa: E402
import runlib  # noqa: E402
import train  # noqa: E402
import trainformat  # noqa: E402
from synthetic import make_dataset, make_split_folder, split_rows  # noqa: E402
from test_data_modes import stored_mnist  # noqa: E402  (a stand-in MNIST of 6 training and 4 test images)
from train_settings import settings_file  # noqa: E402


def quiet(message):
    """Swallows the log lines."""


def args_for(tmp_path, *extra, spec=None):
    """Returns the arguments of a two-epoch run of four steps per epoch in exp-001/run-001."""
    return train.parse_args(["--spec", spec or settings_file(tmp_path), "--artifact-root", str(tmp_path), "--exp",
                             "exp-001", "--run-id", "run-001", "--model", "mlp", "--epochs", "2", "--batch-size", "16",
                             "--checkpoint-every", "5", "--seed", "0", *extra])


def folder(tmp_path):
    """Returns the run folder exp-001/run-001."""
    return paths.run_dir("exp-001", "run-001", tmp_path)


def documents(tmp_path):
    """Returns (run.json, metrics.json) of the run, after checking both."""
    run = json.loads((folder(tmp_path) / "run.json").read_text())
    metrics = json.loads((folder(tmp_path) / "metrics.json").read_text())
    assert runformat.check_run(run) == [] and runformat.check_metrics(metrics, run) == []
    return run, metrics


def test_training_runs_with_test_loader_raising(tmp_path, monkeypatch):
    def no_test_data(*args, **kwargs):
        """Fails the test, because a training run must never load the test data."""
        raise AssertionError("the training script loaded the test data")
    monkeypatch.setattr(data, "load_test_data", no_test_data)
    stored_mnist(tmp_path / "data")
    make_split_folder(tmp_path, train=4, val=2, test=4)
    cards.write(tmp_path, cards.card())
    spec = settings_file(tmp_path, 'model = "mlp"\nepochs = 1\nbatch_size = 2',
                         extra='\n[data]\nname = "MNIST"\nmode = "store"\nsplit = "test-split"\n')
    assert train.main(["--spec", spec, "--artifact-root", str(tmp_path), "--exp", "exp-001", "--run-id", "run-001"]) == 0
    run, metrics = documents(tmp_path)
    assert (run["kind"], run["task"], run["data"]["test"]) == ("training", "digit recognition", [])
    train_numbers, val_numbers = range(4), range(4, 6)   # the split's training and validation items
    keys = lambda numbers: sorted(rundata.item_key("MNIST", f"train/{n}") for n in numbers)
    rows = rundata.read_items(folder(tmp_path) / "items.jsonl")
    assert sorted(key for key, _ in rundata.role_items(rows, "training")) == keys(train_numbers)
    assert sorted(key for key, _ in rundata.role_items(rows, "validation")) == keys(val_numbers)
    assert run["data"]["training"][0]["version"] == rundata.dataset_version(tmp_path / "data" / "MNIST" / "source.md")
    assert run["overlap"] == [{"model": "model", "role": "training and validation", "items": 0, "units": None}]
    assert (folder(tmp_path) / "specification.toml").read_bytes() == Path(spec).read_bytes()
    assert {r["role"] for r in metrics["results"]} == {"validation", "training"} and metrics["verdicts"] == []


def test_the_kept_model_is_scored_on_validation_and_a_training_sample(tmp_path):
    data_set = make_dataset(64)
    metrics = train.run(args_for(tmp_path, "--train-score-items", "10"), data_set, data_set, quiet,
                        rows=split_rows(data_set, data_set))
    run, saved = documents(tmp_path)
    assert saved == json.loads(json.dumps(metrics))
    counts = {r["role"]: r["items"] for r in metrics["results"] if (r["name"], r["group"]) == ("accuracy", "all")}
    assert counts == {"validation": 64, "training": 10}
    assert metrics["model"]["file"] == "best.pt" and metrics["status"] == "finished" and metrics["reason"]
    rows = rundata.read_predictions(folder(tmp_path) / "predictions" / "validation.model.jsonl.gz")
    assert len(rows) == 64 and [row["item"] for row in rows] == sorted(row["item"] for row in rows)
    assert sorted(path.name for path in (folder(tmp_path) / "predictions").iterdir()) == ["validation.model.jsonl.gz"]
    assert run["headline"] == {"name": "accuracy", "role": "validation", "group": "all"}
    assert [m["name"] for m in run["epoch_measures"]] == ["train_loss", "val_loss", "val_acc"]


@pytest.mark.parametrize("make, word", [
    (lambda tmp_path: args_for(tmp_path, spec=settings_file(tmp_path, task=None)), "task"),
    (lambda tmp_path: args_for(tmp_path, "--headline", "recall"), "headline"),
    (lambda tmp_path: args_for(tmp_path, "--train-score-items", "0"), "train_score_items"),
], ids=["no task", "unknown headline", "no training sample"])
def test_a_start_without_what_the_format_needs_is_refused_before_anything_is_written(tmp_path, make, word):
    data_set = make_dataset(32)
    with pytest.raises(SystemExit, match=word):
        train.run(make(tmp_path), data_set, data_set, quiet, rows=split_rows(data_set, data_set))
    assert not folder(tmp_path).exists()


def test_a_folder_from_the_older_scripts_is_refused(tmp_path):
    folder(tmp_path).mkdir(parents=True)
    runlib.write_heartbeat(folder(tmp_path) / "heartbeat.json", 7, 1, 0.3, None, "done")
    data_set = make_dataset(32)
    with pytest.raises(SystemExit, match="older"):
        train.run(args_for(tmp_path), data_set, data_set, quiet, rows=split_rows(data_set, data_set))
    assert sorted(path.name for path in folder(tmp_path).iterdir()) == ["heartbeat.json"]


@pytest.mark.parametrize("change, named", [
    (("--lr", "0.01"), "config.json: lr"),
    (("--wait", "3"), "config.json: wait"),                     # a rule that ends the run
    (("--model", "cnn"), "run.json: models[0].architecture"),
    ((), "run.json: data.training[0].fingerprint"),             # other training items
], ids=["learning rate", "stopping rule", "model", "data"])
def test_second_start_with_other_lr_names_the_difference(tmp_path, change, named):
    data_set = make_dataset(64)
    train.run(args_for(tmp_path, "--max-steps", "3"), data_set, data_set, quiet, rows=split_rows(data_set, data_set))
    names = ("run.json", "config.json", "attempts.jsonl", "heartbeat.json", "metrics.json", "DONE")
    before = {name: (folder(tmp_path) / name).read_bytes() for name in names}
    other = data_set if change else make_dataset(48)
    with pytest.raises(SystemExit, match=re.escape(named)):
        train.run(args_for(tmp_path, *change), other, data_set, quiet, rows=split_rows(other, data_set))
    assert {name: (folder(tmp_path) / name).read_bytes() for name in names} == before


def test_second_start_that_fails_is_not_reported_finished(tmp_path, monkeypatch):
    data_set = make_dataset(64)
    train.run(args_for(tmp_path), data_set, data_set, quiet, rows=split_rows(data_set, data_set))
    assert (folder(tmp_path) / "DONE").is_file()

    def no_scores(*args, **kwargs):
        """Stands in for a scoring library that is missing."""
        raise RuntimeError("the scoring library is missing")
    monkeypatch.setattr(trainformat, "score", no_scores)
    with pytest.raises(RuntimeError, match="scoring library"):
        train.run(args_for(tmp_path), data_set, data_set, quiet, rows=split_rows(data_set, data_set))
    run = folder(tmp_path)
    assert runlib.read_heartbeat(run / "heartbeat.json")["status"] == "failed"
    assert not (run / "DONE").exists() and not (run / "metrics.json").exists()
    assert [line["event"] for line in runlib.read_jsonl(run / "attempts.jsonl")] == ["start", "finish", "resume", "failed"]
