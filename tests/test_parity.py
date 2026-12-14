"""Parity tests: the script path (train.run) behaves like calling the shared fit() directly, resumes exactly, and writes the run history files."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

import models  # noqa: E402
import paths  # noqa: E402
import quicktrain  # noqa: E402
import runlib  # noqa: E402
import trainer  # noqa: E402
import train  # noqa: E402
from synthetic import make_dataset, split_rows  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from train_settings import settings_file  # noqa: E402


def quiet(message):
    """Swallows the log lines so test output stays clean."""


def args_for(tmp_path, run_id, *extra, exp="exp-001"):
    """Returns the parsed command line of a short MLP training run in `tmp_path`, plus any `extra` options."""
    return train.parse_args(["--spec", settings_file(tmp_path), "--artifact-root", str(tmp_path), "--exp", exp,
                             "--run-id", run_id, "--model", "mlp", "--epochs", "3", "--batch-size", "16",
                             "--checkpoint-every", "5", "--seed", "0", *extra])


def validation(metrics):
    """Returns the validation results of a metrics dict."""
    return [result for result in metrics["results"] if result["role"] == "validation"]


def test_the_script_path_matches_a_direct_call_to_fit(tmp_path):
    data = make_dataset(64)
    metrics = train.run(args_for(tmp_path, "run-001"), data, data, say=quiet, rows=split_rows(data, data))

    train.set_seeds(0)
    model = models.build_model("mlp")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    _, state, _ = trainer.fit(model, optimizer, data, data, 3, 16, "cpu", seed=0, eval_train=False)
    expected = quicktrain.accuracy(model, DataLoader(data, batch_size=1000), "cpu")

    assert metrics["steps"] == state.step == 12
    [accuracy] = [r["value"] for r in validation(metrics) if (r["name"], r["group"]) == ("accuracy", "all")]
    assert accuracy == pytest.approx(expected)


def test_resumed_and_uninterrupted_give_same_validation_results(tmp_path):
    data = make_dataset(64)
    whole = train.run(args_for(tmp_path, "run-001"), data, data, quiet, rows=split_rows(data, data))

    first = train.run(args_for(tmp_path, "run-002", "--max-steps", "7"), data, data, quiet, rows=split_rows(data, data))
    assert first["reason"] == "step limit" and first["steps"] == 7
    second = train.run(args_for(tmp_path, "run-002"), data, data, quiet, rows=split_rows(data, data))

    resumed = runlib.read_jsonl(paths.run_dir("exp-001", "run-002", tmp_path) / "attempts.jsonl")[-2]
    assert (resumed["event"], resumed["checkpoint"]) == ("resume", "checkpoint-00000005.pt")
    assert second["steps"] == whole["steps"] == 12
    assert validation(second) == validation(whole) and validation(whole)
    assert {result["role"] for result in second["results"]} == {"validation", "training"}  # never a test score


def test_the_run_folder_holds_the_files_the_convention_names(tmp_path):
    data = make_dataset(64)
    train.run(args_for(tmp_path, "run-001"), data, data, quiet, rows=split_rows(data, data))
    run_dir = paths.run_dir("exp-001", "run-001", tmp_path)
    for name in ("config.json", "env.json", "git.txt", "packages.txt", "specification.toml", "items.jsonl", "run.json",
                 "attempts.jsonl", "metrics_history.jsonl", "heartbeat.json", "metrics.json", "DONE", "best.pt",
                 "predictions/validation.model.jsonl.gz"):
        assert (run_dir / name).is_file(), name
    assert (run_dir / "checkpoints").is_dir()
    assert [e["event"] for e in runlib.read_jsonl(run_dir / "attempts.jsonl")] == ["start", "finish"]
    assert [e["epoch"] for e in runlib.read_jsonl(run_dir / "metrics_history.jsonl")] == [1, 2, 3]


def test_a_resume_appends_history_and_leaves_the_written_once_files_unchanged(tmp_path):
    data = make_dataset(64)
    run_dir = paths.run_dir("exp-001", "run-002", tmp_path)
    train.run(args_for(tmp_path, "run-002", "--max-steps", "7"), data, data, quiet, rows=split_rows(data, data))
    before = {name: (run_dir / name).read_text() for name in ("config.json", "run.json", "items.jsonl", "env.json")}
    train.run(args_for(tmp_path, "run-002", "--max-steps", "0"), data, data, quiet, rows=split_rows(data, data))
    assert {name: (run_dir / name).read_text() for name in before} == before
    assert [e["event"] for e in runlib.read_jsonl(run_dir / "attempts.jsonl")] == ["start", "stopped", "resume", "finish"]


def test_smoke_runs_must_live_in_scratch(tmp_path):
    data = make_dataset(32)
    with pytest.raises(ValueError):
        train.run(args_for(tmp_path, "smoke-001"), data, data, quiet, rows=split_rows(data, data))
    metrics = train.run(args_for(tmp_path, "smoke-001", "--max-steps", "3", exp="scratch"), data, data, quiet,
                        rows=split_rows(data, data))
    assert metrics["steps"] == 3
    assert (tmp_path / "scratch" / "smoke-001" / "metrics.json").is_file()
