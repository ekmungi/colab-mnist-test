"""Tests for run_eval.py, the test script: what it refuses before writing, what it saves, and how a failure is counted.

Most tests use the stand-in evaluation module of eval_standin.py, so they need no image, model or graphics card. A
finished test run compares its scores with targets, which needs SciPy; those tests are skipped without it.
"""
import datetime
import itertools
import json
import sys
import types

import pytest

import cards
import paths
import run_eval
import rundata
import runformat
import runlib
import runstart
from eval_standin import StandIn, plates, settings, trained_model

PLATES = {("plates", "test"): plates()}


def quiet(message):
    """Swallows the log lines."""


@pytest.fixture(autouse=True)
def code(tmp_path, monkeypatch):
    """Makes tmp_path/code the project's code folder, where the readings listed by hand are kept."""
    folder = tmp_path / "code"
    (folder / "specs").mkdir(parents=True)
    monkeypatch.setattr(paths, "project_root", lambda: folder)
    monkeypatch.delenv("ARTIFACT_ROOT", raising=False)
    return folder


def start(tmp_path, text, project=None, *, exp="exp-002", run_id="run-001", named=True, log=None):
    """Writes the settings file and runs run_eval.run; returns its metrics."""
    spec = tmp_path / "spec.toml"
    spec.write_text(text, encoding="utf-8")
    argv = ["--spec", str(spec), "--exp", exp, "--run-id", run_id]
    argv += ["--artifact-root", str(tmp_path / "art")] if named else []
    return run_eval.run(run_eval.parse_args(argv), project or StandIn(PLATES), say=quiet if log is None else log.append)


def folder(tmp_path, exp="exp-002", run_id="run-001"):
    """Returns a run folder below tmp_path/art."""
    return paths.run_dir(exp, run_id, tmp_path / "art")


def saved(path):
    """Returns the bytes of a file, or None when it does not exist."""
    return path.read_bytes() if path.is_file() else None


# --- Refusals: each happens before the first write, so no run.json appears or changes ---

OLD_TABLE = '[experiment]\ntask = "x"\n\n[evaluate]\nmodel = "encoder-x"\nmetric = "recall_at_5"\neval_split = "test"\n'


@pytest.mark.parametrize("make, word", [(lambda m: settings(m, role=None), "role"),
                                        (lambda m: settings(m, task=None), "task"),
                                        (lambda m: OLD_TABLE, "role")], ids=["no role", "no task", "older table"])
def test_a_table_without_role_or_task_is_refused_naming_the_key(tmp_path, make, word):
    with pytest.raises(SystemExit, match=word):
        start(tmp_path, make([trained_model(tmp_path / "art")]))
    assert not (folder(tmp_path) / "run.json").exists()


def test_a_test_run_in_scratch_is_refused_and_a_validation_trial_runs(tmp_path):
    model = trained_model(tmp_path / "art")
    with pytest.raises(SystemExit, match="scratch"):
        start(tmp_path, settings([model]), exp="scratch", run_id="smoke-001")
    assert not (folder(tmp_path, "scratch", "smoke-001") / "run.json").exists()
    trial = settings([model], role="validation", data=[("plates", "validation")], targets=[])
    metrics = start(tmp_path, trial, StandIn({("plates", "validation"): plates()}), exp="scratch", run_id="smoke-001")
    assert metrics["status"] == "finished" and metrics["verdicts"] == []


def test_a_second_test_run_under_the_same_number_is_refused_and_asks_for_the_next(tmp_path):
    model = trained_model(tmp_path / "art")
    with pytest.raises(RuntimeError):
        start(tmp_path, settings([model]), StandIn(PLATES, fail=1))
    before = saved(folder(tmp_path) / "run.json")
    with pytest.raises(SystemExit, match="run-002"):
        start(tmp_path, settings([model]))
    assert before is not None and saved(folder(tmp_path) / "run.json") == before


def test_a_folder_from_the_older_scripts_is_refused(tmp_path):
    folder(tmp_path).mkdir(parents=True)
    runlib.write_heartbeat(folder(tmp_path) / "heartbeat.json", 5, 0, None, None, "done")
    with pytest.raises(SystemExit, match="older"):
        start(tmp_path, settings([trained_model(tmp_path / "art")]))
    assert not (folder(tmp_path) / "run.json").exists()


def test_a_test_run_outside_the_synced_folder_is_refused_unless_it_was_named(tmp_path, code, monkeypatch):
    unsynced = code / "artifacts"  # <code folder>/artifacts, where artifact_root falls back to without Drive
    monkeypatch.setattr(paths, "artifact_root", lambda *args, **kwargs: unsynced)
    text = settings([trained_model(unsynced)])
    with pytest.raises(SystemExit, match="synced"):
        start(tmp_path, text, named=False)
    assert not (paths.run_dir("exp-002", "run-001", unsynced) / "run.json").exists()
    monkeypatch.setenv("ARTIFACT_ROOT", str(unsynced))  # named on purpose: accepted
    with pytest.raises(RuntimeError):
        start(tmp_path, text, StandIn(PLATES, fail=1), named=False)
    assert (paths.run_dir("exp-002", "run-001", unsynced) / "run.json").is_file()


def test_a_model_file_with_another_checksum_is_refused(tmp_path):
    model = {**trained_model(tmp_path / "art"), "sha256": "0" * 64}
    with pytest.raises(SystemExit, match="checksum"):
        start(tmp_path, settings([model]))
    assert not (folder(tmp_path) / "run.json").exists()


def test_a_malformed_hand_readings_file_is_refused(tmp_path, code):
    (code / "specs" / "earlier_test_readings.toml").write_text(
        '[[reading]]\ndate = 2026-12-07\ndataset = "plates"\npart = "test"\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="recorded_in"):
        start(tmp_path, settings([trained_model(tmp_path / "art")]))
    assert not (folder(tmp_path) / "run.json").exists()


def test_a_validation_run_started_again_with_another_setting_stops_and_names_it(tmp_path):
    model = trained_model(tmp_path / "art")
    data = {("plates", "validation"): plates()}
    text = settings([model], role="validation", data=[("plates", "validation")], targets=[])
    start(tmp_path, text, StandIn(data))
    before = saved(folder(tmp_path) / "run.json")
    with pytest.raises(SystemExit, match=r"evaluate\.seed"):
        start(tmp_path, settings([model], role="validation", data=[("plates", "validation")], targets=[], seed=1),
              StandIn(data))
    assert saved(folder(tmp_path) / "run.json") == before
    assert start(tmp_path, text, StandIn(data))["status"] == "finished"  # the same settings may start again
    assert [line["event"] for line in runlib.read_jsonl(folder(tmp_path) / "attempts.jsonl")] == [
        "start", "finish", "resume", "finish"]


# --- Failures and counts ---


def test_crashed_scoring_is_counted_by_next_run(tmp_path):
    model = trained_model(tmp_path / "art")
    with pytest.raises(RuntimeError, match="out of memory"):
        start(tmp_path, settings([model]), StandIn(PLATES, fail=1))
    crashed = folder(tmp_path)
    assert runlib.read_heartbeat(crashed / "heartbeat.json")["status"] == "failed"
    failed = runlib.read_jsonl(crashed / "attempts.jsonl")[-1]
    assert failed["event"] == "failed" and "out of memory" in failed["error"]
    assert not (crashed / "metrics.json").exists() and not (crashed / "DONE").exists()
    with pytest.raises(RuntimeError):
        start(tmp_path, settings([model]), StandIn(PLATES, fail=1), run_id="run-002")
    [part] = json.loads((folder(tmp_path, run_id="run-002") / "run.json").read_text())["data"]["test"]
    assert part["reading"] == 2 and [r["run"] for r in part["earlier_readings"]] == ["exp-002/run-001"]


def same_second_clock():
    """Returns a stand-in for runstart's datetime module whose clock stays in one second, a millisecond on per call."""
    calls = itertools.count()

    class Clock(datetime.datetime):
        """A datetime whose now() is 10:00:05 on 12 December 2026, plus one millisecond for each earlier call."""

        @classmethod
        def now(cls, tz=None):
            """Returns the next time of the clock, in UTC."""
            return datetime.datetime(2026, 12, 12, 10, 0, 5, 1000 * next(calls), tzinfo=datetime.timezone.utc)
    return types.SimpleNamespace(datetime=Clock, timezone=datetime.timezone)


def test_two_test_runs_in_the_same_second_are_counted_again_the_same(tmp_path, monkeypatch):
    model = trained_model(tmp_path / "art")
    monkeypatch.setattr(runstart, "datetime", same_second_clock())
    for run_id in ("run-001", "run-002"):
        with pytest.raises(RuntimeError):   # the scoring fails, and each run is counted all the same
            start(tmp_path, settings([model]), StandIn(PLATES, fail=1), run_id=run_id)
    run = json.loads((folder(tmp_path, run_id="run-002") / "run.json").read_text())
    [part] = run["data"]["test"]
    mine = [row["item"] for row in rundata.read_items(folder(tmp_path, run_id="run-002") / "items.jsonl")
            if row["role"] == "test"]
    recount = rundata.earlier_readings(paths.experiments_dir(tmp_path / "art"), part["dataset"], mine,
                                       before=run["started"])   # as colabtool runcheck counts
    assert part["reading"] == 2 and [entry["run"] for entry in recount] == ["exp-002/run-001"]


def test_predictions_survive_a_scoring_error_and_give_the_same_scores(tmp_path):
    data = {("plates", "validation"): plates()}
    answers = {"net-1": lambda position, truth: truth if position % 4 else 1 - truth}
    text = settings([trained_model(tmp_path / "art")], role="validation", data=[("plates", "validation")], targets=[])
    with pytest.raises(RuntimeError):
        start(tmp_path, text, StandIn(data, answers, fail=1))
    rows = rundata.read_predictions(folder(tmp_path) / "predictions" / "validation.net-1.jsonl.gz")
    assert [row["item"] for row in rows] == sorted(row["item"] for row in rows)
    standin = StandIn(data, answers)
    [part] = standin.describe({"role": "validation", "data": [{"dataset": "plates", "split": "plates-v1",
                                                                "part": "validation"}]}, None)
    from_file = standin.score({"groups": []}, {"net-1": rows}, part)["results"]
    assert start(tmp_path, text, StandIn(data, answers))["results"] == from_file


# --- Finished test runs (the verdicts need SciPy) ---


def finished(tmp_path):
    """Returns (run.json, metrics.json) of the run in exp-002/run-001, after checking both."""
    run = json.loads((folder(tmp_path) / "run.json").read_text())
    metrics = json.loads((folder(tmp_path) / "metrics.json").read_text())
    assert runformat.check_run(run) == [] and runformat.check_metrics(metrics, run) == []
    assert (folder(tmp_path) / "DONE").is_file()
    return run, metrics


class OneUnit(StandIn):
    """A stand-in whose every score rests on one unit, so that no score has an interval."""

    def score(self, table, rows_by_model, part):
        """Returns the stand-in's scores with null interval ends and one unit behind each."""
        scored = super().score(table, rows_by_model, part)
        for result in scored["results"]:
            result["interval"].update(low=None, high=None, number=1)
        return scored


def test_a_score_without_an_interval_is_not_shown_either_way(tmp_path):
    pytest.importorskip("scipy")
    log = []
    metrics = start(tmp_path, settings([trained_model(tmp_path / "art")]), OneUnit(PLATES), log=log)
    finished(tmp_path)                                   # run.json and metrics.json pass the check
    assert [found["result"] for found in metrics["verdicts"]] == ["not shown either way"]   # right on every item
    assert any("no interval" in line for line in log)


VIRUSES = ["adenovirus", "norovirus", "papillomavirus", "rotavirus"]


def test_virus_like_run_three_models_four_groups(tmp_path):
    pytest.importorskip("scipy")
    items = [(f"particle-{n}", f"micrograph-{n % 12}", VIRUSES[n % 4], [VIRUSES[n % 4]]) for n in range(48)]
    models = [trained_model(tmp_path / "art", name, dataset="virus-particles") for name in ("net-1", "net-2", "net-3")]
    targets = [{"name": "accuracy", "group": group, "value": 0.8, "better": "higher", "decides": group == "all"}
               for group in ["all"] + VIRUSES]
    cutoffs = [{"model": model["name"], "group": virus, "value": 0.5} for model in models for virus in VIRUSES]
    answers = {"net-2": lambda position, truth: truth if position % 5 else "norovirus",
               "net-3": lambda position, truth: truth if position % 7 else "rotavirus"}
    start(tmp_path, settings(models, data=[("virus-particles", "test")], groups=VIRUSES, targets=targets,
                             cutoffs=cutoffs), StandIn({("virus-particles", "test"): items}, answers, unit_kind="micrograph"))
    run, metrics = finished(tmp_path)
    assert [m["name"] for m in run["models"]] == ["net-1", "net-2", "net-3"] and len(run["cutoffs"]) == 12
    assert run["data"]["test"][0]["units"] == 12 and run["data"]["test"][0]["reading"] == 1
    assert len(run["overlap"]) == 6 and {entry["items"] for entry in run["overlap"]} == {0}
    assert [(v["group"], v["model"]) for v in metrics["verdicts"]] == [(group, "mean") for group in ["all"] + VIRUSES]
    assert sum(v["decides"] for v in metrics["verdicts"]) == 1
    assert {r["model"] for r in metrics["results"]} == {"net-1", "net-2", "net-3", "mean"}


def test_two_datasets_and_unknown_units(tmp_path, code):
    pytest.importorskip("scipy")
    (code / "specs" / "earlier_test_readings.toml").write_text(
        '[[reading]]\ndate = 2026-12-07\ndataset = "plates"\npart = "test"\nrecorded_in = "lab book, page 4"\n',
        encoding="utf-8")
    slides = [(f"slide_{n}.tif", None, n % 2, []) for n in range(10)]
    elsewhere = {"name": "published", "architecture": "mlp", "source": "a published model that a library downloads"}
    start(tmp_path, settings([elsewhere], data=[("plates", "test"), ("slides", "test")]),
          StandIn({**PLATES, ("slides", "test"): slides}))
    run, _ = finished(tmp_path)
    plate_part, slide_part = run["data"]["test"]
    assert (plate_part["reading"], plate_part["units"]) == (2, 6)
    assert plate_part["earlier_readings"] == [{"run": None, "date": "2026-12-07", "recorded_in": "lab book, page 4",
                                               "shared": None}]
    assert (slide_part["reading"], slide_part["units"], slide_part["unit_kind"]) == (1, None, "cannot be identified")
    assert {(entry["items"], entry["units"]) for entry in run["overlap"]} == {(None, None)}  # training items unknown


def test_shared_items_warn_and_continue(tmp_path):
    pytest.importorskip("scipy")
    model = trained_model(tmp_path / "art", training=["img_0000.png", "img_0001.png", "img_0002.png", "other.png"])
    lines = []
    start(tmp_path, settings([model]), log=lines)
    run, metrics = finished(tmp_path)
    assert [(e["role"], e["items"]) for e in run["overlap"]] == [("training", 3), ("validation", 0)]
    assert any("warning" in line and "3" in line for line in lines) and metrics["status"] == "finished"


def test_log_has_no_file_names(tmp_path):
    pytest.importorskip("scipy")
    lines = []
    start(tmp_path, settings([trained_model(tmp_path / "art")]), log=lines)
    text = "\n".join(lines)
    keys = [rundata.item_key("plates", item) for item, _, _, _ in plates()]
    assert "scored" in text and "accuracy" in text
    assert ".png" not in text and ".pt" not in text and not any(key in text for key in keys)


def test_a_test_run_on_the_mnist_test_part_shares_no_item_with_training(tmp_path):
    torch = pytest.importorskip("torch")
    for package in ("torchvision", "sklearn", "scipy"):
        pytest.importorskip(package)
    import evaluation
    import models
    from synthetic import make_split_folder
    from test_data_modes import stored_mnist  # a stand-in MNIST of 6 training and 4 test images

    stored_mnist(tmp_path / "art" / "data")
    make_split_folder(tmp_path / "art", name="MNIST-v1", train=4, val=2, test=4)   # the split the settings name
    trained = paths.run_dir("exp-001", "run-001", tmp_path / "art")
    trained.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save(models.build_model("mlp").state_dict(), trained / "best.pt")
    keys = lambda numbers: tuple((rundata.item_key("MNIST", f"train/{n}"), None) for n in numbers)
    rundata.write_items(trained / "items.jsonl", [
        rundata.Part("MNIST", "train", "training", keys(range(4)), "cannot be identified", None),
        rundata.Part("MNIST", "validation", "validation", keys([4, 5]), "cannot be identified", None)])
    model = {"name": "model", "architecture": "mlp", "run": "exp-001/run-001", "file": "best.pt",
             "sha256": runlib_sha256(trained / "best.pt")}
    start(tmp_path, settings([model], data=[("MNIST", "test")]), evaluation)
    run, metrics = finished(tmp_path)
    assert [(e["role"], e["items"]) for e in run["overlap"]] == [("training", 0), ("validation", 0)]
    assert run["data"]["test"][0]["items"] == 4 and metrics["results"][0]["library"] == "scikit-learn"


def runlib_sha256(path):
    """Returns the SHA-256 of a file."""
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_main_runs_the_projects_evaluation_module_and_logs_to_run_eval_log(tmp_path, monkeypatch):
    (tmp_path / "evaluation.py").write_text(
        "import eval_standin\n_standin = eval_standin.StandIn({('plates', 'validation'): eval_standin.plates()})\n"
        "describe, load_model, predict, score = _standin.describe, _standin.load_model, _standin.predict, _standin.score\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "evaluation", raising=False)
    spec = tmp_path / "spec.toml"
    spec.write_text(settings([trained_model(tmp_path / "art")], role="validation", data=[("plates", "validation")],
                             targets=[]), encoding="utf-8")
    cards.write(tmp_path / "art", cards.card("exp-002", "plate counting"))
    code = run_eval.main(["--spec", str(spec), "--exp", "exp-002", "--run-id", "run-001", "--artifact-root",
                          str(tmp_path / "art")])
    log = (folder(tmp_path) / "run_eval.log").read_text(encoding="utf-8")
    assert code == 0 and "scored 24 of 24" in log and "finished" in log and (folder(tmp_path) / "DONE").is_file()
    monkeypatch.delitem(sys.modules, "evaluation", raising=False)


def test_main_says_what_is_missing_when_the_project_has_no_evaluation_module(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "evaluation", None)
    spec = tmp_path / "spec.toml"
    spec.write_text(settings([]), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"evaluation\.py"):
        run_eval.main(["--spec", str(spec), "--exp", "exp-002", "--run-id", "run-001", "--artifact-root",
                       str(tmp_path / "art")])


def test_main_refuses_a_run_without_a_card_before_making_the_run_folder(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "evaluation", types.ModuleType("evaluation"))
    spec = tmp_path / "spec.toml"
    spec.write_text(settings([trained_model(tmp_path / "art")], role="validation", data=[("plates", "validation")],
                             targets=[]), encoding="utf-8")
    with pytest.raises(SystemExit, match="exp-002 has no card.json"):
        run_eval.main(["--spec", str(spec), "--exp", "exp-002", "--run-id", "run-001", "--artifact-root",
                       str(tmp_path / "art")])
    assert not folder(tmp_path).exists()
