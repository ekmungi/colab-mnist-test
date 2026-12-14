"""Tests for how a training run reads the split: the refusals before anything is written, the limits of a short run,
the unit keys that reach items.jsonl and the predictions, and a run that never sees a test item.

The stand-in MNIST has 6 training and 4 test images; its split puts 4 in training, 2 in validation and 4 in test.

Reads: only the files the tests write under pytest's temporary folder.
Writes or returns: nothing outside that folder.
Used by: pytest, from the project template folder.
"""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

import cards  # noqa: E402
import data  # noqa: E402
import paths  # noqa: E402
import rundata  # noqa: E402
import splitfolder  # noqa: E402
import train  # noqa: E402
from synthetic import make_dataset, make_split_folder, split_rows  # noqa: E402
from test_data_modes import stored_mnist  # noqa: E402  (a stand-in MNIST of 6 training and 4 test images)
from train_settings import settings_file  # noqa: E402

DATA_TABLE = '\n[data]\nname = "MNIST"\nmode = "store"\nsplit = "{split}"\n'


def quiet(message):
    """Swallows the log lines."""


def start(tmp_path, *extra, train_lines="", split="test-split"):
    """Runs train.main on the stand-in MNIST with the split named `split`, under a quick card; returns its exit code."""
    cards.write(tmp_path, cards.card())
    spec = settings_file(tmp_path, f'model = "mlp"\nepochs = 1\nbatch_size = 2\n{train_lines}',
                         extra=DATA_TABLE.format(split=split))
    return train.main(["--spec", spec, "--artifact-root", str(tmp_path), "--exp", "exp-001", "--run-id", "run-001",
                       *extra])


def run_folder(tmp_path):
    """Returns the run folder exp-001/run-001."""
    return paths.run_dir("exp-001", "run-001", tmp_path)


def test_train_refuses_without_split_folder(tmp_path):
    stored_mnist(tmp_path / "data")
    with pytest.raises(SystemExit) as refused:
        start(tmp_path, split="never-made")
    message = str(refused.value)
    assert "never-made" in message and "make_split.py" in message
    assert not run_folder(tmp_path).exists()


def test_train_refuses_without_report(tmp_path):
    stored_mnist(tmp_path / "data")
    folder = make_split_folder(tmp_path, train=4, val=2, test=4)
    (folder / splitfolder.REPORT_FILE).unlink()
    with pytest.raises(SystemExit, match="report.md") as refused:
        start(tmp_path)
    assert "make_split.py" in str(refused.value) and not run_folder(tmp_path).exists()


def test_train_refuses_without_a_split_name(tmp_path):
    stored_mnist(tmp_path / "data")
    spec = settings_file(tmp_path, 'model = "mlp"\nepochs = 1', extra='\n[data]\nname = "MNIST"\nmode = "store"\n')
    with pytest.raises(SystemExit, match=r"\[data\] split"):
        train.main(["--spec", spec, "--artifact-root", str(tmp_path), "--exp", "exp-001", "--run-id", "run-001"])
    assert not run_folder(tmp_path).exists()


@pytest.mark.parametrize("setting", ["train_size = 4", "val_size = 2", "val-size = 2"])
def test_old_train_size_setting_is_refused(tmp_path, setting):
    spec = settings_file(tmp_path, f"epochs = 1\n{setting}", extra=DATA_TABLE.format(split="test-split"))
    with pytest.raises(SystemExit) as refused:
        train.parse_args(["--spec", spec, "--artifact-root", str(tmp_path)])
    message = str(refused.value)
    assert "the split decides" in message and "train_limit" in message and "val_limit" in message


def test_limit_takes_a_seeded_subset(tmp_path):
    folder = make_split_folder(tmp_path, train=10, val=6, test=2)
    source = make_dataset(16)
    train_set, val_set, train_rows, val_rows = data.split_sets(folder, source, source, train_limit=4, val_limit=3,
                                                               seed=5)
    whole = splitfolder.read_part(folder, "training")
    assert len(train_rows) == len(train_set) == 4 and len(val_rows) == len(val_set) == 3
    chosen = {row.id for row in train_rows}
    assert chosen <= {row.id for row in whole}
    assert list(train_rows) == [row for row in whole if row.id in chosen]   # file order kept
    again = data.split_sets(folder, source, source, train_limit=4, val_limit=3, seed=5)
    assert again[2] == train_rows and again[3] == val_rows
    assert {row.id for row in val_rows} <= {f"train/{n}" for n in range(10, 16)}   # never a training item
    assert train_set.indices == [int(row.id.split("/")[1]) for row in train_rows]


def test_limit_above_part_takes_the_whole_part(tmp_path):
    folder = make_split_folder(tmp_path, train=4, val=2, test=2)
    source = make_dataset(6)
    for limit in (0, 4, 50):
        _, _, train_rows, val_rows = data.split_sets(folder, source, source, train_limit=limit, val_limit=limit)
        assert train_rows == splitfolder.read_part(folder, "training")
        assert val_rows == splitfolder.read_part(folder, "validation")


def test_limit_above_part_is_said_in_the_log(tmp_path):
    stored_mnist(tmp_path / "data")
    make_split_folder(tmp_path, train=4, val=2, test=4)
    assert start(tmp_path, "--train-limit", "100", "--val-limit", "1") == 0
    log = (run_folder(tmp_path) / "train.log").read_text(encoding="utf-8")
    assert "--train-limit 100 is above the 4 items of the training part, so the whole part is used" in log
    assert "--val-limit" not in log
    run = rundata.read_items(run_folder(tmp_path) / "items.jsonl")
    assert len(rundata.role_items(run, "training")) == 4 and len(rundata.role_items(run, "validation")) == 1


def test_no_test_item_reaches_training_items(tmp_path):
    stored_mnist(tmp_path / "data")
    folder = make_split_folder(tmp_path, train=4, val=2, test=4)
    test_keys = {rundata.item_key("MNIST", row.id) for row in splitfolder.read_part(folder, "test")}
    (folder / "test.tsv").unlink()
    assert start(tmp_path) == 0
    rows = rundata.read_items(run_folder(tmp_path) / "items.jsonl")
    assert len(rows) == 6 and not {row["item"] for row in rows} & test_keys
    assert (run_folder(tmp_path) / "DONE").is_file()


def test_class_below_target_does_not_stop_training(tmp_path):
    stored_mnist(tmp_path / "data")
    folder = make_split_folder(tmp_path, train=4, val=2, test=4)
    assert "fewer than 40" in (folder / splitfolder.REPORT_FILE).read_text(encoding="utf-8")
    assert start(tmp_path) == 0 and (run_folder(tmp_path) / "metrics.json").is_file()


def test_run_json_names_the_split(tmp_path):
    stored_mnist(tmp_path / "data")
    make_split_folder(tmp_path, train=4, val=2, test=4)
    assert start(tmp_path) == 0
    run = json.loads((run_folder(tmp_path) / "run.json").read_text(encoding="utf-8"))
    assert [part["split"] for role in ("training", "validation") for part in run["data"][role]] == ["test-split"] * 2


def test_an_item_without_a_unit_beside_plates_is_its_own_unit(tmp_path):
    # Images 0 to 5 come from two plates; images 6 and 7 name no plate, so each is a unit of its own, as the split's
    # whole-unit check counts them, and the plates are still drawn whole.
    plate = {n: f"plate-{n // 3}" for n in range(6)}
    source = make_dataset(16)
    rows = split_rows(torch.utils.data.Subset(source, list(range(8))), torch.utils.data.Subset(source, list(range(8, 16))),
                      plate.get)
    keys = data.unit_keys("MNIST", rows[0])
    assert keys[:6] == tuple(rundata.unit_key("MNIST", plate[n]) for n in range(6))
    assert keys[6:] == (rundata.item_key("MNIST", "train/6"), rundata.item_key("MNIST", "train/7"))
    assert data.unit_kind(rows[0]) == data.UNIT_KIND
    assert data.unit_keys("MNIST", rows[1]) == (None,) * 8 and data.unit_kind(rows[1]) == data.UNITS_UNKNOWN


def test_training_rows_carry_unit_keys(tmp_path):
    plate = {n: f"plate-{n // 4}" for n in range(16)}     # four plates of four images each
    source = make_dataset(16)
    train_set = torch.utils.data.Subset(source, list(range(8)))
    val_set = torch.utils.data.Subset(source, list(range(8, 16)))
    args = train.parse_args(["--spec", settings_file(tmp_path), "--artifact-root", str(tmp_path), "--exp", "exp-001",
                             "--run-id", "run-001", "--model", "mlp", "--epochs", "1", "--batch-size", "8"])
    train.run(args, train_set, val_set, quiet, rows=split_rows(train_set, val_set, plate.get))
    items = rundata.read_items(run_folder(tmp_path) / "items.jsonl")
    expected = {rundata.item_key("MNIST", f"train/{n}"): rundata.unit_key("MNIST", plate[n]) for n in range(16)}
    assert {row["item"]: row["unit"] for row in items} == expected
    predictions = rundata.read_predictions(run_folder(tmp_path) / "predictions" / "validation.model.jsonl.gz")
    assert {row["item"]: row["unit"] for row in predictions} == {key: unit for key, unit in expected.items()
                                                                 if key in {row["item"] for row in predictions}}
    assert len(predictions) == 8 and all(row["unit"] is not None for row in predictions)


def test_train_refuses_without_a_card_before_reading_data_or_making_a_folder(tmp_path):
    stored_mnist(tmp_path / "data")
    make_split_folder(tmp_path, train=4, val=2, test=4)
    spec = settings_file(tmp_path, 'model = "mlp"\nepochs = 1', extra=DATA_TABLE.format(split="test-split"))
    with pytest.raises(SystemExit, match="exp-001 has no card.json"):
        train.main(["--spec", spec, "--artifact-root", str(tmp_path), "--exp", "exp-001", "--run-id", "run-001"])
    assert not run_folder(tmp_path).exists()
