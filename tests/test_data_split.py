"""Tests for the MNIST item list, the choice of its parts and make_split.py, the command that writes a split folder.

The MNIST files here are tiny stand-ins written by the tests, with a store-mode note, so nothing is downloaded.

Reads: only the files the tests write under pytest's temporary folder.
Writes or returns: nothing outside that folder.
Used by: pytest, from the project template folder.
"""
import hashlib
import json

import pytest

import data
import make_split
import sourcenote
import splitfolder
import splitting
from synthetic import pixels, write_mnist


def test_mnist_items_from_small_idx_files(tmp_path):
    write_mnist(tmp_path / "data", [5, 0, 4, 1, 9, 2], [7, 2, 1])
    items = data.mnist_items(tmp_path / "data", mode="store")
    assert [item.id for item in items] == [f"train/{n}" for n in range(6)] + [f"test/{n}" for n in range(3)]
    assert [item.classes for item in items] == [{str(label): 1} for label in (5, 0, 4, 1, 9, 2, 7, 2, 1)]
    assert all(item.unit is None for item in items)
    assert items[3].digest == hashlib.sha256(pixels("train", 3)).hexdigest()
    assert items[7].digest == hashlib.sha256(pixels("test", 1)).hexdigest()


def test_mnist_items_refuses_files_whose_counts_disagree(tmp_path):
    folder = write_mnist(tmp_path / "data", [5, 0, 4], [7])
    images = folder / "raw" / "train-images-idx3-ubyte"
    images.write_bytes(images.read_bytes()[:-1])
    (folder / "source.md").unlink()
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC-BY-SA-3.0",
                          acquired_by="Tester", mode="store")
    with pytest.raises(ValueError, match="train-images-idx3-ubyte"):
        data.mnist_items(tmp_path / "data", mode="store")


def test_choose_parts_fixes_the_test_file(monkeypatch):
    monkeypatch.setattr(data, "MNIST_COUNTS", {"training": 4, "validation": 2})
    items = [splitting.Item(f"train/{n}", None, {"1": 1}) for n in range(6)]
    items += [splitting.Item(f"test/{n}", None, {"1": 1}) for n in range(3)]
    assignment, way = data.choose_parts(items)
    assert way == "fixed"
    assert {item_id for item_id, part in assignment.items() if part == "test"} == {"test/0", "test/1", "test/2"}
    parts = [assignment[f"train/{n}"] for n in range(6)]
    assert parts.count("training") == 4 and parts.count("validation") == 2
    assert data.choose_parts(items)[0] == assignment


def test_choose_parts_sends_a_shown_training_item_to_training(monkeypatch):
    monkeypatch.setattr(data, "MNIST_COUNTS", {"training": 4, "validation": 2})
    items = [splitting.Item(f"train/{n}", None, {"1": 1}) for n in range(6)]
    items += [splitting.Item("test/0", None, {"1": 1})]
    for n in range(6):
        assignment, _ = data.choose_parts(items, shown=frozenset({f"train/{n}", "test/0"}))
        assert assignment[f"train/{n}"] == "training" and assignment["test/0"] == "test"


def make_tiny_split(tmp_path, monkeypatch, capsys, *extra):
    """Runs make_split.py on a stand-in MNIST of 6 training and 3 test images; returns the folder and the printout."""
    monkeypatch.setattr(data, "MNIST_COUNTS", {"training": 4, "validation": 2})
    if not (tmp_path / "data" / data.MNIST_NAME).exists():
        write_mnist(tmp_path / "data", [0, 1, 0, 1, 0, 1], [0, 1, 1])
    assert make_split.main(["--name", "mnist-v1", "--artifact-root", str(tmp_path), *extra]) == 0
    return tmp_path / "data" / data.MNIST_NAME / "splits" / "mnist-v1", capsys.readouterr().out


def test_make_split_writes_folder_and_report(tmp_path, monkeypatch, capsys):
    folder, printed = make_tiny_split(tmp_path, monkeypatch, capsys)
    assert sorted(path.name for path in folder.iterdir()) == ["report.md", "split.json", "test.tsv", "training.tsv",
                                                              "validation.tsv"]
    details = json.loads((folder / "split.json").read_text(encoding="utf-8"))
    assert (details["way"], details["seed"], details["target"], details["items"]) == ("fixed", 0, 40, 9)
    split = splitfolder.read_split(folder)
    assert [len(split.parts[part]) for part in splitting.PARTS] == [4, 2, 3]
    assert {row.id for row in split.parts["test"]} == {"test/0", "test/1", "test/2"}
    assert (folder / "report.md").read_text(encoding="utf-8").strip() in printed


def test_make_split_refuses_an_existing_name(tmp_path, monkeypatch, capsys):
    folder, _ = make_tiny_split(tmp_path, monkeypatch, capsys)
    before = (folder / "split.json").read_bytes()
    with pytest.raises(SystemExit, match="new name"):
        make_tiny_split(tmp_path, monkeypatch, capsys, "--seed", "3")
    assert (folder / "split.json").read_bytes() == before


def test_make_split_marks_the_shown_items(tmp_path, monkeypatch, capsys):
    shown = tmp_path / "shown.txt"
    shown.write_text("train/2\n\ntest/1\n", encoding="utf-8")
    folder, _ = make_tiny_split(tmp_path, monkeypatch, capsys, "--shown", str(shown))
    split = splitfolder.read_split(folder)
    marked = {row.id: part for part in splitting.PARTS for row in split.parts[part] if row.shown}
    assert marked == {"train/2": "training", "test/1": "test"}


def test_make_split_does_not_stop_below_target(tmp_path, monkeypatch, capsys):
    write_mnist(tmp_path / "data", [0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2, 0, 1, 2])
    folder, printed = make_tiny_split(tmp_path, monkeypatch, capsys)
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "3 of 3 classes have fewer than 40 images in the test part: 0 (3), 1 (3), 2 (3)." in report
    assert "images (units unknown)" in report and report.strip() in printed


def test_make_split_target_option_changes_the_count(tmp_path, monkeypatch, capsys):
    write_mnist(tmp_path / "data", [0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2, 0, 1, 2])
    folder, _ = make_tiny_split(tmp_path, monkeypatch, capsys, "--target", "3")
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert json.loads((folder / "split.json").read_text(encoding="utf-8"))["target"] == 3
    assert "Every class has at least 3 images in the test part." in report
