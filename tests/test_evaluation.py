"""Tests for evaluation.py, the MNIST version of the file the test script calls.

It describes the data parts from their split without opening an image, loads a kept model file, predicts one row per
item with the confident predictions only and the unit key of each item, and scores the rows with scoring.py.
"""
import datetime
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import evaluation  # noqa: E402
import models  # noqa: E402
import rundata  # noqa: E402
import splitfolder  # noqa: E402
from synthetic import make_split_folder  # noqa: E402
from test_data_modes import stored_mnist  # noqa: E402  (a stand-in MNIST of 6 training and 4 test images)

# The chances the stand-in model gives every image: labels 0 to 4 are at or above 0.01, labels 5 to 9 below it.
CHANCES = (0.6, 0.3, 0.05, 0.02, 0.012, 0.009, 0.004, 0.003, 0.001, 0.001)


class FixedChances(torch.nn.Module):
    """A stand-in model that answers every image with the same chances, CHANCES."""

    def __init__(self):
        """Holds the logarithms of CHANCES as the model's only parameter."""
        super().__init__()
        self.logits = torch.nn.Parameter(torch.log(torch.tensor(CHANCES)))

    def forward(self, x):
        """Returns the same logits for every image in the batch."""
        return self.logits.expand(x.shape[0], -1)


def table(*parts, **settings):
    """Returns an [evaluate] table of a test run on the given parts of the split "test-split" of MNIST."""
    return {"role": "test", "data": [{"dataset": "MNIST", "split": "test-split", "part": part}
                                     for part in parts or ("test",)], **settings}


def stand_in(tmp_path, unit=None):
    """Writes the stand-in MNIST and its split "test-split": 4 training, 2 validation and 4 test images."""
    stored_mnist(tmp_path / "data")
    return make_split_folder(tmp_path, train=4, val=2, test=4, unit=unit)


def keys(prefix, numbers):
    """Returns the (item key, unit key) pairs of MNIST items <prefix>/<n>; MNIST units cannot be identified."""
    return tuple((rundata.item_key("MNIST", f"{prefix}/{n}"), None) for n in numbers)


def test_describe_opens_no_image(tmp_path, monkeypatch):
    stand_in(tmp_path)
    from torchvision import datasets

    def no_images(*args, **kwargs):
        """Fails the test, because describe must not open the images."""
        raise AssertionError("describe opened the images")
    monkeypatch.setattr(datasets, "MNIST", no_images)
    [part] = evaluation.describe(table("test"), tmp_path)
    assert (part.dataset, part.part, part.role, part.unit_kind) == ("MNIST", "test", "test", "cannot be identified")
    assert part.items == keys("test", range(4))
    assert part.version == rundata.dataset_version(tmp_path / "data" / "MNIST" / "source.md") is not None
    assert part.entry()["units"] is None and part.split == "test-split"


def test_describe_reads_the_split_part(tmp_path):
    stand_in(tmp_path)
    [part] = evaluation.describe({**table("validation"), "role": "validation"}, tmp_path)
    assert (part.part, part.role, part.items) == ("validation", "validation", keys("train", (4, 5)))
    assert part.entry()["split"] == "test-split"


def test_describe_refuses_a_changed_part_file(tmp_path):
    folder = stand_in(tmp_path)
    (folder / "test.tsv").write_bytes((folder / "test.tsv").read_bytes() + b"test/9\t\t0=1\tno\t\n")
    with pytest.raises(SystemExit, match="checksum"):
        evaluation.describe(table("test"), tmp_path)


def test_entry_without_split_is_refused_by_evaluation(tmp_path):
    stand_in(tmp_path)
    with pytest.raises(SystemExit, match="names no split"):
        evaluation.describe({"role": "test", "data": [{"dataset": "MNIST", "part": "test"}]}, tmp_path)


@pytest.mark.parametrize("part, table_role", [("test", "validation"), ("validation", "test")])
def test_each_part_keeps_its_own_role_whatever_the_table_says(tmp_path, part, table_role):
    stand_in(tmp_path)
    [described] = evaluation.describe({**table(part), "role": table_role}, tmp_path)
    assert described.role == part   # the test part is test data only, so the test script can refuse the mismatch


@pytest.mark.parametrize("entry, word", [({"dataset": "CIFAR-10", "split": "s", "part": "test"}, "CIFAR-10"),
                                         ({"dataset": "MNIST", "split": "s", "part": "training"}, "training")])
def test_describe_refuses_a_dataset_or_part_it_does_not_know(tmp_path, entry, word):
    with pytest.raises(SystemExit, match=word):
        evaluation.describe({"role": "test", "data": [entry]}, tmp_path)


def test_predict_keeps_only_confident_predictions(tmp_path):
    stand_in(tmp_path)
    settings = table("test", groups=["2"])
    [part] = evaluation.describe(settings, tmp_path)
    progress = []
    rows = evaluation.predict(settings, FixedChances(), part, lambda done, total: progress.append((done, total)),
                              root=tmp_path)
    assert [row["item"] for row in rows] == sorted(key for key, _ in part.items)
    truths = {rundata.item_key("MNIST", f"test/{n}"): n for n in range(4)}  # the stand-in's test labels are 0, 1, 2, 3
    for row in rows:
        assert row["truth"] == truths[row["item"]] and type(row["truth"]) is int and row["unit"] is None
        assert row["groups"] == (["2"] if row["truth"] == 2 else [])
        assert [p["label"] for p in row["predictions"]] == [0, 1, 2, 3, 4]  # 0.009 and below are left out
        assert all(math.isclose(p["confidence"], CHANCES[p["label"]], rel_tol=1e-5) for p in row["predictions"])
    assert progress[-1] == (4, 4)


def test_predict_uses_the_confidence_limit_of_the_settings(tmp_path):
    stand_in(tmp_path)
    settings = table("test", confidence_limit=0.25)
    [part] = evaluation.describe(settings, tmp_path)
    rows = evaluation.predict(settings, FixedChances(), part, lambda done, total: None, root=tmp_path)
    assert {tuple(p["label"] for p in row["predictions"]) for row in rows} == {(0, 1)}


def test_prediction_rows_carry_unit_keys(tmp_path):
    plates = {"test/0": "plate-a", "test/1": "plate-b", "test/2": "plate-b", "test/3": "plate-c"}
    stand_in(tmp_path, unit=lambda item_id: plates.get(item_id, f"own-{item_id}"))
    [part] = evaluation.describe(table("test"), tmp_path)
    assert part.unit_kind == evaluation.UNIT_KIND and part.entry()["units"] == 3
    rows = evaluation.predict(table("test"), FixedChances(), part, lambda done, total: None, root=tmp_path)
    expected = {rundata.item_key("MNIST", item): rundata.unit_key("MNIST", plate) for item, plate in plates.items()}
    assert {row["item"]: row["unit"] for row in rows} == expected


def test_predict_refuses_a_part_whose_items_changed(tmp_path):
    stand_in(tmp_path)
    [part] = evaluation.describe(table("test"), tmp_path)
    other = rundata.Part(part.dataset, part.part, part.role, part.items[:3], part.unit_kind, part.version, part.split)
    with pytest.raises(SystemExit, match="changed after it was described"):
        evaluation.predict(table("test"), FixedChances(), other, lambda done, total: None, root=tmp_path)


def test_predict_refuses_a_part_of_two_published_files(tmp_path):
    stored_mnist(tmp_path / "data")
    rows = {"training": (splitfolder.SplitRow("train/0", None, {"0": 1}, False, None),),
            "validation": (splitfolder.SplitRow("train/1", None, {"1": 1}, False, None),),
            "test": (splitfolder.SplitRow("test/0", None, {"0": 1}, False, None),
                     splitfolder.SplitRow("train/2", None, {"1": 1}, False, None))}
    split = splitfolder.Split("MNIST", "test-split", "supplied", None, 40, datetime.date(2026, 12, 12), 4, rows)
    splitfolder.write_split(tmp_path / "data" / "MNIST" / "splits", split, "# report\n")
    [part] = evaluation.describe(table("test"), tmp_path)
    with pytest.raises(SystemExit, match="one published MNIST file"):
        evaluation.predict(table("test"), FixedChances(), part, lambda done, total: None, root=tmp_path)


def test_load_model_reads_a_file_of_weights_only(tmp_path):
    torch.manual_seed(1)
    trained = models.build_model("mlp")
    torch.save(trained.state_dict(), tmp_path / "best.pt")
    model = evaluation.load_model({"name": "net-1", "architecture": "mlp", "file": "best.pt"}, tmp_path, "cpu")
    assert not model.training
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), trained.state_dict().values()))
    with pytest.raises(SystemExit, match="resnet"):
        evaluation.load_model({"name": "net-2", "architecture": "resnet", "file": "best.pt"}, tmp_path, "cpu")


def row(n, truth, answer):
    """Returns a saved row of item test/<n> whose only prediction is `answer`."""
    return {"item": rundata.item_key("MNIST", f"test/{n}"), "unit": None, "groups": [], "truth": truth,
            "predictions": [{"label": answer, "confidence": 0.9}]}


def test_score_gives_each_models_results_the_mean_and_the_confusion_matrices():
    pytest.importorskip("sklearn")
    pytest.importorskip("scipy")
    part = rundata.Part("MNIST", "test", "test", keys("test", range(4)), "cannot be identified", None)
    good = [row(0, 0, 0), row(1, 1, 1), row(2, 0, 0), row(3, 1, 1)]
    poor = [row(0, 0, 0), row(1, 1, 0), row(2, 0, 0), row(3, 1, 0)]
    scored = evaluation.score({"seed": 0}, {"net-1": good, "net-2": poor}, part)
    accuracy = {r["model"]: r["value"] for r in scored["results"] if (r["name"], r["group"]) == ("accuracy", "all")}
    assert accuracy == {"net-1": 1.0, "net-2": 0.5, "mean": 0.75}
    assert {r["role"] for r in scored["results"]} == {"test"}
    assert [(c["model"], c["counts"]) for c in scored["confusion"]] == [("net-1", [[2, 0], [0, 2]]),
                                                                        ("net-2", [[2, 0], [2, 0]])]
    single = evaluation.score({"seed": 0}, {"net-1": good}, part)
    assert "mean" not in {r["model"] for r in single["results"]} and len(single["confusion"]) == 1
