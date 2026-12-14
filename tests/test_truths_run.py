"""Tests that a whole training run, and the test script's predictions, save what a dashboard scores a run from: for each kind
of task the model's answer and the truth of the same picture stand in one line of the run's predictions file."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("sklearn")
pytest.importorskip("scipy")

import data  # noqa: E402
import evaluation  # noqa: E402
import models  # noqa: E402
import paths  # noqa: E402
import rundata  # noqa: E402
import train  # noqa: E402
import trainformat  # noqa: E402
from synthetic import make_dataset, split_rows  # noqa: E402
from test_evaluation import stand_in, table  # noqa: E402
from test_train_format import args_for, quiet  # noqa: E402

SIDE = 28      # the pictures' width and height


class KnownPictures(torch.utils.data.Dataset):
    """The separable pictures of synthetic.py, with the true objects, number and areas of each."""

    def __init__(self, size=64):
        """Makes `size` pictures."""
        self.base = make_dataset(size)

    def __len__(self):
        """The number of pictures."""
        return len(self.base)

    def __getitem__(self, position):
        """A picture and its class."""
        return self.base[position]

    def truths(self, position):
        """One dot whose place depends on the picture, a number, and an area over the picture's upper half."""
        area = torch.zeros(SIDE, SIDE, dtype=torch.long)
        area[:SIDE // 2] = 1
        return {"objects": [{"x": position % SIDE, "y": 4, "cls": "dot"}], "distance": 2, "numbers": {"age": 20 + position},
                "areas": {"tissue": {"map": area, "classes": ["tumour"]}}}


def answering(batch):
    """Answers that are near the truth for the dot, and cover the left half of each picture as the area."""
    area = torch.zeros(SIDE, SIDE, dtype=torch.long)
    area[:, :SIDE // 2] = 1
    return [{"objects": [{"x": place, "y": 4.5, "cls": "dot", "score": 0.5 + place / 200}], "numbers": {"age": 30.0},
             "areas": {"tissue": area}} for place in range(len(batch))]


def known_run(tmp_path, monkeypatch, pictures, *extra):
    """Runs the template's training on the pictures with a model that has the method `answers`; returns the saved rows."""
    build = models.build_model

    def with_answers(name):
        """The architecture of that name, with the answers of `answering`."""
        model = build(name)
        model.answers = answering
        return model

    monkeypatch.setattr(models, "build_model", with_answers)
    train.run(args_for(tmp_path, *extra), pictures, pictures, quiet, rows=split_rows(pictures, pictures))
    return rundata.read_predictions(paths.run_dir("exp-001", "run-001", tmp_path) / "predictions" / "validation.model.jsonl.gz")


def test_a_training_run_saves_the_truth_beside_each_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(trainformat, "PREDICT_BATCH", 24)             # several batches, the last one short
    rows = known_run(tmp_path, monkeypatch, KnownPictures())
    assert len(rows) == 64 and {row["truth"] for row in rows} == {0, 1}
    assert sorted(row["truths"]["numbers"]["age"] for row in rows) == list(range(20, 84))
    half = SIDE * SIDE // 2
    for row in rows:
        assert row["truths"]["distance"] == 2 and row["truths"]["objects"][0]["x"] == (row["truths"]["numbers"]["age"] - 20) % SIDE
        assert row["answers"]["objects"][0]["x"] == (row["truths"]["numbers"]["age"] - 20) % 24    # the place in its batch
        assert row["overlaps"] == {"tissue": {"tumour": {"both": half // 2, "answer": half, "truth": half}}}


def test_a_data_set_without_truths_gives_the_same_file_as_before(tmp_path, monkeypatch):
    rows = known_run(tmp_path, monkeypatch, make_dataset(64))
    assert all(set(row) == {"item", "unit", "groups", "truth", "predictions", "answers"} for row in rows)


def test_chosen_pictures_keep_their_own_truth(monkeypatch):
    """The positions are those in the data set, not the places in the list of the chosen ones."""
    monkeypatch.setattr(trainformat, "PREDICT_BATCH", 2)
    model = models.build_model("mlp")
    model.answers = answering
    part = rundata.Part("d", "validation", "validation", tuple((f"d/{n:03d}", None) for n in range(64)), None, None, "s")
    rows = trainformat.predict(model, KnownPictures(), part, [40, 7, 63], 0.5, "cpu")
    assert [(row["item"], row["truths"]["numbers"]["age"]) for row in rows] == [("d/007", 27), ("d/040", 60), ("d/063", 83)]


@pytest.mark.parametrize("name, loader", [("test", "load_test_data"), ("validation", "load_training_data")])
def test_the_test_script_saves_the_truth_of_the_pictures_it_reads(tmp_path, monkeypatch, name, loader):
    """The validation part starts in the middle of the published file, so its places and its numbers differ."""
    stand_in(tmp_path)
    load = getattr(data, loader)

    class Aged(torch.utils.data.Dataset):
        """The stand-in's test pictures; the true number of each is ten times its class."""

        def __init__(self, base):
            """`base` is the data set below."""
            self.base = base

        def __len__(self):
            """The number of pictures."""
            return len(self.base)

        def __getitem__(self, position):
            """A picture and its class."""
            return self.base[position]

        def truths(self, position):
            """The true number."""
            return {"numbers": {"age": 10 * int(self.base[position][1])}}

    def aged(*args, **kwargs):
        """What the loader gives, with the true numbers; the training data comes as a pair of data sets."""
        found = load(*args, **kwargs)
        return tuple(map(Aged, found)) if isinstance(found, tuple) else Aged(found)

    monkeypatch.setattr(data, loader, aged)
    model = models.build_model("mlp").eval()
    model.answers = lambda batch: [{"numbers": {"age": 5}}] * len(batch)
    settings = table(name, batch_size=1)
    [part] = evaluation.describe(settings, tmp_path)
    rows = evaluation.predict(settings, model, part, lambda done, total: None, root=tmp_path)
    assert len(rows) == len(part.items) > 1 and len({row["truth"] for row in rows}) > 1
    assert all(row["truths"] == {"numbers": {"age": 10 * row["truth"]}} for row in rows)
