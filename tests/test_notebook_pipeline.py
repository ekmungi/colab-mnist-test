"""Tests that the pipeline notebook ends training by the written rules of train.py, and shows unmeasured epochs blank.

The notebook's training cell builds the stopping rule with the code train.py uses, from settings with the script's
starting values, and passes val_every to trainer.fit; its table and its charts show only the epochs that exist, with
no validation numbers for an epoch that was not measured.

Reads: notebooks/02_pipeline.ipynb (its setup, training and plot cells) and train.py's starting values.
Writes or returns: nothing outside pytest's temporary folders.
Used by: pytest, as part of the template's test suite.
"""
import ast
import json
import os
import time
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
matplotlib = pytest.importorskip("matplotlib")

import models  # noqa: E402
import runresult  # noqa: E402
import train  # noqa: E402
import trainer  # noqa: E402
from synthetic import make_dataset  # noqa: E402
from torch.utils.data import TensorDataset  # noqa: E402
from train_settings import settings_file  # noqa: E402

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "02_pipeline.ipynb"
RULES = {"WATCH": "watch", "WAIT": "wait", "MIN_CHANGE": "min_change", "VAL_EVERY": "val_every"}   # notebook: script


def code_cell(marker):
    """Returns the source of the notebook's one code cell that contains `marker`."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    (source,) = ["".join(c["source"]) for c in cells if c["cell_type"] == "code" and marker in "".join(c["source"])]
    return source


def run_cells(tmp_path, train_set, val_set, **settings):
    """Runs the training cell and then the plot cell on the given sets; returns the table rows the training cell printed.

    Each row is a list of its five columns as text, so an unmeasured epoch has two empty validation columns.
    """
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    space = {"torch": torch, "time": time, "os": os, "types": types, "plt": plt, "models": models, "trainer": trainer,
             "runresult": runresult, "train_set": train_set, "val_set": val_set, "device": torch.device("cpu"),
             "MODEL": "mlp", "BATCH_SIZE": 16, "LR": 1e-3, "SEED": 0, "WATCH": "val_loss", "WAIT": 5,
             "MIN_CHANGE": 0.0, "VAL_EVERY": 1, "FIG_DIR": str(tmp_path), **settings}
    printed = []
    space["print"] = lambda *values, **kwargs: printed.append(" ".join(str(value) for value in values))
    exec(compile(code_cell("trainer.fit("), "training cell", "exec"), space)
    exec(compile(code_cell("3_curves.png"), "plot cell", "exec"), space)
    plt.close("all")
    assert (tmp_path / "3_curves.png").is_file()
    rows = [[column.strip() for column in line.split("|")] for line in printed if line[:5].strip().isdigit()]
    return rows, printed, space


def test_the_notebook_starts_from_the_rule_settings_of_the_training_script(tmp_path):
    tree = ast.parse(code_cell("FIG_DIR = paths.figure_dir("))
    found = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.walk(tree)
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in RULES}
    defaults = train.parse_args(["--spec", settings_file(tmp_path)])
    assert found == {name: getattr(defaults, key) for name, key in RULES.items()}


def test_an_epoch_without_validation_has_blank_validation_columns(tmp_path):
    data = make_dataset(64)
    rows, printed, _ = run_cells(tmp_path, data, data, EPOCHS=4, VAL_EVERY=2)
    assert [row[0] for row in rows] == ["1", "2", "3", "4"]
    assert [bool(row[3]) and bool(row[4]) for row in rows] == [False, True, False, True]   # epochs 1 and 3 unmeasured
    assert all(row[1] and row[2] for row in rows)                                          # every epoch has its training numbers
    assert any("maximum epochs" in line for line in printed)


def test_the_wait_ends_the_notebook_run_as_it_ends_the_script(tmp_path):
    images, labels = make_dataset(64).tensors
    rising = TensorDataset(images, 1 - labels)   # swapped labels: the validation loss rises, so the first stays best
    rows, printed, space = run_cells(tmp_path, TensorDataset(images, labels), rising, EPOCHS=10, WAIT=2)
    assert [row[0] for row in rows] == ["1", "2", "3"] and space["reason"] == "no improvement"
    assert any("no improvement" in line for line in printed)
