"""Tests that the notebooks' data cells read the split, show its report and print PASS for the whole-unit check.

The cells run as the notebooks hold them, on a stand-in MNIST of six training and four test images and a split folder
named mnist-v1 written beside it, with the display of the report caught instead of shown.

Reads: notebooks/01_helpers.ipynb (helper 1) and notebooks/02_pipeline.ipynb (the data cell and the checks before
training).
Writes or returns: nothing outside pytest's temporary folders.
Used by: pytest, as part of the template's test suite.
"""
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
matplotlib = pytest.importorskip("matplotlib")

import checks  # noqa: E402
import data  # noqa: E402
import models  # noqa: E402
import paths  # noqa: E402
from synthetic import make_split_folder  # noqa: E402
from test_data_modes import stored_mnist  # noqa: E402

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
WHOLE_UNITS = "PASS  every unit in one part"


def code_cell(notebook, marker):
    """Returns the source of the notebook's one code cell that contains `marker`."""
    cells = json.loads((NOTEBOOKS / notebook).read_text(encoding="utf-8"))["cells"]
    (source,) = ["".join(c["source"]) for c in cells if c["cell_type"] == "code" and marker in "".join(c["source"])]
    return source


def setting_up(tmp_path):
    """Writes the stand-in MNIST and the split mnist-v1 below `tmp_path`; returns the names the setup cells define,
    with print and display caught in the lists "printed" and "shown"."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stored_mnist(tmp_path / "data")
    make_split_folder(tmp_path, name="mnist-v1", train=4, val=2, test=4)
    printed, shown = [], []
    return {"os": os, "torch": torch, "plt": plt, "checks": checks, "data": data, "models": models, "paths": paths,
            "DATA_DIR": tmp_path / "data", "DATA_MODE": "store", "SPLIT": "mnist-v1", "ARTIFACTS": tmp_path,
            "SEED": 0, "FIG_DIR": str(tmp_path), "device": torch.device("cpu"), "Markdown": lambda text: text,
            "display": shown.append, "print": lambda *values, **kwargs: printed.append(" ".join(map(str, values))),
            "printed": printed, "shown": shown}


def test_helper_1_shows_the_report_and_prints_pass_for_whole_units(tmp_path):
    space = setting_up(tmp_path)
    exec(compile(code_cell("01_helpers.ipynb", "# @title Helper 1:"), "helper 1", "exec"), space)
    report = (tmp_path / "data" / "MNIST" / "splits" / "mnist-v1" / "report.md").read_text(encoding="utf-8")
    assert space["shown"] == [report]
    assert space["printed"][-1].startswith(WHOLE_UNITS)
    assert (len(space["train_set"]), len(space["val_set"])) == (4, 2)   # the limits are above the parts' sizes


def test_pipeline_data_cell_reads_the_limits_and_the_checks_start_with_whole_units(tmp_path):
    space = setting_up(tmp_path)
    space.update(TRAIN_LIMIT=3, VAL_LIMIT=0, AUGMENT=False, MODEL="mlp", BATCH_SIZE=2)
    exec(compile(code_cell("02_pipeline.ipynb", "# @title Load the images"), "data cell", "exec"), space)
    assert (len(space["train_set"]), len(space["val_set"])) == (3, 2)
    assert len(space["shown"]) == 1 and space["shown"][0].startswith("#")
    exec(compile(code_cell("02_pipeline.ipynb", "# @title Checks before training"), "checks cell", "exec"), space)
    assert any(line.startswith(WHOLE_UNITS) for line in space["printed"])
    space["plt"].close("all")
