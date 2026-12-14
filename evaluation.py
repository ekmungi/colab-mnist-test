"""The MNIST version of the evaluation file: what the test script calls to describe, predict and score a data part.

A project writes this file for its own data and model, and run_eval.py stays the same. It describes the data parts
named in the settings from the part files of their split, loads a kept model file, predicts one row per item, and
scores the rows with scoring.py. Each [[evaluate.data]] entry names a dataset, a split and a part, and the part's
items are the rows of that part file of the split, so a test run reads exactly the images the split put in its test
part. MNIST item ids are "train/<n>" and "test/<n>", numbered from 0 within each published file, so an id is unique
across the whole dataset. Each row's unit from the split becomes the unit key of the item and of its prediction row,
so the intervals resample whole units; MNIST does not say which source an image comes from, so its split has no
units and every unit key is None.

Reads: the [evaluate] table of the settings file (data, confidence_limit, batch_size, seed, groups), the named part
file of each split through splitfolder.py, the images themselves (predict) through data.py, and a model file holding
the weights only, as best.pt and final.pt do.
Writes or returns: rundata.Part objects, a model ready to predict, rows of predictions, and the results with the
confusion matrices. Nothing is written to disk.
Used by: run_eval.py, and tests/test_evaluation.py.
"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

import data
import models
import paths
import runanswers
import rundata
import runtruths
import splitfolder

UNIT_KIND = data.UNIT_KIND          # the project's word for a unit; a part with an item of unknown unit says so instead
CONFIDENCE_LIMIT = 0.01             # predictions less confident than this are not saved, unless the settings say otherwise
BATCH_SIZE = 1000                   # images per batch when predicting, unless the settings say otherwise
PARTS = ("test", "validation")       # the part files of a split that a test or evaluation run may read
# The role of each part, whatever the table says: the test script refuses a part whose role differs from the table's,
# so the test file is read only in a test run, where the reading is counted.
ROLE_OF = {"test": "test", "validation": "validation"}


def _check_entry(entry):
    """Returns (dataset, split, part) of one [[evaluate.data]] entry.

    Raises SystemExit for a dataset or part not known here, and for an entry that names no split.
    """
    dataset, split, part = entry.get("dataset"), entry.get("split"), entry.get("part")
    if dataset != data.MNIST_NAME:
        raise SystemExit(f"evaluation.py describes the dataset {data.MNIST_NAME!r} only, not {dataset!r}")
    if part not in PARTS:
        raise SystemExit(f"evaluation.py reads the split parts {list(PARTS)}, not {part!r}")
    if not isinstance(split, str):
        raise SystemExit(f"the [[evaluate.data]] entry of the {dataset} part {part!r} names no split. Write the name "
                         f'of the split folder its items come from, as split = "mnist-v1".')
    return dataset, split, part


def _rows(root, dataset, split, part):
    """Returns the rows of one part file of a split, after its checksum is checked; refuses one that cannot be read."""
    try:
        return splitfolder.read_part(paths.split_dir(root, dataset, split), part)
    except ValueError as problem:   # a missing or changed split, or a split name that is not one folder name
        raise SystemExit(f"the {part} part of the split {split!r} cannot be read: {problem}") from problem


def _items(dataset, rows):
    """Returns the (item key, unit key) pairs of a part's rows, with the unit keys of data.unit_keys."""
    return tuple(zip((rundata.item_key(dataset, row.id) for row in rows), data.unit_keys(dataset, rows)))


def _file_numbers(rows, part):
    """Returns (file, numbers): the published file that holds a part's images ("test" or "train") and their numbers.

    Raises SystemExit when the part is empty or its ids are not all <file>/<n> of one file, giving a count.
    """
    pieces = [row.id.partition("/") for row in rows]
    files = {head for head, _, _ in pieces}
    numbers = [int(number) for _, _, number in pieces if number.isdigit()]
    if len(files) != 1 or not files <= {"test", "train"} or len(numbers) != len(rows):
        raise SystemExit(f"the {len(rows)} items of the {part} part are not all images of one published MNIST file "
                         f"(ids test/<n> or train/<n>), so evaluation.py cannot load them")
    return files.pop(), numbers


def describe(table, root):
    """Returns one rundata.Part per entry of table["data"], in the order given, without opening an image.

    Args:
        table: the [evaluate] table; each entry of its "data" list names a dataset ("MNIST"), a split (the folder
            data/MNIST/splits/<split>) and a part of it ("test" or "validation").
        root: the artifacts folder, whose data/MNIST holds the dataset, its source.md and its splits.

    Each part gets its own role from ROLE_OF, not the table's role: the part "test" is test data and "validation"
    is validation data, so the test script refuses a validation run on the test part before it reads anything.
    Only the named part file is opened, after its checksum is checked. Raises SystemExit for a dataset or a part this
    file does not know, an entry without a split, and a part file that is missing or changed.
    """
    data_dir = paths.data_dir(root)
    parts = []
    for entry in table["data"]:
        dataset, split, part = _check_entry(entry)
        rows = _rows(root, dataset, split, part)
        version = rundata.dataset_version(data_dir / dataset / "source.md")
        parts.append(rundata.Part(dataset, part, ROLE_OF[part], _items(dataset, rows), data.unit_kind(rows), version,
                                  split))
    return parts


def load_model(entry, folder, device):
    """Returns the model a [[evaluate.models]] entry names, with the weights of its file, on `device`, ready to predict.

    Args:
        entry: the model's entry; "architecture" is a name from models.MODEL_NAMES and "file" the weights file.
        folder: the folder that holds the file, such as the training run's folder.
        device: where the model runs.

    The file holds the weights only, as train.py writes best.pt and final.pt; weights_only=True refuses a file that
    would run code. The test script has checked the file's checksum before. Raises SystemExit for an unknown architecture.
    """
    if entry.get("architecture") not in models.MODEL_NAMES:
        raise SystemExit(f"architecture {entry.get('architecture')!r} of model {entry.get('name')!r} is not one of "
                         f"{list(models.MODEL_NAMES)}")
    model = models.build_model(entry["architecture"])
    model.load_state_dict(torch.load(Path(folder) / entry["file"], map_location=device, weights_only=True))
    return model.to(device).eval()


def _row(keys, truth, chances, limit, groups):
    """Returns the saved row of one item: its keys, the named groups it belongs to, the truth and the confident predictions.

    `keys` is the item's (item key, unit key). A group named after a digit holds the images of that digit, the only
    subgroups MNIST has.
    """
    return {"item": keys[0], "unit": keys[1],
            "groups": [group for group in groups if group == str(truth)], "truth": int(truth),
            "predictions": [{"label": label, "confidence": chance} for label, chance in enumerate(chances) if chance >= limit]}


def predict(table, model, part, progress, *, root=None):
    """Returns one row per item of `part`, sorted by item key, with every prediction at or above the confidence limit,
    and with what the model gives beside its classes under `answers` when it has that method (runanswers.py),
    with the true values the data set gives for the same things (runtruths.py).

    Args:
        table: the [evaluate] table; confidence_limit (0.01), batch_size (1000) and groups are read from it.
        model: a model that returns one score per class; its training or evaluation mode is the same afterwards.
        part: a rundata.Part from describe; its split's part file is read again and must hold the same items.
        progress: called as progress(done, total) after each batch.
        root: the artifacts folder; None means paths.artifact_root().

    Raises SystemExit when the items differ from the part's, because the data changed after it was described, and when
    the part's images are not all in one published file.
    """
    # 1. Read the part's rows from its split again, check them, and load the images of the file that holds them
    dataset, split, name = _check_entry({"dataset": part.dataset, "split": part.split, "part": part.part})
    rows = _rows(root, dataset, split, name)
    items = _items(dataset, rows)
    if rundata.fingerprint(key for key, _ in items) != rundata.fingerprint(key for key, _ in part.items):
        raise SystemExit(f"the items of the part {name!r} changed after it was described; start the run again")
    file, numbers = _file_numbers(rows, name)
    data_dir = paths.data_dir(root)
    images = data.load_test_data(data_dir) if file == "test" else data.load_training_data(data_dir)[1]
    loader = DataLoader(Subset(images, numbers), batch_size=table.get("batch_size", BATCH_SIZE))  # in the rows' order
    # 2. Predict batch by batch, keeping the predictions at or above the limit
    limit, groups = table.get("confidence_limit", CONFIDENCE_LIMIT), list(table.get("groups", []))
    device, was_training = next(model.parameters()).device, model.training
    found = []
    model.eval()
    try:
        with torch.no_grad():  # predicting needs no gradients, which saves memory and time
            for batch, labels in loader:
                batch, start = batch.to(device), len(found)
                chances = torch.softmax(model(batch), dim=1).cpu().tolist()
                saved = [_row(keys, truth, row_chances, limit, groups) for keys, truth, row_chances
                         in zip(items[start:], labels.tolist(), chances)]
                found += runtruths.joined(runanswers.joined(saved, runanswers.given(model, batch)), images, numbers[start:])
                progress(len(found), len(numbers))
    finally:
        model.train(was_training)
    # 3. Sort by key, so the rows never rank the images
    return sorted(found, key=lambda row: row["item"])


def score(table, rows_by_model, part):
    """Returns {"results": [...], "confusion": [...]} for one part: each model's results, the mean over the models
    when there are several, and each model's confusion matrix.

    Args:
        table: the [evaluate] table; seed (the run's seed for the resampling) and groups are read from it.
        rows_by_model: the rows of each model, by model name, as predict returns them or the predictions file holds them.
        part: the rundata.Part the rows belong to; it gives the role and the kind of unit.

    scoring.py needs scikit-learn and SciPy, so it is imported here only, and the test script's refusals work without them.
    """
    import scoring

    role, groups, seed = part.role, list(table.get("groups", [])), table.get("seed", 0)
    found = [result for name, rows in rows_by_model.items()
             for result in scoring.results(rows, role=role, model=name, groups=groups, unit_kind=part.unit_kind, seed=seed)]
    if len(rows_by_model) > 1:
        found = found + scoring.mean_results(rows_by_model, role=role, groups=groups, unit_kind=part.unit_kind, seed=seed)
    confusion = [scoring.confusion(rows, role, name) for name, rows in rows_by_model.items()]
    return {"results": found, "confusion": confusion}
