"""The run format of a training run: its run.json at the start, and the scores and metrics.json of its kept model.

A training run describes its data from the rows of the split it read: each row's item id gives the item key and its
unit id the unit key, so a split that knows its plates or micrographs passes them to items.jsonl, the predictions and
the intervals. MNIST does not say which source an image comes from, so its units cannot be identified. Before a run
starts, the split named in [data] split must be a folder with its report, and the old [train] settings train_size and
val_size are refused, because the split decides the parts. After training, the kept model is scored once on the
validation data and once on a sample of the training data (train_score_items, 5,000 to start with, drawn with the
run's seed). The validation predictions are saved first and scored from the file; the training data gets no
predictions file. metrics.json is checked before it is written, so a problem in the results makes the run a failed
one.

Reads: the settings file's task and [data] split, train.py's settings, the rows of the split and the training and
validation datasets, the dataset's source.md (for its version), whether the split folder holds split.json and
report.md, and the kept model.
Writes or returns: the split folder's path, the parts and the run.json of a training run, the rows of predictions,
predictions/validation.model.jsonl.gz, the results with their confusion matrices, and the metrics.json document;
refusals as SystemExit naming the setting.
Used by: train.py, and tests/test_train_format.py, test_train_split.py and test_parity.py.
"""
import numbers

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import data
import paths
import runanswers
import rundata
import runformat
import runlib
import runmaps
import runstart
import runtruths
import splitfolder

MODEL = "model"                        # the name of the one model a training run produces
OLD_SIZES = ("train_size", "val_size")  # [train] settings of 3.42 and before; the split now decides the parts
HEADLINES = ("accuracy", "macro_f1")   # the scores of scoring.py that can be the headline
PREDICT_BATCH = 1000                   # images per batch when the kept model is scored
EPOCH_MEASURES = [{"name": "train_loss", "role": "training", "better": "lower"},
                  {"name": "val_loss", "role": "validation", "better": "lower"},
                  {"name": "val_acc", "role": "validation", "better": "higher"}]


def check_settings(args):
    """Refuses a headline that is not scored, a confidence limit outside 0 to 1, or a training sample below one item."""
    if args.headline not in HEADLINES:
        raise SystemExit(f"headline = {args.headline!r} must be one of {', '.join(HEADLINES)}")
    limit = args.confidence_limit
    if isinstance(limit, bool) or not isinstance(limit, numbers.Real) or not 0 <= limit < 1:
        raise SystemExit(f"confidence_limit = {limit!r} must be a number from 0 up to, but not including, 1")
    if isinstance(args.train_score_items, bool) or not isinstance(args.train_score_items, int) or args.train_score_items < 1:
        raise SystemExit(f"train_score_items = {args.train_score_items!r} must be a whole number of at least 1")


def read_task(spec_path):
    """Returns the task named in the settings file's [experiment] table; refuses a file without one."""
    task = runlib.load_spec(spec_path).get("experiment", {}).get("task")
    if not isinstance(task, str) or not task.strip():
        raise SystemExit(f"{spec_path} has no task in [experiment]. Name the task, for example "
                         f'task = "digit recognition", because run.json records it.')
    return task


def refuse_old_sizes(table):
    """Refuses a [train] table that still sets train_size or val_size, which the split replaced.

    `table` is the [train] table with its keys written with underscores. Raises SystemExit naming the setting.
    """
    old = [name for name in OLD_SIZES if name in table]
    if old:
        raise SystemExit(f"[train] {' and '.join(old)} can no longer be set: the split decides which images are in the "
                         f"training and validation parts. Remove {'them' if len(old) > 1 else 'it'}; for a short run, "
                         f"train_limit and val_limit take a seeded subset of a part.")


def spec_split(spec):
    """Returns the split name in the specification's [data] table, or None when it names none."""
    table = spec.get("data", {})
    split = table.get("split") if isinstance(table, dict) else None
    return split if isinstance(split, str) else None


def split_folder(root, dataset, name):
    """Returns the folder of the split `name` of `dataset`, after checking that it holds split.json and report.md.

    Raises SystemExit, before the run writes anything, when no split is named, when the folder is missing, and when
    its report is missing, because the report must exist before the first training run.
    """
    if name is None:
        raise SystemExit("the specification's [data] split names no split. Make one with `python make_split.py --name "
                         "<name>` and write its name as [data] split, or pass --split <name>.")
    try:
        folder = paths.split_dir(root, dataset, name)
    except ValueError as problem:
        raise SystemExit(f"[data] split: {problem}") from problem
    if not (folder / splitfolder.SPLIT_FILE).is_file():
        raise SystemExit(f"the split {name!r} of {dataset} does not exist at {folder}. Make it with `python "
                         f"make_split.py --name {name}`, which writes the folder and its report.")
    if not (folder / splitfolder.REPORT_FILE).is_file():
        raise SystemExit(f"the split {name!r} at {folder} has no {splitfolder.REPORT_FILE}, so its report was never "
                         f"read. Make the split again under a new name with `python make_split.py --name <new name>`.")
    return folder


def describe(train_rows, val_rows, split_name, root, dataset=data.MNIST_NAME):
    """Returns (training part, validation part) as rundata.Part objects, from the split's rows.

    Each row gives its item key and its unit key from data.unit_keys. `split_name` is recorded in each part, or None
    for rows that come from no split folder.
    """
    version = rundata.dataset_version(paths.data_dir(root) / dataset / "source.md")

    def part(name, role, rows):
        """Returns one part with the item and unit keys of its rows."""
        items = tuple(zip((rundata.item_key(dataset, row.id) for row in rows), data.unit_keys(dataset, rows)))
        return rundata.Part(dataset, name, role, items, data.unit_kind(rows), version, split_name)

    return part("train", "training", train_rows), part("validation", "validation", val_rows)


def limit_notes(args, train_rows, val_rows):
    """Returns a log line for each limit above the size of its part, which therefore took the whole part."""
    found = (("--train-limit", args.train_limit, "training", train_rows),
             ("--val-limit", args.val_limit, "validation", val_rows))
    return [f"{option} {limit} is above the {len(rows)} items of the {part} part, so the whole part is used"
            for option, limit, part, rows in found if len(rows) < limit]


def build_run(args, task, parts, started, uncommitted):
    """Returns the run.json of a training run: its data parts, their shared items, the headline and the epoch measures."""
    training, validation = parts
    return {
        "format": runformat.FORMAT, "project": paths.PROJECT, "task": task, "experiment": args.exp, "run": args.run_id,
        "kind": "training", "started": started, "uncommitted_changes": uncommitted,
        "models": [{"name": MODEL, "architecture": args.model, "run": None, "source": None, "file": None, "sha256": None}],
        "data": {"training": [training.entry()], "validation": [validation.entry()], "test": []},
        "overlap": [{"model": MODEL, "role": "training and validation", **rundata.overlap(training, validation)}],
        "headline": {"name": args.headline, "role": "validation", "group": "all"},
        "confidence_limit": args.confidence_limit, "groups": [], "targets": [], "cutoffs": [],
        "epoch_measures": EPOCH_MEASURES,
    }


def checkpoint_step(path):
    """Returns the step in a checkpoint's file name, or 0 when there is no checkpoint."""
    match = runlib.CHECKPOINT_PATTERN.match(path.name) if path is not None else None
    return int(match.group(1)) if match else 0


def sample(count, wanted, seed):
    """Returns the sorted positions of `wanted` of `count` items drawn with the seed, or every position when fewer."""
    if count <= wanted:
        return list(range(count))
    return sorted(np.random.default_rng(seed).choice(count, wanted, replace=False).tolist())


def predict(model, images, part, positions, limit, device, answers=True):
    """Returns one row per item at `positions` of `images`, sorted by key, with every prediction at or above `limit`,
    and with what the model gives beside its classes under `answers` when it has that method (runanswers.py) and
    `answers` is true, with the true values the data set gives for the same things (runtruths.py); a caller that only
    scores the rows asks for none."""
    # 1. The item and unit keys of the chosen items, in the order the loader gives their images
    keys = [part.items[position][0] for position in positions]
    units, places = [part.items[position][1] for position in positions], list(positions)
    loader = DataLoader(Subset(images, places), batch_size=PREDICT_BATCH)
    rows, was_training = [], model.training
    # 2. Predict in evaluation mode, keeping each label whose chance reaches the limit; then restore the mode
    model.eval()
    try:
        with torch.no_grad():  # scoring needs no gradients, which saves memory and time
            for batch, labels in loader:
                batch, start = batch.to(device), len(rows)
                chances = torch.softmax(model(batch), dim=1).cpu().tolist()
                found = runanswers.joined(
                    [{"item": keys[start + n], "unit": units[start + n], "groups": [], "truth": int(truth),
                      "predictions": [{"label": label, "confidence": chance}
                                      for label, chance in enumerate(row) if chance >= limit]}
                     for n, (truth, row) in enumerate(zip(labels.tolist(), chances))],
                    runanswers.given(model, batch) if answers else None)
                rows += runtruths.joined(found, images, places[start:])
    finally:
        model.train(was_training)
    return sorted(rows, key=lambda row: row["item"])


def score(model, train_images, val_images, parts, args, device, run_dir):
    """Scores the kept model on the validation data and a training sample; returns {"results", "confusion"}.

    The validation rows are written to predictions/validation.model.jsonl.gz first and read back, so the scores come
    from the saved rows. scoring.py needs scikit-learn and SciPy, so it is imported here only.
    """
    import scoring

    # 1. Save the validation predictions and read them back; predict the seeded training sample in memory
    training, validation = parts
    path = run_dir / "predictions" / f"validation.{MODEL}.jsonl.gz"
    runmaps.write_predictions(path, predict(model, val_images, validation, range(len(validation.items)),
                                            args.confidence_limit, device))
    chosen = sample(len(training.items), args.train_score_items, args.seed)
    found = {"validation": rundata.read_predictions(path),
             "training": predict(model, train_images, training, chosen, args.confidence_limit, device, answers=False)}
    # 2. Score each role that has rows, with its confusion matrix
    results, confusion = [], []
    kinds = {"validation": validation.unit_kind, "training": training.unit_kind}
    for role, rows in found.items():
        if rows:
            results += scoring.results(rows, role=role, model=MODEL, groups=[], unit_kind=kinds[role], seed=args.seed)
            confusion.append(scoring.confusion(rows, role, MODEL))
    return {"results": results, "confusion": confusion}


def build_metrics(run, *, reason, seconds, state, kept, scores):
    """Returns the metrics.json of a training run after checking it; raises ValueError naming each problem."""
    metrics = {"format": runformat.FORMAT, "status": "finished", "reason": reason, "ended": runstart.now_iso(),
               "seconds": seconds, "steps": state.step, "epochs_completed": state.epoch, "model": kept,
               "results": scores["results"], "confusion": scores["confusion"], "verdicts": []}
    problems = runformat.check_metrics(runstart.plain(metrics), run)
    if problems:
        raise ValueError("the results do not pass the check:\n  " + "\n  ".join(problems))
    return metrics
