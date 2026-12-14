"""Scores for a classification run, calculated by scikit-learn from rows of saved answers.

Reads: rows, each a dict with "item", "unit" (None when the units cannot be identified), "groups" (the named subgroups
the item belongs to), "truth" and "predictions" (a list of {"label", "confidence"}). The answer of a row is the label
with the highest confidence; a row without predictions counts as wrong.
Writes or returns: lists of result dicts with the fields of metrics.json (name, value, role, group, model, better,
interval, lowest, highest, items, units, library, library_version) and the confusion matrix of one model. Nothing is
written to disk. Accuracy, macro F1 and recall are fractions from 0 to 1.
Used by: train.py (the validation and training scores at the end of a run), run_eval.py and the project's
evaluation.py. The intervals come from intervals.py.
"""
import numpy as np
import sklearn
from sklearn import metrics as skm

import intervals

LIBRARY = "scikit-learn"
ALL = "all"            # the group of every item
NO_ANSWER = -1         # the code of a row without predictions: it equals no class, so it is never right


def _quick():
    """Returns a scikit-learn setting, for a `with` block, that skips its checks of arguments during the draws.

    The 1,000 draws of an interval pass whole-number codes that scikit-learn already accepted for the value itself,
    so the checks find nothing and change no number; they took most of the time.
    """
    return sklearn.config_context(skip_parameter_validation=True, assume_finite=True)


def answer(row):
    """Returns the label with the highest confidence in a row, or None when the row has no predictions."""
    if not row["predictions"]:
        return None
    return max(row["predictions"], key=lambda prediction: prediction["confidence"])["label"]


def _labels(rows):
    """Returns the labels of the truths and answers of `rows`, sorted by their text so mixed types compare."""
    found = {row["truth"] for row in rows} | {answer(row) for row in rows if answer(row) is not None}
    return sorted(found, key=str)


class _Coded:
    """The rows of one result as two arrays of whole numbers, the truth codes and the answer codes.

    The answers are worked out once, and a draw of the resampling is scored from the positions of its rows. A code
    is the position of a label in the sorted labels of all the rows, so a draw scores exactly as its own rows would.
    """

    def __init__(self, rows):
        """Codes `rows`; scikit-learn then sees whole numbers whatever the labels are."""
        self.labels = _labels(rows)
        index = {label: position for position, label in enumerate(self.labels)}
        answers = [answer(row) for row in rows]
        self.truth = np.array([index[row["truth"]] for row in rows], dtype=np.intp)
        self.guess = np.array([NO_ANSWER if found is None else index[found] for found in answers], dtype=np.intp)

    def pick(self, positions=None):
        """Returns (truth codes, answer codes) of the rows at `positions`, or of every row when positions is None."""
        if positions is None:
            return self.truth, self.guess
        return self.truth[positions], self.guess[positions]


def _accuracy_of(coded, positions=None):
    """Returns the share of the coded rows (at `positions`) whose answer equals the truth."""
    truth, guess = coded.pick(positions)
    return float(skm.accuracy_score(truth, guess))


def _macro_f1_of(coded, positions=None):
    """Returns the macro F1 of the coded rows (at `positions`), over the classes that have a truth among them."""
    truth, guess = coded.pick(positions)
    return float(skm.f1_score(truth, guess, labels=np.unique(truth), average="macro", zero_division=0))


def _recall_of(label):
    """Returns a function of (coded rows, positions) for the recall of one class."""
    def recall(coded, positions=None):
        """Returns the share of the rows of class `label` that the model answered with `label`, or 0 without any.

        On the rows of one class, an answer is right exactly when it is that class, so scikit-learn's accuracy of
        those rows is the class's recall: the same count divided by the same number. It is used here because it
        is several times quicker than recall_score over the 1,000 draws of an interval.
        """
        truth, guess = coded.pick(positions)
        mine = truth == coded.labels.index(label)
        if not mine.any():
            return 0.0  # recall_score's zero_division=0: no row of the class, so nothing could be found
        return float(skm.accuracy_score(truth[mine], guess[mine]))
    return recall


def _on_rows(measure):
    """Turns a function of (coded rows, positions) into a function of a list of rows."""
    return lambda rows: measure(_Coded(rows))


def accuracy(rows):
    """Returns the share of rows whose answer equals the truth."""
    return _accuracy_of(_Coded(rows))


def macro_f1(rows):
    """Returns the plain average of the F1 of every class that has a truth in `rows`.

    A class that is only ever predicted does not count as a class of its own; its wrong answers still count against
    the class they should have been. A class without a hit and without a miss has an F1 of 0.
    """
    return _macro_f1_of(_Coded(rows))


def recall_of(label):
    """Returns a score function for the recall of one class, to be applied to the rows whose truth is that class."""
    return _on_rows(_recall_of(label))


def _measures(rows, groups):
    """Lists the measures to score as (name, group, select, measure, is_rate).

    `select` picks the rows a measure covers, and `measure` scores them as a function of (coded rows, positions).
    Accuracy and macro F1 are scored for every item and for each named group; recall is scored for each class, over
    the items whose truth is that class, with the class as the group.
    """
    everything = [("accuracy", ALL, lambda part: part, _accuracy_of, True),
                  ("macro_f1", ALL, lambda part: part, _macro_f1_of, False)]
    classes = sorted({row["truth"] for row in rows}, key=str)
    for label in classes:
        everything.append(("recall", str(label), lambda part, wanted=label: [r for r in part if r["truth"] == wanted],
                           _recall_of(label), True))
    for group in groups:
        pick = lambda part, wanted=group: [r for r in part if wanted in r["groups"]]
        everything.append(("accuracy", group, pick, _accuracy_of, True))
        everything.append(("macro_f1", group, pick, _macro_f1_of, False))
    return everything


def _unit_count(rows):
    """Returns the number of distinct units in `rows`, or None when any row has no unit."""
    if any(row["unit"] is None for row in rows):
        return None
    return len({row["unit"] for row in rows})


def _result(name, group, value, *, role, model, record, items, units, lowest=None, highest=None):
    """Builds one result dict with exactly the fields of metrics.json, in their order."""
    return {"name": name, "value": float(value), "role": role, "group": group, "model": model, "better": "higher",
            "interval": record, "lowest": lowest, "highest": highest, "items": items, "units": units,
            "library": LIBRARY, "library_version": sklearn.__version__}


def results(rows, *, role, model, groups, unit_kind, seed):
    """Returns the results of one model: accuracy, macro F1 and recall per class, for `all` and each named group.

    `groups` lists the named subgroups. A group that no row belongs to is left out, because nothing can be scored.
    `unit_kind` names what a unit is ("micrograph", "patient", "image"). `seed` is the run's seed for the resampling.
    """
    found = []
    for name, group, select, measure, is_rate in _measures(rows, groups):
        part = select(rows)
        if not part:
            continue
        coded = _Coded(part)  # the answers are worked out once, and each draw is scored from positions
        with _quick():
            record = intervals.interval(part, _on_rows(measure), seed, unit_kind=unit_kind, is_rate=is_rate,
                                        at=lambda positions, m=measure, c=coded: m(c, positions))
        found.append(_result(name, group, measure(coded), role=role, model=model, record=record, items=len(part),
                             units=_unit_count(part)))
    return found


def mean_results(rows_by_model, *, role, groups, unit_kind, seed):
    """Returns the results of the mean over models, with the lowest and highest score of the single models.

    `rows_by_model` maps each model's name to its rows. Each draw of units is scored with every model and the scores
    are averaged, as intervals.resample_units_mean does. The items and units are those of the first model, since all
    models read the same set.
    """
    everyone = [row for rows in rows_by_model.values() for row in rows]
    found = []
    for name, group, select, measure, is_rate in _measures(everyone, groups):
        parts = {model: select(rows) for model, rows in rows_by_model.items()}
        first = next(iter(parts.values()))
        if not first:
            continue
        coded = {model: _Coded(part) for model, part in parts.items()}
        values = [measure(coded[model]) for model in parts]
        fast = {model: (lambda positions, m=measure, c=coded[model]: m(c, positions)) for model in parts}
        with _quick():
            record = intervals.interval(parts, _on_rows(measure), seed, unit_kind=unit_kind, is_rate=is_rate, at=fast)
        found.append(_result(name, group, np.mean(values), role=role, model="mean", record=record, items=len(first),
                             units=_unit_count(first), lowest=float(min(values)), highest=float(max(values))))
    return found


def confusion(rows, role, model):
    """Returns the confusion matrix of one model: each row a true class, each column a predicted one.

    The labels are written as text and sorted by their text. A row without predictions has no column to fall in, so
    it is left out of the counts; its class still appears among the labels.
    """
    labels = _labels(rows)
    index = {label: position for position, label in enumerate(labels)}
    answered = [row for row in rows if answer(row) is not None]
    counts = skm.confusion_matrix([index[row["truth"]] for row in answered],
                                  [index[answer(row)] for row in answered], labels=list(range(len(labels))))
    return {"role": role, "model": model, "labels": [str(label) for label in labels], "counts": counts.tolist()}
