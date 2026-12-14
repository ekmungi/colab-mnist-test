"""Tests for scoring.py: scores from saved rows, checked against answers worked out by hand.

Reads: nothing; every test builds its own rows, and one test also reads the examples of the run format.
Writes or returns: nothing.
Used by: pytest, as part of the template's test suite.
"""
import json

import pytest

import intervals
import runformat
import scoring
from run_examples import TRAINING_METRICS, TRAINING_RUN

FIELDS = ["name", "value", "role", "group", "model", "better", "interval", "lowest", "highest", "items", "units",
          "library", "library_version"]


def row(item, truth, answer, groups=(), unit="same", confidence=0.9):
    """Builds one row whose best prediction is `answer` (or no prediction when it is None), plus a weaker second one."""
    predictions = [] if answer is None else [{"label": "zz", "confidence": 0.05},
                                             {"label": answer, "confidence": confidence}]
    return {"item": item, "unit": item if unit == "same" else unit, "groups": list(groups), "truth": truth,
            "predictions": predictions}


# Ten rows, three classes. Columns: item, truth, answer, groups.
HAND_ROWS = [
    row("a1", "a", "a", ["g1"]), row("a2", "a", "a"), row("a3", "a", "a"), row("a4", "a", "b", ["g1"]),
    row("b1", "b", "b"), row("b2", "b", "b"), row("b3", "b", "c"),
    row("c1", "c", "c", ["g1"]), row("c2", "c", "a", ["g1"]), row("c3", "c", "a"),
]


def by_key(found):
    """Indexes a list of results by (name, group)."""
    return {(item["name"], item["group"]): item for item in found}


def worked(rows=HAND_ROWS, **overrides):
    """Scores the hand-worked rows with the settings that most tests share."""
    settings = {"role": "validation", "model": "model", "groups": ["g1"], "unit_kind": "image", "seed": 3}
    return by_key(scoring.results(rows, **{**settings, **overrides}))


def test_scores_match_hand_worked_answers():
    found = worked()
    # Accuracy: 3 of 4 class-a items, 2 of 3 class-b items and 1 of 3 class-c items are right, so 6 of 10 gives 0.6.
    assert found[("accuracy", "all")]["value"] == pytest.approx(0.6)
    # Recall of each class: a is 3 of 4 = 0.75, b is 2 of 3 = 0.6667, c is 1 of 3 = 0.3333.
    assert found[("recall", "a")]["value"] == pytest.approx(0.75)
    assert found[("recall", "b")]["value"] == pytest.approx(2 / 3)
    assert found[("recall", "c")]["value"] == pytest.approx(1 / 3)
    # F1 of a class is 2 TP / (2 TP + FP + FN). Class a: TP 3, FP 2 (two c items called a), FN 1, so 6/9 = 0.6667.
    # Class b: TP 2, FP 1 (an a item called b), FN 1, so 4/6 = 0.6667. Class c: TP 1, FP 1 (a b item called c),
    # FN 2, so 2/5 = 0.4. The macro F1 is the plain average of the three: (0.6667 + 0.6667 + 0.4) / 3 = 26/45.
    assert found[("macro_f1", "all")]["value"] == pytest.approx(26 / 45)
    # Group g1 holds a1 (right), a4 (called b), c1 (right) and c2 (called a), so its accuracy is 2 of 4 = 0.5.
    assert found[("accuracy", "g1")]["value"] == pytest.approx(0.5)
    # Macro F1 in g1 covers the classes whose truth is in g1, a and c. Class a: TP 1, FP 1 (c2), FN 1 (a4), so
    # 2/4 = 0.5. Class c: TP 1, FP 0, FN 1 (c2), so 2/3. The average is (0.5 + 0.6667) / 2 = 7/12.
    assert found[("macro_f1", "g1")]["value"] == pytest.approx(7 / 12)


def test_result_fields_are_those_of_the_run_format():
    found = worked()
    result = found[("accuracy", "all")]
    assert list(result) == FIELDS
    assert (result["role"], result["model"], result["better"]) == ("validation", "model", "higher")
    assert (result["lowest"], result["highest"], result["items"], result["units"]) == (None, None, 10, 10)
    assert result["library"] == "scikit-learn"
    import sklearn
    assert result["library_version"] == sklearn.__version__
    assert set(result["interval"]) == {"low", "high", "level", "method", "counted", "number"}


def test_one_result_for_each_measure_and_group():
    found = worked()
    # accuracy and macro F1 for all and g1, plus recall for each of the three classes.
    assert sorted(found) == [("accuracy", "all"), ("accuracy", "g1"), ("macro_f1", "all"), ("macro_f1", "g1"),
                             ("recall", "a"), ("recall", "b"), ("recall", "c")]


def test_group_counts_items_and_units_of_that_group():
    # Two items of g1 share one unit, so g1 has 4 items in 3 units.
    rows = [{**item, "unit": "shared" if item["item"] in ("a1", "a4") else item["item"]} for item in HAND_ROWS]
    result = worked(rows)[("accuracy", "g1")]
    assert (result["items"], result["units"], result["interval"]["number"]) == (4, 3, 3)
    assert result["interval"]["method"] == "resampling whole units"


def test_answer_is_the_label_with_the_highest_confidence():
    rows = [row("x1", "a", "a", confidence=0.6)]
    rows[0]["predictions"].append({"label": "b", "confidence": 0.7})
    assert worked(rows, groups=[])[("accuracy", "all")]["value"] == 0.0


def test_row_without_predictions_counts_as_wrong():
    rows = [row("x1", "a", "a"), row("x2", "a", None), row("x3", "b", "b"), row("x4", "b", "b")]
    found = worked(rows, groups=[])
    assert found[("accuracy", "all")]["value"] == pytest.approx(0.75)
    assert found[("recall", "a")]["value"] == pytest.approx(0.5)


def test_integer_labels_are_scored_as_given():
    rows = [row("x1", 3, 3), row("x2", 3, 5), row("x3", 5, 5), row("x4", 5, 5)]
    found = worked(rows, groups=[])
    assert found[("accuracy", "all")]["value"] == pytest.approx(0.75)
    assert [key for key in found if key[0] == "recall"] == [("recall", "3"), ("recall", "5")]


def test_unknown_units_leave_units_empty_and_count_images():
    rows = [{**item, "unit": None} for item in HAND_ROWS]
    result = worked(rows)[("macro_f1", "all")]
    assert result["units"] is None
    assert result["interval"]["counted"] == "images, units unknown"
    assert result["interval"]["number"] == 10


def test_scores_repeat_with_the_seed():
    assert worked(seed=11) == worked(seed=11)


def test_mean_over_models_has_lowest_and_highest():
    perfect = [row(item["item"], item["truth"], item["truth"], item["groups"]) for item in HAND_ROWS]
    found = by_key(scoring.mean_results({"one": HAND_ROWS, "two": perfect}, role="test", groups=["g1"],
                                        unit_kind="image", seed=3))
    result = found[("accuracy", "all")]
    # The two models score 0.6 and 1.0, so the mean is 0.8 with 0.6 lowest and 1.0 highest.
    assert (result["model"], result["role"]) == ("mean", "test")
    assert result["value"] == pytest.approx(0.8)
    assert (result["lowest"], result["highest"]) == (pytest.approx(0.6), pytest.approx(1.0))
    assert result["interval"]["method"].startswith("resampling whole units")
    assert result["interval"]["low"] <= 0.8 <= result["interval"]["high"]
    assert list(result) == FIELDS
    assert ("accuracy", "g1") in found and ("recall", "a") in found


def test_mean_of_two_perfect_models_gets_the_floor():
    perfect = [row(f"p{n}-{k}", "a", "a", unit=f"p{n}") for n in range(3) for k in range(10)]
    found = by_key(scoring.mean_results({"one": perfect, "two": perfect}, role="test", groups=[], unit_kind="plate",
                                        seed=3))
    record = found[("accuracy", "all")]["interval"]
    # Every draw of plates scores 1.0, so resampling alone would claim 1 to 1; the floor is Wilson over 30 items.
    assert record["low"] == pytest.approx(intervals.wilson(30, 30)[0]) and record["high"] == pytest.approx(1.0)
    assert record["method"].endswith(intervals.WIDENED)


def test_confusion_has_true_classes_in_rows_and_predicted_in_columns():
    found = scoring.confusion(HAND_ROWS, "validation", "model")
    # Rows a, b, c are the true classes; columns a, b, c the predicted ones (see the counts in the hand-worked set).
    assert found == {"role": "validation", "model": "model", "labels": ["a", "b", "c"],
                     "counts": [[3, 1, 0], [0, 2, 1], [2, 0, 1]]}
    json.dumps(found)


def test_confusion_labels_are_sorted_by_text_and_written_as_text():
    rows = [row("x1", 10, 10), row("x2", 2, 10), row("x3", 2, 2)]
    found = scoring.confusion(rows, "test", "net-1")
    assert found["labels"] == ["10", "2"]
    assert found["counts"] == [[1, 0], [1, 1]]


def test_what_scoring_produces_passes_the_metrics_check():
    rows = [{**item, "unit": None} for item in HAND_ROWS]
    metrics = {**TRAINING_METRICS,
               "results": scoring.results(rows, role="validation", model="model", groups=[],
                                          unit_kind="cannot be identified", seed=1),
               "confusion": [scoring.confusion(rows, "validation", "model")]}
    assert runformat.check_metrics(json.loads(json.dumps(metrics)), TRAINING_RUN) == []
