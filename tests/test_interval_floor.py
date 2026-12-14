"""Tests for the floor under an interval in intervals.py: a rate's interval is never narrower than the Wilson interval
over its items, and a score that is not a rate and shows no spread between its units has no interval.

Reads: nothing; every test builds its own small rows.
Writes or returns: nothing.
Used by: pytest, as part of the template's test suite.
"""
import random

import pytest

pytest.importorskip("scipy")

import intervals  # noqa: E402


def plate_rows(plates, per_plate, misses=None):
    """Builds rows on `plates` plates of `per_plate` images; `misses` maps a plate to its number of wrong answers."""
    misses = misses or {}
    return [{"item": f"p{plate}-{k}", "unit": f"p{plate}", "groups": [], "truth": "a",
             "predictions": [{"label": "b" if k < misses.get(plate, 0) else "a", "confidence": 0.9}]}
            for plate in range(plates) for k in range(per_plate)]


def share_right(rows):
    """The share of rows whose answer is the truth: a rate."""
    return sum(1 for row in rows if row["predictions"][0]["label"] == row["truth"]) / len(rows)


def rate(rows, seed=0):
    """Returns the interval record of the share of right answers, as a rate."""
    return intervals.interval(rows, share_right, seed, unit_kind="plate", is_rate=True)


def test_40_single_image_units_all_right_wilson_from_0_91():
    rows = [{**row, "unit": row["item"]} for row in plate_rows(40, 1)]
    found = rate(rows)
    assert found["low"] == pytest.approx(0.912, abs=1e-3) and found["high"] == pytest.approx(1.0)


@pytest.mark.parametrize("own_unit", [True, False], ids=["item is its unit", "plate"])
def test_a_rate_over_a_single_unit_has_no_interval(own_unit):
    rows = [{**row, "unit": row["item"]} for row in plate_rows(1, 1)] if own_unit else plate_rows(1, 5)
    found = rate(rows)
    assert (found["low"], found["high"], found["number"]) == (None, None, 1)


def test_40_plates_of_50_all_right_floor_from_0_998():
    found = rate(plate_rows(40, 50))
    assert found["low"] == pytest.approx(0.998, abs=5e-4) and found["high"] == pytest.approx(1.0)
    assert found["method"].endswith(", " + intervals.WIDENED) and found["number"] == 40


def test_one_miss_and_all_right_give_close_intervals():
    perfect, one_miss = rate(plate_rows(40, 50)), rate(plate_rows(40, 50, {39: 1}))
    assert one_miss["low"] == pytest.approx(0.997, abs=5e-4)
    assert abs(perfect["low"] - one_miss["low"]) < 0.002


def test_two_plates_of_50_floor_from_0_963():
    found = rate(plate_rows(2, 50))
    assert found["low"] == pytest.approx(0.963, abs=1e-3) and found["method"].endswith(intervals.WIDENED)


@pytest.mark.parametrize("seed", range(8))
def test_rate_never_narrower_than_wilson(seed):
    draw = random.Random(seed)
    plates, per_plate = draw.randint(2, 12), draw.randint(1, 20)
    rows = plate_rows(plates, per_plate, {plate: draw.randint(0, per_plate) for plate in range(plates)})
    found, value = rate(rows, seed), share_right(rows)
    low, high = intervals.wilson(round(value * len(rows)), len(rows))
    assert found["low"] <= low + 1e-12 and found["high"] >= high - 1e-12


def test_single_plate_rate_has_no_interval():
    found = rate(plate_rows(1, 50))
    assert (found["low"], found["high"]) == (None, None) and intervals.WIDENED not in found["method"]


def test_mean_of_two_models_gets_the_floor():
    rows = plate_rows(3, 20)
    found = intervals.interval({"one": rows, "two": rows}, share_right, 0, unit_kind="plate", is_rate=True)
    assert found["low"] == pytest.approx(intervals.wilson(60, 60)[0]) and found["method"].endswith(intervals.WIDENED)


def count_error(rows):
    """A score that is not a rate: the number of wrong answers per plate, here 0 on every plate."""
    return float(sum(1 for row in rows if row["predictions"][0]["label"] != row["truth"]))


def test_non_rate_without_spread_has_no_interval():
    found = intervals.interval(plate_rows(5, 4), count_error, 0, unit_kind="plate", is_rate=False)
    assert (found["low"], found["high"]) == (None, None) and found["number"] == 5
    assert found["method"].endswith(", " + intervals.NO_SPREAD)
    assert intervals.verdict(found["low"], found["high"], 1.0, "lower") == "not shown either way"


def test_non_rate_with_spread_keeps_its_interval():
    found = intervals.interval(plate_rows(6, 4, {0: 2, 3: 1}), count_error, 0, unit_kind="plate", is_rate=False)
    assert found["low"] is not None and found["low"] < found["high"] and intervals.NO_SPREAD not in found["method"]
