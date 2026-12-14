"""Tests of export_cases.py, the template's Inferra adapter: the first six validation pictures of each digit, each
with its digit as the label of the whole picture, read from the MNIST training file through data.py."""
import numpy

import export_cases
from synthetic import SIDE, pixels, write_mnist


def test_six_pictures_of_each_digit_in_the_order_asked(tmp_path):
    write_mnist(tmp_path / "data", [3] * 8 + [5], [7])
    found = list(export_cases.cases([f"train/{n}" for n in range(9)], data_dir=tmp_path / "data"))
    assert [case["item"] for case in found] == [f"train/{n}" for n in range(6)] + ["train/8"]
    assert found[0]["name"] == "digit-3-train-0" and found[0]["dataset"] == "MNIST"


def test_each_picture_has_its_pixels_and_its_digit_as_its_label(tmp_path):
    write_mnist(tmp_path / "data", [4, 1], [7])
    (case,) = list(export_cases.cases(["train/1"], data_dir=tmp_path / "data"))
    assert case["pixels"].shape == (SIDE, SIDE) and case["pixels"].dtype == numpy.uint8
    assert case["pixels"].tobytes() == pixels("train", 1)
    assert case["picture_labels"] == {"digit recognition": "1"} and "points" not in case
    assert export_cases.POINTS == "pixel-centre"
    assert export_cases.PICTURE_LABELS == {"digit recognition": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]}


def test_an_item_of_the_test_file_is_never_given(tmp_path):
    write_mnist(tmp_path / "data", [4, 1], [7])
    assert list(export_cases.cases(["test/0", "other"], data_dir=tmp_path / "data")) == []
