"""Tests of export_model.py, the template's file for packaging a model for Inferra: the kept weights are loaded, the picture is
prepared as the evaluation prepares it, and the result is one digit with its probability."""
import numpy
import pytest
import torch
from PIL import Image

import augment
import export_cases
import export_model
import models


def _weights(folder, name="cnn"):
    """Writes the weights of a new model, as train.py writes best.pt, and returns the model and the file."""
    torch.manual_seed(0)
    model = models.build_model(name).eval()
    torch.save(model.state_dict(), folder / "best.pt")
    return model, folder / "best.pt"


def _picture(seed=1):
    """A grey 28 by 28 picture as an RGB array, the form in which Inferra gives a picture to a model."""
    grey = numpy.random.default_rng(seed).integers(0, 256, (28, 28), dtype=numpy.uint8)
    return numpy.repeat(grey[..., None], 3, axis=2)


@pytest.mark.parametrize("name", models.MODEL_NAMES)
def test_the_result_is_the_digit_the_project_itself_would_give(tmp_path, name):
    original, file = _weights(tmp_path, name)
    image = _picture()
    with torch.no_grad():
        chances = original(augment.build_transform(False)(Image.fromarray(image[..., 0]))[None]).softmax(1)[0]
    found = export_model.detect(export_model.load(str(file), name), image)
    label = found["labels"][export_cases.OUTPUT]
    assert found["objects"] == [] and label["cls"] == str(int(chances.argmax()))
    assert label["score"] == pytest.approx(float(chances.max()), abs=1e-5)


def test_an_unknown_architecture_is_refused(tmp_path):
    _model, file = _weights(tmp_path)
    with pytest.raises(ValueError, match="unknown model"):
        export_model.load(str(file), "transformer")


def test_a_picture_of_another_size_is_refused_with_the_size_the_model_reads(tmp_path):
    _model, file = _weights(tmp_path)
    with pytest.raises(ValueError, match="28 by 28"):
        export_model.detect(export_model.load(str(file), "cnn"), numpy.zeros((40, 28, 3), dtype=numpy.uint8))


def test_the_card_names_the_same_digits_as_the_reference_labels():
    (output,) = export_model.CARD["outputs"]
    assert {output["name"]: output["classes"]} == export_cases.PICTURE_LABELS
    assert export_model.CARD["classes"] == [] and not hasattr(export_model, "ONNX")
