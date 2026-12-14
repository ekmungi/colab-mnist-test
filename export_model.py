"""Says how this project's trained model is loaded and what it finds in one picture, so that the viewer Inferra can run it.

`colabtool inferra-model` reads this file when it packages the model a training run kept. There are two ways:

- `--way python` packages the weights with this file and every project file it imports. It fits any model, and the computer that
  runs Inferra needs PyTorch, so this file imports as little as it can.
- `--way onnx` packages one network file. It fits only a network whose output is a map as high and as wide as the picture, such
  as a map of centres. This project's network gives one digit for a whole picture, so this file sets no ONNX block and only the
  Python way fits. A project with such a map adds two names: ONNX, the settings with which Inferra prepares the picture and reads
  the map, for example {"decode": [{"class": "cell", "channel": 0, "decoding": "centre_map", "min_distance": 2, "threshold": 0.5}]},
  and network(model), which returns the module that turns a batch of shape (1, 3, height, width) into (1, maps, height, width).

A project replaces CARD, load and detect with its own. The command compares what detect() finds here with what the package finds in
Inferra, on validation pictures, and keeps the package only when they agree.

Reads: the weights file it is given. Writes or returns: the model; what it finds in one picture.
Used by: colabtool inferra-model, the packaged model in Inferra, and tests/test_export_model.py.
"""
import torch

import models

OUTPUT = "digit recognition"     # the task's name in measures.toml, as in export_cases.py
DIGITS = [str(digit) for digit in range(10)]
# What Inferra shows: `classes` are the kinds of object the model marks, none here; an output of the kind label is an answer for
# the whole picture.
CARD = {"classes": [], "outputs": [{"name": OUTPUT, "kind": "label", "classes": DIGITS}]}
SIDE = 28                        # the only picture size the networks of models.py read
MEAN, STD = 0.1307, 0.3081       # as in augment.py, which is not imported because it needs torchvision; a test compares them


def load(weights, architecture, device="cpu"):
    """Returns the model of a run with its kept weights, ready to predict.

    Args:
        weights: the path of best.pt or final.pt, which holds the weights only.
        architecture: the model's name as the run recorded it, one of models.MODEL_NAMES.
        device: "cpu" or "cuda".
    """
    model = models.build_model(architecture)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.to(device).eval()


def detect(model, image):
    """Returns the digit the model reads in one picture, with its probability.

    Args:
        model: what load() returned.
        image: the picture as an array of bytes, height by width by 3 (red, green, blue).
    Returns:
        {"objects": [], "labels": {...}}. A model that marks objects returns a list of {"x", "y", "cls", "score"} instead, with x
        and y in pixels from the centre of the top-left pixel.
    Raises:
        ValueError: for a picture of another size.
    """
    if image.shape[:2] != (SIDE, SIDE):
        raise ValueError(f"this model reads pictures of {SIDE} by {SIDE} pixels; this one has {image.shape[1]} by {image.shape[0]}")
    grey = torch.tensor(image[..., 0], dtype=torch.float32) / 255      # the three colours of a grey picture are equal
    batch = ((grey - MEAN) / STD)[None, None].to(next(model.parameters()).device)
    with torch.no_grad():
        chances = model(batch).softmax(dim=1)[0].cpu()
    best = int(chances.argmax())
    return {"objects": [], "labels": {OUTPUT: {"cls": DIGITS[best], "score": float(chances[best])}}}
