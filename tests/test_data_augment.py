"""Tests for the image transforms of augment.py."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import augment  # noqa: E402
from PIL import Image  # noqa: E402


def test_plain_transform_gives_a_normalised_tensor_and_is_deterministic():
    image = Image.new("L", (28, 28), color=255)
    transform = augment.build_transform(False)
    first, second = transform(image), transform(image)
    assert first.shape == (1, 28, 28) and torch.equal(first, second)
    assert first.max().item() == pytest.approx((1.0 - augment.MNIST_MEAN) / augment.MNIST_STD)


def test_the_augmenting_transform_adds_one_random_step_and_keeps_the_shape():
    assert len(augment.build_transform(True).transforms) == len(augment.build_transform(False).transforms) + 1
    assert augment.build_transform(True)(Image.new("L", (28, 28), color=255)).shape == (1, 28, 28)
