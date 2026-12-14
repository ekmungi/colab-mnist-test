"""Image transforms for MNIST: normalisation, with an optional light random shift and rotation for training.

Reads: only the augment_train switch passed by the caller.
Writes or returns: a torchvision transform that turns a picture into a normalised tensor, augmented when asked.
Used by: data.py (for the training, validation and test sets), notebooks/01_helpers.ipynb (helper 2 shows the
augmentation) and tests/test_data_augment.py.
"""
from torchvision import transforms

# MNIST channel statistics, the standard normalisation for this dataset.
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


def build_transform(augment_train=False):
    """Returns the transform pipeline; with augment_train=True it adds a random rotation up to 10 degrees and a shift up to 10 percent."""
    steps = []
    if augment_train:
        # Small enough that every digit stays readable; helper 2 of the helpers notebook shows the result.
        steps.append(transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)))
    steps += [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
    return transforms.Compose(steps)
