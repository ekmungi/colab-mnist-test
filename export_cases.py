"""The adapter that `colabtool inferra-export` runs to give the viewer Inferra the MNIST validation pictures.

colabtool runs this file in the project's own Python, the environment that `uv sync --extra local` makes in this
repository, so it may import data.py and the packages it needs. MNIST labels a whole image with one digit and marks
no position, so each picture gets its digit as a label for the whole picture and no points. The label's output is
named after the task in measures.toml, and PICTURE_LABELS lists the digits in the order of the class numbers the runs
save, so that a run's stored answers can be handed over too. Inferra lists at most 500 pictures in a project, so the adapter gives the first PER_DIGIT validation
pictures of each digit, in the order of the item ids it is asked for. A project replaces this file with its own.

Reads: the item ids the export asks for (train/<n>), and the MNIST training file through data.py; colabtool sets
ARTIFACT_ROOT to the export's artifacts folder, so paths.py finds the data.
Writes or returns: one mapping per picture with item, dataset, name, picture_labels and pixels (a 28 by 28 array of
bytes).
Used by: colabtool inferra-export --adapter export_cases.py, and tests/test_export_cases.py.
"""
import numpy

import data
import paths

POINTS = "pixel-centre"   # the points count from the centre of the top-left pixel, the rule of Inferra's contract
PER_DIGIT = 6             # the pictures given of each digit: 60 in all, well under Inferra's 500
OUTPUT = "digit recognition"                       # the task's name in measures.toml
PICTURE_LABELS = {OUTPUT: [str(digit) for digit in range(10)]}   # class number n, as a run saves it, is the digit n


def cases(names, data_dir=None):
    """Yields one picture for each of the first PER_DIGIT items of every digit among `names`.

    Args:
        names: the item ids the export asks for, such as "train/1000"; an item of the test file is never given.
        data_dir: the folder of the datasets, <artifacts>/data unless a test gives another.
    """
    labels, pixels, side = data.mnist_pixels(data_dir or paths.data_dir())
    given = {}
    for name in names:
        part, _, number = name.partition("/")
        if part != "train" or not number.isdigit():
            continue                                   # validation items come from the training file only
        index, digit = int(number), str(labels[int(number)])
        if given.get(digit, 0) == PER_DIGIT:
            continue
        given[digit] = given.get(digit, 0) + 1
        image = numpy.frombuffer(pixels, dtype=numpy.uint8, count=side * side, offset=index * side * side)
        yield {"item": name, "dataset": data.MNIST_NAME, "name": f"digit-{digit}-{part}-{index}",
               "picture_labels": {OUTPUT: digit}, "pixels": image.reshape(side, side)}
