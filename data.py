"""Data helpers: the MNIST item list and its parts for the split, MNIST loading in whichever mode its note gives.

MNIST is one dataset folder under the artifacts folder's data/. raw/ holds the four gzipped IDX files exactly as the
source publishes them, which is what source.md records; prepare_mnist decompresses them into prepared/MNIST/raw,
the folder layout torchvision reads. Nothing here downloads on its own: the data store does, from the links the note
lists, and it checks every file against the note first. The training images and the test images have separate
loaders, so the training script can load the first without any path to the second. mnist_items and choose_parts
give make_split.py the item list and each item's part; a project with its own dataset replaces those two. An item's
digest is a checksum of its content: here the SHA-256 of its pixels, and for an item that is a whole file the
SHA-256 that the dataset's source.md records for the file may serve, so no file has to be read again.

Reads: the MNIST dataset folder through datastore.py, the training and validation part files of a split, and the
limits and seed passed by the caller.
Writes or returns: the MNIST item list and its parts, the training images, the test images, the number of images in
a part, and the split's training and validation parts as rows and as subsets of the training images, cut to any
limit; prepare_mnist writes the decompressed copy into the dataset's prepared/.
Used by: make_split.py (the item list and the parts), train.py and both notebooks (the training images and the
split's two parts), evaluation.py (the images of both files), and tests/test_data_split.py, test_train_split.py,
test_data_augment.py, test_data_modes.py and test_evaluation.py.
"""
import gzip
import hashlib
import random
import shutil
import struct

from torch.utils.data import Subset

import augment
import datastore
import paths
import rundata
import sourcenote
import splitfolder
import splitting

# The dataset folder name. torchvision also uses it, so the prepared copy is <prepared>/MNIST/raw.
MNIST_NAME = "MNIST"
# The unpacked label file of each published part; its header holds the number of images in that part.
LABEL_FILES = {"train": "train-labels-idx1-ubyte", "test": "t10k-labels-idx1-ubyte"}
LABEL_MARKER = 0x00000801  # the first four bytes of an MNIST label file: whole numbers of one byte, in one dimension
# The unpacked image file of each published part; its header holds the number of images, rows and columns.
IMAGE_FILES = {"train": "train-images-idx3-ubyte", "test": "t10k-images-idx3-ubyte"}
IMAGE_MARKER = 0x00000803  # the first four bytes of an MNIST image file: bytes in three dimensions
# The split of MNIST: the published test file is the test part, fixed, and the published training file is drawn into
# training and validation by these numbers of images, with this seed. Each image is its own unit, because MNIST does
# not say which writer or form an image comes from.
MNIST_COUNTS = {"training": 55000, "validation": 5000}
MNIST_SEED = 0
# The project's word for what a unit is, such as "plate" or "micrograph", which a run records for a part whose items
# all have a unit in the split. A part with an item whose unit is unknown says UNITS_UNKNOWN; every MNIST part does.
UNIT_KIND = "source image"
UNITS_UNKNOWN = "cannot be identified"


def prepare_mnist(raw, prepared):
    """Builds the folder torchvision reads, <prepared>/MNIST/raw, from the files in `raw`.

    A .gz file is decompressed under its own name without the suffix; a file that was delivered already unpacked is
    copied as it is. Called by the data store whenever prepared/ is empty, so it is rebuilt from raw/ and never
    recorded in the source note.
    """
    target = prepared / MNIST_NAME / "raw"
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(p for p in raw.rglob("*") if p.is_file()):
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as source, open(target / path.stem, "wb") as handle:
                shutil.copyfileobj(source, handle)
        else:
            shutil.copy2(path, target / path.name)


def _mnist_root(data_dir, work_dir, mode, on_colab):
    """Returns the folder to give torchvision as its root, after the data store has checked and prepared the dataset.

    The note's mode says who fills raw/: in fetch mode the data store downloads the note's links, in store mode a
    person has put the files there. `mode` is only what the caller believes; a disagreement with the note stops the
    run (datastore.ModeDisagreement), and a dataset with no note is refused. `on_colab` defaults to asking
    the machine, so a Colab run works on its own disk without being told to.
    """
    found = datastore.resolve(MNIST_NAME, mode, data_dir, work_dir or paths.work_data_dir(),
                              prepare=prepare_mnist, on_colab=on_colab)
    return found.prepared


def load_training_data(data_dir, augment_train=False, work_dir=None, mode=None, on_colab=None):
    """Returns (train_full, val_source): the MNIST training images, getting the files as the dataset's note says.

    val_source holds the same images as train_full without augmentation, so validation never sees random changes;
    split_sets takes the split's training and validation parts from them. The test images are not loaded here, because the
    training script must never see them.
    """
    from torchvision import datasets

    root = _mnist_root(data_dir, work_dir, mode, on_colab)
    train_full = datasets.MNIST(root, train=True, download=False, transform=augment.build_transform(augment_train))
    val_source = datasets.MNIST(root, train=True, download=False, transform=augment.build_transform(False))
    return train_full, val_source


def load_test_data(data_dir, work_dir=None, mode=None, on_colab=None):
    """Returns the MNIST test images, without augmentation; only the test script (through evaluation.py) calls this."""
    from torchvision import datasets

    root = _mnist_root(data_dir, work_dir, mode, on_colab)
    return datasets.MNIST(root, train=False, download=False, transform=augment.build_transform(False))


def count_items(data_dir, part, work_dir=None, mode=None, on_colab=None):
    """Returns the number of images in a published MNIST file, "train" or "test", without opening an image.

    The number is read from the header of the part's label file: four bytes that mark the file as labels, then the
    count as a 32-bit number. Raises ValueError for a part that MNIST does not publish or a file that is not a label file.
    """
    if part not in LABEL_FILES:
        raise ValueError(f"MNIST publishes the parts {sorted(LABEL_FILES)}, not {part!r}")
    path = _mnist_root(data_dir, work_dir, mode, on_colab) / MNIST_NAME / "raw" / LABEL_FILES[part]
    with open(path, "rb") as handle:
        marker, count = struct.unpack(">II", handle.read(8))
    if marker != LABEL_MARKER:
        raise ValueError(f"{path.name} does not start like an MNIST label file")
    return count


def _idx_payload(path, marker, header_numbers):
    """Returns (the numbers of an IDX file's header after its marker, its payload bytes).

    Raises ValueError naming the file when its first four bytes are not `marker`, or when the payload is not exactly
    as long as the header says.
    """
    content = path.read_bytes()
    header_size = 4 * (1 + header_numbers)
    if len(content) < header_size or struct.unpack(">I", content[:4])[0] != marker:
        raise ValueError(f"{path.name} does not start like an MNIST {'label' if marker == LABEL_MARKER else 'image'} file")
    numbers = struct.unpack(f">{header_numbers}I", content[4:header_size])
    expected = 1
    for number in numbers:
        expected *= number
    if len(content) - header_size != expected:
        raise ValueError(f"{path.name} holds {len(content) - header_size} bytes after its header, but its header "
                         f"says {expected}. Get the published file again.")
    return numbers, content[header_size:]


def mnist_items(data_dir, mode=None, work_dir=None, on_colab=None):
    """Returns the MNIST item list for the splitting step: one splitting.Item per image, training file first.

    Each item's id is train/<n> or test/<n>, n counting from 0 in the published file, so the id is also the image's
    index in torchvision's dataset of that file. Its unit is None, because MNIST does not say which source an image
    comes from; its classes are {"<label>": 1}; its digest is the SHA-256 of its 784 pixel bytes, so two images with
    the same pixels are found as exact repeats. The four files are read with struct, and no image is decoded. A
    project whose items are whole files may use the SHA-256 that the dataset's source.md records for each file as
    its digest, so no file is read again.
    Raises ValueError naming the file when a label file and its image file disagree on the number of images.
    """
    raw = _mnist_root(data_dir, work_dir, mode, on_colab) / MNIST_NAME / "raw"
    items = []
    for part in ("train", "test"):
        labels, pixels, size = _read_part(raw, part)
        # One item per image, with the digest of exactly its own pixels.
        items += [splitting.Item(f"{part}/{n}", None, {str(labels[n]): 1},
                                 hashlib.sha256(pixels[n * size:(n + 1) * size]).hexdigest())
                  for n in range(len(labels))]
    return items


def _read_part(raw, part):
    """Returns (labels, pixel bytes, pixels per image) of one published file, "train" or "test", in the folder `raw`.

    The labels, then the images, are each checked against their own header and against each other; raises ValueError
    naming the file when they disagree on the number of images.
    """
    (count,), labels = _idx_payload(raw / LABEL_FILES[part], LABEL_MARKER, 1)
    (images, rows, columns), pixels = _idx_payload(raw / IMAGE_FILES[part], IMAGE_MARKER, 3)
    if images != count:
        raise ValueError(f"{IMAGE_FILES[part]} holds {images} images, but {LABEL_FILES[part]} holds {count} "
                         f"labels. Get the published files again.")
    return labels, pixels, rows * columns


def mnist_pixels(data_dir, part="train", mode=None, work_dir=None, on_colab=None):
    """Returns (labels, pixel bytes, side) of one published MNIST file, getting the files as the dataset's note says.

    Image n is pixels[n * side * side:(n + 1) * side * side], row by row, and labels[n] is its digit. Used by
    export_cases.py to give Inferra the validation pictures.
    """
    labels, pixels, size = _read_part(_mnist_root(data_dir, work_dir, mode, on_colab) / MNIST_NAME / "raw", part)
    return labels, pixels, int(size ** 0.5)


def choose_parts(items, *, seed=MNIST_SEED, shown=frozenset(), dataset=MNIST_NAME):
    """Returns (assignment, way) for the MNIST items: the published test file fixed as the test part.

    The items of the training file are drawn into training and validation by MNIST_COUNTS with Python's seeded
    generator, so the parts have today's sizes and not today's images. `shown` holds the ids of items already shown
    to a person: a shown training-file item goes to training, and a shown test item stays in the test part, marked.
    `dataset` gives the unit keys of a message. The way is "fixed". A project with its own dataset replaces this
    function and mnist_items, and make_split.py calls them.
    """
    fixed = {item.id: "test" for item in items if item.id.startswith("test/")}
    assignment = splitting.around_fixed(items, fixed, dataset=dataset, seed=seed, counts=dict(MNIST_COUNTS),
                                        shown=frozenset(shown))
    return assignment, "fixed"


def unit_kind(rows):
    """Returns UNIT_KIND when a row of a part names its unit, else UNITS_UNKNOWN (see unit_keys)."""
    return UNIT_KIND if any(row.unit is not None for row in rows) else UNITS_UNKNOWN


def unit_keys(dataset, rows):
    """Returns the unit key of each of a part's rows, in order, as rundata writes them.

    A row with a unit gets the key of its unit id. When some rows name a unit and others do not, a row without one is
    a unit of its own, as the split's whole-unit check counts it, and its unit key is its item key; so a score is still
    resampled by plate. When no row names a unit, the units cannot be identified and every key is None.
    """
    if not any(row.unit is not None for row in rows):
        return (None,) * len(rows)
    return tuple(rundata.unit_key(dataset, row.unit) if row.unit is not None else rundata.item_key(dataset, row.id)
                 for row in rows)


def limited(rows, limit, seed):
    """Returns the rows of a part cut to `limit` rows by a seeded draw, kept in the file's order.

    A limit of 0, or one at or above the part's size, keeps every row, so a limit never adds a row or takes one from
    another part. Raises ValueError for a negative limit.
    """
    if limit < 0:
        raise ValueError(f"a limit of {limit} cannot be used: give 0 for the whole part, or a number of items")
    if limit == 0 or limit >= len(rows):
        return tuple(rows)
    chosen = sorted(random.Random(seed).sample(range(len(rows)), limit))
    return tuple(rows[position] for position in chosen)


def _training_file_numbers(rows, part):
    """Returns the image numbers n of rows whose ids are train/<n>; raises ValueError with a count for any other id."""
    numbers = [int(number) for head, _, number in (row.id.partition("/") for row in rows)
               if head == "train" and number.isdigit()]
    if len(numbers) != len(rows):
        raise ValueError(f"{len(rows) - len(numbers)} items of the split's {part} part are not images of the published "
                         f"MNIST training file (ids train/<n>), so this split does not fit this dataset.")
    return numbers


def split_sets(split_dir, train_full, val_source, *, train_limit=0, val_limit=0, seed=0):
    """Returns (train_set, val_set, train_rows, val_rows): the training and validation parts of a split folder.

    Only training.tsv and validation.tsv are opened, each after its checksum is checked; test.tsv never is. The
    rows are splitfolder.SplitRow objects in the file's order, and the two sets are Subsets of the training images
    (with random changes) and of the same images without them. A limit takes a seeded subset of its part for a short
    run (see `limited`). Raises splitting.SplitError when a part file was changed, and ValueError when a row is not an
    image of the published training file.
    """
    train_rows = limited(splitfolder.read_part(split_dir, "training"), train_limit, seed)
    val_rows = limited(splitfolder.read_part(split_dir, "validation"), val_limit, seed)
    return (Subset(train_full, _training_file_numbers(train_rows, "training")),
            Subset(val_source, _training_file_numbers(val_rows, "validation")), train_rows, val_rows)


def load_mnist_raw(data_dir, work_dir=None, mode=None, on_colab=None):
    """Returns the training set as plain pictures with no transform, for showing images in a notebook."""
    from torchvision import datasets

    return datasets.MNIST(_mnist_root(data_dir, work_dir, mode, on_colab), train=True, download=False)
