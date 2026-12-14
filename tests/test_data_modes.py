"""Tests for how data.py gets the MNIST files: the note's mode decides, raw/ keeps what the source published.

load_training_data returns the training images only, and load_test_data the test images, which only the test script reads.

raw/ holds the four gzipped IDX files exactly as the source publishes them, and prepare_mnist decompresses them into
prepared/MNIST/raw, which is the folder layout torchvision reads.
"""
import gzip
import struct

import numpy as np
import pytest
import torch

import data
import datastore
import sourcenote

pytest.importorskip("torchvision")

LINKS = tuple(f"https://example.test/mnist/{name}" for name in
              ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
               "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"))


def idx_bytes(array):
    """Returns a uint8 array as an uncompressed IDX file, the form torchvision reads once MNIST is unpacked."""
    header = struct.pack(">HBB", 0, 0x08, array.ndim) + b"".join(struct.pack(">I", d) for d in array.shape)
    return header + array.astype(np.uint8).tobytes()


def tiny_mnist():
    """Returns {file name: gzipped IDX bytes} for a stand-in MNIST of 6 training and 4 test images."""
    rng = np.random.default_rng(0)
    plain = {"train-images-idx3-ubyte": idx_bytes(rng.integers(0, 255, (6, 28, 28))),
             "train-labels-idx1-ubyte": idx_bytes(np.arange(6) % 10),
             "t10k-images-idx3-ubyte": idx_bytes(rng.integers(0, 255, (4, 28, 28))),
             "t10k-labels-idx1-ubyte": idx_bytes(np.arange(4) % 10)}
    # mtime=0 keeps the gzip header out of the bytes, so every call returns the same files and the same checksums
    return {f"{name}.gz": gzip.compress(payload, mtime=0) for name, payload in plain.items()}


def put_in_raw(data_root, files):
    """Writes `files` into <data_root>/MNIST/raw and returns the dataset folder."""
    folder = data_root / data.MNIST_NAME
    (folder / "raw").mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (folder / "raw" / name).write_bytes(payload)
    return folder


def stored_mnist(data_root):
    """Builds a complete store-mode MNIST: the four gzipped files in raw/, with their note."""
    folder = put_in_raw(data_root, tiny_mnist())
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC-BY-SA-3.0",
                          acquired_by="Tester", mode="store")
    return folder


def fetchable_mnist(data_root):
    """Builds a fetch-mode MNIST note whose links are listed but whose raw/ is still empty."""
    folder = put_in_raw(data_root, tiny_mnist())
    sourcenote.write_note(folder, source="https://example.test/mnist", licence="CC-BY-SA-3.0",
                          acquired_by="Tester", mode="fetch", downloads=LINKS)
    for path in sorted((folder / "raw").iterdir()):
        path.unlink()
    return folder


def serve(files):
    """Returns a stand-in downloader that writes files[<file name of the url>] to the destination."""
    def download(url, destination):
        """Writes the stand-in file named at the end of `url` to `destination`, in place of a real download."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(files[url.rsplit("/", 1)[-1]])
    return download


# --- Fetch mode ---


def test_fetch_mode_downloads_the_published_files_into_raw_and_prepares_them(tmp_path, monkeypatch):
    folder = fetchable_mnist(tmp_path / "data")
    monkeypatch.setattr(datastore, "_http_download", serve(tiny_mnist()))
    train_full, val_source = data.load_training_data(tmp_path / "data", mode="fetch")
    test = data.load_test_data(tmp_path / "data", mode="fetch")
    assert (len(train_full), len(val_source), len(test)) == (6, 6, 4)
    image, label = train_full[3]
    assert tuple(image.shape) == (1, 28, 28) and label == 3
    assert sorted(p.name for p in (folder / "raw").iterdir()) == sorted(tiny_mnist())
    assert sourcenote.verify(folder) == []


def test_the_prepared_copy_holds_the_layout_torchvision_reads_and_raw_keeps_the_archives(tmp_path, monkeypatch):
    folder = fetchable_mnist(tmp_path / "data")
    monkeypatch.setattr(datastore, "_http_download", serve(tiny_mnist()))
    data.load_training_data(tmp_path / "data", mode="fetch")
    assert all(p.suffix == ".gz" for p in (folder / "raw").iterdir())
    unpacked = folder / "prepared" / "MNIST" / "raw"
    assert sorted(p.name for p in unpacked.iterdir()) == ["t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
                                                          "train-images-idx3-ubyte", "train-labels-idx1-ubyte"]


def test_the_note_decides_the_mode_when_the_caller_names_none(tmp_path, monkeypatch):
    fetchable_mnist(tmp_path / "data")
    monkeypatch.setattr(datastore, "_http_download", serve(tiny_mnist()))
    assert len(data.load_training_data(tmp_path / "data")[0]) == 6


def test_a_mode_that_disagrees_with_the_note_stops_the_run(tmp_path):
    stored_mnist(tmp_path / "data")
    with pytest.raises(datastore.ModeDisagreement):
        data.load_training_data(tmp_path / "data", mode="fetch")


# --- Store mode ---


def test_store_mode_reads_the_files_a_person_put_in_raw(tmp_path):
    stored_mnist(tmp_path / "data")
    train_full, _ = data.load_training_data(tmp_path / "data", mode="store")
    assert len(train_full) == 6 and len(data.load_test_data(tmp_path / "data", mode="store")) == 4


def test_training_data_has_no_test_items(tmp_path):
    stored_mnist(tmp_path / "data")
    loaded = data.load_training_data(tmp_path / "data", mode="store")
    test = data.load_test_data(tmp_path / "data", mode="store")
    assert len(loaded) == 2  # the training images and the same images without augmentation, and nothing else
    train_full, val_source = loaded
    assert len(train_full) == len(val_source) == 6 and len(test) == 4
    assert torch.equal(val_source.data, train_full.data)
    assert not {image.numpy().tobytes() for image in train_full.data} & {image.numpy().tobytes() for image in test.data}


def test_store_mode_with_an_empty_raw_folder_raises_and_downloads_nothing(tmp_path, monkeypatch):
    folder = stored_mnist(tmp_path / "data")
    for path in sorted((folder / "raw").iterdir()):
        path.unlink()
    monkeypatch.setattr(datastore, "_http_download", _never_downloads)
    with pytest.raises(datastore.DatasetMissing):
        data.load_training_data(tmp_path / "data", mode="store")


def test_a_dataset_with_no_note_at_all_is_refused(tmp_path):
    put_in_raw(tmp_path / "data", tiny_mnist())
    with pytest.raises(sourcenote.NoteMissing, match="datarecord"):
        data.load_training_data(tmp_path / "data", mode="store")


def test_a_tampered_file_in_raw_stops_every_loader_and_names_it(tmp_path):
    folder = stored_mnist(tmp_path / "data")
    assert len(data.load_training_data(tmp_path / "data", mode="store")[0]) == 6
    (folder / "raw" / "train-labels-idx1-ubyte.gz").write_bytes(b"tampered")
    for load in (data.load_training_data, data.load_test_data, data.load_mnist_raw):
        with pytest.raises(datastore.ChecksumMismatch, match="train-labels-idx1-ubyte.gz"):
            load(tmp_path / "data", mode="store")


def test_raw_images_come_back_as_pictures_for_display(tmp_path):
    stored_mnist(tmp_path / "data")
    pictures = data.load_mnist_raw(tmp_path / "data", mode="store")
    image, label = pictures[2]
    assert image.size == (28, 28) and label == 2 and len(pictures.targets) == 6


def test_store_mode_also_accepts_files_that_were_delivered_already_unpacked(tmp_path):
    """A person may have been given the IDX files themselves rather than the published archives."""
    plain = {name[:-3]: gzip.decompress(payload) for name, payload in tiny_mnist().items()}
    folder = put_in_raw(tmp_path / "data", plain)
    sourcenote.write_note(folder, source="s", licence="CC-BY-SA-3.0", acquired_by="Tester", mode="store")
    assert len(data.load_training_data(tmp_path / "data", mode="store")[0]) == 6


def _never_downloads(url, destination):
    """Fails the test, because a store-mode dataset must never be downloaded during a run."""
    raise AssertionError("a store-mode dataset must never be downloaded during a run")
