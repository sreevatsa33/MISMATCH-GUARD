import gzip
import struct
from pathlib import Path

import numpy as np


MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _read_images(path):
    with gzip.open(path, "rb") as file:
        header = file.read(16)

        if len(header) != 16:
            raise ValueError("Invalid MNIST image header")

        magic, count, rows, columns = struct.unpack(">IIII", header)

        if magic != 2051:
            raise ValueError("Invalid MNIST image magic number")

        if rows != 28 or columns != 28:
            raise ValueError("Unexpected MNIST image dimensions")

        raw = file.read()

    expected_size = count * rows * columns

    if len(raw) != expected_size:
        raise ValueError("MNIST image data length mismatch")

    return np.frombuffer(raw, dtype=np.uint8).reshape(count, rows, columns).copy()


def _read_labels(path):
    with gzip.open(path, "rb") as file:
        header = file.read(8)

        if len(header) != 8:
            raise ValueError("Invalid MNIST label header")

        magic, count = struct.unpack(">II", header)

        if magic != 2049:
            raise ValueError("Invalid MNIST label magic number")

        raw = file.read()

    if len(raw) != count:
        raise ValueError("MNIST label data length mismatch")

    labels = np.frombuffer(raw, dtype=np.uint8).copy()

    if np.any(labels > 9):
        raise ValueError("MNIST contains an invalid class label")

    return labels


def load_mnist(data_dir="data/mnist"):
    root = Path(data_dir)

    missing = [
        filename
        for filename in MNIST_FILES.values()
        if not (root / filename).is_file()
    ]

    if missing:
        raise FileNotFoundError(f"Missing MNIST files: {missing}")

    train_images = _read_images(root / MNIST_FILES["train_images"])
    train_labels = _read_labels(root / MNIST_FILES["train_labels"])
    test_images = _read_images(root / MNIST_FILES["test_images"])
    test_labels = _read_labels(root / MNIST_FILES["test_labels"])

    if len(train_images) != len(train_labels):
        raise ValueError("Training image and label counts differ")

    if len(test_images) != len(test_labels):
        raise ValueError("Test image and label counts differ")

    return train_images, train_labels, test_images, test_labels
