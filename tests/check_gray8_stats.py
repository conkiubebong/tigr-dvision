# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify exact Gray8 histograms, ranked bounds and contrast output."""

import argparse
from pathlib import Path
from subprocess import check_output
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def reference(pixels, low, high):
    flat = sorted(pixels.ravel().tolist())
    size = len(flat)
    lo = flat[max(0, (size * low + 9999) // 10000 - 1)]
    hi = flat[max(0, (size * high + 9999) // 10000 - 1)]
    span = hi - lo
    indices = np.arange(256, dtype=np.int32)
    if span:
        indices = (np.clip(indices - lo, 0, span) * 255 + span // 2) // span
    return cv2.LUT(pixels, indices.astype(np.uint8))


def verify(driver, path):
    check_output([driver, "check"], timeout=10)
    rng = np.random.default_rng(18493)
    for width, height, pad in ((1, 1, 1), (1, 23, 2), (7, 1, 0),
                               (8, 8, 0), (17, 9, 7), (127, 53, 33)):
        pixels = rng.integers(25, 230, size=(height, width + pad), dtype=np.uint8)
        pixels[:, width:] = 254
        for low, high in ((0, 10000), (100, 9900), (1650, 7800), (4937, 5063)):
            path.write_bytes(pixels.tobytes())
            args = map(str, (path, width, height, width + pad, low, high))
            raw = check_output([driver, *args], timeout=10).split()
            actual = np.asarray(raw, dtype=np.int64)
            view = pixels[:, :width]
            expected_counts = np.bincount(view.ravel(), minlength=256)
            np.testing.assert_array_equal(actual[:256], expected_counts)
            np.testing.assert_array_equal(actual[256:].reshape(view.shape), reference(view, low, high))
        pixels[:, :width] = 93
        path.write_bytes(pixels.tobytes())
        args = map(str, (path, width, height, width + pad, 0, 10000))
        raw = check_output([driver, *args], timeout=10).split()
        expected_counts = np.zeros(256, dtype=np.int64)
        expected_counts[93] = width * height
        expected = np.concatenate((expected_counts, pixels[:, :width].ravel()))
        np.testing.assert_array_equal(np.asarray(raw, dtype=np.int64), expected)
    pixels = np.full((41, 103), 72, dtype=np.uint8)
    pixels[:, 97:] = 254
    pixels[4:34, 17:31] = rng.integers(25, 230, size=(30, 14), dtype=np.uint8)
    pixels[20:40, 32:91] = 110
    path.write_bytes(pixels.tobytes())
    args = map(str, (path, 97, 41, 103, 100, 9900))
    actual = np.asarray(check_output([driver, *args], timeout=10).split(), dtype=np.int64)
    view = pixels[:, :97]
    np.testing.assert_array_equal(actual[:256], np.bincount(view.ravel(), minlength=256))
    np.testing.assert_array_equal(actual[256:].reshape(view.shape), reference(view, 100, 9900))
    for values in ([0, 128, 255], [10, 11, 12]):
        path.write_bytes(bytes(values))
        args = map(str, (path, 3, 1, 3, 0, 10000))
        actual = np.asarray(check_output([driver, *args], timeout=10).split(), dtype=np.int64)
        np.testing.assert_array_equal(actual[256:], [0, 128, 255])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        verify(args.driver.resolve(), Path(temp) / "image.gray")
    print("PASS histograms, rank limits, exact contrast, padded rows, reuse and aliasing")
