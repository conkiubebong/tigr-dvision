# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare packed Gray8 edge masks with the OpenCV CPU implementation."""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile

import cv2
import numpy as np


def pixels(w, h, pattern, seed):
    y, x = np.indices((h, w))
    if pattern == 0:
        return np.full((h, w), 179, dtype=np.uint8)
    if pattern == 1:
        return (255 * (x >= w // 2)).astype(np.uint8)
    if pattern == 2:
        return ((x + y * 3) * 5 % 256).astype(np.uint8)
    if pattern == 3:
        contrast = np.select((y < h // 3, y < 2 * h // 3), (220, 60), default=110)
        return (contrast * (x + y // 3 > w // 2)).astype(np.uint8)
    if pattern == 4:
        return (255 * ((x // 2 + y // 2) % 2)).astype(np.uint8)
    return np.random.default_rng(seed).integers(0, 256, (h, w), dtype=np.uint8)


def invoke(driver, *args):
    return subprocess.run([str(driver), *map(str, args)], capture_output=True, text=True,
                          check=True, timeout=60)


def fixture(path, w, h, step, active):
    padded = np.full((h, step), 241, dtype=np.uint8)
    padded[:, :w] = active
    path.write_bytes(padded.tobytes())
    return padded[:, :w]


def verify(driver, memory):
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    cv2.ocl.setUseOpenCL(False)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input.gray8"
        sizes = ((1, 1), (1, 9), (10, 1), (2, 9), (8, 2), (5, 7), (13, 11), (33, 19), (79, 43))
        cutoffs = ((0, 0), (23.4, 115.7), (2000, 3800), (185, 47), (-5, 100),
                   (120, 120), (250, 300), (409.5, 1019.5), (50, 1000000))
        modes = ("alloc", "into", "alias", "stable")
        tested = 0
        for size_index, (w, h) in enumerate(sizes):
            for pattern in range(6):
                step = w + (size_index + pattern) % 5
                roi = fixture(source, w, h, step, pixels(w, h, pattern, size_index * 23 + pattern))
                for aperture in (3, 5, 7):
                    for norm_index, norm in enumerate(("l1", "l2")):
                        option = (size_index + pattern + aperture + norm_index)
                        low, high = cutoffs[option % len(cutoffs)]
                        mode = modes[option % len(modes)] if w * h >= 6 else "into"
                        expected = cv2.Canny(roi, low, high, apertureSize=aperture, L2gradient=norm == "l2")
                        for method in (mode, "packed" if option % 2 else "overlap"):
                            result = invoke(driver, method, source, w, h, step, low, high, aperture, norm)
                            actual = np.fromstring(result.stdout, sep=" ", dtype=np.int64).reshape(h, w)
                            np.testing.assert_array_equal(actual, expected, err_msg=str(
                                (w, h, step, pattern, aperture, norm, low, high, method)))
                            tested += 1
        assert invoke(driver, "errors").stdout.strip() == "9"
        print(f"PASS {tested} OpenCV Canny cases, aliasing, strided rows, output tails, workspace reuse and nine errors")
        if memory:
            fixture(source, 33, 19, 35, pixels(33, 19, 5, 845))
            totals = []
            for rounds in ("into", "repeat"):
                result = invoke(driver, rounds, source, 33, 19, 35, 79, 158, 7, "l2")
                match = re.search(r"live=(\d+)", result.stderr)
                assert match, result.stderr
                totals.append(int(match.group(1)))
            assert totals[0] == totals[1], totals
            print(f"PASS Canny live allocations after warmup and 1,000 calls: {totals}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("driver", type=Path)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    verify(args.driver.resolve(), args.memory)
