# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare both byte-array reduction paths with exact Python and OpenCV."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def expected(left, right, width, tolerance):
    hits = [
        (x, y)
        for y in range(len(left))
        for x in range(width)
        if abs(int(left[y, x]) - int(right[y, x])) > tolerance
    ]
    if not hits:
        return 0, 0, 0, 0, 0
    xs, ys = zip(*hits)
    return len(hits), min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1


def cases(rng):
    shapes = [
        (1, 1), (1, 9), (7, 6), (8, 6), (9, 6), (15, 8), (16, 8), (17, 8),
        (63, 8), (64, 8), (65, 8), (81, 29), (127, 8), (128, 8), (129, 8),
    ]
    for width, height in shapes:
        for tolerance in (0, 1, 37, 126, 127, 128, 254, 255):
            left = rng.integers(0, 256, (height, width + 3), dtype=np.uint8)
            right = rng.integers(0, 256, (height, width + 5), dtype=np.uint8)
            yield left, right, width, tolerance
            right[:, :width] = left[:, :width]
            yield left, right, width, tolerance
            for position in ((0, 0), (height - 1, width - 1), (height // 2, width // 2)):
                left[position] = 0
                right[position] = min(255, tolerance + 1)
            yield left, right, width, tolerance


def main(binary):
    subprocess.run([binary, "check"], check=True, timeout=60)
    rng = np.random.default_rng(92058)
    with TemporaryDirectory() as temp:
        a_path = Path(temp) / "a.raw"
        b_path = Path(temp) / "b.raw"
        for index, (a, b, width, tolerance) in enumerate(cases(rng), start=1):
            height, a_stride = a.shape
            b_stride = b.shape[1]
            a_path.write_bytes(a.tobytes())
            b_path.write_bytes(b.tobytes())
            answer = expected(a, b, width, tolerance)
            _, mask = cv2.threshold(cv2.absdiff(a[:, :width], b[:, :width]), tolerance, 255, cv2.THRESH_BINARY)
            assert answer == (cv2.countNonZero(mask), *cv2.boundingRect(mask))
            args = map(str, (a_path, b_path, width, height, a_stride, b_stride, tolerance))
            got = subprocess.check_output([binary, *args], text=True, timeout=10)
            assert tuple(map(int, got.split())) == answer, (index, answer, got)
    print(f"Validated every byte pair at 255 comparison limits and {index} full-frame cases")


if __name__ == "__main__":
    main(sys.argv[1])
