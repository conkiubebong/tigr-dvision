"""Compare strided Gray8 morphology, reusable buffers and aliasing with OpenCV."""

import argparse
from itertools import product
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np


OPS = {
    "erode": cv2.MORPH_ERODE,
    "dilate": cv2.MORPH_DILATE,
    "open": cv2.MORPH_OPEN,
    "close": cv2.MORPH_CLOSE,
    "gradient": cv2.MORPH_GRADIENT,
    "tophat": cv2.MORPH_TOPHAT,
    "blackhat": cv2.MORPH_BLACKHAT,
}
BORDERS = {
    "constant": cv2.BORDER_CONSTANT,
    "replicate": cv2.BORDER_REPLICATE,
    "reflect": cv2.BORDER_REFLECT,
    "reflect101": cv2.BORDER_REFLECT_101,
}


def execute(executable, *args):
    run = subprocess.run([executable, *map(str, args)], capture_output=True, text=True, timeout=30)
    if run.returncode:
        raise AssertionError((args, run.returncode, run.stderr))
    return run


def pixels(size, seed):
    state = seed
    values = bytearray(size)
    for i in range(size):
        state = (state * 48271) % 2147483647
        values[i] = (state >> 10) & 255
    return np.frombuffer(values, dtype=np.uint8)


def compare(exe, mode, shape, size, anchor, iterations, border, value, op, mask, seed):
    width, height, stride = shape
    kw, kh = size
    source = pixels(stride * height + 3, seed)
    image = source[:stride * height].reshape(height, stride)[:, :width].copy()
    element = np.ones((kh, kw), np.uint8) if mask == "rect" else np.array(list(mask), np.uint8).reshape(kh, kw)
    kwargs = dict(anchor=anchor, iterations=iterations, borderType=BORDERS[border])
    if value >= 0:
        kwargs["borderValue"] = value
    if op == "erode" or op == "dilate":
        expected = getattr(cv2, op)(image, element, **kwargs)
    else:
        expected = cv2.morphologyEx(image, OPS[op], element, **kwargs)
    result = execute(exe, mode, *shape, *size, *anchor, iterations, border, value, op, mask, seed, 0)
    actual = np.fromstring(result.stdout, dtype=np.int32, sep=" ")
    samples = width * height
    np.testing.assert_array_equal(actual[:samples], expected.ravel(),
                                  err_msg=str((mode, shape, size, anchor, iterations, border, value, op, mask)))
    if mode == "alias":
        np.testing.assert_array_equal(actual[samples:], source[samples:])
    elif mode == "into":
        np.testing.assert_array_equal(actual[samples:], [209, 209, 209])
    else:
        assert actual.size == samples


def verify(exe, mem_driver=None):
    cases = []
    for op, border, mask in product(OPS, BORDERS, ("rect", "010111010")):
        cases.append(("into", (17, 9, 23), (3, 3), (-1, -1), 2, border, -1, op, mask, 731))
    for op in OPS:
        cases.append(("into", (16, 8, 20), (3, 3), (-1, -1), 1, "constant", 83, op, "rect", 731))
        cases.append(("alias", (7, 9, 13), (6, 4), (0, 3), 3, "reflect101", -1, op, "rect", 391))
        cases.append(("alias", (9, 7, 18), (3, 3), (0, 2), 3, "constant", 177, op, "101001110", 709))
        cases.append(("return", (1, 7, 3), (9, 19), (8, 0), 1, "reflect", -1, op, "rect", 151))
        cases.append(("alias", (5, 1, 9), (1, 7), (0, 2), 0, "replicate", -1, op, "rect", 476))
        cases.append(("into", (13, 7, 17), (1, 1), (-1, -1), 1, "constant", -1, op, "rect", 731))
    for border in BORDERS:
        cases.append(("alias", (1, 1, 4), (8, 7), (7, 0), 3, border, 123, "erode", "rect", 8))
        cases.append(("into", (11, 9, 17), (4, 5), (2, 3), 2, border, 229, "dilate", "rect", 99))
    for case in cases:
        compare(exe, *case)
    shapes = {"rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS,
              "ellipse": cv2.MORPH_ELLIPSE, "diamond": cv2.MORPH_DIAMOND}
    for (name, code), size in product(shapes.items(), ((1, 8), (5, 1), (2, 2), (4, 5), (7, 45))):
        anchor = (size[0] - 1, 0)
        result = execute(exe, "mask", 1, 1, 1, *size, *anchor, 0, "constant", -1, "erode", name, 1, 0)
        actual = np.fromstring(result.stdout, dtype=np.int32, sep=" ")
        expected = cv2.getStructuringElement(code, size, anchor)
        np.testing.assert_array_equal(actual, expected.ravel(), err_msg=str((name, size, anchor)))
    assert execute(exe, "errors", *([0] * 14)).stdout.strip() == "5"
    print(f"PASS {len(cases)} Gray8 OpenCV cases, 20 structuring masks and five pre-write rejection checks")
    if mem_driver is not None:
        guard = re.compile(r"mem: alloc=(\d+) free=\d+ live=(\d+) peak=(\d+)")
        counts = []
        for count in (0, 10, 1000):
            run = execute(mem_driver, "repeat", 13, 11, 17, 5, 3, -1, -1, 1, "constant",
                          -1, "gradient", "rect", 731, count)
            match = guard.search(run.stderr)
            assert match, run.stderr
            counts.append(tuple(map(int, match.groups())))
        assert counts[0][:2] == counts[1][:2] == counts[2][:2], counts
        assert counts[2][2] <= counts[1][2] + 64, counts
        print("PASS steady workspace reuse", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=lambda value: Path(value).resolve())
    parser.add_argument("--mem-driver", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    verify(args.driver, args.mem_driver)
