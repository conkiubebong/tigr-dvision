# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare each distance pixel with enumeration and OpenCV."""
import argparse
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np


METRICS = {"l2": cv2.DIST_L2, "l1": cv2.DIST_L1, "chessboard": cv2.DIST_C}


def execute(driver, *args):
    result = subprocess.run([driver, *map(str, args)], check=True, capture_output=True,
                            text=True, timeout=30)
    return result


def sites(width, height, seed, pattern):
    mask = np.zeros((height, width), dtype=bool)
    state = seed
    for y in range(height):
        for x in range(width):
            state = state * 48271 % 2147483647
            mask[y, x] = (
                False, True, x == seed % width and y == seed // width % height,
                state % 31 == 0, state % 4 != 0, (x + 2 * y) % 7 == 0,
            )[pattern]
    return mask


def exact(mask, metric):
    if not mask.any():
        return np.full(mask.shape, -1, dtype=np.int64)
    yy, xx = np.indices(mask.shape, dtype=np.int64)
    result = np.full(mask.shape, np.iinfo(np.int64).max, dtype=np.int64)
    for y, x in np.argwhere(mask):
        dx, dy = np.abs(xx - x), np.abs(yy - y)
        if metric == "l2":
            distance = dx * dx + dy * dy
        elif metric == "l1":
            distance = dx + dy
        else:
            distance = np.maximum(dx, dy)
        np.minimum(result, distance, out=result)
    return result


def floats(raw, metric):
    result = raw.astype(np.float64)
    result[raw < 0] = np.inf
    if metric == "l2":
        np.sqrt(result, out=result)
    return result


def compare(driver, case, mode):
    w, h, step, seed, pattern, polarity, metric = case
    mask = sites(w, h, seed, pattern)
    grid = exact(mask, metric)
    real = floats(grid, metric)
    result = execute(driver, mode, *case, 3).stdout
    actual = np.fromstring(result, dtype=np.int64, sep=" ")
    if mode == "grid":
        np.testing.assert_array_equal(actual.reshape(h, w), grid, err_msg=str(case))
    else:
        if mode == "reuse":
            actual = actual.reshape(h, w, 2)
            np.testing.assert_array_equal(actual[..., 0], grid, err_msg=str(case))
            actual = actual[..., 1]
        else:
            actual = actual.reshape(h, w)
        out = actual.view(np.float64)
        np.testing.assert_allclose(out, real, rtol=4e-15, atol=0, err_msg=str(case))
    if mask.any():
        cv = cv2.distanceTransform(np.where(mask, 0, 255).astype(np.uint8), METRICS[metric],
                                   cv2.DIST_MASK_PRECISE if metric == "l2" else cv2.DIST_MASK_3)
        np.testing.assert_allclose(real, cv, rtol=2e-7, atol=0, err_msg=str(case))


def verify(driver, memory=None):
    cv2.setNumThreads(1)
    case_count = 0
    shapes = ((1, 1), (1, 67), (63, 1), (2, 11), (9, 2), (8, 7), (17, 21),
              (35, 18), (18, 35), (300, 2), (2, 311))
    for index, (w, h) in enumerate(shapes):
        for pattern in range(6):
            if max(w, h) > 100 and pattern not in (0, 2, 3):
                continue
            for number, metric in enumerate(METRICS):
                polarity = "zero" if (pattern + number + index) % 2 else "nonzero"
                step = w + ((index + pattern) % 7)
                case = (w, h, step, 43 + index * 17 + pattern * 71, pattern, polarity, metric)
                mode = ("grid", "float", "reuse")[(pattern + index + number) % 3]
                compare(driver, case, mode)
                case_count += 1
    for metric in METRICS:
        for polarity in ("zero", "nonzero"):
            compare(driver, (11, 13, 16, 311, 2, polarity, metric), "reuse")
            case_count += 1
    assert execute(driver, "errors").stdout.strip() == "5"
    print(f"PASS {case_count} distance cases, five validation errors, output tails and workspace reuse")
    if memory is not None:
        for mode in ("repeat", "repeat_float"):
            stats = []
            for rounds in (0, 10, 1000):
                result = execute(memory, mode, 35, 18, 38, 109, 3, "zero", "l2", rounds)
                assert int(result.stdout) == rounds
                match = re.search(r"mem: alloc=(\d+) free=\d+ live=(\d+) peak=(\d+)", result.stderr)
                assert match, result.stderr
                stats.append(tuple(map(int, match.groups())))
            assert stats[0][:2] == stats[1][:2] == stats[2][:2], stats
            assert stats[2][2] <= stats[0][2] + 64, stats
            print(f"PASS {mode} with allocation counters {stats}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=lambda p: Path(p).resolve())
    parser.add_argument("--mem-driver", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    verify(args.driver, args.mem_driver)
