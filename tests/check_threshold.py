"""Compare Gray8 threshold modes, dry levels and in-place results with independent oracles."""

import argparse
from itertools import product
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np


MODES = {
    "binary": cv2.THRESH_BINARY,
    "binary_inverse": cv2.THRESH_BINARY_INV,
    "truncate": cv2.THRESH_TRUNC,
    "to_zero": cv2.THRESH_TOZERO,
    "to_zero_inverse": cv2.THRESH_TOZERO_INV,
}
METHODS = {"fixed": 0, "otsu": cv2.THRESH_OTSU, "triangle": cv2.THRESH_TRIANGLE}


def execute(driver, *args):
    run = subprocess.run([driver, *map(str, args)], capture_output=True, text=True, timeout=30)
    if run.returncode:
        raise AssertionError((args, run.returncode, run.stdout, run.stderr))
    return run


def entropy(values):
    mass = sum(values)
    return -math.fsum((n / mass) * math.log(n / mass) for n in values if n)


def kapur_oracle(image):
    counts = np.bincount(image.ravel(), minlength=256).tolist()
    levels = [i for i, count in enumerate(counts) if count]
    best_score = -1.0
    best_level = 0
    for level in levels[:-1]:
        score = entropy(counts[:level + 1]) + entropy(counts[level + 1:])
        if score > best_score + 1e-12:
            best_score, best_level = score, level
    return best_level


def compare(drivers, fixture, image, padding, method, mode, cutoff, maximum):
    height, width = image.shape
    source = np.full((height, width + padding), 239, np.uint8)
    source[:, :width] = image
    fixture.write_bytes(source.tobytes())
    expected_level = kapur_oracle(image) if method == "kapur" else cutoff
    flags = MODES[mode] | METHODS.get(method, 0)
    actual_level, expected = cv2.threshold(source[:, :width], expected_level, maximum, flags)
    if method in ("otsu", "triangle"):
        dry_level, dry_pixels = cv2.threshold(source[:, :width], cutoff, maximum, flags | 128)
        assert dry_level == actual_level and dry_pixels is None
    for driver in drivers:
        applied = execute(driver, fixture, width, height, width + padding, method, mode, cutoff, maximum)
        received = np.fromstring(applied.stdout, dtype=np.int32, sep=" ")
        context = (driver.name, image.shape, padding, method, mode, cutoff, maximum)
        assert len(received) == width * height + 1, context
        assert int(received[0]) == actual_level, (context, int(received[0]), actual_level)
        np.testing.assert_array_equal(received[1:], expected.ravel(), err_msg=str(context))


def verify(driver, packed, memory):
    # Pin the scalar reference for tie-sensitive histogram cuts. Check IPP separately.
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    rng = np.random.default_rng(246124)
    shape = (7, 41)
    noise = rng.integers(0, 256, shape, dtype=np.uint8)
    samples = [np.full((2, 9), i, dtype=np.uint8) for i in (0, 1, 127, 128, 254, 255)]
    samples += [np.arange(256, dtype=np.uint8).reshape(4, 64), noise,
                rng.choice(np.array([0, 5, 17, 31, 79, 255], np.uint8), shape,
                           p=[0.41, 0.27, 0.14, 0.09, 0.06, 0.03])]
    samples.append(255 - samples[-1])
    samples.append(np.tile(np.array([7, 7, 17, 240, 240, 240, 250], np.uint8), (3, 3)))
    samples += [rng.integers(0, 256, (3, width), dtype=np.uint8) for width in range(1, 18)]
    samples += [np.array([values], dtype=np.uint8)
                for values in ([0, 3, 6], [4, 6, 8], [0, 3, 3, 4, 5, 6, 7], [50, 62, 80, 131, 171, 182, 241])]
    tests = [(noise, padding, "fixed", mode, cutoff, maximum)
             for mode, cutoff, maximum, padding in product(MODES, (-3.25, -0.5, 0, 127.9, 255, 275.5),
                                                            (-1, 20.5, 21.5, 255, 270), (0, 5))]
    tests += [(sample, n % 5, method, mode, 49.25, 200.5)
              for n, sample in enumerate(samples)
              for method, mode in product(("otsu", "triangle", "kapur"), ("binary", "binary_inverse"))]
    drivers = [driver]
    if packed:
        execute(packed, "packed-check")
        drivers.append(packed)
    with TemporaryDirectory(prefix="dvision-threshold-") as temp:
        fixture = Path(temp) / "gray.raw"
        for case in tests:
            compare(drivers, fixture, *case)
    tied_samples = np.array([[0, 3, 6]], np.uint8)
    portable_cutoff = cv2.threshold(tied_samples, 0, 255, cv2.THRESH_OTSU)[0]
    cv2.ipp.setUseIPP(True)
    optional_ipp_cutoff = cv2.threshold(tied_samples, 0, 255, cv2.THRESH_OTSU)[0]
    print(f"Otsu tie [0, 3, 6] portable={int(portable_cutoff)} IPP enabled={int(optional_ipp_cutoff)}")
    if memory:
        for executable in drivers:
            live = []
            for iterations in (0, 10, 1000):
                result = execute(executable, "memory", iterations)
                assert result.stdout.strip() == str(iterations)
                stats = re.search(r"mem: alloc=(\d+) free=(\d+) live=(\d+)", result.stderr)
                assert stats, result.stderr
                print(f"{executable.name} {iterations} {stats.group(0)}")
                live.append(int(stats.group(3)))
            assert len(set(live)) == 1, (executable, live)
    suffix = " per driver and packed exhaustive cuts" if packed else ""
    print(f"PASS {len(tests)} differential Gray8 threshold cases{suffix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=lambda value: Path(value).resolve())
    parser.add_argument("--packed", type=lambda value: Path(value).resolve())
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    verify(args.driver, args.packed, args.memory)
