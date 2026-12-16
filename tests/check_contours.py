# SPDX-License-Identifier: MIT OR Apache-2.0
"""Pixel chains, retrieval links and geometry against pinned OpenCV."""

import argparse
import ast
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import cv2
import numpy as np


def masks(quick=False):
    rng = np.random.default_rng(38109)
    stop = 32 if quick else 512
    for bits in range(stop):
        yield np.array([(bits >> j) & 1 for j in range(9)], dtype=np.uint8).reshape(3, 3)
    sizes = [(1, 1), (1, 23), (17, 1), (2, 2), (7, 19), (24, 26)]
    for h, w in sizes:
        for level in (0, 0.15, 0.5, 0.8, 1):
            for _ in range(1 if quick else 3):
                yield (rng.random((h, w)) < level).astype(np.uint8) * 131

    nested = np.zeros((57, 75), dtype=np.uint8)
    nested[:47, :52] = 255
    nested[3:42, 3:48] = 0
    nested[6:39, 6:43] = 87
    nested[11:33, 13:39] = 0
    nested[16:28, 19:33] = 255
    nested[1:19, 61:65] = 255
    nested[42:50, 62:72] = 255
    nested[44:48, 64:70] = 0
    yield nested
    yield cv2.flip(nested, 1)
    yield np.rot90(nested).copy()
    lines = np.zeros((20, 29), dtype=np.uint8)
    for x in range(12):
        lines[x, x + 2] = 1
        lines[x + 5, 23 - x] = 255
    lines[15, 7:18] = 203
    yield lines
    yield np.indices((16, 16)).sum(axis=0).astype(np.uint8) & 1


def fixture(path, quick=False):
    records = []
    expected = []
    for i, mask in enumerate(masks(quick)):
        height, width = mask.shape
        stride = width + (i % 5)
        pixels = np.full((height, stride), 213, dtype=np.uint8)
        pixels[:, :width] = mask
        x = i % 13 - 8
        y = 6 - i % 11
        for mode in (cv2.RETR_EXTERNAL, cv2.RETR_LIST, cv2.RETR_CCOMP, cv2.RETR_TREE):
            for method in (cv2.CHAIN_APPROX_NONE, cv2.CHAIN_APPROX_SIMPLE):
                records.append(struct.pack("<IIIIIii", width, height, stride, mode, method, x, y) + pixels.tobytes())
                contours, hierarchy = cv2.findContours(mask, mode, method, offset=(x, y))
                links = hierarchy[0].tolist() if hierarchy is not None else []
                expected.append((contours, links))
    path.write_bytes(struct.pack("<I", len(expected)) + b"".join(records))
    return expected


def run(exe, *args):
    p = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, (args, p.stderr, p.stdout[-200:])
    return p


def validate(text, expected):
    lines = iter(text.splitlines())
    for index, (contours, hierarchy) in enumerate(expected):
        observed = int(next(lines))
        assert observed == len(contours), (index, observed, len(contours))
        for i, target in enumerate(contours):
            parts = next(lines).split(" ", 12)
            assert list(map(int, parts[:4])) == hierarchy[i], (index, i, parts[:4], hierarchy[i])
            assert ast.literal_eval(parts[12]) == target.reshape(-1).tolist(), (index, i, parts[12], target)
            assert int(parts[5]) == int(cv2.contourArea(target, oriented=True) * 2), (index, i, parts)
            assert np.isclose(float(parts[6]), cv2.arcLength(target, True), rtol=1e-7, atol=1e-7), (index, i, parts)
            assert np.isclose(float(parts[7]), cv2.arcLength(target, False), rtol=1e-7, atol=1e-7), (index, i, parts)
            assert list(map(int, parts[8:12])) == list(cv2.boundingRect(target)), (index, i, parts)
    assert next(lines, None) is None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("driver", type=lambda path: Path(path).resolve())
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    assert cv2.__version__ in ("4.12.0", "5.1.0"), cv2.__version__
    cv2.setNumThreads(1)
    if hasattr(cv2, "ocl"):
        cv2.ocl.setUseOpenCL(False)
    with tempfile.TemporaryDirectory(prefix="dvision-contours-") as work:
        path = Path(work) / "cases.bin"
        expected = fixture(path, args.quick)
        for mode in ("managed", "packed"):
            validate(run(args.driver, mode, path).stdout, expected)
    print(f"PASS {len(expected)} exact contour and hierarchy cases per input layout with OpenCV {cv2.__version__}")
    short = run(args.driver, "memory", 0)
    long = run(args.driver, "memory", 1000)
    assert "PASS contour" in long.stdout
    if args.memory:
        live = []
        for result in (short, long):
            match = re.search(r"mem: alloc=\d+ free=\d+ live=(\d+)", result.stderr)
            assert match, result.stderr
            live.append(int(match.group(1)))
        assert live[0] == live[1], (short.stderr, long.stderr)
        print(f"Stable live allocations at {live[1]} after 1001 rounds")


if __name__ == "__main__":
    main()
