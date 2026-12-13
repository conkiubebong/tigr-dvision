# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify interleaved uint8 resize geometry, coefficients and buffer contracts."""
import argparse
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def pixels(width, height, channels, seed):
    y = np.arange(height, dtype=np.int64)[:, None]
    k = np.arange(width * channels, dtype=np.int64)[None, :]
    data = (y * 173 + k * 93 + (k * (y + 1)) % 251 + seed * 37) & 255
    return data.astype(np.uint8).reshape(height, width, channels)


def driver_output(driver, sw, sh, width, height, channels, source_pad, output_pad, method, seed):
    call = [driver, *map(str, (sw, sh, width, height, channels, source_pad, output_pad, method, seed))]
    raw = subprocess.check_output(call, timeout=45)
    values = np.fromstring(raw.decode("ascii"), sep=" ", dtype=np.int64)
    assert np.all((values >= 0) & (values <= 255))
    assert values[-3:].tolist() == [0xed] * 3
    stride = width * channels + output_pad
    rows = values[:-3].astype(np.uint8).reshape(height, stride)
    assert np.all(rows[:, width * channels:] == 0xed)
    return rows[:, :width * channels].reshape(height, width, channels)


def numpy_center(source, width, height):
    sh, sw, _ = source.shape
    x = ((2 * np.arange(width, dtype=np.int64) + 1) * sw) // (2 * width)
    y = ((2 * np.arange(height, dtype=np.int64) + 1) * sh) // (2 * height)
    return source[y[:, None], x]


def check_buffers(driver, memory):
    for mode in ("verify", "owned", "reject"):
        totals = []
        for rounds in ((0, 10, 1000) if memory else (1000,)):
            result = subprocess.run([driver, mode, str(rounds)], timeout=60, capture_output=True,
                                    check=True, text=True)
            assert result.stdout.startswith("PASS"), result
            if memory:
                stats = re.search(r"mem: alloc=(\d+) free=\d+ live=(\d+)", result.stderr)
                assert stats, result.stderr
                totals.append(tuple(map(int, stats.groups())))
                print(mode, rounds, result.stderr.strip())
        if memory:
            assert len({t[1] for t in totals}) == 1, (mode, totals)
            if mode == "verify":
                assert len({t[0] for t in totals}) == 1, (mode, totals)


def verify(driver, memory=False):
    cv2.setNumThreads(1)
    check_buffers(driver, memory)

    cv5 = int(cv2.__version__.split(".")[0]) >= 5
    cases = [(1, 1, 7, 11), (23, 1, 5, 9), (1, 19, 11, 5), (37, 41, 1, 1),
             (13, 17, 13, 17), (23, 19, 23, 7), (17, 19, 3, 19),
             (32, 24, 16, 12), (34, 18, 17, 9), (10, 6, 5, 3),
             (3, 3, 6, 6), (2, 4, 5, 11), (7, 7, 33, 31), (63, 61, 15, 17),
             (17, 13, 52, 35), (11, 39, 43, 7), (41, 3, 768, 64),
             (37, 16, 768, 32), (33, 2, 256, 128), (509, 5, 997, 7),
             (5, 7, 16384, 1), (32767, 1, 31, 1), (65536, 1, 31, 1), (1, 65536, 1, 31)]
    rng = np.random.default_rng(2003381)
    cases.extend(tuple(map(int, rng.integers(1, 64, 4))) for _ in range(63))
    cases = [(*shape, c) for shape in cases[:24] for c in range(1, 5)] + [
        (*shape, index % 4 + 1) for index, shape in enumerate(cases[24:])]
    methods = {"nearest": cv2.INTER_NEAREST, "linear-exact": cv2.INTER_LINEAR_EXACT}
    matched_exact = "nearest-exact" if cv5 else "nearest-q16"
    methods[matched_exact] = cv2.INTER_NEAREST_EXACT
    for index, (sw, sh, width, height, channels) in enumerate(cases):
        source = pixels(sw, sh, channels, index)
        for method in ("nearest", "nearest-exact", "nearest-q16", "nearest-center", "linear-exact"):
            if method == "nearest-center":
                expected = numpy_center(source, width, height)
            elif method == "nearest-q16" and (cv5 or max(sw, sh) >= 32768):
                # Widen Q16 coefficients for long axes. The pinned OpenCV build
                # overflows its signed coefficient for these input lengths.
                def axis(src, dst):
                    step = ((src << 16) + dst // 2) // dst
                    return ((np.arange(dst, dtype=np.int64) * step + step // 2 - (src & 1))
                            >> 16).clip(0, src - 1)
                expected = source[axis(sh, height)[:, None], axis(sw, width)]
            elif method == "nearest-exact" and not cv5:
                image = Image.fromarray(source[:, :, 0] if channels == 1 else source)
                expected = np.asarray(image.resize((width, height), Image.Resampling.NEAREST))
                expected = expected.reshape(height, width, channels)
            else:
                expected = cv2.resize(source, (width, height), interpolation=methods[method])
                expected = expected.reshape(height, width, channels)
            actual = driver_output(driver, sw, sh, width, height, channels,
                                   index % 5, (index + 2) % 7, method, index)
            np.testing.assert_array_equal(actual, expected, err_msg=(
                f"{method} {sw}x{sh} -> {width}x{height}, c={channels}, seed={index}"))

    # Include all Pillow channel modes and a floating-point centre tie.
    pillow_cases = ((19, 17, 5, 11, 1), (7, 11, 31, 17, 3), (15, 29, 13, 7, 4),
                    (2, 13, 7, 23, 2))
    for sw, sh, width, height, channels in pillow_cases:
        source = pixels(sw, sh, channels, 19)
        image = Image.fromarray(source[:, :, 0] if channels == 1 else source)
        expected = np.asarray(image.resize((width, height), resample=Image.Resampling.NEAREST))
        actual = driver_output(driver, sw, sh, width, height, channels, 3, 2, "nearest-exact", 19)
        np.testing.assert_array_equal(actual, expected.reshape(height, width, channels))
    print(f"PASS {len(cases) * 5} grayscale and color resize cases, 4 Pillow comparisons, "
          "padded layouts, aliasing, reuse and invalid shapes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    verify(args.driver.resolve(), args.memory)
