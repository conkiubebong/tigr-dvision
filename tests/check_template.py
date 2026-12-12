# SPDX-License-Identifier: MIT OR Apache-2.0
"""Cross-check native template search against exhaustive integer scoring."""

import argparse
from pathlib import Path
from random import Random
from subprocess import run
from tempfile import TemporaryDirectory


def reference(hay, shape, needle, target, channels, limit):
    w, h, stride = shape
    tw, th, ts = target
    result = (-1, -1, -1)
    for y in range(h - th + 1):
        for x in range(w - tw + 1):
            base = y * stride + x * channels
            score = sum(abs(hay[base + row * stride + col] - needle[row * ts + col])
                        for row in range(th) for col in range(tw * channels))
            if score <= limit:
                result = (x, y, score)
                limit = score - 1
    return result


def run_case(driver, folder, hay, shape, needle, target, channels, limit, *, code=0):
    image = folder / "image.raw"
    sample = folder / "needle.raw"
    image.write_bytes(hay)
    sample.write_bytes(needle)
    params = [image, *shape, sample, *target, channels, limit]
    result = run([driver, *map(str, params)], capture_output=True, check=False, timeout=20)
    assert result.returncode == code, (params, result)
    if code:
        assert not result.stdout and result.stderr
    else:
        actual = tuple(map(int, result.stdout.split()))
        assert actual == reference(hay, shape, needle, target, channels, limit), (params, actual)


def verify(driver, folder):
    random = Random(2099)
    for channels in (1, 2, 3, 4):
        for _ in range(24):
            w, h = random.randint(1, 15), random.randint(1, 12)
            tw, th = random.randint(1, w + 2), random.randint(1, h + 2)
            hs = w * channels + random.randint(0, 7)
            ts = tw * channels + random.randint(0, 7)
            hay = bytearray(random.randbytes(hs * h))
            needle = bytearray(random.randbytes(ts * th))
            if tw <= w and th <= h and random.randint(0, 1):
                x, y = random.randint(0, w - tw), random.randint(0, h - th)
                for row in range(th):
                    offset = (y + row) * hs + x * channels
                    needle[row * ts:row * ts + tw * channels] = hay[offset:offset + tw * channels]
                if random.randint(0, 1):
                    needle[0] ^= 3
            for limit in (0, 3, tw * th * channels * 90):
                run_case(driver, folder, hay, (w, h, hs), needle, (tw, th, ts), channels, limit)
    hay = bytes([1, 2, 1, 2, 3, 3, 1, 2])
    for limit in (0, 1, 100):
        run_case(driver, folder, hay, (4, 2, 4), b"\1\2", (2, 1, 2), 1, limit)
    run_case(driver, folder, hay, (4, 2, 4), b"\2\2", (2, 1, 2), 1, 1)
    for channels, stride, threshold in ((0, 4, 1), (5, 20, 1), (1, 3, 1), (1, 4, -1), (1, 9, 1)):
        run_case(driver, folder, hay, (4, 2, stride), b"\1\2", (2, 1, 2), channels, threshold, code=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="tigr-template-") as directory:
        verify(args.driver.resolve(), Path(directory))
    print("PASS exhaustive reference comparisons, stride, ties, noise, limits and rejection")
