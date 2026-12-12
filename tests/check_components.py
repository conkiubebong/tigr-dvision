"""Compare every mask component with flood fill and OpenCV's SAUF labeling."""

import random
import subprocess
import sys
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def flood_fill(mask, width, height, stride, connectivity, min_area):
    visited = set()
    for y in range(height):
        for x in range(width):
            if not mask[y * stride + x] or (x, y) in visited:
                continue
            queue = deque([(x, y)])
            visited.add((x, y))
            xs, ys = [], []
            while queue:
                col, row = queue.popleft()
                xs.append(col)
                ys.append(row)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if not (dx or dy) or (connectivity == 4 and dx and dy):
                            continue
                        nx, ny = col + dx, row + dy
                        if (0 <= nx < width and 0 <= ny < height
                                and (nx, ny) not in visited and mask[ny * stride + nx]):
                            visited.add((nx, ny))
                            queue.append((nx, ny))
            if len(xs) >= min_area:
                yield (min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1,
                       len(xs), sum(xs), sum(ys))


def compare(binary, filename, rows, padding, connectivity, min_area, threshold=1):
    height, width = len(rows), len(rows[0])
    stride = width + padding
    raw = bytes(value for row in rows for value in (*row, *([254] * padding)))
    filename.write_bytes(raw)
    run = subprocess.check_output(
        [binary, str(filename), str(width), str(height), str(stride),
         str(connectivity), str(min_area), str(threshold)], text=True,
    )
    actual = [tuple(map(int, line.split())) for line in run.splitlines()]
    classified = bytes(value >= threshold for value in raw)
    expected = list(flood_fill(classified, width, height, stride, connectivity, min_area))
    assert actual == expected, (width, height, padding, connectivity, min_area, actual, expected)
    mask = np.ndarray((height, width), dtype=np.uint8, buffer=classified, strides=(stride, 1))
    _, _, stats, centroids = cv2.connectedComponentsWithStatsWithAlgorithm(
        mask, connectivity, cv2.CV_32S, cv2.CCL_SAUF,
    )
    reference = [
        (*map(int, stats[i]), round(centroids[i, 0] * stats[i, 4]), round(centroids[i, 1] * stats[i, 4]))
        for i in range(1, len(stats)) if stats[i, 4] >= min_area
    ]
    assert actual == reference, (width, height, connectivity, actual, reference)


def main():
    binary = str(Path(sys.argv[1]).resolve())
    subprocess.run([binary, "check"], check=True)
    cv2.setNumThreads(1)
    rng = random.Random(82418)
    cases = [
        ([[0]], 0),
        ([[255]], 9),
        ([[1, 0, 1], [0, 2, 0], [3, 0, 4]], 1),
        ([[255, 0, 1, 0, 3], [200, 4, 2, 5, 8], [0, 0, 0, 1, 0]], 0),
        ([[1] * 35 for _ in range(13)], 3),
        ([[0] * 35 for _ in range(13)], 2),
        ([[(x + y) % 2 for x in range(31)] for y in range(22)], 5),
        ([[129 if (x // 18 + y // 7) % 2 else 0 for x in range(71)]
          for y in range(37)], 7),
        ([[1 if (x == 18 or y == 32) else 0 for x in range(37)] for y in range(33)], 3),
    ]
    for width in (1, 2, 7, 8, 9, 15, 16, 17, 41, 64, 129):
        for density in (0.04, 0.25, 0.5, 0.9):
            height = rng.randrange(2, 22)
            rows = [
                [rng.randrange(1, 256) if rng.random() < density else 0 for _ in range(width)]
                for _ in range(height)
            ]
            cases.append((rows, rng.randrange(0, 13)))
    with TemporaryDirectory() as scratch:
        filename = Path(scratch) / "mask.raw"
        for rows, padding in cases:
            for connectivity in (4, 8):
                for min_area in (1, 3):
                    compare(binary, filename, rows, padding, connectivity, min_area)
        # Test every threshold against both sides of its inclusive boundary,
        # long homogeneous runs, mixed lanes and an incomplete final word.
        for threshold in range(256):
            below = max(0, threshold - 1)
            above = min(255, threshold + 1)
            rows = [
                [below] * 10 + [threshold] * 15 + [above] * 9 + [below] * 5,
                [threshold] * 9 + [below, 255, below, 0, above, below, threshold, 0] * 3 + [below] * 6,
                [rng.randrange(256) for _ in range(39)],
            ]
            compare(binary, filename, rows, threshold % 9, 4 + (threshold % 2) * 4, 1, threshold)
    print(f"PASS {len(cases) * 4 + 256} mask cases against flood fill and OpenCV")


if __name__ == "__main__":
    main()
