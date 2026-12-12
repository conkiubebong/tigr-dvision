# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify normalized correlation and NMS against OpenCV and direct arithmetic."""

import argparse
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def packed(data, pad):
    height, width = data.shape
    buffer = np.full((height, width + pad), 231, dtype=np.uint8)
    buffer[:, :width] = data
    return buffer


def observed(driver, folder, data, template, threshold, all_hits, nms):
    image_path, template_path = folder / "screen.raw", folder / "template.raw"
    image, needle = packed(data, 3), packed(template, 5)
    image_path.write_bytes(image.tobytes())
    template_path.write_bytes(needle.tobytes())
    params = [image_path, data.shape[1], data.shape[0], image.shape[1], template_path, template.shape[1],
              template.shape[0], needle.shape[1], threshold, "all" if all_hits else "best", nms]
    result = run([driver, *map(str, params)], capture_output=True, check=True, timeout=30)
    return [(int(x), int(y), int(score) / 1_000_000)
            for x, y, score in map(bytes.split, result.stdout.splitlines())]


def reference(image, template, threshold, all_hits, nms):
    response = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    height, width = template.shape
    if not all_hits:
        _, score, _, (x, y) = cv2.minMaxLoc(response)
        return [(x, y, score)] if score >= threshold else []
    ys, xs = np.where(response >= threshold)
    boxes = [[int(x), int(y), width, height] for x, y in zip(xs, ys)]
    scores = [float(response[y, x]) for x, y in zip(xs, ys)]
    keep = cv2.dnn.NMSBoxes(boxes, scores, max(0.0, threshold - 0.000001), nms)
    return [(boxes[i][0], boxes[i][1], scores[i]) for i in np.asarray(keep).reshape(-1)]


def direct(image, template):
    model = template.astype(np.float64).reshape(-1)
    model -= model.mean()
    signal = image.astype(np.float64).reshape(-1)
    signal -= signal.mean()
    return float(np.dot(model, signal) / np.sqrt(np.dot(model, model) * np.dot(signal, signal)))


def compare(driver, folder, image, template, threshold, nms, all_hits=True, *, stable_order=True):
    matched = observed(driver, folder, image, template, threshold, all_hits, nms)
    baseline = reference(image, template, threshold, all_hits, nms)
    if not stable_order:
        # FFT rounding may change the ordering of mathematically equal scores.
        matched, baseline = sorted(matched), sorted(baseline)
    assert len(matched) == len(baseline), (image.shape, template.shape, matched, baseline)
    for (x, y, score), (ref_x, ref_y, ref_score) in zip(matched, baseline):
        assert (x, y) == (ref_x, ref_y) and abs(score - ref_score) < 0.000025, (matched, baseline)
        if np.std(template):
            height, width = template.shape
            region = image[y:y + height, x:x + width]
            if np.std(region):
                assert abs(direct(region, template) - score) < 0.000001


def verify(driver, folder):
    random = np.random.default_rng(203)
    for rows, cols in ((6, 7), (17, 19), (33, 29), (6, 64)):
        template = random.integers(20, 125, (rows, cols), dtype=np.uint8)
        image = random.integers(0, 255, (rows * 3 + 2, cols * 4 + 5), dtype=np.uint8)
        image[2:2 + rows, 1:1 + cols] = template * 2 + 3
        image[rows + 1:rows * 2 + 1, cols + 4:cols * 2 + 4] = template + random.integers(0, 20, template.shape)
        image[-rows:, -cols:] = template + random.integers(0, 45, template.shape)
        for threshold in (0.49, 0.85, 0.98):
            compare(driver, folder, image, template, threshold, 0.3)
        compare(driver, folder, image, template, 0.85, 0.3, False)
    image = np.arange(19 * 11, dtype=np.uint8).reshape(11, 19)
    compare(driver, folder, image, np.full((4, 4), 120, dtype=np.uint8), 0.85, 0.3)
    compare(driver, folder, np.full((11, 19), 40, dtype=np.uint8), np.arange(30, dtype=np.uint8).reshape(5, 6),
            0.85, 0.3)
    # Repeated stripes create horizontally overlapping hits with equal scores.
    template = np.tile(np.array([30, 195, 210, 15, 50], dtype=np.uint8), (5, 3))
    image = np.tile(np.array([30, 195, 210, 15, 50], dtype=np.uint8), (5, 8))
    for limit in (0.3, 1.0):
        actual = observed(driver, folder, image, template, 0.99, True, limit)
        assert [x for x, _, _ in actual] == ([0, 10, 20] if limit < 1 else list(range(0, 26, 5)))
    assert not observed(driver, folder, image, np.zeros((6, 1), dtype=np.uint8), 0.85, True, 0.3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="tigr-correlation-") as directory:
        verify(args.driver.resolve(), Path(directory))
    print("PASS OpenCV correlation scores and detections, NMS, affine brightness, padding and flat templates")
