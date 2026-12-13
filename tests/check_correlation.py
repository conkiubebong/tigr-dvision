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


def exhaustive_scores(image, template):
    model = template.astype(np.int64)
    count = model.size
    patches = np.lib.stride_tricks.sliding_window_view(image, model.shape).astype(np.int64)
    totals = patches.sum(axis=(-2, -1))
    squares = (patches * patches).sum(axis=(-2, -1))
    dots = (patches * model).sum(axis=(-2, -1))
    energies = count * squares - totals * totals
    reference_energy = count * (model * model).sum() - model.sum() ** 2
    denominator = np.sqrt(energies.astype(np.float64) * reference_energy)
    covariance = count * dots - totals * model.sum()
    return np.divide(covariance, denominator, out=np.zeros_like(denominator), where=denominator != 0)


def verify_screened(driver, folder):
    random = np.random.default_rng(9851)
    for variation in (3, 100):
        template = random.integers(120 - variation, 121 + variation, (10, 13), dtype=np.uint8)
        source = random.integers(0, 256, (42, 73), dtype=np.uint8)
        ph, pw = template.shape
        earlier = template.copy()
        earlier[0, 1] ^= 1 if variation == 3 else 12
        higher = template.copy()
        # Perturb a probe position. The heuristic seed does not get to veto it.
        higher[ph // 2, 0] ^= 1 if variation == 3 else 4
        source[2:2 + ph, 1:1 + pw] = earlier
        source[22:22 + ph, 51:51 + pw] = higher
        source[22:22 + ph, 3:3 + pw] = higher
        scores = exhaustive_scores(source, template)
        for floor in (0.85, 0.995, 0.999, 0.999999, 1.0):
            rank, y, x = min((-float(scores[y, x]), y, x)
                             for y, x in np.ndindex(scores.shape))
            found = observed(driver, folder, source, template, floor, False, 0.3)
            assert len(found) == int(-rank >= floor), (variation, floor, rank, found)
            if found:
                assert found[0][:2] == (x, y) and abs(found[0][2] + rank) <= 0.000001
            if floor >= 0.995:
                order = sorted((-float(scores[y, x]), y, x)
                               for y, x in np.ndindex(scores.shape) if scores[y, x] >= floor)
                # IoU=1 keeps every eligible window to check pruning independently of NMS.
                hits = observed(driver, folder, source, template, floor, True, 1.0)
                assert [(y, x) for x, y, _ in hits] == [(y, x) for _, y, x in order]
                assert all(abs(score + rank) <= 0.000001 for (_, _, score), (rank, _, _) in zip(hits, order))


def verify_reduced_contrast(driver, folder):
    rng = np.random.default_rng(55)
    ph, pw = 17, 18
    template = rng.integers(1, 63, (ph, pw), dtype=np.uint8) * 4
    source = rng.integers(0, 256, (46, 71), dtype=np.uint8)
    patch = template // 4 + 27
    patch[0, 0] += 1
    source[1:1 + ph, 2:2 + pw] = patch
    source[24:24 + ph, 41:41 + pw] = patch
    source[24:24 + ph, :pw] = 255 - patch
    target_score = direct(patch, template)
    assert target_score > 0.9999
    for floor in (0.85, 0.9999):
        best = observed(driver, folder, source, template, floor, False, 0.3)
        assert len(best) == 1 and best[0][:2] == (2, 1)
        assert abs(best[0][2] - target_score) < 0.000001
    hits = observed(driver, folder, source, template, 0.9999, True, 0.3)
    assert [(x, y) for x, y, _ in hits] == [(2, 1), (41, 24)]
    source[24:24 + ph, 41:41 + pw] = template // 4 + 27
    assert observed(driver, folder, source, template, 0.85, False, 0.3) == [(41, 24, 1.0)]



def verify_noisy_match(driver, folder):
    rng = np.random.default_rng(12879)
    height, width = 21, 19
    template = rng.integers(0, 256, (height, width), dtype=np.uint8)
    source = rng.integers(0, 256, (54, 65), dtype=np.uint8)
    noise = rng.integers(-5, 6, template.shape)
    better = np.clip(template.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    extra = rng.integers(-2, 3, template.shape)
    earlier = np.clip(template.astype(np.int16) + noise + extra, 0, 255).astype(np.uint8)
    source[2:2 + height, 2:2 + width] = earlier
    source[31:31 + height, 4:4 + width] = better
    source[31:31 + height, 43:43 + width] = better
    scores = exhaustive_scores(source, template)
    assert scores[31, 4] == scores[31, 43] > scores[2, 2] > 0.998
    confidence = scores[31, 4]
    for floor in (0.85, confidence - 0.000002, confidence + 0.000002):
        hits = observed(driver, folder, source, template, floor, False, 0.3)
        if floor < confidence:
            assert len(hits) == 1 and hits[0][:2] == (4, 31)
            assert abs(hits[0][2] - confidence) < 0.000001
        else:
            assert hits == []


def verify_dense_order(driver, folder):
    rng = np.random.default_rng(791)
    template = rng.integers(0, 256, (2, 3), dtype=np.uint8)
    image = rng.integers(0, 256, (35, 53), dtype=np.uint8)
    scores = exhaustive_scores(image, template)
    threshold = 0.2
    expected = sorted(
        (-float(scores[y, x]), y, x)
        for y, x in np.ndindex(scores.shape)
        if scores[y, x] >= threshold
    )
    assert len(expected) > 400
    actual = observed(driver, folder, image, template, threshold, True, 1.0)
    assert [(y, x) for x, y, _ in actual] == [(y, x) for _, y, x in expected]
    assert all(abs(score + negative) <= 0.000001
               for (_, _, score), (negative, _, _) in zip(actual, expected))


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
        verify_screened(args.driver.resolve(), Path(directory))
        verify_reduced_contrast(args.driver.resolve(), Path(directory))
        verify_noisy_match(args.driver.resolve(), Path(directory))
        verify_dense_order(args.driver.resolve(), Path(directory))
    print("PASS OpenCV correlation scores and detections, NMS, affine brightness, padding and flat templates")
