# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare native uint8 background masks and learned images with OpenCV MOG2."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np


@dataclass
class Options:
    history: int = 500
    threshold: float = 16.0
    shadows: bool = True
    mixtures: int = 5
    generation: float = 9.0
    ratio: float = 0.9
    initial: float = 15.0
    minimum: float = 4.0
    maximum: float = 75.0
    complexity: float = 0.05
    shadow_threshold: float = 0.5
    shadow_value: int = 127


def execute(driver, *args):
    return subprocess.run([str(driver), *map(str, args)], check=True, capture_output=True,
                          text=True, timeout=60)


def reference(options):
    bg = cv2.createBackgroundSubtractorMOG2(options.history, options.threshold, options.shadows)
    bg.setNMixtures(options.mixtures)
    bg.setVarThresholdGen(options.generation)
    bg.setBackgroundRatio(options.ratio)
    bg.setVarInit(options.initial)
    bg.setVarMin(options.minimum)
    bg.setVarMax(options.maximum)
    bg.setComplexityReductionThreshold(options.complexity)
    bg.setShadowThreshold(options.shadow_threshold)
    bg.setShadowValue(options.shadow_value)
    return bg


def frame_options(channels):
    for scenario, sensitivity in (
        ("stationary", Options()),
        ("sensors", Options(history=32, shadows=False)),
        ("move", Options(history=48)),
        ("flicker", Options(history=24, mixtures=3)),
        ("shadows", Options(history=36, shadow_threshold=0.65, shadow_value=101)),
        ("reset", Options(history=25, mixtures=2, ratio=0.72)),
        ("single", Options(history=14, mixtures=1, shadows=False, complexity=0.0)),
        ("prune", Options(history=1, mixtures=2, complexity=0.9)),
        ("variance", Options(history=27, threshold=12.0, initial=25.0, minimum=9.0,
                             maximum=40.0, generation=7.0, complexity=0.025)),
    ):
        yield f"{scenario}-{channels}", sensitivity, make_frames(scenario, channels)


def make_frames(scenario, channels):
    height, width = 9, 13
    ys, xs = np.indices((height, width))
    gray = 52 + (xs * 5 + ys * 3) % 77
    raw = gray if channels == 1 else np.stack((gray, gray // 2 + 18, gray + 26), axis=-1)
    random = np.random.default_rng(1777 + channels)
    for i in range(72):
        frame = raw.copy()
        rate = -1.0
        if scenario == "stationary":
            frame[0, 0] = 0
        elif scenario == "sensors":
            frame = np.clip(frame + random.integers(-4, 5, frame.shape), 0, 255)
        elif scenario in {"move", "variance", "single"} and i > 6:
            left = (i * 2) % (width - 3)
            frame[2:6, left:left + 3] = 210 if channels == 1 else (208, 26, 154)
            rate = 0.1 if scenario == "single" else -1.0
        elif scenario == "flicker" and i > 4:
            frame[:, 2:8] += (0, 24, 62, 88)[i % 4]
        elif scenario == "shadows" and i > 8:
            factor = (0.45, 0.8, 0.9)[(i // 7) % 3]
            frame[2:7, 1:8] = np.rint(frame[2:7, 1:8] * factor)
        elif scenario == "reset":
            frame[:, :5] += (i // 4) % 4 * 20
            rate = 1.0 if i in (23, 51) else (0.0 if 30 <= i < 46 else 0.2)
        elif scenario == "prune":
            rate = 0.9 if i % 5 else 1.0
            frame[:, 2:8] += 40 if i % 3 else 0
        yield frame.astype(np.uint8), rate


def fixture(driver, name, options, frames, root):
    frames = list(frames)
    height, width = frames[0][0].shape[:2]
    channels = 1 if frames[0][0].ndim == 2 else 3
    stride = width * channels + 4
    out_stride = width + 3
    data, config, target = (root / f"{name}.{suffix}" for suffix in ("raw", "cfg", "out"))
    with data.open("wb") as stream:
        for pixels, _ in frames:
            for row in pixels:
                stream.write(row.tobytes() + bytes((33, 121, 87, 19)))
    arguments = [width, height, channels, stride, out_stride, *vars(options).values(), len(frames),
                 *(rate for _, rate in frames)]
    config.write_text("\n".join(map(str, (int(value) if isinstance(value, bool) else value
                                           for value in arguments))) + "\n", encoding="ascii")
    execute(driver, data, config, target, "packed")
    result = target.read_bytes()
    execute(driver, data, config, target, "managed")
    assert target.read_bytes() == result, name
    engine = reference(options)
    masks = 0
    wrong = 0
    wrong_frames = 0
    biggest_image_error = 0
    first_wrong = None
    mask_size = height * out_stride
    image_size = height * width * channels
    for i, (frame, rate) in enumerate(frames):
        output_mask = engine.apply(frame, learningRate=rate)
        output_background = engine.getBackgroundImage()
        offset = i * (mask_size + image_size)
        ours = np.frombuffer(result[offset:offset + mask_size], np.uint8).reshape(height, out_stride)
        assert np.all(ours[:, width:] == 171), (name, i)
        background = np.frombuffer(result[offset + mask_size:offset + mask_size + image_size], np.uint8)
        diff = ours[:, :width] != output_mask
        if diff.any():
            wrong_frames += 1
            if first_wrong is None:
                at = tuple(np.argwhere(diff)[0])
                first_wrong = (i, at, int(ours[at]), int(output_mask[at]))
        wrong += np.count_nonzero(diff)
        masks += width * height
        error = np.abs(background.astype(int) - output_background.reshape(-1).astype(int))
        biggest_image_error = max(biggest_image_error, int(error.max()))
    assert len(result) == len(frames) * (mask_size + image_size)
    return masks, wrong, wrong_frames, biggest_image_error, first_wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    assert execute(args.driver, "check").stdout.startswith("PASS background")
    masks, wrong = 0, 0
    image_error = 0
    with TemporaryDirectory(prefix="dvision-background-") as temporary:
        for channels in (1, 3):
            for name, options, frames in frame_options(channels):
                pixels, differ, frames_differ, error, first = fixture(args.driver, name, options, frames, Path(temporary))
                masks += pixels
                wrong += differ
                image_error = max(image_error, error)
                if args.diagnostic:
                    print(name, differ, frames_differ, error, first)
                else:
                    assert differ == 0 and error <= 1, (name, differ, error, first)
    print(f"Background MOG2 compared with OpenCV {cv2.__version__}: {masks} mask samples, {wrong} unequal, max background error {image_error}")
    if args.memory:
        levels = []
        for rounds in (0, 12, 1008):
            report = execute(args.driver, rounds, "repeat")
            assert report.stdout.strip() == str(rounds)
            match = re.search(r"mem: alloc=(\d+) free=(\d+) live=(\d+)", report.stderr)
            assert match, report.stderr
            levels.append(int(match.group(3)))
            print(report.stderr.strip())
        assert len(set(levels)) == 1, levels


if __name__ == "__main__":
    main()
