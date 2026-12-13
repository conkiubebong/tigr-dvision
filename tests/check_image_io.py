"""Check native DVision image I/O against Pillow and OpenCV."""

import argparse
import re
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

import cv2
import numpy as np
from PIL import Image, TiffImagePlugin


def execute(exe, mode, path, index, budget, check=True):
    return subprocess.run([exe, mode, path, str(index), str(budget)], check=check,
                          capture_output=True, text=True, timeout=20)


def decode(exe, path, index=0, mode="open", budget=16_777_216):
    run = execute(exe, mode, path, index, budget)
    header, values = run.stdout.split("\n", 1)
    codec, *fields = header.split()
    width, height, channels, depth, stride, actual_index, delay, repeat, orientation = map(int, fields)
    assert actual_index == index
    assert stride == width * channels * (depth // 8)
    pixels = bytes(map(int, values.split()))
    assert len(pixels) == height * stride
    dtype = np.uint8 if depth == 8 else ">u2"
    samples = np.frombuffer(pixels, dtype=dtype).reshape((height, width, channels))
    return codec, samples, delay, repeat, orientation


def expect(exe, path, kind, reference, index=0, mode="open", tolerance=0):
    codec, data, delay, repeat, orientation = decode(exe, path, index, mode)
    expected = reference[:, :, None] if reference.ndim == 2 else reference
    assert codec == kind and data.shape == expected.shape, (path, codec, data.shape, expected.shape)
    if tolerance:
        assert np.max(np.abs(data.astype(np.int32) - expected)) <= tolerance, path
    else:
        np.testing.assert_array_equal(data, expected, err_msg=str(path))
    return delay, repeat, orientation


def png_chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def png_file(path, width, height, depth, color, scanlines, interlace=0, compression=6):
    info = struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, interlace)
    encoded = zlib.compress(scanlines, compression)
    split = len(encoded) // 2
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", info)
                     + png_chunk(b"IDAT", encoded[:split]) + png_chunk(b"IDAT", encoded[split:])
                     + png_chunk(b"IEND", b""))


def opencv_unchanged(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def paeth(a, b, c):
    prediction = a + b - c
    return min((a, b, c), key=lambda sample: abs(prediction - sample))


def filtered_rows(raster, bpp, first_filter=0):
    result = bytearray()
    rows = np.ascontiguousarray(raster).view(np.uint8).reshape(raster.shape[0], -1).tolist()
    for y, row in enumerate(rows):
        kind = (first_filter + y) % 5
        result.append(kind)
        for x, value in enumerate(row):
            a = row[x - bpp] if x >= bpp else 0
            b = rows[y - 1][x] if y else 0
            c = rows[y - 1][x - bpp] if y and x >= bpp else 0
            predictors = (0, a, b, (a + b) // 2, paeth(a, b, c))
            result.append((value - predictors[kind]) & 255)
    return result


def adam7(rgba):
    result = bytearray()
    for x0, y0, dx, dy in ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
                            (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)):
        reduced = rgba[y0::dy, x0::dx]
        if reduced.size:
            result.extend(filtered_rows(reduced, 4, first_filter=(x0 + y0) % 5))
    return result


def png_cases(exe, root, rgb, alpha):
    rgba = np.dstack((rgb, alpha))
    gray = rgb[:, :, 0]
    la = np.dstack((gray, alpha))
    for name, raster in (("RGB", rgb), ("RGBA", rgba), ("L", gray), ("LA", la)):
        path = root / f"ảnh-{name}.png"
        Image.fromarray(raster).save(path)
        expect(exe, path, "PNG", np.asarray(Image.open(path)))
        expect(exe, path, "PNG", raster, mode="bytes")
    palette = Image.fromarray((gray % 4).astype(np.uint8)).convert("P")
    palette.putpalette([12, 34, 56, 100, 110, 120, 0, 135, 250, 255, 55, 0] + [0] * 756)
    path = root / "palette.png"
    palette.save(path, bits=2, transparency=b"\x00\x55\xbb\xff")
    expect(exe, path, "PNG", np.asarray(Image.open(path).convert("RGBA")))
    path = root / "bilevel.png"
    Image.fromarray(gray > 127).save(path)
    expect(exe, path, "PNG", np.asarray(Image.open(path).convert("L")))

    path = root / "filters.png"
    png_file(path, rgb.shape[1], rgb.shape[0], 8, 2, filtered_rows(rgb, 3))
    expect(exe, path, "PNG", np.asarray(Image.open(path)))
    path = root / "stored.png"
    png_file(path, rgb.shape[1], rgb.shape[0], 8, 2, filtered_rows(rgb, 3), compression=0)
    expect(exe, path, "PNG", rgb)
    path = root / "adam7.png"
    png_file(path, rgba.shape[1], rgba.shape[0], 8, 6, adam7(rgba), interlace=1)
    expect(exe, path, "PNG", np.asarray(Image.open(path)))
    rgb16 = (rgb.astype(np.uint16) * 257 + 1).astype(">u2")
    path = root / "deep-color.png"
    raw = b"".join(b"\x00" + row.tobytes() for row in rgb16)
    png_file(path, rgb.shape[1], rgb.shape[0], 16, 2, raw)
    bgr = opencv_unchanged(path)
    assert bgr.dtype == np.uint16
    expect(exe, path, "PNG", bgr[..., ::-1])
    path = root / "deep-gray.png"
    Image.fromarray(gray.astype(np.uint16) * 257).save(path)
    expect(exe, path, "PNG", opencv_unchanged(path))


def png_filter_boundaries(exe, root):
    rng = np.random.default_rng(1117)
    for channels, color in ((1, 0), (2, 4), (3, 2), (4, 6)):
        for depth, dtype in ((8, np.uint8), (16, ">u2")):
            bpp = channels * (depth // 8)
            for width in (1, 21):
                raster = rng.integers(0, 1 << depth, size=(7, width, channels)).astype(dtype)
                for first_filter in (2, 3, 4):
                    path = root / f"rows-{channels}-{depth}-{width}-{first_filter}.png"
                    png_file(path, width, 7, depth, color, filtered_rows(raster, bpp, first_filter))
                    expect(exe, path, "PNG", raster)


def other_formats(exe, root, rgb, alpha):
    for progressive in (False, True):
        for label, source in (("gray", rgb[:, :, 0]), ("color", rgb)):
            path = root / f"{label}-{progressive}.jpg"
            Image.fromarray(source).save(path, quality=89, subsampling=0, progressive=progressive)
            expect(exe, path, "JPEG", np.asarray(Image.open(path)), tolerance=4)
    for source, label in ((Image.fromarray(rgb), "color"), (Image.fromarray(rgb).quantize(colors=16), "palette")):
        path = root / f"{label}.bmp"
        source.save(path)
        expect(exe, path, "BMP", np.asarray(Image.open(path).convert("RGB")))

    path = root / "animation.gif"
    frames = [Image.fromarray(np.roll(rgb, x, axis=1)) for x in (0, 2, 4)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[20, 30, 50],
                   loop=2, disposal=2)
    with Image.open(path) as opened:
        for index, expected_delay in enumerate((2, 3, 5)):
            opened.seek(index)
            delay, repeat, _ = expect(exe, path, "GIF", np.asarray(opened.convert("RGBA")), index=index)
            assert (delay, repeat) == (expected_delay, 2)

    for compression in ("raw", "tiff_lzw", "packbits", "tiff_adobe_deflate"):
        path = root / f"pages-{compression}.tiff"
        frames[0].save(path, save_all=True, append_images=frames[1:], compression=compression)
        with Image.open(path) as opened:
            for page in (0, 1, 2):
                opened.seek(page)
                expect(exe, path, "TIFF", np.asarray(opened), index=page)
    path = root / "directory-growth.tiff"
    sequence = [Image.fromarray(np.roll(rgb, x, axis=1)) for x in range(20)]
    sequence[0].save(path, save_all=True, append_images=sequence[1:])
    expect(exe, path, "TIFF", np.asarray(sequence[-1]), index=19)
    path = root / "big.tiff"
    Image.fromarray(np.dstack((rgb, alpha))).save(path, big_tiff=True)
    assert path.read_bytes()[:4] in (b"II+\x00", b"MM\x00+")
    expect(exe, path, "TIFF", np.asarray(Image.open(path)))
    path = root / "orientation.tiff"
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[274] = 6
    Image.fromarray(rgb).save(path, tiffinfo=tags)
    _, _, orientation = expect(exe, path, "TIFF", rgb)
    assert orientation == 6


def android_cases(exe, root):
    cases = [
        (1, bytes([2, 78, 129, 33]), [2, 78, 129, 33]),
        (2, bytes([2, 78, 129, 33]), [2, 78, 129]),
        (3, bytes([2, 78, 129]), [2, 78, 129]),
        (4, struct.pack("<H", 31 << 11 | 32 << 5 | 15), [255, 130, 123]),
        (5, bytes([129, 78, 2, 33]), [2, 78, 129, 33]),
        (43, struct.pack("<I", 1023 | 512 << 10 | 256 << 20 | 2 << 30), [255, 128, 64, 170]),
    ]
    for fmt, packed, samples in cases:
        for extra in (b"", struct.pack("<I", 142671872)):
            path = root / "screencap.raw"
            path.write_bytes(struct.pack("<III", 1, 1, fmt) + extra + packed)
            expect(exe, path, "ANDROID", np.asarray([[samples]], dtype=np.uint8), mode="android")


def rejection_cases(exe, root):
    fixtures = (
        ("open", root / "ảnh-RGBA.png", 0, 1, "budget"),
        ("open", root / "animation.gif", 3, 1000, "index"),
        ("open", root / "pages-raw.tiff", 3, 1000, "page"),
        ("open", root / "ảnh-RGB.png", 1, 1000, "index"),
        ("octet", root / "ignored", 0, 1000, "non-octet"),
    )
    invalid = root / "unknown"
    invalid.write_bytes(b"not an image")
    corrupt = root / "bad.png"
    original = bytearray((root / "ảnh-RGB.png").read_bytes())
    original[29] ^= 1
    corrupt.write_bytes(original)
    cyclic = root / "cyclic.tiff"
    indexed = bytearray((root / "pages-raw.tiff").read_bytes())
    order = "<" if indexed[:2] == b"II" else ">"
    first = struct.unpack_from(order + "I", indexed, 4)[0]
    fields = struct.unpack_from(order + "H", indexed, first)[0]
    struct.pack_into(order + "I", indexed, first + 2 + fields * 12, first)
    cyclic.write_bytes(indexed)
    invalid_filter = root / "invalid-filter.png"
    png_file(invalid_filter, 1, 1, 8, 0, b"\x05\x00")
    fixtures += (("open", invalid, 0, 1000, "signature"), ("open", corrupt, 0, 1000, "PNG"),
                 ("open", cyclic, 1, 1000, "cyclic TIFF"), ("open", invalid_filter, 0, 1000, "PNG"))
    for mode, path, index, budget, message in fixtures:
        run = execute(exe, mode, path, index, budget, check=False)
        assert run.returncode != 0 and message in run.stderr and not run.stdout, (path, run)


def verify_memory(exe, root):
    stats = re.compile(r"mem: alloc=\d+ free=\d+ live=(\d+) peak=(\d+)")
    paths = ("ảnh-RGBA.png", "color-True.jpg", "color.bmp", "animation.gif", "pages-tiff_adobe_deflate.tiff")
    for name in paths:
        path = root / name
        baseline, short, long = (execute(exe, "repeat", path, count, 1000) for count in (0, 10, 1000))
        assert int(baseline.stdout) == 0 and int(long.stdout) == int(short.stdout) * 100, path
        counts = [stats.search(result.stderr) for result in (baseline, short, long)]
        assert all(counts), "Build the memory driver with --mem-stats and --mem-debug"
        assert len({int(match[1]) for match in counts}) == 1, (path, [match[0] for match in counts])
        assert int(counts[2][2]) <= int(counts[1][2]) + 64, (path, [match[0] for match in counts])
    print("PASS stable Windows live allocation count and peak across 1,000 repeated decodes per codec")


def verify(exe, memory_exe=None):
    with TemporaryDirectory(prefix="DVision ảnh ") as tmp:
        root = Path(tmp)
        grid = np.arange(13 * 17 * 3, dtype=np.uint32).reshape(13, 17, 3)
        rgb = ((grid * 113 + 31) % 256).astype(np.uint8)
        alpha = ((grid[:, :, 0] * 13 + 17) % 256).astype(np.uint8)
        png_cases(exe, root, rgb, alpha)
        png_filter_boundaries(exe, root)
        other_formats(exe, root, rgb, alpha)
        android_cases(exe, root)
        rejection_cases(exe, root)
        if memory_exe is not None:
            verify_memory(memory_exe, root)
    print("PASS PNG filters, Adam7, alpha and depth, baseline/progressive JPEG, BMP, GIF frames, TIFF pages and Android raw")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("--mem-driver", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    verify(args.driver.resolve(), args.mem_driver)
