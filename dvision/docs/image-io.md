# Image I/O

`vision.io` is a separate import that decodes images. It does not encode them.

```tigr
from vision.io import ImageRaster, decode_image

# A 1 by 1 pixel 24-bit BMP.
data: list[int] = [66, 77, 58, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0,
                   40, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 24, 0,
                   0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                   0, 0, 0, 0, 0, 0, 0, 0,
                   30, 20, 10, 0]
image: ImageRaster = decode_image(data, max_pixels=4000000)
print(image.format, image.width, image.height, image.channels, int(image.pixels[0]))    # BMP 1 1 3 10
```

To read a file, call `open_image(path)` in place of `decode_image(data)`.

- `open_image(path, index=0, max_pixels=16777216)` detects PNG, JPEG, BMP, GIF and TIFF by signature. `decode_image(data, index=0, max_pixels=16777216)` accepts a list of octets already in memory. GIF frames and TIFF pages use zero-based indices; the other formats accept only index 0. PNG decoding reads the default raster of an APNG.
- `ImageRaster` owns tightly packed Gray, GrayAlpha, RGB or straight-alpha RGBA pixels in row order. `stride` is measured in bytes. `sample_depth` is 8 or 16, and 16-bit samples are stored most significant byte first. `format` gives the detected codec. `orientation` reports the TIFF tag alongside the stored orientation. GIF delay (`delay_cs`) is in hundredths of a second, and `repeat_count=-1` means the file supplies no repeat value.
- Unsupported formats, invalid data and out-of-range indices raise `ValueError`. The pixel budget limits decoded dimensions. `open_image` first buffers the whole encoded file with `fs.read_bytes`, so apply any input-byte limit before passing octets to `decode_image`.

## Android screenshots

`decode_android_screencap(data, max_pixels=16777216)` accepts raw Android
screenshot octets with a 12- or 16-byte header and RGBA8888, RGBX8888, RGB888,
RGB565, BGRA8888 or RGBA1010102 pixels. For `adb exec-out screencap -p`, pass
the PNG octets to `decode_image`.

```tigr
from vision.io import ImageRaster, decode_android_screencap

# Header: width 1, height 1, format 1 (RGBA8888). Then one pixel.
data: list[int] = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 10, 20, 30, 255]
image: ImageRaster = decode_android_screencap(data)
print(image.width, image.height, image.channels, int(image.pixels[2]))    # 1 1 4 30
```

## Codec sources

The decoders are source snapshots of Tigr codecs. See
[their revisions and notices](../../vision/io/_codecs/README.md).
