# Tigr-DaoMaiVison

Tigr-DaoMaiVison is a native Tigr library for numerical arrays and computer vision. The `tigr-dvision` source package provides the import `vision` with submodules `vision.array`, `vision.image` and `vision.io`.

## Install

On Windows x64 and Linux x64, run `daomai install tigr-dvision` from your
project directory. To pin this release, run `daomai install tigr-dvision-0.1.0`.
You can also unpack the source ZIP into `modules/` so the project contains
`modules/vision/__init__.tg`.

Save this example as `main.tg`.

```python
from vision import MaskComponents, component_stats_gray8

mask: bytearray = bytearray(4)
mask[0] = u8(255)
regions: MaskComponents = component_stats_gray8(mask, 2, 2, 2)
print(regions.count)
```

Run `daomai build main.tg --release --strict -o main` and launch the binary. On
Windows use `-o main.exe`. For a portable DaoMai, pass `--path` with the directory
containing the executable and its bundled `rt/`. The output is `1`.

## Image I/O

```python
from vision.io import ImageRaster, open_image

image: ImageRaster = open_image("sample.png", max_pixels=4000000)
print(image.width, image.height, image.channels, int(image.pixels[0]))
```

- `open_image(path, index=0, max_pixels=16777216)` detects PNG, JPEG, BMP, GIF and TIFF by signature. `decode_image(data, index=0, max_pixels=16777216)` accepts a list of octets already in memory. GIF frames and TIFF pages use zero-based indices. PNG decoding reads the default raster of an APNG.
- `ImageRaster` owns tightly packed Gray, GrayAlpha, RGB or straight-alpha RGBA pixels in row order. `stride` is measured in bytes. `sample_depth` is 8 or 16, and 16-bit samples are stored most significant byte first. `format` gives the detected codec. `orientation` reports the TIFF tag alongside the stored orientation. GIF delay is in hundredths of a second, and `repeat_count=-1` means the file supplies no repeat value.
- `decode_android_screencap(data, max_pixels=16777216)` accepts raw Android screenshot octets with a 12- or 16-byte header and RGBA8888, RGBX8888, RGB888, RGB565, BGRA8888 or RGBA1010102 pixels. For `adb exec-out screencap -p`, pass the PNG octets to `decode_image`.
- Unsupported formats, invalid data and out-of-range indices raise `ValueError`. The pixel budget limits decoded dimensions. `open_image` first buffers the whole encoded file with `fs.read_bytes`, so apply any input-byte limit before passing octets to `decode_image`.

The optional `vision.io` import includes the [Tigr codec source snapshots and their notices](vision/io/_codecs/README.md).

## Numerical arrays

```python
from vision import MatrixF64, matmul_f64, matrix_f64

left: MatrixF64 = matrix_f64(2, 2, [1.0, 2.0, 3.0, 4.0])
right: MatrixF64 = matrix_f64(2, 1, [5.0, 6.0])
product: MatrixF64 = matmul_f64(left, right)
print(product.at(0, 0))
```

- `MatrixF64` owns a contiguous row-major matrix. `matrix_f64` copies borrowed values and validates the shape. Zero-length dimensions are supported.
- `matmul_f64` produces an independently owned result. It reuses a cache-sized packed panel of the right operand and computes two output rows together. Incompatible dimensions or invalid storage raise `ValueError`.
- `transpose_f64` returns a tiled copy. `dot_f64` accepts equally sized borrowed vectors and returns a double-precision scalar.
- `histogram_u8(data, width, height, stride)` returns 256 integer counts for a strided two-dimensional byte array. The buffer must contain every padded row. Padding is excluded and an empty shape returns zero counts. The implementation selects between direct counting and counting runs of equal values. Both paths count every sample exactly.
- `histogram_rank_u8(counts, rank)` selects the sample at a zero-based rank in sorted order without sorting the bytes. Negative counts and ranks outside the represented samples raise `ValueError`.

## Template matching

- `find_template` searches strided Gray8, GrayAlpha8, RGB8 or RGBA8 planes. It returns the smallest sum of absolute channel differences up to the caller's threshold. Zero requests an exact match. The first top-left match wins a tie.
- `match_template_gray8` implements zero-mean normalized correlation over Gray8. Its inclusive threshold defaults to 0.85. Pass `find_all=False` for one best hit or set `nms_threshold` to control overlap suppression, which defaults to 0.3 intersection over union. Results are sorted by descending score with top-left order for ties. A flat template scores one across the scan as in OpenCV.
- The correlation engine keeps rolling column statistics, bounds remaining dot products and checks NMS against nearby spatial bins. Best-only search checks affine matches and can use a high-scoring near match as a starting score. For slightly noisy templates, pairs of equal-valued template pixels give an additional bound on the correlation of a window. All remaining candidates receive a full score. Strict all-match thresholds also use affine bounds, and the engine retains eligible results when requesting all matches.

The core accepts pixel buffers. DMIV adds screenshot decoding, named templates, region selection and raster annotations.

## Frame differences

```python
from vision import DifferenceBounds, difference_bounds_u8

previous: bytearray = bytearray(12)
current: bytearray = bytearray(12)
current[5] = u8(27)
changed: DifferenceBounds = difference_bounds_u8(previous, current, 4, 3, 4, 4, tolerance=8)
print(changed.count, changed.x, changed.y, changed.width, changed.height)
```

`difference_bounds_u8(left, right, width, height, left_stride, right_stride, tolerance=0)`
finds where the absolute difference of two byte arrays exceeds the tolerance.
For Gray8 screenshots the result is the number of changed pixels and the
smallest rectangle that encloses them. Coordinates are zero-based. All five
fields are zero if no pixel changes. The example prints `1 1 1 1 1`.

Both buffers must contain every padded row of a nonempty shape. Each side can
have its own stride and padding is ignored. Tolerance accepts 0–255. Zero
detects any change and larger values ignore small intensity shifts.

`difference_bounds_u8_packed(left_address, left_length, right_address, right_length,
width, height, left_stride, right_stride, tolerance=0)` accepts borrowed native
buffers with one byte per sample and the same shape rules, including unaligned
rows. The caller keeps each address readable for its stated length for the
duration of the call. The packed path requires native `mem.read_u64` support.
It skips matching blocks of 64 samples and tests eight samples at a time
on little-endian targets. Both APIs use
constant scratch space and return an independently owned result. They are also
available from `vision.array`.

On x64, `vision.simd.difference_bounds_u8_simd` accepts the same parameters
as `difference_bounds_u8_packed`. It uses the DaoMai `mem.diff_row_u8`
primitive to skip equal blocks and compare groups of 16 bytes with SSE2.
This entry point requires a compiler build that provides the primitive.
It uses constant scratch space and handles the same unaligned rows and
tolerances as the checked API. Import it explicitly from `vision.simd`.

## Gray8 contrast

`robust_contrast_gray8(data, width, height, stride, low_quantile=100, high_quantile=9900)`
stretches the Gray8 samples between the requested nearest-rank quantiles to 0–255.
Quantiles use parts per 10,000, so the defaults select the 1st and 99th percentiles.
Zero selects the minimum and 10,000 selects the maximum. Values outside the bounds
are clipped. Values between the bounds are rounded to nearest with ties up. When
both bounds select the same sample value, the pixels are copied unchanged.

`robust_contrast_gray8_into(data, out, width, height, stride, ...)` writes
`width * height` packed pixels into an existing buffer and preserves its suffix.
It also accepts the same buffer as source and destination, including when the
source has row padding. An empty image, invalid quantiles or insufficient
storage raises `ValueError` before writing. The histogram and lookup table have
256 entries each regardless of image size.

## Thresholded Gray8 components

```python
from vision import MaskComponents, component_stats_gray8

mask: bytearray = bytearray(12)
mask[1] = u8(174)
mask[6] = u8(224)
regions: MaskComponents = component_stats_gray8(mask, 4, 3, 4, connectivity=8, threshold=128)
region = regions.at(0)
print(region.area)
```

`component_stats_gray8(data, width, height, stride, connectivity=8, min_area=1, threshold=1)`
groups samples greater than or equal to `threshold` with 4-way or 8-way connectivity.
The threshold accepts 0–255 and defaults to 1 for binary masks. Thresholding
is part of the scan and uses the original Gray8 input directly. It ignores
row padding and returns an owned `MaskComponents` table in first-pixel
raster order. Read its `count` or use `at(index)` to read one component.
`MaskComponent` gives the top-left coordinate (`x`, `y`), enclosing `width`
and `height`, `area` in pixels, and exact coordinate sums `sum_x` and `sum_y`.
Divide the sums by the area for the centroid. `min_area` filters small regions
after all neighboring runs are merged.

`component_stats_gray8_packed(address, length, width, height, stride, ...)`
reads from a borrowed native buffer with one byte per sample. Its address
must remain readable for `length` bytes throughout the call. The packed
operation requires a backend with native `mem` reads. Both APIs
ignore padding, require complete padded rows, accept up to 67,108,864 visible
samples and limit width to 1,048,576 pixels. Invalid shapes or options raise
`ValueError`. The packed scan compares eight samples per word when looking
for long runs. Both scans join horizontal runs from adjacent rows and
accumulates their statistics without allocating a full-size label image.
Scratch space scales with row width and the number of provisional regions.

## Gray8 morphology

```python
from vision.image import MorphologyKernel, morphology_gray8, rectangle_morphology_kernel

source: bytearray = bytearray(9)
source[4] = u8(255)
kernel: MorphologyKernel = rectangle_morphology_kernel(3, 3)
result: bytearray = morphology_gray8(source, 3, 3, 3, kernel, "dilate")
print(int(result[0]))
```

- `morphology_gray8(data, width, height, stride, kernel, operation, iterations=1,
  border="constant", border_value=-1)` returns a packed Gray8 plane. Supported
  operations are `erode`, `dilate`, `open`, `close`, `gradient`, `tophat`
  and `blackhat`. The final differences saturate at zero.
- `MorphologyKernel(width, height, mask, anchor_x=-1, anchor_y=-1)` uses the
  nonzero entries of a packed flat mask. An empty mask describes a full
  rectangle. Each anchor defaults to the center along its axis. Use
  `structuring_element_gray8(shape, width, height, anchor_x=-1, anchor_y=-1)`
  for a packed zero-or-one `rect`, `cross`, `ellipse` or `diamond` mask.
- Borders use `constant`, `replicate`, `reflect` or `reflect101`. The
  default constant is neutral for each pass. An explicit value is 0–255.
  Zero iterations copies the visible plane for erosion, dilation, opening
  and closing, and produces zero for the differences.
- `morphology_gray8_into(data, out, width, height, stride, kernel, work,
  operation, ...)` writes `width * height` packed bytes and leaves the
  remaining output bytes intact. The same buffer can be source and
  destination even with a padded stride. Reuse a `MorphologyWorkspace()`
  across calls and use separate workspaces for concurrent calls.

Inputs must include each padded row. The pixel limit is 67,108,864 and
iterations range from 0 to 1,024. Effective rectangular extents each fit
within 65,535. Unknown modes, invalid geometry and all-zero masks raise
`ValueError`. Rectangles use separable extrema with a rolling pair path for
centered width-three windows and block prefix and suffix extrema for larger
windows. [OpenCV morphology](https://docs.opencv.org/4.12.0/d4/d86/group__imgproc__filter.html) · [van Herk block extrema](https://doi.org/10.1016/0167-8655(92)90069-C)

## Gray8 distance transforms

```python
from vision.image import DistanceWorkspace, distance_grid_gray8_into

mask: bytearray = bytearray(9)
for i in range(9):
    mask[i] = u8(255)
mask[4] = u8(0)
distances: list[int] = []
distances.resize(9)
work: DistanceWorkspace = DistanceWorkspace()
distance_grid_gray8_into(mask, distances, 3, 3, 3, work)
assert distances[0] == 2 and distances[4] == 0
```

- `distance_grid_gray8(data, width, height, stride, metric="l2", zeros_are_sites=True)`
  returns packed int64 distances. `"l2"` returns squared Euclidean distance,
  `"l1"` returns Manhattan distance and `"chessboard"` returns Chebyshev
  distance. A plane with no sites is filled with `-1`.
- `distance_transform_gray8(...)` uses the same metrics and returns packed
  float64 distances. Euclidean values include the square root. A plane with
  no sites is filled with positive infinity.
- The `_into(data, out, width, height, stride, work, ...)` forms reuse
  buffers. Supply at least `width * height` output elements. Extra elements
  are preserved. Use one `DistanceWorkspace` per concurrent call.
- Row padding is ignored and the last row can end at its last active pixel.
  Set `zeros_are_sites=False` to measure distance to nonzero pixels.
  The Euclidean path uses exact distances. OpenCV's approximate masks, labels
  and float32 or uint8 output conversions have separate contracts.

[OpenCV distance transform](https://legacy-docs.opencv.org/4.x/d7/d1b/group__imgproc__misc.html)
· [Euclidean distance transform](https://zesty.cs.uchicago.edu/articles/v008a019/)

## Resizing interleaved 8-bit images

```python
from vision import ResizeU8Plan, ResizeU8Workspace, resize_u8_plan

input_pixels: bytearray = [20, 40, 60, 80]
plan: ResizeU8Plan = resize_u8_plan(2, 2, 1, 1)
workspace: ResizeU8Workspace = ResizeU8Workspace()
resized: bytearray = plan.execute(input_pixels, 2, workspace)
print(int(resized[0]))
```

The example produces 50. The plan accepts one to four interleaved channels,
positive dimensions up to 65,536 per axis and at most 16,777,216 pixels per
image. Strides count bytes and are at least the active row width. The last
row may omit padding. All channels are filtered independently, including
alpha. The modes are:

- `linear-exact` uses half-pixel bilinear coordinates, replicated edges
  and fixed-point coefficients for 8-bit OpenCV-compatible output.
- `nearest` uses the legacy OpenCV top-left coordinate convention.
- `nearest-exact` uses the accumulated half-pixel convention in OpenCV
  5.1 and Pillow's full-image nearest resize.
- `nearest-q16` uses the OpenCV 4.12 fixed-point convention with widened
  arithmetic for long axes.
- `nearest-center` selects the containing pixel at each exact rational
  source centre, with ties going to the higher index.

`execute` returns packed bytes. `execute_into(source, stride, out, out_stride,
workspace)` writes only the active destination bytes and accepts an output
that aliases the source. It uses a reusable staging buffer. Reuse the plan
and a workspace for successive frames. Use separate workspaces for
overlapping calls.

On x64, `from vision.simd import resize_half_gray8_packed_into` enables
allocation-free exact half-size resize for borrowed Gray8 memory. Both
source dimensions must be positive and even. The caller supplies valid
disjoint allocations, their byte capacities and independent row strides.
The function writes rounded 2×2 means and preserves destination padding.

## Verification

Use the pinned DaoMai compiler source used by DMIV or a compatible newer build. Install NumPy, OpenCV and Pillow to run the independent Python tests.

```sh
mkdir -p out
daomai build tests/matrix_driver.tg --release --strict --path . -o out/matrix-test
daomai build tests/template_driver.tg --release --strict --path . -o out/template-test
daomai build tests/correlation_driver.tg --release --strict --path . -o out/correlation-test
daomai build tests/gray8_stats_driver.tg --release --strict --path . -o out/gray8-stats-test
daomai build tests/components_driver.tg --release --strict --path . -o out/components-test
daomai build tests/difference_driver.tg --release --strict --path . -o out/difference-test
daomai build tests/image_io_driver.tg --release --strict --path . -o out/image-io-test
daomai build tests/morphology_driver.tg --release --strict --path . -o out/morphology-test
daomai build tests/distance_driver.tg --release --strict --path . -o out/distance-test
python3 tests/check_matrix.py out/matrix-test
python3 tests/check_template.py out/template-test
python3 tests/check_correlation.py out/correlation-test
python3 tests/check_gray8_stats.py out/gray8-stats-test
python3 tests/check_components.py out/components-test
python3 tests/check_difference.py out/difference-test
python3 tests/check_image_io.py out/image-io-test
python3 tests/check_morphology.py out/morphology-test
python3 tests/check_distance.py out/distance-test
```

On Windows, build an extra image I/O driver with `--mem-stats --mem-debug` and pass it to `check_image_io.py` with `--mem-driver` to check repeated decodes for growing allocations.

To verify the optional path with a compatible x64 compiler, build
`tests/difference_simd_driver.tg` and pass that executable to the same
Python checker.

Build and run `tests/components_portable.tg` and `tests/difference_portable.tg`
to verify the checked APIs on targets without native packed-memory reads.

Algorithm and reference implementations include Rust [matrixmultiply](https://github.com/bluss/matrixmultiply), Rust [ndarray](https://github.com/rust-ndarray/ndarray), [imageproc histogram and percentile](https://docs.rs/imageproc/0.27.0/imageproc/stats/index.html) and [OpenCV template matching](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html). The Tigr source is independently implemented.

The component scan follows the run-equivalence approach from [He, Chao and Suzuki](https://pubmed.ncbi.nlm.nih.gov/18390379/). The comparison uses [Rust imageproc region labeling](https://github.com/image-rs/imageproc/blob/main/src/region_labelling.rs) and [OpenCV component statistics](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html).

The difference reduction uses the paired traversal pattern from Rust
[`ndarray::Zip`](https://docs.rs/ndarray/0.17.2/ndarray/struct.Zip.html).
Its checks compare the same result as [OpenCV absolute difference and thresholding](https://docs.opencv.org/4.x/d2/de8/group__core__array.html).

Use the library under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

The SIMD implementation uses instructions described in the
[Intel architecture manuals](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
The project uses OpenCV, NumPy and Rust implementations as test and benchmark
references. The Tigr kernels are independently written. See
[project naming](TRADEMARKS.md) for use of the Tigr-DaoMaiVison name.
