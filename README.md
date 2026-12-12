# Tigr Vision

Tigr Vision is a native Tigr library for numerical arrays and computer vision. A single source package provides the import `vision` with submodules `vision.array` and `vision.image`.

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

## Verification

Use the pinned DaoMai compiler source used by DMIV or a compatible newer build. Install NumPy and OpenCV only to run the independent Python tests.

```sh
mkdir -p out
daomai build tests/matrix_driver.tg --release --strict --path . -o out/matrix-test
daomai build tests/template_driver.tg --release --strict --path . -o out/template-test
daomai build tests/correlation_driver.tg --release --strict --path . -o out/correlation-test
daomai build tests/gray8_stats_driver.tg --release --strict --path . -o out/gray8-stats-test
python3 tests/check_matrix.py out/matrix-test
python3 tests/check_template.py out/template-test
python3 tests/check_correlation.py out/correlation-test
python3 tests/check_gray8_stats.py out/gray8-stats-test
```

Algorithm and reference implementations include Rust [matrixmultiply](https://github.com/bluss/matrixmultiply), Rust [ndarray](https://github.com/rust-ndarray/ndarray), [imageproc histogram and percentile](https://docs.rs/imageproc/0.27.0/imageproc/stats/index.html) and [OpenCV template matching](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html). The Tigr source is independently implemented.

Use the library under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
