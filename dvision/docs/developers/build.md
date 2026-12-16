# Build and verify

The [release workflow](../../../.github/workflows/release.yml) records the pinned
compiler revision. Use it or a compatible newer DaoMai build. Install NumPy,
OpenCV and Pillow to run the independent Python checks. Run from the repository
root:

```sh
mkdir -p out
for name in matrix template correlation gray8_stats components difference image_io morphology distance canny contours; do
  daomai build tests/${name}_driver.tg --release --strict --path . -o out/${name}-test
  python3 tests/check_${name}.py out/${name}-test
done
daomai build tests/resize_driver.tg --release --strict --path . -o out/resize-test
python3 tests/check_resize.py out/resize-test
```

- On Windows, build an extra image I/O driver with `--mem-stats --mem-debug` and
  pass it to `check_image_io.py` with `--mem-driver` to check repeated decodes for
  growing allocations. Build `resize_driver` with `--mem-stats` and pass
  `--memory` to `check_resize.py` for the same kind of check.
- With a compatible x64 compiler, build `tests/difference_simd_driver.tg` and
  pass that executable to `check_difference.py`. Build and run
  `tests/resize_packed_driver.tg`.
- Build and run `tests/components_portable.tg` and `tests/difference_portable.tg`
  to verify the checked APIs on targets without native packed-memory reads.

Build the contour driver on Windows with `--mem-stats --mem-debug` and run
`check_contours.py --memory` to compare live allocations before and after
1,000 additional uses of the same workspace. The contour checks use OpenCV
4.12.0 or 5.1.0.

## References

Algorithm and reference implementations include Rust
[matrixmultiply](https://github.com/bluss/matrixmultiply), Rust
[ndarray](https://github.com/rust-ndarray/ndarray),
[imageproc histogram and percentile](https://docs.rs/imageproc/0.27.0/imageproc/stats/index.html)
and [OpenCV template matching](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html).

The component scan follows the run-equivalence approach from
[He, Chao and Suzuki](https://pubmed.ncbi.nlm.nih.gov/18390379/). The comparison
uses [Rust imageproc region labeling](https://github.com/image-rs/imageproc/blob/main/src/region_labelling.rs)
and [OpenCV component statistics](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html).

The difference reduction uses the paired traversal pattern from Rust
[`ndarray::Zip`](https://docs.rs/ndarray/0.17.2/ndarray/struct.Zip.html). Its
checks compare the same result as
[OpenCV absolute difference and thresholding](https://docs.opencv.org/4.x/d2/de8/group__core__array.html).

The SIMD implementation uses instructions described in the
[Intel architecture manuals](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html).
The project uses OpenCV, NumPy and Rust implementations as test and benchmark
references. The Tigr kernels are independently written.
