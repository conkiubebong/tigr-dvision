# Platforms

`update.json` lists windows-x64, linux-x64, macos-x64, macos-arm64,
android-arm64 and android-armv7 as verified targets. The
[release workflow](../../.github/workflows/release.yml) builds test drivers for
all six and runs them on the Windows, Linux and macOS runners. It does not run
the Android binaries, and does not build the matrix, template and Gray8
statistics drivers for Android.

## Native-memory entry points

`difference_bounds_u8_packed` and `component_stats_gray8_packed` take raw buffer
addresses and need a backend with native `mem` reads. The checked
`difference_bounds_u8` and `component_stats_gray8` take `bytearray` values.
The workflow builds those two packed drivers only for the x64 targets.

`histogram_u8_packed`, `histogram_u8_packed_into` and `threshold_gray8_packed_into`
run natively on all six targets with DaoMai v0.2.16. The desktop workflow runs
these drivers, and the Android binaries are checked on a device before release.

## x64 entry points (`vision.simd`)

`difference_bounds_u8_simd` accepts the same parameters as
`difference_bounds_u8_packed`. It uses the DaoMai `mem.diff_row_u8` primitive to
skip equal blocks and compare groups of 16 bytes with SSE2. It requires a
compiler build that provides the primitive. It uses constant scratch space and
handles the same unaligned rows and tolerances as the checked API.

`resize_half_gray8_packed_into(source, source_length, width, height, stride, out, out_length, out_stride)`
is an allocation-free exact half-size resize for borrowed Gray8 memory. Both
source dimensions must be positive and even. The caller supplies valid disjoint
allocations, their byte capacities and independent row strides. The function
writes rounded 2x2 means and preserves destination padding.

```tigr
import mem
from vision import DifferenceBounds
from vision.simd import difference_bounds_u8_simd, resize_half_gray8_packed_into

# mem.address_of takes lists of 8-byte elements. One word holds the bytes 20, 40, 60, 80.
source: list[int] = [20 | (40 << 8) | (60 << 16) | (80 << 24)]
empty: list[int] = [0]
half: list[int] = [0]
changed: DifferenceBounds = difference_bounds_u8_simd(mem.address_of(empty), 4, mem.address_of(source), 4, 2, 2, 2, 2)
resize_half_gray8_packed_into(mem.address_of(source), 4, 2, 2, 2, mem.address_of(half), 1, 1)
print(changed.count, half[0] & 255)    # 4 50
```
