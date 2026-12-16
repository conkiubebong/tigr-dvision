# Filters

## Gray8 contrast

`robust_contrast_gray8(data, width, height, stride, low_quantile=100, high_quantile=9900)`
stretches the Gray8 samples between the requested nearest-rank quantiles to 0 to 255.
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

```tigr
from vision import robust_contrast_gray8

data: bytearray = [50, 100, 150]
result: bytearray = robust_contrast_gray8(data, 3, 1, 3, low_quantile=0, high_quantile=10000)
print(int(result[0]), int(result[1]), int(result[2]))    # 0 128 255
```

## Gray8 thresholding

```tigr
from dvision import Gray8Threshold, threshold_gray8, threshold_level_gray8

source: bytearray = [8, 37, 51, 210, 230]
cutoff: int = threshold_level_gray8(source, 5, 1, 5, "otsu")
mask: Gray8Threshold = threshold_gray8(source, 5, 1, 5, float(cutoff))
print(mask.level, int(mask.pixels[2]), int(mask.pixels[3]))    # 51 0 255
```

`threshold_gray8(data, width, height, stride, level=0.0, mode="binary",
max_value=255.0, method="fixed")` returns the applied integer `level` and
packed `pixels`. `threshold_gray8_into(data, out, width, height, stride, ...)`
returns the integer cutoff and writes the first `width * height` bytes of `out`.
The same managed buffer can serve as input and output. With padded input rows,
the result is compacted toward the start of that buffer.

| `mode` | Sample at or below cutoff | Sample above cutoff |
| --- | --- | --- |
| `binary` | Zero | `max_value` |
| `binary_inverse` | `max_value` | Zero |
| `truncate` | Input sample | Cutoff clamped to 0 through 255 |
| `to_zero` | Zero | Input sample |
| `to_zero_inverse` | Input sample | Zero |

The fixed cutoff is rounded down. `max_value` is rounded to nearest with ties
to even and clamped to 0 through 255. It supplies pixels in the binary modes.
The image must have positive dimensions and room for every padded row. A fixed
cutoff must be finite and in the exact integer range of binary64. `max_value`
must be finite and in the signed 32-bit range. Invalid arguments raise
`ValueError` before output changes.

`threshold_level_gray8(data, width, height, stride, method="otsu")` computes
an automatic cutoff without writing pixels. The same methods are available
through `method` on both output APIs. `otsu` maximizes between-class variance,
`triangle` measures histogram distance from a line, and `kapur` maximizes
combined class entropy. These methods ignore fixed `level`. The OpenCV
compatibility oracle for Otsu selects its non-IPP implementation to pin the
rounding of tie-sensitive cuts. Some IPP builds select a different cutoff in
those cases. [OpenCV threshold modes](https://docs.opencv.org/4.12.0/d7/d1b/group__imgproc__misc.html)

`threshold_gray8_packed_into(source, source_length, out, out_length,
width, height, stride, out_stride, ...)` works directly on borrowed native byte
planes. It preserves output padding. The caller keeps both allocations alive
through the call. The input and output must be disjoint or share both address
and stride. DaoMai v0.2.16 or later is required for this entry point. x64 and
ARM64 apply each threshold mode to 16-byte vectors with a scalar tail. ARMv7
uses a scalar pass. Automatic thresholding uses the packed histogram to select
the cutoff, then applies the same threshold kernel as the fixed method.

## Gray8 morphology

```tigr
from vision.image import MorphologyKernel, morphology_gray8, rectangle_morphology_kernel

source: bytearray = bytearray(9)
source[4] = u8(255)
kernel: MorphologyKernel = rectangle_morphology_kernel(3, 3)
result: bytearray = morphology_gray8(source, 3, 3, 3, kernel, "dilate")
print(int(result[0]))    # 255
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
  default constant is neutral for each pass. An explicit value is 0 to 255.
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
windows. See [OpenCV morphology](https://docs.opencv.org/4.12.0/d4/d86/group__imgproc__filter.html)
and [van Herk block extrema](https://doi.org/10.1016/0167-8655(92)90069-C).

## Gray8 distance transforms

```tigr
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
print(distances[0], distances[4])    # 2 0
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

See [OpenCV distance transform](https://legacy-docs.opencv.org/4.x/d7/d1b/group__imgproc__misc.html)
and [Euclidean distance transform](https://zesty.cs.uchicago.edu/articles/v008a019/).
Morphology and distance functions are imported from `vision.image` (or `dvision`),
not from `vision`.


## Gray8 Canny edges

`canny_gray8(data, width, height, stride, threshold1, threshold2, aperture=3,
l2_gradient=False)` returns a tightly packed Gray8 mask. Edges are 255 and
the background is zero. The input uses replicated borders for the Sobel
derivatives. Apertures 3, 5 and 7 are supported. The default gradient norm is
`abs(dx) + abs(dy)`. Set `l2_gradient=True` to use Euclidean gradient
strength. The detector uses the smaller threshold for weak edges and keeps
them only when linked to a strong edge through an eight-connected path.
Thresholds may be fractional or reversed and must be finite and within the
signed 32-bit range. Aperture 7 scales both gradients and thresholds by 1/16.

```tigr
from dvision import CannyWorkspace, canny_gray8_into

image: bytearray = [10, 10, 220, 220, 10, 10, 220, 220]
mask: bytearray = bytearray(8)
work: CannyWorkspace = CannyWorkspace()
canny_gray8_into(image, mask, 4, 2, 4, 40.0, 100.0, work)
print(int(mask[1]), int(mask[2]))  # 255 0
```

`canny_gray8_into(data, out, width, height, stride, threshold1, threshold2,
workspace, aperture=3, l2_gradient=False)` reuses a `CannyWorkspace`. It
allows a shared source and destination and preserves bytes beyond the packed
output. The managed input must include all `height` rows of `stride` bytes.

`canny_gray8_packed_into(source, source_length, out, out_length, width, height,
stride, out_stride, threshold1, threshold2, workspace, aperture=3,
l2_gradient=False)` takes native addresses and lengths in bytes. It reads
only the active input pixels and preserves the destination row padding. The
spans may overlap because all input pixels are read before the destination is
written. The caller keeps both native allocations valid throughout the call.
Input and output strides can differ. Only the active bytes of the final row
need to be present in each native span.

Use a separate workspace for each concurrent call. Invalid dimensions,
strides, lengths, apertures or thresholds raise `ValueError` before the
destination is written. This entry point covers Gray8 image input with one CPU
thread. The OpenCV overloads for multichannel inputs and precomputed gradients
are separate compatibility work.

[OpenCV 4.12 feature detection reference](https://docs.opencv.org/4.12.0/dd/d1a/group__imgproc__feature.html)
