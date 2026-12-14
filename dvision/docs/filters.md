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
