# Connected components

```tigr
from vision import MaskComponent, MaskComponents, component_stats_gray8

mask: bytearray = bytearray(12)
mask[1] = u8(174)
mask[6] = u8(224)
regions: MaskComponents = component_stats_gray8(mask, 4, 3, 4, connectivity=8, threshold=128)
region: MaskComponent = regions.at(0)
print(regions.count, region.area)    # 1 2
```

`component_stats_gray8(data, width, height, stride, connectivity=8, min_area=1, threshold=1)`
groups samples greater than or equal to `threshold` with 4-way or 8-way connectivity.
The threshold accepts 0 to 255 and defaults to 1 for binary masks. Thresholding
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
accumulate their statistics without allocating a full-size label image.
Scratch space scales with row width and the number of provisional regions.
