# Gray8 contours

Use contours to measure the boundaries and holes in a Canny edge map, thresholded
mask or segmentation mask. Any nonzero byte is foreground and the image
border is surrounded by background. Contour coordinates identify pixel centers.
Each foreground border uses eight-connected steps.

```tigr
from vision.image import CHAIN_SIMPLE, CONTOUR_TREE, Gray8Contours, find_contours_gray8

mask: bytearray = bytearray(16)
mask[5] = u8(255)
mask[6] = u8(255)
mask[9] = u8(255)
mask[10] = u8(255)
contours: Gray8Contours = find_contours_gray8(mask, 4, 4, 4, CONTOUR_TREE, CHAIN_SIMPLE)
print(contours.count)       # 1
print(contours.points(0))   # [1, 1, 1, 2, 2, 2, 2, 1]
print(contours.area(0))     # 1.0 in pixel-center coordinates
```

## Retrieval and chain modes

| Retrieval | Included paths and links |
| --- | --- |
| `CONTOUR_EXTERNAL` | Outermost foreground paths |
| `CONTOUR_LIST` | All paths as siblings |
| `CONTOUR_CCOMP` | Foreground at the root level and each hole below its surrounding foreground path |
| `CONTOUR_TREE` | Full nesting, including foreground islands inside holes |

`CHAIN_NONE` keeps each step. `CHAIN_SIMPLE` keeps endpoints of straight
horizontal, vertical and diagonal runs. Both omit a repeated closing point.
The default pair is `CONTOUR_TREE` and `CHAIN_SIMPLE`.

The result exposes `count`, `point_count(i)`, `x(i, j)`, `y(i, j)` and
`points(i)`. `points(i)` copies coordinates into an interleaved list.
`next(i)`, `previous(i)`, `first_child(i)` and `parent(i)` return an index
into the same result or `-1`. `is_hole(i)` identifies a background border
even in flat retrieval. `area(i, oriented)` computes polygon area with a
sign when `oriented` is true. `arc_length(i, closed)` includes closure by
default. `bounds(i)` returns a `ContourBounds` rectangle with `x`, `y`,
`width` and `height` in pixel coordinates.

## Buffers and scope

`find_contours_gray8_into` reuses a `Gray8Contours` and a
`ContourWorkspace` across frames. `find_contours_gray8_packed_into` borrows
a native address and length for the duration of the call. Keep borrowed memory
readable throughout the call and use separate workspaces and results for
concurrent calls. Both entry points preserve the source pixels and accept row
padding through `stride`. The caller may add `offset_x` and `offset_y`
to translate the output. Invalid sizes, spans, modes, chain values, output
coordinate ranges and contour indices raise `ValueError`.

Workspace label storage uses four bytes per padded cell. The cap is
67,108,864 padded cells, counting one background cell on each side of the
image. The result stores a single linear coordinate per point and links
relative to its own contour table.

Coverage includes the Gray8 path of OpenCV's `findContours` for the four
retrieval modes and two chain modes above. Labeled masks and
`RETR_FLOODFILL`, Teh–Chin chain approximation and `UMat` remain open.
The geometry methods operate on contours returned by this module.

Border following uses the digital topology described by
[Suzuki and Abe](https://doi.org/10.1016/0734-189X(85)90016-7).
