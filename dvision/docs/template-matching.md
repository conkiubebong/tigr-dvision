# Template matching

```tigr
from vision import CorrelationMatch, TemplateMatch, find_template, match_template_gray8

image: bytearray = [0, 0, 0, 0, 10, 200, 0, 90, 30]
needle: bytearray = [10, 200, 90, 30]
exact: TemplateMatch = find_template(image, 3, 3, 3, needle, 2, 2, 2, 1)
print(exact.x, exact.y, exact.sad)    # 1 1 0
matches: list[CorrelationMatch] = match_template_gray8(image, 3, 3, 3, needle, 2, 2, 2, find_all=False)
print(matches[0].x, matches[0].y)     # 1 1
```

## Sum of absolute differences

`find_template(image, width, height, stride, needle, needle_width, needle_height, needle_stride, channels, max_sad=0)`
searches strided Gray8, GrayAlpha8, RGB8 or RGBA8 planes. It returns the
location with the smallest sum of absolute channel differences up to `max_sad`.
Zero requests an exact match. The first top-left match wins a tie. If no
location is eligible, `x`, `y` and `sad` are all -1.

## Normalized correlation

`match_template_gray8(image, width, height, stride, needle, needle_width, needle_height, needle_stride, threshold=0.85, find_all=True, nms_threshold=0.3)`
implements zero-mean normalized correlation over Gray8 and returns a list of
`CorrelationMatch` (`x`, `y`, `score`). The threshold is inclusive. Pass
`find_all=False` for one best hit or set `nms_threshold` to control overlap
suppression by intersection over union. Results are sorted by descending score
with top-left order for ties. A flat template scores one across the scan as in
OpenCV.

The correlation engine keeps rolling column statistics, bounds remaining dot
products and checks NMS against nearby spatial bins. Best-only search checks
affine matches and can use a high-scoring near match as a starting score. For
slightly noisy templates, pairs of equal-valued template pixels give an
additional bound on the correlation of a window. All remaining candidates
receive a full score. Strict all-match thresholds also use affine bounds, and
the engine retains eligible results when requesting all matches.

Both functions work on pixel buffers. To get buffers from files see
[image I/O](image-io.md).
