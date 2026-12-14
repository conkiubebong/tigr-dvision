# Frame differences

```tigr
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
have its own stride and padding is ignored. Tolerance accepts 0 to 255. Zero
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

For the x64 SSE2 variant see [platforms](platforms.md).
