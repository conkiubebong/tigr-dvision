# Troubleshooting

Invalid input raises `ValueError`. Common causes:

| Message | Cause |
|---|---|
| `image plane storage is too short` | the buffer does not contain every padded row for the given width, height and stride |
| `invalid byte array shape or storage` | the same, for difference and histogram functions |
| `invalid image index or pixel budget` | negative `index` or `max_pixels` below 1 |
| `this image codec uses index zero` | a nonzero `index` for a format other than GIF and TIFF |
| `invalid PNG or PNG exceeds the pixel budget` | damaged PNG, or more pixels than `max_pixels` |
| `unsupported image signature` | the data is not PNG, JPEG, BMP, GIF or TIFF |
| `Android screencap size does not match its header` | the data is not a raw screencap; for `screencap -p` use `decode_image` |
| `unsupported resize interpolation` | unknown `method`; see [resize](resize.md) |
| `correlation template pixel budget exceeded` | the template has more than 16,777,216 pixels |

**Build fails on `mem.diff_row_u8`.** `vision.simd` needs a DaoMai build with that
primitive; use `difference_bounds_u8_packed` instead. See [platforms](platforms.md).

**`from dvision import ...` is not found after `daomai install`.** The `dvision`
import is not in releases up to v0.1.2. Import from `vision`.
