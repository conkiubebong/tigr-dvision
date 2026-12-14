# Architecture

`vision/` holds the implementation: `array/` (matrices, histograms,
differences), `image/` (image operations) and `io/` (raster, loader and codecs).
`vision/__init__.tg` re-exports the common functions, `vision/simd.tg` holds the
x64 entry points, and `dvision/__init__.tg` is the main import that re-exports
from `vision`. Files with a leading underscore are internal.

The per-file list is in the [module map](../../MODULE_MAP.md). The image contrast
kernel uses the array histogram and rank query. There are no external Tigr module
dependencies; codec sources are vendored in
[vision/io/_codecs](../../../vision/io/_codecs/README.md).
