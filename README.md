# TigrDaoMaiVison

TigrDaoMaiVison provides numerical arrays and computer vision for Tigr. It includes float64 matrices, histograms, frame differences, adaptive video background subtraction, Gray8 contrast and thresholding, Canny edge detection, morphology, distance transforms, connected components, boundary contours, template matching, resizing, and PNG, JPEG, BMP, GIF and TIFF decoding. The repository is `tigr_dvision`, with no external Tigr module dependencies.

## Install

This release is built and tested with DaoMai v0.2.25.

```sh
daomai install tigr_dvision
```

## Quick start

```tigr
from vision import MaskComponents, component_stats_gray8

mask: bytearray = bytearray(4)
mask[0] = u8(255)
regions: MaskComponents = component_stats_gray8(mask, 2, 2, 2)
print(regions.count)    # 1
```

Build and run it as described in the [quick start](dvision/docs/quick-start.md).

## Imports

| Import | Gives | Pages |
|---|---|---|
| `vision` | the common array and image functions | [Quick start](dvision/docs/quick-start.md) |
| `vision.array` | matrices, histograms, frame differences | [Arrays](dvision/docs/arrays.md), [Differences](dvision/docs/differences.md) |
| `vision.image` | contrast, thresholding, background subtraction, Canny, morphology, distance, components, contours, matching, resize | [Filters](dvision/docs/filters.md), [Background subtraction](dvision/docs/background.md), [Components](dvision/docs/components.md), [Contours](dvision/docs/contours.md), [Template matching](dvision/docs/template-matching.md), [Resize](dvision/docs/resize.md) |
| `vision.io` | image decoding and raw Android screenshots | [Image I/O](dvision/docs/image-io.md) |
| `vision.simd` | x64-only entry points | [Platforms](dvision/docs/platforms.md) |
| `dvision` | `vision.array` and `vision.image` functions under the module name | [Quick start](dvision/docs/quick-start.md) |

Full index: [dvision/docs/README.md](dvision/docs/README.md). Licence: [MIT](dvision/LICENSE-MIT) or [Apache-2.0](dvision/LICENSE-APACHE), at your option. See [project naming](dvision/TRADEMARKS.md) for use of the TigrDaoMaiVison name.
