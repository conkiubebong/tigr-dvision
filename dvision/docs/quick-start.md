# Quick start

## Install

Run this from your project directory:

```sh
daomai install tigr_dvision
```

To pin a release, append its version, for example `daomai install tigr-dvision-0.1.2`.
You can also unpack the source ZIP into `modules/` so the project contains
`modules/vision/__init__.tg`.

## Build and run

Save this as `main.tg`:

```tigr
from vision import MaskComponents, component_stats_gray8

mask: bytearray = bytearray(4)
mask[0] = u8(255)
regions: MaskComponents = component_stats_gray8(mask, 2, 2, 2)
print(regions.count)
```

Run `daomai build main.tg --release --strict -o main` and launch the binary. On
Windows use `-o main.exe`. For a portable DaoMai, pass `--path` with the directory
containing the executable and its bundled `rt/`. The output is `1`.

## Which import

| Import | Contents |
|---|---|
| `vision` | difference bounds, matrices, histograms, template matching, components, contrast and resize |
| `vision.array` | difference bounds, matrices and histograms |
| `vision.image` | all image operations, including morphology and distance transforms |
| `vision.io` | [decoders](image-io.md); imported only when you need them |
| `vision.simd` | [x64 entry points](platforms.md) |

`dvision` is the main import named after the module. It re-exports the functions
of `vision` together with the morphology and distance functions of `vision.image`,
and excludes `vision.io` and `vision.simd`. The released v0.1.2 does not have it;
it is in the repository source and becomes installable with the next release.

```tigr
from dvision import MatrixF64, MorphologyKernel, matrix_f64, morphology_gray8, rectangle_morphology_kernel

matrix: MatrixF64 = matrix_f64(1, 2, [1.0, 2.0])
source: bytearray = bytearray(9)
source[4] = u8(255)
kernel: MorphologyKernel = rectangle_morphology_kernel(3, 3)
result: bytearray = morphology_gray8(source, 3, 3, 3, kernel, "dilate")
print(matrix.at(0, 1), int(result[0]))
```
