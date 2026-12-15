# Arrays

These functions are available from `vision` and `vision.array`.

## Matrices

```tigr
from vision import MatrixF64, matmul_f64, matrix_f64

left: MatrixF64 = matrix_f64(2, 2, [1.0, 2.0, 3.0, 4.0])
right: MatrixF64 = matrix_f64(2, 1, [5.0, 6.0])
product: MatrixF64 = matmul_f64(left, right)
print(product.at(0, 0))    # 17.0
```

- `MatrixF64` owns a contiguous row-major matrix. `matrix_f64(rows, cols, values)` copies borrowed values and validates the shape. Zero-length dimensions are supported.
- `matmul_f64` produces an independently owned result. It reuses a cache-sized packed panel of the right operand and computes two output rows together. Incompatible dimensions or invalid storage raise `ValueError`.
- `transpose_f64` returns a tiled copy. `dot_f64` accepts equally sized borrowed vectors and returns a double-precision scalar.

## Histograms

- `histogram_u8(data, width, height, stride)` returns 256 integer counts for a strided two-dimensional byte array. The buffer must contain every padded row. Padding is excluded and an empty shape returns zero counts. The implementation selects between direct counting and counting runs of equal values. Both paths count every sample exactly.
- `histogram_u8_packed(source, source_length, width, height, stride)` counts a borrowed native Gray8 plane and returns 256 integer counts. The length is in bytes and can end at the last active pixel. An empty shape returns zero counts and accepts a null source.
- `histogram_u8_packed_into(source, source_length, width, height, stride, counts)` overwrites the first 256 counters and preserves the suffix. Supply at least 256 elements and keep the source disjoint from the counters. The packed APIs require DaoMai v0.2.16 and use the native histogram kernel.
- `histogram_rank_u8(counts, rank)` selects the sample at a zero-based rank in sorted order without sorting the bytes. Negative counts and ranks outside the represented samples raise `ValueError`.

```tigr
from vision import histogram_rank_u8, histogram_u8

data: bytearray = [9, 3, 7, 3]
counts: list[int] = histogram_u8(data, 4, 1, 4)
print(counts[3], histogram_rank_u8(counts, 2))    # 2 7
```

See also [frame differences](differences.md).
