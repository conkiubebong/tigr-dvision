# Tigr-DaoMaiVison module map

| Path | Responsibility |
| --- | --- |
| vision/ | Public entry point and explicit re-exports |
| vision/array/_matrix.tg | Packed float64 matrices, dot products, transpose and matrix multiplication |
| vision/array/_histogram.tg | Exact strided byte histograms and rank queries |
| vision/array/_difference.tg | Checked byte-array differences and their enclosing rectangle |
| vision/array/_difference_packed.tg | Same reduction for borrowed native buffers with byte-lane comparisons |
| vision/simd.tg | Optional x64 difference reduction using DaoMai's SSE2 row primitive |
| vision/image/_contrast.tg | Gray8 contrast stretching with nearest-rank bounds |
| vision/image/_components.tg | Inclusive thresholding, run labeling and the compact component table |
| vision/image/_components_packed.tg | Eight-sample thresholding from borrowed packed Gray8 memory |
| vision/image/_shape.tg | Strided pixel buffer validation |
| vision/image/_match.tg | Exact and bounded absolute-difference search |
| vision/image/_template_correlation.tg | Gray8 normalized correlation and score bounds |
| vision/image/_affine_peak.tg | Integer test for perfect normalized correlation in best-only mode |
| vision/image/_affine_screen.tg | High-score seeding, variance bounds and exhaustive verification of remaining candidates |
| vision/image/_match_nms.tg | Compact candidate buffers, stable score ordering and spatial suppression |
| tests/ | Native drivers and exact NumPy, OpenCV and exhaustive scalar comparisons |

The image contrast kernel uses the array histogram and rank query. Tigr-DaoMaiVison
has no external Tigr module dependencies.
