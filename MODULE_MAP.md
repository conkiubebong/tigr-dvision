# Tigr Vision module map

| Path | Responsibility |
| --- | --- |
| vision/ | Public entry point and explicit re-exports |
| vision/array/ | Packed float64 matrices, dot products, transpose and matrix multiplication |
| vision/image/_shape.tg | Strided pixel buffer validation |
| vision/image/_match.tg | Exact and bounded absolute-difference search |
| vision/image/_template_correlation.tg | Gray8 normalized correlation and score bounds |
| vision/image/_affine_peak.tg | Integer test for perfect normalized correlation in best-only mode |
| vision/image/_affine_screen.tg | High-score seeding, variance bounds and exhaustive verification of remaining candidates |
| vision/image/_match_nms.tg | Spatial indexing and suppression of overlapping matches |
| tests/ | Native drivers and exact NumPy, OpenCV and exhaustive scalar comparisons |
