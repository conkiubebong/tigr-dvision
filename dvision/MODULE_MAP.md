# TigrDaoMaiVison module map

Paths are relative to the repository root.

| Path | Responsibility |
| --- | --- |
| dvision/__init__.tg | Main import named after the module; re-exports from vision |
| dvision/docs/ | User documentation |
| vision/ | Public entry point and explicit re-exports |
| vision/array/_matrix.tg | Packed float64 matrices, dot products, transpose and matrix multiplication |
| vision/array/_histogram.tg | Exact strided byte histograms and rank queries |
| vision/array/_difference.tg | Checked byte-array differences and their enclosing rectangle |
| vision/array/_difference_packed.tg | Same reduction for borrowed native buffers with byte-lane comparisons |
| vision/array/_histogram_packed.tg | Histogram accumulation for native Gray8 planes and reusable counters |
| vision/simd.tg | Optional x64 difference reduction using DaoMai's SSE2 row primitive |
| vision/image/_contrast.tg | Gray8 contrast stretching with nearest-rank bounds |
| vision/image/_threshold.tg | Fixed and automatic Gray8 cutoffs and managed output |
| vision/image/_threshold_packed.tg | Native plane thresholding with checked strides and DaoMai vector operations |
| vision/image/_components.tg | Inclusive thresholding, run labeling and the compact component table |
| vision/image/_components_packed.tg | Eight-sample thresholding from borrowed packed Gray8 memory |
| vision/image/_shape.tg | Strided pixel buffer validation |
| vision/image/_canny.tg | Gray8 Sobel gradients, directional peaks and Canny edge linking |
| vision/image/_background_mog2.tg | Adaptive Gray8 and BGR8 Gaussian mixtures with sparse secondary modes and reusable masks |
| vision/image/_contours.tg | Checked mask APIs, reusable workspace and retrieval hierarchy |
| vision/image/_contour_trace.tg | Padded labels and eight-neighbor border following |
| vision/image/_contour_result.tg | Compact contour paths, hierarchy and geometry |
| vision/image/_morphology.tg | Flat morphology masks, sparse operations, workspace and composite operations |
| vision/image/_morphology_rect.tg | Separable Gray8 rectangular extrema and border mapping |
| vision/image/_distance.tg | Public Gray8 distance planes and reusable workspace |
| vision/image/_distance_grid.tg | Site scanning, single-site distances, and Manhattan and chessboard propagation |
| vision/image/_distance_squared.tg | Exact squared Euclidean distance via local neighborhoods and row envelopes |
| vision/image/_resize.tg | Interleaved 8-bit nearest and bilinear resize, plans and alias-safe workspaces |
| vision/image/_resize_packed.tg | x64 Gray8 exact half resize with four rounded samples per word |
| vision/image/_match.tg | Exact and bounded absolute-difference search |
| vision/image/_template_correlation.tg | Gray8 normalized correlation and score bounds |
| vision/image/_affine_peak.tg | Integer test for perfect normalized correlation in best-only mode |
| vision/image/_affine_screen.tg | High-score seeding, variance bounds and exhaustive verification of remaining candidates |
| vision/image/_match_nms.tg | Compact candidate buffers, stable score ordering and spatial suppression |
| vision/io/_raster.tg | Packed image raster and frame or page metadata |
| vision/io/_loader.tg | Image signatures, pixel budgets and codec dispatch |
| vision/io/_android.tg | Raw Android screenshot pixel conversion |
| vision/io/_codecs/ | Decoder sources with pinned provenance and license notices |
| tests/ | Native drivers and exact NumPy, OpenCV and exhaustive scalar comparisons |

The image contrast kernel uses the array histogram and rank query. TigrDaoMaiVison
has no external Tigr module dependencies.
