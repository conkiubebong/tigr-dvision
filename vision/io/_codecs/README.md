# Codec source snapshots

The independent Tigr decoders are drawn from the integration at
[tigr_dmiv c204780](https://github.com/conkiubebong/tigr_dmiv/tree/c204780c4d94250025bf4e36d4e7a10f9b724e9c/dmiv/_vendor).
This directory contains the decoder files and their dependency closure.

| Decoder | Upstream codec revision |
| --- | --- |
| PNG | [Tigr Image 928d3c9](https://github.com/conkiubebong/tigr_image/tree/928d3c9f49e202fe22e2ce60c16c799d9d2e9c73) |
| BMP | [Tigr Image 8882b51](https://github.com/conkiubebong/tigr_image/tree/8882b516b9b3e76871cf133851ea3469f5e4f54a/image/bmp) |
| GIF | [Tigr Image 70d2dff](https://github.com/conkiubebong/tigr_image/tree/70d2dff69cc7d22e4728d620082ef3e9aad9b0f1/image/gif) |
| TIFF | [Tigr Image 0402158](https://github.com/conkiubebong/tigr_image/tree/0402158692fcdbfd3dc5f02a3de6e4ac5b3aff49/image/tiff) |
| JPEG | [Tigr JPEG e5c6a2f](https://github.com/conkiubebong/tigr_jpeg/tree/e5c6a2f3552a68f4aafb8bc5aa04309a852d8465) |

The DEFLATE, checksum and hex dependencies use the same pinned sources
as the DMIV integration. The license directory includes their original
notices and the upstream zlib notice distributed with Tigr Deflate.
DVision relocates TIFF dependency imports and inflates PNG scanlines
into packed storage. Sub, Average and Paeth track the previous reconstructed
byte per channel lane. Paeth also keeps the upper-left byte in a local and
computes the exact predictor with integer comparisons at the trisection points.
[PNG filter definitions](https://www.w3.org/TR/png-3/#9Filters)

DVision groups DEFLATE scratch tables in fields the current
DaoMai compiler can release at the end of each decode. Decoder package initializers omit
encoder exports. [Pinned PNG dependencies](https://github.com/conkiubebong/tigr_dmiv/blob/c204780c4d94250025bf4e36d4e7a10f9b724e9c/dmiv/_vendor/png/README.md)
