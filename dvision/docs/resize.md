# Resizing interleaved 8-bit images

```tigr
from vision import ResizeU8Plan, ResizeU8Workspace, resize_u8_plan

input_pixels: bytearray = [20, 40, 60, 80]
plan: ResizeU8Plan = resize_u8_plan(2, 2, 1, 1)
workspace: ResizeU8Workspace = ResizeU8Workspace()
resized: bytearray = plan.execute(input_pixels, 2, workspace)
print(int(resized[0]))    # 50
```

`resize_u8_plan(source_width, source_height, width, height, channels=1, method="linear-exact")`
accepts one to four interleaved channels, positive dimensions up to 65,536 per
axis and at most 16,777,216 pixels per image. Strides count bytes and are at
least the active row width. The last row may omit padding. All channels are
filtered independently, including alpha. The modes are:

- `linear-exact` uses half-pixel bilinear coordinates, replicated edges
  and fixed-point coefficients for 8-bit OpenCV-compatible output.
- `nearest` uses the legacy OpenCV top-left coordinate convention.
- `nearest-exact` uses the accumulated half-pixel convention in OpenCV
  5.1 and Pillow's full-image nearest resize.
- `nearest-q16` uses the OpenCV 4.12 fixed-point convention with widened
  arithmetic for long axes.
- `nearest-center` selects the containing pixel at each exact rational
  source centre, with ties going to the higher index.

`execute(source, stride, workspace)` returns packed bytes. `execute_into(source,
stride, out, out_stride, workspace)` writes only the active destination bytes and
accepts an output that aliases the source. It uses a reusable staging buffer.
Reuse the plan and a workspace for successive frames. Use separate workspaces for
overlapping calls.

For allocation-free half-size resize on x64 see [platforms](platforms.md).
