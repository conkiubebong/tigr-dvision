# Video background subtraction

`Mog2Background` learns an adaptive mixture of Gaussians from successive native uint8 Gray8 or BGR8 frames. It returns a Gray8 foreground mask with values 0 for background, 255 for foreground and an optional shadow value. The first frame initializes the model. A size or channel change and a learning rate of at least 1 initialize a new model. A negative learning rate chooses the history-based rate. A rate of 0 freezes learning once initialized.

```tigr
from dvision import Mog2Background, create_background_mog2

model: Mog2Background = create_background_mog2(500, 16.0, True)
frame: bytearray = bytearray(4)
frame[0] = u8(90)
mask: bytearray = bytearray(4)
model.apply_into(frame, mask, 2, 2, 1, 2, 2)
print(int(mask[0]))  # 127, the initial shadow value
```

`Mog2Options` exposes history, mixture count, distance thresholds for classification and component creation, background ratio, variance limits, complexity reduction, and shadow detection, threshold and value. Pass an options object to `Mog2Background(options)` or use the defaults from `create_background_mog2()`. Update fields through `model.options` between frames. Changing the mixture limit resets the model on the next call. The supported mixture count is 1 through 16 and the frame pixel limit is 16,777,216.

- `apply` returns a contiguous mask. `apply_into` writes into reusable managed storage with a supplied stride and preserves padding. It stages the input before writing, so a managed input and mask can share storage.
- `apply_packed_into` takes borrowed native input and output buffers, their capacities and byte strides. It accepts disjoint planes or an identical Gray8 address and stride. It checks spans before updating the model.
- `background_image` returns the learned weighted background in the input channel order. `background_image_into` writes it into reusable storage and preserves padding. Before the first input the allocated form returns an empty image.
- `reset` releases learned state and internal scratch storage. Use one model per stream and call its methods sequentially.

One Gaussian is stored directly per pixel. Extra modes use a shared arena with recycled slots. A row whose samples equal their single-Gaussian means at the variance floor can return a zero mask when its next input is unchanged. Rows with changed samples go through the normal update.

The implementation follows adaptive per-pixel density estimation, and the checked OpenCV comparison covers CPU uint8 Gray8 and BGR8. Float input, additional channel counts, OpenCL and serialized OpenCV model interchange remain open. [Zivkovic, 2004](https://www.dare.uva.nl/id/5655e0ce-f18f-471f-af8a-153f45565e51) · [OpenCV MOG2](https://docs.opencv.org/4.12.0/d7/d7b/classcv_1_1BackgroundSubtractorMOG2.html)
