# This file is a modified version of ImageNet-C/create_c/make_cifar_c.py from
# https://github.com/hendrycks/robustness (commit 8190fe3), which is licensed under the
# Apache License, Version 2.0. The upstream file has no copyright line of its own (the
# repository's LICENSE keeps only the template line), so none is reproduced here.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# NOTICE OF MODIFICATION (Apache-2.0 §4(b)): modified by the Zero2Researcher authors in
# 2026. The changes are listed in the module docstring below. In addition, the Zero2Researcher
# authors translated this file's comments and docstrings into English and made its error
# messages bilingual (Chinese/English, via tr()).
"""CIFAR-10-C-style image corruptions (week 10 lecture, S2 "Research-methods interlude: error analysis and data mismatch").

Hendrycks & Dietterich (ICLR 2019, arXiv:1903.12261) collected common image degradations into
CIFAR-10-C: 15 benchmark corruptions x 5 severities, plus the 4 validation corruptions of the
paper's Appendix B (speckle noise, Gaussian blur, spatter, saturate). This module implements 4 of
them following their code (``gaussian_blur`` is one of the 4 validation corruptions), generated in
memory for the distribution-shift sweep in the lecture::

    from zero2researcher import shift
    x_c = shift.corrupt_cifar(cifar_test.data[:5000], "contrast", severity=2)

**Source and changes** (Apache-2.0 §4(b) requires modified files to state the changes):

- Adapted from the functions ``gaussian_noise``, ``gaussian_blur``, ``contrast``, and
  ``brightness`` in ``ImageNet-C/create_c/make_cifar_c.py`` of the hendrycks/robustness
  repository (commit 8190fe3, Apache License 2.0, https://github.com/hendrycks/robustness );
  **the severity constants are copied verbatim**.
- Upstream processes one PIL image at a time; here a whole batch of uint8 arrays ``(N, H, W, 3)``
  is processed at once (a single ``(H, W, 3)`` image is also accepted).
- Upstream's Gaussian noise uses the global ``np.random``; here it uses a seeded
  ``np.random.default_rng(seed)``, so two runs with the same seed are bit-for-bit identical.
- ``skimage.filters.gaussian(x, sigma=c, multichannel=True)`` is replaced by the equivalent
  ``scipy.ndimage.gaussian_filter`` (sigma = c on the two spatial axes, no blurring along the
  channel and batch axes, ``mode="nearest"``, ``truncate=4.0``, i.e. the scikit-image 0.19 defaults).
- ``skimage.color.rgb2hsv / hsv2rgb`` are replaced by ``matplotlib.colors.rgb_to_hsv / hsv_to_rgb``
  (the same standard formulas).
- Upstream ``make_cifar_c.py`` has 19 corruptions (15 benchmark + 4 validation); the other 15
  are not included (many of them depend on OpenCV, Wand/ImageMagick, or scikit-image).
- As upstream: after multiplying by 255 the result is converted straight to uint8 (truncated,
  not rounded).

**Note**: the paper's authors recommend evaluating on their released dataset (CIFAR-10-C, Zenodo
record 2535967, CC BY 4.0), because corruptions generated in memory are not guaranteed to match it
bit for bit. Accuracies obtained with this module are comparable only within the course, not
directly with the CIFAR-10-C results in the paper.

Depends only on numpy, scipy, and matplotlib (scikit-learn and matplotlib already install them).
"""
from . import tr
import numpy as np

__all__ = ["SEVERITY", "CORRUPTIONS", "corrupt_cifar"]

# Parameters for severities 1-5, copied verbatim from upstream make_cifar_c.py
SEVERITY = {
    "gaussian_noise": [0.04, 0.06, .08, .09, .10],     # standard deviation of the noise (pixels on a 0-1 scale)
    "gaussian_blur": [.4, .6, 0.7, .8, 1],             # sigma of the Gaussian kernel (pixels)
    "contrast": [.75, .5, .4, .3, 0.15],               # shrink factor c toward the mean: smaller means lower contrast
    "brightness": [.05, .1, .15, .2, .3],              # increment of V (brightness) in HSV space
}
CORRUPTIONS = tuple(SEVERITY)


def corrupt_cifar(images, name, severity, seed=0):
    """Apply one CIFAR-10-C corruption to a batch of uint8 color images.

    Parameters
    ----------
    images : uint8 array of shape (N, H, W, 3) (e.g. ``cifar_test.data``) or a single (H, W, 3) image.
    name : one of ``"gaussian_noise"``, ``"gaussian_blur"``, ``"contrast"``, ``"brightness"``.
    severity : severity, an integer from 1 to 5.
    seed : random seed; only affects ``gaussian_noise``. The other three are deterministic.

    Returns a new uint8 array with the same shape as the input (the input is not modified).
    """
    images = np.asarray(images)
    if images.dtype != np.uint8:
        raise TypeError(tr(f"images 应是 uint8 数组（0–255 的原始像素，例如 cifar_test.data），实际 dtype 为 {images.dtype}",
                           f"images should be a uint8 array (raw 0-255 pixels, e.g. cifar_test.data), got dtype {images.dtype}"))
    if images.ndim not in (3, 4) or images.shape[-1] != 3:
        raise ValueError(tr(f"images 的形状应是 (N, H, W, 3) 或 (H, W, 3)，实际 {images.shape}",
                            f"images should have shape (N, H, W, 3) or (H, W, 3), got {images.shape}"))
    if name not in SEVERITY:
        raise ValueError(tr(f"不认识的腐蚀 {name!r}，可选：{', '.join(CORRUPTIONS)}",
                            f"unknown corruption {name!r}; choose from: {', '.join(CORRUPTIONS)}"))
    if isinstance(severity, bool) or int(severity) != severity or not 1 <= severity <= 5:
        raise ValueError(tr(f"severity 应是 1–5 的整数，实际 {severity!r}",
                            f"severity should be an integer from 1 to 5, got {severity!r}"))

    single = images.ndim == 3
    x = (images[None] if single else images).astype(np.float64) / 255.0
    c = SEVERITY[name][int(severity) - 1]

    if name == "gaussian_noise":
        rng = np.random.default_rng(seed)
        out = np.clip(x + rng.normal(size=x.shape, scale=c), 0, 1)
    elif name == "gaussian_blur":
        from scipy.ndimage import gaussian_filter
        # sigma is 0 on the batch and channel axes (scipy skips them): equivalent to skimage's per-image multichannel blur
        out = np.clip(gaussian_filter(x, sigma=(0, c, c, 0), mode="nearest", truncate=4.0), 0, 1)
    elif name == "contrast":
        means = x.mean(axis=(1, 2), keepdims=True)          # mean of each image and channel (upstream: axis=(0, 1))
        out = np.clip((x - means) * c + means, 0, 1)
    else:  # brightness
        from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
        hsv = rgb_to_hsv(x)
        hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
        out = np.clip(hsv_to_rgb(hsv), 0, 1)

    out = (out * 255).astype(np.uint8)                      # same as upstream np.uint8(...): truncation
    return out[0] if single else out
