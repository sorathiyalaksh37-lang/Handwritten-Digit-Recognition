"""Reusable image preprocessing for custom handwritten digit images."""

from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy import ndimage
import torch


def _otsu_threshold(arr: np.ndarray) -> float:
    """Compute Otsu's threshold for a float array in [0, 255]."""
    hist, _ = np.histogram(arr.ravel(), bins=256, range=(0.0, 255.0))
    total = arr.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_b = 0.0
    w_b = 0
    max_var = -1.0
    thresh = 127.0

    for t in range(256):
        w_b += int(hist[t])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * float(hist[t])
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            thresh = float(t)

    return thresh


def preprocess_image(image_path: Union[str, Path, Image.Image]) -> torch.Tensor:
    """Load and preprocess a digit image (path or PIL Image) into a [1, 1, 28, 28] float32 tensor in [0, 1]."""
    if isinstance(image_path, Image.Image):
        orig_gray = image_path.convert("L")
    else:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        try:
            with Image.open(path) as img:
                orig_gray = img.convert("L")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Unable to open valid image at {path}: {exc}") from exc

    # Downscale oversized photos for stable background-gradient estimation
    arr_work = orig_gray
    max_side = max(arr_work.size)
    if max_side > 512:
        scale_work = 512.0 / max_side
        arr_work = arr_work.resize(
            (max(1, int(round(arr_work.size[0] * scale_work))), max(1, int(round(arr_work.size[1] * scale_work)))),
            Image.Resampling.LANCZOS,
        )

    raw_gray = np.array(arr_work, dtype=np.float32)

    # 1. Detect background polarity from border median and invert light-background images
    border_pixels = np.concatenate([raw_gray[0, :], raw_gray[-1, :], raw_gray[:, 0], raw_gray[:, -1]])
    inverted = float(np.median(border_pixels)) > 127.0
    arr = (255.0 - raw_gray) if inverted else raw_gray.copy()

    # 2. Subtract smooth background only when uneven illumination is present
    sigma_bg = max(15.0, min(arr.shape) / 6.0)
    bg_est = ndimage.gaussian_filter(arr, sigma=sigma_bg)
    arr_flat = np.clip(arr - bg_est, 0.0, 255.0)
    use_adaptive = float(np.std(border_pixels)) > 8.0 and float(arr_flat.max()) > 25.0
    signal = arr_flat if use_adaptive else arr

    # 3. Otsu thresholding (moderated by 0.65 factor to preserve thin strokes)
    t_otsu = _otsu_threshold(signal)
    t_eff = max(t_otsu * 0.65, 20.0)
    fg_mask = signal > t_eff

    # 4. Connected-components filtering: keep main digit & legitimate strokes, drop distant watermarks/noise
    labeled, num_features = ndimage.label(fg_mask)
    if num_features > 1:
        comp_masses = ndimage.sum(signal * fg_mask, labeled, range(1, num_features + 1))
        largest_idx = int(np.argmax(comp_masses)) + 1
        largest_mass = comp_masses[largest_idx - 1]
        ly, _ = np.where(labeled == largest_idx)
        ly_max = ly.max()
        l_height = max(1, ly_max - ly.min() + 1)

        keep_mask = np.zeros_like(fg_mask)
        for cid in range(1, num_features + 1):
            c_mass = comp_masses[cid - 1]
            cy, _ = np.where(labeled == cid)
            far_below = cy.min() > ly_max + 0.12 * l_height
            if cid == largest_idx or (c_mass >= 0.08 * largest_mass and not far_below):
                keep_mask[labeled == cid] = True
        fg_mask = keep_mask

    cleaned = np.where(fg_mask, signal, 0.0)

    # 5. Bounding-box crop & aspect-ratio-preserving resize into 20x20
    coords = np.argwhere(cleaned > 0)
    if coords.size > 0:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0) + 1
        cropped = cleaned[y_min:y_max, x_min:x_max]
    else:
        cropped = cleaned

    h, w = cropped.shape
    if max(h, w) > 0:
        scale = 20.0 / max(h, w)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = np.array(
            Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
    else:
        new_h, new_w = 20, 20
        resized = np.zeros((20, 20), dtype=np.float32)

    # 6. Normalize foreground to [0, 1] without amplifying background noise
    fg_pixels = resized[resized > 0]
    if fg_pixels.size > 0:
        peak = float(np.percentile(fg_pixels, 98))
        resized = np.clip(resized / peak, 0.0, 1.0) if peak > 0 else resized / 255.0
    else:
        resized = resized / 255.0

    # 7. Place on 28x28 black canvas and center by center-of-mass
    canvas = np.zeros((28, 28), dtype=np.float32)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    mass = float(canvas.sum())
    if mass > 0:
        yy, xx = np.indices((28, 28))
        cy = float((yy * canvas).sum() / mass)
        cx = float((xx * canvas).sum() / mass)
        shift_y = int(round(14.0 - cy))
        shift_x = int(round(14.0 - cx))

        nz_y, nz_x = np.where(canvas > 0)
        if nz_y.size > 0:
            shift_y = max(-int(nz_y.min()), min(27 - int(nz_y.max()), shift_y))
            shift_x = max(-int(nz_x.min()), min(27 - int(nz_x.max()), shift_x))

        shifted = np.zeros_like(canvas)
        for y in range(28):
            ny = y + shift_y
            if 0 <= ny < 28:
                for x in range(28):
                    nx = x + shift_x
                    if 0 <= nx < 28:
                        shifted[ny, nx] = canvas[y, x]
        canvas = shifted

    return torch.from_numpy(canvas).unsqueeze(0).unsqueeze(0)
