"""
Disk media loading and procedural fallback image generation.
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np
from numpy.typing import NDArray
import pygame

_IMAGE_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp")


def create_fallback_pattern(grid_size: int) -> NDArray[np.uint8]:
    """
    Generates a procedural test image mixing gradients and sharp edges.
    """
    axis = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")

    r_ch = 0.5 + 0.45 * gy
    g_ch = 0.35 + 0.45 * gx
    b_ch = 0.65 - 0.35 * (gx * gy)

    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)

    circle_mask = (gx * gx + gy * gy) < 0.28
    rgb[circle_mask] = [0.95, 0.55, 0.15]

    box_mask = (np.abs(gx + 0.35) < 0.22) & (np.abs(gy + 0.35) < 0.22)
    rgb[box_mask] = [0.15, 0.75, 0.90]

    stripe_mask = np.abs(gx - gy) < 0.08
    rgb[stripe_mask] = [0.95, 0.95, 0.95]

    clipped = np.clip(rgb * 255.0, 0.0, 255.0)
    return clipped.astype(np.uint8)


def load_image_targets(
    image_dir: str, grid_size: int
) -> List[Tuple[str, NDArray[np.uint8]]]:
    """
    Loads and aspect-scales images from image_dir, or returns fallback.
    """
    folder = Path(image_dir)
    loaded: List[Tuple[str, NDArray[np.uint8]]] = []

    if folder.exists() and folder.is_dir():
        paths = sorted(
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        for path in paths:
            try:
                raw_surf = pygame.image.load(str(path))
                orig_w, orig_h = raw_surf.get_size()
                target_w, target_h = _compute_scaled_size(
                    orig_w, orig_h, grid_size
                )
                scaled = pygame.transform.smoothscale(
                    raw_surf, (target_w, target_h)
                )
                arr = pygame.surfarray.array3d(scaled).astype(np.uint8)
                loaded.append((path.name, arr))
            except pygame.error:
                continue

    if not loaded:
        loaded.append(
            ("Procedural Pattern", create_fallback_pattern(grid_size))
        )
    return loaded


def _compute_scaled_size(
    orig_w: int, orig_h: int, max_side: int
) -> Tuple[int, int]:
    """
    Scales dimensions so the longest edge equals max_side.
    """
    if orig_w <= 0 or orig_h <= 0:
        return max_side, max_side

    if orig_w >= orig_h:
        scaled_h = max(8, int(round(max_side * (orig_h / float(orig_w)))))
        return max_side, scaled_h

    scaled_w = max(8, int(round(max_side * (orig_w / float(orig_h)))))
    return scaled_w, max_side
