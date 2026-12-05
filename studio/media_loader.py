"""
Disk media loading and procedural fallback image and animation builders.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
import pygame

_IMAGE_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp")
_MIN_FRAME_DELAY_MS: float = 15.0
_DEFAULT_FRAME_DELAY_MS: float = 100.0


@dataclass(frozen=True, slots=True)
class GifTarget:
    """
    Stores decoded looping animation frames and timing metadata.
    """

    name: str
    frames: NDArray[np.uint8]
    frame_delays: Tuple[float, ...]
    loop_duration: float


def supports_gif_decoding() -> bool:
    """
    Returns True if pygame-ce animated GIF loading is available.
    """
    return hasattr(pygame.image, "load_animation")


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


def create_fallback_animation(
    grid_size: int,
    num_frames: int = 32,
    loop_duration: float = 2.0,
) -> GifTarget:
    """
    Generates a seamless procedural looping animation for GIF fallback.
    """
    safe_frames = max(4, num_frames)
    axis = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    frame_list: List[NDArray[np.uint8]] = []

    for idx in range(safe_frames):
        phase = (2.0 * np.pi * idx) / float(safe_frames)
        sin_p = float(np.sin(phase))
        cos_p = float(np.cos(phase))

        r_ch = 0.45 + 0.35 * gy + 0.15 * sin_p
        g_ch = 0.35 + 0.35 * gx + 0.15 * cos_p
        b_ch = 0.60 - 0.25 * (gx * gy)
        rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)

        cx = 0.42 * cos_p
        cy = 0.42 * sin_p
        circle_mask = ((gx - cx) ** 2 + (gy - cy) ** 2) < 0.12
        rgb[circle_mask] = [0.95, 0.55, 0.15]

        bx = -0.38 * cos_p
        by = 0.38 * sin_p
        box_mask = (np.abs(gx - bx) < 0.18) & (np.abs(gy - by) < 0.18)
        rgb[box_mask] = [0.15, 0.75, 0.90]

        stripe_mask = np.abs(gx - gy - 0.35 * sin_p) < 0.06
        rgb[stripe_mask] = [0.95, 0.95, 0.95]

        clipped = np.clip(rgb * 255.0, 0.0, 255.0)
        frame_list.append(clipped.astype(np.uint8))

    delay = loop_duration / float(safe_frames)
    delays = tuple(delay for _ in range(safe_frames))
    return GifTarget(
        name="Procedural Orbit",
        frames=np.stack(frame_list, axis=0),
        frame_delays=delays,
        loop_duration=loop_duration,
    )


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


def load_gif_targets(
    gif_dir: str,
    grid_size: int,
    max_frames: int,
    bg_color: Tuple[int, int, int] = (15, 15, 20),
) -> List[GifTarget]:
    """
    Loads animated GIFs via pygame-ce, or returns procedural fallback.
    """
    if not supports_gif_decoding():
        return [create_fallback_animation(grid_size)]

    folder = Path(gif_dir)
    loaded: List[GifTarget] = []

    if folder.exists() and folder.is_dir():
        paths = sorted(
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ".gif"
        )
        for path in paths:
            try:
                target = _decode_gif_file(
                    path, grid_size, max_frames, bg_color
                )
                if target is not None:
                    loaded.append(target)
            except (pygame.error, ValueError, RuntimeError):
                continue

    if not loaded:
        loaded.append(create_fallback_animation(grid_size))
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


def _decode_gif_file(
    path: Path,
    grid_size: int,
    max_frames: int,
    bg_color: Tuple[int, int, int],
) -> Optional[GifTarget]:
    """
    Decodes, subsamples, composites, and aspect-scales one GIF file.
    """
    raw_frames = pygame.image.load_animation(str(path))
    if not raw_frames:
        return None

    delays_sec: List[float] = []
    for _, raw_delay in raw_frames:
        delay_ms = float(raw_delay)
        if delay_ms <= _MIN_FRAME_DELAY_MS:
            delay_ms = _DEFAULT_FRAME_DELAY_MS
        delays_sec.append(delay_ms / 1000.0)

    total_duration = sum(delays_sec)
    if len(raw_frames) > max(1, max_frames):
        indices = np.linspace(
            0, len(raw_frames) - 1, max(1, max_frames), dtype=int
        )
        selected = [raw_frames[i][0] for i in indices]
        kept_delays = [delays_sec[i] for i in indices]
        kept_sum = sum(kept_delays)
        scale = total_duration / kept_sum if kept_sum > 0.0 else 1.0
        kept_delays = [d * scale for d in kept_delays]
    else:
        selected = [surf for surf, _ in raw_frames]
        kept_delays = delays_sec

    orig_w, orig_h = selected[0].get_size()
    target_w, target_h = _compute_scaled_size(orig_w, orig_h, grid_size)
    canvas = pygame.Surface((orig_w, orig_h))

    frame_arrays: List[NDArray[np.uint8]] = []
    for frame_surf in selected:
        canvas.fill(bg_color)
        canvas.blit(frame_surf, (0, 0))
        scaled = pygame.transform.smoothscale(canvas, (target_w, target_h))
        arr = pygame.surfarray.array3d(scaled).astype(np.uint8)
        frame_arrays.append(arr)

    stacked = np.stack(frame_arrays, axis=0).astype(np.uint8, copy=False)
    return GifTarget(
        name=path.name,
        frames=stacked,
        frame_delays=tuple(kept_delays),
        loop_duration=sum(kept_delays),
    )
