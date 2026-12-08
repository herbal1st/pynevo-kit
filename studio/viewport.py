"""
Normalized media viewport pan/zoom state and raster/crosshair helpers.
"""

from typing import Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
import pygame

import config

_MEDIA_ZOOM_FACTOR: float = 1.25
_MEDIA_MAX_ZOOM: float = 16.0
_ZOOM_RENDER_MAX_SIDE: int = 256


class MediaViewport:
    """
    Tracks normalized pan/zoom state and cursor-anchored zoom operations.
    """

    def __init__(self) -> None:
        """
        Initializes viewport at 1.0x full-frame view.
        """
        self.zoom: float = 1.0
        self.center_x: float = 0.5
        self.center_y: float = 0.5

    @property
    def is_zoomed(self) -> bool:
        """
        Returns True when zoomed in past 1.0x.
        """
        return self.zoom > 1.001

    def reset(self) -> None:
        """
        Resets viewport back to full 1.0x view.
        """
        self.zoom = 1.0
        self.center_x = 0.5
        self.center_y = 0.5

    def bounds(self) -> Tuple[float, float, float, float]:
        """
        Returns normalized visible bounds (u0, u1, v0, v1) in [0.0, 1.0].
        """
        if not self.is_zoomed:
            return 0.0, 1.0, 0.0, 1.0

        half = 0.5 / self.zoom
        u0 = max(0.0, self.center_x - half)
        u1 = min(1.0, self.center_x + half)
        v0 = max(0.0, self.center_y - half)
        v1 = min(1.0, self.center_y + half)
        return u0, u1, v0, v1

    def zoom_at(self, steps: int, rel_x: float, rel_y: float) -> None:
        """
        Zooms toward or away from normalized cursor offset (rel_x, rel_y).
        """
        if steps == 0:
            return

        rx = max(0.0, min(1.0, rel_x))
        ry = max(0.0, min(1.0, rel_y))
        u0, u1, v0, v1 = self.bounds()
        u_cursor = u0 + rx * (u1 - u0)
        v_cursor = v0 + ry * (v1 - v0)

        if steps > 0:
            new_zoom = min(
                _MEDIA_MAX_ZOOM, self.zoom * (_MEDIA_ZOOM_FACTOR**steps)
            )
        else:
            new_zoom = max(
                1.0, self.zoom / (_MEDIA_ZOOM_FACTOR ** (-steps))
            )

        if new_zoom <= 1.001:
            self.reset()
            return

        half = 0.5 / new_zoom
        new_cx = u_cursor - (rx - 0.5) / new_zoom
        new_cy = v_cursor - (ry - 0.5) / new_zoom
        self.zoom = new_zoom
        self.center_x = max(half, min(1.0 - half, new_cx))
        self.center_y = max(half, min(1.0 - half, new_cy))

    def probe_uv(
        self,
        mouse_pos: Tuple[int, int],
        media_rects: Sequence[pygame.Rect],
    ) -> Tuple[float, float]:
        """
        Maps hovered screen cursor to normalized media UV coordinates.
        """
        mx, my = mouse_pos
        u0, u1, v0, v1 = self.bounds()
        for rect in media_rects:
            if rect.collidepoint(mx, my):
                rx = (mx - rect.x) / float(max(1, rect.w))
                ry = (my - rect.y) / float(max(1, rect.h))
                u = max(0.0, min(1.0, u0 + rx * (u1 - u0)))
                v = max(0.0, min(1.0, v0 + ry * (v1 - v0)))
                return u, v

        if self.is_zoomed:
            return self.center_x, self.center_y
        return 0.0, 0.0


def compute_media_rect(
    container: pygame.Rect, grid_w: int, grid_h: int
) -> pygame.Rect:
    """
    Computes centered aspect-preserving rect inside a square container.
    """
    safe_w = max(1, grid_w)
    safe_h = max(1, grid_h)
    scale = min(container.w / float(safe_w), container.h / float(safe_h))
    disp_w = max(1, int(round(safe_w * scale)))
    disp_h = max(1, int(round(safe_h * scale)))
    disp_x = container.x + (container.w - disp_w) // 2
    disp_y = container.y + (container.h - disp_h) // 2
    return pygame.Rect(disp_x, disp_y, disp_w, disp_h)


def compute_zoom_render_size(grid_w: int, grid_h: int) -> Tuple[int, int]:
    """
    Computes high-density (w, h) grid resolution for zoomed neural renders.
    """
    safe_w = max(1, grid_w)
    safe_h = max(1, grid_h)
    if safe_w >= safe_h:
        out_w = _ZOOM_RENDER_MAX_SIDE
        out_h = max(8, int(round(out_w * (safe_h / float(safe_w)))))
        return out_w, out_h

    out_h = _ZOOM_RENDER_MAX_SIDE
    out_w = max(8, int(round(out_h * (safe_w / float(safe_h)))))
    return out_w, out_h


def crop_raster_grid(
    grid: NDArray[np.uint8],
    viewport: MediaViewport,
    out_w: int,
    out_h: int,
) -> NDArray[np.uint8]:
    """
    Crops target raster grid via exact nearest-neighbor UV sampling.
    """
    if not viewport.is_zoomed:
        return grid

    u0, u1, v0, v1 = viewport.bounds()
    gw, gh = grid.shape[0], grid.shape[1]
    xs = np.linspace(u0 * gw, u1 * gw, out_w, endpoint=False)
    ys = np.linspace(v0 * gh, v1 * gh, out_h, endpoint=False)
    xi = np.clip(xs.astype(int), 0, gw - 1)
    yi = np.clip(ys.astype(int), 0, gh - 1)
    return grid[np.ix_(xi, yi)]


def draw_crosshair(
    surface: pygame.Surface,
    rect: pygame.Rect,
    u: float,
    v: float,
    viewport: MediaViewport,
) -> None:
    """
    Draws a crisp reticle on a media rect at normalized UV coordinate.
    """
    u0, u1, v0, v1 = viewport.bounds()
    rel_x = (u - u0) / max(1e-6, u1 - u0)
    rel_y = (v - v0) / max(1e-6, v1 - v0)
    if not (0.0 <= rel_x <= 1.0 and 0.0 <= rel_y <= 1.0):
        return

    cx = rect.x + int(round(rel_x * rect.w))
    cy = rect.y + int(round(rel_y * rect.h))
    arm = 6

    pygame.draw.circle(surface, (0, 0, 0), (cx, cy), 5, 2)
    pygame.draw.circle(surface, config.COLOR_LABEL, (cx, cy), 4, 1)
    pygame.draw.line(
        surface, config.COLOR_LABEL, (cx - arm, cy), (cx + arm, cy), 1
    )
    pygame.draw.line(
        surface, config.COLOR_LABEL, (cx, cy - arm), (cx, cy + arm), 1
    )
