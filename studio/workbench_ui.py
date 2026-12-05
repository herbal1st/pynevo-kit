"""
Reusable 3-panel workbench layout, viewport zoom, chart, and card widgets.
"""

from dataclasses import dataclass
from typing import List, Protocol, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
import pygame

import config
from studio.archetypes import LayerSlot, TopologyArchetype

_ZOOM_FACTOR: float = 0.85
_MIN_SPAN: float = 0.5
_MAX_SPAN: float = 100.0
_MEDIA_ZOOM_FACTOR: float = 1.25
_MEDIA_MAX_ZOOM: float = 16.0
_ZOOM_RENDER_MAX_SIDE: int = 256
_COLOR_FOCUS: Tuple[int, int, int] = (80, 200, 255)

DEFAULT_CHART_SPAN: float = max(
    _MIN_SPAN,
    min(_MAX_SPAN, 100.0 - float(config.STUDIO_CHART_MIN_PCT)),
)


class WorkbenchSessionView(Protocol):
    """
    Protocol exposing session metadata required by the info card widget.
    """

    @property
    def active_archetype(self) -> TopologyArchetype:
        """
        Returns the active topology specification.
        """

    @property
    def use_fourier(self) -> bool:
        """
        Indicates whether Fourier positional encoding is enabled.
        """

    @property
    def paused(self) -> bool:
        """
        Indicates whether training updates are currently paused.
        """

    @property
    def layer_slots(self) -> Tuple[LayerSlot, ...]:
        """
        Returns metadata tuples for visible layer columns.
        """

    @property
    def selected_slot_idx(self) -> int:
        """
        Returns index of the currently focused layer slot.
        """

    @property
    def total_neurons(self) -> int:
        """
        Returns total neuron count across hidden and lateral layers.
        """

    @property
    def total_weights(self) -> int:
        """
        Returns total trainable weights and biases in the network.
        """


@dataclass(frozen=True, slots=True)
class DemoLayout:
    """
    Stores computed bounding rectangles for the 3-panel workbench screen.
    """

    left_rect: pygame.Rect
    right_rect: pygame.Rect
    info_rect: pygame.Rect
    chart_rect: pygame.Rect
    graph_rect: pygame.Rect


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


def compute_layout(width: int, height: int) -> DemoLayout:
    """
    Computes 16:9-safe flush 3-column workbench bounds with taller cards.
    """
    pad = 20
    gap = 16
    card_h = 126
    card_gap = 12
    footer_h = 64
    min_graph_w = 360

    avail_h = height - (2 * pad) - footer_h
    max_side_h = avail_h - card_h - card_gap
    max_side_w = (width - (2 * pad) - (2 * gap) - min_graph_w) // 2
    img_side = max(120, min(max_side_h, max_side_w))

    block_h = card_h + card_gap + img_side
    top_y = pad + max(0, (avail_h - block_h) // 2)
    img_y = top_y + card_h + card_gap

    right_x = width - pad - img_side
    info_rect = pygame.Rect(pad, top_y, img_side, card_h)
    left_rect = pygame.Rect(pad, img_y, img_side, img_side)
    chart_rect = pygame.Rect(right_x, top_y, img_side, card_h)
    right_rect = pygame.Rect(right_x, img_y, img_side, img_side)

    center_x = left_rect.right + gap
    center_w = max(120, right_rect.left - gap - center_x)
    graph_rect = pygame.Rect(center_x, top_y, center_w, block_h)

    return DemoLayout(
        left_rect=left_rect,
        right_rect=right_rect,
        info_rect=info_rect,
        chart_rect=chart_rect,
        graph_rect=graph_rect,
    )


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


def compute_slot_rects(
    info_rect: pygame.Rect, num_slots: int
) -> List[pygame.Rect]:
    """
    Calculates bounding hitboxes for layer badges inside top-left card.
    """
    if num_slots <= 0:
        return []

    pad_x = 10
    gap_x = 8
    avail_w = max(10, info_rect.w - (2 * pad_x))
    badge_w = max(24, (avail_w - (num_slots - 1) * gap_x) // num_slots)
    badge_h = 36
    badge_y = info_rect.y + 42

    rects: List[pygame.Rect] = []
    for i in range(num_slots):
        bx = info_rect.x + pad_x + i * (badge_w + gap_x)
        rects.append(pygame.Rect(bx, badge_y, badge_w, badge_h))
    return rects


def step_zoom(span: float, steps: int) -> float:
    """
    Applies logarithmic zoom steps clamped to [_MIN_SPAN, _MAX_SPAN].
    """
    if steps > 0:
        return max(_MIN_SPAN, span * (_ZOOM_FACTOR**steps))
    if steps < 0:
        return min(_MAX_SPAN, span / (_ZOOM_FACTOR ** (-steps)))
    return span


def build_chart_backdrop(rect: pygame.Rect) -> pygame.Surface:
    """
    Pre-renders chart background, faint alpha guides, and border once.
    """
    surf = pygame.Surface((rect.w, rect.h))
    surf.fill(config.COLOR_BG)

    guide_layer = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
    pad_x = 10
    top_y = 36
    bot_y = rect.h - 10
    span_h = max(1, bot_y - top_y)

    for ratio in (0.25, 0.50, 0.75):
        gy = int(round(bot_y - (ratio * span_h)))
        pygame.draw.line(
            guide_layer,
            (255, 255, 255, 28),
            (pad_x, gy),
            (rect.w - pad_x, gy),
            1,
        )

    surf.blit(guide_layer, (0, 0))
    pygame.draw.rect(surf, config.COLOR_BORDER, (0, 0, rect.w, rect.h), 1)
    return surf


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


def draw_info_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    session: WorkbenchSessionView,
    badge_rects: Sequence[pygame.Rect],
    title_font: pygame.font.Font,
    badge_font: pygame.font.Font,
    body_font: pygame.font.Font,
) -> None:
    """
    Renders topology header, interactive layer focus badges, and stats.
    """
    pygame.draw.rect(surface, config.COLOR_BG, rect)
    pygame.draw.rect(surface, config.COLOR_BORDER, rect, 1)

    arch = session.active_archetype
    in_mode = "FOURIER" if session.use_fourier else "RAW"
    pause_str = " [PAUSED]" if session.paused else ""

    title_text = f"[{arch.key}] {arch.label} [{in_mode}]{pause_str}"
    title_surf = title_font.render(title_text, True, config.COLOR_HEADER)
    surface.blit(title_surf, (rect.x + 10, rect.y + 10))

    slots = session.layer_slots
    sel_idx = session.selected_slot_idx

    for idx, (slot, b_rect) in enumerate(zip(slots, badge_rects)):
        is_selected = idx == sel_idx
        act_tag = _format_act_short(slot.activation)
        label_text = f"{slot.tag}:{act_tag} {slot.width}N"

        if is_selected:
            pygame.draw.rect(surface, (25, 30, 42), b_rect)
            pygame.draw.rect(surface, _COLOR_FOCUS, b_rect, 2)
            txt_surf = badge_font.render(label_text, True, _COLOR_FOCUS)
        else:
            pygame.draw.rect(surface, (20, 20, 26), b_rect)
            pygame.draw.rect(surface, config.COLOR_BORDER, b_rect, 1)
            txt_surf = badge_font.render(label_text, True, (205, 205, 215))

        txt_rect = txt_surf.get_rect(center=b_rect.center)
        surface.blit(txt_surf, txt_rect)

    stats_text = (
        f"TOTAL: {session.total_neurons} NEURONS | "
        f"{session.total_weights:,} WEIGHTS"
    )
    stats_surf = body_font.render(stats_text, True, (215, 215, 225))
    surface.blit(stats_surf, (rect.x + 10, rect.y + 92))


def draw_match_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    backdrop: pygame.Surface,
    history: Sequence[float],
    current_match: float,
    step_count: int,
    span: float,
    title_font: pygame.font.Font,
    body_font: pygame.font.Font,
) -> None:
    """
    Renders unified telemetry header and trailing 1:1 pixel match curve.
    """
    surface.blit(backdrop, rect.topleft)

    min_pct = 100.0 - span
    floor_str = _format_zoom_floor(min_pct, span)

    match_str = f"MATCH: {current_match:5.1f}%"
    match_surf = title_font.render(match_str, True, config.COLOR_HEADER)
    surface.blit(match_surf, (rect.x + 10, rect.y + 8))

    step_str = f"STEP: {step_count}"
    step_surf = body_font.render(step_str, True, (225, 225, 230))
    step_rect = step_surf.get_rect(center=(rect.centerx, rect.y + 18))
    surface.blit(step_surf, step_rect)

    zoom_str = f"ZOOM: [{floor_str}-100]%"
    zoom_surf = body_font.render(zoom_str, True, config.COLOR_LABEL)
    zoom_rect = zoom_surf.get_rect(topright=(rect.right - 10, rect.y + 10))
    surface.blit(zoom_surf, zoom_rect)

    if len(history) < 2:
        return

    pad_x = 10
    left_x = rect.x + pad_x
    inner_w = max(2, rect.w - (2 * pad_x))
    top_y = rect.y + 36
    bot_y = rect.bottom - 10
    span_h = max(1, bot_y - top_y)

    visible_history = history[-inner_w:]
    points: List[Tuple[int, int]] = []
    for i, val in enumerate(visible_history):
        pt_x = left_x + i
        val_ratio = (val - min_pct) / span
        pt_y = int(round(bot_y - (val_ratio * span_h)))
        points.append((pt_x, pt_y))

    clip_area = pygame.Rect(rect.x + 1, top_y, rect.w - 2, span_h + 4)
    surface.set_clip(clip_area)
    pygame.draw.lines(surface, config.COLOR_NODE_ACTIVE, False, points, 2)
    surface.set_clip(None)


def draw_footer(
    surface: pygame.Surface,
    width: int,
    height: int,
    media_label: str,
    hint: str,
    media_font: pygame.font.Font,
    hint_font: pygame.font.Font,
) -> None:
    """
    Renders centered active media label and keyboard/mouse shortcut guide.
    """
    media_surf = media_font.render(media_label, True, config.COLOR_LABEL)
    media_rect = media_surf.get_rect(center=(width // 2, height - 54))
    surface.blit(media_surf, media_rect)

    hint_surf = hint_font.render(hint, True, (170, 170, 185))
    hint_rect = hint_surf.get_rect(center=(width // 2, height - 24))
    surface.blit(hint_surf, hint_rect)


def _format_act_short(name: str) -> str:
    """
    Returns compact 4-character abbreviation for layer activation names.
    """
    key = name.lower()
    if key == "tanh":
        return "TANH"
    if key == "relu":
        return "RELU"
    if key in ("leaky_relu", "leakyrelu"):
        return "LEAK"
    if key == "sigmoid":
        return "SIG"
    if key == "linear":
        return "LIN"
    if key in ("sine", "sin"):
        return "SIN"
    return key[:4].upper()


def _format_zoom_floor(min_pct: float, span: float) -> str:
    """
    Formats lower bound percentage according to active zoom depth.
    """
    if span >= 10.0:
        return f"{min_pct:.0f}"
    if span >= 1.0:
        return f"{min_pct:.1f}"
    return f"{min_pct:.2f}"
