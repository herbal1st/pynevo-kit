"""
Interactive 3-panel Coordinate-Based Neural Image Approximation harness.
"""

import os
from dataclasses import dataclass
from typing import Sequence, Tuple

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import numpy as np
import pygame

import config
from image_approx.core import ImageApproxSession
from visualization.network_graph import NetworkGraph

_PRESET_KEYS = {
    pygame.K_1: 0,
    pygame.K_2: 1,
    pygame.K_3: 2,
    pygame.K_4: 3,
    pygame.K_5: 4,
    pygame.K_6: 5,
    pygame.K_7: 6,
    pygame.K_8: 7,
}
_ZOOM_FACTOR: float = 0.85
_MIN_SPAN: float = 0.5
_MAX_SPAN: float = 100.0
_DEFAULT_SPAN: float = max(
    _MIN_SPAN, min(_MAX_SPAN, 100.0 - float(config.IMAGE_CHART_MIN_PCT))
)


@dataclass(frozen=True, slots=True)
class DemoLayout:
    """
    Stores computed bounding rectangles for the 3-panel demo screen.
    """

    left_rect: pygame.Rect
    right_rect: pygame.Rect
    info_rect: pygame.Rect
    chart_rect: pygame.Rect
    graph_rect: pygame.Rect


def _compute_layout(width: int, height: int) -> DemoLayout:
    """
    Computes flush top-to-bottom left/right panels and center graph.
    """
    pad = 20
    gap = 16
    card_h = 74
    card_gap = 10
    footer_h = 26

    avail_h = height - (2 * pad) - footer_h
    img_side = max(120, avail_h - card_h - card_gap)
    img_y = pad + card_h + card_gap

    right_x = width - pad - img_side
    info_rect = pygame.Rect(pad, pad, img_side, card_h)
    left_rect = pygame.Rect(pad, img_y, img_side, img_side)
    chart_rect = pygame.Rect(right_x, pad, img_side, card_h)
    right_rect = pygame.Rect(right_x, img_y, img_side, img_side)

    center_x = left_rect.right + gap
    center_w = max(120, right_rect.left - gap - center_x)
    graph_rect = pygame.Rect(center_x, pad, center_w, avail_h)

    return DemoLayout(
        left_rect=left_rect,
        right_rect=right_rect,
        info_rect=info_rect,
        chart_rect=chart_rect,
        graph_rect=graph_rect,
    )


def _resolve_probe_pixel(
    mouse_pos: Tuple[int, int], layout: DemoLayout, grid_size: int
) -> Tuple[int, int]:
    """
    Maps hovered image coordinates to grid pixels, defaulting to (0, 0).
    """
    mx, my = mouse_pos
    for rect in (layout.left_rect, layout.right_rect):
        if rect.collidepoint(mx, my):
            px = int(((mx - rect.x) / float(rect.w)) * grid_size)
            py = int(((my - rect.y) / float(rect.h)) * grid_size)
            return (
                max(0, min(grid_size - 1, px)),
                max(0, min(grid_size - 1, py)),
            )
    return 0, 0


def _build_chart_backdrop(rect: pygame.Rect) -> pygame.Surface:
    """
    Pre-renders chart background, faint alpha guides, and border once.
    """
    surf = pygame.Surface((rect.w, rect.h))
    surf.fill(config.COLOR_BG)

    guide_layer = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
    pad_x = 8
    top_y = 22
    bot_y = rect.h - 6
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
    pygame.draw.rect(
        surf, config.COLOR_BORDER, (0, 0, rect.w, rect.h), 1
    )
    return surf


def _draw_crosshair(
    surface: pygame.Surface,
    rect: pygame.Rect,
    px: int,
    py: int,
    grid_size: int,
) -> None:
    """
    Draws a crisp reticle on an image panel at pixel coordinate (px, py).
    """
    cx = rect.x + int(((px + 0.5) / float(grid_size)) * rect.w)
    cy = rect.y + int(((py + 0.5) / float(grid_size)) * rect.h)
    arm = 6

    pygame.draw.circle(surface, (0, 0, 0), (cx, cy), 5, 2)
    pygame.draw.circle(surface, config.COLOR_LABEL, (cx, cy), 4, 1)
    pygame.draw.line(
        surface, config.COLOR_LABEL, (cx - arm, cy), (cx + arm, cy), 1
    )
    pygame.draw.line(
        surface, config.COLOR_LABEL, (cx, cy - arm), (cx, cy + arm), 1
    )


def _draw_info_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    session: ImageApproxSession,
    title_font: pygame.font.Font,
    body_font: pygame.font.Font,
) -> None:
    """
    Renders active preset title, step count, match %, and image name.
    """
    pygame.draw.rect(surface, config.COLOR_BG, rect)
    pygame.draw.rect(surface, config.COLOR_BORDER, rect, 1)

    preset = session.active_preset
    pause_tag = "  [PAUSED]" if session.paused else ""

    title_surf = title_font.render(
        f"[{preset.key}] {preset.label}", True, config.COLOR_HEADER
    )
    stats_surf = body_font.render(
        f"STEP: {session.step_count}  "
        f"MATCH: {session.match_percent:.1f}%{pause_tag}",
        True,
        (230, 230, 235),
    )
    img_surf = body_font.render(
        f"IMAGE: {session.active_image_name}", True, config.COLOR_LABEL
    )

    surface.blit(title_surf, (rect.x + 10, rect.y + 8))
    surface.blit(stats_surf, (rect.x + 10, rect.y + 30))
    surface.blit(img_surf, (rect.x + 10, rect.y + 50))


def _format_zoom_floor(min_pct: float, span: float) -> str:
    """
    Formats the lower bound percentage according to active zoom depth.
    """
    if span >= 10.0:
        return f"{min_pct:.0f}"
    if span >= 1.0:
        return f"{min_pct:.1f}"
    return f"{min_pct:.2f}"


def _draw_match_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    backdrop: pygame.Surface,
    history: Sequence[float],
    span: float,
    title_font: pygame.font.Font,
    body_font: pygame.font.Font,
) -> None:
    """
    Renders a trailing 1:1 pixel match curve anchored at 100%.
    """
    surface.blit(backdrop, rect.topleft)

    min_pct = 100.0 - span
    floor_str = _format_zoom_floor(min_pct, span)
    lbl_surf = title_font.render(
        f"MATCH [{floor_str}-100]%", True, config.COLOR_HEADER
    )
    surface.blit(lbl_surf, (rect.x + 8, rect.y + 4))

    curr_val = history[-1] if history else 0.0
    val_surf = body_font.render(
        f"{curr_val:5.1f}%", True, config.COLOR_LABEL
    )
    val_rect = val_surf.get_rect(topright=(rect.right - 8, rect.y + 5))
    surface.blit(val_surf, val_rect)

    if len(history) < 2:
        return

    pad_x = 8
    left_x = rect.x + pad_x
    inner_w = max(2, rect.w - (2 * pad_x))
    top_y = rect.y + 22
    bot_y = rect.bottom - 6
    span_h = max(1, bot_y - top_y)

    visible_history = history[-inner_w:]
    points = []
    for i, val in enumerate(visible_history):
        pt_x = left_x + i
        val_ratio = (val - min_pct) / span
        pt_y = int(round(bot_y - (val_ratio * span_h)))
        points.append((pt_x, pt_y))

    clip_area = pygame.Rect(rect.x + 1, top_y, rect.w - 2, span_h + 4)
    surface.set_clip(clip_area)
    pygame.draw.lines(surface, config.COLOR_NODE_ACTIVE, False, points, 2)
    surface.set_clip(None)


def _draw_footer(
    surface: pygame.Surface,
    width: int,
    height: int,
    body_font: pygame.font.Font,
) -> None:
    """
    Renders compact keyboard shortcut bar along the bottom edge.
    """
    hint = (
        "[1-8] Network  [Left/Right] Image  [Scroll/Up/Dn] Chart Zoom  "
        "[R] Reset  [Space] Pause  [Esc] Quit"
    )
    hint_surf = body_font.render(hint, True, (170, 170, 185))
    hint_rect = hint_surf.get_rect(center=(width // 2, height - 16))
    surface.blit(hint_surf, hint_rect)


def _step_zoom(span: float, steps: int) -> float:
    """
    Applies logarithmic zoom steps while clamping to [_MIN_SPAN, _MAX_SPAN].
    """
    if steps > 0:
        return max(_MIN_SPAN, span * (_ZOOM_FACTOR**steps))
    if steps < 0:
        return min(_MAX_SPAN, span / (_ZOOM_FACTOR ** (-steps)))
    return span


def _handle_events(
    session: ImageApproxSession, chart_span: float
) -> Tuple[bool, bool, float]:
    """
    Processes input events, returning (running, image_dirty, chart_span).
    """
    image_dirty = False
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return False, image_dirty, chart_span
        if event.type == pygame.MOUSEWHEEL:
            chart_span = _step_zoom(chart_span, event.y)
            continue
        if event.type != pygame.KEYDOWN:
            continue

        if event.key == pygame.K_ESCAPE:
            return False, image_dirty, chart_span
        if event.key in _PRESET_KEYS:
            session.select_preset(_PRESET_KEYS[event.key])
            chart_span = _DEFAULT_SPAN
        elif event.key == pygame.K_r:
            session.reset_training()
            chart_span = _DEFAULT_SPAN
        elif event.key == pygame.K_SPACE:
            session.paused = not session.paused
        elif event.key == pygame.K_LEFT:
            session.select_image(-1)
            image_dirty = True
            chart_span = _DEFAULT_SPAN
        elif event.key == pygame.K_RIGHT:
            session.select_image(1)
            image_dirty = True
            chart_span = _DEFAULT_SPAN
        elif event.key == pygame.K_UP:
            chart_span = _step_zoom(chart_span, 1)
        elif event.key == pygame.K_DOWN:
            chart_span = _step_zoom(chart_span, -1)

    return True, image_dirty, chart_span


def main() -> None:
    """
    Runs the interactive 3-panel image approximation demo loop.
    """
    pygame.init()
    win_w, win_h = config.DEMO_WIDTH, config.DEMO_HEIGHT
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption(
        "Neural Network - Coordinate Image Approximation"
    )
    clock = pygame.time.Clock()

    layout = _compute_layout(win_w, win_h)
    session = ImageApproxSession()
    grid_sz = session.grid_size
    side = layout.left_rect.w
    chart_span: float = _DEFAULT_SPAN

    graph = NetworkGraph(
        rect=(
            layout.graph_rect.x,
            layout.graph_rect.y,
            layout.graph_rect.w,
            layout.graph_rect.h,
        ),
        input_labels=session.input_labels,
        output_labels=("R", "G", "B"),
        layer_headers=session.layer_headers,
    )

    title_font = pygame.font.SysFont("monospace", 15, bold=True)
    body_font = pygame.font.SysFont("monospace", 13, bold=False)

    chart_backdrop = _build_chart_backdrop(layout.chart_rect)
    target_small = pygame.Surface((grid_sz, grid_sz))
    pred_small = pygame.Surface((grid_sz, grid_sz))
    target_scaled = pygame.Surface((side, side))
    pred_scaled = pygame.Surface((side, side))

    pygame.surfarray.blit_array(target_small, session.target_grid)
    pygame.transform.scale(target_small, (side, side), target_scaled)

    running = True
    while running:
        running, img_dirty, chart_span = _handle_events(session, chart_span)
        if img_dirty:
            pygame.surfarray.blit_array(target_small, session.target_grid)
            pygame.transform.scale(target_small, (side, side), target_scaled)

        session.step_batch()

        pred_grid = session.render_prediction_grid()
        pygame.surfarray.blit_array(pred_small, pred_grid)
        pygame.transform.scale(pred_small, (side, side), pred_scaled)

        px, py = _resolve_probe_pixel(
            pygame.mouse.get_pos(), layout, grid_sz
        )
        activations = session.inspect_pixel(px, py)
        graph.input_labels = session.input_labels
        graph.layer_headers = session.layer_headers

        screen.fill(config.COLOR_BG)
        screen.blit(target_scaled, layout.left_rect.topleft)
        screen.blit(pred_scaled, layout.right_rect.topleft)
        pygame.draw.rect(screen, config.COLOR_BORDER, layout.left_rect, 1)
        pygame.draw.rect(screen, config.COLOR_BORDER, layout.right_rect, 1)

        _draw_crosshair(screen, layout.left_rect, px, py, grid_sz)
        _draw_crosshair(screen, layout.right_rect, px, py, grid_sz)

        _draw_info_card(
            screen, layout.info_rect, session, title_font, body_font
        )
        _draw_match_chart(
            screen,
            layout.chart_rect,
            chart_backdrop,
            session.match_history,
            chart_span,
            title_font,
            body_font,
        )
        graph.draw_activations(screen, activations)
        _draw_footer(screen, win_w, win_h, body_font)

        pygame.display.flip()
        clock.tick(config.FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
