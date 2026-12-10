"""
Workbench telemetry card, match chart, and footer rendering widgets.
"""

from typing import List, Optional, Sequence, Tuple

import pygame

import config
from studio.ui_layout import WorkbenchSessionView

_ZOOM_FACTOR: float = 0.85
_MIN_SPAN: float = 0.5
_MAX_SPAN: float = 100.0
_COLOR_FOCUS: Tuple[int, int, int] = (80, 200, 255)

DEFAULT_CHART_SPAN: float = max(
    _MIN_SPAN,
    min(_MAX_SPAN, 100.0 - float(config.STUDIO_CHART_MIN_PCT)),
)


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


def draw_info_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    session: WorkbenchSessionView,
    badge_rects: Sequence[pygame.Rect],
    title_font: pygame.font.Font,
    badge_font: pygame.font.Font,
    body_font: pygame.font.Font,
    badge_two_line: bool = False,
) -> None:
    """
    Renders topology header, interactive layer focus badges, and stats.
    """
    pygame.draw.rect(surface, config.COLOR_BG, rect)
    pygame.draw.rect(surface, config.COLOR_BORDER, rect, 1)

    arch = session.active_archetype
    in_mode = "FOURIER" if session.use_fourier else "RAW"
    has_bn = session.use_bottleneck and bool(arch.bottleneck_indices)
    bn_str = " [BN]" if has_bn else ""
    pause_str = " [PAUSED]" if session.paused else ""

    title_text = f"[{arch.key}] {arch.label} [{in_mode}]{bn_str}{pause_str}"
    title_surf = title_font.render(title_text, True, config.COLOR_HEADER)
    surface.blit(title_surf, (rect.x + 10, rect.y + 10))

    slots = session.layer_slots
    sel_idx = session.selected_slot_idx

    for idx, (slot, b_rect) in enumerate(zip(slots, badge_rects)):
        is_selected = idx == sel_idx
        act_tag = _format_act_short(slot.activation)
        txt_col = _COLOR_FOCUS if is_selected else (205, 205, 215)

        if is_selected:
            pygame.draw.rect(surface, (25, 30, 42), b_rect)
            pygame.draw.rect(surface, _COLOR_FOCUS, b_rect, 2)
        else:
            pygame.draw.rect(surface, (20, 20, 26), b_rect)
            pygame.draw.rect(surface, config.COLOR_BORDER, b_rect, 1)

        if badge_two_line:
            top_surf = badge_font.render(
                f"{slot.tag}:{act_tag}", True, txt_col
            )
            bot_surf = badge_font.render(f"{slot.width}N", True, txt_col)
            surface.blit(
                top_surf,
                top_surf.get_rect(center=(b_rect.centerx, b_rect.y + 10)),
            )
            surface.blit(
                bot_surf,
                bot_surf.get_rect(center=(b_rect.centerx, b_rect.y + 25)),
            )
        else:
            txt_surf = badge_font.render(
                f"{slot.tag}:{act_tag} {slot.width}N", True, txt_col
            )
            surface.blit(txt_surf, txt_surf.get_rect(center=b_rect.center))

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
    hint_rows: Tuple[str, str],
    media_font: pygame.font.Font,
    hint_font: pygame.font.Font,
    fps: Optional[float] = None,
) -> None:
    """
    Renders centered media label, two-row guide, and optional FPS readout.
    """
    media_surf = media_font.render(media_label, True, config.COLOR_LABEL)
    media_rect = media_surf.get_rect(center=(width // 2, height - 76))
    surface.blit(media_surf, media_rect)

    row1_surf = hint_font.render(hint_rows[0], True, (170, 170, 185))
    row1_rect = row1_surf.get_rect(center=(width // 2, height - 46))
    surface.blit(row1_surf, row1_rect)

    row2_surf = hint_font.render(hint_rows[1], True, (170, 170, 185))
    row2_rect = row2_surf.get_rect(center=(width // 2, height - 22))
    surface.blit(row2_surf, row2_rect)

    if fps is not None and fps > 0.0:
        fps_surf = hint_font.render(
            f"FPS: {int(round(fps))}", True, (140, 145, 160)
        )
        fps_rect = fps_surf.get_rect(bottomright=(width - 20, height - 14))
        surface.blit(fps_surf, fps_rect)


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
