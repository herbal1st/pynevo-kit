"""
Workbench 3-panel layout geometry, session protocol, and font fitting.
"""

from dataclasses import dataclass
from typing import List, Protocol, Tuple

import pygame

from studio.archetypes import LayerSlot, TopologyArchetype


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
    def use_bottleneck(self) -> bool:
        """
        Indicates whether bottleneck compression is enabled.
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


@dataclass(frozen=True, slots=True)
class WorkbenchFonts:
    """
    Pre-fitted monospace font set sized against worst-case UI strings.
    """

    title_font: pygame.font.Font
    badge_font: pygame.font.Font
    badge_two_line: bool
    body_font: pygame.font.Font
    chart_title_font: pygame.font.Font
    chart_body_font: pygame.font.Font
    media_font: pygame.font.Font
    hint_font: pygame.font.Font


def compute_layout(width: int, height: int) -> DemoLayout:
    """
    Computes 16:9-safe flush 3-column workbench bounds with 2-row footer.
    """
    pad = 20
    gap = 16
    card_h = 126
    card_gap = 12
    footer_h = 84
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


def fit_font_to_width(
    text: str,
    max_width: int,
    base_size: int,
    bold: bool = False,
    min_size: int = 8,
) -> pygame.font.Font:
    """
    Returns a monospace font scaled down if needed to fit max_width.
    """
    safe_w = max(16, max_width)
    for size in range(max(min_size, base_size), min_size - 1, -1):
        font = pygame.font.SysFont("monospace", size, bold=bold)
        if font.size(text)[0] <= safe_w:
            return font
    return pygame.font.SysFont("monospace", min_size, bold=bold)


def build_workbench_fonts(
    layout: DemoLayout,
    hint_rows: Tuple[str, str],
    neurons: int,
    win_w: int,
) -> WorkbenchFonts:
    """
    Fits uniform card and footer fonts once using worst-case sample labels.
    """
    card_inner_w = max(80, layout.info_rect.w - 20)
    title_sample = "[8] Dual-Lat Sandwich [FOURIER] [BN] [PAUSED]"
    title_font = fit_font_to_width(
        title_sample, card_inner_w, 17, bold=True
    )

    five_rects = compute_slot_rects(layout.info_rect, 5)
    badge_inner_w = max(20, five_rects[0].w - 6)
    badge_h = five_rects[0].h
    badge_font, badge_two_line = _fit_badge_font(
        badge_inner_w, badge_h, neurons
    )

    body_sample = "TOTAL: 999 NEURONS | 999,999 WEIGHTS"
    body_font = fit_font_to_width(body_sample, card_inner_w, 14, bold=False)

    chart_inner_w = max(80, layout.chart_rect.w - 20)
    chart_title_font, chart_body_font = _fit_chart_header_fonts(
        chart_inner_w
    )

    footer_w = max(120, win_w - 40)
    media_sample = (
        "GIF: Phenakistoscope.gif | FRAME 50/50 | "
        "t=0.999 | 0.0625x [FROZEN] | VIEW: 16.00x"
    )
    media_font = fit_font_to_width(media_sample, footer_w, 16, bold=True)
    widest_hint = max(hint_rows, key=len)
    hint_font = fit_font_to_width(widest_hint, footer_w, 14, bold=False)

    return WorkbenchFonts(
        title_font=title_font,
        badge_font=badge_font,
        badge_two_line=badge_two_line,
        body_font=body_font,
        chart_title_font=chart_title_font,
        chart_body_font=chart_body_font,
        media_font=media_font,
        hint_font=hint_font,
    )


def _fit_badge_font(
    badge_inner_w: int, badge_h: int, neurons: int
) -> Tuple[pygame.font.Font, bool]:
    """
    Fits single-line badge font or falls back to two-line stacked mode.
    """
    single_sample = f"S3:LEAK {max(1, neurons)}N"
    for size in range(12, 9, -1):
        font = pygame.font.SysFont("monospace", size, bold=True)
        if font.size(single_sample)[0] <= badge_inner_w:
            return font, False

    two_line_sample = "S3:LEAK"
    max_line_h = max(8, (badge_h - 4) // 2)
    for size in range(12, 6, -1):
        font = pygame.font.SysFont("monospace", size, bold=True)
        fits_w = font.size(two_line_sample)[0] <= badge_inner_w
        fits_h = font.get_height() <= max_line_h
        if fits_w and fits_h:
            return font, True

    return pygame.font.SysFont("monospace", 7, bold=True), True


def _fit_chart_header_fonts(
    chart_inner_w: int,
) -> Tuple[pygame.font.Font, pygame.font.Font]:
    """
    Fits chart title and body fonts so worst-case telemetry never overlaps.
    """
    for t_sz in range(17, 7, -1):
        b_sz = max(8, t_sz - 3)
        tf = pygame.font.SysFont("monospace", t_sz, bold=True)
        bf = pygame.font.SysFont("monospace", b_sz, bold=False)
        total_w = (
            tf.size("MATCH: 100.0%")[0]
            + bf.size("STEP: 100000")[0]
            + bf.size("ZOOM: [99.95-100]%")[0]
            + 16
        )
        if total_w <= chart_inner_w:
            return tf, bf

    return (
        pygame.font.SysFont("monospace", 8, bold=True),
        pygame.font.SysFont("monospace", 8, bold=False),
    )
