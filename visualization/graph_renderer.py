"""
Pygame activation node column, color mapping, and label renderer.
"""

from typing import Sequence, Tuple

import pygame

from visualization.graph_layout import GraphLayout, GraphTheme


def _interpolate_rgb(
    color_a: Tuple[int, int, int],
    color_b: Tuple[int, int, int],
    ratio: float,
) -> Tuple[int, int, int]:
    """
    Linearly interpolates between two RGB tuples by ratio in [0.0, 1.0].
    """
    t = max(0.0, min(1.0, ratio))
    return (
        int(color_a[0] + t * (color_b[0] - color_a[0])),
        int(color_a[1] + t * (color_b[1] - color_a[1])),
        int(color_a[2] + t * (color_b[2] - color_a[2])),
    )


def resolve_node_color(
    value: float, theme: GraphTheme
) -> Tuple[int, int, int]:
    """
    Maps signed activation values across negative, neutral, & active RGB.
    """
    if value < 0.0:
        return _interpolate_rgb(
            theme.color_node_inactive, theme.color_node_neg, -value
        )
    return _interpolate_rgb(
        theme.color_node_inactive, theme.color_node_active, value
    )


class GraphColumnRenderer:
    """
    Renders rectangular activation nodes, headers, and text label surfaces.
    """

    def draw_labels(
        self, surface: pygame.Surface, layout: GraphLayout
    ) -> None:
        """
        Draws input and output text labels beside outer node columns.
        """
        if layout.left_label_surfaces:
            in_cnt = len(layout.left_label_surfaces)
            in_step = layout.content_height / float(in_cnt)
            for idx, surf in enumerate(layout.left_label_surfaces):
                cy = int(
                    round(layout.grid_y + (idx * in_step) + (in_step / 2.0))
                )
                rect = surf.get_rect(midright=(layout.left_label_right, cy))
                surface.blit(surf, rect)

        if layout.right_label_surfaces:
            out_cnt = len(layout.right_label_surfaces)
            out_step = layout.content_height / float(out_cnt)
            for idx, surf in enumerate(layout.right_label_surfaces):
                cy = int(
                    round(layout.grid_y + (idx * out_step) + (out_step / 2.0))
                )
                rect = surf.get_rect(midleft=(layout.right_label_left, cy))
                surface.blit(surf, rect)

    def draw_headers(
        self, surface: pygame.Surface, layout: GraphLayout
    ) -> None:
        """
        Draws header text surfaces centered above each activation column.
        """
        if not layout.header_surfaces:
            return

        curr_x = layout.node_start_x
        center_y = layout.header_y + (layout.header_height // 2)

        for col_idx, surf in enumerate(layout.header_surfaces):
            col_w = layout.node_widths[col_idx]
            center_x = int(round(curr_x + (col_w / 2.0)))
            rect = surf.get_rect(center=(center_x, center_y))
            surface.blit(surf, rect)
            curr_x += col_w + layout.spacing

    def draw_activation_column(
        self,
        surface: pygame.Surface,
        values: Sequence[float],
        x: float,
        width: float,
        grid_y: int,
        content_height: int,
        spacing: int,
        theme: GraphTheme,
    ) -> None:
        """
        Renders a vertical column of activation heatmap rectangles.
        """
        node_cnt = max(1, len(values))
        row_step = content_height / float(node_cnt)
        row_gap = self._get_row_gap(row_step, spacing, theme.row_gap_ratio)
        node_h = max(1, int(round(row_step)) - row_gap)
        node_w = max(1, int(round(width)))
        center_x = int(round(x + (width / 2.0)))

        for node_idx, val in enumerate(values):
            center_y = int(
                round(grid_y + (node_idx * row_step) + (row_step / 2.0))
            )
            node_color = resolve_node_color(float(val), theme)

            node_rect = pygame.Rect(0, 0, node_w, node_h)
            node_rect.center = (center_x, center_y)

            pygame.draw.rect(surface, node_color, node_rect)
            pygame.draw.rect(surface, theme.color_border, node_rect, 1)

    def _get_row_gap(
        self, row_spacing: float, spacing: int, row_gap_ratio: float
    ) -> int:
        """
        Derives proportional vertical row gap bounded by layout spacing.
        """
        prop_gap = int(round(row_spacing * row_gap_ratio))
        return max(1, min(spacing, prop_gap))
