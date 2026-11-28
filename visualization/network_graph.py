"""
Network-agnostic activation graph facade for Pygame surfaces.
"""

from typing import Any, List, Optional, Protocol, Sequence, Tuple

import pygame

import config
from visualization.graph_layout import (
    GraphLayout,
    GraphLayoutEngine,
    GraphTheme,
)
from visualization.graph_renderer import GraphColumnRenderer


class SupportsActivations(Protocol):
    """
    Protocol for models capable of exporting layer activation lists.
    """

    def export_activations(self, sample_idx: int = 0) -> List[List[float]]:
        """
        Exports [inputs, hidden_1, ..., outputs] for a batch sample.
        """


class NetworkGraph:
    """
    Renders activation columns and heatmap overlays in a bounding rect.
    """

    def __init__(
        self,
        rect: Tuple[int, int, int, int] = config.GRAPH_RECT,
        theme: Optional[GraphTheme] = None,
        input_labels: Optional[Sequence[str]] = None,
        output_labels: Optional[Sequence[str]] = None,
        layer_headers: Optional[Sequence[str]] = None,
    ) -> None:
        """
        Initializes graph bounds, theme, labels, and layout/render engines.
        """
        self.x, self.y, self.w, self.h = rect
        self.theme: GraphTheme = theme or GraphTheme()
        self.input_labels: Optional[Tuple[str, ...]] = (
            tuple(input_labels) if input_labels is not None else None
        )
        self.output_labels: Optional[Tuple[str, ...]] = (
            tuple(output_labels) if output_labels is not None else None
        )
        self.layer_headers: Tuple[str, ...] = (
            tuple(layer_headers) if layer_headers is not None else ()
        )

        self.layout_engine: GraphLayoutEngine = GraphLayoutEngine()
        self.column_renderer: GraphColumnRenderer = GraphColumnRenderer()
        self._layout_key: Optional[Tuple[Any, ...]] = None
        self._layout: Optional[GraphLayout] = None

    def draw_network(
        self,
        surface: pygame.Surface,
        network: SupportsActivations,
        sample_idx: int = 0,
    ) -> None:
        """
        Extracts activations from a network instance and renders the graph.
        """
        activations = network.export_activations(sample_idx=sample_idx)
        self.draw_activations(surface, activations)

    def draw_activations(
        self,
        surface: pygame.Surface,
        activations: Sequence[Sequence[float]],
    ) -> None:
        """
        Renders background frame and activation heatmap columns.
        """
        rect = (self.x, self.y, self.w, self.h)
        pygame.draw.rect(surface, self.theme.color_bg, rect)
        pygame.draw.rect(surface, self.theme.color_border, rect, 1)

        if len(activations) < 2:
            return

        input_vals = activations[0]
        hidden_vals = activations[1:-1]
        output_vals = activations[-1]

        in_labels = self._resolve_labels(
            self.input_labels, len(input_vals), "IN"
        )
        out_labels = self._resolve_labels(
            self.output_labels, len(output_vals), "OUT"
        )
        hidden_counts = tuple(len(layer) for layer in hidden_vals)

        layout = self._get_layout(
            len(input_vals),
            hidden_counts,
            len(output_vals),
            in_labels,
            out_labels,
        )

        self.column_renderer.draw_labels(surface, layout)
        self.column_renderer.draw_headers(surface, layout)

        columns: List[Sequence[float]] = [input_vals]
        if self.theme.show_hidden_layers:
            columns.extend(hidden_vals)
        columns.append(output_vals)

        curr_x = layout.node_start_x
        for col_idx, col_vals in enumerate(columns):
            col_w = layout.node_widths[col_idx]
            self.column_renderer.draw_activation_column(
                surface,
                col_vals,
                curr_x,
                col_w,
                layout.grid_y,
                layout.content_height,
                layout.spacing,
                self.theme,
            )
            curr_x += col_w + layout.spacing

    def _resolve_labels(
        self,
        custom_labels: Optional[Tuple[str, ...]],
        count: int,
        prefix: str,
    ) -> Tuple[str, ...]:
        """
        Returns custom labels if provided, or generates indexed defaults.
        """
        if custom_labels is not None and len(custom_labels) == count:
            return custom_labels
        return tuple(f"{prefix}-{idx}" for idx in range(max(1, count)))

    def _get_layout(
        self,
        input_count: int,
        hidden_counts: Tuple[int, ...],
        output_count: int,
        input_labels: Tuple[str, ...],
        output_labels: Tuple[str, ...],
    ) -> GraphLayout:
        """
        Retrieves cached layout or builds a new one when shape changes.
        """
        layout_key = (
            self.x,
            self.y,
            self.w,
            self.h,
            self.theme,
            input_count,
            hidden_counts,
            output_count,
            input_labels,
            output_labels,
            self.layer_headers,
        )
        if self._layout is not None and self._layout_key == layout_key:
            return self._layout

        layout = self.layout_engine.build_layout(
            (self.x, self.y, self.w, self.h),
            input_count,
            hidden_counts,
            output_count,
            input_labels,
            output_labels,
            self.layer_headers,
            self.theme,
        )
        self._layout_key = layout_key
        self._layout = layout
        return layout
