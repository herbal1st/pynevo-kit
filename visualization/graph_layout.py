"""
Geometry, font fitting, and theme layout engine for activation graphs.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import pygame

import config


@dataclass(frozen=True, slots=True)
class GraphTheme:
    """
    Immutable theme and toggle configuration for NetworkGraph.
    """

    spacing: int = config.GRAPH_SPACING
    text_scale: float = config.GRAPH_TEXT_SCALE
    max_label_font_size: int = config.GRAPH_MAX_LABEL_FONT_SIZE
    row_gap_ratio: float = config.GRAPH_ROW_GAP_RATIO
    show_hidden_layers: bool = config.GRAPH_SHOW_HIDDEN_LAYERS
    show_labels: bool = config.GRAPH_SHOW_LABELS
    show_headers: bool = config.GRAPH_SHOW_HEADERS
    color_bg: Tuple[int, int, int] = config.COLOR_BG
    color_border: Tuple[int, int, int] = config.COLOR_BORDER
    color_header: Tuple[int, int, int] = config.COLOR_HEADER
    color_label: Tuple[int, int, int] = config.COLOR_LABEL
    color_node_neg: Tuple[int, int, int] = config.COLOR_NODE_NEG
    color_node_inactive: Tuple[int, int, int] = config.COLOR_NODE_INACTIVE
    color_node_active: Tuple[int, int, int] = config.COLOR_NODE_ACTIVE


@dataclass(frozen=True, slots=True)
class GraphLayout:
    """
    Stores calculated geometry metrics and pre-rendered text surfaces.
    """

    spacing: int
    header_y: int
    header_height: int
    grid_y: int
    content_height: int
    node_start_x: float
    left_label_right: int
    right_label_left: int
    node_headers: Tuple[str, ...]
    node_widths: Tuple[float, ...]
    left_label_surfaces: Tuple[pygame.Surface, ...]
    right_label_surfaces: Tuple[pygame.Surface, ...]
    header_surfaces: Tuple[pygame.Surface, ...]


class GraphLayoutEngine:
    """
    Calculates dynamic layout bounds and fits scaled text font sizes.
    """

    _HEADER_UNIT_COUNT: float = 2.0
    _MIN_FONT_SIZE: int = 1

    def __init__(self, font_name: str = "monospace") -> None:
        """
        Initializes internal font and rendered text surface caches.
        """
        self.font_name: str = font_name
        self._font_cache: Dict[int, pygame.font.Font] = {}
        self._surface_cache: Dict[
            Tuple[str, int, bool, Tuple[int, int, int]],
            pygame.Surface,
        ] = {}

    def build_layout(
        self,
        rect: Tuple[int, int, int, int],
        input_count: int,
        hidden_counts: Sequence[int],
        output_count: int,
        input_labels: Sequence[str],
        output_labels: Sequence[str],
        layer_headers: Sequence[str],
        theme: GraphTheme,
    ) -> GraphLayout:
        """
        Calculates spatial geometry metrics and caches text surfaces.
        """
        rx, ry, rw, rh = rect
        spacing = max(1, theme.spacing)
        active_hidden = hidden_counts if theme.show_hidden_layers else ()

        node_headers = self._resolve_headers(
            layer_headers, len(active_hidden), theme.show_hidden_layers
        )

        available_h = max(1, rh - (2 * spacing))
        header_y = ry + spacing
        header_h = self._compute_header_height(
            available_h, input_count, active_hidden, theme.show_headers
        )
        grid_y = header_y + header_h
        content_h = max(1, (ry + rh - spacing) - grid_y)

        in_surfs, out_surfs = self._build_label_surfaces(
            input_count,
            output_count,
            content_h,
            input_labels,
            output_labels,
            theme,
        )

        left_w = max((s.get_width() for s in in_surfs), default=0)
        right_w = max((s.get_width() for s in out_surfs), default=0)

        node_widths, node_start_x, left_right_x, right_left_x = (
            self._compute_column_geometry(
                rx, rw, spacing, left_w, right_w, len(node_headers), theme
            )
        )

        hdr_surfs = self._build_header_surfaces(
            node_headers, node_widths, header_h, theme
        )

        return GraphLayout(
            spacing=spacing,
            header_y=header_y,
            header_height=header_h,
            grid_y=grid_y,
            content_height=content_h,
            node_start_x=node_start_x,
            left_label_right=left_right_x,
            right_label_left=right_left_x,
            node_headers=node_headers,
            node_widths=node_widths,
            left_label_surfaces=in_surfs,
            right_label_surfaces=out_surfs,
            header_surfaces=hdr_surfs,
        )

    def _resolve_headers(
        self,
        layer_headers: Sequence[str],
        hidden_count: int,
        show_hidden: bool,
    ) -> Tuple[str, ...]:
        """
        Builds column header tuple honoring hidden-layer visibility.
        """
        expected = 2 + hidden_count
        if len(layer_headers) == expected:
            return tuple(layer_headers)
        if not show_hidden and len(layer_headers) >= 2:
            return (layer_headers[0], layer_headers[-1])

        headers: List[str] = ["INP"]
        headers.extend(f"H-{idx + 1}" for idx in range(hidden_count))
        headers.append("OUT")
        return tuple(headers)

    def _compute_header_height(
        self,
        available_h: int,
        input_count: int,
        hidden_counts: Sequence[int],
        show_headers: bool,
    ) -> int:
        """
        Computes proportional header height, returning 0 if headers disabled.
        """
        if not show_headers:
            return 0

        counts = [max(1, input_count), *(max(1, c) for c in hidden_counts)]
        least_nodes = max(1, min(counts))
        unit_h = available_h / float(least_nodes + self._HEADER_UNIT_COUNT)
        raw_h = max(1, int(round(unit_h * self._HEADER_UNIT_COUNT)))
        max_h = max(16, int(round(available_h * 0.10)))
        return min(raw_h, max_h)

    def _build_label_surfaces(
        self,
        input_count: int,
        output_count: int,
        content_h: int,
        input_labels: Sequence[str],
        output_labels: Sequence[str],
        theme: GraphTheme,
    ) -> Tuple[Tuple[pygame.Surface, ...], Tuple[pygame.Surface, ...]]:
        """
        Pre-renders fitted input and output label text surfaces.
        """
        if not theme.show_labels:
            return (), ()

        in_step = content_h / float(max(1, input_count))
        out_step = content_h / float(max(1, output_count))
        max_label_h = max(1, int(min(in_step, out_step)))

        all_labels = [*input_labels, *output_labels]
        fitted_sz = self._fit_font_size(
            all_labels, max_label_h, bold=False, text_scale=theme.text_scale
        )
        font_sz = min(max(1, theme.max_label_font_size), fitted_sz)

        in_surfs = tuple(
            self._get_text_surface(txt, font_sz, theme.color_label, False)
            for txt in input_labels
        )
        out_surfs = tuple(
            self._get_text_surface(txt, font_sz, theme.color_label, False)
            for txt in output_labels
        )
        return in_surfs, out_surfs

    def _compute_column_geometry(
        self,
        rx: int,
        rw: int,
        spacing: int,
        left_w: int,
        right_w: int,
        num_cols: int,
        theme: GraphTheme,
    ) -> Tuple[Tuple[float, ...], float, int, int]:
        """
        Computes column widths and horizontal anchor coordinates.
        """
        left_pad = spacing + left_w if theme.show_labels else 0
        right_pad = spacing + right_w if theme.show_labels else 0
        col_gaps = (num_cols + 1) * spacing

        node_area_w = max(1.0, float(rw - left_pad - right_pad - col_gaps))
        act_units = float(max(1, num_cols - 1)) + 0.5
        unit_w = node_area_w / act_units

        node_widths = tuple(
            unit_w * (0.5 if idx == num_cols - 1 else 1.0)
            for idx in range(num_cols)
        )

        left_right_x = rx + spacing + left_w
        node_start_x = float(rx + left_pad + spacing)
        right_left_x = int(
            round(node_start_x + sum(node_widths) + (num_cols * spacing))
        )
        return node_widths, node_start_x, left_right_x, right_left_x

    def _build_header_surfaces(
        self,
        node_headers: Tuple[str, ...],
        node_widths: Tuple[float, ...],
        header_h: int,
        theme: GraphTheme,
    ) -> Tuple[pygame.Surface, ...]:
        """
        Pre-renders centered column header surfaces.
        """
        if not theme.show_headers or header_h <= 0:
            return ()

        hdr_sz = self._fit_header_font_size(
            node_headers, node_widths, header_h, theme.text_scale
        )
        return tuple(
            self._get_text_surface(txt, hdr_sz, theme.color_header, True)
            for txt in node_headers
        )

    def _get_font(self, size: int, bold: bool) -> pygame.font.Font:
        """
        Retrieves or creates a cached Pygame SysFont instance.
        """
        key = size if bold else -size
        if key not in self._font_cache:
            self._font_cache[key] = pygame.font.SysFont(
                self.font_name, size, bold=bold
            )
        return self._font_cache[key]

    def _fit_font_size(
        self,
        texts: Sequence[str],
        max_height: int,
        bold: bool,
        text_scale: float,
    ) -> int:
        """
        Finds the largest font size fitting maximum line height bounds.
        """
        if not texts:
            return self._MIN_FONT_SIZE

        safe_h = self._get_scaled_fit_height(max_height, text_scale)
        largest = max(self._MIN_FONT_SIZE, safe_h * 2)

        for sz in range(largest, self._MIN_FONT_SIZE - 1, -1):
            font = self._get_font(sz, bold=bold)
            if font.get_height() <= safe_h:
                return sz

        return self._MIN_FONT_SIZE

    def _fit_header_font_size(
        self,
        headers: Sequence[str],
        column_widths: Sequence[float],
        max_height: int,
        text_scale: float,
    ) -> int:
        """
        Fits header font sizes to height and column width constraints.
        """
        if not headers:
            return self._MIN_FONT_SIZE

        safe_h = self._get_scaled_fit_height(max_height, text_scale)
        largest = max(self._MIN_FONT_SIZE, safe_h * 2)

        for sz in range(largest, self._MIN_FONT_SIZE - 1, -1):
            font = self._get_font(sz, bold=True)
            if font.get_height() > safe_h:
                continue

            fits_w = all(
                font.size(hdr)[0] <= max(1, int(round(w)))
                for hdr, w in zip(headers, column_widths)
            )
            if fits_w:
                return sz

        return self._MIN_FONT_SIZE

    def _get_scaled_fit_height(
        self, max_height: int, text_scale: float
    ) -> int:
        """
        Applies configured text scale factor to max height constraint.
        """
        scale = max(1.0, float(text_scale))
        safe_h = max(1, int(max_height))
        return max(safe_h, int(round(safe_h * scale)))

    def _get_text_surface(
        self,
        text: str,
        size: int,
        color: Tuple[int, int, int],
        bold: bool,
    ) -> pygame.Surface:
        """
        Retrieves cached rendered text surface or generates a new one.
        """
        cache_key = (text, size, bold, color)
        if cache_key not in self._surface_cache:
            font = self._get_font(size, bold=bold)
            self._surface_cache[cache_key] = font.render(text, True, color)
        return self._surface_cache[cache_key]
