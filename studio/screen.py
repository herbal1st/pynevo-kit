"""
Interactive 3-panel coordinate image approximation screen controller.
"""

from typing import Dict, Optional, Sequence, Tuple

import pygame

import config
from studio.core import ImageApproxSession
from studio.workbench_ui import (
    DEFAULT_CHART_SPAN,
    DemoLayout,
    build_chart_backdrop,
    compute_layout,
    compute_slot_rects,
    draw_crosshair,
    draw_footer,
    draw_info_card,
    draw_match_chart,
    resolve_probe_pixel,
    step_zoom,
)
from visualization.network_graph import NetworkGraph

_ARCH_KEYS: Dict[int, int] = {
    pygame.K_1: 0,
    pygame.K_2: 1,
    pygame.K_3: 2,
    pygame.K_4: 3,
    pygame.K_5: 4,
    pygame.K_6: 5,
    pygame.K_7: 6,
    pygame.K_8: 7,
    pygame.K_9: 8,
    pygame.K_0: 9,
}

_IMAGE_HINT: str = (
    "[1-0] Architecture  [Tab] Fourier Mode  [Left/Right] Select Layer  "
    "[Up/Down] Toggle Activation  [I / Shift+I] Image  "
    "[Z / Shift+Z / Scroll] Zoom  [R] Reset  [Space] Pause"
)


class ImageApproxScreen:
    """
    Manages events, training updates, and 3-panel rendering for image mode.
    """

    def __init__(self, screen_size: Tuple[int, int]) -> None:
        """
        Initializes session state, layout geometry, surfaces, and graph.
        """
        self.win_w, self.win_h = screen_size
        self.layout: DemoLayout = compute_layout(self.win_w, self.win_h)
        self.session: ImageApproxSession = ImageApproxSession()

        self.grid_size: int = self.session.grid_size
        self.panel_side: int = self.layout.left_rect.w
        self.chart_span: float = DEFAULT_CHART_SPAN
        self._pred_dirty: bool = True

        g_rect = self.layout.graph_rect
        self.graph: NetworkGraph = NetworkGraph(
            rect=(g_rect.x, g_rect.y, g_rect.w, g_rect.h),
            input_labels=self.session.input_labels,
            output_labels=("R", "G", "B"),
            layer_headers=self.session.layer_headers,
        )

        self.title_font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 14, bold=True
        )
        self.badge_font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 10, bold=True
        )
        self.body_font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 12, bold=False
        )

        self.chart_backdrop: pygame.Surface = build_chart_backdrop(
            self.layout.chart_rect
        )
        self._target_small: pygame.Surface = pygame.Surface(
            (self.grid_size, self.grid_size)
        )
        self._pred_small: pygame.Surface = pygame.Surface(
            (self.grid_size, self.grid_size)
        )
        self._target_scaled: pygame.Surface = pygame.Surface(
            (self.panel_side, self.panel_side)
        )
        self._pred_scaled: pygame.Surface = pygame.Surface(
            (self.panel_side, self.panel_side)
        )

        self._refresh_target_surface()
        self._refresh_prediction_surface()

    def handle_event(self, event: pygame.event.Event) -> Optional[str]:
        """
        Processes one Pygame event, returning 'quit' or 'back' on exit.
        """
        if event.type == pygame.QUIT:
            return "quit"

        if event.type == pygame.MOUSEWHEEL:
            self.chart_span = step_zoom(self.chart_span, event.y)
            return None

        if event.type == pygame.MOUSEBUTTONDOWN:
            slot_rects = compute_slot_rects(
                self.layout.info_rect, len(self.session.layer_slots)
            )
            self._handle_mouse_down(event, slot_rects)
            return None

        if event.type == pygame.KEYDOWN:
            return self._handle_key_down(event)

        return None

    def update(self, dt: float = 0.0) -> None:
        """
        Advances training step and updates scaled prediction surface.
        """
        _ = dt
        self.session.step_batch()
        if not self.session.paused or self._pred_dirty:
            self._refresh_prediction_surface()
            self._pred_dirty = False

    def draw(self, surface: pygame.Surface) -> None:
        """
        Renders target panel, neural approximation, graph, and telemetry.
        """
        slot_rects = compute_slot_rects(
            self.layout.info_rect, len(self.session.layer_slots)
        )
        px, py = resolve_probe_pixel(
            pygame.mouse.get_pos(), self.layout, self.grid_size
        )
        activations = self.session.inspect_pixel(px, py)

        self.graph.input_labels = self.session.input_labels
        self.graph.layer_headers = self.session.layer_headers

        surface.fill(config.COLOR_BG)
        surface.blit(self._target_scaled, self.layout.left_rect.topleft)
        surface.blit(self._pred_scaled, self.layout.right_rect.topleft)
        pygame.draw.rect(
            surface, config.COLOR_BORDER, self.layout.left_rect, 1
        )
        pygame.draw.rect(
            surface, config.COLOR_BORDER, self.layout.right_rect, 1
        )

        draw_crosshair(
            surface, self.layout.left_rect, px, py, self.grid_size
        )
        draw_crosshair(
            surface, self.layout.right_rect, px, py, self.grid_size
        )

        draw_info_card(
            surface,
            self.layout.info_rect,
            self.session,
            slot_rects,
            self.title_font,
            self.badge_font,
            self.body_font,
        )
        draw_match_chart(
            surface,
            self.layout.chart_rect,
            self.chart_backdrop,
            self.session.match_history,
            self.session.smoothed_match_percent,
            self.session.step_count,
            self.chart_span,
            self.title_font,
            self.body_font,
        )
        self.graph.draw_activations(surface, activations)
        draw_footer(
            surface,
            self.win_w,
            self.win_h,
            f"IMAGE: {self.session.active_image_name}",
            _IMAGE_HINT,
            self.body_font,
        )

    def _handle_mouse_down(
        self,
        event: pygame.event.Event,
        slot_rects: Sequence[pygame.Rect],
    ) -> None:
        """
        Handles mouse clicks on layer badges and either image panel.
        """
        if event.button not in (1, 3):
            return

        delta = -1 if event.button == 3 else 1
        for idx, b_rect in enumerate(slot_rects):
            if b_rect.collidepoint(event.pos):
                self.session.selected_slot_idx = idx
                self.session.cycle_layer_activation(idx, delta)
                self._pred_dirty = True
                return

        clicked_left = self.layout.left_rect.collidepoint(event.pos)
        clicked_right = self.layout.right_rect.collidepoint(event.pos)
        if clicked_left or clicked_right:
            self.session.select_image(delta)
            self.chart_span = DEFAULT_CHART_SPAN
            self._refresh_target_surface()
            self._pred_dirty = True

    def _handle_key_down(
        self, event: pygame.event.Event
    ) -> Optional[str]:
        """
        Processes keyboard shortcuts for topologies, layers, and training.
        """
        if event.key == pygame.K_ESCAPE:
            return "back"

        if event.key in _ARCH_KEYS:
            self.session.select_archetype(_ARCH_KEYS[event.key])
            self.chart_span = DEFAULT_CHART_SPAN
            self._pred_dirty = True
            return None

        if event.key == pygame.K_TAB:
            self.session.toggle_fourier()
            self.chart_span = DEFAULT_CHART_SPAN
            self._pred_dirty = True
            return None

        slot_count = len(self.session.layer_slots)
        if event.key == pygame.K_LEFT and slot_count > 0:
            self.session.selected_slot_idx = (
                self.session.selected_slot_idx - 1
            ) % slot_count
        elif event.key == pygame.K_RIGHT and slot_count > 0:
            self.session.selected_slot_idx = (
                self.session.selected_slot_idx + 1
            ) % slot_count
        elif event.key == pygame.K_UP:
            self.session.cycle_layer_activation(
                self.session.selected_slot_idx, 1
            )
            self._pred_dirty = True
        elif event.key == pygame.K_DOWN:
            self.session.cycle_layer_activation(
                self.session.selected_slot_idx, -1
            )
            self._pred_dirty = True
        elif event.key == pygame.K_i:
            step = -1 if (event.mod & pygame.KMOD_SHIFT) else 1
            self.session.select_image(step)
            self.chart_span = DEFAULT_CHART_SPAN
            self._refresh_target_surface()
            self._pred_dirty = True
        elif event.key == pygame.K_z:
            zoom_step = -1 if (event.mod & pygame.KMOD_SHIFT) else 1
            self.chart_span = step_zoom(self.chart_span, zoom_step)
        elif event.key == pygame.K_r:
            self.session.reset_training()
            self.chart_span = DEFAULT_CHART_SPAN
            self._pred_dirty = True
        elif event.key == pygame.K_SPACE:
            self.session.paused = not self.session.paused

        return None

    def _refresh_target_surface(self) -> None:
        """
        Blits and scales the active target image onto the display surface.
        """
        pygame.surfarray.blit_array(
            self._target_small, self.session.target_grid
        )
        pygame.transform.scale(
            self._target_small,
            (self.panel_side, self.panel_side),
            self._target_scaled,
        )

    def _refresh_prediction_surface(self) -> None:
        """
        Blits and scales the current network prediction onto display surface.
        """
        pred_grid = self.session.render_prediction_grid()
        pygame.surfarray.blit_array(self._pred_small, pred_grid)
        pygame.transform.scale(
            self._pred_small,
            (self.panel_side, self.panel_side),
            self._pred_scaled,
        )
