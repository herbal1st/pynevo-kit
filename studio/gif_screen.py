"""
Interactive 3-panel spatiotemporal GIF approximation screen controller.
"""

from typing import Dict, Optional, Sequence, Tuple

import pygame

import config
from studio.gif_session import GifApproxSession
from studio.ui_layout import (
    DemoLayout,
    WorkbenchFonts,
    build_workbench_fonts,
    compute_layout,
    compute_slot_rects,
)
from studio.viewport import (
    MediaViewport,
    compute_media_rect,
    compute_zoom_render_size,
    crop_raster_grid,
    draw_crosshair,
)
from studio.workbench_ui import (
    DEFAULT_CHART_SPAN,
    build_chart_backdrop,
    draw_footer,
    draw_info_card,
    draw_match_chart,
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
}

_GIF_HINTS: Tuple[str, str] = (
    "[1-8] Model   [Tab] Fourier   [B] BN   "
    "[Arrows] Layer/Act   [I/Shift+I] GIF",
    "[P] Play/Freeze   [W/S] Speed   [A/D] Scrub   "
    "[Scroll] Zoom   [R] Reset   [Space] Pause",
)


class GifApproxScreen:
    """
    Manages events, playback, training updates, and 3-panel GIF rendering.
    """

    def __init__(self, screen_size: Tuple[int, int]) -> None:
        """
        Initializes GIF session, layout geometry, surfaces, and graph.
        """
        self.win_w, self.win_h = screen_size
        self.layout: DemoLayout = compute_layout(self.win_w, self.win_h)
        self.session: GifApproxSession = GifApproxSession()
        self.viewport: MediaViewport = MediaViewport()

        self.chart_span: float = DEFAULT_CHART_SPAN
        self._target_dirty: bool = True
        self._pred_dirty: bool = True
        self._was_zoomed: bool = False
        self._last_target_frame_idx: int = -1
        self._fps: float = 0.0

        g_rect = self.layout.graph_rect
        self.graph: NetworkGraph = NetworkGraph(
            rect=(g_rect.x, g_rect.y, g_rect.w, g_rect.h),
            input_labels=self.session.input_labels,
            output_labels=("R", "G", "B"),
            layer_headers=self.session.layer_headers,
        )

        self.fonts: WorkbenchFonts = build_workbench_fonts(
            self.layout,
            _GIF_HINTS,
            self.session.hidden_neurons,
            self.win_w,
        )
        self.chart_backdrop: pygame.Surface = build_chart_backdrop(
            self.layout.chart_rect
        )

        self._left_media_rect: pygame.Rect = self.layout.left_rect.copy()
        self._right_media_rect: pygame.Rect = self.layout.right_rect.copy()
        self._target_small: pygame.Surface = pygame.Surface((8, 8))
        self._pred_small: pygame.Surface = pygame.Surface((8, 8))
        self._target_scaled: pygame.Surface = pygame.Surface((8, 8))
        self._pred_scaled: pygame.Surface = pygame.Surface((8, 8))

        self._sync_media_buffers()
        self._refresh_target_surface()
        self._refresh_prediction_surface()

    def handle_event(self, event: pygame.event.Event) -> Optional[str]:
        """
        Processes one Pygame event, returning 'quit' or 'back' on exit.
        """
        if event.type == pygame.QUIT:
            return "quit"

        if event.type == pygame.MOUSEWHEEL:
            self._handle_mouse_wheel(event.y)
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
        Advances GIF playback, training step, and active display surfaces.
        """
        if dt > 0.0:
            inst_fps = 1.0 / dt
            self._fps = (
                inst_fps
                if self._fps <= 0.0
                else (0.90 * self._fps + 0.10 * inst_fps)
            )

        self.session.advance_playback(dt)
        self.session.step_batch()

        curr_frame = self.session.current_frame_idx
        if self._target_dirty or curr_frame != self._last_target_frame_idx:
            self._refresh_target_surface()
            self._target_dirty = False

        needs_pred = (
            not self.session.paused
            or not self.session.playback_paused
            or self._pred_dirty
        )
        if needs_pred:
            self._refresh_prediction_surface()
            self._pred_dirty = False

    def draw(self, surface: pygame.Surface) -> None:
        """
        Renders target GIF frame, neural output, graph, and telemetry.
        """
        slot_rects = compute_slot_rects(
            self.layout.info_rect, len(self.session.layer_slots)
        )
        u, v = self.viewport.probe_uv(
            pygame.mouse.get_pos(),
            (self._left_media_rect, self._right_media_rect),
        )
        activations = self.session.inspect_uv(u, v)

        self.graph.input_labels = self.session.input_labels
        self.graph.layer_headers = self.session.layer_headers

        surface.fill(config.COLOR_BG)
        pygame.draw.rect(
            surface, config.COLOR_BORDER, self.layout.left_rect, 1
        )
        pygame.draw.rect(
            surface, config.COLOR_BORDER, self.layout.right_rect, 1
        )

        surface.blit(self._target_scaled, self._left_media_rect.topleft)
        surface.blit(self._pred_scaled, self._right_media_rect.topleft)
        pygame.draw.rect(
            surface, config.COLOR_BORDER, self._left_media_rect, 1
        )
        pygame.draw.rect(
            surface, config.COLOR_BORDER, self._right_media_rect, 1
        )

        draw_crosshair(
            surface, self._left_media_rect, u, v, self.viewport
        )
        draw_crosshair(
            surface, self._right_media_rect, u, v, self.viewport
        )

        draw_info_card(
            surface,
            self.layout.info_rect,
            self.session,
            slot_rects,
            self.fonts.title_font,
            self.fonts.badge_font,
            self.fonts.body_font,
            self.fonts.badge_two_line,
        )
        draw_match_chart(
            surface,
            self.layout.chart_rect,
            self.chart_backdrop,
            self.session.match_history,
            self.session.smoothed_match_percent,
            self.session.step_count,
            self.chart_span,
            self.fonts.chart_title_font,
            self.fonts.chart_body_font,
        )
        self.graph.draw_activations(surface, activations)
        draw_footer(
            surface,
            self.win_w,
            self.win_h,
            self._format_media_label(),
            _GIF_HINTS,
            self.fonts.media_font,
            self.fonts.hint_font,
            fps=self._fps,
        )

    def _handle_mouse_wheel(self, delta_y: int) -> None:
        """
        Routes scroll wheel to chart or cursor-anchored media zoom.
        """
        mouse_pos = pygame.mouse.get_pos()
        if self.layout.chart_rect.collidepoint(mouse_pos):
            self.chart_span = step_zoom(self.chart_span, delta_y)
            return

        for rect in (self._left_media_rect, self._right_media_rect):
            if rect.collidepoint(mouse_pos):
                rel_x = (mouse_pos[0] - rect.x) / float(max(1, rect.w))
                rel_y = (mouse_pos[1] - rect.y) / float(max(1, rect.h))
                self.viewport.zoom_at(delta_y, rel_x, rel_y)
                self._sync_small_surfaces()
                self._target_dirty = True
                self._pred_dirty = True
                return

    def _handle_mouse_down(
        self,
        event: pygame.event.Event,
        slot_rects: Sequence[pygame.Rect],
    ) -> None:
        """
        Handles mouse clicks on layer badges and either GIF panel.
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
            self.session.select_gif(delta)
            self.chart_span = DEFAULT_CHART_SPAN
            self.viewport.reset()
            self._sync_media_buffers()
            self._target_dirty = True
            self._pred_dirty = True

    def _handle_key_down(
        self, event: pygame.event.Event
    ) -> Optional[str]:
        """
        Processes keyboard shortcuts for topologies, playback, and scrub.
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

        if event.key == pygame.K_b:
            if self.session.toggle_bottleneck():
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
            self.session.select_gif(step)
            self.chart_span = DEFAULT_CHART_SPAN
            self.viewport.reset()
            self._sync_media_buffers()
            self._target_dirty = True
            self._pred_dirty = True
        elif event.key == pygame.K_p:
            self.session.playback_paused = not self.session.playback_paused
        elif event.key == pygame.K_w:
            self.session.step_playback_speed(1)
        elif event.key == pygame.K_s:
            self.session.step_playback_speed(-1)
        elif event.key == pygame.K_a:
            self.session.scrub_time(-1)
            self._target_dirty = True
            self._pred_dirty = True
        elif event.key == pygame.K_d:
            self.session.scrub_time(1)
            self._target_dirty = True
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

    def _sync_media_buffers(self) -> None:
        """
        Reallocates display surfaces and rects to match active GIF ratio.
        """
        grid_w = self.session.grid_w
        grid_h = self.session.grid_h
        self._left_media_rect = compute_media_rect(
            self.layout.left_rect, grid_w, grid_h
        )
        self._right_media_rect = compute_media_rect(
            self.layout.right_rect, grid_w, grid_h
        )
        disp_size = (self._left_media_rect.w, self._left_media_rect.h)

        self._target_scaled = pygame.Surface(disp_size)
        self._pred_scaled = pygame.Surface(disp_size)
        self._last_target_frame_idx = -1
        self._was_zoomed = not self.viewport.is_zoomed
        self._sync_small_surfaces()

    def _sync_small_surfaces(self) -> None:
        """
        Sizes offscreen source buffers for 1.0x or 256px zoomed rendering.
        """
        zoomed = self.viewport.is_zoomed
        if zoomed == self._was_zoomed:
            return

        self._was_zoomed = zoomed
        if zoomed:
            zw, zh = compute_zoom_render_size(
                self.session.grid_w, self.session.grid_h
            )
            self._target_small = pygame.Surface((zw, zh))
            self._pred_small = pygame.Surface((zw, zh))
        else:
            gw, gh = self.session.grid_w, self.session.grid_h
            self._target_small = pygame.Surface((gw, gh))
            self._pred_small = pygame.Surface((gw, gh))

    def _refresh_target_surface(self) -> None:
        """
        Blits and scales the active target GIF frame onto display surface.
        """
        self._last_target_frame_idx = self.session.current_frame_idx
        if self.viewport.is_zoomed:
            zw, zh = self._target_small.get_size()
            grid = crop_raster_grid(
                self.session.target_grid, self.viewport, zw, zh
            )
        else:
            grid = self.session.target_grid

        pygame.surfarray.blit_array(self._target_small, grid)
        pygame.transform.scale(
            self._target_small,
            (self._left_media_rect.w, self._left_media_rect.h),
            self._target_scaled,
        )

    def _refresh_prediction_surface(self) -> None:
        """
        Blits and scales the predicted GIF frame onto display surface.
        """
        if self.viewport.is_zoomed:
            zw, zh = self._pred_small.get_size()
            pred_grid = self.session.render_zoomed_prediction(
                self.viewport.bounds(), zw, zh
            )
        else:
            pred_grid = self.session.render_prediction_grid()

        pygame.surfarray.blit_array(self._pred_small, pred_grid)
        pygame.transform.scale(
            self._pred_small,
            (self._right_media_rect.w, self._right_media_rect.h),
            self._pred_scaled,
        )

    def _format_media_label(self) -> str:
        """
        Builds live footer telemetry line showing frame, time, and speed.
        """
        frame_num = self.session.current_frame_idx + 1
        total_f = self.session.num_frames
        t_val = self.session.playback_time
        spd = self.session.playback_speed
        state = "FROZEN" if self.session.playback_paused else "PLAYING"
        base = (
            f"GIF: {self.session.active_gif_name} | "
            f"FRAME {frame_num:02d}/{total_f:02d} | "
            f"t={t_val:.3f} | {spd}x [{state}]"
        )
        if self.viewport.is_zoomed:
            return f"{base} | VIEW: {self.viewport.zoom:.2f}x"
        return base
