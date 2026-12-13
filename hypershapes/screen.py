"""
Interactive 3-panel 4D Signed Distance Field shape workbench screen.
"""

import math
from typing import Dict, Optional, Sequence, Tuple

import pygame

import config
from hypershapes.renderer3d import render_4d_point_cloud
from hypershapes.session import HyperShapeSession
from studio.ui_layout import (
    DemoLayout,
    WorkbenchFonts,
    build_workbench_fonts,
    compute_layout,
    compute_slot_rects,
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

_HYPER_HINTS: Tuple[str, str] = (
    "[1-8] Model   [Tab] Fourier   [B] BN   "
    "[Arrows] Layer/Act   [I/Shift+I] Shape",
    "[O/P] 3D/4D Rot  [Q/E] Yaw  [A/D] XW  [W/S] YW  "
    "[Drag] Orbit  [Scroll] Zoom  [R] Reset  [Space] Pause",
)

_ROT_SPEED: float = 1.6


class HyperShapeScreen:
    """
    Manages events, 4D rotation, zoom, training, and 3-panel rendering.
    """

    def __init__(self, screen_size: Tuple[int, int]) -> None:
        """
        Initializes 4D session, layout geometry, surfaces, and graph.
        """
        self.win_w, self.win_h = screen_size
        self.layout: DemoLayout = compute_layout(self.win_w, self.win_h)
        self.session: HyperShapeSession = HyperShapeSession()

        self.chart_span: float = DEFAULT_CHART_SPAN
        self._fps: float = 0.0
        self._dragging: bool = False
        self._target_dirty: bool = True
        self._pred_dirty: bool = True

        g_rect = self.layout.graph_rect
        self.graph: NetworkGraph = NetworkGraph(
            rect=(g_rect.x, g_rect.y, g_rect.w, g_rect.h),
            input_labels=self.session.input_labels,
            output_labels=("SDF",),
            layer_headers=self.session.layer_headers,
        )

        self.fonts: WorkbenchFonts = build_workbench_fonts(
            self.layout,
            _HYPER_HINTS,
            self.session.hidden_neurons,
            self.win_w,
        )
        self.chart_backdrop: pygame.Surface = build_chart_backdrop(
            self.layout.chart_rect
        )

        self._target_surf: pygame.Surface = pygame.Surface(
            self.layout.left_rect.size
        )
        self._pred_surf: pygame.Surface = pygame.Surface(
            self.layout.right_rect.size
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
            self._handle_mouse_wheel(event.y)
            return None

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._dragging = False
            return None

        if event.type == pygame.MOUSEMOTION and self._dragging:
            dx, dy = event.rel
            self.session.yaw = (self.session.yaw + dx * 0.01) % (2.0 * math.pi)
            pitch = self.session.pitch + dy * 0.01
            self.session.pitch = max(-1.35, min(1.35, pitch))
            self._target_dirty = True
            self._pred_dirty = True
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
        Advances 4D rotation, held-key controls, training, and views.
        """
        if dt > 0.0:
            inst_fps = 1.0 / dt
            self._fps = (
                inst_fps
                if self._fps <= 0.0
                else (0.90 * self._fps + 0.10 * inst_fps)
            )

        self.session.advance_view(dt, dragging=self._dragging)
        self._apply_held_rotation_keys(dt)
        self.session.step_batch()

        is_rotating = self.session.auto_rotate_4d or (
            self.session.auto_rotate_3d and not self._dragging
        )
        if is_rotating or self._target_dirty:
            self._refresh_target_surface()
            self._target_dirty = False

        if not self.session.paused or is_rotating or self._pred_dirty:
            self._refresh_prediction_surface()
            self._pred_dirty = False

    def draw(self, surface: pygame.Surface) -> None:
        """
        Renders target 4D shape, neural prediction, graph, and telemetry.
        """
        slot_rects = compute_slot_rects(
            self.layout.info_rect, len(self.session.layer_slots)
        )
        activations = self.session.inspect_probe_point()

        self.graph.input_labels = self.session.input_labels
        self.graph.layer_headers = self.session.layer_headers

        surface.fill(config.COLOR_BG)
        surface.blit(self._target_surf, self.layout.left_rect.topleft)
        surface.blit(self._pred_surf, self.layout.right_rect.topleft)
        pygame.draw.rect(
            surface, config.COLOR_BORDER, self.layout.left_rect, 1
        )
        pygame.draw.rect(
            surface, config.COLOR_BORDER, self.layout.right_rect, 1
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
            self._format_status_label(),
            _HYPER_HINTS,
            self.fonts.media_font,
            self.fonts.hint_font,
            fps=self._fps,
        )

    def _apply_held_rotation_keys(self, dt: float) -> None:
        """
        Applies continuous 3D yaw and 4D XW/YW rotation for held keys.
        """
        if dt <= 0.0:
            return

        keys = pygame.key.get_pressed()
        step = _ROT_SPEED * dt
        changed = False
        two_pi = 2.0 * math.pi

        if keys[pygame.K_q]:
            self.session.yaw = (self.session.yaw - step) % two_pi
            changed = True
        if keys[pygame.K_e]:
            self.session.yaw = (self.session.yaw + step) % two_pi
            changed = True
        if keys[pygame.K_a]:
            self.session.xw_angle = (self.session.xw_angle - step) % two_pi
            changed = True
        if keys[pygame.K_d]:
            self.session.xw_angle = (self.session.xw_angle + step) % two_pi
            changed = True
        if keys[pygame.K_w]:
            self.session.yw_angle = (self.session.yw_angle + step) % two_pi
            changed = True
        if keys[pygame.K_s]:
            self.session.yw_angle = (self.session.yw_angle - step) % two_pi
            changed = True

        if changed:
            self._target_dirty = True
            self._pred_dirty = True

    def _handle_mouse_wheel(self, delta_y: int) -> None:
        """
        Routes scroll wheel to chart zoom or cursor-anchored 4D panel zoom.
        """
        mouse_pos = pygame.mouse.get_pos()
        if self.layout.chart_rect.collidepoint(mouse_pos):
            self.chart_span = step_zoom(self.chart_span, delta_y)
            return

        for rect in (self.layout.left_rect, self.layout.right_rect):
            if rect.collidepoint(mouse_pos):
                rel_x = (mouse_pos[0] - rect.x) / float(max(1, rect.w))
                rel_y = (mouse_pos[1] - rect.y) / float(max(1, rect.h))
                self.session.zoom_at(delta_y, rel_x, rel_y)
                self._target_dirty = True
                self._pred_dirty = True
                return

    def _handle_mouse_down(
        self,
        event: pygame.event.Event,
        slot_rects: Sequence[pygame.Rect],
    ) -> None:
        """
        Handles clicks on layer badges and initiates 3D orbit drag.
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

        if event.button == 1:
            on_left = self.layout.left_rect.collidepoint(event.pos)
            on_right = self.layout.right_rect.collidepoint(event.pos)
            if on_left or on_right:
                self._dragging = True

    def _handle_key_down(
        self, event: pygame.event.Event
    ) -> Optional[str]:
        """
        Processes keyboard shortcuts for models, shapes, and controls.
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
            self.session.select_shape(step)
            self.chart_span = DEFAULT_CHART_SPAN
            self._target_dirty = True
            self._pred_dirty = True
        elif event.key == pygame.K_o:
            self.session.auto_rotate_3d = not self.session.auto_rotate_3d
        elif event.key == pygame.K_p:
            self.session.auto_rotate_4d = not self.session.auto_rotate_4d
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
        Renders ground-truth 4D SDF point cloud onto the left panel.
        """
        render_4d_point_cloud(
            self._target_surf,
            self.session.eval_coords_4d,
            self.session.evaluate_target_field(),
            self.session.xw_angle,
            self.session.yw_angle,
            self.session.yaw,
            self.session.pitch,
            zoom=self.session.effective_zoom,
            pan_x=self.session.pan_x,
            pan_y=self.session.pan_y,
            radius=self.session.point_radius,
            threshold=self.session.active_threshold,
            vertices=self.session.active_shape.vertices,
            vertex_point_radius=self.session.vertex_radius,
        )

    def _refresh_prediction_surface(self) -> None:
        """
        Renders live neural network 4D SDF point cloud onto right panel.
        """
        render_4d_point_cloud(
            self._pred_surf,
            self.session.eval_coords_4d,
            self.session.evaluate_prediction_field(),
            self.session.xw_angle,
            self.session.yw_angle,
            self.session.yaw,
            self.session.pitch,
            zoom=self.session.effective_zoom,
            pan_x=self.session.pan_x,
            pan_y=self.session.pan_y,
            radius=self.session.point_radius,
            threshold=self.session.active_threshold,
            min_points=self.session.active_min_points,
            vertices=self.session.active_shape.vertices,
            vertex_point_radius=self.session.vertex_radius,
        )

    def _format_status_label(self) -> str:
        """
        Builds centered footer readout showing 4D shape, angles, and zoom.
        """
        deg_xw = int(round(math.degrees(self.session.xw_angle))) % 360
        deg_yw = int(round(math.degrees(self.session.yw_angle))) % 360
        rot_3d = self.session.auto_rotate_3d
        rot_4d = self.session.auto_rotate_4d

        if rot_3d and rot_4d:
            state = "3D+4D"
        elif rot_3d:
            state = "3D"
        elif rot_4d:
            state = "4D"
        else:
            state = "FROZEN"

        base = (
            f"SHAPE: {self.session.active_shape.name} | "
            f"XW={deg_xw:03d} | YW={deg_yw:03d} | [{state}]"
        )
        if self.session.zoom > 1.001:
            return f"{base} | VIEW: {self.session.zoom:.2f}x"
        return base
