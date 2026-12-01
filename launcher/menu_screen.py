"""
Visual Pygame launcher menu screen supporting keyboard and mouse input.
"""

from typing import List, Optional, Sequence, Tuple

import pygame

from launcher.contracts import MenuItem, MenuTheme


class MenuScreen:
    """
    Renders a centered card menu and handles selection/launch events.
    """

    _HEADER_HEIGHT: int = 92
    _FOOTER_HEIGHT: int = 44

    def __init__(
        self,
        items: Sequence[MenuItem],
        screen_size: Tuple[int, int],
        theme: MenuTheme,
    ) -> None:
        """
        Initializes menu entries, cached fonts, and card geometry.
        """
        self.items: Tuple[MenuItem, ...] = tuple(items)
        self.win_w, self.win_h = screen_size
        self.theme: MenuTheme = theme

        self._selected_idx: int = self._first_enabled_index()
        self._pending_item: Optional[MenuItem] = None

        self.title_font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 28, bold=True
        )
        self.sub_font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 14, bold=False
        )
        self.card_title_font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 19, bold=True
        )
        self.card_sub_font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 13, bold=False
        )
        self.badge_font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 12, bold=True
        )
        self.hint_font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 12, bold=False
        )

        self._header_y, self._card_rects = self._compute_layout()

    def handle_event(self, event: pygame.event.Event) -> Optional[str]:
        """
        Processes keyboard and mouse navigation, returning 'quit' on exit.
        """
        if event.type == pygame.QUIT:
            return "quit"

        if event.type == pygame.MOUSEMOTION:
            hovered = self._card_at_pos(event.pos)
            if hovered is not None and self.items[hovered].enabled:
                self._selected_idx = hovered
            return None

        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                clicked = self._card_at_pos(event.pos)
                if clicked is not None:
                    self._trigger_index(clicked)
            return None

        if event.type != pygame.KEYDOWN:
            return None

        if event.key == pygame.K_ESCAPE:
            return "quit"
        if event.key == pygame.K_UP:
            self._move_selection(-1)
        elif event.key == pygame.K_DOWN:
            self._move_selection(1)
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self._trigger_index(self._selected_idx)

        return None

    def consume_launch(self) -> Optional[MenuItem]:
        """
        Returns and clears the pending MenuItem triggered by the user.
        """
        item = self._pending_item
        self._pending_item = None
        return item

    def update(self, dt: float) -> None:
        """
        Updates menu state for the current frame.
        """
        _ = dt

    def draw(self, surface: pygame.Surface) -> None:
        """
        Draws the menu header, entry cards, and navigation hint footer.
        """
        surface.fill(self.theme.color_bg)
        self._draw_header(surface, self._header_y)

        for idx, (item, rect) in enumerate(zip(self.items, self._card_rects)):
            is_focused = item.enabled and idx == self._selected_idx
            self._draw_card(surface, item, rect, is_focused)

        self._draw_footer(surface)

    def _compute_layout(self) -> Tuple[int, Tuple[pygame.Rect, ...]]:
        """
        Calculates vertically centered header anchor and card bounding rects.
        """
        count = len(self.items)
        card_w = min(self.theme.card_max_width, max(280, self.win_w - 120))
        card_h = self.theme.card_height
        gap = self.theme.card_gap

        cards_h = (count * card_h) + (max(0, count - 1) * gap)
        total_h = self._HEADER_HEIGHT + cards_h
        avail_h = max(total_h, self.win_h - self._FOOTER_HEIGHT)

        header_y = max(32, (avail_h - total_h) // 2)
        cards_y = header_y + self._HEADER_HEIGHT
        card_x = (self.win_w - card_w) // 2

        rects: List[pygame.Rect] = []
        for idx in range(count):
            cy = cards_y + idx * (card_h + gap)
            rects.append(pygame.Rect(card_x, cy, card_w, card_h))

        return header_y, tuple(rects)

    def _first_enabled_index(self) -> int:
        """
        Finds the first enabled item index, defaulting to 0.
        """
        for idx, item in enumerate(self.items):
            if item.enabled:
                return idx
        return 0

    def _move_selection(self, delta: int) -> None:
        """
        Moves keyboard focus across enabled menu cards with wrap-around.
        """
        count = len(self.items)
        if count == 0:
            return

        candidate = self._selected_idx
        for _ in range(count):
            candidate = (candidate + delta) % count
            if self.items[candidate].enabled:
                self._selected_idx = candidate
                return

    def _trigger_index(self, idx: int) -> None:
        """
        Stages an enabled menu entry for launch.
        """
        if not 0 <= idx < len(self.items):
            return
        item = self.items[idx]
        if item.enabled:
            self._selected_idx = idx
            self._pending_item = item

    def _card_at_pos(self, pos: Tuple[int, int]) -> Optional[int]:
        """
        Returns index of the card under pos, or None if outside all cards.
        """
        for idx, rect in enumerate(self._card_rects):
            if rect.collidepoint(pos):
                return idx
        return None

    def _draw_header(self, surface: pygame.Surface, top_y: int) -> None:
        """
        Renders centered application title, subtitle, and divider rule.
        """
        center_x = self.win_w // 2

        title_surf = self.title_font.render(
            self.theme.app_title, True, self.theme.color_accent
        )
        title_rect = title_surf.get_rect(midtop=(center_x, top_y))
        surface.blit(title_surf, title_rect)

        sub_surf = self.sub_font.render(
            self.theme.app_subtitle, True, self.theme.color_muted
        )
        sub_rect = sub_surf.get_rect(midtop=(center_x, top_y + 38))
        surface.blit(sub_surf, sub_rect)

        rule_w = min(self.theme.card_max_width, max(280, self.win_w - 120))
        rule_y = top_y + 68
        pygame.draw.line(
            surface,
            self.theme.color_border,
            (center_x - rule_w // 2, rule_y),
            (center_x + rule_w // 2, rule_y),
            1,
        )

    def _draw_card(
        self,
        surface: pygame.Surface,
        item: MenuItem,
        rect: pygame.Rect,
        is_focused: bool,
    ) -> None:
        """
        Draws one clickable mode entry card with focus and badge styling.
        """
        if not item.enabled:
            fill = self.theme.color_panel
            border = self.theme.color_border
            border_w = 1
            title_col = self.theme.color_muted
            sub_col = self.theme.color_muted
        elif is_focused:
            fill = self.theme.color_panel_hover
            border = self.theme.color_focus
            border_w = 2
            title_col = self.theme.color_focus
            sub_col = self.theme.color_text
        else:
            fill = self.theme.color_panel
            border = self.theme.color_border
            border_w = 1
            title_col = self.theme.color_text
            sub_col = self.theme.color_muted

        pygame.draw.rect(surface, fill, rect)
        pygame.draw.rect(surface, border, rect, border_w)

        title_surf = self.card_title_font.render(item.title, True, title_col)
        surface.blit(title_surf, (rect.x + 20, rect.y + 16))

        sub_surf = self.card_sub_font.render(item.subtitle, True, sub_col)
        surface.blit(sub_surf, (rect.x + 20, rect.y + 48))

        if not item.badge:
            return

        badge_col = self.theme.color_label if item.enabled else sub_col
        badge_surf = self.badge_font.render(item.badge, True, badge_col)
        pad_x = 10
        pad_y = 5
        badge_w = badge_surf.get_width() + (2 * pad_x)
        badge_h = badge_surf.get_height() + (2 * pad_y)
        badge_rect = pygame.Rect(0, 0, badge_w, badge_h)
        badge_rect.midright = (rect.right - 20, rect.centery)

        pygame.draw.rect(surface, self.theme.color_bg, badge_rect)
        pygame.draw.rect(surface, border, badge_rect, 1)
        surface.blit(badge_surf, badge_surf.get_rect(center=badge_rect.center))

    def _draw_footer(self, surface: pygame.Surface) -> None:
        """
        Draws centered control instructions along the bottom margin.
        """
        hint = "[Up/Down] Select   [Enter / Click] Launch   [Esc] Quit"
        hint_surf = self.hint_font.render(
            hint, True, self.theme.color_muted
        )
        hint_rect = hint_surf.get_rect(
            center=(self.win_w // 2, self.win_h - 20)
        )
        surface.blit(hint_surf, hint_rect)
