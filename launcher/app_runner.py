"""
Pygame window lifecycle manager and menu-to-screen router.
"""

from pathlib import Path
from typing import Optional, Sequence

import pygame

from launcher.contracts import MenuItem, MenuTheme, Screen
from launcher.menu_screen import MenuScreen


class LauncherApp:
    """
    Runs the shared Pygame loop routing between MenuScreen and active modes.
    """

    def __init__(
        self,
        items: Sequence[MenuItem],
        theme: Optional[MenuTheme] = None,
    ) -> None:
        """
        Stores menu entries and visual theme configuration.
        """
        self.items: Sequence[MenuItem] = tuple(items)
        self.theme: MenuTheme = theme or MenuTheme()

    def run(self) -> None:
        """
        Initializes Pygame and executes the main screen-routing loop.
        """
        pygame.init()
        self._apply_window_icon()
        screen = pygame.display.set_mode(self.theme.screen_size)
        pygame.display.set_caption(self.theme.app_title)
        clock = pygame.time.Clock()

        menu = MenuScreen(self.items, self.theme.screen_size, self.theme)
        active_screen: Optional[Screen] = None
        dt = 0.0
        running = True

        while running:
            for event in pygame.event.get():
                target: Screen = (
                    active_screen if active_screen is not None else menu
                )
                action = target.handle_event(event)

                if action == "quit":
                    running = False
                    break

                if action == "back" and active_screen is not None:
                    active_screen = None
                    pygame.display.set_caption(self.theme.app_title)
                    continue

                if active_screen is None:
                    chosen = menu.consume_launch()
                    if chosen is not None:
                        active_screen = chosen.factory(self.theme.screen_size)
                        caption = chosen.caption or chosen.title
                        pygame.display.set_caption(caption)

            if not running:
                break

            current: Screen = (
                active_screen if active_screen is not None else menu
            )
            current.update(dt)
            current.draw(screen)
            pygame.display.flip()
            dt = clock.tick(self.theme.fps) / 1000.0

        pygame.quit()

    def _apply_window_icon(self) -> None:
        """
        Loads and applies the configured window icon if the file exists.
        """
        if not self.theme.icon_path:
            return

        path = Path(self.theme.icon_path)
        if not path.is_file():
            return

        try:
            icon_surf = pygame.image.load(str(path))
            pygame.display.set_icon(icon_surf)
        except pygame.error:
            return
