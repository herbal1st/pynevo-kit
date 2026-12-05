"""
Shared screen protocol, menu item descriptors, and launcher theme config.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Tuple

import pygame

import config


class Screen(Protocol):
    """
    Protocol for interactive screens managed by LauncherApp.
    """

    def handle_event(self, event: pygame.event.Event) -> Optional[str]:
        """
        Handles an event and optionally returns 'back' or 'quit'.
        """

    def update(self, dt: float) -> None:
        """
        Advances screen state using elapsed frame time in seconds.
        """

    def draw(self, surface: pygame.Surface) -> None:
        """
        Renders the active screen onto the target Pygame surface.
        """


@dataclass(frozen=True, slots=True)
class MenuItem:
    """
    Descriptor for a launchable mode entry shown in the launcher menu.
    """

    title: str
    subtitle: str
    factory: Callable[[Tuple[int, int]], Screen]
    badge: str = ""
    enabled: bool = True
    caption: Optional[str] = None


@dataclass(frozen=True, slots=True)
class MenuTheme:
    """
    Theme colors, typography, and layout sizing for the launcher menu.
    """

    app_title: str = "PyNevo Kit"
    app_subtitle: str = "Select a workbench mode to launch"
    icon_path: Optional[str] = "icon.png"
    screen_size: Tuple[int, int] = (
        config.SCREEN_WIDTH,
        config.SCREEN_HEIGHT,
    )
    fps: int = config.FPS
    color_bg: Tuple[int, int, int] = config.COLOR_BG
    color_panel: Tuple[int, int, int] = (22, 22, 30)
    color_panel_hover: Tuple[int, int, int] = (28, 34, 48)
    color_border: Tuple[int, int, int] = config.COLOR_BORDER
    color_accent: Tuple[int, int, int] = config.COLOR_HEADER
    color_focus: Tuple[int, int, int] = (80, 200, 255)
    color_label: Tuple[int, int, int] = config.COLOR_LABEL
    color_text: Tuple[int, int, int] = (230, 232, 240)
    color_muted: Tuple[int, int, int] = (145, 148, 165)
    card_max_width: int = 720
    card_height: int = 84
    card_gap: int = 16
