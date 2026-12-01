"""
Application entry point registering modes and starting the launcher.
"""

import os

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

from launcher.app_runner import LauncherApp
from launcher.contracts import MenuItem
from studio.screen import ImageApproxScreen


def main() -> None:
    """
    Configures studio menu items and launches the application loop.
    """
    items = [
        MenuItem(
            title="Image Approximation",
            subtitle=(
                "Train MLPs on (x, y) coordinates to reconstruct 2D RGB images"
            ),
            factory=ImageApproxScreen,
            badge="2D",
            caption="Neural Media Studio - Image Approximation",
        ),
    ]
    app = LauncherApp(items)
    app.run()


if __name__ == "__main__":
    main()
