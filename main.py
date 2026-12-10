"""
Application entry point registering modes and starting the launcher.
"""

import os

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

from hypershapes.screen import HyperShapeScreen
from launcher.app_runner import LauncherApp
from launcher.contracts import MenuItem
from studio.gif_screen import GifApproxScreen
from studio.media_loader import supports_gif_decoding
from studio.screen import ImageApproxScreen


def main() -> None:
    """
    Configures studio menu items and launches the application loop.
    """
    gif_supported = supports_gif_decoding()
    gif_subtitle = (
        "Train MLPs on (x, y, t) coordinates to reconstruct looping GIFs"
        if gif_supported
        else "Requires pygame-ce>=2.5.2 for animated GIF decoding"
    )

    items = [
        MenuItem(
            title="Image Approximation",
            subtitle=(
                "Train MLPs on (x, y) coordinates to reconstruct 2D RGB images"
            ),
            factory=ImageApproxScreen,
            badge="2D",
            caption="PyNevo Kit - Image Approximation",
        ),
        MenuItem(
            title="GIF Approximation",
            subtitle=gif_subtitle,
            factory=GifApproxScreen,
            badge="GIF",
            enabled=gif_supported,
            caption="PyNevo Kit - GIF Approximation",
        ),
        MenuItem(
            title="4D Hypershapes",
            subtitle=(
                "Train MLPs on (x, y, z, w) coordinates to sculpt 4D shapes"
            ),
            factory=HyperShapeScreen,
            badge="4D",
            caption="PyNevo Kit - 4D Hypershapes",
        ),
    ]
    app = LauncherApp(items)
    app.run()


if __name__ == "__main__":
    main()
