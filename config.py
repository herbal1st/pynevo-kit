"""
Global configuration settings for neural network visualization.
"""

from typing import Tuple

# ------ Display & Window Settings ------
SCREEN_WIDTH: int = 800  # pixels
SCREEN_HEIGHT: int = 600  # pixels
DEMO_WIDTH: int = 1200  # pixels
DEMO_HEIGHT: int = 560  # pixels
FPS: int = 60  # hertz

# ------ Network Graph Layout & Toggles ------
GRAPH_RECT: Tuple[int, int, int, int] = (20, 20, 760, 560)  # rect
GRAPH_SPACING: int = 6  # pixels
GRAPH_TEXT_SCALE: float = 1.25  # ratio
GRAPH_MAX_LABEL_FONT_SIZE: int = 24  # pt
GRAPH_ROW_GAP_RATIO: float = 0.20  # ratio
GRAPH_SHOW_HIDDEN_LAYERS: bool = True  # toggle
GRAPH_SHOW_LABELS: bool = True  # toggle
GRAPH_SHOW_HEADERS: bool = True  # toggle

# ------ Image Approximation Settings ------
IMAGE_GRID_SIZE: int = 128  # pixels
IMAGE_HIDDEN_LAYERS: int = 3  # count
IMAGE_HIDDEN_NEURONS: int = 64  # neurons
IMAGE_BATCH_SIZE: int = 256  # samples
IMAGE_STEPS_PER_FRAME: int = 8  # steps
IMAGE_LEARNING_RATE: float = 0.01  # rate
IMAGE_FOURIER_FREQS: int = 3  # count
IMAGE_CHART_MIN_PCT: float = 70.0  # percent
IMAGE_DIR: str = "images"  # folder

# ------ Visual Theme & Palette Colors ------
COLOR_BG: Tuple[int, int, int] = (15, 15, 20)  # rgb
COLOR_BORDER: Tuple[int, int, int] = (45, 45, 55)  # rgb
COLOR_HEADER: Tuple[int, int, int] = (40, 160, 220)  # rgb
COLOR_LABEL: Tuple[int, int, int] = (255, 220, 80)  # rgb
COLOR_NODE_NEG: Tuple[int, int, int] = (40, 140, 220)  # rgb
COLOR_NODE_INACTIVE: Tuple[int, int, int] = (35, 25, 30)  # rgb
COLOR_NODE_ACTIVE: Tuple[int, int, int] = (255, 140, 0)  # rgb
