"""
Global configuration settings for neural network visualization.
"""

from typing import Optional, Tuple

# ------ Display & Window Settings ------
SCREEN_WIDTH: int = 1280  # pixels
SCREEN_HEIGHT: int = 720  # pixels
FPS: int = 60  # hertz

# ------ Studio Shared Settings ------
STUDIO_STEPS_PER_FRAME: int = 8  # steps
STUDIO_LEARNING_RATE: float = 0.01  # rate
STUDIO_LR_DECAY: float = 0.0002  # decay
STUDIO_FOURIER_FREQS: int = 4  # count
STUDIO_RAW_SIREN_OMEGA0: float = 30.0  # frequency
STUDIO_BOTTLENECK_RATIO: float = 0.35  # ratio
STUDIO_CHART_MIN_PCT: float = 70.0  # percent

# ------ Image Approximation Settings ------
IMAGE_GRID_SIZE: int = 144  # pixels
IMAGE_HIDDEN_NEURONS: int = 64  # neurons
IMAGE_BATCH_SIZE: int = 256  # samples
IMAGE_DIR: str = "media/images"  # folder

# ------ GIF Approximation Settings ------
GIF_GRID_SIZE: int = 128  # pixels
GIF_HIDDEN_NEURONS: int = 96  # neurons
GIF_BATCH_SIZE: int = 512  # samples
GIF_MAX_FRAMES: int = 50  # frames
GIF_TIME_FREQS: int = 4  # count
GIF_DIR: str = "media/gifs"  # folder

# ------ 4D Hypershapes Settings ------
HYPER_GRID_RES: int = 15  # voxels
HYPER_W_RES: int = 15  # slices
HYPER_HIDDEN_NEURONS: int = 64  # neurons
HYPER_BATCH_SIZE: int = 512  # samples
HYPER_POINT_RADIUS: int = 3  # pixels
HYPER_VERTEX_RADIUS: int = 6 # pixels
HYPER_SURFACE_THRESHOLD: float = 0.075  # distance
HYPER_MIN_POINTS: int = 200  # points

# ------ Network Graph Layout & Toggles ------
GRAPH_SPACING: int = 6  # pixels
GRAPH_TEXT_SCALE: float = 1.25  # ratio
GRAPH_MAX_LABEL_FONT_SIZE: int = 24  # pt
GRAPH_ROW_GAP_RATIO: float = 0.20  # ratio
GRAPH_SHOW_HIDDEN_LAYERS: bool = True  # toggle
GRAPH_SHOW_LABELS: bool = True  # toggle
GRAPH_SHOW_HEADERS: bool = True  # toggle

# ------ Visual Theme & Palette Colors ------
COLOR_BG: Tuple[int, int, int] = (15, 15, 20)  # rgb
COLOR_BORDER: Tuple[int, int, int] = (45, 45, 55)  # rgb
COLOR_HEADER: Tuple[int, int, int] = (40, 160, 220)  # rgb
COLOR_LABEL: Tuple[int, int, int] = (255, 220, 80)  # rgb
COLOR_HYPER_VERTEX: Optional[Tuple[int, int, int]] = (70, 220, 110)  # rgb
COLOR_NODE_NEG: Tuple[int, int, int] = (40, 140, 220)  # rgb
COLOR_NODE_INACTIVE: Tuple[int, int, int] = (35, 25, 30)  # rgb
COLOR_NODE_ACTIVE: Tuple[int, int, int] = (255, 140, 0)  # rgb
