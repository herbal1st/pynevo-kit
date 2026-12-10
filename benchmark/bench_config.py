"""
Configuration settings for headless benchmark sweeps and early stopping.
"""

from typing import Optional, Tuple

from studio.archetypes import ACTIVATION_PALETTE

# ------ Scope & Target Selection ------
BENCH_MODE: str = "image"  # mode
BENCH_TARGETS: Optional[Tuple[str, ...]] = ("bomb.png",)  # filter
BENCH_MODELS: Optional[Tuple[str, ...]] = ("1", "2")  # keys
BENCH_ENCODINGS: Tuple[str, ...] = ("fourier",)  # modes
BENCH_RESOLUTIONS: Tuple[int, ...] = (64,)  # pixels
BENCH_HIDDEN_NEURONS: Tuple[int, ...] = (64,)  # widths
BENCH_ACTIVATIONS: Tuple[str, ...] = ACTIVATION_PALETTE  # palette

# ------ Training Budget & Early Stopping ------
BENCH_MAX_STEPS: int = 2000  # steps
BENCH_EVAL_EVERY: int = 500  # steps
BENCH_PATIENCE: int = 5000  # steps
BENCH_MIN_DELTA: float = 0.05  # percent
BENCH_CHECKPOINTS: Tuple[int, ...] = (
    500,
    1000,
    2000,
)  # steps

# ------ Validation & Output Settings ------
BENCH_GIF_VAL_SAMPLES: int = 8192  # samples
BENCH_GIF_FULL_EVAL: bool = True  # toggle
BENCH_SEED: int = 42  # seed
BENCH_LEADERBOARD_TOP_N: Optional[int] = 15  # rows
BENCH_RESULTS_DIR: str = "benchmark_results"  # folder
