"""
Coordinate grid generation and Fourier positional feature encoding.
"""

from typing import List, Tuple

import numpy as np

from neural_network.layers import FloatArray


def build_coordinate_features(
    grid_w: int, grid_h: int, use_fourier: bool, num_freqs: int
) -> Tuple[FloatArray, Tuple[str, ...]]:
    """
    Builds proportional (x, y) or Fourier features for (grid_w, grid_h).
    """
    max_dim = float(max(1, grid_w, grid_h))
    x_span = float(grid_w) / max_dim
    y_span = float(grid_h) / max_dim

    x_axis = np.linspace(-x_span, x_span, grid_w, dtype=np.float32)
    y_axis = np.linspace(-y_span, y_span, grid_h, dtype=np.float32)
    gx, gy = np.meshgrid(x_axis, y_axis, indexing="ij")
    x_flat = gx.reshape(-1, 1)
    y_flat = gy.reshape(-1, 1)

    cols: List[FloatArray] = [x_flat, y_flat]
    labels: List[str] = ["X", "Y"]

    if use_fourier:
        for freq_idx in range(max(1, num_freqs)):
            scale = float((2**freq_idx) * np.pi)
            cols.extend(
                [
                    np.sin(x_flat * scale),
                    np.cos(x_flat * scale),
                    np.sin(y_flat * scale),
                    np.cos(y_flat * scale),
                ]
            )
            tag = str(freq_idx + 1)
            labels.extend([f"SX{tag}", f"CX{tag}", f"SY{tag}", f"CY{tag}"])

    features = np.hstack(cols).astype(np.float32, copy=False)
    return features, tuple(labels)
