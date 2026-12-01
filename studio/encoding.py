"""
Coordinate grid generation and Fourier positional feature encoding.
"""

from typing import List, Tuple

import numpy as np

from neural_network.layers import FloatArray


def build_coordinate_features(
    grid_size: int, use_fourier: bool, num_freqs: int
) -> Tuple[FloatArray, Tuple[str, ...]]:
    """
    Builds normalized (x, y) or Fourier-encoded features in [x, y] order.
    """
    axis = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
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
            tag = f"F{freq_idx + 1}"
            labels.extend([f"SX{tag}", f"CX{tag}", f"SY{tag}", f"CY{tag}"])

    features = np.hstack(cols).astype(np.float32, copy=False)
    return features, tuple(labels)
