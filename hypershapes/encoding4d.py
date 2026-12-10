"""
Raw and Fourier positional encoding for 4D (x, y, z, w) coordinates.
"""

from typing import List, Tuple

import numpy as np

from neural_network.layers import FloatArray


def build_4d_labels(use_fourier: bool, num_freqs: int) -> Tuple[str, ...]:
    """
    Returns NetworkGraph input channel labels for 4D coordinates.
    """
    labels: List[str] = ["X", "Y", "Z", "W"]
    if not use_fourier:
        return tuple(labels)

    for freq_idx in range(max(1, num_freqs)):
        tag = str(freq_idx + 1)
        labels.extend(
            [
                f"SX{tag}",
                f"CX{tag}",
                f"SY{tag}",
                f"CY{tag}",
                f"SZ{tag}",
                f"CZ{tag}",
                f"SW{tag}",
                f"CW{tag}",
            ]
        )
    return tuple(labels)


def encode_4d_coords(
    coords_4d: FloatArray, use_fourier: bool, num_freqs: int
) -> FloatArray:
    """
    Encodes (N, 4) coordinates into raw or multi-band Fourier features.
    """
    base = coords_4d.astype(np.float32, copy=False)
    if not use_fourier:
        return base

    cols: List[FloatArray] = [base]
    for freq_idx in range(max(1, num_freqs)):
        scale = np.float32((2**freq_idx) * np.pi)
        scaled = base * scale
        sines = np.sin(scaled)
        coses = np.cos(scaled)
        for axis in range(4):
            cols.append(sines[:, axis : axis + 1])
            cols.append(coses[:, axis : axis + 1])

    return np.hstack(cols).astype(np.float32, copy=False)
