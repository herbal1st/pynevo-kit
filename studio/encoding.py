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
    return _expand_spatial_xy(gx, gy, use_fourier, num_freqs)


def build_zoomed_spatial_features(
    grid_w: int,
    grid_h: int,
    out_w: int,
    out_h: int,
    bounds: Tuple[float, float, float, float],
    use_fourier: bool,
    num_freqs: int,
) -> FloatArray:
    """
    Samples spatial features inside normalized crop bounds [u0, u1, v0, v1].
    """
    max_dim = float(max(1, grid_w, grid_h))
    x_span = float(grid_w) / max_dim
    y_span = float(grid_h) / max_dim

    u0, u1, v0, v1 = bounds
    x0 = -x_span + (u0 * 2.0 * x_span)
    x1 = -x_span + (u1 * 2.0 * x_span)
    y0 = -y_span + (v0 * 2.0 * y_span)
    y1 = -y_span + (v1 * 2.0 * y_span)

    x_axis = np.linspace(x0, x1, max(1, out_w), dtype=np.float32)
    y_axis = np.linspace(y0, y1, max(1, out_h), dtype=np.float32)
    gx, gy = np.meshgrid(x_axis, y_axis, indexing="ij")
    features, _ = _expand_spatial_xy(gx, gy, use_fourier, num_freqs)
    return features


def build_time_labels(
    use_fourier: bool, time_freqs: int
) -> Tuple[str, ...]:
    """
    Returns graph input labels for raw or periodic Fourier time encoding.
    """
    if not use_fourier:
        return ("T",)

    labels: List[str] = []
    for freq_idx in range(max(1, time_freqs)):
        tag = str(freq_idx + 1)
        labels.extend([f"ST{tag}", f"CT{tag}"])
    return tuple(labels)


def encode_time_array(
    t_values: FloatArray, use_fourier: bool, time_freqs: int
) -> FloatArray:
    """
    Encodes normalized loop timestamps [0, 1) as raw [-1, 1) or unit waves.
    """
    t_col = t_values.reshape(-1, 1).astype(np.float32, copy=False)
    if not use_fourier:
        return (t_col * np.float32(2.0)) - np.float32(1.0)

    cols: List[FloatArray] = []
    for freq_idx in range(max(1, time_freqs)):
        scale = np.float32((2**freq_idx) * 2.0 * np.pi)
        cols.append(np.sin(t_col * scale))
        cols.append(np.cos(t_col * scale))

    return np.hstack(cols).astype(np.float32, copy=False)


def combine_spatial_and_time(
    spatial_features: FloatArray,
    time_scalar: float,
    use_fourier: bool,
    time_freqs: int,
) -> FloatArray:
    """
    Appends encoded scalar timestamp to every row of spatial_features.
    """
    t_arr = np.array([time_scalar], dtype=np.float32)
    t_vec = encode_time_array(t_arr, use_fourier, time_freqs)
    t_tiled = np.broadcast_to(
        t_vec, (len(spatial_features), t_vec.shape[1])
    )
    combined = np.hstack((spatial_features, t_tiled))
    return combined.astype(np.float32, copy=False)


def _expand_spatial_xy(
    gx: FloatArray, gy: FloatArray, use_fourier: bool, num_freqs: int
) -> Tuple[FloatArray, Tuple[str, ...]]:
    """
    Flattens meshgrid (gx, gy) and appends optional Fourier harmonics.
    """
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
