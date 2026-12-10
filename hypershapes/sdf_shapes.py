"""
Vectorized 4D rotations and Signed Distance Field (SDF) edge-frame math.
"""

import numpy as np

from neural_network.layers import FloatArray

TESSERACT_EXTENT: float = 0.55


def build_4d_eval_coords(grid_res: int, w_res: int = 11) -> FloatArray:
    """
    Generates a (N, 4) 4D evaluation grid aligned to TESSERACT_EXTENT.
    """
    res_xyz = max(8, int(grid_res))
    res_w = max(3, int(w_res))
    span_xyz = _compute_aligned_span(res_xyz, TESSERACT_EXTENT)
    span_w = _compute_aligned_span(res_w, TESSERACT_EXTENT)

    axis_xyz = np.linspace(-span_xyz, span_xyz, res_xyz, dtype=np.float32)
    axis_w = np.linspace(-span_w, span_w, res_w, dtype=np.float32)
    gx, gy, gz, gw = np.meshgrid(
        axis_xyz, axis_xyz, axis_xyz, axis_w, indexing="ij"
    )
    return np.column_stack(
        (gx.ravel(), gy.ravel(), gz.ravel(), gw.ravel())
    ).astype(np.float32, copy=False)


def rotate_4d_points(
    coords_4d: FloatArray,
    xw_angle: float,
    yw_angle: float,
) -> FloatArray:
    """
    Rotates (N, 4) points in the XW and YW 4D hyperplanes.
    """
    x = coords_4d[:, 0]
    y = coords_4d[:, 1]
    z = coords_4d[:, 2]
    w = coords_4d[:, 3]

    if xw_angle != 0.0:
        cx = np.float32(np.cos(xw_angle))
        sx = np.float32(np.sin(xw_angle))
        nx = (x * cx) - (w * sx)
        nw = (x * sx) + (w * cx)
        x, w = nx, nw

    if yw_angle != 0.0:
        cy = np.float32(np.cos(yw_angle))
        sy = np.float32(np.sin(yw_angle))
        ny = (y * cy) - (w * sy)
        nw = (y * sy) + (w * cy)
        y, w = ny, nw

    return np.column_stack((x, y, z, w)).astype(np.float32, copy=False)


def tesseract_frame_sdf(
    coords_4d: FloatArray,
    extent: float = TESSERACT_EXTENT,
    thickness: float = 0.0,
) -> FloatArray:
    """
    Computes exact 4D Tesseract edge-frame SDF (edges and vertices only).
    """
    b = np.float32(extent)
    e = np.float32(thickness)
    p = np.abs(coords_4d) - b
    q = np.abs(p + e) - e

    best_dist: FloatArray = np.full(
        len(coords_4d), np.float32(1e6), dtype=np.float32
    )
    for axis in range(4):
        vec = q.copy()
        vec[:, axis] = p[:, axis]
        outside = np.linalg.norm(np.maximum(vec, np.float32(0.0)), axis=1)
        inside = np.minimum(np.max(vec, axis=1), np.float32(0.0))
        axis_dist = outside + inside
        best_dist = np.minimum(best_dist, axis_dist)

    return best_dist.reshape(-1, 1).astype(np.float32, copy=False)


def _compute_aligned_span(res: int, extent: float) -> float:
    """
    Computes grid outer bound so +/-extent lands on an exact grid tick.
    """
    if res <= 6:
        return extent * 1.35
    return extent * float(res - 1) / float(res - 5)
