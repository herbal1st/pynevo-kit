"""
Vectorized 4D-to-3D-to-2D perspective point-cloud renderer for 4D SDFs.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
import pygame

import config
from hypershapes.sdf_shapes import rotate_4d_points
from neural_network.layers import FloatArray

_W_CAM_DIST: float = 2.2
_W_PERSP_SCALE: float = 1.65
_Z_CAM_DIST: float = 2.6
_FOV_SCALE: float = 2.00

Point4D = Tuple[float, float, float, float]


def render_4d_point_cloud(
    surface: pygame.Surface,
    coords_4d: FloatArray,
    sdf_values: FloatArray,
    xw_angle: float,
    yw_angle: float,
    yaw: float,
    pitch: float,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    radius: int = 1,
    threshold: float = 0.04,
    min_points: int = 0,
    vertices: Optional[Sequence[Point4D]] = None,
    vertex_radius: float = 0.085,
    vertex_point_radius: int = 2,
) -> None:
    """
    Rotates near-surface 4D points, projects 4D->3D->2D, and depth-shades.
    """
    abs_sdf = np.abs(sdf_values.reshape(-1))
    sel = _select_surface_indices(abs_sdf, threshold, min_points)
    if len(sel) == 0:
        surface.fill(config.COLOR_BG)
        return

    sel_coords = coords_4d[sel]
    is_vertex = _mark_vertex_points(sel_coords, vertices, vertex_radius)
    pts_4d = rotate_4d_points(sel_coords, xw_angle, yw_angle)
    dists = abs_sdf[sel]

    w_cam = _W_CAM_DIST - pts_4d[:, 3]
    valid_4d = w_cam > 0.25
    if not np.any(valid_4d):
        surface.fill(config.COLOR_BG)
        return

    pts_4d = pts_4d[valid_4d]
    dists = dists[valid_4d]
    is_vertex = is_vertex[valid_4d]
    scale_4d = _W_PERSP_SCALE / w_cam[valid_4d]
    pts_3d = pts_4d[:, :3] * scale_4d[:, np.newaxis]

    rx, ry, rz = _rotate_3d(pts_3d, yaw, pitch)
    z_cam = _Z_CAM_DIST - rz
    valid_3d = z_cam > 0.25
    if not np.any(valid_3d):
        surface.fill(config.COLOR_BG)
        return

    rx = rx[valid_3d]
    ry = ry[valid_3d]
    rz = rz[valid_3d]
    z_cam = z_cam[valid_3d]
    dists = dists[valid_3d]
    is_vertex = is_vertex[valid_3d]

    order = np.argsort(rz)
    rx = rx[order]
    ry = ry[order]
    rz = rz[order]
    z_cam = z_cam[order]
    dists = dists[order]
    is_vertex = is_vertex[order]

    w, h = surface.get_size()
    half_w = (0.5 + pan_x) * w
    half_h = (0.5 + pan_y) * h
    scale_px = min(w, h) * 0.5 * _FOV_SCALE * max(0.25, zoom)

    px_arr = (half_w + (rx / z_cam) * scale_px).astype(np.int32)
    py_arr = (half_h - (ry / z_cam) * scale_px).astype(np.int32)
    colors = _compute_point_colors(rz, dists, threshold, is_vertex)

    pt_radius = max(1, int(radius))
    v_radius = max(pt_radius, int(vertex_point_radius))
    if pt_radius == 1:
        _blit_fast_dots(surface, w, h, px_arr, py_arr, colors)
        if (
            v_radius > 1
            and config.COLOR_HYPER_VERTEX is not None
            and np.any(is_vertex)
        ):
            _draw_vertex_highlights(
                surface, w, h, px_arr, py_arr, is_vertex, v_radius
            )
        return

    surface.fill(config.COLOR_BG)
    in_bounds = (px_arr >= 0) & (px_arr < w) & (py_arr >= 0) & (py_arr < h)
    px_vis = px_arr[in_bounds]
    py_vis = py_arr[in_bounds]
    col_vis = colors[in_bounds]
    vert_vis = is_vertex[in_bounds]

    for idx in range(len(px_vis)):
        c = (
            int(col_vis[idx, 0]),
            int(col_vis[idx, 1]),
            int(col_vis[idx, 2]),
        )
        r_px = (
            v_radius
            if (vert_vis[idx] and config.COLOR_HYPER_VERTEX is not None)
            else pt_radius
        )
        pygame.draw.circle(
            surface, c, (int(px_vis[idx]), int(py_vis[idx])), r_px
        )


def _select_surface_indices(
    abs_sdf: FloatArray, threshold: float, min_points: int
) -> NDArray[np.intp]:
    """
    Returns indices within threshold, or closest min_points if sparser.
    """
    indices = np.flatnonzero(abs_sdf < np.float32(threshold))
    if len(indices) >= min_points or min_points <= 0 or len(abs_sdf) == 0:
        return indices

    k = min(min_points, len(abs_sdf))
    if k == len(abs_sdf):
        return np.arange(k, dtype=np.intp)
    return np.argpartition(abs_sdf, k - 1)[:k]


def _mark_vertex_points(
    coords_4d: FloatArray,
    vertices: Optional[Sequence[Point4D]],
    vertex_radius: float,
) -> NDArray[np.bool_]:
    """
    Marks surface points lying within vertex_radius of a shape vertex.
    """
    if (
        config.COLOR_HYPER_VERTEX is None
        or not vertices
        or vertex_radius <= 0.0
    ):
        return np.zeros(len(coords_4d), dtype=np.bool_)

    verts_arr = np.array(vertices, dtype=np.float32)
    diff = coords_4d[:, np.newaxis, :] - verts_arr[np.newaxis, :, :]
    dist_sq = np.sum(diff * diff, axis=2)
    min_dist_sq = np.min(dist_sq, axis=1)
    return min_dist_sq <= np.float32(vertex_radius * vertex_radius)


def _rotate_3d(
    pts: FloatArray, yaw: float, pitch: float
) -> Tuple[FloatArray, FloatArray, FloatArray]:
    """
    Rotates (N, 3) points by yaw (Y-axis) then pitch (X-axis).
    """
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]

    cy = np.float32(np.cos(yaw))
    sy = np.float32(np.sin(yaw))
    x1 = (x * cy) + (z * sy)
    z1 = (-x * sy) + (z * cy)

    cp = np.float32(np.cos(pitch))
    sp = np.float32(np.sin(pitch))
    y2 = (y * cp) - (z1 * sp)
    z2 = (y * sp) + (z1 * cp)
    return x1, y2, z2


def _compute_point_colors(
    rz: FloatArray,
    dists: FloatArray,
    threshold: float,
    is_vertex: NDArray[np.bool_],
) -> NDArray[np.uint8]:
    """
    Vectorizes depth shading and optional constant color for vertices.
    """
    depth_t = np.clip((rz + np.float32(1.1)) / np.float32(2.2), 0.0, 1.0)
    prox_t = np.maximum(
        np.float32(0.40),
        np.float32(1.0)
        - (dists / np.float32(max(1e-4, threshold))) * np.float32(0.35),
    )

    neg = np.array(config.COLOR_NODE_NEG, dtype=np.float32)
    act = np.array(config.COLOR_NODE_ACTIVE, dtype=np.float32)
    rgb = (
        neg + depth_t[:, np.newaxis] * (act - neg)
    ) * prox_t[:, np.newaxis]

    if config.COLOR_HYPER_VERTEX is not None and np.any(is_vertex):
        rgb[is_vertex] = np.array(
            config.COLOR_HYPER_VERTEX, dtype=np.float32
        )

    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _blit_fast_dots(
    surface: pygame.Surface,
    w: int,
    h: int,
    px_arr: NDArray[np.int32],
    py_arr: NDArray[np.int32],
    colors: NDArray[np.uint8],
) -> None:
    """
    Stamps 2x2 pixel dots into a uint8 buffer and blits in one pass.
    """
    buf = np.empty((w, h, 3), dtype=np.uint8)
    buf[:, :] = config.COLOR_BG

    in_bounds = (
        (px_arr >= 0) & (px_arr < w - 1) & (py_arr >= 0) & (py_arr < h - 1)
    )
    px = px_arr[in_bounds]
    py = py_arr[in_bounds]
    cols = colors[in_bounds]

    buf[px, py] = cols
    buf[px + 1, py] = cols
    buf[px, py + 1] = cols
    buf[px + 1, py + 1] = cols
    pygame.surfarray.blit_array(surface, buf)


def _draw_vertex_highlights(
    surface: pygame.Surface,
    w: int,
    h: int,
    px_arr: NDArray[np.int32],
    py_arr: NDArray[np.int32],
    is_vertex: NDArray[np.bool_],
    v_radius: int,
) -> None:
    """
    Draws enlarged circles for highlighted polytope vertex points.
    """
    if config.COLOR_HYPER_VERTEX is None:
        return

    color = config.COLOR_HYPER_VERTEX
    in_bounds = (
        is_vertex
        & (px_arr >= 0)
        & (px_arr < w)
        & (py_arr >= 0)
        & (py_arr < h)
    )
    for idx in np.flatnonzero(in_bounds):
        pygame.draw.circle(
            surface, color, (int(px_arr[idx]), int(py_arr[idx])), v_radius
        )
