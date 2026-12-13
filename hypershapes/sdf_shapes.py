"""
Vectorized 4D rotations, polytope wireframes, and 4D SDF shape registry.
"""

from dataclasses import dataclass
from itertools import product
from typing import Callable, List, Tuple

import numpy as np

from neural_network.layers import FloatArray

TESSERACT_EXTENT: float = 0.55

Point4D = Tuple[float, float, float, float]
SdfCallable = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class ShapeSpec:
    """
    Metadata and SDF evaluator for one selectable 4D hypershape.
    """

    name: str
    sdf_fn: SdfCallable
    probe_point: Point4D
    threshold_scale: float = 1.0
    default_zoom: float = 1.0
    vertices: Tuple[Point4D, ...] = ()


def build_4d_eval_coords(
    grid_res: int,
    w_res: int = 11,
    max_abs_coord: float = 0.72,
    max_radius: float = 1.22,
) -> FloatArray:
    """
    Generates a pruned (N, 4) 4D evaluation grid aligned to TESSERACT_EXTENT.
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
    coords = np.column_stack(
        (gx.ravel(), gy.ravel(), gz.ravel(), gw.ravel())
    ).astype(np.float32, copy=False)

    box_mask = np.max(np.abs(coords), axis=1) <= np.float32(max_abs_coord)
    rad_sq = np.sum(coords * coords, axis=1)
    sphere_mask = rad_sq <= np.float32(max_radius * max_radius)
    return coords[box_mask & sphere_mask]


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


def segments_4d_sdf(
    coords_4d: FloatArray,
    seg_starts: FloatArray,
    seg_ends: FloatArray,
) -> FloatArray:
    """
    Computes minimum Euclidean distance from (N, 4) points to 4D edges.
    """
    best_dist: FloatArray = np.full(
        len(coords_4d), np.float32(1e6), dtype=np.float32
    )
    zero = np.float32(0.0)
    one = np.float32(1.0)

    for idx in range(len(seg_starts)):
        a = seg_starts[idx]
        ab = seg_ends[idx] - a
        ab_sq = np.float32(max(1e-8, float(np.dot(ab, ab))))
        ap = coords_4d - a
        t = np.clip(np.dot(ap, ab) / ab_sq, zero, one)
        proj = ap - (t[:, np.newaxis] * ab)
        dist = np.linalg.norm(proj, axis=1)
        best_dist = np.minimum(best_dist, dist)

    return best_dist.reshape(-1, 1).astype(np.float32, copy=False)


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


def sixteen_cell_frame_sdf(coords_4d: FloatArray) -> FloatArray:
    """
    Computes exact 4D 16-Cell (orthoplex) edge-frame SDF (24 edges).
    """
    return segments_4d_sdf(
        coords_4d, _SIXTEEN_CELL_STARTS, _SIXTEEN_CELL_ENDS
    )


def five_cell_frame_sdf(coords_4d: FloatArray) -> FloatArray:
    """
    Computes exact 4D 5-Cell (pentachoron) edge-frame SDF (10 edges).
    """
    return segments_4d_sdf(coords_4d, _FIVE_CELL_STARTS, _FIVE_CELL_ENDS)


def clifford_torus_sdf(
    coords_4d: FloatArray, radius: float = 0.45
) -> FloatArray:
    """
    Computes 4D Clifford Torus ridge SDF in the XY x ZW product plane.
    """
    r_val = np.float32(radius)
    r_xy = np.hypot(coords_4d[:, 0], coords_4d[:, 1])
    r_zw = np.hypot(coords_4d[:, 2], coords_4d[:, 3])
    dist = np.hypot(r_xy - r_val, r_zw - r_val)
    return dist.reshape(-1, 1).astype(np.float32, copy=False)


def duocylinder_sdf(
    coords_4d: FloatArray, radius: float = TESSERACT_EXTENT
) -> FloatArray:
    """
    Computes SDF to 8 interlocking orthogonal circles on a Duocylinder.
    """
    r_val = np.float32(radius)
    x = coords_4d[:, 0]
    y = coords_4d[:, 1]
    z = coords_4d[:, 2]
    w = coords_4d[:, 3]

    r_xy_err = np.hypot(x, y) - r_val
    r_zw_err = np.hypot(z, w) - r_val

    xy_anchor = np.minimum(
        (np.abs(x) - r_val) ** 2 + (y * y),
        (x * x) + (np.abs(y) - r_val) ** 2,
    )
    zw_anchor = np.minimum(
        (np.abs(z) - r_val) ** 2 + (w * w),
        (z * z) + (np.abs(w) - r_val) ** 2,
    )

    dist_sq = np.minimum(
        xy_anchor + (r_zw_err * r_zw_err),
        zw_anchor + (r_xy_err * r_xy_err),
    )
    return np.sqrt(dist_sq).reshape(-1, 1).astype(np.float32, copy=False)


def hypersphere_cage_sdf(
    coords_4d: FloatArray, radius: float = 0.58
) -> FloatArray:
    """
    Computes SDF to 6 orthogonal great-circle rings on a 4D 3-sphere.
    """
    r_val = np.float32(radius)
    d_sphere = np.linalg.norm(coords_4d, axis=1) - r_val
    d_sq = d_sphere * d_sphere

    best_sq: FloatArray = np.full(
        len(coords_4d), np.float32(1e6), dtype=np.float32
    )
    for c_axis, d_axis in _CAGE_ZERO_PAIRS:
        ring_sq = (
            d_sq
            + (coords_4d[:, c_axis] * coords_4d[:, c_axis])
            + (coords_4d[:, d_axis] * coords_4d[:, d_axis])
        )
        best_sq = np.minimum(best_sq, ring_sq)

    return np.sqrt(best_sq).reshape(-1, 1).astype(np.float32, copy=False)


def _compute_aligned_span(res: int, extent: float) -> float:
    """
    Computes grid outer bound so +/-extent lands on an exact grid tick.
    """
    if res <= 6:
        return extent * 1.35
    return extent * float(res - 1) / float(res - 5)


def _build_tesseract_vertices(
    extent: float = TESSERACT_EXTENT,
) -> Tuple[Point4D, ...]:
    """
    Builds the 16 corner vertices of the 4D Tesseract.
    """
    e = float(extent)
    return tuple(product((-e, e), repeat=4))


def _build_sixteen_cell_vertices(
    radius: float = TESSERACT_EXTENT,
) -> Tuple[Point4D, ...]:
    """
    Builds the 8 axis-aligned vertices of the 4D 16-Cell.
    """
    r = float(radius)
    return (
        (r, 0.0, 0.0, 0.0),
        (-r, 0.0, 0.0, 0.0),
        (0.0, r, 0.0, 0.0),
        (0.0, -r, 0.0, 0.0),
        (0.0, 0.0, r, 0.0),
        (0.0, 0.0, -r, 0.0),
        (0.0, 0.0, 0.0, r),
        (0.0, 0.0, 0.0, -r),
    )


def _build_sixteen_cell_segments(
    verts: Tuple[Point4D, ...],
) -> Tuple[FloatArray, FloatArray]:
    """
    Builds start and end (24, 4) arrays for 16-Cell wireframe edges.
    """
    starts: List[Point4D] = []
    ends: List[Point4D] = []
    for i in range(len(verts)):
        for j in range(i + 1, len(verts)):
            if i // 2 == j // 2:
                continue
            starts.append(verts[i])
            ends.append(verts[j])

    return (
        np.array(starts, dtype=np.float32),
        np.array(ends, dtype=np.float32),
    )


def _build_five_cell_vertices(radius: float = 0.62) -> Tuple[Point4D, ...]:
    """
    Builds the 5 vertices of the regular 4D 5-Cell simplex.
    """
    s15_4 = float(np.sqrt(15.0) / 4.0)
    s15_12 = float(np.sqrt(15.0) / 12.0)
    s30_6 = float(np.sqrt(30.0) / 6.0)
    s30_12 = float(np.sqrt(30.0) / 12.0)
    s10_4 = float(np.sqrt(10.0) / 4.0)

    unit_verts: Tuple[Point4D, ...] = (
        (0.0, 0.0, 0.0, 1.0),
        (s15_4, 0.0, 0.0, -0.25),
        (-s15_12, s30_6, 0.0, -0.25),
        (-s15_12, -s30_12, s10_4, -0.25),
        (-s15_12, -s30_12, -s10_4, -0.25),
    )
    return tuple(
        (vx * radius, vy * radius, vz * radius, vw * radius)
        for vx, vy, vz, vw in unit_verts
    )


def _build_five_cell_segments(
    verts: Tuple[Point4D, ...],
) -> Tuple[FloatArray, FloatArray]:
    """
    Builds start and end (10, 4) arrays for regular 5-Cell edges.
    """
    starts: List[Point4D] = []
    ends: List[Point4D] = []
    for i in range(len(verts)):
        for j in range(i + 1, len(verts)):
            starts.append(verts[i])
            ends.append(verts[j])

    return (
        np.array(starts, dtype=np.float32),
        np.array(ends, dtype=np.float32),
    )


_TESSERACT_VERTS = _build_tesseract_vertices()
_SIXTEEN_CELL_VERTS = _build_sixteen_cell_vertices()
_FIVE_CELL_VERTS = _build_five_cell_vertices()

_SIXTEEN_CELL_STARTS, _SIXTEEN_CELL_ENDS = _build_sixteen_cell_segments(
    _SIXTEEN_CELL_VERTS
)
_FIVE_CELL_STARTS, _FIVE_CELL_ENDS = _build_five_cell_segments(
    _FIVE_CELL_VERTS
)

_CAGE_ZERO_PAIRS: Tuple[Tuple[int, int], ...] = (
    (2, 3),
    (1, 3),
    (1, 2),
    (0, 3),
    (0, 2),
    (0, 1),
)

HYPERSHAPES: Tuple[ShapeSpec, ...] = (
    ShapeSpec(
        name="Tesseract 4D Frame",
        sdf_fn=tesseract_frame_sdf,
        probe_point=(0.55, 0.55, 0.55, 0.55),
        threshold_scale=1.0,
        default_zoom=1.0,
        vertices=_TESSERACT_VERTS,
    ),
    ShapeSpec(
        name="16-Cell 4D Frame",
        sdf_fn=sixteen_cell_frame_sdf,
        probe_point=(0.55, 0.0, 0.0, 0.0),
        threshold_scale=0.78,
        default_zoom=2.15,
        vertices=_SIXTEEN_CELL_VERTS,
    ),
    ShapeSpec(
        name="5-Cell 4D Frame",
        sdf_fn=five_cell_frame_sdf,
        probe_point=(0.0, 0.0, 0.0, 0.62),
        threshold_scale=0.88,
        default_zoom=1.80,
        vertices=_FIVE_CELL_VERTS,
    ),
    ShapeSpec(
        name="Clifford Torus 4D",
        sdf_fn=clifford_torus_sdf,
        probe_point=(0.45, 0.0, 0.45, 0.0),
        threshold_scale=0.95,
        default_zoom=1.55,
    ),
    ShapeSpec(
        name="Duocylinder 4D",
        sdf_fn=duocylinder_sdf,
        probe_point=(0.55, 0.0, 0.55, 0.0),
        threshold_scale=1.0,
        default_zoom=1.55,
    ),
    ShapeSpec(
        name="Hypersphere Cage 4D",
        sdf_fn=hypersphere_cage_sdf,
        probe_point=(0.58, 0.0, 0.0, 0.0),
        threshold_scale=1.0,
        default_zoom=1.75,
    ),
)
