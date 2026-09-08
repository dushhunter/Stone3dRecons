#!/usr/bin/env python3
"""Reconstruct a stitched segmented stone surface from sparse depth maps.

This copy of 3dcons.py keeps the same segmentation and sequential registration,
then builds the final surface by blending overlap between consecutive
full-resolution per-frame stone clouds (unique regions kept as-is). The
watertight TSDF solid is off by default; pass --also_watertight to still produce it.

Original 3dcons.py pipeline notes:

Self-contained script that takes metric depth .npy files captured at unknown
rotation angles on a turntable setup, segments the stone from the flat surface,
registers views, and produces a watertight mesh with volume measurement.

Pipeline:
  1. Load .npy depth files + camera intrinsics.
  2. Per-frame: RANSAC floor plane detection in camera coordinates.
  3. Per-frame: Auto-segment stone as the largest above-floor cluster (DBSCAN),
     then prune silhouette mixed pixels and sparse flyers from the mask.
     Intermediate stone/scene/removed point clouds are written as .ply under
     <output_dir>/segmentation_ply/.
  4. Per-frame: Build floor-up transform (floor -> Y=0, normal -> +Y).
     This reduces 6-DOF pose to 1-DOF yaw per frame.
  5. Pairwise yaw sweep + multi-stage point-to-plane ICP (yaw-snapped).
  6. All-pairs pose-graph optimization with iterative refinement.
  7. TSDF volumetric fusion with auto-derived stone masks.
  8. Watertight closure (default): per-loop flat-base closure of the real (curved)
     TSDF surface, with a rounded base rim (Taubin smoothing + repair) and a hard
     time-bounded MeshFix repair; if that cannot be made watertight in time (e.g.
     a pathologically fragmented TSDF from weak registration), fall back to a
     height-field extrusion that is watertight/manifold by construction. A
     turntable cylindrical shape prior - a robust radius envelope r(phi, y) about
     the rotation axis, gap-filled over angle/height, watertight by construction
     and robust to sparse/uneven/occluded views - is available opt-in via
     --shape_prior (fallback = use when flat-closure is not watertight, always =
     force it as primary; it is rounder/less shape-faithful than flat-closure on
     good turntable captures, so it is off by default).
  9. Volume computation (mm^3) from the watertight mesh, previews, and report.

Flip-merge mode (--flip_dir):
  When a second set of depth maps is captured with the stone flipped upside-down,
  both orientations are reconstructed independently, then merged:
  - Bottom half is rotated 180 degrees about X-axis
  - ICP aligns overlapping side regions
  - Poisson reconstruction on merged point cloud gives full coverage
  - No cap needed; volume computed from the complete closed mesh.

  Expected input for --flip_dir:
  - Same directory structure as --depth_dir (*.npy depth files)
  - Same camera intrinsics (same physical camera setup)
  - Stone placed upside-down on the turntable
  - Similar number of views (e.g., 18 rotations)

Real-image workflow (stone rotated by hand on a flat surface, unknown angles):
  1. Capture ~24 photos around the stone (rotate it about the vertical axis).
  2. Generate metric depth with the real-inference config, which plane-anchors
     the scale and cleans the silhouette:
         python3 test_simple_SQL_config.py ./configs/infer_real_args.txt
     Set --ref_plane_depth in that config to the measured camera-to-surface
     distance (metres) so the .npy depth is truly metric.
  3. Reconstruct, passing the real camera intrinsics in pixels:
         python3 reconstruct_stone_mesh.py \
             --depth_dir <photos>/npy \
             --fx <px> --fy <px> --cx <px> --cy <px> \
             [--max_dim 1024]
     Depth resolution is auto-detected from the .npy; --max_dim keeps large
     photos tractable. The rotation angle is NOT needed (blind yaw registration).

Dependencies: numpy, open3d (>=0.18), scipy, matplotlib, pillow
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

os.environ.setdefault("OPEN3D_DISABLE_WEB_VISUALIZER", "1")

import open3d as o3d

try:
    import pymeshfix as _pymeshfix
    _HAS_PYMESHFIX = True
except Exception:
    _pymeshfix = None
    _HAS_PYMESHFIX = False

LOG = logging.getLogger("stone_mesh")


def _pymeshfix_worker(v, f, joincomp, remove_smallest_components, q):
    """Subprocess worker: run MeshFix and push (verts, faces) into the queue.

    Runs in its own process so a pathologically fragmented mesh (which can make
    MeshFix grind for minutes) can be hard-terminated on timeout by the parent.
    """
    try:
        import pymeshfix
        v2, f2 = pymeshfix.clean_from_arrays(
            np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int32),
            verbose=False, joincomp=joincomp,
            remove_smallest_components=remove_smallest_components)
        q.put((np.asarray(v2, dtype=np.float64), np.asarray(f2, dtype=np.int32)))
    except Exception as e:  # pragma: no cover - reported to parent as None
        q.put(("error", str(e)))


def _pymeshfix_repair(
    mesh: "o3d.geometry.TriangleMesh",
    joincomp: bool = False,
    remove_smallest_components: bool = True,
    timeout_s: float = 90.0,
) -> "o3d.geometry.TriangleMesh":
    """Repair a nearly-closed mesh into a watertight 2-manifold via MeshFix.

    MeshFix runs in a subprocess with a hard wall-clock ``timeout_s`` so a
    pathologically fragmented input (hundreds of boundary loops) can never hang
    the pipeline; on timeout/failure the original mesh is returned unchanged and
    the caller falls back to the guaranteed closure. By default operates on a
    single connected component (remove_smallest_components) so it stays fast.

    Windows has no "fork", so "spawn" is used there; spawn re-imports this module
    in the child (guarded by __main__), which costs several seconds, so the
    timeout is extended to keep the budget for MeshFix itself.
    """
    if not _HAS_PYMESHFIX or len(mesh.triangles) == 0:
        return mesh
    import multiprocessing as mp

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.triangles, dtype=np.int32)
    ctx = None
    for method in ("fork", "spawn"):
        try:
            ctx = mp.get_context(method)
            if method == "spawn":
                timeout_s += 60.0  # child re-imports numpy/open3d before starting
            break
        except ValueError:
            continue
    if ctx is None:
        LOG.warning("No usable multiprocessing context; skipping MeshFix repair.")
        return mesh
    q = ctx.Queue()
    p = ctx.Process(target=_pymeshfix_worker,
                    args=(v, f, joincomp, remove_smallest_components, q))
    p.start()
    result = None
    try:
        result = q.get(timeout=timeout_s)
    except Exception:
        LOG.warning("pymeshfix timed out after %.0fs; skipping this repair.", timeout_s)
    finally:
        if p.is_alive():
            p.terminate()
        p.join(timeout=5)
        if p.is_alive():  # pragma: no cover - defensive
            try:
                p.kill()
            except Exception:
                pass

    if result is None or (isinstance(result[0], str) and result[0] == "error"):
        if result is not None:
            LOG.warning("pymeshfix repair failed: %s", result[1])
        return mesh
    v2, f2 = result
    if len(v2) < 4 or len(f2) < 4:
        return mesh
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(np.asarray(v2, dtype=np.float64))
    out.triangles = o3d.utility.Vector3iVector(np.asarray(f2, dtype=np.int32))
    out.remove_duplicated_vertices()
    out.remove_degenerate_triangles()
    out.remove_unreferenced_vertices()
    out.compute_vertex_normals()
    return out


def _repair_to_watertight(
    mesh: "o3d.geometry.TriangleMesh",
) -> "o3d.geometry.TriangleMesh":
    """Best-effort robust repair of a nearly-closed mesh to a watertight solid.

    Tries several MeshFix strategies (direct, after a keep-largest +
    remove-non-manifold-edges cleanup, and with component joining) and returns
    the first watertight result, else the closest attempt.
    """
    if mesh.is_watertight():
        return mesh

    def _ok(cand):
        return cand is not mesh and len(cand.triangles) >= 4 and cand.is_watertight()

    # Attempt 1: direct MeshFix on the largest component (fast).
    cand = _pymeshfix_repair(mesh)
    if _ok(cand):
        return cand

    # Attempt 2: MeshFix after a keep-largest + remove-non-manifold cleanup.
    try:
        cleaned = o3d.geometry.TriangleMesh(mesh)
        cleaned.remove_non_manifold_edges()
        cleaned.remove_degenerate_triangles()
        cleaned.remove_unreferenced_vertices()
        cleaned = keep_largest_component(cleaned)
        cand = _pymeshfix_repair(cleaned)
        if _ok(cand):
            return cand
    except Exception as e:
        LOG.warning("Cleanup before repair failed: %s", e)

    # NOTE: the joincomp=True MeshFix variant is intentionally NOT used here; it
    # can take several minutes on fragmented meshes. If both attempts fail, the
    # caller falls back to the guaranteed height-field closure.
    return mesh


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def to_o3d(self) -> o3d.camera.PinholeCameraIntrinsic:
        return o3d.camera.PinholeCameraIntrinsic(
            self.width, self.height, self.fx, self.fy, self.cx, self.cy
        )


@dataclass
class Frame:
    index: int
    depth: np.ndarray   # float32, (H, W), metres
    mask: np.ndarray    # bool, (H, W) - stone pixels
    color: np.ndarray   # uint8, (H, W, 3)
    name: str = ""      # source .npy stem (for intermediate exports)
    raw_mask: Optional[np.ndarray] = None  # pre-pruning mask (debug exports)


@dataclass
class FloorFit:
    normal: np.ndarray  # unit normal pointing toward camera
    d: float            # plane offset: n . X + d = 0
    inlier_ratio: float


@dataclass
class PairResult:
    T: np.ndarray       # 4x4 transformation (target <- source)
    fitness: float
    rmse: float
    yaw_margin: float
    yaw_ambiguous: bool
    used_fpfh: bool


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_intrinsics(path: str, sequence: str, width: int, height: int) -> Intrinsics:
    """Parse normalized intrinsics file: sequence fx_norm fy_norm cx_norm cy_norm."""
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5 and parts[0] == sequence:
                fx_n, fy_n, cx_n, cy_n = (float(x) for x in parts[1:5])
                return Intrinsics(
                    width, height,
                    fx=fx_n * width, fy=fy_n * height,
                    cx=cx_n * width, cy=cy_n * height,
                )
    raise ValueError(f"Sequence '{sequence}' not found in {path}")


def list_depth_files(depth_dir: str) -> List[str]:
    if not os.path.isdir(depth_dir):
        raise FileNotFoundError(f"depth_dir does not exist: {depth_dir}")
    files = [
        os.path.join(depth_dir, f)
        for f in sorted(os.listdir(depth_dir))
        if f.lower().endswith(".npy")
    ]
    if not files:
        raise FileNotFoundError(f"No .npy files found in {depth_dir}")
    return files


def detect_depth_size(depth_dir: str) -> Tuple[int, int]:
    """Read the first .npy and return its (H, W) so callers need not hardcode it."""
    files = list_depth_files(depth_dir)
    d = np.load(files[0])
    if d.ndim != 2:
        raise ValueError(f"Depth {files[0]} must be 2D (H, W); got shape {d.shape}")
    return int(d.shape[0]), int(d.shape[1])


def resolve_working_size(src_h: int, src_w: int, max_dim: int) -> Tuple[int, int, float]:
    """Working (H, W, scale) after an optional --max_dim downscale (keeps aspect)."""
    if max_dim and max_dim > 0 and max(src_h, src_w) > max_dim:
        scale = max_dim / float(max(src_h, src_w))
        return int(round(src_h * scale)), int(round(src_w * scale)), scale
    return src_h, src_w, 1.0


def _resize_nearest(depth: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Nearest-neighbour resample (preserves the exact metric depth values)."""
    h, w = depth.shape
    if (h, w) == (new_h, new_w):
        return depth
    ys = np.minimum((np.arange(new_h) * (h / float(new_h))).astype(np.int64), h - 1)
    xs = np.minimum((np.arange(new_w) * (w / float(new_w))).astype(np.int64), w - 1)
    return depth[ys][:, xs]


def load_frames(depth_dir: str, target_size: Tuple[int, int]) -> List[Frame]:
    """Load .npy depth files, resampling (nearest) to target_size if they differ.

    Metric values are preserved by nearest-neighbour resampling; this lets large
    real-camera depth maps be reduced to a tractable working resolution.
    """
    files = list_depth_files(depth_dir)
    LOG.info("Found %d .npy depth files in %s", len(files), depth_dir)
    frames: List[Frame] = []
    H, W = target_size
    for i, path in enumerate(files, start=1):
        depth = np.load(path).astype(np.float32)
        if depth.ndim != 2:
            raise ValueError(f"Depth {path} must be 2D (H, W); got shape {depth.shape}")
        if depth.shape != (H, W):
            depth = _resize_nearest(depth, H, W)
        color = np.full((H, W, 3), 180, dtype=np.uint8)
        mask = np.zeros((H, W), dtype=bool)
        stem = os.path.splitext(os.path.basename(path))[0]
        frames.append(Frame(index=i, depth=depth, mask=mask, color=color, name=stem))
    return frames


# ---------------------------------------------------------------------------
# Backprojection
# ---------------------------------------------------------------------------
def backproject(depth: np.ndarray, K: Intrinsics, stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project depth pixels to 3D points.

    Returns (points_Nx3, flat_pixel_indices) where flat index = y*W + x.
    """
    H, W = depth.shape
    if stride > 1:
        ys, xs = np.meshgrid(
            np.arange(0, H, stride), np.arange(0, W, stride), indexing="ij"
        )
        ys, xs = ys.ravel(), xs.ravel()
    else:
        yy, xx = np.indices((H, W))
        ys, xs = yy.ravel(), xx.ravel()

    zs = depth[ys, xs].astype(np.float64)
    valid = np.isfinite(zs) & (zs > 0)
    ys, xs, zs = ys[valid], xs[valid], zs[valid]
    X = (xs - K.cx) * zs / K.fx
    Y = (ys - K.cy) * zs / K.fy
    pts = np.stack([X, Y, zs], axis=1)
    flat_idx = (ys * W + xs).astype(np.int64)
    return pts, flat_idx


# ---------------------------------------------------------------------------
# Floor detection + stone segmentation
# ---------------------------------------------------------------------------
def make_pcd(pts: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    return pcd


def masked_depth_to_pcd(
    depth: np.ndarray,
    mask: np.ndarray,
    K: Intrinsics,
) -> o3d.geometry.PointCloud:
    """Back-project masked depth pixels to a camera-frame point cloud."""
    ys, xs = np.where(mask)
    zs = depth[ys, xs].astype(np.float64)
    valid_z = np.isfinite(zs) & (zs > 0)
    ys, xs, zs = ys[valid_z], xs[valid_z], zs[valid_z]
    if zs.size == 0:
        return o3d.geometry.PointCloud()
    X = (xs - K.cx) * zs / K.fx
    Y = (ys - K.cy) * zs / K.fy
    return make_pcd(np.stack([X, Y, zs], axis=1))


def _height_colors(heights: np.ndarray) -> np.ndarray:
    """Map heights to RGB in [0, 1] for PLY visualization."""
    h = np.asarray(heights, dtype=np.float64)
    colors = np.full((h.size, 3), 0.55, dtype=np.float64)
    finite = np.isfinite(h)
    if not finite.any():
        return colors
    lo, hi = np.percentile(h[finite], [2, 98])
    t = np.clip((h - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    c0 = np.array([0.45, 0.32, 0.22])
    c1 = np.array([0.92, 0.78, 0.55])
    colors[finite] = (1.0 - t[finite])[:, None] * c0 + t[finite][:, None] * c1
    return colors


def write_segmentation_plys(
    frames: List[Frame],
    floors: List[FloorFit],
    K: Intrinsics,
    out_dir: str,
) -> None:
    """Write per-frame segmented stone point clouds as .ply (camera coordinates).

    Each file is the stone mask back-projected from that view's depth map, before
    voxel downsampling / registration. Also writes a scene cloud with stone
    (warm) vs non-stone valid depth (gray) so the cut can be inspected, plus a
    "_removed" cloud of the points outlier pruning discarded (when available).
    """
    os.makedirs(out_dir, exist_ok=True)
    n_ok = 0
    for f, fl in zip(frames, floors):
        stem = f.name.strip() or f"frame_{f.index:03d}"
        stone = masked_depth_to_pcd(f.depth, f.mask, K)
        if len(stone.points) == 0:
            LOG.warning("Skipping empty segmentation PLY for %s", stem)
            continue
        pts = np.asarray(stone.points)
        heights = pts @ fl.normal + fl.d
        stone.colors = o3d.utility.Vector3dVector(_height_colors(heights))
        stone_path = os.path.join(out_dir, f"{stem}_stone.ply")
        o3d.io.write_point_cloud(stone_path, stone, write_ascii=False)

        valid = np.isfinite(f.depth) & (f.depth > 0)
        scene = masked_depth_to_pcd(f.depth, valid, K)
        if len(scene.points) > 0:
            ys, xs = np.where(valid)
            zs = f.depth[ys, xs].astype(np.float64)
            keep = np.isfinite(zs) & (zs > 0)
            ys, xs = ys[keep], xs[keep]
            colors = np.full((xs.size, 3), 0.62, dtype=np.float64)
            colors[f.mask[ys, xs]] = np.array([0.85, 0.22, 0.18])
            scene.colors = o3d.utility.Vector3dVector(colors)
            scene_path = os.path.join(out_dir, f"{stem}_scene.ply")
            o3d.io.write_point_cloud(scene_path, scene, write_ascii=False)

        if f.raw_mask is not None:
            dropped = f.raw_mask & ~f.mask
            if dropped.any():
                removed = masked_depth_to_pcd(f.depth, dropped, K)
                if len(removed.points) > 0:
                    removed.paint_uniform_color([0.90, 0.20, 0.85])
                    o3d.io.write_point_cloud(
                        os.path.join(out_dir, f"{stem}_removed.ply"),
                        removed, write_ascii=False)
        n_ok += 1
    LOG.info("Wrote %d segmented stone PLYs under %s", n_ok, out_dir)


def fit_floor_plane(pts: np.ndarray, distance_threshold: float = 3e-4,
                    num_iterations: int = 3000) -> Tuple[FloorFit, np.ndarray]:
    """RANSAC plane fit. Returns (FloorFit, inlier_bool_mask)."""
    pcd = make_pcd(pts)
    plane, inliers = pcd.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=3,
        num_iterations=num_iterations,
    )
    a, b, c, d_off = plane
    n = np.array([a, b, c], dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm == 0:
        raise RuntimeError("Degenerate floor plane.")
    n /= norm
    d_off = float(d_off) / norm
    # Ensure normal points toward camera (negative z direction in camera frame)
    if n[2] > 0:
        n = -n
        d_off = -d_off
    inlier_mask = np.zeros(len(pts), dtype=bool)
    inlier_mask[np.asarray(inliers, dtype=np.int64)] = True
    return FloorFit(n, d_off, float(inlier_mask.mean())), inlier_mask


def _refit_plane_svd(pts: np.ndarray) -> Tuple[np.ndarray, float]:
    """Least-squares plane fit (normal, offset d) on a set of points via SVD.

    The plane is {x : n.x + d = 0}. The normal is oriented toward the camera
    (n[2] < 0) to match fit_floor_plane's convention.
    """
    centroid = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - centroid, full_matrices=False)
    n = vh[-1]
    n = n / (np.linalg.norm(n) + 1e-12)
    d = float(-n @ centroid)
    if n[2] > 0:
        n, d = -n, -d
    return n, d


def _largest_voxel_component(pts: np.ndarray, voxel_m: float) -> np.ndarray:
    """Boolean selection of the points in the largest 26-connected voxel blob.

    A cheap stand-in for a second DBSCAN pass: occupied voxels are flood-filled,
    which costs milliseconds on the few thousand voxels a stone surface occupies,
    whereas DBSCAN over ~70k raw points takes minutes.
    """
    if pts.shape[0] == 0:
        return np.zeros(0, dtype=bool)

    keys = np.floor(pts / voxel_m).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    lookup = {(int(k[0]), int(k[1]), int(k[2])): i for i, k in enumerate(uniq)}
    offsets = [(dx, dy, dz)
               for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
               if (dx, dy, dz) != (0, 0, 0)]

    comp = np.full(uniq.shape[0], -1, dtype=np.int64)
    n_comp = 0
    for start in range(uniq.shape[0]):
        if comp[start] >= 0:
            continue
        comp[start] = n_comp
        stack = [start]
        while stack:
            i = stack.pop()
            kx, ky, kz = (int(v) for v in uniq[i])
            for dx, dy, dz in offsets:
                j = lookup.get((kx + dx, ky + dy, kz + dz))
                if j is not None and comp[j] < 0:
                    comp[j] = n_comp
                    stack.append(j)
        n_comp += 1

    if n_comp <= 1:
        return np.ones(pts.shape[0], dtype=bool)
    # Rank components by point count (not voxel count) so a hollow shell of
    # veil voxels cannot outvote the dense surface.
    pts_per_voxel = np.bincount(inv, minlength=uniq.shape[0]).astype(np.float64)
    best = int(np.argmax(np.bincount(comp, weights=pts_per_voxel)))
    return comp[inv] == best


def _drop_floor_islands(
    pts: np.ndarray,
    heights: np.ndarray,
    floor_normal: np.ndarray,
    core_height_m: float = 3.0e-3,
    max_outward_m: float = 4.0e-3,
) -> np.ndarray:
    """Keep low points only if they sit under/near the tall stone core.

    Rim growth crawls along the floor in image space and can attach a detached
    floor patch that is still voxel-connected through a thin skirt. Those
    patches sit far from the core in the floor plane; the real contact band
    (under the stone) does not. High points are never removed here.
    """
    n = np.asarray(floor_normal, dtype=np.float64)
    n = n / (np.linalg.norm(n) + 1e-12)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    a = tmp - n * (tmp @ n)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = np.cross(n, a)
    uv = np.column_stack([pts @ a, pts @ b])

    core = heights >= core_height_m
    if int(core.sum()) < 50:
        return np.ones(pts.shape[0], dtype=bool)

    from scipy.spatial import cKDTree
    dist, _ = cKDTree(uv[core]).query(uv, k=1)
    keep = core | (dist <= max_outward_m)
    return keep


def _remove_small_mask_islands(
    mask: np.ndarray,
    open_iters: int = 2,
    dilate_drop: int = 2,
) -> np.ndarray:
    """Drop small 2D blobs that are only attached by a thin neck.

    A 2-iteration opening breaks one-pixel skirts that still join a floor
    island to the stone. The small opened components are then dilated back
    and subtracted from the *original* mask, so the major stone (including
    its contact band) is not replaced by the eroded opening. If opening
    leaves a single blob, the mask is returned unchanged.
    """
    if not mask.any():
        return mask
    from scipy import ndimage

    def _largest(m: np.ndarray) -> np.ndarray:
        lab, ncc = ndimage.label(m)
        if ncc <= 1:
            return m
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        return lab == int(np.argmax(sizes))

    if open_iters <= 0:
        return _largest(mask)
    struct = np.ones((3, 3), dtype=bool)
    opened = ndimage.binary_opening(mask, structure=struct, iterations=open_iters)
    if not opened.any():
        return _largest(mask)
    labels, n = ndimage.label(opened)
    if n <= 1:
        return _largest(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    best = int(np.argmax(sizes))
    small = (labels > 0) & (labels != best)
    if not small.any():
        return _largest(mask)
    drop = ndimage.binary_dilation(small, structure=struct, iterations=max(1, dilate_drop))
    drop &= mask
    n_drop = int(drop.sum())
    if n_drop <= 0:
        return _largest(mask)
    if n_drop > 0.15 * int(mask.sum()):
        LOG.warning("Small-blob cut would drop %d px (%.0f%%); skipping it.",
                    n_drop, 100.0 * n_drop / max(int(mask.sum()), 1))
        return _largest(mask)
    LOG.info("Removed %d px in %d isolated blob(s) away from the major stone",
             n_drop, n - 1)
    return _largest(mask & ~drop)


def grow_stone_rim(
    mask: np.ndarray,
    above: np.ndarray,
    flat_idx: np.ndarray,
    shape: Tuple[int, int],
    thr_low: float,
    max_iters: int = 25,
) -> np.ndarray:
    """Hysteresis-extend the stone mask down toward its contact with the floor.

    The height cut that keeps the noisy floor out (floor_noise_mult sigma above
    the plane) also slices off the stone's lower rim, leaving the base closure to
    invent a vertical wall from the cut down to the floor. Recover it the way a
    dual-threshold edge detector does: pixels above a *lower* cut are admitted
    only when they are image-connected to the already-selected stone, so the
    scattered floor noise that the lower cut also passes - which is not connected
    to the stone - stays out. Growth is capped, and abandoned entirely if it
    balloons, since runaway growth means the low cut is inside the floor noise.
    """
    from scipy import ndimage
    H, W = shape
    cand = np.zeros(H * W, dtype=bool)
    cand[flat_idx[above >= thr_low]] = True
    grown = ndimage.binary_dilation(
        mask, structure=np.ones((3, 3), dtype=bool), mask=cand.reshape(H, W),
        iterations=max(1, int(max_iters)))

    n0 = int(mask.sum())
    n_add = int(grown.sum()) - n0
    if n_add <= 0:
        return mask
    if n_add > 0.6 * n0:
        LOG.warning("Rim growth would add %d px (%.0f%% of the stone); treating as "
                    "floor bleed and skipping it.", n_add, 100.0 * n_add / max(n0, 1))
        return mask
    LOG.info("Rim growth: +%d px (%.1f%%), mask now reaches %.2f mm above floor",
             n_add, 100.0 * n_add / max(n0, 1), thr_low * 1e3)
    return grown


def prune_stone_mask(
    depth: np.ndarray,
    K: Intrinsics,
    mask: np.ndarray,
    cluster_eps_m: float = 2.0e-3,
    cluster_min_points: int = 30,
    edge_grad_m: float = 6.0e-3,
    sor_neighbors: int = 20,
    sor_std_ratio: float = 2.0,
    radius_min_neighbors: int = 0,
    radius_mult: float = 2.0,
    floor: Optional[FloorFit] = None,
    edge_protect_height_m: float = 3.0e-3,
    island_outward_m: float = 2.0e-3,
    island_core_height_m: float = 3.0e-3,
    blob_open_iters: int = 2,
) -> np.ndarray:
    """Drop silhouette mixed pixels and sparse flyers from a stone mask.

    Monocular depth interpolates across the stone/floor silhouette, so the mask
    picks up pixels whose depth lies between the two surfaces. In 3D those sit
    nowhere near the stone: they are strung out along the viewing ray as a
    low-density veil, sometimes with a detached island floating above the stone.
    They do not register consistently between views and they inflate the fused
    volume, so three complementary cuts remove them while leaving the dense
    surface intact:
      (1) pixels sitting on a depth discontinuity (large 3x3 depth range), which
          is where mixed pixels are manufactured. The stone's lower rim sits on
          a *real* stone/floor jump, so pixels below edge_protect_height_m are
          exempt from this cut (the statistical / connectivity cuts still apply);
      (2) points whose k-NN distance is a statistical outlier, or that have too
          few neighbours inside a fixed radius (density cuts);
      (3) whatever is no longer connected to the dominant cluster;
      (4) low points that lie far outside the tall core's floor-plane footprint
          (detached floor islands that a thin skirt still voxel-connects).
    Each cut is skipped when its parameter is <= 0, and the raw mask is returned
    unchanged if pruning would empty it.
    """
    if not mask.any():
        return mask

    H, W = depth.shape
    keep = mask.copy()
    n0 = int(keep.sum())

    # (1) Mixed pixels: reject anything straddling a depth discontinuity.
    if edge_grad_m > 0:
        from scipy import ndimage
        valid = np.isfinite(depth) & (depth > 0)
        d_max = ndimage.maximum_filter(np.where(valid, depth, -np.inf), size=3)
        d_min = ndimage.minimum_filter(np.where(valid, depth, np.inf), size=3)
        local_range = d_max - d_min
        cut = keep & np.isfinite(local_range) & (local_range <= edge_grad_m)
        # The contact band is a real depth jump (stone vs floor), not mixed-pixel
        # interpolation. Exempting it lets the red mask reach the floor without
        # disabling the veil cut on the rest of the silhouette.
        if floor is not None and edge_protect_height_m > 0:
            ys_k, xs_k = np.where(keep)
            zs_k = depth[ys_k, xs_k].astype(np.float64)
            ok_k = np.isfinite(zs_k) & (zs_k > 0)
            ys_k, xs_k, zs_k = ys_k[ok_k], xs_k[ok_k], zs_k[ok_k]
            if zs_k.size:
                pts_k = np.stack([
                    (xs_k - K.cx) * zs_k / K.fx,
                    (ys_k - K.cy) * zs_k / K.fy,
                    zs_k,
                ], axis=1)
                h_k = pts_k @ floor.normal + floor.d
                protect = np.zeros_like(keep)
                low = h_k < edge_protect_height_m
                protect[ys_k[low], xs_k[low]] = True
                cut = cut | (keep & protect)
        if cut.any():
            keep = cut
        else:
            LOG.warning("Edge-gradient cut removed every stone pixel; skipping it.")

    # (2)+(3) Density and connectivity cuts, in 3D.
    ys, xs = np.where(keep)
    zs = depth[ys, xs].astype(np.float64)
    ok = np.isfinite(zs) & (zs > 0)
    ys, xs, zs = ys[ok], xs[ok], zs[ok]
    if zs.size < cluster_min_points:
        LOG.warning("Only %d stone pixels survive pruning; keeping raw mask.", zs.size)
        return mask

    pts = np.stack([(xs - K.cx) * zs / K.fx, (ys - K.cy) * zs / K.fy, zs], axis=1)
    alive = np.ones(pts.shape[0], dtype=bool)

    def _restrict(sub_keep: np.ndarray) -> None:
        """Fold a boolean selection over the currently-alive points back in."""
        idx_alive = np.where(alive)[0]
        alive[idx_alive[~sub_keep]] = False

    if sor_neighbors > 0 and int(alive.sum()) > sor_neighbors:
        _, idx = make_pcd(pts[alive]).remove_statistical_outlier(
            nb_neighbors=sor_neighbors, std_ratio=sor_std_ratio)
        sub_keep = np.zeros(int(alive.sum()), dtype=bool)
        sub_keep[np.asarray(idx, dtype=np.int64)] = True
        _restrict(sub_keep)

    if radius_min_neighbors > 0 and int(alive.sum()) > radius_min_neighbors:
        _, idx = make_pcd(pts[alive]).remove_radius_outlier(
            nb_points=radius_min_neighbors, radius=radius_mult * cluster_eps_m)
        sub_keep = np.zeros(int(alive.sum()), dtype=bool)
        sub_keep[np.asarray(idx, dtype=np.int64)] = True
        _restrict(sub_keep)

    if int(alive.sum()) >= cluster_min_points:
        _restrict(_largest_voxel_component(pts[alive], 0.5 * cluster_eps_m))

    if (floor is not None and island_outward_m > 0
            and int(alive.sum()) >= cluster_min_points):
        h_alive = pts[alive] @ floor.normal + floor.d
        island_keep = _drop_floor_islands(
            pts[alive], h_alive, floor.normal,
            core_height_m=island_core_height_m,
            max_outward_m=island_outward_m,
        )
        n_drop = int((~island_keep).sum())
        if n_drop:
            _restrict(island_keep)
            LOG.info("Dropped %d detached floor-island px (>%.1f mm from stone core)",
                     n_drop, island_outward_m * 1e3)

    out = np.zeros((H, W), dtype=bool)
    if alive.any():
        out[ys[alive], xs[alive]] = True
    if not out.any():
        LOG.warning("Outlier pruning emptied the stone mask; keeping raw mask.")
        return mask

    n1 = int(out.sum())
    if n1 < 0.4 * n0:
        LOG.warning("Pruning removed %.0f%% of stone pixels (%d -> %d); raise "
                    "--seg_edge_grad_mm / --seg_sor_std if the stone looks truncated.",
                    100.0 * (1.0 - n1 / max(n0, 1)), n0, n1)
    else:
        LOG.info("Pruned stone mask: %d -> %d px (%d outliers removed)",
                 n0, n1, n0 - n1)
    if blob_open_iters > 0:
        out = _remove_small_mask_islands(out, open_iters=blob_open_iters)
    return out


def auto_segment_stone(
    depth: np.ndarray,
    K: Intrinsics,
    stone_height_thresh_m: float = 1.0e-3,
    cluster_eps_m: float = 2.0e-3,
    cluster_min_points: int = 30,
    floor_inlier_min_ratio: float = 0.4,
    max_stone_fraction: float = 0.4,
    border_margin_frac: float = 0.02,
    min_fill: float = 0.15,
    floor_margin_frac: float = 0.06,
    floor_noise_mult: float = 4.0,
    rim_low_mult: float = 1.5,
    rim_grow_px: int = 25,
    rim_min_m: float = 0.15e-3,
    seg_clean: bool = True,
    edge_grad_m: float = 6.0e-3,
    sor_neighbors: int = 20,
    sor_std_ratio: float = 2.0,
    radius_min_neighbors: int = 0,
    radius_mult: float = 2.0,
    edge_protect_height_m: float = 3.0e-3,
    island_outward_m: float = 2.0e-3,
    island_core_height_m: float = 3.0e-3,
    blob_open_iters: int = 2,
    raw_mask_out: Optional[dict] = None,
) -> Tuple[np.ndarray, FloorFit]:
    """Segment stone from flat surface using a border-anchored floor + DBSCAN.

    On raw (non-edge-cleaned) depth the model's floor is slightly curved, so a
    whole-image RANSAC plane can occasionally mis-fit and leave a broad interior
    region reading as "above" the plane. Two hardening steps stop that from being
    mistaken for the stone:
      (1) the floor plane is anchored (least-squares + IRLS) to the border ring,
          which is guaranteed floor because the stone is always framed inside;
          this is deterministic and unaffected by the stone, unlike RANSAC. The
          height cut is then lifted above the floor's own residual noise.
      (2) selection picks the compact, interior cluster and rejects border-hugging
          clusters, instead of just the largest cluster.
    Whole-image RANSAC is retained as a fallback if the border ring is unusable.

    The selected mask is then extended down to the floor contact by
    grow_stone_rim (the strict height cut truncates the stone's lower rim) and
    pruned by prune_stone_mask (unless seg_clean is False) to drop the silhouette
    mixed-pixel veil and sparse flyers. When raw_mask_out is given, the mask
    before pruning is stored under key "mask".

    Returns (stone_pixel_mask [H,W bool], FloorFit).
    """
    H, W = depth.shape
    pts_full, idx_full = backproject(depth, K, stride=1)
    ys_full = idx_full // W
    xs_full = idx_full % W

    # (floor-refit) Anchor the floor plane to the border ring (pure floor).
    fm = max(3, int(round(floor_margin_frac * min(H, W))))
    ring = (ys_full < fm) | (ys_full >= H - fm) | (xs_full < fm) | (xs_full >= W - fm)
    floor: Optional[FloorFit] = None
    robust_scale = 0.0
    if int(ring.sum()) >= 100:
        n_ref, d_ref = _refit_plane_svd(pts_full[ring])
        for _ in range(2):  # IRLS: down-weight any non-floor ring outliers
            r = pts_full[ring] @ n_ref + d_ref
            s = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-9
            keep = np.abs(r) < 3.0 * s
            if int(keep.sum()) >= 3:
                n_ref, d_ref = _refit_plane_svd(pts_full[ring][keep])
        r = pts_full[ring] @ n_ref + d_ref
        robust_scale = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        band = np.abs(pts_full @ n_ref + d_ref) < 1.0e-3  # for reporting only
        floor = FloorFit(n_ref, d_ref, float(band.mean()))

    # Fallback: whole-image RANSAC if the ring is missing or clearly non-planar.
    if floor is None or robust_scale > 5.0e-3:
        pts_sub, _ = backproject(depth, K, stride=2)
        fit = None
        inl = None
        for thresh in (3e-4, 6e-4, 1e-3):
            fit, inl = fit_floor_plane(pts_sub, distance_threshold=thresh)
            if fit.inlier_ratio >= floor_inlier_min_ratio:
                break
        if fit is None:
            LOG.warning("Floor fit failed; no stone.")
            return np.zeros((H, W), dtype=bool), FloorFit(np.array([0.0, 0.0, -1.0]), 0.0, 0.0)
        if inl is not None and int(inl.sum()) >= 3:
            n_ref, d_ref = _refit_plane_svd(pts_sub[inl])
            res_inl = pts_sub[inl] @ n_ref + d_ref
            robust_scale = 1.4826 * float(np.median(np.abs(res_inl - np.median(res_inl))))
            floor = FloorFit(n_ref, d_ref, fit.inlier_ratio)
        else:
            floor = fit

    # Points above the floor.
    above = pts_full @ floor.normal + floor.d

    # (adaptive-thresh) Lift the height cut above the floor's own residual noise
    # so the thin curved-floor band does not survive, without hurting a real stone.
    # The multiplier trades rim completeness against floor-skirt bleed: too high
    # truncates the stone's lower rim (leaving the closure to invent a vertical
    # wall down to the floor), too low lets the near-contact floor in and inflates
    # the footprint. Tune with --floor_noise_mult / --stone_height_mm.
    thr = max(stone_height_thresh_m, floor_noise_mult * robust_scale)
    cand = above >= thr

    if cand.sum() < cluster_min_points:
        LOG.warning("No stone candidates above %.2f mm threshold", thr * 1000)
        return np.zeros((H, W), dtype=bool), floor

    # DBSCAN to find connected candidate clusters.
    cand_pts = pts_full[cand]
    cand_idx = idx_full[cand]
    cand_above = above[cand]
    pcd_cand = make_pcd(cand_pts)
    labels = np.asarray(
        pcd_cand.cluster_dbscan(eps=cluster_eps_m, min_points=cluster_min_points,
                                print_progress=False)
    )

    if labels.size == 0 or labels.max() < 0:
        LOG.warning("DBSCAN found no clusters")
        return np.zeros((H, W), dtype=bool), floor

    # (cluster-select) Choose the compact, interior cluster instead of the
    # largest. The false curved-floor strip is elongated and hugs an image edge;
    # the stone is compact and fully inside the frame.
    n_clusters = int(labels.max() + 1)
    margin = max(2, int(round(border_margin_frac * min(H, W))))
    cy_all = (cand_idx // W).astype(np.int64)
    cx_all = (cand_idx % W).astype(np.int64)

    sizes = np.zeros(n_clusters, dtype=np.int64)
    fills = np.zeros(n_clusters, dtype=np.float64)
    border = np.zeros(n_clusters, dtype=bool)
    for k in range(n_clusters):
        sel_k = labels == k
        sizes[k] = int(sel_k.sum())
        cy, cx = cy_all[sel_k], cx_all[sel_k]
        y0, y1, x0, x1 = cy.min(), cy.max(), cx.min(), cx.max()
        bbox_area = float((y1 - y0 + 1) * (x1 - x0 + 1))
        fills[k] = sizes[k] / bbox_area if bbox_area > 0 else 0.0
        border[k] = bool((cy < margin).any() or (cy >= H - margin).any()
                         or (cx < margin).any() or (cx >= W - margin).any())

    interior = np.where(~border)[0]
    good = [k for k in interior if fills[k] >= min_fill]
    if good:
        best = int(max(good, key=lambda k: sizes[k] * fills[k]))
    elif interior.size:
        best = int(max(interior, key=lambda k: sizes[k] * fills[k]))
        LOG.warning("No interior cluster met fill>=%.2f; using best interior cluster.", min_fill)
    else:
        best = int(np.argmax(sizes))
        LOG.warning("All %d clusters touch the image border; falling back to largest "
                    "(segmentation may include floor).", n_clusters)

    sel = labels == best
    stone_idx = cand_idx[sel]

    stone_fraction = stone_idx.size / float(H * W)
    if stone_fraction > max_stone_fraction:
        LOG.warning("Stone cluster covers %.1f%% of image; treating as failure",
                    100 * stone_fraction)
        return np.zeros((H, W), dtype=bool), floor

    mask = np.zeros(H * W, dtype=bool)
    mask[stone_idx] = True
    mask = mask.reshape(H, W)
    LOG.info("Segmented: %d stone pixels (%.2f%%), %d clusters, fill=%.2f, above=%.1fmm",
             int(mask.sum()), 100 * stone_fraction, n_clusters, fills[best],
             float(np.median(cand_above[sel])) * 1000)

    if rim_grow_px > 0 and 0.0 < rim_low_mult < floor_noise_mult:
        # Grow down to --seg_rim_min_mm. A noisy floor-sigma estimate used to
        # hold this cut millimetres up; connectivity + the balloon guard are
        # what stop floor bleed, not a high threshold.
        thr_low = rim_min_m
        if thr_low < thr:
            mask = grow_stone_rim(mask, above, idx_full, (H, W), thr_low, rim_grow_px)

    if raw_mask_out is not None:
        raw_mask_out["mask"] = mask.copy()
    if seg_clean:
        mask = prune_stone_mask(
            depth, K, mask,
            cluster_eps_m=cluster_eps_m,
            cluster_min_points=cluster_min_points,
            edge_grad_m=edge_grad_m,
            sor_neighbors=sor_neighbors,
            sor_std_ratio=sor_std_ratio,
            radius_min_neighbors=radius_min_neighbors,
            radius_mult=radius_mult,
            floor=floor,
            edge_protect_height_m=edge_protect_height_m,
            island_outward_m=island_outward_m,
            island_core_height_m=island_core_height_m,
            blob_open_iters=blob_open_iters,
        )
    return mask, floor


# ---------------------------------------------------------------------------
# Floor-up alignment (reduces 6DOF to 1DOF yaw)
# ---------------------------------------------------------------------------
def axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues formula: axis-angle to 3x3 rotation matrix."""
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def floor_up_transform(n_floor: np.ndarray, d_floor: float) -> np.ndarray:
    """4x4 transform: camera frame -> floor-up frame (floor at Y=0, normal +Y)."""
    n = n_floor / np.linalg.norm(n_floor)
    target = np.array([0.0, 1.0, 0.0])
    axis = np.cross(n, target)
    s = np.linalg.norm(axis)
    c = float(n @ target)

    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        axis /= s
        angle = math.atan2(s, c)
        R = axis_angle_to_matrix(axis, angle)

    T = np.eye(4)
    T[:3, :3] = R
    T[1, 3] = d_floor
    return T


def global_floor_fit(floors: List["FloorFit"]) -> "FloorFit":
    """Aggregate per-frame floor fits into ONE shared plane.

    The camera is fixed and the floor is a single physical plane, so per-frame
    floor jitter is noise that would otherwise be mistaken for stone motion.
    Returns an inlier-weighted mean normal (made sign-consistent) plus the median
    offset, giving one stable floor-up frame for the whole turntable sequence.
    """
    if not floors:
        raise ValueError("No floor fits to aggregate.")
    normals = np.array([np.asarray(f.normal, dtype=np.float64)
                        / (np.linalg.norm(f.normal) + 1e-12) for f in floors])
    ref = normals[0]
    for i in range(len(normals)):
        if normals[i] @ ref < 0:
            normals[i] = -normals[i]
    w = np.array([max(float(f.inlier_ratio), 1e-3) for f in floors])
    n_avg = (w[:, None] * normals).sum(axis=0)
    n_avg /= (np.linalg.norm(n_avg) + 1e-12)
    d_med = float(np.median([float(f.d) for f in floors]))
    ir = float(np.mean([float(f.inlier_ratio) for f in floors]))
    return FloorFit(normal=n_avg, d=d_med, inlier_ratio=ir)


# ---------------------------------------------------------------------------
# Pairwise registration: yaw sweep + multi-stage ICP
# ---------------------------------------------------------------------------
def _rotation_about_y(theta: float, centre: np.ndarray) -> np.ndarray:
    """4x4 rotation by theta (radians) around +Y axis through centre."""
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = centre - R @ centre
    return T


def _yaw_from_R(R: np.ndarray) -> float:
    """Extract yaw angle (radians about +Y) from rotation matrix."""
    return math.atan2(float(R[0, 2]), float(R[0, 0]))


def _yaw_only(T: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """Snap a 4x4 transform to yaw-only rotation about +Y through pivot.

    Drops pitch/roll/Y-translation (physically zero on a turntable).
    """
    yaw = _yaw_from_R(T[:3, :3])
    R_yaw = _rotation_about_y(yaw, pivot)
    p_image = (T @ np.array([pivot[0], pivot[1], pivot[2], 1.0]))[:3]
    R_yaw_p = (R_yaw @ np.array([pivot[0], pivot[1], pivot[2], 1.0]))[:3]
    delta = p_image - R_yaw_p
    R_yaw[0, 3] += delta[0]
    R_yaw[2, 3] += delta[2]
    return R_yaw


def _bottom_center(pcd: o3d.geometry.PointCloud, slab_mm: float = 5.0) -> np.ndarray:
    """Center of points within slab_mm of lowest Y (bottom footprint)."""
    pts = np.asarray(pcd.points)
    if pts.size == 0:
        return np.zeros(3)
    y = pts[:, 1]
    bottom = pts[(y - y.min()) <= slab_mm * 1e-3]
    if bottom.shape[0] < 20:
        bottom = pts
    return 0.5 * (bottom.min(axis=0) + bottom.max(axis=0))


def _ensure_normals(pcd: o3d.geometry.PointCloud, voxel: float) -> None:
    if not pcd.has_normals():
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30)
        )


def multi_stage_icp(
    src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud,
    voxel: float, T_init: np.ndarray,
) -> o3d.pipelines.registration.RegistrationResult:
    """Coarse-to-fine point-to-plane ICP."""
    T = T_init.copy()
    last = None
    for corr in (5.0 * voxel, 2.5 * voxel, 1.2 * voxel):
        last = o3d.pipelines.registration.registration_icp(
            src, tgt, corr, T,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
        )
        T = last.transformation
    return last


def yaw_align_pair(
    src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud,
    voxel: float, yaw_step_deg: float = 3.0,
) -> PairResult:
    """Align src to tgt via 360-degree yaw sweep + ICP, snapped to yaw-only."""
    src_d = src.voxel_down_sample(voxel)
    tgt_d = tgt.voxel_down_sample(voxel)
    _ensure_normals(src_d, voxel)
    _ensure_normals(tgt_d, voxel)

    centre_src = _bottom_center(src_d)
    centre_tgt = _bottom_center(tgt_d)
    delta_xz = np.array([centre_tgt[0] - centre_src[0], centre_tgt[2] - centre_src[2]])
    T_translate = np.eye(4)
    T_translate[0, 3] = delta_xz[0]
    T_translate[2, 3] = delta_xz[1]
    pivot = np.array([centre_tgt[0], 0.5 * (centre_src[1] + centre_tgt[1]), centre_tgt[2]])

    coarse_corr = max(5.0 * voxel, 1.5e-3)
    scores: List[Tuple[float, float, float]] = []
    for ang in np.arange(0.0, 360.0, max(1.0, yaw_step_deg)):
        T_yaw = _rotation_about_y(math.radians(ang), pivot)
        T_total = T_yaw @ T_translate
        ev = o3d.pipelines.registration.evaluate_registration(
            src_d, tgt_d, max_correspondence_distance=coarse_corr,
            transformation=T_total,
        )
        scores.append((float(ang), float(ev.inlier_rmse), float(ev.fitness)))

    valid = [s for s in scores if s[2] > 0.05]
    if not valid:
        valid = scores
    valid.sort(key=lambda s: s[1])
    best_ang, best_rmse, _ = valid[0]
    second_rmse = valid[1][1] if len(valid) > 1 else best_rmse * 2
    yaw_margin = max(0.0, second_rmse - best_rmse)
    rel_gap = yaw_margin / best_rmse if best_rmse > 1e-9 else float("inf")
    yaw_ambiguous = rel_gap < 0.03

    T_init = _rotation_about_y(math.radians(best_ang), pivot) @ T_translate
    _ensure_normals(src, voxel)
    _ensure_normals(tgt, voxel)
    res = multi_stage_icp(src, tgt, voxel, T_init)

    # Snap ICP result to yaw-only (respects turntable physics)
    T_final = _yaw_only(np.asarray(res.transformation), pivot)

    return PairResult(
        T=T_final,
        fitness=float(res.fitness),
        rmse=float(res.inlier_rmse),
        yaw_margin=yaw_margin,
        yaw_ambiguous=yaw_ambiguous,
        used_fpfh=False,
    )


def fpfh_align_pair(
    src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud, voxel: float,
) -> PairResult:
    """FPFH + RANSAC global registration fallback, snapped to yaw-only + ICP."""
    src_d = src.voxel_down_sample(voxel)
    tgt_d = tgt.voxel_down_sample(voxel)
    _ensure_normals(src_d, voxel)
    _ensure_normals(tgt_d, voxel)

    fp_radius = 8.0 * voxel
    src_fp = o3d.pipelines.registration.compute_fpfh_feature(
        src_d, o3d.geometry.KDTreeSearchParamHybrid(radius=fp_radius, max_nn=80)
    )
    tgt_fp = o3d.pipelines.registration.compute_fpfh_feature(
        tgt_d, o3d.geometry.KDTreeSearchParamHybrid(radius=fp_radius, max_nn=80)
    )

    dist_thresh = 4.0 * voxel
    try:
        ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            src_d, tgt_d, src_fp, tgt_fp, mutual_filter=True,
            max_correspondence_distance=dist_thresh,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=4,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.85),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_thresh),
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(200000, 0.999),
        )
        T_global = np.asarray(ransac.transformation)
    except Exception as e:
        LOG.warning("FPFH RANSAC failed: %s", e)
        T_global = np.eye(4)

    # Snap RANSAC result to yaw-only, then refine with ICP
    pivot = _bottom_center(tgt_d)
    T_yaw = _yaw_only(T_global, pivot)
    _ensure_normals(src, voxel)
    _ensure_normals(tgt, voxel)
    res = multi_stage_icp(src, tgt, voxel, T_yaw)
    T_final = _yaw_only(np.asarray(res.transformation), pivot)

    return PairResult(
        T=T_final,
        fitness=float(res.fitness),
        rmse=float(res.inlier_rmse),
        yaw_margin=0.0,
        yaw_ambiguous=False,
        used_fpfh=True,
    )


# ---------------------------------------------------------------------------
# Pose-graph optimization
# ---------------------------------------------------------------------------
def _yaw_penalty_score(fit: float, T_rel: np.ndarray) -> float:
    """Demote edges with large yaw (reduced overlap, symmetry risk)."""
    yaw_deg = abs(math.degrees(_yaw_from_R(T_rel[:3, :3])))
    yaw_deg = min(yaw_deg, 360.0 - yaw_deg)
    penalty = max(0.0, yaw_deg - 60.0) / 120.0
    penalty = min(penalty, 1.0)
    return fit * (1.0 - 0.6 * penalty)


def _spanning_tree(n: int, pair_results: dict, min_fitness: float) -> List[np.ndarray]:
    """Yaw-penalized Prim's algorithm for initial world poses."""
    poses: List[Optional[np.ndarray]] = [None] * n
    poses[0] = np.eye(4)
    visited = {0}

    while len(visited) < n:
        best = None
        for (s, t), pr in pair_results.items():
            if (s in visited) == (t in visited):
                continue
            if pr.fitness < min_fitness * 0.5:
                continue
            in_node = s if s in visited else t
            out_node = t if s in visited else s
            score = _yaw_penalty_score(pr.fitness, pr.T)
            if best is None or score > best[0]:
                best = (score, in_node, out_node, pr.T, s == in_node)
        if best is None:
            for (s, t), pr in pair_results.items():
                if (s in visited) == (t in visited):
                    continue
                in_node = s if s in visited else t
                out_node = t if s in visited else s
                best = (pr.fitness, in_node, out_node, pr.T, s == in_node)
                break
        if best is None:
            break
        _, in_node, out_node, T_rel, s_is_in = best
        T_in_from_out = np.linalg.inv(T_rel) if s_is_in else T_rel
        poses[out_node] = poses[in_node] @ T_in_from_out
        visited.add(out_node)

    for i in range(n):
        if poses[i] is None:
            poses[i] = np.eye(4)
    return poses


# ---------------------------------------------------------------------------
# Sequential turntable registration (chain consecutive views, then close loop)
# ---------------------------------------------------------------------------
def _seq_pair_transform(
    src: o3d.geometry.PointCloud,
    tgt: o3d.geometry.PointCloud,
    voxel: float,
    sweep_deg: np.ndarray,
) -> Tuple[np.ndarray, float, float, float]:
    """Yaw-only transform placing src in tgt's frame, from a yaw sweep + ICP.

    The stone is spun about a fixed vertical axis, so src differs from tgt by a
    rotation about +Y plus an XZ translation (3 DOF). The axis location is never
    needed explicitly: a yaw rotation about an arbitrary pivot plus the XZ
    translation that _yaw_only preserves spans exactly that 3-DOF family, so the
    axis falls out of the chained poses instead of having to be fitted (fitting
    it to per-view centroids does not work, because a single view's centroid is
    not a rigid point of the stone - it slides as self-occlusion changes).

    Returns (T, fitness, rmse, yaw_deg); fitness/rmse are measured *after* the
    yaw-only snap, so they describe the transform actually returned.
    """
    src_d = src.voxel_down_sample(voxel)
    tgt_d = tgt.voxel_down_sample(voxel)
    _ensure_normals(src_d, voxel)
    _ensure_normals(tgt_d, voxel)

    c_s = _bottom_center(src_d)
    c_t = _bottom_center(tgt_d)
    T_tr = np.eye(4)
    T_tr[0, 3] = c_t[0] - c_s[0]
    T_tr[2, 3] = c_t[2] - c_s[2]
    pivot = np.array([c_t[0], 0.0, c_t[2]], dtype=np.float64)

    coarse_corr = max(3.0 * voxel, 1.2e-3)
    best_key: Optional[Tuple[float, float]] = None
    T_init = T_tr
    for ang in sweep_deg:
        T_cand = _rotation_about_y(math.radians(float(ang)), pivot) @ T_tr
        ev = o3d.pipelines.registration.evaluate_registration(
            src_d, tgt_d, coarse_corr, T_cand)
        # Rank by overlap first; inlier RMSE alone prefers a tiny tight overlap.
        key = (float(ev.fitness), -float(ev.inlier_rmse))
        if best_key is None or key > best_key:
            best_key, T_init = key, T_cand

    res = multi_stage_icp(src, tgt, voxel, T_init)
    T = _yaw_only(np.asarray(res.transformation), pivot)
    ev = o3d.pipelines.registration.evaluate_registration(src, tgt, 1.5 * voxel, T)
    return (T, float(ev.fitness), float(ev.inlier_rmse),
            math.degrees(_yaw_from_R(T[:3, :3])))


def _refine_leave_one_out(
    pcds: List[o3d.geometry.PointCloud],
    poses: List[np.ndarray],
    voxel: float,
    iters: int,
) -> np.ndarray:
    """Yaw-only refine each frame against the merge of all *other* frames.

    Aligning a frame to a model that contains that same frame is meaningless:
    every point matches itself at zero distance, so ICP reports fitness 1.0 and
    has no gradient to move along. Excluding the frame under refinement makes
    both the correction and the reported fitness real. Updates poses in place
    (Gauss-Seidel: each frame sees its neighbours' latest positions).
    """
    n = len(pcds)
    fitness = np.zeros(n)
    if n < 3 or iters <= 0:
        return np.ones(n)

    local = [np.asarray(p.points, dtype=np.float64) for p in pcds]
    world = [(poses[i][:3, :3] @ local[i].T).T + poses[i][:3, 3] for i in range(n)]
    pivot = np.array([np.vstack(world)[:, 0].mean(), 0.0,
                      np.vstack(world)[:, 2].mean()], dtype=np.float64)

    for it in range(iters):
        max_shift = 0.0
        for i in range(n):
            model = make_pcd(np.vstack([world[k] for k in range(n) if k != i]))
            model = model.voxel_down_sample(voxel)
            model.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=4 * voxel, max_nn=30))
            src = make_pcd(world[i])
            _ensure_normals(src, voxel)
            res = multi_stage_icp(src, model, voxel, np.eye(4))
            delta = _yaw_only(np.asarray(res.transformation), pivot)
            poses[i] = delta @ poses[i]
            world[i] = (delta[:3, :3] @ world[i].T).T + delta[:3, 3]
            fitness[i] = float(res.fitness)
            max_shift = max(max_shift, abs(math.degrees(_yaw_from_R(delta[:3, :3]))))
        LOG.info("Refine iter %d: median fit=%.3f, max yaw shift=%.2f deg",
                 it, float(np.median(fitness)), max_shift)
        if max_shift < 0.05:
            break
    return fitness


def sequential_register(
    pcds: List[o3d.geometry.PointCloud],
    voxel: float,
    total_sweep_deg: float = 360.0,
    coarse_step_deg: float = 2.0,
    window_deg: float = 10.0,
    refine_iters: int = 3,
    frame_min_fitness: float = 0.3,
) -> Tuple[List[np.ndarray], np.ndarray, dict]:
    """Register views by chaining consecutive frames, then closing the loop.

    The capture rotates the stone one way in even steps (frame 0 -> 1 -> 2 ...),
    so consecutive views overlap the most and are the only pairs worth matching
    directly. Steps:
      1. probe a few pairs with a full 360-degree yaw sweep to measure the real
         per-step rotation, including its sign (assuming the nominal +step is a
         common failure: matching in the wrong direction scores near zero);
      2. match every consecutive pair (and the wrap-around pair) with a narrow
         sweep around that step, then ICP, snapped to yaw-only;
      3. chain the pair transforms into poses and let a pose graph over the
         resulting cycle (plus skip-one edges) absorb the loop-closure residual;
      4. refine every frame against the leave-one-out model.

    Returns (poses, keep_mask, info) with poses in the common floor-up frame.
    """
    n = len(pcds)
    if n < 2:
        return [np.eye(4)], np.ones(max(n, 1), dtype=bool), {"fitness": np.ones(1)}

    nominal = total_sweep_deg / float(n)

    # 1. Measure the true per-step rotation on a few probe pairs.
    full_sweep = np.arange(0.0, 360.0, max(0.5, coarse_step_deg))
    probes = sorted({int(round(k * n / 4.0)) % n for k in range(4)})
    probe_yaws: List[float] = []
    for i in probes:
        _, fit, _, yaw = _seq_pair_transform(
            pcds[(i + 1) % n], pcds[i], voxel, full_sweep)
        probe_yaws.append(yaw)
        LOG.info("Probe pair %d->%d: yaw=%+.2f deg (fitness %.3f)",
                 i + 1, i, yaw, fit)
    # Circular median so one bad probe cannot drag the estimate.
    ang = np.radians(np.asarray(probe_yaws))
    step = math.degrees(math.atan2(float(np.median(np.sin(ang))),
                                   float(np.median(np.cos(ang)))))
    LOG.info("Measured per-step rotation: %+.2f deg (nominal %+.2f); "
             "total over %d frames = %+.1f deg",
             step, nominal, n, step * n)

    # 2. Match every consecutive pair in a narrow window about that step.
    narrow = step + np.arange(-window_deg, window_deg + 1e-9, 1.0)
    rel: List[np.ndarray] = []
    rel_fit = np.zeros(n)
    for i in range(n):
        j = (i + 1) % n
        T, fit, rmse, yaw = _seq_pair_transform(pcds[j], pcds[i], voxel, narrow)
        rel.append(T)
        rel_fit[i] = fit
        LOG.info("Pair %2d->%2d: yaw=%+.2f deg  fitness=%.3f  rmse=%.3f mm",
                 j, i, yaw, fit, rmse * 1e3)

    # 3. Chain, then let a pose graph spread the loop-closure error.
    poses = [np.eye(4)]
    for i in range(n - 1):
        poses.append(poses[i] @ rel[i])
    loop_resid = math.degrees(_yaw_from_R((poses[n - 1] @ rel[n - 1])[:3, :3]))
    LOG.info("Loop closure residual before optimisation: %+.2f deg", loop_resid)

    pg = o3d.pipelines.registration.PoseGraph()
    for T in poses:
        pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(T))
    max_corr = 3.0 * voxel
    n_edges = 0
    for i in range(n):
        j = (i + 1) % n
        # PoseGraphEdge(s, t, T) expects T mapping node s into node t.
        info_m = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            pcds[j], pcds[i], max_corr, rel[i])
        pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(
            j, i, rel[i], info_m, uncertain=(rel_fit[i] < frame_min_fitness)))
        n_edges += 1
    # Skip-one edges add rigidity so a single weak consecutive pair cannot hinge.
    for i in range(n):
        j = (i + 2) % n
        T_skip, fit_skip, _, _ = _seq_pair_transform(
            pcds[j], pcds[i], voxel, step * 2 + np.arange(-window_deg, window_deg + 1e-9, 1.0))
        if fit_skip < 0.2:
            continue
        info_m = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            pcds[j], pcds[i], max_corr, T_skip)
        pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(
            j, i, T_skip, info_m, uncertain=True))
        n_edges += 1

    LOG.info("Pose graph: %d nodes, %d edges", n, n_edges)
    o3d.pipelines.registration.global_optimization(
        pg,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=max_corr,
            edge_prune_threshold=0.25,
            reference_node=0),
    )
    all_pts = np.vstack([np.asarray(p.points) for p in pcds])
    pivot = np.array([all_pts[:, 0].mean(), 0.0, all_pts[:, 2].mean()])
    poses = [_yaw_only(np.asarray(pg.nodes[i].pose), pivot) for i in range(n)]

    # 4. Global refinement against the leave-one-out model.
    fitness = _refine_leave_one_out(pcds, poses, voxel, refine_iters)

    keep_mask = fitness >= frame_min_fitness
    if not keep_mask.any():
        LOG.warning("All frames below fitness gate %.2f; keeping all.", frame_min_fitness)
        keep_mask = np.ones(n, dtype=bool)
    n_drop = int((~keep_mask).sum())
    if n_drop:
        LOG.warning("Sequential: dropping %d/%d frames below fitness %.2f.",
                    n_drop, n, frame_min_fitness)
    info = {"step_deg": step, "loop_residual_deg": loop_resid,
            "fitness": fitness, "pair_fitness": rel_fit, "center_xz": pivot[[0, 2]]}
    return poses, keep_mask, info


# ---------------------------------------------------------------------------
# Turntable-constrained registration (exploits even angular spacing)
# ---------------------------------------------------------------------------
def estimate_turntable_axis(
    centroids_xz: np.ndarray,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Fit a circle to per-frame floor-up XZ centroids (Kasa algebraic fit).

    As the stone rotates rigidly on the turntable, its floor-up centroid traces a
    circle about the vertical (rotation) axis. Returns (center_xz[2], radius,
    angles[N]) where angles[i] = atan2(z_i - cz, x_i - cx) is the data-driven
    angular position of frame i on that circle. Falls back to the centroid of the
    centroids (the circle centre for an even full-turn sweep) if the fit is
    degenerate.
    """
    p = np.asarray(centroids_xz, dtype=np.float64)
    x, z = p[:, 0], p[:, 1]
    center = p.mean(axis=0)
    radius = float(np.mean(np.hypot(x - center[0], z - center[1])))
    try:
        A = np.column_stack([x, z, np.ones_like(x)])
        b = x * x + z * z
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        cx, cz = 0.5 * sol[0], 0.5 * sol[1]
        r = math.sqrt(max(sol[2] + cx * cx + cz * cz, 0.0))
        # Accept the algebraic fit only if it is sane (finite, not wildly far).
        if np.isfinite([cx, cz, r]).all() and r < 10.0 * (radius + 1e-6):
            center = np.array([cx, cz], dtype=np.float64)
            radius = r
    except Exception as e:
        LOG.warning("Circle fit failed (%s); using centroid-of-centroids.", e)
    angles = np.arctan2(z - center[1], x - center[0])
    return center, radius, angles


def _merge_points(pcds: List[o3d.geometry.PointCloud],
                  poses: List[np.ndarray]) -> np.ndarray:
    """Stack all points transformed by their poses into one (M,3) array."""
    chunks = []
    for pcd, T in zip(pcds, poses):
        p = np.asarray(pcd.points, dtype=np.float64)
        if p.size == 0:
            continue
        chunks.append((T[:3, :3] @ p.T).T + T[:3, 3])
    return np.vstack(chunks) if chunks else np.zeros((0, 3))


def _occupancy_count(pcds: List[o3d.geometry.PointCloud],
                     poses: List[np.ndarray], voxel: float) -> int:
    """Number of occupied voxels of the merged cloud.

    A correctly aligned turntable merge overlaps tightly -> few occupied voxels;
    a mis-aligned one smears -> many. Used to pick the best angle initialisation.
    """
    pts = _merge_points(pcds, poses)
    if len(pts) == 0:
        return 0
    keys = np.floor(pts / voxel).astype(np.int64)
    return int(np.unique(keys, axis=0).shape[0])


def _poses_from_angles(angles: np.ndarray, center3d: np.ndarray) -> List[np.ndarray]:
    """Yaw poses that rotate each frame to the reference (frame-0) orientation.

    Frame i sits at angular position ``angles[i]`` about the axis, so rotating it
    by ``-(angles[i] - angles[0])`` about the axis brings every frame into the
    common (frame-0) orientation.
    """
    return [_rotation_about_y(-(a - angles[0]), center3d) for a in angles]


def turntable_register(
    pcds: List[o3d.geometry.PointCloud],
    voxel: float,
    total_sweep_deg: float = 360.0,
    refine_iters: int = 4,
    frame_min_fitness: float = 0.3,
) -> Tuple[List[np.ndarray], np.ndarray, dict]:
    """Globally register turntable views using the even angular-spacing prior.

    The camera is fixed and the stone rotates in (approximately) even steps about
    the vertical axis, so in the floor-up frame every view is frame-0 rotated by
    an angle about a single fixed point. This reduces registration to estimating
    that axis and small per-frame angle corrections - far more robust than blind
    pairwise matching on low-texture stones.

    Steps: (1) estimate the axis + data-driven angles from the centroid circle;
    (2) also build nominal even-spacing angle sets for both spin directions;
    (3) pick the initialisation whose merge is tightest (fewest occupied voxels);
    (4) refine a few times with yaw-only ICP of each frame to the accumulated
    model; (5) gate frames whose model fit stays low.

    Returns (poses, keep_mask, info) with poses in the common floor-up frame.
    """
    n = len(pcds)
    centroids = np.array([
        (np.asarray(p.points)[:, [0, 2]].mean(axis=0)
         if len(p.points) else np.zeros(2))
        for p in pcds
    ], dtype=np.float64)
    center_xz, radius, angles_dd = estimate_turntable_axis(centroids)
    center3d = np.array([center_xz[0], 0.0, center_xz[1]], dtype=np.float64)
    LOG.info("Turntable axis: centre=(%.2f, %.2f) mm, radius=%.2f mm",
             center_xz[0] * 1e3, center_xz[1] * 1e3, radius * 1e3)

    step = math.radians(total_sweep_deg) / max(n, 1)
    idx = np.arange(n, dtype=np.float64)
    candidates = {
        "data-driven": _poses_from_angles(angles_dd, center3d),
        "nominal+": _poses_from_angles(idx * step, center3d),
        "nominal-": _poses_from_angles(-idx * step, center3d),
    }
    scored = {k: _occupancy_count(pcds, v, voxel) for k, v in candidates.items()}
    best_key = min(scored, key=scored.get)
    poses = [T.copy() for T in candidates[best_key]]
    LOG.info("Turntable init occupancy (voxels): %s -> using '%s'",
             {k: scored[k] for k in scored}, best_key)

    # Iterative refinement against the leave-one-out model (a model containing
    # the frame being refined would match it to itself at zero distance).
    fitness = _refine_leave_one_out(pcds, poses, voxel, max(0, refine_iters))

    keep_mask = fitness >= frame_min_fitness
    if not keep_mask.any():
        LOG.warning("All frames below fitness gate %.2f; keeping all.", frame_min_fitness)
        keep_mask = np.ones(n, dtype=bool)
    n_drop = int((~keep_mask).sum())
    if n_drop:
        LOG.warning("Turntable: dropping %d/%d frames below fitness %.2f (bad segmentation).",
                    n_drop, n, frame_min_fitness)
    info = {"center_xz": center_xz, "radius": radius, "init": best_key,
            "fitness": fitness, "occupancy": scored}
    return poses, keep_mask, info


def run_pose_graph(
    pcds: List[o3d.geometry.PointCloud],
    voxel: float,
    yaw_step_deg: float = 3.0,
    min_edge_fitness: float = 0.40,
    max_corr_dist: float = 4.0e-3,
    refinement_iters: int = 2,
) -> Tuple[List[np.ndarray], dict]:
    """All-pairs registration + pose-graph optimization.

    Returns (world_poses, pair_results).
    """
    n = len(pcds)
    if n < 2:
        return [np.eye(4)], {}

    pair_results: dict = {}

    # Step 1: Pairwise yaw sweep + ICP (with yaw snapping)
    total_pairs = n * (n - 1) // 2
    LOG.info("Pairwise registration: %d pairs", total_pairs)
    for s in range(n):
        for t in range(s + 1, n):
            pair_results[(s, t)] = yaw_align_pair(pcds[s], pcds[t], voxel, yaw_step_deg)

    # Step 2: FPFH fallback for weak pairs
    weak = [(s, t) for (s, t), pr in pair_results.items() if pr.fitness < min_edge_fitness]
    if weak:
        LOG.info("FPFH fallback for %d weak pairs", len(weak))
        for (s, t) in weak:
            pr_new = fpfh_align_pair(pcds[s], pcds[t], voxel)
            if pr_new.fitness > pair_results[(s, t)].fitness:
                pair_results[(s, t)] = pr_new

    # Step 3: Yaw-penalized spanning tree for initial poses
    poses_world = _spanning_tree(n, pair_results, min_edge_fitness)

    # Step 4: Build and optimize pose graph with iterative refinement
    for iteration in range(1 + refinement_iters):
        pg = o3d.pipelines.registration.PoseGraph()
        for T in poses_world:
            pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(T))

        edges_added = 0
        for (s, t), pr in pair_results.items():
            if pr.fitness < min_edge_fitness:
                continue
            info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
                pcds[s], pcds[t], max_corr_dist, pr.T,
            )
            is_certain = pr.fitness >= 0.7 and not pr.yaw_ambiguous and not pr.used_fpfh
            pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(
                s, t, pr.T, info, uncertain=not is_certain,
            ))
            edges_added += 1

        LOG.info("Pose graph iter %d: %d edges", iteration, edges_added)
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=max_corr_dist,
            edge_prune_threshold=0.25,
            reference_node=0,
        )
        o3d.pipelines.registration.global_optimization(
            pg,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            option,
        )
        poses_world = [pg.nodes[i].pose.copy() for i in range(n)]

        # Re-register pairs from refined poses (yaw-snapped)
        if iteration < refinement_iters:
            for (s, t) in list(pair_results.keys()):
                T_init = np.linalg.inv(poses_world[t]) @ poses_world[s]
                res = multi_stage_icp(pcds[s], pcds[t], voxel, T_init)
                # Snap to yaw-only
                pivot = _bottom_center(pcds[t])
                T_snapped = _yaw_only(np.asarray(res.transformation), pivot)
                pr_new = PairResult(
                    T=T_snapped,
                    fitness=float(res.fitness),
                    rmse=float(res.inlier_rmse),
                    yaw_margin=0.0,
                    yaw_ambiguous=False,
                    used_fpfh=False,
                )
                if pr_new.fitness >= pair_results[(s, t)].fitness:
                    pair_results[(s, t)] = pr_new

    return poses_world, pair_results


# ---------------------------------------------------------------------------
# TSDF fusion
# ---------------------------------------------------------------------------
def integrate_tsdf(
    frames: List[Frame],
    poses: List[np.ndarray],
    K: Intrinsics,
    voxel_m: float,
    sdf_trunc_m: float,
    depth_trunc_m: float = 1.0,
) -> o3d.geometry.TriangleMesh:
    """Fuse masked depth frames into a TSDF volume and extract mesh."""
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_m,
        sdf_trunc=sdf_trunc_m,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    intr = K.to_o3d()
    for i, f in enumerate(frames):
        masked_depth = f.depth.copy()
        masked_depth[~f.mask] = 0.0
        depth_img = o3d.geometry.Image(np.ascontiguousarray(masked_depth))
        color_img = o3d.geometry.Image(np.ascontiguousarray(f.color))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_img, depth_img,
            depth_scale=1.0, depth_trunc=depth_trunc_m,
            convert_rgb_to_intensity=False,
        )
        extrinsic = np.linalg.inv(poses[i])
        volume.integrate(rgbd, intr, extrinsic)

    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    LOG.info("TSDF mesh: %d vertices, %d triangles", len(mesh.vertices), len(mesh.triangles))
    return mesh


# ---------------------------------------------------------------------------
# Watertight closure
# ---------------------------------------------------------------------------
def keep_largest_component(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    if len(mesh.triangles) == 0:
        return mesh
    # Ensure clean topology before clustering
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        return mesh
    clusters, sizes, _ = mesh.cluster_connected_triangles()
    clusters = np.asarray(clusters)
    sizes = np.asarray(sizes)
    if sizes.size == 0:
        return mesh
    largest = int(np.argmax(sizes))
    bad = clusters != largest
    cleaned = o3d.geometry.TriangleMesh(mesh)
    cleaned.remove_triangles_by_mask(bad)
    cleaned.remove_unreferenced_vertices()
    cleaned.compute_vertex_normals()
    LOG.info("Largest component: %d/%d triangles kept",
             int(sizes[largest]), int(sizes.sum()))
    return cleaned


def _boundary_loops(mesh: o3d.geometry.TriangleMesh) -> List[List[int]]:
    """Find ordered vertex-index loops along open boundary edges."""
    tris = np.asarray(mesh.triangles)
    edge_count: dict = {}
    edge_dir: dict = {}
    for t in tris:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(a, b), max(a, b))
            edge_count[key] = edge_count.get(key, 0) + 1
            edge_dir.setdefault(key, (a, b))
    boundary = [edge_dir[k] for k, c in edge_count.items() if c == 1]
    if not boundary:
        return []

    nxt: dict = {}
    for a, b in boundary:
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)

    used: set = set()
    loops: List[List[int]] = []
    for a, b in boundary:
        edge_key = (min(a, b), max(a, b))
        if edge_key in used:
            continue
        loop = [a]
        prev, cur = a, b
        used.add(edge_key)
        while cur != a:
            loop.append(cur)
            options = nxt.get(cur, [])
            chosen = None
            for nb in options:
                k = (min(cur, nb), max(cur, nb))
                if k in used or nb == prev:
                    continue
                chosen = nb
                used.add(k)
                break
            if chosen is None:
                break
            prev, cur = cur, chosen
        loops.append(loop)
    return loops


def _dome_cap(
    boundary_loop: List[int],
    all_verts: np.ndarray,
    floor_normal: np.ndarray,
    stone_height: float,
    depth_ratio: float = 0.15,
    n_rings: int = 6,
) -> Tuple[List[np.ndarray], List[List[int]]]:
    """Create a beveled-flat cap below the boundary loop.

    The cap has rounded edges (smooth transition from stone surface) that
    curve downward, with a flat center region where the stone naturally rests.
    This models a real stone bottom: rounded at the perimeter, flat in the middle.

    Returns (new_vertices, new_triangles) where triangle indices reference:
    - Original vertex indices for the boundary ring
    - vert_offset + i for new vertices
    """
    from scipy.spatial import Delaunay

    boundary_pts = all_verts[boundary_loop]
    n_boundary = len(boundary_loop)

    centroid_3d = boundary_pts.mean(axis=0)
    floor_proj = centroid_3d - (centroid_3d @ floor_normal) * floor_normal

    cap_depth = stone_height * depth_ratio

    new_verts: List[np.ndarray] = []
    new_tris: List[List[int]] = []

    ring_indices: List[List[int]] = []
    ring_indices.append(list(boundary_loop))

    vert_offset = len(all_verts)

    # Bevel rings: 4 rings concentrated near the edge for smooth rounding
    # Flat rings: 2 inner rings for the flat base
    # Non-uniform spacing: rings are packed tighter near the boundary edge
    n_bevel = 4
    n_flat = n_rings - n_bevel

    for r in range(1, n_rings + 1):
        if r <= n_bevel:
            # Bevel zone: circular arc profile (quarter-circle fillet)
            # Each ring has a different angle - starts nearly horizontal
            # (continuing stone side) and ends nearly vertical (meeting flat)
            bevel_t = r / n_bevel  # 0 -> 1 across bevel zone
            theta = bevel_t * math.pi / 2.0  # angle from 0 to 90 degrees

            # Circular arc: shrink follows cos(theta), depth follows sin(theta)
            # This gives true round shape where each ring has different angle
            bevel_radius = 0.15  # how far inward the bevel extends
            shrink = 1.0 - bevel_radius * (1.0 - math.cos(theta))
            depth_offset = -cap_depth * math.sin(theta)
        else:
            # Flat zone: shrink linearly to center, constant depth
            flat_idx = r - n_bevel
            flat_total = n_flat + 1
            shrink = (1.0 - bevel_radius) - (1.0 - bevel_radius) * (flat_idx / flat_total)
            depth_offset = -cap_depth

        ring = []
        for pt in boundary_pts:
            new_pt = floor_proj + shrink * (pt - floor_proj) + depth_offset * floor_normal
            ring.append(vert_offset + len(new_verts))
            new_verts.append(new_pt)
        ring_indices.append(ring)

    # Triangulate strips between consecutive rings (bevel + transition)
    for r in range(len(ring_indices) - 1):
        ring_a = ring_indices[r]
        ring_b = ring_indices[r + 1]
        n_pts = len(ring_a)
        for i in range(n_pts):
            i_next = (i + 1) % n_pts
            a0, a1 = ring_a[i], ring_a[i_next]
            b0, b1 = ring_b[i], ring_b[i_next]

            p_a0 = all_verts[a0] if a0 < vert_offset else new_verts[a0 - vert_offset]
            p_a1 = all_verts[a1] if a1 < vert_offset else new_verts[a1 - vert_offset]
            p_b0 = new_verts[b0 - vert_offset]

            tri_n = np.cross(
                np.asarray(p_a1) - np.asarray(p_a0),
                np.asarray(p_b0) - np.asarray(p_a0),
            )
            if tri_n @ floor_normal > 0:
                new_tris.append([a0, a1, b0])
                new_tris.append([a1, b1, b0])
            else:
                new_tris.append([a0, b0, a1])
                new_tris.append([a1, b0, b1])

    # Fill the flat center with Delaunay triangulation
    last_ring = ring_indices[-1]
    last_pts = np.array([new_verts[idx - vert_offset] for idx in last_ring])

    # Project last ring to 2D for triangulation
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(floor_normal @ tmp) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    e1 = tmp - (tmp @ floor_normal) * floor_normal
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(floor_normal, e1)
    center_2d = np.array([(last_pts.mean(axis=0) - floor_proj) @ e1,
                           (last_pts.mean(axis=0) - floor_proj) @ e2])

    pts_2d = np.column_stack([
        (last_pts - floor_proj) @ e1,
        (last_pts - floor_proj) @ e2,
    ])

    try:
        tri = Delaunay(pts_2d)
        from matplotlib.path import Path as MplPath
        poly_path = MplPath(pts_2d[list(range(len(pts_2d))) + [0]])
        centroids_2d = pts_2d[tri.simplices].mean(axis=1)
        inside = poly_path.contains_points(centroids_2d)
        cap_simplices = tri.simplices[inside]

        for simplex in cap_simplices:
            v0, v1, v2 = last_ring[simplex[0]], last_ring[simplex[1]], last_ring[simplex[2]]
            p0_ = new_verts[v0 - vert_offset]
            p1_ = new_verts[v1 - vert_offset]
            p2_ = new_verts[v2 - vert_offset]
            tri_n = np.cross(np.asarray(p1_) - np.asarray(p0_), np.asarray(p2_) - np.asarray(p0_))
            if tri_n @ floor_normal > 0:
                new_tris.append([v0, v1, v2])
            else:
                new_tris.append([v0, v2, v1])
    except Exception:
        # Fallback: fan to centroid
        centroid_flat = last_pts.mean(axis=0)
        cent_idx = vert_offset + len(new_verts)
        new_verts.append(centroid_flat)
        n_last = len(last_ring)
        for i in range(n_last):
            i_next = (i + 1) % n_last
            new_tris.append([last_ring[i], last_ring[i_next], cent_idx])

    return new_verts, new_tris


def make_watertight(
    top_mesh: o3d.geometry.TriangleMesh,
    floor_normal: np.ndarray,
    floor_d: float,
    voxel_m: float,
    cap_depth_ratio: float = 0.3,
) -> o3d.geometry.TriangleMesh:
    """Close the TSDF mesh with a dome-shaped cap to make it watertight.

    The main boundary loop gets a smooth dome cap (concentric shrink rings).
    Small holes (<=20 vertices) get a simple fan cap.
    """
    from scipy.spatial import Delaunay

    if len(top_mesh.triangles) == 0:
        raise RuntimeError("Top mesh is empty; cannot create watertight closure.")

    floor_normal = floor_normal / np.linalg.norm(floor_normal)

    # Crop vertices above floor (allow slight dip below for TSDF artifacts)
    verts = np.asarray(top_mesh.vertices, dtype=np.float64)
    side = verts @ floor_normal + floor_d
    keep_mask = side >= -0.5 * voxel_m  # allow half-voxel below floor
    if keep_mask.sum() < 100:
        keep_mask = side >= -2.0 * voxel_m

    LOG.info("Cropping: keeping %d/%d vertices above floor", int(keep_mask.sum()), len(verts))

    # Use triangle-based filtering (more robust than vertex removal)
    tris = np.asarray(top_mesh.triangles)
    tri_keep = keep_mask[tris[:, 0]] & keep_mask[tris[:, 1]] & keep_mask[tris[:, 2]]
    bad_tris = ~tri_keep

    cropped = o3d.geometry.TriangleMesh(top_mesh)
    cropped.remove_triangles_by_mask(bad_tris)
    cropped.remove_unreferenced_vertices()
    cropped.remove_duplicated_vertices()
    cropped.remove_duplicated_triangles()
    cropped.remove_degenerate_triangles()
    cropped.remove_unreferenced_vertices()

    if len(cropped.triangles) > 0:
        try:
            clusters, sizes, _ = cropped.cluster_connected_triangles()
            clusters = np.asarray(clusters)
            sizes = np.asarray(sizes)
            if sizes.size > 0:
                threshold = max(50, int(0.05 * sizes.max()))
                bad = sizes[clusters] < threshold
                cropped.remove_triangles_by_mask(bad)
                cropped.remove_unreferenced_vertices()
                LOG.info("Kept %d/%d components (threshold=%d tris)",
                         int((sizes >= threshold).sum()), len(sizes), threshold)
        except Exception as e:
            LOG.warning("Component filtering in cap step failed: %s", e)

    LOG.info("Cropped mesh: %d verts, %d tris", len(cropped.vertices), len(cropped.triangles))

    # Find ALL boundary loops
    loops = _boundary_loops(cropped)
    if not loops:
        LOG.info("No open boundary; mesh already closed.")
        cropped.compute_vertex_normals()
        return cropped

    LOG.info("Found %d boundary loops (sizes: %s)",
             len(loops), [len(l) for l in sorted(loops, key=len, reverse=True)[:5]])

    # Cap every boundary loop to seal the mesh
    cropped_verts = np.asarray(cropped.vertices, dtype=np.float64)
    existing_tris = np.asarray(cropped.triangles)
    all_new_verts = []
    all_new_tris = []
    vert_offset = len(cropped_verts)

    # Compute stone height for dome depth calculation
    stone_height = float(np.ptp(cropped_verts @ floor_normal))

    # Sort loops by size (largest first) - largest loop gets dome cap
    loops_sorted = sorted(enumerate(loops), key=lambda x: len(x[1]), reverse=True)

    for rank, (loop_idx, loop) in enumerate(loops_sorted):
        if len(loop) < 3:
            continue

        boundary_pts = cropped_verts[loop]

        if len(loop) <= 20:
            centroid = boundary_pts.mean(axis=0)
            cent_idx = vert_offset + len(all_new_verts)
            all_new_verts.append(centroid)

            for i in range(len(loop)):
                v0 = loop[i]
                v1 = loop[(i + 1) % len(loop)]
                p0 = cropped_verts[v0]
                p1 = cropped_verts[v1]
                tri_n = np.cross(p1 - p0, centroid - p0)
                if tri_n @ floor_normal > 0:
                    all_new_tris.append([v0, cent_idx, v1])
                else:
                    all_new_tris.append([v0, v1, cent_idx])
        elif rank == 0 and cap_depth_ratio > 0:
            # Main boundary loop: use dome cap for realistic bottom surface
            LOG.info("Applying dome cap to main loop (%d verts, depth_ratio=%.2f)",
                     len(loop), cap_depth_ratio)
            dome_verts, dome_tris = _dome_cap(
                loop, cropped_verts, floor_normal, stone_height,
                depth_ratio=cap_depth_ratio, n_rings=4,
            )
            # Remap dome vertices/triangles
            for dv in dome_verts:
                all_new_verts.append(dv)
            for dt in dome_tris:
                all_new_tris.append(dt)
        else:
            # Secondary large loops: flat Delaunay cap
            tmp = np.array([1.0, 0.0, 0.0])
            if abs(floor_normal @ tmp) > 0.9:
                tmp = np.array([0.0, 1.0, 0.0])
            e1 = tmp - (tmp @ floor_normal) * floor_normal
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(floor_normal, e1)
            p0 = boundary_pts.mean(axis=0)

            pts_2d = np.column_stack([
                (boundary_pts - p0) @ e1,
                (boundary_pts - p0) @ e2,
            ])

            try:
                tri = Delaunay(pts_2d)
            except Exception as e:
                LOG.warning("Delaunay failed for loop %d: %s; using fan.", loop_idx, e)
                centroid = boundary_pts.mean(axis=0)
                cent_idx = vert_offset + len(all_new_verts)
                all_new_verts.append(centroid)
                for i in range(len(loop)):
                    all_new_tris.append([loop[i], loop[(i + 1) % len(loop)], cent_idx])
                continue

            from matplotlib.path import Path as MplPath
            poly_path = MplPath(pts_2d[list(range(len(pts_2d))) + [0]])
            centroids_2d = pts_2d[tri.simplices].mean(axis=1)
            inside = poly_path.contains_points(centroids_2d)
            cap_simplices = tri.simplices[inside]

            for simplex in cap_simplices:
                v0, v1, v2 = loop[simplex[0]], loop[simplex[1]], loop[simplex[2]]
                p0_ = cropped_verts[v0]
                p1_ = cropped_verts[v1]
                p2_ = cropped_verts[v2]
                tri_n = np.cross(p1_ - p0_, p2_ - p0_)
                if tri_n @ floor_normal > 0:
                    all_new_tris.append([v0, v2, v1])
                else:
                    all_new_tris.append([v0, v1, v2])

    # Build final mesh
    if all_new_verts:
        new_verts_arr = np.array(all_new_verts, dtype=np.float64)
        final_verts = np.vstack([cropped_verts, new_verts_arr])
    else:
        final_verts = cropped_verts

    if all_new_tris:
        new_tris_arr = np.array(all_new_tris, dtype=np.int64)
        all_tris = np.vstack([existing_tris, new_tris_arr])
    else:
        all_tris = existing_tris

    result = o3d.geometry.TriangleMesh()
    result.vertices = o3d.utility.Vector3dVector(final_verts)
    result.triangles = o3d.utility.Vector3iVector(all_tris.astype(np.int32))
    result.remove_duplicated_vertices()
    result.remove_duplicated_triangles()
    result.remove_degenerate_triangles()
    result.remove_unreferenced_vertices()
    result.compute_vertex_normals()

    LOG.info("Capped mesh: %d verts, %d tris", len(result.vertices), len(result.triangles))
    return result


def _point_in_polygon_2d(p: np.ndarray, poly: np.ndarray) -> bool:
    """Ray-cast point-in-polygon test (poly is Nx2, closed implicitly)."""
    x, y = float(p[0]), float(p[1])
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if ((y0 > y) != (y1 > y)) and (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-15) + x0):
            inside = not inside
    return inside


def _polygon_interior_point(uv: np.ndarray) -> np.ndarray:
    """Return a point guaranteed inside a simple 2D polygon (for safe fan caps)."""
    from scipy.spatial import ConvexHull

    c = uv.mean(axis=0)
    if _point_in_polygon_2d(c, uv):
        return c
    try:
        hull_i = ConvexHull(uv).vertices
        c = uv[hull_i].mean(axis=0)
        if _point_in_polygon_2d(c, uv):
            return c
    except Exception:
        pass
    # Midpoint of a chord guaranteed inside a simple polygon.
    for i in range(0, len(uv), max(1, len(uv) // 8)):
        j = (i + len(uv) // 2) % len(uv)
        c = 0.5 * (uv[i] + uv[j])
        if _point_in_polygon_2d(c, uv):
            return c
    return uv.mean(axis=0)


def _cap_floor_ring_interior(
    uv: np.ndarray,
    proj: np.ndarray,
    proj_idx: List[int],
    e1: np.ndarray,
    e2: np.ndarray,
    c0: np.ndarray,
    n: np.ndarray,
    vert_offset: int,
    new_verts: List[np.ndarray],
    new_tris: List[List[int]],
) -> int:
    """Triangulate a (possibly non-convex) floor ring via an interior Steiner point.

    Unlike a 3D centroid fan, this stays in the floor plane and does not
    self-intersect on voxelised stone footprints.
    """
    ip = _polygon_interior_point(uv)
    ip3 = c0 + ip[0] * e1 + ip[1] * e2
    cent_idx = vert_offset + len(new_verts)
    new_verts.append(ip3)
    m = len(proj_idx)
    for i in range(m):
        p0, p1 = proj_idx[i], proj_idx[(i + 1) % m]
        a, b, c = proj[i], proj[(i + 1) % m], ip3
        tn = np.cross(b - a, c - a)
        if tn @ n > 0:
            new_tris.append([p0, cent_idx, p1])
        else:
            new_tris.append([p0, p1, cent_idx])
    return 1


def _earclip_polygon(uv: np.ndarray) -> List[Tuple[int, int, int]]:
    """Ear-clip a simple 2D polygon into triangles (indices into uv).

    Unlike an unconstrained Delaunay filtered by "centroid inside the ring", this
    triangulates the polygon itself: the union of the triangles is exactly the
    polygon and every boundary edge of the result is a polygon edge. That is what
    lets the base cap seal against the vertical wall. A voxelised stone rim is
    strongly non-convex (hundreds of reflex vertices), which is precisely where
    the Delaunay-plus-filter approach leaves slivers and micro-holes.

    Returns [] if no valid ear can be found (caller should fall back).
    """
    n = len(uv)
    if n < 3:
        return []
    order = list(range(n))
    x, y = uv[:, 0], uv[:, 1]
    signed_area = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if signed_area < 0:  # normalise to counter-clockwise
        order.reverse()

    tris: List[Tuple[int, int, int]] = []
    guard = 0
    while len(order) > 3 and guard < 4 * n:
        guard += 1
        clipped = False
        for k in range(len(order)):
            i0 = order[(k - 1) % len(order)]
            i1 = order[k]
            i2 = order[(k + 1) % len(order)]
            a, b, c = uv[i0], uv[i1], uv[i2]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 0:
                continue  # reflex or degenerate corner, not an ear
            others = np.array([j for j in order if j not in (i0, i1, i2)], dtype=np.int64)
            if others.size:
                p = uv[others]
                d1 = (b[0]-a[0])*(p[:,1]-a[1]) - (b[1]-a[1])*(p[:,0]-a[0])
                d2 = (c[0]-b[0])*(p[:,1]-b[1]) - (c[1]-b[1])*(p[:,0]-b[0])
                d3 = (a[0]-c[0])*(p[:,1]-c[1]) - (a[1]-c[1])*(p[:,0]-c[0])
                if np.any((d1 >= 0) & (d2 >= 0) & (d3 >= 0)):
                    continue  # another vertex lies inside the candidate ear
            tris.append((i0, i1, i2))
            order.pop(k)
            clipped = True
            break
        if not clipped:
            return []
    if len(order) == 3:
        tris.append((order[0], order[1], order[2]))
    return tris


def _fan_cap(loop: List[int], verts: np.ndarray, ref_normal: np.ndarray,
             new_verts: List[np.ndarray], new_tris: List[List[int]],
             vert_offset: int, cap_pts: Optional[np.ndarray] = None) -> None:
    """Fan-triangulate a boundary loop to its centroid (topologically closes it).

    Every loop edge is used by exactly one fan triangle, so combined with the
    surface triangle already on that edge it becomes a shared (manifold) edge.
    If cap_pts is given, those (e.g. floor-projected) positions define the fan
    ring; otherwise the existing loop vertices are used in place.
    """
    m = len(loop)
    if cap_pts is None:
        centroid = verts[loop].mean(axis=0)
        cent_idx = vert_offset + len(new_verts)
        new_verts.append(centroid)
        for i in range(m):
            v0, v1 = loop[i], loop[(i + 1) % m]
            tn = np.cross(verts[v1] - verts[v0], centroid - verts[v0])
            if tn @ ref_normal > 0:
                new_tris.append([v0, cent_idx, v1])
            else:
                new_tris.append([v0, v1, cent_idx])


def _ease_round_profile(t: float) -> float:
    """Smooth 0→1 easing for a rounded rim-to-floor transition (cosine)."""
    return 0.5 - 0.5 * np.cos(np.pi * t)


def _stitch_quad_ring(
    r0: List[int], r1: List[int], new_tris: List[List[int]],
) -> None:
    """Stitch two equal-length index rings with quad strips (two triangles each)."""
    m = len(r0)
    for i in range(m):
        j = (i + 1) % m
        a0, a1 = r0[i], r0[j]
        b0, b1 = r1[i], r1[j]
        new_tris.append([a0, a1, b1])
        new_tris.append([a0, b1, b0])


def _skirt_profile_point(
    rim: np.ndarray,
    floor_pt: np.ndarray,
    outward: np.ndarray,
    t: float,
    fillet_radius_m: float,
    min_straight_frac: float = 0.15,
) -> np.ndarray:
    """Rim→floor skirt profile with a true quarter-circle fillet.

    Phase 1: straight drop from the TSDF rim, tangent to the vertical side wall.
    Phase 2: circular quarter arc (radius R) tangent to vertical at the top and
    tangent to the flat floor at the bottom — visible as a clean quarter round
    in side view.
    """
    drop = floor_pt - rim
    h = float(np.linalg.norm(drop))
    if h < 1e-9:
        return floor_pt.copy()
    t = float(np.clip(t, 0.0, 1.0))
    down = drop / h
    ol = float(np.linalg.norm(outward))
    outward_u = outward / ol if ol > 1e-9 else outward
    inward = -outward_u

    # Fillet radius: explicit mm value, or 40 % of local skirt height.
    R = float(fillet_radius_m) if fillet_radius_m > 0 else 0.40 * h
    max_r = h * (1.0 - float(np.clip(min_straight_frac, 0.0, 0.90)))
    R = min(R, max_r)
    R = max(R, 1e-6)

    straight_len = h - R
    straight_frac = straight_len / h
    fillet_top = floor_pt - R * down
    center = fillet_top + R * inward

    if t <= straight_frac:
        alpha = t / straight_frac if straight_frac > 1e-9 else 1.0
        return rim + alpha * (fillet_top - rim)

    u = (t - straight_frac) / (1.0 - straight_frac)
    # Quarter-circle arc, theta 0→π/2:
    #   theta=0   → center + R*outward_u = fillet_top   (tangent = down)
    #   theta=π/2 → center + R*down     = floor_inset   (tangent = inward)
    theta = u * (np.pi / 2.0)
    return center + R * np.cos(theta) * outward_u + R * np.sin(theta) * down


def _skirt_ring_t(k: int, n_bevel: int, straight_frac: float) -> float:
    """Place ring *k* (1..n_bevel) with extra samples on the quarter arc."""
    straight_frac = float(np.clip(straight_frac, 0.05, 0.95))
    arc_frac = 1.0 - straight_frac
    n_arc = max(4, int(round(n_bevel * arc_frac)))
    n_arc = min(n_arc, n_bevel - 1)
    n_str = n_bevel - n_arc
    if k <= n_str:
        return straight_frac * (k / max(n_str, 1))
    j = k - n_str
    return straight_frac + arc_frac * (j / max(n_arc, 1))


def smooth_tsdf_surface(
    mesh: o3d.geometry.TriangleMesh,
    n_taubin: int = 10,
    spike_mult: float = 3.0,
    spike_ring: int = 2,
    spike_rounds: int = 3,
) -> o3d.geometry.TriangleMesh:
    """Remove outlier spike vertices then apply gentle Taubin smoothing.

    Only the TSDF stone surface is touched.  The quarter-round closure is built
    afterwards from the smoothed rim, so the base geometry is unaffected.

    spike_ring:   neighbourhood ring depth used to compute the reference mean
                  (default 2).  Using 2-ring neighbours catches multi-vertex
                  protrusion clusters that 1-ring detection misses because all
                  vertices in the cluster are near each other.
    spike_rounds: number of snap→update cycles before the Taubin pass
                  (default 3).  Each round re-evaluates displacements on the
                  already-corrected mesh so that cascaded clusters are removed.
    spike_mult:   vertices displaced more than spike_mult × median from their
                  k-ring mean are snapped to that mean.
    """
    if len(mesh.triangles) == 0:
        return mesh

    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    tris  = np.asarray(mesh.triangles)
    n_v   = len(verts)

    # Build 1-ring adjacency sets (deduplicated)
    adj1: List[set] = [set() for _ in range(n_v)]
    for t in tris:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            adj1[t[a]].add(int(t[b]))
            adj1[t[b]].add(int(t[a]))

    def _build_kring(adj1: List[set], k: int) -> List[set]:
        """Expand adj1 to k-ring neighbours (excluding self)."""
        adjk = [set(s) for s in adj1]
        for _ in range(k - 1):
            adjk_new = [set(s) for s in adjk]
            for i in range(n_v):
                for j in list(adjk[i]):
                    adjk_new[i].update(adj1[j])
                adjk_new[i].discard(i)
            adjk = adjk_new
        return adjk

    adjk = _build_kring(adj1, max(1, int(spike_ring)))

    total_snapped = 0
    for rnd in range(max(1, int(spike_rounds))):
        disp = np.zeros(n_v)
        neigh_mean = np.zeros_like(verts)
        for i, nb in enumerate(adjk):
            if nb:
                nm = verts[list(nb)].mean(axis=0)
                neigh_mean[i] = nm
                disp[i] = float(np.linalg.norm(verts[i] - nm))

        threshold = spike_mult * float(np.median(disp))
        spike_mask = disp > threshold
        n_snapped = int(spike_mask.sum())
        if n_snapped == 0:
            break
        verts[spike_mask] = neigh_mean[spike_mask]
        total_snapped += n_snapped
        LOG.info("Surface denoise round %d: snapped %d vertices (thr %.3f mm)",
                 rnd + 1, n_snapped, threshold * 1000)

    if total_snapped:
        mesh = o3d.geometry.TriangleMesh(mesh)
        mesh.vertices = o3d.utility.Vector3dVector(verts)

    # Gentle Taubin (λ/μ) smoothing — suppresses residual noise without
    # shrinkage.  Keep iterations low to preserve major stone shape.
    if n_taubin > 0:
        mesh = mesh.filter_smooth_taubin(
            number_of_iterations=n_taubin,
            lambda_filter=0.5,
            mu=-0.53,
        )
        LOG.info("Surface denoise: %d Taubin iterations (λ=0.5, μ=-0.53)", n_taubin)

    mesh.compute_vertex_normals()
    return mesh


def make_watertight_flat(
    top_mesh: o3d.geometry.TriangleMesh,
    floor_normal: np.ndarray,
    floor_d: float,
    voxel_m: float,
    fill_hole_m: float = 3.0e-3,
    bevel_rings: int = 6,
    fillet_radius_m: float = 0.0,
    bevel_hang_frac: float = 0.50,
    base_crop_m: float = 0.0,
) -> Tuple[o3d.geometry.TriangleMesh, bool, bool]:
    """Close the TSDF top surface into a watertight solid with a FLAT base.

    Preserves the fused TSDF top/side triangles. Only adds a short skirt from the
    bottom rim ring down to the resting plane and a flat interior cap. Small
    interior holes are filled only after the base is closed so the large bottom
    opening is not distorted.

    Returns (mesh, is_watertight, is_edge_manifold).
    """
    if len(top_mesh.triangles) == 0:
        raise RuntimeError("Top mesh is empty; cannot close.")
    n = np.asarray(floor_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)

    # --- clean + crop at floor -------------------------------------------------
    mesh = keep_largest_component(top_mesh)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    side = verts @ n + floor_d
    # Standard floor crop (keeps floor skirt away from new closure walls).
    keep_mask = side >= 0.25 * voxel_m
    if int(keep_mask.sum()) < 100:
        keep_mask = side >= -0.5 * voxel_m
    # Optional extra crop: removes near-floor ragged fragments that are not part
    # of the clean stone surface (common on large stones with sparse floor coverage).
    if base_crop_m > 0:
        keep_mask = keep_mask & (side >= float(base_crop_m))
    tris = np.asarray(mesh.triangles)
    tri_keep = keep_mask[tris[:, 0]] & keep_mask[tris[:, 1]] & keep_mask[tris[:, 2]]
    cropped = o3d.geometry.TriangleMesh(mesh)
    cropped.remove_triangles_by_mask(~tri_keep)
    cropped.remove_unreferenced_vertices()
    cropped.remove_duplicated_vertices()
    cropped.remove_duplicated_triangles()
    cropped.remove_degenerate_triangles()
    try:
        cropped.remove_non_manifold_edges()
    except Exception:
        pass
    cropped = keep_largest_component(cropped)
    cropped.compute_vertex_normals()
    LOG.info("Flat closure: cropped to %d verts, %d tris (base_crop=%.1f mm)",
             len(cropped.vertices), len(cropped.triangles), base_crop_m * 1000)

    # --- pre-fill small interior holes before the main closure -----------------
    # Large stones (or those with sparse floor coverage) often have 10-40 tiny
    # holes in the TSDF surface much smaller than the main floor opening.
    # Fan-capping them first gives a clean single-loop rim for the skirt builder
    # and prevents artifacts from propagating to the base edge.
    _pre_loops = _boundary_loops(cropped)
    if len(_pre_loops) > 1:
        _sorted_pre = sorted(_pre_loops, key=len, reverse=True)
        _main_sz = len(_sorted_pre[0])
        _pv = np.asarray(cropped.vertices, dtype=np.float64)
        _pe = np.asarray(cropped.triangles).tolist()
        _extra_v: List[np.ndarray] = []
        _extra_t: List[List[int]] = []
        _n_pre = 0
        _pv_base = len(_pv)   # fixed — _fan_cap tracks position via len(_extra_v)
        for _hole in _sorted_pre[1:]:
            if len(_hole) < 3 or len(_hole) > _main_sz * 0.20:
                continue
            _fan_cap(_hole, _pv, n, _extra_v, _extra_t, _pv_base)
            _n_pre += 1
        if _n_pre:
            _all_v = (np.vstack([_pv, np.array(_extra_v, dtype=np.float64)])
                      if _extra_v else _pv)
            _all_t = np.vstack([_pe, _extra_t]) if _extra_t else np.array(_pe)
            _pre_mesh = o3d.geometry.TriangleMesh()
            _pre_mesh.vertices  = o3d.utility.Vector3dVector(_all_v)
            _pre_mesh.triangles = o3d.utility.Vector3iVector(_all_t.astype(np.int32))
            _pre_mesh.remove_duplicated_vertices()
            _pre_mesh.remove_duplicated_triangles()
            _pre_mesh.remove_degenerate_triangles()
            _pre_mesh.remove_unreferenced_vertices()
            cropped = keep_largest_component(_pre_mesh)
            cropped.compute_vertex_normals()
            LOG.info("Flat closure: pre-filled %d small interior holes; "
                     "remaining loops: %d", _n_pre, len(_boundary_loops(cropped)))

    # --- close boundary loops (base first; do NOT fill_holes before this) ------
    loops = _boundary_loops(cropped)
    if not loops:
        cropped.compute_vertex_normals()
        return cropped, cropped.is_watertight(), cropped.is_edge_manifold()

    LOG.info("Flat closure: %d boundary loops (sizes: %s)",
             len(loops), [len(l) for l in sorted(loops, key=len, reverse=True)[:5]])

    cropped_verts = np.asarray(cropped.vertices, dtype=np.float64)
    existing_tris = np.asarray(cropped.triangles)
    new_verts: List[np.ndarray] = []
    new_tris: List[List[int]] = []
    vert_offset = len(cropped_verts)

    loops_sorted = sorted(loops, key=len, reverse=True)
    for rank, loop in enumerate(loops_sorted):
        if len(loop) < 3:
            continue
        if rank == 0:
            # Base opening: rounded skirt from the rim ring down to the floor plane,
            # then a flat interior cap. Cosine easing between rim and floor gives a
            # smooth rounded edge instead of a sharp vertical wall.
            bpts = cropped_verts[loop]
            proj = bpts - ((bpts @ n + floor_d)[:, None]) * n[None, :]
            m = len(loop)
            outward_dirs = np.zeros((m, 3), dtype=np.float64)
            drops = proj - bpts
            drop_lens = np.linalg.norm(drops, axis=1)
            # Outward = from floor-ring centroid toward each rim vertex, projected
            # onto the floor plane.  Centroid-based is guaranteed stable on open-mesh
            # boundary rings where vertex normals can be unreliable.
            center_floor = proj.mean(axis=0)
            for i in range(m):
                out = proj[i] - center_floor
                out = out - (out @ n) * n
                ln = float(np.linalg.norm(out))
                if ln > 1e-9:
                    outward_dirs[i] = out / ln
                else:
                    tang = bpts[(i + 1) % m] - bpts[(i - 1) % m]
                    tang = tang - (tang @ n) * n
                    tn = np.linalg.norm(tang)
                    outward_dirs[i] = (np.cross(n, tang / tn) if tn > 1e-9
                                       else np.cross(n, np.array([1.0, 0.0, 0.0])))

            R_m = float(fillet_radius_m)
            min_str = float(np.clip(bevel_hang_frac, 0.0, 0.90))

            # Floor ring sits at the inward end of the quarter arc (flat-cap edge).
            floor_pts = np.zeros_like(proj)
            proj_idx: List[int] = []
            radii: List[float] = []
            straight_fracs: List[float] = []
            for i in range(m):
                hi = float(drop_lens[i])
                Ri = R_m if R_m > 0 else 0.40 * hi
                Ri = min(Ri, hi * (1.0 - min_str))
                Ri = max(Ri, 1e-6)
                radii.append(Ri)
                straight_fracs.append((hi - Ri) / hi if hi > 1e-9 else 1.0)
                floor_pts[i] = proj[i] + Ri * (-outward_dirs[i])
                proj_idx.append(vert_offset + len(new_verts))
                new_verts.append(floor_pts[i])

            avg_sf = float(np.mean(straight_fracs)) if straight_fracs else 0.5
            rings: List[List[int]] = [list(loop)]
            n_bevel = max(0, int(bevel_rings))
            for k in range(1, n_bevel + 1):
                t_ring = _skirt_ring_t(k, n_bevel, avg_sf)
                ring_idx: List[int] = []
                for i in range(m):
                    pt = _skirt_profile_point(
                        bpts[i], proj[i], outward_dirs[i], t_ring,
                        radii[i], min_str)
                    ring_idx.append(vert_offset + len(new_verts))
                    new_verts.append(pt)
                rings.append(ring_idx)
            rings.append(proj_idx)
            for r in range(len(rings) - 1):
                _stitch_quad_ring(rings[r], rings[r + 1], new_tris)
            if n_bevel > 0:
                avg_r = float(np.mean(radii)) if radii else 0.0
                LOG.info("Flat closure: quarter-round skirt %d rings, R≈%.2f mm, "
                         "straight≈%.0f%%",
                         n_bevel, avg_r * 1000, 100.0 * avg_sf)
            # Flat cap on the floor ring (inward edge of the quarter arc).
            capped = False
            try:
                tmp = np.array([1.0, 0.0, 0.0])
                if abs(n @ tmp) > 0.9:
                    tmp = np.array([0.0, 1.0, 0.0])
                e1 = tmp - (tmp @ n) * n
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(n, e1)
                c0 = floor_pts.mean(axis=0)
                uv = np.column_stack([(floor_pts - c0) @ e1, (floor_pts - c0) @ e2])
                n_cap = _cap_floor_ring_interior(
                    uv, floor_pts, proj_idx, e1, e2, c0, n,
                    vert_offset, new_verts, new_tris)
                capped = n_cap > 0
                if capped:
                    LOG.info("Flat closure: base cap via interior-point fan (%d ring verts)",
                             m)
            except Exception as e:
                LOG.warning("Interior-point base cap failed (%s); trying ear-clip.", e)
            if not capped:
                try:
                    ear_tris = _earclip_polygon(uv)
                    if ear_tris:
                        for s0, s1, s2 in ear_tris:
                            p0, p1, p2 = proj_idx[s0], proj_idx[s1], proj_idx[s2]
                            tn = np.cross(proj[s1] - proj[s0], proj[s2] - proj[s0])
                            if tn @ n > 0:
                                new_tris.append([p0, p2, p1])
                            else:
                                new_tris.append([p0, p1, p2])
                        capped = True
                        LOG.info("Flat closure: base cap via ear-clipping (%d tris)",
                                 len(ear_tris))
                except Exception as e:
                    LOG.warning("Ear-clip base cap failed (%s).", e)
            if not capped:
                LOG.warning("All base-cap methods failed; using 3D centroid fan.")
                centroid = proj.mean(axis=0)
                cent_idx = vert_offset + len(new_verts)
                new_verts.append(centroid)
                for i in range(m):
                    p0, p1 = proj_idx[i], proj_idx[(i + 1) % m]
                    new_tris.append([p0, cent_idx, p1])
        else:
            # Residual interior hole: simple in-place fan cap.
            _fan_cap(loop, cropped_verts, n, new_verts, new_tris, vert_offset)

    final_verts = (np.vstack([cropped_verts, np.array(new_verts, dtype=np.float64)])
                   if new_verts else cropped_verts)
    all_tris = (np.vstack([existing_tris, np.array(new_tris, dtype=np.int64)])
                if new_tris else existing_tris)

    result = o3d.geometry.TriangleMesh()
    result.vertices = o3d.utility.Vector3dVector(final_verts)
    result.triangles = o3d.utility.Vector3iVector(all_tris.astype(np.int32))
    result.remove_duplicated_vertices()
    result.remove_duplicated_triangles()
    result.remove_degenerate_triangles()
    result.remove_unreferenced_vertices()
    result.compute_vertex_normals()

    wt = result.is_watertight()
    em = result.is_edge_manifold()
    LOG.info("Flat closure (hand-built): %d verts, %d tris, watertight=%s edge_manifold=%s",
             len(result.vertices), len(result.triangles), wt, em)

    # Fill only tiny interior holes left after the base is closed (never before).
    if fill_hole_m > 0 and not wt:
        try:
            tmesh = o3d.t.geometry.TriangleMesh.from_legacy(result)
            filled = tmesh.fill_holes(hole_size=float(fill_hole_m)).to_legacy()
            filled.remove_duplicated_vertices()
            filled.remove_degenerate_triangles()
            filled.remove_unreferenced_vertices()
            if len(filled.triangles) >= len(result.triangles):
                result = keep_largest_component(filled)
                wt = result.is_watertight()
                em = result.is_edge_manifold()
                LOG.info("Flat closure: after post-cap fill_holes(%.1fmm) %d verts, %d tris, "
                         "watertight=%s",
                         fill_hole_m * 1000, len(result.vertices), len(result.triangles), wt)
        except Exception as e:
            LOG.warning("Post-cap fill_holes failed: %s", e)

    # Final robust repair for residual micro-defects (non-manifold slivers etc.).
    if not wt:
        repaired = _repair_to_watertight(result)
        if repaired is not result and repaired.is_watertight():
            result = repaired
            wt = True
            em = result.is_edge_manifold()
            LOG.info("Flat closure (pymeshfix-repaired): %d verts, %d tris, "
                     "watertight=%s edge_manifold=%s",
                     len(result.vertices), len(result.triangles), wt, em)

    return result, wt, em


def poisson_reconstruct(
    pcd: o3d.geometry.PointCloud, depth: int = 9, density_quantile: float = 0.01
) -> o3d.geometry.TriangleMesh:
    """Screened Poisson surface reconstruction (produces watertight mesh)."""
    if not pcd.has_normals():
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.003, max_nn=40)
        )
    # Orient normals outward (toward a point above the stone)
    pcd.orient_normals_towards_camera_location(np.array([0.0, 0.5, 0.0]))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth, linear_fit=True,
    )
    # Trim low-density vertices only if quantile > 0
    if density_quantile > 0:
        densities = np.asarray(densities)
        if densities.size > 0:
            threshold = np.quantile(densities, density_quantile)
            verts_to_remove = densities < threshold
            mesh.remove_vertices_by_mask(verts_to_remove)
    mesh.compute_vertex_normals()
    LOG.info("Poisson mesh: %d verts, %d tris (quantile=%.3f)",
             len(mesh.vertices), len(mesh.triangles), density_quantile)
    return mesh


def poisson_flat_solid(
    stone_pcd: o3d.geometry.PointCloud,
    floor_normal: np.ndarray,
    floor_d: float,
    voxel_m: float,
    density_quantile: float = 0.02,
) -> Tuple[o3d.geometry.TriangleMesh, bool, bool]:
    """Guaranteed-closed fallback: Poisson over the stone points plus a synthetic
    floor disk under the footprint (downward normals), giving a watertight solid
    with a flat bottom on the resting plane. Returns (mesh, watertight, manifold).
    """
    from scipy.spatial import ConvexHull, Delaunay

    n = np.asarray(floor_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    pts = np.asarray(stone_pcd.points, dtype=np.float64)
    if len(pts) < 50:
        raise RuntimeError("Too few stone points for Poisson fallback.")

    # In-plane basis.
    tmp = np.array([1.0, 0.0, 0.0])
    if abs(n @ tmp) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    e1 = tmp - (tmp @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    uv = np.column_stack([pts @ e1, pts @ e2])

    # Floor grid inside the footprint hull.
    step = max(voxel_m, 3.0e-4)
    gu = np.arange(uv[:, 0].min(), uv[:, 0].max() + step, step)
    gv = np.arange(uv[:, 1].min(), uv[:, 1].max() + step, step)
    UU, VV = np.meshgrid(gu, gv)
    grid_uv = np.column_stack([UU.ravel(), VV.ravel()])
    try:
        hull = ConvexHull(uv)
        dt = Delaunay(uv[hull.vertices])
        grid_uv = grid_uv[dt.find_simplex(grid_uv) >= 0]
    except Exception as e:
        LOG.warning("Footprint hull failed (%s); using bbox floor.", e)
    floor_pts = (grid_uv[:, 0:1] * e1[None, :] + grid_uv[:, 1:2] * e2[None, :]
                 + (-floor_d) * n[None, :])
    floor_normals = np.tile(-n, (len(floor_pts), 1))

    # Stone normals oriented outward (up, away from the resting plane).
    stone = o3d.geometry.PointCloud(stone_pcd)
    if not stone.has_normals():
        stone.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=6 * voxel_m, max_nn=40))
    stone.orient_normals_towards_camera_location(pts.mean(axis=0) + 100.0 * n)

    solid = o3d.geometry.PointCloud()
    solid.points = o3d.utility.Vector3dVector(np.vstack([pts, floor_pts]))
    solid.normals = o3d.utility.Vector3dVector(
        np.vstack([np.asarray(stone.normals), floor_normals]))
    LOG.info("Poisson-flat fallback: %d stone + %d floor points", len(pts), len(floor_pts))

    raw, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        solid, depth=9, linear_fit=True)
    raw = keep_largest_component(raw)
    raw.remove_duplicated_vertices()
    raw.remove_degenerate_triangles()
    raw.remove_unreferenced_vertices()
    raw.compute_vertex_normals()

    # Density trimming yields a nicer shape but reopens the surface; keep it only
    # if it stays watertight, otherwise fall back to the (closed) untrimmed mesh.
    mesh = raw
    densities = np.asarray(densities)
    if density_quantile > 0 and densities.size > 0:
        trimmed = o3d.geometry.TriangleMesh(raw)
        # densities align to the raw Poisson vertices; recompute on the raw mesh.
        raw2, dens2 = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            solid, depth=9, linear_fit=True)
        dens2 = np.asarray(dens2)
        raw2.remove_vertices_by_mask(dens2 < np.quantile(dens2, density_quantile))
        raw2 = keep_largest_component(raw2)
        raw2.remove_duplicated_vertices()
        raw2.remove_degenerate_triangles()
        raw2.remove_unreferenced_vertices()
        raw2.compute_vertex_normals()
        if raw2.is_watertight():
            mesh = raw2

    wt = mesh.is_watertight()
    if not wt:
        repaired = _pymeshfix_repair(mesh)
        if repaired is not mesh and repaired.is_watertight():
            mesh = repaired
            wt = True
    em = mesh.is_edge_manifold()
    LOG.info("Poisson-flat solid: %d verts, %d tris, watertight=%s edge_manifold=%s",
             len(mesh.vertices), len(mesh.triangles), wt, em)
    return mesh, wt, em


def make_heightfield_solid(
    stone_pcd: o3d.geometry.PointCloud,
    floor_normal: np.ndarray,
    floor_d: float,
    cell_m: float = 1.0e-3,
    height_pct: float = 92.0,
    min_pts: int = 2,
    min_height_m: float = 2.0e-4,
) -> Tuple[o3d.geometry.TriangleMesh, float]:
    """Build a GUARANTEED-watertight flat-based solid as a height-field extrusion.

    Physically models a stone resting on the floor: the top is the observed
    surface height above the resting plane, the sides drop straight down, and the
    base is flat on the plane. Constructed on a regular grid, so the result is
    edge/vertex-manifold, non-self-intersecting and watertight by construction,
    independent of registration noise. Returns (mesh, analytic_volume_m3).

    The analytic volume (sum of column heights x cell area) is exact for the
    height field and is used as the reported volume; get_volume() on the returned
    mesh matches it.
    """
    from scipy import ndimage
    from scipy.interpolate import griddata

    n = np.asarray(floor_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    pts = np.asarray(stone_pcd.points, dtype=np.float64)
    if len(pts) < 50:
        raise RuntimeError("Too few stone points for height-field solid.")

    tmp = np.array([1.0, 0.0, 0.0])
    if abs(n @ tmp) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    e1 = tmp - (tmp @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    u = pts @ e1
    v = pts @ e2
    h = pts @ n + floor_d
    umin, vmin = u.min(), v.min()
    iu = np.floor((u - umin) / cell_m).astype(int)
    iv = np.floor((v - vmin) / cell_m).astype(int)
    nu, nv = int(iu.max()) + 2, int(iv.max()) + 2

    H = np.full((nu, nv), np.nan)
    C = np.zeros((nu, nv), dtype=int)
    lin = iu * nv + iv
    order = np.argsort(lin)
    lin_s, h_s = lin[order], h[order]
    uniq, starts = np.unique(lin_s, return_index=True)
    starts = list(starts) + [len(lin_s)]
    for k, c in enumerate(uniq):
        seg = h_s[starts[k]:starts[k + 1]]
        C[c // nv, c % nv] = len(seg)
        H[c // nv, c % nv] = np.percentile(seg, height_pct)

    active = C >= min_pts
    lbl, nl = ndimage.label(active)
    if nl > 1:
        sizes = ndimage.sum(np.ones_like(lbl), lbl, range(1, nl + 1))
        active = lbl == (int(np.argmax(sizes)) + 1)
    active = ndimage.binary_fill_holes(active)

    known = ~np.isnan(H)
    if (active & ~known).any():
        yk, xk = np.where(known)
        yq, xq = np.where(active & ~known)
        H[yq, xq] = griddata((yk, xk), H[known], (yq, xq), method="nearest")
    # Clamp the top above the resting plane so walls never invert (no self-int).
    H = np.where(active, np.maximum(H, min_height_m), 0.0)

    cellact = active[:-1, :-1] & active[1:, :-1] & active[:-1, 1:] & active[1:, 1:]
    if not cellact.any():
        raise RuntimeError("Height-field footprint collapsed; check floor/scale.")

    node_id = -np.ones((nu, nv), dtype=int)
    verts: List[np.ndarray] = []
    k = 0
    for i in range(nu):
        for j in range(nv):
            if active[i, j]:
                node_id[i, j] = k
                k += 1
                base = (umin + i * cell_m) * e1 + (vmin + j * cell_m) * e2 - floor_d * n
                verts.append(base + H[i, j] * n)
    ntop = k
    for i in range(nu):
        for j in range(nv):
            if active[i, j]:
                base = (umin + i * cell_m) * e1 + (vmin + j * cell_m) * e2 - floor_d * n
                verts.append(base)

    def T(i, j):
        return node_id[i, j]

    def B(i, j):
        return node_id[i, j] + ntop

    H0, W0 = cellact.shape

    def ca(i, j):
        return 0 <= i < H0 and 0 <= j < W0 and cellact[i, j]

    tris: List[List[int]] = []
    ci, cj = np.where(cellact)
    for i, j in zip(ci.tolist(), cj.tolist()):
        a, b, c, e = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
        tris += [[T(*a), T(*b), T(*c)], [T(*a), T(*c), T(*e)]]      # top
        tris += [[B(*a), B(*c), B(*b)], [B(*a), B(*e), B(*c)]]      # bottom (flat)
        if not ca(i, j - 1):
            A, N = a, b
            tris += [[T(*A), B(*N), B(*A)], [T(*A), T(*N), B(*N)]]
        if not ca(i, j + 1):
            A, N = e, c
            tris += [[T(*A), B(*A), B(*N)], [T(*A), B(*N), T(*N)]]
        if not ca(i - 1, j):
            A, N = a, e
            tris += [[T(*A), B(*A), B(*N)], [T(*A), B(*N), T(*N)]]
        if not ca(i + 1, j):
            A, N = b, c
            tris += [[T(*A), B(*N), B(*A)], [T(*A), T(*N), B(*N)]]

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(verts, dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(tris, dtype=np.int32))
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.orient_triangles()
    mesh.compute_vertex_normals()

    heights = np.where(cellact,
                       (H[:-1, :-1] + H[1:, :-1] + H[:-1, 1:] + H[1:, 1:]) / 4.0, 0.0)
    volume_m3 = float(np.sum(heights) * cell_m * cell_m)

    # A few checkerboard cell pinches can leave non-manifold edges; the mesh is
    # clean and non-self-intersecting, so pymeshfix resolves them fast (~0.4 s).
    if not mesh.is_watertight():
        repaired = _pymeshfix_repair(mesh)
        if repaired is not mesh and repaired.is_watertight():
            mesh = repaired

    LOG.info("Height-field solid: %d verts, %d tris, watertight=%s self_int=%s, "
             "analytic vol=%.1f mm^3",
             len(mesh.vertices), len(mesh.triangles), mesh.is_watertight(),
             mesh.is_self_intersecting(), volume_m3 * 1e9)
    return mesh, volume_m3


def build_cylindrical_prior(
    points: np.ndarray,
    center3d: np.ndarray,
    up: np.ndarray,
    floor_d: float = 0.0,
    n_phi: int = 180,
    cell_y_m: float = 1.0e-3,
    radius_pct: float = 92.0,
    flare_guard: bool = True,
    min_r_m: float = 2.0e-4,
) -> Tuple[o3d.geometry.TriangleMesh, float, float]:
    """Turntable shape prior: a robust radius envelope r(phi, y) about the axis.

    Models the stone as a star-convex body of revolution-ish shape: for every
    azimuth ``phi`` about the vertical rotation axis and height ``y`` above the
    resting plane, the outer surface radius is a robust percentile of the
    observed point radii. Empty (phi, y) cells are gap-filled by wrap-around
    interpolation over phi and linear interpolation over y, so missing angular
    sectors (few/uneven views) and occluded bands are recovered. The result is
    closed with a top cap and a flat base on the resting plane, giving a
    watertight, single-component mesh by construction.

    This is appropriate for convex-ish gemstones; it cannot represent deep
    concavities (radius is single-valued per phi, y). Returns
    (mesh, volume_m3, angular_coverage_fraction).
    """
    from scipy import ndimage

    n = np.asarray(up, dtype=np.float64)
    n = n / (np.linalg.norm(n) + 1e-12)
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 50:
        raise RuntimeError("Too few points for cylindrical prior.")

    tmp = np.array([1.0, 0.0, 0.0])
    if abs(n @ tmp) > 0.9:
        tmp = np.array([0.0, 1.0, 0.0])
    e1 = tmp - (tmp @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    # Put the axis point onto the resting plane so the base sits at y = 0.
    c = np.asarray(center3d, dtype=np.float64)
    center_floor = c - (c @ n + floor_d) * n

    rel = pts - center_floor
    y = rel @ n
    a = rel @ e1
    b = rel @ e2
    r = np.hypot(a, b)
    phi = np.arctan2(b, a)

    # Keep points above the plane (small negative tolerance for noise).
    valid = y > -2.0e-3
    y = np.clip(y[valid], 0.0, None)
    r = r[valid]
    phi = phi[valid]
    if len(y) < 50:
        raise RuntimeError("Too few above-plane points for cylindrical prior.")

    y_max = float(np.percentile(y, 99.5))
    ny = max(int(math.ceil(y_max / cell_y_m)) + 1, 3)
    dphi = 2.0 * math.pi / n_phi
    iphi = (np.floor((phi + math.pi) / dphi).astype(int)) % n_phi
    iy = np.clip(np.round(y / cell_y_m).astype(int), 0, ny - 1)

    R = np.zeros((n_phi, ny))
    support = np.zeros((n_phi, ny), dtype=int)
    lin = iphi * ny + iy
    order = np.argsort(lin)
    lin_s, r_s = lin[order], r[order]
    uniq, starts = np.unique(lin_s, return_index=True)
    starts = list(starts) + [len(lin_s)]
    for k, cell in enumerate(uniq):
        seg = r_s[starts[k]:starts[k + 1]]
        R[cell // ny, cell % ny] = np.percentile(seg, radius_pct)
        support[cell // ny, cell % ny] = len(seg)

    coverage = float((support.sum(axis=1) > 0).mean())

    phi_centers = -math.pi + (np.arange(n_phi) + 0.5) * dphi
    # Fill gaps along phi (wrap-around) for each height row.
    for j in range(ny):
        known = support[:, j] > 0
        if known.any() and not known.all():
            xp = np.concatenate([phi_centers[known] - 2 * math.pi,
                                 phi_centers[known],
                                 phi_centers[known] + 2 * math.pi])
            fp = np.concatenate([R[known, j], R[known, j], R[known, j]])
            o = np.argsort(xp)
            R[~known, j] = np.interp(phi_centers[~known], xp[o], fp[o])
    # Fill fully-empty height rows by interpolating each phi column over y.
    row_has = support.sum(axis=0) > 0
    if not row_has.any():
        raise RuntimeError("Cylindrical prior: no supported cells.")
    jj = np.where(row_has)[0]
    empties = np.where(~row_has)[0]
    if empties.size:
        for i in range(n_phi):
            R[i, empties] = np.interp(empties, jj, R[i, jj])

    # Smooth: a circular median first removes isolated radial spikes from
    # single-view sectors (common with sparse/uneven real captures), then a mean
    # blur over phi (wrap) and y rounds the surface.
    R = ndimage.median_filter(R, size=(5, 1), mode="wrap")
    R = ndimage.uniform_filter1d(R, size=5, axis=0, mode="wrap")
    R = ndimage.uniform_filter1d(R, size=3, axis=1, mode="nearest")

    # Near-base flare guard: the base must not bulge wider than the body just
    # above it (suppresses the depth/segmentation contact halo and the floor-bleed
    # skirt that inflates the base cross-section). The reference is a robust upper
    # radius of the lower body (not the max, which the skirt itself would inflate).
    if flare_guard:
        y_centers = np.arange(ny) * cell_y_m
        # The contact halo/floor-bleed skirt lives in the lowest few mm; above it
        # the radius tapers monotonically, so reference the clean lower body.
        base_cut = max(4.0e-3, 0.20 * y_max)
        body = y_centers > base_cut
        if body.any():
            body_ref = np.percentile(R[:, body], 75, axis=1)
            base_cols = np.where(~body)[0]
            for j in base_cols:
                R[:, j] = np.minimum(R[:, j], body_ref)

    R = np.maximum(R, min_r_m)

    # --- build closed cylindrical mesh -----------------------------------------
    verts: List[np.ndarray] = []
    for j in range(ny):
        yj = j * cell_y_m
        for i in range(n_phi):
            p = (center_floor + yj * n
                 + R[i, j] * (math.cos(phi_centers[i]) * e1
                              + math.sin(phi_centers[i]) * e2))
            verts.append(p)

    def vid(i, j):
        return j * n_phi + (i % n_phi)

    tris: List[List[int]] = []
    # Side surface (wrap in phi).
    for j in range(ny - 1):
        for i in range(n_phi):
            a0 = vid(i, j)
            a1 = vid(i + 1, j)
            b0 = vid(i, j + 1)
            b1 = vid(i + 1, j + 1)
            tris.append([a0, a1, b1])
            tris.append([a0, b1, b0])

    # Top cap: fan the top ring to its centroid apex.
    top_ring = np.array([verts[vid(i, ny - 1)] for i in range(n_phi)])
    apex_idx = len(verts)
    verts.append(top_ring.mean(axis=0))
    for i in range(n_phi):
        t0, t1 = vid(i, ny - 1), vid(i + 1, ny - 1)
        tn = np.cross(verts[t1] - verts[t0], verts[apex_idx] - verts[t0])
        if tn @ n >= 0:
            tris.append([t0, t1, apex_idx])
        else:
            tris.append([t0, apex_idx, t1])

    # Flat base: fan the base ring (j=0) to the axis point on the resting plane.
    base_idx = len(verts)
    verts.append(center_floor.copy())
    for i in range(n_phi):
        b0, b1 = vid(i, 0), vid(i + 1, 0)
        # Base faces downward (-n).
        tn = np.cross(verts[b1] - verts[b0], verts[base_idx] - verts[b0])
        if tn @ n <= 0:
            tris.append([b0, b1, base_idx])
        else:
            tris.append([b0, base_idx, b1])

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(verts, dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(tris, dtype=np.int32))
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.orient_triangles()
    mesh.compute_vertex_normals()

    # Analytic volume: sum of disk-sector wedges per (phi, y-layer).
    r_avg = 0.5 * (R[:, :-1] + R[:, 1:])
    volume_m3 = float(np.sum(0.5 * r_avg ** 2 * dphi) * cell_y_m)
    try:
        gv = abs(mesh.get_volume())
        if gv > 0:
            volume_m3 = gv
    except Exception:
        pass

    LOG.info("Cylindrical prior: %d verts, %d tris, watertight=%s, coverage=%.0f%%, "
             "vol=%.1f mm^3", len(mesh.vertices), len(mesh.triangles),
             mesh.is_watertight(), coverage * 100, volume_m3 * 1e9)
    return mesh, volume_m3, coverage


# ---------------------------------------------------------------------------
# Merge point clouds
# ---------------------------------------------------------------------------
def merge_pointclouds(
    pcds: List[o3d.geometry.PointCloud],
    poses: List[np.ndarray],
    voxel: float,
) -> o3d.geometry.PointCloud:
    merged = o3d.geometry.PointCloud()
    for pcd, T in zip(pcds, poses):
        cp = o3d.geometry.PointCloud(pcd)
        cp.transform(T)
        merged += cp
    merged = merged.voxel_down_sample(voxel)
    merged, _ = merged.remove_statistical_outlier(nb_neighbors=30, std_ratio=2.0)
    merged.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=6 * voxel, max_nn=40)
    )
    return merged


def masked_frame_points(frame: Frame, K: Intrinsics) -> np.ndarray:
    """Full-resolution stone points in the camera frame (same as *_stone.ply)."""
    pts, _ = masked_frame_points_and_weights(frame, K)
    return pts


def masked_frame_points_and_weights(
    frame: Frame, K: Intrinsics,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stone points plus a per-point view quality weight in [0.05, 1].

    Higher near the image centre and away from the mask silhouette, so the
    more frontal / interior side of a view wins when two surfaces overlap.
    """
    ys, xs = np.where(frame.mask)
    zs = frame.depth[ys, xs].astype(np.float64)
    ok = np.isfinite(zs) & (zs > 0)
    ys, xs, zs = ys[ok], xs[ok], zs[ok]
    if zs.size == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    X = (xs - K.cx) * zs / K.fx
    Y = (ys - K.cy) * zs / K.fy
    pts = np.stack([X, Y, zs], axis=1)

    h, w = frame.mask.shape
    r = np.hypot((xs.astype(np.float64) - K.cx) / max(w, 1),
                 (ys.astype(np.float64) - K.cy) / max(h, 1))
    center_w = np.clip(1.0 - r, 0.05, 1.0)

    from scipy.ndimage import distance_transform_edt
    edt = distance_transform_edt(frame.mask)
    edge = edt[ys, xs].astype(np.float64)
    edge_max = float(edge.max()) if edge.size else 0.0
    edge_w = np.clip(edge / (edge_max + 1e-9), 0.05, 1.0)
    return pts, np.clip(center_w * edge_w, 0.05, 1.0)


def _transform_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    if pts.size == 0:
        return pts
    return (T[:3, :3] @ pts.T).T + T[:3, 3]


def _surface_hole_keys(
    pts: np.ndarray,
    voxel_m: float,
    min_neighbors: int = 8,
    centroid_max: float = 0.9,
) -> Tuple[np.ndarray, set]:
    """Voxel keys that sit in a surface gap, not in empty space outside the stone.

    Empty voxels next to the cloud are candidates. A hole is surrounded by
    occupied voxels (centroid of those neighbours stays near the empty cell);
    exterior space has neighbours on one side only.
    """
    if pts.shape[0] < 20 or voxel_m <= 0:
        return np.zeros(3), set()
    origin = pts.min(axis=0) - 0.5 * voxel_m
    keys = np.floor((pts - origin) / voxel_m).astype(np.int64)
    occ = set(map(tuple, keys.tolist()))
    candidates = set()
    for x, y, z in occ:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    k = (x + dx, y + dy, z + dz)
                    if k not in occ:
                        candidates.add(k)
    holes = set()
    for k in candidates:
        neigh = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    kk = (k[0] + dx, k[1] + dy, k[2] + dz)
                    if kk in occ:
                        neigh.append(kk)
        if len(neigh) < min_neighbors:
            continue
        c = np.mean(np.asarray(neigh, dtype=np.float64), axis=0)
        if float(np.linalg.norm(c - np.asarray(k, dtype=np.float64))) <= centroid_max:
            holes.add(k)
    return origin, holes


def _keys_of_points(pts: np.ndarray, origin: np.ndarray, voxel_m: float) -> np.ndarray:
    return np.floor((pts - origin) / voxel_m).astype(np.int64)


def fill_stitch_gaps(
    model: np.ndarray,
    frame_pts: List[np.ndarray],
    voxel_m: float = 0.8e-3,
    interp: bool = True,
) -> Tuple[np.ndarray, int, int]:
    """Fill gaps in a stitched surface.

    1. Prefer real segmented-frame points that land in detected surface holes
       (these were often dropped as 'overlap' because they sit near the hole rim).
    2. Any hole that no frame covers is filled by a point on the local plane
       fitted to neighbouring occupied voxels (shape from the surrounding surface).
    """
    if model.shape[0] < 50:
        return model, 0, 0
    origin, holes = _surface_hole_keys(model, voxel_m)
    if not holes:
        return model, 0, 0

    n_from_frames = 0
    added = []
    hole_set = holes
    for pts in frame_pts:
        if pts.size == 0 or not hole_set:
            continue
        keys = _keys_of_points(pts, origin, voxel_m)
        hit = np.fromiter((tuple(k) in hole_set for k in keys), dtype=bool, count=len(keys))
        if not hit.any():
            continue
        take = pts[hit]
        added.append(take)
        n_from_frames += int(take.shape[0])
        for k in keys[hit]:
            hole_set.discard(tuple(k.tolist()))
    if added:
        model = np.vstack([model] + added)
        LOG.info("Gap fill from segmented frames: +%d pts in hole voxels", n_from_frames)

    n_interp = 0
    if interp and hole_set:
        origin, holes = _surface_hole_keys(model, voxel_m)
        if holes:
            occ_keys = set(map(tuple, _keys_of_points(model, origin, voxel_m).tolist()))
            extra = []
            for k in holes:
                neigh_pts = []
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            kk = (k[0] + dx, k[1] + dy, k[2] + dz)
                            if kk in occ_keys:
                                neigh_pts.append(origin + (np.asarray(kk) + 0.5) * voxel_m)
                if len(neigh_pts) < 6:
                    continue
                P = np.asarray(neigh_pts, dtype=np.float64)
                c = P.mean(axis=0)
                _, _, vh = np.linalg.svd(P - c, full_matrices=False)
                nrm = vh[-1]
                q = origin + (np.asarray(k, dtype=np.float64) + 0.5) * voxel_m
                # Project the hole centre onto the local plane of the surround.
                extra.append(q - nrm * float((q - c) @ nrm))
            if extra:
                n_interp = len(extra)
                model = np.vstack([model, np.asarray(extra, dtype=np.float64)])
                LOG.info("Gap fill from local surface: +%d interpolated pts", n_interp)
    return model, n_from_frames, n_interp


def stitch_first_wins(
    frames: List[Frame],
    poses: List[np.ndarray],
    K: Intrinsics,
    overlap_m: float = 1.5e-3,
    fill_voxel_m: float = 0.8e-3,
    fill_interp: bool = True,
) -> o3d.geometry.PointCloud:
    """Build one surface by keeping the first view and adding only novel points.

    After poses are known: frame 0 is kept in full. Each later frame donates
    points farther than ``overlap_m`` from the growing model. Points that land
    in a surface hole (empty voxel surrounded by the current cloud) are kept
    even if they are closer than overlap_m, so a later segmented view can patch
    a gap. Remaining holes are filled from other frames, then by a local plane
    fit to the surrounding surface. No voxel downsample.
    """
    from scipy.spatial import cKDTree

    if not frames:
        return o3d.geometry.PointCloud()

    world_pts: List[np.ndarray] = [
        _transform_points(masked_frame_points(f, K), T)
        for f, T in zip(frames, poses)
    ]

    model = world_pts[0].copy()
    LOG.info("Stitch: frame 0 kept %d pts (reference surface)", len(model))

    for i in range(1, len(world_pts)):
        pts = world_pts[i]
        if pts.size == 0:
            LOG.info("Stitch: frame %d empty; skip", i)
            continue
        if len(model) == 0:
            model = pts
            continue
        dist, _ = cKDTree(model).query(pts, k=1)
        novel = dist > overlap_m
        if fill_voxel_m > 0 and (~novel).any():
            origin, holes = _surface_hole_keys(model, fill_voxel_m)
            if holes:
                keys = _keys_of_points(pts, origin, fill_voxel_m)
                in_hole = np.fromiter(
                    (tuple(k) in holes for k in keys), dtype=bool, count=len(keys))
                novel = novel | in_hole
        n_add = int(novel.sum())
        if n_add:
            model = np.vstack([model, pts[novel]])
        LOG.info("Stitch: frame %d +%d novel / %d (cut %.2f mm)  model=%d",
                 i, n_add, len(pts), overlap_m * 1e3, len(model))

    if fill_voxel_m > 0:
        model, n_fr, n_ip = fill_stitch_gaps(
            model, world_pts, voxel_m=fill_voxel_m, interp=fill_interp)
        LOG.info("Stitch after gap fill: %d pts (frames +%d, interp +%d)",
                 len(model), n_fr, n_ip)

    pcd = make_pcd(model)
    if len(model):
        pcd.colors = o3d.utility.Vector3dVector(_height_colors(model[:, 1]))
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=3e-3, max_nn=40)
        )
    return pcd


def _project_to_local_planes(
    pts: np.ndarray,
    radius_m: float = 2.5e-3,
    max_nn: int = 32,
    min_nn: int = 8,
    max_shift_m: float = 0.2e-3,
) -> np.ndarray:
    """Snap each point onto the PCA plane of its neighbours (kills depth stacks).

    Displacement along the normal is clipped to ``max_shift_m`` so millimetre
    scale dimples are not planed off.
    """
    from scipy.spatial import cKDTree

    if pts.shape[0] < min_nn:
        return pts
    tree = cKDTree(pts)
    k = min(max_nn, pts.shape[0])
    dist, nn = tree.query(pts, k=k, workers=-1)
    if k == 1:
        return pts
    valid = dist <= radius_m
    out = pts.copy()
    cap = max(float(max_shift_m), 0.0)
    for i in range(pts.shape[0]):
        ids = nn[i, valid[i]]
        if ids.shape[0] < min_nn:
            continue
        P = pts[ids]
        c = P.mean(axis=0)
        _, _, vh = np.linalg.svd(P - c, full_matrices=False)
        nrm = vh[-1]
        dot = float((pts[i] - c) @ nrm)
        if cap > 0.0:
            dot = float(np.clip(dot, -cap, cap))
        out[i] = pts[i] - nrm * dot
    return out


def _merge_near_duplicates(pts: np.ndarray, voxel_m: float = 0.15e-3) -> np.ndarray:
    """Average points that landed on the same ~0.15 mm cell after the plane snap."""
    if pts.shape[0] < 2 or voxel_m <= 0:
        return pts
    origin = pts.min(axis=0) - 0.5 * voxel_m
    keys = np.floor((pts - origin) / voxel_m).astype(np.int64)
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    acc = np.zeros((len(uk), 3), dtype=np.float64)
    cnt = np.zeros(len(uk), dtype=np.float64)
    np.add.at(acc, inv, pts)
    np.add.at(cnt, inv, 1.0)
    return acc / np.clip(cnt[:, None], 1.0, None)


def _patch_from_segmented(
    model: np.ndarray,
    frame_pts: List[np.ndarray],
    gap_min_m: float = 0.4e-3,
    gap_max_m: float = 2.5e-3,
    dedup_m: float = 0.18e-3,
    dense_guard_r: float = 1.0e-3,
    dense_guard_k: int = 6,
) -> np.ndarray:
    """Copy segmented-frame points that sit in a true surface gap.

    A dense-neighbour guard prevents re-importing silhouette ghosts: a
    candidate is skipped if the nearest model point already has >= 6
    neighbours within 1 mm (the real rim is dense; ghost bands are not).
    """
    from scipy.spatial import cKDTree

    if model.shape[0] < 8:
        return model
    tree = cKDTree(model)
    k_dens = min(dense_guard_k + 1, model.shape[0])
    dd_all, _ = tree.query(model, k=k_dens, workers=-1)
    if dd_all.ndim == 1:
        dd_all = dd_all[:, None]
    dens_model = np.sum(dd_all <= dense_guard_r, axis=1)
    dens_tree = cKDTree(model)
    chunks = [model]
    n_add = 0
    for pts in frame_pts:
        if pts.size == 0:
            continue
        dist, nn_idx = tree.query(pts, k=1, workers=-1)
        nn_idx = np.asarray(nn_idx, dtype=np.int64)
        in_gap = (dist > gap_min_m) & (dist < gap_max_m)
        not_dense_border = dens_model[nn_idx] < dense_guard_k
        take = in_gap & not_dense_border
        if not take.any():
            continue
        extra = _merge_near_duplicates(pts[take], voxel_m=dedup_m)
        dist2, nn2 = tree.query(extra, k=1, workers=-1)
        nn2 = np.asarray(nn2, dtype=np.int64)
        in_gap2 = (dist2 > gap_min_m) & (dist2 < gap_max_m)
        not_dense2 = dens_model[nn2] < dense_guard_k
        extra = extra[in_gap2 & not_dense2]
        if extra.shape[0] == 0:
            continue
        chunks.append(extra)
        n_add += int(extra.shape[0])
        tree = cKDTree(np.vstack(chunks))
    if n_add == 0:
        return model
    LOG.info("Patch from segmented frames: +%d pts in %.2f–%.2f mm gaps",
             n_add, gap_min_m * 1e3, gap_max_m * 1e3)
    return np.vstack(chunks)


def _snap_sparse_to_dense_sheet(
    pts: np.ndarray,
    radius_m: float = 2.5e-3,
    bin_m: float = 0.2e-3,
    max_shift_m: float = 2.0e-3,
    max_nn: int = 40,
    min_nn: int = 12,
) -> np.ndarray:
    """If a neighbourhood is two sheets along the normal, snap the smaller one.

    Unimodal neighbourhoods (smooth curve / dimple) are left unchanged.
    """
    from scipy.spatial import cKDTree

    n0 = int(pts.shape[0])
    if n0 < min_nn + 2:
        return pts
    tree = cKDTree(pts)
    k = min(max_nn, n0)
    dist, nn = tree.query(pts, k=k, workers=-1)
    valid = dist <= radius_m
    out = pts.copy()
    n_move = 0
    for i in range(n0):
        ids = nn[i, valid[i]]
        if ids.shape[0] < min_nn:
            continue
        P = pts[ids]
        c = P.mean(axis=0)
        _, _, vh = np.linalg.svd(P - c, full_matrices=False)
        nrm = vh[-1]
        coord = (P - c) @ nrm
        my = float((pts[i] - c) @ nrm)
        lo = float(coord.min())
        hi = float(coord.max())
        if hi - lo < 2.0 * bin_m:
            continue
        nbin = int(np.ceil((hi - lo) / bin_m)) + 1
        h, edges = np.histogram(coord, bins=nbin, range=(lo, hi))
        maj = int(np.argmax(h))
        my_bin = int(np.clip(np.digitize(my, edges) - 1, 0, nbin - 1))
        if my_bin == maj:
            continue
        lo_b, hi_b = (my_bin, maj) if my_bin < maj else (maj, my_bin)
        if hi_b - lo_b < 2:
            continue
        valley = int(h[lo_b:hi_b + 1].min())
        if valley > 0.4 * float(h[maj]):
            continue
        if h[my_bin] >= 0.85 * float(h[maj]):
            continue
        target = 0.5 * (edges[maj] + edges[maj + 1])
        delta = target - my
        if abs(delta) > max_shift_m or abs(delta) < 0.5 * bin_m:
            continue
        out[i] = pts[i] + nrm * delta
        n_move += 1
    LOG.info("Snap minority layer to majority sheet: moved %d / %d pts", n_move, n0)
    if n_move:
        out = _merge_near_duplicates(out, voxel_m=0.15e-3)
    return out


def _estimate_cloud_normals(
    pts: np.ndarray,
    radius_m: float = 3.0e-3,
    max_nn: int = 40,
) -> np.ndarray:
    pcd = make_pcd(pts)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=float(radius_m), max_nn=int(max_nn))
    )
    nrm = np.asarray(pcd.normals, dtype=np.float64)
    if nrm.shape[0] != pts.shape[0]:
        return np.zeros((pts.shape[0], 3), dtype=np.float64)
    return nrm


def _mean_oriented_normal(normals: np.ndarray) -> Optional[np.ndarray]:
    if normals.shape[0] == 0:
        return None
    ref = normals[0]
    aligned = np.where((normals @ ref)[:, None] < 0.0, -normals, normals)
    n = aligned.mean(axis=0)
    ln = float(np.linalg.norm(n))
    if ln < 1e-12:
        return None
    return n / ln


def _snap_to_majority_sheet(
    pts: np.ndarray,
    radius_m: float = 3.0e-3,
    bin_m: float = 0.2e-3,
    maj_tol_m: float = 0.25e-3,
    dev_min_m: float = 0.3e-3,
    max_shift_m: float = 2.0e-3,
    max_nn: int = 40,
    min_nn: int = 12,
) -> np.ndarray:
    """Project leftover ghost points onto the majority sheet along its normal.

    Majority points (including unimodal dimples) define the sheet. Deviants
    are only those offset 0.3–2 mm from the along-normal mode.
    """
    from scipy.spatial import cKDTree

    n0 = int(pts.shape[0])
    if n0 < min_nn + 2:
        return pts
    nrms = _estimate_cloud_normals(pts, radius_m=radius_m, max_nn=max_nn)
    tree = cKDTree(pts)
    k = min(max_nn, n0)
    dist, nn = tree.query(pts, k=k, workers=-1)
    valid = dist <= radius_m
    is_maj = np.ones(n0, dtype=bool)
    is_dev = np.zeros(n0, dtype=bool)
    for i in range(n0):
        ids = nn[i, valid[i]]
        nrm = nrms[i]
        ln = float(np.linalg.norm(nrm))
        if ids.shape[0] < min_nn or ln < 1e-12:
            continue
        nrm = nrm / ln
        coord = (pts[ids] - pts[i]) @ nrm
        lo = float(coord.min())
        hi = float(coord.max())
        if hi - lo < 2.0 * bin_m:
            continue
        nbin = int(np.ceil((hi - lo) / bin_m)) + 1
        h, edges = np.histogram(coord, bins=nbin, range=(lo, hi))
        maj = int(np.argmax(h))
        mode = 0.5 * (edges[maj] + edges[maj + 1])
        off = abs(float(mode))
        if off <= maj_tol_m:
            continue
        if dev_min_m <= off <= max_shift_m:
            is_maj[i] = False
            is_dev[i] = True

    n_dev = int(is_dev.sum())
    n_maj = int(is_maj.sum())
    if n_dev == 0 or n_maj < min_nn:
        LOG.info("Majority-normal snap: %d deviant, moved 0 / %d pts", n_dev, n0)
        return pts

    maj_pts = pts[is_maj]
    maj_nrms = _estimate_cloud_normals(maj_pts, radius_m=radius_m, max_nn=max_nn)
    maj_tree = cKDTree(maj_pts)
    out = pts.copy()
    n_move = 0
    k_m = min(max_nn, n_maj)
    for i in np.flatnonzero(is_dev):
        dd, ids = maj_tree.query(out[i], k=k_m, workers=-1)
        dd = np.atleast_1d(np.asarray(dd, dtype=np.float64))
        ids = np.atleast_1d(np.asarray(ids, dtype=np.int64))
        keep = dd <= radius_m
        if not keep.any() or float(dd.min()) > radius_m:
            continue
        ids = ids[keep]
        nrm = _mean_oriented_normal(maj_nrms[ids])
        if nrm is None:
            continue
        c = maj_pts[ids].mean(axis=0)
        delta = float((c - out[i]) @ nrm)
        if abs(delta) > max_shift_m or abs(delta) < 0.5 * bin_m:
            continue
        out[i] = out[i] + nrm * delta
        n_move += 1
    LOG.info("Majority-normal snap: %d deviant, moved %d / %d pts",
             n_dev, n_move, n0)
    if n_move:
        out = _merge_near_duplicates(out, voxel_m=0.15e-3)
    return out


def _tangential_occupied_deg(
    p: np.ndarray,
    nb: np.ndarray,
    nrm: np.ndarray,
) -> float:
    """Occupied arc (deg) of majority neighbours in the local tangent plane."""
    v = nb - p
    v = v - np.outer(v @ nrm, nrm)
    ln = np.linalg.norm(v, axis=1)
    v = v[ln > 1e-8]
    if v.shape[0] < 3:
        return 0.0
    a = v[0] / (float(np.linalg.norm(v[0])) + 1e-12)
    b = np.cross(nrm, a)
    bn = float(np.linalg.norm(b))
    if bn < 1e-12:
        return 0.0
    b = b / bn
    ang = np.sort(np.arctan2(v @ b, v @ a))
    wrap = float((ang[0] + 2.0 * np.pi) - ang[-1])
    gap = wrap if ang.shape[0] < 2 else max(float(np.diff(ang).max()), wrap)
    return float(np.degrees(2.0 * np.pi - gap))


def _snap_sparse_rim_specks(
    pts: np.ndarray,
    dens_radius_m: float = 1.0e-3,
    radius_m: float = 3.0e-3,
    along_min_m: float = 0.15e-3,
    inplane_min_m: float = 0.15e-3,
    max_shift_m: float = 2.0e-3,
    one_sided_deg: float = 180.0,
    max_nn: int = 40,
    min_nn: int = 8,
) -> np.ndarray:
    """Pull leftover sparse rim specks onto the dense majority sheet.

    Along-normal leftovers use majority normals. One-sided silhouette specks
    are pulled to the nearest majority point. Hole-patch rings and dimples
    (dense / surrounded) are left alone.
    """
    from scipy.spatial import cKDTree

    n0 = int(pts.shape[0])
    if n0 < min_nn + 2:
        return pts
    tree = cKDTree(pts)
    k = min(max_nn, n0)
    dist, _ = tree.query(pts, k=k, workers=-1)
    dens = np.sum(dist <= dens_radius_m, axis=1)
    med = float(np.median(dens))
    is_maj = dens >= med
    n_maj = int(is_maj.sum())
    n_sp = int((~is_maj).sum())
    if n_sp == 0 or n_maj < min_nn:
        LOG.info("Rim-speck snap: along-normal 0, one-sided 0 / %d pts", n0)
        return pts

    maj_pts = pts[is_maj]
    maj_nrms = _estimate_cloud_normals(maj_pts, radius_m=radius_m, max_nn=max_nn)
    maj_tree = cKDTree(maj_pts)
    out = pts.copy()
    n_along = 0
    n_side = 0
    k_m = min(max_nn, n_maj)
    sparse_idx = np.flatnonzero(~is_maj)
    all_dd, all_ids = maj_tree.query(out[sparse_idx], k=k_m, workers=-1)
    all_dd = np.asarray(all_dd, dtype=np.float64)
    all_ids = np.asarray(all_ids, dtype=np.int64)
    if all_dd.ndim == 1:
        all_dd = all_dd.reshape(sparse_idx.shape[0], -1)
        all_ids = all_ids.reshape(sparse_idx.shape[0], -1)
    for t, i in enumerate(sparse_idx):
        dd = all_dd[t]
        ids = all_ids[t]
        keep = dd <= radius_m
        if not keep.any():
            continue
        ids_k = ids[keep]
        dmin = float(dd.min())
        if dmin > radius_m or dmin < 0.5 * along_min_m:
            continue
        q = maj_pts[int(ids[0])]
        nrm = maj_nrms[int(ids[0])]
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-12:
            nrm = _mean_oriented_normal(maj_nrms[ids_k])
            if nrm is None:
                continue
        else:
            nrm = nrm / ln
        signed = float((out[i] - q) @ nrm)
        off_n = abs(signed)
        if along_min_m <= off_n <= max_shift_m and dmin <= radius_m:
            out[i] = out[i] - nrm * signed
            n_along += 1
            continue
        if not (inplane_min_m <= dmin <= max_shift_m):
            continue
        if off_n >= along_min_m:
            continue
        arc = _tangential_occupied_deg(out[i], maj_pts[ids_k], nrm)
        if arc > one_sided_deg:
            continue
        step = q - out[i]
        sl = float(np.linalg.norm(step))
        if sl < 1e-12 or sl > max_shift_m:
            continue
        out[i] = out[i] + step
        n_side += 1
    LOG.info("Rim-speck snap: along-normal %d, one-sided %d / %d sparse (%d pts)",
             n_along, n_side, n_sp, n0)
    if n_along or n_side:
        out = _merge_near_duplicates(out, voxel_m=0.15e-3)
    return out


def _conform_to_general_surface(
    pts: np.ndarray,
    radius_m: float = 3.0e-3,
    trim_frac: float = 0.20,
    mad_k: float = 3.0,
    min_off_m: float = 0.25e-3,
    max_shift_m: float = 2.0e-3,
    max_nn: int = 40,
    min_nn: int = 12,
) -> np.ndarray:
    """Project statistical floaters onto a trimmed local plane of the sheet.

    Dimples stay: they are inliers of the robust plane. A small puff off the
    general surface has residual 0.25–2 mm and > 3× inlier MAD.
    """
    from scipy.spatial import cKDTree

    n0 = int(pts.shape[0])
    if n0 < min_nn + 2:
        return pts
    tree = cKDTree(pts)
    k = min(max_nn, n0)
    dist, nn = tree.query(pts, k=k, workers=-1)
    valid = dist <= radius_m
    out = pts.copy()
    n_outl = 0
    n_move = 0
    for i in range(n0):
        ids = nn[i, valid[i]]
        if ids.shape[0] < min_nn:
            continue
        if float(dist[i, 1] if k > 1 else dist[i]) > radius_m:
            continue
        P = pts[ids]
        c = P.mean(axis=0)
        _, _, vh = np.linalg.svd(P - c, full_matrices=False)
        nrm = vh[-1]
        coord = (P - c) @ nrm
        med = float(np.median(coord))
        n_keep = max(min_nn, int(np.round((1.0 - trim_frac) * coord.shape[0])))
        n_keep = min(n_keep, coord.shape[0])
        keep = np.argpartition(np.abs(coord - med), n_keep - 1)[:n_keep]
        P2 = P[keep]
        c2 = P2.mean(axis=0)
        _, _, vh2 = np.linalg.svd(P2 - c2, full_matrices=False)
        nrm2 = vh2[-1]
        coord2 = (P2 - c2) @ nrm2
        plane = float(np.median(coord2))
        mad = float(np.median(np.abs(coord2 - plane)))
        r = float((pts[i] - c2) @ nrm2 - plane)
        ar = abs(r)
        if ar < min_off_m or ar > max_shift_m:
            continue
        if ar <= mad_k * mad:
            continue
        n_outl += 1
        out[i] = pts[i] - nrm2 * r
        n_move += 1
    LOG.info("General-surface conform: %d outliers, moved %d / %d pts",
             n_outl, n_move, n0)
    if n_move:
        out = _merge_near_duplicates(out, voxel_m=0.15e-3)
    return out


def _drop_detached_blobs(
    pts: np.ndarray,
    voxel_m: float = 0.5e-3,
    min_erode_nb: int = 4,
    low_y_m: float = 1.2e-3,
    min_occ_deg: float = 200.0,
    min_dy_m: float = 3.0e-3,
    body_y_m: float = 2.0e-3,
) -> np.ndarray:
    """Drop underhangs / islands after a 0.5 mm voxel opening.

    A 26-neighbour opening breaks a one-voxel neck so the under-stone sheet
    is no longer joined to the body. The largest remaining blob is dilated
    once so the real rim is not eaten. Points are never projected.
    """
    n0 = int(pts.shape[0])
    if n0 < 16 or voxel_m <= 0:
        return pts
    keys = np.floor(pts / voxel_m).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    occupied = {(int(k[0]), int(k[1]), int(k[2])) for k in uniq}
    offsets = [(dx, dy, dz)
               for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
               if (dx, dy, dz) != (0, 0, 0)]

    eroded = set()
    for k in occupied:
        n_nb = 0
        for dx, dy, dz in offsets:
            if (k[0] + dx, k[1] + dy, k[2] + dz) in occupied:
                n_nb += 1
                if n_nb >= min_erode_nb:
                    eroded.add(k)
                    break
    if len(eroded) < 0.3 * len(occupied):
        keep = _largest_voxel_component(pts, voxel_m)
        n1 = int(keep.sum())
        LOG.info("Detached-blob drop: opening skipped, largest component %d -> %d",
                 n0, n1)
        return pts[keep] if n1 < n0 else pts

    if not eroded:
        keep = _largest_voxel_component(pts, voxel_m)
        return pts[keep]

    # Components on the eroded set only so the neck stays broken.
    face = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    eroded_list = list(eroded)
    eroded_arr = np.asarray(eroded_list, dtype=np.int64)
    pts_per = np.bincount(inv, minlength=uniq.shape[0]).astype(np.float64)
    key_to_i = {(int(k[0]), int(k[1]), int(k[2])): i for i, k in enumerate(uniq)}
    lookup = {(int(k[0]), int(k[1]), int(k[2])): i
              for i, k in enumerate(eroded_arr)}
    n_v = eroded_arr.shape[0]
    comp = np.full(n_v, -1, dtype=np.int64)
    n_comp = 0
    for start in range(n_v):
        if comp[start] >= 0:
            continue
        comp[start] = n_comp
        stack = [start]
        while stack:
            i = stack.pop()
            kx, ky, kz = (int(v) for v in eroded_arr[i])
            for dx, dy, dz in face:
                j = lookup.get((kx + dx, ky + dy, kz + dz))
                if j is not None and comp[j] < 0:
                    comp[j] = n_comp
                    stack.append(j)
        n_comp += 1
    weights = np.zeros(n_comp, dtype=np.float64)
    for vi, ck in enumerate(eroded_list):
        ui = key_to_i.get(ck)
        if ui is not None:
            weights[comp[vi]] += pts_per[ui]
    best = int(np.argmax(weights))
    core = {eroded_list[i] for i in range(n_v) if comp[i] == best}
    dilated = set(core)
    for k in core:
        for dx, dy, dz in offsets:
            nk = (k[0] + dx, k[1] + dy, k[2] + dz)
            if nk in occupied:
                dilated.add(nk)
    keep = np.array(
        [(int(k[0]), int(k[1]), int(k[2])) in dilated for k in uniq],
        dtype=bool,
    )[inv]
    n1 = int(keep.sum())
    if n1 < 0.5 * n0:
        LOG.warning("Detached-blob drop would keep %d / %d pts; skipping it.", n1, n0)
        return pts
    if n1 < n0:
        LOG.info("Detached-blob drop: %d -> %d (removed %d)", n0, n1, n0 - n1)
        pts = pts[keep]
        n0 = int(pts.shape[0])

    # Floor pancake under the belly looks detached from the side but is still
    # voxel-tied via the contact ring. Drop low points surrounded by the body.
    from scipy.spatial import cKDTree

    y = pts[:, 1]
    body = y >= body_y_m
    low = y < low_y_m
    n_body = int(body.sum())
    n_low = int(low.sum())
    if n_body >= 30 and n_low >= 8:
        body_pts = pts[body]
        tree = cKDTree(body_pts[:, [0, 2]])
        low_idx = np.flatnonzero(low)
        balls = tree.query_ball_point(pts[low_idx][:, [0, 2]], r=4.0e-3)
        drop_low = np.zeros(n_low, dtype=bool)
        for t, ids in enumerate(balls):
            if len(ids) < 8:
                continue
            v = body_pts[ids][:, [0, 2]] - pts[low_idx[t], [0, 2]]
            ang = np.sort(np.arctan2(v[:, 1], v[:, 0]))
            wrap = float((ang[0] + 2.0 * np.pi) - ang[-1])
            gap = wrap if ang.shape[0] < 2 else max(float(np.diff(ang).max()), wrap)
            occ = float(np.degrees(2.0 * np.pi - gap))
            dy = float(np.median(body_pts[ids][:, 1]) - pts[low_idx[t], 1])
            if occ >= min_occ_deg and dy >= min_dy_m:
                drop_low[t] = True
        n_drop = int(drop_low.sum())
        if n_drop:
            keep_pts = np.ones(n0, dtype=bool)
            keep_pts[low_idx[drop_low]] = False
            n1 = int(keep_pts.sum())
            if n1 >= 0.5 * n0:
                LOG.info("Detached-blob drop: %d -> %d (removed %d under-belly)",
                         n0, n1, n_drop)
                return pts[keep_pts]
    LOG.info("Detached-blob drop: %d -> %d (removed 0)", n0, n0)
    return pts


def _snap_to_connected_shape(
    pts: np.ndarray,
    dens_radius_m: float = 0.5e-3,
    connect_voxel_m: float = 0.4e-3,
    radius_m: float = 4.0e-3,
    far_m: float = 0.5e-3,
    slight_m: float = 0.15e-3,
    max_shift_m: float = 2.5e-3,
    dens_pct: float = 60.0,
    max_nn: int = 40,
    min_nn: int = 8,
    trim_frac: float = 0.20,
) -> np.ndarray:
    """Move outliers onto the connected sheet. Never delete.

    Along-normal: full snap if 0.5–2.5 mm, half if 0.15–0.5 mm. Off-support
    specks that sit 0.5–2.5 mm away (silhouette band) are also pulled onto
    the nearest support point. Dimples on the support stay.
    """
    from scipy.spatial import cKDTree

    n0 = int(pts.shape[0])
    if n0 < min_nn + 2:
        return pts
    tree = cKDTree(pts)
    k = min(max_nn, n0)
    dist, _ = tree.query(pts, k=k, workers=-1)
    dens = np.sum(dist <= dens_radius_m, axis=1)
    thr = float(np.percentile(dens, dens_pct))
    dense = dens >= thr
    if int(dense.sum()) < min_nn:
        LOG.info("Connected-shape snap: far 0, slight 0, pull 0 / %d pts (no support)",
                 n0)
        return pts
    support_mask = np.zeros(n0, dtype=bool)
    dense_idx = np.flatnonzero(dense)
    keep_dense = _largest_voxel_component(pts[dense], connect_voxel_m)
    support_mask[dense_idx[keep_dense]] = True
    n_sup = int(support_mask.sum())
    if n_sup < min_nn:
        LOG.info("Connected-shape snap: far 0, slight 0, pull 0 / %d pts (tiny support)",
                 n0)
        return pts

    sup_pts = pts[support_mask]
    sup_nrms = _estimate_cloud_normals(sup_pts, radius_m=radius_m, max_nn=max_nn)
    sup_tree = cKDTree(sup_pts)
    k_m = min(max_nn, n_sup)
    all_dd, all_ids = sup_tree.query(pts, k=k_m, workers=-1)
    all_dd = np.asarray(all_dd, dtype=np.float64)
    all_ids = np.asarray(all_ids, dtype=np.int64)
    if all_dd.ndim == 1:
        all_dd = all_dd.reshape(n0, -1)
        all_ids = all_ids.reshape(n0, -1)

    out = pts.copy()
    n_far = 0
    n_slight = 0
    n_pull = 0
    y_cut = float(np.percentile(pts[:, 1], 80.0))
    is_apex = pts[:, 1] >= y_cut
    for i in range(n0):
        dd = all_dd[i]
        ids = all_ids[i]
        keep = (dd <= radius_m) & (dd > 1e-8)
        if not keep.any():
            continue
        dmin = float(dd[keep].min())
        ids_k = ids[keep]
        P = sup_pts[ids_k]
        if P.shape[0] < min_nn:
            continue
        c = P.mean(axis=0)
        _, _, vh = np.linalg.svd(P - c, full_matrices=False)
        nrm = vh[-1]
        coord = (P - c) @ nrm
        med = float(np.median(coord))
        n_keep = max(min_nn, int(np.round((1.0 - trim_frac) * coord.shape[0])))
        n_keep = min(n_keep, coord.shape[0])
        trim = np.argpartition(np.abs(coord - med), n_keep - 1)[:n_keep]
        P2 = P[trim]
        c2 = P2.mean(axis=0)
        _, _, vh2 = np.linalg.svd(P2 - c2, full_matrices=False)
        nrm = vh2[-1]
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-12:
            nrm = _mean_oriented_normal(sup_nrms[ids_k])
            if nrm is None:
                continue
        else:
            nrm = nrm / ln
        r = float((out[i] - c2) @ nrm)
        ar = abs(r)
        if slight_m <= ar <= max_shift_m:
            far = ar >= far_m
            frac = 1.0 if far else 0.5
            new_pt = out[i] - nrm * (frac * r)
            if is_apex[i] and (float(out[i, 1] - new_pt[1]) > 0.25e-3):
                pass
            else:
                out[i] = new_pt
                if far:
                    n_far += 1
                else:
                    n_slight += 1
        if (not is_apex[i]) and (not support_mask[i]) and (
                far_m <= dmin <= max_shift_m) and (dens[i] < thr * 0.5):
            q = sup_pts[int(ids_k[np.argmin(dd[keep])])]
            rem = q - out[i]
            rem_n = float(np.linalg.norm(rem))
            if rem_n >= slight_m:
                if rem_n > max_shift_m:
                    rem = rem * (max_shift_m / rem_n)
                out[i] = out[i] + rem
                n_pull += 1
    LOG.info("Connected-shape snap: far %d, slight %d, pull %d, dropped 0 / %d pts",
             n_far, n_slight, n_pull, n0)
    return out


def _restore_apex_from_frames(
    model: np.ndarray,
    frame_pts: List[np.ndarray],
    y_pct: float = 90.0,
    gap_min_m: float = 0.40e-3,
    gap_max_m: float = 1.5e-3,
    dedup_m: float = 0.18e-3,
) -> np.ndarray:
    """Copy high-Y samples from segmented frames into apex holes."""
    from scipy.spatial import cKDTree

    if model.shape[0] < 8:
        return model
    y_cut = float(np.percentile(model[:, 1], y_pct))
    tree = cKDTree(model)
    chunks = [model]
    n_add = 0
    for pts in frame_pts:
        if pts.size == 0:
            continue
        hi = pts[:, 1] >= y_cut
        if not hi.any():
            continue
        cand = pts[hi]
        dist, _ = tree.query(cand, k=1, workers=-1)
        take = (dist > gap_min_m) & (dist < gap_max_m)
        if not take.any():
            continue
        extra = _merge_near_duplicates(cand[take], voxel_m=dedup_m)
        dist2, _ = tree.query(extra, k=1, workers=-1)
        extra = extra[(dist2 > gap_min_m) & (dist2 < gap_max_m)]
        if extra.shape[0] == 0:
            continue
        chunks.append(extra)
        n_add += int(extra.shape[0])
        tree = cKDTree(np.vstack(chunks))
    if n_add == 0:
        LOG.info("Apex restore: +0 pts")
        return model
    LOG.info("Apex restore: +%d pts from segmented frames (Y>=p%.0f)",
             n_add, y_pct)
    return np.vstack(chunks)


def _tidy_apex(
    pts: np.ndarray,
    y_pct: float = 90.0,
    radius_m: float = 1.0e-3,
    max_shift_m: float = 0.15e-3,
) -> np.ndarray:
    """Small-radius plane snap on the high-Y cap only."""
    if pts.shape[0] < 8:
        return pts
    y_cut = float(np.percentile(pts[:, 1], y_pct))
    cap = pts[:, 1] >= y_cut
    if int(cap.sum()) < 8:
        return pts
    out = pts.copy()
    out[cap] = _project_to_local_planes(
        pts[cap], radius_m=radius_m, max_shift_m=max_shift_m)
    return out


def _fill_small_surface_gaps(
    pts: np.ndarray,
    radius_m: float = 1.2e-3,
    gap_min_m: float = 0.35e-3,
    gap_max_m: float = 1.5e-3,
    min_arc_deg: float = 180.0,
    max_nn: int = 24,
    min_nn: int = 8,
) -> np.ndarray:
    """Insert mid-neighbour points in small interior holes. Never deletes."""
    from scipy.spatial import cKDTree

    n0 = int(pts.shape[0])
    if n0 < min_nn + 2:
        return pts
    tree = cKDTree(pts)
    k = min(max_nn, n0)
    dist, nn = tree.query(pts, k=k, workers=-1)
    dens = np.sum(dist <= radius_m, axis=1)
    med = float(np.median(dens))
    edge = dens < 0.85 * med
    extra = []
    edge_idx = np.flatnonzero(edge)
    for i in edge_idx:
        keep = (dist[i] <= radius_m) & (dist[i] > 1e-8)
        ids = nn[i, keep]
        if ids.shape[0] < min_nn:
            continue
        P = pts[ids]
        c = P.mean(axis=0)
        _, _, vh = np.linalg.svd(P - c, full_matrices=False)
        nrm = vh[-1]
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-12:
            continue
        nrm = nrm / ln
        v = P - pts[i]
        v = v - np.outer(v @ nrm, nrm)
        ln2 = np.linalg.norm(v, axis=1)
        v = v[ln2 > 1e-8]
        if v.shape[0] < 5:
            continue
        a = v[0] / (float(np.linalg.norm(v[0])) + 1e-12)
        b = np.cross(nrm, a)
        bn = float(np.linalg.norm(b))
        if bn < 1e-12:
            continue
        b = b / bn
        ang = np.sort(np.arctan2(v @ b, v @ a))
        wrap = float((ang[0] + 2.0 * np.pi) - ang[-1])
        diffs = np.diff(ang)
        if diffs.size:
            gi = int(np.argmax(diffs))
            max_gap = float(diffs[gi])
            mid_ang = 0.5 * (ang[gi] + ang[gi + 1])
        else:
            max_gap = wrap
            mid_ang = float(ang[0] + np.pi)
        if wrap >= max_gap:
            max_gap = wrap
            mid_ang = float(ang[-1] + 0.5 * wrap)
        occ = float(np.degrees(2.0 * np.pi - max_gap))
        if occ < min_arc_deg:
            continue
        step = 0.7e-3 * (np.cos(mid_ang) * a + np.sin(mid_ang) * b)
        extra.append(pts[i] + step)
        mid = c - nrm * float((c - pts[i]) @ nrm)
        extra.append(mid)
    if not extra:
        LOG.info("Small-gap fill: +0 pts")
        return pts
    extra_a = _merge_near_duplicates(np.asarray(extra, dtype=np.float64),
                                     voxel_m=0.18e-3)
    dnew, _ = tree.query(extra_a, k=1, workers=-1)
    extra_a = extra_a[(dnew >= gap_min_m) & (dnew <= gap_max_m)]
    if extra_a.shape[0]:
        around = np.asarray(
            tree.query_ball_point(extra_a, r=radius_m, return_length=True),
            dtype=np.float64)
        extra_a = extra_a[around >= 0.45 * med]
    if extra_a.shape[0] == 0:
        LOG.info("Small-gap fill: +0 pts")
        return pts
    LOG.info("Small-gap fill: +%d pts in %.2f–%.2f mm interior holes",
             extra_a.shape[0], gap_min_m * 1e3, gap_max_m * 1e3)
    return np.vstack([pts, extra_a])

def _collapse_best_along_normal(
    pts: np.ndarray,
    weights: np.ndarray,
    overlap_m: float = 2.0e-3,
    tang_m: float = 0.25e-3,
    max_nn: int = 32,
    min_nn: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """In an along-normal stack, keep the highest-weight (most frontal) point."""
    from scipy.spatial import cKDTree

    n = int(pts.shape[0])
    if n < 2 or overlap_m <= 0:
        return pts, weights
    tree = cKDTree(pts)
    k = min(max_nn, n)
    dist, nn = tree.query(pts, k=k, workers=-1)
    if k == 1:
        return pts, weights
    valid = dist <= overlap_m
    nrms = np.zeros_like(pts)
    nrms[:, 1] = 1.0
    for i in range(n):
        ids = nn[i, valid[i]]
        if ids.shape[0] < min_nn:
            continue
        P = pts[ids]
        c = P.mean(axis=0)
        _, _, vh = np.linalg.svd(P - c, full_matrices=False)
        nrms[i] = vh[-1]

    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        ids = nn[i]
        d = dist[i]
        nrm = nrms[i]
        for t in range(1, ids.shape[0]):  # skip self at t=0
            if d[t] > overlap_m:
                break
            j = int(ids[t])
            if not keep[j]:
                continue
            delta = pts[j] - pts[i]
            dn = float(np.linalg.norm(delta))
            if dn < 1e-12:
                keep[j] = False
                continue
            if abs(float(delta @ nrm)) / dn < 0.85:
                continue
            if weights[j] > weights[i]:
                keep[i] = False
                break
            keep[j] = False
    n_drop = int((~keep).sum())
    LOG.info("Blend stitch: along-normal collapse removed %d stacked pts", n_drop)
    return pts[keep], weights[keep]


def _snap_base_outliers(
    pts: np.ndarray,
    body_y_m: float = 5.0e-3,
    low_y_m: float = 2.5e-3,
    max_xz_gap_m: float = 2.0e-3,
    max_shift_m: float = 15.0e-3,
) -> np.ndarray:
    """Move low-Y points that are geometrically outside the stone's XZ footprint.

    Defines the stone's horizontal (XZ-plane) footprint from points above body_y_m.
    Any point below low_y_m that is farther than max_xz_gap_m from the nearest
    body point IN THE XZ PLANE is considered a trailing artifact (e.g. a bottom
    blob hanging off the base rim) and is moved to the nearest body point in 3D.

    Move-only — nothing is deleted.  The merge-near-duplicates call afterwards
    removes any pile-up created by snapping.
    """
    from scipy.spatial import cKDTree

    n0 = int(pts.shape[0])
    y = pts[:, 1]
    body_mask = y >= body_y_m
    low_mask  = y < low_y_m

    n_body = int(body_mask.sum())
    n_low  = int(low_mask.sum())
    if n_body < 8 or n_low == 0:
        LOG.info("Base-outlier snap: insufficient body/low pts, skipped.")
        return pts

    body_pts = pts[body_mask]
    low_idx  = np.flatnonzero(low_mask)
    low_pts  = pts[low_idx]

    # Build 2-D (XZ) and 3-D KD-trees of the body
    tree_xz = cKDTree(body_pts[:, [0, 2]])
    tree_3d = cKDTree(body_pts)

    # Find low-Y points whose HORIZONTAL distance to the nearest body point exceeds the gap
    xz_dd, _ = tree_xz.query(low_pts[:, [0, 2]], k=1, workers=-1)
    outlier_local = xz_dd > max_xz_gap_m          # mask within low_pts
    outlier_idx   = low_idx[outlier_local]         # indices into pts

    if len(outlier_idx) == 0:
        LOG.info("Base-outlier snap: no low-Y pts outside XZ footprint by %.1f mm.", max_xz_gap_m * 1e3)
        return pts

    # Snap each outlier to the nearest body point in 3D
    d3, nn = tree_3d.query(pts[outlier_idx], k=1, workers=-1)
    out = pts.copy()
    n_moved = 0
    for k_i, i in enumerate(outlier_idx):
        if float(d3[k_i]) <= max_shift_m:
            out[i] = body_pts[int(nn[k_i])]
            n_moved += 1

    LOG.info(
        "Base-outlier snap: moved %d / %d low-Y pts outside XZ footprint "
        "(body_y>=%.1f mm, low_y<%.1f mm, gap>%.1f mm)",
        n_moved, n_low,
        body_y_m * 1e3, low_y_m * 1e3, max_xz_gap_m * 1e3,
    )
    if n_moved:
        out = _merge_near_duplicates(out, voxel_m=0.15e-3)
    return out


def _snap_offbody_to_surface(
    pts: np.ndarray,
    body_voxel_m: float = 1.5e-3,
    min_gap_m: float = 0.5e-3,
    max_shift_m: float = 8.0e-3,
    normal_radius_m: float = 2.0e-3,
) -> np.ndarray:
    """Move points that are NOT in the main connected stone body onto the body surface.

    Identifies the main stone body as the largest 26-connected voxel component
    at body_voxel_m scale. Any point outside that component whose nearest body
    neighbour is in [min_gap_m, max_shift_m] is projected onto the local surface
    normal plane at that neighbour — move-only, nothing deleted.

    This catches bottom strips / edge blobs that are topologically connected
    at coarse scale but geometrically outside the true stone envelope.
    """
    from scipy.spatial import cKDTree

    n0 = int(pts.shape[0])
    if n0 < 16:
        return pts

    main_mask = _largest_voxel_component(pts, body_voxel_m)
    n_off = int((~main_mask).sum())
    if n_off == 0:
        LOG.info("Off-body snap: all points in main component, nothing to snap.")
        return pts

    body_pts = pts[main_mask]
    off_pts  = pts[~main_mask]

    body_normals = _estimate_cloud_normals(body_pts, radius_m=normal_radius_m)
    body_tree    = cKDTree(body_pts)

    dd, ii = body_tree.query(off_pts, k=1, workers=-1)
    out = pts.copy()
    off_idx = np.flatnonzero(~main_mask)
    n_moved = 0
    for t, i in enumerate(off_idx):
        d = float(dd[t])
        if d < min_gap_m or d > max_shift_m:
            continue
        j = int(ii[t])
        nrm = body_normals[j]
        ln  = float(np.linalg.norm(nrm))
        if ln < 1e-12:
            continue
        nrm = nrm / ln
        # Project off-body point onto the tangent plane at the nearest body point.
        r = float((pts[i] - body_pts[j]) @ nrm)
        out[i] = pts[i] - nrm * r
        n_moved += 1

    LOG.info("Off-body snap: %d / %d off-body pts moved (body_voxel=%.1f mm)",
             n_moved, n_off, body_voxel_m * 1e3)
    if n_moved:
        out = _merge_near_duplicates(out, voxel_m=0.15e-3)
    return out


def _soft_surface_conform(
    pts: np.ndarray,
    ref_voxel_m: float = 1.5e-3,
    radius_m: float = 4.0e-3,
    min_off_m: float = 0.05e-3,
    transition_m: float = 0.25e-3,
    max_shift_m: float = 1.5e-3,
    density_pct: float = 50.0,
    mad_k: float = 2.5,
    inlier_floor_m: float = 0.15e-3,
) -> np.ndarray:
    """Project elevated points toward a robust inlier reference with a linear-ramp weight.

    Dense ridges can contaminate a centroid voxel reference (residual ~0, ramp
    never fires). This pass:
      1. Builds a density-filtered, per-voxel *median* reference.
      2. Trims outliers by MAD of signed residuals and rebuilds the reference
         from inliers only, so a dense lifted cluster is no longer in the sheet.
      3. Applies a linear ramp (0 at min_off_m, 1 at min_off_m+transition_m)
         only for points ABOVE the surface. Dimples (r < 0) stay untouched.

    Move-only — nothing deleted.
    """
    from scipy.spatial import cKDTree

    def _median_voxel_ref(cloud: np.ndarray) -> np.ndarray:
        if cloud.shape[0] < 8:
            return cloud
        keys = np.floor(cloud / ref_voxel_m).astype(np.int64)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        n_vox = int(inv.max()) + 1
        ref_pts = np.empty((n_vox, 3), dtype=np.float64)
        for v in range(n_vox):
            ref_pts[v] = np.median(cloud[inv == v], axis=0)
        return ref_pts

    def _orient_outward(ref_pts: np.ndarray, nrms: np.ndarray) -> np.ndarray:
        centroid = ref_pts.mean(axis=0)
        flip = ((ref_pts - centroid) * nrms).sum(axis=1) < 0.0
        nrms = nrms.copy()
        nrms[flip] *= -1.0
        return nrms

    def _signed_resid(cloud: np.ndarray, ref_pts: np.ndarray, nrms: np.ndarray):
        tree = cKDTree(ref_pts)
        dd, ii = tree.query(cloud, k=1, workers=-1)
        nrm = nrms[ii]
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        valid = (dd <= radius_m) & (ln[:, 0] > 1e-12)
        nrm = nrm / np.maximum(ln, 1e-12)
        r = ((cloud - ref_pts[ii]) * nrm).sum(axis=1)
        r[~valid] = np.nan
        return r, nrm, valid

    n0 = int(pts.shape[0])
    if n0 < 16:
        return pts

    k_dens = min(20, n0 - 1)
    dens_tree = cKDTree(pts)
    dens_dd, _ = dens_tree.query(pts, k=k_dens + 1, workers=-1)
    density = np.sum(dens_dd[:, 1:] <= radius_m, axis=1)
    thresh = float(np.percentile(density, density_pct))
    dense_pts = pts[density >= thresh]
    if dense_pts.shape[0] < 8:
        dense_pts = pts

    ref = _median_voxel_ref(dense_pts)
    if ref.shape[0] < 8:
        return pts
    ref_normals = _orient_outward(ref, _estimate_cloud_normals(ref, radius_m=radius_m))

    r0, _, valid0 = _signed_resid(pts, ref, ref_normals)
    finite = valid0 & np.isfinite(r0)
    n_fin = int(finite.sum())
    if n_fin >= 8:
        r_ok = r0[finite]
        med = float(np.median(r_ok))
        mad = float(np.median(np.abs(r_ok - med)))
        cap = max(inlier_floor_m, mad_k * max(mad, 1e-12))
        inliers = finite & (np.abs(r0) <= cap)
        if int(inliers.sum()) >= 8:
            ref2 = _median_voxel_ref(pts[inliers])
            if ref2.shape[0] >= 8:
                ref = ref2
                ref_normals = _orient_outward(
                    ref, _estimate_cloud_normals(ref, radius_m=radius_m))
                LOG.info(
                    "Soft-surface conform: inlier rebuild %d / %d pts "
                    "(MAD cap %.2f mm)",
                    int(inliers.sum()), n0, cap * 1e3)

    r, nrm, valid = _signed_resid(pts, ref, ref_normals)
    out = pts.copy()
    n_moved = 0
    for i in range(n0):
        if not valid[i]:
            continue
        ri = float(r[i])
        if ri < min_off_m or ri > max_shift_m:
            continue
        weight = min(1.0, (ri - min_off_m) / max(1e-12, transition_m))
        if weight < 1e-6:
            continue
        out[i] = pts[i] - nrm[i] * ri * weight
        n_moved += 1

    LOG.info("Soft-surface conform: moved %d / %d pts (ramp %.2f–%.2f mm)",
             n_moved, n0, min_off_m * 1e3, (min_off_m + transition_m) * 1e3)
    if n_moved:
        out = _merge_near_duplicates(out, voxel_m=0.15e-3)
    return out


def _global_ref_conform(
    pts: np.ndarray,
    ref_voxel_m: float = 0.5e-3,
    radius_m: float = 2.0e-3,
    max_off_m: float = 0.15e-3,
    max_shift_m: float = 2.0e-3,
    density_pct: float = 50.0,
) -> np.ndarray:
    """Project every point onto a voxel-averaged reference surface.

    Strategy:
      1. Compute local density for every point (neighbours within radius_m).
         Use only the top density_pct% (dense majority) to build the reference.
         This excludes sparse edge strips / artifact clusters from the reference,
         so they get projected onto the TRUE surface instead of projecting to
         themselves.
      2. Voxel-downsample the dense subset at ref_voxel_m to get the reference.
      3. Estimate normals on the reference.
      4. For each original point compute the signed distance to the nearest
         reference point along the reference normal. If the magnitude is in
         [max_off_m, max_shift_m] the point is projected back onto the reference
         plane — move-only, nothing is deleted.
    Dimples survive: they are dense (surrounded by other dimple points) and
    remain in the reference, defining a correct local bowl.
    """
    from scipy.spatial import cKDTree

    n0 = int(pts.shape[0])
    if n0 < 16:
        return pts

    # Build reference from dense-majority points only (excludes sparse edge strips).
    k_dens = min(20, n0 - 1)
    dens_tree = cKDTree(pts)
    dens_dd, _ = dens_tree.query(pts, k=k_dens + 1, workers=-1)
    density = np.sum(dens_dd[:, 1:] <= radius_m, axis=1)
    thresh = float(np.percentile(density, density_pct))
    dense_pts = pts[density >= thresh]
    if dense_pts.shape[0] < 8:
        dense_pts = pts  # fallback: use all points

    pcd_ref = make_pcd(dense_pts).voxel_down_sample(ref_voxel_m)
    ref = np.asarray(pcd_ref.points, dtype=np.float64)
    if ref.shape[0] < 8:
        return pts
    ref_normals = _estimate_cloud_normals(ref, radius_m=radius_m)
    ref_tree = cKDTree(ref)

    dd, ii = ref_tree.query(pts, k=1, workers=-1)
    out = pts.copy()
    n_moved = 0
    for i in range(n0):
        if dd[i] > radius_m:
            continue
        j = int(ii[i])
        nrm = ref_normals[j]
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-12:
            continue
        nrm = nrm / ln
        r = float((pts[i] - ref[j]) @ nrm)
        ar = abs(r)
        if ar < max_off_m or ar > max_shift_m:
            continue
        out[i] = pts[i] - nrm * r
        n_moved += 1

    LOG.info("Global-ref conform: moved %d / %d pts", n_moved, n0)
    if n_moved:
        out = _merge_near_duplicates(out, voxel_m=0.15e-3)
    return out


def _drop_stitch_flyers(
    pts: np.ndarray,
    sor_neighbors: int = 20,
    sor_std_ratio: float = 2.0,
    radius_m: float = 1.0e-3,
    radius_min_neighbors: int = 6,
    component_voxel_m: float = 1.5e-3,
) -> np.ndarray:
    """Remove isolated specks and tiny blobs off the main stone sheet."""
    n0 = int(pts.shape[0])
    if n0 < max(sor_neighbors, radius_min_neighbors) + 2:
        return pts
    pcd = make_pcd(pts)
    pcd, _ = pcd.remove_statistical_outlier(
        nb_neighbors=sor_neighbors, std_ratio=sor_std_ratio)
    pcd, _ = pcd.remove_radius_outlier(
        nb_points=radius_min_neighbors, radius=radius_m)
    pts2 = np.asarray(pcd.points)
    if pts2.shape[0] >= 8:
        keep = _largest_voxel_component(pts2, component_voxel_m)
        pts2 = pts2[keep]
    LOG.info("Stitch flyers: %d -> %d (removed %d)", n0, len(pts2), n0 - len(pts2))
    return pts2


def _drop_offsheet_veil(
    pts: np.ndarray,
    offset_m: float = 0.20e-3,
    density_radius_m: float = 0.8e-3,
    plane_radius_m: float = 2.5e-3,
    max_nn: int = 40,
    min_plane_nn: int = 8,
) -> np.ndarray:
    """Drop sparse mist that sits off the dense local surface plane.

    Dense ridge points are kept: they have above-median neighbour counts and
    lie on the plane fitted to that dense core. Only below-median points whose
    signed distance to the dense plane exceeds ``offset_m`` are removed.
    """
    from scipy.spatial import cKDTree

    if offset_m <= 0 or pts.shape[0] < min_plane_nn + 2:
        return pts
    n0 = int(pts.shape[0])
    tree = cKDTree(pts)
    k = min(max_nn, n0)
    dist, nn = tree.query(pts, k=k, workers=-1)
    dens = np.sum(dist <= density_radius_m, axis=1)
    # Sparse vs the *local* surface: mist along a ridge is below its
    # neighbours even when the global median is low (thin rims).
    in_nb = dist <= plane_radius_m
    local_med = np.empty(n0, dtype=np.float64)
    for i in range(n0):
        ids = nn[i, in_nb[i]]
        local_med[i] = float(np.median(dens[ids])) if ids.size else float(dens[i])
    sparse = dens < local_med
    dense = dens >= np.median(dens)
    if not sparse.any() or int(dense.sum()) < min_plane_nn:
        return pts

    dense_idx = np.flatnonzero(dense)
    sparse_idx = np.flatnonzero(sparse)
    tree_d = cKDTree(pts[dense_idx])
    kd = min(max_nn, dense_idx.shape[0])
    d2, nn2 = tree_d.query(pts[sparse_idx], k=kd, workers=-1)
    if kd == 1:
        d2 = d2[:, None]
        nn2 = nn2[:, None]
    valid = d2 <= plane_radius_m
    keep = np.ones(n0, dtype=bool)
    dense_pts = pts[dense_idx]
    for j, i in enumerate(sparse_idx):
        ids = nn2[j, valid[j]]
        if ids.shape[0] < min_plane_nn:
            continue
        P = dense_pts[ids]
        c = P.mean(axis=0)
        _, _, vh = np.linalg.svd(P - c, full_matrices=False)
        if abs(float((pts[i] - c) @ vh[-1])) > offset_m:
            keep[i] = False
    n_drop = int((~keep).sum())
    LOG.info("Stitch veil: %d -> %d (removed %d sparse off-sheet, offset %.2f mm)",
             n0, n0 - n_drop, n_drop, offset_m * 1e3)
    return pts[keep]


def stitch_overlap_blend(
    frames: List[Frame],
    poses: List[np.ndarray],
    K: Intrinsics,
    overlap_m: float = 2.0e-3,
    fill_voxel_m: float = 0.8e-3,
    fill_interp: bool = False,
    smooth_radius_m: float = 2.5e-3,
    veil_m: float = 0.35e-3,
) -> o3d.geometry.PointCloud:
    """Keep unique regions at native spacing; overlap uses the best-seeing view.

    Points from every segmented view land on a grid at the median spacing of
    ``*_stone.ply``. A cell keeps the sample with the highest view weight
    (more frontal / more central). Along-normal stacks keep that same winner
    so a dimple seen in one good frame is not averaged away. Remaining holes
    are filled from segmented frames; a capped plane snap thins leftover
    double-skin without flattening millimetre-scale relief.
    """
    from scipy.spatial import cKDTree

    if not frames:
        return o3d.geometry.PointCloud()

    world_pts: List[np.ndarray] = []
    world_w: List[np.ndarray] = []
    for f, T in zip(frames, poses):
        pts, w = masked_frame_points_and_weights(f, K)
        world_pts.append(_transform_points(pts, T))
        world_w.append(w)

    nonempty = [p for p in world_pts if p.size]
    if not nonempty:
        return o3d.geometry.PointCloud()

    origin = np.min(np.stack([p.min(axis=0) for p in nonempty]), axis=0) - 2e-3
    if len(world_pts[0]) >= 8:
        nn_d, _ = cKDTree(world_pts[0]).query(world_pts[0], k=2)
        spacing = float(np.median(nn_d[:, 1]))
    else:
        spacing = 0.25e-3
    voxel = float(np.clip(spacing, 0.18e-3, 0.35e-3))
    LOG.info("Blend stitch: native spacing %.2f mm, merge cell %.2f mm "
             "(overlap band %.2f mm)",
             spacing * 1e3, voxel * 1e3, overlap_m * 1e3)

    acc_p: dict = {}
    acc_w: dict = {}
    n_views: dict = {}

    def _ingest(pts: np.ndarray, w: np.ndarray) -> int:
        if pts.size == 0:
            return 0
        keys = np.floor((pts - origin) / voxel).astype(np.int64)
        uk, inv = np.unique(keys, axis=0, return_inverse=True)
        order = np.argsort(w, kind="mergesort")
        winner = np.empty(len(uk), dtype=np.int64)
        winner[inv[order]] = order
        best_p = pts[winner]
        best_w = w[winner]
        n_new = 0
        for j, k in enumerate(map(tuple, uk.tolist())):
            ww = float(best_w[j])
            if k not in acc_p or ww > acc_w[k]:
                if k not in acc_p:
                    n_new += 1
                    n_views[k] = 1
                else:
                    n_views[k] = n_views[k] + 1
                acc_p[k] = best_p[j]
                acc_w[k] = ww
            else:
                n_views[k] = n_views[k] + 1
        return n_new

    n0 = _ingest(world_pts[0], world_w[0])
    LOG.info("Blend stitch: frame 0 seeded %d cells", n0)
    for i in range(1, len(world_pts)):
        n_new = _ingest(world_pts[i], world_w[i])
        LOG.info("Blend stitch: frame %d +%d new cells  total=%d",
                 i, n_new, len(acc_p))

    keys = list(acc_p.keys())
    model = np.stack([acc_p[k] for k in keys], axis=0)
    weights = np.asarray([acc_w[k] for k in keys], dtype=np.float64)
    LOG.info("Blend stitch: %d cells (%d overlap, best-view)",
             len(model), int(sum(1 for k in keys if n_views[k] > 1)))

    n_stack = len(model)
    model, weights = _collapse_best_along_normal(
        model, weights, overlap_m=overlap_m)
    LOG.info("Blend stitch: after stack collapse %d -> %d pts", n_stack, len(model))

    if fill_voxel_m > 0:
        model, n_fr, n_ip = fill_stitch_gaps(
            model, world_pts, voxel_m=fill_voxel_m, interp=fill_interp)
        LOG.info("Blend stitch after gap fill: %d pts (frames +%d, interp +%d)",
                 len(model), n_fr, n_ip)

    # Old pre-plane-snap veil (now replaced by tighter post-plane-snap veil below)
    # if veil_m > 0:
    #     model = _drop_offsheet_veil(model, offset_m=veil_m)

    n_before = len(model)
    model = _project_to_local_planes(
        model, radius_m=smooth_radius_m, max_shift_m=0.2e-3)
    model = _merge_near_duplicates(model, voxel_m=0.15e-3)
    LOG.info("Blend stitch: plane snap %d -> %d pts (max shift 0.20 mm)",
             n_before, len(model))
    # Tight veil drop *after* plane-snap so the sheet is well-defined (0.20 mm, 0.8 mm density)
    model = _drop_offsheet_veil(model, offset_m=0.20e-3, density_radius_m=0.8e-3)
    # First flyer pass (pre-patch)
    model = _drop_stitch_flyers(model)
    # Patch real gaps — dense-neighbour guard prevents silhouette ghost re-import
    model = _patch_from_segmented(model, world_pts)
    # Second flyer pass (post-patch) to catch any newly-added specks
    model = _drop_stitch_flyers(model)
    # Move deviated points onto the majority sheet — no deletion (0.15 mm threshold)
    model = _snap_to_majority_sheet(model, dev_min_m=0.15e-3)
    # Project top-surface floaters onto trimmed local plane — no deletion (tighter: 0.15 mm, MAD 2.0)
    model = _conform_to_general_surface(model, min_off_m=0.15e-3, mad_k=2.0)
    # Snap sparse rim specks onto majority sheet — no deletion (0.10 mm, one-sided 150°)
    model = _snap_sparse_rim_specks(model, along_min_m=0.10e-3, inplane_min_m=0.10e-3, one_sided_deg=150.0)
    # Global reference conform — coarser 1.0 mm voxel so artifact clusters don't contaminate reference
    model = _global_ref_conform(model, ref_voxel_m=1.0e-3)
    # Drop detached blobs — 3.0 mm voxel so visual gap spans empty cells, breaking thin bridges
    model = _drop_detached_blobs(model, voxel_m=3.0e-3)
    # Dead-zone floor-pancake pass: targets Y = 1.2 – 2.0 mm (the gap between the first pass's
    # low_y_m=1.2 mm and body threshold=2.0 mm).  min_occ_deg=300 only catches blobs that are
    # fully enclosed by body on ~360 degrees — the real stone rim is open on one side (~180-270°)
    # and is protected.  min_dy_m=0.5 mm works because the dead-zone gap is always ≥ 0.5 mm.
    model = _drop_detached_blobs(
        model,
        voxel_m=3.0e-3,
        low_y_m=2.0e-3,
        body_y_m=2.0e-3,
        min_occ_deg=300.0,
        min_dy_m=0.5e-3,
    )
    # Restore and tidy — cover upper 50% of stone, fill holes up to 3 mm
    model = _restore_apex_from_frames(model, world_pts, y_pct=50.0, gap_max_m=3.0e-3)
    model = _tidy_apex(model)
    # Close any remaining holes — catch wider gaps (2.5 mm) and accept 150° arc
    model = _fill_small_surface_gaps(model, gap_max_m=2.5e-3, min_arc_deg=150.0)
    # Global reference conform AGAIN as final pass — cleans up any artifacts re-added by restore/fill
    model = _global_ref_conform(model, ref_voxel_m=1.0e-3)
    # Base-outlier snap: move low-Y points (Y < 2.0 mm) that are more than 1 mm outside the
    # stone's XZ footprint at Y >= 3 mm (near-base level, narrower than mid-height).
    # Using body_y_m=3 mm avoids the over-wide mid-stone footprint that hid the blob when
    # body_y_m was 5 mm.  max_xz_gap_m=1 mm still protects the real base rim (which tapers
    # smoothly inward and stays within 1 mm of the Y=3 mm outline).
    model = _snap_base_outliers(model, body_y_m=3.0e-3, low_y_m=2.0e-3, max_xz_gap_m=1.0e-3)
    # Wide-radius conform: 6 mm neighbourhood means a 4-8 mm artifact patch covers < 20% of the
    # ball, which falls inside trim_frac=0.30 → the local plane is fitted to the surrounding
    # correct surface, not the artifact.  min_off_m=0.5 mm protects dimples shallower than 0.5 mm.
    model = _conform_to_general_surface(
        model,
        radius_m=6.0e-3,
        min_off_m=0.5e-3,
        mad_k=2.0,
        max_nn=100,
        trim_frac=0.30,
    )
    # Snap points outside the main connected body onto the stone surface — catches isolated strips.
    # body_voxel_m=0.3 mm: at this fine scale the visual gap between the bottom blob and the stone
    # body spans multiple empty voxel cells, making the blob a separate component that can be snapped.
    model = _snap_offbody_to_surface(model, body_voxel_m=0.3e-3)
    # Soft-blend pass: smooths any remaining elevated ridges with a linear-ramp weight so the
    # boundary of a lifted cluster fades smoothly into the surrounding correct surface rather
    # than stepping abruptly down.  Runs last so it sees the clean post-snap cloud.
    model = _soft_surface_conform(model)

    pcd = make_pcd(model)
    if len(model):
        pcd.colors = o3d.utility.Vector3dVector(_height_colors(model[:, 1]))
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=3e-3, max_nn=40)
        )
    return pcd


# ---------------------------------------------------------------------------
# Preview rendering (matplotlib-based, no GL required)
# ---------------------------------------------------------------------------
def render_preview(
    mesh: o3d.geometry.TriangleMesh, out_png: str,
    up: np.ndarray = None, n_views: int = 6,
) -> None:
    """Render multi-view preview with proper 2D projection and Lambert shading."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    if len(mesh.triangles) == 0:
        LOG.warning("Empty mesh; skipping preview.")
        return

    if up is None:
        up = np.array([0.0, 1.0, 0.0])
    up = up / np.linalg.norm(up)

    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)

    tmp = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = tmp - (tmp @ up) * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)

    centre = verts.mean(axis=0)
    bbox = verts.max(axis=0) - verts.min(axis=0)
    extent = float(np.linalg.norm(bbox))
    elevation = math.radians(25.0)

    # Fixed world-space lighting
    key_world = 0.4 * up + 0.7 * np.array([0.6, 0.0, 0.6])
    fill_world = 0.2 * up - 0.6 * np.array([0.6, 0.0, 0.6])
    key_world /= np.linalg.norm(key_world)
    fill_world /= np.linalg.norm(fill_world)

    # Pre-compute triangle normals
    a = verts[tris[:, 0]]
    b = verts[tris[:, 1]]
    c = verts[tris[:, 2]]
    n_world = np.cross(b - a, c - a)
    n_norms = np.linalg.norm(n_world, axis=1, keepdims=True)
    n_norms[n_norms == 0] = 1.0
    n_world /= n_norms

    cols = 3
    rows = math.ceil(n_views / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 3.6))
    axes = np.atleast_2d(axes)

    for k in range(rows * cols):
        ax = axes.flat[k]
        ax.set_aspect("equal")
        ax.axis("off")
        if k >= n_views:
            continue

        theta = 2 * math.pi * k / n_views
        view_dir = (math.cos(theta) * e1 + math.sin(theta) * e2) * math.cos(elevation) \
                   + math.sin(elevation) * up
        right = np.cross(view_dir, up)
        right /= np.linalg.norm(right)
        cam_up = np.cross(right, view_dir)
        cam_up /= np.linalg.norm(cam_up)

        # Project vertices to 2D
        rel = verts - centre
        u = rel @ right
        v = rel @ cam_up
        depth = rel @ view_dir
        tri_v = np.stack([u[tris], v[tris]], axis=-1)
        tri_d = depth[tris].mean(axis=1)

        # Double-sided shading
        n = n_world.copy()
        flip = (n @ -view_dir) < 0
        n[flip] = -n[flip]

        shade_key = np.clip(n @ key_world, 0.0, 1.0)
        shade_fill = np.clip(n @ fill_world, 0.0, 1.0)
        shade_head = np.clip(n @ -view_dir, 0.0, 1.0) ** 1.2
        ambient = 0.35
        intensity = np.clip(
            ambient + 0.45 * shade_key + 0.20 * shade_fill + 0.25 * shade_head,
            0.0, 1.0,
        )
        base = np.array([0.86, 0.74, 0.62])  # warm stone tone
        face_rgb = intensity[:, None] * base[None, :]

        # Z-sort (painter's algorithm)
        order = np.argsort(tri_d)[::-1]
        polys = tri_v[order]
        colors = np.clip(face_rgb[order], 0.0, 1.0)
        coll = PolyCollection(polys, facecolors=colors, edgecolors="none",
                              linewidths=0, antialiased=False)
        ax.add_collection(coll)
        m = max(np.ptp(u), np.ptp(v)) * 0.6 + 1e-6
        ax.set_xlim(-m, m)
        ax.set_ylim(-m, m)
        ax.set_title(f"view {k * 360 // n_views} deg", fontsize=10)

    fig.suptitle("Stone 3D reconstruction - multi-view preview", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    LOG.info("Wrote preview: %s", out_png)


def write_segmentation_preview(
    frames: List[Frame], floors: List[FloorFit], out_png: str,
) -> None:
    """Grid of depth maps with stone mask outlines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(frames)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 2.6))
    axes = np.atleast_2d(axes)

    for k in range(rows * cols):
        ax = axes.flat[k]
        ax.axis("off")
        if k >= n:
            continue
        f = frames[k]
        d = f.depth.copy()
        d_finite = d[np.isfinite(d) & (d > 0)]
        if d_finite.size:
            vmin, vmax = float(np.percentile(d_finite, 2)), float(np.percentile(d_finite, 98))
        else:
            vmin, vmax = 0.0, 1.0
        ax.imshow(d, cmap="viridis", vmin=vmin, vmax=vmax)
        if f.mask.any():
            ax.contour(f.mask.astype(float), levels=[0.5], colors="red", linewidths=0.8)
        ax.set_title(f"#{f.index} px={int(f.mask.sum())} inl={floors[k].inlier_ratio:.2f}",
                     fontsize=7)

    fig.suptitle("Auto-segmentation: depth + stone mask (red)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, facecolor="white")
    plt.close(fig)
    LOG.info("Wrote segmentation preview: %s", out_png)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(
    out_path: str,
    K: Intrinsics,
    n_frames: int,
    mesh: o3d.geometry.TriangleMesh,
    volume_mm3: float,
    elapsed_s: float,
    pair_results: dict,
    method_used: str,
    gt_report: str = "",
    registration_notes: str = "",
) -> None:
    is_wt = False
    try:
        is_wt = mesh.is_watertight() if len(mesh.triangles) else False
    except Exception:
        pass
    bbox = mesh.get_axis_aligned_bounding_box() if len(mesh.triangles) else None
    extent = np.asarray(bbox.get_extent()) * 1000 if bbox is not None else np.zeros(3)

    with open(out_path, "w") as f:
        f.write("Stone 3D Mesh Reconstruction Report\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Runtime: {elapsed_s:.1f} s\n")
        f.write(f"Input frames: {n_frames}\n\n")
        f.write("Camera intrinsics (pixels):\n")
        f.write(f"  fx={K.fx:.2f}  fy={K.fy:.2f}\n")
        f.write(f"  cx={K.cx:.2f}  cy={K.cy:.2f}\n")
        f.write(f"  W={K.width}  H={K.height}\n\n")
        f.write("Registration:\n")
        if pair_results:
            fits = [pr.fitness for pr in pair_results.values()]
            f.write(f"  Frames: {len(pair_results)}\n")
            f.write(f"  Model fitness: min={min(fits):.3f} median={np.median(fits):.3f} "
                    f"max={max(fits):.3f}\n")
        if registration_notes:
            f.write(registration_notes)
        f.write(f"\nSurface reconstruction: {method_used}\n\n")
        f.write("Mesh:\n")
        f.write(f"  Vertices: {len(mesh.vertices)}\n")
        f.write(f"  Triangles: {len(mesh.triangles)}\n")
        f.write(f"  Watertight: {is_wt}\n")
        try:
            f.write(f"  Edge-manifold: {mesh.is_edge_manifold()}\n")
        except Exception:
            pass
        f.write(f"  BBox (mm): {extent[0]:.2f} x {extent[1]:.2f} x {extent[2]:.2f}\n")
        sa_mm2 = mesh.get_surface_area() * 1e6 if len(mesh.triangles) else 0.0
        f.write(f"  Surface area (mm^2): {sa_mm2:.2f}\n\n")
        f.write("Volume:\n")
        f.write(f"  {volume_mm3:.2f} mm^3\n")
        f.write(f"  {volume_mm3 / 1000:.4f} cm^3\n")
        if gt_report:
            f.write("\n" + gt_report + "\n")
    LOG.info("Wrote report: %s", out_path)


def compare_to_gt(
    mesh: o3d.geometry.TriangleMesh,
    gt_path: str,
    volume_mm3: float,
    gt_volume_mm3: float = 0.0,
) -> str:
    """Align the final mesh to a GT point cloud and summarise the shape gap.

    Pose-invariant comparison (synthetic evaluation only): both clouds are
    centred, then a multi-start ICP (axis flips x yaw) finds the best rigid
    alignment, after which we report sorted extents, volume delta and the
    two-sided Chamfer distance (mesh->GT and GT->mesh, mean/p95). Returns a
    formatted text block for the report, or an error note on failure.
    """
    import copy
    try:
        gt = o3d.io.read_point_cloud(gt_path)
        if len(gt.points) == 0:
            return f"GT comparison: could not read points from {gt_path}"
        gt = gt.voxel_down_sample(0.0008)
        gp = np.asarray(gt.points).copy()
        gp -= gp.mean(0)
        gt.points = o3d.utility.Vector3dVector(gp)
        gt.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.003, max_nn=30))
        gt_ext = np.sort(gp.max(0) - gp.min(0))[::-1] * 1e3

        s = mesh.sample_points_uniformly(number_of_points=40000)
        sp = np.asarray(s.points)
        recon_ext = np.sort(sp.max(0) - sp.min(0))[::-1] * 1e3
        sp = sp - sp.mean(0)
        s.points = o3d.utility.Vector3dVector(sp)
        s.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.003, max_nn=30))

        best = None
        for ax in range(3):
            for yaw in np.linspace(0, 2 * math.pi, 6, endpoint=False):
                R = o3d.geometry.get_rotation_matrix_from_axis_angle(np.eye(3)[ax] * math.pi)
                R2 = o3d.geometry.get_rotation_matrix_from_axis_angle(np.array([0.0, yaw, 0.0]))
                T = np.eye(4)
                T[:3, :3] = R2 @ R
                reg = o3d.pipelines.registration.registration_icp(
                    s, gt, 0.006, T,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40))
                if best is None or reg.fitness > best[0]:
                    best = (reg.fitness, reg.transformation)
        sc = copy.deepcopy(s)
        sc.transform(best[1])
        d1 = np.asarray(sc.compute_point_cloud_distance(gt))
        d2 = np.asarray(gt.compute_point_cloud_distance(sc))

        lines = ["GT comparison (aligned, pose-invariant):",
                 f"  GT file: {gt_path}",
                 f"  Extents sorted (mm): GT {gt_ext[0]:.1f} x {gt_ext[1]:.1f} x {gt_ext[2]:.1f}"
                 f" | recon {recon_ext[0]:.1f} x {recon_ext[1]:.1f} x {recon_ext[2]:.1f}",
                 f"  Alignment fitness: {best[0]:.3f}",
                 f"  Chamfer mesh->GT: mean={d1.mean() * 1e3:.2f} p95={np.percentile(d1, 95) * 1e3:.2f} mm",
                 f"  Chamfer GT->mesh: mean={d2.mean() * 1e3:.2f} p95={np.percentile(d2, 95) * 1e3:.2f} mm"]
        if gt_volume_mm3 > 0:
            dv = volume_mm3 - gt_volume_mm3
            lines.append(f"  Volume: recon {volume_mm3:.1f} vs GT {gt_volume_mm3:.1f} mm^3 "
                         f"(delta {dv:+.1f}, {100 * dv / gt_volume_mm3:+.1f}%)")
        return "\n".join(lines)
    except Exception as e:
        return f"GT comparison failed: {e}"


# ---------------------------------------------------------------------------
# Flip-merge: combine upright + flipped reconstructions
# ---------------------------------------------------------------------------
def reconstruct_half(
    depth_dir: str,
    K: 'Intrinsics',
    width: int,
    height: int,
    icp_voxel: float,
    voxel_m: float,
    sdf_trunc_m: float,
    stone_height_thresh_m: float,
    cluster_eps_m: float,
    yaw_step_deg: float,
    min_edge_fitness: float,
    max_corr_dist: float,
    border_margin_frac: float = 0.02,
    min_fill: float = 0.15,
    floor_margin_frac: float = 0.06,
    max_stone_fraction: float = 0.40,
    floor_noise_mult: float = 4.0,
    seg_ply_dir: Optional[str] = None,
    rim_low_mult: float = 1.5,
    rim_grow_px: int = 25,
    rim_min_m: float = 0.15e-3,
    seg_clean: bool = True,
    edge_grad_m: float = 6.0e-3,
    sor_neighbors: int = 20,
    sor_std_ratio: float = 2.0,
    radius_min_neighbors: int = 0,
    radius_mult: float = 2.0,
    edge_protect_height_m: float = 3.0e-3,
    island_outward_m: float = 2.0e-3,
    island_core_height_m: float = 3.0e-3,
    blob_open_iters: int = 2,
) -> Tuple[o3d.geometry.TriangleMesh, o3d.geometry.PointCloud, List[np.ndarray]]:
    """Run segmentation + registration + TSDF fusion for one orientation.

    Returns (tsdf_mesh, merged_pointcloud, world_poses).
    """
    frames = load_frames(depth_dir, target_size=(height, width))
    LOG.info("[half] Loaded %d depth frames from %s", len(frames), depth_dir)

    floors: List[FloorFit] = []
    for f in frames:
        raw_out: dict = {}
        mask, floor = auto_segment_stone(
            f.depth, K,
            stone_height_thresh_m=stone_height_thresh_m,
            cluster_eps_m=cluster_eps_m,
            border_margin_frac=border_margin_frac,
            min_fill=min_fill,
            floor_margin_frac=floor_margin_frac,
            max_stone_fraction=max_stone_fraction,
            floor_noise_mult=floor_noise_mult,
            rim_low_mult=rim_low_mult,
            rim_grow_px=rim_grow_px,
            rim_min_m=rim_min_m,
            seg_clean=seg_clean,
            edge_grad_m=edge_grad_m,
            sor_neighbors=sor_neighbors,
            sor_std_ratio=sor_std_ratio,
            radius_min_neighbors=radius_min_neighbors,
            radius_mult=radius_mult,
            edge_protect_height_m=edge_protect_height_m,
            island_outward_m=island_outward_m,
            island_core_height_m=island_core_height_m,
            blob_open_iters=blob_open_iters,
            raw_mask_out=raw_out,
        )
        f.mask = mask
        f.raw_mask = raw_out.get("mask")
        floors.append(floor)

    if seg_ply_dir:
        write_segmentation_plys(frames, floors, K, seg_ply_dir)

    valid = [(f, fl) for f, fl in zip(frames, floors) if f.mask.any()]
    if len(valid) < 2:
        raise RuntimeError(f"Fewer than 2 valid frames in {depth_dir}")
    frames = [v[0] for v in valid]
    floors = [v[1] for v in valid]

    pcds_cam: List[o3d.geometry.PointCloud] = []
    floor_up_transforms: List[np.ndarray] = []

    for f, fl in zip(frames, floors):
        ys, xs = np.where(f.mask)
        zs = f.depth[ys, xs].astype(np.float64)
        valid_z = np.isfinite(zs) & (zs > 0)
        ys, xs, zs = ys[valid_z], xs[valid_z], zs[valid_z]
        X = (xs - K.cx) * zs / K.fx
        Y = (ys - K.cy) * zs / K.fy
        pts = np.stack([X, Y, zs], axis=1)
        pcd = make_pcd(pts)
        pcd = pcd.voxel_down_sample(icp_voxel)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=4 * icp_voxel, max_nn=30)
        )
        pcds_cam.append(pcd)
        floor_up_transforms.append(floor_up_transform(fl.normal, fl.d))

    pcds_floor_up: List[o3d.geometry.PointCloud] = []
    for pcd, T in zip(pcds_cam, floor_up_transforms):
        cp = o3d.geometry.PointCloud(pcd)
        cp.transform(T)
        cp.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=4 * icp_voxel, max_nn=30)
        )
        pcds_floor_up.append(cp)

    refined_world_from_floor_up, _ = run_pose_graph(
        pcds_floor_up, voxel=icp_voxel,
        yaw_step_deg=yaw_step_deg,
        min_edge_fitness=min_edge_fitness,
        max_corr_dist=max_corr_dist,
    )

    poses_world = [Tw @ Tf for Tw, Tf in zip(refined_world_from_floor_up, floor_up_transforms)]

    mesh_tsdf = integrate_tsdf(frames, poses_world, K, voxel_m=voxel_m, sdf_trunc_m=sdf_trunc_m)
    if len(mesh_tsdf.triangles) > 0:
        mesh_tsdf.remove_duplicated_vertices()
        mesh_tsdf.remove_duplicated_triangles()
        mesh_tsdf.remove_degenerate_triangles()
        mesh_tsdf.remove_unreferenced_vertices()

    merged_pcd = merge_pointclouds(pcds_cam, poses_world, voxel=icp_voxel)
    return mesh_tsdf, merged_pcd, poses_world


def flip_and_align(
    top_pcd: o3d.geometry.PointCloud,
    bottom_pcd: o3d.geometry.PointCloud,
    voxel: float,
) -> Tuple[o3d.geometry.PointCloud, np.ndarray]:
    """Flip the bottom point cloud 180 degrees and ICP-align to the top.

    The bottom was captured upside-down, so we rotate it 180 deg about X-axis
    to bring it right-side-up, then align using the overlapping side regions.

    Returns (aligned_bottom_pcd, T_align).
    """
    # Flip 180 degrees about X-axis (Y and Z get negated)
    T_flip = np.array([
        [1.0,  0.0,  0.0, 0.0],
        [0.0, -1.0,  0.0, 0.0],
        [0.0,  0.0, -1.0, 0.0],
        [0.0,  0.0,  0.0, 1.0],
    ])
    bottom_flipped = o3d.geometry.PointCloud(bottom_pcd)
    bottom_flipped.transform(T_flip)

    # Estimate normals for ICP
    _ensure_normals(top_pcd, voxel)
    _ensure_normals(bottom_flipped, voxel)

    # Coarse alignment: translate bottom centroid to match top centroid in XZ
    top_center = np.asarray(top_pcd.points).mean(axis=0)
    bot_center = np.asarray(bottom_flipped.points).mean(axis=0)
    T_translate = np.eye(4)
    T_translate[0, 3] = top_center[0] - bot_center[0]
    T_translate[2, 3] = top_center[2] - bot_center[2]
    bottom_flipped.transform(T_translate)

    # Multi-stage ICP alignment using the overlapping side regions
    T_init = np.eye(4)
    res = multi_stage_icp(bottom_flipped, top_pcd, voxel, T_init)
    LOG.info("Flip-merge ICP: fitness=%.3f, RMSE=%.6f", res.fitness, res.inlier_rmse)

    T_total = np.asarray(res.transformation) @ T_translate @ T_flip
    bottom_aligned = o3d.geometry.PointCloud(bottom_pcd)
    bottom_aligned.transform(T_total)

    return bottom_aligned, T_total


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--depth_dir", required=True,
                   help="Directory containing .npy depth files.")
    p.add_argument("--intrinsics", default="splits/stone/intrinsics.txt",
                   help="Path to normalized intrinsics.txt file (fallback when --fx/--fy/--cx/--cy "
                        "are not given, e.g. synthetic runs).")
    p.add_argument("--sequence", default="stone_01",
                   help="Sequence key in intrinsics file (only used with the normalized file).")
    p.add_argument("--fx", type=float, default=None,
                   help="Camera focal length x in PIXELS (real camera). If --fx/--fy/--cx/--cy are "
                        "all given, they are used directly and the intrinsics file is ignored.")
    p.add_argument("--fy", type=float, default=None, help="Camera focal length y in pixels.")
    p.add_argument("--cx", type=float, default=None, help="Principal point x in pixels.")
    p.add_argument("--cy", type=float, default=None, help="Principal point y in pixels.")
    p.add_argument("--width", type=int, default=0,
                   help="Optional override of depth width; 0 = auto-detect from the .npy files.")
    p.add_argument("--height", type=int, default=0,
                   help="Optional override of depth height; 0 = auto-detect from the .npy files.")
    p.add_argument("--max_dim", type=int, default=0,
                   help="If >0 and the depth is larger, downsample so its max side equals this "
                        "(intrinsics are scaled to match). Keeps large real photos tractable.")
    p.add_argument("--voxel_mm", type=float, default=0.5,
                   help="TSDF voxel size (mm).")
    p.add_argument("--sdf_trunc_mm", type=float, default=3.0,
                   help="TSDF SDF truncation distance (mm). ~6x voxel keeps multi-view fusion "
                        "coherent (smaller values fragment the thin stone surface); raise it if "
                        "the fused surface is noisy or fragmented.")
    p.add_argument("--icp_voxel_mm", type=float, default=0.6,
                   help="Voxel size for ICP downsampling (mm).")
    p.add_argument("--stone_height_mm", type=float, default=1.0,
                   help="Min height above floor for stone classification (mm). Keep firm: lowering "
                        "it does not add stone relief, it only lets the near-contact floor skirt "
                        "bleed in (widening the footprint and inflating volume).")
    p.add_argument("--cluster_eps_mm", type=float, default=2.0,
                   help="DBSCAN epsilon for stone clustering (mm).")
    p.add_argument("--seg_border_margin_frac", type=float, default=0.02,
                   help="Border margin (fraction of min(H,W)) for rejecting border-hugging "
                        "floor clusters during stone segmentation. The stone is assumed framed "
                        "fully inside; raise if the stone can reach the frame edge.")
    p.add_argument("--seg_min_fill", type=float, default=0.15,
                   help="Minimum bounding-box fill ratio for an interior cluster to be accepted "
                        "as the stone before falling back to a looser choice.")
    p.add_argument("--seg_floor_margin_frac", type=float, default=0.06,
                   help="Width (fraction of min(H,W)) of the border ring used to anchor the floor "
                        "plane. The ring is assumed pure floor (stone framed inside). Widen if the "
                        "floor is noisy near edges; narrow if the stone can approach the frame edge.")
    p.add_argument("--seg_rim_low_mult", type=float, default=1.5,
                   help="Second, lower height cut (in floor-noise sigmas) used to grow the stone "
                        "mask back down to its contact with the floor; only pixels connected to "
                        "the already-selected stone are admitted. Must be below "
                        "--floor_noise_mult; 0 disables rim recovery.")
    p.add_argument("--seg_rim_grow_px", type=int, default=25,
                   help="Maximum dilation steps (pixels) for the rim growth above; growth "
                        "normally converges in ~15. 0 disables rim recovery.")
    p.add_argument("--seg_rim_min_mm", type=float, default=0.33,
                   help="Lowest height (mm) the rim-growth cut is allowed to reach. Caps a "
                        "noisy floor-sigma estimate so the red mask can sit close to the "
                        "table. Connectivity still rejects unconnected floor pixels.")
    p.add_argument("--no_seg_clean", dest="seg_clean", action="store_false",
                   help="Disable outlier pruning of the segmented stone mask (mixed-pixel "
                        "silhouette veil + sparse flyers). Pruning is on by default.")
    p.add_argument("--seg_edge_grad_mm", type=float, default=3,
                   help="Reject stone pixels whose 3x3 depth range exceeds this (mm); these "
                        "straddle the stone/floor silhouette and back-project into a veil of "
                        "mixed pixels. 0 disables. Raise if the stone rim gets truncated.")
    p.add_argument("--seg_island_mm", type=float, default=2.0,
                   help="Drop low stone pixels whose floor-plane distance to the tall core "
                        "exceeds this (mm). Removes detached floor islands that rim-growth "
                        "can attach via a thin skirt. 0 disables. The real contact band "
                        "under the stone is typically <0.5 mm from the core.")
    p.add_argument("--seg_island_core_mm", type=float, default=3.0,
                   help="Height (mm) above the floor that defines the tall stone core used "
                        "by --seg_island_mm.")
    p.add_argument("--seg_blob_open", type=int, default=2,
                   help="Opening iterations used to find small isolated stone blobs attached "
                        "by a thin neck; those blobs are removed, the major stone is kept. "
                        "0 disables. Does not replace the mask with the eroded opening.")
    p.add_argument("--seg_edge_protect_mm", type=float, default=3.0,
                   help="Do not apply the edge-gradient cut to stone pixels below this height "
                        "(mm) above the floor. The contact band is a real stone/floor jump, "
                        "so cutting it leaves a grey skirt on the stone. 0 disables the "
                        "exemption. Statistical / connectivity pruning still apply.")
    p.add_argument("--seg_sor_neighbors", type=int, default=20,
                   help="k for statistical outlier removal on the segmented stone points; "
                        "0 disables that cut.")
    p.add_argument("--seg_sor_std", type=float, default=1.5,
                   help="Statistical outlier removal std-dev ratio (lower = more aggressive).")
    p.add_argument("--seg_radius_min_neighbors", type=int, default=10,
                   help="Minimum neighbours inside --seg_radius_mult x --cluster_eps_mm for a "
                        "stone point to survive an extra density cut. Off (0) by default: it "
                        "costs minutes per frame and the statistical cut already covers it.")
    p.add_argument("--seg_radius_mult", type=float, default=2.0,
                   help="Radius (in units of --cluster_eps_mm) for the density cut above.")
    p.add_argument("--floor_noise_mult", type=float, default=4.0,
                   help="Height cut for stone pixels is max(--stone_height_mm, this * floor "
                        "residual MAD). Default 4.0 is conservative and can truncate the "
                        "stone's lower rim, forcing the watertight closure to invent a "
                        "vertical wall down to the floor. Lower to ~1.5-2.5 to keep more of "
                        "the rim when the depth maps are clean.")
    p.add_argument("--max_stone_fraction", type=float, default=0.40,
                   help="Maximum fraction of image pixels the stone cluster can cover before "
                        "treating segmentation as failed (default 0.40). Raise to 0.60-0.80 for "
                        "close-up captures where the stone fills a large portion of the image "
                        "(e.g. when camera-to-floor distance is much shorter than the training set).")
    p.add_argument("--yaw_step_deg", type=float, default=3.0,
                   help="Yaw sweep step size (degrees).")
    p.add_argument("--min_edge_fitness", type=float, default=0.40,
                   help="Minimum ICP fitness to keep pose-graph edge (general registration).")
    p.add_argument("--seq_coarse_step_deg", type=float, default=2.0,
                   help="Yaw step (deg) of the full 360-degree probe sweep used to measure the "
                        "real per-frame rotation in sequential registration.")
    p.add_argument("--seq_window_deg", type=float, default=10.0,
                   help="Half-width (deg) of the narrow yaw search around the measured step "
                        "when matching each consecutive pair.")
    p.add_argument("--registration",
                   choices=["sequential", "turntable", "general"], default="sequential",
                   help="Registration method. 'turntable' (default) exploits the even angular "
                        "spacing of the views about the vertical axis for a robust global fit; "
                        "'general' uses the blind pairwise yaw-sweep + pose-graph.")
    p.add_argument("--total_sweep_deg", type=float, default=360.0,
                   help="Total rotation swept by the evenly-spaced views (turntable mode). "
                        "Default 360 = one full revolution over the N frames.")
    p.add_argument("--turntable_refine_iters", type=int, default=4,
                   help="Number of model-ICP refinement iterations (turntable mode).")
    p.add_argument("--frame_min_fitness", type=float, default=0.3,
                   help="Drop a frame whose model-ICP fitness stays below this (turntable mode), "
                        "so one badly segmented frame cannot smear the merge.")
    p.add_argument("--shape_prior", choices=["off", "fallback", "always"], default="off",
                   help="Turntable cylindrical shape prior (robust radius envelope r(phi,y) about "
                        "the axis). 'off' (default) uses flat-closure -> Poisson-flat -> height-field. "
                        "'fallback' inserts the prior before the height-field fallback; 'always' forces "
                        "it as the primary reconstruction.")
    p.add_argument("--prior_n_phi", type=int, default=180,
                   help="Azimuth bins for the cylindrical shape prior.")
    p.add_argument("--prior_cell_y_mm", type=float, default=1.0,
                   help="Height bin size (mm) for the cylindrical shape prior.")
    p.add_argument("--prior_radius_pct", type=float, default=92.0,
                   help="Per-cell radius percentile (outer envelope) for the shape prior.")
    p.add_argument("--no_prior_flare_guard", dest="prior_flare_guard", action="store_false",
                   help="Disable the near-base flare guard of the shape prior (guard is on by "
                        "default; it stops the base bulging wider than the body above it).")
    p.set_defaults(prior_flare_guard=True)
    p.add_argument("--gt_pointcloud", default=None,
                   help="Optional ground-truth point cloud (.ply) for synthetic evaluation. When "
                        "given, the final mesh is aligned to it and extents/Chamfer/volume-delta "
                        "are logged and written to the report. Omit for real captures (no GT).")
    p.add_argument("--gt_volume_mm3", type=float, default=0.0,
                   help="Optional known GT volume (mm^3) to report a volume delta against "
                        "(used with --gt_pointcloud).")
    p.add_argument("--output_dir", default="reconstruction_output_mesh",
                   help="Output directory for results.")
    p.add_argument("--stitch_mode", choices=("blend", "first_wins"), default="blend",
                   help="How to treat overlap between aligned segmented clouds. "
                        "'blend' (default) keeps unique regions and fuses the overlap "
                        "band into one sheet. 'first_wins' keeps the earlier view and "
                        "drops later overlap.")
    p.add_argument("--stitch_overlap_mm", type=float, default=2.0,
                   help="Overlap band (mm). In blend mode, later-frame points closer "
                        "than this are fused with the model; farther points are appended. "
                        "In first_wins, later points closer than this are dropped.")
    p.add_argument("--stitch_fill_voxel_mm", type=float, default=0.8,
                   help="Voxel size (mm) for detecting surface holes after stitching. "
                        "Later segmented frames may donate points into those holes even "
                        "if they were inside --stitch_overlap_mm of the rim. 0 disables.")
    p.add_argument("--stitch_interp", dest="stitch_fill_interp", action="store_true",
                   help="Invent hole points from the surrounding surface after stitching. "
                        "On by default for first_wins; off by default for blend.")
    p.add_argument("--no_stitch_interp", dest="stitch_fill_interp", action="store_false",
                   help="Do not invent points from the surrounding surface; only fill "
                        "holes with real segmented-frame points.")
    p.set_defaults(stitch_fill_interp=None)
    p.add_argument("--stitch_veil_mm", type=float, default=0.35,
                   help="After blending, drop sparse points farther than this (mm) from "
                        "the dense local surface. 0 disables. Does not tighten global SOR.")
    p.add_argument("--skip_seg_ply", action="store_true",
                   help="Skip writing per-frame segmentation PLYs (saves ~3 min when "
                        "only the stitch post-processing is being tuned).")
    p.add_argument("--also_watertight", dest="stitch_only", action="store_false",
                   help="Also run TSDF fusion and the watertight mesh (slow). Default is "
                        "stitch-only: segmented-surface point cloud, no solid.")
    p.set_defaults(stitch_only=True)
    p.add_argument("--flip_dir", default=None,
                   help="Optional directory with flipped (upside-down) .npy depth files. "
                        "When provided, both orientations are reconstructed and merged "
                        "for full 360-degree coverage (no dome cap needed).")
    p.add_argument("--cap_depth_ratio", type=float, default=0.15,
                   help="Legacy dome-cap depth as fraction of stone height (only used by the "
                        "old make_watertight path; standard mode now uses a flat base).")
    p.add_argument("--fill_hole_mm", type=float, default=3.0,
                   help="Max interior-hole size (mm) filled on the top surface before the flat "
                        "base cap (flat-closure fallback only).")
    p.add_argument("--poisson_density_quantile", type=float, default=0.02,
                   help="Density trim quantile for Poisson-flat fallback. Lower keeps more fine "
                        "detail; higher removes noisy fringes but can over-smooth small stones.")
    p.add_argument("--base_bevel_rings", type=int, default=10,
                   help="Number of intermediate rings used to round the transition from "
                        "the TSDF side surface to the flat base (default 10). 0 = sharp "
                        "vertical wall; higher = smoother rounded bottom edge.")
    p.add_argument("--base_bevel_bulge", type=float, default=0.0,
                   help="Deprecated (ignored). Outward base flare is disabled.")
    p.add_argument("--base_fillet_radius_mm", type=float, default=2.0,
                   help="Quarter-round fillet radius at the bottom edge (mm). Set larger "
                        "than the skirt drop to use the full skirt height as the radius "
                        "(default 2.0 = full-arc from TSDF rim to floor).")
    p.add_argument("--base_fillet_strength", type=float, default=None,
                   help="Deprecated. Ignored; use --base_fillet_radius_mm instead.")
    p.add_argument("--base_fillet_inward", type=float, default=None,
                   help="Deprecated alias for --base_fillet_strength.")
    p.add_argument("--base_hang_frac", type=float, default=0.0,
                   help="Minimum fraction of skirt height kept as straight vertical wall "
                        "before the quarter round (default 0.0 = arc starts at TSDF rim).")
    p.add_argument("--base_crop_mm", type=float, default=0.0,
                   help="Extra bottom crop: remove TSDF triangles below this height (mm) "
                        "above the floor before closure (default 0 = no extra crop). "
                        "Use e.g. 2.5 for large stones with near-floor TSDF artifacts.")
    p.add_argument("--mesh_smooth_iters", type=int, default=10,
                   help="Taubin smoothing iterations applied to the TSDF stone surface "
                        "before base closure (default 10). 0 = disabled.")
    p.add_argument("--mesh_spike_mult", type=float, default=3.0,
                   help="Spike detection threshold multiplier (default 3.0). Lower = "
                        "more aggressive removal. Vertices displaced more than "
                        "mesh_spike_mult × median from their k-ring mean are snapped.")
    p.add_argument("--mesh_spike_ring", type=int, default=2,
                   help="Neighbourhood ring depth for spike detection (default 2). "
                        "Ring 2 catches multi-vertex protrusion clusters that 1-ring "
                        "detection misses.")
    p.add_argument("--mesh_spike_rounds", type=int, default=3,
                   help="Number of snap→recompute cycles before Taubin (default 3). "
                        "Each round re-evaluates the updated mesh so cascaded clusters "
                        "are progressively removed.")
    p.add_argument("--rim_smooth_iters", type=int, default=0,
                   help="Light Taubin smoothing iterations on the final mesh (default 0). "
                        "Values >0 blur the quarter-round base fillet; keep at 0 when a "
                        "crisp rounded bottom edge is required.")
    p.add_argument("--hf_cell_mm", type=float, default=1.0,
                   help="Grid cell size (mm) for the height-field watertight solid. Smaller = "
                        "finer surface but more triangles.")
    p.add_argument("--hf_height_pct", type=float, default=92.0,
                   help="Per-cell percentile of point heights used as the top surface for the "
                        "height-field solid (robust to spike outliers).")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    t0 = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.base_fillet_inward is not None or args.base_fillet_strength is not None:
        LOG.warning("--base_fillet_strength/--base_fillet_inward are deprecated; "
                    "use --base_fillet_radius_mm instead.")

    # 1. Detect depth resolution, resolve working size, and build intrinsics.
    src_h, src_w = detect_depth_size(args.depth_dir)
    if args.width and args.height:  # explicit override (rare)
        src_h, src_w = args.height, args.width
    H, W, scale = resolve_working_size(src_h, src_w, args.max_dim)
    LOG.info("Depth resolution: source %dx%d -> working %dx%d (scale %.4f)",
             src_w, src_h, W, H, scale)

    if None not in (args.fx, args.fy, args.cx, args.cy):
        K = Intrinsics(src_w, src_h, args.fx, args.fy, args.cx, args.cy)
        LOG.info("Using pixel intrinsics from CLI (real camera).")
    else:
        K = load_intrinsics(args.intrinsics, args.sequence, src_w, src_h)
        LOG.info("Using normalized intrinsics '%s' from %s", args.sequence, args.intrinsics)
    if scale != 1.0:  # scale intrinsics to the downsampled working resolution
        K = Intrinsics(W, H, K.fx * scale, K.fy * scale, K.cx * scale, K.cy * scale)
    LOG.info("Intrinsics (working): fx=%.2f fy=%.2f cx=%.2f cy=%.2f  W=%d H=%d",
             K.fx, K.fy, K.cx, K.cy, K.width, K.height)

    frames = load_frames(args.depth_dir, target_size=(H, W))
    LOG.info("Loaded %d depth frames", len(frames))

    # Metric-scale sanity guard: volume is only correct if depth is metric metres.
    med_depths = [float(np.median(f.depth[np.isfinite(f.depth) & (f.depth > 0)]))
                  for f in frames if np.isfinite(f.depth).any() and (f.depth > 0).any()]
    if med_depths:
        med = float(np.median(med_depths))
        LOG.info("Median scene depth: %.3f m", med)
        if med < 0.05 or med > 3.0:
            LOG.warning("Median depth %.3f m is outside the plausible metric range "
                        "[0.05, 3.0] m. If these are real photos, regenerate the .npy with "
                        "configs/infer_real_args.txt and set --ref_plane_depth to the measured "
                        "camera-to-surface distance so the depth is metric.", med)

    # 2-3. Auto-segment stone in each frame (or reload from cache if available)
    seg_ply_dir    = os.path.join(args.output_dir, "segmentation_ply")
    seg_cache_path = os.path.join(seg_ply_dir, "seg_cache.npz")

    if args.skip_seg_ply and os.path.exists(seg_cache_path):
        # Fast path: load pre-computed masks and floors from cache, skip segmentation.
        LOG.info("--skip_seg_ply: segmentation cache found, skipping segmentation.")
        _sc = np.load(seg_cache_path, allow_pickle=True)
        floors: List[FloorFit] = [
            FloorFit(
                normal=_sc["floor_normals"][i].copy(),
                d=float(_sc["floor_ds"][i]),
                inlier_ratio=float(_sc["floor_inliers"][i]),
            )
            for i in range(len(_sc["indices"]))
        ]
        for i, f in enumerate(frames):
            f.mask     = _sc["masks"][i].astype(bool)
            f.raw_mask = None
        LOG.info("--skip_seg_ply: loaded %d segmented frames from cache.", len(floors))
    else:
        # Full path: run per-frame segmentation, write PLYs, save cache.
        floors = []
        for f in frames:
            raw_out: dict = {}
            mask, floor = auto_segment_stone(
                f.depth, K,
                stone_height_thresh_m=args.stone_height_mm * 1e-3,
                cluster_eps_m=args.cluster_eps_mm * 1e-3,
                border_margin_frac=args.seg_border_margin_frac,
                min_fill=args.seg_min_fill,
                floor_margin_frac=args.seg_floor_margin_frac,
                max_stone_fraction=args.max_stone_fraction,
                floor_noise_mult=args.floor_noise_mult,
                rim_low_mult=args.seg_rim_low_mult,
                rim_grow_px=args.seg_rim_grow_px,
                rim_min_m=args.seg_rim_min_mm * 1e-3,
                seg_clean=args.seg_clean,
                edge_grad_m=args.seg_edge_grad_mm * 1e-3,
                sor_neighbors=args.seg_sor_neighbors,
                sor_std_ratio=args.seg_sor_std,
                radius_min_neighbors=args.seg_radius_min_neighbors,
                radius_mult=args.seg_radius_mult,
                edge_protect_height_m=args.seg_edge_protect_mm * 1e-3,
                island_outward_m=args.seg_island_mm * 1e-3,
                island_core_height_m=args.seg_island_core_mm * 1e-3,
                blob_open_iters=args.seg_blob_open,
                raw_mask_out=raw_out,
            )
            f.mask     = mask
            f.raw_mask = raw_out.get("mask")
            floors.append(floor)

        LOG.info("Writing per-frame segmented PLYs...")
        write_segmentation_plys(frames, floors, K, seg_ply_dir)
        # Save cache so next run with --skip_seg_ply can skip segmentation.
        os.makedirs(seg_ply_dir, exist_ok=True)
        np.savez_compressed(
            seg_cache_path,
            depths        = np.stack([f.depth for f in frames]),
            masks         = np.stack([f.mask  for f in frames]),
            indices       = np.array([f.index for f in frames]),
            names         = np.array([f.name  for f in frames], dtype=object),
            floor_normals = np.stack([fl.normal       for fl in floors]),
            floor_ds      = np.array([fl.d            for fl in floors]),
            floor_inliers = np.array([fl.inlier_ratio for fl in floors]),
        )
        LOG.info("Seg cache saved -> %s", seg_cache_path)

    # Drop frames with empty masks
    valid = [(f, fl) for f, fl in zip(frames, floors) if f.mask.any()]
    if len(valid) < 2:
        LOG.error("Fewer than 2 frames with valid stone segmentation.")
        return 1
    if len(valid) < len(frames):
        LOG.warning("Dropped %d/%d frames with empty masks", len(frames) - len(valid), len(frames))
    frames = [v[0] for v in valid]
    floors = [v[1] for v in valid]

    # 4. Build per-frame point clouds and the floor-up frame
    icp_voxel = args.icp_voxel_mm * 1e-3
    pcds_cam: List[o3d.geometry.PointCloud] = []
    for f in frames:
        ys, xs = np.where(f.mask)
        zs = f.depth[ys, xs].astype(np.float64)
        valid_z = np.isfinite(zs) & (zs > 0)
        ys, xs, zs = ys[valid_z], xs[valid_z], zs[valid_z]
        X = (xs - K.cx) * zs / K.fx
        Y = (ys - K.cy) * zs / K.fy
        pts = np.stack([X, Y, zs], axis=1)
        pcd = make_pcd(pts)
        pcd = pcd.voxel_down_sample(icp_voxel)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=4 * icp_voxel, max_nn=30)
        )
        pcds_cam.append(pcd)

    if args.registration in ("sequential", "turntable"):
        # ONE shared floor-up frame (camera fixed => floor is a single plane); the
        # only residual inter-frame motion is then the turntable rotation.
        floor_global = global_floor_fit(floors)
        T_floor_up = floor_up_transform(floor_global.normal, floor_global.d)
        floor_up_transforms = [T_floor_up for _ in frames]
    else:
        floor_up_transforms = [floor_up_transform(fl.normal, fl.d) for fl in floors]

    # Transform to floor-up frame
    pcds_floor_up: List[o3d.geometry.PointCloud] = []
    for pcd, T in zip(pcds_cam, floor_up_transforms):
        cp = o3d.geometry.PointCloud(pcd)
        cp.transform(T)
        cp.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=4 * icp_voxel, max_nn=30)
        )
        pcds_floor_up.append(cp)

    LOG.info("Floor-up clouds: min=%d max=%d points",
             min(len(p.points) for p in pcds_floor_up),
             max(len(p.points) for p in pcds_floor_up))

    # 5-6. Registration -> world-from-floor-up poses
    pair_results: dict = {}
    registration_notes = ""
    turntable_center_xz: Optional[np.ndarray] = None
    if args.registration in ("sequential", "turntable"):
        if args.registration == "sequential":
            LOG.info("Registration: sequential chaining of consecutive views "
                     "(%.1f deg total sweep)", args.total_sweep_deg)
            tt_poses, keep_mask, tt_info = sequential_register(
                pcds_floor_up, voxel=icp_voxel,
                total_sweep_deg=args.total_sweep_deg,
                coarse_step_deg=args.seq_coarse_step_deg,
                window_deg=args.seq_window_deg,
                refine_iters=args.turntable_refine_iters,
                frame_min_fitness=args.frame_min_fitness,
            )
        else:
            LOG.info("Registration: turntable-constrained (even spacing over %.1f deg)",
                     args.total_sweep_deg)
            tt_poses, keep_mask, tt_info = turntable_register(
                pcds_floor_up, voxel=icp_voxel,
                total_sweep_deg=args.total_sweep_deg,
                refine_iters=args.turntable_refine_iters,
                frame_min_fitness=args.frame_min_fitness,
            )
        # Drop badly-fitting frames from all index-aligned lists.
        fitness = np.asarray(tt_info["fitness"])
        if not keep_mask.all():
            frames = [f for f, k in zip(frames, keep_mask) if k]
            pcds_cam = [p for p, k in zip(pcds_cam, keep_mask) if k]
            floor_up_transforms = [t for t, k in zip(floor_up_transforms, keep_mask) if k]
            tt_poses = [t for t, k in zip(tt_poses, keep_mask) if k]
            fitness = fitness[keep_mask]
            if len(frames) < 2:
                LOG.error("Fewer than 2 frames survived the turntable fitness gate.")
                return 1
        refined_world_from_floor_up = tt_poses
        turntable_center_xz = np.asarray(tt_info["center_xz"], dtype=np.float64)
        if args.registration == "sequential":
            pf = np.asarray(tt_info["pair_fitness"])
            registration_notes = (
                f"  Mode: sequential (consecutive views chained)\n"
                f"  Measured rotation per frame: {tt_info['step_deg']:+.2f} deg "
                f"(nominal {args.total_sweep_deg / max(len(pf), 1):+.2f})\n"
                f"  Total sweep: {tt_info['step_deg'] * len(pf):+.1f} deg\n"
                f"  Loop-closure residual: {tt_info['loop_residual_deg']:+.2f} deg\n"
                f"  Consecutive-pair fitness: min={pf.min():.3f} "
                f"median={np.median(pf):.3f} max={pf.max():.3f}\n")
        # Synthetic per-frame "pair" fitness so the report shows alignment quality.
        pair_results = {
            i: PairResult(T=np.eye(4), fitness=float(fit), rmse=0.0,
                          yaw_margin=0.0, yaw_ambiguous=False, used_fpfh=False)
            for i, fit in enumerate(fitness)
        }
    else:
        LOG.info("Registration: general pairwise pose-graph")
        max_corr = 4.0e-3
        refined_world_from_floor_up, pair_results = run_pose_graph(
            pcds_floor_up, voxel=icp_voxel,
            yaw_step_deg=args.yaw_step_deg,
            min_edge_fitness=args.min_edge_fitness,
            max_corr_dist=max_corr,
        )

    # Final world-from-camera poses
    poses_world = [Tw @ Tf for Tw, Tf in zip(refined_world_from_floor_up, floor_up_transforms)]

    # Stitched segmented surface. Blend keeps unique regions at full
    # resolution and fuses the overlap band; first_wins is the old cut.
    stitch_fn = stitch_overlap_blend if args.stitch_mode == "blend" else stitch_first_wins
    if args.stitch_fill_interp is None:
        fill_interp = args.stitch_mode != "blend"
    else:
        fill_interp = bool(args.stitch_fill_interp)
    LOG.info("Stitching full-resolution segmented clouds (%s)...", args.stitch_mode)
    stitch_kw = dict(
        overlap_m=args.stitch_overlap_mm * 1e-3,
        fill_voxel_m=args.stitch_fill_voxel_mm * 1e-3,
        fill_interp=fill_interp,
    )
    if args.stitch_mode == "blend":
        stitch_kw["veil_m"] = args.stitch_veil_mm * 1e-3
    stitched_pcd = stitch_fn(frames, poses_world, K, **stitch_kw)
    out = args.output_dir
    os.makedirs(out, exist_ok=True)
    surface_path = os.path.join(out, "stone_surface.ply")
    pcd_path = os.path.join(out, "stone_pointcloud.ply")
    o3d.io.write_point_cloud(surface_path, stitched_pcd, write_ascii=False)
    o3d.io.write_point_cloud(pcd_path, stitched_pcd, write_ascii=False)
    LOG.info("Wrote stitched surface (%d pts): %s", len(stitched_pcd.points), surface_path)
    LOG.info("Wrote point cloud (same stitch): %s", pcd_path)

    if args.stitch_only:
        LOG.info("Stitch-only mode: skipping TSDF / watertight solid.")
        write_segmentation_preview(frames, floors, os.path.join(out, "segmentation_preview.png"))
        elapsed = time.time() - t0
        empty = o3d.geometry.TriangleMesh()
        write_report(
            os.path.join(out, "reconstruction_report.txt"), K, len(frames),
            empty, 0.0, elapsed, pair_results,
            f"{args.stitch_mode} stitch of segmented surfaces (no watertight solid)",
            gt_report="", registration_notes=registration_notes,
        )
        LOG.info("Done in %.1fs. Stitched surface = %d points",
                 elapsed, len(stitched_pcd.points))
        return 0

    # 7. TSDF fusion (optional; --also_watertight)
    mesh_tsdf = integrate_tsdf(
        frames, poses_world, K,
        voxel_m=args.voxel_mm * 1e-3,
        sdf_trunc_m=args.sdf_trunc_mm * 1e-3,
    )
    # Keep components that are at least 5% of the largest (avoids losing detail)
    if len(mesh_tsdf.triangles) > 0:
        mesh_tsdf.remove_duplicated_vertices()
        mesh_tsdf.remove_duplicated_triangles()
        mesh_tsdf.remove_degenerate_triangles()
        mesh_tsdf.remove_unreferenced_vertices()
        try:
            clusters, sizes, _ = mesh_tsdf.cluster_connected_triangles()
            clusters = np.asarray(clusters)
            sizes = np.asarray(sizes)
            if sizes.size > 0:
                threshold = max(50, int(0.05 * sizes.max()))
                bad = sizes[clusters] < threshold
                mesh_tsdf.remove_triangles_by_mask(bad)
                mesh_tsdf.remove_unreferenced_vertices()
                LOG.info("TSDF after filtering: %d verts, %d tris (kept components >= %d)",
                         len(mesh_tsdf.vertices), len(mesh_tsdf.triangles), threshold)
        except Exception as e:
            LOG.warning("Component filtering failed: %s", e)

    # Pre-fill small interior holes in the TSDF surface before saving and closure.
    # Stones with sparse floor coverage get 10-40 tiny holes that look like bottom
    # edge artifacts.  Fan-capping them here fixes the debug view AND the closure.
    _tsdf_loops = _boundary_loops(mesh_tsdf)
    if len(_tsdf_loops) > 1:
        _tsdf_sorted = sorted(_tsdf_loops, key=len, reverse=True)
        _tsdf_main = len(_tsdf_sorted[0])
        _tsdf_verts = np.asarray(mesh_tsdf.vertices, dtype=np.float64)
        _tsdf_ev: List[np.ndarray] = []
        _tsdf_et: List[List[int]] = []
        _tsdf_base = len(_tsdf_verts)
        _tsdf_nfill = 0
        for _th in _tsdf_sorted[1:]:
            if len(_th) < 3 or len(_th) > _tsdf_main * 0.20:
                continue
            _fan_cap(_th, _tsdf_verts, np.array([0.0, 1.0, 0.0]),
                     _tsdf_ev, _tsdf_et, _tsdf_base)
            _tsdf_nfill += 1
        if _tsdf_nfill:
            _tv = (np.vstack([_tsdf_verts, np.array(_tsdf_ev, dtype=np.float64)])
                   if _tsdf_ev else _tsdf_verts)
            _tt = (np.vstack([np.asarray(mesh_tsdf.triangles), np.array(_tsdf_et, dtype=np.int64)])
                   if _tsdf_et else np.asarray(mesh_tsdf.triangles))
            _tmesh = o3d.geometry.TriangleMesh()
            _tmesh.vertices  = o3d.utility.Vector3dVector(_tv)
            _tmesh.triangles = o3d.utility.Vector3iVector(_tt.astype(np.int32))
            _tmesh.remove_duplicated_vertices()
            _tmesh.remove_duplicated_triangles()
            _tmesh.remove_degenerate_triangles()
            _tmesh.remove_unreferenced_vertices()
            mesh_tsdf = keep_largest_component(_tmesh)
            mesh_tsdf.compute_vertex_normals()
            LOG.info("Pre-filled %d small interior TSDF holes (loops %d → %d)",
                     _tsdf_nfill, len(_tsdf_loops), len(_boundary_loops(mesh_tsdf)))

    # Debug dump of the TSDF top surface (after hole pre-fill, before closure).
    try:
        os.makedirs(args.output_dir, exist_ok=True)
        o3d.io.write_triangle_mesh(
            os.path.join(args.output_dir, "debug_tsdf_top.ply"), mesh_tsdf, write_ascii=False)
    except Exception as e:
        LOG.warning("Could not dump debug TSDF mesh: %s", e)

    # 8. Watertight closure or flip-merge
    floor_normal_world = np.array([0.0, 1.0, 0.0])
    floor_d_world = 0.0
    method_used = "TSDF + dome cap"

    if args.flip_dir and os.path.isdir(args.flip_dir):
        # --- FLIP-MERGE MODE ---
        LOG.info("=== Flip-merge mode: processing flipped depth images ===")
        method_used = "TSDF flip-merge (top + bottom)"

        # Reconstruct bottom half from flipped images
        try:
            mesh_bottom, pcd_bottom, _ = reconstruct_half(
                args.flip_dir, K, W, H,
                icp_voxel, args.voxel_mm * 1e-3, args.sdf_trunc_mm * 1e-3,
                args.stone_height_mm * 1e-3, args.cluster_eps_mm * 1e-3,
                args.yaw_step_deg, args.min_edge_fitness, 4.0e-3,
                border_margin_frac=args.seg_border_margin_frac,
                min_fill=args.seg_min_fill,
                floor_margin_frac=args.seg_floor_margin_frac,
                max_stone_fraction=args.max_stone_fraction,
                floor_noise_mult=args.floor_noise_mult,
                seg_ply_dir=os.path.join(args.output_dir, "segmentation_ply_flip"),
                rim_low_mult=args.seg_rim_low_mult,
                rim_grow_px=args.seg_rim_grow_px,
                rim_min_m=args.seg_rim_min_mm * 1e-3,
                seg_clean=args.seg_clean,
                edge_grad_m=args.seg_edge_grad_mm * 1e-3,
                sor_neighbors=args.seg_sor_neighbors,
                sor_std_ratio=args.seg_sor_std,
                radius_min_neighbors=args.seg_radius_min_neighbors,
                radius_mult=args.seg_radius_mult,
                edge_protect_height_m=args.seg_edge_protect_mm * 1e-3,
                island_outward_m=args.seg_island_mm * 1e-3,
                island_core_height_m=args.seg_island_core_mm * 1e-3,
                blob_open_iters=args.seg_blob_open,
            )
        except RuntimeError as e:
            LOG.error("Flip reconstruction failed: %s. Falling back to dome cap.", e)
            args.flip_dir = None

    if args.flip_dir and os.path.isdir(args.flip_dir) and 'pcd_bottom' in locals():
        # Merge top point cloud
        merged_top_pcd = merge_pointclouds(pcds_cam, poses_world, voxel=icp_voxel)

        # Flip bottom and align to top using overlapping sides
        pcd_bottom_aligned, T_align = flip_and_align(
            merged_top_pcd, pcd_bottom, icp_voxel,
        )

        # Combine both point clouds
        combined_pcd = o3d.geometry.PointCloud()
        combined_pts = np.vstack([
            np.asarray(merged_top_pcd.points),
            np.asarray(pcd_bottom_aligned.points),
        ])
        combined_pcd.points = o3d.utility.Vector3dVector(combined_pts)
        if merged_top_pcd.has_normals() and pcd_bottom_aligned.has_normals():
            combined_normals = np.vstack([
                np.asarray(merged_top_pcd.normals),
                np.asarray(pcd_bottom_aligned.normals),
            ])
            combined_pcd.normals = o3d.utility.Vector3dVector(combined_normals)
        else:
            combined_pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=4 * icp_voxel, max_nn=30)
            )
        combined_pcd.orient_normals_towards_camera_location(np.array([0.0, 0.5, 0.0]))

        # Poisson reconstruction on combined point cloud (fully closed)
        LOG.info("Running Poisson reconstruction on merged top+bottom (%d points)...",
                 len(combined_pcd.points))
        mesh_final = poisson_reconstruct(combined_pcd, depth=9, density_quantile=0.02)
        LOG.info("Flip-merge mesh: %d verts, %d tris",
                 len(mesh_final.vertices), len(mesh_final.triangles))

        # Volume from the combined mesh
        volume_mm3 = 0.0
        try:
            vol_m3 = mesh_final.get_volume()
            volume_mm3 = abs(vol_m3) * 1e9
            LOG.info("Volume (flip-merge, Open3D): %.2f mm^3", volume_mm3)
        except Exception:
            verts_arr = np.asarray(mesh_final.vertices)
            tris_arr = np.asarray(mesh_final.triangles)
            if len(tris_arr) > 0:
                v0 = verts_arr[tris_arr[:, 0]]
                v1 = verts_arr[tris_arr[:, 1]]
                v2 = verts_arr[tris_arr[:, 2]]
                signed_vol = np.sum(v0 * np.cross(v1, v2)) / 6.0
                volume_mm3 = abs(signed_vol) * 1e9
            LOG.info("Volume (flip-merge, signed formula): %.2f mm^3", volume_mm3)

    else:
        # --- STANDARD MODE: accurate flat-base watertight solid ----------------
        # Default chain (shape_prior=off): per-loop flat closure of the real
        # (curved) TSDF side surface, which reproduces the true stone shape and
        # volume (the closure the user preferred, ~GT volume). Its MeshFix repair is
        # hard time-bounded so a pathologically fragmented TSDF (hundreds of
        # boundary loops from weak registration) can never hang; when it cannot be
        # made watertight in time we fall back to the height-field extrusion, which
        # is watertight/manifold by construction (but over-estimates volume for
        # rounded stones - logged). The cylindrical shape prior is opt-in only:
        # --shape_prior fallback inserts it before the height-field, and
        # --shape_prior always forces it as the primary reconstruction (rounder /
        # less shape-faithful on good captures, so off by default).
        LOG.info("Building watertight flat-base solid (flat-closure)...")
        wt = em = False
        vol_source = ""
        volume_mm3 = 0.0
        mesh_final = None

        # Tight surface point cloud from the largest TSDF component (the raw merged
        # cloud is smeared by registration error and inflates the footprint).
        tsdf_main = keep_largest_component(mesh_tsdf)
        tsdf_surface_pcd = o3d.geometry.PointCloud()
        tsdf_surface_pcd.points = o3d.utility.Vector3dVector(np.asarray(tsdf_main.vertices))

        # Centre for the cylindrical shape prior. The radius envelope r(phi,y) is
        # only star-convex about a centre well inside the footprint: the turntable
        # axis can sit a fraction of a millimetre off the stone's own centroid,
        # which is enough to make the swept surface self-intersect (and therefore
        # fail is_watertight even though it is closed and manifold). Try the
        # turntable axis first, then the TSDF-surface centroid.
        _pc = np.asarray(tsdf_surface_pcd.points)
        _centroid3d = (np.array([_pc[:, 0].mean(), 0.0, _pc[:, 2].mean()])
                       if len(_pc) else np.zeros(3))
        prior_centers: List[Tuple[str, np.ndarray]] = []
        if turntable_center_xz is not None:
            prior_centers.append(("turntable axis", np.array(
                [turntable_center_xz[0], 0.0, turntable_center_xz[1]], dtype=np.float64)))
        prior_centers.append(("TSDF-surface centroid", _centroid3d))

        def _run_prior():
            """Build the prior, preferring a centre that yields a watertight solid."""
            first = None
            for label, ctr in prior_centers:
                m, vol_m3, cov = build_cylindrical_prior(
                    _pc, ctr, floor_normal_world,
                    floor_d=floor_d_world, n_phi=args.prior_n_phi,
                    cell_y_m=args.prior_cell_y_mm * 1e-3,
                    radius_pct=args.prior_radius_pct,
                    flare_guard=args.prior_flare_guard)
                if m.is_watertight():
                    LOG.info("Shape prior centre: %s", label)
                    return m, vol_m3, cov
                LOG.info("Shape prior centre %s gave a non-watertight envelope; "
                         "trying next centre.", label)
                if first is None:
                    first = (m, vol_m3, cov)
            return first

        

        # Optional surface denoising: remove spike outliers + gentle Taubin pass.
        # Applied only to the TSDF top surface; the closure geometry is built fresh
        # from the smoothed rim, so the quarter-round base is unaffected.
        if args.mesh_smooth_iters > 0:
            mesh_tsdf = smooth_tsdf_surface(
                mesh_tsdf,
                n_taubin=args.mesh_smooth_iters,
                spike_mult=args.mesh_spike_mult,
                spike_ring=args.mesh_spike_ring,
                spike_rounds=args.mesh_spike_rounds,
            )

        # Primary: shape prior if forced, else flat-closure (accurate curved sides).
        if args.shape_prior == "always":
            LOG.info("Shape prior forced as primary reconstruction.")
            try:
                m0, vol_m3, _cov = _run_prior()
                mesh_final, wt, em, vol_source = (
                    m0, m0.is_watertight(), m0.is_edge_manifold(), "shape-prior")
                volume_mm3 = vol_m3 * 1e9
            except Exception as e:
                LOG.error("Shape prior (always) failed: %s", e)
        else:
            try:
                mesh_final, wt, em = make_watertight_flat(
                    mesh_tsdf, floor_normal_world, floor_d_world,
                    args.voxel_mm * 1e-3, fill_hole_m=args.fill_hole_mm * 1e-3,
                    bevel_rings=args.base_bevel_rings,
                    fillet_radius_m=args.base_fillet_radius_mm * 1e-3,
                    bevel_hang_frac=args.base_hang_frac,
                    base_crop_m=args.base_crop_mm * 1e-3)
                closed = (mesh_final is not None
                          and em and len(_boundary_loops(mesh_final)) == 0)
                if wt or closed:
                    vol_source = "flat-closure"
                    if not wt and closed:
                        LOG.info("Flat-closure: closed/edge-manifold but Open3D flags "
                                 "not-watertight (likely self-intersecting skirt). "
                                 "Accepting for export.")
                        wt = True  # closed solid suitable for export
                    # Compute volume via signed-triangle sum (works on closed/manifold
                    # meshes even when Open3D's strict watertight flag is False due to
                    # self-intersecting skirt triangles).  orient_triangles() ensures
                    # consistent winding so positive and negative contributions don't cancel.
                    try:
                        mesh_final.orient_triangles()
                        _vv = np.asarray(mesh_final.vertices)
                        _tt = np.asarray(mesh_final.triangles)
                        _a, _b, _c = _vv[_tt[:, 0]], _vv[_tt[:, 1]], _vv[_tt[:, 2]]
                        _sv = abs(float(
                            np.einsum('ij,ij->i', _a, np.cross(_b, _c)).sum())) / 6.0
                        volume_mm3 = _sv * 1e9
                        LOG.info("Volume (signed-triangle sum): %.2f mm³", volume_mm3)
                    except Exception as _ve:
                        LOG.error("Volume computation failed: %s", _ve)
            except Exception as e:
                LOG.error("Flat-closure failed: %s", e)

        # Fallback 1 (general smooth closure): Poisson-flat solid from TSDF surface.
        if (mesh_final is None or not wt) and vol_source != "flat-closure":
            LOG.warning("Flat-closure not watertight (wt=%s); trying Poisson-flat fallback.", wt)
            try:
                m2, wt2, em2 = poisson_flat_solid(
                    tsdf_surface_pcd,
                    floor_normal_world,
                    floor_d_world,
                    args.voxel_mm * 1e-3,
                    density_quantile=args.poisson_density_quantile,
                )
                if wt2:
                    mesh_final, wt, em, vol_source = (m2, True, em2, "poisson-flat")
                    volume_mm3 = abs(mesh_final.get_volume()) * 1e9
            except Exception as e:
                LOG.error("Poisson-flat fallback failed: %s", e)

        # Fallback 2 (opt-in, robust for hard/sparse captures): cylindrical prior.
        if (mesh_final is None or not wt) and args.shape_prior == "fallback":
            LOG.warning("Flat-closure not watertight (wt=%s); using the cylindrical shape "
                        "prior (robust to sparse/occluded coverage).", wt)
            try:
                m3, vol_m3, _cov = _run_prior()
                if m3.is_watertight():
                    mesh_final, wt, em, vol_source = (
                        m3, True, m3.is_edge_manifold(), "shape-prior")
                    volume_mm3 = vol_m3 * 1e9
            except Exception as e:
                LOG.error("Shape prior fallback failed: %s", e)

        # Fallback 3 (guaranteed watertight, last resort): height-field extrusion.
        if (mesh_final is None or not wt) and vol_source != "flat-closure":
            LOG.warning("No watertight solid yet (wt=%s); falling back to height-field "
                        "extrusion (NOTE: over-estimates volume for rounded stones).", wt)
            try:
                m4, vol_m3 = make_heightfield_solid(
                    tsdf_surface_pcd, floor_normal_world, floor_d_world,
                    cell_m=args.hf_cell_mm * 1e-3, height_pct=args.hf_height_pct)
                mesh_final, wt, em, vol_source = (
                    m4, m4.is_watertight(), m4.is_edge_manifold(), "height-field")
                volume_mm3 = vol_m3 * 1e9
            except Exception as e:
                LOG.error("Height-field fallback failed: %s", e)

        LOG.info("Export mesh: %d verts, %d tris (watertight=%s edge_manifold=%s, via %s)",
                 len(mesh_final.vertices), len(mesh_final.triangles), wt, em, vol_source)
        method_used = {
            "flat-closure": "TSDF flat-base watertight closure (rounded rim)",
            "poisson-flat": "Poisson-flat watertight closure (smooth rounded body + flat base)",
            "shape-prior": "Turntable cylindrical shape prior (star-convex, watertight)",
            "height-field": "Height-field extrusion (flat base, guaranteed-watertight fallback)",
        }.get(vol_source, "TSDF closure")

    LOG.info("Volume: %.2f mm^3 (%.4f cm^3)", volume_mm3, volume_mm3 / 1000)

    # 10. Save outputs
    out = args.output_dir
    mesh_ply = os.path.join(out, "stone_mesh_watertight.ply")
    mesh_obj = os.path.join(out, "stone_mesh_watertight.obj")
    pcd_path = os.path.join(out, "stone_pointcloud.ply")
    preview_path = os.path.join(out, "stone_3d_preview.png")
    seg_path = os.path.join(out, "segmentation_preview.png")
    report_path = os.path.join(out, "reconstruction_report.txt")

    LOG.info("Writing mesh files...")
    # Light Taubin smoothing (volume/topology preserving) rounds the sharp rim
    # where the curved side meets the flat base. If smoothing breaks watertightness
    # we re-repair the SMOOTHED mesh with pymeshfix (keeping the rounded shape)
    # rather than reverting to the sharp closure; only fall back to the pre-smooth
    # mesh if the repair still is not watertight.
    if len(mesh_final.triangles) > 0 and args.rim_smooth_iters > 0:
        pre_wt = mesh_final.is_watertight()
        smoothed = mesh_final.filter_smooth_taubin(number_of_iterations=args.rim_smooth_iters)
        smoothed.compute_vertex_normals()
        if (not pre_wt) or smoothed.is_watertight():
            mesh_final = smoothed
        else:
            repaired = _repair_to_watertight(smoothed)
            if repaired is not smoothed and repaired.is_watertight():
                LOG.info("Rounded rim via Taubin + pymeshfix re-repair (watertight).")
                mesh_final = repaired
            else:
                LOG.warning("Taubin smoothing broke watertightness and re-repair "
                            "failed; keeping unsmoothed watertight mesh.")
                mesh_final.compute_vertex_normals()
    elif len(mesh_final.triangles) > 0:
        mesh_final.compute_vertex_normals()

    # Re-compute volume after any rim smoothing.  Use orient_triangles() first
    # so inconsistent winding from the closure skirt does not cancel the sum.
    # Accept closed+manifold meshes even when Open3D's strict watertight check
    # fails (self-intersecting flag from skirt overlaps).
    _final_closed = (
        len(mesh_final.triangles) > 0
        and mesh_final.is_edge_manifold()
        and len(_boundary_loops(mesh_final)) == 0
    )
    if _final_closed or mesh_final.is_watertight():
        try:
            mesh_final.orient_triangles()
            _vv2 = np.asarray(mesh_final.vertices)
            _tt2 = np.asarray(mesh_final.triangles)
            _a2, _b2, _c2 = _vv2[_tt2[:, 0]], _vv2[_tt2[:, 1]], _vv2[_tt2[:, 2]]
            _sv2 = abs(float(
                np.einsum('ij,ij->i', _a2, np.cross(_b2, _c2)).sum())) / 6.0
            _v2 = _sv2 * 1e9
            if _v2 > 0.1:
                volume_mm3 = _v2
                if args.rim_smooth_iters > 0:
                    LOG.info("Volume after rim rounding: %.2f mm^3 (%.4f cm^3)",
                             volume_mm3, volume_mm3 / 1000)
        except Exception as _ve:
            LOG.warning("Volume re-check failed: %s", _ve)
    try:
        o3d.io.write_triangle_mesh(mesh_ply, mesh_final, write_ascii=False)
        LOG.info("Wrote PLY: %s", mesh_ply)
    except Exception as e:
        LOG.error("Failed to write PLY: %s", e)

    try:
        o3d.io.write_triangle_mesh(mesh_obj, mesh_final, write_ascii=True)
        LOG.info("Wrote OBJ: %s", mesh_obj)
    except Exception as e:
        LOG.error("Failed to write OBJ: %s", e)

    LOG.info("Point cloud already written as %s stitch (%d pts).",
             args.stitch_mode, len(stitched_pcd.points))

    # Previews
    LOG.info("Writing segmentation preview...")
    write_segmentation_preview(frames, floors, seg_path)
    LOG.info("Writing 3D preview...")
    try:
        render_preview(mesh_final, preview_path, up=floor_normal_world)
    except Exception as e:
        LOG.warning("Preview render failed: %s", e)

    # Optional GT comparison (synthetic evaluation only).
    gt_report = ""
    if args.gt_pointcloud:
        LOG.info("Comparing to GT point cloud: %s", args.gt_pointcloud)
        gt_report = compare_to_gt(mesh_final, args.gt_pointcloud, volume_mm3,
                                  gt_volume_mm3=args.gt_volume_mm3)
        for line in gt_report.splitlines():
            LOG.info("%s", line)

    # Report
    elapsed = time.time() - t0
    write_report(
        report_path, K, len(frames), mesh_final, volume_mm3,
        elapsed, pair_results, method_used, gt_report=gt_report,
        registration_notes=registration_notes,
    )

    LOG.info("Done in %.1fs. Volume = %.2f mm^3", elapsed, volume_mm3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
