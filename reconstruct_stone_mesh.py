#!/usr/bin/env python3
"""Reconstruct a watertight 3D mesh of a stone from sparse depth maps.

Self-contained script that takes metric depth .npy files captured at unknown
rotation angles on a turntable setup, segments the stone from the flat surface,
registers views, and produces a watertight mesh with volume measurement.

Pipeline:
  1. Load .npy depth files + camera intrinsics.
  2. Per-frame: RANSAC floor plane detection in camera coordinates.
  3. Per-frame: Auto-segment stone as the largest above-floor cluster (DBSCAN).
  4. Per-frame: Build floor-up transform (floor -> Y=0, normal -> +Y).
     This reduces 6-DOF pose to 1-DOF yaw per frame.
  5. Pairwise yaw sweep + multi-stage point-to-plane ICP (yaw-snapped).
  6. All-pairs pose-graph optimization with iterative refinement.
  7. TSDF volumetric fusion with auto-derived stone masks.
  8. Watertight closure: dome cap for visual mesh, flat cap for volume.
  9. Volume computation (mm^3), preview renders, and report.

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

LOG = logging.getLogger("stone_mesh")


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


def load_frames(depth_dir: str, expected_size: Tuple[int, int]) -> List[Frame]:
    files = list_depth_files(depth_dir)
    LOG.info("Found %d .npy depth files in %s", len(files), depth_dir)
    frames: List[Frame] = []
    H, W = expected_size
    for i, path in enumerate(files, start=1):
        depth = np.load(path).astype(np.float32)
        if depth.shape != (H, W):
            raise ValueError(f"Depth {path} shape {depth.shape} != expected {(H, W)}")
        color = np.full((H, W, 3), 180, dtype=np.uint8)
        mask = np.zeros((H, W), dtype=bool)
        frames.append(Frame(index=i, depth=depth, mask=mask, color=color))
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


def auto_segment_stone(
    depth: np.ndarray,
    K: Intrinsics,
    stone_height_thresh_m: float = 1.0e-3,
    cluster_eps_m: float = 2.0e-3,
    cluster_min_points: int = 30,
    floor_inlier_min_ratio: float = 0.4,
    max_stone_fraction: float = 0.4,
) -> Tuple[np.ndarray, FloorFit]:
    """Segment stone from flat surface using RANSAC floor + DBSCAN clustering.

    Returns (stone_pixel_mask [H,W bool], FloorFit).
    """
    H, W = depth.shape

    # Subsample for fast floor fitting
    pts_sub, _ = backproject(depth, K, stride=2)

    # Try progressively relaxed thresholds
    floor: Optional[FloorFit] = None
    for thresh in (3e-4, 6e-4, 1e-3):
        fit, _ = fit_floor_plane(pts_sub, distance_threshold=thresh)
        if fit.inlier_ratio >= floor_inlier_min_ratio:
            floor = fit
            break
    if floor is None:
        LOG.warning("Floor RANSAC inlier ratio low (%.2f); accepting anyway.", fit.inlier_ratio)
        floor = fit

    # Back-project all pixels and find those above the floor
    pts_full, idx_full = backproject(depth, K, stride=1)
    above = pts_full @ floor.normal + floor.d
    cand = above >= stone_height_thresh_m

    if cand.sum() < cluster_min_points:
        LOG.warning("No stone candidates above %.2f mm threshold", stone_height_thresh_m * 1000)
        return np.zeros((H, W), dtype=bool), floor

    # DBSCAN to find the largest connected cluster (= stone)
    cand_pts = pts_full[cand]
    cand_idx = idx_full[cand]
    pcd_cand = make_pcd(cand_pts)
    labels = np.asarray(
        pcd_cand.cluster_dbscan(eps=cluster_eps_m, min_points=cluster_min_points,
                                print_progress=False)
    )

    if labels.size == 0 or labels.max() < 0:
        LOG.warning("DBSCAN found no clusters")
        return np.zeros((H, W), dtype=bool), floor

    # Largest cluster = stone
    n_clusters = int(labels.max() + 1)
    sizes = [int((labels == k).sum()) for k in range(n_clusters)]
    largest = int(np.argmax(sizes))
    sel = labels == largest
    stone_idx = cand_idx[sel]

    stone_fraction = stone_idx.size / float(H * W)
    if stone_fraction > max_stone_fraction:
        LOG.warning("Stone cluster covers %.1f%% of image; treating as failure",
                    100 * stone_fraction)
        return np.zeros((H, W), dtype=bool), floor

    mask = np.zeros(H * W, dtype=bool)
    mask[stone_idx] = True
    mask = mask.reshape(H, W)
    LOG.info("Segmented: %d stone pixels (%.2f%%), %d clusters",
             int(mask.sum()), 100 * stone_fraction, n_clusters)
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
            f.write(f"  Pairs: {len(pair_results)}\n")
            f.write(f"  Fitness: min={min(fits):.3f} median={np.median(fits):.3f} max={max(fits):.3f}\n")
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
    LOG.info("Wrote report: %s", out_path)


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
) -> Tuple[o3d.geometry.TriangleMesh, o3d.geometry.PointCloud, List[np.ndarray]]:
    """Run segmentation + registration + TSDF fusion for one orientation.

    Returns (tsdf_mesh, merged_pointcloud, world_poses).
    """
    frames = load_frames(depth_dir, expected_size=(height, width))
    LOG.info("[half] Loaded %d depth frames from %s", len(frames), depth_dir)

    floors: List[FloorFit] = []
    for f in frames:
        mask, floor = auto_segment_stone(
            f.depth, K,
            stone_height_thresh_m=stone_height_thresh_m,
            cluster_eps_m=cluster_eps_m,
        )
        f.mask = mask
        floors.append(floor)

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
                   help="Path to intrinsics.txt file.")
    p.add_argument("--sequence", default="stone_01",
                   help="Sequence key in intrinsics file.")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--voxel_mm", type=float, default=0.5,
                   help="TSDF voxel size (mm).")
    p.add_argument("--sdf_trunc_mm", type=float, default=3.0,
                   help="TSDF SDF truncation distance (mm).")
    p.add_argument("--icp_voxel_mm", type=float, default=0.6,
                   help="Voxel size for ICP downsampling (mm).")
    p.add_argument("--stone_height_mm", type=float, default=1.0,
                   help="Min height above floor for stone classification (mm).")
    p.add_argument("--cluster_eps_mm", type=float, default=2.0,
                   help="DBSCAN epsilon for stone clustering (mm).")
    p.add_argument("--yaw_step_deg", type=float, default=3.0,
                   help="Yaw sweep step size (degrees).")
    p.add_argument("--min_edge_fitness", type=float, default=0.40,
                   help="Minimum ICP fitness to keep pose-graph edge.")
    p.add_argument("--output_dir", default="reconstruction_output_mesh",
                   help="Output directory for results.")
    p.add_argument("--flip_dir", default=None,
                   help="Optional directory with flipped (upside-down) .npy depth files. "
                        "When provided, both orientations are reconstructed and merged "
                        "for full 360-degree coverage (no dome cap needed).")
    p.add_argument("--cap_depth_ratio", type=float, default=0.15,
                   help="Dome cap depth as fraction of stone height (0=flat, 0.15=default dome).")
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

    # 1. Load intrinsics and depth frames
    K = load_intrinsics(args.intrinsics, args.sequence, args.width, args.height)
    LOG.info("Intrinsics: fx=%.2f fy=%.2f cx=%.2f cy=%.2f", K.fx, K.fy, K.cx, K.cy)

    frames = load_frames(args.depth_dir, expected_size=(args.height, args.width))
    LOG.info("Loaded %d depth frames", len(frames))

    # 2-3. Auto-segment stone in each frame
    floors: List[FloorFit] = []
    for f in frames:
        mask, floor = auto_segment_stone(
            f.depth, K,
            stone_height_thresh_m=args.stone_height_mm * 1e-3,
            cluster_eps_m=args.cluster_eps_mm * 1e-3,
        )
        f.mask = mask
        floors.append(floor)

    # Drop frames with empty masks
    valid = [(f, fl) for f, fl in zip(frames, floors) if f.mask.any()]
    if len(valid) < 2:
        LOG.error("Fewer than 2 frames with valid stone segmentation.")
        return 1
    if len(valid) < len(frames):
        LOG.warning("Dropped %d/%d frames with empty masks", len(frames) - len(valid), len(frames))
    frames = [v[0] for v in valid]
    floors = [v[1] for v in valid]

    # 4. Build per-frame floor-up point clouds
    icp_voxel = args.icp_voxel_mm * 1e-3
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

    # 5-6. Pose-graph registration
    max_corr = 4.0e-3
    refined_world_from_floor_up, pair_results = run_pose_graph(
        pcds_floor_up, voxel=icp_voxel,
        yaw_step_deg=args.yaw_step_deg,
        min_edge_fitness=args.min_edge_fitness,
        max_corr_dist=max_corr,
    )

    # Final world-from-camera poses
    poses_world = [Tw @ Tf for Tw, Tf in zip(refined_world_from_floor_up, floor_up_transforms)]

    # 7. TSDF fusion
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
                args.flip_dir, K, args.width, args.height,
                icp_voxel, args.voxel_mm * 1e-3, args.sdf_trunc_mm * 1e-3,
                args.stone_height_mm * 1e-3, args.cluster_eps_mm * 1e-3,
                args.yaw_step_deg, args.min_edge_fitness, 4.0e-3,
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
        # --- STANDARD MODE: dome cap for visual, flat cap for volume ---
        # Volume: compute from flat cap (proven accurate)
        LOG.info("Computing volume from flat-cap closure...")
        mesh_flat = make_watertight(mesh_tsdf, floor_normal_world, floor_d_world,
                                    args.voxel_mm * 1e-3, cap_depth_ratio=0.0)
        volume_mm3 = 0.0
        try:
            vol_m3 = mesh_flat.get_volume()
            volume_mm3 = abs(vol_m3) * 1e9
            LOG.info("Volume (Open3D strict, flat cap): %.2f mm^3", volume_mm3)
        except Exception:
            verts_arr = np.asarray(mesh_flat.vertices)
            tris_arr = np.asarray(mesh_flat.triangles)
            if len(tris_arr) > 0:
                v0 = verts_arr[tris_arr[:, 0]]
                v1 = verts_arr[tris_arr[:, 1]]
                v2 = verts_arr[tris_arr[:, 2]]
                signed_vol = np.sum(v0 * np.cross(v1, v2)) / 6.0
                volume_mm3 = abs(signed_vol) * 1e9
                LOG.info("Volume (signed formula, flat cap): %.2f mm^3", volume_mm3)

        # Visual mesh: dome cap for realistic bottom appearance
        if args.cap_depth_ratio > 0:
            LOG.info("Generating dome-cap mesh for visual export (depth_ratio=%.2f)...",
                     args.cap_depth_ratio)
            mesh_capped = make_watertight(mesh_tsdf, floor_normal_world, floor_d_world,
                                          args.voxel_mm * 1e-3, cap_depth_ratio=args.cap_depth_ratio)
        else:
            mesh_capped = mesh_flat
        LOG.info("Export mesh: %d verts, %d tris",
                 len(mesh_capped.vertices), len(mesh_capped.triangles))

        mesh_final = mesh_capped
        method_used = "TSDF + dome cap (visual) / flat cap (volume)"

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
    # Smooth the mesh for better visual quality
    if len(mesh_final.triangles) > 0:
        mesh_final = mesh_final.filter_smooth_laplacian(number_of_iterations=3)
        mesh_final.compute_vertex_normals()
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

    LOG.info("Merging point clouds...")
    merged_pcd = merge_pointclouds(pcds_cam, poses_world, voxel=icp_voxel)
    o3d.io.write_point_cloud(pcd_path, merged_pcd, write_ascii=False)
    LOG.info("Wrote point cloud: %s", pcd_path)

    # Previews
    LOG.info("Writing segmentation preview...")
    write_segmentation_preview(frames, floors, seg_path)
    LOG.info("Writing 3D preview...")
    try:
        render_preview(mesh_final, preview_path, up=floor_normal_world)
    except Exception as e:
        LOG.warning("Preview render failed: %s", e)

    # Report
    elapsed = time.time() - t0
    write_report(
        report_path, K, len(frames), mesh_final, volume_mm3,
        elapsed, pair_results, method_used,
    )

    LOG.info("Done in %.1fs. Volume = %.2f mm^3", elapsed, volume_mm3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
