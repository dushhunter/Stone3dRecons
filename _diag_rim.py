"""Diagnostic: does the recovered rim survive the outlier prune?"""
import importlib.util
import logging
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("recon", "3dcons.py")
recon = importlib.util.module_from_spec(spec)
sys.modules["recon"] = recon
spec.loader.exec_module(recon)
logging.basicConfig(level=logging.INFO, format="   %(message)s")

K = recon.Intrinsics(1024, 576, 3890.40, 3890.40, 512.0, 288.0)

for stem in ("0005", "0075"):
    depth = np.load(f"test_24_stone_01/npy/{stem}.npy").astype(np.float32)
    H, W = depth.shape
    print(f"\n=== {stem} ===")

    variants = {}
    for label, kw in (("no rim, no prune", dict(rim_grow_px=0, seg_clean=False)),
                      ("rim, no prune", dict(seg_clean=False)),
                      ("no rim, prune", dict(rim_grow_px=0)),
                      ("rim + prune", dict())):
        mask, floor = recon.auto_segment_stone(depth, K, **kw)
        ys, xs = np.where(mask)
        zs = depth[ys, xs].astype(np.float64)
        ok = np.isfinite(zs) & (zs > 0)
        ys, xs, zs = ys[ok], xs[ok], zs[ok]
        pts = np.stack([(xs - K.cx) * zs / K.fx, (ys - K.cy) * zs / K.fy, zs], 1)
        h = (pts @ floor.normal + floor.d) * 1e3
        variants[label] = (int(mask.sum()), h.min(), h.max())

    for label, (n, lo, hi) in variants.items():
        print(f"  {label:18s}: {n:6d} px   height {lo:5.2f} .. {hi:5.2f} mm")
