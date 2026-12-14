"""Finalize-time motion-aware point cap per keyframe: never thin moving areas.

Each keyframe's still rows are thinned to ``still_per_frame`` (prep's
--target-points-per-frame) by priority voxel dedup, as the per-frame cap always
did, while its moving rows are all kept (or capped separately by
``moving_per_frame``; 0 = no cap). Keyframes with motion therefore exceed the
cap, and the trainer's --target-count keeps every keyframe's rows in
proportion, so those frames also get a larger share of the training budget.

Measured on another capture (2026-10-19): with training per frame held fixed, the
dancer's render sharpness rose with splats per frame (1.8k -> 0.62,
5.3k -> 0.70, 16k -> 0.81, the single-frame ceiling).

A row moves when the median speed of its neighbourhood (itself plus ``knn``
nearest rows of the same keyframe, tracked rows only) is at least
``min_speed_spacings`` point spacings per video frame. The neighbourhood median
keeps one bad track from flipping a row's class, and lets untracked rows on a
moving part (often blurred limbs) count as moving. The spacing is the one the
keyframe would have at ``spacing_points`` rows (default 70k, the usual
per-frame cap), independent of the still cap, so changing the cap never moves
the speed threshold. Tracking noise there measured p99 0.04 (example capture,
60 fps) to ~0.15 (another capture calm keyframes, 30 fps) spacings per frame.

Static rows (``is_static``) are left untouched.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from typing import Callable, Dict, Tuple
import warnings

import numpy as np
from scipy.spatial import cKDTree

# thin_fn(positions, colors, priorities, target) -> local indices to keep
ThinFn = Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray]


@dataclass
class MotionBudgetParams:
    moving_per_frame: int = 0           # 0 = keep every moving row
    still_per_frame: int = 70000        # 0 = keep every still row
    min_speed_spacings: float = 0.2
    knn: int = 16
    seed: int = 0
    # Density at which the spacing in min_speed_spacings is measured. Fixed, not
    # the still cap, so lowering the cap does not raise the speed threshold.
    spacing_points: int = 70000


def keyframe_spacing(positions: np.ndarray, n_points: int) -> float:
    """Point spacing the keyframe would have if thinned evenly to n_points rows.

    Median nearest-neighbour distance of all rows, scaled by sqrt(rows / n_points):
    the clouds are surfaces, so spacing grows with the square root of thinning.
    (A random subsample would not do: it leaves clumps whose median gap stays
    at the original spacing.)
    """
    n = len(positions)
    if n < 2:
        return 0.0
    _w = max(1, min(16, os.cpu_count() or 1)) if os.environ.get("O4D_FAST_BUDGET", "1") != "0" else 1
    d = cKDTree(positions).query(positions, k=2, workers=_w)[0][:, 1]
    return float(np.median(d)) * float(np.sqrt(max(1.0, n / max(int(n_points), 1))))


def neighbourhood_speed(
    positions: np.ndarray, speed: np.ndarray, has_velocity: np.ndarray, knn: int,
) -> np.ndarray:
    """Median speed of each row's neighbourhood (self + knn), over tracked rows only.

    Rows whose whole neighbourhood is untracked get 0.
    """
    n = len(positions)
    if n == 0:
        return np.zeros(0, np.float64)
    k = int(min(knn + 1, n))
    _w = max(1, min(16, os.cpu_count() or 1)) if os.environ.get("O4D_FAST_BUDGET", "1") != "0" else 1
    nn = cKDTree(positions).query(positions, k=k, workers=_w)[1].reshape(n, k)
    if np.asarray(has_velocity, bool).all():
        return np.median(np.asarray(speed, np.float64)[nn], axis=1)
    s = np.where(has_velocity, speed, np.nan)[nn]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN neighbourhoods
        med = np.nanmedian(s, axis=1)
    return np.nan_to_num(med, nan=0.0)


def motion_budget_select(
    *,
    positions: np.ndarray,
    colors: np.ndarray,
    priorities: np.ndarray,
    speed_per_frame: np.ndarray,
    has_velocity: np.ndarray,
    source_frames: np.ndarray,
    is_static: np.ndarray,
    params: MotionBudgetParams,
    thin_fn: ThinFn,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Return sorted indices of the rows to keep, and per-keyframe stats."""
    positions = np.asarray(positions, np.float64)
    source_frames = np.asarray(source_frames).reshape(-1)
    is_static = np.asarray(is_static, bool).reshape(-1)
    has_velocity = np.asarray(has_velocity, bool).reshape(-1)
    speed_per_frame = np.asarray(speed_per_frame, np.float64).reshape(-1)
    rng = np.random.default_rng(int(params.seed))

    keep = [np.nonzero(is_static)[0]]
    per_kf = []
    dyn = ~is_static
    _fast_mb = os.environ.get("O4D_FAST_BUDGET", "1") != "0"
    _mb_workers = max(1, min(16, os.cpu_count() or 1)) if _fast_mb else 1
    kfs = np.unique(source_frames[dyn])

    if _fast_mb:
        # Build one cKDTree per keyframe with multi-threaded queries, fast np.median
        # when all rows are tracked, and parallel voxel thinning with sequential RNG tie-breaks.
        def _prep_kf(kf):
            rows = np.nonzero(dyn & (source_frames == kf))[0]
            pos = positions[rows]
            n = len(pos)
            n_pts = int(params.spacing_points) or n
            if n == 0:
                spacing = 0.0
                med = np.zeros(0, np.float64)
            elif n == 1:
                spacing = 0.0
                med = np.where(has_velocity[rows], speed_per_frame[rows], 0.0)
            else:
                k_nn = int(min(params.knn + 1, n))
                k_q = max(2, k_nn)
                dists, nn_idx = cKDTree(pos).query(pos, k=k_q, workers=_mb_workers)
                spacing = float(np.median(dists[:, 1])) * float(np.sqrt(max(1.0, n / max(int(n_pts), 1))))
                nn = nn_idx[:, :k_nn].reshape(n, k_nn)
                hv = has_velocity[rows]
                sp = speed_per_frame[rows]
                if hv.all():
                    med = np.median(sp[nn], axis=1)
                else:
                    s = np.where(hv, sp, np.nan)[nn]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        med = np.nanmedian(s, axis=1)
                    med = np.nan_to_num(med, nan=0.0)
            moving = med >= float(params.min_speed_spacings) * spacing if spacing > 0 else np.zeros(n, bool)
            return int(kf), rows, spacing, moving

        kf_prepped = [_prep_kf(kf) for kf in kfs]
        thin_jobs = []
        for idx_k, (kf, rows, spacing, moving) in enumerate(kf_prepped):
            for slot, (mask, quota) in enumerate(((moving, int(params.moving_per_frame)), (~moving, int(params.still_per_frame)))):
                cls = rows[mask]
                if len(cls) > 0 and quota > 0 and len(cls) > quota:
                    thin_jobs.append((idx_k, slot, cls, quota))

        thin_results: Dict[Tuple[int, int], np.ndarray] = {}
        if thin_jobs:
            def _do_thin(job):
                idx_k, slot, cls, quota = job
                sel = cls[np.asarray(thin_fn(positions[cls], colors[cls], priorities[cls], quota), np.int64)]
                return (idx_k, slot), sel

            n_tw = min(_mb_workers, len(thin_jobs))
            if n_tw > 1:
                with ThreadPoolExecutor(max_workers=n_tw) as ex:
                    for k_slot, sel in ex.map(_do_thin, thin_jobs):
                        thin_results[k_slot] = sel
            else:
                for job in thin_jobs:
                    k_slot, sel = _do_thin(job)
                    thin_results[k_slot] = sel

        pri_arr = np.asarray(priorities)
        for idx_k, (kf, rows, spacing, moving) in enumerate(kf_prepped):
            kept_kf = []
            for slot, (mask, quota) in enumerate(((moving, int(params.moving_per_frame)), (~moving, int(params.still_per_frame)))):
                cls = rows[mask]
                if len(cls) == 0:
                    continue
                if quota <= 0 or len(cls) <= quota:
                    kept_kf.append(cls)
                    continue
                sel = thin_results[(idx_k, slot)]
                if len(sel) > quota:
                    order = np.lexsort((rng.random(len(sel)), -pri_arr[sel]))
                    sel = sel[order[:quota]]
                kept_kf.append(sel)
            kept_kf = np.concatenate(kept_kf) if kept_kf else np.zeros(0, np.int64)
            keep.append(kept_kf)
            n_mov_kept = int(np.isin(kept_kf, rows[moving]).sum())
            per_kf.append({
                "keyframe": int(kf), "rows_in": int(len(rows)), "moving_in": int(moving.sum()),
                "moving_kept": n_mov_kept, "still_kept": int(len(kept_kf) - n_mov_kept),
                "spacing": spacing,
            })
    else:
        for kf in kfs:
            rows = np.nonzero(dyn & (source_frames == kf))[0]
            pos = positions[rows]
            spacing = keyframe_spacing(pos, int(params.spacing_points) or len(rows))
            med = neighbourhood_speed(pos, speed_per_frame[rows], has_velocity[rows], params.knn)
            moving = med >= float(params.min_speed_spacings) * spacing if spacing > 0 else np.zeros(len(rows), bool)
            kept_kf = []
            for mask, quota in ((moving, int(params.moving_per_frame)), (~moving, int(params.still_per_frame))):
                cls = rows[mask]
                if len(cls) == 0:
                    continue
                if quota <= 0 or len(cls) <= quota:                # 0 = no cap
                    kept_kf.append(cls)
                    continue
                sel = cls[np.asarray(thin_fn(positions[cls], colors[cls], priorities[cls], quota), np.int64)]
                if len(sel) > quota:
                    # Voxel thinning stops at its max voxel (e.g. near-planar clouds);
                    # enforce the quota, keeping higher-priority rows first.
                    order = np.lexsort((rng.random(len(sel)), -np.asarray(priorities)[sel]))
                    sel = sel[order[:quota]]
                kept_kf.append(sel)
            kept_kf = np.concatenate(kept_kf) if kept_kf else np.zeros(0, np.int64)
            keep.append(kept_kf)
            n_mov_kept = int(np.isin(kept_kf, rows[moving]).sum())
            per_kf.append({
                "keyframe": int(kf), "rows_in": int(len(rows)), "moving_in": int(moving.sum()),
                "moving_kept": n_mov_kept, "still_kept": int(len(kept_kf) - n_mov_kept),
                "spacing": spacing,
            })
    keep_idx = np.sort(np.concatenate(keep).astype(np.int64))
    kept = np.array([p["moving_kept"] + p["still_kept"] for p in per_kf]) if per_kf else np.zeros(1)
    stats = {
        "rows_in": int(len(positions)), "rows_out": int(len(keep_idx)),
        "static_rows": int(is_static.sum()), "keyframes": len(per_kf),
        "kept_per_keyframe_min_p50_max": [int(kept.min()), int(np.median(kept)), int(kept.max())],
        "per_keyframe": per_kf,
    }
    return keep_idx, stats
