#!/usr/bin/env python3
"""Backend adapters for RoMa v1 and RoMa v2, plus an optional MEMFOF temporal backend.

The adapter exposes one API to the point generator:
  * sampled cross-view correspondences
  * dense temporal matching
  * arbitrary forward/backward dense-warp queries

RoMa v1 uses the ``romatch`` package. RoMa v2 uses ``romav2``. MEMFOF (``memfof``)
only serves the temporal tracks (``--temporal-backend memfof``).
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any, Optional, Protocol

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class DenseMatch:
    backend: str
    payload: Any
    h_a: int
    w_a: int
    h_b: int
    w_b: int


class RomaBackend(Protocol):
    name: str
    supports_reverse: bool

    def match_points(
        self,
        path_a: Path,
        path_b: Path,
        image_a: np.ndarray,
        image_b: np.ndarray,
        *,
        num: int,
        mask_a: Optional[np.ndarray] = None,
        mask_b: Optional[np.ndarray] = None,
        mask_min_fg_alpha: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    def build_dense(
        self,
        path_a: Path,
        path_b: Path,
        image_a: np.ndarray,
        image_b: np.ndarray,
        *,
        mask_a: Optional[np.ndarray] = None,
        mask_b: Optional[np.ndarray] = None,
        mask_min_fg_alpha: float = 0.5,
    ) -> DenseMatch: ...

    def sample_at_uvs(
        self,
        dense: DenseMatch,
        uvs: np.ndarray,
        *,
        reverse: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def sample_points_from_dense(
        self, dense: DenseMatch, *, num: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


def _mask_values(mask: np.ndarray, uvs: np.ndarray) -> np.ndarray:
    if len(uvs) == 0:
        return np.zeros((0,), dtype=np.float32)
    h, w = mask.shape[:2]
    map_x = np.clip(uvs[:, 0], 0.0, w - 1.0).astype(np.float32).reshape(-1, 1)
    map_y = np.clip(uvs[:, 1], 0.0, h - 1.0).astype(np.float32).reshape(-1, 1)
    vals = cv2.remap(
        mask.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return vals.reshape(-1).astype(np.float32)


def _filter_points_by_masks(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    cert: np.ndarray,
    mask_a: Optional[np.ndarray],
    mask_b: Optional[np.ndarray],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep = np.ones((len(pts_a),), dtype=bool)
    if mask_a is not None:
        keep &= _mask_values(mask_a, pts_a) >= float(threshold)
    if mask_b is not None:
        keep &= _mask_values(mask_b, pts_b) >= float(threshold)
    return pts_a[keep], pts_b[keep], cert[keep]


def _strip_batch(t: torch.Tensor, target_ndim: int) -> torch.Tensor:
    while t.dim() > target_ndim and t.shape[0] == 1:
        t = t.squeeze(0)
    return t


def _v1_warp_channels_last(warp: torch.Tensor) -> torch.Tensor:
    w = _strip_batch(warp, 3)
    if w.dim() != 3:
        raise RuntimeError(f"Unexpected RoMa v1 warp rank: {tuple(warp.shape)}")
    axes = [i for i, size in enumerate(w.shape) if size == 4]
    if not axes:
        raise RuntimeError(f"RoMa v1 warp has no size-4 channel axis: {tuple(w.shape)}")
    axis = axes[0]
    if axis == 2:
        return w.contiguous()
    if axis == 0:
        return w.permute(1, 2, 0).contiguous()
    return w.permute(0, 2, 1).contiguous()


def _v1_certainty_2d(certainty: torch.Tensor) -> torch.Tensor:
    c = _strip_batch(certainty, 2)
    while c.dim() > 2:
        singleton = next((i for i, size in enumerate(c.shape) if size == 1), None)
        if singleton is None:
            break
        c = c.squeeze(singleton)
    if c.dim() != 2:
        raise RuntimeError(f"Unexpected RoMa v1 certainty rank: {tuple(certainty.shape)}")
    return c.contiguous()


def _v1_apply_masks(
    certainty: torch.Tensor,
    mask_a: Optional[np.ndarray],
    mask_b: Optional[np.ndarray],
    threshold: float,
) -> torch.Tensor:
    c = _v1_certainty_2d(certainty)
    h, width2 = c.shape
    if width2 % 2:
        raise RuntimeError(f"RoMa v1 certainty width must be even, got {width2}")
    w = width2 // 2
    floor = 1e-4

    def factor(mask: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(resized).to(device=c.device, dtype=c.dtype)
        return torch.where(t >= threshold, t, torch.full_like(t, floor))

    left = c[:, :w]
    right = c[:, w:]
    if mask_a is not None:
        left = left * factor(mask_a)
    if mask_b is not None:
        right = right * factor(mask_b)
    weighted = torch.cat([left, right], dim=1)
    if certainty.dim() == 3 and certainty.shape[0] == 1:
        weighted = weighted.unsqueeze(0)
    return weighted


class RoMaV1Backend:
    def __init__(
        self,
        *,
        device: str,
        model: str = "outdoor",
        symmetric: bool = True,
        upsample_preds: bool = True,
        sample_mode: str = "threshold",
    ) -> None:
        import romatch

        factories = {
            "indoor": romatch.roma_indoor,
            "outdoor": romatch.roma_outdoor,
        }
        if hasattr(romatch, "tiny_roma_v1_outdoor"):
            factories["tiny-outdoor"] = romatch.tiny_roma_v1_outdoor
        if model not in factories:
            raise ValueError(
                f"Unsupported RoMa v1 model {model!r}; choose one of {sorted(factories)}"
            )
        self.device = device
        self.model_kind = model
        self._model = factories[model](device=device)
        if hasattr(self._model, "symmetric"):
            self._model.symmetric = bool(symmetric)
        if hasattr(self._model, "upsample_preds"):
            self._model.upsample_preds = bool(upsample_preds)
        if hasattr(self._model, "sample_mode"):
            self._model.sample_mode = sample_mode
        self.name = f"roma-v1-{model}"
        self.supports_reverse = bool(getattr(self._model, "symmetric", symmetric))

    def build_dense(
        self,
        path_a: Path,
        path_b: Path,
        image_a: np.ndarray,
        image_b: np.ndarray,
        *,
        mask_a: Optional[np.ndarray] = None,
        mask_b: Optional[np.ndarray] = None,
        mask_min_fg_alpha: float = 0.5,
    ) -> DenseMatch:
        with torch.inference_mode():
            warp, certainty = self._model.match(
                str(path_a), str(path_b), device=self.device
            )
            if mask_a is not None or mask_b is not None:
                certainty = _v1_apply_masks(
                    certainty, mask_a, mask_b, float(mask_min_fg_alpha)
                )
        return DenseMatch(
            backend=self.name,
            payload=(warp, certainty),
            h_a=int(image_a.shape[0]),
            w_a=int(image_a.shape[1]),
            h_b=int(image_b.shape[0]),
            w_b=int(image_b.shape[1]),
        )

    def match_points(
        self,
        path_a: Path,
        path_b: Path,
        image_a: np.ndarray,
        image_b: np.ndarray,
        *,
        num: int,
        mask_a: Optional[np.ndarray] = None,
        mask_b: Optional[np.ndarray] = None,
        mask_min_fg_alpha: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dense = self.build_dense(
            path_a,
            path_b,
            image_a,
            image_b,
            mask_a=mask_a,
            mask_b=mask_b,
            mask_min_fg_alpha=mask_min_fg_alpha,
        )
        return self.sample_points_from_dense(dense, num=num)

    def sample_points_from_dense(
        self, dense: DenseMatch, *, num: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        warp, certainty = dense.payload
        with torch.inference_mode():
            matches, cert = self._model.sample(warp, certainty, num=num)
            pts_a, pts_b = self._model.to_pixel_coordinates(
                matches, dense.h_a, dense.w_a, dense.h_b, dense.w_b
            )
        return (
            pts_a.detach().cpu().numpy().astype(np.float32),
            pts_b.detach().cpu().numpy().astype(np.float32),
            cert.detach().cpu().numpy().reshape(-1).astype(np.float32),
        )

    def sample_at_uvs(
        self,
        dense: DenseMatch,
        uvs: np.ndarray,
        *,
        reverse: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(uvs) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0,), np.float32)
        if reverse and not self.supports_reverse:
            raise RuntimeError("RoMa v1 reverse sampling requires symmetric=True")

        warp, certainty = dense.payload
        w_cl = _v1_warp_channels_last(warp).float()
        c_2d = _v1_certainty_2d(certainty).float()
        h_w, width2, _ = w_cl.shape
        if width2 % 2:
            raise RuntimeError(f"RoMa v1 dense warp width must be even, got {width2}")
        w_w = width2 // 2

        if reverse:
            field = w_cl[:, w_w:, :2]
            cert_map = c_2d[:, w_w:]
            h_src, w_src = dense.h_b, dense.w_b
            h_dst, w_dst = dense.h_a, dense.w_a
        else:
            field = w_cl[:, :w_w, -2:]
            cert_map = c_2d[:, :w_w]
            h_src, w_src = dense.h_a, dense.w_a
            h_dst, w_dst = dense.h_b, dense.w_b

        field = field.permute(2, 0, 1).unsqueeze(0).contiguous().to(self.device)
        cert_map = cert_map.unsqueeze(0).unsqueeze(0).contiguous().to(self.device)
        uv_t = torch.from_numpy(np.asarray(uvs, np.float32)).to(self.device)
        grid = torch.stack(
            [uv_t[:, 0] * (2.0 / w_src) - 1.0, uv_t[:, 1] * (2.0 / h_src) - 1.0],
            dim=-1,
        ).view(1, len(uv_t), 1, 2)
        sampled = F.grid_sample(
            field, grid, mode="bilinear", padding_mode="border", align_corners=False
        )[0, :, :, 0].T
        sampled_cert = F.grid_sample(
            cert_map, grid, mode="bilinear", padding_mode="border", align_corners=False
        ).reshape(-1)
        out = torch.stack(
            [
                sampled[:, 0] * (w_dst / 2.0) + (w_dst / 2.0),
                sampled[:, 1] * (h_dst / 2.0) + (h_dst / 2.0),
            ],
            dim=-1,
        )
        return (
            out.detach().cpu().numpy().astype(np.float32),
            sampled_cert.detach().cpu().numpy().astype(np.float32),
        )


class RoMaV2Backend:
    def __init__(
        self,
        *,
        device: str,
        setting: str = "precise",
        mask_oversample: float = 2.0,
        spatial_grid: int = 0,
        spatial_fraction: float = 0.5,
    ) -> None:
        try:
            from romav2 import RoMaV2
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "RoMa v2 requires the `romav2` package. Install it separately "
                "and review the DINOv3 license before use."
            ) from exc

        torch.set_float32_matmul_precision("highest")
        self.device = device
        self._model = RoMaV2()
        if hasattr(self._model, "to"):
            self._model = self._model.to(device)
        if hasattr(self._model, "eval"):
            self._model.eval()
        self._model.apply_setting(setting)
        self.setting = setting
        self.mask_oversample = max(float(mask_oversample), 1.0)
        self.spatial_grid = max(int(spatial_grid), 0)
        self.spatial_fraction = float(np.clip(spatial_fraction, 0.0, 1.0))
        self.name = f"roma-v2-{setting}"
        self.supports_reverse = bool(getattr(self._model, "bidirectional", False))
        # Single-image DINOv3 + VGG19BN feature LRU cache reused across camera pairs.
        self._feat_cache: OrderedDict[tuple, dict] = OrderedDict()
        default_cap = 120
        if str(device).startswith("cuda") and torch.cuda.is_available():
            try:
                total_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
                if total_gb < 16.0:
                    default_cap = 32
                elif total_gb < 24.0:
                    default_cap = 64
            except Exception:
                pass
        self._feat_cache_max = max(0, int(os.environ.get("O4D_ROMA_CACHE_MAX", str(default_cap))))
        self._feat_cache_hits = 0
        self._feat_cache_misses = 0

    @staticmethod
    def _directional_spatial_samples(
        warp: torch.Tensor,
        overlap: torch.Tensor,
        *,
        num: int,
        grid: int,
        h_src: int,
        w_src: int,
        h_dst: int,
        w_dst: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample deterministic, evenly spaced correspondences per grid cell.

        RoMa v2's native sampler is deliberately confidence-weighted over the
        whole image. That is ideal for a global inlier set, but it can starve a
        small subject part near an image edge when a large textured floor or
        background is present. The spatial anchors here depend only on source
        image coordinates, not pair confidence. Consequently the same source
        pixel is queried in every pair containing that camera and pairwise
        matches can merge into 3+-view tracks. Choosing each pair's local
        confidence maxima instead produces different pixels per pair and a
        large collection of disconnected two-view components.
        """
        if num <= 0 or grid <= 0:
            empty_pts = np.zeros((0, 2), dtype=np.float32)
            return empty_pts, empty_pts, np.zeros((0,), dtype=np.float32)

        field = warp
        while field.dim() > 3 and field.shape[0] == 1:
            field = field.squeeze(0)
        cert_map = overlap
        while cert_map.dim() > 2 and cert_map.shape[0] == 1:
            cert_map = cert_map.squeeze(0)
        if cert_map.dim() == 3 and cert_map.shape[-1] == 1:
            cert_map = cert_map[..., 0]
        if field.dim() != 3 or field.shape[-1] != 2:
            raise RuntimeError(
                f"Unexpected RoMa v2 warp shape for spatial sampling: {tuple(warp.shape)}"
            )
        if cert_map.dim() != 2 or tuple(cert_map.shape) != tuple(field.shape[:2]):
            raise RuntimeError(
                "Unexpected RoMa v2 overlap shape for spatial sampling: "
                f"warp={tuple(warp.shape)} overlap={tuple(overlap.shape)}"
            )

        h_map, w_map = int(field.shape[0]), int(field.shape[1])
        # Cache the deterministic (ys, xs, src_uv) grid anchors per shape and device.
        _scache = getattr(RoMaV2Backend, "_spatial_anchor_cache", None)
        if _scache is None:
            _scache = {}
            RoMaV2Backend._spatial_anchor_cache = _scache
        _skey = (h_map, w_map, int(num), int(grid), int(h_src), int(w_src), str(field.device))
        _cached_anchors = _scache.get(_skey) if os.environ.get("O4D_ROMA_SPATIAL_CACHE", "1") != "0" else None
        if _cached_anchors is None:
            row_edges = np.linspace(0, h_map, grid + 1, dtype=np.int64)
            col_edges = np.linspace(0, w_map, grid + 1, dtype=np.int64)
            cells = [
                (int(row_edges[r]), int(row_edges[r + 1]),
                 int(col_edges[c]), int(col_edges[c + 1]))
                for r in range(grid)
                for c in range(grid)
                if row_edges[r + 1] > row_edges[r] and col_edges[c + 1] > col_edges[c]
            ]
            if not cells:
                empty_pts = np.zeros((0, 2), dtype=np.float32)
                return empty_pts, empty_pts, np.zeros((0,), dtype=np.float32)
            base, remainder = divmod(int(num), len(cells))
            bonus = np.zeros((len(cells),), dtype=np.int64)
            if remainder > 0:
                bonus_idx = np.floor(
                    (np.arange(remainder, dtype=np.float64) + 0.5)
                    * (len(cells) / float(remainder))
                ).astype(np.int64)
                bonus[np.clip(bonus_idx, 0, len(cells) - 1)] = 1
            ys_list: list[torch.Tensor] = []
            xs_list: list[torch.Tensor] = []
            for cell_idx, (r0, r1, c0, c1) in enumerate(cells):
                quota = int(base + bonus[cell_idx])
                if quota <= 0:
                    continue
                cell_h, cell_w = r1 - r0, c1 - c0
                take = min(quota, int(cell_h * cell_w))
                if take <= 0:
                    continue
                n_rows = max(
                    1,
                    int(np.ceil(np.sqrt(take * (cell_h / max(cell_w, 1))))),
                )
                n_cols = max(1, int(np.ceil(take / float(n_rows))))
                ys_1d = torch.floor(
                    (torch.arange(n_rows, device=field.device, dtype=torch.float32) + 0.5)
                    * (float(cell_h) / float(n_rows))
                ).to(torch.int64) + r0
                xs_1d = torch.floor(
                    (torch.arange(n_cols, device=field.device, dtype=torch.float32) + 0.5)
                    * (float(cell_w) / float(n_cols))
                ).to(torch.int64) + c0
                ys_g, xs_g = torch.meshgrid(ys_1d, xs_1d, indexing="ij")
                ys_list.append(ys_g.reshape(-1)[:take])
                xs_list.append(xs_g.reshape(-1)[:take])
            if not ys_list:
                empty_pts = np.zeros((0, 2), dtype=np.float32)
                return empty_pts, empty_pts, np.zeros((0,), dtype=np.float32)
            ys_all = torch.cat(ys_list, dim=0)
            xs_all = torch.cat(xs_list, dim=0)
            src_all = torch.stack(
                [
                    (xs_all.to(torch.float32) + 0.5) * (float(w_src) / float(w_map)),
                    (ys_all.to(torch.float32) + 0.5) * (float(h_src) / float(h_map)),
                ],
                dim=-1,
            )
            _cached_anchors = (ys_all, xs_all, src_all)
            if os.environ.get("O4D_ROMA_SPATIAL_CACHE", "1") != "0":
                if len(_scache) >= 32:
                    _scache.clear()
                _scache[_skey] = _cached_anchors

        ys_all, xs_all, src = _cached_anchors
        dst_norm = field[ys_all, xs_all]
        cert = cert_map[ys_all, xs_all].to(torch.float32)
        dst = torch.stack(
            [
                dst_norm[:, 0].to(torch.float32) * (float(w_dst) / 2.0)
                + (float(w_dst) / 2.0),
                dst_norm[:, 1].to(torch.float32) * (float(h_dst) / 2.0)
                + (float(h_dst) / 2.0),
            ],
            dim=-1,
        )
        finite = torch.isfinite(src).all(dim=1) & torch.isfinite(dst).all(dim=1)
        finite &= torch.isfinite(cert)
        return (
            src[finite].detach().cpu().numpy().astype(np.float32),
            dst[finite].detach().cpu().numpy().astype(np.float32),
            cert[finite].detach().cpu().numpy().astype(np.float32),
        )

    def _sample_points_spatially(
        self, dense: DenseMatch, *, num: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = dense.payload
        directions: list[tuple[str, int]] = []
        if preds.get("warp_AB") is not None and preds.get("overlap_AB") is not None:
            directions.append(("AB", (int(num) + 1) // 2))
        if preds.get("warp_BA") is not None and preds.get("overlap_BA") is not None:
            directions.append(("BA", int(num) // 2 if directions else int(num)))
        if not directions:
            empty_pts = np.zeros((0, 2), dtype=np.float32)
            return empty_pts, empty_pts, np.zeros((0,), dtype=np.float32)

        a_parts: list[np.ndarray] = []
        b_parts: list[np.ndarray] = []
        cert_parts: list[np.ndarray] = []
        for direction, quota in directions:
            if direction == "AB":
                src, dst, cert = self._directional_spatial_samples(
                    preds["warp_AB"], preds["overlap_AB"],
                    num=quota, grid=self.spatial_grid,
                    h_src=dense.h_a, w_src=dense.w_a,
                    h_dst=dense.h_b, w_dst=dense.w_b,
                )
                pts_a, pts_b = src, dst
            else:
                src, dst, cert = self._directional_spatial_samples(
                    preds["warp_BA"], preds["overlap_BA"],
                    num=quota, grid=self.spatial_grid,
                    h_src=dense.h_b, w_src=dense.w_b,
                    h_dst=dense.h_a, w_dst=dense.w_a,
                )
                pts_a, pts_b = dst, src
            a_parts.append(pts_a)
            b_parts.append(pts_b)
            cert_parts.append(cert)
        return (
            np.concatenate(a_parts, axis=0),
            np.concatenate(b_parts, axis=0),
            np.concatenate(cert_parts, axis=0),
        )

    def _apply_source_masks_to_preds(
        self,
        preds: dict[str, Any],
        mask_a: Optional[np.ndarray],
        mask_b: Optional[np.ndarray],
        threshold: float,
    ) -> dict[str, Any]:
        # Clone only the confidence maps we alter. Endpoint masks are also
        # applied after sampling, so both sides must pass the requested mask.
        out = dict(preds)
        floor = 1e-4

        def weighted(overlap: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
            h, w = int(overlap.shape[1]), int(overlap.shape[2])
            resized = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            factor = torch.from_numpy(resized).to(overlap.device, overlap.dtype)
            factor = torch.where(
                factor >= threshold, factor, torch.full_like(factor, floor)
            )
            return overlap * factor[None, :, :, None]

        if mask_a is not None and out.get("overlap_AB") is not None:
            out["overlap_AB"] = weighted(out["overlap_AB"], mask_a)
        if mask_b is not None and out.get("overlap_BA") is not None:
            out["overlap_BA"] = weighted(out["overlap_BA"], mask_b)
        return out

    def _get_image_features(self, path: Path, image: Optional[np.ndarray]) -> dict:
        m = self._model
        H_lr, W_lr = int(m.H_lr), int(m.W_lr)
        H_hr = None if m.H_hr is None else int(m.H_hr)
        W_hr = None if m.W_hr is None else int(m.W_hr)
        use_mem = (
            isinstance(image, np.ndarray)
            and image.ndim == 3
            and image.shape[2] == 3
            and image.dtype == np.uint8
        )
        sig = None
        if use_mem:
            sig = hashlib.blake2b(
                np.ascontiguousarray(image[::32, ::32]).tobytes(), digest_size=8
            ).digest()
        key = (str(path), image.shape if use_mem else None, sig, H_lr, W_lr, H_hr, W_hr)
        cached = self._feat_cache.get(key)
        if cached is not None:
            self._feat_cache.move_to_end(key)
            self._feat_cache_hits += 1
            return cached
        self._feat_cache_misses += 1
        with torch.inference_mode():
            img_in = (image if image.flags.writeable else image.copy()) if use_mem else str(path)
            img = m._load_image(img_in)
            img_lr = F.interpolate(
                img, size=(H_lr, W_lr), mode="bicubic", align_corners=False, antialias=True
            )
            f_lr = tuple(m.f(img_lr))
            ref_lr = m.refiner_features(img_lr)
            if H_hr is not None and W_hr is not None:
                img_hr = F.interpolate(
                    img, size=(H_hr, W_hr), mode="bicubic", align_corners=False, antialias=True
                )
                ref_hr = m.refiner_features(img_hr)
            else:
                img_hr = None
                ref_hr = None
        entry = {
            "img_lr": img_lr,
            "img_hr": img_hr,
            "f_lr": f_lr,
            "ref_lr": ref_lr,
            "ref_hr": ref_hr,
        }
        if self._feat_cache_max > 0:
            self._feat_cache[key] = entry
            while len(self._feat_cache) > self._feat_cache_max:
                self._feat_cache.popitem(last=False)
        return entry

    def _match_from_cached_features(self, fa: dict, fb: dict) -> dict[str, torch.Tensor]:
        from romav2.romav2 import _interpolate_warp_and_confidence, _map_confidence

        m = self._model
        if torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("Float32 matmul precision must be set to highest")
        with torch.inference_mode():
            # Pass shallow list copies: romav2.matcher._compute_head_preds mutates
            # f_list_A[-1] in place, so cached tuples must never be passed directly.
            matcher_output = m.matcher(
                list(fa["f_lr"]),
                list(fb["f_lr"]),
                img_A=fa["img_lr"],
                img_B=fb["img_lr"],
                bidirectional=m.bidirectional,
            )
            warp_AB = matcher_output["warp_AB"]
            confidence_AB = matcher_output["confidence_AB"]
            if m.bidirectional:
                warp_BA = matcher_output["warp_BA"]
                confidence_BA = matcher_output["confidence_BA"]
            else:
                warp_BA = None
                confidence_BA = None

            stages = (
                (fa["img_lr"], fb["img_lr"], fa["ref_lr"], fb["ref_lr"]),
                (fa["img_hr"], fb["img_hr"], fa["ref_hr"], fb["ref_hr"]),
            )
            has_hr = fa["img_hr"] is not None and fb["img_hr"] is not None
            for stage, (img_A, img_B, ref_A, ref_B) in enumerate(stages):
                if img_A is None or img_B is None:
                    continue
                _, _, H, W = img_A.shape
                scale_factor = torch.tensor(
                    (W / m.anchor_width, H / m.anchor_height), device=img_A.device
                )
                for patch_size_str, refiner in m.refiners.items():
                    patch_size = int(patch_size_str)
                    zero_out_precision = has_hr and patch_size == 4 and stage == 1
                    warp_AB, confidence_AB = _interpolate_warp_and_confidence(
                        warp=warp_AB,
                        confidence=confidence_AB,
                        H=H,
                        W=W,
                        patch_size=patch_size,
                        zero_out_precision=zero_out_precision,
                    )
                    if m.bidirectional:
                        warp_BA, confidence_BA = _interpolate_warp_and_confidence(
                            warp=warp_BA,
                            confidence=confidence_BA,
                            H=H,
                            W=W,
                            patch_size=patch_size,
                            zero_out_precision=zero_out_precision,
                        )
                    ref_out_AB = refiner(
                        f_A=ref_A[patch_size],
                        f_B=ref_B[patch_size],
                        prev_warp=warp_AB,
                        prev_confidence=confidence_AB,
                        scale_factor=scale_factor,
                    )
                    warp_AB, confidence_AB = ref_out_AB["warp"], ref_out_AB["confidence"]
                    if m.bidirectional:
                        ref_out_BA = refiner(
                            f_A=ref_B[patch_size],
                            f_B=ref_A[patch_size],
                            prev_warp=warp_BA,
                            prev_confidence=confidence_BA,
                            scale_factor=scale_factor,
                        )
                        warp_BA, confidence_BA = ref_out_BA["warp"], ref_out_BA["confidence"]

            overlap_AB, precision_AB = _map_confidence(
                confidence=confidence_AB, threshold=m.threshold
            )
            if m.bidirectional:
                overlap_BA, precision_BA = _map_confidence(
                    confidence=confidence_BA, threshold=m.threshold
                )
            else:
                overlap_BA = None
                precision_BA = None

            return {
                "warp_AB": warp_AB.clone(),
                "confidence_AB": confidence_AB.clone(),
                "overlap_AB": overlap_AB.clone(),
                "precision_AB": precision_AB.clone(),
                "warp_BA": warp_BA.clone() if warp_BA is not None else None,
                "confidence_BA": confidence_BA.clone() if confidence_BA is not None else None,
                "overlap_BA": overlap_BA.clone() if overlap_BA is not None else None,
                "precision_BA": precision_BA.clone() if precision_BA is not None else None,
            }

    def build_dense(
        self,
        path_a: Path,
        path_b: Path,
        image_a: np.ndarray,
        image_b: np.ndarray,
        *,
        mask_a: Optional[np.ndarray] = None,
        mask_b: Optional[np.ndarray] = None,
        mask_min_fg_alpha: float = 0.5,
    ) -> DenseMatch:
        if os.environ.get("O4D_ROMA_FEAT_CACHE", "1") != "0":
            fa = self._get_image_features(path_a, image_a)
            fb = self._get_image_features(path_b, image_b)
            preds = self._match_from_cached_features(fa, fb)
        else:
            with torch.inference_mode():
                preds = self._model.match(str(path_a), str(path_b))
        if mask_a is not None or mask_b is not None:
            preds = self._apply_source_masks_to_preds(
                preds, mask_a, mask_b, float(mask_min_fg_alpha)
            )
        return DenseMatch(
            backend=self.name,
            payload=preds,
            h_a=int(image_a.shape[0]),
            w_a=int(image_a.shape[1]),
            h_b=int(image_b.shape[0]),
            w_b=int(image_b.shape[1]),
        )

    def match_points(
        self,
        path_a: Path,
        path_b: Path,
        image_a: np.ndarray,
        image_b: np.ndarray,
        *,
        num: int,
        mask_a: Optional[np.ndarray] = None,
        mask_b: Optional[np.ndarray] = None,
        mask_min_fg_alpha: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dense = self.build_dense(
            path_a,
            path_b,
            image_a,
            image_b,
            mask_a=mask_a,
            mask_b=mask_b,
            mask_min_fg_alpha=mask_min_fg_alpha,
        )
        spatial_num = (
            int(round(int(num) * self.spatial_fraction))
            if self.spatial_grid > 0
            else 0
        )
        spatial_num = min(max(spatial_num, 0), int(num))
        global_num = int(num) - spatial_num

        pools: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if global_num > 0:
            global_request = (
                int(np.ceil(global_num * self.mask_oversample))
                if (mask_a is not None or mask_b is not None)
                else global_num
            )
            pools.append(self.sample_points_from_dense(dense, num=global_request))
        if spatial_num > 0:
            pools.append(self._sample_points_spatially(dense, num=spatial_num))

        if not pools:
            empty_pts = np.zeros((0, 2), dtype=np.float32)
            return empty_pts, empty_pts, np.zeros((0,), dtype=np.float32)
        filtered = [
            _filter_points_by_masks(
                pts_a, pts_b, cert, mask_a, mask_b, float(mask_min_fg_alpha)
            )
            for pts_a, pts_b, cert in pools
        ]
        pts_a = np.concatenate([item[0] for item in filtered], axis=0)
        pts_b = np.concatenate([item[1] for item in filtered], axis=0)
        cert = np.concatenate([item[2] for item in filtered], axis=0)
        if len(cert) > num:
            # Oversampling is only used by the global pool when masks are
            # active. Trim its excess without deleting the reserved spatial
            # rows merely because their certainty is lower.
            spatial_kept = len(filtered[-1][2]) if spatial_num > 0 else 0
            global_limit = max(int(num) - spatial_kept, 0)
            global_len = len(filtered[0][2]) if global_num > 0 else 0
            global_order = np.argsort(-cert[:global_len], kind="stable")[:global_limit]
            spatial_idx = np.arange(global_len, len(cert), dtype=np.int64)
            keep_idx = np.concatenate([global_order, spatial_idx], axis=0)[: int(num)]
            pts_a, pts_b, cert = pts_a[keep_idx], pts_b[keep_idx], cert[keep_idx]
        return pts_a, pts_b, cert

    def sample_points_from_dense(
        self, dense: DenseMatch, *, num: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with torch.inference_mode():
            sampled = self._model.sample(dense.payload, int(num))
        if not isinstance(sampled, (tuple, list)) or len(sampled) < 2:
            raise RuntimeError("Unexpected RoMa v2 sample() output")
        matches, cert = sampled[0], sampled[1]
        pts_a, pts_b = self._model.to_pixel_coordinates(
            matches, dense.h_a, dense.w_a, dense.h_b, dense.w_b
        )
        return (
            pts_a.detach().cpu().numpy().astype(np.float32),
            pts_b.detach().cpu().numpy().astype(np.float32),
            cert.detach().cpu().numpy().reshape(-1).astype(np.float32),
        )

    def sample_at_uvs(
        self,
        dense: DenseMatch,
        uvs: np.ndarray,
        *,
        reverse: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(uvs) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0,), np.float32)
        preds = dense.payload
        if reverse:
            warp = preds.get("warp_BA")
            overlap = preds.get("overlap_BA")
            h_src, w_src = dense.h_b, dense.w_b
            h_dst, w_dst = dense.h_a, dense.w_a
        else:
            warp = preds.get("warp_AB")
            overlap = preds.get("overlap_AB")
            h_src, w_src = dense.h_a, dense.w_a
            h_dst, w_dst = dense.h_b, dense.w_b
        if warp is None or overlap is None:
            raise RuntimeError(
                f"{self.name} setting does not provide {'reverse' if reverse else 'forward'} dense predictions"
            )

        # RoMa v2 warp is [1,H,W,2] in normalized destination coordinates.
        field = warp.permute(0, 3, 1, 2).float()
        cert_map = overlap.permute(0, 3, 1, 2).float()
        uv_t = torch.from_numpy(np.asarray(uvs, np.float32)).to(field.device)
        grid = torch.stack(
            [uv_t[:, 0] * (2.0 / w_src) - 1.0, uv_t[:, 1] * (2.0 / h_src) - 1.0],
            dim=-1,
        ).view(1, len(uv_t), 1, 2)
        sampled = F.grid_sample(
            field, grid, mode="bilinear", padding_mode="border", align_corners=False
        )[0, :, :, 0].T
        sampled_cert = F.grid_sample(
            cert_map, grid, mode="bilinear", padding_mode="border", align_corners=False
        ).reshape(-1)
        out = torch.stack(
            [
                sampled[:, 0] * (w_dst / 2.0) + (w_dst / 2.0),
                sampled[:, 1] * (h_dst / 2.0) + (h_dst / 2.0),
            ],
            dim=-1,
        )
        return (
            out.detach().cpu().numpy().astype(np.float32),
            sampled_cert.detach().cpu().numpy().astype(np.float32),
        )


MEMFOF_DEFAULT_CHECKPOINT = "egorchistov/optical-flow-MEMFOF-Tartan-T-TSKH"


COMPOSED_HOP_INVALID = -1.0e6   # destination for a composed track whose hop left the image


def sample_flow_field(
    flow: np.ndarray, scale: float, uvs: np.ndarray
) -> np.ndarray:
    """Bilinear sample of a reduced-resolution flow field at full-resolution pixels.

    ``flow`` is [2, h, w] (x, y) in reduced-resolution pixels, computed on the
    image resized by ``scale`` (full -> reduced). Returns the full-resolution
    displacement for each uv. Pixel centres map as (u + 0.5) * scale - 0.5.
    """
    if len(uvs) == 0:
        return np.zeros((0, 2), np.float32)
    fl = np.asarray(flow, np.float32)
    h, w = fl.shape[1:]
    u = (np.asarray(uvs, np.float64)[:, 0] + 0.5) * scale - 0.5
    v = (np.asarray(uvs, np.float64)[:, 1] + 0.5) * scale - 0.5
    u = np.clip(u, 0.0, w - 1.0 - 1e-6)
    v = np.clip(v, 0.0, h - 1.0 - 1e-6)
    u0, v0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    du, dv = (u - u0), (v - v0)
    out = np.empty((len(u), 2), np.float32)
    for c in range(2):
        f = fl[c]
        out[:, c] = (
            f[v0, u0] * (1 - du) * (1 - dv) + f[v0, u0 + 1] * du * (1 - dv)
            + f[v0 + 1, u0] * (1 - du) * dv + f[v0 + 1, u0 + 1] * du * dv
        )
    return out / float(scale)


class MemfofTemporalBackend:
    """Temporal tracks from MEMFOF multi-frame optical flow (BSD-3 code and weights).

    MEMFOF takes three consecutive frames (t-d, t, t+d) and returns the backward
    (t -> t-d) and forward (t -> t+d) flow of the middle frame, so one inference
    per camera serves both directions of the centred-velocity tracker. It only
    replaces the dense temporal warp: the tracker's triangulation, reprojection,
    mask and two-view-core gates are unchanged. MEMFOF reports no confidence, so
    every in-image sample gets certainty 1 and the dense-warp cycle check is not
    available (``supports_reverse`` is False).

    Flows are computed on images resized so the long side is ``max_side`` (MEMFOF
    is trained for 1080p) and kept at that resolution in float16; sampling
    rescales displacements back to full-resolution pixels.
    """

    supports_reverse = False

    def __init__(self, *, device: str, checkpoint: str = MEMFOF_DEFAULT_CHECKPOINT, max_side: int = 1920):
        try:
            from memfof import MEMFOF
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "--temporal-backend memfof requires the `memfof` package "
                "(pip install git+https://github.com/msu-video-group/memfof)."
            ) from exc
        self.device = device
        self.checkpoint = str(checkpoint)
        self.max_side = int(max_side)
        # Skip redundant torchvision ImageNet ResNet-34 download for the pinned default checkpoint.
        if self.checkpoint == MEMFOF_DEFAULT_CHECKPOINT:
            self._model = MEMFOF.from_pretrained(
                self.checkpoint,
                revision="6c6c9aa3ad64f93aee8efbc2f7a6e4535814ee96",
                backbone_weights=None,
                strict=True,
            ).eval().to(device)
        else:
            self._model = MEMFOF.from_pretrained(self.checkpoint).eval().to(device)
        self.name = f"memfof[{self.checkpoint.rsplit('/', 1)[-1]}]"

    def prepare_triplet(
        self, image_prev: np.ndarray, image_t: np.ndarray, image_next: np.ndarray,
        small_cache: dict | None = None, keys: tuple | None = None,
    ):
        """CPU half of triplet_flows: resize, pad and stack the three frames.
        Optional small_cache (keyed by keys[i]) reuses resized frames across overlapping
        triplets with identical pixels."""
        H, W = image_t.shape[:2]
        scale = min(1.0, float(self.max_side) / float(max(H, W)))
        w, h = int(round(W * scale)), int(round(H * scale))
        hp, wp = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        ims = (image_prev, image_t, image_next)
        # Stage uint8 frames on CPU and convert to float32 on the device (exact cast).
        stack_dtype = np.uint8 if all(im.dtype == np.uint8 for im in ims) else np.float32
        stack = np.zeros((3, hp, wp, 3), stack_dtype)
        for i, im in enumerate(ims):
            key = None if (small_cache is None or keys is None) else (keys[i], w, h)
            if key is not None and key in small_cache:
                small = small_cache[key]
            else:
                small = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) if scale < 1.0 else im
                if key is not None:
                    small_cache[key] = small
            stack[i, :h, :w] = small
            stack[i, h:, :w] = small[-1:]
            stack[i, :, w:] = stack[i, :, w - 1:w]
        return stack, h, w, scale

    def run_prepared_fmaps(self, prepared, fmaps_in):
        """run_prepared with MEMFOF's feature-map cache: fmaps_in is a list of three entries, each a
        feature map from an earlier call for the same frame, or None. Returns the flows as
        run_prepared does, and the three feature maps this call used."""
        stack, h, w, scale = prepared
        inp = torch.from_numpy(stack).to(self.device).float().permute(0, 3, 1, 2).unsqueeze(0)
        use_bf16 = str(self.device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with torch.inference_mode(), ctx:
            out = self._model(inp, fmap_cache=list(fmaps_in))
            bwd, fwd = out["flow"][-1].unbind(dim=1)
        bwd = bwd[0, :, :h, :w].float().cpu().numpy().astype(np.float16)
        fwd = fwd[0, :, :h, :w].float().cpu().numpy().astype(np.float16)
        return (bwd, fwd, scale), out["fmap_cache"]

    def run_prepared(self, prepared) -> tuple[np.ndarray, np.ndarray, float]:
        """GPU half of triplet_flows."""
        stack, h, w, scale = prepared
        inp = torch.from_numpy(stack).to(self.device).float().permute(0, 3, 1, 2).unsqueeze(0)
        use_bf16 = str(self.device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with torch.inference_mode(), ctx:
            bwd, fwd = self._model(inp)["flow"][-1].unbind(dim=1)
        bwd = bwd[0, :, :h, :w].float().cpu().numpy().astype(np.float16)
        fwd = fwd[0, :, :h, :w].float().cpu().numpy().astype(np.float16)
        return bwd, fwd, scale

    def triplet_flows(
        self, image_prev: np.ndarray, image_t: np.ndarray, image_next: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Backward and forward flow of the middle frame ([2,h,w] float16) and the
        full->reduced scale."""
        return self.run_prepared(self.prepare_triplet(image_prev, image_t, image_next))

    @staticmethod
    def make_dense(flow: np.ndarray, scale: float, h: int, w: int) -> DenseMatch:
        return DenseMatch(
            backend="memfof", payload={"flow": flow, "scale": float(scale)},
            h_a=int(h), w_a=int(w), h_b=int(h), w_b=int(w),
        )

    @staticmethod
    def make_composed_dense(flow: np.ndarray, scale: float, h: int, w: int, hops) -> DenseMatch:
        """A t -> t+-d warp that also carries d one-frame hop flows [(flow, scale), ...] in order.
        Sampling it composes the hops (see sample_at_uvs); ``flow`` (the direct t -> t+-d flow) is
        kept for layout validation only."""
        dense = MemfofTemporalBackend.make_dense(flow, scale, h, w)
        dense.payload["hops"] = [(f, float(s)) for f, s in hops]
        return dense

    def build_dense(self, *args, **kwargs) -> DenseMatch:
        raise NotImplementedError(
            "MEMFOF needs three frames; build warps with triplet_flows() and pass "
            "them to the tracker as warps_override."
        )

    def sample_at_uvs(
        self, dense: DenseMatch, uvs: np.ndarray, *, reverse: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        if reverse:
            raise RuntimeError("MEMFOF warps are one-directional; no reverse sampling")
        uvs = np.asarray(uvs, np.float32)
        hops = dense.payload.get("hops")
        if hops is None:
            disp = sample_flow_field(dense.payload["flow"], dense.payload["scale"], uvs)
            return (uvs + disp).astype(np.float32), np.ones((len(uvs),), np.float32)
        # Composed one-frame hops: each hop's flow is sampled at the point's current (moved)
        # pixel. A hop that starts outside the image is never clamped: the point gets a
        # destination far outside the image, which the tracker rejects like any other.
        cur = uvs.copy()
        alive = np.ones((len(cur),), bool)
        w, h = int(dense.w_b), int(dense.h_b)
        for flow, scale in hops:
            alive &= (cur[:, 0] >= 0) & (cur[:, 0] <= w - 1) & (cur[:, 1] >= 0) & (cur[:, 1] <= h - 1)
            if alive.any():
                c = cur[alive]
                cur[alive] = (c + sample_flow_field(flow, scale, c)).astype(np.float32)
        cur[~alive] = COMPOSED_HOP_INVALID
        return cur, np.ones((len(uvs),), np.float32)

    def sample_points_from_dense(
        self, dense: DenseMatch, *, num: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(0)
        pts_a = np.stack(
            [rng.uniform(0, dense.w_a - 1, int(num)), rng.uniform(0, dense.h_a - 1, int(num))], 1
        ).astype(np.float32)
        pts_b, cert = self.sample_at_uvs(dense, pts_a)
        return pts_a, pts_b, cert


def create_roma_backend(
    *,
    backend: str,
    device: str,
    model: str = "outdoor",
    v2_setting: str = "precise",
    symmetric: bool = True,
    upsample_preds: bool = True,
    sample_mode: str = "threshold",
    v2_mask_oversample: float = 2.0,
    v2_spatial_grid: int = 0,
    v2_spatial_fraction: float = 0.5,
) -> RomaBackend:
    backend = backend.lower()
    if backend == "v1":
        return RoMaV1Backend(
            device=device,
            model=model,
            symmetric=symmetric,
            upsample_preds=upsample_preds,
            sample_mode=sample_mode,
        )
    if backend == "v2":
        return RoMaV2Backend(
            device=device,
            setting=v2_setting,
            mask_oversample=v2_mask_oversample,
            spatial_grid=v2_spatial_grid,
            spatial_fraction=v2_spatial_fraction,
        )
    raise ValueError(f"Unsupported RoMa backend {backend!r}; choose 'v1' or 'v2'")
