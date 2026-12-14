import importlib.util
import multiprocessing as mp
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

INIT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INIT_DIR))

SCRIPT = INIT_DIR / "prep-roma-trigs-memory.py"
SPEC = importlib.util.spec_from_file_location("prep_roma_trigs_fast_parity", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)

import motion_budget as mb  # noqa: E402
import rigid_motion as rm  # noqa: E402
from roma_backends import RoMaV2Backend  # noqa: E402


def _make_ring_cameras(n_cams: int = 4, model: str = "OPENCV") -> list:
    cams = []
    for i in range(n_cams):
        ang = 2.0 * np.pi * i / n_cams
        c_pos = np.array([3.0 * np.cos(ang), 0.2 * (i - 1.5), 3.0 * np.sin(ang)], dtype=np.float64)
        fwd = -c_pos / np.linalg.norm(c_pos)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        t = -R @ c_pos
        if model == "SIMPLE_RADIAL":
            params = np.array([800.0, 400.0, 300.0, -0.05], dtype=np.float64)
        elif model == "OPENCV":
            params = np.array([800.0, 805.0, 400.0, 300.0, -0.08, 0.02, 0.001, -0.002], dtype=np.float64)
        elif model == "FULL_OPENCV":
            params = np.array(
                [800.0, 805.0, 400.0, 300.0, -0.08, 0.02, 0.001, -0.002, 0.005, 0.01, -0.003, 0.001],
                dtype=np.float64,
            )
        elif model == "OPENCV_FISHEYE":
            params = np.array([600.0, 600.0, 400.0, 300.0, -0.02, 0.01, -0.005, 0.002], dtype=np.float64)
        else:
            raise ValueError(model)
        cams.append(
            MOD.Camera(
                name=f"cam_{i}",
                folder=f"cam_{i}",
                R=R,
                t=t,
                camera_model_name=model,
                width=800,
                height=600,
                params=params,
            )
        )
    return cams


@pytest.mark.parametrize("model", ["SIMPLE_RADIAL", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE"])
def test_brown_conrady_projection_matches_opencv(monkeypatch, model):
    cam = _make_ring_cameras(1, model=model)[0]
    rng = np.random.default_rng(7)
    pts = rng.uniform(-0.8, 0.8, size=(32, 3))
    for X in pts:
        monkeypatch.setenv("O4D_FAST_CPU_GEOM", "0")
        uv_ref = cam.project_world_point(X)
        monkeypatch.setenv("O4D_FAST_CPU_GEOM", "1")
        uv_fast = cam.project_world_point(X)
        assert (uv_ref is None) == (uv_fast is None)
        if uv_ref is not None:
            assert np.max(np.abs(uv_fast - uv_ref)) < 1e-11
    if model == "OPENCV_FISHEYE":
        assert cam._fast_proj_params is None
        assert MOD._build_fast_cam_tables([cam]) is None
    else:
        assert cam._fast_proj_params is not None
        assert MOD._build_fast_cam_tables([cam]) is not None


def test_batch_component_outcomes_matches_scalar():
    cams = _make_ring_cameras(4, model="FULL_OPENCV")
    rng = np.random.default_rng(11)
    avg_components = []
    # Mix k=1 (min_views reject), k=2, k=3, k=4 with valid, out-of-bounds, and noisy reprojection cases.
    for i in range(60):
        k = [1, 2, 2, 3, 4][i % 5]
        if i % 11 == 0:
            X = np.array([15.0, 0.0, 0.0], dtype=np.float64)  # outside bounds
        else:
            X = rng.uniform(-0.5, 0.5, size=3)
        cam_ids = list(range(k))
        obs_list = []
        for c_idx in cam_ids:
            uv = cams[c_idx].project_world_point(X)
            if uv is None:
                uv = np.array([400.0, 300.0], dtype=np.float64)
            if i % 7 == 0 and c_idx == 0:
                uv = uv + np.array([45.0, -30.0])  # reprojection reject
            obs_list.append(MOD.Observation(cam_idx=c_idx, uv=uv, flow_px=float(i % 4)))
        avg_components.append(obs_list)

    MOD._preunproject_averaged_components(avg_components, cams, min_track_views=2)
    params = {
        "min_track_views": 2,
        "reproj_thresh_px": 2.0,
        "motion_slack": 0.25,
        "motion_slack_max_px": 4.0,
        "scene_meta": {"scene_center": [0.0, 0.0, 0.0], "scene_radius_p95": 3.0},
        "scene_radius_mult": 1.5,
        "min_triangulation_angle_deg": 5.0,
        "_already_averaged": True,
    }
    cam_tables = MOD._build_fast_cam_tables(cams)
    assert cam_tables is not None
    acc_cids, acc_X, rej_b, sh_b, ash_b = MOD._batch_component_outcomes(avg_components, cams, params, cam_tables)

    ref_cids, ref_X = [], []
    ref_rej = {"min_views": 0, "triang": 0, "bounds": 0, "depth": 0, "reproj": 0, "angle": 0}
    code_key = {0: "min_views", 1: "triang", 2: "bounds", 3: "depth", 4: "reproj", 5: "angle"}
    for cid, comp in enumerate(avg_components):
        code, _nobs, X_hat = MOD._component_outcome(comp, cams, params)
        if code == 6:
            ref_cids.append(cid)
            ref_X.append(X_hat.astype(np.float32))
        else:
            ref_rej[code_key[code]] += 1

    assert np.array_equal(acc_cids, np.asarray(ref_cids, dtype=np.int64))
    assert rej_b == ref_rej
    if ref_X:
        assert np.max(np.abs(acc_X - np.stack(ref_X, axis=0))) < 1e-5


def test_batch_track_from_flat_matches_scalar():
    cams = _make_ring_cameras(4, model="OPENCV")
    rng = np.random.default_rng(19)
    n_pts = 40
    bt_pt, bt_cam, bt_uvt, bt_uvn, bt_uvb, bt_fl, bt_rt, bt_rn = [], [], [], [], [], [], [], []
    warped_obs = {}

    for p_idx in range(n_pts):
        if p_idx % 8 == 0:
            continue  # no warp
        k = 1 if p_idx % 9 == 0 else (2 + (p_idx % 3))
        Xt = rng.uniform(-0.4, 0.4, size=3)
        Xn = Xt + rng.uniform(-0.08, 0.08, size=3)
        d_p = {}
        for c_idx in range(k):
            uvt = cams[c_idx].project_world_point(Xt)
            uvn = cams[c_idx].project_world_point(Xn)
            if p_idx % 10 == 0 and c_idx == 0:
                uvn = uvn + np.array([35.0, 20.0])  # reprojection reject
            rt = cams[c_idx].unproject_image_points(uvt.reshape(1, 2))[0]
            rn = cams[c_idx].unproject_image_points(uvn.reshape(1, 2))[0]
            fl = float(np.linalg.norm(uvn - uvt))
            bt_pt.append(np.array([p_idx], dtype=np.int64))
            bt_cam.append(np.array([c_idx], dtype=np.int32))
            bt_uvt.append(uvt.reshape(1, 2))
            bt_uvn.append(uvn.reshape(1, 2))
            bt_uvb.append(uvn.reshape(1, 2))
            bt_fl.append(np.array([fl], dtype=np.float64))
            bt_rt.append(rt.reshape(1, 2))
            bt_rn.append(rn.reshape(1, 2))
            d_p[c_idx] = (uvt, uvn, uvn, 0.9, fl, rt, rn)
        warped_obs[p_idx] = d_p

    params = {
        "min_tracked_views": 2,
        "scene_meta": {"scene_center": [0.0, 0.0, 0.0], "scene_radius_p95": 3.0},
        "scene_radius_mult": 1.5,
        "temporal_reproj_thresh_px": 2.0,
        "motion_slack": 0.25,
        "motion_slack_max_px": 4.0,
        "min_triangulation_angle_deg": 5.0,
    }
    cam_tables = MOD._build_fast_cam_tables(cams)
    pos_t, pos_n, src_idx, sup, obs_uv, rej_b = MOD._batch_track_from_flat(
        n_pts, bt_pt, bt_cam, bt_uvt, bt_uvn, bt_uvb, bt_fl, bt_rt, bt_rn,
        cam_tables, params, need_obs_uv_tnext=True,
    )

    ref_src, ref_xt, ref_xn = [], [], []
    ref_rej = {
        "rej_no_warp": 0, "rej_min_views": 0, "rej_triangulation": 0,
        "rej_bounds": 0, "rej_reprojection": 0, "rej_angle": 0,
    }
    code_key = {
        0: "rej_no_warp", 1: "rej_min_views", 2: "rej_triangulation",
        3: "rej_bounds", 4: "rej_reprojection", 5: "rej_angle",
    }
    for p_idx in range(n_pts):
        code, xt_hat, xn_hat = MOD._track_outcome(warped_obs.get(p_idx, {}), cams, params)
        if code == 6:
            ref_src.append(p_idx)
            ref_xt.append(xt_hat.astype(np.float32))
            ref_xn.append(xn_hat.astype(np.float32))
        else:
            ref_rej[code_key[code]] += 1

    assert np.array_equal(src_idx, np.asarray(ref_src, dtype=np.int64))
    assert rej_b == ref_rej
    assert len(obs_uv) == len(src_idx)
    if ref_xt:
        assert np.max(np.abs(pos_t - np.stack(ref_xt, axis=0))) < 1e-5
        assert np.max(np.abs(pos_n - np.stack(ref_xn, axis=0))) < 1e-5


@pytest.mark.parametrize("mode", ["mean", "median", "medoid", "trimmed-mean"])
def test_batch_compute_colors_fast_matches_reference(monkeypatch, mode):
    rng = np.random.default_rng(23)
    images = [rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8) for _ in range(4)]
    obs_lists = [
        [(0, np.array([5.2, 7.8], dtype=np.float32))],
        [(0, np.array([3.1, 4.4], dtype=np.float32)), (1, np.array([9.5, 11.2], dtype=np.float32))],
        [
            (0, np.array([2.0, 2.0], dtype=np.float32)),
            (0, np.array([15.3, 18.7], dtype=np.float32)),  # duplicate camera on same point
            (2, np.array([20.1, 10.4], dtype=np.float32)),
            (3, np.array([12.6, 25.9], dtype=np.float32)),
        ],
    ]
    monkeypatch.setenv("O4D_FAST_CPU_GEOM", "0")
    ref = MOD._batch_compute_colors(obs_lists, images, mode=mode, trim_frac=0.25)
    monkeypatch.setenv("O4D_FAST_CPU_GEOM", "1")
    fast = MOD._batch_compute_colors(obs_lists, images, mode=mode, trim_frac=0.25)
    assert np.allclose(fast, ref, atol=1e-6)


def test_build_multiview_components_fast_matches_reference(monkeypatch):
    rng = np.random.default_rng(31)
    k0 = rng.uniform(10.0, 90.0, size=(30, 2))
    k1 = rng.uniform(10.0, 90.0, size=(30, 2))
    k1_near = k1 + rng.uniform(-0.3, 0.3, size=(30, 2))
    k2 = rng.uniform(10.0, 90.0, size=(30, 2))
    pairs = [
        (0, 1, k0, k1, None, None, None, None),
        (1, 2, k1_near, k2, None, None, None, None),
    ]
    monkeypatch.setenv("O4D_FAST_CPU_GEOM", "0")
    c_ref = MOD.build_multiview_components(pairs, same_camera_merge_px=1.0)
    monkeypatch.setenv("O4D_FAST_CPU_GEOM", "1")
    c_fast = MOD.build_multiview_components(pairs, same_camera_merge_px=1.0)

    def sig(comps):
        return sorted(
            tuple(sorted((o.cam_idx, round(float(o.uv[0]), 6), round(float(o.uv[1]), 6)) for o in comp))
            for comp in comps
        )

    assert sig(c_fast) == sig(c_ref)


def test_rigid_cluster_motion_fast_matches_reference_and_nonfork_fallback(monkeypatch):
    rng = np.random.default_rng(41)
    grid = np.stack(np.meshgrid(np.linspace(0, 0.3, 6), np.linspace(0, 0.3, 6), np.linspace(0, 0.1, 3)), axis=-1).reshape(-1, 3)
    n = len(grid)
    shift = np.array([0.12, -0.04, 0.02], dtype=np.float64)
    pos = np.concatenate([grid, grid + shift, grid + 2.0 * shift], axis=0)
    col = np.tile(rng.uniform(0.2, 0.8, size=(n, 3)), (3, 1))
    vel = np.tile(shift / 0.2, (3 * n, 1))
    # Corrupt 20% of tracked rows on middle keyframe to trigger cluster replacement.
    vel[n : n + 20] = 0.0
    acc = np.zeros_like(vel)
    has_acc = np.zeros(3 * n, dtype=bool)
    flags = np.full(3 * n, rm.TRACK_FWD | rm.TRACK_BWD, dtype=np.uint8)
    sf = np.concatenate([np.full(n, 0), np.full(n, 5), np.full(n, 10)]).astype(np.int32)
    params = rm.RigidMotionParams(min_cluster_points=12, min_tracks=8, ransac_iters=40, seed=123)

    is_static = np.zeros(3 * n, dtype=bool)
    vel = np.tile(shift / 5.0, (3 * n, 1))
    vel[n : n + 20] = 0.0

    def run_once(fast_flag: str):
        monkeypatch.setenv("O4D_FAST_RIGID", fast_flag)
        return rm.rigid_cluster_motion(
            positions=pos.copy(), colors=col.copy(), velocities=vel.copy(),
            accelerations=acc.copy(), has_acceleration=has_acc.copy(),
            track_flags=flags.copy(), source_frames=sf.copy(),
            is_static=is_static.copy(), frame_delta=5, params=params,
        )

    v_ref, a_ref, ha_ref, fl_ref, ch_ref, st_ref = run_once("0")
    v_fast, a_fast, ha_fast, fl_fast, ch_fast, st_fast = run_once("1")
    assert np.array_equal(v_fast, v_ref)
    assert np.array_equal(a_fast, a_ref)
    assert np.array_equal(ha_fast, ha_ref)
    assert np.array_equal(fl_fast, fl_ref)
    assert np.array_equal(ch_fast, ch_ref)
    assert st_fast.rows_changed == st_ref.rows_changed and st_ref.rows_changed > 0

    # Simulate Windows where fork start method is unavailable.
    monkeypatch.setattr(mp, "get_all_start_methods", lambda: ["spawn"])
    v_win, a_win, ha_win, fl_win, ch_win, st_win = run_once("1")
    assert np.array_equal(v_win, v_ref)
    assert np.array_equal(ch_win, ch_ref)
    assert st_win.rows_changed == st_ref.rows_changed


def test_motion_budget_fast_matches_reference(monkeypatch):
    rng = np.random.default_rng(53)
    n = 300
    pos = rng.uniform(-1.0, 1.0, size=(n, 3))
    col = rng.uniform(0.0, 1.0, size=(n, 3))
    pri = rng.uniform(0.0, 1.0, size=(n,))
    sf = np.repeat(np.array([0, 5, 10], dtype=np.int32), n // 3)
    is_static = np.zeros(n, dtype=bool)
    is_static[:15] = True
    spd = rng.uniform(0.0, 0.5, size=(n,))
    params = mb.MotionBudgetParams(moving_per_frame=40, still_per_frame=25, knn=8, seed=99)

    def thin_fn(p, c, pr, quota):
        return np.argsort(-pr)[: min(len(p), quota + 5)]

    for hv in (np.ones(n, dtype=bool), rng.random(n) > 0.2):
        monkeypatch.setenv("O4D_FAST_BUDGET", "0")
        idx_ref, st_ref = mb.motion_budget_select(
            positions=pos, colors=col, priorities=pri, source_frames=sf,
            is_static=is_static, speed_per_frame=spd, has_velocity=hv,
            params=params, thin_fn=thin_fn,
        )
        monkeypatch.setenv("O4D_FAST_BUDGET", "1")
        idx_fast, st_fast = mb.motion_budget_select(
            positions=pos, colors=col, priorities=pri, source_frames=sf,
            is_static=is_static, speed_per_frame=spd, has_velocity=hv,
            params=params, thin_fn=thin_fn,
        )
        assert np.array_equal(idx_fast, idx_ref)
        assert st_fast["per_keyframe"] == st_ref["per_keyframe"]


def test_roma_spatial_cache_and_feature_cache_safety(monkeypatch):
    rng = np.random.default_rng(61)
    field = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(32, 40, 2)).astype(np.float32))
    cert = torch.from_numpy(rng.uniform(0.0, 1.0, size=(32, 40)).astype(np.float32))

    monkeypatch.setenv("O4D_ROMA_SPATIAL_CACHE", "0")
    s0, d0, c0 = RoMaV2Backend._directional_spatial_samples(
        field, cert, num=200, grid=8, h_src=240, w_src=320, h_dst=240, w_dst=320,
    )
    monkeypatch.setenv("O4D_ROMA_SPATIAL_CACHE", "1")
    s1, d1, c1 = RoMaV2Backend._directional_spatial_samples(
        field, cert, num=200, grid=8, h_src=240, w_src=320, h_dst=240, w_dst=320,
    )
    s2, d2, c2 = RoMaV2Backend._directional_spatial_samples(
        field, cert, num=200, grid=8, h_src=240, w_src=320, h_dst=240, w_dst=320,
    )
    assert np.array_equal(s1, s0) and np.array_equal(d1, d0) and np.array_equal(c1, c0)
    assert np.array_equal(s2, s0) and np.array_equal(d2, d0) and np.array_equal(c2, c0)

    # Verify _get_image_features sparse blake2b key distinguishes images with same path & corners.
    load_calls = []

    class FakeModel:
        H_lr, W_lr, H_hr, W_hr = 16, 16, None, None

        def _load_image(self, img_in):
            load_calls.append(1)
            return torch.from_numpy(img_in).permute(2, 0, 1).unsqueeze(0).float()

        def f(self, x):
            return [x.clone(), x.clone() + 1.0]

        def refiner_features(self, x):
            return {4: x.clone()}

    backend = object.__new__(RoMaV2Backend)
    backend._model = FakeModel()
    backend._feat_cache = __import__("collections").OrderedDict()
    backend._feat_cache_max = 8
    backend._feat_cache_hits = 0
    backend._feat_cache_misses = 0

    im_a = np.zeros((64, 64, 3), dtype=np.uint8)
    im_b = np.zeros((64, 64, 3), dtype=np.uint8)
    im_b[32, 32, 0] = 255  # differs at stride-32 interior, identical at corners & center[32,32,1]

    fa1 = backend._get_image_features(Path("same.png"), im_a)
    fa2 = backend._get_image_features(Path("same.png"), im_a)
    fb = backend._get_image_features(Path("same.png"), im_b)
    assert fa1 is fa2
    assert fb is not fa1
    assert isinstance(fa1["f_lr"], tuple)
    assert len(load_calls) == 2
