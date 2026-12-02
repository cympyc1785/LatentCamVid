"""이 코드가 답하는 질문: 모델이 낸 카메라 궤적이 씬 표면을 얼마나 뚫고 들어가나? (예측 궤적 충돌률, GT 와 같은 식)

R286 (사용자 2026-10-09 "CLaTr 지표, 충돌률 같은 것도 같이 봐줘"). 뱅크 fit 의 collision 게이트와 **같은 함수**
(`lbm.gates.behind_profile`, depth shell G1) 를 eval 산출에 건다 — 예측 카메라 중심이 소스 49 프레임 depth 가 본
표면보다 뒤(= 물체 안)에 있으면 그 프레임은 충돌. 인자도 뱅크 기본값 그대로 (margin 0.02·S, min_zcam 0.02·S,
time_match: 정적 채널은 49 소스 프레임 전부·동적 픽셀 제외, 동적 채널은 시간이 맞는 소스 프레임 한 장).

입력: `eval_testset.py` 산출 `<eval_dir>/test/<name>_transforms_{pred,ref}.json` — scene world (= recon `cameras.npz`
world, `traj_time_metrics` 의 framing 이 같은 가정으로 subject 를 투영한다) 의 OpenGL c2w. OpenCV 로 바꿔서 쓴다.
씬: `<eval_data>/eval_data/recon_and_seg/<video>` (depth · sky · dynamic mask · 소스 카메라), S = graph `scale.S`.

출력: <out>/per_entry.csv (arm, entry, coll_any, coll_frac, coll_static_frac, coll_dyn_frac) + summary.json.
GT (`ref`) 도 같은 식으로 잰다 — 뱅크가 collision 게이트를 통과시킨 궤적이라 거의 0 이어야 하고, 아니면 좌표가 틀린 것.
env: vista4d.  예) python eval/pred_collision_rate.py --arm F2=<eval_dir> --arm MST=<eval_dir> --out <dir> [--workers 16]
[esdf_cache 11-05] --method esdf 는 `--esdf_cache <dir>` 로 scene 단위 격자 (occ·ESDF·free·동적 점·앵커 제거표) 를 <dir>/<video>/esdf_cache.npz
에 한 번 굽고 읽는다 (격자 범위 = scene 고정, 예측 카메라 무관). 미리 굽기: --stage build_cache --scenes <video 목록> --esdf_cache <dir>.
"""
import argparse
import csv
import json
import os
import os.path as osp
import sys
from collections import defaultdict
from glob import glob
from multiprocessing import Pool

import numpy as np

HERE = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), "latentcam", "scripts", "eval"))
import evsrc  # noqa: E402  [11-14 nolink] <d>/evsrc.json 이 있으면 pred·ref·caption 을 다른 폴더에서 (없으면 예전 그대로)
EVAL_DATA = "/data1/cympyc1785/LatentCamVid/DATA/DynPose-100K"
GRAPH = osp.join(HERE, "out_dynpose")
GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])
ARGS = None


def load_c2w(p):
    if isinstance(p, tuple):   # [R627] (target_poses.npz, key) — 코퍼스 GT 를 eval 폴더 없이 직접 (OpenCV w2c → c2w)
        z = np.load(p[0], allow_pickle=True); keys = [str(k) for k in z["keys"]]
        return np.linalg.inv(np.asarray(z["extrinsics"][keys.index(p[1])], dtype=np.float64))
    return np.array([f["transform_matrix"] for f in json.load(open(p))["frames"]], dtype=np.float64) @ GL2CV


def scene_job(job):
    """한 씬의 모든 (arm, entry) 를 잰다 — depth 를 한 번만 읽는다."""
    video, items = job
    return scene_rows(video, items)


def scene_needs_recon():
    """[R879] 지금 ARGS 로 scene_rows 가 recon 을 읽는가 (esdf 캐시 경로만 안 읽는다)."""
    return not (ARGS.method == "esdf" and ARGS.esdf_cache)


def scene_rows(video, items, recon=None):
    """scene_job 본체. [R879] `recon` = 호출자가 이미 읽은 `load_recon_and_seg` 결과 (eval/scene_score.py 가 SiF 와 공유).
    None (기본) 이면 예전처럼 여기서 읽는다."""
    if ARGS.method == "esdf" and ARGS.esdf_cache:    # [esdf_cache 11-05] scene 단위 ESDF 캐시 (기본 끔 = 아래 경로 그대로)
        return esdf_scene_cached(video, items)
    from lbm.gates import behind_profile
    from scene_graph.io import import_vista4d
    v4 = import_vista4d(ARGS.vista4d_root)
    try:
        if recon is None:
            recon = v4["load_recon_and_seg"](osp.join(ARGS.eval_data, "eval_data", "recon_and_seg", video))
        S = float(json.load(open(osp.join(ARGS.graph_root, video, "scene_graph.json")))["scale"]["S"])
    except Exception as e:      # noqa: BLE001 — 씬 하나가 없으면 그 씬만 빠진다
        return [{"arm": a, "entry": n, "error": str(e)[:80]} for a, n, _ in items]
    K = np.asarray(recon["intrinsics"], dtype=np.float64)
    if K.ndim == 2:            # (N,4) fx fy cx cy → (N,3,3)
        K = np.stack([np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]]) for k in K])
    out = []
    if ARGS.method == "knn":
        return knn_scene(recon, K, S, [(a, n, load_c2w(p)) for a, n, p in items])
    if ARGS.method == "mesh":                        # [R878] TRUMANS GT mesh 판 (기본 shell 경로와 무관)
        return mesh_scene(video, recon, S, items)
    if ARGS.method == "esdf":
        trajs = [(a, n, load_c2w(p)) for a, n, p in items]
        if ARGS.all_static or ARGS.exclude_subject:    # [R803] 기본 둘 다 끔 = 아래 esdf_scene 그대로
            return esdf_scene_r803(recon, K, S, trajs, video)
        return esdf_scene(recon, K, S, trajs)
    for arm, name, path in items:
        poses = load_c2w(path)
        bad, worst, ch = behind_profile(poses, recon["depths"], K=K, cam_c2w=recon["cam_c2w"],
                                        sky_mask=recon["sky_mask"], scale=S, frames=list(range(len(recon["cam_c2w"]))),
                                        margin_frac=ARGS.margin_frac, clear_frac=0.0, radius_px=0,
                                        dynamic_mask=recon["dynamic_mask"].astype(bool), time_match=True, detail=True,
                                        min_zcam_frac=ARGS.min_zcam_frac)
        T = len(poses)
        out.append({"arm": arm, "entry": name, "coll_any": float(bad > 0), "coll_frac": bad / T,
                    "coll_static_frac": ch["static"]["frames"] / T, "coll_dyn_frac": ch["dynamic"]["frames"] / T})
    return out


def mesh_scene(video, recon, S, items):
    """[R878] TRUMANS GT mesh 충돌 — 뱅크 `--collision_source mesh` 와 같은 함수 (`lbm.mesh_collision.mesh_behind_profile`,
    `sample_camera_bank._mesh_profile` 과 같은 호출: `mesh.to_blend(c2w)` · margin = margin_frac·S, 정적 = 벽 속·옆방·표면 margin 안,
    동적 = 시간이 맞는 캐릭터 mesh 프레임 한 장). 격자 = `<graph_root>/<video>/mesh_grid.npz`. 앵커는 소스 카메라로 assert (안 맞으면 그 씬 오류)."""
    from lbm.mesh_collision import MeshClearance, mesh_behind_profile
    try:
        mesh = MeshClearance(osp.join(ARGS.graph_root, video, "mesh_grid.npz"))
        mesh.assert_anchor(np.asarray(recon["cam_c2w"], dtype=np.float64), tol=ARGS.mesh_anchor_tol)
    except Exception as e:      # noqa: BLE001
        return [{"arm": a, "entry": n, "error": ("mesh: " + str(e))[:80]} for a, n, _ in items]
    out = []
    for arm, name, path in items:
        poses = load_c2w(path); T = len(poses)
        bad, _, ch = mesh_behind_profile(mesh.to_blend(poses), mesh, ARGS.margin_frac * S, detail=True)
        out.append({"arm": arm, "entry": name, "coll_any": float(bad > 0), "coll_frac": bad / T,
                    "coll_static_frac": ch["static"]["frames"] / T, "coll_dyn_frac": ch["dynamic"]["frames"] / T})
    return out


def _cloud(recon, K):
    """소스 depth → world 점 (정적: 동적·하늘 제외 전 프레임 / 동적: 프레임별), `--pix_stride` 간격."""
    D = np.asarray(recon["depths"], np.float32); T, H, W = D.shape
    sky = np.asarray(recon["sky_mask"], bool); dyn = np.asarray(recon["dynamic_mask"], bool)
    Cw = np.asarray(recon["cam_c2w"], np.float64); st = ARGS.pix_stride
    vv, uu = np.mgrid[0:H:st, 0:W:st]
    pts_s, pts_d = [], []
    for t in range(T):
        d = D[t][vv, uu]; ok = np.isfinite(d) & (d > 0) & ~sky[t][vv, uu]
        Xc = np.stack([(uu + 0.5 - K[t][0, 2]) / K[t][0, 0] * d, (vv + 0.5 - K[t][1, 2]) / K[t][1, 1] * d, d], -1)
        Xw = Xc @ Cw[t][:3, :3].T + Cw[t][:3, 3]
        dm = dyn[t][vv, uu]
        pts_s.append(Xw[ok & ~dm]); pts_d.append(Xw[ok & dm])
    P = np.concatenate(pts_s) if pts_s else np.zeros((0, 3))
    return D, sky, Cw, pts_s, pts_d, P


def knn_scene(recon, K, S, trajs, keep=None):
    """[R374] `--method knn` — esdf 와 같은 3 상태 판정을 voxel 없이. occupied = 정적 점 KD-tree 최근접 거리 < r (동적은 esdf 와 같음),
    free = 질의 카메라 중심을 소스 프레임마다 투영해 `0 < z < depth − vox_frac·S` 인 프레임이 하나라도 있거나 소스 카메라 반경 r 안,
    나머지 unknown. 격자를 안 만들고 질의 점 (궤적 49 프레임) 만 재므로 esdf 의 voxel 양자화가 없다."""
    from scipy.spatial import cKDTree
    D, sky, Cw, pts_s, pts_d, P = _cloud(recon, K); T, H, W = D.shape
    r = ARGS.radius_frac * S; vox = ARGS.vox_frac * S
    if ARGS.knn_down:                       # 점을 vox 격자 대표점 하나로 줄여 KD-tree 를 짓는다 (원본 6M 점 build 가 병목)
        def dn(q):
            if not len(q):
                return q
            ij = np.floor(q / vox).astype(np.int64); ij -= ij.min(0); n = ij.max(0) + 1
            k = np.unique((ij[:, 0] * n[1] + ij[:, 1]) * n[2] + ij[:, 2])          # 1D 키 unique (axis=0 정렬보다 훨씬 빠름)
            return (np.stack([k // (n[1] * n[2]), k // n[2] % n[1], k % n[2]], 1) + np.floor(q / vox).astype(np.int64).min(0)) * vox + vox / 2
        P = dn(P); pts_d = [dn(q) for q in pts_d]
    tree = cKDTree(P) if len(P) else None; trees = [cKDTree(p) if len(p) else None for p in pts_d]
    Dinf = np.where(np.isfinite(D) & (D > 0) & ~sky, D, np.inf); w2c = np.linalg.inv(Cw)
    out = []
    for arm, name, poses in trajs:
        Tp = len(poses); C = poses[:, :3, 3]
        ds = tree.query(C, distance_upper_bound=r)[0] if tree is not None else np.full(Tp, np.inf)
        x = np.einsum("tij,pj->tpi", w2c[:, :3, :3], C) + w2c[:, None, :3, 3]          # (T_src, Tp, 3)
        z = x[..., 2]; zc = np.maximum(z, 1e-6)
        u = np.floor(K[:, None, 0, 0] * x[..., 0] / zc + K[:, None, 0, 2]).astype(int); v_ = np.floor(K[:, None, 1, 1] * x[..., 1] / zc + K[:, None, 1, 2]).astype(int)
        ins = (z > 1e-6) & (u >= 0) & (u < W) & (v_ >= 0) & (v_ < H)
        dd = np.full(z.shape, -1.0); ti, pi = np.nonzero(ins); dd[ti, pi] = Dinf[ti, v_[ti, pi], u[ti, pi]]
        free = (ins & (z < dd - vox)).any(0)
        if ARGS.src_free:
            free |= np.linalg.norm(C[:, None] - Cw[None, :, :3, 3], axis=-1).min(1) < r
        cs = ds < r; cd = np.zeros(Tp, bool)
        for f in range(Tp):
            tr = trees[int(round(f * (T - 1) / max(Tp - 1, 1)))]
            cd[f] = tr is not None and tr.query(C[f], distance_upper_bound=r)[0] < r
        nc = cs | cd; unk = ~nc & ~free; fr = ~nc & free
        if keep is not None:                # [R439] 프레임별 판정 (esdf_scene keep 과 같은 규약)
            keep.setdefault("cls", {})[(arm, name)] = ["coll" if c else ("free" if f_ else "unk") for c, f_ in zip(nc, free)]
        _cf = {"coll_frames": " ".join(str(i) for i in np.nonzero(nc)[0])} if getattr(ARGS, "frames_col", False) else {}   # [R818] knn 도 충돌 프레임 번호
        out.append({"arm": arm, "entry": name, **_cf, "coll_any": float(nc.any()), "coll_frac": nc.mean(), "coll_static_frac": cs.mean(),
                    "coll_dyn_frac": cd.mean(), "unk_frac": unk.mean(), "unk_any": float(unk.any()), "free_frac": fr.mean(),
                    "coll_or_unk_any": float((nc | unk).any()), "vox": vox / S, "n_vox": 0, "occ_frac": 0.0, "free_vox_frac": 0.0})
    return out


def esdf_scene(recon, K, S, trajs, keep=None):
    """[R374] `--method esdf` — 4D 점구름을 voxel 로 올려 occupied / free / unknown 세 상태로 판정 (최종 평가용, shell 보다 느림).

    - occupied (정적): 동적·하늘 아닌 depth 점 (전 소스 프레임, `--pix_stride` 간격) 이 든 voxel. ESDF = 가장 가까운 occupied voxel
      까지 거리 (scipy EDT). 카메라 중심의 ESDF < `--radius_frac`·S 면 정적 충돌.
    - occupied (동적): 시간이 맞는 소스 프레임 한 장의 동적 점까지 최근접 거리 < 반경 (shell 의 time_match 와 같은 규약, KD-tree).
    - free: 소스 카메라에서 depth 점까지 쏜 ray 가 지난 voxel. ray 를 하나씩 걷는 대신 voxel 중심을 소스 프레임마다 투영해
      `0 < z_cam < depth(u,v) − voxel` 이면 free (같은 집합의 쌍대 계산, 하늘·무효 depth 픽셀은 ray 가 끝없이 free). 동적 픽셀도
      그 시각의 앞쪽 공간은 비어 있었으므로 free 증거로 쓴다.
    - `--src_free 1` (기본): 소스 카메라 중심 반경 r 안 voxel 도 free (카메라가 실제로 지나간 자리).
    - unknown: 나머지 (어느 소스 프레임에서도 표면 앞으로 보인 적 없는 곳 + 격자 밖).
    판정 순서: 충돌 (정적/동적) > free > unknown. 격자 = 정적 점 축별 1~99% 구간 ∪ 소스·예측 카메라, voxel = `--vox_frac`·S
    (축 최대 `--max_dim` 넘으면 voxel 을 키운다)."""
    import torch
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D, sky, Cw, pts_s, pts_d, P = _cloud(recon, K); T, H, W = D.shape
    cams = np.concatenate([Cw[:, :3, 3]] + [p[:, :3, 3] for _, _, p in trajs])
    r = ARGS.radius_frac * S
    lo = np.minimum(np.percentile(P, 1, 0) if len(P) else cams.min(0), cams.min(0)) - 2 * r
    hi = np.maximum(np.percentile(P, 99, 0) if len(P) else cams.max(0), cams.max(0)) + 2 * r
    vox = max(ARGS.vox_frac * S, float((hi - lo).max()) / ARGS.max_dim)
    dims = np.ceil((hi - lo) / vox).astype(int) + 1
    occ = np.zeros(dims, bool)
    ij = np.floor((P - lo) / vox).astype(int); inb = ((ij >= 0) & (ij < dims)).all(1)
    occ[tuple(ij[inb].T)] = True
    esdf = distance_transform_edt(~occ) * vox if occ.any() else np.full(dims, np.inf)
    # free: voxel 중심을 소스 프레임마다 투영 (GPU)
    g = [torch.arange(n, device=dev, dtype=torch.float32) for n in dims]
    ctr = torch.stack(torch.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3) * vox + torch.tensor(lo + vox / 2, device=dev, dtype=torch.float32)
    free = torch.zeros(len(ctr), dtype=torch.bool, device=dev)
    Dt = torch.from_numpy(np.where(np.isfinite(D) & (D > 0) & ~sky, D, np.inf)).to(dev)
    w2c = torch.from_numpy(np.linalg.inv(Cw)).float().to(dev); Kt = torch.from_numpy(K).float().to(dev)
    for t in range(T):
        for c0 in range(0, len(ctr), 1 << 22):
            x = ctr[c0:c0 + (1 << 22)] @ w2c[t, :3, :3].T + w2c[t, :3, 3]
            z = x[:, 2]; zc = z.clamp(min=1e-6)
            u = (Kt[t, 0, 0] * x[:, 0] / zc + Kt[t, 0, 2]).floor().long(); v_ = (Kt[t, 1, 1] * x[:, 1] / zc + Kt[t, 1, 2]).floor().long()
            ins = (z > 1e-6) & (u >= 0) & (u < W) & (v_ >= 0) & (v_ < H)
            dd = torch.full_like(z, -1.0); dd[ins] = Dt[t, v_[ins], u[ins]]
            free[c0:c0 + (1 << 22)] |= ins & (z < dd - vox)
    free = free.reshape(*dims).cpu().numpy()
    if ARGS.src_free:                       # 소스 카메라가 지나간 자리 (반경 r) 는 비어 있었다
        n = int(np.ceil(r / vox)); o = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        o = o[(np.linalg.norm(o, axis=1) * vox) <= r + vox / 2]
        kk = (np.floor((Cw[:, :3, 3] - lo) / vox).astype(int)[:, None] + o[None]).reshape(-1, 3)
        kk = kk[((kk >= 0) & (kk < dims)).all(1)]; free[tuple(kk.T)] = True
    free &= ~occ
    trees = [cKDTree(p) if len(p) else None for p in pts_d]
    out = []
    if keep is not None:                    # 시각화용 (viz_collision_esdf.py): 격자와 프레임별 상태
        keep.update(occ=occ, free=free, esdf=esdf, lo=lo, vox=vox, r=r, cls={})
    for arm, name, poses in trajs:
        Tp = len(poses); cs = cd = unk = fr = 0; cs_m = []; unk_m = []; cls = []
        for f in range(Tp):
            c = poses[f][:3, 3]; k = np.floor((c - lo) / vox).astype(int); ing = bool(((k >= 0) & (k < dims)).all())
            s_hit = ing and esdf[tuple(k)] < r
            tr = trees[int(round(f * (T - 1) / max(Tp - 1, 1)))]
            d_hit = tr is not None and tr.query(c, distance_upper_bound=r)[0] < r
            cs += s_hit; cd += d_hit
            cls.append("coll" if (s_hit or d_hit) else ("free" if ing and free[tuple(k)] else "unk"))
            if not (s_hit or d_hit):
                if ing and free[tuple(k)]:
                    fr += 1
                else:
                    unk += 1; unk_m.append(f)
            cs_m.append(s_hit or d_hit)
        nc = sum(cs_m); _cf = {"coll_frames": " ".join(str(i) for i, h in enumerate(cs_m) if h),
                               "unk_frames": " ".join(map(str, unk_m))} if getattr(ARGS, "frames_col", False) else {}   # [R818] · [R1107] unknown (관측 안 된 곳 = 벽·바닥 속 / 장면 밖) 프레임도
        if keep is not None:
            keep["cls"][(arm, name)] = cls
        out.append({"arm": arm, "entry": name, **_cf, "coll_any": float(nc > 0), "coll_frac": nc / Tp, "coll_static_frac": cs / Tp,
                    "coll_dyn_frac": cd / Tp, "unk_frac": unk / Tp, "unk_any": float(unk > 0), "free_frac": fr / Tp,
                    "coll_or_unk_any": float(nc + unk > 0), "vox": vox / S, "n_vox": int(np.prod(dims)),
                    "occ_frac": float(occ.mean()), "free_vox_frac": float(free.mean())})
    return out


def _anchor_of(video, name):
    """[R803] entry (dynpose_<video>_<key>) 의 앵커 노드 id = 코퍼스 prompts_v2.json variant_id 앞머리."""
    key = name.rsplit("_", 1)[1]
    pr = json.load(open(osp.join(ARGS.corpus, "dynpose", video, "da3", ARGS.prompts_name)))
    return str(pr[key]["variant_id"]).split("__")[0]


def _subject_masks(video, aid, T, H, W):
    """[R803] 앵커 노드 mask (T,H,W) — viz/subject_find_overlay.gt_masks 규칙 (merged_from 포함, R713) 과 같은 식."""
    import cv2
    node = {n["id"]: n for n in json.load(open(osp.join(ARGS.graph_root, video, "scene_graph.json")))["nodes"]}[aid]
    sub = "seg_instances" if aid.startswith("dyn") else "seg_instances_static"
    root = osp.join(ARGS.eval_data, "eval_data", sub, video)
    meta = json.load(open(osp.join(root, "meta.json"))); mz = np.load(osp.join(root, "masks.npz"))
    ids = {node.get("track_id")} | {int(t.split("#")[1]) for t in (node.get("merged_from") or []) if isinstance(t, str) and t.split("#")[0] == node["kind"] and t.split("#")[-1].isdigit()} \
        | {t for t in (node.get("merged_from") or []) if isinstance(t, int)}
    M = np.zeros((T, H, W), bool)
    for f in range(min(T, len(meta["frames"]))):
        k = [i for i, b in enumerate(meta["frames"][f]) if b.get("id") in ids]
        if k:
            m = np.unpackbits(mz[f"{f:05d}"][k], axis=-1, count=meta["width"]).astype(bool).any(0)
            if m.shape != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            if ARGS.subject_dilate > 0:
                m = cv2.dilate(m.astype(np.uint8), np.ones((2 * ARGS.subject_dilate + 1,) * 2, np.uint8)).astype(bool)
            M[f] = m
    return M


def esdf_scene_r803(recon, K, S, trajs, video):
    """[R803] `--all_static` / `--exclude_subject` 판 esdf (esdf_scene 과 같은 occupied/free/unknown 판정).

    - `--all_static`: 동적 mask 픽셀 depth 점도 (전 소스 프레임) 정적 occupied 에 넣는다 (49 프레임 합집합), 동적 KD-tree 판정은 끈다.
    - `--exclude_subject`: entry 의 앵커 노드 mask 픽셀을 occupied (와 동적 KD-tree) 에서 뺀다 — 카메라가 subject 에 닿는 것은 세지 않는다.
    격자 (lo/hi/vox) 와 free 투영은 씬마다 한 번 (격자 범위 = 앵커를 빼기 전 점), occupied/EDT 는 앵커별로 캐시해 같은 앵커 entry 끼리 공유."""
    import torch
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = np.asarray(recon["depths"], np.float32); T, H, W = D.shape
    sky = np.asarray(recon["sky_mask"], bool); dyn = np.asarray(recon["dynamic_mask"], bool)
    Cw = np.asarray(recon["cam_c2w"], np.float64); st = ARGS.pix_stride
    vv, uu = np.mgrid[0:H:st, 0:W:st]
    Xs, OK, DM = [], [], []
    for t in range(T):                       # _cloud 와 같은 역투영 (점마다 픽셀 위치를 기억해 앵커 mask 로 거른다)
        d = D[t][vv, uu]; ok = np.isfinite(d) & (d > 0) & ~sky[t][vv, uu]
        Xc = np.stack([(uu + 0.5 - K[t][0, 2]) / K[t][0, 0] * d, (vv + 0.5 - K[t][1, 2]) / K[t][1, 1] * d, d], -1)
        Xs.append(Xc @ Cw[t][:3, :3].T + Cw[t][:3, 3]); OK.append(ok); DM.append(dyn[t][vv, uu])

    def clouds(sm):                          # sm: 앵커 mask (T,H,W) 또는 None → (정적 점, 프레임별 동적 점)
        ps, pd = [], []
        for t in range(T):
            ok = OK[t] & ~sm[t][vv, uu] if sm is not None else OK[t]
            if ARGS.all_static:
                ps.append(Xs[t][ok]); pd.append(np.zeros((0, 3)))
            else:
                ps.append(Xs[t][ok & ~DM[t]]); pd.append(Xs[t][ok & DM[t]])
        return (np.concatenate(ps) if ps else np.zeros((0, 3))), pd

    P0, _ = clouds(None)
    cams = np.concatenate([Cw[:, :3, 3]] + [p[:, :3, 3] for _, _, p in trajs])
    r = ARGS.radius_frac * S
    lo = np.minimum(np.percentile(P0, 1, 0) if len(P0) else cams.min(0), cams.min(0)) - 2 * r
    hi = np.maximum(np.percentile(P0, 99, 0) if len(P0) else cams.max(0), cams.max(0)) + 2 * r
    vox = max(ARGS.vox_frac * S, float((hi - lo).max()) / ARGS.max_dim)
    dims = np.ceil((hi - lo) / vox).astype(int) + 1
    g = [torch.arange(n, device=dev, dtype=torch.float32) for n in dims]
    ctr = torch.stack(torch.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3) * vox + torch.tensor(lo + vox / 2, device=dev, dtype=torch.float32)
    free0 = torch.zeros(len(ctr), dtype=torch.bool, device=dev)
    Dt = torch.from_numpy(np.where(np.isfinite(D) & (D > 0) & ~sky, D, np.inf)).to(dev)
    w2c = torch.from_numpy(np.linalg.inv(Cw)).float().to(dev); Kt = torch.from_numpy(K).float().to(dev)
    for t in range(T):
        for c0 in range(0, len(ctr), 1 << 22):
            x = ctr[c0:c0 + (1 << 22)] @ w2c[t, :3, :3].T + w2c[t, :3, 3]
            z = x[:, 2]; zc = z.clamp(min=1e-6)
            u = (Kt[t, 0, 0] * x[:, 0] / zc + Kt[t, 0, 2]).floor().long(); v_ = (Kt[t, 1, 1] * x[:, 1] / zc + Kt[t, 1, 2]).floor().long()
            ins = (z > 1e-6) & (u >= 0) & (u < W) & (v_ >= 0) & (v_ < H)
            dd = torch.full_like(z, -1.0); dd[ins] = Dt[t, v_[ins], u[ins]]
            free0[c0:c0 + (1 << 22)] |= ins & (z < dd - vox)
    free0 = free0.reshape(*dims).cpu().numpy(); del ctr
    if ARGS.src_free:
        n = int(np.ceil(r / vox)); o = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        o = o[(np.linalg.norm(o, axis=1) * vox) <= r + vox / 2]
        kk = (np.floor((Cw[:, :3, 3] - lo) / vox).astype(int)[:, None] + o[None]).reshape(-1, 3)
        kk = kk[((kk >= 0) & (kk < dims)).all(1)]; free0[tuple(kk.T)] = True
    cache = {}

    def grid(aid):                           # 앵커별 occupied / ESDF / free / 동적 KD-tree (캐시)
        if aid not in cache:
            sm = _subject_masks(video, aid, T, H, W) if aid is not None else None
            P, pd = clouds(sm)
            occ = np.zeros(dims, bool)
            ij = np.floor((P - lo) / vox).astype(int); inb = ((ij >= 0) & (ij < dims)).all(1)
            occ[tuple(ij[inb].T)] = True
            esdf = distance_transform_edt(~occ) * vox if occ.any() else np.full(dims, np.inf)
            cache[aid] = (occ, esdf, free0 & ~occ, [cKDTree(p) if len(p) else None for p in pd], float(sm.any(axis=(1, 2)).mean()) if sm is not None else float("nan"))
        return cache[aid]
    out = []
    for arm, name, poses in trajs:
        try:
            aid = _anchor_of(video, name) if ARGS.exclude_subject else None
            occ, esdf, free, trees, sub_cov = grid(aid)
        except Exception as e:  # noqa: BLE001 — 앵커 mask 를 못 찾으면 그 entry 만 빠진다
            out.append({"arm": arm, "entry": name, "error": f"r803 {type(e).__name__}: {str(e)[:60]}"}); continue
        Tp = len(poses); cs = cd = unk = fr = 0; cs_m = []; unk_m = []
        for f in range(Tp):
            c = poses[f][:3, 3]; k = np.floor((c - lo) / vox).astype(int); ing = bool(((k >= 0) & (k < dims)).all())
            s_hit = ing and esdf[tuple(k)] < r
            tr = trees[int(round(f * (T - 1) / max(Tp - 1, 1)))]
            d_hit = tr is not None and tr.query(c, distance_upper_bound=r)[0] < r
            cs += s_hit; cd += d_hit
            if not (s_hit or d_hit):
                if ing and free[tuple(k)]:
                    fr += 1
                else:
                    unk += 1; unk_m.append(f)
            cs_m.append(s_hit or d_hit)
        nc = sum(cs_m); _cf = {"coll_frames": " ".join(str(i) for i, h in enumerate(cs_m) if h),
                               "unk_frames": " ".join(map(str, unk_m))} if getattr(ARGS, "frames_col", False) else {}   # [R818] · [R1107] unknown (관측 안 된 곳 = 벽·바닥 속 / 장면 밖) 프레임도
        out.append({"arm": arm, "entry": name, **_cf, "coll_any": float(nc > 0), "coll_frac": nc / Tp, "coll_static_frac": cs / Tp,
                    "coll_dyn_frac": cd / Tp, "unk_frac": unk / Tp, "unk_any": float(unk > 0), "free_frac": fr / Tp,
                    "coll_or_unk_any": float(nc + unk > 0), "vox": vox / S, "n_vox": int(np.prod(dims)),
                    "occ_frac": float(occ.mean()), "free_vox_frac": float(free.mean()), "anchor": aid or "", "subj_frame_cov": sub_cov})
    return out


CACHE_VERSION = 1
CACHE_PARAMS = ("vox_frac", "radius_frac", "max_dim", "pix_stride", "src_free", "cache_margin_frac", "cache_dyn_div", "subject_dilate", "prompts_name")


def _cache_path(video):
    return osp.join(ARGS.esdf_cache, video, ARGS.cache_name)


def _load_scene(video):
    """recon · K (N,3,3) · S — scene_job 과 같은 읽기."""
    from scene_graph.io import import_vista4d
    v4 = import_vista4d(ARGS.vista4d_root)
    recon = v4["load_recon_and_seg"](osp.join(ARGS.eval_data, "eval_data", "recon_and_seg", video))
    S = float(json.load(open(osp.join(ARGS.graph_root, video, "scene_graph.json")))["scale"]["S"])
    K = np.asarray(recon["intrinsics"], dtype=np.float64)
    if K.ndim == 2:
        K = np.stack([np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]]) for k in K])
    return recon, K, S


def _video_anchors(video):
    """코퍼스 prompts 의 앵커 노드 id 전부 (= _anchor_of 가 낼 수 있는 값). 파일이 없으면 빈 목록."""
    p = osp.join(ARGS.corpus, "dynpose", video, "da3", ARGS.prompts_name)
    if not osp.exists(p):
        return []
    return sorted({str(v["variant_id"]).split("__")[0] for v in json.load(open(p)).values() if isinstance(v, dict) and "variant_id" in v})


def _free_proj(D, sky, Cw, K, lo, vox, dims):
    """esdf_scene 의 free 투영과 같은 식 (voxel 중심을 소스 프레임마다 투영, GPU)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T, H, W = D.shape
    g = [torch.arange(n, device=dev, dtype=torch.float32) for n in dims]
    ctr = torch.stack(torch.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3) * vox + torch.tensor(lo + vox / 2, device=dev, dtype=torch.float32)
    free = torch.zeros(len(ctr), dtype=torch.bool, device=dev)
    Dt = torch.from_numpy(np.where(np.isfinite(D) & (D > 0) & ~sky, D, np.inf)).to(dev)
    w2c = torch.from_numpy(np.linalg.inv(Cw)).float().to(dev); Kt = torch.from_numpy(K).float().to(dev)
    for t in range(T):
        for c0 in range(0, len(ctr), 1 << 22):
            x = ctr[c0:c0 + (1 << 22)] @ w2c[t, :3, :3].T + w2c[t, :3, 3]
            z = x[:, 2]; zc = z.clamp(min=1e-6)
            u = (Kt[t, 0, 0] * x[:, 0] / zc + Kt[t, 0, 2]).floor().long(); v_ = (Kt[t, 1, 1] * x[:, 1] / zc + Kt[t, 1, 2]).floor().long()
            ins = (z > 1e-6) & (u >= 0) & (u < W) & (v_ >= 0) & (v_ < H)
            dd = torch.full_like(z, -1.0); dd[ins] = Dt[t, v_[ins], u[ins]]
            free[c0:c0 + (1 << 22)] |= ins & (z < dd - vox)
    return free.reshape(*dims).cpu().numpy()


class _SceneCtx:
    """캐시 굽기용 점 문맥 — esdf_scene_r803 과 같은 역투영. 점마다 flat voxel 인덱스 (격자 밖 −1) 를 한 번 계산해 둔다."""

    def __init__(self, video, recon, K, S, lo, vox, dims):
        self.video, self.lo, self.vox, self.dims = video, lo, vox, dims
        D = np.asarray(recon["depths"], np.float32); self.T, self.H, self.W = D.shape
        sky = np.asarray(recon["sky_mask"], bool); dyn = np.asarray(recon["dynamic_mask"], bool)
        Cw = np.asarray(recon["cam_c2w"], np.float64); st = ARGS.pix_stride
        self.vv, self.uu = vv, uu = np.mgrid[0:self.H:st, 0:self.W:st]
        self.X, self.OK, self.DM = [], [], []
        for t in range(self.T):
            d = D[t][vv, uu]; ok = np.isfinite(d) & (d > 0) & ~sky[t][vv, uu]
            Xc = np.stack([(uu + 0.5 - K[t][0, 2]) / K[t][0, 0] * d, (vv + 0.5 - K[t][1, 2]) / K[t][1, 1] * d, d], -1)
            self.X.append(Xc @ Cw[t][:3, :3].T + Cw[t][:3, 3]); self.OK.append(ok); self.DM.append(dyn[t][vv, uu])

    def flat(self, P):
        ij = np.floor((P - self.lo) / self.vox).astype(int); inb = ((ij >= 0) & (ij < self.dims)).all(1)
        return np.ravel_multi_index(tuple(ij[inb].T), tuple(self.dims))

    def occ(self, sm=None, all_static=False):
        o = np.zeros(int(np.prod(self.dims)), bool)
        for t in range(self.T):
            m = self.OK[t] & ~sm[t][self.vv, self.uu] if sm is not None else self.OK[t]
            if not all_static:
                m = m & ~self.DM[t]
            o[self.flat(self.X[t][m])] = True
        return o.reshape(self.dims)

    def dyn(self, q):
        """프레임별 동적 점 → 저장값. q > 0 이면 프레임마다 q 격자 칸으로 묶어 (칸 정수 좌표, lo 기준) 중복 제거, q = 0 이면 점 그대로
        (float32). self.dinv = 점마다 저장 행 번호 (앵커 제거표 계산용)."""
        out, cnt, inv = [], [], []; base = 0
        for t in range(self.T):
            X = self.X[t][self.OK[t] & self.DM[t]]
            if q > 0 and len(X):
                ij = np.floor((X - self.lo) / q).astype(np.int64); mn = ij.min(0); n = ij.max(0) - mn + 1
                uk, iv = np.unique(np.ravel_multi_index(tuple((ij - mn).T), tuple(n)), return_inverse=True)
                out.append(np.stack(np.unravel_index(uk, tuple(n)), 1) + mn); inv.append(base + iv.ravel())
            else:
                out.append(X if q <= 0 else np.zeros((0, 3), np.int64)); inv.append(base + np.arange(len(X)))
            cnt.append(len(out[-1])); base += cnt[-1]
        self.dinv = np.concatenate(inv) if inv else np.zeros(0, int); self.ndyn = base
        P = np.concatenate(out) if out else np.zeros((0, 3))
        if q > 0:
            P = P.astype(np.int16) if len(P) == 0 or np.abs(P).max() < 32767 else P.astype(np.int32)
        else:
            P = P.astype(np.float32)
        return P, np.asarray(cnt, np.int32)

    def anchor(self, aid, occ_b, occ_as):
        """앵커 하나: base · all_static 판에서 빠지는 occupied voxel (flat) · 빠지는 동적 저장 행 (앵커 점만 든 칸) · 프레임 coverage.
        self.dyn() 을 먼저 불러 둬야 한다."""
        sm = _subject_masks(self.video, aid, self.T, self.H, self.W)
        rm_b = np.flatnonzero(occ_b & ~self.occ(sm)).astype(np.int32)
        rm_as = np.flatnonzero(occ_as & ~self.occ(sm, all_static=True)).astype(np.int32)
        pa = np.concatenate([sm[t][self.vv, self.uu][self.OK[t] & self.DM[t]] for t in range(self.T)]) if self.T else np.zeros(0, bool)
        keep_n = np.bincount(self.dinv, weights=(~pa).astype(np.float64), minlength=self.ndyn)
        hit_n = np.bincount(self.dinv, weights=pa.astype(np.float64), minlength=self.ndyn)
        drm = np.flatnonzero((keep_n == 0) & (hit_n > 0)).astype(np.int32)     # 앵커 점만 든 행 (q = 0 이면 앵커 점 그대로)
        return rm_b, rm_as, drm, float(sm.any(axis=(1, 2)).mean())


def _build_esdf_cache(video, anchors=None):
    """[esdf_cache 11-05] scene 하나의 ESDF 캐시를 만든다 (dict). 격자 = 정적 점 축별 1~99% ∪ 소스 카메라 ∪ 여유
    max(`--cache_margin_frac`·S, 2r) — 예측 카메라를 넣지 않아 arm 과 무관하게 scene 마다 고정."""
    import time
    from scipy.ndimage import distance_transform_edt
    t0 = time.time()
    recon, K, S = _load_scene(video)
    t_load = time.time() - t0
    Cw = np.asarray(recon["cam_c2w"], np.float64); r = ARGS.radius_frac * S
    tmp = _SceneCtx(video, recon, K, S, np.zeros(3), 1.0, np.ones(3, int))
    P = np.concatenate([tmp.X[t][tmp.OK[t] & ~tmp.DM[t]] for t in range(tmp.T)]) if tmp.T else np.zeros((0, 3))
    cams = Cw[:, :3, 3]; m = max(ARGS.cache_margin_frac * S, 2 * r)
    lo = np.minimum(np.percentile(P, 1, 0) if len(P) else cams.min(0), cams.min(0)) - m
    hi = np.maximum(np.percentile(P, 99, 0) if len(P) else cams.max(0), cams.max(0)) + m
    vox = max(ARGS.vox_frac * S, float((hi - lo).max()) / ARGS.max_dim)
    dims = np.ceil((hi - lo) / vox).astype(int) + 1
    ctx = tmp; ctx.lo, ctx.vox, ctx.dims = lo, vox, dims
    D = np.asarray(recon["depths"], np.float32); sky = np.asarray(recon["sky_mask"], bool)
    free0 = _free_proj(D, sky, Cw, K, lo, vox, dims)
    if ARGS.src_free:                       # esdf_scene 과 같은 소스 카메라 반경 r free
        n = int(np.ceil(r / vox)); o = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        o = o[(np.linalg.norm(o, axis=1) * vox) <= r + vox / 2]
        kk = (np.floor((Cw[:, :3, 3] - lo) / vox).astype(int)[:, None] + o[None]).reshape(-1, 3)
        kk = kk[((kk >= 0) & (kk < dims)).all(1)]; free0[tuple(kk.T)] = True
    occ_b = ctx.occ(); occ_as = ctx.occ(all_static=True)
    edt = lambda o: distance_transform_edt(~o).astype(np.float16) if o.any() else np.full(dims, np.inf, np.float16)   # voxel 단위
    dq = ARGS.radius_frac * S / ARGS.cache_dyn_div if ARGS.cache_dyn_div > 0 else 0.0
    dpts, dcnt = ctx.dyn(dq)
    out = {"lo": lo, "vox": np.float64(vox), "dims": dims.astype(np.int64), "r": np.float64(r), "S": np.float64(S),
           "occ": np.packbits(occ_b.ravel()), "esdf": edt(occ_b), "free0": np.packbits(free0.ravel()),
           "occ_as": np.packbits(occ_as.ravel()), "esdf_as": edt(occ_as),
           "dyn_pts": dpts, "dyn_cnt": dcnt, "dyn_q": np.float64(dq)}
    anchors = _video_anchors(video) if anchors is None else anchors
    a_ok, a_err = [], {}
    for aid in anchors:
        try:
            rb, ras, drm, cov = ctx.anchor(aid, occ_b, occ_as)
        except Exception as e:  # noqa: BLE001 — esdf_scene_r803 과 같은 오류 문구로 평가 때 그 entry 만 빠진다
            a_err[aid] = f"r803 {type(e).__name__}: {str(e)[:60]}"; continue
        out[f"rm__{aid}"], out[f"rmas__{aid}"], out[f"drm__{aid}"], out[f"cov__{aid}"] = rb, ras, drm, np.float64(cov)
        a_ok.append(aid)
    meta = {"version": CACHE_VERSION, **{k: getattr(ARGS, k) for k in CACHE_PARAMS}, "anchors": a_ok, "anchor_err": a_err,
            "T": ctx.T, "H": ctx.H, "W": ctx.W, "load_sec": round(t_load, 2), "build_sec": round(time.time() - t0, 2)}
    out["meta"] = np.array(json.dumps(meta))
    return out


def _save_cache(video, c):
    p = _cache_path(video); os.makedirs(osp.dirname(p), exist_ok=True)
    tmpp = f"{p[:-4]}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmpp, **c); os.replace(tmpp, p)       # 원자적 교체 (같은 scene 을 동시에 구워도 반쯤 쓴 파일이 안 남는다)


def _read_cache(video):
    """캐시 dict (packbits 풀기) — 없으면 `--cache_build_missing` 일 때 굽고 쓴다. 인자 불일치는 오류."""
    p = _cache_path(video)
    if not osp.exists(p):
        if not ARGS.cache_build_missing:
            raise FileNotFoundError(f"esdf_cache 없음 {p}")
        c = _build_esdf_cache(video); _save_cache(video, c)
    else:
        z = np.load(p); c = {k: z[k] for k in z.files}
    meta = json.loads(str(c["meta"]))
    bad = [k for k in CACHE_PARAMS if meta.get(k) != getattr(ARGS, k)]
    if meta.get("version") != CACHE_VERSION or bad:
        raise ValueError(f"esdf_cache 인자 불일치 {bad or 'version'}")
    dims = tuple(int(x) for x in c["dims"]); n = int(np.prod(dims))
    for k in ("occ", "free0", "occ_as"):
        c[k] = np.unpackbits(c[k], count=n).astype(bool).reshape(dims)
    c["meta"] = meta
    return c


def esdf_scene_cached(video, items):
    """[esdf_cache 11-05] `--esdf_cache` — 캐시된 scene 격자로 esdf_scene / esdf_scene_r803 과 같은 판정·같은 열.
    차이는 격자 범위 하나 (예측 카메라를 안 넣고 scene 마다 고정 → 격자 밖 카메라는 지금처럼 unknown)."""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    try:
        c = _read_cache(video)
    except Exception as e:      # noqa: BLE001 — scene_job 과 같이 그 씬만 빠진다
        return [{"arm": a, "entry": n, "error": str(e)[:80]} for a, n, _ in items]
    trajs = [(a, n, load_c2w(p)) for a, n, p in items]
    lo, vox, r, S = c["lo"], float(c["vox"]), float(c["r"]), float(c["S"]); dims = np.asarray(c["dims"])
    meta = c["meta"]; T = int(meta["T"]); r803 = ARGS.all_static or ARGS.exclude_subject
    occ0, esdf0 = (c["occ_as"], c["esdf_as"]) if ARGS.all_static else (c["occ"], c["esdf"])
    dq = float(c["dyn_q"]); dP = c["dyn_pts"].astype(np.float64)
    dP = (dP + 0.5) * dq + lo if dq > 0 else dP                # q 칸 중심 (q = 0 이면 점 그대로)
    dsplit = np.split(dP, np.cumsum(c["dyn_cnt"])[:-1])
    lazy = {}
    grids = {}

    def grid(aid):
        if aid in grids:
            return grids[aid]
        if aid is None:
            occ, esdf = occ0, esdf0.astype(np.float64) * vox
            drm, cov = np.zeros(0, int), float("nan")
        else:
            if aid in meta["anchor_err"]:
                raise RuntimeError(meta["anchor_err"][aid])
            if f"rm__{aid}" in c:
                rb, ras, drm, cov = c[f"rm__{aid}"], c[f"rmas__{aid}"], c[f"drm__{aid}"], float(c[f"cov__{aid}"])
            else:                               # 캐시에 없는 앵커 (prompts 밖) — recon 을 읽어 그 앵커만 계산 (캐시는 안 고친다)
                if "ctx" not in lazy:
                    recon, K, _ = _load_scene(video)
                    lazy["ctx"] = _SceneCtx(video, recon, K, S, lo, vox, dims); lazy["ctx"].dyn(dq)
                rb, ras, drm, cov = lazy["ctx"].anchor(aid, c["occ"], c["occ_as"])
            occ = occ0.copy(); occ.flat[ras if ARGS.all_static else rb] = False
            esdf = distance_transform_edt(~occ) * vox if occ.any() else np.full(dims, np.inf)
        free = c["free0"] & ~occ
        if ARGS.all_static:
            trees = [None] * T
        else:
            keep = np.ones(len(c["dyn_pts"]), bool); keep[drm] = False
            ks = np.split(keep, np.cumsum(c["dyn_cnt"])[:-1])
            trees = [cKDTree(p[k]) if k.any() else None for p, k in zip(dsplit, ks)]
        grids[aid] = (occ, esdf, free, trees, cov)
        return grids[aid]
    out = []
    for arm, name, poses in trajs:
        try:
            aid = _anchor_of(video, name) if ARGS.exclude_subject else None
            occ, esdf, free, trees, sub_cov = grid(aid)
        except Exception as e:  # noqa: BLE001
            out.append({"arm": arm, "entry": name, "error": f"r803 {type(e).__name__}: {str(e)[:60]}" if not str(e).startswith("r803") else str(e)}); continue
        Tp = len(poses); cs = cd = unk = fr = 0; cs_m = []; unk_m = []
        for f in range(Tp):
            cc = poses[f][:3, 3]; k = np.floor((cc - lo) / vox).astype(int); ing = bool(((k >= 0) & (k < dims)).all())
            s_hit = ing and esdf[tuple(k)] < r
            tr = trees[int(round(f * (T - 1) / max(Tp - 1, 1)))]
            d_hit = tr is not None and tr.query(cc, distance_upper_bound=r)[0] < r
            cs += s_hit; cd += d_hit
            if not (s_hit or d_hit):
                if ing and free[tuple(k)]:
                    fr += 1
                else:
                    unk += 1; unk_m.append(f)
            cs_m.append(s_hit or d_hit)
        nc = sum(cs_m); _cf = {"coll_frames": " ".join(str(i) for i, h in enumerate(cs_m) if h),
                               "unk_frames": " ".join(map(str, unk_m))} if getattr(ARGS, "frames_col", False) else {}   # [R818] · [R1107] unknown (관측 안 된 곳 = 벽·바닥 속 / 장면 밖) 프레임도
        row = {"arm": arm, "entry": name, **_cf, "coll_any": float(nc > 0), "coll_frac": nc / Tp, "coll_static_frac": cs / Tp,
               "coll_dyn_frac": cd / Tp, "unk_frac": unk / Tp, "unk_any": float(unk > 0), "free_frac": fr / Tp,
               "coll_or_unk_any": float(nc + unk > 0), "vox": vox / S, "n_vox": int(np.prod(dims)),
               "occ_frac": float(occ.mean()), "free_vox_frac": float(free.mean())}
        if r803:
            row.update(anchor=aid or "", subj_frame_cov=sub_cov)
        out.append(row)
    return out


def build_cache_job(video):
    """`--stage build_cache` 한 scene — 이미 있으면 건너뛴다."""
    import time
    p = _cache_path(video)
    if osp.exists(p) and not ARGS.cache_overwrite:
        return video, "skip", 0.0, 0.0
    t0 = time.time()
    try:
        c = _build_esdf_cache(video); _save_cache(video, c)
    except Exception as e:  # noqa: BLE001
        return video, f"error {type(e).__name__}: {str(e)[:80]}", time.time() - t0, 0.0
    return video, "ok", time.time() - t0, osp.getsize(p) / 2 ** 20


def build_cache_main():
    vids = [l.strip() for l in open(ARGS.scenes) if l.strip()]
    os.makedirs(ARGS.out, exist_ok=True)
    n = {"ok": 0, "skip": 0, "error": 0}; secs, mbs = [], []
    with Pool(ARGS.workers) as pool, open(osp.join(ARGS.out, "build_cache.tsv"), "a") as f:
        for i, (v, st, sec, mb) in enumerate(pool.imap_unordered(build_cache_job, vids)):
            key = st.split()[0]; n[key] += 1
            if key == "ok":
                secs.append(sec); mbs.append(mb)
            f.write(f"{v}\t{st}\t{sec:.1f}\t{mb:.2f}\n"); f.flush()
            if key == "error":
                print(f"[error] {v} {st}", flush=True)
            if i % 50 == 0:
                print(f"[{i + 1}/{len(vids)}] {n}", flush=True)
    print("build_cache", json.dumps({**n, "sec_mean": float(np.mean(secs)) if secs else None,
                                     "mb_mean": float(np.mean(mbs)) if mbs else None, "mb_sum": float(np.sum(mbs))}), flush=True)


def build_parser():
    """CLI 인자 정의 ([R879] eval/scene_score.py 가 같은 기본값으로 ARGS 를 만들려고 main 에서 떼어냄)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", default=[])              # label=<eval_dir>
    ap.add_argument("--corpus_segs", default=None)                     # [R627] <corpus>/<seg list> (dynpose/<v>/<key>) 의 GT 만 잰다 (train 포함, eval 폴더 불필요)
    ap.add_argument("--corpus", default="/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_all")
    ap.add_argument("--target_poses_name", default="target_poses.npz")   # [R718] --corpus_segs 의 GT 파일 (재구축 판 target_poses_ra.npz)
    ap.add_argument("--out", required=True)
    ap.add_argument("--entries", default=None)                         # 파일: data_name 목록 (기본 전부)
    ap.add_argument("--gt_from", default=None)                         # GT 를 잴 arm 라벨 (기본 첫 arm)
    ap.add_argument("--eval_data", default=EVAL_DATA)
    ap.add_argument("--graph_root", default=GRAPH)
    ap.add_argument("--vista4d_root", default=osp.join(osp.dirname(osp.dirname(HERE)), "..", "video_generation", "models", "Vista4D"))   # [12-02] repo 상대
    ap.add_argument("--name_prefix", default="dynpose")
    ap.add_argument("--margin_frac", type=float, default=0.02)         # 뱅크 --behind_margin_frac 기본
    ap.add_argument("--min_zcam_frac", type=float, default=0.02)       # 뱅크 --behind_min_zcam
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--method", default="shell", choices=["shell", "esdf", "knn", "mesh"])   # [R374] shell = 기존 depth shell (빠름, val 용)
    ap.add_argument("--vox_frac", type=float, default=0.02)            # esdf: voxel 크기 / S
    ap.add_argument("--radius_frac", type=float, default=0.02)         # esdf: 카메라 반경 / S (= shell margin 과 같은 값)
    ap.add_argument("--max_dim", type=int, default=256)                # esdf: 격자 축 최대 칸 수
    ap.add_argument("--src_free", type=int, default=1)                # esdf: 소스 카메라 경로 (반경 r) 를 free 로
    ap.add_argument("--knn_down", type=int, default=1)               # knn: 점을 vox_frac·S 격자로 줄인 뒤 KD-tree
    ap.add_argument("--pix_stride", type=int, default=2)               # esdf: occupied 점 픽셀 간격
    ap.add_argument("--all_static", action="store_true")               # [R803] esdf: 동적 점도 49 프레임 합집합으로 정적 occupied, 동적 KD-tree 끔 (기본 끔 = 예전 그대로)
    ap.add_argument("--exclude_subject", action="store_true")          # [R803] esdf: entry 앵커 노드 mask 픽셀을 occupied 에서 뺀다 (기본 끔)
    ap.add_argument("--prompts_name", default="prompts_v2.json")       # [R803] --exclude_subject 의 앵커 출처 (variant_id 앞머리)
    ap.add_argument("--subject_dilate", type=int, default=0)           # [R803] 앵커 mask 팽창 픽셀 (기본 0)
    ap.add_argument("--stage", default="eval", choices=["eval", "build_cache"])   # [esdf_cache 11-05] build_cache = --scenes 목록만으로 캐시 굽기
    ap.add_argument("--esdf_cache", default=None)                      # [esdf_cache 11-05] 캐시 루트 (<dir>/<video>/<cache_name>, 권장 = --graph_root). 기본 끔 = 예전 그대로
    ap.add_argument("--cache_name", default="esdf_cache.npz")
    ap.add_argument("--cache_margin_frac", type=float, default=0.1)    # 캐시 격자 여유 / S (실제 여유 = max(이 값·S, 2r))
    ap.add_argument("--cache_dyn_div", type=int, default=8)           # 동적 점을 프레임마다 (r / 이 값) 칸으로 묶어 저장 (위치 오차 ≤ 0.87·r/값). 0 = 점 그대로 float32 (scene 당 수십 MB)
    ap.add_argument("--cache_build_missing", type=int, default=1)     # eval 때 캐시가 없으면 굽고 쓴다 (0 = 그 씬 오류)
    ap.add_argument("--cache_overwrite", action="store_true")          # build_cache: 있어도 다시 굽는다
    ap.add_argument("--frames_col", action="store_true")              # [R818] esdf: per_entry.csv 에 충돌 프레임 번호 열 coll_frames (기본 끔 = 예전과 같은 열)
    ap.add_argument("--mesh_anchor_tol", type=float, default=1e-4)   # [R878] --method mesh: 소스 카메라 → blend 앵커 허용 오차 (m)
    ap.add_argument("--scenes", default=None)                          # build_cache: video 목록 파일 (한 줄 하나)
    return ap


def collect_items(args):
    """--arm / --entries / --corpus_segs → (arms, {video: [(arm, entry, pose 출처)]}) ([R879] main 에서 떼어냄)."""
    arms = [s.split("=", 1) for s in args.arm]
    gt_arm = args.gt_from or (arms[0][0] if arms else "GT")
    keep = set(open(args.entries).read().split()) if args.entries else None
    by_scene = defaultdict(list)
    for label, d in arms:
        view = evsrc.is_view(d)   # [11-14 nolink] 매니페스트 폴더면 names·경로를 evsrc 로 (아니면 예전 glob 그대로)
        for p in ([evsrc.path(d, n, "pred") for n in evsrc.names(d, "pred")] if view else glob(osp.join(d, "test", "*_transforms_pred.json"))):
            name = osp.basename(p)[:-len("_transforms_pred.json")]
            if keep and name not in keep:
                continue
            video = name[len(args.name_prefix) + 1:].rsplit("_", 1)[0]
            by_scene[video].append((label, name, p))
            if label == gt_arm:
                by_scene[video].append(("GT", name, evsrc.path(d, name, "ref") if view else p.replace("_pred.json", "_ref.json")))
    if args.corpus_segs:
        for l in open(args.corpus_segs):
            if not l.strip():
                continue
            _, video, key = l.strip().split("/")
            by_scene[video].append(("GT", f"{args.name_prefix}_{video}_{key}", (osp.join(args.corpus, "dynpose", video, "da3", args.target_poses_name), key)))
    return arms, by_scene


def write_outputs(args, rows, arms):
    """per_entry.csv + summary.json ([R879] main 에서 떼어냄 — scene_score 가 같은 형식으로 쓴다)."""
    os.makedirs(args.out, exist_ok=True)
    keys = ["coll_any", "coll_frac", "coll_static_frac", "coll_dyn_frac"]
    if args.method in ("esdf", "knn"):
        keys += ["unk_frac", "unk_any", "free_frac", "coll_or_unk_any", "vox", "n_vox", "occ_frac", "free_vox_frac"]
    if args.method == "esdf" and (args.all_static or args.exclude_subject):
        keys += ["anchor", "subj_frame_cov"]
    if args.frames_col and args.method in ("esdf", "knn"):   # [R818] 충돌 프레임 번호 (공백 구분)
        keys += ["coll_frames"] + (["unk_frames"] if args.method == "esdf" else [])   # [R1107] esdf 는 unknown 프레임도
    with open(osp.join(args.out, "per_entry.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "entry", *keys, "error"]); w.writeheader(); w.writerows(rows)
    summ = {}
    for label in ["GT"] + [a for a, _ in arms]:
        R = [r for r in rows if r["arm"] == label and "error" not in r]
        summ[label] = {"n": len(R), "n_error": sum(1 for r in rows if r["arm"] == label and "error" in r),
                       **{k: float(np.mean([r[k] for r in R])) if R else float("nan") for k in keys if k not in ("anchor", "coll_frames", "unk_frames")}}   # [R818] coll_frames 는 문자열
        print(label, json.dumps(summ[label]), flush=True)
    json.dump(summ, open(osp.join(args.out, "summary.json"), "w"), indent=1)


def main():
    global ARGS
    ARGS = build_parser().parse_args()
    if ARGS.stage == "build_cache":
        assert ARGS.esdf_cache and ARGS.scenes, "--stage build_cache 는 --esdf_cache 와 --scenes 가 필요"
        return build_cache_main()
    arms, by_scene = collect_items(ARGS)
    os.makedirs(ARGS.out, exist_ok=True)
    rows = []
    with Pool(ARGS.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(scene_job, sorted(by_scene.items()), chunksize=2)):
            rows += r
            if i % 100 == 0:
                print(f"[{i}/{len(by_scene)}] scenes", flush=True)
    write_outputs(ARGS, rows, arms)


if __name__ == "__main__":
    main()
