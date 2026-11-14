"""(R971) 이 코드가 답하는 질문: CamxTime (SpaceTimePilot, 32 장면 × 카메라 120 × 120 프레임) 을 우리 unseen 셋으로 만들면, source 카메라 기준으로 정렬한 다른 카메라들의 충돌률은?
사용자 11-11 "해상도 잘라서" · "일단 만들어봐주고 source 기준 align 해서 다른 카메라들의 충돌률 봐줘". 흐름은 R651 (ReCamMaster unseen) 과 같다.
- clip : source = camera_060 (호 가운데, 고정 카메라) 의 0~48 프레임. 1080² 에서 가운데 16:9 (1080×608, 행 236~843) → 640×360
         → <OUT>/src/dynpose-0000/<scene>/video_input.mp4 (dynpose_ingest 입력 규약)
- gt   : 카메라 120 대 c2w (CamxTime = Blender/OpenGL 식으로 가정, OpenCV 로 GL2CV 곱) → source frame0 기준 상대 → <OUT>/gt/<scene>.npz
         (cams (120,4,4) 상대 · K 640×360 기준). 고정 카메라라 시간축은 그대로 (49 프레임 같은 시각 = 시공간 일치)
- prep : R651 stage_prep 와 같은 recon (DA3) → SAM3 → dynmask → GeoCalib → scene graph
- coll : 다른 카메라 j (고정 · 49 프레임 같은 자세) 를 DA3 좌표로: rel_j × k (k = 카메라 중심 사이 거리로 DA3/GT 스케일 맞춤 — source 가 고정이라 궤적 길이로는 못 맞춘다:
         대신 graph 의 scene scale 과 무관하게 GT 거리 단위를 DA3 로 바꾸는 k = median(DA3 depth) / median(GT 거리) 은 GT depth 가 없어 불가 →
         k 는 R651 처럼 소스 궤적으로 맞출 수 없으므로 **호 반지름 기준**: GT 카메라-subject 거리 대신 DA3 첫 프레임 subject 거리와 GT 첫 카메라-장면중심 거리의 비) — 아래 coll 주석 참고
단계: clip · gt · prep · coll"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; CX = f"{R}/DATA/SpaceTimePilot/CamxTime/CamxTime_eval"; GRID = f"{CX}/full_grid_renders"
OUT = "/data1/cympyc1785/data/r971_camxtime"; SRC = f"{OUT}/src"; DS = f"{R}/camera_generation/dataset"
PVV = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"; SRC_CAM = 60; T0, NF = 0, 49
ROW0, CROPH = 236, 608; W_OUT, H_OUT = 640, 360; W_REC, H_REC = 1280, 720   # recon 입력은 dynpose_ingest 규약 (720p)
EXTRA_CAMS = (0, 15, 30, 45, 75, 90, 105, 119); EXTRA_T = (0, 24, 48)   # 공동 recon 에 같이 넣는 다른 카메라·시각
GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])


BROKEN = {"scene_25"}   # 원본 full_grid_renders/scene_25/camera_039.mp4 가 0 byte (배포본 결함) → 대각선 source 를 못 만든다


def scenes():
    return sorted((s for s in (os.path.basename(p) for p in glob.glob(f"{GRID}/scene_*")) if s not in BROKEN), key=lambda s: int(s.split("_")[1]))


def crop_frames(path, w=W_OUT, h=H_OUT, frames=None):
    import cv2
    c = cv2.VideoCapture(path); F = []
    if frames is not None:   # 지정 프레임만 (공동 recon 의 다른 카메라 표본)
        want = set(frames); got = {}; i = 0   # seek 가 안 맞는 파일이 있어 (scene_25 camera_039) 앞에서부터 읽는다
        while len(got) < len(want):
            ok, f = c.read()
            if not ok:
                break
            if i in want:
                got[i] = cv2.resize(f[ROW0:ROW0 + CROPH], (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            i += 1
        assert len(got) == len(want), (path, sorted(want - set(got)), i)
        return [got[t] for t in frames]
    c.set(1, T0)
    for _ in range(NF):
        ok, f = c.read()
        if not ok:
            break
        F.append(cv2.resize(f[ROW0:ROW0 + CROPH], (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    return F


def stage_clip(a):
    """[R971b] 사용자 11-11 "recammaster 처럼 하나의 영상만 recon 해서 카메라 scale 만 align": source = 움직이는 카메라 —
    격자의 대각선 (프레임 t = camera_t 의 t 번째 프레임, t = 0..48, SpaceTimePilot 입력 영상과 같은 구성). 다른 카메라 경로도 전부 camera_000 · t=0 에서
    시작하게 만들면 frame0 을 공유하므로 R651 처럼 source 궤적 길이로 스케일 k 하나만 맞추면 된다. 720p (dynpose_ingest 규약) 로 저장."""
    import imageio
    for s in scenes():
        o = f"{SRC}/dynpose-0000/{s}/video_input.mp4"
        if os.path.isfile(o):
            continue
        os.makedirs(os.path.dirname(o), exist_ok=True)
        F = [crop_frames(f"{GRID}/{s}/camera_{t:03d}.mp4", W_REC, H_REC, frames=[t])[0] for t in range(T0, T0 + NF)]
        imageio.mimwrite(o, F, fps=30, quality=9, macro_block_size=1); print("clip", s, flush=True)


def stage_gt(a):
    os.makedirs(f"{OUT}/gt", exist_ok=True)
    for s in scenes():
        c = json.load(open(f"{GRID}/{s}/camera_data.json"))["cameras"]
        C = np.array([np.asarray(c[str(i)]["c2w"], float) @ GL2CV for i in range(len(c))])        # OpenCV c2w (world 그대로)
        rel = np.linalg.inv(C[0])[None] @ C                                                         # [R971b] source frame0 = camera_000 = I
        K0 = np.asarray(c["0"].get("K") or c["0"].get("intrinsics", {}).get("K") or json.load(open(f"{CX}/eval_gt/{s}/camera_data.json"))["cameras"]["intrinsics"]["K"], float)
        sx = W_OUT / 1080.0; sy = H_OUT / CROPH
        K = np.array([[K0[0, 0] * sx, 0, K0[0, 2] * sx], [0, K0[1, 1] * sy, (K0[1, 2] - ROW0) * sy], [0, 0, 1.0]])
        np.savez(f"{OUT}/gt/{s}.npz", cams=rel, cams_world=C, K=K, src_path=np.arange(T0, T0 + NF))   # source 프레임 t 의 카메라 = cams[t]
        d = np.linalg.norm(rel[:, :3, 3], axis=1); print("gt", s, "cams", len(C), "src 에서 최대 거리", round(float(d.max()), 2), flush=True)


def sh(tag, cmd, env=None):
    os.makedirs(f"{R}/tmp/r971/logs", exist_ok=True); print(f"== {tag}", flush=True)
    rc = subprocess.call(cmd, cwd=DS, env={**os.environ, "CUDA_VISIBLE_DEVICES": G, "OMP_NUM_THREADS": "4", **(env or {})}, stdout=open(f"{R}/tmp/r971/logs/{tag}.log", "w"), stderr=subprocess.STDOUT)
    print(f"   rc={rc}", flush=True); assert rc == 0, tag


def umeyama(X, Y):
    """Y ≈ s R X + t (점 대응, X·Y (n,3)) — Sim3 최소제곱."""
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my; n = len(X)
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / n); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    Rm = U @ S @ Vt; var = (Xc ** 2).sum() / n; sc = float(np.trace(np.diag(D) @ S) / var) if var > 1e-12 else 1.0
    return sc, Rm, my - sc * Rm @ mx


def stage_recon(a):
    """[R971] 공동 recon (사용자 11-11 "DA3 는 metric 이 아니다 … 하나의 recon 에 대해 모든 카메라를 align"):
    DA3 입력 = source 49 프레임 + 다른 카메라 EXTRA_CAMS × 시각 EXTRA_T 표본 (같은 장면·같은 시각이라 한 좌표계·한 스케일로 나온다).
    앞 49 장 = recon_and_seg (dynpose_ingest.recon_scene 과 같은 5 종 저장), 전 프레임의 DA3 c2w 와 GT c2w 로 Sim3 (GT world → DA3 world) 를 맞춰
    <OUT>/gt/<scene>_align.npz 에 (s, R, t, 잔차, 표본 이름) — 이 변환으로 120 대 전부를 이 recon 위에 올린다."""
    sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/video_generation/models/Vista4D")
    os.environ["CUDA_VISIBLE_DEVICES"] = G
    import torch
    from utils.media import save_cameras, save_depths, save_masks, save_video
    from utils.misc import cleanup
    from utils.recon_and_seg.recon_da3 import init_da3, run_da3
    base = f"{OUT}/eval/eval_data/recon_and_seg"; os.makedirs(base, exist_ok=True)
    model = init_da3(model_id="depth-anything/DA3NESTED-GIANT-LARGE-1.1", device="cuda")
    for s in scenes():
        od = f"{base}/{s}"
        if os.path.isfile(f"{od}/cameras.npz") and os.path.isfile(f"{OUT}/gt/{s}_align.npz"):
            continue
        src = crop_frames(f"{GRID}/{s}/camera_{SRC_CAM:03d}.mp4", W_REC, H_REC)
        ext, names = [], [f"c{SRC_CAM:03d}_t{t:03d}" for t in range(T0, T0 + NF)]
        for c in EXTRA_CAMS:
            ext += crop_frames(f"{GRID}/{s}/camera_{c:03d}.mp4", W_REC, H_REC, frames=[T0 + t for t in EXTRA_T]); names += [f"c{c:03d}_t{T0 + t:03d}" for t in EXTRA_T]
        video = np.stack(src + ext)
        with torch.no_grad():
            depths, sky, c2w, K, conf = run_da3(video, model=model, process_res=W_REC, resize_output=True, return_conf=True)
        cleanup()
        tmp = od + ".partial"; os.makedirs(tmp, exist_ok=True); n = NF
        save_video(f"{tmp}/video.mp4", video[:n], fps=30, quality=9); save_depths(f"{tmp}/depths", depths[:n], dtype=np.float16)
        save_cameras(f"{tmp}/cameras.npz", c2w[:n], K[:n]); save_masks(f"{tmp}/dynamic_mask", np.zeros(depths[:n].shape, bool)); save_masks(f"{tmp}/sky_mask", sky[:n])
        save_depths(f"{tmp}/conf", conf[:n], dtype=np.float16)
        if os.path.isdir(od):
            import shutil; shutil.rmtree(od)
        os.rename(tmp, od)
        g = np.load(f"{OUT}/gt/{s}.npz"); Cw = g["cams_world"]                                   # GT OpenCV c2w (world)
        cam_of = [int(x[1:4]) for x in names]; Pg = np.stack([Cw[c][:3, 3] for c in cam_of]); Pd = np.asarray(c2w)[:, :3, 3]
        sc, Rm, tv = umeyama(Pg, Pd)
        res = np.linalg.norm((sc * (Rm @ Pg.T)).T + tv - Pd, axis=1)
        Rd = np.asarray(c2w)[:, :3, :3]; Rg = np.stack([Rm @ Cw[c][:3, :3] for c in cam_of])
        rot_err = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", Rd, Rg) - 1) / 2, -1, 1)))
        spread = float(np.linalg.norm(Pg - Pg.mean(0), axis=1).max())
        np.savez(f"{OUT}/gt/{s}_align.npz", s=sc, R=Rm, t=tv, names=np.array(names), da3_c2w=np.asarray(c2w), res=res, rot_err=rot_err, gt_spread=spread)
        print(f"recon {s}: frames {len(video)} · Sim3 s={sc:.3f} · 위치 잔차 med {np.median(res):.4f} · 회전 오차 med {np.median(rot_err):.2f}° max {rot_err.max():.2f}° · GT 위치 퍼짐 {spread:.2f}", flush=True)


def stage_prep(a):   # = R651 stage_prep (source 영상 하나만 recon — 사용자 11-11 "Umeyama 까진 필요없어"; 위 공동 recon 은 쓰지 않는다)
    ing = ["fit/ingest/dynpose_ingest.py", "--src_root", SRC, "--out_root", f"{OUT}/eval", "--shards", "0000", "--work_dir", f"{R}/tmp/r971/work"]
    sh("recon", [PVV, ing[0], "--stage", "recon", *ing[1:]], {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    open(f"{OUT}/eval/metadata.csv", "w").write("video,dynamic\n" + "".join(f"{s},person\n" for s in scenes()))
    for st in ("sam3", "dynmask"):
        sh(st, [PVV, ing[0], "--stage", st, *ing[1:]])
    sh("geocalib", ["/data1/cympyc1785/miniconda3/envs/geocalib/bin/python", "fit/ingest/geocalib_gravity.py", "--eval_data", f"{OUT}/eval", "--output_root", f"{OUT}/graph", "--videos", *scenes()])
    for s in scenes():
        sh(f"graph_{s}", [PVV, "fit/graph/build_scene_graph.py", "--video", s, "--eval_data", f"{OUT}/eval", "--output_root", f"{OUT}/graph", "--scene_scale_mode", "points_first_cam",
                          "--scene_scale_stride", "1", "--gravity_source", "geocalib", "--no_skip_done", "--no_overlay", "--no_topdown", "--obb_trim_quantile", "0.02", "--prefer_person_label"])


NOMOVE = {"scene_27", "scene_28", "scene_29"}   # source 경로 이동 ≤ 0.04 — 궤적 길이로 스케일을 못 맞춘다
ENDS = (0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 119)    # 목표 경로: camera_000 → camera_e 를 49 프레임 동안 등속 (e=48 = source 자신, e=0 = 고정)


def stage_coll(a):
    """[R971b] source 하나만 recon (DA3 world = source frame0) → 스케일 k = argmin Σ‖P_da3(t) − k·P_gt(t)‖² (source 경로 t=0..48, 둘 다 frame0 기준)
    → 목표 경로 c_e(t) = rint(e·t/48) 의 GT 상대 c2w 에 k 를 곱해 recon 위에 올리고 pred_collision_rate.esdf_scene (우리 충돌 지표 그대로) 로 판정.
    출력 <OUT>/coll/{per_path.csv, summary.json}."""
    import csv
    sys.path.insert(0, f"{DS}/eval"); sys.path.insert(0, DS); os.environ["CUDA_VISIBLE_DEVICES"] = G
    import pred_collision_rate as pcr
    from scene_graph.io import import_vista4d
    pcr.ARGS = pcr.build_parser().parse_args(["--out", "x", "--method", "esdf"]); v4 = import_vista4d(pcr.ARGS.vista4d_root)
    os.makedirs(f"{OUT}/coll", exist_ok=True); rows = []
    for s in scenes():
        if s in NOMOVE:
            continue
        rec = v4["load_recon_and_seg"](f"{OUT}/eval/eval_data/recon_and_seg/{s}")
        S = float(json.load(open(f"{OUT}/graph/{s}/scene_graph.json"))["scale"]["S"])
        K = np.asarray(rec["intrinsics"], float)
        if K.ndim == 2:
            K = np.stack([np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]]) for k in K])
        Cd = np.asarray(rec["cam_c2w"], float); Cd = np.linalg.inv(Cd[0])[None] @ Cd                       # DA3 frame0 = I
        G0 = np.load(f"{OUT}/gt/{s}.npz")["cams"]; Pg = G0[T0:T0 + NF, :3, 3]; Pd = Cd[:, :3, 3]
        k = float((Pd * Pg).sum() / max((Pg * Pg).sum(), 1e-12)); fit = float(np.linalg.norm(Pd - k * Pg, axis=1).mean() / max(np.linalg.norm(Pd, axis=1).max(), 1e-9))
        Rerr = float(np.degrees(np.arccos(np.clip((np.trace(Cd[-1, :3, :3].T @ G0[NF - 1, :3, :3]) - 1) / 2, -1, 1))))
        trajs = []
        for e in ENDS:
            idx = np.rint(np.arange(NF) * e / (NF - 1)).astype(int); P = G0[idx].copy(); P[:, :3, 3] *= k
            trajs.append((f"e{e:03d}", f"{s}_e{e:03d}", P))
        out = pcr.esdf_scene(rec, K, S, trajs)
        for r in out:
            rows.append({"scene": s, "k": k, "fit_rel": fit, "rot_err_last": Rerr, **{kk: r.get(kk) for kk in ("arm", "coll_any", "coll_frac", "coll_static_frac", "coll_dyn_frac", "unk_frac")}})
        print(f"coll {s}: k={k:.3f} 궤적 맞춤 상대오차 {fit:.3f} 끝 회전차 {Rerr:.1f}° · " + " ".join(f"{r['arm']}:{float(r.get('coll_any') or 0):.0f}" for r in out), flush=True)
    with open(f"{OUT}/coll/per_path.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = {}
    for e in ENDS:
        R_ = [r for r in rows if r["arm"] == f"e{e:03d}"]
        summ[f"e{e:03d}"] = dict(n=len(R_), coll_any=float(np.mean([float(r["coll_any"]) for r in R_])), static=float(np.mean([float(r["coll_static_frac"]) > 0 for r in R_])),
                                  dyn=float(np.mean([float(r["coll_dyn_frac"]) > 0 for r in R_])))
    json.dump(summ, open(f"{OUT}/coll/summary.json", "w"), indent=1); print(json.dumps(summ))


def caption_rules(c2w, track, S, subj, pron):   # = tmp/r651/run.py caption_rules (R651 ReCamMaster 와 같은 판정) — 사본, 원본은 tmp/archive/r651.tar
    p, q = c2w[:, :3, 3], track
    v0, v1 = (p[0] - q[0])[[0, 2]], (p[-1] - q[-1])[[0, 2]]
    daz = np.degrees(np.arctan2(v0[0] * v1[1] - v0[1] * v1[0], v0 @ v1))
    lat = (p[-1] - p[0]) @ c2w[0, :3, 0]
    d0, d1 = np.linalg.norm(p[0] - q[0]), np.linalg.norm(p[-1] - q[-1])
    dy = -(p[-1, 1] - p[0, 1])
    R = c2w[0, :3, :3].T @ c2w[-1, :3, :3]; fwd = R[:, 2]
    yaw = np.degrees(np.arctan2(fwd[0], fwd[2])); pitch = np.degrees(np.arcsin(-fwd[1]))
    parts, keys = [], []
    if abs(daz) >= 15:
        d = "right" if lat > 0 else "left"; parts.append(f"orbits {d} around {subj}"); keys.append(f"orbit_{d}")
    if d1 / d0 <= 0.8:
        parts.append(f"dollies in toward {pron}" if parts else f"dollies in toward {subj}"); keys.append("dolly_in")
    elif d1 / d0 >= 1.25:
        parts.append(f"dollies out away from {pron}" if parts else f"dollies out away from {subj}"); keys.append("dolly_out")
    if abs(dy) >= 0.1 * S:
        d = "up" if dy > 0 else "down"; parts.append(f"pedestals {d}"); keys.append(f"pedestal_{d}")
    if not parts:
        if abs(yaw) >= 15:
            d = "right" if yaw > 0 else "left"; parts.append(f"pans {d}"); keys.append(f"pan_{d}")
        if abs(pitch) >= 15:
            d = "up" if pitch > 0 else "down"; parts.append(f"tilts {d}"); keys.append(f"tilt_{d}")
    if not parts:
        if abs(lat) >= 0.1 * S:
            d = "right" if lat > 0 else "left"; parts.append(f"trucks {d}"); keys.append(f"truck_{d}")
        else:
            parts.append("stays still"); keys.append("static")
    ING = {"orbits": "orbiting", "dollies": "dollying", "pedestals": "pedestaling", "pans": "panning", "tilts": "tilting", "trucks": "trucking"}
    ger = [ING.get(x.split()[0], x.split()[0]) + x[len(x.split()[0]):] for x in parts[1:]]
    s_ = "The camera " + parts[0] + (" while " + " and ".join(ger) if ger else "")
    xc = (np.linalg.inv(c2w[-1]) @ np.r_[q[-1], 1.0])[:3]
    centered = xc[2] > 0 and abs(xc[0] / xc[2]) <= 0.25 and any(t.split()[0] in ("orbits", "dollies") for t in parts)
    return s_ + (f", keeping {pron} centered." if centered else "."), "_".join(keys), dict(daz=round(float(daz), 1), dist_ratio=round(float(d1 / d0), 3), dy_S=round(float(dy / S), 3),
                                                                                       yaw=round(float(yaw), 1), pitch=round(float(pitch), 1), centered=bool(centered))


def preset_v2(P, q, S, up, free, v3=False, v4=False, v5=False):
    """[R971d] 사용자 11-11 피드백 반영 판정: 높이는 중력 축 (scene graph G 의 e_z) 기준, 문턱을 낮춤 (orbit 8° · 이동 0.05 S · dolly 거리비 0.87/1.15),
    dolly 는 카메라 자체가 시선 방향으로 0.05 S 이상 움직였을 때만 (subject 가 걸어가서 생긴 거리 변화를 dolly 로 읽지 않게),
    object-centric 은 수직 단독 = crane_up/down (look_at), orbit+수직 = orbit_X_pedestal_Y, orbit+dolly = push_in/pull_out_arc_X, 수직+dolly = crane_X_dolly_Y (v6 preset 이름),
    free-moving (장면 전 경로 회전 < 3°) 은 truck / dolly / pedestal 조합 (look_at 없음)."""
    u = up / np.linalg.norm(up); p = P[:, :3, 3]; d = p[-1] - p[0]; th = 0.05 * S
    h = float(d @ u); hor = lambda v: v - (v @ u) * u
    x0 = hor(P[0, :3, 0]); x0 /= np.linalg.norm(x0); z0 = hor(P[0, :3, 2]); z0 /= np.linalg.norm(z0)
    lat, fwd = float(d @ x0), float(d @ z0)
    vert = ("up" if h > 0 else "down") if abs(h) >= (0.03 * S if v3 else th) else None   # [v3] 높이 문턱 0.03 S (사용자 11-11 "1번 영상도 crane down")
    if free:
        parts = []
        if abs(lat) >= th: parts.append(f"truck_{'right' if lat > 0 else 'left'}")
        if abs(fwd) >= th: parts.append(f"dolly_{'in' if fwd > 0 else 'out'}")
        if vert: parts.append(f"pedestal_{vert}")
        return "_".join(parts) if parts else "static", dict(lat_S=round(lat / S, 3), fwd_S=round(fwd / S, 3), h_S=round(h / S, 3))
    v0, v1 = hor(p[0] - q[0]), hor(p[-1] - (q[0] if v4 else q[-1]))   # [v4] subject 시작 위치 기준 — 사람이 움직여서 생긴 각도 변화를 orbit 으로 안 읽는다
    daz = float(np.degrees(np.arctan2(np.cross(v0, v1) @ u, v0 @ v1)))
    if v4:   # orbit 이면 카메라도 같은 방향으로 돌아 subject 를 본다 (yaw ≈ daz). yaw 가 안 따라오면 orbit 아님
        f0, f1 = hor(P[0, :3, 2]), hor(P[-1, :3, 2]); yaw = float(np.degrees(np.arctan2(np.cross(f0, f1) @ u, f0 @ f1)))
        if np.sign(yaw) != np.sign(daz) or abs(yaw) < 0.5 * abs(daz):
            daz = 0.0
    d0, d1 = np.linalg.norm(p[0] - q[0]), np.linalg.norm(p[-1] - q[-1]); ratio = float(d1 / d0)
    orb = (("left" if lat < 0 else "right") if abs(daz) >= 8 else None)
    dol = ("in" if ratio <= 0.87 else "out" if ratio >= 1.15 else None) if abs(fwd) >= th or abs(d1 - d0) >= th else None
    if v5 and dol == "out":   # [v5] 사용자 11-11 "pull out 도 아닌 것 같은데 pull out 은 기준을 더 강하게" — subject 시작 위치 기준 거리비 ≥ 1.25 + 카메라 자체가 시선 반대로 0.1 S 이상 후진
        r0 = float(np.linalg.norm(p[-1] - q[0]) / max(d0, 1e-9))
        if not (r0 >= 1.25 and fwd <= -0.1 * S):
            dol = None
    if dol and abs(fwd) < th and not orb:   # 카메라는 거의 그대로인데 거리만 변함 = subject 가 움직인 것
        dol = None
    if orb and dol:
        name = f"{'push_in' if dol == 'in' else 'pull_out'}_arc_{orb}"
    elif orb and vert:
        name = f"orbit_{orb}_{'crane' if v3 else 'pedestal'}_{vert}"   # [v3] look-at 유지 + 높이 = crane (사용자 11-11)
    elif orb:
        name = f"orbit_{orb}"
    elif vert and dol:
        name = f"crane_{vert}_dolly_{dol}"
    elif vert:
        name = f"crane_{vert}"
    elif dol:
        name = f"dolly_{dol}_look_at"
    else:
        name = "static_look_at" if np.linalg.norm(d) < th else "static_look_at"
    return name, dict(daz=round(daz, 1), dist_ratio=round(ratio, 3), h_S=round(h / S, 3), lat_S=round(lat / S, 3), fwd_S=round(fwd / S, 3))


def stage_label5(a):
    """[R971g] v4 + pull out (dolly out 계열) 기준 강화 → label_v5/."""
    stage_label(a, v3=True, v4=True, v5=True)


def stage_label4(a):
    """[R971f] 사용자 11-11 "사람이 움직여서 orbit left 가 아닌데 orbit left 처럼 판정된 게 있다" → v3 + orbit 각도를 subject 시작 위치 기준으로, 카메라 yaw 가 같은 방향으로 따라올 때만 orbit → label_v4/."""
    stage_label(a, v3=True, v4=True)


def stage_label3(a):
    """[R971e] 사용자 11-11 "같은 패턴 카메라가 속도만 다른 게 많은데 scene·패턴마다 하나씩만" · "pedestal 이 look at 있는 crane 맞아?" →
    orbit+높이 = orbit_X_crane_Y, 높이 문턱 0.03 S, (scene, preset) 마다 가운데 속도 경로 하나만 남긴다 → label_v3/."""
    stage_label(a, v3=True)


def stage_label(a, v3=False, v4=False, v5=False):
    """[R971c] 경로마다 규칙 preset 판정 (사용자 11-11 "규칙 기반 preset 판정하고 영상과 preset label 보여줘서 검증") + 검증용 영상 (장면당 4x3: 경로 11 개 GT 렌더 + 라벨)."""
    import cv2, imageio
    sys.path.insert(0, f"{DS}/fit/bank"); import export_target_track as X
    sys.path.insert(0, DS); from scene_graph.io import import_vista4d
    v4 = import_vista4d("/data1/cympyc1785/LatentCamVid/video_generation/models/Vista4D")
    LD = f"{OUT}/label_v5" if v5 else f"{OUT}/label_v4" if v4 else f"{OUT}/label_v3" if v3 else f"{OUT}/label_v2"; os.makedirs(LD, exist_ok=True); allrows = []
    for s in scenes():
        if s in NOMOVE:
            continue
        rec = v4["load_recon_and_seg"](f"{OUT}/eval/eval_data/recon_and_seg/{s}"); Cd = np.asarray(rec["cam_c2w"], float); inv0 = np.linalg.inv(Cd[0]); Cd = inv0[None] @ Cd
        g = json.load(open(f"{OUT}/graph/{s}/scene_graph.json")); S = float(g["scale"]["S"]); node = [n for n in g["nodes"] if n["id"].startswith("dyn")][0]
        tr = np.asarray(X.node_track_world(node, np.asarray(g["frames"]["T_wg"]), NF), float); tr = (inv0[:3, :3] @ tr.T).T + inv0[:3, 3]
        G0 = np.load(f"{OUT}/gt/{s}.npz")["cams"]; Pg = G0[T0:T0 + NF, :3, 3]; Pd = Cd[:, :3, 3]; k = float((Pd * Pg).sum() / max((Pg * Pg).sum(), 1e-12))
        up = inv0[:3, :3] @ np.asarray(g["frames"]["T_wg"], float)[:3, 2]                        # G 의 e_z (중력 위) → 정규화 world
        paths = {}
        for e in ENDS:
            idx = np.rint(np.arange(NF) * e / (NF - 1)).astype(int); P = G0[idx].copy(); P[:, :3, 3] *= k; paths[e] = (idx, P)
        yaws = [abs(np.degrees(np.arccos(np.clip(P[0, :3, 2] @ P[-1, :3, 2], -1, 1)))) for _, P in paths.values()]
        free = max(yaws) < 3.0
        tiles = []; lab = {e: preset_v2(paths[e][1], tr, S, up, free, v3, v4, v5) for e in ENDS}; ends = list(ENDS)
        if v3:   # (scene, preset) 마다 가운데 속도 하나
            by = {}
            for e in ENDS:
                by.setdefault(lab[e][0], []).append(e)
            ends = sorted(v[len(v) // 2] for v in by.values())
        for e in ends:
            idx, P = paths[e]
            key, info = lab[e]
            allrows.append(dict(scene=s, path=f"e{e:03d}", group="free" if free else "oc", preset=key, **info))
            caps = [cv2.VideoCapture(f"{GRID}/{s}/camera_{c:03d}.mp4") for c in sorted(set(idx))]; cm = dict(zip(sorted(set(idx)), caps)); fr = []
            frames = {}
            for c in sorted(set(idx)):
                ts = [t for t in range(NF) if idx[t] == c]; got = crop_frames(f"{GRID}/{s}/camera_{c:03d}.mp4", 320, 180, frames=[T0 + t for t in ts])
                frames.update({t: f for t, f in zip(ts, got)})
            for t in range(NF):
                f = np.ascontiguousarray(frames[t][:, :, ::-1]).copy()
                cv2.rectangle(f, (0, 0), (320, 30), (0, 0, 0), -1)
                cv2.putText(f, f"e{e:03d}{' (source)' if e == 48 else ''}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(f, key, (3, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
                fr.append(f[:, :, ::-1])
            tiles.append(fr)
        while len(tiles) < 12:
            tiles.append([np.zeros((180, 320, 3), np.uint8)] * NF)
        grid = [np.vstack([np.hstack([tiles[r * 4 + c][t] for c in range(4)]) for r in range(3)]) for t in range(NF)]
        imageio.mimwrite(f"{LD}/{s}_paths.mp4", grid, fps=15, quality=8, macro_block_size=1)
        print("label", s, [r["preset"] for r in allrows if r["scene"] == s], flush=True)
    import csv
    keys_ = []
    for r in allrows:
        keys_ += [k_ for k_ in r if k_ not in keys_]
    with open(f"{LD}/labels.tsv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=keys_, delimiter="\t", restval=""); w.writeheader(); w.writerows(allrows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stages"); ap.add_argument("--gpu", default="0"); a = ap.parse_args(); G = a.gpu
    for st in a.stages.split(","):
        globals()[f"stage_{st}"](a)
