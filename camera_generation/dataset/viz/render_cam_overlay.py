"""이 코드가 답하는 질문: 실제 영상 (DynPose·ReCam·CineScene·CamxTime) 장면의 점군 위에 생성 카메라 frustum·경로와 subject OBB 를 viser 처럼 얹어,
첫 카메라 뒤쪽 위에서 본 그림 (이미지) 또는 시간에 따라 frustum 이 쌓이는 영상은?

viser 화면 캡처는 브라우저 연결이 있어야 해서 (get_render) 서버에서 자동으로 못 찍는다 → 같은 점군 (lbm.render open_renderer, depth warp 와 같음) 을
torch 로 직접 splat (z-buffer, 점 크기 --point_px) 하고, 그 위에 선 (frustum · 경로 · OBB) 을 그린다.
  frustum·경로: 프레임 색 빨강 → 파랑 (viser plan gradation (255,40,40)→(40,80,255)), --stride 프레임마다 frustum 하나
  OBB: 하늘색 (80,200,255) — 코퍼스 da3 target_track(_oc[_relab]).npz track_world + subject_box(_oc[_relab]).npz axes_world (열 = 반길이 벡터)
  시점: 첫 카메라 (GT/소스 frame0) 의 뒤쪽 위 (--elev 도), 화면에 카메라 경로 · OBB 가 다 들어오는 거리 (--margin)
mode image: 마지막 프레임 점군 + 전체 frustum + OBB (프레임 0·12·24·36·48) → <out>.png
mode video: 프레임 t 마다 점군 (그 시각 동적 점) + 0..t frustum 누적 + 경로 + 그 프레임 OBB → <out>.mp4 (+ 프레임 폴더 없이)
설정 JSON (목록): [{"video", "key", "graph_root", "eval_data", "corpus", "cloud_source", "cams": {label: pred json}, "ref": ref json (GT/소스 frame0),
                   "obb_track": npz, "obb_box": npz, "out": 경로 (확장자 없이), "mode": "image"|"video"}]
사용: python viz/render_cam_overlay.py --jobs <json> [--gpu 0]
"""
import argparse, json, math, os, sys
import numpy as np

DS = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, DS)
GL = np.diag([1.0, -1.0, -1.0, 1.0])
C0, C1 = np.array([255, 40, 40]), np.array([40, 80, 255]); OBB_C = (80, 200, 255)


def load_c2w(p):
    X = np.array([f["transform_matrix"] for f in json.load(open(p))["frames"]], np.float64)
    return X @ GL   # nerfstudio GL → OpenCV


def look_at(eye, tgt, up):
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, up); r /= np.linalg.norm(r) + 1e-9; d = np.cross(f, r)   # OpenCV: x 오른쪽 · y 아래 · z 앞
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, d, f, eye; return M


def splat(pts, cols, c2w, K, H, W, px, torch):
    """점 (N,3) · 색 (N,3 uint8/float) → z-buffer splat RGB (H,W,3) uint8 · depth (H,W). 배경 흰색."""
    w2c = torch.linalg.inv(torch.as_tensor(c2w, device=pts.device, dtype=torch.float32))
    pc = pts @ w2c[:3, :3].T + w2c[:3, 3]; z = pc[:, 2]; ok = z > 1e-3
    u = (K[0, 0] * pc[:, 0] / z.clamp(min=1e-3) + K[0, 2]); v = (K[1, 1] * pc[:, 1] / z.clamp(min=1e-3) + K[1, 2])
    zb = torch.full((H * W,), float("inf"), device=pts.device); img = torch.ones((H * W, 3), device=pts.device) * 255
    r = px // 2
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ui = (u + dx).round().long(); vi = (v + dy).round().long(); m = ok & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            idx = vi[m] * W + ui[m]; zb.scatter_reduce_(0, idx, z[m], reduce="amin")
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            ui = (u + dx).round().long(); vi = (v + dy).round().long(); m = ok & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            idx = vi[m] * W + ui[m]; win = z[m] <= zb[idx] + 1e-6
            img[idx[win]] = cols[m][win].float()
    return img.reshape(H, W, 3).clamp(0, 255).byte().cpu().numpy(), zb.reshape(H, W).cpu().numpy()


def frustum_lines(c2w, Ks, Wc, Hc, size, vfov=None):
    """카메라 c2w (OpenCV) → frustum 선분 목록 (apex→4 모서리 + 사각형 + 위쪽 삼각형).
    vfov (도) 를 주면 실제 focal 대신 그 세로 화각으로 그린다 (viser 'camera vfov' 처럼 고정 — focal 이 크면 frustum 이 길쭉해 보여서, 11-21 사용자)."""
    fx, cx, cy = Ks[0, 0], Ks[0, 2], Ks[1, 2]
    if vfov:
        fx = cy / math.tan(math.radians(vfov) / 2)
    cs = [np.array([(x - cx) / fx * size, (y - cy) / fx * size, size]) for x, y in ((0, 0), (Wc, 0), (Wc, Hc), (0, Hc))]
    P = [c2w[:3, :3] @ c + c2w[:3, 3] for c in cs]; o = c2w[:3, 3]
    up = c2w[:3, :3] @ np.array([0, -0.75 * (cy / fx) * size * 1.0, size]) + c2w[:3, 3]
    L = [(o, p) for p in P] + [(P[i], P[(i + 1) % 4]) for i in range(4)] + [(P[0], up), (P[1], up)]
    return L


def obb_lines(center, axes):
    cs = [center + sx * axes[:, 0] + sy * axes[:, 1] + sz * axes[:, 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    E = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(cs[a], cs[b]) for a, b in E]


def draw(img, lines_cols, c2w, K, width):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img); d = ImageDraw.Draw(im); w2c = np.linalg.inv(c2w)
    for (a, b), col, wd in lines_cols:
        pa, pb = w2c[:3, :3] @ a + w2c[:3, 3], w2c[:3, :3] @ b + w2c[:3, 3]
        if pa[2] < 1e-3 and pb[2] < 1e-3:
            continue
        if pa[2] < 1e-3 or pb[2] < 1e-3:   # 카메라 뒤로 넘어간 선분은 앞쪽만
            t = (1e-3 - pa[2]) / (pb[2] - pa[2]); q = pa + t * (pb - pa)
            pa, pb = (q, pb) if pa[2] < 1e-3 else (pa, q)
        ua = (K[0, 0] * pa[0] / pa[2] + K[0, 2], K[1, 1] * pa[1] / pa[2] + K[1, 2]); ub = (K[0, 0] * pb[0] / pb[2] + K[0, 2], K[1, 1] * pb[1] / pb[2] + K[1, 2])
        d.line([ua, ub], fill=tuple(int(c) for c in col), width=wd)
    return np.asarray(im)


def run(job, a, torch):
    from lbm.render import open_renderer
    ns = argparse.Namespace(video=job["video"], cloud_source=job.get("cloud_source", "memory"), eval_data=job["eval_data"], device="cuda", allow_empty_dynamic_mask=True,
                            static_edge_ratio=float(job.get("static_edge_ratio", 0) or 0), static_edge_band=int(job.get("static_edge_band", 0) or 0))   # [R1121] job 별 깊이 경계 flying pixel 제거 (lbm.render R977, 기본 0 = 예전)
    ren, _ = open_renderer(ns, job["graph_root"], fixed_focal=True)
    pts = ren.points.float(); cols = ren.colors.float()
    if job.get("drop_sky_color"):   # [R1121] 하늘색 점 (밝고 파랑 > 빨강+25, 빨강 > 80 — 진한 파랑·청록 물체는 남김) 을 빼서 지면 위에 뜬 하늘 줄무늬 제거. 기본 꺼짐
        c = cols if cols.max() > 1.5 else cols * 255
        sky = (c[:, 2] > float(job.get("sky_bmin", 150))) & (c[:, 2] > c[:, 0] + 25) & (c[:, 0] > float(job.get("sky_rmin", 80))) & (c[:, 2] >= c[:, 1] - 10)
        keep = ~sky; print("drop_sky_color", int(sky.sum()), "/", len(sky), flush=True)
        ren._r1121_keep = keep
    if cols.max() <= 1.0:
        cols = cols * 255
    cams = {k: load_c2w(p) for k, p in job["cams"].items()}; ref = load_c2w(job["ref"])
    n = min(len(v) for v in cams.values()); Ks = np.asarray(ren.K_src[0], np.float64); Wc, Hc = ren.width, ren.height
    k = str(job["key"]); T = np.load(job["obb_track"], allow_pickle=True); B = np.load(job["obb_box"], allow_pickle=True)
    ti = [str(x) for x in T["keys"]].index(k); bi = [str(x) for x in B["keys"]].index(k)
    tr, ax = np.asarray(T["track_world"][ti], np.float64), np.asarray(B["axes_world"][bi], np.float64)
    # 장면 크기 (frustum 크기 기준): 카메라 경로 · OBB 퍼짐
    allc = np.concatenate([c[:, :3, 3] for c in cams.values()] + [tr]); ext = float(np.linalg.norm(allc.max(0) - allc.min(0))) + 1e-6
    size = a.frustum_frac * max(ext, float(np.linalg.norm(ax[0])) * 4)
    if job.get("frustum_viser"):   # [11-21] viser 와 같은 크기 규칙: 0.03 × 첫 프레임 depth 중앙값 (viser_cloud cam_scale = 0.03 * meta_z_med_frame0)
        p0 = pts[ren.visible_at(0, True)].cpu().numpy(); w0 = np.linalg.inv(ref[0]); z0 = p0 @ w0[:3, :3].T + w0[:3, 3]
        size = 0.03 * float(np.median(z0[z0[:, 2] > 1e-3, 2])) * float(job.get("frustum_viser_mul", 1.0))
    # 관찰 시점: 첫 카메라 뒤쪽 위
    c0 = ref[0]; fwd = c0[:3, 2]; up = -c0[:3, 1]; fh = fwd - up * (fwd @ up); fh /= np.linalg.norm(fh) + 1e-9
    pts_ov = np.concatenate([allc, np.stack([tr[i] + ax[i] @ np.array(s) for i in range(0, len(tr), 6) for s in ((1, 1, 1), (-1, -1, -1))])])
    tgt = (pts_ov.min(0) + pts_ov.max(0)) / 2; el = math.radians(a.elev)
    dirv = -fh * math.cos(el) + up * math.sin(el)
    W, H = a.res; fov = math.radians(a.fov); Ko = np.array([[W / 2 / math.tan(fov / 2), 0, W / 2], [0, W / 2 / math.tan(fov / 2), H / 2], [0, 0, 1]])
    dist = 1.0
    for _ in range(40):   # 다 들어오는 거리 (가장자리 margin)
        M = look_at(tgt + dirv * dist, tgt, up); w2c = np.linalg.inv(M); pc = (w2c[:3, :3] @ pts_ov.T).T + w2c[:3, 3]
        uu = Ko[0, 0] * pc[:, 0] / np.maximum(pc[:, 2], 1e-3) + Ko[0, 2]; vv = Ko[1, 1] * pc[:, 1] / np.maximum(pc[:, 2], 1e-3) + Ko[1, 2]
        inside = (pc[:, 2] > 0.05) & (uu > W * a.margin) & (uu < W * (1 - a.margin)) & (vv > H * a.margin) & (vv < H * (1 - a.margin))
        if inside.all():
            break
        dist *= 1.15
    obs = look_at(tgt + dirv * dist * a.dist_scale, tgt, up)
    if job.get("view"):   # [R1099 11-21] 사용자가 viser 에서 잡은 시점 (스크린샷 JSON: position · wxyz (OpenCV c2w) · fov_deg (세로) · canvas)
        from scipy.spatial.transform import Rotation as _Rot
        vw = job["view"]; q = vw["wxyz"]; obs = np.eye(4); obs[:3, :3] = _Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); obs[:3, 3] = vw["position"]
        cw, ch = vw.get("canvas", [W, H]); H = int(round(W * ch / cw / 2)) * 2
        fyv = (H / 2) / math.tan(math.radians(vw["fov_deg"]) / 2); Ko = np.array([[fyv, 0, W / 2], [0, fyv, H / 2], [0, 0, 1]])
    gc = lambda t: C0 * (1 - t / max(1, n - 1)) + C1 * (t / max(1, n - 1))
    _vis = (lambda t: ren.visible_at(min(t, len(ren.K_src) - 1), True) & ren._r1121_keep) if job.get("drop_sky_color") else (lambda t: ren.visible_at(min(t, len(ren.K_src) - 1), True))
    pts_t = lambda t: pts[_vis(t)]

    def frame_img(t, obb_frames, pt_frames=None):
        if pt_frames:   # [R1124] figure 정지 그림: subject (동적 점) 를 OBB 와 같은 간격 프레임마다 겹쳐 그린다 (viser motion 레이어 스크린샷과 같은 형식)
            m = _vis(pt_frames[0])
            for f in pt_frames[1:]:
                m = m | _vis(f)
            img, _ = splat(pts[m], cols[m], obs, Ko, H, W, a.point_px, torch)
        else:
            img, _ = splat(pts_t(t), cols[_vis(t)], obs, Ko, H, W, a.point_px, torch)
        L = []
        for f in obb_frames:
            L += [(ln, OBB_C, 2) for ln in obb_lines(tr[f], ax[f])]
        for lab, P in cams.items():
            idx = sorted(set(range(0, t + 1, int(job.get("stride", a.stride)))) | {t})
            ph = (job.get("cam_phase") or {}).get(lab)   # [R1120] [k, n] = frustum 목록 중 k, k+n, … 번째만 (완전히 겹치는 궤적을 번갈아 색으로). 없으면 전부
            if ph:
                idx = [i for j, i in enumerate(idx) if j % int(ph[1]) == int(ph[0])]
            cc = (job.get("cam_colors") or {}).get(lab)   # [R1119] 궤적마다 단색 (예 seed 별 R·G·B) — 없으면 예전 그라데이션
            col = (lambda i: np.array(cc, float)) if cc else gc
            for i in range(t):
                L.append(((P[i, :3, 3], P[i + 1, :3, 3]), col(i), int(job.get("line_w", 3))))
            for i in idx:
                L += [(ln, col(i), int(job.get("line_w", 3))) for ln in frustum_lines(P[i], Ks, Wc, Hc, size, job.get("frustum_vfov", a.frustum_vfov))]
        return draw(img, L, obs, Ko, 3)

    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    if job.get("mode", "image") == "image":
        from PIL import Image
        fi = [0, 12, 24, 36, n - 1]; Image.fromarray(frame_img(n - 1, fi, fi if job.get("multi_subject") else None)).save(job["out"] + ".png"); print("saved", job["out"] + ".png", flush=True)
    else:
        import imageio.v2 as iio
        fr = [frame_img(t, [t]) for t in range(n)]
        iio.mimwrite(job["out"] + ".mp4", fr, fps=a.fps, quality=8, macro_block_size=1); print("saved", job["out"] + ".mp4", flush=True)
    del ren; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", required=True); ap.add_argument("--gpu", default="0")
    ap.add_argument("--res", nargs=2, type=int, default=[1280, 720]); ap.add_argument("--fov", type=float, default=55.0); ap.add_argument("--elev", type=float, default=35.0)
    ap.add_argument("--margin", type=float, default=0.08); ap.add_argument("--dist_scale", type=float, default=1.0); ap.add_argument("--point_px", type=int, default=3)
    ap.add_argument("--stride", type=int, default=4); ap.add_argument("--frustum_frac", type=float, default=0.06); ap.add_argument("--fps", type=int, default=10); ap.add_argument("--frustum_vfov", type=float, default=None)   # [11-21] frustum 고정 세로 화각 (viser 기본 60), 없으면 실제 focal
    a = ap.parse_args(); os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    import torch
    for job in json.load(open(a.jobs)):
        if os.path.isfile(job["out"] + (".png" if job.get("mode", "image") == "image" else ".mp4")):
            continue
        run(job, a, torch)
