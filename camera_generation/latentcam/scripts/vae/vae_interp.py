"""Latent interpolation between the TWO MOST DIFFERENT trajectories (by camera-center
path shape) among sampled DL3DV segments. Shows endpoints overlay + interpolation morph."""

import os as _os, sys as _sys, glob as _glob  # scripts/: sibling-module resolution across subfolders
_SCR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _d in [_SCR, *sorted(p for p in _glob.glob(_os.path.join(_SCR, '*')) if _os.path.isdir(p))]:
    if _d not in _sys.path: _sys.path.append(_d)

import os, os.path as osp, sys
sys.path.insert(0, osp.join(osp.dirname(__file__), '..', '..', 'main'))
sys.path.insert(0, osp.join(osp.dirname(__file__), '..', '..'))
import numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

import config as C
cfg = C.cfg; cfg.geo_encoder = None; cfg.max_scenes = 16
from dataset_dl3dv import CamDataset
from models.vae_intr_large import CameraVAE
from utils.data_utils import out_to_trajectory

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = osp.join(osp.dirname(__file__), 'vae_interp.png')


def centers(cp):   # (B,T,11) -> (B,T,3) camera centers in normalized first-frame space
    B = cp.shape[0]
    w2c = out_to_trajectory(cp[:, :, :9], torch.ones(B, 1), torch.eye(4)[None].repeat(B, 1, 1), device='cpu')
    return torch.linalg.inv(w2c)[:, :, :3, 3]


def path_dissim(ca, cb):
    """scale-normalized shape distance between two center paths."""
    a = (ca - ca[0]); b = (cb - cb[0])
    a = a / (a.norm(dim=-1).mean() + 1e-6); b = b / (b.norm(dim=-1).mean() + 1e-6)
    return (a - b).norm(dim=-1).mean().item()


def main():
    ds = CamDataset(cfg)
    # one segment per distinct scene for motion variety
    seen, picks = set(), []
    for i in range(len(ds)):
        sc = ds.samples[i][0]
        if sc not in seen:
            seen.add(sc); picks.append(i)
    cams = torch.stack([ds[i]['cam_param'] for i in picks])
    caps = [ds.samples[i][3] for i in picks]
    cen = centers(cams)

    # most-different pair by path shape
    best, bi, bj = -1, 0, 1
    for a in range(len(picks)):
        for b in range(a + 1, len(picks)):
            d = path_dissim(cen[a], cen[b])
            if d > best:
                best, bi, bj = d, a, b
    print(f"picked most-different pair: #{bi} vs #{bj}  (path dissim={best:.3f})")
    print(f"  A cap: {caps[bi][:90]}")
    print(f"  B cap: {caps[bj][:90]}")

    vae = CameraVAE(latent_dim=cfg.cam_dim).to(dev)
    vae.load_state_dict(torch.load(cfg.vae_ckpt_path, map_location=dev)); vae.eval()
    with torch.no_grad():
        z1 = vae.encode(cams[bi:bi+1].to(dev)); z2 = vae.encode(cams[bj:bj+1].to(dev))
        alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        interp = [vae.decode((1 - a) * z1 + a * z2).cpu() for a in alphas]

    fig = plt.figure(figsize=(18, 6))
    # panel 0: endpoints overlay
    ax = fig.add_subplot(2, 4, 1)
    A, B = cen[bi].numpy(), cen[bj].numpy()
    ax.plot(A[:, 0], A[:, 2], '-o', ms=2, c='tab:blue', label=f'A #{bi}')
    ax.plot(B[:, 0], B[:, 2], '-o', ms=2, c='tab:red', label=f'B #{bj}')
    ax.scatter(*A[0, [0, 2]], c='k', s=40, marker='*'); ax.scatter(*B[0, [0, 2]], c='k', s=40, marker='*')
    ax.set_title(f'endpoints (dissim={best:.2f})', fontsize=9); ax.legend(fontsize=7); ax.set_aspect('equal', 'datalim')
    # overlay of all interpolations
    axo = fig.add_subplot(2, 4, 5)
    for a, cp in zip(alphas, interp):
        cc = centers(cp)[0].numpy()
        axo.plot(cc[:, 0], cc[:, 2], '-', lw=1.5, c=plt.cm.plasma(a), label=f'{a}')
    axo.set_title('all interp overlay', fontsize=9); axo.legend(fontsize=6, ncol=2); axo.set_aspect('equal', 'datalim')
    # individual steps
    for c, (a, cp) in enumerate(zip(alphas, interp)):
        ax = fig.add_subplot(2, 4, (2, 3, 4, 6, 7, 8)[c])
        cc = centers(cp)[0].numpy()
        ax.plot(cc[:, 0], cc[:, 2], '-o', ms=2, c=plt.cm.plasma(a))
        ax.scatter(*cc[0, [0, 2]], c='k', s=30, marker='*')
        ax.set_title(f'a={a}', fontsize=9); ax.set_aspect('equal', 'datalim')
    fig.suptitle(f'VAE latent interpolation A#{bi} -> B#{bj} (camera centers, x-z top-down)')
    fig.tight_layout()
    fig.savefig(OUT, dpi=110, bbox_inches='tight')
    print('saved:', OUT)


MAIN_RUN = ('/data1/cympyc1785/LatentCamVid/camera_generation/latentcam/results/'
            '20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc')


def main_v6(a):
    """[11-19] v6 subject-centric 세그 두 개 (카메라 이동 방향 각도가 큰 쌍) 를 main run 의 Cam-VAE 로 encode →
    latent 선형 보간 n 개 (양 끝 = 두 카메라 recon) 를 viser 로 띄운다. GT 두 개는 회색. alpha 슬라이더로 연속 보간.
    VAE·데이터 전처리는 main run config.yaml 을 hydra 로 그대로 펼쳐 학습과 같게 (CamDataset.from_segments)."""
    import json, random, yaml, time
    os.makedirs(a.out_dir, exist_ok=True)
    from hydra_cfg import load_cfg
    import viser, viser.transforms as vtf
    RUNTIME = {"cur_dir", "root_dir", "data_dir", "ckpt_root", "dataset_dir_list"}
    c = yaml.safe_load(open(f"{a.run}/config.yaml"))

    def _v(v):
        if v is None: return "null"
        if isinstance(v, bool): return "true" if v else "false"
        if isinstance(v, list): return "[" + ",".join(_v(x) for x in v) + "]"
        if isinstance(v, str) and (v == "" or any(ch in v for ch in " ,[]{}()'\"=:")): return "'" + v.replace("'", "\\'") + "'"
        return str(v)
    cfg6, _ = load_cfg(overrides=[f"{k}={_v(v)}" for k, v in c.items() if k not in RUNTIME])
    root = cfg6.dl3dv_root
    segs = [l.strip().rsplit('/', 1) for l in open(a.seg_list) if l.strip()]
    random.Random(a.seed).shuffle(segs)
    cand = []
    for ch, k in segs:                                   # subject-centric = target_track_oc valid
        f = osp.join(root, ch, 'da3', 'target_track_oc.npz')
        if not osp.isfile(f): continue
        t = np.load(f, allow_pickle=True); v = {str(x): bool(y) for x, y in zip(t['keys'], t['valid'])}
        if v.get(k, False): cand.append((ch, k))
        if len(cand) >= a.n_cand: break
    if a.pair:
        cand = [tuple(p.rsplit('/', 1)) for p in a.pair.split(',')]
    ds = CamDataset.from_segments(cfg6, cand, type='test')
    cams, names, caps, Ks = [], [], [], []   # Ks = 원본 내부 파라미터 (cam_param 9:11 은 이것에 대한 focal 비율)
    for i in range(len(ds)):
        sc, s, e, cap, dn = ds.samples[i]
        o = ds[i]; cams.append(o['cam_param']); names.append(dn); caps.append(cap)
        Ks.append(o['intrinsics'].reshape(-1, 3, 3)[0].float() if 'intrinsics' in o else torch.tensor([[640 * 0.76, 0, 320], [0, 360 * 1.32, 180], [0, 0, 1.0]]))
    cams = torch.stack(cams).float(); cen = centers(cams)
    cen_full = cen
    if a.plane == 'xz':   # [11-19 사용자 "위아래 말고 수평으로 복잡하게"] 수평면 = frame-0 카메라 x-z (위 = -y) 에 투영해 L·방향·굽음 계산
        vert = cen[:, :, 1].amax(1) - cen[:, :, 1].amin(1)
        cen = cen.clone(); cen[:, :, 1] = 0
    d = cen[:, -1] - cen[:, 0]; L = d.norm(dim=-1)
    u = d / L[:, None].clamp(min=1e-6)
    seglen = (cen[:, 1:] - cen[:, :-1]).norm(dim=-1).sum(1); tort = seglen / L.clamp(min=1e-6)
    angf = lambda x, y: float(torch.rad2deg(torch.acos((u[x] * u[y]).sum().clamp(-1, 1))))
    if a.pair:
        pairs = [(0, 1)]
    else:   # [11-19 사용자] 끝 카메라가 멀리 감 (이동 L 상위 50 %, 두 L 비 ≥ 0.6) · 두 궤적이 너무 벌어지지 않음 (각도 [min,max] ∧ 끝 카메라 간 거리 ≤ max_gap × 평균 L)
        #   · 모양 복잡 (굽음 ≥ 중앙값) → min(L) 큰 순 n_pairs 쌍 (한 세그 최대 2 회)
        mv = (L >= L.median()) & (tort >= tort.quantile(a.tort_q))
        if a.plane == 'xz':   # 위아래 이동이 수평 경로 길이의 max_vert 배 이하인 것만
            mv = mv & (vert / seglen.clamp(min=1e-6) <= a.max_vert)
        ok = torch.nonzero(mv).flatten().tolist(); cand_p = []   # [11-19] --tort_q (기본 0.5 = 중앙값, 예전 그대로)
        for x in ok:
            for y in ok:
                if y <= x: continue
                g = angf(x, y); lr = float(min(L[x], L[y]) / max(L[x], L[y])); gap = float((cen[x, -1] - cen[y, -1]).norm() / ((L[x] + L[y]) / 2))
                if a.min_angle <= g <= a.max_angle and lr >= 0.6 and gap <= a.max_gap:
                    cand_p.append((float(min(L[x], L[y])) if a.rank == 'len' else float(tort[x] + tort[y]), x, y))   # [11-19] --rank tort = 굽음 합 큰 순
        if a.rank == 'random':   # [11-19 사용자 "랜덤하게 더 찾아서"] 조건 통과 쌍을 --seed 로 섞어서
            random.Random(a.seed).shuffle(cand_p)
        else:
            cand_p.sort(reverse=True)
        used = {}; pairs = []
        for _, x, y in cand_p:
            if used.get(x, 0) < 2 and used.get(y, 0) < 2:
                pairs.append((x, y)); used[x] = used.get(x, 0) + 1; used[y] = used.get(y, 0) + 1
            if len(pairs) >= a.n_pairs: break
        print(f"후보 세그 {len(ok)} · 조건 통과 쌍 {len(cand_p)} · 표시 {len(pairs)}", flush=True)

    vae = CameraVAE(latent_dim=cfg6.cam_dim, up_mode=str(getattr(cfg6, 'vae_up_mode', 'nearest') or 'nearest'),
                    pad_end=int(getattr(cfg6, 'vae_pad_end', 0) or 0), pad_mode=str(getattr(cfg6, 'vae_pad_mode', 'zeros') or 'zeros')).to(dev)
    vae.load_state_dict(torch.load(cfg6.vae_ckpt_path, map_location=dev)); vae.eval()
    with torch.no_grad():
        Z = vae.encode(cams.to(dev))
    dec = lambda x, y, al: torch.no_grad()(lambda: vae.decode((1 - al) * Z[x:x + 1] + al * Z[y:y + 1]).cpu())()
    alphas = np.linspace(0, 1, a.n).tolist()

    def c2w(cp):
        w2c = out_to_trajectory(cp[:, :, :9], torch.ones(1, 1), torch.eye(4)[None], device='cpu', anchor_frame0=True)[0]   # [11-19 사용자] 첫 카메라 = I 로 좌표계 통일 (decode 오차로 frame 0 이 어긋나던 것)
        return torch.linalg.inv(w2c).detach().numpy()

    info = []
    for k, (x, y) in enumerate(pairs):
        gap = float((cen[x, -1] - cen[y, -1]).norm() / ((L[x] + L[y]) / 2))
        info.append(dict(k=k, A=names[x], B=names[y], angle_deg=angf(x, y), L_A=float(L[x]), L_B=float(L[y]), end_gap_norm=gap,
                         tort_A=float(tort[x]), tort_B=float(tort[y]), caption_A=caps[x], caption_B=caps[y]))
        print(f"[{k}] {names[x]} vs {names[y]}  각도 {info[-1]['angle_deg']:.1f}° · L {float(L[x]):.2f}/{float(L[y]):.2f} · 끝 간격 {gap:.2f} · 굽음 {float(tort[x]):.2f}/{float(tort[y]):.2f}", flush=True)

    server = viser.ViserServer(host='0.0.0.0', port=a.port)
    server.scene.set_up_direction("-y")
    md = server.gui.add_markdown("")
    H = {"pair": [], "gt": [], "live": [], "interp": {}}

    # [11-19 사용자 "이전에 카메라 띄우려고 썼던 viser 코드 재활용"] frustum = viser_val_cameras.add_frustums (GL c2w · fx,fy,w,h 그대로),
    #   프레임 색 = viser_cloud.color_ramp + PLAN_COLOR_START/END (frame 0 빨강 → 끝 파랑). (opacity 인자는 남겨 두되 기본 1 = 안 씀, 11-19 사용자 "투명도 빼줘").
    sys.path[:0] = [osp.join(osp.dirname(osp.abspath(__file__)), '..', 'viewer'), '/data1/cympyc1785/LatentCamVid/camera_generation/dataset/viz']
    from viser_val_cameras import add_frustums, _GL2CV
    from viser_cloud import color_ramp, PLAN_COLOR_START, PLAN_COLOR_END
    W0, H0 = 640, 360

    def draw(prefix, M, col, fr, fx, fy, every=4, width=None, opacity=1.0):
        hs = []; T = len(M); ramp = color_ramp(PLAN_COLOR_START, PLAN_COLOR_END, T)
        for t in list(range(0, T, every)) + ([T - 1] if (T - 1) % every else []):
            c = np.asarray(col if col is not None else ramp[t], float); c = np.rint(c * opacity + 255.0 * (1.0 - opacity)).astype(int)
            hs += add_frustums(server, f"{prefix}/f{t:02d}", (M[t:t + 1] @ _GL2CV), fx, fy, W0, H0, tuple(int(v) for v in c),
                               scale=fr * float(gs.value), line_width=float(gw.value) if width is None else width)
        return hs

    # [11-19 사용자 "focal length 도 통일"] 모든 쌍·궤적 (보간·GT·연속) 이 같은 focal = 후보 영상 원본 K 의 중앙값
    FX = float(torch.stack([k[0, 0] for k in Ks]).median()); FY = float(torch.stack([k[1, 1] for k in Ks]).median())
    print(f"공통 focal fx {FX:.1f} fy {FY:.1f} ({W0}x{H0})", flush=True)

    def traj(x, y, al):
        return c2w(dec(x, y, al)), FX, FY

    def clear(key):
        for h in H[key]:
            h.remove()
        H[key] = []

    st = {"k": 0, "fr": 0.05}
    sp = server.gui.add_slider("후보 쌍", min=0, max=max(len(pairs) - 1, 0), step=1, initial_value=0)
    sl = server.gui.add_slider("alpha (연속 보간)", min=0.0, max=1.0, step=0.05, initial_value=0.5)
    tg = server.gui.add_checkbox("GT 보이기", initial_value=False)
    lv = server.gui.add_checkbox("연속 보간 (초록) 보이기", initial_value=True)
    gs = server.gui.add_slider("frustum 크기 (배율)", min=0.1, max=4.0, step=0.1, initial_value=1.0)
    gw = server.gui.add_slider("frustum 두께", min=0.5, max=10.0, step=0.5, initial_value=2.0)

    def show_live():
        clear("live"); x, y = pairs[st["k"]]; M, fx, fy = traj(x, y, float(sl.value)); H["live"] = draw("/live", M, (40, 200, 60), st["fr"], fx, fy)
        for h in H["live"]:
            h.visible = bool(lv.value)

    def show_pair(k):
        st["k"] = k; x, y = pairs[k]; it = info[k]
        clear("pair"); clear("gt")
        st["fr"] = 0.04 * float(max(np.abs(c2w(cams[x:x + 1])[:, :3, 3]).max(), np.abs(c2w(cams[y:y + 1])[:, :3, 3]).max(), 1e-3))
        H["interp"] = {}
        for al in alphas:   # [11-19 사용자] 투명도 뺌 — 전부 같은 gradation
            M, fx, fy = traj(x, y, al); H["interp"][al] = draw(f"/interp/a{al:.2f}", M, None, st["fr"], fx, fy); H["pair"] += H["interp"][al]
        H["gt"] = (draw("/gt/A", c2w(cams[x:x + 1]), (120, 120, 120), st["fr"], FX, FY)
                   + draw("/gt/B", c2w(cams[y:y + 1]), (60, 60, 60), st["fr"], FX, FY))
        for h in H["gt"]:
            h.visible = bool(tg.value)
        md.content = (f"**쌍 {k + 1}/{len(pairs)}** · 각도 {it['angle_deg']:.1f}° · 이동 {it['L_A']:.2f} / {it['L_B']:.2f} · 끝 간격 {it['end_gap_norm']:.2f} · 굽음 {it['tort_A']:.2f} / {it['tort_B']:.2f}<br>"
                      f"**A** (α=0) {it['A']}<br>{it['caption_A'][:170]}<br><br>**B** (α=1) {it['B']}<br>{it['caption_B'][:170]}<br><br>"
                      f"VAE {osp.basename(osp.dirname(osp.dirname(cfg6.vae_ckpt_path)))} · 보간 {a.n} 개 (양 끝 = recon)")
        show_live()

    @sp.on_update
    def _(_e):
        show_pair(int(sp.value))

    @sl.on_update
    def _(_e):
        show_live()

    @tg.on_update
    def _(_e):
        for h in H["gt"]:
            h.visible = bool(tg.value)

    @gs.on_update
    def _(_e):
        show_pair(st["k"])

    @gw.on_update
    def _(_e):
        show_pair(st["k"])

    @lv.on_update
    def _(_e):
        for h in H["live"]:
            h.visible = bool(lv.value)
    # [11-19 사용자 "layered screenshot … 이전처럼 viser_shots 에"] = dataset/viz/viser_cloud.py 의 screenshot 폴더와 같은 방식:
    #   get_render(transport_format="png") = 투명 배경 RGBA, 레이어 = 보이는 handle 중 그 묶음만 남기고 잠깐 끈 뒤 렌더 → 원래대로.
    with server.gui.add_folder("screenshot"):
        sw = server.gui.add_number("width (0=browser)", initial_value=0, min=0, max=4096, step=1)
        sh = server.gui.add_number("height (0=browser)", initial_value=0, min=0, max=4096, step=1)
        b1 = server.gui.add_button("save PNG (transparent bg)")
        b2 = server.gui.add_button("layered screenshot")
        sinfo = server.gui.add_text("saved", initial_value="", disabled=True)

    def _render(client):
        cam = client.camera; W = int(sw.value) or int(cam.image_width); Hh = int(sh.value) or int(cam.image_height)
        return client.get_render(height=Hh, width=W, wxyz=cam.wxyz, position=cam.position, fov=cam.fov, transport_format="png")

    def _save(rgba, f):
        from PIL import Image
        Image.fromarray(np.asarray(rgba, dtype=np.uint8), "RGBA" if rgba.shape[-1] == 4 else "RGB").save(f)

    def _tag():
        return f"vae_pair{st['k']:02d}_{time.strftime('%Y%m%d_%H%M%S')}"

    @b1.on_click
    def _(event):
        if event.client is None: return
        os.makedirs(a.shot_dir, exist_ok=True); f = osp.join(a.shot_dir, f"{_tag()}.png"); _save(_render(event.client), f)
        sinfo.value = f; print(f"screenshot -> {f}", flush=True)

    @b2.on_click
    def _(event):
        if event.client is None: return
        groups = {f"a{al:.2f}": H["interp"].get(al, []) for al in alphas}
        groups.update({"recon_AB": H["interp"].get(alphas[0], []) + H["interp"].get(alphas[-1], []), "interp_all": [h for v in H["interp"].values() for h in v],
                       "live": list(H["live"]), "gt": list(H["gt"])})
        every = {id(h): h for g in groups.values() for h in g}; orig = {k: bool(h.visible) for k, h in every.items()}
        d = osp.join(a.shot_dir, f"{_tag()}_layers"); os.makedirs(d, exist_ok=True)
        try:
            for name in list(groups) + ["all"]:
                on = set(every) if name == "all" else {id(h) for h in groups[name]}
                for k, h in every.items():
                    h.visible = orig[k] and (k in on) if name == "all" else (k in on)   # 레이어는 꺼 둔 것 (GT 등) 도 켜서 찍는다, all = 화면 그대로
                server.flush(); time.sleep(0.4)
                _save(_render(event.client), osp.join(d, f"{name}.png"))
        finally:
            for k, h in every.items():
                h.visible = orig[k]
            server.flush()
        json.dump(info[st["k"]], open(osp.join(d, "pair.json"), "w"), indent=1, ensure_ascii=False)
        sinfo.value = d; print(f"layered screenshot -> {d}", flush=True)
    show_pair(0)
    json.dump(dict(pairs=info, alphas=alphas, vae=cfg6.vae_ckpt_path, run=a.run, crit=dict(min_angle=a.min_angle, max_angle=a.max_angle, max_gap=a.max_gap)),
              open(osp.join(a.out_dir, 'vae_interp_v6_pairs.json'), 'w'), indent=1, ensure_ascii=False)
    print(f"viser http://<server>:{a.port}  (Ctrl-C 로 종료)", flush=True)
    while True:
        time.sleep(3600)


if __name__ == '__main__':
    if len(sys.argv) > 1:   # [11-19] 인자 있으면 v6 + viser 분기, 없으면 예전 그대로 (DL3DV matplotlib)
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument('--v6', action='store_true'); ap.add_argument('--run', default=MAIN_RUN)
        ap.add_argument('--seg_list', default='/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/seg_list_dynpose_test_v6.txt')
        ap.add_argument('--n_cand', type=int, default=200); ap.add_argument('--n', type=int, default=5); ap.add_argument('--seed', type=int, default=0)
        ap.add_argument('--pair', default='', help='"dynpose/<vid>/<key>,dynpose/<vid>/<key>" 로 직접 지정')
        ap.add_argument('--port', type=int, default=8090); ap.add_argument('--min_angle', type=float, default=30.0); ap.add_argument('--max_gap', type=float, default=1.0); ap.add_argument('--n_pairs', type=int, default=10); ap.add_argument('--tort_q', type=float, default=0.5); ap.add_argument('--rank', default='len', choices=['len', 'tort', 'random']); ap.add_argument('--plane', default='3d', choices=['3d', 'xz']); ap.add_argument('--max_vert', type=float, default=0.3); ap.add_argument('--shot_dir', default='/data1/cympyc1785/LatentCamVid/results/viser_shots'); ap.add_argument('--max_angle', type=float, default=90.0); ap.add_argument('--out_dir', default='/data1/cympyc1785/LatentCamVid/tmp/vae_viser')
        main_v6(ap.parse_args())
    else:
        main()
