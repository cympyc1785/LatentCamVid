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
    cams, names, caps = [], [], []
    for i in range(len(ds)):
        sc, s, e, cap, dn = ds.samples[i]
        cams.append(ds[i]['cam_param']); names.append(dn); caps.append(cap)
    cams = torch.stack(cams).float(); cen = centers(cams)
    d = cen[:, -1] - cen[:, 0]; L = d.norm(dim=-1)
    if a.pair:
        bi, bj, ang = 0, 1, float(torch.rad2deg(torch.acos((d[0] / L[0] * d[1] / L[1]).sum().clamp(-1, 1))))
    else:   # [11-19 사용자 "90도 이하 · 복잡한 형태 두 개"] 이동 충분 (상위 50 %) ∧ 경로가 굽은 것 (길이/직선거리 상위 25 %) 중
        #   이동 방향 각도가 [min_angle, max_angle] 안인 쌍에서 두 굽음 합이 가장 큰 쌍
        seglen = (cen[:, 1:] - cen[:, :-1]).norm(dim=-1).sum(1); tort = seglen / L.clamp(min=1e-6)
        mv = L >= L.median(); thr = tort[mv].quantile(0.75)
        ok = torch.nonzero(mv & (tort >= thr)).flatten().tolist(); u = d / L[:, None].clamp(min=1e-6)
        best, ang, bi, bj = -1, -1, ok[0], ok[1]
        for x in ok:
            for y in ok:
                if y <= x: continue
                g = float(torch.rad2deg(torch.acos((u[x] * u[y]).sum().clamp(-1, 1))))
                if a.min_angle <= g <= a.max_angle and float(tort[x] + tort[y]) > best: best, ang, bi, bj = float(tort[x] + tort[y]), g, x, y
        print(f"후보 {len(ok)} (굽음 ≥ {float(thr):.2f}) · 고른 쌍 굽음 {float(tort[bi]):.2f} / {float(tort[bj]):.2f}", flush=True)
    print(f"pair: {names[bi]}  vs  {names[bj]}  (이동 방향 각도 {ang:.1f}°)\n  A: {caps[bi][:120]}\n  B: {caps[bj][:120]}", flush=True)

    vae = CameraVAE(latent_dim=cfg6.cam_dim, up_mode=str(getattr(cfg6, 'vae_up_mode', 'nearest') or 'nearest'),
                    pad_end=int(getattr(cfg6, 'vae_pad_end', 0) or 0), pad_mode=str(getattr(cfg6, 'vae_pad_mode', 'zeros') or 'zeros')).to(dev)
    vae.load_state_dict(torch.load(cfg6.vae_ckpt_path, map_location=dev)); vae.eval()
    with torch.no_grad():
        z1 = vae.encode(cams[bi:bi + 1].to(dev)); z2 = vae.encode(cams[bj:bj + 1].to(dev))
    dec = lambda al: torch.no_grad()(lambda: vae.decode((1 - al) * z1 + al * z2).cpu())()
    alphas = np.linspace(0, 1, a.n).tolist()

    def c2w(cp):
        w2c = out_to_trajectory(cp[:, :, :9], torch.ones(1, 1), torch.eye(4)[None], device='cpu')[0]
        return torch.linalg.inv(w2c).detach().numpy()
    sc = float(max(np.abs(c2w(cams[bi:bi + 1])[:, :3, 3]).max(), np.abs(c2w(cams[bj:bj + 1])[:, :3, 3]).max(), 1e-3))
    fr = sc * 0.06

    server = viser.ViserServer(host='0.0.0.0', port=a.port)
    server.scene.set_up_direction("-y")
    server.gui.add_markdown(f"**A** {names[bi]}<br>{caps[bi][:160]}<br><br>**B** {names[bj]}<br>{caps[bj][:160]}<br><br>이동 방향 각도 {ang:.1f}° · VAE {osp.basename(osp.dirname(osp.dirname(cfg6.vae_ckpt_path)))}")

    def draw(prefix, M, col, every=4, width=3.0):
        P = M[:, :3, 3]; hs = []
        hs.append(server.scene.add_line_segments(f"{prefix}/path", points=np.stack([P[:-1], P[1:]], 1), colors=col, line_width=width))
        for t in list(range(0, len(M), every)) + [len(M) - 1]:
            hs.append(server.scene.add_camera_frustum(f"{prefix}/f{t:02d}", fov=np.deg2rad(50), aspect=16 / 9, scale=fr * (1.6 if t in (0, len(M) - 1) else 1.0),
                                            wxyz=vtf.SO3.from_matrix(M[t, :3, :3]).wxyz, position=M[t, :3, 3], color=col))
        return hs
    cmap = matplotlib.colormaps['coolwarm']
    for al in alphas:
        col = tuple(int(255 * x) for x in cmap(al)[:3])
        draw(f"/interp/a{al:.2f}", c2w(dec(al)), col)
    gth = draw("/gt/A", c2w(cams[bi:bi + 1]), (120, 120, 120), width=1.5) + draw("/gt/B", c2w(cams[bj:bj + 1]), (60, 60, 60), width=1.5)
    for h in gth:
        h.visible = False   # [11-19] GT 기본 끔 (체크박스로 켬)
    sl = server.gui.add_slider("alpha (연속 보간)", min=0.0, max=1.0, step=0.05, initial_value=0.5)
    tg = server.gui.add_checkbox("GT 보이기", initial_value=False)

    @sl.on_update
    def _(_e):
        draw("/live", c2w(dec(float(sl.value))), (40, 200, 60), width=4.0)

    @tg.on_update
    def _(_e):
        for h in gth:
            h.visible = tg.value
    draw("/live", c2w(dec(0.5)), (40, 200, 60), width=4.0)
    json.dump(dict(A=names[bi], B=names[bj], angle_deg=ang, alphas=alphas, caption_A=caps[bi], caption_B=caps[bj], vae=cfg6.vae_ckpt_path, run=a.run),
              open(osp.join(a.out_dir, 'vae_interp_v6_pair.json'), 'w'), indent=1, ensure_ascii=False)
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
        ap.add_argument('--port', type=int, default=8090); ap.add_argument('--min_angle', type=float, default=45.0); ap.add_argument('--max_angle', type=float, default=90.0); ap.add_argument('--out_dir', default='/data1/cympyc1785/LatentCamVid/tmp/vae_viser')
        main_v6(ap.parse_args())
    else:
        main()
