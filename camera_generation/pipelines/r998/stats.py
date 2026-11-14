"""(R998, 일회성 조사) ReCamMaster MultiCamVideo 를 CamxTime (R971 label_v5) 규칙으로 preset 분류하면 분포·확장 가능 개수는?
단계: exact  = 기존 R651 n100 장면 (graph track·S·up 있음) 의 모든 카메라를 R971 preset_v2(v3,v4,v5) 로 정확 판정
      approx = 전체 장면 카메라 파일만으로 근사 판정 (subject = 전 카메라 광축 최소제곱 pivot, 정지 가정 · S = c·L, L = frame0 카메라-pivot 거리)
      → exact 와 비교해 근사 일치율 확인. CPU 만.
사용: python stats.py exact,approx"""
import glob, json, os, sys, importlib.util, collections
import numpy as np
from multiprocessing import Pool
R = "/data1/cympyc1785/LatentCamVid"; O = f"{R}/tmp/r998"
MC = "/data1/cympyc1785/data/MultiCamVideo/MultiCamVideo-Dataset/train"; B = "/data1/cympyc1785/data/r651_rc_first49_n100"
IDX = np.arange(49)


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    src = open(path).read().split('\nif __name__ == "__main__":')[0]
    exec(compile(src, path, "exec"), m.__dict__); return m


R651 = _load("r651", f"{O}/r651src/r651/run.py")      # cams · ue_to_cv · motion (R651 select 와 같은 함수)
R971 = _load("r971", f"{R}/camera_generation/pipelines/r971/run.py")          # preset_v2 (label_v5 규칙)
lab = lambda P, q, S, up, free: R971.preset_v2(P, q, S, up, free, True, True, True)


def rot_deg(c):
    r = np.linalg.inv(c[0]) @ c[-1]; return float(np.degrees(np.arccos(np.clip((np.trace(r[:3, :3]) - 1) / 2, -1, 1))))


def pivot(Cs):
    p = np.concatenate([c[:, :3, 3] for c in Cs]); f = np.concatenate([c[:, :3, 2] for c in Cs])
    A = sum(np.eye(3) - np.outer(v, v) for v in f); b = sum((np.eye(3) - np.outer(v, v)) @ x for v, x in zip(f, p))
    return np.linalg.solve(A, b)


def scene_approx(sid, cS=None):
    """sid = 'f18_aperture10/scene1'. 반환: 카메라별 (이동 m, 회전°, frame0 그룹, 근사 preset)."""
    try:
        names, C = R651.cams(f"{MC}/{sid}")
    except Exception as e:
        return dict(sid=sid, err=str(e))
    C = {n: C[n][IDX] for n in names}
    # frame0 그룹 (R651: target 은 source 와 frame0 공유)
    groups = []
    for n in names:
        for g in groups:
            if np.allclose(C[g[0]][0], C[n][0], atol=1e-3):
                g.append(n); break
        else:
            groups.append([n])
    piv = pivot([C[n] for n in names])
    up = np.array([0, 0, 1.0])   # UE world z = 위 (ue_to_cv 는 카메라 축만 바꾸고 world 는 UE 그대로, cm→m)
    out = []
    for n in names:
        c = C[n]; L = float(np.linalg.norm(c[0, :3, 3] - piv)); S = (cS or 1.0) * L
        free = rot_deg(c) < 3.0
        q = np.repeat(piv[None], 49, 0)
        name, info = lab(c, q, S, up, free)
        t, a = R651.motion(c)
        gi = [i for i, g in enumerate(groups) if n in g][0]
        out.append(dict(cam=n, move=round(t, 3), rot=round(a, 2), g0=gi, preset=name, free=free, L=round(L, 2), **info))
    return dict(sid=sid, n=len(names), ngroups=len(groups), gsize=[len(g) for g in groups], cams=out,
                nvid=len(glob.glob(f"{MC}/{sid}/videos/*.mp4")))


def stage_exact():
    """기존 100 장면: graph 좌표 (frame0=I, DA3) 에서 모든 카메라 GT 상대 c2w × k → preset_v2(v5). track = target_track (dyn anchor), S = graph S, up = T_wg e_z."""
    sel = json.load(open(f"{B}/select.json")); rows = []; cal = []
    for o in sel:
        s = o["scene"]; d = f"{B}/corpus/dynpose/{s}/da3"
        g = json.load(open(f"{B}/graph/{s}/scene_graph.json")); S = float(g["scale"]["S"])
        up = np.asarray(g["frames"]["T_wg"], float)[:3, 2]
        tt = np.load(f"{d}/target_track.npz"); tr = tt["track_world"][0].astype(float)
        tp = np.load(f"{d}/target_poses.npz"); gt = np.load(f"{B}/gt/{s}.npz")
        Pk = np.linalg.inv(tp["extrinsics"][0].astype(float))[:, :3, 3]; Pg = gt["tgt_c2w"][0][:, :3, 3]
        k = float((Pk * Pg).sum() / (Pg * Pg).sum())
        names, C = R651.cams(f"{MC}/{o['scene_id']}"); C = {n: C[n][IDX] for n in names}
        # 근사 판정과 비교용 (world = UE 절대 → src frame0 기준 상대)
        apx = {r["cam"]: r for r in scene_approx(o["scene_id"])["cams"]}
        inv0 = np.linalg.inv(C[o["src"]][0]); piv_rel = None
        Cs = [C[n] for n in names]; pv = pivot(Cs); piv_rel = (inv0 @ np.r_[pv, 1])[:3]
        L_src = float(np.linalg.norm(piv_rel)); cal.append(dict(scene=s, k=k, S_m=S / k, L_src=L_src, q0_m=(tr[0] / k).tolist(), piv=piv_rel.tolist(),
                                                                piv_err_m=float(np.linalg.norm(tr[0] / k - piv_rel)), subj_move_m=float(np.linalg.norm(tr[-1] - tr[0]) / k)))
        for n in names:
            shared = np.allclose(C[n][0], C[o["src"]][0], atol=1e-3)
            P = inv0[None] @ C[n]; P[:, :3, 3] *= k
            free = rot_deg(C[n]) < 3.0
            name, info = lab(P, tr, S, up, free)
            role = "src" if n == o["src"] else ("tgt" if n in o["tgts"] else "unused")
            rows.append(dict(scene=s, sid=o["scene_id"], cam=n, role=role, shared0=bool(shared), preset=name, free=free,
                             move=apx[n]["move"], rot=apx[n]["rot"], **info))
    json.dump(dict(rows=rows, cal=cal), open(f"{O}/exact.json", "w"), indent=0)
    c = collections.Counter(r["preset"] for r in rows if r["role"] == "tgt"); print("현 300 tgt (exact v5):", dict(c.most_common()))
    sm = np.array([x["S_m"] / x["L_src"] for x in cal]); print("S_m/L_src median", np.median(sm), "q1 q3", np.percentile(sm, [25, 75]))
    print("pivot-subject 거리/L median", np.median([x["piv_err_m"] / x["L_src"] for x in cal]))


def stage_approx():
    cS = float(os.environ.get("CS", "0"))
    if not cS:
        cal = json.load(open(f"{O}/exact.json"))["cal"]; cS = float(np.median([x["S_m"] / x["L_src"] for x in cal]))
    sids = sorted(f"{os.path.basename(os.path.dirname(d))}/{os.path.basename(d)}" for d in glob.glob(f"{MC}/*/scene*"))
    from functools import partial
    with Pool(16) as p:
        res = p.map(partial(scene_approx, cS=cS), sids, chunksize=20)
    json.dump(dict(cS=cS, scenes=res), open(f"{O}/approx.json", "w"))
    print("cS", cS, "scenes", len(res), "err", sum("err" in r for r in res))


if __name__ == "__main__":
    for st in sys.argv[1].split(","):
        globals()[f"stage_{st}"]()
