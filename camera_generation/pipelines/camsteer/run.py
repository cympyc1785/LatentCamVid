"""(camsteer) 이 코드가 답하는 질문: latent 가 없는 baseline (E.T.·GenDoP 등) 궤적에 Ours latent guidance 와 같은 𝒥 (R1003 joint_acc: 충돌 esdf+dyn + λ_f·framing(oc) + λ_vacc·위치가속 + λ_wacc·회전가속)
를 **카메라 공간에서** normalized one-step (c ← c − η_c ∇𝒥/‖∇𝒥‖, 충돌 표본만) 으로 걸면 충돌·FD·SiF 가 어떻게 바뀌나? (사용자 11-13 "카메라 공간 steering 은 subset 으로 먼저")
𝒥·게이트·한 걸음은 utils/collision_guidance.make_guide (mode mpgd · opt norm · iters 1 · norm_reg joint_acc) 를 그대로 부르고, decode_fn 만 카메라 섭동으로 바꾼다:
  x = (B,49,6) = [δp (gcache S 단위) · δω (so(3), world 축, c2w 좌곱)], x=0 에서 한 걸음. 첫 프레임도 자유 (latent 판 out_to_trajectory 도 frame0 를 고정하지 않음).
  fx·fy = pred json 의 fl_x·fl_y (프레임 공통 — json 이 한 값만 저장).
단계 (--stage 쉼표): steer (--src 폴더 --out 폴더 --names 파일 --eta) · calib (Ours sub212, η 스윕 → dC/S) · arms (sub500 전/후 폴더) · score · tag · boxsif · table"""
import argparse, csv, glob, json, os, subprocess, sys, time
import numpy as np

R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/camsteer"; LC = f"{R}/camera_generation/latentcam"; DS = f"{R}/camera_generation/dataset"
PL, PV = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("latentcam", "vista4d"))
C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"
OURS = f"{LC}/eval_my/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc__last__seed42__v6full_vlm"
J3 = [f"{R}/tmp/r1003b/C/J3_3x_w31_v18__{p}/seed42" for p in ("oc", "free")]
COLL_EN = f"{R}/tmp/r969/coll_entries.txt"; SUB500 = f"{L}/sub500.txt"; OC500 = f"{R}/tmp/etssb/entries_oc_sub.txt"
GC = f"{L}/gcache"
B969 = [f"{R}/tmp/r969/base/s{i}/seed42" for i in range(6)]   # R969 base = Ours (T+S+G) noise-per-entry seed 42 — J3 latent 이 같은 x_T 로 만든 기준 (tmp/r1000 BASE 의 실파일)   # r893 gcache 링크 + sub500 에 없던 scene 을 같은 build 로 채움
# 고정 설정 = tmp/r1003b/C/J3_3x_w31_v18__oc/seed42/config.yaml (w 는 η_c 로 대체)
CFG = dict(terms=["esdf", "dyn"], kw=dict(clear_vox=3.0, dyn_clear=1.1, shell_eps=0.01, clear_r=1.1), lam_f=0.1, frame_box=0.8,
           track_root=f"{C6}/dynpose", lam_vacc=1.8, lam_wacc=3.1)
SRC = {"et_rel": f"{R}/tmp/r960/eval/et_rel_tagllm", "et_ss300": f"{R}/tmp/etss300/v6/eval/et_ft_raw", "gd_rel": f"{R}/tmp/r960/eval/gendop_rel_tagllm",
       "gdv54": f"{R}/tmp/gdv54/v6/eval/gdv54", "ours": f"{L}/eval/ours_npe_src", "srccam": f"{L}/eval/srccam_pre", "pm3": f"{R}/tmp/r943/eval/PresetMath3_vlm"}   # [추가 3] VLM+MathPreset 혼합판
GLF = np.diag([1.0, -1.0, -1.0, 1.0])
vid = lambda n: n[len("dynpose_"):].rsplit("_", 1)[0]
mats = lambda p: np.array([f["transform_matrix"] for f in json.load(open(p))["frames"]], np.float64)


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + str(m); print(m, flush=True); open(f"{L}/run.out", "a").write(m + "\n")


def _evp(d, n, suf):   # [11-14 mspost] eval 폴더 d 의 세그 n 파일 — evsrc 매니페스트 폴더면 실파일, 실폴더면 예전과 같은 <d>/test/<n><suf>
    sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc
    return evsrc.path(d, n, {"_transforms_pred.json": "pred", "_transforms_ref.json": "ref", "_caption.json": "caption"}[suf])


def _ev():
    sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc
    return evsrc


def link_eval(dst, pred_src_of, names, side=OURS):
    """pred = pred_src_of(n) 폴더의 것, ref·caption = side (Ours v6 eval, VLM caption) 의 것. [11-14] 기본 = evsrc 매니페스트 (LCV_NOLINK=0 이면 예전 symlink)."""
    os.makedirs(f"{dst}/test", exist_ok=True); E = _ev()
    for n in names:
        for suf, s in (("_transforms_pred.json", pred_src_of(n)), ("_transforms_ref.json", side), ("_caption.json", side)):
            q = f"{dst}/test/{n}{suf}"
            if E.nolink():
                E.put(dst, n, suf, _evp(s, n, suf))
            elif not os.path.lexists(q):
                os.symlink(os.path.realpath(_evp(s, n, suf)), q)
    if E.nolink():
        E.flush(dst, names); return
    open(f"{dst}/test_valid.txt", "w").write("\n".join(names) + "\n")


# ------------------------------------------------------------------ steering
def so3_exp(w):
    import torch
    th = w.norm(dim=-1, keepdim=True).clamp(min=1e-12)[..., None]
    K = torch.zeros(*w.shape[:-1], 3, 3, dtype=w.dtype, device=w.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    K = K - K.transpose(-1, -2)
    I = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(K)
    return I + torch.sin(th) / th * K + (1 - torch.cos(th)) / th ** 2 * (K @ K)


def steer_batch(names, src, eta, bank, dev, stats, n_iter=1, sp=None):
    """names 의 pred (src 폴더) 를 한 걸음 (n_iter 회) steer → 새 c2w (GL) 목록, act 목록. sp = λ 덮어쓰기 {lam_vacc, lam_wacc, lam_f} (없으면 CFG).
    E0>0 (처음 충돌) 인 표본만 make_guide 에 넣는다 — 게이트가 같아 결과는 같고, 반복 (opt) 계산을 충돌 표본으로만 줄인다."""
    import torch
    sys.path.insert(0, LC); from utils import collision_guidance as CG
    sp = {**{k: CFG[k] for k in ("lam_vacc", "lam_wacc", "lam_f")}, **(sp or {})}
    if sp.get("opt") == "prox":
        n_iter_adam, n_iter = n_iter, 1   # Adam 은 make_guide 안에서 N 회 — 바깥 반복은 1 번
    js_all = [json.load(open(_pp(src, n))) for n in names]
    c2w_all = np.stack([mats(_pp(src, n)) @ GLF for n in names])   # OpenCV c2w  [11-14] evsrc 매니페스트 폴더도
    with torch.no_grad():
        act_all = np.array([bool(CG.scene_loss(torch.tensor(c2w_all[b, :, :3, 3] / bank.get(vid(n))["S"], dtype=torch.float32, device=dev), bank.get(vid(n)),
                                               CFG["terms"], **CFG["kw"]).sum() > 0) if bank.get(vid(n)) is not None else False for b, n in enumerate(names)])
    out_all = [m @ GLF for m in c2w_all]
    if not act_all.any():
        return out_all, act_all, js_all
    idx = np.where(act_all)[0]; names = [names[i] for i in idx]; js = [js_all[i] for i in idx]; c2w = c2w_all[idx]
    S = torch.tensor([bank.get(vid(n))["S"] if bank.get(vid(n)) is not None else 1.0 for n in names], dtype=torch.float32, device=dev)
    C0 = torch.tensor(c2w[:, :, :3, 3], dtype=torch.float32, device=dev); R0 = torch.tensor(c2w[:, :, :3, :3], dtype=torch.float32, device=dev)
    T = c2w.shape[1]
    fx = torch.tensor([[j["fl_x"]] * T for j in js], dtype=torch.float32, device=dev); fy = torch.tensor([[j["fl_y"]] * T for j in js], dtype=torch.float32, device=dev)
    W = torch.tensor([float(j["w"]) for j in js], device=dev); H = torch.tensor([float(j["h"]) for j in js], device=dev)

    def dec(x):
        C = C0 + S.view(-1, 1, 1) * x[..., :3]; Rc = so3_exp(x[..., 3:]) @ R0; Rw = Rc.transpose(-1, -2)
        w2c = torch.zeros(*C.shape[:2], 4, 4, device=dev); w2c[..., :3, :3] = Rw; w2c[..., :3, 3] = -torch.einsum("btij,btj->bti", Rw, C); w2c[..., 3, 3] = 1
        return {"C": C, "w2c": w2c, "fx": fx, "fy": fy, "W": W, "H": H}
    adam = sp.get("opt") == "prox"   # [mode adam] make_guide 기존 Adam prox 경로 (R969 A10 꼴: iters N · λ_z) + joint_acc reg · live 게이트 — 카메라 공간 baseline 전용
    g = CG.make_guide(bank, list(names), dec, eta, 1, (n_iter_adam if adam else 1), CFG["terms"], unknown=False, stats=stats, mode="mpgd", opt=("prox" if adam else "norm"),
                      lam_z=sp.get("lam_z", 0.0), sched="const",
                      lam_f=sp["lam_f"], frame_box=CFG["frame_box"], track_root=CFG["track_root"], norm_reg="joint_acc",
                      lam_vacc=sp["lam_vacc"], lam_wacc=sp["lam_wacc"], **CFG["kw"])
    x0 = torch.zeros(len(names), T, 6, device=dev)
    with torch.no_grad():
        E0 = torch.stack([CG.scene_loss(C0[b] / bank.get(vid(n))["S"], bank.get(vid(n)), CFG["terms"], **CFG["kw"]).sum() if bank.get(vid(n)) is not None else C0[b].sum() * 0
                          for b, n in enumerate(names)])
    x1, it_used = x0, 0
    for it in range(n_iter):   # [mode opt] 같은 normalized 한 걸음을 반복 — make_guide 게이트 (Lv>0) 가 매 걸음 충돌 중인 표본만 움직이고, 처음 충돌 아닌 표본은 끝까지 그대로;
        x2 = g(x1, 0, 1)       # 𝒥_coll = 0 이 된 표본은 멈춤, 전부 0 이면 반복 종료 (수렴). n_iter=1 = once·big 과 같은 한 걸음.
        moved = bool((x2 - x1).abs().amax() > 0); x1 = x2
        if not moved:
            break
        it_used = it + 1
    stats["iters_used"] = stats.get("iters_used", 0) + it_used
    with torch.no_grad():
        d = dec(x1); out = torch.linalg.inv(d["w2c"]).cpu().numpy().astype(np.float64)
    assert bool((E0 > 0).all())
    for k, i in enumerate(idx):
        out_all[i] = out[k] @ GLF
    return out_all, act_all, js_all


def steer(a, names=None, src=None, out=None, eta=None, jobs=None, nit=None, spec=None):
    """jobs = [(src, out), ...] 를 같은 배치 순서로 함께 돈다 (scene npz 읽기가 궤적당 계산보다 훨씬 비싸서, arm 들이 scene 을 공유)."""
    import torch
    sys.path.insert(0, LC); from utils import collision_guidance as CG
    names = names or open(a.names).read().split(); eta = a.eta if eta is None else eta
    jobs = [(j[0], j[1], j[2] if len(j) > 2 else eta) for j in (jobs or [(src or a.src, out or a.out)])]
    NIT = {o: (nit or {}).get(o, 1) for _, o, _ in jobs}; SPC = {o: (spec or {}).get(o) for _, o, _ in jobs}
    dev = torch.device(a.device); bank = CG.SceneBank(GC, dev, keep=max(a.bs, 8) + 4)
    R_ = {o: dict(stats={}, acts={}, comp=0.0, src=s) for s, o, _ in jobs}; tload = 0.0
    for s, o, _ in jobs:
        os.makedirs(f"{o}/test", exist_ok=True)
    for i in range(0, len(names), a.bs):
        nb = names[i:i + a.bs]; t0 = time.time()
        miss_v = [v for v in dict.fromkeys(vid(n) for n in nb) if v not in bank.c]
        if miss_v and a.load_threads > 0:   # scene npz 를 스레드로 미리 읽어 넣는다 (zlib 해제가 GIL 을 놓음) — SceneBank.get 과 같은 내용
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(a.load_threads) as ex:
                for v, o_ in ex.map(lambda v: (v, CG.SceneBank(GC, dev, keep=1).get(v)), miss_v):
                    bank.c[v] = o_
        [bank.get(vid(n)) for n in nb]; tload += time.time() - t0
        for s, o, e in jobs:
            t0 = time.time(); new, act, js = steer_batch(nb, s, e, bank, dev, R_[o]["stats"], NIT[o], SPC[o])
            if dev.type == "cuda":
                torch.cuda.synchronize()
            R_[o]["comp"] += time.time() - t0
            for n, m, ac, j in zip(nb, new, act, js):
                R_[o]["acts"][n] = bool(ac); q = f"{o}/test/{n}_transforms_pred.json"
                if os.path.lexists(q):
                    os.remove(q)
                if ac:   # 바뀐 것만 새 파일, 나머지는 원본 symlink
                    j = dict(j); j["frames"] = [{**f, "transform_matrix": m[k].tolist()} for k, f in enumerate(j["frames"])]
                    json.dump(j, open(q, "w"))
                elif _ev().nolink():
                    _ev().put(o, n, "pred", _evp(s, n, "_transforms_pred.json"))
                else:
                    os.symlink(os.path.realpath(f"{s}/test/{n}_transforms_pred.json"), q)
    miss = sum(bank.get(vid(n)) is None for n in names); metas = {}
    for s, o, e in jobs:
        for n in names:
            for suf in ("_transforms_ref.json", "_caption.json"):
                q = f"{o}/test/{n}{suf}"
                if _ev().nolink():
                    _ev().put(o, n, suf, _evp(OURS, n, suf))
                elif not os.path.lexists(q):
                    os.symlink(os.path.realpath(f"{OURS}/test/{n}{suf}"), q)
        if _ev().nolink():
            _ev().flush(o, names)
        else:
            open(f"{o}/test_valid.txt", "w").write("\n".join(names) + "\n")
        r = R_[o]; na = sum(r["acts"].values())
        meta = dict(src=s, eta=e, n_iter=NIT[o], lam=SPC[o], iters_used_batches=r["stats"].get("iters_used"), n=len(names), act=na, no_scene=miss, compute_s=round(r["comp"], 2), ms_per_traj=1000 * r["comp"] / len(names),
                    ms_per_act=1000 * r["comp"] / max(na, 1), scene_load_s_shared=round(tload, 1), n_jobs_sharing_load=len(jobs), device=str(dev), bs=a.bs,
                    steps=r["stats"].get("steps"), cfg=CFG)
        json.dump({**meta, "act_names": [n for n, v in r["acts"].items() if v]}, open(f"{o}/steer_meta.json", "w"), indent=1)
        log(f"steer {os.path.basename(o)} η={e} n={len(names)} act={na} no_scene={miss} compute={r['comp']:.1f}s ({meta['ms_per_traj']:.1f} ms/traj) load(shared)={tload:.0f}s")
        metas[o] = meta
    return metas if len(jobs) > 1 else metas[jobs[0][1]]


def dC(da, db, names):   # camera_generation/pipelines/r1000/run.py dC 와 같은 정의: 세그별 프레임 평균 ‖C_a − C_b‖ / S (gcache S) → 세그 평균
    v = []
    for n in names:
        p = f"{GC}/{vid(n)}.npz"
        if not os.path.isfile(p):
            continue
        A, B = mats(f"{da}/test/{n}_transforms_pred.json")[:, :3, 3], mats(f"{db}/test/{n}_transforms_pred.json")[:, :3, 3]
        v.append(float(np.linalg.norm(A - B, axis=1).mean()) / float(np.load(p)["S"]))
    return (float(np.mean(v)) if v else None), len(v)


def b969():
    return {n: d for d in B969 for n in open(f"{d}/test_valid.txt").read().split()}


def calib(a):
    coll = open(COLL_EN).read().split(); j3 = {n: d for d in J3 for n in open(f"{d}/test_valid.txt").read().split()}; bb = b969()
    link_eval(f"{L}/calib/j3", j3.get, coll); link_eval(f"{L}/calib/base969", bb.get, coll)
    base = f"{L}/calib/base969"
    tgt, tn = dC(f"{L}/calib/j3", base, coll); rows = [("J3 latent", None, tgt, tn, None, None)]
    etas = [float(x) for x in a.etas.split(",")]
    M = steer(a, coll, jobs=[(base, f"{L}/calib/cam_eta{e:g}", e) for e in etas])   # η 들이 scene 읽기를 공유
    M = M if len(etas) > 1 else {f"{L}/calib/cam_eta{etas[0]:g}": M}
    for e in etas:
        o = f"{L}/calib/cam_eta{e:g}"; v, k = dC(o, base, coll)
        rows.append(("cam", e, v, k, M[o]["act"], M[o]["ms_per_traj"]))
    json.dump(dict(target=tgt, rows=rows), open(f"{L}/calib/calib.json", "w"), indent=1)
    for r in rows:
        log(f"calib {r}")


# ------------------------------------------------------------------ arms
def srccam(a):
    """Source camera: pose.npz (source 영상 w2c, DA3 world) 의 상대 운동 w_t·w_0⁻¹ 을 target 첫 프레임 E0 (ref) 위에 놓은 것 (dataset cam_param 과 같은 꼴)."""
    ns = open(a.names).read().split() if a.names else open(SUB500).read().split(); o = a.out or f"{L}/eval/srccam_pre"; os.makedirs(f"{o}/test", exist_ok=True)
    for n in ns:
        v, k = n[len("dynpose_"):].rsplit("_", 1)
        e = np.load(f"{C6}/dynpose/{v}/da3/pose.npz")["extrinsics"].astype(np.float64); W = np.tile(np.eye(4), (len(e), 1, 1)); W[:, :3, :4] = e
        rj = json.load(open(f"{OURS}/test/{n}_transforms_ref.json")); E0 = np.linalg.inv(mats(f"{OURS}/test/{n}_transforms_ref.json")[0] @ GLF)
        w2c = W @ np.linalg.inv(W[0]) @ E0; c2w = np.linalg.inv(w2c) @ GLF
        rj = dict(rj); rj["frames"] = [{**f, "transform_matrix": c2w[t].tolist()} for t, f in enumerate(rj["frames"][:len(c2w)])]
        json.dump(rj, open(f"{o}/test/{n}_transforms_pred.json", "w"))
        for suf in ("_transforms_ref.json", "_caption.json"):
            q = f"{o}/test/{n}{suf}"
            if _ev().nolink():
                _ev().put(o, n, suf, _evp(OURS, n, suf))
            elif not os.path.lexists(q):
                os.symlink(os.path.realpath(f"{OURS}/test/{n}{suf}"), q)
    if _ev().nolink():
        _ev().flush(o, ns)
    else:
        open(f"{o}/test_valid.txt", "w").write("\n".join(ns) + "\n")
    log(f"srccam {len(ns)} → {o}")


def srccam_table(a):
    """[사용자 추가] v6 test 전량 Source camera 참고 행 (steering 없음) — etss300 v6 표와 같은 열·같은 출처 규칙 (r878 table · tagclatr · inview)."""
    W = f"{L}/srccam_full"; lab = "srccam_full"
    T = [r for r in csv.DictReader(open(f"{W}/res/table.tsv"), delimiter="\t") if r["part"] == "v6" and r["arm"] == lab][0]
    tg = list(json.load(open(f"{R}/tmp/r931/clatr/tag__camsteer_srccam_full@tag.json")).values())[0]["clatr/clatr_score"]
    iv = [float(x["inview_mean"]) for f in sorted(glob.glob(f"{W}/inv/c*/rows.csv")) for x in csv.DictReader(open(f)) if x["inview_mean"] not in ("", "None", "nan")]
    f4 = lambda x: "-" if x in (None, "") else f"{float(x):.4f}"; pc = lambda x: "-" if x in (None, "") else f"{100 * float(x):.2f}"
    H = ["model", "n", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF visible", "SiF visible n", "ESDF all", "ESDF static", "ESDF dyn", "ESDF n"]
    row = ["Source camera (source 궤적 상대운동 @ GT 첫 프레임)", T["n_eval"], f4(T["v6vlm:fcd"]), f4(T["v6vlm:coverage"]), f4(T["v6vlm:clatr_score"]), f4(tg), f4(T["v6vlm:cap_F"]),
           pc(np.mean(iv)) if iv else "-", len(iv), pc(T["esdf:coll_any"]), pc(T["esdf:coll_static_any"]), pc(T["esdf:coll_dyn_any"]), T.get("esdf:n")]
    o = f"{R}/results/20261108_main_table/source_camera_v6test_row_pct.csv"
    with open(o, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(H); w.writerow(row)
    log(f"srccam_table → {o} {row}")


def arms(a):
    ns = open(SUB500).read().split(); coll = set(open(COLL_EN).read().split()); bb = b969()
    j3 = {n: d for d in J3 for n in open(f"{d}/test_valid.txt").read().split()}
    if not os.path.isfile(f"{L}/eval/ours_npe_src/test_valid.txt"):
        link_eval(f"{L}/eval/ours_npe_src", bb.get, ns)
    jobs = []
    for arm in a.arms.split(","):
        pre = f"{L}/eval/{arm}__pre"
        if not os.path.isfile(f"{pre}/test_valid.txt"):
            link_eval(pre, lambda n, s=SRC[arm]: s, ns)
        jobs.append((pre, f"{L}/eval/{arm}__post"))
    if a.mode == "once" and not a.cfgs:
        steer(a, ns, jobs=jobs, eta=a.eta)
    else:   # [mode big / opt] 설정 문자열 a.cfgs = "big2:2,big4:4" (η = η_c × 배수, 한 걸음) 또는 "opt10x4:10:4" (N 회, 걸음 η_c·k/N)
        J2, NI, SP = [], {}, {}
        for c in a.cfgs.split(","):   # [reg] 끝에 @r<배율>f<λ_f×10> (예 big4:4@r3f3 = λ_vacc·λ_wacc ×3, λ_f 0.3); 없으면 기본 λ
            c, rg = (c.split("@") + [""])[:2]; p = c.split(":"); tag = p[0] + (f"_{rg}" if rg else "")
            sp = None
            if rg:
                m_, f_ = rg[1:].split("f"); sp = dict(lam_vacc=CFG["lam_vacc"] * float(m_), lam_wacc=CFG["lam_wacc"] * float(m_), lam_f=float(f_) / 10)
            for pre, _ in jobs:
                o = pre.replace("__pre", f"__{tag}"); SP[o] = sp
                if a.mode in ("big", "once"):
                    J2.append((pre, o, a.eta * float(p[1])))
                elif a.mode == "adam":   # "D10lr3e-3:10:0.003@r1f1" → Adam lr 0.003 (절대값), iters 10, λ_z 1 (A10 과 같음)
                    J2.append((pre, o, float(p[2]))); NI[o] = int(p[1]); SP[o] = {**(sp or {}), "opt": "prox", "lam_z": 1.0}
                else:
                    J2.append((pre, o, a.eta * float(p[2]) / int(p[1]))); NI[o] = int(p[1])
        # act 집합은 η·λ 와 무관 (처음 충돌 = E0>0) → once 판 (__post) 의 act 합집합만 계산하고 나머지는 원본 symlink (결과 동일, 계산만 줄임)
        act_u = sorted({n for pre, _ in jobs for n in json.load(open(pre.replace("__pre", "__post") + "/steer_meta.json"))["act_names"]})
        steer(a, act_u, jobs=J2, nit=NI, spec=SP)
        for pre, o, _ in J2:
            link_eval(o, lambda n, p=pre: p, [n for n in ns if n not in set(act_u)])
            open(f"{o}/test_valid.txt", "w").write("\n".join(ns) + "\n")
            mf = f"{o}/steer_meta.json"; m = json.load(open(mf)); m.update(n_computed=m["n"], n=len(ns), ms_per_traj=1000 * m["compute_s"] / len(ns)); json.dump(m, open(mf, "w"), indent=1)
    link_eval(f"{L}/eval/ours_j3", lambda n: j3[n] if n in coll else bb[n], ns)
    json.dump({"names": [n for n in ns if n in coll]}, open(f"{L}/eval/ours_j3_coll.json", "w"))
    log(f"arms {a.arms} η={a.eta} + ours_j3 (coll {sum(n in coll for n in ns)})")


def coll_names(arm):
    if arm.startswith("ours_j3"):
        return json.load(open(f"{L}/eval/ours_j3_coll.json"))["names"]
    v = arm.split("__")[1] if "__" in arm else "post"
    return json.load(open(f"{L}/eval/{arm.split('__')[0]}__{'post' if v == 'pre' else v}/steer_meta.json"))["act_names"]


def subdirs(a):   # 충돌 (steer act) 세그만 모은 폴더 — CLaTr·tag 용
    for t in a.tbl.split(","):
        ns = coll_names(t)
        link_eval(f"{L}/eval_coll/{t}", lambda n, d=f"{L}/eval/{t}": d, ns)
    log(f"subdirs {a.tbl}")


def score(a):   # 전체 500 = split,clatr,traj,scene,table · 충돌 subset = split,clatr,traj (충돌 per-entry 는 전체 것에서 고른다)
    T = a.tbl.split(",")
    for sub, specs, stages in (("all", [f"{t}@vlm={L}/eval/{t}" for t in T], a.st_all or "split,clatr,traj,scene,table"),
                               ("coll", [f"{t}.coll@vlm={L}/eval_coll/{t}" for t in T], a.st_coll or "split,clatr,traj")):
        if a.which and sub not in a.which.split(","):
            continue
        st = time.time()
        rc = subprocess.call([PV, "-u", f"{R}/camera_generation/pipelines/r878/run.py", "score", "--tag", f"camsteer_{a.tag}_{sub}", "--arms", ",".join(specs), "--score_work", f"{L}/score_{a.tag}_{sub}",
                              "--res", f"{L}/res_{a.tag}_{sub}", "--stages", stages, "--ckpts", "v6vlm", "--sif", "0", "--mesh", "0", "--clatr_full", "0",
                              "--coll", "esdf", "--gpu", a.gpu, "--scene_workers", str(a.sw)], cwd=R, stdout=open(f"{L}/logs/score_{a.tag}_{sub}.log", "w"), stderr=subprocess.STDOUT)
        log(f"score {a.tag}_{sub} rc={rc} {time.time() - st:.0f}s")


def tag(a):
    specs = [f"camsteer_{t}={L}/eval/{t}" for t in a.tbl.split(",")] + [f"camsteer_{t}.coll={L}/eval_coll/{t}" for t in a.tbl.split(",")]
    st = time.time()
    rc = subprocess.call([PL, "tagclatr.py", "--arms", ",".join(specs), "--texts", "tag", "--gpu", a.gpu], cwd=f"{R}/tmp/r931",
                         stdout=open(f"{L}/logs/tag_{a.tag}.log", "w"), stderr=subprocess.STDOUT)
    log(f"tag {a.tag} rc={rc} {time.time() - st:.0f}s")


def boxsif(a):
    af = f"{L}/arms_box_{a.tag}.txt"; open(af, "w").write("".join(f"{t}={L}/eval/{t}\n" for t in a.tbl.split(",")))
    rc = subprocess.call([PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", OC500, "--ref_eval_dir", OURS, "--out", f"{L}/boxsif_{a.tag}", "--workers", "16"],
                         cwd=DS, stdout=open(f"{L}/logs/boxsif_{a.tag}.log", "w"), stderr=subprocess.STDOUT)
    log(f"boxsif {a.tag} rc={rc}")



# ------------------------------------------------------------------ [본 실행] v6 test 전량 C25x4 @r1f1 (사용자 확정 11-13)
FULL = f"{L}/full"
FARMS = {"et_rel": f"{R}/tmp/r960/eval/et_rel_tagllm", "et_ss300": f"{R}/tmp/etss300/v6/eval/et_ft_raw", "gd_rel": f"{R}/tmp/r960/eval/gendop_rel_tagllm",
         "gdv54": f"{R}/tmp/gdv54/v6/eval/gdv54", "pm3": f"{R}/tmp/r943/eval/PresetMath3_vlm", "vlmfit": f"{R}/tmp/r1002/eval/VLMFit_r1002",
         "srccam": f"{L}/srccam_full/eval"}
FCFG = dict(n_iter=25, k=4, sp={"lam_vacc": CFG["lam_vacc"], "lam_wacc": CFG["lam_wacc"], "lam_f": CFG["lam_f"]})   # = C25x4@r1f1


NAMES_FILE = f"{L}/srccam_full/names.txt"
INV_ENT = f"{R}/tmp/r948/ent_inv_all.txt"; INV_EXTRA = []


def v6names():
    return sorted(open(NAMES_FILE).read().split())


def full(a):
    """샤드 하나: 6,027 세그를 video 순으로 a.nshard 덩어리로 나눈 a.shard 번째 — arm 전부를 같은 배치에서 (scene 읽기 공유). 충돌 (E0>0) 세그만 새 pred, 나머지는 원 pred symlink."""
    import torch
    sys.path.insert(0, LC); from utils import collision_guidance as CG
    ns = v6names(); vids = sorted({vid(n) for n in ns}); per = -(-len(vids) // a.nshard)
    mine = set(vids[a.shard * per:(a.shard + 1) * per]); ns = [n for n in ns if vid(n) in mine]
    arms_ = [x for x in a.farms.split(",") if x in FARMS]; dev = torch.device("cpu"); bank = CG.SceneBank(GC, dev, keep=a.bs + 8)
    eta = a.eta * FCFG["k"] / FCFG["n_iter"]; M = {x: dict(acts=[], comp=0.0, stats={}) for x in arms_}; tl = 0.0
    for x in arms_:
        os.makedirs(f"{FULL}/{x}__C25x4/test", exist_ok=True)
    for i in range(0, len(ns), a.bs):
        nb = ns[i:i + a.bs]; t0 = time.time(); [bank.get(vid(n)) for n in nb]; tl += time.time() - t0
        for x in arms_:
            t0 = time.time(); new, act, js = steer_batch(nb, FARMS[x], eta, bank, dev, M[x]["stats"], FCFG["n_iter"], dict(FCFG["sp"])); M[x]["comp"] += time.time() - t0
            for n, m, ac, j in zip(nb, new, act, js):
                q = f"{FULL}/{x}__C25x4/test/{n}_transforms_pred.json"
                if os.path.lexists(q):
                    os.remove(q)
                if ac:
                    j = dict(j); j["frames"] = [{**f, "transform_matrix": m[k].tolist()} for k, f in enumerate(j["frames"])]; json.dump(j, open(q, "w")); M[x]["acts"].append(n)
                elif not _ev().nolink():   # [11-14] 매니페스트 모드: 안 바뀐 세그는 파일을 안 만들고 fullfin 이 원 pred 를 가리킨다
                    os.symlink(os.path.realpath(_pp(FARMS[x], n)), q)
        if (i // a.bs) % 20 == 0:
            log(f"full s{a.shard} {i + len(nb)}/{len(ns)} load {tl:.0f}s " + " ".join(f"{x}:{len(M[x]['acts'])}" for x in arms_))
    for x in arms_:
        json.dump(dict(names=ns, act_names=M[x]["acts"], compute_s=M[x]["comp"], load_s=tl, iters=M[x]["stats"].get("iters_used")), open(f"{FULL}/{x}__C25x4/shard{a.shard}.json", "w"))
    log(f"full s{a.shard} DONE n={len(ns)} " + " ".join(f"{x}:{len(M[x]['acts'])}/{M[x]['comp']:.0f}s" for x in arms_))


def fullfin(a):
    """샤드 합치기: pre 폴더 (원 pred 링크) · C25x4 폴더 ref·caption·test_valid · steer_meta (act 수·계산 시간)."""
    ns = v6names()
    for x in [x for x in a.farms.split(",") if x in FARMS]:
        o = f"{FULL}/{x}__C25x4"; sh = [json.load(open(f)) for f in sorted(glob.glob(f"{o}/shard*.json"))]
        assert sum(len(s_["names"]) for s_ in sh) == len(ns), (x, sum(len(s_["names"]) for s_ in sh))
        if not MS5_MODE:   # [11-14] ms5 모드는 pre = ms5 원 eval 폴더라 따로 안 만든다
            link_eval(f"{FULL}/{x}__pre", lambda n, s_=FARMS[x]: s_, ns, side=OURS)
        E = _ev()
        for n in ns:
            if E.nolink():
                own = f"{o}/test/{n}_transforms_pred.json"
                E.put(o, n, "pred", own if (os.path.isfile(own) and not os.path.islink(own)) else _pp(FARMS[x], n))
            for suf in ("_transforms_ref.json", "_caption.json"):
                q = f"{o}/test/{n}{suf}"
                if E.nolink():
                    E.put(o, n, suf, _evp(OURS, n, suf))
                elif not os.path.lexists(q):
                    os.symlink(os.path.realpath(_evp(OURS, n, suf)), q)   # [11-14 mspost] OURS 가 매니페스트여도
        if E.nolink():
            E.flush(o, ns)
        else:
            open(f"{o}/test_valid.txt", "w").write("\n".join(ns) + "\n")
        act = [n for s_ in sh for n in s_["act_names"]]; comp = sum(s_["compute_s"] for s_ in sh)
        json.dump(dict(cfg="C25x4@r1f1", eta=a.eta * FCFG["k"] / FCFG["n_iter"], n_iter=FCFG["n_iter"], lam=FCFG["sp"], n=len(ns), act=len(act), compute_s=comp,
                       ms_per_act=1000 * comp / max(len(act), 1), act_names=act), open(f"{o}/steer_meta.json", "w"), indent=1)
        log(f"fullfin {x} act {len(act)}/{len(ns)} compute {comp:.0f}s ({1000 * comp / max(len(act), 1):.0f} ms/act)")



def fullinv(a):
    """C25x4 폴더 SiF visible — 바뀐 (act) 세그 ∩ inview 대상 (tmp/r948/ent_inv_all.txt) 만, 조각 a.shard/a.nshard, arm 전부 한 호출 (나머지 세그는 원래 행 그대로 씀)."""
    ent = set(open(INV_ENT).read().split()); xs = a.farms.split(",")
    act = sorted({n for x in xs for n in json.load(open(f"{FULL}/{x}__C25x4/steer_meta.json"))["act_names"]} & ent)[a.shard::a.nshard]
    d = f"{FULL}/inv_post"; os.makedirs(d, exist_ok=True); ef = f"{d}/ents_{a.shard}.txt"; open(ef, "w").write("\n".join(act) + "\n")
    cmd = [PV, "-u", "eval/subject_inview.py", *sum([["--arm", f"v6f_{x}_c25x4={FULL}/{x}__C25x4"] for x in xs], []), "--ref_eval_dir", OURS, "--entries", ef,
           "--out", f"{d}/c{a.shard}{os.environ.get('LCV_INV_TAG', '')}", "--gpu", a.gpu, "--workers", "2", "--threads", "4", *INV_EXTRA]   # [11-15] LCV_INV_TAG = 나중 arm (vlmfit) 조각이 앞 조각 rows 를 덮지 않게
    rc = subprocess.call(cmd, cwd=DS, env={**os.environ, "OMP_NUM_THREADS": "4"}); log(f"fullinv s{a.shard} n={len(act)} rc={rc}"); raise SystemExit(rc)



FLAB = {"et_rel": "E.T. release", "et_ss300": "E.T. CineSync A+OBB", "gd_rel": "GenDoP release", "gdv54": "GenDoP 영상 CineSync", "pm3": "VLM+MathPreset",
        "vlmfit": "VLM+fitting (참고)", "srccam": "Source camera (참고)"}
FINV = {"et_ss300": (f"{R}/tmp/etss300/v6/inv", "ET_Abox_ss300"), "gdv54": (f"{R}/tmp/gdv54/v6/inv", "GenDoP_video_gdv54"), "srccam": (f"{L}/srccam_full/inv", "srccam_full")}

# ------------------------------------------------------------------ [TRUMANS 예약] trackh01 10,914 · 같은 C25x4 @r1f1 (--set tru 로 위 단계들을 그대로)
OURS_TRU = OURS.replace("__v6full_vlm", "__truall_vlm")
TFARMS = {"et_rel": f"{R}/tmp/r970/eval/etrel_tagllm_raw", "et_ss300": f"{R}/tmp/etss300/tru/eval/et_ft_raw", "gd_rel": f"{R}/tmp/r970/eval/gdrel_tagllm_raw",
          "gdv54": f"{R}/tmp/gdv54/tru/eval/gdv54", "pm3": f"{R}/tmp/r943/eval/PresetMath3_vlm_tru", "vlmfit": f"{R}/tmp/r1002/eval/VLMFit_tru_r1002",
          "srccam": f"{L}/tru/srccam_eval"}


def _pp(d, n):   # [11-14] pred 경로 (evsrc 매니페스트 폴더면 실파일로)
    sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc   # noqa: E402
    return evsrc.path(d, n, "pred")


MS5_MODE = False
SSFX = ""; MS5_SEED = None; MS5_X = None   # [11-15] multi-seed: 라벨 접미사 _ms<s> (seed 끼리 덮지 않게) · ms5 xset 모듈 (seed 별 원래 SiF)


def use_ms5(st, s, farms=None):
    """[11-14] multi-seed post: seed s 의 baseline 생성 결과 (ms5 eval 폴더) 를 C25x4 로 steer — 출력 tmp/camsteer/ms5/<set>/s<s> (seed-42 full* 은 안 건드림).
    사용자 11-14 "diversity 는 생성한 거에서, sota 표 metric 은 steering 적용 후"."""
    g = globals(); g["MS5_MODE"] = True; g["SSFX"] = f"_ms{s}"; g["MS5_SEED"] = s
    import importlib.util, argparse as _ap
    if st == "tru":
        use_tru()
    elif st in ("rc", "cs", "csx", "rcx", "csx2", "rcx2", "cxk"):
        use_x(st)
    P = f"{R}/camera_generation/pipelines/ms5"
    src = open(f"{P}/run.py" if st == "v6" else f"{P}/xset.py").read().split('\nif __name__ == "__main__":')[0]
    m = {"__name__": "ms5x", "__file__": f"{P}/run.py"}; exec(compile(src, "ms5", "exec"), m)
    m["a"] = _ap.Namespace(arm=None, seed=s, limit=0, set=st); g["MS5_X"] = m
    arms = ["et_rel", "et_ss300", "gd_rel", "gdv54", "pm3", "vlmfit"]   # [11-15] tru 도 vlmfit (multi-seed VLM+fitting, 경로 = ms5 xset ev) — 실제로 steer 할 arm 은 --farms
    F = {x: m["ev"](x, s) for x in arms}
    base = sorted(open(NAMES_FILE).read().split()) if st == "v6" else sorted(open(f"{m['ev']('ours', 42)}/test_valid.txt").read().split())
    if st == "tru" and os.environ.get("LCV_TRU6K") == "1":   # tru6k subset ([11-15] 기본 = 전체 trackh01, 사용자 11-14 "전체로")
        sub = set(open(f"{R}/tmp/ms5/tru_subset6k.txt").read().split()); base = [n for n in base if n in sub] or sorted(sub)
    fa = [x for x in (farms.split(",") if farms else arms) if x in F]   # [11-15] 세그 교집합은 실제 steer 하는 arm 만 (없는 arm 이 있으면 0 세그가 됐다)
    ns = [n for n in base if all(os.path.isfile(_pp(F[x], n) or "") for x in fa)]
    full_ = f"{L}/ms5/{st}/s{s}"; os.makedirs(full_, exist_ok=True); nf = f"{full_}/names.txt"
    if fa or not os.path.isfile(nf):   # [11-15] steer 안 하는 arm (j3 채점) 만 줄 때는 steer 가 쓴 names.txt 를 덮지 않는다
        open(nf, "w").write("\n".join(ns) + "\n")
    g.update(FULL=full_, FARMS=F, NAMES_FILE=nf)
    log(f"use_ms5 {st} s{s}: names {len(ns)}/{len(base)} arms {list(F)}")


def use_tru():
    g = globals()
    g.update(FULL=f"{L}/full_tru", FARMS=TFARMS, OURS=OURS_TRU, NAMES_FILE=f"{L}/tru/names.txt", INV_ENT=f"{R}/tmp/etss300/tru/ents_oc_th01.txt",
             INV_EXTRA=["--tru", "1", "--cloud_source", "memory", "--graph_root", f"{DS}/out_trumans", "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite"])


TH01 = f"{C6}/seg_list_dynpose_test_truall_trackh01.txt"
TINV = {"et_rel": (f"{R}/tmp/r970/inview_tru_tagllm", "ET_release_tagllm"), "gd_rel": (f"{R}/tmp/r970/inview_tru_tagllm", "GenDoP_release_tagllm"),
        "et_ss300": (f"{R}/tmp/etss300/tru/inv", "ET_Abox_ss300"), "gdv54": (f"{R}/tmp/gdv54/tru/inv", "GenDoP_video_gdv54")}


def trurescore(a):   # camera_generation/pipelines/trupt/make_ptworld.py st_rescore (ptworld ref 751 교체 · Ours CLIP 캐시) 에 이 arm 의 원래·C25x4 를 끼워 그대로
    import importlib.util
    sp_ = importlib.util.spec_from_file_location("mkpt", f"{R}/camera_generation/pipelines/trupt/make_ptworld.py"); MP = importlib.util.module_from_spec(sp_)
    exec(compile(open(f"{R}/camera_generation/pipelines/trupt/make_ptworld.py").read().split('\nif __name__ == "__main__":')[0], "make_ptworld", "exec"), MP.__dict__)
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    for x in a.farms.split(","):
        labs = {f"tru_{x}_pre": f"{FULL}/{x}__pre", f"tru_{x}_c25x4": f"{FULL}/{x}__C25x4"} if not MS5_MODE else {f"tru_{x}_c25x4{SSFX}": (os.environ["LCV_J3_DIR"] if x == "j3" else f"{FULL}/{x}__C25x4")}   # [11-15] j3 = gj3 seed 별 eval (LCV_J3_DIR) · multi-seed = C25x4 만 (원래 pred 는 ms5 scoreall)
        MP.ARMS = {**MP.ARMS, **{k: (v, "score") for k, v in labs.items()}}
        MP.st_rescore(argparse.Namespace(arms=",".join(labs), tag="_camsteer", limit=0, seg_list=TH01)); log(f"trurescore {x} done")


def trutable(a):
    """[TRUMANS 표] results/20261113_camsteer_trumans/table.csv — make_ptworld st_table 과 같은 열 (ptworld CLaTr · CLaTr-Tag · box SiF · SiF visible · mesh SiF · ESDF·mesh 충돌) + act · jerk."""
    out = f"{R}/results/20261113_camsteer_trumans" if not MS5_MODE else f"{R}/results/20261115_multiseed_tru/steer_s{MS5_SEED}"; os.makedirs(out, exist_ok=True)
    keep = {"dynpose_" + "_".join(l.strip().split("/")[1:]) for l in open(TH01) if l.strip()}
    J = lambda f: json.load(open(f)) if os.path.isfile(f) else {}
    M = lambda xs: (sum(xs) / len(xs)) if xs else None
    pc = lambda v: "-" if v is None else f"{100 * v:.2f}"; f4 = lambda v: "-" if v in (None, "") else f"{float(v):.4f}"
    def inv(d, lab):
        v = {}
        for f in sorted(glob.glob(f"{d}/c*/rows.csv")) + ([f"{d}/rows.csv"] if os.path.isfile(f"{d}/rows.csv") else []):
            for r in csv.DictReader(open(f)):
                if r["arm"] == lab and r["inview_mean"] not in ("", "None", "nan"):
                    v.setdefault(r["name"], float(r["inview_mean"]))
        return v
    H = ["TRUMANS (trackh01, ptworld)", "n", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF rate", "SiF frac", "SiF visible", "SiF mesh rate", "SiF mesh frac",
         "SiF mesh visible", "ESDF all", "ESDF static", "ESDF dyn", "mesh all", "mesh static", "mesh dyn", "act 세그", "jerk_t 비", "jerk_r 비"]
    rows = [H]; info = {}
    for x in a.farms.split(","):
        if MS5_MODE and x == "j3":   # [11-15] Ours + J3 (gj3 seed 별) — 전 세그 SiF 를 inv_j3 에서
            pre = {}; post = inv(f"{FULL}/inv_j3", f"tru_j3_c25x4{SSFX}")
        elif MS5_MODE:   # [11-15] seed 별 원래 SiF = ms5 invall (영상당 한 번), 바뀐 세그만 inv_post
            pre = MS5_X["inv_all"](x, MS5_SEED); post = {**pre, **inv(f"{FULL}/inv_post", f"v6f_{x}_c25x4")}
        else:
            d, lb = TINV.get(x, (f"{FULL}/inv_pre", f"tru_{x}_pre")); pre = inv(d, lb); post = {**pre, **inv(f"{FULL}/inv_post", f"v6f_{x}_c25x4")}
        meta = J(f"{FULL}/{x}__C25x4/steer_meta.json")
        for v, iv, nm in ((("pre", pre, FLAB[x]),) if not MS5_MODE else ()) + (("c25x4", post, "Ours + J3" if x == "j3" else FLAB[x] + " + camera steering (C25x4)"),):
            lab = f"tru_{x}_{v}" + (SSFX if v == "c25x4" else ""); c = J(f"{R}/tmp/trupt/rescore_camsteer/v6vlm__{lab}@vlm.json").get(f"{lab}@vlm", {})
            pf = f"{R}/tmp/r931/ev/camsteer_{lab}@tag/preds_pcf.csv"
            tg = M([float(r["captions/score"]) for r in csv.DictReader(open(pf)) if r["filename"][5:-len("_transforms_ref.")] in keep]) if os.path.isfile(pf) else None
            bf = f"{FULL}/boxsif_{x}/rows.csv"; B = [r for r in csv.DictReader(open(bf)) if r["arm"] == lab and r["name"] in keep] if os.path.isfile(bf) else []
            Ms = [r for r in J(f"{FULL}/meshsif_{x}/sifmesh/chunk_all.json").get("rows", []) if r["arm"] == f"{lab}@vlm" and r["name"] in keep]
            V = [val for n, val in iv.items() if n in keep]; cc, ns_ = [], []
            for m in ("esdf", "mesh"):
                pf2 = f"{FULL}/score_{x}/tru/scene_vlm/coll_{m}/per_entry.csv"
                X = [r for r in csv.DictReader(open(pf2)) if not r.get("error") and r["arm"] == f"{lab}@vlm" and r["entry"] in keep] if os.path.isfile(pf2) else []
                ns_.append(len(X)); cc += [M([float(r["coll_any"]) for r in X]), M([float(float(r["coll_static_frac"]) > 0) for r in X]), M([float(float(r["coll_dyn_frac"]) > 0) for r in X])]
            tj = J(f"{FULL}/score_{x}/tru/traj/{lab}@vlm/summary.json").get(f"{lab}@vlm", {})
            rows.append([nm, str(c.get("n", "-")), f4(c.get("clatr/fcd")), f4(c.get("clatr/coverage")), f4(c.get("clatr/clatr_score")), f4(tg), f4(c.get("captions/fscore")),
                         pc(M([float(r["sif_rate_b80"]) for r in B])), pc(M([float(r["sif_frac_b80"]) for r in B])), pc(M(V)),
                         pc(M([float(r["sif_rate_b80"]) for r in Ms])), pc(M([float(r["sif_frac_b80"]) for r in Ms])), pc(M([float(r["sif_visible_mesh"]) for r in Ms if "sif_visible_mesh" in r])),
                         *map(pc, cc), (str(meta.get("act", "-")) if v == "c25x4" else "-"), f4(tj.get("jerk_t_ratio")), f4(tj.get("jerk_r_ratio"))])
            info[nm] = dict(box=len(B), mesh=len(Ms), vis=len(V), esdf=ns_[0], mesh_coll=ns_[1])
    with open(f"{out}/table.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    json.dump(dict(cfg="C25x4@r1f1 (v6 본 실행과 같음)", seg_list=TH01, gt="target_poses_ptworld (ref_ptworld 751)", arms=TFARMS, n=info,
                   script=f"{L}/run.py --set tru --stage full,fullfin,fullinv,trurescore,trutable"), open(f"{out}/config.json", "w"), indent=1, ensure_ascii=False)
    log(f"trutable → {out}/table.csv"); print(open(f"{out}/table.csv").read())


# ------------------------------------------------------------------ [rc·cs 예약] ReCamMaster x600 relab · CineScene — 같은 C25x4 @r1f1 (--set rc|cs)
#   경로 = camera_generation/pipelines/etss300/run.py SG_ (rccs_paths.json 에 덤프) · scene bank = tmp/gj3/gcache_rccs (gj3 xgcache 가 만든 것, 중복 생성 안 함) · track = tmp/gj3/trk_<set>
XP = json.load(open(f"{L}/rccs_paths.json")) if os.path.isfile(f"{L}/rccs_paths.json") else {}
XP.update(json.load(open(f"{L}/rccs_paths_x.json")) if os.path.isfile(f"{L}/rccs_paths_x.json") else {})   # [R1030] 확장분 csx·rcx (별도 파일, rccs_paths.json 은 안 건드림)
EM = f"{LC}/eval_my"
XFARMS = {"rc": {"et_rel": f"{EM}/r998_rc_first49_x600/etrel_tag", "et_ss300": f"{EM}/r998_rc_first49_x600_relab/etAbox_ss300", "gd_rel": f"{EM}/r998_rc_first49_x600/gdrel_tag",
                 "gdv54": f"{EM}/r998_rc_first49_x600_relab/gdv54", "pm3": f"{R}/tmp/r943/eval/PresetMath3_vlm_rc", "vlmfit": f"{R}/tmp/r1002/eval/VLMFit_rc_r1002"},
          "cs": {"et_rel": f"{EM}/cs_first49_x600/etrel_tag", "et_ss300": f"{EM}/cs_first49_x600/etAbox_ss300", "gd_rel": f"{EM}/cs_first49_x600/gdrel_tag",
                 "gdv54": f"{EM}/cs_first49_x600/gdv54", "vlmfit": f"{R}/tmp/r1002/eval/VLMFit_cs_r1002"},
          "csx": {"et_rel": f"{EM}/cs_first49_x1000_add/etrel_tag", "et_ss300": f"{EM}/cs_first49_x1000_add/etAbox_ss300", "gd_rel": f"{EM}/cs_first49_x1000_add/gdrel_tag",
                  "gdv54": f"{EM}/cs_first49_x1000_add/gdv54", "vlmfit": f"{R}/tmp/r1002/eval/VLMFit_csx_r1002_ms42"},
          "csx2": {"et_rel": f"{EM}/cs_first49_x2100_add/etrel_tag", "et_ss300": f"{EM}/cs_first49_x2100_add/etAbox_ss300", "gd_rel": f"{EM}/cs_first49_x2100_add/gdrel_tag",
                   "gdv54": f"{EM}/cs_first49_x2100_add/gdv54", "vlmfit": f"{R}/tmp/r1002/eval/VLMFit_csx2_r1002_ms42"},   # [R1031]
          "rcx": {"et_rel": f"{EM}/rc_first49_x1050_add_relab/etrel_tag", "et_ss300": f"{EM}/rc_first49_x1050_add_relab/etAbox_ss300", "gd_rel": f"{EM}/rc_first49_x1050_add_relab/gdrel_tag",
                  "gdv54": f"{EM}/rc_first49_x1050_add_relab/gdv54", "vlmfit": f"{R}/tmp/r1002/eval/VLMFit_rcx_r1002_ms42"},
          "rcx2": {"et_rel": f"{EM}/rc_first49_x2100_all_relab/etrel_tag", "et_ss300": f"{EM}/rc_first49_x2100_all_relab/etAbox_ss300", "gd_rel": f"{EM}/rc_first49_x2100_all_relab/gdrel_tag",
                   "gdv54": f"{EM}/rc_first49_x2100_all_relab/gdv54", "vlmfit": f"{R}/tmp/r1002/eval/VLMFit_rcx2_r1002_ms42"},
          "cxk": {"et_rel": f"{EM}/cx1k_first49_relab/etrel_tag", "et_ss300": f"{EM}/cx1k_first49_relab/etAbox_ss300", "gd_rel": f"{EM}/cx1k_first49_relab/gdrel_tag",
                  "gdv54": f"{EM}/cx1k_first49_relab/gdv54", "vlmfit": f"{R}/tmp/r1002/eval/VLMFit_cxk_r1002_ms42"}}   # [R1083] CamxTime 1k   # [R1031] ReCam x2100   # [R1030] (ms5 seed 별은 use_ms5 가 덮음)   # cs 에 PresetMath3_vlm (혼합판) 없음 (3ss 만) → 뺌
XTRK, XBOX = "target_track_oc_relab.npz", "subject_box_oc_relab.npz"
CLATR_V6VLM = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"


def use_x(d):
    P_ = XP[d]; g = globals(); nf = f"{L}/x_{d}/names.txt"; os.makedirs(f"{L}/x_{d}", exist_ok=True)
    if not os.path.isfile(nf):   # 그 세트 Ours 기준 목록 ∩ arm 전부에 pred 있는 세그
        ns = [n for n in open(f"{P_['REF']}/test_valid.txt").read().split() if all(os.path.isfile(f"{v}/test/{n}_transforms_pred.json") for v in XFARMS[d].values())]
        open(nf, "w").write("\n".join(sorted(ns)) + "\n")
    open(f"{L}/x_{d}/ents_oc.txt", "w").write("\n".join(n for n in P_["oc"] if n in set(open(nf).read().split())) + "\n")
    g.update(FULL=f"{L}/full_{d}", FARMS=XFARMS[d], OURS=P_["REF"], NAMES_FILE=nf, GC=f"{R}/tmp/gj3/gcache_rccs", INV_ENT=f"{L}/x_{d}/ents_oc.txt",
             INV_EXTRA=["--graph_root", P_["GRAPH"], "--eval_data", P_["EVR"], "--corpus", P_["COR"], "--prompts_name", P_["prompts"], "--cloud_source", "memory"])
    CFG["track_root"] = f"{R}/tmp/gj3/trk_{d}"


def xgate(a):   # gj3 의 scene bank 가 이 세트 scene 을 다 갖췄나 (없으면 rc 4 → 배정기 재시도). gcache build 오류 scene 은 기록만
    vids = sorted({vid(n) for n in v6names()}); miss = [v for v in vids if not os.path.isfile(f"{GC}/{v}.npz")]
    st = J_(f"{R}/tmp/gj3/gcache_status_{a.set}.json"); err = {k for k, v in st.items() if str(v).startswith("error")}
    log(f"xgate {a.set} scenes {len(vids)} 없음 {len(miss)} (build 오류 {len(set(miss) & err)})")
    if set(miss) - err:
        raise SystemExit(4)


def J_(f):
    return json.load(open(f)) if os.path.isfile(f) else {}


def xscore(a):
    """한 arm 의 원래·C25x4 를 etss300 rc/cs 채점과 같은 명령으로: clatr_score_dir · scene_score esdf · box_sif (*_oc_relab, --no_gt) · tagclatr · traj_time_metrics."""
    P_ = XP[a.set]; x = a.farms; os.makedirs(f"{FULL}/sc_{x}", exist_ok=True); env = {**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "OMP_NUM_THREADS": "8"}
    labs = {f"{a.set}_{x}_pre": f"{FULL}/{x}__pre", f"{a.set}_{x}_c25x4": f"{FULL}/{x}__C25x4"}; D_ = f"{FULL}/sc_{x}"
    def sh(tag, cmd, cwd, extra=None):
        rc = subprocess.call(cmd, cwd=cwd, env={**env, **(extra or {})}, stdout=open(f"{D_}/{tag}.log", "w"), stderr=subprocess.STDOUT); log(f"xscore {a.set} {x} {tag} rc={rc}")
        if rc:
            raise SystemExit(rc)
    for lb, E in labs.items():
        if not os.path.isfile(f"{D_}/clatr_{lb}.json"):
            sh(f"clatr_{lb}", [PL, "scripts/eval/clatr_score_dir.py", f"{lb}={E}", "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force", "--out_json", f"{D_}/clatr_{lb}.json"],
               LC, {"PYTHONPATH": ".:main"})
        if not os.path.isfile(f"{D_}/traj/{lb}/summary.json"):
            sh(f"traj_{lb}", [PL, "scripts/eval/traj_time_metrics.py", "--arm", f"{lb}={E}", "--corpus_root", P_["COR"], "--graph_root", P_["GRAPH"], "--out", f"{D_}/traj/{lb}"], LC, {"PYTHONPATH": ".:main"})
    sh("scene", [PV, "-u", "eval/scene_score.py", *sum([["--arm", f"{lb}={E}"] for lb, E in labs.items()], []), "--out", f"{D_}/scene", "--graph_root", P_["GRAPH"], "--eval_data", P_["EVR"],
                 "--corpus", P_["COR"], "--prompts_name", P_["prompts"], "--ref_eval_dir", P_["REF"], "--coll", "esdf", "--sif", "", "--workers", "4"], DS)
    open(f"{D_}/arms_box.txt", "w").write("".join(f"{lb}={E}\n" for lb, E in labs.items()))
    sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", f"{D_}/arms_box.txt", "--entries", INV_ENT, "--ref_eval_dir", P_["REF"], "--corpus", P_["COR"], "--prompts_name", P_["prompts"],
                  "--track_file", XTRK, "--box_file", XBOX, "--out", f"{D_}/boxsif", "--workers", "8", "--no_gt"], DS)
    sh("tag", [PL, "tagclatr.py", "--arms", ",".join(f"camsteer_{lb}={E}" for lb, E in labs.items()), "--texts", "tag", "--gpu", a.gpu, "--tag_dir", P_["tag_td"]], f"{R}/tmp/r931")


def xinvpre(a):   # 원래 pred SiF visible (oc 전체, arm 전부 한 호출, 조각)
    P_ = XP[a.set]; xs = a.farms.split(","); ents = open(INV_ENT).read().split()[a.shard::a.nshard]
    d = f"{FULL}/inv_pre"; os.makedirs(d, exist_ok=True); ef = f"{d}/ents_{a.shard}.txt"; open(ef, "w").write("\n".join(ents) + "\n")
    rc = subprocess.call([PV, "-u", "eval/subject_inview.py", *sum([["--arm", f"{a.set}_{x}_pre={FULL}/{x}__pre"] for x in xs], []), "--ref_eval_dir", P_["REF"], "--entries", ef,
                          "--out", f"{d}/c{a.shard}", "--gpu", a.gpu, "--workers", "1", "--threads", "4", *INV_EXTRA], cwd=DS, env={**os.environ, "OMP_NUM_THREADS": "4"})
    log(f"xinvpre {a.set} s{a.shard} n={len(ents)} rc={rc}"); raise SystemExit(rc)


def xtable(a):
    """[rc·cs 표] results/20261113_camsteer_rccs/<set>.csv — recam_sota_compare 열 + SiF visible (look_at) · act · jerk."""
    P_ = XP[a.set]; out = f"{R}/results/20261113_camsteer_rccs"; os.makedirs(out, exist_ok=True)
    M = lambda xs: (sum(xs) / len(xs)) if xs else None
    pc = lambda v: "-" if v is None else f"{100 * v:.2f}"; f4 = lambda v: "-" if v in (None, "") else f"{float(v):.4f}"
    aimc = {}
    def aim(n):
        vv, k = n[len("dynpose_"):].rsplit("_", 1)
        if vv not in aimc:
            aimc[vv] = J_(f"{P_['COR']}/dynpose/{vv}/da3/{P_['prompts']}")
        return str(aimc[vv].get(k, {}).get("aim", "look_at"))
    def inv(d, lab):
        v = {}
        for f in sorted(glob.glob(f"{d}/c*/rows.csv")):
            for r in csv.DictReader(open(f)):
                if r["arm"] == lab and r["inview_mean"] not in ("", "None", "nan"):
                    v.setdefault(r["name"], float(r["inview_mean"]))
        return v
    H = [{"rc": "ReCamMaster (x600 relab)", "cs": "CineScene"}[a.set], "n", "FD", "Coverage", "CLaTr", "CLaTr_tag", "F1", "SiF rate", "SiF fraction",
         "SiF visible (subject-centric)", "SiF visible (look_at)", "ESDF all", "ESDF static", "ESDF dyn", "act 세그", "jerk_t 비", "jerk_r 비"]
    rows = [H]
    for x in FARMS:
        D_ = f"{FULL}/sc_{x}"; pre = inv(f"{FULL}/inv_pre", f"{a.set}_{x}_pre"); post = {**pre, **inv(f"{FULL}/inv_post", f"v6f_{x}_c25x4")}
        meta = J_(f"{FULL}/{x}__C25x4/steer_meta.json")
        for v, iv, nm in (("pre", pre, FLAB[x]), ("c25x4", post, FLAB[x] + " + camera steering (C25x4)")):
            lb = f"{a.set}_{x}_{v}"; c = list(J_(f"{D_}/clatr_{lb}.json").values() or [{}])[0]
            tg = J_(f"{R}/tmp/r931/clatr/tag__camsteer_{lb}@tag.json"); tg = list(tg.values())[0].get("clatr/clatr_score") if tg else None
            b = [r for r in csv.DictReader(open(f"{D_}/boxsif/rows.csv"))] if os.path.isfile(f"{D_}/boxsif/rows.csv") else []; b = [r for r in b if r["arm"] == lb]
            ce = [r for r in csv.DictReader(open(f"{D_}/scene/coll_esdf/per_entry.csv"))] if os.path.isfile(f"{D_}/scene/coll_esdf/per_entry.csv") else []
            ce = [r for r in ce if r["arm"] == lb and not r.get("error")]; tj = J_(f"{D_}/traj/{lb}/summary.json").get(lb, {})
            la = [val for n, val in iv.items() if aim(n) == "look_at"]
            rows.append([nm, str(c.get("n", "-")), f4(c.get("clatr/fcd")), f4(c.get("clatr/coverage")), f4(c.get("clatr/clatr_score")), f4(tg), f4(c.get("captions/fscore")),
                         pc(M([float(r["sif_rate_b80"]) for r in b])), pc(M([float(r["sif_frac_b80"]) for r in b])), pc(M(list(iv.values()))), pc(M(la)),
                         pc(M([float(r["coll_any"]) for r in ce])), pc(M([float(float(r["coll_static_frac"]) > 0) for r in ce])), pc(M([float(float(r["coll_dyn_frac"]) > 0) for r in ce])),
                         (str(meta.get("act", "-")) if v == "c25x4" else "-"), f4(tj.get("jerk_t_ratio")), f4(tj.get("jerk_r_ratio"))])
    of = f"{out}/{a.set}.csv"
    with open(of, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    json.dump(dict(cfg="C25x4@r1f1", set=a.set, paths={k: v for k, v in P_.items() if not isinstance(v, list)}, n=len(v6names()), arms=FARMS,
                   gcache=GC, track_root=CFG["track_root"], script=f"{L}/run.py --set {a.set}"), open(f"{out}/{a.set}_config.json", "w"), indent=1, ensure_ascii=False)
    log(f"xtable → {of}"); print(open(of).read())


def fulltable(a):
    """[본 실행 표] arm 마다 원래 / + camera steering (C25x4) 두 행 — results/20261113_camsteer_v6full/table.csv (SiF visible: subject-centric 전체 · GT aim==look_at)."""
    out = f"{R}/results/20261113_camsteer_v6full"; os.makedirs(out, exist_ok=True)
    J = lambda f: json.load(open(f)) if os.path.isfile(f) else {}
    def invrows(d, lab):
        v = {}
        for f in sorted(glob.glob(f"{d}/c*/rows.csv")):
            for r in csv.DictReader(open(f)):
                if r["arm"] == lab and r["inview_mean"] not in ("", "None", "nan"):
                    v[r["name"]] = float(r["inview_mean"])
        return v
    aim = {}
    for n in open(f"{R}/tmp/r948/ent_inv_all.txt").read().split():
        vv, k = n[len("dynpose_"):].rsplit("_", 1)
        if vv not in aim:
            aim[vv] = J(f"{C6}/dynpose/{vv}/da3/prompts_vlmfin.json")
        aim[n] = str(aim[vv].get(k, {}).get("aim", ""))
    M = lambda xs: float(np.mean(xs)) if len(xs) else None
    f4 = lambda x: "-" if x in (None, "") else f"{float(x):.4f}"; pc = lambda x: "-" if x in (None, "") else f"{100 * float(x):.2f}"; p2 = lambda x: "-" if x is None else f"{x:.2f}"
    H = ["In-the-wild (v6)", "n", "FD", "Coverage", "CLaTr-Tag", "F1", "ESDF all", "ESDF static", "ESDF dyn", "SiF visible (subject-centric)", "SiF visible (look_at)",
         "SiF vis n (sc/look_at)", "act 세그", "jerk_t 비", "jerk_r 비"]
    rows = []
    for x in a.farms.split(","):
        T = {r["arm"]: r for r in csv.DictReader(open(f"{FULL}/res_{x}/table.tsv"), delimiter="\t") if r["part"] == "v6" and r["text"] == "vlm"} if os.path.isfile(f"{FULL}/res_{x}/table.tsv") else {}
        d, lab = FINV.get(x, (f"{FULL}/inv_pre", f"v6f_{x}_pre")); pre = invrows(d, lab); post = {**pre, **invrows(f"{FULL}/inv_post", f"v6f_{x}_c25x4")}
        meta = J(f"{FULL}/{x}__C25x4/steer_meta.json")
        for v, iv, nm in (("pre", pre, FLAB[x]), ("c25x4", post, FLAB[x] + " + camera steering (C25x4)")):
            t = T.get(f"{x}_{v}", {}); tg = J(f"{R}/tmp/r931/clatr/tag__camsteer_v6f_{x}_{v}@tag.json"); tg = list(tg.values())[0].get("clatr/clatr_score") if tg else None
            tj = J(f"{FULL}/score_{x}/v6/traj/{x}_{v}@vlm/summary.json").get(f"{x}_{v}@vlm", {})
            la = [val for n, val in iv.items() if aim.get(n) == "look_at"]
            rows.append([nm, t.get("n_eval", "-"), f4(t.get("v6vlm:fcd")), f4(t.get("v6vlm:coverage")), f4(tg), f4(t.get("v6vlm:cap_F")),
                         pc(t.get("esdf:coll_any")), pc(t.get("esdf:coll_static_any")), pc(t.get("esdf:coll_dyn_any")), p2(100 * M(list(iv.values())) if iv else None),
                         p2(100 * M(la) if la else None), f"{len(iv)}/{len(la)}", (meta.get("act", "-") if v == "c25x4" else "-"), f4(tj.get("jerk_t_ratio")), f4(tj.get("jerk_r_ratio"))])
    with open(f"{out}/table.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(H); w.writerows(rows)
    json.dump(dict(cfg="C25x4@r1f1 (normalized one-step × 25, 걸음 η_c·4/25, η_c 0.5764, λ_vacc 1.8 · λ_wacc 3.1 · λ_f 0.1 oc, esdf+dyn clear_r 1.1, 처음 충돌 세그만)",
                   arms=FARMS, eval_dirs={x: [f"{FULL}/{x}__pre", f"{FULL}/{x}__C25x4"] for x in FARMS}, script=f"{L}/run.py --stage full,fullfin,fullinv,fulltable"),
              open(f"{out}/config.json", "w"), indent=1, ensure_ascii=False)
    log(f"fulltable → {out}/table.csv ({len(rows)} 행)"); print(open(f"{out}/table.csv").read())


def table(a):
    """arm × {all500, coll} 표. coll = 그 arm 의 steer act 세그 (pre·post 같은 집합), ours_j3 = sub212∩sub500."""
    T = a.tbl.split(","); ns = open(SUB500).read().split(); oc = set(open(OC500).read().split())
    J = lambda f: json.load(open(f)) if os.path.isfile(f) else {}
    rows = lambda f, key, lab: {x[key]: x for x in csv.DictReader(open(f)) if x.get("arm") == lab and not x.get("error")} if os.path.isfile(f) else {}
    TAGS = a.tag.split(",")   # [비교] 여러 채점 묶음 (예 b,a) — 앞쪽 우선으로 찾는다
    def first(pat):
        return next((pat.format(tg=g) for g in TAGS if os.path.exists(pat.format(tg=g))), pat.format(tg=TAGS[0]))
    E = {}
    for g in reversed(TAGS):
        for t in T:
            E.setdefault(t, {}).update(rows(f"{L}/score_{g}_all/v6/scene_vlm/coll_esdf/per_entry.csv", "entry", f"{t}@vlm"))
    V = {}
    for f in glob.glob(f"{L}/inv/c*/rows.csv"):
        for x in csv.DictReader(open(f)):
            if x["inview_mean"] not in ("", "None", "nan"):
                V.setdefault(x["arm"], {})[x["name"]] = float(x["inview_mean"])
    B = {}
    for g in reversed(TAGS):
        if os.path.isfile(f"{L}/boxsif_{g}/rows.csv"):
            for x in csv.DictReader(open(f"{L}/boxsif_{g}/rows.csv")):
                B.setdefault(x["arm"], {})[x["name"]] = x
    H = ["arm", "method", "reg", "set", "n", "FD", "Coverage", "CLaTr", "CLaTr_tag", "F1", "ESDF_all%", "ESDF_static%", "ESDF_dyn%", "ESDF_n", "SiF_vis%", "SiF_vis_n",
         "SiF_rate_b80%", "SiF_frac_b80%", "box_n", "dC_over_S", "jerk_t_ratio", "jerk_r_ratio", "traj_n", "ms_per_traj", "ms_per_act"]
    out = []
    M = lambda xs: float(np.mean(xs)) if len(xs) else None
    for t in T:
        base = t.split("__")[0]; pre = f"{L}/eval/{base}__pre" if not t.startswith("ours_j3") else f"{L}/eval/ours__pre"
        cn = set(coll_names(t))
        pe = f"{base}__pre@vlm" if not t.startswith("ours_j3") else "ours__pre@vlm"   # [iso] collE = steer 전 ESDF all>0 세그 (사용자 iso 기준)
        EP = {}
        for g in reversed(TAGS + ["a"]):   # pre 행이 있는 채점 묶음 아무 데서나 (pm3 는 p1)
            EP.update(rows(f"{L}/score_{g}_all/v6/scene_vlm/coll_esdf/per_entry.csv", "entry", pe))
        ce = {n for n, x in EP.items() if float(x["coll_any"]) > 0}
        for sub, sel in (("all500", ns), ("coll", [n for n in ns if n in cn]), ("collE", [n for n in ns if n in ce])):
            if sub == "collE":   # CLaTr 없음 (폴더 안 만듦) · jerk 비 = per_entry 평균 비 (traj_time_metrics _ratio 와 같은 식)
                pf = first(f"{L}/score_{{tg}}_all/v6/traj/{t}@vlm/per_entry.csv")
                PE = {x["entry"]: x for x in csv.DictReader(open(pf))} if os.path.isfile(pf) else {}
                q = [PE[n] for n in sel if n in PE]
                rt = lambda k: (float(np.mean([float(x[k]) for x in q])) / max(float(np.mean([float(x[k + "_gt"]) for x in q])), 1e-12)) if q else None
                tjE = {"jerk_t_ratio": rt("jerk_t"), "jerk_r_ratio": rt("jerk_r"), "n": len(q)}
            lab = f"{t}@vlm" if sub == "all500" else f"{t}.coll@vlm"; ss = 'all' if sub == 'all500' else 'coll'
            c = list(J(first(f"{L}/score_{{tg}}_{ss}/v6/clatr/v6vlm__{lab}.json")).values() or [{}])[0] if sub != "collE" else {}
            tg = J(f"{R}/tmp/r931/clatr/tag__camsteer_{t}{'' if sub == 'all500' else '.coll'}@tag.json") if sub != "collE" else {}
            tg = list(tg.values())[0].get("clatr/clatr_score") if tg else None
            tj = J(first(f"{L}/score_{{tg}}_{ss}/v6/traj/{lab}/summary.json")).get(lab, {}) if sub != "collE" else tjE
            e = [E[t][n] for n in sel if n in E[t]]; v = [V.get(t, {})[n] for n in sel if n in oc and n in V.get(t, {})]
            b = [B.get(t, {})[n] for n in sel if n in oc and n in B.get(t, {})]
            d, _ = dC(f"{L}/eval/{t}", pre, sel) if os.path.isdir(f"{L}/eval/{t}") else (None, 0)
            v_ = t.split("__")[1] if "__" in t else "latentJ3"; mth, rg = (v_.split("_") + ["r1f1"])[:2] if v_ not in ("pre", "post") else (v_ if v_ == "pre" else "once(post)", "r1f1")
            out.append({"arm": t, "method": mth, "reg": rg, "set": sub, "n": len(sel), "FD": c.get("clatr/fcd"), "Coverage": c.get("clatr/coverage"), "CLaTr": c.get("clatr/clatr_score"),
                        "CLaTr_tag": tg, "F1": c.get("captions/fscore"),
                        "ESDF_all%": M([100 * float(x["coll_any"]) for x in e]), "ESDF_static%": M([100 * float(float(x["coll_static_frac"]) > 0) for x in e]),
                        "ESDF_dyn%": M([100 * float(float(x["coll_dyn_frac"]) > 0) for x in e]), "ESDF_n": len(e),
                        "SiF_vis%": M([100 * x for x in v]), "SiF_vis_n": len(v), "SiF_rate_b80%": M([100 * float(x["sif_rate_b80"]) for x in b]), "SiF_frac_b80%": M([100 * float(x["sif_frac_b80"]) for x in b]), "box_n": len(b),
                        "ms_per_traj": J(f"{L}/eval/{t}/steer_meta.json").get("ms_per_traj"), "ms_per_act": J(f"{L}/eval/{t}/steer_meta.json").get("ms_per_act"),
                        "dC_over_S": d, "jerk_t_ratio": tj.get("jerk_t_ratio"), "jerk_r_ratio": tj.get("jerk_r_ratio"), "traj_n": tj.get("n")})
    fm = lambda x: "-" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x))
    TT = f"{L}/table_{TAGS[0]}.tsv"
    with open(TT, "w") as fh:
        fh.write("\t".join(H) + "\n")
        for r in out:
            fh.write("\t".join(fm(r[k]) for k in H) + "\n")
    log(f"table → {TT} ({len(out)} 행)"); print(open(TT).read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True); ap.add_argument("--names"); ap.add_argument("--src"); ap.add_argument("--out")
    ap.add_argument("--mode", default="once", choices=["once", "big", "opt", "adam"]); ap.add_argument("--cfgs", default="")
    ap.add_argument("--eta", type=float, default=0.1); ap.add_argument("--etas", default="0.05,0.1,0.2,0.4"); ap.add_argument("--device", default="cpu")
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--arms", default="et_rel,et_ss300,gd_rel,gdv54,ours,srccam")
    ap.add_argument("--tbl", default=""); ap.add_argument("--tag", default="a"); ap.add_argument("--gpu", default="3"); ap.add_argument("--sw", type=int, default=8); ap.add_argument("--which", default=""); ap.add_argument("--set", default="v6"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--farms", default="et_rel,et_ss300,gd_rel,gdv54,pm3,vlmfit,srccam"); ap.add_argument("--st_all", default=""); ap.add_argument("--st_coll", default=""); ap.add_argument("--load_threads", type=int, default=8)
    ap.add_argument("--swap_json", default="", help="[11-14 segswap] 바뀐 세그만 steer (FULL·FARMS·NAMES_FILE·OURS 덮기)")
    ap.add_argument("--ms5_seed", type=int, default=None, help="[11-14] multi-seed post: 이 seed 의 ms5 baseline 생성 결과를 steer (출력 tmp/camsteer/ms5/<set>/s<seed>)")
    a = ap.parse_args(); assert a.gpu in tuple(open("/data1/cympyc1785/LatentCamVid/tmp/gpuq/allowed").read().strip() if os.path.isfile("/data1/cympyc1785/LatentCamVid/tmp/gpuq/allowed") else "0123"), "GPU: gpuq allowed 만 (11-13 사용자 0~5)"
    os.makedirs(f"{L}/logs", exist_ok=True)
    if a.ms5_seed is not None:   # [11-14] multi-seed post steer
        use_ms5(a.set, a.ms5_seed, getattr(a, "farms", None))
    elif a.set == "tru":
        use_tru()
    elif a.set in ("rc", "cs", "csx", "rcx", "csx2", "rcx2", "cxk"):
        use_x(a.set)
    if a.swap_json:   # [11-14 segswap] 바뀐 세그만 steer: {full, farms{arm: eval 폴더}, names_file, ours} 로 출력·입력·목록·ref 덮기 (안 주면 예전 그대로)
        _sw = json.load(open(a.swap_json)); globals().update(FULL=_sw["full"], FARMS=_sw["farms"], NAMES_FILE=_sw["names_file"], OURS=_sw["ours"])
    if a.device.startswith("cuda"):
        assert a.device in ("cuda", "cuda:0") and os.environ.get("CUDA_VISIBLE_DEVICES", "x") in tuple("012345"), "CUDA_VISIBLE_DEVICES 0-5 only"
    for s in a.stage.split(","):
        globals()[s](a)
