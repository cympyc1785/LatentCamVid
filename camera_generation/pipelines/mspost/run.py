"""이 코드가 답하는 질문: multi-seed (42·0·1) 생성 결과에 steering (baseline = C25x4, Ours = J3) 을 적용한 뒤 SOTA 지표 (mean ± std over seeds) 는 얼마인가?

[11-14 사용자] "diversity 지표 자체는 생성한 거에서 재도 sota 표의 metric 들은 steering 적용 후로 재야" · "끝나면 바로 Multi-seed 로 넘어가고 … steering 까지 해야하고".
세트 rc · cs (ms5 xset 경로 규칙). seed 마다:
  view  : arm 별 pre 예측 매니페스트 (evsrc, symlink 없음) — 세트 현재 목록 (corpus seg_list_dynpose_test) 전부. ms5 seed 폴더에 없는 세그 (rc 교체 세그 rc24s33_2) 는
          segswap 작업 폴더 (tmp/segswap/<set>) 의 같은 arm·seed 예측에서. REF view = 원래 Ours s42 + segswap ref_new.
  steer : camsteer --swap_json (FULL = <W>/s<s>/steer, FARMS = view, OURS = REF view) --stage full (shard) · fullfin → <arm>__C25x4 + steer_meta act_names
  j3    : gj3 xinfer --seed s (seed≠42: --sample-seed s · --batch-size 32 · --noise-per-entry = ms5 Ours seed s 와 같은 x_T) → tmp/gj3/C/ms<s>/<set>_all ;
          seed 42 = 기존 gj3 eval/gj3_J3_<set> (+ segswap j3 새 세그)
  post  : segswap 엔진 (camera_generation/pipelines/segswap/run.py 의 score·merge, 같은 swap_scores --jobs 병합) 을 seed config 로:
          행 = <arm>_st (base = ms5 seed s pre 세그별 채점, 바뀐 세그 = steer act ∪ 세트 새 세그) · j3 (base = Ours seed s, 바뀐 세그 = J3≠Ours ∪ 새 세그), drop = 세트 drop
  table : seed 별 merged.json → mean ± std (FD · Coverage · CLaTr-Tag · F1 · ESDF all/static/dyn · SiF visible sc/look_at %) → results/20261114_multiseed/<set>_post.csv
  enqueue: 위 job 들을 tmp/gpuq/queue.jsonl 에 의존 대기 명령으로
사용: python camera_generation/pipelines/mspost/run.py --set rc --stage view,enqueue      (job 안에서: --stage steer|j3|post --seed s [--shard i --nshard n])
"""
import argparse, csv, glob, importlib.util, json, os, subprocess, sys, time

import numpy as np

R = "/data1/cympyc1785/LatentCamVid"; PIPE = f"{R}/camera_generation/pipelines"; LC = f"{R}/camera_generation/latentcam"
PL, PV = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("latentcam", "vista4d"))
O = f"{R}/tmp/mspost"; RES = f"{R}/results/20261114_multiseed"; Q = f"{R}/tmp/gpuq"
CLATR_V6VLM = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"
SEEDS = [42, 0, 1]; BASE_ARMS = ["et_rel", "et_ss300", "gd_rel", "gdv54", "pm3", "vlmfit"]
LABEL = {"gt": "GT camera", "srccam": "Source camera", "et_rel": "E.T. release + steer", "et_ss300": "E.T. CineSync A+OBB + steer", "gd_rel": "GenDoP release + steer", "gdv54": "GenDoP 영상 CineSync + steer",
         "pm3": "VLM+MathPreset + steer", "vlmfit": "VLM+fitting (참고) + steer", "j3": "Ours + J3"}
NSHARD = 4
a = None


# [11-14 CLaTr μ 통일] 예전 (샘플 잠재) 채점 view 의 preds.npy 를 base 로 쓰면 swap_scores 가 섞임을 거부한다 →
# 같은 pred·ref·caption 을 가리키는 매니페스트 view 를 새로 만들어 μ 로 다시 추출 (예측·원 폴더는 그대로). 이미 μ 판이면 그대로.
CK_TAG = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v5f_r10m_tagtext/2026-11-05-13-50-52/trajectory-clip/cvksvej9/checkpoints/last.ckpt"


def mu_base(p, kind, fb=None, feats=()):
    """p = 예전 preds.npy · kind = vlm|tag → μ 판 preds.npy 경로 (없으면 만든다, 이 job 의 GPU 로).
    fb = {pred|ref|caption: [폴더…]} — 원 view 의 test/ 링크가 지워졌을 때 원본 파일을 찾을 곳 (원 채점과 같은 출처: ms5 ev(arm,s) 등).
    feats = 같은 caption 출처의 기존 CLIP feature 폴더 후보 (원 view 것이 없을 때) — 새 feature 파일을 만들지 않으려고."""
    sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc as E, swap_scores as SW, hashlib
    d = os.path.dirname(p)
    if os.environ.get("CLATR_MEAN") != "1" or (os.path.isfile(p) and SW.latent_mode(p)): return p   # [11-15] 기본 = 예전 샘플 판 그대로 (평균 판은 CLATR_MEAN=1)
    if not os.path.isfile(p) and not os.path.isfile(f"{d}/test_valid.txt"): return p   # view 자체가 없음 (호출 쪽 miss 검사가 잡는다)
    # [11-15] preds.npy 가 없어도 view (test_valid · caption) 가 있으면 여기서 μ 로 만든다 — 예: ms5_pm3_s{0,1}@tag 는 11-13 23:36 tagclatr 가
    #   CLIP caption 인코딩 중 OOM (tmp/r931/logs/ms5_pm3_s0@tag.log, run.out rc=1) 이었는데 ms5 job 은 rc 를 안 봐서 done 0 으로 끝났다
    key = hashlib.md5(os.path.realpath(d).encode()).hexdigest()[:12]; q = f"{O}/mu/{key}"
    if os.path.isfile(f"{q}/preds.npy") and SW.latent_mode(f"{q}/preds.npy"): return f"{q}/preds.npy"
    ns = open(f"{d}/test_valid.txt").read().split(); sm = {k: {} for k in ("pred", "ref", "caption")}; fb = fb or {}
    def find(n, k):
        for c in [d, *fb.get(k, [])]:
            try:
                x = E.path(c, n, k)
            except Exception:   # noqa: BLE001
                x = None
            if x and os.path.isfile(x): return os.path.realpath(x)
        return None
    for n in ns:
        for k in sm:
            sm[k][n] = find(n, k)
    ok = [n for n in ns if all(sm[k][n] for k in sm)]; sm = {k: {n: v[n] for n in ok} for k, v in sm.items()}
    if len(ok) < len(ns):
        raise RuntimeError(f"mu_base {p}: 원본 파일을 {len(ns) - len(ok)}/{len(ns)} 세그에서 못 찾음 (fb={fb})")
    os.makedirs(q, exist_ok=True); E.write_paths(q, ok, sm, valid=ok)
    has = lambda fe: fe and all(os.path.isfile(f"{fe}/{x}/test/{n}_caption.npy") for n in ok for x in ("seq", "token"))
    fe = next((os.path.realpath(c) for c in [E.feat_dir(d), *feats] if has(os.path.realpath(c))), None)   # 같은 caption → 같은 feature, 새 파일 0
    if fe is None:
        fe = f"{O}/mu/feat_{kind}_{a.set}"; [os.makedirs(f"{fe}/{x}", exist_ok=True) for x in ("seq", "token")]   # 세트·문장 종류당 한 벌 (arm·seed 마다 아님)
    m = json.load(open(f"{q}/evsrc.json")); m["feat"] = fe; json.dump(m, open(f"{q}/evsrc.json", "w"))
    json.dump(dict(src=d, kind=kind, n=len(ok), n_src=len(ns), feat=fe, fb=fb), open(f"{q}/mu_info.json", "w"))
    rc = subprocess.call([PL, "scripts/eval/clatr_score_dir.py", f"mu_{key}={q}", "--ckpt", CLATR_V6VLM if kind == "vlm" else CK_TAG, "--standardization", "dynpose49_d200",
                          "--force", "--out_json", f"{q}/clatr_mu.json"], cwd=LC, env={**os.environ, "PYTHONPATH": ".:main",
                                                                                         "CLATR_SEG_CACHE": f"{R}/tmp/clatr_seg_cache.sqlite"},
                         stdout=open(f"{q}/score.log", "w"), stderr=subprocess.STDOUT)
    if rc: raise RuntimeError(f"mu_base {p} rc={rc} → {q}/score.log")
    return f"{q}/preds.npy"


def mu_src(b, fb=None, feats_vlm=(), feats_tag=()):
    """base dict 의 preds·tag_preds 를 μ 판으로 (fb = 원본 파일 출처, 지워진 링크 대비)."""
    return dict(b, preds=mu_base(b["preds"], "vlm", fb, feats_vlm), tag_preds=mu_base(b["tag_preds"], "tag", {k: v for k, v in (fb or {}).items() if k != "caption"}, feats_tag))


def W(*x):
    p = os.path.join(O, a.set, *x); os.makedirs(os.path.dirname(p), exist_ok=True)   # [11-15] 부모 폴더 없어서 로그 open 이 FileNotFoundError (rc j3 · tru steer)
    return p


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + f"[{a.set} s{getattr(a, 'seed', '')}] " + m; print(m, flush=True)
    os.makedirs(W(), exist_ok=True); open(W("run.log"), "a").write(m + "\n")


def J(p, d=None):
    return json.load(open(p)) if os.path.isfile(p) else d


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    exec(compile(open(path).read().split('\nif __name__ == "__main__":')[0], path, "exec"), m.__dict__); return m


_MEMO = {}


def XS():   # 모듈 1 회 적재 (세그마다 다시 읽지 않는다)
    if "xs" not in _MEMO:
        X = _load("xset", f"{PIPE}/ms5/xset.py"); X.a = argparse.Namespace(set=a.set, arm="ours", seed=42, limit=0); X.S = X.SETS[a.set]; _MEMO["xs"] = X
    return _MEMO["xs"]


def SWC():
    """segswap 세트 config (rc: 교체 · cs: 추가 59) — 새 세그 · drop · ref_new · 행별 새 세그 예측 폴더."""
    if "swc" not in _MEMO:
        if a.set in ("csx", "rcx", "csx2", "rcx2", "cxk"):   # [R1030] 확장분: 새 세그 교체·추가 없음 → 최소 config (작업 폴더·코퍼스만 새로)
            X = XS(); _MEMO["swc"] = dict(set=a.set, work=f"{R}/tmp/segswap/{a.set}", corpus=f"{X.S['B']}/corpus", graph=f"{X.S['B']}/graph", eval_data=f"{X.S['B']}/eval",
                                          prompts=X.S["prompts"], track_file="target_track_oc_relab.npz", box_file="subject_box_oc_relab.npz", rows=[], drop=[])
        else:
            _MEMO["swc"] = J(f"{PIPE}/segswap/configs/{ {'rc': 'rc_x600_relab', 'cs': 'cs_x600'}[a.set] }.json")
    return _MEMO["swc"]


def evsrc():
    sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc as E   # noqa: E402
    return E


def names():
    if "names" not in _MEMO:
        if a.set == "v6":
            _MEMO["names"] = ["dynpose_" + "_".join(l.split("/")[1:]) for l in V6().v6_lines()]
        else:
            X = XS(); _MEMO["names"] = [X.nm(l) for l in open(X.SEG()).read().split() if l.strip()]
    return _MEMO["names"]


def swap_new():
    c = SWC(); f = c.get("seg_new")
    return [f"dynpose_{l.split('/')[1]}_{l.split('/')[2]}" for l in open(f).read().split()] if f and os.path.isfile(f) else []


# ---------------------------------------------------------------- view
SUBDIR = {"et_rel": "etrel_tag", "et_ss300": "etAbox_ss300", "gd_rel": "gdrel_tag", "gdv54": "gdv54", "ours": "eval", "pm3": "*", "vlmfit": "*"}


def extra_pred(arm, s, n):
    """ms5 seed 폴더에 없는 세그 n 의 예측: segswap seed 생성 (ms/<arm>/s<s>) → (seed = 기존 단일 seed 행이면) segswap 행 폴더 → r943·r1002 _ms<s> segswap 판."""
    c = SWC(); w = c["work"]; E = evsrc()
    pats = [f"{w}/ms/{arm}/s{s}/*/test/{n}_transforms_pred.json", f"{w}/ms/{arm}/s{s}/test/{n}_transforms_pred.json"]
    X = XS()
    if (arm, s) in X.EXIST[a.set]:
        r = next((r for r in c["rows"] if r["key"] == ("ours" if arm == "ours" else arm)), None)
        if r and r.get("new"):
            d = r["new"].replace("{W}", w); p = E.path(d, n, "pred")
            if os.path.isfile(p): return p
    if arm == "pm3": pats.append(f"{R}/tmp/r943/eval/PresetMath3_vlm_{a.set}_ms{s}*segswap*/test/{n}_transforms_pred.json")
    if arm == "vlmfit": pats.append(f"{R}/tmp/r1002/eval/VLMFit_{a.set}_r1002_ms{s}*segswap*/test/{n}_transforms_pred.json")
    for p in pats:
        g = sorted(glob.glob(p))
        if g: return g[0]
    return None


def ref_of(n, kind):
    E = evsrc(); X = XS(); c = SWC()
    for d in (X.REF(), c.get("ref_new")):
        if d:
            p = E.path(d, n, kind)
            if os.path.isfile(p): return os.path.realpath(p)
    return None


def build_view(arm, s, out):
    """arm·seed 의 pre 예측 매니페스트 (세트 목록 전부, 없는 세그는 빼고 보고)."""
    E = evsrc(); X = XS(); X.a.arm, X.a.seed = arm, s; d = X.ev(arm, s); ns = names(); sm = {k: {} for k in ("pred", "ref", "caption")}; miss = []
    for n in ns:
        p = E.path(d, n, "pred") if os.path.isdir(d) else ""
        p = p if p and os.path.isfile(p) else extra_pred(arm, s, n)
        r_, c_ = ref_of(n, "ref"), ref_of(n, "caption")
        if not (p and r_ and c_):
            miss.append(n); continue
        sm["pred"][n], sm["ref"][n], sm["caption"][n] = os.path.realpath(p), r_, c_
    ok = sorted(sm["pred"]); os.makedirs(out, exist_ok=True); E.write_paths(out, ok, sm, valid=ok)
    return len(ok), miss


def st_view():
    E = evsrc(); ns = names()
    rv = W("view", "REF"); sm = {k: {n: ref_of(n, "ref" if k != "caption" else "caption") for n in ns} for k in ("ref", "caption")}; sm["pred"] = dict(sm["ref"])
    ok = sorted(n for n in ns if all(sm[k][n] for k in sm)); os.makedirs(rv, exist_ok=True); E.write_paths(rv, ok, {k: {n: sm[k][n] for n in ok} for k in sm}, valid=ok)
    rep = {"REF": len(ok)}
    for s in SEEDS:
        for arm in BASE_ARMS + ["ours"]:
            n_, miss = build_view(arm, s, W("view", f"{arm}_s{s}")); rep[f"{arm}_s{s}"] = dict(n=n_, missing=miss[:5], n_missing=len(miss))
    json.dump(rep, open(W("view", "report.json"), "w"), indent=1); log(f"view {json.dumps({k: (v if isinstance(v, int) else v['n']) for k, v in rep.items()})}")


def ready(s, arms=None):
    arms = arms or BASE_ARMS; rep = J(W("view", "report.json"), {}); full = len(names())
    return all(rep.get(f"{x}_s{s}", {}).get("n") == full for x in arms)


# ---------------------------------------------------------------- steer
def steer_full():
    return W(f"s{a.seed}", "steer")


def st_steer():
    """seed 하나 · shard 하나 (CPU). view 가 세트 전부를 덮어야 시작 (아니면 rc 4 → 배정기 재시도)."""
    arms_ = a.farms.split(",") if a.farms else BASE_ARMS
    ns = names(); farms = {x: W("view", f"{x}_s{a.seed}") for x in arms_}
    for it in range(72):   # segswap seed 생성 (새 세그) 이 늦게 끝날 수 있어 5 분마다 view 다시 (최대 6 h) — rc 4 재시도 3 회 한도에 안 걸리게 job 안에서 기다린다
        miss = {}
        for x in arms_:
            if a.shard == 0 and a.cstage == "full":   # view 를 쓰는 건 shard 0 하나 (동시 쓰기 방지), 나머지는 읽어서 확인만
                n_, m_ = build_view(x, a.seed, farms[x]); m_ = len(m_)
            else:
                E = evsrc(); E._cache.clear(); m_ = sum(1 for n in ns if not os.path.isfile(E.path(farms[x], n, "pred"))) if os.path.isfile(f"{farms[x]}/evsrc.json") else len(ns)
            if m_: miss[x] = m_
        if not miss or sum(miss.values()) <= int(os.environ.get("LCV_STEER_TOL", "0")): break   # [11-15] TOL = 빠진 세그 몇 개는 빼고 진행 (rc 599/600) — 기본 0 = 예전 그대로
        log(f"steer 대기 ({it}): view 미완 {miss}"); time.sleep(300)
    else:
        raise SystemExit(4)
    if miss:   # [11-15] TOL 로 넘어온 경우: 모든 arm 에 pred 가 있는 세그만
        E = evsrc(); E._cache.clear(); ns = [n for n in ns if all(os.path.isfile(E.path(farms[x], n, "pred") or "") for x in arms_)]; log(f"steer TOL: 빠진 {miss} → {len(ns)} 세그")
    full = steer_full(); os.makedirs(full, exist_ok=True); open(f"{full}/names.txt", "w").write("\n".join(sorted(ns)) + "\n")
    json.dump(dict(full=full, farms=farms, names_file=f"{full}/names.txt", ours=W("view", "REF")), open(f"{full}/swap.json", "w"), indent=1)
    allf = {x: W("view", f"{x}_s{a.seed}") for x in BASE_ARMS}   # swap.json 은 arm 전부 (fullfin 이 a.farms 만 본다)
    json.dump(dict(full=full, farms=allf, names_file=f"{full}/names.txt", ours=W("view", "REF")), open(f"{full}/swap.json", "w"), indent=1)
    rc = subprocess.call([PL, "-u", f"{PIPE}/camsteer/run.py", "--set", a.set, "--stage", a.cstage, "--farms", ",".join(arms_), "--eta", "0.5764", "--bs", "32",
                          "--shard", str(a.shard), "--nshard", str(a.nshard), "--swap_json", f"{full}/swap.json", "--gpu", "0"],
                         cwd=f"{R}/tmp/camsteer", env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8"},
                         stdout=open(W(f"s{a.seed}", f"steer_{a.cstage}_{a.shard}_{'+'.join(arms_)[:30]}.log"), "w"), stderr=subprocess.STDOUT)
    log(f"steer {a.cstage} shard {a.shard}/{a.nshard} rc={rc}"); raise SystemExit(rc)


# ---------------------------------------------------------------- J3
def j3_dir(s):
    return f"{R}/tmp/gj3/C/ms{s}/{a.set}_all"


def st_j3():
    sl = XS().SEG()
    rc = subprocess.call([PL, "-u", f"{PIPE}/gj3/run.py", "--stage", "xinfer", "--data", a.set, "--part", "all" if a.set in ("rc", "csx", "rcx", "csx2", "rcx2", "cxk") else "fill", "--seed", str(a.seed), "--gpu", a.gpu,
                          "--seglist", sl, "--out", j3_dir(a.seed)], cwd=R, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu},
                         stdout=open(W(f"s{a.seed}", "j3.log"), "w"), stderr=subprocess.STDOUT)
    log(f"j3 rc={rc}"); raise SystemExit(rc)


def j3_view(s):
    """J3 예측 view: seed 42 = gj3 eval/gj3_J3_<set> (+ segswap j3) · 그 밖 = j3_dir(s). ref·caption = REF."""
    E = evsrc(); ns = names(); out = W("view", f"j3_s{s}"); c = SWC()
    srcs = [f"{R}/tmp/gj3/eval/gj3_J3_{a.set}", f"{c['work']}/C/j3"] if s == 42 and a.set not in ("csx", "rcx", "csx2", "rcx2", "cxk") else [j3_dir(s)]   # [R1030] 확장분은 seed 42 도 새로
    sm = {k: {} for k in ("pred", "ref", "caption")}
    for n in ns:
        p = next((E.path(d, n, "pred") for d in srcs if os.path.isfile(E.path(d, n, "pred"))), None)
        r_, c_ = ref_of(n, "ref"), ref_of(n, "caption")
        if p and r_ and c_:
            sm["pred"][n], sm["ref"][n], sm["caption"][n] = os.path.realpath(p), r_, c_
    ok = sorted(sm["pred"]); os.makedirs(out, exist_ok=True); E.write_paths(out, ok, sm, valid=ok); return out, ok


def j3_changed(s):
    """J3 ≠ Ours (같은 seed) 세그 — 위치 차 프레임 평균 > 1e-6 (나머지는 Ours pre 채점 그대로)."""
    E = evsrc(); jv, ok = j3_view(s); ov = W("view", f"ours_s{s}"); ch = []
    mats = lambda p: np.array([f["transform_matrix"] for f in json.load(open(p))["frames"]], np.float64)
    for n in ok:
        po = E.path(ov, n, "pred")
        if not os.path.isfile(po): ch.append(n); continue
        A, B = mats(E.path(jv, n, "pred")), mats(po)
        if A.shape != B.shape or not np.isfinite(A).all() or np.abs(A - B).max() > 1e-6: ch.append(n)
    f = W(f"s{s}", "j3_changed.txt"); os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "w").write("\n".join(ch) + "\n"); return f, len(ch), len(ok)


# ---------------------------------------------------------------- post (segswap 엔진)
def base_src(arm, s):
    """ms5 seed s 의 pre 세그별 채점 (xset st_score·st_inv 규칙) → segswap base dict. inview = inv_all 을 한 파일로 (라벨 lab)."""
    X = XS(); X.a.arm, X.a.seed = arm, s; L_ = X.lab(arm, s); xb = X.xb(arm, s)
    iv = X.inv_all(arm, s); f = W(f"s{s}", "base", f"{arm}_inv.csv"); os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scene", "name", "arm", "inview_mean"]); w.writeheader()
        for n, v in sorted(iv.items()):
            w.writerow(dict(scene=n[len("dynpose_"):].rsplit("_", 1)[0], name=n, arm=L_, inview_mean=v))
    e_ = X.ev(arm, s)
    return mu_src(dict(preds=f"{xb}/mir/preds.npy", tag_preds=f"{R}/tmp/r931/ev/{L_}@tag/preds.npy", coll=[f"{xb}/score/scene/coll_esdf/per_entry.csv", L_],
                       box=[f"{xb}/score/boxsif/rows.csv", L_], inv=[f, L_]), fb={"pred": [e_], "ref": [e_, X.REF()], "caption": [e_, X.REF()]})


def seed_config(s):
    c = SWC(); w = W(f"s{s}", "sw"); rows = []
    for x in BASE_ARMS:
        rows.append(dict(key=f"{x}_st", label=LABEL[x], new=f"{steer_full_s(s)}/{x}__C25x4", names=f"act+new:{steer_full_s(s)}/{x}__C25x4/steer_meta.json", base=base_src(x, s)))
    jf, nch, nall = j3_changed(s)
    rows.append(dict(key="j3", label=LABEL["j3"], new=W("view", f"j3_s{s}"), names=f"list+new:{jf}", base=base_src("ours", s)))
    cfg = {k: c[k] for k in ("set", "corpus", "graph", "eval_data", "prompts", "track_file", "box_file") if k in c}
    X = XS()
    cfg.update(work=w, res=W(f"s{s}", "res"), seg_new=c.get("seg_new") if a.set == "rc" else "", ref_new=W("view", "REF"), drop=c.get("drop", []) if a.set == "rc" else [],
               tagpre=f"mspost_{a.set}_s{s}", tag_dir=X.S["tag_td"], rows=rows, _why=f"mspost seed {s}: steer/J3 후 지표, J3 바뀐 세그 {nch}/{nall}")
    f = W(f"s{s}", "segswap_cfg.json"); os.makedirs(os.path.dirname(f), exist_ok=True); json.dump(cfg, open(f, "w"), indent=1, ensure_ascii=False); return f


def steer_full_s(s):
    return W(f"s{s}", "steer")



# ---------------------------------------------------------------- v6 (ms5 run.py 규칙: base = tmp/ms5/<arm>/s<s> · r878 채점 · steer = tmp/camsteer/ms5/v6/s<s> · J3 = tmp/gj3/eval/gj3_J3_v6_ms<s>)
V6_GRAPH = f"{R}/camera_generation/dataset/out_dynpose_v5nd"; V6_ED = "/data1/cympyc1785/data/DynPose-100K-nd"
J3_V6_OFFICIAL = f"{R}/results/20261113_guidance_j3_official"


def base_src_v6(arm, s):
    M_ = V6(); M_.a.arm, M_.a.seed = arm, s; b = M_.base(arm, s); L_ = M_.lab(arm, s)
    iv = M_.inv_rows(arm, s); f = W(f"s{s}", "base", f"{arm}_inv.csv"); os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scene", "name", "arm", "inview_mean"]); w.writeheader()
        for n, v in sorted(iv.items()):
            w.writerow(dict(scene=n[len("dynpose_"):].rsplit("_", 1)[0], name=n, arm=f"{L_}@vlm", inview_mean=v))
    e_ = M_.ev(arm, s)   # 원 채점의 pred·ref·VLM 문장 출처 (r878 @vlm = 이 폴더) · tag 문장 = view 의 test/*_caption.json (실파일, 남아 있음)
    return mu_src(dict(preds=f"{b}/score/parts/{L_}@vlm/ev_v6/preds.npy", tag_preds=f"{R}/tmp/r931/ev/{M_.tagname(arm, s)}@tag/preds.npy",
                       coll=[f"{b}/score/v6/scene_vlm/coll_esdf/per_entry.csv", f"{L_}@vlm"], box=[f"{b}/boxsif/rows.csv", f"{L_}@vlm"], inv=[f, f"{L_}@vlm"]),
                  fb={"pred": [e_], "ref": [e_, M_.OURS42], "caption": [e_, M_.OURS42]},
                  feats_vlm=[M_.OURS42], feats_tag=[f"{R}/tmp/r931/ev/camsteer_v6f_et_rel_c25x4@tag"])   # 같은 VLM 문장·tag 문장 (tagtext_r10m concise) 의 기존 CLIP 캐시


def j3_changed_v6(s):
    E = evsrc(); M_ = V6(); M_.a.arm, M_.a.seed = "ours", s; od = M_.ev("ours", s); jd = f"{R}/tmp/gj3/eval/gj3_J3_v6_ms{s}"; ns = names(); ch = []
    mats = lambda p: np.array([fr["transform_matrix"] for fr in json.load(open(p))["frames"]], np.float64)
    for n in ns:
        pj, po = E.path(jd, n, "pred"), E.path(od, n, "pred")
        if not os.path.isfile(pj): continue
        if not os.path.isfile(po): ch.append(n); continue
        A, B = mats(pj), mats(po)
        if A.shape != B.shape or not np.isfinite(A).all() or np.abs(A - B).max() > 1e-6: ch.append(n)
    f = W(f"s{s}", "j3_changed.txt"); os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "w").write("\n".join(ch) + "\n"); return f, len(ch)


def seed_config_v6(s):
    w = W(f"s{s}", "sw"); st = f"{R}/tmp/camsteer/ms5/v6/s{s}"; rows = []
    for x in BASE_ARMS:
        rows.append(dict(key=f"{x}_st", label=LABEL[x], new=f"{st}/{x}__C25x4", names=f"act+new:{st}/{x}__C25x4/steer_meta.json", base=base_src_v6(x, s),
                         only=["clatr", "tag", "coll", "inv"]))
    if s != 42:
        jf, nch = j3_changed_v6(s)
        rows.append(dict(key="j3", label=LABEL["j3"], new=f"{R}/tmp/gj3/eval/gj3_J3_v6_ms{s}", names=f"list+new:{jf}", base=base_src_v6("ours", s), only=["clatr", "tag", "coll", "inv"]))
    cfg = dict(set="v6", corpus=V6().C6, graph=V6_GRAPH, eval_data=V6_ED, prompts="prompts_vlmfin.json", track_file="target_track_oc.npz", box_file="subject_box_oc.npz",
               work=w, res=W(f"s{s}", "res"), seg_new="", ref_new=V6().OURS42, drop=[], tagpre=f"mspost_v6_s{s}", tag_dir="", rows=rows,
               _why=f"mspost v6 seed {s}: steer (C25x4, tmp/camsteer/ms5/v6) · J3 (gj3 ms{s}) 후 지표, 바뀐 세그만 채점")
    f = W(f"s{s}", "segswap_cfg.json"); os.makedirs(os.path.dirname(f), exist_ok=True); json.dump(cfg, open(f, "w"), indent=1, ensure_ascii=False); return f

def st_post():
    """seed 하나: config → segswap score (바뀐 세그만, GPU 병렬) · merge (swap_scores --jobs). row_names 에 'act+new:' · 'list+new:' 분기를 덧댄다 (segswap 파일은 안 고침)."""
    if a.set == "v6":
        return post_v6()
    X = XS(); sc_ents = set(X.lines(X.ents("sc")))
    for it in range(144):   # pre 채점 (scene·box·tag·inview) 이 다 찰 때까지 10 분마다 (최대 24 h) — 펌프가 inview 조각 job 을 늦게 넣는다
        lack = {}
        for x in BASE_ARMS + ["ours"]:
            X.a.arm, X.a.seed = x, a.seed; xb = X.xb(x, a.seed); L_ = X.lab(x, a.seed)
            need = [f"{xb}/mir/preds.npy", f"{R}/tmp/r931/ev/{L_}@tag/preds.npy", f"{xb}/score/scene/coll_esdf/per_entry.csv", f"{xb}/score/boxsif/rows.csv"]
            nv = len(set(X.inv_all(x, a.seed)) & sc_ents); pv = len([n for n in sc_ents if os.path.isfile(evsrc().path(W("view", f"{x}_s{a.seed}"), n, "pred"))])
            if not all(os.path.isfile(p) for p in need) or nv < 0.98 * max(pv - 2, 1):
                lack[x] = dict(files=[os.path.basename(p) for p in need if not os.path.isfile(p)], inv=f"{nv}/{pv}")
        if not lack: break
        log(f"post 대기 ({it}): pre 채점 미완 {lack}"); time.sleep(600)
    else:
        raise SystemExit(4)
    cf = seed_config(a.seed); SW = _load("segswap", f"{PIPE}/segswap/run.py"); SW.C = json.load(open(cf))
    SW.a = argparse.Namespace(config=cf, stage="score,merge", gpu=a.gpu, rows="", swap_workers=6, gpus=a.gpus or a.gpu, div_mu=False, sanity=False)
    orig = SW.row_names
    def row_names(k):
        r = next((r for r in SW.C["rows"] if r["key"] == k), {}); spec = r.get("names", "new")
        if spec.startswith("act+new:"):
            return sorted(set(J(spec[8:], {}).get("act_names", [])) | set(SW.new_names()))
        if spec.startswith("list+new:"):
            return sorted(set(open(spec[9:]).read().split()) | set(SW.new_names()))
        return orig(k)
    SW.row_names = row_names
    if not SW.C.get("seg_new"):
        SW.new_names = lambda: []
    SW.src_key = lambda k: k
    for st in ("score", "merge"):
        getattr(SW, f"st_{st}")()
    if not J(SW.W("merged.json"), {}):   # [11-16] merge 가 행을 하나도 못 읽으면 실패로 (예전엔 rc 0 으로 지나가 빈 표 — v6 tag_dir · rc act 0)
        log("post: merged.json 비었음 → rc 5"); raise SystemExit(5)
    log(f"post done → {SW.W('merged.json')}")



def _run_segswap(cf):
    SW = _load("segswap", f"{PIPE}/segswap/run.py"); SW.C = json.load(open(cf))
    SW.a = argparse.Namespace(config=cf, stage="score,merge", gpu=a.gpu, rows="", swap_workers=6, gpus=a.gpus or a.gpu, div_mu=False, sanity=False)
    orig = SW.row_names
    def row_names(k):
        r = next((r for r in SW.C["rows"] if r["key"] == k), {}); spec = r.get("names", "new"); nw = set(SW.new_names()) if SW.C.get("seg_new") else set()
        if spec.startswith("act+new:"):
            return sorted(set(J(spec[8:], {}).get("act_names", [])) | nw)
        if spec.startswith("list+new:"):
            return sorted(set(open(spec[9:]).read().split()) | nw)
        return orig(k)
    SW.row_names = row_names
    if not SW.C.get("seg_new"):
        SW.new_names = lambda: []
    SW.src_key = lambda k: k
    real_aim = SW.aim
    if a.set == "v6":   # v6 SiF visible 채점 대상은 subject-centric 전체 (aim 무관) — segswap score 는 look_at 만 고르므로 score 동안만 sc 로, 표 (merge) 는 실제 aim
        sc = set(open(f"{R}/tmp/r948/ent_inv_all.txt").read().split()); SW.aim = lambda n: "look_at" if n in sc else "free"
    SW.st_score(); SW.aim = real_aim; SW.st_merge()
    log(f"post done → {SW.W('merged.json')}")


def post_v6():
    nsc = len(open(f"{R}/tmp/r948/ent_inv_all.txt").read().split())
    for it in range(288):   # J3 (seed≠42) 결합 · pre 채점 (tag · inview 조각) 이 다 찰 때까지 10 분마다 (최대 48 h)
        lack = {}
        if a.seed != 42 and not os.path.isfile(f"{R}/tmp/gj3/eval/gj3_J3_v6_ms{a.seed}/test_valid.txt"): lack["j3"] = "gj3_J3_v6_ms 없음"
        for x in BASE_ARMS + (["ours"] if a.seed != 42 else []):
            b_ = base_src_v6(x, a.seed); miss = [k for k, v in b_.items() if not os.path.isfile(v if isinstance(v, str) else v[0])]
            ninv = sum(1 for _ in open(b_["inv"][0])) - 1
            if miss or ninv < 0.98 * nsc: lack[x] = dict(files=miss, inv=f"{ninv}/{nsc}")
        if not lack: break
        log(f"post v6 대기 ({it}): {lack}"); time.sleep(600)
    else:
        raise SystemExit(4)
    _run_segswap(seed_config_v6(a.seed))

# ---------------------------------------------------------------- [R1030] x1050 = 기존 세트 (--set cs|rc) seed 별 병합 + 확장분 (--add_set csx|rcx) 세그 추가
def st_merge1050():
    """이 코드가 답하는 질문: 기존 600 (steer·J3 후 seed 별 merged 세그 결과) 에 확장분 450 을 세그 단위로 더하면 x1050 multi-seed 표는 얼마인가?
    seed·행마다 swap_scores --jobs (clatr·tag = preds.npy 세그 추가 → eval_only 재집계, coll·box·inv = csv 행 추가, arm 라벨은 기존 쪽으로) → <W>/x1050/s<s>/merged.json
    → results/20261114_multiseed/<set>1050_post{,_vlmfit}.csv. 기존·확장분 m/ 폴더는 읽기만."""
    sys.path.insert(0, f"{LC}/scripts/eval"); add = a.add_set; SW = f"{LC}/scripts/eval/swap_scores.py"
    XA = _load("xset_add", f"{PIPE}/ms5/xset.py"); cor = {a.set: f"{XS().S['B']}/corpus", add: f"{XA.SETS[add]['B']}/corpus"}
    pr = {a.set: XS().S["prompts"], add: XA.SETS[add]["prompts"]}; _aim = {}
    def aim(n):
        if n not in _aim:
            v, k = n[len("dynpose_"):].rsplit("_", 1)
            for st in (a.set, add):
                p = f"{cor[st]}/dynpose/{v}/da3/{pr[st]}"
                if os.path.isfile(p):
                    _aim[n] = J(p)[k].get("aim", "look_at"); break
            else:
                _aim[n] = "look_at"
        return _aim[n]
    Mn = lambda xs: (sum(xs) / len(xs)) if xs else None
    pc = lambda v: "-" if v is None else f"{100 * v:.2f}"; f4 = lambda v: "-" if v in (None, "") else f"{float(v):.4f}"
    keys = [x + "_st" for x in BASE_ARMS if x != "pm3"] + ["j3"]; lab_of = {x + "_st": LABEL[x] for x in BASE_ARMS}; lab_of["j3"] = LABEL["j3"]
    per = {}
    for s in SEEDS:
        b0 = W(a.merge_base, f"s{s}", "m") if a.merge_base else W(f"s{s}", "sw", "m")   # [R1031] --merge_base x1050 = 앞 병합 결과 위에 또 더하기
        a0, o0 = f"{O}/{add}/s{s}/sw/m", W(a.merge_tag, f"s{s}", "m"); jobs = []; plan = {}
        for k in keys:
            if not (os.path.isdir(f"{b0}/{k}") and os.path.isdir(f"{a0}/{k}")):
                log(f"merge1050 s{s} {k}: 없음 (base {os.path.isdir(f'{b0}/{k}')} add {os.path.isdir(f'{a0}/{k}')})"); continue
            q = f"{o0}/{k}"; os.makedirs(q, exist_ok=True); plan[k] = q
            for kind in ("clatr", "tag"):
                jobs.append(dict(mode="clatr", base=f"{b0}/{k}/{kind}/preds.npy", add=[f"{a0}/{k}/{kind}/preds.npy"], drop="", out=f"{q}/{kind}"))
            for kind, key in (("coll", "entry"), ("box", "name"), ("inv", "name")):
                bf, af = f"{b0}/{k}/{kind}.csv", f"{a0}/{k}/{kind}.csv"; br = list(csv.DictReader(open(bf))); blab = br[0]["arm"] if br else ""
                ar = [dict(r, arm=blab) for r in csv.DictReader(open(af))]; ab = f"{q}/{kind}_add.csv"
                with open(ab, "w", newline="") as fh:
                    if ar:
                        w = csv.DictWriter(fh, fieldnames=list(ar[0].keys())); w.writeheader(); w.writerows(ar)
                jobs.append(dict(mode="csv", base=bf, add=[ab] if ar else [], key=key, drop="", out=f"{q}/{kind}.csv"))
        jf = f"{o0}/jobs.json"; os.makedirs(o0, exist_ok=True); json.dump(jobs, open(jf, "w"), indent=1)
        rc = subprocess.call([PL, SW, "--jobs", jf, "--workers", "4"], cwd=LC, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu},
                             stdout=open(f"{o0}/swap.log", "w"), stderr=subprocess.STDOUT); log(f"merge1050 s{s} swap rc={rc}")
        res = {}
        for k, q in plan.items():
            c = {kk[4:] if kk.startswith("val/") else kk: v for kk, v in J(f"{q}/clatr/metrics.json", {}).items()}; t = {kk[4:] if kk.startswith("val/") else kk: v for kk, v in J(f"{q}/tag/metrics.json", {}).items()}
            ce = [r for r in csv.DictReader(open(f"{q}/coll.csv")) if not r.get("error")]
            iv = {r["name"]: float(r["inview_mean"]) for r in csv.DictReader(open(f"{q}/inv.csv")) if r["inview_mean"] not in ("", "None", "nan")}
            res[lab_of[k]] = dict(n=J(f"{q}/clatr/swap_info.json", {}).get("total", "-"), FD=f4(c.get("clatr/fcd")), Cov=f4(c.get("clatr/coverage")), Tag=f4(t.get("clatr/clatr_score")),
                                  F1=f4(c.get("captions/fscore")), esdf_all=pc(Mn([float(r["coll_any"]) for r in ce])), esdf_static=pc(Mn([float(float(r["coll_static_frac"]) > 0) for r in ce])),
                                  esdf_dyn=pc(Mn([float(float(r["coll_dyn_frac"]) > 0) for r in ce])), sif_sc=pc(Mn(list(iv.values()))),
                                  sif_la=pc(Mn([v for n, v in iv.items() if aim(n) == "look_at"])), n_coll=len(ce), n_inv=len(iv), key=k)
        json.dump(res, open(W(a.merge_tag, f"s{s}", "merged.json"), "w"), indent=1, ensure_ascii=False); per[s] = res; log(f"merge1050 s{s} {json.dumps({l: v['n'] for l, v in res.items()}, ensure_ascii=False)}")
    K = [("FD", "FD ↓"), ("Cov", "Coverage ↑"), ("Tag", "CLaTr-Tag ↑"), ("F1", "F1 ↑"), ("esdf_all", "ESDF all"), ("esdf_static", "ESDF static"), ("esdf_dyn", "ESDF dyn"),
         ("sif_sc", "SiF visible (sc) ↑"), ("sif_la", "SiF visible (look_at) ↑")]
    for of_, labs in ((f"{RES}/{a.set}{a.merge_tag[1:]}_post.csv", [LABEL[x] for x in ("et_rel", "et_ss300", "gd_rel", "gdv54")] + [LABEL["j3"]]), (f"{RES}/{a.set}{a.merge_tag[1:]}_post_vlmfit.csv", [LABEL["vlmfit"]])):
        _table(per, labs, K, of_)
    json.dump({str(s): per[s] for s in SEEDS}, open(f"{RES}/{a.set}{a.merge_tag[1:]}_post_per_seed.json", "w"), indent=1, ensure_ascii=False)
    # APD (camera space) = 세그 평균 → 두 세트 n 가중 평균 (divmetrics.aggregate 가 세그 단순 평균이라 정확)
    da, db = J(f"{RES}/{a.set}{a.merge_base[1:]}_diversity_pos.json", {}).get("res", {}), J(f"{RES}/{add}_diversity_pos.json", {}).get("res", {}); out = {}
    for x in DIV_ARMS[add]:
        u, v = da.get(x), db.get(x)
        if not (u and v): continue
        na, nb = u.get("n_pos", u.get("n", 0)), v.get("n_pos", v.get("n", 0)); w_ = lambda k: (u[k] * na + v[k] * nb) / (na + nb) if (na + nb) and u.get(k) is not None and v.get(k) is not None else None
        out[x] = dict(n=na + nb, apd_pos_S=w_("apd_pos_S"), apd_rot_deg=w_("apd_rot_deg"), var_pos_S2=w_("var_pos_S2"), var_rot_deg2=w_("var_rot_deg2"))
    json.dump(dict(res=out, how=f"{a.set} ({RES}/{a.set}_diversity_pos.json) + {add} n 가중 평균"), open(f"{RES}/{a.set}{a.merge_tag[1:]}_diversity_pos.json", "w"), indent=1)
    with open(f"{RES}/{a.set}{a.merge_tag[1:]}_diversity_pos.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["arm", "n", "APD pos/S", "APD rot (deg)", "Var pos/S²", "Var rot (deg²)"])
        for x, v in out.items():
            w.writerow([x, v["n"]] + [("-" if v[k] is None else f"{v[k]:.6f}") for k in ("apd_pos_S", "apd_rot_deg", "var_pos_S2", "var_rot_deg2")])
    log(f"merge1050 APD → {RES}/{a.set}{a.merge_tag[1:]}_diversity_pos.csv")


# ---------------------------------------------------------------- table
def st_table():
    K = [("FD", "FD ↓"), ("Cov", "Coverage ↑"), ("Tag", "CLaTr-Tag ↑"), ("F1", "F1 ↑"), ("esdf_all", "ESDF all"), ("esdf_static", "ESDF static"), ("esdf_dyn", "ESDF dyn"),
         ("sif_sc", "SiF visible (sc) ↑"), ("sif_la", "SiF visible (look_at) ↑")]
    per = {s: J(W(f"s{s}", "sw", "merged.json"), {}) for s in SEEDS}
    if a.set == "v6" and LABEL["j3"] not in per[42]:   # v6 seed 42 Ours + J3 = 공식 단일 seed 행 (results/20261113_guidance_j3_official/v6_pct.csv · SOTA 표 SiF look_at 78.80) — 다시 채점 안 함
        per[42][LABEL["j3"]] = dict(n=6027, FD="4.5711", Cov="0.9243", Tag="72.9531", F1="0.6880", esdf_all="0.55", esdf_static="0.50", esdf_dyn="0.20", sif_sc="77.61", sif_la="78.80",
                                    src="results/20261113_guidance_j3_official/v6_pct.csv")
    # [11-14 main] 보고 표 6 행 순서 고정, VLM+fitting 은 따로 저장 · ESDF 는 원값 (격자 밖 = 충돌 없음, N/A 안 씀)
    for of_, labs in ((f"{RES}/{a.set}_post.csv", [LABEL[x] for x in ("pm3", "et_rel", "et_ss300", "gd_rel", "gdv54")] + [LABEL["j3"]]),
                      (f"{RES}/{a.set}_post_vlmfit.csv", [LABEL["vlmfit"]])):
        _table(per, labs, K, of_)
    json.dump({str(s): per[s] for s in SEEDS}, open(f"{RES}/{a.set}_post_per_seed.json", "w"), indent=1, ensure_ascii=False)


def _table(per, labs, K, of):
    rows = [["model", "seeds"] + [h for _, h in K] + ["n"]]
    for lab in labs:
        vs = {s: per[s].get(lab) for s in SEEDS if per[s].get(lab)}
        line = [lab, ",".join(map(str, vs))]
        for k, _ in K:
            xs = [float(v[k]) for v in vs.values() if v.get(k) not in (None, "-", "N/A")]
            line.append("-" if not xs else (f"{np.mean(xs):.4f} ± {np.std(xs):.4f}" if k in ("FD", "Cov", "Tag", "F1") else f"{np.mean(xs):.2f} ± {np.std(xs):.2f}"))
        line.append("/".join(str(v.get("n", "-")) for v in vs.values())); rows.append(line)
    os.makedirs(RES, exist_ok=True)
    with open(of, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    log(f"table → {of}"); print(open(of).read())


# ---------------------------------------------------------------- enqueue
def _qids():
    ids = set()
    for l in open(f"{Q}/queue.jsonl"):
        try: ids.add(json.loads(l)["id"])
        except Exception: pass   # noqa: BLE001
    return ids


def waitcmd(ids, hours=30):
    if not ids: return ""
    return "".join(f't=0; until [ -f {Q}/done/{i} ]; do sleep 60; t=$((t+1)); [ $t -gt {hours * 60} ] && exit 3; done; [ "$(cat {Q}/done/{i})" = 0 ] || exit 4; ' for i in ids)


def pre_jobs(s):
    """seed s 의 pre 채점 job id (ms5 xset 펌프가 넣는 이름) — 큐에 있는 것만."""
    have = _qids(); out = []
    for arm in BASE_ARMS + ["ours"]:
        for i in (f"ms5{a.set}_{arm}_s{s}_infer_score", f"ms5{a.set}_{arm}_s{s}_score"):
            if i in have: out.append(i)
    return out


def inv_jobs(s):
    """seed s 의 pre SiF visible 조각 job (base 의 inview 가 다 차야 post 표가 맞다)."""
    have = _qids(); return sorted(i for i in have if i.startswith(f"ms5{a.set}_") and f"_s{s}_inv" in i and i.split("_")[1] in BASE_ARMS + ["ours"])


def st_enqueue():
    me = f"{PL} -u {PIPE}/mspost/run.py --set {a.set}"; jobs = []; have = _qids()
    for s in SEEDS:
        pre = pre_jobs(s); sid = [f"mspost_{a.set}_s{s}_steer{i}" for i in range(NSHARD)]
        for i in range(NSHARD):
            jobs.append(dict(id=sid[i], cmd=f"cd {R} && {waitcmd(pre)}{me} --stage steer --seed {s} --cstage full --shard {i} --nshard {NSHARD}", mem_gb=0, gpus="0123", prio=6,
                             train=False, cwd=R, desc=f"mspost {a.set} s{s} C25x4 steer shard {i}/{NSHARD} (CPU)"))
        fin = f"mspost_{a.set}_s{s}_steerfin"
        jobs.append(dict(id=fin, cmd=f"cd {R} && {waitcmd(sid)}{me} --stage steer --seed {s} --cstage fullfin --shard 0 --nshard 1", mem_gb=0, gpus="0123", prio=6, train=False, cwd=R,
                         desc=f"mspost {a.set} s{s} steer fullfin (CPU)"))
        j3 = []
        if s != 42 or a.set in ("csx", "rcx", "csx2", "rcx2", "cxk"):
            j3 = [f"mspost_{a.set}_s{s}_j3"]
            jobs.append(dict(id=j3[0], cmd=f"cd {R} && {waitcmd(pre)}{me} --stage j3 --seed {s} --gpu {{GPU}}", mem_gb=28, gpus="0123", prio=7, train=False, cwd=R,
                             desc=f"mspost {a.set} s{s} Ours + J3 생성 (gj3 xinfer --seed)"))
        jobs.append(dict(id=f"mspost_{a.set}_s{s}_post", cmd=f"cd {R} && {waitcmd([fin] + j3 + pre + inv_jobs(s))}{me} --stage post --seed {s} --gpu {{GPU}}", mem_gb=16, gpus="0123", prio=6,
                         train=False, cwd=R, desc=f"mspost {a.set} s{s} steer·J3 후 채점 (바뀐 세그만) + 병합"))
    jobs.append(dict(id=f"mspost_{a.set}_table", cmd=f"cd {R} && {waitcmd([f'mspost_{a.set}_s{s}_post' for s in SEEDS])}{me} --stage table", mem_gb=0, gpus="0123", prio=6,
                     train=False, cwd=R, desc=f"mspost {a.set} 표 (mean ± std)"))
    new = [j for j in jobs if j["id"] not in have]
    if a.dry:
        print(json.dumps(new, ensure_ascii=False, indent=1)[:3000]); return
    with open(f"{Q}/queue.jsonl", "a") as fh:
        for j in new:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    log(f"enqueue {len(new)} job: {[j['id'] for j in new]}")



# ---------------------------------------------------------------- diversity (μ 잠재) — [11-14 main] CLaTr 추출이 잠재를 샘플링해 같은 궤적도 L2 ≈ 15.5 → APD·Var emb 바닥 잡음.
# diversity 는 +model.sample_mean=true (μ, 결정적) 로 다시 추출 (SOTA 지표 FD·Cov·Tag·F1 은 예전 추출 그대로). pos·rot 은 궤적에서 직접이라 그대로.
DIV_ARMS = {"v6": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "pm3", "vlmfit"], "cs": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "pm3", "vlmfit"],
            "rc": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "pm3", "vlmfit"],   # [11-15] rc 도 divpos (cs 와 같은 arm)
            "tru": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "pm3", "vlmfit"],
            "csx": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "vlmfit"], "rcx": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "vlmfit"], "rcx2": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "vlmfit"], "csx2": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "vlmfit"], "cxk": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "vlmfit"]}   # [R1030] pm3 제외   # [11-15] tru 도 VLM+fitting (seed 별 r1def, 공유 세대 r1002v_tru_vlm_ms)


def V6():
    if "v6" not in _MEMO:
        M_ = _load("ms5v6", f"{PIPE}/ms5/run.py"); M_.a = argparse.Namespace(set="v6", arm="ours", seed=42, limit=0); _MEMO["v6"] = M_
    return _MEMO["v6"]


def div_ctx():
    """(names, ev(arm, s), ref 폴더, scale(n))."""
    if a.set == "v6":
        M_ = V6(); ns = ["dynpose_" + "_".join(l.split("/")[1:]) for l in M_.v6_lines()]
        sc = lambda n: float(json.load(open(f"{M_.C6}/dynpose/{n[len('dynpose_'):].rsplit('_', 1)[0]}/da3/avg_scale_context_first_cam/{n.rsplit('_', 1)[1]}.json")))
        def ev(x, s_):
            M_.a.arm, M_.a.seed = x, s_; return M_.ev(x, s_)
        return ns, ev, M_.OURS42, sc
    X = XS()
    def ev(x, s_):
        X.a.arm, X.a.seed = x, s_; return X.ev(x, s_)
    return names(), ev, X.REF(), X.scale_of


def st_divx():
    """(set, arm, seed) 하나의 μ 잠재 추출 → <W>/divmu/<arm>_s<s>/preds.npy. 예측이 다 생길 때까지 10 분마다 (최대 24 h) 기다린다."""
    E = evsrc(); ns, ev, ref, _ = div_ctx(); q = W("divmu", f"{a.arm}_s{a.seed}")
    if os.path.isfile(f"{q}/preds.npy"): log(f"divx {a.arm} s{a.seed} 있음"); return
    for it in range(144):
        d = ev(a.arm, a.seed); E._cache.clear()
        have = [n for n in ns if os.path.isfile(E.path(d, n, "pred"))]
        if len(have) >= len(ns) - 2: break
        log(f"divx 대기 ({it}) {a.arm} s{a.seed}: 예측 {len(have)}/{len(ns)}"); time.sleep(600)
    else:
        raise SystemExit(4)
    sm = {"pred": {n: os.path.realpath(E.path(d, n, "pred")) for n in have}}
    for kk in ("ref", "caption"):
        sm[kk] = {n: os.path.realpath(E.path(ref, n, kk)) for n in have}
    os.makedirs(q, exist_ok=True); E.write_paths(q, have, sm, valid=have)
    rc = subprocess.call([PL, "scripts/eval/clatr_score_dir.py", f"divmu_{a.set}_{a.arm}_s{a.seed}={q}", "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force",
                          "--out_json", f"{q}.json"], cwd=LC, env={**os.environ, "PYTHONPATH": ".:main", "CLATR_EXTRA": "+model.sample_mean=true", "CUDA_VISIBLE_DEVICES": a.gpu},
                         stdout=open(f"{q}.log", "w"), stderr=subprocess.STDOUT)
    log(f"divx {a.arm} s{a.seed} n={len(have)} rc={rc}"); raise SystemExit(rc)


def st_divagg():
    sys.path.insert(0, f"{PIPE}/ms5"); import divmetrics as DM
    E = evsrc(); ns, ev, ref, sc = div_ctx(); res = {}
    for x in DIV_ARMS[a.set]:
        Em, Ps, Rs, miss = {}, {}, {}, []
        for s_ in SEEDS:
            f = W("divmu", f"{x}_s{s_}", "preds.npy")
            if not os.path.isfile(f): miss.append(s_); continue
            d = np.load(f, allow_pickle=True).item(); lat = d["m_pred_latents"]; lat = lat.numpy() if hasattr(lat, "numpy") else np.asarray(lat)
            Em[s_] = dict(zip([os.path.basename(p).split("_transforms_pred")[0] for p in d["pred_filenames"]], lat)); Ps[s_], Rs[s_] = {}, {}
            dd = ev(x, s_)
            for n in ns:
                p = E.path(dd, n, "pred")
                if os.path.isfile(p):
                    X_ = np.array([fr["transform_matrix"] for fr in json.load(open(p))["frames"]], np.float64); A_ = np.linalg.inv(X_[0])[None] @ X_
                    Ps[s_][n], Rs[s_][n] = A_[:, :3, 3], A_[:, :3, :3]
        if miss: res[x] = dict(missing_seeds=miss); continue
        er = [DM.seg_emb([Em[s_][n] for s_ in SEEDS]) for n in ns if all(n in Em[s_] for s_ in SEEDS)]
        tr = [DM.seg_traj([Ps[s_][n] for s_ in SEEDS], [Rs[s_][n] for s_ in SEEDS], sc(n)) for n in ns if all(n in Ps[s_] for s_ in SEEDS)]
        res[x] = DM.aggregate(er, tr); log(f"divmu {x} {res[x]}")
    os.makedirs(RES, exist_ok=True); json.dump(dict(res=res, emb="mu (+model.sample_mean=true)", seeds=SEEDS, n=len(ns)), open(f"{RES}/{a.set}_diversity_mu.json", "w"), indent=1)


# ---------------------------------------------------------------- [11-21] jerk (카메라 떨림, source 카메라와 비교)
SRC_DIR = {"v6": f"{R}/tmp/camsteer/srccam_full/eval", "tru": f"{R}/tmp/trugs/src/eval", "rcx2": f"{R}/tmp/r1002/eval/SrcCam_rcx2_r1002",
           "csx2": f"{R}/tmp/r1002/eval/SrcCam_csx2_r1002", "cxk": f"{R}/tmp/r1002/eval/SrcCam_cxk_r1002", "csx": f"{R}/tmp/r1002/eval/SrcCam_csx_r1002",
           "rcx": f"{R}/tmp/r1002/eval/SrcCam_rcx_r1002", "rc": f"{R}/tmp/r1002/eval/SrcCam_rc_r1002_segswap", "cs": f"{R}/tmp/r1002/eval/SrcCam_cs_r1002"}
JERK_ARMS = ["gt"]   # [11-21 사용자 "GT 카메라 말고는 jerk 도 재지마"] 데이터셋 (v6·TRUMANS) GT 카메라 품질만 — 생성 arm 은 --jerk_arms 로만
GT_DIR = {"v6": f"{R}/tmp/ms5/gt/sref/eval", "tru": f"{R}/tmp/trugs/gt/eval"}


def post_dirs(x, s):
    """SOTA 표 (post) 와 같은 최종 카메라의 출처: [(폴더, 이름 집합 또는 None=전부)] 앞에서부터. steer arm = C25x4 act 세그 → pre, J3 = J3 예측 → Ours pre."""
    _, ev, _, _ = div_ctx()
    if x == "gt":
        return [(GT_DIR[a.set], None)]
    if x == "j3":
        jd = (f"{R}/tmp/gj3/eval/gj3_J3_v6" if s == 42 else f"{R}/tmp/gj3/eval/gj3_J3_v6_ms{s}") if a.set == "v6" else W("view", f"j3_s{s}")
        return [(jd, None), (ev("ours", s), None)]
    sd = f"{R}/tmp/camsteer/ms5/v6/s{s}/{x}__C25x4" if a.set == "v6" else f"{steer_full_s(s)}/{x}__C25x4"
    act = set(J(f"{sd}/steer_meta.json", {}).get("act_names", []))
    return [(sd, act), (ev(x, s), None)]


def st_jerk():
    """[11-21 사용자 "ESDF, SiF, jerk 정도만 · jerk 는 source camera 랑 비교"] 세트·seed 별 arm 최종 카메라 (post) 와 source 카메라의 위치·회전 jerk → <RES>/<set>_jerk.csv.
    세그 = 세트 목록 중 source 카메라가 있는 것. arm 값 = seed 별 세그 평균 → seed 간 mean ± std. 열 = jerk_pos (×10³ S/frame³) · jerk_rot (deg/frame³) · source 대비 배율."""
    sys.path.insert(0, f"{R}/camera_generation/dataset/eval"); import traj_jerk as TJ
    E = evsrc(); ns, _, _, sc = div_ctx(); sd = SRC_DIR[a.set]
    def one(d_list, n):
        for d, only in d_list:
            if only is not None and n not in only:
                continue
            p = E.path(d, n, "pred")
            if p and os.path.isfile(p):
                return TJ.seg_jerk(TJ.load(p), sc(n))
        return None
    src = {n: one([(sd, None)], n) for n in ns}; src = {n: v for n, v in src.items() if v}
    rows = []
    def agg(vals):
        return {k: float(np.mean([v[k] for v in vals])) for k in ("pos", "rot")}
    S0 = agg(list(src.values()))
    rows.append(dict(model=LABEL.get("srccam", "Source camera"), n=len(src), jerk_pos=f"{1e3 * S0['pos']:.3f}", jerk_rot=f"{S0['rot']:.3f}", pos_x_src="1.00", rot_x_src="1.00"))
    for x in (a.jerk_arms.split(",") if a.jerk_arms else JERK_ARMS):
        per = []
        for s in ([42] if x == "gt" else SEEDS):
            dl = post_dirs(x, s); v = [one(dl, n) for n in src]; v = [u for u in v if u]
            if len(v) < 0.9 * len(src):
                log(f"jerk {x} s{s} 세그 부족 {len(v)}/{len(src)} → 건너뜀"); continue
            per.append((s, len(v), agg(v)))
        if not per:
            continue
        P = np.array([q[2]["pos"] for q in per]); Q = np.array([q[2]["rot"] for q in per])
        pm = lambda A, f: f"{f * A.mean():.3f} ± {f * A.std():.3f}" if len(A) > 1 else f"{f * A.mean():.3f}"
        rows.append(dict(model=LABEL.get(x, x), n=per[0][1], seeds=",".join(str(q[0]) for q in per), jerk_pos=pm(P, 1e3), jerk_rot=pm(Q, 1.0),
                         pos_x_src=f"{P.mean() / S0['pos']:.2f}", rot_x_src=f"{Q.mean() / S0['rot']:.2f}"))
        log(f"jerk {x} {rows[-1]}")
    os.makedirs(RES, exist_ok=True); of = f"{RES}/{a.set}_jerk.csv"
    with open(of, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "n", "seeds", "jerk_pos", "jerk_rot", "pos_x_src", "rot_x_src"]); w.writeheader(); w.writerows(rows)
    log(f"jerk → {of}")


def st_enqueue_div():
    me = f"{PL} -u {PIPE}/mspost/run.py --set {a.set}"; have = _qids(); jobs = []; ids = []
    for x in DIV_ARMS[a.set]:
        for s_ in SEEDS:
            i = f"mspost_divmu_{a.set}_{x}_s{s_}"; ids.append(i)
            jobs.append(dict(id=i, cmd=f"cd {R} && {me} --stage divx --arm {x} --seed {s_} --gpu {{GPU}}", mem_gb=10, gpus="0123", prio=60, train=False, cwd=R,
                             desc=f"mspost μ 잠재 diversity 추출 {a.set} {x} s{s_}"))
    jobs.append(dict(id=f"mspost_divmu_{a.set}_agg", cmd=f"cd {R} && {waitcmd(ids, hours=48)}{me} --stage divagg", mem_gb=0, gpus="0123", prio=9, train=False, cwd=R,
                     desc=f"mspost μ diversity 집계 {a.set}"))
    new = [j for j in jobs if j["id"] not in have]
    with open(f"{Q}/queue.jsonl", "a") as fh:
        for j in new:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    log(f"enqueue_div {len(new)} job")


def st_cpusteer():
    """[11-14] steer (CPU) 를 배정기 밖에서 바로: 배정기는 GPU 여유 메모리가 0 이하면 mem 0 job 도 못 올린다 (CPU job 이 GPU 자리를 기다림).
    seed 마다 shard NSHARD 개 병렬 → fullfin. 큐의 같은 id 에 started/ 를 먼저 써서 배정기가 두 번 안 돌리고, 끝나면 done/<id> = rc (의존 job 이 이어서 돈다)."""
    import threading
    def mark(i, kind, val=""):
        open(f"{Q}/{kind}/{i}", "w").write(val)
    def run_seed(s_):
        sid = [f"mspost_{a.set}_s{s_}_steer{i}" for i in range(NSHARD)]; fin = f"mspost_{a.set}_s{s_}_steerfin"
        for i in sid + [fin]:
            mark(i, "started")
        rcs = [0] * NSHARD
        for grp in ("et_rel,et_ss300,gd_rel,gdv54", ",".join(x for x in ("pm3", "vlmfit") if x in BASE_ARMS)):   # pm3·vlmfit 는 새 세그 예측 (seed 별 VLM 고르기) 이 늦어서 따로 (view 가 찰 때까지 기다림)
            ps = [subprocess.Popen([PL, "-u", __file__, "--set", a.set, "--stage", "steer", "--seed", str(s_), "--cstage", "full", "--shard", str(i), "--nshard", str(NSHARD),
                                    "--farms", grp], cwd=R, env={**os.environ, "OMP_NUM_THREADS": "4"}, stdout=open(W(f"cpusteer_s{s_}_{i}_{grp[:6]}.out"), "w"),
                                   stderr=subprocess.STDOUT) for i in range(NSHARD)]
            rcs = [max(r0, p.wait()) for r0, p in zip(rcs, ps)]
        for i, rc in zip(sid, rcs):
            mark(i, "done", str(rc))
        rc = subprocess.call([PL, "-u", __file__, "--set", a.set, "--stage", "steer", "--seed", str(s_), "--cstage", "fullfin", "--shard", "0", "--nshard", "1"], cwd=R,
                             stdout=open(W(f"cpusteer_s{s_}_fin.out"), "w"), stderr=subprocess.STDOUT) if not any(rcs) else 4
        mark(fin, "done", str(rc)); log(f"cpusteer s{s_} shards {rcs} fin {rc}")
    th = [threading.Thread(target=run_seed, args=(s_,)) for s_ in (a.seeds_list or SEEDS)]
    [t.start() for t in th]; [t.join() for t in th]


def st_enqueue_v6():
    me = f"{PL} -u {PIPE}/mspost/run.py --set v6"; have = _qids(); jobs = []
    for s_ in SEEDS:
        jobs.append(dict(id=f"mspost_v6_s{s_}_post", cmd=f"cd {R} && {me} --stage post --seed {s_} --gpu {{GPU}} --gpus {{GPU}}", mem_gb=16, gpus="0123", prio=4, train=False, cwd=R,
                         desc=f"mspost v6 s{s_}: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림)"))
    jobs.append(dict(id="mspost_v6_table", cmd=f"cd {R} && {waitcmd([f'mspost_v6_s{s_}_post' for s_ in SEEDS], hours=60)}{me} --stage table", mem_gb=0, gpus="0123", prio=4,
                     train=False, cwd=R, desc="mspost v6 표 (mean ± std)"))
    new = [j for j in jobs if j["id"] not in have]
    with open(f"{Q}/queue.jsonl", "a") as fh:
        for j in new:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    log(f"enqueue_v6 {[j['id'] for j in new]}")


# ---------------------------------------------------------------- TRUMANS 6k (ms5 xset tru): steer = camsteer --set tru --ms5_seed s · J3 = gj3 infer --data tru --seed s (6k ∩ shard 목록)
TRU_ARMS = os.environ.get("LCV_TRU_ARMS", "et_rel,et_ss300,gd_rel,gdv54,pm3").split(","); TRU_NSH = 6   # [11-15] env 로 arm 목록 (사용자 "VLM+MathPreset 은 안 돌려도 됨" → et_rel,et_ss300,gd_rel,gdv54,vlmfit), 기본 = 예전 그대로


def st_trusteer():
    """seed 하나 · shard 하나 (CPU): arm 전부의 seed 생성이 6k 의 98% 이상 찰 때까지 10 분마다 (최대 48 h) 기다린 뒤 camsteer --ms5_seed."""
    X = XS(); E = evsrc(); ns = names()
    for it in range(288):
        cnt = {}
        for x in TRU_ARMS:
            X.a.arm, X.a.seed = x, a.seed; d = X.ev(x, a.seed); E._cache.clear()
            cnt[x] = sum(1 for n in ns if os.path.isfile(E.path(d, n, "pred")))
        if all(v >= 0.98 * len(ns) for v in cnt.values()): break
        log(f"trusteer 대기 ({it}) s{a.seed}: {cnt}/{len(ns)}"); time.sleep(600)
    else:
        raise SystemExit(4)
    os.makedirs(W(f"s{a.seed}"), exist_ok=True)   # [11-15] s0 steer 6 shard 가 로그 폴더 없음으로 FileNotFoundError
    rc = subprocess.call([PL, "-u", f"{PIPE}/camsteer/run.py", "--set", "tru", "--ms5_seed", str(a.seed), "--eta", "0.5764", "--farms", ",".join(TRU_ARMS), "--stage", a.cstage,
                          "--shard", str(a.shard), "--nshard", str(a.nshard), "--gpu", "0"], cwd=f"{R}/tmp/camsteer",
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", "LCV_NOLINK": os.environ.get("LCV_NOLINK", "1")},   # [11-15] 기본 매니페스트 (symlink 금지 — 3 seed × arm × 10,914 링크면 inode 한도)
                         stdout=open(W(f"s{a.seed}", f"trusteer_{a.cstage}_{a.shard}.log"), "w"), stderr=subprocess.STDOUT)
    log(f"trusteer {a.cstage} s{a.seed} shard {a.shard} rc={rc}"); raise SystemExit(rc)


def st_enqueue_tru():
    sys.path.insert(0, f"{R}/camera_generation/dataset/cinesync"); import source as _CS   # [11-14 사용자 "TRUMANS 6K 말고 전체"] 기본 = CineSync trumans_trackh01 10,914
    sub = set(open(_CS.seg_file("trumans_trackh01") if _CS.use() else f"{R}/tmp/ms5/tru_subset6k.txt").read().split()); me = f"{PL} -u {PIPE}/mspost/run.py --set tru"; have = _qids(); jobs = []
    os.makedirs(W("sl"), exist_ok=True)
    for s_ in SEEDS:
        sid = [f"mspost_tru_s{s_}_steer{i}" for i in range(TRU_NSH)]
        for i in range(TRU_NSH):
            jobs.append(dict(id=sid[i], cmd=f"cd {R} && {me} --stage trusteer --seed {s_} --cstage full --shard {i} --nshard {TRU_NSH}", mem_gb=0, gpus="0123", prio=5, train=False,
                             cwd=R, desc=f"mspost TRUMANS s{s_} C25x4 steer shard {i}/{TRU_NSH} (CPU, 생성 대기 포함)"))
        jobs.append(dict(id=f"mspost_tru_s{s_}_steerfin", cmd=f"cd {R} && {waitcmd(sid, hours=60)}{me} --stage trusteer --seed {s_} --cstage fullfin --shard 0 --nshard 1", mem_gb=0,
                         gpus="0123", prio=5, train=False, cwd=R, desc=f"mspost TRUMANS s{s_} steer fullfin"))
        if s_ == 42:
            continue   # J3 seed 42 = 기존 gj3_J3_tru (10,914 ⊇ 6k)
        inf = []
        for part in ("oc", "free"):
            for i in range(TRU_NSH):
                src = f"{R}/tmp/gj3/sl/tru_{part}_s{i}.txt"; sl = W("sl", f"tru_{part}_s{i}.txt")
                open(sl, "w").write("\n".join(l for l in open(src).read().split() if l in sub) + "\n")
                j = f"mspost_tru_s{s_}_j3_{part}{i}"; inf.append(j)
                jobs.append(dict(id=j, cmd=f"cd {R} && {waitcmd([f'ms5tru_ours_s{s_}_infer_score'], hours=48)}{PV} -u {PIPE}/gj3/run.py --stage infer --data tru --part {part} --shard {i} "
                                           f"--seed {s_} --seglist {sl} --out {R}/tmp/gj3/C/ms{s_}/tru_{part}_s{i} --gpu {{GPU}} --batch 16", mem_gb=28, gpus="0123", prio=5,
                                 train=False, cwd=R, desc=f"mspost TRUMANS Ours + J3 s{s_} {part} shard {i}"))
        jobs.append(dict(id=f"mspost_tru_s{s_}_j3comb", cmd=f"cd {R} && {waitcmd(inf, hours=60)}{PV} -u {PIPE}/gj3/run.py --stage combine --data tru --seed {s_} --allow_missing 99999",
                         mem_gb=0, gpus="0123", prio=5, train=False, cwd=R, desc=f"mspost TRUMANS J3 s{s_} 합치기 → tmp/gj3/eval/gj3_J3_tru_ms{s_}"))
    new = [j for j in jobs if j["id"] not in have]
    with open(f"{Q}/queue.jsonl", "a") as fh:
        for j in new:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    log(f"enqueue_tru {len(new)} job")


def st_enqueue_truscore():
    """[11-15] 이 코드가 답하는 질문: TRUMANS multi-seed 의 steer (C25x4) · Ours + J3 결과를 seed 별로 채점하면? — single-seed camsteer_tru_* 채점 (r878 score+box_sif · mesh SiF ·
    trurescore+tagclatr · fullinv · trutable) 과 같은 명령을 seed 폴더 (tmp/camsteer/ms5/tru/s<s>) · 라벨 tru_<arm>_c25x4_ms<s> 로. 표 = results/20261115_multiseed_tru/steer_s<s>."""
    me_cs = f"cd {R}/tmp/camsteer && {PL} -u {PIPE}/camsteer/run.py --set tru";   # [11-15] tmp/camsteer/run.py 는 예전 사본 (--ms5_seed 없음) OURS_T = f"{R}/camera_generation/latentcam/eval_my/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc__last__seed42__truall_vlm"
    ENTS = f"{R}/tmp/etss300/tru/ents_oc_th01.txt"; DSD = f"{R}/camera_generation/dataset"; have = _qids(); jobs = []
    C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"
    TX = ["--tru", "1", "--cloud_source", "memory", "--graph_root", f"{DSD}/out_trumans", "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite", "--ref_eval_dir", OURS_T]
    arms4 = ["et_rel", "et_ss300", "gd_rel", "gdv54"]
    for s_ in SEEDS:
        F = f"{R}/tmp/camsteer/ms5/tru/s{s_}"; J3D = f"{R}/tmp/gj3/eval/gj3_J3_tru" + ("" if s_ == 42 else f"_ms{s_}")
        dep = {x: [f"mspost_tru_s{s_}_steerfin"] for x in arms4}; dep["vlmfit"] = [f"mspost_tru_s{s_}_vsteerfin"]; dep["j3"] = [] if s_ == 42 else [f"mspost_tru_s{s_}_j3comb"]
        tabdep, tabdep_fast = [], []
        for x in arms4 + ["vlmfit", "j3"]:
            C = J3D if x == "j3" else f"{F}/{x}__C25x4"; lab = f"tru_{x}_c25x4_ms{s_}"; ids = [f"mstru_s{s_}_{k}_{x}" for k in ("score", "mesh", "clatr")]
            jobs.append(dict(id=ids[0], cmd=f"cd {R} && export LCV_NOLINK=1 && {waitcmd(dep[x], hours=72)}{PV} -u tmp/r878/run.py score --tag camsteer_tru_{x}_ms{s_} --arms {lab}@vlm={C} "
                             f"--score_work {F}/score_{x} --res {F}/res_{x} --stages split,traj,scene,table --ckpts v6vlm --sif 0 --mesh 1 --clatr_full 0 --coll esdf --gpu {{GPU}} --scene_workers 8 "
                             f"&& printf '{lab}={C}\\n' > {F}/arms_box_{x}.txt && cd {DSD} && {PV} -u eval/box_sif.py --arms_file {F}/arms_box_{x}.txt --entries {ENTS} --out {F}/boxsif_{x} --workers 16",
                             mem_gb=12, gpus="0123", prio=6, train=False, cwd=R, desc=f"TRUMANS ms s{s_} {x} 충돌·traj (r878) · box SiF"))
            jobs.append(dict(id=ids[1], cmd=f"cd {DSD} && export LCV_NOLINK=1 && {waitcmd(dep[x], hours=72)}OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES={{GPU}} {PV} -u eval/scene_score.py --arm {lab}@vlm={C} "
                             f"--out {F}/meshsif_{x} --mesh_meta_recon 1 --graph_root {DSD}/out_trumans --eval_data /data1/cympyc1785/data/TRUMANS-Lite --corpus {C6} --prompts_name prompts_vlmfin.json "
                             f"--ref_eval_dir {OURS_T} --coll '' --sif mesh --entries {ENTS} --workers 8", mem_gb=8, gpus="0123", prio=7, train=False, cwd=R, desc=f"TRUMANS ms s{s_} {x} mesh SiF"))
            jobs.append(dict(id=ids[2], cmd=f"cd {R} && export LCV_NOLINK=1 LCV_J3_DIR={J3D} && {waitcmd(dep[x], hours=72)}{me_cs} --ms5_seed {s_} --farms {x} --stage trurescore --gpu {{GPU}} "
                             f"&& cd {R}/tmp/r931 && {PL} tagclatr.py --arms camsteer_{lab}={C} --texts tag --gpu {{GPU}} --tag_dir {R}/tmp/r990/tagtext_tru",
                             mem_gb=12, gpus="0123", prio=6, train=False, cwd=R, desc=f"TRUMANS ms s{s_} {x} CLaTr·FD·F1 (ptworld) · CLaTr-Tag"))
            tabdep += ids; tabdep_fast += [ids[0], ids[2]] if x != "vlmfit" else []
        for tag, xs, dd in (("", ",".join(arms4), [f"mspost_tru_s{s_}_steerfin"]), ("v", "vlmfit", [f"mspost_tru_s{s_}_vsteerfin"])):
            for i in range(3):
                j = f"mstru_s{s_}_inv{tag}{i}"; tabdep.append(j)
                jobs.append(dict(id=j, cmd=f"cd {R} && export LCV_NOLINK=1 LCV_INV_TAG={tag} && {waitcmd(dd, hours=72)}{me_cs} --ms5_seed {s_} --farms {xs} --stage fullinv --shard {i} --nshard 3 --gpu {{GPU}}",
                                 mem_gb=20, gpus="0123", prio=40, train=False, cwd=R, desc=f"TRUMANS ms s{s_} steer 후 SiF visible ({xs}) 조각 {i}/3"))
        for i in range(3):
            j = f"mstru_s{s_}_invj3_{i}"; tabdep.append(j); ef = f"{F}/inv_j3/ents_{i}.txt"
            jobs.append(dict(id=j, cmd=f"cd {DSD} && export LCV_NOLINK=1 && {waitcmd(dep['j3'], hours=72)}mkdir -p {F}/inv_j3 && sed -n '{i + 1}~3p' {ENTS} > {ef} && OMP_NUM_THREADS=4 {PV} -u eval/subject_inview.py "
                             f"--arm tru_j3_c25x4_ms{s_}={J3D} {' '.join(TX)} --entries {ef} --out {F}/inv_j3/c{i} --gpu {{GPU}} --workers 2 --threads 4",
                             mem_gb=20, gpus="0123", prio=40, train=False, cwd=R, desc=f"TRUMANS ms s{s_} Ours + J3 SiF visible 조각 {i}/3"))
        farms = ",".join(arms4 + ["vlmfit", "j3"])
        jobs.append(dict(id=f"mstru_s{s_}_table_fast", cmd=f"cd {R} && export LCV_NOLINK=1 && {waitcmd(tabdep_fast, hours=72)}{me_cs} --ms5_seed {s_} --farms {farms} --stage trutable",
                         mem_gb=0, gpus="0123", prio=6, train=False, cwd=R, desc=f"TRUMANS ms s{s_} 표 (SiF 제외 먼저)"))
        jobs.append(dict(id=f"mstru_s{s_}_table", cmd=f"cd {R} && export LCV_NOLINK=1 && {waitcmd(tabdep, hours=96)}{me_cs} --ms5_seed {s_} --farms {farms} --stage trutable",
                         mem_gb=0, gpus="0123", prio=6, train=False, cwd=R, desc=f"TRUMANS ms s{s_} 표 (전부)"))
    new = [j for j in jobs if j["id"] not in have]
    if getattr(a, "dry", False):
        for j in new[:4]:
            print(j["id"], j["cmd"][-300:])
        log(f"enqueue_truscore (dry) {len(new)}"); return
    with open(f"{Q}/queue.jsonl", "a") as fh:
        for j in new:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    log(f"enqueue_truscore {len(new)} job")


def st_truagg():
    """[11-15] 이 코드가 답하는 질문: TRUMANS multi-seed steer 후 지표의 seed 평균 ± 표준편차는? — results/20261115_multiseed_tru/steer_s<s>/table.csv (camsteer trutable, seed 별) 를
    행 이름별로 모아 숫자 열마다 mean ± std (np.std, v6 _table 과 같은 식). 출력 table_mean_std.csv · VLM+MathPreset 행은 사용자 11-15 지시로 뺀다."""
    base = f"{R}/results/20261115_multiseed_tru"; per = {}
    for s_ in SEEDS:
        f = f"{base}/steer_s{s_}/table.csv"
        if not os.path.isfile(f):
            log(f"truagg: {f} 없음"); continue
        rows = list(csv.reader(open(f))); H = rows[0]
        for r in rows[1:]:
            per.setdefault(r[0], {})[s_] = dict(zip(H, r))
    out = [["model", "seeds"] + H[1:]]
    for nm, d in per.items():
        if "MathPreset" in nm:
            continue
        line = [nm, ",".join(map(str, d))]
        for h in H[1:]:
            xs = []
            for v in d.values():
                try:
                    xs.append(float(v[h]))
                except (ValueError, KeyError):
                    pass
            line.append("-" if not xs else (str(int(xs[0])) if h == "n" else f"{np.mean(xs):.4f} ± {np.std(xs):.4f}" + ("" if len(xs) == len(SEEDS) else f" ({len(xs)} seed)")))   # 빠진 seed 는 표시
        out.append(line)
    of = f"{base}/table_mean_std.csv"
    with open(of, "w", newline="") as fh:
        csv.writer(fh).writerows(out)
    log(f"truagg → {of}"); print(open(of).read())


def st_divpos():
    """[11-14 사용자] 주 diversity = 카메라 공간 (첫 카메라 정렬) APD·Var — divmetrics.seg_traj (apd_pos_S · apd_rot_deg · var_pos_S2 · var_rot_deg2), 생성 (steer 전) 카메라, CPU.
    CLaTr 임베딩 APD·Var 는 부록 (μ 잠재판, divagg) — 여기서 기다리지 않는다."""
    sys.path.insert(0, f"{PIPE}/ms5"); import divmetrics as DM
    E = evsrc(); ns, ev, ref, sc = div_ctx(); res = {}
    for x in DIV_ARMS[a.set]:
        Ps, Rs = {}, {}
        for s_ in SEEDS:
            dd = ev(x, s_); Ps[s_], Rs[s_] = {}, {}
            for n in ns:
                p = E.path(dd, n, "pred")
                if os.path.isfile(p):
                    X_ = np.array([fr["transform_matrix"] for fr in json.load(open(p))["frames"]], np.float64); A_ = np.linalg.inv(X_[0])[None] @ X_
                    Ps[s_][n], Rs[s_][n] = A_[:, :3, 3], A_[:, :3, :3]
        both = [n for n in ns if all(n in Ps[s_] for s_ in SEEDS)]
        tr = [DM.seg_traj([Ps[s_][n] for s_ in SEEDS], [Rs[s_][n] for s_ in SEEDS], sc(n)) for n in both]
        res[x] = dict(DM.aggregate([], tr), n_by_seed={str(s_): len(Ps[s_]) for s_ in SEEDS}); log(f"divpos {x} {res[x]}")
    os.makedirs(RES, exist_ok=True); json.dump(dict(res=res, seeds=SEEDS, n=len(ns), space="camera (첫 카메라 정렬), 생성 카메라 (steer 전)"), open(f"{RES}/{a.set}_diversity_pos.json", "w"), indent=1)
    H = ["arm", "n", "APD pos/S", "APD rot (deg)", "Var pos/S²", "Var rot (deg²)"]
    with open(f"{RES}/{a.set}_diversity_pos.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(H)
        for x, v in res.items():
            f_ = lambda k, p: "-" if v.get(k) is None else f"{v[k]:.{p}f}"
            w.writerow([x, v.get("n_pos"), f_("apd_pos_S", 4), f_("apd_rot_deg", 2), f_("var_pos_S2", 5), f_("var_rot_deg2", 2)])
    log(f"divpos → {RES}/{a.set}_diversity_pos.csv"); print(open(f"{RES}/{a.set}_diversity_pos.csv").read())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True, choices=["rc", "cs", "v6", "tru", "csx", "rcx", "csx2", "rcx2", "cxk"]); ap.add_argument("--add_set", default=""); ap.add_argument("--merge_base", default=""); ap.add_argument("--merge_tag", default="x1050"); ap.add_argument("--stage", required=True); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", default="1"); ap.add_argument("--gpus", default=""); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--cstage", default="full"); ap.add_argument("--arm", default="ours"); ap.add_argument("--seeds", default=""); ap.add_argument("--farms", default=""); ap.add_argument("--dry", action="store_true"); ap.add_argument("--jerk_arms", default="")
    a = ap.parse_args(); a.seeds_list = [int(x) for x in a.seeds.split(",") if x]
    if a.set in ("csx", "rcx", "csx2", "rcx2", "cxk"):   # [R1030] 확장분 세트는 VLM+MathPreset 없음 (11-15 사용자)
        BASE_ARMS = [x for x in BASE_ARMS if x != "pm3"]
    for st in a.stage.split(","):
        globals()[f"st_{st}"]()
