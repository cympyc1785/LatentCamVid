"""(R1000) 이 코드가 답하는 질문: v6 test main (T+S+G, R969 와 같은 RUN·last.pth·seed 42·noise-per-entry) 의 ESDF 충돌 212 세그에서
free-moving 세그엔 회전 속도 reg (λ_rotvel 1000), object-centric 세그엔 framing (λ_f 0.1 · frame_box 0.8 · track_root) 을 거는 분리 guidance 가
기존 E1_10x · E1R_f 보다 나은가, 그리고 normalized (mpgd norm iters 1, N1) 에 reg 를 붙이면 FD 악화가 줄어드나? (free / oc 분할 행 포함)
사용자 11-12 "일단 진행해 줘 봐". camera_generation/pipelines/r969/run969.py 는 import 만 (ARMS · RUN · CK · link_dir · ent · BASE) — 고치지 않는다.

guidance 는 one-step 만 (energy prox iters 1 · mpgd norm iters 1). norm + reg 는 collision_guidance.make_guide(norm_reg=True) (R1000 에서 추가한 분기).
arm 하나 = 212 세그를 free (51) · oc (161) 두 seglist 로 나눠 각 cfg 로 생성 (C/<arm>__free · C/<arm>__oc) → C/<arm>/seed42 로 합침.
noise-per-entry 라 x_T 는 entry 이름에만 달렸다 (나눠 돌려도 같은 x_T).
stages (쉼표): seglists · infer (--jobs arm 목록, claim 으로 worker 간 중복 방지) · combine · nanfix · merge · score · boxsif · splitdirs · splitclatr · table
  stage 0 (GPU 생성 없이) = seglists,splitdirs,splitclatr,table --arms_tbl base,E1_10x,E1R_f,E1R_r,N1_1x
[R1003] 환경변수 R_EXP=r1003 이면 작업 폴더 tmp/r1003, arm = normalized one-step joint J (norm_reg=joint_acc: 충돌 + λ_f·F (oc 만) + λ_vacc 위치 가속 + λ_wacc 회전 가속,
  절대 가속도, 한 걸음). λ 는 calib 단계 (λ 0 으로 40 세그, 항별 단위 기울기 노름) → lams.json (‖λ∇reg‖/‖∇충돌‖ 중앙값 ≈ 0.1·0.3·1). seglist 는 tmp/r1000 것 재사용.
  비교 arm 은 R1000 (tmp/r1000) · R969 (tmp/r969) 산출물을 그대로 읽는다. 기본 (R_EXP 없음) = R1000 그대로."""
import argparse, csv, json, os, subprocess, sys, time
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; EXP = os.environ.get("R_EXP", "r1000"); W = f"{R}/tmp/{EXP}"; W10 = f"{R}/tmp/r1000"; W103 = f"{R}/tmp/r1003"; W9 = f"{R}/tmp/r969"; R3 = f"{R}/tmp/r893"
sys.path.insert(0, f"{R}/camera_generation/pipelines/r969"); import run969 as R969   # [11-14] 승격본 (W9 = tmp/r969 는 데이터 폴더)   # noqa: E402
PL, PV, DS, RUN, CK = R969.PL, R969.PV, R969.DS, R969.RUN, R969.CK
BASE = R969.BASE; COLL_EN = R969.COLL_EN; COLL_SL = R969.COLL_SL; SEGS = R969.SEGS
ent, link_dir = R969.ent, R969.link_dir
S0, COMMON, FR = R969.S0, R969.COMMON, R969.FR
EN_OC_V6 = f"{W9}/entries_oc_v6.txt"   # R969 boxsif 단계가 tmp/r878/entries_oc.txt ∩ v6 test 로 만든 것
GPU_OK = "0123"

E57 = {**S0, "w": 0.57}
NRM = lambda w: {**COMMON, "mode": "mpgd", "opt": "norm", "iters": 1, "w": w, "k": 25, "norm_reg": 1}
OC = {"lam_f": 0.1, **FR}; FREE = {"lam_rotvel": 1000}
SPLIT = {   # arm → (oc cfg, free cfg)
    "E1R_split": ({**E57, **OC}, {**E57, **FREE}),
    "E1R_split_v01": ({**E57, **OC, "lam_vel": 0.1}, {**E57, **FREE, "lam_vel": 0.1}),
    "E1R_split_v003": ({**E57, **OC, "lam_vel": 0.03}, {**E57, **FREE, "lam_vel": 0.03}),
    "N1R_split_1x": ({**NRM(0.8089), **OC}, {**NRM(0.8089), **FREE}),
    "N1R_split_3x": ({**NRM(2.4267), **OC}, {**NRM(2.4267), **FREE}),
    "N1R_split_v_1x": ({**NRM(0.8089), **OC, "lam_vel": 0.1}, {**NRM(0.8089), **FREE, "lam_vel": 0.1}),
    "N1R_split_v1_1x": ({**NRM(0.8089), **OC, "lam_vel": 1}, {**NRM(0.8089), **FREE, "lam_vel": 1}),
}
R1000_ARMS = list(SPLIT)
if EXP == "r1003":   # [R1003] joint_acc arm (λ 는 calib 결과 lams.json)
    JA = lambda w: {**COMMON, "mode": "mpgd", "opt": "norm", "iters": 1, "w": w, "k": 25, "norm_reg": "joint_acc"}
    LAMS = json.load(open(f"{W}/lams.json"))["arms"] if os.path.isfile(f"{W}/lams.json") else {}
    SPLIT = {}
    for _t, _l in LAMS.items():   # _l = {w, lam_wacc, lam_vacc}
        _c = {**JA(_l["w"]), "lam_wacc": _l["lam_wacc"], "lam_vacc": _l["lam_vacc"]}
        SPLIT[_t] = ({**_c, **OC}, dict(_c))
if EXP == "r1003b":   # [R1003b] joint_acc 세 reg 모두 (framing oc 0.1 · λ_wacc · λ_vacc) — 사용자 11-13 "3 개의 reg 를 다 쓰고 싶은 거야"
    JA = lambda w: {**COMMON, "mode": "mpgd", "opt": "norm", "iters": 1, "w": w, "k": 25, "norm_reg": "joint_acc"}
    SPLIT = {}
    for _ws, _w in (("2x", 1.6178), ("3x", 2.4267)):
        for _lw in (3.1, 9.3):
            for _lv in (1.8, 6.0):
                _c = {**JA(_w), "lam_wacc": _lw, "lam_vacc": _lv}
                SPLIT[f"J3_{_ws}_w{str(_lw).replace('.', '')}_v{str(_lv).replace('.', '')}"] = ({**_c, **OC}, dict(_c))
    _c = {**JA(2.4267), "lam_wacc": 9.3, "lam_vacc": 0.0}; SPLIT["JA_3x_wb"] = ({**_c, **OC}, dict(_c))   # R1003 JA_3x_wb 재생성 (채점 링크가 지워져 같은 흐름으로 다시)
if EXP == "r1003c":   # [11-14 ablation] 충돌 항만 — J3_3x_w31_v18 와 같은 코드 경로 (normalized one-step, joint_acc, 보폭 3x) 에서 reg 계수만 0 (λ_wacc · λ_vacc 0, oc framing 없음). 사용자 "no guidance · only collision · collision + reg"
    JA = lambda w: {**COMMON, "mode": "mpgd", "opt": "norm", "iters": 1, "w": w, "k": 25, "norm_reg": "joint_acc"}
    _c = {**JA(2.4267), "lam_wacc": 0.0, "lam_vacc": 0.0}; SPLIT = {"C_3x": (dict(_c), dict(_c))}
    # [11-14 (a)] 보폭 10x (w 8.089 = 0.8089×10) 에서 충돌 항만 vs 충돌 + J3 reg (λ_wacc 3.1 · λ_vacc 1.8 · oc framing) — reg 역할을 보이는 판
    _c10 = {**JA(8.089), "lam_wacc": 0.0, "lam_vacc": 0.0}; SPLIT["C_10x"] = (dict(_c10), dict(_c10))
    _j10 = {**JA(8.089), "lam_wacc": 3.1, "lam_vacc": 1.8}; SPLIT["J3_10x_w31_v18"] = ({**_j10, **OC}, dict(_j10))
if EXP == "r1003iso":   # [camsteer iso] J3_3x_w31_v18 와 같은 reg (λ_f .1 oc · λ_wacc 3.1 · λ_vacc 1.8), 보폭만 5·8·12·20x (1x = 0.8089) — one-step normalized 그대로 (Adam·반복 없음)
    JA = lambda w: {**COMMON, "mode": "mpgd", "opt": "norm", "iters": 1, "w": w, "k": 25, "norm_reg": "joint_acc"}
    SPLIT = {}
    for _k in (5, 8, 12, 20):
        _c = {**JA(round(0.8089 * _k, 4)), "lam_wacc": 3.1, "lam_vacc": 1.8}
        SPLIT[f"J3_{_k}x_w31_v18"] = ({**_c, **OC}, dict(_c))
SUBBASE = f"{W9}/sub/base"   # base 의 충돌 212 세그 폴더 (R969 산출 링크)
if EXP == "r1003iso":   # [camsteer iso] R969 base_full·sub/base 링크가 정리돼 없음 → 같은 실파일 (tmp/r969/base/s*/seed42) 로 이 작업 폴더에 다시 링크 (isobase 단계)
    BASE = f"{W}/base_full"; SUBBASE = f"{W}/sub_base"
if EXP == "r1003iso":   # [camsteer iso] gpuq 배정기가 11-13 사용자 허용 (tmp/gpuq/allowed) 의 4·5 도 준다
    GPU_OK = open(f"{R}/tmp/gpuq/allowed").read().strip() if os.path.isfile(f"{R}/tmp/gpuq/allowed") else GPU_OK
R1003_ARMS = list(json.load(open(f"{W103}/lams.json"))["arms"]) if os.path.isfile(f"{W103}/lams.json") else []
NEW = list(SPLIT)
OLD = ["base", "E1_10x", "E1R_f", "E1R_r", "N1_1x"]
SL = {"oc": f"{W10}/coll_oc_seglist.txt", "free": f"{W10}/coll_free_seglist.txt"}


def _pred(d, n):   # [11-14] 폴더가 evsrc 매니페스트 (LCV_NOLINK) 여도 실제 pred 파일 경로
    sys.path.insert(0, f"{R}/camera_generation/latentcam/scripts/eval"); import evsrc   # noqa: E402
    return evsrc.path(d, n, "pred")


def wsrc(arm):   # 그 arm 의 산출물이 있는 작업 폴더
    return W if arm in NEW else (W10 if arm in R1000_ARMS else (W103 if arm in R1003_ARMS else W9))


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + str(m); print(m, flush=True)
    open(f"{W}/run.out", "a").write(m + "\n")


def ocset():
    return set(open(EN_OC_V6).read().split())


def seglists(a):
    oc = ocset(); segs = [l.strip() for l in open(COLL_SL) if l.strip()]
    o = [s for s in segs if ent(s) in oc]; f = [s for s in segs if ent(s) not in oc]
    open(SL["oc"], "w").write("\n".join(o) + "\n"); open(SL["free"], "w").write("\n".join(f) + "\n")
    full = open(f"{BASE}/test_valid.txt").read().split()
    log(f"seglists coll={len(segs)} oc={len(o)} free={len(f)} | full valid={len(full)} oc={sum(n in oc for n in full)} free={sum(n not in oc for n in full)}")


def free_mb(g):
    return int(subprocess.check_output(["nvidia-smi", "-i", g, "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().strip())


def pick_gpu(gpus, need):
    while True:
        for g in sorted(gpus, key=lambda g: -free_mb(g)):
            if free_mb(g) >= need:
                return g
        time.sleep(60)


def infer(a):
    for arm in [t for t in a.jobs.split(",") if t]:
        for part, kw in zip(("oc", "free"), SPLIT[arm]):
            tag = f"{arm}__{part}"; out = f"{W}/C/{tag}"; d = f"{out}/seed42"; os.makedirs(out, exist_ok=True)
            if os.path.isfile(f"{d}/test_valid.txt"):
                continue
            try:
                fd = os.open(f"{out}/claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{a.jobs} {time.ctime()}".encode()); os.close(fd)
            except FileExistsError:
                log(f"skip {tag} (claimed: {open(f'{out}/claim').read()})"); continue
            sets = ["--ckpt", CK, "--noise-per-entry", "--set", f"test_seg_list={a.seglist_override or SL[part]}"]
            for k, v in kw.items():
                sets += ["--set", f"collision_guidance_{k}={v}"]
            rc = 1
            for att in range(4):
                g = pick_gpu(a.gpus.split(","), a.need); log(f"infer {tag} gpu{g} att{att} {kw}")
                t0 = time.time()
                rc = subprocess.call(["bash", f"{R3}/infer.sh", g, out + "/seed{seed}", "42", *sets], env={**os.environ, "RUN": RUN},
                                     stdout=open(f"{W}/logs/infer_{tag}.log", "w"), stderr=subprocess.STDOUT)
                wall = time.time() - t0
                if rc == 0 and os.path.isfile(f"{d}/test_valid.txt"):
                    break
                log(f"retry {tag} rc={rc}"); time.sleep(90)
            if not os.path.isfile(f"{d}/test_valid.txt"):
                log(f"FAIL {tag}"); continue
            json.dump({"tag": tag, "gpu": g, "wall": round(wall, 1), "end": time.ctime()}, open(f"{out}/timing.json", "w"))
            log(f"done {tag} gpu{g} wall={wall:.0f}s n={len(open(f'{d}/test_valid.txt').read().split())}")
    log("INFER DONE " + a.jobs)


def calib(a):
    """[R1003] λ 0 (= N1 1x 와 같은 걸음) 으로 충돌 세그 앞 a.n_calib 개를 생성하며 항별 단위 기울기 노름을 기록 → 비 r = ‖∇reg‖/‖∇충돌‖ (표본·스텝별) 중앙값.
    λ = 목표비 / r_med (목표 0.1·0.3·1). oc 는 framing 0.1 을 같이 켜 ja_gf 도 기록 (J 에는 λ_f 0.1 로 들어감 — 보정 비교용)."""
    import random
    segs = [l.strip() for l in open(COLL_SL) if l.strip()]; sel = sorted(random.Random(42).sample(segs, a.n_calib)); sl = f"{W}/calib_seglist.txt"
    open(sl, "w").write("\n".join(sel) + "\n"); out = f"{W}/calib"; d = f"{out}/seed42"
    if not os.path.isfile(f"{d}/losses.json"):
        sets = ["--ckpt", CK, "--noise-per-entry", "--set", f"test_seg_list={sl}"]
        for k, v in {**{"cache": COMMON["cache"], "terms": COMMON["terms"], "clear_r": 1.1, "dyn_clear": 1.1, "mode": "mpgd", "opt": "norm", "iters": 1, "w": 0.8089, "k": 25,
                         "norm_reg": "joint_acc", "lam_wacc": 0.0, "lam_vacc": 0.0}}.items():
            sets += ["--set", f"collision_guidance_{k}={v}"]
        g = pick_gpu(a.gpus.split(","), a.need); log(f"calib gpu{g} n={len(sel)}")
        rc = subprocess.call(["bash", f"{R3}/infer.sh", g, out + "/seed{seed}", "42", *sets], env={**os.environ, "RUN": RUN},
                             stdout=open(f"{W}/logs/calib.log", "w"), stderr=subprocess.STDOUT)
        log(f"calib rc={rc}")
    S = json.load(open(f"{d}/losses.json"))["collision_guidance"]
    gc, gv, gw = (np.array(S[k], float) for k in ("ja_gc", "ja_gv", "ja_gw")); ok = gc > 0
    rv, rw = gv[ok] / gc[ok], gw[ok] / gc[ok]
    q = lambda v: {"n": int(v.size), "p10": float(np.percentile(v, 10)), "p25": float(np.percentile(v, 25)), "median": float(np.median(v)),
                   "p75": float(np.percentile(v, 75)), "p90": float(np.percentile(v, 90)), "mean": float(v.mean())}
    rep_ = {"n_samples_steps": int(ok.sum()), "unit_ratio_vacc": q(rv), "unit_ratio_wacc": q(rw), "gc": q(gc[ok]), "gv": q(gv[ok]), "gw": q(gw[ok])}
    sig = lambda x: float(f"{x:.2g}")
    lw = {t: sig(t / rep_["unit_ratio_wacc"]["median"]) for t in (0.1, 0.3, 1.0)}; lv = sig(0.3 / rep_["unit_ratio_vacc"]["median"])
    arms = {}
    for ws, w in (("1x", 0.8089), ("3x", 2.4267)):
        for nm, t in (("a", 0.1), ("b", 0.3), ("c", 1.0)):
            arms[f"JA_{ws}_w{nm}"] = {"w": w, "lam_wacc": lw[t], "lam_vacc": 0.0}
        arms[f"JA_{ws}_wb_v"] = {"w": w, "lam_wacc": lw[0.3], "lam_vacc": lv}
    json.dump({**rep_, "lam_wacc_for_ratio": lw, "lam_vacc_for_ratio_0.3": lv, "arms": arms}, open(f"{W}/lams.json", "w"), indent=1)
    log(f"calib → lams.json {json.dumps({'ratio_w_med': rep_['unit_ratio_wacc']['median'], 'ratio_v_med': rep_['unit_ratio_vacc']['median'], 'lw': lw, 'lv': lv})}")


def qguard(tag):   # [R1003b] 프로젝트 파일 수 49.5M 넘으면 멈춘다 (사용자 11-13)
    out = subprocess.run(["lfs", "quota", "-p", "1002", "/data1"], capture_output=True, text=True).stdout.split("\n")
    n = int(out[2].split()[5].rstrip("*")) if len(out) > 2 else 0
    log(f"qguard {tag} files={n}")
    if n > 49_500_000:
        raise SystemExit(f"파일 수 {n} > 49.5M — {tag} 전에 멈춤")


def relink(a):
    """[R1003b] 지워진 채점 링크 복구 — base_full (R969 mergebase, shard 실파일) + 비교 arm 의 sub/<arm> (dC 용, 충돌 212 만).
    분할 arm 은 C/<arm>__oc·__free/seed42 실파일, R969 arm 은 C/<arm>/seed42, nanfix 목록 세그는 R969 E1_10x/seed42 (nanfix 규칙과 같음)."""
    qguard("relink"); coll = open(COLL_EN).read().split(); jl = lambda f: json.load(open(f)) if os.path.isfile(f) else {}
    if not os.path.lexists(f"{BASE}/test/{coll[0]}_transforms_pred.json"):
        R969.mergebase(a)
    link_dir(SUBBASE, lambda n: BASE, coll)
    for arm in [x for x in a.arms_tbl.split(",") if x not in NEW and x != "base"]:
        ws = wsrc(arm); bad = set({**jl(f"{W9}/nanfix.json"), **jl(f"{W10}/nanfix.json"), **jl(f"{W103}/nanfix.json")}.get(arm, []))
        src = {}
        for part in ("oc", "free"):
            d = f"{ws}/C/{arm}__{part}/seed42"
            if os.path.isfile(f"{d}/test_valid.txt"):
                src.update({n: d for n in open(f"{d}/test_valid.txt").read().split()})
        if not src:
            d = f"{ws}/C/{arm}/seed42"; src = {n: d for n in open(f"{d}/test_valid.txt").read().split()}
        link_dir(f"{ws}/sub/{arm}", lambda n: f"{W9}/C/E1_10x/seed42" if (n in bad or n not in src) else src[n], coll)
        log(f"relink {arm} sub ({len(bad)} fallback)")


def unlink_all(a):
    """[R1003b] 표 저장 뒤 이 작업이 만든 심볼릭 링크만 지운다 (사용자 지시 '표 저장 후 symlink 만 삭제'). 실파일은 건드리지 않는다."""
    n = 0
    roots = [f"{W}/{x}" for x in ("sub", "merged", "split", "C", "score_sub/parts", "score_merged/parts", "score_split/parts")] + \
            [f"{BASE}/test", f"{W9}/sub/base/test"] + [f"{wsrc(x)}/sub/{x}/test" for x in a.arms_tbl.split(",") if x not in NEW and x != "base"]
    for r in roots:
        for dp, dn, fn in os.walk(r):
            for f in fn + dn:
                q = os.path.join(dp, f)
                if os.path.islink(q):
                    os.remove(q); n += 1
    log(f"unlink_all {n} links")


def combine(a):
    qguard("combine")
    for arm in NEW:
        src = {}
        for part in ("oc", "free"):
            d = f"{W}/C/{arm}__{part}/seed42"
            if os.path.isfile(f"{d}/test_valid.txt"):
                for n in open(f"{d}/test_valid.txt").read().split():
                    src[n] = d
        if not src:
            continue
        coll = open(COLL_EN).read().split(); names = [n for n in coll if n in src]
        link_dir(f"{W}/C/{arm}/seed42", src.get, names); log(f"combine {arm} {len(names)}/{len(coll)}")


def nanfix(a):   # R969 nanfix 와 같은 규칙: 비유한 포즈 세그만 fallback (R969 E1_10x/use) 로. path10x = 경로 길이 > 10 × base
    ns = open(COLL_EN).read().split(); rep, p10 = {}, {}
    P = lambda dd, n: np.array([f["transform_matrix"] for f in json.load(open(_pred(dd, n)))["frames"]], float)
    L = lambda dd, n: float(np.linalg.norm(np.diff(P(dd, n)[:, :3, 3], axis=0), axis=1).sum())
    fb = f"{W9}/C/{a.fallback}/seed42"   # [R1003b] use 링크가 지워져도 되게 seed42 실파일 (E1_10x nanfix 0 이라 같다)
    for arm in NEW:
        d = f"{W}/C/{arm}/seed42"
        if not os.path.isfile(f"{d}/test_valid.txt"):
            continue
        ok = set(open(f"{d}/test_valid.txt").read().split()); bad = []
        srcs = {}
        for n in ns:
            if n in ok and np.isfinite(P(d, n)).all():
                srcs[n] = d
            else:
                bad.append(n); srcs[n] = fb
        link_dir(f"{W}/C/{arm}/use", srcs.get, ns); rep[arm] = bad
        p10[arm] = [n for n in ns if srcs[n] == d and L(d, n) > 10 * max(L(BASE, n), 1e-6)]
    json.dump(rep, open(f"{W}/nanfix.json", "w"), indent=1); json.dump(p10, open(f"{W}/path10x.json", "w"), indent=1)
    log(f"nanfix (fallback {a.fallback}) {json.dumps({k: len(v) for k, v in rep.items()})} path10x {json.dumps({k: len(v) for k, v in p10.items()})}")


def merge(a):
    qguard("merge"); full = open(f"{BASE}/test_valid.txt").read().split(); coll = set(open(COLL_EN).read().split())
    for arm in NEW:
        u = f"{W}/C/{arm}/use"
        if os.path.isfile(f"{u}/test_valid.txt"):
            link_dir(f"{W}/merged/{arm}", lambda n: u if n in coll else BASE, full)
            link_dir(f"{W}/sub/{arm}", lambda n: u, [n for n in full if n in coll])
    log(f"merge {sorted(os.listdir(f'{W}/merged'))}")


def isobase(a):   # [camsteer iso] base_full (v6 6,027) · sub_base (충돌 212) 링크를 R969 shard 실파일로
    src = {n: f"{W9}/base/s{i}/seed42" for i in range(6) for n in open(f"{W9}/base/s{i}/seed42/test_valid.txt").read().split()}
    segs = [ent(l.strip()) for l in open(SEGS) if l.strip()]; names = [n for n in segs if n in src]
    link_dir(BASE, src.get, names); link_dir(SUBBASE, src.get, [n for n in names if n in set(open(COLL_EN).read().split())])
    log(f"isobase base_full {len(names)} sub_base {len(open(f'{SUBBASE}/test_valid.txt').read().split())}")


def r878(tag, specs, stages, work, a):
    return subprocess.call([PL, f"{R}/camera_generation/pipelines/r878/run.py", "score", "--tag", tag, "--score_work", work, "--res", f"{work}/res", "--arms", ",".join(specs),
                            "--stages", stages, "--ckpts", "v6vlm", "--sif", "0", "--mesh", "0", "--gpu", a.gpu, "--scene_workers", str(a.sw), "--clatr_full", "0"],
                           stdout=open(f"{W}/logs/r878_{tag}.log", "a"), stderr=subprocess.STDOUT)


def score(a):
    arms = [x for x in NEW if os.path.isfile(f"{W}/merged/{x}/test_valid.txt")]
    rc1 = r878("r1000merged", [f"{x}@vlm={W}/merged/{x}" for x in arms], "split,clatr,traj", f"{W}/score_merged", a)
    rc2 = r878("r1000sub", [f"{x}@vlm={W}/sub/{x}" for x in arms], "split,clatr,traj,scene,table", f"{W}/score_sub", a)
    log(f"score rc merged={rc1} sub={rc2}")


def boxsif(a):
    coll = set(open(COLL_EN).read().split()); eo = open(EN_OC_V6).read().split()
    open(f"{W}/entries_oc_coll.txt", "w").write("\n".join(n for n in eo if n in coll) + "\n")
    arms = [x for x in NEW if os.path.isfile(f"{W}/merged/{x}/test_valid.txt")]
    open(f"{W}/box_full.txt", "w").write(f"base={BASE}\n" + "".join(f"{x}={W}/merged/{x}\n" for x in arms))
    open(f"{W}/box_sub.txt", "w").write(f"base={SUBBASE}\n" + "".join(f"{x}={W}/sub/{x}\n" for x in arms))
    for tag, af, en in (("full", "box_full.txt", EN_OC_V6), ("sub", "box_sub.txt", f"{W}/entries_oc_coll.txt")):
        rc = subprocess.call([PV, "-u", f"{DS}/eval/box_sif.py", "--arms_file", f"{W}/{af}", "--entries", en, "--ref_eval_dir", BASE,
                              "--out", f"{W}/boxsif_{tag}", "--workers", "16"], cwd=DS, stdout=open(f"{W}/logs/boxsif_{tag}.log", "w"), stderr=subprocess.STDOUT)
        log(f"boxsif {tag} rc={rc}")


# ---------------- 표 ----------------
def armdir(arm, scope):   # scope sub / merged
    if arm == "base":
        return SUBBASE if scope == "sub" else BASE
    return f"{wsrc(arm)}/{scope}/{arm}"


def splitdirs(a):   # free / oc 분할 폴더 (CLaTr 용 링크)
    qguard("splitdirs")
    oc = ocset()
    for arm in a.arms_tbl.split(","):
        for scope in ("sub", "merged"):
            d = armdir(arm, scope)
            if not os.path.isfile(f"{d}/test_valid.txt"):
                continue
            names = open(f"{d}/test_valid.txt").read().split()
            for part in ("oc", "free"):
                sel = [n for n in names if (n in oc) == (part == "oc")]
                link_dir(f"{W}/split/{scope}_{part}/{arm}", lambda n: d, sel)
    log(f"splitdirs {a.arms_tbl}")


def splitclatr(a):
    specs = []
    for arm in a.arms_tbl.split(","):
        for sp in ("sub_oc", "sub_free", "merged_oc", "merged_free"):
            d = f"{W}/split/{sp}/{arm}"
            if os.path.isfile(f"{d}/test_valid.txt") and not any(os.path.isfile(f"{ww}/score_split/v6/clatr/v6vlm__{arm}.{sp}@vlm.json") for ww in (W, W10, W103)):
                specs.append(f"{arm}.{sp}@vlm={d}")
    if specs:
        rc = r878("r1000split", specs, "split,clatr", f"{W}/score_split", a); log(f"splitclatr {len(specs)} rc={rc}")


def _rows(f, lab):
    return {x["entry"]: x for x in csv.DictReader(open(f)) if x["arm"] == lab and not x.get("error")} if os.path.isfile(f) else {}


_SC = {}


def scene_S(video):
    if video not in _SC:
        z = np.load(f"{R3}/gcache/{video}.npz"); _SC[video] = float(z["S"])
    return _SC[video]


def dC(arm, names, scope):   # 평균 ‖C_arm(t) − C_base(t)‖ / S (세그 프레임 평균 → 세그 평균)
    if arm == "base":
        return 0.0, len(names)
    da, db = armdir(arm, "sub"), BASE; v = []   # 충돌 세그만 보므로 sub 폴더 (merged 와 같은 파일) — merged 링크 없이도 된다
    for n in names:
        P = [np.array([f["transform_matrix"] for f in json.load(open(_pred(d, n)))["frames"]], float)[:, :3, 3] for d in (da, db)]
        vid = n[len("dynpose_"):].rsplit("_", 1)[0]
        if P[0].shape != P[1].shape or not os.path.isfile(f"{R3}/gcache/{vid}.npz"):
            continue
        v.append(float(np.linalg.norm(P[0] - P[1], axis=1).mean()) / scene_S(vid))
    return (float(np.mean(v)) if v else None), len(v)


def table(a):
    oc = ocset(); coll = open(COLL_EN).read().split(); full = open(f"{BASE}/test_valid.txt").read().split()
    BF = {m: _rows(f"{W9}/score_full/v6/scene_vlm/coll_{m}/per_entry.csv", "base@vlm") for m in ("esdf",)}
    TF = _rows(f"{W9}/score_full/v6/traj/base@vlm/per_entry.csv", "base@vlm")
    jl = lambda f: json.load(open(f)) if os.path.isfile(f) else {}
    nanj = {**jl(f"{W9}/nanfix.json"), **jl(f"{W10}/nanfix.json"), **jl(f"{W}/nanfix.json")}
    p10 = {**jl(f"{W9}/path10x.json"), **jl(f"{W10}/path10x.json"), **jl(f"{W}/path10x.json")}
    H = ["arm", "scope", "part", "n", "FD", "Coverage", "CLaTr", "F1", "SiF_rate%", "SiF_frac%", "SiF_n", "ESDF_all%", "ESDF_static%", "ESDF_dyn%", "ESDF_n",
         "ADE", "ADE_n", "dC_over_S", "dC_n", "nan_fallback", "path10x"]
    out = []
    for arm in a.arms_tbl.split(","):
        WA = wsrc(arm); lab = f"{arm}@vlm"; bx = "base" if arm == "base" else arm
        esub = _rows(f"{W9 if arm == 'base' else WA}/score_sub/v6/scene_vlm/coll_esdf/per_entry.csv", lab)
        tsub = _rows(f"{W9 if arm == 'base' else WA}/score_sub/v6/traj/{lab}/per_entry.csv", lab)
        for scope in ("sub", "merged"):
            names = coll if scope == "sub" else full
            if scope == "sub":
                E, T = esub, tsub
            else:
                E = {**BF["esdf"], **{e: esub[e] for e in coll if e in esub}} if arm != "base" else BF["esdf"]
                T = TF if arm == "base" else _rows(f"{WA}/score_merged/v6/traj/{lab}/per_entry.csv", lab)
            boxf = f"{WA if arm != 'base' else W9}/boxsif_{'sub' if scope == 'sub' else 'full'}/rows.csv"
            B = {x["name"]: x for x in csv.DictReader(open(boxf)) if x["arm"] == bx} if os.path.isfile(boxf) else {}
            for part in ("all", "oc", "free"):
                sel = [n for n in names if part == "all" or (n in oc) == (part == "oc")]
                if part == "all":
                    cf = (f"{W9}/score_full" if (arm == "base" and scope == "merged") else f"{WA if arm != 'base' else W9}/score_{scope}") + f"/v6/clatr/v6vlm__{lab}.json"
                else:
                    cf = next((f"{ww}/score_split/v6/clatr/v6vlm__{arm}.{scope}_{part}@vlm.json" for ww in (W, W10, W103)
                               if os.path.isfile(f"{ww}/score_split/v6/clatr/v6vlm__{arm}.{scope}_{part}@vlm.json")), "")
                c = list(json.load(open(cf)).values())[0] if os.path.isfile(cf) else {}
                e = [E[n] for n in sel if n in E]; t = [float(T[n]["ADE"]) for n in sel if n in T and T[n]["ADE"] not in ("", "nan")]
                b = [B[n] for n in sel if n in B]
                dc, dn = dC(arm, [n for n in sel if n in set(coll)], scope) if a.dc else (None, 0)   # 충돌 밖 세그는 merged 에서 base 와 같다 (0)
                if dc is not None and scope == "merged":
                    dc = dc * dn / len(sel); dn = len(sel)
                r = {"arm": arm, "scope": scope, "part": part, "n": len(sel), "FD": c.get("clatr/fcd"), "Coverage": c.get("clatr/coverage"), "CLaTr": c.get("clatr/clatr_score"),
                     "F1": c.get("captions/fscore"),
                     "SiF_rate%": 100 * np.mean([float(x["sif_rate_b80"]) for x in b]) if b else None, "SiF_frac%": 100 * np.mean([float(x["sif_frac_b80"]) for x in b]) if b else None,
                     "SiF_n": len(b),
                     "ESDF_all%": 100 * np.mean([float(x["coll_any"]) for x in e]) if e else None,
                     "ESDF_static%": 100 * np.mean([float(float(x["coll_static_frac"]) > 0) for x in e]) if e else None,
                     "ESDF_dyn%": 100 * np.mean([float(float(x["coll_dyn_frac"]) > 0) for x in e]) if e else None, "ESDF_n": len(e),
                     "ADE": float(np.mean(t)) if t else None, "ADE_n": len(t), "dC_over_S": dc, "dC_n": dn,
                     "nan_fallback": len(nanj.get(arm, [])), "path10x": len(p10.get(arm, []))}
                out.append(r)
    fm = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else ("-" if v is None else str(v))
    os.makedirs(f"{W}/res", exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\t".join(H) + "\n")
        for r in out:
            fh.write("\t".join(fm(r[k]) for k in H) + "\n")
    log(f"table → {a.out} ({len(out)} 행)")
    print(open(a.out).read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage"); ap.add_argument("--jobs", default=",".join(NEW)); ap.add_argument("--gpus", default="0,1,2,3"); ap.add_argument("--need", type=int, default=25000)
    ap.add_argument("--gpu", default="0"); ap.add_argument("--sw", type=int, default=8); ap.add_argument("--fallback", default="E1_10x")
    ap.add_argument("--arms_tbl", default=",".join(["base", "E1_10x", "E1R_f", "E1R_r", "N1_1x"] + NEW)); ap.add_argument("--out", default=f"{W}/res/table.tsv")
    ap.add_argument("--dc", type=int, default=1); ap.add_argument("--seglist_override", default="")
    ap.add_argument("--n_calib", type=int, default=40)
    a = ap.parse_args(); assert all(g in GPU_OK for g in (a.gpus + "," + a.gpu).split(",")), "GPU 0-3 only"
    os.makedirs(f"{W}/logs", exist_ok=True)
    for st in a.stage.split(","):
        globals()[st](a)
