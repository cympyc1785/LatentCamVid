"""(R969) R933 를 새 main (dropout 0 T+S+G, last.pth) 으로 옮긴 판 — 사용자 11-11 "guidance 이제 우리 main 인 T+S+G 기준으로 sweep".
원 R933 질문: v6-only main (epoch49 · VLM · seed 42) 의 v6 test 6,027 에서 x_T 를 표본별 (--noise-per-entry) 로 고정했을 때,
무 guidance base 의 esdf 충돌 세그 전부만 guidance (SF01 · S0 · Rfv01 · A10) 로 다시 생성해 base 에 끼워 넣은 merged full test 의 지표는?
tmp/r893 infer.sh · tmp/r878 run.py score · box_sif.py 를 그대로 부른다 (읽기만). 정의는 tmp/r917/run917.py 와 같다.
stages: shard · infer (worker, claim) · mergebase · scorebase · pick · repro · gcache · nanfix · merge · score · boxsif · table"""
import argparse, csv, glob, json, os, subprocess, sys, time
R = "/data1/cympyc1785/LatentCamVid"; W = f"{R}/tmp/r969"; R3 = f"{R}/tmp/r893"
PL = "/data1/cympyc1785/miniconda3/envs/latentcam/bin/python"; PV = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"
C = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; DS = f"{R}/camera_generation/dataset"
RUN = "20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"; CK = "last.pth"
SEGS = f"{C}/seg_list_dynpose_test_v6.txt"; NSH = 6
TR = f"{C}/dynpose"
COMMON = dict(cache=f"{R3}/gcache", terms="esdf+dyn", clear_r=1.1, dyn_clear=1.1)
FR = dict(frame_box=0.8, track_root=TR)
A10 = {**COMMON, "mode": "mpgd", "opt": "prox", "iters": 10, "w": 0.03, "k": 25, "lam_z": 1}
S0 = {**COMMON, "mode": "energy", "opt": "prox", "iters": 1, "w": 0.1713, "k": 25, "lam_z": 1}   # = R917 E3x
ARMS = {"S0": S0, "SF01": {**S0, "lam_f": 0.1, **FR}, "Rfv01": {**A10, "lam_z": 0, "lam_f": 0.1, "lam_vel": 1, "lam_rotvel": 1000, **FR}, "A10": A10,
        "Bsub": {}, "repro": {}}   # Bsub = 충돌 세그만 무 guidance 재추론 (시간 기준 + 재현 확인), repro = 앞 20
GARMS = ["SF01", "S0", "Rfv01", "A10"]
# [coordinator 추가] 같은 충돌 집합에서 update 횟수 공정 비교: F (framing+vel, λ_z0) · N (reg 없음) × Adam iters M ∈ {1,3,10} × w ∈ {.03,.1}; energy 1 스텝 w 확장
FAM = {"F": dict(lam_z=0, lam_f=0.1, lam_vel=1, lam_rotvel=1000, **FR), "N": dict(lam_z=0, lam_f=0, lam_vel=0, lam_rotvel=0)}
EXT_N, EXT_F, EXT_E = [], [], []
for fam, lst in (("N", EXT_N), ("F", EXT_F)):
    for M in (1, 3, 10):
        for w, ws in ((0.03, "w03"), (0.1, "w1")):
            t = f"{fam}_M{M}_{ws}"
            if t == "F_M10_w03":   # = Rfv01
                continue
            ARMS[t] = {**COMMON, "mode": "mpgd", "opt": "prox", "iters": M, "w": w, "k": 25, **FAM[fam]}; lst.append(t)
for w, ws in ((0.29, "029"), (0.57, "057"), (1.14, "114")):
    t = f"E_{ws}"; ARMS[t] = {**S0, "w": w}; EXT_E.append(t)
# [R949] energy 1 스텝 (S0 꼴) 에서 reg 조합: SFvr = framing+vel+rotvel (λ_z 0) · SN = reg 없음 — 사용자 11-10 "reg 있으면 유지·없으면 궤적 이상" 사례용
# energy 에서 λ_z 는 reg 가 아니라 보폭 (x0 − w·τ·g/(2λ_z·e0)) — λ_z=0 이면 보폭이 w·τ²·g 로 ~1000 배 작아져 guidance 가 사실상 꺼진다. 그래서 S0 보폭 (λ_z=1) 그대로 두고 reg 만 얹는다. reg 없음 = S0.
ARMS["SFvr1"] = {**S0, "lam_f": 0.1, "lam_vel": 1, "lam_rotvel": 1000, **FR}; EXT_S = ["SFvr1"]
# [R950] 보폭을 키웠을 때 reg 유무 차이 (사용자 11-10 "진행해줘"): w 0.29·0.57·1.14 (S0 의 1.7·3.3·6.7 배). reg 없음 w 0.29 = 기존 E_029
for _w, _s in ((0.29, "029"), (0.57, "057"), (1.14, "114")):
    ARMS[f"SFvr_{_s}"] = {**ARMS["SFvr1"], "w": _w}; EXT_S.append(f"SFvr_{_s}")
    if _s != "029":
        ARMS[f"SN_{_s}"] = {**S0, "w": _w}; EXT_S.append(f"SN_{_s}")
EXT = EXT_N + EXT_F + EXT_E + EXT_S
# [R969] 단계 1: one-step · 충돌만 — 정규화 경사 (mpgd norm, 보폭 w = S 단위 이동량) vs energy (prox λ_z 1, w = 보폭 계수) 각 3 단계
P1 = {}
# 보폭은 R917 보정값 (tmp/r917/calib/w.json: 평균 이동량이 같아지게 맞춘 짝) 의 1·3·10 배 — N1x 0.8089 ↔ E1x 0.0571
for _w, _s in ((0.8089, "1x"), (2.4267, "3x"), (8.089, "10x")):
    P1[f"N1_{_s}"] = {**COMMON, "mode": "mpgd", "opt": "norm", "iters": 1, "w": _w, "k": 25}
for _w, _s in ((0.0571, "1x"), (0.1713, "3x"), (0.5713, "10x")):
    P1[f"E1_{_s}"] = {**S0, "w": _w}
# 단계 2: energy 보폭 0.57 에 reg 를 하나씩·전부 (framing λ_f 0.1 · 속도 λ_vel 1 · 회전 속도 λ_rotvel 1000)
P2 = {"E1R_f": {**S0, "w": 0.57, "lam_f": 0.1, **FR}, "E1R_v": {**S0, "w": 0.57, "lam_vel": 1},
      "E1R_r": {**S0, "w": 0.57, "lam_rotvel": 1000}, "E1R_fvr": {**S0, "w": 0.57, "lam_f": 0.1, "lam_vel": 1, "lam_rotvel": 1000, **FR}}
ARMS.update(P1); ARMS.update(P2); EXT += list(P1) + list(P2)
ALL = GARMS + EXT
COLL_SL, COLL_EN = f"{W}/coll_seglist.txt", f"{W}/coll_entries.txt"
BASE = f"{W}/base_full"


def log(m):
    print(time.strftime("[%m-%d %H:%M]"), m, flush=True)


def ent(s):
    _, v, k = s.split("/"); return f"dynpose_{v}_{k}"


def shard(a):
    segs = [l.strip() for l in open(SEGS) if l.strip()]; os.makedirs(f"{W}/shards", exist_ok=True)
    for i in range(NSH):
        open(f"{W}/shards/s{i}.txt", "w").write("\n".join(segs[i::NSH]) + "\n")
    print(len(segs), [len(segs[i::NSH]) for i in range(NSH)])


def free_mb(g):
    return int(subprocess.check_output(["nvidia-smi", "-i", g, "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().strip())


def pick_gpu(gpus, need):
    while True:
        for g in gpus:
            if free_mb(g) >= need:
                return g
        time.sleep(60)


def job(tag):   # → (out, seglist, sets)
    if tag.startswith("base_s"):
        return f"{W}/base/{tag[5:]}", f"{W}/shards/{tag[5:]}.txt", {}
    sl = f"{W}/repro_seglist.txt" if tag == "repro" else COLL_SL
    return f"{W}/C/{tag}", sl, ARMS[tag]


def infer(a):
    for tag in [t for t in a.jobs.split(",") if t]:
        out, sl, kw = job(tag); d = f"{out}/seed42"; os.makedirs(out, exist_ok=True)
        if os.path.isfile(f"{d}/test_valid.txt"):
            continue
        try:
            fd = os.open(f"{out}/claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{a.jobs} {time.ctime()}".encode()); os.close(fd)
        except FileExistsError:
            log(f"skip {tag} (claimed: {open(f'{out}/claim').read()})"); continue
        sets = ["--ckpt", CK, "--noise-per-entry", "--set", f"test_seg_list={sl}"]
        for k, v in kw.items():
            sets += ["--set", f"collision_guidance_{k}={v}"]
        for att in range(6):
            g = pick_gpu(a.gpus.split(","), a.need); log(f"infer {tag} gpu{g} att{att} {kw}")
            t0 = time.time()
            rc = subprocess.call(["bash", f"{R3}/infer.sh", g, out + "/seed{seed}", "42", *sets], env={**os.environ, "RUN": RUN},
                                 stdout=open(f"{W}/logs/infer_{tag}.log", "w"), stderr=subprocess.STDOUT)
            wall = time.time() - t0
            if rc == 0 and os.path.isfile(f"{d}/test_valid.txt"):
                break
            log(f"retry {tag} rc={rc}"); time.sleep(120)
        if not os.path.isfile(f"{d}/test_valid.txt"):
            log(f"FAIL {tag}"); continue
        smi = subprocess.check_output(["nvidia-smi", "-i", g, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"]).decode().strip()
        json.dump({"tag": tag, "gpu": g, "wall": round(wall, 1), "end": time.ctime(), "gpu_state_end": smi}, open(f"{out}/timing.json", "w"))
        log(f"done {tag} gpu{g} wall={wall:.0f}s")
    log("R933 INFER DONE " + a.jobs)


def link_dir(o, src_of, names):
    sys.path.insert(0, f"{R}/camera_generation/latentcam/scripts/eval"); import evsrc   # noqa: E402  [11-14] 출처가 evsrc 매니페스트 폴더여도 실파일로 푼다
    KIND = {"_transforms_pred.json": "pred", "_transforms_ref.json": "ref", "_caption.json": "caption"}
    if evsrc.nolink():   # LCV_NOLINK=1 → symlink 대신 매니페스트 (파일 수 안 늘림). 기본 = 예전처럼 symlink
        sm = {k: {n: os.path.realpath(evsrc.path(src_of(n), n, k) or f"{src_of(n)}/test/{n}{suf}") for n in names} for suf, k in KIND.items()}
        evsrc.write_paths(o, names, sm, valid=names); return
    os.makedirs(f"{o}/test", exist_ok=True)
    for n in names:
        for suf in ("_transforms_pred.json", "_transforms_ref.json", "_caption.json"):
            q = f"{o}/test/{n}{suf}"; s = os.path.realpath(evsrc.path(src_of(n), n, KIND[suf]) or f"{src_of(n)}/test/{n}{suf}")
            if os.path.lexists(q):
                if os.path.realpath(q) == s:
                    continue
                os.remove(q)   # 우리가 만든 링크만 (tmp/r933 아래)
            os.symlink(s, q)
    open(f"{o}/test_valid.txt", "w").write("\n".join(names) + "\n")


def mergebase(a):
    src = {}
    for i in range(NSH):
        for n in open(f"{W}/base/s{i}/seed42/test_valid.txt").read().split():
            src[n] = f"{W}/base/s{i}/seed42"
    segs = [ent(l.strip()) for l in open(SEGS) if l.strip()]
    names = [n for n in segs if n in src]
    link_dir(BASE, src.get, names); print(json.dumps({"segs": len(segs), "valid": len(names), "missing": len(segs) - len(names)}))


def r878(tag, arms, stages, work):
    return subprocess.call([PL, f"{R}/camera_generation/pipelines/r878/run.py", "score", "--tag", tag, "--score_work", work, "--res", f"{work}/res", "--arms", ",".join(arms),
                            "--stages", stages, "--ckpts", "v6vlm", "--sif", "0", "--mesh", "0", "--gpu", a_gpu, "--scene_workers", str(a_sw), "--clatr_full", "0"])


def scorebase(a):
    sys.exit(r878("r933base", [f"base@vlm={BASE}"], a.stages, f"{W}/score_full"))


def pick(a):
    pe = {x["entry"]: x for x in csv.DictReader(open(f"{W}/score_full/v6/scene_vlm/coll_esdf/per_entry.csv")) if x["arm"] == "base@vlm" and not x.get("error")}
    segs = [l.strip() for l in open(SEGS) if l.strip()]
    hit = [s for s in segs if ent(s) in pe and float(pe[ent(s)]["coll_any"]) > 0]
    st = sum(float(pe[ent(s)]["coll_static_frac"]) > 0 for s in hit); dy = sum(float(pe[ent(s)]["coll_dyn_frac"]) > 0 for s in hit)
    open(COLL_SL, "w").write("\n".join(hit) + "\n"); open(COLL_EN, "w").write("\n".join(map(ent, hit)) + "\n")
    open(f"{W}/repro_seglist.txt", "w").write("\n".join(hit[:20]) + "\n")
    r = dict(n_test=len(segs), n_scored=len(pe), n_err=len(segs) - len(pe), coll=len(hit), coll_static=st, coll_dyn=dy, scenes=len({s.split('/')[1] for s in hit}))
    json.dump(r, open(f"{W}/pick.json", "w"), indent=1); print(json.dumps(r))


def maxdiff(d1, d2, names):
    import numpy as np
    out = {}
    for n in names:
        P = [np.array([f["transform_matrix"] for f in json.load(open(f"{d}/test/{n}_transforms_pred.json"))["frames"]], float) for d in (d1, d2)]
        out[n] = float(np.abs(P[0] - P[1]).max()) if P[0].shape == P[1].shape else float("inf")
    return out


def repro(a):
    import numpy as np
    for tag in a.tags.split(","):
        d = f"{W}/C/{tag}/seed42"; ns = open(f"{d}/test_valid.txt").read().split()
        m = maxdiff(BASE, d, ns); v = np.array(list(m.values()))
        r = {"tag": tag, "n": len(ns), "max": float(v.max()), "median": float(np.median(v)), "n_gt_1e-4": int((v > 1e-4).sum()), "n_gt_1e-2": int((v > 1e-2).sum())}
        json.dump({**r, "per": m}, open(f"{W}/repro_{tag}.json", "w"), indent=1); print(json.dumps(r))


def gcache(a):
    vids = sorted({s.split("/")[1] for s in open(COLL_SL).read().split()})
    miss = [v for v in vids if not os.path.isfile(f"{R3}/gcache/{v}.npz")]
    print(json.dumps({"scenes": len(vids), "missing": len(miss)}), flush=True)
    if miss:
        f = f"{W}/gcache_missing.txt"; open(f, "w").write("\n".join(f"dynpose_{v}_0" for v in miss) + "\n")
        sys.exit(subprocess.call([PV, "-u", f"{R}/camera_generation/latentcam/utils/collision_guidance.py", "build", "--entries", f, "--out", f"{R3}/gcache", "--workers", "16"],
                                 cwd=f"{R}/camera_generation/latentcam"))


def nanfix(a):
    """guided 출력에 비유한 포즈가 있으면 그 세그만 --fallback (기본 S0) 출력으로 — R917 nanfix 와 같은 규칙. 결과 = C/<arm>/use (링크)"""
    import numpy as np
    ns = open(COLL_EN).read().split(); rep = {}; p10 = {}
    for arm in ALL:
        d = f"{W}/C/{arm}/seed42"
        if not os.path.isfile(f"{d}/test_valid.txt"):
            continue
        ok = set(open(f"{d}/test_valid.txt").read().split()); bad = []
        def src(n):
            if n in ok:
                P = np.array([f["transform_matrix"] for f in json.load(open(f"{d}/test/{n}_transforms_pred.json"))["frames"]], float)
                if np.isfinite(P).all():
                    return d
            bad.append(n); return f"{W}/C/{a.fallback}/seed42" if arm != a.fallback else BASE
        names = [n for n in ns]
        srcs = {n: src(n) for n in names}
        link_dir(f"{W}/C/{arm}/use", srcs.get, names); rep[arm] = bad
        L = lambda dd, n: float(np.linalg.norm(np.diff(np.array([f["transform_matrix"] for f in json.load(open(f"{dd}/test/{n}_transforms_pred.json"))["frames"]], float)[:, :3, 3], axis=0), axis=1).sum())
        big = [n for n in names if n in ok and n not in bad and L(d, n) > 10 * max(L(BASE, n), 1e-6)]
        p10[arm] = big
    old = json.load(open(f"{W}/nanfix.json")) if os.path.isfile(f"{W}/nanfix.json") else {}; rep = {**old, **rep}
    o2 = json.load(open(f"{W}/path10x.json")) if os.path.isfile(f"{W}/path10x.json") else {}; json.dump({**o2, **p10}, open(f"{W}/path10x.json", "w"), indent=1)
    json.dump(rep, open(f"{W}/nanfix.json", "w"), indent=1); print(json.dumps({k: len(v) for k, v in rep.items()}), rep)


def merge(a):
    full = open(f"{BASE}/test_valid.txt").read().split(); coll = set(open(COLL_EN).read().split())
    link_dir(f"{W}/sub/base", lambda n: BASE, [n for n in full if n in coll])
    for arm in ALL:
        u = f"{W}/C/{arm}/use"
        if os.path.isfile(f"{u}/test_valid.txt"):
            link_dir(f"{W}/merged/{arm}", lambda n: u if n in coll else BASE, full)
            link_dir(f"{W}/sub/{arm}", lambda n: u, [n for n in full if n in coll])
    print("merged", sorted(os.listdir(f"{W}/merged")))


def score(a):   # --batch "" = core (+ base subset), 그 외 = 확장 arm 묶음 (scene 단계가 이미 한 arm 을 다시 안 돌게 작업 폴더를 나눈다)
    want = a.arms_sel.split(",") if a.arms_sel else GARMS
    arms = [x for x in want if os.path.isfile(f"{W}/merged/{x}/test_valid.txt")]
    b = a.batch
    rc1 = r878("r933merged" + b, [f"{x}@vlm={W}/merged/{x}" for x in arms], "split,clatr,traj", f"{W}/score_merged{b}")
    rc2 = r878("r933sub" + b, [f"{x}@vlm={W}/sub/{x}" for x in (["base"] if not b else []) + arms], "split,clatr,traj,scene,table", f"{W}/score_sub{b}")
    sys.exit(rc1 or rc2)


def scoremerged(a):   # merged 의 CLaTr·traj 만 (산출물 있으면 r878 이 건너뜀)
    want = a.arms_sel.split(",") if a.arms_sel else GARMS
    arms = [x for x in want if os.path.isfile(f"{W}/merged/{x}/test_valid.txt")]
    sys.exit(r878("r933merged" + a.batch, [f"{x}@vlm={W}/merged/{x}" for x in arms], "split,clatr,traj", f"{W}/score_merged{a.batch}"))


def boxsif(a):
    v6 = {ent(l.strip()) for l in open(SEGS) if l.strip()}; coll = set(open(COLL_EN).read().split())
    eo = [n for n in open(f"{R}/tmp/r878/entries_oc.txt").read().split() if n in v6]
    open(f"{W}/entries_oc_v6.txt", "w").write("\n".join(eo) + "\n"); open(f"{W}/entries_oc_coll.txt", "w").write("\n".join(n for n in eo if n in coll) + "\n")
    arms = [x for x in ALL if os.path.isfile(f"{W}/merged/{x}/test_valid.txt")]
    open(f"{W}/box_full.txt", "w").write(f"base={BASE}\n" + "".join(f"{x}={W}/merged/{x}\n" for x in arms))
    open(f"{W}/box_sub.txt", "w").write(f"base={W}/sub/base\n" + "".join(f"{x}={W}/sub/{x}\n" for x in arms))
    rc = 0
    for tag, af, en in (("full", "box_full.txt", "entries_oc_v6.txt"), ("sub", "box_sub.txt", "entries_oc_coll.txt")):
        rc |= subprocess.call([PV, "-u", f"{DS}/eval/box_sif.py", "--arms_file", f"{W}/{af}", "--entries", f"{W}/{en}", "--ref_eval_dir", BASE,
                               "--out", f"{W}/boxsif_{tag}{a.batch}", "--workers", "16"], cwd=DS, stdout=open(f"{W}/logs/boxsif_{tag}.log", "w"), stderr=subprocess.STDOUT)
    sys.exit(rc)


def _coll_rows(f, lab):
    return {x["entry"]: x for x in csv.DictReader(open(f)) if x["arm"] == lab and not x.get("error")} if os.path.isfile(f) else {}


def _coll(rows):
    import numpy as np
    if not rows:
        return {}
    v = list(rows.values())
    return {"n": len(v), "any": float(np.mean([float(x["coll_any"]) for x in v])),
            "static": float(np.mean([float(float(x["coll_static_frac"]) > 0) for x in v])), "dyn": float(np.mean([float(float(x["coll_dyn_frac"]) > 0) for x in v]))}


def _clatr(f):
    if not os.path.isfile(f):
        return {}
    m = list(json.load(open(f)).values())[0]
    return {"FD": m.get("clatr/fcd"), "Coverage": m.get("clatr/coverage"), "CLaTr": m.get("clatr/clatr_score"), "F1": m.get("captions/fscore")}


def _traj(f, lab):
    if not os.path.isfile(f):
        return {}
    s = json.load(open(f)).get(lab, {}); return {"jerk_t": s.get("jerk_t_ratio"), "jerk_r": s.get("jerk_r_ratio"), "traj_n": s.get("n")}


def _box(f, lab):
    if not os.path.isfile(f):
        return {}
    s = json.load(open(f))["summary"].get(lab, {}).get("v6"); return {"SiF_rate_b80": s["sif_rate_b80"], "SiF_fraction_b80": s["sif_frac_b80"], "box_n": s["n"]} if s else {}


def _fd(stem, rel):   # 그 arm 을 채점한 batch 폴더 (score_merged / score_merged2 …)
    for d in sorted(glob.glob(f"{W}/{stem}*")):
        if os.path.exists(f"{d}/{rel}"):
            return d
    return f"{W}/{stem}"


def _fb(stem, arm):
    for d in sorted(glob.glob(f"{W}/{stem}*")):
        f = f"{d}/summary.json"
        if os.path.isfile(f) and json.load(open(f))["summary"].get(arm):
            return f
    return f"{W}/{stem}/summary.json"


def table(a):
    coll = open(COLL_EN).read().split(); M = ("esdf", "knn", "shell")
    bs = {m: _coll_rows(f"{W}/score_full/v6/scene_vlm/coll_{m}/per_entry.csv", "base@vlm") for m in M}
    Bt = json.load(open(f"{W}/C/Bsub/seed42/losses.json")).get("sampling_sec") if os.path.isfile(f"{W}/C/Bsub/seed42/losses.json") else None
    nan = json.load(open(f"{W}/nanfix.json")) if os.path.isfile(f"{W}/nanfix.json") else {}
    P10 = json.load(open(f"{W}/path10x.json")) if os.path.isfile(f"{W}/path10x.json") else {}
    rows = []
    for arm in ["base"] + (GARMS if not a.ext else ALL):
        for scope in ("full", "coll"):
            lab = f"{arm}@vlm"
            if scope == "full":
                sw = f"{W}/score_full" if arm == "base" else _fd("score_merged", f"v6/clatr/v6vlm__{lab}.json")
                r = _clatr(f"{sw}/v6/clatr/v6vlm__{lab}.json") | _traj(f"{sw}/v6/traj/{lab}/summary.json", lab) | _box(_fb("boxsif_full", arm), arm)
                for m in M:
                    sub = _coll_rows(f"{_fd('score_sub', f'v6/clatr/v6vlm__{lab}.json')}/v6/scene_vlm/coll_{m}/per_entry.csv", lab) if arm != "base" else {}
                    mr = {**bs[m], **{e: sub[e] for e in coll if e in sub}}
                    r |= {f"{m}_{k}": v for k, v in _coll(mr).items()}
                    if arm != "base":
                        r[f"{m}_sub_missing"] = sum(e not in sub for e in coll if e in bs[m])
            else:
                sw = _fd("score_sub", f"v6/clatr/v6vlm__{lab}.json")
                r = _clatr(f"{sw}/v6/clatr/v6vlm__{lab}.json") | _traj(f"{sw}/v6/traj/{lab}/summary.json", lab) | _box(_fb("boxsif_sub", arm), arm)
                for m in M:
                    r |= {f"{m}_{k}": v for k, v in _coll(_coll_rows(f"{sw}/v6/scene_vlm/coll_{m}/per_entry.csv", lab)).items()}
            if len(r) <= 3:
                continue
            L = json.load(open(f"{W}/C/{arm}/seed42/losses.json")) if os.path.isfile(f"{W}/C/{arm}/seed42/losses.json") else {}
            T = json.load(open(f"{W}/C/{arm}/timing.json")) if os.path.isfile(f"{W}/C/{arm}/timing.json") else {}
            ss = L.get("sampling_sec")
            r |= {"n_guided": 0 if arm == "base" else len(coll), "g_s_per_seg": (ss - Bt) / len(coll) if (ss and Bt and arm != "base") else None,
                  "samp_s": ss, "wall_s": T.get("wall"), "gpu": T.get("gpu"), "nan_fallback": len(nan.get(arm, [])), "path10x": len(P10.get(arm, []))}
            rows.append((f"Ours v6main npe {arm}" + (" [coll subset]" if scope == "coll" else ""), r))
    S = {x["model"]: x for x in csv.DictReader(open(f"{R}/results/20261108_main_table/sota_compare_v6test_vlm_raw_v2.csv"))}
    H = ["model", "FD", "Coverage", "CLaTr", "F1", "SiF_rate_b80", "SiF_fraction_b80", "esdf_any", "esdf_static", "esdf_dyn", "knn_any", "knn_static", "knn_dyn", "shell_any (ref)",
         "jerk_t", "jerk_r", "n_guided", "guid_s_per_seg"]
    fm = lambda v: f"{v:.4f}" if isinstance(v, float) else ("-" if v is None else str(v))
    os.makedirs(f"{W}/res", exist_ok=True); json.dump(rows, open(f"{W}/res/rows_full.json", "w"), indent=1)
    out = a.out
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(H)
        for m, r in rows:
            w.writerow([m] + [fm(r.get({"shell_any (ref)": "shell_any", "guid_s_per_seg": "g_s_per_seg"}.get(k, k))) for k in H[1:]])
        for m in ([] if a.ext else ("E.T.", "E.T. (trained on CineSync)", "GenDoP (Text + RGB-D) (released)", "WorldDirector (train on WorldTraj, 4D points)", "Static camera", "GT camera")):
            x = S[m]; w.writerow([m] + [x.get(k, "-") for k in H[1:14]] + ["-", "-", "-", "-"])
    print(open(out).read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage"); ap.add_argument("--jobs", default=""); ap.add_argument("--gpus", default="4"); ap.add_argument("--need", type=int, default=30000)
    ap.add_argument("--gpu", default="4"); ap.add_argument("--sw", type=int, default=8); ap.add_argument("--stages", default="split,clatr,traj,scene,table")
    ap.add_argument("--tags", default="repro"); ap.add_argument("--out", default=f"{R}/results/20261108_main_table/steering_v6_full.csv"); ap.add_argument("--fallback", default="S0"); ap.add_argument("--batch", default=""); ap.add_argument("--ext", type=int, default=0); ap.add_argument("--arms_sel", default="")
    a = ap.parse_args(); assert all(g in "012345" for g in (a.gpus + "," + a.gpu).split(",")), "GPU 0-5 only"
    a_gpu, a_sw = a.gpu, a.sw
    for st in a.stage.split(","):
        globals()[st](a)
