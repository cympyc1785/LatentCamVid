"""(GJ3) 이 코드가 답하는 질문: guidance 기본 J3_3x_w31_v18 (normalized one-step + joint_acc reg 3 개) 을 v6 test 6,027 · TRUMANS trackh01 10,914 전량에 걸면
SOTA 표 열 (FD·Coverage·CLaTr·CLaTr-Tag·F1·SiF rate/frac/visible·ESDF all/static/dyn (+TRUMANS mesh SiF·mesh 충돌)) + 떨림 (jerk) + dC/S 가 main 대비 어떻게 되나?
사용자 11-13 확정 "guidance 기본 = J3_3x_w31_v18". 설정 원본 = tmp/r1003b/C/J3_3x_w31_v18__oc/seed42/config.yaml (oc: λ_f 0.1 frame_box 0.8 track_root · 공통 λ_wacc 3.1 λ_vacc 1.8,
w 2.4267, mpgd norm iters 1 k 25 esdf+dyn clear_r 1.1 dyn_clear 1.1). 생성 = camera_generation/pipelines/r893/infer.sh (R969 RUN · last.pth · seed 42 · --noise-per-entry, R1003b 와 같은 호출).
oc/free 분할 = v6: tmp/r969/entries_oc_v6.txt · TRUMANS: tmp/r970/entries_oc_truall.txt (R1000/R1003b 와 같은 분할 규칙).
채점 = v6: tmp/r960 score·boxsif·tagclatr (r878 · box_sif · r931) + inview 조각 / TRUMANS: tmp/r1002 tscore (r878 mesh 1 · box_sif · scene_score mesh SiF · r931 tag_dir r990) + inview 조각.
TRUMANS GT = ptworld (pan/tilt 751 ref = tmp/trupt/ref_ptworld). v6 대조 = R969 base_full (같은 x_T, 채점 = tmp/r969/score_full · boxsif_full 재사용, tag·inview 만 새로).
단계 (--stage 쉼표, --data v6|tru):
  prep      : 목록 (shard seglist) · gcache 빠진 scene 목록
  gcache    : collision_guidance.py build (빠진 scene 만, CPU)
  infer     : --part oc|free --shard i  (gpuq job, {GPU})
  combine   : shard → eval/gj3_J3_<data> 링크 (비유한 포즈는 대체: v6 = R969 base, tru = R970 Ours), v6 는 eval/gj3_base_npe_v6 도
  score     : v6 = r960 score,boxsif,tagclatr / tru = r1002 tscore score,boxsif,meshsif,tagclatr
  inviewq   : SiF visible 조각을 gpuq 에 (id gj3_inv_<data>_<i>)
  enqueue   : 이 드라이버 단계들을 gpuq job 으로 (의존 = done 파일 대기)
  table     : results/20261113_guidance_j3_official/{v6,TRUMANS}_pct.csv + config.json
  unlink    : 이 작업이 만든 채점 symlink 삭제 (실파일 안 건드림)"""
import argparse, csv, glob, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/latentcam/scripts/eval"); import evsrc as _E   # [11-14] 기본 = 매니페스트 (LCV_NOLINK=0 이면 예전 symlink)
R = "/data1/cympyc1785/LatentCamVid"; W = f"{R}/tmp/gj3"; R3 = f"{R}/tmp/r893"; W9 = f"{R}/tmp/r969"; Q = f"{R}/tmp/gpuq"
sys.path.insert(0, f"{R}/camera_generation/pipelines/r969"); import run969 as R969   # [11-14] 승격본 (W9 = tmp/r969 는 데이터 폴더)   # noqa: E402  (정의만: RUN · CK · COMMON · FR · PL · PV · DS · C)
PL, PV, DS, C6, RUN, CK = R969.PL, R969.PV, R969.DS, R969.C, R969.RUN, R969.CK
# [R1041] 다른 run 에 J3 를 걸 때 (예 pc4d ablation): GJ3_RUN = results run 이름, GJ3_WORK = 작업 폴더 (main 의 tmp/gj3 를 안 덮게). 둘 다 없으면 예전 그대로.
RUN = os.environ.get("GJ3_RUN", RUN); W = os.environ.get("GJ3_WORK", W)
LC = f"{R}/camera_generation/latentcam"; OUT = f"{R}/results/20261113_guidance_j3_official"
SEG = {"v6": f"{C6}/seg_list_dynpose_test_v6.txt", "tru": f"{C6}/seg_list_dynpose_test_truall_trackh01.txt"}
OCF = {"v6": f"{W9}/entries_oc_v6.txt", "tru": f"{R}/tmp/r970/entries_oc_truall.txt"}
NSH = {"v6": 4, "tru": 6}   # part 당 shard 수 (v6 ~750 · tru ~900 세그/job, 사용자 11-13 "샤드 병렬")
JA = {**R969.COMMON, "mode": "mpgd", "opt": "norm", "iters": 1, "w": 2.4267, "k": 25, "norm_reg": "joint_acc", "lam_wacc": 3.1, "lam_vacc": 1.8}
CFG = {"oc": {**JA, "lam_f": 0.1, **R969.FR}, "free": dict(JA)}   # = camera_generation/pipelines/r1000/run.py R1003b SPLIT["J3_3x_w31_v18"]
EV_TRU_OURS = f"{LC}/eval_my/{RUN}__last__seed42__truall_vlm"; REF_PTW = f"{R}/tmp/trupt/ref_ptworld/test"
EV_V6_OURS = f"{LC}/eval_my/{RUN}__last__seed42__v6full_vlm"
ARM = {"v6": "gj3_J3_v6", "tru": "gj3_J3_tru"}; BASE_V6 = "gj3_base_npe_v6"
GJOB = "gpus"


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + str(m); print(m, flush=True); open(f"{W}/run.out", "a").write(m + "\n")


def ent(s):
    _, v, k = s.split("/"); return f"dynpose_{v}_{k}"


def segs(d):
    return [l.strip() for l in open(SEG[d]) if l.strip()]


def shard_file(d, part, i):
    return f"{W}/sl/{d}_{part}_s{i}.txt"


def cdir(d, part, i):
    sd = getattr(a, "seed", 42) if a is not None else 42   # [11-14] multi-seed post: seed≠42 는 C/ms<s>/ 아래 (seed-42 폴더 안 덮음)
    return f"{W}/C/{d}_{part}_s{i}" if sd == 42 else f"{W}/C/ms{sd}/{d}_{part}_s{i}"


def prep(a):
    os.makedirs(f"{W}/sl", exist_ok=True); oc = set(open(OCF[a.data]).read().split()); ss = segs(a.data)
    for part in ("oc", "free"):
        sel = [s for s in ss if (ent(s) in oc) == (part == "oc")]
        for i in range(NSH[a.data]):
            open(shard_file(a.data, part, i), "w").write("\n".join(sel[i::NSH[a.data]]) + "\n")
        log(f"prep {a.data} {part} {len(sel)} → {NSH[a.data]} shard")
    vids = sorted({s.split("/")[1] for s in ss}); miss = [v for v in vids if not os.path.isfile(f"{R3}/gcache/{v}.npz")]
    open(f"{W}/gcache_missing_{a.data}.txt", "w").write("".join(f"dynpose_{v}_0\n" for v in miss))
    log(f"prep {a.data} scenes {len(vids)} gcache missing {len(miss)}")


def gcache(a):   # v6 · tru 빠진 scene 을 한 번에 (build_status.json 은 r893/gcache 공용 파일이라 실행 전 사본을 남기고, 끝나면 이 실행 것을 tmp/gj3 에 복사)
    ents = []
    for d in ("v6", "tru"):
        ents += open(f"{W}/gcache_missing_{d}.txt").read().split()
    ents = ents[: a.limit or None]; f = f"{W}/gcache_missing_all{'_head%d' % a.limit if a.limit else ''}.txt"; open(f, "w").write("\n".join(ents) + "\n")
    bs = f"{R3}/gcache/build_status.json"
    if os.path.isfile(bs) and not os.path.isfile(f"{W}/build_status_before.json"):
        open(f"{W}/build_status_before.json", "w").write(open(bs).read())
    rc = subprocess.call([PV, "-u", f"{LC}/utils/collision_guidance.py", "build", "--entries", f, "--out", f"{R3}/gcache", "--workers", str(a.workers)],
                         cwd=LC, stdout=open(f"{W}/logs/gcache.log", "a"), stderr=subprocess.STDOUT)
    st = json.load(open(bs)); open(f"{W}/gcache_status{'_head' if a.limit else ''}.json", "w").write(json.dumps(st, indent=0))
    bad = {k: v for k, v in st.items() if v.startswith("error")}
    log(f"gcache rc={rc} n={len(st)} error={len(bad)} {list(bad.items())[:3]}")
    if rc:
        sys.exit(rc)


def infer(a):
    sl = os.path.abspath(a.seglist or shard_file(a.data, a.part, a.shard)); out = os.path.abspath(a.out or cdir(a.data, a.part, a.shard)); d = f"{out}/seed{a.seed}"   # infer.sh 가 cd 하므로 절대 경로
    if os.path.isfile(f"{d}/test_valid.txt") and not a.out:
        log(f"skip {out} (있음)"); return
    miss = sorted({s.split("/")[1] for s in open(sl).read().split()} - {os.path.basename(p)[:-4] for p in glob.glob(f"{R3}/gcache/*.npz")})
    gs = f"{W}/gcache_status.json"; err = {k for k, v in (json.load(open(gs)) if os.path.isfile(gs) else {}).items() if v.startswith("error")}
    if set(miss) - err:   # gcache 없이 돌면 guidance 가 조용히 꺼진다 → 의존 실패 (rc 4 = 배정기 auto-retry). build 오류 scene 은 기록만 하고 진행 (그 scene 은 guidance 없음)
        log(f"infer {out} gcache 없음 {len(set(miss) - err)} 예 {sorted(set(miss) - err)[:3]}"); sys.exit(4)
    if miss:
        log(f"infer {out} gcache build 오류 scene {len(miss)} (guidance 꺼진 채 생성) {miss[:3]}")
    sets = ["--ckpt", CK, "--noise-per-entry", "--set", f"test_seg_list={sl}"] + (["--batch-size", str(a.batch)] if a.batch else [])   # [11-13] 사용자 "batch 메모리 허용하는 만큼"
    for k, v in CFG[a.part].items():
        sets += ["--set", f"collision_guidance_{k}={v}"]
    os.makedirs(out, exist_ok=True); t0 = time.time(); log(f"infer {out} gpu{a.gpu} n={len(open(sl).read().split())}")
    rc = subprocess.call(["bash", f"{R3}/infer.sh", a.gpu, out + "/seed{seed}", str(a.seed), *sets], env={**os.environ, "RUN": RUN},
                         stdout=open(f"{W}/logs/infer_{os.path.basename(out)}.log", "w"), stderr=subprocess.STDOUT)
    wall = time.time() - t0; ok = os.path.isfile(f"{d}/test_valid.txt")
    json.dump({"out": out, "gpu": a.gpu, "wall": round(wall, 1), "rc": rc, "end": time.ctime()}, open(f"{out}/timing.json", "w"))
    log(f"infer {out} rc={rc} wall={wall:.0f}s n={len(open(f'{d}/test_valid.txt').read().split()) if ok else 0}")
    sys.exit(0 if (rc == 0 and ok) else (rc or 1))


def link_dir(o, src_of, names, ref_of=None):   # R969 link_dir 와 같은 형식 + ref 만 다른 곳 (ptworld) 허용
    os.makedirs(f"{o}/test", exist_ok=True)
    for n in names:
        for suf in ("_transforms_pred.json", "_transforms_ref.json", "_caption.json"):
            s = (ref_of(n) if (ref_of and suf == "_transforms_ref.json") else None) or os.path.realpath(f"{src_of(n)}/test/{n}{suf}")
            q = f"{o}/test/{n}{suf}"
            if _E.nolink():
                _E.put(o, n, suf, s); continue
            if os.path.lexists(q):
                if os.path.realpath(q) == s:
                    continue
                os.remove(q)
            os.symlink(s, q)
    if _E.nolink():
        _E.flush(o, names); return
    open(f"{o}/test_valid.txt", "w").write("\n".join(names) + "\n")


def _P(dd, n):
    return np.array([f["transform_matrix"] for f in json.load(open(f"{dd}/test/{n}_transforms_pred.json"))["frames"]], float)


def _base_src(d):   # 대조 (비유한 대체 · path10x · dC 기준): v6 = R969 base shard 실파일, tru = R970 Ours truall
    if d == "v6" and os.environ.get("GJ3_RUN"):   # [R1041] 다른 run: 그 run 의 seed42 v6 eval 이 대조·NaN 대체
        return {n: EV_V6_OURS for n in map(ent, segs("v6"))}
    if d == "v6":
        m = {}
        for p in glob.glob(f"{W9}/base/s*/seed42/test_valid.txt"):
            m.update({n: os.path.dirname(p) for n in open(p).read().split()})
        return m
    return {n: EV_TRU_OURS for n in map(ent, segs("tru"))}


def combine(a):
    d = a.data; src = {}
    for part in ("oc", "free"):
        for i in range(NSH[d]):
            q = f"{cdir(d, part, i)}/seed{a.seed}"
            if os.path.isfile(f"{q}/test_valid.txt"):
                src.update({n: q for n in open(f"{q}/test_valid.txt").read().split()})
    names = [n for n in map(ent, segs(d)) if n in src]; bad, p10 = [], []
    base = _base_src(d) if a.seed == 42 else {n: (f"{R}/tmp/ms5/tru/ours/s{a.seed}/eval" if d == "tru" else f"{R}/tmp/ms5/ours/s{a.seed}/eval") for n in names}   # [11-14] seed≠42: 대조·NaN 대체 = 같은 seed 의 ms5 Ours 생성 결과 (tru = ms5 xset tru 폴더)
    for n in names:
        P = _P(src[n], n)
        if not np.isfinite(P).all():
            bad.append(n); src[n] = base[n]; continue
        L = lambda M: float(np.linalg.norm(np.diff(M[:, :3, 3], axis=0), axis=1).sum())
        if n in base and L(P) > 10 * max(L(_P(base[n], n)), 1e-6):
            p10.append(n)
    ref = (lambda n: f"{REF_PTW}/{n}_transforms_ref.json" if os.path.isfile(f"{REF_PTW}/{n}_transforms_ref.json") else None) if d == "tru" else None
    arm_dir = f"{W}/eval/{ARM[d]}" + ("" if a.seed == 42 else f"_ms{a.seed}")
    link_dir(arm_dir, src.get, names, ref)
    if d == "v6" and a.seed == 42:
        bn = [n for n in map(ent, segs("v6")) if n in base]; link_dir(f"{W}/eval/{BASE_V6}", base.get, bn)
    r = {"data": d, "segs": len(segs(d)), "valid": len(names), "missing": len(segs(d)) - len(names), "nan_fallback": bad, "path10x": p10,
         "ptworld_refs": sum(os.path.isfile(f"{REF_PTW}/{n}_transforms_ref.json") for n in names) if d == "tru" else 0}
    json.dump(r, open(f"{W}/combine_{d}" + ("" if a.seed == 42 else f"_ms{a.seed}") + ".json", "w"), indent=1)
    log(f"combine {d} valid {len(names)}/{len(segs(d))} nan {len(bad)} path10x {len(p10)} ptw {r['ptworld_refs']}")
    if r["missing"] > a.allow_missing:
        sys.exit(1)


def score(a):
    os.makedirs(f"{W}/logs", exist_ok=True)
    if a.data == "v6":
        sys.path.insert(0, f"{R}/camera_generation/pipelines/r960"); import run as R960   # noqa: E402
        R960.L = W; R960.SFX = "_v6"; arms = {ARM["v6"]: f"{W}/eval/{ARM['v6']}"}
        for st in a.tsteps.split(","):
            R960.ARMS = {**arms, BASE_V6: f"{W}/eval/{BASE_V6}"} if st == "tagclatr" else arms   # base 는 R969 score_full·boxsif_full 재사용, tag 만 새로
            if st == "boxsif":   # R969 boxsif 와 같은 entries (v6 oc)
                af = f"{W}/arms_box_v6.txt"; open(af, "w").write("".join(f"{k}={v}\n" for k, v in arms.items()))
                R960.sh("boxsif_v6", [PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", OCF["v6"], "--out", f"{W}/boxsif_v6", "--workers", "16"], cwd=DS)
            else:
                getattr(R960, st)(a)
    else:
        sys.path.insert(0, f"{R}/camera_generation/pipelines/r1002"); import run as R1002   # noqa: E402
        R1002.L = W; a.src = "llm"; a.pilot = 0; R1002.set_data(argparse.Namespace(data="tru"))
        R1002.ARM.clear(); R1002.ARM["j3"] = ARM["tru"]; a.arms = "j3"; a.sfx_extra = "_tru"
        R1002.tscore(a)


def inviewq(a):
    d = a.data; n = a.chunks; jobs = []
    if d == "v6":
        ents = open(f"{R}/tmp/r948/ent_inv_all.txt").read().split(); arms = [ARM["v6"], BASE_V6]
        extra = ["--ref_eval_dir", [l.split("=", 1)[1].strip() for l in open(f"{R}/tmp/r878/arms.txt") if l.startswith("ndTSG@vlm=")][-1]]
    else:
        keep = set(map(ent, segs("tru"))); ents = [e for e in open(OCF["tru"]).read().split() if e in keep]; arms = [ARM["tru"]]
        extra = ["--tru", "1", "--cloud_source", "memory", "--graph_root", f"{DS}/out_trumans", "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite", "--ref_eval_dir", EV_TRU_OURS]
    os.makedirs(f"{W}/inv_{d}", exist_ok=True)
    for i in range(n):
        ef = f"{W}/inv_{d}/ents_{i}.txt"; open(ef, "w").write("\n".join(ents[i::n]) + "\n")
        cmd = " ".join([PV, "eval/subject_inview.py", *sum([["--arm", f"{x}={W}/eval/{x}"] for x in arms], []), *extra, "--entries", ef, "--out", f"{W}/inv_{d}/c{i}",
                        "--gpu", "{GPU}", "--workers", "2", "--threads", "4"])
        jobs.append(dict(id=f"gj3_inv_{d}_{i}", cmd=f"OMP_NUM_THREADS=4 {cmd}", mem_gb=28, gpus=a.gpus, prio=16, train=False, cwd=DS, desc=f"GJ3 SiF visible {d} 조각 {i}/{n}"))
    qadd(jobs); log(f"inviewq {d} {len(ents)} entries × {len(arms)} arm → {n} job")


def qadd(jobs):
    have = {json.loads(l)["id"] for l in open(f"{Q}/queue.jsonl") if l.strip() and not l.startswith("#")}
    with open(f"{Q}/queue.jsonl", "a") as f:
        for j in jobs:
            if j["id"] in have:
                log(f"qadd skip {j['id']} (이미 있음)"); continue
            f.write(json.dumps(j, ensure_ascii=False) + "\n")


def waitcmd(ids, hours=30):   # cs600 job 과 같은 의존 대기: done/<id> 가 모두 생길 때까지, 하나라도 rc!=0 이면 exit 4 (배정기 auto-retry)
    return " && ".join(f"t=0; until [ -f {Q}/done/{i} ]; do sleep 60; t=$((t+1)); [ $t -gt {hours * 60} ] && exit 3; done; [ \"$(cat {Q}/done/{i})\" = 0 ] || exit 4" for i in ids)


def enqueue(a):
    P = f"{PV} -u {W}/run.py"; d = a.data; jobs = []; gid = "gj3_gcache"
    if a.gcache_job:   # 0 = gcache 를 이미 구움 (screen gj3_gcache) → 생성 job 은 대기 없이, 시작 때 빠진 scene 검사만
        jobs.append(dict(id=gid, cmd=f"{P} --stage gcache --workers {a.workers}", mem_gb=1, gpus=a.gpus, prio=16, train=False, cwd=R, desc="GJ3 v6+tru gcache (CPU)"))
    inf = []
    for part in ("oc", "free"):
        for i in range(NSH[d]):
            j = f"gj3_infer_{d}_{part}_s{i}"; inf.append(j)
            jobs.append(dict(id=j, cmd=(f"{waitcmd([gid], 6)} && " if a.gcache_job else "") + f"{P} --stage infer --data {d} --part {part} --shard {i} --gpu {{GPU}} --batch {a.batch}", mem_gb=a.mem, gpus=a.gpus, prio=16,
                             train=False, cwd=R, desc=f"GJ3 J3 생성 {d} {part} s{i}"))
    jobs.append(dict(id=f"gj3_combine_{d}", cmd=f"{waitcmd(inf)} && {P} --stage combine,inviewq --data {d} --gpus {a.gpus}", mem_gb=1, gpus=a.gpus, prio=16, train=False, cwd=R,
                     desc=f"GJ3 {d} 합치기 + SiF visible 조각 등록"))
    jobs.append(dict(id=f"gj3_score_{d}", cmd=f"{waitcmd([f'gj3_combine_{d}'])} && {P} --stage score --data {d} --gpu {{GPU}}", mem_gb=24, gpus=a.gpus, prio=16, train=False, cwd=R,
                     desc=f"GJ3 {d} 채점"))
    qadd(jobs); log(f"enqueue {d} {[j['id'] for j in jobs]}")


# ---------------------------------------------------------------- 표
def _M(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]; return (float(np.mean(xs)) if xs else None), len(xs)


def _inv(d, arm):
    V = {}
    for rf in sorted(glob.glob(f"{W}/inv_{d}/c*/rows.csv")):
        for r in csv.DictReader(open(rf)):
            if r["arm"] == arm and r["inview_mean"] not in ("", "None"):
                V.setdefault(r["name"], float(r["inview_mean"]))
    return V


def _jerk(pe, lab, keep):
    rows = [r for r in csv.DictReader(open(pe)) if r["arm"] == lab and r["entry"] in keep] if os.path.isfile(pe) else []
    f = lambda k: _M([float(r[k]) for r in rows if r.get(k) not in (None, "", "nan")])
    return f("jerk_t"), f("jerk_r")


_SC = {}


def _dC(d, names):
    base = _base_src(d); da = f"{W}/eval/{ARM[d]}"; v = []
    for n in names:
        if n not in base:
            continue
        vid = n[len("dynpose_"):].rsplit("_", 1)[0]
        if vid not in _SC:
            _SC[vid] = float(np.load(f"{R3}/gcache/{vid}.npz")["S"]) if os.path.isfile(f"{R3}/gcache/{vid}.npz") else None
        A, B = _P(da, n)[:, :3, 3], _P(base[n], n)[:, :3, 3]
        if _SC[vid] and A.shape == B.shape:
            v.append(float(np.linalg.norm(A - B, axis=1).mean()) / _SC[vid])
    return _M(v)


def table(a):
    os.makedirs(OUT, exist_ok=True); f4 = lambda v: "-" if v is None else f"{float(v):.4f}"; pc = lambda v: "-" if v in (None, "") else f"{100 * float(v):.2f}"
    tg = lambda nm: (lambda p: list(json.load(open(p)).values())[0]["clatr/clatr_score"] if os.path.isfile(p) else None)(f"{R}/tmp/r931/clatr/tag__{nm}@tag.json")
    cb = json.load(open(f"{W}/combine_{a.data}.json")) if os.path.isfile(f"{W}/combine_{a.data}.json") else {}
    if a.data == "v6":
        keep = set(map(ent, segs("v6"))); H = ["model", "n", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF rate", "SiF frac", "SiF visible", "ESDF all", "ESDF static", "ESDF dyn",
                                             "jerk_t", "jerk_r", "jerk_n", "dC/S", "dC_n", "nan_fallback", "path10x"]
        out = [H]; ns = {}
        old = {r["model"]: r for r in csv.DictReader(open(f"{R}/results/20261108_main_table/sota_compare_v6test_v9_tagllm_pct.csv"))}
        o = old["Ours (T+S+G)"]; jt, jr = _jerk(f"{R}/tmp/r878/score_all/v6/traj/ndTSG@vlm/per_entry.csv", "ndTSG@vlm", keep)
        out.append(["Ours (T+S+G) main [official table]", "6027"] + [o[h] for h in H[2:13]] + [f4(jt[0]), f4(jr[0]), str(jt[1]), "-", "-", "-", "-"])
        for lab, nm, tsv, bx, pe in (("Ours npe, no guidance [R969 base, same x_T]", BASE_V6, f"{W9}/score_full/res/table.tsv", (f"{W9}/boxsif_full/summary.json", "base"), f"{W9}/score_full/v6/traj/base@vlm/per_entry.csv"),
                                      ("Ours + J3 guidance", ARM["v6"], f"{W}/res_v6/table.tsv", (f"{W}/boxsif_v6/summary.json", ARM["v6"]), f"{W}/score_v6/v6/traj/{ARM['v6']}@vlm/per_entry.csv")):
            if not os.path.isfile(tsv):
                log(f"table v6 {lab} 없음 {tsv}"); continue
            lb = "base" if nm == BASE_V6 else nm
            t = next(r for r in csv.DictReader(open(tsv), delimiter="\t") if r["arm"].split("@")[0] == lb and r["part"] == "v6")
            b = json.load(open(bx[0]))["summary"][bx[1]]; b = b.get("v6", b.get("all")); V = _inv("v6", nm); jt, jr = _jerk(pe, f"{lb}@vlm", keep)
            dc = _dC("v6", sorted(keep)) if nm != BASE_V6 else (0.0, len(keep))
            out.append([lab, t["n_eval"], f4(t["v6vlm:fcd"]), f4(t["v6vlm:coverage"]), f4(t["v6vlm:clatr_score"]), f4(tg(nm)), f4(t["v6vlm:cap_F"]),
                        pc(b["sif_rate_b80"]), pc(b["sif_frac_b80"]), pc(_M(list(V.values()))[0]), pc(t["esdf:coll_any"]), pc(t["esdf:coll_static_any"]), pc(t["esdf:coll_dyn_any"]),
                        f4(jt[0]), f4(jr[0]), str(jt[1]), f4(dc[0]), str(dc[1]), str(len(cb.get("nan_fallback", []))) if nm != BASE_V6 else "-", str(len(cb.get("path10x", []))) if nm != BASE_V6 else "-"])
            ns[lab] = dict(clatr=t["n_eval"], esdf=t["esdf:n"], box=b.get("n"), inview=len(V), jerk=jt[1], dC=dc[1])
        fn = f"{OUT}/v6_pct.csv"
    else:
        keep = set(map(ent, segs("tru")))
        old = {r["model"]: r for r in csv.DictReader(open(f"{R}/results/20261108_main_table/sota_compare_TRUMANS_ptworld_trackh01_pct.tsv"), delimiter="\t")}
        H0 = list(old["GT"].keys()); H = H0 + ["jerk_t", "jerk_r", "jerk_n", "dC/S (vs R970 Ours, x_T 다름)", "dC_n", "nan_fallback", "path10x"]; out = [H]; ns = {}
        jt, jr = _jerk(f"{R}/tmp/r970/score/tru/traj/ours_truall@vlm/per_entry.csv", "ours_truall@vlm", keep)
        out.append([old["Ours (T+S+G)"][h] for h in H0] + [f4(jt[0]), f4(jr[0]), str(jt[1]), "-", "-", "-", "-"]); out[-1][0] = "Ours (T+S+G) main [official table]"
        Wt = f"{W}/tscore_tru"; nm = ARM["tru"]
        if os.path.isfile(f"{Wt}/res/table.tsv"):
            rr = list(csv.DictReader(open(f"{Wt}/res/table.tsv"), delimiter="\t"))
            T = next(r for r in rr if r["arm"].split("@")[0] == nm and r["part"] == "tru"); Tm = next(r for r in rr if r["arm"].split("@")[0] == nm and r["part"] == "tru_mesh")
            B = [r for r in csv.DictReader(open(f"{Wt}/boxsif/rows.csv")) if r["arm"] == nm and r["name"] in keep]
            Ms = [r for r in json.load(open(f"{Wt}/meshsif/sifmesh/chunk_all.json"))["rows"] if r["arm"] == f"{nm}@vlm" and r["name"] in keep]
            V = {k: v for k, v in _inv("tru", nm).items() if k in keep}
            pcf = f"{R}/tmp/r931/ev/tru_{nm}@tag/preds_pcf.csv"
            ct = _M([float(r["captions/score"]) for r in csv.DictReader(open(pcf)) if r["filename"][5:-len("_transforms_ref.")] in keep])[0] if os.path.isfile(pcf) else None
            jt, jr = _jerk(f"{Wt}/score/tru/traj/{nm}@vlm/per_entry.csv", f"{nm}@vlm", keep); dc = _dC("tru", sorted(keep))
            out.append(["Ours + J3 guidance", T["n_eval"], f4(T["v6vlm:fcd"]), f4(T["v6vlm:coverage"]), f4(T["v6vlm:clatr_score"]), f4(ct), f4(T["v6vlm:cap_F"]),
                        pc(_M([float(x["sif_rate_b80"]) for x in B])[0]), pc(_M([float(x["sif_frac_b80"]) for x in B])[0]), pc(_M(list(V.values()))[0]),
                        pc(_M([float(x["sif_rate_b80"]) for x in Ms])[0]), pc(_M([float(x["sif_frac_b80"]) for x in Ms])[0]),
                        pc(_M([float(x["sif_visible_mesh"]) for x in Ms if "sif_visible_mesh" in x])[0]),
                        pc(T["esdf:coll_any"]), pc(T["esdf:coll_static_any"]), pc(T["esdf:coll_dyn_any"]), pc(Tm["mesh:coll_any"]), pc(Tm["mesh:coll_static_any"]), pc(Tm["mesh:coll_dyn_any"]),
                        f4(jt[0]), f4(jr[0]), str(jt[1]), f4(dc[0]), str(dc[1]), str(len(cb.get("nan_fallback", []))), str(len(cb.get("path10x", [])))])
            ns["J3"] = dict(clatr=T["n_eval"], box=len(B), mesh=len(Ms), inview=len(V), jerk=jt[1], dC=dc[1])
        out.append([old["GT"][h] for h in H0] + ["-"] * 7)
        fn = f"{OUT}/TRUMANS_pct.csv"
    csv.writer(open(fn, "w", newline="", encoding="utf-8")).writerows(out)
    cfgp = f"{OUT}/config.json"; c = json.load(open(cfgp)) if os.path.isfile(cfgp) else {}
    c.update({"guidance": "J3_3x_w31_v18", "cfg_oc": CFG["oc"], "cfg_free": CFG["free"], "run": RUN, "ckpt": CK, "seed": 42, "noise_per_entry": True, "infer": f"{R3}/infer.sh",
              "oc_split": OCF, "seg_list": SEG, "driver": f"{W}/run.py", f"n_{a.data}": ns, f"combine_{a.data}": {k: (len(v) if isinstance(v, list) else v) for k, v in cb.items()}})
    json.dump(c, open(cfgp, "w"), indent=1, ensure_ascii=False); log(f"table → {fn}"); [log(",".join(map(str, r))) for r in out]


def unlink(a):   # 채점 symlink 만 (eval/ · score 작업 폴더 · inview). 실파일 안 건드림
    n = 0
    for root in [f"{W}/eval", f"{W}/score_v6", f"{W}/tscore_tru", f"{W}/inv_v6", f"{W}/inv_tru"] + glob.glob(f"{R}/tmp/r931/ev/*gj3_*"):
        for dp, dn, fn in os.walk(root):
            for f in fn + dn:
                q = os.path.join(dp, f)
                if os.path.islink(q):
                    os.remove(q); n += 1
    log(f"unlink {n} links")


# ---------------------------------------------------------------- [11-13] rc / cs (ReCamMaster x600 relab · CineScene x600 n600) — 단계 이름 x* (v6·tru 단계는 그대로)
# 사용자 11-13 "Ours + latent J3 guidance 를 ReCamMaster (x600 relab) · CineScene (x600 = n600) 에".
# 생성 = 원래 Ours 행 (eval_my/<set>/ours_s42) 의 eval_meta argv 그대로 (--sample-seed 42, batch 8, noise-per-entry 없음 = 같은 목록·같은 순서면 같은 x_T)
#        + guidance --set (J3 oc 설정, cache = gcache_rccs, track_root = trk_<set> : target_track_oc.npz → corpus target_track_oc_relab.npz 링크 = Ours 조건과 같은 aim).
#        oc/free 를 나누지 않는다: framing 항은 track 이 valid (look_at) 인 표본만 (subject_tracks None → 0) 이라 free 설정과 같고, 목록을 나누면 배치가 달라져 x_T 가 바뀐다.
#        게이트 = 그 스텝 x0 의 E>0 표본만 → 충돌 세그만 guidance, 나머지는 Ours 와 같은 궤적 (xcombine 이 dC 로 확인).
#        cs = 원래 두 실행 (541 = 600 목록에서 fill_new 뺀 순서 · fill 59 = work/fill_new.txt) 을 그대로 두 번.
# 채점 = camera_generation/pipelines/etss300/run.py rc/cs 경로 (SG_ · oc_names · clatr_score_dir · scene_score esdf · box_sif *_oc_relab · tagclatr · subject_inview) 와 같은 명령.
XB = {"rc": "/data1/cympyc1785/data/r998_rc_first49_x600", "cs": "/data1/cympyc1785/data/cs_first49_x600"}
XTAG = {"rc": "", "cs": "_n600"}                         # = etss300 --tagx (cs600 job 과 같음)
XPRE = {"rc": "rx6r_gj3", "cs": "cs6n600_gj3"}          # tagclatr 이름 (기존 캐시와 안 겹치게)
XTAB = {"rc": f"{R}/results/20261112_recam_r998_rc_first49_x600/recam_sota_compare_pct.csv",
        "cs": f"{R}/results/20261113_recam_cs_first49_x600_n600/recam_sota_compare_pct.csv"}
XNAME = {"rc": "recam_x600_relab", "cs": "cinescene_x600_n600"}
XRUNS = {"rc": ["all"], "cs": ["541", "fill"]}
for _d, _b, _p in (("csx", "cs_first49_x1000_add", "csx_gj3"), ("rcx", "rc_first49_x1050_add", "rcx_gj3"), ("csx2", "cs_first49_x2100_add", "csx2_gj3"), ("rcx2", "rc_first49_x2100_all", "rcx2_gj3"), ("cxk", "cx1k_first49", "cxk_gj3")):   # [R1030] 확장분 세트 (새 장면만, 한 실행)
    XB[_d] = f"/data1/cympyc1785/data/{_b}"; XTAG[_d] = ""; XPRE[_d] = _p; XTAB[_d] = ""; XNAME[_d] = f"{_d}_x1050add"; XRUNS[_d] = ["all"]
GC_X = f"{W}/gcache_rccs"; ESDF_X = f"{W}/esdf_rccs"; TRACK_X, BOX_X = "target_track_oc_relab.npz", "subject_box_oc_relab.npz"
XJ = {"gcache": "gj3x_gcache"}
PVG = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"


def _load(name, path):   # = camera_generation/pipelines/ms5/run.py _load (__main__ 블록 제외)
    import importlib.util
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    exec(compile(open(path).read().split('\nif __name__ == "__main__":')[0], path, "exec"), m.__dict__); return m


def xsg(d, gpu="0"):
    """camera_generation/pipelines/etss300/run.py 의 SG_ (rc = r998 _sg variant relab · cs = cinescene _install_sg label_src relabel2) 를 그대로 — 경로·names·oc_names 출처."""
    ES = _load("etss300", f"{R}/camera_generation/pipelines/etss300/run.py"); ES.a = argparse.Namespace(set=d, gpu=gpu, tagx=XTAG[d], limit=0, inv_chunks=2); ES.log = lambda m: log(f"[{d}] {m}")
    return ES, ES.SG_()


def xsl(d, run):
    return f"{W}/sl/{d}_{run}.txt"


def xprep(a):
    """시드 목록 (원래 Ours 실행과 같은 순서) · track 링크 트리 · gcache 빠진 scene 목록."""
    d = a.data; B = XB[d]; os.makedirs(f"{W}/sl", exist_ok=True)
    L = [l.strip() for l in open(f"{B}/corpus/seg_list_dynpose_test.txt") if l.strip()]
    if d in ("rc", "csx", "rcx", "csx2", "rcx2", "cxk"):   # [R1030] csx·rcx = 한 실행 (rc 와 같음)
        open(xsl(d, "all"), "w").write("\n".join(L) + "\n")
    else:
        F = [l.strip() for l in open(f"{B}/work/fill_new.txt") if l.strip()]; Fs = set(F); old = [x for x in L if x not in Fs]
        v541 = f"{LC}/eval_my/cs_first49_x600/ours_s42/test_valid_541.txt"
        ref = set(open(v541).read().split()) if os.path.isfile(v541) else set(open(f"{LC}/eval_my/cs_first49_x600/ours_s42/test_valid.txt").read().split())
        assert len(old) == 541 and {ent(x) for x in old} == ref, (len(old), len({ent(x) for x in old} ^ ref))
        open(xsl(d, "541"), "w").write("\n".join(old) + "\n"); open(xsl(d, "fill"), "w").write("\n".join(F) + "\n")
    vids = sorted({x.split("/")[1] for x in L}); nt = 0
    for v in vids:
        q = f"{W}/trk_{d}/{v}/da3/target_track_oc.npz"; s = f"{B}/corpus/dynpose/{v}/da3/{TRACK_X}"
        if os.path.isfile(s) and not os.path.lexists(q):
            os.makedirs(os.path.dirname(q), exist_ok=True); os.symlink(s, q); nt += 1
    miss = [v for v in vids if not os.path.isfile(f"{GC_X}/{v}.npz")]
    open(f"{W}/gcache_missing_{d}.txt", "w").write("".join(f"dynpose_{v}_0\n" for v in miss)); open(f"{W}/vids_{d}.txt", "w").write("\n".join(vids) + "\n")
    log(f"xprep {d} segs {len(L)} runs {XRUNS[d]} scenes {len(vids)} trk 링크 새로 {nt} gcache 빠짐 {len(miss)}")


def xgcache(a):
    """rc·cs scene bank: ① pred_collision_rate --stage build_cache (scene 고정 격자 ESDF·free·동적 점, 출력 ESDF_X, GPU 투영) ② collision_guidance build
    (--graph_root/--eval_data/--esdf_cache 분기) → GC_X/<video>.npz (r893/gcache·camsteer/gcache 와 같은 형식)."""
    for d in ((a.data,) if a.data in ("csx", "rcx", "csx2", "rcx2", "cxk") else ("rc", "cs")):   # [R1030] csx·rcx = 그 세트만 (rc·cs 재빌드 안 함)
        B = XB[d]; vf = f"{W}/vids_{d}.txt"
        rc = subprocess.call([PVG, "-u", "eval/pred_collision_rate.py", "--stage", "build_cache", "--scenes", vf, "--esdf_cache", ESDF_X, "--graph_root", f"{B}/graph",
                              "--eval_data", f"{B}/eval", "--out", ESDF_X, "--workers", str(a.workers)], cwd=DS, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "OMP_NUM_THREADS": "4"},
                             stdout=open(f"{W}/logs/xesdf_{d}.log", "a"), stderr=subprocess.STDOUT)
        log(f"xgcache {d} esdf build_cache rc={rc}")
        rc2 = subprocess.call([PV, "-u", f"{LC}/utils/collision_guidance.py", "build", "--entries", f"{W}/gcache_missing_{d}.txt", "--out", GC_X, "--workers", str(a.workers),
                               "--graph_root", f"{B}/graph", "--eval_data", f"{B}/eval", "--esdf_cache", ESDF_X], cwd=LC, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                              stdout=open(f"{W}/logs/xgcache_{d}.log", "a"), stderr=subprocess.STDOUT)
        st = json.load(open(f"{GC_X}/build_status.json")); open(f"{W}/gcache_status_{d}.json", "w").write(json.dumps(st, indent=0))
        bad = {k: v for k, v in st.items() if v.startswith("error")}
        log(f"xgcache {d} guidance build rc={rc2} n={len(st)} error={len(bad)} {list(bad.items())[:3]}")
        if rc or rc2:
            sys.exit(rc or rc2)


def xinfer(a):
    d = a.data; ES, SG = xsg(d, a.gpu); run = a.part if a.part in XRUNS[d] else XRUNS[d][0]
    sl = os.path.abspath(a.seglist) if a.seglist else xsl(d, run); out = os.path.abspath(a.out) if a.out else f"{W}/C/{d}_{run}"   # [11-14 segswap] --seglist·--out (비우면 예전 그대로)
    if a.seed != 42 and not a.out:   # [11-14 multi-seed post] seed≠42 = C/ms<s>/ (seed-42 폴더 안 덮음)
        out = f"{W}/C/ms{a.seed}/{d}_{run}"
    if os.path.isfile(f"{out}/test_valid.txt"):
        log(f"xinfer skip {out} (있음)"); return
    miss = sorted({s.split("/")[1] for s in open(sl).read().split()} - {os.path.basename(p)[:-4] for p in glob.glob(f"{GC_X}/*.npz")})
    gs = f"{W}/gcache_status_{d}.json"; err = {k for k, v in (json.load(open(gs)) if os.path.isfile(gs) else {}).items() if v.startswith("error")}
    if set(miss) - err:   # gcache 없이 돌면 guidance 가 조용히 꺼진다 → 의존 실패 (rc 4 = 배정기 auto-retry)
        log(f"xinfer {d} gcache 없음 {len(set(miss) - err)} 예 {sorted(set(miss) - err)[:3]}"); sys.exit(4)
    argv = list(json.load(open(f"{SG.REF()}/eval_meta.json"))["argv"][1:])
    def setv(flag, val):
        argv[argv.index(flag) + 1] = val
    setv("--out", out); setv("--gpu", a.gpu)
    argv = [f"train_seg_list={sl}" if x.startswith("train_seg_list=") else f"test_seg_list={sl}" if x.startswith("test_seg_list=") else x for x in argv]
    assert "--noise-per-entry" not in argv and argv[argv.index("--sample-seed") + 1] == "42", argv
    if a.seed != 42:   # [11-14 multi-seed post] = ms5 xset infer_ours 의 seed≠42 생성 (--sample-seed s · --batch-size 32 · --noise-per-entry) 와 같은 x_T → J3 만 다르다
        setv("--sample-seed", str(a.seed)); argv += ["--batch-size", "32", "--noise-per-entry"]
    cfg = {**CFG["oc"], "cache": GC_X, "track_root": f"{W}/trk_{d}"}
    for k, v in cfg.items():
        argv += ["--set", f"collision_guidance_{k}={v}"]
    os.makedirs(out, exist_ok=True); t0 = time.time(); log(f"xinfer {d} {run} gpu{a.gpu} n={len(open(sl).read().split())} gcache 오류 scene {len(miss)}")
    rc = subprocess.call([PL, "scripts/eval_testset.py", *argv], cwd=LC, env={**os.environ, "PYTHONPATH": f"{LC}:{LC}/main", "EVAL_T5_DEVICE": "cpu", "OMP_NUM_THREADS": "16"},
                         stdout=open(f"{W}/logs/xinfer_{d}_{run}.log", "w"), stderr=subprocess.STDOUT)
    wall = time.time() - t0; ok = os.path.isfile(f"{out}/test_valid.txt")
    json.dump({"out": out, "gpu": a.gpu, "wall": round(wall, 1), "rc": rc, "end": time.ctime(), "argv": argv}, open(f"{out}/timing.json", "w"), indent=0)
    log(f"xinfer {d} {run} rc={rc} wall={wall:.0f}s n={len(open(f'{out}/test_valid.txt').read().split()) if ok else 0}")
    sys.exit(0 if (rc == 0 and ok) else (rc or 1))


def _S(v):
    if v not in _SC:
        _SC[v] = float(np.load(f"{GC_X}/{v}.npz")["S"]) if os.path.isfile(f"{GC_X}/{v}.npz") else None
    return _SC[v]


def xcombine(a):
    """J3 실행들 → eval/gj3_J3_<d> 링크 (pred = J3, ref·caption = 원래 Ours 행). 비유한 pred 는 Ours 로 대체. dC/S (vs Ours, 같은 x_T) 로 바뀐 세그 수 확인."""
    d = a.data; ES, SG = xsg(d, a.gpu); ref = SG.REF(); src = {}
    for run in XRUNS[d]:
        q = f"{W}/C/{d}_{run}"
        if os.path.isfile(f"{q}/test_valid.txt"):
            src.update({n: q for n in open(f"{q}/test_valid.txt").read().split()})
    names = SG.names(); o = f"{W}/eval/gj3_J3_{d}"; os.makedirs(f"{o}/test", exist_ok=True); bad, keep, dc = [], [], {}
    for n in names:
        if n not in src:
            continue
        P = _P(src[n], n); pf = src[n]
        if not np.isfinite(P).all():
            bad.append(n); pf = ref
        else:
            B_ = _P(ref, n); s = _S(n[len("dynpose_"):].rsplit("_", 1)[0])
            if s and B_.shape == P.shape:
                dc[n] = float(np.linalg.norm(P[:, :3, 3] - B_[:, :3, 3], axis=1).mean()) / s
        for suf, sd in (("_transforms_pred.json", pf), ("_transforms_ref.json", ref), ("_caption.json", ref)):
            q = f"{o}/test/{n}{suf}"; s_ = os.path.realpath(_E.path(sd, n, {"_transforms_pred.json": "pred", "_transforms_ref.json": "ref", "_caption.json": "caption"}[suf]))
            if _E.nolink():
                _E.put(o, n, suf, s_); continue
            if os.path.lexists(q):
                os.remove(q)
            os.symlink(s_, q)
        keep.append(n)
    if _E.nolink():
        _E.flush(o, keep)
    else:
        open(f"{o}/test_valid.txt", "w").write("\n".join(keep) + "\n")
    ch = {n: v for n, v in dc.items() if v > 1e-3}
    r = {"data": d, "segs": len(names), "valid": len(keep), "missing": len(names) - len(keep), "nan_fallback": bad, "dC_n": len(dc),
         "dC_mean": float(np.mean(list(dc.values()))) if dc else None, "changed_gt_1e-3": len(ch), "dC_mean_changed": float(np.mean(list(ch.values()))) if ch else None,
         "unchanged_max_dC": float(max([v for v in dc.values() if v <= 1e-3], default=0.0)), "changed": sorted(ch)}
    json.dump(r, open(f"{W}/combine_{d}.json", "w"), indent=1)
    log(f"xcombine {d} valid {len(keep)}/{len(names)} nan {len(bad)} changed(dC/S>1e-3) {len(ch)} dC_mean {r['dC_mean']} unchanged_max {r['unchanged_max_dC']}")
    if r["missing"] > a.allow_missing:
        sys.exit(1)


def xwork(d, *x):
    return os.path.join(W, f"x_{d}", *x)


def xscore(a):
    """= camera_generation/pipelines/etss300/run.py st_score rc/cs 분기 (arm 하나, 같은 인자)."""
    d = a.data; ES, SG = xsg(d, a.gpu); E = f"{W}/eval/gj3_J3_{d}"; A = f"gj3_J3_{d}"; os.makedirs(xwork(d, "logs"), exist_ok=True)
    def sh(tag, cmd, cwd=DS, env=None):
        t0 = time.time(); rc = subprocess.call(cmd, cwd=cwd, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "OMP_NUM_THREADS": "4", **(env or {})},
                                            stdout=open(xwork(d, "logs", f"{tag}.log"), "w"), stderr=subprocess.STDOUT)
        log(f"xscore {d} {tag} rc={rc} {time.time() - t0:.0f}s")
        if rc:
            sys.exit(rc)
    if not os.path.isfile(xwork(d, "clatr.json")):
        sh("clatr", [PL, "scripts/eval/clatr_score_dir.py", f"{A}={E}", "--ckpt", ES.CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force", "--out_json", xwork(d, "clatr.json")],
           cwd=LC, env={"PYTHONPATH": ".:main"})
    sh("scene", [PV, "-u", "eval/scene_score.py", "--arm", f"{A}={E}", "--out", xwork(d, "scene"), "--graph_root", SG.GRAPH(), "--eval_data", SG.EVR(), "--corpus", SG.COR(),
                 "--prompts_name", SG.S["prompts"], "--ref_eval_dir", SG.REF(), "--coll", "esdf", "--sif", "", "--workers", "4"], env={"OMP_NUM_THREADS": "8"})
    ents = xwork(d, "ents_oc.txt"); open(ents, "w").write("\n".join(ES.oc_names(SG)) + "\n"); open(xwork(d, "arms_box.txt"), "w").write(f"{A}={E}\n")
    sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", xwork(d, "arms_box.txt"), "--entries", ents, "--ref_eval_dir", SG.REF(), "--corpus", SG.COR(), "--prompts_name", SG.S["prompts"],
                  "--track_file", TRACK_X, "--box_file", BOX_X, "--out", xwork(d, "boxsif"), "--workers", "8", "--no_gt"])
    sh("tagclatr", [PL, "tagclatr.py", "--arms", f"{XPRE[d]}={E}", "--texts", "tag", "--gpu", a.gpu, "--tag_dir", SG.tag_td()], cwd=f"{R}/tmp/r931")


def xinv(a):
    """SiF visible 조각 a.shard/a.chunks — = tmp/scale05 cmd_inv · cinescene inviewq (memory cloud, ref = Ours ours_s42, entries = oc_names)."""
    d = a.data; ES, SG = xsg(d, a.gpu); E = f"{W}/eval/gj3_J3_{d}"; A = f"gj3_J3_{d}"; os.makedirs(f"{W}/inv_{d}", exist_ok=True)
    ok = set(open(f"{E}/test_valid.txt").read().split()); ents = [n for n in ES.oc_names(SG) if n in ok][a.shard::a.chunks]
    ef = f"{W}/inv_{d}/ents_{a.shard}.txt"; open(ef, "w").write("\n".join(ents) + "\n")
    rc = subprocess.call([PV, "-u", "eval/subject_inview.py", "--arm", f"{A}={E}", "--ref_eval_dir", SG.REF(), "--entries", ef, "--out", f"{W}/inv_{d}/c{a.shard}", "--gpu", a.gpu,
                          "--workers", "1", "--threads", "4", "--graph_root", SG.GRAPH(), "--eval_data", SG.EVR(), "--corpus", SG.COR(), "--prompts_name", SG.S["prompts"],
                          "--cloud_source", "memory"], cwd=DS, env={**os.environ, "OMP_NUM_THREADS": "4"})
    log(f"xinv {d} c{a.shard} n={len(ents)} rc={rc}"); sys.exit(rc)


def xtable(a):
    """원래 표 (recam_sota_compare_pct.csv, 같은 열) 의 'Ours (T+S+G)' 다음에 'Ours + J3 guidance' 행 (= etss300 st_table rc/cs 행 식) 을 넣어 OUT/<name>_pct.csv."""
    d = a.data; A = f"gj3_J3_{d}"; M_ = lambda xs: float(np.mean(xs)) if len(xs) else None
    pc = lambda x: "-" if x in (None, "", "-") else f"{100 * float(x):.2f}"; f4 = lambda x: "-" if x in (None, "", "-") else f"{float(x):.4f}"
    m = list(json.load(open(xwork(d, "clatr.json"))).values())[0]
    b = [x for x in csv.DictReader(open(xwork(d, "boxsif", "rows.csv"))) if x["arm"] == A]
    c = [x for x in csv.DictReader(open(xwork(d, "scene", "coll_esdf", "per_entry.csv"))) if not x.get("error") and x["arm"] == A]
    iv = _inv(d, A); tgf = f"{R}/tmp/r931/clatr/tag__{XPRE[d]}@tag.json"
    tg = json.load(open(tgf))[f"{XPRE[d]}@tag"]["clatr/clatr_score"] if os.path.isfile(tgf) else None
    row = ["Ours + J3 guidance", f4(m.get("clatr/fcd")), f4(m.get("clatr/coverage")), f4(m.get("clatr/clatr_score")), f4(tg), f4(m.get("captions/fscore")),
           pc(M_([float(x["sif_rate_b80"]) for x in b])), pc(M_([float(x["sif_frac_b80"]) for x in b])), pc(M_(list(iv.values()))),
           pc(M_([float(x["coll_any"]) for x in c])), pc(M_([float(x["coll_static_frac"]) > 0 for x in c])), pc(M_([float(x["coll_dyn_frac"]) > 0 for x in c]))]
    H = ["model", "FD", "Coverage", "CLaTr", "CLaTr_tag", "F1", "SiF rate", "SiF fraction", "SiF visible", "ESDF all", "ESDF static", "ESDF dyn"]
    rows = [H]
    if os.path.isfile(XTAB[d]):
        L = list(csv.reader(open(XTAB[d]))); assert L[0] == H, (L[0], H)
        for r in L[1:]:
            rows.append(r)
            if r[0] == "Ours (T+S+G)":
                rows.append(row)
    else:
        log(f"xtable {d} 원래 표 없음 {XTAB[d]} → J3 행만"); rows.append(row)
    os.makedirs(OUT, exist_ok=True); fn = f"{OUT}/{XNAME[d]}_pct.csv"
    csv.writer(open(fn, "w", newline="", encoding="utf-8")).writerows(rows)
    cb = json.load(open(f"{W}/combine_{d}.json")); cfgp = f"{OUT}/config.json"; cf = json.load(open(cfgp)) if os.path.isfile(cfgp) else {}
    cf[f"x_{d}"] = dict(table_src=XTAB[d], eval_dir=f"{W}/eval/{A}", runs={r_: xsl(d, r_) for r_ in XRUNS[d]}, gcache=GC_X, track_root=f"{W}/trk_{d}",
                        cfg={**CFG["oc"], "cache": GC_X, "track_root": f"{W}/trk_{d}"}, n=dict(clatr=m.get("n"), sif=len(b), coll=len(c), inview=len(iv)),
                        combine={k: (len(v) if isinstance(v, list) else v) for k, v in cb.items()}, driver=f"{W}/run.py --data {d}")
    json.dump(cf, open(cfgp, "w"), indent=1, ensure_ascii=False)
    nl = 0
    for dp, dn, fs in os.walk(f"{R}/tmp/r931/ev/{XPRE[d]}@tag"):   # 채점용 symlink 만 (= etss300 table)
        for f in fs + dn:
            if os.path.islink(os.path.join(dp, f)):
                os.unlink(os.path.join(dp, f)); nl += 1
    log(f"xtable {d} → {fn} n={cf[f'x_{d}']['n']} · tagclatr symlink {nl} 삭제"); [log(",".join(map(str, r))) for r in rows]


def waitany(ids, hours=48):   # done/<id> 만 기다린다 (rc 무관)
    return " && ".join(f"t=0; until [ -f {Q}/done/{i} ]; do sleep 60; t=$((t+1)); [ $t -gt {hours * 60} ] && exit 3; done" for i in ids)


def xenqueue(a):
    """prio a.prio. gcache (rc+cs 한 번) → infer (cs 는 cs600_sota rc 0 도 대기: molmo2·문장·ours_add 가 600 으로 다 쓴 뒤) → combine → score · SiF visible 조각 → table (cs 는 cs600_table 끝도 대기)."""
    P = f"{PV} -u {W}/run.py"; d = a.data; jobs = []; g = XJ["gcache"]
    J = lambda i, cmd, mem, desc: jobs.append(dict(id=i, cmd=cmd, mem_gb=mem, gpus=a.gpus, prio=a.prio, train=False, cwd=R, desc=desc))
    J(g, f"{P} --stage xgcache --data rc --gpu {{GPU}} --workers {a.workers}", 16, "GJ3x rc·cs scene bank (ESDF cache + guidance npz)")
    inf = []
    for run in XRUNS[d]:
        i = f"gj3x_infer_{d}_{run}"; inf.append(i); dep = [g] + (["cs600_sota"] if d == "cs" else [])
        J(i, f"{waitcmd(dep, 48)} && {P} --stage xinfer --data {d} --part {run} --gpu {{GPU}}", a.mem, f"GJ3x Ours+J3 생성 {d} {run}")
    cb = f"gj3x_comb_{d}"; J(cb, f"{waitcmd(inf, 48)} && {P} --stage xcombine --data {d}", 1, f"GJ3x {d} 합치기 (dC 확인)")
    sc = f"gj3x_score_{d}"; J(sc, f"{waitcmd([cb], 48)} && {P} --stage xscore --data {d} --gpu {{GPU}}", 12, f"GJ3x {d} 채점 (CLaTr·ESDF·boxSiF·CLaTr-tag)")
    iv = [f"gj3x_inv_{d}_{k}" for k in range(a.chunks)]
    for k, i in enumerate(iv):
        J(i, f"{waitcmd([cb], 48)} && OMP_NUM_THREADS=4 {P} --stage xinv --data {d} --shard {k} --chunks {a.chunks} --gpu {{GPU}}", 28, f"GJ3x {d} SiF visible 조각 {k}/{a.chunks}")
    tb = f"{waitcmd([sc] + iv, 48)} && " + (f"{waitany(['cs600_table'])} && " if d == "cs" else "")
    J(f"gj3x_table_{d}", tb + f"{P} --stage xtable --data {d}", 1, f"GJ3x {d} 표 (원래 표 + Ours+J3 행)")
    qadd(jobs); log(f"xenqueue {d} {[j['id'] for j in jobs]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True); ap.add_argument("--data", default="v6", choices=("v6", "tru", "rc", "cs", "csx", "rcx", "csx2", "rcx2", "cxk")); ap.add_argument("--part", default="oc")   # [11-13] rc/cs 는 --part = 실행 이름 (all · 541 · fill)
    ap.add_argument("--prio", type=int, default=15)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--gpu", default="0"); ap.add_argument("--gpus", default="0123"); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seglist", default=""); ap.add_argument("--out", default=""); ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--allow_missing", type=int, default=30); ap.add_argument("--gcache_job", type=int, default=1); ap.add_argument("--batch", type=int, default=0); ap.add_argument("--mem", type=int, default=25); ap.add_argument("--tsteps", default="")
    ap.add_argument("--seed", type=int, default=42, help="[11-14] multi-seed post: J3 생성 seed (≠42 는 C/ms<s>/ · eval/gj3_J3_<d>_ms<s>)")
    a = ap.parse_args(); _al = open(f"{R}/tmp/gpuq/allowed").read().strip() if os.path.isfile(f"{R}/tmp/gpuq/allowed") else "0123"
    assert all(g in _al for g in a.gpu if g.isdigit()), f"GPU: gpuq allowed ({_al}) 만"   # [11-14] 예전 "02345" 고정 → allowed 파일
    if not a.tsteps:
        a.tsteps = "score,boxsif,tagclatr" if a.data == "v6" else "score,boxsif,meshsif,tagclatr"
    os.makedirs(f"{W}/logs", exist_ok=True)
    for st in a.stage.split(","):
        globals()[st](a)
    log(f"=== GJ3 {a.stage} {a.data} DONE ===")
