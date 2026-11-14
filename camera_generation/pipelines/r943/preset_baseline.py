"""(R943) 이 코드가 답하는 질문: 학습 없이 'GT preset (= LLM/VLM 이 preset 을 맞게 골랐다는 가정) + train 평균 크기' 를 subject 궤적 위에 얹으면
우리 모델과 비교해 얼마나 나오나? (fitting 없음)
  PresetOracle : free 세그 = preset 별 train 평균 상대 궤적 (첫 카메라 = I, 이동은 avg_scale 로 나눈 단위의 평균 × test avg_scale)
                 oc 세그   = subject 궤적 p_t 위에 preset 별 train 평균 '카메라−subject 상대 벡터' (첫 거리 d0 로 나눔, v0·up 기저) 를 얹음.
                             aim=look_at 이면 매 프레임 subject 를 보게 회전, 아니면 preset 평균 회전.
  TrackHold    : oc 세그 = 첫 카메라 + (p_t − p_0) 평행이동, 회전 고정 · free 세그 = 정지 카메라.
좌표: target_poses (OpenCV c2w, frame0 = I) 와 target_track_oc track_world 는 같은 frame (= eval ref json world, 확인 max 2e-7).
사용: python camera_generation/pipelines/r943/preset_baseline.py stats|gen   출력 tmp/r943/eval/<arm>/test/*_transforms_pred.json (+ ref·caption 링크)"""
import json, os, sys, glob, collections
sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/latentcam/scripts/eval")
import evsrc   # [11-14 nolink] env LCV_NOLINK=1 이면 ref·caption 을 symlink 대신 evsrc.json 으로 (기본 = 예전처럼 symlink)
import numpy as np
from scipy.spatial.transform import Rotation as Rot
R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/r943"
C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; CD = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_r10m/dynpose"
PO, PM = "PresetOracle2", "PresetMath2"   # [R943c] 2 = look_at 회전 수정판 (1 은 예전 출력 그대로 둠)
# [R983] 사용자 11-11 "LLM, VLM 으로 VLM text parsing 해서 OBB track 위에 preset 골라서 수식 motion 더하는 방식으로 v6 test" — GT preset 대신 R981 예측 preset.
#   R943_PRED=<tmp/r981/pred_*.jsonl> 이면 mgen 이 그 preset 을 쓰고 출력 이름은 R943_PM (기본 PresetMath2_pred). 그룹 (oc/free) 은 GT 그대로. 없으면 예전 그대로.
PRED = os.environ.get("R943_PRED", "")
if PRED:
    PM = os.environ.get("R943_PM", "PresetMath2_pred")
elif os.environ.get("R943_PM"):   # [R1010] GT preset 판도 출력 이름을 바꿀 수 있게 (없으면 예전 그대로)
    PM = os.environ["R943_PM"]
KSEG = json.load(open(os.environ["R943_KNOB_SEG"])) if os.environ.get("R943_KNOB_SEG") else None   # [R1010] 세그별 knob {"v/k": {knob: 값}} (GT fit · VLM 예측). 없는 세그 = preset 평균
GL = np.diag([1.0, -1.0, -1.0, 1.0]); UP = np.array([0.0, -1.0, 0.0])        # OpenCV 첫 카메라 기준 위쪽 = −y
REF = [l.split("=", 1)[1].strip() for l in open(f"{R}/tmp/r878/arms.txt") if l.startswith("V6main@vlm=")][0]


def segs(fn):
    for l in open(fn):
        if l.strip():
            _, v, k = l.strip().split("/"); yield v, k


_cache = {}
def load(v):
    if v not in _cache:
        D = f"{C6}/dynpose/{v}/da3"
        try:
            tp = np.load(f"{D}/target_poses.npz", allow_pickle=True); tt = np.load(f"{D}/target_track_oc.npz", allow_pickle=True)
            P = json.load(open(f"{D}/prompts_vlmfin.json")); G = json.load(open(f"{CD}/{v}/da3/prompts_cam_vlmfin.json"))
        except Exception:
            _cache.clear(); _cache[v] = None; return None
        _cache.clear()
        _cache[v] = dict(E={str(k): e for k, e in zip(tp["keys"], tp["extrinsics"])}, T={str(k): (t, ok) for k, t, ok in zip(tt["keys"], tt["track_world"], tt["valid"])},
                         P=P, G=G, D=D)
    return _cache[v]


def seg(v, k):
    d = load(v)
    if d is None or k not in d["E"] or k not in d["P"]:
        return None
    c2w = np.linalg.inv(d["E"][k].astype(np.float64))
    s = float(json.load(open(f"{d['D']}/avg_scale/{k}.json"))) if os.path.isfile(f"{d['D']}/avg_scale/{k}.json") else 1.0
    tr, ok = d["T"].get(k, (None, False))
    S = f"{d['D']}/avg_scale_context_first_cam/{k}.json"; S = float(json.load(open(S))) if os.path.isfile(S) else None   # [R1002] scene scale (GenDoP·E.T. 규약) — ss 판만 씀
    return dict(c2w=c2w, s=s, S=S, p=(tr.astype(np.float64) if ok else None), preset=d["P"][k]["preset"], aim=d["P"][k]["aim"], grp=d["G"].get(k, {}).get("grp"))


def basis(v0):
    e1 = v0 / max(np.linalg.norm(v0), 1e-9); e3 = UP - (UP @ e1) * e1
    e3 = e3 / max(np.linalg.norm(e3), 1e-9) if np.linalg.norm(e3) > 1e-6 else np.array([0, 0, 1.0]); e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3])                                                 # 행 = 기저 (B @ x = 성분)


def stats():
    acc = collections.defaultdict(lambda: dict(t=[], r=[], rel=[], n=0))
    for v, k in segs(f"{C6}/seg_list_dynpose_train_v6.txt"):
        x = seg(v, k)
        if x is None or np.abs(x["c2w"]).max() > 1e2:
            continue
        a = acc[x["preset"]]; a["n"] += 1
        a["t"].append(x["c2w"][:, :3, 3] / x["s"]); a["r"].append(Rot.from_matrix(x["c2w"][:, :3, :3]).as_rotvec())
        if x["grp"] == "oc" and x["p"] is not None:
            vt = x["c2w"][:, :3, 3] - x["p"]; d0 = np.linalg.norm(vt[0])
            if d0 > 1e-6:
                a["rel"].append((basis(vt[0]) @ vt.T).T / d0)
    out = {}
    for pr, a in acc.items():
        out[pr] = dict(n=a["n"], t=np.mean(a["t"], 0).tolist(), r=np.mean(a["r"], 0).tolist(),
                       rel=(np.mean(a["rel"], 0).tolist() if a["rel"] else None), n_rel=len(a["rel"]))
    json.dump(out, open(f"{L}/templates.json", "w")); print(len(out), "presets", sum(o["n"] for o in out.values()), "segs")


def look_at(c, target, up=UP):
    z = target - c; z = z / max(np.linalg.norm(z), 1e-9); x = np.cross(-up, z)       # OpenCV: y 아래, z 앞
    x = x / max(np.linalg.norm(x), 1e-9) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0]); y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def gen():
    TM = json.load(open(f"{L}/templates.json"))
    for arm in (PO, "TrackHold"):
        os.makedirs(f"{L}/eval/{arm}/test", exist_ok=True)
    names, cnt = [], collections.Counter()
    for v, k in segs(f"{C6}/seg_list_dynpose_test_v6.txt"):
        x = seg(v, k); n = f"dynpose_{v}_{k}"
        if x is None or not os.path.isfile(f"{REF}/test/{n}_transforms_ref.json"):
            cnt["skip"] += 1; continue
        T = x["c2w"].shape[0]; tm = TM.get(x["preset"])
        oc = x["grp"] == "oc" and x["p"] is not None and tm is not None and tm["rel"] is not None
        # PresetOracle
        P = np.tile(np.eye(4), (T, 1, 1))
        if tm is None:
            cnt["no_template"] += 1
        elif oc:
            p = x["p"]; v0 = -p[0]; d0 = np.linalg.norm(v0); B = basis(v0); rel = np.asarray(tm["rel"])
            c = p + (B.T @ (rel * d0).T).T; c = c - c[0]                         # 첫 카메라 = 원점 (= I) 로 맞춤 (rel[0] ≈ e1 이라 오차 작음)
            P[:, :3, 3] = c
            if x["aim"] == "look_at":
                for t in range(T):
                    P[t, :3, :3] = look_at(c[t], p[t])
                P[0, :3, :3] = np.eye(3)   # [R943c] GT 방식: 첫 프레임만 소스 방향, 이후는 subject 직접 조준 (예전: 전체를 R0ᵀ 로 돌려 첫 어긋남이 끝까지 남았다)   # 첫 프레임 회전 = I 로 (시작은 소스 카메라)
            else:
                P[:, :3, :3] = Rot.from_rotvec(np.asarray(tm["r"])).as_matrix()
            cnt["oc"] += 1
        else:
            P[:, :3, 3] = np.asarray(tm["t"]) * x["s"]; P[:, :3, :3] = Rot.from_rotvec(np.asarray(tm["r"])).as_matrix(); cnt["free"] += 1
        # TrackHold
        H = np.tile(np.eye(4), (T, 1, 1))
        if x["grp"] == "oc" and x["p"] is not None:
            H[:, :3, 3] = x["p"] - x["p"][0]
        for arm, M in ((PO, P), ("TrackHold", H)):
            ref = json.load(open(f"{REF}/test/{n}_transforms_ref.json"))
            for f, m in zip(ref["frames"], M):
                f["transform_matrix"] = (m @ GL).tolist()
            json.dump(ref, open(f"{L}/eval/{arm}/test/{n}_transforms_pred.json", "w"))
            if evsrc.nolink():   # [11-14] ref·caption = REF (매니페스트는 루프 끝에)
                continue
            for suf in ("_transforms_ref.json", "_caption.json"):
                q = f"{L}/eval/{arm}/test/{n}{suf}"
                if not os.path.lexists(q) and os.path.exists(f"{REF}/test/{n}{suf}"):
                    os.symlink(os.path.realpath(f"{REF}/test/{n}{suf}"), q)
        names.append(n)
    for arm in (PO, "TrackHold"):
        if evsrc.nolink():
            evsrc.write(f"{L}/eval/{arm}", names, pred=".", ref=REF, caption=REF)
        open(f"{L}/eval/{arm}/test_valid.txt", "w").write("\n".join(names) + "\n")
    print(dict(cnt), len(names))


if __name__ == "__main__" and sys.argv[1] in ("stats", "gen"):
    {"stats": stats, "gen": gen}[sys.argv[1]]()


# ───────────────────────── [R943b] PresetMath: 뱅크의 수식 preset (lbm/presets.build_shape) 을 얹는 판 ─────────────────────────
# 크기는 세그별 fit_tau 대신 preset 별 train 평균 배율 s̄ 하나 (ctx 의 dolly·lateral·sweep·pan 에 곱함, radius = subject 첫 거리 / free 는 avg_scale).
def _shape(preset, radius, k=1.0):
    sys.path.insert(0, f"{R}/camera_generation/dataset")
    from lbm import presets as LP
    ctx = {"radius": float(radius), "dolly": k * 0.35 * radius, "lateral": k * 0.35 * radius, "sweep": k * 45.0, "pan": k * 20.0}
    rel, _aim, _z = LP.build_shape(preset, ctx, 49)
    return rel


def _ang(Rm):
    return float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))


def _plen(c):
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())


def _radius(x):
    return float(np.linalg.norm(x["p"][0])) if (x["grp"] == "oc" and x["p"] is not None and np.linalg.norm(x["p"][0]) > 1e-6) else float(x["s"])


def mstats():
    acc = collections.defaultdict(list)
    for v, k in segs(f"{C6}/seg_list_dynpose_train_v6.txt"):
        x = seg(v, k)
        if x is None or np.abs(x["c2w"]).max() > 1e2:
            continue
        try:
            rel = _shape(x["preset"], _radius(x))
        except Exception:
            continue
        c = x["c2w"][:, :3, 3].copy()
        if x["preset"].startswith("track_") and x["p"] is not None:
            c = c - (x["p"] - x["p"][0])
        ms = _plen(rel[:, :3, 3])
        if ms > 1e-6 * max(_radius(x), 1e-6):
            acc[x["preset"]].append(_plen(c) / ms)
        else:
            a = _ang(rel[-1, :3, :3])
            if a > 1e-3:
                acc[x["preset"]].append(_ang(x["c2w"][-1, :3, :3]) / a)
    out = {p: dict(k=float(np.mean(np.clip(v, 0, 10))), med=float(np.median(v)), n=len(v)) for p, v in acc.items()}
    json.dump(out, open(f"{L}/math_scale.json", "w"), indent=1); print(len(out), "presets with scale", {p: round(o["k"], 3) for p, o in list(out.items())[:8]})


def _pred_map():
    if not PRED:
        return None
    sys.path.insert(0, f"{R}/camera_generation/dataset"); from lbm.presets import PRESETS
    out = {}
    for l in open(PRED):
        r = json.loads(l); p = r.get("pred") or ("static_look_at" if r["grp"] == "oc" else "static_hold")   # 목록 밖 답 → 정지 (조준은 그룹 따라)
        aim = PRESETS[p][1] if p in PRESETS else ("look_at" if "look_at" in p or "crane" in p else "free")
        out[(r["v"], r["k"])] = (p, aim)
    return out


KNOB_MODE = os.environ.get("R943_MODE", "") == "knob"; KNOB_STAT = os.environ.get("R943_KNOB_STAT", "mean")   # [R1002] PresetMath3 분기 (기본 = PresetMath2 그대로)
SS = os.environ.get("R943_NORM", "") == "ss"   # [R1002 11-13 사용자 정의] 모든 세그 scene scale S 정규화 (radius 도 knob, 거리 knob ÷S) — math_knobs_ss.json
KTAG = os.environ.get("R943_KNOBS_TAG", "")   # [데이터량 곡선 11-13] math_knobs{_ss}{KTAG}.json 읽기·쓰기 (기본 "" = 예전 파일 그대로)
TRAIN_LIST = os.environ.get("R943_TRAIN_LIST", f"{C6}/seg_list_dynpose_train_v6.txt")   # [데이터량 곡선] kstats 의 train 목록 (기본 = v6 train 전체)
KNOBS = ("radius", "dolly", "lateral", "sweep", "pan") if SS else ("dolly", "lateral", "sweep", "pan"); KDEF = dict(radius=1.0, dolly=0.35, lateral=0.35, sweep=45.0, pan=20.0)   # dolly·lateral (ss 판은 radius 도) 은 /정규화 길이, sweep·pan 은 도


def _ctx(rad, kn):   # rad = 정규화 길이 (기본판: subject 첫 거리 / free avg_scale, ss 판: scene scale S)
    k = {**KDEF, **(kn or {})}
    return {"radius": float(k["radius"] * rad if SS else rad), "dolly": k["dolly"] * rad, "lateral": k["lateral"] * rad, "sweep": k["sweep"], "pan": k["pan"]}


def _norm(x):
    if SS:
        return float(x["S"]) if x.get("S") else float(x["s"])   # S 파일이 없으면 avg_scale (no_S 로 셈)
    return _radius(x)


def make_P(x, ctx, rad=None, kk=1.0):   # mgen 의 한 세그 카메라 (예전 본문 그대로; ctx 가 None 이면 _shape(preset, rad, kk) = PresetMath2)
    sys.path.insert(0, f"{R}/camera_generation/dataset")
    from lbm import presets as LP
    T = 49; has_p = x["grp"] == "oc" and x["p"] is not None
    rel = _shape(x["preset"], rad, kk) if ctx is None else LP.build_shape(x["preset"], ctx, 49)[0]
    P = np.tile(np.eye(4), (T, 1, 1)); look = has_p and x["aim"] == "look_at"
    Rb = look_at(np.zeros(3), x["p"][0]) if look else np.eye(3)            # look_at 은 subject 기저 (선회 중심 = subject), 그 외 소스 기저
    c = (Rb @ rel[:, :3, 3].T).T
    if x["preset"].startswith("track_") and has_p:
        c = c + (x["p"] - x["p"][0])
    P[:, :3, 3] = c
    if look:
        for t in range(T):
            P[t, :3, :3] = look_at(c[t], x["p"][t])
        P[0, :3, :3] = np.eye(3)   # [R943c] GT 방식: 첫 프레임만 소스 방향, 이후는 subject 직접 조준
    else:
        P[:, :3, :3] = rel[:, :3, :3]
    return P


def _used_knobs(x):   # 그 preset 이 실제 쓰는 knob — 찔러 본다 (presets.shape_resizer 와 같은 방식)
    rad = _norm(x); base = make_P(x, _ctx(rad, {}))
    return [k for k in KNOBS if np.abs(make_P(x, _ctx(rad, {k: KDEF[k] * 1.5 + 1e-3})) - base).max() > 1e-6]


def _fit_one(args):   # train GT 세그 하나: 쓰는 knob 만 최소제곱 (위치 /radius + 회전 rotvec, rad)
    v, k = args
    from scipy.optimize import least_squares
    try:
        x = seg(v, k)
        if x is None or np.abs(x["c2w"]).max() > 1e2:
            return None
        used = _used_knobs(x)
        if not used:
            return (x["preset"], {})
        if SS and not x.get("S"):
            return None
        rad = _norm(x); G = x["c2w"]
        def res(z):
            P = make_P(x, _ctx(rad, dict(zip(used, z))))
            dr = Rot.from_matrix(np.einsum("tji,tjk->tik", P[:, :3, :3], G[:, :3, :3])).as_rotvec().ravel()
            return np.concatenate([((P[:, :3, 3] - G[:, :3, 3]) / max(rad, 1e-6)).ravel(), dr])
        lo = [(0.05 if u == "radius" else -3.0) if u in ("dolly", "lateral", "radius") else -360.0 for u in used]
        hi = [(5.0 if u == "radius" else 3.0) if u in ("dolly", "lateral", "radius") else 360.0 for u in used]
        r = least_squares(res, [KDEF[u] for u in used], bounds=(lo, hi), max_nfev=60)
        return (x["preset"], dict(zip(used, map(float, r.x))))
    except Exception:
        return None


def kstats():   # [R1002 PresetMath3] v6 train GT 에서 preset 별 knob 추정 → math_knobs.json (preset 당 최대 R943_KMAX 세그, clip 5~95% 평균 + median)
    from concurrent.futures import ProcessPoolExecutor
    kmax = int(os.environ.get("R943_KMAX", "300")); by = collections.defaultdict(list)
    for v, k in segs(TRAIN_LIST):
        by[v].append(k)
    rng = np.random.default_rng(0); items = [(v, k) for v, ks in by.items() for k in ks]; rng.shuffle(items)
    with ProcessPoolExecutor(int(os.environ.get("R943_PROCS", "24"))) as ex:
        res = [r for r in ex.map(_fit_one, items[: int(os.environ.get("R943_NTRAIN", "20000"))], chunksize=16) if r]
    acc = collections.defaultdict(lambda: collections.defaultdict(list)); n = collections.Counter()
    for pr, kn in res:
        if n[pr] >= kmax:
            continue
        n[pr] += 1
        for kk, vv in kn.items():
            acc[pr][kk].append(vv)
    out = {}
    for pr in n:
        d = acc[pr]; out[pr] = dict(n=n[pr], mean={kk: float(np.mean(np.clip(vv, *np.percentile(vv, [5, 95])))) for kk, vv in d.items()},
                                    median={kk: float(np.median(vv)) for kk, vv in d.items()})
    json.dump(out, open(f"{L}/math_knobs{'_ss' if SS else ''}{KTAG}.json", "w"), indent=1); print(len(out), "presets", sum(n.values()), "segs")


REFP = lambda n, suf: f"{REF}/test/{n}{suf}"   # [R1002] 다른 세트 (TRUMANS ptworld ref 등) 는 호출 쪽이 REFP·seg 를 바꿔 끼운다. 기본 = 예전 그대로
TEST_LIST = os.environ.get("R943_TEST_LIST", f"{C6}/seg_list_dynpose_test_v6.txt")


def mgen():
    PMAP = _pred_map()
    MK = json.load(open(f"{L}/math_knobs{'_ss' if SS else ''}{KTAG}.json")) if KNOB_MODE else {}
    MS = json.load(open(f"{L}/math_scale.json")); os.makedirs(f"{L}/eval/{PM}/test", exist_ok=True); names, cnt = [], collections.Counter(); NL = {}
    for v, k in segs(TEST_LIST):
        x = seg(v, k); n = f"dynpose_{v}_{k}"
        if x is None or not os.path.isfile(REFP(n, "_transforms_ref.json")):
            cnt["skip"] += 1; continue
        if PMAP is not None:   # [R983] 예측 preset 으로 바꾼다
            if (v, k) not in PMAP:
                cnt["no_pred"] += 1; continue
            cnt["pred_eq_gt"] += PMAP[(v, k)][0] == x["preset"]; x = dict(x, preset=PMAP[(v, k)][0], aim=PMAP[(v, k)][1])
        rad = _radius(x); has_p = x["grp"] == "oc" and x["p"] is not None; look = has_p and x["aim"] == "look_at"
        if KNOB_MODE:   # [R1002 PresetMath3] preset 별 train 평균 knob (math_knobs.json), k 곱하기 없음. 표에 없는 preset → 기본 ctx (0.35R·0.35R·45°·20°)
            kn = MK.get(x["preset"], {}).get(KNOB_STAT) or {}; cnt["knob_missing"] += not kn
            if KSEG is not None and KSEG.get(f"{v}/{k}"):   # [R1010] 세그별 knob 이 있으면 그 값 (평균 위에 덮음)
                kn = {**kn, **KSEG[f"{v}/{k}"]}; cnt["knob_seg"] += 1
            P = make_P(x, _ctx(_norm(x) if SS else rad, kn)); cnt["no_S"] += SS and not x.get("S")
        else:
            kk = MS.get(x["preset"], {}).get("k", 1.0); P = make_P(x, None, rad, kk)
        cnt["look" if look else ("track" if has_p else "free")] += 1
        ref = json.load(open(REFP(n, "_transforms_ref.json")))
        for f, m in zip(ref["frames"], P):
            f["transform_matrix"] = (m @ GL).tolist()
        json.dump(ref, open(f"{L}/eval/{PM}/test/{n}_transforms_pred.json", "w"))
        for suf in ("_transforms_ref.json", "_caption.json"):
            if evsrc.nolink():   # [11-14] symlink 대신 경로만 모아 끝에 evsrc.json
                if os.path.exists(REFP(n, suf)):
                    NL.setdefault("ref" if suf == "_transforms_ref.json" else "caption", {})[n] = os.path.realpath(REFP(n, suf))
                continue
            q = f"{L}/eval/{PM}/test/{n}{suf}"
            if not os.path.lexists(q) and os.path.exists(REFP(n, suf)):
                os.symlink(os.path.realpath(REFP(n, suf)), q)
        names.append(n)
    if evsrc.nolink():
        evsrc.write_paths(f"{L}/eval/{PM}", names, NL)
    open(f"{L}/eval/{PM}/test_valid.txt", "w").write("\n".join(names) + "\n"); print(dict(cnt), len(names))


if __name__ == "__main__" and sys.argv[1] in ("mstats", "mgen", "kstats"):
    {"mstats": mstats, "mgen": mgen, "kstats": kstats}[sys.argv[1]]()
