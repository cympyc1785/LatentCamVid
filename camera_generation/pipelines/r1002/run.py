"""(R1002) 이 코드가 답하는 질문: 학습 없는 비교 행 TrackHold · LLM+fitting 을 v6 test 6,027 (Ours T+S+G 와 같은 목록·ref) 에서 SOTA 표 열로 채점하면 얼마인가?
사용자 11-12 "비교 대상에 TrackHold, LLM+fitting 을 추가 … TrackHold 는 free-moving 은 정지, object-centric 은 subject trajectory 그대로 따라가는 track hold …
LLM+fitting 은 LLM 이 VLM 텍스트 보고 고른 preset 으로 fitting … preset 이 맞은 건 그냥 GT 카메라 쓰고 틀린 걸 우리 pipeline 대로 fitting … v6 먼저".
  TrackHold : free = 정지 (첫 소스 카메라 그대로 49 프레임 = Static 행과 같은 정의) · oc = lbm/presets.py track_hold (모양 identity + follow 1.0, 회전 고정)
              = 카메라 위치 c_t = c_0 + (p_t − p_0), p = target_track_oc track_world (tmp/r943 TrackHold 와 같은 수식, 충돌 처리·뱅크 게이트 없음).
  LLMFit    : R981 r3 single-shot LLM preset (tmp/r981/pred_llm_r3_once.jsonl). 예측 == GT (free_pedestal_* ≡ pedestal_* 동일 궤적 별칭 포함) → GT target_poses.
              틀림 → 뱅크 pipeline (route --force_presets_file · --anchor_ids_file, tau·fit·emit = v5f_ra 체인 = R764 test 재fit 과 같은 config) 로
              GT 세그의 anchor 위에 예측 preset 하나를 fit. fit 실패 → R983 PresetMath2_llmr3once (같은 예측 preset 의 수식판, fit 없음) 로 대체하고 수·사유 기록.
              PresetMath (R943/R983) 와 차이: 그쪽은 전 세그를 수식 모양 × train 평균 배율로 얹음 (fit·충돌·가시성 없음), 이쪽은 맞은 세그 = GT, 틀린 세그 = 실제 뱅크 fit.
단계 (--stage 쉼표): prov · trackhold · bankprep · bank · llmfit · score · boxsif · tagclatr · inview · table
  --pilot N: 처음 N 세그 (틀린 세그 우선 섞음) 만 → eval/<arm>_pilot"""
import argparse, collections, csv, glob, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/latentcam/scripts/eval")
import evsrc   # [11-14 nolink] env LCV_NOLINK=1 이면 ref·caption·채점 부분집합을 symlink 대신 evsrc.json (기본 = 예전처럼 symlink)
R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/r1002"; DS = f"{R}/camera_generation/dataset"
C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; CD = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_r10m/dynpose"
SPLIT = f"{C6}/seg_list_dynpose_test_v6.txt"
REF = f"{R}/camera_generation/latentcam/eval_my/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc__last__seed42__v6full_vlm"
PRED = f"{R}/tmp/r981/pred_llm_r3_once.jsonl"; PM_FALLBACK = f"{R}/tmp/r943/eval/PresetMath2_llmr3once"
PV, PL = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("vista4d", "latentcam"))
GL = np.diag([1.0, -1.0, -1.0, 1.0])
ROOTS = {"nd": f"{DS}/out_dynpose_v5nd", "v5": f"{DS}/out_dynpose_v5"}
GEN = "r1002"; ALIAS = {"free_pedestal_up": "pedestal_up", "free_pedestal_down": "pedestal_down"}   # presets.py: "궤적은 pedestal_* 와 글자 그대로 같고 캡션만 targetless"
ARM = {"th": "TrackHold_r1002", "lf": "LLMFit_r1002", "srccam": "SrcCam_r1002", "pm2": "../../r943/eval/PresetMath2_vlm", "pm3": "../../r943/eval/PresetMath3_vlm", "pm3s": "../../r943/eval/PresetMath3ss_vlm"}   # [11-13] VLM+MathPreset (R943 mgen 출력)
X = ""   # [VLM] --src vlm 이면 "_vlm" — 파일·뱅크·arm 이름을 LLM 판과 분리 (LLM 판 산출물은 그대로 둔다)


def set_src(a):   # --src vlm: 사용자 11-12 "LLM+fitting 을 … VLM 으로" — R1002 vlmvid (2 fps 영상, 한 번 호출) 예측. 목록 밖 답·fit 실패 → TrackHold (규칙 카메라)
    global PRED, GEN, X, MS
    if a.src == "vlm":
        PRED = f"{R}/tmp/r981/pred_vlmvid_r3_once.jsonl"; GEN = "r1002v"; X = "_vlm"; ARM["lf"] = "VLMFit_r1002"
    if a.pred_file:   # [11-13 multiseed] seed 별 VLM 예측 (--pred_file · --tag ms<s>) → segs·llmfit·arm 이름에 _<tag>. 뱅크 = 기존 r3_once 세대 (이미 시도한 영상·anchor·preset) + 공유 ms 세대 (새 조합만)
        assert a.src == "vlm" and a.data in ("v6", "rc", "cs", "tru", "csx", "rcx", "csx2", "rcx2", "cxk") and a.tag, "--pred_file 은 --src vlm --tag 와 같이"   # [11-14 ms5x] rc·cs·tru 도 (set_data 가 PRED·arm 이름을 seed 판으로)
        PRED = a.pred_file; MS = a.tag; X = f"_vlm_{a.tag}"; ARM["lf"] = f"VLMFit_r1002_{a.tag}"


MS = ""; MSX = "_vlm_ms"; VP = "_vlm"   # [11-15] VP = 기존 단일 seed VLM 세대 접미사 (v6 "_vlm" · tru "_tru_vlm") — tru 는 MSX 도 "_tru_vlm_ms" 로 갈라 v6 multiseed 파일을 덮지 않는다   # [multiseed] MSX = seed 공유 새 fit 세대의 파일 접미사 (anchor_ids_vlm_ms.json · cfg_<rt>_vlm_ms.json · hole_bank_r1002v_vlm_ms)
_att = {}
def attempted(sfx):   # [multiseed] 그 세대가 시도한 (영상, anchor, preset) — route 가 영상마다 anchor 목록 × 강제 preset 목록을 전부 fit (sfx "_vlm" 기존 · "_vlm_fix" 재fit · MSX · MSX+"_fix")
    if sfx not in _att:
        fa, ff = f"{L}/anchor_ids{sfx}.json", f"{L}/force_presets{sfx}.json"
        A, F = (json.load(open(fa)), json.load(open(ff))) if os.path.isfile(fa) and os.path.isfile(ff) else ({}, {})
        _att[sfx] = {(v, an, p) for v in A for an in A[v] for p in F.get(v, [])}
    return _att[sfx]


# [TRU] --data tru: 사용자 11-13 "VLM+fitting 은 TRUMANS 에도" — truall_trackh01 (10,914) · GT = target_poses_ptworld (pan/tilt 월드 축판) · ref = R970 Ours truall eval (+ tmp/trupt/ref_ptworld 751)
#   bank = out_trumans, config = r677 (fit) + r675 route (+ force/anchor 파일). 기본 (--data v6) 은 예전 그대로.
OC_ENT_TAG = ""
RC = False; RCB = "/data1/cympyc1785/data/r998_rc_first49_x600"; RCP = "prompts_vlm_relab.json"
TRU = False; REF_PTW = f"{R}/tmp/trupt/ref_ptworld/test"


def set_data(a):
    global TRU, SPLIT, REF, ROOTS, X, PRED, RC, MSX, VP
    if a.data == "tru":
        TRU = True; SPLIT = f"{C6}/seg_list_dynpose_test_truall_trackh01.txt"; X = "_tru" + X; MSX = "_tru_vlm_ms"; VP = "_tru_vlm"; ROOTS = {"tru": f"{DS}/out_trumans"}
        REF = f"{R}/camera_generation/latentcam/eval_my/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc__last__seed42__truall_vlm"
        PRED = f"{R}/tmp/r981/pred_vlmvid_r3_once_tru.jsonl"
        for k in ARM:
            ARM[k] = ARM[k].replace("_r1002", "_tru_r1002") if not k.startswith("pm") else ARM[k] + "_tru"
    elif a.data in ("rc", "cs", "csx", "rcx", "csx2", "rcx2", "cxk"):   # [RC] (cs = CineScene x600 relabel2: 같은 r998 규약, 상수만 다름) · [R1030] csx·rcx = 확장분 폴더
        global RCB, RCP, RC_TAG, RC_PRE, RC_TABLE
        if a.data == "csx2":   # [R1031]
            RCB = "/data1/cympyc1785/data/cs_first49_x2100_add"; RCP = "prompts_vlm.json"; RC_TAG = f"{R}/tmp/r998/sota_cs_first49_x2100_add/text_tag"; RC_PRE = "csx2"; RC_TABLE = ""
        if a.data == "csx":
            RCB = "/data1/cympyc1785/data/cs_first49_x1000_add"; RCP = "prompts_vlm.json"; RC_TAG = f"{R}/tmp/r998/sota_cs_first49_x1000_add/text_tag"; RC_PRE = "csx"; RC_TABLE = ""
        if a.data == "rcx2":   # [R1031] ReCam x2100 합본
            RCB = "/data1/cympyc1785/data/rc_first49_x2100_all"; RCP = "prompts_vlm_relab.json"; RC_TAG = f"{R}/tmp/r998/sota_rc_first49_x2100_all_relab/text_tag"; RC_PRE = "rcx2"; RC_TABLE = ""
        if a.data == "cxk":   # [R1083] CamxTime 1k (pipelines/cx1k, rc relab 규약)
            RCB = "/data1/cympyc1785/data/cx1k_first49"; RCP = "prompts_vlm_relab.json"; RC_TAG = f"{R}/tmp/r998/sota_cx1k_first49_relab/text_tag"; RC_PRE = "cxk"; RC_TABLE = ""
        if a.data == "rcx":
            RCB = "/data1/cympyc1785/data/rc_first49_x1050_add"; RCP = "prompts_vlm_relab.json"; RC_TAG = f"{R}/tmp/r998/sota_rc_first49_x1050_add_relab/text_tag"; RC_PRE = "rcx"; RC_TABLE = ""
        if a.data == "cs":
            RCB = "/data1/cympyc1785/data/cs_first49_x600"; RCP = "prompts_vlm.json"; RC_TAG = f"{R}/tmp/r998/sota_cs_first49_x600/text_tag"; RC_PRE = "cs6"
            RC_TABLE = sorted(glob.glob(f"{R}/results/*_recam_cs_first49_x600/recam_sota_compare_pct.csv"))[-1:] or [""]
            RC_TABLE = RC_TABLE[0]

        RC = True; SPLIT = f"{RCB}/corpus/seg_list_dynpose_test.txt"; X = f"_{a.data}" + X; ROOTS = {"rc": f"{RCB}/graph"}
        REF = f"{R}/camera_generation/latentcam/eval_my/" + {"rc": "r998_rc_first49_x600_relab", "cs": "cs_first49_x600", "csx": "cs_first49_x1000_add", "csx2": "cs_first49_x2100_add", "rcx": "rc_first49_x1050_add_relab", "rcx2": "rc_first49_x2100_all_relab", "cxk": "cx1k_first49_relab"}[a.data] + "/ours_s42"
        PRED = f"{R}/tmp/r981/pred_vlmvid_r3_once_{a.data}.jsonl"
        for k in ARM:
            ARM[k] = ARM[k].replace("_r1002", f"_{a.data}_r1002") if not k.startswith("pm") else ARM[k] + f"_{a.data}"
    if MS and a.data != "v6":   # [11-14 ms5x] rc·cs·tru multiseed: 예측 = --pred_file (위 세트 기본 PRED 를 덮음) · PresetMath 출력 이름에 _<tag> · 뱅크는 seed 별 세대 (재사용 없음)
        PRED = a.pred_file
        for k in ARM:
            if k.startswith("pm"):
                ARM[k] = ARM[k] + f"_{MS}"
    if getattr(a, "split_list", ""):   # [11-14 ms5x] 세그 목록 덮기 (예 TRUMANS 6k subset). 비우면 예전 그대로
        SPLIT = a.split_list
    if getattr(a, "ref_eval_dir", ""):   # [11-14 segswap] REF (ref·caption 출처) 덮기 — 바뀐 세그의 Ours eval. 비우면 예전 그대로
        REF = os.path.abspath(a.ref_eval_dir)
    if getattr(a, "arm_sfx", ""):   # [11-14 segswap] arm 출력 폴더·segs 파일 이름에 접미사 (기존 폴더를 안 덮음). 비우면 예전 그대로
        X = X + a.arm_sfx
        for k in ARM:
            ARM[k] = ARM[k] + a.arm_sfx


_tc = {}
def tload(v):   # TRUMANS: PB.load 대응 (CD grp 대신 v6_full da3 prompts_cam_vlmfin)
    if v not in _tc:
        D = f"{C6}/dynpose/{v}/da3"; _tc.clear()
        tp = np.load(f"{D}/target_poses_ptworld.npz", allow_pickle=True); t0 = np.load(f"{D}/target_poses.npz", allow_pickle=True)
        tt = np.load(f"{D}/target_track_oc.npz", allow_pickle=True)
        _tc[v] = dict(E={str(k): e for k, e in zip(tp["keys"], tp["extrinsics"])}, E0={str(k): e for k, e in zip(t0["keys"], t0["extrinsics"])},
                      T={str(k): (t, ok) for k, t, ok in zip(tt["keys"], tt["track_world"], tt["valid"])}, P=json.load(open(f"{D}/prompts_vlmfin.json")),
                      G=json.load(open(f"{D}/prompts_cam_vlmfin.json")), D=D)
    return _tc[v]


_rcc = {}
def rload(v):   # [RC] ReCam: target_poses (GT = gt_external) · target_track · prompts_vlm_relab · grp = group_of(GT preset)
    if v not in _rcc:
        from lbm.preset_groups import group_of
        D = f"{RCB}/corpus/dynpose/{v}/da3"; _rcc.clear()
        tp = np.load(f"{D}/target_poses.npz", allow_pickle=True); tt = np.load(f"{D}/target_track.npz", allow_pickle=True); P = json.load(open(f"{D}/{RCP}"))
        _rcc[v] = dict(E={str(k): e for k, e in zip(tp["keys"], tp["extrinsics"])}, T={str(k): (t, ok) for k, t, ok in zip(tt["keys"], tt["track_world"], tt["valid"])}, P=P,
                       G={k: {"grp": "free" if group_of(e["preset"]) == "free" else "oc"} for k, e in P.items()}, D=D)
    return _rcc[v]


def gload(v):
    return rload(v) if RC else (tload(v) if TRU else PB.load(v))


def gseg(v, k):
    if RC:
        d = rload(v); tr, ok = d["T"].get(k, (None, False)); c = np.linalg.inv(d["E"][k].astype(np.float64))
        return dict(c2w=c, c2w_bank=c, p=(tr.astype(np.float64) if ok else None), preset=d["P"][k]["preset"], aim=d["P"][k]["aim"], grp=d["G"][k]["grp"])
    if not TRU:
        x = PB.seg(v, k)
        return x and dict(x, c2w_bank=x["c2w"])
    d = tload(v); tr, ok = d["T"].get(k, (None, False))
    return dict(c2w=np.linalg.inv(d["E"][k].astype(np.float64)), c2w_bank=np.linalg.inv(d["E0"][k].astype(np.float64)), p=(tr.astype(np.float64) if ok else None),
                preset=d["P"][k]["preset"], aim=d["P"][k]["aim"], grp=d["G"].get(k, {}).get("grp"))


def _avg_scale(D, k):
    f = f"{D}/avg_scale/{k}.json"
    return float(json.load(open(f))) if os.path.isfile(f) else 1.0


def mathgen(a):   # [11-13] VLM+MathPreset 를 tru·rc·cs 에: tmp/r943 mgen 을 그대로 부르고 seg·REFP·목록·예측만 이 세트 것으로 (v6 은 r943 직접 실행)
    mode = a.mpm   # "pm2" | "pm3"
    PB.KNOB_MODE = mode in ("pm3", "pm3s"); PB.SS = mode == "pm3s"; PB.PRED = PRED; PB.PM = os.path.basename(ARM[mode]); PB.TEST_LIST = SPLIT
    def seg_(v, k):
        x = gseg(v, k)
        if x is None:
            return None
        D = gload(v)["D"]; Sf = f"{D}/avg_scale_context_first_cam/{k}.json"
        return dict(x, s=_avg_scale(D, k), S=float(json.load(open(Sf))) if os.path.isfile(Sf) else None)
    PB.seg = seg_; PB.REFP = lambda n, suf: ref_json(n) if suf == "_transforms_ref.json" else f"{REF}/test/{n}{suf}"
    PB.mgen(); log(f"mathgen {PB.PM} → {PB.L}/eval/{PB.PM}")


def ref_json(n):
    return f"{REF_PTW}/{n}_transforms_ref.json" if (TRU and os.path.isfile(f"{REF_PTW}/{n}_transforms_ref.json")) else f"{REF}/test/{n}_transforms_ref.json"


log = lambda m: (print(time.strftime("[%m-%d %H:%M] ") + m, flush=True), open(f"{L}/run.out", "a").write(time.strftime("[%m-%d %H:%M] ") + m + "\n"))
sys.path.insert(0, f"{R}/camera_generation/pipelines/r943"); sys.path.insert(0, DS)
import preset_baseline as PB   # seg()/load() 재사용 (target_poses · target_track_oc · prompts_vlmfin · grp)


def sh(tag, cmd, cwd=R, env=None):
    t0 = time.time(); log(f"start {tag}")
    rc = subprocess.call(cmd, cwd=cwd, env={**os.environ, **(env or {})}, stdout=open(f"{L}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc:
        raise SystemExit(f"{tag} 실패 → {L}/logs/{tag}.log")


def segs():
    return [tuple(l.strip().split("/")[1:]) for l in open(SPLIT) if l.strip()]


def write_pred(arm_dir, n, M):   # M (49,4,4) OpenCV c2w (eval world) → ref json 복사 + transform_matrix 교체 (r943 gen 과 같은 형식)
    ref = json.load(open(ref_json(n)))
    for f, m in zip(ref["frames"], M):
        f["transform_matrix"] = (m @ GL).tolist()
    json.dump(ref, open(f"{arm_dir}/test/{n}_transforms_pred.json", "w"))
    for suf in ("_transforms_ref.json", "_caption.json"):
        q = f"{arm_dir}/test/{n}{suf}"
        src = ref_json(n) if suf == "_transforms_ref.json" else f"{REF}/test/{n}{suf}"
        if evsrc.nolink():   # [11-14] symlink 대신 경로만 모아 finish 에서 evsrc.json
            if os.path.exists(src):
                _NL.setdefault(arm_dir, {}).setdefault("ref" if suf == "_transforms_ref.json" else "caption", {})[n] = os.path.realpath(src)
            continue
        if not os.path.lexists(q) and os.path.exists(src):
            os.symlink(os.path.realpath(src), q)


_NL = {}   # [11-14 nolink] arm_dir → {kind: {name: 경로}}


def finish(arm_dir, names):
    if evsrc.nolink():
        evsrc.write_paths(arm_dir, names, _NL.pop(arm_dir, {}))
    open(f"{arm_dir}/test_valid.txt", "w").write("\n".join(names) + "\n")


def arm_dir(a, key):
    return f"{L}/eval/{ARM[key]}" + ("_pilot" if a.pilot else "")


# ---------------------------------------------------------------- prov: 세그별 GT preset · 예측 · 일치 · anchor · 뱅크 출처
def _find_bank(v, vid, c2w):
    for rt, root in ROOTS.items():
        for pz in sorted(glob.glob(f"{root}/{v}/hole_bank_*/poses.npz")):
            if os.path.basename(os.path.dirname(pz)).startswith("hole_bank_r1002"):
                continue
            z = np.load(pz, allow_pickle=True); ids = [str(x) for x in z["variant_id"]]
            for i, x in enumerate(ids):
                if x == vid and np.abs(z["cam_c2w"][i] - c2w).max() < 1e-3:
                    return rt, os.path.basename(os.path.dirname(pz))
    return None, None


def prov(a):
    P = {(r["v"], r["k"]): r for r in map(json.loads, open(PRED))}; out = []; cnt = collections.Counter(); cache = {}
    if MS:   # [multiseed] GT 뱅크 출처 (root·bank) 는 GT 만의 함수 → 앞서 구한 segs_vlm*.json 재사용 (없는 세그만 _find_bank)
        for f in glob.glob(f"{L}/segs_vlm*.json"):
            cache.update({(e["v"], e["k"]): (e["root"], e["bank"]) for e in json.load(open(f)) if e.get("root")})
    for v, k in segs():
        x = gseg(v, k); r = P.get((v, k)); d = gload(v)
        tp = np.load(f"{d['D']}/target_poses.npz", allow_pickle=True); vid = {str(kk): str(vv) for kk, vv in zip(tp["keys"], tp["variant_id"])}.get(k, "")
        if RC:   # [RC] GT = ReCamMaster 실제 카메라 (variant_id 는 r651_<scene>_<k>), anchor = prompts 의 variant_id 앞머리 (dyn_0)
            vid = d["P"][k].get("variant_id", "dyn_0__gt_external")
        pred = (r or {}).get("pred"); gt = x["preset"]
        pf = pred if pred else ("static_look_at" if x["grp"] == "oc" else "static_hold")   # 목록 밖 답 → 정지 (R983 _pred_map 규칙과 같음)
        match = pred is not None and (pred == gt or ALIAS.get(pred, pred) == ALIAS.get(gt, gt))
        e = dict(v=v, k=k, grp=x["grp"], gt=gt, pred=pred, pred_fit=pf, match=bool(match), alias=bool(match and pred != gt), variant_id=vid,
                 anchor=vid.split("__")[0], root=None, bank=None)
        if not match:
            e["root"], e["bank"] = ("rc", "gt_external") if RC else (cache.get((v, k)) or _find_bank(v, vid, x["c2w_bank"]))
            cnt["bank_found" if e["root"] else "bank_notfound"] += 1
        cnt["match_alias" if e["alias"] else ("match" if match else ("wrong_none" if pred is None else "wrong"))] += 1
        out.append(e)
    json.dump(out, open(f"{L}/segs{X}.json", "w")); log(f"prov {len(out)} {dict(cnt)}")
    log(f"wrong 출처 root·bank: {collections.Counter((e['root'], e['bank']) for e in out if not e['match']).most_common(12)}")


def pick(a):   # 파일럿 = 틀린 세그 a.pilot//2 + 맞은 세그 나머지 (영상 정렬 순 앞에서)
    S = json.load(open(f"{L}/segs{X}.json"))
    if not a.pilot:
        return S
    w = [e for e in S if not e["match"]][: a.pilot // 2]; m = [e for e in S if e["match"]][: a.pilot - len(w)]
    return w + m


# ---------------------------------------------------------------- (A) TrackHold
def trackhold(a):
    D = arm_dir(a, "th"); os.makedirs(f"{D}/test", exist_ok=True); names, cnt, diff = [], collections.Counter(), []
    E = pick(a) if (a.pilot or os.path.isfile(f"{L}/segs{X}.json")) else [dict(v=v, k=k) for v, k in segs()]   # [TRU] prov 전에도 (TrackHold 는 예측 불필요)
    for e in E:
        x = gseg(e["v"], e["k"]); n = f"dynpose_{e['v']}_{e['k']}"; H = np.tile(np.eye(4), (49, 1, 1))
        if x["grp"] == "oc" and x["p"] is not None:
            H[:, :3, 3] = x["p"] - x["p"][0]; cnt["oc_track"] += 1     # follow 1.0 · 모양 identity · 회전 고정
        else:
            cnt["oc_notrack_static" if x["grp"] == "oc" else "free_static"] += 1
        write_pred(D, n, H); names.append(n)
        o = f"{R}/tmp/r943/eval/TrackHold/test/{n}_transforms_pred.json"   # R943 출력과 대조
        if os.path.isfile(o):
            diff.append(float(np.abs(np.array([f["transform_matrix"] for f in json.load(open(o))["frames"]]) - H @ GL).max()))
        st = f"{R}/tmp/r888/eval_static/test/{n}_transforms_pred.json"   # Static 행 (ref 첫 프레임 반복) 과 free 대조
        if x["grp"] != "oc" and os.path.isfile(st):
            cnt["free_vs_static_maxdiff<1e-5"] += float(np.abs(np.array([f["transform_matrix"] for f in json.load(open(st))["frames"]]) - H @ GL).max()) < 1e-5
    finish(D, names); log(f"trackhold {len(names)} {dict(cnt)} · R943 TrackHold 대조 max|Δ| {max(diff) if diff else None} (n={len(diff)})")


# ---------------------------------------------------------------- (B) LLMFit 뱅크
def bankprep(a):
    W = [e for e in pick(a) if not e["match"] and not (X and e["pred"] is None)];   # [VLM] 목록 밖 답은 fit 안 함 (TrackHold)
    anc, frc, vids = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(set)
    for e in W:
        if not e["root"]:
            continue
        if e["anchor"] not in anc[e["v"]]:
            anc[e["v"]].append(e["anchor"])
        if e["pred_fit"] not in frc[e["v"]]:
            frc[e["v"]].append(e["pred_fit"])
        vids[e["root"]].add(e["v"])
    tag = X + ("_pilot" if a.pilot else "")
    _bankcfg(anc, frc, vids, tag)
    log(f"bankprep{tag} 세그 {len(W)} (출처 없음 {sum(not e['root'] for e in W)}) 영상 nd {len(vids['nd'])} v5 {len(vids['v5'])}")


def _bankcfg(anc, frc, vids, tag):   # bankprep 의 파일 쓰기 (anchor·force 목록 · cfg_<rt><tag> · videos_<rt><tag>) — [multiseed] msprep 도 같은 것을 탄다
    json.dump(anc, open(f"{L}/anchor_ids{tag}.json", "w"), indent=0); json.dump(frc, open(f"{L}/force_presets{tag}.json", "w"), indent=0)
    for rt in ROOTS:
        if RC:   # [RC] v5f_r9gte (= v6 VLM+fit 과 같은 체인) · output_root = ReCam graph · eval_data = ReCam eval · anchor 연속성 seg = ReCam seg_instances
            base = json.load(open(f"{DS}/configs/bank/v5f_r9gte.json")); base["output_root"] = f"{RCB}/graph"; base["eval_data"] = f"{RCB}/eval"
            base["route"]["args"] = list(base["route"]["args"]) + ["--anchor_seg_root", f"{RCB}/eval/eval_data/seg_instances"]
        elif TRU:   # r677 (fit·tau 체인) + r675 route 인자 + anchor·force 파일 (route 를 덮으면 통째로 다시 써야 하므로 r675 것을 복사)
            r675 = json.load(open(f"{DS}/configs/bank/r675_trumans_g20_gate_t10.json"))
            base = {"extends": "r677_trumans_g20_both.json", "route": {"args": list(r675["route"]["args"]) + ["--anchor_ids_file", "", "--force_presets_file", "", "--anchor_ids_first_valid"]}}
        else:
            base = json.load(open(f"{DS}/configs/bank/v5f_r9gte{'_v5' if rt == 'v5' else ''}.json"))
        ar = base["route"]["args"]
        ar[ar.index("--anchor_ids_file") + 1] = f"{L}/anchor_ids{tag}.json"; ar[ar.index("--force_presets_file") + 1] = f"{L}/force_presets{tag}.json"
        ar.remove("--anchor_ids_first_valid")   # 영상 하나에 틀린 세그 anchor 가 여럿일 수 있다 → 전부 사용
        base["extends"] = f"{DS}/configs/bank/{base['extends']}"   # 절대 경로 (run_bank load_config 가 path.join(dirname, parent) — config 는 tmp 에 둔다)
        base.update(_why="R1002 LLM+fitting — LLM 예측 preset 이 GT 와 다른 v6 test 세그를 GT 세그 anchor 위에 예측 preset 으로 fit (v5f_r9gte = R764 test 재fit 체인 그대로, anchor·preset 목록만)",
                    generation=f"{GEN}{tag}", tau_bank_dir=f"bank_{GEN}{tag}", bank_dir=f"hole_bank_{GEN}{tag}")
        base["route"]["out"] = f"preset_route_{GEN}{tag}.json"
        json.dump(base, open(f"{L}/cfg_{rt}{tag}.json", "w"), indent=2, ensure_ascii=False)
        open(f"{L}/videos_{rt}{tag}.txt", "w").write("\n".join(sorted(vids[rt])) + "\n")


def msprep(a):   # [11-13 multiseed] seed 별 prov (segs_vlm_ms<s>.json) 를 모아, 기존 r3_once 세대가 시도 안 한 (영상, anchor, 예측 preset) 만 새 세대 (MSX) 로 fit
    anc, frc, vids, rep_ = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(set), {}
    for s in a.ms_seeds.split(","):
        c = collections.Counter(); new = set()
        for e in json.load(open(f"{L}/segs{VP}_ms{s}.json")):
            if e["match"] or e["pred"] is None or not e["root"]:
                c["gt" if e["match"] else ("none_answer" if e["pred"] is None else "no_source_bank")] += 1; continue
            key = (e["v"], e["anchor"], e["pred_fit"])
            if key in attempted(VP):
                c["reuse"] += 1; continue
            c["new"] += 1; new.add(key)
            anc[e["v"]] += [e["anchor"]] if e["anchor"] not in anc[e["v"]] else []; frc[e["v"]] += [e["pred_fit"]] if e["pred_fit"] not in frc[e["v"]] else []; vids[e["root"]].add(e["v"])
        rep_[s] = dict(c, new_combos=len(new)); log(f"msprep s{s} {dict(c)} 새 조합 {len(new)}")
    _bankcfg(anc, frc, vids, MSX)
    for rt in ROOTS:   # 세대 이름 = r1002v_vlm_ms (GEN+tag) — 기존 hole_bank_r1002v_vlm 와 다른 폴더
        log(f"msprep cfg_{rt}{MSX}.json 세대 {json.load(open(f'{L}/cfg_{rt}{MSX}.json'))['bank_dir']} 영상 {len(vids[rt])}")
    json.dump(dict(per_seed=rep_, videos={rt: len(vids[rt]) for rt in ROOTS}, combos_forced=sum(len(anc[v]) * len(frc[v]) for v in anc)), open(f"{L}/msprep{MSX}.json", "w"), indent=1)


def bank(a):   # run_bank 을 screen 으로 (GPU 당 shard 2 개까지). 끝 문자열 '=== R1002 bank … DONE ==='
    tag = X + ("_pilot" if a.pilot else ""); gpus = a.gpu.split(","); jobs = []
    for rt in ROOTS:
        if open(f"{L}/videos_{rt}{tag}.txt").read().strip():
            jobs += [(rt, s, a.shards) for s in range(a.shards)]
    for i, (rt, s, ns) in enumerate(jobs):
        g = gpus[i % len(gpus)]; o = f"{L}/bank{tag}_{rt}_s{s}.out"
        cfg = f"{L}/cfg_{rt}{tag}.json"
        cmd = (f"cd {DS} && {PV} exec/run_bank.py --config {cfg} --videos {L}/videos_{rt}{tag}.txt --log_dir {L}/bank_logs{tag} --gpu {g} --exec inproc "
               f"--num_shards {ns} --shard_id {s} > {o} 2>&1; echo '=== R1002 bank {rt} s{s} DONE ===' >> {o}")
        subprocess.run(["screen", "-dmS", f"r1002{tag}_{rt}_{s}", "bash", "-c", cmd], check=True); log(f"screen r1002{tag}_{rt}_{s} gpu {g} → {o}")


def bankfix(a):   # [11-13 사용자] VLM+fitting 실패 세그 (no_variant · route 무앵커) 재fit — 그 영상에 빠진 preset 만 강제 (track 게이트 끔: tau --no_track_dynamic_only · --track_min_drift_u 0,
    # route --anchor_gap_max -1). 기존 CLI 옵션만 씀 (tracked 코드 변경 없음). 세대 = <GEN>fix → hole_bank_<GEN>fix<tag>. limited 상태 행도 emit 된 것은 그대로 씀.
    sys.path.insert(0, f"{DS}/exec"); import run_bank as RB
    tag = X; Rr = json.load(open(f"{L}/llmfit{tag}_segs.json"))
    W = [e for e in Rr if (e.get("fail") or "").startswith(("no_variant", "no_hole_bank")) and e.get("root")]
    _fixcfg(W, tag)


def msfix(a):   # [11-13 multiseed] seed 별 llmfit (use_fix 0) 실패 중 기존 재fit 세대 (_vlm_fix) 가 시도 안 한 조합만 → bankfix 와 같은 재fit cfg (세대 r1002vfix_vlm_ms)
    W, seen = [], set()
    for s in a.ms_seeds.split(","):
        for e in json.load(open(f"{L}/llmfit{VP}_ms{s}_segs.json")):
            key = (e["v"], e["anchor"], e["pred_fit"])
            if (e.get("fail") or "").startswith(("no_variant", "no_hole_bank")) and e.get("root") and key not in attempted(VP + "_fix") and key not in seen:
                seen.add(key); W.append(e)
    _fixcfg(W, MSX)


def _fixcfg(W, tag):   # bankfix 의 cfg 쓰기 (cfg_<rt><tag>.json 를 바탕으로 track 게이트·연속성 필터 끔)
    sys.path.insert(0, f"{DS}/exec"); import run_bank as RB
    anc, frc, vids = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(set)
    for e in W:
        anc[e["v"]] += [e["anchor"]] if e["anchor"] not in anc[e["v"]] else []; frc[e["v"]] += [e["pred_fit"]] if e["pred_fit"] not in frc[e["v"]] else []; vids[e["root"]].add(e["v"])
    json.dump(anc, open(f"{L}/anchor_ids{tag}_fix.json", "w"), indent=0); json.dump(frc, open(f"{L}/force_presets{tag}_fix.json", "w"), indent=0)
    for rt in ROOTS:
        c = RB.load_config(f"{L}/cfg_{rt}{tag}.json"); ra = list(c["route"]["args"]); ta = list(c["tau"]["args"])
        ra[ra.index("--anchor_ids_file") + 1] = f"{L}/anchor_ids{tag}_fix.json"; ra[ra.index("--force_presets_file") + 1] = f"{L}/force_presets{tag}_fix.json"
        if "--anchor_gap_max" in ra:
            ra[ra.index("--anchor_gap_max") + 1] = "-1"
        if "--track_min_drift_u" in ta:
            ta[ta.index("--track_min_drift_u") + 1] = "0"
        ta = [x for x in ta if x != "--track_dynamic_only"] + ["--no_track_dynamic_only"]
        c.update(route=dict(c["route"], args=ra, out=f"preset_route_{GEN}fix{tag}.json"), tau=dict(c["tau"], args=ta), generation=f"{GEN}fix{tag}",
                 tau_bank_dir=f"bank_{GEN}fix{tag}", bank_dir=f"hole_bank_{GEN}fix{tag}", _why="R1002 VLM+fitting 실패 세그 재fit (빠진 preset 만 강제 · track 게이트 끔 · 연속성 필터 끔)")
        c.pop("extends", None); json.dump(c, open(f"{L}/cfg_{rt}{tag}_fix.json", "w"), indent=2, ensure_ascii=False)
        open(f"{L}/videos_{rt}{tag}_fix.txt", "w").write("\n".join(sorted(vids[rt])) + "\n")
    log(f"bankfix{tag} 세그 {len(W)} 영상 " + " ".join(f"{rt} {len(vids[rt])}" for rt in ROOTS))


def _bank_rows(root, v, gen):
    pz = f"{root}/{v}/hole_bank_{gen}/poses.npz"; cs = f"{root}/{v}/hole_bank_{gen}/bank.csv"
    if not os.path.isfile(pz):
        return None, None
    z = np.load(pz, allow_pickle=True); rows = {r["variant_id"]: r for r in csv.DictReader(open(cs))} if os.path.isfile(cs) else {}
    return {str(x): z["cam_c2w"][i] for i, x in enumerate(z["variant_id"])}, rows


def llmfit(a):
    D = arm_dir(a, "lf"); os.makedirs(f"{D}/test", exist_ok=True); tag = X + ("_pilot" if a.pilot else ""); names, cnt, rec = [], collections.Counter(), []
    for e in pick(a):
        n = f"dynpose_{e['v']}_{e['k']}"; x = gseg(e["v"], e["k"]); src = None
        if e["match"]:
            M = x["c2w"]; src = "gt"
        else:
            why = "no_source_bank" if not e["root"] else None
            if X and e["pred"] is None:
                why = "none_answer"
            gb, gf = f"{GEN}{tag}", f"{GEN}fix{tag}"
            if MS and not RC and not why:   # [11-14 ms5x] rc·cs 는 seed 별 세대 (gb = r1002v_<data>_vlm_ms<s>) 그대로 · [multiseed] 기존 세대가 이미 시도한 조합은 그 결과 (성공·실패 그대로) 재사용, 새 조합만 공유 ms 세대
                key = (e["v"], e["anchor"], e["pred_fit"]); e["reuse"] = key in attempted(VP); e["reuse_fix"] = key in attempted(VP + "_fix")
                gb = f"{GEN}{VP}" if e["reuse"] else f"{GEN}{MSX}"; gf = f"{GEN}fix{VP}" if e["reuse_fix"] else f"{GEN}fix{MSX}"; cnt["ms_reuse" if e["reuse"] else "ms_new"] += 1
            if not why:
                cams, rows = _bank_rows(ROOTS[e["root"]], e["v"], gb)
                if cams is None:
                    why = "no_hole_bank"
                else:
                    c = [vid for vid in cams if vid.split("__")[0] == e["anchor"] and vid.split("__")[1] == e["pred_fit"]]
                    sfx = e["variant_id"].split("__")[-1][:4]                                     # GT 와 같은 종류 (shot·shotcls·motion) 우선
                    c.sort(key=lambda vid: (vid.split("__")[-1][:4] != sfx, vid))
                    if not c and a.use_fix:   # [11-13] 재fit 세대 (bankfix) 에서 찾기 → src fit_forced
                        cf, rf = _bank_rows(ROOTS[e["root"]], e["v"], gf)
                        cc = [vid for vid in (cf or {}) if vid.split("__")[0] == e["anchor"] and vid.split("__")[1] == e["pred_fit"]]
                        if cc:
                            cams, rows, c = cf, rf, sorted(cc); e["forced"] = True
                    if not c:
                        why = "no_variant(" + ",".join(sorted({r.get("status", "?") for vid, r in rows.items() if vid.split("__")[0] == e["anchor"]})) + ")" if rows else "no_variant"
                    else:
                        M = cams[c[0]]; e["fit_variant"] = c[0]; st = (rows or {}).get(c[0], {}).get("status", "")
                        src = "fit_forced" if e.get("forced") else ("fit_limited_last" if "limited" in st or "blocked" in st else "fit")
            if why and X:   # [VLM] 목록 밖 답 · fit 실패 → TrackHold 카메라 (같은 ref world)
                f = f"{L}/eval/{ARM['th']}/test/{n}_transforms_pred.json"   # 전량 TrackHold (파일럿이어도)
                M = np.array([fr["transform_matrix"] for fr in json.load(open(f))["frames"]]) @ np.linalg.inv(GL); src = "fallback_trackhold"; e["fail"] = why; cnt[f"fail:{why.split('(')[0]}"] += 1
            elif why:
                f = f"{PM_FALLBACK}/test/{n}_transforms_pred.json"
                M = np.array([fr["transform_matrix"] for fr in json.load(open(f))["frames"]]) @ np.linalg.inv(GL); src = "fallback_presetmath"; e["fail"] = why; cnt[f"fail:{why.split('(')[0]}"] += 1
        cnt[src] += 1; write_pred(D, n, M); names.append(n); rec.append({**e, "src": src})
    finish(D, names); json.dump(rec, open(f"{L}/llmfit{tag}_segs.json", "w")); log(f"llmfit{tag} {len(names)} {dict(cnt)}")


# ---------------------------------------------------------------- 채점 = tmp/r960 단계 재사용 (전역만 바꿔 호출)
def _r960(a):
    sys.path.insert(0, f"{R}/camera_generation/pipelines/r960"); import run as R960
    R960.L = L; R960.SFX = "_pilot" if a.pilot else ""; R960.ARMS = {(k.split("=", 1)[0] if "=" in k else os.path.basename(arm_dir(a, k))): (k.split("=", 1)[1] if "=" in k else arm_dir(a, k)) for k in a.arms.split(",")}   # [multiseed] name=dir 도 받음; R960.SFX += a.sfx_extra
    if a.r960_sfx:   # [11-13 fill-gaps] --r960_sfx 1 이면 --sfx_extra 를 r960 출력 폴더 (res·boxsif·score) 접미사로 (기본 0 = 예전 그대로 접미사 없음)
        R960.SFX += a.sfx_extra
    return R960


def score(a): _r960(a).score(a)
def boxsif(a): _r960(a).boxsif(a)
def tagclatr(a): _r960(a).tagclatr(a)
def inview(a): _r960(a).inview(a)


# ---------------------------------------------------------------- [TRU] TRUMANS 채점 = tmp/r970 score (r878 mesh 1) · boxsif · meshsif · tmp/r970 inview · tmp/r990 tagclatr 와 같은 명령, 목록만 trackh01
def tscore(a):
    TL = f"{C6}/seg_list_dynpose_test_truall_trackh01.txt"; keep = {"dynpose_" + "_".join(l.strip().split("/")[1:]) for l in open(TL) if l.strip()}
    ents = f"{L}/entries_oc_trackh01.txt"
    if not os.path.isfile(ents):
        open(ents, "w").write("\n".join(e for e in open(f"{R}/tmp/r970/entries_oc_truall.txt").read().split() if e in keep) + "\n")
    arms = {os.path.basename(arm_dir(a, k)): arm_dir(a, k) for k in a.arms.split(",")}; st = a.sfx_extra; W = f"{L}/tscore{st}"; os.makedirs(W, exist_ok=True)
    fq = lambda: subprocess.run(["lfs", "quota", "-p", "1002", "/data1"], capture_output=True, text=True).stdout.split("\n")[-2].split()[5]
    for step in a.tsteps.split(","):
        log(f"tscore{st} {step} 시작 · files {fq()}")
        if step == "score":
            sh(f"tscore{st}", [PV, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", "r1002", "--arms", ",".join(f"{k}@vlm={v}" for k, v in arms.items()), "--score_work", f"{W}/score",
                               "--res", f"{W}/res", "--stages", "split,clatr,traj,scene,table", "--ckpts", "v6vlm", "--sif", "0", "--mesh", "1", "--gpu", a.gpu, "--scene_workers", "8", "--seg_list", TL])
        elif step == "boxsif":
            af = f"{W}/arms_box.txt"; open(af, "w").write("".join(f"{k}={v}\n" for k, v in arms.items()))
            sh(f"tboxsif{st}", [PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", ents, "--out", f"{W}/boxsif", "--workers", "16"], cwd=DS)
        elif step == "meshsif":
            sh(f"tmeshsif{st}", [PV, "-u", "eval/scene_score.py", *sum([["--arm", f"{k}@vlm={v}"] for k, v in arms.items()], []), "--out", f"{W}/meshsif", "--mesh_meta_recon", "1",
                                 "--graph_root", f"{DS}/out_trumans", "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite", "--corpus", C6, "--prompts_name", "prompts_vlmfin.json",
                                 "--ref_eval_dir", REF, "--coll", "", "--sif", "mesh", "--entries", ents, "--workers", "8"], cwd=DS, env={"CUDA_VISIBLE_DEVICES": a.gpu, "OMP_NUM_THREADS": "8"})
        elif step == "inview":
            sh(f"tinview{st}", [PV, "eval/subject_inview.py", *sum([["--arm", f"{k}={v}"] for k, v in arms.items()], []), "--tru", "1", "--cloud_source", "memory",
                                "--graph_root", f"{DS}/out_trumans", "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite", "--ref_eval_dir", REF, "--entries", ents,
                                "--out", f"{W}/inview", "--gpu", a.gpu, "--workers", str(a.workers), "--threads", "4"], cwd=DS, env={"OMP_NUM_THREADS": "4"})
        elif step == "tagclatr":
            sh(f"ttagclatr{st}", [PL, "tagclatr.py", "--arms", ",".join(f"tru_{k}={v}" for k, v in arms.items()), "--texts", "tag", "--gpu", a.gpu, "--tag_dir", f"{R}/tmp/r990/tagtext_tru"], cwd=f"{R}/tmp/r931")
        log(f"tscore{st} {step} 끝 · files {fq()}")


def inviewq(a):   # [11-13 사용자 "SiF visible … 돌릴 수 있을 때 최대한"] inview 를 entries n 조각으로 나눠 tmp/gpuq/queue.jsonl 에 job 으로 (출력 W/inview_c<i>, 병합은 표 단계)
    k = a.arms; nm = os.path.basename(arm_dir(a, k)); D = arm_dir(a, k); n = a.chunks; tag = f"{X}_{k}"; Q = f"{R}/tmp/gpuq/queue.jsonl"
    if RC:
        ents = open(rc_oc_entries()).read().split()
        extra = ["--ref_eval_dir", REF, "--graph_root", f"{RCB}/graph", "--eval_data", f"{RCB}/eval", "--corpus", f"{RCB}/corpus", "--prompts_name", RCP, "--cloud_source", "memory"]
    elif TRU:
        TL = f"{C6}/seg_list_dynpose_test_truall_trackh01.txt"; keep = {"dynpose_" + "_".join(l.strip().split("/")[1:]) for l in open(TL) if l.strip()}
        ents = [e for e in open(f"{R}/tmp/r970/entries_oc_truall.txt").read().split() if e in keep]
        extra = ["--tru", "1", "--cloud_source", "memory", "--graph_root", f"{DS}/out_trumans", "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite", "--ref_eval_dir", REF]
    else:
        ents = open(f"{R}/tmp/r948/ent_inv_all.txt").read().split()
        extra = ["--ref_eval_dir", [l.split("=", 1)[1].strip() for l in open(f"{R}/tmp/r878/arms.txt") if l.startswith("ndTSG@vlm=")][-1]]
    W = f"{L}/inviewq{tag}"; os.makedirs(W, exist_ok=True)
    for i in range(n):
        ef = f"{W}/ents_{i}.txt"; open(ef, "w").write("\n".join(ents[i::n]) + "\n")
        cmd = " ".join([PV, "eval/subject_inview.py", "--arm", f"{nm}={D}", *extra, "--entries", ef, "--out", f"{W}/c{i}", "--gpu", "{GPU}", "--workers", str(a.workers), "--threads", "4"])
        job = dict(id=f"{a.qpre}inv{tag}_{i}", cmd=f"OMP_NUM_THREADS=4 {cmd}", mem_gb=a.inv_mem or 8 * a.workers, gpus="0123", prio=a.prio, train=False, cwd=DS, desc=f"R1002 SiF visible {nm} 조각 {i}/{n}")
        open(Q, "a").write(json.dumps(job, ensure_ascii=False) + "\n")
    log(f"inviewq {nm} {len(ents)} entries → {n} job (queue) · out {W}/c*")


# ---------------------------------------------------------------- [RC] ReCam 채점 = tmp/sotagap score (clatr·scene esdf) + tmp/r998 stage_boxsif_relab (_oc_relab) + r998 tagclatr (rx6r_ 접두) 와 같은 명령
RC_TAG = f"{R}/tmp/r998/sota_r998_rc_first49_x600/text_tag"; RC_PRE = "rx6r"; RC_TABLE = f"{R}/results/20261112_recam_r998_rc_first49_x600/recam_sota_compare_pct.csv"   # x600 기준 표 (relab 채택 병합판)
CLATR_V6VLM = f"{R}/camera_generation/latentcam/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"


def rc_oc_entries():
    f = f"{L}/{os.path.basename(RCB)}_entries_oc{OC_ENT_TAG}.txt"   # [11-13 fill-gaps] --oc_ent_tag _n600 = 새 캐시 파일 (기본 "" = 예전 파일)
    if not os.path.isfile(f):
        out = [f"dynpose_{v}_{k}" for v, k in segs() if rload(v)["P"][k]["aim"] == "look_at"]   # sotagap oc_entries 와 같은 정의 (aim look_at)
        open(f, "w").write("\n".join(out) + "\n")
    return f


def srccam(a):   # [11-13 fill-gaps] RC·CS Source camera 행: pose.npz (source 영상 w2c, recon world, C[0]=I) 의 상대운동 W_t·W_0⁻¹ 을 GT 첫 프레임 E0 위에 (= camera_generation/pipelines/camsteer/run.py srccam · tmp/trugs src 와 같은 식)
    assert RC, "--data rc|cs 전용"
    D = arm_dir(a, "srccam"); os.makedirs(f"{D}/test", exist_ok=True); names = []
    for v, k in segs():
        n = f"dynpose_{v}_{k}"; rf = ref_json(n)
        if not os.path.isfile(rf):
            continue
        e = np.load(f"{RCB}/corpus/dynpose/{v}/da3/pose.npz")["extrinsics"].astype(np.float64); W = np.tile(np.eye(4), (len(e), 1, 1)); W[:, :3, :4] = e
        E0 = np.linalg.inv(np.array(json.load(open(rf))["frames"][0]["transform_matrix"], np.float64) @ GL)
        write_pred(D, n, np.linalg.inv(W @ np.linalg.inv(W[0]) @ E0)); names.append(n)   # write_pred 가 @GL (OpenGL) 로 돌린다
    finish(D, names); log(f"srccam {a.data} {len(names)}/{len(segs())} → {D}")


def rscore(a):
    k = a.arms; nm = os.path.basename(arm_dir(a, k)); D = arm_dir(a, k); W = f"{L}/rscore{X}_{k}"; os.makedirs(W, exist_ok=True)
    G, EV, COR = f"{RCB}/graph", f"{RCB}/eval", f"{RCB}/corpus"   # sotagap EVR = <B>/eval
    for step in a.tsteps.split(","):
        if step == "clatr":
            sh(f"rclatr{X}_{k}", [PL, "scripts/eval/clatr_score_dir.py", f"{nm}={D}", "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force", "--out_json", f"{W}/clatr.json"],
               cwd=f"{R}/camera_generation/latentcam", env={"PYTHONPATH": ".:main", "CUDA_VISIBLE_DEVICES": a.gpu})
        elif step == "scene":
            sh(f"rscene{X}_{k}", [PV, "-u", "eval/scene_score.py", "--arm", f"{nm}={D}", "--out", f"{W}/scene2", "--graph_root", G, "--eval_data", EV, "--corpus", COR,
                                  "--prompts_name", RCP, "--ref_eval_dir", REF, "--coll", "esdf", "--sif", "", "--workers", "4"], cwd=DS, env={"OMP_NUM_THREADS": "8", "CUDA_VISIBLE_DEVICES": a.gpu})
        elif step == "boxsif":
            af = f"{W}/arms.txt"; open(af, "w").write(f"{nm}={D}\n")
            sh(f"rboxsif{X}_{k}", [PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", rc_oc_entries(), "--ref_eval_dir", REF, "--corpus", COR, "--prompts_name", RCP,
                                   "--track_file", "target_track_oc_relab.npz", "--box_file", "subject_box_oc_relab.npz", "--out", f"{W}/boxsif", "--workers", "8", "--no_gt"], cwd=DS)
        elif step == "tagclatr":
            sh(f"rtag{X}_{k}", [PL, "tagclatr.py", "--arms", f"{RC_PRE}_{nm}={D}", "--texts", "tag", "--gpu", a.gpu, "--tag_dir", RC_TAG], cwd=f"{R}/tmp/r931")


def rtable(a):   # ReCam x600 relab SOTA 표 (results/20261113_recam_r998_rc_first49_x600_relab/recam_sota_compare_pct.csv) 행 + TrackHold · VLM+fitting
    src = RC_TABLE; rows = list(csv.reader(open(src))); H = rows[0]
    p2 = lambda v: "-" if v is None else f"{100 * v:.2f}"; f4 = lambda v: "-" if v in (None, "") else f"{float(v):.4f}"; M = lambda xs: (sum(xs) / len(xs)) if xs else None
    new, ns = [], {}
    for lab, k in ([tuple(x.split(":")[:2]) for x in a.rows.split(",")] if a.rows else (("TrackHold", "th"), ("VLM+fitting", "lf"))):
        nm = os.path.basename(arm_dir(a, k)); W = f"{L}/rscore{X}_{k}"
        if not os.path.isdir(W):
            continue
        m = list(json.load(open(f"{W}/clatr.json")).values())[0] if os.path.isfile(f"{W}/clatr.json") else {}
        sc = f"{W}/scene2/coll_esdf/per_entry.csv"   # scene2 = eval_data 경로 고친 재실행 (scene 은 첫 실행, 전부 error)
        c = [x for x in csv.DictReader(open(sc)) if not x.get("error") and x["arm"] == nm] if os.path.isfile(sc) else []
        b = [x for x in csv.DictReader(open(f"{W}/boxsif/rows.csv")) if x["arm"] == nm] if os.path.isfile(f"{W}/boxsif/rows.csv") else []
        V = {}
        for rf in sorted(glob.glob(f"{L}/inviewq{X}_{k}/c*/rows.csv")):
            for r in csv.DictReader(open(rf)):
                if r["arm"] == nm and r["inview_mean"] not in ("", "None"):
                    V.setdefault(r["name"], float(r["inview_mean"]))
        tg = f"{R}/tmp/r931/clatr/tag__{RC_PRE}_{nm}@tag.json"; tg = list(json.load(open(tg)).values())[0]["clatr/clatr_score"] if os.path.isfile(tg) else None
        new.append([lab, f4(m.get("clatr/fcd")), f4(m.get("clatr/coverage")), f4(m.get("clatr/clatr_score")), f4(tg), f4(m.get("captions/fscore")),
                    p2(M([float(x["sif_rate_b80"]) for x in b])), p2(M([float(x["sif_frac_b80"]) for x in b])), p2(M(list(V.values()))),
                    p2(M([float(x["coll_any"]) for x in c])), p2(M([float(float(x["coll_static_frac"]) > 0) for x in c])), p2(M([float(float(x["coll_dyn_frac"]) > 0) for x in c]))])
        ns[lab] = dict(clatr=m.get("n"), sif=len(b), coll=len(c), inview=len(V))
    i = next(j for j, r in enumerate(rows) if r[0] == "Ours (T+S+G)")
    out = rows[:i] + new + rows[i:]; o = a.out_name if a.out_name.startswith("/") else src.replace(".csv", a.out_name or "_trackhold_vlmfit.csv")   # [11-13 fill-gaps] 절대 경로면 그 파일로
    os.makedirs(os.path.dirname(o), exist_ok=True)
    csv.writer(open(o, "w", newline="", encoding="utf-8")).writerows(out); json.dump(ns, open(o.replace(".csv", "_n.json"), "w"), indent=1, ensure_ascii=False)
    log(o); log(json.dumps(ns, ensure_ascii=False)); [log(",".join(r)) for r in out]


def ttable(a):   # TRUMANS 표: sota_compare_TRUMANS_ptworld_trackh01_pct.tsv 열 그대로 (trackh01 세그 평균), Ours·GT 행은 그 표에서 복사
    TL = f"{C6}/seg_list_dynpose_test_truall_trackh01.txt"; keep = {"dynpose_" + "_".join(l.strip().split("/")[1:]) for l in open(TL) if l.strip()}
    M = lambda xs: (sum(xs) / len(xs)) if xs else None; pc = lambda v: "-" if v in (None, "") else f"{100 * float(v):.2f}"; f4 = lambda v: "-" if v in (None, "") else f"{float(v):.4f}"
    old = {r["model"]: r for r in csv.DictReader(open(f"{R}/results/20261108_main_table/sota_compare_TRUMANS_ptworld_trackh01_pct.tsv"), delimiter="\t")}
    H = list(old["GT"].keys()); out = [H]
    for lab, k, st in ([tuple(x.split(":")) for x in a.rows.split(",")] if a.rows else (("TrackHold", "th", a.th_sfx), ("VLM+fitting", "lf", a.lf_sfx))):   # [11-13] --rows "VLM+MathPreset:pm3s:_trupm3s"
        nm = os.path.basename(arm_dir(a, k)); W = f"{L}/tscore{st}"
        if not os.path.isdir(W):
            continue
        T = next(r for r in csv.DictReader(open(f"{W}/res/table.tsv"), delimiter="\t") if r["arm"].split("@")[0] == nm and r["part"] == "tru")
        Tm = next(r for r in csv.DictReader(open(f"{W}/res/table.tsv"), delimiter="\t") if r["arm"].split("@")[0] == nm and r["part"] == "tru_mesh")
        B = [r for r in csv.DictReader(open(f"{W}/boxsif/rows.csv")) if r["arm"] == nm and r["name"] in keep]
        Ms = [r for r in json.load(open(f"{W}/meshsif/sifmesh/chunk_all.json"))["rows"] if r["arm"] == f"{nm}@vlm" and r["name"] in keep]
        V = {}   # inview: tscore 안 (W/inview) + 대기열 조각 (inviewq*/c*) 병합, 세그당 하나
        for rf in [f"{W}/inview/rows.csv"] + sorted(glob.glob(f"{L}/inviewq{X}_{k}/c*/rows.csv")):
            if os.path.isfile(rf):
                for r in csv.DictReader(open(rf)):
                    if r["arm"] == nm and r["name"] in keep and r["inview_mean"] not in ("", "None"):
                        V.setdefault(r["name"], float(r["inview_mean"]))
        V = list(V.values())
        pcf = f"{R}/tmp/r931/ev/tru_{kvmap(a.tag_map).get(k, nm)}@tag/preds_pcf.csv"   # [11-13 fill-gaps] --tag_map lf=VLMFit_tru_r1002_lf2 (기본 = arm 이름)
        ct = M([float(r["captions/score"]) for r in csv.DictReader(open(pcf)) if r["filename"][5:-len("_transforms_ref.")] in keep]) if os.path.isfile(pcf) else None
        out.append([lab, T["n_eval"], f4(T["v6vlm:fcd"]), f4(T["v6vlm:coverage"]), f4(T["v6vlm:clatr_score"]), f4(ct), f4(T["v6vlm:cap_F"]),
                    pc(M([float(x["sif_rate_b80"]) for x in B])), pc(M([float(x["sif_frac_b80"]) for x in B])), pc(M(V)),
                    pc(M([float(x["sif_rate_b80"]) for x in Ms])), pc(M([float(x["sif_frac_b80"]) for x in Ms])), pc(M([float(x["sif_visible_mesh"]) for x in Ms if "sif_visible_mesh" in x])),
                    pc(T["esdf:coll_any"]), pc(T["esdf:coll_static_any"]), pc(T["esdf:coll_dyn_any"]), pc(Tm["mesh:coll_any"]), pc(Tm["mesh:coll_static_any"]), pc(Tm["mesh:coll_dyn_any"])])
        log(f"{lab} n box {len(B)} mesh {len(Ms)} vis {len(V)}")
    for lab in ("Ours (T+S+G)", "GT"):
        out.append([old[lab][h] for h in H])
    o = f"{R}/results/20261108_main_table/" + (a.out_name or "baselines_trackhold_vlmfit_TRUMANS_trackh01.tsv")
    csv.writer(open(o, "w", newline="", encoding="utf-8"), delimiter="\t").writerows(out); log(o); [log("\t".join(r)) for r in out]


def kvmap(s):   # "k=v,k2=v2" → dict (빈 문자열 = {})
    return dict(x.split("=", 1) for x in s.split(",") if x)


MLAB = {"pm2": "VLM+MathPreset (k 배율, PresetMath2)", "pm3": "VLM+MathPreset (knob 평균, subject 거리 정규화)", "pm3s": "VLM+MathPreset", "lf": "VLM+fitting"}


def mtable(a):   # [11-13] v6 VLM+MathPreset 행 (r960 채점 res_<k> · boxsif_<k> · tag · inviewq 조각) + Ours·Static·GT (TrackHold·VLM+fitting 행은 안 실음)
    pc = lambda x: f"{100 * float(x):.2f}"; H = ["model", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF rate", "SiF frac", "SiF visible", "ESDF all", "ESDF static", "ESDF dyn"]
    old = {r["model"]: r for r in csv.DictReader(open(f"{R}/results/20261108_main_table/sota_compare_v6test_v9_tagllm_pct.csv"))}; rows = [H]
    for k in a.arms.split(","):
        nm = os.path.basename(arm_dir(a, k)); sfx = ("_vlmlf2" if os.path.isdir(f"{L}/res_vlmlf2") else "_vlmlf") if k == "lf" else f"_{k}"   # VLM+fitting: 재질의·재fit 반영판 (res_vlmlf2) 우선
        sfx = kvmap(a.sfx_map).get(k, sfx); tnm = kvmap(a.tag_map).get(k, nm)   # [11-13 fill-gaps] --sfx_map pm3=_pm3c · --tag_map lf=VLMFit_r1002_lf2 (기본 빈 값 = 예전 그대로)
        T = {r["arm"].split("@")[0]: r for r in csv.DictReader(open(f"{L}/res{sfx}/table.tsv"), delimiter="\t") if r["part"] == "v6"}; t = T[nm]
        b = json.load(open(f"{L}/boxsif{sfx}/summary.json"))["summary"][nm]; b = b.get("v6", b.get("all"))
        V = {}
        for rf in sorted(glob.glob(f"{L}/inviewq{X}_{k}/c*/rows.csv")) + [f"{L}/inview{sfx}/rows.csv"]:
            if not os.path.isfile(rf):
                continue
            for r in csv.DictReader(open(rf)):
                if r["arm"] == nm and r["inview_mean"] not in ("", "None"):
                    V.setdefault(r["name"], float(r["inview_mean"]))
        tg = f"{R}/tmp/r931/clatr/tag__{tnm}@tag.json"; tg = f"{list(json.load(open(tg)).values())[0]['clatr/clatr_score']:.4f}" if os.path.isfile(tg) else "-"
        rows.append([MLAB.get(k, k), f"{float(t['v6vlm:fcd']):.4f}", f"{float(t['v6vlm:coverage']):.4f}", f"{float(t['v6vlm:clatr_score']):.4f}", tg, f"{float(t['v6vlm:cap_F']):.4f}",
                     pc(b["sif_rate_b80"]), pc(b["sif_frac_b80"]), pc(sum(V.values()) / len(V)) if V else "-", pc(t["esdf:coll_any"]), pc(t["esdf:coll_static_any"]), pc(t["esdf:coll_dyn_any"])])
        log(f"{k} n_eval {t['n_eval']} box {b.get('n')} inview {len(V)}")
    for lab in ("Ours (T+S+G)", "Static", "GT"):
        rows.append([old[lab][h] for h in H])
    out = f"{R}/results/20261108_main_table/" + (a.out_name or "baselines_vlm_mathpreset_v6.csv")   # [11-13 fill-gaps] --out_name (기본 = 예전 파일)
    csv.writer(open(out, "w", newline="", encoding="utf-8")).writerows(rows); log(out); [log(",".join(r)) for r in rows]


def ocfree(a):   # [11-13] oc / free 분리 FD·Cov·CLaTr·F1 — arm 마다 test 를 grp (prompts_cam_vlmfin) 로 나눈 링크 폴더 → clatr_score_dir (v6vlm 채점기, r878 과 같은 인자)
    G = {}
    for v, k in segs():
        x = gseg(v, k); G[f"dynpose_{v}_{k}"] = (x or {}).get("grp")
    res = {}
    for it in a.arms.split(","):
        nm, D = (it.split("=", 1) if "=" in it else (os.path.basename(arm_dir(a, it)), arm_dir(a, it)))
        for g in ("oc", "free"):
            W = f"{L}/ocfree/{nm}_{g}"; os.makedirs(f"{W}/test", exist_ok=True); names = [n for n, gg in G.items() if gg == g and os.path.exists(evsrc.path(D, n, "pred"))]
            if evsrc.nolink() or evsrc.is_view(D):   # [11-14] symlink 0 개
                evsrc.write(W, names, pred=D)
            for n in (names if not (evsrc.nolink() or evsrc.is_view(D)) else []):
                for suf in ("_transforms_pred.json", "_transforms_ref.json", "_caption.json"):
                    q = f"{W}/test/{n}{suf}"
                    if not os.path.lexists(q):
                        os.symlink(os.path.realpath(f"{D}/test/{n}{suf}"), q)
            open(f"{W}/test_valid.txt", "w").write("\n".join(names) + "\n"); oj = f"{L}/ocfree/clatr_{nm}_{g}.json"
            if not os.path.isfile(oj):
                sh(f"ocfree_{nm}_{g}", [PL, "scripts/eval/clatr_score_dir.py", f"{nm}_{g}={W}", "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force", "--out_json", oj],
                   cwd=f"{R}/camera_generation/latentcam", env={"PYTHONPATH": ".:main", "CUDA_VISIBLE_DEVICES": a.gpu})
            m = list(json.load(open(oj)).values())[0]; res[f"{nm}|{g}"] = dict(n=len(names), FD=m["clatr/fcd"], Cov=m["clatr/coverage"], CLaTr=m["clatr/clatr_score"], F1=m["captions/fscore"])
            log(f"ocfree {nm} {g} n={len(names)} FD {m['clatr/fcd']:.4f} F1 {m['captions/fscore']:.4f}")
    json.dump(res, open(f"{L}/ocfree/summary_{a.sfx_extra or 'v6'}.json", "w"), indent=1)


def diversity(a):   # [11-13 multiseed] 세그마다 seed 궤적 쌍별 평균 L2: (주) CLaTr 궤적 특징 m_pred_latents (r878 채점 parts preds.npy) · (보조) 카메라 위치 차 / S
    import itertools, torch
    arms = a.div_arms.split(",")   # 각 항목 = <arm eval 폴더>|<r878 parts ev 폴더 (preds.npy)>
    F, Pp = [], []
    for it in arms:
        ed, pd = it.split("|"); z = np.load(f"{pd}/preds.npy", allow_pickle=True).item()
        F.append({os.path.basename(fn).split("_transforms")[0]: z["m_pred_latents"][i].float().numpy() for i, fn in enumerate(z["pred_filenames"])})
        Pp.append(ed)
    names = sorted(set.intersection(*[set(f) for f in F])); fl, pl = [], []
    for n in names:
        fs = [f[n] for f in F]; fl.append(np.mean([np.linalg.norm(x - y) for x, y in itertools.combinations(fs, 2)]))
        v, k = n[len("dynpose_"):].rsplit("_", 1); D = gload(v)["D"]; Sf = f"{D}/avg_scale_context_first_cam/{k}.json"; S = float(json.load(open(Sf))) if os.path.isfile(Sf) else 1.0
        cs = [np.array([fr["transform_matrix"] for fr in json.load(open(f"{ed}/test/{n}_transforms_pred.json"))["frames"]])[:, :3, 3] for ed in Pp]
        pl.append(np.mean([np.linalg.norm(x - y, axis=1).mean() / S for x, y in itertools.combinations(cs, 2)]))
    out = dict(n=len(names), n_seeds=len(arms), clatr_feat_l2=float(np.mean(fl)), pos_l2_over_S=float(np.mean(pl)), arms=arms)
    json.dump(out, open(a.div_out, "w"), indent=1); log(f"diversity {json.dumps({k: out[k] for k in ('n', 'n_seeds', 'clatr_feat_l2', 'pos_l2_over_S')})} → {a.div_out}")


def table(a):   # arm 별 채점 폴더 = res{pilot}_{th|lf} (score 를 --arms th --sfx_extra _th 처럼 따로 돌림)
    pc = lambda x: f"{100 * float(x):.2f}"; base = "_pilot" if a.pilot else ""
    H = ["model", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF rate", "SiF frac", "SiF visible", "ESDF all", "ESDF static", "ESDF dyn"]
    old = {r["model"]: r for r in csv.DictReader(open(f"{R}/results/20261108_main_table/sota_compare_v6test_v9_tagllm_pct.csv"))}
    rows = [H]
    for lab, k in (("TrackHold", "th"), ("VLM+fitting" if X else "LLM+fitting", "lf")):
        sfx = f"{base}_{'vlmlf' if (X and k == 'lf') else k}"; nm = os.path.basename(arm_dir(a, k))
        T = {r["arm"].split("@")[0]: r for r in csv.DictReader(open(f"{L}/res{sfx}/table.tsv"), delimiter="\t") if r["part"] == "v6"}
        B = json.load(open(f"{L}/boxsif{sfx}/summary.json"))["summary"]; inv = {}
        Vr = {}   # inview: r960 단계 (inview{sfx}) + 대기열 조각 (inviewq{X}_{k}/c*) rows 병합 — summary 평균과 같은 정의 (세그 평균)
        for rf in [f"{L}/inview{sfx}/rows.csv"] + sorted(glob.glob(f"{L}/inviewq{X}_{k}/c*/rows.csv")):
            if os.path.isfile(rf):
                for r in csv.DictReader(open(rf)):
                    if r["arm"] == nm and r["inview_mean"] not in ("", "None"):
                        Vr.setdefault(r["name"], float(r["inview_mean"]))
        if Vr:
            inv[nm] = dict(n=len(Vr), inview_mean=sum(Vr.values()) / len(Vr))
        t = T[nm]; b = B[nm].get("v6", B[nm].get("all"))
        tg = f"{R}/tmp/r931/clatr/tag__{nm}@tag.json"; tg = f"{list(json.load(open(tg)).values())[0]['clatr/clatr_score']:.4f}" if os.path.isfile(tg) else "-"
        rows.append([lab, f"{float(t['v6vlm:fcd']):.4f}", f"{float(t['v6vlm:coverage']):.4f}", f"{float(t['v6vlm:clatr_score']):.4f}", tg, f"{float(t['v6vlm:cap_F']):.4f}",
                     pc(b["sif_rate_b80"]), pc(b["sif_frac_b80"]), pc(inv[nm]["inview_mean"]) if inv.get(nm, {}).get("inview_mean") is not None else "-",
                     pc(t["esdf:coll_any"]), pc(t["esdf:coll_static_any"]), pc(t["esdf:coll_dyn_any"])]); log(f"{lab} n_eval {t['n_eval']} boxsif n {b.get('n')} inview n {inv.get(nm, {}).get('n')}")
    for lab in ("Ours (T+S+G)", "Static", "GT"):
        rows.append([old[lab][h] for h in H])
    out = f"{R}/results/20261108_main_table/baselines_trackhold_{'vlmfit' if X else 'llmfit'}_v6{base}.csv"
    csv.writer(open(out, "w", newline="", encoding="utf-8")).writerows(rows); log(out); [log(",".join(r)) for r in rows]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="2"); ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1); ap.add_argument("--arms", default="th,lf"); ap.add_argument("--src", default="llm"); ap.add_argument("--data", default="v6", choices=("v6", "tru", "rc", "cs", "csx", "rcx", "csx2", "rcx2", "cxk")); ap.add_argument("--mpm", default="pm3"); ap.add_argument("--rows", default=""); ap.add_argument("--div_arms", default=""); ap.add_argument("--use_fix", type=int, default=0); ap.add_argument("--div_out", default=""); ap.add_argument("--out_name", default=""); ap.add_argument("--chunks", type=int, default=3); ap.add_argument("--qpre", default="r1002_"); ap.add_argument("--prio", type=int, default=20); ap.add_argument("--inv_mem", type=int, default=0); ap.add_argument("--tsteps", default="score,boxsif,meshsif,inview,tagclatr"); ap.add_argument("--th_sfx", default="_th"); ap.add_argument("--lf_sfx", default="_lf"); ap.add_argument("--sfx_extra", default=""); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--r960_sfx", type=int, default=0); ap.add_argument("--sfx_map", default=""); ap.add_argument("--tag_map", default=""); ap.add_argument("--oc_ent_tag", default="")   # [11-13 fill-gaps]
    ap.add_argument("--pred_file", default=""); ap.add_argument("--tag", default=""); ap.add_argument("--ms_seeds", default="42,0,1,2,3")   # [11-13 multiseed]
    ap.add_argument("--ref_eval_dir", default=""); ap.add_argument("--arm_sfx", default="")   # [11-14 segswap]
    ap.add_argument("--split_list", default="")   # [11-14 ms5x] 세그 목록 덮기 (비우면 세트 기본)
    a = ap.parse_args(); assert all(g in (open("/data1/cympyc1785/LatentCamVid/tmp/gpuq/allowed").read().strip() or "0123") for g in a.gpu.split(",")), "GPU allowed 밖"   # [11-13] tmp/gpuq/allowed
    os.makedirs(f"{L}/logs", exist_ok=True); set_src(a); set_data(a); OC_ENT_TAG = a.oc_ent_tag
    for st in a.stage.split(","):
        globals()[st](a)
    log(f"=== R1002 {a.stage} pilot={a.pilot} DONE ===")
