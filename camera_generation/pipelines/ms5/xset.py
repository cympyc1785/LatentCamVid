"""(ms5 --set rc|cs|tru) 이 코드가 답하는 질문: ReCamMaster x600 relab · CineScene n600 · TRUMANS trackh01 6k subset 에서 SOTA 표 arm 을 seed 5 개 ({42,0,1,2,3}) 로
돌리면 지표 mean ± std 와 seed 간 diversity 는 얼마인가? (사용자 11-13 확정 — v6 판 camera_generation/pipelines/ms5/run.py 를 세 세트로 넓힘. run.py --set v6 (기본) 은 예전 그대로)
arm : rc·cs = ours · et_rel · et_ss300 · gd_rel · gdv54 · pm3 · vlmfit (참고행: 이 세트는 GT 가 실제 카메라라 VLM+fitting ≈ GT) + 참고 gt · srccam (지표만)
      tru   = 위에서 vlmfit 제외 + gt · srccam (tmp/trugs = results/20261113_tru_gt_srccam 의 eval)
seed: 각 arm 의 seed 하나는 기존 SOTA 행 결과 재사용 (EXIST — Ours·E.T. = 42, GenDoP 두 arm = 0). pm3·vlmfit 은 VLM preset 예측이 seed 별 (st_vlm 새로) 이라 5 개 모두 새로.
생성: 기존 드라이버를 _load 해 seed·출력 폴더만 바꿔 끼운다 (각 드라이버엔 getattr(a,"seed",42) 옵션 분기만):
  ours     eval_testset (rc·cs = sotagap ours 와 같은 --set, tru = R970 Ours truall eval_meta argv) + --sample-seed · --noise-per-entry · --batch-size 32
  et_rel   rc·cs = sotagap etrel (run_director_batch, tag 문장) · tru = r970 etrel (tagtext_tru)
  et_ss300 rc·cs = etss300 infer_x · tru = etss300 st_infer (prepare_et_d200 --seed)
  gd_rel   rc·cs = sotagap gendop(gdrel_tag, release ckpt, tag 문장, --seed) · tru = r820 gendop(seed) (text = tmp/r990/tagtext_tru) → r970 gdrel adapt
  gdv54    gdv54 gd(seed=)
  pm3      r1002 mathgen --mpm pm3 --pred_file pred_vlmvid_r1def_<set>_s<seed> --tag ms<seed> (→ tmp/r943/eval/PresetMath3_vlm_<data>_ms<seed>)
  vlmfit   r1002 prov,bankprep (seed 별 세대 hole_bank_r1002v_<set>_vlm_ms<seed>) → run_bank → llmfit (목록 밖·fit 실패 = TrackHold)
채점 (그 세트 SOTA 표와 같은 정의):
  rc·cs : mirror (pred → arm, ref·caption → Ours s42 REF) → clatr_score_dir (v6vlm) · scene_score esdf · box_sif (aim look_at entries, *_oc_relab, --no_gt) · tagclatr (세트 tag 문장)
  tru   : mirror (ptworld ref 751 교체, caption = Ours truall) → clatr_score_dir · tagclatr (tagtext_tru, pcf 평균) · r878 score esdf+mesh · box_sif (oc) · scene_score --sif mesh (oc)
  SiF visible = subject_inview (memory cloud) — 두 열: subject-centric 전체 (rc·cs: group_of(GT preset) ≠ free · tru: grp oc) · GT aim look_at.
                기존 행 inview rows (INV_OLD) 가 있는 세그는 재사용, 없는 세그만 조각 job (st_inv) 으로.
단계 (--stage): subset (tru 목록) · vlm · infer · score · inv (--part/--nparts) · div · table · clean · enqueue
출력: tmp/ms5/<set>/<arm>/s<seed>/{eval|...,mir,score,inv} · results/20261114_multiseed_{rc,cs,tru6k}/ (raw_arm_seed.csv · summary_mean_std.csv · diversity.json · config.json)"""
import argparse, collections, csv, glob, importlib.util, itertools, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/latentcam/scripts/eval"); import evsrc as _E   # [11-14] 기본 = 매니페스트 (LCV_NOLINK=0 이면 예전 symlink)

R = "/data1/cympyc1785/LatentCamVid"; M = f"{R}/tmp/ms5"; RUNPY = f"{R}/camera_generation/pipelines/ms5/run.py"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
sys.path.insert(0, f"{DS}/cinesync"); import cs_paths as CSP   # [11-26] CineSync 이전 경로표
DL = "/data1/cympyc1785/data/DynPose-LBM"; C6 = CSP.CORPUS; EM = f"{LC}/eval_my"   # [11-26] 옛 C6 = {DL}/latentcam_dynpose_v6_full
PG, PV, PL = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("GenDoP", "vista4d", "latentcam"))
RUN_OURS = "20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
OURS_TRU = f"{EM}/{RUN_OURS}__last__seed42__truall_vlm"
CLATR = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"
TH01 = f"{C6}/seg_list_dynpose_test_truall_trackh01.txt"; TRU6K = f"{M}/tru_subset6k.txt"; NSUB = 6000
R970 = f"{R}/tmp/r970"; R1002 = f"{R}/tmp/r1002"; Q = f"{R}/tmp/gpuq"
PTW = f"{R}/tmp/trupt/ref_ptworld/test"; TAG_TRU = f"{R}/tmp/r990/tagtext_tru"
def _seeds():   # [11-14 사용자 확정] 기본 seed 3 개 (42,0,1) — --seeds 42,0,1,2,3 이면 5 개 (예전)
    v = sys.argv[sys.argv.index("--seeds") + 1] if "--seeds" in sys.argv else "42,0,1"
    return [int(x) for x in v.split(",")]


SEEDS = _seeds(); OURS_BS = 32
TRACK, BOX = "target_track_oc_relab.npz", "subject_box_oc_relab.npz"
X_RC, X_CS = "r998_rc_first49_x600", "cs_first49_x600"
SETS = {
    "rc": dict(B=f"/data1/cympyc1785/data/{X_RC}", E=f"{EM}/{X_RC}_relab", prompts="prompts_vlm_relab.json", tag_td=f"{R}/tmp/r998/sota_{X_RC}/text_tag",
               clip=f"{R}/tmp/r998/sota_{X_RC}_relab/clip8x8", out=f"{R}/results/20261114_multiseed_rc", title="ReCamMaster (x600 relab)", prio=90, port=22051, r981="_rc"),
    "cs": dict(B=f"/data1/cympyc1785/data/{X_CS}", E=f"{EM}/{X_CS}", prompts="prompts_vlm.json", tag_td=f"{R}/tmp/r998/sota_{X_CS}/text_tag",
               clip=f"{R}/tmp/gdv54/cs/clip8x8", out=f"{R}/results/20261114_multiseed_cs", title="CineScene (n600 relabel2)", prio=90, port=22052, r981="_cs"),
    # [R1030] 확장분 세트 (새 장면만, 기존 x600 과 세그별 병합해 x1050 표) — 규약은 cs·rc 그대로, 폴더·결과만 새로
    "csx": dict(B="/data1/cympyc1785/data/cs_first49_x1000_add", E=f"{EM}/cs_first49_x1000_add", prompts="prompts_vlm.json",
                tag_td=f"{R}/tmp/r998/sota_cs_first49_x1000_add/text_tag", clip=f"{R}/tmp/gdv54/csx/clip8x8", out=f"{R}/results/20261116_multiseed_csx",
                title="CineScene x1050 확장분 (새 96 장면 450 세그)", prio=20, port=22054, r981="_csx"),
    "rcx": dict(B="/data1/cympyc1785/data/rc_first49_x1050_add", E=f"{EM}/rc_first49_x1050_add_relab", prompts="prompts_vlm_relab.json",
                tag_td=f"{R}/tmp/r998/sota_rc_first49_x1050_add_relab/text_tag", clip=f"{R}/tmp/r998/sota_rc_first49_x1050_add_relab/clip8x8", out=f"{R}/results/20261116_multiseed_rcx",
                title="ReCamMaster x1050 확장분 (새 198 장면 450 세그, relab)", prio=20, port=22055, r981="_rcx"),
    "rcx2": dict(B="/data1/cympyc1785/data/rc_first49_x2100_all", E=f"{EM}/rc_first49_x2100_all_relab", prompts="prompts_vlm_relab.json",
                 tag_td=f"{R}/tmp/r998/sota_rc_first49_x2100_all_relab/text_tag", clip=f"{R}/tmp/r998/sota_rc_first49_x2100_all_relab/clip8x8", out=f"{R}/results/20261117_multiseed_rcx2",
                 title="ReCamMaster x2100 확장분 (1·2 차 다운로드 합본 1050 세그, relab)", prio=20, port=22057, r981="_rcx2"),   # [R1031]
    "cxk": dict(B="/data1/cympyc1785/data/cx1k_first49", E=f"{EM}/cx1k_first49_relab", prompts="prompts_vlm_relab.json",
                tag_td=f"{R}/tmp/r998/sota_cx1k_first49_relab/text_tag", clip=f"{R}/tmp/r998/sota_cx1k_first49_relab/clip8x8", out=f"{R}/results/20261120_multiseed_cxk",
                title="CamxTime 1k (R997 labels_final 997 카메라 · 694 unit, R1083 VLM 문장)", prio=20, port=22058, r981="_cxk"),   # [R1083] pipelines/cx1k (rc relab 규약)
    "csx2": dict(B="/data1/cympyc1785/data/cs_first49_x2100_add", E=f"{EM}/cs_first49_x2100_add", prompts="prompts_vlm.json",
                 tag_td=f"{R}/tmp/r998/sota_cs_first49_x2100_add/text_tag", clip=f"{R}/tmp/gdv54/csx2/clip8x8", out=f"{R}/results/20261117_multiseed_csx2",
                 title="CineScene x2100 확장분 2 (새 장면 1050 세그)", prio=20, port=22056, r981="_csx2"),
    "tru": dict(out=f"{R}/results/20261114_multiseed_tru6k", title="TRUMANS trackh01 6k subset (ptworld)", prio=23, port=22053, r981="_tru6k"),
}
for _k, _v in CSP.SETS.items():   # [11-26] CineSync 로 옮긴 세트: 입력은 CineSync, B 는 work/ 출력 자리로만 남음
    SETS[_k].update(cor=_v["corpus"], graph=_v["graph"], evr=_v["eval"], tag_td=_v["tag_td"], clip=_v["clip"])
ARMS = {"rc": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "pm3", "vlmfit"], "cs": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "pm3", "vlmfit"],
        "tru": ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "pm3"]}
ARMS["csx"] = ARMS["rcx"] = ARMS["csx2"] = ARMS["rcx2"] = ARMS["cxk"] = ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54", "vlmfit"]   # [R1030] pm3 제외 (11-15 사용자)
REFS = ["gt", "srccam"]
LABEL = {"ours": "Ours (T+S+G)", "et_rel": "E.T. release (tag)", "et_ss300": "E.T. CineSync A+OBB ss ep300", "gd_rel": "GenDoP release (tag)", "gdv54": "GenDoP 영상 CineSync ep50 (gdv54)",
         "pm3": "VLM+MathPreset (혼합판, VLM r1def)", "vlmfit": "VLM+fitting (참고행: 이 세트 GT = 실제 카메라 → ≈ GT)", "gt": "GT camera", "srccam": "Source camera"}
_ER, _EC = SETS["rc"]["E"], SETS["cs"]["E"]
EXIST = {
    "rc": {("ours", 42): f"{_ER}/ours_s42", ("et_rel", 42): f"{EM}/{X_RC}/etrel_tag", ("et_ss300", 42): f"{_ER}/etAbox_ss300", ("gd_rel", 0): f"{EM}/{X_RC}/gdrel_tag",
           ("gdv54", 0): f"{_ER}/gdv54", ("gt", "ref"): f"{_ER}/gt", ("srccam", "ref"): f"{R1002}/eval/SrcCam_rc_r1002"},
    "cs": {("ours", 42): f"{_EC}/ours_s42", ("et_rel", 42): f"{_EC}/etrel_tag", ("et_ss300", 42): f"{_EC}/etAbox_ss300", ("gd_rel", 0): f"{_EC}/gdrel_tag",
           ("gdv54", 0): f"{_EC}/gdv54", ("gt", "ref"): f"{_EC}/gt", ("srccam", "ref"): f"{R1002}/eval/SrcCam_cs_r1002"},
    "tru": {("ours", 42): OURS_TRU, ("et_rel", 42): f"{R970}/eval/etrel_tagllm_raw", ("et_ss300", 42): f"{R}/tmp/etss300/tru/eval/et_ft_raw",
            ("gd_rel", 0): f"{R970}/eval/gdrel_tagllm_raw", ("gdv54", 0): f"{R}/tmp/gdv54/tru/eval/gdv54", ("gt", "ref"): f"{R}/tmp/trugs/gt/eval", ("srccam", "ref"): f"{R}/tmp/trugs/src/eval"},
}
_EX = SETS["csx"]["E"]
EXIST["csx"] = {("ours", 42): f"{_EX}/ours_s42", ("et_rel", 42): f"{_EX}/etrel_tag", ("et_ss300", 42): f"{_EX}/etAbox_ss300", ("gd_rel", 0): f"{_EX}/gdrel_tag",
                ("gdv54", 0): f"{_EX}/gdv54", ("gt", "ref"): f"{_EX}/gt", ("srccam", "ref"): f"{R1002}/eval/SrcCam_csx_r1002"}   # [R1030] seed 하나 = sota·etss300·gdv54 --set csx 가 만든 것 (cs 와 같은 배치)
_EXR = SETS["rcx"]["E"]
EXIST["rcx"] = {("ours", 42): f"{_EXR}/ours_s42", ("et_rel", 42): f"{_EXR}/etrel_tag", ("et_ss300", 42): f"{_EXR}/etAbox_ss300", ("gd_rel", 0): f"{_EXR}/gdrel_tag",
                ("gdv54", 0): f"{_EXR}/gdv54", ("gt", "ref"): f"{_EXR}/gt", ("srccam", "ref"): f"{R1002}/eval/SrcCam_rcx_r1002"}   # [R1030] rcx = relab 판 (x600 rc 와 같이)
_EXR2 = SETS["rcx2"]["E"]
EXIST["rcx2"] = {("ours", 42): f"{_EXR2}/ours_s42", ("et_rel", 42): f"{_EXR2}/etrel_tag", ("et_ss300", 42): f"{_EXR2}/etAbox_ss300", ("gd_rel", 0): f"{_EXR2}/gdrel_tag",
                 ("gdv54", 0): f"{_EXR2}/gdv54", ("gt", "ref"): f"{_EXR2}/gt", ("srccam", "ref"): f"{R1002}/eval/SrcCam_rcx2_r1002"}   # [R1031]
_EXK = SETS["cxk"]["E"]
EXIST["cxk"] = {("ours", 42): f"{_EXK}/ours_s42", ("et_rel", 42): f"{_EXK}/etrel_tag", ("et_ss300", 42): f"{_EXK}/etAbox_ss300", ("gd_rel", 0): f"{_EXK}/gdrel_tag",
                ("gdv54", 0): f"{_EXK}/gdv54", ("gt", "ref"): f"{_EXK}/gt", ("srccam", "ref"): f"{R1002}/eval/SrcCam_cxk_r1002"}   # [R1083]
_EX2 = SETS["csx2"]["E"]
EXIST["csx2"] = {("ours", 42): f"{_EX2}/ours_s42", ("et_rel", 42): f"{_EX2}/etrel_tag", ("et_ss300", 42): f"{_EX2}/etAbox_ss300", ("gd_rel", 0): f"{_EX2}/gdrel_tag",
                 ("gdv54", 0): f"{_EX2}/gdv54", ("gt", "ref"): f"{_EX2}/gt", ("srccam", "ref"): f"{R1002}/eval/SrcCam_csx2_r1002"}   # [R1031]
_SR, _SR6, _SC, _SC6 = (f"{R}/tmp/r998/sota_{x}/score" for x in (X_RC, X_RC + "_relab", X_CS, X_CS + "_n600"))
INV_OLD = {   # 기존 SiF visible rows (같은 pred 파일) — (rows.csv glob, arm 라벨)
    "rc": {("ours", 42): [(f"{_SR6}/inview/rows.csv", "ours_s42")], ("et_rel", 42): [(f"{_SR}/inview/rows.csv", "etrel_tag")],
           ("et_ss300", 42): [(f"{R}/tmp/etss300/rc/inv/c*/rows.csv", "etAbox_ss300")], ("gd_rel", 0): [(f"{_SR}/inview/rows.csv", "gdrel_tag")],
           ("gdv54", 0): [(f"{R}/tmp/gdv54/rc/inv/c*/rows.csv", "gdv54")], ("gt", "ref"): [(f"{_SR6}/inview_gt/rows.csv", "gtcam"), (f"{_SR}/inview/rows.csv", "gtcam")]},
    "cs": {(k, s): [(f"{_SC}/inview/rows.csv", lb), (f"{_SC6}/inview/rows.csv", lb), (f"{_SC6}/inviewq/{lb if lb != 'gtcam' else 'gt'}/c*/rows.csv", lb)]
           for (k, s), lb in ((("ours", 42), "ours_s42"), (("et_rel", 42), "etrel_tag"), (("gd_rel", 0), "gdrel_tag"), (("gt", "ref"), "gtcam"))},
    "tru": {("ours", 42): [(f"{R970}/inview_tru_0*/rows.csv", "Ours_TSG")], ("et_rel", 42): [(f"{R970}/inview_tru_tagllm/rows.csv", "ET_release_tagllm")],
            ("et_ss300", 42): [(f"{R}/tmp/etss300/tru/inv/c*/rows.csv", "ET_Abox_ss300")], ("gd_rel", 0): [(f"{R970}/inview_tru_tagllm/rows.csv", "GenDoP_release_tagllm")],
            ("gdv54", 0): [(f"{R}/tmp/gdv54/tru/inv/c*/rows.csv", "GenDoP_video_gdv54")], ("gt", "ref"): [(f"{R}/tmp/trugs/gt/inv/c*/rows.csv", "trugs_gt")],
            ("srccam", "ref"): [(f"{R}/tmp/trugs/src/inv/c*/rows.csv", "trugs_src")]},
}
INV_OLD["cs"].update({("et_ss300", 42): [(f"{R}/tmp/etss300/cs/inv/c*/rows.csv", "etAbox_ss300"), (f"{R}/tmp/etss300/cs_n600/inv/c*/rows.csv", "etAbox_ss300")],
                      ("gdv54", 0): [(f"{R}/tmp/gdv54/cs/inv/c*/rows.csv", "gdv54"), (f"{R}/tmp/gdv54/cs_n600/inv/c*/rows.csv", "gdv54")]})
INV_OLD["csx"] = {}; INV_OLD["rcx"] = {}; INV_OLD["csx2"] = {}; INV_OLD["rcx2"] = {}; INV_OLD["cxk"] = {}   # [R1030] 새 세그라 재사용할 inview 없음
CSX_AFTER = ["r1030cs_sota", "r1030cs_etss", "r1030cs_gdv"]; RCX_AFTER = ["r1030rc_sota", "r1030rc_etss", "r1030rc_gdv"]; CSX2_AFTER = ["r1031cs_sota", "r1031cs_etss", "r1031cs_gdv"]; RCX2_AFTER = ["r1031rcx2_sota", "r1031rcx2_etss", "r1031rcx2_gdv"]; CXK_AFTER = ["r1083cxk_sota", "r1083cxk_etss", "r1083cxk_gdv"]   # [R1030] csx: 확장분 sota (ours·ref·etrel·gdrel)·E.T. A+OBB·GenDoP 영상 seed 하나가 생긴 뒤
CS_AFTER = ["cs600_sota", "cs600_etss300_cs_infer", "cs600_gdv54_cs_infer"]                    # cs: n600 코퍼스·Ours·E.T.·GenDoP s 기존 pred 가 다 생긴 뒤
CS_INV_AFTER = ["cs600_table", "cs600_etss300_cs_table", "cs600_gdv54_cs_table"]            # cs 재사용 seed inview: n600 inview 조각이 끝난 뒤 (빠진 세그만 새로)
MEM = {"ours": 46, "et_rel": 10, "et_ss300": 10, "gd_rel": 12, "gdv54": 16, "pm3": 6, "vlmfit": 22, "score": 12, "inv": 20, "vlm": 74}
NINV = {"rc": 1, "cs": 1, "tru": 2, "csx": 1, "rcx": 1, "csx2": 1, "rcx2": 1, "cxk": 1}
GPUS = "123"   # GPU 0 = 곧 데이터량 학습 전용 (main 지시) — 배정기가 allowed 의 4·5 를 붙인다
a = None; S = None


# ------------------------------------------------------------------ 기본
def P(*x):   # 세트 작업 폴더 (--limit = smoke: tmp/ms5/smoke_x/<set> 아래로만)
    return os.path.join(M, "smoke_x", a.set, *x) if a.limit else os.path.join(M, a.set, *x)


def xb(arm=None, seed=None):
    return P(arm or a.arm, f"s{a.seed if seed is None else seed}")


def lab(arm=None, seed=None):
    return f"ms5{a.set}{'smk' if a.limit else ''}_{arm or a.arm}_s{a.seed if seed is None else seed}"


def seeds_of(arm):
    return ["ref"] if arm in REFS else SEEDS


def is_exist(arm, seed):
    return (arm, seed) in EXIST[a.set]


def ev(arm=None, seed=None):
    arm = arm or a.arm; seed = a.seed if seed is None else seed
    if (arm, seed) in EXIST[a.set]:
        return EXIST[a.set][(arm, seed)]
    b = xb(arm, seed); tru = a.set == "tru"
    return {"ours": f"{b}/eval", "gdv54": f"{b}/eval", "et_rel": f"{b}/eval/etrel_raw" if tru else f"{b}/etrel_tag", "et_ss300": f"{b}/eval/et_ft_raw" if tru else f"{b}/eval",
            "gd_rel": f"{b}/eval/gdrel_raw" if tru else f"{b}/gdrel_tag", "pm3": f"{R}/tmp/r943/eval/PresetMath3_vlm_{a.set}_ms{seed}",
            "vlmfit": f"{R1002}/eval/VLMFit_{a.set}_r1002_ms{seed}"}[arm]


def pred_file(seed):
    return f"{R}/tmp/r981/pred_vlmvid_r1def{S['r981']}_s{seed}.jsonl"


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + f"[{a.set} {a.arm} s{a.seed}] " + str(m); print(m, flush=True)
    open(f"{M}/run_x.out", "a").write(m + "\n")


def sh(tag, cmd, cwd=DS, env=None, gpu=True, ok_fail=False):
    os.makedirs(P("logs"), exist_ok=True); t0 = time.time(); lf = P("logs", f"{lab()}_{tag}.log"); log(f"start {tag} GPU {a.gpu}")
    e = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "OMP_NUM_THREADS": "4", **({"CUDA_VISIBLE_DEVICES": a.gpu} if gpu else {}), **(env or {})}
    rc = subprocess.call(cmd, cwd=cwd, env=e, stdout=open(lf, "w"), stderr=subprocess.STDOUT); log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc and not ok_fail:
        raise SystemExit(f"{tag} 실패 → {lf}")
    return rc


def _load(name, path):   # = camera_generation/pipelines/ms5/run.py _load (__main__ 블록 제외)
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    exec(compile(open(path).read().split('\nif __name__ == "__main__":')[0], path, "exec"), m.__dict__); return m


def write_valid(d):
    ns = sorted(os.path.basename(x)[:-len("_transforms_pred.json")] for x in glob.glob(f"{d}/test/*_transforms_pred.json"))
    open(f"{d}/test_valid.txt", "w").write("\n".join(ns) + "\n"); return len(ns)


def awrite(f, txt):   # 여러 job 이 같은 파일을 동시에 만들 수 있어 원자적으로
    t = f"{f}.tmp{os.getpid()}"; open(t, "w").write(txt); os.replace(t, f)


def lines(f):
    return [l.strip() for l in open(f) if l.strip()]


def nm(l):   # "dynpose/<v>/<k>" → dynpose_<v>_<k>
    return "dynpose_" + "_".join(l.split("/")[1:])


def vk(n):
    return n[len("dynpose_"):].rsplit("_", 1)


# ------------------------------------------------------------------ 세트 정의 (세그 목록 · REF · subject-centric · look_at)
def COR(): return S.get("cor") or f"{S['B']}/corpus"   # [11-26] rcx2·csx2·cxk = CineSync (cs_paths.SETS)
def GRAPH(): return S.get("graph") or f"{S['B']}/graph"
def EVR(): return S.get("evr") or f"{S['B']}/eval"
def SEG():
    sys.path.insert(0, f"{R}/camera_generation/dataset/cinesync"); import source as _CS
    if _CS.use():   # [11-14] 기본 = CineSync split. tru = trackh01 전체 10,914 (사용자 "TRUMANS는 6K subset 쓰지 말고 전체"), LCV_DATA_SRC=legacy 면 예전 (tru = 6k)
        f0 = _CS.seg_file({"rc": "recam_test", "cs": "cinescene_test", "tru": "trumans_trackh01"}[a.set]) if a.set in ("rc", "cs", "tru") else f"{COR()}/seg_list_dynpose_test.txt"   # [R1030] csx·rcx = 확장분 corpus 목록
    else:
        f0 = f"{COR()}/seg_list_dynpose_test.txt" if a.set != "tru" else TRU6K
    if not a.limit:
        return f0
    f = P("seg_smoke.txt"); os.makedirs(P(), exist_ok=True)
    if not os.path.isfile(f):
        awrite(f, "\n".join(lines(f0)[: a.limit]) + "\n")
    return f
def REF(): return f"{S['E']}/ours_s42" if a.set != "tru" else OURS_TRU


_pc = {}
def prompts(v):
    if v not in _pc:
        _pc.clear()
        if a.set == "tru":
            _pc[v] = (json.load(open(f"{C6}/dynpose/{v}/da3/prompts_vlmfin.json")), json.load(open(f"{C6}/dynpose/{v}/da3/prompts_cam_vlmfin.json")))
        else:
            _pc[v] = (json.load(open(f"{COR()}/dynpose/{v}/da3/{S['prompts']}")), None)
    return _pc[v]


def names():
    return [nm(l) for l in lines(SEG())]


def SEG_TODO():
    """[11-14 tru 6k→10,914] 생성 단계용 목록 = SEG() 중 이 arm·seed 의 pred 가 아직 없는 세그만 (이미 만든 것은 다시 안 만든다)."""
    if a.limit:
        return SEG()
    e = ev(); todo = [l for l in lines(SEG()) if not os.path.isfile(f"{e}/test/{nm(l)}_transforms_pred.json")]
    f = os.path.join(xb(), "seg_todo.txt"); os.makedirs(xb(), exist_ok=True); awrite(f, "\n".join(todo) + ("\n" if todo else ""))
    return f


def groups():
    """세그 → (subject-centric 여부, GT aim). rc·cs: group_of(GT preset) ≠ free · tru: prompts_cam_vlmfin grp == oc. aim = GT 문장 파일 aim."""
    f = P("groups.json")
    if os.path.isfile(f):
        return json.load(open(f))
    sys.path.insert(0, DS); from lbm.preset_groups import group_of
    out = {}
    for n in names():
        v, k = vk(n); p, g = prompts(v); e = p[k]
        sc = (g[k]["grp"] == "oc") if a.set == "tru" else (group_of(e["preset"]) != "free")
        out[n] = dict(sc=bool(sc), aim=e.get("aim", "look_at"), preset=e["preset"])
    os.makedirs(P(), exist_ok=True); awrite(f, json.dumps(out)); return out


def ents(kind):   # sc = subject-centric · la = GT aim look_at
    f = P(f"ents_{kind}.txt")
    if not os.path.isfile(f):
        G = groups(); awrite(f, "\n".join(n for n in names() if (G[n]["sc"] if kind == "sc" else G[n]["aim"] == "look_at")) + "\n")
    return f


def SG():
    """rc·cs: tmp/etss300 SG_ (r998 _sg / cinescene _install_sg) 로 sotagap 모듈 — 경로만 이 세트."""
    ES = _load("etss300", f"{R}/camera_generation/pipelines/etss300/run.py"); ES.a = argparse.Namespace(set=a.set, tagx="", gpu=a.gpu, seed=a.seed, limit=0, inv_chunks=1); ES.log = log
    sg = ES.SG_(); sg.a.seed = a.seed; sg.log = lambda m: log("[sg] " + m); return sg, ES


# ------------------------------------------------------------------ subset (tru, CPU)
def st_subset():
    """TRUMANS trackh01 10,914 → ~6,000: 층 = GT preset × grp (oc/free), 층마다 할당 = 최대 나머지 비례, 층 안 = 장면 (tru_<scene>_…) 순 정렬 뒤 계통 추출
    (default_rng(0): 장면 안 순서 섞기 · 시작 offset) → 장면 비율이 원본과 같게. 분포표 → <out>/subset_dist.csv"""
    if os.path.isfile(TRU6K):
        log(f"subset 이미 있음 {TRU6K} ({len(lines(TRU6K))})"); return
    rng = np.random.default_rng(0); L = lines(TH01); info = {}
    for l in L:
        _, v, k = l.split("/"); p, g = prompts(v); info[l] = (p[k]["preset"], g[k]["grp"], v.split("_")[1])
    strata = collections.defaultdict(list)
    for l in L:
        strata[info[l][:2]].append(l)
    q = {s: len(v) * NSUB / len(L) for s, v in strata.items()}; alloc = {s: int(np.floor(x)) for s, x in q.items()}
    for s in sorted(q, key=lambda s: (-(q[s] - alloc[s]), s))[: NSUB - sum(alloc.values())]:
        alloc[s] += 1
    pick = []
    for s in sorted(strata):
        xs = strata[s]; by = collections.defaultdict(list)
        for l in xs:
            by[info[l][2]].append(l)
        order = []
        for sc in sorted(by):
            ys = sorted(by[sc]); rng.shuffle(ys); order += ys
        n = alloc[s]; step = len(order) / n; off = rng.uniform(0, step)
        pick += [order[min(int(off + i * step), len(order) - 1)] for i in range(n)]
    assert len(set(pick)) == len(pick) == NSUB, (len(pick), len(set(pick)))
    pick = sorted(pick, key=L.index); open(TRU6K, "w").write("\n".join(pick) + "\n")
    os.makedirs(S["out"], exist_ok=True)
    rows = [["kind", "key", "orig_n", "orig_frac", "subset_n", "subset_frac", "diff_pp"]]
    for kind, f in (("preset×grp", lambda l: f"{info[l][0]}|{info[l][1]}"), ("grp", lambda l: info[l][1]), ("scene", lambda l: info[l][2]),
                    ("grp×aim", lambda l: f"{info[l][1]}|{prompts(l.split('/')[1])[0][l.split('/')[2]].get('aim')}")):
        co, cs_ = collections.Counter(map(f, L)), collections.Counter(map(f, pick))
        for k in sorted(co, key=lambda k: -co[k]):
            rows.append([kind, k, co[k], f"{co[k] / len(L):.4f}", cs_[k], f"{cs_[k] / len(pick):.4f}", f"{100 * (cs_[k] / len(pick) - co[k] / len(L)):.3f}"])
    with open(f"{S['out']}/subset_dist.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    log(f"subset {len(pick)}/{len(L)} → {TRU6K} · 분포 → {S['out']}/subset_dist.csv")


# ------------------------------------------------------------------ vlm (VLM 서버 하나 · seed 5 개, rules 1 · temperature 서버 기본 · 목록 밖 2 회 재질의)
def st_vlm():
    """= camera_generation/pipelines/r1002/vlm_multiseed_job.sh (v6) 의 seed 루프를 이 세트 입력 (camera_generation/pipelines/r1002/vlm_job.sh 의 rc·cs 인자 · tru 는 6k 목록) 으로."""
    V = "/data1/cympyc1785/miniconda3/envs/vllm"; port = str(S["port"]); os.makedirs(P("logs"), exist_ok=True)
    srv = subprocess.Popen([f"{V}/bin/python", "-m", "vllm.entrypoints.openai.api_server", "--model", "/data1/cympyc1785/pipeline/DynamicVerse/preprocess/pretrained/Qwen3-VL-30B-A3B-Instruct",
                            "--served-model-name", "Qwen/Qwen3-VL-30B-A3B-Instruct", "--tensor-parallel-size", "1", "--mm-encoder-tp-mode", "data", "--host", "127.0.0.1", "--port", port,
                            "--dtype", "bfloat16", "--gpu-memory-utilization", "0.90", "--max-model-len", "8192", "--max-num-seqs", "48", "--distributed-executor-backend", "mp"],
                           cwd="/data1/cympyc1785/pipeline/DynamicVerse/dynamicgen", stdout=open(P("logs", "vlm_server.log"), "w"), stderr=subprocess.STDOUT,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "VLLM_USE_V1": "0", "PATH": f"{V}/bin:" + os.environ["PATH"]})
    try:
        for _ in range(120):
            if subprocess.call(["curl", "-s", "-m", "3", f"http://127.0.0.1:{port}/v1/models"], stdout=subprocess.DEVNULL) == 0:
                break
            if srv.poll() is not None:
                raise SystemExit("VLM 서버 죽음 → " + P("logs", "vlm_server.log"))
            time.sleep(10)
        env = {"R981_PORT": port, "R981_OOL": "1", "R981_TEMP": "default", "R981_NAME": "vlmvid_r1def", "R981_TAG": S["r981"], "R981_SPLIT": SEG()}
        if a.set != "tru":
            env.update(R981_CORPUS=f"{COR()}/dynpose", R981_PROMPTS=S["prompts"], R981_VID=f"{EVR()}/eval_data/recon_and_seg/{{v}}/video.mp4")
        n0 = len(names())
        for s in SEEDS:
            sh(f"vlm_s{s}", [PL, "camera_generation/pipelines/r981/run.py", "acc", "--mode", "vlmvid", "--rules", "1", "--repairs", "2", "--workers", "48"], cwd=R, env={**env, "R981_SEED": str(s)}, gpu=False)
            P_ = [json.loads(l) for l in open(pred_file(s))]
            log(f"vlm s{s} → {pred_file(s)} 행 {len(P_)}/{n0} · GT 일치 {np.mean([bool(r.get('ok')) for r in P_]):.4f} · 목록 밖 {sum(not r.get('pred') for r in P_)}")
    finally:
        srv.terminate()
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()


# ------------------------------------------------------------------ infer
def infer_ours():
    out = ev(); os.makedirs(xb(), exist_ok=True)
    if a.set == "tru":
        argv = list(json.load(open(f"{OURS_TRU}/eval_meta.json"))["argv"][1:])
        def setv(flag, val):
            argv[argv.index(flag) + 1] = val
        setv("--sample-seed", str(a.seed)); setv("--out", out); setv("--gpu", a.gpu)
        argv = [x if not x.startswith("test_seg_list=") else f"test_seg_list={SEG_TODO()}" for x in argv]; env = {}
    else:   # = tmp/sotagap ours() (rc·cs Ours s42 eval_meta 와 같은 --set)
        sets = [f"dl3dv_root={COR()}", f"meta_csv={COR()}/meta_dynpose.csv", f"train_seg_list={SEG_TODO()}", f"test_seg_list={SEG_TODO()}", f"prompts_file={S['prompts']}", "prompts_file_mix=null",
                "text_emb_cache_path=null", "text_emb_cache_mix_path=null", "depth_vid_dense_dir=null", f"target_track_file={TRACK}", f"subject_box_file={BOX}"]
        argv = ["--run", f"results/{RUN_OURS}", "--ckpt", "last.pth", "--sample-seed", str(a.seed), "--gpu", a.gpu, "--out", out, "--skip-clatr", *sum([["--set", x] for x in sets], [])]
        env = {"PYTHONPATH": f"{LC}:{LC}/main", "EVAL_T5_DEVICE": "cpu", "OMP_NUM_THREADS": "16"}
    sh("infer", [PL, "-u", "scripts/eval_testset.py", *argv, "--batch-size", str(OURS_BS), "--noise-per-entry"], cwd=LC, env=env, gpu=False)
    log(f"ours test_valid {write_valid(out)}")


def infer_et_rel():
    if a.set == "tru":
        R7 = _load("r970", f"{R970}/run.py"); R7.L = xb(); R7.log = log; R7.SPLIT = SEG_TODO(); os.makedirs(f"{xb()}/logs", exist_ok=True)
        R7.sh = lambda tag, cmd, cwd=R, env=None: sh(tag, cmd, cwd, env)
        R7.etrel(argparse.Namespace(sfx="", text_dir=TAG_TRU, gpu=a.gpu, seed=a.seed)); return
    sg, _ = SG(); td = sg.tag_td(); ref0 = sg.REF(); sg.REF = lambda: ref0; sg.tag_td = lambda: td; sg.S.update(O=xb(), E=xb())
    os.makedirs(f"{xb()}/logs", exist_ok=True); sg.sh = lambda tag, cmd, cwd=DS, env=None, g=None: sh(tag, cmd, cwd, env)
    sg.names = names; sg.SEG = SEG; sg.etrel()


def infer_et_ss300():
    if a.set == "tru":
        ES = _load("etss300", f"{R}/camera_generation/pipelines/etss300/run.py"); ES.a = argparse.Namespace(set="tru", tagx="", gpu=a.gpu, seed=a.seed, limit=0)
        ES.D = lambda *x: os.path.join(xb(), *x); ES.sh = lambda tag, cmd, cwd=DS, env=None: sh(tag, cmd, cwd, env); ES.log = log
        ES.st_infer(); return   # 데이터 폴더 전량 (truall) 추론 → 채점은 6k 목록만
    sh("infer", [PG, "-u", f"{RUNPY}", "--set", a.set, "--arm", "et_ss300", "--seed", str(a.seed), "--stage", "etx", "--gpu", a.gpu, "--limit", str(a.limit)], cwd=R, gpu=False)   # DIRECTOR = GenDoP env
    log(f"et_ss300 test_valid {write_valid(ev())}")


def st_etx():   # [GenDoP env] etss300 infer_x 를 이 세트·seed 로 (ckpt ss300 · char÷S · 출력 ×S · gen_seeds=[seed]) → <xb>/eval
    sg, ES = SG(); ref0 = sg.REF(); sg.REF = lambda: ref0; sg.S["E"] = xb(); sg.names = names
    ES.SG_ = lambda: sg; ES.ARM = "eval"; ES.split_ents = lambda *x, **k: None; ES.infer_x()


def infer_gd_rel():
    if a.set == "tru":
        os.environ["R820_W"] = f"{xb()}/w820"; os.environ["R820_SA"] = SEG_TODO()
        R8 = _load("r820", f"{R}/camera_generation/pipelines/r820/run.py"); R8.TXT = TAG_TRU; R8.sh = lambda tag, cmd, gpu, env=None: sh(tag, cmd, DS, env)
        R8.gendop(a.gpu, seed=a.seed)
        R7 = _load("r970", f"{R970}/run.py"); R7.L = xb(); R7.log = log; R7.sh = lambda tag, cmd, cwd=R, env=None: sh(tag, cmd, cwd, env, gpu=False)
        R7.gdrel(argparse.Namespace(sfx="", gd_pred=f"{xb()}/w820/pred_gendop")); log(f"gdrel test_valid {write_valid(ev())}"); return
    sg, _ = SG(); td = sg.tag_td(); ref0 = sg.REF(); sg.REF = lambda: ref0; sg.S.update(O=xb(), E=xb()); os.makedirs(f"{xb()}/logs", exist_ok=True); sg.SEG = SEG
    sg.sh = lambda tag, cmd, cwd=DS, env=None, g=None: sh(tag, cmd, cwd, env)
    sg.gendop("gdrel_tag", sg.CK_REL, td, ("--seed", str(a.seed)))   # sotagap gendop 인자 그대로 (--seed 0 뒤에 --seed s: argparse 마지막 값)
    log(f"gdrel test_valid {write_valid(ev())}")


def infer_gdv54():
    GD = _load("gdv54", f"{R}/camera_generation/pipelines/gdv54/run.py"); GD.sh = lambda tag, cmd, cwd=DS, env=None: sh(tag, cmd, cwd, env)
    if a.set == "tru":
        GD.gd(SEG_TODO(), f"{GD.W820}/gendop/text_motion", OURS_TRU, f"{R}/tmp/gdv54/tru/gendop/rgbd", GD.CACHE0, OURS_TRU, f"{C6}/dynpose", f"{xb()}/pred", ev(), seed=str(a.seed))
    else:
        g0 = f"{S['B']}/work/gendop"
        GD.gd(SEG_TODO(), f"{g0}/text_motion", REF(), f"{g0}/rgbd", S["clip"], REF(), f"{COR()}/dynpose", f"{xb()}/pred", ev(), seed=str(a.seed))
    log(f"gdv54 test_valid {write_valid(ev())}")


def R1002PY():   # [R1030] csx·rcx 는 pipelines 판 (tmp 사본엔 csx·rcx 가 없다), 기존 세트는 예전 그대로 tmp/r1002/run.py
    return f"{R}/camera_generation/pipelines/r1002/run.py" if a.set in ("csx", "rcx", "csx2", "rcx2", "cxk") else f"{R1002}/run.py"


def r1002(tag, *x, ok_fail=False):
    data = a.set if a.set != "tru" else "tru"
    return sh(tag, [PV, "-u", R1002PY(), "--src", "vlm", "--data", data, "--gpu", a.gpu, "--pred_file", pred_file(a.seed), "--tag", f"ms{a.seed}",
                    *(["--split_list", SEG_TODO()] if a.set == "tru" else []), *x], cwd=R, gpu=False, ok_fail=ok_fail)


def infer_pm3():   # VLM+MathPreset 혼합판 (r1002 mathgen = tmp/r943 mgen knob, 목록 밖 → 정지) — CPU
    r1002("mathgen", "--stage", "mathgen", "--mpm", "pm3")
    log(f"pm3 → {ev()} test_valid {len(lines(ev() + '/test_valid.txt')) if os.path.isfile(ev() + '/test_valid.txt') else write_valid(ev())}")


def infer_vlmfit():   # rc·cs: 틀린 preset 만 이 세트 graph 위에 fit (seed 별 세대), 목록 밖·fit 실패 → TrackHold
    th = f"{R1002}/eval/TrackHold_{a.set}_r1002"
    if not all(os.path.isfile(f"{th}/test/{n}_transforms_pred.json") for n in names()):   # cs n600 새 59 세그 (TrackHold 는 결정적, 기존 541 은 같은 값)
        sh("trackhold", [PV, "-u", R1002PY(), "--src", "vlm", "--data", a.set, "--stage", "trackhold", "--gpu", a.gpu], cwd=R, gpu=False)
    r1002("prov_bankprep", "--stage", "prov,bankprep")
    X = f"_{a.set}_vlm_ms{a.seed}"; vf = f"{R1002}/videos_rc{X}.txt"
    if os.path.isfile(vf) and open(vf).read().strip():
        rc = sh("bank", [PV, "exec/run_bank.py", "--config", f"{R1002}/cfg_rc{X}.json", "--videos", vf, "--log_dir", f"{R1002}/bank_logs{X}", "--gpu", a.gpu, "--exec", "inproc"],
                gpu=False, ok_fail=True)
        log(f"vlmfit bank rc={rc} (실패여도 진행: fit 없는 세그 = TrackHold, llmfit 로그에 사유)")
    else:
        log("vlmfit 틀린 세그 없음 (전부 GT 일치 또는 목록 밖) → bank 건너뜀")
    r1002("llmfit", "--stage", "llmfit")


def st_infer():
    assert not is_exist(a.arm, a.seed), f"{a.arm} s{a.seed} 는 기존 결과 재사용"
    if not a.limit and not lines(SEG_TODO()):
        log(f"infer {a.arm} s{a.seed}: 모든 세그 pred 있음 → 건너뜀"); return
    {"ours": infer_ours, "et_rel": infer_et_rel, "et_ss300": infer_et_ss300, "gd_rel": infer_gd_rel, "gdv54": infer_gdv54, "pm3": infer_pm3, "vlmfit": infer_vlmfit}[a.arm]()


# ------------------------------------------------------------------ score
def mirror():
    """채점용 거울 폴더 <xb>/mir: pred = arm 폴더, ref = (tru) ptworld 751 교체 / (rc·cs) REF, caption = REF (= SOTA 표 caption 규약). 세그 = 세트 목록 ∩ pred 있음."""
    d = f"{xb()}/mir"; os.makedirs(f"{d}/test", exist_ok=True); e = ev(); ref = REF(); ns = []
    newref = {os.path.basename(f) for f in glob.glob(f"{PTW}/*_transforms_ref.json")} if a.set == "tru" else set()
    for n in names():
        if not os.path.isfile(f"{e}/test/{n}_transforms_pred.json"):
            continue
        for suf, src in (("_transforms_pred.json", f"{e}/test/{n}_transforms_pred.json"),
                         ("_transforms_ref.json", f"{PTW}/{n}_transforms_ref.json" if f"{n}_transforms_ref.json" in newref else f"{ref}/test/{n}_transforms_ref.json"),
                         ("_caption.json", f"{ref}/test/{n}_caption.json")):
            q = f"{d}/test/{n}{suf}"
            if _E.nolink():
                _E.put(d, n, suf, src)
            elif not os.path.lexists(q):
                os.symlink(os.path.realpath(src), q)
        ns.append(n)
    if _E.nolink():
        _E.flush(d, ns)
    else:
        open(f"{d}/test_valid.txt", "w").write("\n".join(ns) + "\n")
    cache = f"{R970}/score/parts/ours_truall@vlm/ev_tru" if a.set == "tru" else ref   # caption CLIP 캐시 (같은 caption) — 다 있으면 링크, 없으면 clatr_score_dir 가 인코딩
    if all(os.path.isfile(f"{cache}/seq/test/{n}_caption.npy") for n in ns):
        for sub in ("seq", "token"):
            if not os.path.lexists(f"{d}/{sub}"):
                os.symlink(f"{cache}/{sub}", f"{d}/{sub}")
    log(f"mirror {len(ns)}/{len(names())} → {d}"); return d, ns


def st_score():
    if a.set == "tru" and FULLTRU():
        log("tru 전체판: arm·seed 별 채점은 st_scoreall 이 한 번에 (영상당 한 번)"); return
    if a.arm == "srccam" and a.set in ("rc", "cs", "csx", "rcx", "csx2", "rcx2", "cxk") and not os.path.isfile(f"{ev()}/test_valid.txt"):
        sh("srccam", [PV, "-u", R1002PY(), "--src", "vlm", "--data", a.set, "--stage", "srccam", "--gpu", a.gpu], cwd=R, gpu=False)
    d, ns = mirror(); sc = SCD(); os.makedirs(sc, exist_ok=True); L_ = lab()
    sh("clatr", [PL, "scripts/eval/clatr_score_dir.py", f"{L_}={d}", "--ckpt", CLATR, "--standardization", "dynpose49_d200", "--force", "--out_json", f"{sc}/clatr.json"],
       cwd=LC, env={"PYTHONPATH": ".:main"})
    tagd = TAG_TRU if a.set == "tru" else S["tag_td"]
    sh("tagclatr", [PL, "tagclatr.py", "--arms", f"{L_}={d}", "--texts", "tag", "--gpu", a.gpu, "--tag_dir", tagd], cwd=f"{R}/tmp/r931", gpu=False)
    if a.set == "tru":
        e = ev()   # [11-14 사용자 "전체 10,914 한 번에, 영상당 한 번"] tru 는 score_full 에 전체를 한 번에 (6k 판 score 는 안 씀)
        sl = f"{sc}/seg_list.txt"; awrite(sl, "\n".join(f"dynpose/{n[len('dynpose_'):].rsplit('_', 1)[0]}/{n.rsplit('_', 1)[1]}" for n in ns) + "\n")
        es = f"{sc}/ents_sc.txt"; sel = set(ns); awrite(es, "\n".join(n for n in lines(ents("sc")) if n in sel) + "\n")
        sh("scene", [PV, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", L_, "--arms", f"{L_}@vlm={e}", "--score_work", f"{sc}/r878", "--res", f"{sc}/res", "--stages", "split,scene,table",
                     "--ckpts", "v6vlm", "--sif", "0", "--mesh", "1", "--clatr_full", "0", "--coll", "esdf", "--gpu", a.gpu, "--scene_workers", "8", "--seg_list", sl], cwd=R, gpu=False)
        open(f"{sc}/arms_box.txt", "w").write(f"{L_}={e}\n")
        sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", f"{sc}/arms_box.txt", "--entries", es, "--out", f"{sc}/boxsif", "--workers", "16"], gpu=False)
        sh("meshsif", [PV, "-u", "eval/scene_score.py", "--arm", f"{L_}@vlm={e}", "--out", f"{sc}/meshsif", "--mesh_meta_recon", "1", "--graph_root", CSP.TRU["graph"],
                       "--eval_data", CSP.TRU["eval"], "--corpus", C6, "--prompts_name", "prompts_vlmfin.json", "--ref_eval_dir", OURS_TRU, "--coll", "",
                       "--sif", "mesh", "--entries", es, "--workers", "8"], env={"OMP_NUM_THREADS": "8"})
        return
    sh("scene", [PV, "-u", "eval/scene_score.py", "--arm", f"{L_}={d}", "--out", f"{sc}/scene", "--graph_root", GRAPH(), "--eval_data", EVR(), "--corpus", COR(),
                 "--prompts_name", S["prompts"], "--ref_eval_dir", REF(), "--coll", "esdf", "--sif", "", "--workers", "4"], env={"OMP_NUM_THREADS": "8"})
    open(f"{sc}/arms_box.txt", "w").write(f"{L_}={d}\n")
    sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", f"{sc}/arms_box.txt", "--entries", ents("la"), "--ref_eval_dir", REF(), "--corpus", COR(), "--prompts_name", S["prompts"],
                  "--track_file", TRACK, "--box_file", BOX, "--out", f"{sc}/boxsif", "--workers", "8", "--no_gt"], gpu=False)


# ------------------------------------------------------------------ SiF visible (subject_inview) — 기존 rows 재사용 + 빠진 세그만 조각
def inv_old(arm, seed):
    v = {}
    for pat, lb in INV_OLD[a.set].get((arm, seed), []):
        for f in sorted(glob.glob(pat)):
            for r in csv.DictReader(open(f)):
                if r["arm"] == lb and r["inview_mean"] not in ("", "None", "nan"):
                    v.setdefault(r["name"], float(r["inview_mean"]))
    return v


def INVD(arm=None, seed=None):
    return f"{xb(arm, seed)}/inv_full" if (a.set == "tru" and FULLTRU()) else f"{xb(arm, seed)}/inv"


def inv_all(arm, seed):
    v = {} if (a.set == "tru" and FULLTRU()) else inv_old(arm, seed)   # tru 전체판: 영상당 한 번 새로 (6k 판 재사용 안 함)
    for f in sorted(glob.glob(f"{INVD(arm, seed)}/c*/rows.csv")) + sorted(glob.glob(P("inv_all", "c*", "rows.csv"))):
        for r in csv.DictReader(open(f)):
            if r["arm"] == lab(arm, seed) and r["inview_mean"] not in ("", "None", "nan"):
                v.setdefault(r["name"], float(r["inview_mean"]))
    return v


def st_inv():
    if a.set == "tru" and FULLTRU():
        log("tru 전체판: SiF visible 은 st_invall 이 모든 arm·seed 를 영상당 한 번에"); return
    have = {} if (a.set == "tru" and FULLTRU()) else inv_old(a.arm, a.seed); e = ev()
    miss = [n for n in lines(ents("sc")) if n not in have and os.path.isfile(f"{e}/test/{n}_transforms_pred.json")]
    vids = sorted({n[len("dynpose_"):].rsplit("_", 1)[0] for n in miss}); mine = set(vids[a.part:: a.nparts])   # [11-14] 조각을 영상 단위로 (영상당 한 번 연다)
    ch = [n for n in miss if n[len("dynpose_"):].rsplit("_", 1)[0] in mine]; d = INVD(); os.makedirs(d, exist_ok=True)
    log(f"inv 재사용 {len(have)} · 빠진 {len(miss)} · 이 조각 {len(ch)} ({a.part}/{a.nparts})")
    if not ch:
        return
    ef = f"{d}/ents_{a.part}of{a.nparts}.txt"; open(ef, "w").write("\n".join(ch) + "\n")
    ex = (["--tru", "1", "--cloud_source", "memory", "--graph_root", CSP.TRU["graph"], "--eval_data", CSP.TRU["eval"]] if a.set == "tru" else
          ["--graph_root", GRAPH(), "--eval_data", EVR(), "--corpus", COR(), "--prompts_name", S["prompts"], "--cloud_source", "memory"])
    sh(f"inv{a.part}", [PV, "-u", "eval/subject_inview.py", "--arm", f"{lab()}={e}", "--ref_eval_dir", REF(), "--entries", ef, "--out", f"{d}/c{a.part}", "--gpu", a.gpu,
                        "--workers", "1", "--threads", "4", *ex], env={"OMP_NUM_THREADS": "4"}, gpu=False)


def PAIRS():
    """채점할 (arm, seed) 전부 — 생성 arm × seed + GT·Source (ref)."""
    return [(x, s_) for x in ARMS[a.set] for s_ in seeds_of(x)] + [(x, "ref") for x in REFS]


def st_scoreall():
    """[11-14 사용자 "속도"·"영상당 한 번"] tru: 모든 arm·seed 를 프로세스 하나씩으로 — CLaTr 추출 1 회 로드 · tagclatr 1 회 · r878 esdf+mesh / box_sif / mesh SiF 는
    장면을 한 번 열고 모든 arm 을 채점. 결과 = P('score_all'), row() 가 label 로 거른다."""
    sc = P("score_all"); os.makedirs(sc, exist_ok=True); mir, evs, ok = [], [], []
    for x, s_ in PAIRS():
        a.arm, a.seed = x, s_
        try:
            d, ns = mirror()
        except Exception as ex:   # noqa: BLE001
            log(f"scoreall {x} s{s_} 건너뜀: {ex}"); continue
        if not ns:
            log(f"scoreall {x} s{s_} pred 없음 → 건너뜀"); continue
        L_ = lab(x, s_); mir.append(f"{L_}={d}"); evs.append(f"{L_}@vlm={ev(x, s_)}"); ok.append((x, s_))
    log(f"scoreall {len(ok)} arm·seed: {ok}")
    sh("clatr_all", [PL, "scripts/eval/clatr_score_dir.py", *mir, "--ckpt", CLATR, "--standardization", "dynpose49_d200", "--force", "--out_json", f"{sc}/clatr.json"],
       cwd=LC, env={"PYTHONPATH": ".:main"})
    sh("tagclatr_all", [PL, "tagclatr.py", "--arms", ",".join(mir), "--texts", "tag", "--gpu", a.gpu, "--tag_dir", TAG_TRU if a.set == "tru" else S["tag_td"]], cwd=f"{R}/tmp/r931", gpu=False)
    if a.set != "tru":
        return
    open(f"{sc}/arms_vlm.txt", "w").write("\n".join(evs) + "\n")
    open(f"{sc}/arms_box.txt", "w").write("\n".join(x.replace("@vlm=", "=") for x in evs) + "\n")
    sh("scene_all", [PV, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", f"ms5tru_all", "--arms", ",".join(evs), "--score_work", f"{sc}/r878", "--res", f"{sc}/res",
                     "--stages", "split,scene,table", "--ckpts", "v6vlm", "--sif", "0", "--mesh", "1", "--clatr_full", "0", "--coll", "esdf", "--gpu", a.gpu, "--scene_workers", "16",
                     "--seg_list", SEG()], cwd=R, gpu=False)
    sh("boxsif_all", [PV, "-u", "eval/box_sif.py", "--arms_file", f"{sc}/arms_box.txt", "--entries", ents("sc"), "--out", f"{sc}/boxsif", "--workers", "24"], gpu=False)
    sh("meshsif_all", [PV, "-u", "eval/scene_score.py", "--arms_file", f"{sc}/arms_vlm.txt", "--out", f"{sc}/meshsif", "--mesh_meta_recon", "1", "--graph_root", CSP.TRU["graph"],
                       "--eval_data", CSP.TRU["eval"], "--corpus", C6, "--prompts_name", "prompts_vlmfin.json", "--ref_eval_dir", OURS_TRU, "--coll", "",
                       "--sif", "mesh", "--entries", ents("sc"), "--workers", "16"], env={"OMP_NUM_THREADS": "4"})


def st_invall():
    """[11-14] SiF visible: 모든 arm·seed 를 subject_inview 한 프로세스에 (장면 점군을 영상당 한 번 만들고 arm 전부 채점). 조각 = 영상 단위 (--part/--nparts)."""
    arms = []
    for x, s_ in PAIRS():
        e = ev(x, s_)
        if os.path.isdir(e):
            arms += ["--arm", f"{lab(x, s_)}={e}"]
    G = groups(); ns = lines(ents("sc")); vids = sorted({n[len("dynpose_"):].rsplit("_", 1)[0] for n in ns}); mine = set(vids[a.part:: a.nparts])
    ch = [n for n in ns if n[len("dynpose_"):].rsplit("_", 1)[0] in mine]; d = P("inv_all"); os.makedirs(d, exist_ok=True)
    if os.path.isfile(f"{d}/c{a.part}/rows.csv"):
        log(f"invall c{a.part} 있음"); return
    ef = f"{d}/ents_{a.part}of{a.nparts}.txt"; open(ef, "w").write("\n".join(ch) + "\n")
    ex = (["--tru", "1", "--cloud_source", "memory", "--graph_root", CSP.TRU["graph"], "--eval_data", CSP.TRU["eval"]] if a.set == "tru" else
          ["--graph_root", GRAPH(), "--eval_data", EVR(), "--corpus", COR(), "--prompts_name", S["prompts"], "--cloud_source", "memory"])
    log(f"invall c{a.part}/{a.nparts}: 영상 {len(mine)} · 세그 {len(ch)} · arm {len(arms) // 2}")
    sh(f"invall{a.part}", [PV, "-u", "eval/subject_inview.py", *arms, "--ref_eval_dir", REF(), "--entries", ef, "--out", f"{d}/c{a.part}", "--gpu", a.gpu,
                           "--workers", "2", "--threads", "8", *ex], env={"OMP_NUM_THREADS": "8"}, gpu=False)


# ------------------------------------------------------------------ diversity · table
def mats(p):
    return np.array([f["transform_matrix"] for f in json.load(open(p))["frames"]], np.float64)


def scale_of(n):
    v, k = vk(n); root = f"{C6}/dynpose" if a.set == "tru" else f"{COR()}/dynpose"
    return float(json.load(open(f"{root}/{v}/da3/avg_scale_context_first_cam/{k}.json")))


def st_div():
    """= camera_generation/pipelines/ms5/run.py st_div: (주) CLaTr 궤적 embedding (mirror preds.npy m_pred_latents) 세그별 seed 쌍 L2 평균 → 세그 평균 · (보조) 첫 카메라 정렬 위치 프레임평균 L2 / S."""
    import torch  # noqa: F401
    res = {}; ns = names(); Sx = {n: scale_of(n) for n in ns}
    for arm in ARMS[a.set]:
        E, Pp, Rp, miss = {}, {}, {}, []
        for s in SEEDS:
            f = f"{xb(arm, s)}/mir/preds.npy"
            if not os.path.isfile(f):
                miss.append(s); continue
            d = np.load(f, allow_pickle=True).item(); lat = d["m_pred_latents"]; lat = lat.numpy() if hasattr(lat, "numpy") else np.asarray(lat)
            E[s] = dict(zip([os.path.basename(x)[:-len("_transforms_pred.")] for x in d["pred_filenames"]], lat)); Pp[s] = {}
            for n in ns:
                p = f"{ev(arm, s)}/test/{n}_transforms_pred.json"
                if os.path.isfile(p):
                    X = mats(p); A_ = np.linalg.inv(X[0])[None] @ X; Pp[s][n] = A_[:, :3, 3]; Rp.setdefault(s, {})[n] = A_[:, :3, :3]
        if miss:
            log(f"div {arm} seed {miss} 채점 없음 → 건너뜀"); res[arm] = dict(missing_seeds=miss); continue
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import divmetrics as DM   # [11-14] APD·variance 공용 (run.py 와 같은 식)
        er = [DM.seg_emb([E[s][n] for s in SEEDS]) for n in ns if all(n in E[s] for s in SEEDS)]
        tr = [DM.seg_traj([Pp[s][n] for s in SEEDS], [Rp[s][n] for s in SEEDS], Sx[n]) for n in ns if all(n in Pp[s] for s in SEEDS)]
        res[arm] = DM.aggregate(er, tr); log(f"div {arm} {res[arm]}")
    os.makedirs(S["out"], exist_ok=True); json.dump(res, open(f"{S['out']}/diversity.json", "w"), indent=1)


J = lambda f: json.load(open(f)) if os.path.isfile(f) else {}


def SCD(arm=None, s=None):
    """채점 폴더. [11-14] tru + CineSync 전체 목록 (10,914) = score_full (6k 판 score 와 섞지 않음), 그 밖 = score (예전 그대로)."""
    return P("score_all") if (a.set == "tru" and FULLTRU()) else f"{xb(arm, s)}/score"   # tru 전체판 = 모든 arm·seed 를 한 번에 (st_scoreall)


def FULLTRU():
    sys.path.insert(0, f"{R}/camera_generation/dataset/cinesync"); import source as _CS
    return _CS.use()


def tru_dirs(arm, s):
    return [SCD(arm, s)]


def tru_rows(arm, s, rel, filt, reader="csv"):
    out, seen = [], set()
    for d in tru_dirs(arm, s):
        p = f"{d}/{rel}"
        if not os.path.isfile(p):
            continue
        rows = list(csv.DictReader(open(p))) if reader == "csv" else J(p).get("rows", [])
        for r in rows:
            k = (r.get("name") or r.get("entry"))
            if filt(r) and k not in seen:
                seen.add(k); out.append(r)
    return out


def tru_scored(arm, s):
    """이미 scene esdf 채점이 끝난 세그 (원래 score 폴더 + score_add)."""
    L_ = lab(arm, s)
    return {r["entry"] for r in tru_rows(arm, s, "r878/tru/scene_vlm/coll_esdf/per_entry.csv", lambda r: r["arm"] == f"{L_}@vlm")}
Mn = lambda xs: (float(np.mean(xs)) if len(xs) else None)


def row(arm, s):
    sc = SCD(arm, s); L_ = lab(arm, s); G = groups(); keep = set(names())
    c = J(f"{sc}/clatr.json"); c = c.get(L_) or (list(c.values())[0] if c else {})
    if not c:
        raise FileNotFoundError(f"{sc}/clatr.json")
    iv = {n: v for n, v in inv_all(arm, s).items() if n in keep and G[n]["sc"]}; la = [v for n, v in iv.items() if G[n]["aim"] == "look_at"]
    if a.set == "tru":
        pf = f"{R}/tmp/r931/ev/{L_}@tag/preds_pcf.csv"
        tg = Mn([float(r["captions/score"]) for r in csv.DictReader(open(pf)) if r["filename"][5:-len("_transforms_ref.")] in keep]) if os.path.isfile(pf) else None
        B = tru_rows(arm, s, "boxsif/rows.csv", lambda r: r["arm"] == L_ and r["name"] in keep)   # [11-14] score + score_add 합침
        Ms = tru_rows(arm, s, "meshsif/sifmesh/chunk_all.json", lambda r: r["arm"] == f"{L_}@vlm" and r["name"] in keep, reader="json")
        cc, ncs = [], []
        for m in ("esdf", "mesh"):
            Xr = tru_rows(arm, s, f"r878/tru/scene_vlm/coll_{m}/per_entry.csv", lambda r: not r.get("error") and r["arm"] == f"{L_}@vlm" and r["entry"] in keep)
            ncs.append(len(Xr)); cc += [Mn([float(r["coll_any"]) for r in Xr]), Mn([float(float(r["coll_static_frac"]) > 0) for r in Xr]), Mn([float(float(r["coll_dyn_frac"]) > 0) for r in Xr])]
        return dict(n=c.get("n"), FD=c.get("clatr/fcd"), Coverage=c.get("clatr/coverage"), CLaTr=c.get("clatr/clatr_score"), CLaTr_Tag=tg, F1=c.get("captions/fscore"),
                    SiF_rate=Mn([float(r["sif_rate_b80"]) for r in B]), SiF_frac=Mn([float(r["sif_frac_b80"]) for r in B]), SiF_vis_sc=Mn(list(iv.values())), SiF_vis_la=Mn(la),
                    SiF_mesh_rate=Mn([float(r["sif_rate_b80"]) for r in Ms]), SiF_mesh_frac=Mn([float(r["sif_frac_b80"]) for r in Ms]),
                    SiF_mesh_vis=Mn([float(r["sif_visible_mesh"]) for r in Ms if "sif_visible_mesh" in r]),
                    ESDF_all=cc[0], ESDF_static=cc[1], ESDF_dyn=cc[2], mesh_all=cc[3], mesh_static=cc[4], mesh_dyn=cc[5],
                    _n=dict(box=len(B), mesh=len(Ms), vis_sc=len(iv), vis_la=len(la), esdf=ncs[0], mesh_coll=ncs[1]))
    tg = J(f"{R}/tmp/r931/clatr/tag__{L_}@tag.json").get(f"{L_}@tag", {}).get("clatr/clatr_score")
    b = [r for r in csv.DictReader(open(f"{sc}/boxsif/rows.csv")) if r["arm"] == L_] if os.path.isfile(f"{sc}/boxsif/rows.csv") else []
    ce = [r for r in csv.DictReader(open(f"{sc}/scene/coll_esdf/per_entry.csv")) if r["arm"] == L_ and not r.get("error")] if os.path.isfile(f"{sc}/scene/coll_esdf/per_entry.csv") else []
    return dict(n=c.get("n"), FD=c.get("clatr/fcd"), Coverage=c.get("clatr/coverage"), CLaTr=c.get("clatr/clatr_score"), CLaTr_Tag=tg, F1=c.get("captions/fscore"),
                SiF_rate=Mn([float(r["sif_rate_b80"]) for r in b]), SiF_frac=Mn([float(r["sif_frac_b80"]) for r in b]), SiF_vis_sc=Mn(list(iv.values())), SiF_vis_la=Mn(la),
                ESDF_all=Mn([float(r["coll_any"]) for r in ce]), ESDF_static=Mn([float(float(r["coll_static_frac"]) > 0) for r in ce]),
                ESDF_dyn=Mn([float(float(r["coll_dyn_frac"]) > 0) for r in ce]), _n=dict(box=len(b), vis_sc=len(iv), vis_la=len(la), esdf=len(ce)))


PCT = {"SiF_rate", "SiF_frac", "SiF_vis_sc", "SiF_vis_la", "SiF_mesh_rate", "SiF_mesh_frac", "SiF_mesh_vis", "ESDF_all", "ESDF_static", "ESDF_dyn", "mesh_all", "mesh_static", "mesh_dyn"}
HDR = {"FD": "FD", "Coverage": "Coverage", "CLaTr": "CLaTr", "CLaTr_Tag": "CLaTr-Tag", "F1": "F1", "SiF_rate": "SiF rate", "SiF_frac": "SiF fraction",
       "SiF_vis_sc": "SiF visible (subject-centric)", "SiF_vis_la": "SiF visible (look_at)", "SiF_mesh_rate": "SiF mesh rate", "SiF_mesh_frac": "SiF mesh frac",
       "SiF_mesh_vis": "SiF mesh visible", "ESDF_all": "ESDF all", "ESDF_static": "ESDF static", "ESDF_dyn": "ESDF dyn", "mesh_all": "mesh all", "mesh_static": "mesh static", "mesh_dyn": "mesh dyn"}


def cols():
    base = ["FD", "Coverage", "CLaTr", "CLaTr_Tag", "F1", "SiF_rate", "SiF_frac", "SiF_vis_sc", "SiF_vis_la"]
    return base + (["SiF_mesh_rate", "SiF_mesh_frac", "SiF_mesh_vis", "ESDF_all", "ESDF_static", "ESDF_dyn", "mesh_all", "mesh_static", "mesh_dyn"] if a.set == "tru"
                   else ["ESDF_all", "ESDF_static", "ESDF_dyn"])


def fmt(k, x):
    return "-" if x is None else (f"{100 * float(x):.2f}" if k in PCT else f"{float(x):.4f}")


def st_table():
    os.makedirs(S["out"], exist_ok=True); raw, summ = [], []; C = cols(); div = J(f"{S['out']}/diversity.json")
    for arm in ARMS[a.set] + REFS:
        rs = {}
        for s in seeds_of(arm):
            try:
                rs[s] = row(arm, s)
            except Exception as e:
                log(f"table {arm} s{s} 빠짐: {e!r}")
        for s, r in rs.items():
            raw.append([LABEL[arm], s, "reuse" if is_exist(arm, s) else "new"] + [fmt(k, r.get(k)) for k in C] + [r.get("n"), json.dumps(r["_n"]), ev(arm, s)])
        out = [LABEL[arm], len(rs)]
        for k in C:
            xs = [float(r[k]) for r in rs.values() if r.get(k) is not None]; sc = 100 if k in PCT else 1; dg = 2 if k in PCT else 4
            out.append("-" if not xs else f"{sc * np.mean(xs):.{dg}f}" + ("" if len(xs) < 2 else f" ± {sc * np.std(xs, ddof=1):.{dg}f}"))
        d = div.get(arm, {}); out += [fmt("x", d.get("div_clatr")), fmt("x", d.get("div_pos_over_S"))]; summ.append(out)
    H = [HDR[k] for k in C]
    with open(f"{S['out']}/raw_arm_seed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["model", "seed", "src"] + H + ["n_clatr", "n_detail", "eval_dir"]); w.writerows(raw)
    with open(f"{S['out']}/summary_mean_std.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow([S["title"], "n_seed"] + H + ["div CLaTr-emb L2", "div pos/S"]); w.writerows(summ)
    G = groups()
    json.dump(dict(set=a.set, title=S["title"], seeds=SEEDS, n_seeds=len(SEEDS), std="sample std (ddof=1)", pct="SiF·ESDF·mesh ×100", seg_list=SEG(), n_seg=len(names()),
                   n_subject_centric=sum(g["sc"] for g in G.values()), n_look_at=sum(g["aim"] == "look_at" for g in G.values()),
                   reuse={f"{k[0]} s{k[1]}": v for k, v in EXIST[a.set].items()}, ref_caption=REF(),
                   sif_visible="subject_inview occlusion memory cloud — subject-centric = " + ("grp oc (prompts_cam_vlmfin)" if a.set == "tru" else "group_of(GT preset) != free") +
                   " · look_at = GT aim look_at; 기존 rows 재사용 + 빠진 세그만 새로",
                   scoring=("ptworld ref clatr_score_dir (v6vlm) · tagclatr tagtext_tru (pcf 평균) · r878 esdf+mesh · box_sif oc · scene_score --sif mesh" if a.set == "tru" else
                            "clatr_score_dir (v6vlm, REF caption) · scene_score esdf · box_sif look_at (*_oc_relab, --no_gt) · tagclatr (세트 tag 문장)"),
                   ours_new_seeds=f"--noise-per-entry --batch-size {OURS_BS} (s42 기존 = 배치별 seed+step, batch 8)",
                   vlm=f"pred_vlmvid_r1def{S['r981']}_s<seed>.jsonl (R981 vlmvid --rules 1 --repairs 2 · R981_OOL · temperature 서버 기본)", script="camera_generation/pipelines/ms5/run.py --set " + a.set),
              open(f"{S['out']}/config.json", "w"), indent=1, ensure_ascii=False)
    log(f"table → {S['out']}/raw_arm_seed.csv · summary_mean_std.csv"); [print(",".join(map(str, r))) for r in summ]


def unlink_tree(root):
    n = 0
    for dp, dn, fn in os.walk(root):
        for f in fn + dn:
            p = os.path.join(dp, f)
            if os.path.islink(p):
                os.unlink(p); n += 1
    return n


def st_clean():   # 채점용 symlink 만 (mir/test · r878 parts · r931 ev 거울) — 실파일 (preds.npy · caption npy) 은 안 지운다
    ps = glob.glob(P("*", "s*", "mir")) + glob.glob(P("*", "s*", "score", "r878", "parts")) + glob.glob(f"{R}/tmp/r931/ev/ms5{a.set}_*@tag")
    log(f"clean symlink {sum(unlink_tree(p) for p in ps)} 개 ({len(ps)} 폴더)")


# ------------------------------------------------------------------ enqueue
SMOKE_ID = "ms5x_smoke"


def st_smoke():
    """[GPU job 하나] rc·tru 앞 --limit 세그로 새 seed 생성 (arm 5 개) · 채점 · inview 한 번씩 → tmp/ms5/smoke_x/ (실패 하나라도 있으면 rc 1 → pump 가 본 job 을 안 넣음)."""
    global S
    lim = a.limit or 12; res = {}
    for st, arms in (("rc", ["ours", "et_rel", "et_ss300", "gd_rel", "gdv54"]), ("tru", ["ours", "et_rel", "gd_rel", "gdv54"])):
        a.set, a.limit = st, lim; S = SETS[st]; _pc.clear()
        todo = [(x, 1, "infer,score") for x in arms] + [(("et_ss300" if st == "rc" else "gd_rel"), (42 if st == "rc" else 0), "score"), ("gdv54", 1, "inv")]
        for arm, seed, stages in todo:
            a.arm, a.seed, a.part, a.nparts = arm, seed, 0, 1; k = f"{st}/{arm}/s{seed}/{stages}"
            try:
                for x in stages.split(","):
                    globals()[f"st_{x}"]()
                r = row(arm, seed) if "score" in stages else {"inv": len(inv_all(arm, seed))}
                res[k] = dict(ok=True, row={kk: (fmt(kk, v) if kk != "_n" and not isinstance(v, (dict, int)) else v) for kk, v in r.items()})
            except BaseException as e:   # SystemExit 포함
                res[k] = dict(ok=False, err=repr(e)[:400])
            log(f"smoke {k} → {res[k]}")
    a.set = "rc"; S = SETS["rc"]; out = os.path.join(M, "smoke_x", "smoke_summary.json"); json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    bad = [k for k, v in res.items() if not v["ok"]]; log(f"smoke 끝 실패 {len(bad)}/{len(res)} {bad} → {out}")
    if bad:
        raise SystemExit(1)


def plan_jobs():
    """세트의 job 목록 + 의존 (deps = rc 0 필요 · soft = 끝나기만). bash 대기 루프 대신 st_pump 가 의존이 풀린 job 만 queue.jsonl 에 넣는다
    (대기 job 이 배정기 메모리 예약을 잡아 다른 job 을 막지 않게)."""
    PY = f"{PL} -u {RUNPY} --set {a.set}"; jobs = []; pr = S["prio"]

    def job(i, cmd, mem, desc, deps=(), soft=()):
        jobs.append(dict(id=i, cmd=cmd, mem_gb=mem, gpus=GPUS if a.set not in ("csx", "rcx", "csx2", "rcx2", "cxk") else "0123", prio=pr, train=False, cwd=R, desc=desc, _deps=list(deps), _soft=list(soft)))
    pre = f"ms5{a.set}"; after = CS_AFTER if a.set == "cs" else CSX_AFTER if a.set == "csx" else RCX_AFTER if a.set == "rcx" else CSX2_AFTER if a.set == "csx2" else RCX2_AFTER if a.set == "rcx2" else CXK_AFTER if a.set == "cxk" else []; fin = []
    vlm_id = f"{pre}_vlm"
    job(vlm_id, f"{PY} --stage vlm --gpu {{GPU}}", MEM["vlm"], f"ms5 {a.set} VLM preset seed 5 개 (Qwen3-VL 서버 하나)", deps=["cs600_vlm"] if a.set == "cs" else ["r1031cs_text2"] if a.set == "csx2" else ["r1031rcx2_text2"] if a.set == "rcx2" else ["r1083cxk_text2"] if a.set == "cxk" else [])   # [R1031] csx2 는 선정 (corpus 목록) 뒤
    for arm in ARMS[a.set] + REFS:
        if a.set in ("csx", "rcx", "csx2", "rcx2", "cxk"):   # [R1030] release tag 문장이 필요한 arm (et_rel·gd_rel) 만 sota 를 기다리고 나머지는 Ours·E.T. A+OBB·GenDoP 영상 뒤 바로
            _A = CSX_AFTER if a.set == "csx" else RCX_AFTER if a.set == "rcx" else RCX2_AFTER if a.set == "rcx2" else CXK_AFTER if a.set == "cxk" else CSX2_AFTER
            if a.set in ("csx2", "rcx2", "cxk"):   # [R1031] arm 이 실제로 쓰는 기본 seed job 만 기다린다 (GenDoP 영상 은 release 뒤라 다른 arm 을 붙잡지 않게)
                after = {"et_rel": [_A[0]], "gd_rel": [_A[0]], "gdv54": [_A[2]]}.get(arm, [_A[1]])
            else:
                after = _A if arm in ("et_rel", "gd_rel") else [x for x in _A if not x.endswith("_sota")]
        for s in seeds_of(arm):
            base_ = f"{pre}_{arm}_s{s}"
            if is_exist(arm, s):
                sid = f"{base_}_score"; job(sid, f"{PY} --arm {arm} --seed {s} --stage score --gpu {{GPU}}", MEM["score"], f"ms5 {a.set} {arm} s{s} (기존) 채점", deps=after)
                idep, isoft = (after, CS_INV_AFTER if a.set == "cs" else [])
                if arm == "srccam" and a.set in ("cs", "csx", "rcx", "csx2", "rcx2", "cxk"):   # cs Source camera 폴더는 score job 이 만든다
                    idep, isoft = [sid], []
            else:
                sid = f"{base_}_infer_score"
                job(sid, f"{PY} --arm {arm} --seed {s} --stage infer,score --gpu {{GPU}}", max(MEM[arm], MEM["score"]), f"ms5 {a.set} {arm} s{s} 추론+채점",
                    deps=after + ([vlm_id] if arm in ("pm3", "vlmfit") else []))
                idep, isoft = [sid], []
            fin.append(sid); n = NINV[a.set]
            for k in range(n):
                iid = f"{base_}_inv{k}"; fin.append(iid)
                job(iid, f"{PY} --arm {arm} --seed {s} --stage inv --part {k} --nparts {n} --gpu {{GPU}}", MEM["inv"], f"ms5 {a.set} {arm} s{s} SiF visible 조각 {k}/{n}",
                    deps=idep, soft=isoft)
    job(f"{pre}_final", f"{PY} --stage div,table,clean --gpu {{GPU}}", 4, f"ms5 {a.set} diversity·표·symlink 정리", soft=fin)
    return jobs


def _qids():
    return {json.loads(l)["id"] for l in open(f"{Q}/queue.jsonl") if l.strip() and not l.startswith("#")}


def _done(i):   # None = 아직 · rc 문자열
    f = f"{Q}/done/{i}"
    return open(f).read().strip() if os.path.isfile(f) else None


def st_pump():
    """의존이 풀린 job 을 queue.jsonl 에 넣는다 (2 분 주기). strict 의존이 rc≠0 으로 3.2 h 넘게 그대로면 (배정기 auto-retry 창 지남) 그 job 은 막힘 = 표에서 '-'.
    final 이 들어가면 끝 (최대 96 h)."""
    jobs = plan_jobs(); blocked = set(); t0 = time.time()
    while time.time() - t0 < 96 * 3600:
        q = _qids(); new = []; gate = _done(SMOKE_ID)   # smoke 통과 (rc 0) 전엔 VLM job 만
        for j in jobs:
            if j["id"] in q or j["id"] in blocked or (gate != "0" and not j["id"].endswith("_vlm")):
                continue
            bad = [d for d in j["_deps"] if _done(d) not in (None, "0") and time.time() - os.path.getmtime(f"{Q}/done/{d}") > 3.2 * 3600]
            if bad or any(d in blocked for d in j["_deps"]):
                blocked.add(j["id"]); log(f"pump 막힘 {j['id']} (의존 실패 {bad or [d for d in j['_deps'] if d in blocked]})"); continue
            if all(_done(d) == "0" for d in j["_deps"]) and all(_done(d) is not None or d in blocked for d in j["_soft"]):
                new.append(j)
        if new:
            with open(f"{Q}/queue.jsonl", "a") as f:
                for j in new:
                    f.write(json.dumps({k: v for k, v in j.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
            log(f"pump +{len(new)} job: {[j['id'] for j in new][:6]}{' …' if len(new) > 6 else ''}")
        if f"ms5{a.set}_final" in _qids():
            log(f"pump 끝 (막힘 {len(blocked)}: {sorted(blocked)[:8]})"); return
        time.sleep(120)
    raise SystemExit("pump 96 h 초과")


def st_enqueue():   # pump job 하나만 넣는다 (CPU, mem 1) — 나머지는 pump 가 의존이 풀릴 때 넣음
    if a.set == "tru":
        st_subset()
    jobs = plan_jobs(); pid = f"ms5{a.set}_pump"
    if a.dry:
        for j in jobs:
            print(j["id"], j["mem_gb"], "deps", j["_deps"][:3], "soft", len(j["_soft"]), j["cmd"][-110:])
        log(f"enqueue (dry) pump + {len(jobs)} job"); return
    if SMOKE_ID not in _qids():
        sj = dict(id=SMOKE_ID, cmd=f"{PL} -u {RUNPY} --set rc --stage smoke --limit 12 --gpu {{GPU}}", mem_gb=46, gpus=GPUS, prio=19, train=False, cwd=R,
                  desc="ms5x (rc·cs·tru) smoke — rc·tru 12 세그 생성·채점·inview, 통과해야 pump 가 본 job 을 넣음")
        open(f"{Q}/queue.jsonl", "a").write(json.dumps(sj, ensure_ascii=False) + "\n"); log(f"enqueue {SMOKE_ID}")
    if pid in _qids():
        log(f"{pid} 이미 있음"); return
    pj = dict(id=pid, cmd=f"{PL} -u {RUNPY} --set {a.set} --stage pump --gpu {{GPU}}", mem_gb=1, gpus=GPUS, prio=S["prio"], train=False, cwd=R,
              desc=f"ms5 {a.set} 의존 펌프 ({len(jobs)} job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀)")
    open(f"{Q}/queue.jsonl", "a").write(json.dumps(pj, ensure_ascii=False) + "\n"); log(f"enqueue {pid} (관리 job {len(jobs)})")


def main(args):
    global a, S
    a = args; S = SETS[a.set]; os.makedirs(P(), exist_ok=True)
    if a.arm in REFS and a.seed != "ref" and "enqueue" not in a.stage and "table" not in a.stage:
        a.seed = "ref"
    for st in a.stage.split(","):
        globals()[f"st_{st}"]()
    log(f"=== ms5x {a.set} {a.stage} DONE ===")
