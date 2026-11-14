"""(sota4) 이 코드가 답하는 질문: 최종 SOTA 표 4 세트 (v6 · TRUMANS · ReCam x600 relab · CineScene) 의 각 행 SiF visible 을
subject-centric (그 세트 inview entries 전체) 과 look_at (GT aim == look_at) 두 열로 나누면 얼마인가? (사용자 11-13 fill-gaps)
값 = 세그별 inview_mean (eval/subject_inview.py rows.csv) 세그 평균 ×100 — 기존 표 'SiF visible' 과 같은 정의 (camsteer fulltable 의 sc/look_at 분리를 4 세트·전 행으로).
ReCam·CineScene 은 inview entries 자체가 aim look_at 만 (r1002 rc_oc_entries · sotagap oc_entries) 이라 두 열이 같은 집합이다.
행 출처가 없거나 rows.csv 가 덜 찼으면 n 으로 드러낸다 (빈칸 = 출처 없음).
사용: python camera_generation/pipelines/sota4/run.py [--out results/<dir>]"""
import argparse, csv, glob, json, os
R = "/data1/cympyc1785/LatentCamVid"; T = f"{R}/tmp"; C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"
RCB = {"rc": ("/data1/cympyc1785/data/r998_rc_first49_x600", "prompts_vlm_relab.json"), "cs": ("/data1/cympyc1785/data/cs_first49_x600", "prompts_vlm.json")}
ENTS = {"v6": f"{T}/r948/ent_inv_all.txt", "tru": f"{T}/etss300/tru/ents_oc_th01.txt", "rc": None, "cs": None}
# (행, [(rows.csv glob, arm 이름)]) — 앞 출처가 우선 (세그당 처음 값)
REG = {
 "v6": [("E.T. release", [(f"{T}/r960/inviewllm/rows.csv", "et_rel_tagllm")]),
        ("E.T. A+OBB ss ep300", [(f"{T}/etss300/v6/inv/c*/rows.csv", "ET_Abox_ss300")]),
        ("GenDoP release", [(f"{T}/r960/inviewllm/rows.csv", "gendop_rel_tagllm")]),
        ("GenDoP 영상 gdv54", [(f"{T}/gdv54/v6/inv/c*/rows.csv", "GenDoP_video_gdv54")]),
        ("VLM+MathPreset 혼합판", [(f"{T}/r1002/inviewq_vlm_pm3/c*/rows.csv", "PresetMath3_vlm")]),
        ("Ours", [(f"{T}/r948/inview_sota_[AB]/rows.csv", "Ours_TSG")]),
        ("Ours+J3", [(f"{T}/gj3/inv_v6/c*/rows.csv", "gj3_J3_v6")]),
        ("VLM+fitting (참고, 재fit)", [(f"{T}/r1002/inviewq_vlm_lf/c*/rows.csv", "VLMFit_r1002")]),
        ("Static", [(f"{T}/r948/inview_sota_[AB]/rows.csv", "Static")]),
        ("Source camera", [(f"{T}/camsteer/srccam_full/inv/c*/rows.csv", "srccam_full")]),
        ("GT", [(f"{T}/r948/inview_sota_[AB]/rows.csv", "GT")])],
 "tru": [("E.T. release", [(f"{T}/r970/inview_tru_tagllm/rows.csv", "ET_release_tagllm")]),
         ("E.T. A+OBB ss ep300", [(f"{T}/etss300/tru/inv/c*/rows.csv", "ET_Abox_ss300")]),
         ("GenDoP release", [(f"{T}/r970/inview_tru_tagllm/rows.csv", "GenDoP_release_tagllm")]),
         ("GenDoP 영상 gdv54", [(f"{T}/gdv54/tru/inv/c*/rows.csv", "GenDoP_video_gdv54")]),
         ("VLM+MathPreset 혼합판", [(f"{T}/r1002/inviewq_tru_vlm_pm3/c*/rows.csv", "PresetMath3_vlm_tru")]),
         ("Ours", [(f"{T}/r970/inview_tru_0[01]/rows.csv", "Ours_TSG")]),
         ("Ours+J3", [(f"{T}/gj3/inv_tru/c*/rows.csv", "gj3_J3_tru")]),
         ("VLM+fitting (참고, 재fit)", [(f"{T}/r1002/inviewq_tru_vlm_lf/c*/rows.csv", "VLMFit_tru_r1002")]),
         ("Static", [(f"{T}/trugs/static/inv/c*/rows.csv", "trugs_static")]),
         ("Source camera", [(f"{T}/trugs/src/inv/c*/rows.csv", "trugs_src")]),
         ("GT", [(f"{T}/trugs/gt/inv/c*/rows.csv", "trugs_gt")])],
 "rc": [("E.T. release", [(f"{T}/r998/sota_r998_rc_first49_x600/score/inview/rows.csv", "etrel_tag")]),
        ("E.T. A+OBB ss ep300", [(f"{T}/etss300/rc/inv/c*/rows.csv", "etAbox_ss300")]),
        ("GenDoP release", [(f"{T}/r998/sota_r998_rc_first49_x600/score/inview/rows.csv", "gdrel_tag")]),
        ("GenDoP 영상 gdv54", [(f"{T}/gdv54/rc/inv/c*/rows.csv", "gdv54")]),
        ("VLM+MathPreset 혼합판", [(f"{T}/r1002/inviewq_rc_vlm_pm3/c*/rows.csv", "PresetMath3_vlm_rc")]),
        ("Ours", [(f"{T}/r998/sota_r998_rc_first49_x600_relab/score/inview/rows.csv", "ours_s42")]),
        ("Ours+J3", []),
        ("VLM+fitting (참고)", [(f"{T}/r1002/inviewq_rc_vlm_lf/c*/rows.csv", "VLMFit_rc_r1002")]),
        ("Static", [(f"{T}/r998/sota_r998_rc_first49_x600_relab/score/inview_static/rows.csv", "static")]),
        ("Source camera", [(f"{T}/r1002/inviewq_rc_vlm_srccam/c*/rows.csv", "SrcCam_rc_r1002")]),
        ("GT", [(f"{T}/r998/sota_r998_rc_first49_x600_relab/score/inview_gt/rows.csv", "gtcam")])],
 "cs": [("E.T. release", [(f"{T}/r998/sota_cs_first49_x600_n600/score/inview*/rows.csv", "etrel_tag"), (f"{T}/r998/sota_cs_first49_x600/score/inview/rows.csv", "etrel_tag")]),
        ("E.T. A+OBB ss ep300", [(f"{T}/etss300/cs_n600/inv/c*/rows.csv", "etAbox_ss300"), (f"{T}/etss300/cs/inv/c*/rows.csv", "etAbox_ss300")]),
        ("GenDoP release", [(f"{T}/r998/sota_cs_first49_x600_n600/score/inview*/rows.csv", "gdrel_tag"), (f"{T}/r998/sota_cs_first49_x600/score/inview/rows.csv", "gdrel_tag")]),
        ("GenDoP 영상 gdv54", [(f"{T}/gdv54/cs_n600/inv/c*/rows.csv", "gdv54"), (f"{T}/gdv54/cs/inv/c*/rows.csv", "gdv54")]),
        ("VLM+MathPreset 혼합판", [(f"{T}/r1002/inviewq_cs_vlm_pm3/c*/rows.csv", "PresetMath3_vlm_cs"), (f"{T}/r1002/inviewq_cs_vlm_pm3s/c*/rows.csv", "PresetMath3ss_vlm_cs")]),
        ("Ours", [(f"{T}/r998/sota_cs_first49_x600_n600/score/inview*/rows.csv", "ours_s42"), (f"{T}/r998/sota_cs_first49_x600/score/inview/rows.csv", "ours_s42")]),
        ("Ours+J3", []),
        ("VLM+fitting (참고)", [(f"{T}/r1002/inviewq_cs_vlm_lf/c*/rows.csv", "VLMFit_cs_r1002")]),
        ("Static", [(f"{T}/r998/sota_cs_first49_x600_n600/score/inview*/rows.csv", "static"), (f"{T}/r998/sota_cs_first49_x600/score/inview/rows.csv", "static")]),
        ("Source camera", [(f"{T}/r1002/inviewq_cs_vlm_srccam/c*/rows.csv", "SrcCam_cs_r1002")]),
        ("GT", [(f"{T}/r998/sota_cs_first49_x600_n600/score/inview*/rows.csv", "gtcam"), (f"{T}/r998/sota_cs_first49_x600/score/inview/rows.csv", "gtcam")])],
}
_P = {}


def aim(st, n):
    v, k = n[len("dynpose_"):].rsplit("_", 1)
    f = f"{C6}/dynpose/{v}/da3/prompts_vlmfin.json" if st in ("v6", "tru") else f"{RCB[st][0]}/corpus/dynpose/{v}/da3/{RCB[st][1]}"
    if f not in _P:
        _P[f] = json.load(open(f)) if os.path.isfile(f) else {}
    return str(_P[f].get(k, {}).get("aim", ""))


def vals(srcs, keep):
    V, used = {}, []
    for pat, arm in srcs:
        fs = sorted(glob.glob(pat))
        for f in fs:
            for r in csv.DictReader(open(f)):
                if r.get("arm") == arm and r.get("inview_mean") not in ("", "None", "nan", None) and (keep is None or r["name"] in keep):
                    V.setdefault(r["name"], float(r["inview_mean"]))
        if fs and V:
            used.append(pat); break   # 앞 출처가 있으면 그것만 (n600 판 우선)
    return V, used


def main(a):
    os.makedirs(a.out, exist_ok=True); rows = [["set", "row", "SiF visible (subject-centric)", "n_sc", "SiF visible (look_at)", "n_look_at", "source"]]
    for st, reg in REG.items():
        keep = set(open(ENTS[st]).read().split()) if ENTS[st] else None
        for lab, srcs in reg:
            V, used = vals(srcs, keep); la = [x for n, x in V.items() if aim(st, n) == "look_at"]
            p = lambda xs: f"{100 * sum(xs) / len(xs):.2f}" if xs else "-"
            rows.append([st, lab, p(list(V.values())), len(V), p(la), len(la), ";".join(used) or "(없음)"])
    o = f"{a.out}/sif_visible_sc_lookat.csv"
    csv.writer(open(o, "w", newline="", encoding="utf-8")).writerows(rows)
    for r in rows:
        print(",".join(map(str, r[:6])))
    print("→", o)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{R}/results/20261113_sota4_sifvis"); main(ap.parse_args())
