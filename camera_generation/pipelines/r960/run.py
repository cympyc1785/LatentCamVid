"""(R960) 이 코드가 답하는 질문: SOTA release (E.T. · GenDoP) 를 **tag text 로 돌린** 궤적 (R820 tagpl 입력 문장) 을 v6 test raw 로 채점하면 얼마인가 — SOTA 비교표 release 행 교체용.
사용자 11-11 "sota 비교에서 release 는 tag text 로 돌린거로 채워줘" · "worlddirector 는 빼줘".
- E.T.: R820 tagpl 판은 R909 frame 수정 (--et_frame cam0) 전이라 tagpl 문장 (tmp/r820/out_tagpl/text_tagpl) 으로 다시 추론 (cam0 · raw · seed 42, r911 infer 와 같은 인자).
- GenDoP: R820 tagpl 출력 (pred_gendop) 그대로 → r844 어댑터 (anchor 판) → r905 gdwd raw 변환 (GT0 · Pid⁻¹ · P0 · rel).
단계 (--stage 쉼표): infer_et · build_et · adapt_gd · build_gd · score · boxsif · tagclatr · table"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/r960"; DS = f"{R}/camera_generation/dataset"
C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; SPLIT_V6 = f"{C6}/seg_list_dynpose_test_v6.txt"
PG, PV, PL = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("GenDoP", "vista4d", "latentcam"))
GL = np.diag([1.0, -1.0, -1.0, 1.0]); TXT = f"{R}/tmp/r820/out_tagpl/text_tagpl"; ANC_ET = f"{R}/tmp/r844/eval/et_full"; REF_V6 = f"{R}/tmp/r844/ref_v6"
EV = {"et": f"{L}/eval/et_rel_tag", "gd_anc": f"{L}/eval/gendop_tag_anc", "gd": f"{L}/eval/gendop_rel_tag"}
ARMS = {"et_rel_tag": EV["et"], "gendop_rel_tag": EV["gd"]}
ET_SEED = "42"; PRED_ET = ""   # [ms5] seed·pred 폴더 덮어쓰기 (빈 값 = 예전 그대로 f"{L}/pred_et{SFX}")
SFX = ""; GD_PRED = f"{R}/tmp/r820/out_tagpl/pred_gendop"   # [R993] --sfx llm --txt <native tag 문장> --gd_pred <pred> = 새 이름 (et_rel_tagllm · gendop_rel_tagllm), 기본 = 예전 그대로


def setup(a):
    global TXT, EV, ARMS, SFX, GD_PRED
    SFX = a.sfx; TXT = a.txt or TXT; GD_PRED = a.gd_pred or GD_PRED
    if SFX:
        EV = {"et": f"{L}/eval/et_rel_tag{SFX}", "gd_anc": f"{L}/eval/gendop_tag{SFX}_anc", "gd": f"{L}/eval/gendop_rel_tag{SFX}"}
        ARMS = {f"et_rel_tag{SFX}": EV["et"], f"gendop_rel_tag{SFX}": EV["gd"]}
log = lambda m: (print(time.strftime("[%m-%d %H:%M] ") + m, flush=True), open(f"{L}/run.out", "a").write(time.strftime("[%m-%d %H:%M] ") + m + "\n"))


def sh(tag, cmd, cwd=R, env=None):
    t0 = time.time(); log(f"start {tag}")
    rc = subprocess.call(cmd, cwd=cwd, env={**os.environ, **(env or {})}, stdout=open(f"{L}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc:
        raise SystemExit(f"{tag} 실패 → {L}/logs/{tag}.log")


mats = lambda js: np.array([f["transform_matrix"] for f in js["frames"]], dtype=np.float64)


def link_side(src_test, out_test, nm):
    for suf in ("_transforms_ref.json", "_caption.json"):
        q = f"{out_test}/{nm}{suf}"
        if not os.path.lexists(q) and os.path.exists(f"{src_test}/{nm}{suf}"):
            os.symlink(os.path.realpath(f"{src_test}/{nm}{suf}"), q)


def valid(out):
    names = sorted(os.path.basename(x)[:-len("_transforms_pred.json")] for x in glob.glob(f"{out}/test/*_transforms_pred.json"))
    open(f"{out}/test_valid.txt", "w").write("\n".join(names) + "\n"); return len(names)


def infer_et(a):   # = tmp/r911/run.py infer (raw, v6) 에서 --text_dir 만 tagpl
    sh(f"infer_et{SFX}", [PG, "-u", "exec/run_director_batch.py", "--split", SPLIT_V6, "--cloud_root", "out_dynpose_v5", "--text_dir", TXT, "--corpus", C6, "--prefix", "dynpose",
                    "--track_file", "target_track.npz", "--seed", ET_SEED, "--et_frame", "cam0", "--scale_mode", "raw", "--out", PRED_ET or f"{L}/pred_et{SFX}"], cwd=DS, env={"CUDA_VISIBLE_DEVICES": a.gpu})


def build_et(a):   # = tmp/r911/run.py build_from_npz (c2w 그대로, 이름·ref·caption = r844 et_full)
    out = EV["et"]; os.makedirs(f"{out}/test", exist_ok=True); miss = 0
    for f in sorted(glob.glob(f"{ANC_ET}/test/*_transforms_pred.json")):
        nm = os.path.basename(f)[:-len("_transforms_pred.json")]
        if nm.startswith("dynpose_tru_"):
            continue
        v, k = nm[len("dynpose_"):].rsplit("_", 1); z = f"{PRED_ET or f'{L}/pred_et{SFX}'}/director__{v}__{k}.npz"
        if not os.path.isfile(z):
            miss += 1; continue
        P = np.asarray(np.load(z, allow_pickle=True)["c2w"], dtype=np.float64); js = json.load(open(f))
        for fr, m in zip(js["frames"], P):
            fr["transform_matrix"] = m.tolist()
        json.dump(js, open(f"{out}/test/{nm}_transforms_pred.json", "w")); link_side(f"{ANC_ET}/test", f"{out}/test", nm)
    log(f"build_et {valid(out)} (npz 없음 {miss})")


def adapt_gd(a):   # = camera_generation/pipelines/r844/run.py adapt (gendop)
    sh(f"adapt_gd{SFX}", [PG, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", GD_PRED, "--ref_eval_dir", REF_V6, "--out_dir", EV["gd_anc"], "--prefix", "dynpose",
                    "--npz_kind", "latentcam", "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_scale_token", "--no_rescale", "--keep_static"], cwd=DS)


def build_gd(a):   # = tmp/r905/run.py gdwd_diff(write=True) 의 gendop 분기
    anc, out = EV["gd_anc"], EV["gd"]; os.makedirs(f"{out}/test", exist_ok=True)
    for f in sorted(glob.glob(f"{anc}/test/*_transforms_pred.json")):
        nm = os.path.basename(f)[:-len("_transforms_pred.json")]; v, k = nm[len("dynpose_"):].rsplit("_", 1)
        z = np.load(f"{GD_PRED}/latentcam__{v}__{k}.npz", allow_pickle=True); P = np.asarray(z["c2w"], dtype=np.float64)
        P[:, :3, 3] /= float(z["scale"]); P0 = (P @ GL)[0]
        A = mats(json.load(open(f))) @ GL; ref = mats(json.load(open(f"{anc}/test/{nm}_transforms_ref.json"))) @ GL
        D = np.linalg.inv(GL) @ P0; Rw = ref[0] @ D @ np.linalg.inv(ref[0]) @ A
        js = json.load(open(f))
        for fr, m in zip(js["frames"], Rw @ GL):
            fr["transform_matrix"] = m.tolist()
        json.dump(js, open(f"{out}/test/{nm}_transforms_pred.json", "w")); link_side(f"{anc}/test", f"{out}/test", nm)
    log(f"build_gd {valid(out)}")


def score(a):
    sh(f"score{SFX}", [PL, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", "r960", "--arms", ",".join(f"{k}@vlm={v}" for k, v in ARMS.items()), "--score_work", f"{L}/score{SFX}",
                 "--res", f"{L}/res{SFX}", "--stages", "split,clatr,traj,scene,table", "--ckpts", "v6vlm", "--sif", "0", "--mesh", "0", "--clatr_full", "0", "--gpu", a.gpu, "--scene_workers", "6"])


def boxsif(a):
    af = f"{L}/arms_box{SFX}.txt"; open(af, "w").write("".join(f"{k}={v}\n" for k, v in ARMS.items()))
    sh(f"boxsif{SFX}", [PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", f"{R}/tmp/r878/entries_oc.txt", "--out", f"{L}/boxsif{SFX}", "--workers", "16"], cwd=DS)


def tagclatr(a):
    sh(f"tagclatr{SFX}", [PL, "tagclatr.py", "--arms", ",".join(f"{k}={v}" for k, v in ARMS.items()), "--texts", "tag", "--gpu", a.gpu], cwd=f"{R}/tmp/r931")


def inview(a):   # [R993] SiF visible (점 개수·가림) = tmp/r992 chain 과 같은 인자 (ref = ndTSG v6full_vlm, entries tmp/r948/ent_inv_all.txt)
    ref = [l.split("=", 1)[1].strip() for l in open(f"{R}/tmp/r878/arms.txt") if l.startswith("ndTSG@vlm=")][-1]
    sh(f"inview{SFX}", [PV, "eval/subject_inview.py", *sum([["--arm", f"{k}={v}"] for k, v in ARMS.items()], []), "--ref_eval_dir", ref, "--entries", f"{R}/tmp/r948/ent_inv_all.txt",
                        "--out", f"{L}/inview{SFX}", "--gpu", a.gpu, "--workers", str(a.workers), "--threads", "4"], cwd=DS, env={"OMP_NUM_THREADS": "4"})


def table(a):
    import csv
    T = {r["arm"].split("@")[0]: r for r in csv.DictReader(open(f"{L}/res{SFX}/table.tsv"), delimiter="\t") if r["part"] == "v6"}
    B = json.load(open(f"{L}/boxsif{SFX}/summary.json"))["summary"]; rows = []
    for k in ARMS:
        t = T[k]; b = B[k].get("v6", B[k].get("all")); tg = list(json.load(open(f"{R}/tmp/r931/clatr/tag__{k}@tag.json")).values())[0]["clatr/clatr_score"]
        rows.append([k, t["v6vlm:fcd"], t["v6vlm:coverage"], t["v6vlm:clatr_score"], f"{tg:.4f}", t["v6vlm:cap_F"], f"{b['sif_rate_b80']:.4f}", f"{b['sif_frac_b80']:.4f}",
                     t["esdf:coll_any"], t["esdf:coll_static_any"], t["esdf:coll_dyn_any"], t["n_eval"]])
    with open(f"{L}/rows{SFX}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["arm", "FD", "Coverage", "CLaTr", "CLaTr_tag", "F1", "SiF_rate_b80", "SiF_fraction_b80", "esdf_any", "esdf_static", "esdf_dyn", "n"]); w.writerows(rows)
    for r in rows:
        log(" | ".join(r))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="0")
    ap.add_argument("--sfx", default=""); ap.add_argument("--txt", default=""); ap.add_argument("--gd_pred", default=""); ap.add_argument("--workers", type=int, default=3)   # [R993]
    a = ap.parse_args(); setup(a); assert a.gpu in "0123", "GPU 0·1·2·3·5 (4 는 사용자 11-10 새 작업 금지)"
    os.makedirs(f"{L}/logs", exist_ok=True)
    for st in a.stage.split(","):
        globals()[st](a)
    log(f"=== R960 {a.stage} DONE ===")
