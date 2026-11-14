"""(R970) 이 코드가 답하는 질문: TRUMANS test **전체** (truall 11,331 세그) 에서 SOTA 표 (Ours T+S+G · E.T. CineSync A · A+OBB · E.T. release cam0) 는?
사용자 11-11 "SOTA 모델들로 TRUMANS subset 이 아니라 다 돌리고 싶은데". matched (R965) 와 같은 규약, 세그 목록만 전체.
- ours   : r878 infer --seg_list truall (nd_TSG last.pth · VLM · seed 42) — 이 eval 폴더가 E.T. 계열의 ref·caption 출처
- data   : R965 build_tmA/build_tmAbox 와 같은 식으로 truall 이름 전체의 A 판 (free char 0) · A+OBB 12ch E.T. 데이터
- etA / etAbox : prepare_et_d200 infer,evaldir (std v6onlyvlm_A / _Abox, raw)
- etrel  : run_director_batch --et_frame cam0 raw (r911 infer 와 같은 인자, text = ours eval 캡션) → r911 build_from_npz 식
- score  : r878 score (mesh 1) · box SiF · mesh SiF (truall oc 엔트리)
단계 (--stage 쉼표): ours · data · etA · etAbox · etrel · score"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/r970"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
DL = "/data1/cympyc1785/data/DynPose-LBM"; C6 = f"{DL}/latentcam_dynpose_v6_full"; SPLIT = f"{C6}/seg_list_dynpose_test_truall.txt"
PV, PG = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("vista4d", "GenDoP"))
RUN = "20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
EV_OURS = f"{LC}/eval_my/{RUN}__last__seed42__truall_vlm"
SRC = f"{DL}/et_dynpose_v6only_vlm_trumatched"; DA, DAB = f"{DL}/et_dynpose_v6only_vlm_truall_A_r970", f"{DL}/et_dynpose_v6only_vlm_truall_Abox_r970"
DIR = f"{R}/camera_generation/models/DIRECTOR/results"
CK_A = glob.glob(f"{DIR}/et_v6only_staticA_scratch_e300_r938/*/checkpoints_r938/ep279-step119560-val0.01293.ckpt")[0]
CK_AB = glob.glob(f"{DIR}/et_v6only_staticA_obb12_scratch_e300_r944/*/checkpoints_r938/ep279-step119560-val0.01124.ckpt")[0]
W = np.diag([1.0, -1.0, -1.0])
log = lambda m: (print(time.strftime("[%m-%d %H:%M] ") + m, flush=True), open(f"{L}/run.out", "a").write(time.strftime("[%m-%d %H:%M] ") + m + "\n"))


def sh(tag, cmd, cwd=R, env=None):
    t0 = time.time(); log(f"start {tag}")
    rc = subprocess.call(cmd, cwd=cwd, env={**os.environ, **(env or {})}, stdout=open(f"{L}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc:
        raise SystemExit(f"{tag} 실패 → {L}/logs/{tag}.log")


def ours(a):
    sh("ours", [PV, "-u", "camera_generation/pipelines/r878/run.py", "infer", "--arm", "ndTSG_truall", "--run", RUN, "--ckpt", "last.pth", "--seed", "42", "--texts", "vlm", "--seg_list", SPLIT,
                "--eval_root", f"{LC}/eval_my/{RUN}__last__seed42__truall_{{t}}", "--registry", f"{L}/arms.txt", "--post", "", "--work", f"{L}/infer", "--gpu", a.gpu])


def data(a):
    names = [f"{v}__{k}" for _, v, k in (l.strip().split("/") for l in open(SPLIT) if l.strip())]
    cam = {}
    for O in (DA, DAB):
        os.makedirs(f"{O}/char", exist_ok=True)
        for sub in os.listdir(SRC):
            if sub not in ("char", "char_raw", "mixed_train_split.txt", "mixed_test_split.txt") and not os.path.lexists(f"{O}/{sub}"):
                os.symlink(os.path.realpath(f"{SRC}/{sub}"), f"{O}/{sub}")
        if not os.path.lexists(f"{O}/char_raw"):
            os.symlink("char", f"{O}/char_raw")
        for t in ("mixed_test_split.txt", "mixed_train_split.txt"):
            open(f"{O}/{t}", "w").write("\n".join(names) + "\n")
    boxes = {}; nf = nb = 0
    for n in names:
        v, k = n.split("__")
        if v not in cam:
            p = f"{C6}/dynpose/{v}/da3/prompts_cam_vlmfin.json"; cam[v] = json.load(open(p)) if os.path.isfile(p) else {}
        c = np.load(f"{SRC}/char/{n}.npy").astype(np.float32); free = cam[v].get(k, {}).get("grp") == "free"
        if free:
            c = np.zeros_like(c); nf += 1
        np.save(f"{DA}/char/{n}.npy", c)
        box = np.zeros((len(c), 9), np.float32)
        if not free:
            if v not in boxes:
                p = f"{C6}/dynpose/{v}/da3/subject_box_oc.npz"; boxes[v] = np.load(p, allow_pickle=True) if os.path.isfile(p) else None
            b = boxes[v]
            if b is not None:
                ks = [str(x) for x in b["keys"]]
                if k in ks and bool(b["valid"][ks.index(k)]):
                    box = (b["axes_world"][ks.index(k)].astype(np.float64)[:len(c)] @ W.T).reshape(len(c), 9).astype(np.float32); nb += 1
        np.save(f"{DAB}/char/{n}.npy", np.concatenate([c, np.cumsum(box, 0)], 1))
    log(f"data {len(names)} 세그 · free→0 {nf} · box {nb}")


def _et(tag, ck, data_dir, std, extra):
    ev = f"{L}/eval/{tag}"; os.makedirs(os.path.dirname(ev), exist_ok=True)
    sh(tag, [PG, "-u", "exec/prepare_et_d200.py", "--stage", "infer,evaldir", "--ckpt", ck, "--corpus", C6, "--out", data_dir, "--std_name", std,
             "--eval_out", ev, "--ref_eval_dir", EV_OURS, "--seed", "42", *extra], cwd=DS, env={"CUDA_VISIBLE_DEVICES": a_gpu, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})


def etA(a): _et("etA", CK_A, DA, "v6onlyvlm_A", [])
def etAbox(a): _et("etAbox", CK_AB, DAB, "v6onlyvlm_Abox", ["--et_overrides", "dataset.char.num_feats=12"])


def etrel(a):   # = tmp/r911/run.py infer (raw) + build_from_npz.  [R990] --sfx _tag --text_dir <tag 문장 폴더> = 조건 문장만 바꾼 새 이름 (pred_etrel_tag · eval/etrel_tag_raw), 채점 caption 은 EV_OURS 그대로
    sh(f"etrel{a.sfx}_infer", [PG, "-u", "exec/run_director_batch.py", "--split", SPLIT, "--cloud_root", "out_trumans", "--text_dir", a.text_dir or EV_OURS, "--corpus", C6, "--prefix", "dynpose",
                       "--track_file", "target_track.npz", "--seed", str(getattr(a, "seed", 42)), "--et_frame", "cam0", "--scale_mode", "raw", "--out", f"{L}/pred_etrel{a.sfx}"], cwd=DS, env={"CUDA_VISIBLE_DEVICES": a.gpu})   # [ms5x] a.seed 없으면 42
    out = f"{L}/eval/etrel{a.sfx}_raw"; os.makedirs(f"{out}/test", exist_ok=True); n = 0
    for f in sorted(glob.glob(f"{EV_OURS}/test/*_transforms_ref.json")):
        nm = os.path.basename(f)[:-len("_transforms_ref.json")]; v, k = nm[len("dynpose_"):].rsplit("_", 1); z = f"{L}/pred_etrel{a.sfx}/director__{v}__{k}.npz"
        if not os.path.isfile(z):
            continue
        P = np.asarray(np.load(z, allow_pickle=True)["c2w"], dtype=np.float64); js = json.load(open(f))
        for fr, m in zip(js["frames"], P):
            fr["transform_matrix"] = m.tolist()
        json.dump(js, open(f"{out}/test/{nm}_transforms_pred.json", "w"))
        for suf in ("_transforms_ref.json", "_caption.json"):
            q = f"{out}/test/{nm}{suf}"
            if not os.path.lexists(q) and os.path.exists(f"{EV_OURS}/test/{nm}{suf}"):
                os.symlink(os.path.realpath(f"{EV_OURS}/test/{nm}{suf}"), q)
        n += 1
    open(f"{out}/test_valid.txt", "w").write("\n".join(sorted(os.path.basename(x)[:-21] for x in glob.glob(f"{out}/test/*_transforms_pred.json"))) + "\n"); log(f"etrel{a.sfx} build {n}")


GL4 = np.diag([1.0, -1.0, -1.0, 1.0]); GD_PRED_VLM = f"{R}/tmp/r972/out/pred_gendop"


def gdrel(a):   # [11-11 16:4x] GenDoP release TRUMANS 전체 (r972 VLM 문장) → anc (r844 adapt) → raw (r960 build_gd 와 같은 식)
    anc, out = f"{L}/eval/gdrel{a.sfx}_anc", f"{L}/eval/gdrel{a.sfx}_raw"; GD_PRED = a.gd_pred or GD_PRED_VLM   # [R990] --sfx _tag --gd_pred <tag 문장 pred>
    sh(f"gdrel{a.sfx}_adapt", [PG, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", GD_PRED, "--ref_eval_dir", EV_OURS, "--out_dir", anc, "--prefix", "dynpose", "--npz_kind", "latentcam",
                       "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_scale_token", "--no_rescale", "--keep_static"], cwd=DS)
    os.makedirs(f"{out}/test", exist_ok=True); n = 0
    mats = lambda js: np.array([f["transform_matrix"] for f in js["frames"]], dtype=np.float64)
    for f in sorted(glob.glob(f"{anc}/test/*_transforms_pred.json")):
        nm = os.path.basename(f)[:-len("_transforms_pred.json")]; v, k = nm[len("dynpose_"):].rsplit("_", 1)
        z = np.load(f"{GD_PRED}/latentcam__{v}__{k}.npz", allow_pickle=True); P = np.asarray(z["c2w"], dtype=np.float64)
        P[:, :3, 3] /= float(z["scale"]); P0 = (P @ GL4)[0]
        A = mats(json.load(open(f))) @ GL4; ref = mats(json.load(open(f"{anc}/test/{nm}_transforms_ref.json"))) @ GL4
        Rw = ref[0] @ (np.linalg.inv(GL4) @ P0) @ np.linalg.inv(ref[0]) @ A
        js = json.load(open(f))
        for fr, m in zip(js["frames"], Rw @ GL4):
            fr["transform_matrix"] = m.tolist()
        json.dump(js, open(f"{out}/test/{nm}_transforms_pred.json", "w"))
        for suf in ("_transforms_ref.json", "_caption.json"):
            q = f"{out}/test/{nm}{suf}"
            if not os.path.lexists(q) and os.path.exists(f"{anc}/test/{nm}{suf}"):
                os.symlink(os.path.realpath(f"{anc}/test/{nm}{suf}"), q)
        n += 1
    log(f"gdrel{a.sfx} build {n}")


def gdcs(a):   # [11-11 17:3x] GenDoP CineSync ep50 TRUMANS 전체 (R978/R979 pred) → r974 (v6 test) 와 같은 adapt 만 (ref 첫 카메라, keep_static)
    sh("gdcs_adapt", [PG, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", f"{R}/tmp/r978/pred_gdcs50", "--ref_eval_dir", EV_OURS, "--out_dir", f"{L}/eval/gdcs_ev", "--prefix", "dynpose",
                      "--npz_kind", "latentcam", "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_scale_token", "--no_rescale", "--keep_static"], cwd=DS)


def gdv(a):   # [R985] GenDoP 영상 CineSync ep50 TRUMANS 전체 (tmp/r985/pred_gdv50) → gdcs 와 같은 adapt
    sh("gdv_adapt", [PG, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", f"{R}/tmp/r985/pred_gdv50", "--ref_eval_dir", EV_OURS, "--out_dir", f"{L}/eval/gdv_ev", "--prefix", "dynpose",
                     "--npz_kind", "latentcam", "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_scale_token", "--no_rescale", "--keep_static"], cwd=DS)


def score(a):
    arms = {"ours_truall": EV_OURS, "etA_truall": f"{L}/eval/etA_raw", "etAbox_truall": f"{L}/eval/etAbox_raw", "etrel_truall": f"{L}/eval/etrel_raw",
            "gdrel_truall": f"{L}/eval/gdrel_raw", "gdcs_truall": f"{L}/eval/gdcs_ev", "gdv_truall": f"{L}/eval/gdv_ev",
            "etrel_tag_truall": f"{L}/eval/etrel_tag_raw", "gdrel_tag_truall": f"{L}/eval/gdrel_tag_raw",   # [R990] tag 문장 조건 release 두 arm
            "etrel_tagllm_truall": f"{L}/eval/etrel_tagllm_raw", "gdrel_tagllm_truall": f"{L}/eval/gdrel_tagllm_raw"}   # [R993] native LLM-only tag 문장 (tagtext_tru) release 두 arm
    if a.arms:   # [11-11] 일부 arm 만 (예 gdrel_truall) — 결과 폴더는 --score_tag 로 분리
        arms = {k: v for k, v in arms.items() if k in a.arms.split(",")}
    arms = {k: v for k, v in arms.items() if os.path.isfile(f"{v}/test_valid.txt") or glob.glob(f"{v}/test/*_transforms_pred.json")}
    for k, v in arms.items():
        if not os.path.isfile(f"{v}/test_valid.txt"):
            open(f"{v}/test_valid.txt", "w").write("\n".join(sorted(os.path.basename(x)[:-21] for x in glob.glob(f"{v}/test/*_transforms_pred.json"))) + "\n")
    sh(f"score{a.score_tag}", [PV, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", "r970", "--arms", ",".join(f"{k}@vlm={v}" for k, v in arms.items()), "--score_work", f"{L}/score{a.score_tag}", "--res", f"{L}/res{a.score_tag}",
                 "--stages", "split,clatr,traj,scene,table", "--ckpts", "v6vlm", "--sif", "0", "--mesh", "1", "--gpu", a.gpu, "--scene_workers", "8", "--seg_list", SPLIT])
    ents = f"{L}/entries_oc_truall.txt"; ST = a.score_tag
    if not os.path.isfile(ents):
        out = []
        for _, v, k in (l.strip().split("/") for l in open(SPLIT) if l.strip()):
            p = f"{C6}/dynpose/{v}/da3/prompts_cam_vlmfin.json"
            if os.path.isfile(p) and json.load(open(p)).get(k, {}).get("grp") == "oc":
                out.append(f"dynpose_{v}_{k}")
        open(ents, "w").write("\n".join(out) + "\n")
    af = f"{L}/arms_box{ST}.txt"; open(af, "w").write("".join(f"{k}={v}\n" for k, v in arms.items()))
    sh(f"boxsif{ST}", [PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", ents, "--out", f"{L}/boxsif{ST}", "--workers", "16"], cwd=DS)
    sh(f"meshsif{ST}", [PV, "-u", "eval/scene_score.py", *sum([["--arm", f"{k}@vlm={v}"] for k, v in arms.items()], []), "--out", f"{L}/meshsif{ST}", "--mesh_meta_recon", "1",
                   "--graph_root", f"{DS}/out_trumans", "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite", "--corpus", C6, "--prompts_name", "prompts_vlmfin.json",
                   "--ref_eval_dir", EV_OURS, "--coll", "", "--sif", "mesh", "--entries", ents, "--workers", "8"], cwd=DS, env={"CUDA_VISIBLE_DEVICES": a.gpu, "OMP_NUM_THREADS": "8"})



def inview(a):   # [R993] SiF visible (점 개수·가림, memory cloud) = R986 invt00/01 과 같은 인자 · --arms 의 arm 만 (entries = 두 절반 합 entries_oc_truall)
    arms = {"etrel_tagllm_truall": ("ET_release_tagllm", f"{L}/eval/etrel_tagllm_raw"), "gdrel_tagllm_truall": ("GenDoP_release_tagllm", f"{L}/eval/gdrel_tagllm_raw")}
    arms = {k: v for k, v in arms.items() if not a.arms or k in a.arms.split(",")}
    sh(f"inview{a.score_tag}", [PV, "eval/subject_inview.py", *sum([["--arm", f"{n}={d}"] for n, d in arms.values()], []), "--tru", "1", "--cloud_source", "memory",
                                "--graph_root", f"{DS}/out_trumans", "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite", "--ref_eval_dir", EV_OURS, "--entries", f"{L}/entries_oc_truall.txt",
                                "--out", f"{L}/inview_tru{a.score_tag}", "--gpu", a.gpu, "--workers", str(a.workers), "--threads", "4"], cwd=DS, env={"OMP_NUM_THREADS": "4"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="3"); ap.add_argument("--arms", default=""); ap.add_argument("--score_tag", default="")
    ap.add_argument("--sfx", default=""); ap.add_argument("--text_dir", default=""); ap.add_argument("--gd_pred", default=""); ap.add_argument("--workers", type=int, default=2)   # [R990] 기본 = 예전 그대로 · [R993] inview workers
    a = ap.parse_args(); assert a.gpu in "0123457", "GPU 0·1·2·3·5 (4 는 새 작업 금지)"; a_gpu = a.gpu
    os.makedirs(f"{L}/logs", exist_ok=True)
    for st in a.stage.split(","):
        globals()[st](a)
    log(f"=== R970 {a.stage} DONE ===")
