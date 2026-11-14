"""(R820) 이 코드가 답하는 질문: SOTA baseline (E.T. · GenDoP · WorldDirector 4D pts) release ckpt 를 v6_full test (7,392 = v6 6,027 + TRUMANS 1,365) 에 VLM 문장 (prompts_vlmfin) 으로 돌리면 어떤가.
사용자 11-06 "sota 모델들도 … E.T., gendop, worlddirector(4d pts) release ckpt 로 VLM text 로 먼저". 명령 = tmp/agent/reader-r820-baselines.md (R527·R583·R654 레시피), raw · seed 42 · Director3D 제외.
단계 (--stage, 순서대로): text · et · gendop_in · gendop · wd_pts · wd   (v6 / TRUMANS 는 cloud_root·eval_data 가 달라 두 번 호출, 같은 --out)
사용: python run.py --stage text,et,gendop_in,gendop,wd_pts,wd --gpu <g>"""
import argparse, os, subprocess, time
R = "/data1/cympyc1785/LatentCamVid"; DS = f"{R}/camera_generation/dataset"; W = f"{R}/tmp/r820/out"
C = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; SA = f"{C}/seg_list_dynpose_test.txt"
S6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_r10m/seg_list_dynpose_test_x1.txt"
ST = "/data1/cympyc1785/data/TRUMANS-Lite/latentcam_trumans_g20/seg_list_dynpose_s91_noroll_test.txt"
PG = "/data1/cympyc1785/miniconda3/envs/GenDoP/bin/python"; PW = "/data1/cympyc1785/venvs/wdconcerto/bin/python"; PV = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"
# [11-07] 텍스트 판 분기 — R820_PROMPTS (기본 prompts_vlmfin.json = 예전 그대로) · R820_W (기본 out). 텍스트와 무관한 gendop 입력·WD 점은 기본 out 것을 링크해 재사용.
PROMPTS = os.environ.get("R820_PROMPTS", "prompts_vlmfin.json"); W = os.environ.get("R820_W", W)
TXT = f"{W}/text_{PROMPTS[len('prompts_'):-len('.json')]}"
if W != f"{R}/tmp/r820/out":
    os.makedirs(W, exist_ok=True)
    for d in ("gendop", "wd_pts"):
        if not os.path.lexists(f"{W}/{d}"):
            os.symlink(f"{R}/tmp/r820/out/{d}", f"{W}/{d}")
# [R900] env 분기 (미지정이면 예전 그대로): R820_SA = 텍스트 split · R820_S6/R820_ST = v6/TRUMANS split · R820_WD_CKPT = WD ckpt ·
# R820_WDPTS = WD 점 폴더 (새 폴더에 기존 r820 점을 파일 단위 symlink 해 재사용하고 새 씬만 실제로 굽는다 — 기존 폴더에 쓰지 않으려고)
SA = os.environ.get("R820_SA", SA); S6 = os.environ.get("R820_S6", S6); ST = os.environ.get("R820_ST", ST)
WD_CKPT = os.environ.get("R820_WD_CKPT"); WDPTS = os.environ.get("R820_WDPTS", f"{W}/wd_pts")
if os.environ.get("R820_WDPTS") and not os.path.isdir(WDPTS):
    os.makedirs(WDPTS)
    for f in os.listdir(f"{R}/tmp/r820/out/wd_pts"):
        os.symlink(f"{R}/tmp/r820/out/wd_pts/{f}", f"{WDPTS}/{f}")
PARTS = [("v6", S6, "out_dynpose_v5", "/data1/cympyc1785/data/DynPose-100K/eval_data"), ("tru", ST, "out_trumans", "/data1/cympyc1785/data/TRUMANS-Lite/eval_data")]
log = lambda m: print(time.strftime("[%m-%d %H:%M] ") + m, flush=True)


def sh(tag, cmd, gpu, env=None):
    os.makedirs(f"{W}/logs", exist_ok=True); t0 = time.time()
    rc = subprocess.call(cmd, cwd=DS, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, **(env or {})}, stdout=open(f"{W}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc:
        raise SystemExit(f"{tag} 실패 — {W}/logs/{tag}.log")


def text(g):
    sh("text", [PV, "fit/caption/corpus_captions_to_eval_dir.py", "--corpus", C, "--split", SA, "--prefix", "dynpose", "--prompts_name", PROMPTS, "--out", TXT], g)
    names = ["dynpose_" + l.strip().split("/")[1] + "_" + l.strip().split("/")[2] for l in open(SA) if l.strip()]
    names = [n for n in names if os.path.isfile(f"{TXT}/test/{n}_caption.json") or not os.path.isdir(f"{TXT}/test")]   # [11-07] 문장이 없는 세그 (tagpl 2 개) 는 뺀다
    open(f"{TXT}/test_valid.txt", "w").write("\n".join(names) + "\n")   # WD 가 읽는다 (미러 스크립트는 안 씀)
    log(f"text {len(names)} → {TXT}")


def et(g):
    for p, sl, cr, _ in PARTS:
        sh(f"et_{p}", [PG, "exec/run_director_batch.py", "--split", sl, "--corpus", C, "--cloud_root", cr, "--prefix", "dynpose", "--text_dir", TXT,
                       "--track_file", "target_track.npz", "--scale_mode", "raw", "--seed", "42", "--out", f"{W}/pred_et"], g)


def gendop_in(g):
    for p, sl, _, ed in PARTS:
        sh(f"gendop_in_{p}", [PG, "eval/dynpose_gendop_inputs.py", "--split", sl, "--corpus", C, "--eval_data", ed, "--out", f"{W}/gendop"], g)


def gendop(g, seed=None):   # [ms5] seed 옵션 (None = 예전 그대로, gendop_release_infer 기본 0)
    sh("gendop", [PG, "eval/gendop_release_infer.py", "--resume", "/data1/cympyc1785/pipeline/GenDoP/checkpoints/text_rgbd.safetensors", "--cond_mode", "depth+image+text",
                  "--text_key", "Concise Interaction", "--root", f"{W}/gendop/text_motion", "--split", SA, "--text_from_eval_dir", TXT, "--eval_dir_prefix", "dynpose",
                  "--gen_root", f"{W}/gendop/rgbd", "--monst3r_sub", "rgbd", "--rgbd_fit", "letterbox", "--depth_norm", "median", "--batch_size", "16",
                  "--batch_eos_fallback", "--out", f"{W}/pred_gendop"] + (["--seed", str(seed)] if seed is not None else []), g)


def wd_pts(g):
    for p, _, _, ed in PARTS:
        sh(f"wd_pts_{p}", [PV, "exec/run_worlddirector_batch.py", "--stage", "points", "--points", "ours_all", "--ref", TXT, "--prefix", "dynpose",
                           "--recon", f"{ed}/recon_and_seg", "--pts_dir", WDPTS, "--out", f"{W}/pred_wd"], g)


def wd(g):
    sh("wd", [PW, "exec/run_worlddirector_batch.py", "--stage", "infer", "--points", "ours_all", "--ref", TXT, "--prefix", "dynpose", "--pts_dir", WDPTS,
              "--out", f"{W}/pred_wd"] + (["--ckpt", WD_CKPT] if WD_CKPT else []), g, env={"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="3")
    a = ap.parse_args()
    for st in a.stage.split(","):
        log(f"=== {st} ==="); globals()[st](a.gpu)
    log("=== R820 DONE ===")
