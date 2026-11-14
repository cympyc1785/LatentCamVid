"""(R844 일회성) 이 코드가 답하는 질문: SOTA baseline (E.T. · GenDoP · WorldDirector 4D pts, R820 예측) 의 v6_full test 채점 — v6 / TRUMANS 따로.
레시피 = tmp/r654 (E.T. raw) · r527 · r583 (어댑터) · r794 (GT ref 형식) · r835 (v6 graph out_dynpose_v5nd · DynPose-100K-nd).
단계 (--stage, 순서대로, 각 단계 산출물이 있으면 건너뜀): ref · verify · adapt · clatr · traj · coll · sif · table
GPU = CUDA_VISIBLE_DEVICES 2 만 (main 지시). pred_collision_rate workers 2. SiF 는 scene chunk 단위로 재시작 가능."""
import argparse, csv, glob, json, os, subprocess, time
from collections import defaultdict
import numpy as np

R = "/data1/cympyc1785/LatentCamVid"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"; O = f"{R}/tmp/r844"
W = f"{R}/tmp/r820/out"; TXT = f"{W}/text_vlmfin"; RES = f"{R}/results/20261107_sota_v6full"
# [11-08] 텍스트 판 분기 — R844_VARIANT (예 rule · tagpl): 예측 = tmp/r820/out_<v>, 문장 = 그 판 text 폴더, 작업 = tmp/r844_<v>, 표 = RES/<v>. 안 주면 예전 VLM 판 그대로.
_V = os.environ.get("R844_VARIANT")
if _V:
    W = f"{R}/tmp/r820/out_{_V}"; TXT = [d for d in __import__("glob").glob(f"{W}/text_*") if os.path.isdir(d)][0]; O = f"{R}/tmp/r844_{_V}"; RES = f"{RES}/{_V}"
C = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; SA = f"{C}/seg_list_dynpose_test.txt"
PG, PL, PV = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("GenDoP", "latentcam", "vista4d"))
G = os.environ.get("R844_GPU", "2")   # [11-07] GPU 2 가 학습 2 개로 차서 CLaTr cublas 실패 → 다른 GPU 로
PARTS = {"v6": dict(graph=f"{DS}/out_dynpose_v5nd", eval_data="/data1/cympyc1785/data/DynPose-100K-nd"),
         "tru": dict(graph=f"{DS}/out_trumans", eval_data="/data1/cympyc1785/data/TRUMANS-Lite")}
# name: (pred dir, npz_kind, src_poses, resample, python, extra)
BASE = {"et": (f"{W}/pred_et", "director", 49, "index_pick", PL, []),
        "gendop": (f"{W}/pred_gendop", "latentcam", 30, "gendop_slerp", PG, ["--keep_static"]),
        "wd": (f"{W}/pred_wd", "worlddirector", 49, "index_pick", PL, ["--keep_static"])}
BASE = {k: v for k, v in BASE.items() if k in os.environ.get("R844_ARMS", "et,gendop,wd").split(",")}   # [11-08] 예 R844_ARMS=et (재학습 E.T. 만, VARIANT=etft)
CL = f"{LC}/main/evaluate/CLaTr/results"
CKPTS = {"v6mix": f"{CL}/clatr_dynpose_v6_full_mix/2026-11-06-17-00-02/trajectory-clip/6vatxl7s/checkpoints/last.ckpt",
         "v6vlm": f"{CL}/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt",
         "v5fall": f"{LC}/checkpoints/clatr_dynpose_v5f_all_v2_last.ckpt"}
GL = np.diag([1.0, -1.0, -1.0, 1.0])
log = lambda m: open(f"{O}/run.out", "a").write(time.strftime("[%m-%d %H:%M] ") + m + "\n")


def sh(tag, cmd, cwd=DS, env=None, check=True):
    log(f"start {tag}")
    e = {**os.environ, "CUDA_VISIBLE_DEVICES": G, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", **(env or {})}
    rc = subprocess.call(cmd, cwd=cwd, env=e, stdout=open(f"{O}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT); log(f"{tag} rc={rc}")
    if rc and check:
        raise SystemExit(f"{tag} 실패 — {O}/logs/{tag}.log")
    return rc


def part_of(v):
    return "tru" if v.startswith("tru_") else "v6"


def ref(a):
    """GT target_poses.npz → eval 폴더 형식 (eval_testset.py:629-675 와 같은 규약: c2w = inv(w2c) @ GL, intr = 첫 프레임, w/h = 2·c)."""
    by = defaultdict(list)
    for l in open(SA):
        if l.strip():
            _, v, k = l.strip().split("/"); by[v].append(k)
    n = defaultdict(int)
    for p in PARTS:
        os.makedirs(f"{O}/ref_{p}/test", exist_ok=True)
    names = defaultdict(list)
    for v, ks in sorted(by.items()):
        p = part_of(v); z = np.load(f"{C}/dynpose/{v}/da3/target_poses.npz", allow_pickle=True); keys = [str(x) for x in z["keys"]]
        for k in ks:
            i = keys.index(k); K = np.asarray(z["intrinsics"][i][0], dtype=np.float64)
            c2w = np.linalg.inv(np.asarray(z["extrinsics"][i], dtype=np.float64)) @ GL
            nm = f"dynpose_{v}_{k}"
            js = {"w": float(round(2 * K[0, 2])), "h": float(round(2 * K[1, 2])), "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                  "frames": [{"transform_matrix": m.tolist(), "monst3r_im_id": t + 1} for t, m in enumerate(c2w)]}
            json.dump(js, open(f"{O}/ref_{p}/test/{nm}_transforms_ref.json", "w"))
            cap = f"{TXT}/test/{nm}_caption.json"
            os.symlink(cap, f"{O}/ref_{p}/test/{nm}_caption.json") if not os.path.lexists(f"{O}/ref_{p}/test/{nm}_caption.json") else None
            names[p].append(nm); n[p] += 1
    for p in PARTS:
        open(f"{O}/ref_{p}/test_valid.txt", "w").write("\n".join(names[p]) + "\n")
    log(f"ref {dict(n)}")


def verify(a):
    """기존 eval 폴더 (eval_testset.py 산출) 의 _transforms_ref.json 과 수치 대조 (v6 부분)."""
    E = f"{LC}/eval_my/20261028_161218_dsv5fallv2_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp__last__seed42__r10mtest_v3f_oc/test"
    mine = sorted(glob.glob(f"{O}/ref_v6/test/*_transforms_ref.json")); dt, dr, dk, nn = [], [], [], 0
    for f in mine:
        g = f"{E}/{os.path.basename(f)}"
        if not os.path.isfile(g):
            continue
        A, B = json.load(open(f)), json.load(open(g)); nn += 1
        ma = np.array([x["transform_matrix"] for x in A["frames"]]); mb = np.array([x["transform_matrix"] for x in B["frames"]])
        dt.append(np.abs(ma[:, :3, 3] - mb[:, :3, 3]).max()); dr.append(np.abs(ma[:, :3, :3] - mb[:, :3, :3]).max())
        dk.append(max(abs(A[k] - B[k]) for k in ("w", "h", "fl_x", "fl_y", "cx", "cy")))
    r = dict(n_mine=len(mine), n_common=nn, trans_absmax_max=float(np.max(dt)), trans_absmax_median=float(np.median(dt)),
             rot_absmax_max=float(np.max(dr)), rot_absmax_median=float(np.median(dr)), intr_absmax_max=float(np.max(dk)))
    json.dump(r, open(f"{O}/verify.json", "w"), indent=1); log(f"verify {r}")


def adapt(a):
    for b, (pred, kind, src, rs, py, extra) in BASE.items():
        for p in PARTS:
            d = f"{O}/eval/{b}_{p}"
            if os.path.isfile(f"{d}/.done"):
                continue
            sh(f"adapt_{b}_{p}", [py, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", pred, "--ref_eval_dir", f"{O}/ref_{p}", "--out_dir", d, "--prefix", "dynpose",
                                  "--npz_kind", kind, "--src_poses", str(src), "--n_poses", "49", "--resample", rs, "--caption_from", "ref", "--no_scale_token", "--no_rescale", *extra])
            open(f"{d}/.done", "w").close()


def clatr(a):
    for ck in a.ckpts.split(","):
        for b in BASE:
            for p in PARTS:
                oj = f"{O}/clatr/{ck}__{b}_{p}.json"
                if os.path.isfile(oj):
                    continue
                os.makedirs(f"{O}/clatr", exist_ok=True)
                sh(f"clatr_{ck}_{b}_{p}", [PL, "scripts/eval/clatr_score_dir.py", f"{b}_{p}={O}/eval/{b}_{p}", "--ckpt", CKPTS[ck], "--standardization", "dynpose49_d200",
                                           "--force", "--out_json", oj], cwd=LC, env={"PYTHONPATH": ".:main"})


def full(a):
    """[11-07] 사용자 "v6_full metric 으로" — v6 + TRUMANS 를 합친 eval 폴더 (test/*.json 심볼릭 링크) 를 만들어 CLaTr 를 v6_full 7,392 전체로 한 번 더."""
    for b in BASE:
        d = f"{O}/eval/{b}_full/test"
        if not os.path.isdir(d):
            os.makedirs(d)
            for p in PARTS:
                for f in glob.glob(f"{O}/eval/{b}_{p}/test/*"):
                    os.symlink(os.path.realpath(f), f"{d}/{os.path.basename(f)}")
        for ck in a.ckpts.split(","):
            oj = f"{O}/clatr/{ck}__{b}_full.json"
            if not os.path.isfile(oj):
                sh(f"clatr_{ck}_{b}_full", [PL, "scripts/eval/clatr_score_dir.py", f"{b}_full={O}/eval/{b}_full", "--ckpt", CKPTS[ck], "--standardization", "dynpose49_d200",
                                            "--force", "--out_json", oj], cwd=LC, env={"PYTHONPATH": ".:main"})


def traj(a):
    for p, cfg in PARTS.items():
        out = f"{O}/traj_{p}"
        if os.path.isfile(f"{out}/summary.json"):
            continue
        sh(f"traj_{p}", [PL, "scripts/eval/traj_time_metrics.py", *sum([["--arm", f"{b}={O}/eval/{b}_{p}"] for b in BASE], []), "--corpus_root", C,
                         "--graph_root", cfg["graph"], "--out", out], cwd=LC)


def coll(a):
    """scene chunk (a.coll_chunk scene) 단위 --entries 로 쪼개 돌린다 (백그라운드 2 h 제한 · 재시작). 집계는 table 이 per_entry.csv 로."""
    for m in ("shell", "esdf"):
        for p, cfg in PARTS.items():
            names = open(f"{O}/ref_{p}/test_valid.txt").read().split(); by = defaultdict(list)
            for n in names:
                by[n[len("dynpose_"):].rsplit("_", 1)[0]].append(n)
            sc = sorted(by)
            for i in range(0, len(sc), a.coll_chunk):
                out = f"{O}/coll_{m}_{p}/c{i // a.coll_chunk:02d}"
                if os.path.isfile(f"{out}/summary.json"):
                    continue
                os.makedirs(out, exist_ok=True)
                open(f"{out}/entries.txt", "w").write("\n".join(n for v in sc[i:i + a.coll_chunk] for n in by[v]) + "\n")
                sh(f"coll_{m}_{p}_c{i // a.coll_chunk:02d}", [PV, "eval/pred_collision_rate.py", *sum([["--arm", f"{b}={O}/eval/{b}_{p}"] for b in BASE], []), "--out", out,
                                     "--method", m, "--entries", f"{out}/entries.txt", "--workers", "2", "--graph_root", cfg["graph"], "--eval_data", cfg["eval_data"],
                                     *(["--esdf_cache", cfg["graph"]] if m == "esdf" else [])])


def gpu_free():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits", "-i", G], capture_output=True, text=True).stdout.split(",")
    return (int(q[1]) - int(q[0])) / 1024


def sif(a):
    """scene chunk (a.chunk 개) 단위. 3 baseline 을 한 호출에 (점군 한 번 로드). GPU 2 여유 < 25 GB 면 --device cpu."""
    for p, cfg in PARTS.items():
        scenes = sorted({l.strip().split("/")[1] for l in open(SA) if l.strip() and part_of(l.strip().split("/")[1]) == p})
        os.makedirs(f"{O}/sif_{p}", exist_ok=True)
        for i in range(0, len(scenes), a.chunk):
            c = f"{O}/sif_{p}/chunk_{i // a.chunk:03d}"
            if os.path.isfile(f"{c}.json"):
                continue
            open(f"{c}.scenes", "w").write("\n".join(scenes[i:i + a.chunk]) + "\n")
            dev = a.sif_device
            if dev == "auto":   # CPU 는 1 scene (3 arm) 30 분 넘게 걸려 (11-07 probe, 하네스 시간 제한에 끊김) 실용 불가 → GPU 여유 없으면 멈춤
                fr = gpu_free()
                if fr < 25:
                    log(f"sif 중단: GPU {G} 여유 {fr:.1f} GB < 25 GB (chunk {c})"); return
                dev = "cuda"
            sh(f"sif_{p}_{i // a.chunk:03d}", [PV, "-u", "eval/eval_subject_in_frame.py", "--ref_eval_dir", f"{O}/ref_{p}",
                                                *sum([["--eval_dir", f"{b}={O}/eval/{b}_{p}"] for b in BASE], []), "--no_include_gt", "--subject_occlusion",
                                                "--allow_empty_dynamic_mask", "--skip_scene_errors", "--name_prefix", "dynpose", "--prompts_name", "prompts_vlmfin.json",
                                                "--cloud_source", "npz", "--height", "360", "--width", "640", "--cloud_root", cfg["graph"], "--corpus_root", C,
                                                "--eval_data", cfg["eval_data"], "--scenes", f"{c}.scenes", "--device", dev, "--out", f"{c}.json"],
               env={"OMP_NUM_THREADS": "8"})


def table(a):
    os.makedirs(RES, exist_ok=True); rows = []
    for p in PARTS:
        for b in [*BASE, "GT"]:
            r = {"part": p, "baseline": b, "n_ref": len(open(f"{O}/ref_{p}/test_valid.txt").read().split()),
                 "n_eval": len(glob.glob(f"{O}/eval/{b}_{p}/test/*_transforms_pred.json"))}
            for ck in CKPTS:
                f = f"{O}/clatr/{ck}__{b}_{p}.json"
                if os.path.isfile(f):
                    m = list(json.load(open(f)).values())[0]
                    for k in ("clatr/fcd", "clatr/coverage", "clatr/precision", "clatr/recall", "clatr/density", "clatr/clatr_score", "captions/precision", "captions/recall", "captions/fscore"):
                        r[f"{ck}:{k.split('/')[-1] if k.startswith('clatr') else 'cap_' + k.split('/')[-1][:1].upper()}"] = m.get(k)
            f = f"{O}/traj_{p}/summary.json"
            if os.path.isfile(f):
                s = json.load(open(f)).get(b, {})
                for k in ("n", "ADE", "FDE", "rot_mean", "rpe1", "in_box", "in_box_gt"):
                    r[f"traj:{k}"] = s.get(k)
            for m in ("shell", "esdf"):
                R = [x for f in sorted(glob.glob(f"{O}/coll_{m}_{p}/c*/per_entry.csv")) for x in csv.DictReader(open(f)) if x["arm"] == b]
                if R:
                    ok = [x for x in R if not x.get("error")]
                    r[f"{m}:n"] = len(ok); r[f"{m}:n_error"] = len(R) - len(ok)
                    r[f"{m}:coll_any"] = float(np.mean([float(x["coll_any"]) for x in ok])); r[f"{m}:coll_frac"] = float(np.mean([float(x["coll_frac"]) for x in ok]))
            sr = []
            for f in sorted(glob.glob(f"{O}/sif_{p}/chunk_*.json")):
                sr += [x for x in json.load(open(f))["rows"] if x["arm"] == b]
            if sr:
                r["sif:n"] = len(sr); r["sif:in_frame_mean"] = float(np.mean([x["subject_in_frame"] for x in sr]))
                r["sif:rate"] = float(np.mean([float(x["subject_in_frame"] >= 1.0) for x in sr]))
                v = [x["subject_visible_mean"] for x in sr if "subject_visible_mean" in x]
                r["sif:vis_mean"] = float(np.mean(v)) if v else None
                r["sif:hole_mean"] = float(np.mean([x["hole_fraction"] for x in sr]))
            rows.append(r)
    for b in [*BASE, "GT"]:   # [11-07] full = v6 + TRUMANS: CLaTr 는 합친 폴더 결과, traj·충돌은 세그 수 가중 평균 (per-entry 평균이라 합쳐도 같은 정의)
        parts = [r for r in rows if r["baseline"] == b and r["part"] in PARTS]
        r = {"part": "full", "baseline": b, "n_ref": sum(x["n_ref"] for x in parts), "n_eval": sum(x["n_eval"] for x in parts)}
        for ck in CKPTS:
            f = f"{O}/clatr/{ck}__{b}_full.json"
            if os.path.isfile(f):
                m = list(json.load(open(f)).values())[0]
                for k in ("clatr/fcd", "clatr/coverage", "clatr/precision", "clatr/recall", "clatr/density", "clatr/clatr_score", "captions/precision", "captions/recall", "captions/fscore"):
                    r[f"{ck}:{k.split('/')[-1] if k.startswith('clatr') else 'cap_' + k.split('/')[-1][:1].upper()}"] = m.get(k)
        for pre, nk in (("traj", "traj:n"), ("shell", "shell:n"), ("esdf", "esdf:n")):
            ws = [x for x in parts if x.get(nk)]
            if ws:
                N = sum(x[nk] for x in ws); r[nk] = N
                for k in {k for x in ws for k in x if k.startswith(pre + ":") and k != nk and isinstance(x.get(k), float)}:
                    r[k] = float(sum(x[k] * x[nk] for x in ws if x.get(k) is not None) / N)
        rows.append(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{RES}/sota_v6full.tsv", "w") as fh:
        w = csv.DictWriter(fh, keys, delimiter="\t"); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    log(f"table → {RES}/sota_v6full.tsv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--ckpts", default="v6mix,v5fall")
    ap.add_argument("--chunk", type=int, default=64); ap.add_argument("--coll_chunk", type=int, default=128); ap.add_argument("--sif_device", default="auto")
    a = ap.parse_args(); os.makedirs(f"{O}/logs", exist_ok=True)
    for st in a.stage.split(","):
        log(f"== {st}"); globals()[st](a)
    log(f"=== R844 {a.stage} DONE ===")
