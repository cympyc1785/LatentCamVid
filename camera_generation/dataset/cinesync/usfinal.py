"""이 코드가 답하는 질문: GT 가 없는 keeper (새 preset · 새 subject) 에 GenDoP release (tag 문장) 열을 붙여 user study 4 종 (Ours · E.T. 4D SBB ss · GenDoP 영상 ss raw depth · GenDoP release tag) 으로 depth warp 하면 어떻게 보이나?

[11-14 사용자] "비교대상은 ours, E.T.(4D SBB, scene scale), GenDoP(영상, scene scale, raw depth), GenDoP(release, tag) 이렇게 4개" ·
tag 궤적 = "bank fit 궤적" (11-13 newbase keeper 와 같은 규약). 방식은 tmp/r992/run.py (bank · gtfit · tag · gdrel) 를 job 정의만 일반화해서 그대로.
Ours · E.T. SBB · GenDoP 영상 예측은 이미 있는 eval 폴더 (kmore · newsubj · seed 파밍) 를 읽기만 한다.

--jobs JSON 목록, 항목 = {name, P (dynpose|vista4d), scene, key, preset, anchor, graph (점군·뱅크 root), bank_ed (run_bank eval_data, null = vista 기본),
  corpus (warp 의 corpus_root: <P>/<scene>/da3 를 가진 폴더), arms {라벨: eval 폴더} (Ours 먼저), gd_tm · gd_rgbd (GenDoP 입력, gdv54 단계가 만든 것),
  warp_ed (warp eval_data), cloud_source, footer}
단계 (--stage 쉼표, 이어하기):
  bank   : anchor·preset 하나만 force 한 hole bank (hole_bank_usf, 새 이름 — 기존 뱅크 안 건드림). CPU fit (r992 bank_cfg 와 같은 인자)
  gtfit  : 뱅크의 <anchor>__<preset>__ 변형 → work/<name>/gt_fit pred + tagref (Ours ref json 의 frames 를 첫 카메라 기준 GT 로 교체)
  tag    : exec/native_captions.py --pose_source ref (LLM 만, R992 와 같은 Qwen3-30B-A3B-Instruct-2507) → Concise Interaction
  gdrel  : GenDoP release (text_rgbd.safetensors) letterbox · median · seed 0 · raw (scene scale 안 함) → work/<name>/eval/gdrel_tag
  render : 4 열 depth warp (GT 열 없음) → results/<--out>/<name>/ + index.json
GPU = --gpu (tmp/gpuq/allowed 안).
사용: python camera_generation/dataset/cinesync/usfinal.py --jobs tmp/usfinal/jobs.json --stage bank,gtfit,tag,gdrel,render --gpu 3 --out 20261114_userstudy_final
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

import numpy as np

REPO = "/data1/cympyc1785/LatentCamVid"; DS = f"{REPO}/camera_generation/dataset"
PV, PG = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("vista4d", "GenDoP"))
CK_REL = "/data1/cympyc1785/pipeline/GenDoP/checkpoints/text_rgbd.safetensors"
LLM_NAME = "Qwen3-30B-A3B-Instruct-2507"; LLM_PATH = f"/data1/cympyc1785/pipeline/DynamicVerse/preprocess/pretrained/{LLM_NAME}"
GL = np.diag([1.0, -1.0, -1.0, 1.0]); BANK = "hole_bank_usf"
a = None


def W(*x):
    return os.path.join(REPO, "tmp", "usfinal", "work", *x)


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True); os.makedirs(W(), exist_ok=True); open(W("run.log"), "a").write(m + "\n")


def sh(tag, cmd, cwd=DS, env=None):
    os.makedirs(W("logs"), exist_ok=True); t0 = time.time()
    rc = subprocess.call(cmd, cwd=cwd, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "OMP_NUM_THREADS": "8", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", **(env or {})},
                         stdout=open(W("logs", f"{tag}.log"), "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc: raise RuntimeError(f"{tag} rc={rc} → {W('logs', tag + '.log')}")


def jobs():
    J = json.load(open(a.jobs))
    if a.only: J = [j for j in J if any(t in j["name"] for t in a.only.split(","))]
    for j in J:
        j["NM"] = f"{j['P']}_{j['scene']}_{j['key']}"; j["W"] = W(j["name"]); j["SEG"] = W(j["name"], "seg.txt")
        os.makedirs(j["W"], exist_ok=True); open(j["SEG"], "w").write(f"{j['P']}/{j['scene']}/{j['key']}\n")
        j["OURS"] = j["arms"]["Ours"]
    return J


def each(fn):
    for j in jobs():
        if j.get("prebuilt") and fn is not _render: continue   # 4 열이 이미 다 있는 job (11-13 newbase keeper) 은 렌더만
        try:
            fn(j)
        except Exception as ex:   # noqa: BLE001 — job 하나 실패는 기록하고 다음으로
            log(f"!! {fn.__name__} {j['name']}: {ex}")


# ---------------------------------------------------------------- bank (= tmp/r992/run.py bank_cfg, 이름만 usf)
def _bank(j):
    if os.path.isfile(f"{j['graph']}/{j['scene']}/{BANK}/poses.npz"): return
    sys.path.insert(0, f"{DS}/exec"); from run_bank import load_config
    c = {k: v for k, v in load_config(f"{DS}/configs/bank/v5f_t150.json").items() if not k.startswith("_")}
    cfgd = W("cfg"); os.makedirs(cfgd, exist_ok=True); sc = j["scene"][:8]
    json.dump({j["scene"]: [j["anchor"]]}, open(f"{cfgd}/anchors_{sc}.json", "w"))
    cpu = lambda x: [("cpu" if (v == "cuda" and x[i - 1] == "--device") else v) for i, v in enumerate(x)]
    fit = [x for x in cpu(c["fit"]["args"]) if x != "--drop_shot_miss"]   # GT 1 개는 꼭 나와야 한다
    c.update(generation=f"usf_{sc}", output_root=j["graph"], eval_data=j.get("bank_ed"), tau_bank_dir="bank_usf", bank_dir=BANK, stages=["route", "tau", "fit", "emit"],
             require_markers=[], route={"out": "preset_route_usf.json", "args": ["--num_external", "0", "--free_moving", "off", "--anchor_ids_file", f"{cfgd}/anchors_{sc}.json",
                                                                                 "--slot_plan", "full", "--force_presets", j["preset"], "--track_mode", "add", "--track_min_drift_u", "0.05",
                                                                                 "--vertical_gravity", "ground_ransac,geocalib", "--skip_if_empty"]},
             tau={"args": cpu(c["tau"]["args"]) + ["--min_subject_area", "0.0"]}, fit={"args": fit},
             _why="usfinal keeper GT fit — tmp/r992 bank_cfg 와 같음 (v5f_t150 tau/fit · route force_presets · cpu · fit --drop_shot_miss 뺌 · tau --min_subject_area 0)")
    if c["eval_data"] is None: c.pop("eval_data")
    cf = f"{cfgd}/bank_{sc}.json"; json.dump(c, open(cf, "w"), ensure_ascii=False, indent=1)
    sh(f"bank_{j['name']}", [PV, "exec/run_bank.py", "--config", cf, "--videos", j["scene"], "--log_dir", W("bank_logs"), "--gpu", a.gpu, "--threads", "12", "--exec", "inproc"],
       env={"OMP_NUM_THREADS": "12"})


def st_bank(): each(_bank)


def _gtfit(j):
    z = np.load(f"{j['graph']}/{j['scene']}/{BANK}/poses.npz", allow_pickle=True); vids = [str(v) for v in z["variant_id"]]
    hit = [i for i, v in enumerate(vids) if v.startswith(f"{j['anchor']}__{j['preset']}__")]
    assert hit, f"{BANK} 에 {j['anchor']}__{j['preset']} 없음: {vids}"
    c = z["cam_c2w"][hit[0]].astype(np.float64)
    src = f"{j['OURS']}/test/{j['NM']}_transforms_ref.json"
    for sub, mats, fn in (("tagref", np.linalg.inv(c[0]) @ c @ GL, "_transforms_ref.json"), ("eval/gt_fit", c @ GL, "_transforms_pred.json")):
        d = f"{j['W']}/{sub}/test"; os.makedirs(d, exist_ok=True); js = json.load(open(src))
        for fr, m in zip(js["frames"], mats): fr["transform_matrix"] = m.tolist()
        json.dump(js, open(f"{d}/{j['NM']}{fn}", "w"))
        if sub.startswith("eval"):
            for s in ("_transforms_ref.json", "_caption.json"): shutil.copy(f"{j['OURS']}/test/{j['NM']}{s}", f"{d}/{j['NM']}{s}")
    json.dump(dict(variant_id=vids[hit[0]], all=vids), open(f"{j['W']}/gtfit.json", "w")); log(f"gtfit {j['name']} {vids[hit[0]]}")


def st_gtfit(): each(_gtfit)


# ---------------------------------------------------------------- tag (LLM)
def serve():
    try:
        import urllib.request; urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=3); return
    except Exception:   # noqa: BLE001
        pass
    subprocess.call(["screen", "-dmS", "usfllm", "bash", "-c", f"export VLLM_USE_V1=0 PATH=/data1/cympyc1785/miniconda3/envs/vllm/bin:$PATH; CUDA_VISIBLE_DEVICES={a.gpu} /data1/cympyc1785/miniconda3/envs/vllm/bin/python -m vllm.entrypoints.openai.api_server "
                     f"--model {LLM_PATH} --served-model-name {LLM_NAME} --port {a.port} --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.85 > {W('logs', 'vllm.log')} 2>&1"])
    for _ in range(120):
        time.sleep(10)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=3); log("llm up"); return
        except Exception:   # noqa: BLE001
            pass
    raise RuntimeError("LLM 서버 20 분 안에 안 뜸")


def tagtext(j):
    return json.load(open(f"{j['W']}/tag/test/{j['NM']}_caption.json"))["Concise Interaction"]


def _tag(j):
    if os.path.isfile(f"{j['W']}/tag/test/{j['NM']}_caption.json"): return
    sh(f"tag_{j['name']}", [PG, "exec/native_captions.py", "--model", "pipeline", "--pose_source", "ref", "--ref_eval_dir", f"{j['W']}/tagref", "--prefix", j["P"],
                            "--split", j["SEG"], "--out", f"{j['W']}/tag", "--api_base", f"http://127.0.0.1:{a.port}/v1", "--model_name", LLM_NAME, "--workers", "1", "--overwrite"],
       env={"OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""})
    log(f"tag {j['name']}: {tagtext(j)}")


def st_tag():
    serve(); each(_tag)
    if a.stop_llm: subprocess.call(["screen", "-S", "usfllm", "-X", "quit"]); log("llm 내림")


# ---------------------------------------------------------------- GenDoP release (= tmp/r992/run.py gendop, raw)
def _gdrel(j):
    out = f"{j['W']}/eval/gdrel_tag"
    if os.path.isfile(f"{out}/test/{j['NM']}_transforms_pred.json"): return
    td = f"{j['W']}/text_gdrel/test"; os.makedirs(td, exist_ok=True); t = tagtext(j)
    js = json.load(open(f"{j['OURS']}/test/{j['NM']}_caption.json"))
    json.dump({k: (t if isinstance(v, str) else v) for k, v in js.items()}, open(f"{td}/{j['NM']}_caption.json", "w"), ensure_ascii=False)
    shutil.copy(f"{j['OURS']}/test/{j['NM']}_transforms_ref.json", f"{td}/{j['NM']}_transforms_ref.json"); td = os.path.dirname(td)
    sh(f"gdrel_{j['name']}", [PG, "-u", "eval/gendop_release_infer.py", "--resume", CK_REL, "--cond_mode", "depth+image+text", "--text_key", "Concise Interaction", "--root", j["gd_tm"],
                              "--split", j["SEG"], "--text_from_eval_dir", td, "--eval_dir_prefix", j["P"], "--gen_root", j["gd_rgbd"], "--monst3r_sub", "rgbd", "--rgbd_fit", "letterbox",
                              "--depth_norm", "median", "--seed", "0", "--out", f"{j['W']}/pred_gdrel", "--overwrite"])
    sh(f"adapt_gdrel_{j['name']}", [PG, "-u", "eval/gendop_preds_to_eval_dir.py", "--pred_dir", f"{j['W']}/pred_gdrel", "--ref_eval_dir", td, "--out_dir", out, "--prefix", j["P"],
                                    "--npz_kind", "latentcam", "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_scale_token",
                                    "--no_rescale", "--keep_static"], env={"CUDA_VISIBLE_DEVICES": ""})


def st_gdrel(): each(_gdrel)


# ---------------------------------------------------------------- render
LAB = {"Ours": "Ours", "et": "E.T. CineSync A+OBB (ss ep300)", "gdv": "GenDoP video CineSync (train54)"}


def _render(j):
    out = f"{REPO}/results/{a.out}/{j['name']}"; os.makedirs(out, exist_ok=True)
    if glob.glob(f"{out}/*__warp.mp4"): return
    cols = [(l, d) for l, d in j["arms"].items()] + [("GenDoP release (tag)", j.get("gdrel") or f"{j['W']}/eval/gdrel_tag")]   # gdrel = 이미 있는 GenDoP release eval (newbase keeper)
    miss = [l for l, d in cols if not os.path.isfile(f"{d}/test/{j['NM']}_transforms_pred.json")]
    if miss: raise RuntimeError(f"예측 없음 {miss}")
    sh(f"warp_{j['name']}", [PV, f"{REPO}/tmp/r992/warp_lowmem.py", "--video", j["scene"], "--no_gt", *sum([["--eval_dir", f"{l}={d}"] for l, d in cols], []),
                             "--corpus_root", j["corpus"], "--cloud_root", j["graph"], "--entries", j["key"], "--name_prefix", j["P"], "--eval_data", j["warp_ed"],
                             "--cloud_source", j["cloud_source"], "--no_reel", "--out_dir", out, "--footer", j["footer"], "--hole_color", a.hole_color])
    gf = f"{j['W']}/gtfit.json"; tf = f"{j['W']}/tag/test/{j['NM']}_caption.json"
    idx = dict(j, tag_text=tagtext(j) if os.path.isfile(tf) else j.get("tag_text"), gtfit=json.load(open(gf))["variant_id"] if os.path.isfile(gf) else j.get("gtfit"), cols=[l for l, _ in cols],
               gendop_release=f"{CK_REL} (tag 문장, letterbox · median · seed 0 · raw)", tagger=f"native_captions pipeline --pose_source ref (bank fit GT, LLM {LLM_NAME})")
    json.dump(idx, open(f"{out}/index.json", "w"), indent=1, ensure_ascii=False)


def st_render(): each(_render)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", required=True); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="3")
    ap.add_argument("--out", default="20261114_userstudy_final"); ap.add_argument("--only", default=""); ap.add_argument("--port", default="22111")
    ap.add_argument("--hole_color", default="255,0,255", help="depth warp 빈 곳 색 (user study 흰색 = 255,255,255)"); ap.add_argument("--stop_llm", action="store_true", help="tag 끝나면 LLM 서버 내림")
    a = ap.parse_args(); a.jobs = os.path.abspath(a.jobs)
    assert a.gpu in (open(f"{REPO}/tmp/gpuq/allowed").read().strip() or "0123"), "GPU allowed 밖"
    for s in a.stage.split(","):
        globals()[f"st_{s}"]()
    log(f"=== usfinal {a.stage} DONE ===")
