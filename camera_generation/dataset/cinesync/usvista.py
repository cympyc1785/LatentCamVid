"""이 코드가 답하는 질문: user study 로 고른 세그를 4 종 카메라 (Ours · E.T. 4D SBB ss · GenDoP 영상 ss raw depth · GenDoP release tag) 로 Vista4D 영상을 만들면 어떻게 보이나?

[11-14 사용자] "고른것들 gpu3에서 vista는 다 돌려주고". 고른 목록 = tmp/usfinal/picks_snapshot.json (선택 페이지 picks), 카메라 = 그 세그의 4 열 eval 폴더
(v6 test = keeper.py ARMS_V6 · keeper = tmp/usfinal/jobs.json arms + GenDoP release).
단계 (--stage 쉼표, 이어하기):
  items  : 세그 목록 → tmp/usvista/items.json (영상 · key · 접두사 · recon 위치 · 4 열 pred json)
  link   : Vista4D-Eval-Data/eval_data/recon_and_seg/<영상> 이 없으면 recon 폴더 symlink (11-01 user study 와 같은 방식)
  prompt : Qwen3-VL-30B 가 원본 영상 8 프레임을 보고 장면 한 문장 (10-31 user study vista_prompt 문체, 카메라 움직임 언급 금지) — 4 열 공통
  gen    : exec/run_vista4d_gen.py --batch (seed 52106 · 384p, 모델 1 회 로드) → results/<--out>/vista/<영상>/<tag>/
  grid   : 영상마다 source | Ours | E.T. | GenDoP 영상 | GenDoP release 가로 묶음 → results/<--out>/vista_grid/<name>.mp4
GPU = --gpu (기본 3 = user study 예약).
"""
import argparse, base64, glob, io, json, os, subprocess, sys, time
import sys as _s_, os.path as _o_; _s_.path.insert(0, _o_.dirname(_o_.abspath(__file__))); import cs_paths as CSP   # [12-02]

REPO = "/data1/cympyc1785/LatentCamVid"; DS = f"{REPO}/camera_generation/dataset"; PV = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"
VED = "/data1/cympyc1785/data/Vista4D-Eval-Data/eval_data/recon_and_seg"
RECON = ["/data1/cympyc1785/LatentCamVid/DATA/DynPose-100K/eval_data/recon_and_seg", "/data1/cympyc1785/data/DynPose-100K/eval_data/recon_and_seg",
         CSP.V1 + "/_build/data/eval_data/recon_and_seg"]
VLM_PATH = "/data1/cympyc1785/pipeline/DynamicVerse/preprocess/pretrained/Qwen3-VL-30B-A3B-Instruct"; VLM_NAME = "Qwen/Qwen3-VL-30B-A3B-Instruct"
ARMS4 = [("ours", "Ours"), ("et", "E.T. CineSync A+OBB (ss ep300)"), ("gdv", "GenDoP video CineSync (train54)"), ("gdrel", "GenDoP release (tag)")]
O = f"{REPO}/tmp/usvista"; a = None
PROMPT = ("Describe this video in ONE sentence for a text-to-video model: the main subjects, what they are doing, and the setting. "
          "Do not mention the camera or camera motion. Example: \"Two young women cook grilled cheese sandwiches on an electric griddle in a bright white kitchen.\" "
          "Answer with the sentence only.")


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True); os.makedirs(O, exist_ok=True); open(f"{O}/run.log", "a").write(m + "\n")


def st_items():
    sys.path.insert(0, f"{REPO}/camera_generation/latentcam/scripts/eval"); import evsrc
    sys.path.insert(0, f"{DS}/cinesync"); import keeper as K
    v6arms = dict(K.ARMS_V6); P = json.load(open(a.picks))["picks"]; J = {j["scene"]: j for j in json.load(open(a.jobs))}
    out, seen = [], set()
    for pid, p in P.items():
        f = p["src"]; v = f.split("/")[-2]
        v = v.split("_track")[0] if v.startswith("5d78beac") else v   # picked/<video>_track_crane_up_seed10
        j = J.get(v) or next((x for x in J.values() if x["name"].replace("newbase_", "") in f.split("/")), None)
        if j:   # keeper (usfinal jobs)
            key = j["key"]; arms = {"ours": j["arms"]["Ours"], "et": j["arms"][ARMS4[1][1]], "gdv": j["arms"][ARMS4[2][1]],
                                    "gdrel": j.get("gdrel") or f"{REPO}/tmp/usfinal/work/{j['name']}/eval/gdrel_tag"}
            P_, name, v = j["P"], j["name"], j["scene"]
        elif "userstudy_blind10" in f:
            continue   # blind10 은 v6 재렌더 목록 (tmp/usfinal/white_v6.txt) 으로 이미 들어 있다 — 아래 v6 목록에서 처리
        else:
            b = os.path.basename(f).split("__")[0]; v, key = b[len("dynpose_"):].rsplit("_", 1); P_ = "dynpose"; name = f"{v[:8]}_{key}"
            arms = {k: v6arms[l] for k, l in ARMS4}
        if (v, key) in seen: continue
        seen.add((v, key)); out.append(dict(pick=pid, video=v, key=key, P=P_, name=name, arms=arms))
    for l in open(a.v6list):   # v6 test 재렌더 목록 (blind10 Q18·Q68 포함)
        if not l.strip(): continue
        _, v, key = l.strip().split("/")
        if (v, key) in seen: continue
        seen.add((v, key)); out.append(dict(pick="v6list", video=v, key=key, P="dynpose", name=f"{v[:8]}_{key}", arms={k: v6arms[l2] for k, l2 in ARMS4}))
    for it in out:
        nm = f"{it['P']}_{it['video']}_{it['key']}"; it["cams"] = {}
        for k, d in it["arms"].items():
            try: p = evsrc.path(d, nm, "pred")
            except Exception: p = f"{d}/test/{nm}_transforms_pred.json"   # noqa: BLE001
            it["cams"][k] = p if os.path.isfile(p) else None
    os.makedirs(O, exist_ok=True); json.dump(out, open(f"{O}/items.json", "w"), indent=1, ensure_ascii=False)
    log(f"items {len(out)} · 카메라 없음 {[(i['name'], k) for i in out for k, p in i['cams'].items() if not p]}")


def items(): return json.load(open(f"{O}/items.json"))


def st_link():
    for it in items():
        d = f"{VED}/{it['video']}"
        if os.path.exists(d): continue
        src = next((f"{r}/{it['video']}" for r in RECON if os.path.isdir(f"{r}/{it['video']}")), None)
        if not src: log(f"!! recon 없음 {it['video']}"); continue
        os.symlink(src, d); log(f"link {it['video']} → {src}")


def serve(port):
    import urllib.request
    def up():
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3); return True
        except Exception: return False   # noqa: BLE001
    if up(): return
    subprocess.call(["screen", "-dmS", "usvvlm", "bash", "-c", f"export VLLM_USE_V1=0 PATH=/data1/cympyc1785/miniconda3/envs/vllm/bin:$PATH; CUDA_VISIBLE_DEVICES={a.gpu} /data1/cympyc1785/miniconda3/envs/vllm/bin/python -m vllm.entrypoints.openai.api_server "
                     f"--model {VLM_PATH} --served-model-name {VLM_NAME} --host 127.0.0.1 --port {port} --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 16384 "
                     f"--max-num-seqs 8 > {O}/vlm.log 2>&1"])
    for _ in range(120):
        time.sleep(10)
        if up(): log("vlm up"); return
    raise RuntimeError("VLM 20 분 안에 안 뜸")


def st_prompt():
    import urllib.request, imageio.v3 as iio, numpy as np
    from PIL import Image
    pf = f"{O}/prompts.json"; P = json.load(open(pf)) if os.path.isfile(pf) else {}
    todo = sorted({it["video"] for it in items()} - set(P))
    if not todo: return
    serve(a.port)
    for v in todo:
        fr = iio.imread(f"{VED}/{v}/video.mp4", plugin="FFMPEG"); idx = np.linspace(0, len(fr) - 1, 8).astype(int); content = []
        for i in idx:
            b = io.BytesIO(); Image.fromarray(fr[i]).save(b, format="JPEG", quality=85)
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()}})
        content.append({"type": "text", "text": PROMPT})
        req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": VLM_NAME, "messages": [{"role": "user", "content": content}], "temperature": 0.0, "max_tokens": 80}).encode())
        P[v] = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"].strip().strip('"')
        json.dump(P, open(pf, "w"), indent=1, ensure_ascii=False); log(f"prompt {v[:8]}: {P[v]}")
    subprocess.call(["screen", "-S", "usvvlm", "-X", "quit"]); log("vlm 내림")


def st_gen():
    P = json.load(open(f"{O}/prompts.json")); jobs = []
    for it in items():
        for k, cam in it["cams"].items():
            if cam: jobs.append(dict(video=it["video"], name=it["video"], camera=cam, tag=f"us_{it['name']}_{k}", prompt=P[it["video"]],
                                     out_dir=f"{REPO}/results/{a.out}/vista", frame0_tol=0.2 if k == "ours" else 10.0))   # Ours: v6 밖 영상 corpus 는 recon 과 frame0 이 ~0.056 m 어긋남 (3c9b)
            # baseline (E.T.·GenDoP) 은 frame0 을 회귀로 내서 소스 위치와 최대 ~1 m 어긋난다 → R866 처럼 job 별로 frame0 검사만 완화 (카메라는 예측 그대로)
    json.dump(jobs, open(f"{O}/batch.json", "w"), indent=1, ensure_ascii=False); log(f"gen {len(jobs)} job")
    rc = subprocess.call([PV, "exec/run_vista4d_gen.py", "--batch", f"{O}/batch.json", "--batch_name", "usvista_1114", "--gpu", a.gpu], cwd=DS,
                         stdout=open(f"{O}/gen.log", "a"), stderr=subprocess.STDOUT)
    log(f"gen rc={rc}")


def st_pgen():
    """[11-14 사용자 "vista 렌더 이런것도 병렬로"] gen 과 같은 job 을 render 는 --shards 개 프로세스로 나눠 동시에 (CPU 위주, 같은 GPU),
    inference 는 CSV 한 장으로 모델 1 회 로드, 그 뒤 run_vista4d_gen --stage out. 이미 렌더된 행은 render_only_necessary 가 건너뛴다."""
    import csv
    meta = "/data1/cympyc1785/LatentCamVid/tmp/vista4d_gen/_batch/meta_usvista_1114.csv"
    rows = list(csv.DictReader(open(meta))); n = max(1, min(a.shards, len(rows))); procs = []
    sh = "/data1/cympyc1785/LatentCamVid/camera_generation/dataset/exec/vista4d_eval_gen.sh"; V4 = f"{REPO}/video_generation/models/Vista4D"
    for i in range(n):
        p = f"{O}/meta_shard{i}.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows[i::n])
        procs.append(subprocess.Popen(["bash", sh], cwd=V4, env={**os.environ, "GPU": a.gpu, "CSV": p, "STAGE": "render", "RES": "384p", "OMP_NUM_THREADS": "8"},
                                      stdout=open(f"{O}/render_shard{i}.log", "w"), stderr=subprocess.STDOUT))
    rc = [p.wait() for p in procs]; log(f"render shards rc={rc}")
    rc = subprocess.call(["bash", sh], cwd=V4, env={**os.environ, "GPU": a.gpu, "CSV": meta, "STAGE": "infer", "RES": "384p"},
                         stdout=open(f"{O}/infer.log", "a"), stderr=subprocess.STDOUT); log(f"infer rc={rc}")
    rc = subprocess.call([PV, "exec/run_vista4d_gen.py", "--batch", f"{O}/batch.json", "--batch_name", "usvista_1114", "--gpu", a.gpu, "--stage", "out"], cwd=DS,
                         stdout=open(f"{O}/gen.log", "a"), stderr=subprocess.STDOUT); log(f"out rc={rc}")


def st_grid():
    import imageio.v2 as imageio, numpy as np
    for it in items():
        cols = [("source", f"{VED}/{it['video']}/video.mp4")] + [(l, f"{REPO}/results/{a.out}/vista/{it['video']}/us_{it['name']}_{k}/video.mp4") for k, l in ARMS4]
        cols = [(l, p) for l, p in cols if os.path.isfile(p)]
        o = f"{REPO}/results/{a.out}/vista_grid/{it['name']}.mp4"
        if len(cols) < 5 or os.path.isfile(o): continue
        st = [imageio.mimread(p, memtest=False) for _, p in cols]; n = min(map(len, st)); h = min(s[0].shape[0] for s in st); fr = []
        for i in range(n):
            t = []
            for s in st:
                im = s[i][..., :3]; w = int(round(im.shape[1] * h / im.shape[0]))
                t.append(im[(np.arange(h) * im.shape[0] / h).astype(int)][:, (np.arange(w) * im.shape[1] / w).astype(int)])
            f = np.concatenate(t, 1); fr.append(f[:f.shape[0] // 2 * 2, :f.shape[1] // 2 * 2])
        os.makedirs(os.path.dirname(o), exist_ok=True); imageio.mimwrite(o, fr, fps=12, codec="libx264", quality=8, macro_block_size=1)
        json.dump(dict(cols=[l for l, _ in cols], **it), open(o.replace(".mp4", ".json"), "w"), indent=1, ensure_ascii=False); log(f"grid {o}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="3"); ap.add_argument("--port", default="22055")
    ap.add_argument("--picks", default=f"{REPO}/tmp/usfinal/picks_snapshot.json"); ap.add_argument("--jobs", default=f"{REPO}/tmp/usfinal/jobs.json")
    ap.add_argument("--v6list", default=f"{REPO}/tmp/usfinal/white_v6.txt"); ap.add_argument("--out", default="20261114_userstudy_final"); ap.add_argument("--shards", type=int, default=6)
    a = ap.parse_args()
    assert a.gpu in (open(f"{REPO}/tmp/gpuq/allowed").read().strip() or "0123"), "GPU allowed 밖"
    for s in a.stage.split(","):
        globals()[f"st_{s}"]()
    log(f"=== usvista {a.stage} DONE ===")
