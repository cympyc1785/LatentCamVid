"""이 코드가 답하는 질문: CineSync 영상마다 장면 설명 (scene context) 이 무엇인가? — 영상 하나에 scene_caption.json 하나.

사용자 11-16 "scene caption 없는 것들은 GPU 한 대에 VLM 올려서 달아놔줘 … DATA/CineSync 에 scene caption 하나씩 영상마다 매칭되게 저장".
출처 두 가지 (scene_caption.json 의 src 에 표시):
  existing  : WorldTraj DynamicVerse 가 이미 만든 것 — data/worldtraj/dynamicverse/dynpose-100k/<shard>/<v>/captions/scene_caption.json (읽기만)
  generated : 없는 영상만 같은 프롬프트 (DynamicVerse dynamicgen/batch_process_scene_caption.py 의 caption_prompt, 문구 그대로) 로 새로.
              모델 = Qwen3-VL-30B-A3B-Instruct (로컬 vLLM, GPU 한 장). 프레임 = 영상 49 장 중 시간 균등 --nframes 장 (원 스크립트는 ≤64 장 전부 — 로컬 서버 길이 제한 때문에 줄임, src 에 기록).
출력: DATA/CineSync/<dataset>/<video>/scene_caption.json  {"caption", "src", "model", "frames", "prompt": "dynamicverse_scene_caption_analysis", "made"}
사용: python run.py --stage collect,serve,gen --gpu 3 [--datasets v6,trumans,recam,cinescene]"""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import sys as _s_, os.path as _o_; _s_.path.insert(0, _o_.join(_o_.dirname(_o_.abspath(__file__)), "..", "..", "dataset", "cinesync")); import cs_paths as CSP   # [12-02]
R = CSP.REPO; CS = CSP.V1; WT = "/data1/cympyc1785/data/worldtraj/dynamicverse/dynpose-100k"
DV = "/data1/cympyc1785/pipeline/DynamicVerse/dynamicgen/batch_process_scene_caption.py"; W = f"{R}/tmp/scenecap"
MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"; MPATH = "/data1/cympyc1785/pipeline/DynamicVerse/preprocess/pretrained/Qwen3-VL-30B-A3B-Instruct"
sys.path.insert(0, f"{R}/camera_generation/dataset")


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True); open(f"{W}/run.out", "a").write(m + "\n")


def dv_prompt():
    """DynamicVerse caption_prompt 문자열을 원 파일에서 그대로 꺼낸다 (손으로 옮기지 않는다)."""
    src = open(DV).read(); i = src.index('caption_prompt = """') + len('caption_prompt = """'); j = src.index('"""', i)
    return src[i:j]


def collect(a):
    wt = {}
    for sh in os.listdir(WT):
        p = f"{WT}/{sh}"
        if os.path.isdir(p):
            for v in os.listdir(p):
                wt[v] = p + "/" + v
    todo = []; n_ex = n_have = 0
    for ds in a.datasets.split(","):
        for v in sorted(os.listdir(f"{CS}/{ds}")):
            out = f"{CS}/{ds}/{v}/scene_caption.json"
            if not os.path.isfile(f"{CS}/{ds}/{v}/meta.json"):
                continue
            if os.path.isfile(out):
                n_have += 1; continue
            f = f"{wt[v]}/captions/scene_caption.json" if v in wt else None
            if f and os.path.isfile(f):
                c = json.load(open(f)).get("caption", "").strip()
                if c:
                    json.dump(dict(caption=c, src=f"existing:{f}", model="DynamicVerse (Qwen QVQ API, 원 스크립트)", prompt="dynamicverse_scene_caption_analysis",
                                   made=time.strftime("%Y-%m-%d")), open(out, "w"), indent=1, ensure_ascii=False); n_ex += 1; continue
            todo.append(f"{ds}/{v}")
    os.makedirs(W, exist_ok=True); open(f"{W}/todo.txt", "w").write("\n".join(todo) + "\n")
    log(f"collect: 기존 연결 {n_ex} · 이미 있음 {n_have} · 새로 만들 것 {len(todo)} → {W}/todo.txt")


def serve(a):
    V = "/data1/cympyc1785/miniconda3/envs/vllm"
    subprocess.call(["screen", "-dmS", "scenecap_vlm", "bash", "-c",
                     f"export PATH={V}/bin:$PATH; CUDA_VISIBLE_DEVICES={a.gpu} {V}/bin/python -m vllm.entrypoints.openai.api_server --model {MPATH} --served-model-name {MODEL} --port {a.port} "
                     f"--dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.88 --max-num-seqs 32 > {W}/vllm.log 2>&1"])
    for _ in range(120):
        if subprocess.call(["curl", "-s", "-m", "3", f"http://127.0.0.1:{a.port}/v1/models"], stdout=subprocess.DEVNULL) == 0:
            log("serve up"); return
        time.sleep(15)
    raise SystemExit("vLLM 안 뜸 → " + f"{W}/vllm.log")


def gen(a):
    from lbm.vlm import VLMClient
    import numpy as np
    from PIL import Image
    P = dv_prompt(); todo = [l.strip() for l in open(f"{W}/todo.txt") if l.strip()]
    cl = VLMClient(api_base=f"http://127.0.0.1:{a.port}/v1", model=MODEL, temperature=0.7, max_tokens=400, timeout=600)
    os.makedirs(f"{W}/frames", exist_ok=True)

    def one(dv):
        ds, v = dv.split("/"); out = f"{CS}/{ds}/{v}/scene_caption.json"
        if os.path.isfile(out):
            return dv, "have"
        try:
            fr = json.load(open(f"{CS}/{ds}/{v}/meta.json"))["src"]["frames"]
            ims = sorted(glob.glob(f"{fr}/*.png") + glob.glob(f"{fr}/*.jpg"))[:49]
            idx = np.linspace(0, len(ims) - 1, min(a.nframes, len(ims))).round().astype(int)
            paths = []
            for i in idx:   # 긴 변 512 로 줄여 임시 저장 (원 프레임은 그대로)
                q = f"{W}/frames/{ds}_{v}_{i:02d}.jpg"
                if not os.path.isfile(q):
                    im = Image.open(ims[i]).convert("RGB"); im.thumbnail((512, 512)); im.save(q, quality=90)
                paths.append(q)
            txt, _ = cl.chat(P, images=paths, label="scenecap")
            txt = " ".join(str(txt or "").split())
            for q in paths:
                os.remove(q)
            if not txt:
                return dv, "empty"
            json.dump(dict(caption=txt, src="generated:camera_generation/pipelines/scenecap/run.py", model=MODEL, frames=[int(i) for i in idx],
                           prompt="dynamicverse_scene_caption_analysis (dynamicgen/batch_process_scene_caption.py caption_prompt 그대로)", made=time.strftime("%Y-%m-%d")),
                      open(out, "w"), indent=1, ensure_ascii=False)
            return dv, "ok"
        except Exception as ex:   # noqa: BLE001
            return dv, f"err {type(ex).__name__}: {ex}"[:200]

    st = {}; t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for k, (dv, r) in enumerate(ex.map(one, todo), 1):
            st[r.split(" ")[0]] = st.get(r.split(" ")[0], 0) + 1
            if r.startswith("err") or r == "empty":
                open(f"{W}/fail.txt", "a").write(f"{dv}\t{r}\n")
            if k % 200 == 0:
                log(f"gen {k}/{len(todo)} {st} {time.time() - t0:.0f}s")
    log(f"gen 끝 {st}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="3"); ap.add_argument("--port", default="22061")
    ap.add_argument("--datasets", default="v6,trumans,recam,cinescene"); ap.add_argument("--nframes", type=int, default=16); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); os.makedirs(W, exist_ok=True)
    try:
        for s in a.stage.split(","):
            globals()[s](a)
    finally:
        if "serve" in a.stage:
            subprocess.call(["screen", "-S", "scenecap_vlm", "-X", "quit"])
