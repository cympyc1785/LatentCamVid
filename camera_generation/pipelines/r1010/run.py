"""(R1010) 이 코드가 답하는 질문: 우리 모델 대신 '간단한 VLM 추론' (preset 고르기·크기 예측·키프레임 직접 생성·문장 검색) 으로 v6 test 카메라를 만들면
SOTA 표 지표 (FD·Coverage·CLaTr-Tag·F1·ESDF all/static/dyn·SiF visible) 와 문장 강건성 (바꿔 쓰기·두 동작 조합) 에서 얼마나 되나? + VLM-as-judge 가 사람 판정과 맞나?
사용자 11-13 "우리 모델이 꼭 필요한지, 간단한 VLM 추론으로 대체 가능한지" VLM 실험 묶음. 실험 (exp) 다섯:
  rob   (1) 강건성: sub1000 (v6 test 층화 1,000) 문장을 LLM 으로 바꿔 쓰기 (para) → Ours (같은 ckpt, EVAL_TEXT_OVERRIDE) · VLM+MathPreset (r981 R981_TEXT → r943 mgen knob)
              sub300 (sub1000 중 oc 200 · free 100) 에 두 동작 조합 문장 (comp, A then B) → Ours · VLM+MathPreset 한 개 (pm3one) · 두 개 순차 (pm3seq) · 정답 순차 (oracleseq)
              조합 지표 = 앞·뒤 절반 궤적의 primitive 판정 (calib: v6 train GT 절반으로 축별 문턱) — compmetric 단계
  knob  (2) VLM 이 preset 크기 knob (dolly·lateral·sweep·pan) 을 숫자로 → r943 mgen R943_KNOB_SEG. 대조: 평균 knob (ms5 pm3 s42) · GT preset+평균 knob (PresetMath3_oracle)
              · GT preset+GT knob (kfit: r943 _fit_one 을 test GT 에) · GT preset+VLM knob
  traj  (3) VLM 이 영상 2fps + 문장 + subject 3D 궤적 (첫 카메라 좌표, 첫 subject 거리 = 1) → 키프레임 4 개 JSON → 보간 49 (sub1000)
  retr  (4) umT5 문장 임베딩 (학습 캐시 text_len128_vlmfin.pt 평균 풀링) 최근접 v6 train 세그 GT 카메라 (같은 grp), scene scale S 비로 맞춤, k=1 · k=5 평균 (v6 전체)
  judge (5) depth warp 렌더 [source | arm] 를 VLM 이 1~10 점 (sub200) + user study blind10 (사람 50 표) 와 순위 일치
VLM = Qwen3-VL-30B-A3B vllm (camera_generation/pipelines/r1002/vlm_multiseed_job.sh 규약, 서버는 vlm 단계가 직접 올리고 내림), temperature 서버 기본 (안 보냄), seed 42, 응답 rationale 전부 jsonl.
Ours 는 VLM 문장만 (tag text 금지). 출력: tmp/r1010/{lists,vlm,ev,arms,logs} · results/20261114_vlm_suite/ (table 단계).
사용: python camera_generation/pipelines/r1010/run.py --stage <단계,…> [--gpu G] [--limit N = smoke, tmp/r1010/smoke 아래로만] [--arm 이름] [--part i --nparts n]
단계: subset · kfit · retr · vlm (--vlm_stages para,comp,pick,pickseq,knob,traj,judge) · gen · ours · render · score · inview · compmetric · table · enqueue"""
import argparse, collections, csv, glob, importlib.util, json, os, random, re, subprocess, sys, threading, time
import numpy as np
sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/latentcam/scripts/eval")
import evsrc   # [11-14 nolink] env LCV_NOLINK=1 이면 write_eval 의 ref·caption 을 symlink 대신 evsrc.json (기본 = 예전처럼 symlink)

R = "/data1/cympyc1785/LatentCamVid"; X0 = f"{R}/tmp/r1010"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
DL = "/data1/cympyc1785/data/DynPose-LBM"; C6 = f"{DL}/latentcam_dynpose_v6_full"; CD = f"{DL}/latentcam_dynpose_v5f_r10m/dynpose"
V6 = f"{C6}/seg_list_dynpose_test_v6.txt"; TR6 = f"{C6}/seg_list_dynpose_train_v6.txt"
PL, PV = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("latentcam", "vista4d"))
VPY = "/data1/cympyc1785/miniconda3/envs/vllm/bin/python"; QW = "/data1/cympyc1785/pipeline/DynamicVerse/preprocess/pretrained/Qwen3-VL-30B-A3B-Instruct"
MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
OUT = f"{R}/results/20261114_vlm_suite"; Q = f"{R}/tmp/gpuq"
RUN = "20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
OURS42 = f"{LC}/eval_my/{RUN}__last__seed42__v6full_vlm"
PRED42 = f"{R}/tmp/r981/pred_vlmvid_r1def_s42.jsonl"; CLIPS = f"{R}/tmp/r981/clips2fps"
OC = f"{R}/tmp/r891/entries_oc_v6test.txt"; UMT5 = f"{C6}/umt5_cache/text_len128_vlmfin.pt"
US = f"{R}/results/20261031_userstudy20/userstudy_blind10"
GL = np.diag([1.0, -1.0, -1.0, 1.0])
a = None


# ------------------------------------------------------------------ 공통
def X(*p):
    return os.path.join(f"{X0}/smoke" if a.limit else X0, *p)


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + ("[smoke] " if a.limit else "") + str(m); print(m, flush=True)
    os.makedirs(X0, exist_ok=True); open(f"{X0}/run.out", "a").write(m + "\n")


def sh(tag, cmd, cwd=R, env=None, gpu=True):
    os.makedirs(X("logs"), exist_ok=True); lf = X("logs", f"{tag}.log"); t0 = time.time(); log(f"start {tag}")
    e = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "OMP_NUM_THREADS": "4", **({"CUDA_VISIBLE_DEVICES": a.gpu} if gpu else {}), **(env or {})}
    rc = subprocess.call(cmd, cwd=cwd, env=e, stdout=open(lf, "w"), stderr=subprocess.STDOUT); log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc:
        raise SystemExit(f"{tag} 실패 → {lf}")


def _load(name, path):   # = camera_generation/pipelines/ms5/run.py _load (__main__ 블록 제외)
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    exec(compile(open(path).read().split('\nif __name__ == "__main__":')[0], path, "exec"), m.__dict__); return m


_PB = None
def PB():   # r943 preset_baseline (env 없이 = 기본판: seg · make_P · _ctx · _used_knobs · _fit_one · look_at)
    global _PB
    if _PB is None:
        for k in ("R943_PRED", "R943_MODE", "R943_NORM", "R943_PM", "R943_KNOB_SEG", "R943_KNOBS_TAG"):
            os.environ.pop(k, None)
        sys.path.insert(0, DS); sys.path.insert(0, f"{R}/camera_generation/pipelines/r943"); import preset_baseline as _m; _PB = _m   # 일반 import (ProcessPool 이 _fit_one 을 pickle 할 수 있게)
    return _PB


SEGL = threading.Lock(); CLIPL = threading.Lock()
def seg(v, k):   # r943 seg 는 영상 캐시를 지우고 다시 채운다 → 스레드에서 부를 때 잠금
    with SEGL:
        return PB().seg(v, k)


def lines(f):
    return [l.strip() for l in open(f) if l.strip()]


def key(l):   # "dynpose/<v>/<k>" → (v, k)
    _, v, k = l.split("/"); return v, k


def nm(v, k):
    return f"dynpose_{v}_{k}"


_P = {}
def prompts(v):   # (prompts_vlmfin, prompts_cam_vlmfin) — r981 items 와 같은 원천
    if v not in _P:
        gp = f"{CD}/{v}/da3/prompts_cam_vlmfin.json"; gp = gp if os.path.isfile(gp) else f"{C6}/dynpose/{v}/da3/prompts_cam_vlmfin.json"
        _P.clear(); _P[v] = (json.load(open(f"{C6}/dynpose/{v}/da3/prompts_vlmfin.json")), json.load(open(gp)))
    return _P[v]


def info(v, k):
    P, G = prompts(v); return dict(text=P[k]["prompt_camera_with_scene_video"]["concise"], preset=P[k]["preset"], aim=P[k]["aim"], grp=G[k]["grp"], anchor=P[k].get("anchor_label"))


def write_eval(d, mats, src_ref=None, caption=None):
    """mats {name: (49,4,4) OpenCV c2w, 첫 = I 좌표} → eval 폴더 (r943 mgen 과 같은 모양: ref json 틀 · GL 뒤집기 · ref·caption 링크). caption {name: 문장} 이면 caption 은 파일로."""
    pb = PB(); os.makedirs(f"{d}/test", exist_ok=True); ok = []; nl = evsrc.nolink(); NL = {}
    for n, M in mats.items():
        rf = f"{src_ref or pb.REF}/test/{n}_transforms_ref.json"
        if not os.path.isfile(rf):
            continue
        ref = json.load(open(rf))
        for f, m in zip(ref["frames"], M):
            f["transform_matrix"] = (np.asarray(m) @ GL).tolist()
        json.dump(ref, open(f"{d}/test/{n}_transforms_pred.json", "w"))
        q = f"{d}/test/{n}_transforms_ref.json"
        if nl:   # [11-14] 경로만 기록
            NL.setdefault("ref", {})[n] = os.path.realpath(rf)
        elif not os.path.lexists(q):
            os.symlink(os.path.realpath(rf), q)
        q = f"{d}/test/{n}_caption.json"
        if caption is not None and n in caption:
            if os.path.lexists(q):
                os.unlink(q)
            json.dump({"Concise Interaction": caption[n]}, open(q, "w"))
            if nl:
                NL.setdefault("caption", {})[n] = os.path.abspath(q)
        elif nl:
            NL.setdefault("caption", {})[n] = os.path.realpath(f"{src_ref or pb.REF}/test/{n}_caption.json")
        elif not os.path.lexists(q):
            os.symlink(os.path.realpath(f"{src_ref or pb.REF}/test/{n}_caption.json"), q)
        ok.append(n)
    if nl:
        evsrc.write_paths(d, ok, NL)
    open(f"{d}/test_valid.txt", "w").write("\n".join(sorted(ok)) + "\n"); return len(ok)


def link_eval(src, d, names):   # 기존 eval 폴더의 부분집합 (pred·ref·caption 링크)
    os.makedirs(f"{d}/test", exist_ok=True); ok = []
    for n in names:
        if os.path.isfile(f"{src}/test/{n}_transforms_pred.json"):
            for suf in ("_transforms_pred.json", "_transforms_ref.json", "_caption.json"):
                q = f"{d}/test/{n}{suf}"
                if not os.path.lexists(q) and os.path.exists(f"{src}/test/{n}{suf}"):
                    os.symlink(os.path.realpath(f"{src}/test/{n}{suf}"), q)
            ok.append(n)
    open(f"{d}/test_valid.txt", "w").write("\n".join(ok) + "\n"); return len(ok)


def read_pred(f):   # eval json → (49,4,4) OpenCV c2w
    return np.array([np.asarray(fr["transform_matrix"]) @ GL for fr in json.load(open(f))["frames"]], np.float64)


# ------------------------------------------------------------------ subset (CPU)
def LST(n):
    return X("lists", f"{n}.txt")


def st_subset():
    """sub1000 = v6 test 6,027 을 GT preset 층으로 비례 배분 (최대 잔여법, numpy default_rng(0)) · sub300 = sub1000 중 oc 200 + free 100 (rng 1)
    · sub200 (judge) = sub1000 중 oc 120 + free 80 (rng 2). smoke (--limit N) = 앞에서 N 개씩."""
    os.makedirs(X("lists"), exist_ok=True); L = lines(V6); by = collections.defaultdict(list)
    for l in L:
        v, k = key(l); by[info(v, k)["preset"]].append(l)
    N = a.limit * 4 if a.limit else 1000; rng = np.random.default_rng(0)
    q = {p: N * len(x) / len(L) for p, x in by.items()}; take = {p: int(np.floor(x)) for p, x in q.items()}
    for p in sorted(q, key=lambda p: -(q[p] - take[p]))[: N - sum(take.values())]:
        take[p] += 1
    sub = sorted(l for p, x in by.items() for l in rng.choice(sorted(x), take[p], replace=False).tolist())
    open(LST("sub1000"), "w").write("\n".join(sub) + "\n")
    g = {l: info(*key(l))["grp"] for l in sub}
    def pick(n_oc, n_fr, seed):
        r = np.random.default_rng(seed); oc = sorted(l for l in sub if g[l] == "oc"); fr = sorted(l for l in sub if g[l] == "free")
        return sorted(r.choice(oc, min(n_oc, len(oc)), replace=False).tolist() + r.choice(fr, min(n_fr, len(fr)), replace=False).tolist())
    s3 = pick(*((a.limit, a.limit // 2) if a.limit else (200, 100)), 1); s2 = pick(*((a.limit // 2, a.limit // 2) if a.limit else (120, 80)), 2)
    open(LST("sub300"), "w").write("\n".join(s3) + "\n"); open(LST("sub200"), "w").write("\n".join(s2) + "\n")
    open(LST("v6"), "w").write("\n".join(L[: a.limit * 4] if a.limit else L) + "\n")
    log(f"subset sub1000 {len(sub)} (oc {sum(g[l] == 'oc' for l in sub)}, preset 층 {sum(1 for p in take if take[p])}) · sub300 {len(s3)} · sub200 {len(s2)}")


def ensure_gpu(need_gb):
    """배정기는 job 을 '띄울 때' GPU 를 고르는데, 의존 대기 (몇 시간) 뒤에는 그 GPU 메모리가 차 있을 수 있다 → 시작 직전에 다시 확인:
    배정 GPU 가 need_gb 이상 비었으면 그대로, 아니면 tmp/gpuq/allowed (reserve 제외, 6·7 제외) 중 가장 빈 GPU, 없으면 2 분마다 다시 (최대 48 h)."""
    t0 = time.time()
    while time.time() - t0 < 48 * 3600:
        al = open(f"{Q}/allowed").read().strip() or "0123"; rsv = open(f"{Q}/reserve").read() if os.path.isfile(f"{Q}/reserve") else ""
        fm = {}
        for l in subprocess.run("nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.splitlines():
            i, u, t = [int(z) for z in l.split(",")]
            if str(i) in al and str(i) not in rsv and str(i) not in "67":
                fm[str(i)] = (t - u) / 1024
        if fm.get(a.gpu, 0) >= need_gb:
            return
        ok = [g for g, f in fm.items() if f >= need_gb]
        if ok:
            g = max(ok, key=fm.get); log(f"GPU {a.gpu} 빈 {fm.get(a.gpu, 0):.0f} GB < {need_gb} → GPU {g} ({fm[g]:.0f} GB)"); a.gpu = g; return
        time.sleep(120)
    raise SystemExit(f"{need_gb} GB 빈 GPU 를 48 h 동안 못 찾음")


# ------------------------------------------------------------------ VLM 서버·클라이언트
def server_up(port, maxlen):
    os.makedirs(X("logs"), exist_ok=True); ensure_gpu(76)
    env = {**os.environ, "VLLM_USE_V1": "0", "PATH": f"/data1/cympyc1785/miniconda3/envs/vllm/bin:{os.environ['PATH']}", "CUDA_VISIBLE_DEVICES": a.gpu}
    p = subprocess.Popen([VPY, "-m", "vllm.entrypoints.openai.api_server", "--model", QW, "--served-model-name", MODEL, "--tensor-parallel-size", "1",
                          "--mm-encoder-tp-mode", "data", "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16", "--gpu-memory-utilization", "0.90",
                          "--max-model-len", str(maxlen), "--max-num-seqs", "48", "--distributed-executor-backend", "mp"],
                         cwd="/data1/cympyc1785/pipeline/DynamicVerse/dynamicgen", env=env, stdout=open(X("logs", f"vlm_server_{port}.log"), "w"), stderr=subprocess.STDOUT)
    import urllib.request
    for _ in range(90):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5); log(f"VLM 서버 :{port} 기동 (pid {p.pid}, GPU {a.gpu})"); return p
        except Exception:
            if p.poll() is not None:
                raise SystemExit(f"VLM 서버 죽음 → {X('logs', f'vlm_server_{port}.log')}")
            time.sleep(10)
    p.terminate(); raise SystemExit("VLM 서버 15 분 안에 안 떴다")


def server_down(p):
    p.terminate()
    try:
        p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
    log(f"VLM 서버 pid {p.pid} 내림")


def client(max_tokens=600):
    sys.path.insert(0, DS); from lbm.vlm import VLMClient
    cl = VLMClient(api_base=f"http://127.0.0.1:{a.port}/v1", model=MODEL, max_tokens=max_tokens, timeout=600)
    p0 = cl._post
    def _post(ep, payload):   # temperature 서버 기본 (안 보냄) · seed 42 — r981 R981_TEMP=default R981_SEED 와 같은 방식
        payload = dict(payload); payload.pop("temperature", None); payload["seed"] = 42; return p0(ep, payload)
    cl._post = _post; return cl


def pmap(fn, items, out_jsonl, workers=48):
    """items 를 병렬로 fn → 행 (dict, key 포함) 을 out_jsonl 에 이어 쓴다 (이미 있는 key 는 건너뜀)."""
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    done = {json.loads(l)["key"] for l in open(out_jsonl)} if os.path.isfile(out_jsonl) else set()
    todo = [x for x in items if x["key"] not in done]; lock = threading.Lock(); fo = open(out_jsonl, "a"); log(f"{os.path.basename(out_jsonl)}: 전체 {len(items)} · 남은 {len(todo)}")
    from concurrent.futures import ThreadPoolExecutor
    def one(x):
        try:
            r = fn(x)
        except Exception as e:
            r = dict(key=x["key"], err=f"exception: {e!r}"[:400])
        with lock:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, todo)):
            if i % 300 == 0:
                log(f"  {os.path.basename(out_jsonl)} {i}/{len(todo)}")
    fo.close()
    return {r["key"]: r for r in map(json.loads, open(out_jsonl))}


def clip_of(v):
    c = f"{CLIPS}/{v}.mp4"
    with CLIPL:
        if not os.path.isfile(c + ".json"):
            R981 = _load("r981", f"{R}/camera_generation/pipelines/r981/run.py"); R981.clip_2fps(R981.VID.format(v=v), c)
    return c if json.load(open(c + ".json")).get("ok") else None


# ------------------------------------------------------------------ (1a) 바꿔 쓰기 · (1b) 두 동작 조합 문장
PARA_PROMPT = """You rewrite camera instructions for a video re-shooting system.
Original instruction: "{text}"
Rewrite it with DIFFERENT wording: use synonyms for the verbs and nouns and change the word order or sentence structure.
It must keep EXACTLY the same meaning:
- the same camera motion(s) and every direction (left / right, up / down, in / out, closer / farther),
- whether the camera follows the subject and whether the subject is kept centered,
- the same subject (it must still clearly identify the same person / object; you may reword its description slightly),
- do not add, drop, strengthen or weaken any motion; do not add speed or distance words that are not in the original.
Answer with raw JSON only: {{"paraphrase": "<the rewritten instruction>", "changes": "<one short sentence: what you reworded>"}}"""

COMP_OC = {"dolly_in_look_at": ("dolly", "move closer to the subject while keeping it centered"), "crane_up": ("pedestal", "raise the camera while keeping the subject centered"),
           "crane_down": ("pedestal", "lower the camera while keeping the subject centered"), "orbit_left": ("orbit", "circle around the subject to the left, keeping it centered"),
           "orbit_right": ("orbit", "circle around the subject to the right, keeping it centered")}
COMP_FREE = {"dolly_in": ("dolly", "move the camera forward"), "dolly_out": ("dolly", "move the camera backward"), "truck_left": ("truck", "slide the camera sideways to the left"),
             "truck_right": ("truck", "slide the camera sideways to the right"), "free_pedestal_up": ("pedestal", "raise the camera"),
             "free_pedestal_down": ("pedestal", "lower the camera"), "pan_left": ("pan", "turn the view to the left"), "pan_right": ("pan", "turn the view to the right"),
             "tilt_up": ("tilt", "tip the view up"), "tilt_down": ("tilt", "tip the view down")}
COMP_PROMPT = """You write camera instructions for a video re-shooting system.
Here is an instruction written for this shot: "{text}"
Write a NEW instruction for the same shot in which the camera makes TWO moves, one after the other:
FIRST: {A}
THEN: {B}
{subj}Write one natural sentence in a similar style, and make the order explicit (for example "..., then ..."). Do not add any other camera move, speed or distance words.
Answer with raw JSON only: {{"instruction": "<the new instruction>"}}"""


def comp_pairs(names_grp):
    """세그마다 (A, B): grp 별 단일 primitive preset 중 축이 다른 두 개 (random.Random(seg) — 재현)."""
    out = {}
    for kk, g in names_grp.items():
        D = COMP_OC if g == "oc" else COMP_FREE; r = random.Random(kk); A = r.choice(sorted(D))
        B = r.choice(sorted(p for p in D if D[p][0] != D[A][0])); out[kk] = (A, B)
    return out


def vlm_para():
    cl = client(400); items = []
    for l in lines(LST("sub1000")):
        v, k = key(l); items.append(dict(key=f"{v}/{k}", text=info(v, k)["text"]))
    norm = lambda s: re.sub(r"[^a-z]+", " ", s.lower()).strip()
    def fn(x):
        r, inf = cl.chat_json(PARA_PROMPT.format(text=x["text"]), system="Answer with raw JSON only.", max_repairs=2, echo_previous=False,
                              validate=lambda p: (["paraphrase must be a string"] if not isinstance(p.get("paraphrase"), str) else
                                                  (["paraphrase is identical to the original; reword it"] if norm(p["paraphrase"]) == norm(x["text"]) else
                                                   (["paraphrase length must be within 0.5x-2x of the original"] if not 0.5 <= len(p["paraphrase"]) / max(len(x["text"]), 1) <= 2.0 else []))))
        return dict(key=x["key"], orig=x["text"], para=(r or {}).get("paraphrase"), changes=(r or {}).get("changes"), repairs=inf.get("repairs"), err=None if r else str(inf.get("errors"))[:400])
    rows = pmap(fn, items, X("vlm", "para.jsonl"))
    json.dump({kk: r["para"] for kk, r in rows.items() if r.get("para")}, open(X("vlm", "texts_para.json"), "w"), ensure_ascii=False, indent=0)
    log(f"para 성공 {sum(bool(r.get('para')) for r in rows.values())}/{len(rows)}")


def vlm_comp():
    cl = client(300); L = lines(LST("sub300")); g = {"/".join(key(l)): info(*key(l))["grp"] for l in L}; pr = comp_pairs(g); items = []
    for l in L:
        v, k = key(l); kk = f"{v}/{k}"; A, B = pr[kk]; D = COMP_OC if g[kk] == "oc" else COMP_FREE
        items.append(dict(key=kk, text=info(v, k)["text"], A=A, B=B, grp=g[kk],
                          prompt=COMP_PROMPT.format(text=info(v, k)["text"], A=D[A][1], B=D[B][1],
                                                    subj=("Refer to the subject with the same words as the instruction above.\n" if g[kk] == "oc" else
                                                          "This shot has no specific subject to follow or keep centered; do not ask to follow or center anything.\n"))))
    def fn(x):
        r, inf = cl.chat_json(x["prompt"], system="Answer with raw JSON only.", max_repairs=2, echo_previous=False,
                              validate=lambda p: ["instruction must be a string"] if not isinstance(p.get("instruction"), str) else
                              ([] if re.search(r"\b(then|after|afterwards|before|followed by|next|finally)\b", p["instruction"].lower()) else ["make the order explicit with 'then'"]))
        return dict(key=x["key"], orig=x["text"], A=x["A"], B=x["B"], grp=x["grp"], comp=(r or {}).get("instruction"), prompt=x["prompt"], repairs=inf.get("repairs"),
                    err=None if r else str(inf.get("errors"))[:400])
    rows = pmap(fn, items, X("vlm", "comp.jsonl"))
    json.dump({kk: r["comp"] for kk, r in rows.items() if r.get("comp")}, open(X("vlm", "texts_comp.json"), "w"), ensure_ascii=False, indent=0)
    log(f"comp 성공 {sum(bool(r.get('comp')) for r in rows.values())}/{len(rows)}")


def r981(name, lst, txt):   # camera_generation/pipelines/r981/run.py (VLM+MathPreset 의 preset 고르기, ms5 pm3 s42 와 같은 설정) 를 문장 교체로
    env = {"R981_PORT": str(a.port), "R981_OOL": "1", "R981_TEMP": "default", "R981_NAME": name, "R981_SEED": "42", "R981_SPLIT": lst}
    if txt:
        env["R981_TEXT"] = txt
    sh(f"r981_{name}", [PL, "-u", f"{R}/camera_generation/pipelines/r981/run.py", "acc", "--mode", "vlmvid", "--rules", "1", "--repairs", "2", "--workers", "48"], env=env, gpu=False)
    return f"{R}/tmp/r981/pred_{name}_s42.jsonl"


def RN(n):   # r981 출력 이름 (smoke 는 접미사)
    return f"r1010{n}{'smk' if a.limit else ''}"


def vlm_pick():   # (1a) 원문·바꿔 쓴 문장 · (1b) 조합 문장 (한 개 고르기)
    r981(RN("orig"), LST("sub1000"), None)
    tp = X("vlm", "texts_para.json"); tc = X("vlm", "texts_comp.json")
    if os.path.isfile(tp):
        r981(RN("para"), LST("sub1000"), tp)
    if os.path.isfile(tc):
        r981(RN("comp1"), LST("sub300"), tc)


def vocab():
    return json.load(open(f"{R}/tmp/r981/vocab.json"))["table"]


def lookup_fn(table):
    norm = lambda m: (frozenset(x.strip() for x in str(m).replace(" (keep target centered)", "").split("+")), "(keep target centered)" in str(m))
    nmap = {g: {norm(d): d for d in t} for g, t in table.items()}
    def lookup(g, m):   # r981 lookup 과 같은 규칙 (조준 표시만 다르면 목록에 있는 쪽으로)
        if m is None:
            return None
        k = norm(m); return nmap[g].get(k) or nmap[g].get((k[0], not k[1]))
    return lookup


def vlm_pickseq():   # (1b) 두 동작까지 순서대로 고르기 — r981 프롬프트 (PRIM_DEFS_V2 + RULES + 예시) + 순차 지시
    sys.path.insert(0, LC); sys.path.insert(0, DS); import models.intent_planner as IP
    R981 = _load("r981", f"{R}/camera_generation/pipelines/r981/run.py"); T = vocab(); look = lookup_fn(T); cl = client(500)
    ex = "\n".join(f'Description: "{t}"\nAnswer: {{"move": "{m}"}}' for t, m, _ in IP.JS_EXAMPLES_V2)
    texts = json.load(open(X("vlm", "texts_comp.json"))); items = []
    for kk, t in texts.items():
        v, k = kk.split("/"); items.append(dict(key=kk, v=v, text=t, grp=info(v, k)["grp"]))
    def fn(x):
        opts = sorted(T[x["grp"]]); clip = clip_of(x["v"])
        prompt = (f"{IP.PRIM_DEFS_V2}\n\n{R981.RULES}\n\nExamples (single moves):\n{ex}\n\n"
                  + ("The video above is the source video (sampled at 2 frames per second).\n" if clip else "")
                  + f'Camera move description: "{x["text"]}"\n'
                  "The description may ask for ONE move, or for TWO moves done one AFTER the other (e.g. \"X, then Y\"). "
                  "Pick the first move from the list below, and the second move only if a second move happens after the first (otherwise null).\n"
                  + "\n".join(f"- {c}" for c in opts)
                  + '\nAnswer with raw JSON only: {"reasoning": "<one short sentence>", "first": "<one item copied exactly from the list>", "second": "<one item copied exactly from the list> or null"}')
        val = lambda p: ([] if look(x["grp"], p.get("first")) else ["first must be copied exactly from the list"]) + \
                        ([] if p.get("second") in (None, "null", "") or look(x["grp"], p.get("second")) else ["second must be copied exactly from the list or null"])
        r, inf = cl.chat_json(prompt, system=IP.SYSTEM, validate=val, max_repairs=2, echo_previous=False, video=clip, video_fps=2.0 if clip else None,
                              repair_hint="Your answer was not in the list; pick items copied exactly from the list.")
        f1 = look(x["grp"], (r or {}).get("first")); s2 = (r or {}).get("second"); f2 = None if s2 in (None, "null", "") else look(x["grp"], s2)
        return dict(key=x["key"], text=x["text"], grp=x["grp"], first=T[x["grp"]].get(f1) if f1 else None, second=T[x["grp"]].get(f2) if f2 else None,
                    reasoning=(r or {}).get("reasoning"), repairs=inf.get("repairs"), err=None if r else str(inf.get("errors"))[:400])
    rows = pmap(fn, items, X("vlm", "pickseq.jsonl")); log(f"pickseq 두 동작 {sum(bool(r.get('second')) for r in rows.values())}/{len(rows)} · 실패 {sum(not r.get('first') for r in rows.values())}")


# ------------------------------------------------------------------ (2) knob
KNOB_DESC = {"dolly": "dolly = how far the camera travels forward / backward (toward / away from the subject), as a fraction of the initial camera-to-subject distance "
                      "(for shots without a subject: of the typical scene depth). Allowed 0.02 to 2.5.",
             "lateral": "lateral = how far the camera travels sideways (truck) or vertically (pedestal / crane), in the same unit as dolly. Allowed 0.02 to 2.5.",
             "sweep": "sweep = how many degrees the camera travels around the subject on its circle (orbit / arc). Allowed 2 to 180.",
             "pan": "pan = how many degrees the view turns (pan left / right or tilt up / down). Allowed 2 to 120."}
KRANGE = {"dolly": (0.02, 2.5), "lateral": (0.02, 2.5), "sweep": (2.0, 180.0), "pan": (2.0, 120.0)}
KNOB_PROMPT = """{defs}

The video above is the source video (sampled at 2 frames per second). The new camera starts at the source camera's first frame.
Camera move description: "{text}"
The planned move (already decided) is: {move}
Now decide HOW MUCH the camera moves over the shot (about 5 seconds). Set only these parameters:
{knobs}
Typical values for this move in our data: {typ}.
Use cues in the description (e.g. slightly, a little, slowly, all the way around, dramatically) and in the scene (distance to the subject, free space, subject size).
Answer with raw JSON only: {{"reasoning": "<one short sentence>", {keys}}}"""


def knob_used(x, preset):
    pb = PB(); return pb._used_knobs(dict(x, preset=preset))


def vlm_knob():
    sys.path.insert(0, LC); import models.intent_planner as IP
    MK = json.load(open(f"{R}/tmp/r943/math_knobs.json")); T = vocab(); desc = {p: d for g in T for d, p in T[g].items()}; cl = client(400); pb = PB()
    pred = {(r["v"], r["k"]): r for r in map(json.loads, open(PRED42))}; items = []
    for l in lines(LST("v6")):
        v, k = key(l); x = pb.seg(v, k); r = pred.get((v, k))
        if x is None or r is None:
            continue
        pp = r.get("pred") or ("static_look_at" if r["grp"] == "oc" else "static_hold")   # = r943 _pred_map (목록 밖 → 정지)
        for src, p in (("vlmP", pp), ("gtP", x["preset"])):
            items.append(dict(key=f"{v}/{k}|{p}", v=v, k=k, preset=p, src=src, text=r["text"]))
    items = list({x["key"]: x for x in items}.values())   # 같은 preset 이면 한 번만
    def fn(x):
        sx = seg(x["v"], x["k"]); used = knob_used(sx, x["preset"])
        if not used:
            return dict(key=x["key"], used=[], knobs={}, reasoning=None, err=None)
        mean = MK.get(x["preset"], {}).get("mean", {}); typ = ", ".join(f"{u} {mean.get(u, pb.KDEF[u]):.2f}" for u in used)
        prompt = KNOB_PROMPT.format(defs=IP.PRIM_DEFS_V2, text=x["text"], move=desc.get(x["preset"], x["preset"]), knobs="\n".join(f"- {KNOB_DESC[u]}" for u in used),
                                    typ=typ, keys=", ".join(f'"{u}": <number>' for u in used))
        clip = clip_of(x["v"])
        val = lambda p: [f"{u} must be a number" for u in used if not isinstance(p.get(u), (int, float))]
        r, inf = cl.chat_json(prompt, system=IP.SYSTEM, validate=val, max_repairs=2, echo_previous=False, video=clip, video_fps=2.0 if clip else None)
        kn = {u: float(np.clip(r[u], *KRANGE[u])) for u in used} if r else {}
        return dict(key=x["key"], used=used, knobs=kn, raw={u: (r or {}).get(u) for u in used}, typ=typ, reasoning=(r or {}).get("reasoning"), repairs=inf.get("repairs"),
                    err=None if r else str(inf.get("errors"))[:400])
    rows = pmap(fn, items, X("vlm", "knob.jsonl")); log(f"knob 행 {len(rows)} · 실패 {sum(bool(r.get('err')) for r in rows.values())}")


def st_kfit():
    """GT preset + GT knob oracle 용: test 세그마다 r943 _fit_one (쓰는 knob 만 최소제곱, 위치 /radius + rotvec) → knobs_gt_fit.json {"v/k": {knob: 값}}."""
    from concurrent.futures import ProcessPoolExecutor
    pb = PB(); items = [key(l) for l in lines(LST("v6"))]; os.makedirs(X("vlm"), exist_ok=True)
    with ProcessPoolExecutor(24) as ex:
        res = list(ex.map(pb._fit_one, items, chunksize=8))
    out = {f"{v}/{k}": r[1] for (v, k), r in zip(items, res) if r}
    json.dump(out, open(X("vlm", "knobs_gt_fit.json"), "w"), indent=0)
    log(f"kfit {len(out)}/{len(items)} (knob 있는 세그 {sum(bool(x) for x in out.values())})")


# ------------------------------------------------------------------ (3) 궤적 직접 생성
TRAJ_PROMPT = """You are a cinematographer. Plan a NEW camera path for re-shooting the video above (source video, 2 frames per second). The new shot has 49 frames (about 5 seconds), t = 0 ... 48.
Coordinates: a 3D frame attached to the source camera at its first frame: x = right, y = DOWN, z = forward (viewing direction). The new camera starts at t = 0 at position [0, 0, 0] looking along +z.
{unit}
{subject}Camera move description: "{text}"
Give the camera at keyframes t = 12, 24, 36, 48 (t = 0 is fixed at the origin; positions between keyframes are interpolated smoothly):
- "position": [x, y, z] in the unit above,
- "yaw": degrees the view has turned from the start (+ = to the right), "pitch": degrees (+ = up). These are ignored when "aim" is "subject".
"aim": "subject" re-aims the camera at the subject every frame (keeps it centered); "free" uses your yaw / pitch.
Answer with raw JSON only: {{"reasoning": "<one or two sentences>", "aim": "subject" | "free", "keyframes": [{{"t": 12, "position": [x, y, z], "yaw": 0, "pitch": 0}}, {{"t": 24, ...}}, {{"t": 36, ...}}, {{"t": 48, ...}}]}}"""
KT = [12, 24, 36, 48]


def traj_inputs(v, k):
    """(정규화 길이 u, 문장용 subject 블록). oc: u = 첫 프레임 subject 중심 거리 d0, subject 중심 t=0,12,24,36,48 · 첫 프레임 OBB 반지름 (/d0)
    free: u = scene scale S (avg_scale_context_first_cam; 없으면 avg_scale)."""
    pb = PB(); x = seg(v, k); oc = x["grp"] == "oc" and x["p"] is not None and np.linalg.norm(x["p"][0]) > 1e-6
    if not oc:
        u = float(x["S"] or x["s"]); return x, u, False, ("Unit: 1 = the typical depth of the scene in front of the camera.\n", "")
    u = float(np.linalg.norm(x["p"][0])); pts = {t: (x["p"][t] / u).round(2).tolist() for t in [0] + KT}
    ext = ""
    try:
        z = np.load(f"{C6}/dynpose/{v}/da3/subject_box_oc.npz", allow_pickle=True); i = [str(q) for q in z["keys"]].index(k)
        if bool(z["valid"][i]):
            ext = f"Subject box half-sizes at t=0 (along its own axes): {(np.linalg.norm(z['axes_world'][i][0], axis=1) / u).round(2).tolist()}.\n"
    except Exception:
        pass
    sub = ("Subject (the person / object named in the description) center at t = " + ", ".join(f"{t}: {p}" for t, p in pts.items()) + ".\n" + ext)
    return x, u, True, ("Unit: 1 = the distance from the camera to the subject at t = 0.\n", sub)


def vlm_traj():
    sys.path.insert(0, LC); import models.intent_planner as IP
    cl = client(800); items = []
    for l in lines(LST("sub1000")):
        v, k = key(l); items.append(dict(key=f"{v}/{k}", v=v, k=k, text=info(v, k)["text"]))
    def val(p):
        e = [] if p.get("aim") in ("subject", "free") else ["aim must be subject or free"]
        kf = p.get("keyframes")
        if not isinstance(kf, list) or sorted(int(q.get("t", -1)) for q in kf if isinstance(q, dict)) != KT:
            return e + ["keyframes must be 4 items with t = 12, 24, 36, 48"]
        for q in kf:
            ps = q.get("position")
            if not (isinstance(ps, list) and len(ps) == 3 and all(isinstance(c, (int, float)) and abs(c) <= 20 for c in ps)):
                e.append(f"keyframe t={q.get('t')} position must be 3 numbers within +-20")
            if p.get("aim") == "free" and not all(isinstance(q.get(c), (int, float)) for c in ("yaw", "pitch")):
                e.append(f"keyframe t={q.get('t')} needs numeric yaw and pitch")
        return e
    def fn(x):
        sx, u, oc, (unit, sub) = traj_inputs(x["v"], x["k"]); clip = clip_of(x["v"])
        r, inf = cl.chat_json(TRAJ_PROMPT.format(unit=unit, subject=sub, text=x["text"]), system=IP.SYSTEM, validate=val, max_repairs=2, echo_previous=False,
                              video=clip, video_fps=2.0 if clip else None)
        return dict(key=x["key"], oc=oc, unit=u, aim=(r or {}).get("aim"), keyframes=(r or {}).get("keyframes"), reasoning=(r or {}).get("reasoning"),
                    repairs=inf.get("repairs"), err=None if r else str(inf.get("errors"))[:400])
    rows = pmap(fn, items, X("vlm", "traj.jsonl")); log(f"traj 실패 {sum(bool(r.get('err')) for r in rows.values())}/{len(rows)}")


def traj_P(v, k, row):
    """키프레임 → 49 프레임 OpenCV c2w (첫 = I). 위치 = CubicSpline (natural, 매듭 t=0,12,24,36,48), 회전 = aim subject 면 프레임마다 look_at (첫 = I, make_P 와 같은 규약)
    · free 면 키프레임 Ry(yaw)·Rx(pitch) 를 Slerp. 실패 행 → 정지 카메라 (fail 로 셈)."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation as Rot, Slerp
    pb = PB(); sx, u, oc, _ = traj_inputs(v, k); P = np.tile(np.eye(4), (49, 1, 1))
    if not row or not row.get("keyframes"):
        return P, False
    kf = sorted(row["keyframes"], key=lambda q: int(q["t"])); ts = [0] + KT
    pos = np.array([[0, 0, 0]] + [q["position"] for q in kf], np.float64) * u
    c = CubicSpline(ts, pos, bc_type="natural")(np.arange(49)); P[:, :3, 3] = c
    if row.get("aim") == "subject" and oc:
        for t in range(1, 49):
            P[t, :3, :3] = pb.look_at(c[t], sx["p"][t])
    else:
        rots = Rot.from_euler("YX", [[0, 0]] + [[float(q.get("yaw", 0)), float(q.get("pitch", 0))] for q in kf], degrees=True)   # OpenCV (y 아래): Ry(+) = 시선 +x (오른쪽), Rx(+) = 시선 −y (위)
        P[:, :3, :3] = Slerp(ts, rots)(np.arange(49)).as_matrix()
    return P, True


# ------------------------------------------------------------------ (4) 검색
def st_retr():
    """umT5 학습 캐시 (text_len128_vlmfin.pt: by_text → 행, emb[offsets:offsets+lens]) 평균 풀링 · L2 정규화 → test 문장마다 같은 grp 의 v6 train 세그 cos 최근접.
    궤적 = train GT (target_poses, 첫 = I) 의 이동 × S_test / S_train (avg_scale_context_first_cam), 회전 그대로. k=5 = 정규화 이동 평균 + 프레임별 Rotation.mean."""
    import torch
    from scipy.spatial.transform import Rotation as Rot
    pb = PB(); c = torch.load(UMT5, map_location="cpu", weights_only=False, mmap=True); bt = c["by_text"]
    tr = [key(l) for l in lines(TR6)]; te = [key(l) for l in lines(LST("v6"))]
    if a.limit:
        tr = tr[:: max(1, len(tr) // 3000)]
    T = {}
    for v, k in tr + te:
        try:
            i = info(v, k); T[(v, k)] = (i["text"], i["grp"])
        except Exception:
            pass
    rows = sorted({bt[t] for t, _ in T.values() if t in bt}); E = {}
    for j in range(0, len(rows), 2048):
        for r in rows[j: j + 2048]:
            o, n = int(c["offsets"][r]), int(c["lens"][r]); E[r] = c["emb"][o: o + n].float().mean(0)
        if j % 20480 == 0:
            log(f"retr 풀링 {j}/{len(rows)}")
    def emb(vk):
        t = T.get(vk, (None,))[0]; return E.get(bt.get(t)) if t else None
    trk = [vk for vk in tr if emb(vk) is not None]; M = torch.nn.functional.normalize(torch.stack([emb(vk) for vk in trk]), dim=1); G = np.array([T[vk][1] for vk in trk])
    S = lambda x: float(x["S"] or x["s"])
    mats = {1: {}, 5: {}}; meta = {}; miss = collections.Counter()
    for v, k in te:
        e = emb((v, k)); x = pb.seg(v, k)
        if e is None or x is None:
            miss["no_emb_or_seg"] += 1; continue
        sim = (M @ torch.nn.functional.normalize(e, dim=0)).numpy(); sim[G != T[(v, k)][1]] = -9
        cand = []
        for j in np.argsort(-sim):
            y = pb.seg(*trk[j])
            if y is None or np.abs(y["c2w"]).max() > 1e2 or y["c2w"].shape[0] != 49:
                continue
            cand.append((trk[j], float(sim[j]), y))
            if len(cand) == 5:
                break
        if not cand:
            miss["no_cand"] += 1; continue
        tn = np.stack([y["c2w"][:, :3, 3] / S(y) for _, _, y in cand]) * S(x)
        rs = [Rot.from_matrix(y["c2w"][:, :3, :3]) for _, _, y in cand]
        for kk in (1, 5):
            P = np.tile(np.eye(4), (49, 1, 1)); P[:, :3, 3] = tn[:kk].mean(0)
            P[:, :3, :3] = rs[0].as_matrix() if kk == 1 else np.stack([Rot.concatenate([r[t] for r in rs]).mean().as_matrix() for t in range(49)])
            mats[kk][nm(v, k)] = P
        meta[f"{v}/{k}"] = dict(nn=[f"{vk[0]}/{vk[1]}" for vk, _, _ in cand], sim=[round(s, 4) for _, s, _ in cand], nn_preset=[y["preset"] for _, _, y in cand], gt=x["preset"])
    for kk in (1, 5):
        log(f"retr k{kk} → {write_eval(ARMS()[f'retr_k{kk}']['ev'], mats[kk])} 세그")
    os.makedirs(X("vlm"), exist_ok=True); json.dump(meta, open(X("vlm", "retr_nn.json"), "w"), indent=0)
    log(f"retr miss {dict(miss)} · top1 preset = GT {np.mean([m['nn_preset'][0] == m['gt'] for m in meta.values()]):.4f} (n {len(meta)})")


# ------------------------------------------------------------------ arm 등록부
def ARMS():
    E = X("ev"); r943 = f"{R}/tmp/r943/eval"; s = "_smk" if a.limit else ""
    return {   # name: ev 폴더 · 세그 목록 · 실험
        "rob_ours_orig": dict(ev=f"{E}/rob_ours_orig", lst="sub1000", exp="rob"), "rob_ours_para": dict(ev=f"{E}/rob_ours_para", lst="sub1000", exp="rob"),
        "rob_pm3_orig": dict(ev=f"{r943}/PresetMath3_r1010orig{s}", lst="sub1000", exp="rob"), "rob_pm3_para": dict(ev=f"{r943}/PresetMath3_r1010para{s}", lst="sub1000", exp="rob"),
        "comp_ours": dict(ev=f"{E}/comp_ours", lst="sub300", exp="comp"), "comp_pm3one": dict(ev=f"{r943}/PresetMath3_r1010comp1{s}", lst="sub300", exp="comp"),
        "comp_pm3seq": dict(ev=f"{E}/comp_pm3seq", lst="sub300", exp="comp"), "comp_oracleseq": dict(ev=f"{E}/comp_oracleseq", lst="sub300", exp="comp"),
        "knob_gtP_meanK": dict(ev=f"{E}/knob_gtP_meanK", lst="v6", exp="knob"),   # = r943 PresetMath3_oracle 링크 (smoke 는 부분)
        "knob_vlmP_vlmK": dict(ev=f"{r943}/PresetMath3_r1010_vlmP_vlmK{s}", lst="v6", exp="knob"), "knob_gtP_gtK": dict(ev=f"{r943}/PresetMath3_r1010_gtP_gtK{s}", lst="v6", exp="knob"),
        "knob_gtP_vlmK": dict(ev=f"{r943}/PresetMath3_r1010_gtP_vlmK{s}", lst="v6", exp="knob"),
        "traj_vlm": dict(ev=f"{E}/traj_vlm", lst="sub1000", exp="traj"),
        "retr_k1": dict(ev=f"{E}/retr_k1", lst="v6", exp="retr"), "retr_k5": dict(ev=f"{E}/retr_k5", lst="v6", exp="retr"),
        "retr_k1_sub": dict(ev=f"{E}/retr_k1_sub", lst="sub1000", exp="traj"), "retr_k5_sub": dict(ev=f"{E}/retr_k5_sub", lst="sub1000", exp="traj"),
    }


def names_of(lst):
    return [nm(*key(l)) for l in lines(LST(lst))]


# ------------------------------------------------------------------ gen (CPU): VLM 출력 → eval 폴더
def mgen(pm, pred=None, kseg=None, lst="v6"):   # r943 mgen (PresetMath3 = knob 모드, 기본판) — ms5 infer_pm3 와 같은 env
    env = {"R943_MODE": "knob", "R943_PM": pm, "R943_TEST_LIST": LST(lst)}
    if pred:
        env["R943_PRED"] = pred
    if kseg:
        env["R943_KNOB_SEG"] = kseg
    sh(f"mgen_{pm}", [PV, "-u", "camera_generation/pipelines/r943/preset_baseline.py", "mgen"], env=env, gpu=False)


def seq_P(x, A, B, MK):
    """두 동작 순차: A 를 make_P (preset 평균 knob) 로 49 프레임 → 25 장 (짝수 프레임) = 0..24, 그 끝 카메라 기준으로 subject 궤적 (24..48 → 49 보간) 을 옮겨
    B 를 make_P → 25 장 = 24..48 (끝 카메라에 이어 붙임). B 가 None 이면 A 한 개 49 프레임."""
    pb = PB(); sys.path.insert(0, DS); from lbm.presets import PRESETS
    def one(xx, p):
        aim = PRESETS[p][1] if p in PRESETS else ("look_at" if "look_at" in p or "crane" in p else "free"); y = dict(xx, preset=p, aim=aim)
        rad = pb._radius(y); return pb.make_P(y, pb._ctx(rad, MK.get(p, {}).get("mean") or {}))
    PA = one(x, A)
    if not B:
        return PA
    idx = np.arange(0, 49, 2); out = np.tile(np.eye(4), (49, 1, 1)); out[:25] = PA[idx]; E = out[24]
    y = dict(x)
    if x["p"] is not None:
        ph = np.stack([np.interp(np.linspace(24, 48, 49), np.arange(49), x["p"][:, j]) for j in range(3)], 1)
        y["p"] = (np.linalg.inv(E) @ np.c_[ph, np.ones(49)].T).T[:, :3]
    PB_ = one(y, B); out[24:] = E[None] @ PB_[idx]; return out


def st_gen():
    A = ARMS(); MK = json.load(open(f"{R}/tmp/r943/math_knobs.json")); pb = PB(); done = []
    # (1a)(1b) VLM+MathPreset: r981 예측 → mgen
    for arm, n, lst in (("rob_pm3_orig", "orig", "sub1000"), ("rob_pm3_para", "para", "sub1000"), ("comp_pm3one", "comp1", "sub300")):
        f = f"{R}/tmp/r981/pred_{RN(n)}_s42.jsonl"
        if os.path.isfile(f):
            mgen(os.path.basename(A[arm]["ev"]), pred=f, lst=lst); done.append(arm)
    # (1b) 순차 (예측 · 정답)
    tc = X("vlm", "texts_comp.json")
    if os.path.isfile(X("vlm", "comp.jsonl")):
        comp = {r["key"]: r for r in map(json.loads, open(X("vlm", "comp.jsonl")))}; cap = {nm(*kk.split("/")): r["comp"] for kk, r in comp.items() if r.get("comp")}
        seq = {r["key"]: r for r in map(json.loads, open(X("vlm", "pickseq.jsonl")))} if os.path.isfile(X("vlm", "pickseq.jsonl")) else {}
        mo, ms = {}, {}
        for kk, r in comp.items():
            if not r.get("comp"):
                continue
            v, k = kk.split("/"); x = pb.seg(v, k)
            if x is None:
                continue
            mo[nm(v, k)] = seq_P(x, r["A"], r["B"], MK)
            s = seq.get(kk)
            if s is not None:
                f1 = s.get("first") or ("static_look_at" if x["grp"] == "oc" else "static_hold"); ms[nm(v, k)] = seq_P(x, f1, s.get("second"), MK)
        log(f"oracleseq {write_eval(A['comp_oracleseq']['ev'], mo, caption=cap)} · pm3seq {write_eval(A['comp_pm3seq']['ev'], ms, caption=cap) if ms else 0}"); done += ["comp_oracleseq", "comp_pm3seq"]
    # (2) knob
    if not os.path.isfile(f"{A['knob_gtP_meanK']['ev']}/test_valid.txt"):
        log(f"knob_gtP_meanK = PresetMath3_oracle 링크 {link_eval(f'{R}/tmp/r943/eval/PresetMath3_oracle', A['knob_gtP_meanK']['ev'], names_of('v6'))}")
    if os.path.isfile(X("vlm", "knobs_gt_fit.json")):
        mgen(os.path.basename(A["knob_gtP_gtK"]["ev"]), kseg=X("vlm", "knobs_gt_fit.json")); done.append("knob_gtP_gtK")
    if os.path.isfile(X("vlm", "knob.jsonl")):
        kr = {r["key"]: r for r in map(json.loads, open(X("vlm", "knob.jsonl")))}; pred = {(r["v"], r["k"]): r for r in map(json.loads, open(PRED42))}; kv, kg = {}, {}
        for l in lines(LST("v6")):
            v, k = key(l); x = pb.seg(v, k); r = pred.get((v, k))
            if x is None or r is None:
                continue
            pp = r.get("pred") or ("static_look_at" if r["grp"] == "oc" else "static_hold")
            kv[f"{v}/{k}"] = (kr.get(f"{v}/{k}|{pp}") or {}).get("knobs") or {}; kg[f"{v}/{k}"] = (kr.get(f"{v}/{k}|{x['preset']}") or {}).get("knobs") or {}
        json.dump(kv, open(X("vlm", "knobs_vlm_vlmP.json"), "w")); json.dump(kg, open(X("vlm", "knobs_vlm_gtP.json"), "w"))
        mgen(os.path.basename(A["knob_vlmP_vlmK"]["ev"]), pred=PRED42, kseg=X("vlm", "knobs_vlm_vlmP.json")); mgen(os.path.basename(A["knob_gtP_vlmK"]["ev"]), kseg=X("vlm", "knobs_vlm_gtP.json"))
        done += ["knob_vlmP_vlmK", "knob_gtP_vlmK"]
    # (3) traj
    if os.path.isfile(X("vlm", "traj.jsonl")):
        tr = {r["key"]: r for r in map(json.loads, open(X("vlm", "traj.jsonl")))}; mats = {}; fail = 0
        for l in lines(LST("sub1000")):
            v, k = key(l); P, ok = traj_P(v, k, tr.get(f"{v}/{k}")); mats[nm(v, k)] = P; fail += not ok
        log(f"traj_vlm {write_eval(A['traj_vlm']['ev'], mats)} 세그 (VLM 실패 → 정지 {fail})"); done.append("traj_vlm")
    # (4) 검색 부분집합 링크
    for kk in (1, 5):
        if os.path.isfile(f"{A[f'retr_k{kk}']['ev']}/test_valid.txt"):
            link_eval(A[f"retr_k{kk}"]["ev"], A[f"retr_k{kk}_sub"]["ev"], names_of("sub1000")); done.append(f"retr_k{kk}_sub")
    log(f"gen {done}")


# ------------------------------------------------------------------ Ours (GPU): 문장만 교체
def st_ours():
    """Ours = OURS42 의 eval_meta argv 그대로 (ckpt last · seed 42) + --noise-per-entry (세그별 x_T 고정 → 원문·바꿔 쓰기·조합이 같은 noise) · --batch-size 32 · test_seg_list = 부분집합.
    문장 교체 = EVAL_TEXT_OVERRIDE (eval_testset [R1010] 분기, umT5 는 즉석 계산 — 이 run 은 Molmo2 (peav_layer null) 를 안 쓰므로 다른 캐시 재생성 불필요).
    채점용 caption: rob 는 원문 caption (궤적 차이만 보이게), 입력 문장은 <name>_caption_input.json 으로 남긴다."""
    meta = json.load(open(f"{OURS42}/eval_meta.json")); A = ARMS(); ensure_gpu(48)
    jobs = [("rob_ours_orig", "sub1000", None), ("rob_ours_para", "sub1000", X("vlm", "texts_para.json")), ("comp_ours", "sub300", X("vlm", "texts_comp.json"))]
    if a.arm:
        jobs = [j for j in jobs if j[0] in a.arm.split(",")]
    for arm, lst, tf in jobs:
        d = A[arm]["ev"]
        if os.path.isfile(f"{d}/test_valid.txt"):
            log(f"{arm} 있음 → 건너뜀"); continue
        if tf and not os.path.isfile(tf):
            log(f"{arm}: {tf} 없음 → 건너뜀"); continue
        sl = LST(lst); env = {}
        if tf:
            ov = {nm(*kk.split("/")): t for kk, t in json.load(open(tf)).items()}; of = X("lists", f"ovr_{arm}.json"); json.dump(ov, open(of, "w"), ensure_ascii=False)
            env["EVAL_TEXT_OVERRIDE"] = of
            if arm == "comp_ours":   # 조합은 문장이 생긴 세그만
                sl = X("lists", "sub300_comp.txt"); open(sl, "w").write("\n".join(l for l in lines(LST(lst)) if nm(*key(l)) in ov) + "\n")
        argv = list(meta["argv"][1:])
        def setv(flag, val):
            argv[argv.index(flag) + 1] = val
        setv("--sample-seed", "42"); setv("--out", d); setv("--gpu", a.gpu)
        argv = [x if not x.startswith("test_seg_list=") else f"test_seg_list={sl}" for x in argv] + ["--batch-size", "32", "--noise-per-entry"]
        sh(f"ours_{arm}", [PL, "-u", "scripts/eval_testset.py", *argv], cwd=LC, env=env, gpu=False)
        n = 0
        for f in glob.glob(f"{d}/test/*_caption.json"):
            b = os.path.basename(f)[: -len("_caption.json")]
            os.replace(f, f"{d}/test/{b}_caption_input.json")
            if arm.startswith("rob_"):
                json.dump(json.load(open(f"{OURS42}/test/{b}_caption.json")), open(f, "w"))
            else:
                json.dump(json.load(open(f"{d}/test/{b}_caption_input.json")), open(f, "w"))
            n += 1
        ns = sorted(os.path.basename(x)[: -len("_transforms_pred.json")] for x in glob.glob(f"{d}/test/*_transforms_pred.json"))
        open(f"{d}/test_valid.txt", "w").write("\n".join(ns) + "\n"); log(f"{arm} {len(ns)} 세그 · caption {n}")


# ------------------------------------------------------------------ 채점 (ms5 st_score 와 같은 세 단계) · SiF visible
def SB(arm):
    return X("arms", arm)


def tagname(arm):
    return f"r1010{'smk' if a.limit else ''}_{arm}"


def st_score():
    arm = a.arm; e = ARMS()[arm]["ev"]; b = SB(arm); os.makedirs(b, exist_ok=True); L = f"r1010_{arm}"; ensure_gpu(14)
    sh(f"score_{arm}", [PV, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", L, "--arms", f"{L}@vlm={e}", "--score_work", f"{b}/score", "--res", f"{b}/res",
                        "--stages", "split,clatr,scene,table", "--ckpts", "v6vlm", "--sif", "0", "--mesh", "0", "--clatr_full", "0", "--coll", "esdf", "--gpu", a.gpu,
                        "--scene_workers", "6"], gpu=False)
    af = f"{b}/arms_box.txt"; open(af, "w").write(f"{L}@vlm={e}\n")
    sh(f"boxsif_{arm}", [PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", OC, "--out", f"{b}/boxsif", "--workers", "16"], cwd=DS, gpu=False)
    sh(f"tagclatr_{arm}", [PL, "tagclatr.py", "--arms", f"{tagname(arm)}={e}", "--texts", "tag", "--gpu", a.gpu], cwd=f"{R}/tmp/r931", gpu=False)


def st_inview():   # SiF visible = ms5 st_inview 와 같은 호출 (subject-centric = OC ∩ 이 arm 세그), 조각 part/nparts
    arm = a.arm; e = ARMS()[arm]["ev"]
    if not os.path.isfile(f"{e}/test_valid.txt"):
        log(f"inview eval 폴더 없음 {e}"); raise SystemExit(4)
    ensure_gpu(30); have = set(lines(f"{e}/test_valid.txt")); ents = [x for x in open(OC).read().split() if x in have]
    ch = X("inview", arm, f"ents_p{a.part}of{a.nparts}.txt"); os.makedirs(os.path.dirname(ch), exist_ok=True); open(ch, "w").write("\n".join(ents[a.part:: a.nparts]) + "\n")
    sh(f"inview_{arm}_p{a.part}", [PV, "-u", "eval/subject_inview.py", "--arm", f"r1010_{arm}={e}", "--ref_eval_dir", OURS42, "--entries", ch,
                                   "--out", X("inview", arm, f"c{a.part}"), "--gpu", a.gpu, "--workers", "2", "--threads", "4"], cwd=DS, env={"OMP_NUM_THREADS": "4"}, gpu=False)


# ------------------------------------------------------------------ (1b) 조합 지표
def half_desc(C, p, s0, s1, scale):
    """반 궤적 [s0, s1] 의 축별 부호 있는 값 (첫 카메라 좌표, OpenCV y 아래, up = −y). oc (p 있음): 반 시작 subject 위치 p[s0] (고정) 에 대한 카메라 벡터 기준 (비-track preset 이 p0 기준으로 만들어지는 것과 같은 규약) — dolly = −Δ거리/r0 (+ = 다가감),
    orbit = 수평 방위각 변화 (도), pedestal = Δ높이/r0 (+ = 위). free: 이동을 반 시작 카메라 축으로 /S — dolly = +z, truck = +x, pedestal = −y. 회전: 반 시작 대비 yaw·pitch (도)."""
    from scipy.spatial.transform import Rotation as Rot
    UP = np.array([0.0, -1.0, 0.0]); cs, ce = C[s0, :3, 3], C[s1, :3, 3]; Rs = C[s0, :3, :3]; d = {}
    if p is not None:
        vs, ve = cs - p[s0], ce - p[s0]; r0 = max(np.linalg.norm(vs), 1e-6)
        d["dolly"] = -(np.linalg.norm(ve) - np.linalg.norm(vs)) / r0
        hs, he = vs - (vs @ UP) * UP, ve - (ve @ UP) * UP
        d["orbit"] = float(np.degrees(np.arctan2(UP @ np.cross(hs, he), hs @ he)))
        d["pedestal"] = float((ve - vs) @ UP) / r0
        dd = (Rs.T @ (ce - cs)) / r0; d["truck"] = float(dd[0])
    else:
        dd = Rs.T @ (ce - cs) / max(scale, 1e-6); d["dolly"], d["truck"], d["pedestal"] = float(dd[2]), float(dd[0]), float(-dd[1])
    Rr = Rs.T @ C[s1, :3, :3]; zf = Rr[:, 2]
    d["pan"] = float(np.degrees(np.arctan2(zf[0], zf[2]))); d["tilt"] = float(np.degrees(np.arctan2(-zf[1], np.hypot(zf[0], zf[2]))))
    return d


MOVE_AX = {"dolly_in": ("dolly", 1), "dolly_out": ("dolly", -1), "orbit_left": ("orbit", 1), "orbit_right": ("orbit", -1), "pedestal_up": ("pedestal", 1),
           "pedestal_down": ("pedestal", -1), "truck_left": ("truck", -1), "truck_right": ("truck", 1), "pan_left": ("pan", -1), "pan_right": ("pan", 1),
           "tilt_up": ("tilt", 1), "tilt_down": ("tilt", -1)}   # orbit 부호는 calib 에서 GT 중앙값으로 다시 맞춤 (sign_fix)
P2M = {"dolly_in_look_at": "dolly_in", "crane_up": "pedestal_up", "crane_down": "pedestal_down", "orbit_left": "orbit_left", "orbit_right": "orbit_right",
       "dolly_in": "dolly_in", "dolly_out": "dolly_out", "truck_left": "truck_left", "truck_right": "truck_right", "free_pedestal_up": "pedestal_up",
       "free_pedestal_down": "pedestal_down", "pan_left": "pan_left", "pan_right": "pan_right", "tilt_up": "tilt_up", "tilt_down": "tilt_down"}


def calib():
    """v6 train GT 의 단일 primitive 세그 (P2M 의 preset, track 없음) 앞·뒤 절반에서 축별 문턱: 양성 = 그 동작 preset 의 절반 값 × 부호,
    음성 = 같은 grp 의 다른 축 preset 절반. 균형 정확도 최대 문턱. 부호는 양성 중앙값이 + 가 되게 (sign_fix). → calib.json"""
    f = f"{X0}/vlm/comp_calib.json"   # smoke 도 본 calib 를 같이 쓴다 (v6 train GT 만 읽으므로 같은 값)
    if os.path.isfile(f):
        return json.load(open(f))
    pb = PB(); vals = collections.defaultdict(list); rng = random.Random(0); L = lines(TR6); rng.shuffle(L); cnt = collections.Counter()
    for l in L:
        v, k = key(l)
        try:
            x = pb.seg(v, k)
        except Exception:
            continue
        if x is None or x["preset"] not in P2M or np.abs(x["c2w"]).max() > 1e2 or cnt[x["preset"]] >= 150:
            continue
        p = x["p"] if x["grp"] == "oc" else None
        if x["grp"] == "oc" and p is None:
            continue
        cnt[x["preset"]] += 1
        for s0, s1 in ((0, 24), (24, 48)):
            vals[(x["grp"], x["preset"])].append(half_desc(x["c2w"], p, s0, s1, float(x["S"] or x["s"])))
    out = {}
    for g in ("oc", "free"):
        ps = [p for (gg, p) in vals if gg == g]
        for m in sorted({P2M[p] for p in ps}):
            ax, sg = MOVE_AX[m]; pos = [d[ax] * sg for p in ps if P2M[p] == m for d in vals[(g, p)]]
            neg = [d[ax] * sg for p in ps if MOVE_AX[P2M[p]][0] != ax for d in vals[(g, p)]]
            fix = 1 if np.median(pos) >= 0 else -1; pos = [z * fix for z in pos]; neg = [z * fix for z in neg]
            best = max(((0.5 * (np.mean(np.array(pos) >= t) + np.mean(np.array(neg) < t)), t) for t in np.quantile(pos, np.linspace(0.02, 0.6, 30))), key=lambda z: z[0])
            out[f"{g}:{m}"] = dict(axis=ax, sign=sg * fix, thr=float(best[1]), bal_acc=float(best[0]), n_pos=len(pos), n_neg=len(neg), pos_median=float(np.median(pos)))
    os.makedirs(os.path.dirname(f), exist_ok=True); json.dump(out, open(f, "w"), indent=1); log(f"calib {len(out)} 동작 · 세그 {sum(cnt.values())}"); return out


def hit(cal, g, m, d):
    c = cal[f"{g}:{m}"]; return d[c["axis"]] * c["sign"] >= c["thr"]


def st_compmetric():
    """조합 성공 = A 가 앞 절반 (0–24) 에서 · B 가 뒤 절반 (24–48) 에서 각각 문턱을 넘음. 뒤바뀜 = B 앞 · A 뒤 (성공 아님). arm 별 → comp_metric.csv"""
    cal = calib(); pb = PB(); A = ARMS(); comp = {r["key"]: r for r in map(json.loads, open(X("vlm", "comp.jsonl")))}; rows = []; per = []
    for arm in ("comp_ours", "comp_pm3one", "comp_pm3seq", "comp_oracleseq"):
        d = A[arm]["ev"]; c = collections.Counter(); n = 0
        for kk, r in comp.items():
            v, k = kk.split("/"); f = f"{d}/test/{nm(v, k)}_transforms_pred.json"
            if not r.get("comp") or not os.path.isfile(f):
                continue
            x = pb.seg(v, k); C = read_pred(f); p = x["p"] if r["grp"] == "oc" else None; sc = float(x["S"] or x["s"])
            h1, h2 = half_desc(C, p, 0, 24, sc), half_desc(C, p, 24, 48, sc); mA, mB = P2M[r["A"]], P2M[r["B"]]
            a1, b2, b1, a2 = hit(cal, r["grp"], mA, h1), hit(cal, r["grp"], mB, h2), hit(cal, r["grp"], mB, h1), hit(cal, r["grp"], mA, h2)
            n += 1; c["A_first"] += a1; c["B_second"] += b2; c["success"] += a1 and b2; c["swapped"] += b1 and a2 and not (a1 and b2); c["A_any"] += a1 or a2; c["B_any"] += b1 or b2
            c[f"success_{r['grp']}"] += a1 and b2; c[f"n_{r['grp']}"] += 1
            per.append(dict(arm=arm, key=kk, grp=r["grp"], A=mA, B=mB, A_first=int(a1), B_second=int(b2), B_first=int(b1), A_second=int(a2), **{f"h1_{q}": round(z, 4) for q, z in h1.items()}, **{f"h2_{q}": round(z, 4) for q, z in h2.items()}))
        rows.append(dict(arm=arm, n=n, success=c["success"] / max(n, 1), A_first=c["A_first"] / max(n, 1), B_second=c["B_second"] / max(n, 1), swapped=c["swapped"] / max(n, 1),
                         A_any=c["A_any"] / max(n, 1), B_any=c["B_any"] / max(n, 1), success_oc=c["success_oc"] / max(c["n_oc"], 1), n_oc=c["n_oc"],
                         success_free=c["success_free"] / max(c["n_free"], 1), n_free=c["n_free"]))
        log(f"compmetric {rows[-1]}")
    os.makedirs(X("res"), exist_ok=True)
    for fn, rs in (("comp_metric.csv", rows), ("comp_metric_per_entry.csv", per)):
        if rs:
            with open(X("res", fn), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)


# ------------------------------------------------------------------ (5) judge
JUDGE_ARMS = ["rob_ours_orig", "rob_pm3_orig", "traj_vlm", "retr_k1_sub"]   # + GT 열 (렌더 기본)
JUDGE_PROMPT = """A director asked for this camera move: "{text}"
The video shows two panels side by side: LEFT = the original source video (for reference only), RIGHT = a new camera path re-shooting the same moment,
rendered from a 3D reconstruction (holes, blur and black regions are expected - ignore rendering artifacts; judge only the camera motion and framing of the RIGHT panel).
Score how well the RIGHT panel's camera motion follows the requested move (direction, which subject it stays on / keeps centered, kind of motion, and amount) from 1 (not at all) to 10 (perfectly).
Answer with raw JSON only: {{"reasoning": "<one or two sentences>", "score": <integer 1-10>}}"""
US_PROMPT = """A director asked for this camera move: "{text}"
The video shows {n} candidate camera paths side by side, numbered 1 to {n} from LEFT to RIGHT, all re-shooting the same moment from a 3D reconstruction
(holes, blur and black regions are expected - ignore rendering artifacts; judge only camera motion and framing).
Which candidate best follows the requested camera move? Also score every candidate from 1 (not at all) to 10 (perfectly).
Answer with raw JSON only: {{"reasoning": "<one or two sentences>", "best": <candidate number>, "scores": [<{n} integers, candidate 1 first>]}}"""


def st_render():   # sub200 depth warp: SOURCE | GT | JUDGE_ARMS (r556 render 와 같은 render_pred_depth_warp 인자, v6 = v5nd 그래프)
    A = ARMS(); by = collections.defaultdict(list)
    for l in lines(LST("sub200")):
        v, k = key(l); by[v].append(k)
    evs = sum([["--eval_dir", f"{arm}={A[arm]['ev']}"] for arm in JUDGE_ARMS], []); os.makedirs(X("warp"), exist_ok=True); os.makedirs(X("logs"), exist_ok=True); n = 0; ensure_gpu(26)
    for v, ks in sorted(by.items()):
        if all(os.path.isfile(X("warp", f"dynpose_{v}_{k}__warp.mp4")) for k in ks):
            continue
        rc = subprocess.call([PV, "viz/render_pred_depth_warp.py", "--video", v, *evs, "--entries", *ks, "--out_dir", X("warp"), "--corpus_root", C6, "--name_prefix", "dynpose",
                              "--cloud_root", f"{DS}/out_dynpose_v5nd", "--eval_data", "/data1/cympyc1785/data/DynPose-100K", "--cloud_source", "memory", "--no_labels", "--no_reel"],
                             cwd=DS, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu}, stdout=open(X("logs", "render.log"), "a"), stderr=subprocess.STDOUT)
        n += 1
        if rc:
            log(f"render {v} rc={rc}")
    log(f"render {n} 영상 · mp4 {len(glob.glob(X('warp', '*__warp.mp4')))}")


def panels(f, ncol, gap=4):
    import imageio.v2 as iio
    F = [x for x in iio.get_reader(f)]; W = (F[0].shape[1] - gap * (ncol - 1)) // ncol
    return F, W, (lambda x, c: x[:, c * (W + gap): c * (W + gap) + W])


def vlm_judge():
    import imageio.v2 as iio
    cl = client(500); A = ARMS(); cols = ["SOURCE", "GT"] + JUDGE_ARMS; os.makedirs(X("judge"), exist_ok=True); items = []
    # (a) user study blind10: 4 칸 그대로 → best + 점수 (사람 투표와 비교)
    TI = json.load(open(f"{US}/text_inputs.json"))["items"]; HV = json.load(open(f"{US}/result_20261101_n5.json"))["per_question"]
    def us(qid):
        it = TI[qid]; F = [x for x in iio.get_reader(f"{US}/{it['blind_video']}")]; f = X("judge", f"us_{qid}.mp4")
        if not os.path.isfile(f):
            iio.mimwrite(f, F[::3], fps=4, codec="libx264", quality=8, macro_block_size=1)
        n = len(it["order_left_to_right"])
        r, inf = cl.chat_json(US_PROMPT.format(text=it["camera_text"], n=n), system="Answer with raw JSON only.", max_repairs=2, echo_previous=False, video=f, video_fps=4.0,
                              validate=lambda p: [] if isinstance(p.get("best"), int) and 1 <= p["best"] <= n and isinstance(p.get("scores"), list) and len(p["scores"]) == n else ["best 1..n and n scores"])
        return dict(key=f"us_{qid}", q=qid, order=it["order_left_to_right"], human=HV.get(qid), best=(r or {}).get("best"), scores=(r or {}).get("scores"),
                    reasoning=(r or {}).get("reasoning"), err=None if r else str(inf.get("errors"))[:400])
    rows = pmap(lambda x: us(x["q"]), [dict(key=f"us_{q}", q=q) for q in sorted(TI, key=int)], X("judge", "userstudy.jsonl"), workers=10)
    LBL = {"ours": "Ours", "gendop": "GenDoP", "et": "E.T.", "wd": "WorldDirector"}; agree = []; sp = []
    from scipy.stats import spearmanr
    for r in rows.values():
        if r.get("best") and r.get("human"):
            hv = r["human"]; top = max(hv, key=hv.get); agree.append(LBL[r["order"][r["best"] - 1]] == top)
            sp.append(spearmanr([hv.get(LBL[o], 0) for o in r["order"]], r["scores"]).correlation)
    log(f"judge userstudy top1 일치 {sum(agree)}/{len(agree)} · Spearman(VLM 점수, 사람 표) 평균 {np.nanmean(sp) if sp else float('nan'):.4f} (n {len(sp)})")
    # (b) v6 sub200: [source | arm] 쌍 영상마다 점수
    for f in sorted(glob.glob(X("warp", "*__warp.mp4"))):
        b = os.path.basename(f)[: -len("__warp.mp4")]; v, k = b[len("dynpose_"):].rsplit("_", 1)
        for c in range(1, len(cols)):
            items.append(dict(key=f"{b}|{cols[c]}", f=f, c=c, text=info(v, k)["text"]))
    def fn(x):
        q = X("judge", "pair", x["key"].replace("|", "__") + ".mp4")
        if not os.path.isfile(q):
            os.makedirs(os.path.dirname(q), exist_ok=True); F, W, col = panels(x["f"], len(cols))
            iio.mimwrite(q, [np.concatenate([col(z, 0), np.zeros((z.shape[0], 8, 3), np.uint8), col(z, x["c"])], 1) for z in F[::2]], fps=4, codec="libx264", quality=8, macro_block_size=1)
        r, inf = cl.chat_json(JUDGE_PROMPT.format(text=x["text"]), system="Answer with raw JSON only.", max_repairs=2, echo_previous=False, video=q, video_fps=4.0,
                              validate=lambda p: [] if isinstance(p.get("score"), (int, float)) and 1 <= p["score"] <= 10 else ["score must be an integer 1-10"])
        return dict(key=x["key"], arm=cols[x["c"]], score=(r or {}).get("score"), reasoning=(r or {}).get("reasoning"), err=None if r else str(inf.get("errors"))[:400])
    if items:
        rr = pmap(fn, items, X("judge", "v6.jsonl"), workers=24); m = collections.defaultdict(list)
        for r in rr.values():
            if r.get("score") is not None:
                m[r["arm"]].append(float(r["score"]))
        log("judge v6 " + " · ".join(f"{k} {np.mean(v):.3f} (n {len(v)})" for k, v in m.items()))


# ------------------------------------------------------------------ vlm (서버 한 대 → 하위 단계들 → 내림)
def st_vlm():
    p = server_up(a.port, 32768 if "judge" in a.vlm_stages else 8192)
    try:
        for s in a.vlm_stages.split(","):
            globals()[f"vlm_{s}"]()
    finally:
        server_down(p)


# ------------------------------------------------------------------ table
def st_table():
    """ms5 row() (r878 table.tsv · box_sif summary · r931 tag CLaTr · subject_inview) 를 이 드라이버 경로로 바꿔 끼워 arm 마다 한 행. 참고행 = ms5 Ours s42 · pm3 s42 (v6 전체)."""
    M5 = _load("ms5a", f"{R}/camera_generation/pipelines/ms5/run.py"); M5.a = argparse.Namespace(limit=0, arm="ours", seed=42)
    M6 = _load("ms5b", f"{R}/camera_generation/pipelines/ms5/run.py"); M6.a = argparse.Namespace(limit=0, arm="ours", seed=42)
    M6.base = lambda arm, s: SB(arm); M6.lab = lambda arm, s: f"r1010_{arm}"; M6.tagname = lambda arm, s: tagname(arm)
    M6.inv_rows = lambda arm, s: {r["name"]: float(r["inview_mean"]) for f in sorted(glob.glob(X("inview", arm, "c*", "rows.csv"))) for r in csv.DictReader(open(f))
                                  if r["inview_mean"] not in ("", "None", "nan")}
    out = []; os.makedirs(OUT, exist_ok=True)
    for arm, spec in [("ms5_ours_s42", None), ("ms5_pm3_s42", None)] + list(ARMS().items()):
        try:
            r = M5.row(arm.split("_")[1], 42) if spec is None else M6.row(arm, 0)
        except Exception as e:
            log(f"table {arm} 빠짐: {e!r}"); continue
        out.append([arm, (spec or {}).get("exp", "ref"), (spec or {}).get("lst", "v6")] + [fn(r[k]) for k, fn in M5.COLS] + [r["n"], r["esdf_n"], r["box_n"], r["vis_n"], r["vis_la_n"]])
    H = ["arm", "exp", "list"] + [k for k, _ in M5.COLS] + ["n_eval", "esdf_n", "box_n", "visible_n", "visible_lookat_n"]
    with open(f"{OUT}/table.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(H); w.writerows(out)
    for f in ("comp_metric.csv",):
        if os.path.isfile(X("res", f)):
            import shutil; shutil.copy(X("res", f), f"{OUT}/{f}")
    json.dump(dict(script="camera_generation/pipelines/r1010/run.py", pct="ESDF·SiF·visible ×100", ours_ckpt=f"{RUN} last.pth seed 42 (--noise-per-entry, bs 32)", vlm=MODEL + " temperature 서버 기본 · seed 42"),
              open(f"{OUT}/config.json", "w"), indent=1, ensure_ascii=False)
    log(f"table {len(out)} 행 → {OUT}/table.csv")


# ------------------------------------------------------------------ enqueue (tmp/gpuq/queue.jsonl, id 접두사 r1010_)
def st_enqueue():
    PY = f"{PL} -u {X0}/run.py"; jobs = []; sm = " --limit 3" if a.limit else ""; P = "r1010s_" if a.limit else "r1010_"
    def dep(ids, strict=True):
        fs = " ".join(f"{Q}/done/{i}" for i in ids); cond = " && ".join(f"[ -f {Q}/done/{i} ]" for i in ids)
        return (f"t=0; until {cond}; do sleep 60; t=$((t+1)); [ $t -gt 4320 ] && exit 3; done; "
                + (f"for f in {fs}; do [ \"$(cat $f)\" = 0 ] || exit 4; done; " if strict else ""))
    def job(i, cmd, mem, prio, desc, deps=(), strict=True):
        jobs.append(dict(id=P + i, cmd=(dep([P + d for d in deps], strict) if deps else "") + cmd, mem_gb=mem, gpus="0123", prio=prio, train=False, cwd=R, desc=f"R1010 {desc}"))
    if a.limit:   # smoke: 서버 한 번에 (traj 까지), 다음 서버는 judge 만
        job("prep", f"{PY} --stage subset,kfit{sm}", 2, 27, "smoke 부분집합 + GT knob fit")
    else:   # 본: smoke 핵심 경로 (gen2·ours·score 한 arm) 가 rc 0 이어야 시작
        job("prep", f"{PY} --stage subset,kfit{sm}", 2, 27, "부분집합 (sub1000·300·200) + GT knob fit (CPU)")
        jobs[-1]["cmd"] = dep(["r1010s_gen2", "r1010s_ours", "r1010s_score_rob_pm3_para"]) + jobs[-1]["cmd"]
    job("vlm1", f"{PY} --stage vlm --vlm_stages para,comp,pick,pickseq,knob{',traj' if a.limit else ''} --port {22111 if a.limit else 22101} --gpu {{GPU}}{sm}", 74, 27, "VLM 서버: 바꿔 쓰기·조합 문장·preset 고르기·순차·knob", ["prep"])
    job("gen1", f"{PY} --stage gen{sm}", 4, 27, "VLM 출력 → eval (pm3 para/comp/seq/oracle · knob 4 arm)", ["vlm1"])
    job("ours", f"{PY} --stage ours --gpu {{GPU}}{sm}", 46, 27, "Ours 원문·바꿔 쓰기 (sub1000)·조합 (sub300)", ["vlm1"])
    job("comp", f"{PY} --stage compmetric{sm}", 2, 27, "조합 지표 (앞·뒤 절반)", ["gen1", "ours"])
    sc = {"rob_ours_orig": "ours", "rob_ours_para": "ours", "comp_ours": "ours", "rob_pm3_orig": "gen1", "rob_pm3_para": "gen1", "comp_pm3one": "gen1", "comp_pm3seq": "gen1",
          "comp_oracleseq": "gen1", "knob_gtP_meanK": "gen1", "knob_vlmP_vlmK": "gen1", "knob_gtP_gtK": "gen1", "knob_gtP_vlmK": "gen1",
          "retr_k1": "retr", "retr_k5": "retr", "retr_k1_sub": "gen2", "retr_k5_sub": "gen2", "traj_vlm": "gen2"}
    job("retr", f"{PY} --stage retr{sm}", 4, 28, "검색 baseline (umT5 최근접, CPU)", ["prep"])
    if not a.limit:
        job("vlm2", f"{PY} --stage vlm --vlm_stages traj --port 22102 --gpu {{GPU}}{sm}", 74, 28, "VLM 서버: 궤적 키프레임 (sub1000)", ["prep"])
    job("gen2", f"{PY} --stage gen{sm}", 4, 28, "traj·검색 부분집합 eval", ["vlm1" if a.limit else "vlm2", "retr", "gen1"])
    ids = []
    if a.limit:   # smoke: 채점 경로는 대표 두 arm 만
        sc = {k: v for k, v in sc.items() if k in ("rob_pm3_para", "traj_vlm")}
    for arm, d in sc.items():
        pr = 27 if arm.startswith(("rob", "comp", "knob")) else 28; full = ARMS()[arm]["lst"] == "v6" and not a.limit; npc = 3 if full else 1
        job(f"score_{arm}", f"{PY} --stage score --arm {arm} --gpu {{GPU}}{sm}", 12, pr, f"{arm} 채점 (r878·box_sif·tag CLaTr)", [d]); ids.append(f"score_{arm}")
        for c in range(npc):
            job(f"inv_{arm}_c{c}", f"{PY} --stage inview --arm {arm} --part {c} --nparts {npc} --gpu {{GPU}}{sm}", 28, pr, f"{arm} SiF visible 조각 {c}/{npc}", [d]); ids.append(f"inv_{arm}_c{c}")
    job("render", f"{PY} --stage render --gpu {{GPU}}{sm}", 24, 29, "judge 용 depth warp (sub200, SOURCE|GT|4 arm)", ["gen2", "ours"])
    job("vlm3", f"{PY} --stage vlm --vlm_stages judge --port {22113 if a.limit else 22103} --gpu {{GPU}}{sm}", 74, 29, "VLM 서버: judge (user study + sub200)", ["render"])
    job("table", f"{PY} --stage table{sm}", 2, 29, "표 (results/20261114_vlm_suite)", ids + ["comp"], strict=False)
    have = {json.loads(l)["id"] for l in open(f"{Q}/queue.jsonl") if l.strip() and not l.startswith("#")}; new = [j for j in jobs if j["id"] not in have]
    with open(f"{Q}/queue.jsonl", "a") as f:
        for j in new:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    log(f"enqueue {len(new)} job (이미 있음 {len(jobs) - len(new)}) 접두사 {P}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="0"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arm", default=""); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--vlm_stages", default=""); ap.add_argument("--port", type=int, default=22101)
    a = ap.parse_args()
    allowed = open(f"{Q}/allowed").read().strip() or "0123"
    assert a.gpu in tuple(allowed) and a.gpu not in "67", f"GPU {a.gpu} 는 allowed ({allowed}) 밖"
    for st in a.stage.split(","):
        globals()[f"st_{st}"]()
    log(f"=== r1010 {a.stage} DONE ===")
