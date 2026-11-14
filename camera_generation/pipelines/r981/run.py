"""(R981) 이 코드가 답하는 질문: v6 test 의 VLM 카메라 문장을 LLM (문장만) / VLM (문장 + 영상 8 장) 이 preset 으로 고르면 GT preset 과 얼마나 맞나?
사용자 11-11 "LLM, VLM 으로 VLM text parsing 해서 OBB track 위에 preset 골라서 수식 motion 더하는 방식으로 v6 test … free-moving, object-centric
여부만 GT 로 나눠서 … prompt 는 이전에 쓰던거 참고 … 우선 preset 정확도 먼저".
프롬프트 = intent_planner 의 primitive 방식 (R498 PRIM_DEFS_V2 단위 정의 + R501 JS_EXAMPLES_V2 예시 + 허용 조합 enum, terms v2) — 이름이 아니라 primitive 조합을
고르게 하고 PresetVocab.resolve 로 preset 을 결정론적으로 푼다. 허용 조합은 GT 그룹 (oc / free, prompts_cam_vlmfin grp) 의 preset 만.
모델 = Qwen3-VL-30B-A3B (vllm, 포트 R981_PORT 기본 22013) — 영상 없이 = LLM 모드, 영상 8 장 = VLM 모드.
단계: acc --mode llm|vlm [--limit N]  → tmp/r981/pred_<mode>.jsonl (이어 쓰기) · summary_<mode>.json
다음 단계 (정확도 확인 뒤): 고른 preset 으로 R943 PresetMath2 (subject OBB track 위에 preset 수식 motion) 를 v6 test 에 생성."""
import argparse, collections, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/r981"; LC = f"{R}/camera_generation/latentcam"; DS = f"{R}/camera_generation/dataset"
sys.path.insert(0, LC); sys.path.insert(0, DS)
C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; CD = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_r10m/dynpose"
SPLIT = os.environ.get("R981_SPLIT", f"{C6}/seg_list_dynpose_test_v6.txt"); VID = "/data1/cympyc1785/data/DynPose-100K-nd/eval_data/recon_and_seg/{v}/video.mp4"   # [R1002] R981_SPLIT = TRUMANS 등 다른 목록 (기본 = 예전)
TEMP = os.environ.get("R981_TEMP", "0"); TEMP = None if TEMP == "default" else float(TEMP); SEED = os.environ.get("R981_SEED", "")   # default = 서버 generation_config 기본 (temperature 를 안 보냄)   # [R1002 multiseed 준비 — 사용자 프롬프트 확정 전엔 안 돌림] seed 는 출력 이름 접미사 _s<seed> + 요청 seed
VID_TRU = "/data1/cympyc1785/data/TRUMANS-Lite/eval_data/recon_and_seg/{v}/video.mp4"; TAGX = os.environ.get("R981_TAG", "")   # [R1002] tru_ 영상 경로 · 출력 이름 접미사
PORT = os.environ.get("R981_PORT", "22013")
TXT_OVR = json.load(open(os.environ["R981_TEXT"])) if os.environ.get("R981_TEXT") else None   # [R1010] {"v/k": 문장} — 없으면 예전 그대로 (prompts_vlmfin concise)
# [R981d] 사용자 11-11 "VLM text 만들 때처럼 충분한 설명과 규칙을 prompt 로 줬어?" → 문장 생성 (tmp/r696 R702·R706·R795) 규칙의 역방향을 그대로 준다 (--rules 1)
RULES = """How the descriptions were written (read the description with these rules):
- Wordings used instead of block names: track = follow, stay with, move along with, travel with, keep pace with; orbit = circle around, arc around, go around, swing around;
  dolly in / out = push in, move closer, approach / pull back, back away, move away; truck left / right = slide or move sideways left / right;
  pedestal up / down = raise / lower the camera, rise, descend, move up / down; pan = turn or swing the view; tilt = tip the view up / down; hold = keep the camera still.
- Keeping the subject centered (the "(keep target centered)" mark) was written as one of: "keep X centered", "keep the camera on X", "keep X in the middle of the frame",
  "stay aimed at X", "keep looking at X". If none of these appears, pick the option WITHOUT "(keep target centered)" whenever the same blocks exist both with and without it.
- orbit (and dolly + orbit) always re-aims at the subject even when the sentence does not say "centered".
- track only when the camera is said to follow / travel with the subject. A subject that walks, drives or moves (e.g. "the man walking forward") is NOT track by itself.
- "raise / lower the camera" is pedestal (the camera body moves); "tip / tilt the view" is tilt (the camera only rotates).
- Every direction (left / right, up / down, in / out) is stated in the description; copy it exactly, do not flip it.
- Pick only the blocks the description states; do not add blocks that are not mentioned."""
# [R981e] r3 (사용자 11-11 "규칙, 반례 정도로 한 번만") — r2 오답 상위 (static_look_at↔track_look_at · orbit↔push_in_arc · pedestal↔crane) 를 겨냥한 규칙 + 반례. 다수결·재질의 없음.
RULES3 = RULES + """
- A subject that moves is NOT track: "Keep the camera on the dog as it runs" / "Stay aimed at the man walking forward" = hold (keep target centered). Only verbs like follow, track, stay with, move along with, travel with, keep pace with make it track.
- dolly_in / dolly_out need an explicit distance change of the camera (closer, push in, approach, move forward toward / pull back, back away, move away). "Circle around X to the right" alone = orbit_right, NOT dolly_in + orbit_right.
- With "(keep target centered)": raise / lower the camera WHILE keeping the subject centered (or any of the centered wordings) = pedestal_up / pedestal_down (keep target centered). Without any centered wording = pedestal_up / pedestal_down (no centered mark).
- "Keep the camera still" / "hold the camera" with a centered wording = hold (keep target centered); with no centered wording = hold.
Counter-examples (wrong → right):
- "Keep the camera on the woman in a red coat as she walks across the street." wrong: track + hold → right: hold (keep target centered)
- "Circle around the statue to the left, keeping it centered." wrong: dolly_in + orbit_left (keep target centered) → right: orbit_left (keep target centered)
- "Follow the cyclist while circling around him to the right." wrong: orbit_right (keep target centered) → right: track + orbit_right (keep target centered)
- "Lower the camera while keeping the man centered." wrong: pedestal_down → right: pedestal_down (keep target centered)
- "Move closer to the car while staying aimed at it." wrong: track + dolly_in (keep target centered) → right: dolly_in (keep target centered)"""


def items():
    if os.environ.get("R981_CORPUS"):   # [R1002 rc] 다른 코퍼스 (ReCam·CineScene): 문장·GT preset = <corpus>/<v>/da3/$R981_PROMPTS, grp = group_of(GT) (free / 그 외 oc)
        from lbm.preset_groups import group_of
        out, cache = [], {}
        for l in open(SPLIT):
            if l.strip():
                _, v, k = l.strip().split("/")
                if v not in cache:
                    cache = {v: json.load(open(f"{os.environ['R981_CORPUS']}/{v}/da3/{os.environ['R981_PROMPTS']}"))}
                e = cache[v].get(k)
                if e:
                    out.append(dict(v=v, k=k, text=e["prompt_camera_with_scene_video"]["concise"], gt=e["preset"], grp="free" if group_of(e["preset"]) == "free" else "oc"))
        return out
    out, cache = [], {}
    for l in open(SPLIT):
        if not l.strip():
            continue
        _, v, k = l.strip().split("/")
        if v not in cache:
            gp = f"{CD}/{v}/da3/prompts_cam_vlmfin.json"; gp = gp if os.path.isfile(gp) else f"{C6}/dynpose/{v}/da3/prompts_cam_vlmfin.json"   # [R1002] TRUMANS 는 v6_full da3 에만
            cache = {v: (json.load(open(f"{C6}/dynpose/{v}/da3/prompts_vlmfin.json")), json.load(open(gp)))}
        P, G = cache[v]
        if k in P and k in G:
            t = P[k]["prompt_camera_with_scene_video"]["concise"]
            if TXT_OVR is not None:   # [R1010] 문장만 교체 (강건성: 바꿔 쓰기·두 동작 조합). 목록에 없는 세그는 건너뜀
                if f"{v}/{k}" not in TXT_OVR:
                    continue
                t = TXT_OVR[f"{v}/{k}"]
            out.append(dict(v=v, k=k, text=t, gt=P[k]["preset"], grp=G[k]["grp"]))
    return out


def clip_2fps(src, out):   # [R1002] 원 fps 기준 2 fps: 간격 = round(fps / 2) 프레임, 0 부터 → mp4 (fps 2) + 메타 json (뽑은 인덱스·첫·끝 포함 여부)
    import cv2
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS) or 0.0; frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames or fps <= 0:
        json.dump(dict(ok=False, src=src, fps=fps, n=len(frames)), open(out + ".json", "w")); return
    step = max(1, int(round(fps / 2.0))); idx = list(range(0, len(frames), step))
    h, w = frames[0].shape[:2]; vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (w, h))
    for i in idx:
        vw.write(frames[i])
    vw.release()
    json.dump(dict(ok=True, src=src, fps=fps, n=len(frames), step=step, idx=idx, first=idx[0] == 0, last=idx[-1] == len(frames) - 1), open(out + ".json", "w"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--mode", default="llm"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32); ap.add_argument("--rules", type=int, default=0)
    ap.add_argument("--repairs", type=int, default=2)   # [R981e] 0 = 한 번만 (목록 밖 답 = 오답, 사용자 11-11). 2 = 예전 (형식 재질의 2 회)
    ap.add_argument("--model", default="")               # [R981e] 서버 모델 이름 (빈 값 = VLMClient 기본 Qwen3-VL-30B)
    a = ap.parse_args()
    # [R1002] --mode vlmvid: 사용자 11-12 "영상을 2fps 로 넣는 방식" — 49 프레임 source 를 원 fps 기준 2 fps (간격 round(fps/2)) 로 뽑아 2 fps mp4 로 다시 써서
    #   vLLM video 입력 (mm_processor_kwargs fps=2 → Qwen3-VL processor 가 10/2*2 = 전 프레임 사용) 으로 싣는다. 나머지 (규칙·한 번 호출·temperature 0) 는 vlm 과 같음.
    tag = a.mode + ({0: "", 1: "_r2", 2: "_r3"}[a.rules]) + ("_once" if a.repairs == 0 else "") + (f"_{a.model.split('/')[-1]}" if a.model else "") + TAGX + (f"_s{SEED}" if SEED else "")
    if os.environ.get("R981_NAME"):   # [R1002] 출력 이름 고정 (예 vlmvid_r1def → pred_vlmvid_r1def[_tru]_s42.jsonl)
        tag = os.environ["R981_NAME"] + TAGX + (f"_s{SEED}" if SEED else "")
    import models.intent_planner as IP
    from lbm.vlm import VLMClient
    from lbm.preset_groups import group_of
    # [R981b] 어휘 = v6 train 에 실제 나온 preset (v5f preset_set 은 static_hold · free_pedestal_* 등이 빠져 있다). 설명 = primitive 조합 (v2 용어) + 조준.
    from lbm.presets import PRESETS
    cnt = collections.Counter(); seen = {}
    for l in open(f"{C6}/seg_list_dynpose_train_v6.txt"):
        if l.strip():
            _, v, k = l.strip().split("/")
            if v not in seen:
                seen = {v: json.load(open(f"{C6}/dynpose/{v}/da3/prompts_vlmfin.json"))}
            e = seen[v].get(k)
            if e:
                cnt[e["preset"]] += 1
    desc_of, table = {}, {"oc": {}, "free": {}}
    for n, c in cnt.most_common():
        try:
            tr, mv = IP.moves_of(n[len("free_"):] if n.startswith("free_pedestal") else n, "v2")   # free_pedestal_* = pedestal_* (조준 없음)
        except AssertionError:
            continue
        aim = PRESETS[n][1] if n in PRESETS else ("look_at" if "look_at" in n else "free")
        d = (("track + " if tr else "") + (" + ".join(sorted(mv)) or "hold")).replace("static_hold", "hold") + (" (keep target centered)" if aim == "look_at" else "")
        g = "free" if group_of(n) == "free" else "oc"; desc_of[n] = d
        table[g].setdefault(d, n)                            # 같은 설명이면 train 에 더 많은 preset
    allowed = {g: sorted(t) for g, t in table.items()}
    norm = lambda m: (frozenset(x.strip() for x in str(m).replace(" (keep target centered)", "").split("+")), "(keep target centered)" in str(m))   # 순서 무관 비교
    nmap = {g: {norm(d): d for d in t} for g, t in table.items()}
    def lookup(g, m):   # 같은 primitive 집합인데 조준 표시만 다르면 (목록에 그 조준 판이 없을 때) 그 하나로 접는다
        k = norm(m)
        if k in nmap[g]:
            return nmap[g][k]
        alt = (k[0], not k[1])
        return nmap[g].get(alt)
    json.dump(dict(table=table, counts=cnt), open(f"{L}/vocab.json", "w"), indent=1)
    ex = "\n".join(f'Description: "{t}"\nAnswer: {{"move": "{m}"}}' for t, m, _ in IP.JS_EXAMPLES_V2)
    rows = items(); rows = rows[:a.limit] if a.limit else rows
    out = f"{L}/pred_{tag}.jsonl"; done = set()
    if os.path.isfile(out):
        done = {(r["v"], r["k"]) for r in map(json.loads, open(out))}
    todo = [r for r in rows if (r["v"], r["k"]) not in done]
    keep_rows = None
    if os.environ.get("R981_FILL_NONE") and os.path.isfile(out):   # [R1002] 목록 밖 (pred None) 세그만 다시 (재질의 포함), 나머지 행은 그대로 — 파일을 다시 쓴다 (원본은 .bak_none)
        old = [json.loads(l) for l in open(out)]; none = {(r["v"], r["k"]) for r in old if r.get("pred") is None}
        keep_rows = [r for r in old if (r["v"], r["k"]) not in none]; todo = [r for r in rows if (r["v"], r["k"]) in none]
        import shutil; shutil.copy(out, out + ".bak_none"); open(out, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep_rows))
    print(f"{a.mode}: 전체 {len(rows)} · 남은 {len(todo)}", flush=True)
    lock = threading.Lock(); fo = open(out, "a"); vlocks = collections.defaultdict(threading.Lock)

    def one(r):
        ports = PORT.split(","); pt = ports[hash(r["v"]) % len(ports)]   # [R981c] 서버 여러 대면 영상 단위로 나눈다
        cl = VLMClient(api_base=f"http://127.0.0.1:{pt}/v1", temperature=0.0 if TEMP is None else TEMP, max_tokens=400, **({"model": a.model} if a.model else {}))
        if TEMP is None or SEED:   # [R1002 multiseed] 요청 payload 만 손본다 (lbm/vlm.py 는 그대로): temperature 빼기 · seed 넣기
            _p0 = cl._post
            def _post(endpoint, payload, _p0=_p0):
                payload = dict(payload)
                if TEMP is None:
                    payload.pop("temperature", None)
                if SEED:
                    payload["seed"] = int(SEED)
                return _p0(endpoint, payload)
            cl._post = _post   # [R1002 multiseed] R981_TEMP (기본 0 = 예전)
        opts = allowed[r["grp"]]
        prompt = (f"{IP.PRIM_DEFS_V2}\n\n" + ({0: "", 1: RULES + "\n\n", 2: RULES3 + "\n\n"}[a.rules]) + f"Examples:\n{ex}\n\n"
                  + ("The images above are frames of the source video, in order.\n" if a.mode == "vlm" else "")
                  + ("The video above is the source video (sampled at 2 frames per second).\n" if a.mode == "vlmvid" else "")
                  + f'Camera move description: "{r["text"]}"\n'
                  "Pick the ONE combination from the list below that this description asks for.\n"
                  + "\n".join(f"- {c}" for c in opts)
                  + '\nAnswer with raw JSON only: {"reasoning": "<one short sentence>", "move": "<one item copied exactly from the list>"}')
        imgs = []
        if a.mode == "vlm":   # [R981c] 같은 영상 세그끼리 프레임 파일을 덮어쓰며 깨지던 것 → 영상마다 한 번만 뽑는다 (락)
            fd = f"{L}/frames/{r['v']}"
            with vlocks[r["v"]]:
                if not os.path.isfile(f"{fd}/done"):
                    try:
                        IP.sample_frames(VID.format(v=r["v"]), 8, fd)
                    except AssertionError:   # 영상을 못 읽으면 문장만 (LLM 과 같은 입력) — 행에 표시
                        os.makedirs(fd, exist_ok=True); open(f"{fd}/novideo", "w").write("")
                    open(f"{fd}/done", "w").write("")
            imgs = sorted(x for x in (os.path.join(fd, f) for f in os.listdir(fd)) if x.endswith(".jpg"))
        vkw, clip = {}, None
        if a.mode == "vlmvid":
            clip = f"{L}/clips2fps/{r['v']}.mp4"
            with vlocks[r["v"]]:
                if not os.path.isfile(clip + ".json"):
                    clip_2fps((os.environ.get("R981_VID") or (VID_TRU if r["v"].startswith("tru_") else VID)).format(v=r["v"]), clip)
            meta = json.load(open(clip + ".json")); r = dict(r, clip_meta=meta)
            if meta.get("ok"):
                vkw = {"video": clip, "video_fps": 2.0}
        try:
            res, info = cl.chat_json(prompt, images=imgs, system=IP.SYSTEM_TEXT if a.mode == "llm" else IP.SYSTEM, **vkw,
                                 validate=lambda x: [] if lookup(r["grp"], x.get("move")) else ["move must be copied exactly from the list"], max_repairs=a.repairs, **({"repair_hint": "Your answer was not in the list; pick one item copied exactly from the list."} if os.environ.get("R981_OOL") else {}))   # [R1002 11-13 사용자] 목록 밖 → 같은 프롬프트에 이 문장 덧붙여 재질의
        except Exception as e:
            res, info = None, f"exception: {e}"
        mv = lookup(r["grp"], (res or {}).get("move")); pred = table[r["grp"]].get(mv)
        row = dict(r, repairs=(info.get("repairs") if isinstance(info, dict) else None), src=("ool_hold" if pred is None else ("requery" if isinstance(info, dict) and info.get("repairs") else "first")), move=mv, pred=pred, reasoning=(res or {}).get("reasoning"), err=None if res else str(info)[:400], ok=pred == r["gt"], ok_desc=mv == desc_of.get(r["gt"]))
        with lock:
            fo.write(json.dumps(row, ensure_ascii=False) + "\n"); fo.flush()
        return row

    with ThreadPoolExecutor(a.workers) as exn:
        for i, _ in enumerate(exn.map(one, todo)):
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    fo.close()
    R_ = [json.loads(l) for l in open(out)]
    inv = set(desc_of)
    def acc(rs): return dict(n=len(rs), acc=round(sum(r["ok"] for r in rs) / max(len(rs), 1), 4), acc_desc=round(sum(r.get("ok_desc", False) for r in rs) / max(len(rs), 1), 4),
                            none=sum(r["pred"] is None for r in rs))
    summ = dict(all=acc(R_), oc=acc([r for r in R_ if r["grp"] == "oc"]), free=acc([r for r in R_ if r["grp"] == "free"]),
                gt_out_of_vocab=sum(r["gt"] not in inv for r in R_))
    conf = collections.Counter((r["gt"], r["pred"]) for r in R_ if not r["ok"]).most_common(15)
    summ["top_confusions"] = [f"{g} → {p}: {c}" for (g, p), c in conf]
    json.dump(summ, open(f"{L}/summary_{tag}.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
