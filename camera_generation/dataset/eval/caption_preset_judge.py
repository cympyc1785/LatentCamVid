"""이 코드가 답하는 질문: 카메라 문장 (VLM · rule · tag) 이 그 세그의 GT preset (카메라 동작) 을 빠뜨리거나 틀리거나 지어내지 않고 옮겼는가? (LLM judge, R1064 텍스트 품질 축 2)

GT = CineSync 세그의 preset (뱅크로 만든 GT 카메라의 정의) · aim (look_at / free) · subject label. preset 설명은 VLM 문장 생성 때와 같은
intent_planner.PresetVocab(terms="v2").describe() 를 쓴다 → 이 점수는 "preset 대비 충실도" 이고 독립 검증이 아니다 (VLM 이 preset 설명을 입력으로 받음).
문장 세트: vlm = prompts_vlmfin (본 데이터) · rule = prompts_v3ffin · tag = prompts_tagtext (GT 궤적 tagging, LLM) · shuf = vlm 문장을 다른 preset 세그와 섞은 음성 대조.
judge = Qwen3-30B-A3B-Instruct-2507 (vLLM, OpenAI API), temperature 0, 세그당 1 회 (다수결·재질의 없음), JSON 파싱 실패는 PARSE_FAIL.
stages: build (items.jsonl) · judge (judged.jsonl, 이어 돌리기) · table (summary.csv · by_group.csv)
사용: python eval/caption_preset_judge.py build --out DIR [--limit 200] ; ... judge --out DIR --api http://127.0.0.1:PORT/v1 ; ... table --out DIR
"""
import argparse, collections, csv, json, os, random, re, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

R = "/data1/cympyc1785/LatentCamVid"
CORPUS = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/dynpose"
SPLIT = "/data1/cympyc1785/data/CineSync/splits/v6_test.txt"
SETS = {"vlm": "prompts_vlmfin.json", "rule": "prompts_v3ffin.json", "tag": "prompts_tagtext.json"}
MODEL = "Qwen3-30B-A3B-Instruct-2507"
ALIAS = {p["preset"]: p["alias_of"] for p in json.load(open("/data1/cympyc1785/data/CineSync/vocab/presets.json"))["presets"] if p.get("alias_of")}

GLOSSARY = """Camera pattern primitives:
dolly_in = move forward; dolly_out = move backward
truck_left / truck_right = move left / right
pedestal_up / pedestal_down = move up / down; crane_up / crane_down = move up / down while keeping the subject in view
pan_left / pan_right = yaw left / right; tilt_up / tilt_down = pitch up / down
orbit_left / orbit_right = circle around the subject to the left / right (lateral move + opposite yaw)
track = follow the moving subject; hold / static = camera does not move
roll_left / roll_right = roll (ignore: captions never mention roll)
"(keep target centered)" = aim look_at: the camera keeps the subject centered"""

PROMPT = """You are a camera-motion caption evaluator.

You are given the ground-truth camera pattern of a shot and a caption written for that shot.
Judge whether the caption describes the same camera motion as the camera pattern.

{glossary}

Camera pattern (ground truth):
- name: {preset}
- motion: {desc}
- aim: {aim}   (look_at = camera keeps the subject centered / free = no subject constraint)
- subject: {subject}

Motion components to check:
- translation: forward/backward, left/right, up/down (combinations allowed)
- rotation / path: pan, tilt, orbit/circle, arc
- aim: keeping the subject centered or following it (look_at / track) vs no subject constraint (free)

Phrase mapping:
dolly in / push in / move closer = forward; pull back / dolly out / move away = backward
truck / slide / strafe = left/right; pedestal / crane / boom / raise / lower = up/down
pan = yaw; tilt = pitch; orbit / circle around X = orbit; arc = forward/backward + orbit
track / follow X, keeping X centered / in frame = look_at
Ignore roll, speed, magnitude, smoothness words and scene/subject wording.
For aim free, a caption that does not mention keeping a subject centered is correct (aim = n/a or match).

Verdict labels:
FULL_MATCH: every camera pattern component is present with the correct direction, nothing contradictory
PARTIAL_MATCH: some components correct, at least one component missing
WRONG_DIRECTION: a component is stated with the opposite direction
EXTRA_MOTION: all camera pattern components are present, but the caption adds a motion that is not in the camera pattern
NO_MATCH: mostly unrelated or contradictory

Return ONLY valid compact JSON. No markdown. No explanation outside JSON. The reason should be short and factual.
Schema:
{{"verdict": "...", "components": {{"translation": "match|missing|wrong|n/a", "rotation": "match|missing|wrong|n/a", "aim": "match|missing|wrong|n/a"}}, "missing": ["..."], "extra": ["..."], "reason": "..."}}

Evaluate:
Caption: {caption}"""
VERDICTS = ["FULL_MATCH", "PARTIAL_MATCH", "WRONG_DIRECTION", "EXTRA_MOTION", "NO_MATCH", "PARSE_FAIL"]


def vocab():
    sys.path.insert(0, f"{R}/camera_generation/latentcam/models"); sys.path.insert(0, f"{R}/camera_generation/dataset")
    import intent_planner as IP
    return IP.PresetVocab(terms="v2")


def stage_build(a):
    V = vocab(); segs = [l.strip().split("/")[1:] for l in open(SPLIT) if l.strip()]
    rows = []
    for v, k in segs:
        rec = {}
        for s, fn in SETS.items():
            try:
                d = json.load(open(f"{CORPUS}/{v}/da3/{fn}"))[k]; rec[s] = d["prompt_camera_with_scene_video"]["concise"]; meta = d
            except Exception:
                rec[s] = None
        if not rec.get("vlm"):
            continue
        p = meta["preset"]; base = ALIAS.get(p) or p   # free_pedestal_down 같은 별칭 → 정의된 preset (CineSync vocab/presets.json alias_of)
        rows.append(dict(seg=f"{v}/{k}", preset=p, desc=V.describe(base), aim=meta.get("aim", ""), subject=meta.get("anchor_label") or "none", **rec))
    rng = random.Random(42)
    if a.limit:
        rows = rng.sample(rows, a.limit)
    # 음성 대조: preset 이 다른 세그의 vlm 문장 (seed 42)
    pool = [r["vlm"] for r in rows]; P = [r["preset"] for r in rows]
    for i, r in enumerate(rows):
        for _ in range(50):
            j = rng.randrange(len(rows))
            if P[j] != r["preset"]:
                break
        r["shuf"] = pool[j]
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/items.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"build: {len(rows)} 세그 · 세트 {list(SETS) + ['shuf']} · 문장 없는 칸 {sum(1 for r in rows for s in SETS if not r[s])}")


def ask(api, prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 400}).encode()
    req = urllib.request.Request(f"{api}/chat/completions", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]


def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        j = json.loads(m.group(0)); assert j.get("verdict") in VERDICTS[:-1]; return j
    except Exception:
        return {"verdict": "PARSE_FAIL", "raw": txt[:500]}


def stage_judge(a):
    items = [json.loads(l) for l in open(f"{a.out}/items.jsonl")]
    sets = a.sets.split(","); outp = f"{a.out}/judged.jsonl"
    done = {(j["seg"], j["set"]) for j in map(json.loads, open(outp))} if os.path.isfile(outp) else set()
    jobs = [(it, s) for it in items for s in sets if it.get(s) and (it["seg"], s) not in done]
    lock = threading.Lock(); n = [0]
    def one(job):
        it, s = job
        pr = PROMPT.format(glossary=GLOSSARY, preset=it["preset"], desc=it["desc"], aim=it["aim"], subject=it["subject"], caption=it[s])
        try:
            j = parse(ask(a.api, pr))
        except Exception as e:
            j = {"verdict": "PARSE_FAIL", "raw": f"ERR {e}"[:300]}
        rec = dict(seg=it["seg"], set=s, preset=it["preset"], aim=it["aim"], caption=it[s], **j)
        with lock:
            with open(outp, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n[0] += 1
            if n[0] % 500 == 0:
                print(f"judge {n[0]}/{len(jobs)}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    print(f"judge: {len(jobs)} 새로 · 누적 {len(done) + len(jobs)}")


def stage_table(a):
    J = [json.loads(l) for l in open(f"{a.out}/judged.jsonl")]
    def summ(rows):
        c = collections.Counter(r["verdict"] for r in rows); n = len(rows) or 1
        d = {v: round(100 * c[v] / n, 2) for v in VERDICTS}
        for comp in ("translation", "rotation", "aim"):
            xs = [r.get("components", {}).get(comp) for r in rows if r.get("components")]
            app = [x for x in xs if x in ("match", "missing", "wrong")]
            d[f"{comp}_acc"] = round(100 * sum(x == "match" for x in app) / len(app), 2) if app else ""
        return dict(n=len(rows), **d)
    by = collections.defaultdict(list)
    for r in J:
        by[r["set"]].append(r)
    with open(f"{a.out}/summary.csv", "w", newline="") as f:
        w = None
        for s in ("vlm", "rule", "tag", "shuf"):
            if s in by:
                row = dict(set=s, **summ(by[s]))
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader()
                w.writerow(row); print(row)
    with open(f"{a.out}/by_group.csv", "w", newline="") as f:
        w = None
        for s in by:
            for g in sorted({r["aim"] for r in by[s]}):
                row = dict(set=s, aim=g, **summ([r for r in by[s] if r["aim"] == g]))
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader()
                w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["build", "judge", "table"]); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--api", default="http://127.0.0.1:22121/v1")
    ap.add_argument("--sets", default="vlm,rule,tag,shuf"); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(); {"build": stage_build, "judge": stage_judge, "table": stage_table}[a.stage](a)
