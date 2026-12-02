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
SPLIT = "/data1/cympyc1785/data/CineSync/_v1/splits/v6_test.txt"
SETS = {"vlm": "prompts_vlmfin.json", "rule": "prompts_v3ffin.json", "tag": "prompts_tagtext.json"}
MODEL = "Qwen3-30B-A3B-Instruct-2507"
ALIAS = {p["preset"]: p["alias_of"] for p in json.load(open("/data1/cympyc1785/data/CineSync/_v1/vocab/presets.json"))["presets"] if p.get("alias_of")}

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

# ---------------------------------------------------------------- [R1064 v2] primitive 별 판정 → verdict 는 코드가 정한다
# pilot (v1) 에서 judge 가 reason 에 "missing/contradicts" 를 적고도 FULL_MATCH 를 내거나, tag 문장의 "move right + yaw left" (= orbit_right) 를
# 틀렸다고 판정 → v2 는 camera pattern 을 primitive 로 풀어 각각 present / missing / opposite 만 묻고, verdict 는 규칙으로 만든다.
PRIM = {
    "dolly_in": "move forward (dolly in / push in / move closer)",
    "dolly_out": "move backward (dolly out / pull back / move away)",
    "truck_left": "move left sideways (truck / slide / strafe left)",
    "truck_right": "move right sideways (truck / slide / strafe right)",
    "pedestal_up": "move up (raise / pedestal / crane / boom up)",
    "pedestal_down": "move down (lower / pedestal / crane / boom down)",
    "pan_left": "rotate left in place (pan left / yaw left)",
    "pan_right": "rotate right in place (pan right / yaw right)",
    "tilt_up": "rotate up in place (tilt up / pitch up)",
    "tilt_down": "rotate down in place (tilt down / pitch down)",
    "orbit_left": "circle around the subject to the left = move left while yawing right toward the subject (orbit / circle / arc left; 'moves left while yawing right' also counts)",
    "orbit_right": "circle around the subject to the right = move right while yawing left toward the subject (orbit / circle / arc right; 'moves right while yawing left' also counts)",
    "track": "follow the moving subject (track / follow X; translation that follows the subject counts)",
    "hold": "the camera stays still (static / hold / stationary)",
}
OPP = {"dolly_in": "dolly_out", "truck_left": "truck_right", "pedestal_up": "pedestal_down", "pan_left": "pan_right", "tilt_up": "tilt_down", "orbit_left": "orbit_right"}
OPP.update({v: k for k, v in list(OPP.items())})

PROMPT_V2 = """You are a camera-motion caption evaluator.

A shot was filmed with a known ground-truth camera pattern. The pattern is listed below as its motion components.
For EACH component, decide whether the caption states it.

Camera pattern (ground truth): [pattern_name]
Components:
[component_lines]
Aim: [aim_line]

For each component answer one of:
- present: the caption states this motion (any synonym or equivalent decomposition counts; speed and magnitude do not matter)
- opposite: the caption states the opposite direction of this motion
- missing: the caption does not state this motion

Then list "extra": camera motions the caption explicitly states that are NOT explained by any component above.
Do not count as extra:
- rotation that only keeps the subject in frame when the aim is look_at
- roll, speed words, and scene or subject descriptions

Return ONLY valid compact JSON. No markdown.
Schema:
{"components": {"<component>": "present|opposite|missing", ...}, "aim": "present|missing|n/a", "extra": ["..."], "reason": "..."}

Caption: [caption]"""


def prims_of(desc):
    return [q.strip() for q in re.sub(r"\(.*?\)", "", desc).split("+") if q.strip()]


def prompt_v2(it, caption):
    ps = prims_of(it["desc"]); look = "keep target centered" in it["desc"] or it["aim"] == "look_at"
    lines = "\n".join(f"- {p}: {PRIM.get(p, p)}" for p in ps)
    aim = (f"look_at — the camera keeps the subject ({it['subject']}) centered or follows it; answer 'aim' present if the caption says so" if look
           else "free — no subject constraint; answer 'aim': 'n/a'")
    return (PROMPT_V2.replace("[pattern_name]", it["preset"]).replace("[component_lines]", lines).replace("[aim_line]", aim).replace("[caption]", caption)), ps


def verdict_v2(j, ps):
    c = j.get("components", {}); st = [str(c.get(p, "missing")).lower() for p in ps]
    if any(x == "opposite" for x in st):
        return "WRONG_DIRECTION"
    if any(x != "present" for x in st):
        return "PARTIAL_MATCH" if any(x == "present" for x in st) else "NO_MATCH"
    return "EXTRA_MOTION" if j.get("extra") else "FULL_MATCH"

VERDICTS = ["FULL_MATCH", "PARTIAL_MATCH", "WRONG_DIRECTION", "EXTRA_MOTION", "NO_MATCH", "PARSE_FAIL"]


def vocab():
    sys.path.insert(0, f"{R}/camera_generation/latentcam/models"); sys.path.insert(0, f"{R}/camera_generation/dataset")
    import intent_planner as IP
    return IP.PresetVocab(terms="v2")


CS = "/data1/cympyc1785/data/CineSync/_v1"   # [12-02] v1 store
TAGTEXT = "/data1/cympyc1785/data/DynPose-LBM/tagtext_r10m/dynpose"
TRU_CORPUS = "/data1/cympyc1785/data/TRUMANS-Lite/latentcam_trumans_g20/dynpose"
SPLITS = {"v6_test": "v6_test.txt", "v6_train": "v6_train.txt", "trumans": "trumans_all.txt"}


def _concise(path, k):
    try:
        return json.load(open(path))[k]["prompt_camera_with_scene_video"]["concise"]
    except Exception:
        return None


def stage_build(a):
    """[R1064 full] --splits v6_test,v6_train,trumans — 문장·preset 은 CineSync 표준 저장소 segments.json (text_vlm · text_tag) 에서,
    tag 가 비면 tagtext_r10m (v6) 로, rule 은 코퍼스 prompts_v3ffin.json (v6) / TRUMANS 코퍼스 prompts.json. 미지정 = v6_test (예전 그대로)."""
    V = vocab(); rows = []
    for sp in a.splits.split(","):
        for l in open(f"{CS}/splits/{SPLITS[sp]}"):
            if not l.strip():
                continue
            ds, v, k = l.strip().split("/")
            try:
                seg = next(x for x in json.load(open(f"{CS}/{ds}/{v}/segments.json"))["segments"] if x["key"] == k)
            except Exception:
                continue
            if not seg.get("text_vlm"):
                continue
            tag = seg.get("text_tag") or (_concise(f"{TAGTEXT}/{v}/da3/prompts_tagtext.json", k) if ds == "v6" else None)
            rule = _concise(f"{CORPUS}/{v}/da3/prompts_v3ffin.json", k) if ds == "v6" else _concise(f"{TRU_CORPUS}/{v}/da3/prompts.json", k)
            p = seg["preset"]; base = ALIAS.get(p) or p
            rows.append(dict(seg=f"{ds}/{v}/{k}", ds=ds, split=sp, preset=p, desc=V.describe(base), aim=seg.get("aim", ""), subject=seg.get("anchor_label") or "none",
                             vlm=seg["text_vlm"], rule=rule, tag=tag))
    rng = random.Random(42)
    if a.limit:
        rows = rng.sample(rows, a.limit)
    # 음성 대조: preset 이 다른 세그의 vlm 문장 (seed 42)
    pool = [r["vlm"] for r in rows]; P = [r["desc"] for r in rows]   # [v2] 별칭이 아니라 풀어쓴 동작이 달라야 음성 대조
    for i, r in enumerate(rows):
        for _ in range(50):
            j = rng.randrange(len(rows))
            if P[j] != r["desc"]:
                break
        r["shuf"] = pool[j]
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/items.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"build: {len(rows)} 세그 · split {dict(collections.Counter(r['split'] for r in rows))} · 문장 없는 칸 {dict((s, sum(1 for r in rows if not r[s])) for s in SETS)}")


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


def parse_v2(txt, ps):
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        j = json.loads(m.group(0)); assert isinstance(j.get("components"), dict)
    except Exception:
        return {"verdict": "PARSE_FAIL", "raw": txt[:500]}
    j["verdict"] = verdict_v2(j, ps); j["aim_judge"] = j.pop("aim", None)   # judge 의 aim 답은 aim_judge 로 (세그 aim 과 키 충돌)
    comp = {p: str(j["components"].get(p, "missing")).lower() for p in ps}
    j["components_v1"] = {"translation": "", "rotation": "", "aim": {"present": "match", "missing": "missing"}.get(str(j.get("aim_judge")).lower(), "n/a")}
    j["prims"] = comp
    return j


def stage_judge(a):
    items = [json.loads(l) for l in open(f"{a.out}/items.jsonl")]
    sets = a.sets.split(","); outp = f"{a.out}/judged.jsonl"
    done = {(j["seg"], j["set"]) for j in map(json.loads, open(outp))} if os.path.isfile(outp) else set()
    jobs = [(it, s) for it in items for s in sets if it.get(s) and (it["seg"], s) not in done]
    lock = threading.Lock(); n = [0]
    def one(job):
        it, s = job
        if a.prompt == "v2":
            pr, ps = prompt_v2(it, it[s])
        else:
            pr = PROMPT.format(glossary=GLOSSARY, preset=it["preset"], desc=it["desc"], aim=it["aim"], subject=it["subject"], caption=it[s])
        try:
            j = parse_v2(ask(a.api, pr), ps) if a.prompt == "v2" else parse(ask(a.api, pr))
        except Exception as e:
            j = {"verdict": "PARSE_FAIL", "raw": f"ERR {e}"[:300]}
        j = {k: v for k, v in j.items() if k not in ("seg", "set", "split", "preset", "aim", "caption")}
        rec = dict(seg=it["seg"], set=s, split=it.get("split", ""), preset=it["preset"], aim=it["aim"], caption=it[s], **j)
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
        pr = [x for r in rows for x in (r.get("prims") or {}).values()]
        if pr:
            d["prim_present"] = round(100 * sum(x == "present" for x in pr) / len(pr), 2); d["prim_opposite"] = round(100 * sum(x == "opposite" for x in pr) / len(pr), 2)
            am = [r["components_v1"]["aim"] for r in rows if r.get("components_v1") and r["aim"] == "look_at"]
            d["aim_lookat_present"] = round(100 * sum(x == "match" for x in am) / len(am), 2) if am else ""
            return dict(n=len(rows), **d)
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
            for sp in sorted({r.get("split", "") for r in by[s]}):
              for g in sorted({r["aim"] for r in by[s]}):
                row = dict(set=s, split=sp, aim=g, **summ([r for r in by[s] if r["aim"] == g and r.get("split", "") == sp]))
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader()
                w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["build", "judge", "table"]); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--splits", default="v6_test"); ap.add_argument("--api", default="http://127.0.0.1:22121/v1")
    ap.add_argument("--sets", default="vlm,rule,tag,shuf"); ap.add_argument("--prompt", default="v1", choices=["v1", "v2"]); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(); {"build": stage_build, "judge": stage_judge, "table": stage_table}[a.stage](a)
