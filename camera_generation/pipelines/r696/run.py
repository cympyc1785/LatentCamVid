"""(R696) 카메라 텍스트 — 가장 단순한 세팅 pilot. 사용자 11-02 "가장 간단한 세팅으로 (preset 설명 같은 구조들은 필요) … preset 단어 못쓰는것도 제한하지 말고".
입력 = PRIM_DEFS_V2 (동작 정의) + 조합 (vocab.describe: track / moves / keep target centered) + GT 지칭구 (subject_text.json, R694). 영상·예시·문체 규칙 없음.
검사 = 지칭구 원문 포함 + judge_l1 (동작 단위 일치). 실패 시 같은 프롬프트에 실패 사유만 붙여 재생성 (≤3).
사용: python run.py pilot [N_per_group=20]"""
import collections, glob, json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
R = "/data1/cympyc1785/LatentCamVid"; O = f"{R}/tmp/r696"
sys.path.insert(0, f"{R}/camera_generation/latentcam/models"); sys.path.insert(0, f"{R}/camera_generation/dataset")
import intent_planner as IP
from lbm.vlm import VLMClient
C = os.environ.get("R696_C", "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_all")   # [11-04 R736] R696_C = 다른 코퍼스 (TRUMANS g20 · pool)
API = os.environ.get("R696_API", "http://127.0.0.1:22011/v1"); MODEL = os.environ.get("R696_MODEL", "Qwen/Qwen3-VL-30B-A3B-Instruct")   # 생성·판정 같은 모델
VOC = IP.PresetVocab(terms="v2")
PROMPT = """{defs}

Camera move: {combo}
Subject: {subject}

Write one sentence a user would type to request this camera move for a video. Mention the subject using exactly the phrase given above.{vary}{fb}
Reply with the sentence only."""
# [d] 사용자 11-02 "하지 말라는 규칙 구간 만들어서" — 생성 프롬프트에 Do not 목록 (검사 규칙이 아니라 지시만, 검사는 약한 그대로)
DONT_ALL = ["Do not use the move names with '+' or underscores as a list (write a normal sentence).",
            "Do not describe what the subject is doing beyond the given phrase, and do not change or shorten the phrase."]
DONT_FREE = ["Do not say whether the camera gets closer to, farther from, or passes the subject.",
             "Do not say that the subject stays in view, in the frame, or centered, and do not say the camera focuses on it."]
# [금지 예시] 사용자 11-02 "금지 예시 달면 안됨?" — Do not 항목마다 나쁜 예 (지칭구 자리는 X)
DONT_ALL_EX = ["Do not use the move names with '+' or underscores as a list (bad: \"dolly in + pedestal down\").",
               "Do not describe what the subject is doing beyond the given phrase, and do not change or shorten the phrase (bad: \"Tilt up as X walks across the room.\")."]
DONT_FREE_EX = ["Do not say whether the camera gets closer to, farther from, or passes the subject (bad: \"Dolly in toward X.\", \"Pedestal up past X.\").",
                "Do not say that the subject stays in view, in the frame, or centered, and do not say the camera focuses on it (bad: \"..., keeping X in view.\", \"..., focusing on X.\")."]
# [동의어] 사용자 11-02 "Track 대신 Follow, Orbit 대신 arc 같은 걸 쓸 수 있게" — 블록 이름 대신 쓸 수 있는 말 (crane·zoom 은 우리 어휘에서 다른 뜻이라 뺌)
SYN_NOTE = ("\nYou do not have to use the block names. Equivalent wordings you may use instead, varying them freely: "
            "track = follow, stay with, travel alongside; orbit = circle around, arc around, swing around; dolly in / out = push in, move closer / pull back, back away; "
            "truck left / right = slide or move sideways left / right; pedestal up / down = raise / lower the camera, rise / descend; pan = turn or swing the view; "
            "tilt = tip the view up / down; hold = keep the camera still. Start the sentence in whatever way reads most naturally.")
# [R795] 지칭구 일치 완화 — a/an/the·문장부호·대소문자 차이만 무시 (실패 267 중 243 이 "a dark hoodie" → "the dark hoodie" 류)
def _norm_phrase(t):
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]+", " ", (t or "").lower()).split() if w not in ("a", "an", "the"))


def phrase_in(subj, s):
    if os.environ.get("R696_PHRASE_LOOSE"):
        return _norm_phrase(subj) in _norm_phrase(s)
    return subj.lower() in s.lower()


# [R795] 방향 낱말 누락 (orbit → "circle around" 로 바꾸며 left/right 를 빠뜨림) 을 생성 단계에서 막는다
DIR_NOTE = "\nSay every direction of the move explicitly ({}), also when you use other words for the move (e.g. \"circle around X to the left\")."
# [R795 V3] centered 가 preset 을 가르는 12 쌍 (같은 동작에 look_at 판·비 look_at 판이 둘 다 있다) — 이 preset 만 centered 유무를 검사한다
CENTER_PAIR = {f"{t}{m}" for t in ("", "track_") for m in ("crane_down", "pedestal_down", "crane_down_dolly_in", "pedestal_down_dolly_in", "crane_up", "pedestal_up",
                                                         "crane_up_dolly_out", "pedestal_up_dolly_out", "dolly_in", "dolly_in_look_at")} | {"static_hold", "static_look_at", "track_hold", "track_look_at"}
V3 = bool(os.environ.get("R696_V3"))   # 사용자 11-05: free 는 subject 를 안 주므로 subject 금지 문구·검사 없음 · centered 는 CENTER_PAIR 만
# [R795] look_at 이 정의상 붙는 preset (같은 동작의 비-look_at 짝이 없다) — orbit · arc 계열 20 개
LOOKAT_INHERENT = {f"{t}{m}" for t in ("", "track_") for m in ("orbit_left", "orbit_right", "orbit_left_pedestal_down", "orbit_left_pedestal_up", "orbit_right_pedestal_down",
                                                                  "orbit_right_pedestal_up", "pull_out_arc_left", "pull_out_arc_right", "push_in_arc_left", "push_in_arc_right")}
FORMS = {"track": ["track", "follow", "stay with", "move along with", "travel with", "keep pace with"],
         "orbit": ["orbit", "circle around", "arc around", "go around", "swing around"],
         "look_at": ["keep X centered", "keep the camera on X", "keep X in the middle of the frame", "stay aimed at X", "keep looking at X"]}


def forms_note(plan, v, k):
    """[R706 FORMS] 사용자 11-02 "Track·orbit·look at 은 형식을 여러 개 제시 … dolly·pedestal·truck·pan·tilt 만 평소에 잘 안 쓰는 것".
    세그먼트마다 (v,k 시드) 순서를 섞어 맨 앞 표현으로 쏠리지 않게 — 프롬프트 틀은 같고 목록 순서만 다르다."""
    rng = random.Random(f"{v}/{k}"); parts = []
    i = VOC.info[plan.preset]
    if i["track"]:
        parts.append("following the subject can be said as " + ", ".join(f'"{x}"' for x in rng.sample(FORMS["track"], len(FORMS["track"]))))
    if any(m.startswith("orbit") for m in plan.moves):
        parts.append("orbiting can be said as " + ", ".join(f'"{x}"' for x in rng.sample(FORMS["orbit"], len(FORMS["orbit"]))))
    if i["aim"] == "look_at":
        parts.append("keeping the subject centered can be said as " + ", ".join(f'"{x}"' for x in rng.sample(FORMS["look_at"], len(FORMS["look_at"]))))
    if os.environ.get("R696_FORMS") == "assign":   # 세그먼트마다 표현 하나를 정해 준다 (모델 기본값 follow·centered 로 쏠리는 것 방지)
        sel = []
        if i["track"] and not os.environ.get("R696_TRACK_FREE"):   # [R706] 기본은 track 도 지정 · R696_TRACK_FREE=1 이면 follow/track 자유 (지정해도 follow 로 돌아감)
            sel.append(f'say following the subject as "{rng.choice(FORMS["track"])}"')
        if any(m.startswith("orbit") for m in plan.moves) and not os.environ.get("R696_ORBIT_KEEP"):   # [R706] 사용자 "orbit 은 그냥 orbit 이 나은 것 같고"
            sel.append(f'say orbiting as "{rng.choice(FORMS["orbit"])}"')
        if i["aim"] == "look_at" and not (V3 and plan.preset in LOOKAT_INHERENT):   # [V3] 사용자 11-05 "look at 이 항상 붙는 preset 은 강제하지 말아줘" — orbit·arc 는 centered 표현 지정 안 함
            sel.append(f'say keeping the subject centered as "{rng.choice(FORMS["look_at"])}" (X = the subject phrase)')
        if i["track"] and i["aim"] == "look_at":   # [R706] 사용자 "look at 이랑 track 섞이는건 고쳐줘" — 둘 다 말하게
            sel.append("the sentence must also say that the camera follows (or tracks) the subject as it moves")
        return ("\nWording: " + "; ".join(sel) + ".") if sel else ""
    return ("\nAny of these wordings is fine (pick one freely): " + "; ".join(parts) + ".") if parts else ""


# 방향 낱말 사전 (R702 통과 17,452 문장으로 누락률 측정한 것과 같다 — left·right·up·down·in·out 모두 누락 ≤ 1)
DIR_LEX = {"up": r"\b(up|upward|upwards|rise|rises|rising|raise|raises|raising|lift|lifts|lifting|higher|ascend\w*|above|elevat\w*)\b",
           "down": r"\b(down|downward|downwards|lower|lowers|lowering|descend\w*|drop\w*|below|sink\w*)\b",
           "in": r"\b(in|closer|forward|forwards|toward|towards|approach\w*|nearer|push\w*)\b",
           "out": r"\b(out|back|backward|backwards|away|retreat\w*|pull\w*|farther|further)\b",
           "left": r"\bleft\b", "right": r"\bright\b"}


def dir_needed(p):
    n = {m for m in ("up", "down", "left", "right") if re.search(rf"_{m}(_|$)", p)}
    n |= {"in"} if re.search(r"dolly_in|push_in", p) else set()
    n |= {"out"} if re.search(r"dolly_out|pull_out", p) else set()
    n |= {"up"} if re.match(r"(track_)?crane_up", p) else set()
    n |= {"down"} if re.match(r"(track_)?crane_down", p) else set()
    return n


def banned_words(plan):
    """[R706 BAN] L1s2e (R509 synthesize_l1_verbatim defs=True) 와 같은 규칙: dolly·truck·pedestal·crane 은 항상, pan·tilt·orbit 은 그 블록이 없을 때만."""
    mv = " ".join(plan.moves)
    if os.environ.get("R696_FORMS"):   # [FORMS] 평소 잘 안 쓰는 용어만 금지 (pan·tilt 는 블록이 있어도 금지, orbit·track 은 허용)
        return ["dolly", "truck", "pedestal", "crane", "pan", "tilt"]
    extra = ["track", "follow"] if (os.environ.get("R696_BAN_FOLLOW") and plan.track) else []   # [시험] track 을 follow 말고 다른 말로
    return ["dolly", "truck", "pedestal", "crane"] + [w for w in ("pan", "tilt", "orbit") if w not in mv] + extra


def ban_note(plan):
    return "\nUse everyday words, not the block names: do not use the words " + ", ".join(f'"{w}"' for w in banned_words(plan)) + "."


# [R723] 사용자 11-03 "free-moving 에서는 subject description 은 뺀 버전 … VLM 으로 합성할 때는 subject description 을 안 주고 scene context 만 … scene context 를 넣을지 말지 자유"
NOSUBJ = bool(os.environ.get("R696_FREE_NOSUBJ"))
PROMPT_NOSUBJ = """{defs}

Camera move: {combo}

Write one sentence a user would type to request this camera move for a video.{nosubj_ban} The attached video shows the scene; you may, if you like, mention the place or setting in general terms, or leave it out.{vary}{fb}
Reply with the sentence only."""
DONT_NOSUBJ = ["Do not use the move names with '+' or underscores as a list (bad: \"pan left + tilt up\").",
               "Do not name a specific person, animal or object as what the camera is aimed at, follows or moves past (bad: \"Pan left past the man in a red shirt.\").",
               "Do not say that anything stays in view, in the frame, or centered, and do not say the camera focuses on something."]
VIDEO_NOTE_BOX = "\nThe attached video shows the scene for reference; the subject is marked with a yellow box in each frame."   # [R795 V3] r739 영상 = 프레임별 mask bbox 노란 2D box (r738 video_full) — "highlighted" 는 초록 overlay 판 문구였다
VIDEO_NOTE = "\nThe attached video shows the scene (the subject is highlighted) for reference."   # [R696 video] 사용자 11-02 "video 도 참고하라고만 넣어서 VLM 으로"
RA = (os.environ.get("R696_RA") if str(os.environ.get("R696_RA", "")).startswith("_") else "_ra") if os.environ.get("R696_RA") else ""   # [11-04 R730] "_r8" 도 (2차 재구축 판)   # [R719] v5f 재구축 판: prompts_v2_ra · subject_text_ra 읽고 gen{TAG}_fixra.jsonl · prompts_cam_*_ra.json 쓴다 (원본 파일 불변)
TAG = os.environ.get("R696_OUTTAG", "")   # [R706] 예 "_706" → gen_706_*.jsonl · prompts_cam_r706.json
VARIANT = os.environ.get("R696_VARIANT", "a")   # a = 가장 단순 · b = 조준 없음 명시 + 자연스럽게
# [g] GenDoP 방식 (DataDoP Dataset_Captioning relationship.json 의 context·instruction·constraint·format 을 그대로 따르고, 영상 대신 지칭구) — 텍스트만
PROMPT_G = """You act as a camera operator writing a technical script for camera motion descriptions.
{defs}

Movement: {combo}
Subject: {subject}

Combining the description of camera movement, describe how the camera interacts with the subject. The sentence should be short and factual. Use natural language. The description of the camera trajectory should conform to the description of the Movement. Refer to the subject using exactly the phrase given above.{fb}
Output format: **Concise**: XXX"""
log = lambda m: print(time.strftime("[%m-%d %H:%M] ") + m, flush=True)


def video_of(v, e):
    """R693 과 같은 overlay 영상 (소스 영상 + subject 초록 overlay, 2 fps)."""
    a = str(e["variant_id"]).split("__")[0]; fi = e["frame_idx"]
    for root in ("/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f50k/overlay_subject", f"{C}/overlay_subject"):
        p = f"{root}/{v}__{a}__{fi[0]}_{fi[1]}.mp4"
        if os.path.isfile(p):
            return p
    return None


def _rap(v, name):
    """[11-04] *_ra 가 아직 없는 영상 (train merge 전) 은 원본 — free 키는 원본과 같다."""
    for x in dict.fromkeys(([RA, "_r9", "_r8", "_ra", ""] if RA == "_r10" else [RA, "_ra", ""]) if RA else [""]):   # [11-04] _r8 → _ra → 원본 · [R779] _r10 → _r9 → _r8 → _ra → 원본
        p = f"{C}/dynpose/{v}/da3/{name}{x}.json"
        if os.path.isfile(p):
            return p
    return f"{C}/dynpose/{v}/da3/{name}.json"


def one(job):
    v, k = job
    e = json.load(open(_rap(v, "prompts_v2")))[k]   # [11-04] train 은 merge (*_ra) 전 — R723 train free 가 이 파일이 없어 전부 실패
    subj = "" if NOSUBJ else json.load(open(_rap(v, "subject_text")))[k]["text"]
    plan = IP.plan_from_bank_row({**e, "shot_target_class": ""}, VOC)
    combo = VOC.describe(plan.preset)
    if VARIANT == "b" and VOC.info[plan.preset]["aim"] != "look_at" and not VOC.info[plan.preset]["track"]:   # [b] 조준 없음도 구조로 명시 (look_at 의 "(keep target centered)" 와 짝)
        combo += " (no re-aiming: the camera does not turn to keep the subject centered)"
    l0 = e["prompt_camera_with_scene_video"]["concise"]
    gc = VLMClient(api_base=API, model=MODEL, temperature=0.9, max_tokens=200, timeout=300)
    jc = VLMClient(api_base=API, model=MODEL, temperature=0.1, max_tokens=600, timeout=300)
    tries = []
    defs = IP.PRIM_DEFS_V2
    if os.environ.get("R696_FIX"):   # [11-02] 정의 문구가 문장에 새는 것 (re-aim) — 옮겨 써도 자연스러운 말로
        defs = defs.replace("the camera re-aims at the subject every frame so it stays in the middle of the frame", "the camera keeps turning toward the subject so it stays in the middle of the picture")
        combo = combo.replace(" (no re-aiming: the camera does not turn to keep the subject centered)",
                              " (the camera's view does not follow the subject)" if os.environ.get("R696_FIX") == "2" else
                              " (the camera's view does not follow the subject; mention the subject only as a landmark the camera moves toward, away from, past or around)" if os.environ.get("R696_FIX") in ("3", "w") else
                              # [s] 사용자 11-02 "free 구간은 관계를 쓰게 하지 말고 시작 시점에 보이는 것으로만 … coarse 하게 장소를 더 보여준다 정도는 괜찮"
                              " (the camera's view does not follow the subject; mention the subject only as what the camera is looking at when the move starts, and do not say whether the camera gets closer to it, farther from it or passes it; you may add in general terms what part of the place comes into view)" if os.environ.get("R696_FIX") == "s" else " (free move: the camera's view does not follow the subject)")
    if NOSUBJ:   # [R723] 조준 없음 설명에서 subject 를 빼고 (free 만 대상)
        combo = VOC.describe(plan.preset) + " (the camera does not turn to keep anything centered)"
    if os.environ.get("R696_NOUS"):   # [사용자 11-02] "_ 가 있으면 헷갈릴 수 있지 애초에 _ 없이" — 프롬프트의 정의·조합 이름에서 _ 를 공백으로 (judge 는 그대로)
        defs, combo = defs.replace("_", " "), combo.replace("_", " ")
    for att in range(1, 1 + int(os.environ.get("R696_TRIES", "3"))):   # [R795] 재시도 횟수 (기본 3)
        fb = "" if not tries else f'\nA previous sentence was rejected: "{tries[-1]["L1"]}" ({tries[-1]["why"]}). Write a new one.'
        if VARIANT == "g":
            s, _ = gc.chat(PROMPT_G.format(defs=defs, combo=combo, subject=subj, fb=fb), label="r696g")
            s = (s or "").split("**Concise**:")[-1]
        else:
          vid = video_of(v, e) if os.environ.get("R696_VIDEO") else None
          if NOSUBJ:   # [R723] subject 강조 없는 원본 영상 (장면 참고용)
              vid = f"{os.environ.get('R696_SRC', '/data1/cympyc1785/data/DynPose-100K/eval_data/recon_and_seg')}/{v}/video.mp4"   # [R791] TRUMANS = R738_SRC
          dont = ""
          if os.environ.get("R696_DONT"):
              is_free = VOC.info[plan.preset]["aim"] != "look_at" and not VOC.info[plan.preset]["track"]
              da, df = (DONT_ALL_EX, DONT_FREE_EX) if os.environ.get("R696_DONT") == "ex" else (DONT_ALL, DONT_FREE)
              dp = []
              if os.environ.get("R696_ANGLE") and any(m.startswith("pedestal") for m in plan.moves) and not any(m.startswith("tilt") for m in plan.moves):
                  dp = ["Do not describe raising or lowering the camera as changing its angle; the camera moves up or down without tilting (bad: \"lowering the camera angle\", \"raising its angle\")."]
              dont = "\nDo not:\n" + "\n".join("- " + x for x in da + dp + (df if is_free else []))
              if NOSUBJ:
                  dn = DONT_NOSUBJ if not V3 else DONT_NOSUBJ[:1] + (DONT_NOSUBJ[2:] if plan.preset in CENTER_PAIR else [])   # [V3] subject 금지 줄 없음 · centered 줄은 CENTER_PAIR 만
                  dont = "\nDo not:\n" + "\n".join("- " + x for x in dn + dp)
          s, _ = gc.chat((PROMPT_NOSUBJ if NOSUBJ else PROMPT).format(nosubj_ban="" if V3 else " Do not single out any person, animal or object as the subject of the shot.", defs=defs, combo=combo, subject=subj, fb=fb, vary=" Word it naturally; you may use film terms or everyday words." if VARIANT == "b" else "") + (SYN_NOTE if os.environ.get("R696_SYN") else "") + (ban_note(plan) if os.environ.get("R696_BAN") else "") + (forms_note(plan, v, k) if os.environ.get("R696_FORMS") else "") + (DIR_NOTE.format(", ".join(sorted(dir_needed(plan.preset)))) if os.environ.get("R696_DIRNOTE") and dir_needed(plan.preset) else "") + dont + (("" if NOSUBJ else (VIDEO_NOTE_BOX if V3 else VIDEO_NOTE)) if vid else ""),
                         label="r696", **({"video": vid, "video_fps": 2.0} if vid else {}))
        s = (s or "").strip().strip('"').split("\n")[0].strip()
        if NOSUBJ and not V3:
            old_subj = json.load(open(_rap(v, "subject_text"))).get(k, {}).get("text", "")
            if old_subj and old_subj.lower() in s.lower():
                tries.append({"L1": s, "why": "do not name the subject phrase"}); continue
        elif not NOSUBJ and not phrase_in(subj, s):
            tries.append({"L1": s, "why": "the subject phrase is not copied exactly"}); continue
        if os.environ.get("R696_FIX") in ("2", "3"):   # [FIX2] dolly ≠ zoom · 비 look_at 에 결과 약속 (in view / relative to the frame / same position) · 정의 문구 "free"
            bad2 = [w for w, p_ in (("zoom", r"\bzoom"), ("free", r"\bfree\b")) if re.search(p_, s, re.I)]
            if VOC.info[plan.preset]["aim"] != "look_at":
                bad2 += [w for w, p_ in (("in view", r"\bin (the )?(view|frame|shot)\b"), ("relative to the frame", r"relative to the (frame|picture|view)"),
                                         ("same position", r"same (position|place|spot)")) if re.search(p_, s, re.I)]
            if bad2:
                tries.append({"L1": s, "why": "do not use: " + ", ".join(bad2) + " (dolly is not zoom; do not promise where the subject ends up in the picture)"}); continue
        if os.environ.get("R696_FIX") not in (None, "", "w", "s") and VOC.info[plan.preset]["aim"] != "look_at" and re.search(r"\bcent(er|re)|in the middle|re-?aim", s, re.I):   # [FIX] track 포함 비 look_at 에 겨냥·정의 문구
            tries.append({"L1": s, "why": "the camera must not keep the subject centered, and do not use the words re-aim / centered / in the middle"}); continue
        if os.environ.get("R696_FIX") not in ("w", "s") and VARIANT in ("b", "g") and VOC.info[plan.preset]["aim"] != "look_at" and not VOC.info[plan.preset]["track"] and re.search(r"\bcenter", s, re.I):   # R552 consist 의 centered_extra
            tries.append({"L1": s, "why": "the camera must not keep the subject centered"}); continue
        if os.environ.get("R696_FILTER"):   # [필터] Do not 구간과 같은 내용을 검사로도 — 지칭구는 빼고 본다
            rest = s.replace(subj, " ") if subj and subj in s else s
            is_free = VOC.info[plan.preset]["aim"] != "look_at" and not VOC.info[plan.preset]["track"]
            hit = (["'+' list"] if "+" in rest else []) + (["lowercase start"] if s[:1].islower() else [])
            if os.environ.get("R696_BAN"):
                hit += [f'block name "{w}"' for w in banned_words(plan) if re.search(rf"\b{w}\w*", rest, re.I)]
            if os.environ.get("R696_ANGLE") and any(m.startswith("pedestal") for m in plan.moves) and not any(m.startswith("tilt") for m in plan.moves) and re.search(r"\bangle\b", rest, re.I):
                hit += ["pedestal said as angle"]   # [R706] "lowers its angle" = tilt 로 읽힘
            if os.environ.get("R696_TRACKCHK") and plan.track and not re.search(r"\b(follow\w*|track\w*|stay\w* with|move\w* along with|travel\w* with|keep\w* pace)\b", rest, re.I):
                hit += ["missing follow/track"]   # [R706] look_at 형식이 track 을 밀어내는 경우 (judge 가 못 잡음)
            if os.environ.get("R696_DIRCHK"):   # [동의어 판] 방향 낱말 누락 — 좌우 + (사용자 11-02 "앞, 뒤, 위, 아래는 안해?") 위·아래·앞·뒤
                hit += [f"missing {d} direction" for d in dir_needed(plan.preset) if not re.search(DIR_LEX[d], rest, re.I)]
            if is_free and V3:
                if plan.preset in CENTER_PAIR:
                    hit += [w for w, p_ in (("in view / in the frame", r"\b(in|into|within) (the )?(view|frame|shot)\b|remains? visible|stays? visible"), ("centered", r"\bcent(er|re)"), ("focus", r"\bfocus")) if re.search(p_, rest, re.I)]
            elif is_free:
                hit += [w for w, p_ in (("in view / in the frame", r"\b(in|into|within) (the )?(view|frame|shot)\b|remains? visible|stays? visible"),
                                        ("centered", r"\bcent(er|re)"), ("focus", r"\bfocus"),
                                        ("closer / toward / away / past", r"\bpast\b" if (NOSUBJ and os.environ.get("R696_NOSUBJ_REL")) else r"\b(toward|towards|closer|farther|further away|away from|past)\b")) if re.search(p_, rest, re.I)]   # [R795] R696_NOSUBJ_REL: subject 없는 free 는 past 만
            if hit:
                tries.append({"L1": s, "why": "the sentence breaks the Do not rules: " + ", ".join(hit)}); continue
        j = IP.judge_l1(plan, VOC, jc, l0, s)
        if os.environ.get("R696_FIX") in ("w", "s"):   # [약한 검사, 사용자 11-02 "방향이 다르다거나 완전히 다른 preset 이나 움직임만"] 금지어 regex 없음, judge 의 강한 사유만 반려
            strong = set(j.get("issues") or []) & {"direction_flipped", "missing_block", "extra_block", "wrong_term", "track_added", "track_missing", "centered_added", "centered_missing"}
            if V3 and plan.preset not in CENTER_PAIR:   # [V3] centered 가 preset 을 가르지 않으면 centered 추가·누락 둘 다 실패 아님
                strong -= {"centered_added", "centered_missing"}
            if os.environ.get("R696_LOOKAT_INHERENT") and plan.preset in LOOKAT_INHERENT:   # [R795] orbit·arc 계열은 look_at 이 정의상 붙는다 — 문장에 centered 표현이 없어도 실패 아님
                strong.discard("centered_missing")
            if not strong and j.get("verdict") is not None:
                return {"v": v, "k": k, "preset": e["preset"], "combo": combo, "subject": subj, "L1": s, "l0": l0, "ok": True, "attempt": att, "tries": tries, "judge": j}
            tries.append({"L1": s, "why": ", ".join(sorted(strong)) or "judge_none", "judge": j.get("reasoning", "")[:300]}); continue
        if j.get("verdict") == "same" or (set(j.get("issues") or []) <= {"subject_changed"} and j.get("issues")):
            return {"v": v, "k": k, "preset": e["preset"], "combo": combo, "subject": subj, "L1": s, "l0": l0, "ok": True, "attempt": att, "tries": tries}
        tries.append({"L1": s, "why": ", ".join(j.get("issues") or []) or "the move does not match", "judge": j.get("reasoning", "")[:300]})
    if os.environ.get("R696_SOFT"):   # [R795] 사용자 "r706 도 다 pair 가 있으면" — 지칭구 조건을 지키고 방향이 뒤집히지 않은 마지막 시도를 soft 통과로 남긴다
        for t in reversed(tries):
            l1 = t.get("L1") or ""
            subj_ok = (subj.lower() not in l1.lower()) if NOSUBJ else (bool(subj) and phrase_in(subj, l1))
            if l1 and subj_ok and "direction_flipped" not in t.get("why", "") and "missing" not in t.get("why", "").replace("centered_missing", ""):
                return {"v": v, "k": k, "preset": e["preset"], "combo": combo, "subject": subj, "L1": l1, "l0": l0, "ok": False, "soft": True, "attempt": None, "tries": tries}
    return {"v": v, "k": k, "preset": e["preset"], "combo": combo, "subject": subj, "L1": "", "l0": l0, "ok": False, "tries": tries}


def pilot(n=20):
    seg = [l.strip().split("/")[1:] for l in open(f"{C}/seg_list_dynpose_s91_noroll_nogtcoll_test.txt")]
    random.Random(42).shuffle(seg); grp = collections.defaultdict(list)
    for v, k in seg:
        if all(len(x) >= n for x in grp.values()) and len(grp) == 3:
            break
        e = json.load(open(f"{C}/dynpose/{v}/da3/prompts_v2.json"))[k]; i = VOC.info.get(e["preset"].replace("free_pedestal", "pedestal"))
        if i is None:
            continue
        g = "look_at" if i["aim"] == "look_at" else "track" if i["track"] else "free"
        if len(grp[g]) < n:
            grp[g].append((v, k))
    js = [j for g in ("look_at", "track", "free") for j in grp[g]]
    with ThreadPoolExecutor(32) as ex:
        rows = list(ex.map(one, js))
    for r, j in zip(rows, js):
        r["group"] = next(g for g in grp if j in grp[g])
    with open(f"{O}/pilot_{VARIANT}{os.environ.get('R696_TAG', '')}.jsonl", "w") as f:
        [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in rows]
    ok = [r for r in rows if r["ok"]]
    toks = [w for r in ok for w in re.findall(r"[a-z]+", r["L1"].lower().replace(r["subject"].lower(), " "))]
    bg = collections.Counter(tuple(t) for r in ok for t in zip(*[re.findall(r"[a-z]+", r["L1"].lower().replace(r["subject"].lower(), " "))[i:] for i in range(2)]))
    log(f"pilot {len(rows)} · 통과 {len(ok)} · 시도 {dict(collections.Counter(r['attempt'] for r in ok))} · 그룹별 통과 {dict(collections.Counter(r['group'] for r in ok))}")
    log(f"다양성 (지칭구 뺀): 문장 고유 {len({r['L1'] for r in ok})}/{len(ok)} · 어휘 {len(set(toks))} · distinct-2 {len(bg) / max(1, sum(bg.values())):.3f} · 시작 2단어 {collections.Counter(' '.join(r['L1'].split()[:2]) for r in ok).most_common(6)}")


def gen(shard=0, nshard=1, workers=48):
    """[R702] 전량 — nogtcoll train + dropvid test 전 세그먼트, 최종 설정 (VLM + 영상 참고 · 약한 검사 · _ 없음 · 정의 문구 수정 · free landmark 꼬리).
    환경: R696_VIDEO=1 R696_FIX=w R696_NOUS=1 R696_VARIANT=b R696_API=<서버>. shard 별 gen_<i>.jsonl, 이미 있는 줄은 건너뛴다."""
    js = []
    for f in ("seg_list_dynpose_s91_noroll_nogtcoll_train.txt", "seg_list_dynpose_s91_noroll_nogtcoll_dropvid_test.txt"):
        js += [tuple(l.strip().split("/")[1:]) for l in open(f"{C}/{f}") if l.strip()]
    js = sorted(js)[shard::nshard]; outp = f"{O}/gen{TAG}_{shard}.jsonl"   # [R706] R696_OUTTAG 로 판 분리 (기본 = R702 이름 그대로)
    done = {(d["v"], d["k"]) for d in map(json.loads, open(outp))} if os.path.isfile(outp) else set()
    js = [j for j in js if j not in done]; log(f"gen shard {shard}/{nshard}: {len(js)} 남음 (done {len(done)}) → {outp}")
    n = 0
    with open(outp, "a") as f, ThreadPoolExecutor(workers) as ex:
        for r in ex.map(lambda j: _safe(j), js):
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); n += 1
            if n % 1000 == 0:
                log(f"gen shard {shard}: {n}/{len(js)}")
    log(f"=== gen{TAG} shard {shard} DONE ===")


def regen(listfile, workers=8):
    """[R702] 지정 세그먼트만 다시 (예: 생성 뒤 subject_text.json 지칭구가 바뀐 것) → gen_fix.jsonl (write 가 gen_* 를 이름순으로 읽어 나중 줄이 이긴다)."""
    js = [tuple(l.strip().split("/")[-2:]) for l in open(listfile) if l.strip()]
    with open(f"{O}/gen{TAG}_fix{RA.strip('_')}.jsonl", "a") as f, ThreadPoolExecutor(int(workers)) as ex:
        for r in ex.map(_safe, js):
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
    log(f"regen {len(js)} → gen_fix.jsonl")


def _safe(j):
    try:
        return one(j)
    except Exception as ex:  # noqa: BLE001
        return {"v": j[0], "k": j[1], "ok": False, "error": f"{type(ex).__name__}: {ex}"[:200]}


def tidy(s):
    s = " ".join((s or "").split()).strip().strip('"')
    return (s[:1].upper() + s[1:] + ("" if s.endswith((".", "!", "?")) else ".")) if s else s


def write(name=None):
    name = name or ("prompts_cam_r702.json" if not TAG else f"prompts_cam{TAG.replace('_', '_r', 1)}.json")
    if RA:
        name = name.replace(".json", f"{RA}.json")
    """gen_*.jsonl → <corpus>/dynpose/<v>/da3/<name> {k: {"text", "ok", "attempt"}}. 실패 행은 마지막 시도 문장 (ok=false 로 표시)."""
    rows = {}
    for p in sorted(x for x in glob.glob(f"{O}/gen{TAG}_*.jsonl") if re.fullmatch(rf"gen{TAG}_(\d+|fix{'|fixra' if RA else ''}{'|fixr8' if RA == '_r8' else ''})\.jsonl", os.path.basename(x))):   # 다른 판 (gen_706_*) 섞이지 않게
        for l in open(p):
            r = json.loads(l); rows[(r["v"], r["k"])] = r
    by = collections.defaultdict(dict); st = collections.Counter()
    for (v, k), r in rows.items():
        t = r.get("L1") or (r.get("tries") or [{}])[-1].get("L1", "")
        by[v][k] = {"text": tidy(t), "ok": bool(r.get("ok")), "attempt": r.get("attempt")}; st["ok" if r.get("ok") else ("error" if "error" in r else "fallback_last_try")] += 1
    only = set(open(os.environ["R696_WRITE_VIDEOS"]).read().split()) if os.environ.get("R696_WRITE_VIDEOS") else None   # [R719] 지정 영상만 쓰기
    for v, d in by.items():
        if only is not None and v not in only:
            continue
        json.dump(d, open(f"{C}/dynpose/{v}/da3/{name}", "w"), ensure_ascii=False, indent=0)
    log(f"write {name}: 영상 {len(by)} · {dict(st)}")


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True)
    globals()[sys.argv[1]](*[int(x) if x.isdigit() else x for x in sys.argv[2:]])
