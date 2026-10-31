"""이 코드가 답하는 질문: 데이터셋 캡션 텍스트 자체는 얼마나 다양하고 구체적인가? (GPU 없는 텍스트 품질 지표)

R637 (사용자 2026-10-31 "텍스트 퀄리티도 우선 gpu 필요 없는 걸로 먼저"). 코퍼스: CineSync (v5f_full prompts_v2 concise) ·
DataDoP (Concise Interaction) · E.T. (caption) · PulpMotion (caption_cam). 지표는 두 관점으로 낸다:
  full     문장 전체
  content  카메라 동작 어휘 (CAMERA_LEX — 동사·방향어·접속어) 를 뺀 나머지 = 장면·피사체 묘사 쪽. CineSync 는 카메라 절이
           7 동사 형식이라 full 다양성은 일부러 낮다 → content 로 따로 본다.
지표: 문장 수 · 평균 토큰 수 · 어휘 수 · distinct-1/2/3 (전체 n-gram 중 고유 비율) · MTLD (길이 영향 적은 어휘 다양도, 양방향 평균,
TTR 기준 0.72) · Self-BLEU-4 ↓ (표본 --n_bleu 문장끼리, 서로 비슷할수록 높다) · 완전 중복 문장 비율 · 형용사/수식 단서 수
(전치사구 "in a / with a / wearing" 등 피사체 수식 패턴 개수, 근사).
산출: <out>/summary.json · 표 출력. 결정적 (표본은 seed 42).
"""
import argparse
import glob
import json
import math
import os
import random
import re
from collections import Counter

R = "/data1/cympyc1785/LatentCamVid"
V5 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_all"
CAMERA_LEX = set("""the a an camera camera's shot frame scene view while and then as it its them him her keeping keeps centered centred center
dolly dollies dollying dollied in out toward towards closer push pushes pushing pull pulls pulling back backward backwards away forward
truck trucks trucking left right pedestal pedestals pedestaling up down upward downward crane cranes craning boom booms booming
pan pans panning tilt tilts tilting orbit orbits orbiting around arc arcs arcing track tracks tracking follow follows following
roll rolls rolling yaw yaws yawing pitch pitch pitching move moves moving movement static stationary still remains remain stays stay hold holds holding
across past to of slowly smoothly gradually continuously then finally first begins starts ends before after during throughout""".split())
MOD_RE = re.compile(r"\b(?:in a|in an|with a|with an|wearing|holding|dressed in|in his|in her|in their)\b")
TOK = re.compile(r"[a-z]+(?:'[a-z]+)?")


def load(corpus):
    if corpus == "cinesync":
        S = {}
        for l in open(f"{R}/tmp/r596/v5f_full_segs.txt"):
            _, s, k = l.strip().split("/"); S.setdefault(s, []).append(k)
        out = []
        for s, ks in S.items():
            P = json.load(open(f"{V5}/dynpose/{s}/da3/prompts_v2.json"))
            out += [P[k]["prompt_camera_with_scene_video"]["concise"] for k in ks if k in P]
        return out
    if corpus == "datadop":
        return [json.load(open(f))["Concise Interaction"] for f in glob.glob(f"{R}/DATA/DataDoP/DataDoP/extracted/*/*_caption.json")]
    d = f"{R}/DATA/ET/et-data/caption" if corpus == "et" else f"{R}/DATA/PulpMotion/pulpmotion-data/caption_cam"
    return [open(f).read().strip() for f in glob.glob(f"{d}/*.txt")]


def mtld_dir(toks, thr=0.72):
    factors, types, n = 0.0, set(), 0
    for t in toks:
        n += 1; types.add(t)
        if len(types) / n <= thr:
            factors += 1; types, n = set(), 0
    if n:
        factors += (1 - len(types) / n) / (1 - thr)
    return len(toks) / factors if factors else float("nan")


def mtld(toks):
    return (mtld_dir(toks) + mtld_dir(toks[::-1])) / 2


def ngrams(t, n):
    return [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]


def self_bleu(sents, k, seed=42):
    """표본 k 문장, 각자 나머지 k-1 을 참조로 BLEU-4 (n-gram clip, +1 smoothing, brevity penalty) 평균."""
    rnd = random.Random(seed); S = rnd.sample(sents, min(k, len(sents)))
    refs_cnt = [{n: Counter(ngrams(s, n)) for n in range(1, 5)} for s in S]
    out = []
    for i, h in enumerate(S):
        if not h:
            continue
        maxref = {n: Counter() for n in range(1, 5)}
        for j, rc in enumerate(refs_cnt):
            if j != i:
                for n in range(1, 5):
                    maxref[n] |= rc[n]
        logp = 0.0
        for n in range(1, 5):
            hc = Counter(ngrams(h, n)); tot = sum(hc.values())
            clip = sum(min(c, maxref[n][g]) for g, c in hc.items())
            logp += math.log((clip + 1) / (tot + 1)) / 4
        lens = [len(S[j]) for j in range(len(S)) if j != i]
        rl = min(lens, key=lambda L: (abs(L - len(h)), L))
        bp = 1.0 if len(h) > rl else math.exp(1 - rl / max(len(h), 1))
        out.append(bp * math.exp(logp))
    return sum(out) / len(out)


def metrics(sents, nb):
    toks = [TOK.findall(s.lower()) for s in sents]
    flat = [t for s in toks for t in s]
    r = {"n": len(sents), "mean_tokens": round(sum(map(len, toks)) / max(len(toks), 1), 2), "vocab": len(set(flat))}
    for n in (1, 2, 3):
        g = [x for s in toks for x in ngrams(s, n)]
        r[f"distinct_{n}"] = round(len(set(g)) / max(len(g), 1), 4)
    rnd = random.Random(42); samp = rnd.sample(toks, min(20000, len(toks)))
    r["mtld"] = round(mtld([t for s in samp for t in s]), 2)
    r["self_bleu4"] = round(self_bleu(toks, nb), 4)
    r["dup_rate"] = round(1 - len(set(map(tuple, toks))) / max(len(toks), 1), 4)
    return r, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", default=["cinesync", "datadop", "et", "pulp"])
    ap.add_argument("--n_bleu", type=int, default=1000)
    ap.add_argument("--out", default=f"{R}/results/20261031_text_quality")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    res = {}
    for c in a.corpus:
        sents = load(c)
        full, toks = metrics(sents, a.n_bleu)
        content = [" ".join(t for t in s if t not in CAMERA_LEX) for s in toks]
        cont, ctoks = metrics(content, a.n_bleu)
        cont["empty_rate"] = round(sum(1 for s in ctoks if not s) / max(len(ctoks), 1), 4)
        cont["modifier_cues_per_sent"] = round(sum(len(MOD_RE.findall(s.lower())) for s in sents) / max(len(sents), 1), 3)
        res[c] = {"full": full, "content": cont}
        print(c, json.dumps(res[c]), flush=True)
    json.dump(res, open(f"{a.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
