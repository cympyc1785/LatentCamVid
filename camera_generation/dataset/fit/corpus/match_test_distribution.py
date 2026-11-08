"""이 코드가 답하는 질문: 한 test 목록(예 TRUMANS 전량)을 다른 test 목록(예 v6 test)과 양·preset 분포가 맞게 줄이려면 어느 세그를 고르나?

R898 (2026-11-09). 기준(ref) seg_list 의 preset 비율로 목표 N 을 preset 별로 나누고, 후보(pool) seg_list 에서
뽑는다. 우선순위 preset > aim > oc > subj.

- preset / aim : `<corpus>/dynpose/<video>/da3/prompts.json` 의 `preset` · `aim` (corpus_stats.py 와 같은 출처).
- oc           : `da3/target_track_oc.npz` 의 `valid` (학습이 track·box 를 0 으로 두는 free 판정, dataset_dl3dv.py 의 _target_track).
- subj         : 같은 npz 의 `anchor_id` 앞머리 dyn_ / stat_.

절차
1) n_k = round(N * ref 비율_k). pool 에 모자란 preset 은 있는 만큼, 부족분은 여유 있는 preset 에 ref 비율대로 재분배 (반복).
   합이 N 이 되도록 최대 나머지법으로 맞춘다.
2) preset 안에서 (aim, oc, subj) 칸 목표를 ref 의 그 preset 조건부 분포로 정한다 (aim → oc → subj 순서로 계층 반올림, 모자라면 같은 상위 칸 안에서 재분배).
3) 칸 안 고르기 = 전역 사용 횟수 (recording, 영상) 가 가장 적은 후보 먼저 (round-robin 과 같은 효과), 동률은 seed 고정 무작위.
   recording = 영상 이름의 앞 두 토큰 (tru_0ab03928_c00_... → tru_0ab03928).

예시:
    python3 fit/corpus/match_test_distribution.py \
        --corpus /data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full \
        --ref seg_list_dynpose_test_v6.txt --pool seg_list_dynpose_test_truall.txt \
        --out seg_list_dynpose_test_tru_matched.txt --stats_json <repo>/tmp/r898/stats.json
"""
import argparse
import json
import os
import os.path as osp
import random
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np


def read_list(p):
    with open(p) as f:
        return [l.strip() for l in f if l.strip()]


def split_line(line):
    # dynpose/<video>/<seg>
    parts = line.split("/")
    return parts[-2], parts[-1]


def load_video(args):
    corpus, vid = args
    d = osp.join(corpus, "dynpose", vid, "da3")
    with open(osp.join(d, "prompts.json"), encoding="utf-8") as f:
        pr = json.load(f)
    z = np.load(osp.join(d, "target_track_oc.npz"), allow_pickle=True)
    keys = [str(k) for k in z["keys"].tolist()]
    valid = np.asarray(z["valid"], dtype=bool)
    aid = [str(a) for a in z["anchor_id"].tolist()] if "anchor_id" in z.files else [""] * len(keys)
    out = {}
    for i, k in enumerate(keys):
        e = pr.get(k, {})
        a = aid[i]
        subj = "dyn" if a.startswith("dyn_") else ("stat" if a.startswith("stat_") else "none")
        if subj == "none":  # fallback: variant_id 앞머리
            vid_ = str(e.get("variant_id", ""))
            subj = "dyn" if vid_.startswith("dyn_") else ("stat" if vid_.startswith("stat_") else "none")
        out[k] = (e.get("preset"), e.get("aim"), bool(valid[i]), subj)
    return vid, out


def recording_of(vid):
    if vid.startswith("tru_"):
        return "_".join(vid.split("_")[:2])
    return vid


def attrs_for(corpus, lines, workers):
    vids = sorted({split_line(l)[0] for l in lines})
    with Pool(workers) as p:
        res = dict(p.map(load_video, [(corpus, v) for v in vids], chunksize=8))
    rows = []
    for l in lines:
        v, s = split_line(l)
        pre, aim, oc, subj = res[v][s]
        rows.append(dict(line=l, video=v, rec=recording_of(v), preset=pre, aim=aim, oc=oc, subj=subj))
    return rows


def largest_remainder(weights, total, caps=None):
    """weights: dict -> 정수 할당 (합 = total, caps 이하). 모자라면 여유 있는 키에 비율대로 재분배."""
    keys = [k for k in weights if weights[k] > 0]
    alloc = {k: 0 for k in weights}
    remaining = total
    active = set(keys)
    while remaining > 0 and active:
        w = sum(weights[k] for k in active)
        raw = {k: remaining * weights[k] / w for k in active}
        base = {k: int(np.floor(raw[k])) for k in active}
        left = remaining - sum(base.values())
        for k in sorted(active, key=lambda k: (-(raw[k] - base[k]), str(k)))[:left]:
            base[k] += 1
        progressed = 0
        for k in list(active):
            cap = caps[k] - alloc[k] if caps is not None else base[k]
            take = min(base[k], cap)
            alloc[k] += take
            progressed += take
            if caps is not None and alloc[k] >= caps[k]:
                active.discard(k)
        remaining -= progressed
        if progressed == 0:
            break
    return alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--ref", required=True, help="기준 seg_list (corpus 상대 또는 절대)")
    ap.add_argument("--pool", required=True, help="후보 seg_list")
    ap.add_argument("--out", required=True, help="새 seg_list (corpus 상대 또는 절대). 이미 있으면 거부")
    ap.add_argument("--n", type=int, default=0, help="목표 수 (0 = ref 와 같은 수)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--stats_json", default="", help="ref/pool/matched 속성 행을 저장 (보고용)")
    a = ap.parse_args()
    J = lambda p: p if osp.isabs(p) else osp.join(a.corpus, p)
    out_p = J(a.out)
    if osp.exists(out_p):
        raise SystemExit(f"이미 있다 (덮어쓰기 금지): {out_p}")

    ref = attrs_for(a.corpus, read_list(J(a.ref)), a.workers)
    pool = attrs_for(a.corpus, read_list(J(a.pool)), a.workers)
    N = a.n or len(ref)
    rng = random.Random(a.seed)

    ref_pre = Counter(r["preset"] for r in ref)
    pool_by_pre = defaultdict(list)
    for r in pool:
        pool_by_pre[r["preset"]].append(r)
    presets = sorted(set(ref_pre) | set(pool_by_pre), key=str)
    caps = {k: len(pool_by_pre.get(k, [])) for k in presets}
    ideal = {k: int(round(N * ref_pre.get(k, 0) / len(ref))) for k in presets}
    # 1) preset 할당: ref 비율, cap, 재분배
    w = {k: ref_pre.get(k, 0) for k in presets}
    n_k = largest_remainder(w, N, caps)
    if sum(n_k.values()) < N:  # ref 에 있는 preset 으로 다 못 채우면 pool 에만 있는 preset 으로 (pool 비율)
        rest = N - sum(n_k.values())
        w2 = {k: caps[k] - n_k[k] for k in presets}
        extra = largest_remainder(w2, rest, {k: caps[k] - n_k[k] for k in presets})
        for k in presets:
            n_k[k] += extra[k]

    # 2)·3) preset 안 칸 할당 + 고르기
    ref_cell = defaultdict(Counter)
    for r in ref:
        ref_cell[r["preset"]][(r["aim"], r["oc"], r["subj"])] += 1
    use_rec, use_vid = Counter(), Counter()
    chosen = []
    # 고르는 순서: 후보가 빠듯한 preset 먼저 (다양성 여지가 적은 쪽이 먼저 골라야 한다)
    order = sorted([k for k in presets if n_k[k] > 0], key=lambda k: (n_k[k] / max(caps[k], 1)) * -1)
    for k in order:
        cand = list(pool_by_pre[k])
        rng.shuffle(cand)
        tie = {id(r): i for i, r in enumerate(cand)}
        by = defaultdict(list)
        for r in cand:
            by[(r["aim"], r["oc"], r["subj"])].append(r)
        target_w = ref_cell[k] if ref_cell[k] else Counter({c: len(v) for c, v in by.items()})
        # 계층: aim → oc → subj
        lvl_alloc = {(): n_k[k]}
        for depth in (1, 2, 3):
            nxt = {}
            for pre_key, cnt in lvl_alloc.items():
                subk = sorted({c[:depth] for c in set(by) | set(target_w) if c[:depth - 1] == pre_key}, key=str)
                wt = {s: sum(v for c, v in target_w.items() if c[:depth] == s) for s in subk}
                cp = {s: sum(len(v) for c, v in by.items() if c[:depth] == s) for s in subk}
                al = largest_remainder(wt, cnt, cp)
                if sum(al.values()) < cnt:
                    al2 = largest_remainder({s: cp[s] - al[s] for s in subk}, cnt - sum(al.values()),
                                            {s: cp[s] - al[s] for s in subk})
                    for s in subk:
                        al[s] += al2[s]
                nxt.update(al)
            lvl_alloc = nxt
        for cell, cnt in lvl_alloc.items():
            avail = list(by.get(cell, []))
            for _ in range(cnt):
                if not avail:
                    break
                best = min(avail, key=lambda r: (use_rec[r["rec"]], use_vid[r["video"]], tie[id(r)]))
                avail.remove(best)
                chosen.append(best)
                use_rec[best["rec"]] += 1
                use_vid[best["video"]] += 1
    assert len(chosen) == N, (len(chosen), N)
    # 출력 순서 = pool 원래 순서 (재현·대조 쉬움)
    sel = {r["line"] for r in chosen}
    lines_out = [r["line"] for r in pool if r["line"] in sel]
    os.makedirs(osp.dirname(out_p), exist_ok=True)
    with open(out_p, "w") as f:
        f.write("\n".join(lines_out) + "\n")
    print(f"wrote {out_p}: {len(lines_out)} segs, {len({r['video'] for r in chosen})} videos, "
          f"{len({r['rec'] for r in chosen})} recordings")
    short = {k: (ideal[k], caps[k]) for k in presets if ideal[k] > caps[k]}
    for k, (want, have) in sorted(short.items(), key=lambda x: str(x[0])):
        print(f"  short preset {k}: want {want} have {have} (deficit {want - have})")
    if a.stats_json:
        strip = lambda rs: [{x: r[x] for x in ("line", "video", "rec", "preset", "aim", "oc", "subj")} for r in rs]
        os.makedirs(osp.dirname(a.stats_json), exist_ok=True)
        with open(a.stats_json, "w") as f:
            json.dump({"ref": strip(ref), "pool": strip(pool), "matched": strip(chosen),
                       "n_k": {str(k): v for k, v in n_k.items()}, "ideal": {str(k): v for k, v in ideal.items()},
                       "caps": {str(k): v for k, v in caps.items()}}, f)


if __name__ == "__main__":
    main()
