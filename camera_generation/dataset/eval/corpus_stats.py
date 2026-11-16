"""이 코드가 답하는 질문: 우리 코퍼스(v5f 등)는 논문 표에 뭐라고 적나 — 세그먼트·영상·preset 어휘·
subject 종류가 각각 몇 개인가, 그리고 split 별로 어떻게 갈리나?

`.claude/dataset_v1_vs_v5f.md` 가 같은 수치를 한 번 손으로 냈다 (2026-10-21). 두 번째라 승격한다.
출처는 코퍼스의 `dynpose/<video>/da3/prompts.json` (세그먼트별 preset·aim·anchor_label·가림률) 과
`seg_list_*.txt` (split). 뱅크 CSV 가 아니라 **코퍼스에 실제로 구워진 것**을 센다 — 학습이 본 것과 같다.

예시:
    python3 eval/corpus_stats.py                              # v5f_all noroll train+test
    python3 eval/corpus_stats.py --corpus <...v5f50k> --split_prefix seg_list_dynpose_s91_noroll
"""
import argparse
import json
import os.path as osp
from collections import Counter, defaultdict
from multiprocessing import Pool

DEF_CORPUS = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_all"


def preset_class(name):
    """preset -> 'free-moving' | 'subject-centric'(= object-centric).

    **판정은 여기서 하지 않는다** — 단일 출처는 `lbm/preset_groups.is_object_centric`
    (사용자 11-03 "진짜 subject 위치가 영향을 주는지를 기준으로 나누자" · **"B 도 free-moving"**).
    `track_|orbit_|crane_|push_in_arc_|pull_out_arc_` 접두사거나 이름에 `look_at` 이 있으면
    object-centric 이고, 비-track `dolly`·`pedestal`·그 조합(B: 크기만 앵커 면적 사다리로
    정함)은 free-moving 이다. `presets.py` 의 `aim` 으로 가르면 안 된다 — `track_pedestal_up_dolly_in`
    처럼 `aim="free"` 인 object-centric 이 19 종 있다.
    """
    import sys
    root = osp.dirname(osp.dirname(osp.abspath(__file__)))   # camera_generation/dataset
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from lbm.preset_groups import is_object_centric
    except Exception as e:
        if not getattr(preset_class, "_warned", False):
            print(f"  [warn] lbm.preset_groups 를 못 읽어 분류를 건너뛴다: {e}")
            preset_class._warned = True
        return None
    return "subject-centric" if is_object_centric(name) else "free-moving"


def is_static_preset(name):
    """`STATIC_PRESETS` — 카메라 자체 이동 성분 0 (τ 이분법을 건너뛴다). 위 분류와 직교한다."""
    import sys
    root = osp.dirname(osp.dirname(osp.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from lbm.presets import STATIC_PRESETS
    except Exception:
        return False
    return name in STATIC_PRESETS


def load_video(args):
    corpus, vid = args
    p = osp.join(corpus, "dynpose", vid, "da3", "prompts.json")
    try:
        with open(p, encoding="utf-8") as f:
            return vid, json.load(f)
    except Exception:
        return vid, None


def read_split(path):
    """seg_list 한 줄 = 'dynpose/<video>/<idx>' -> (video, idx)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split("/")
            if len(parts) >= 3:
                out.append((parts[-2], parts[-1]))
    return out


def summarize(name, segs, meta, preset_top=15):
    vids = {v for v, _ in segs}
    preset, aim, subj, track = Counter(), Counter(), Counter(), 0
    hole, vis, area, missing = [], [], [], 0
    per_vid = Counter()
    for v, i in segs:
        per_vid[v] += 1
        m = (meta.get(v) or {}).get(i)
        if m is None:
            missing += 1
            continue
        p = m.get("preset") or m.get("preset_raw") or "?"
        preset[p] += 1
        aim[m.get("aim", "?")] += 1
        if m.get("anchor_label"):
            subj[m["anchor_label"]] += 1
        if "track" in p:
            track += 1
        for key, acc in (("hole_fraction", hole), ("subject_visible_frac", vis),
                         ("subject_area_med", area)):
            if isinstance(m.get(key), (int, float)):
                acc.append(m[key])
    n = len(segs)
    print(f"\n{'='*78}\n{name}\n{'='*78}")
    print(f"  세그먼트          {n:>9,}")
    print(f"  고유 영상         {len(vids):>9,}   (영상당 {n/max(len(vids),1):.2f} 세그먼트, 최대 {max(per_vid.values()) if per_vid else 0})")
    print(f"  preset 어휘       {len(preset):>9,}")
    print(f"  subject 종류      {len(subj):>9,}   (anchor_label 고유)")
    if missing:
        print(f"  prompts.json 없음 {missing:>9,}  ← 아래 분해에서 빠짐")
    tot = sum(aim.values()) or 1
    print(f"\n  aim        " + "  ".join(f"{k} {c:,} ({c/tot*100:.1f}%)" for k, c in aim.most_common()))
    print(f"  track 계열  {track:,} ({track/tot*100:.1f}%)   비-track {tot-track:,} ({(tot-track)/tot*100:.1f}%)")
    for lbl, acc in (("hole_fraction", hole), ("subject_visible_frac", vis), ("subject_area_med", area)):
        if acc:
            acc = sorted(acc)
            q = lambda f: acc[min(int(f*len(acc)), len(acc)-1)]
            print(f"  {lbl:22s} median {q(.5):.4f}   p10 {q(.1):.4f}   p90 {q(.9):.4f}   n={len(acc):,}")
    cls, stat = Counter(), Counter()
    cls_presets, stat_presets = defaultdict(set), defaultdict(set)
    for p, c in preset.items():
        k = preset_class(p)
        if k:
            cls[k] += c
            cls_presets[k].add(p)
            if is_static_preset(p):
                stat[k] += c
                stat_presets[k].add(p)
    if cls:
        # 상호배타 3분류: static(STATIC_PRESETS)을 먼저 떼고 나머지를 is_object_centric 으로 가른다.
        print(f"\n  분류 (static / free-moving / subject-centric)")
        ns = sum(stat.values())
        print(f"     {'static':18s} preset {sum(len(v) for v in stat_presets.values()):3d} 종   {ns:8,}  ({ns/tot*100:5.2f}%)"
              f"   [free {stat['free-moving']:,} / subject {stat['subject-centric']:,}]")
        for k in ("free-moving", "subject-centric"):
            if k in cls:
                n, np_ = cls[k] - stat[k], len(cls_presets[k]) - len(stat_presets[k])
                print(f"     {k:18s} preset {np_:3d} 종   {n:8,}  ({n/tot*100:5.2f}%)")
        print(f"     (static 포함 2분류: free-moving {cls['free-moving']:,} / "
              f"subject-centric {cls['subject-centric']:,} — lbm/preset_groups 기준)")

    top = preset.most_common() if preset_top <= 0 else preset.most_common(preset_top)
    head = f"전체 {len(preset)} 종" if preset_top <= 0 else f"상위 {preset_top} (전체 {len(preset)} 종)"
    print(f"\n  preset {head}")
    for p, c in top:
        print(f"     {p:38s} {c:7,}  ({c/tot*100:5.2f}%)")
    if len(top) < len(preset):
        print(f"     … 그 외 {len(preset)-len(top)} 종 {sum(c for _, c in preset.most_common()[len(top):]):,}")
    print(f"\n  subject 상위 15 (전체 {len(subj)} 종)")
    row = [f"{s}({c:,})" for s, c in subj.most_common(15)]
    print("     " + ", ".join(row))
    return dict(n=n, videos=len(vids), presets=len(preset), subjects=len(subj))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=DEF_CORPUS)
    ap.add_argument("--split_prefix", default="seg_list_dynpose_s91_noroll")
    ap.add_argument("--sides", default="train,test")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--preset_top", type=int, default=15,
                    help="preset 분포를 몇 종까지 찍나. 0 이면 전체 (기본 15 = 기존 동작)")
    ap.add_argument("--group_video_prefix", default="",
                    help="영상 이름 접두사로 각 split 을 둘로 쪼개 추가 집계 (예 v6+TRUMANS 합본의 'tru_')")
    a = ap.parse_args()

    splits = {}
    for side in a.sides.split(","):
        p = osp.join(a.corpus, f"{a.split_prefix}_{side}.txt")
        if not osp.isfile(p):
            print(f"[skip] {p} 없음")
            continue
        splits[side] = read_split(p)
        print(f"{side:6s} {len(splits[side]):,} 세그먼트  <- {osp.basename(p)}")
    if not splits:
        raise SystemExit("split 파일을 못 찾았다")

    vids = sorted({v for s in splits.values() for v, _ in s})
    print(f"\nprompts.json 읽는 중: 영상 {len(vids):,}개 …")
    with Pool(a.jobs) as pool:
        meta = {v: m for v, m in pool.imap_unordered(
            load_video, [(a.corpus, v) for v in vids], chunksize=32) if m is not None}
    print(f"  읽음 {len(meta):,} / {len(vids):,}")

    rows = {}
    base = osp.basename(a.corpus)
    for side, segs in splits.items():
        rows[side] = summarize(f"{base}  —  {side}", segs, meta, a.preset_top)
        pre = a.group_video_prefix
        if pre:
            groups = ((f"{pre}*", [x for x in segs if x[0].startswith(pre)]),
                      (f"non-{pre}", [x for x in segs if not x[0].startswith(pre)]))
            for gname, sel in groups:
                if sel:
                    rows[f"{side} / {gname}"] = summarize(
                        f"{base}  —  {side} / {gname}", sel, meta, a.preset_top)
    if len(splits) > 1:
        allsegs = [x for v in splits.values() for x in v]
        rows["all"] = summarize(f"{base}  —  train+test 합", allsegs, meta, a.preset_top)

    print(f"\n{'='*78}\n논문 표용 요약\n{'='*78}")
    print(f"{'split':10s} {'세그먼트':>10} {'영상':>8} {'preset':>8} {'subject':>9} {'프레임':>12}")
    for k, r in rows.items():
        print(f"{k:10s} {r['n']:10,} {r['videos']:8,} {r['presets']:8,} {r['subjects']:9,} {r['n']*49:12,}")


if __name__ == "__main__":
    main()
