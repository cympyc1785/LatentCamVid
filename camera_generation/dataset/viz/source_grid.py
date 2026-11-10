"""이 코드가 답하는 질문: test (또는 임의 seg list) 의 원본 영상들은 어떻게 생겼나 — 번호 붙인 4x4 source 격자 영상 (앵커 mask 윤곽 포함).

영상마다 한 칸: 코퍼스 `dynpose/<video>/images_4` 49 프레임 + 그 영상의 대표 object-centric 세그 앵커 mask 윤곽 (노랑).
대표 세그 = seg list 순서에서 처음 나오는 grp == oc 세그 (`prompts_cam_<name>.json`), 없으면 윤곽 없이 'free'.
칸 위 글자: `#번호 · subject · 세그 수 (oc 수) · edge N` (edge = 대표 세그 mask 가 화면 가장자리에 닿는 프레임 수).
번호는 영상 id 정렬 순서 (다시 돌려도 같다). `--videos_tsv` 를 주면 seg list 대신 그 표 (열: label · path(mp4)) 순서대로, mp4 에서 49 프레임 균등 추출 · 윤곽 없음 (keeper 처럼 코퍼스 밖 영상).
출력 `<out>/<prefix>_pNN.mp4` 16 개씩 + `<out>/index.tsv`.
앵커·mask 규칙은 `eval/pred_collision_rate._anchor_of` / `_subject_masks` 그대로 (R803).

env: vista4d (CPU 만 씀)
예시:
    cd camera_generation/dataset && python viz/source_grid.py \
        --seg_list /data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/seg_list_dynpose_test_v6.txt \
        --out /data1/cympyc1785/LatentCamVid/results/20261110_test_v6_sources --prefix test_v6
"""
import argparse, glob, json, os, os.path as osp, subprocess, sys
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

DS = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.join(DS, "eval"))
W, H = 480, 270
A = None


def _init(a):
    global A
    import pred_collision_rate as pcr
    A = a
    pcr.ARGS = pcr.build_parser().parse_args(["--out", "x", "--method", "esdf", "--graph_root", a.graph_root, "--eval_data", a.eval_data,
                                              "--corpus", a.corpus, "--prompts_name", a.prompts_name])


def videos(a):   # OrderedDict video → [keys] (seg list 순서), 영상 id 정렬
    V = OrderedDict()
    for l in open(a.seg_list):
        if l.strip():
            _, v, k = l.strip().split("/"); V.setdefault(v, []).append(k)
    return OrderedDict(sorted(V.items()))


def info(item):   # (번호, video, keys) → 칸 정보
    i, v, ks = item
    d = osp.join(A.corpus, "dynpose", v, "da3")
    try:
        cam = json.load(open(osp.join(d, A.cam_prompts)))
    except FileNotFoundError:
        cam = {}
    try:
        pr = json.load(open(osp.join(d, A.prompts_name)))
    except FileNotFoundError:
        pr = {}
    oc = [k for k in ks if cam.get(k, {}).get("grp") == "oc"]
    k = oc[0] if oc else None
    return dict(idx=i, video=v, n_seg=len(ks), n_oc=len(oc), key=k, label=(pr.get(k, {}).get("anchor_label") or "?") if k else "free")


def _mp4(path, n=49):
    import cv2
    c = cv2.VideoCapture(path); F = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        F.append(cv2.resize(f, (W, H)))
    if not F:
        return [np.zeros((H, W, 3), np.uint8)] * n
    return [F[int(round(i))] for i in np.linspace(0, len(F) - 1, n)]


def clip(it):
    import cv2
    import pred_collision_rate as pcr
    if "path" in it:
        fr = _mp4(it["path"]); t = f"#{it['idx']} {it['label']}"
        for f in fr:
            cv2.rectangle(f, (0, 0), (W, 22), (0, 0, 0), -1); cv2.putText(f, t, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return fr, None
    fr = [cv2.resize(cv2.imread(f), (W, H)) for f in sorted(glob.glob(osp.join(A.corpus, "dynpose", it["video"], "images_4", "*.png")))[:49]]
    if not fr:
        fr = [np.zeros((H, W, 3), np.uint8)] * 49
    edge = None
    if it["key"] is not None:
        try:
            n = f"dynpose_{it['video']}_{it['key']}"
            M = pcr._subject_masks(it["video"], pcr._anchor_of(it["video"], n), len(fr), H, W)
            edge = int((M[:, 0].any(1) | M[:, -1].any(1) | M[:, :, 0].any(1) | M[:, :, -1].any(1)).sum())
            for f, m in zip(fr, M):
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(f, cs, -1, (0, 255, 255), 2)
        except Exception:
            pass
    t = f"#{it['idx']} {it['label']} | {it['n_seg']} seg ({it['n_oc']} oc)" + (f" | edge {edge}" if edge is not None else "")
    for f in fr:
        cv2.rectangle(f, (0, 0), (W, 22), (0, 0, 0), -1); cv2.putText(f, t, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return fr, edge


def page(args):
    p, items = args
    import imageio_ffmpeg
    res = [clip(it) for it in items]; cl = [r[0] for r in res]; T = min(len(c) for c in cl)
    while len(cl) < 16:
        cl.append([np.zeros((H, W, 3), np.uint8)] * T)
    out = osp.join(A.out, f"{A.prefix}_p{p:02d}.mp4")
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W * 4}x{H * 4}", "-r", str(A.fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], stdin=subprocess.PIPE)
    for t in range(T):
        ff.stdin.write(np.vstack([np.hstack([cl[r * 4 + c][t] for c in range(4)]) for r in range(4)]).tobytes())
    ff.stdin.close(); ff.wait()
    return p, [r[1] for r in res]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg_list", default=None); ap.add_argument("--videos_tsv", default=None); ap.add_argument("--out", required=True); ap.add_argument("--prefix", default="src")
    ap.add_argument("--corpus", default="/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full")
    ap.add_argument("--graph_root", default=osp.join(DS, "out_dynpose_v5nd")); ap.add_argument("--eval_data", default="/data1/cympyc1785/data/DynPose-100K-nd")
    ap.add_argument("--prompts_name", default="prompts_vlmfin.json"); ap.add_argument("--cam_prompts", default="prompts_cam_vlmfin.json")
    ap.add_argument("--fps", type=int, default=12); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); _init(a)
    if a.videos_tsv:
        import csv
        items = [dict(idx=i, label=r["label"], path=r["path"], video=r.get("video", ""), n_seg="", n_oc="", key="") for i, r in enumerate(csv.DictReader(open(a.videos_tsv), delimiter="\t"), 1)]
    else:
        V = videos(a); items = [info((i, v, ks)) for i, (v, ks) in enumerate(V.items(), 1)]
    pages = [(p // 16 + 1, items[p:p + 16]) for p in range(0, len(items), 16)]
    edges = {}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a,)) as ex:
        for p, e in ex.map(page, pages):
            for it, x in zip(pages[p - 1][1], e):
                edges[it["idx"]] = x
            print(f"page {p}/{len(pages)}", flush=True)
    with open(osp.join(a.out, "index.tsv"), "w") as f:
        f.write("idx\tpage\tvideo\tsubject\tn_seg\tn_oc\trep_key\tedge_frames\n" if not a.videos_tsv else "idx\tpage\tlabel\tvideo\tpath\n")
        for it in items:
            if a.videos_tsv:
                f.write(f"{it['idx']}\t{(it['idx'] - 1) // 16 + 1}\t{it['label']}\t{it['video']}\t{it['path']}\n"); continue
            f.write(f"{it['idx']}\t{(it['idx'] - 1) // 16 + 1}\t{it['video']}\t{it['label']}\t{it['n_seg']}\t{it['n_oc']}\t{it['key']}\t{edges.get(it['idx'])}\n")
    print("done", len(items), "videos →", a.out)


if __name__ == "__main__":
    main()
