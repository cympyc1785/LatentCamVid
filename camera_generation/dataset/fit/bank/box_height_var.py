"""이 코드가 답하는 질문: subject box 의 높이를 프레임마다 (앉고 서는 자세 변화대로) 바꾸려면 프레임별 높이가 얼마인가?

사용자 11-03 "v5f 는 변동 box 일단 돌려놔보자". graph 의 subject OBB 는 전 프레임 점을 모은 크기 하나라 자세가 바뀌어도 고정이다
(TRUMANS 는 GT mesh AABB 가 프레임마다 있다). 여기서는 graph 와 **같은 점 추출** (`scene_graph.instances.build_instances`:
depth mode·꼬리 자르기 + 반경 이상치 제거) 으로 앵커 노드 (merged_from 같은 kind 포함) 의 프레임별 G 점을 다시 올리고
**중력 축 높이만** 잰다 (가로·깊이는 단일 시점에서 앞면만 보여 믿기 어려워 고정 그대로 둔다).
  높이 = z 의 q98 − q02 (graph `--obb_trim_quantile 0.02` 와 같은 분위)
  못 믿는 프레임 (점 < 50 · 화면 위/아래 잘림 상태가 영상 다수 프레임과 다름) → 가장 가까운 믿을 프레임 값, 그 뒤 5 프레임 중앙값
  비율 h_t / graph extent_z 는 [0.3, 1.6] 로 자른다 (깊이 튐 방지)
출력: <out_root>/<video>/box_height_var.json = {"format": "box_height_var_v1", "nodes": {node_id: {"h": [T], "reliable": [T], "h_graph": float}}}
소비: fit/bank/export_target_track.py --box_height_var box_height_var.json --box_out_name subject_box_var.npz
env: vista4d. 사용: python fit/bank/box_height_var.py --videos <file> --eval_data <DynPose-100K-nd> --graph_root out_dynpose_v5nd --corpus <v5f_all> [--workers 8]"""
import json
import os
import sys
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from os import path

import numpy as np

HERE = path.dirname(path.dirname(path.dirname(path.abspath(__file__))))
sys.path.insert(0, HERE)
VISTA4D = "/data1/cympyc1785/LatentCamVid/video_generation/models/Vista4D"


def node_tracks(node):
    ids = {int(node["track_id"])}
    for t in node.get("merged_from") or []:
        k, _, n = str(t).partition("#")
        if k == node["kind"] and n.isdigit():
            ids.add(int(n))
    return ids


def anchors_of(corpus, video):
    d = path.join(corpus, "dynpose", video, "da3")
    out = set()
    for name in ("prompts_v2_ra.json", "prompts_v2.json"):
        p = path.join(d, name)
        if path.isfile(p):
            out |= {str(e["variant_id"]).split("__")[0] for e in json.load(open(p)).values()}
    return out


def one(job):
    video, a = job
    from scene_graph.io import load_scene
    from scene_graph.instances import build_instances
    g_path = path.join(a["graph_root"], video, "scene_graph.json")
    if not path.isfile(g_path):
        g_path = path.join(a["graph_fallback"], video, "scene_graph.json")
    graph = json.load(open(g_path)); T = graph["num_frames"]
    nodes = {n["id"]: n for n in graph["nodes"]}
    want = [nodes[x] for x in anchors_of(a["corpus"], video) if x in nodes]
    stat = set(json.load(open(a["static_tracks"])).get(video, [])) if a.get("static_tracks") and path.isfile(a["static_tracks"]) else set()
    if not want:
        return video, "no anchor"
    ed = a["eval_data"] if path.isdir(path.join(a["eval_data"], "eval_data", "recon_and_seg", video)) else a["eval_fallback"]
    recon = load_scene(ed, video, VISTA4D)
    T_gw = np.asarray(graph["frames"]["T_gw"], dtype=np.float64); S = float(graph["scale"]["S"])
    select = {(n["kind"], t) for n in want for t in node_tracks(n)}
    inst = {(i["kind"], i["track_id"]): i for i in build_instances(recon, T_gw, S, select=select)}
    H = recon["depths"].shape[1]
    out = {}
    for n in want:
        if n["kind"] != "dyn" or n.get("track_id") in stat or n.get("moving_vlm_static"):
            # 정지 물체 (static 노드 · R715 정지 판정 dyn) 는 자세가 안 바뀐다 — 프레임별 측정 노이즈 (±15%) 를 넣지 않고 graph 높이 고정
            out[n["id"]] = {"h": [round(float(n["obb"]["extent"][2]), 5)] * T, "reliable": [False] * T, "h_graph": float(n["obb"]["extent"][2]), "fixed": True}
            continue
        h_graph = float(n["obb"]["extent"][2]); h = np.full(T, np.nan); rel = np.zeros(T, bool); cutf = np.zeros(T, bool)
        for f in range(T):
            pts = [inst[(n["kind"], t)]["points_by_frame"][f] for t in node_tracks(n)
                   if (n["kind"], t) in inst and f in inst[(n["kind"], t)]["points_by_frame"]]
            if not pts:
                continue
            p = np.concatenate(pts)
            if len(p) < 50:
                continue
            boxes = [b for t in node_tracks(n) if (n["kind"], t) in inst
                     for ff, b in zip(inst[(n["kind"], t)]["frames"], inst[(n["kind"], t)]["boxes_xyxy"]) if ff == f]
            cut = any(b[1] <= 2 or b[3] >= H - 3 for b in boxes)
            h[f] = float(np.quantile(p[:, 2], 0.98) - np.quantile(p[:, 2], 0.02)); rel[f] = True; cutf[f] = cut
        # 잘림 판정: 가까이 찍은 사람은 거의 모든 프레임에서 화면 아래에 걸린다 → 다수 프레임과 잘림 상태가 같으면 같은 영상 안에서 비교 가능,
        # 상태가 바뀌는 프레임 (들어오거나 나가며 잘림이 생긴·풀린 프레임) 만 못 믿는다
        if rel.any():
            maj = cutf[rel].mean() >= 0.5
            rel &= (cutf == maj)
        good = np.where(rel & np.isfinite(h))[0]
        if len(good) == 0:
            hh = np.full(T, h_graph)
        else:
            hh = np.array([h[good[np.abs(good - f).argmin()]] for f in range(T)])
            hh = np.array([np.median(hh[max(0, f - 2):f + 3]) for f in range(T)])
            hh = np.clip(hh, 0.3 * h_graph, 1.6 * h_graph)
        out[n["id"]] = {"h": [round(float(x), 5) for x in hh], "reliable": rel.tolist(), "h_graph": h_graph}
    od = path.join(a["out_root"], video); os.makedirs(od, exist_ok=True)
    json.dump({"format": "box_height_var_v1", "video": video, "nodes": out}, open(path.join(od, a["out_name"]), "w"))
    return video, f"ok {len(out)}"


def main(args):
    vs = [x for x in open(args.videos).read().split() if x]
    a = {k: getattr(args, k) for k in ("graph_root", "graph_fallback", "corpus", "eval_data", "eval_fallback", "out_root", "out_name", "static_tracks")}
    todo = [v for v in vs if args.overwrite or not path.isfile(path.join(args.out_root, v, args.out_name))]
    print(f"영상 {len(vs)} · 남음 {len(todo)}", flush=True); n = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for v, r in ex.map(one, [(v, a) for v in todo], chunksize=1):
            n += 1
            if n % 200 == 0 or not r.startswith("ok"):
                print(f"  [{n}/{len(todo)}] {v} {r}", flush=True)
    print("=== box_height_var DONE ===", flush=True)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--graph_root", default=path.join(HERE, "out_dynpose_v5nd"))
    ap.add_argument("--graph_fallback", default=path.join(HERE, "out_dynpose_v5"))
    ap.add_argument("--corpus", default="/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_all")
    ap.add_argument("--eval_data", default="/data1/cympyc1785/LatentCamVid/DATA/DynPose-100K-nd")
    ap.add_argument("--eval_fallback", default="/data1/cympyc1785/LatentCamVid/DATA/DynPose-100K")
    ap.add_argument("--out_root", default=path.join(HERE, "out_dynpose_v5nd"))
    ap.add_argument("--out_name", default="box_height_var.json")
    ap.add_argument("--static_tracks", default="/data1/cympyc1785/LatentCamVid/tmp/r717/static_tracks_all.json")   # R715 정지 판정 트랙 (높이 고정)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    main(ap.parse_args())
