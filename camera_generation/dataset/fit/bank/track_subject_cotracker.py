"""이 코드가 답하는 질문: subject (dyn anchor) 위 점들을 49 프레임 동안 2D 로 따라간 궤적은? — 일부만 보이는 첫 프레임·뒤에서 잘리는 프레임에도 강건하게.

R1033 (사용자 11-17 "추적을 돌리되 이전에 첫 프레임에 일부만 보이거나 이후 프레임에서 잘려보이면 tracking 이 잘 안되는 문제를 어떻게 해결했는지").
예전 R246 `tmp/r246/track.py` (지워짐) 를 아래 규칙 (R267c · R265 · R361 기록) 대로 다시 짠 것:
  · query = 첫 프레임만이 아니라 프레임 0·12·24·36·48 마다 그 프레임 GT SAM3 subject mask 안에서 균등 무작위 (R267c "query 를 0·12·24·36·48 에서")
    → 첫 프레임에 일부만 보여도 나중에 드러나는 부분에 점이 생긴다. mask 가 빈 query 프레임 몫은 mask 가 있는 다른 query 프레임으로 넘긴다.
  · CoTracker3 offline (scaled_offline.pth) backward_tracking=True — 각 점은 자기 query 프레임에서 앞·뒤 양쪽으로 따라간다.
  · 잘리거나 가려진 프레임은 vis=False 로 남기고, 3D 로 올릴 때 (export_subject_points.py) visible · GT mask 안 · depth 유효 · 하늘 아님 인 점만 쓴다 (R361).
  · n_pairs (인접 프레임 공통 가시점 수) 를 같이 저장 — R265 min_pairs 판정용.
출력 <out>/<video>__<anchor>.npz : tr2d (T,N,2) f32 (recon 해상도 픽셀) · vis (T,N) bool · qf (N,) query 프레임 · n_pairs (T,) · graph_root.
graph root: v6 는 out_dynpose_v5 · out_dynpose_v5nd 가 섞여 있어, 그 anchor 노드 중심이 target_track_oc 의 첫 유효 world 위치와 가장 가까운 root 를 쓴다.
env dynamicverse (cotracker 패키지 = pipeline/cotracker3). 사용: python track_subject_cotracker.py --shard k --nshard n [--videos v1,v2] [--gpu G]"""
import argparse, json, os, os.path as osp, sys, time
import numpy as np

DS = "/data1/cympyc1785/LatentCamVid/camera_generation/dataset"
C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"
E = "/data1/cympyc1785/data/DynPose-100K/eval_data/recon_and_seg"
SEG = "/data1/cympyc1785/LatentCamVid/DATA/DynPose-100K/eval_data"
ROOTS = ["out_dynpose_v5nd", "out_dynpose_v5", "out_dynpose_v5nd2"]
QF = [0, 12, 24, 36, 48]
sys.path.insert(0, f"{DS}/fit/bank")
from export_subject_points import gt_masks   # noqa: E402  (같은 GT mask 규칙: track_id ∪ merged_from)


def pick_node(v, aid, tw):
    """target_track world (T,3) 첫 유효 위치와 노드 중심이 가장 가까운 graph root 의 노드."""
    best = None
    for r in ROOTS:
        f = f"{DS}/{r}/{v}/scene_graph.json"
        if not osp.isfile(f):
            continue
        n = {x["id"]: x for x in json.load(open(f))["nodes"]}.get(aid)
        if n is None:
            continue
        cs = np.asarray(n.get("track", {}).get("center_smooth") or [n["obb"]["center"]], float)
        ok = np.isfinite(tw).all(1)
        d = float(np.linalg.norm(cs[min(np.argmax(ok), len(cs) - 1)] - tw[np.argmax(ok)])) if ok.any() else 0.0
        if best is None or d < best[0]:
            best = (d, r, n)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data1/cympyc1785/data/DynPose-LBM/cotracker_v6_r1033"); ap.add_argument("--track_file", default="target_track_oc.npz")
    ap.add_argument("--n", type=int, default=600); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--videos", default=""); ap.add_argument("--gpu", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--qframes", default="0,12,24,36,48")   # 비교용: "0" = 첫 프레임만 (예전 단순 방식)
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch, imageio
    sys.path.insert(0, "/data1/cympyc1785/pipeline/cotracker3")
    from cotracker.predictor import CoTrackerPredictor
    model = CoTrackerPredictor(checkpoint="/data1/cympyc1785/pipeline/cotracker3/checkpoints/scaled_offline.pth").cuda().eval()
    os.makedirs(a.out, exist_ok=True)
    vids = [x for x in a.videos.split(",") if x] or sorted({l.split("/")[1] for fn in ("seg_list_dynpose_train_v6.txt", "seg_list_dynpose_test_v6.txt")
                                                          for l in open(f"{C6}/{fn}") if l.strip()})
    vids = vids[a.shard::a.nshard]; st = {}; t0 = time.time()
    for i, v in enumerate(vids):
        try:
            z = np.load(f"{C6}/dynpose/{v}/da3/{a.track_file}", allow_pickle=True)
            aids = sorted({str(x) for x in z["anchor_id"] if str(x).startswith("dyn")})
            todo = [x for x in aids if not osp.isfile(f"{a.out}/{v}__{x}.npz")]
            if not todo:
                st["have"] = st.get("have", 0) + 1; continue
            r = imageio.get_reader(f"{E}/{v}/video.mp4"); fr = np.stack([np.asarray(f) for f in r])[:49]; r.close()
            T, H, W = fr.shape[:3]
            vid = torch.from_numpy(fr).permute(0, 3, 1, 2)[None].float().cuda()
            tw_all = np.asarray(z["track_world"], float); ids = np.array([str(x) for x in z["anchor_id"]])
            for aid in todo:
                pk = pick_node(v, aid, tw_all[np.where(ids == aid)[0][0]])
                if pk is None:
                    st["no_node"] = st.get("no_node", 0) + 1; continue
                _, root, node = pk
                M = gt_masks(v, node, T, H, W); rng = np.random.default_rng(a.seed)
                have = [f for f in [int(x) for x in a.qframes.split(",")] if f < T and M[f].any()]
                if not have:
                    st["no_mask"] = st.get("no_mask", 0) + 1; continue
                per = [a.n // len(have) + (1 if k < a.n % len(have) else 0) for k in range(len(have))]
                q = []
                for f, n in zip(have, per):
                    ys, xs = np.nonzero(M[f]); k = rng.choice(len(ys), n, replace=len(ys) < n)
                    q.append(np.stack([np.full(n, f), xs[k] + 0.5, ys[k] + 0.5], -1))
                q = torch.from_numpy(np.concatenate(q)).float()[None].cuda()
                with torch.no_grad():
                    tr, vis = model(vid, queries=q, backward_tracking=True)[:2]
                tr = tr[0].float().cpu().numpy(); vis = vis[0].cpu().numpy().astype(bool)
                n_pairs = np.r_[0, (vis[1:] & vis[:-1]).sum(1)]
                np.savez_compressed(f"{a.out}/{v}__{aid}.npz", tr2d=tr.astype(np.float32), vis=vis, qf=q[0, :, 0].cpu().numpy().astype(np.int16),
                                    n_pairs=n_pairs.astype(np.int32), graph_root=root)
                st["ok"] = st.get("ok", 0) + 1
            del vid; torch.cuda.empty_cache()
        except Exception as e:   # noqa: BLE001
            st["error"] = st.get("error", 0) + 1; print(f"ERR {v} {repr(e)[:160]}", flush=True)
        if (i + 1) % 50 == 0:
            print(f"[shard {a.shard}] {i + 1}/{len(vids)} {st} {time.time() - t0:.0f}s", flush=True)
    print(f"=== R1033 track shard {a.shard} DONE {st} / {len(vids)} ===", flush=True)


if __name__ == "__main__":
    main()
