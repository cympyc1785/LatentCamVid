"""CineSync v1 prep — 이 코드가 답하는 질문: "장면 X 의 표준 데이터 (카메라·subject·세그·문장·GT·각종 캐시) 가 CineSync 에 준비돼 있나, 없으면 채운다."

규약: repo SPECS.md §1 (CineSync v1). 저장소 = /data1/cympyc1785/data/CineSync/<dataset>/<video_id>/.
- 작은 표준 파일 (meta.json · camera.npz · subjects.json/npz · segments.json · segments_gt.npz) 은 새로 쓴다.
- 큰 파일 (프레임 · depth · mask · cloud · ESDF · graph · baseline 캐시) 은 v1 에서 복사하지 않고 meta.json 의 `src` 에 원 경로만 적는다
  (파일 수·용량 한도; 정리 단계에서 옮긴다). symlink 를 만들지 않는다.
- 좌표: 모두 OpenCV c2w, world = source 첫 프레임 카메라 (v6 da3 pose.npz 규약 그대로; 11-14 ref json 과 대조 확인).
- 원본은 읽기만 (v5f 원본·worldtraj 쓰기 금지).

사용 예:
  python camera_generation/dataset/cinesync/prep.py --dataset v6 --videos <id,...>|--video_list <file> --stage all
  python camera_generation/dataset/cinesync/prep.py --dataset v6 --stage splits      # split 목록 (seg_list_* → splits/*.txt)
  python camera_generation/dataset/cinesync/prep.py --stage index                    # index.tsv 갱신
  python camera_generation/dataset/cinesync/prep.py --dataset v6 --videos <id> --stage check   # 원본과 대조
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = "/data1/cympyc1785/data/CineSync"
SCHEMA = 1
REPO = "/data1/cympyc1785/LatentCamVid"
SRC = {   # dataset → 원본 위치 (읽기만)
    "v6": dict(corpus="/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full",
               seg="/data1/cympyc1785/data/DynPose-100K-nd/eval_data/seg_instances",
               recon="/data1/cympyc1785/data/DynPose-100K/eval_data/recon_and_seg",
               scene=f"{REPO}/camera_generation/dataset/out_dynpose_v5nd",
               clip="/data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm/clip8x8_r945",
               rgbd=f"{REPO}/tmp/r820/out/gendop/rgbd"),
}
SPLITS_V6 = {   # splits/<name>.txt ← 원 seg list (줄 = dynpose/<video>/<key>)
    "v6_train": "seg_list_dynpose_train_v6.txt", "v6_test": "seg_list_dynpose_test_v6.txt",
    "v6_test_legacy7392": "seg_list_dynpose_test.txt", "v6_train_frac25": "seg_list_dynpose_train_v6_frac25.txt",
    "v6_train_frac50": "seg_list_dynpose_train_v6_frac50.txt",
}


def vdir(ds, v):
    return f"{ROOT}/{ds}/{v}"


def jload(p, default=None):
    try:
        return json.load(open(p))
    except Exception:
        return default


def write_json(p, obj):
    tmp = p + ".tmp"; json.dump(obj, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, p)


def save_npz(p, **arrs):
    tmp = p + ".tmp.npz"; np.savez_compressed(tmp, **arrs); os.replace(tmp, p)


def meta_path(ds, v):
    return f"{vdir(ds, v)}/meta.json"


def get_meta(ds, v):
    return jload(meta_path(ds, v), {"schema": SCHEMA, "dataset": ds, "video": v, "ready": {}, "src": {}, "log": []})


def put_meta(ds, v, m, stage):
    m["log"] = (m.get("log", []) + [{"stage": stage, "t": time.strftime("%Y-%m-%d %H:%M:%S"), "by": "cinesync/prep.py"}])[-20:]
    write_json(meta_path(ds, v), m)


# ---------------------------------------------------------------- stages (v6)
def st_ingest(ds, v, force=False):
    """camera.npz (c2w·K·S) + 원본 경로 (frames·depth·masks·scene·baseline) 기록."""
    S = SRC[ds]; da3 = f"{S['corpus']}/dynpose/{v}/da3"; os.makedirs(vdir(ds, v), exist_ok=True); m = get_meta(ds, v)
    if m["ready"].get("camera") and not force:
        return "skip"
    p = np.load(f"{da3}/pose.npz"); E = p["extrinsics"].astype(np.float64)               # (T,3,4) OpenCV w2c, world = 첫 프레임 카메라
    W2C = np.tile(np.eye(4), (len(E), 1, 1)); W2C[:, :3, :] = E; C2W = np.linalg.inv(W2C)
    sdir = f"{da3}/avg_scale_context_first_cam"; Sk = {f[:-5]: float(jload(f"{sdir}/{f}")) for f in sorted(os.listdir(sdir)) if f.endswith(".json")} if os.path.isdir(sdir) else {}
    Sv = float(np.median(list(Sk.values()))) if Sk else float("nan")
    save_npz(f"{vdir(ds, v)}/camera.npz", c2w=C2W.astype(np.float32), K=p["intrinsics"].astype(np.float32), S=np.float32(Sv))
    img = f"{S['corpus']}/dynpose/{v}/images_4"; n = len([f for f in os.listdir(img) if f.endswith(".png")]) if os.path.isdir(img) else 0
    src = {"frames": img if n else None, "depth": f"{da3}/dense_depth378.npz", "masks": f"{S['seg']}/{v}" if os.path.isdir(f"{S['seg']}/{v}") else None,
           "recon": f"{S['recon']}/{v}" if os.path.isdir(f"{S['recon']}/{v}") else None,
           "cloud": f"{S['scene']}/{v}/cloud.npz", "esdf": f"{S['scene']}/{v}/esdf_cache.npz", "graph": f"{S['scene']}/{v}/scene_graph.json",
           "gravity": f"{S['scene']}/{v}/geocalib_gravity.json", "gendop_clip8x8": f"{S['clip']}/{v}.npz", "gendop_rgbd": f"{S['rgbd']}/{v}",
           "corpus_da3": da3}
    src = {k: (x if (x and os.path.exists(x)) else None) for k, x in src.items()}
    h, w = (int(2 * p["intrinsics"][0, 1, 2]), int(2 * p["intrinsics"][0, 0, 2]))
    m.update(n_frames=int(len(E)), hw=[h, w], S=Sv, S_per_key=Sk, src=src)
    m["ready"].update(camera=True, frames=bool(src["frames"]), depth=bool(src["depth"]), masks=bool(src["masks"]), cloud=bool(src["cloud"]),
                      esdf=bool(src["esdf"]), graph=bool(src["graph"]), gendop_clip=bool(src["gendop_clip8x8"]), gendop_rgbd=bool(src["gendop_rgbd"]))
    put_meta(ds, v, m, "ingest"); return "ok"


def st_subjects(ds, v, force=False):
    """subjects.json/npz ← target_track(_oc)·subject_box(_oc)·subject_text_fin (세그 key → anchor). 같은 anchor 는 한 번만."""
    m = get_meta(ds, v)
    if m["ready"].get("subjects") and not force:
        return "skip"
    da3 = f"{SRC[ds]['corpus']}/dynpose/{v}/da3"; arrs, subj = {}, {}
    txt = jload(f"{da3}/subject_text_fin.json", {}) or jload(f"{da3}/subject_text.json", {})
    for sfx in ("_oc", ""):   # _oc 판 (학습 config 가 쓰는 것) 우선
        tf, bf = f"{da3}/target_track{sfx}.npz", f"{da3}/subject_box{sfx}.npz"
        if not (os.path.exists(tf) and os.path.exists(bf)):
            continue
        t, b = np.load(tf, allow_pickle=True), np.load(bf, allow_pickle=True)
        for i, (k, a) in enumerate(zip(t["keys"], t["anchor_id"])):
            a = str(a)
            if not a or a in subj or not bool(t["valid"][i]):
                continue
            j = list(b["keys"]).index(k) if k in list(b["keys"]) else None
            arrs[f"track__{a}"] = t["track_world"][i].astype(np.float32)
            if j is not None and bool(b["valid"][j]):
                arrs[f"axes__{a}"] = b["axes_world"][j].astype(np.float32)
            tx = (txt.get(str(k)) or {}) if isinstance(txt, dict) else {}
            subj[a] = dict(anchor=a, kind=a.split("_")[0], text=tx.get("text", "") if tx.get("anchor", a) == a else "", src_key=str(k),
                           src_file=os.path.basename(tf), ready=dict(track=True, obb=f"axes__{a}" in arrs, text=bool(tx.get("text"))))
    if arrs:
        save_npz(f"{vdir(ds, v)}/subjects.npz", **arrs)
    write_json(f"{vdir(ds, v)}/subjects.json", {"anchors": list(subj.values())})
    m["ready"]["subjects"] = bool(subj); m["n_subjects"] = len(subj); put_meta(ds, v, m, "subjects"); return f"ok {len(subj)}"


def st_segments(ds, v, force=False):
    """segments.json (preset·aim·anchor·문장) + segments_gt.npz (GT c2w)."""
    m = get_meta(ds, v)
    if m["ready"].get("segments") and not force:
        return "skip"
    da3 = f"{SRC[ds]['corpus']}/dynpose/{v}/da3"
    P = jload(f"{da3}/prompts_vlmfin.json", {}); TG = jload(f"{da3}/prompts_tagpl.json", {}) or {}
    tp = np.load(f"{da3}/target_poses.npz", allow_pickle=True); keys = [str(k) for k in tp["keys"]]
    gt = {f"c2w__{k}": np.linalg.inv(tp["extrinsics"][i].astype(np.float64)).astype(np.float32) for i, k in enumerate(keys)}
    segs = []
    for k in keys:
        p = P.get(k, {}); vid = str(tp["variant_id"][keys.index(k)]); tg = TG.get(k, {}) if isinstance(TG, dict) else {}
        tag = tg.get("prompt_camera_with_scene_video", {}).get("concise") if isinstance(tg, dict) else None
        segs.append(dict(key=k, frame_idx=p.get("frame_idx"), preset=p.get("preset"), aim=p.get("aim"), anchor=vid.split("__")[0],
                         anchor_label=p.get("anchor_label"), variant_id=vid, text_vlm=(p.get("prompt_camera_with_scene_video") or {}).get("concise"),
                         text_tag=tag or (tg.get("concise") if isinstance(tg, dict) else None), S=m.get("S_per_key", {}).get(k),
                         gt_src="target_poses.npz", hole_fraction=p.get("hole_fraction"), subject_visible_frac=p.get("subject_visible_frac")))
    save_npz(f"{vdir(ds, v)}/segments_gt.npz", **gt); write_json(f"{vdir(ds, v)}/segments.json", {"segments": segs})
    m["ready"]["segments"] = True; m["ready"]["text_vlm"] = all(s["text_vlm"] for s in segs); m["ready"]["text_tag"] = all(s["text_tag"] for s in segs)
    m["n_segments"] = len(segs); put_meta(ds, v, m, "segments"); return f"ok {len(segs)}"


def st_check(ds, v, force=False):
    """원본과 대조: camera c2w ↔ pose.npz, GT ↔ target_poses, subject track ↔ target_track."""
    da3 = f"{SRC[ds]['corpus']}/dynpose/{v}/da3"; d = vdir(ds, v); out = {}
    c = np.load(f"{d}/camera.npz"); p = np.load(f"{da3}/pose.npz"); W = np.tile(np.eye(4), (len(c["c2w"]), 1, 1)); W[:, :3, :] = p["extrinsics"]
    out["camera_maxabs"] = float(np.abs(np.linalg.inv(c["c2w"].astype(np.float64)) - W).max())
    g = np.load(f"{d}/segments_gt.npz"); tp = np.load(f"{da3}/target_poses.npz")
    out["gt_maxabs"] = max(float(np.abs(np.linalg.inv(g[f"c2w__{k}"].astype(np.float64)) - tp["extrinsics"][i]).max()) for i, k in enumerate(tp["keys"]))
    return json.dumps(out)


STAGES = {"ingest": st_ingest, "subjects": st_subjects, "segments": st_segments, "check": st_check}


def run_one(args):
    ds, v, stages, force = args; res = {}
    for s in stages:
        try:
            res[s] = STAGES[s](ds, v, force)
        except Exception as ex:
            res[s] = f"ERR {type(ex).__name__}: {ex}"
    return v, res


def st_splits(ds):
    os.makedirs(f"{ROOT}/splits", exist_ok=True); n = {}
    for name, f in SPLITS_V6.items():
        L = [l.strip() for l in open(f"{SRC[ds]['corpus']}/{f}") if l.strip()]
        write_lines = [f"{ds}/{x.split('/')[1]}/{x.split('/')[2]}" for x in L]
        open(f"{ROOT}/splits/{name}.txt", "w").write("\n".join(write_lines) + "\n"); n[name] = len(write_lines)
    return n


def st_index():
    rows = ["dataset\tvideo\tn_frames\tS\tn_segments\tn_subjects\t" + "\t".join(READY_COLS)]
    for ds in sorted(x for x in os.listdir(ROOT) if os.path.isdir(f"{ROOT}/{x}") and x != "splits"):
        for v in sorted(os.listdir(f"{ROOT}/{ds}")):
            m = jload(f"{ROOT}/{ds}/{v}/meta.json")
            if not m:
                continue
            r = m.get("ready", {})
            rows.append("\t".join([ds, v, str(m.get("n_frames", "")), f"{m.get('S', float('nan')):.4f}", str(m.get("n_segments", "")), str(m.get("n_subjects", ""))]
                                  + ["1" if r.get(c) else "0" for c in READY_COLS]))
    open(f"{ROOT}/index.tsv", "w").write("\n".join(rows) + "\n"); return len(rows) - 1


READY_COLS = ["camera", "frames", "depth", "masks", "cloud", "esdf", "graph", "subjects", "segments", "text_vlm", "text_tag", "gendop_clip", "gendop_rgbd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="v6", choices=sorted(SRC)); ap.add_argument("--videos", default=""); ap.add_argument("--video_list", default="")
    ap.add_argument("--stage", required=True, help="all | ingest,subjects,segments | check | splits | index")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True); open(f"{ROOT}/SCHEMA_VERSION", "w").write(f"{SCHEMA}\n")
    if a.stage == "splits":
        print(st_splits(a.dataset)); return
    if a.stage == "index":
        print("index rows", st_index()); return
    vids = [x for x in a.videos.split(",") if x] + ([l.strip().split("/")[-1] if l.count("/") < 2 else l.strip().split("/")[1] for l in open(a.video_list) if l.strip()] if a.video_list else [])
    vids = list(dict.fromkeys(vids))
    stages = ["ingest", "subjects", "segments"] if a.stage == "all" else a.stage.split(",")
    with ProcessPoolExecutor(a.workers) as ex:
        for v, res in ex.map(run_one, [(a.dataset, v, stages, a.force) for v in vids]):
            print(v, res, flush=True)
    print("index rows", st_index())


if __name__ == "__main__":
    main()
