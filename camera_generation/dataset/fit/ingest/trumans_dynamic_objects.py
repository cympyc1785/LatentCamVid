"""TRUMANS 렌더 클립의 dynamic mask 에 **사람이 움직인 물체**를 더한다 (재렌더 없이 후처리).

이 코드가 답하는 질문: "TRUMANS 클립에서 사람 말고 실제로 움직인 물체는 무엇이고, 그 물체가 dynamic mask·instance 에 들어갔나".
사용자 2026-11-02 "사람이 뭐 들고 움직이는 것도 mask 나오는거야?" → "고쳐줘".
`trumans_to_recon.convert` 는 index pass 에서 사람 (pass_index 1) 만 dynamic 으로, 나머지 전부를 정적 instance 로 낸다.
TRUMANS 는 병·휴대폰·노트북 화면·오븐 문 같은 물체를 EMPTY 부모로 애니메이션하므로 그 물체들이 정적으로 잘못 분류된다
(v5f 는 SAM3 로 움직이는 것을 모두 dynamic 으로 잡는다).

절차 (클립 하나):
  1. 렌더 work 디렉토리의 `cameras.json` (blend · 프레임 번호) · `objects.json` (pass_index → 이름) · `index/frame_*.npy` 를 읽는다.
  2. Blender 로 `trumans_object_motion_worker.py` 를 돌려 그 프레임들의 world 변환을 얻고,
     이동 > --min_move_m 또는 회전 > --min_rot_deg 인 물체 = moved. 그중 화면에 보이는 것만.
  3. recon 의 `dynamic_mask` / `static_mask` 를 다시 쓰고, seg_instances (dyn) 에 moved 물체를 track 으로 추가,
     seg_instances_static 에서는 뺀다. 사람 track 1 · 키워드 person 은 그대로.
  4. `avg_scale.json` 의 avg_scale_static 을 새 dynamic mask 로 다시 잰다 (avg_scale 은 그대로).
  5. `<recon>/dynamic_objects.json` 에 기록 (moved 물체 이름·pass_index·이동량·화면 프레임 수, 기준값). 있으면 건너뛴다 (--force 로 다시).

사용:
    python fit/ingest/trumans_dynamic_objects.py --videos tru_00add26c_c00_f00000_k139_p0_g20 [...] [--work_root out/trumans_recon_g20]
"""
import json
import subprocess
import sys
from argparse import ArgumentParser
from os import makedirs, path

import numpy as np

HERE = path.dirname(path.dirname(path.dirname(path.abspath(__file__))))      # camera_generation/dataset
sys.path.insert(0, path.join(HERE, "fit", "ingest"))
import trumans_to_recon as T2R  # noqa: E402

VISTA4D = "/data1/cympyc1785/LatentCamVid/video_generation/models/Vista4D"
EVAL = "/data1/cympyc1785/data/TRUMANS-Lite/eval_data"
WORKER = path.join(HERE, "fit", "ingest", "trumans_object_motion_worker.py")


def render_dir(work_root, video):
    """tru_<rec8>_<chunk>_k<k>_p<s>_<gen> → <work_root>/<recording uuid>/render_<chunk>_k<k>_p<s>."""
    rec8, rest = video[4:12], video[13:].rsplit("_", 1)[0]
    import glob
    hits = glob.glob(path.join(work_root, f"{rec8}*", f"render_{rest}"))
    assert len(hits) == 1, f"render 디렉토리를 못 찾음: {video} → {hits}"
    return hits[0]


def quat_angle_deg(q0, q1):
    d = abs(float(np.dot(q0, q1)))
    return float(np.degrees(2 * np.arccos(min(1.0, d))))


def one(a, video):
    rec = path.join(EVAL, "recon_and_seg", video); rec_seg = path.join(EVAL, "seg_instances", video)
    rec_seg_s = path.join(EVAL, "seg_instances_static", video); rec_json = path.join(rec, "dynamic_objects.json")
    if path.isfile(rec_json) and not a.force:
        return json.load(open(rec_json))
    rd = render_dir(a.work_root, video)
    cams = json.load(open(path.join(rd, "cameras.json"))); objs = json.load(open(path.join(rd, "objects.json")))["objects"]
    frames = [int(f) for f in cams["frames"]]
    mo = path.join(rd, "object_motion.json")
    if not path.isfile(mo):
        rc = subprocess.call([a.blender, cams["blend"], "--background", "--python", WORKER, "--", "--frames", ",".join(map(str, frames)), "--out", mo],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1800)
        assert rc == 0 and path.isfile(mo), f"worker 실패 {video} rc={rc}"
    M = json.load(open(mo))["objects"]
    index = np.stack([np.load(path.join(rd, "index", f"frame_{f:05d}.npy")) for f in frames])
    present = {int(v) for v in np.unique(index) if v > 1}
    moved = []
    for k, o in objs.items():
        i = int(k)
        if i <= 1 or i not in present or o["name"] not in M:
            continue
        L = np.asarray(M[o["name"]]["loc"]); Q = np.asarray(M[o["name"]]["quat"])
        move = float(np.linalg.norm(L - L[0], axis=1).max()); rot = max(quat_angle_deg(Q[0], q) for q in Q)
        if move > a.min_move_m or rot > a.min_rot_deg:
            moved.append(dict(pass_index=i, name=o["name"], move_m=round(move, 4), rot_deg=round(rot, 2),
                              visible_frames=int(sum((index[t] == i).any() for t in range(len(frames))))))
    if VISTA4D not in sys.path:
        sys.path.insert(0, VISTA4D)
    from utils.media import load_masks, save_masks, load_depths, load_cameras
    from utils.recon_and_seg.seg_sam3_utils import save_seg_instances
    sky = np.stack(load_masks(path.join(rec, "sky_mask"))) if path.isdir(path.join(rec, "sky_mask")) else np.zeros(index.shape, bool)
    dyn_ids = [1] + [m["pass_index"] for m in moved]
    dynamic = np.isin(index, dyn_ids)
    save_masks(path.join(rec, "dynamic_mask"), dynamic)
    save_masks(path.join(rec, "static_mask"), (~dynamic) & (~sky))
    num_frames, height, width = index.shape

    def emit(folder, wanted):
        seg = []
        for f in range(num_frames):
            inst = []
            for tid, name in wanted:
                m = index[f] == tid
                if not m.any():
                    continue
                ys, xs = np.nonzero(m)
                inst.append({"id": int(tid), "keyword": name, "score": 1.0, "box_xyxy": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], "mask": m})
            seg.append(inst)
        makedirs(folder, exist_ok=True)
        save_seg_instances(folder, seg, [n for _, n in wanted], height, width)

    label = lambda n: n.split("/")[0].split(".")[0].replace("_", " ")
    emit(rec_seg, [(1, "person")] + [(m["pass_index"], label(m["name"])) for m in moved])
    statics = [(i, objs[str(i)]["name"]) for i in sorted(present) if i not in dyn_ids and str(i) in objs]
    if statics:
        emit(rec_seg_s, statics)
    # avg_scale_static 다시 (avg_scale 은 그대로)
    depth = np.asarray(load_depths(path.join(rec, "depths")), np.float32); c2w, intr = load_cameras(path.join(rec, "cameras.npz"))
    fx, fy, cx, cy = np.asarray(intr)[0]; K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])   # convert() 가 cameras.json K (3x3) 를 넘기는 것과 같게
    sc = json.load(open(path.join(rec, "avg_scale.json")))
    new = T2R.avg_scale_first_cam(depth, np.asarray(c2w), K, sky, dynamic)
    sc["avg_scale_static"] = new["avg_scale_static"]; sc["dynamic_objects"] = len(moved)
    json.dump(sc, open(path.join(rec, "avg_scale.json"), "w"), ensure_ascii=False, indent=1)
    out = dict(format="trumans_dynamic_objects_v1", video=video, moved=moved, min_move_m=a.min_move_m, min_rot_deg=a.min_rot_deg,
               dynamic_frac_before=float((index == 1).mean()), dynamic_frac_after=float(dynamic.mean()))
    json.dump(out, open(rec_json, "w"), ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--work_root", default=path.join(HERE, "out", "trumans_recon_g20"))
    ap.add_argument("--blender", default=T2R.BLENDER_DEFAULT)
    ap.add_argument("--min_move_m", type=float, default=0.02)
    ap.add_argument("--min_rot_deg", type=float, default=3.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for v in a.videos:
        r = one(a, v)
        print(v, [(m["name"], m["move_m"], m["rot_deg"], m["visible_frames"]) for m in r["moved"]], f"dyn {r['dynamic_frac_before']:.3f}→{r['dynamic_frac_after']:.3f}", flush=True)
