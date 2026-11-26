"""이 코드가 답하는 질문: 예측 카메라 궤적 (arm 여러 개) 이 subject 를 화면 안에 두는가 — 렌더 없이 subject 3D box (학습용 *_oc.npz) 를 투영한 SiF 는?

R886 (사용자 11-07 SiF 정의를 렌더 없이, CPU 만). 렌더 SiF (`scene_score.py` · `eval_subject_in_frame.py`) 는 점군을 GPU 로 그려
실루엣 중심을 재므로 arm·세그가 많으면 수십 GPU-h 가 든다. 여기는 학습이 쓰는 subject 3D box 를 카메라로 투영만 한다.

- subject = 코퍼스 `<corpus>/dynpose/<scene>/da3/<track_file>` (`track_world` (V,49,3) = box 중심, DA3 world) +
  `<box_file>` (`axes_world` (V,49,3,3), 열 = l·w·h 반축 벡터) — `latentcam/main/dataset_dl3dv.py` `_target_track` · `_subject_box` 와 같은 파일·키.
  `valid` False (free 세그) 는 건너뛴다.
- 카메라 = eval 폴더 `test/<name>_transforms_pred.json` (OpenGL c2w → `eval_subject_in_frame.load_c2w` 로 OpenCV). 이 파일은
  `eval_testset.py` 가 GT 와 같은 `out_to_trajectory(…, E0)` 로 쓰므로 `_transforms_ref.json` · `target_poses.npz` 와 같은 DA3 world.
  GT 행 (`gt`) = `--ref_eval_dir` 의 `_transforms_ref.json`.
- K = ref JSON 의 fl_x·fl_y·cx·cy·w·h (뱅크 fixed focal) 를 모든 arm 에 쓴다 — 렌더 SiF 가 arm 과 무관하게 점군 K 하나로 그리는 것과 같은 규칙.
- 지표 (렌더 SiF 와 같은 이름·정의, `scene_score.add_box_cols`): box b 마다 중심 [u/W, v/H] 를 `eval_subject_in_frame.in_frame_at` 에 넣는다
  (카메라 뒤 = None = 실패). `sif_frac_b<100b>` = 49 프레임 중 안인 비율, `sif_rate_b<..>` = 그 값이 1 이면 1.
  `sif_strict_frac_b<..>` / `sif_strict_rate_b<..>` = 중심 대신 8 꼭짓점 전부가 (카메라 앞 + box 안) 인 판.
- 층: part (v6 / tru = 이름이 `dynpose_tru_`), aim (prompts.json 의 look_at / free — oc 이어도 aim=free 면 GT 도 subject 를 놓친다), subject_kind (anchor_id 앞머리 dyn / stat),
  scene_dyn_frac = `dense_depth378.npz` 의 dyn 비트 ∧ depth>0 픽셀 비율 (학습 geometry dyn 채널 `_depth_vid_dense` 와 같은 원천, 영상 전 프레임).
- 산출: `<out>/rows.csv` (entry × arm 한 줄) · `<out>/summary.json` (arm × 층 평균, n). 재실행 시 rows.csv 에 이미 있는 arm 은 건너뛴다.

env: 아무거나 (numpy). CPU 만.
예) python eval/box_sif.py --arms_file tmp/r878/arms_first.txt --entries tmp/r878/entries_oc.txt --out tmp/r886/first \\
      --ref_eval_dir <R812@vlm eval dir> --only R812@vlm,R815@vlm,R812__nodyninfer@vlm --workers 16
"""
import argparse
import csv
import json
import os
import os.path as osp
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, osp.join(osp.dirname(HERE), "cinesync")); import cs_paths as CSP   # [11-26] CineSync 이전 경로표
for p in (osp.dirname(HERE), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
from eval_subject_in_frame import in_frame_at, load_c2w  # noqa: E402
import evsrc  # noqa: E402  [11-14 nolink] (eval_subject_in_frame 가 sys.path 에 넣음) <d>/evsrc.json 이 있으면 다른 폴더에서

A = None
SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)   # (8,3)


def read_arms(files, only):
    """`label=dir` 줄 파일들 -> {label: dir} (먼저 나온 것 우선). `only` 가 있으면 그 순서로 거른다."""
    arms = {}
    for f in files:
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if line and "=" in line:
                k, v = line.split("=", 1)
                arms.setdefault(k.strip(), v.strip())
    if only:
        want = [x for x in only.split(",") if x]
        missing = [x for x in want if x not in arms]
        assert not missing, f"arms 파일에 없는 label: {missing}"
        arms = {k: arms[k] for k in want}
    return arms


def split_name(name, prefix="dynpose"):
    body = name[len(prefix) + 1:]
    scene, idx = body.rsplit("_", 1)
    return scene, idx


def project(c2w, P, K):
    """c2w (T,4,4) OpenCV, P (T,N,3) world, K=(fx,fy,cx,cy,W,H) -> 정규화 화면 좌표 (T,N,2) · z (T,N)."""
    fx, fy, cx, cy, W, H = K
    w2c = np.linalg.inv(c2w)
    pc = np.einsum("tij,tnj->tni", w2c[:, :3, :3], P) + w2c[:, None, :3, 3]
    z = pc[..., 2]
    zc = np.where(np.abs(z) < 1e-9, 1e-9, z)
    uv = np.stack([(fx * pc[..., 0] / zc + cx) / W, (fy * pc[..., 1] / zc + cy) / H], -1)
    return uv, z


def box_cols(c2w, center, corners, K, boxes):
    """한 궤적 -> 지표 dict. 중심 판정은 `in_frame_at` 그대로 (카메라 뒤 = None)."""
    uv_c, z_c = project(c2w, center[:, None], K)
    centers = [None if z_c[t, 0] <= 1e-6 else [float(uv_c[t, 0, 0]), float(uv_c[t, 0, 1])] for t in range(len(c2w))]
    uv_k, z_k = project(c2w, corners, K)
    out = {"behind_frames": int(sum(c is None for c in centers))}
    for b in boxes:
        t = int(round(b * 100)); lo, hi = (1 - b) / 2, 1 - (1 - b) / 2
        f = in_frame_at(centers, b)
        ok = (z_k > 1e-6) & (uv_k[..., 0] >= lo) & (uv_k[..., 0] <= hi) & (uv_k[..., 1] >= lo) & (uv_k[..., 1] <= hi)
        fs = float(ok.all(1).mean())
        out.update({f"sif_frac_b{t}": f, f"sif_rate_b{t}": float(f >= 1.0),
                    f"sif_strict_frac_b{t}": fs, f"sif_strict_rate_b{t}": float(fs >= 1.0)})
    return out


def scene_dyn_frac(da3):
    p = osp.join(da3, "dense_depth378.npz")
    if not osp.isfile(p):
        return float("nan")
    z = np.load(p); S = int(z["size"]); T = z["depth"].shape[0]
    dyn = np.unpackbits(z["dyn_bits"])[:T * S * S].reshape(T, S, S).astype(bool)
    return float((dyn & (z["depth"][:] > 0)).mean())


def do_scene(job):
    scene, items = job                       # items = [(name, idx)]
    a = A
    da3 = osp.join(a.corpus, a.name_prefix, scene, "da3")
    tr = np.load(osp.join(da3, a.track_file), allow_pickle=True)
    bx = np.load(osp.join(da3, a.box_file), allow_pickle=True)
    tk = {str(k): i for i, k in enumerate(tr["keys"].tolist())}
    bk = {str(k): i for i, k in enumerate(bx["keys"].tolist())}
    dfrac = scene_dyn_frac(da3)
    prompts = json.load(open(osp.join(da3, a.prompts_name))) if osp.isfile(osp.join(da3, a.prompts_name)) else {}
    boxes = [float(x) for x in a.boxes.split(",") if x]
    rows, log = [], []
    for name, idx in items:
        i, j = tk.get(idx), bk.get(idx)
        if i is None or j is None or not tr["valid"][i] or not bx["valid"][j]:
            log.append(f"{name}: track/box 없음 또는 valid False"); continue
        center = tr["track_world"][i].astype(np.float64)                 # (T,3)
        axes = bx["axes_world"][j].astype(np.float64)                    # (T,3,3) 열 = 반축
        corners = center[:, None] + np.einsum("tij,kj->tki", axes, SIGNS)  # (T,8,3)
        ref_p = evsrc.path(a.ref_eval_dir, name, "ref")
        if not osp.isfile(ref_p):
            log.append(f"{name}: ref 없음"); continue
        rj = json.load(open(ref_p))
        K = (float(rj["fl_x"]), float(rj["fl_y"]), float(rj["cx"]), float(rj["cy"]), float(rj["w"]), float(rj["h"]))
        ref = load_c2w(ref_p)
        assert len(ref) == len(center), f"{name}: ref {len(ref)} vs track {len(center)}"
        base = {"name": name, "scene": scene, "entry": idx, "part": "tru" if scene.startswith("tru_") else "v6",
                "subject_id": str(tr["anchor_id"][i]), "subject_kind": str(tr["anchor_id"][i]).split("_")[0],
                "aim": str(prompts.get(idx, {}).get("aim", "")), "scene_dyn_frac": dfrac}
        cams = [("gt", ref, 0.0)] if a.include_gt else []
        for lab, d in a.arm_dirs.items():
            pp = evsrc.path(d, name, "pred")
            if not osp.isfile(pp):
                log.append(f"{name}/{lab}: pred 없음"); continue
            pred = load_c2w(pp)
            assert len(pred) == len(center), f"{pp}: {len(pred)} vs {len(center)}"
            dref = float("nan")
            if a.check_ref:                       # 이 arm 폴더의 ref 가 공통 ref 와 같은 world 인가 (위치 최대 차)
                rp = evsrc.path(d, name, "ref")
                if osp.isfile(rp):
                    dref = float(np.abs(load_c2w(rp)[:, :3, 3] - ref[:, :3, 3]).max())
            cams.append((lab, pred, dref))
        for lab, c2w, dref in cams:
            r = dict(base, arm=lab, ref_tdiff=dref)
            r.update(box_cols(c2w, center, corners, K, boxes))
            rows.append(r)
    return rows, log


def summarize(rows, boxes):
    """arm × 층 평균 (n 포함). 층: all · v6 · tru · scene_dyn (frac>0) yes/no · subject dyn/stat."""
    keys = []
    for b in boxes:
        t = int(round(b * 100))
        keys += [f"sif_frac_b{t}", f"sif_rate_b{t}", f"sif_strict_frac_b{t}", f"sif_strict_rate_b{t}"]
    groups = {"all": lambda r: True, "v6": lambda r: r["part"] == "v6", "tru": lambda r: r["part"] == "tru",
              "v6_scenedyn": lambda r: r["part"] == "v6" and float(r["scene_dyn_frac"]) > 0,
              "v6_scenenodyn": lambda r: r["part"] == "v6" and not float(r["scene_dyn_frac"]) > 0,
              "look_at": lambda r: r["aim"] == "look_at", "aim_free": lambda r: r["aim"] == "free",
              "subj_dyn": lambda r: r["subject_kind"] == "dyn", "subj_stat": lambda r: r["subject_kind"] == "stat"}
    out = defaultdict(dict)
    for arm in sorted({r["arm"] for r in rows}):
        ra = [r for r in rows if r["arm"] == arm]
        for g, fn in groups.items():
            rg = [r for r in ra if fn(r)]
            if rg:
                out[arm][g] = {"n": len(rg), **{k: float(np.mean([float(r[k]) for r in rg])) for k in keys},
                               "behind_any": float(np.mean([int(r["behind_frames"]) > 0 for r in rg]))}
    return out


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms_file", nargs="+", required=True)
    ap.add_argument("--only", default="", help="쉼표로 label 부분집합 (순서 유지). 빈 값 = 파일의 전 arm")
    ap.add_argument("--entries", required=True, help="한 줄에 dynpose_<scene>_<idx>")
    ap.add_argument("--ref_eval_dir", default="", help="GT·K 를 읽을 eval 폴더. 빈 값 = 첫 arm 폴더")
    ap.add_argument("--corpus", default=CSP.CORPUS)   # [11-26] 옛 latentcam_dynpose_v6_full
    ap.add_argument("--name_prefix", default="dynpose")
    ap.add_argument("--track_file", default="target_track_oc.npz")
    ap.add_argument("--box_file", default="subject_box_oc.npz")
    ap.add_argument("--prompts_name", default="prompts.json", help="aim 열 (look_at / free) 을 읽을 파일")
    ap.add_argument("--boxes", default="1.0,0.8")
    ap.add_argument("--no_gt", dest="include_gt", action="store_false")
    ap.add_argument("--no_check_ref", dest="check_ref", action="store_false")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = read_arms(a.arms_file, a.only)
    a.ref_eval_dir = a.ref_eval_dir or next(iter(arms.values()))
    os.makedirs(a.out, exist_ok=True)
    rows_p = osp.join(a.out, "rows.csv")
    old = list(csv.DictReader(open(rows_p))) if osp.isfile(rows_p) else []
    have = {r["arm"] for r in old}
    a.arm_dirs = {k: v for k, v in arms.items() if k not in have}
    a.include_gt = a.include_gt and "gt" not in have
    print(f"[arms] 새로 {list(a.arm_dirs)} (이미 {sorted(have)}) gt={a.include_gt}", flush=True)
    by = defaultdict(list)
    for line in open(a.entries):
        if line.strip():
            s, i = split_name(line.strip(), a.name_prefix); by[s].append((line.strip(), i))
    A = a
    new, logs = [], []
    if a.arm_dirs or a.include_gt:
        with Pool(a.workers) as pool:
            for k, (r, l) in enumerate(pool.imap_unordered(do_scene, sorted(by.items()), chunksize=4)):
                new += r; logs += l
                if (k + 1) % 200 == 0:
                    print(f"  scene {k + 1}/{len(by)} rows {len(new)}", flush=True)
    rows = old + new
    if new:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(rows_p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    boxes = [float(x) for x in a.boxes.split(",") if x]
    summ = summarize(rows, boxes)
    json.dump({"arms": arms, "ref_eval_dir": a.ref_eval_dir, "entries": a.entries, "n_scenes": len(by),
               "skipped_n": len(logs), "skipped_head": logs[:30], "summary": summ},
              open(osp.join(a.out, "summary.json"), "w"), indent=1)
    print(f"[done] rows {len(rows)} (새 {len(new)}) skipped {len(logs)} -> {a.out}", flush=True)
    for arm, g in summ.items():
        print(arm, {k: (v["n"], round(v["sif_rate_b100"], 4), round(v["sif_rate_b80"], 4)) for k, v in g.items()})


if __name__ == "__main__":
    main()
