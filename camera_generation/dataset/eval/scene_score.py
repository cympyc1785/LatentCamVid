"""이 코드가 답하는 질문: 예측 카메라 궤적들 (arm 수십 개) 의 충돌률 (shell·esdf·knn·mesh) 과 SiF (점군 렌더·TRUMANS mesh, rate·fraction) 를 scene 을 한 번만 읽어 같이 채점하면?

R879 (사용자 11-07 "SiF 랑 충돌은 같이 채점하면 빠른거 아냐? 어차피 scene IO 가 느린거잖아. 같은 scene 을 공유하는 카메라들은
묶어서 채점하고"). `pred_collision_rate.py` (충돌) 와 `eval_subject_in_frame.py` (SiF) 는 각자 scene 을 따로 읽는다
(recon `load_recon_and_seg` · cloud.npz · seg · esdf 캐시 · Blender 서버). 여기는 scene 하나를 **한 번** 읽어 그 scene 을 공유하는
모든 arm × entry 를 두 스크립트의 함수로 그대로 잰다. 쓰임새 = 추론을 전부 돌린 뒤 arm (main · SOTA · 텍스트 판 · ablation) 을
한 번에 넣어 채점 — arm 수십 개 전제.

- 로직은 재구현하지 않는다: 충돌 = `pred_collision_rate.scene_rows(video, items, recon=)`, SiF = `eval_subject_in_frame.open_scene /
  score_scene / in_frame_at`. 인자 기본값도 두 스크립트의 `build_parser()` 그대로 (`--coll_args` · `--sif_args` 로 그 CLI 옵션을 넘긴다).
- TRUMANS mesh SiF 는 점군 렌더 행에 `mesh_columns` 를 건 것 (= `--subject_screen mesh` 와 같은 식) 이라 렌더를 한 번만 한다.
  `--sif render,mesh` 이면 `<graph_root>/<scene>/mesh_grid.npz` 가 있는 scene 만 mesh 행을 낸다.
- SiF 추가 열 (기존 열은 그대로, 사용자 11-07): `--sif_boxes` (기본 1.0,0.8) 의 box 마다 `sif_frac_b<100·box>` = 세그 안 프레임 중
  subject 실루엣 중심이 box 안인 비율 (`in_frame_at`, 소실 프레임 = 실패), `sif_rate_b<..>` = 그 값이 1 (49 프레임 전부) 이면 1.
  b100 = 프레임 전체 (= 화면에 보이기만 하면 성공), b80 = 안쪽 80 % (= 기존 subject_in_frame 과 같은 규칙). 세그 평균은
  `<out>/sif*/frac_rate.json` (arm 별 n · 평균).
- 산출 (기존과 같은 형식): `--layout combined` (기본) = `<out>/coll_<m>/per_entry.csv · summary.json` (`pred_collision_rate.write_outputs`),
  `<out>/sif/chunk_all.json` · `<out>/sifmesh/chunk_all.json` (`eval_subject_in_frame` JSON, rows + sweep).
  `--layout arm` = 같은 파일을 arm 마다 `<out>/<arm>/...` 에 (그 arm 행 + 충돌 GT 행). arm 이 많으면 이쪽 (파일 하나가 안 커진다).
- 재시작·증분: scene 마다 `<out>/_scenes/<video>.pkl` 에 지표 × arm 별로 저장. 있는 (지표, arm) 은 건너뛴다 → **arm 을 나중에 더하면
  새 arm 만** 잰다 (scene 은 다시 한 번 읽는다). arm 폴더가 바뀌면 그 arm 만, 공통 인자 서명이 바뀌면 전부 다시.
  예외: esdf 를 캐시 없이 (`--esdf_cache` 미지정) 쓰면 격자가 그 scene 의 모든 예측 카메라에 걸리므로 빠진 arm 이 있으면 전 arm 을 다시 잰다.
  `--stage score` (pkl 만) / `merge` (pkl → 산출) / 기본 `score,merge`.
- 병렬: scene 단위 multiprocessing (spawn). mesh 를 쓰면 같은 recording 의 scene 은 한 job (Blender 서버 공유).
  메모리: 워커당 raw recon 1 벌 (~0.6 GB) + 점군 (GPU) 1 벌, arm 수와 무관. merge 는 행을 한 번에 들고 있다 (SiF 행 ~7 KB).

env: vista4d. GPU 는 SiF 렌더 (+ esdf 캐시가 없을 때 굽기) 만 쓴다.
예) CUDA_VISIBLE_DEVICES=3 python eval/scene_score.py --arms_file arms.txt --ref_eval_dir <ref_dir> --out <dir> \\
      --graph_root <DS>/out_trumans --eval_data /data1/cympyc1785/data/TRUMANS-Lite --esdf_cache <DS>/out_trumans \\
      --corpus /data1/.../latentcam_dynpose_v6_full --prompts_name prompts_vlmfin.json --coll shell,esdf,knn --sif render,mesh --workers 2
    (arms.txt = 한 줄에 LABEL=<eval_dir>)
"""
import argparse
import json
import os
import os.path as osp
import pickle
import shlex
import sys
import time
import traceback
from multiprocessing import get_context

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
DS = osp.dirname(HERE)
sys.path.insert(0, osp.join(DS, "cinesync")); import cs_paths as CSP   # [11-26] CineSync 이전 경로표
for p in (DS, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

# R878 (`tmp/r878/run.py` `_sif`) 의 SiF 옵션 = 지금 평가 기본
SIF_ARGS_DEFAULT = ("--no_include_gt --subject_occlusion --allow_empty_dynamic_mask --skip_scene_errors "
                    "--cloud_source npz --height 360 --width 640 --device cuda")
A = None        # 워커 전역: 이 스크립트 인자
NS = None       # 워커 전역: {"coll": {m: pcr ARGS}, "sif": SiF args, "sifmesh": SiF args (mesh)}
PLAN = None     # (coll_items {scene: [(label, name, path)]}, sif_entries {scene: [(name, entry)]}, refs)


def build_namespaces(a):
    """두 스크립트의 parser 로 ARGS 를 만든다 (기본값 = 각 CLI 그대로)."""
    import pred_collision_rate as pcr
    import eval_subject_in_frame as sif
    common = sum([["--arm", x] for x in a.arm], []) + (["--entries", a.entries] if a.entries else [])
    coll = {}
    for m in a.methods:
        argv = ["--out", osp.join(a.out, f"coll_{m}"), "--method", m, "--graph_root", a.graph_root, "--eval_data", a.eval_data,
                "--name_prefix", a.name_prefix, *common,
                *(["--esdf_cache", a.esdf_cache] if (m == "esdf" and a.esdf_cache) else []), *shlex.split(a.coll_args)]
        coll[m] = pcr.build_parser().parse_args(argv)
    ns = {"coll": coll}
    if a.sif_modes:
        argv = ["--ref_eval_dir", a.ref_eval_dir, *sum([["--eval_dir", x] for x in a.arm], []), "--name_prefix", a.name_prefix,
                "--cloud_root", a.graph_root, "--corpus_root", a.corpus, "--eval_data", a.eval_data,
                *(["--prompts_name", a.prompts_name] if a.prompts_name else []), *(["--scenes", a.scenes] if a.scenes else []),
                *(["--entries", a.entries] if a.entries else []), *shlex.split(a.sif_args)]
        ns["sif"] = sif.build_parser().parse_args(argv)
        ns["sifmesh"] = argparse.Namespace(**{**vars(ns["sif"]), "subject_screen": "mesh"})
    return ns


def signature(a):
    """arm 목록을 뺀 공통 인자 — 바뀌면 그 scene 을 통째로 다시 잰다 (arm 은 폴더 단위로 따로 본다)."""
    return json.dumps({"ref": a.ref_eval_dir, "coll_args": a.coll_args, "sif_args": a.sif_args, "esdf_cache": a.esdf_cache,
                       "graph_root": a.graph_root, "eval_data": a.eval_data, "corpus": a.corpus, "prompts_name": a.prompts_name,
                       "entries": a.entries, "sif_boxes": a.sif_boxes}, sort_keys=True)


def arm_dirs(a, ns):
    """label → 출처 폴더. 충돌 GT = gt arm (기본 첫 arm) 의 _ref, SiF gt = ref_eval_dir."""
    d = dict(x.split("=", 1) for x in a.arm)
    if a.methods:
        c = ns["coll"][a.methods[0]]
        d["GT"] = d.get(c.gt_from or a.arm[0].split("=", 1)[0], "")
    d["gt"] = a.ref_eval_dir
    return d


def plan(a, ns):
    """scene → (충돌 items, SiF entries). pcr.collect_items / sif.ref_entries 그대로."""
    import pred_collision_rate as pcr
    import eval_subject_in_frame as sif
    coll_items = {}
    if a.methods:
        _, by = pcr.collect_items(ns["coll"][a.methods[0]])      # entry 목록은 method 와 무관
        coll_items = dict(by)
    refs, sif_entries = ([], {})
    if a.sif_modes:
        refs, sif_entries = sif.ref_entries(ns["sif"])
    if a.scenes:
        keep = {l.strip() for l in open(a.scenes) if l.strip()}
        coll_items = {k: v for k, v in coll_items.items() if k in keep}
    return coll_items, sif_entries, refs


def wanted(a, scene, sif_ns=None):
    """scene 하나에서 채워야 할 {지표: label 집합}."""
    w = {}
    if scene in PLAN[0]:
        labels = {x[0] for x in PLAN[0][scene]}
        for m in a.methods:
            w[f"coll_{m}"] = labels
    if a.sif_modes and scene in PLAN[1]:
        sns = sif_ns or NS["sif"]
        labels = {x.split("=", 1)[0] for x in a.arm} | ({"gt"} if sns.include_gt else set())
        if "render" in a.sif_modes:        # [R894] --sif mesh (mesh 만) 이면 점군 행을 안 낸다
            w["sif"] = labels
        if "mesh" in a.sif_modes and osp.isfile(osp.join(a.graph_root, scene, "mesh_grid.npz")):
            w["sifmesh"] = labels
    return w


def _init(a, plan_):
    global A, NS, PLAN
    A, PLAN = a, plan_
    NS = build_namespaces(a)


def _pkl(out, scene):
    return osp.join(out, "_scenes", f"{scene}.pkl")


def add_box_cols(rows, boxes):
    """[R879 11-07] box 마다 fraction (in_frame_at) 과 rate (fraction == 1) 열. 기존 열은 건드리지 않는다."""
    from eval_subject_in_frame import in_frame_at
    for r in rows:
        for b in boxes:
            f = in_frame_at(r["centers"], b); t = int(round(b * 100))
            r[f"sif_frac_b{t}"] = f
            r[f"sif_rate_b{t}"] = float(f >= 1.0)
    return rows


def _load_res(scene, sig, dirs):
    p = _pkl(A.out, scene)
    res = pickle.load(open(p, "rb")) if osp.isfile(p) else {}
    if res.get("sig") != sig:
        return {"sig": sig, "dirs": dict(dirs), "sec": {}, "sif_skipped": []}
    for lab, d in dirs.items():                 # 폴더가 바뀐 arm 은 그 arm 만 지운다
        if res["dirs"].get(lab, d) != d:
            for k in [k for k in res if k.startswith(("coll_", "sif"))]:
                if isinstance(res[k], dict):
                    res[k].pop(lab, None)
        res["dirs"][lab] = d
    return res


def score_job(scenes):
    """scene 묶음 하나 (mesh 면 같은 recording). scene 마다 recon 을 한 번 읽어 빠진 (지표, arm) 만 잰다."""
    import pred_collision_rate as pcr
    import eval_subject_in_frame as sif
    from scene_graph.io import import_vista4d
    sig = signature(A); dirs = arm_dirs(A, NS); clients = {}; log = []
    boxes = [float(b) for b in A.sif_boxes.split(",") if b]
    try:
        for scene in scenes:
            res = _load_res(scene, sig, dirs)
            need = {k: labs - set(res.get(k, {})) for k, labs in wanted(A, scene).items()}
            need = {k: v for k, v in need.items() if v}
            if not need:
                log.append((scene, "skip", {})); continue
            if "coll_esdf" in need and not A.esdf_cache:     # 캐시 없는 esdf 는 격자가 scene 의 전 카메라에 걸린다
                need["coll_esdf"] = wanted(A, scene)["coll_esdf"]
            t0 = time.time(); raw = None; sec = {}
            need_recon = "sif" in need or ("sifmesh" in need and not A.mesh_only)
            for k in need:
                if k.startswith("coll_"):
                    pcr.ARGS = NS["coll"][k[5:]]
                    need_recon |= pcr.scene_needs_recon()
            if need_recon:
                v4 = import_vista4d(NS["sif"].vista4d_root if A.sif_modes else NS["coll"][A.methods[0]].vista4d_root)
                try:
                    raw = v4["load_recon_and_seg"](osp.join(A.eval_data, "eval_data", "recon_and_seg", scene))
                except Exception:   # noqa: BLE001 — 각 경로가 예전처럼 스스로 다시 읽고 같은 오류 행을 낸다
                    raw = None
            sec["load"] = time.time() - t0
            for k in [k for k in need if k.startswith("coll_")]:
                t1 = time.time(); pcr.ARGS = NS["coll"][k[5:]]
                items = [x for x in PLAN[0][scene] if x[0] in need[k]]
                rows = pcr.scene_rows(scene, items, recon=dict(raw) if raw is not None else None)
                d = res.setdefault(k, {})
                for lab in need[k]:
                    d[lab] = [r for r in rows if r["arm"] == lab]
                sec[k] = time.time() - t1
            if "sif" in need or "sifmesh" in need:
                t1 = time.time()
                labs = need.get("sif", set()) | need.get("sifmesh", set()); failed = False
                ns = argparse.Namespace(**{**vars(NS["sif"]), "include_gt": NS["sif"].include_gt and "gt" in labs})
                arms = {lab: d for lab, d in (x.split("=", 1) for x in A.arm) if lab in labs}
                try:
                    if A.mesh_only:     # [R894] 점군·recon 안 올림 — K·해상도만 cloud.npz meta 에서 (open_scene 의 파일 검사와 같은 사유)
                        gp = osp.join(ns.cloud_root, scene, "scene_graph.json")
                        if osp.isfile(gp) and osp.isfile(CSP.cloud_npz(ns.cloud_root, scene)):   # [11-26]
                            graph, renderer, recon, why = json.load(open(gp)), sif.mesh_screen_meta(ns.cloud_root, scene), None, None
                        elif A.mesh_meta_recon and osp.isfile(gp):   # [R891] cloud.npz 없는 scene: 같은 meta (K·해상도·프레임 수) 를 recon 에서 (cloud.py 와 같은 식, K 는 float32 저장값과 같게)
                            from types import SimpleNamespace
                            v4 = import_vista4d(ns.vista4d_root)
                            rc = raw if raw is not None else v4["load_recon_and_seg"](osp.join(A.eval_data, "eval_data", "recon_and_seg", scene))
                            T_, H_, W_ = rc["video"].shape[:3]
                            K_ = np.asarray(v4["intrinsics_to_K"](rc["intrinsics"])).astype(np.float32).astype(np.float64)
                            graph, renderer, recon, why = json.load(open(gp)), SimpleNamespace(K_src=K_, width=int(W_), height=int(H_), num_frames=int(T_)), None, None
                        else:
                            graph, renderer, recon, why = None, None, None, "cloud/graph 없음"
                    else:
                        graph, renderer, recon, why = sif.open_scene(ns, scene, recon=raw)
                    if why is not None:
                        rows, skipped, mrows = [], [f"{scene}_{e}: {why}" for _, e in PLAN[1][scene]], []
                    else:
                        ray = None
                        if "sifmesh" in need:
                            from lbm.blender_raycast import open_mesh_clip
                            rec = scene.split("_")[1]
                            ray = open_mesh_clip(ns.cloud_root, scene, verts=True, client=clients.get(rec))
                            clients[rec] = ray[0]
                        rows, skipped, mrows = sif.score_scene(ns, arms, scene, graph, renderer, recon, PLAN[1][scene], ray=ray, split_mesh=True,
                                                               mesh_only=A.mesh_only)
                        del renderer, recon
                except Exception as e:  # noqa: BLE001 — 그 scene 의 SiF 만 빠진다 (사유는 skipped 에)
                    traceback.print_exc()   # 저장하지 않는다 → 다시 돌리면 이 scene 의 SiF 만 다시 잰다 (merge 는 빠진 행으로 센다)
                    rows, skipped, mrows, failed = [], [], [], True
                    log.append((scene, f"sif error {type(e).__name__}: {str(e)[:100]}", {}))
                for k, rr in (("sif", rows), ("sifmesh", mrows)):
                    if k in need and not failed:
                        add_box_cols(rr, boxes); d = res.setdefault(k, {})
                        for lab in labs:
                            d[lab] = [r for r in rr if r["arm"] == lab]
                res["sif_skipped"] += [s for s in skipped if s not in res["sif_skipped"]]
                sec["sif"] = time.time() - t1
            sec["total"] = time.time() - t0
            for k, v in sec.items():
                res["sec"][k] = res["sec"].get(k, 0.0) + v
            p = _pkl(A.out, scene); os.makedirs(osp.dirname(p), exist_ok=True)
            tmp = f"{p}.tmp{os.getpid()}"; pickle.dump(res, open(tmp, "wb")); os.replace(tmp, p)
            log.append((scene, "ok", sec))
            raw = None
    finally:
        for c in clients.values():           # 이 job 이 새로 띄운 Blender 서버만 끈다 (eval_subject_in_frame._close_mesh 와 같은 규칙)
            if c.spawned:
                c.shutdown()
    return log


def jobs_of(a, scenes):
    if "mesh" not in a.sif_modes:
        return [[s] for s in scenes]
    by = {}
    for s in scenes:
        key = s.split("_")[1] if osp.isfile(osp.join(a.graph_root, s, "mesh_grid.npz")) else s
        by.setdefault(key, []).append(s)
    return sorted(by.values(), key=lambda v: (-len(v), v[0]))


def frac_rate(rows, labels, boxes):
    out = {}
    for lab in labels:
        R = [r for r in rows if r["arm"] == lab]
        if R:
            out[lab] = {"n": len(R), **{f"sif_{k}_b{int(round(b * 100))}": float(np.mean([r[f"sif_{k}_b{int(round(b * 100))}"] for r in R]))
                                        for b in boxes for k in ("frac", "rate")}}
            vv = [r["sif_visible_mesh"] for r in R if r.get("sif_visible_mesh") is not None and r["sif_visible_mesh"] == r["sif_visible_mesh"]]
            if vv:   # [R994] SiF mesh visible (mesh 행에만 있음 — 없으면 키를 안 넣어 예전 출력 그대로)
                out[lab]["sif_visible_mesh"] = float(np.mean(vv)); out[lab]["n_visible_mesh"] = len(vv)
    return out


def merge(a, ns, plan_, scenes):
    import pred_collision_rate as pcr
    import eval_subject_in_frame as sif
    boxes = [float(b) for b in a.sif_boxes.split(",") if b]
    arms_l = [x.split("=", 1) for x in a.arm]; order = {lab: i for i, (lab, _) in enumerate(arms_l)}; order["gt"] = len(order); order["GT"] = -1
    keys = [*(f"coll_{m}" for m in a.methods), *(["sif"] if "render" in a.sif_modes else []), *(["sifmesh"] if "mesh" in a.sif_modes else [])]
    rows = {k: [] for k in keys}; skipped = []; secs = []; missing = {k: 0 for k in keys}
    for s in scenes:
        p = _pkl(a.out, s)
        res = pickle.load(open(p, "rb")) if osp.isfile(p) else {}
        for k, labs in wanted(a, s, ns.get("sif")).items():
            got = res.get(k, {})
            missing[k] += len(labs - set(got))
            rr = [r for lab in labs if lab in got for r in got[lab]]
            if k.startswith("sif"):            # 예전 main 과 같은 순서 (entry 순 → arm 순 → gt)
                rr.sort(key=lambda r: (int(r["entry"]), order.get(r["arm"], 0)))
            rows[k] += rr
        skipped += res.get("sif_skipped", [])
        if res.get("sec"):
            secs.append(res["sec"])
    for k, v in missing.items():
        if v:
            print(f"[merge] {k}: (scene, arm) {v} 개 pkl 없음 — 그 행은 빠진다", flush=True)
    groups = [(a.out, arms_l)] if a.layout == "combined" else [(osp.join(a.out, lab), [[lab, d]]) for lab, d in arms_l]
    for out, al in groups:
        labs = {lab for lab, _ in al}
        for m in a.methods:
            R = [r for r in rows[f"coll_{m}"] if r["arm"] in labs or r["arm"] == "GT"]
            print(f"== {out} coll_{m} ({len(R)} 행)", flush=True)
            pcr.write_outputs(argparse.Namespace(**{**vars(ns["coll"][m]), "out": osp.join(out, f"coll_{m}")}), R, al)
        arms = dict(al)
        for k in [k for k in keys if k.startswith("sif")]:
            sns = ns[k]; R = [r for r in rows[k] if r["arm"] in labs or (r["arm"] == "gt" and sns.include_gt)]
            if k == "sifmesh" and not R:
                continue
            sk = [x for x in skipped if "pred 없음" not in x or any(f"/{lab}: pred 없음" in x for lab in labs)]
            labels = (["gt"] if sns.include_gt else []) + list(arms)
            report = sif.build_report(sns, arms, len(plan_[2]), sk, R)
            print(f"== {out} {k} ({len(R)} 행)", flush=True)
            sif.summarize(R, labels, sns, report)
            fr = frac_rate(R, labels, boxes); report["frac_rate"] = fr
            print(f"[frac_rate] {json.dumps(fr)}", flush=True)
            od = osp.join(out, k); os.makedirs(od, exist_ok=True)
            with open(osp.join(od, "chunk_all.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=1)
            json.dump(fr, open(osp.join(od, "frac_rate.json"), "w"), indent=1)
    json.dump({"n_scene": len(scenes), "sec_sum": {k: sum(x.get(k, 0.0) for x in secs) for k in {k for x in secs for k in x}}},
              open(osp.join(a.out, "scene_score_timing.json"), "w"), indent=1)


def main():
    global PLAN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", default=[])               # LABEL=<eval_dir> (두 스크립트의 --arm / --eval_dir)
    ap.add_argument("--arms_file", default=None)                        # 한 줄에 LABEL=<eval_dir> (arm 수십 개)
    ap.add_argument("--ref_eval_dir", default=None)                     # SiF entry 목록·캡션 대조 (기본 = 첫 arm 폴더)
    ap.add_argument("--out", required=True)
    ap.add_argument("--graph_root", required=True)                      # = pcr --graph_root = SiF --cloud_root (절대 경로)
    ap.add_argument("--eval_data", required=True)
    ap.add_argument("--corpus", default=CSP.CORPUS)   # SiF --corpus_root  [11-26] 옛 기본 latentcam_dynpose_v6_full
    ap.add_argument("--prompts_name", default=None)                     # SiF --prompts_name (None = 그 parser 기본)
    ap.add_argument("--name_prefix", default="dynpose")
    ap.add_argument("--coll", default="shell,esdf,knn")                 # 충돌 method (pcr --method), 빈 문자열 = 안 잼
    ap.add_argument("--sif", default="render,mesh")                     # render = 점군 SiF, mesh = mesh_grid.npz 있는 scene 의 TRUMANS mesh 판. 빈 문자열 = 안 잼. [R894] "mesh" 만 = 렌더 없이 mesh 판만
    ap.add_argument("--mesh_meta_recon", type=int, default=0)            # [R891] --sif mesh: cloud.npz 없는 scene 의 meta 를 recon 에서 (기본 0 = 예전처럼 skip)
    ap.add_argument("--sif_boxes", default="1.0,0.8")                   # 추가 열 sif_frac_b* · sif_rate_b* 의 box (1.0 = 프레임 전체, 0.8 = 안쪽 80 %)
    ap.add_argument("--esdf_cache", default=None)                       # esdf 에만 (eval_chain 과 같음)
    ap.add_argument("--coll_args", default="")                          # pcr CLI 옵션 그대로 (예 "--radius_frac 0.02 --exclude_subject --frames_col")
    ap.add_argument("--sif_args", default=SIF_ARGS_DEFAULT)             # SiF CLI 옵션 그대로 (기본 = R878 옵션)
    ap.add_argument("--scenes", default=None)                           # scene 목록 파일 (기본 전부)
    ap.add_argument("--entries", default=None)                          # entry 이름 목록 파일 (기본 전부)
    ap.add_argument("--layout", default="combined", choices=["combined", "arm"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stage", default="score,merge")
    a = ap.parse_args()
    if a.arms_file:
        a.arm += [l.strip() for l in open(a.arms_file) if l.strip() and not l.startswith("#")]
    assert a.arm, "--arm 또는 --arms_file"
    labs = [x.split("=", 1)[0] for x in a.arm]
    assert len(set(labs)) == len(labs) and not {"GT", "gt"} & set(labs), f"arm 라벨 중복·예약어 (GT/gt): {labs}"
    a.ref_eval_dir = a.ref_eval_dir or a.arm[0].split("=", 1)[1]
    a.methods = [m for m in a.coll.split(",") if m]
    a.sif_modes = [m for m in a.sif.split(",") if m]
    assert set(a.sif_modes) <= {"render", "mesh"}, "--sif 는 render · render,mesh · mesh"
    a.mesh_only = a.sif_modes == ["mesh"]                               # [R894] mesh 만 = 점군 렌더 없음 (GPU 안 씀, TRUMANS mesh_grid scene 만)
    os.makedirs(a.out, exist_ok=True)
    ns = build_namespaces(a)
    plan_ = plan(a, ns)
    PLAN = plan_
    scenes = sorted(set(plan_[0]) | set(plan_[1]))
    print(f"[scene_score] scene {len(scenes)} · coll {a.methods} · sif {a.sif_modes} · arms {len(labs)} {labs[:8]}", flush=True)
    st = a.stage.split(",")
    if "score" in st:
        jobs = jobs_of(a, scenes); t0 = time.time(); n = 0
        if a.workers <= 1:
            _init(a, plan_)
            for log in map(score_job, jobs):
                n += len(log); print(f"[{n}/{len(scenes)}] {time.time() - t0:.0f} s  {log[-1][0]} {log[-1][1]}", flush=True)
        else:
            with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a, plan_)) as pool:
                for log in pool.imap_unordered(score_job, jobs):
                    n += len(log); print(f"[{n}/{len(scenes)}] {time.time() - t0:.0f} s  {log[-1][0]} {log[-1][1]}", flush=True)
        print(f"[scene_score] score {time.time() - t0:.1f} s", flush=True)
    if "merge" in st:
        merge(a, ns, plan_, scenes)


if __name__ == "__main__":
    main()
