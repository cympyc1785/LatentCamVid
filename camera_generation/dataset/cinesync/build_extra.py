"""CineSync 새 영상 빌드 — 이 코드가 답하는 질문: "v6 에 없는 영상 (DynPose-100K 등) 을 CineSync 에 넣으려면 무엇을 만들어야 하고, 지금 어디까지 됐나?"

v6 를 만든 파이프라인 스크립트를 그대로 부르되, 출력은 전부 CineSync/_build/ 아래 새 루트에만 쓴다 (원본 eval_data · out_dynpose_* 쓰기 금지).
단계 (--stage, 쉼표, 이어하기 — 각 스크립트의 skip_done / 마커 사용):
  mask    : fit/ingest/dynpose_dynamic_mask_from_seg.py --out_eval_data _build/eval_data (SAM3 seg 합집합 dynamic mask)
  gravity : fit/ingest/geocalib_gravity.py (env geocalib) → _build/out/<v>/geocalib_gravity.json
  graph   : exec/run_bank.py --config configs/bank/cinesync_extra.json --stages graph → _build/out/<v>/scene_graph.json
  anchors : 모든 노드 track·OBB (prep.st_anchors 와 같은 식) → CineSync/<dataset>/<v>/subjects_all.npz/json
남은 것 (다음 단계, GPU·서버 필요): VLM 지칭구 (describe_instances_vlm) · bank fit (GT 카메라) · 코퍼스 export (pose·depth·target_*) · CLIP 캐시.

사용: python camera_generation/dataset/cinesync/build_extra.py --dataset dp100k_extra --video_list <file> --stage mask,gravity,graph,anchors --gpu 2
"""
import argparse, json, os, subprocess, sys, time

import sys as _s_, os.path as _o_; _s_.path.insert(0, _o_.dirname(_o_.abspath(__file__))); import cs_paths as CSP   # [12-02]
ROOT = CSP.V1; REPO = CSP.REPO;   # [12-02] v1 store = CineSync/_v1
DS = f"{REPO}/camera_generation/dataset"
B = f"{ROOT}/_build"; SRC_EVAL = {"dp100k_extra": "/data1/cympyc1785/data/DynPose-100K", "vista_eval": "/data1/cympyc1785/data/Vista4D-Eval-Data", "dv_extra": "/data1/cympyc1785/data/DV-Extra"}   # [R1125] vista_eval = Vista4D 평가 53 영상 (주어진 시작 시점 실험)   # 데이터셋 루트 (그 아래 eval_data/{seg_instances,recon_and_seg})
PV = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"; PGEO = "/data1/cympyc1785/miniconda3/envs/geocalib/bin/python"
a = None


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True); os.makedirs(B, exist_ok=True); open(f"{B}/build.log", "a").write(m + "\n")


def sh(tag, cmd, env=None):
    os.makedirs(f"{B}/logs", exist_ok=True); t0 = time.time()
    rc = subprocess.call(cmd, cwd=DS, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "OMP_NUM_THREADS": "8", **(env or {})}, stdout=open(f"{B}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    return rc


def st_mask():
    sh("mask", [PV, "fit/ingest/dynpose_dynamic_mask_from_seg.py", "--eval_data", SRC_EVAL[a.dataset], "--out_eval_data", f"{B}/data", "--videos", *a.vids, *a.mask_extra.split()])
    link_seg()


def link_seg():
    """graph 는 recon 과 같은 루트 아래 seg_instances/<v> 를 읽는다 → 원본을 영상 폴더 단위로 링크 (영상당 1 개, 읽기 전용)."""
    d = f"{B}/data/eval_data/seg_instances"; os.makedirs(d, exist_ok=True)
    for v in a.vids:
        s = f"{SRC_EVAL[a.dataset]}/eval_data/seg_instances/{v}"
        if os.path.isdir(s) and os.path.islink(f"{d}/{v}") and os.readlink(f"{d}/{v}") != s:   # [R1125] --src_eval 로 소스를 바꾸면 링크도 새 소스로
            os.remove(f"{d}/{v}")
        if os.path.isdir(s) and not os.path.lexists(f"{d}/{v}"):
            os.symlink(s, f"{d}/{v}")


def st_gravity():
    sh("gravity", [PGEO if os.path.exists(PGEO) else PV, "fit/ingest/geocalib_gravity.py", "--eval_data", f"{B}/data", "--output_root", f"{B}/out", "--videos", *a.vids])


def st_graph():
    cfg = f"{DS}/configs/bank/cinesync_extra.json"
    if True:   # 매번 다시 씀 — 경로를 고친 뒤에도 옛 파일이 남아 graph 가 옛 eval_data 를 읽은 사고 (11-14)
        json.dump({"_why": "11-14 CineSync 새 영상 (v6 밖) graph — v5f_nd 인자 그대로, 출력·eval_data 만 CineSync/_build", "extends": "v5f_nd.json",
                   "generation": "cinesync_extra", "output_root": f"{B}/out", "eval_data": f"{B}/data", "stages": ["graph"]}, open(cfg, "w"), indent=1, ensure_ascii=False)
    link_seg()
    vf = f"{B}/videos.txt"; open(vf, "w").write("\n".join(a.vids) + "\n")
    sh("graph", [PV, "exec/run_bank.py", "--config", cfg, "--videos", vf, "--stages", "graph", "--gpu", a.gpu, "--log_dir", f"{B}/logs/bank"])


def st_anchors():
    sys.path.insert(0, DS); sys.path.insert(0, f"{DS}/cinesync")
    import numpy as np, prep as P
    from fit.bank.export_target_track import node_track_world, node_box_axes_world
    n_ok = 0
    for v in a.vids:
        g = f"{B}/out/{v}/scene_graph.json"; d = f"{ROOT}/{a.dataset}/{v}"
        if not os.path.exists(g):
            log(f"anchors {v}: graph 없음"); continue
        os.makedirs(d, exist_ok=True); G = json.load(open(g)); T_wg = np.asarray(G["frames"]["T_wg"], float); n = int(G["num_frames"]); arrs, rows = {}, []
        for nd in G["nodes"]:
            nid = nd["id"]; arrs[f"track__{nid}"] = node_track_world(nd, T_wg, n, fill="interp").astype(np.float32); arrs[f"axes__{nid}"] = node_box_axes_world(nd, T_wg, n).astype(np.float32)
            rows.append(dict(anchor=nid, kind=nid.split("_")[0], noun=nd.get("label"), text="", text_src=None, sam3_track_id=nd.get("track_id"), merged_from=nd.get("merged_from")))
        P.save_npz(f"{d}/subjects_all.npz", **arrs); P.write_json(f"{d}/subjects_all.json", {"source": g, "anchors": rows})
        m = P.jload(f"{d}/meta.json", {"schema": 1, "dataset": a.dataset, "video": v, "ready": {}, "src": {}, "log": []})
        m["src"].update(graph=g, eval_data=f"{B}/data/eval_data/recon_and_seg/{v}"); m["ready"].update(graph=True, anchors=True); m["n_anchors"] = len(rows)
        P.write_json(f"{d}/meta.json", m); n_ok += 1
    log(f"anchors {n_ok}/{len(a.vids)}")


def st_sheet():
    """이 영상에서 subject 로 고를 수 있는 개체가 무엇인가? — 모든 graph 노드의 SAM3 mask 를 색·라벨로 겹친 시트.
    출력: --sheet_out/<v>/ f00·f24·f48.jpg · subjects.mp4 · anchors.json (노드 id · noun · 보이는 프레임 수 · 최대 면적)."""
    sys.path.insert(0, DS)
    import cv2, numpy as np
    from scene_graph.io import SegInstances
    pal = [(66, 135, 245), (245, 66, 66), (66, 245, 120), (245, 200, 66), (200, 66, 245), (66, 230, 245), (245, 130, 200), (150, 245, 66)]
    for v in a.vids:
        g = f"{B}/out/{v}/scene_graph.json"; od = f"{a.sheet_out}/{v}"
        if not os.path.exists(g) or os.path.exists(f"{od}/subjects.mp4"):
            continue
        os.makedirs(od, exist_ok=True); G = json.load(open(g)); seg = SegInstances(f"{B}/data/eval_data/seg_instances/{v}", "dyn")
        cap = cv2.VideoCapture(f"{B}/data/eval_data/recon_and_seg/{v}/video.mp4"); frames = []
        while True:
            ok, fr = cap.read()
            if not ok: break
            frames.append(fr)
        nodes = [nd for nd in G["nodes"] if nd.get("kind") == "dyn"]; rows = []
        tmp = f"{od}/subjects.tmp.{os.getpid()}.mp4"; h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
        for t, fr in enumerate(frames[: seg.num_frames]):
            im = fr.copy()
            for i, nd in enumerate(nodes):
                tids = [nd["track_id"]] + [x for x in (nd.get("merged_from") or []) if isinstance(x, int)]
                m = np.zeros((h, w), bool)
                for tid in tids:
                    mk = seg.track_mask(tid, t)
                    if mk is not None: m |= np.asarray(mk, bool)
                if not m.any(): continue
                c = pal[i % len(pal)]; im[m] = (0.5 * im[m] + 0.5 * np.array(c)).astype(np.uint8)
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cs, -1, c, 2)
                ys, xs = np.nonzero(m); lab = f"{nd['id']} {nd.get('label')}"
                cv2.putText(im, lab, (int(xs.min()), max(20, int(ys.min()) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4); cv2.putText(im, lab, (int(xs.min()), max(20, int(ys.min()) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
            vw.write(im)
            if t in (0, 24, 48): cv2.imwrite(f"{od}/f{t:02d}.jpg", cv2.resize(im, (w // 2, h // 2)))
        vw.release(); os.replace(tmp, f"{od}/subjects.mp4")
        rows = [dict(anchor=nd["id"], noun=nd.get("label"), visible_frames=nd.get("num_visible_frames"), max_area=nd.get("max_area_frac"), moving=nd.get("moving")) for nd in nodes]
        P = f"{od}/anchors.json"; json.dump(rows, open(P + ".tmp", "w"), indent=1); os.replace(P + ".tmp", P)
    log(f"sheet → {a.sheet_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="dp100k_extra"); ap.add_argument("--video_list", required=True)
    ap.add_argument("--sheet_out", default=f"{REPO}/results/20261114_keepcand_nonv6/keep/subjects")
    ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="0")
    ap.add_argument("--src_eval", default=None)   # [R1125] 이 실행만 소스 루트 바꾸기 (예 Vista4D-Eval-Data-fix — 고친 seg_instances). 기본 = SRC_EVAL 그대로
    ap.add_argument("--mask_extra", default="")   # [R1125] mask 단계 dynmask 추가 인자 (예 "--fill_holes 7")
    a = ap.parse_args()
    if a.src_eval: SRC_EVAL[a.dataset] = a.src_eval
    assert a.gpu in (open(f"{REPO}/tmp/gpuq/allowed").read().strip() or "0123"), "GPU allowed 밖"
    a.vids = [l.strip().split("/")[-1] for l in open(a.video_list) if l.strip()]
    for s in a.stage.split(","):
        globals()[f"st_{s}"]()
    log(f"=== build_extra {a.stage} DONE ===")
