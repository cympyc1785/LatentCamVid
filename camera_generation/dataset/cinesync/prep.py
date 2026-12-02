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
import argparse, contextlib, fcntl, hashlib, json, os, sys, time, uuid
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sys as _s_, os.path as _o_; _s_.path.insert(0, _o_.dirname(_o_.abspath(__file__))); import cs_paths as CSP   # [12-02]
ROOT = CSP.V1   # [12-02] v1 store = CineSync/_v1
SCHEMA = 1
REPO = "/data1/cympyc1785/LatentCamVid"
SRC = {   # dataset → 원본 위치 (읽기만)
    "v6": dict(corpus="/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full",
               seg="/data1/cympyc1785/data/DynPose-100K-nd/eval_data/seg_instances",
               recon="/data1/cympyc1785/data/DynPose-100K/eval_data/recon_and_seg",
               scene=f"{REPO}/camera_generation/dataset/out_dynpose_v5nd",
               clip="/data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm/clip8x8_r945",
               rgbd=f"{REPO}/tmp/r820/out/gendop/rgbd",
               scene_fallback=f"{REPO}/camera_generation/dataset/out_dynpose_v5",   # graph 만 있는 옛 세대 (v5nd 에 없는 4,529 편 중 비 TRUMANS)
               tagtext="/data1/cympyc1785/data/DynPose-LBM/tagtext_r10m/dynpose"),   # release baseline 이 쓴 tag 문장 정본 (prompts_tagtext.json concise)
}
SRC["trumans"] = dict(SRC["v6"], seg="/data1/cympyc1785/data/TRUMANS-Lite/eval_data/seg_instances", recon="/data1/cympyc1785/data/TRUMANS-Lite/eval_data/recon_and_seg",
                      scene=f"{REPO}/camera_generation/dataset/out_trumans")   # [11-14] TRUMANS test 1,223 편은 v6_full/dynpose/tru_* 에 같은 da3 형식으로 있다 (v6 split 에는 없음)
for _ds, _root, _pr, _sfx in (("recam", "/data1/cympyc1785/data/r998_rc_first49_x600", "prompts_vlm_relab.json", "_oc_relab"),
                              ("cinescene", "/data1/cympyc1785/data/cs_first49_x600", "prompts_vlm.json", "_oc")):   # [11-14] 평가 전용 세트 (SOTA 표와 같은 문장·subject 판, scale05 보고서 규약)
    SRC[_ds] = dict(corpus=f"{_root}/corpus", seg=None, recon=None, scene=f"{_root}/graph", scene_fallback=f"{_root}/graph", clip=None, rgbd=None, tagtext=None,
                    prompts=_pr, track_sfx=(_sfx, "_oc", ""), splits={f"{_ds}_test": "seg_list_dynpose_test.txt", f"{_ds}_test_new": "seg_list_dynpose_test_new.txt"})
# [11-14] recam·cinescene 의 tag 문장 = SOTA release 채점 때 GT 카메라를 tagging 한 문장 (eval 폴더 caption "Concise Interaction", 문장 판과 무관)
SRC["recam"]["tagtext_evaldir"] = "/data1/cympyc1785/LatentCamVid/tmp/r998/sota_r998_rc_first49_x600/text_tag"
SRC["cinescene"]["tagtext_evaldir"] = "/data1/cympyc1785/LatentCamVid/tmp/r998/sota_cs_first49_x600_n600/text_tag"
SPLITS_TRU = {"trumans_trackh01": "seg_list_dynpose_test_truall_trackh01.txt", "trumans_all": "seg_list_dynpose_test_truall.txt"}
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


def _tmp(p, ext=""):   # 병렬 안전: 작성자마다 고유 임시 이름 → os.replace 로 원자 교체 (읽는 쪽은 반쯤 쓴 파일을 못 봄)
    return f"{p}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}{ext}"


def write_json(p, obj):
    tmp = _tmp(p); json.dump(obj, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, p)


def save_npz(p, **arrs):
    tmp = _tmp(p, ".npz"); np.savez_compressed(tmp, **arrs); os.replace(tmp, p)


@contextlib.contextmanager
def vlock(ds, v):   # 영상 단위 잠금 (meta.json 읽기-고치기-쓰기 보호). 잠금 파일은 해시 256 개로 공유 (파일 수 절약)
    os.makedirs(f"{ROOT}/.locks", exist_ok=True)
    f = open(f"{ROOT}/.locks/{int(hashlib.md5(f'{ds}/{v}'.encode()).hexdigest(), 16) % 256:03d}.lock", "a")
    fcntl.flock(f, fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN); f.close()


def fingerprint(paths):   # 이어하기 판정용: 입력 파일 (크기·mtime). 입력이 바뀌면 ready 여도 다시 만든다
    out = {}
    for p in paths:
        try:
            s = os.stat(p); out[p] = [s.st_size, int(s.st_mtime)]
        except OSError:
            out[p] = None
    return out


def up_to_date(m, stage, inputs):
    return bool(m["ready"].get(stage)) and m.get("inputs", {}).get(stage) == fingerprint(inputs)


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
    IN = [f"{da3}/pose.npz", f"{da3}/avg_scale_context_first_cam"]
    if up_to_date(m, "camera", IN) and not force:
        return "skip"
    p = np.load(f"{da3}/pose.npz"); E = p["extrinsics"].astype(np.float64)               # (T,3,4) OpenCV w2c, world = 첫 프레임 카메라
    W2C = np.tile(np.eye(4), (len(E), 1, 1)); W2C[:, :3, :] = E; C2W = np.linalg.inv(W2C)
    sdir = f"{da3}/avg_scale_context_first_cam"; Sk = {f[:-5]: float(jload(f"{sdir}/{f}")) for f in sorted(os.listdir(sdir)) if f.endswith(".json")} if os.path.isdir(sdir) else {}
    Sv = float(np.median(list(Sk.values()))) if Sk else float("nan")
    save_npz(f"{vdir(ds, v)}/camera.npz", c2w=C2W.astype(np.float32), K=p["intrinsics"].astype(np.float32), S=np.float32(Sv))
    img = f"{S['corpus']}/dynpose/{v}/images_4"; n = len([f for f in os.listdir(img) if f.endswith(".png")]) if os.path.isdir(img) else 0
    src = {"frames": img if n else None, "depth": f"{da3}/dense_depth378.npz", "masks": f"{S['seg']}/{v}" if S.get("seg") and os.path.isdir(f"{S['seg']}/{v}") else None,
           "recon": f"{S['recon']}/{v}" if S.get("recon") and os.path.isdir(f"{S['recon']}/{v}") else None,
           "cloud": f"{S['scene']}/{v}/cloud.npz", "esdf": f"{S['scene']}/{v}/esdf_cache.npz",
           "graph": next((x for x in (f"{S['scene']}/{v}/scene_graph.json", f"{S['scene_fallback']}/{v}/scene_graph.json") if os.path.exists(x)), None),
           "gravity": f"{S['scene']}/{v}/geocalib_gravity.json", "gendop_clip8x8": f"{S['clip']}/{v}.npz" if S.get("clip") else None, "gendop_rgbd": f"{S['rgbd']}/{v}" if S.get("rgbd") else None,
           "corpus_da3": da3}
    src = {k: (os.path.realpath(x) if (x and os.path.exists(x)) else None) for k, x in src.items()}   # 실경로 (v6 폴더는 여러 세대를 가리키는 symlink 묶음, SPECS §1.8)
    h, w = (int(2 * p["intrinsics"][0, 1, 2]), int(2 * p["intrinsics"][0, 0, 2]))
    m.update(n_frames=int(len(E)), hw=[h, w], S=Sv, S_per_key=Sk, src=src)
    m.setdefault("inputs", {})["camera"] = fingerprint(IN)
    m["ready"].update(camera=True, frames=bool(src["frames"]), depth=bool(src["depth"]), masks=bool(src["masks"]), cloud=bool(src["cloud"]),
                      esdf=bool(src["esdf"]), graph=bool(src["graph"]), gendop_clip=bool(src["gendop_clip8x8"]), gendop_rgbd=bool(src["gendop_rgbd"]))
    put_meta(ds, v, m, "ingest"); return "ok"


def st_subjects(ds, v, force=False):
    """subjects.json/npz ← target_track(_oc)·subject_box(_oc)·subject_text_fin (세그 key → anchor). 같은 anchor 는 한 번만."""
    m = get_meta(ds, v); da3 = f"{SRC[ds]['corpus']}/dynpose/{v}/da3"
    IN = [f"{da3}/target_track{x}.npz" for x in SRC[ds].get("track_sfx", ("_oc", ""))] + [f"{da3}/{x}" for x in ("subject_text_fin.json", "subject_text.json")]
    if up_to_date(m, "subjects", IN) and not force:
        return "skip"
    arrs, subj = {}, {}
    txt = jload(f"{da3}/subject_text_fin.json", {}) or jload(f"{da3}/subject_text.json", {})
    for sfx in SRC[ds].get("track_sfx", ("_oc", "")):   # _oc 판 (학습 config 가 쓰는 것) 우선 (recam = _oc_relab)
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
    m.setdefault("inputs", {})["subjects"] = fingerprint(IN)
    m["ready"]["subjects"] = bool(subj); m["n_subjects"] = len(subj); put_meta(ds, v, m, "subjects"); return f"ok {len(subj)}"


def st_segments(ds, v, force=False):
    """segments.json (preset·aim·anchor·문장) + segments_gt.npz (GT c2w)."""
    m = get_meta(ds, v); da3 = f"{SRC[ds]['corpus']}/dynpose/{v}/da3"
    TT = f"{SRC[ds]['tagtext']}/{v}/da3/prompts_tagtext.json" if SRC[ds].get("tagtext") else None
    PF = SRC[ds].get("prompts", "prompts_vlmfin.json")
    IN = [f"{da3}/{x}" for x in (PF, "target_poses.npz")] + ([TT] if TT else []) + ([f"{SRC[ds]['tagtext_evaldir']}/test"] if SRC[ds].get("tagtext_evaldir") else [])
    if up_to_date(m, "segments", IN) and not force:
        return "skip"
    P = jload(f"{da3}/{PF}", {}); TG = jload(TT, {}) or {} if TT else {}   # tag 정본 = tagtext_r10m (SPECS §1.8)
    tp = np.load(f"{da3}/target_poses.npz", allow_pickle=True); keys = [str(k) for k in tp["keys"]]
    gt = {f"c2w__{k}": np.linalg.inv(tp["extrinsics"][i].astype(np.float64)).astype(np.float32) for i, k in enumerate(keys)}
    segs = []
    for k in keys:
        p = P.get(k, {}); vid = str(tp["variant_id"][keys.index(k)]); tg = TG.get(k, {}) if isinstance(TG, dict) else {}
        tag = (tg.get("prompt_camera_with_scene_video") or {}).get("concise") if isinstance(tg, dict) else None
        tsrc = "tagtext_r10m" if tag else None
        if not tag and SRC[ds].get("tagtext_evaldir"):   # [11-14] tagtext json 이 없는 세트 → SOTA 채점 eval 폴더의 tag caption
            cj = jload(f"{SRC[ds]['tagtext_evaldir']}/test/dynpose_{v}_{k}_caption.json", {}) or {}
            tag = cj.get("Concise Interaction"); tsrc = "sota_text_tag_evaldir" if tag else None
        segs.append(dict(key=k, frame_idx=p.get("frame_idx"), preset=p.get("preset"), aim=p.get("aim"), anchor=vid.split("__")[0],
                         anchor_label=p.get("anchor_label"), variant_id=vid, text_vlm=(p.get("prompt_camera_with_scene_video") or {}).get("concise"),
                         text_tag=tag, text_tag_src=tsrc, S=m.get("S_per_key", {}).get(k),
                         gt_src="target_poses.npz", hole_fraction=p.get("hole_fraction"), subject_visible_frac=p.get("subject_visible_frac")))
    save_npz(f"{vdir(ds, v)}/segments_gt.npz", **gt); write_json(f"{vdir(ds, v)}/segments.json", {"segments": segs})
    m.setdefault("inputs", {})["segments"] = fingerprint(IN)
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


def st_anchors(ds, v, force=False):
    """[11-14] scene graph 의 **모든** 노드 (dyn·stat) 의 track·OBB 를 subjects_all.npz/json 에 (subject 바꾸기용).
    식은 fit/bank/export_target_track.node_track_world · node_box_axes_world 그대로 (+ box_height_var 사이드카), 지칭구 = instance_desc_r739 (VLM, 있으면)."""
    m = get_meta(ds, v); g = (m.get("src") or {}).get("graph")
    if not g:
        return "no_graph"
    gd = os.path.dirname(g); hv = f"{gd}/box_height_var_v6.json"; desc = f"{gd}/instance_desc_r739.json"
    IN = [g, hv, desc]
    if up_to_date(m, "anchors", IN) and not force:
        return "skip"
    sys.path.insert(0, f"{REPO}/camera_generation/dataset")
    from fit.bank.export_target_track import node_track_world, node_box_axes_world
    G = json.load(open(g)); T_wg = np.asarray(G["frames"]["T_wg"], float); n = int(G["num_frames"]); nodes = {x["id"]: x for x in G["nodes"]}
    if os.path.exists(hv):
        for nid, h in (jload(hv, {}) or {}).get("nodes", {}).items():
            if nid in nodes: nodes[nid]["_box_height_var"] = h.get("ext") or h.get("h")
    D = (jload(desc, {}) or {}).get("descriptions", {}); have = {a["anchor"] for a in (jload(f"{vdir(ds, v)}/subjects.json", {}) or {}).get("anchors", [])}
    arrs, rows = {}, []
    for nid, nd in nodes.items():
        arrs[f"track__{nid}"] = node_track_world(nd, T_wg, n, fill="interp").astype(np.float32)
        arrs[f"axes__{nid}"] = node_box_axes_world(nd, T_wg, n).astype(np.float32)
        d = D.get(nid, {}); fr = (nd.get("track") or {}).get("frames")
        rows.append(dict(anchor=nid, kind=nid.split("_")[0], noun=nd.get("label") or d.get("label"), text=d.get("description", ""), text_src="instance_desc_r739" if d else None,
                         sam3_track_id=nd.get("track_id"), merged_from=nd.get("merged_from"), n_track_frames=len(fr) if fr else None, in_corpus_subjects=nid in have))
    save_npz(f"{vdir(ds, v)}/subjects_all.npz", **arrs); write_json(f"{vdir(ds, v)}/subjects_all.json", {"source": os.path.realpath(g), "anchors": rows})
    m.setdefault("inputs", {})["anchors"] = fingerprint(IN); m["ready"]["anchors"] = True; m["n_anchors"] = len(rows); put_meta(ds, v, m, "anchors")
    return f"ok {len(rows)}"


STAGES = {"anchors": st_anchors, "ingest": st_ingest, "subjects": st_subjects, "segments": st_segments, "check": st_check}


def run_one(args):
    ds, v, stages, force = args; res = {}
    for s in stages:
        try:
            with vlock(ds, v):   # 같은 영상의 단계는 한 번에 하나 (다른 영상끼리는 병렬)
                res[s] = STAGES[s](ds, v, force)
        except Exception as ex:
            res[s] = f"ERR {type(ex).__name__}: {ex}"
    return v, res


def st_splits(ds):
    os.makedirs(f"{ROOT}/splits", exist_ok=True); n = {}
    for name, f in (SRC[ds].get("splits") or (SPLITS_TRU if ds == "trumans" else SPLITS_V6)).items():
        L = [l.strip() for l in open(f"{SRC[ds]['corpus']}/{f}") if l.strip()]
        write_lines = [f"{ds}/{x.split('/')[1]}/{x.split('/')[2]}" for x in L]
        p = f"{ROOT}/splits/{name}.txt"; tmp = _tmp(p); open(tmp, "w").write("\n".join(write_lines) + "\n"); os.replace(tmp, p); n[name] = len(write_lines)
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
    p = f"{ROOT}/index.tsv"; tmp = _tmp(p); open(tmp, "w").write("\n".join(rows) + "\n"); os.replace(tmp, p); return len(rows) - 1


def st_vocab():
    """vocab/presets.json — 데이터에 실제로 쓰인 preset 어휘 (CineSync 세그 집계) + 정의 (lbm.presets aim) · 그룹 (preset_groups) · 별칭 · split 별 세그 수."""
    sys.path.insert(0, f"{REPO}/camera_generation/dataset")
    from lbm.presets import PRESETS
    from lbm.preset_groups import group_of
    ALIAS = {"free_pedestal_up": "pedestal_up", "free_pedestal_down": "pedestal_down"}   # 궤적 동일·캡션만 targetless (tmp/r1002/run.py ALIAS 와 같음)
    sp = {}
    for name in ("v6_train", "v6_test"):
        f = f"{ROOT}/splits/{name}.txt"
        if os.path.exists(f):
            for l in open(f):
                if l.strip(): sp[l.strip()] = name
    cnt = {}
    for ds in sorted(x for x in os.listdir(ROOT) if os.path.isdir(f"{ROOT}/{x}") and x not in ("splits", "vocab", ".locks")):
        for v in os.listdir(f"{ROOT}/{ds}"):
            d = jload(f"{ROOT}/{ds}/{v}/segments.json")
            for sg in (d or {}).get("segments", []):
                p = sg.get("preset")
                if not p: continue
                c = cnt.setdefault(p, {"all": 0}); c["all"] += 1
                k = sp.get(f"{ds}/{v}/{sg['key']}")
                if k: c[k] = c.get(k, 0) + 1
    out = []
    for p in sorted(cnt):
        d = PRESETS.get(p)
        out.append(dict(preset=p, aim=(d[1] if d else None), group=group_of(p), alias_of=ALIAS.get(p), defined=bool(d), counts=cnt[p],
                        v5f76=bool(cnt[p].get("v6_train"))))   # v5f 고정 76 종 = v6 train 에 쓰인 것 (zoom·s_curve·roll·legacy 는 split 밖 세그에만)
    os.makedirs(f"{ROOT}/vocab", exist_ok=True); write_json(f"{ROOT}/vocab/presets.json", {"n": len(out), "presets": out,
        "note": "aim = lbm.presets PRESETS[p][1] (look_at|free), group = lbm.preset_groups.group_of (free | oc_look_at | oc_non_look_at)"})
    return len(out)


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
    if a.stage == "vocab":
        print("presets", st_vocab()); return
    if a.stage == "index":
        print("index rows", st_index()); return
    vids = [x for x in a.videos.split(",") if x] + ([l.strip().split("/")[-1] if l.count("/") < 2 else l.strip().split("/")[1] for l in open(a.video_list) if l.strip()] if a.video_list else [])
    vids = list(dict.fromkeys(vids))
    if not vids and os.path.isdir(f"{ROOT}/{a.dataset}"):   # [11-14] 목록 없이 부르면 조용히 아무것도 안 했다 → 이미 CineSync 에 있는 영상 전부
        vids = sorted(d for d in os.listdir(f"{ROOT}/{a.dataset}") if os.path.isfile(f"{ROOT}/{a.dataset}/{d}/meta.json")); print(f"영상 목록 없음 → {a.dataset} 전체 {len(vids)} 편", flush=True)
    stages = ["ingest", "subjects", "segments"] if a.stage == "all" else a.stage.split(",")
    with ProcessPoolExecutor(a.workers) as ex:
        for v, res in ex.map(run_one, [(a.dataset, v, stages, a.force) for v in vids]):
            print(v, res, flush=True)
    print("index rows", st_index())


if __name__ == "__main__":
    main()
