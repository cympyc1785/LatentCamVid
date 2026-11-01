"""이 코드가 답하는 질문: 데이터셋 캡션의 카메라 동작 서술이 그 데이터셋 자신의 궤적과 얼마나 맞나? (text–trajectory consistency, 규칙 기반)

R636 (사용자 2026-10-31 "text–trajectory consistency … 나머진 우선 돌려봐줘"). LLM·VLM 판정 (역캡션 함의 · CameraBench 식 VQA)
은 GPU 자리가 나면 따로 — 여기는 GPU 없이 도는 **규칙 기반 절 검사**다.

절 추출 (정규식 사전, 방향어가 붙은 동사만 — "rolls of fabric" 같은 명사 오검출을 막는다):
  translation  dolly/push in · move forward · approach → forward | dolly/pull out/back · move backward/away → backward
               truck/move/slide left|right · orbit/arc left|right → left|right | pedestal/crane/boom/rise/move up|down → up|down
  rotation     pan/yaw left|right → yaw | tilt/pitch up|down → pitch | roll left|right → roll
  static       camera remains/stays/holds static|still|stationary
  track        tracks/follows/tracking/following (피사체 기준) · centered  keeping … centered / in the center
판정 (궤적 = 같은 pipeline 태거 tag, 프레임 가중):
  방향 절   그 성분 (이동 6 방향 / 회전 6) 이 덮는 프레임 비율 ≥ --min_frac (기본 0.1) 이면 일치, 아니면서 반대 방향이 ≥ min_frac 이면 모순.
  static    translation static 프레임 비율 ≥ min_frac.
  track     피사체 변위 D_s 가 장면 스케일의 --track_min 보다 크면, 카메라 변위의 D_s 방향 성분 ≥ 0.5·|D_s| 이면 일치 (피사체가 거의 안 움직이면 판정 없음).
  centered  피사체 투영이 화면 중앙 80% 상자 안에 든 프레임 비율 ≥ 0.8.
코퍼스별 입력 (태그는 R596 pipeline 세팅: fps 10 · diff 0.6 · angular 0.005 · pipeline 분절기):
  cinesync  v5f_full (61,061) · prompts_v2 concise · da3/tag_r596pipe (meanray) · target_track (피사체) · target_poses (K)
  datadop   DataDoP valid · Concise Interaction · tmp/r596/tag_datadop_pipe (샷 전체 49 리샘플, meanray) · 피사체 없음 (track/centered 판정 없음)
  et        E.T. traj 전체 · caption/<id>.txt · --stage tag 가 클립 전체를 49 로 리샘플해 태깅 (원 단위, 유효 fps = 49 / (N/25)) · char (피사체)
  pulp      PulpMotion traj 전체 · caption_cam/<id>.txt · 같은 태깅 · 피사체 없음 (smpl 만 있음)
산출: <out>/per_entry_<corpus>.csv · summary.json (절 종류별 일치율 · 모순율 · entry 평균 일치율).
사용: tag 단계 = GenDoP env (`--stage tag --corpus et pulp`), check 단계 = numpy 만 (`--stage check --corpus cinesync datadop et pulp`).
"""
import argparse
import csv
import glob
import json
import os
import os.path as osp
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

R = "/data1/cympyc1785/LatentCamVid"
V5 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_all"
SEGS = f"{R}/tmp/r596/v5f_full_segs.txt"
DD = f"{R}/DATA/DataDoP/DataDoP/extracted"
DD_TAG = f"{R}/tmp/r596/tag_datadop_pipe"
ET = f"{R}/DATA/ET/et-data"
PULP = f"{R}/DATA/PulpMotion/pulpmotion-data"
A = None

DIRS = {"forward": "backward", "backward": "forward", "left": "right", "right": "left", "up": "down", "down": "up"}
ROT_OPP = {"yaw left": "yaw right", "yaw right": "yaw left", "pitch up": "pitch down", "pitch down": "pitch up",
           "roll left": "roll right", "roll right": "roll left"}
W = r"(?:\s+\w+){0,3}?\s+"   # 동사와 방향어 사이 0~3 단어 ("pans slowly to the right")
PATTERNS = [   # (정규식, 종류, 값)
    (rf"\b(?:dolly|dollies|dollying|dollied|push|pushes|pushing|pushed){W}?(?:in|forward|closer|toward)", "t", "forward"),
    (rf"\bmov\w*{W}?(?:forward|closer|in\b|toward)|\bapproach\w*|\bforward (?:move|movement|motion)", "t", "forward"),
    (rf"\b(?:dolly|dollies|dollying|dollied|pull|pulls|pulling|pulled){W}?(?:out|back|backward|away)", "t", "backward"),
    (rf"\bmov\w*{W}?(?:backward|backwards|back\b|away)|\bretreat\w*|\bbackward (?:move|movement|motion)", "t", "backward"),
    (rf"\b(?:truck\w*|mov\w*|slid\w*|strafe\w*|shift\w*|orbit\w*|arc\w*|circl\w*){W}?(?:to the |towards the )?(left|right)", "t", None),
    (rf"\b(?:pedestal\w*|crane\w*|boom\w*|ris\w*|rais\w*|lift\w*|mov\w*|ascend\w*|elevat\w*){W}?(up|upward|upwards)", "t", "up"),
    (rf"\b(?:pedestal\w*|crane\w*|boom\w*|lower\w*|mov\w*|descend\w*|drop\w*){W}?(down|downward|downwards)", "t", "down"),
    (rf"\b(?:pan|pans|panning|panned|yaw|yaws|yawing|yawed){W}?(?:to the )?(left|right)", "yaw", None),
    (rf"\b(?:tilt|tilts|tilting|tilted|pitch|pitches|pitching|pitched){W}?(up|upward|upwards|down|downward|downwards)", "pitch", None),
    (rf"\b(?:roll|rolls|rolling|rolled){W}?(?:to the )?(left|right)", "roll", None),
]
STATIC_RE = re.compile(r"\b(?:remains?|stays?|holds?|is|starts?|begins?|keeps?)\s+(?:\w+\s+){0,2}?(?:static|still|stationary|steady|fixed)\b|\bstatic (?:shot|camera|position)\b|\bremains? in place\b")
TRACK_RE = re.compile(r"\b(?:tracks?|tracking|tracked|follows?|following|followed)\b(?! by)")
CENTER_RE = re.compile(r"\bkeeping\b[^.,;]{0,80}?\b(?:centered|centred|in the center|in the centre|in frame|in view)\b")


def clauses(text):
    """문장 → [(종류, 값)] (등장 순서, 중복 제거 안 함)."""
    t = " " + text.lower() + " "
    out = []
    for pat, kind, val in PATTERNS:
        for m in re.finditer(pat, t):
            v = val if val is not None else m.group(m.lastindex or 0).replace("upward", "up").replace("downward", "down").rstrip("s")
            v = {"upward": "up", "downward": "down"}.get(v, v)
            if kind == "t":
                out.append(("t", v))
            else:
                out.append(("r", f"{kind} {v}"))
    if STATIC_RE.search(t):
        out.append(("static", "static"))
    if TRACK_RE.search(t):
        out.append(("track", "track"))
    if CENTER_RE.search(t):
        out.append(("center", "center"))
    return out


def tag_fracs(chunks):
    """chunk 목록 → (translation 성분별 프레임 비율, rotation 라벨별 비율, static 비율)."""
    n = sum(c["end"] - c["start"] + 1 for c in chunks) or 1
    tr, rot, st = Counter(), Counter(), 0
    for c in chunks:
        L = c["end"] - c["start"] + 1
        mv = c["move"]
        if mv == "static":
            st += L
        else:
            for part in mv.replace("move ", "").split(" and "):
                tr[part.strip()] += L
        if c["angular"] != "static":
            rot[c["angular"]] += L
    return {k: v / n for k, v in tr.items()}, {k: v / n for k, v in rot.items()}, st / n


def judge(cl, chunks, subj=None):
    """절 하나 → 'ok' | 'contra' | 'miss' | 'na'."""
    tr, rot, st = tag_fracs(chunks)
    kind, v = cl
    m = A.min_frac
    if kind == "t":
        if tr.get(v, 0) >= m:
            return "ok"
        return "contra" if tr.get(DIRS[v], 0) >= m else "miss"
    if kind == "r":
        if rot.get(v, 0) >= m:
            return "ok"
        return "contra" if rot.get(ROT_OPP[v], 0) >= m else "miss"
    if kind == "static":
        return "ok" if st >= m else "miss"
    if subj is None:
        return "na"
    if kind == "track":
        cam, sp, scale = subj["cam"], subj["subj"], subj["scale"]
        ds = sp[-1] - sp[0]
        if np.linalg.norm(ds) < A.track_min * scale:
            return "na"
        dc = cam[-1] - cam[0]
        return "ok" if float(dc @ ds) / float(ds @ ds) >= 0.5 else "miss"
    if kind == "center":
        if subj.get("K") is None or subj.get("w2c") is None:
            return "na"
        p = np.einsum("tij,tj->ti", subj["w2c"][:, :3, :3], subj["subj"]) + subj["w2c"][:, :3, 3]
        ok = p[:, 2] > 1e-6
        uv = np.einsum("tij,tj->ti", subj["K"], p / np.maximum(p[:, 2:3], 1e-6))[:, :2]
        W_, H_ = 2 * subj["K"][:, 0, 2], 2 * subj["K"][:, 1, 2]
        inside = ok & (np.abs(uv[:, 0] - W_ / 2) <= 0.4 * W_) & (np.abs(uv[:, 1] - H_ / 2) <= 0.4 * H_)
        return "ok" if inside.mean() >= 0.8 else "miss"
    return "na"


# ---------------------------------------------------------------- 코퍼스별 entry 생성기: (id, text, chunks, subj|None)
def cinesync_scene(scene_keys):
    scene, keys = scene_keys
    d = f"{A.v5_root or V5}/dynpose/{scene}/da3"
    try:
        P = json.load(open(f"{d}/prompts_v2.json"))
        tp = np.load(f"{d}/target_poses.npz", allow_pickle=True); tk = [str(k) for k in tp["keys"]]
        tt = np.load(f"{d}/target_track.npz", allow_pickle=True); ttk = [str(k) for k in tt["keys"]]
        mr = json.load(open(A.mr_json or f"{R}/tmp/r596/mr_frame0.json")).get(scene, [1.0])[0] if A.scale_json else 1.0
    except Exception:
        return []
    out = []
    for k in keys:
        try:
            ch = json.load(open(f"{d}/{A.tag_subdir}/{k}_tag.json"))["chunks"]
        except Exception:
            continue
        subj = None
        if k in tk and k in ttk and bool(tt["valid"][ttk.index(k)]):
            w2c = np.asarray(tp["extrinsics"][tk.index(k)], np.float64)
            subj = {"cam": np.linalg.inv(w2c)[:, :3, 3], "subj": np.asarray(tt["track_world"][ttk.index(k)], np.float64),
                    "scale": mr, "w2c": w2c, "K": np.asarray(tp["intrinsics"][tk.index(k)], np.float64)}
        out.append((f"{scene}/{k}", P[k]["prompt_camera_with_scene_video"]["concise"], ch, subj))
    return out


def datadop_one(f):
    rel = osp.relpath(f, DD_TAG)[:-len("_tag.json")]
    try:
        cap = json.load(open(f"{DD}/{rel}_caption.json"))["Concise Interaction"]
        return [(rel, cap, json.load(open(f))["chunks"], None)]
    except Exception:
        return []


def ext_one(args):
    corpus, line = args
    d = json.loads(line); root = ET if corpus == "et" else PULP
    cap_dir = "caption" if corpus == "et" else "caption_cam"
    try:
        text = open(f"{root}/{cap_dir}/{d['id']}.txt").read().strip()
    except Exception:
        return []
    subj = None
    if corpus == "et" and osp.isfile(f"{root}/char/{d['id']}.npy"):
        t = np.loadtxt(f"{root}/traj/{d['id']}.txt", ndmin=2).reshape(-1, 3, 4); ch = np.load(f"{root}/char/{d['id']}.npy")
        if len(ch) == len(t):
            subj = {"cam": t[:, :, 3], "subj": ch.astype(np.float64), "scale": float(np.linalg.norm(t[0, :, 3] - ch[0])) or 1.0}
    return [(d["id"], text, d["chunks"], subj)]


def entries(corpus, pool):
    if corpus == "cinesync":
        S = defaultdict(list)
        for l in open(A.segs or SEGS):
            _, s, k = l.strip().split("/"); S[s].append(k)
        items = sorted(S.items())[:A.limit or None]
        return (e for r in pool.imap_unordered(cinesync_scene, items, chunksize=16) for e in r)
    if corpus == "datadop":
        fs = sorted(glob.glob(f"{DD_TAG}/*/*_tag.json"))[:A.limit or None]
        return (e for r in pool.imap_unordered(datadop_one, fs, chunksize=64) for e in r)
    lines = open(f"{A.out}/tags_{corpus}_full.jsonl").read().splitlines()[:A.limit or None]
    return (e for r in pool.imap_unordered(ext_one, [(corpus, l) for l in lines], chunksize=64) for e in r)


def stage_check():
    os.makedirs(A.out, exist_ok=True)
    summ = json.load(open(f"{A.out}/summary.json")) if osp.isfile(f"{A.out}/summary.json") else {}
    with Pool(A.workers) as pool:
        for corpus in A.corpus:
            by_kind = defaultdict(Counter); ent_scores = []; n_ent = n_noclause = 0
            lab = A.label or corpus
            with open(f"{A.out}/per_entry_{lab}.csv", "w", newline="") as fo:
                w = csv.writer(fo); w.writerow(["id", "n_clause", "ok", "contra", "miss", "na", "score", "clauses", "text"])
                for eid, text, ch, subj in entries(corpus, pool):
                    n_ent += 1
                    cls = clauses(text); res = [judge(c, ch, subj) for c in cls]
                    for c, r in zip(cls, res):
                        by_kind[c[0]][r] += 1
                    judged = [r for r in res if r != "na"]
                    if not judged:
                        n_noclause += 1
                    else:
                        ent_scores.append(sum(r == "ok" for r in judged) / len(judged))
                    w.writerow([eid, len(cls), res.count("ok"), res.count("contra"), res.count("miss"), res.count("na"),
                                f"{ent_scores[-1]:.3f}" if judged else "", " | ".join(f"{a}:{b}={r}" for (a, b), r in zip(cls, res)), text[:300]])
            kinds = {k: {"n": sum(c.values()), **{r: round(c[r] / max(sum(c.values()) - c["na"], 1), 4) for r in ("ok", "contra", "miss")}, "na": c["na"]}
                     for k, c in by_kind.items()}
            tot = Counter(); [tot.update(c) for c in by_kind.values()]
            judged = sum(tot.values()) - tot["na"]
            summ[lab] = {"n_entries": n_ent, "entries_without_judged_clause": n_noclause,
                            "entry_mean_consistency": round(float(np.mean(ent_scores)), 4) if ent_scores else None,
                            "clause_ok": round(tot["ok"] / max(judged, 1), 4), "clause_contra": round(tot["contra"] / max(judged, 1), 4),
                            "by_kind": kinds}
            print(lab, json.dumps(summ[lab]), flush=True)
    json.dump(summ, open(f"{A.out}/summary.json", "w"), indent=1)


def _tag_ext(args):
    corpus, n = args
    root = ET if corpus == "et" else PULP
    try:
        t = np.loadtxt(f"{root}/traj/{n}.txt", ndmin=2).reshape(-1, 3, 4)
        if len(t) < 2:
            return None
        c = np.tile(np.eye(4), (len(t), 1, 1)); c[:, :3, :] = t
        seg = dict(SEG); seg["fps"] = 49.0 / (len(t) / 25.0)     # 49 로 리샘플한 시간축 (원 25 fps)
        r = TAGGER.tag_trajectory(c, 49, seg, False, convert=True, pose_scale=1.0)
        return json.dumps({"id": n, "n_frames": len(t), "chunks": r["chunks"]})
    except Exception:
        return None


def stage_tag():
    """E.T.·PulpMotion 클립 **전체**를 49 pose 로 리샘플해 pipeline 태거로 (캡션이 클립 전체를 서술하므로). GenDoP env."""
    global TAGGER, SEG
    sys.argv[1:1] = ["--gendop_root", "/data1/cympyc1785/pipeline/GenDoP"]
    sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "fit/caption"))
    import caption_cameras_datadop as TAGGER  # noqa: E402
    SEG = dict(cam_static_threshold=0.02, cam_diff_threshold=0.6, angular_static_threshold=0.005, fps=10.0, smoothing_window_size=18, min_chunk_size=10)
    os.makedirs(A.out, exist_ok=True)
    with Pool(A.workers) as pool:
        for corpus in A.corpus:
            root = ET if corpus == "et" else PULP
            ids = sorted(x[:-4] for x in os.listdir(f"{root}/traj") if x.endswith(".txt"))[:A.limit or None]
            m = 0
            with open(f"{A.out}/tags_{corpus}_full.jsonl", "w") as fo:
                for r in pool.imap_unordered(_tag_ext, [(corpus, i) for i in ids], chunksize=64):
                    if r:
                        fo.write(r + "\n"); m += 1
            print("tag", corpus, len(ids), "->", m, flush=True)


TAGGER = SEG = None


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tag", "check"], required=True)
    ap.add_argument("--corpus", nargs="+", default=["cinesync", "datadop", "et", "pulp"])
    ap.add_argument("--out", default=f"{R}/results/20261031_text_traj_consistency")
    ap.add_argument("--min_frac", type=float, default=0.1)      # 절 성분이 덮어야 하는 프레임 비율
    ap.add_argument("--track_min", type=float, default=0.1)     # 피사체 변위 / 장면 스케일 이 이보다 작으면 track 판정 없음
    ap.add_argument("--scale_json", type=int, default=1)        # cinesync 장면 스케일 = frame0 meanray (tmp/r596/mr_frame0.json)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    # [R665] cinesync 형식의 다른 코퍼스 (예 ReCamMaster n100) — 비우면 v5f_full 그대로. --label 은 summary·csv 이름
    ap.add_argument("--v5_root", default="")
    ap.add_argument("--segs", default="")
    ap.add_argument("--mr_json", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--tag_subdir", default="tag_r596pipe")   # [R665] cinesync 태그 폴더 (예 장면 스케일을 피사체 거리로 바꾼 tag_r596pipe_subj)
    A = ap.parse_args()
    if A.stage == "tag":
        A.argv_saved = list(sys.argv)
        stage_tag()
    else:
        stage_check()


if __name__ == "__main__":
    main()
