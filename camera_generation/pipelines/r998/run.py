"""(R998) 이 코드가 답하는 질문: ReCamMaster unseen 세트 (R651 n100 300 세그) 를 preset 이 고르게 약 600 으로 늘린 코퍼스를 어떻게 만드나.
사용자 11-12 "recammaster도 비슷하게 preset 다양하게끔 샘플링해서 더 늘리고 싶은데" → "권장대로 진행해줘" (first49 유지 · 로컬 영상 572 장면 · 합계 약 600).
기존 R651 코드 (tmp/archive/r651.tar → tmp/r998/r651src) 를 import 해서 쓰고 원본·기존 코퍼스 (r651_rc_first49_n100 · n100b) 는 읽기만 한다.
pool : P0 = n100 장면의 안 쓴 카메라 (graph·recon 그대로, 새 key 4..) · P1 = n100b (recon·SAM3·geocalib 끝, graph 만) · P2 = 영상 있는 나머지 장면 (prep 전부, 최대 --nnew)
선택 : R971 label_v5 규칙 (preset_v2 v3·v4·v5) + [R998] pan/tilt 분기 (static_look_at 중 이동 < 0.05 L 이고 yaw/pitch ≥ 15° → pan_X/tilt_X, --no_pantilt 면 예전대로)
       (scene, label) 당 하나 · 'static' 제외 · 장면당 새 target ≤ --cap · 기존 300 과 합쳐 label 당 --T (static_look_at --Ts) · 희귀 label 먼저
캡션 : R665 recap_v2 와 같다 (pivot_axes → v2_preset → caption_presets_v2 문구, 지칭구 = graph instance_desc VLM, 없으면 'the person' 으로 두고 caption_source 에 표시)
단계 : plan · link · clip · gt · prep · desc · corpus · recap · check · dense · molmo2 · sota   (GPU 는 --gpu 한 장, 0~3 만)
사용 : python run.py --stage plan,link,clip,gt,prep --gpu 1 [--pilot]"""
import argparse, collections, glob, json, os, shutil, subprocess, sys, time, importlib.util
import numpy as np
os.environ["R651_DS"] = "recam"; os.environ["R651_VAR"] = "first49"
R = "/data1/cympyc1785/LatentCamVid"; T = f"{R}/tmp/r998"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
sys.path.insert(0, T)
import stats as ST   # exact.json · approx.json 를 만든 판정 (R971 preset_v2 v5 + pivot 근사)
M = ST.R651          # R651 run.py (cams · rel · clip · caption_rules · pivot_axes · v2_preset)
OLD = {"n100": "/data1/cympyc1785/data/r651_rc_first49_n100", "n100b": "/data1/cympyc1785/data/r651_rc_first49_n100b"}
PVV = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"; PLL = "/data1/cympyc1785/miniconda3/envs/latentcam/bin/python"
PGEO = "/data1/cympyc1785/miniconda3/envs/geocalib/bin/python"
RUN_OURS = "results/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"   # = sotagap RUN
a = None


def P(*x):
    return os.path.join(a.out, *x)


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True)
    os.makedirs(P("work"), exist_ok=True); open(P("work", "run.out"), "a").write(m + "\n")


def sh(tag, cmd, cwd=DS, env=None, ok_fail=False):
    assert a.gpu in ("0", "1", "2", "3", "4", "5"), a.gpu   # CLAUDE.md: GPU 0~5 (11-16 사용자 4·5 허용)
    os.makedirs(P("work", "logs"), exist_ok=True); log(f"start {tag} GPU {a.gpu}")
    rc = subprocess.call(cmd, cwd=cwd, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "OMP_NUM_THREADS": "4", **(env or {})},
                         stdout=open(P("work", "logs", f"{tag}.log"), "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc}")
    if rc and not ok_fail:
        raise SystemExit(f"{tag} 실패 → {P('work', 'logs', tag + '.log')}")
    return rc


def sel():
    return json.load(open(P("select.json")))


def failed():
    f = P("work", "failed.json"); return set(json.load(open(f))) if os.path.isfile(f) else set()


def scenes(pools=("P0", "P1", "P2")):
    bad = failed(); return [o for o in sel() if o["pool"] in pools and o["scene"] not in bad]


# ------------------------------------------------------------------ plan
def label_of(preset, pt):
    """[R998] pan/tilt 분기: v5 규칙이 static_look_at 으로 묶는 회전 전용 카메라 (cam01·02) 를 pan/tilt 로. --no_pantilt 면 예전 라벨 그대로."""
    return pt if (a.pantilt and preset == "static_look_at" and pt) else preset


def stage_plan():
    E = json.load(open(f"{T}/exact.json"))["rows"]; A = {s["sid"]: s for s in json.load(open(f"{T}/approx.json"))["scenes"]}
    D = json.load(open(f"{T}/diversify.json"))   # first49 근사 pt (pan/tilt) 라벨
    s100 = {o["scene_id"]: o for o in json.load(open(f"{OLD['n100']}/select.json"))}; s100b = {o["scene_id"]: o for o in json.load(open(f"{OLD['n100b']}/select.json"))}
    pt = {(sid, c["cam"]): c["pt"] for sid, v in D.items() for c in v["first49"]["cams"]}
    noperson = set()
    for sid, o in list(s100b.items()):   # SAM3 사람 0 (rc18s1 등) → graph 실패하므로 P1 에서 뺀다. recon 이 없는 장면 (select 에만 있음) 은 P2 로
        ed = f"{OLD['n100b']}/eval/eval_data"
        if not os.path.isfile(f"{ed}/recon_and_seg/{o['scene']}/cameras.npz"):
            del s100b[sid]; continue
        mf = f"{ed}/seg_instances/{o['scene']}/meta.json"
        if not os.path.isfile(mf) or sum(len(f) for f in json.load(open(mf))["frames"]) == 0:
            noperson.add(sid)
    if a.balance == "caption":   # [R998] 캡션 preset (R665 pivot + guard) 기준 균형 — 기존 300 은 n100 prompts_v2 preset 그대로
        existing = collections.Counter(e["preset"] for f in glob.glob(f"{OLD['n100']}/corpus/dynpose/*/da3/prompts_v2.json") for e in json.load(open(f)).values())
        CL = CapLabel()
    else:   # 기본 = R971 v5 (+ pan/tilt 분기)
        existing = collections.Counter(label_of(r["preset"], pt[(r["sid"], r["cam"])]) for r in E if r["role"] == "tgt")
    cand = collections.defaultdict(list); info = {}
    xs = {o["scene_id"] for x in a.exclude_select.split(",") if x for o in json.load(open(x))}   # [R1031] 쉼표로 여러 select   # [R1030] 이미 쓴 장면 빼기 (비우면 예전 그대로)
    for sid, s in A.items():
        if sid in xs:
            continue
        if a.pools != "P0,P1,P2" and ("P0" if sid in s100 else "P1" if sid in s100b else "P2") not in a.pools.split(","):
            continue
        if sid in s100:
            pool, src = "P0", s100[sid]["src"]
            rows = [dict(cam=r["cam"], preset=r["preset"], move=r["move"]) for r in E if r["sid"] == sid and r["role"] == "unused" and r["shared0"]]
        else:
            if sid in s100b:
                if sid in noperson:
                    continue
                pool, src = "P1", s100b[sid]["src"]
            elif s["nvid"] == 10:
                pool = "P2"; sc = ST_src(s["cams"])
                if sc is None:
                    continue
                src = sc["cam"]
            else:
                continue
            g0 = next(c["g0"] for c in s["cams"] if c["cam"] == src)
            rows = [c for c in s["cams"] if c["g0"] == g0 and c["cam"] != src]
        by = collections.defaultdict(list)
        cl = CL(sid, pool, src, [r["cam"] for r in rows]) if a.balance == "caption" else None
        for r in rows:
            lb = cl[r["cam"]] if cl else label_of(r["preset"], pt[(sid, r["cam"])])
            if lb not in ("static", "static_hold"):
                by[lb].append(r)
        for lb, L in by.items():
            L = sorted(L, key=lambda r: r["move"]); cand[lb].append((pool, sid, L[len(L) // 2]["cam"]))
        info[sid] = dict(pool=pool, src=src)
    avail = {p: len(v) for p, v in cand.items()}
    lim = lambda p: a.Ts if p == "static_look_at" else a.Tpt if p.startswith(("pan_", "tilt_")) else a.T   # [R998] pan/tilt 4 종 상한 따로 (사용자 11-12 "20")
    need = collections.Counter({p: max(0, lim(p) - existing.get(p, 0)) for p in cand})
    by = collections.defaultdict(dict)
    for p, v in cand.items():
        for c in v:
            by[c[1]][p] = c[2]
    pick = collections.defaultdict(list)

    def wanted(sid):
        return sorted([p for p in by[sid] if need[p] > 0], key=lambda p: avail[p])[: a.cap]

    def take(sid):
        for p in wanted(sid):
            pick[sid].append((p, by[sid][p])); need[p] -= 1

    for pool in ("P0", "P1"):
        for sid in sorted((s for s in by if info[s]["pool"] == pool), key=lambda s: (-sum(1 / avail[p] for p in by[s]), s)):
            take(sid)
    left = sorted(s for s in by if info[s]["pool"] == "P2")
    for _ in range(a.nnew):
        if a.target_total and 300 + sum(len(v) for v in pick.values()) >= a.target_total:   # 합계 목표 (기존 300 포함) 에 닿으면 새 장면 그만
            break
        best = max(left, key=lambda s: (sum(1 / avail[p] for p in wanted(s)), s), default=None)
        if best is None or not wanted(best):
            break
        left.remove(best); take(best)
    out = []
    for sid, L in sorted(pick.items(), key=lambda x: ({"P0": 0, "P1": 1, "P2": 2}[info[x[0]]["pool"]], x[0])):
        pool = info[sid]["pool"]
        if pool == "P0":
            o = s100[sid]; tg = o["tgts"] + [c for _, c in L]; lab = [None] * 3 + [p for p, _ in L]
        else:
            tg = [c for _, c in L]; lab = [p for p, _ in L]
        out.append(dict(scene_id=sid, scene=M.short(sid), pool=pool, src=info[sid]["src"], tgts=tg, sel_label=lab, n_old=3 if pool == "P0" else 0))
    have = {o["scene_id"] for o in out}
    for sid, o in sorted(s100.items()):   # 새 target 이 없는 n100 장면도 기존 3 개는 그대로 싣는다 (합계 = 기존 300 + 새)
        if sid not in have and "P0" in a.pools.split(","):   # [R1030] P2 만 (확장분 폴더) 이면 기존 n100 은 안 싣는다
            out.append(dict(scene_id=sid, scene=M.short(sid), pool="P0", src=o["src"], tgts=list(o["tgts"]), sel_label=[None] * len(o["tgts"]), n_old=len(o["tgts"])))
    if a.pilot:   # P0 3 장면 (pan/tilt 를 고른 장면 먼저) · P1 1 · P2 2
        p0 = sorted([o for o in out if o["pool"] == "P0"], key=lambda o: (not any(str(l).startswith(("pan", "tilt")) for l in o["sel_label"]), o["scene"]))[:3]
        out = p0 + [o for o in out if o["pool"] == "P1"][:1] + [o for o in out if o["pool"] == "P2"][:2]
    os.makedirs(a.out, exist_ok=True); json.dump(out, open(P("select.json"), "w"), indent=1)
    comb = collections.Counter(existing)
    for o in out:
        for l in o["sel_label"]:
            if l:
                comb[l] += 1
    summ = dict(new=sum(len([l for l in o["sel_label"] if l]) for o in out), scenes=dict(collections.Counter(o["pool"] for o in out)),
                new_by_pool={p: sum(len([l for l in o["sel_label"] if l]) for o in out if o["pool"] == p) for p in ("P0", "P1", "P2")},
                existing=dict(existing.most_common()), combined=dict(comb.most_common()), args=dict(T=a.T, Ts=a.Ts, cap=a.cap, nnew=a.nnew, pantilt=a.pantilt, pilot=a.pilot))
    json.dump(summ, open(P("plan_summary.json"), "w"), indent=1)
    log(f"plan 새 target {summ['new']} {summ['new_by_pool']} 장면 {summ['scenes']} → 합계 {300 + summ['new'] if not a.pilot else '(pilot)'}")
    log("plan 합계 분포 " + json.dumps(summ["combined"], ensure_ascii=False))


class CapLabel:
    """[R998 --balance caption] 후보 카메라의 캡션 preset (corpus·recap 과 같은 pivot_axes_guard → v2_preset) 을 미리 센다.
    P0 = n100 graph (track·S·k) 로 정확히, P1·P2 = 카메라 파일만 (subject = 전 카메라 광축 pivot 정지 가정, S = cS·L) 근사."""
    def __init__(self):
        M.V2 = json.load(open(f"{DS}/configs/caption_presets_v2.json"))["presets"]; self.M661 = ST._load("r661", f"{T}/r661src/r661/run.py")
        self.cS = json.load(open(f"{T}/approx.json"))["cS"]; fx = 24.0 / 23.76 * 640; self.K = np.array([[fx, 0, 320], [0, fx, 180], [0, 0, 1.0]])

    def __call__(self, sid, pool, src, cams):
        names, C = M.cams(f"{M.MC}/{sid}"); C = {n: C[n][:49] for n in names}; inv0 = np.linalg.inv(C[src][0]); out = {}
        if pool == "P0":
            s = M.short(sid); g = json.load(open(f"{OLD['n100']}/graph/{s}/scene_graph.json")); S = float(g["scale"]["S"])
            sys.path.insert(0, f"{DS}/fit/bank"); import export_target_track as X
            node = [n for n in g["nodes"] if n["id"].startswith("dyn")][0]; tr = np.asarray(X.node_track_world(node, np.asarray(g["frames"]["T_wg"]), 49), float)
            Cd = np.asarray(g["cameras"]["cam_c2w_world"], float); pg = (inv0[None] @ C[src])[:, :3, 3]; k = float((Cd[:, :3, 3] * pg).sum() / (pg * pg).sum())
            K = np.asarray(g["cameras"]["K"], float)[0].copy(); K[:2] *= 0.5
        else:
            pv = ST.pivot(list(C.values())); q = (inv0 @ np.r_[pv, 1])[:3]; tr = np.repeat(q[None], 49, 0); k = 1.0; S = self.cS * float(np.linalg.norm(q)); K = self.K
        for n in cams:
            c = inv0[None] @ C[n]; c[:, :3, 3] *= k
            out[n] = M.v2_preset(pivot_axes_guard(dict(c2w=c, K=K, track=tr, S=S), self.M661))
        return out


def ST_src(cams):   # R651 select 규칙: 이동 > 0.3 m 중 회전 최소
    srcs = [c for c in cams if c["move"] > 0.3]
    return min(srcs, key=lambda c: c["rot"]) if srcs else None


# ------------------------------------------------------------------ link (기존 산출물은 symlink 로 읽기만)
def _ln(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def stage_link():
    for o in sel():
        s = o["scene"]; base = OLD["n100"] if o["pool"] == "P0" else OLD["n100b"] if o["pool"] == "P1" else P("eval_new")
        root = base if o["pool"] == "P2" else f"{base}/eval"
        for sub in ("recon_and_seg", "seg_instances"):
            if os.path.isdir(f"{root}/eval_data/{sub}/{s}"):
                _ln(f"{root}/eval_data/{sub}/{s}", P("eval", "eval_data", sub, s))
        if o["pool"] == "P0":
            _ln(f"{OLD['n100']}/graph/{s}", P("graph", s))
        elif o["pool"] == "P1":
            os.makedirs(P("graph", s), exist_ok=True)
            if not os.path.isfile(P("graph", s, "geocalib_gravity.json")):
                shutil.copy(f"{OLD['n100b']}/graph/{s}/geocalib_gravity.json", P("graph", s, "geocalib_gravity.json"))
    open(P("eval", "metadata.csv"), "w").write("video,dynamic\n" + "".join(f"{o['scene']},person\n" for o in sel()))
    log(f"link {len(sel())} 장면")


# ------------------------------------------------------------------ clip · gt
def stage_clip():
    for o in sel():
        if o["pool"] == "P2":
            f = P("src", "dynpose-0000", o["scene"], "video_input.mp4")
            if not os.path.isfile(f):
                M.clip(M.vid_path(o, o["src"]), f)
        if a.gt_video:   # 비교용 GT target 영상 (장당 약 14 MB — 기본 끔, SOTA 채점에는 안 쓴다)
            for k, t in enumerate(o["tgts"], 1):
                f = P("gt_video", f"{o['scene']}_{k}.mp4")
                if k <= o["n_old"]:
                    _ln(f"{OLD['n100']}/gt_video/{o['scene']}_{k}.mp4", f)
                elif not os.path.isfile(f):
                    M.clip(M.vid_path(o, t), f)
    log("clip")


def stage_gt():
    os.makedirs(P("gt"), exist_ok=True)
    for o in sel():
        names, C = M.cams(M.cam_dir(o)); IDX = np.arange(49)
        src = M.rel(C[o["src"]][IDX]); tg = np.stack([M.rel(C[t][IDX]) for t in o["tgts"]])
        assert all(np.allclose(C[n][0], C[o["src"]][0], atol=1e-3) for n in o["tgts"]), (o["scene"], "frame0 공유가 아니다")
        fx = 24.0 / 23.76 * 640; K = np.array([[fx, 0, 320], [0, fx, 180], [0, 0, 1.0]])   # = R651 stage_gt
        if o["n_old"]:
            z = np.load(f"{OLD['n100']}/gt/{o['scene']}.npz")
            assert np.allclose(z["src_c2w"], src, atol=1e-5) and np.allclose(z["tgt_c2w"], tg[:o["n_old"]], atol=1e-5), (o["scene"], "기존 gt 와 다르다")
        np.savez(P("gt", f"{o['scene']}.npz"), src_c2w=src, tgt_c2w=tg, keys=np.array([str(k) for k in range(1, len(o["tgts"]) + 1)]), K=K)
    log(f"gt {len(sel())}")


# ------------------------------------------------------------------ prep (P2: recon·SAM3·dynmask·geocalib, P1+P2: graph)
def stage_prep():
    p2 = [o["scene"] for o in scenes(("P2",))]; p1 = [o["scene"] for o in scenes(("P1",))]
    if p2:
        ing = ["fit/ingest/dynpose_ingest.py", "--src_root", P("src"), "--out_root", P("eval_new"), "--shards", "0000", "--work_dir", P("work", "ingest")]
        sh("recon", [PVV, ing[0], "--stage", "recon", *ing[1:]], env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        open(P("eval_new", "metadata.csv"), "w").write("video,dynamic\n" + "".join(f"{s},person\n" for s in p2))
        for st in ("sam3", "dynmask"):
            sh(st, [PVV, ing[0], "--stage", st, *ing[1:]])
        sh("geocalib", [PGEO, "fit/ingest/geocalib_gravity.py", "--eval_data", P("eval_new"), "--output_root", P("graph"), "--videos", *p2])
        stage_link()
    bad = failed()
    for s in p1 + p2:
        if os.path.isfile(P("graph", s, "scene_graph.json")):
            continue
        rc = sh(f"graph_{s}", [PVV, "fit/graph/build_scene_graph.py", "--video", s, "--eval_data", P("eval"), "--output_root", P("graph"), "--scene_scale_mode", "points_first_cam",
                                "--scene_scale_stride", "1", "--gravity_source", "geocalib", "--no_skip_done", "--no_overlay", "--no_topdown", "--obb_trim_quantile", "0.02",
                                "--prefer_person_label"], ok_fail=True)   # = R651 stage_prep graph 인자
        g = P("graph", s, "scene_graph.json")
        if rc or not os.path.isfile(g) or not any(n["id"].startswith("dyn") for n in json.load(open(g))["nodes"]):
            bad.add(s); log(f"graph 실패/사람 노드 없음 → 제외 {s}")
    json.dump(sorted(bad), open(P("work", "failed.json"), "w"))


def stage_desc():
    """VLM 지칭구 (R665 과 같은 describe_instances_vlm, Qwen3-VL-30B-A3B vLLM). 서버는 --api 에 떠 있어야 한다 (stage serve)."""
    v = [o["scene"] for o in scenes(("P1", "P2")) if not os.path.isfile(P("graph", o["scene"], "instance_desc.json"))]
    if v:
        sh("desc", [PVV, "fit/graph/describe_instances_vlm.py", "--videos", *v, "--output_root", P("graph"), "--eval_data", P("eval"), "--nodes", "first_dyn",
                    "--api_base", a.api, "--workers", "6"])


def stage_serve():
    """Qwen3-VL-30B-A3B vLLM 을 screen rc998vlm 에 (R665 chain 과 같은 기동). bf16 약 62 GB — 빈 카드 필요."""
    port = a.api.rsplit(":", 1)[1].split("/")[0]
    cmd = (f"export PATH=/data1/cympyc1785/miniconda3/envs/vllm/bin:$PATH; cd /data1/cympyc1785/pipeline/DynamicVerse/dynamicgen && CUDA_VISIBLE_DEVICES={a.gpu} "
           f"/data1/cympyc1785/miniconda3/envs/vllm/bin/python -m vllm.entrypoints.openai.api_server --model /data1/cympyc1785/pipeline/DynamicVerse/preprocess/pretrained/Qwen3-VL-30B-A3B-Instruct "
           f"--served-model-name Qwen/Qwen3-VL-30B-A3B-Instruct --port {port} --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.85 > {P('work', 'logs', 'vllm.log')} 2>&1")
    os.makedirs(P("work", "logs"), exist_ok=True); subprocess.call(["screen", "-dmS", "rc998vlm", "bash", "-c", cmd])
    while subprocess.call(["curl", "-s", "-m", "3", f"{a.api}/models"], stdout=subprocess.DEVNULL):
        time.sleep(15)
    log("serve up")


# ------------------------------------------------------------------ corpus · recap (R651 stage_corpus · stage_recap_v2 와 같은 식, 경로·key 만 다름)
def desc_of(s):
    if a.subj == "none":   # [11-14 rcswap] x600 원 corpus 는 지칭구 단계 전에 만들어졌다 (run.out "recap 지칭구 없음") → 같은 결과를 다시 만들려면 빈 지칭구
        return ""
    if a.subj == "r982":   # [R998] CamxTime (tmp/r982 subject) 과 같은 VLM 지칭구 — stage subject 산출
        f = P("work", "subject.json")
        return json.load(open(f)).get(s, "") if os.path.isfile(f) else ""
    f = P("graph", s, "instance_desc.json")
    if os.path.isfile(f):
        g = json.load(open(P("graph", s, "scene_graph.json"))); nid = [n["id"] for n in g["nodes"] if n["id"].startswith("dyn")][0]
        return (json.load(open(f))["descriptions"].get(nid) or {}).get("description", "").strip().rstrip(".")
    return ""


def stage_corpus():
    import csv, imageio.v3 as iio
    from PIL import Image
    sys.path.insert(0, f"{DS}/fit/bank"); import export_target_track as X
    sys.path.insert(0, f"{DS}/fit/caption"); import build_bank_captions as BB
    COR = P("corpus"); segs, segs_new = [], []
    for o in scenes():
        s = o["scene"]; g = json.load(open(P("graph", s, "scene_graph.json"))); S = float(g["scale"]["S"])
        C = np.asarray(g["cameras"]["cam_c2w_world"], float); assert np.allclose(C[0], np.eye(4), atol=1e-5)
        z = np.load(P("gt", f"{s}.npz")); pg = z["src_c2w"][:, :3, 3]; pd = C[:, :3, 3]; k = float((pd * pg).sum() / (pg * pg).sum())
        tg = z["tgt_c2w"].copy(); tg[:, :, :3, 3] *= k; keys = [str(x) for x in z["keys"]]
        node = [n for n in g["nodes"] if n["id"].startswith("dyn")][0]; Twg = np.asarray(g["frames"]["T_wg"])
        tr = np.asarray(X.node_track_world(node, Twg, 49), np.float32); bx = np.asarray(X.node_box_axes_world(node, Twg, 49), np.float32)
        d = f"{COR}/dynpose/{s}/da3"; img = f"{COR}/dynpose/{s}/images_4"; os.makedirs(d, exist_ok=True)
        K = np.asarray(g["cameras"]["K"], float)[0].copy(); K[:2] *= 0.5
        if o["pool"] == "P0":   # 같은 recon 이므로 기존 프레임 PNG 를 그대로 가리킨다 (파일 수 절약)
            _ln(f"{OLD['n100']}/corpus/dynpose/{s}/images_4", img)
        elif not os.path.isdir(img) or len(os.listdir(img)) != 49:
            os.makedirs(img, exist_ok=True); fr = iio.imread(P("eval", "eval_data", "recon_and_seg", s, "video.mp4"), plugin="FFMPEG"); assert len(fr) == 49
            for i, f in enumerate(fr):
                iio.imwrite(f"{img}/{i:05d}.png", np.asarray(Image.fromarray(f).resize((640, 360), Image.BICUBIC)))
        np.savez(f"{d}/pose.npz", extrinsics=np.linalg.inv(C)[:, :3, :4].astype(np.float32), intrinsics=np.repeat(K[None], 49, 0).astype(np.float32))
        V = len(keys)
        np.savez(f"{d}/target_poses.npz", extrinsics=np.linalg.inv(tg).astype(np.float32), intrinsics=np.repeat(K[None, None], V, 0).repeat(49, 1).astype(np.float32),
                 keys=np.array(keys), variant_id=np.array([f"r651_{s}_{k_}" if i < o["n_old"] else f"r998_{s}_{k_}" for i, k_ in enumerate(keys)]))
        np.savez(f"{d}/target_track.npz", track_world=np.repeat(tr[None], V, 0), valid=np.ones(V, bool), keys=np.array(keys), anchor_id=np.array([node["id"]] * V))
        np.savez(f"{d}/subject_box.npz", axes_world=np.repeat(bx[None], V, 0), valid=np.ones(V, bool), keys=np.array(keys), anchor_id=np.array([node["id"]] * V))
        ds = desc_of(s); subj = ds or "the person"; pron = BB.pronoun_of(subj)[1] if ds else "them"; Pm = {}
        for i, key in enumerate(keys):
            cap, info = M.caption_rules(tg[i], tr, S, subj, pron)
            Pm[key] = {"frame_idx": [0, 49], "prompt_camera_with_scene_video": {"concise": cap}, "variant_id": f"{node['id']}__gt_external", "preset": "gt_external",
                       "preset_raw": "gt_external", "aim": "look_at", "anchor_label": subj.split()[1] if len(subj.split()) > 1 else "person",
                       "caption_fields": {"target_text": subj, "motion": cap[0].lower() + cap[1:].rstrip(".")}, "rule": info,
                       "source": f"ReCamMaster {o['scene_id']} {o['src']}->{o['tgts'][i]} k={k:.4f}", "pool": o["pool"], "sel_label": o["sel_label"][i]}
            segs.append(f"dynpose/{s}/{key}")
            if i >= o["n_old"]:
                segs_new.append(f"dynpose/{s}/{key}")
        for fn in ("prompts.json", "prompts_v2.json"):
            json.dump(Pm, open(f"{d}/{fn}", "w"), ensure_ascii=False, indent=1)
        for sub in ("avg_scale_context_first_cam", "avg_scale"):
            os.makedirs(f"{d}/{sub}", exist_ok=True)
            for key in keys:
                json.dump(S, open(f"{d}/{sub}/{key}.json", "w"))
    with open(f"{COR}/meta_dynpose.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["chunk", "height", "width", "num_images"]); [w.writerow([f"dynpose/{o['scene']}", 360, 640, 49]) for o in scenes()]
    for side in ("train", "test"):
        open(f"{COR}/seg_list_dynpose_{side}.txt", "w").write("\n".join(segs) + "\n")
    open(f"{COR}/seg_list_dynpose_test_new.txt", "w").write("\n".join(segs_new) + "\n")   # 기존 300 을 뺀 새 세그 (SOTA 를 새것만 돌릴 때)
    log(f"corpus 세그 {len(segs)} (새 {len(segs_new)})")


def pivot_axes_guard(e, M661):
    """[R998] R665 pivot_axes 는 제자리 회전 카메라 (cam01·02, 이동 ~1e-23) 에서 광축 교점 = 카메라 중심이 수치 잡음으로 s0>0 을 통과해
    L ≈ 0 → 공전·거리비가 터진다 (파일럿 rc18s125 cam01: pan 38.5° 가 pull_out_arc_right 로). 이동이 subject 거리의 1e-6 미만이면
    pivot_axes 가 cam < 0.05 L 일 때 하는 판정 (pan → tilt, 둘 다 15°) 을 그대로 쓴다. --no_pivot_guard 면 R665 그대로."""
    c, q = e["c2w"], e["track"]; p = c[:, :3, 3]
    if np.linalg.norm(p - p[0], axis=1).max() >= 1e-6 * max(float(np.linalg.norm(q[0] - p[0])), 1e-9):
        return M.pivot_axes(e, M661)[0]
    Rr = c[0, :3, :3].T @ c[-1, :3, :3]; g = Rr[:, 2]; yaw = float(np.degrees(np.arctan2(g[0], g[2]))); pitch = float(np.degrees(np.arcsin(-g[1])))
    ax = {k: "no" for k in M661.AX_KEYS}
    if abs(yaw) >= 15:
        ax["pan"] = "right" if yaw > 0 else "left"
    elif abs(pitch) >= 15:
        ax["tilt"] = "up" if pitch > 0 else "down"
    return ax


def stage_recap():
    """= R651 stage_recap_v2 (R665 pivot 규칙): pivot_axes → v2_preset → caption_presets_v2 문구. pan/tilt 는 pivot_axes 의 pan·tilt 축 그대로 (v2 preset pan_X·tilt_X)."""
    M.V2 = json.load(open(f"{DS}/configs/caption_presets_v2.json"))["presets"]
    M661 = ST._load("r661", f"{T}/r661src/r661/run.py")
    sys.path.insert(0, DS); from lbm.presets import PRESETS
    sys.path.insert(0, f"{DS}/fit/caption"); import build_bank_captions as BB
    cnt = collections.Counter(); nodesc = 0
    for o in scenes():
        s = o["scene"]; d = P("corpus", "dynpose", s, "da3"); ds = desc_of(s); nodesc += not ds
        Pm = json.load(open(f"{d}/prompts_v2.json")); json.dump(Pm, open(f"{d}/prompts_v2_rule.json", "w"), indent=1, ensure_ascii=False)
        tp = np.load(f"{d}/target_poses.npz"); tt = np.load(f"{d}/target_track.npz"); keys = [str(k) for k in tp["keys"]]
        for i, k in enumerate(keys):
            e = dict(c2w=np.linalg.inv(tp["extrinsics"][i].astype(float)), K=tp["intrinsics"][i][0].astype(float), track=tt["track_world"][i].astype(float),
                     S=json.load(open(f"{d}/avg_scale_context_first_cam/{k}.json")))
            ax = pivot_axes_guard(e, M661) if a.pivot_guard else M.pivot_axes(e, M661)[0]; pr = M.v2_preset(ax); subj = Pm[k]["caption_fields"]["target_text"]
            it = BB.pronoun_of(subj)[1] if ds else "them"
            cap = "The camera " + M.V2[pr]["phrase"].format(target=subj, it=it) + "."
            q = dict(Pm[k]); q["prompt_camera_with_scene_video"] = {"concise": cap}; q["preset"] = q["preset_raw"] = pr
            q["aim"] = PRESETS[pr][1] if pr in PRESETS else "look_at"; q["caption_fields"] = dict(q["caption_fields"], motion=cap[0].lower() + cap[1:].rstrip("."), target_text=subj)
            q["caption_source"] = "rule_axes→v2_preset (R651 recap_v2)" + ("" if ds else " · 지칭구 없음 (VLM desc 전)"); Pm[k] = q; cnt[pr] += 1
        json.dump(Pm, open(f"{d}/prompts_v2.json", "w"), indent=1, ensure_ascii=False); json.dump(Pm, open(f"{d}/prompts.json", "w"), indent=1, ensure_ascii=False)
    log(f"recap 지칭구 없음 {nodesc} 장면 · 캡션 preset " + json.dumps(dict(cnt.most_common()), ensure_ascii=False))


# ------------------------------------------------------------------ VLM 문장 (v6 VLM text 문체 = tmp/r982 caption = tmp/r696 R702·R706 생성 프롬프트)
def _vlm():
    sys.path.insert(0, LC); sys.path.insert(0, DS)
    from lbm.vlm import VLMClient
    import models.intent_planner as IP
    return VLMClient(api_base=a.api, temperature=0.7, max_tokens=200), IP


def stage_subject():
    """= tmp/r982 subject(): source 49 프레임 중 8 장 + graph dyn 앵커 label → 외형 지칭구 하나 ("the man in a red jacket", 동작 없음, 10 단어 이하)."""
    from concurrent.futures import ThreadPoolExecutor
    cl, IP = _vlm(); f = P("work", "subject.json"); out = json.load(open(f)) if os.path.isfile(f) else {}

    def one(s):
        g = json.load(open(P("graph", s, "scene_graph.json"))); lab = [n.get("label") for n in g["nodes"] if n["id"].startswith("dyn")][0]
        imgs, _ = IP.sample_frames(P("eval", "eval_data", "recon_and_seg", s, "video.mp4"), 8, P("work", "frames", s))
        q = (f"The images are frames of one video, in order. The main moving subject is a {lab}. Write a short referring phrase for it that identifies it "
             "in this video by its appearance, like \"the man in a red jacket\" or \"the woman with a black backpack\" (start with \"the\", at most 10 words, no actions). "
             'Answer with raw JSON only: {"phrase": "..."}')
        res, _ = cl.chat_json(q, images=imgs, validate=lambda x: [] if str(x.get("phrase", "")).lower().startswith("the ") else ["phrase must start with 'the '"], max_repairs=2)
        return s, (res or {}).get("phrase") or f"the {lab}"

    todo = [o["scene"] for o in scenes() if o["scene"] not in out]
    with ThreadPoolExecutor(8) as ex:
        for s, ph in ex.map(one, todo):
            out[s] = ph
    json.dump(out, open(f, "w"), indent=1); log(f"subject {len(out)} 장면 (새 {len(todo)})")


def combo_v2(preset, aim):
    """v2 캡션 preset → r982 combo 문구 (PRIM_DEFS_V2 블록). r982 combo 와 같은 변환 + pan/tilt·track·static_hold.
    crane = pedestal + centered, push_in_arc = dolly_in + orbit, pull_out_arc = dolly_out + orbit, centered = aim look_at (r982: look_at · orbit 이면 centered)."""
    import re
    toks = re.findall(r"(orbit_(?:left|right)|crane_(?:up|down)|pedestal_(?:up|down)|truck_(?:left|right)|dolly_(?:in|out)|push_in_arc_(?:left|right)|pull_out_arc_(?:left|right)|pan_(?:left|right)|tilt_(?:up|down))", preset)
    m = []
    for t in toks:
        if t.startswith("crane_"):
            m.append("pedestal_" + t.split("_")[1])
        elif t.startswith("push_in_arc_"):
            m += ["dolly_in", "orbit_" + t.split("_")[-1]]
        elif t.startswith("pull_out_arc_"):
            m += ["dolly_out", "orbit_" + t.split("_")[-1]]
        else:
            m.append(t)
    m = m or ["hold"]
    centered = aim == "look_at"
    head = "track + " if preset.startswith("track_") else ""
    return head + " + ".join(sorted(m)) + (" (keep target centered)" if centered else ""), centered, m


def stage_vlmcap():
    """= tmp/r982 caption(): R696 PROMPT (R696_V3) · PRIM_DEFS_V2 · 동의어·방향·Do not 규칙, free (aim free) 는 지칭구 없이. 동작 = recap 의 캡션 preset.
    → <corpus>/dynpose/<s>/da3/<--prompts> (기본 prompts_vlm.json, prompts_v2 와 같은 항목에 concise·target_text 만 교체) + work/captions_vlm.tsv"""
    import csv, random
    from concurrent.futures import ThreadPoolExecutor
    os.environ.setdefault("R696_V3", "1"); sys.path.insert(0, f"{R}/camera_generation/pipelines/r696")
    G = ST._load("r696", f"{R}/camera_generation/pipelines/r696/run.py"); cl, IP = _vlm(); subj = json.load(open(P("work", "subject.json")))
    jobs = []; only = set(open(a.cap_only).read().split()) if a.cap_only else None   # [R998 relab] 바뀐 세그만 (scene/key)
    for o in scenes():
        Pm = json.load(open(P("corpus", "dynpose", o["scene"], "da3", a.cap_src)))   # 동작 preset·aim 출처 (기본 prompts_v2 = 예전)
        jobs += [(o["scene"], k, e) for k, e in Pm.items() if only is None or f"{o['scene']}/{k}" in only]

    def one(j):
        s, k, e = j; c, centered, mv = combo_v2(e["preset"], e.get("aim", "look_at")); rng = random.Random(f"{s}/{k}"); free = e.get("aim") == "free"
        notes = []
        if any(x.startswith("orbit") for x in mv):
            notes.append("orbiting can be said as " + ", ".join(f'"{x}"' for x in rng.sample(G.FORMS["orbit"], len(G.FORMS["orbit"]))))
        if centered and not free:
            notes.append("keeping the subject centered can be said as " + ", ".join(f'"{x}"' for x in rng.sample(G.FORMS["look_at"], len(G.FORMS["look_at"]))))
        dirs = sorted({d for d in ("left", "right", "up", "down") if any(x.endswith("_" + d) for x in mv)} | ({"in"} if "dolly_in" in mv else set()) | ({"out"} if "dolly_out" in mv else set()))
        vary = G.SYN_NOTE + (("\nAny of these wordings is fine (pick one freely): " + "; ".join(notes) + ".") if notes else "") + (G.DIR_NOTE.format(", ".join(dirs)) if dirs else "")
        dont = G.DONT_ALL_EX + (G.DONT_FREE_EX if not centered else [])
        if free:
            prompt = (f"{IP.PRIM_DEFS_V2}\n\nCamera move: {c}\n\nWrite one sentence a user would type to request this camera move for a video. "
                      f"Do not mention any person or object as the subject of the shot.{vary}\n" + "\n".join(dont[:1]) + "\nReply with the sentence only.")
        else:
            prompt = G.PROMPT.format(defs=IP.PRIM_DEFS_V2, combo=c, subject=subj[s], vary=vary, fb="\n" + "\n".join(dont))
        txt, _ = cl.chat(prompt, label="r998")
        return s, k, c, str(txt).strip().strip('"')

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(one, jobs))
    by = collections.defaultdict(dict)
    for s, k, c, t in res:
        by[s][k] = (c, t)
    for o in scenes():
        d = P("corpus", "dynpose", o["scene"], "da3"); Pm = json.load(open(f"{d}/{a.cap_src}")); Q = {}
        base = json.load(open(f"{d}/{a.cap_base}")) if a.cap_base else None   # [R998 relab] 안 바뀐 세그는 기존 문장 그대로
        for k, e in Pm.items():
            if k not in by[o["scene"]]:
                Q[k] = base[k]; continue
            c, t = by[o["scene"]][k]; q = dict(e); q["prompt_camera_with_scene_video"] = {"concise": t}
            q["caption_fields"] = dict(e["caption_fields"], motion=t[0].lower() + t[1:].rstrip(".") if t else "", target_text=subj[o["scene"]])
            q["caption_source"] = f"r982 VLM ({a.vlm_model}) combo={c}"; Q[k] = q
        json.dump(Q, open(f"{d}/{a.prompts}", "w"), indent=1, ensure_ascii=False)
    with open(P("work", "captions_vlm.tsv" if not a.cap_only else f"captions_{os.path.splitext(a.prompts)[0]}.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["scene", "key", "combo", "text"]); w.writerows(res)
    log(f"vlmcap {len(res)} 문장 → {a.prompts}")


# ------------------------------------------------------------------ relab (사용자 11-13: CineScene 검증에서 나온 라벨러 수정)
def pivot_axes_relab(e, M661):
    """[R998 relab] R665 pivot_axes(+guard) 에 두 가지 수정 (tmp/agent/executor.md · results/20261113_cinescene_preset_check):
    (a) truck vs orbit: 공전 각 < 15° 라 truck (side) 이나 수직만 (pedestal/crane) 으로 판정됐어도, 옆 이동 |right_L| ≥ 0.1 이고 |yaw| ≥ 5° 이며
        yaw 부호가 lat 와 반대 (subject 쪽으로 돌며 옆으로 감 = 약한 orbit) 면 orbit_{lat 방향} (수직이 있으면 orbit_X_pedestal_Y). 앞뒤 이동이 있는 경우는 그대로.
    (b) dolly centered: 앞뒤 이동만 있을 때 centered 를 subject track (graph dyn 앵커, e["track"]) 투영이 중앙 절반 박스에 ≥ 90% 프레임인지로 정한다
        (R665 와 같은 spec centered_frac — ReCam x600 recap 은 이미 graph track 을 넘기므로 (b) 는 바뀌는 세그가 없을 수 있다)."""
    c = e["c2w"]; p = c[:, :3, 3]
    if np.linalg.norm(p - p[0], axis=1).max() < 1e-6 * max(float(np.linalg.norm(e["track"][0] - p[0])), 1e-9):
        return pivot_axes_guard(e, M661)   # 제자리 회전 = pan/tilt (guard 그대로)
    ax, info = M.pivot_axes(e, M661); ax = dict(ax)
    lat, yaw = info["right_L"], info["yaw"]
    if ax["orbit"] == "no" and ax["forward"] == "no" and info["cam_L"] >= 0.05 and abs(lat) >= 0.1 and abs(yaw) >= 5 and np.sign(yaw) == -np.sign(lat):
        ax["orbit"] = "right" if lat > 0 else "left"; ax["side"] = "no"; ax["centered"] = "yes"
    if ax["forward"] != "no" and ax["orbit"] == "no" and ax["vertical"] == "no":
        ax["centered"] = "yes" if M661.spec(e)["centered_frac"] >= 0.9 else "no"
    if ax["forward"] != "no" and ax["orbit"] == "no" and a.relab_arc:   # (c) 사용자 11-13 "dolly in look at 에 orbit 이 섞여": subject 둘레 공전 |daz| ≥ 5° 면 push_in_arc / pull_out_arc
        q = e["track"]; v0, v1 = (p[0] - q[0])[[0, 2]], (p[-1] - q[-1])[[0, 2]]
        daz = float(np.degrees(np.arctan2(v0[0] * v1[1] - v0[1] * v1[0], v0 @ v1)))   # = spec orbit_deg (graph subject track 기준)
        if abs(daz) >= 5:
            ax["orbit"] = "right" if lat > 0 else "left"; ax["centered"] = "yes"
    return ax


def stage_relab():
    """600 세그 전부 새 라벨 (pivot_axes_relab → v2_preset) → <da3>/prompts_v2_relab.json (preset·aim 만 바뀜, 원 prompts_v2 는 그대로)
    + work/relab.tsv (old·new) · work/relab_changed.txt (scene/key) · target_track_oc_relab.npz · subject_box_oc_relab.npz (aim look_at 만 valid)."""
    import csv
    M.V2 = json.load(open(f"{DS}/configs/caption_presets_v2.json"))["presets"]; M661 = ST._load("r661", f"{T}/r661src/r661/run.py")
    sys.path.insert(0, DS); from lbm.presets import PRESETS
    rows = []; ch = []
    for o in scenes():
        d = P("corpus", "dynpose", o["scene"], "da3"); Pm = json.load(open(f"{d}/prompts_v2.json")); Q = {}
        tp = np.load(f"{d}/target_poses.npz"); tt = np.load(f"{d}/target_track.npz"); keys = [str(k) for k in tp["keys"]]
        for i, k in enumerate(keys):
            e = dict(c2w=np.linalg.inv(tp["extrinsics"][i].astype(float)), K=tp["intrinsics"][i][0].astype(float), track=tt["track_world"][i].astype(float),
                     S=json.load(open(f"{d}/avg_scale_context_first_cam/{k}.json")))
            old = M.v2_preset(pivot_axes_guard(e, M661)); new = M.v2_preset(pivot_axes_relab(e, M661))
            assert old == Pm[k]["preset"], (o["scene"], k, old, Pm[k]["preset"])
            q = dict(Pm[k]); q["preset"] = q["preset_raw"] = new; q["aim"] = PRESETS[new][1] if new in PRESETS else "look_at"; q["relab_from"] = old; Q[k] = q
            rows.append([o["scene"], k, o["pool"], old, new, Pm[k]["aim"], q["aim"]])
            if new != old:
                ch.append(f"{o['scene']}/{k}")
        json.dump(Q, open(f"{d}/prompts_v2_relab.json", "w"), indent=1, ensure_ascii=False)
        for src, dst, key in (("target_track.npz", "target_track_oc_relab.npz", "track_world"), ("subject_box.npz", "subject_box_oc_relab.npz", "axes_world")):
            z = np.load(f"{d}/{src}", allow_pickle=True); ks = [str(x) for x in z["keys"]]
            val = np.array([bool(z["valid"][i]) and Q[k]["aim"] == "look_at" for i, k in enumerate(ks)])
            np.savez(f"{d}/{dst}", **{key: z[key], "valid": val, "keys": z["keys"], "anchor_id": z["anchor_id"]})
    with open(P("work", "relab.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["scene", "key", "pool", "old", "new", "aim_old", "aim_new"]); w.writerows(rows)
    open(P("work", "relab_changed.txt"), "w").write("\n".join(ch) + "\n")
    mv = collections.Counter((r[3], r[4]) for r in rows if r[3] != r[4])
    log(f"relab 바뀐 세그 {len(ch)} / {len(rows)} · aim 바뀜 {sum(r[5] != r[6] for r in rows)} · 이동 " + json.dumps({f"{x}→{y}": n for (x, y), n in mv.most_common()}, ensure_ascii=False))


# ------------------------------------------------------------------ check
def stage_check():
    """(1) P0 장면의 기존 key 1~3 이 n100 코퍼스와 같은가 (pose·target·캡션) (2) subject 중심이 target 화면 밖인 프레임 비율 (pan/tilt 확인)."""
    rep = dict(old_same=[], old_diff=[], oob=[])
    for o in scenes():
        s = o["scene"]; d = P("corpus", "dynpose", s, "da3"); Pm = json.load(open(f"{d}/prompts_v2.json"))
        tp = np.load(f"{d}/target_poses.npz"); tt = np.load(f"{d}/target_track.npz"); K = tp["intrinsics"][0, 0]
        if o["n_old"]:
            od = f"{OLD['n100']}/corpus/dynpose/{s}/da3"; Po = json.load(open(f"{od}/prompts_v2.json")); to = np.load(f"{od}/target_poses.npz")
            for i in range(o["n_old"]):
                k = str(i + 1); same = (np.allclose(to["extrinsics"][i], tp["extrinsics"][i], atol=1e-4) and Po[k]["preset"] == Pm[k]["preset"]
                                        and Po[k]["prompt_camera_with_scene_video"]["concise"] == Pm[k]["prompt_camera_with_scene_video"]["concise"])
                (rep["old_same"] if same else rep["old_diff"]).append(dict(seg=f"{s}/{k}", old=Po[k]["prompt_camera_with_scene_video"]["concise"], new=Pm[k]["prompt_camera_with_scene_video"]["concise"]))
        for i, k in enumerate(str(x) for x in tp["keys"]):
            w2c = tp["extrinsics"][i].astype(float); q = tt["track_world"][i].astype(float)
            x = np.einsum("tij,tj->ti", w2c[:, :3, :3], q) + w2c[:, :3, 3]; z = x[:, 2]
            u = K[0, 0] * x[:, 0] / np.maximum(z, 1e-6) + K[0, 2]; v = K[1, 1] * x[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
            out = (z <= 0) | (u < 0) | (u >= 640) | (v < 0) | (v >= 360)
            rep["oob"].append(dict(seg=f"{s}/{k}", pool=o["pool"], new=i >= o["n_old"], sel_label=Pm[k].get("sel_label"), preset=Pm[k]["preset"], aim=Pm[k]["aim"],
                                   oob_frac=round(float(out.mean()), 3), oob_last=bool(out[-1])))
    json.dump(rep, open(P("work", "check.json"), "w"), indent=1, ensure_ascii=False)
    by = collections.defaultdict(list)
    for r in rep["oob"]:
        by[r["preset"]].append(r["oob_frac"])
    log(f"check 기존 key 같음 {len(rep['old_same'])} / 다름 {len(rep['old_diff'])} · 화면 밖 비율 preset 별 " +
        json.dumps({p: [len(v), round(float(np.mean(v)), 3)] for p, v in sorted(by.items())}, ensure_ascii=False))


# ------------------------------------------------------------------ dense · molmo2 · sota
def stage_dense():
    v = [o["scene"] for o in scenes()]; f = P("work", "videos.txt"); open(f, "w").write("\n".join(v) + "\n")
    sh("dense", [PVV, "fit/bank/depth_vid_cache.py", "--corpus", P("corpus"), "--eval_data", P("eval", "eval_data", "recon_and_seg"), "--mode", "dense", "--name", "dense_depth378.npz",
                 "--videos", f, "--workers", "1"])


def stage_molmo2():
    txt = {}
    for o in scenes():
        for k, e in json.load(open(P("corpus", "dynpose", o["scene"], "da3", a.prompts))).items():   # [R998] 기본 prompts_vlm (r982 지칭구)
            txt[f"dynpose_{o['scene']}_{k}"] = f"Track {e['caption_fields']['target_text']}." if e.get("aim", "look_at") == "look_at" else ""   # = R651 stage_molmo2 (free 는 빈 문장)
    json.dump(txt, open(P("work", "molmo2_text.json"), "w"), indent=0)
    sh("molmo2", [PLL, "-u", "cache_molmo2_embeddings.py", "--gpu", "0", "--root", P("corpus"), "--seg_prefix", "dynpose", "--splits", "test", "--video_out", P("corpus", "molmo2_cache", "video"),
                  "--text_out", P("corpus", "molmo2_cache", "prefill_noprobe.pt"), "--text_len", "128", "--extra_layer", "21", "--fps", "2.0", "--free_mode", "zero", "--probe", "",
                  "--text_override_json", P("work", "molmo2_text.json"), *(["--free_from_override"] if getattr(a, "label_src", "none") != "none" else [])], cwd=f"{LC}/main", env={"PYTHONPATH": f"{LC}:."})


RX_PRE = "rx6"   # [R998 fix] tagclatr 출력 이름 접두사 — sotagap rc (n100) 의 "rc_" 와 겹치면 tmp/r931/clatr/tag__rc_*@tag.json 을 skip 해 n100 값이 그대로 들어갔다
ORDER_X600 = ["E.T. release", "E.T. CineSync A+OBB", "GenDoP release", "GenDoP 영상 CineSync ep50", "Ours (T+S+G)", "Static", "GT"]   # 사용자 11-12: E.T. CS A · GenDoP CS (이미지판) 행 제외


def _sg():
    """camera_generation/pipelines/sotagap/run.py (rc 세트) 를 import 해 경로만 이 코퍼스로 바꾼 모듈 (원본 파일은 안 고침)."""
    SG = ST._load("sotagap_run", f"{R}/camera_generation/pipelines/sotagap/run.py")
    tagn0 = os.path.basename(a.out.rstrip("/")); tagn = tagn0 + (f"_{a.variant}" if a.variant else "")
    SG.S = dict(B=a.out, E=f"{LC}/eval_my/{tagn}", O=f"{T}/sota_{tagn}", prompts=a.prompts, gendop=P("work", "gendop"), text_vlm=None,
                tag_dir=f"{T}/sota_{tagn0}/text_tag" if (a.variant and os.path.isdir(f"{T}/sota_{tagn0}/text_tag")) else None,   # [R1030] 원 세트 tag 가 없으면 (rcx) 이 variant 폴더 것   # [R998 relab] release tag 문장 (GT 궤적 기술) 은 라벨과 무관 → 원 세트 것을 그대로
                res=a.res or f"{R}/results/{time.strftime('%Y%m%d')}_recam_{tagn}")
    global RX_PRE
    if a.variant or RX_PRE == "rx6":   # [CS fix] cinescene 이 RX.RX_PRE="cs6" 로 정한 접두사는 variant "" 일 때 덮어쓰지 않는다
        RX_PRE = {"": "rx6", "relab": "rx6r", "subold": "rx6so", "subnew": "rx6sn"}[a.variant]
    SG.a = argparse.Namespace(set="rc", gpu=a.gpu, et=a.et, port=a.api.rsplit(":", 1)[1].split("/")[0], model_name=a.vlm_model)   # [R998] release tag 문장 LLM = Qwen3-VL-30B text-only (v6·TRUMANS·CamxTime 과 같음, 기존 ReCam 300 은 2507)
    SG.log = lambda m: log("[sota] " + m)

    def et_sub(kind):   # [R998 fix] sotagap etA·etAbox 는 `sotagap/run.py --set rc` 를 subprocess 로 불러 n100 세트 (SETS["rc"]) 에 썼다 → 이 run.py 의 etinfer 로
        SG.sh(f"et{kind}", ["/data1/cympyc1785/miniconda3/envs/GenDoP/bin/python", "-u", os.path.abspath(__file__), "--stage", "etinfer", "--et", kind, "--out", a.out,
                            "--prompts", a.prompts, "--gpu", a.gpu, "--res", SG.S["res"]], g=a.gpu)
    SG.etA = lambda: et_sub("A"); SG.etAbox = lambda: et_sub("Abox")
    if a.variant == "relab":   # [R998 relab] Ours 조건 track·box = 새 aim 기준 oc 파일 (sotagap ours 와 같은 명령, 파일 이름만)
        def ours():
            g = a.gpu
            sets = [f"dl3dv_root={SG.COR()}", f"meta_csv={SG.COR()}/meta_dynpose.csv", f"train_seg_list={SG.SEG()}", f"test_seg_list={SG.SEG()}", f"prompts_file={SG.S['prompts']}",
                    "prompts_file_mix=null", "text_emb_cache_path=null", "text_emb_cache_mix_path=null", "depth_vid_dense_dir=null",
                    "target_track_file=target_track_oc_relab.npz", "subject_box_file=subject_box_oc_relab.npz"]
            SG.sh("ours", [SG.PL, "scripts/eval_testset.py", "--run", SG.RUN, "--ckpt", "last.pth", "--sample-seed", "42", "--gpu", g, "--out", SG.REF(), "--skip-clatr",
                           *sum([["--set", x] for x in sets], [])], cwd=LC, env={"PYTHONPATH": f"{LC}:{LC}/main", "EVAL_T5_DEVICE": "cpu", "OMP_NUM_THREADS": "16",
                                                                               "CUDA_VISIBLE_DEVICES": ",".join("01234567")})
        SG.ours = ours
    if a.variant in ("subold", "subnew"):   # 바뀐 세그만: 기존 채점 산출물을 symlink 로 묶은 arm (표 저장 뒤 링크만 지움)
        def link_sub():
            src = f"{LC}/eval_my/{tagn0}{'' if a.variant == 'subold' else '_relab'}/ours_s42"; dst = f"{SG.S['E']}/ours_s42"
            ch = [l.strip().replace("/", "_") for l in open(P("work", "relab_changed.txt")) if l.strip()]; names = [f"dynpose_{c}" for c in ch]
            os.makedirs(f"{dst}/test", exist_ok=True)
            for n in names:
                for sfx in ("_transforms_pred.json", "_transforms_ref.json", "_caption.json"):
                    if os.path.isfile(f"{src}/test/{n}{sfx}"):
                        _ln(f"{src}/test/{n}{sfx}", f"{dst}/test/{n}{sfx}")
            open(f"{dst}/test_valid.txt", "w").write("\n".join(names) + "\n"); log(f"[sota] link_sub {a.variant} {len(names)}")
        SG.link_sub = link_sub
    orig_ctag = SG.ctag
    SG.ctag = lambda name: orig_ctag(RX_PRE + name[2:]) if name.startswith("rc_") else orig_ctag(name)

    def tagclatr():
        SG.sh("tagclatr", [SG.PL, "tagclatr.py", "--arms", ",".join(f"{RX_PRE}_{d}={SG.S['E']}/{d}" for _, d in SG.arms()), "--texts", "tag", "--gpu", a.gpu,
                           "--tag_dir", SG.tag_td()], cwd=f"{R}/tmp/r931")
    SG.tagclatr = tagclatr
    SG.ORDER = ORDER_X600 if a.variant in ("", "relab") else ["Ours (T+S+G)"]
    orig_table = SG.table

    def table():
        if a.dash_rows:   # [R998] 사용자 11-12: 새 판으로 바꿀 행 (예 E.T. CineSync A+OBB) 은 값 대신 '-' (산출물은 남김)
            orig_rows = SG.rows_new

            def rows_dash():
                out = orig_rows()
                for lab in a.dash_rows.split(","):
                    if lab in out:
                        out[lab] = [lab] + ["-"] * (len(out[lab]) - 1)
                return out
            SG.rows_new = rows_dash
        orig_table()
        f = f"{SG.S['res']}/config.json"; c = json.load(open(f))
        c.update(set=f"ReCamMaster unseen x600 (R998, {a.out}: n100 300 + 새 300, 캡션 preset 균형, first 49 frames)" + (f" · variant {a.variant}" if a.variant else ""),
                 text=f"{a.prompts} (r982 식 VLM 문장, Qwen3-VL-30B; 모든 학습 arm 공통, REF caption = CLaTr/F1 text)",
                 clatr_tag=f"camera_generation/pipelines/r931/tagclatr.py --tag_dir {SG.tag_td()} (arm 접두사 {RX_PRE}_)", rows=ORDER_X600)
        json.dump(c, open(f, "w"), indent=1, ensure_ascii=False)
    SG.table = table
    os.makedirs(f"{SG.S['O']}/logs", exist_ok=True); os.makedirs(f"{SG.S['O']}/score", exist_ok=True)
    return SG


def stage_inview_add():
    """[R998 fix] 이미 끝난 inview 에 arm 몇 개만 더하기 (전체 재실행 약 1.4 h 대신): --arms_add 의 arm 만 score/inview_<arm> 에 돌리고
    summary 를 score/inview/summary.json 에 합친다 (원래 summary 는 summary_before_add.json 으로 남김)."""
    SG = _sg(); SC = f"{SG.S['O']}/score"; summ_f = f"{SC}/inview/summary.json"; js = json.load(open(summ_f))
    if not os.path.isfile(f"{SC}/inview/summary_before_add.json"):
        shutil.copy(summ_f, f"{SC}/inview/summary_before_add.json")
    for d in a.arms_add.split(","):
        out = f"{SC}/inview_{d}"
        SG.sh(f"inview_{d}", [SG.PV, "-u", "eval/subject_inview.py", "--arm", f"{SG.lb(d)}={SG.S['E']}/{d}", "--ref_eval_dir", SG.REF(), "--entries", SG.oc_entries(),
                              "--out", out, "--gpu", a.gpu, "--workers", "1", "--threads", "4", "--graph_root", SG.GRAPH(), "--eval_data", SG.EVR(), "--corpus", SG.COR(),
                              "--prompts_name", SG.S["prompts"], "--cloud_source", "memory"], g=a.gpu)
        js["summary"].update(json.load(open(f"{out}/summary.json"))["summary"])
    json.dump(js, open(summ_f, "w"), indent=1, ensure_ascii=False)


def stage_plan_add():
    """[R1030 x1050] 확장분 폴더 (--out, plan --pools P2 --exclude_select 로 만든 새 장면 후보 전부, relab 뒤) 에서 --add_n 개를 고른다.
    라벨 = <da3>/prompts_v2_relab.json preset (x600 relab 과 같은 규칙). 기존 x600 (--base_out, 그 corpus 목록 600 의 prompts_v2_relab preset) 분포에 더해
    '희귀 label 먼저' (cinescene plan_add · plan_fill 과 같은 순서), 장면당 label 하나, label 안 이동량 가운데 (stats 없음 → 후보 순서 가운데).
    쓰는 것: corpus/seg_list_dynpose_test.txt (고른 것, 원래 목록은 *_cand.txt 로 보존) · work/add_pick.txt · plan_add_summary.json."""
    base = collections.Counter()
    for bo in a.base_out.split(","):   # [R1031 x2100] 쉼표로 여러 기존 세트 (x600 + x1050 확장분) — 하나면 예전 그대로
        for l in open(f"{bo}/corpus/seg_list_dynpose_test.txt"):
            if l.strip():
                _, v, k = l.strip().split("/"); base[json.load(open(f"{bo}/corpus/dynpose/{v}/da3/prompts_v2_relab.json"))[k]["preset"]] += 1
    outs = a.joint_out.split(",") if a.joint_out else [a.out]   # [R1031 x2100] 후보 폴더 여러 개를 한꺼번에 '희귀 label 먼저' 로 고르고 폴더별로 나눠 쓴다
    by = collections.defaultdict(lambda: collections.defaultdict(list)); home = {}
    for od in outs:
        f0 = f"{od}/corpus/seg_list_dynpose_test.txt"; fc = f"{od}/corpus/seg_list_dynpose_test_cand.txt"
        if not os.path.isfile(fc):
            shutil.copy2(f0, fc)
        for l in open(fc):
            if l.strip():
                _, v, k = l.strip().split("/"); e = json.load(open(f"{od}/corpus/dynpose/{v}/da3/prompts_v2_relab.json"))[k]; home[v] = od
                if e["preset"] not in ("static", "static_hold"):
                    by[v][e["preset"]].append(l.strip())
    by = {v: {lb: L[len(L) // 2] for lb, L in d.items()} for v, d in by.items()}
    avail = collections.Counter(lb for v in by for lb in by[v]); cnt = collections.Counter(base); pick = []
    while len(pick) < a.add_n:
        c = [(cnt[lb], avail[lb], v, lb) for v in by for lb in by[v]]
        if not c:
            break
        _, _, v, lb = min(c); pick.append(by[v].pop(lb)); cnt[lb] += 1
    pick = sorted(pick)
    for od in outs:
        pk = [p for p in pick if home[p.split("/")[1]] == od]; os.makedirs(f"{od}/work", exist_ok=True)
        open(f"{od}/corpus/seg_list_dynpose_test.txt", "w").write("\n".join(pk) + "\n"); open(f"{od}/work/add_pick.txt", "w").write("\n".join(pk) + "\n")
        summ = dict(add=len(pk), add_all=len(pick), joint=outs, cand=sum(1 for l in open(f"{od}/corpus/seg_list_dynpose_test_cand.txt") if l.strip()), scenes=len({p.split("/")[1] for p in pk}),
                    base=dict(base.most_common()), combined=dict(cnt.most_common()))
        json.dump(summ, open(f"{od}/plan_add_summary.json", "w"), indent=1, ensure_ascii=False)
        log(f"plan_add {od}: {len(pk)} 세그 · 장면 {summ['scenes']}")
    log(f"plan_add 합계 {len(pick)} · 합계 분포 " + json.dumps(dict(cnt.most_common()), ensure_ascii=False))


def stage_relab_table():
    """[R998 relab] 예전 라벨 Ours vs 새 라벨 Ours (600 전부 · 바뀐 세그만) 한 표 → results/<date>_recam_x600_relab_compare/compare.csv. 표 저장 뒤 sub* arm 의 symlink 만 지운다."""
    import csv
    tagn0 = os.path.basename(a.out.rstrip("/")); out = a.res or f"{R}/results/{time.strftime('%Y%m%d')}_recam_x600_relab_compare"; os.makedirs(out, exist_ok=True)
    src = [("예전 라벨 · 600", f"{R}/results/20261112_recam_{tagn0}"), ("새 라벨 · 600", f"{R}/results/20261113_recam_{tagn0}_relab"),
           ("예전 라벨 · 바뀐 세그", f"{R}/results/20261113_recam_{tagn0}_subold"), ("새 라벨 · 바뀐 세그", f"{R}/results/20261113_recam_{tagn0}_subnew")]
    rows = []; H = None
    for lab, d in src:
        L = list(csv.reader(open(f"{d}/recam_sota_compare_pct.csv"))); H = L[0]; r = [x for x in L[1:] if x[0] == "Ours (T+S+G)"][0]
        n = json.load(open(f"{d}/recam_sota_compare_pct_n.json")).get("Ours (T+S+G)#n", {})
        rows.append([lab] + r[1:] + [n.get("n"), n.get("sif_n"), n.get("coll_n"), n.get("inview_n")])
    with open(f"{out}/compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["Ours (T+S+G)"] + H[1:] + ["n", "sif_n", "coll_n", "inview_n"]); w.writerows(rows)
    shutil.copy(P("work", "relab.tsv"), f"{out}/relab.tsv")
    json.dump(dict(rule="camera_generation/pipelines/r998/run.py pivot_axes_relab (truck·pedestal + |yaw|≥5° 반대부호 → orbit, dolly centered = graph track 90%)", corpus=a.out,
                   prompts_old="prompts_vlm.json", prompts_new="prompts_vlm_relab.json (바뀐 78 세그만 VLM 재생성, 나머지 그대로)",
                   cond_new="target_track_oc_relab.npz · subject_box_oc_relab.npz (aim look_at 만 valid)", sources=dict(src)), open(f"{out}/config.json", "w"), indent=1, ensure_ascii=False)
    nl = 0
    for v in ("subold", "subnew"):
        for f in glob.glob(f"{LC}/eval_my/{tagn0}_{v}/ours_s42/test/*"):
            if os.path.islink(f):
                os.unlink(f); nl += 1
    log(f"relab_table → {out}/compare.csv · symlink {nl} 개 삭제"); [print(",".join(map(str, r))) for r in [H] + rows]


def stage_boxsif_relab():
    """[R998 relab fix] sotagap score 의 box_sif 는 target_track_oc / subject_box_oc (예전 aim) 고정이라 새 라벨 변형의 SiF rate·fraction 이
    예전 look_at 세그로만 계산됐다 → _oc_relab 파일로 다시 (score/boxsif 교체) 후 table."""
    SG = _sg(); SC = f"{SG.S['O']}/score"
    if a.variant == "subnew":
        SG.link_sub()
    if os.path.isdir(f"{SC}/boxsif"):
        shutil.rmtree(f"{SC}/boxsif")
    SG.sh("boxsif", [SG.PV, "-u", "eval/box_sif.py", "--arms_file", f"{SC}/arms.txt", "--entries", SG.oc_entries(), "--ref_eval_dir", SG.REF(), "--corpus", SG.COR(),
                     "--prompts_name", SG.S["prompts"], "--track_file", "target_track_oc_relab.npz", "--box_file", "subject_box_oc_relab.npz",
                     "--out", f"{SC}/boxsif", "--workers", "8", "--no_gt"])
    SG.table()


def stage_merge_relab():
    """[R998 relab 채택, 사용자 11-13] x600 기준 표 (results/20261112_recam_<x600>/recam_sota_compare_pct.csv) 의 --merge_rows 행을 새 라벨 판
    (results/20261113_recam_<x600>_relab) 값으로 바꾼다. 처음 한 번 예전 표를 *_oldlabel.csv/_n.json 으로 보존. release 행 (tag 문장 = GT 궤적 기반) 은 그대로."""
    import csv
    tagn0 = os.path.basename(a.out.rstrip("/")); base = f"{R}/results/20261112_recam_{tagn0}"; rl = f"{R}/results/20261113_recam_{tagn0}_relab"
    f = f"{base}/recam_sota_compare_pct.csv"; fn = f.replace(".csv", "_n.json")
    for x in (f, fn):
        o = x.replace("recam_sota_compare_pct", "recam_sota_compare_pct_oldlabel")
        if not os.path.isfile(o):
            shutil.copy(x, o)
    old = list(csv.reader(open(f.replace("recam_sota_compare_pct", "recam_sota_compare_pct_oldlabel")))); new = {r[0]: r for r in list(csv.reader(open(f"{rl}/recam_sota_compare_pct.csv")))[1:]}
    nold = json.load(open(fn.replace("recam_sota_compare_pct", "recam_sota_compare_pct_oldlabel"))); nnew = json.load(open(f"{rl}/recam_sota_compare_pct_n.json"))
    rows = [old[0]]; nj = {}; src = {}
    for r in old[1:]:
        take = r[0] in a.merge_rows.split(",") and r[0] in new and any(v != "-" for v in new[r[0]][1:])
        rows.append(new[r[0]] if take else r); src[r[0]] = "relab (새 라벨)" if take else "oldlabel 표 그대로"
        nj[r[0] + "#n"] = (nnew if take else nold).get(r[0] + "#n")
    csv.writer(open(f, "w", newline="", encoding="utf-8")).writerows(rows); json.dump(nj, open(fn, "w"), indent=1, ensure_ascii=False)
    c = json.load(open(f"{base}/config.json")); c.update(labels="새 라벨 채택 (R998 relab, 11-13): prompts_vlm_relab.json · *_oc_relab.npz", row_source=src)
    json.dump(c, open(f"{base}/config.json", "w"), indent=1, ensure_ascii=False)
    log(f"merge_relab → {f} " + json.dumps(src, ensure_ascii=False)); [print(",".join(r)) for r in rows]


def stage_etinfer():
    """E.T. CineSync A / A+OBB 추론 (sotagap _et_infer 그대로, S 만 이 코퍼스) — GenDoP env 로 실행."""
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    SG = _sg(); SG.a.et = a.et; SG._et_infer()


def stage_sota():
    """camera_generation/pipelines/sotagap/run.py (rc 세트) 단계를 이 코퍼스로. 단계 = --sota_stages. tag 단계는 --api 의 LLM 서버가 떠 있어야 한다."""
    SG = _sg()
    if not os.path.isdir(P("work", "gendop", "rgbd")):   # = tmp/r653 gendop(): GenDoP 입력 (rgbd · text_motion) — sotagap rc 는 n100/work/gendop 를 미리 갖고 있었다
        sh("gendop_inputs", ["/data1/cympyc1785/miniconda3/envs/GenDoP/bin/python", "eval/dynpose_gendop_inputs.py", "--split", P("corpus", "seg_list_dynpose_test.txt"),
                             "--corpus", P("corpus"), "--eval_data", P("eval", "eval_data"), "--out", P("work", "gendop")])
    for st in a.sota_stages.split(","):
        log(f"[sota] ===== {st}"); getattr(SG, st)()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="1")
    ap.add_argument("--out", default="/data1/cympyc1785/data/r998_rc_first49_x600"); ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--relab_arc", action="store_true", default=True); ap.add_argument("--no_relab_arc", dest="relab_arc", action="store_false")
    ap.add_argument("--merge_rows", default="Ours (T+S+G)")
    ap.add_argument("--cap_src", default="prompts_v2.json"); ap.add_argument("--cap_only", default=""); ap.add_argument("--cap_base", default="")
    ap.add_argument("--variant", default="", choices=["", "relab", "subold", "subnew"])   # sota 평가 변형: relab = 새 라벨 600 · subold/subnew = 바뀐 세그만 (예전/새 Ours)
    ap.add_argument("--arms_add", default="etAbox"); ap.add_argument("--dash_rows", default="")
    ap.add_argument("--et", default="A"); ap.add_argument("--res", default="")
    ap.add_argument("--Tpt", type=int, default=30); ap.add_argument("--target_total", type=int, default=0)
    ap.add_argument("--balance", choices=["v5", "caption"], default="v5")   # [R998] 기본 = R971 v5 라벨 균형, caption = 캡션 preset 균형
    ap.add_argument("--subj", choices=["r982", "desc", "none"], default="r982")      # 지칭구: r982 (VLM 이 source 8 장 보고, CamxTime 과 같음) · desc (R665 instance_desc)
    ap.add_argument("--prompts", default="prompts_vlm.json")                 # molmo2·sota 가 읽는 문장 파일
    ap.add_argument("--vlm_model", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    ap.add_argument("--T", type=int, default=30); ap.add_argument("--Ts", type=int, default=15); ap.add_argument("--cap", type=int, default=3); ap.add_argument("--nnew", type=int, default=100)
    ap.add_argument("--exclude_select", default=""); ap.add_argument("--pools", default="P0,P1,P2")
    ap.add_argument("--base_out", default="/data1/cympyc1785/data/r998_rc_first49_x600"); ap.add_argument("--add_n", type=int, default=450); ap.add_argument("--joint_out", default="")   # [R1030] plan_add   # [R1030] rc 확장: 쓴 장면 빼고 P2 만 (기본값이면 예전 그대로)
    ap.add_argument("--pantilt", action="store_true", default=True); ap.add_argument("--no_pantilt", dest="pantilt", action="store_false")
    ap.add_argument("--pivot_guard", action="store_true", default=True); ap.add_argument("--no_pivot_guard", dest="pivot_guard", action="store_false")
    ap.add_argument("--gt_video", action="store_true"); ap.add_argument("--api", default="http://127.0.0.1:22011/v1"); ap.add_argument("--llm_port", default="22111")
    ap.add_argument("--sota_stages", default="prep,ours,ref,etA,etAbox,clip,gdcs,gdv,tag,etrel,gdrel,score,tagclatr,table,inview,table")
    a = ap.parse_args()
    assert a.out not in OLD.values(), "기존 코퍼스에 쓰지 않는다"
    for st in a.stage.split(","):
        log(f"===== {st}"); globals()[f"stage_{st}"]()
    log(f"=== R998 {a.stage} DONE ===")
