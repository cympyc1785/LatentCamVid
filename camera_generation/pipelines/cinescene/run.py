"""(CineScene) 이 코드가 답하는 질문: CineScene (Scene-Decoupled, UE5 · 장면당 7 대) 를 ReCam x600 (R998) 과 같은 규약의 unseen SOTA 세트로 어떻게 만드나.
사용자 11-12 "일단 돌릴 거 없으면 recammaster 랑 cinescene 돌리자".
camera_generation/pipelines/r998/run.py 를 그대로 import 하고 데이터셋 의존 부분만 바꾼다 (원본 파일은 안 고침):
  M (R651 run.py) 를 R651_DS=sd · R651_VAR=first49 로 다시 읽어 cams · vid_path · cam_dir · clip 이 SceneDecoupled 를 보게 한다.
  기존 300 (n100) 이 없으므로 모든 장면이 pool P2 (prep 전부), n_old=0.
새 단계: stats (300 장면 전수 — frame0 공유·움직임·카메라 기울기·pan/tilt 회전축·근사 캡션 preset) · plan (캡션 preset 균형, R998 --balance caption 과 같은 식)
나머지 (clip · gt · prep · link · desc · corpus · recap · subject · vlmcap · check · dense · molmo2 · sota · etinfer) 는 r998 함수 그대로.
사용: python run.py --stage stats   /   python run.py --stage plan,clip,gt,prep --gpu 2 [--pilot 3]"""
import argparse, collections, glob, json, os, subprocess, sys, time, importlib.util
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; T = f"{R}/tmp/r998"; O = f"{R}/tmp/cinescene"; SD = "/data1/cympyc1785/data/SceneDecoupled"
DS = f"{R}/camera_generation/dataset"


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    src = open(path).read().split('\nif __name__ == "__main__":')[0]
    exec(compile(src, path, "exec"), m.__dict__); return m


sys.path.insert(0, T)
RX = _load("r998run", f"{T}/run.py")                 # R998 드라이버 (이 import 가 R651_DS=recam 으로 env 를 쓴다)
os.environ["R651_DS"] = "sd"; os.environ["R651_VAR"] = "first49"
MSD = _load("r651sd", f"{T}/r651src/r651/run.py")   # SceneDecoupled 판 R651 (IDX = arange(49))
RX.M = MSD
RX.RX_PRE = "cs6"                                   # tagclatr 출력 접두사 — ReCam (rx6) 캐시와 안 겹치게
SG_SET = "CineScene (Scene-Decoupled) unseen"
a = None


def vids():
    return sorted(os.path.basename(d) for d in glob.glob(f"{SD}/video/whuman/*") if len(glob.glob(f"{d}/*.mp4")) == 7)


def _lab_tools():
    MSD.V2 = json.load(open(f"{DS}/configs/caption_presets_v2.json"))["presets"]
    return RX.ST._load("r661", f"{T}/r661src/r661/run.py")


def scene_rows(sid, M661, cS):
    """장면 하나: 카메라별 (이동 m · 회전° · frame0 그룹 · 근사 캡션 preset · 월드 회전축). 근사 = R998 CapLabel P2 분기 (pivot 정지 가정, S = cS·L)."""
    names, C = MSD.cams(MSD.cam_dir({"scene_id": sid})); nf = len(next(iter(C.values()))); C = {n: C[n][:49] for n in names}
    mo = {n: MSD.motion(C[n]) for n in names}
    srcs = [n for n in names if mo[n][0] > 0.3]; src = min(srcs, key=lambda n: mo[n][1]) if srcs else None   # R651 select 규칙
    shared = [n for n in names if src and np.allclose(C[n][0], C[src][0], atol=1e-3)]
    out = dict(sid=sid, scene=MSD.short(sid), nf=nf, src=src, n_shared=len(shared), cams=[])
    fx = 24.0 / 23.76 * 640; K = np.array([[fx, 0, 320], [0, fx, 180], [0, 0, 1.0]])
    pv = RX.ST.pivot(list(C.values())); up = np.array([0, 0, 1.0])
    for n in names:
        c = C[n]; R0 = c[0, :3, :3]
        f0 = R0[:, 2]; pitch0 = float(np.degrees(np.arcsin(np.clip(f0 @ up, -1, 1)))); roll0 = float(np.degrees(np.arcsin(np.clip(R0[:, 0] @ up, -1, 1))))
        Rw = c[-1, :3, :3] @ R0.T; ang = float(np.degrees(np.arccos(np.clip((np.trace(Rw) - 1) / 2, -1, 1))))
        w = np.array([Rw[2, 1] - Rw[1, 2], Rw[0, 2] - Rw[2, 0], Rw[1, 0] - Rw[0, 1]]); axis_up = float(np.degrees(np.arccos(min(1.0, abs(w @ up) / (np.linalg.norm(w) + 1e-12))))) if ang > 1 else None
        row = dict(cam=n, move=round(mo[n][0], 3), rot=round(mo[n][1], 2), shared=n in shared, pitch0=round(pitch0, 1), roll0=round(roll0, 2),
                   rot_axis_vs_up=None if axis_up is None else round(axis_up, 1))
        if src and n in shared and n != src:
            inv0 = np.linalg.inv(C[src][0]); q = (inv0 @ np.r_[pv, 1])[:3]; cc = inv0[None] @ c
            e = dict(c2w=cc, K=K, track=np.repeat(q[None], 49, 0), S=cS * float(np.linalg.norm(q)))
            ax = RX.pivot_axes_guard(e, M661); row["label"] = MSD.v2_preset(ax)
            # 카메라-0 좌표 yaw/pitch (pivot_axes 가 pan/tilt 판정에 쓰는 값)
            Rr = cc[0, :3, :3].T @ cc[-1, :3, :3]; g = Rr[:, 2]; row["yaw_c0"] = round(float(np.degrees(np.arctan2(g[0], g[2]))), 1); row["pitch_c0"] = round(float(np.degrees(np.arcsin(-g[1]))), 1)
        out["cams"].append(row)
    return out


def stage_stats():
    M661 = _lab_tools(); cS = json.load(open(f"{T}/approx.json"))["cS"]
    rows = [scene_rows(s, M661, cS) for s in vids()]
    os.makedirs(f"{O}/work", exist_ok=True); json.dump(dict(cS=cS, scenes=rows), open(f"{O}/work/stats.json", "w"))
    lab = collections.Counter(c["label"] for r in rows for c in r["cams"] if "label" in c)
    RX.log(f"stats 장면 {len(rows)} · src 있음 {sum(1 for r in rows if r['src'])} · frame0 공유 수 {dict(collections.Counter(r['n_shared'] for r in rows))} · 프레임 수 {dict(collections.Counter(r['nf'] for r in rows))}")
    RX.log("stats 근사 캡션 preset (src 제외 공유 카메라) " + json.dumps(dict(lab.most_common()), ensure_ascii=False))


def stage_plan():
    """R998 stage_plan (--balance caption) 의 P2 경로와 같은 식: (scene, label) 당 이동량 가운데 카메라 하나 · static/static_hold 제외 ·
    label 당 상한 T (static_look_at Ts, pan/tilt Tpt) · 장면당 cap · 희귀 label 먼저 탐욕 · 합계 target_total 에서 멈춤."""
    st = json.load(open(f"{O}/work/stats.json"))["scenes"]
    if a.exclude_select:   # [R1030 x1000 B] 이미 쓴 장면 (예 x600 select.json) 은 빼고 안 쓴 장면만 계획 — 비우면 예전 그대로
        used = {o["scene_id"] for x in a.exclude_select.split(",") if x for o in json.load(open(x))}; st = [r for r in st if r["sid"] not in used]   # [R1031] 쉼표로 여러 select
        RX.log(f"plan: exclude_select {len(used)} 장면 제외 → 후보 {len(st)}")
    cand = collections.defaultdict(list); by = collections.defaultdict(dict); src = {}
    for r in st:
        if not r["src"]:
            continue
        g = collections.defaultdict(list)
        for c in r["cams"]:
            if c.get("label") and c["label"] not in ("static", "static_hold"):
                g[c["label"]].append(c)
        for lb, L in g.items():
            L = sorted(L, key=lambda c: c["move"]); cam = L[len(L) // 2]["cam"]; cand[lb].append(r["sid"]); by[r["sid"]][lb] = cam
        src[r["sid"]] = r["src"]
    avail = {p: len(v) for p, v in cand.items()}
    lim = lambda p: a.Ts if p == "static_look_at" else a.Tpt if p.startswith(("pan_", "tilt_")) else a.T
    need = collections.Counter({p: lim(p) for p in cand}); pick = collections.defaultdict(list)

    def wanted(sid):
        return sorted([p for p in by[sid] if need[p] > 0], key=lambda p: avail[p])[: a.cap]

    left = sorted(by)
    while left and (not a.target_total or sum(len(v) for v in pick.values()) < a.target_total):
        best = max(left, key=lambda s: (sum(1 / avail[p] for p in wanted(s)), s))
        if not wanted(best):
            break
        left.remove(best)
        for p in wanted(best):
            pick[best].append((p, by[best][p])); need[p] -= 1
    out = [dict(scene_id=sid, scene=MSD.short(sid), pool="P2", src=src[sid], tgts=[c for _, c in L], sel_label=[p for p, _ in L], n_old=0) for sid, L in sorted(pick.items())]
    if a.pilot:   # 서로 다른 label 이 많은 장면 먼저 (pan/tilt 포함 장면 우선)
        out = sorted(out, key=lambda o: (not any(str(l).startswith(("pan", "tilt")) for l in o["sel_label"]), -len(set(o["sel_label"])), o["scene"]))[: a.pilot]
    os.makedirs(a.out, exist_ok=True); json.dump(out, open(RX.P("select.json"), "w"), indent=1)
    comb = collections.Counter(l for o in out for l in o["sel_label"])
    summ = dict(new=sum(comb.values()), scenes=len(out), combined=dict(comb.most_common()), avail=dict(sorted(avail.items(), key=lambda x: -x[1])),
                args=dict(T=a.T, Ts=a.Ts, Tpt=a.Tpt, cap=a.cap, target_total=a.target_total, pilot=a.pilot))
    json.dump(summ, open(RX.P("plan_summary.json"), "w"), indent=1)
    RX.log(f"plan 세그 {summ['new']} 장면 {len(out)} · 분포 " + json.dumps(summ["combined"], ensure_ascii=False))


def stage_serve():
    """= R998 stage_serve, screen 이름만 cs1vlm (ReCam rc998vlm 과 안 겹치게)."""
    port = a.api.rsplit(":", 1)[1].split("/")[0]
    cmd = (f"export PATH=/data1/cympyc1785/miniconda3/envs/vllm/bin:$PATH; cd /data1/cympyc1785/pipeline/DynamicVerse/dynamicgen && CUDA_VISIBLE_DEVICES={a.gpu} "
           f"/data1/cympyc1785/miniconda3/envs/vllm/bin/python -m vllm.entrypoints.openai.api_server --model /data1/cympyc1785/pipeline/DynamicVerse/preprocess/pretrained/Qwen3-VL-30B-A3B-Instruct "
           f"--served-model-name Qwen/Qwen3-VL-30B-A3B-Instruct --port {port} --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.85 > {RX.P('work', 'logs', 'vllm.log')} 2>&1")
    os.makedirs(RX.P("work", "logs"), exist_ok=True); subprocess.call(["screen", "-dmS", "cs1vlm", "bash", "-c", cmd])
    while subprocess.call(["curl", "-s", "-m", "3", f"{a.api}/models"], stdout=subprocess.DEVNULL):
        time.sleep(15)
    RX.log("serve up")


def stage_sota():
    """R998 stage_sota 그대로 + table config 의 세트 설명만 CineScene 으로.
    [11-12 사용자] CineSync 재학습판 (E.T. A+OBB · GenDoP 영상) 은 새 ckpt 뒤에 → 기본 --sota_stages = Ours · E.T. release · GenDoP release (tag 문장) · Static · GT.
    sotagap arms() 가 결과 폴더가 있는 행만 싣으므로 표에도 그 행만. GenDoP 입력 (work/gendop) 은 gd* 단계가 있을 때만 만든다."""
    _install_sg()
    if not any(s.startswith("gd") for s in a.sota_stages.split(",")):   # GenDoP 단계가 없으면 GenDoP 입력 준비 (work/gendop) 를 건너뛴다
        SG = RX._sg()
        for st in a.sota_stages.split(","):
            RX.log(f"[sota] ===== {st}"); getattr(SG, st)()
        return
    RX.stage_sota()


def _install_sg():
    """RX._sg 를 CineScene 판으로 감싼다 (table config 세트 설명 · --label_src 면 Ours = oc_relab). 한 번만."""
    if getattr(RX, "_cs_sg", False):
        return
    orig = RX._sg

    def _sg():
        SG = orig(); t0 = SG.table

        def table():
            t0(); f = f"{SG.S['res']}/config.json"; c = json.load(open(f))
            c["set"] = f"{SG_SET} ({a.out}, 캡션 preset 균형, first 49 frames)"; json.dump(c, open(f, "w"), indent=1, ensure_ascii=False)
        SG.table = table
        if a.label_src != "none":
            _ours_relab(SG)
        return SG
    RX._sg = _sg; RX._cs_sg = True


def stage_inviewq():
    """[11-13 사용자 "SiF visible 은 오래 걸리니 돌릴 수 있을 때 최대한 먼저"] arm 별 eval 폴더가 생기면 subject_inview 를 entries --inv_chunks 조각으로
    tmp/gpuq/queue.jsonl 에 job 으로 넣는다 (= tmp/r1002 inviewq 와 같은 방식). 출력 <O>/score/inviewq/<arm>/c<i>, job id 목록 = <O>/score/inviewq/jobs.txt.
    병합은 stage inview_merge (표 직전). sotagap inview() 와 같은 인자 (memory cloud, ref = ours_s42)."""
    _install_sg(); SG = RX._sg(); SC = f"{SG.S['O']}/score"; W0 = f"{SC}/inviewq"; os.makedirs(W0, exist_ok=True)
    ents = open(SG.oc_entries()).read().split(); n = a.inv_chunks; Q = f"{R}/tmp/gpuq/queue.jsonl"; pre = a.job_pre or os.path.basename(a.out.rstrip("/"))   # [cs600] --job_pre
    for d in a.inv_arms.split(","):
        D = f"{SG.S['E']}/{d}"
        if not (os.path.isfile(f"{D}/test_valid.txt") or glob.glob(f"{D}/test/*_transforms_pred.json")):
            RX.log(f"inviewq {d} 폴더 없음 → 건너뜀"); continue
        W = f"{W0}/{d}"; os.makedirs(W, exist_ok=True)
        for i in range(n):
            ef = f"{W}/ents_{i}.txt"; open(ef, "w").write("\n".join(ents[i::n]) + "\n")
            cmd = " ".join([SG.PV, "-u", "eval/subject_inview.py", "--arm", f"{SG.lb(d)}={D}", "--ref_eval_dir", SG.REF(), "--entries", ef, "--out", f"{W}/c{i}",
                            "--gpu", "{GPU}", "--workers", "1", "--threads", "4", "--graph_root", SG.GRAPH(), "--eval_data", SG.EVR(), "--corpus", SG.COR(),
                            "--prompts_name", SG.S["prompts"], "--cloud_source", "memory"])
            jid = f"{pre}_inv_{d}_{i}"
            job = dict(id=jid, cmd=f"OMP_NUM_THREADS=4 {cmd}", mem_gb=a.inv_mem, gpus="0123", prio=a.inv_prio, train=False, cwd=DS, desc=f"CineScene{a.sota_tag} SiF visible {d} 조각 {i}/{n}")   # [cs600] mem·prio 인자 (기본 14·15 = 예전)
            open(Q, "a").write(json.dumps(job, ensure_ascii=False) + "\n"); open(f"{W0}/jobs.txt", "a").write(jid + "\n")
        RX.log(f"inviewq {d} {len(ents)} entries → {n} job")


def stage_inview_merge():
    """inviewq 조각 job 이 모두 끝나길 기다린 뒤 (tmp/gpuq/done/<id>, rc 0) <O>/score/inview/{rows.csv,summary.json} 으로 합친다
    (subject_inview.py 와 같은 summary 식: arm 별 n · inview_mean = 행 평균). sotagap table 이 이 summary 를 읽는다."""
    import csv
    _install_sg(); SG = RX._sg(); SC = f"{SG.S['O']}/score"; W0 = f"{SC}/inviewq"; done = f"{R}/tmp/gpuq/done"
    ids = sorted(set(open(f"{W0}/jobs.txt").read().split())); t0 = time.time()
    while not all(os.path.isfile(f"{done}/{j}") for j in ids):
        if time.time() - t0 > 36 * 3600:
            raise SystemExit("inview 조각 36 h 초과")
        time.sleep(120)
    bad = [j for j in ids if open(f"{done}/{j}").read().strip() != "0"]
    if bad:
        raise SystemExit(f"inview 조각 실패 {bad}")
    rows, skipped = [], []
    for f in sorted(glob.glob(f"{W0}/*/c*/rows.csv")):
        rows += list(csv.DictReader(open(f))); skipped += json.load(open(f.replace("rows.csv", "summary.json"))).get("skipped", [])
    os.makedirs(f"{SC}/inview", exist_ok=True)
    with open(f"{SC}/inview/rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "name", "arm", "inview_mean", "inview_min", "n_frames"]); w.writeheader(); w.writerows(rows)
    arms = sorted({r["arm"] for r in rows}); summ = {}
    for lab in arms:
        v = [float(r["inview_mean"]) for r in rows if r["arm"] == lab and r["inview_mean"] not in ("", "None")]
        summ[lab] = dict(n=len(v), inview_mean=float(np.mean(v)) if v else None)
    json.dump({"summary": summ, "skipped": skipped, "parts": ids}, open(f"{SC}/inview/summary.json", "w"), indent=1, ensure_ascii=False)
    RX.log("inview_merge " + json.dumps(summ, ensure_ascii=False))


def stage_prep():
    """--prep_retry 0 (기본) = RX.stage_prep 그대로. N > 0 = [11-13 cs_prep rc=1: recon OOM 18 장면이 재시도에도 안 생겨 sam3 가 sd5 video.mp4 없음으로 죽음]
    R997 stage_prep 과 같은 수정: recon 누락 영상만 --scene_list 로 N 번까지 재시도 (진전 없으면 중단), sam3·dynmask·geocalib·graph 에는 recon 된 영상만,
    끝까지 빠진 장면은 work/missing.tsv (scene·사유) 에 적고 work/failed.json 에 더해 이후 단계 (scenes()) 에서 뺀다."""
    if a.prep_retry <= 0:
        return RX.stage_prep()
    NF = 49; rr = RX.P("eval_new", "eval_data", "recon_and_seg")

    def recon_ok(u):   # = dynpose_ingest.recon_done (= tmp/r997 recon_ok)
        d = f"{rr}/{u}"
        return os.path.isfile(f"{d}/cameras.npz") and os.path.isfile(f"{d}/video.mp4") and all(
            os.path.isdir(f"{d}/{x}") and len([f for f in os.listdir(f"{d}/{x}") if not f.endswith(".json")]) == NF for x in ("depths", "dynamic_mask", "sky_mask"))
    p2 = [o["scene"] for o in RX.scenes(("P2",))]; os.makedirs(RX.P("work", "logs"), exist_ok=True)
    ing = ["fit/ingest/dynpose_ingest.py", "--src_root", RX.P("src"), "--out_root", RX.P("eval_new"), "--shards", "0000", "--work_dir", RX.P("work", "ingest")]
    for i in range(a.prep_retry + 1):
        todo = [u for u in p2 if not recon_ok(u)]
        if not todo:
            break
        lst = RX.P("work", f"recon_todo_r{i}.txt"); open(lst, "w").write("\n".join(todo) + "\n")
        RX.sh(f"recon_r{i}", [RX.PVV, ing[0], "--stage", "recon", *ing[1:], "--scene_list", lst], env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, ok_fail=True)
        if len([u for u in todo if not recon_ok(u)]) == len(todo):
            RX.log(f"recon 재시도 r{i} 진전 없음 → 중단"); break
    ok = [u for u in p2 if recon_ok(u)]; miss = {u: "recon" for u in p2 if u not in ok}
    RX.log(f"prep: recon ok {len(ok)} / {len(p2)} (빠짐 {len(miss)}: {' '.join(sorted(miss))})")
    if ok:
        lst = RX.P("work", "prep_ok.txt"); open(lst, "w").write("\n".join(ok) + "\n")
        open(RX.P("eval_new", "metadata.csv"), "w").write("video,dynamic\n" + "".join(f"{s},person\n" for s in ok))
        for st in ("sam3", "dynmask"):
            RX.sh(st, [RX.PVV, ing[0], "--stage", st, *ing[1:], "--scene_list", lst])
        RX.sh("geocalib", [RX.PGEO, "fit/ingest/geocalib_gravity.py", "--eval_data", RX.P("eval_new"), "--output_root", RX.P("graph"), "--videos", *ok])
        RX.stage_link()
    bad = RX.failed() | set(miss)
    def _graph(s_):
        rc = RX.sh(f"graph_{s_}", [RX.PVV, "fit/graph/build_scene_graph.py", "--video", s_, "--eval_data", RX.P("eval"), "--output_root", RX.P("graph"), "--scene_scale_mode",
                                   "points_first_cam", "--scene_scale_stride", "1", "--gravity_source", "geocalib", "--no_skip_done", "--no_overlay", "--no_topdown",
                                   "--obb_trim_quantile", "0.02", "--prefer_person_label"], ok_fail=True)   # = RX.stage_prep graph 인자
        return s_, rc
    todo_g = [s_ for s_ in ok + [o["scene"] for o in RX.scenes(("P1",))] if not os.path.isfile(RX.P("graph", s_, "scene_graph.json"))]
    from concurrent.futures import ThreadPoolExecutor   # [R1031] --graph_workers 장면 병렬 (기본 1 = 예전 그대로 순차)
    with ThreadPoolExecutor(max(1, a.graph_workers)) as ex:
        res_g = list(ex.map(_graph, todo_g))
    for s_, rc in res_g:
        g = RX.P("graph", s_, "scene_graph.json")
        if rc or not os.path.isfile(g) or not any(n["id"].startswith("dyn") for n in json.load(open(g))["nodes"]):
            bad.add(s_); miss[s_] = "graph"; RX.log(f"graph 실패/사람 노드 없음 → 제외 {s_}")
    json.dump(sorted(bad), open(RX.P("work", "failed.json"), "w"))
    open(RX.P("work", "missing.tsv"), "w").write("scene\treason\n" + "".join(f"{u}\t{r}\n" for u, r in sorted(miss.items())))
    RX.log(f"prep 끝: 빠진 장면 {len(miss)} (recon {sum(r == 'recon' for r in miss.values())} · graph {sum(r == 'graph' for r in miss.values())}) → work/missing.tsv")


def stage_relab():
    """[11-13 사용자 "truck→orbit, dolly→arc, 사람 기준 look_at"] RX.stage_relab (graph track 규칙, R998 pivot_axes_relab) 을 돌린 뒤
    --label_src relabel2 면 preset 을 select_relabel2.json (results/20261113_cinescene_preset_check, 사람 detector·pivot 근사 규칙) 의 sel_label 로 덮어쓴다.
    산출: <da3>/prompts_v2_relab.json (preset·aim, relab_graph = graph 규칙 값) · target_track_oc_relab.npz · subject_box_oc_relab.npz (aim look_at 만 valid)
    · work/relab_cs.tsv (graph 규칙 vs relabel2). 원 prompts_v2.json · select.json 은 그대로."""
    import csv
    RX.stage_relab()
    if a.label_src != "relabel2":
        return
    sys.path.insert(0, DS); from lbm.presets import PRESETS
    S2 = {o["scene"]: o for o in json.load(open(a.relabel_select))}; rows = []
    for o in RX.scenes():
        d = RX.P("corpus", "dynpose", o["scene"], "da3"); Q = json.load(open(f"{d}/prompts_v2_relab.json")); o2 = S2[o["scene"]]
        assert o2["tgts"] == o["tgts"], (o["scene"], "relabel select 와 카메라가 다르다")
        for k, q in Q.items():
            new = o2["sel_label"][int(k) - 1]; q["relab_graph"] = q["preset"]; q["preset"] = q["preset_raw"] = new
            q["aim"] = PRESETS[new][1] if new in PRESETS else "look_at"; q["relab_src"] = "select_relabel2"
            rows.append([o["scene"], k, q["relab_from"], q["relab_graph"], new, q["aim"]])
        json.dump(Q, open(f"{d}/prompts_v2_relab.json", "w"), indent=1, ensure_ascii=False)
        for src, dst, key in (("target_track.npz", "target_track_oc_relab.npz", "track_world"), ("subject_box.npz", "subject_box_oc_relab.npz", "axes_world")):
            z = np.load(f"{d}/{src}", allow_pickle=True); ks = [str(x) for x in z["keys"]]
            val = np.array([bool(z["valid"][i]) and Q[k]["aim"] == "look_at" for i, k in enumerate(ks)])
            np.savez(f"{d}/{dst}", **{key: z[key], "valid": val, "keys": z["keys"], "anchor_id": z["anchor_id"]})
    with open(RX.P("work", "relab_cs.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["scene", "key", "recap_graph", "relab_graph", "relabel2", "aim"]); w.writerows(rows)
    RX.log(f"relab(relabel2) {len(rows)} 세그 · graph 규칙과 다름 {sum(r[3] != r[4] for r in rows)} · 분포 "
           + json.dumps(dict(collections.Counter(r[4] for r in rows).most_common()), ensure_ascii=False))


def _ours_relab(SG):
    """--label_src 가 있으면 Ours 조건 track·box = 새 aim 기준 oc_relab 파일 (= r998 _sg variant relab 의 ours, 파일 이름만 다름)."""
    def ours():
        sets = [f"dl3dv_root={SG.COR()}", f"meta_csv={SG.COR()}/meta_dynpose.csv", f"train_seg_list={SG.SEG()}", f"test_seg_list={SG.SEG()}", f"prompts_file={SG.S['prompts']}",
                "prompts_file_mix=null", "text_emb_cache_path=null", "text_emb_cache_mix_path=null", "depth_vid_dense_dir=null",
                "target_track_file=target_track_oc_relab.npz", "subject_box_file=subject_box_oc_relab.npz"]
        SG.sh("ours", [SG.PL, "scripts/eval_testset.py", "--run", SG.RUN, "--ckpt", "last.pth", "--sample-seed", "42", "--gpu", a.gpu, "--out", SG.REF(), "--skip-clatr",
                       *sum([["--set", x] for x in sets], [])], cwd=RX.LC, env={"PYTHONPATH": f"{RX.LC}:{RX.LC}/main", "EVAL_T5_DEVICE": "cpu", "OMP_NUM_THREADS": "16",
                                                                             "CUDA_VISIBLE_DEVICES": ",".join("01234567")})
    SG.ours = ours



# ------------------------------------------------------------------ [cs600] 541 → 600 채우기 (사용자 11-13 "카메라가 좀 아쉽네 2번으로 해줘")
def _lab2(rows):
    """[cs600] 근사 라벨 (stats.json, pivot 근사) → relabel → relabel2 를 새 후보 카메라에 그대로 적용 (camera_generation/pipelines/cinescene/dolly_check.py relabel()·relabel2() 와 같은 문턱).
    truck_X: yaw_c0 (pivot_axes dbg) |≥5°| 이고 subject 쪽 → orbit_X. dolly_in(_look_at): 사람 detector (n_det≥10, 각 ≤10°·drift ≤3° → look_at, drift >5° 또는 max >14° → dolly_in, 사이 = 유지)
    → |daz|≥5° · |yaw|≥5° · yaw 부호 = -lat → push_in_arc_{lat 방향}. rows = dict(scene_id, src_cam, tgt_cam, approx, cell, tgt_video). 반환 {cell: (label, why)}"""
    from multiprocessing import Pool
    sys.path.insert(0, O); import dolly_check as DC   # 일반 import (Pool 이 work 를 pickle 해야 한다). 이 import 가 CUDA_VISIBLE_DEVICES="" 로 둔다 → plan_fill 은 단독 실행
    need = [r for r in rows if r["approx"] in ("truck_left", "truck_right", "dolly_in", "dolly_in_look_at")]
    G = DC.geom(need) if need else {}
    dd = [r for r in need if r["approx"] in ("dolly_in", "dolly_in_look_at")]
    with Pool(16) as pl:
        D = dict(pl.map(DC.work, dd)) if dd else {}
    out = {}
    for r in rows:
        l = n = r["approx"]; why = ""
        if l in ("truck_left", "truck_right"):
            y = G[r["cell"]]["yaw_c0"]; sg = 1 if l == "truck_right" else -1
            if abs(y) >= 5 and np.sign(y) == -sg:
                n = l.replace("truck", "orbit")
            why = f"yaw={y:+.1f}"
        elif l in ("dolly_in", "dolly_in_look_at"):
            d = D[r["cell"]]
            if d["n_det"] >= 10:
                a0, a1, am = d["p_ang0"], d["p_ang1"], d["p_angmax"]
                n = "dolly_in_look_at" if (am <= 10 and a1 - a0 <= 3) else "dolly_in" if (a1 - a0 > 5 or am > 14) else l
                why = f"person ang {a0}->{a1} max {am}"
            else:
                why = f"n_det={d['n_det']}"
            g = G[r["cell"]]; y, dz, lat = g["yaw_c0"], g["daz"], g["right_L"]
            if n in ("dolly_in", "dolly_in_look_at") and abs(dz) >= 5 and abs(y) >= 5 and np.sign(y) == -np.sign(lat):
                n = "push_in_arc_" + ("right" if lat > 0 else "left")
            why += f" daz={dz:+.1f} yaw={y:+.1f} lat={lat:+.3f}"
        out[r["cell"]] = (n, why)
    return out


def stage_plan_fill():
    """[cs600] 기존 select (541 세그) 를 고정하고, 남은 frame0 공유 카메라에서 장면당 최대 1 개 (합계 ≤ --fill_cap) 를 더해 정확히 --fill_n 개.
    라벨 = relabel2 규칙 (_lab2). 선택 = R998 --balance caption 과 같은 '희귀 label 먼저' (현재 합계가 가장 적은 label 부터, 동률이면 후보 장면 수가 적은 label → 다른 희귀 후보가 적은 장면 → 장면 이름),
    (scene, label) 당 하나 · 장면에 이미 있는 relabel2 label 제외 · static/static_hold 제외 · label 안에서 이동량 가운데 카메라.
    쓰는 것: select.json · select_relabel2.json (tgts·sel_label 뒤에 덧붙임, 첫 실행 때 *_541.json 으로 원본 보존) · work/fill_new.txt (dynpose/<s>/<k>) · plan_fill_summary.json · work/fill_cand.tsv"""
    import csv
    f0, f2 = RX.P("select.json"), a.relabel_select
    for f in (f0, f2):
        b = f.replace(".json", "_541.json")
        if not os.path.isfile(b):
            open(b, "w").write(open(f).read())
    sel = json.load(open(f0.replace(".json", "_541.json"))); s2 = {o["scene"]: o for o in json.load(open(f2.replace(".json", "_541.json")))}
    bad = RX.failed(); st = {r["sid"]: r for r in json.load(open(f"{O}/work/stats.json"))["scenes"]}
    ok = [o for o in sel if o["scene"] not in bad]
    existing = collections.Counter(l for o in ok for l in s2[o["scene"]]["sel_label"])
    rows = []
    for o in ok:
        if len(o["tgts"]) >= a.fill_cap:
            continue
        r = st[o["scene_id"]]; assert r["src"] == o["src"], (o["scene"], r["src"], o["src"])
        for c in r["cams"]:
            if c.get("label") and c["label"] not in ("static", "static_hold") and c["cam"] not in o["tgts"] and c["cam"] != o["src"]:
                rows.append(dict(scene=o["scene"], scene_id=o["scene_id"], src_cam=o["src"], tgt_cam=c["cam"], approx=c["label"], move=c["move"], cell=f"{o['scene']}#{c['cam']}",
                                 tgt_video=MSD.vid_path(o, c["cam"])))
    L2 = _lab2(rows)
    for r in rows:
        r["label"], r["why"] = L2[r["cell"]]
    by = collections.defaultdict(dict)
    for sc in sorted({r["scene"] for r in rows}):
        have = set(s2[sc]["sel_label"]); g = collections.defaultdict(list)
        for r in rows:
            if r["scene"] == sc and r["label"] not in have and r["label"] not in ("static", "static_hold"):
                g[r["label"]].append(r)
        for lb, L in g.items():
            L = sorted(L, key=lambda r: r["move"]); by[sc][lb] = L[len(L) // 2]
    avail = collections.Counter(lb for sc in by for lb in by[sc]); cnt = collections.Counter(existing); pick = {}
    while len(pick) < a.fill_n:
        c = [(cnt[lb], avail[lb], sum(1 / avail[x] for x in by[sc] if x != lb), sc, lb) for sc in by if sc not in pick for lb in by[sc]]   # 셋째 = 희귀 label 후보를 가진 장면은 아껴 둔다
        if not c:
            break
        _, _, _, sc, lb = min(c); pick[sc] = by[sc][lb]; cnt[lb] += 1
    assert len(pick) == a.fill_n, f"후보 장면 부족: {len(pick)} < {a.fill_n}"
    new = []
    for o in sel:
        r = pick.get(o["scene"])
        if r:
            o["tgts"] = o["tgts"] + [r["tgt_cam"]]; o["sel_label"] = o["sel_label"] + [r["approx"]]; o["n_fill"] = 1
            q = s2[o["scene"]]; q["tgts"] = q["tgts"] + [r["tgt_cam"]]; q["sel_label"] = q["sel_label"] + [r["label"]]; q["n_fill"] = 1
            for k_ in ("sel_label_old", "sel_label_r1"):
                if k_ in q:
                    q[k_] = q[k_] + [r["approx"]]
            new.append(f"dynpose/{o['scene']}/{len(o['tgts'])}")
    s2l = [s2[o["scene"]] for o in sel]
    json.dump(sel, open(f0, "w"), indent=1); json.dump(s2l, open(f2, "w"), indent=1)
    open(RX.P("work", "fill_new.txt"), "w").write("\n".join(new) + "\n")
    with open(RX.P("work", "fill_cand.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["scene", "tgt", "approx", "relabel2", "move", "picked", "why"])
        for r in rows:
            w.writerow([r["scene"], r["tgt_cam"], r["approx"], r["label"], r["move"], int(pick.get(r["scene"]) is r), r["why"]])
    nseg = collections.Counter(len(o["tgts"]) for o in sel if o["scene"] not in bad)
    summ = dict(new=len(new), total=sum(len(o["tgts"]) for o in sel if o["scene"] not in bad), new_dist=dict(collections.Counter(pick[s]["label"] for s in pick).most_common()),
                existing=dict(existing.most_common()), combined=dict(cnt.most_common()), seg_per_scene=dict(sorted(nseg.items())), cand_rows=len(rows), cand_scenes=len(by),
                args=dict(fill_cap=a.fill_cap, fill_n=a.fill_n))
    json.dump(summ, open(RX.P("plan_fill_summary.json"), "w"), indent=1, ensure_ascii=False)
    RX.log(f"plan_fill 새 {len(new)} → 합계 {summ['total']} · 장면당 {summ['seg_per_scene']} · 새 분포 " + json.dumps(summ["new_dist"], ensure_ascii=False))


def stage_plan_add():
    """[R1030 x1050] 확장분 폴더 (--out, plan --exclude_select 로 만든 새 장면 후보 전부) 의 후보 카메라에 relabel2 규칙 (_lab2) 을 붙이고,
    기존 세트 (--base_relabel, 예 x600 select_relabel2.json) label 분포에 더해 '희귀 label 먼저' 로 --add_n 개를 고른다 (plan_fill 과 같은 순서 규칙, 장면당 label 하나).
    쓰는 것: <out>/select_relabel2.json (후보 전부, sel_label = relabel2 — relab --label_src relabel2 입력) · work/add_pick.txt (dynpose/<s>/<k>) · plan_add_summary.json · work/add_cand.tsv.
    select.json · corpus 는 안 바꾼다 (corpus 는 후보 전부로 만들고, 고른 세그만 생성·채점)."""
    import csv
    sel = json.load(open(RX.P("select.json"))); st = {r["sid"]: r for r in json.load(open(f"{O}/work/stats.json"))["scenes"]}; bad = RX.failed()
    base = collections.Counter(l for x in a.base_relabel.split(",") if x for o in json.load(open(x)) for l in o["sel_label"])   # [R1031] 쉼표로 여러 세트 (x600 + 확장분)
    rows = []
    for o in sel:
        if o["scene"] in bad:
            continue
        mv = {c["cam"]: c["move"] for c in st[o["scene_id"]]["cams"]}
        for k, (c, ap_) in enumerate(zip(o["tgts"], o["sel_label"]), 1):
            rows.append(dict(scene=o["scene"], scene_id=o["scene_id"], src_cam=o["src"], tgt_cam=c, approx=ap_, move=mv[c], cell=f"{o['scene']}#{c}", k=k, tgt_video=MSD.vid_path(o, c)))
    L2 = _lab2(rows)
    for r in rows:
        r["label"], r["why"] = L2[r["cell"]]
    s2 = [dict(o, sel_label=[L2.get(f"{o['scene']}#{c}", (l0, ""))[0] for c, l0 in zip(o["tgts"], o["sel_label"])]) for o in sel]   # [R1031] 실패 장면 (bad) 은 근사 라벨 그대로 (선정에서는 빠짐)
    json.dump(s2, open(RX.P("select_relabel2.json"), "w"), indent=1)
    by = collections.defaultdict(dict)
    for r in rows:
        if r["label"] not in ("static", "static_hold"):
            by[r["scene"]].setdefault(r["label"], []).append(r)
    by = {sc: {lb: sorted(L, key=lambda r: r["move"])[len(L) // 2] for lb, L in d.items()} for sc, d in by.items()}
    avail = collections.Counter(lb for sc in by for lb in by[sc]); cnt = collections.Counter(base); pick = []
    while len(pick) < a.add_n:
        c = [(cnt[lb], avail[lb], sc, lb) for sc in by for lb in by[sc]]
        if not c:
            break
        _, _, sc, lb = min(c); pick.append(by[sc].pop(lb)); cnt[lb] += 1
    new = [f"dynpose/{r['scene']}/{r['k']}" for r in pick]
    open(RX.P("work", "add_pick.txt"), "w").write("\n".join(sorted(new)) + "\n")
    with open(RX.P("work", "add_cand.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["scene", "k", "tgt", "approx", "relabel2", "move", "picked", "why"]); P_ = {id(r) for r in pick}
        for r in rows:
            w.writerow([r["scene"], r["k"], r["tgt_cam"], r["approx"], r["label"], r["move"], int(id(r) in P_), r["why"]])
    summ = dict(add=len(new), cand=len(rows), scenes=len({r["scene"] for r in pick}), add_dist=dict(collections.Counter(r["label"] for r in pick).most_common()),
                base=dict(base.most_common()), combined=dict(cnt.most_common()), args=dict(add_n=a.add_n, base_relabel=a.base_relabel))
    json.dump(summ, open(RX.P("plan_add_summary.json"), "w"), indent=1, ensure_ascii=False)
    RX.log(f"plan_add {len(new)} / 후보 {len(rows)} · 합계 분포 " + json.dumps(summ["combined"], ensure_ascii=False))


def stage_oc_refresh():
    """[cs600] sotagap prep 은 target_track_oc / subject_box_oc 가 있으면 건너뛴다 → key 가 늘어난 장면만 같은 식 (aim = --prompts 대신 prompts_v2_relab.json, 값은 같음) 으로 다시 쓴다."""
    n = 0
    for o in RX.scenes():
        d = RX.P("corpus", "dynpose", o["scene"], "da3"); pp = json.load(open(f"{d}/prompts_v2_relab.json"))
        for src, dst, key in (("target_track.npz", "target_track_oc.npz", "track_world"), ("subject_box.npz", "subject_box_oc.npz", "axes_world")):
            z = np.load(f"{d}/{src}", allow_pickle=True); ks = [str(x) for x in z["keys"]]
            if os.path.isfile(f"{d}/{dst}") and len(np.load(f"{d}/{dst}", allow_pickle=True)["keys"]) == len(ks):
                continue
            val = np.array([bool(z["valid"][i]) and pp[k]["aim"] == "look_at" for i, k in enumerate(ks)])
            np.savez(f"{d}/{dst}", **{key: z[key], "valid": val, "keys": z["keys"], "anchor_id": z["anchor_id"]}); n += 1
    RX.log(f"oc_refresh 다시 쓴 파일 {n}")


def stage_ours_add():
    """[cs600] Ours 를 work/fill_new.txt 세그만 추론 (eval_my/<tagn>/ours_s42_add) → ours_s42/test 에 복사, test_valid.txt = 합집합 (첫 실행 때 test_valid_541.txt 보존).
    기존 541 Ours 출력은 그대로. 조건·인자 = _ours_relab 과 같다 (seg list 만 새 세그)."""
    _install_sg(); SG = RX._sg(); lst = RX.P("work", "fill_new.txt"); ref = SG.REF(); add = f"{SG.S['E']}/ours_s42_add"
    if not os.path.isfile(f"{add}/test_valid.txt"):
        sets = [f"dl3dv_root={SG.COR()}", f"meta_csv={SG.COR()}/meta_dynpose.csv", f"train_seg_list={lst}", f"test_seg_list={lst}", f"prompts_file={SG.S['prompts']}",
                "prompts_file_mix=null", "text_emb_cache_path=null", "text_emb_cache_mix_path=null", "depth_vid_dense_dir=null",
                "target_track_file=target_track_oc_relab.npz", "subject_box_file=subject_box_oc_relab.npz"]
        SG.sh("ours_add", [SG.PL, "scripts/eval_testset.py", "--run", SG.RUN, "--ckpt", "last.pth", "--sample-seed", "42", "--gpu", a.gpu, "--out", add, "--skip-clatr",
                           *sum([["--set", x] for x in sets], [])], cwd=RX.LC, env={"PYTHONPATH": f"{RX.LC}:{RX.LC}/main", "EVAL_T5_DEVICE": "cpu", "OMP_NUM_THREADS": "16",
                                                                                 "CUDA_VISIBLE_DEVICES": ",".join("01234567")})
    import shutil
    nw = open(f"{add}/test_valid.txt").read().split(); want = ["dynpose_" + "_".join(l.split("/")[1:]) for l in open(lst).read().split()]
    assert sorted(nw) == sorted(want), f"ours_add 출력 {len(nw)} != 새 세그 {len(want)}"
    if not os.path.isfile(f"{ref}/test_valid_541.txt"):
        shutil.copy(f"{ref}/test_valid.txt", f"{ref}/test_valid_541.txt")
    old = open(f"{ref}/test_valid_541.txt").read().split(); nc = 0
    for n in nw:
        for f in glob.glob(f"{add}/test/{n}_*"):
            dst = f"{ref}/test/{os.path.basename(f)}"
            if not os.path.exists(dst):
                shutil.copy(f, dst); nc += 1
    open(f"{ref}/test_valid.txt", "w").write("\n".join(sorted(set(old) | set(nw))) + "\n")
    RX.log(f"ours_add 새 {len(nw)} (복사 {nc} 파일) → {ref} test_valid {len(set(old) | set(nw))}")


def stage_tag_text():
    """[cs600] sotagap tag() 의 뒷부분 (LLM 없이): <O>/tag/test 캡션 → tag_texts.json · text_tag (names() = REF test_valid 전체). 서버가 내려간 뒤 Ours 합친 다음에."""
    _install_sg(); SG = RX._sg(); T_ = {}
    for n in SG.names():
        f = f"{SG.S['O']}/tag/test/{n}_caption.json"; T_[n] = json.load(open(f))["Concise Interaction"] if os.path.isfile(f) else None
    miss = [n for n, t in T_.items() if not t]; assert not miss, f"tag 문장 없음 {len(miss)}: {miss[:5]}"
    json.dump(T_, open(f"{SG.S['O']}/tag_texts.json", "w"), indent=1, ensure_ascii=False); SG.text_dir("tag", T_); RX.log(f"tag_text {len(T_)}")


def stage_gdrel_add():
    """[cs600] GenDoP release @tag 를 새 세그만: gendop 입력 (새 세그 줄만, 있는 것은 건너뜀) → gendop_release_infer (split = fill_new) → adapt 는 pred 폴더 전체 (기존 pred 그대로)."""
    _install_sg(); SG = RX._sg(); lst = RX.P("work", "fill_new.txt")
    RX.sh("gendop_inputs_add", ["/data1/cympyc1785/miniconda3/envs/GenDoP/bin/python", "eval/dynpose_gendop_inputs.py", "--split", lst, "--corpus", RX.P("corpus"),
                                "--eval_data", RX.P("eval", "eval_data"), "--out", RX.P("work", "gendop")])
    seg0 = SG.SEG; SG.SEG = lambda: lst
    try:
        SG.gdrel()
    finally:
        SG.SEG = seg0
    RX.log(f"gdrel_add {len(open(lst).read().split())}")


def _sota_tag_setup():
    """[cs600] --sota_tag X: 채점 폴더를 tmp/r998/sota_<tagn>X 로 (541 채점 산출물은 그대로), 생성물 폴더 (tag · text_tag · pred_etrel_tag · pred_gdrel_tag) 는
    원래 폴더를 symlink 로 공유 (있는 것은 건너뛰고 새 세그만 더한다), tagclatr 접두사 cs6 → cs6<X>, 표 = results/<날짜>_recam_<tagn>X."""
    if not a.sota_tag:
        return
    RX.RX_PRE = "cs6" + a.sota_tag.strip("_")
    orig = RX._sg

    def _sg():
        SG = orig(); O0 = SG.S["O"]; O2 = O0 + a.sota_tag
        for sub in ("tag", "text_tag", "pred_etrel_tag", "pred_gdrel_tag"):
            os.makedirs(f"{O0}/{sub}", exist_ok=True)
            if not os.path.lexists(f"{O2}/{sub}"):
                os.makedirs(O2, exist_ok=True); os.symlink(f"{O0}/{sub}", f"{O2}/{sub}")
        SG.S["O"] = O2; os.makedirs(f"{O2}/logs", exist_ok=True); os.makedirs(f"{O2}/score", exist_ok=True)
        return SG
    RX._sg = _sg

LOCAL = dict(prep=stage_prep, stats=stage_stats, plan=stage_plan, serve=stage_serve, sota=stage_sota, relab=stage_relab, inviewq=stage_inviewq, inview_merge=stage_inview_merge,
             plan_fill=stage_plan_fill, oc_refresh=stage_oc_refresh, ours_add=stage_ours_add, tag_text=stage_tag_text, gdrel_add=stage_gdrel_add,   # [cs600]
             plan_add=stage_plan_add)   # [R1030]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="2")
    ap.add_argument("--out", default="/data1/cympyc1785/data/cs_first49_x600"); ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--et", default="A"); ap.add_argument("--res", default="")
    ap.add_argument("--T", type=int, default=30); ap.add_argument("--Ts", type=int, default=15); ap.add_argument("--Tpt", type=int, default=20)
    ap.add_argument("--cap", type=int, default=3); ap.add_argument("--target_total", type=int, default=600)
    ap.add_argument("--subj", choices=["r982", "desc"], default="desc"); ap.add_argument("--prompts", default="prompts_vlm.json")
    ap.add_argument("--vlm_model", default="Qwen/Qwen3-VL-30B-A3B-Instruct")
    ap.add_argument("--pantilt", action="store_true", default=True); ap.add_argument("--pivot_guard", action="store_true", default=True)
    ap.add_argument("--no_pivot_guard", dest="pivot_guard", action="store_false")
    ap.add_argument("--gt_video", action="store_true"); ap.add_argument("--api", default="http://127.0.0.1:22013/v1"); ap.add_argument("--llm_port", default="22113")
    ap.add_argument("--sota_stages", default="prep,ours,ref,tag,etrel,gdrel,score,tagclatr,table,inview,table")   # 전 행 = R998 기본 (etA,etAbox,clip,gdcs,gdv 추가)
    # [11-13] r998 단계가 읽는 인자 (r998 기본값과 같음) — 예전 cinescene 파서에 없어 vlmcap·relab·_sg 가 AttributeError 였다
    ap.add_argument("--cap_src", default="prompts_v2.json"); ap.add_argument("--cap_only", default=""); ap.add_argument("--cap_base", default="")
    ap.add_argument("--variant", default="", choices=[""]); ap.add_argument("--dash_rows", default=""); ap.add_argument("--arms_add", default="")
    ap.add_argument("--relab_arc", action="store_true", default=True); ap.add_argument("--no_relab_arc", dest="relab_arc", action="store_false")
    ap.add_argument("--label_src", default="none", choices=["none", "graph", "relabel2"])   # none = 예전 (recap 라벨) · graph = RX relab 규칙 · relabel2 = select_relabel2.json
    ap.add_argument("--relabel_select", default="/data1/cympyc1785/data/cs_first49_x600/select_relabel2.json")
    ap.add_argument("--prep_retry", type=int, default=0)   # 0 = RX.stage_prep 그대로 · N = recon 누락분만 N 번 재시도 + 빠진 장면 제외 (R997 식)
    ap.add_argument("--inv_arms", default="ours_s42,static,gt"); ap.add_argument("--inv_chunks", type=int, default=2)
    # [cs600] 541 → 600 채우기 · 600 채점 (기본값이면 예전 동작 그대로)
    ap.add_argument("--fill_cap", type=int, default=4); ap.add_argument("--fill_n", type=int, default=59)
    ap.add_argument("--base_relabel", default="/data1/cympyc1785/data/cs_first49_x600/select_relabel2_600.json"); ap.add_argument("--add_n", type=int, default=450)   # [R1030] plan_add
    ap.add_argument("--exclude_select", default=""); ap.add_argument("--graph_workers", type=int, default=1)   # [R1030] plan 에서 뺄 장면 (select.json 경로), 비우면 예전 그대로
    ap.add_argument("--sota_tag", default="")      # 예 _n600: 채점 폴더·tagclatr 접두사·표 폴더에 붙는 이름 (비우면 예전 그대로)
    ap.add_argument("--job_pre", default=""); ap.add_argument("--inv_prio", type=int, default=15); ap.add_argument("--inv_mem", type=int, default=14)
    a = ap.parse_args(); RX.a = a
    if a.sota_tag and not a.res:
        a.res = f"{R}/results/{time.strftime('%Y%m%d')}_recam_{os.path.basename(a.out.rstrip('/'))}{a.sota_tag}"
    _sota_tag_setup()
    assert "r651_sd" not in a.out and a.out not in RX.OLD.values(), "기존 코퍼스에 쓰지 않는다"
    for st in a.stage.split(","):
        RX.log(f"===== {st}"); (LOCAL.get(st) or getattr(RX, f"stage_{st}"))()
    RX.log(f"=== CineScene {a.stage} DONE ===")
