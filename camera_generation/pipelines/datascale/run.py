"""이 코드가 답하는 질문: Ours 를 v6 train 25%·50%·100% 로 학습하면 (같은 step 수) test 성능이 데이터량에 따라 어떻게 변하나 — 데이터량마다 held-out 으로 고른 최고 ckpt 기준.
(11-13 데이터량 곡선, 11-15 tmp/datascale/run.py 에서 승격) 원 질문: main (R941 nd_TSG) 과 글자 그대로 같은 설정으로 v6 train 25%·50% 부분집합을 같은 step 수만큼 학습하려면 어떤 인자로 띄우나.
main run 의 config.yaml 을 그대로 hydra override 로 펼치고 (tmp/r811/train.py 의 인자 체인은 tmp/r580 이 archive 로 빠져 지금 import 불가),
train_seg_list · epochs · epoch_cap · ckpt_at_epochs · exp_name 만 바꾼다.
사용: python run.py diff | smoke <25|50> [--gpu G] [--secs S] | func <25|50> [--gpu G] | train <25|50> --gpu G   (train = screen train1/train2)
  [11-15] heldout <25,50> --gpu G [--part i --nparts n] : ckpt 마다 held-out 512 세그 (tmp/datascale/val512_heldout_v6_notfrac50.txt, 50%·25% 학습에 없음) 추론 + CLaTr (v6vlm, 샘플 = GenDoP 공식 · 평균 잠재 판도 같이)
          select                 : 데이터량별 held-out FD (샘플) 최저 ckpt → results/20261115_datascale/heldout.csv · chosen.json
          test <25,50> --gpu G   : 고른 ckpt 로 main 과 같은 test 추론 (eval_meta argv 그대로, 7,392 목록 · batch 8 · seed 42)
          score --gpu G          : r878 score (split·clatr·scene esdf) + tagclatr + subject_inview (OC 3,515) — 표는 v6 6,027
          table                  : 25 · 50 · 100 (main last.pth = 공식 SOTA 행) × FD·Coverage·CLaTr-Tag·F1·ESDF·SiF visible sc/look_at
100% held-out 은 의미 없다 (held-out 세그가 100% 학습에 들어 있다) → main last.pth ([[report-last-ckpt]], main 은 epoch ckpt 가 없다)."""
import argparse, glob, json, os, re, shutil, subprocess, sys, threading, time
import yaml
R = "/data1/cympyc1785/LatentCamVid"; O = f"{R}/tmp/datascale"; LC = f"{R}/camera_generation/latentcam"
PL = "/data1/cympyc1785/miniconda3/envs/latentcam/bin/python"
E = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"
MAIN = f"{LC}/results/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
RUNTIME = {"cur_dir", "root_dir", "data_dir", "ckpt_root", "dataset_dir_list"}   # hydra_cfg._finalize_dict 가 다시 채운다
FRAC = {   # frac: (epochs, ckpt_at_epochs = 전체 step 10% 마다, 0-based epoch idx · 마지막은 last.pth, screen)
    25: (200, [19, 39, 59, 79, 99, 119, 139, 159, 179], "train1"),
    50: (100, [9, 19, 29, 39, 49, 59, 69, 79, 89], "train2"),
}


def _val(v):
    if v is None: return "null"
    if isinstance(v, bool): return "true" if v else "false"
    if isinstance(v, list): return "[" + ",".join(_val(x) for x in v) + "]"
    if isinstance(v, str) and (v == "" or re.search(r"[\s,\[\]{}()'\"=:]", v)): return "'" + v.replace("'", "\\'") + "'"
    return str(v)


def cfg_for(frac):
    c = yaml.safe_load(open(f"{MAIN}/config.yaml"))
    ep, marks, _ = FRAC[frac]
    c.update(train_seg_list=f"{E}/seg_list_dynpose_train_v6_frac{frac}.txt", epochs=ep, epoch_cap=ep, ckpt_at_epochs=marks,
             exp_name=c["exp_name"].replace("dsv6only_", f"dsv6frac{frac}_"))
    return c


def overrides(c, extra=()):
    return [f"{k}={_val(v)}" for k, v in c.items() if k not in RUNTIME] + list(extra)


def diff():
    """compose 결과 (hydra_cfg.load_cfg) 를 main config.yaml 과 키 단위로 대조."""
    sys.path[:0] = [f"{LC}/main", LC]; os.chdir(f"{LC}/main")
    from hydra_cfg import load_cfg
    m = yaml.safe_load(open(f"{MAIN}/config.yaml"))
    for f in FRAC:
        _, d = load_cfg(overrides=overrides(cfg_for(f)))
        print(f"== frac{f}")
        for k in sorted(set(d) | set(m)):
            if k in RUNTIME: continue
            if d.get(k, "<없음>") != m.get(k, "<없음>"): print(f"  {k}: {m.get(k, '<없음>')} -> {d.get(k, '<없음>')}")


def _launch(frac, gpu, extra, log):
    env = {**os.environ, "WANDB_MODE": "disabled", "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": f"{LC}:.", "OMP_NUM_THREADS": "4"}
    return subprocess.Popen([PL, "-u", "train_latent_cam_dm.py", *overrides(cfg_for(frac), extra)], cwd=f"{LC}/main", env=env,
                            stdout=open(log, "w"), stderr=subprocess.STDOUT)


def _mem_poll(pids, out, stop):
    """nvidia-smi compute-apps 에서 pid 별 used_memory 최대값 (MiB)."""
    while not stop.is_set():
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        for ln in q.splitlines():
            p, m = [x.strip() for x in ln.split(",")]
            if p.isdigit() and int(p) in pids: out[int(p)] = max(out.get(int(p), 0), int(m))
        time.sleep(2)


def _rate(log):
    t = open(log, errors="ignore").read()
    its = re.findall(r"(\d+)/(\d+) \[(\d+):(\d+)(?::(\d+))?<", t)
    return its[-1] if its else None


def smoke(fracs, gpu, secs):
    """실데이터 (max_scenes 없음) 로 띄워 secs 초 동안 step/s · GPU mem peak 측정 후 정확한 pid 로 종료. 여러 frac 이면 같은 GPU 에 동시에."""
    procs = {}
    for f in fracs:
        log = f"{O}/smoke_ds{f}.log"
        procs[f] = (_launch(f, gpu, [f"exp_name=smoke_ds{f}", "val_every_epochs=1000"], log), log)
    mem, stop = {}, threading.Event()
    th = threading.Thread(target=_mem_poll, args=({p.pid for p, _ in procs.values()}, mem, stop), daemon=True); th.start()
    t0 = time.time(); first = {}
    while time.time() - t0 < secs + 600:
        for f, (p, log) in procs.items():
            if f not in first and re.search(r"Epoch 0 \| Loss", open(log, errors="ignore").read()): first[f] = time.time(); first[f, "s"] = _rate(log)
        if all(f in first and time.time() - first[f] > secs for f in procs) or any(p.poll() is not None for p, _ in procs.values()): break
        time.sleep(5)
    for f, (p, log) in procs.items():
        r = _rate(log); el = time.time() - first.get(f, time.time())
        st0 = int(first[f, "s"][0]) if first.get((f, "s")) else 0
        n = int(r[0]) - st0 if r else 0
        print(f"frac{f} rc={p.poll()} steps {n} in {el:.0f}s after 1st step → {n / max(el, 1):.3f} step/s · last tqdm {r} · mem peak {mem.get(p.pid)} MiB · log {log}", flush=True)
        if p.poll() is None: p.terminate()
    for p, _ in procs.values():
        try: p.wait(60)
        except subprocess.TimeoutExpired: p.kill()
    stop.set()
    for d in glob.glob(f"{LC}/results/*_smoke_ds*"): shutil.rmtree(d, ignore_errors=True)


def func(frac, gpu):
    """ms40 · 2 epoch · ckpt_at_epochs=[0,1] 로 val → best/last/epoch<idx>.pth 저장 경로까지 도는지."""
    log = f"{O}/func_ds{frac}.log"
    p = _launch(frac, gpu, [f"exp_name=smoke_dsf{frac}", "max_scenes=40", "epochs=2", "epoch_cap=2", "ckpt_at_epochs=[0,1]", "val_max_batches=2"], log)
    mem, stop = {}, threading.Event(); threading.Thread(target=_mem_poll, args=({p.pid}, mem, stop), daemon=True).start(); rc = p.wait(); stop.set()
    ck = sorted(os.path.basename(x) for x in glob.glob(f"{LC}/results/*_smoke_dsf{frac}/ckpts/*"))
    t = open(log, errors="ignore").read()
    print(f"func frac{frac} rc={rc} ckpts={ck} split={re.findall(r'\[seg-list split\][^\n]*', t)} 고정저장={t.count('고정 저장')} mem peak {mem.get(p.pid)} MiB", flush=True)
    for d in glob.glob(f"{LC}/results/*_smoke_dsf{frac}"): shutil.rmtree(d, ignore_errors=True)


def train(frac, gpu):
    c = cfg_for(frac); scr = FRAC[frac][2]
    import shlex; cmd = " ".join(shlex.quote(s) for s in [PL, "-u", "train_latent_cam_dm.py", *overrides(c)])   # [11-14] 값 안의 따옴표 ('esdf,dyn') 보존
    subprocess.call(["screen", "-dmS", scr, "bash", "-c", f"cd {LC}/main && CUDA_VISIBLE_DEVICES={gpu} PYTHONPATH={LC}:. OMP_NUM_THREADS=4 {cmd} 2>&1 | grep -avE 'it/s\\]|s/it\\]' >> {O}/train_ds{frac}.log"])
    print(f"기동 {c['exp_name']} screen {scr} GPU {gpu}")



# ------------------------------------------------------------------ [11-15] 평가
PV = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"
HELD = f"{O}/val512_heldout_v6_notfrac50.txt"; EM = f"{LC}/eval_my/datascale"; RES = f"{R}/results/20261115_datascale"
CKV6 = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"
OURS42 = f"{LC}/eval_my/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc__last__seed42__v6full_vlm"
OC = f"{R}/tmp/r891/entries_oc_v6test.txt"; CS6 = "/data1/cympyc1785/data/CineSync/_v1/v6"   # [12-02] v1 store


def run_dir(frac):
    return glob.glob(f"{LC}/results/*_dsv6frac{frac}_*")[0]


def ckpts(frac):
    d = run_dir(frac); ep = FRAC[frac][0]
    cs = sorted((int(re.search(r"epoch(\d+)", x).group(1)), os.path.basename(x)) for x in glob.glob(f"{d}/ckpts/epoch*.pth"))
    return [c for _, c in cs] + ["last.pth"]   # last = epoch ep-1


def ck_epoch(frac, c):
    return FRAC[frac][0] - 1 if c == "last.pth" else int(re.search(r"epoch(\d+)", c).group(1))


def _argv(frac, ck, out, seglist, gpu):
    argv = list(json.load(open(f"{OURS42}/eval_meta.json"))["argv"][1:])
    def setv(flag, val):
        argv[argv.index(flag) + 1] = val
    setv("--run", os.path.relpath(run_dir(frac), LC)); setv("--ckpt", ck); setv("--out", out); setv("--gpu", str(gpu))
    return [x if not x.startswith("test_seg_list=") else f"test_seg_list={seglist}" for x in argv]


def _sh(tag, cmd, cwd, env=None):
    os.makedirs(f"{O}/logs", exist_ok=True); t0 = time.time()
    base = {k: v for k, v in os.environ.items() if k not in ("EVAL_T5_DEVICE", "EVAL_T5_CACHE")}
    rc = subprocess.call(cmd, cwd=cwd, env={**base, "PYTHONPATH": f"{LC}:{LC}/main:.", "LCV_NOLINK": "1", **(env or {})},
                         stdout=open(f"{O}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT)
    print(time.strftime("[%m-%d %H:%M] ") + f"{tag} rc={rc} {time.time() - t0:.0f}s", flush=True); return rc


def _clatr(d, tag, gpu, mean=False):
    """eval 폴더 d 에 CLaTr (v6vlm). mean=True 면 d 를 가리키는 매니페스트 view (d/_mu) 에 평균 잠재 판."""
    sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc
    tgt = d
    if mean:
        tgt = f"{d}/_mu"; ns = open(f"{d}/test_valid.txt").read().split()
        if not os.path.isfile(f"{tgt}/evsrc.json"): evsrc.write(tgt, ns, pred=d, ref=d, caption=d, valid=ns)
    if os.path.isfile(f"{tgt}/metrics.json"): return
    _sh(tag, [PL, "scripts/eval/clatr_score_dir.py", f"{tag}={tgt}", "--ckpt", CKV6, "--standardization", "dynpose49_d200", "--force"], LC,
        {"CUDA_VISIBLE_DEVICES": str(gpu), **({"CLATR_MEAN": "1"} if mean else {})})


def heldout(fracs, gpu, part=0, nparts=1):
    jobs = [(f, c) for f in fracs for c in ckpts(f)][part::nparts]
    for f, c in jobs:
        out = f"{EM}/heldout/frac{f}_{c.replace('.pth', '')}"
        if not os.path.isfile(f"{out}/test_valid.txt"):
            _sh(f"held_f{f}_{c}", [PL, "-u", "scripts/eval_testset.py", *_argv(f, c, out, HELD, gpu), "--batch-size", "32", "--noise-per-entry"], LC,
                {"CUDA_VISIBLE_DEVICES": str(gpu), "EVAL_T5_DEVICE": "cpu", "EVAL_T5_CACHE": "1", "OMP_NUM_THREADS": "4"})
        _clatr(out, f"held_f{f}_{c.replace('.pth', '')}", gpu); _clatr(out, f"heldmu_f{f}_{c.replace('.pth', '')}", gpu, mean=True)


def select():
    import csv
    rows, best = [], {}
    for f in FRAC:
        for c in ckpts(f):
            out = f"{EM}/heldout/frac{f}_{c.replace('.pth', '')}"; m = json.load(open(f"{out}/metrics.json")) if os.path.isfile(f"{out}/metrics.json") else {}
            mu = json.load(open(f"{out}/_mu/metrics.json")) if os.path.isfile(f"{out}/_mu/metrics.json") else {}
            r = dict(frac=f, ckpt=c, epoch=ck_epoch(f, c), step_pct=round(100 * (ck_epoch(f, c) + 1) / FRAC[f][0]), FD=m.get("val/clatr/fcd"), Coverage=m.get("val/clatr/coverage"),
                     CLaTr=m.get("val/clatr/clatr_score"), F1=m.get("val/captions/fscore"), FD_mu=mu.get("val/clatr/fcd"), Coverage_mu=mu.get("val/clatr/coverage"),
                     CLaTr_mu=mu.get("val/clatr/clatr_score"), F1_mu=mu.get("val/captions/fscore"))
            rows.append(r)
            if r["FD"] is not None and (f not in best or r["FD"] < best[f]["FD"]): best[f] = r
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/heldout.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump({str(f): dict(ckpt=b["ckpt"], epoch=b["epoch"], FD=b["FD"], rule="held-out 512 FD (CLaTr v6vlm, 샘플 1 회) 최저") for f, b in best.items()}, open(f"{RES}/chosen.json", "w"), indent=1)
    for r in rows: print(r)
    print("chosen", {f: (b["ckpt"], b["FD"]) for f, b in best.items()})


def test(fracs, gpu):
    ch = json.load(open(f"{RES}/chosen.json"))
    for f in fracs:
        c = ch[str(f)]["ckpt"]; out = f"{EM}/test/frac{f}_{c.replace('.pth', '')}"
        if os.path.isfile(f"{out}/test_valid.txt"): continue
        env = {"CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "4"}   # main test 과 같게: T5 는 GPU 라이브 인코더 (EVAL_T5_* 미설정), batch 8, 7,392 목록
        _sh(f"test_f{f}", [PL, "-u", "scripts/eval_testset.py", *_argv(f, c, out, f"{E}/seg_list_dynpose_test.txt", gpu)], LC, env)


def _lab(f):
    return f"ds{f}"


def _arms():
    ch = json.load(open(f"{RES}/chosen.json"))
    return {f: f"{EM}/test/frac{f}_{ch[str(f)]['ckpt'].replace('.pth', '')}" for f in FRAC}


def score(gpu):
    A = _arms(); W_ = f"{O}/score"; os.makedirs(W_, exist_ok=True)
    _sh("score_r878", [PV, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", "datascale", "--arms", ",".join(f"{_lab(f)}@vlm={d}" for f, d in A.items()),
                       "--score_work", f"{W_}/r878", "--res", f"{W_}/res", "--stages", "split,clatr,scene,table", "--ckpts", "v6vlm", "--sif", "0", "--mesh", "0",
                       "--clatr_full", "0", "--coll", "esdf", "--gpu", str(gpu), "--scene_workers", "6"], R)
    _sh("score_tag", [PL, "tagclatr.py", "--arms", ",".join(f"datascale_{_lab(f)}={d}" for f, d in A.items()), "--texts", "tag", "--gpu", str(gpu)], f"{R}/tmp/r931")
    if not os.path.isfile(f"{W_}/inview/rows.csv"):
        _sh("score_inview", [PV, "-u", "eval/subject_inview.py", *sum([["--arm", f"{_lab(f)}={d}"] for f, d in A.items()], []), "--ref_eval_dir", OURS42, "--entries", OC,
                             "--out", f"{W_}/inview", "--gpu", str(gpu), "--workers", "2", "--threads", "4"], f"{LC}/../dataset", {"OMP_NUM_THREADS": "4"})


def _aims():
    out = {}
    for v in os.listdir(CS6):
        p = f"{CS6}/{v}/segments.json"
        if os.path.isfile(p):
            for s_ in json.load(open(p))["segments"]: out[f"dynpose_{v}_{s_['key']}"] = s_.get("aim")
    return out


def _sif(rows_csv, label, aims):
    import csv
    v = {r["name"]: float(r["inview_mean"]) for f_ in glob.glob(rows_csv) for r in csv.DictReader(open(f_)) if r["arm"] == label and r["inview_mean"] not in ("", "None", "nan")}
    sc = list(v.values()); la = [x for n, x in v.items() if aims.get(n) == "look_at"]
    return (100 * sum(sc) / len(sc) if sc else None, 100 * sum(la) / len(la) if la else None, len(sc), len(la))


def _coll(per_entry, label):
    import csv
    R_ = [r for r in csv.DictReader(open(per_entry)) if r["arm"] == label and not r.get("error")]
    g = lambda k: 100 * sum(float(r[k] or 0) > 0 for r in R_) / len(R_)
    return (g("coll_any"), g("coll_static_frac"), g("coll_dyn_frac"), len(R_))


def table():
    """25 · 50 · 100 (main) × FD · Coverage · CLaTr-Tag · F1 (CLaTr 샘플 1 회 = 공식 SOTA 표와 같은 방식) · ESDF all/static/dyn · SiF visible sc/look_at (%)."""
    import csv
    aims = _aims(); ch = json.load(open(f"{RES}/chosen.json")); W_ = f"{O}/score"; rows = []
    # 100% = main 공식 행 (results/20261113_guidance_j3_official/v6_pct.csv "Ours (T+S+G) main [official table]") + SiF 는 같은 규칙으로 다시 집계해 확인
    off = next(r for r in csv.DictReader(open(f"{R}/results/20261113_guidance_j3_official/v6_pct.csv")) if r["model"].startswith("Ours (T+S+G) main"))
    s100 = _sif(f"{R}/tmp/r948/inview_sota_[AB]/rows.csv", "Ours_TSG", aims)
    for f in (25, 50):
        L = f"{_lab(f)}@vlm"; m = json.load(open(f"{W_}/r878/parts/{L}/ev_v6/metrics.json"))
        t = json.load(open(f"{R}/tmp/r931/clatr/tag__datascale_{_lab(f)}@tag.json"))[f"datascale_{_lab(f)}@tag"]
        c = _coll(f"{W_}/r878/v6/scene_vlm/coll_esdf/per_entry.csv", L); si = _sif(f"{W_}/inview/rows.csv", _lab(f), aims)
        rows.append(dict(data=f"{f}%", ckpt=f"{ch[str(f)]['ckpt']} (epoch {ch[str(f)]['epoch']})", FD=m["val/clatr/fcd"], Coverage=m["val/clatr/coverage"], CLaTr_Tag=t["clatr/clatr_score"],
                         F1=m["val/captions/fscore"], ESDF_all=c[0], ESDF_static=c[1], ESDF_dyn=c[2], SiF_sc=si[0], SiF_look_at=si[1], n_coll=c[3], n_sif=si[2]))
    rows.append(dict(data="100%", ckpt="main last.pth (epoch 49)", FD=float(off["FD"]), Coverage=float(off["Coverage"]), CLaTr_Tag=float(off["CLaTr-Tag"]), F1=float(off["F1"]),
                     ESDF_all=float(off["ESDF all"]), ESDF_static=float(off["ESDF static"]), ESDF_dyn=float(off["ESDF dyn"]), SiF_sc=s100[0], SiF_look_at=s100[1], n_coll=int(off["n"]), n_sif=s100[2]))
    os.makedirs(RES, exist_ok=True)
    with open(f"{RES}/datascale_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("frac", nargs="?", default="25")
    ap.add_argument("--gpu", default="1"); ap.add_argument("--secs", type=int, default=240)
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1); a = ap.parse_args()
    fr = [int(x) for x in a.frac.split(",")]
    if a.stage == "diff": diff()
    elif a.stage == "smoke": smoke(fr, a.gpu, a.secs)
    elif a.stage == "func": [func(f, a.gpu) for f in fr]
    elif a.stage == "train": [train(f, a.gpu) for f in fr]
    elif a.stage == "heldout": heldout(fr, a.gpu, a.part, a.nparts)
    elif a.stage == "select": select()
    elif a.stage == "test": test(fr, a.gpu)
    elif a.stage == "score": score(a.gpu)
    elif a.stage == "table": table()
