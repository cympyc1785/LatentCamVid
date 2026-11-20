"""(etss300 일회성) 이 코드가 답하는 질문: scene-scale E.T. A+OBB (et_v6only_staticA_obb12_ss_e300 last.ckpt, 300 ep) 로 SOTA 표 "E.T. CineSync A+OBB" 행을
4 세트 (v6 test 6,027 · TRUMANS trackh01 10,914 GT=ptworld · ReCamMaster x600 relab · CineScene x600 relabel2) 에서 다시 만들면 얼마인가.
기존 경로를 그대로 태우고 ckpt · std (v6onlyvlm_Abox_ss) · scene scale 만 바꾼다 (기존 결과 폴더·파일은 안 건드림, 새 이름 etAbox_ss300):
- v6  : tmp/r964 infer (prepare_et_d200 infer,evaldir --scene_scale, data et_dynpose_v6only_vlm_test_Abox_ss, ref tmp/r891 v6test) → r878 score (v6vlm) · box_sif (r891 oc) · r931 tagclatr · subject_inview (r948 ent, 조각 job)
- tru : tmp/r970 etAbox (data truall_Abox_ss, ref = Ours truall) → r878 score (esdf+mesh coll) · box_sif · scene_score --sif mesh (r994 식) · tmp/trupt rescore (ptworld ref CLaTr) · tagclatr (r990 tagtext_tru) · inview (조각 job)
- rc/cs : sotagap _et_infer 와 같은 식 (track·box = *_oc_relab, char·OBB ÷S, 출력 ×S +p0) → sotagap score 와 같은 clatr · scene esdf · box_sif (oc_relab, --no_gt) · tagclatr · inview (조각 job)
표: results/20261113_etAbox_ss300_4set/<set>_row.csv (+ config.json). 채점용 symlink 는 table 단계 끝에서 지운다.
사용: python run.py --set v6|tru|rc|cs --stage prep|infer|score|meshsif|clatr|table --gpu N"""
import argparse, csv, glob, importlib.util, json, os, shutil, subprocess, sys, time
import numpy as np

R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/etss300"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
DL = "/data1/cympyc1785/data/DynPose-LBM"; C6 = f"{DL}/latentcam_dynpose_v6_full"
PG, PV, PL = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("GenDoP", "vista4d", "latentcam"))
CK = f"{R}/camera_generation/models/DIRECTOR/results/et_v6only_staticA_obb12_ss_e300/2026-11-12-16-37-29/checkpoints_r938/last.ckpt"
STD = "v6onlyvlm_Abox_ss"; ARM = "etAbox_ss300"; SCALE_DIR = "avg_scale_context_first_cam"
RUN_OURS = "20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
OURS_V6 = f"{LC}/eval_my/{RUN_OURS}__last__seed42__v6full_vlm"; OURS_TRU = f"{LC}/eval_my/{RUN_OURS}__last__seed42__truall_vlm"
REF_V6 = f"{R}/tmp/r891/et_v6only_v6test/ref"
DATA = {"v6": f"{DL}/et_dynpose_v6only_vlm_test_Abox_ss", "tru": f"{DL}/et_dynpose_v6only_vlm_truall_Abox_ss"}
TH01 = f"{C6}/seg_list_dynpose_test_truall_trackh01.txt"
CLATR_V6VLM = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"
OUT = f"{R}/results/20261113_etAbox_ss300_4set"
SETX = {"rc": dict(out="/data1/cympyc1785/data/r998_rc_first49_x600", variant="relab", prompts="prompts_vlm_relab.json", api="http://127.0.0.1:22011/v1", pre="rx6r"),
        "cs": dict(out="/data1/cympyc1785/data/cs_first49_x600", variant="", prompts="prompts_vlm.json", api="http://127.0.0.1:22013/v1", pre="cs6")}
SETX.update({"csx": dict(SETX["cs"], out="/data1/cympyc1785/data/cs_first49_x1000_add", pre="csx"),   # [R1030] 확장분 세트 (새 장면 450) — cs 와 같은 규약, 폴더만 새로
             "rcx": dict(SETX["rc"], out="/data1/cympyc1785/data/rc_first49_x1050_add", pre="rcx")})
SETX["csx2"] = dict(SETX["cs"], out="/data1/cympyc1785/data/cs_first49_x2100_add", pre="csx2")
SETX["rcx2"] = dict(SETX["rc"], out="/data1/cympyc1785/data/rc_first49_x2100_all", pre="rcx2")
SETX["cxk"] = dict(SETX["rc"], out="/data1/cympyc1785/data/cx1k_first49", pre="cxk", api="http://127.0.0.1:22016/v1")   # [R1083] CamxTime 1k (pipelines/cx1k, rc relab 규약)   # [R1031] ReCam x2100 확장분 (1·2 차 다운로드 합본, 1050 세그)   # [R1031] 확장분 2 (x2100)
XBASE = {"csx": "cs", "rcx": "rc", "csx2": "cs", "rcx2": "rc", "cxk": "rc"}
bs = lambda s: XBASE.get(s, s)   # [R1030] 확장분 세트 → 원래 세트 규약
TRACK, BOX = "target_track_oc_relab.npz", "subject_box_oc_relab.npz"   # rc relab · cs relabel2 Ours 조건과 같은 aim (look_at 만 valid)
W3 = np.diag([1.0, -1.0, -1.0]); GL = np.diag([1.0, -1.0, -1.0, 1.0])
a = None


def D(*x):
    return os.path.join(L, a.set + a.tagx, *x)   # [cs600] --tagx _n600 = 채점 폴더 따로 (비우면 예전 그대로)


def D0(*x):   # [cs600] 생성물 (pred · CLIP 캐시) 은 원래 폴더를 이어 쓴다 (있는 pred 는 건너뜀)
    return os.path.join(L, a.set, *x)


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + f"[{a.set}] " + m; print(m, flush=True); open(f"{L}/run.out", "a").write(m + "\n")


def sh(tag, cmd, cwd=DS, env=None):
    os.makedirs(D("logs"), exist_ok=True); t0 = time.time(); log(f"start {tag} GPU {a.gpu}")
    rc = subprocess.call(cmd, cwd=cwd, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "OMP_NUM_THREADS": "4", **(env or {})},
                         stdout=open(D("logs", f"{tag}.log"), "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc:
        raise SystemExit(f"{tag} 실패 → {D('logs', tag + '.log')}")


def _load(name, path):   # = camera_generation/pipelines/cinescene/run.py _load (__main__ 블록 제외)
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    exec(compile(open(path).read().split('\nif __name__ == "__main__":')[0], path, "exec"), m.__dict__); return m


def raw():
    return D("eval", "et_ft_raw") if a.set in ("v6", "tru") else None


def th01():
    return {"dynpose_" + "_".join(l.strip().split("/")[1:]) for l in open(TH01) if l.strip()}


def write_valid(d, keep=None):
    ns = sorted(os.path.basename(f)[:-len("_transforms_pred.json")] for f in glob.glob(f"{d}/test/*_transforms_pred.json"))
    ns = [n for n in ns if keep is None or n in keep]; open(f"{d}/test_valid.txt", "w").write("\n".join(ns) + "\n"); return len(ns)


def split_ents(ents, n, tag):
    os.makedirs(D("inv"), exist_ok=True)
    for i in range(n):
        open(D("inv", f"ents_{i}.txt"), "w").write("\n".join(ents[i::n]) + "\n")
    log(f"{tag} inview entries {len(ents)} → {n} 조각 ({D('inv')}/ents_*.txt)")


# ------------------------------------------------------------------ rc / cs: sotagap 모듈 (경로만 이 코퍼스)
def SG_():
    x = SETX[a.set]
    ns = argparse.Namespace(out=x["out"], variant=x["variant"], prompts=x["prompts"], res=f"{OUT}/_unused_{a.set}", gpu=a.gpu, et="Abox", api=x["api"],
                            vlm_model="Qwen/Qwen3-VL-30B-A3B-Instruct", dash_rows="", label_src="relabel2" if bs(a.set) == "cs" else "none", arms_add="", merge_rows="")
    if bs(a.set) == "rc":
        RX = _load("r998run", f"{R}/camera_generation/pipelines/r998/run.py"); RX.a = ns
    else:
        CS = _load("csrun", f"{R}/camera_generation/pipelines/cinescene/run.py"); CS.a = ns; RX = CS.RX; RX.a = ns; CS._install_sg()
    RX.log = lambda m: log("[rx] " + m)
    SG = RX._sg(); SG.log = lambda m: log("[sg] " + m)
    for k, v in (("ref", "ref_eval_dir"), ("seg", "seg_list"), ("E", "eval_root"), ("gendop", "gendop_root")):   # [11-14 segswap] 바뀐 세그만 새 폴더로 (안 주면 예전 그대로)
        if getattr(a, v, ""):
            SG.S[k] = os.path.abspath(getattr(a, v))
    return SG


def oc_names(SG):
    return [n for n in SG.names() if SG.prompts(n[len("dynpose_"):].rsplit("_", 1)[0])[n.rsplit("_", 1)[1]].get("aim", "look_at") == "look_at"]


def infer_x():
    """sotagap _et_infer (Abox) 그대로 + [etss] char·OBB ÷S, 출력 이동 ×S (prepare_et_d200 --scene_scale 규약), ckpt = ss last, std = v6onlyvlm_Abox_ss, track·box = *_oc_relab."""
    import torch
    SG = SG_()
    sys.path.insert(0, f"{R}/camera_generation/models/DIRECTOR"); sys.path.insert(0, f"{DS}/exec")
    from run_director_vista import build_diffuser, build_char_feat, make_get_matrix
    from run_director_batch import load_clip, encode_captions
    diffuser, config, device = build_diffuser(CK, "cuda", [f"dataset/standardization={STD}", "diffuser/network/module=ca_director", "dataset.char.num_feats=12"])
    nc = int(config.dataset.num_cams); std = {k: list(v) for k, v in config.dataset.standardization.items() if k.startswith(("norm_", "shift_"))}
    get_matrix = make_get_matrix(config).get_matrix; clip = load_clip(device)
    diffuser.guidance_weight, diffuser.num_steps = 1.4, 10
    names = SG.names()[: a.limit or None]; arm = ARM if not a.limit else f"{ARM}_smoke"; cache = {}; noS = []
    if a.limit:   # smoke: 출력은 tmp/etss300/<set>/smoke_eval 로 (기존 eval 폴더에 안 씀), REF 는 원래 경로 고정
        ref0 = SG.REF(); SG.REF = lambda: ref0; SG.S["E"] = D("smoke_eval")
    for n in names:
        if a.tagx and os.path.isfile(f"{SG.S['E']}/{arm}/test/{n}_transforms_pred.json"):   # [cs600] 있는 pred (541) 는 그대로
            continue
        v, key = n[len("dynpose_"):].rsplit("_", 1); d = f"{SG.COR()}/dynpose/{v}/da3"
        sf = f"{d}/{SCALE_DIR}/{key}.json"
        if not os.path.isfile(sf):
            noS.append(n); continue
        S = float(json.load(open(sf)))
        if v not in cache:
            cache = {v: (np.load(f"{d}/{TRACK}", allow_pickle=True), np.load(f"{d}/{BOX}", allow_pickle=True), SG.prompts(v))}
        tt, bb, pp = cache[v]; i = [str(x) for x in tt["keys"]].index(key); ok = bool(tt["valid"][i])
        p = tt["track_world"][i].astype(np.float64)[:nc]; p0 = p[0]
        c = (((p - p0) @ W3.T) if ok else np.zeros_like(p)).astype(np.float32)
        j = [str(x) for x in bb["keys"]].index(key); bx = np.zeros((len(c), 9), np.float32)
        if ok and bool(bb["valid"][j]):
            bx = (bb["axes_world"][j].astype(np.float64)[:len(c)] @ W3.T).reshape(len(c), 9).astype(np.float32)
        c = (np.concatenate([c, np.cumsum(bx, 0)], 1) / S).astype(np.float32)          # [etss] 12ch 전부 ÷S (rescale 단계와 같다)
        ch = build_char_feat(c, nc, std, device)
        seq, _ = encode_captions(clip, [pp[key]["prompt_camera_with_scene_video"]["concise"]], device); diffuser.gen_seeds = [int(getattr(a, "seed", 42))]   # [ms5x] a.seed 없으면 예전 그대로 42
        ref_ = torch.zeros((1, int(config.dataset.num_feats), nc), device=device)
        with torch.no_grad():
            _, gen = diffuser.sample(diffuser.ema.ema_model, ref_, [ch, seq], torch.ones((1, nc), device=device))
        pe = get_matrix(gen[0]).cpu().numpy()[:nc]
        cv = np.tile(np.eye(4), (nc, 1, 1)); cv[:, :3, :3] = np.einsum("ij,tjk->tik", W3, pe[:, :3, :3]); cv[:, :3, 3] = S * (pe[:, :3, 3] @ W3.T) + p0   # [etss] ×S
        SG.write_pred(arm, n, cv); print(arm, n, f"S={S:.3f}", np.round(cv[[0, -1], :3, 3], 3).tolist(), flush=True)
    ev = f"{SG.S['E']}/{arm}"; nv = write_valid(ev)
    log(f"infer {arm}: {nv}/{len(names)} → {ev} (S 없음 {len(noS)} {noS[:3]})")
    if not a.limit:
        split_ents([n for n in oc_names(SG) if os.path.isfile(f"{ev}/test/{n}_transforms_pred.json")], a.inv_chunks, "infer")


# ------------------------------------------------------------------ stages
def st_prep():   # 등록 시점 (CPU): TRUMANS oc∩trackh01 entries · v6 inview 조각
    if a.set == "v6":
        split_ents(open(f"{R}/tmp/r948/ent_inv_all.txt").read().split(), a.inv_chunks, "prep")
    elif a.set == "tru":
        k = th01(); ents = [e for e in open(f"{R}/tmp/r970/entries_oc_truall.txt").read().split() if e in k]
        os.makedirs(D(), exist_ok=True); open(D("ents_oc_th01.txt"), "w").write("\n".join(ents) + "\n"); split_ents(ents, a.inv_chunks, "prep")


def st_infer():
    if bs(a.set) in ("rc", "cs"):
        return infer_x()
    ev = D("eval", "et_ft"); os.makedirs(D("eval"), exist_ok=True)
    sh("infer", [PG, "-u", "exec/prepare_et_d200.py", "--stage", "infer,evaldir", "--scene_scale", "--ckpt", CK, "--corpus", C6, "--out", DATA[a.set], "--std_name", STD,
                 "--eval_out", ev, "--ref_eval_dir", REF_V6 if a.set == "v6" else OURS_TRU, "--seed", str(getattr(a, "seed", 42)),   # [ms5] a.seed 없으면 예전 그대로 42
                 "--et_overrides", "dataset.char.num_feats=12"])
    log(f"infer raw test_valid {write_valid(raw(), th01() if a.set == 'tru' else None)}")


def lab():
    return {"v6": ARM, "tru": f"{ARM}_truall"}.get(a.set, ARM)


def st_score():
    g = a.gpu
    if a.set in ("v6", "tru"):
        tru = a.set == "tru"
        sh("score", [PV, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", f"etss300_{a.set}", "--arms", f"{lab()}@vlm={raw()}", "--score_work", D("score"), "--res", D("res"),
                     "--stages", "split,scene,table" if tru else "split,clatr,scene,table", "--ckpts", "v6vlm", "--sif", "0", "--mesh", "1" if tru else "0", "--clatr_full", "0",
                     "--coll", "esdf", "--gpu", g, "--scene_workers", "8" if tru else "6"], cwd=R)
        af = D("arms_box.txt"); open(af, "w").write(f"{lab()}{'' if tru else '@vlm'}={raw()}\n")
        sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", D("ents_oc_th01.txt") if tru else f"{R}/tmp/r891/entries_oc_v6test.txt",
                      "--out", D("boxsif"), "--workers", "16"])
        if not tru:
            sh("tagclatr", [PL, "tagclatr.py", "--arms", f"etss300_v6={raw()}", "--texts", "tag", "--gpu", g], cwd=f"{R}/tmp/r931")
        return
    SG = SG_(); E = f"{SG.S['E']}/{ARM}"; os.makedirs(D(), exist_ok=True)
    if not os.path.isfile(D("clatr.json")):
        sh("clatr", [PL, "scripts/eval/clatr_score_dir.py", f"{ARM}={E}", "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force", "--out_json", D("clatr.json")],
           cwd=LC, env={"PYTHONPATH": ".:main"})
    sh("scene", [PV, "-u", "eval/scene_score.py", "--arm", f"{ARM}={E}", "--out", D("scene"), "--graph_root", SG.GRAPH(), "--eval_data", SG.EVR(), "--corpus", SG.COR(),
                 "--prompts_name", SG.S["prompts"], "--ref_eval_dir", SG.REF(), "--coll", "esdf", "--sif", "", "--workers", "4"], env={"OMP_NUM_THREADS": "8"})
    ents = D("ents_oc.txt"); open(ents, "w").write("\n".join(oc_names(SG)) + "\n"); open(D("arms_box.txt"), "w").write(f"{ARM}={E}\n")
    sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", D("arms_box.txt"), "--entries", ents, "--ref_eval_dir", SG.REF(), "--corpus", SG.COR(), "--prompts_name", SG.S["prompts"],
                  "--track_file", TRACK, "--box_file", BOX, "--out", D("boxsif"), "--workers", "8", "--no_gt"])
    sh("tagclatr", [PL, "tagclatr.py", "--arms", f"{SETX[a.set]['pre']}{a.tagx.strip('_')}_{ARM}={E}", "--texts", "tag", "--gpu", g, "--tag_dir", SG.tag_td()], cwd=f"{R}/tmp/r931")


def st_meshsif():   # tru 만: r994 meshvis 와 같은 인자 (oc∩trackh01 entries)
    assert a.set == "tru"
    sh("meshsif", [PV, "-u", "eval/scene_score.py", "--arm", f"{lab()}@vlm={raw()}", "--out", D("meshsif"), "--mesh_meta_recon", "1", "--graph_root", f"{DS}/out_trumans",
                   "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite", "--corpus", C6, "--prompts_name", "prompts_vlmfin.json", "--ref_eval_dir", OURS_TRU, "--coll", "", "--sif", "mesh",
                   "--entries", D("ents_oc_th01.txt"), "--workers", "8"], env={"OMP_NUM_THREADS": "8"})


def st_clatr():   # tru 만: camera_generation/pipelines/trupt/make_ptworld.py rescore (ptworld ref) 에 이 arm 을 끼워 넣어 그대로 + tagclatr (r990 tagtext_tru)
    assert a.set == "tru"
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    MP = _load("mkpt", f"{R}/camera_generation/pipelines/trupt/make_ptworld.py"); MP.ARMS = {**MP.ARMS, lab(): (raw(), "score")}
    log("start rescore (trupt, tag _etss300)")
    MP.st_rescore(argparse.Namespace(arms=lab(), tag="_etss300", limit=0, seg_list=TH01)); log("rescore done")
    sh("tagclatr", [PL, "tagclatr.py", "--arms", f"tru_etss300={raw()}", "--texts", "tag", "--gpu", a.gpu, "--tag_dir", f"{R}/tmp/r990/tagtext_tru"], cwd=f"{R}/tmp/r931")


def inview_mean(label):
    rows = [r for f in sorted(glob.glob(D("inv", "c*", "rows.csv"))) for r in csv.DictReader(open(f))]
    v = {r["name"]: float(r["inview_mean"]) for r in rows if r["arm"] == label and r["inview_mean"] not in ("", "None", "nan")}
    return v


f4 = lambda x: "-" if x in (None, "", "-") else f"{float(x):.4f}"
pc = lambda x: "-" if x in (None, "", "-") else f"{100 * float(x):.2f}"
M = lambda xs: float(np.mean(xs)) if len(xs) else None


def unlink_tree(root):
    n = 0
    for dp, dn, fn in os.walk(root):
        for f in fn + dn:
            p = os.path.join(dp, f)
            if os.path.islink(p):
                os.unlink(p); n += 1
    return n


def st_table():
    os.makedirs(OUT, exist_ok=True); info = {}
    if a.set == "v6":
        T = [r for r in csv.DictReader(open(D("res", "table.tsv")), delimiter="\t") if r["part"] == "v6" and r["arm"] == ARM][0]
        b = json.load(open(D("boxsif", "summary.json")))["summary"][f"{ARM}@vlm"]["v6"]
        tg = json.load(open(f"{R}/tmp/r931/clatr/tag__etss300_v6@tag.json"))["etss300_v6@tag"]["clatr/clatr_score"]; iv = inview_mean("ET_Abox_ss300")
        H = ["model", "n", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF rate", "SiF frac", "SiF visible", "ESDF all", "ESDF static", "ESDF dyn"]
        row = ["E.T. CineSync A+OBB (scene-scale, ep300 last)", T["n_eval"], f4(T["v6vlm:fcd"]), f4(T["v6vlm:coverage"]), f4(T["v6vlm:clatr_score"]), f4(tg), f4(T["v6vlm:cap_F"]),
               pc(b["sif_rate_b80"]), pc(b["sif_frac_b80"]), pc(M(list(iv.values()))), pc(T["esdf:coll_any"]), pc(T["esdf:coll_static_any"]), pc(T["esdf:coll_dyn_any"])]
        info = dict(n_eval=T["n_eval"], box_n=b["n"], vis_n=len(iv), esdf_n=T.get("esdf:n"))
        links = [D("score", "parts"), f"{R}/tmp/r931/ev/etss300_v6@tag"]
    elif a.set == "tru":   # = camera_generation/pipelines/trupt/make_ptworld.py st_table 의 한 행 (keep = trackh01)
        keep = th01(); lb = lab()
        c = json.load(open(f"{R}/tmp/trupt/rescore_etss300/v6vlm__{lb}@vlm.json"))[f"{lb}@vlm"]
        pcf = [r for r in csv.DictReader(open(f"{R}/tmp/r931/ev/tru_etss300@tag/preds_pcf.csv")) if r["filename"][5:-len("_transforms_ref.")] in keep]
        B = [r for r in csv.DictReader(open(D("boxsif", "rows.csv"))) if r["arm"] == lb and r["name"] in keep]
        Ms = [r for r in json.load(open(D("meshsif", "sifmesh", "chunk_all.json")))["rows"] if r["arm"] == f"{lb}@vlm" and r["name"] in keep]
        V = [v for n, v in inview_mean("ET_Abox_ss300").items() if n in keep]
        cc, ns = [], []
        for m in ("esdf", "mesh"):
            X = [x for x in csv.DictReader(open(D("score", "tru", "scene_vlm", f"coll_{m}", "per_entry.csv"))) if not x.get("error") and x["arm"] == f"{lb}@vlm" and x["entry"] in keep]
            ns.append(len(X)); cc += [M([float(x["coll_any"]) for x in X]), M([float(float(x["coll_static_frac"]) > 0) for x in X]), M([float(float(x["coll_dyn_frac"]) > 0) for x in X])]
        H = ["model", "n", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF rate", "SiF frac", "SiF visible", "SiF mesh rate", "SiF mesh frac", "SiF mesh visible",
             "ESDF all", "ESDF static", "ESDF dyn", "mesh all", "mesh static", "mesh dyn"]
        row = ["E.T. CineSync A+OBB (scene-scale, ep300 last)", str(c["n"]), f4(c["clatr/fcd"]), f4(c["clatr/coverage"]), f4(c["clatr/clatr_score"]),
               f4(M([float(r["captions/score"]) for r in pcf])), f4(c["captions/fscore"]), pc(M([float(x["sif_rate_b80"]) for x in B])), pc(M([float(x["sif_frac_b80"]) for x in B])),
               pc(M(V)), pc(M([float(x["sif_rate_b80"]) for x in Ms])), pc(M([float(x["sif_frac_b80"]) for x in Ms])),
               pc(M([float(x["sif_visible_mesh"]) for x in Ms if "sif_visible_mesh" in x])), *map(pc, cc)]
        info = dict(clatr=c["n"], tag=len(pcf), box=len(B), mesh=len(Ms), vis=len(V), esdf=ns[0], mesh_coll=ns[1])
        links = [D("score", "parts"), f"{R}/tmp/trupt/rescore_etss300", f"{R}/tmp/r931/ev/tru_etss300@tag"]
    else:   # = sotagap rows_new 한 행
        m = list(json.load(open(D("clatr.json"))).values())[0]
        b = [x for x in csv.DictReader(open(D("boxsif", "rows.csv"))) if x["arm"] == ARM]
        c = [x for x in csv.DictReader(open(D("scene", "coll_esdf", "per_entry.csv"))) if not x.get("error") and x["arm"] == ARM]
        iv = inview_mean(ARM); nm = f"{SETX[a.set]['pre']}{a.tagx.strip('_')}_{ARM}"
        tg = json.load(open(f"{R}/tmp/r931/clatr/tag__{nm}@tag.json"))[f"{nm}@tag"]["clatr/clatr_score"]
        H = ["model", "FD", "Coverage", "CLaTr", "CLaTr_tag", "F1", "SiF rate", "SiF fraction", "SiF visible", "ESDF all", "ESDF static", "ESDF dyn"]
        row = ["E.T. CineSync A+OBB (scene-scale, ep300 last)", f4(m.get("clatr/fcd")), f4(m.get("clatr/coverage")), f4(m.get("clatr/clatr_score")), f4(tg), f4(m.get("captions/fscore")),
               pc(M([float(x["sif_rate_b80"]) for x in b])), pc(M([float(x["sif_frac_b80"]) for x in b])), pc(M(list(iv.values()))),
               pc(M([float(x["coll_any"]) for x in c])), pc(M([float(x["coll_static_frac"]) > 0 for x in c])), pc(M([float(x["coll_dyn_frac"]) > 0 for x in c]))]
        info = dict(n=m.get("n"), sif_n=len(b), coll_n=len(c), inview_n=len(iv))
        links = [f"{R}/tmp/r931/ev/{nm}@tag"]
    name = {"v6": "v6test", "tru": "TRUMANS_trackh01_ptworld", "rc": "recam_x600_relab", "cs": "cinescene_x600_relabel2", "csx": "cinescene_x1050add", "csx2": "cinescene_x2100add", "rcx": "recam_x1050add", "rcx2": "recam_x2100add", "cxk": "camxtime_1k"}[a.set]
    out = f"{OUT}/{name}{a.tagx}_row_pct.csv"; assert not os.path.exists(out), out
    csv.writer(open(out, "w", newline="", encoding="utf-8")).writerows([H, row])
    cf = f"{OUT}/config.json"; cfg = json.load(open(cf)) if os.path.isfile(cf) else {}
    cfg[a.set + a.tagx] = dict(ckpt=CK, std=STD, scene_scale=f"S = <corpus>/dynpose/<v>/da3/{SCALE_DIR}/<k>.json (char·OBB ÷S, pred 이동 ×S)", n=info, row=out, script="camera_generation/pipelines/etss300/run.py")
    json.dump(cfg, open(cf, "w"), indent=1, ensure_ascii=False)
    nl = sum(unlink_tree(p) for p in links if os.path.isdir(p))
    log(f"table → {out} {json.dumps(info)} · 채점용 symlink {nl} 개 삭제"); print(",".join(H)); print(",".join(map(str, row)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True, choices=["v6", "tru", "rc", "cs", "csx", "rcx", "csx2", "rcx2", "cxk"]); ap.add_argument("--stage", required=True)
    ap.add_argument("--gpu", default="0"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--inv_chunks", type=int, default=3)
    ap.add_argument("--ref_eval_dir", default=""); ap.add_argument("--seg_list", default=""); ap.add_argument("--eval_root", default=""); ap.add_argument("--gendop_root", default="")   # [11-14 segswap] 바뀐 세그만 (비우면 예전 그대로)
    ap.add_argument("--seed", type=int, default=42)   # [11-14 segswap div] 생성 seed (기본 = 예전 그대로)
    ap.add_argument("--tagx", default="")   # [cs600] 예 _n600 (CineScene 541→600 재실행): 채점 폴더 <set>_n600 · tagclatr 접두사 · 표 이름. 생성물은 이어 씀
    a = ap.parse_args(); assert a.gpu in tuple(open("/data1/cympyc1785/LatentCamVid/tmp/gpuq/allowed").read().strip() or "0123") + ("",), "GPU allowed 밖"   # [11-13] 사용자 임시 허용 4·5 (tmp/gpuq/allowed)
    os.makedirs(D(), exist_ok=True)
    for st in a.stage.split(","):
        globals()[f"st_{st}"]()
    log(f"=== etss300 {a.set} {a.stage} DONE ===")
