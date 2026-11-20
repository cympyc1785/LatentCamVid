"""(gdv54 일회성) 이 코드가 답하는 질문: GenDoP 영상판 CineSync scene-scale 재학습 (train54: 카메라 이동 ÷S_scene → max-normalize · log10 scale 토큰, depth raw, 50 ep, ep0049 = last)
으로 SOTA 표 "GenDoP 영상 CineSync" 행을 4 세트 (v6 test 6,027 · TRUMANS trackh01 10,914 GT=ptworld · ReCamMaster x600 relab · CineScene x600 relabel2) 에서 다시 만들면 얼마인가.
구조 = camera_generation/pipelines/etss300/run.py (E.T. 판) 와 같다. 추론만 GenDoP 영상판 경로 (tmp/r974 test_gen · sotagap gendop/gdv · r970 gdv) 를 그대로 태우고
① scale 토큰 사용 (--no_scale_token 안 씀, --scale_decode log10) ② adapter --scene_scale (unit traj × 10^s_pred × S_scene, --no_rescale) 만 바꾼다.
- v6 : gendop_release_infer (r820 text_motion·rgbd, text = r820 text_vlmfin, CLIP 캐시 = clip8x8_r945 기본 = depth raw) → adapt (ref = tmp/r974/ref_v6test) → r878 score · box_sif · tagclatr · inview 조각
- tru: 같은 추론 (split = truall_trackh01, text = Ours truall eval 캡션, rgbd = r820 _scene 을 tmp/gdv54/tru/gendop/rgbd 에 링크) → ref Ours truall → r878 · box_sif · mesh SiF · trupt ptworld rescore · tagclatr · inview
- rc/cs: sotagap gendop 식 (S['gendop'] 입력, text = ours_s42 캡션, rc 캐시 = sota_*_relab/clip8x8, cs 캐시 = tmp/gdv54/cs/clip8x8 새로 굽기) → eval_my/<tagn>/gdv54 → clatr · scene esdf · box_sif (oc_relab) · tagclatr · inview
표: results/20261113_gdv54_4set/<set>_row_pct.csv (+ config.json). 채점용 symlink 는 table 단계 끝에서 지운다.
[gdv57] --arm gdv57 = train57 (depth ÷S_scene, CLIP 캐시 clip8x8_depthss_r1004) v6 만, 작업 tmp/gdv57 · 표 results/20261113_gdv57_v6 (기본 --arm gdv54 = 위 그대로)
사용: python run.py --set v6|tru|rc|cs --stage prep|infer|score|meshsif|clatr|table --gpu N [--limit 30 = smoke: tmp/gdv54/<set>/smoke 로만 씀]"""
import argparse, csv, glob, importlib.util, json, os, subprocess, sys, time
import numpy as np

R = "/data1/cympyc1785/LatentCamVid"; L = f"{R}/tmp/gdv54"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
DL = "/data1/cympyc1785/data/DynPose-LBM"; C6 = f"{DL}/latentcam_dynpose_v6_full"
PG, PV, PL = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("GenDoP", "vista4d", "latentcam"))
CK = f"{DS}/results/20261112_gdscale_gendop_ss/text_rgbdvideo_v6only_vlm_ss_e50/ep0049/model.safetensors"   # train54 마지막 (50 ep, best_val = ep10 은 안 씀)
VC = f"{R}/camera_generation/pipelines/r945/video_cond.py"; CACHE0 = f"{DL}/gendop_dynpose_v6_full_vlm/clip8x8_r945"   # depth raw 캐시 (R945_DEPTH_SS 안 씀)
ARM = "gdv54"; LABEL = "GenDoP 영상 CineSync (scene-scale, ep50 last)"; INVL = "GenDoP_video_gdv54"
RUN_OURS = "20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
OURS_V6 = f"{LC}/eval_my/{RUN_OURS}__last__seed42__v6full_vlm"; OURS_TRU = f"{LC}/eval_my/{RUN_OURS}__last__seed42__truall_vlm"
W820 = f"{R}/tmp/r820/out"; REF_V6 = f"{R}/tmp/r974/ref_v6test"
SPLIT = {"v6": f"{C6}/seg_list_dynpose_test_v6.txt", "tru": f"{C6}/seg_list_dynpose_test_truall_trackh01.txt"}
TH01 = SPLIT["tru"]
CLATR_V6VLM = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"
OUT = f"{R}/results/20261113_gdv54_4set"
SETX = {"rc": dict(out="/data1/cympyc1785/data/r998_rc_first49_x600", variant="relab", prompts="prompts_vlm_relab.json", api="http://127.0.0.1:22011/v1", pre="rx6r"),
        "cs": dict(out="/data1/cympyc1785/data/cs_first49_x600", variant="", prompts="prompts_vlm.json", api="http://127.0.0.1:22013/v1", pre="cs6")}
SETX.update({"csx": dict(SETX["cs"], out="/data1/cympyc1785/data/cs_first49_x1000_add", pre="csx"),   # [R1030] 확장분 세트 (새 장면 450) — cs 와 같은 규약, 폴더만 새로
             "rcx": dict(SETX["rc"], out="/data1/cympyc1785/data/rc_first49_x1050_add", pre="rcx")})
SETX["csx2"] = dict(SETX["cs"], out="/data1/cympyc1785/data/cs_first49_x2100_add", pre="csx2")
SETX["rcx2"] = dict(SETX["rc"], out="/data1/cympyc1785/data/rc_first49_x2100_all", pre="rcx2")
SETX["cxk"] = dict(SETX["rc"], out="/data1/cympyc1785/data/cx1k_first49", pre="cxk", api="http://127.0.0.1:22016/v1")   # [R1083] CamxTime 1k (pipelines/cx1k, rc relab 규약)   # [R1031] ReCam x2100 확장분 (1·2 차 다운로드 합본, 1050 세그)   # [R1031] 확장분 2 (x2100)
XBASE = {"csx": "cs", "rcx": "rc", "csx2": "cs", "rcx2": "rc", "cxk": "rc"}
bs = lambda s: XBASE.get(s, s)   # [R1030] 확장분 세트 → 원래 세트 규약
TRACK, BOX = "target_track_oc_relab.npz", "subject_box_oc_relab.npz"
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


def SG_():   # = camera_generation/pipelines/etss300/run.py SG_ (sotagap 모듈, 경로만 이 코퍼스)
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


def ev_dir():
    if a.limit:
        return D("smoke", "ev")
    return D("eval", ARM) if a.set in ("v6", "tru") else f"{SG_().S['E']}/{ARM}"


def gd(split, root, text_dir, gen_root, cache, ref, ss_root, pred, ev, seed="0", do=("infer", "adapt")):   # [ms5] seed·do 옵션 (기본 = 예전 그대로 seed 0, 추론+adapt)
    """GenDoP 영상판 추론 (sotagap gendop / r974 와 같은 인자 + --scale_decode log10) → adapter --scene_scale (--no_scale_token 안 씀)."""
    if "infer" in do:
      sh("infer", [PG, "-u", "eval/gendop_release_infer.py", "--resume", CK, "--cond_mode", "depth+image+text", "--text_key", "Concise Interaction", "--root", root,
                 "--split", split, "--text_from_eval_dir", text_dir, "--eval_dir_prefix", "dynpose", "--gen_root", gen_root, "--monst3r_sub", "rgbd", "--rgbd_fit", "letterbox",
                 "--depth_norm", "median", "--seed", str(seed), "--batch_size", "16", "--batch_eos_fallback", "--video_cond_r945", VC, "--scale_decode", "log10", "--out", pred],
       env={"R945_CLIP_CACHE": cache, "OMP_NUM_THREADS": "8"})
    if "adapt" in do:
      sh("adapt", [PG, "-u", "eval/gendop_preds_to_eval_dir.py", "--pred_dir", pred, "--ref_eval_dir", ref, "--out_dir", ev, "--prefix", "dynpose", "--npz_kind", "latentcam",
                 "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_rescale", "--keep_static",
                 "--scene_scale", "--scene_scale_root", ss_root], env={"CUDA_VISIBLE_DEVICES": ""})


def rmax_check(ev):   # smoke 판정: pred / GT 궤적 크기 비 (rel_anchor 뒤 이동 최대 노름)
    rs = []
    for f in sorted(glob.glob(f"{ev}/test/*_transforms_pred.json")):
        P = np.array([x["transform_matrix"] for x in json.load(open(f))["frames"]]); G = np.array([x["transform_matrix"] for x in json.load(open(f.replace("_pred.json", "_ref.json")))["frames"]])
        rp = np.linalg.norm(P[:, :3, 3] - P[:1, :3, 3], axis=1).max(); rg = np.linalg.norm(G[:, :3, 3] - G[:1, :3, 3], axis=1).max()
        if rg > 1e-6:
            rs.append(rp / rg)
    rs = np.array(rs)
    log(f"smoke rmax pred/GT n={len(rs)} median {np.median(rs):.4f} p25 {np.percentile(rs, 25):.4f} p75 {np.percentile(rs, 75):.4f} min {rs.min():.4f} max {rs.max():.4f} · 0 이동 pred {int((rs < 1e-6).sum())}")


# ------------------------------------------------------------------ stages
def st_prep():   # CPU: inview 조각 · TRUMANS oc∩trackh01 entries · TRUMANS rgbd 링크 (r820 _scene 재사용)
    if a.set == "v6":
        split_ents(open(f"{R}/tmp/r948/ent_inv_all.txt").read().split(), a.inv_chunks, "prep")
    elif a.set == "tru":
        k = th01(); ents = [e for e in open(f"{R}/tmp/r970/entries_oc_truall.txt").read().split() if e in k]
        os.makedirs(D(), exist_ok=True); open(D("ents_oc_th01.txt"), "w").write("\n".join(ents) + "\n"); split_ents(ents, a.inv_chunks, "prep")
        n = 0
        for l in open(TH01):
            if l.strip():
                _, v, i = l.strip().split("/"); q = D("gendop", "rgbd", v, i, "rgbd")
                if not os.path.lexists(q):
                    os.makedirs(os.path.dirname(q), exist_ok=True); os.symlink(f"{W820}/gendop/rgbd/_scene/{v}", q); n += 1
        log(f"prep rgbd 링크 {n} (→ {W820}/gendop/rgbd/_scene)")


def st_infer():
    pred = a.pred_dir or (D("smoke", "pred") if a.limit else (D0("pred") if a.tagx else D("pred")))   # [11-14 segswap] --pred_dir   # [cs600] --tagx 면 원래 pred 폴더 (gendop_release_infer 가 있는 것은 건너뜀)
    if a.set in ("v6", "tru"):
        split = SPLIT[a.set]
        if a.limit:
            os.makedirs(D("smoke"), exist_ok=True); s = D("smoke", "split.txt")
            open(s, "w").write("".join([l for l in open(split) if l.strip()][: a.limit])); split = s
        ref = REF_V6 if a.set == "v6" else OURS_TRU
        gd(split, f"{W820}/gendop/text_motion", f"{W820}/text_vlmfin" if a.set == "v6" else OURS_TRU, f"{W820}/gendop/rgbd" if a.set == "v6" else D("gendop", "rgbd"),
           CACHE0, ref, f"{C6}/dynpose", pred, ev_dir())
        log(f"infer test_valid {write_valid(ev_dir(), th01() if a.set == 'tru' else None)}")
    else:
        SG = SG_(); split = SG.SEG()
        if bs(a.set) == "cs":   # cs 는 영상판 CLIP 캐시가 없다 → sotagap clip() 과 같은 명령으로 새 폴더에 (depth raw)
            cache = D0("clip8x8") if a.tagx else D("clip8x8"); vf = D("videos.txt"); open(vf, "w").write("\n".join(SG.videos()) + "\n")
            if len(glob.glob(f"{cache}/*.npz")) < len(SG.videos()):
                sh("clip", [PG, f"{R}/camera_generation/pipelines/r945/cache_clip.py", a.gpu, "0", "1", "custom", f"{SG.EVR()}/eval_data/recon_and_seg", vf, cache], env={"OMP_NUM_THREADS": "8"})
        else:
            cache = f"{SG.S['O']}/clip8x8"
        miss = [v for v in SG.videos() if not os.path.isfile(f"{cache}/{v}.npz")]; assert not miss, f"CLIP 캐시 없음 {len(miss)} {miss[:3]}"
        if a.limit:
            os.makedirs(D("smoke"), exist_ok=True); s = D("smoke", "split.txt"); open(s, "w").write("".join([l for l in open(split) if l.strip()][: a.limit])); split = s
        ev = ev_dir()
        gd(split, f"{SG.S['gendop']}/text_motion", SG.REF(), f"{SG.S['gendop']}/rgbd", cache, SG.REF(), f"{SG.COR()}/dynpose", pred, ev, seed=str(getattr(a, "seed", 0)))   # [11-14 segswap div] --seed (기본 0 = 예전)
        nv = write_valid(ev); log(f"infer {ARM}: {nv}/{len(SG.names())} → {ev}")
        if not a.limit:
            split_ents([n for n in oc_names(SG) if os.path.isfile(f"{ev}/test/{n}_transforms_pred.json")], a.inv_chunks, "infer")
    if a.limit:
        rmax_check(ev_dir())


def lab():
    return {"v6": ARM, "tru": f"{ARM}_truall"}.get(a.set, ARM)


def st_score():
    g = a.gpu; ev = ev_dir()
    if a.set in ("v6", "tru"):
        tru = a.set == "tru"
        sh("score", [PV, "-u", "camera_generation/pipelines/r878/run.py", "score", "--tag", f"{ARM}_{a.set}", "--arms", f"{lab()}@vlm={ev}", "--score_work", D("score"), "--res", D("res"),
                     "--stages", "split,scene,table" if tru else "split,clatr,scene,table", "--ckpts", "v6vlm", "--sif", "0", "--mesh", "1" if tru else "0", "--clatr_full", "0",
                     "--coll", "esdf", "--gpu", g, "--scene_workers", "8" if tru else "6"], cwd=R)
        af = D("arms_box.txt"); open(af, "w").write(f"{lab()}{'' if tru else '@vlm'}={ev}\n")
        sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", af, "--entries", D("ents_oc_th01.txt") if tru else f"{R}/tmp/r891/entries_oc_v6test.txt",
                      "--out", D("boxsif"), "--workers", "16"])
        if not tru:
            sh("tagclatr", [PL, "tagclatr.py", "--arms", f"{ARM}_v6={ev}", "--texts", "tag", "--gpu", g], cwd=f"{R}/tmp/r931")
        return
    SG = SG_(); os.makedirs(D(), exist_ok=True)
    if not os.path.isfile(D("clatr.json")):
        sh("clatr", [PL, "scripts/eval/clatr_score_dir.py", f"{ARM}={ev}", "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force", "--out_json", D("clatr.json")],
           cwd=LC, env={"PYTHONPATH": ".:main"})
    sh("scene", [PV, "-u", "eval/scene_score.py", "--arm", f"{ARM}={ev}", "--out", D("scene"), "--graph_root", SG.GRAPH(), "--eval_data", SG.EVR(), "--corpus", SG.COR(),
                 "--prompts_name", SG.S["prompts"], "--ref_eval_dir", SG.REF(), "--coll", "esdf", "--sif", "", "--workers", "4"], env={"OMP_NUM_THREADS": "8"})
    ents = D("ents_oc.txt"); open(ents, "w").write("\n".join(oc_names(SG)) + "\n"); open(D("arms_box.txt"), "w").write(f"{ARM}={ev}\n")
    sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", D("arms_box.txt"), "--entries", ents, "--ref_eval_dir", SG.REF(), "--corpus", SG.COR(), "--prompts_name", SG.S["prompts"],
                  "--track_file", TRACK, "--box_file", BOX, "--out", D("boxsif"), "--workers", "8", "--no_gt"])
    sh("tagclatr", [PL, "tagclatr.py", "--arms", f"{SETX[a.set]['pre']}{a.tagx.strip('_')}_{ARM}={ev}", "--texts", "tag", "--gpu", g, "--tag_dir", SG.tag_td()], cwd=f"{R}/tmp/r931")


def st_meshsif():   # tru 만: r994 meshvis 와 같은 인자 (oc∩trackh01 entries)
    assert a.set == "tru"
    sh("meshsif", [PV, "-u", "eval/scene_score.py", "--arm", f"{lab()}@vlm={ev_dir()}", "--out", D("meshsif"), "--mesh_meta_recon", "1", "--graph_root", f"{DS}/out_trumans",
                   "--eval_data", "/data1/cympyc1785/data/TRUMANS-Lite", "--corpus", C6, "--prompts_name", "prompts_vlmfin.json", "--ref_eval_dir", OURS_TRU, "--coll", "", "--sif", "mesh",
                   "--entries", D("ents_oc_th01.txt"), "--workers", "8"], env={"OMP_NUM_THREADS": "8"})


def st_clatr():   # tru 만: camera_generation/pipelines/trupt/make_ptworld.py st_rescore (ARMS 에 이 arm 주입, tag _gdv54) + tagclatr (r990 tagtext_tru)
    assert a.set == "tru"
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    MP = _load("mkpt", f"{R}/camera_generation/pipelines/trupt/make_ptworld.py"); MP.ARMS = {**MP.ARMS, lab(): (ev_dir(), "score")}
    log("start rescore (trupt, tag _gdv54)")
    MP.st_rescore(argparse.Namespace(arms=lab(), tag=f"_{ARM}", limit=0, seg_list=TH01)); log("rescore done")
    sh("tagclatr", [PL, "tagclatr.py", "--arms", f"tru_{ARM}={ev_dir()}", "--texts", "tag", "--gpu", a.gpu, "--tag_dir", f"{R}/tmp/r990/tagtext_tru"], cwd=f"{R}/tmp/r931")


def inview_mean(label):
    rows = [r for f in sorted(glob.glob(D("inv", "c*", "rows.csv")) + glob.glob(D("inview", "rows.csv"))) for r in csv.DictReader(open(f))]   # [R1059] gdclip tag 판 inview job 은 <work>/v6/inview/rows.csv 하나
    if not any(r["arm"] == label for r in rows) and any(r["arm"] == ARM for r in rows):   # [R1084] gdclip ep50 inview job 은 arm 이름 (gdclip) 으로 저장 — 라벨 행이 없을 때만 (다른 arm 은 그대로)
        label = ARM
    return {r["name"]: float(r["inview_mean"]) for r in rows if r["arm"] == label and r["inview_mean"] not in ("", "None", "nan")}


f4 = lambda x: "-" if x in (None, "", "-") else f"{float(x):.4f}"
pc = lambda x: "-" if x in (None, "", "-") else f"{100 * float(x):.2f}"
M = lambda xs: float(np.mean(xs)) if len(xs) else None


def lookat_names():   # [gdv57] v6 test 중 GT aim == look_at (C6/dynpose/<v>/da3/prompts_vlmfin.json)
    out, P = set(), {}
    for l in open(SPLIT["v6"]):
        if l.strip():
            _, v, k = l.strip().split("/")
            if v not in P:
                P[v] = json.load(open(f"{C6}/dynpose/{v}/da3/prompts_vlmfin.json"))
            if P[v][k].get("aim") == "look_at":
                out.add(f"dynpose_{v}_{k}")
    return out


def unlink_tree(root):
    n = 0
    for dp, dn, fn in os.walk(root):
        for f in fn + dn:
            p = os.path.join(dp, f)
            if os.path.islink(p):
                os.unlink(p); n += 1
    return n


def st_table():   # = camera_generation/pipelines/etss300/run.py st_table (이름만 gdv54)
    os.makedirs(OUT, exist_ok=True); info = {}; ev = ev_dir()
    if a.set == "v6":
        T = [r for r in csv.DictReader(open(D("res", "table.tsv")), delimiter="\t") if r["part"] == "v6" and r["arm"] == ARM][0]
        b = json.load(open(D("boxsif", "summary.json")))["summary"][f"{ARM}@vlm"]["v6"]
        ta = globals().get("TAGARM", ARM)   # [R1059] 미지정 = 예전 그대로 (ARM)
        tg = json.load(open(f"{R}/tmp/r931/clatr/tag__{ta}_v6@tag.json"))[f"{ta}_v6@tag"]["clatr/clatr_score"]; iv = inview_mean(INVL)
        H = ["model", "n", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF rate", "SiF frac", "SiF visible", "ESDF all", "ESDF static", "ESDF dyn"]
        row = [LABEL, T["n_eval"], f4(T["v6vlm:fcd"]), f4(T["v6vlm:coverage"]), f4(T["v6vlm:clatr_score"]), f4(tg), f4(T["v6vlm:cap_F"]),
               pc(b["sif_rate_b80"]), pc(b["sif_frac_b80"]), pc(M(list(iv.values()))), pc(T["esdf:coll_any"]), pc(T["esdf:coll_static_any"]), pc(T["esdf:coll_dyn_any"])]
        info = dict(n_eval=T["n_eval"], box_n=b["n"], vis_n=len(iv), esdf_n=T.get("esdf:n"))
        links = [D("score", "parts"), f"{R}/tmp/r931/ev/{ARM}_v6@tag"]
        if ARM != "gdv54":   # [gdv57] SiF visible 을 GT aim==look_at 부분집합으로도 (v6 da3/prompts_vlmfin.json aim) + train54 행과 나란히 (기본 gdv54 = 예전 그대로)
            la = lookat_names(); iv_la = [v for k, v in iv.items() if k in la]
            H.append("SiF visible look_at"); row.append(pc(M(iv_la))); info.update(vis_lookat_n=len(iv_la))
            iv54 = {}
            for f in sorted(glob.glob(f"{L54}/v6/inv/c*/rows.csv")):
                iv54.update({r["name"]: float(r["inview_mean"]) for r in csv.DictReader(open(f)) if r["arm"] == "GenDoP_video_gdv54" and r["inview_mean"] not in ("", "None", "nan")})
            r54 = list(csv.reader(open(f"{R}/results/20261113_gdv54_4set/v6test_row_pct.csv")))[1] + [pc(M([v for k, v in iv54.items() if k in la]))]
            info.update(gdv54_vis_n=len(iv54), gdv54_vis_lookat_n=len([k for k in iv54 if k in la]))
            os.makedirs(OUT, exist_ok=True)
            csv.writer(open(f"{OUT}/v6test_compare_gdv54_vs_{ARM}.csv", "w", newline="", encoding="utf-8")).writerows([H, r54, row])
    elif a.set == "tru":
        keep = th01(); lb = lab()
        c = json.load(open(f"{R}/tmp/trupt/rescore_{ARM}/v6vlm__{lb}@vlm.json"))[f"{lb}@vlm"]
        pcf = [r for r in csv.DictReader(open(f"{R}/tmp/r931/ev/tru_{ARM}@tag/preds_pcf.csv")) if r["filename"][5:-len("_transforms_ref.")] in keep]
        B = [r for r in csv.DictReader(open(D("boxsif", "rows.csv"))) if r["arm"] == lb and r["name"] in keep]
        Ms = [r for r in json.load(open(D("meshsif", "sifmesh", "chunk_all.json")))["rows"] if r["arm"] == f"{lb}@vlm" and r["name"] in keep]
        V = [v for n, v in inview_mean(INVL).items() if n in keep]
        cc, ns = [], []
        for m in ("esdf", "mesh"):
            X = [x for x in csv.DictReader(open(D("score", "tru", "scene_vlm", f"coll_{m}", "per_entry.csv"))) if not x.get("error") and x["arm"] == f"{lb}@vlm" and x["entry"] in keep]
            ns.append(len(X)); cc += [M([float(x["coll_any"]) for x in X]), M([float(float(x["coll_static_frac"]) > 0) for x in X]), M([float(float(x["coll_dyn_frac"]) > 0) for x in X])]
        H = ["model", "n", "FD", "Coverage", "CLaTr", "CLaTr-Tag", "F1", "SiF rate", "SiF frac", "SiF visible", "SiF mesh rate", "SiF mesh frac", "SiF mesh visible",
             "ESDF all", "ESDF static", "ESDF dyn", "mesh all", "mesh static", "mesh dyn"]
        row = [LABEL, str(c["n"]), f4(c["clatr/fcd"]), f4(c["clatr/coverage"]), f4(c["clatr/clatr_score"]),
               f4(M([float(r["captions/score"]) for r in pcf])), f4(c["captions/fscore"]), pc(M([float(x["sif_rate_b80"]) for x in B])), pc(M([float(x["sif_frac_b80"]) for x in B])),
               pc(M(V)), pc(M([float(x["sif_rate_b80"]) for x in Ms])), pc(M([float(x["sif_frac_b80"]) for x in Ms])),
               pc(M([float(x["sif_visible_mesh"]) for x in Ms if "sif_visible_mesh" in x])), *map(pc, cc)]
        info = dict(clatr=c["n"], tag=len(pcf), box=len(B), mesh=len(Ms), vis=len(V), esdf=ns[0], mesh_coll=ns[1])
        links = [D("score", "parts"), f"{R}/tmp/trupt/rescore_{ARM}", f"{R}/tmp/r931/ev/tru_{ARM}@tag"]
    else:
        m = list(json.load(open(D("clatr.json"))).values())[0]
        b = [x for x in csv.DictReader(open(D("boxsif", "rows.csv"))) if x["arm"] == ARM]
        c = [x for x in csv.DictReader(open(D("scene", "coll_esdf", "per_entry.csv"))) if not x.get("error") and x["arm"] == ARM]
        iv = inview_mean(ARM); nm = f"{SETX[a.set]['pre']}{a.tagx.strip('_')}_{ARM}"
        tg = json.load(open(f"{R}/tmp/r931/clatr/tag__{nm}@tag.json"))[f"{nm}@tag"]["clatr/clatr_score"]
        H = ["model", "FD", "Coverage", "CLaTr", "CLaTr_tag", "F1", "SiF rate", "SiF fraction", "SiF visible", "ESDF all", "ESDF static", "ESDF dyn"]
        row = [LABEL, f4(m.get("clatr/fcd")), f4(m.get("clatr/coverage")), f4(m.get("clatr/clatr_score")), f4(tg), f4(m.get("captions/fscore")),
               pc(M([float(x["sif_rate_b80"]) for x in b])), pc(M([float(x["sif_frac_b80"]) for x in b])), pc(M(list(iv.values()))),
               pc(M([float(x["coll_any"]) for x in c])), pc(M([float(x["coll_static_frac"]) > 0 for x in c])), pc(M([float(x["coll_dyn_frac"]) > 0 for x in c]))]
        info = dict(n=m.get("n"), sif_n=len(b), coll_n=len(c), inview_n=len(iv))
        links = [f"{R}/tmp/r931/ev/{nm}@tag"]
    name = {"v6": "v6test", "tru": "TRUMANS_trackh01_ptworld", "rc": "recam_x600_relab", "cs": "cinescene_x600_relabel2", "csx": "cinescene_x1050add", "csx2": "cinescene_x2100add", "rcx": "recam_x1050add", "rcx2": "recam_x2100add", "cxk": "camxtime_1k"}[a.set]
    out = f"{OUT}/{name}{a.tagx}_row_pct.csv"; assert not os.path.exists(out), out
    csv.writer(open(out, "w", newline="", encoding="utf-8")).writerows([H, row])
    cf = f"{OUT}/config.json"; cfg = json.load(open(cf)) if os.path.isfile(cf) else {}
    cfg[a.set + a.tagx] = dict(ckpt=CK, eval_dir=ev, scale="scale 토큰 사용 (log10 디코드) · adapter --scene_scale: unit traj × 10^s_pred × S_scene (avg_scale_context_first_cam), --no_rescale --keep_static",
                      video_cond=f"camera_generation/pipelines/r945/video_cond.py, CLIP 8x8 캐시 {CACHE0}", n=info, row=out, script="camera_generation/pipelines/gdv54/run.py", arm=ARM)
    json.dump(cfg, open(cf, "w"), indent=1, ensure_ascii=False)
    nl = sum(unlink_tree(p) for p in links if os.path.isdir(p))
    log(f"table → {out} {json.dumps(info)} · 채점용 symlink {nl} 개 삭제"); print(",".join(H)); print(",".join(map(str, row)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True, choices=["v6", "tru", "rc", "cs", "csx", "rcx", "csx2", "rcx2", "cxk"]); ap.add_argument("--stage", required=True)
    ap.add_argument("--gpu", default="0"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--inv_chunks", type=int, default=3)
    ap.add_argument("--arm", default="gdv54", choices=["gdv54", "gdv57", "gdclip"])   # [gdv57] train57 (depth ÷S_scene CLIP 캐시) — ckpt·캐시·라벨·작업 폴더·표 폴더만 바꿈, 기본 = gdv54 그대로
    ap.add_argument("--ref_eval_dir", default=""); ap.add_argument("--seg_list", default=""); ap.add_argument("--eval_root", default=""); ap.add_argument("--gendop_root", default="")   # [11-14 segswap] 바뀐 세그만 (비우면 예전 그대로)
    ap.add_argument("--pred_dir", default="")   # [11-14 segswap] GenDoP 영상 npz 출력 폴더 (비우면 예전 그대로)
    ap.add_argument("--seed", type=int, default=0)   # [11-14 segswap div] 생성 seed (기본 = 예전 그대로)
    ap.add_argument("--tagx", default="")   # [cs600] 예 _n600 (CineScene 541→600 재실행): 채점 폴더 <set>_n600 · tagclatr 접두사 · 표 이름. 생성물은 이어 씀
    a = ap.parse_args(); assert a.gpu in tuple(open("/data1/cympyc1785/LatentCamVid/tmp/gpuq/allowed").read().strip() or "0123") + ("",), "GPU allowed 밖"   # [11-13] 사용자 임시 허용 4·5 (tmp/gpuq/allowed)
    L54 = L
    if a.arm == "gdv57":   # train57: camera_generation/pipelines/gdscale/train_video_dss.sh (R945_CLIP_CACHE = clip8x8_depthss_r1004), 나머지 학습 인자는 train54 와 같다
        assert a.set == "v6", "gdv57 은 v6 비교만 (사용자 지시)"
        CK = f"{DS}/results/20261112_gdscale_gendop_ss/text_rgbdvideo_v6only_vlm_ss_dss_e50/ep0049/model.safetensors"
        CACHE0 = f"{DL}/gendop_dynpose_v6_full_vlm/clip8x8_depthss_r1004"
        ARM = "gdv57"; LABEL = "GenDoP 영상 CineSync (scene-scale, depth ÷S, ep50 last)"; INVL = "GenDoP_video_gdv57"
        L = f"{R}/tmp/gdv57"; OUT = f"{R}/results/20261113_gdv57_v6"
    if a.arm == "gdclip":   # [R1041] R1032 GenDoP 영상 + CLIP 공동학습 (13 프레임 · query 15 · CLIP 은 모델 안, 프레임 캐시 입력) — ckpt·env·라벨·작업 폴더·표 폴더만 바꿈
        assert a.set == "v6", "gdclip 은 v6 test 만"
        CK = os.environ.get("GDCLIP_CK") or f"{DS}/results/20261112_gdscale_gendop_ss/text_rgbdvideo_v6only_vlm_ss_clipft_f13q15_e50/ep0049/model.safetensors"
        os.environ.update(R1032_E2E="1", R945_T="13", R945_Q="15")
        ARM = "gdclip"; LABEL = "GenDoP 영상 CineSync + CLIP 공동학습 (R1032, ep50 last)"; INVL = "GenDoP_video_clipft"
        L = f"{R}/tmp/gdclip"; OUT = f"{R}/results/20261119_gdclip_v6"
        if os.environ.get("GDCLIP_TAG"):   # [11-19] 중간 ckpt 평가 (예 ep05 = best_val · ep30) 를 작업·표 폴더·라벨을 나눠서 — 없으면 예전 그대로 (ep50 last)
            tg = os.environ["GDCLIP_TAG"]; L += f"_{tg}"; OUT += f"_{tg}"; LABEL = LABEL.replace("ep50 last", tg)
            TAGARM = f"{ARM}_{tg}"; INVL = f"{ARM}_{tg}"   # [R1059] tag CLaTr (r931 gdclip_<tag>_v6) · SiF visible (inview job arm 이름) 이 tag 이름으로 저장돼 있다
    os.makedirs(D(), exist_ok=True)
    for st in a.stage.split(","):
        globals()[f"st_{st}"]()
    log(f"=== {ARM} {a.set} {a.stage}{' smoke' if a.limit else ''} DONE ===")
