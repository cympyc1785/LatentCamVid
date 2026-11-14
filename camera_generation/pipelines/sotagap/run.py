"""(일회성 11-12 sota-gaps) ReCamMaster unseen (R651 n100, 300 세그) 를 현재 SOTA 행 전부로 다시 · CamxTime 에 E.T. A+OBB · GenDoP 영상 CS ep50 추가 → 같은 열로 채점하면?
사용자 11-12 "우리 v6, TRUMANS, recammaster, camxtime 중 SOTA 비교 안 돌아간 거 있으면 돌리고 채점하고".
흐름 = camera_generation/pipelines/cxsota/run.py (ours · ref · _et_infer · gendop · tag · etrel · score · table) 를 --set 으로 경로만 바꿔 부른다 + A+OBB (tmp/r965 build_tmAbox 식 12ch) · 영상판 (tmp/r985 --video_cond_r945).
- rc : 코퍼스 /data1/cympyc1785/data/r651_rc_first49_n100 (R651/R653) — 문장 = prompts_v2.json (R653 과 같은 v2 문장, 모든 arm 공통). 새 파일 = target_track_oc / subject_box_oc (aim look_at 만 valid) · depth_vid36x64.npz.
- cx : 코퍼스 /data1/cympyc1785/data/r971_camxtime/sota (cxsota) — 새 arm 두 개만 (etAbox · gdv), 채점 폴더도 새로 (기존 score 안 건드림).
사용: python run.py --set rc --stage prep,ours,ref,etA,etAbox,clip,gdcs,gdv,tag,etrel,gdrel,score,tagclatr,table   (GPU 는 단계마다 0~3 중 여유 큰 장 자동)"""
import argparse, csv, glob, json, os, shutil, subprocess, sys, time
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"; O0 = f"{R}/tmp/sotagap"
PL, PV, PG = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("latentcam", "vista4d", "GenDoP"))
RUN = "results/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
DIRR = f"{R}/camera_generation/models/DIRECTOR/results"
CK_CS = f"{DS}/results/20261109_r937_gendop_v6only_scratch/text_rgbd_v6only_vlm_scratch_e100_r937/backup_ep0050/model.safetensors"
CK_V = f"{DS}/results/20261110_r945_gendop_v6only_video_scratch/text_rgbdvideo_v6only_vlm_scratch_e100_r945/backup_ep0050/model.safetensors"
CK_REL = "/data1/cympyc1785/pipeline/GenDoP/checkpoints/text_rgbd.safetensors"
CLATR_V6VLM = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"
W3 = np.diag([1.0, -1.0, -1.0]); GL = np.diag([1.0, -1.0, -1.0, 1.0])
SETS = {
    "rc": dict(B="/data1/cympyc1785/data/r651_rc_first49_n100", E=f"{LC}/eval_my/sotagap_rc", O=f"{O0}/rc", prompts="prompts_v2.json",
               gendop=f"/data1/cympyc1785/data/r651_rc_first49_n100/work/gendop", text_vlm=None, tag_dir=None, res=f"{R}/results/20261112_recam_sota"),
    "cx": dict(B="/data1/cympyc1785/data/r971_camxtime/sota", E=f"{LC}/eval_my/cxsota", O=f"{O0}/cx", prompts="prompts_cx.json",
               gendop=f"{R}/tmp/cxsota/gendop", text_vlm=f"{R}/tmp/cxsota/text_vlm", tag_dir=f"{R}/tmp/cxsota/text_tag", res=f"{R}/results/20261111_camxtime_sota"),
}
a = None; S = None


def P(k):
    return S[k]


def COR(): return f"{S['B']}/corpus"
def GRAPH(): return f"{S['B']}/graph"
def EVR(): return f"{S['B']}/eval"
def SEG(): return S.get("seg") or f"{COR()}/seg_list_dynpose_test.txt"   # [11-14 segswap] S["seg"] = 바뀐 세그만 (없으면 예전 그대로)
def REF(): return S.get("ref") or f"{S['E']}/ours_s42"   # [11-14 segswap] S["ref"] = 새 세그 Ours eval (없으면 예전 그대로)


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + f"[{a.set}] " + m; print(m, flush=True); open(f"{O0}/run.out", "a").write(m + "\n")


def gpu(need_mb):
    """0~3 중 남은 메모리가 need_mb 이상인 장 (가장 여유 큰 것). 없으면 1 분마다 다시 본다 (카드 공유 — 다른 작업 대기)."""
    if a.gpu:
        return a.gpu
    while True:
        q = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"]).decode().split("\n")
        free = sorted(((int(t) - int(u), i.strip()) for i, u, t in (l.split(",") for l in q if l.strip()) if i.strip() in "0123"), reverse=True)
        if free and free[0][0] >= need_mb:
            return free[0][1]
        log(f"GPU 대기 (need {need_mb} MB, free {free})"); time.sleep(60)


def sh(tag, cmd, cwd=DS, env=None, g=None):
    log(f"start {tag}" + (f" GPU {g}" if g is not None else ""))
    e = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "OMP_NUM_THREADS": "4", **({"CUDA_VISIBLE_DEVICES": g} if g is not None else {"CUDA_VISIBLE_DEVICES": ""}), **(env or {})}
    rc = subprocess.call(cmd, cwd=cwd, env=e, stdout=open(f"{S['O']}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT); log(f"{tag} rc={rc}")
    if rc:
        raise SystemExit(f"{tag} 실패 → {S['O']}/logs/{tag}.log")


def names():
    return open(f"{REF()}/test_valid.txt").read().split()


def prompts(v):
    return json.load(open(f"{COR()}/dynpose/{v}/da3/{S['prompts']}"))


def write_pred(arm, n, c2w_cv):   # = cxsota write_pred
    d = f"{S['E']}/{arm}/test"; os.makedirs(d, exist_ok=True)
    js = json.load(open(f"{REF()}/test/{n}_transforms_ref.json")); assert len(js["frames"]) == len(c2w_cv), n
    for fr, m in zip(js["frames"], c2w_cv @ GL):
        fr["transform_matrix"] = m.tolist()
    json.dump(js, open(f"{d}/{n}_transforms_pred.json", "w"))
    for sfx in ("_transforms_ref.json", "_caption.json"):
        shutil.copy(f"{REF()}/test/{n}{sfx}", f"{d}/{n}{sfx}")


def ref_c2w(n):
    return np.array([x["transform_matrix"] for x in json.load(open(f"{REF()}/test/{n}_transforms_ref.json"))["frames"]]) @ GL


def videos():
    return sorted({l.split("/")[1] for l in open(SEG()) if l.strip()})


# ------------------------------------------------------------------ rc 준비
def prep():
    """rc: target_track_oc · subject_box_oc (aim look_at 만 valid, 원 파일은 안 건드림) · depth_vid36x64 (cxsota depth 와 같은 명령)."""
    assert a.set == "rc"
    open(f"{S['O']}/videos.txt", "w").write("\n".join(videos()) + "\n"); nv = 0
    for v in videos():
        d = f"{COR()}/dynpose/{v}/da3"; pp = prompts(v)
        for src, dst, key in (("target_track.npz", "target_track_oc.npz", "track_world"), ("subject_box.npz", "subject_box_oc.npz", "axes_world")):
            if os.path.exists(f"{d}/{dst}"):
                continue
            z = np.load(f"{d}/{src}", allow_pickle=True); ks = [str(x) for x in z["keys"]]
            val = np.array([bool(z["valid"][i]) and pp[k]["aim"] == "look_at" for i, k in enumerate(ks)])
            np.savez(f"{d}/{dst}", **{key: z[key], "valid": val, "keys": z["keys"], "anchor_id": z["anchor_id"]}); nv += int(dst.startswith("target")) * int(val.sum())
    log(f"prep oc npz (valid {nv})")
    if not all(os.path.isfile(f"{COR()}/dynpose/{v}/da3/depth_vid36x64.npz") for v in videos()):
        sh("depth_vid", [PV, "fit/bank/depth_vid_cache.py", "--corpus", COR(), "--eval_data", f"{EVR()}/eval_data/recon_and_seg", "--name", "depth_vid36x64.npz",
                         "--videos", f"{S['O']}/videos.txt", "--workers", "4"])


def ours():
    assert a.set == "rc"
    g = gpu(12000)   # umT5 는 CPU (EVAL_T5_DEVICE=cpu, R852) — 카드 공유라 22 GB 를 못 얹는다
    sets = [f"dl3dv_root={COR()}", f"meta_csv={COR()}/meta_dynpose.csv", f"train_seg_list={SEG()}", f"test_seg_list={SEG()}", f"prompts_file={S['prompts']}", "prompts_file_mix=null",
            "text_emb_cache_path=null", "text_emb_cache_mix_path=null", "depth_vid_dense_dir=null", "target_track_file=target_track_oc.npz", "subject_box_file=subject_box_oc.npz"]
    sh("ours", [PL, "scripts/eval_testset.py", "--run", RUN, "--ckpt", "last.pth", "--sample-seed", "42", "--gpu", g, "--out", REF(), "--skip-clatr", *sum([["--set", s] for s in sets], [])],
       cwd=LC, env={"PYTHONPATH": f"{LC}:{LC}/main", "EVAL_T5_DEVICE": "cpu", "OMP_NUM_THREADS": "16", "CUDA_VISIBLE_DEVICES": ",".join("01234567")})   # eval_testset 이 --gpu 로 고른다 (cxsota ours 와 같음)


def ref():
    assert a.set == "rc"
    for arm in ("gt", "static"):
        for n in names():
            c = ref_c2w(n); write_pred(arm, n, c if arm == "gt" else np.repeat(c[:1], len(c), 0))
        open(f"{S['E']}/{arm}/test_valid.txt", "w").write("\n".join(names()) + "\n")
    log("ref gt·static")


# ------------------------------------------------------------------ E.T. CineSync A · A+OBB
def etA():
    sh("etA", [PG, "-u", __file__, "--set", a.set, "--stage", "_et_infer", "--et", "A"], g=gpu(8000))


def etAbox():
    sh("etAbox", [PG, "-u", __file__, "--set", a.set, "--stage", "_et_infer", "--et", "Abox"], g=gpu(8000))


def _et_infer():
    """= cxsota _et_infer (A: char = W(p-p0) oc / 0 free, raw +p0) · Abox = [그 3ch | cumsum(W·OBB 반축 9)] (tmp/r965 build_tmAbox · r944 prep_box 식, free 는 0)."""
    import torch
    sys.path.insert(0, f"{R}/camera_generation/models/DIRECTOR"); sys.path.insert(0, f"{DS}/exec")
    from run_director_vista import build_diffuser, build_char_feat, make_get_matrix
    from run_director_batch import load_clip, encode_captions
    box = a.et == "Abox"
    ck = glob.glob(f"{DIRR}/et_v6only_staticA_obb12_scratch_e300_r944/*/checkpoints_r938/ep279-step119560-val0.01124.ckpt" if box else
                   f"{DIRR}/et_v6only_staticA_scratch_e300_r938/*/checkpoints_r938/ep279-step119560-val0.01293.ckpt")[0]
    ov = ["dataset/standardization=v6onlyvlm_Abox" if box else "dataset/standardization=v6onlyvlm_A", "diffuser/network/module=ca_director"] + (["dataset.char.num_feats=12"] if box else [])
    diffuser, config, device = build_diffuser(ck, "cuda", ov)
    nc = int(config.dataset.num_cams); std = {k: list(v) for k, v in config.dataset.standardization.items() if k.startswith(("norm_", "shift_"))}
    get_matrix = make_get_matrix(config).get_matrix; clip = load_clip(device)
    diffuser.guidance_weight, diffuser.num_steps = 1.4, 10
    arm = "etAbox" if box else "etA"; cache = {}
    for n in names():
        v, key = n[len("dynpose_"):].rsplit("_", 1); d = f"{COR()}/dynpose/{v}/da3"
        if v not in cache:
            cache = {v: (np.load(f"{d}/target_track_oc.npz", allow_pickle=True), np.load(f"{d}/subject_box_oc.npz", allow_pickle=True), prompts(v))}
        tt, bb, pp = cache[v]; i = [str(x) for x in tt["keys"]].index(key); ok = bool(tt["valid"][i])
        p = tt["track_world"][i].astype(np.float64)[:nc]; p0 = p[0]
        c = (((p - p0) @ W3.T) if ok else np.zeros_like(p)).astype(np.float32)
        if box:
            j = [str(x) for x in bb["keys"]].index(key); bx = np.zeros((len(c), 9), np.float32)
            if ok and bool(bb["valid"][j]):
                bx = (bb["axes_world"][j].astype(np.float64)[:len(c)] @ W3.T).reshape(len(c), 9).astype(np.float32)
            c = np.concatenate([c, np.cumsum(bx, 0)], 1)
        ch = build_char_feat(c, nc, std, device)
        text = pp[key]["prompt_camera_with_scene_video"]["concise"]
        seq, _ = encode_captions(clip, [text], device); diffuser.gen_seeds = [42]
        ref_ = torch.zeros((1, int(config.dataset.num_feats), nc), device=device)
        with torch.no_grad():
            _, gen = diffuser.sample(diffuser.ema.ema_model, ref_, [ch, seq], torch.ones((1, nc), device=device))
        pe = get_matrix(gen[0]).cpu().numpy()[:nc]
        cv = np.tile(np.eye(4), (nc, 1, 1)); cv[:, :3, :3] = np.einsum("ij,tjk->tik", W3, pe[:, :3, :3]); cv[:, :3, 3] = pe[:, :3, 3] @ W3.T + p0
        write_pred(arm, n, cv); print(arm, n, np.round(cv[[0, -1], :3, 3], 3).tolist(), flush=True)
    open(f"{S['E']}/{arm}/test_valid.txt", "w").write("\n".join(names()) + "\n")


# ------------------------------------------------------------------ GenDoP
def text_dir(tag, texts):   # = cxsota text_dir
    d = f"{S['O']}/text_{tag}/test"; os.makedirs(d, exist_ok=True)
    for n in names():
        js = json.load(open(f"{REF()}/test/{n}_caption.json"))
        if texts is not None:
            for k_ in js:
                if isinstance(js[k_], str):
                    js[k_] = texts[n]
        json.dump(js, open(f"{d}/{n}_caption.json", "w"), ensure_ascii=False)
        shutil.copy(f"{REF()}/test/{n}_transforms_ref.json", f"{d}/{n}_transforms_ref.json")
    return os.path.dirname(d)


def gendop(tag, ck, td, extra=(), env=None):   # = cxsota gendop (letterbox · median · seed 0 · 30→49 gendop_slerp · keep_static · raw)
    go = S["gendop"]
    sh(tag, [PG, "eval/gendop_release_infer.py", "--resume", ck, "--cond_mode", "depth+image+text", "--text_key", "Concise Interaction", "--root", f"{go}/text_motion",
             "--split", SEG(), "--text_from_eval_dir", td, "--eval_dir_prefix", "dynpose", "--gen_root", f"{go}/rgbd", "--monst3r_sub", "rgbd", "--rgbd_fit", "letterbox",
             "--depth_norm", "median", "--seed", "0", "--out", f"{S['O']}/pred_{tag}", "--overwrite", *extra], env=env, g=gpu(10000))
    sh(f"adapt_{tag}", [PG, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", f"{S['O']}/pred_{tag}", "--ref_eval_dir", REF(), "--out_dir", f"{S['E']}/{tag}", "--prefix", "dynpose",
                        "--npz_kind", "latentcam", "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_scale_token",
                        "--no_rescale", "--keep_static"])


def vlm_td():
    return S["text_vlm"] or text_dir("vlm", None)


def gdcs():
    assert a.set == "rc"; gendop("gdcs", CK_CS, vlm_td())


def clip():
    """GenDoP 영상판 조건 = CLIP 8x8 캐시 (camera_generation/pipelines/r945/cache_clip.py custom 분기) → <O>/clip8x8."""
    open(f"{S['O']}/videos.txt", "w").write("\n".join(videos()) + "\n")
    g = gpu(6000)   # cache_clip 이 argv[1] 로 CUDA_VISIBLE_DEVICES 를 덮는다 → 물리 번호 g 를 그대로 넘김
    sh("clip", [PG, f"{R}/camera_generation/pipelines/r945/cache_clip.py", g, "0", "1", "custom", f"{EVR()}/eval_data/recon_and_seg", f"{S['O']}/videos.txt", f"{S['O']}/clip8x8"],
       env={"OMP_NUM_THREADS": "8", "CUDA_VISIBLE_DEVICES": g})


def gdv():
    gendop("gdv", CK_V, vlm_td(), ("--batch_size", "16", "--batch_eos_fallback", "--video_cond_r945", f"{R}/camera_generation/pipelines/r945/video_cond.py"), env={"R945_CLIP_CACHE": f"{S['O']}/clip8x8"})


# ------------------------------------------------------------------ release @tag
def tag():
    assert a.set == "rc"
    sh("tag", [PG, "exec/native_captions.py", "--model", "pipeline", "--pose_source", "corpus", "--corpus", COR(), "--split", SEG(), "--out", f"{S['O']}/tag",
               "--api_base", f"http://127.0.0.1:{a.port}/v1", "--model_name", a.model_name, "--workers", "8", "--prefix", "dynpose"], env={"OMP_NUM_THREADS": "1"})
    T = {}
    for n in names():
        f = f"{S['O']}/tag/test/{n}_caption.json"; T[n] = json.load(open(f))["Concise Interaction"] if os.path.isfile(f) else None
    miss = [n for n, t in T.items() if not t]; assert not miss, f"tag 문장 없음 {len(miss)}: {miss[:5]}"
    json.dump(T, open(f"{S['O']}/tag_texts.json", "w"), indent=1, ensure_ascii=False); text_dir("tag", T); log(f"tag {len(T)}")


def tag_td():
    return S["tag_dir"] or f"{S['O']}/text_tag"


def gdrel():
    assert a.set == "rc"; gendop("gdrel_tag", CK_REL, tag_td())


def etrel():   # = cxsota etrel (E.T. release cam0 · raw · tag 문장, caption 채점 = REF)
    assert a.set == "rc"
    sh("etrel_tag", [PG, "-u", "exec/run_director_batch.py", "--split", SEG(), "--cloud_root", GRAPH(), "--text_dir", tag_td(), "--corpus", COR(), "--prefix", "dynpose",
                     "--track_file", "target_track.npz", "--seed", str(getattr(a, "seed", 42)), "--et_frame", "cam0", "--scale_mode", "raw", "--out", f"{S['O']}/pred_etrel_tag"], g=gpu(8000))   # [ms5x] a.seed 없으면 예전 그대로 42
    n_ = 0
    for n in names():
        v, k = n[len("dynpose_"):].rsplit("_", 1); z = f"{S['O']}/pred_etrel_tag/director__{v}__{k}.npz"
        if os.path.isfile(z):
            write_pred("etrel_tag", n, np.asarray(np.load(z, allow_pickle=True)["c2w"], dtype=np.float64) @ GL); n_ += 1
    open(f"{S['E']}/etrel_tag/test_valid.txt", "w").write("\n".join(n for n in names() if os.path.isfile(f"{S['E']}/etrel_tag/test/{n}_transforms_pred.json")) + "\n"); log(f"etrel_tag {n_}")


# ------------------------------------------------------------------ score
ARMS_RC = [("E.T. release", "etrel_tag"), ("E.T. CineSync A", "etA"), ("E.T. CineSync A+OBB", "etAbox"), ("GenDoP release", "gdrel_tag"), ("GenDoP CineSync ep50", "gdcs"),
           ("GenDoP 영상 CineSync ep50", "gdv"), ("Ours (T+S+G)", "ours_s42"), ("Static", "static"), ("GT", "gt")]
ARMS_CX = [("E.T. CineSync A+OBB", "etAbox"), ("GenDoP 영상 CineSync ep50", "gdv")]


def arms():
    L = ARMS_RC if a.set == "rc" else ARMS_CX
    return [(lab, d) for lab, d in L if os.path.isfile(f"{S['E']}/{d}/test_valid.txt") or glob.glob(f"{S['E']}/{d}/test/*_transforms_pred.json")]


def lb(d):
    return "gtcam" if d == "gt" else d


def oc_entries():
    f = f"{S['O']}/score/entries_oc.txt"
    if not os.path.isfile(f):
        oc = [n for n in names() if prompts(n[len("dynpose_"):].rsplit("_", 1)[0])[n.rsplit("_", 1)[1]]["aim"] == "look_at"]
        open(f, "w").write("\n".join(oc) + "\n")
    return f


def score():
    SC = f"{S['O']}/score"; os.makedirs(SC, exist_ok=True)
    for _, d in arms():
        if not os.path.isfile(f"{S['E']}/{d}/test_valid.txt"):
            open(f"{S['E']}/{d}/test_valid.txt", "w").write("\n".join(sorted(os.path.basename(f)[:-len("_transforms_pred.json")] for f in glob.glob(f"{S['E']}/{d}/test/*_transforms_pred.json"))) + "\n")
    for _, d in arms():   # CLaTr (v6vlm 채점기, REF caption)
        oj = f"{SC}/clatr_{d}.json"
        if not os.path.isfile(oj):
            sh(f"clatr_{d}", [PL, "scripts/eval/clatr_score_dir.py", f"{d}={S['E']}/{d}", "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force", "--out_json", oj],
               cwd=LC, env={"PYTHONPATH": ".:main"}, g=gpu(6000))
    sh("scene", [PV, "-u", "eval/scene_score.py", *sum([["--arm", f"{lb(d)}={S['E']}/{d}"] for _, d in arms()], []), "--out", f"{SC}/scene", "--graph_root", GRAPH(),
                 "--eval_data", EVR(), "--corpus", COR(), "--prompts_name", S["prompts"], "--ref_eval_dir", REF(), "--coll", "esdf", "--sif", "", "--workers", "4"],
       env={"OMP_NUM_THREADS": "8"}, g=gpu(6000))
    ents = oc_entries(); open(f"{SC}/arms.txt", "w").write("".join(f"{lb(d)}={S['E']}/{d}\n" for _, d in arms()))
    if os.path.isdir(f"{SC}/boxsif"):
        shutil.rmtree(f"{SC}/boxsif")
    sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", f"{SC}/arms.txt", "--entries", ents, "--ref_eval_dir", REF(), "--corpus", COR(),
                  "--prompts_name", S["prompts"], "--out", f"{SC}/boxsif", "--workers", "8", "--no_gt"])


def inview():
    SC = f"{S['O']}/score"; g = gpu(int(os.environ.get("INV_NEED", "14000")))   # memory cloud: lbm/cloud.py num_dynamic 묶음 계산 (11-12) 뒤 ~10 GB, 워커 1
    sh("inview", [PV, "-u", "eval/subject_inview.py", *sum([["--arm", f"{lb(d)}={S['E']}/{d}"] for _, d in arms()], []), "--ref_eval_dir", REF(), "--entries", oc_entries(),
                  "--out", f"{SC}/inview", "--gpu", g, "--workers", "1", "--threads", "4", "--graph_root", GRAPH(), "--eval_data", EVR(), "--corpus", COR(),
                  "--prompts_name", S["prompts"], "--cloud_source", "memory"], g=g)


def tagclatr():
    tag_dir = tag_td(); pre = "rc" if a.set == "rc" else "cx"
    sh("tagclatr", [PL, "tagclatr.py", "--arms", ",".join(f"{pre}_{d}={S['E']}/{d}" for _, d in arms()), "--texts", "tag", "--gpu", gpu(6000), "--tag_dir", tag_dir],
       cwd=f"{R}/tmp/r931")


def tru_tagclatr():
    """C) TRUMANS GenDoP 영상 CS ep50 CLaTr_tag (tru_* 와 같은 tag 폴더 tmp/r990/tagtext_tru)."""
    sh("tru_gdv_tagclatr", [PL, "tagclatr.py", "--arms", f"tru_gdv={R}/tmp/r970/eval/gdv_ev", "--texts", "tag", "--gpu", gpu(8000), "--tag_dir", f"{R}/tmp/r990/tagtext_tru"],
       cwd=f"{R}/tmp/r931")


# ------------------------------------------------------------------ table
def f4(x): return "-" if x in (None, "", "-") else f"{float(x):.4f}"
def p2(x): return "-" if x is None else f"{x:.2f}"


def ctag(name):
    f = f"{R}/tmp/r931/clatr/tag__{name}@tag.json"
    return f"{json.load(open(f))[name + '@tag']['clatr/clatr_score']:.4f}" if os.path.isfile(f) else "-"


def rows_new():
    SC = f"{S['O']}/score"; pre = "rc" if a.set == "rc" else "cx"
    coll = [x for x in csv.DictReader(open(f"{SC}/scene/coll_esdf/per_entry.csv")) if not x.get("error")] if os.path.isfile(f"{SC}/scene/coll_esdf/per_entry.csv") else []
    box = list(csv.DictReader(open(f"{SC}/boxsif/rows.csv"))) if os.path.isfile(f"{SC}/boxsif/rows.csv") else []
    inv = json.load(open(f"{SC}/inview/summary.json"))["summary"] if os.path.isfile(f"{SC}/inview/summary.json") else {}
    out = {}
    for lab, d in (ARMS_RC if a.set == "rc" else ARMS_CX):
        m = {}
        if os.path.isfile(f"{SC}/clatr_{d}.json"):
            m = list(json.load(open(f"{SC}/clatr_{d}.json")).values())[0]
        b = [x for x in box if x["arm"] == lb(d)]; c = [x for x in coll if x["arm"] == lb(d)]; iv = inv.get(lb(d), {}).get("inview_mean")
        out[lab] = [lab, f4(m.get("clatr/fcd")), f4(m.get("clatr/coverage")), f4(m.get("clatr/clatr_score")), ctag(f"{pre}_{d}"), f4(m.get("captions/fscore")),
                    p2(100 * np.mean([float(x["sif_rate_b80"]) for x in b])) if b else "-", p2(100 * np.mean([float(x["sif_frac_b80"]) for x in b])) if b else "-",
                    p2(100 * iv) if iv is not None else "-",
                    p2(100 * np.mean([float(x["coll_any"]) for x in c])) if c else "-", p2(100 * np.mean([float(x["coll_static_frac"]) > 0 for x in c])) if c else "-",
                    p2(100 * np.mean([float(x["coll_dyn_frac"]) > 0 for x in c])) if c else "-"]
        out[lab + "#n"] = dict(n=len(open(f"{S['E']}/{d}/test_valid.txt").read().split()) if os.path.isfile(f"{S['E']}/{d}/test_valid.txt") else 0, sif_n=len(b), coll_n=len(c),
                               inview_n=inv.get(lb(d), {}).get("n"))
    return out


H = ["model", "FD", "Coverage", "CLaTr", "CLaTr_tag", "F1", "SiF rate", "SiF fraction", "SiF visible", "ESDF all", "ESDF static", "ESDF dyn"]
ORDER = ["E.T. release", "E.T. CineSync A", "E.T. CineSync A+OBB", "GenDoP release", "GenDoP CineSync ep50", "GenDoP 영상 CineSync ep50", "Ours (T+S+G)", "Static", "GT"]


def table():
    os.makedirs(S["res"], exist_ok=True); new = rows_new()
    if a.set == "rc":
        out = f"{S['res']}/recam_sota_compare_pct.csv"; rows = [H] + [new[l] for l in ORDER]
    else:
        out = f"{S['res']}/camxtime_sota_compare_pct_v2.csv"
        old = {r["model"]: r for r in csv.DictReader(open(f"{S['res']}/camxtime_sota_compare_pct_tag.csv"))}; assert list(next(iter(old.values())).keys()) == H
        rows = [H] + [new[l] if l in new and l in dict(ARMS_CX) else [old[l][h] for h in H] for l in ORDER]
    csv.writer(open(out, "w", newline="", encoding="utf-8")).writerows(rows)
    json.dump({k: v for k, v in new.items() if k.endswith("#n")}, open(out.replace(".csv", "_n.json"), "w"), indent=1, ensure_ascii=False)
    if a.set == "rc":
        json.dump(dict(set="ReCamMaster unseen n100 (R651 corpus, 100 scenes × 3 targets = 300 segs, first 49 frames)", corpus=COR(), graph=GRAPH(), eval_data=EVR(), eval_root=S["E"],
                       text=f"{S['prompts']} (R651 v2 rule→preset sentences, all arms; REF caption = CLaTr/F1 text)", ours=f"{RUN} last.pth seed 42",
                       et_A="r938 ep279 std v6onlyvlm_A (char W(p-p0) oc / 0 free, guidance 1.4, 10 steps, seed 42, raw +p0)",
                       et_Abox="r944 ep279 std v6onlyvlm_Abox (12ch = A 3ch | cumsum(W·OBB half-axes 9), free 0)",
                       gendop_cs=CK_CS, gendop_video=f"{CK_V} (CLIP 8x8 cache {S['O']}/clip8x8, camera_generation/pipelines/r945/video_cond.py)", gendop_release=f"{CK_REL} @tag text",
                       et_release="DIRECTOR release ca-mixed cam0 raw @tag text", tag=f"exec/native_captions.py --model pipeline --pose_source corpus (LLM {a.model_name})",
                       clatr=CLATR_V6VLM, clatr_tag="camera_generation/pipelines/r931/tagclatr.py --tag_dir (R787 tag 채점기)", sif="eval/box_sif.py b80 (look_at entries)",
                       sif_visible="eval/subject_inview.py occlusion 1 · stride 4 · memory cloud", collision="eval/scene_score.py --coll esdf"),
                  open(f"{S['res']}/config.json", "w"), indent=1, ensure_ascii=False)
    log(f"table → {out}"); [print(",".join(r)) for r in rows]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True, choices=list(SETS)); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="")
    ap.add_argument("--et", default="A"); ap.add_argument("--port", default="22111"); ap.add_argument("--model_name", default="Qwen3-30B-A3B-Instruct-2507")
    a = ap.parse_args(); S = SETS[a.set]; os.makedirs(f"{S['O']}/logs", exist_ok=True); os.makedirs(f"{S['O']}/score", exist_ok=True)
    for st in a.stage.split(","):
        if st != "_et_infer":
            log(f"===== {st}")
        globals()[st]()
    if a.stage != "_et_infer":
        log(f"=== SOTAGAP {a.set} {a.stage} DONE ===")
