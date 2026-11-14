"""(일회성 R984) CamxTime unseen 41 카메라 (tmp/r982/captions.tsv) 에 Ours · E.T. CineSync A · GenDoP CineSync · GenDoP release (+ GT · static) 를 돌리고 채점하면?
사용자 11-11 "CamxTime 은 SOTA 모델들 돌리는거까지 돌려놔줘". 흐름 = R651 (stage_corpus · stage_dense) + R977 (ours · _et_infer · gendop) + R653 (gendop 입력 · score 식)
+ R878 score (clatr_score_dir · scene_score esdf · box_sif) 를 이 코퍼스 경로로 부른다.
- 이름: 영상 = cxsNN (scene_NN, '_' 금지 규약), key = 그 영상 안 0.. (render_pred_depth_warp 가 int key 를 요구). key ↔ path eNNN 은 prompts 의 camxtime 필드.
- 좌표: graph world (= DA3 source frame0 = I). GT 경로 = r971 stage_label 과 같다: idx_t = rint(t·e/48), cams[idx] 의 위치 × k (k = source 궤적 최소제곱).
- track/box = graph dyn 앵커 node_track_world / node_box_axes_world (R651). free 그룹은 valid False · aim free (run_main_custom 규약).
- graph·eval_data 는 cxsNN 이름의 심볼릭 링크 루트 (<B>/graph, <B>/eval/eval_data/{recon_and_seg,seg_instances}) — 원본은 안 건드린다.
사용: python run.py corpus,depth,ours,ref,et,gdin,gdcs,tag,gdrel,score,table,warp   (GPU = CX_GPU)"""
import csv, glob, json, os, shutil, subprocess, sys, time
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; O = f"{R}/tmp/cxsota"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
PL, PV, PG = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("latentcam", "vista4d", "GenDoP"))
G = os.environ.get("CX_GPU", "0")
X = "/data1/cympyc1785/data/r971_camxtime"; B = f"{X}/sota"; COR = f"{B}/corpus"; GRAPH = f"{B}/graph"; EVR = f"{B}/eval"; ED = f"{EVR}/eval_data"
SEG = f"{COR}/seg_list_dynpose_test.txt"; CAP = f"{R}/tmp/r982/captions.tsv"; NF = 49
E = f"{LC}/eval_my/cxsota"; REF = f"{E}/ours_s42"; RES = f"{R}/results/20261111_camxtime_sota"
RUN = "results/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
DIRR = f"{R}/camera_generation/models/DIRECTOR/results"
CK_CS = f"{DS}/results/20261109_r937_gendop_v6only_scratch/text_rgbd_v6only_vlm_scratch_e100_r937/backup_ep0050/model.safetensors"
CK_REL = "/data1/cympyc1785/pipeline/GenDoP/checkpoints/text_rgbd.safetensors"
CLATR_V6VLM = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"
W3 = np.diag([1.0, -1.0, -1.0]); GL = np.diag([1.0, -1.0, -1.0, 1.0])
ARMS = [("Ours (T+S+G)", "ours_s42"), ("E.T. CineSync A (r938 ep279)", "etA"), ("GenDoP CineSync RGBD ep50", "gdcs"), ("GenDoP release RGBD (@VLM text — tag 태거 미사용)", "gdrel"),
        ("GT camera", "gt"), ("Static camera", "static")]
# [R990] tag 문장 release 두 arm — CX_TAG_ARMS=1 일 때만 labs() 에 들어간다 (미지정 = 예전 그대로). CX_ONLY = 쉼표 dir 목록이면 그 arm 만 채점.
ARMS_TAG = [("E.T. release cam0 (@tag text)", "etrel_tag"), ("GenDoP release RGBD (@tag text)", "gdrel_tag"),
            ("E.T. release cam0 (@tag871 text)", "etrel_tag871"), ("GenDoP release RGBD (@tag871 text)", "gdrel_tag871")]   # [R990b] R871 (2507 tag → VL concise) 판
TS = os.environ.get("CX_TAG_SFX", "")   # [R990b] tag 문장 판 접미사: "" = native (O/tag · text_tag · *_tag) / "871" = R871 (O/tag871 · text_tag871 · *_tag871)
SC = os.environ.get("CX_SCORE", f"{O}/score")   # [R990] 채점 폴더 (기본 = 예전 score)
TT = os.environ.get("CX_TABLE_TAG", "")          # [R990] 표 파일 접미사 (기본 = 예전 이름)


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True); open(f"{O}/run.out", "a").write(m + "\n")


def sh(tag, cmd, cwd=DS, env=None, gpu=True):
    log(f"start {tag}")
    e = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "OMP_NUM_THREADS": "4", **({"CUDA_VISIBLE_DEVICES": G} if gpu else {}), **(env or {})}
    rc = subprocess.call(cmd, cwd=cwd, env=e, stdout=open(f"{O}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT); log(f"{tag} rc={rc}")
    if rc:
        raise SystemExit(f"{tag} 실패 → {O}/logs/{tag}.log")


def vname(s):
    return f"cxs{int(s.split('_')[1]):02d}"


def rows():
    """captions.tsv → [(scene, video, key, row)] (scene 안 순서대로 key 0..)."""
    out, cnt = [], {}
    for r in csv.DictReader(open(CAP), delimiter="\t"):
        k = cnt.get(r["scene"], 0); cnt[r["scene"]] = k + 1; out.append((r["scene"], vname(r["scene"]), str(k), r))
    return out


def ent(v, k):
    return f"dynpose_{v}_{k}"


def corpus():
    import imageio.v3 as iio
    from PIL import Image
    sys.path.insert(0, f"{DS}/fit/bank"); import export_target_track as XT
    for d in (f"{COR}/dynpose", GRAPH, f"{ED}/recon_and_seg", f"{ED}/seg_instances"):
        os.makedirs(d, exist_ok=True)
    R_ = rows(); segs = []; meta = []; info = {}
    for s in sorted({r[0] for r in R_}, key=lambda x: int(x.split("_")[1])):
        v = vname(s)
        for src, dst in ((f"{X}/graph/{s}", f"{GRAPH}/{v}"), (f"{X}/eval/eval_data/recon_and_seg/{s}", f"{ED}/recon_and_seg/{v}"), (f"{X}/eval/eval_data/seg_instances/{s}", f"{ED}/seg_instances/{v}")):
            if not os.path.lexists(dst):
                os.symlink(src, dst)
        g = json.load(open(f"{X}/graph/{s}/scene_graph.json")); S = float(g["scale"]["S"])
        C = np.asarray(g["cameras"]["cam_c2w_world"], float); assert np.allclose(C[0], np.eye(4), atol=1e-5), s
        G0 = np.load(f"{X}/gt/{s}.npz")["cams"]; Pg = G0[:NF, :3, 3]; Pd = C[:, :3, 3]
        k = float((Pd * Pg).sum() / max((Pg * Pg).sum(), 1e-12))                                     # = r971 stage_label / stage_coll
        node = [n for n in g["nodes"] if n["id"].startswith("dyn")][0]; Twg = np.asarray(g["frames"]["T_wg"])
        tr = np.asarray(XT.node_track_world(node, Twg, NF), np.float32); bx = np.asarray(XT.node_box_axes_world(node, Twg, NF), np.float32)
        K = np.asarray(g["cameras"]["K"], float)[0].copy(); K[:2] *= 0.5                              # 1280x720 → 640x360 (R651)
        d = f"{COR}/dynpose/{v}/da3"; img = f"{COR}/dynpose/{v}/images_4"; os.makedirs(d, exist_ok=True); os.makedirs(img, exist_ok=True)
        if len(os.listdir(img)) != NF:
            fr = iio.imread(f"{ED}/recon_and_seg/{v}/video.mp4", plugin="FFMPEG"); assert len(fr) == NF
            for i, f in enumerate(fr):
                iio.imwrite(f"{img}/{i:05d}.png", np.asarray(Image.fromarray(f).resize((640, 360), Image.BICUBIC)))
        np.savez(f"{d}/pose.npz", extrinsics=np.linalg.inv(C)[:, :3, :4].astype(np.float32), intrinsics=np.repeat(K[None], NF, 0).astype(np.float32))
        mine = [r for r in R_ if r[0] == s]; keys = [r[2] for r in mine]; V = len(keys); tg = []; P = {}
        for _, _, key, r in mine:
            e = int(r["path"][1:]); idx = np.rint(np.arange(NF) * e / (NF - 1)).astype(int); Pt = G0[idx].copy(); Pt[:, :3, 3] *= k
            tg.append(Pt); oc = r["group"] == "oc"
            P[key] = {"frame_idx": [0, NF], "prompt_camera_with_scene_video": {"concise": r["text"]}, "variant_id": f"{node['id']}__{r['preset']}__cx{r['path']}",
                      "preset": r["preset"], "preset_raw": r["preset"], "aim": "look_at" if oc else "free", "anchor_label": node.get("label") or "person",
                      "caption_fields": {"target": node.get("label") or "person", "target_text": r["subject"] if oc else "", "motion": r["combo"]},
                      "camxtime": {"scene": s, "path": r["path"], "group": r["group"], "k": k, "S": S}, "source": f"CamxTime {s} camera path {r['path']} (R971/R982)"}
            segs.append(f"dynpose/{v}/{key}"); info[ent(v, key)] = dict(scene=s, path=r["path"], group=r["group"], preset=r["preset"], text=r["text"])
        tg = np.stack(tg); val = np.array([P[kk]["aim"] == "look_at" for kk in keys])
        np.savez(f"{d}/target_poses.npz", extrinsics=np.linalg.inv(tg).astype(np.float32), intrinsics=np.repeat(K[None, None], V, 0).repeat(NF, 1).astype(np.float32),
                 keys=np.array(keys), variant_id=np.array([P[kk]["variant_id"] for kk in keys]))
        for fn in ("target_track_oc.npz", "target_track.npz"):
            np.savez(f"{d}/{fn}", track_world=np.repeat(tr[None], V, 0), valid=val if fn.endswith("_oc.npz") else np.ones(V, bool), keys=np.array(keys), anchor_id=np.array([node["id"]] * V))
        for fn in ("subject_box_oc.npz", "subject_box.npz"):
            np.savez(f"{d}/{fn}", axes_world=np.repeat(bx[None], V, 0), valid=val if fn.endswith("_oc.npz") else np.ones(V, bool), keys=np.array(keys), anchor_id=np.array([node["id"]] * V))
        for fn in ("prompts.json", "prompts_cx.json"):
            json.dump(P, open(f"{d}/{fn}", "w"), ensure_ascii=False, indent=1)
        for sub in ("avg_scale_context_first_cam", "avg_scale"):
            os.makedirs(f"{d}/{sub}", exist_ok=True)
            for kk in keys:
                json.dump(S, open(f"{d}/{sub}/{kk}.json", "w"))
        meta.append([f"dynpose/{v}", 360, 640, NF]); log(f"corpus {s}→{v} k={k:.4f} S={S:.3f} keys {[(kk, P[kk]['camxtime']['path']) for kk in keys]}")
    with open(f"{COR}/meta_dynpose.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["chunk", "height", "width", "num_images"]); w.writerows(meta)
    for side in ("train", "test"):
        open(f"{COR}/seg_list_dynpose_{side}.txt", "w").write("\n".join(segs) + "\n")
    open(f"{O}/videos.txt", "w").write("\n".join(m[0].split("/")[1] for m in meta) + "\n")
    json.dump(info, open(f"{B}/entries.json", "w"), indent=1, ensure_ascii=False); log(f"corpus {len(segs)} segs, {len(meta)} videos")


def depth():
    for name, extra in (("depth_vid36x64.npz", []), ("dense_depth378.npz", ["--mode", "dense"])):
        sh(f"depth_{name[:5]}", [PV, "fit/bank/depth_vid_cache.py", "--corpus", COR, "--eval_data", f"{ED}/recon_and_seg", "--name", name, "--videos", f"{O}/videos.txt", "--workers", "4", *extra], gpu=False)


def ours():
    sets = [f"dl3dv_root={COR}", f"meta_csv={COR}/meta_dynpose.csv", f"train_seg_list={SEG}", f"test_seg_list={SEG}", "prompts_file=prompts_cx.json", "prompts_file_mix=null",
            "text_emb_cache_path=null", "text_emb_cache_mix_path=null", "depth_vid_dense_dir=null", "target_track_file=target_track_oc.npz", "subject_box_file=subject_box_oc.npz"]
    sh("ours", [PL, "scripts/eval_testset.py", "--run", RUN, "--ckpt", "last.pth", "--sample-seed", "42", "--gpu", G, "--out", REF, "--skip-clatr", *sum([["--set", s] for s in sets], [])],
       cwd=LC, env={"PYTHONPATH": f"{LC}:{LC}/main"}, gpu=False)


def names():
    return open(f"{REF}/test_valid.txt").read().split()


def write_pred(arm, n, c2w_cv):
    d = f"{E}/{arm}/test"; os.makedirs(d, exist_ok=True)
    js = json.load(open(f"{REF}/test/{n}_transforms_ref.json"))
    assert len(js["frames"]) == len(c2w_cv), (n, len(js["frames"]), len(c2w_cv))
    for fr, m in zip(js["frames"], c2w_cv @ GL):
        fr["transform_matrix"] = m.tolist()
    json.dump(js, open(f"{d}/{n}_transforms_pred.json", "w"))
    for sfx in ("_transforms_ref.json", "_caption.json"):
        shutil.copy(f"{REF}/test/{n}{sfx}", f"{d}/{n}{sfx}")


def ref_c2w(n):
    return np.array([x["transform_matrix"] for x in json.load(open(f"{REF}/test/{n}_transforms_ref.json"))["frames"]]) @ GL


def ref():
    """GT camera (pred = ref) · Static camera (49 프레임 전부 ref frame0)."""
    for arm in ("gt", "static"):
        for n in names():
            c = ref_c2w(n); write_pred(arm, n, c if arm == "gt" else np.repeat(c[:1], len(c), 0))
        open(f"{E}/{arm}/test_valid.txt", "w").write("\n".join(names()) + "\n")
    log("ref gt·static 작성")


def et():
    sh("et", [PG, "-u", __file__, "_et_infer"])


def _et_infer():   # = camera_generation/pipelines/r977/run.py _et_infer (E.T. CineSync A) 를 entry 루프로. free = char 0 (r938 A 규약, 원점 p0 = subject 중심)
    import torch
    sys.path.insert(0, f"{R}/camera_generation/models/DIRECTOR"); sys.path.insert(0, f"{DS}/exec")
    from run_director_vista import build_diffuser, build_char_feat, make_get_matrix
    from run_director_batch import load_clip, encode_captions
    ck = glob.glob(f"{DIRR}/et_v6only_staticA_scratch_e300_r938/*/checkpoints_r938/ep279-step119560-val0.01293.ckpt")[0]
    diffuser, config, device = build_diffuser(ck, "cuda", ["dataset/standardization=v6onlyvlm_A", "diffuser/network/module=ca_director"])
    nc = int(config.dataset.num_cams); std = {k: list(v) for k, v in config.dataset.standardization.items() if k.startswith(("norm_", "shift_"))}
    get_matrix = make_get_matrix(config).get_matrix; clip = load_clip(device)
    diffuser.guidance_weight, diffuser.num_steps = 1.4, 10
    for n in names():
        v, key = n[len("dynpose_"):].rsplit("_", 1); d = f"{COR}/dynpose/{v}/da3"
        tt = np.load(f"{d}/target_track_oc.npz", allow_pickle=True); i = [str(x) for x in tt["keys"]].index(key)
        p = tt["track_world"][i].astype(np.float64)[:nc]; p0 = p[0]
        ch = build_char_feat((((p - p0) @ W3.T) if bool(tt["valid"][i]) else np.zeros_like(p)).astype(np.float32), nc, std, device)
        text = json.load(open(f"{d}/prompts_cx.json"))[key]["prompt_camera_with_scene_video"]["concise"]
        seq, _ = encode_captions(clip, [text], device); diffuser.gen_seeds = [42]
        ref_ = torch.zeros((1, int(config.dataset.num_feats), nc), device=device)
        with torch.no_grad():
            _, gen = diffuser.sample(diffuser.ema.ema_model, ref_, [ch, seq], torch.ones((1, nc), device=device))
        pe = get_matrix(gen[0]).cpu().numpy()[:nc]
        cv = np.tile(np.eye(4), (nc, 1, 1)); cv[:, :3, :3] = np.einsum("ij,tjk->tik", W3, pe[:, :3, :3]); cv[:, :3, 3] = pe[:, :3, 3] @ W3.T + p0
        write_pred("etA", n, cv); print("et", n, np.round(cv[[0, -1], :3, 3], 3).tolist(), flush=True)
    open(f"{E}/etA/test_valid.txt", "w").write("\n".join(names()) + "\n")


def gdin():
    sh("gendop_inputs", [PG, "eval/dynpose_gendop_inputs.py", "--split", SEG, "--corpus", COR, "--eval_data", ED, "--out", f"{O}/gendop"], gpu=False)


def text_dir(tag, texts):
    """REF 를 본떠 caption 만 바꾼 eval 폴더 (GenDoP --text_from_eval_dir 용, r977 caption_dir 을 entry 여럿으로)."""
    d = f"{O}/text_{tag}/test"; os.makedirs(d, exist_ok=True)
    for n in names():
        js = json.load(open(f"{REF}/test/{n}_caption.json"))
        if texts is not None:
            for k_ in js:
                if isinstance(js[k_], str):
                    js[k_] = texts[n]
        json.dump(js, open(f"{d}/{n}_caption.json", "w"), ensure_ascii=False)
        shutil.copy(f"{REF}/test/{n}_transforms_ref.json", f"{d}/{n}_transforms_ref.json")
    return os.path.dirname(d)


def gendop(tag, ck, td):   # = tmp/r977 gendop() + tmp/r653 gendop() 인자 (letterbox · median · seed 0 · 30→49 gendop_slerp · keep_static · raw)
    go = f"{O}/gendop"
    sh(tag, [PG, "eval/gendop_release_infer.py", "--resume", ck, "--cond_mode", "depth+image+text", "--text_key", "Concise Interaction", "--root", f"{go}/text_motion",
             "--split", SEG, "--text_from_eval_dir", td, "--eval_dir_prefix", "dynpose", "--gen_root", f"{go}/rgbd", "--monst3r_sub", "rgbd", "--rgbd_fit", "letterbox",
             "--depth_norm", "median", "--seed", "0", "--out", f"{O}/pred_{tag}", "--overwrite"])
    sh(f"adapt_{tag}", [PG, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", f"{O}/pred_{tag}", "--ref_eval_dir", REF, "--out_dir", f"{E}/{tag}", "--prefix", "dynpose",
                        "--npz_kind", "latentcam", "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_scale_token",
                        "--no_rescale", "--keep_static"], gpu=False)


def gdcs():
    gendop("gdcs", CK_CS, text_dir("vlm", None))


TAG_PORT = os.environ.get("CX_TAG_PORT", "22014")


def tag():
    """GenDoP release 용 tag 문장 = exec/native_captions.py --model pipeline --pose_source corpus (R787·R525 pipe 와 같은 태거, Qwen3-VL Movement)."""
    sh("tag", [PG, "exec/native_captions.py", "--model", "pipeline", "--pose_source", "corpus", "--corpus", COR, "--split", SEG, "--out", f"{O}/tag",
               "--api_base", f"http://127.0.0.1:{TAG_PORT}/v1", "--workers", "8", "--prefix", "dynpose"], gpu=False, env={"OMP_NUM_THREADS": "1"})


def gdrel():
    if os.environ.get("CX_GDREL_TEXT", "vlm") == "vlm":   # [11-11] tag 태거용 Qwen3-VL 서버를 못 띄움 (GPU 4·7 를 다른 작업이 점유, 30B 에 ~70 GB 필요) → VLM 문장
        return gendop("gdrel", CK_REL, text_dir("vlm", None))
    T = {}
    for n in names():
        f = f"{O}/tag{TS}/test/{n}_caption.json"
        T[n] = json.load(open(f))["Concise Interaction"] if os.path.isfile(f) else None
    miss = [n for n, t in T.items() if not t]
    assert not miss, f"tag 문장 없음 {len(miss)}: {miss[:5]}"
    json.dump(T, open(f"{O}/tag_texts.json", "w"), indent=1, ensure_ascii=False)
    gendop(os.environ.get("CX_GDREL_NAME", "gdrel"), CK_REL, text_dir(f"tag{TS}", T))   # [R990] 새 이름 (gdrel_tag) 로 — 기본 gdrel = 예전 그대로


def etrel():   # [R990] E.T. release (DIRECTOR ca-mixed-e449) cam0 · raw · tag 문장 = camera_generation/pipelines/r970/run.py etrel 과 같은 인자·변환
    nm = f"etrel_tag{TS}"; td = f"{O}/text_tag{TS}"; assert os.path.isdir(f"{td}/test"), "tag,gdrel (CX_GDREL_TEXT=tag) 먼저"
    sh(nm, [PG, "-u", "exec/run_director_batch.py", "--split", SEG, "--cloud_root", GRAPH, "--text_dir", td, "--corpus", COR, "--prefix", "dynpose",
                     "--track_file", "target_track.npz", "--seed", "42", "--et_frame", "cam0", "--scale_mode", "raw", "--out", f"{O}/pred_{nm}"])
    n_ = 0
    for n in names():
        v, k = n[len("dynpose_"):].rsplit("_", 1); z = f"{O}/pred_{nm}/director__{v}__{k}.npz"
        if not os.path.isfile(z):
            continue
        write_pred(nm, n, np.asarray(np.load(z, allow_pickle=True)["c2w"], dtype=np.float64) @ GL); n_ += 1   # npz c2w = GL → write_pred 가 CV 를 받는다. caption = REF (VLM) 그대로 = CLaTr(VLM) 채점이 다른 arm 과 같은 문장
    open(f"{E}/{nm}/test_valid.txt", "w").write("\n".join(n for n in names() if os.path.isfile(f"{E}/{nm}/test/{n}_transforms_pred.json")) + "\n"); log(f"{nm} {n_}")


# ------------------------------------------------------------------ score
def labs():
    arms = ARMS + (ARMS_TAG if os.environ.get("CX_TAG_ARMS") == "1" else [])
    only = [x for x in os.environ.get("CX_ONLY", "").split(",") if x]
    return [(lab, d) for lab, d in arms if (not only or d in only) and (os.path.isfile(f"{E}/{d}/test_valid.txt") or glob.glob(f"{E}/{d}/test/*_transforms_pred.json"))]


def lb(d):   # scene_score · box_sif 는 'gt' 라벨을 예약어로 쓴다
    return "gtcam" if d == "gt" else d


def score():
    os.makedirs(f"{SC}", exist_ok=True)
    for _, d in labs():   # gendop adapt 는 test_valid 를 안 쓸 수 있다
        if not os.path.isfile(f"{E}/{d}/test_valid.txt"):
            open(f"{E}/{d}/test_valid.txt", "w").write("\n".join(sorted(os.path.basename(f)[:-len("_transforms_pred.json")] for f in glob.glob(f"{E}/{d}/test/*_transforms_pred.json"))) + "\n")
    for _, d in labs():   # CLaTr (v6vlm 채점기, r878 clatr 단계와 같은 명령)
        oj = f"{SC}/clatr_{d}.json"
        if not os.path.isfile(oj):
            sh(f"clatr_{d}", [PL, "scripts/eval/clatr_score_dir.py", f"{d}={E}/{d}", "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force", "--out_json", oj],
               cwd=LC, env={"PYTHONPATH": ".:main"})
    if True:   # scene_score 는 arm 별 증분 (pkl) — 새 arm 만 잰다. 충돌 esdf (r878 scene 단계, 캐시 없음 → scene 마다 굽기) — SiF 렌더는 안 함 (box SiF 사용)
        sh("scene", [PV, "-u", "eval/scene_score.py", *sum([["--arm", f"{lb(d)}={E}/{d}"] for _, d in labs()], []), "--out", f"{SC}/scene", "--graph_root", GRAPH,
                     "--eval_data", EVR, "--corpus", COR, "--prompts_name", "prompts_cx.json", "--ref_eval_dir", REF, "--coll", "esdf", "--sif", "", "--workers", "4"], env={"OMP_NUM_THREADS": "8"})
    oc = [n for n in names() if json.load(open(f"{B}/entries.json"))[n]["group"] == "oc"]
    open(f"{SC}/entries_oc.txt", "w").write("\n".join(oc) + "\n")
    open(f"{SC}/arms.txt", "w").write("".join(f"{lb(d)}={E}/{d}\n" for _, d in labs()))
    if os.path.isdir(f"{SC}/boxsif"):
        shutil.rmtree(f"{SC}/boxsif")
    sh("boxsif", [PV, "-u", "eval/box_sif.py", "--arms_file", f"{SC}/arms.txt", "--entries", f"{SC}/entries_oc.txt", "--ref_eval_dir", REF, "--corpus", COR,
                  "--prompts_name", "prompts_cx.json", "--out", f"{SC}/boxsif", "--workers", "8", "--no_gt"], gpu=False)


def traj_err(d):
    """R653 score 와 같은 식: ADE/S · FDE/S · 끝 회전 (S = avg_scale_context_first_cam)."""
    A = {}
    for n in names():
        f = f"{E}/{d}/test/{n}_transforms_pred.json"
        if not os.path.isfile(f):
            continue
        P = np.array([x["transform_matrix"] for x in json.load(open(f))["frames"]]) @ GL; Rf = ref_c2w(n)
        v, key = n[len("dynpose_"):].rsplit("_", 1); S = json.load(open(f"{COR}/dynpose/{v}/da3/avg_scale_context_first_cam/{key}.json"))
        A[n] = [np.linalg.norm(P[:, :3, 3] - Rf[:, :3, 3], axis=1).mean() / S, np.linalg.norm(P[-1, :3, 3] - Rf[-1, :3, 3]) / S,
                np.degrees(np.arccos(np.clip((np.trace(P[-1, :3, :3].T @ Rf[-1, :3, :3]) - 1) / 2, -1, 1))),
                np.mean(np.degrees(np.arccos(np.clip((np.einsum("tij,tij->t", P[:, :3, :3], Rf[:, :3, :3]) - 1) / 2, -1, 1))))]
    return A


def table():
    info = json.load(open(f"{B}/entries.json")); os.makedirs(RES, exist_ok=True)
    coll = [x for x in csv.DictReader(open(f"{SC}/scene/coll_esdf/per_entry.csv")) if not x.get("error")] if os.path.isfile(f"{SC}/scene/coll_esdf/per_entry.csv") else []
    box = list(csv.DictReader(open(f"{SC}/boxsif/rows.csv"))) if os.path.isfile(f"{SC}/boxsif/rows.csv") else []
    out, per = [], []
    for lab, d in labs():
        r = {"model": lab, "eval_dir": f"{E}/{d}"}
        f = f"{SC}/clatr_{d}.json"
        if os.path.isfile(f):
            m = list(json.load(open(f)).values())[0]
            r |= {"FD (n=41, 참고)": m.get("clatr/fcd"), "Coverage (참고)": m.get("clatr/coverage"), "CLaTr": m.get("clatr/clatr_score"), "F1": m.get("captions/fscore")}
        A = traj_err(d)
        for grp in ("all", "oc", "free"):
            sel = [v for n, v in A.items() if grp == "all" or info[n]["group"] == grp]
            if sel:
                sel = np.array(sel); r |= {f"ADE/S [{grp}]": sel[:, 0].mean(), f"FDE/S [{grp}]": sel[:, 1].mean(), f"end_rot° [{grp}]": sel[:, 2].mean(), f"mean_rot° [{grp}]": sel[:, 3].mean()}
        b = [x for x in box if x["arm"] == lb(d)]
        if b:
            r |= {"SiF_rate_b80 % [oc]": 100 * np.mean([float(x["sif_rate_b80"]) for x in b]), "SiF_fraction_b80 % [oc]": 100 * np.mean([float(x["sif_frac_b80"]) for x in b]), "SiF n": len(b)}
        c = [x for x in coll if x["arm"] == lb(d)]
        if c:
            r |= {"esdf_any %": 100 * np.mean([float(x["coll_any"]) for x in c]), "esdf_static %": 100 * np.mean([float(x["coll_static_frac"]) > 0 for x in c]),
                  "esdf_dyn %": 100 * np.mean([float(x["coll_dyn_frac"]) > 0 for x in c]), "coll n": len(c)}
        r["n"] = len(A); out.append(r)
        for n, v in A.items():
            cc = next((x for x in c if x["entry"] == n), {}); bb = next((x for x in b if x["entry"] == n), {})
            per.append(dict(model=lab, entry=n, **info[n], ade_S=v[0], fde_S=v[1], end_rot=v[2], esdf_any=cc.get("coll_any"), esdf_static=cc.get("coll_static_frac"), esdf_dyn=cc.get("coll_dyn_frac"),
                            sif_frac_b80=bb.get("sif_frac_b80"), sif_rate_b80=bb.get("sif_rate_b80")))
    keys = list(dict.fromkeys(k for r in out for k in r))
    with open(f"{RES}/camxtime_sota{TT}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) and ("%" in k or "°" in k) else f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    with open(f"{RES}/camxtime_sota_per_entry{TT}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(per[0])); w.writeheader(); w.writerows(per)
    json.dump(dict(set="CamxTime unseen 41 cameras / 26 scenes (tmp/r982/captions.tsv, R971 label_v5 + R982 VLM text)", corpus=COR, graph=GRAPH, eval_data=EVR, gt=f"{X}/gt",
                   arms={lab: f"{E}/{d}" for lab, d in labs()}, ours=f"{RUN} last.pth seed 42 VLM text (prompts_cx.json)",
                   et=f"E.T. CineSync A r938 ep279 std v6onlyvlm_A, seed 42, guidance 1.4 · 10 steps, char = W(p-p0) oc / 0 free, raw inverse",
                   gendop_cinesync=f"{CK_CS} (VLM text)", gendop_release=f"{CK_REL} (VLM text — SOTA 표의 @tag text 와 다름: tag 태거 LLM 서버를 GPU 부족으로 못 띄움)",
                   gendop_infer="depth+image+text · letterbox · median depth · seed 0 · 30→49 gendop_slerp · keep_static · no_rescale (raw)",
                   clatr_ckpt=CLATR_V6VLM, clatr_std="dynpose49_d200", collision="eval/scene_score.py --coll esdf (no esdf cache, graph = DA3 source recon)",
                   sif="eval/box_sif.py b80 (oc entries only, target_track_oc/subject_box_oc)", traj="ADE/S·FDE/S·end_rot (R653 score 식, S = scene graph points_first_cam)",
                   gt_alignment="GT path e: idx_t = rint(t*e/48) of CamxTime GT cams (rel. camera_000), translation × k (k = LSQ of DA3 vs GT source path, r971 stage_label)",
                   caveat="FD / Coverage are distribution metrics — unreliable at n=41"), open(f"{RES}/config{TT}.json", "w"), indent=1, ensure_ascii=False)
    log(f"table → {RES}/camxtime_sota{TT}.csv")


WARP_PICK = os.environ.get("CX_WARP", "")   # 쉼표로 entry 이름 (비우면 config 기본)


def warp():
    info = json.load(open(f"{B}/entries.json")); pick = [x for x in WARP_PICK.split(",") if x]
    cols = [("Ours", "ours_s42"), ("E.T. CineSync A", "etA"), ("GenDoP CineSync", "gdcs"), ("GenDoP", "gdrel")]
    od = f"{RES}/warp"; os.makedirs(od, exist_ok=True)
    for n in pick:
        v, key = n[len("dynpose_"):].rsplit("_", 1)
        sh(f"warp_{n}", [PV, "viz/render_pred_depth_warp.py", "--video", v, "--entries", key, *sum([["--eval_dir", f"{c}={E}/{d}"] for c, d in cols], []), "--corpus_root", COR,
                         "--name_prefix", "dynpose", "--cloud_root", GRAPH, "--eval_data", EVR, "--cloud_source", "memory", "--no_reel",
                         "--footer", f"{info[n]['scene']} {info[n]['path']} {info[n]['preset']} | {info[n]['text']}", "--out_dir", od])
    json.dump(dict(entries={n: info[n] for n in pick}, cols=cols, note="GT 열 포함 (render_pred_depth_warp 기본) · memory cloud"), open(f"{od}/config.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    os.makedirs(f"{O}/logs", exist_ok=True)
    for st in sys.argv[1].split(","):
        log(f"===== {st}"); globals()[st]()
