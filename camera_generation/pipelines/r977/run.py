"""(일회성 R977) soapbox track_orbit_right SOTA qualitative — Ours (T+S+G) · E.T. A · GenDoP CineSync · GenDoP release.
사용자 11-11 "ours, E.T. A, GenDoP cinesync, GenDoP 를 비교대상 … soapbox track orbit right … GenDoP 는 tag text, GenDoP cinesync 는 VLM text".
코퍼스 = latentcam_mtbkeep_r633cart (R633: subject = 카트 dyn_0, track/box 도 카트). 새 prompts 파일만 추가 (기존 파일 안 건드림).
- ours   : nd_TSG last.pth, seed 42, VLM 문체 문장
- et     : E.T. CineSync A (r938 ep279) — A 판 규약 (char = W(p − p0), 원점 p0) · CLIP seq · seed 42 · raw 역변환 c = [W R' | W t' + p0]
- gdcs   : GenDoP CineSync RGBD (r937 backup_ep0050), VLM 문장 · letterbox · median (r974 와 같은 인자)
- gdrel  : GenDoP release text_rgbd, tag 문장 · letterbox · median (r820/r960 SOTA 행과 같은 인자)
- warp   : render_pred_depth_warp (Source · 4 열)
사용: python run.py setup,ours,et,gdcs,gdrel,warp  (GPU = R977_GPU, 기본 7 — 추론만)"""
import json, os, shutil, subprocess, sys
import numpy as np
R = "/data1/cympyc1785/LatentCamVid"; O = f"{R}/tmp/r977"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
PL, PV, PG = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("latentcam", "vista4d", "GenDoP"))
G = os.environ.get("R977_GPU", "7")
C = "/data1/cympyc1785/data/Vista4D-Eval-Data/latentcam_mtbkeep_r633cart"; D = f"{C}/vista4d/soapbox/da3"; SEG = f"{O}/segs.txt"
E = f"{LC}/eval_my/r977"; REF = f"{E}/ours_s42"; NM = "vista4d_soapbox_0"
TEXT_VLM = "Follow the blue cart as it moves, with the camera tracking it and orbiting to the right to keep it centered."
TEXT_TAG = "The camera moves right while yawing left."
RUN = "results/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
DIRR = f"{R}/camera_generation/models/DIRECTOR/results"
GD = f"{DS}/results/20260921_d240_gendop_d234"; GD_SPLIT = "/data1/cympyc1785/data/Vista4D-Eval-Data/latentcam_d234/seg_list_d234_test.txt"
CK_CS = f"{DS}/results/20261109_r937_gendop_v6only_scratch/text_rgbd_v6only_vlm_scratch_e100_r937/backup_ep0050/model.safetensors"
CK_REL = "/data1/cympyc1785/pipeline/GenDoP/checkpoints/text_rgbd.safetensors"
OUT = f"{R}/results/20261111_soapbox_track_orbit_right_sota4"
W3 = np.diag([1.0, -1.0, -1.0]); GL = np.diag([1.0, -1.0, -1.0, 1.0])


def sh(tag, cmd, cwd=DS, env=None):
    rc = subprocess.call(cmd, cwd=cwd, env={**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", **(env or {})}, stdout=open(f"{O}/{tag}.log", "w"), stderr=subprocess.STDOUT)
    print(tag, "rc", rc, flush=True)
    if rc:
        raise SystemExit(f"{tag} 실패 → {O}/{tag}.log")


def setup():
    open(SEG, "w").write("vista4d/soapbox/0\n")
    P = json.load(open(f"{D}/prompts_r633.json")); P["0"]["prompt_camera_with_scene_video"] = {"concise": TEXT_VLM}
    json.dump(P, open(f"{D}/prompts_r977_vlm.json", "w"), ensure_ascii=False, indent=1)


TEXT_TORDI = "Follow the blue cart as it moves, with the camera tracking it, orbiting to the right and dollying in to keep it centered."


def ours_tordi():   # [11-11 17:4x] 사용자 "soapbox 우리 모델은 track orbit right dolly in 도"
    P = json.load(open(f"{D}/prompts_r977_vlm.json")); P["0"]["prompt_camera_with_scene_video"] = {"concise": TEXT_TORDI}
    json.dump(P, open(f"{D}/prompts_r977_tordi.json", "w"), ensure_ascii=False, indent=1)
    ours(pf="prompts_r977_tordi.json", out=f"{E}/ours_tordi_s42", tag="ours_tordi")


def ours(pf="prompts_r977_vlm.json", out=REF, tag="ours"):
    sets = [f"dl3dv_root={C}", f"meta_csv={C}/meta_vista4d.csv", f"train_seg_list={SEG}", f"test_seg_list={SEG}", f"prompts_file={pf}",
            "text_emb_cache_path=null", "depth_vid_dense_dir=null", "target_track_file=target_track.npz", "subject_box_file=subject_box.npz"]
    sh(tag, [PL, "scripts/eval_testset.py", "--run", RUN, "--ckpt", "last.pth", "--sample-seed", "42", "--gpu", G, "--out", out, "--skip-clatr",
                *sum([["--set", s] for s in sets], [])], cwd=LC, env={"OMP_NUM_THREADS": "4"})


def caption_dir(name, text):
    """REF 를 본떠 caption 만 바꾼 eval 폴더 (GenDoP --text_from_eval_dir 용)."""
    d = f"{O}/text_{name}/test"; os.makedirs(d, exist_ok=True)
    js = json.load(open(f"{REF}/test/{NM}_caption.json"))
    for k in js:
        if isinstance(js[k], str):
            js[k] = text
    json.dump(js, open(f"{d}/{NM}_caption.json", "w"), ensure_ascii=False)
    shutil.copy(f"{REF}/test/{NM}_transforms_ref.json", f"{d}/{NM}_transforms_ref.json")
    return os.path.dirname(d)


def write_pred(name, c2w_cv):
    d = f"{E}/{name}/test"; os.makedirs(d, exist_ok=True)
    js = json.load(open(f"{REF}/test/{NM}_transforms_ref.json"))
    for fr, m in zip(js["frames"], c2w_cv @ GL):
        fr["transform_matrix"] = m.tolist()
    json.dump(js, open(f"{d}/{NM}_transforms_pred.json", "w"))
    for s in ("_transforms_ref.json", "_caption.json"):
        shutil.copy(f"{REF}/test/{NM}{s}", f"{d}/{NM}{s}")


def et():
    sh("et", [PG, "-u", __file__, "_et_infer"], env={"CUDA_VISIBLE_DEVICES": G})


def et100():   # [11-11 17:4x] 사용자 "이전 E.T. 100 epoch 모델로도" — et_dynpose_v6onlyvlm_ca_director_e100 epoch=99 (std v6onlyvlm, char = W(p − p0) 같은 규약)
    sh("et100", [PG, "-u", __file__, "_et_infer"], env={"CUDA_VISIBLE_DEVICES": G, "R977_ET": "e100"})


def _et_infer():
    import glob, torch
    sys.path.insert(0, f"{R}/camera_generation/models/DIRECTOR"); sys.path.insert(0, f"{DS}/exec")
    from run_director_vista import build_diffuser, build_char_feat, make_get_matrix
    from run_director_batch import load_clip, encode_captions
    e100 = os.environ.get("R977_ET") == "e100"
    ck = glob.glob(f"{DIRR}/et_dynpose_v6onlyvlm_ca_director_e100/*/trajectory-diffusion/*/checkpoints/epoch=99-step=85400.ckpt" if e100 else
                   f"{DIRR}/et_v6only_staticA_scratch_e300_r938/*/checkpoints_r938/ep279-step119560-val0.01293.ckpt")[0]
    diffuser, config, device = build_diffuser(ck, "cuda", [f"dataset/standardization={'v6onlyvlm' if e100 else 'v6onlyvlm_A'}", "diffuser/network/module=ca_director"])
    nc = int(config.dataset.num_cams); std = {k: list(v) for k, v in config.dataset.standardization.items() if k.startswith(("norm_", "shift_"))}
    get_matrix = make_get_matrix(config).get_matrix
    tt = np.load(f"{D}/target_track.npz", allow_pickle=True); p = tt["track_world"][0].astype(np.float64)[:nc]; p0 = p[0]
    ch = build_char_feat(((p - p0) @ W3.T).astype(np.float32), nc, std, device)
    seq, _ = encode_captions(load_clip(device), [os.environ.get("R977_TEXT", TEXT_VLM)], device)
    diffuser.guidance_weight, diffuser.num_steps = 1.4, 10; diffuser.gen_seeds = [42]
    ref = torch.zeros((1, int(config.dataset.num_feats), nc), device=device)
    with torch.no_grad():
        _, gen = diffuser.sample(diffuser.ema.ema_model, ref, [ch, seq], torch.ones((1, nc), device=device))
    pe = get_matrix(gen[0]).cpu().numpy()[:nc]
    cv = np.tile(np.eye(4), (nc, 1, 1)); cv[:, :3, :3] = np.einsum("ij,tjk->tik", W3, pe[:, :3, :3]); cv[:, :3, 3] = pe[:, :3, 3] @ W3.T + p0
    write_pred(os.environ.get("R977_NAME") or ("et100" if e100 else "etA"), cv); print("et ok", ck, np.round(cv[[0, -1], :3, 3], 3).tolist())


def gendop(tag, ck, text):
    td = caption_dir(tag, text)
    sh(tag, [PG, "eval/gendop_release_infer.py", "--resume", ck, "--cond_mode", "depth+image+text", "--text_key", "Concise Interaction", "--root", f"{GD}/text_motion",
             "--split", GD_SPLIT, "--text_from_eval_dir", td, "--eval_dir_prefix", "vista4d", "--gen_root", f"{GD}/rgbd", "--monst3r_sub", "rgbd", "--rgbd_fit", "letterbox", "--depth_norm", "median",
             "--seed", "0", "--out", f"{O}/pred_{tag}", "--overwrite"], env={"CUDA_VISIBLE_DEVICES": G})
    sh(f"adapt_{tag}", [PG, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", f"{O}/pred_{tag}", "--ref_eval_dir", td, "--out_dir", f"{E}/{tag}", "--prefix", "vista4d",
                        "--npz_kind", "latentcam", "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_scale_token",
                        "--no_rescale", "--keep_static"])


TEXT_TAG_TORDI = "The camera moves right and forward while yawing left."


def et_tordi():   # [11-11 18:0x] 사용자 "다른 애들도 soapbox track orbit right dolly in 으로"
    sh("et_tordi", [PG, "-u", __file__, "_et_infer"], env={"CUDA_VISIBLE_DEVICES": G, "R977_TEXT": TEXT_TORDI, "R977_NAME": "etA_tordi"})
    sh("et100_tordi", [PG, "-u", __file__, "_et_infer"], env={"CUDA_VISIBLE_DEVICES": G, "R977_ET": "e100", "R977_TEXT": TEXT_TORDI, "R977_NAME": "et100_tordi"})


def gd_tordi():
    gendop("gdcs_tordi", CK_CS, TEXT_TORDI); gendop("gdrel_tordi", CK_REL, TEXT_TAG_TORDI)


def warp4():   # [11-11 18:5x] 사용자 "dolly in 있는거 없는거 나눠서" — dolly in 없는 판 5 모델
    warp(cols_=(("Ours", "ours_s42"), ("E.T. CineSync A", "etA"), ("E.T. CineSync e100", "et100"), ("GenDoP CineSync", "gdcs"), ("GenDoP", "gdrel")),
         out=f"{R}/results/20261111_soapbox_track_orbit_right_sota5")


def warp5():   # [11-11 19:1x] 사용자 "cart 랑 사람 테두리 trimming" — memory cloud + dynamic mask erode (R977_ERODE px, 기본 4) 로 두 판 다시
    er = os.environ.get("R977_ERODE", "4"); edr = os.environ.get("R977_EDGE", "0"); sedr = os.environ.get("R977_SEDGE", "0"); sb = os.environ.get("R977_SBAND", "0")
    os.environ["R977_WARPX"] = f"--cloud_source memory --dyn_erode {er} --dyn_edge_ratio {edr} --static_edge_ratio {sedr} --static_edge_band {sb}"
    mk = os.environ.get("R977_MASK", "")   # [R984] 고친 dynamic mask 폴더 이름 (예 dynamic_mask_r984 — 앞 0~10 프레임 cart 보강)
    if mk:
        os.environ["R977_WARPX"] += f" --dyn_mask_dir {mk}"
    er = er + (f"e{edr}" if edr != "0" else "") + (f"s{sedr}b{sb}" if sedr != "0" else "") + (f"_{mk.split('_')[-1]}" if mk else "")   # [19:3x] static 경계 줄무늬 (R977 진단: 남은 비 = static 점)
    warp(cols_=(("Ours", "ours_s42"), ("E.T. CineSync A", "etA"), ("E.T. CineSync e100", "et100"), ("GenDoP CineSync", "gdcs"), ("GenDoP", "gdrel")),
         out=f"{R}/results/20261111_soapbox_track_orbit_right_sota5_trim{er}")
    warp(cols_=(("Ours", "ours_tordi_s42"), ("E.T. CineSync A", "etA_tordi"), ("E.T. CineSync e100", "et100_tordi"), ("GenDoP CineSync", "gdcs_tordi"), ("GenDoP", "gdrel_tordi")),
         out=f"{R}/results/20261111_soapbox_track_orbit_right_dolly_in_sota5_trim{er}")


def warp6():   # [R989] 사용자 "PresetMath 궤적 렌더링" — PresetMath (cart track 위 수식) vs Ours, orbit right · + dolly in, r988 mask · trim6e1.03s1.1b8
    os.environ["R977_WARPX"] = "--cloud_source memory --dyn_erode 6 --dyn_edge_ratio 1.03 --static_edge_ratio 1.1 --static_edge_band 8 --dyn_mask_dir dynamic_mask_r988"
    warp(cols_=(("PresetMath orbit right", "pm_tor"), ("Ours orbit right", "ours_s42"), ("PresetMath + dolly in", "pm_tordi"), ("Ours + dolly in", "ours_tordi_s42")),
         out=f"{R}/results/20261111_soapbox_presetmath_r989")


def warp3():
    warp(cols_=(("Ours", "ours_tordi_s42"), ("E.T. CineSync A", "etA_tordi"), ("E.T. CineSync e100", "et100_tordi"), ("GenDoP CineSync", "gdcs_tordi"), ("GenDoP", "gdrel_tordi")),
         out=f"{R}/results/20261111_soapbox_track_orbit_right_dolly_in_sota5")


def gdcs(): gendop("gdcs", CK_CS, TEXT_VLM)
def gdrel(): gendop("gdrel", CK_REL, TEXT_TAG)


def warp2():   # [11-11 17:4x] 추가판: Ours (orbit right) · Ours (orbit right + dolly in) · E.T. CineSync A · E.T. CineSync e100 · GenDoP CineSync · GenDoP
    warp(cols_=(("Ours", "ours_s42"), ("Ours dolly in", "ours_tordi_s42"), ("E.T. CineSync A", "etA"), ("E.T. CineSync e100", "et100"), ("GenDoP CineSync", "gdcs"), ("GenDoP", "gdrel")),
         out=OUT + "_v2")


def warp(cols_=(("Ours", "ours_s42"), ("E.T. CineSync", "etA"), ("GenDoP CineSync", "gdcs"), ("GenDoP", "gdrel")), out=OUT):
    OUT_ = out; os.makedirs(OUT_, exist_ok=True)
    cols = sum([["--eval_dir", f"{n}={E}/{d}"] for n, d in cols_], [])
    sh("warp", [PV, "viz/render_pred_depth_warp.py", "--video", "soapbox", "--no_gt", *cols, "--corpus_root", C, "--cloud_root", "out", "--no_reel", "--out_dir", OUT_, *os.environ.get("R977_WARPX", "").split()],
       env={"CUDA_VISIBLE_DEVICES": G})
    json.dump(dict(text_vlm=TEXT_VLM, text_tag=TEXT_TAG, ours=f"{RUN} last.pth seed 42", et="E.T. CineSync A r938 ep279 seed 42 raw (char 원점 p0)",
                   gendop_cinesync=f"{CK_CS} (VLM 문장)", gendop=f"{CK_REL} (tag 문장)", gendop_infer="letterbox · median · seed 0 · 30→49 slerp · raw",
                   corpus=C, subject="dyn_0 blue cart (R633)", text_tordi=TEXT_TORDI, et100="et_dynpose_v6onlyvlm_ca_director_e100 epoch=99 (std v6onlyvlm)", cols=[c for c, _ in cols_], warp_extra=os.environ.get("R977_WARPX", "")), open(f"{OUT_}/config.json", "w"), ensure_ascii=False, indent=1)


# ------------------------------------------------------------------ [R990] GT (fitted) + release tag 문장
# 사용자 11-11 "soapbox 는 그냥 GT 카메라 fitting 해줘" · "dolly in 버전 말고 그냥 orbit right" · "E.T. release, GenDoP release 는 꼭 tagging 해서 만든 text".
# GT = 뱅크 fit (configs/bank/r990_soapbox_tor.json → out/soapbox/hole_bank_r990/poses.npz, cart dyn_0 · track_orbit_right) — 코퍼스엔 새 이름 target_poses_r990_tor.npz 만.
# tag = exec/native_captions.py --model pipeline (R787 recipe, Qwen3-VL :22011 를 LLM 으로) on fitted GT (첫 프레임 기준 OpenGL c2w = --pose_source corpus 와 같은 꼴).
X990 = f"{R}/tmp/r990"; BANK990 = f"{DS}/out/soapbox/hole_bank_r990"; CK_ETREL = f"{R}/camera_generation/models/DIRECTOR/checkpoints/director/ca-mixed-e449.ckpt"


def gtfit():
    z = np.load(f"{BANK990}/poses.npz", allow_pickle=True); vids = [str(v) for v in z["variant_id"]]
    i = next(j for j, v in enumerate(vids) if v.startswith("dyn_0__track_orbit_right")); c = z["cam_c2w"][i].astype(np.float64)
    pz = np.load(f"{D}/target_poses.npz", allow_pickle=True); out = f"{D}/target_poses_r990_tor.npz"
    assert not os.path.exists(out), out
    np.savez(out, extrinsics=np.linalg.inv(c)[None].astype(np.float32), intrinsics=pz["intrinsics"], keys=np.array(["0"]), variant_id=np.array([vids[i]]))
    write_pred("gt_fit", c)
    d = f"{X990}/soap_tagref/test"; os.makedirs(d, exist_ok=True); js = json.load(open(f"{REF}/test/{NM}_transforms_ref.json"))
    for fr, m in zip(js["frames"], np.linalg.inv(c[0]) @ c @ GL):
        fr["transform_matrix"] = m.tolist()
    json.dump(js, open(f"{d}/{NM}_transforms_ref.json", "w")); print("gtfit", vids[i], np.round(c[[0, -1], :3, 3], 3).tolist())


def tag990():
    sh("tag990", [PG, "exec/native_captions.py", "--model", "pipeline", "--pose_source", "ref", "--ref_eval_dir", f"{X990}/soap_tagref", "--prefix", "vista4d",
                  "--split", SEG, "--out", f"{X990}/soap_tag", "--api_base", "http://127.0.0.1:22011/v1", "--workers", "1"], env={"OMP_NUM_THREADS": "1"})


def text990():
    return json.load(open(f"{X990}/soap_tag/test/{NM}_caption.json"))["Concise Interaction"]


def gdrel990(): gendop("gdrel_tag", CK_REL, text990())


def etrel990(name="etrel_tag"):   # E.T. release (DIRECTOR ca-mixed-e449) cam0 · raw · tag 문장 = tmp/r970 etrel 과 같은 인자 (track = target_track.npz = cart dyn_0)
    td = caption_dir(name, text990())
    sh(name, [PG, "-u", "exec/run_director_batch.py", "--split", SEG, "--cloud_root", "out", "--text_dir", td, "--corpus", C, "--prefix", "vista4d", "--checkpoint", CK_ETREL,
                     "--track_file", "target_track.npz", "--seed", "42", "--et_frame", "cam0", "--scale_mode", "raw", "--out", f"{O}/pred_{name}"], env={"CUDA_VISIBLE_DEVICES": G})
    P = np.asarray(np.load(f"{O}/pred_{name}/director__soapbox__0.npz", allow_pickle=True)["c2w"], dtype=np.float64)
    write_pred(name, P @ GL); print(name, np.round(P[[0, -1], :3, 3], 3).tolist())


def warp990():
    os.environ["R977_WARPX"] = "--cloud_source memory --dyn_erode 6 --dyn_edge_ratio 1.03 --static_edge_ratio 1.1 --static_edge_band 8 --dyn_mask_dir dynamic_mask_r988"
    warp(cols_=(("GT (fitted)", "gt_fit"), ("Ours", "ours_s42"), ("E.T. CineSync A", "etA"), ("E.T. release (tag)", "etrel_tag"), ("GenDoP CineSync", "gdcs"),
                ("GenDoP release (tag)", "gdrel_tag")), out=f"{R}/results/20261111_soapbox_sota_tag_r990")
    cfg = json.load(open(f"{R}/results/20261111_soapbox_sota_tag_r990/config.json"))
    cfg.update(gt_fit=f"{BANK990}/poses.npz (configs/bank/r990_soapbox_tor.json, CPU, dyn_0 track_orbit_right)", text_tag_r990=text990(), etrel=f"{CK_ETREL} cam0 raw seed 42 (tag 문장)",
               gendop=f"{CK_REL} (tag 문장 r990)")
    json.dump(cfg, open(f"{R}/results/20261111_soapbox_sota_tag_r990/config.json", "w"), ensure_ascii=False, indent=1)



# ------------------------------------------------------------------ [R993] release 두 모델 = native LLM-only tag 문장 (soap_tag = native_captions --model pipeline, 그대로 재사용) 새 arm 이름
OUT993 = f"{R}/results/20261111_soapbox_sota_tagllm_r993"


def gdrel993(): gendop("gdrel_tagllm", CK_REL, text990())
def etrel993(): etrel990("etrel_tagllm")


def warp993():   # warp990 과 같은 열·r988 mask·trim6e1.03s1.1b8, release 두 열만 tagllm arm
    os.environ["R977_WARPX"] = "--cloud_source memory --dyn_erode 6 --dyn_edge_ratio 1.03 --static_edge_ratio 1.1 --static_edge_band 8 --dyn_mask_dir dynamic_mask_r988"
    warp(cols_=(("GT (fitted)", "gt_fit"), ("Ours", "ours_s42"), ("E.T. CineSync A", "etA"), ("E.T. release (tag)", "etrel_tagllm"), ("GenDoP CineSync", "gdcs"),
                ("GenDoP release (tag)", "gdrel_tagllm")), out=OUT993)
    cfg = json.load(open(f"{OUT993}/config.json"))
    cfg.update(gt_fit=f"{BANK990}/poses.npz (configs/bank/r990_soapbox_tor.json, CPU, dyn_0 track_orbit_right)", text_tag=text990(),
               text_tag_src=f"{X990}/soap_tag (exec/native_captions.py --model pipeline --pose_source ref, LLM only, cam+rotate.yaml)",
               etrel=f"{CK_ETREL} cam0 raw seed 42 (native tag 문장)", gendop=f"{CK_REL} (native tag 문장)")
    json.dump(cfg, open(f"{OUT993}/config.json", "w"), ensure_ascii=False, indent=1)




# ------------------------------------------------------------------ [newbase 11-13] 새 E.T. (A+OBB scene-scale ep300 last) · GenDoP 영상 CineSync (train54) arm 추가
# 사용자 11-13 "soapbox track orbit right 을 새로운 E.T. · GenDoP 로 돌려서 depth warp 보여줘". 기존 arm 폴더는 안 건드리고 새 이름 etAbox_ss300 · gdv54 만.
# - etss : camera_generation/pipelines/etss300/run.py infer_x 와 같은 식 (ckpt last.ckpt · std v6onlyvlm_Abox_ss · num_feats=12 · char·OBB(cumsum) ÷S · 출력 이동 ×S + p0 · seed 42), track/box = 코퍼스 target_track/subject_box (cart dyn_0)
# - gdv54: camera_generation/pipelines/gdv54/run.py gd() 와 같은 인자 (video_cond r945 · scale 토큰 log10 · batch 16 eos fallback · seed 0) → adapter --scene_scale (S = avg_scale_context_first_cam), CLIP 8x8 캐시 = depth raw 새로 굽기
CK_ETSS = f"{R}/camera_generation/models/DIRECTOR/results/et_v6only_staticA_obb12_ss_e300/2026-11-12-16-37-29/checkpoints_r938/last.ckpt"
CK_GDV54 = f"{DS}/results/20261112_gdscale_gendop_ss/text_rgbdvideo_v6only_vlm_ss_e50/ep0049/model.safetensors"
VC945 = f"{R}/camera_generation/pipelines/r945/video_cond.py"; CLIPNB = f"{O}/clip8x8_newbase"; ED_V4D = "/data1/cympyc1785/data/Vista4D-Eval-Data/eval_data/recon_and_seg"
OUTNB = f"{R}/results/20261113_soapbox_tor_newbase"


def etss():
    sh("etss", [PG, "-u", __file__, "_etss_infer"], env={"CUDA_VISIBLE_DEVICES": G})


def _etss_infer():
    import torch
    sys.path.insert(0, f"{R}/camera_generation/models/DIRECTOR"); sys.path.insert(0, f"{DS}/exec")
    from run_director_vista import build_diffuser, build_char_feat, make_get_matrix
    from run_director_batch import load_clip, encode_captions
    diffuser, config, device = build_diffuser(CK_ETSS, "cuda", ["dataset/standardization=v6onlyvlm_Abox_ss", "diffuser/network/module=ca_director", "dataset.char.num_feats=12"])
    nc = int(config.dataset.num_cams); std = {k: list(v) for k, v in config.dataset.standardization.items() if k.startswith(("norm_", "shift_"))}
    get_matrix = make_get_matrix(config).get_matrix
    S = float(json.load(open(f"{D}/avg_scale_context_first_cam/0.json")))
    tt = np.load(f"{D}/target_track.npz", allow_pickle=True); bb = np.load(f"{D}/subject_box.npz", allow_pickle=True); assert bool(tt["valid"][0]) and bool(bb["valid"][0])
    p = tt["track_world"][0].astype(np.float64)[:nc]; p0 = p[0]; c = ((p - p0) @ W3.T).astype(np.float32)
    bx = (bb["axes_world"][0].astype(np.float64)[:len(c)] @ W3.T).reshape(len(c), 9).astype(np.float32)
    c = (np.concatenate([c, np.cumsum(bx, 0)], 1) / S).astype(np.float32)
    ch = build_char_feat(c, nc, std, device)
    seq, _ = encode_captions(load_clip(device), [TEXT_VLM], device)
    diffuser.guidance_weight, diffuser.num_steps = 1.4, 10; diffuser.gen_seeds = [42]
    ref = torch.zeros((1, int(config.dataset.num_feats), nc), device=device)
    with torch.no_grad():
        _, gen = diffuser.sample(diffuser.ema.ema_model, ref, [ch, seq], torch.ones((1, nc), device=device))
    pe = get_matrix(gen[0]).cpu().numpy()[:nc]
    cv = np.tile(np.eye(4), (nc, 1, 1)); cv[:, :3, :3] = np.einsum("ij,tjk->tik", W3, pe[:, :3, :3]); cv[:, :3, 3] = S * (pe[:, :3, 3] @ W3.T) + p0
    write_pred("etAbox_ss300", cv); print("etss ok S", S, np.round(cv[[0, -1], :3, 3], 3).tolist())


def gdv54():
    vf = f"{O}/videos_newbase.txt"; open(vf, "w").write("soapbox\n")
    if not os.path.isfile(f"{CLIPNB}/soapbox.npz"):
        sh("clip_newbase", [PG, f"{R}/camera_generation/pipelines/r945/cache_clip.py", G, "0", "1", "custom", ED_V4D, vf, CLIPNB], env={"OMP_NUM_THREADS": "8"})
    td = caption_dir("gdv54", TEXT_VLM)
    sh("gdv54", [PG, "-u", "eval/gendop_release_infer.py", "--resume", CK_GDV54, "--cond_mode", "depth+image+text", "--text_key", "Concise Interaction", "--root", f"{GD}/text_motion",
                 "--split", GD_SPLIT, "--text_from_eval_dir", td, "--eval_dir_prefix", "vista4d", "--gen_root", f"{GD}/rgbd", "--monst3r_sub", "rgbd", "--rgbd_fit", "letterbox",
                 "--depth_norm", "median", "--seed", "0", "--batch_size", "16", "--batch_eos_fallback", "--video_cond_r945", VC945, "--scale_decode", "log10",
                 "--out", f"{O}/pred_gdv54", "--overwrite"], env={"CUDA_VISIBLE_DEVICES": G, "R945_CLIP_CACHE": CLIPNB, "OMP_NUM_THREADS": "8"})
    sh("adapt_gdv54", [PG, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", f"{O}/pred_gdv54", "--ref_eval_dir", td, "--out_dir", f"{E}/gdv54", "--prefix", "vista4d",
                       "--npz_kind", "latentcam", "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_rescale", "--keep_static",
                       "--scene_scale", "--scene_scale_root", f"{C}/vista4d"], env={"CUDA_VISIBLE_DEVICES": ""})


def warpnb():   # warp993 과 같은 r988 mask · trim6e1.03s1.1b8, E.T./GenDoP CineSync 열만 새 arm
    os.environ["R977_WARPX"] = "--cloud_source memory --dyn_erode 6 --dyn_edge_ratio 1.03 --static_edge_ratio 1.1 --static_edge_band 8 --dyn_mask_dir dynamic_mask_r988"
    warp(cols_=(("GT (fitted)", "gt_fit"), ("Ours", "ours_s42"), ("E.T. CineSync A+OBB (ss ep300)", "etAbox_ss300"), ("E.T. release (tag)", "etrel_tagllm"),
                ("GenDoP video CineSync (train54)", "gdv54"), ("GenDoP release (tag)", "gdrel_tagllm")), out=OUTNB)
    cfg = json.load(open(f"{OUTNB}/config.json"))
    cfg.update(gt_fit=f"{BANK990}/poses.npz (configs/bank/r990_soapbox_tor.json, CPU, dyn_0 track_orbit_right)", text_tag=text990(),
               text_tag_src=f"{X990}/soap_tag (exec/native_captions.py --model pipeline --pose_source ref, LLM only, cam+rotate.yaml)",
               etrel=f"{CK_ETREL} cam0 raw seed 42 (native tag 문장)", gendop=f"{CK_REL} (native tag 문장)",
               et=f"E.T. CineSync A+OBB scene-scale {CK_ETSS} (std v6onlyvlm_Abox_ss, char 12ch = track (p-p0) + cumsum OBB axes, ÷S, 출력 ×S + p0, S = avg_scale_context_first_cam/0.json, seed 42, VLM 문장) — camera_generation/pipelines/etss300/run.py infer_x 식",
               gendop_cinesync=f"GenDoP 영상 CineSync train54 {CK_GDV54} (VLM 문장, video_cond tmp/r945 · CLIP 8x8 depth raw 캐시 {CLIPNB} · scale 토큰 log10 · adapter --scene_scale) — camera_generation/pipelines/gdv54/run.py gd() 식",
               gendop_infer="release: letterbox · median · seed 0 · 30→49 slerp · raw / gdv54: letterbox · median · seed 0 · 30→49 slerp · unit×10^s_pred×S_scene",
               driver="camera_generation/pipelines/r977/run.py etss,gdv54,warpnb")
    for k in ("et100", "text_tordi"):
        cfg.pop(k, None)
    json.dump(cfg, open(f"{OUTNB}/config.json", "w"), ensure_ascii=False, indent=1)


def outlinenb():   # [newbase] source 칸 (contact_sheet 첫 타일 640x360) 에 subject dyn_0 (blue cart) mask 윤곽 (viz.subject_find_overlay.gt_masks, 초록) + 첫·중간·끝 sheet
    import cv2, imageio.v2 as iio
    sys.path.insert(0, DS); import viz.subject_find_overlay as SF
    SF.G, SF.SEG = f"{DS}/out", "/data1/cympyc1785/data/Vista4D-Eval-Data/eval_data"
    M = SF.gt_masks("soapbox", "dyn_0"); fn = f"{OUTNB}/{NM}__warp.mp4"; rd = iio.get_reader(fn); fr = [rd.get_data(i) for i in range(rd.count_frames())]; rd.close(); tw = (fr[0].shape[1] - 6 * 4) // 7; th = fr[0].shape[0]
    out = []
    for t, x in enumerate(fr):
        x = x[..., :3].copy()
        if t in M:
            m = cv2.resize(M[t].astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST)
            cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); tile = np.ascontiguousarray(x[:, :tw]); cv2.drawContours(tile, cnt, -1, (0, 255, 0), 3); x[:, :tw] = tile
        out.append(x)
    tmp = fn + ".tmp.mp4"; wr = iio.get_writer(tmp, fps=12, macro_block_size=1, format="FFMPEG")
    for x in out:
        wr.append_data(x)
    wr.close(); os.replace(tmp, fn)
    n = len(out); iio.imwrite(f"{OUTNB}/sheet_first_mid_last.jpg", np.vstack([out[0], out[n // 2], out[-1]]), quality=90)
    print("outline frames", len(M), "/", n, "tile", tw, th)


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True)
    for st in sys.argv[1].split(","):
        print("=====", st, flush=True); globals()[st]()
