"""CineSync 새 subject 실행기 — 이 코드가 답하는 질문: "기존 영상에서 subject 를 바꿔 (anchor·preset 새로) Ours · E.T. CineSync A+OBB · GenDoP 영상으로 돌리면 어떻게 보이나?"

입력: --items 파일 (JSON 목록: {"video", "anchor", "presets": [...], "text": 지칭구 (없으면 CineSync subjects_all 의 VLM 지칭구)}), dataset v6.
단계 (--stage, 쉼표, 이어하기):
  text   : preset 마다 카메라 문장 = v6 train VLM 문장 중 같은 preset · 지칭구가 한 번 나오는 것을 골라 지칭구만 교체 (R901 템플릿 방식, random.Random(0))
  corpus : CineSync/_runs/<tag>/corpus/dynpose/<video>/ 에 v6 원본 영상 폴더를 **복사** (symlink 금지) 하고 새 key (100+) 의
           target_track(_oc)·subject_box(_oc) (subjects_all 의 새 anchor) · prompts_vlmfin (새 문장) · target_poses (GT 없음 → key 0 카메라를 자리채움, 렌더는 --no_gt) 를 덧붙임
  ours   : eval_testset.py 한 번 (모든 항목, 모델 1 회 로드)
  etss   : E.T. CineSync A+OBB ss ep300 (tmp/kus/more_gen.py st_etss 식, 모델 1 회 로드)
  gdv54  : GenDoP 영상 train54 (gendop_release_infer 한 번 + adapter)
  render : depth warp (GT 열 없음) → results/keeper/<tag>/<video>/
GPU = --gpu (tmp/gpuq/allowed 안).
"""
import argparse, glob, json, os, random, re, shutil, subprocess, sys, time

import numpy as np

import sys as _s_, os.path as _o_; _s_.path.insert(0, _o_.dirname(_o_.abspath(__file__))); import cs_paths as CSP   # [12-02]
ROOT = CSP.V1; REPO = CSP.REPO;   # [12-02] v1 store = CineSync/_v1
DS = f"{REPO}/camera_generation/dataset"; LC = f"{REPO}/camera_generation/latentcam"
C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"
PL, PV, PG = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("latentcam", "vista4d", "GenDoP"))
RUN = "results/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
CK_ETSS = f"{REPO}/camera_generation/models/DIRECTOR/results/et_v6only_staticA_obb12_ss_e300/2026-11-12-16-37-29/checkpoints_r938/last.ckpt"
CK_GDV54 = f"{DS}/results/20261112_gdscale_gendop_ss/text_rgbdvideo_v6only_vlm_ss_e50/ep0049/model.safetensors"
VC945 = f"{REPO}/tmp/r945/video_cond.py"; CLIP0 = "/data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm/clip8x8_r945"
GL = np.diag([1.0, -1.0, -1.0, 1.0]); W3 = np.diag([1.0, -1.0, -1.0]); KEY0 = 100
a = None


# [R1125] umT5 기본 = GPU (CPU 인코딩이 seed 마다 31 문장을 다시 인코딩해 생성이 CPU 에 묶였다, GPU util 0 %). NEWSUBJ_T5_DEVICE=cpu 면 예전 그대로.
T5ENV = {"EVAL_T5_DEVICE": os.environ["NEWSUBJ_T5_DEVICE"]} if os.environ.get("NEWSUBJ_T5_DEVICE") else {}


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True); open(f"{W()}/run.log", "a").write(m + "\n")


def W(*x):
    return os.path.join(ROOT, "_runs", a.tag, *x)


def sh(tag, cmd, cwd, env=None):
    os.makedirs(W("logs"), exist_ok=True); t0 = time.time()
    rc = subprocess.call(cmd, cwd=cwd, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "OMP_NUM_THREADS": "4", "LCV_NOLINK": "1", **(env or {})},
                         stdout=open(W("logs", f"{tag}.log"), "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc: raise RuntimeError(f"{tag} rc={rc} → {W('logs', tag + '.log')}")


def items():
    """확장: (video, anchor, preset, key) 목록 — key 는 항목 순서대로 100, 101, ..."""
    out, k = [], {}
    for it in json.load(open(a.items)):
        for p in it["presets"]:
            v = it["video"]; k[v] = k.get(v, KEY0 - 1) + 1
            out.append(dict(it, preset=p, key=str(k[v]), name=f"dynpose_{v}_{k[v]}"))
    return out


BUILD = f"{ROOT}/_build"   # v6 밖 영상 (build_extra.py 산출): graph = _build/out/<v>, recon = _build/data/eval_data/recon_and_seg/<v>


def ds(it):
    return it.get("dataset", "v6")


def subj_dir(it):
    """subjects_all.{npz,json} 폴더. item 에 subjects_dir 이 있으면 그것 (예: 노드 상한을 올려 다시 만든 graph 의 노드, CineSync/_build/subjects_v6x/<v>) — 기본은 CineSync/<dataset>/<v>."""
    return it.get("subjects_dir") or f"{ROOT}/{ds(it)}/{it['video']}"


def subj_text(it):
    if it.get("text"): return it["text"]
    for r in json.load(open(f"{subj_dir(it)}/subjects_all.json"))["anchors"]:
        if r["anchor"] == it["anchor"]: return r.get("text") or ""
    return ""


# ------------------------------------------------------------------ text (R901 템플릿)
DIR = {"up": r"\b(up|upward|rise|rising|raise|lift|higher|ascend\w*|elevat\w*)\b", "down": r"\b(down|downward|lower|descend\w*|drop\w*)\b",
       "in": r"\b(in|closer|forward|toward|towards|approach\w*|push\w*)\b", "out": r"\b(out|back|backward|away|retreat\w*|pull\w*)\b", "left": r"\bleft\b", "right": r"\bright\b"}


PRON = r"\b(he|she|him|her|his|hers|it|its|they|them|their|itself|himself|herself|themselves)\b"
PFAM = {"it": {"it", "its", "itself"}, "them": {"they", "them", "their", "themselves"}, "him": {"he", "him", "his", "himself"}, "her": {"she", "her", "hers", "herself"}}
PSEQ = {"it": ["it", "it", "its", "itself"], "them": ["they", "them", "their", "themselves"], "him": ["he", "him", "his", "himself"], "her": ["she", "her", "her", "herself"]}
PERSON = r"\b(person|man|woman|men|women|boy|girl|child|kid|cyclist|rider|skier|skater|skateboarder|snowboarder|boarder|player|dancer|runner|surfer|biker|driver|people|athlete|lady|guy|hiker|climber)\b"   # [11-14] skateboarder 가 'it' 으로 나옴


def need_dirs(p):
    n = {m for m in ("up", "down", "left", "right") if re.search(rf"_{m}(_|$)", p)}
    n |= {"in"} if re.search(r"dolly_in|push_in", p) else set(); n |= {"out"} if re.search(r"dolly_out|pull_out", p) else set()
    return n


def st_text():
    want = {it["preset"] for it in items()}; cand = {p: [] for p in want}
    tr = sorted({l.split("/")[1] for l in open(f"{C6}/seg_list_dynpose_train_v6.txt") if l.strip()})
    for v in tr:
        d = f"{C6}/dynpose/{v}/da3"
        try:
            P = json.load(open(f"{d}/prompts_vlmfin.json")); S = json.load(open(f"{d}/subject_text_fin.json"))
        except Exception:
            continue
        for k, e in P.items():
            p = e.get("preset"); t = (e.get("prompt_camera_with_scene_video") or {}).get("concise"); s = (S.get(k) or {}).get("text")
            if p in want and t and s and t.count(s) == 1:
                rest = t.replace(s, "{S}")
                prs = {w.lower() for w in re.findall(PRON, rest, re.I)}; fam = [f for f, ws in PFAM.items() if prs <= ws] if prs else ["none"]
                if all(re.search(DIR[x], rest, re.I) for x in need_dirs(p)) and fam:
                    cand[p].append((v, k, rest, fam[0]))
    out = {}
    for it in items():
        c = sorted(cand.get(it["preset"], [])); s = subj_text(it)
        if it.get("camera_text"):   # [11-14] 사용자 지정 문장 (preset 목록에 없는 조합 — 예 track_push_in_crane_up). VLM 문장만 쓰는 규칙의 예외로 사용자 승인
            out[it["name"]] = dict(text=it["camera_text"], tpl_from="user", subject=s, preset=it["preset"]); continue
        if not c or not s:
            out[it["name"]] = dict(text=None, why="템플릿 없음" if not c else "지칭구 없음"); continue
        tgt = "them" if re.search(PERSON, s, re.I) else "it"
        c = [x for x in c if x[3] in ("none", tgt) and not re.search(r"\bas (it|they|he|she|him|them)\b|\{S\} (is |are )?\w+ing\b|toward the camera|towards the camera", x[2], re.I)] or c   # [11-14] 'push in toward the camera' 같은 자기모순 템플릿 제외   # 대명사 계열이 같고, 원 subject 의 동작 서술 ("as it walks") 이 없는 템플릿 우선
        v, k, tpl, fam = random.Random(0).choice(c)
        t = tpl.replace("{S}", s); out[it["name"]] = dict(text=t[0].upper() + t[1:], tpl_from=f"{v}/{k}", subject=s, preset=it["preset"])
    os.makedirs(W(), exist_ok=True); json.dump(out, open(W("text.json"), "w"), indent=1, ensure_ascii=False)
    log(f"text {sum(1 for x in out.values() if x.get('text'))}/{len(out)}")


# ------------------------------------------------------------------ corpus (staging, 복사)
def init_entry(v, dst, w_out=640):
    """v6 밖 영상의 빈 코퍼스 항목 — vista4d_bank_to_dl3dv.export 의 소스 쪽 (images_4 · pose.npz · avg_scale) 과 같은 식.
    target 쪽은 key 하나짜리 자리채움 (key '0' = 소스 카메라 그대로) 으로 두고, 새 key 는 st_corpus 가 덧붙인다."""
    import imageio.v3 as iio
    from PIL import Image
    G = json.load(open(f"{BUILD}/out/{v}/scene_graph.json")); c2w = np.asarray(G["cameras"]["cam_c2w_world"], float); n = len(c2w)
    K0 = np.asarray(G["cameras"]["K"], float)[0]; s = w_out / (2 * K0[0, 2]); K = K0.copy(); K[:2] *= s; w, h = int(round(K[0, 2] * 2)), int(round(K[1, 2] * 2))
    d, img = f"{dst}/da3", f"{dst}/images_4"; os.makedirs(d, exist_ok=True); os.makedirs(img, exist_ok=True)
    fr = iio.imread(f"{BUILD}/data/eval_data/recon_and_seg/{v}/video.mp4", plugin="FFMPEG")
    assert len(fr) == n, f"{v}: video {len(fr)} != pose {n}"
    for i, f in enumerate(fr): iio.imwrite(f"{img}/{i:05d}.png", np.asarray(Image.fromarray(f).resize((w, h), Image.BICUBIC)))
    w2c = np.linalg.inv(c2w); Kn = np.repeat(K[None], n, 0).astype(np.float32)
    np.savez(f"{d}/pose.npz", extrinsics=w2c[:, :3, :4].astype(np.float32), intrinsics=Kn)
    np.savez(f"{d}/target_poses.npz", extrinsics=w2c[None].astype(np.float32), intrinsics=Kn[None], keys=np.array(["0"]), variant_id=np.array(["source__placeholder"]))
    nd = next((x for x in G["nodes"] if x.get("kind") == "dyn"), G["nodes"][0])
    sys.path.insert(0, DS); from fit.bank.export_target_track import node_track_world, node_box_axes_world
    T_wg = np.asarray(G["frames"]["T_wg"], float); tr = node_track_world(nd, T_wg, n, fill="interp")[None].astype(np.float32); ax = node_box_axes_world(nd, T_wg, n)[None].astype(np.float32)
    for f in ("target_track_oc.npz", "target_track.npz"):
        np.savez(f"{d}/{f}", track_world=tr, valid=np.ones(1, bool), keys=np.array(["0"]), anchor_id=np.array([nd["id"]]))
    for f in ("subject_box_oc.npz", "subject_box.npz"):
        np.savez(f"{d}/{f}", axes_world=ax, valid=np.ones(1, bool), keys=np.array(["0"]), anchor_id=np.array([nd["id"]]))
    base = {"frame_idx": [0, n], "prompt_camera_with_scene_video": {"concise": ""}, "variant_id": "source__placeholder", "preset": "static", "preset_raw": "static",
            "aim": "free", "anchor_label": nd.get("label"), "caption_fields": {}, "source": "cinesync/newsubj init_entry (뱅크 없음)"}
    for f in ("prompts.json", "prompts_vlmfin.json"): json.dump({"0": base}, open(f"{d}/{f}", "w"), indent=1)
    json.dump({"0": {"text": "", "anchor": nd["id"], "layer": "placeholder"}}, open(f"{d}/subject_text_fin.json", "w"), indent=1)
    for sd in ("avg_scale", "avg_scale_context_first_cam"):
        os.makedirs(f"{d}/{sd}", exist_ok=True); json.dump(float(G["scale"]["S"]), open(f"{d}/{sd}/0.json", "w"))
    log(f"init_entry {v} n={n} {w}x{h} S={G['scale']['S']:.3f}")


def st_depth():
    """v6 밖 영상의 depth 캐시 2 종 (depth_vid36x64 · dense_depth378) — v6 코퍼스와 같은 스크립트."""
    vs = sorted({it["video"] for it in items() if ds(it) != "v6"})
    if not vs: return
    lst = W("extra_videos.txt"); open(lst, "w").write("\n".join(vs) + "\n"); er = f"{BUILD}/data/eval_data/recon_and_seg"
    sh("depth_vid", [PV, "fit/bank/depth_vid_cache.py", "--corpus", W("corpus"), "--eval_data", er, "--videos", lst], cwd=DS)
    sh("depth_dense", [PV, "fit/bank/depth_vid_cache.py", "--corpus", W("corpus"), "--eval_data", er, "--videos", lst, "--mode", "dense", "--name", "dense_depth378.npz"], cwd=DS)


def st_gdinputs():
    """v6 밖 영상의 GenDoP 영상판 입력: rgbd (frame0 png + depths/00000.exr 그대로, dynpose_gendop_inputs ① 규약) · CLIP 8x8 캐시 (r945 custom 모드, depth 원값)."""
    vs = sorted({it["video"] for it in items() if ds(it) != "v6"})
    if not vs: return
    if os.path.realpath(sys.executable) != os.path.realpath(PG):   # vista4d 의 cv2 는 exr 을 못 읽는다
        return sh("gdinputs", [PG, "-u", __file__, "--stage", "gdinputs", "--items", a.items, "--tag", a.tag, "--gpu", a.gpu], cwd=REPO)
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"; import cv2, imageio
    er = f"{BUILD}/data/eval_data/recon_and_seg"
    for v in vs:
        q = W("gd", "rgbd_src", v);
        if os.path.isfile(f"{q}/frame_depth_0000.npy"): continue
        os.makedirs(q, exist_ok=True); r = imageio.get_reader(f"{er}/{v}/video.mp4"); f0 = np.asarray(r.get_data(0)); r.close()
        imageio.imwrite(f"{q}/frame_0000.png", f0); d = cv2.imread(f"{er}/{v}/depths/00000.exr", cv2.IMREAD_UNCHANGED)
        np.save(f"{q}/frame_depth_0000.npy", (d[..., 0] if d.ndim == 3 else d).astype(np.float32))
    lst = W("extra_videos.txt"); open(lst, "w").write("\n".join(vs) + "\n")
    sh("clip8x8", [PG, "-u", f"{REPO}/tmp/r945/cache_clip.py", a.gpu, "0", "1", "custom", er, lst, W("gd", "clip8x8")], cwd=REPO)


def st_corpus():
    T = json.load(open(W("text.json"))); C = W("corpus"); os.makedirs(f"{C}/dynpose", exist_ok=True); by = {}
    for it in items():
        if T.get(it["name"], {}).get("text"): by.setdefault(it["video"], []).append(it)
    rows, segs = [], []
    for v, its in by.items():
        src, dst = f"{C6}/dynpose/{v}", f"{C}/dynpose/{v}"
        if ds(its[0]) != "v6":   # v6 밖: 코퍼스 항목이 없다 → graph·recon 에서 바로 만든다 (뱅크 없음)
            if not os.path.isfile(f"{dst}/da3/target_poses.npz"):
                init_entry(v, dst)
        elif not os.path.isdir(dst):
            shutil.copytree(src, dst, symlinks=False)   # 실파일 복사 (원본 symlink 를 따라감)
        d = f"{dst}/da3"; A = np.load(f"{subj_dir(its[0])}/subjects_all.npz")
        tp = np.load(f"{d}/target_poses.npz", allow_pickle=True); E0, K0 = tp["extrinsics"][0], tp["intrinsics"][0]
        P = json.load(open(f"{d}/prompts_vlmfin.json")); ST = json.load(open(f"{d}/subject_text_fin.json")); base = P[sorted(P)[0]]
        keys = [str(x) for x in tp["keys"]] + [it["key"] for it in its]
        np.savez(f"{d}/target_poses.npz", extrinsics=np.concatenate([tp["extrinsics"], np.stack([E0] * len(its))]),
                 intrinsics=np.concatenate([tp["intrinsics"], np.stack([K0] * len(its))]), keys=np.array(keys),
                 variant_id=np.array([str(x) for x in tp["variant_id"]] + [f"{it['anchor']}__{it['preset']}__newsubj" for it in its]))
        for f, nm, kind in (("target_track_oc.npz", "track_world", "track"), ("target_track.npz", "track_world", "track"),
                            ("subject_box_oc.npz", "axes_world", "axes"), ("subject_box.npz", "axes_world", "axes")):
            if not os.path.exists(f"{d}/{f}"): continue
            z = dict(np.load(f"{d}/{f}", allow_pickle=True)); new = np.stack([A[f"{kind}__{it['anchor']}"] for it in its])
            z[nm] = np.concatenate([z[nm], new.astype(z[nm].dtype)]); z["valid"] = np.concatenate([z["valid"], np.array([not (it.get("free") and f.endswith("_oc.npz")) for it in its], bool)])   # [R1125] item "free": true = free-moving — 학습과 같이 *_oc 의 valid False (track·box 조건 없음)
            z["keys"] = np.array([str(x) for x in z["keys"]] + [it["key"] for it in its]); z["anchor_id"] = np.array([str(x) for x in z["anchor_id"]] + [it["anchor"] for it in its])
            np.savez(f"{d}/{f}", **z)
        for it in its:
            e = json.loads(json.dumps(base)); e.update(preset=it["preset"], preset_raw=it["preset"], variant_id=f"{it['anchor']}__{it['preset']}__newsubj",
                                                       aim="free" if it.get("free") else "look_at", anchor_label=it["anchor"]); e["prompt_camera_with_scene_video"] = {"concise": T[it["name"]]["text"]}
            P[it["key"]] = e; ST[it["key"]] = dict(text=T[it["name"]]["subject"], anchor=it["anchor"], layer="newsubj")
            for sd in ("avg_scale", "avg_scale_context_first_cam"):
                q = f"{d}/{sd}"; z0 = sorted(os.listdir(q))[0]; shutil.copy(f"{q}/{z0}", f"{q}/{it['key']}.json")
            segs.append(f"dynpose/{v}/{it['key']}")
        json.dump(P, open(f"{d}/prompts_vlmfin.json", "w"), indent=1, ensure_ascii=False); json.dump(ST, open(f"{d}/subject_text_fin.json", "w"), indent=1, ensure_ascii=False)
        rows.append(f"dynpose/{v},360,640,49")
    open(f"{C}/meta_dynpose.csv", "w").write("chunk,height,width,num_images\n" + "\n".join(rows) + "\n"); open(f"{C}/segs.txt", "w").write("\n".join(segs) + "\n")
    log(f"corpus {len(by)} videos {len(segs)} segs")


def st_ours():
    C = W("corpus"); sets = [f"dl3dv_root={C}", f"meta_csv={C}/meta_dynpose.csv", f"train_seg_list={C}/segs.txt", f"test_seg_list={C}/segs.txt", "prompts_file=prompts_vlmfin.json",
                            "text_emb_cache_path=null", "prompts_file_mix=null", "text_emb_cache_mix_path=null"]
    sh("ours", [PL, "scripts/eval_testset.py", "--run", RUN, "--ckpt", "last.pth", "--sample-seed", "42", "--gpu", a.gpu, "--out", W("eval", "ours_s42"), "--skip-clatr",
                *sum([["--set", s] for s in sets], [])], cwd=LC, env=T5ENV)


def st_seeds():
    """[11-14] Ours seed 파밍 — --seeds 의 seed 마다 생성 (eval_testset --sample-seeds, 모델 1 회 로드) → seed 별 Ours 만 depth warp → 마지막 프레임 격자."""
    C = W("corpus"); sets = [f"dl3dv_root={C}", f"meta_csv={C}/meta_dynpose.csv", f"train_seg_list={C}/segs.txt", f"test_seg_list={C}/segs.txt", "prompts_file=prompts_vlmfin.json",
                            "text_emb_cache_path=null", "prompts_file_mix=null", "text_emb_cache_mix_path=null"]
    sh("ours_seeds", [PL, "scripts/eval_testset.py", "--run", RUN, "--ckpt", "last.pth", "--sample-seeds", a.seeds, "--gpu", a.gpu, "--out", W("eval", "ours_s{seed}"), "--skip-clatr",
                      *sum([["--set", s] for s in sets], [])], cwd=LC, env=T5ENV)
    T = json.load(open(W("text.json"))); out = f"{REPO}/results/keeper/{a.tag}"
    for it in items():
        n = it["name"]; m = json.load(open(f"{ROOT}/{ds(it)}/{it['video']}/meta.json")); cloud = (m.get("src") or {}).get("cloud"); extra = ds(it) != "v6"
        croot = f"{BUILD}/out" if extra else (os.path.dirname(os.path.dirname(cloud)) if cloud else f"{DS}/out_dynpose_v5nd")
        for s in a.seeds.split(","):
            od = f"{out}/{it['video']}/seed{s}"; os.makedirs(od, exist_ok=True)
            if glob.glob(f"{od}/{n}__warp.mp4"): continue
            try:
                sh(f"warp_{n}_s{s}", [PV, f"{REPO}/tmp/r992/warp_lowmem.py", "--video", it["video"], "--no_gt", "--eval_dir", f"Ours seed {s}={W('eval', f'ours_s{s}')}",
                                      "--corpus_root", W("corpus"), "--cloud_root", croot, "--entries", it["key"], "--name_prefix", "dynpose",
                                      "--eval_data", f"{BUILD}/data" if extra else "/data1/cympyc1785/data/DynPose-100K", "--cloud_source", "npz" if (cloud and not extra) else "memory",
                                      "--no_reel", "--out_dir", od, "--footer", f"{it['preset']}  |  seed {s}  |  {T[n]['text'][:80]}"], cwd=DS)
            except RuntimeError as ex:
                log(f"!! {ex}")


def write_pred(name, arm, cv):
    ref = W("eval", "ours_s42", "test"); d = W("eval", arm, "test"); os.makedirs(d, exist_ok=True)
    js = json.load(open(f"{ref}/{name}_transforms_ref.json"))
    for fr, m in zip(js["frames"], cv @ GL): fr["transform_matrix"] = m.tolist()
    json.dump(js, open(f"{d}/{name}_transforms_pred.json", "w"))
    for s in ("_transforms_ref.json", "_caption.json"): shutil.copy(f"{ref}/{name}{s}", f"{d}/{name}{s}")


def st_etss():
    if os.path.realpath(sys.executable) != os.path.realpath(PG):
        return sh("etss", [PG, "-u", __file__, "--stage", "etss", "--items", a.items, "--tag", a.tag, "--gpu", a.gpu], cwd=REPO)
    import torch
    sys.path.insert(0, f"{REPO}/camera_generation/models/DIRECTOR"); sys.path.insert(0, f"{DS}/exec")
    from run_director_vista import build_diffuser, build_char_feat, make_get_matrix
    from run_director_batch import load_clip, encode_captions
    diffuser, config, device = build_diffuser(CK_ETSS, "cuda", ["dataset/standardization=v6onlyvlm_Abox_ss", "diffuser/network/module=ca_director", "dataset.char.num_feats=12"])
    nc = int(config.dataset.num_cams); std = {k: list(v) for k, v in config.dataset.standardization.items() if k.startswith(("norm_", "shift_"))}
    get_matrix = make_get_matrix(config).get_matrix; clip = load_clip(device); diffuser.guidance_weight, diffuser.num_steps = 1.4, 10
    T = json.load(open(W("text.json")))
    for it in items():
        n = it["name"]; d = W("corpus", "dynpose", it["video"], "da3")
        if not T.get(n, {}).get("text") or os.path.isfile(W("eval", "etAbox_ss300", "test", f"{n}_transforms_pred.json")): continue
        S = float(json.load(open(f"{d}/avg_scale_context_first_cam/{it['key']}.json"))); A = np.load(f"{subj_dir(it)}/subjects_all.npz")
        p = A[f"track__{it['anchor']}"].astype(np.float64)[:nc]; p0 = p[0]; c = ((p - p0) @ W3.T).astype(np.float32)
        bx = (A[f"axes__{it['anchor']}"].astype(np.float64)[:nc] @ W3.T).reshape(nc, 9).astype(np.float32)
        ch = build_char_feat((np.concatenate([c, np.cumsum(bx, 0)], 1) / S).astype(np.float32), nc, std, device)
        seq, _ = encode_captions(clip, [T[n]["text"]], device); diffuser.gen_seeds = [42]
        with torch.no_grad():
            _, gen = diffuser.sample(diffuser.ema.ema_model, torch.zeros((1, int(config.dataset.num_feats), nc), device=device), [ch, seq], torch.ones((1, nc), device=device))
        pe = get_matrix(gen[0]).cpu().numpy()[:nc]; cv = np.tile(np.eye(4), (nc, 1, 1))
        cv[:, :3, :3] = np.einsum("ij,tjk->tik", W3, pe[:, :3, :3]); cv[:, :3, 3] = S * (pe[:, :3, 3] @ W3.T) + p0
        write_pred(n, "etAbox_ss300", cv); log(f"etss {n}")


def clip_dir():
    """v6 만이면 v6 캐시, v6 밖이 섞이면 run 폴더에 v6 캐시 링크 + 새 캐시를 합친 폴더 (영상당 파일 1 개)."""
    its = items()
    if all(ds(it) == "v6" for it in its): return CLIP0
    d = W("gd", "clip8x8_all"); os.makedirs(d, exist_ok=True)
    for it in its:
        o = f"{d}/{it['video']}.npz"; s = f"{CLIP0}/{it['video']}.npz" if ds(it) == "v6" else W("gd", "clip8x8", f"{it['video']}.npz")
        if not os.path.lexists(o): os.symlink(s, o)
    return d


def st_gdv54():
    T = json.load(open(W("text.json"))); td = W("gd", "text", "test"); os.makedirs(td, exist_ok=True); seg = []
    for it in items():
        n = it["name"]; r = W("eval", "ours_s42", "test", f"{n}_caption.json")
        if not os.path.isfile(r): continue
        js = json.load(open(r)); json.dump({k: (T[n]["text"] if isinstance(v, str) else v) for k, v in js.items()}, open(f"{td}/{n}_caption.json", "w"), ensure_ascii=False)
        shutil.copy(W("eval", "ours_s42", "test", f"{n}_transforms_ref.json"), f"{td}/{n}_transforms_ref.json"); seg.append(f"dynpose/{it['video']}/{it['key']}")
    open(W("gd", "segs.txt"), "w").write("\n".join(seg) + "\n")
    rg = W("gd", "rgbd")   # GenDoP 입력 rgbd: v6 판 (tmp/r820) 을 새 key 로 복사
    for s in seg:
        _, v, k = s.split("/"); q = f"{rg}/{v}/{k}/rgbd"
        if not os.path.isdir(q):
            src = f"{REPO}/tmp/r820/out/gendop/rgbd/_scene/{v}" if os.path.isdir(f"{REPO}/tmp/r820/out/gendop/rgbd/_scene/{v}") else W("gd", "rgbd_src", v); os.makedirs(q, exist_ok=True)
            for f in os.listdir(src): shutil.copy(f"{src}/{f}", f"{q}/{f}")
    tm = W("gd", "text_motion")   # caption 경로 (gendop_release_infer 가 root 아래 captions_gendop 을 본다)
    for s in seg:
        _, v, k = s.split("/"); cd = f"{tm}/dynpose/{v}/da3/captions_gendop"; os.makedirs(cd, exist_ok=True)
        json.dump({"Concise Interaction": T[f"dynpose_{v}_{k}"]["text"]}, open(f"{cd}/{k}_caption.json", "w"), ensure_ascii=False)
    sh("gdv54_infer", [PG, "-u", "eval/gendop_release_infer.py", "--resume", CK_GDV54, "--cond_mode", "depth+image+text", "--text_key", "Concise Interaction", "--root", tm,
                       "--split", W("gd", "segs.txt"), "--text_from_eval_dir", W("gd", "text"), "--eval_dir_prefix", "dynpose", "--gen_root", rg, "--monst3r_sub", "rgbd",
                       "--rgbd_fit", "letterbox", "--depth_norm", "median", "--seed", "0", "--batch_size", "16", "--batch_eos_fallback", "--video_cond_r945", VC945,
                       "--scale_decode", "log10", "--out", W("gd", "pred"), "--overwrite"], cwd=DS, env={"R945_CLIP_CACHE": clip_dir(), "OMP_NUM_THREADS": "8"})
    sh("gdv54_adapt", [PG, "-u", "eval/gendop_preds_to_eval_dir.py", "--pred_dir", W("gd", "pred"), "--ref_eval_dir", W("gd", "text"), "--out_dir", W("eval", "gdv54"), "--prefix", "dynpose",
                       "--npz_kind", "latentcam", "--src_poses", "30", "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--no_rescale", "--keep_static",
                       "--scene_scale", "--scene_scale_root", W("corpus", "dynpose")], cwd=DS, env={"CUDA_VISIBLE_DEVICES": ""})


def st_render():
    cols = [(l, W("eval", d)) for l, d in (("Ours", "ours_s42"), ("E.T. CineSync A+OBB (ss ep300)", "etAbox_ss300"), ("GenDoP video CineSync (train54)", "gdv54"))]
    T = json.load(open(W("text.json"))); out = f"{REPO}/results/keeper/{a.tag}"
    for it in items():
        n = it["name"]; arms = [(l, d) for l, d in cols if os.path.isfile(f"{d}/test/{n}_transforms_pred.json")]
        od = f"{out}/{it['video']}"; os.makedirs(od, exist_ok=True)
        if not arms or glob.glob(f"{od}/{n}__warp.mp4"): continue
        m = json.load(open(f"{ROOT}/{ds(it)}/{it['video']}/meta.json")); cloud = (m.get("src") or {}).get("cloud"); extra = ds(it) != "v6"   # subjects_dir 을 따로 줘도 meta 는 데이터셋 폴더
        croot = f"{BUILD}/out" if extra else (os.path.dirname(os.path.dirname(cloud)) if cloud else f"{DS}/out_dynpose_v5nd")
        try:
            sh(f"warp_{n}", [PV, f"{REPO}/tmp/r992/warp_lowmem.py", "--video", it["video"], "--no_gt", *sum([["--eval_dir", f"{l}={d}"] for l, d in arms], []),
                             "--corpus_root", W("corpus"), "--cloud_root", croot,
                             "--entries", it["key"], "--name_prefix", "dynpose", "--eval_data", f"{BUILD}/data" if extra else "/data1/cympyc1785/data/DynPose-100K",
                             "--cloud_source", "npz" if cloud else "memory", "--no_reel", "--out_dir", od, "--footer", f"{it['preset']}  |  {T[n]['text'][:90]}"], cwd=DS)
        except RuntimeError as ex:
            log(f"!! {ex}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--items", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", default="0"); ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,42", help="seeds 단계의 seed 목록")
    a = ap.parse_args(); a.items = os.path.abspath(a.items)
    assert a.gpu in (open(f"{REPO}/tmp/gpuq/allowed").read().strip() or "0123"), "GPU allowed 밖"
    os.makedirs(W(), exist_ok=True)
    for s in a.stage.split(","):
        globals()[f"st_{s}"]()
    log(f"=== newsubj {a.stage} DONE ===")
