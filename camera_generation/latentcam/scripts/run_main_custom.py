"""이 코드가 답하는 질문: 영상 · subject · 카메라 문장 · object-centric 여부를 주면 우리 main 모델은 어떤 카메라를 내나? (추론 + depth warp 를 한 번에)

v6 코퍼스에 있는 DynPose 영상 하나를 골라, 그 영상의 기준 세그 조건 (subject track · box · Molmo2 · dense depth) 은 그대로 두고
카메라 문장만 바꿔 main 모델로 생성한 뒤 depth warp 영상을 만든다. 원 코퍼스는 쓰지 않는다 — job 마다 링크로 된 작은 코퍼스를 만든다.

  --subject : 그 영상의 앵커 id (dyn_0 · stat_3 …) 또는 앵커 이름 (man · car …, 같은 이름이 여럿이면 첫 번째).
              비우면 object-centric 은 첫 번째 oc 세그의 subject.
  --oc 1    : object-centric — 그 subject 의 track·box (target_track_oc / subject_box_oc) 와 Molmo2 문장 (그 세그의 prefill) 을 쓴다.
  --oc 0    : free-moving — track·box 를 꺼서 (valid False) 넣고, Molmo2 문장은 학습 때 free 세그와 같은 빈 문장 (prefill 행 0).
모델 = main (MAIN_RUN, last.pth — 현재 v6 main = 20261108_123720 …_trackxattn_oc, 50 ep). 문장 임베딩 (umT5) 은 즉석 계산.
출력 = <out>/<name>/ : `<name>__warp.mp4` (source · depth warp — GT 열은 기준 세그의 다른 preset 궤적이라 뺀다) · `pred/` (eval 폴더) · `job.json` (입력 · 해석된 세그 · 모델 · seed).

사용 (latentcam env, GPU 는 0~5):
    python scripts/run_main_custom.py --video 196a3681-b4cd-46e3-b620-23531fb15a7f --subject man --oc 1 --gpu 3 \
        --text "The camera orbits right around the man in a black t-shirt, keeping him centered."
여러 개는 --jobs <tsv> (열: name · video · subject · oc · text) 로 한 번에 (모델을 한 번만 올린다).
"""
import argparse, csv, json, os, os.path as osp, re, shutil, subprocess, sys, time

R = "/data1/cympyc1785/LatentCamVid"; LC = f"{R}/camera_generation/latentcam"; DS = f"{R}/camera_generation/dataset"
sys.path.insert(0, f"{DS}/cinesync"); import cs_paths as CSP   # [12-02] corpus·Molmo2 캐시 = CineSync/corpus
C6 = CSP.CORPUS; _SHM = "/dev/shm/molmo2_v6full_l21"     # /dev/shm 에 올려 둔 게 있으면 그것, 없으면 CineSync/corpus/molmo2_cache
MV = _SHM if osp.isdir(_SHM) else f"{C6}/molmo2_cache/video"; PREFILL = f"{_SHM}/prefill_v6fin.pt" if osp.isdir(_SHM) else f"{C6}/molmo2_cache/prefill_v6fin.pt"
MAIN_RUN = "20261108_123720_dsv6only_vlm_nodyn_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"; MAIN_CK = "last.pth"
PL, PV = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("latentcam", "vista4d"))
OUT_DEFAULT = f"{R}/results/run_main"


def resolve(v, subject, oc):
    """(video, subject, oc) → 기준 세그 key 와 앵커. oc 면 track 이 유효한 세그만."""
    d = f"{C6}/dynpose/{v}/da3"
    if not osp.isdir(d):
        raise SystemExit(f"v6 코퍼스에 영상이 없다: {v}")
    import numpy as np
    pr = json.load(open(f"{d}/prompts_vlmfin.json")); tr = np.load(f"{d}/target_track_oc.npz", allow_pickle=True)
    valid = {str(k): bool(x) for k, x in zip(tr["keys"], tr["valid"])}
    cam = json.load(open(f"{d}/prompts_cam_vlmfin.json")) if osp.isfile(f"{d}/prompts_cam_vlmfin.json") else {}
    rows = [(k, str(e.get("variant_id", "")).split("__")[0], e.get("anchor_label") or "") for k, e in pr.items() if k in cam]   # Molmo2 문장 캐시가 있는 세그 (코퍼스 세그 목록) 만
    cand = [(k, a, l) for k, a, l in rows if (not subject or subject in (a, l)) and (valid.get(k, False) or not oc)]
    if not cand:
        avail = sorted({f"{a} ({l})" for k, a, l in rows if valid.get(k, False)})
        raise SystemExit(f"{v}: subject '{subject}' 로 쓸 수 있는 세그가 없다 (oc={oc}). track 이 있는 subject: {avail}")
    if not oc:   # free: 원래 free 세그가 있으면 그것 (조건이 학습 때 free 와 같다)
        cand.sort(key=lambda x: cam.get(x[0], {}).get("grp") != "free")
    k, a, l = cand[0]
    return dict(key=k, anchor=a, label=l, base_preset=pr[k].get("preset"))


def build(jobs, work):
    """job 마다 링크 코퍼스 (가상 영상 이름 <video>-j<NN>) + Molmo2 캐시 (video 링크 · text 소형 prefill)."""
    import numpy as np, torch
    corp = f"{work}/corpus"; os.makedirs(f"{corp}/dynpose", exist_ok=True); os.makedirs(f"{work}/molmo2/video", exist_ok=True)
    meta = {r["chunk"]: r for r in csv.DictReader(open(f"{C6}/meta_dynpose.csv"))}; rows = []
    c = torch.load(PREFILL, map_location="cpu", weights_only=False, mmap=True)
    need = sorted({0} | {c["by_name"][f"dynpose_{j['video']}_{j['key']}"] for j in jobs if j["oc"]}); pos = {i: n for n, i in enumerate(need)}; by = {}
    for j in jobs:
        src, dst = f"{C6}/dynpose/{j['video']}", f"{corp}/dynpose/{j['vv']}"; os.makedirs(f"{dst}/da3", exist_ok=True)
        for f in os.listdir(src):
            if f != "da3" and not osp.lexists(f"{dst}/{f}"):
                os.symlink(osp.realpath(f"{src}/{f}"), f"{dst}/{f}")
        for f in os.listdir(f"{src}/da3"):
            if f.startswith("prompts") or osp.lexists(f"{dst}/da3/{f}"):
                continue
            if not j["oc"] and f in ("target_track_oc.npz", "subject_box_oc.npz"):   # free: 이 세그의 track·box 를 끈 사본
                z = dict(np.load(f"{src}/da3/{f}", allow_pickle=True)); vv = z["valid"].copy()
                vv[[str(x) for x in z["keys"]].index(j["key"])] = False; z["valid"] = vv; np.savez(f"{dst}/da3/{f}", **z)
            else:
                os.symlink(osp.realpath(f"{src}/da3/{f}"), f"{dst}/da3/{f}")
        e = dict(json.load(open(f"{src}/da3/prompts_vlmfin.json"))[j["key"]]); e["prompt_camera_with_scene_video"] = {"concise": j["text"]}
        e["run_main_custom"] = {k: j[k] for k in ("name", "subject", "oc")}
        if not j["oc"]:
            e["aim"] = "free"
        json.dump({j["key"]: e}, open(f"{dst}/da3/prompts_custom.json", "w"), ensure_ascii=False, indent=1)
        r = dict(meta[f"dynpose/{j['video']}"]); r["chunk"] = f"dynpose/{j['vv']}"; rows.append(r)
        q = f"{work}/molmo2/video/dynpose_{j['vv']}.pt"
        if not osp.lexists(q):
            if not osp.isfile(f"{MV}/dynpose_{j['video']}.pt"):
                raise SystemExit(f"Molmo2 video 캐시가 없다: {MV}/dynpose_{j['video']}.pt (/dev/shm 이 비워졌으면 다시 올려야 한다)")
            os.symlink(f"{MV}/dynpose_{j['video']}.pt", q)
        by[f"dynpose_{j['vv']}_{j['key']}"] = pos[c["by_name"][f"dynpose_{j['video']}_{j['key']}"] if j["oc"] else 0]
    with open(f"{corp}/meta_dynpose.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    open(f"{corp}/segs.txt", "w").write("".join(f"dynpose/{j['vv']}/{j['key']}\n" for j in jobs))
    o = {k: v for k, v in c.items() if not isinstance(v, (torch.Tensor, dict, list))}
    for k in ("emb", "emb_l21", "mask"):
        o[k] = c[k][need].clone()
    o["text"] = [c["text"][i] for i in need]; o["by_name"] = by
    torch.save(o, f"{work}/molmo2/prefill.pt")
    return corp


def infer(corp, work, gpu, seed, run=MAIN_RUN, ck=MAIN_CK):
    sets = [f"dl3dv_root={corp}", f"meta_csv={corp}/meta_dynpose.csv", f"train_seg_list={corp}/segs.txt", f"test_seg_list={corp}/segs.txt", "prompts_file=prompts_custom.json",
            "prompts_file_mix=null", "text_emb_cache_path=null", "text_emb_cache_mix_path=null"]
    cfg = open(f"{LC}/results/{run}/config.yaml").read()
    if "\npeav_layer: null" not in cfg:   # Molmo2 를 쓰는 모델만 캐시 경로를 준다 (T+G 처럼 visual 이 없는 모델에 주면 켜져 버린다)
        sets += [f"peav_video_cache_dir={work}/molmo2/video", f"peav_text_cache={work}/molmo2/prefill.pt"]
    env = {**os.environ, "PYTHONPATH": f"{LC}:{LC}/main", "OMP_NUM_THREADS": "8", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "EVAL_T5_CACHE": "1", "EVAL_T5_DEVICE": "cpu"}
    rc = subprocess.call([PL, "scripts/eval_testset.py", "--run", f"results/{run}", "--ckpt", ck, "--gpu", gpu, "--sample-seeds", str(seed), "--out", f"{work}/eval/seed{{seed}}",
                          "--noise-per-entry", "--skip-clatr", *sum([["--set", x] for x in sets], [])], cwd=LC, env=env, stdout=open(f"{work}/infer.log", "w"), stderr=subprocess.STDOUT)
    if rc:
        raise SystemExit(f"추론 실패 → {work}/infer.log")
    return f"{work}/eval/seed{seed}"


def save(j, ev, out, gpu):
    """가상 이름 → 원래 entry 이름으로 결과 폴더에 옮기고 depth warp."""
    d = f"{out}/{j['name']}"; p = f"{d}/pred/test"; os.makedirs(p, exist_ok=True)
    src, dst = f"dynpose_{j['vv']}_{j['key']}", f"dynpose_{j['video']}_{j['key']}"
    for suf in ("_transforms_pred.json", "_transforms_ref.json", "_caption.json"):
        if osp.isfile(f"{ev}/test/{src}{suf}"):
            shutil.copy2(f"{ev}/test/{src}{suf}", f"{p}/{dst}{suf}")
    if not osp.isfile(f"{p}/{dst}_transforms_pred.json"):
        print(f"[{j['name']}] 예측이 없다 (infer.log 확인)"); return False
    open(f"{d}/pred/test_valid.txt", "w").write(dst + "\n")
    foot = f"{'object-centric' if j['oc'] else 'free'} | {j['text']}"
    rc = subprocess.call([PV, "viz/render_pred_depth_warp.py", "--video", j["video"], "--entries", j["key"], "--name_prefix", "dynpose", "--eval_data", "/data1/cympyc1785/data/DynPose-100K",
                          "--cloud_source", "memory", "--eval_dir", f"Ours ({j.get('model_tag', 'main')})={d}/pred", "--corpus_root", C6, "--cloud_root", f"{DS}/out_dynpose_v5nd", "--no_reel", "--no_gt", "--footer", foot,
                          "--out_dir", f"{d}/warp"], cwd=DS, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=open(f"{d}/warp.log", "w"), stderr=subprocess.STDOUT)
    mp4 = sorted(f for f in os.listdir(f"{d}/warp") if f.endswith("__warp.mp4")) if osp.isdir(f"{d}/warp") else []
    if rc or not mp4:
        print(f"[{j['name']}] depth warp 실패 → {d}/warp.log"); return False
    shutil.copy2(f"{d}/warp/{mp4[0]}", f"{d}/{j['name']}__warp.mp4"); print(f"[{j['name']}] → {d}/{j['name']}__warp.mp4", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video"); ap.add_argument("--subject", default=""); ap.add_argument("--text"); ap.add_argument("--oc", type=int, default=1)
    ap.add_argument("--name", default=None); ap.add_argument("--jobs", default=None, help="tsv: name · video · subject · oc · text")
    ap.add_argument("--run", default=MAIN_RUN, help="latentcam/results 아래 run 폴더 (기본 main)"); ap.add_argument("--ckpt", default=MAIN_CK)
    ap.add_argument("--gpu", required=True); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--out", default=OUT_DEFAULT)
    a = ap.parse_args()
    assert a.gpu in list("012345"), "GPU 는 0~5 만"
    raw = list(csv.DictReader(open(a.jobs), delimiter="\t")) if a.jobs else [dict(name=a.name, video=a.video, subject=a.subject, oc=a.oc, text=a.text)]
    jobs = []
    for i, r in enumerate(raw):
        assert r.get("video") and r.get("text"), "video · text 는 필수"
        oc = bool(int(r.get("oc", 1))); info = resolve(r["video"], r.get("subject") or "", oc)
        name = r.get("name") or f"{r['video'][:8]}_{info['anchor'] or 'free'}_{re.sub('[^a-z0-9]+', '_', r['text'].lower())[:40].strip('_')}"
        jobs.append(dict(name=name, video=r["video"], subject=r.get("subject") or "", oc=oc, text=r["text"], vv=f"{r['video']}-j{i:02d}", **info))
    tag = "main" if a.run == MAIN_RUN else (re.search(r"nodrop_([A-Z]+)_", a.run).group(1) if re.search(r"nodrop_([A-Z]+)_", a.run) else a.run[:15])
    for j in jobs:
        j["model_tag"] = tag
    stamp = time.strftime("%Y%m%d_%H%M%S"); work = f"{R}/tmp/run_main/{stamp}_{os.getpid()}"; os.makedirs(work, exist_ok=True)   # pid: 같은 초에 두 job 이 뜨면 작업 폴더가 겹쳤다 (11-11)
    corp = build(jobs, work); ev = infer(corp, work, a.gpu, a.seed, a.run, a.ckpt); ok = 0
    for j in jobs:
        ok += save(j, ev, a.out, a.gpu)
        json.dump({**j, "model_run": a.run, "ckpt": a.ckpt, "seed": a.seed, "work": work, "made": stamp}, open(f"{a.out}/{j['name']}/job.json", "w"), ensure_ascii=False, indent=1)
    print(f"done {ok} / {len(jobs)} → {a.out}  (작업 폴더 {work})")


if __name__ == "__main__":
    main()
