"""이 코드가 답하는 질문: v6 · TRUMANS · ReCam (rcx2) · CineScene (csx2) · CamxTime (cxk) 를 옮기기 쉽게 CineSync 한 곳에
"꼭 필요한 파일만" 실파일로 모으려면 무엇을 어디로 옮기나? (2026-11-26 사용자: mv, 원래 자리에 symlink 안 남김 — 파일 수 한도)

stage
  plan   : 규칙 → manifest.jsonl ({src 논리 경로, dst, cat}) — 아무것도 안 바꾼다
  check  : 각 항목의 실경로·크기·파일 수·충돌·worldtraj 접근 여부 → check.json
  apply  : 실경로를 dst 로 os.rename (같은 파일시스템 = 이름만 바꿈, 용량·inode 순증 0). 경로 안에 symlink 가 섞인 폴더는
           폴더를 만들고 항목별로 다시 옮긴다. 이미 옮겨진 실파일을 다른 논리 경로가 또 가리키면 hardlink (inode 증가 없음).
           한 줄씩 moves.log (TSV: kind src dst) 에 남긴다 — undo 근거.
  undo   : moves.log 를 거꾸로 되돌린다.
가중치 (umT5·VAE·main ckpt·CLaTr) 는 mv 하지 않고 copy (코드 트리 안 vendored·results 보호).
"""
import argparse, csv, json, os, shutil, sys

D = "/data1/cympyc1785/data"; R = "/data1/cympyc1785/LatentCamVid"; CS = f"{D}/CineSync"
DL = f"{D}/DynPose-LBM"; C6 = f"{DL}/latentcam_dynpose_v6_full"; GR = f"{R}/camera_generation/dataset"
WORK = f"{CS}/_migrate"
DA3 = ["pose.npz", "prompts_vlmfin.json", "prompts_cam_vlmfin.json", "prompts_vlm.json", "prompts_vlm_relab.json", "prompts_tagtext.json",
       "avg_scale_context_first_cam", "target_poses.npz", "target_track_oc.npz", "target_track_oc_relab.npz",
       "subject_box_oc.npz", "subject_box_oc_relab.npz", "dense_depth378.npz", "depth_vid36x64.npz"]
GRAPH = ["scene_graph.json", "esdf_cache.npz", "mesh_grid.npz", "geocalib_gravity.json", "box_height_var.json",
         "box_height_var_v6.json", "instance_desc_g20.json"]
EVD = ["recon_and_seg", "seg_instances", "seg_instances_static"]
SETS = {"recam": ("rc_first49_x2100_all", f"{R}/tmp/r998/sota_rc_first49_x2100_all_relab"),
        "cinescene": ("cs_first49_x2100_add", f"{R}/tmp/gdv54/csx2"),
        "camxtime": ("cx1k_first49", f"{R}/tmp/r998/sota_cx1k_first49_relab")}
SETS_TAG = {"recam": f"{R}/tmp/r998/sota_rc_first49_x2100_all_relab/text_tag", "cinescene": f"{R}/tmp/r998/sota_cs_first49_x2100_add/text_tag",
            "camxtime": f"{R}/tmp/r998/sota_cx1k_first49_relab/text_tag"}
WAN = f"{R}/video_generation/models/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B"
RUN = f"{R}/camera_generation/latentcam/results/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc"
COPY = [(f"{WAN}/models_t5_umt5-xxl-enc-bf16.pth", "_weights/umt5/models_t5_umt5-xxl-enc-bf16.pth"),
        (f"{WAN}/google/umt5-xxl", "_weights/umt5/google/umt5-xxl"),
        (f"{R}/camera_generation/latentcam/results/20261004_105708_camvae_c_repenc_lin/last.pth", "_weights/vae_c_repenc_lin/last.pth"),
        (f"{RUN}/config.yaml", "_weights/main/config.yaml"), (f"{RUN}/ckpts/last.pth", "_weights/main/last.pth"),
        (f"{R}/camera_generation/latentcam/checkpoints/clatr_dynpose_d200_s91_real_epoch149.ckpt", "_weights/clatr/clatr_dynpose_d200_s91_real_epoch149.ckpt")]


def plan():
    M = []
    add = lambda s, d, c: M.append(dict(src=s, dst=f"{CS}/{d}", cat=c))
    rows = [r["chunk"].split("/", 1)[1] for r in csv.DictReader(open(f"{C6}/meta_dynpose.csv"))]
    v6 = [v for v in rows if not v.startswith("tru_")]; tru = [v for v in rows if v.startswith("tru_")]
    v6test = sorted({l.split("/")[1] for l in open(f"{CS}/splits/v6_test.txt") if l.strip()})
    for ds, vids in (("v6", v6), ("trumans", tru)):
        for v in vids:
            for f in DA3:
                if os.path.lexists(f"{C6}/dynpose/{v}/da3/{f}"): add(f"{C6}/dynpose/{v}/da3/{f}", f"{ds}/corpus/dynpose/{v}/da3/{f}", "da3")
            add(f"{C6}/dynpose/{v}/images_4", f"{ds}/corpus/dynpose/{v}/images_4", "images")
            tl = f"{DL}/tagtext_r10m/dynpose/{v}/da3/prompts_tagtext.json"
            if ds == "v6" and os.path.lexists(tl) and not os.path.lexists(f"{C6}/dynpose/{v}/da3/prompts_tagtext.json"):
                add(tl, f"{ds}/corpus/dynpose/{v}/da3/prompts_tagtext.json", "da3")
    for v in v6test:
        for f in GRAPH:
            if os.path.lexists(f"{GR}/out_dynpose_v5nd/{v}/{f}"): add(f"{GR}/out_dynpose_v5nd/{v}/{f}", f"v6/graph/{v}/{f}", "graph")
        for e in EVD:
            if os.path.lexists(f"{D}/DynPose-100K-nd/eval_data/{e}/{v}"): add(f"{D}/DynPose-100K-nd/eval_data/{e}/{v}", f"v6/eval_data/{e}/{v}", "eval_data")
        add(f"{DL}/gendop_dynpose_v6_full_vlm/clip8x8_r945/{v}.npz", f"v6/baseline/gendop_clip8x8/{v}.npz", "baseline")
    for v in tru:
        for f in GRAPH:
            if os.path.lexists(f"{GR}/out_trumans/{v}/{f}"): add(f"{GR}/out_trumans/{v}/{f}", f"trumans/graph/{v}/{f}", "graph")
        for e in EVD:
            if os.path.lexists(f"{D}/TRUMANS-Lite/eval_data/{e}/{v}"): add(f"{D}/TRUMANS-Lite/eval_data/{e}/{v}", f"trumans/eval_data/{e}/{v}", "eval_data")
        if os.path.lexists(f"{DL}/gendop_dynpose_v6_full_vlm/clip8x8_r945/{v}.npz"):
            add(f"{DL}/gendop_dynpose_v6_full_vlm/clip8x8_r945/{v}.npz", f"trumans/baseline/gendop_clip8x8/{v}.npz", "baseline")
    BL = f"{D}/trumans/Data_release/Recordings_blend"; pre = {v.split("_")[1] for v in tru}
    for u in sorted(os.listdir(BL)):
        if u[:8] in pre: add(f"{BL}/{u}", f"trumans/blend/{u}", "blend")
    for f in ["meta_dynpose.csv", ".latentcam_index"] + [x for x in os.listdir(C6) if x.startswith("seg_list_")]:
        add(f"{C6}/{f}", f"v6/corpus/{f}", "corpus_root")
    add(f"{C6}/umt5_cache/text_len128_vlmfin.pt", "v6/corpus/umt5_cache/text_len128_vlmfin.pt", "global")
    add(f"{R}/tmp/r820/out/gendop/rgbd", "v6/baseline/gendop_rgbd", "baseline")
    for ds, (b, sd) in SETS.items():
        B = f"{D}/{b}"
        for f in os.listdir(f"{B}/corpus"):
            if f != "dynpose" and not f.startswith("molmo2"): add(f"{B}/corpus/{f}", f"{ds}/corpus/{f}", "corpus_root")
        for v in sorted(os.listdir(f"{B}/corpus/dynpose")):
            for f in DA3:
                if os.path.lexists(f"{B}/corpus/dynpose/{v}/da3/{f}"): add(f"{B}/corpus/dynpose/{v}/da3/{f}", f"{ds}/corpus/dynpose/{v}/da3/{f}", "da3")
            add(f"{B}/corpus/dynpose/{v}/images_4", f"{ds}/corpus/dynpose/{v}/images_4", "images")
            for f in GRAPH:
                if os.path.lexists(f"{B}/graph/{v}/{f}"): add(f"{B}/graph/{v}/{f}", f"{ds}/graph/{v}/{f}", "graph")
            for e in EVD:
                if os.path.lexists(f"{B}/eval/eval_data/{e}/{v}"): add(f"{B}/eval/eval_data/{e}/{v}", f"{ds}/eval_data/{e}/{v}", "eval_data")
            if os.path.lexists(f"{B}/gt/{v}.npz"): add(f"{B}/gt/{v}.npz", f"{ds}/gt/{v}.npz", "gt")
        for f in ("metadata.csv",):
            if os.path.lexists(f"{B}/eval/{f}"): add(f"{B}/eval/{f}", f"{ds}/eval_data/{f}", "eval_data")
        for f in ("select.json",):
            if os.path.lexists(f"{B}/{f}"): add(f"{B}/{f}", f"{ds}/{f}", "corpus_root")
        add(f"{sd}/clip8x8", f"{ds}/baseline/gendop_clip8x8", "baseline")
        add(SETS_TAG[ds], f"{ds}/baseline/text_tag", "baseline")
    os.makedirs(WORK, exist_ok=True)
    with open(f"{WORK}/manifest.jsonl", "w") as f:
        for m in M: f.write(json.dumps(m) + "\n")
    import collections; c = collections.Counter((m["dst"][len(CS) + 1:].split("/")[0], m["cat"]) for m in M)
    for k in sorted(c): print(k, c[k])
    print("항목", len(M))


def walk_stat(p):
    """실경로 p 아래 (symlink 따라감) 파일 수·바이트·폴더 안 symlink 수."""
    if os.path.isfile(p): return 1, os.path.getsize(p), 0
    n = b = l = 0
    for r, ds, fs in os.walk(p, followlinks=True):
        for x in ds + fs:
            if os.path.islink(os.path.join(r, x)): l += 1
        for x in fs:
            try: b += os.path.getsize(os.path.join(r, x)); n += 1
            except OSError: pass
    return n, b, l


def check(sample=0):
    M = [json.loads(l) for l in open(f"{WORK}/manifest.jsonl")]
    import collections, random
    miss, wt, dupdst, real_seen = [], [], [], collections.Counter()
    seen = set()
    for m in M:
        if m["dst"] in seen: dupdst.append(m["dst"])
        seen.add(m["dst"])
        if not os.path.exists(m["src"]): miss.append(m["src"]); continue
        rp = os.path.realpath(m["src"]); real_seen[rp] += 1
        if "worldtraj" in rp: wt.append(m["src"])
    pre = [m for m in M if os.path.lexists(m["dst"])]
    agg = collections.defaultdict(lambda: [0, 0, 0, 0])
    S = M if not sample else random.Random(0).sample(M, min(sample, len(M)))
    for m in S:
        if not os.path.exists(m["src"]): continue
        n, b, l = walk_stat(os.path.realpath(m["src"]))
        a = agg[(m["dst"][len(CS) + 1:].split("/")[0], m["cat"])]; a[0] += 1; a[1] += n; a[2] += b; a[3] += l
    k = len(M) / max(1, len(S))
    out = dict(n=len(M), missing=len(miss), missing_ex=miss[:20], worldtraj=wt, dup_dst=dupdst[:20], dst_exists=len(pre),
               shared_real=sum(1 for v in real_seen.values() if v > 1), sample=sample,
               agg={f"{a}/{c}": dict(items=v[0], files=int(v[1] * (k if sample else 1)), GB=round(v[2] * (k if sample else 1) / 1e9, 2), inner_links=v[3]) for (a, c), v in sorted(agg.items())})
    json.dump(out, open(f"{WORK}/check.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "agg"}, ensure_ascii=False)[:1500])
    for kk, v in out["agg"].items(): print(kk, v)


class Mover:
    def __init__(self, log):
        self.log = open(log, "a"); self.done = {}   # 실경로 → 옮겨간 dst

    def w(self, kind, s, d):
        self.log.write(f"{kind}\t{s}\t{d}\n"); self.log.flush()

    def has_links(self, p):
        for r, ds, fs in os.walk(p):
            for x in ds + fs:
                if os.path.islink(os.path.join(r, x)): return True
        return False

    def move(self, src, dst):
        if os.path.lexists(dst): return "exists"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        rp = os.path.realpath(src)
        if rp in self.done:                                   # 같은 실파일을 이미 옮김 → hardlink
            if os.path.isfile(self.done[rp]): os.link(self.done[rp], dst); self.w("link", self.done[rp], dst); return "link"
            return "dupdir"
        if not os.path.exists(src):
            return "missing"
        if "worldtraj" in rp: raise RuntimeError(f"worldtraj 금지 {src}")
        if os.path.isfile(rp) or not self.has_links(rp):
            os.rename(rp, dst); self.w("mv", rp, dst); self.done[rp] = dst; return "mv"
        os.makedirs(dst); self.w("mkdir", rp, dst)            # 폴더 안에 symlink → 항목별로
        for x in sorted(os.listdir(rp)):
            self.move(os.path.join(rp, x), os.path.join(dst, x))
        self.done[rp] = dst; return "split"


def apply(cats):
    M = [json.loads(l) for l in open(f"{WORK}/manifest.jsonl")]
    if cats: M = [m for m in M if m["cat"] in cats]
    mv = Mover(f"{WORK}/moves.log"); import collections; c = collections.Counter()
    for i, m in enumerate(M):
        c[mv.move(m["src"], m["dst"])] += 1
        if i % 5000 == 0: print(i, len(M), dict(c), flush=True)
    for s, d in COPY if (not cats or "weights" in cats) else []:
        d = f"{CS}/{d}"
        if os.path.lexists(d): continue
        os.makedirs(os.path.dirname(d), exist_ok=True)
        (shutil.copytree if os.path.isdir(s) else shutil.copy2)(os.path.realpath(s), d); mv.w("copy", s, d)
    print("끝", dict(c))


NM_DROP = ["jerk", "mspost_probe", "r1030seen", "r1056", "r557", "r577", "r588", "r614", "r641", "r642", "r645", "r649", "r700",
           "r719", "r789", "r912", "r942", "r949", "r976", "scenecap", "vae_viser", "viser", "viser798"]   # tmp_classify drop-candidate (pred 0)
NM_AGENT = ["_ck_*.tsv", "_evalmy_inodes.txt", "_tmpcode.txt", "_tc_files.txt", "_evsrc_list.txt"]


def plan_nomove():
    """[12-02] 사용자 "지우진 말고 한 곳에 옮겨놔줘. 그것만 안 옮기면 되니까" — 이전에서 뺄 것을 cs_paths.NOMOVE 아래
    BASE 기준 같은 상대 경로로. v6 images_4 (dynpose-100k video_input.mp4 에서 재생성) · v6 cloud.npz (recon 에서 memory 재생성) ·
    tmp 정리 후보 · tmp 낱개 로그 · agent 부산물. symlink 는 대상이 아니라 링크 자체를 옮긴다 (추론 카메라 원본 안 건드림)."""
    import glob, cs_paths as P
    M = []
    add = lambda s, c: M.append(dict(src=s, dst=P.nomove_mirror(s), cat=c))
    for v in sorted(os.listdir(f"{P.CORPUS}/dynpose")):
        if not v.startswith("tru_") and os.path.lexists(f"{P.CORPUS}/dynpose/{v}/images_4"): add(f"{P.CORPUS}/dynpose/{v}/images_4", "images_v6")
    for v in sorted(os.listdir(P.OLD_V6_GRAPH)):
        if os.path.lexists(f"{P.OLD_V6_GRAPH}/{v}/cloud.npz"): add(f"{P.OLD_V6_GRAPH}/{v}/cloud.npz", "cloud_v6")
    T = f"{P.REPO}/tmp"
    for d in NM_DROP:
        if os.path.lexists(f"{T}/{d}"): add(f"{T}/{d}", "tmp_drop")
    for x in sorted(os.listdir(T)):
        if os.path.isfile(f"{T}/{x}") and not os.path.islink(f"{T}/{x}") and (x.endswith((".log", ".out", ".png", ".tar")) or ".bak" in x):
            add(f"{T}/{x}", "tmp_loose")
    for g in NM_AGENT:
        for x in sorted(glob.glob(f"{T}/agent/{g}")): add(x, "agent_side")
    os.makedirs(f"{P.NOMOVE}/_log", exist_ok=True)
    with open(f"{P.NOMOVE}/_log/manifest.jsonl", "w") as f:
        for m in M: f.write(json.dumps(m) + "\n")
    import collections; print(dict(collections.Counter(m["cat"] for m in M)), "항목", len(M))


def apply_nomove():
    import collections, cs_paths as P
    M = [json.loads(l) for l in open(f"{P.NOMOVE}/_log/manifest.jsonl")]; c = collections.Counter()
    with open(f"{P.NOMOVE}/_log/moves.log", "a") as log:
        for i, m in enumerate(M):
            s, d = m["src"], m["dst"]
            if "worldtraj" in s: raise RuntimeError(f"worldtraj 금지 {s}")
            if not os.path.lexists(s): c["missing"] += 1; continue
            if os.path.lexists(d): c["exists"] += 1; continue
            os.makedirs(os.path.dirname(d), exist_ok=True); os.rename(s, d)       # 링크면 링크 자체 (realpath 아님)
            log.write(f"mv\t{s}\t{d}\n"); log.flush(); c[m["cat"]] += 1
            if i % 2000 == 0: print(i, len(M), dict(c), flush=True)
    print("끝", dict(c))


def undo(log=None):
    L = [l.rstrip("\n").split("\t") for l in open(log or f"{WORK}/moves.log")]
    for k, s, d in reversed(L):
        if k == "mv" and os.path.lexists(d) and not os.path.lexists(s): os.rename(d, s)
        elif k == "remv" and os.path.lexists(d) and not os.path.lexists(s):   # [11-26] 이전 뒤 재배치 (v6/corpus→corpus, tru_* 합치기)
            os.makedirs(os.path.dirname(s), exist_ok=True); os.rename(d, s)
        # unmv (副本 되돌림) · rmdir 은 할 일 없음: unmv 는 이미 원래 자리, rmdir 한 폴더는 remv 가 다시 만든다
        elif k == "link" and os.path.isfile(d): os.remove(d)
        elif k == "mkdir" and os.path.isdir(d) and not os.listdir(d): os.rmdir(d)
    print("undo", len(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["plan", "check", "apply", "undo", "plan_nomove", "apply_nomove", "undo_nomove"])
    ap.add_argument("--sample", type=int, default=0); ap.add_argument("--cats", default="")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    {"plan": plan, "check": lambda: check(a.sample), "apply": lambda: apply([x for x in a.cats.split(",") if x]), "undo": undo,
     "plan_nomove": plan_nomove, "apply_nomove": apply_nomove,
     "undo_nomove": lambda: (lambda P: undo(f"{P.NOMOVE}/_log/moves.log"))(__import__("cs_paths"))}[a.stage]()
