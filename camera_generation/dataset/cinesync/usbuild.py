"""이 코드가 답하는 질문: 고른 user study 세그 (tmp/usvista/items.json) 를 4 종 카메라 블라인드 설문 (한 화면: 열마다 depth warp 위 · Vista 아래, Q1–3 카메라 · Q4–6 영상) 으로 어떻게 내보이나?

[11-14 사용자] "카메라 생성 자체도 평가해야하니 기존처럼 텍스트 주고 depth warp 영상을 줘야 정확하게 평가" · "vista4d … artifact 나 hallucination" ·
"자연스러움, 저런 hallucination 같은걸 총체적으로 보라고" · "화질도 렉 안걸리게 저번처럼 적당히 낮추고" (tmp/userstudy_cf 와 같은 480 px · crf 30).
단계 (--stage 쉼표, 이어하기 = 있는 파일은 건너뜀):
  render  : 세그마다 라벨·footer 없는 depth warp 시트 (흰 빈 곳, 열 = SOURCE [GT] Ours E.T. GenDoP영상 GenDoP release) → tmp/userstudy_cf2/render/<name>/
            (예전 시트는 열 이름이 타일 안에 그려져 블라인드 crop 이 안 된다 → --no_labels 로 다시 굽는다, GPU --gpu)
  crop    : 시트에서 열마다 잘라 480 px 로 → public/v/<item>_{src,A..D}.mp4 · Vista video.mp4 → public/v/<item>_v{A..D}.mp4 (4 개 다 있을 때만)
  page    : public/items.json (문장 · 클립 경로만) + 비공개 tmp/userstudy_cf2/order.json (A..D → arm, attention 정답)
A..D 순서 = 세그마다 random.Random(<name>) 고정. 문장 = Ours eval 의 caption.json "Concise Interaction" (Ours 가 실제로 받은 문장).
Vista 가 다 끝난 뒤 `--stage crop,page` 만 다시 돌리면 Q3 가 채워진다.
"""
import argparse, glob, json, os, random, subprocess, sys

REPO = "/data1/cympyc1785/LatentCamVid"; DS = f"{REPO}/camera_generation/dataset"; O = f"{REPO}/tmp/userstudy_cf2"
PV = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"
FF = "/data1/cympyc1785/miniconda3/envs/latentcam/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
import sys as _s_, os.path as _o_; _s_.path.insert(0, _o_.dirname(_o_.abspath(__file__))); import cs_paths as CSP   # [12-02]
CS = CSP.V1; C6 = CSP.rebase("/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full")   # [12-02] CS = v1 store
VGEN = "/data1/cympyc1785/data/Vista4D-Eval-Data/eval_data/gen"; VRES = f"{REPO}/results/20261114_userstudy_final/vista"
ARMS = ["ours", "et", "gdv", "gdrel"]; GAP = 4
ATTN = ["71c36119_0", "dcd2c751_0"]
EXCLUDE = {"5d78_man_track_crane_up_s10", "car_track_dolly_in_look_at"}   # [11-15 사용자] track 류 두 개 뺌 → 20 문항 (q 번호는 items.json 순서 그대로 유지)   # attention: v6 test 세그 (GT 있음) 의 Q1 에 GT 카메라를 한 칸 넣은 추가 문항
sys.path.insert(0, f"{REPO}/camera_generation/latentcam/scripts/eval"); import evsrc  # noqa: E402
a = None


def log(m):
    print(m, flush=True); os.makedirs(O, exist_ok=True); open(f"{O}/build.log", "a").write(m + "\n")


def items():
    return json.load(open(f"{REPO}/tmp/usvista/items.json"))


def jobs():
    return {j["name"]: j for j in json.load(open(f"{REPO}/tmp/usfinal/jobs.json"))}


def nm(it):
    return f"{it['P']}_{it['video']}_{it['key']}"


def epath(d, n, kind):
    try:
        return evsrc.path(d, n, kind)
    except Exception:   # noqa: BLE001
        return f"{d}/test/{n}_transforms_{kind}.json" if kind != "caption" else f"{d}/test/{n}_caption.json"


def text_of(it):
    return json.load(open(epath(it["arms"]["ours"], nm(it), "caption")))["Concise Interaction"]


def is_v6(it):
    return it["name"] not in jobs()


# ------------------------------------------------------------------ render (라벨 없는 시트)
def st_render():
    J = jobs()
    for it in items():
        od = f"{O}/render/{it['name']}"
        if glob.glob(f"{od}/*__warp.mp4"): continue
        os.makedirs(od, exist_ok=True)
        cols = [(k, it["arms"][k]) for k in ARMS]
        if is_v6(it):
            m = json.load(open(f"{CS}/v6/{it['video']}/meta.json")); cloud = (m.get("src") or {}).get("cloud")
            croot = os.path.dirname(os.path.dirname(cloud)) if cloud else f"{DS}/out_dynpose_v5nd"
            extra = ["--corpus_root", C6, "--cloud_root", croot, "--eval_data", "/data1/cympyc1785/data/DynPose-100K", "--cloud_source", "npz" if cloud else "memory"]
            gt = []   # v6 = GT 열 포함 (attention 문항용)
        else:
            j = J[it["name"]]
            extra = ["--corpus_root", j["corpus"], "--cloud_root", j["graph"], "--eval_data", j["warp_ed"], "--cloud_source", j["cloud_source"]]
            gt = ["--no_gt"]
        cmd = [PV, f"{REPO}/tmp/r992/warp_lowmem.py", "--video", it["video"], *gt, *sum([["--eval_dir", f"{k}={d}"] for k, d in cols], []), *extra,
               "--entries", it["key"], "--name_prefix", it["P"], "--no_reel", "--no_labels", "--hole_color", "255,255,255", "--out_dir", od]
        rc = subprocess.call(cmd, cwd=DS, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "OMP_NUM_THREADS": "4", "LCV_NOLINK": "1"},
                             stdout=open(f"{od}/warp.log", "w"), stderr=subprocess.STDOUT)
        json.dump(dict(cols=(["source"] + ([] if gt else ["gt"]) + ARMS)), open(f"{od}/cols.json", "w"))
        log(f"render {it['name']} rc={rc}")


# ------------------------------------------------------------------ crop + encode
def probe(f):
    import imageio.v3 as iio
    fr = iio.imread(f, index=0, plugin="FFMPEG"); return fr.shape[1], fr.shape[0]


def enc(src, out, crop=None):
    if os.path.isfile(out): return
    vf = (f"crop={crop[0]}:{crop[1]}:{crop[2]}:0," if crop else "") + "scale=480:-2"
    t = out + ".tmp.mp4"
    subprocess.check_call([FF, "-v", "error", "-y", "-i", src, "-vf", vf, "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-profile:v", "main",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", t]); os.replace(t, out)


def order(it):
    o = ARMS[:]; random.Random(it["name"]).shuffle(o); return dict(zip("ABCD", o))


def vista_src(it, arm):
    for f in (f"{VRES}/{it['video']}/us_{it['name']}_{arm}/video.mp4", f"{VGEN}/{it['video']}/us_{it['name']}_{arm}/video_seed=52106.mp4"):
        if os.path.isfile(f): return f
    return None


def st_crop():
    V = f"{O}/public/v"; os.makedirs(V, exist_ok=True)
    for i, it in enumerate(items()):
        sheet = glob.glob(f"{O}/render/{it['name']}/*__warp.mp4")
        if not sheet: log(f"!! 시트 없음 {it['name']}"); continue
        cols = json.load(open(f"{O}/render/{it['name']}/cols.json"))["cols"]; W, H = probe(sheet[0]); n = len(cols); tw = (W - GAP * (n - 1)) // n
        x = {c: k * (tw + GAP) for k, c in enumerate(cols)}; od = order(it); q = f"q{i + 1:02d}"
        enc(sheet[0], f"{V}/{q}_src.mp4", (tw, H, x["source"]))
        for L, arm in od.items():
            enc(sheet[0], f"{V}/{q}_{L}.mp4", (tw, H, x[arm]))
        if "gt" in x: enc(sheet[0], f"{V}/{q}_gt.mp4", (tw, H, x["gt"]))
        vs = {L: vista_src(it, arm) for L, arm in od.items()}
        if all(vs.values()):
            for L, f in vs.items(): enc(f, f"{V}/{q}_v{L}.mp4")
        log(f"crop {q} {it['name']} tile {tw}x{H} vista {'ok' if all(vs.values()) else 'pending'}")


# ------------------------------------------------------------------ page data
def st_stack():
    """[11-15 사용자 "렌더랑 비디오랑 sync가 안맞아 그냥 vertical concat"] 렌더 (12 fps) 와 Vista (10 fps) 를 프레임 단위로 맞춰 (둘 다 49 장 → 12 fps) 위아래로 붙인 클립 v/<q>_s<L>.mp4."""
    import shutil
    FF = shutil.which("ffmpeg") or "/data1/cympyc1785/miniconda3/envs/latentcam/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    V = f"{O}/public/v"; n = 0
    for f in sorted(glob.glob(f"{V}/q*_vA.mp4")):
        q = os.path.basename(f)[:3]
        for L in "ABCD":
            r, v, o = f"{V}/{q}_{L}.mp4", f"{V}/{q}_v{L}.mp4", f"{V}/{q}_s{L}.mp4"
            if os.path.isfile(o) or not (os.path.isfile(r) and os.path.isfile(v)): continue
            subprocess.check_call([FF, "-v", "error", "-y", "-i", r, "-i", v, "-filter_complex",
                                   "[0:v]setpts=N/12/TB,scale=480:270[a];[1:v]setpts=N/12/TB,scale=480:270[b];[a][b]vstack=inputs=2,fps=12[o]",
                                   "-map", "[o]", "-frames:v", "49", "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", o]); n += 1
    log(f"stack {n} clips")


def st_page():
    V = f"{O}/public/v"; pub, priv = [], {}
    its = items()
    for i, it in enumerate(its):
        q = f"q{i + 1:02d}"
        if it["name"] in EXCLUDE or not os.path.isfile(f"{V}/{q}_A.mp4"): continue
        has_v = all(os.path.isfile(f"{V}/{q}_v{L}.mp4") for L in "ABCD")
        pub.append(dict(id=q, n=i + 1, text=text_of(it), src=f"v/{q}_src.mp4", cam={L: f"v/{q}_{L}.mp4" for L in "ABCD"},
                        vista=({L: f"v/{q}_v{L}.mp4" for L in "ABCD"} if has_v else None),
                        stack=({L: f"v/{q}_s{L}.mp4" for L in "ABCD"} if all(os.path.isfile(f"{V}/{q}_s{L}.mp4") for L in "ABCD") else None)))   # [11-15] 렌더 위·Vista 아래 한 클립 (st_stack)
        priv[q] = dict(name=it["name"], video=it["video"], key=it["key"], pick=it["pick"], order=order(it), text=text_of(it), vista=has_v)
    # attention: GT 를 한 칸 (Q1 만), 나머지 세 칸 = 그 세그의 baseline 3 개
    for k, nmx in enumerate(ATTN):
        idx = next((i for i, it in enumerate(its) if it["name"] == nmx), None)
        if idx is None: continue
        q0 = f"q{idx + 1:02d}"
        if not os.path.isfile(f"{V}/{q0}_gt.mp4"): continue
        o = order(its[idx]); inv = {v: L for L, v in o.items()}
        cand = [("gt", f"v/{q0}_gt.mp4")] + [(arm, f"v/{q0}_{inv[arm]}.mp4") for arm in ("et", "gdv", "gdrel")]
        rest = cand[1:]; random.Random("attn" + nmx).shuffle(rest)
        pos = "ABCD".index(random.Random("attn_pos").sample("ABCD", len(ATTN))[k])   # GT 칸 위치를 attention 문항마다 다르게
        cand = rest[:pos] + [cand[0]] + rest[pos:]; m = dict(zip("ABCD", cand)); qa = f"a{k + 1}"
        pub.append(dict(id=qa, n=90 + k + 1, text=text_of(its[idx]), src=f"v/{q0}_src.mp4", cam={L: u for L, (_, u) in m.items()}, vista=None, attn=True))
        priv[qa] = dict(attention=True, base=q0, name=nmx, order={L: arm for L, (arm, _) in m.items()}, expect_q1=next(L for L, (arm, _) in m.items() if arm == "gt"), check_q=1)   # 확인 문항 = Q1 만
    json.dump(pub, open(f"{O}/public/items.json", "w"), indent=1, ensure_ascii=False)
    json.dump(priv, open(f"{O}/order.json", "w"), indent=1, ensure_ascii=False)
    log(f"page items {sum(1 for p in pub if not p.get('attn'))} (vista {sum(1 for p in pub if p.get('vista'))}) + attention {sum(1 for p in pub if p.get('attn'))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="3"); a = ap.parse_args()
    for s in a.stage.split(","):
        globals()[f"st_{s}"]()
