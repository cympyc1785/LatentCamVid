"""(R931) 이 코드가 답하는 질문: VLM 문장으로 만든 기존 예측 궤적을 **태그 텍스트 CLaTr** (R787 채점기, tagtext_r10m 문장과 짝) 로 매기면 몇인가 — 표에 "CLaTr_tag" 열 추가.
예측은 그대로 두고 eval 폴더를 새로 만든다: test/<e>_transforms_{pred,ref}.json = 원본 symlink, _caption.json = 텍스트 판 (tag: tagtext_r10m prompts_tagtext.json[k].prompt_camera_with_scene_video.concise
= 채점기 학습 문장과 같은 필드, prepare_clatr_vista.py:119 / vlm: 원본 caption symlink = 검증용). 채점 = scripts/eval/clatr_score_dir.py (R878·R899 와 같은 명령).
사용: python tagclatr.py --arms name=evaldir,... [--texts tag,vlm] [--gpu 1]  →  tmp/r931/clatr/<ck>__<name>@<text>.json
      python tagclatr.py --stage table --table_in X.csv --table_out Y.csv --rows "csv행=name,..."   (CLaTr 열 바로 뒤에 CLaTr_tag)"""
import argparse, csv, glob, json, os, subprocess, sys, time
R = "/data1/cympyc1785/LatentCamVid"; LC = f"{R}/camera_generation/latentcam"; O = f"{R}/tmp/r931"
sys.path.insert(0, f"{LC}/scripts/eval")
import evsrc   # [11-14 nolink] env LCV_NOLINK=1 이면 build 가 symlink 대신 evsrc.json (기본 = 예전처럼 symlink)
PL = "/data1/cympyc1785/miniconda3/envs/latentcam/bin/python"
CL = f"{LC}/main/evaluate/CLaTr/results"
CKPTS = {"tagpl": None, "tag": f"{CL}/clatr_dynpose_v5f_r10m_tagtext/2026-11-05-13-50-52/trajectory-clip/cvksvej9/checkpoints/last.ckpt",   # tmp/r899/clatr_*.log
         "vlm": f"{CL}/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"}       # camera_generation/pipelines/r878/run.py CKPTS v6vlm
TAG = "/data1/cympyc1785/data/DynPose-LBM/tagtext_r10m/dynpose"
V6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/seg_list_dynpose_test_v6.txt"
log = lambda m: (print(time.strftime("[%m-%d %H:%M] ") + m, flush=True), open(f"{O}/run.out", "a").write(time.strftime("[%m-%d %H:%M] ") + m + "\n"))


def v6_names():
    return {"dynpose_" + l.split("/")[1] + "_" + l.split("/")[2] for l in open(V6).read().split()}


_tc = {}
TAG_DIR = ""   # [R990] --tag_dir (eval 모양 caption 폴더) 이면 tag 문장을 거기서 읽고 세그도 v6 로 거르지 않는다 (TRUMANS · CamxTime). 빈 값 = 예전 그대로.
def tag_text(e):
    if TAG_DIR:
        return json.load(open(f"{TAG_DIR}/test/{e}_caption.json"))["Concise Interaction"]
    vid, k = e[len("dynpose_"):].rsplit("_", 1)
    if vid not in _tc:
        _tc[vid] = json.load(open(f"{TAG}/{vid}/da3/prompts_tagtext.json"))
    return _tc[vid][k]["prompt_camera_with_scene_video"]["concise"]


_pc = {}
def tagpl_text(e):   # [대조] SOTA@tag (R820 tagpl · R899 채점) 이 쓴 문장 = v6_full prompts_tagpl.json[k].prompt_camera_with_scene_video.concise
    vid, k = e[len("dynpose_"):].rsplit("_", 1)
    if vid not in _pc:
        _pc[vid] = json.load(open(f"/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/dynpose/{vid}/da3/prompts_tagpl.json"))
    return _pc[vid][k]["prompt_camera_with_scene_video"]["concise"]


def build(name, src, text):
    d = f"{O}/ev/{name}@{text}"; os.makedirs(f"{d}/test", exist_ok=True)
    have = evsrc.names(src, "pred", prefix="dynpose_")   # 매니페스트 없으면 = sorted(glob(src/test/dynpose_*_transforms_pred.json)) 그대로
    if TAG_DIR and os.path.isfile(f"{src}/test_valid.txt"):   # [R990] 채점 세그 = 원 arm 의 test_valid 와 같게
        tv = set(open(f"{src}/test_valid.txt").read().split()); have = [e for e in have if e in tv]
    names = sorted(set(have) & v6_names()) if not TAG_DIR else sorted(e for e in have if os.path.isfile(f"{TAG_DIR}/test/{e}_caption.json"))
    if text == "tagpl":   # prompts_tagpl 에 없는 세그 2 개는 R899 처럼 빠진다 (n=6025)
        names = [e for e in names if e[len("dynpose_"):].rsplit("_", 1)[1] in _pc.setdefault(e[8:].rsplit("_", 1)[0], json.load(open(f"/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/dynpose/{e[8:].rsplit('_', 1)[0]}/da3/prompts_tagpl.json")))]
    if evsrc.nolink() or evsrc.is_view(src):   # [11-14] symlink 0 개 (src 가 매니페스트면 항상): pred·ref = src, caption = TAG_DIR (tag) | src (vlm) | 이 폴더 test/ 에 새 json (그 밖), feat = tag 공용 폴더
        import hashlib
        tagd = TAG_DIR and text == "tag"; cap = TAG_DIR if tagd else (src if text == "vlm" else ".")
        if cap == ".":
            for e in names:
                q = f"{d}/test/{e}_caption.json"
                if not os.path.lexists(q):
                    json.dump({"Concise Interaction": (tag_text if text == "tag" else tagpl_text)(e)}, open(q, "w"))
        fe = f"{O}/ev/_tagfeat_{hashlib.md5(os.path.realpath(TAG_DIR).encode()).hexdigest()[:8]}" if tagd else None
        if fe:
            for sub in ("seq", "token"):
                os.makedirs(f"{fe}/{sub}", exist_ok=True)
        evsrc.write(d, names, pred=src, ref=src, caption=cap, feat=fe, valid=names)
        log(f"build {name}@{text} n={len(names)} (src {len(have)}) [nolink]"); return d
    for e in names:
        for s in ("transforms_pred", "transforms_ref"):
            q = f"{d}/test/{e}_{s}.json"
            if not os.path.lexists(q): os.symlink(os.path.realpath(f"{src}/test/{e}_{s}.json"), q)
        q = f"{d}/test/{e}_caption.json"
        if not os.path.lexists(q) and TAG_DIR and text == "tag":   # [R990] 새 json 대신 tag 폴더 caption 으로 symlink (파일 수 절약)
            os.symlink(os.path.realpath(f"{TAG_DIR}/test/{e}_caption.json"), q)
        if not os.path.lexists(q):
            if text == "vlm": os.symlink(os.path.realpath(f"{src}/test/{e}_caption.json"), q)
            else: json.dump({"Concise Interaction": (tag_text if text == "tag" else tagpl_text)(e)}, open(q, "w"))
    if TAG_DIR and text == "tag":   # [R990] CLIP caption feature (seq/token) 는 tag 폴더 하나당 한 벌만 — arm 마다 symlink (파일 수 절약)
        import hashlib; sh_ = f"{O}/ev/_tagfeat_{hashlib.md5(os.path.realpath(TAG_DIR).encode()).hexdigest()[:8]}"
        for sub in ("seq", "token"):
            os.makedirs(f"{sh_}/{sub}", exist_ok=True)
            if not os.path.lexists(f"{d}/{sub}"): os.symlink(f"{sh_}/{sub}", f"{d}/{sub}")
    open(f"{d}/test_valid.txt", "w").write("\n".join(names) + "\n")
    log(f"build {name}@{text} n={len(names)} (src {len(have)})"); return d


def score(a):
    os.makedirs(f"{O}/clatr", exist_ok=True)
    for sp in a.arms.split(","):
        name, src = sp.split("=", 1)
        for t in a.texts.split(","):
            oj = f"{O}/clatr/{t}__{name}@{t}.json"
            if os.path.isfile(oj): log(f"skip {oj}"); continue
            d = build(name, src, t); t0 = time.time()
            rc = subprocess.call([PL, "scripts/eval/clatr_score_dir.py", f"{name}@{t}={d}", "--ckpt", CKPTS[t] or CKPTS["tag"], "--standardization", "dynpose49_d200", "--force", "--out_json", oj],
                                 cwd=LC, env={**os.environ, "CUDA_VISIBLE_DEVICES": a.gpu, "PYTHONPATH": ".:main", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
                                 stdout=open(f"{O}/logs/{name}@{t}.log", "w"), stderr=subprocess.STDOUT)
            log(f"clatr {name}@{t} rc={rc} {time.time() - t0:.0f}s" + (f" score={json.load(open(oj))[name + '@' + t]['clatr/clatr_score']}" if not rc else ""))


def table(a):
    m = dict(x.split("=", 1) for x in a.rows.split(";"))
    rows = list(csv.reader(open(a.table_in, encoding="utf-8-sig"))); h = rows[0]; i = h.index("CLaTr") + 1
    if a.override:   # "행=csv경로|그 csv 의 행 이름|옛 행 새 이름" — 행 값을 다른 csv 행으로 바꾸고, 옛 값은 새 이름으로 바로 아래에 남긴다
        tgt, rest = a.override.split("=", 1); src, srow, oldname = rest.split("|")
        sr = list(csv.reader(open(src, encoding="utf-8-sig"))); assert sr[0] == h, "열 순서 다름"
        new = next(r for r in sr[1:] if r[0] == srow); j = next(k for k, r in enumerate(rows) if r[0] == tgt)
        rows[j:j + 1] = [[tgt] + new[1:], [oldname] + rows[j][1:]]
    out = [h[:i] + ["CLaTr_tag"] + h[i:]]
    for r in rows[1:]:
        v = "-"
        if r[0] in m:
            f = f"{O}/clatr/tag__{m[r[0]]}@tag.json"; v = f"{json.load(open(f))[m[r[0]] + '@tag']['clatr/clatr_score']:.4f}"
        out.append(r[:i] + [v] + r[i:])
    assert not os.path.exists(a.table_out), f"{a.table_out} 이미 있음 (덮어쓰기 금지)"
    csv.writer(open(a.table_out, "w", newline="", encoding="utf-8")).writerows(out); log(f"table → {a.table_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="score"); ap.add_argument("--arms", default=""); ap.add_argument("--texts", default="tag")
    ap.add_argument("--gpu", default="1"); ap.add_argument("--table_in"); ap.add_argument("--table_out"); ap.add_argument("--rows", default=""); ap.add_argument("--override", default="")
    ap.add_argument("--tag_dir", default="")
    a = ap.parse_args(); TAG_DIR = a.tag_dir; {"score": score, "table": table}[a.stage](a)
