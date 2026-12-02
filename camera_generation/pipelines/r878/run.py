"""이 코드가 답하는 질문: v6_full 학습 run 들 (+ SOTA·ablation eval 폴더) 을 v6_full test 7,392 (v6 6,027 · TRUMANS 1,365) 에서 텍스트 판 (VLM · rule) 별로 — part (v6 / tru / tru_mesh / full) × arm × text 의 CLaTr·caption·궤적·충돌·SiF 는?
(R878) 두 모드로 확실히 나눈다 (사용자 11-07 "추론 해야하는 것들 다 돌리고 한번에 재면 안되나?"):

  infer : (끝에 --post split,clatr,traj — scene 불필요 채점을 그 arm 만 바로, 작업 폴더는 score 와 공유)
          run 하나 × 텍스트 판마다 eval_testset 을 전량 한 번 (eval_chain --stages eval --skip_eval_clatr) → eval_my/<run>__last__seed42__v6full_<text>[__nodyninfer].
          끝나면 arm 등록부 (--registry, 기본 tmp/r878/arms.txt) 에 `<arm>@<text>=<eval_dir>` 한 줄을 남긴다.
          --dyn_probe: 추론 때만 dense geometry 의 dyn 채널 0 (--set depth_vid_dense_dyn=false; dataset_dl3dv._depth_vid_dense[_raw] 가 모양 그대로 0) → arm·폴더에 __nodyninfer.
  score : arm 목록 (`이름[@text]=eval_dir`, --arms 쉼표 / --arms_file 줄 단위, text 기본 vlm; vlm·rule 밖의 text 판은 --prompts_map 으로 SiF prompts 지정) 을 한꺼번에 채점. eval_dir 은 v6+TRUMANS 를 합친 폴더 (r844 의 eval/<b>_full 도 됨).
          단계 (--stages, 산출물 있으면 건너뜀):
            split : test/* 를 part (v6 / tru) 폴더로 심볼릭 링크 (<W>/parts/<arm>/ev_<part>)
            clatr : 채점기 3 개 (tmp/r844 CKPTS: v6vlm · v6mix · v5fall) × arm × part (v6 · tru · full=eval 폴더 그대로) — clatr_score_dir
            traj  : arm × part 별 traj_time_metrics
            scene : part × text 별 camera_generation/dataset/eval/scene_score.py (R879) — 충돌 shell·esdf (동적 프레임별, subject 포함, --esdf_cache graph)·knn
                    (+ tru 는 mesh) 와 SiF (점군 render, tru 는 + mesh) 를 scene 한 번 읽어 같이. 같은 text 의 arm 을 한 호출에 묶는다 (SiF prompts_name 이 text 별).
            table : results/20261107_v6full_eval/<tag>/table.tsv (arm × part × text). tru 행 = point cloud 판, tru_mesh 행 = GT mesh 판 (충돌 mesh: · SiF 를 sif: 열에).
                    full = CLaTr 은 합친 폴더 결과, traj·충돌·SiF 는 세그 수 가중 평균 (r844 와 같은 규칙).
예:
  python camera_generation/pipelines/r878/run.py infer --arm R812 --run 20261106_051951_dsv6full_..._trackxattn_oc --gpu 3 --texts vlm,rule
  python camera_generation/pipelines/r878/run.py score --tag all --arms_file tmp/r878/arms.txt --gpu 3
"""
import argparse, csv, glob, json, os, subprocess, time
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "cinesync")); import cs_paths as CSP   # [12-02] 루트 하나 (LCV_BASE) — 경로는 cs_paths 에서
R = CSP.REPO; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"
sys.path.insert(0, f"{LC}/scripts/eval")
import evsrc   # [11-14 nolink] env LCV_NOLINK=1 이면 split 이 symlink 대신 evsrc.json (기본 = 예전처럼 symlink)
C = CSP.CORPUS; SA = f"{C}/seg_list_dynpose_test.txt"
PL, PV = (CSP.py(e) for e in ("latentcam", "vista4d"))
RES0 = f"{R}/results/20261107_v6full_eval"
PARTS = {"v6": dict(graph=CSP.V6["graph"], eval_data=CSP.V6["eval"]),   # [11-26] CineSync (옛 out_dynpose_v5nd · DynPose-100K-nd), v6 cloud.npz 는 cs_paths.cloud_npz 가 옛 자리에서   # camera_generation/pipelines/r844/run.py PARTS 그대로
         "tru": dict(graph=CSP.TRU["graph"], eval_data=CSP.TRU["eval"])}
TEXTS = {"vlm": ("prompts_vlmfin.json", CSP.remap_path(f"{CSP.OLD_V6_FULL}/umt5_cache/text_len128_vlmfin.pt")),   # [11-26] vlmfin 만 CineSync 로 옮김
         "rule": ("prompts_v3ffin.json", CSP.remap_path(f"{CSP.OLD_V6_FULL}/umt5_cache/text_len128_v3ffin.pt"))}
CL = f"{LC}/main/evaluate/CLaTr/results"
CKPTS = {"v6vlm": f"{CL}/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt",   # camera_generation/pipelines/r844/run.py CKPTS 그대로
         "v6mix": f"{CL}/clatr_dynpose_v6_full_mix/2026-11-06-17-00-02/trajectory-clip/6vatxl7s/checkpoints/last.ckpt",
         "v5fall": f"{LC}/checkpoints/clatr_dynpose_v5f_all_v2_last.ckpt"}
CLK = ("clatr/fcd", "clatr/precision", "clatr/recall", "clatr/density", "clatr/coverage", "clatr/clatr_score", "captions/precision", "captions/recall", "captions/fscore")


def part_of(name):   # name = dynpose_<video>_<k> (파일 이름 앞머리도 됨)
    return "tru" if name[len("dynpose_"):].startswith("tru_") else "v6"


class Base:
    def __init__(s, a, O):
        s.a = a; s.O = O; os.makedirs(f"{O}/logs", exist_ok=True)

    def log(s, m):
        m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True); open(f"{s.O}/run.out", "a").write(m + "\n")

    def sh(s, tag, cmd, cwd=LC, env=None, check=True):
        s.log(f"start {tag}")
        e = {**os.environ, "CUDA_VISIBLE_DEVICES": s.a.gpu, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", **(env or {})}
        rc = subprocess.call(cmd, cwd=cwd, env=e, stdout=open(f"{s.O}/logs/{tag}.log", "w"), stderr=subprocess.STDOUT); s.log(f"{tag} rc={rc}")
        if rc and check:
            raise SystemExit(f"{tag} 실패 — {s.O}/logs/{tag}.log")
        return rc


# ============================== infer ==============================
class Infer(Base):
    def __init__(s, a):
        s.arm = a.arm + ("__nodyninfer" if a.dyn_probe and not a.arm.endswith("__nodyninfer") else "")
        super().__init__(a, a.work or f"{R}/tmp/r878/infer_{s.arm}")

    def ev(s, t):
        return s.a.eval_root.format(t=t) if s.a.eval_root else \
            f"{LC}/eval_my/{s.a.run}__{os.path.splitext(s.a.ckpt)[0]}__seed{s.a.seed}__v6full_{t}" + ("__nodyninfer" if s.a.dyn_probe else "")

    def run(s):
        for t in s.a.texts.split(","):
            pf, te = TEXTS[t]
            sets = [f"prompts_file={pf}", f"text_emb_cache_path={te}", "prompts_file_mix=null", "text_emb_cache_mix_path=null", f"test_seg_list={s.a.seg_list}"]
            sets += ["depth_vid_dense_dyn=false"] if s.a.dyn_probe else []
            sets += [x for x in (s.a.extra_sets or "").split(";") if x]   # [R968] 예 target_track_file=…;subject_box_file=… (기본 "" = 예전 그대로)
            os.makedirs(f"{s.O}/{t}", exist_ok=True)
            s.sh(f"infer_{t}", [PL, "-u", "scripts/eval/eval_chain.py", "--run", s.a.run, "--arm", s.arm, "--out", f"{s.O}/{t}", "--eval_dir", s.ev(t), "--gpu", s.a.gpu,
                                "--ckpt", s.a.ckpt, "--seed", s.a.seed, "--stages", "eval", "--skip_eval_clatr", *sum([["--set", x] for x in sets], []),
                                *(["--max_batches", s.a.max_batches] if s.a.max_batches else [])], env={"PYTHONPATH": f"{LC}:{LC}/main", "OMP_NUM_THREADS": "8"})
            n = len(open(f"{s.ev(t)}/test_valid.txt").read().split())
            line = f"{s.arm}@{t}={s.ev(t)}"
            old = open(s.a.registry).read().split("\n") if os.path.isfile(s.a.registry) else []
            if line not in old:
                open(s.a.registry, "a").write(line + "\n")
            s.log(f"infer {t}: {n} 세그 → {s.ev(t)} (등록부 {s.a.registry})")
            if s.a.post:   # scene 이 필요 없는 채점 (CLaTr·caption·궤적) 은 arm 마다 바로 — 충돌·SiF 는 score 모드에서 모아서
                sc = Score(s.a, specs=[line])
                for st in s.a.post.split(","):
                    s.log(f"post {st} {s.arm}@{t}"); getattr(sc, st)()


# ============================== score ==============================
class Score(Base):
    def __init__(s, a, specs=None):
        super().__init__(a, a.score_work or f"{R}/tmp/r878/score_{a.tag}")
        s.RES = a.res or f"{RES0}/{a.tag}"
        s.pmap = {**{t: v[0] for t, v in TEXTS.items()}, **dict(x.split("=", 1) for x in (a.prompts_map or "").split(",") if x.strip())}
        if specs is None:
            specs = [x for x in (a.arms or "").split(",") if x.strip()]
            if a.arms_file:
                specs += [l.strip() for l in open(a.arms_file) if l.strip() and not l.startswith("#")]
        s.arms = {}   # label → (name, text, eval_dir)
        for sp in specs:
            lab, d = sp.split("=", 1); name, t = (lab.split("@", 1) + ["vlm"])[:2]
            assert t in s.pmap, f"{sp}: text '{t}' 의 SiF prompts 파일을 --prompts_map {t}=<prompts_*.json> 로 줄 것"
            s.arms[lab] = (name, t, os.path.abspath(d))
        assert s.arms, "--arms / --arms_file 로 arm 을 줄 것"

    def pdir(s, lab, p):
        return s.arms[lab][2] if p == "full" else f"{s.O}/parts/{lab}/ev_{p}"

    def parts_of(s, lab):
        return [p for p in PARTS if os.path.isfile(f"{s.pdir(lab, p)}/test_valid.txt") and open(f"{s.pdir(lab, p)}/test_valid.txt").read().split()]

    def split(s):
        for lab, (_, _, d) in s.arms.items():
            names = open(f"{d}/test_valid.txt").read().split() if os.path.isfile(f"{d}/test_valid.txt") else evsrc.names(d, "pred")
            if evsrc.nolink() or evsrc.is_view(d):   # [11-14] symlink 0 개 (원 폴더가 매니페스트면 symlink 로는 못 만드므로 항상): part 폴더 = evsrc.json (pred·ref·caption = 원 eval 폴더, names = 원 폴더의 그 part 세그 전부) + test_valid.txt
                alln = [x for x in evsrc.all_names(d) if x.startswith("dynpose_")]
                for p in PARTS:
                    evsrc.write(s.pdir(lab, p), [x for x in alln if part_of(x) == p], pred=d)
            else:
                for p in PARTS:
                    os.makedirs(f"{s.pdir(lab, p)}/test", exist_ok=True)
                for f in glob.glob(f"{d}/test/dynpose_*"):
                    b = os.path.basename(f); q = f"{s.pdir(lab, part_of(b))}/test/{b}"
                    if not os.path.lexists(q):
                        os.symlink(os.path.realpath(f), q)
            n = {}
            for p in PARTS:
                sel = [x for x in names if part_of(x) == p]; n[p] = len(sel)
                open(f"{s.pdir(lab, p)}/test_valid.txt", "w").write("\n".join(sel) + ("\n" if sel else ""))
            s.log(f"split {lab} {n} (전체 {len(names)})")

    def clatr(s):
        for lab in s.arms:
            for p in [*s.parts_of(lab), *(["full"] if s.a.clatr_full else [])]:   # [R893] --clatr_full 0 이면 합친 폴더 CLaTr 생략 (기본 1 = 예전 그대로)
                d = f"{s.O}/{p}/clatr"; os.makedirs(d, exist_ok=True)
                for ck in s.a.ckpts.split(","):
                    oj = f"{d}/{ck}__{lab}.json"
                    if not os.path.isfile(oj):   # eval_chain clatr 단계와 같은 명령 (arm 마다 out_json 을 따로 두려고 직접)
                        s.sh(f"clatr_{p}_{ck}_{lab}", [PL, "scripts/eval/clatr_score_dir.py", f"{lab}={s.pdir(lab, p)}", "--ckpt", CKPTS[ck], "--standardization", "dynpose49_d200",
                                                       "--force", "--out_json", oj], env={"PYTHONPATH": ".:main"})

    def traj(s):   # arm 마다 따로 (infer 직후 arm 하나씩 돌리므로)
        for lab in s.arms:
            for p in s.parts_of(lab):
                out = f"{s.O}/{p}/traj/{lab}"
                if not os.path.isfile(f"{out}/summary.json"):
                    s.sh(f"traj_{p}_{lab}", [PL, "scripts/eval/traj_time_metrics.py", "--arm", f"{lab}={s.pdir(lab, p)}", "--corpus_root", C,
                                             "--graph_root", PARTS[p]["graph"], "--out", out])

    def scene(s):
        for p, cfg in PARTS.items():
            for t in s.pmap:
                labs = [l for l in s.arms if s.arms[l][1] == t and p in s.parts_of(l)]
                if not labs:
                    continue
                out = f"{s.O}/{p}/scene_{t}"
                coll = s.a.coll + (",mesh" if p == "tru" and s.a.mesh else "")
                sif = "render" + (",mesh" if p == "tru" and s.a.mesh else "")
                s.sh(f"scene_{p}_{t}", [PV, "-u", "eval/scene_score.py", *sum([["--arm", f"{l}={s.pdir(l, p)}"] for l in labs], []), "--out", out,
                                        "--graph_root", cfg["graph"], "--eval_data", cfg["eval_data"], "--esdf_cache", cfg["graph"], "--corpus", C,
                                        "--prompts_name", s.pmap[t], "--ref_eval_dir", s.pdir(labs[0], p), "--coll", coll, "--sif", sif if s.a.sif else "", "--workers", str(s.a.scene_workers)],
                     cwd=DS, env={"OMP_NUM_THREADS": "8"})

    def _row(s, lab, p):
        name, t, _ = s.arms[lab]
        r = {"arm": name, "text": t, "part": p, "n_eval": len(open(f"{s.pdir(lab, p)}/test_valid.txt").read().split()) if os.path.isfile(f"{s.pdir(lab, p)}/test_valid.txt") else 0}
        for ck in CKPTS:
            f = f"{s.O}/{p}/clatr/{ck}__{lab}.json"
            if os.path.isfile(f):
                m = list(json.load(open(f)).values())[0]
                for k in CLK:
                    r[f"{ck}:{k.split('/')[-1] if k.startswith('clatr') else 'cap_' + k.split('/')[-1][:1].upper()}"] = m.get(k)
        f = f"{s.O}/{p}/traj/{lab}/summary.json"
        if os.path.isfile(f):
            sm = json.load(open(f)).get(lab, {})
            for k in ("n", "ADE", "FDE", "rot_mean", "rpe1", "in_box", "in_box_gt"):
                r[f"traj:{k}"] = sm.get(k)
        sd = f"{s.O}/{p}/scene_{t}"
        for m in ("shell", "esdf", "knn", "mesh"):
            f = f"{sd}/coll_{m}/per_entry.csv"
            if os.path.isfile(f):
                X = [x for x in csv.DictReader(open(f)) if x["arm"] == lab]; ok = [x for x in X if not x.get("error")]
                r[f"{m}:n"] = len(ok); r[f"{m}:n_error"] = len(X) - len(ok)
                for k in ("coll_any", "coll_frac", "coll_static_frac", "coll_dyn_frac"):
                    v = [float(x[k]) for x in ok if x.get(k) not in (None, "")]
                    r[f"{m}:{k}"] = float(np.mean(v)) if v else None
                for k, src in (("coll_static_any", "coll_static_frac"), ("coll_dyn_any", "coll_dyn_frac")):   # [R896] 세그 단위 (49 프레임 중 한 프레임이라도 그 종류로 충돌) — per_entry *_frac = 프레임 수/T 라 >0 과 같다
                    v = [float(float(x[src]) > 0) for x in ok if x.get(src) not in (None, "")]
                    r[f"{m}:{k}"] = float(np.mean(v)) if v else None
        for src in ("sif", "sifmesh"):
            rows = [x for f in sorted(glob.glob(f"{sd}/{src}/chunk_*.json")) for x in json.load(open(f))["rows"] if x["arm"] == lab]
            if rows:   # memory sif-report-means: 전부 평균
                r[f"{src}:n"] = len(rows); r[f"{src}:in_frame_mean"] = float(np.mean([x["subject_in_frame"] for x in rows]))
                r[f"{src}:rate"] = float(np.mean([float(x["subject_in_frame"] >= 1.0) for x in rows]))
                v = [x["subject_visible_mean"] for x in rows if "subject_visible_mean" in x]
                r[f"{src}:vis_mean"] = float(np.mean(v)) if v else None
                r[f"{src}:hole_mean"] = float(np.mean([x["hole_fraction"] for x in rows]))
        return r

    def table(s):
        os.makedirs(s.RES, exist_ok=True); rows = []
        for lab in s.arms:
            ps = [s._row(lab, p) for p in s.parts_of(lab)]; rows += ps
            tr = next((x for x in ps if x["part"] == "tru"), None)
            if tr and (tr.get("mesh:n") or tr.get("sifmesh:n")):
                rows.append({k: tr[k] for k in ("arm", "text", "n_eval")} | {"part": "tru_mesh"} | {k: v for k, v in tr.items() if k.startswith("mesh:")}
                            | {"sif:" + k.split(":", 1)[1]: v for k, v in tr.items() if k.startswith("sifmesh:")})
            r = s._row(lab, "full")
            for pre in ("traj", "shell", "esdf", "knn", "sif"):
                nk = f"{pre}:n"; ws = [x for x in ps if x.get(nk)]
                if not ws:
                    continue
                N = sum(x[nk] for x in ws); r[nk] = N
                for k in {k for x in ws for k in x if k.startswith(pre + ":") and k != nk and isinstance(x.get(k), float)}:
                    r[k] = float(sum(x[k] * x[nk] for x in ws if x.get(k) is not None) / N)
                if f"{pre}:n_error" in ws[0]:
                    r[f"{pre}:n_error"] = sum(x.get(f"{pre}:n_error", 0) for x in ws)
            rows.append(r)
        order = {"v6": 0, "tru": 1, "tru_mesh": 2, "full": 3}
        rows.sort(key=lambda r: (order.get(r["part"], 9), r["text"], r["arm"]))
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(f"{s.RES}/{s.a.table_name}", "w") as fh:
            w = csv.DictWriter(fh, keys, delimiter="\t"); w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        if s.a.table_name == "table.tsv":   # [R896] 다른 이름 (예 table_seg.tsv, 기존 결과에 새 열만 덧붙여 다시 뽑기) 이면 inputs.json 을 건드리지 않는다
            json.dump(dict(arms=s.arms, texts=TEXTS, sif_prompts=s.pmap, clatr_ckpts=CKPTS, parts=PARTS, coll=s.a.coll, mesh=s.a.mesh, sif=s.a.sif), open(f"{s.RES}/inputs.json", "w"), indent=1)
        s.log(f"table → {s.RES}/{s.a.table_name} ({len(rows)} 행)")

    def run(s):
        for st in s.a.stages.split(","):
            s.log(f"== {st}"); getattr(s, st)()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["infer", "score"])
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--work", default=None); ap.add_argument("--res", default=None)              # smoke 때 tmp/r878/smoke 아래로
    ap.add_argument("--score_work", default=None)                                                # 채점 작업 폴더 (기본 tmp/r878/score_<tag>) — infer 의 post 와 score 가 공유
    ap.add_argument("--tag", default="all")
    ap.add_argument("--extra_sets", default="")                                                  # [R968] infer 추가 --set (세미콜론 구분)
    ap.add_argument("--registry", default=f"{R}/tmp/r878/arms.txt")                             # infer 가 쓰고 score 가 --arms_file 로 읽는다
    # infer
    ap.add_argument("--arm"); ap.add_argument("--run")                                           # run = latentcam/results 아래 폴더 이름
    ap.add_argument("--texts", default="vlm,rule"); ap.add_argument("--dyn_probe", action="store_true")
    ap.add_argument("--ckpt", default="last.pth"); ap.add_argument("--seed", default="42")
    ap.add_argument("--seg_list", default=SA); ap.add_argument("--max_batches", default=None)     # smoke 전용
    ap.add_argument("--eval_root", default=None)                                                 # eval 폴더 형식 ('{t}' = text), smoke 전용
    # score
    ap.add_argument("--post", default="split,clatr,traj")                                        # infer 직후 그 arm 만 (빈 문자열 = 안 함)
    ap.add_argument("--prompts_map", default=None)                                               # 추가 text 판의 SiF prompts (예 tag=prompts_tag.json)
    ap.add_argument("--arms", default=None); ap.add_argument("--arms_file", default=None)
    ap.add_argument("--stages", default="split,clatr,traj,scene,table")
    ap.add_argument("--ckpts", default="v6vlm,v6mix,v5fall"); ap.add_argument("--coll", default="shell,esdf,knn")
    ap.add_argument("--mesh", type=int, default=1); ap.add_argument("--sif", type=int, default=1)  # tru 의 GT mesh 판 · SiF 켬
    ap.add_argument("--scene_workers", type=int, default=2)
    ap.add_argument("--table_name", default="table.tsv")                                         # [R896] table 단계 출력 이름 (기본 그대로); 다른 이름이면 inputs.json 안 씀
    ap.add_argument("--clatr_full", type=int, default=1)                                          # [R893] 0 = full part CLaTr 생략
    a = ap.parse_args()
    if a.mode == "infer":
        assert a.arm and a.run, "infer 는 --arm --run"
        d = Infer(a); d.run(); d.log(f"=== R878 infer {d.arm} DONE ===")
    else:
        d = Score(a); d.run(); d.log(f"=== R878 score {a.tag} {a.stages} DONE ===")
