"""이 코드가 답하는 질문: 이미 채점한 세트 (ReCamMaster x600 · CineScene x600) 에서 일부 세그만 바뀌었을 때 (교체 · 추가), 바뀐 세그만 다시 추론·채점해 기존 세그별 결과에 끼우면 SOTA 표는 얼마인가?

[11-14 사용자] "recam 은 하나 충돌하던거 대체" · "채점도 바뀐 세그만 다시 평가" · "이전 채점 결과 쓸 수 있는건 최대한 써서 중복으로 안 돌아가게" ·
"이참에 돌리면서 복잡한거 있으면 표준화해서 정리". 세트별 차이는 config JSON (configs/<set>.json) 으로만 표현한다.
기존 eval 폴더·채점 산출물은 읽기만 한다 — 새 세그의 예측·채점은 전부 <work> (tmp/segswap/<set>) 와 새 이름 arm 폴더에.

행 생성 (바뀐 세그만, 각 행 원래 드라이버의 새 CLI 분기를 그대로 탄다):
  sotagap (etrel · gdrel · ref=static·gt)  : etss300 SG_ 와 같은 모듈 + S[ref|seg|E|gendop|O|tag_dir] 덮기
  etss300 infer · gdv54 infer               : --ref_eval_dir --seg_list --eval_root --gendop_root (--pred_dir) --tagx _segswap
  r1002 (pm3 mathgen · vlmfit llmfit · srccam): --split_list --ref_eval_dir --arm_sfx _segswap
  gj3 xinfer (Ours + J3)                    : --seglist --out
채점 (바뀐 세그만): clatr_score_dir (v6vlm) → preds.npy · tmp/r931/tagclatr.py (tag 문장) → preds.npy · scene_score esdf · box_sif (*_oc_relab) · subject_inview (memory cloud)
병합: latentcam/scripts/eval/swap_scores.py (clatr: preds.npy 세그 단위 교체 → eval_only 재집계 · csv: 행 교체) — drop = 빠진 세그.
표: FD↓ Coverage↑ CLaTr-Tag↑ F1↑ ESDF all/static/dyn (%) SiF visible sc/look_at (%) — camsteer xtable 과 같은 식.
  "+ steer" (C25x4) 행: 새 세그가 그 baseline 에서 충돌 (coll_any>0) 하지 않으면 steer 가 손대지 않으므로 c25x4 값 = pre 값. 충돌하면 blocker 로 보고.

사용: python camera_generation/pipelines/segswap/run.py --config camera_generation/pipelines/segswap/configs/rc_x600_relab.json --stage prep,rows,score,merge,table --gpu 1
  (--rows 쉼표로 일부 행만)
"""
import argparse, csv, glob, importlib.util, json, os, shutil, subprocess, sys, time

import numpy as np

R = "/data1/cympyc1785/LatentCamVid"; DS = f"{R}/camera_generation/dataset"; LC = f"{R}/camera_generation/latentcam"; PIPE = f"{R}/camera_generation/pipelines"
PL, PV, PG = (f"/data1/cympyc1785/miniconda3/envs/{e}/bin/python" for e in ("latentcam", "vista4d", "GenDoP"))
CLATR_V6VLM = f"{LC}/main/evaluate/CLaTr/results/clatr_dynpose_v6_full_vlm/2026-11-06-15-42-37/trajectory-clip/70aw7py9/checkpoints/last.ckpt"
SWAP = f"{LC}/scripts/eval/swap_scores.py"
a = None; C = None


def W(*x):
    return os.path.join(C["work"], *x)


def log(m):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True); os.makedirs(W(), exist_ok=True); open(W("run.log"), "a").write(m + "\n")


def sh(tag, cmd, cwd=R, env=None, gpu=None):
    os.makedirs(W("logs"), exist_ok=True); t0 = time.time()
    e = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "OMP_NUM_THREADS": "4", "LCV_NOLINK": "1", "CUDA_VISIBLE_DEVICES": a.gpu if gpu is None else gpu, **(env or {})}
    rc = subprocess.call(cmd, cwd=cwd, env=e, stdout=open(W("logs", f"{tag}.log"), "w"), stderr=subprocess.STDOUT)
    log(f"{tag} rc={rc} {time.time() - t0:.0f}s")
    if rc:
        raise RuntimeError(f"{tag} rc={rc} → {W('logs', tag + '.log')}")


def J(p, d=None):
    return json.load(open(p)) if os.path.isfile(p) else d


def new_names():
    return [f"dynpose_{l.split('/')[1]}_{l.split('/')[2]}" for l in open(C["seg_new"]).read().split()]


def aim(n):
    v, k = n[len("dynpose_"):].rsplit("_", 1)
    return J(f"{C['corpus']}/dynpose/{v}/da3/{C['prompts']}")[k].get("aim", "look_at")


def _load(name, path):   # = etss300 _load (__main__ 블록 제외)
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp)
    exec(compile(open(path).read().split('\nif __name__ == "__main__":')[0], path, "exec"), m.__dict__); return m


def SG():
    """sotagap 모듈 (etss300 SG_ 와 같은 경로) + 바뀐 세그 덮기 (sotagap REF/SEG 의 S[ref|seg] 분기)."""
    ES = _load("etss300", f"{PIPE}/etss300/run.py")
    ES.a = argparse.Namespace(set=C["set"], gpu=a.gpu, tagx="_segswap", limit=0, inv_chunks=1, ref_eval_dir=C["ref_new"], seg_list=C["seg_new"],
                              eval_root=W("eval"), gendop_root=W("gendop"))
    ES.log = lambda m: log("[es] " + m); sg = ES.SG_()
    sg.S["O"] = W("sg"); sg.S["tag_dir"] = W("text_tag"); os.makedirs(W("sg", "logs"), exist_ok=True)
    return sg


# ---------------------------------------------------------------- prep (CPU): tag 문장 폴더 · GenDoP 입력
def st_prep():
    if C.get("ref_src"):   # [CS] 바뀐 세그 (추가 59) 의 REF = 원래 Ours 폴더의 부분 매니페스트
        sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc
        ns = new_names(); q = C["ref_new"]; os.makedirs(q, exist_ok=True)
        evsrc.write_paths(q, ns, {kk: {n: os.path.realpath(evsrc.path(C["ref_src"], n, kk)) for n in ns} for kk in ("pred", "ref", "caption")}, valid=ns)
        log(f"prep ref subset {len(ns)} → {q}")
    if C.get("tag_dir"):   # tag 문장 폴더가 이미 전 세그를 가진 세트 (CS n600) → tag·GenDoP 입력 준비 안 함
        return
    T = {}
    for n in new_names():
        f = f"{C['tag_src']}/{n}_caption.json"; assert os.path.isfile(f), f"tag 문장 없음 {f}"; T[n] = J(f)["Concise Interaction"]
    d = W("text_tag", "test"); os.makedirs(d, exist_ok=True)   # = sotagap text_dir (REF caption 의 str 필드 → tag 문장)
    for n in new_names():
        js = J(f"{C['ref_new']}/test/{n}_caption.json")
        json.dump({k: (T[n] if isinstance(v, str) else v) for k, v in js.items()}, open(f"{d}/{n}_caption.json", "w"), ensure_ascii=False)
        shutil.copy(f"{C['ref_new']}/test/{n}_transforms_ref.json", f"{d}/{n}_transforms_ref.json")
    for n in new_names():   # GenDoP 입력 (원래 work/gendop 규약: rgbd/<v>/<k>/rgbd = _scene/<v> 프레임 0, text_motion captions_gendop) — 새 폴더에 복사
        v, k = n[len("dynpose_"):].rsplit("_", 1); q = W("gendop", "rgbd", v, k, "rgbd"); src = f"{C['gendop_src']}/rgbd/_scene/{v}"
        if not os.path.isdir(q):
            os.makedirs(q); [shutil.copy(f"{src}/{f}", f"{q}/{f}") for f in os.listdir(src)]
        cd = W("gendop", "text_motion", "dynpose", v, "da3", "captions_gendop"); os.makedirs(cd, exist_ok=True)
        t = J(f"{C['ref_new']}/test/{n}_caption.json"); t = next(x for x in t.values() if isinstance(x, str))
        json.dump({"Concise Interaction": t, "Movement": t, "Detailed": t, "source": "segswap prep (REF caption)"}, open(f"{cd}/{k}_caption.json", "w"), ensure_ascii=False)
    log(f"prep {len(T)} tag={list(T.values())[:1]}")


# ---------------------------------------------------------------- rows (바뀐 세그만 생성)
def row_et_rel():
    if not glob.glob(W("eval", "etrel_tag", "test", "*_transforms_pred.json")): SG().etrel()


def row_gd_rel():
    if not glob.glob(W("eval", "gdrel_tag", "test", "*_transforms_pred.json")):
        sg = SG(); sg.gendop("gdrel_tag", sg.CK_REL, W("text_tag"))


def row_ref():
    if not glob.glob(W("eval", "gt", "test", "*_transforms_pred.json")): SG().ref()


def _x(drv):
    return ["--ref_eval_dir", C["ref_new"], "--seg_list", C["seg_new"], "--eval_root", W("eval"), "--tagx", "_segswap"]


def row_et_ss300():
    if not glob.glob(W("eval", "etAbox_ss300", "test", "*_transforms_pred.json")):
        sh("et_ss300", [PG, "-u", f"{PIPE}/etss300/run.py", "--set", C["set"], "--stage", "infer", "--gpu", a.gpu, *_x("etss300"), "--inv_chunks", "1"])


def row_gdv54():
    if not glob.glob(W("eval", "gdv54", "test", "*_transforms_pred.json")):
        sh("gdv54", [PG, "-u", f"{PIPE}/gdv54/run.py", "--set", C["set"], "--stage", "infer", "--gpu", a.gpu, *_x("gdv54"), "--gendop_root", W("gendop"),
                     "--pred_dir", W("gdv54_pred"), "--inv_chunks", "1"])


def row_r1002():
    if all(glob.glob(f"{C['r1002_out'][k]}/test/*_transforms_pred.json") for k in ("pm3", "vlmfit", "srccam")): return
    sh("r1002", [PL, "-u", f"{PIPE}/r1002/run.py", "--data", C["set"], "--src", "vlm", "--mpm", "pm3", "--stage", "prov,mathgen,llmfit,srccam", "--gpu", a.gpu,
                 "--split_list", C["seg_new"], "--ref_eval_dir", C["ref_new"], "--arm_sfx", "_segswap"], env={"CUDA_VISIBLE_DEVICES": ""})


def row_j3():
    if not os.path.isfile(W("C", "j3", "test_valid.txt")):
        sh("j3", [PL, "-u", f"{PIPE}/gj3/run.py", "--stage", "xinfer", "--data", C["set"], "--gpu", a.gpu, "--seglist", C["seg_new"], "--out", W("C", "j3")],
           env={"CUDA_VISIBLE_DEVICES": ",".join("01234567")})


ROWGEN = {"et_rel": row_et_rel, "gd_rel": row_gd_rel, "ref": row_ref, "et_ss300": row_et_ss300, "gdv54": row_gdv54, "r1002": row_r1002, "j3": row_j3}


def st_rows():
    for k in (a.rows.split(",") if a.rows else C["rowgen"]):
        try:
            ROWGEN[k]()
        except Exception as ex:   # noqa: BLE001 — 한 행 실패는 기록하고 다음 행
            log(f"!! row {k}: {ex}")


# ---------------------------------------------------------------- steer (camsteer C25x4, 바뀐 세그만)
def st_steer():
    """config steer_jobs: [{name, farms{arm: eval 폴더}, names ("new" | "ref_all"), ours}] → camsteer --swap_json (full,fullfin) → <W>/steer_<name>/<arm>__C25x4 (+ steer_meta act_names)."""
    for jb in C.get("steer_jobs", []):
        full = W(f"steer_{jb['name']}"); farms = {x: d.replace("{W}", W()) for x, d in jb["farms"].items()}
        if all(os.path.isfile(f"{full}/{x}__C25x4/steer_meta.json") for x in farms): continue
        os.makedirs(full, exist_ok=True); sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc
        ns = new_names() if jb.get("names", "new") == "new" else open(f"{jb['ours']}/test_valid.txt").read().split()
        ns = sorted(n for n in ns if all(os.path.isfile(evsrc.path(d, n, "pred") or "") for d in farms.values()))
        open(f"{full}/names.txt", "w").write("\n".join(ns) + "\n")
        json.dump(dict(full=full, farms=farms, names_file=f"{full}/names.txt", ours=jb["ours"]), open(f"{full}/swap.json", "w"), indent=1)
        sh(f"steer_{jb['name']}", [PL, "-u", f"{PIPE}/camsteer/run.py", "--set", C["set"], "--stage", "full,fullfin", "--farms", ",".join(farms), "--eta", "0.5764", "--bs", "32",
                                   "--shard", "0", "--nshard", "1", "--swap_json", f"{full}/swap.json", "--gpu", a.gpu], env={"CUDA_VISIBLE_DEVICES": ""})
        for x in farms:
            log(f"steer {jb['name']} {x} act {J(f'{full}/{x}__C25x4/steer_meta.json', {}).get('act')}/{len(ns)}")


# ---------------------------------------------------------------- score (바뀐 세그만)
def new_dirs():
    return {r["key"]: r["new"].replace("{W}", W()) for r in C["rows"] if r.get("new")}


def row_names(k):
    """그 행에서 바뀐 세그: 기본 = 세트의 새 세그 · "act:<steer_meta.json>" = steer 가 실제로 바꾼 세그만 (나머지는 기존 pre 결과와 같다)."""
    r = next((r for r in C["rows"] if r["key"] == k), {}); spec = r.get("names", "new")
    if spec.startswith("act:"):
        return list(J(spec[4:].replace("{W}", W()), {}).get("act_names", []))
    return new_names()


def src_key(k):
    """steer 행에서 바뀐 세그를 steer 가 하나도 안 건드렸으면 (act ∩ 바뀐 세그 = ∅) 그 세그 값 = pre 행 값 → pre 행 (k[:-3]) 채점 재사용."""
    r = next((r for r in C["rows"] if r["key"] == k), {}); pre = k[:-3]
    if not k.endswith("_st") or not any(x["key"] == pre for x in C["rows"]) or r.get("names", "new") != "new":
        return k
    act = set(J(r["new"].replace("{W}", W()) + "/steer_meta.json", {}).get("act_names", ["?"]))
    return pre if not (act & set(row_names(k))) else k


def sub_dir(k, d):
    """바뀐 세그만 담은 evsrc 매니페스트 (W/sub/<k>) — 원래 폴더가 600 개여도 새 세그만 채점, 원래 폴더에는 안 씀."""
    sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc
    q = W("sub", k); ns = [n for n in row_names(k) if os.path.isfile(evsrc.path(d, n, "pred") or "")]
    if not os.path.isfile(f"{q}/evsrc.json"):
        os.makedirs(q, exist_ok=True); evsrc.write_paths(q, ns, {kk: {n: os.path.realpath(evsrc.path(d, n, kk)) for n in ns} for kk in ("pred", "ref", "caption")}, valid=ns)
    return q, ns


def L(k):   # scene_score 는 "gt"·"GT" 라벨을 예약어로 막는다 (기존 표도 gtcam)
    return "gtcam" if k == "gt" else k


def kinds(k):
    return next((r.get("only") for r in C["rows"] if r["key"] == k), None) or ["clatr", "tag", "coll", "box", "inv"]


def st_score():
    D = {}
    for k, d in new_dirs().items():
        if src_key(k) != k:
            log(f"score {k}: 바뀐 세그 steer act 없음 → {src_key(k)} 재사용"); continue
        if glob.glob(f"{d}/test/*_transforms_pred.json") or os.path.isfile(f"{d}/evsrc.json"):
            q, ns = sub_dir(k, d)
            if ns: D[k] = q
    miss = sorted(set(new_dirs()) - set(D)); log(f"score arms {sorted(D)} (세그 {len(new_names())}) · 예측 없음 {miss}")
    SC = W("sc"); os.makedirs(SC, exist_ok=True)
    cl = [k for k, q in D.items() if "clatr" in kinds(k) and not os.path.isfile(f"{q}/preds.npy")]   # [11-14 속도] CLaTr 한 호출 (모델 1 회 적재) — 행별 결과는 같다
    if cl:
        sh("clatr_" + "+".join(cl)[:80], [PL, "scripts/eval/clatr_score_dir.py", *[f"{k}={D[k]}" for k in cl], "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200",
                                          "--force", "--out_json", f"{SC}/clatr_{'+'.join(cl)[:80]}.json"], cwd=LC, env={"PYTHONPATH": ".:main"})
    todo = [k for k in D if "tag" in kinds(k) and not os.path.isfile(f"{R}/tmp/r931/ev/{C['tagpre']}_{k}@tag/preds.npy")]
    if todo:
        sh("tagclatr", [PL, "tagclatr.py", "--arms", ",".join(f"{C['tagpre']}_{k}={D[k]}" for k in todo), "--texts", "tag", "--gpu", a.gpu, "--tag_dir", C.get("tag_dir") or (W("text_tag") if os.path.isdir(W("text_tag")) else "")],   # [11-15] v6 = text_tag 폴더 없음 → "" (tagclatr 기본 tagtext_r10m). 예전엔 없는 폴더를 넘겨 세그 0 → merge 실패
           cwd=f"{R}/tmp/r931")
    X = ["--graph_root", C["graph"], "--eval_data", C["eval_data"], "--corpus", C["corpus"], "--prompts_name", C["prompts"], "--ref_eval_dir", C["ref_new"]]
    def done_old(f, k, col="arm"):   # 첫 실행의 묶음 파일에 이 행이 이미 있으면 다시 안 돈다 (재사용)
        return os.path.isfile(f) and any(r[col] == L(k) for r in csv.DictReader(open(f)))
    G = (a.gpus or a.gpu).split(","); tasks = []   # [11-14 속도] 행 (arm) 마다 scene·box·inview 를 GPU 들에 병렬 (GPU 당 2 개까지). 라벨 L(k)
    for k, q in D.items():
        ents = [n for n in row_names(k) if aim(n) == "look_at"]; ef = f"{SC}/ents_oc_{k}.txt"; open(ef, "w").write("\n".join(ents) + "\n")
        if "coll" in kinds(k) and not os.path.isfile(f"{SC}/scene/{k}/coll_esdf/per_entry.csv") and not done_old(f"{SC}/scene/coll_esdf/per_entry.csv", k):
            tasks.append((f"scene_{k}", lambda g, k=k, q=q: [PV, "-u", "eval/scene_score.py", "--arm", f"{L(k)}={q}", "--out", f"{SC}/scene/{k}", *X, "--coll", "esdf", "--sif", "",
                                                             "--workers", "2"]))
        if ents and "box" in kinds(k) and not os.path.isfile(f"{SC}/boxsif/{k}/rows.csv") and not done_old(f"{SC}/boxsif/rows.csv", k):
            os.makedirs(f"{SC}/boxsif", exist_ok=True); open(f"{SC}/boxsif/arms_{k}.txt", "w").write(f"{L(k)}={q}\n")
            tasks.append((f"boxsif_{k}", lambda g, k=k, ef=ef: [PV, "-u", "eval/box_sif.py", "--arms_file", f"{SC}/boxsif/arms_{k}.txt", "--entries", ef, *X[4:], "--track_file",
                                                                C["track_file"], "--box_file", C["box_file"], "--out", f"{SC}/boxsif/{k}", "--workers", "4", "--no_gt"]))
        if ents and "inv" in kinds(k) and not os.path.isfile(f"{SC}/inview/{k}/rows.csv") and not done_old(f"{SC}/inview/rows.csv", k):
            tasks.append((f"inview_{k}", lambda g, k=k, q=q, ef=ef: [PV, "-u", "eval/subject_inview.py", "--arm", f"{L(k)}={q}", "--entries", ef, "--out", f"{SC}/inview/{k}",
                                                                      "--gpu", g, "--workers", "1", "--threads", "4", *X, "--cloud_source", "memory"]))
    from concurrent.futures import ThreadPoolExecutor
    def run(i_t):
        i, (tag, mk) = i_t; g = G[i % len(G)]
        try:
            sh(tag, mk(g), cwd=DS, env={"OMP_NUM_THREADS": "8", "CUDA_VISIBLE_DEVICES": g}, gpu=g)
        except RuntimeError as ex:
            log(f"!! {ex}")
    with ThreadPoolExecutor(2 * len(G)) as ex:
        list(ex.map(run, enumerate(tasks)))


# ---------------------------------------------------------------- merge (swap_scores) · table
def _relabel(src, key_lab, new_lab, out):
    rows = [dict(r, arm=new_lab) for r in csv.DictReader(open(src)) if r["arm"] == key_lab] if os.path.isfile(src) else []
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return out if rows else None


def _cat(files, lab, out):   # 여러 조각 (inview c*/rows.csv) → 한 파일 (lab 행만)
    rows = [r for f in files for r in csv.DictReader(open(f)) if r["arm"] == lab]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return out


def merge_plan(name, b, k):
    """b = 기존 (base) 출처 dict · k = 새 세그 채점 이름 (None = 정합 확인) → swap_scores --jobs 항목 목록 · 읽을 출력 (m/<name>/)."""
    M = W("m", name); os.makedirs(M, exist_ok=True); SC = W("sc"); drop = ",".join(C.get("drop", [])) or ""
    k = src_key(k) if k else k   # steer 가 안 건드린 바뀐 세그 = pre 채점
    jobs, outs = [], {}
    for kind, base in (("clatr", b["preds"]), ("tag", b["tag_preds"])):
        add = ([W("sub", k, "preds.npy")] if kind == "clatr" else [f"{R}/tmp/r931/ev/{C['tagpre']}_{k}@tag/preds.npy"]) if (k and kind in kinds(k)) else []
        add = [x for x in add if os.path.isfile(x)]   # [11-15] 바뀐 세그 0 (steer act 없음) 이면 sub 채점이 없다 → 원래 값 그대로 (예전엔 FileNotFoundError 로 merge 전체 실패, rc s0 et_ss300)
        q = f"{M}/{kind}"; outs[kind] = q
        if not os.path.isfile(f"{q}/metrics.json"):
            jobs.append(dict(mode="clatr", base=base, add=add, drop=drop, out=q))
    pick = lambda per, old: per if os.path.isfile(per) else old   # 행별 파일 (새 판) · 없으면 첫 실행의 묶음 파일
    for kind, (bf, blab), nf, key in (("coll", b["coll"], pick(f"{SC}/scene/{k}/coll_esdf/per_entry.csv", f"{SC}/scene/coll_esdf/per_entry.csv"), "entry"),
                                      ("box", b["box"], pick(f"{SC}/boxsif/{k}/rows.csv", f"{SC}/boxsif/rows.csv"), "name"),
                                      ("inv", b["inv"], pick(f"{SC}/inview/{k}/rows.csv", f"{SC}/inview/rows.csv"), "name")):
        bfs = sorted(glob.glob(bf)) if "*" in bf else [bf]
        base = _cat(bfs, blab, f"{M}/{kind}_base.csv") if len(bfs) > 1 or kind == "inv" else _relabel(bfs[0], blab, blab, f"{M}/{kind}_base.csv")
        if kind == "inv" and b.get("inv_post"):   # steer 행 SiF visible = pre 위에 act 세그만 post (camsteer xtable 과 같음)
            pf, plab = b["inv_post"]; post = {r["name"]: r for f in sorted(glob.glob(pf)) for r in csv.DictReader(open(f)) if r["arm"] == plab}
            rows = [dict(post[r["name"]], arm=blab) if r["name"] in post else r for r in csv.DictReader(open(base))]
            with open(base, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        add = _relabel(nf, L(k), blab, f"{M}/{kind}_add.csv") if (k and kind in kinds(k)) else None
        jobs.append(dict(mode="csv", base=base, add=[add] if add else [], key=key, drop=drop, out=f"{M}/{kind}.csv")); outs[kind] = (f"{M}/{kind}.csv", blab)
    return jobs, outs


def merge_read(name, outs):
    out = {}
    for kind in ("clatr", "tag"):
        q = outs[kind]; out[kind] = {kk[4:] if kk.startswith("val/") else kk: v for kk, v in J(f"{q}/metrics.json", {}).items()} or None   # eval_only 키 = val/clatr/fcd …
        if out[kind] is None: raise RuntimeError(f"{q}/metrics.json 없음 (eval_only 실패) → logs/swap_all.log")
        out[kind]["n"] = J(f"{q}/swap_info.json", {}).get("total")
    for kind in ("coll", "box", "inv"):
        f, blab = outs[kind]; out[kind] = [r for r in csv.DictReader(open(f)) if r["arm"] == blab]
    return out


def merge_one(name, b, k, collided):   # 한 행만 (예전 호출 형태 유지)
    jobs, outs = merge_plan(name, b, k); jf = W("m", name, "jobs.json"); json.dump(jobs, open(jf, "w"), indent=1)
    sh(f"swap_{name}", [PL, SWAP, "--jobs", jf, "--workers", "2"], cwd=LC); return merge_read(name, outs)


def agg(o):
    Mn = lambda xs: (sum(xs) / len(xs)) if xs else None
    pc = lambda v: "-" if v is None else f"{100 * v:.2f}"; f4 = lambda v: "-" if v in (None, "") else f"{float(v):.4f}"
    c, t = o["clatr"] or {}, o["tag"] or {}
    ce = [r for r in o["coll"] if not r.get("error")]; iv = {r["name"]: float(r["inview_mean"]) for r in o["inv"] if r["inview_mean"] not in ("", "None", "nan")}
    la = [v for n, v in iv.items() if aim(n) == "look_at"]
    return dict(n=c.get("n") or "-", FD=f4(c.get("clatr/fcd")), Cov=f4(c.get("clatr/coverage")), Tag=f4(t.get("clatr/clatr_score")), F1=f4(c.get("captions/fscore")),
                esdf_all=pc(Mn([float(r["coll_any"]) for r in ce])), esdf_static=pc(Mn([float(float(r["coll_static_frac"]) > 0) for r in ce])),
                esdf_dyn=pc(Mn([float(float(r["coll_dyn_frac"]) > 0) for r in ce])), sif_sc=pc(Mn(list(iv.values()))), sif_la=pc(Mn(la)), n_coll=len(ce), n_inv=len(iv))


def new_coll(k):
    f = W("sc", "scene", "coll_esdf", "per_entry.csv")
    return {r["entry"]: float(r["coll_any"]) for r in csv.DictReader(open(f)) if r["arm"] == L(k) and not r.get("error")} if os.path.isfile(f) else {}


def st_merge():
    """[11-14 속도] 모든 행의 병합을 한 번에 계획 → swap_scores --jobs 한 호출 (eval_only 병렬) → 읽기·집계."""
    plans, allj = {}, []
    for r in C["rows"]:
        if a.rows and r["key"] not in a.rows.split(","): continue
        nm = r["key"] + ("_sanity" if a.sanity else ""); k = r["key"] if not a.sanity else None
        try:
            jobs, outs = merge_plan(nm, r["base"], k); plans[r["label"]] = (nm, outs, r["key"]); allj += jobs
        except Exception as ex:   # noqa: BLE001
            log(f"!! merge plan {r['key']}: {ex}")
    jf = W("m", f"jobs_all{'_sanity' if a.sanity else ''}.json"); os.makedirs(os.path.dirname(jf), exist_ok=True); json.dump(allj, open(jf, "w"), indent=1)
    try:
        sh("swap_all" + ("_sanity" if a.sanity else ""), [PL, SWAP, "--jobs", jf, "--workers", str(a.swap_workers)], cwd=LC)
    except RuntimeError as ex:
        log(f"!! swap_all: {ex}")
    res = {}
    for lab, (nm, outs, key) in plans.items():
        try:
            res[lab] = dict(agg(merge_read(nm, outs)), key=key)
        except Exception as ex:   # noqa: BLE001
            log(f"!! merge read {key}: {ex}")
    of = W("merged" + ("_sanity" if a.sanity else "") + ".json")
    old = J(of, {}) if a.rows else {}; old.update(res); json.dump(old, open(of, "w"), indent=1, ensure_ascii=False)
    for l, v in res.items():
        print(l, v)


def st_table():
    res = J(W("merged.json")); H = ["model", "n", "FD ↓", "Coverage ↑", "CLaTr-Tag ↑", "F1 ↑", "ESDF all", "ESDF static", "ESDF dyn", "SiF visible (sc) ↑", "SiF visible (look_at) ↑"]
    rows = [H] + [[l, str(v.get("n", "-")), v.get("FD", "-"), v.get("Cov", "-"), v.get("Tag", "-"), v.get("F1", "-"), v.get("esdf_all", "-"), v.get("esdf_static", "-"),
                   v.get("esdf_dyn", "-"), v.get("sif_sc", "-"), v.get("sif_la", "-")] for l, v in res.items()]
    os.makedirs(C["res"], exist_ok=True); of = f"{C['res']}/{C['set']}_table.csv"
    with open(of, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    json.dump(dict(config=a.config, cfg=C, new=new_names(), drop=C.get("drop", [])), open(f"{C['res']}/{C['set']}_config.json", "w"), indent=1, ensure_ascii=False)
    log(f"table → {of}"); print(open(of).read())


def st_steer_table():
    """[11-14 사용자 "다 steering 적용한걸로"] 최종 표: baseline = "+ steer" (C25x4) 행 · Ours = Ours + J3 · Source camera (steer 없음) · 참고 Static · GT.
    config steer_table = [{label, src: "merged:<라벨>" | "csv:<경로>:<model 열 값>"}] · steer_na = {라벨: [열…]} (N/A 사유는 config 에)."""
    M_ = J(W("merged.json"), {}); H = ["model", "n", "FD ↓", "Coverage ↑", "CLaTr-Tag ↑", "F1 ↑", "ESDF all", "ESDF static", "ESDF dyn", "SiF visible (sc) ↑", "SiF visible (look_at) ↑", "source"]
    K = ["FD", "Cov", "Tag", "F1", "esdf_all", "esdf_static", "esdf_dyn", "sif_sc", "sif_la"]; rows = [H]
    for e in C["steer_table"]:
        src = e["src"]
        if src.startswith("merged:"):
            v = M_.get(src[7:])
            if not v: log(f"!! steer_table {e['label']}: merged 에 {src[7:]} 없음"); continue
            vals = [str(v.get("n", "-"))] + [v.get(k, "-") for k in K]
        else:
            _, f, mdl = src.split(":", 2); r = next(x for x in csv.DictReader(open(f)) if x["model"] == mdl)
            vals = ["600"] + [r["FD"], r["Coverage"], r["CLaTr_tag"], r["F1"], r["ESDF all"], r["ESDF static"], r["ESDF dyn"], r["SiF visible"], r["SiF visible"]]
        for col in C.get("steer_na", {}).get(e["label"], []):
            vals[1 + K.index(col)] = "N/A"
        rows.append([e["label"], *vals, src])
    of = f"{C['res']}/{C['set']}_steer_table.csv"; os.makedirs(C["res"], exist_ok=True)
    with open(of, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    log(f"steer_table → {of}"); print(open(of).read())


# ---------------------------------------------------------------- div (multi-seed raw diversity, 바뀐 세그만 생성)
def _xs():
    """ms5 xset 모듈 (rc·cs 경로 규칙 ev()) — 읽기만."""
    XS = _load("xset", f"{PIPE}/ms5/xset.py"); XS.a = argparse.Namespace(set=C["set"], arm=None, seed=42, limit=0); XS.S = XS.SETS[C["set"]]; return XS


def div_gen(arm, sd):
    """새 세그를 arm·seed 로 생성 → <W>/ms/<arm>/s<seed>/... (ms5 xset infer_* 와 같은 인자)."""
    o = W("ms", arm, f"s{sd}"); os.makedirs(o, exist_ok=True)
    if arm == "ours":
        ev = f"{o}/eval"
        if not os.path.isfile(f"{ev}/test_valid.txt"):
            cor = C["corpus"]; sl = C["seg_new"]
            sets = [f"dl3dv_root={cor}", f"meta_csv={cor}/meta_dynpose.csv", f"train_seg_list={sl}", f"test_seg_list={sl}", f"prompts_file={C['prompts']}", "prompts_file_mix=null",
                    "text_emb_cache_path=null", "text_emb_cache_mix_path=null", "depth_vid_dense_dir=null", f"target_track_file={C['track_file']}", f"subject_box_file={C['box_file']}"]
            sh(f"ms_ours_s{sd}", [PL, "-u", "scripts/eval_testset.py", "--run", f"results/{C['ours_run']}", "--ckpt", "last.pth", "--sample-seed", str(sd), "--gpu", a.gpu, "--out", ev,
                                  "--skip-clatr", "--batch-size", "32", "--noise-per-entry", *sum([["--set", x] for x in sets], [])], cwd=LC,
               env={"PYTHONPATH": f"{LC}:{LC}/main", "EVAL_T5_DEVICE": "cpu", "OMP_NUM_THREADS": "16", "CUDA_VISIBLE_DEVICES": ",".join("01234567")})
        return ev
    if arm in ("et_rel", "gd_rel"):
        ev = f"{o}/{'etrel_tag' if arm == 'et_rel' else 'gdrel_tag'}"
        if not glob.glob(f"{ev}/test/*_transforms_pred.json"):
            sg = SG(); sg.S.update(O=o, E=o); os.makedirs(f"{o}/logs", exist_ok=True); sg.a.seed = sd
            if arm == "et_rel":
                sg.etrel()
            else:
                sg.gendop("gdrel_tag", sg.CK_REL, W("text_tag"), ("--seed", str(sd)))   # = ms5 infer_gd_rel (뒤 --seed 가 이김)
        return ev
    if arm in ("et_ss300", "gdv54"):
        ev = f"{o}/{'etAbox_ss300' if arm == 'et_ss300' else 'gdv54'}"
        if not glob.glob(f"{ev}/test/*_transforms_pred.json"):
            x = ["--ref_eval_dir", C["ref_new"], "--seg_list", C["seg_new"], "--eval_root", o, "--tagx", f"_segswap_s{sd}", "--seed", str(sd), "--inv_chunks", "1"]
            if arm == "gdv54": x += ["--gendop_root", W("gendop"), "--pred_dir", f"{o}/pred"]
            sh(f"ms_{arm}_s{sd}", [PG, "-u", f"{PIPE}/{'etss300' if arm == 'et_ss300' else 'gdv54'}/run.py", "--set", C["set"], "--stage", "infer", "--gpu", a.gpu, *x])
        return ev
    raise RuntimeError(f"div_gen {arm}: VLM preset (r1def) 예측이 새 세그에 없음 — VLM 서버 필요 (blocker)")


def _extract(q, d, ns, ref, mu=False):
    """q = 매니페스트 (pred = d, ref·caption = ref) → clatr_score_dir (mu=True 면 μ 잠재, +model.sample_mean=true)."""
    sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc
    if os.path.isfile(f"{q}/preds.npy"): return f"{q}/preds.npy"
    os.makedirs(q, exist_ok=True)
    sm = {"pred": {n: os.path.realpath(evsrc.path(d[n] if isinstance(d, dict) else d, n, "pred")) for n in ns}}
    for kk in ("ref", "caption"):
        sm[kk] = {n: os.path.realpath(evsrc.path(ref[n] if isinstance(ref, dict) else ref, n, kk)) for n in ns}
    evsrc.write_paths(q, ns, sm, valid=ns)
    sh(f"x_{os.path.relpath(q, W()).replace('/', '_')}", [PL, "scripts/eval/clatr_score_dir.py", f"x={q}", "--ckpt", CLATR_V6VLM, "--standardization", "dynpose49_d200", "--force",
                                                         "--out_json", f"{q}.json"], cwd=LC, env={"PYTHONPATH": ".:main", **({"CLATR_EXTRA": "+model.sample_mean=true"} if mu else {})})
    return f"{q}/preds.npy"


def st_div():
    """600 세그 diversity = 기존 ms5 seed 결과 (599, 빠진 세그 drop) + 새 세그 (arm × seed 새로 생성). 임베딩 두 판: sampled (ms5 와 같은 규약) · μ (결정적, --div_mu)."""
    sys.path.insert(0, f"{PIPE}/ms5"); import divmetrics as DM
    sys.path.insert(0, f"{LC}/scripts/eval"); import evsrc
    XS = _xs(); D_ = C["div"]; seeds = D_["seeds"]; drop = set(C.get("drop", [])); NEW = new_names(); res = {}
    old = [n for n in XS.names() if n not in drop]; ns = sorted(set(old) | set(NEW)); log(f"div 세그 {len(ns)} (old {len(old)} · new {NEW} · drop {sorted(drop)})")
    for arm in D_["arms"]:
        try:
            ev_new = {sd: (D_["exist"].get(f"{arm}:{sd}", "").replace("{W}", W()) or div_gen(arm, sd)) for sd in seeds}
        except Exception as ex:   # noqa: BLE001
            log(f"!! div {arm}: {ex}"); res[arm] = dict(blocker=str(ex)); continue
        E, Ps, Rs = {}, {}, {}
        for sd in seeds:
            XS.a.seed = sd; ev_old = XS.ev(arm, sd)
            path = {n: (ev_new[sd] if n in NEW else ev_old) for n in ns}
            add = _extract(W("div", "new", arm, f"s{sd}"), ev_new[sd], NEW, C["ref_new"])
            q = W("div", "m", arm, f"s{sd}")
            if not os.path.isfile(f"{q}/preds.npy"):
                sh(f"div_swap_{arm}_s{sd}", [PL, SWAP, "clatr", "--base", f"{XS.xb(arm, sd)}/mir/preds.npy", "--add", add, "--drop", ",".join(sorted(drop)), "--out", q], cwd=LC)
            pf = f"{q}/preds.npy"
            if a.div_mu:
                refm = {n: (C["ref_new"] if n in NEW else XS.REF()) for n in ns}
                pf = _extract(W("div", "mu", arm, f"s{sd}"), path, ns, refm, mu=True)
            d = np.load(pf, allow_pickle=True).item(); lat = d["m_pred_latents"]; lat = lat.numpy() if hasattr(lat, "numpy") else np.asarray(lat)
            nm_ = lambda x: os.path.basename(x).split("_transforms_pred")[0]
            E[sd] = dict(zip([nm_(x) for x in d["pred_filenames"]], lat)); Ps[sd], Rs[sd] = {}, {}
            for n in ns:
                X_ = np.array([f["transform_matrix"] for f in json.load(open(evsrc.path(path[n], n, "pred")))["frames"]], np.float64); A_ = np.linalg.inv(X_[0])[None] @ X_
                Ps[sd][n], Rs[sd][n] = A_[:, :3, 3], A_[:, :3, :3]
        Sx = {n: float(json.load(open(f"{C['corpus']}/dynpose/{n[len('dynpose_'):].rsplit('_', 1)[0]}/da3/avg_scale_context_first_cam/{n.rsplit('_', 1)[1]}.json"))) for n in ns}
        er = [DM.seg_emb([E[sd][n] for sd in seeds]) for n in ns if all(n in E[sd] for sd in seeds)]
        tr = [DM.seg_traj([Ps[sd][n] for sd in seeds], [Rs[sd][n] for sd in seeds], Sx[n]) for n in ns]
        res[arm] = DM.aggregate(er, tr); res[arm]["has_old_drop"] = any(n in drop for sd in seeds for n in E[sd]); log(f"div {arm} {res[arm]}")
    of = f"{C['res']}/{C['set']}_diversity{'_mu' if a.div_mu else ''}.json"; os.makedirs(C["res"], exist_ok=True)
    json.dump(dict(res=res, n=len(ns), seeds=seeds, emb="mu (sample_mean)" if a.div_mu else "sampled (ms5 규약)", new=NEW, drop=sorted(drop)), open(of, "w"), indent=1)
    log(f"div → {of}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--stage", required=True); ap.add_argument("--gpu", default="1")
    ap.add_argument("--rows", default=""); ap.add_argument("--swap_workers", type=int, default=6); ap.add_argument("--gpus", default="", help="score: 행별 scene·box·inview 를 이 GPU 들에 병렬 (예 0,1,2; 비우면 --gpu 하나로 순서대로)"); ap.add_argument("--div_mu", action="store_true", help="div: μ 잠재 (sample_mean) 로 600 세그 다시 추출"); ap.add_argument("--sanity", action="store_true", help="merge: 바뀐 세그 없이 (add·drop 없음) 기존 표 값 재현 확인")
    a = ap.parse_args(); C = json.load(open(a.config))
    if C.get("split"):   # [11-14 표준화] 세트 세그 목록 = CineSync split (SPECS §1·§6). 이 표의 세그 = 그 split 인지 시작할 때 확인한다 (다르면 멈춤)
        sys.path.insert(0, "/data1/cympyc1785/LatentCamVid/camera_generation/dataset/cinesync"); import source as _CS
        if _CS.use() and C.get("split_check_ref"):
            _sp = {f"dynpose_{l.split('/')[1]}_{l.split('/')[2]}" for l in _CS.split_lines(C["split"])}
            _rf = set(open(C["split_check_ref"]).read().split()); _drop = set(C.get("drop", [])); _new = {f"dynpose_{l.split('/')[1]}_{l.split('/')[2]}" for l in open(C["seg_new"]).read().split()}
            _u = (_rf - _drop) | _new
            assert _u == _sp, f"segswap 세그 ({len(_u)}) ≠ CineSync {C['split']} ({len(_sp)}): 빠짐 {sorted(_sp - _u)[:3]} 남음 {sorted(_u - _sp)[:3]}"
    assert a.gpu in (open(f"{R}/tmp/gpuq/allowed").read().strip() or "0123"), "GPU allowed 밖"
    if a.sanity: C["drop"] = []
    for s in a.stage.split(","):
        globals()[f"st_{s}"]()
    log(f"=== segswap {C['set']} {a.stage} DONE ===")
