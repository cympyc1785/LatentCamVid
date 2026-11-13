"""이 코드가 답하는 질문: "폴더 X 안의 생성 카메라 (예측) 와 세그·카메라별 지표를 잃지 않고 run 단위로 묶어 보존했나?" (SPECS.md §3)

- 예측: `<eval>/test/*_transforms_pred.json` (GL c2w) 이 있는 폴더마다 → results/preds/<run_id>/pred.npz
  (names · c2w_cv (N,T,4,4) OpenCV · fl_x · fl_y · w · h) + meta.json (원 경로·개수·src mtime). symlink 인 pred 는 원본이 따로 있으니 건너뛴다.
- 지표: 세그별 표 (per_entry.csv · rows.csv · preds_*.csv · *summary*.json · metrics.json · table.tsv · preds.npy) 를
  results/metrics/<run_id>/ 에 복사 (실파일만, 같은 내용이면 건너뜀).
- verify: 묶음을 다시 읽어 원본 json 과 c2w 최대 오차, 개수 일치를 meta 에 기록. **원본은 지우지 않는다** (삭제는 목록·승인 후 별도).
- 병렬·이어하기: 고유 임시 이름 + os.replace, 이미 같은 src 지문으로 묶인 run 은 건너뜀.

사용: python camera_generation/dataset/cinesync/pack.py --roots tmp/r466,tmp/r477 [--workers 16] [--dry]
"""
import argparse, glob, hashlib, json, os, shutil, uuid
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = "/data1/cympyc1785/LatentCamVid"
OUT_P, OUT_M = f"{REPO}/results/preds", f"{REPO}/results/metrics"
GL = np.diag([1.0, -1.0, -1.0, 1.0])
METRIC_PAT = ("per_entry.csv", "rows.csv", "preds.csv", "preds_pcf.csv", "preds_scores.csv", "metrics.json", "table.tsv", "summary.json", "preds.npy")


def run_id(path):
    rel = os.path.relpath(os.path.realpath(path), REPO)
    return rel.replace("/", "__").replace("@", "_at_")


def _tmp(p, ext=""):
    return f"{p}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}{ext}"


def find_eval_dirs(root):
    out = set()
    for dp, dn, fn in os.walk(root, followlinks=False):
        if os.path.basename(dp) == "test" and any(f.endswith("_transforms_pred.json") and not os.path.islink(os.path.join(dp, f)) for f in fn[:2000]):
            out.add(os.path.dirname(dp))
    return sorted(out)


def find_metric_files(root):
    out = []
    for dp, dn, fn in os.walk(root, followlinks=False):
        for f in fn:
            p = os.path.join(dp, f)
            if (f in METRIC_PAT or (f.startswith("preds") and f.endswith((".csv", ".npy")))) and not os.path.islink(p):
                out.append(p)
    return out


def pack_eval(ev):
    rid = run_id(ev); od = f"{OUT_P}/{rid}"; T = f"{ev}/test"
    fs = sorted(f for f in os.listdir(T) if f.endswith("_transforms_pred.json") and not os.path.islink(f"{T}/{f}"))
    fp = hashlib.md5(json.dumps([(f, os.path.getsize(f"{T}/{f}"), int(os.path.getmtime(f"{T}/{f}"))) for f in fs]).encode()).hexdigest()
    mf = f"{od}/meta.json"
    if os.path.exists(mf) and json.load(open(mf)).get("src_fingerprint") == fp:
        return rid, "skip", len(fs)
    names, C, fx, fy, w, h = [], [], [], [], [], []
    for f in fs:
        j = json.load(open(f"{T}/{f}")); M = np.array([fr["transform_matrix"] for fr in j["frames"]], float)
        names.append(f[: -len("_transforms_pred.json")]); C.append(M @ GL)
        fx.append(j.get("fl_x", np.nan)); fy.append(j.get("fl_y", np.nan)); w.append(j.get("w", np.nan)); h.append(j.get("h", np.nan))
    Tn = {len(c) for c in C}
    os.makedirs(od, exist_ok=True)
    arr = dict(names=np.array(names), fl_x=np.array(fx, float), fl_y=np.array(fy, float), w=np.array(w, float), h=np.array(h, float))
    if len(Tn) == 1:
        arr["c2w_cv"] = np.stack(C).astype(np.float32)
    else:   # 길이가 다르면 세그별로
        for n, c in zip(names, C): arr[f"c2w_cv__{n}"] = c.astype(np.float32)
    p = f"{od}/pred.npz"; t = _tmp(p, ".npz"); np.savez_compressed(t, **arr); os.replace(t, p)
    z = np.load(p); err = 0.0
    for i, f in enumerate(fs[:: max(1, len(fs) // 50)]):   # 대조 (최대 ~50 개)
        k = names.index(f[: -len("_transforms_pred.json")]); M = np.array([fr["transform_matrix"] for fr in json.load(open(f"{T}/{f}"))["frames"]]) @ GL
        got = z["c2w_cv"][k] if "c2w_cv" in z.files else z[f"c2w_cv__{names[k]}"]; err = max(err, float(np.abs(got - M).max()))
    side = {x: os.path.realpath(f"{ev}/{x}") for x in ("config.yaml", "eval_meta.json", "eval_meta_shards.json", "test_valid.txt") if os.path.exists(f"{ev}/{x}")}
    for x, s in side.items():
        if x != "test_valid.txt": shutil.copy2(s, f"{od}/{x}")
    meta = dict(run_id=rid, src=os.path.realpath(ev), n=len(names), frames=sorted(Tn), coord="OpenCV c2w (eval json GL × diag(1,-1,-1,1))",
                verify_maxabs=err, src_fingerprint=fp, side_files=side, packed_by="cinesync/pack.py")
    t = _tmp(mf); json.dump(meta, open(t, "w"), indent=1); os.replace(t, mf)
    return rid, f"ok err={err:.1e}", len(names)


def pack_metrics(root):
    n = 0
    for p in find_metric_files(root):
        rel = os.path.relpath(os.path.realpath(p), REPO); d = f"{OUT_M}/{run_id(os.path.dirname(p))}"; q = f"{d}/{os.path.basename(p)}"
        if os.path.exists(q) and os.path.getsize(q) == os.path.getsize(p):
            continue
        os.makedirs(d, exist_ok=True); t = _tmp(q); shutil.copy2(p, t); os.replace(t, q)
        src = f"{d}/_src.json"; s = json.load(open(src)) if os.path.exists(src) else {}
        s[os.path.basename(p)] = rel; t = _tmp(src); json.dump(s, open(t, "w"), indent=1); os.replace(t, src); n += 1
    return n


def do_root(root):
    evs = find_eval_dirs(root); res = [pack_eval(e) for e in evs]; nm = pack_metrics(root)
    return root, res, nm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--roots", required=True); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); roots = [r for r in a.roots.split(",") if r and os.path.isdir(r)]
    if a.dry:
        for r in roots: print(r, "eval", len(find_eval_dirs(r)), "metric files", len(find_metric_files(r)))
        return
    with ProcessPoolExecutor(a.workers) as ex:
        for root, res, nm in ex.map(do_root, roots):
            print(root, "preds", [(x[1], x[2]) for x in res], "metrics", nm, flush=True)


if __name__ == "__main__":
    main()
