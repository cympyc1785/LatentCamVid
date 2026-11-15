"""이 코드가 답하는 질문: 이미 채점한 결과에서 일부 세그만 예측이 바뀌었을 때 (세그 교체 · steer 로 일부만 수정), 바뀐 세그만 새로 채점해 끼우면 지표가 어떻게 되나?

표준화 4번 (세그별 지표 재사용, 사용자 11-14 "채점도 바뀐 세그만" · "이전 채점 결과 최대한 재사용").
  clatr : 기존 preds.npy (세그별 궤적·임베딩·문장 묶음) 에서 --drop 세그를 빼고 --add preds.npy (바뀐 세그만 extraction 한 것) 를 붙여
          새 preds.npy 를 쓰고 CLaTr eval_only (FD · PRDC · clatr_score · caption P/R/F) 로 다시 집계 → <out>/metrics.json
  csv   : 세그별 CSV (scene_score per_entry · box_sif rows · subject_inview rows) 에서 --key 열이 --drop 인 행을 빼고 --add CSV 의 행을 붙인다
          (같은 key 가 add 에 있으면 add 가 이긴다). 집계는 그 CSV 를 읽는 기존 표 코드가 한다.
예)
  python scripts/eval/swap_scores.py clatr --base <eval>/preds.npy --add <eval_new>/preds.npy --drop dynpose_rc24s130_1 --out <dir>
  python scripts/eval/swap_scores.py csv --base <score>/per_entry.csv --add <score_new>/per_entry.csv --key entry --drop dynpose_rc24s130_1 --out <dir>/per_entry.csv
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

LC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVAL_DIR = f"{LC}/main/evaluate/eval"


def _name(fn):   # 'test/dynpose_x_1_transforms_pred.' → 'dynpose_x_1'
    b = os.path.basename(fn)
    for suf in ("_transforms_pred.", "_transforms_ref.", "_transforms_pred.json", "_transforms_ref.json"):
        if b.endswith(suf):
            return b[: -len(suf)]
    return b


def latent_mode(p):
    """preds.npy 의 CLaTr 잠재 방식 — 옆의 preds_meta.json (11-14 부터 extraction 이 씀) 의 sample_mean. 파일이 없으면 예전 (샘플) 판."""
    m = os.path.join(os.path.dirname(p), "preds_meta.json")
    return bool(json.load(open(m)).get("sample_mean")) if os.path.isfile(m) else False


def swap_preds(base, adds, drop, replace_from_add=True):
    """preds.npy dict 들을 세그 단위로 합친다. 순서 = base 순서 (drop 제외) + add 에만 있는 세그. add 와 겹치는 base 세그는 add 값으로 교체."""
    import torch
    # [11-14 μ 통일] μ 판과 샘플 판을 섞으면 지표가 조용히 틀린다 → 기본은 거부 (11-15 부터 기본 = 샘플 판끼리, CLATR_MEAN=1 이면 평균 판끼리)
    want_mu = os.environ.get("CLATR_MEAN") == "1"; bad = [p for p in [base, *adds] if latent_mode(p) != want_mu]
    if bad and os.environ.get("CLATR_ALLOW_MIXED") != "1":
        raise SystemExit(f"[swap_scores] CLaTr 잠재 방식 불일치 (want {'mu' if want_mu else 'sampled'}): {bad} — [11-15 기본 = 샘플 판] 평균 판끼리는 CLATR_MEAN=1")
    B = np.load(base, allow_pickle=True).item(); A = [np.load(x, allow_pickle=True).item() for x in adds]
    keyf = "pred_filenames" if "pred_filenames" in B else "ref_filenames"
    bn = [_name(x) for x in B[keyf]]; add_idx = {}
    for j, d in enumerate(A):
        for i, x in enumerate(d[keyf]):
            add_idx[_name(x)] = (j, i)
    drop = set(drop)
    order = [("b", i) for i, n in enumerate(bn) if n not in drop and not (replace_from_add and n in add_idx)] + \
            [("a", add_idx[n]) for n in bn if n not in drop and replace_from_add and n in add_idx] + \
            [("a", v) for n, v in add_idx.items() if n not in bn and n not in drop]
    out = {}
    for k, v in B.items():
        def pick(src):
            kind, idx = src
            if kind == "b":
                return v[idx]
            j, i = idx; return A[j][k][i]
        items = [pick(s) for s in order]
        out[k] = torch.stack(items) if torch.is_tensor(v) else list(items)
    return out, dict(base=len(bn), dropped=len([n for n in bn if n in drop]), replaced=sum(1 for s in order if s[0] == "a" and _name(A[s[1][0]][keyf][s[1][1]]) in bn),
                     added=sum(1 for n in add_idx if n not in bn and n not in drop), total=len(order))


def run_eval_only(pred_path):
    py = sys.executable
    env = {**os.environ, "CLATR_SEG_CACHE": os.environ.get("CLATR_SEG_CACHE", "/data1/cympyc1785/LatentCamVid/tmp/clatr_seg_cache.sqlite")}   # [11-14] 세그 분할·P/R/F 캐시 (결과 동일, 바뀐 세그만 계산)
    rc = subprocess.call([py, "-m", "src.eval_only", "--pred_path", pred_path], cwd=EVAL_DIR, env=env)
    d = os.path.dirname(pred_path); m = f"{d}/metrics.json"
    return rc, (json.load(open(m)) if os.path.isfile(m) else None)


def swap_csv(base, adds, key, drop, out):
    rows = list(csv.DictReader(open(base))); hdr = list(rows[0].keys()) if rows else []
    addrows = [r for a in adds for r in csv.DictReader(open(a))]
    addkeys = {(r.get("arm"), r[key]) for r in addrows}; drop = set(drop)
    keep = [r for r in rows if r[key] not in drop and (r.get("arm"), r[key]) not in addkeys]
    allr = keep + [r for r in addrows if r[key] not in drop]
    hdr = hdr + [h for h in (addrows[0].keys() if addrows else []) if h not in hdr]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); t = f"{out}.tmp.{os.getpid()}"
    with open(t, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr, extrasaction="ignore"); w.writeheader(); w.writerows(allr)
    os.replace(t, out)
    return dict(base=len(rows), kept=len(keep), added=len(allr) - len(keep), total=len(allr))


def run_jobs(path, workers):
    """[11-14 segswap] --jobs: 여러 병합을 한 호출로 — preds 병합·csv 는 순서대로, eval_only 는 workers 개 병렬 (각 job 결과는 단일 호출과 같다)."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = json.load(open(path)); todo = []
    for j in jobs:
        drop = [x for x in (j.get("drop") or "").split(",") if x]
        if j["mode"] == "csv":
            print(json.dumps(dict(out=j["out"], **swap_csv(j["base"], j.get("add", []), j.get("key", "entry"), drop, j["out"])))); continue
        os.makedirs(j["out"], exist_ok=True); merged, info = swap_preds(j["base"], j.get("add", []), drop)
        p = f"{j['out']}/preds.npy"; t = f"{p}.tmp.{os.getpid()}.npy"; np.save(t, merged, allow_pickle=True); os.replace(t, p)
        info.update(base_file=j["base"], add_files=j.get("add", []), drop=drop); todo.append((j, p, info))
    def ev(x):
        j, p, info = x; rc, m = run_eval_only(p); info["rc"] = rc
        json.dump(info, open(f"{j['out']}/swap_info.json", "w"), indent=1); return j["out"], rc
    with ThreadPoolExecutor(max(1, workers)) as ex:
        res = list(ex.map(ev, todo))
    bad = [o for o, rc in res if rc]; print(json.dumps(dict(n_clatr=len(todo), failed=bad)))
    return 1 if bad else 0


def main():
    if "--jobs" in sys.argv:   # [11-14 segswap] 다중 병합 모드 (단일 호출 CLI 는 아래 그대로)
        ap = argparse.ArgumentParser(); ap.add_argument("--jobs", required=True); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
        raise SystemExit(run_jobs(a.jobs, a.workers))
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("clatr", "csv"))
    ap.add_argument("--base", required=True); ap.add_argument("--add", nargs="*", default=[]); ap.add_argument("--drop", default="", help="쉼표 목록 또는 @파일")
    ap.add_argument("--key", default="entry"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    drop = [x for x in (open(a.drop[1:]).read().split() if a.drop.startswith("@") else a.drop.split(",")) if x]
    if a.mode == "clatr":
        os.makedirs(a.out, exist_ok=True); merged, info = swap_preds(a.base, a.add, drop)
        p = f"{a.out}/preds.npy"; t = f"{p}.tmp.{os.getpid()}.npy"; np.save(t, merged, allow_pickle=True); os.replace(t, p)
        rc, m = run_eval_only(p); info.update(rc=rc, base_file=a.base, add_files=a.add, drop=drop)
        json.dump(info, open(f"{a.out}/swap_info.json", "w"), indent=1); print(json.dumps(info), json.dumps(m)[:400])
    else:
        info = swap_csv(a.base, a.add, a.key, drop, a.out); print(json.dumps(info))


if __name__ == "__main__":
    main()
