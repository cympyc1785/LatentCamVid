"""이 코드가 답하는 질문: 예측 카메라에서 subject 점 전체 중 몇 % 가 화면 안에 들어오나? (SiF visible, 점 개수 기준 — 사용자 11-11 "전체 subject point 개수 중에 화면 안에 있는 subject 개수")

프레임 f 마다: subject 점 = 그 시각에 보이는 점군 (`renderer.visible_at(f)`) ∩ 앵커 subject 마스크 (`subject_point_mask` · `subject_track_volume`,
eval_subject_in_frame 과 같은 정의). 비율 = (카메라 앞 z>0 이면서 투영이 [0,W)×[0,H) 안인 점 수) / (subject 점 수). 가림은 안 본다 (렌더 없음).
`--occlusion 1` (기본): 화면 안 점 중 **가려진 점도 뺀다** — 그 프레임 전체 점군 렌더 depth (`renderer.render`) 를 점의 픽셀에서 읽어
depth < z − 0.02·S 면 가림 (`occlusion_series` 와 같은 여유). 분모는 그대로 subject 점 전체 → 화면 밖·가림 둘 다 깎인다 (사용자 11-11 "occlusion 같은 것도 감안").
렌더가 드니 depth 는 1/`--occl_down` (기본 4) 해상도, `--frame_stride K` (기본 4, R885 SiF 와 같은 0,K,2K,…+마지막) 프레임만 잰다. --occlusion 0 = 투영만 (렌더 없음, 49 프레임).
세그 값 = 프레임 평균 (subject 점이 0 인 프레임은 뺀다), 표 값 = 세그 평균 ([[sif-report-means]] 규칙).
카메라 = eval json → OpenCV c2w (`load_c2w`), K = 점군의 원 K (`renderer.K_src[f]`), 해상도 = 점군 원 해상도. 씬 열기·앵커 = `eval_subject_in_frame.open_scene` / `entry_subject` 그대로.
출력 <out>/rows.csv (scene · name · arm · inview_mean · inview_min · n_frames · inview_last = 마지막 프레임) · summary.json (arm 별 평균·세그 수).

env: vista4d. 예:
    cd camera_generation/dataset && python eval/subject_inview.py --arm Ours=<eval_dir> --arm ET=<eval_dir> --ref_eval_dir <eval_dir> \
        --entries <entries_oc.txt> --out <dir> --gpu 1 --workers 4
"""
import argparse, csv, json, os, os.path as osp, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

DS = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.join(DS, "eval")); sys.path.insert(0, DS)
sys.path.insert(0, osp.join(DS, "cinesync")); import cs_paths as CSP   # [11-26] CineSync 이전 경로표
A = None


def inview_series(renderer, poses, subject_gpu, tp=True, occl=False, scale=1.0, frames=None, down=4, occ_out=None):
    import torch
    out = []
    for f in (range(len(poses)) if frames is None else frames):
        vis = renderer.visible_at(f, tp) & subject_gpu
        P = renderer.points[vis].double()
        if len(P) == 0:
            out.append(np.nan); continue
        w2c = torch.linalg.inv(torch.as_tensor(poses[f], device=P.device, dtype=torch.float64))
        pc = P @ w2c[:3, :3].T + w2c[:3, 3]; z = pc[:, 2]; K = np.asarray(renderer.K_src[f], np.float64)
        zc = z.clamp(min=1e-9); u = K[0, 0] * pc[:, 0] / zc + K[0, 2]; v = K[1, 1] * pc[:, 1] / zc + K[1, 2]
        ok = (z > 1e-5) & (u >= 0) & (u < renderer.width) & (v >= 0) & (v < renderer.height)
        inframe = float(ok.double().mean())
        if occl and bool(ok.any()):
            h, w = max(1, renderer.height // down), max(1, renderer.width // down)   # 가림 판정용 depth 는 1/down 해상도 (렌더 비용 down² 배 절약)
            D = torch.as_tensor(renderer.render(poses[f], frame=f, height=h, width=w, temporal_persistence=tp, cpu=False)["depth"], device=P.device).double()
            ui, vi = (u[ok] * w / renderer.width).long().clamp(0, w - 1), (v[ok] * h / renderer.height).long().clamp(0, h - 1)
            d = D[vi, ui]; hidden = torch.isfinite(d) & (d > 0) & (d < z[ok] - 0.02 * scale)
            ok = ok.clone(); idx = torch.nonzero(ok).squeeze(1); ok[idx[hidden]] = False
        out.append(float(ok.double().mean()))
        if occ_out is not None:   # [R1092] 화면 안 비율 − 보이는 비율 = 점군에 가려진 subject 비율 (그 프레임)
            occ_out.append(inframe - out[-1])
    return np.asarray(out, np.float64)


def _init(a):
    global A
    A = a
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    import torch
    torch.set_num_threads(max(1, a.threads))   # 워커 여러 개가 CPU 스레드를 다 잡으면 서로 막힌다 (11-11 실측: 8 워커 18 분 무진행)


def scene_rows(item):
    import eval_subject_in_frame as E
    from lbm.cloud import subject_point_mask
    from fit.bank.build_candidate_board import subject_track_volume
    scene, entries = item
    args = E.build_parser().parse_args(["--ref_eval_dir", A.ref_eval_dir, "--name_prefix", "dynpose", "--cloud_root", A.graph_root, "--corpus_root", A.corpus,
                                        "--eval_data", A.eval_data, "--prompts_name", A.prompts_name, "--allow_empty_dynamic_mask", "--skip_scene_errors",
                                        "--cloud_source", A.cloud_source, "--device", "cuda"])
    graph, renderer, recon, why = E.open_scene(args, scene)
    if graph is None:
        return [], [f"{scene}: {why}"]
    prompts = E.load_prompts(A.corpus, "dynpose", scene, A.prompts_name); rows, skipped = [], []
    for name, entry in entries:
        sid = E.entry_subject(prompts, entry); node = next((n for n in graph["nodes"] if n["id"] == sid), None)
        if node is None:
            skipped.append(f"{name}: 노드 {sid} 없음"); continue
        sub = subject_point_mask(renderer.indices, subject_track_volume(recon, node))
        for label, folder in A.arms.items():
            p = E.evsrc.path(folder, name, 'ref' if label.startswith('GT') else 'pred')   # [11-14 nolink] 매니페스트 없으면 = <folder>/test/<name>_transforms_*.json   # [R986] GT 로 시작하는 arm = ref json (GT 카메라)
            if not osp.isfile(p):
                continue
            poses = E.load_c2w(p); fr = sorted(set(range(0, len(poses), A.frame_stride)) | {len(poses) - 1}) if A.frame_stride > 1 else None
            oc = [] if A.occl_cols else None
            s = inview_series(renderer, poses, sub, occl=bool(A.occlusion), scale=float(graph["scale"]["S"]), frames=fr, down=A.occl_down, occ_out=oc)
            if np.all(np.isnan(s)):
                skipped.append(f"{name}/{label}: subject 점 0"); continue
            rows.append(dict(scene=scene, name=name, arm=label, inview_mean=float(np.nanmean(s)), inview_min=float(np.nanmin(s)), n_frames=int(np.isfinite(s).sum()),
                             inview_last=float(s[-1]), **({"occl_max": float(np.nanmax(oc)), "occl_mean": float(np.nanmean(oc))} if oc else {})))   # [11-14] 마지막 프레임 값 (seed 고르기: "마지막 프레임 SiF 높게")   # [R1092] --occl_cols 1
    return rows, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True); ap.add_argument("--ref_eval_dir", required=True); ap.add_argument("--entries", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--gpu", default="0"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--graph_root", default=CSP.V6["graph"]); ap.add_argument("--eval_data", default=CSP.V6["eval"])   # [11-26] 옛 out_dynpose_v5nd · DynPose-100K-nd
    ap.add_argument("--corpus", default=CSP.CORPUS); ap.add_argument("--prompts_name", default="prompts_vlmfin.json")
    ap.add_argument("--occlusion", type=int, default=1); ap.add_argument("--occl_down", type=int, default=4); ap.add_argument("--frame_stride", type=int, default=4)
    ap.add_argument("--tru", type=int, default=0)
    ap.add_argument("--occl_cols", type=int, default=0)   # [R1092] 1 = rows.csv 에 occl_max · occl_mean (프레임별 가려진 subject 비율의 최대·평균, --occlusion 1 일 때). 0 = 예전 열 그대로
    ap.add_argument("--cloud_source", default="npz", choices=["npz", "memory"])   # [R986] TRUMANS 는 cloud.npz 가 155/1148 만 있다 → memory (recon 에서 굽기)
    a = ap.parse_args()
    if not a.occlusion and a.frame_stride == 4:
        a.frame_stride = 1   # 투영만이면 싸니 49 프레임 전부
    a.arms = dict(x.split("=", 1) for x in a.arm); os.makedirs(a.out, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    by = defaultdict(list)
    for n in open(a.entries).read().split():
        if (n.startswith("dynpose_tru_") and not a.tru) or not n.startswith("dynpose_"):   # [R986] --tru 1 이면 TRUMANS 세그도 (graph_root·eval_data 를 TRUMANS 로)
            continue
        v, k = n[len("dynpose_"):].rsplit("_", 1); by[v].append((n, k))
    rows, skipped = [], []
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(a,)) as ex:
        from concurrent.futures import as_completed
        futs = [ex.submit(scene_rows, it) for it in sorted(by.items())]
        failed = []   # [11-15] 장면 하나의 OOM 등으로 조각 전체 (~2 h) 가 실패하던 것 → 실패 장면만 모아 끝에 작업자 1 개로 다시
        fmap = {fu: it for fu, it in zip(futs, sorted(by.items()))}
        for i, fu in enumerate(as_completed(futs)):
            try:
                r, s = fu.result(); rows += r; skipped += s
            except Exception as ex:   # noqa: BLE001
                failed.append(fmap[fu]); print(f"!! scene {fmap[fu][0]} 실패 → 나중에 다시: {str(ex)[:160]}", flush=True)
            if i % 20 == 0:
                print(f"[{i + 1}/{len(by)}] rows {len(rows)}", flush=True)
    if failed:
        import torch
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(a,)) as ex1:
            for it in failed:
                r, s = ex1.submit(scene_rows, it).result(); rows += r; skipped += s   # 두 번째도 실패하면 예전처럼 예외로 끝난다
        print(f"재시도 {len(failed)} 장면 끝", flush=True)
    with open(osp.join(a.out, "rows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "name", "arm", "inview_mean", "inview_min", "n_frames", "inview_last"] + (["occl_max", "occl_mean"] if a.occl_cols else [])); w.writeheader(); w.writerows(rows)
    summ = {lab: dict(n=len(v := [r["inview_mean"] for r in rows if r["arm"] == lab]), inview_mean=float(np.mean(v)) if v else None) for lab in a.arms}
    json.dump({"summary": summ, "skipped": skipped}, open(osp.join(a.out, "summary.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ), "skipped", len(skipped))


if __name__ == "__main__":
    main()
