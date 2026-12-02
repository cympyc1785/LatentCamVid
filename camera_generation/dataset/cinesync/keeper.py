"""CineSync keeper 실행기 — 이 코드가 답하는 질문: "CineSync 의 (영상, 세그) 목록을 모델 열 (GT · Ours · baseline) 로 depth warp 비교 영상으로 보면 어떤가?"

- 입력: 줄 = `<dataset>/<video>/<key>` 인 목록 (CineSync splits 형식) + arm 레지스트리 JSON (라벨 → 그 모델의 예측 eval 폴더).
  v6 test 처럼 모든 모델의 예측이 이미 있는 세그는 **추론 없이 렌더만** 한다 (예측 재사용). 예측이 없는 세그는 `missing` 으로 보고만.
- 렌더: 영상 단위로 한 번 (점군·renderer 를 한 번 열고 그 영상의 세그 전부를 `--entries` 로) — 세그마다 다시 띄우지 않는다.
- 출력: results/keeper/<tag>/<video>/ (warp mp4 · sheet) + index.json. 이미 mp4 가 있는 영상은 건너뛴다 (이어하기).
- 장면 정보 (점군 위치 · subject 지칭구 · preset) 는 CineSync meta.json · segments.json 에서 읽는다.

사용: python camera_generation/dataset/cinesync/keeper.py --list /data1/cympyc1785/data/CineSync/_v1/splits/keep_1114.txt --tag keep_1114 --gpu 1 [--videos a,b]
"""
import argparse, glob, json, os, subprocess, sys, time

import sys as _s_, os.path as _o_; _s_.path.insert(0, _o_.dirname(_o_.abspath(__file__))); import cs_paths as CSP   # [12-02]
ROOT = CSP.V1; REPO = CSP.REPO;   # [12-02] v1 store = CineSync/_v1
DS = f"{REPO}/camera_generation/dataset"
PV = "/data1/cympyc1785/miniconda3/envs/vista4d/bin/python"
OURS = f"{REPO}/camera_generation/latentcam/eval_my/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc__last__seed42__v6full_vlm"
ARMS_V6 = [   # 표 순서 (SPECS §2 · 메모리 sota-table-row-order). 레지스트리 (표준화 6·7번) 가 생기면 그 파일로 대체
    ("Ours", OURS),
    ("E.T. CineSync A+OBB (ss ep300)", f"{REPO}/tmp/etss300/v6/eval/et_ft_raw"),
    ("E.T. release (tag)", f"{REPO}/tmp/ms5/et_rel/s42/eval"),   # [11-14] 사용자 "E.T. release는 안돌려도됨" → 기본 렌더에서 뺌 (--with_et_release 로 예전처럼)
    ("GenDoP video CineSync (train54)", f"{REPO}/tmp/gdv54/v6/eval/gdv54"),
    ("GenDoP release (tag)", f"{REPO}/tmp/ms5/gd_rel/s0/eval"),
]
HOLE = "255,0,255"
CORPUS = {"v6": "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"}
EVAL_DATA = {"v6": "/data1/cympyc1785/data/DynPose-100K"}


def log(m, f=None):
    m = time.strftime("[%m-%d %H:%M] ") + m; print(m, flush=True)
    if f: open(f, "a").write(m + "\n")


def load_list(p, only=None):
    by = {}
    for l in open(p):
        l = l.strip()
        if not l: continue
        ds, v, *k = l.split("/")
        if only and v not in only: continue
        by.setdefault((ds, v), [])
        if k: by[(ds, v)].append(k[0])
    for (ds, v), ks in by.items():   # 영상 단위 목록이면 그 영상의 세그 전부
        if not ks and os.path.exists(f"{ROOT}/{ds}/{v}/segments.json"):   # 아직 prep 안 된 데이터셋 영상은 main() 에서 '미지원' 으로 표시
            sg = json.load(open(f"{ROOT}/{ds}/{v}/segments.json"))["segments"]; ks += [s["key"] for s in sg]
    return by


def render_video(ds, v, keys, out, gpu, logf):
    m = json.load(open(f"{ROOT}/{ds}/{v}/meta.json")); segs = {s["key"]: s for s in json.load(open(f"{ROOT}/{ds}/{v}/segments.json"))["segments"]}
    name = lambda k: f"dynpose_{v}_{k}"
    no_pred = [k for k in keys if not os.path.isfile(f"{ARMS_V6[0][1]}/test/{name(k)}_transforms_pred.json")]   # Ours 예측이 없는 세그 (test 밖 key 등) 는 빼고 진행
    keys = [k for k in keys if k not in no_pred]
    arms = [(l, d) for l, d in ARMS_V6 if keys and all(os.path.isfile(f"{d}/test/{name(k)}_transforms_pred.json") for k in keys)]
    miss = [l for l, d in ARMS_V6 if (l, d) not in arms]
    if not arms or arms[0][0] != "Ours":
        return dict(status="skip_no_ours", missing=miss, no_pred_keys=no_pred)
    od = f"{out}/{v}"; os.makedirs(od, exist_ok=True)
    if glob.glob(f"{od}/*__warp.mp4") and len(glob.glob(f"{od}/*__warp.mp4")) >= len(keys):
        return dict(status="exists", missing=miss)
    cloud = m.get("src", {}).get("cloud"); cloud_root = os.path.dirname(os.path.dirname(cloud)) if cloud else f"{DS}/out_dynpose_v5nd"
    for k in keys:   # footer 가 세그마다 달라 세그 단위 호출 (renderer 는 render_pred_depth_warp 안에서 영상마다 연다)
        s = segs.get(k, {}); sub = (s.get("text_vlm") or "")[:80]
        cmd = [PV, f"{REPO}/tmp/r992/warp_lowmem.py", "--video", v, *sum([["--eval_dir", f"{l}={d}"] for l, d in arms], []), "--corpus_root", CORPUS[ds],
               "--cloud_root", cloud_root, "--entries", k, "--name_prefix", "dynpose", "--eval_data", EVAL_DATA[ds], "--cloud_source", "npz" if cloud else "memory",
               "--no_reel", "--out_dir", od, "--footer", f"{s.get('preset', '')}  |  {sub}", "--hole_color", HOLE]
        rc = subprocess.call(cmd, cwd=DS, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "4", "LCV_NOLINK": "1"},
                             stdout=open(f"{od}/warp_{k}.log", "w"), stderr=subprocess.STDOUT)
        log(f"{ds}/{v}/{k} rc={rc}", logf)
    return dict(status="ok", arms=[l for l, _ in arms], missing=miss, no_pred_keys=no_pred, mp4=sorted(glob.glob(f"{od}/*__warp.mp4")))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", default="0"); ap.add_argument("--videos", default=""); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--hole_color", default="255,0,255", help="[11-14] depth warp 빈 곳 색 (기본 magenta, user study 는 255,255,255)")
    ap.add_argument("--with_et_release", action="store_true", help="E.T. release (tag) 열도 렌더 (11-14 전 기본)")
    a = ap.parse_args()
    global HOLE
    HOLE = a.hole_color
    if not a.with_et_release:
        ARMS_V6[:] = [x for x in ARMS_V6 if x[0] != "E.T. release (tag)"]
    assert str(a.gpu) in (open(f"{REPO}/tmp/gpuq/allowed").read().strip() or "0123"), "GPU allowed 밖"
    out = f"{REPO}/results/keeper/{a.tag}"; os.makedirs(out, exist_ok=True); logf = f"{out}/run.log"
    by = load_list(a.list, set(x for x in a.videos.split(",") if x) or None); i, n = map(int, a.shard.split("/"))
    items = sorted(by.items())[i::n]; idx_p = f"{out}/index_shard{i}of{n}.json"; idx = json.load(open(idx_p)) if os.path.exists(idx_p) else {}
    for (ds, v), keys in items:
        if ds not in CORPUS:
            idx[f"{ds}/{v}"] = dict(status=f"dataset {ds} 미지원 (prep 필요)"); continue
        try:
            idx[f"{ds}/{v}"] = dict(render_video(ds, v, keys, out, a.gpu, logf), keys=keys)
        except Exception as ex:   # noqa: BLE001
            idx[f"{ds}/{v}"] = dict(status=f"ERR {type(ex).__name__}: {ex}")
        t = f"{idx_p}.tmp.{os.getpid()}"; json.dump(idx, open(t, "w"), indent=1, ensure_ascii=False); os.replace(t, idx_p)
    log(f"done {len(items)} videos → {out}", logf)


if __name__ == "__main__":
    main()
