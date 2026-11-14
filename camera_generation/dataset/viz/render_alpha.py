"""이 코드가 답하는 질문: 한 세그의 모델별 예측 카메라로 점군을 렌더하면 (점이 없는 픽셀은 투명) 몇 개 프레임에서 어떻게 보이나?

depth warp 와 같은 렌더러 (`lbm.render.open_renderer`, temporal persistence) 로 arm 마다 지정 프레임을 RGBA png 로 쓴다.
alpha = 렌더 valid ∧ depth>0 (점이 하나도 안 찍힌 픽셀만 투명 — 장면 배경 자체를 지우는 것이 아니다).
예측 경로는 evsrc 로 푼다 (symlink 없이 묶인 eval 폴더도 된다). GT 는 --gt 로 ref json 을 한 arm 으로.
11-11 tmp/r991/render_alpha.py (soapbox) · 11-14 baab55ae 데모에 이어 세 번째 사용이라 승격.

예) python viz/render_alpha.py --video 798b4698-… --entry dynpose_798b4698-…_8 --cloud_root out_dynpose_v5nd --cloud_source npz \\
        --eval_data /data1/cympyc1785/data/DynPose-100K --arm Ours=<eval> --arm "GenDoP=<eval>" --gt <eval> --frames 0,24,48 --out results/x
"""
import argparse
import json
import os
import sys

import imageio
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DS = os.path.dirname(HERE)
sys.path.insert(0, DS); sys.path.insert(0, f"{DS}/eval"); sys.path.insert(0, f"{os.path.dirname(DS)}/latentcam/scripts/eval")
from lbm.render import open_renderer  # noqa: E402
from eval_subject_in_frame import load_c2w  # noqa: E402
import evsrc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--entry", required=True)
    ap.add_argument("--arm", action="append", default=[], help="label=<eval 폴더> (여러 번)")
    ap.add_argument("--gt", default="", help="GT 열을 넣을 때 ref json 을 가진 eval 폴더")
    ap.add_argument("--frames", default="0,24,48"); ap.add_argument("--out", required=True)
    ap.add_argument("--cloud_root", default=f"{DS}/out_dynpose_v5nd"); ap.add_argument("--cloud_source", default="npz", choices=("npz", "memory"))
    ap.add_argument("--eval_data", default="/data1/cympyc1785/data/DynPose-100K"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = argparse.Namespace(video=a.video, cloud_source=a.cloud_source, eval_data=a.eval_data, device=a.device, allow_empty_dynamic_mask=True)
    ren, _ = open_renderer(r, a.cloud_root, fixed_focal=True)
    arms = ([("GT", a.gt, "ref")] if a.gt else []) + [(*x.split("=", 1), "pred") for x in a.arm]
    FR = [int(x) for x in a.frames.split(",")]; rows = []
    for lab, d, kind in arms:
        P = load_c2w(evsrc.path(d, a.entry, kind)); row = []
        for f in FR:
            f = min(f, len(P) - 1); o = ren.render(P[f], frame=f, temporal_persistence=True)
            alpha = (np.asarray(o["valid"]).astype(bool) & np.isfinite(o["depth"]) & (o["depth"] > 0)).astype(np.uint8) * 255
            rgba = np.dstack([o["rgb"][..., :3], alpha]); safe = "".join(c if c.isalnum() else "_" for c in lab).strip("_")
            imageio.imwrite(f"{a.out}/{safe}_f{f:02d}.png", rgba); row.append(rgba)
        rows.append(np.hstack(row)); print(lab, "ok", flush=True)
    g = np.vstack(rows); bg = np.full_like(g[..., :3], 200); bg[(np.indices(g.shape[:2]).sum(0) // 16) % 2 == 0] = 235
    pv = (g[..., :3] * (g[..., 3:] / 255.0) + bg * (1 - g[..., 3:] / 255.0)).astype(np.uint8)
    imageio.imwrite(f"{a.out}/grid_checker.jpg", pv[::2, ::2])
    json.dump(dict(video=a.video, entry=a.entry, arms=[(l, d, k) for l, d, k in arms], frames=FR, cloud=vars(r), cloud_root=a.cloud_root),
              open(f"{a.out}/config.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
