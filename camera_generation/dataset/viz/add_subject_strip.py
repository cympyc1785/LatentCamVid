"""이 코드가 답하는 질문: depth warp 비교 영상 아래에 source 영상 + 그 세그먼트 subject (앵커 mask 윤곽) 를 붙여 subject 가 무엇인지 보이게 하려면?
사용자 11-03 "앞으로 source video 는 subject overlay 로 표시해서 보여줘" (memory source-with-subject-overlay).
입력 = render_pred_depth_warp / render_target_cams_warp 결과 mp4 + (video, seg key). 앵커 = <corpus>/dynpose/<v>/da3/prompts_v2.json variant_id 앞부분,
mask = viz.subject_find_overlay.gt_masks (merged_from 포함, 색 보존 윤곽).
사용: python viz/add_subject_strip.py --corpus <root> --items v:k:in.mp4:title ... --out <reel.mp4> [--scale 0.75]"""
import json
import sys
from argparse import ArgumentParser
from os import path

import cv2
import imageio.v2 as iio
import numpy as np

sys.path.insert(0, path.dirname(path.dirname(path.abspath(__file__))))
import viz.subject_find_overlay as SF  # noqa: E402

SF.G = path.join(path.dirname(path.dirname(path.abspath(__file__))), "out_dynpose_v5")
SRC = "/data1/cympyc1785/data/DynPose-100K/eval_data/recon_and_seg"


def frames_with_strip(corpus, v, k, fin, title):
    d = path.join(corpus, "dynpose", v, "da3"); e = json.load(open(path.join(d, "prompts_v2.json")))[k]; a = e["variant_id"].split("__")[0]
    st = path.join(d, "subject_text.json"); st = json.load(open(st)).get(k, {}).get("text", "") if path.isfile(st) else ""
    M = SF.gt_masks(v, a); sr = iio.get_reader(path.join(SRC, v, "video.mp4"))
    for t, fr in enumerate(iio.get_reader(fin)):
        W = fr.shape[1]; x = sr.get_data(min(t, 48))[..., :3].copy(); H0, W0 = x.shape[:2]
        if t in M:
            cnt, _ = cv2.findContours(M[t].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(x, cnt, -1, (0, 255, 0), max(3, W0 // 200))
        h = int(W / 2 * H0 / W0) // 2 * 2; x = cv2.resize(x, (W // 2, h)); leg = np.zeros((h, W - W // 2, 3), np.uint8)
        cv2.putText(leg, title, (14, 36), 0, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(leg, f"subject = {a} (green outline): {st[:55]}", (14, 72), 0, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(leg, f"preset {e['preset']}", (14, 104), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        yield np.vstack([fr[..., :3], np.hstack([x, leg])])


def main(a):
    wr = iio.get_writer(a.out, fps=12, macro_block_size=1); size = None
    for it in a.items:
        v, k, fin, title = it.split(":", 3)
        for f in frames_with_strip(a.corpus, v, k, fin, title):
            if size is None:
                size = (int(f.shape[1] * a.scale) // 2 * 2, int(f.shape[0] * a.scale) // 2 * 2)
            wr.append_data(cv2.resize(f, size))
    wr.close(); print(a.out)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", required=True); ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--scale", type=float, default=0.75)
    main(ap.parse_args())
