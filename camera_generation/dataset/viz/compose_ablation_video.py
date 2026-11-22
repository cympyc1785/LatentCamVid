"""이 코드가 답하는 질문: token ablation (T · T+S · T+S+G) · collision guidance ablation (Ours vs Ours + J3) 결과를 논문 figure 와 같은 틀의 영상으로 보이면?

R1107 (사용자 11-22 "ablation 영상은 이런 형식으로 틀 짜줘" — figure 두 장 형식).
  layout token    : 위 = 따옴표 문장 (동작 구절 금색) · 아래로 줄마다 [점군 + 생성 카메라 애니메이션 | depth warp 영상 (테두리)] + 칸 설명 + 줄 제목 "(a) Subject token ✗, Scene token ✗"
  layout guidance : 위 = 문장 · 칸마다 위 = 애니메이션 (zoom_box 를 주면 점선 상자 + 아래 영상으로 잇는 점선) · 아래 = depth warp 영상 (테두리) · 칸 제목 "(a) Without ..."
부품은 compose_compare_video (글꼴 · 금색 강조 · load_frames · dashed_rect) 를 그대로 쓴다. ✗ · ✔ 는 글꼴에 없어서 선으로 그린다.
설정 JSON: {"layout", "out", "fps", "text", "highlights", "hold_end_s", "arms": [{"title", "anim", "anim_crop"?, "warp", "warp_glob"?, "border": "red"|"green", "zoom_box"?}]}
  anim = render_cam_overlay mode video mp4 (흰 배경) · anim_crop 없으면 전 프레임의 흰색 아닌 영역을 칸 비율로 잘라냄
  warp = 프레임 폴더 (render_pred_depth_warp --save_frames 의 <entry>__frames) + warp_glob (예 "T+S_f*.png") 또는 mp4. 빈 곳 magenta 는 흰색으로.
사용: python viz/compose_ablation_video.py --config <json>
"""
import argparse, glob, json, os, sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose_compare_video as ccv   # noqa: E402

RED, GREEN = (230, 20, 20), (90, 160, 60)
CAP_ANIM, CAP_WARP = "Generated camera trajectory\noverlaid with 4D scene", "Rendered video with\ngenerated camera trajectory"


def auto_crop(frames, asp, pad=0.04):
    """흰 배경이 아닌 영역 (전 프레임 합집합) 을 asp (가로/세로) 비율로 넓혀 자를 정규화 박스 — tmp/r1099 compose.crop_of 와 같은 규칙."""
    fr = np.stack([np.asarray(f)[..., :3] for f in frames]); H, W = fr.shape[1:3]
    m = (fr < 245).any(-1).any(0); ys, xs = np.nonzero(m)
    if not len(xs):
        return [0, 0, 1, 1]
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2; w, h = (xs.max() - xs.min()) * (1 + 2 * pad), (ys.max() - ys.min()) * (1 + 2 * pad)
    w, h = max(w, h * asp), max(w, h * asp) / asp
    if w > W:
        w, h = W, W / asp
    if h > H:
        h, w = H, H * asp
    cx = min(max(cx, w / 2), W - w / 2); cy = min(max(cy, h / 2), H - h / 2)
    return [(cx - w / 2) / W, (cy - h / 2) / H, (cx + w / 2) / W, (cy + h / 2) / H]


def load_anim(a, size):
    import imageio.v2 as iio
    ims = [Image.fromarray(f[..., :3]) for f in iio.mimread(a["anim"], memtest=False)]
    c = a.get("anim_crop") or auto_crop(ims, size[0] / size[1])
    return [im.crop((int(c[0] * im.width), int(c[1] * im.height), int(c[2] * im.width), int(c[3] * im.height))).resize(size, Image.LANCZOS) for im in ims]


def load_warp(a, size):
    src = a["warp"]
    if os.path.isdir(src):
        fs = sorted(glob.glob(os.path.join(src, a.get("warp_glob", "*.png"))))
        ims = []
        for f in fs:
            x = np.array(Image.open(f).convert("RGB")); x[np.all(x == (255, 0, 255), -1)] = 255; ims.append(Image.fromarray(x))
    else:
        ims = ccv.load_frames(src, size)
    return [im.resize(size, Image.LANCZOS) for im in ims]


def mark(d, x, y, sz, ok):
    """✔ (초록) · ✗ (빨강) 를 선으로 — 글자 높이 sz, 왼쪽 위 (x, y). 폭 반환."""
    w = int(sz * 0.8); lw = max(3, sz // 7)
    if ok:
        d.line([(x, y + sz * 0.55), (x + w * 0.38, y + sz * 0.9), (x + w, y + sz * 0.1)], fill=GREEN, width=lw, joint="curve")
    else:
        d.line([(x + w * 0.1, y + sz * 0.15), (x + w * 0.9, y + sz * 0.9)], fill=RED, width=lw)
        d.line([(x + w * 0.9, y + sz * 0.15), (x + w * 0.1, y + sz * 0.9)], fill=RED, width=lw)
    return w + sz // 6


def title(d, text, cx, cy, sz):
    """줄 제목 — '✔'·'✗' 는 mark 로, 나머지는 검은 글자. 가운데 정렬."""
    f = ccv.font(sz); parts = []
    for ch in text:
        if ch in "✔✗":
            parts.append(ch)
        elif parts and parts[-1] not in "✔✗":
            parts[-1] += ch
        else:
            parts.append(ch)
    width = sum(int(sz * 0.8) + sz // 6 if p in "✔✗" else d.textlength(p, font=f) for p in parts)
    x = cx - width / 2; y = cy - sz * 0.6
    for p in parts:
        if p in "✔✗":
            x += mark(d, x, y + sz * 0.1, sz, p == "✔")
        else:
            d.text((x, y), p, fill=(0, 0, 0), font=f); x += d.textlength(p, font=f)


def border(d, r, col, w=5):
    d.rectangle([r[0] - w, r[1] - w, r[2] + w - 1, r[3] + w - 1], outline=col, width=w)


def compose(cfg):
    lay = cfg.get("layout", "token"); arms = cfg["arms"]; fps = cfg.get("fps", 10)
    if lay == "token":
        AW, AH, VW, VH, GAP = 480, 300, 512, 288, 40
        W = 120 + AW + GAP + VW + 120; TH = 150; RH = AH + 80 + 70
        H = TH + RH * len(arms) + 20; H += H % 2
        anims = [load_anim(a, (AW, AH)) for a in arms]; warps = [load_warp(a, (VW, VH)) for a in arms]
    else:
        CW, AH, VH, GAP = 720, 420, 405, 60
        W = 60 + CW * len(arms) + GAP * (len(arms) - 1) + 60; TH = 190
        H = TH + AH + 70 + VH + 130; H += H % 2
        anims = [load_anim(a, (CW, AH)) for a in arms]; warps = [load_warp(a, (CW, VH)) for a in arms]
    n = min(min(len(x) for x in anims), min(len(x) for x in warps)); out = []
    for t in range(n):
        im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im)
        ccv.draw_rich(d, cfg["text"], cfg.get("highlights"), (60, 15, W - 60, TH - 10), cfg.get("text_size", 38))
        for i, a in enumerate(arms):
            col = RED if a.get("border", "red") == "red" else GREEN
            if lay == "token":
                y0 = TH + RH * i; ax = 120; vx = ax + AW + GAP; vy = y0 + (AH - VH) // 2
                im.paste(anims[i][t], (ax, y0)); im.paste(warps[i][t], (vx, vy)); border(d, (vx, vy, vx + VW, vy + VH), col)
                ccv.centered(d, CAP_ANIM, ax + AW // 2, y0 + AH + 38, 24); ccv.centered(d, CAP_WARP, vx + VW // 2, y0 + AH + 38, 24)
                title(d, a["title"], W // 2, y0 + AH + 108, 40)
            else:
                x0 = 60 + i * (CW + GAP); ay = TH; vy = TH + AH + 70
                im.paste(anims[i][t], (x0, ay)); im.paste(warps[i][t], (x0, vy)); border(d, (x0, vy, x0 + CW, vy + VH), col)
                zb = a.get("zoom_box")
                if zb:
                    r = (x0 + zb[0] * CW, ay + zb[1] * AH, x0 + zb[2] * CW, ay + zb[3] * AH); ccv.dashed_rect(d, r, color=col, w=4)
                    for (px, py), (qx, qy) in (((r[0], r[3]), (x0, vy)), ((r[2], r[3]), (x0 + CW, vy))):
                        L = max(1, int(np.hypot(qx - px, qy - py) // 16))
                        for k in range(0, L, 2):
                            d.line([(px + (qx - px) * k / L, py + (qy - py) * k / L), (px + (qx - px) * min(1, (k + 1) / L), py + (qy - py) * min(1, (k + 1) / L))], fill=col, width=4)
                title(d, a["title"], x0 + CW // 2, vy + VH + 60, 40) if "\n" not in a["title"] else \
                    [title(d, ln, x0 + CW // 2, vy + VH + 45 + 48 * j, 40) for j, ln in enumerate(a["title"].split("\n"))]
        out.append(np.asarray(im))
    out += [out[-1]] * int(round(cfg.get("hold_end_s", 1.0) * fps))
    import imageio.v2 as iio
    os.makedirs(os.path.dirname(cfg["out"]) or ".", exist_ok=True)
    iio.mimwrite(cfg["out"], out, fps=fps, quality=8, macro_block_size=1)
    if cfg.get("still"):
        Image.fromarray(out[cfg.get("still_frame", n - 1)]).save(cfg["still"])
    print("→", cfg["out"], f"{W}x{H}", len(out), "frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
    compose(json.load(open(a.config)))
