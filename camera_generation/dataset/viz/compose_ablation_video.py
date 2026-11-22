"""이 코드가 답하는 질문: token ablation (T · T+S · T+S+G) · collision guidance ablation (Ours vs Ours + J3) 결과를 논문 figure 와 같은 틀의 영상으로 보이면?

R1107 (사용자 11-22 "ablation 영상은 이런 형식으로 틀 짜줘" — figure 두 장 형식).
  layout token    : 위 = 따옴표 문장 (동작 구절 금색) · 칸 (T · T+S · T+S+G) 을 가로로, 칸마다 위 = 점군 + 생성 카메라 애니메이션 · 아래 = depth warp (테두리) · 제목 "(a) Subject token ✗, Scene token ✗", 왼쪽 줄 설명
  layout guidance : 위 = 문장 · 칸마다 위 = 애니메이션 (zoom_box 를 주면 점선 상자 + 아래 영상으로 잇는 점선) · 아래 = depth warp 영상 (테두리) · 칸 제목 "(a) Without ..."
부품은 compose_compare_video (글꼴 · 금색 강조 · load_frames · dashed_rect) 를 그대로 쓴다. ✗ · ✔ 는 글꼴에 없어서 선으로 그린다.
설정 JSON: {"layout", "out", "fps", "text", "highlights", "hold_end_s", "events": [{t, hold_s, marks: {칸: collision|good}}], "arms": [{"title", "anim", "anim_crop"?, "warp", "warp_glob"?, "border": "red"|"green", "zoom_box"?}]}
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


def wrap_title(d, text, maxw, sz):
    """제목이 칸보다 넓으면 ', ' 뒤 · 이미 있는 줄바꿈에서 나눈다."""
    out = []
    for ln in text.split("\n"):
        if d.textlength(ln, font=ccv.font(sz)) <= maxw or ", " not in ln:
            out.append(ln)
        else:
            a, b = ln.split(", ", 1); out += [a + ",", b]
    return out


def compose(cfg):
    """[11-22 사용자 "token 영상도 가로가 길게"] token · guidance 모두 칸 (arm) 을 가로로: 칸마다 위 = 애니메이션 · 아래 = depth warp (테두리) · 그 아래 제목.
    token 은 왼쪽에 줄 설명 (SOTA 비교 영상과 같은 자리). events = [{t, hold_s?, marks: {칸 번호: "collision"|"good"|{type, text}}}] — 그 프레임에서 멈추고 표시."""
    lay = cfg.get("layout", "token"); arms = cfg["arms"]; fps = cfg.get("fps", 10); n_arm = len(arms)
    if lay == "token":
        CW, AH, VH, GAP, LX = 500, 300, 282, 36, 300
    else:
        CW, AH, VH, GAP, LX = 720, 420, 405, 60, 60
    TS = cfg.get("title_size", 36 if lay == "token" else 40)
    W = LX + CW * n_arm + GAP * (n_arm - 1) + 50; W += W % 2; TH = cfg.get("text_h", 185 if lay == "token" else 190)   # [11-22 사용자 "token 문장과 첫 영상 사이 조금 넓혀"] 150 → 185
    tmp = ImageDraw.Draw(Image.new("RGB", (8, 8))); tl = [wrap_title(tmp, a["title"], CW + GAP - 10, TS) for a in arms]; nl = max(len(x) for x in tl)
    AY = TH; VY = AY + AH + 40; H = VY + VH + 30 + int(TS * 1.3) * nl + 20; H += H % 2
    anims = [load_anim(a, (CW, AH)) for a in arms]; warps = [load_warp(a, (CW, VH)) for a in arms]
    cols = [LX + i * (CW + GAP) for i in range(n_arm)]
    n = min(min(len(x) for x in anims), min(len(x) for x in warps)); out = []
    base = Image.new("RGB", (W, H), (255, 255, 255)); bd = ImageDraw.Draw(base)
    ccv.draw_rich(bd, cfg["text"], cfg.get("highlights"), (60, 12, W - 60, TH - 12), cfg.get("text_size", 36))
    if lay == "token":
        ccv.centered(bd, "Generated camera\ntrajectory overlaid\nwith 4D scene", LX // 2 - 10, AY + AH // 2, 26)
        ccv.centered(bd, "Rendered video with\ngenerated camera\ntrajectory", LX // 2 - 10, VY + VH // 2, 26)
    for c, ls in zip(cols, tl):
        for j, ln in enumerate(ls):
            title(bd, ln, c + CW // 2, VY + VH + 30 + int(TS * 1.3) * j + TS // 2, TS)

    def frame(t, marks=None):
        im = base.copy(); d = ImageDraw.Draw(im)
        for i, (a, c) in enumerate(zip(arms, cols)):
            col = RED if a.get("border", "red") == "red" else GREEN
            im.paste(anims[i][t], (c, AY)); im.paste(warps[i][t], (c, VY)); border(d, (c, VY, c + CW, VY + VH), col)
            zb = a.get("zoom_box")
            if zb:
                r = (c + zb[0] * CW, AY + zb[1] * AH, c + zb[2] * CW, AY + zb[3] * AH); ccv.dashed_rect(d, r, color=col, w=4)
                for (px, py), (qx, qy) in (((r[0], r[3]), (c, VY)), ((r[2], r[3]), (c + CW, VY))):
                    L = max(1, int(np.hypot(qx - px, qy - py) // 16))
                    for k in range(0, L, 2):
                        d.line([(px + (qx - px) * k / L, py + (qy - py) * k / L), (px + (qx - px) * min(1, (k + 1) / L), py + (qy - py) * min(1, (k + 1) / L))], fill=col, width=4)
        for ai, m in (marks or {}).items():   # [R1107] 사건 표시 — compose_compare_video 와 같은 모양 (빨간 점선 · 초록 실선 + 아래 글자 띠)
            m = {"type": m} if isinstance(m, str) else m; kind = m.get("type", "collision"); c = cols[int(ai)]
            txt = m.get("text") or {"collision": "Collision", "lost": "Subject out of frame", "good": "No collision"}[kind]
            colr = (20, 170, 60) if kind == "good" else (230, 20, 20); fT = ccv.font(28)
            for y0, hh in ((AY, AH), (VY, VH)):
                r = (c - 9, y0 - 9, c + CW + 8, y0 + hh + 8)
                (d.rectangle(r, outline=colr, width=6) if kind == "good" else ccv.dashed_rect(d, r, color=colr, w=6, dash=16))
            tw = d.textlength(txt, font=fT); bx = (c + (CW - tw) / 2 - 10, VY + VH - 50, c + (CW + tw) / 2 + 10, VY + VH - 10)
            d.rectangle(bx, fill=colr); d.text((bx[0] + 10, bx[1] + 4), txt, fill=(255, 255, 255), font=fT)
        return np.asarray(im)
    for t in range(n):
        out.append(frame(t))
        ev = [e for e in cfg.get("events") or [] if int(e["t"]) == t]
        if ev:
            mk = {}
            for e in ev:
                mk.update(e["marks"])
            out += [frame(t, mk)] * int(round(max(e.get("hold_s", 3.0) for e in ev) * fps))
    out += [frame(n - 1)] * int(round(cfg.get("hold_end_s", 1.0) * fps))
    import imageio.v2 as iio
    os.makedirs(os.path.dirname(cfg["out"]) or ".", exist_ok=True)
    iio.mimwrite(cfg["out"], out, fps=fps, quality=8, macro_block_size=1)
    if cfg.get("still"):
        Image.fromarray(out[cfg.get("still_frame", -1)]).save(cfg["still"])
    print("→", cfg["out"], f"{W}x{H}", len(out), "frames", len(cfg.get("events") or []), "events")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
    compose(json.load(open(a.config)))
