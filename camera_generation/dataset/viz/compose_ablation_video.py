"""이 코드가 답하는 질문: token ablation (T · T+S · T+S+G) · collision guidance ablation (Ours vs Ours + J3) 결과를 논문 figure 와 같은 틀의 영상으로 보이면?

R1107 (사용자 11-22 "ablation 영상은 이런 형식으로 틀 짜줘" — figure 두 장 형식).
  layout token    : 위 = 따옴표 문장 (동작 구절 금색) · 아래로 줄마다 [점군 + 생성 카메라 애니메이션 | depth warp 영상 (테두리)] + 칸 설명 + 줄 제목 "(a) Subject token ✗, Scene token ✗" · 화면 1920x1080 가운데 (옆 여백)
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
    c = a.get("anim_crop") or auto_crop(ims, size[0] / size[1]); a["_crop"] = c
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
    """token = 줄 (T · T+S · T+S+G) 을 세로로, 줄마다 [애니메이션 | depth warp (테두리)] + 칸 설명 + 줄 제목 (figure 와 같은 배치).
    guidance = 칸 (Ours · Ours + J3) 을 가로로, 칸마다 위 = 애니메이션 · 아래 = depth warp · 제목.
    canvas [W, H] 를 주면 내용 비율 그대로 그 화면에 맞춰 줄이고 가운데 (옆은 흰 여백) — [11-22 사용자 "token 은 새로 배치, 화면만 가로로 키워 옆에 공간"] token 기본 1920x1080.
    events = [{t, hold_s?, marks: {칸 번호: "collision"|"good"|{type, text}}}] — 그 프레임에서 멈추고 표시."""
    lay = cfg.get("layout", "token"); arms = cfg["arms"]; fps = cfg.get("fps", 10); n_arm = len(arms)
    tmp = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    if lay == "token":
        AW, AH, VW, VH, GAP, TS = 480, 300, 512, 288, 40, cfg.get("title_size", 40)
        W = 120 + AW + GAP + VW + 120; TH = cfg.get("text_h", 185); RH = AH + 80 + 70   # [11-22 사용자 "문장과 첫 영상 사이 조금 넓혀"] 150 → 185
        H = TH + RH * n_arm + 20
        slots = [dict(a=(120, TH + RH * k), v=(120 + AW + GAP, TH + RH * k + (AH - VH) // 2)) for k in range(n_arm)]
        canvas = cfg.get("canvas", [1920, 1080]) if "canvas" in cfg else [1920, 1080]
    else:
        AW, AH, GAP, TS = 720, 420, 60, cfg.get("title_size", 40); VW, VH = AW, 405
        W = 60 + AW * n_arm + GAP * (n_arm - 1) + 60; TH = cfg.get("text_h", 190)
        tl = [wrap_title(tmp, a["title"], AW + GAP - 10, TS) for a in arms]; nl = max(len(x) for x in tl)
        H = TH + AH + 70 + VH + 30 + int(TS * 1.3) * nl + 20
        slots = [dict(a=(60 + k * (AW + GAP), TH), v=(60 + k * (AW + GAP), TH + AH + 70)) for k in range(n_arm)]
        canvas = cfg.get("canvas")
    W += W % 2; H += H % 2
    Q = 2 if cfg.get("layers_out") else 1   # [R1114] PPT 칸 영상은 2 배 해상도
    anims = [load_anim(a, (AW * Q, AH * Q)) for a in arms]; warps = [load_warp(a, (VW * Q, VH * Q)) for a in arms]
    n = min(min(len(x) for x in anims), min(len(x) for x in warps)); out = []
    if cfg.get("layers_out"):   # [R1114] mp4 대신 PPT 층 (같은 좌표 · 같은 시간축)
        import pptx_layers as PL
        idx, evs = [], []
        for t in range(n):
            idx.append(t); ev = [e for e in cfg.get("events") or [] if int(e["t"]) == t]
            if ev:
                mk = {}
                for e in ev:
                    mk.update(e["marks"])
                hold = int(round(max(e.get("hold_s", 3.0) for e in ev) * fps)); evs.append((len(idx), len(idx) + hold, mk)); idx += [t] * hold
        if not any(int(e["t"]) == n - 1 for e in cfg.get("events") or []):
            idx += [n - 1] * int(round(cfg.get("hold_end_s", 1.0) * fps))
        Ly = PL.Layers(cfg["layers_out"], W, H, fps); tmpd = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        Ly.text((60, 12, W - 60, TH - 12), PL.rich_runs(cfg["text"], cfg.get("highlights"), ccv.spans, ccv.GOLD), cfg.get("text_size", 38))

        def title_runs(text):   # ✔ · ✗ 는 글자로 (초록 · 빨강)
            return [(ch, GREEN if ch == "✔" else RED if ch == "✗" else (0, 0, 0)) for ch in text]
        for a, sl in zip(arms, slots):
            (ax, ay), (vx, vy) = sl["a"], sl["v"]
            if lay == "token":
                Ly.centered(CAP_ANIM, ax + AW // 2, ay + AH + 38, 24, w=AW); Ly.centered(CAP_WARP, vx + VW // 2, ay + AH + 38, 24, w=VW)
                Ly.text((0, ay + AH + 108 - TS * 0.7, W, ay + AH + 108 + TS * 0.7), title_runs(a["title"]), TS)
            else:
                for j, ln in enumerate(wrap_title(tmpd, a["title"], AW + GAP - 10, TS)):
                    cy = vy + VH + 30 + int(TS * 1.3) * j + TS // 2; Ly.text((vx - GAP / 2, cy - TS * 0.7, vx + VW + GAP / 2, cy + TS * 0.7), title_runs(ln), TS)
        for i, (a, sl) in enumerate(zip(arms, slots)):
            (ax, ay), (vx, vy) = sl["a"], sl["v"]; col = RED if a.get("border", "red") == "red" else GREEN
            Ly.video((ax, ay, ax + AW, ay + AH), anims[i], idx); Ly.video((vx, vy, vx + VW, vy + VH), warps[i], idx)
            Ly.rect((vx - 2.5, vy - 2.5, vx + VW + 2.5, vy + VH + 2.5), outline=col, width=5)
            if a.get("zoom_box"):
                print("[R1114] zoom_box 는 PPT 층에 아직 없음 — 빠짐", a["title"])
        fT = ccv.font(28)
        for s0, s1, mk in evs:
            for ai, m in mk.items():
                m = {"type": m} if isinstance(m, str) else m; kind = m.get("type", "collision"); (ax, ay), (vx, vy) = slots[int(ai)]["a"], slots[int(ai)]["v"]
                txt = m.get("text") or {"collision": "Collision", "lost": "Subject out of frame", "good": "No collision"}[kind]
                colr = (20, 170, 60) if kind == "good" else (230, 20, 20); dash = not (kind == "good" and not cfg.get("box_dashed")); bu = m.get("box_uv")
                for x0, y0, ww, hh in (((ax, ay, AW, AH),) if not bu else ()) + ((vx, vy, VW, VH),):
                    Ly.rect((x0 - 6, y0 - 6, x0 + ww + 5, y0 + hh + 5), outline=colr, width=6, dash=dash, t=(s0, s1))
                if bu:
                    c = arms[int(ai)]["_crop"]; mx = lambda u: ax + (u - c[0]) / (c[2] - c[0]) * AW; my = lambda v: ay + (v - c[1]) / (c[3] - c[1]) * AH
                    r = (max(ax, mx(bu[0])), max(ay, my(bu[1])), min(ax + AW, mx(bu[2])), min(ay + AH, my(bu[3])))
                    Ly.rect((r[0] + 2.5, r[1] + 2.5, r[2] - 2.5, r[3] - 2.5), outline=colr, width=5, dash=dash, t=(s0, s1))
                tw = tmpd.textlength(txt, font=fT); bx = (vx + (VW - tw) / 2 - 10, vy + VH - 50, vx + (VW + tw) / 2 + 10, vy + VH - 10)
                Ly.rect(bx, fill=colr, t=(s0, s1)); Ly.text(bx, txt, 28, color=(255, 255, 255), t=(s0, s1))
        Ly.save(len(idx), title=os.path.basename(cfg["out"])); return
    base = Image.new("RGB", (W, H), (255, 255, 255)); bd = ImageDraw.Draw(base)
    ccv.draw_rich(bd, cfg["text"], cfg.get("highlights"), (60, 12, W - 60, TH - 12), cfg.get("text_size", 38))
    for a, sl in zip(arms, slots):
        (ax, ay), (vx, vy) = sl["a"], sl["v"]
        if lay == "token":
            ccv.centered(bd, CAP_ANIM, ax + AW // 2, ay + AH + 38, 24); ccv.centered(bd, CAP_WARP, vx + VW // 2, ay + AH + 38, 24)
            title(bd, a["title"], W // 2, ay + AH + 108, TS)
        else:
            for j, ln in enumerate(wrap_title(bd, a["title"], AW + GAP - 10, TS)):
                title(bd, ln, vx + VW // 2, vy + VH + 30 + int(TS * 1.3) * j + TS // 2, TS)

    def fit(im):
        if not canvas:
            return np.asarray(im)
        cw, ch = canvas; sc = min(cw / W, ch / H); w2, h2 = int(round(W * sc)) // 2 * 2, int(round(H * sc)) // 2 * 2
        bg = Image.new("RGB", (cw, ch), (255, 255, 255)); bg.paste(im.resize((w2, h2), Image.LANCZOS), ((cw - w2) // 2, (ch - h2) // 2)); return np.asarray(bg)

    def frame(t, marks=None):
        im = base.copy(); d = ImageDraw.Draw(im)
        for i, (a, sl) in enumerate(zip(arms, slots)):
            (ax, ay), (vx, vy) = sl["a"], sl["v"]; col = RED if a.get("border", "red") == "red" else GREEN
            im.paste(anims[i][t], (ax, ay)); im.paste(warps[i][t], (vx, vy)); border(d, (vx, vy, vx + VW, vy + VH), col)
            zb = a.get("zoom_box")
            if zb:
                r = (ax + zb[0] * AW, ay + zb[1] * AH, ax + zb[2] * AW, ay + zb[3] * AH); ccv.dashed_rect(d, r, color=col, w=4)
                for (px, py), (qx, qy) in (((r[0], r[3]), (vx, vy)), ((r[2], r[3]), (vx + VW, vy))):
                    L = max(1, int(np.hypot(qx - px, qy - py) // 16))
                    for k in range(0, L, 2):
                        d.line([(px + (qx - px) * k / L, py + (qy - py) * k / L), (px + (qx - px) * min(1, (k + 1) / L), py + (qy - py) * min(1, (k + 1) / L))], fill=col, width=4)
        for ai, m in (marks or {}).items():   # [R1107] 사건 표시 — compose_compare_video 와 같은 모양 (빨간 점선 · 초록 실선 + 아래 글자 띠)
            m = {"type": m} if isinstance(m, str) else m; kind = m.get("type", "collision"); (ax, ay), (vx, vy) = slots[int(ai)]["a"], slots[int(ai)]["v"]
            txt = m.get("text") or {"collision": "Collision", "lost": "Subject out of frame", "good": "No collision"}[kind]
            colr = (20, 170, 60) if kind == "good" else (230, 20, 20); fT = ccv.font(28)
            bu = m.get("box_uv")   # [11-22 사용자 "충돌할 때 scene overlay 에서 충돌하는 부분에 박스"] 애니메이션 원본 프레임 정규화 [u0,v0,u1,v1] → crop · 칸 좌표
            for x0, y0, ww, hh in (((ax, ay, AW, AH),) if not bu else ()) + ((vx, vy, VW, VH),):
                r = (x0 - 9, y0 - 9, x0 + ww + 8, y0 + hh + 8)
                (d.rectangle(r, outline=colr, width=6) if kind == "good" and not cfg.get("box_dashed") else ccv.dashed_rect(d, r, color=colr, w=6, dash=16))
            if bu:
                c = arms[int(ai)]["_crop"]; mx = lambda u: ax + (u - c[0]) / (c[2] - c[0]) * AW; my = lambda v: ay + (v - c[1]) / (c[3] - c[1]) * AH
                r = (max(ax, mx(bu[0])), max(ay, my(bu[1])), min(ax + AW, mx(bu[2])), min(ay + AH, my(bu[3])))
                (d.rectangle(r, outline=colr, width=5) if kind == "good" and not cfg.get("box_dashed") else ccv.dashed_rect(d, r, color=colr, w=5, dash=12))   # [11-22] box_dashed = 초록 box 도 점선
            tw = d.textlength(txt, font=fT); bx = (vx + (VW - tw) / 2 - 10, vy + VH - 50, vx + (VW + tw) / 2 + 10, vy + VH - 10)
            d.rectangle(bx, fill=colr); d.text((bx[0] + 10, bx[1] + 4), txt, fill=(255, 255, 255), font=fT)
        return fit(im)
    for t in range(n):
        out.append(frame(t))
        ev = [e for e in cfg.get("events") or [] if int(e["t"]) == t]
        if ev:
            mk = {}
            for e in ev:
                mk.update(e["marks"])
            out += [frame(t, mk)] * int(round(max(e.get("hold_s", 3.0) for e in ev) * fps))
    if not any(int(e["t"]) == n - 1 for e in cfg.get("events") or []):   # 마지막 프레임 사건이면 표시된 채로 끝낸다 (표시 없는 정지 화면으로 돌아가지 않게)
        out += [frame(n - 1)] * int(round(cfg.get("hold_end_s", 1.0) * fps))
    import imageio.v2 as iio
    os.makedirs(os.path.dirname(cfg["out"]) or ".", exist_ok=True)
    iio.mimwrite(cfg["out"], out, fps=fps, quality=8, macro_block_size=1)
    if cfg.get("still"):
        Image.fromarray(out[cfg.get("still_frame", -1)]).save(cfg["still"])
    print("→", cfg["out"], f"{out[0].shape[1]}x{out[0].shape[0]}", len(out), "frames", len(cfg.get("events") or []), "events")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
    compose(json.load(open(a.config)))
