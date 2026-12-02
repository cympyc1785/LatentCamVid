"""이 코드가 답하는 질문: 입력 영상 + 카메라 문장 / 모델별 "4D 장면 위 생성 카메라" 그림 / 모델별 생성 카메라 렌더 영상을 논문 그림처럼 한 화면에 이어 붙인 비교 영상은?

레이아웃 (기본 1940x930, 사용자 11-21 예시 그림):
  위    : "Input video and text instruction" · 입력 영상 (검은 테두리) · 따옴표 문장 (카메라 동작 구절은 금색)
  가운데: "Generated camera overlaid with 4D scene" · 모델마다 그림 (정지 PNG 또는 영상), 선택: 빨간 점선 상자 (충돌 강조)
  아래  : "Rendered video with generated camera" · 모델마다 렌더 영상 (검은 테두리)
  맨 아래: 모델 이름
영상 입력은 mp4 또는 프레임 PNG 폴더. 길이가 다르면 짧은 것은 마지막 프레임 유지.

설정 JSON (글·영상만 바꿔 다시 쓰는 게 목적 — 모든 칸이 키 하나):
  {"out": "<mp4>", "fps": 10, "still": "<png, 선택>", "still_frame": 24,
   "input": "<mp4|프레임 폴더>", "instruction": "<문장>", "highlights": ["Follow", "pulling back ..."]   (없으면 자동: 카메라 동작 구절),
   "row_labels": ["Input video and\\ntext instruction", "Generated camera\\noverlaid with 4D scene", "Rendered video\\nwith generated camera"],
   "arms": [{"name": "DynaDirector\\n(Ours)", "fig": "<png|mp4|폴더>", "video": "<mp4|폴더>", "box": [x0,y0,x1,y1] (그림 안 비율, 선택)}, ...]}
사용:
  python viz/compose_compare_video.py --config <json>
  python viz/compose_compare_video.py --picked <results/trumans_sota_candidate/picked/<세그>> [--write_config <json>]   # picked 폴더 (meta.json · fig_*.png · blender/<arm>/rgb) 에서 설정을 만들어 바로 렌더
"""
import argparse, glob, json, os, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "LiberationSans-Bold.ttf")   # [11-21 사용자 "Arial 같은 거"] Arial 과 글자 폭이 같은 Liberation Sans (SIL OFL, fonts/LICENSE-LiberationSans). 설정 "font" 로 바꿀 수 있다
GOLD = (196, 152, 20)
ARMS_DEFAULT = [("DynaDirector\n(Ours)", "Ours"), ("E.T.*", "ET_ApOBB"), ("GenDoP*", "GenDoP_video"), ("GenDoP", "GenDoP_release")]
ROW_LABELS = ["Input video and\ntext instruction", "Generated camera\noverlaid with 4D scene", "Rendered video\nwith generated camera"]
# 자동 강조: 카메라 동작 구절 (동사부터 쉼표·마침표 전까지). 설정의 highlights 가 있으면 그것만 쓴다.
# 자동 강조 = 카메라 움직임 구절만 (subject 묘사는 빼고): 동사 + 방향어. 설정의 highlights 가 있으면 그것만 쓴다 (11-21 사용자 "색깔은 카메라 움직임 텍스트만").
_DIR = r"(?:\s+(?:and\s+)?(?:around|back(?:ward)?|forward|up(?:ward)?|down(?:ward)?|closer|in|out|away|sideways|to the (?:left|right)|left|right|while|the camera|it|them|him|her)\b)*"
MOTION = r"\b(?:follow(?:s|ing)?(?:\s+(?:them|him|her|it))?|circl\w*|orbit\w*|pull\w*|push\w*|ris(?:e|es|ing)|rais\w*|lower\w*|descend\w*|slid\w*|truck\w*|pan(?:s|ning)?|tilt\w*|dolly\w*|crane\w*|zoom\w*|camera\s+mov\w*(?:\s+(?:closer|in|out|back\w*|forward|upward|downward))?)\b" + _DIR


def font(sz):
    return ImageFont.truetype(FONT_B, sz)


def set_font(path):
    global FONT_B
    if path:
        FONT_B = path


def load_frames(src, size, crop=None):
    """mp4 · 프레임 폴더 · 정지 이미지 → size 로 줄인 RGB 프레임 목록. crop = [x0,y0,x1,y1] (0~1, 줄이기 전에 잘라냄 — 비율이 안 맞는 viser 시점 렌더용)."""
    if os.path.isdir(src):
        fs = sorted(glob.glob(f"{src}/*.png")) + sorted(glob.glob(f"{src}/*.jpg"))
        ims = [Image.open(f).convert("RGB") for f in fs]
    elif src.lower().endswith((".png", ".jpg", ".jpeg")):
        ims = [Image.open(src).convert("RGB")]
    else:
        import imageio.v2 as iio
        ims = [Image.fromarray(f[..., :3]) for f in iio.mimread(src, memtest=False)]
    if crop:
        ims = [im.crop((int(crop[0] * im.width), int(crop[1] * im.height), int(crop[2] * im.width), int(crop[3] * im.height))) for im in ims]
    return [im.resize(size, Image.LANCZOS) for im in ims]


def spans(text, phrases):
    """강조 구간 [(start, end)] — 설정 phrases (대소문자 무시) 또는 자동 MOTION."""
    out = []
    if phrases:
        for ph in phrases:
            for m in re.finditer(re.escape(ph), text, re.I):
                out.append((m.start(), m.end()))
    else:
        for m in re.finditer(MOTION, text, re.I):
            t = text[m.start():m.end()]; t2 = re.sub(r"\s+(?:and|while)\s*$", "", t)   # 끝에 매달린 접속사는 빼기
            out.append((m.start(), m.start() + len(t2.rstrip())))
        out.sort(); mg = []
        for a_, b_ in out:   # "pulling back and sliding ..." 처럼 and/while 로만 떨어진 구절은 한 덩어리로
            if mg and re.fullmatch(r"\s+(?:and|while)\s+", text[mg[-1][1]:a_] or "x"):
                mg[-1] = (mg[-1][0], b_)
            else:
                mg.append((a_, b_))
        out = mg
    return out


def draw_rich(d, text, phrases, box, sz):
    """따옴표 문장을 box (x0,y0,x1,y1) 가운데 정렬로 줄바꿈해 그린다. 강조 구간은 금색."""
    f = font(sz); text = f"“{text}”"; sp = [(a + 1, b + 1) for a, b in spans(text[1:-1], phrases)]
    col = [GOLD if any(a <= i < b for a, b in sp) else (0, 0, 0) for i in range(len(text))]
    words, lines, cur, x0, y0, x1, y1 = re.split(r"(\s+)", text), [], "", *box
    for w in words:   # 폭에 맞춰 줄바꿈 (공백 토큰 포함 → 원문 위치 유지)
        if cur and d.textlength((cur + w).rstrip(), font=f) > x1 - x0:
            lines.append(cur); cur = w.lstrip() if w.isspace() else w
        else:
            cur += w
    lines.append(cur)
    lh = int(sz * 1.25); y = y0 + max(0, (y1 - y0 - lh * len(lines)) // 2); pos = 0
    for ln in lines:
        start = text.find(ln, pos); pos = start + len(ln); lw = d.textlength(ln.rstrip(), font=f); x = x0 + (x1 - x0 - lw) / 2
        for i, ch in enumerate(ln.rstrip()):
            d.text((x, y), ch, fill=col[start + i], font=f); x += d.textlength(ch, font=f)
        y += lh


def centered(d, text, cx, cy, sz):
    f = font(sz); ls = text.split("\n"); lh = int(sz * 1.25); y = cy - lh * len(ls) / 2
    for ln in ls:
        d.text((cx - d.textlength(ln, font=f) / 2, y), ln, fill=(0, 0, 0), font=f); y += lh


def dashed_rect(d, r, color=(230, 20, 20), w=4, dash=16):
    x0, y0, x1, y1 = r
    for (a, b), (c, e) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        L = max(abs(c - a), abs(e - b)); n = max(1, int(L // dash))
        for k in range(0, n, 2):
            t0, t1 = k / n, min(1, (k + 1) / n)
            d.line([(a + (c - a) * t0, b + (e - b) * t0), (a + (c - a) * t1, b + (e - b) * t1)], fill=color, width=w)


def compose(cfg):
    set_font(cfg.get("font"))
    W, H = cfg.get("size", [1940, 930]); fps = cfg.get("fps", 10); arms = cfg["arms"]; n = len(arms)
    labels = cfg.get("row_labels", ROW_LABELS)
    pw, ph, gap, x0 = 363, 205, 5, 402                      # 모델 칸 크기 · 간격 · 시작 x
    cols = [x0 + i * (pw + gap) for i in range(n)]
    # [11-21 사용자 "수직 기준 가운데 정렬"] 내용 전체 (입력 칸 위 ~ 모델 이름 아래) 를 캔버스 세로 가운데로: 기준 배치에 oy 를 더한다
    nl = max(len(a["name"].split("\n")) for a in arms); top0, bot0 = 38 - 3, 805 + int(34 * 1.25) * nl / 2
    oy = int(round((H - (bot0 - top0)) / 2 - top0)) if cfg.get("vcenter", True) else 0
    in_box = (406, 38 + oy, 406 + 370, 38 + 210 + oy)        # 입력 영상 칸
    y_fig, y_vid, y_name = 320 + oy, 545 + oy, 805 + oy
    base = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(base)
    centered(d, labels[0], 203, 148 + oy, 32); centered(d, labels[1], 192, 398 + oy, 25); centered(d, labels[2], 205, 650 + oy, 25)
    draw_rich(d, cfg["instruction"], cfg.get("highlights"), (820, 60 + oy, 1890, 230 + oy), 28)
    for c, a in zip(cols, arms):
        centered(d, a["name"], c + pw / 2, y_name, 34)
    Q = 2 if cfg.get("layers_out") else 1   # [R1114] PPT 칸 영상은 2 배 해상도
    inp = load_frames(cfg["input"], ((in_box[2] - in_box[0]) * Q, (in_box[3] - in_box[1]) * Q))
    figs = [load_frames(a["fig"], (pw * Q, ph * Q), a.get("fig_crop")) for a in arms]
    vids = [load_frames(a["video"], (pw * Q, ph * Q)) for a in arms]
    T = max([len(inp)] + [len(v) for v in vids] + [len(f) for f in figs])
    if cfg.get("layers_out"):   # [R1114] mp4 대신 PPT 층 (같은 좌표 · 같은 시간축)
        import pptx_layers as PL
        idx, evs = [], []
        for t in range(T):
            idx.append(t); ev = [e for e in cfg.get("events") or [] if int(e["t"]) == t]
            if ev:
                hold = max(int(e.get("hold", round(3.0 * fps))) for e in ev); evs.append((len(idx), len(idx) + hold, ev)); idx += [t] * hold
        Ly = PL.Layers(cfg["layers_out"], W, H, fps)
        Ly.centered(labels[0], 203, 148 + oy, 32, w=380); Ly.centered(labels[1], 192, 398 + oy, 25, w=380); Ly.centered(labels[2], 205, 650 + oy, 25, w=380)
        Ly.text((820, 60 + oy, 1890, 230 + oy), PL.rich_runs(cfg["instruction"], cfg.get("highlights"), spans, GOLD), 28)
        for c, a in zip(cols, arms):
            Ly.centered(a["name"], c + pw / 2, y_name, 34, w=pw + gap)
        Ly.rect((in_box[0] - 3, in_box[1] - 3, in_box[2] + 3, in_box[3] + 3), fill=(0, 0, 0)); Ly.video(in_box, inp, idx)
        for c, a, fg in zip(cols, arms, figs):
            Ly.video((c, y_fig, c + pw, y_fig + ph), fg, idx)
            if a.get("box"):
                bx = a["box"]; Ly.rect((c + bx[0] * pw, y_fig + bx[1] * ph, c + bx[2] * pw, y_fig + bx[3] * ph), outline=(230, 20, 20), width=4, dash=True)
        Ly.rect((cols[0] - 3, y_vid - 3, cols[-1] + pw + 3, y_vid + ph + 3), fill=(0, 0, 0))
        for c, vd in zip(cols, vids):
            Ly.video((c, y_vid, c + pw, y_vid + ph), vd, idx)
        tmpd = ImageDraw.Draw(Image.new("RGB", (8, 8))); fT = font(24)
        for s0, s1, ev in evs:
            for e in ev:
                for ai, m in e["marks"].items():
                    c = cols[int(ai)]; kind = m.get("type", "collision"); txt = m.get("text") or {"collision": "Collision", "lost": "Subject out of frame", "good": "Subject in frame"}[kind]
                    colr = {"collision": (230, 20, 20), "lost": (230, 20, 20), "good": (20, 170, 60)}[kind]
                    for y0 in ((y_fig, y_vid) if m.get("both", True) else (y_vid,)):
                        r = (c + 0.5, y0 + 0.5, c + pw - 0.5, y0 + ph - 0.5)
                        if y0 == y_fig and m.get("box_uv"):   # [R1116] overlay 칸은 충돌 부위만 좁힌 상자 (칸 비율 u0,v0,u1,v1)
                            u0, v0, u1, v1 = m["box_uv"]; r = (c + u0 * pw, y0 + v0 * ph, c + u1 * pw, y0 + v1 * ph)
                        Ly.rect(r, outline=colr, width=5, dash=not (kind == "good" and not cfg.get("good_dashed")), t=(s0, s1))
                    tw = tmpd.textlength(txt, font=fT); bx = (c + (pw - tw) / 2 - 8, y_vid + ph - 40, c + (pw + tw) / 2 + 8, y_vid + ph - 8)
                    Ly.rect(bx, fill=colr, t=(s0, s1)); Ly.text(bx, txt, 24, color=(255, 255, 255), t=(s0, s1))
        Ly.save(len(idx), title=os.path.basename(os.path.dirname(os.path.abspath(cfg["out"])))); return
    frames = []
    for t in range(T):
        im = base.copy(); dd = ImageDraw.Draw(im)
        im.paste(inp[min(t, len(inp) - 1)], in_box[:2]); dd.rectangle([in_box[0] - 3, in_box[1] - 3, in_box[2] + 2, in_box[3] + 2], outline=(0, 0, 0), width=3)
        for c, a, fg, vd in zip(cols, arms, figs, vids):
            im.paste(fg[min(t, len(fg) - 1)], (c, y_fig))
            if a.get("box"):
                bx = a["box"]; dashed_rect(dd, (c + bx[0] * pw, y_fig + bx[1] * ph, c + bx[2] * pw, y_fig + bx[3] * ph))
            im.paste(vd[min(t, len(vd) - 1)], (c, y_vid))
        dd.rectangle([cols[0] - 3, y_vid - 3, cols[-1] + pw + 2, y_vid + ph + 2], outline=(0, 0, 0), width=3)
        for c in cols[1:]:   # [11-21 사용자] 칸 사이 간격 전체를 검게 채워 흰 틈이 안 보이게
            dd.rectangle([c - gap, y_vid, c - 1, y_vid + ph - 1], fill=(0, 0, 0))
        frames.append(np.asarray(im))
        ev = [e for e in cfg.get("events") or [] if int(e["t"]) == t]
        if ev:   # [R1098] 사건 프레임: 멈춰서 (hold 프레임) 표시 — collision · lost = 빨간 점선 · good = 초록 실선, 칸 위 글자
            hold = max(int(e.get("hold", round(3.0 * fps))) for e in ev)
            mk = Image.fromarray(frames[-1].copy()); md = ImageDraw.Draw(mk); fT = font(24)
            for e in ev:
                for ai, m in e["marks"].items():
                    ai = int(ai); c = cols[ai]; kind = m.get("type", "collision"); txt = m.get("text") or {"collision": "Collision", "lost": "Subject out of frame", "good": "Subject in frame"}[kind]
                    colr = {"collision": (230, 20, 20), "lost": (230, 20, 20), "good": (20, 170, 60)}[kind]   # [11-21 사용자] subject out of frame 도 빨강
                    for y0 in ((y_fig, y_vid) if m.get("both", True) else (y_vid,)):
                        r = (c - 2, y0 - 2, c + pw + 1, y0 + ph + 1)   # [11-21] 칸 경계 (영상 검은 테두리 위) 에 딱 맞춤
                        if y0 == y_fig and m.get("box_uv"):   # [R1116] 사용자 "overlay 에서 해당 부위에 직사각형 점선으로 좁혀서" — 칸 비율 (u0,v0,u1,v1)
                            u0, v0, u1, v1 = m["box_uv"]; r = (c + u0 * pw, y0 + v0 * ph, c + u1 * pw, y0 + v1 * ph)
                        (md.rectangle(r, outline=colr, width=5) if kind == "good" and not cfg.get("good_dashed") else dashed_rect(md, r, color=colr, w=5, dash=14))   # [11-22] good_dashed = 초록도 점선
                    tw = md.textlength(txt, font=fT); bx = (c + (pw - tw) / 2 - 8, y_vid + ph - 40, c + (pw + tw) / 2 + 8, y_vid + ph - 8)
                    md.rectangle(bx, fill=colr); md.text((bx[0] + 8, bx[1] + 3), txt, fill=(255, 255, 255), font=fT)
            frames += [np.asarray(mk)] * hold
    import imageio.v2 as iio
    os.makedirs(os.path.dirname(os.path.abspath(cfg["out"])), exist_ok=True)
    iio.mimwrite(cfg["out"], frames, fps=fps, quality=8, macro_block_size=1)
    if cfg.get("still"):
        Image.fromarray(frames[min(cfg.get("still_frame", 24), T - 1)]).save(cfg["still"])
    print("saved", cfg["out"], f"{len(frames)} frames ({len(cfg.get('events') or [])} events)", cfg.get("still", ""))


def blocked_frac(rgb_dir):
    """[R1098] 렌더 프레임마다 '막힘' 비율 = 국소 밝기 변화가 거의 없는 (|∇| < 3) 픽셀 비율 — 벽 속에서 찍으면 한 면만 보여 1 에 가깝다."""
    import glob as _g
    out = []
    for f in sorted(_g.glob(f"{rgb_dir}/*.png")):
        g = np.asarray(Image.open(f).convert("L").resize((240, 135)), np.float32)
        gx, gy = np.abs(np.diff(g, axis=1))[:-1], np.abs(np.diff(g, axis=0))[:, :-1]
        out.append(float(((gx < 3) & (gy < 3)).mean()))
    return np.array(out)


def detect_events_trumans(d, arms_tags, max_events=3, hold_s=3.0, fps=10):   # [11-21 사용자 "3초로"]
    """[R1098] TRUMANS picked 폴더 → 사건 프레임 자동: (1) 모델별 첫 mesh 충돌 프레임 (SOTA 표와 같은 lbm.mesh_collision.mesh_behind_profile,
    margin 0.02·S, 정적+동적) (2) Ours 는 subject OBB 가 화면 안 (꼭짓점 ≥ 6/8) 인데 다른 모델은 OBB 가 거의 밖 (≤ 2/8) 인 첫 프레임 → Ours 'good' · 그 모델 'lost'.
    카메라 = blender/<arm>/poses.npz (Blender 렌더와 같은 pose, blend world) · OBB = CineSync subjects.npz (anchor) 를 mesh_grid anchor 로 blend world 로."""
    import sys as _s
    DSD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); _s.path.insert(0, DSD)
    from lbm.mesh_collision import MeshClearance, mesh_behind_profile
    M = json.load(open(f"{d}/meta.json")); v, k = M["video"], M["key"]
    mesh = MeshClearance(f"{DSD}/out_trumans/{v}/mesh_grid.npz"); S = json.load(open(f"{DSD}/out_trumans/{v}/scene_graph.json"))["scale"]["S"]
    segs = {x["key"]: x for x in json.load(open(f"/data1/cympyc1785/data/CineSync/_v1/trumans/{v}/segments.json"))["segments"]}; an = segs[k].get("anchor") or "dyn_0"
    sj = np.load(f"/data1/cympyc1785/data/CineSync/_v1/trumans/{v}/subjects.npz"); tr, ax = sj[f"track__{an}"], sj[f"axes__{an}"]; A = mesh.anchor_c2w
    W_, H_ = 480, 270; fx = W_ * 25 / 36
    def vis(Pb):   # Pb: blend world c2w (OpenCV 축)
        out = []
        for t in range(len(Pb)):
            C = [A[:3, :3] @ (tr[t] + ax[t] @ np.array(s_)) + A[:3, 3] for s_ in ((x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))]
            w2c = np.linalg.inv(Pb[t]); n = 0
            for c_ in C:
                q = w2c[:3, :3] @ c_ + w2c[:3, 3]
                if q[2] > 1e-3 and 0 <= fx * q[0] / q[2] + W_ / 2 < W_ and 0 <= fx * q[1] / q[2] + H_ / 2 < H_:
                    n += 1
            out.append(n)
        return np.array(out)
    P = {i: np.load(f"{d}/blender/{t}/poses.npz")["cam_c2w"] for i, t in enumerate(arms_tags)}
    ev = []
    for i, Pb in P.items():
        if i == 0:
            continue
        # [11-21 사용자 "애매하게 충돌하는 애는 빼고 완전히 벽을 뚫어서 렌더링이 막히는 애들만"] 카메라가 벽 속·옆방 (정적 free 성분 밖, mesh 격자) 이고
        # 그 프레임 렌더가 막힌 (화면 대부분이 무늬 없는 한 면) 프레임만 충돌 사건. 표면 근처 margin 위반 (스침) 은 표시 안 함.
        _, s_reach = mesh.static_clearance(Pb[:, :3, 3]); inside = ~np.asarray(s_reach, bool)
        blk = blocked_frac(f"{d}/blender/{arms_tags[i]}/rgb")
        bad = inside & (blk >= 0.6)
        if bad.any():
            t0 = int(np.argmax(np.where(bad, blk, -1)))   # 가장 확실히 막힌 프레임
            ev.append(dict(t=t0, marks={str(i): dict(type="collision")}))
    V = {i: vis(Pb) for i, Pb in P.items()}
    return framing_events(V, ev, max_events, hold_s, fps)


def obb_in_frame_counts(c2w_cv, K, W_, H_, tr, ax):
    """프레임마다 subject OBB 꼭짓점 8 개 중 화면 안 (카메라 앞) 개수. c2w_cv (F,4,4) OpenCV · K 3x3 · tr (F,3) 중심 · ax (F,3,3) 열 = 반길이 벡터 (같은 world)."""
    out = []
    for t in range(len(c2w_cv)):
        w2c = np.linalg.inv(c2w_cv[t]); ti = min(t, len(tr) - 1); n = 0
        for s_ in ((x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)):
            q = w2c[:3, :3] @ (tr[ti] + ax[ti] @ np.array(s_)) + w2c[:3, 3]
            if q[2] > 1e-3 and 0 <= K[0, 0] * q[0] / q[2] + K[0, 2] < W_ and 0 <= K[1, 1] * q[1] / q[2] + K[1, 2] < H_:
                n += 1
        out.append(n)
    return np.array(out)


def subject_points_in_frame(pts_by_t, c2w_cv, K, W_, H_):
    """프레임마다 subject 점 (그 시각 OBB 안 점군, pts_by_t[t] (N,3)) 중 카메라 앞 · 화면 안 비율 (0~1, 점 없으면 nan). 가림은 안 본다."""
    out = []
    for t in range(len(c2w_cv)):
        P = pts_by_t[min(t, len(pts_by_t) - 1)]
        if len(P) == 0:
            out.append(np.nan); continue
        w2c = np.linalg.inv(c2w_cv[t]); q = P @ w2c[:3, :3].T + w2c[:3, 3]; z = q[:, 2]; ok = z > 1e-3
        u = K[0, 0] * q[:, 0] / np.maximum(z, 1e-3) + K[0, 2]; v = K[1, 1] * q[:, 1] / np.maximum(z, 1e-3) + K[1, 2]
        out.append(float((ok & (u >= 0) & (u < W_) & (v >= 0) & (v < H_)).mean()))
    return np.array(out)


def framing_events(V, ev=None, max_events=3, hold_s=3.0, fps=10, good=6, lost=2):
    """V = {칸 번호: 프레임별 OBB 화면 안 꼭짓점 수} (0 = Ours). Ours ≥ 6/8 인데 다른 모델 ≤ 2/8 인 첫 프레임 → Ours 'good' · 그 모델 'lost'.
    ev (충돌 등 이미 정한 사건) 와 합쳐 3 프레임 안은 한 번 멈춤으로, 앞에서 max_events 개."""
    ev = list(ev or [])
    for i in V:
        if i == 0:
            continue
        hit = np.where((V[0] >= good) & (V[i] <= lost))[0]   # TRUMANS = OBB 꼭짓점 수 (6/2), 실제 영상 = subject 점 비율 (0.5/0, 11-21 사용자 "일부라도 보이면 빼")
        if len(hit) and not any(str(i) in e["marks"] for e in ev):
            ev.append(dict(t=int(hit[0]), marks={"0": dict(type="good"), str(i): dict(type="lost")}))
    ev.sort(key=lambda e: e["t"]); mg = []
    for e in ev:   # 3 프레임 안의 사건은 한 번 멈춤으로
        if mg and e["t"] - mg[-1]["t"] <= 3:
            mg[-1]["marks"].update(e["marks"])
        else:
            mg.append(e)
    for e in mg:
        e["hold"] = int(round(hold_s * fps))
    return mg[:max_events]


def config_from_picked(d):
    """results/trumans_sota_candidate/picked/<세그> → 설정 (meta.json VLM 문장 · source 프레임 · 가운데 = anim_<arm>/ (움직이는 4D 장면 + 누적 frustum, render_fig --animate) 가 있으면 그것, 없으면 fig_<arm>.png · blender/<arm>/rgb)."""
    M = json.load(open(f"{d}/meta.json")); v = M["video"]
    src = json.load(open(f"/data1/cympyc1785/data/CineSync/_v1/trumans/{v}/meta.json"))["src"]["frames"]
    tag = os.path.basename(os.path.normpath(d))
    return dict(out=f"{d}/compare_video.mp4", still=f"{d}/compare_still.png", still_frame=48, fps=10, input=src, instruction=M["vlm_text"], highlights=None,
                row_labels=ROW_LABELS, arms=[dict(name=nm, fig=(f"{d}/anim_{a}" if os.path.isdir(f"{d}/anim_{a}") else f"{d}/fig_{a}.png"), video=f"{d}/blender/{a}/rgb", box=None) for nm, a in ARMS_DEFAULT], _from=tag)


def reel(out, inputs, fps=10, hold=0.5):
    """[11-21] 비교 영상 여러 편을 차례로 이어 붙인 한 편 (편 사이 마지막 프레임 hold 초 유지)."""
    import imageio.v2 as iio
    fr = []
    for p in inputs:
        g = [f[..., :3] for f in iio.mimread(p, memtest=False)]; fr += g + [g[-1]] * int(round(hold * fps))
    iio.mimwrite(out, fr, fps=fps, quality=8, macro_block_size=1); print("saved reel", out, len(fr), "frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--picked"); ap.add_argument("--write_config")
    ap.add_argument("--reel", help="이어 붙인 영상 저장 경로 (--inputs 의 mp4 를 차례로)"); ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--auto_events", action="store_true", help="[R1098] TRUMANS picked: 충돌·framing 사건을 자동 계산해 설정 events 에 쓴다 (손본 events 를 덮어씀)"); a = ap.parse_args()
    if a.reel:
        reel(a.reel, a.inputs); raise SystemExit
    if a.picked:
        cfg = config_from_picked(a.picked)
        wc = a.write_config or f"{a.picked}/compare_config.json"
        if os.path.isfile(wc):   # 이미 손본 설정이 있으면 그것을 쓴다 (글·상자 수정 보존)
            cfg = json.load(open(wc))
        else:
            json.dump(cfg, open(wc, "w"), indent=1, ensure_ascii=False)
        if a.auto_events or "events" not in cfg:
            cfg["events"] = detect_events_trumans(a.picked, [t for _, t in ARMS_DEFAULT], fps=cfg.get("fps", 10))
            json.dump(cfg, open(wc, "w"), indent=1, ensure_ascii=False); print("events", cfg["events"])
    else:
        cfg = json.load(open(a.config))
    compose(cfg)
