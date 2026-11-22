"""이 코드가 답하는 질문: 비교·ablation 영상 (compose_compare_video · compose_ablation_video) 을 영상 한 장이 아니라
글자·테두리·칸별 영상·사건 표시가 따로 살아 있는 PowerPoint 슬라이드로 만들면? (R1114, 사용자 11-23 "저 형식처럼 ppt로")

두 단계:
  1) 합성기에 설정 "layers_out": "<폴더>" 를 주면 mp4 대신 이 폴더에 layers.json + 칸별 clip_*.mp4 (사건 멈춤 프레임까지 같은 시간축) 를 쓴다.
     좌표는 합성기 캔버스 픽셀 그대로 — 배치 코드를 복사하지 않고 합성기 안에서 기록한다.
  2) build: layers.json 여러 개 → 슬라이드 하나씩. 칸 영상은 슬라이드가 열리면 같이 자동 재생, 사건 표시 (점선 상자·글자 띠) 는
     그 프레임 시각 (frame / fps 초) 에 나타났다가 멈춤이 끝나면 사라지는 PowerPoint 애니메이션.
사용:
  python viz/pptx_layers.py --out deck.pptx --layers <dir1> <dir2> ...      (python-pptx 필요)
"""
import argparse, json, os
import numpy as np


class Layers:
    """합성기가 그리는 요소를 캔버스 픽셀 좌표로 기록. t = (시작, 끝) 출력 프레임 구간 (None = 항상)."""

    def __init__(self, out_dir, W, H, fps, max_w=720, quality=6):
        self.d, self.W, self.H, self.fps, self.el, self.nv, self.max_w, self.quality = out_dir, W, H, fps, [], 0, max_w, quality
        os.makedirs(out_dir, exist_ok=True)

    def text(self, rect, runs, size, color=(0, 0, 0), align="center", t=None):
        """runs = [(글자, (r,g,b))] 또는 문자열. '\n' 은 줄바꿈 (문단)."""
        if isinstance(runs, str):
            runs = [(runs, color)]
        self.el.append(dict(type="text", rect=[float(v) for v in rect], runs=[[s, list(c)] for s, c in runs], size=size, align=align, t=t))

    def centered(self, text, cx, cy, sz, w=None):
        nl = len(text.split("\n")); lh = sz * 1.25; w = w or max(400, sz * 14)
        self.text((cx - w / 2, cy - lh * nl / 2, cx + w / 2, cy + lh * nl / 2), text, sz)

    def rect(self, rect, outline=None, width=0, dash=False, fill=None, t=None):
        self.el.append(dict(type="rect", rect=[float(v) for v in rect], outline=list(outline) if outline else None, width=width, dash=dash,
                            fill=list(fill) if fill else None, t=t))

    def video(self, rect, frames, idx):
        """frames = PIL 목록 · idx = 출력 프레임마다 쓸 원본 번호 (사건 멈춤 포함) → clip mp4 + 첫 프레임 poster."""
        import imageio.v2 as iio
        p = f"{self.d}/clip_{self.nv:02d}.mp4"; self.nv += 1
        f0 = frames[0]; sc = min(1.0, self.max_w / f0.width); sz = (int(f0.width * sc) // 2 * 2, int(f0.height * sc) // 2 * 2)   # 용량: 칸 폭 상한
        small = {i: np.asarray(frames[min(i, len(frames) - 1)].convert("RGB").resize(sz)) for i in set(idx)}; arr = [small[i] for i in idx]
        iio.mimwrite(p, arr, fps=self.fps, quality=self.quality, macro_block_size=1)
        iio.imwrite(p[:-4] + ".jpg", arr[0], quality=90)
        self.el.append(dict(type="video", rect=[float(v) for v in rect], path=os.path.abspath(p), poster=os.path.abspath(p[:-4] + ".jpg")))

    def save(self, n_frames, title=""):
        json.dump(dict(W=self.W, H=self.H, fps=self.fps, n_frames=n_frames, title=title, elements=self.el), open(f"{self.d}/layers.json", "w"), indent=1, ensure_ascii=False)
        print("layers →", self.d, len(self.el), "elements", n_frames, "frames")


def rich_runs(text, phrases, spans_fn, gold, black=(0, 0, 0)):
    """따옴표 문장 → (글자, 색) 구간 목록 — compose_compare_video.draw_rich 와 같은 금색 규칙."""
    sp = spans_fn(text, phrases); runs, cur, col = [], "“", black
    for i, ch in enumerate(text):
        c = gold if any(a <= i < b for a, b in sp) else black
        if c != col and cur:
            runs.append((cur, col)); cur = ""
        col = c; cur += ch
    if col != black:
        runs.append((cur, col)); cur = ""
    runs.append((cur + "”", black))
    return [r for r in runs if r[0]]


# ---------------- build (python-pptx) ----------------
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def _timing(videos, anims, n_ms):
    """videos = [(spid, dur_ms)] 슬라이드 열리면 같이 재생 · anims = [(spid, 시작 ms, 끝 ms|None)] 나타남/사라짐."""
    ids = iter(range(3, 100000)); eff = []

    def par(cls, preset, delay, inner, node, grp=False):
        g = ' grpId="0"' if grp else ""
        return (f'<p:par><p:cTn id="{next(ids)}" presetID="{preset}" presetClass="{cls}" presetSubtype="0" fill="hold"{g} nodeType="{node}">'
                f'<p:stCondLst><p:cond delay="{int(delay)}"/></p:stCondLst><p:childTnLst>{inner}</p:childTnLst></p:cTn></p:par>')

    def vis(spid, val):
        return (f'<p:set><p:cBhvr><p:cTn id="{next(ids)}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
                f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
                f'<p:to><p:strVal val="{val}"/></p:to></p:set>')
    first = True
    for spid, dur in videos:
        cmd = (f'<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="{next(ids)}" dur="{dur}" fill="hold"/>'
               f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd>')
        eff.append(par("mediacall", 1, 0, cmd, "afterEffect" if first else "withEffect")); first = False
    for spid, s, e in anims:
        eff.append(par("entr", 1, s, vis(spid, "visible"), "withEffect", True))
        if e is not None:
            eff.append(par("exit", 1, e, vis(spid, "hidden"), "withEffect", True))
    media = "".join(f'<p:video><p:cMediaNode vol="0" mute="1"><p:cTn id="{next(ids)}" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst>'
                    f'</p:cTn><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cMediaNode></p:video>' for spid, _ in videos)
    bld = "".join(f'<p:bldP spid="{s}" grpId="0"/>' for s in dict.fromkeys(s for s, _, _ in anims))
    return (f'<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
            f'<p:par><p:cTn id="{next(ids)}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
            f'<p:par><p:cTn id="{next(ids)}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>{"".join(eff)}</p:childTnLst></p:cTn></p:par>'
            f'</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn>'
            f'<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            f'<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
            f'{media}</p:childTnLst></p:cTn></p:par></p:tnLst>' + (f'<p:bldLst>{bld}</p:bldLst>' if bld else "") + '</p:timing>')


def build(layer_dirs, out, slide_w=13.333, slide_h=7.5, margin=0.15, font="Arial"):
    from lxml import etree
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.dml import MSO_LINE
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Emu, Inches, Pt
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(slide_w), Inches(slide_h)
    for ld in layer_dirs:
        L = json.load(open(f"{ld}/layers.json")); W, H, fps = L["W"], L["H"], L["fps"]
        s = min((slide_w - 2 * margin) / W, (slide_h - 2 * margin) / H); ox, oy = (slide_w - W * s) / 2, (slide_h - H * s) / 2
        E = lambda x, o: Emu(int(round((o + x * s) * 914400)))
        geo = lambda r: (E(r[0], ox), E(r[1], oy), Emu(int(round((r[2] - r[0]) * s * 914400))), Emu(int(round((r[3] - r[1]) * s * 914400))))
        sl = prs.slides.add_slide(prs.slide_layouts[6]); videos, anims = [], []
        ms = lambda f: int(round(f / fps * 1000)); n_ms = ms(L["n_frames"])
        for k, e in enumerate(L["elements"]):
            if e["type"] == "video":
                sh = sl.shapes.add_movie(e["path"], *geo(e["rect"]), poster_frame_image=e["poster"], mime_type="video/mp4"); sh.name = f"video_{k}"
                videos.append((sh.shape_id, n_ms)); continue
            if e["type"] == "rect":
                sh = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, *geo(e["rect"])); sh.name = f"rect_{k}"; sh.shadow.inherit = False
                if e["fill"]:
                    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor(*e["fill"])
                else:
                    sh.fill.background()
                if e["outline"]:
                    sh.line.color.rgb = RGBColor(*e["outline"]); sh.line.width = Pt(e["width"] * s * 72)
                    if e["dash"]:
                        sh.line.dash_style = MSO_LINE.DASH
                else:
                    sh.line.fill.background()
            else:   # text
                sh = sl.shapes.add_textbox(*geo(e["rect"])); sh.name = f"text_{k}"; tf = sh.text_frame; tf.word_wrap = True
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
                para = tf.paragraphs[0]; first = True
                for txt, col in e["runs"]:
                    for j, piece in enumerate(txt.split("\n")):
                        if j > 0:
                            para = tf.add_paragraph()
                        para.alignment = {"center": PP_ALIGN.CENTER, "left": PP_ALIGN.LEFT}[e["align"]]
                        if piece:
                            r = para.add_run(); r.text = piece; f = r.font; f.name = "Segoe UI Symbol" if piece in ("✔", "✗") else font; f.bold = True; f.size = Pt(e["size"] * s * 72); f.color.rgb = RGBColor(*col)
                    first = False
            if e.get("t"):
                a, b = e["t"]; anims.append((sh.shape_id, ms(a), None if b >= L["n_frames"] else ms(b)))
        old = sl._element.find(f"{{{P_NS}}}timing")
        if old is not None:
            sl._element.remove(old)
        sl._element.append(etree.fromstring(_timing(videos, anims, n_ms)))
        if L.get("title"):
            sl.notes_slide.notes_text_frame.text = L["title"]
    prs.save(out); print("pptx →", out, len(layer_dirs), "slides")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--layers", nargs="+", required=True); a = ap.parse_args()
    build(a.layers, a.out)
