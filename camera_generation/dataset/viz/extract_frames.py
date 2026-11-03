"""이 코드가 답하는 질문: 여러 모델의 비교 영상에서 내가 고른 시점의 프레임을 모델마다 따로 (원본 해상도) 저장하려면?

구조 (사용자 11-03 "지정한 프레임을 보고 해당하는 시간의 각 영상의 프레임을 따로 저장"):
  manifest json = {"name": 묶음 이름, "ref_frames": 기준 프레임 수 (49), "videos": [{"label": "...", "path": "...", "frames": (선택) 앞 N 프레임만}]}
  preview : 묶음 영상 (칸마다 라벨 + "frame NN") → 프레임 고르기용
  extract : --frames f1 f2 … (기준 시간축 0..ref_frames-1) → <out>/<name>/fNNN/<label>.png + fNNN_sheet.png + index.json
  시간 맞추기: 영상 길이가 다르면 같은 시점으로 비례 환산 (i_v = round(f · (N_v − 1) / (ref − 1))), 실제로 쓴 번호를 index.json 에 남긴다.
  vista   : results/<vista 폴더>/<scene>/<tag>/video.mp4 에서 preset 별 manifest 를 만든다 (R722 빠른 bike 묶음).
사용:
  python viz/extract_frames.py vista --root results/20261103_bike_vista --scene 7886da91-... --out results/20261103_bike_vista/frames
  python viz/extract_frames.py preview --manifest <m.json> --out <dir>
  python viz/extract_frames.py extract --manifest <m.json> --frames 12 30 48 --out <dir>
  python viz/extract_frames.py serve --manifest_dir <manifest 폴더> --out <dir> --port 8087   # 브라우저: 슬라이더·←/→ 로 보고 "저장" (사용자 11-03 "브라우저에서 interactive 로")"""
import json
import os
import re
import sys
from argparse import ArgumentParser

import cv2
import imageio.v2 as iio
import numpy as np

SRC_ROOT = "/data1/cympyc1785/data/DynPose-100K/eval_data/recon_and_seg"


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def read_all(v):
    frames = [f[..., :3] for f in iio.get_reader(v["path"])]
    return frames[: v["frames"]] if v.get("frames") else frames


def map_index(f, n_ref, n_v):
    return int(round(f * (n_v - 1) / max(1, n_ref - 1))) if n_v != n_ref else f


def label_img(im, text, h=28):
    bar = np.zeros((h, im.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (6, h - 8), 0, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    return np.vstack([bar, im])


def preview(manifest, out, tile=(384, 216), cols=4):
    m = json.load(open(manifest)); vids = [read_all(v) for v in m["videos"]]; n = m.get("ref_frames", 49)
    os.makedirs(out, exist_ok=True); frames = []
    for f in range(n):
        tiles = []
        for v, fr in zip(m["videos"], vids):
            x = cv2.resize(fr[map_index(f, n, len(fr))], tile)
            cv2.putText(x, v["label"], (5, 18), 0, 0.5, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(x, f"frame {f:02d}", (5, tile[1] - 8), 0, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(x)
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        frames.append(np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    p = os.path.join(out, f"{safe(m['name'])}_preview.mp4"); iio.mimwrite(p, frames, fps=m.get("fps", 12), macro_block_size=1); print(p)


def extract(manifest, frames, out, sheet_h=270):
    m = json.load(open(manifest)); vids = [read_all(v) for v in m["videos"]]; n = m.get("ref_frames", 49)
    base = os.path.join(out, safe(m["name"])); os.makedirs(base, exist_ok=True)
    idx = json.load(open(f"{base}/index.json")) if os.path.isfile(f"{base}/index.json") else {"name": m["name"], "frames": {}}
    for f in frames:
        assert 0 <= f < n, f"frame {f} 은 0..{n - 1} 밖"
        d = os.path.join(base, f"f{f:03d}"); os.makedirs(d, exist_ok=True); row = []; used = {}
        for v, fr in zip(m["videos"], vids):
            i = map_index(f, n, len(fr)); im = fr[i]
            iio.imwrite(os.path.join(d, f"{safe(v['label'])}.png"), im)
            used[v["label"]] = {"path": v["path"], "frame": i, "n_frames": len(fr)}
            row.append(label_img(cv2.resize(im, (int(im.shape[1] * sheet_h / im.shape[0]), sheet_h)), v["label"]))
        iio.imwrite(os.path.join(base, f"f{f:03d}_sheet.png"), np.hstack(row))
        idx["frames"][str(f)] = used
        print(f"frame {f:02d} → {d} ({len(used)} 장)")
    json.dump(idx, open(f"{base}/index.json", "w"), indent=1, ensure_ascii=False)


def vista(root, scene, out, arms=None):
    """<root>/<scene>/<prefix>_<preset>_<arm>/video.mp4 → preset 별 manifest (+ 원본 소스 앞 49 프레임)."""
    arms = arms or [("ours_s42", "Ours (R588 D)"), ("gendop", "GenDoP"), ("et", "E.T."), ("worlddirector", "WorldDirector"),
                    ("gendop_ours", "GenDoP (CineSync)"), ("et_cs_anc", "E.T. (CineSync)"), ("worlddirector_cs", "WorldDirector (CineSync)")]
    tags = sorted(os.listdir(os.path.join(root, scene))); os.makedirs(out, exist_ok=True); made = []
    presets = sorted({t[: -len(a) - 1] for t in tags for a, _ in arms if t.endswith("_" + a)})
    for p in presets:
        vids = [{"label": "source", "path": f"{SRC_ROOT}/{scene}/video.mp4", "frames": 49}]
        vids += [{"label": l, "path": os.path.join(root, scene, f"{p}_{a}", "video.mp4")} for a, l in arms if os.path.isfile(os.path.join(root, scene, f"{p}_{a}", "video.mp4"))]
        mp = os.path.join(out, f"{p}.json"); json.dump({"name": p, "ref_frames": 49, "fps": 12, "videos": vids}, open(mp, "w"), indent=1); made.append(mp)
        print(mp, len(vids), "영상")
    return made


PAGE = """<!doctype html><meta charset=utf-8><title>frame picker</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}#g{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
#g div{position:relative}#g img{width:100%;display:block}#g span{position:absolute;left:6px;top:4px;color:#ff0;text-shadow:0 0 3px #000;font-size:14px}
input[type=range]{width:60%}button{font-size:15px;padding:4px 14px}#log{white-space:pre;font-size:13px;color:#9f9}</style>
<select id=m></select> frame <b id=fv>0</b> <input id=f type=range min=0 max=48 value=0> <button id=sv>이 프레임 저장</button>
<div style="margin:6px 0;color:#aaa">← / → : 한 프레임 · Shift+← / → : 5 프레임 · Enter : 저장</div><div id=g></div><div id=log></div>
<script>
let M={};const $=i=>document.getElementById(i);
async function load(){M=await (await fetch('manifests')).json();$('m').innerHTML=Object.keys(M).map(k=>`<option>${k}</option>`).join('');draw();}
function draw(){const m=$('m').value,f=+$('f').value;$('fv').textContent=f;$('f').max=M[m].ref-1;
 $('g').innerHTML=M[m].labels.map((l,i)=>`<div><img src="img?m=${encodeURIComponent(m)}&i=${i}&f=${f}"><span>${l}</span></div>`).join('');}
async function save(){const r=await (await fetch('save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({m:$('m').value,f:+$('f').value})})).json();$('log').textContent=r.msg+'\\n'+$('log').textContent;}
$('f').oninput=draw;$('m').onchange=draw;$('sv').onclick=save;
document.onkeydown=e=>{const f=$('f');if(e.key=='ArrowRight'){f.value=+f.value+(e.shiftKey?5:1);draw()}if(e.key=='ArrowLeft'){f.value=+f.value-(e.shiftKey?5:1);draw()}if(e.key=='Enter')save()};
load();</script>"""


def serve(manifest_dir, out, port):
    """manifest 폴더의 *.json 을 브라우저에서 고르고, 슬라이더로 프레임을 보며 저장 (extract 와 같은 결과물)."""
    import glob
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    import uvicorn
    ms = {os.path.splitext(os.path.basename(p))[0]: p for p in sorted(glob.glob(os.path.join(manifest_dir, "*.json")))}
    cache = {}

    def frames(name):
        if name not in cache:
            m = json.load(open(ms[name]))
            cache[name] = (m, [[cv2.resize(x, (640, int(640 * x.shape[0] / x.shape[1]))) for x in read_all(v)] for v in m["videos"]])
        return cache[name]

    app = FastAPI()
    app.get("/", response_class=HTMLResponse)(lambda: PAGE)

    @app.get("/manifests")
    def manifests():
        out_ = {}
        for k, p in ms.items():
            m = json.load(open(p)); out_[k] = {"ref": m.get("ref_frames", 49), "labels": [v["label"] for v in m["videos"]]}
        return out_

    @app.get("/img")
    def img(m: str, i: int, f: int):
        man, vids = frames(m); fr = vids[i]; im = fr[map_index(f, man.get("ref_frames", 49), len(fr))]
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return Response(buf.tobytes(), media_type="image/jpeg")

    @app.post("/save")
    def save(body: dict):
        extract(ms[body["m"]], [int(body["f"])], out)
        return JSONResponse({"msg": f"저장: {out}/{safe(body['m'])}/f{int(body['f']):03d}/ (+ f{int(body['f']):03d}_sheet.png)"})

    print(f"http://0.0.0.0:{port}  manifests {list(ms)}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__); ap.add_argument("cmd", choices=["vista", "preview", "extract", "serve"])
    ap.add_argument("--manifest"); ap.add_argument("--frames", nargs="*", type=int, default=[]); ap.add_argument("--out", required=True)
    ap.add_argument("--root"); ap.add_argument("--scene"); ap.add_argument("--manifest_dir"); ap.add_argument("--port", type=int, default=8087)
    a = ap.parse_args()
    if a.cmd == "vista":
        for mp in vista(a.root, a.scene, a.out):
            preview(mp, a.out)
    elif a.cmd == "preview":
        preview(a.manifest, a.out)
    elif a.cmd == "serve":
        serve(a.manifest_dir, a.out, a.port)
    else:
        extract(a.manifest, a.frames, a.out)
