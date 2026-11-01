"""TRUMANS `.blend` 에서 지정 프레임마다 renderable 오브젝트의 world 변환을 뽑는다 (headless).

이 코드가 답하는 질문: "TRUMANS 클립에서 사람 말고 **실제로 움직인 물체**(들고 옮긴 병·휴대폰, 열린 문)는 어느 것인가".
TRUMANS 는 물체 mesh 를 `<obj>_root_<obj>` EMPTY 에 매달아 애니메이션하므로 `obj.location` 이 아니라
`matrix_world` 를 읽어야 한다 (`trumans_blend_layout_worker.py` 와 같은 이유).
오브젝트 이름은 `viz/trumans_gt_render.py` 의 pass_index 부여 (renderable 을 이름순) 와 같은 키로 맞춘다 —
여기서는 이름으로만 내보내고, pass_index 대응은 호출 쪽이 렌더의 `objects.json` 으로 한다.

    $BL <scene>.blend --background --python fit/ingest/trumans_object_motion_worker.py -- \
        --frames 0,3,6 --out <work>/object_motion.json
"""
import json
import sys
from argparse import ArgumentParser

import bpy

RENDERABLE = {"MESH", "CURVE", "SURFACE", "META", "FONT"}


def main():
    ap = ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    frames = [int(f) for f in a.frames.split(",")]
    objs = [o for o in bpy.data.objects if o.type in RENDERABLE]
    out = {o.name: {"loc": [], "quat": []} for o in objs}
    scene = bpy.context.scene
    for f in frames:
        scene.frame_set(f)
        for o in objs:
            m = o.matrix_world
            loc, rot, _ = m.decompose()
            out[o.name]["loc"].append([float(v) for v in loc])
            out[o.name]["quat"].append([float(v) for v in rot])
    json.dump({"frames": frames, "objects": out}, open(a.out, "w"))


main()
