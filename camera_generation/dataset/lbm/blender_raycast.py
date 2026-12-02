"""`fit/ingest/blender_raycast_server.py` 의 클라이언트 + recording 단위 서버 레지스트리 (D277, R37).

이 코드가 답하는 질문: "fitting 프로세스가 GT mesh raycast 를 물을 때, 같은 recording 의
Blender 서버가 이미 떠 있으면 그걸 쓰고 없으면 띄우는 가장 단순한 방법".

레지스트리는 `<reg_dir>/<recording>.json` (포트·pid). 파일이 있고 ping 이 되면 붙고, 아니면
Blender 를 새로 띄워 ready 파일을 기다린다. 서로 다른 클립(=서로 다른 fit 프로세스)이 같은
recording 이면 **같은 서버**를 쓴다 — `.blend` 로드와 정적 BVH 빌드가 recording 당 1회다.
동시에 두 프로세스가 띄우려 하면 `fcntl` 잠금으로 하나만 띄운다.

    from lbm.blender_raycast import RaycastClient
    rc = RaycastClient("<rec uuid>")
    rc.load_clip("tru_xxx", frames)              # 49 개 blend 프레임
    rows = rc.profile("tru_xxx", [poses_blend])  # (F,4,4) blend world OpenCV c2w 목록
"""
import fcntl
import json
import os
import socket
import subprocess
import time
from glob import glob
from os import path

import numpy as np

HERE = path.dirname(path.dirname(path.abspath(__file__)))                 # camera_generation/dataset
SERVER = path.join(HERE, "fit", "ingest", "blender_raycast_server.py")
import sys as _sys; _sys.path.insert(0, path.join(HERE, "cinesync")); import cs_paths as CSP   # [12-02] 루트 하나
BLENDER = CSP.rebase("/data1/cympyc1785/tools/blender/blender-4.5.9-linux-x64/blender")
BLEND_ROOT = CSP.TRU["blend"]   # [11-26] CineSync 이전 (옛 trumans/Data_release/Recordings_blend, 副本 사본 폴더는 옛 자리에 남음)
REG_DIR = f"{CSP.REPO}/tmp/blender_srv"


def blend_of(recording: str) -> str:
    """recording uuid(또는 앞 8자) -> .blend 경로."""
    # 폴더 이름 == blend 이름인 것만 (`bank_to_blender_poses.chunk_paths` 와 같은 규약).
    # `<uuid> - 副本/` 같은 사본 폴더가 섞여 있다 (0a761819 실측).
    #    [R446] `<uuid>_lph_ng/<uuid>.blend` 처럼 폴더에 `_` 접미사만 붙은 것은 받는다 (사본 `<uuid> - 副本` 은 여전히 제외).
    def _ok(h):
        d, st = path.basename(path.dirname(h)), path.splitext(path.basename(h))[0]
        return d == st or (d.startswith(st) and d[len(st):].startswith("_"))
    hits = [h for h in glob(path.join(BLEND_ROOT, f"{recording}*", "*.blend")) if _ok(h)]
    assert len(hits) == 1, f"{recording}: blend {len(hits)}개 {hits[:3]}"
    return hits[0]


class RaycastClient:
    def __init__(self, recording: str, reg_dir: str = REG_DIR, timeout: float = 600.0,
                 probe_distance: float = 1.5, body_margin: float = 0.15):
        self.recording = recording
        os.makedirs(reg_dir, exist_ok=True)
        self.reg = path.join(reg_dir, f"{recording[:8]}.json")
        self.lock = self.reg + ".lock"
        self.timeout, self.pd, self.margin = timeout, probe_distance, body_margin
        self.sock = None
        self.spawned = False         # 이 클라이언트가 서버를 **새로 띄웠나** (끝낼 때 자기 것만 끄려고)
        self._connect_or_spawn()

    # ── 연결 ────────────────────────────────────────────────────────────────────────────
    def _try(self):
        if not path.exists(self.reg):
            return False
        try:
            info = json.load(open(self.reg))
            s = socket.create_connection(("127.0.0.1", int(info["port"])), timeout=5)
            s.settimeout(self.timeout)
            self.sock, self.fh = s, s.makefile("rwb")
            return bool(self._call({"op": "ping"}).get("ok"))
        except (OSError, ValueError, KeyError):
            self.sock = None
            return False

    def _connect_or_spawn(self):
        if self._try():
            return
        with open(self.lock, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)           # 두 프로세스가 동시에 띄우지 않게
            if self._try():
                return
            ready = self.reg + ".tmp"
            if path.exists(ready):
                os.remove(ready)
            env = dict(os.environ)
            log = open(self.reg.replace(".json", ".log"), "w")
            subprocess.Popen([BLENDER, "-b", blend_of(self.recording), "--python", SERVER, "--",
                              "--port", "0", "--ready", ready,
                              "--probe_distance", str(self.pd), "--body_margin", str(self.margin)],
                             stdout=log, stderr=log, env=env, start_new_session=True)
            t0 = time.time()
            while not path.exists(ready):
                assert time.time() - t0 < 300, f"Blender 서버가 300 s 안에 안 떴다 (log {log.name})"
                time.sleep(0.5)
            time.sleep(0.2)
            os.replace(ready, self.reg)
            assert self._try(), "서버는 떴는데 연결이 안 된다"
            self.spawned = True

    def _call(self, req):
        self.fh.write((json.dumps(req) + "\n").encode())
        self.fh.flush()
        out = json.loads(self.fh.readline())
        if not out.get("ok"):
            raise RuntimeError(f"raycast 서버 오류: {out.get('error')}")
        return out

    # ── API ─────────────────────────────────────────────────────────────────────────────
    def load_clip(self, clip: str, frames, verts: bool = False, n_verts: int = 40000):
        """`verts=True` (R487) 면 프레임마다 사람 mesh 정점 표본도 캐시한다 (`screen` 용). 기본은 예전 요청 그대로."""
        req = {"op": "load_clip", "clip": clip, "frames": [int(f) for f in frames]}
        if verts:
            req.update(verts=True, n_verts=int(n_verts))
        return self._call(req)

    def screen(self, clip: str, poses_list, frames, K, W, H, gw=128, gh=72, n_occ=24):
        """[R487] 사람 mesh 실루엣 지표 (area · visible · center, 프레임별). poses 는 blend world OpenCV c2w."""
        poses = [np.asarray(p, dtype=np.float64).round(7).tolist() for p in poses_list]
        return self._call({"op": "screen", "clip": clip, "poses": poses, "frames": [int(f) for f in frames],
                           "K": [float(x) for x in K], "W": float(W), "H": float(H),
                           "gw": int(gw), "gh": int(gh), "n_occ": int(n_occ)})["rows"]

    def profile(self, clip: str, poses_list, per_frame: bool = False):
        poses = [np.asarray(p, dtype=np.float64).round(7).tolist() for p in poses_list]
        return self._call({"op": "profile", "clip": clip, "poses": poses,
                           "per_frame": per_frame})["rows"]

    def probe(self, argv):
        """`trumans_scene_probe.py` 를 서버 안에서 같은 인자로 돌린다 (D278). -> 서버 측 소요 초."""
        return self._call({"op": "probe", "argv": [str(x) for x in argv]})["sec"]

    def shutdown(self):
        try:
            self._call({"op": "shutdown"})
        finally:
            try:   # [R994] 같은 recording 을 여러 worker 가 끄면 registry 가 먼저 지워질 수 있다 (FileNotFoundError 로 채점 전체가 죽던 것)
                os.remove(self.reg)
            except FileNotFoundError:
                pass


# ── [R487·R795] subject 화면 지표를 GT 사람 mesh 로 (뱅크 fit 과 eval 이 같은 코드를 탄다) ──────────────────
def open_mesh_clip(out_root: str, video: str, verts: bool = True, client=None):
    """이 코드가 답하는 질문: "TRUMANS 클립 하나의 GT mesh raycast 를 물으려면 무엇을 준비하나".

    `<out_root>/<video>/mesh_grid.npz` 의 `frame_list`(49 blend 프레임) 로 클립을 올리고
    `(client, clip, anchor_c2w)` 를 돌려준다. `anchor_c2w @ poses` 가 뱅크(=점군) world 의 **OpenCV c2w**
    를 blend world OpenCV c2w 로 옮긴다 (`fit_hole_ladder` D277). recording = `video.split("_")[1]`.
    """
    grid = np.load(path.join(out_root, video, "mesh_grid.npz"), allow_pickle=True)
    if client is None:                      # 같은 recording 의 다음 클립이면 호출자가 기존 클라이언트를 넘긴다
        client = RaycastClient(video.split("_")[1])
    client.load_clip(video, np.asarray(grid["frame_list"]).tolist(), verts=verts)
    return client, video, np.asarray(grid["anchor_c2w"], dtype=np.float64)


def mesh_screen_series(ray, poses, frames, K, W, H, center_box: float, grid=(128, 72), n_occ: int = 24):
    """이 코드가 답하는 질문: "이 궤적에서 사람 GT mesh 실루엣은 프레임마다 어디에·얼마나·얼마나 안 가려져 보이나".

    `ray` = `open_mesh_clip` 반환값. `poses` = 점군 world **OpenCV** c2w (F,4,4), `frames` = 잴 프레임
    인덱스 (뱅크 fit 은 `measured_frames`, eval 은 전 49). `K` = (fx, fy, cx, cy) — `W`,`H` 픽셀 기준.
    반환 (`frames` 와 1:1): area (실루엣/격자 면적비), visible (정적 광선 가림 없는 비율, 실루엣 0 이면 0),
    center ([x,y] 0~1 또는 None), in_box (중심이 `center_box` 상자 안). 프레임 접기(mean/median)는 호출자 몫.
    """
    client, clip, anchor = ray
    row = client.screen(clip, [anchor @ np.asarray(poses)], frames, K, W, H, gw=grid[0], gh=grid[1], n_occ=n_occ)[0]
    lo, hi = (1 - center_box) / 2, 1 - (1 - center_box) / 2
    inb = [c is not None and lo <= c[0] <= hi and lo <= c[1] <= hi for c in row["center"]]
    return {"area": np.asarray(row["area"], dtype=float), "visible": np.asarray(row["visible"], dtype=float),
            "center": row["center"], "in_box": inb,
            # [R994] 정점 중 화면 안 비율 (예전 서버면 없음 → NaN). SiF mesh visible = inscreen × visible (프레임별)
            "inscreen": np.asarray(row.get("inscreen", [np.nan] * len(row["area"])), dtype=float)}
