"""이 코드가 답하는 질문: "11-26 CineSync 로 옮긴 뒤 v6·TRUMANS·ReCam(rcx2)·CineScene(csx2)·CamxTime(cxk) 의 corpus·graph·eval_data·gt·baseline·blend 는 어디 있나?"

2026-11-26 `migrate_move.py` 로 필요 파일만 mv (원래 자리에 symlink 없음). 옛 경로 → 새 경로 대응은 여기 한 곳에서만 정한다.

| 옛 | 새 |
|---|---|
| DynPose-LBM/latentcam_dynpose_v6_full (dynpose/<v>/da3·images_4, meta_dynpose.csv, seg_list_*, umt5_cache) | CS/corpus (v6 10,106 + tru 1,223 = meta 11,329) |
| dataset/out_dynpose_v5nd/<v> (v6 test 1,024 만) | CS/v6/graph/<v>  — cloud.npz 는 안 옮김 (옛 자리, `cloud_npz`) |
| DynPose-100K-nd (/eval_data/...) | CS/v6 (/eval_data/...) |
| dataset/out_trumans/<v> | CS/trumans/graph/<v> |
| TRUMANS-Lite (/eval_data/...) | CS/trumans (/eval_data/...) |
| trumans/Data_release/Recordings_blend | CS/trumans/blend (副本 사본 폴더는 안 옮김) |
| <B>/corpus · <B>/graph · <B>/eval (/eval_data) · <B>/gt | CS/<ds>/corpus · graph · <ds> (/eval_data) · gt |

LCV_LEGACY_PATHS=1 이면 `remap_cfg` 가 아무것도 안 바꾼다 (옛 경로 그대로).
"""
import os
import os.path as osp

CS = "/data1/cympyc1785/data/CineSync"
CORPUS = f"{CS}/corpus"
WEIGHTS = f"{CS}/_weights"

_REPO = "/data1/cympyc1785/LatentCamVid"
_DS = f"{_REPO}/camera_generation/dataset"
OLD_V6_FULL = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"
OLD_V6_GRAPH = f"{_DS}/out_dynpose_v5nd"      # v6 cloud.npz 는 여기 남아 있다 (1.2 TB, 사용자 제외)

V6 = dict(corpus=CORPUS, graph=f"{CS}/v6/graph", eval=f"{CS}/v6", cloud=OLD_V6_GRAPH, baseline=f"{CS}/v6/baseline")
TRU = dict(corpus=CORPUS, graph=f"{CS}/trumans/graph", eval=f"{CS}/trumans", blend=f"{CS}/trumans/blend", baseline=f"{CS}/trumans/baseline")
# eval = eval_data 의 부모 (코드가 <eval>/eval_data/recon_and_seg/<v> 로 붙인다)
SETS = {k: dict(corpus=f"{CS}/{d}/corpus", graph=f"{CS}/{d}/graph", eval=f"{CS}/{d}", gt=f"{CS}/{d}/gt",
                tag_td=f"{CS}/{d}/baseline/text_tag", clip=f"{CS}/{d}/baseline/gendop_clip8x8")
        for k, d in (("rcx2", "recam"), ("csx2", "cinescene"), ("cxk", "camxtime"))}


def cloud_npz(cloud_root, scene):
    """<cloud_root>/<scene>/cloud.npz, 없으면 v6 옛 자리 (cloud.npz 는 CineSync 로 안 옮겼다)."""
    p = osp.join(cloud_root, scene, "cloud.npz")
    if osp.isfile(p):
        return p
    q = osp.join(OLD_V6_GRAPH, scene, "cloud.npz")
    return q if osp.isfile(q) else p


# 학습·추론 config 키 → 옛 prefix 를 CORPUS 로 (저장된 run config.yaml 도 그대로 돌게)
_CFG_KEYS = ("dl3dv_root", "train_seg_list", "test_seg_list", "text_emb_cache_path")


def remap_path(p):
    """옛 v6_full corpus 경로 하나를 CineSync 로. 해당 없으면 그대로."""
    if not isinstance(p, str) or os.environ.get("LCV_LEGACY_PATHS") == "1":
        return p
    if p.rstrip("/") == OLD_V6_FULL:
        return CORPUS
    if p.startswith(OLD_V6_FULL + "/"):
        q = CORPUS + p[len(OLD_V6_FULL):]
        if not osp.exists(p) and osp.exists(q):      # molmo2_cache 등 안 옮긴 것은 옛 자리 그대로
            return q
    return p


def remap_cfg(d):
    """config dict 의 corpus 경로 키를 제자리에서 바꾼다. 바뀐 키를 출력."""
    ch = {}
    for k in _CFG_KEYS:
        if k in d:
            n = remap_path(d[k])
            if n != d[k]:
                ch[k] = n; d[k] = n
    if ch:
        print(f"[cs_paths] remap {ch}")
    return d
