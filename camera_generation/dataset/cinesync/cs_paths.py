"""이 코드가 답하는 질문: "프로젝트를 다른 곳으로 옮긴 뒤에도 v6·TRUMANS·unseen(ReCam rcx2·CineScene csx2·CamxTime cxk) 데이터·가중치·conda·repo 경로를 어디서 찾나?"

루트는 하나다 (12-02 사용자 "루트 환경변수 하나 바꾸면 돌아가게"):
    BASE = $LCV_BASE  (없으면 repo 의 부모 = 지금 /data1/cympyc1785)
    REPO = 이 파일 기준 상대 (camera_generation/dataset/cinesync → ../../..)
    CS   = $CINESYNC_ROOT  (없으면 BASE/data/CineSync)
    conda python = BASE/miniconda3/envs/<env>/bin/python  ($LCV_CONDA 로 envs 폴더만 따로 줄 수 있음)
`rebase(p)` 는 코드·저장된 config·evsrc 매니페스트에 박힌 옛 절대경로 (/data1/cympyc1785/...) 를 새 BASE 로 바꾼다
(같은 자리면 아무것도 안 함). LCV_LEGACY_PATHS=1 이면 rebase·remap 전부 끈다.

2026-11-26 `migrate_move.py` 로 필요 파일만 mv. 옛 → 새:
| 옛 | 새 |
|---|---|
| DynPose-LBM/latentcam_dynpose_v6_full (dynpose/<v>/da3·images_4, meta, seg_list_*, umt5_cache, molmo2_cache [12-02]) | CS/corpus (v6 10,106 + tru 1,223) |
| dataset/out_dynpose_v5nd/<v> (v6 test) | CS/v6/graph/<v> — cloud.npz 는 안 옮김 (`cloud_npz`, 없으면 recon 에서 memory) |
| DynPose-100K-nd (/eval_data) · TRUMANS-Lite (/eval_data) | CS/v6 · CS/trumans |
| dataset/out_trumans/<v> · Recordings_blend | CS/trumans/graph · CS/trumans/blend |
| <B>/{corpus,graph,eval,gt} (rcx2·csx2·cxk) | CS/unseen/<ds>/{corpus,graph,.,gt} (unseen/ 없으면 CS/<ds>) |
| 학습한 ckpt · VAE · CLaTr · umT5 | CS/_weights (MANIFEST.tsv · _migrate/moves.log copy 행) |
"""
import os
import os.path as osp

LEGACY_BASE = "/data1/cympyc1785"
_OFF = os.environ.get("LCV_LEGACY_PATHS") == "1"
REPO = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), "..", "..", ".."))
BASE = osp.abspath(os.environ.get("LCV_BASE") or osp.dirname(REPO))
CS = osp.abspath(os.environ.get("CINESYNC_ROOT") or osp.join(BASE, "data", "CineSync"))
CONDA_ENVS = os.environ.get("LCV_CONDA") or osp.join(BASE, "miniconda3", "envs")
CORPUS = f"{CS}/corpus"
V1 = f"{CS}/_v1"   # [12-02] 옛 per-video schema (prep.py "CineSync v1": meta·segments·subjects·scene_caption) + splits·vocab·itw _build/_runs·extra 세트
WEIGHTS = f"{CS}/_weights"
# [12-02] 옮기지 않을 것 (v6 images_4 · v6 cloud.npz · tmp 정리 후보) 을 BASE 아래 같은 상대 경로로 모은 곳. 이전할 때 이 폴더만 빼면 된다.
NOMOVE = osp.abspath(os.environ.get("LCV_NOMOVE") or osp.join(BASE, "_nomove"))
DS = f"{REPO}/camera_generation/dataset"
LC = f"{REPO}/camera_generation/latentcam"


def py(env):
    """conda env 의 python 실행 파일."""
    return osp.join(CONDA_ENVS, env, "bin", "python")


def rebase(p):
    """옛 절대경로 (/data1/cympyc1785/...) → 지금 BASE / CS / REPO. 문자열 아니거나 해당 없으면 그대로."""
    if _OFF or not isinstance(p, str) or not p.startswith(LEGACY_BASE + "/"):
        return p
    for old, new in ((f"{LEGACY_BASE}/data/CineSync", CS), (f"{LEGACY_BASE}/LatentCamVid", REPO), (LEGACY_BASE, BASE)):
        if p == old or p.startswith(old + "/"):    # 가장 구체적인 규칙 하나만 (CS 가 옛 자리 그대로면 그대로)
            return _cs_layout(new + p[len(old):]) if old.endswith("/CineSync") else new + p[len(old):]
    return p


_NEW = {"corpus", "graph", "eval_data", "gt", "baseline", "select.json", "blend"}
_V1_TOP = {"splits", "vocab", "_build", "_runs", "dp100k_extra", "dv_extra", "vista_eval", "index.tsv", "SCHEMA_VERSION", ".locks"}


def _cs_layout(p):
    """[12-02] CineSync 재배치 전 경로 → 지금 자리. CS/{recam,cinescene,camxtime}/<새 항목> → CS/unseen/..,
    CS/<ds>/<per-video 옛 schema> · CS/{splits,vocab,_build,_runs,...} → CS/_v1/.. (파일 존재는 안 본다, 규칙만)."""
    r = p[len(CS) + 1:].split("/") if p.startswith(CS + "/") else None
    if not r or r[0] in ("corpus", "unseen", "_v1", "_weights", "_migrate"):
        return p
    if r[0] in _V1_TOP:
        return f"{V1}/" + "/".join(r)
    if r[0] in ("recam", "cinescene", "camxtime", "v6", "trumans") and len(r) > 1:
        if r[1] in _NEW:
            return (f"{CS}/unseen/" if r[0] in ("recam", "cinescene", "camxtime") else f"{CS}/") + "/".join(r)
        return f"{V1}/" + "/".join(r)
    return p


OLD_V6_FULL = f"{LEGACY_BASE}/data/DynPose-LBM/latentcam_dynpose_v6_full"
OLD_V6_GRAPH = f"{DS}/out_dynpose_v5nd"      # v6 cloud.npz 가 남은 자리 (옮기지 않음)


def _ds_dir(d):
    u = f"{CS}/unseen/{d}"
    return u if osp.isdir(u) else f"{CS}/{d}"


V6 = dict(corpus=CORPUS, graph=f"{CS}/v6/graph", eval=f"{CS}/v6", cloud=OLD_V6_GRAPH, baseline=f"{CS}/v6/baseline")
TRU = dict(corpus=CORPUS, graph=f"{CS}/trumans/graph", eval=f"{CS}/trumans", blend=f"{CS}/trumans/blend", baseline=f"{CS}/trumans/baseline")
# eval = eval_data 의 부모 (코드가 <eval>/eval_data/recon_and_seg/<v> 로 붙인다)
SETS = {k: dict(corpus=f"{_ds_dir(d)}/corpus", graph=f"{_ds_dir(d)}/graph", eval=_ds_dir(d), gt=f"{_ds_dir(d)}/gt",
                tag_td=f"{_ds_dir(d)}/baseline/text_tag", clip=f"{_ds_dir(d)}/baseline/gendop_clip8x8")
        for k, d in (("rcx2", "recam"), ("csx2", "cinescene"), ("cxk", "camxtime"))}


def nomove_mirror(p):
    """BASE 아래 경로 p 의 NOMOVE 쪽 자리 (BASE 밖이면 None)."""
    p = osp.abspath(p)
    return NOMOVE + p[len(BASE):] if p.startswith(BASE + "/") else None


def nomove(p):
    """p 가 없고 NOMOVE 쪽에 있으면 그 경로, 아니면 p 그대로 (이전 뒤 NOMOVE 를 안 가져왔으면 p 그대로 = 없음)."""
    if _OFF or not isinstance(p, str) or osp.exists(p):
        return p
    q = nomove_mirror(p)
    return q if q and osp.exists(q) else p


def cloud_npz(cloud_root, scene):
    """<cloud_root>/<scene>/cloud.npz, 없으면 v6 옛 자리 (cloud.npz 는 CineSync 로 안 옮겼다)."""
    p = osp.join(cloud_root, scene, "cloud.npz")
    if osp.isfile(p):
        return p
    q = nomove(osp.join(OLD_V6_GRAPH, scene, "cloud.npz"))     # [12-02] v6 cloud.npz 는 NOMOVE 로 옮김
    return q if osp.isfile(q) else p


def _weights_map():
    """원래 가중치 경로 (옛 절대경로) → CS/_weights 사본. moves.log copy 행 + _weights/MANIFEST.tsv."""
    m = {}
    for f, cols in ((f"{CS}/_migrate/moves.log", (1, 2)), (f"{WEIGHTS}/MANIFEST.tsv", (1, 0))):
        if not osp.isfile(f):
            continue
        for l in open(f):
            t = l.rstrip("\n").split("\t")
            if f.endswith("moves.log") and t[0] != "copy":
                continue
            src, dst = t[cols[0]], t[cols[1]]
            dst = dst if osp.isabs(dst) else f"{WEIGHTS}/{dst}"
            m[src] = rebase(dst)
    # t5_checkpoint_dir 는 폴더 단위 (models_t5_*.pth + google/umt5-xxl 둘 다 _weights/umt5 에 있음)
    m[f"{LEGACY_BASE}/LatentCamVid/video_generation/models/DiffSynth-Studio/Wan-AI/Wan2.2-TI2V-5B"] = f"{WEIGHTS}/umt5"
    return m


_WMAP = None


def weight(p):
    """가중치 경로 → _weights 사본이 있으면 그것, 아니면 rebase(p)."""
    global _WMAP
    if _OFF or not isinstance(p, str):
        return p
    if _WMAP is None:
        _WMAP = _weights_map()
    q = _WMAP.get(p)
    return q if q and osp.exists(q) else rebase(p)


# 학습·추론 config 키 → 옛 prefix 를 CORPUS 로 (저장된 run config.yaml 도 그대로 돌게)
_CFG_KEYS = ("dl3dv_root", "train_seg_list", "test_seg_list", "text_emb_cache_path")
_W_KEYS = ("vae_ckpt_path", "t5_checkpoint_dir", "clatr_ckpt_path")


def remap_path(p):
    """옛 v6_full corpus 경로 하나를 CineSync 로. 해당 없으면 rebase 만."""
    if _OFF or not isinstance(p, str):
        return p
    if p.rstrip("/") == OLD_V6_FULL:
        return CORPUS
    if p.startswith(OLD_V6_FULL + "/"):
        q = CORPUS + p[len(OLD_V6_FULL):]
        if osp.exists(q) and not osp.exists(rebase(p)):      # 안 옮긴 것은 옛 자리 그대로 (molmo2_cache 는 12-02 에 corpus 로 옮김)
            return q
    return rebase(p)


def remap_cfg(d):
    """config dict 를 제자리에서: corpus 키 → CineSync, 가중치 키 → _weights, 나머지 문자열 → rebase. 바뀐 키 출력."""
    if _OFF:
        return d
    ch = {}
    for k, v in list(d.items()):
        n = remap_path(v) if k in _CFG_KEYS else weight(v) if k in _W_KEYS else rebase(v)
        if n != v:
            ch[k] = n; d[k] = n
    if ch:
        print(f"[cs_paths] remap {ch}")
    return d
