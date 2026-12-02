"""이 코드가 답하는 질문: eval 폴더 d 의 세그 n 의 pred / ref / caption json (과 CLIP caption feature) 은 실제로 어느 파일인가?
— symlink 없이 (evsrc.json 매니페스트) 다른 폴더에서 찾기.

배경 (11-14, project 1002 파일 수 한도): 채점기는 "eval 폴더 하나에 test/<n>_transforms_pred.json · _transforms_ref.json ·
_caption.json" 을 요구해서, 채점마다 부분집합·조합 폴더를 symlink 수만 개로 만들었다. 이 모듈은 그 폴더를
**파일 두 개** (test_valid.txt + evsrc.json) 로 대신한다.

    evsrc.json = {"pred": SRC, "ref": SRC, "caption": SRC,     # SRC = eval 폴더 경로 | [경로, …] (앞에서부터 파일이 있는 첫 곳) | "." (이 폴더 자신)
                  "feat": <seq/·token/ 를 둘 폴더, 생략 = 이 폴더>,
                  "names": [이 폴더에 '있는' 것으로 볼 세그 이름 전부],   # 예전 glob(test/*_<kind>.json) 대신
                  "files": {name: {kind: 절대 경로}}}                  # (선택) 세그별 예외 — 예 TRUMANS ptworld ref

매니페스트가 **없으면 전부 예전 그대로** (`<d>/test/<n><suffix>`, glob). 출처 폴더가 다시 매니페스트 폴더여도 따라간다.
쓰는 쪽은 `write(...)` 하나, 끄고 켜는 스위치는 env `LCV_NOLINK=1` (`nolink()`).
"""
import glob as _glob
import json
import os
import os.path as osp

MANIFEST = "evsrc.json"
import sys as _sys
_sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "..", "..", "..", "dataset", "cinesync")); import cs_paths as _CSP   # [12-02]


def _fix(d, x):
    """[12-02] 매니페스트 안 경로: 상대면 매니페스트 폴더 기준, 옛 절대경로면 cs_paths.rebase (프로젝트 이전 뒤에도 같은 파일)."""
    if not isinstance(x, str) or x == ".":
        return x
    return _CSP.rebase(x) if osp.isabs(x) else osp.normpath(osp.join(d, x))
SUF = {"pred": "_transforms_pred.json", "ref": "_transforms_ref.json", "caption": "_caption.json"}
_cache = {}


def nolink():
    """드라이버가 symlink 대신 매니페스트를 쓸지. [11-14 사용자 "평가할 때 symlink가 계속 늘어나서 문제"] 기본 = 매니페스트 (파일 수 안 늘림).
    예전 symlink 방식은 env LCV_NOLINK=0 으로 명시할 때만."""
    return os.environ.get("LCV_NOLINK", "1") not in ("", "0")


_PENDING = {}
_KIND = {"_transforms_pred.json": "pred", "_transforms_ref.json": "ref", "_caption.json": "caption", "pred": "pred", "ref": "ref", "caption": "caption"}


def put(d, name, kind, src):
    """[11-14] symlink 하나 대신 기록만 (같은 프로세스 안에서 flush(d) 가 매니페스트로 쓴다). kind = pred|ref|caption 또는 접미사."""
    _PENDING.setdefault(osp.abspath(str(d)), {}).setdefault(_KIND[kind], {})[name] = osp.realpath(src)


def flush(d, names_, valid="same"):
    """put 으로 모은 경로 + 이 폴더에 이미 있는 실파일·옛 symlink (realpath) 로 매니페스트를 쓴다. valid="same" 이면 test_valid = names_."""
    d = osp.abspath(str(d)); rec = _PENDING.pop(d, {}); srcmap = {k: {} for k in ("pred", "ref", "caption")}
    for n in names_:
        for kind in srcmap:
            p = rec.get(kind, {}).get(n)
            if p is None:
                own = osp.join(d, "test", n + SUF[kind])
                if osp.lexists(own):
                    p = osp.realpath(own)
            if p is not None:
                srcmap[kind][n] = p
    return write_paths(d, names_, srcmap, valid=list(names_) if valid == "same" else valid)


def load(d):
    d = osp.abspath(str(d))
    if d not in _cache:
        p = osp.join(d, MANIFEST)
        _cache[d] = json.load(open(p)) if osp.isfile(p) else None
    return _cache[d]


def is_view(d):
    return load(d) is not None


def _srcs(d, m, kind):
    s = m.get(kind)
    if s is None:
        return [d]
    return [d if x == "." else _fix(d, x) for x in ([s] if isinstance(s, str) else s)]


def path(d, name, kind):
    """세그 name 의 kind (pred | ref | caption) 파일 경로. 매니페스트 없으면 <d>/test/<name><suffix> (예전 그대로)."""
    d = osp.abspath(str(d)); m = load(d); own = osp.join(d, "test", name + SUF[kind])
    if m is None:
        return own
    f = m.get("files", {}).get(name, {}).get(kind)
    if f:
        return _fix(d, f)
    cands = _srcs(d, m, kind); first = None
    for c in cands:
        p = own if osp.abspath(c) == d else path(c, name, kind)
        if first is None:
            first = p
        if len(cands) == 1 or osp.isfile(p):
            return p
    return first


def relpath(d, rel):
    """`test/<name><suffix>` 꼴 상대 경로 → 실제 경로 (CLaTr dataset 용). suffix 를 모르면 <d>/<rel>."""
    rel = str(rel)
    if load(d) is not None and rel.startswith("test/"):
        b = rel[len("test/"):]
        for k, s in SUF.items():
            if b.endswith(s):
                return path(d, b[:-len(s)], k)
    return osp.join(str(d), rel)


def feat_dir(d):
    """CLIP caption feature (seq/ · token/) 를 읽고 쓸 폴더. 기본 = d (예전 그대로)."""
    m = load(d)
    return _fix(osp.abspath(str(d)), m.get("feat") or str(d)) if m else str(d)


def all_names(d):
    """이 폴더에 있는 세그 이름 전부 (예전 = test/ 안 파일 이름에서 세 suffix 를 뗀 것)."""
    m = load(d)
    if m is not None:
        return list(m["names"])
    out = set()
    for f in os.listdir(osp.join(str(d), "test")) if osp.isdir(osp.join(str(d), "test")) else []:
        for s in SUF.values():
            if f.endswith(s):
                out.add(f[:-len(s)])
    return sorted(out)


def names(d, kind, prefix=""):
    """glob(<d>/test/<prefix>*<suffix>) 의 세그 이름 (매니페스트면 names 중 그 파일이 실제로 있는 것, 정렬)."""
    m = load(d)
    if m is None:
        return sorted(osp.basename(p)[:-len(SUF[kind])] for p in _glob.glob(osp.join(str(d), "test", f"{prefix}*{SUF[kind]}")))
    return sorted(n for n in m["names"] if n.startswith(prefix) and osp.isfile(path(d, n, kind)))


def write(d, names_, pred, ref=None, caption=None, feat=None, valid=None, files=None):
    """매니페스트 폴더 만들기 (symlink 대신). names_ = 있는 것으로 볼 세그, valid = test_valid.txt (None = 안 씀), files = 세그별 예외 경로."""
    os.makedirs(d, exist_ok=True)
    m = {"pred": pred, "ref": ref if ref is not None else pred, "caption": caption if caption is not None else pred, "names": sorted(set(names_))}
    if feat:
        m["feat"] = feat
    if files:
        m["files"] = files
    tmp = osp.join(d, f"{MANIFEST}.{os.getpid()}.tmp"); json.dump(m, open(tmp, "w")); os.replace(tmp, osp.join(d, MANIFEST))   # [11-15] pid 별 tmp (같은 폴더 동시 기록 경쟁 → FileNotFoundError, ms5cs vlmfit s42)
    _cache.pop(osp.abspath(d), None)
    if valid is not None:
        open(osp.join(d, "test_valid.txt"), "w").write("\n".join(valid) + ("\n" if valid else ""))
    return d


def write_paths(d, names_, srcmap, pred=".", valid=None):
    """세그별 실제 경로 {kind: {name: path}} 로 매니페스트 쓰기 — kind 마다 가장 많은 eval 폴더 (path = <dir>/test/<n><suffix>) 를
    기본값으로, 나머지는 files 예외로 (예전 `os.symlink(realpath(path), <d>/test/<n><suffix>)` 와 같은 대상). 경로가 없는 세그는 빼면 된다."""
    from collections import Counter
    out, files = {}, {}
    for kind, mp in srcmap.items():
        def evdir(n, p):
            return osp.dirname(osp.dirname(p)) if osp.basename(p) == n + SUF[kind] and osp.basename(osp.dirname(p)) == "test" else None
        c = Counter(x for x in (evdir(n, p) for n, p in mp.items()) if x)
        base = c.most_common(1)[0][0] if c else None
        out[kind] = base or "."
        for n, p in mp.items():
            if evdir(n, p) != base:
                files.setdefault(n, {})[kind] = p
    return write(d, names_, pred=out.get("pred", pred), ref=out.get("ref", "."), caption=out.get("caption", "."), valid=valid, files=files)


def convert_symlink_view(d, dry=False):
    """[11-15] 예전 symlink view 폴더 d (test/<n><suffix> 가 symlink) → 같은 대상을 가리키는 매니페스트로 바꾸고 symlink 를 지운다.
    검증: 바꾼 뒤 path(d, n, kind) 의 realpath 가 예전 symlink 대상과 모두 같아야 지운다. 깨진 symlink 가 하나라도 있으면 손대지 않는다.
    반환 dict(dir, names, links, status)."""
    d = osp.abspath(str(d)); t = osp.join(d, "test")
    if load(d) is not None or not osp.isdir(t):
        return dict(dir=d, status="skip(manifest or no test)")
    vf = osp.join(d, "test_valid.txt")
    names_ = open(vf).read().split() if osp.isfile(vf) else sorted(osp.basename(p)[:-len(SUF["pred"])] for p in _glob.glob(osp.join(t, "*" + SUF["pred"])))
    srcmap, links, broken = {k: {} for k in SUF}, [], 0
    for n in names_:
        for k, sfx in SUF.items():
            p = osp.join(t, n + sfx)
            if osp.islink(p):
                links.append(p); rp = osp.realpath(p)
                if not osp.exists(rp):
                    broken += 1
                srcmap[k][n] = rp
            elif osp.isfile(p):
                srcmap[k][n] = p
    if broken or not links:
        return dict(dir=d, names=len(names_), links=len(links), status=f"skip(broken {broken})" if broken else "skip(no links)")
    if dry:
        return dict(dir=d, names=len(names_), links=len(links), status="dry")
    before = {(n, k): p for k, mp in srcmap.items() for n, p in mp.items()}
    others = [osp.join(t, x) for x in os.listdir(t) if not osp.islink(osp.join(t, x))]   # 실파일 (seq/token 등) 은 그대로
    write_paths(d, names_, srcmap, valid=names_ if osp.isfile(vf) else None)
    for l in links:
        os.remove(l)   # 먼저 지우고 path() 가 매니페스트로 같은 곳을 가리키는지 확인 (아니면 되돌림)
    bad = [(n, k) for (n, k), p in before.items() if osp.realpath(path(d, n, k)) != osp.realpath(p)]
    if bad:
        for (n, k), p in before.items():
            q = osp.join(t, n + SUF[k])
            if not osp.lexists(q):
                os.symlink(p, q)
        os.remove(osp.join(d, MANIFEST))
        return dict(dir=d, names=len(names_), links=len(links), status=f"REVERTED mismatch {len(bad)}")
    return dict(dir=d, names=len(names_), links=len(links), status="ok", kept_files=len(others))



def drop_shadow_links(d, dry=False):
    """[11-15] 매니페스트가 이미 있는데 test/ 에 예전 symlink 가 남은 폴더 — 각 symlink 대상이 path() 가 가리키는 파일과 같을 때만 지운다."""
    d = osp.abspath(str(d)); t = osp.join(d, "test")
    if load(d) is None or not osp.isdir(t):
        return dict(dir=d, status="skip(no manifest)")
    links = [osp.join(t, x) for x in os.listdir(t) if osp.islink(osp.join(t, x))]
    bad = 0
    for l in links:
        b = osp.basename(l); k = next((k for k, s in SUF.items() if b.endswith(s)), None)
        if k is None or osp.realpath(path(d, b[:-len(SUF[k])], k)) == osp.realpath(l):
            continue
        bad += 1
    if bad:
        return dict(dir=d, links=len(links), status=f"skip(mismatch {bad})")
    if not dry:
        for l in links:
            os.remove(l)
    return dict(dir=d, links=len(links), status="dry" if dry else "ok")
