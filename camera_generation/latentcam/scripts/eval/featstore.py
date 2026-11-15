"""이 코드가 답하는 질문: 캡션 문장 하나의 CLaTr CLIP caption feature (seq · token) 는 어디에 있나 — 세그마다 파일을 만들지 않고?

배경 (11-15, /data1 파일 수 한도 50M): CLaTr 채점이 평가 폴더마다 `seq/test/<세그>_caption.npy` · `token/...` 를 세그 수 × 2 개씩 만들어
(같은 문장이 arm · seed · 세트마다 반복돼도) 파일이 수십만 개씩 늘었다. 이 모듈은 **문장 내용으로 키를 잡은 저장소 하나** (sqlite 파일 1 개) 에
seq · token 배열을 넣고 꺼낸다 — 같은 문장은 어느 폴더에서든 한 번만 인코딩·저장된다.

  키 = sha1(clip_version + "\\0" + 문장), 값 = np.save 바이트 (dtype·shape 그대로 → 세그별 .npy 와 같은 배열).
  기본 켜짐. `CLATR_FEAT_PERSEG=1` 이면 예전처럼 세그별 파일만 쓰고 읽는다 (이 모듈은 아무것도 안 함).
  읽기 순서는 호출하는 쪽에서: 세그별 파일이 있으면 그것 (예전 결과 재현) → 없으면 이 저장소.
  여러 job 이 동시에 써도 되게 sqlite (timeout 300 s, 한 transaction 에 묶어 insert or ignore).
경로 = env CLATR_FEATSTORE (기본 <repo>/tmp/clatr_featstore/feat.sqlite, 지워도 문장에서 다시 만들 수 있음).
"""
import hashlib
import io
import os
import os.path as osp

import numpy as np

DEFAULT = "/data1/cympyc1785/LatentCamVid/tmp/clatr_featstore/feat.sqlite"
CLIP_DEFAULT = "ViT-B/32"
_db = None


def enabled():
    return os.environ.get("CLATR_FEAT_PERSEG", "") != "1"


def clip_version():
    return os.environ.get("CLATR_CLIP", CLIP_DEFAULT)


def _conn():
    global _db
    if _db is None:
        import sqlite3
        p = os.environ.get("CLATR_FEATSTORE", DEFAULT); os.makedirs(osp.dirname(p), exist_ok=True)
        _db = sqlite3.connect(p, timeout=300)
        _db.execute("create table if not exists feat (k text primary key, seq blob, tok blob)"); _db.commit()
    return _db


def key(text, clip=None):
    return hashlib.sha1(((clip or clip_version()) + "\0" + text).encode("utf-8")).hexdigest()


def _b(a):
    f = io.BytesIO(); np.save(f, np.asarray(a)); return f.getvalue()


def has(texts, clip=None):
    """문장 목록 중 저장소에 있는 것의 집합."""
    db = _conn(); out = set()
    ks = {key(t, clip): t for t in texts}; kl = list(ks)
    for i in range(0, len(kl), 500):
        q = kl[i:i + 500]
        for (k,) in db.execute(f"select k from feat where k in ({','.join('?' * len(q))})", q):
            out.add(ks[k])
    return out


def put(texts, seqs, toks, clip=None):
    """문장별 seq · token 배열을 넣는다 (이미 있으면 그대로 둔다)."""
    db = _conn()
    rows = [(key(t, clip), _b(s), _b(k)) for t, s, k in zip(texts, seqs, toks)]
    with db:
        db.executemany("insert or ignore into feat values (?, ?, ?)", rows)
    return len(rows)


def get(text, clip=None):
    """(seq, token) numpy 배열, 없으면 None."""
    r = _conn().execute("select seq, tok from feat where k = ?", (key(text, clip),)).fetchone()
    if r is None:
        return None
    return np.load(io.BytesIO(r[0])), np.load(io.BytesIO(r[1]))
