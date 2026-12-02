"""이 코드가 답하는 질문: 평가 드라이버가 세그 목록을 CineSync 표준 저장소 (splits) 에서 읽으면 어떤 파일을 쓰나?

[11-14 사용자 "표준 데이터셋으로 다 옮기고"] run 쪽 (SPECS §1.4) 의 첫 단계: 세그 목록을 CineSync splits/<name>.txt 에서 읽는다.
드라이버들은 예전처럼 `dynpose/<video>/<key>` 줄 목록 파일을 받으므로, split 을 그 형식으로 바꾼 파일 하나를
<repo>/tmp/cinesync/seglists/<name>.txt 에 원자적으로 쓰고 경로를 돌려준다 (split 이 더 새로우면 다시 씀).
env LCV_DATA_SRC = cinesync (기본) | legacy (예전 코퍼스 목록 그대로).
v6_test · recam_test · cinescene_test 는 예전 코퍼스 목록과 줄 순서까지 같다 (11-14 diff 확인).
"""
import os

import sys as _s_, os.path as _o_; _s_.path.insert(0, _o_.dirname(_o_.abspath(__file__))); import cs_paths as CSP   # [12-02]
ROOT = CSP.V1; OUT = f"{CSP.REPO}/tmp/cinesync/seglists"   # [12-02] splits 는 CineSync/_v1/splits


def use():
    return os.environ.get("LCV_DATA_SRC", "cinesync") != "legacy"


def split_lines(name):
    return [l.strip() for l in open(f"{ROOT}/splits/{name}.txt") if l.strip()]


def seg_file(name, prefix="dynpose"):
    """CineSync split → `<prefix>/<video>/<key>` 목록 파일 경로."""
    src = f"{ROOT}/splits/{name}.txt"; dst = f"{OUT}/{name}.txt"
    if not os.path.isfile(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
        os.makedirs(OUT, exist_ok=True)
        rows = [prefix + "/" + "/".join(l.split("/")[1:]) for l in split_lines(name)]
        t = f"{dst}.tmp.{os.getpid()}"; open(t, "w").write("\n".join(rows) + "\n"); os.replace(t, dst)
    return dst
