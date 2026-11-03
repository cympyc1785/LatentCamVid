"""이 코드가 답하는 질문: 이 preset 은 object-centric 인가 free-moving 인가, look_at 인가?
사용자 11-03 "진짜 subject 위치가 영향을 주는지를 기준으로 object-centric, free-moving 으로 나누자" · "B 도 free-moving".
근거 = tmp/agent/reader-preset-subject-dependence.md (v5f 뱅크 코드 + 같은 preset·다른 앵커 궤적 실측):
  free-moving  : 위치·방향·회전이 앵커와 무관 — static_hold · pan · tilt · truck · free_pedestal (A) 와
                 크기만 앵커 면적 사다리로 정하는 비-track dolly · pedestal · 조합 (B).
  object-centric: 앵커가 방향·회전·위치를 바꾼다 — orbit · crane · static_look_at (회전 look_at, C1),
                 dolly_in_look_at · push_in_arc · pull_out_arc (카메라→앵커 극좌표, C2), track_* (앵커 이동 추종, D).
  look_at      : 매 프레임 앵커 재조준 (C1 · C2 · track 의 look_at 계열). 비-look_at object-centric = track_* 중 hold·truck·dolly·pedestal 조합.
조건 규칙 (memory free-vs-object-centric-conditions): object-centric 만 track·box · Molmo2 "Track {X}.", free-moving 은 없음 / 빈 텍스트."""
import re

_OC = re.compile(r"^(track_|orbit_|crane_|push_in_arc_|pull_out_arc_)|look_at")
_LOOK_AT = re.compile(r"look_at|^(track_)?(orbit_|crane_|push_in_arc_|pull_out_arc_)")


def is_object_centric(preset: str) -> bool:
    return bool(_OC.search(preset))


def is_look_at(preset: str) -> bool:
    """매 프레임 앵커 재조준. track_hold · track_truck · track_dolly(비 look_at) · track_pedestal 은 False."""
    return bool(_LOOK_AT.search(preset))


def group_of(preset: str) -> str:
    """'free' | 'oc_look_at' | 'oc_non_look_at'."""
    if not is_object_centric(preset):
        return "free"
    return "oc_look_at" if is_look_at(preset) else "oc_non_look_at"
