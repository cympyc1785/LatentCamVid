"""이 코드가 답하는 질문: 카메라 궤적 하나가 얼마나 떨리나 (jerk) — 생성 카메라가 source 카메라보다 덜/더 떨리나?

위치 jerk = 위치의 3 차 차분 ‖p[t+3] − 3p[t+2] + 3p[t+1] − p[t]‖ 의 프레임 평균 / S (장면 스케일, APD 와 같은 avg_scale_context_first_cam). 단위 = S / frame³.
회전 jerk = 프레임 간 각속도 ω[t] = rotvec(R[t]ᵀ R[t+1]) (deg/frame) 의 2 차 차분 ‖ω[t+2] − 2ω[t+1] + ω[t]‖ 의 프레임 평균. 단위 = deg / frame³.
둘 다 강체 변환 (좌표계 원점·OpenGL/OpenCV 축 뒤집기) 에 불변 — 첫 카메라 정렬 없이 eval JSON 그대로 쓴다.
사용: import traj_jerk as TJ; TJ.seg_jerk(c2w (T,4,4), S) → {"pos": ..., "rot": ...};  TJ.load(json) → c2w
"""
import json

import numpy as np


def load(p):
    """nerfstudio eval JSON → c2w (T,4,4)."""
    return np.array([f["transform_matrix"] for f in json.load(open(p))["frames"]], np.float64)


def _rotvec(R):
    """회전 (…,3,3) → 회전 벡터 (…,3) (rad)."""
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


def seg_jerk(c2w, S=1.0):
    X = np.asarray(c2w, np.float64)
    if len(X) < 4 or not np.isfinite(X).all():
        return None
    p = X[:, :3, 3]; j = p[3:] - 3 * p[2:-1] + 3 * p[1:-2] - p[:-3]
    R = X[:, :3, :3]; U, _, Vt = np.linalg.svd(R); R = U @ Vt   # 수치 오차로 직교가 깨진 회전 보정
    w = np.degrees(_rotvec(np.swapaxes(R[:-1], -1, -2) @ R[1:])); jw = w[2:] - 2 * w[1:-1] + w[:-2]
    return dict(pos=float(np.linalg.norm(j, axis=-1).mean() / max(float(S), 1e-9)), rot=float(np.linalg.norm(jw, axis=-1).mean()))
