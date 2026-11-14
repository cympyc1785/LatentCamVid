"""이 코드가 답하는 질문: 같은 세그·같은 문장으로 seed 만 바꾼 K 개 궤적이 서로 얼마나 다른가 (세그 하나의 diversity 지표)?

입력은 seed 마다 첫 카메라 기준으로 정렬한 궤적 (inv(P0)·Pt) 과 CLaTr traj 임베딩. ms5/run.py (v6) · ms5/xset.py (rc·cs·tru) 가 같이 쓴다.
  apd_emb      = CLaTr 임베딩 쌍별 L2 평균                         (= 예전 div_clatr)
  apd_pos_S    = 프레임별 위치 L2 의 프레임 평균, 쌍별 평균 / S       (= 예전 div_pos_over_S)
  apd_rot_deg  = 프레임별 회전 측지 각 (deg) 의 프레임 평균, 쌍별 평균
  var_emb      = 임베딩의 seed 간 분산 (seed 평균에서의 L2² 평균)
  var_pos_S2   = 프레임별 위치의 seed 간 분산 / S², 프레임 평균
  var_rot_deg2 = 프레임별 회전의 seed 간 분산 (chordal 평균 회전에서의 측지 각², deg²), 프레임 평균
"""
import itertools

import numpy as np


def ang_deg(Ra, Rb):
    """회전 두 묶음 (...,3,3) 의 측지 각 (deg)."""
    return np.degrees(np.arccos(np.clip((np.trace(np.swapaxes(Ra, -1, -2) @ Rb, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def aligned(X):
    """c2w (T,4,4) → 첫 카메라 기준 (위치 (T,3), 회전 (T,3,3))."""
    A = np.linalg.inv(X[0])[None] @ X
    return A[:, :3, 3], A[:, :3, :3]


def seg_traj(Ps, Rs, S):
    """Ps: K 개 (T,3) · Rs: K 개 (T,3,3) · S 장면 scale → apd_pos_S · apd_rot_deg · var_pos_S2 · var_rot_deg2."""
    Ps, Rs = np.stack(Ps), np.stack(Rs); K = len(Ps); pairs = list(itertools.combinations(range(K), 2))
    U, _, Vt = np.linalg.svd(Rs.mean(0)); Rm = U @ Vt
    neg = np.linalg.det(Rm) < 0
    if neg.any():
        U[neg, :, -1] *= -1; Rm = U @ Vt
    return dict(apd_pos_S=float(np.mean([np.linalg.norm(Ps[i] - Ps[j], axis=1).mean() for i, j in pairs])) / S,
                apd_rot_deg=float(np.mean([ang_deg(Rs[i], Rs[j]).mean() for i, j in pairs])),
                var_pos_S2=float(((Ps - Ps.mean(0)) ** 2).sum(-1).mean()) / S ** 2,
                var_rot_deg2=float(np.mean([(ang_deg(Rs[i], Rm) ** 2).mean() for i in range(K)])))


def seg_emb(Es):
    """Es: K 개 임베딩 → apd_emb · var_emb."""
    Es = np.stack(Es); pairs = list(itertools.combinations(range(len(Es)), 2))
    return dict(apd_emb=float(np.mean([np.linalg.norm(Es[i] - Es[j]) for i, j in pairs])), var_emb=float(((Es - Es.mean(0)) ** 2).sum(-1).mean()))


def aggregate(emb_rows, traj_rows):
    """세그별 dict 목록 → 세그 평균 (예전 키 div_clatr · div_pos_over_S 도 같이)."""
    m = lambda rows, k: float(np.mean([r[k] for r in rows])) if rows else None
    out = dict(apd_emb=m(emb_rows, "apd_emb"), var_emb=m(emb_rows, "var_emb"), n_clatr=len(emb_rows),
               apd_pos_S=m(traj_rows, "apd_pos_S"), apd_rot_deg=m(traj_rows, "apd_rot_deg"), var_pos_S2=m(traj_rows, "var_pos_S2"),
               var_rot_deg2=m(traj_rows, "var_rot_deg2"), n_pos=len(traj_rows))
    out["div_clatr"], out["div_pos_over_S"] = out["apd_emb"], out["apd_pos_S"]
    return out
