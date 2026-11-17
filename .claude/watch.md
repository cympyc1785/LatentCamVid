# watch.md — 지금 돌고 있는 것

**싱글톤이다.** 현재 상태만 남긴다 — 끝난 것은 지운다. 행이 사라지는 게 곧 "모니터를 껐다"는
뜻이어야 한다.

`tasks.md` 와 다른 축이다: tasks 는 **무엇을 할 것인가**(작업 dNNN 단위), 여기는 **지금 무엇이
돌고 있나**(프로세스 단위).

## 왜 파일인가

main session 은 컨텍스트가 압축되거나 세션이 끝나면 **자기가 무엇을 감시 중이었는지 잊는다.**
그 결과 2026-09-23 실측에서 감시자가 **221개** 살아 있었고, 그중 LIVE 는 **0개**였다 —
최대 36.5일 된 것까지 있었고 d84·d110·d151·d161·d185 처럼 수십 세대 전 작업을 보고 있었다.
감시 대상 로그 중 **106건이 `/tmp`** 였는데, 시스템이 그걸 비우면 모니터는 조용히 무력화되면서
본인은 계속 살아 있다.

한 번 더: 그때 프로세스를 `pgrep` 패턴 하나로 세니 69개, `ps` 전수로 세니 137개, 폴링 루프까지
합치니 154개였다. **패턴으로 세면 틀린다 — 걸 때 pid 를 적어 두는 것이 유일하게 맞는 방법이다.**

## 규칙

- 모니터를 **걸 때** 행을 추가하고, **끝나면 지운다.**
- `pid` 는 래퍼(`SCREEN`, `bash -lc`)가 아니라 **실제 python/셸 프로세스**를 적는다
  (`pgrep -af` 로 확인).
- 로그는 **`<repo>/tmp/` 아래**에 둔다. `/tmp` 는 시스템이 비운다.
- `정상이란` 은 **판정 가능한 문장**으로 쓴다. "잘 돌아감" 은 판정이 안 된다.
- 세 가지를 모두 적는다 — **살아있나 / 나아가나 / 끝났나.** `Traceback|OOM` 만 걸면
  **죽는 것만** 잡고 **멈춘 것은 못 잡는다.**

## 지금 돌고 있는 것 (11-18 00:5x 정리 — 이전 행 2,700 줄은 `.claude/_archive/watch_until_20261118.md`)

### 학습 (GPU 0~3)
| screen | pid | GPU | run (results/…) | 로그 | 끝나면 |
|---|---|---|---|---|---|
| train6 | 1761604 | 0 | R1036 rule `20261118_002242_dsv6only_abl_rule_…` | tmp/datascale/train_abl_txtrule.log | `queue_eval.py txtrule` — 평가 문장 rule **과 VLM 둘 다** (사용자 11-18) |
| train2 | 1171299 | 0 | R1035 traj `20261117_233936_…_track3d_nobox_…` | tmp/datascale/train_abl_traj.log | `queue_eval.py traj` |
| train4 | 1550016 | 3 | R1035 pts `20261117_235305_…_pts64_…` | tmp/datascale/train_abl_pts.log | `queue_eval.py pts` |
| train3 | 553993 | 3 | R1035 novae `20261117_020414_…_novae_…` (last.pth 11-18 00:17) | tmp/datascale/train_abl_novae.log | 대기 셸 (bg bmx48h2ql) 이 `queue_eval.py novae` → txttag func smoke GPU 3 → `run.py train txttag --gpu 3` (screen train3) |
| train1 | 526104·526105 | 1·2 | R1032 GenDoP 영상 + CLIP 공동학습 (accelerate DDP) | tmp/r1032/ | ETA 11-19 09~10 시 → 평가 · 그 자리에 R1037 SigLIP2 |

- 살아있나: pid + `nvidia-smi --query-compute-apps`. 나아가나: `ckpts/last.pth` mtime (main 계열 epoch ~26 분). 끝났나: 프로세스 종료 + last.pth (50 ep).
- 이상신호: Traceback / OOM / last.pth 1 시간 이상 정지.

### 평가·채점 (gpuq, GPU 4·5)
| job | 무엇 | 끝 |
|---|---|---|
| `r1035_{dit,depth,pc4d}_{infer,score,inview}` | ablation 3 개 v6 test 평가 (screen q_r1035_*) | `tmp/gpuq/done/r1035_*` → 결과 `tmp/r1035/score_abl_<key>/` |
| `r1031rcx2_*` · `ms5rcx2_*` · `mspost_rcx2_*` → `mspost_rc2100` | ReCam x2100 multi-seed 체인 | 감시 bg b1ct6k3eq (`done/mspost_rc2100` 또는 실패 rc) → 표 `results/20261114_multiseed/rcx2_*` |

### 밤샘 자동화 (11-18 02시 기동)
| 무엇 | bg | 로그 | 끝 |
|---|---|---|---|
| novae 끝 → `queue_eval.py novae` → txttag smoke (GPU 3) → `train txttag --gpu 3` (screen train3) | bmx48h2ql | (task 출력) | tag 학습 기동 |
| SigLIP2 캐시 gpuq `r1037_siglip2_smoke` → `_s0..s3` (GPU 4·5, prio 9) → `/dev/shm/siglip2_v6full` 복사 → func smoke (여유 ≥40 GB GPU) → R1032 (pid 526104·526105) 끝 → `train siglip --gpu 1` (screen train7) | bpx2u10hy | tmp/r1037/chain.out | `R1037 CHAIN DONE` |
| ablation 학습 50 val 끝 ∧ 프로세스 없음 → `queue_eval.py` (traj · pts · txtrule:rule+vlm · txttag:tag+vlm · siglip) | bfkx1n6ks | tmp/r1036/autoeval.out | `AUTOEVAL ALL QUEUED` |

### 상시 감시
| 무엇 | pid | 재무장 |
|---|---|---|
| `tmp/gpuwatch/all.sh` (GPU 유휴·용량·크래시 통합, GPUWATCH_IGNORE="4 5") | 1791342 | 115 분마다 |

### 정리 후보 (승인 필요)
- `/dev/shm/molmo2_v6full_l21` 189 GB (RAM tmpfs) — V 를 쓰는 학습이 지금 없음. 다음 Molmo2 V 학습 전까지 내려도 됨.
| q_r1035_dit_score (gpuq, GPU 5) | [R1035] ablation 평가 r1035_dit_score | tmp/gpuq/logs_r1035_dit_score.out · done/r1035_dit_score | 11-18 01:21 |
| q_r1035_dit_inview (gpuq, GPU 5) | [R1035] ablation 평가 r1035_dit_inview | tmp/gpuq/logs_r1035_dit_inview.out · done/r1035_dit_inview | 11-18 01:21 |
| q_r1035_depth_inview (gpuq, GPU 4) | [R1035] ablation 평가 r1035_depth_inview | tmp/gpuq/logs_r1035_depth_inview.out · done/r1035_depth_inview | 11-18 01:46 |
