# pipelines — 이 폴더가 답하는 질문: "실험 드라이버 (채점·multi-seed·SOTA 세트·steering·VLM 실험) 는 어디 있고 각각 무슨 물음에 답하나?"

2026-11-14 `tmp/<dir>/` 에서 승격 (사용자 "준비해두고 검증되면 대기열 갈아끼게"). 규칙:
- 코드만 옮겼다. **산출물·데이터 경로는 여전히 `tmp/<dir>/...`** (이어하기·기존 결과 위치 유지). 바뀐 것은 ① 서로 부르는 스크립트 경로 `tmp/<dir>/<f>` → `camera_generation/pipelines/<dir>/<f>` ② import 용 `sys.path` 폴더 ③ ms5 의 xset import (자기 폴더).
- 검증: 바꾼 파일에 역치환을 걸면 원본과 바이트 동일 (37 개) · py_compile · 서로 `_load` 하는 14 개 모듈 import 확인.
- gpuq 대기 job (시작 전) 115 건의 cmd 를 이 경로로 바꿨다 (백업 tmp/gpuq/queue.jsonl.bak_promote_1114). 이미 돌던 job 은 tmp 원본으로 끝까지 간다 — tmp 원본 정리는 그 job 들이 끝난 뒤.
- 폴더 이름은 원래 실험 번호 (rNNN) 를 그대로 둔다 (CHANGELOG·DECISIONS·tasks 기록과 맞추려고). 역할 이름 정리는 나중 일.


## 표준 진입점 (2026-11-14) — 자세한 규약은 SPECS.md §6

| 일 | 드라이버 |
|---|---|
| 세그 목록 (모든 세트) | `dataset/cinesync/source.py` (CineSync splits, 기본) |
| 단일 seed 표 · 세그 교체/보충 | `segswap/run.py --config configs/<set>.json` |
| multi-seed 생성·pre 채점 | `ms5/run.py --set v6|rc|cs|tru` (TRUMANS 채점 = `--stage scoreall` · `--stage invall`) |
| multi-seed steer·J3 후 표 · diversity | `mspost/run.py` |
| eval view (symlink 금지) | `latentcam/scripts/eval/evsrc.py` (`put`/`flush`, 기본 매니페스트) |

| 파일 | 답하는 질문 (docstring 첫 줄) |
|---|---|
| `camsteer/run.py` | (camsteer) 이 코드가 답하는 질문: latent 가 없는 baseline (E.T.·GenDoP 등) 궤적에 Ours latent guidance 와 같은 𝒥 (R1003 joint_acc: 충돌 esdf+dyn + λ_f·framing(oc) + λ_vacc·위치가속 + λ_ |
| `cinescene/dolly_check.py` | CineScene x600 의 dolly_in 과 dolly_in_look_at 이 섞였나? — 칸별 회전·subject 각·화면 속 사람 위치를 수치로 갈라 본다 (사용자 11-13). |
| `cinescene/run.py` | (CineScene) 이 코드가 답하는 질문: CineScene (Scene-Decoupled, UE5 · 장면당 7 대) 를 ReCam x600 (R998) 과 같은 규약의 unseen SOTA 세트로 어떻게 만드나. |
| `cxsota/run.py` | (일회성 R984) CamxTime unseen 41 카메라 (tmp/r982/captions.tsv) 에 Ours · E.T. CineSync A · GenDoP CineSync · GenDoP release (+ GT · static) 를 돌리고 채점하면? |
| `etss300/run.py` | (etss300 일회성) 이 코드가 답하는 질문: scene-scale E.T. A+OBB (et_v6only_staticA_obb12_ss_e300 last.ckpt, 300 ep) 로 SOTA 표 "E.T. CineSync A+OBB" 행을 |
| `gdscale/train_video_dss.sh` | (shell) |
| `gdv54/run.py` | (gdv54 일회성) 이 코드가 답하는 질문: GenDoP 영상판 CineSync scene-scale 재학습 (train54: 카메라 이동 ÷S_scene → max-normalize · log10 scale 토큰, depth raw, 50 ep, ep0049 = last) |
| `gj3/run.py` | (GJ3) 이 코드가 답하는 질문: guidance 기본 J3_3x_w31_v18 (normalized one-step + joint_acc reg 3 개) 을 v6 test 6,027 · TRUMANS trackh01 10,914 전량에 걸면 |
| `ms5/run.py` | (ms5) 이 코드가 답하는 질문: v6 test 6,027 에서 생성 모델 5 arm 을 seed 5 개 ({42,0,1,2,3}) 로 돌리면 지표 mean ± std 와 seed 간 diversity 는 얼마인가? |
| `ms5/xset.py` | (ms5 --set rc/cs/tru) 이 코드가 답하는 질문: ReCamMaster x600 relab · CineScene n600 · TRUMANS trackh01 6k subset 에서 SOTA 표 arm 을 seed 5 개 ({42,0,1,2,3}) 로 |
| `panscan/scan.py` | (docstring 없음) |
| `r1000/run.py` | (R1000) 이 코드가 답하는 질문: v6 test main (T+S+G, R969 와 같은 RUN·last.pth·seed 42·noise-per-entry) 의 ESDF 충돌 212 세그에서 |
| `r1002/run.py` | (R1002) 이 코드가 답하는 질문: 학습 없는 비교 행 TrackHold · LLM+fitting 을 v6 test 6,027 (Ours T+S+G 와 같은 목록·ref) 에서 SOTA 표 열로 채점하면 얼마인가? |
| `r1002/vlm_job.sh` | (shell) |
| `r1002/vlm_multiseed_job.sh` | (shell) |
| `r1010/run.py` | (R1010) 이 코드가 답하는 질문: 우리 모델 대신 '간단한 VLM 추론' (preset 고르기·크기 예측·키프레임 직접 생성·문장 검색) 으로 v6 test 카메라를 만들면 |
| `r696/run.py` | (R696) 카메라 텍스트 — 가장 단순한 세팅 pilot. 사용자 11-02 "가장 간단한 세팅으로 (preset 설명 같은 구조들은 필요) … preset 단어 못쓰는것도 제한하지 말고". |
| `r820/run.py` | (R820) 이 코드가 답하는 질문: SOTA baseline (E.T. · GenDoP · WorldDirector 4D pts) release ckpt 를 v6_full test (7,392 = v6 6,027 + TRUMANS 1,365) 에 VLM 문장 (prompts_vlmfi |
| `r844/run.py` | (R844 일회성) 이 코드가 답하는 질문: SOTA baseline (E.T. · GenDoP · WorldDirector 4D pts, R820 예측) 의 v6_full test 채점 — v6 / TRUMANS 따로. |
| `r878/run.py` | 이 코드가 답하는 질문: v6_full 학습 run 들 (+ SOTA·ablation eval 폴더) 을 v6_full test 7,392 (v6 6,027 · TRUMANS 1,365) 에서 텍스트 판 (VLM · rule) 별로 — part (v6 / tru / tru_mesh /  |
| `r893/infer.sh` | (shell) |
| `r931/tagclatr.py` | (R931) 이 코드가 답하는 질문: VLM 문장으로 만든 기존 예측 궤적을 **태그 텍스트 CLaTr** (R787 채점기, tagtext_r10m 문장과 짝) 로 매기면 몇인가 — 표에 "CLaTr_tag" 열 추가. |
| `r943/preset_baseline.py` | (R943) 이 코드가 답하는 질문: 학습 없이 'GT preset (= LLM/VLM 이 preset 을 맞게 골랐다는 가정) + train 평균 크기' 를 subject 궤적 위에 얹으면 |
| `r945/cache_clip.py` | (R945) 이 코드가 답하는 질문: GenDoP 에 RGB-D '영상' (49 프레임) 조건을 우리 Molmo2 방식 (프레임별 8×8 패치 캐시 → 학습 query 요약) 으로 주려면 CLIP 특징 캐시를 어떻게 만드나? |
| `r945/gendop_train_video.py` | (R937) 이 코드가 답하는 질문: GenDoP (ArAE) 를 공식 레시피 scratch 로 학습하면서 별도 val 세트 loss 로 ckpt 를 고르려면 어떻게 돌리나. |
| `r945/video_cond.py` | (R945) 이 코드가 답하는 질문: GenDoP (LMM) 의 RGB-D 조건을 첫 프레임 CLIP 257 토큰 대신 '49 프레임 CLIP 8×8 캐시 → 프레임별 학습 query 4 개 요약' (우리 모델이 Molmo2 를 쓰는 방식) 으로 바꾸려면? |
| `r960/run.py` | (R960) 이 코드가 답하는 질문: SOTA release (E.T. · GenDoP) 를 **tag text 로 돌린** 궤적 (R820 tagpl 입력 문장) 을 v6 test raw 로 채점하면 얼마인가 — SOTA 비교표 release 행 교체용. |
| `r969/run969.py` | (R969) R933 를 새 main (dropout 0 T+S+G, last.pth) 으로 옮긴 판 — 사용자 11-11 "guidance 이제 우리 main 인 T+S+G 기준으로 sweep". |
| `r970/run.py` | (R970) 이 코드가 답하는 질문: TRUMANS test **전체** (truall 11,331 세그) 에서 SOTA 표 (Ours T+S+G · E.T. CineSync A · A+OBB · E.T. release cam0) 는? |
| `r971/run.py` | (R971) 이 코드가 답하는 질문: CamxTime (SpaceTimePilot, 32 장면 × 카메라 120 × 120 프레임) 을 우리 unseen 셋으로 만들면, source 카메라 기준으로 정렬한 다른 카메라들의 충돌률은? |
| `r977/run.py` | (일회성 R977) soapbox track_orbit_right SOTA qualitative — Ours (T+S+G) · E.T. A · GenDoP CineSync · GenDoP release. |
| `r981/run.py` | (R981) 이 코드가 답하는 질문: v6 test 의 VLM 카메라 문장을 LLM (문장만) / VLM (문장 + 영상 8 장) 이 preset 으로 고르면 GT preset 과 얼마나 맞나? |
| `r998/run.py` | (R998) 이 코드가 답하는 질문: ReCamMaster unseen 세트 (R651 n100 300 세그) 를 preset 이 고르게 약 600 으로 늘린 코퍼스를 어떻게 만드나. |
| `r998/stats.py` | (R998, 일회성 조사) ReCamMaster MultiCamVideo 를 CamxTime (R971 label_v5) 규칙으로 preset 분류하면 분포·확장 가능 개수는? |
| `sota4/run.py` | (sota4) 이 코드가 답하는 질문: 최종 SOTA 표 4 세트 (v6 · TRUMANS · ReCam x600 relab · CineScene) 의 각 행 SiF visible 을 |
| `sotagap/run.py` | (일회성 11-12 sota-gaps) ReCamMaster unseen (R651 n100, 300 세그) 를 현재 SOTA 행 전부로 다시 · CamxTime 에 E.T. A+OBB · GenDoP 영상 CS ep50 추가 → 같은 열로 채점하면? |
| `trupt/make_ptworld.py` | 이 코드가 답하는 질문: TRUMANS test 의 pan_*·tilt_* GT 카메라를 월드 축 회전 (pan = 중력 up 둘레, tilt = 수평 right 둘레, 위치 고정) 으로 다시 만들면 어떻게 되나? |
