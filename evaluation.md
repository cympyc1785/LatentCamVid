# evaluation.md — 추론·평가 (2026-11-18 기준 현행)

> 이 문서가 답하는 질문: "어떤 test 세트에서, 어떤 드라이버로 추론·채점하고, 결과는 어디에 어떤 형식으로 남으며, 표는 어떤 규약으로 보고하나?"
>
> 지표 정의 = SPECS.md §4 · 모델별 입력·좌표 = SPECS §2 · 표준 진입점 = SPECS §6 · gpuq = SPECS §5 · 보존 규칙 = SPECS §3.
> 여기에는 그 사이를 잇는 **실행 순서·위치·보고 규약**만 적는다.

---

## 1. test 세트

| 세트 | CineSync split | 세그 | subject-centric (oc) | 비고 |
|---|---|---|---|---|
| v6 | `v6_test` | 6,027 | 3,515 (`tmp/r891/entries_oc_v6test.txt`) · look_at 2,977 | main 표. f7643cc6 제외판 (memory v6-test-exclusions) |
| TRUMANS | `trumans_trackh01` | 10,914 | oc∩trackh01 6,726 · look_at 5,085 | test 전용. cloud 판 + Blender mesh 판 둘 다 보고 |
| ReCam (rc) | `recam_test` | 600 → x1050 → **x2100 (rcx2, 진행 중)** | 470 (x600) | MultiCamVideo, unseen |
| CineScene (cs) | `cinescene_test` | 600 → x1050 → **x2100 (csx2, 끝)** | 424 (x600) | UE5, unseen |

세그 목록은 항상 `camera_generation/dataset/cinesync/source.py` (`seg_file(name)`) 로 읽는다. symlink 금지 — eval view 는 `evsrc.json` 매니페스트 (`latentcam/scripts/eval/evsrc.py`, `LCV_NOLINK=1`).

## 2. 표 행 (무엇을 비교하나)

### 2.1 SOTA 표 6 행 (memory sota-table-row-order)
| 행 | 무엇 | 문장 | 드라이버 |
|---|---|---|---|
| VLM+MathPreset | VLM 이 preset 고르기 + 수식 궤적 (학습 없음) | VLM | `pipelines/r1002` · `r943` |
| E.T. rel | release ckpt | **tag** (LLM) | `pipelines/r960` |
| E.T. A+OBB (CineSync ss) | v6 재학습 300 ep | VLM | `pipelines/etss300` |
| GenDoP rel | release text_rgbd | **tag** (LLM) | `pipelines/r960` |
| GenDoP 영상 (CineSync, + steer) | v6 재학습 train54 ep49 | VLM | `pipelines/gdv54` |
| **Ours + J3** | main last.pth + guidance J3 | VLM | `pipelines/gj3` |
| (참고행) VLM+fitting + steer | Ours + J3 아래 | VLM | `pipelines/r1002` |

- 제외: Director3D · WorldDirector (release·재학습 둘 다) · E.T. B 판 · GenDoP 첫 프레임 RGB-D 판.
- release baseline 은 raw 스케일 (gt-rmax 안 씀), E.T. 시작 카메라는 생성된 그대로 (첫 카메라에 붙이지 않음 — 의도된 설계, SPECS §2).
- steer (`pipelines/camsteer`, C25x4) 는 latent 없는 baseline 궤적에 같은 𝒥 를 거는 후처리.

### 2.2 ablation 표 (main 기준 한 칸씩) — `train.md` §4

## 3. 실행 순서

### 3.1 Ours 단일 seed (v6)
```
cd camera_generation/latentcam
python scripts/eval_testset.py --run <results/RUN> --ckpt last.pth --sample-seed 42 ... --out eval_my/<RUN>__last__seed42__v6full_vlm
```
- 인자는 **main eval 의 `eval_my/<MAIN>__last__seed42__v6full_vlm/eval_meta.json` argv 를 복사해 run·out·gpu 만 바꾼다** (`tmp/r1035/queue_eval.py` 가 그렇게 한다). 학습 config 와 다른 값은 사용자 지시가 아니면 쓰지 않고, 쓸 때는 고지.
- eval 폴더 이름: `<RUN>__last__seed<S>__<set>_<text>[_<variant>]` (예 `…__v6full_vlm_found_r1034`).
- 내용: `test/<prefix>_<scene>_<idx>_transforms_{pred,ref}.json` (GL c2w) · `_caption.json` · `eval_meta.json`.

### 3.2 채점 (단일 run)
| 무엇 | 명령 |
|---|---|
| CLaTr (FD·Cov·CLaTr·F1) + ESDF + traj → 표 | `camera_generation/pipelines/r878/run.py score --tag <t> --arms <lab>@vlm=<evaldir> --stages split,clatr,scene,table --ckpts v6vlm --coll esdf` → `results/20261107_v6full_eval/<tag>/table.tsv` |
| SiF rate·frac (box b80) | `camera_generation/dataset/eval/box_sif.py --arms_file … --entries <oc 목록>` |
| CLaTr-Tag | `camera_generation/pipelines/r931/tagclatr.py --arms <lab>=<evaldir> --texts tag` |
| SiF visible | `camera_generation/dataset/eval/subject_inview.py --arm … --ref_eval_dir <main eval> --entries <oc>` — **eval 폴더가 생기면 바로 별도 gpuq job** (체인 끝에 묶지 않음) |
| TRUMANS mesh | `scene_score.py --mesh / --sif mesh` |

env: 채점은 `vista4d`, CLaTr-Tag 는 `latentcam`. job 은 gpuq 에 (`tmp/gpuq/queue.jsonl`, SPECS §5) GPU 4·5 로.

### 3.3 세트 단위 표준 드라이버 (SPECS §6)
| 일 | 드라이버 | 결과 |
|---|---|---|
| 단일 seed 표 · 세그 교체/보충 | `pipelines/segswap/run.py --config configs/<set>.json` | `results/20261114_segswap/<set>_{table,main6,steer_table}.csv` |
| multi-seed 생성·pre 채점 | `pipelines/ms5/run.py --set v6\|rc\|cs\|tru\|csx2\|rcx2` (+ `ms5/xset.py`) | `tmp/ms5/...` |
| multi-seed steer·J3 후 표 · diversity | `pipelines/mspost/run.py` | `results/20261114_multiseed/<set>_post.csv` · `_post_per_seed.json` · `_diversity_pos.csv` · `_post_vlmfit.csv` |
| J3 guidance 전량 | `pipelines/gj3/run.py` | |
| baseline steer | `pipelines/camsteer/run.py` | `results/20261113_camsteer_*` |

- multi-seed = seed {42, 0, 1, 2, 3}, 표 = mean ± std. **VLM+MathPreset 은 multi-seed 에서 제외**, VLM+fitting 은 포함.
- diversity = camera space APD (첫 카메라 맞춘 뒤 seed 쌍 pos/S · rot deg), embedding diversity 는 부록 (μ 잠재).
- 이미 채점한 세그는 다시 채점하지 않는다 (바뀐 세그만, 세그별 결과 재사용).

## 4. 보고 규약

| 항목 | 규약 |
|---|---|
| 열 (SOTA) | FD · Cov · CLaTr-Tag · F1 · ESDF all/static/dyn · SiF visible (subject-centric · look_at). 그 밖 SiF rate·frac b80 |
| 자릿수 | FD · CLaTr(-Tag) · ESDF · SiF **소수 2 자리**, Cov · F1 · APD **4 자리** |
| 단위 | 충돌률·SiF 는 **%** (×100). FD·Cov·F1·CLaTr 는 원 값 |
| 집계 | 세그 평균 (median 대표값 안 씀). SiF 는 세그 내 프레임 평균 → 세그 평균 |
| CLaTr 잠재 | **무작위 샘플 1 회 (GenDoP·WorldDirector 공식과 같음) — 11-18 사용자 확정, 보고 표도 이 방식.** μ 는 `CLATR_MEAN=1` 일 때만 (재현 대조·diversity 부록). 원 코드 검토 (11-18): **E.T. (DIRECTOR `src/evaluate.py`)** = μ (`configs/diffuser/clatr/temos.yaml sample_mean: true`) + seed 고정 · **GenDoP (`evaluate/CLaTr` `src.extraction`)** = 재매개 샘플 1 회 (sample_mean 미지정 → False, config `seed: 42` 는 어디서도 안 씀 → 실행마다 다름) · **WorldDirector (SCVideo `main/evaluate/CLaTr`)** = GenDoP 와 같은 코드 (출력 경로만 다름) → 샘플·seed 없음 |
| seed | 본 표 42 (GenDoP release·영상 = 0) |
| 우선 확인 | 결과가 나오면 **충돌 (ESDF static·dyn) 과 SiF 먼저**, trade-off 언급 |
| 원본 수치 | wandb·csv 원본 그대로 옮긴다. 임의 요약·반올림 변경 금지 |
| 답변 | 한국어, 사용자 질문 인용 먼저 |

## 5. 결과 위치 (중요한 것만)

| 무엇 | 위치 |
|---|---|
| Ours main eval 폴더 | `camera_generation/latentcam/eval_my/<MAIN>__last__seed42__{v6full_vlm, truall_vlm, trumatched_vlm, v6full_vlm_found_r1034}` |
| ablation eval | `eval_my/<abl RUN>__last__seed42__v6full_vlm` · 채점 `tmp/r1035/score_abl_<key>/` |
| token ablation (nodrop, 8 arm, R962) | `results/20261108_main_table/tok_ablation_v6only_nodrop_r962.csv` (CLaTr 은 샘플 판 시기, CLaTr_tag 포함) · 같은 폴더에 SOTA v6 `sota_compare_v6test_v*.csv` · TRUMANS `sota_compare_TRUMANS_*` · guidance 표 |
| v6_full 시기 표 (11-07~) | `results/20261107_v6full_eval/<tag>/table.tsv` (first · second · third · static · tvs_s1 · etft …) |
| SOTA 단일 seed (4 세트) | `results/20261114_segswap/` |
| multi-seed (4 세트 + x1050/x2100) | `results/20261114_multiseed/` (`v6_` · `tru_` · `rc_` · `cs_` · `rcx_` · `csx_` · `cs1050_` · `cs2100_` · `rcx2_` …) |
| 데이터량 곡선 | `results/20261115_datascale/datascale_table.csv` |
| test-time subject (SAM3+Molmo2) | `results/20261117_testtime_subject/` |
| 속도·VRAM | `results/20261116_vram_b1/summary_{total,coresident_noenc}.csv` · `results/20261113_timing_v2` |
| SiF visible SOTA 4 세트 | `results/20261113_sota4_sifvis/` |
| user study | artifact (Camera Study, DB) · 영상 `results/20261114_userstudy_final/` |
| 예측 카메라·세그별 지표 보존 | `results/preds/<run_id>/` · `results/metrics/<run_id>/` (SPECS §3) — **추론 카메라는 절대 지우지 않는다** |

## 6. 주의
- 학습 중 val (512 세그) 로 arm 을 비교하지 않는다. 비교는 test 전량 + last.pth.
- 중간 ckpt 로 test 전량을 돌리지 않는다 (요청 시만).
- CLaTr 게이지는 ckpt·standardization 을 따라간다 — 다른 채점기 (v6vlm / tagtext / v3f) 수치를 나란히 놓지 않는다.
- `/data1` 은 Lustre — 같은 GPU 에서 무거운 eval 을 여럿 겹치면 학습이 D-state 로 문다.
- TRUMANS 는 GT subject 가 있어 test-time subject 찾기 판을 안 돌린다 (11-17).
