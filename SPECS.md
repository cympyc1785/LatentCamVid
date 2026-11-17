# SPECS

코드 구조·프로젝트 규약 문서 (CLAUDE.md 가 가리키는 단일 출처). 섹션을 늘려 가며 쓴다.

---

## 1. CineSync v1 — 데이터 표준 저장소 (우리 데이터셋 이름 = CineSync)

> 이 섹션이 답하는 질문: "실험·평가·keeper·user study 에 쓰는 장면 데이터는 어디에, 어떤 형식으로 있고, 지금 바로 돌릴 수 있는가?"

2026-11-14 사용자 결정: 쓰는 데이터를 한 곳에 모으고 형식을 통일한다. **데이터 준비 (prep)** 와 **실행 (run)** 을 분리해,
준비는 저장소를 채우고 실행은 저장소만 읽는다. 둘은 병렬로 돈다.

### 1.1 위치와 분류

```
/data1/cympyc1785/data/CineSync/
  <dataset>/<video_id>/        # 데이터는 데이터셋 단위로만 나눈다 (split 폴더 없음)
  splits/<name>.txt            # split·부분집합은 목록 파일 (줄 = <dataset>/<video_id>/<seg_key>)
  index.tsv                    # 전 장면 × anchor 의 준비 상태 (prep 가 갱신)
  SCHEMA_VERSION               # "1"
```

- `<dataset>`: `v6` · `trumans` · `recam` · `cinescene` · `dp100k_extra` · `vista4d` (새 데이터셋은 이 목록에 추가하고 문서 갱신).
- split 은 폴더가 아니라 목록 파일이다 — 한 영상이 여러 split (test · keep · userstudy · trackh01 · frac25 …) 에 동시에 속하고, 부분집합이 자주 생기기 때문.
- `<seg_key>` 는 영상 안 세그 번호 (현행 `dynpose_<video>_<k>` 의 k). 영상 단위 목록이면 `<dataset>/<video_id>` 까지만.

### 1.2 영상 폴더 형식 (파일 몇 개로, 프레임·세그별 잘게 나누지 않음)

| 파일 | 내용 | 형식·규약 |
|---|---|---|
| `meta.json` | 출처 (원 경로·버전), 해상도·프레임 수·fps, 항목별 `ready` 와 `version`, 만든 시각·스크립트 | JSON |
| `camera.npz` | source 카메라 `c2w (T,4,4)` · `K (3,3)` · `S` (scene scale = avg_scale_context_first_cam) | OpenCV c2w, world = source 첫 프레임 기준, 미터 아님 (S 로 정규화해서 비교) |
| `video.mp4` | source 프레임 (학습·평가 해상도) | H.264 |
| `depth.npz` | dense depth (T,H,W) float16 + 해상도 메타 | 같은 world 단위 |
| `masks.npz` | 모든 instance mask, RLE 압축, `inst_id → (kind, noun)` | 한 파일 |
| `subjects.json` | anchor 목록: id · kind (dyn/stat) · 지칭구 (VLM) · noun · 단일 개체 여부 · 가시율 · edge 최소 · 준비 상태 | anchor id = 현행 graph id (`dyn_0`, `stat_1` …) |
| `subjects.npz` | anchor 별 `track_world (T,3)` · `obb_axes (T,3,3)` · `obb_extent (3,)` · `valid (T,)` | camera.npz 와 같은 world |
| `segments.json` | seg_key 별 frame 범위 · preset · aim · grp (oc/free) · anchor · variant_id · 카메라 문장 (VLM concise) · tag 문장 (LLM) · GT 카메라 출처 | 문장 규약은 caption v2 · VLM 텍스트 규칙 그대로 |
| `segments_gt.npz` | seg_key 별 GT 카메라 `c2w (49,4,4)` | camera.npz 와 같은 world |
| `scene/` | `cloud.npz` · `esdf.npz` · `graph.json` · `gravity.json` | 큰 파일 몇 개 |
| `baseline/` | `gendop_clip8x8.npz` (depth raw) · `gendop_rgbd.npz` · `et_input.npz` (S 정규화 track·OBB) | baseline 별 입력 캐시 |

- 같은 장면의 파일은 전부 같은 world·좌표계 (OpenCV, 첫 프레임 기준). 다른 규약 (GL, 다른 원점) 으로 쓰지 않는다.
- 항목이 아직 없으면 파일을 만들지 않고 `meta.json` 의 `ready` 를 false 로 둔다. 실행기는 ready 만 보고 판단한다.

### 1.3 prep (저장소 채우기)

- python 드라이버 하나 + `--stage` (ingest → masks → graph → cloud → subjects → texts → gt_fit → seg_texts → baseline). 이미 ready 인 단계는 건너뛴다 (idempotent).
- 입력: `<dataset>` · 영상 ID (· anchor · preset). 새 영상·새 subject 는 처음부터 이 경로로 저장소에 쓴다.
- CPU 단계와 VLM·LLM 서버 단계는 각각 큐로 돌려 GPU 학습·평가와 병렬로.

### 1.4 run (저장소만 읽기)

- 실행기 입력 = split 이름 (또는 `<dataset>/<video>/<anchor>/<preset>` 목록). 데이터 출처를 몰라도 된다.
- 모델 상주 worker: 모델별로 한 번 띄워 항목 목록을 계속 처리 (항목마다 로딩하지 않는다).
- 준비가 안 된 항목은 "어느 단계가 비었는지" 를 출력하고 건너뛴다.

### 1.5 이전 (기존 데이터 → 저장소)

1. 새 영상·새 subject 는 지금부터 저장소에 쓴다.
2. 기존 데이터는 변환기로 **표준 형식 파일을 새로 쓰고**, 원본과 수치 대조 (카메라·track·OBB·문장·GT 카메라 일치) 를 남긴다. 실행 스크립트는 옵션 분기로 저장소를 읽게 바꾼다 (기본 동작 불변).
3. 대기열이 비고 모든 스크립트가 넘어간 뒤 원본 정리 — 지울 목록·근거를 보고하고 승인 후. **v5f 원본 · worldtraj 는 남긴다.**

### 1.6 알려진 위험 (작성 시점)

- **파일 수 한도**: project 1002 = 5,000 만 (11-14 01:20 여유 ~200 만). 변환은 영상당 파일 수를 줄이지만 (수천 → 10~20), 원본을 지우기 전까지는 **순증**한다 — v6 11,329 편 × ~15 = ~17 만 + TRUMANS·기타. 변환은 데이터셋 단위로 나눠 하고, 각 단계 전후 `lfs quota -p 1002` 확인.
- **용량**: video·depth·cloud 를 복사하면 수 TB (v6 cloud 만 1.2 TB). v1 은 큰 파일 (`video.mp4` · `depth.npz` · `scene/*`) 을 원본 경로 참조로 시작하고 (meta.json `src`), 복사는 정리 단계에서만.
- **대기열 의존**: 실행 중·대기 job 수백 개가 기존 경로를 직접 참조 — 원본은 이전 끝까지 그대로.
- **좌표계 혼재**: 현행 파일은 GL (`transforms_*.json`) · OpenCV (`pose.npz`) · graph frame G 가 섞여 있다. 변환기에서 한 번만 OpenCV world 로 바꾸고 대조로 검증.
- **anchor id 불안정**: graph 를 다시 만들면 (`--max_dyn_nodes` 등) id 가 바뀔 수 있다 — subjects.json 에 SAM3 inst_id 도 함께 둬서 연결.
- **v5f 원본 쓰기 금지 · worldtraj 금지**: 변환은 읽기만.

### 1.7 병렬 안전 · 이어하기 (기본 규칙, 2026-11-14)

모든 prep·run·채점 코드는 "여러 개를 동시에 돌리고, 중간에 멈췄다가 같은 명령으로 다시 돌려도 결과가 같다" 를 기본으로 한다.

| 규칙 | 내용 |
|---|---|
| 작성자 하나 | 한 파일에는 한 작업만 쓴다. 여러 작업이 같은 파일에 덧붙이거나 고쳐 쓰지 않는다 |
| 원자 교체 | 고유 임시 이름 (`<파일>.tmp.<pid>.<uuid>`) 에 다 쓴 뒤 `os.replace`. 고정 임시 이름 금지 |
| 조각 + 합치기 | 병렬 결과는 `.../<run_id>/shard_<k>.npz` 처럼 작업마다 자기 조각에, 합치기는 마지막 한 번 |
| run_id | 결과 폴더·결과 파일 이름에 실행마다 고유한 run_id. 공용 `res/` · 이름만 같은 결과 파일 재사용 금지 (11-13 `res/` 덮어쓰기 · tag json 건너뛰기 사고) |
| 공용 목록 잠금 | 여러 작업이 고치는 목록 (`meta.json` · `index.tsv` · gpuq `queue.jsonl`) 은 `fcntl.flock` 아래에서만 읽기-고치기-쓰기. CineSync 는 영상 단위 잠금 (`.locks/` 해시 256 개) |
| 완료 표시는 마지막 | 출력이 다 쓰인 뒤에 `ready`·done 을 기록. 출력 파일이 "있다" 만으로 완료라고 보지 않는다 |
| 입력 지문 | 단계마다 입력 파일 (크기·mtime) 을 `meta.json inputs` 에 남기고, 입력이 바뀌면 ready 여도 다시 만든다 |
| 항목 단위 이어하기 | 긴 작업은 항목 (영상·세그) 단위로 완료를 기록해, 다시 돌리면 남은 항목만 처리 |
| 버전 교체 | 이미 쓰는 데이터를 다시 만들 때는 새 버전 파일로 쓰고 meta 의 가리킴만 원자적으로 바꾼다 |

### 1.8 v1 형식 주의 (11-14 점검)

- tag 문장: v6 영상 폴더의 `prompts_tagpl.json` 은 1,175 편에만 있고 필드 구조가 세대마다 다르다 (`prompt_camera` · `prompt_camera_with_scene_video.concise`). release baseline 이 실제로 쓴 정본 (tagtext_r10m `prompts_tagtext.json` concise) 으로 `text_tag` 를 다시 연결해야 한다 (지금 ready 555).
- v6 영상 폴더 자체가 여러 세대 폴더 (t190b_test · v5f_r10m 등) 를 가리키는 symlink 묶음이라 `src` 는 실경로 (realpath) 로 기록해야 추적이 된다.
- `hw` 는 K 의 주점에서 추정 — 프레임 파일 해상도로 확인하는 쪽이 안전 (v6 640×360 일치 확인).
- 세그 6 개가 같은 49 프레임 source 를 공유한다 (frame_idx [0,49]). 다른 데이터셋 (TRUMANS 등) 은 세그마다 구간이 다를 수 있어 `segments.json frame_idx` 를 반드시 채운다.


### 1.9 문장 정본 (어느 파일을 쓰나)

| 필드 (segments.json · subjects.json) | 정본 | 쓰는 곳 | 안 쓰는 옛 판 |
|---|---|---|---|
| `text_vlm` | `prompts_vlmfin.json` → `prompt_camera_with_scene_video.concise` | Ours (학습·평가), VLM+MathPreset/fitting 입력 | prompts_v2 · v3 · v3f · v3ffin (rule 문장, ablation 기록용) |
| `text_tag` | `tagtext_r10m/dynpose/<v>/da3/prompts_tagtext.json` → `concise` (GT 궤적 tagging, LLM 만) | E.T. release · GenDoP release, CLaTr-Tag | prompts_tagpl.json (1,175 편, 세대별 필드 다름) |
| subject `text` | `subject_text_fin.json` (VLM 지칭구, layer `_r10f`) | Ours subject 조건, 문장 지칭구 | subject_text.json (이전 판) |

규칙: Ours 는 VLM 문장만 (tag 문장 금지), release baseline 은 tag 문장만 (VLM·손문장 금지).

---

## 2. 모델 규약 — Ours · E.T. · GenDoP (2026-11-14 정리)

> 이 섹션이 답하는 질문: "각 모델 (SOTA 표 행) 이 CineSync 데이터를 어떻게 변환해 입력하고, 출력을 어떻게 우리 좌표로 되돌리며, 우리가 무엇을 바꿔 학습했나?"

공통: S = `avg_scale_context_first_cam` (CineSync `camera.npz S`). 저장·평가 좌표 = OpenCV c2w, world = source 첫 프레임. 평가 json (`*_transforms_pred/ref.json`) 은 GL c2w (`M_GL = c2w_CV · diag(1,−1,−1,1)`).
요점: **Ours · GenDoP 영상 CineSync 는 출력을 GT 첫 카메라에 붙이고, E.T. CineSync 는 붙이지 않는다** (c = S·W t' + p0). **이건 의도된 설계다** — E.T. 는 원래 첫 프레임 카메라까지 생성하는 모델이라 (subject 궤적 기준 절대 위치), 첫 카메라에 붙이지 않고 원 설계를 따른다 (2026-11-14 사용자 확인). 그래서 시작 위치가 source 와 다를 수 있다 (soapbox·cat keeper 에서 관찰) — 버그가 아니며, 비교·시각화 해석 때 이 차이를 주석으로 단다. release 두 판은 우리 S 를 쓰지 않는다 (E.T. rel = graph S, GenDoP rel = DataDoP 게이지).

### 2.1 baseline
표1. baseline 판 (SOTA 표 행). 학습 n = v6 train 54,606 (seg_list_dynpose_train_v6.txt 줄 수)
| 항목 | E.T. rel | E.T. CS A+OBB ss | GenDoP rel | GenDoP 영상 CS (train54) |
|---|---|---|---|---|
| ckpt | DIRECTOR/checkpoints/director/ca-mixed-e449.ckpt | DIRECTOR/results/et_v6only_staticA_obb12_ss_e300/2026-11-12-16-37-29/checkpoints_r938/last.ckpt | pipeline/GenDoP/checkpoints/text_rgbd.safetensors | dataset/results/20261112_gdscale_gendop_ss/text_rgbdvideo_v6only_vlm_ss_e50/ep0049/model.safetensors |
| 학습 | 원저자 (미터) | scratch 300ep, bs64×acc2, std v6onlyvlm_Abox_ss (num_cams 49) | 원저자 DataDoP | scratch 50ep, bs16, 데이터 gendop_dynpose_v6_full_vlm_ss |
| 문장 | tag (r820 out_tagpl/text_tagpl) | VLM concise (CLIP B/32 seq) | tag (같은 폴더) | VLM concise |
| 조건 | char=track 49f, 300 pad·mask 49 | char 12ch=[W(p−p0) \| cumsum(OBB 반축·Wᵀ) 9] ÷S, free=0 | frame0 RGB+depth exr, letterbox, median→0.3177 | 49f CLIP-H 8×8 rgb·depth(exr raw) → QPool 4/f = 469 tok |
| 입력 좌표 | G→E.T.: 원점 char0, 축 R_c0ᵀ (et_frame cam0), ×mpu=graph S | W=diag(1,−1,−1), 원점 p0, ÷S | GenDoP 자기 world | GL c2w → 49→30 SLERP → ÷S → provider 첫캠 상대·÷max‖t‖·토큰 log10 |
| 출력→우리 | world c2w 그대로 (정렬 없음) | c=S·W t'+p0, R=W R' (정렬 없음) | no_scale_token·no_rescale, slerp 30→49, 자체 P0 재삽입 | ×s_store⁻¹·10^s_pred·S, slerp 30→49, GT 첫 카메라 정렬 |
| 샘플 | cfg 1.4·10 step·seed 42 | 1.4·10·42 | top_k 10 | --scale_decode log10 |
| 드라이버 | tmp/r960/run.py | tmp/etss300/run.py | tmp/r960/run.py | tmp/gdv54/run.py |
| 알려진 특성 | 시작 오프셋 ‖pc0−gc0‖/S 중앙 0.4564 (n=427) | 첫 프레임도 생성하는 원 설계 (정렬 안 함, 의도) — ss 전 r944 판 오프셋 0.3576 (n=427), ss 판은 측정 못 함 | 크기 = DataDoP 게이지 | depth ÷S 안 함 (train57 = clip8x8_depthss_r1004 짝) |
제외한 판: E.T.-A(무 OBB)·B, GenDoP 첫 프레임 RGB-D 판 (R937·R976·train53, 사용자 11-12 "이미지판 빼줘").

### 2.2 Ours
표2. Ours main = 20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_… (config.yaml)
| 항목 | 값 |
|---|---|
| 조건 | text = umT5 (Wan2.2) len128 prompts_vlmfin · track3d target_track_oc.npz (4=xyz+valid) · box3d subject_box_oc.npz (9) · depth36x64 + dense378 (depth+plucker, dyn 끔) |
| 꺼진 것 | video_latent_dim 0 (이름에 molmo2 가 있지만 미사용), cfg_dropout 0, track·depth·srccam dropout 0 |
| oc/free | *_oc.npz 에서 free 키 valid=False → track·box 0 |
| 카메라 | rel_t = w2c_t·inv(w2c_0), t÷S; cam_param 11 = rot6d+t(w2c)+fx/w,fy/h; 49f; VAE c_repenc_lin, scale 0.967221 (z std), encode mu |
| 학습 | v6 train 54,606 · 50ep · lr 1e-4 const · bs 8 · fm logit_normal · MMDiT · seed 42 |
| val | test_seg_list = test.txt (7,392 줄), val 64×8 = 앞 512 → 512/512 가 v6 test (6,027 줄) 안에 있다. ckpt 는 last.pth |
| 평가 | eval_testset --ckpt last.pth --sample-seed 42 → eval_my/<RUN>__last__seed42__v6full_vlm, 채점 tmp/r878/run.py |
| guidance J3 | tmp/r1003b/C/J3_3x_w31_v18__oc/seed42/config.yaml (w 2.4267·k 25·iters 1·joint_acc·λ_wacc 3.1·λ_vacc 1.8·oc λ_f 0.1), 드라이버 tmp/gj3/run.py |

### 2.3 좌표 변환
표3. 좌표 변환 (CV=OpenCV, GL2CV=diag(1,−1,−1,1) 자기역원, W=diag(1,−1,−1))
| 쪽 | 식 | 코드 |
|---|---|---|
| 저장 | c2w_CV, world=source 첫 프레임 (target frame0=I), DA3 단위 | SPECS §1.2 · prepare_et_d200.py:9 |
| eval json | M_GL = c2w_CV·GL2CV; 읽기도 ·GL2CV | eval_testset.py:772-775 · gendop_preds_to_eval_dir.py:66 |
| Ours 입력/출력 | t÷S, frame0 고정; 출력 t×S → rel·inv(rel_0) → ·E0 | data_utils.py:8-46·56-111 |
| E.T. CS | t'=W(c−p0)/S, R'=W R; 역 c=S·W t'+p0 | prepare_et_d200.py:80-86·230 |
| E.T. rel | 역: t_g=(t/mpu)R_et_w+c0_u → T_wg (S 를 빼고 회전) | run_director_batch.py:202-212 |
| GenDoP 학습 | GL c2w = inv(w2c), 열 1:3 ×−1 → 30f → ÷S | prepare_clatr_vista.py:74 · r883/run.py:78-99 |
| GenDoP 출력 | c2w·GL2CV → rel → slerp → gt_cv[0]·rel | gendop_preds_to_eval_dir.py:170-179 |

### 2.4 근거
- prepare_et_d200.py:1-30 (docstring: W·p0·÷S·evaldir raw/anc) · tmp/etss300/run.py:96-135 (char 12ch ÷S, 출력 ×S+p0)
- run_director_batch.py:116-137 (scale_mode raw = graph S, et_frame cam0) · tmp/r960/run.py:3-4,50-87 (release tag 판, gd raw = ref0·D·rel)
- gendop_preds_to_eval_dir.py:10-40,128-160,247-256 (--no_scale_token = 공식, --scene_scale) · GenDoP core/provider.py:168-185 (첫캠·max·log10)
- tmp/gdscale/make_ss.py:1-12 · tmp/gdv54/run.py:1-18,99-108 · tmp/r945/video_cond.py:1-8 · tmp/r945/cache_clip.py:1-10
- tmp/r883/run.py:1-5,60-99 (GenDoP 레이아웃: 49f GL → 30f, depth 512폭 median 0.3177)
- dataset_dl3dv.py:1131-1155 (avg_scale 정의), 1519-1536 (track = frame-s 카메라/S), 1434-1450 (box)
- .claude/EXPERIMENTS.log:3779-3814 (R937~train57 학습 설정) · tmp/agent/reader-et-scale.md (오프셋·크기 수치)
- 집계: latentcam_dynpose_v6_full/seg_list_dynpose_{train_v6,test,test_v6}.txt 줄 수 · test.txt 앞 512 ∩ test_v6

### 2.5 확인하지 못한 것
- 확인하지 못한 것: GenDoP CS 의 lr·seed 기본값 (train_video.sh 에 인자 없음) · 학습 intrinsics ("unused" 로 씀, provider 가 어떻게 쓰는지) · VAE 13 latent token 의 해석 · ss E.T. 시작 오프셋.
- E.T. W 축은 source 첫 카메라 기준이다 (y=−cam_y, 중력 정렬 아님). docstring 의 "y-up" 은 근사로 읽었다. release cam0 축이 맞는지는 각도 실측 (run_director_batch.py:23-27) 에 의존한다.
- graph S (scene_graph scale) 와 S_scene 의 관계는 확인하지 못했다. TRUMANS·ReCam·CineScene 판 차이 (relab 파일, ptworld GT) 는 생략했다.
- 잘랐다: 학습 log 경로, std 수치, R938 B 원점, CamxTime 판, r878 채점 열 정의.

---

## 3. 산출물 보존·정리 규칙 (2026-11-14 사용자)

> 이 섹션이 답하는 질문: "tmp 나 실험 폴더를 정리할 때 무엇을 남기고 무엇을 지워도 되나?"

| 종류 | 처리 |
|---|---|
| **생성된 카메라 (예측)** | **절대 버리지 않는다.** 세그별 `*_transforms_pred.json` 은 run 단위로 묶어 `results/preds/<run_id>/` (카메라 c2w · 세그 이름 · 모델·ckpt·seed·설정 · 원 경로) 에 보존하고, 묶음 ↔ 원본 대조가 끝난 뒤에만 원본 json 을 지운다 |
| **세그·카메라별 지표 수치** | **버리지 않는다.** per-entry 표 (ESDF `per_entry.csv` · box SiF `rows.csv` · SiF visible/inview `rows.csv` · traj · mesh) 와 CLaTr 세그별 특징·점수 (`preds.npy` 의 latent·score, tag CLaTr 포함) 를 run 단위로 묶어 `results/metrics/<run_id>/` 에 보존 — 부분집합 재집계 (look_at 열 등) · diversity · 유의성 계산에 필요 |
| 표·요약 json · 최종 영상·이미지 | `results/` 로 옮긴다 |
| 채점용 symlink · 채점 입력 조각 (parts 의 입력 링크) | 다시 만들 수 있으므로 삭제 (출력인 preds.npy·metrics 는 위 규칙대로 보존) |
| smoke 산출물 | 삭제 |
| 중간 캐시 (CLIP feature · 렌더 캐시 등) | tar 로 묶고, 삭제는 목록·근거 보고 후 승인 |

- 묶음 형식은 §1.7 (run_id · 조각 + 합치기) 과 같은 규칙을 따른다. 새 실행은 처음부터 이 형식으로 쓴다 (세그별 json 대신).
- 정리 전에 폴더마다 "예측 카메라 / 세그별 지표가 들어 있는지" 를 먼저 검사하고, 있으면 보존 묶음을 만든 뒤 대조 결과를 남긴다.

---

## 4. 지표 정의 (SOTA 표 열)

> 이 섹션이 답하는 질문: "표의 각 열은 무엇을, 어떤 세그에서, 어떤 코드로 계산했고 단위는 무엇인가?"

공통: 표 값 = 세그 값의 평균 (median 대표값 안 씀). **CLaTr 잠재 = 무작위 샘플 1 회 (GenDoP·WorldDirector 공식 추출과 같음, seed 미적용) — 2026-11-18 사용자 확정 "더 최근인 GenDoP, WorldDirector 를 따라가자", 보고 표는 이미 이 방식.** 코드 기본 (`main/evaluate/CLaTr/src/extraction.py`, 11-15 부터) 도 샘플이고, μ (`sample_mean=true`, E.T. 방식) 는 `CLATR_MEAN=1` 또는 `CLATR_EXTRA="+model.sample_mean=true"` 일 때만 — 재현 대조·diversity embedding 부록 (μ) 용. preds.npy 옆 `preds_meta.json` 의 `sample_mean` 으로 판을 구별한다. 충돌·SiF 는 % (×100), FD·Coverage·F1·CLaTr 은 원 값. 본 표 seed = 42 (GenDoP release·영상 = 0), multi-seed = 42·0·1.
채점 드라이버 = `tmp/r878/run.py score` (CLaTr·ESDF·traj) + `dataset/eval/box_sif.py` + `tmp/r931/tagclatr.py` (CLaTr-Tag) + `dataset/eval/subject_inview.py` (SiF visible). 예측·지표 보존은 §3.

| 열 | 정의 | 대상 세그 | 코드 |
|---|---|---|---|
| FD | CLaTr 궤적 latent 분포의 Fréchet 거리 (예측 vs GT), CLaTr ckpt = v6vlm, standardization dynpose49_d200 | 세트 전체 (v6 6,027 · TRUMANS 10,914 · ReCam 600 · CineScene 600) | `latentcam/scripts/eval/clatr_score_dir.py` → CLaTr `src/extraction` + `src/eval_only` |
| Coverage | CLaTr latent 기준 GT 분포를 예측이 덮는 비율 (prdc coverage) | 〃 | 〃 |
| CLaTr | 궤적–문장 정합 점수 (VLM 문장 기준 CLaTr score) | 〃 | 〃 |
| CLaTr-Tag | 같은 점수를 GT 궤적 tagging 문장 (tagtext_r10m, LLM) 기준으로 — 문장 종류에 덜 치우친 비교 | 〃 | `tmp/r931/tagclatr.py` |
| F1 | CLaTr caption 모델이 예측 궤적에서 뽑은 caption 과 GT caption 의 F1 (captions/fscore) | 〃 | 〃 (clatr_score_dir) |
| SiF rate | subject 3D box 중심이 49 프레임 **전부** 화면 안 (b80 = 중앙 80% 영역) 인 세그 비율 | subject-centric (oc) 세그 (v6 3,515 · TRUMANS oc∩trackh01 6,726 · ReCam 470 · CineScene 424) | `dataset/eval/box_sif.py` (`sif_rate_b80`) |
| SiF frac | 같은 판정의 49 프레임 중 안인 프레임 비율 | 〃 | 〃 (`sif_frac_b80`) |
| SiF visible (subject-centric) | 프레임마다 subject 점 중 화면 안 + 가려지지 않은 점의 비율 → 세그 평균 (렌더 depth 로 가림, stride 4) | oc 세그 전부 | `dataset/eval/subject_inview.py` (`inview_mean`) |
| SiF visible (look_at) | 위와 같고, GT aim == look_at 인 세그만 (v6 2,977 · TRUMANS 5,085; ReCam·CineScene 은 대상 세그가 원래 look_at 만이라 두 열 같음) | oc ∩ aim look_at | 〃 (aim = prompts_vlmfin.json) |
| SiF mesh rate/frac/visible | TRUMANS 만: 점군 대신 Blender mesh 로 가림·가시 판정 | TRUMANS oc∩trackh01 | `scene_score.py --sif mesh` · trupt rescore |
| ESDF all | 카메라 위치가 장면 ESDF (정적 점군 + 동적 점) 안쪽 (충돌) 인 프레임이 **하나라도** 있는 세그 비율 | 세트 전체 (오류 세그 제외, n_error 표기) | `dataset/eval/pred_collision_rate.py` (`coll_any`) |
| ESDF static / dyn | 정적 / 동적 점과 충돌한 프레임이 하나라도 있는 세그 비율 | 〃 | 〃 (`coll_static_frac>0` · `coll_dyn_frac>0`) |
| mesh all/static/dyn | TRUMANS 만: Blender mesh 와의 충돌 (같은 정의) | TRUMANS | `scene_score.py --mesh` |
| diversity | 같은 세그의 seed 쌍 사이 CLaTr 궤적 latent L2 평균 (보조: 카메라 위치 차 / S) | multi-seed 세트 | `tmp/ms5/run.py --stage div` (`m_pred_latents`) |
| jerk_t / jerk_r 비 | 예측 궤적 위치·회전 jerk ÷ GT jerk (떨림) | steering 비교 | `tmp/camsteer/run.py` table |

주의: CLaTr 은 VAE 샘플링이라 seed 를 안 고정하면 같은 입력도 FD 가 조금씩 다르다 (GT 행 FD ≠ 0 인 이유). 검증용 고정은 env `CLATR_SEED`.

---

## 5. GPU 대기열 (gpuq) 규칙

> 이 섹션이 답하는 질문: "GPU 작업은 어떻게 올리고, 우선순위·메모리·실패 처리·파일 규칙은 무엇인가?"

| 항목 | 규칙 |
|---|---|
| 등록 | `tmp/gpuq/queue.jsonl` 에 한 줄 JSON `{id, desc, cmd ({GPU} 자리표시), mem_gb, gpus, prio, train, cwd}` 를 **덧붙인다**. 통째로 고쳐 쓸 때는 백업 + 원자 교체 (§1.7) |
| GPU 범위 | 단일 출처 = `tmp/gpuq/allowed` (현재 `012345`, 긴 학습은 0~3). `tmp/gpuq/reserve` 에 적힌 GPU 는 배정기가 안 쓴다 (측정·학습 전용으로 비울 때) |
| 우선순위 | 숫자가 작을수록 먼저. 관례: 10~13 긴급·사용자 요청 즉시 · 14~18 표 채우기 · 20~25 multi-seed · 27~30 탐색 실험 |
| 메모리 | `mem_gb` = smoke 실측 peak (모르면 넉넉히). 배정기가 카드별 예약 합으로 판단 |
| 의존 | cmd 안에서 `done/<id>` 를 기다리고 내용이 `0` 이 아니면 exit 4 (기존 job 형식 그대로) |
| 실패 | OOM·rc 4 는 3 시간 안 실패에 한해 최대 3 회 자동 재시도. 그 밖은 사람이 원인 확인 후 새 id 로 재등록 |
| 파일 | 채점 job 은 `LCV_NOLINK=1` (symlink 금지, evsrc 매니페스트). 결과는 run_id 폴더, 예측·지표는 §3 보존 |
| 파일 수 가드 | project 파일 수가 4,970 만 넘으면 배정기가 새 job 을 멈춘다 (한도 5,000 만) |
| 학습 | GPU 당 학습 최대 2, 학습은 gpuq 가 아니라 screen train1~4 (EXPERIMENTS.log · watch.md 기록) |

## 6. 평가·추론 표준 진입점 (2026-11-14 사용자 "표준화된 데이터 위에서 표준화된 평가 및 추론 파이프라인")

> 이 섹션이 답하는 질문: "v6 · TRUMANS · ReCam · CineScene 의 단일/multi-seed 추론·steer·J3·채점은 어떤 드라이버로, 어떤 데이터·폴더 규약으로 돌리나?"

| 규약 | 내용 |
|---|---|
| 세그 목록 | CineSync `splits/<name>.txt` 만 읽는다 — `camera_generation/dataset/cinesync/source.py` (`seg_file(name)` → `dynpose/<v>/<k>` 목록, env `LCV_DATA_SRC=cinesync` 기본, `legacy` = 예전 코퍼스 목록). 세트 ↔ split: v6 = `v6_test` (6,027) · TRUMANS = `trumans_trackh01` (10,914, 6k subset 폐기) · ReCam = `recam_test` (600) · CineScene = `cinescene_test` (600). 11-14 대조: v6·rc·cs 는 예전 목록과 줄 순서까지 같다 |
| 무거운 입력 | 코퍼스 da3 · graph/cloud · recon 은 CineSync `meta.json src` 가 가리키는 원 경로 그대로 (v1 형식, §1.6 — 복사는 정리 단계에서) |
| eval 폴더 | **symlink 를 만들지 않는다.** pred·ref·caption 을 다른 폴더에서 가져오는 view 는 `scripts/eval/evsrc.py` 매니페스트 (`evsrc.json`, `put`/`flush`/`write_paths`) 하나. `evsrc.nolink()` 기본 = 참 (예전 symlink 는 `LCV_NOLINK=0` 을 명시할 때만). 읽는 쪽 (clatr_score_dir · box_sif · subject_inview · scene_score · tagclatr) 은 `evsrc.path` 로 따라간다. 11-14 대조: 같은 50 세그를 매니페스트 view 와 symlink view 로 CLaTr (μ 잠재) · box_sif 채점 → 전 지표 동일 |
| 단일 seed 표 · 세그 교체/보충 | `pipelines/segswap/run.py --config configs/<set>.json` (바뀐 세그만 생성·steer·채점 → 기존 세그별 결과와 병합). config `split` = CineSync split, 시작 때 세그 집합이 split 과 같은지 확인 |
| multi-seed (생성·pre 채점) | `pipelines/ms5/run.py --set v6|rc|cs|tru` (+ `ms5/xset.py`). 생성은 `SEG_TODO` (pred 없는 세그만). TRUMANS 채점은 `--stage scoreall` (모든 arm·seed 를 프로세스 하나 · 장면 영상당 한 번) · `--stage invall --part i --nparts n` (SiF visible, 영상 단위 조각, 모든 arm·seed) |
| multi-seed (steer·J3 후 지표 · diversity) | `pipelines/mspost/run.py` (camsteer C25x4 · gj3 J3 seed 별, 6 행 표, diversity = camera space APD/Var `--stage divpos`) |
| CLaTr 결정성 | CLaTr 추출은 기본이 잠재 **샘플링** (본 표 규약, 11-18 확정) 이라 같은 입력을 다시 돌려도 FD·Coverage·caption P/R/F 가 흔들린다 (50 세그 실측: FD 1411.99 vs 1402.76, F1 0.0339 vs 0.0393). 대조·diversity 는 `CLATR_EXTRA="+model.sample_mean=true"` (μ, 재현 동일) |
| 처리량 | 모델 상주: arm 여러 개를 한 프로세스 (`swap_scores.py --jobs`, `clatr_score_dir.py` 여러 `label=dir`, tagclatr `--arms` 목록). CPU job 은 gpuq `mem_gb 0` (GPU 여유와 무관하게 올라감). GPU 유휴 판단은 `nvidia-smi pmon` SM% (query-gpu utilization 은 여기서 틀리게 나온다) |

---

## 7. 경로·폴더 지도 · 자주 쓰는 것 · 지뢰 (2026-11-18, 새 세션 인수인계용)

> 이 섹션이 답하는 질문: "새 세션이 바로 이어서 일하려면 무엇이 어디에 있고, 무엇을 쓰며, 무엇을 조심해야 하나?"

### 7.1 저장소 안 (`/data1/cympyc1785/LatentCamVid`)

| 경로 | 무엇 |
|---|---|
| `CLAUDE.md` · `SPECS.md` · `pipeline.md` · `train.md` · `evaluation.md` · `CHANGELOG.md` · `DECISIONS.md` | 사람이 보는 문서 (최상위만) |
| `.claude/` | 에이전트 문서: `request_queue.md` (요청 대기열) · `tasks.md` · `plans.md` · `goals.md` · `context.md` · `watch.md` (지금 감시 중) · `EXPERIMENTS.log` (학습 기록, `## R<번호>`) · `FIX.log` · `gpu_queue.md` · `history/` |
| `camera_generation/latentcam/` | 모델·학습·추론. `main/` (train_latent_cam_dm.py · dataset_dl3dv.py · conf/config.yaml) · `models/` (camera_diffusion_model_mmdit_v2.py = main) · `scripts/eval_testset.py` · `scripts/eval/` (clatr_score_dir · evsrc) · `results/<날짜>_<exp>/` (학습 run: config.yaml · ckpts) · `eval_my/` (추론 결과) |
| `camera_generation/dataset/` | 데이터 구축 (`exec/` 드라이버 · `fit/bank/` 뱅크·subject · `eval/` 채점기 box_sif · subject_inview · pred_collision_rate · `cinesync/` 저장소 코드 · `configs/bank/`) · `out_dynpose_v5*/<video>/scene_graph.json` (graph) |
| `camera_generation/pipelines/<rNNN\|이름>/` | 실험 드라이버 (README.md 에 "답하는 질문" 목록). 산출물은 `tmp/<dir>/` |
| `camera_generation/models/` | vendored baseline (DIRECTOR=E.T. · GenDoP 등, git 밖) |
| `tmp/` | 작업 공간 (gitignore). 중요: `gpuq/` (배정기) · `gpuwatch/` (감시) · `datascale/run.py` (ablation 학습 드라이버) · `r1035/queue_eval.py` (ablation 평가 등록) · `r891/entries_oc_v6test.txt` |
| `results/<날짜>_<내용>/` | 표·영상·요약 (gitignore) |
| `DATA` | → `/data1/cympyc1785/data` symlink |

### 7.2 저장소 밖

| 경로 | 무엇 |
|---|---|
| `/data1/cympyc1785/data/CineSync/` | 표준 데이터 저장소 (§1). `splits/` = v6_test · v6_train(_frac25/50) · trumans_trackh01 · trumans_all · recam_test · cinescene_test · keep_1114 · `vocab/` (VLM judge prompt 등) |
| `/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/` | 학습 코퍼스 (train.md §5) |
| `/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v5f_r10m` · `_v5f_all` | v6 의 원본 세대 — **읽기 전용** |
| `/data1/cympyc1785/data/DynPose-LBM/tagtext_r10m/` | tag LLM 문장 정본 (train+test) |
| `/data1/cympyc1785/data/DynPose-LBM/{et,gendop,clatr}_dynpose_v6*` | baseline·CLaTr 학습/평가 데이터 |
| `/data1/cympyc1785/data/DynPose-100K/eval_data/recon_and_seg/<video>/` | 원 영상·recon·SAM3 mask |
| `/data1/cympyc1785/data/worldtraj` | **절대 건드리지 않는다** |
| `/data1/cympyc1785/pipeline/` | 외부 파이프라인 (GenDoP fork · cotracker3 · …) |

### 7.3 env (`/data1/cympyc1785/miniconda3/envs/<env>/bin/python`)

| env | 쓰는 곳 |
|---|---|
| `latentcam` | 학습 · eval_testset · umT5 캐시 · tagclatr |
| `vista4d` | 채점 (r878 · box_sif · subject_inview · ESDF) |
| `GenDoP` | GenDoP 학습·추론 · native_captions (tag) |
| `dynamicverse` | CoTracker3 |
| `sam3` · `vllm` | SAM3 분할 · Qwen3-VL / Qwen3 LLM 서버 (필요할 때만 띄우고 내린다) |

### 7.4 GPU · 자원

- 허용 GPU = `tmp/gpuq/allowed` (현재 `012345`). 긴 학습 0~3, 4·5 는 짧은 일. 6·7 금지.
- gpuq: `queue.jsonl` 에 한 줄 덧붙이면 배정기 (`dispatch.py`) 가 빈 GPU 에 올린다. 완료 표시 `done/<id>` (내용 = rc). 일시정지 = gpus "" + `gpus_paused`.
- 파일 수 한도 5,000 만 (project 1002, `lfs quota -p 1002`) — 새 대량 산출 전에 확인. 용량 남은 800 GB / 여유 100 만 파일 아래면 경고.

### 7.5 자주 밟는 지뢰

| 지뢰 | 회피 |
|---|---|
| `tmp/` 전체 grep · find | 수백만 파일이라 2 분 넘게 걸린다 — 경로를 좁히거나 `camera_generation/` 만 |
| v6 da3 의 prompts 등이 v5f 로 가는 symlink | 새 파일은 새 이름 (실파일) 으로. 덮어쓰면 원본이 바뀐다 (`os.path.islink` 확인) |
| E.T. 데이터 dir 의 하위 폴더 symlink | 새 판은 실폴더 + hardlink 로 만든다 (R1034) |
| config 키 추가 누락 | 새 hydra 키는 `main/conf/config.yaml` 에 기본값부터 |
| V 없는 arm 에 조건 kwargs 전달 누락 | train/eval 의 모델 kwargs 블록이 `if _vld > 0:` 안에 있으면 안 된다 (R1035 pts) |
| pkill -f 패턴 | 금지 — screen quit 또는 정확한 pid |
| 채점 job 의존 누락 | 새 세트 (rcx2 등) 는 vlmcap 같은 앞 단계 산출을 먼저 확인, 감시자도 같이 건다 |
| OOM 재시도 | gpuq 가 3 회 자동 재시도, 그래도 실패면 `mem_gb` 올려 새 id |
