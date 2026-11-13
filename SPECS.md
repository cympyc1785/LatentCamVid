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
