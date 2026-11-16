# Changelog (데이터 구축 파이프라인)

All notable changes to 데이터 구축 파이프라인 (카메라 뱅크 굽기 · Blender GT 렌더 · 캡션).
Follows [Keep a Changelog](https://keepachangelog.com/).

이 파일은 2026-09-20 에 시작했다. 2026-09-23 (R7) 이전에는 이 트리가
`camera_generation/models/Planner/CinemaTraj/` 에 있었다 — 그때의 이력은
`git log --follow -- camera_generation/dataset` 이 원본이다.

## [Unreleased]

### Added

- **코퍼스 통계 집계** (`eval/corpus_stats.py`) — "논문 표에 뭐라고 적나" 를 한 번에 낸다:
  split 별 세그먼트 · 고유 영상 · preset 어휘 · subject(anchor_label) 종류 · aim(look_at/free) ·
  track 비율 · hole_fraction/subject_visible_frac/subject_area_med 분위수. 출처는 코퍼스의
  `dynpose/<video>/da3/prompts.json` 과 `seg_list_*.txt` 라 **학습이 실제로 본 것**을 센다.
  `.claude/dataset_v1_vs_v5f.md` 가 손으로 낸 수치(v5f_all noroll train 54,950 / 9,201 영상)를
  그대로 재현한다. `--corpus`/`--split_prefix`/`--sides` 로 v5f50k·roll 포함 split 에도 쓴다.

### Changed

- **`eval/corpus_stats.py` 에 preset 전수 출력·소스 분해 추가** — 옵션 둘뿐이고 기본값은
  기존 동작 그대로다. `--preset_top N` (기본 15, **0 이면 preset 전체**) 로 상위 15 종만 찍던
  것을 전수로 넓히고, `--group_video_prefix PREFIX` 로 각 split 을 영상 이름 접두사 유무로
  쪼개 추가 집계한다 (v6+TRUMANS 합본 `latentcam_dynpose_v6_full` 의 `tru_` 분해용).
  **`preset_class()` / `is_static_preset()`** 로 preset 을 free-moving / subject-centric 으로 묶어
  같이 찍는다. 판정은 **`lbm/preset_groups.is_object_centric` 에 위임**한다 (단일 출처 —
  사용자 11-03 "진짜 subject 위치가 영향을 주는지를 기준으로" · "B 도 free-moving").
  v6_full 합: free-moving 25 종 28,845 (40.08%) / subject-centric 51 종 43,119 (59.92%),
  후자는 look_at 32 종 35,212 + 비-look_at 19 종 7,907 로 갈린다. 출력은 `STATIC_PRESETS` 4 종
  (4,573)을 먼저 뗀 **상호배타 3분류** — static 4 종 4,573 (6.35%) / free-moving 24 종 27,670
  (38.45%) / subject-centric 48 종 39,721 (55.20%) — 로 찍고, static 을 녹인 2분류를 괄호에 같이 둔다.
  (초판은 `presets.py` 의 `aim` 으로 갈라 `track_pedestal_up_dolly_in` 류 19 종 7,907 세그를
  free-moving 으로 잘못 넣었다 — 기존 분류기를 grep 하지 않은 탓이고, 같은 커밋에서 정정했다.)
  실측: v6_full train+test 71,964 세그 / 영상 11,329 / **preset 76 종**
  (v6 60,633 + TRUMANS 11,331), `lbm/presets.py` 정의 81 종 중 `roll_left`·`roll_right`·
  `s_curve`·`static_zoom_in`·`pan_right_zoom_out` 5 종은 구워지지 않았다.

- **목표 shot scale 사다리** (R289) — `fit_hole_ladder.py --shot_class_presets/--shot_class_edges/--shot_class_steps`: in/out 계열을 시작 shot (면적 경계 0.02/0.08/0.25/0.5 의 5 칸) 에서 1..N 단 타이트/넓은 칸마다 변이 하나씩 (목표 = 칸의 기하 중심 면적, 끝 프레임), variant_id `…__shotcls<칸>`, 행에 `shot_target_class`. `emit_bank` 이 그 키를 canonical 에 싣고, `build_bank_captions.motion_of` 가 'ending on a <shot>' 을 붙인다. 전부 기본 off. v5 config 에 켬.
- **`fit/bank/route_presets.py --pool_offset`** (R287) — 섞은 preset 풀의 앞 K 개를 건너뛴다. 기본 0. `configs/bank/d344_v3_2_extra.json` = Dataset-v3-2 추가분 (v3 anchor ∩ 연속성 필터, 풀 13~18번째, v3 fit 기준).
- **`eval/pred_collision_rate.py`** (R286) — 예측 카메라 궤적 충돌률. eval 산출 (`<eval_dir>/test/*_transforms_{pred,ref}.json`, scene world GL c2w) 에 뱅크 collision 게이트와 같은 `lbm.gates.behind_profile` (depth shell, margin 0.02·S, min_zcam 0.02·S, time_match) 를 건다. GT 도 같이 잼 (좌표 검증용). 출력 per_entry.csv · summary.json.
- **`fit/bank/fit_hole_ladder.py --shot_signed`** (R283) — shot scale 을 방향 있게: `--shot_in_presets` (dolly_in·push_in) 는 log(면적비), `--shot_out_presets` (dolly_out·pull_out) 는 −log 만 예산으로 센다. 반대 방향으로 `--shot_dir_tol` (기본 log 1.25) 넘게 변하면 넘침 (binding `shot_dir`). |log| 는 dolly_in 인데 면적이 줄어도 목표 도달로 쳤다. 기본 off. v5 config 에 켬.
- **`fit/bank/route_presets.py` subject 연속성 필터·배분** (R280) — `--anchor_gap_max` / `--anchor_edge_gap` / `--anchor_occl_max` (dyn 노드 SAM3 track 의 가운데 연속 결측·처음끝 결측·가림 비율로 anchor 후보 제외, `--anchor_seg_root`), `--pair_always` (subject 2 개면 움직임 무관 2x2), `--free_fill_when_empty` (subject 0 이면 운반자 노드에 free-moving 만 target 개). `sample_camera_bank.plan_variants` 가 route JSON 의 `pair_always` / `free_only` 를 읽는다. 전부 기본 off. v5 config route 에 켬, Dataset-v5 목록 `tmp/r279/v5_list_mid5_edge0_occl.txt` (16,384편).
- **`fit/bank/fit_hole_ladder.py --framing_metric onscreen`** (R275) — 프레이밍 게이트가 `subject_in_frame` (중심이 중앙 박스) 대신 `subject_onscreen_frac` (렌더 subject 면적 ≥ 0.2% 인 프레임 비율, `sample_camera_bank` stats 신설) 을 본다. 기본 in_frame (예전과 동일). `configs/bank/v5_dynpose_obbtrim.json` fit 을 R273 preset 별 지표 + onscreen ≥ 0.8 (track_ aim=free) 로.
- **`fit/bank/fit_hole_ladder.py` preset 별 지표** (R273) — `--shot_ladder_by_preset` + `--hole_presets` (hole 사다리) / `--motion_presets` (이동량·각도 사다리) / 나머지 shot scale (`--shot_ladder`). `--max_area_end` / `--max_area_end_presets` (dolly_in·push_in 끝 면적 상한, binding `shot_ceiling`). `--min_subject_in_frame_presets` (프레이밍 하한을 정규식 preset 에만). 전부 기본 off. 파일럿 config `configs/bank/r273_preset_metric.json`.
- **`viz/viz_obb_compare.py --videos ... --grid N [--tile_note json]`** (R271) — graph 하나로 여러 영상을 N×N 격자에 (anchor 1·2순위 OBB), 칸 제목에 메모.
- **`configs/bank/v5_dynpose_obbtrim.json`** (Dataset-v5) — v3 풀 그대로, graph 만 d182 인자 + `--obb_trim_quantile 0.02` + `--prefer_person_label`, fit 은 면적 하한 0.02. 출력 루트 `out_dynpose_v5` (v3 불변).
- **`fit/graph/build_scene_graph.py --tracker_ref_area_frac` / `--tracker_accumulate`** (R267) — `--tracker_dir` 위치의 기준을 첫 프레임 대신 ① 마스크 면적이 최대의 이 배 이상인 프레임들 (중심 = 각 기준 프레임 OBB 중심 + 변위차 의 축별 중앙값, extent 도 그 프레임들 중앙값) 또는 ② 변위로 보정한 물체 좌표계에서 전 프레임 마스크 점을 누적해 OBB 한 번 (yaw 고정). 첫 프레임에 일부만 보이면 상자가 커지지 않던 것 대책. 기본 0 / off.
- **`viz/viz_obb_compare.py`** (R267) — 같은 영상의 graph 여럿을 열로 나란히, route 가 고른 anchor 1·2순위 OBB 만 소스 프레임에 그린다.
- **`fit/graph/build_scene_graph.py --tracker_dir` / `--tracker_min_pairs`** (R265) — dyn 노드의 `track.center_smooth`·`center_drift_u`·`path_len_u` 를 CoTracker 궤적 (`<dir>/<video>__<id>.npz`, 첫 프레임 OBB 중심 + 누적 변위) 으로 바꾼다. 일부만 보여 OBB 중심이 떠돌던 정지 subject 가 `track_*` 로 라우팅되던 것 대책. `moving` 은 안 바꾼다 (D128). 궤적이 끊기거나 파일이 없으면 OBB 그대로 + `center_source` 기록. 기본 None = 끔. 파일럿 config `configs/bank/r265_tracker.json`.
- **`viz/viz_tracker_vs_obb.py`** (R261) — CoTracker subject 궤적 vs scene graph OBB 중심을 소스 영상 위에 그린다 (anchor 별 타일). `--cases` 없으면 track.py 결과에서 자동 선택 (OBB moving→tracker static · 둘 다 moving · 끊김).
- **`fit/graph/build_scene_graph.py --obb_trim_quantile`** (R264) — OBB 를 맞추기 전 프레임별로 수평 주축 2개 + 중력축의 백분위 양끝 점을 버린다 (depth 경계에서 시선 방향으로 늘어진 꼬리가 기존 필터를 일부 통과해 minAreaRect 를 부풀리던 것). 기본 0 = 끔. c619a48a 양끝 2% 에서 extent 0.68~0.93 배. 파일럿 config `configs/bank/r264_obbtrim.json` (출력 tmp/r264/out_dynpose, v3 graph 불변).
- **`viz/render_bank_videos.py --draw_obb`** (R264) — anchor 의 scene graph OBB (그 프레임 위치·yaw) 를 렌더 카메라로 투영해 노랑으로 그린다. 기본 off.
- **`fit/bank/fit_hole_ladder.py --min_area_end` / `--min_area_end_presets`** (R263) — pull_out 계열 subject 면적 하한. 정규식(기본 `pull_out|dolly_out`)에 맞는 변이는 끝 프레임 subject 면적 < 값 을 넘침(binding `shot_floor`)으로 보고 손잡이를 줄인다. 시작부터 아래면 하한에서도 못 넘어 clamped_low 로 남는다 (= reject). 기본 0 = 끔 (예전과 동일). `sample_camera_bank` stats 에 `subject_area_last` 추가. 파일럿 config `configs/bank/r263_areafloor.json`, `r263p_vista_{before,after}.json` (parkour).
- **`exec/prepare_et_d200.py`** (R258) — Dataset-v1 s91 → E.T.(DIRECTOR) et-data (`et_dynpose_d200_s91`: traj KITTI c2w · char · caption · CLIP seq 심링크 · cam_segments · intrinsics · split) + 표준화 통계 `DIRECTOR/configs/dataset/standardization/d200s91.yaml`. 좌표 = char0 원점 · y-up (W=diag(1,-1,-1)). train 46,277 / test 5,144. E.T. 대조군 학습 세팅용 (학습은 아직 안 함).

- **`fit/corpus/build_dataset_v4.py`** (R246) — Dataset-v4 = v1 + CoTracker3 subject 궤적. `--stage link,track,lists,report`: v1 파일은 symlink, `target_track.npz` · `subject_motion.npz` (moving_v1/v2, frame_valid, trk_path) · seg list (track 계열 중 moving_v2=False anchor 변이 제외) 만 새로 쓴다. v1 은 건드리지 않음.

- **`fit/bank/export_target_track.py --bbox_seg_root [--only_bbox]`** (R243) — 같은 키 순서로 `<scene>/da3/subject_bbox.npz` (SAM3 instance 메타의 프레임별 box_xyxy, node.track_id 매칭, 정규화 [cx,cy,w,h] + frame_valid). d200 10,169 씬 내보냄 (frame_valid 평균 0.945).

- **`eval/eval_subject_in_frame.py --entries <file>`** (R237) — entry 이름 목록으로 부분집합만 렌더 (예: aim == look_at). 씬 필터 뒤·샤딩 전에 거르고 entry 가 없는 씬은 열지 않는다. 기본 None = 전량 (기존 동작).

- **`make_holdout_split.py --list_prefix`** (기본 `dynpose` = 예전 파일명) — 다른 코퍼스의 holdout/val 목록이 같은 N 으로 `configs/dynpose_*_scenes_N.txt` 를 덮지 않게 (R210, Dataset-v3 는 `dsv3`).

- **시작 카메라 캡션 절 + preset 당 1개 export (2026-09-29, R89/D296).** `build_bank_captions.py --start_clause` 가 변이의
  `start_cand` (방위 front/back/left/right x 고도 low/mid/high x shot close/medium/wide) 를 "Starting {in front of|behind|
  to the left of|to the right of} {target} at {a low angle|eye level|a high angle} in {a close-up|a medium shot|a wide shot},
  the camera ..." 로 문장 머리에 붙이고 `caption.start` 에 라벨을 남긴다 (front = 피사체→소스 frame0 방향).
  `vista4d_bank_to_dl3dv.py --one_per_preset SEED` 는 (anchor, preset) 당 수렴한 변이 하나를 무작위로 남긴다.
  둘 다 기본 off = 기존과 비트 동일. 뱅크 config `configs/bank/d296_vista_startpose_objcentric.json`
  (D215 object-centric route + D259 36칸 격자 + R62 확정 게이트 + `--start_screen filter`).

- **`run_video_filter.py --manual_keep FILE` (2026-09-28, R70).** judge 에서 목록의 scene 을 강제 keep (자동 사유는
  `auto_reasons` 로 보존, `manual_keep: true`). 안 주면 기존과 동일. `out_filter/d282_dynpose100k/manual_keep.txt` 2편 →
  v2 통과 3,133.
- **`run_video_filter.py --stage reel --pass_list FILE` (2026-09-28, R71).** overlay/plain reel 아래 2행 통과 8편을 목록으로
  고정 (keep=False 가 섞이면 assert). 산출물 이름에 `_picked`. manual_keep 3편 → v2 통과 3,134.
- **`run_video_filter.py --judge v3` (2026-09-28, R72).** v2 에서 `subject_too_small` · `blurry` 를 탈락 사유에서 뺀 판정
  (`*_v3.*` 파일, v1/v2 보존). manual_keep 13편(사용자 reel 선택) 포함 D282 전량 통과 3,631행 / 3,628 id.
- **`run_video_filter.py --stage subject49` + `--judge v4` (2026-09-28, R76).** judge 통과 영상의 main 동적 subject
  (VLM 명사와 label 이 맞는 graph 노드, 없으면 max_area_frac 최대)를 recon seg_instances **49 프레임 전량**으로 재어
  `subject49.jsonl` (vis_frac / gap_frames / edge_frac / occl_frac). v4 = v3 + `subject_not_always_visible`(<0.9)
  `subject_gap`(>2) `subject_edge_cut`(>0.3) `subject_occluded`(>0.2), graph 없는 영상은 `no_subject49`. D282: v3 3,631 -> v4 938.
- **`run_video_filter.py --judge v5` + `subject49 --s49_scope all` (2026-09-28, R82).** 부분집합의 부분집합이 아니라 **전량**
  판정: VLM(v3 규칙) + SAM3 9프레임 중 면적 상한·main 모호·인스턴스 없음만 + 49 프레임 subject 검사(v4 임계). 9 프레임
  too_small/body_part/lost/cut_edge 는 49 프레임 검사로 대체. D282 전량 통과 1,036 (v1 9,396 과 겹침 986).

- **`run_video_filter.py --judge v2` (2026-09-28, R69).** 판정만 다시 (VLM/SAM3 재호출 없음), 산출물은 `judge_v2.jsonl`
  `pass_v2.csv` `fail_v2.csv` `summary_v2.json` `reels_v2/` — 기존 v1 리스트 보존. 바뀐 점: main 점수 = 전 K 프레임
  평균 면적(지나가는 인스턴스 오선택 방지), 면적 상한 0.45/0.70 -> 0.25/0.50, 신규 `large_subject_cut_edge`
  (면적 med>0.10 인데 한 변이라도 닿는 프레임>50%), `synthetic` 은 탈락 사유에서 제외. 기본 `--judge v1` 은 비트 동일
  (1,500편 표본 재판정 불일치 0). D282 전량: 통과 9,396 -> 3,132.

- **`run_video_filter.py --stage reel --reel_mode overlay` (2026-09-28, R68).** 4x4 한 장 — 위 2행 SAM3 기하 게이트
  탈락 8편(사유별 고르게), 아래 2행 통과 8편, main subject 마스크 초록 / 나머지 인스턴스 빨강 overlay.
  SAM3 가 추적한 K 프레임만 재생한다. 기본 `--reel_mode groups` 는 기존 사유별 reel 그대로.
  `--reel_mode plain` 은 같은 표본(같은 seed)을 마스크 없이 원본 49프레임 10fps 로.
  `--fail_rows vlm_sam3` 면 1행 = VLM 사유로만 탈락 4, 2행 = SAM3 기하로만 탈락 4 (사유 순서 seed 별 셔플). 기본 `sam3` 는 기존 표본 그대로.

- **R62 — 시작 후보에 소스 카메라 + 국소 지면 게이트 + 시작 판정 시트 (2026-09-27).**
  `sample_camera_bank.py --start_include_source` (격자 앞에 소스 frame0 카메라 후보 `source`),
  `fit_hole_ladder.py --min_local_ground U` (`--start_screen` 판정에 **국소** 지면: 수평 반경 안 정적 점 대비 높이
  `lbm.gates.local_ground_height`, 관측 없으면 nan=판정 안 함; G6 전역 평면은 경사면에서 못 잡는다),
  `viz/render_start_screen.py` (후보별 frame 0 렌더 + OK/X 사유 contact sheet). 모두 기본 off.
  결과: snowboard 35/37 (right_low_close/medium = 국소 지면 -0.010/-0.006 아래), golf 25/37.
- **R62 — `fit_hole_ladder.py --start_screen {off,only,filter}` (2026-09-27).** 시작 pose(격자 후보)의 **frame 0
  카메라만** fit 과 같은 게이트(물리 G1/G5/G6/G7 + 가림 + 프레이밍)로 한 번 판정해 `<bank_dir>/start_screen.csv`
  (ok/reason + 측정값)에 쓴다. `only` = 판정만(fit 안 함), `filter` = 탈락한 시작 pose 는 fit 을 건너뜀. 기본 off.
  pilot config `r62ts_*`/`r62ds_*`. 결과: snowboard 36/36, golf 24/36 (탈락 12 전부 low 고도 ground).
- **R62 — `viz/render_bank_videos.py --label_start_status` (2026-09-27).** 타일 제목을 시작 pose 격자 이름
  (variant_id 꼬리, 예 `right_low_close`) + 판정(`OK` / `X <사유>`)으로 바꾼다. 미리보기가 막힌 행도 그려서 생기던 혼동 방지. 기본 off.
  `clamped_low*` 행(손잡이 바닥에서도 게이트 미통과)도 X 로 표시하고 사유는 binding 열 (`X clamped(occlusion)`).
- **R62 — `fit_hole_ladder.py --obb_skip_flat R` (+ `--obb_skip_flat_min_extent`, 2026-09-27).** 높이 < R x 수평 최대
  extent 이고 수평 extent >= min(기본 1.0 u) 인 노드(지면으로 분할된 노드)를 G5 OBB 게이트·소스 OBB floor 에서 뺀다
  (`lbm.gates.obb_gate_nodes`). 기본 0 = 기존 동작. golf `dyn_0 "golf"`(2.34x1.76x0.11 u 코스 판)가 dolly 35/36 을
  막던 것 수정. 2차 pilot config `r62t2_*` / `r62d2_*` (셸 게이트 복구 + `--obb_skip_flat 0.1`).
- **R62 — Vista start-pose 36 pilot config (2026-09-27).** `configs/bank/r62t_vista_snowboard_man_track.json`
  (d260t 상속, anchor man=dyn_0, track_look_at, fit `--gate_static`) · `r62d_vista_golf_man_dolly_in.json`
  (d260 상속, anchor man=dyn_1, dolly_in_look_at, route→emit). 36 = `--start_grid front` 4방위 x 3고도 x 3 shot scale.
- **R22 — TRUMANS board clip 이름 해석 (2026-09-27).** `scene_graph/gt_trumans.board_folder` 가
  `tru_<rec8>_cNN_fNNNNN_kNNN_pN` + 접미사 없는 `<uuid>/` 폴더를 해석하고, `resolve_dirs` 와
  `fit/convert/bank_to_blender_poses.chunk_paths` 가 이 분기를 먼저 탄다. 옛 `a<NN>_<suffix>` 규약은 그대로.
  없으면 graph(assert)·mesh(chunk_paths) 가 board clip 3,440편 전부 실패했다. smoke 1편 graph+mesh OK.
- **D284 — `dynpose_ingest.py --stage metadata --keep_metadata` (2026-09-25, R52).** 기존 metadata.csv 행을 vlm_nouns 보다 먼저 유지한다. 확장 배치에서 nouns 를 새 shard 배정으로 다시 돌리면 이미 SAM3 까지 구운 구 편이 다른 shard 파일에 중복 record 로 들어가고 뒤 파일이 이겨서 구 편 명사가 seg_instances 와 어긋나는 것을 막는다. 플래그 없으면 기존 동작 그대로. dry-run: LBM 875 + 유지 9,471 = 10,346.
- **D284 — DynPose 확장 ingest: `dynpose_ingest.py --scene_list` (2026-09-25, R52).** D282 필터 pass.csv 의 uuid 만
  처리 (9,396 → 신규 7,168, 기존 recon 2,228 skip). 사용자 지시로 GPU 0,3,6,7.
  - **fix `recon_done`**: dynmask 단계가 남기는 `dynamic_mask/from_seg.json` 까지 세서 파일 수 50 ≠ 49 가 되어
    완료된 recon 2,218편을 미완료로 봤다 — 그 폴더들은 **DynPose-LBM 원본으로의 symlink** 라 재계산하면 d200
    코퍼스를 덮어쓴다. 프레임 파일만 센다.
  - launch GPU 가드가 옛 규칙(0~4) 이었다 → 기본 `0123` + `INGEST_GPU_ALLOW` 로 명시적 예외 (run_bank 의
    `BANK_GPU_ALLOW` 와 같은 통로).
- **D282 — 소스 영상 필터 `exec/run_video_filter.py` (2026-09-24, R49~R52).** VLM(Qwen3-VL, 영상 전체 fps 2,
  구조화 JSON + `main_subject.noun`) + SAM3(VLM noun 으로 영상 전체 균등 9프레임 추적, 인스턴스 마스크
  320x180 bitpack 저장) → `judge`(VLM=시점/셀피/자막/컷/합성, SAM3=main 면적·마주보는 두 변 접촉·지속·
  경쟁 인스턴스; main = 면적 중앙값 x 지속 x 중앙성) → `pass.csv`/`fail.csv`(사유 코드 전부) → 4x4 reel.
  임계는 `TH` 1차값 (손라벨로 보정 예정). 30편 스모크: 6 통과, VLM overlay 13/30 — 육안 확인 결과 대부분
  실제 방송 로고·워터마크(D264 G3 가 놓친 작은 로고).
  **전량 결과 (2026-09-24 22:45, 43,782편)**: 1차 판정 11,161 통과 → PASS reel 16편 중 6편이 손만 나오는
  탁상/물체 클로즈업이라 `subject_is_object`·`hands_only` 두 사유를 추가(judge 만 재실행) → **9,396 통과
  (21.5%)**. 첫 사유 상위: overlay 9,387 / first_person 7,606 / selfie 5,177 / hands_only 3,401 /
  body_part_or_cut 2,762. 통과 중 기존 recon 있음 2,228, 신규 7,168.

### Changed

- **`scene_graph/lift.py radius_outlier_mask`** (R271) — 반경 안 이웃을 다 세지 않고 k번째 최근접 거리로 판정 (같은 결과: 합성 3종 + v3 49d40fd2 graph 노드 완전 일치). graph 1편 312 s → 67 s.
- **D283 — TRUMANS source 궤적 보간을 뱅크 target 과 같은 규약으로 (2026-09-24, 사용자 지시 "smooth_kf 적용하는거
  아니었나? translation, rotation 다 keyframe 6개").** `trumans_to_recon.py --source_kf_ease smooth_kf
  --source_pos_keyframes 6`: 회전 = keyframe 6 look-at + `decode/build_poses.smooth_kf_schedule`,
  위치 = `keyframe_follow_centers(6, cubic)`. 기본값은 옛 동작(smoothstep, 매 프레임 위치) — 옛 설정이
  저장된 poses 를 **max|Δ| 0.0** 으로 재현하는 것을 확인. 1d43e076 c01 k120 p0: jerk RMS 0.00437 → 0.00043,
  각가속 RMS 0.458 → 0.043°, frame0 동일. manifest `source_camera` 에 `kf_ease`/`pos_keyframes` 기록.
  `run_board_sources.py` 가 기본으로 넘긴다 — 이미 끝난 199 chunk 는 옛 보간 그대로다.

- **D281 — TRUMANS board source 렌더 RGB 32 → 16 spp (2026-09-24, 사용자 지시 "16 spp로 전면 교체").**
  `exec/run_board_sources.py --rgb_samples` 기본 16. 128 spp 기준 PSNR 42.3 → 39.6 dB (denoise 켬),
  RGB 133.7 → 103.6 s (단일 워커). 이미 렌더된 32 spp clip 은 manifest 로 재사용되어 그대로 남는다.

### Added

- **D279 — depth/index 도 animation render 1 job (2026-09-24, R40).** `viz/trumans_gt_render.py
  --passes depth,index --anim` (rgb `--anim` 과 같은 카메라 keyframe + File Output `{key}_#####_`).
  벤치(0ac97866 c17 k059, 단일 워커, GPU 6/7 — 사용자 허용): 프레임 루프 CPU 197.2 s → **39.4 s**,
  산출물 일치 (depth >1cm 또는 배경 불일치 0.001% px, index 0.000% px, 프레임 offset 0).
  `trumans_to_recon.py --rgb_anim` 경로가 쓴다. RGB 벤치(같은 clip, 128 spp 기준 PSNR):
  32 spp 133.7 s 42.3 dB / 16 spp 103.6 s 39.8 dB / bounces 4 107.0 s 36.5 dB / 480x270 56.2 s 33.7 dB.
- **D280 — `lbm/vlm.py VLMClient.chat(video=, video_fps=)` (2026-09-24, R41).** mp4 를 data URL
  `video_url` 로, fps 는 `mm_processor_kwargs`. vLLM 비디오 로더가 이미 fps 로 샘플하므로
  `do_sample_frames` 는 주지 않는다 (주면 원본 인덱스로 재샘플해 IndexError).

- **D278 — TRUMANS 렌더의 probe 도 Blender 상주 서버로 (2026-09-24, R38).** 사용자 지시 "바꿔줘".
  `trumans_scene_probe.py` 의 CLI 를 `build_parser()` 로 빼고(동작 동일), 서버에 `probe` 요청을
  추가해 같은 인자로 `main()` 을 in-process 실행한다. `trumans_to_recon.py --probe_server` 면
  probe(grid)/probe(verify) 가 recording 서버로 간다 — clip 당 Blender 기동 4 → 2회.
  grid probe JSON 이 새 Blender 판과 **전체 일치** (00add26c c01 k029, 576 후보), verify 7~10 → 5.1 s.
  `run_board_sources.py` 가 기본으로 넘긴다.

- **D277 — Blender raycast 상주 서버 + fitting 중 GT mesh 게이트 (2026-09-24, R37).** 사용자 지시
  "blender 서버 연결 만들어줘봐".
  - `fit/ingest/blender_raycast_server.py` (Blender 안에서 돈다) — recording `.blend` 를 1회 로드,
    사람 뺀 정적 삼각형으로 BVH 1그루(1.2~4.7 s), 클립별 `body_points` 조준점 캐시(`load_clip`),
    `profile` 은 frame_set 없이 BVH 광선만. localhost TCP JSON 한 줄 프로토콜. 연결마다 스레드 +
    요청 단위 잠금이라 같은 recording 의 여러 fit 프로세스가 동시에 쓴다. 유휴 600 s 면 종료.
  - `lbm/blender_raycast.py RaycastClient` — `tmp/blender_srv/<rec8>.json` 레지스트리로 recording 당
    서버 하나를 공유(없으면 fcntl 잠금 아래 띄운다). `blend_of` 는 `<uuid> - 副本/` 사본 폴더를 뺀다.
  - `eval/compare_mesh_gates.py --backend server` — 사후 Blender raycast 대조: **182씬 1,634 rung
    전체 일치 98.8%** (20씬 부분집합 100%), 4.9 ms/궤적. 남은 어긋남은 시선 근사(`--body_margin`)
    23+4, 바닥이 사람 무시 11+4. 격자판은 88.0% / 194 ms 였다.
  - `fit_hole_ladder.py --ray_gate server` (+ `--ray_min_{clearance,floor_drop,subject_dist,clear_frac}`)
    — approach 뒤·프레이밍 앞에 `wall/floor/subject/occluded` 게이트, 크기를 정하면
    `<gate>_limited`. 켰을 때만 `bank.csv` 에 `ray_*` 4열. 기본 off = 옛 동작.
  - `configs/bank/d277_trumans_raygate.json` — d273 + `--ray_gate server`. 0a761819_a02 스모크 OK
    (87.4 → 106.7 s): free_pedestal_up Δ0.7 이 벽 0.20 m 를 지키게 0.34 로 풀림(wall_limited).

- **D275 — targetless preset 은 shot scale 대신 이동량 사다리 (2026-09-24, R33).** 사용자 지시
  "static을 포함한 anchor가 의미가 없는 free-moving은 shot scale 적용을 안하는게". static 은 원래
  손잡이가 없어 사다리를 안 탄다(1단). `fit_hole_ladder.py --shot_exempt targetless
  --motion_ladder 0.20 0.35 0.60` — 캡션 `targetless` 플래그 preset(pan/tilt/roll/free_pedestal,
  pan_right_zoom_out)은 단 i 의 목표가 τ=motion_ladder[i] (회전은 ×60° = 12/21/36°). 물리 게이트는
  그대로 이분법, 프레이밍 게이트는 끔. variant_id 접두 `motion`, `ladder_metric` 열 `motion`.
  스모크 tilt_down 12.0/21.0/36.0° 정확, anchor preset knob 은 이전과 동일. d273 config 에 켬.
- **D276 — TRUMANS 렌더 2-job 분리 (2026-09-24, R34, 사용자 채택).** `trumans_to_recon.py --rgb_anim`:
  RGB 는 `--anim` 1 job(Cycles GPU), depth/index 는 별 job — 한 job 안에서 GPU↔CPU 가 번갈아
  바뀌어 persistent data 가 안 먹던 것을 없앤다. 같은 GPU·같은 시각 A/B **666.9 s → 343.8 s**,
  depth 비트 동일, rgb mean|Δ| 0.2~0.3/255. `run_board_sources.py` 가 기본으로 넘긴다.

- **D273 — preset 풀 라우팅 + LAMP 빈 조합 36종 + GT mesh 게이트 실험 (2026-09-24, R23~R27).**
  - `lbm/presets.py` `D273_PRESETS` — 46 → **82** 개. LAMP DSL 대비 빈 조합을 기존 `T.*` compose 로만
    채웠다: `orbit_right_pedestal_{up,down}`, `pedestal_up_dolly_{in,out}`, `pedestal_down_dolly_out`,
    `truck_{l,r}_pedestal_{up,down}`, `truck_{l,r}_dolly_{in,out}`, `crane_up_dolly_out`,
    `crane_down_dolly_in` + 전부의 `track_` 짝 (+ `track_orbit_left_pedestal_*`), `roll_{left,right}`
    (`ROTATION_ONLY_PRESETS` 등록), `free_pedestal_{up,down}` (free-moving 세로, 캡션 targetless).
    `configs/caption_presets.json` 에 36개 문구 추가 (기존 행 무변경). 사용자가 든 `push_in_arc_*`,
    `crane_down`, `track_dolly_in`, `track_push_in_arc_*` 는 **이미 있었고** 라우팅이 안 냈을 뿐이다.
  - `fit/bank/route_presets.py` — `--anchor_labels person` (anchor 라벨 제한), `--slot_plan pool`
    (슬롯 표 대신 preset 전량 70개 풀을 씬마다 섞어 씀, `track_` 은 `center_drift_u >
    --track_min_drift_u` anchor 만, 세로는 gravity 신뢰 시만), `--pool_size N`, `--free_moving pool`
    (pan/tilt/roll/free_pedestal). 기본값은 전부 옛 동작 — d266 route 출력 비트 동일 확인.
  - `configs/bank/d273_trumans_pool.json` — d271 을 extends, 위 route 인자 + `blend_gt_z_up` 을
    세로 신뢰 목록에. 스모크 1편 OK (75 s, `truck_right_dolly_out`·`crane_down`·free `tilt_down`).
  - `lbm/mesh_collision.py mesh_ray_profile` / `eval/compare_mesh_gates.py` (R27) — Blender raycast 의
    clearance / floor_drop / subject_dist / 시선을 mesh_grid(EDT) 로 재는 벡터판 + Blender 판정 대조기.

- **D272 — board 후보 시작 카메라로 TRUMANS source video (2026-09-23, R22 재계획).** 사용자 정정:
  요청은 "sweep66 후보 시작 카메라로 source video 를 만드는 것" 이었다 (D271 은 옛 source 위 뱅크라
  중단). 추가 지시 "같은 시간에 대해서 시작점이 같은 카메라 2개씩 다른 시작 카메라로 2x2".
  - `fit/ingest/trumans_to_recon.py --board_json/--board_chunk/--board_candidate/--board_slot/
    --exclude_presets` — 창 = board chunk 프레임, frame0 = board 후보 pose 그대로 (preset 만 흔든다).
    작업 파일 접미사가 `_aNN` 대신 `<chunk>_kNNN_pN` 이라 같은 chunk 병렬 실행이 안 겹친다.
    `synth_source_path(keep_start_z=True)` 는 board 모드에서만 — 바닥 클램프(0.25·h)가 board 의
    low-angle 후보를 +6.4 cm 들어올리던 것을 막는다. 인자를 안 주면 기존 action 모드 비트 동일.
  - `exec/run_board_sources.py --stage plan|render|report` — chunk 마다 시작점 2개(반경 또는 방위
    ≥60° 차이) x 시작점당 움직이는 preset 2개(`hold` 제외). EEVEE 는 EGL 이라
    `CUDA_VISIBLE_DEVICES` 를 무시해(실측: GPU 2 지정 → GPU 0 에 뜸) RGB 를 Cycles 32 spp 로 렌더.

- **D271 — TRUMANS 737 clip 전량 구축 배선 (2026-09-23, R22).** 사용자 승인 계획: D266T gate
  (bank = elev + framing≥0.6, 충돌·가림은 mesh raycast 사후) + raycast 통과 사다리 칸 **전부** +
  GPU 3 + Qwen3-VL 캡션 단독 코퍼스.
  - `configs/bank/d271_trumans_full.json` — d266 을 `extends`, 앞단 graph/cloud(legacy
    `run_trumans_d132_shard.sh:94-110` 인자 글자 그대로, 마커 `.graph_s115`/`.cloud_s115`)
    + mesh 를 드라이버 안으로. 뱅크 폴더는 `hole_bank_d266T` 그대로라 기존 190 편은 SKIP.
  - `exec/run_bank.py` — `mesh` 단계(`build_trumans_mesh_grid.py`) 추가. config 에 키가 없으면
    건너뛰므로 기존 세대 동작 그대로.
  - `exec/run_raycast.py` — `tmp/scripts/d266/run_raycast.py` 승격 (R7 이전 경로 두 곳 수리).
    산출물은 뱅크 옆 `<out>/<video>/raycast_d266T/`, 전량 기각은 `none.json`.
  - `fit/convert/vista4d_bank_to_dl3dv.py --raycast_name` — `filter_variants` ④ 축:
    `selection.json` 의 `raycast.audit` 에서 `passed` 인 variant_id 만. 기존 d266 selection
    188 씬으로 대조해 1,080 통과 (조사 보고서 수치와 일치). 기본 None = 비트 동일.
    `exec/run_corpus_export.py --raycast_name` 이 그대로 넘긴다.
- **`USAGE.md` 신설 + `pipeline.md` 전면 재작성 (R9, 2026-09-23).** R6(재분류)·R7(트리 이동)
  으로 문서의 경로가 통째로 낡아 있었다 — 옛 `pipeline.md` 446줄의 **파일 참조 40건 중 36건이
  이제 존재하지 않는 경로**였다 (기계적 스윕: 백틱 참조 추출 → `path.exists` → 없으면 `git
  ls-files` 에서 basename 역추적). 패치가 아니라 재작성이 맞다는 판단 근거가 이 36/40 이다.
  - `pipeline.md` 는 **Part A(dynpose/vista: 소스 영상 있음) / Part B(TRUMANS: `.blend` 에서
    GT 를 만든다)** 로 갈랐다. A0~A11 이 `graph → cloud → route → tau → fit → emit`
    (`exec/run_bank.py`) 과 `desc → merge_desc → captions → export → verify`
    (`exec/run_corpus_export.py`), B0~B7 이 D266 의 세 갈래 차이다. 세대 표기는 D185/D266 기준.
  - `USAGE.md` 는 **갈래별 USAGE 로 보내는 허브**다 (`exec/` `fit/` `eval/` `viz/`).
    하드 규칙(cwd 역산 · GPU 0~3 · `/tmp` 금지 · env 절대경로 7종 · vLLM 온디맨드 ·
    세대는 스크립트가 아니라 config 한 장) + 자주 치는 명령 + 산출물 규약 + 지뢰 10행.
  - **두 문서의 `file:line` 을 전부 실제 줄을 열어 확인했고 6건이 낡아 있었다** — 옛 문서에서
    물려받은 참조를 그대로 믿었으면 조용히 틀렸을 것들이다:
    `route_presets.py:82 → :162` (82는 `GRID_TRACK_BONUS_SLOTS`),
    `sample_camera_bank.py:144-151 → anchor_nodes :245` / `if node_ids: :256`
    (144-151은 fallback tier 설명 docstring),
    `fit_hole_ladder.py:791,868 → plan_tier :834-837` · 진단 `:924`,
    `extract_nouns_vlm.py:215-229 → json.dump :233` (215-229는 print 문),
    `scene_graph/io.py:101 → :106` (`seg_static_root` 기본값),
    `build_bank_captions.py:221 → normalize_label :243`.
    **R8 이 고친 것과 같은 실패 양식이다** — 참조가 코드와 같이 안 움직인다.
  - 초고의 CLI 예시 2건이 `--help` 대조에서 **틀린 것으로 드러나 고쳤다**:
    `run_bank.py --bank_dir` 는 없는 플래그(출력 위치는 config 의 `"bank_dir"` 키),
    `rebake_scenes.py --config` 도 없는 플래그(`--graph_config` + 콤마 구분 `--bank_configs`
    두 개이고 `--stage` 는 뱅크 단계 이름이 아니라 `graph|bank|all`). 문서에 쓴 플래그 64개를
    트리 전체 `add_argument` 집합과 대조해 미정의 0건까지 확인했다
    (유일한 예외 `--cycles` 는 "만들지 말 것" 이라는 금지 문구다).
  - `lbm/cloud.py` 가 렌더러를 **Vista4D 트리 `sys.path` 주입으로 빌려 쓴다**는 것을 명시했다
    (`:28 VISTA4D_ROOT_DEFAULT` → `../../video_generation/models/Vista4D`, `:35 import_vista4d`).
    Vista4D 가 옮겨가면 cloud 단계가 먼저 죽는데 import 문이 아니라 경로 주입이라 안 보인다.
- **shot scale 사다리 `--ladder_metric shot_scale` + 프레이밍 게이트 `--min_subject_in_frame`
  (D266, 2026-09-23).** 사용자 지시 "trumans를 collision gate, occlusion을 ray cast로 바꿔주고
  hole gate는 안쓰고 subject의 shot scale을 기준으로 pilot 돌려줘봐". TRUMANS 는 씬이 `.blend`
  로 있어 mesh raycast 가 가능한 유일한 코퍼스인데, d207 뱅크 829행에서 binding 이
  `collision 371 (44.8%)` 로 **depth shell 근사가 카메라 크기의 절반을 혼자 정하고 있었다**.
  충돌·가림 판정을 뱅크에서 빼고 `bank_to_blender_poses.py --raycast` 로 옮기면 사다리의 크기
  축이 비므로, `solve_knob` 의 예산 수량을 hole 대신 **subject 화면면적 배율의 로그 절대값**
  `|log(subject_area_med / area_static)|` 로 갈아끼운다 (Δ 0.2/0.4/0.7 ≈ ×1.22/×1.49/×2.0).
  - 로그 비율인 이유: ① push_in(면적↑)·pull_out(면적↓) 양쪽에서 손잡이에 대해 0 부터
    단조증가라 이분법이 성립한다 (생면적 목표는 방향마다 부등호가 뒤집힌다), ② anchor 크기에
    불변이라 사람 하나와 방 하나가 같은 Δ 를 같은 뜻으로 쓴다.
  - **렌더가 안 는다.** 면적은 이분법용 싼 경로(`render_metrics`, `metric_only=True`)가 이미
    돌려준다 — `set_subject` 는 무조건 불린다. 비싼 2-pass 실루엣이 필요한 건 가림
    (`subject_visible_frac`) 뿐이라 `--min_subject_visible 0` 으로 가림 게이트를 꺼도 shot
    scale 측정은 살아 있다.
  - `--min_subject_in_frame` 은 **예산 앞**에 놓인 프레이밍 하한이다 (가림이 아니다). 충돌·
    가림을 다 빼면 손잡이를 위에서 막는 게 예산 하나뿐이라 subject 가 화면 밖으로 나가는
    크기가 통과한다 — d207 실측 `subject_area_end` p10 = 0.0000.
  - `--tau_knob_max` 로 손잡이 상한을 낮출 수 있다 (기본 0 = 안 건드림). shot scale 이 안
    변하는 preset(orbit/truck/pan)이 예산에 영원히 안 닿아 `unreached` 로 기본 3.0 까지
    벌어지는 것을 막는다.
  - `binding` 토큰은 `hole` 로 **유지**한다 — `emit_bank` / `route_presets` /
    `probe_tau_divisor` 가 그 문자열을 읽는다. 대신 `ladder_metric` / `area_static` /
    `shot_dev` 열과 `bank.json` 키가 새로 붙고, `variant_id` 가 `__shot0.4` 접미사를 쓴다.
  - 세 플래그 전부 기본값이 기존 동작과 **비트 단위로 같다** (`hole` / `0.0` / `0.0`).
  - 설정: `configs/bank/d266_trumans_shotscale.json` (d207 과 **fit 블록만** 다르다).

- **시작 pose 격자 `--start_grid front` (D259, 2026-09-22).** 여태 모든 뱅크는 시작 pose 가
  **소스 frame 0 카메라**였다 (`--start_mode source_frame0`). 사용자가 "vista 데이터 활용해서
  첫 카메라도 trumans처럼 샘플링해서 사용" 을 요청해, 시작 pose 자체를 피사체 주위 격자에서
  고르는 경로를 넣었다. `lbm/candidates.build_pool_front` 가 **방위 4**(front/left/right/back)
  × **elevation 3**(OBB 높이의 -0.5/0/+0.5 배) × **거리 3**(close/medium/wide) = **36 후보**를
  중력(GeoCalib) G 프레임에서 만든다. 정면은 OBB yaw 가 아니라 `피사체 중심 -> 소스 frame0
  카메라` 방향이다 — OBB yaw 는 180° 대칭이라 앞뒤를 못 가르고, 사용자의 "source 첫 카메라를
  정면이라고 가정"이 그 모호성을 푼다. 거리 축은 **`subject_in_frame` 이 아니라
  `subject_pixel_coverage`** 로 풀었다: 그 지표는 실루엣 centroid 가 중앙 상자에 드는 프레임
  비율(=중심 유지율)이라 거리 게이지가 될 수 없다. `coverage ~ fx*fy*A_obb/(d^2*W*H)` 를 d 에
  대해 푼 0.25/0.10/0.04 이고, 사각 근사라 실루엣을 ~1.6배 과대평가한다 (parkour dyn_0: 모델
  0.113 vs 실측 `max_area_frac` 0.072) — 렌더 coverage 가 아니라 눈금이다.
  배선은 `sample_camera_bank` -> `fit_hole_ladder` -> `emit_bank` 로, **격자를 어디서도 다시
  유도하지 않고** 후보 dict 전문을 뱅크 행(`start_cand`)에 실어 읽는다 — 재유도하면
  `build_pool_front` 정의가 바뀌었을 때 같은 `cand_id` 가 조용히 다른 pose 로 디코드된다.
  디코더에는 새 가지를 안 만들었다: `build_poses(start_mode="board", board=None)` 이
  `keyframe.composition` 의 `p_G`/`look_at_G` 를 중력 up 으로 읽는 **기존** 경로다.
  `variant_id` 는 접미사로 붙인다 (`..__front_mid_close`) — 하류 5곳이 `split("__")[0]` 으로
  anchor 를 읽으므로 앞에 붙이면 깨진다. `--start_grid off`(기본)면 후보가 `[None]` 하나라
  tau/fit/emit 전 단계가 예전 뱅크와 비트 동일하다 (접미사 없음, `start_cand` 키 없음,
  `axes` 키 없음).
  `--tau_ref follow` 가 **필수**다: 시작 pose 가 소스에서 떨어지면 `tau_ref=source` 에서
  `tau(0) != 0` 이라 시작 pose 가 τ 예산을 먹는다 (D20 avocado-slice 에서 0.20 중 0.1549 를
  먹고 16 preset 이 전부 saturated).
- **`configs/bank/d259_vista_front36.json` + `tmp/d259/run_d259.py` (2026-09-22).**
  vista keeper 17편을 `dolly_in_look_at` 하나로, 시작 pose 36 후보로 굽는 설정.
  드라이버는 `--stage grid|bake|table` (굽기 전 격자 점검 / GPU 1~3 3샤드 굽기 / 결과 표).
  두 가지를 실측으로 고쳤다. ① 거리 clamp `--start_min_ratio/--start_max_ratio` 기본
  0.3~3.0 은 17편 중 **6편을 자른다** (drive-desert close 0.11 / soapbox·avocado 0.16 /
  snowboard 0.19 / mountain-hike 0.25 / goat wide 3.38) — 잘리면 "close/medium/wide" 가
  씬마다 다른 것을 뜻하므로 0.1~4.0 안전망으로 넓히고 기각은 물리 게이트에 맡겼다.
  ② `--route_preset_override` 는 **통째로 no-op** 이었다: route 의 `--emit args` 가
  `--slot_plan full` + `--free_moving off` 에서 `--preset_route` 를 안 붙이고
  (`route_presets.py:743` per_anchor 조건), override 는 그 값에 gate 돼 있다. 1차 굽기에서
  parkour 가 preset 6종 × 36 후보 = 936 변이로 열거되며 드러났다. 씬당 anchor 가 하나뿐이라
  route 가 내보낸 `--presets` 를 뒤에 오는 `--presets dolly_in_look_at` 로 덮는다 (argparse
  last-wins).
- **`configs/bank/d260_vista_front36_shellgates_off.json` (2026-09-22).** D259 의 36칸 격자가
  576행 중 **141행(24.5%)만** 움직이고 389행이 `clamped_low` 였다. binding 을 세어 보니
  `collision 235 / occlusion 60 / obb 42 / ground 39 / approach 13` 으로, **295 (76%)** 가
  단안 depth shell artifact 였다 — 점군은 소스 시점 표면 **한 겹**이라 피사체 옆·뒤 카메라는
  껍질 안쪽에 앉고, `behind_frac` 은 소스 화면으로 되투영하므로 **관측 안 된 공간이 전부
  "뒤"로** 찍힌다. `subject_visible_frac` 도 분모가 소스에서 본 subject 점이라 뒤에서는
  정의상 0 이다 (parkour left_low/back_low 실측 0.000). 그래서 **shell 에 기대는 두
  게이트만** 껐다: G1 collision (`--max_behind_frac -1`) · G3 occlusion
  (`--min_subject_visible 0`). G5 obb · G6 ground/elev · G7 approach 는 scene graph 의
  OBB·중력면에서 나와 "관측됐나"와 무관하므로 **그대로 뒀다**. 코드 변경 0 — 모든 게이트에
  이미 off 값이 있었다. τ 단계 인자가 d259 와 한 글자도 안 달라서 `tau_bank_dir` 을
  `bank_d259` 로 두고 `stages` 를 `fit,emit` 으로 줄였다 (같은 τ 뱅크 위 게이트 ablation 이라
  d259 와 **행 단위로** 짝지어 읽힌다).
  처음 계획에 있던 "hole 예산도 판정에서 뺀다"는 **실측이 기각했다** — D259 576행에서 `hole`
  이 binding 인 행은 **0** 이고, `--hole_mode excess`(기본)가 `target_hole = hole_static +
  0.20` 이라 시작 pose 가 만든 구멍은 이미 면제돼 있다 (car-roundabout hole 0.498 /
  hole_static 0.495, drive-desert 0.185/0.185). 사다리는 손 안 댔다.
  결과(16편, magnifying-glass 는 anchor `subject_area 0.0` 으로 tau 단계에서 빠짐):
  moving **141 -> 262** (24.5% -> 45.5%), `clamped_low` **389 -> 252**, 방위 분포
  `front 49/right 44/left 37/back 11` -> `front 70/right 68/back 63/left 61`.
  남은 clamp 의 binding 은 `obb 156 / ground 59 / approach 37`.
- **`configs/bank/d260t_vista_front36_track_look_at.json` (2026-09-22).** 사용자 지시
  "gpu 4~7 사용해서 D260에 track look at도 추가해줘". D260 의 36칸 시작 pose 격자 위에
  preset `track_look_at` 을 더한다 — 게이트 설정(depth shell G1/G3 off)은 D260 그대로라
  두 preset 이 같은 판정 아래 놓인다. **별도 폴더**(`bank_d260t` / `hole_bank_d260t`)인 이유:
  `fit_hole_ladder.py:1568` 이 `bank.json` 을 `"w"` 로 열어 같은 폴더에 preset 을 더 구우면
  기존 dolly 576행이 덮인다. D260 코퍼스는 두 폴더의 합집합이다.
  preset 이 바뀌면 τ 뱅크부터라 `stages` 가 `route,tau,fit,emit` 이다 — **route 를 빼면 안 된다**:
  `run_bank.py:250` 이 `route_args = []` 로 시작해 route 가 stages 에 있을 때만 채우므로,
  tau 부터 도는 세대에서 route 를 빼면 `--anchor_ids_file` 이 무시되고 기본 앵커 선택(dyn 3 +
  stat 3)이 돈다. 1차 굽기가 정확히 그 사고였다 (car-roundabout `(dyn_1:car)` ->
  `dyn_0:vehicle, dyn_1:car, dyn_2:vehicle + 건물 3`; drive-desert 는 dyn_0 이 `min_area_frac`
  에 탈락해 정적 덤불만 남아 track 변이 0). D260 이 무사했던 건 `fit` 부터라 **이미 앵커가
  고정된 τ 뱅크**를 읽어서다. 코드 변경 0, config 만.
  결과(GPU 4~7 4샤드, `BANK_GPU_ALLOW=4567`): **8편 288행, moving 288/288, `clamped_low` 0**,
  방위 `front 72 / left 72 / right 72 / back 72` (격자 전 칸 생존).
  나머지 9편은 tau 에서 빠졌고 원인이 둘로 갈린다 — magnifying-glass 는 anchor
  `subject_area 0.0`(`--min_subject_area`), 나머지 8편은 `--track_min_drift_u 0.05` 미달이다
  (실측 `center_drift_u`: breakdance 0.0403 / rhino 0.0373 / snow-dog 0.0318 / hike 0.0310 /
  mountain-hike 0.0254 / goat 0.0217 / camera-lens 0.0194 / avocado-slice 0.0082. 통과한 쪽은
  car-roundabout 1.3485 ~ camel 0.0554). 그 8편은 D260 dolly 뱅크에 남아 있어 합집합 손실은 없다.
  읽을 때 주의: `track_look_at` 은 shape 이 `hold(I)` 라 이동 전량이 `PRESET_FOLLOW`(subject 변위
  gain 1.0)에서 나온다 — 손잡이와 무관하게 움직이므로 `moving 288/288` 은 **게이트 통과**를 뜻하지
  dolly 의 `moving` 과 같은 눈금이 아니다. `subject_visible_frac` 도 G3 를 껐으므로 판정이 아니라
  기록일 뿐이다 (car-roundabout 0.00 / bmx-bumps 0.20 — depth shell artifact 그대로).
- **preset `track_pedestal_down_dolly_in` (2026-09-22).** 비-track 짝
  `pedestal_down_dolly_in`(하강+전진)의 track 판. 사용자가 dynpose #588 을
  "track dolly in / track pedestal down / track dolly in pedestal down" 세 개로 돌려
  달라고 했는데 세 번째가 어휘에 없었다. 이름은 어휘 규칙(`track_` + 비-track 이름,
  `<주동작>_<부동작>`)을 따라 pedestal 을 앞에 뒀다 — 요청 문장 순서로 새 이름을 만들면
  같은 동작에 이름이 둘 생긴다. `aim="free"`(구성 primitive 둘 다 재조준 없음),
  `PRESET_FOLLOW`/`PRESET_TAU_REF` 는 접두어로 자동 적용되므로 dict 한 줄이 전부다.
  기존 45종 동작은 비트 동일.
- **`exec/run_gendop_eval.py` CORPORA `dynpose_d254` (2026-09-22).** dynpose #2186
  (`5ec7f200`, 도로 위 파란 차)을 `track_crane_up` 하나로 지목해 구운 1-entry 코퍼스의
  GenDoP 대조군. 사용자가 "car_5ec7f200 track_crane_up gendop 도" 라고 해서 추가했다.
  플래그·ckpt·recon 루트·`depth_norm` 은 `dynpose_d244` 와 한 글자도 다르지 않다 —
  두 표를 나란히 읽으려면 gauge 가 같아야 한다. entry 가 **1개**라 FCD/PRDC 는 NaN 이고
  fscore 도 0 아니면 1 로만 나오니 arm 간 비교에 쓰지 말 것. 표 항목 하나 추가라
  기존 코퍼스 동작은 그대로다.
- **`exec/run_gendop_eval.py` CORPORA `dynpose_d244` (2026-09-22).** dynpose #386
  (`370548b3`, 터널 보행자)을 `track_dolly_in` / `track_dolly_in_look_at` 두 preset 으로
  지목해 구운 2-entry 코퍼스의 GenDoP 대조군. 사용자가 "#386 은 gendop 도" 라고 해서
  추가했다. `eval_data` 는 `DynPose-100K/eval_data` — 이 씬은 dynpose-100k 에서 떼 온
  것이라 옛 `DynPose-LBM/eval_data` 를 쓰면 recon 을 조용히 못 찾는다. cloud.npz 는
  D178 이후 디스크에 없으므로 score 는 `--cloud_source memory`. 표 항목 하나라 기존
  코퍼스 동작은 그대로다. entry 2개라 FCD/PRDC 는 인용하지 말 것.
- **`exec/run_gendop_eval.py` CORPORA `vista_d241` (2026-09-22).** `vista_d238` 과
  **카메라가 같고 문장만 짧은** 대조군. 지칭구를 "the man in a light shirt and dark pants
  walking up a rocky slope" → "the man walking on a rocky slope" 로 줄여 캡션만 다시 구운
  세대(`run_forced.py --bank_gen d238`)라 뱅크 행은 d238 과 비트 동일하다. 문장 길이가
  CLaTr 에 얼마나 먹히는지 두 코퍼스를 나란히 두고 본다. 세대를 가른 이유는 같은 이름으로
  재굽기하면 이미 평가를 끝낸 d238 eval 폴더가 조용히 다른 문장을 가리키기 때문.
  entry 1개라 FCD/PRDC 는 NaN 이니 분포 지표를 이 표에서 인용하지 말 것.
- **`exec/run_gendop_eval.py` CORPORA `vista_d238` (2026-09-22).** hike
  `pull_out_arc_left` = `vista4d_hike_1` **1 entry**. split 은 한 줄짜리
  `seg_list_d238_hike1.txt` — d238 test 목록엔 hike 0/1/2 가 다 있지만 대조 대상이 이
  preset 하나라 나머지를 섞으면 표가 안 맞는다. `ref` 는 비교 대상인 `d238_s2026`.
  entry 1개라 FCD/PRDC 는 NaN 이니 분포 지표를 이 표에서 인용하지 말 것.
- **`exec/run_gendop_eval.py` CORPORA `vista_d229` (2026-09-22).** lady-running
  **3 entry** 코퍼스 (`track_orbit_right` / `track_orbit_left` / `track_pull_out_arc_right`).
  D223 에서 새로 ingest 한 씬이라 d215 keeper 17씬에 없어 항목을 따로 뒀다. `ours` 는
  d229 seed 42/1234/2026 의 `__last` eval 폴더. entry 3개라 FCD/PRDC 는 NaN 이니
  분포 지표를 이 표에서 인용하지 말 것 — 읽을 건 `clatr/clatr_score` 와 caption 지표뿐이다.
- **`exec/run_gendop_eval.py` CORPORA `vista_d234` (2026-09-21).** soapbox
  `track_orbit_right` **1 entry** 짜리 코퍼스. d215 의 soapbox 캡션은 anchor 라벨 그대로
  "wheel" 이었는데 d234 에서 `--desc_override` 로 지칭구를 "the blue cart" 로 바꿔 다시
  구웠다. GenDoP 을 **그 바뀐 문장**("The camera tracks the blue cart while orbiting to the
  right around it.")으로 조건화하려면 d215 코퍼스로는 안 되므로 항목을 따로 뒀다 —
  같은 씬이지만 조건 텍스트가 다르다. `CORPORA` 에 dict 하나 추가한 것뿐이라 기존 코퍼스는
  비트 동일.
  - entry 1개라 **FCD/PRDC 는 전부 NaN** 이다(집합 지표). 읽을 수 있는 건
    `clatr/clatr_score`·`clatr/pred_ref_cosine`·caption p/r/f 뿐이고 분포 지표는 인용 금지.
  - 실행: `--stage inputs` → `--stage infer --arm gendop_text` → `--stage evaldir --arm
    gendop_text --resample gendop_slerp` →
    `results/20260921_d240_gendop_d234/eval_dir_gendop_text_raw_slerp_noscale`.
- **preset `orbit_left_pedestal_down` (2026-09-21).** `orbit_left_pedestal_up` 의 하강 짝으로,
  부호만 뒤집는다 (`pedestal_down_dolly_in` 이 쓰는 `-c["lateral"]` 과 같은 규약). aim 은 `_up`
  과 같은 `look_at` — 궤도가 주동작이라 조준이 필요하다. 사용자 지시("hike 도 orbit left,
  pull out orbit left, orbit left pedestal down").
  - `lbm/presets.py` `PRESETS` 항목 + `configs/caption_presets.json`
    (`axis: orbit`, `"orbits to the left around {target} while descending"`).
    캡션 항목이 없으면 `build_bank_captions.py:599-602` assert 로 죽는다.
  - `route_presets.py` 변경 없음 (`orbit_left_pedestal_up` 도 참조가 없다). `PRESET_TAU_REF`
    는 `track_*` 만 자동 배정하므로 영향 없다. 기존 preset 44종은 비트 동일.
- **`results/20260921_d215_complexall/run_d215.py --free_mode {zero,off}` (기본 `zero`, 2026-09-21).**
  `--stage molmo2` 가 `cache_molmo2_embeddings.py --free_mode` 로 하드코딩 `zero` 를 넘기고
  있었는데, 그쪽 `prepare_items:485` 는 **aim=='free' 변이가 0개면 assert 로 죽는다**.
  세대에 look_at preset 하나만 있으면(D228 mountain-hike `dolly_in_look_at`) 그 조건에 걸린다.
  그때는 free 집합이 어차피 공집합이라 `off` 와 동작이 같으므로 인자로 뺐다.
  기본값이 `zero` 라 기존 호출(D215/D224/D226/D227)은 비트 동일.

### Fixed

- **`run_bank.py` inproc recycle 무한 루프 (2026-09-27, d277T prep).** 모든 단계를 `--skip_done` 으로 건너뛴 편도
  "OK" 로 세어 재실행 직후 앞의 완료 50편이 곧바로 recycle 을 다시 불렀다 (샤드당 ~5861회, mesh 1200/3440 에서 정지).
  이제 그런 편은 `OK(이미 완료)` 를 돌려 recycle 카운트에서 빠진다. 요약의 OK 수는 접두사 매칭이라 전과 같다.
- **R6 재분류로 갈라진 드라이버↔피구동 스크립트 경로 5건 (R8, 2026-09-23).** R6(2026-09-22)
  이 평평한 `scripts/` 를 `exec/ fit/{ingest,graph,bank,caption,convert} eval/ viz/` 로 나눌 때,
  **드라이버와 그것이 `subprocess` 로 부르는 스크립트가 서로 다른 갈래로 떨어진 조합**에서
  `path.join(HERE, "X.py")` 가 조용히 죽었다. import 문도 문자열 리터럴 경로도 아니고
  **런타임 `path.join` 조립**이라 R6 의 참조 재작성이 구조적으로 못 봤다. 4 파일 5 지점:
  - `exec/run_board_sweep.py` → `fit/bank/trumans_first_pose_board.py`
  - `scripts/trumans_lite_bank.py` → `fit/ingest/trumans_to_recon.py` (3 지점, `INGEST` 상수로 통일)
  - `scripts/trumans_to_lbm_demo.py` → `fit/ingest/trumans_blend_layout_worker.py` ·
    `fit/ingest/trumans_frame_shift_startup.py`
  - `scripts/vista_to_lbm_demo.py` → `fit/ingest/vista_blend_worker.py`
  - 검출은 `git ls-files` 의 `.py` 전량에서 `path.join(HERE|dirname(abspath(__file__)), "*.py")`
    를 뽑아 `path.exists` 로 거른 스윕이다. 수리 후 재실행 **0건**, 편집한 5 파일
    `ast.parse` 통과, 드라이버 4종 `--help` rc=0.
- **`fit/ingest/trumans_to_recon.py` 가 소스 트리에 스크래치를 쓰던 것 (R8, 2026-09-23).**
  `blend_frame_count()` 의 Blender 프로브 스크립트를 `HERE` 에 썼다 — 그래서 R6 이전에
  `scripts/_probe_frames.py` 가 **커밋돼 버렸다**. 이제 `dirname(abspath(tmp))`(호출자가 정한
  작업 폴더) 옆에 쓴다.
- **`viz/viser_cloud.py --bundle` 가 dynpose 번들에서 "arm 이 0개"로 죽던 것
  (2026-09-22).** `load_bundle` 이 `cameras/*.npz` 만 읽는데 dynpose 번들에는 그 파일이
  없다 — `run_d219.py:stage_bundle` 이 Vista4D recon 이 있는 씬에만 npz 를 굽기 때문에
  예측 JSON(`<arm>_transforms.json`)만 복사된다. `car_5ec7f200` 는 9 preset x 8 arm 이
  전부 JSON 이라 뷰어가 통째로 `AssertionError` 였다.
  - `_bundle_arm_files()` 신설 — npz 와 `_transforms.json` 을 같이 모으고 **둘 다 있으면
    npz 가 이긴다**. vista 번들(parkour 등)은 npz 가 그대로 뽑혀 비트 동일.
  - `_bundle_arm_poses()` 의 JSON 경로는 `bank_to_vista4d_cams.py:load_pred` 와 **같은 식**
    이다 (nerfstudio OpenGL c2w 에 `diag(1,-1,-1,1)`, `fl_x` 를 `recon cx / json cx` 배).
    두 경로가 갈리면 같은 궤적이 뷰어와 렌더에서 다르게 보인다. 실측 교차검증: d258 이
    같은 eval 폴더로 구운 `ct_d258_track_crane_up_s3407.npz` 와 **maxdiff 0.0**, fx 2636.053.
  - `_bundle_caption()` 신설 — vista 번들의 `caption.json` 이 없으면 dynpose 번들의
    `captions.json`(`{"captions": {variant_id: ...}}`)에서 `__<preset>__` 로 그 preset 변이를
    고른다. 여기서 못 찾으면 `anchor_id` 가 비어 subject track 초록선이 안 그려진다.
- **`--bundle` 로 띄우면 OBB·subject track·지면 격자가 통째로 안 보이던 것 (2026-09-22).**
  `scene_root = bundle_root or out/<video>` 를 이미 만들어 놓고도 `graph_path` 만
  `path.join(args.out, args.video, "scene_graph.json")` 로 따로 조립하고 있었다. `--bundle`
  만 주면 `--video` 는 기본값이라 없는 경로가 나오고, `path.isfile` 가드에 걸려 **에러 없이**
  전부 빠진다 (기동 로그가 `obb nodes -` 로만 찍혀서 "그래프에 OBB 가 없나"로 읽힌다).
  `scene_root` 를 쓰도록 한 줄 고침 — `--bundle` 없이 쓰면 두 값이 같아 예전과 동일.
  `car_5ec7f200` 실측 `obb nodes dyn_0(dyn) stat_0(stat) stat_1(stat)` / 49 dyn + 2 static.
- **동적 점이 0개인 점군에서 depth warp 가 움직이는 물체를 49프레임 겹쳐 그리던 것
  (2026-09-21).** `--allow_no_seg` 경로(SAM3 미실행)는 `dynamic_mask` 가 전부 0 이라
  `static_mask = ~dynamic_mask` 로 **전 점이 static** 이 되고, static 점은 `visible` 이
  전 프레임 True 라 TP 렌더가 프레임마다 49개 사본을 같이 그렸다. my-clip 실측
  `points 44,994,231 / dynamic(visible.sum==1) 0` — 골퍼가 스윙 전 구간 유령 다발.
  - `viz/render_bank_videos.py: render_variant(temporal_persistence=True)` 인자 추가 →
    `renderer.render` 로 전달. 기본 True 라 기존 호출부 6곳 전부 비트 동일.
  - `viz/render_pred_depth_warp.py --temporal_persistence {auto,on,off}` (기본 `auto`).
    `auto` 는 `--allow_no_seg` 일 때만 NTP 로 떨어진다 — seg 가 있는 기존 릴은 TP 유지.
    `index.json` 에 `temporal_persistence` / `num_dynamic_points` 를 같이 적는다 (이 값이
    0 이면 그 릴은 믿으면 안 된다는 뜻이라 사후에 되짚을 수 있어야 한다).
  - 대가: 시간 누적을 포기하므로 구멍이 커진다. my-clip 실측 `hole_magenta_frac`
    s42 0.0685 → 0.1223 / s1234 0.0124 → 0.0672 / s2026 0.0 → 0.0073, GT(소스 pose) 0.0005.
  - 참고 실측 (수정 대상 아님): seg 를 돌린 점군은 정상이다 —
    `snowboard dynamic 6,478,846/43,812,771 (0.148)`, `golf 39,326,423/44,506,838 (0.884)`.
    golf 가 0.884 인 것은 SAM3 keyword `"golf"` 가 `box_xyxy [0,0,1279,717]` 로 **화면
    전체**를 잡았기 때문이다 (`seg_instances/golf/meta.json` id 5). 별건.

### Changed
- **`README.md` · `presets.md` 를 코드로 재실측 (R8, 2026-09-23).** 문서가 옛 스냅샷을
  현재값처럼 적고 있던 것을 **런타임 import 로 다시 재서** 고쳤다. 추론이 아니라 실행값이다.
  - `PRESETS` **40 → 46**. `presets.py` 의 dict 리터럴은 45 이고, 430행
    `PRESETS.update(LEGACY_ONLY_PRESETS)` 가 1 을 더한다 — 정적 파싱으로는 안 보인다.
    41~46번(`tilt_up` `tilt_down` `orbit_left_pedestal_down` `pedestal_down_dolly_in`
    `track_dolly_in_look_at` `track_pedestal_down_dolly_in`) 행 추가.
  - 35/36행 이름을 현재 이름(`dolly_in_look_at` / `dolly_out_look_at_legacy`)으로.
    `aim` 도 `traj` → `look_at` 이 맞다.
  - caption 문구 표를 `configs/caption_presets.json` 에서 **통째로 재생성**(46행). 예전 판은
    좌/우 짝을 합치면서 `{target}` 자리표시자를 "the subject" 로 풀어 적어, **어떤 preset 이
    target 절을 받는지**가 지워져 있었다 (`dolly_in` 은 안 받고 `dolly_in_look_at` 은 받는다).
    D176-b 로 `dolly_in` 문구에서 빠진 `toward the subject` 도 이때 드러났다.
  - `ROTATION_ONLY_PRESETS` **3 → 5** (`tilt_up`/`tilt_down` 은 D90). 위치도 틀려 있었다 —
    `lbm/presets.py` 가 아니라 `fit/bank/sample_camera_bank.py:105` 이고 tuple 이 아니라
    **list** 다 (`--external_shapes` 가 `.extend()` 한다). README 2곳 + presets.md 1곳.
  - `--presets` 기본값(`sample_camera_bank.usable_presets`, `:127`)은 `--allow_zoom` 없이
    **43**, 있으면 **45**. `configs/caption_presets.json` `presets` 는 `PRESETS` 와 양방향
    1:1(불일치 0).
  - D84 두 열(라우터 도달 23 / 실현 19)은 2026-08 스냅샷이므로 새 6종은 `0` 이 아니라 `—`
    로 뒀다 — "안 재봤다" 는 뜻이다.
- **현재 파이프라인과 무관해진 문서 43줄 삭제 (R8, 2026-09-23).** 사용자 승인 후.
  `README.md` 의 2026-08-21 9행 지표표(camel/avocado 뱅크 수치 — 그 뒤 게이트가 여러 번
  바뀌어 재현 불가)와 `presets.md` `## 3. 알려진 구멍`(D84 기준 라우터 미도달 15종 ·
  `--vertical_fallback` 46.5% 등, 전부 D84 스냅샷). **README 의 진단 산문은 남겼다** —
  "coverage 만 상 주면 안 움직이는 게 최적해" 는 지금도 유효한 설계 근거다.
- **데이터 구축 파이프라인을 `camera_generation/dataset/` 으로 이전 (R7, 2026-09-23).**
  사용자 지시 "우리 데이터 구축 파이프라인이 CinemaTraj에 있는데 저건 원래 논문 폴더니까
  camera_generation/dataset 여기로 다 옮겨주고 경로들도 수정해줘". `CinemaTraj` 는 **논문 폴더
  이름을 재사용한 우리 작업 폴더**였다 (논문 원본 코드 0줄). 추적 19항목은 `git mv`,
  미추적 산출물 8항목(433 GB — `out` 270G · `out_trumans` 137G · `out_dynpose` 26G 등)은
  같은 Lustre 마운트라 `mv` 가 rename 으로 즉시 끝났다. 옛 위치에는 논문 PDF 하나만 남겼다.
  드라이버: `tmp/scripts/_tools/r7_move_pipeline.py --stage plan|move|refs|climb|verify`.
  - **트리 안 경로는 안 고쳤다.** `__file__` 기반 루트 계산 105곳은 전부 자기 위치 기준이라
    트리째 옮기면 상대 깊이가 보존된다. 고친 건 **하드코딩된 절대경로 39파일**뿐이다.
  - **트리 밖으로 올라가는 상대경로 15곳은 깨졌다 (`--stage climb`).** `..` 개수가
    *트리가 리포 안 어디에 있는지*를 인코딩하는데 이전으로 그 깊이가 바뀌었다
    (`models/Planner/CinemaTraj` = 4단계 → `dataset` = 2단계). 형제 프로젝트
    (`video_generation/models/Vista4D` · `tools/recammaster` · `latentcam/scripts/viewer` ·
    `camera_generation/tools/GeoCalib`)를 잡던 `..`×4 → `..`×2, `..`×3 → `..`×1 로 줄였다.
    `Look-Before-Move` 만 개수가 아니라 **위치**가 바뀌었다 — 옛 형제였던 것이 이제 남의
    트리라 `models/Planner/` 를 이름으로 다시 찾는다. 증상은 조용하지 않았다: `import se3` 가
    import 시점에 터져 `fit_hole_ladder.py` / `verify.py` 가 `--help` 조차 못 냈다.
  - **문자열이 쪼개진 절대경로 1곳은 `--stage refs` 가 못 봤다** —
    `eval/audit_lbm_distance.py` 의 `RECON_DEFAULT` 가 `"…/models/Planner/" "CinemaTraj/out/…"`
    로 두 리터럴에 걸쳐 있어 연속 부분문자열 치환이 빗나갔다. 한 줄로 합쳐 고쳤다.
  - **`.gitignore` 는 손으로 다시 썼다 — 자동 치환이 뜻을 뒤집는다.** 옛 규칙은
    `camera_generation/models/*` 로 통째로 닫은 뒤 CinemaTraj 만 한 단계씩 여는 구조인데,
    새 위치는 애초에 무시 대상이 아니다. 그대로 옮겼으면 "여는 규칙"만 남아 **433 GB 산출물이
    `git status` 에 올라왔을 것**이다. 그래서 방향을 뒤집어 **닫을 것만** 적었다
    (`dataset/{out/,out_*/,logs/,results/,configs/datadop_shapes.json}`). 59행의 전역 `*.log`
    때문에 `fix.log` · `LBM_DEFECTS.log` 는 이름으로 다시 열었다 (R17 주의사항 해소).
  - 주석·docstring·help 문구에 남은 옛 이름 26곳도 고쳤다 (`cd models/Planner/CinemaTraj` →
    `cd camera_generation/dataset` 등). latentcam conf 10종의 생성기 주석은 R6 재분류까지
    반영해 새 경로로 적었다 (`scripts/export_target_track.py` → `fit/bank/`,
    `make_avg_scale_vista4d_ctxall.py` → `fit/caption/`).
    **논문을 가리키는 "CinemaTraj" 는 그대로 뒀다** (`eval/probe_wall_planes.py` ·
    `DECISIONS.md` · `.claude/review.md` 의 VERTIGO/CinemaTraj 대조).
  - 검증: 추적 파일 282개 · python 167개 `ast.parse` 오류 0 · 진입점 32개 `--help` 전부 통과 ·
    conf yaml 158개 파싱 통과 · `git status` 에 산출물 0행 · 경로형 `CinemaTraj` 잔여 0.

- **타임라인 문서를 `.log` 로 (R17, 2026-09-23).** 사용자 지시 "fix, decision 같은 것들은
  timeline으로 계속 늘어나니까 md말고 log로 바꿔줘". `git mv fix.md fix.log` ·
  `git mv LBM_DEFECTS.md LBM_DEFECTS.log`. 두 파일을 가리키던 참조 20곳도 같이 고쳤다
  (`fit/bank/fit_hole_ladder.py` 2 · `viz/viz_f1_inplace.py` 3 · `exec/_legacy/run_k6_d115_shard.sh` 1 ·
  `.claude/review.md` 14).
  - **`DECISIONS` 는 `.md` 로 되돌렸다** — 사용자가 "git 추적되어야 해서" 직접 되돌렸다.
    루트 `.gitignore:59` 의 전역 `*.log` 때문에 `.log` 는 경로마다 이름으로 화이트리스트해야
    한다. 그래서 `.gitignore` 에 `!…/CinemaTraj/{fix,LBM_DEFECTS}.log` 두 줄이 붙었다.
    ⚠ CinemaTraj 를 옮기면(R7 → `camera_generation/dataset/`) 이 두 줄이 빗나가 **조용히
    추적 밖**이 된다. 이동 시 같이 고칠 것.
  - `latentcam/docs/known_issues.md` 는 **`.md` 유지.** append-only 타임라인이 아니라 항목을
    `✅[FIXED]` / `🔴[PARKED]` 로 제자리 수정하는 상태 카탈로그다.
  - `CHANGELOG.md` 4종은 Keep a Changelog 규약이라 대상 밖.

- **`scripts/` 174개를 `exec/ fit/ eval/ viz/` 로 재분류 (R6, 2026-09-23).** 사용자 지침대로
  run 계열 11개 → `exec/`, 구세대 dNNN bash 샤드 34개 → `exec/_legacy/`, 데이터 구축 →
  `fit/{ingest,graph,bank,caption,convert}` 58개, eval 37개 → `eval/`, 시각화 35개 → `viz/`.
  `scripts/` 에는 LBM 데모·프로브 8개만 남는다. 전부 `git mv` 라 이력이 이어진다.
  - **네 폴더에 `USAGE.md` 신규** (`exec/` 671줄 · `fit/` 1,790줄 · `eval/` 992줄 ·
    `viz/` 1,114줄). 기존 `scripts/USAGE.md` 는 GenDoP 전용이라 `eval/GENDOP_USAGE.md` 로.
  - **참조 434곳 재작성 (186 파일).** `from scripts.X` → 새 dotted 경로, `scripts/X.py` 문자열
    경로, 그리고 두 단계 아래(`fit/*`, `exec/_legacy/`)로 내려간 파일의 루트 관용구
    (`path.dirname` 한 겹 추가 · bash `cd "$(dirname "$0")/../.."`).
  - 정규식이 구조적으로 못 보는 **16곳은 따로 고쳤다**: `path.join(root,"scripts","X.py")` 처럼
    문자열이 쪼개진 것(8), `from scripts import X`(1), `sys.path` 해킹 뒤 맨이름 import(5),
    `repick_bank.py` 의 `spec_from_file_location` 동적 로딩(2). 진입점 10개 `--help` 통과.
  - `.gitignore` 에 `exec/ fit/ eval/ viz/` 화이트리스트 추가 — 이미 추적 중이던 파일은
    gitignore 와 무관하게 따라오므로, 안 열면 **새로 생긴 `USAGE.md` 만 조용히 추적 밖**이 된다.
- **`viser_frame.py` 저장 prefix 를 GUI 에서 직접 고친다 (2026-09-22).** 새 `save prefix`
  텍스트 입력. 자동값(`--name_from`)이 초기값이고, **손대지 않은 동안에만** 영상 전환을
  따라간다 — 타이핑한 이름이 드롭다운을 돌릴 때마다 지워지면 손잡이가 아니라 방해물이 된다.
  입력은 `clean_prefix` 가 정리한다: `/` 는 `save_png` 의 `path.join` 이 **하위 폴더 경로**로
  해석해 없는 폴더에 쓰려다 죽거나 `--out_dir` 밖에 파일을 만들고, 공백은 나중에 쉘에서 인용
  부호를 빼먹는 사고를 만든다 (둘 다 `_` 로 치환). 비우면 자동값으로 돌아간다.
  `save frame (all videos)` 는 직접 지정한 prefix 를 **머리**로 쓰고 영상별 자동값을 뒤에
  붙인다 (`fig3` -> `fig3_crane_up_f0023.png` …) — 지정한 이름 하나만 쓰면 N 장이 전부 같은
  이름이 돼 `_2`/`_3` 로만 갈린다. info 패널이 `save as <이름>.png (직접 지정 / 자동)` 로
  누르기 전 이름을 보여준다.
- **`viser_frame.py` 저장 파일 prefix 를 파일명 -> **부모 폴더 이름** (2026-09-21).**
  번들 릴은 preset 폴더마다 파일명이 똑같이 `warp.mp4` 라, 파일명으로 저장하면 세 preset 이
  전부 `warp_f0023.png` 가 되고 `_2`/`_3` 로만 갈려 어느 preset 인지 알 수 없었다 — 구분되는
  축은 폴더 이름이다. 이제 `crane_up_f0023.png` / `track_orbit_left_f0023.png` /
  `track_pull_out_arc_right_f0023.png` 로 갈린다 (실측). 같은 폴더의 `warp.mp4` 와
  `warp_gendop.mp4` 처럼 폴더로도 안 갈리는 경우는 **기동 시 경고**하고
  `--name_from both`(부모_파일명) 로 갈린다. `--name_from stem` 이 예전 동작이다.
  info 패널에 `save as <prefix>_f0023.png` 를 미리 띄워 누르기 전에 이름을 확인한다.
- **`viser_cloud.py` 프러스텀 표시 간격을 GUI 로 (2026-09-21).** 예전에는 `--cam_stride` 가
  **만들 때** 걸러서 띄운 뒤에는 바꿀 수가 없었다. 이제 동적 점군과 같은 구조다 — 전 프레임을
  만들어 두고(`--cam_stride` 기본 2 -> **1**) 표시만 가린다. 새 GUI `view > camera frames`
  (`interval` / `all frames` / `current frame`) + `camera interval (every N)`.
  `range start`/`range end` 는 OBB 와 **공유**한다 ("지금 보는 구간"은 카메라와 물체에 같은
  뜻이고, 따로 두면 두 슬라이더를 매번 맞춰야 한다). 간격만 카메라용으로 따로 둔 이유:
  프러스텀 49개가 겹치면 점군보다 먼저 화면을 덮어 OBB 보다 성기게 보는 일이 많다.
  초기값 `interval` + 2 가 `--cam_stride 2` 시절 화면을 그대로 재현한다. `all frames` 에서도
  간격이 먹는 것은 기존 `dynamic frames` 드롭다운과 같은 규약이다 (전부 보려면 간격 1).
  내부적으로 프러스텀 목록이 `(handle, ratio)` -> `(handle, ratio, frame)` 이 됐다 — handle
  순서만으로는 downsample 에서 프레임을 되짚을 수 없어 간격 필터와 색 램프가 어긋난다.
  프레임 `-1` 은 "현재 프레임" 1.6배 프러스텀으로, 간격과 무관하게 통과시킨다.
- **`viser_cloud.py` OBB 기본 노드가 `all` -> `dyn_0` (2026-09-21).** 씬 하나에 노드가
  6~16개씩 있어 전부 켜면 어느 박스가 지금 보는 subject 인지 고를 수가 없고, 큰 정적 박스가
  작은 subject 박스를 통째로 덮는다 (snow-dog `stat_0 forest` 6.36 m vs `dyn_1 dog` 0.0103).
  그 id 가 그래프에 없으면 `all` 로 떨어진다 (노드 이름이 씬마다 달라 죽지 않게).
  **예전 동작은 `--obb_node all`.**
- **`viser_cloud.py` 지면 격자가 기본 꺼짐 (2026-09-21).** 격자는 `half` 를 카메라와 노드를
  다 감싸게 잡으므로 씬 전체를 덮는데, 정작 보려는 카메라·OBB 위에 얹혀 화면을 가린다.
  중력축이 틀어졌는지 볼 때만 필요하다. **만들기와 보이기를 다른 손잡이로 갈랐다** —
  `--no_ground_grid` 는 아예 안 만드는 것이고(그러면 GUI 체크박스도 비활성이라 켤 수가 없다),
  `--ground_on` 은 만든 것을 처음부터 보이게 하는 것이다. 기본은 "만들되 숨김" 이라
  `view > ground grid` 로 언제든 켤 수 있다.
- **`exec/run_custom_caption.py` 를 추론 전용 최소 경로로 축소 (2026-09-21).**
  사용자 지시 "sam3, vlm 이런거 안돌리고 순수히 우리 카메라 생성 모델만 돌리는거야 …
  따로 pipeline 만들어달라고 한건 최소한의 기능만 남긴 inference code였어".
  - 단계 8 → 7: `geocalib` 삭제, `graph`(`build_scene_graph.py`) → `scale` 로 교체.
    `scale` 은 `scene_graph.json` **최소본**(`scale`/`cameras` 블록만, `nodes: []`)을
    직접 쓴다. `format` 을 `planner_scene_graph_minimal_v1` 로 따로 찍어 `load_graph`
    가 진짜 그래프로 오인하지 못하게 했다 — 뱅크에 먹이면 anchor 0 개로 조용히
    빈 뱅크가 나온다.
  - recon 에서 SAM3 를 뺐다: `--seg_keywords` 를 **값 없이** + `--keep_recon_sky`.
    기본값이 `["_all_"]` 이라 빼먹으면 정반대로 전 픽셀이 dynamic 이 된다.
  - 캡션에서 지칭구를 정규식으로 뽑던 `guess_target`/`guess_nouns`/`--target`/`--nouns`
    제거. PE-AV 입력은 **`--molmo2_text` 로 따로** 받는다 (안 주면 캡션 원문).
    ③ umt5 캡션과 ④ PE-AV 문장은 서로 다른 인코더로 들어간다.
  - 알려진 한계: seg 가 없어 warp 점군이 한 덩어리 rigid cloud 라 **움직이는 물체는
    번진다**. 뱅크·릴 경로에는 쓰지 말 것.
  실측 (golf source, 49f, S 6.9976): hole_magenta_frac s42 0.0685 / s1234 0.0124 /
  s2026 0.0.
- **`scene_graph/io.py: load_scene(allow_no_seg=False)` + `lbm/render.py` 전달,
  `viz/render_pred_depth_warp.py --allow_no_seg --allow_empty_dynamic_mask`.**
  SAM3 를 안 돌린 recon 을 통과시키는 스위치 셋. **전부 기본 off** 라 기존 뱅크·릴
  경로는 비트 동일하다. cloud 캐시 키에도 `allow_no_seg` 를 넣었다 — 안 넣으면 같은
  씬의 seg 있는/없는 두 호출이 서로의 점군을 받는다.

### Added
- **`exec/run_vista4d_gen.py` — 영상 + 카메라 → Vista4D 생성 영상 (2026-09-21).**
  사용자 지시 "vista4d 돌리는 것도 영상, 카메라 주면 영상 나오게끔". `run_custom_caption.py`
  가 끝나는 지점(카메라)에서 이어받는 한 줄짜리 드라이버다.
  `--stage {recon,cam,gen,out,all}` — recon(DA3 depth/mask/cameras.npz, 이미 있으면 건너뜀)
  → 카메라 npz 변환 → 공식 `run_eval_gen.sh` (render_eval + inference_eval) → `source|vista4d`
  가로 concat 릴. 출력은 `results/20260921_vista4d_custom/<name>/<tag>/`.
  **Vista4D 규약 변환은 새로 쓰지 않고** `bank_to_vista4d_cams.py` 한 군데로 몬다 —
  두 경로가 갈리면 같은 궤적이 다른 영상이 된다.
- **`fit/convert/bank_to_vista4d_cams.py --cams` — 카메라 파일 직접 입력 (2026-09-21).**
  기존 두 소스(`--variants` 뱅크 / `--preds` 평가 폴더)는 둘 다 **이름 규약**을 요구한다
  (`<bank_dir>:<variant_id>`, `<eval_dir>/test/<entry>_transforms_*.json`). 번들에 떨어진
  `cameras/s1234.npz` 나 손으로 만든 `transforms.json` 은 그 규약 밖이라 못 먹였다.
  `--cams <경로>[=<tag>]` 는 확장자로 갈라 `.npz`(이미 OpenCV recon world) 는 그대로,
  `.json`(nerfstudio) 은 `load_pred` 와 **같은 식**으로 OpenCV·recon 픽셀 단위로 돌린다.
  세 옵션 중 정확히 하나를 요구하므로 **기존 호출은 비트 동일**하다.
- **`exec/run_custom_caption.py` — 영상 1개 + 캡션 1줄 → 카메라 + depth warp (2026-09-21).**
  사용자 지시 "내가 영상 위치랑 caption text 직접 넣으면 우리 모델 돌려서 카메라 저장하고
  depth warp 영상도 만들어서 저장해주는 pipeline". `--stage {recon,geocalib,graph,corpus,
  molmo2,eval,warp,bundle,all}` 하나짜리 python 드라이버다. `run_d215.py` 계열과 다른 점은
  **뱅크가 없다**는 것 — 캡션이 사람 손으로 들어오므로 route/tau/fit/emit/instance_desc 가
  전부 빠지고, 남는 건 모델이 조건으로 읽는 넷(소스 프레임·소스 카메라·avg_scale·캡션)뿐이다.
  `target_poses.npz` 에는 소스 궤적을 자리채우기로 넣으므로 **eval 이 찍는 clatr/caption
  점수는 의미가 없고**, 그래서 `score` 단계가 없다. 산출물은
  `results/20260921_d221_bundles/<name>/<preset>/{caption,info}.json + warp.mp4 + cameras/`.
  실측으로 드러난 배선 세 가지를 코드에 못 박았다:
  ① geocalib 은 전용 env (`envs/geocalib`) — kornia 가 vista4d/latentcam/GenDoP/sam3 넷 다 없다.
  ② recon 의 `--seg_keywords` 는 **실제 명사**여야 한다. `_all_` 이면 SAM3 를 안 타서
  (`recon_and_seg_single.py:82`) `--save_seg_instances` 가 조용히 무시되고, 그 다음
  `scene_graph/io.py:117` 의 `assert segs` 에서 죽는다. 명사는 캡션 지칭구에서 뽑는다
  (`guess_nouns`: "the white dog" → `["white dog", "dog"]`, `--nouns` 로 덮어쓰기).
  ③ `--free_mode` 는 변이 수에 맞춘다. 변이가 1개인데 지칭구를 뽑으면 `aim=look_at` 이라
  `aim=='free'` 변이가 0개가 되고, `zero` 는 그때 assert 로 죽는다
  (`cache_molmo2_embeddings.py:485`). free 변이가 0개면 `zero` 와 `off` 의 산출물은 같다.
  molmo2 override 는 D200 학습 분포대로 `Track {지칭구}.` 한 형식이다 (캡션 원문이 아니다).
- **`fit/caption/build_bank_captions.py --desc_override` + `configs/bank/d225_desc.json`
  (2026-09-21, D225).** 카메라는 그대로 두고 **target 지칭구만 사람이 고쳐 쓰는** 재시도용이다.
  `{"<씬>": {"<node_id>": "<지칭구>"}}` JSON 을 받아 캡션을 굽기 직전에 갈아끼운다.
  `out/<씬>/instance_desc.json` 을 직접 고치지 않는 이유는 그게 VLM 산출물이라 다음 세대에
  다시 구워지면 손본 게 조용히 날아가기 때문이다. 실사용: car-roundabout 의 VLM 지칭구가
  "the blue car ..." 인데 실제 차는 회색이었고, golf 는 target 을 "a man playing a golf" 로
  줄였다. d224 코퍼스에 덮어쓰지 않고 d225 로 세대를 가른 이유는 캡션 한 줄이 곧 모델
  입력이라, 같은 이름의 `d224_s*` eval 폴더가 다른 텍스트를 가리키게 되기 때문이다
  (memory `eval-dir-name-must-carry-tag` 와 같은 함정).
- **`fit/bank/route_presets.py --force_presets` — 슬롯 표를 건너뛰고 preset 을 이름으로 지목
  (2026-09-21, D224).** `route()` 의 슬롯 표는 **슬롯당 preset 을 하나로 못 박아** 둬서,
  사람이 이름으로 부르는 요청 중 라우팅으로는 아예 안 나오는 것이 있다 — `advance` 는
  `dolly_in_look_at` 고정이라 맨 `dolly_in` 이 없고, `arc` 는 `pull_out_arc_*` 고정이라
  `push_in_arc_*` 가 없으며, `orbit`/`vertical` 은 away 쪽 한 방향뿐이다. `--slot_whitelist`
  로는 "이 슬롯을 허용" 까지만 되고 그 슬롯이 무엇을 낼지는 못 고른다. 이 인자는 슬롯 목록을
  **통째로** 사람이 준 preset 들로 갈아끼우고 슬롯 이름을 `forced:<preset>` 으로 적어
  `reasons.forced_replaced` 에 원래 슬롯이 뭐였는지 남긴다. 기본값(빈 문자열)이면 예전 경로와
  비트 동일이다 — 코퍼스 굽기에는 쓰지 않는다.
- **`configs/bank/d224_forced.json` — 지목 preset 세대 (2026-09-21, D224).** 사용자가 preset 을
  이름으로 지목한 세 씬(mountain-hike / parkour / golf)을 굽는다. d215 의 tau/fit/emit 을 그대로
  물려받되 route 만 `--force_presets` 로 간다. **d215 뱅크에 얹지 않은 이유**는 같은
  `hole_bank_d215`/`latentcam_d215` 에 카메라를 더 얹으면 `seg_list_d215_test.txt` 의 행 순서가
  밀려, 이미 평가를 끝낸 eval 폴더들이 **조용히** 다른 행을 가리키게 되기 때문이다.
- **`lbm/presets.py` 에 `pedestal_down_dolly_in` (2026-09-21, D224).** 하강하면서 전진.
  `orbit_left_pedestal_up` 과 같은 `<주동작>_<부동작>` 표기이고 aim 은 두 구성 primitive 와 같은
  `free` 다 — pedestal 도 dolly_in 도 조준을 안 하므로(조준은 `_look_at` 으로만 표기, D90 비대칭)
  여기만 `look_at` 으로 두면 어휘 규칙이 깨진다. 실측 `t48 [0, 0.35, 0.35]` = `pedestal_down`
  `[0, 0.35, 0]` + `dolly_in` `[0, 0, 0.35]` 의 합. preset 수 43 → 44.
- **`configs/caption_presets.json` 에 `pedestal_down_dolly_in`** — axis `pedestal`,
  phrase "drops straight down while pushing in toward {target}" (2026-09-21, D224).
- **`viz/viser_frame.py` — 영상 프레임 고르기 + 그 한 장 png 저장 (2026-09-21).**
  릴에서 "몇 번째 프레임에서 카메라가 벽을 뚫는가"를 찾을 때 영상 플레이어는 프레임 번호를
  안 알려주고, 초 단위로 긁어 `ffmpeg -ss` 로 다시 뽑으면 그 초가 어느 프레임인지 또 어긋난다.
  여기서는 슬라이더 값이 곧 프레임 인덱스이고 파일 이름(`<stem>_f0023.png`)에 그 번호가 박혀
  `viser_cloud.py` 의 frame 슬라이더와 같은 번호로 대조된다. 영상 여러 개를 같이 받아
  (`--video a.mp4 b.mp4 ...`) **프레임 슬라이더를 공유**한다 — arm 5개를 스크립트 5번 띄워
  보면 슬라이더가 따로 움직여 "같은 프레임"을 못 맞춘다. `save frame (all videos)` 는 지금
  프레임을 전 영상에서 한 장씩 뽑고, 길이가 모자란 영상은 **건너뛴다** (클램프하면 다른
  프레임을 같은 번호로 저장해 대조가 거짓이 된다). 디코드는 `decord` 지연 랜덤 접근 + 프레임
  캐시이고, 못 여는 컨테이너만 `imageio` 전량 디코드로 내려간다. 같은 프레임을 두 번 누르면
  `_2`/`_3` 이 붙는다 (덮어쓰면 방금 저장한 것이 조용히 사라진다).
  실측: `warp_f0023.png` 이 `decord[23]` 과 maxdiff 0.
- **`fit/convert/bank_to_vista4d_cams.py --cam_dir` — npz 저장 위치 분기 (2026-09-21, D221).**
  기본은 여전히 Vista4D 가 읽는 `<eval_data>/eval_data/cameras/<video>/` 다. 릴 번들처럼
  **생성을 안 돌리고 카메라만 보관**할 때는 번들 폴더로 직접 굽는다 — d215 릴 47건 x 4 arm
  = 188 개의 안 쓰는 npz 를 공유 eval_data 에 쌓지 않기 위한 것이다.
- **`exec/run_gendop_eval.py` 에 `vista_d215` 코퍼스 (2026-09-21, D221).** d215 test 92
  entry 에 GenDoP 릴리즈 ckpt 를 **우리 캡션 그대로** 돌리는 항목. arm 은 모델 3개가 아니라
  한 ckpt(d200 molmo2_l21)의 seed 3개이고 캡션이 셋 다 같으므로 `ref` 는 s42 하나면 된다.
  depth 게이지는 vista_d121 과 같은 `median`.
- **`fit/convert/bank_to_vista4d_cams.py --preds` — 모델 예측 궤적을 Vista4D 카메라로
  (2026-09-21, D221).** 지금까지 이 다리는 뱅크 `poses.npz` 한 곳에서만 pose 를 읽었다.
  "d215 seed 3개를 Vista4D 로 생성" 하려면 소스가 평가 산출물
  `<eval_dir>/test/<entry>_transforms_{pred,ref}.json` 이어야 한다. 뱅크 경로는 그대로 두고
  (`--variants` 와 둘 중 정확히 하나) 분기만 추가했다. world 가정은 같다 — 예측도 recon world
  절대 미터다. 다른 건 셋뿐: (1) 그 JSON 은 nerfstudio(OpenGL) c2w 라 `GL2CV` 로 돌린다
  (`render_pred_depth_warp.py` 와 같은 식 — depth warp 릴과 같은 카메라여야 한다),
  (2) 해상도가 절반(640x360)으로 적혀 있어 `fl_x/fl_y` 를 `recon cx / json cx` 배 한다,
  (3) frame0 가 회귀 결과라 정확히 소스와 같지 않아(bmx-bumps 실측 6 mm / 0.15도)
  `--frame0_tol` 기본값이 소스에 따라 갈린다 (뱅크 1e-6 / 예측 0.05).
  `--pred_kind ref` 로 같은 entry 의 뱅크 GT 도 뽑아 같은 눈금에서 대조한다.
- **`configs/bank/d220_dynpose_objcentric.json` — car_29a9a7d0 "그냥 track" 세대
  (2026-09-21).** d219(`--slot_whitelist arc` -> `track_pull_out_arc_right`)와 슬롯 하나만
  다르다: `static` 슬롯은 `route_presets.py:342` 에서 `track_look_at`(추종 가능할 때) /
  `static_look_at`(아닐 때) 로 갈리므로, 사용자가 말한 "그냥 track" 이 곧 이 슬롯이다.
  이 씬은 `center_drift_u` 1.5431 로 `--track_min_drift_u` 0.05 를 넘어 `track_look_at`
  하나가 나왔다. 나머지(d185 상속, anchor 못 박기, `--free_moving off`, `--target_variants 1`)
  는 d219 와 같다. 이 config 는 드라이버(`tmp/d219/run_d219.py --tag d220 --slot static`)가
  템플릿에서 생성한 것이다 — 요청마다 config 를 손으로 복사하지 않기 위한 것이고,
  생성물을 커밋해 두는 이유는 뱅크가 어떤 설정으로 구워졌는지 남기기 위해서다.

### Fixed
- **`viser_cloud.py` 가 잘못된 env 에서 cloud 를 다 읽은 뒤에야 죽던 것 (2026-09-21).**
  이 스크립트는 env `vista4d`(viser 1.1.0) 용인데 `latentcam` 의 viser 는 1.0.30 이라
  `add_line_segments(thickness=...)` 를 안 받는다. 실패 지점이 `draw_line` 이라
  **cloud.npz(1.4 GB)를 다 읽은 뒤** TypeError 가 났다 — 잘못된 env 로 띄우면 몇 분 기다린
  끝에 죽는다. `require_viser_thickness()` 를 `parse_args()` 직후로 당겨 0.6초에 멈추고
  올바른 python 으로 된 실행 명령을 그대로 찍는다. 호환 shim 을 넣지 않은 이유: 1.0.30 의
  `line_width` 는 단위가 **screen 픽셀**이라 이름만 바꿔 끼우면 world 0.007 이 0.007 픽셀이
  돼 선과 프러스텀이 통째로 안 보인다 (아래 "프러스텀이 통째로 안 보이던 것" 과 같은 증상) —
  조용히 깨진 화면보다 멈추는 게 낫다. `viser_frame.py` 는 thickness 를 안 쓰므로 1.0.30
  에서도 돈다 (`gui.add_image` / `.image` / `.max` 대입 전부 확인).
- **`run_d215.py` 세대 축이 molmo2 캐시·override·eval 폴더까지 안 오던 것 (2026-09-21, D224).**
  `MOLMO_CACHE`/`OVERRIDE` 는 모듈 상수라 **import 시점의 d215 값**이 박혔고 `eval_dir()` 은
  이름에 `d215_` 를 하드코딩하고 있었다. 그대로 두면 `--generation d224` 로 불러도 캐시는 d215
  자리에 굽고, eval 은 `d215_s42__last` 가 이미 있다며 **건너뛰고**, 릴은 그 옛 예측을 그린다 —
  세 단계 전부 rc=0 이라 안 들킨다. 호출 시점에 푸는 함수(`molmo_cache()`/`override_path()`)로
  바꾸고 eval 폴더 이름에 세대를 물렸다 (`f"{GENERATION}_s{seed}__last"`).
- **`configs/bank/d224_forced.json` 이 track 게이트를 못 끄던 것 (2026-09-21, D224).**
  `--track_dynamic_only` 를 인자 목록에서 **빼기만** 했는데, 이 인자는
  `sample_camera_bank.py:1500` 에서 `action="store_true", default=True` 라 빼도 켜진 채다.
  그 결과 mountain-hike 가 지목한 4개 중 `track_dolly_in`/`track_push_in_arc_left` 둘이
  route 는 통과하고 **뱅크에서만 조용히 빠졌다** (`bank.json` 의 `follow_gains:["0"]`,
  변이 10개가 preset 2종). 끄는 스위치는 `--no_track_dynamic_only` 다. 고친 뒤 4대 전량 나온다.
- **`viser_cloud.py` 기동 `--pin` 여러 개가 전부 같은 색이던 것 (2026-09-21).** 같은 날
  pin 색을 `target start` 피커 스냅샷으로 바꾼 것의 부작용이다 — 스냅샷은 "방금 그 색으로
  보던 궤적이 pin 하는 순간 튀지 않게" 하려는 것인데, 기동 시엔 피커를 바꿀 틈이 없어
  `--pin crane_up/gt crane_up/s42` 가 둘 다 (255,40,40) 이 됐다 (실측). 여러 대를 구분한다는
  pin 의 목적 자체가 깨지므로 **기동 `--pin` 만 `PIN_COLORS` 순환**으로 되돌렸다.
  GUI `pin current` 는 스냅샷 그대로다.
- **`viser_cloud.py` 프러스텀이 통째로 안 보이던 것 — `line_width` 는 폐기된 별칭이었다
  (2026-09-21).** 바로 앞에 넣은 `apply_cam_lw()` 가 `handle.line_width = 0.02` 로 굵기를
  먹였는데, viser 1.1.0 에서 그건 `thickness` 의 **폐기된 별칭**이고 대입하는 순간
  `thickness_units` 를 `"screen"` 으로 못 박는다 (예전 `line_width` 가 픽셀이었으니 그 뜻을
  유지하려고 — 라이브러리 주석에 그렇게 적혀 있다). 프러스텀은 `thickness=0.02`
  **world** 로 만들어졌으므로 같은 숫자가 0.02 **픽셀**로 재해석돼 화면에서 사라졌다.
  경로선은 살아 있었는데, 그쪽은 생성 시 `thickness=` 인자로 world 값을 받고 슬라이더를
  건드리기 전엔 `apply_path_lw()` 가 안 돌기 때문이다 — "path 만 보인다"는 증상이 여기서 나왔다.
  `.thickness` 에 직접 대입하도록 고쳤다 (`apply_cam_lw` / `apply_path_lw` 둘 다).
  `dir(handle)` 에 `thickness` 가 안 보이는 게 함정이다 — 동적 prop 이라 런타임에만 있다.

### Changed
- **`viser_cloud.py` 가 `moving` 플래그 대신 `dyn_*` + track 유무로 OBB 를 애니메이션한다
  (2026-09-21).** `moving` 은 **절대 임계**(`--track_min_drift_u` 0.05)로 정해져서, 작은 물체가
  자기 몸 길이의 몇 배를 움직여도 static 으로 떨어진다 — snow-dog 의 dog 은 track drift
  0.0318 u 인데 자기 extent 가 0.0103 이라 **3.09 배**를 움직였는데도 `moving=False` 다.
  그러면 뷰어가 시간 median OBB 한 개만 그려서 "박스가 개를 따라가는가"를 아예 볼 수 없다 —
  그걸 보려고 띄우는 화면인데. 번들 19 씬 중 **5 씬이 moving 노드 0개**다
  (avocado-slice / camera-lens / hike / mountain-hike / snow-dog). snow-dog 은 이 변경으로
  `0 dyn + 3 static` -> `98 dyn + 1 static` 이 됐다. **예전 동작은 `--obb_anim moving`.**
- **`viser_cloud.py` 가 선 굵기보다 작은 OBB 를 기동 시 알린다 (2026-09-21).** snow-dog 의
  `dyn_1`(dog) 은 extent 0.0103 인데 기본 굵기가 `cam_scale x 0.20` = 0.0110 이라 **자기
  크기의 1.07 배** 굵기로 그려졌다. 박스가 점으로 뭉쳐 "OBB 가 안 보인다"로 읽히고, 원인이
  데이터(cm 단위 OBB)라는 게 드러나지 않는다. 노드 id 와 extent 를 찍고 `OBB thickness` 를
  내리거나 `labels` 로 위치를 읽으라고 안내한다.
- **`exec/run_gendop_eval.py` 기본값이 `--raw` + `--no_scale_token` (2026-09-21, D222).**
  사용자 지시("gendop 돌릴때 rmax 곱하면 안되고 raw 로 normalized 되어서 나오는 원본 코드
  그대로 나온걸 저장해서 써야해"). 지금까지는 GenDoP 출력에 우리 쪽에서 rmax 를 곱해 미터로
  되돌렸는데, 그건 원저자 코드에 없는 후처리라 베이스라인이 우리 가정을 타게 된다.
  eval_dir 이름도 `eval_dir_gendop_text_p49_raw_noscale` 로 갈라 예전 산출물과 안 섞이게 했다.
- **`results/20260921_d215_complexall/run_d215.py` 에 세대 축 + `--force_presets_map`
  (2026-09-21, D224).** 드라이버가 d215 한 세대에 못박혀 있어서, 지목 preset 을 구우려면
  스크립트를 통째로 복사해야 했다 (CLAUDE.md §"실험별 차이는 설정으로"). `--generation` /
  `--bank_dir` / `--config` / `--corpus_root` / `--seg_prefix` / `--meta_csv` / `--tmp` 를 인자로
  올리고, `--force_presets_map` 에 `{씬: "preset1,preset2"}` JSON 을 주면 `bake_configs()` 가
  **씬마다** base config 를 복사해 그 씬의 `--force_presets` 만 덧붙인 뒤 `run_bank.py` 를 씬별로
  돌린다 (`run_bank.py` 는 config 하나를 영상 목록 전체에 적용하므로 씬별로 다른 preset 을 못 준다).
  파생 config 를 쓸 때 `extends` 를 절대경로로 박는다 — `run_bank.load_config` 가 `extends` 를
  **원본 config 폴더 기준**으로 푼다. 인자를 안 주면 예전과 비트 동일(한 벌 실행).
- **`viser_cloud.py` 프러스텀 화각이 카메라 K 대신 고정 60도 (2026-09-21).** 소스/예측의
  자기 화각을 쓰면 망원 씬에서 프러스텀이 바늘처럼 길어져 "이 카메라가 어디에 있나"를 가늠할
  수가 없다 — bmx-bumps 소스 vfov 17.8°(fy 2293 @ 720p), camel 16.4°. `probe camera` 는 이미
  같은 이유로 `PROBE_FOV_DEG = 60` 을 쓰고 있었는데 정작 본편 프러스텀만 K 를 쓰고 있었다.
  소스·target·pin 전부에 걸린다. arm 별 focal 차이(s42 2287.88 vs recon 2293.41)는 info
  패널의 `fx` 로 읽는다 — 그림에서 자리를 못 읽는 대가로 얻을 정보가 아니다.
  `add_frustums`(GL↔CV 규약의 단일 출처)는 손대지 않고 만든 뒤 `.fov` 를 대입한다.
  GUI `view > camera vfov (deg)` 슬라이더 + `--cam_fov_deg`, **예전 동작은 `--cam_fov_src`.**
- **`viser_cloud.py --bundle` — d221 번들을 씬과 같이 본다 (2026-09-21).**
  `results/20260921_d221_bundles/<scene>/` 를 통째로 올려 `<preset>/cameras/{gt,s42,s1234,
  s2026,gendop}.npz` 를 preset x arm 으로 펴서 기존 motion 슬라이더에 꽂는다 (라벨
  `<preset>/<arm>`, bmx-bumps 3x5 = 15개). `cloud.npz`/`scene_graph.json` 도 **번들 폴더에서**
  읽는다 — 번들 graph 는 그 세대의 스냅샷이라 `out/` 을 다시 구운 뒤에도 그 카메라를 낳은
  씬과 같이 볼 수 있다. `--bundle_presets` / `--bundle_arms` 로 목록을 줄인다.
  **좌표 변환이 없다**: `cam_c2w` 는 이미 recon world 절대 pose·절대 미터이고 recon world
  원점이 소스 frame0 카메라다 (bmx-bumps 실측 `meta_cam_c2w[0] == I`, 8.9e-8). 그 증거로
  `gt.npz` 가 뱅크 변이 `hole_bank_d215/dyn_0__crane_up__hole0.2` 와 위치 2.2e-7 로 일치한다.
  앵커를 한 번 더 곱하면 궤적이 두 번 옮겨진다 (`bank_to_vista4d_cams.py` docstring 이 이
  가정의 단일 출처다). 프러스텀 화각은 **arm 자기 focal** (s42 fx 2287.88 vs recon 2293.41)
  이지만 `jerk p95` 는 소스 focal 로 정규화한다 — arm 마다 분모가 다르면 숫자를 비교할 수
  없다. info 패널은 `caption.json` 을 그대로 읽는다 (그 파일이 `variant_id`/`tau_max`/
  `hole_fraction`/`subject_in_frame` 을 들고 있어 `bank.json` 자리를 메운다).
- **`viser_cloud.py` target 궤적이 시간 gradation (frame 0 빨강 -> 마지막 파랑), 소스 카메라는
  기본 꺼짐 (2026-09-21).** 단색이면 프러스텀 49대(stride 2 면 25대)가 전부 같은 색이라
  시작과 끝이 구분되지 않아서, 궤적을 눈으로 보고도 어느 쪽으로 흐르는지(dolly_in / dolly_out)
  판정이 안 됐다. 프러스텀과 경로선이 **같은 램프**를 쓴다 — 따로 계산하면 `--cam_stride`
  downsample 탓에 프러스텀 i 의 색과 그 자리를 지나는 선의 색이 어긋나 "색 = 시간" 약속이
  깨진다. 경로선은 viser 의 per-point `colors` (N,2,3) 로 꺾은선 하나에 gradation 을 얹었다
  (선을 프레임별로 쪼개지 않는다). 새 GUI: `camera colors > target gradation` 체크박스 +
  `target start` / `target end` 피커 (`target (pred)` 를 대체). 기동 플래그는
  `--plan_color_start` / `--plan_color_end`.
  **pin 은 gradation 을 안 받는다** — gradation 은 "궤적의 어디쯤"(시간), pin 색은 "어느
  변이"(정체) 라 축이 다르고, pin 까지 램프로 칠하면 여러 대를 구분한다는 pin 의 존재
  이유가 사라진다. pin 색은 `target start` 피커의 스냅샷이다.
  소스 카메라는 보려는 게 거의 항상 target 인데 49대가 원점 근처에 뭉쳐 앉아 그걸 덮어서
  껐다. 새 체크박스 `view > source cameras` 가 소스 **프러스텀과 경로선을 같이** 끈다 —
  `paths` 하나로만 묶여 있으면 소스를 끈 상태에서 paths 를 켰을 때 "끈 카메라의 궤적"만
  화면에 남는다. **예전 동작은 `--source_on --no_plan_gradient --plan_color 255,140,40`.**
- **`viser_cloud.py` 경로선과 probe 카메라가 기본 꺼짐 (2026-09-21).** 둘 다 프러스텀보다 눈에
  먼저 들어와 정작 보려는 카메라 자세를 덮는다 — 경로선은 49프레임 꺾은선 3~4개,
  probe 는 gizmo 화살표가 원점 근처 소스 프러스텀을 가린다. GUI `view > paths` 체크박스가
  새로 생겼고 (소스·target·pin·subject track 전부를 한 번에), probe 는 기존
  `show frustum`/`show gizmo` 의 초기값만 뒤집었다. **예전 동작은 `--paths_on` / `--probe_on`.**
- **`viser_cloud.py` `dynamic: all frames` 체크박스 -> `dynamic frames` 드롭다운 (2026-09-21).**
  `current frame`(기본) / `interval` / `all frames` 세 갈래. 체크박스 시절엔 중간이 없어서
  "1장 아니면 49장"이었는데, 궤적을 겹쳐 보려면 띄엄띄엄이 필요하다 (49장 전부는 움직이는
  물체가 49개 복사본으로 번져서 아무것도 안 보인다 — 모듈 docstring 의 4D 설명 그대로).
  기본값 `current frame` 은 예전 체크박스 해제 상태와 **화면이 같다**. 동적 점군과 동적 OBB 가
  **같은 집합**을 쓴다: 점만 띄엄띄엄 켜지고 박스는 한 장이면 어느 프레임의 박스인지 대응이
  안 보인다. 자매 스크립트 `viser_scene.py` 가 이미 쓰던 구성을 옮겨 온 것이라 두 뷰어의
  `view` 폴더가 이제 같은 손잡이를 갖는다.
- **`viser_cloud.py` OBB 색 반전 — 동적이 하늘색 (2026-09-21).** `(255,70,190)` 자홍/
  `(80,200,255)` 하늘색 이던 것을 **동적=하늘색 `(80,200,255)` / 정적=청록 `(0,200,170)`** 로
  바꿨다. 보는 대상은 거의 항상 동적 subject 인데 눈에 먼저 들어오는 색이 정적 배경 박스에
  붙어 있었다. 정적을 같은 하늘색으로 두면 "이 박스가 따라 움직여야 하는가"를 못 가르므로
  청록으로 민다 (snowboard 는 동적 5 / 정적 4 라 두 계열이 늘 같이 떠 있다).
  `--obb_color_dyn` / `--obb_color_static` (`"R,G,B"`) 로 덮는다.
- **`viser_cloud.py` "현재 프레임" 1.6배 프러스텀이 기본 꺼짐 (2026-09-21).** 소스·target·pin
  세 계열 모두. 같은 자리의 일반 프러스텀 위에 큰 것이 겹쳐 앉아, frame 슬라이더로 궤적을
  훑으면 **카메라가 두 대인 것처럼** 보였다 — 지금 프레임은 슬라이더 숫자와 동적 점군으로
  이미 읽힌다. 켜는 건 `--now_cams`; 꺼져 있으면 `camera colors` 의 `source now` /
  `target now` 피커도 같이 비활성이다 (가리킬 프러스텀이 없는 위젯을 눌러 보게 두지 않는다).
- **`viser_cloud.py` pin 색이 `target (pred)` 피커를 따라간다 (2026-09-21).** 예전엔
  `PIN_COLORS` 순환이었는데, 방금 그 색으로 보던 궤적이 pin 하는 순간 팔레트 색으로 튀어
  대조가 끊겼다. 이제 **pin 하는 시점의 피커 색을 스냅샷**으로 뜬다 — 여러 대를 구분하려면
  피커를 바꿔 가며 pin 한다 (구분을 자동으로 주는 대신 사용자가 준다). 예전 동작은
  `--pin_palette`.
- **`viser_cloud.py` OBB `labels` 기본 꺼짐 + `OBB thickness` 기본 0.06 -> 0.20 (2026-09-21).**
  노드가 9개면 라벨 글자가 서로 겹쳐 읽히지도 않으면서 박스를 가린다. 굵기는 0.06 이면
  점군 위에서 박스 모서리가 거의 안 보였다 (단위는 `cam_scale` 배율).

### Added
- **`configs/bank/d219_dynpose_objcentric.json` — "영상 하나 + preset 하나" 요청용 세대
  (2026-09-21).** 사용자가 릴에서 영상을 집어 "이 영상으로 `track+arc right` 로 돌려줘" 라고
  할 때 쓴다. `d185_dynpose100k_grid5` (= D200 학습 분포) 를 그대로 물려받고 **route 만**
  좁힌다: `--anchor_ids_file` 로 피사체 못 박기 + `--slot_whitelist <슬롯 하나>` +
  `--slot_plan full` + `--free_moving off` + `--target_variants 1`. dynpose 판 d215 다.
  재굽기가 필요한 이유는 게이트가 아니라 **예산**이다 — 요청받은 슬롯이 d185 라우팅의
  `backfill` 에 있으면 씬당 카메라 5대 안에 못 들어와 뱅크에 아예 없다 (car 씬 실측: arc 가
  backfill, 구워진 6대는 dolly_out/track_orbit_left/pan_left/crane_up/stat_0×2).
  좌우(`*_arc_right` vs `_left`)를 인자로 강제하는 자리는 없다 — route 의 `source_lateral`
  에서 나오는 `away_side` 가 정한다.
- **`viser_cloud.py` GUI `obb` 폴더 + `view` 폴더 손잡이 복원 (2026-09-21).** `viser_scene.py`
  에만 있던 것들을 옮겨 왔다 — `viser_cloud.py` 에서 **지워진 적은 없다**(그 파일 전체 이력이
  7커밋이고 전부 추가다). 새로 생긴 것:
  - `obb` 폴더: `dynamic OBB` / `static OBB` / `labels` 개별 체크박스(예전엔 마스터 하나),
    `dynamic color` / `static color` rgb 피커, `OBB thickness` 슬라이더.
  - `view` 폴더: `fps`(재생 속도 — 예전엔 `time.sleep(0.08)` 상수), `range start` / `range end`,
    `frame interval (every N)`, `camera thickness`, `path thickness x`.
  - **OBB 색 피커가 이제 가능한 이유**: 드래그마다 249개를 다시 그리는 대신 **버전 도장**
    (`obb_version`)을 찍고 `obb_show` 가 "보이게 되는 순간"에만 빚을 갚는다. `current frame`
    모드면 매번 9개뿐이라 즉시 돈다 (`all frames` + 드래그만 여전히 무겁고, 그건 코드에
    적어 뒀다). 이전 항목의 "OBB 는 GUI 피커를 안 준다"를 뒤집는다.
  - **굵기는 다시 그릴 필요가 없다** — `thickness` 는 line/frustum handle 양쪽에서 갱신되는
    프로퍼티다 (`colors` 만 아니다). **`line_width` 가 아니다** — 위 Fixed 항목 참고.
    단위가 셋 다 다르다: 프러스텀은 world 절대값, OBB 는
    `cam_scale` 배율(씬마다 scale 이 100배 다르다), 경로선은 **선별 기준값의 배율**(소스 0.08 /
    plan 0.10 비율이 슬라이더를 밀어도 유지된다).
  - 경로선 배율을 GUI handle 이 아니라 dict(`lw`)로 들고 있는 이유: 소스 경로선은 GUI 를 만들기
    **전에** 그려져서 그 시점에 슬라이더를 읽으면 없다. 콜백이 dict 를 갱신한다.
  - 경로선은 `state["handles"]` / `pin["handles"]` 에 **안 담고** `lines` 로만 관리한다 —
    양쪽에 담으면 `drop_line` 과 일괄 remove 가 같은 handle 을 두 번 지운다.
- **`viser_cloud.py` GUI `obb > node` 드롭다운 + `--obb_node` (2026-09-21).** 노드 하나만
  남긴다 (`all` 이면 전부). snowboard 만 해도 동적 5 / 정적 4 라 전부 켜면 **어느 박스가 지금
  보는 subject 인지** 고를 수가 없다 — 점군 안에서 박스들이 서로 겹쳐 보인다. 기동 시
  고정하려면 `--obb_node dyn_0`. 배선은 `obb_entry` 에 `node` id 를 싣고 `obb_show` 가
  `node_on()` 으로 걸러 내는 방식이라, 기존 `dynamic OBB`/`static OBB` 체크박스와 **AND** 로
  합쳐진다 (둘 다 통과해야 보인다). 라벨도 `(node_id, handle)` 튜플로 바꿔 같은 게이트를 탄다.
- **`viser_cloud.py` GUI `camera colors` 폴더 + 색 플래그 (2026-09-21).** 지금까지 색을 바꿀 수
  있는 카메라는 probe 뿐이었는데, 정작 대조하는 건 **gt(소스) 와 pred(활성 target)** 다.
  피커 4개 — `source (gt)` / `source now` / `target (pred)` / `target now`. 계열마다 둘인 이유:
  "현재 프레임" 프러스텀은 크기(1.6배) **와 색** 둘로 구분되는데 하나로 합치면 frame 슬라이더를
  밀 때 어느 것이 지금인지 다시 못 읽는다. 기동 기본값은 `--src_color` / `--src_now_color` /
  `--plan_color` / `--plan_now_color`, 안 주면 예전 색 그대로다 (회색/초록, 주황/진주황).
  - **경로선은 `remove` 후 다시 `add` 한다** — viser 1.1.0 의 `LineSegmentsHandle` 은
    `line_width/name/position/remove/visible/wxyz` 만 내놓고 `colors` 가 없다. 프러스텀만
    `.color` 대입이 먹는다. 같은 이름으로 다시 그리므로 씬 트리에 중복이 안 남는다.
  - **OBB 는 GUI 피커를 안 준다** — 동적 박스가 노드×프레임이라 snowboard 만 245개고, 위의
    remove+re-add 를 드래그마다 245번 해야 한다. CLI 플래그만 둔다.
  - `select()` 는 색 상수가 아니라 **피커의 현재 값**을 읽는다. 안 그러면 motion 을 갈아끼우는
    순간 사용자가 고른 색이 기본색으로 되돌아간다.
- **`eval_collision_rate.py` 에 `vista_d215` 코퍼스 (2026-09-21).** 루트는 `vista_d121` 과 같지만
  **코퍼스가 다르므로 entry 인덱스의 뜻이 다르다** — d121 arm 을 여기 섞으면 안 된다
  (`variant_id` 가 코퍼스 키가 아니듯 entry 인덱스도 아니다). `arms` 엔 `gt` + seed 42 하나만
  박아 두고 다른 seed 는 `--extra_eval_dir s1234=...` 로 붙인다.
- **`route_presets.py --anchor_ids_file` + `configs/bank/d215_vista_objcentric.json` (2026-09-21).**
  `{"<video>": ["dyn_1", ...]}` JSON 한 장으로 씬마다 anchor 를 못 박는다. **안 주면 기본값
  `""` = 기존 `pick_anchors` 경로 그대로**(비트 동일).
  - 왜: `pick_anchors` 는 `max_area_frac` **면적 순**으로 고르는데, 사람이 릴을 보고 고른
    피사체는 **이동량(`center_drift_u`) 순** 1등이다. keeper 17 씬 실측에서 **9 편(53%)** 이
    서로 다른 노드를 가리켰고 그중 **5 편은 면적 1등이 아예 `stat_*`**(정지 배경)였다
    (car-roundabout / snowboard / soapbox / drive-desert / magnifying-glass / snow-dog /
    hike / mountain-hike / avocado-slice).
  - **문턱(`--anchor_min_drift_u`)으로는 못 고친다** — 그건 후보를 자를 뿐 남은 것들의
    *순서*는 여전히 면적이라, 문턱을 넘긴 큰 정지 물체가 그대로 1등이다.
  - 파일 경로 하나를 받는 이유: `run_bank.py` 의 `route.args` 는 세대 config 하나에서 전
    영상에 **공통으로** 붙으므로 per-video 값을 인자로 못 넘긴다. 목록에 없는 영상은
    `None` 을 돌려줘 그 씬만 예전 선택 규칙으로 돈다.
  - 목록에 있는 영상은 `--max_*_anchors` / `--min_anchor_sep` / `--anchor_min_drift_u` /
    `--anchor_require_frame0` 를 **전부 우회**한다 — 사람이 이미 고른 노드라 다시 거를 이유가
    없고, 걸러지면 그 씬이 조용히 다른 피사체로 구워진다.
  - `d215_vista_objcentric.json` 은 `d202w` 를 물려받아 **route 만** 바꾼다:
    `--slot_whitelist advance,recede,arc,orbit,vertical,static` (= `rotate`(pan_*, targetless)
    와 `lateral`(truck_*, aim=free — task #134) 제외), `--free_moving off`,
    `--track_mode add --track_min_drift_u 0.05`. 문턱은 tau 단계(`--track_dynamic_only
    --track_min_drift_u 0.05`, d185 상속)와 **같은 값**이어야 한다 — 다르면 라우팅이 붙인
    track 슬롯을 뱅크가 조용히 버린다(D166).
  - tau 블록도 한 줄 다르다: **`--min_subject_area` 0.005 -> 0.001**. 1차 굽기에서 17 편 중
    **6 편이 `no_surviving_anchors` 로 통째로 빠졌는데**, 이유는 사람이 고른 그 피사체가 소스
    frame 0 에서 작아서였다 — snowboard 0.00151 / soapbox 0.00113 / drive-desert 0.00440 /
    mountain-hike 0.00388 / avocado-slice 0.00222 (전부 0.005 미만), magnifying-glass 0.0.
    기본 세대는 면적 1등 anchor 를 쓰니 이 컷에 안 걸리지만 D215 는 anchor 를 사람이 못 박으므로
    컷을 피사체에 맞춰 내린다. **magnifying-glass 는 0.0 이라 이 값으로도 못 살린다**
    (frame 0 에 아예 안 보인다 = 조준할 것이 없다).
- **`gendop_release_infer.py --batch_size` (+ `run_gendop_eval.py --batch_size` 배선) (2026-09-21).**
  한 번의 `model.generate` 에 엔트리 N 개를 같이 넣는다. **기본 1 = 기존 동작(비트동일)** 이라
  예전 호출은 그대로다.
  - 왜: 생성은 `10*pose_length+1`(=491) 스텝 autoregressive 디코드인데 B=1 이면 GPU 가 논다.
    실측 **17.8 entry/min (3.37 s/entry), GPU util 26%** (dynpose d200 test 런, 최근 300개 기준).
    디코드 스텝 수는 B 와 무관하므로 배치는 거의 그대로 배수 이득이다.
  - GenDoP 리포는 여전히 **0줄 수정** — `core/models.py:283 generate` 는 `assert B == 1` 이
    이미 주석 처리돼 있어 B>1 을 받는다. `prefix_allowed_tokens_fn` 도 batch_id 별로 돈다.
  - **전제: `forbid_eos` 가 켜져 있어야 한다.** EOS 를 허용하면 엔트리마다 길이가 달라지고
    먼저 끝난 시퀀스가 `pad_token_id=0` 으로 채워지는데, `models.py:358` 이 전 토큰에서 3 을
    빼 `-3` 을 만들어 `:359 assert np.all(tokens >= 0)` 이 죽는다. 그래서 `--batch_size > 1`
    인데 forbid_eos 가 꺼져 있으면 **조용히 터뜨리지 않고 1 로 되돌린다** (사유를 찍는다).
    `pose_length != 30` 이면 forbid_eos 가 auto-on 이라 49-포즈 런은 그대로 배치된다.
  - 이어달리기는 이미 공짜다 — 출력이 엔트리당 `.npz` 고 `path.exists` 스킵 가드가 있어
    같은 `--out` 으로 다시 띄우면 남은 것만 돈다. RNG 는 `generate_mode='sample'` 이라 배치
    경계가 바뀌면 같은 엔트리도 다른 샘플이 나온다 (재개가 원래 갖고 있던 성질과 같다).
    `batch_size` 는 `config.json` 에 적는다.
- **`eval_subject_in_frame.py --merge` 에 `--scenes` 필터 + arm 별 씬 수 경고 (2026-09-20).**
  전량 샤드가 이미 있으면 표본(200 씬) 표는 다시 렌더할 필요가 없다 — 같은 행을 거르기만 하면
  되고 수치는 표본을 따로 돌린 것과 같다. `--merge` 없이 쓰는 기존 경로는 **비트 동일**
  (`wanted is None` 이면 분기 자체가 없다).
  - 서로 다른 작업의 샤드를 합칠 때(우리 5 arm 만 돈 샤드 + 베이스라인 6 열만 돈 샤드)
    한쪽이 덜 끝나 있으면 열마다 분모가 달라진다. 합친 뒤 **arm 별 씬 수**를 찍고, 어긋나면
    `[경고]` 를 낸다 — 조용히 지나가면 같은 표로 읽힌다.
  - `report["scenes_file"]` 에 표본 파일 경로를 남긴다 (`--scenes` 는 산출물 옆에 "어떤
    표본이었나"가 남아야 한다는 기존 규칙과 같은 이유).
- **`eval_collision_rate.py` 에 `dynpose_d200` 코퍼스 + `--scenes` / `--extra_eval_dir` /
  `--per_scene_max` (2026-09-20).** D200 5 arm 의 testset 충돌률을 재려고 붙였다.
  기존 `vista_d121` 경로는 **비트 동일** — 새 키(`eval_data`/`graph_root`)는 코퍼스 dict 에서
  없으면 예전 상수(`Vista4D-Eval-Data`, `out/`)로 떨어지고, 새 인자 기본값은 전부 무동작이다.
  - 코퍼스마다 recon 루트와 scene_graph 루트가 다르다 — d200 은
    `DynPose-100K` + `out_dynpose`. `eval_data` 는 **`eval_data/` 의 부모**를 적는다
    (`scene_graph/io.py:88` 이 다시 붙인다. `run_gendop_eval.py:60-63` 에 같은 함정이 기록돼 있다).
  - `cloud.npz` 는 안 읽는다. 점군은 recon depth 에서 직접 세우고 `scene_graph.json` 에서는
    `S` 만 읽으므로 D178 의 cloud 삭제와 무관하다 — `--cloud_source` 같은 게 필요 없다.
  - `--scenes FILE` 로 D205 의 200 씬 표본만 잰다. 5,144 엔트리 × 1,017 씬 전량은 비싸고,
    같은 표본을 써야 `subject_in_frame` 표와 열을 나란히 놓을 수 있다.
  - `--per_scene_max` 는 **출력만** 자른다 (JSON `by_scene` 은 전량). 200 씬이면 씬 블록이
    200 개 찍힌다.
  - 실행 전 200 씬 전부에 `scene_graph.json` / `recon_and_seg` / `depths` / `seg_instances`
    가 있는지 확인했다 (결손 0). 중간에 죽지 않게 하려고 스킵 분기를 넣는 대신 사전 검증을 택했다 —
    조용한 스킵은 "다 쟀다"로 읽힌다.

### Changed
- **`run_gendop_eval.py` `dynpose_d200.ours` 에 arm ⑤ `d200_molmo2_dec_l21` 추가 (2026-09-20).**
  ⑤ 가 14:34:49 에 `epoch_cap 50` 완주(rc=0)해 testset eval 을 돌릴 수 있게 됐다. 이 항목이
  빠져 있으면 D208 합산 score 가 **⑤ 없이** 9시간을 돌고 끝난다 — ⑤ 는 epoch 50 val 에서
  loss_traj / loss_latent / clatr fcd / caption fscore 4개 1등이라 비교표의 핵심이다.
  15:33 에 시작한 score 를 2분 만에 끊고 ⑤ 를 채운 뒤 재기동했다.
  - ⑤ 만 run 디렉토리 날짜가 다르다 (`20260919_172530_...`, 09-19 재기동본). 동명 디렉토리가
    5개 있고 `ckpts/last.pth` 는 이 하나뿐이라, 앞 4개와 같은 09-18 이름으로 찾으면 없다.

### Added
- **TRUMANS 전량 뱅크 세대 `d207T` (`configs/bank/d207_trumans_pilot.json`) (2026-09-20).**
  TRUMANS-Lite 191 chunk 을 **d185 라우팅 축**(`route_presets` grid2x2 슬롯)으로 다시 굽는다.
  기존 `hole_bank_k6_d132` 는 route 단계 없이 tau/fit 에 `--nodes dyn_0` 을 직접 박은 옛 합집합
  preset 이라 d200 코퍼스에 pooled 할 수 없다. 폴더 이름을 `d207T` 로 가른 것은 D105 원칙
  (게이트 규약이 바뀌면 이름을 바꾼다).
  - anchor 는 **사람(`dyn_0`) 하나만** — `route_presets.py` 에 `--nodes` 가 없으므로
    `--max_dynamic_anchors 1 --max_static_anchors 0 --max_anchors 1` 로 같은 결과를 낸다.
  - chunk 당 최대 3 변이(anchor 1 × grid 슬롯 2 + free-moving 1)라 `--target_variants` 와
    fit 의 `--fallback_target` 을 둘 다 3 으로 맞췄다. 어긋나면 fallback 이 못 채우는 자리를 계속 재시도한다.
  - `--cloud_source npz` — TRUMANS `cloud.npz` 는 `--scene_scale_mode points_first_cam
    --scene_scale_stride 1` 로 구워져 있고, memory 경로로 다시 구우면 그 스케일 인자를 안 받아 `S` 게이지가 달라진다.
  - `--collision_source both` (d132 상속) — `.blend` 가 있어 `mesh_grid.npz` 가 소스 카메라가
    한 번도 안 본 벽·옆방까지 안다. d116 실측(chunk a00, 836 변이) depth 130 / mesh 357 / 겹침 0.
  - `stages` 에서 graph/cloud 를 뺐다. 191/191 편에 `.graph_s115` + `.cloud_s115` + `mesh_grid.npz` 가
    이미 있고(mesh GT 기반), 다시 지으면 같은 마커 아래 다른 게이지가 섞인다.
- **`trumans_gt_render.py --anim` — 프레임별 render job 을 animation job 한 번으로 (2026-09-20).**
  프레임마다 `bpy.ops.render.render()` 를 부르면 그 한 번이 Cycles 세션 하나라 씬을 통째로 다시
  device 로 올린다 (`use_persistent_data` 는 한 job 안에서만 먹는다). 카메라 pose 를 CONSTANT 보간
  keyframe 으로 굽고 `scene.frame_step` 을 맞춰 animation render 한 번으로 묶는다.
  - 실측(00add26c_a01 `_source`, 49 프레임 640×360 48 spp OPTIX, 같은 blend/pose):
    프레임별 job **272.6 s** (5.547 s/frame, first 제외) vs `--anim` **90.3 s** (1.84 s/frame) → **3.02×**.
  - 정확도: 픽셀 차이는 adaptive sampling 잡음 수준(meanAbs **0.0607/255**, maxAbs 24),
    카메라는 `c2w_opencv`/`c2w_blender_gl` maxAbs **4.768e-07** 로 일치.
  - **기본 off = 예전 동작 비트 동일.** `--passes rgb` + 균일 간격 프레임 + cycles 전용이라
    depth/index(프레임마다 엔진을 바꾼다)나 `--frame_list` 와는 assert 로 배타.
  - `render_meta` 에 `"anim"` 을 남긴다. `--anim` 일 때 프레임별 `timings_s` 는 job 총시간/프레임수라 합만 정확하다.
- **`bank_to_blender_poses.py --anim` / `--rgb_cdevice` (2026-09-20).**
  생성되는 `render.sh` 가 `trumans_gt_render.py --anim` 을 부르도록 배선. 기본 off 라 예전 `render.sh` 와 글자 동일.
  (플래그 이름이 `--cycles*` 로 시작하면 Cycles 애드온이 argv 를 prefix 매칭해 런을 죽인다 — 그래서 `--cdevice`/`--rgb_cdevice`.)

- **`sample_camera_bank.py` / `fit_hole_ladder.py` `--mesh_margin_autoclamp` (2026-09-20).**
  D207 1차 전량에서 fit 이 191 chunk 중 **11 편**에서 D47 legality assert 로 죽었다 —
  `--mesh_margin_frac 0.08` 이 만든 임계(0.16~0.30 m)가 **소스 카메라 자신의 mesh 여유**
  (0.10~0.28 m)보다 커서다. TRUMANS 는 실내라 카메라가 벽에 붙는 chunk 가 있고, 소스 카메라를
  불법으로 판정하는 임계는 충돌이 아니라 버그다.
  `--mesh_margin_autoclamp f` 를 주면 **그런 chunk 에서만** 임계를 `f × 소스여유` 로 내린다.
  이미 합법인 chunk 는 코드 경로가 그대로라 **기본값 0.0 은 물론 켜도 비트 동일**이다.
  내렸을 때는 `behind_context` 가 `mesh_margin_clamped=(before, after)` 를 반환하고 로그를 찍는다.
  - `configs/bank/d207_trumans_pilot.json` 의 `fit.args` 에 `0.9` 로 켰다. 10/11 편이 rc=0 으로
    복구됐다 (180 편은 손대지 않았다). 남은 `tru_0ab03928_a13_s3f0k6` 은 다른 assert
    (`소스 카메라가 mesh 격자에서 unreachable`)라 이 플래그로는 안 산다.
- **`run_gendop_eval.py` score 단계에 외부 베이스라인·표본·cloud_source 배선 (2026-09-20).**
  전부 기본값이 예전 동작이라 기존 런과 비트 동일이다.
  - `--extra_eval_dir LABEL=DIR` (반복 가능) — 우리 파이프라인 밖에서 만든 eval 폴더
    (E.T./DIRECTOR)를 같은 표에 올린다. `--arm none` 은 GenDoP arm 을 하나도 안 올린다
    (`arms=[]` 와 `arms=None` 을 `or ARMS` 로 못 가르므로 `stage_score` 쪽 분기를 고쳤고,
    infer/evaldir 에서 빈 리스트가 조용히 "전부"로 되살아나는 것은 assert 로 막았다).
  - `--scenes FILE` / `--out_tag` — D205 의 200 씬 표본(`tmp/d205/sample200_scenes.txt`)으로
    재서 그 표와 열을 나란히 놓는다. `--subject_occlusion` 도 같이 넘긴다.
  - `--cloud_source {npz,memory}`.
- **`gendop_preds_to_eval_dir.py --caption_dir` (2026-09-20).**
  `--caption_from ref` 일 때 캡션을 가져올 폴더를 따로 준다. 텍스트 조건을 갈아끼운 런
  (`--text_dir`)이 지표 단계에서 **모델이 받지 않은** 문장을 읽는 것을 막는다.
  `run_gendop_eval.py` 는 `--text_dir` 를 줬을 때 자동으로 같이 넘긴다. 기본값 None = ref 폴더.
- **`dynpose_gendop_inputs.py --text_only` (2026-09-20).** rgbd 루프와 symlink 를 건너뛴다. 기본 off.
- **`run_director_batch.py` (신규, 2026-09-20).** DIRECTOR(E.T.) 를 split 전량에 돌려
  `gendop_preds_to_eval_dir.py` 가 먹는 npz 를 낸다. 모델·CLIP 을 한 번만 올리고 16 entry 씩
  묶어 `Diffuser.sample()` 을 부른다 (`StackedRandomGenerator` 가 배치 원소마다 별도
  `torch.Generator` 를 쓰므로 `seeds=[seed]*B` 는 개별 실행과 등가 — 이어달리기도 안전).
  E.T. world(m) → scene-graph G(u) → 코퍼스 world 변환을 담고, **카메라 축 규약을 런마다 실측**해
  찍는다 (5,144 entry: 카메라 +z 와 char−cam 사이 각 mean 36.63° / median 27.97° → **OpenCV**.
  `run_director_vista.py` 에 "미검증"으로 남아 있던 항목이다).

### Changed
- **`run_gendop_eval.py` `dynpose_d200` 의 `eval_data` 를 `DynPose-100K/eval_data` 로 정정
  (2026-09-20).** d200 은 d185+d199 pooled = dynpose-100k 이라 recon 이 거기 있다. d137 까지
  쓰던 `DynPose-LBM/eval_data` 를 물려받는 바람에 1,017 씬 중 **107 씬**(두 코퍼스가 겹치는 몫)만
  잡혔고, 그 107 을 보고 "rgbd 입력이 10% 뿐"이라고 잘못 읽어 `text_only=True` 를 걸었다.
  실제로는 `video.mp4` / `depths/00000.exr` 둘 다 **1,017/1,017** 이라 `gendop_rgbd` 도 돌릴 수
  있다 — `text_only` 플래그는 남기되 이 코퍼스에서는 뗐다. score 단계도 이 루트로 recon 을 읽는다.
- **GPU 정책: TRUMANS 작업에 한해 GPU 5 사용 가능** (2026-09-20 사용자 지시, `CLAUDE.md` 반영).
  뱅크 굽기·Blender 렌더·TRUMANS 캡션용 vLLM 이 해당한다. `run_bank.py` 는 `BANK_GPU_ALLOW=5` 를
  줘야 `--gpu 5` 를 받는다 (없으면 `--gpu` ∈ `"01234"` assert). 6,7 은 여전히 금지,
  TRUMANS 가 아닌 학습/추론은 0~4 그대로.

### 측정했으나 넣지 않은 것
- **정적 모디파이어 베이킹 (`--bake_static`) — 되돌렸다 (2026-09-20).**
  geometry 의 91%(898,861 vert 중 821,806; `vase_03` 하나가 geometry nodes 로 792,481)가 local space
  에서 프레임 불변인데 부모 empty 가 애니메이션이라 매 프레임 재평가된다. 베이킹하면 `--anim` 에서
  90.3 → 88.6 s (1.9%), 프레임별 job 에서 272.6 → 258.8 s (5.1%). 둘 다 잡음 수준이라 코드를 전부 제거했다.
- **여러 preset 을 한 프로세스에서 렌더 — 기각.** steady state 프로세스 오버헤드가 preset 당 ~6.4 s
  (blend 로드 + Blender 기동 4.29 s; 첫 프로세스만 OptiX 워밍으로 21.7 s) 라 묶어도 ~5%.
