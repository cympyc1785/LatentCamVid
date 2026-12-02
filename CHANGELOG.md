# Changelog

저장소 **최상위** 문서·설정의 변경 기록. 하위 트리의 변경은 각자의 CHANGELOG 에 적는다 —
`camera_generation/dataset/CHANGELOG.md`, `camera_generation/latentcam/CHANGELOG.md`,
`video_generation/CHANGELOG.md`. 여기에 오는 것은 세 트리에 **걸쳐 있는 것**뿐이다
(`pipeline.md`, `README.md`, `.gitignore`, `CLAUDE.md`).

[Keep a Changelog](https://keepachangelog.com/) 규약을 따른다.

## [Unreleased]

### Added
- `dataset/cinesync/cs_paths.py` (11-26): CineSync 이전 뒤 경로표 한 곳 (CORPUS = CineSync/corpus [v6+TRUMANS 11,329편] · V6/TRU graph·eval·blend · rcx2/csx2/cxk corpus·graph·eval·gt·tag·clip) + `cloud_npz` (v6 cloud.npz 는 안 옮김 → 옛 out_dynpose_v5nd) + `remap_cfg` (옛 v6_full corpus 경로 → CineSync, `LCV_LEGACY_PATHS=1` 이면 그대로).
- `dataset/cinesync/migrate_move.py` (11-26): v6 (train+test)·TRUMANS (+Blender)·ReCam rcx2·CineScene csx2·CamxTime cxk 의 필요한 파일 (da3 화이트리스트·images_4·graph·eval_data·gt·GenDoP clip·tag 문장·umT5 캐시) 을 CineSync 로 `--stage plan|check|apply|undo` 이동 (os.rename, symlink 안 남김 — 사용자 지시), 가중치는 `_weights/` 로 복사. moves.log 로 되돌리기.
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `dataset/cinesync/build_extra.py` (R1125): `SRC_EVAL` 에 `dv_extra` (`/data1/cympyc1785/data/DV-Extra`, dynamicverse keep 2 편을 DynPose ingest 로 recon·SAM3 한 것) 추가.
- `dataset/fit/bank/fit_hole_ladder.py` · `sample_camera_bank.py` (R1125): `--no_render` (+`--no_render_fill`) — 렌더 없이 fit. subject 면적·화면 판정은 anchor OBB 8 꼭짓점 투영 bbox × fill, hole·가림·near_depth 는 nan. 기본 끔 = 예전 그대로. 파일럿 52 편: fit 시간 1.45 배 단축, 가림 게이트가 빠져 occlusion 으로 걸리던 변이 다수가 통과 (보고서 참고).
- `latentcam/utils/collision_guidance.py` · `scripts/eval_testset.py` · `conf/config.yaml` (R1125): `orb_mode=interval` + `collision_guidance_orb_k` — 첫 카메라부터 일정 간격 K+1 개 카메라로 구간별 회전 증분에 목표를 걸어 (구간마다 부족분만) 끝 프레임 급가속 없이 회전을 나눈다. 기본 end = 예전 그대로.
- `latentcam/utils/collision_guidance.py` · `scripts/eval_testset.py` · `conf/config.yaml` (R1125): `collision_guidance_orb_mode` — orbit 항 방식 `end` (기본, 끝 각만 → 뒤 1/4 급가속) · `profile` (프레임별 누적각) · `velocity` (프레임별 각속도) · `rotref` (처음 궤적을 subject 둘레로 누적각 비례만큼 더 돌린 목표 궤적에 위치·방향을 맞춤). 기본 end = 예전 그대로.
- `latentcam/main/dataset_dl3dv.py` · `conf/config.yaml` (R1125): `start_c2w_file` (JSON {data_name: world c2w 4x4}) — 시작 카메라를 직접 지정 (Vista 목표 카메라 첫 프레임 등). 기본 null = 예전 그대로.
- `latentcam/utils/collision_guidance.py` · `scripts/eval_testset.py` · `conf/config.yaml` (R1125): orbit guidance 항 `collision_guidance_lam_orb` · `collision_guidance_orb_target` — opt=norm 한 걸음에 λ_orb·relu(θ_t − sgn·θ)² 를 충돌 항과 같이 더한다 (θ = subject 중심 둘레 카메라 방위각 누적, θ_t = `x<k>` 처음 |θ| 의 k 배 또는 도). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): 데이터셋 `vista_eval` (Vista4D 평가 53 영상) 을 CineSync 빌드 원본으로 추가.
- `latentcam/main/dataset_dl3dv.py` · `conf/config.yaml` (R1125): `start_orbit_file` (JSON {data_name: yaw_deg}) — 주어진 시작 시점 G 에서 생성. 소스 frame-s 카메라를 subject 중심 (track frame 0) 둘레로 카메라 y 축 기준 yaw 만큼 돌린 자세를 G 로 두고 target 을 G 반복 (dummy) 으로 바꿔, track·box·dense depth 카메라·first_extrinsic 조건 좌표계를 통째로 G 로 다시 잡는다 (eval 은 E0=G 로 world 궤적을 쓴다, GT 지표는 무의미). 기본 null = 예전 그대로.
- `viz/render_cam_overlay.py` (R1124): 작업 JSON `multi_subject` — image 모드 (figure 정지 그림) 에서 subject 동적 점을 OBB 와 같은 간격 프레임 (0·12·24·36·마지막) 마다 겹쳐 그린다 (viser motion 레이어 스크린샷과 같은 형식). 기본 꺼짐 = 예전 그대로.
- `viz/render_cam_overlay.py` (R1121): 작업 JSON `static_edge_ratio`·`static_edge_band` (lbm.render R977 깊이 경계 flying pixel 제거를 job 별로) · `drop_sky_color` (+`sky_rmin`·`sky_bmin`) — 밝은 하늘색 점 (파랑 > 빨강+25, 빨강 > sky_rmin) 을 빼서 지면 위에 뜬 하늘 줄무늬 제거. 전부 기본 꺼짐 = 예전 그대로.
- `viz/render_cam_overlay.py`: 작업 JSON `cam_phase` ({라벨: [k, n]}) — 그 궤적의 frustum 을 k, k+n, … 번째만 (완전히 겹치는 궤적을 번갈아 색으로). 없으면 예전 (R1120).
- `viz/viser_cloud.py`: `--pin_phase k/n …` — pin 마다 보이는 프러스텀 중 k 번째부터 n 개마다만 표시 (완전히 겹치는 궤적 여러 개를 번갈아 다른 색으로). 비우면 예전 (R1119).
- `viz/viser_cloud.py`: `--pin_colors R,G,B …` — `--pin` 토큰 순서대로 pin 색 지정 (seed 별 R·G·B). 비우면 예전 순환 팔레트 (R1119).
- `viz/render_cam_overlay.py`: 작업 JSON `cam_colors` ({라벨: [R,G,B]}) — 있으면 그 궤적의 frustum·경로를 단색으로 (seed 별 R·G·B 비교 그림). 없으면 예전 빨강→파랑 그라데이션 (R1119).
- `viz/compose_compare_video.py`: 사건 표시 `marks.<arm>.box_uv` (overlay 칸 비율 u0,v0,u1,v1) — 있으면 overlay 칸은 칸 전체 대신 그 부위만 좁힌 점선 상자, 렌더 칸은 그대로. mp4 · PPT 층 둘 다 (R1116, TRUMANS 충돌 arm 은 render_fig `--proj_out` 으로 충돌 프레임 카메라 위치를 투영해 채움).
- `viz/pptx_layers.py`: 비교·ablation 영상과 같은 배치를 PowerPoint 요소로 (글자 · 금색 강조 · 테두리 · 칸별 영상 자동 재생 · 사건 표시 상자·글자 띠가 그 시각에 나타났다 사라지는 애니메이션). `build` 로 층 폴더 여러 개 → 슬라이드 덱 (python-pptx 필요) (R1114).

### Changed
- 12-02 Molmo2 캐시 (`latentcam_dynpose_v6_full/molmo2_cache`, 40 GB, 11,329 편) 를 `CineSync/corpus/molmo2_cache` 로 옮김 (`_migrate/moves.log` remv 행). `run_main_custom.py` 는 `cs_paths.CORPUS` 를 쓰고, `/dev/shm/molmo2_v6full_l21` 가 없으면 `corpus/molmo2_cache` 에서 읽는다. `keep/` 를 .gitignore 에 추가.
- 12-02 이전에서 뺄 것을 `/data1/cympyc1785/_nomove/` 한 곳으로 옮김 (삭제 아님, BASE 기준 같은 상대 경로). 대상: v6 images_4 10,106 편 (출처 `CineSync/corpus/SOURCE_images_v6.tsv`), v6 cloud.npz 1,024 (1.23 TB), tmp 정리 후보 23 dir + 낱개 로그 32, agent 부산물 15. `migrate_move.py --stage {plan,apply,undo}_nomove` (링크는 링크 자체만 옮김, `_nomove/_log/moves.log` 로 undo). `cs_paths.NOMOVE`(`$LCV_NOMOVE`)·`nomove()` 추가: `cloud_npz` 와 `dataset_dl3dv.scene_image_dir` 는 원래 자리에 없으면 `_nomove` 에서 찾는다.
- CineSync 최종 배치 (12-02): unseen 세트 → `CineSync/unseen/{recam,cinescene,camxtime}`, 옛 per-video schema·splits·vocab·itw `_build`/`_runs`·extra 세트 → `CineSync/_v1/`. `cs_paths` 에 `V1` 과 `_cs_layout` (옛 CineSync 경로 → 새 자리 규칙) 추가, `source`·`prep`·`keeper`·`newsubj`·`build_extra`·`usbuild`·`usvista`·`scenecap`·`datascale`·`cache_utonia_static`·`compose_compare_video`·`caption_preset_judge`·bank config 2 개의 CineSync 루트를 `_v1` 로.
- 루트 하나로 이전 가능 (12-02): `cs_paths.py` 가 REPO 를 파일 위치 기준으로, BASE=`$LCV_BASE` (기본 repo 부모)·CS=`$CINESYNC_ROOT`·conda=`$LCV_CONDA` 에서 정하고 `rebase()` 로 옛 `/data1/cympyc1785` 절대경로를 바꾼다. `hydra_cfg` remap 이 모든 config 문자열 rebase + VAE·umT5·CLaTr 를 `CineSync/_weights` 사본으로, `eval_testset --run` 은 results/<run> 이 없으면 `_weights/*/<run>` (평평한 last.pth) 로, `evsrc` 매니페스트는 상대경로(매니페스트 폴더 기준)·옛 절대경로 모두 해석. `ms5/xset.py`·`ms5/run.py`·`r878/run.py`·`blender_raycast.py`·`pred_collision_rate.py` 의 repo·conda·Blender·Qwen3-VL 경로를 cs_paths 로. `LCV_LEGACY_PATHS=1` 이면 전부 끔.
- CineSync 이전 경로 반영 (11-26): `latentcam/main/hydra_cfg._finalize_dict` 가 `cs_paths.remap_cfg` 로 dl3dv_root·seg_list·umT5 캐시를 CineSync/corpus 로 (저장된 run config 도). `ms5/xset.py`·`ms5/run.py`·`r878/run.py` 의 C6·PARTS·rcx2/csx2/cxk 입력 (COR/GRAPH/EVR·tag·clip) · TRUMANS graph/eval, `eval/{scene_score,subject_inview,box_sif}.py` --corpus·--graph_root·--eval_data 기본값, `lbm/blender_raycast.py` BLEND_ROOT → CineSync. `lbm/render.py`·`eval_subject_in_frame.py`·`scene_score.py` cloud.npz 는 `cs_paths.cloud_npz` 로 (없으면 옛 자리).
- `dataset/cinesync/newsubj.py` (R1125): ours·ours_seeds 생성의 umT5 를 CPU 고정 → GPU 기본 (`NEWSUBJ_T5_DEVICE=cpu` 면 예전 그대로). CPU 인코딩이 seed 마다 문장을 다시 인코딩해 GPU util 0 % 로 묶였다 — dv_ef51 31 문장 seed 당 sampling 128 s → 21.7 s. 같은 seed 결과는 bf16 수치 차로 위치 차 중앙 0.0098 · 최대 0.080 (정규화 단위).
- `viz/compose_compare_video.py` · `viz/compose_ablation_video.py`: 설정 `layers_out` (있으면 mp4 대신 PPT 층 = layers.json + 칸별 clip, 같은 좌표·사건 멈춤 시간축. 없으면 예전 그대로) (R1114).
- `lbm/render.py` · `viz/viser_cloud.py`: `--border_trim` (화면 가장자리 띠 = 높이·너비 비율의 static·dynamic·sky 점 제거, 검은 테두리 영상용, 기본 0 = 예전 그대로) (R1113).
- `viz/compose_compare_video.py`: 설정 `good_dashed` (true 면 사건 표시 때 초록 테두리도 점선, 기본 = 예전처럼 초록 실선) (R1112).
- `viz/compose_ablation_video.py`: 설정 `box_dashed` (true 면 사건 표시 때만 초록도 점선 — 장면 칸 `box_uv` 상자 · 렌더 칸 테두리; 평소 테두리는 실선 그대로, 기본 = 예전처럼 초록 실선) (R1112).
- `eval/pred_collision_rate.py --frames_col` (R1107): esdf 는 `unk_frames` (관측 안 된 곳 = 벽·바닥 속 / 장면 밖 프레임 번호) 열도 쓴다. --frames_col 을 안 주면 예전과 같은 열.
- `compose_compare_video`: `subject_points_in_frame` (subject 점 화면 안 비율) · `framing_events(good=, lost=)` 임계 인자. `eval/traj_jerk.py` 새로 (위치·회전 jerk), `mspost --stage jerk` (기본 GT 카메라 vs source 카메라, 생성 arm 은 `--jerk_arms`) (R1099).
- `compose_compare_video`: framing 사건 판정을 `obb_in_frame_counts`·`framing_events` 로 분리 (TRUMANS 판정은 그대로) — 실제 영상 장면에도 subject in/out of frame 표시; `render_cam_overlay`: `--frustum_vfov`/job `frustum_vfov` (frustum 고정 세로 화각, viser 60°) · job `frustum_viser` (viser 크기 규칙 0.03×첫 프레임 depth 중앙값) (R1099).
- `render_cam_overlay`: job `view` (viser 스크린샷 JSON 의 position·wxyz·fov·canvas) 로 관찰 시점 지정, job `stride` 로 frustum 간격; `compose_compare_video`: arm `fig_crop` (정규화 박스) 으로 가운데 칸을 잘라 넣기 (R1099).
- `viser_cloud --scene_json`: 장면 전환 (재기동) 사이에 GUI 값 전부와 장면별 브라우저 시점을 `tmp/viser_state/port<port>.json` 에 저장·복원 — 장면을 바꿔도 설정이 리셋되지 않고, 다시 돌아온 장면은 마지막 시점으로 (R1097).
- `viser_cloud`: 스크린샷 (`save PNG` · `screenshot all`) 마다 시점 JSON (position·wxyz·look_at·up·fov·canvas·선택 motion·frame·range) 을 PNG 옆에 저장 (R1097).
- `compose_compare_video`: 사건 멈춤 기본 3 초 (`hold_s=3.0`), 아래 영상 줄의 칸 사이 간격 전체를 검게 채워 흰 틈 제거, 사건 표시 `text` 로 임의 문구 (예 E.T. "Out of the scene") (R1098).

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `viz/render_cam_overlay.py` job 키 `line_w` (R1107): frustum·경로 선 굵기 (기본 3 = 예전).
- `viz/compose_ablation_video.py` (R1107): token ablation (T · T+S · T+S+G 세 줄) · collision guidance ablation (Ours vs Ours + J3 두 칸) 을 논문 figure 와 같은 틀 (위 문장 금색 강조 · 점군 + 생성 카메라 애니메이션 · depth warp 영상 빨강/초록 테두리 · (a)(b)(c) 제목, ✔✗ 는 선으로) 의 영상으로 조립. 부품은 compose_compare_video 재사용. token 은 줄 배치 그대로 1920x1080 화면 가운데 (옆 여백, `canvas`), `events` = 그 프레임에서 3 초 멈추고 Collision (빨간 점선) · No collision (초록) 표시 (충돌 프레임 = pred_collision_rate --frames_col), 애니메이션 칸은 충돌 구간 카메라 위치에만 상자 (`box_uv`).
- `viz/render_pred_depth_warp.py --save_frames 0,24,48` (R1106): 지정 프레임의 source · 열별 depth warp 렌더를 라벨·테두리 없이 원본 해상도 PNG 로 `<out>/<entry>__frames/` 에 저장 (figure 용, R1081 `_fNN.png` 이름 규칙). 빈 값 = 예전과 같음.
- `viz/compose_compare_video.py` 사건 표시 (R1098): 설정 `events` [{t, hold, marks: {칸: collision|lost|good}}] 프레임에서 멈추고 빨간 점선 (충돌 = 카메라가 벽 속·옆방이고 렌더가 막힌 프레임 · subject 놓침) · 초록 실선 (subject 잡음) + 글자. `--auto_events` = TRUMANS picked 에서 mesh 충돌 (SOTA 표와 같은 판정) · OBB 화면 안 비율로 자동.
- `viz/viser_cloud.py --scene_json <json> --scene_label` (R1097): 장면마다 인자 묶음 (--out · --eval_dir · --entry · --cloud_source …) 이 다른 여러 장면을 한 포트의 scene 드롭다운으로 전환 (고르면 그 인자로 재기동). `--video_list` 는 예전 그대로.
- `viz/compose_compare_video.py --reel <out> --inputs …` (여러 편 이어 붙이기) · 자동 강조를 카메라 움직임 구절만 (동사+방향어, and·while 로 이어진 구절은 합침) · 내용 세로 가운데 정렬 (설정 `vcenter`, 기본 켬) · 글꼴 Liberation Sans (Arial 폭 호환, `viz/fonts/`, 설정 `font` 로 변경 가능) · 가운데 줄은 `anim_<arm>/` (움직이는 4D 장면 + 누적 frustum 프레임) 이 있으면 우선 (R1095).
- `viz/compose_compare_video.py` (R1095): 입력 영상+카메라 문장 / 모델별 4D 장면 위 생성 카메라 그림 / 모델별 렌더 영상을 논문 그림 배치로 이어 붙인 비교 영상 (mp4 + 정지 PNG). 설정 JSON 하나 (문장·강조 구절·영상·그림·빨간 점선 상자) 만 바꿔 재사용, `--picked <폴더>` 로 TRUMANS picked 폴더에서 설정 자동 생성.
- `viz/trumans_gt_render.py --rgb_layer_passes` (R1093): rgb 만 렌더할 때도 view layer z·object index pass 를 켠다. 끈 채 rgb 만 렌더하면 사람 위에 가는 선이 생겼다 (source 영상처럼 depth·index 와 같이 렌더하면 없음, 11-21 같은 pose 대조). 그 밖 조사용 옵션 `--hide_names` `--opaque_human` `--cloth_push` `--no_shadow_from` `--cloth_unlink` `--no_denoise` 도 추가. 전부 기본 꺼짐 = 예전 그대로.
- `eval/subject_inview.py --occl_cols 1` (R1092): rows.csv 에 occl_max · occl_mean (프레임별 점군에 가려진 subject 비율). 기본 0 = 예전 열 그대로.
- `viz/viser_cloud.py --src_gradient` (R1088): 소스 카메라 프러스텀·경로선을 frame 0 빨강 → 마지막 파랑 (target gradation 과 같은 색). 기본 꺼짐 = 예전 단색 그대로.
- `pipelines/cx1k/run.py --stage build` (R1083): CamxTime 1k (R997 labels_final 997 카메라 · 694 unit, R1083 VLM 문장) 를 rcx2 와 같은 r998 규약 코퍼스 `/data1/cympyc1785/data/cx1k_first49` 로 (영상 cxkNNNtK, CamxTime 라벨 → v6 preset 이름, 원 라벨은 preset_cx). r997 원본은 읽기만.
- multi-seed 세트 `cxk` (CamxTime 1k): `ms5/xset.py`·`ms5/run.py`·`mspost/run.py`·`etss300`·`gdv54`·`gj3`·`r1002`·`camsteer` 에 rcx2 (rc relab 규약) 와 같은 분기로 등록. 다른 세트는 그대로.
- `camera_generation/dataset/configs/bank/r1078_keep.json` — (R1078) train keep 01e6a26b·5a6d2314 (부착물 합친 R1067 mask) · 1f03fec3 장면 재구축용 graph 설정 (v5f_nd 상속, eval_data = DynPose-100K-r1067 새 루트, 출력 out_dynpose_r1078). 원본·nd 루트는 그대로.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `viz/render_pred_depth_warp.py --footer_preset <prompts 파일>` (+ `--footer_height` · `--footer_scale`): entry 마다 코퍼스 `da3/<파일>` 의 GT camera pattern (look_at 이면 subject 도) 을 시트 아래 큰 글씨로, 타일별 문장 대신 (R1076 qualitative 비교 영상). 미지정 = 예전 그대로.
- `eval/caption_preset_judge.py --prompt v2` · `build --splits v6_test,v6_train,trumans`: v2 = camera pattern 을 primitive 로 풀어 primitive 별 present/opposite/missing 만 묻고 verdict 는 규칙으로 (v1 pilot 에서 judge 가 reason 과 다른 verdict · orbit 분해 문장 오판). 음성 대조는 풀어쓴 동작이 다른 세그로. 문장은 CineSync segments.json (text_vlm · text_tag) 에서. 미지정 = 예전 (v1 · v6_test).
- `eval/caption_preset_judge.py` (R1064): 카메라 문장 (VLM·rule·tag + 섞은 음성 대조) 이 GT camera pattern (preset 정의·aim·subject) 과 맞는지 LLM judge (Qwen3-30B-A3B-Instruct-2507, temperature 0, 1 회) 로 채점 — stage build · judge (이어 돌리기) · table (verdict 분포 · 성분별 정확도 · aim 별).
- `fit/bank/molmo2_track_lift.py --stage sam3text --sam3text_out <접두>`: SAM3 text 단독 결과를 코퍼스 밖 `<접두>_label` · `<접두>_desc` 에 (R1058), 없으면 예전 그대로 `<corpus>/sam3_text_*`.
- `scripts/vae/vae_interp.py --v6`: `--tort_q` (굽음 하한 분위, 기본 0.5 = 예전) · `--rank len|tort` (기본 len = 예전, tort = 굽음 합 큰 순) — 각도 넓고 복잡한 쌍 찾기용. `--plane xz` 면 L·방향·굽음을 frame-0 카메라 수평면 (x-z) 에서 재고 위아래 이동 ≤ `--max_vert` × 수평 경로 길이만 (기본 3d = 예전). `--rank random` = 조건 통과 쌍을 `--seed` 로 무작위 순서.
- `pipelines/gdv54/run.py --arm gdclip`: env `GDCLIP_TAG` 가 있으면 작업 폴더 `tmp/gdclip_<tag>` · 표 `results/20261119_gdclip_v6_<tag>` · 라벨을 나눠 중간 ckpt (R1032 ep05 best_val · ep30) 평가, 없으면 예전 그대로.
- `scripts/vae/vae_interp.py --v6`: main run 의 Cam-VAE 로 v6 subject-centric 세그 두 개 (이동 방향 각도 최대 쌍, `--pair` 로 지정 가능) 를 encode → latent 보간 n 개 (양 끝 = recon) + GT 를 viser (`--port`) 로 표시, alpha 슬라이더. 후보 `--n_pairs` 쌍 (기본 10, GUI 슬라이더) = 이동 L 상위 50 %·굽음 ≥ 중앙값·L 비 ≥ 0.6 · 각도 [`--min_angle`, `--max_angle`] (30~90°) · 끝 카메라 간격 ≤ `--max_gap` × 평균 L, min(L) 큰 순. frustum = `viewer/viser_val_cameras.add_frustums` (원본 K × decode focal 비율, 보간은 두 K 를 alpha 로 섞음) · 프레임 색 `viz/viser_cloud.color_ramp` (빨강→파랑) · GUI frustum 크기·두께 슬라이더 · screenshot 폴더 (save PNG · layered screenshot = α 별·recon_AB·interp_all·live·gt·all, 투명 배경, `--shot_dir` 기본 results/viser_shots — viz/viser_cloud.py 와 같은 방식). GT 기본 끔. 인자 없으면 예전 DL3DV matplotlib 그대로.
- `pipelines/gj3/run.py`: env `GJ3_RUN`·`GJ3_WORK` 로 main 이 아닌 run 에 J3 guidance (대조·NaN 대체 = 그 run 의 seed42 v6 eval), 없으면 예전 그대로 (R1041 pc4d+J3).
- `pipelines/gdv54/run.py --arm gdclip`: R1032 GenDoP 영상 + CLIP 공동학습 ckpt 평가 (R1032_E2E 프레임 입력, env GDCLIP_CK 로 ckpt 바꿈), 기본 arm 그대로.

### Fixed
- `viz/viser_cloud.py --eval_dir` (R1106): evsrc 매니페스트 eval 폴더 (test/ 가 비어 있는 gj3_J3_* 등) 의 pred·ref·caption 을 못 읽어 그 arm 이 빠지던 것 — evsrc.path 로 찾는다 (매니페스트 없으면 예전 경로 그대로).
- `pipelines/gdv54/run.py` 표: GenDoP+CLIP ep50 (GDCLIP_TAG 없음) 의 SiF visible 이 '-' — inview job 이 arm 이름 (gdclip) 으로 저장하는데 표는 GenDoP_video_clipft 라벨을 찾았다. 라벨 행이 없을 때만 arm 이름으로 읽는다 (R1084). 다른 arm 은 그대로.
- `pipelines/gdv54/run.py --arm gdclip` + `GDCLIP_TAG`: 표 단계가 tag 판 CLaTr-Tag (`tag__gdclip_<tag>_v6`) 대신 이름 없는 판을 읽어 0, SiF visible 은 `<work>/v6/inview/rows.csv` 를 안 읽어 비던 것 (R1059). GDCLIP_TAG 미지정이면 예전 그대로.
- `viz/render_pred_depth_warp.py`: evsrc 매니페스트 eval 폴더 (symlink 없이 묶인 `test/` 가 빈 폴더, 예 `tmp/gj3/eval/gj3_*`) 에서 pred 를 못 찾아 assert 로 죽던 것 → 파일 경로를 `scripts/eval/evsrc.path`·`names` 로 (매니페스트가 없으면 예전 `test/<name>` 그대로) (R1070).
- `eval/caption_preset_judge.py --prompt v2`: judge 응답의 `aim` 이 기록의 세그 `aim` 과 키 충돌해 judge 단계가 죽던 것 → `aim_judge` 로 저장 (R1064).
- `eval/gendop_release_infer.py` · `pipelines/r945/video_cond.py`: R1032 GenDoP+CLIP 공동학습 ckpt 추론이 학습과 다른 경로를 탔다 — 추론판 video_cond 에 `R1032_E2E` 분기가 없어 학습된 CLIP encoder 를 지우고 고정 CLIP 캐시를 넣음 (ep05 FD 2747 · 총 회전 중앙 121° vs GT 12°). 학습판 (tmp/r945) E2E 분기를 승격하고, E2E 면 `R1032_FRAMES` 프레임 (13,224,224) 을 입력으로 (R1059). E2E 가 아니면 예전 그대로. 같은 파일의 미커밋 `LCV_PURE_TIMING` 측정 분기 (timing-v2) 도 함께 커밋.
- `scripts/vae/vae_interp.py --v6`: 모든 궤적을 첫 카메라 = I 로 재앵커 (`out_to_trajectory(anchor_frame0=True)`, decode 오차로 frame 0 이 미세하게 어긋나던 것) · focal 을 후보 영상 원본 K 중앙값 하나로 통일 (보간·GT·연속 보간 공통).
- `scripts/vae/vae_interp.py --v6`: 첫·마지막 frustum 만 1.6 배로 그리던 것 제거 — 모든 frustum 같은 크기 (279e791).
- `cache_utonia_static.py`: val 목록의 TRUMANS 장면은 S 를 CineSync `trumans/<v>/camera.npz` 에서 읽는다 (v6/ 에 없어 shard 가 FileNotFoundError 로 죽던 것, R1038).

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- Utonia 정적 점 특징 (R1038): `scripts/data/cache_utonia_static.py` (scene_points4d static ÷S → Utonia PTv3 점별 1386-d, 영상당 파일 없이 feat.npy memmap + keys.json), MMDiT `pc_static_feat_dim` (정적 점 토큰 += LN·MLP(특징)), dataset `pc_static_feat_file`, config 기본 null/0 = 예전 그대로.
- `cache_molmo2_embeddings.py --siglip2 <ckpt>` (R1037): 순정 SigLIP2 (Molmo2 미경유, 문장 없음) 비전 마지막 hidden 1152-d 를 프레임 안 8x8 평균 → 기존 video 캐시와 같은 씬당 1파일 형식. 기본 None = 예전 경로 그대로. 가중치 `camera_generation/tools/siglip2/so400m-patch14-384`.

### Changed
- `scripts/viewer/viser_val_cameras.add_frustums`: 선택 인자 `line_width` (주면 frustum 선 두께, 없으면 예전 그대로).
- 문서의 CLaTr 잠재 기본값을 **무작위 샘플 1 회** (GenDoP·WorldDirector 공식) 로 정정 — SPECS §4·§6 · evaluation.md (11-18 사용자 확정, 코드 기본은 11-15 부터 이미 샘플, μ 는 `CLATR_MEAN=1`).
- 9 월판 하위 문서 5 개 (`camera_generation/{dataset/pipeline.md, dataset/USAGE.md, dataset/exec/USAGE.md, latentcam/pipeline.md, latentcam/train.md}`) 를 `_archive/docs_202609/` 로 이동, 참조 경로 갱신 (pipeline.md · train.md · Vista4D_USAGE.md). `CLAUDE.md` GPU 규칙 한 줄로 정리 (0~5 허용 · 6·7 금지 · 긴 학습 0~3). `.claude/watch.md` 를 지금 도는 것만 남기고 이전 행은 `.claude/_archive/watch_until_20261118.md` 로. `evaluation.md` 에 token ablation 표 위치·E.T./GenDoP/WorldDirector CLaTr 추출 방식 검토 결과 추가.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- 인수인계 문서 (R1039): 최상위 `train.md` (main 정의 · ablation 드라이버 · 중요 run 목록 · 학습 데이터 경로) · `evaluation.md` (test 세트 · SOTA 행 · 추론·채점 순서 · 보고 규약 · 결과 위치) 신설, `SPECS.md` §7 (경로 지도 · env · GPU·자원 · 지뢰), `CLAUDE.md` "새 세션 시작" 읽는 순서, `pipeline.md` 맨 앞 현행 요약 (9 월판 본문보다 우선).
- MMDiT subject 점 stream (R1035): `subject_pts_dim>0` 이면 stream ⑤ 에 프레임마다 학습 query 4 개로 pool 한 점 토큰 (invalid 점 key padding), track·box 와 같이 쓰면 같은 stream 에 이어 붙임. 기본 0 = 예전 state_dict 동일. dataset `subject_pts_gate_file` (예 target_track_oc.npz — free 세그 점 없음, 기본 null).
- ReCam x2100 세트 `rcx2` (`/data1/cympyc1785/data/rc_first49_x2100_all`, 1·2 차 다운로드 폴더의 하드링크 합본 1050 세그): ms5 xset · etss300 · gdv54 · r1002 · camsteer · gj3 · mspost 에 csx2·rcx 와 같은 분기로 추가 (기존 세트 동작 불변).
- `export_subject_points.py` 인자 `--trk` · `--graph` · `--track_file` · `--stat_graph` · `--seg_list` (R1033 v6: CoTracker 파일의 graph_root 노드 사용, stat anchor 는 root 순서대로). 안 주면 예전 d200 그대로.
- `pipelines/r998` plan_add `--base_out` 쉼표 여러 세트 · `--joint_out` (후보 폴더 여러 개를 함께 '희귀 label 먼저' 로 고르고 폴더별로 씀, R1031 ReCam x2100). 안 주면 예전 그대로.
- `fit/bank/track_subject_cotracker.py` (R1033): v6 subject (dyn anchor) CoTracker3 2D 추적 — query 를 프레임 0·12·24·36·48 의 GT mask 안에서 (R267c 규칙, 첫 프레임 부분 가시·끝 잘림 대응), backward tracking, `n_pairs` 저장. `--qframes 0` 이면 첫 프레임만 (비교용). 출력 `<out>/<video>__<anchor>.npz` (export_subject_points 입력 형식).
- `eval_testset.py` env `LCV_CG_BANK_KEEP=N`: guidance 장면 bank 상주 수 지정 (VRAM 단일 장면 측정용, 안 주면 예전 그대로).
- 확장분 2 세트 csx2 (R1031 CineScene x2100): ms5 xset·run · etss300·gdv54 · r1002 · camsteer · gj3 · mspost 에 csx 와 같은 분기. `mspost merge1050 --merge_base x1050 --merge_tag x2100` = 앞 병합 결과 위에 또 세그 추가 (표 `<set>2100_post*.csv`, APD 가중 = 앞 결과 n).
- `camera_generation/pipelines/scenecap/run.py`: CineSync 영상마다 `scene_caption.json` (장면 설명). WorldTraj DynamicVerse 기존 캡션을 연결하고, 없는 영상만 같은 프롬프트 (batch_process_scene_caption.py caption_prompt 원문) 로 로컬 Qwen3-VL 생성 (src 에 출처·프레임 수 기록).
- `r998/run.py --exclude_select` 쉼표로 여러 select (R1031 ReCam x2100: x600 + 확장분 1 둘 다 제외).
- `cinescene/run.py --graph_workers N`: prep (--prep_retry) 의 장면 그래프 생성을 N 장면 병렬 (기본 1 = 예전 순차). R1031 x2100 325 장면.
- `cinescene/run.py`: `--exclude_select`·`--base_relabel` 가 쉼표로 여러 파일 (R1031 x2100: x600 + 확장분 둘 다 빼고 · 둘 다 분포 기준).
- `camsteer` XFARMS rcx (R1030 ReCam x1050, relab eval 폴더).
- 확장분 세트 rcx = relab 판 (R1030 ReCam x1050): `ms5/xset.py` SETS·ARMS·EXIST·`RCX_AFTER`, etss300·gdv54 rcx (variant relab, prompts_vlm_relab), r1002 rcx (relab 경로). `r998 _sg`: variant 판에서 원 세트 tag 폴더가 없으면 variant 폴더 tag 사용 (rc x600 은 그대로).
- `mspost --set cs|rc --add_set csx|rcx --stage merge1050`: 기존 600 의 seed 별 steer·J3 후 세그 결과 (sw/m/<행>) 에 확장분 450 을 swap_scores 로 세그 추가 → x1050 표 (`<set>1050_post{,_vlmfit}.csv`) + APD n 가중 평균 (`<set>1050_diversity_pos.csv`). 기존·확장분 결과는 읽기만 (R1030).
- steer 단계 확장분 세트 csx·rcx (R1030): `mspost --set csx|rcx` (최소 segswap config, pm3 제외, J3 seed 42 도 새로, `--part all`) · `camsteer` (`rccs_paths_x.json` 별도 경로 파일 · XFARMS csx · use_x · GPU 0~5) · `gj3 --data csx|rcx` (XB 등, xprep 한 실행, xgcache 는 그 세트만). 기존 rc·cs·v6·tru 동작 그대로.
- `pipelines/r998/run.py --stage plan_add` (`--base_out` `--add_n`): ReCam 확장분 후보 (relab 라벨) 에서 x600 분포에 더해 희귀 label 먼저 `--add_n` 개를 골라 corpus 목록을 바꾼다 (원 후보 목록은 `_cand.txt` 로 보존, R1030).
- 확장분 세트 `csx`·`rcx` (R1030 CineScene·ReCam x1050): `ms5/xset.py` (SETS·ARMS·EXIST·의존 `CSX_AFTER`, 세그 = 확장분 corpus 목록, GPU 0123+45) · `ms5/run.py --set csx|rcx` · `etss300`·`gdv54` (`SETX` + `bs()` 로 cs·rc 규약 공유) · `r1002 --data csx|rcx`. 기존 rc·cs·tru·v6 동작은 그대로.
- `pipelines/cinescene/run.py --stage plan_add` (`--base_relabel` `--add_n`): 확장분 폴더 후보 전부에 relabel2 규칙을 붙여 `select_relabel2.json` 을 만들고, 기존 x600 label 분포에 더해 희귀 label 먼저 `--add_n` 개를 `work/add_pick.txt` 로 고른다 (R1030 CineScene x1050).
- `pipelines/r998/run.py --exclude_select <select.json> --pools P2`: ReCam 확장 — 이미 쓴 장면 빼고 P2 (새 장면) 만 계획, P2 만이면 기존 n100 300 은 안 싣는다 (R1030 `rc_first49_x1050_add`). GPU 허용 0~5 (11-16). 기본값이면 예전 동작 그대로.
- `pipelines/cinescene/run.py --exclude_select <select.json>`: plan 에서 이미 쓴 장면을 빼고 안 쓴 장면만 계획 (R1030 CineScene x1000 B — x600 에 안 쓴 96 장면을 별도 out `cs_first49_x1000_add` 에 recon). 비우면 예전 동작 그대로.
- `pipelines/mspost/run.py` divpos: ReCam (`rc`) 추가, TRUMANS 에 VLM+fitting arm 추가 (카메라 공간 APD).
- `pipelines/mspost/run.py` truagg: TRUMANS multi-seed steer 후 seed 별 표 → mean ± std (`results/20261115_multiseed_tru/table_mean_std.csv`, VLM+MathPreset 행 제외, 빠진 seed 표시).
- `pipelines/segswap/run.py` merge: 바뀐 세그 0 인 arm 은 sub 채점 파일 없이 원래 값 (예전엔 FileNotFoundError 로 merge 전체 실패 → rc multi-seed 표 빈 칸).
- `pipelines/segswap/run.py` score: text_tag 폴더가 없으면 tagclatr 에 `--tag_dir ""` (v6 = tagtext_r10m). 없는 폴더를 넘겨 CLaTr-Tag 세그 0 → merge 실패 → v6 multi-seed 표가 빈 칸이었다.
- `pipelines/mspost/run.py` W(): 부모 폴더 생성 (rc J3 로그 FileNotFoundError) · steer: env `LCV_STEER_TOL` (빠진 세그 N 개까지 빼고 진행, 기본 0 = 예전).
- `pipelines/mspost/run.py` enqueue_truscore: TRUMANS multi-seed steer (C25x4)·Ours+J3 seed 별 채점 job (r878 충돌·traj·box SiF · mesh SiF · trurescore+tagclatr · fullinv · trutable) — `camsteer` 에 multi-seed 라벨 접미사 `_ms<s>`·seed 별 표 (`results/20261115_multiseed_tru/steer_s<s>`)·`LCV_J3_DIR`·`LCV_INV_TAG` 분기 (single-seed 경로 그대로). trusteer 기본 `LCV_NOLINK=1`.
- `pipelines/mspost/run.py` trusteer: env `LCV_TRU_ARMS` 로 steer arm 목록 (기본 예전 그대로) · 로그 폴더 생성. `pipelines/camsteer/run.py` use_ms5: TRUMANS 기본 = 전체 trackh01 (`LCV_TRU6K=1` 이면 예전 6k), 세그 교집합은 `--farms` arm 만, tru 도 vlmfit 경로.
- `pipelines/r1002/run.py`: TRUMANS multi-seed VLM+fitting — `--data tru` 면 multiseed 파일 접미사를 `_tru_vlm_ms` (재사용 세대 `_tru_vlm`) 로 갈라 v6 `_vlm_ms` 파일을 덮지 않는다 (msprep·msfix·llmfit).
- `pipelines/datascale/run.py`: 데이터량 곡선 (v6 train 25·50·100%) 평가 — heldout (512 세그, ckpt 마다) · select (held-out 기준 ckpt 고르기) · test · score · table. tmp/datascale/run.py 학습 단계를 승격.
- CLaTr caption feature 저장소 `scripts/eval/featstore.py` (문장 키 sqlite 하나, 기본 켬 · `CLATR_FEAT_PERSEG=1` 이면 예전 세그별 파일): `clatr_score_dir.py` · CLaTr `caption_dataset.py` · `eval_testset.py` 가 사용. 50·600 세그 view 에서 metrics.json 바이트 동일, view 당 새 파일 106/1,206 → 6/6. (`eval_testset.py` 에 같이 남아 있던 R1010 `EVAL_TEXT_OVERRIDE` · timing-v2 기록 변경도 이 커밋에 포함.)
- `evsrc.py` `convert_symlink_view` · `drop_shadow_links`: 예전 symlink 평가 폴더를 같은 대상을 가리키는 매니페스트로 바꾸고 symlink 를 지운다 (세그·kind 마다 대상이 같은지 확인, 다르면 되돌림). TRUMANS pre view 7 · 채점 분할 10 · gj3 J3 cs 에 적용 → symlink 약 59 만 개 회수.
- `cinesync/usbuild.py`: user study v2 빌드 (라벨 없는 depth warp 다시 굽기 → 칸별 crop · 480px crf30 · 문항 manifest · 페이지). Q1 지시 이행 · Q2 촬영 품질 (depth warp) · Q3 종합 (Vista, 자연스러움 + 카메라 반영), attention 2, 끝낸 뒤 답 수정만 허용. 출력 tmp/userstudy_cf2 (배포 전).
- 표준 평가 경로: `evsrc.py` nolink 기본 (평가 view = 매니페스트, symlink 만들지 않음), `cinesync/source.py` (세그 목록·split 을 CineSync 에서), `ms5`·`mspost`·`segswap`·`gj3`·`camsteer` 가 이를 기본으로 사용 (예전 경로는 옵션). TRUMANS multi-seed 는 trackh01 전체 10,914 (scoreall·invall 영상당 1 회). SPECS.md·pipelines/README.md 에 표준 진입점 기록. 50 세그 대조: 매니페스트 vs symlink view CLaTr(μ)·box_sif 동일, v6·rc·cs 목록 줄 순서까지 동일.
- `pipelines/mspost/run.py`: multi-seed 를 steer·J3 적용 뒤 지표로 (seed 별 steer · J3 · 바뀐 세그만 재채점 · 6 행 표, VLM+fitting 따로) + diversity 평균 잠재 (`+model.sample_mean=true`) 판. `gj3` seed≠42 분기·TRUMANS 대조 폴더 수정, `camsteer` evsrc OURS 따라가기, `ms5/xset.py` job 명령을 승격 경로로·rc/cs prio 90.
- `pipelines/segswap/run.py` (+ configs `rc_x600_relab.json`·`cs_x600.json`): "일부 세그만 바뀐" 표 갱신 드라이버 — 바뀐 세그만 생성·steer·채점 → 기존 세그별 결과와 병합 → 표·diversity. ReCam rc24s130_1→rc24s33_2 교체, CineScene 59 세그 보충에 사용 (무교체 병합이 기존 Ours 행을 그대로 재현).
- 행별 드라이버 옵션 분기 (기본 동작 그대로): `sotagap`·`etss300`·`gdv54`·`r1002`·`gj3`·`camsteer` 의 기준 eval 폴더·세그 목록·출력 태그 지정, `swap_scores.py --jobs` (여러 arm 을 한 프로세스로 병합), `clatr_score_dir.py` `CLATR_EXTRA` (추가 override, 예 `+model.sample_mean=true`).
- `cinesync/usvista.py` `pgen`: Vista 렌더를 `--shards` 개 프로세스로 병렬, inference 는 모델 1 회 로드.
- `cinesync/usvista.py`: baseline job frame0 검사 완화 (E.T. 예측 frame0 이 소스와 ~1 m 어긋나 batch 전체가 멈췄다) · vLLM 기동 PATH (`usfinal.py` 도).
- CLaTr caption 지표 `CLATR_SEG_CACHE` (sqlite, 기본 꺼짐 = 예전과 같음): 궤적별 분할·세그별 P/R/F 캐시, 세그 교체 병합 때 바뀐 세그만 계산. `swap_scores.py` 가 기본으로 켠다. 600 세그 eval_only 64 s → 34 s, metrics·per-seg 결과 바이트 동일.
- `viz/render_pred_depth_warp.py` `--hole_color` (기본 magenta = 예전과 같음): depth warp 빈 곳 색. `cinesync/keeper.py` · `cinesync/usfinal.py` 에도 `--hole_color` 를 넘긴다 (user study 흰 배경).
- `cinesync/usvista.py`: user study 로 고른 세그의 4 종 카메라를 Vista4D 로 생성 (items · link · prompt (Qwen3-VL 장면 한 문장) · gen · grid).
- `cinesync/usfinal.py`: job `prebuilt` (4 열이 이미 있는 job 은 렌더만) · `gdrel` (GenDoP release eval 폴더 지정).
- `camera_generation/dataset/cinesync/usfinal.py`: GT 없는 keeper 에 GenDoP release (tag) 열을 붙여 user study 4 종으로 렌더 (bank · gtfit · tag · gdrel · render). tmp/r992 의 bank fit → tag → GenDoP 를 job JSON 으로 일반화, 뱅크는 새 이름 `hole_bank_usf`.
- `eval/subject_inview.py`: rows.csv 에 `inview_last` (마지막 프레임 SiF visible) 열 추가 — seed 고르기용. 기존 열·집계는 그대로.
- `pipelines/r998`: `--subj none` (빈 지칭구) — x600 원 corpus 가 지칭구 단계 전에 만들어져, 세그 교체 때 나머지 599 세그를 바이트 단위로 같게 재현하려면 필요 (지문 4,060 개 대조로 확인).
- `latentcam/scripts/eval/swap_scores.py`: 바뀐 세그만 채점해 끼우기 (표준화 4번) — `clatr` 모드는 기존 preds.npy 에서 세그를 빼고 새 세그 preds 를 붙여 eval_only 로 다시 집계 (변경 없을 때 기존 metrics.json 과 9 지표 동일 확인), `csv` 모드는 per_entry · box_sif · inview rows 의 행 교체.
- `pipelines/ms5/divmetrics.py`: diversity 지표 공용 모듈 — average pairwise distance (CLaTr 임베딩 · 위치/S · 회전 deg) 와 seed 간 variance (임베딩 · 위치/S² · 회전 deg²). `ms5/run.py` (v6) · `ms5/xset.py` (rc·cs·tru) 가 같이 씀, 예전 키 div_clatr · div_pos_over_S 는 그대로.
- `pipelines/gj3`: `--seed s` — multi-seed post 용 J3 생성 (≠42 는 C/ms<s>/ · eval/gj3_J3_<d>_ms<s>, NaN 대체 = 같은 seed ms5 Ours). GPU 검사를 gpuq allowed 로.
- `pipelines/camsteer`: `--ms5_seed s` — multi-seed post 용 seed 별 baseline (ms5 eval 폴더) C25x4 steer, 출력 tmp/camsteer/ms5/<set>/s<s> (seed-42 full* 안 건드림). steer 가 pred 를 evsrc 로 읽음.
- `dataset/viz/render_alpha.py`: 세그 하나의 모델별 예측 카메라로 점군을 지정 프레임에서 RGBA 렌더 (점 없는 픽셀 투명) + 체커보드 미리보기 — tmp/r991 · baab55ae 데모에 이어 세 번째 사용이라 승격, pred 는 evsrc 로 풂.
- `cinesync/newsubj.py`: `seeds` 단계 (`--seeds`) — Ours seed 파밍 (eval_testset --sample-seeds, 모델 1 회 로드) 후 seed 별 depth warp.
- `cinesync/prep.py`: recam·cinescene `text_tag` = SOTA release 채점 때 GT 카메라를 tagging 한 문장 (eval 폴더 caption) — 이제 600/600. 영상 목록 없이 부르면 그 데이터셋 전체 (전에는 아무것도 안 함).
- `pipelines/r1000`: pred 를 직접 여는 곳 (nanfix · dC) 도 evsrc 로 풂. `R_EXP=r1003c` 충돌 항만 arm `C_3x` · 보폭 10x 의 `C_10x` · `J3_10x_w31_v18` (J3_3x_w31_v18 와 같은 경로, reg 계수 0) — guidance ablation 3 행용. `pipelines/r969` `link_dir`: 출처가 evsrc 매니페스트 폴더여도 실파일로 풀고, `LCV_NOLINK=1` 이면 symlink 대신 매니페스트. `pipelines/{r1000,gj3}`: run969 를 tmp 원본이 아니라 승격본에서 import.
- `cinesync/newsubj.py`: item `camera_text` (사용자 지정 카메라 문장 — preset 목록에 없는 조합, 예 track_push_in_crane_up) 이면 템플릿 대신 그 문장. `subjects_dir` 을 줘도 meta.json 은 데이터셋 폴더에서 읽음 (렌더 실패 수정).
- `cinesync/newsubj.py`: item `subjects_dir` (노드 상한을 올려 `_build` 에 다시 만든 graph 의 subject 를 v6 원본을 덮지 않고 쓰기). `cinesync/keeper.py`: E.T. release 열 기본 제외 (`--with_et_release` 로 예전처럼). `configs/bank/cinesync_v6x.json`: v5f_nd 그대로 + `--max_dyn_nodes 20`, 출력 CineSync/_build/out_v6x.
- `camera_generation/pipelines/`: 실험 드라이버 37 개 (ms5 · r1010 · r878 채점 · camsteer · gj3 · etss300 · gdv54 · cinescene · r998 · sota4 등, gpuq 대기·실행 job 이 닿는 전부) 를 `tmp/` 에서 승격. 코드만 옮기고 산출물 경로는 `tmp/<dir>/` 그대로 — 서로 부르는 스크립트 경로·import 경로만 바꿈 (역치환 시 원본과 바이트 동일). gpuq 대기 job 115 건을 새 경로로 교체, 실행 중 job 은 tmp 원본으로 끝냄. 색인 `pipelines/README.md`.
- `cinesync/newsubj.py`: v6 밖 영상 분기 (items `dataset: dp100k_extra`) — 코퍼스 항목을 graph·recon 에서 바로 만든다 (`init_entry`: images_4 · pose.npz · avg_scale = scale.S, 뱅크 없음), 새 단계 `depth` (depth_vid36x64 · dense_depth378) · `gdinputs` (GenDoP rgbd · CLIP 8x8 캐시), subjects·render 경로를 dataset 별로. v6 항목은 기존과 같다.
- `cinesync/build_extra.py`: v6 밖 영상 (DynPose-100K 추가분) 을 CineSync 에 넣는 빌드 — mask·gravity·graph·anchors 단계, 출력은 `CineSync/_build` 와 `CineSync/<dataset>/<v>/subjects_all.*` 에만 (원본 eval_data·out_dynpose_* 안 씀). graph config `configs/bank/cinesync_extra.json` 은 매번 다시 쓰고, graph 가 읽는 `seg_instances/<v>` 는 원본을 영상 폴더 단위로 링크. `sheet` 단계 = 모든 graph 노드 mask·라벨 시트 (f00·f24·f48.jpg · subjects.mp4 · anchors.json).
- `cinesync/prep.py`: dataset `recam` (168 영상, prompts_vlm_relab · *_oc_relab) · `cinescene` (188 영상, prompts_vlm · *_oc) — 데이터셋별 문장 파일·subject 접미사·split 설정. CineSync 변환 + splits (recam_test 600 · cinescene_test 600).

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- SPECS.md §5 GPU 대기열 규칙 (등록 형식·GPU 범위·우선순위 대역·의존·재시도·NOLINK·파일 수 가드·학습 분리). registry README 에 MathPreset oracle v6 행 경로.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `camera_generation/dataset/cinesync/newsubj.py`: 기존 영상 subject 바꿔 돌리기 (text = v6 train VLM 문장 템플릿에 새 지칭구, 대명사 계열 일치 · staging 코퍼스 복사 · Ours/E.T. A+OBB/GenDoP 영상 한 번씩 로드 · depth warp).

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `camera_generation/registry/` (models.json · results.json · README): SOTA 표 행 → ckpt·설정, 세트×행 칸 → 예측·채점·표 출처와 최신 판정 (표준화 6·7번).

### Fixed
- train·eval: subject_pts kwargs 가 `if video_latent_dim > 0:` 안에 있어 V 없는 arm 에서 점 모듈이 안 만들어지던 것 (R1035).
- `cinescene plan_add`: 장면 그래프 실패 장면이 있으면 select_relabel2 생성 중 KeyError → 그 장면은 근사 라벨 그대로 (선정에서는 빠짐).
- `scenecap` vLLM 기동: vllm env bin 을 PATH 에 (ninja 없음 오류).
- `ms5/xset.py` csx·rcx: r1002 호출을 `camera_generation/pipelines/r1002/run.py` 로 (예전 tmp 사본엔 csx·rcx 없음). 기존 세트는 그대로 tmp 사본.
- `ms5/xset.py` csx: release tag 문장이 필요 없는 arm (Ours·E.T. A+OBB·GenDoP 영상·VLM+fitting·GT·Source) 은 sota (E.T./GenDoP release) 를 기다리지 않고 바로 seed 생성 (GPU 유휴 방지).
- `scripts/eval/evsrc.py` write: 매니페스트 임시 파일을 pid 별로 (같은 폴더 동시 기록 시 FileNotFoundError — CineScene VLM+fitting s42 실패 원인).
- `cinesync/usbuild.py` `stack`: 후보마다 렌더 (12 fps) 와 Vista (10 fps) 를 프레임 단위로 맞춰 위아래로 붙인 한 클립 (`v/<q>_s<L>.mp4`) — 두 영상 재생이 어긋나던 문제. 페이지는 stack 이 있으면 그 클립 하나를 쓴다.
- SPECS.md · CLaTr `extraction.py` 주석 정정: GenDoP 공식 추출 (README `evaluate/CLaTr` src.extraction) 은 평균 잠재가 아니라 무작위 샘플 1 회 (seed 미적용). 평균 잠재 (`sample_mean: true`) 는 E.T. (DIRECTOR) 평가 config 쪽.
- `pipelines/mspost/run.py` `mu_base`·`base_src`: 예전 채점 view 의 test/ 링크가 지워져 세그를 못 찾으면 원 출처 (ms5 ev(arm, seed) · OURS42 · view 안 caption 실파일) 에서 다시 잡는다. 하나라도 못 찾으면 빈 view 로 진행하지 않고 오류. 실행 중이던 v6 post 작업은 시작 시 적재한 옛 ms5 모듈 때문에 SiF 0/3515 로 2 h 대기했던 것을 재기동.
- `eval/subject_inview.py`: 장면 하나가 실패 (OOM 등) 해도 조각 전체를 버리지 않고, 실패 장면만 끝에 작업자 1 개로 다시 채점 (두 번째도 실패하면 예전처럼 종료).
- `cinesync/newsubj.py` text: 사람 판정에 skateboarder 등 추가 (전에는 'it' 대명사), 'toward the camera' 같은 자기모순 템플릿 제외.
- `cinesync/keeper.py`: 목록에 Ours 예측이 없는 세그 (test 밖 key) 가 섞이면 영상 전체를 건너뛰던 것 → 그 세그만 빼고 렌더.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `cinesync/prep.py --stage anchors`: scene graph 모든 노드의 track·OBB (export_target_track 식 그대로) + VLM 지칭구 (instance_desc_r739) → subjects_all.npz/json (subject 바꾸기용). 기존 코퍼스 subject 와 track 0 · OBB 2e-5 일치.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `camera_generation/dataset/cinesync/keeper.py`: CineSync 목록 (`<dataset>/<video>/<key>`) → 모델 열 depth warp 비교 영상. 예측이 이미 있는 세그는 추론 없이 렌더만, 영상 단위·이어하기·shard. 출력 results/keeper/<tag>/.

### Changed
- `pipelines/ms5/run.py`: SiF inview 단계 CPU 스레드 4 → 12 (`LCV_INV_THREADS`, 결과 같음) — 점군 굽기가 CPU 병목이라 GPU 사용률이 들쭉날쭉.
- `cinesync/usbuild.py`: user study v2 한 화면 구성 — 후보 A–D 열마다 depth warp 렌더 위·Vista 영상 아래 (동기 재생), 질문 6 개 (Q1 지시 이행 · Q2 피사체 프레이밍 · Q3 카메라 움직임 · Q4 영상 화질 · Q5 렌더·원본 일관성 · Q6 영상 속 카메라), 흰 영역 안내.
- `cinesync/usbuild.py`: user study v2 — 본 문항 20 (track 2 제외) 중 참가자마다 10 + attention 2 (배정 목록 서버 기록), 카메라 용어 그림 (지침·문항 화면), attention 정답 위치 무작위, /api/export 는 EXPORT_KEY 일치 때만.
- CLaTr 추출 기본을 예전 (GenDoP 공식과 같은 무작위 샘플 1 회) 으로 되돌림 — 평균 잠재는 `CLATR_MEAN=1` 일 때만 (`extraction.py` · `mspost` mu_base · `swap_scores` 섞임 검사 기본 = 샘플 판). 11-14~15 평균 판 표는 results/20261114_clatr_mu 에 그대로 둠.
- CLaTr 추출 평균 잠재 기본 (`main/evaluate/CLaTr/src/extraction.py`, `CLATR_SAMPLE=1` 이면 예전 샘플링) — E.T.·GenDoP 원 평가 config (`sample_mean: true`) 와 같은 결정적 프로토콜. `swap_scores.py` 는 잠재 방식이 다른 결과의 병합을 거부, `mspost` base 도 평균 잠재. 기존 표 재채점판 results/20261114_clatr_mu.
- `cinesync/prep.py`: dataset `trumans` 추가 (v6_full/dynpose/tru_* 1,223 편 = TRUMANS test, v6 split 에는 없음) · splits trumans_trackh01 (10,914) · trumans_all. CineSync v6 폴더의 tru_* 를 trumans/ 로 이동.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- SPECS.md §1.9 문장 정본 표 (text_vlm = prompts_vlmfin · text_tag = tagtext_r10m · subject = subject_text_fin). CineSync splits/README.md · v6_test_excluded.txt (f7643cc6 9 세그).

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `cinesync/prep.py --stage vocab`: CineSync/vocab/presets.json (데이터에 쓰인 preset 82 종 = v5f 고정 76 종 + split 밖 6 종, aim·group·별칭·split 별 세그 수).
- SPECS.md §4 지표 정의 (FD·Coverage·CLaTr·CLaTr-Tag·F1·SiF rate/frac/visible 두 열·mesh·ESDF·diversity·jerk — 대상 세그·코드).

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `camera_generation/dataset/cinesync/pack.py`: 폴더 안 생성 카메라 (`*_transforms_pred.json`) 를 run 단위 `results/preds/<run_id>/pred.npz` (OpenCV c2w) 로, 세그별 지표 (per_entry·rows·preds.npy 등) 를 `results/metrics/<run_id>/` 로 보존 + 원본 대조 (SPECS §3). 원본은 지우지 않음.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- SPECS.md §3 산출물 보존·정리 규칙: 생성 카메라와 세그·카메라별 지표 (per-entry 표 · CLaTr 세그별 latent·점수) 는 run 단위로 묶어 results/preds · results/metrics 에 보존, 채점 입력 symlink·smoke 만 삭제.

### Fixed
- `cinesync/prep.py`: tag 문장을 release baseline 정본 (tagtext_r10m `prompts_tagtext.json` concise) 으로 연결 (예전 prompts_tagpl 은 1,175 편·세대별 필드 달라 555 편만 잡힘), scene graph 는 out_dynpose_v5nd 없으면 out_dynpose_v5 로, src 는 실경로 (realpath) 기록.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- SPECS.md §2 모델 규약: Ours · E.T. (release / CineSync A+OBB ss) · GenDoP (release / 영상 CineSync) 의 ckpt·학습 변형·입력 변환·출력 역변환·좌표 변환표·알려진 문제 (근거 경로:줄).

### Changed
- `cinesync/prep.py`: 병렬 안전·이어하기 기본화 — 고유 임시 이름 + 원자 교체, 영상 단위 flock, 단계별 입력 지문 (바뀌면 다시 만듦), index·splits 원자 교체. SPECS.md §1.7 병렬·이어하기 규칙, §1.8 v1 형식 주의 추가.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `camera_generation/dataset/cinesync/prep.py`: CineSync v1 prep 드라이버 (stage ingest·subjects·segments·check·splits·index). v6 영상을 표준 파일 (meta.json · camera.npz · subjects.json/npz · segments.json · segments_gt.npz) 로 쓰고 큰 파일은 원본 경로 참조. 원본과 대조 (camera·GT c2w 최대 오차 ~1e-7).

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `SPECS.md` 신설: CineSync v1 데이터 표준 저장소 규약 (위치 `data/CineSync/<dataset>/<video>` — 2026-11-14 사용자 "폴더 이름은 우리 데이터셋 이름 CineSync", split 은 목록 파일, 영상당 파일 형식·좌표 규약, prep/run 분리, 이전 절차, 알려진 위험). CLAUDE.md 가 가리키던 SPECS.md 가 없던 것을 채움.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `latentcam/scripts/eval/evsrc.py`: 채점용 eval 폴더를 symlink 대신 `evsrc.json` 매니페스트 (pred·ref·caption 출처 폴더 + 이름 목록) 로 표현 (2026-11-14, 파일 수 한도 대응). env `LCV_NOLINK=1` 일 때만 만들고, 매니페스트가 없으면 모든 채점기는 예전 경로 그대로.
- CLaTr `extraction.py`: env `CLATR_SEED` 가 있으면 잠재 샘플링 seed 고정 (검증용, 기본은 예전처럼 seed 없음).

### Changed
- 채점기 매니페스트 지원 (옵션 분기, 기본 동작 불변): `clatr_score_dir.py` · `traj_time_metrics.py` · CLaTr `caption_dataset.py` · `trajectory_dataset.py` · `dataset/eval/{pred_collision_rate,eval_subject_in_frame,box_sif,subject_inview}.py`. v6 30 + TRUMANS 10 세그에서 CLaTr(seed 42)·ESDF·traj·box SiF 결과가 예전 symlink 방식과 동일.

### Changed
- CLAUDE.md: GPU 4·5 임시 허용 종료 (2026-11-14 사용자), `tmp/gpuq/allowed` 를 `0123` 으로 되돌림.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `eval_testset.py` / `collision_guidance.py`: 순수 계산 시간 계측 (env `LCV_PURE_TIMING=N` · `LCV_CG_TIMING`, 기본 꺼짐 = 기존 동작 동일) — sample() 반복·SceneBank 미리 올림·guidance 구간별 (decode·loss·stats_grad·backward·update) 시간 → pure_timing.json.
- `render_pred_depth_warp.py --hole_per_frame`: index.json 에 프레임별 hole 비율 (기본 꺼짐).

### Changed
- CLAUDE.md: GPU 4·5 임시 허용 (11-13 사용자 "그만 쓰라고 할 때까지"), 허용 목록 단일 출처 = tmp/gpuq/allowed.

### Fixed
- `cache_molmo2_embeddings.py --free_from_override`: free 변이를 override 문장이 빈 것 (relabel 문장 파일의 aim) 으로 판정. prompts.json (옛 graph aim) 과 relabel aim 이 다른 CineScene relabel2 에서 assert 로 멈추던 문제. 기본 off = 예전 그대로.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `utils/collision_guidance.py` `collision_guidance_norm_reg=joint_acc`: normalized one-step 을 joint loss 한 번 갱신으로 — J = 충돌 + λ_f·framing + λ_vacc·Σ‖Δp_{t+1}−Δp_t‖²/S² + λ_wacc·Σ‖ΔR_{t+1}−ΔR_t‖² (절대 가속도, 충돌 표본만), x0 ← x0 − w·∇J/‖∇J‖. `eval_testset.py`·`config.yaml` 에 `collision_guidance_lam_vacc`·`lam_wacc` (기본 0). 기본 norm_reg=0 은 예전 그대로. R1003.

### Fixed
- `utils/collision_guidance.py`: `mode=mpgd opt=norm` (one-step 정규화 경사) 가 λ_f·λ_vel·λ_rotvel 을 무시하던 것 — `collision_guidance_norm_reg` (기본 0 = 예전 그대로) 를 켜면 reg 경사를 정규화 보폭 안에서 더한다 (보정량 ≤ w). R1000.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `exec/prepare_et_d200.py --scene_scale`: E.T. 학습 데이터 translation·subject·OBB 를 S_scene (avg_scale_context_first_cam) 으로 나눔, evaldir 는 ×S 로 복원, 기존 데이터를 ÷S 로 바꾸는 `rescale` stage. 기본 꺼짐 (예전 그대로).

### Fixed
- `eval/gendop_release_infer.py`: GenDoP scale 토큰 디코드를 학습 인코딩 (log10) 과 맞춤 — `10**(tok/bins·4−2)` (`--scale_decode log10` 기본, 예전 `exp` 는 옵션). npz 에 `scale_decode` 기록. 기존 `--no_scale_token` 채점 결과는 동일.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `eval/gendop_preds_to_eval_dir.py --scene_scale`: GenDoP 출력 = 단위 궤적 × 10^s_pred × S_scene (avg_scale_context_first_cam). 기본 꺼짐 (예전 그대로).

### Changed
- `eval/gendop_release_infer.py`: GenDoP 영상판 prefix 토큰 수를 `77 + 2·T·Q` 로 (video_cond 의 T 를 따름, 기본 49 → 예전 469 그대로). R996 dense 판 (T13·Q16 = 493) 추론 대비.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- **SiF mesh visible** (R994, 사용자 11-12): `fit/ingest/blender_raycast_server.py` screen 이 프레임별 `inscreen` (사람 mesh 정점 중 카메라 앞·화면 안 비율) 을 같이 돌려주고, `lbm/blender_raycast.mesh_screen_series` (`n_occ` 인자, 기본 24 = 예전) · `eval/eval_subject_in_frame.py` (`--mesh_n_occ`, 행 `sif_visible_mesh` = 프레임 평균 inscreen × visible) · `eval/scene_score.py` frac_rate 에 `sif_visible_mesh` 추가. 기존 열·값은 그대로.
- **`dataset/fit/bank/sample_camera_bank.py` · `fit_hole_ladder.py` `--dyn_mask_dir`** (R990, 기본 None = 예전): 뱅크 tau·fit 이 recon 의 dynamic mask 대신 지정 폴더 mask 로 점군을 굽는다 (soapbox cart 앞 프레임 보강 mask). `configs/bank/r990_soapbox_tor.json` (soapbox track_orbit_right · cart dyn_0 GT fit).
- **`dataset/viz/viser_cloud.py` `--device`** (R990, 기본 cuda = 예전): memory cloud 를 구울 장치 — GPU 가 꽉 찼을 때 cpu 로 띄운다.
- **`dataset/viz/viser_cloud.py` `--dyn_mask_dir`** (R988, 기본 None = 예전): memory cloud 의 dynamic mask 폴더 (soapbox `dynamic_mask_r988` = 타고 있는 두 사람 + cart 합쳐 빈틈 메운 mask).
- **`dataset/lbm/render.py` · `viz/render_pred_depth_warp.py` `--dyn_mask_dir`** (R984, 기본 None = 예전): memory cloud 에서 recon 의 dynamic mask 를 지정 폴더 (예 `dynamic_mask_r984` — SAM3 역방향 전파로 soapbox cart 0~10 프레임 보강) 로 바꾸고 static mask 에서 그 영역을 뺀다. npz 경로에서는 assert.
- **`dataset/eval/subject_inview.py` `--tru` `--cloud_source`** (R986, 기본 0 / npz = 예전): TRUMANS 세그도 계산 (graph_root·eval_data 를 TRUMANS 로), cloud.npz 가 없는 씬은 memory 로 굽기. arm 이름이 GT 로 시작하면 `_transforms_ref.json` (GT 카메라) 을 읽는다.
- **`dataset/lbm/render.py` · `viz/render_pred_depth_warp.py` `--dyn_erode` `--dyn_edge_ratio` `--static_edge_ratio` `--static_edge_band`** (R977, 기본 0 = 예전 그대로): `--cloud_source memory` 에서 점군을 굽기 전 dynamic mask 를 N px 깎고, dynamic 픽셀 중 5x5 깊이 max/min 비 > 값을 버리며, 원래 dynamic mask 둘레 band px 안 static 픽셀도 같은 비로 거른다 — soapbox 카트·사람 테두리 줄무늬 (flying pixel) 정리 (사용자 11-11 "mask 테두리 trimming"). `viz/viser_cloud.py` 에 `--cloud_source memory` + 같은 trim 인자 (기본 npz = 예전).
- **`dataset/eval/subject_inview.py` `--occl_down` `--frame_stride` `--threads`** (R966): 가림 판정 depth 를 1/N 해상도로, 프레임 간격, 워커 torch 스레드 수 (CPU 경합 방지) · as_completed 진행 표시.
- **`dataset/eval/gendop_release_infer.py` `--video_cond_r945`** (R975, 기본 "" = 예전 그대로): GenDoP 영상 조건판 ckpt (R945 — 49 프레임 CLIP 8x8 캐시 → 프레임별 query 4 개, `num_cond_tokens` 469) 추론. rgb·depth 자리에 캐시 특징을 넣고 `video_cond.patch(model)` 로 encode_cond 를 바꾼다.
- **`latentcam/scripts/run_main_custom.py`** `--run` · `--ckpt` (기본 = main 그대로): main 외 run (예 dropout 0 ablation T+G) 으로도 돌린다. run 의 config 가 `peav_layer: null` (Molmo2 안 씀) 이면 Molmo2 캐시 경로를 넘기지 않는다. warp 열 이름 = `Ours (<모델 tag>)`.
- **`dataset/eval/subject_inview.py`** (R966) SiF visible 점 개수 판: 프레임마다 (화면 안 · 카메라 앞 · 안 가려진 subject 점 수) / (subject 점 전체). 가림 = 그 프레임 점군 렌더 depth 와 비교 (여유 0.02·S, `occlusion_series` 와 같음), `--occlusion 0` 이면 투영만. 기존 `subject_visible_*` (화면 안 실루엣 중 가림 비율 — 화면 밖은 안 깎음) 과 다른 열이라 기존 표는 그대로.
- **`latentcam/scripts/run_main_custom.py`** (R958) 영상 · subject (앵커 id 또는 이름) · 카메라 문장 · object-centric 여부 · GPU 를 주면 main 모델 (v6 main, last.pth) 로 바로 생성하고 depth warp 까지 `results/run_main/<name>/` 에 저장 (`job.json` 에 입력·해석된 세그·모델·seed). 원 코퍼스는 안 쓰고 job 마다 링크 코퍼스를 만든다 (기준 세그 track·box·Molmo2·dense depth 재사용, 문장만 교체, umT5 즉석). `--oc 0` 이면 track·box valid False 사본 + Molmo2 빈 문장 (학습 때 free 와 같음). `--jobs <tsv>` 로 여러 개를 모델 한 번 올려 처리.
- **`dataset/viz/source_grid.py`** (R957) 번호 붙인 4x4 source 격자 영상 (16 개씩 `<prefix>_pNN.mp4` + `index.tsv`). `--seg_list` 모드 = 코퍼스 `images_4` + 대표 object-centric 세그 앵커 mask 윤곽 · edge 프레임 수 (앵커·mask 는 `pred_collision_rate._anchor_of`/`_subject_masks` 그대로), `--videos_tsv` 모드 = 코퍼스 밖 mp4 (keeper 등) 49 프레임 균등 추출. R954 충돌 영상 격자에 이어 두 번째 쓰임이라 승격.
- **`dataset/exec/prepare_et_d200.py` `--et_overrides`** (R944): E.T. infer 에 추가 hydra override (예 `dataset.char.num_feats=12` — OBB 12 채널 char 로 학습한 ckpt). 기본 빈 값 = 기존 그대로.
- **`latentcam/main/train_latent_cam_dm.py` `mmdit_kw`** · **`main/conf/config.yaml` `srccam_dropout`** (R941): MMDiT srccam 토큰 dropout 을 config 로 (null = 모델 기본 0.1, 예전 그대로).
- **`latentcam/scripts/eval_testset.py` `--noise-per-entry`** · **`main/train_latent_cam_dm.py` `sample(generator=list)`** (R932): x_T 를 표본별 (seed, 이름 crc32) generator 로 — 배치 구성·subset 과 무관하게 같은 표본은 같은 노이즈 (충돌 세그만 골라 guidance 로 다시 생성할 때 base 재현). 기본 꺼짐 = 배치별 (seed+step) 그대로.
- **`latentcam/scripts/eval_testset.py` `--drop-geo`** · **`models/camera_diffusion_model_mmdit_v2.py` `force_drop_dv`** (R929): 추론에서 geometry 토큰 (dense depth+srccam) 을 학습 dropout 과 같은 null (dkeep=0) 로. condition 하나씩 빼기 추론 ablation 용. 기본 꺼짐.
- **`latentcam/utils/collision_guidance.py`** (R925) single-step (`mode=energy`) 에서 `lam_vel`·`lam_rotvel` > 0 이면 충돌 한 걸음 뒤 그 지점에서 속도 보정 한 걸음 (입력 유지형 reg 는 x0 에서 기울기 0 이라 한 걸음 식에서는 효과가 없었다). 둘 다 0 (기본) 이면 기존과 같음.
- **`latentcam/utils/collision_guidance.py`** · **`scripts/eval_testset.py`** · **`main/conf/config.yaml`** (R917) `collision_guidance_window` (`last` 기본 = 마지막 k 스텝, 예전 그대로 · `first` = 초반 k 스텝에만 guidance).
- **`latentcam/main/conf/config.yaml`** (D66) `collision_guidance_terms` 기본값 `esdf,knn,dyn,shell` → `esdf,dyn` (사용자 11-09 ESDF+dyn 통일). `collision_guidance_w=0` (기본, 꺼짐) 이면 동작 변화 없음.
- **`latentcam/utils/collision_guidance.py`** · **`scripts/eval_testset.py`** · **`main/conf/config.yaml`** (R916) `collision_guidance_lam_rotvel` (prox 전용, 기본 0 = 끔): 프레임 간 상대 회전 `R_{t+1}R_tᵀ` 를 guidance 입력 x0 의 것과 맞추는 회전 속도 reg. 절대 방향은 자유 (기존 `lam_rot` 은 절대 회전 유지).
- **`dataset/exec/run_director_batch.py`** (R909) `--et_frame cam0` (opt-in): E.T. release 입력·출력 frame 을 E.T. 데이터 실측 규약 (원점 char0 + 첫 카메라 OpenCV 축 전체, y down·pitch 포함, `R_et_w = R_c0ᵀ`) 으로 맞춘다. 기존 `yup` 가정 (y 중력 up) 은 E.T. 대비 z 축 둘레 180° 뒤집혀 출력 카메라가 400/400 거꾸로 섰다 (dot(cam up, world up) −0.92). 기본값 `yup` 이면 기존 그대로.
- **`dataset/eval/scene_score.py`** (R891 평가) `--mesh_meta_recon 1` (opt-in): mesh 전용 SiF 에서 cloud.npz 가 없는 scene 은 K·해상도 meta 를 recon 에서 읽는다 (TRUMANS matched 1,223 scene 중 cloud.npz 161 개뿐). 기본값이면 기존 그대로.
- **`latentcam/utils/collision_guidance.py`** · **`main/train_latent_cam_dm.py` `sample(guide=)`** · **`scripts/eval_testset.py`** · **`main/conf/config.yaml`** (R893/R889) 추론 충돌 guidance: fm 샘플링의 마지막 k step 에서 x0 → VAE decode → world 카메라 → 충돌 energy (ESDF·knn 정적·동적 점, 선택 shell) 기울기로 보정. mode mpgd (기본)·energy·dps, prox (Adam) + latent 근접 λ_z · 속도·가속도 · framing reg, 적용 구간·세기 옵션. eval_testset `--dump-latent`. 기본값 (`collision_guidance_w=0`) 이면 기존과 비트 동일. 파일럿 v6: 충돌 세그만 재생성 + ESDF+knn (S1_PE03k25) 로 esdf any 0.31 → 0.053 (SOTA 최저 0.083 아래).
- **`dataset/fit/corpus/match_test_distribution.py`** (R898) 기준 test 목록 (v6) 의 preset·aim·oc·subject 분포에 맞춰 다른 풀 (TRUMANS 전량) 에서 층화 추출 (영상·recording round-robin, seed 고정). 산출 seg_list_dynpose_test_tru_matched.txt (6,027 세그 · 1,223 영상 · 52 recording, preset TV 0.137 → 0).
- **`dataset/eval/scene_score.py`** · **`eval_subject_in_frame.py`** (R894) `--sif mesh` 전용 경로 (`mesh_only`, `mesh_screen_meta`): 점군 렌더·GPU 없이 GT 캐릭터 mesh 만으로 TRUMANS SiF (mesh_columns 정의 그대로, 49 프레임). 기본값이면 기존 동작 그대로. TRUMANS oc 893 세그 × 15 arm 562 s.
- **`dataset/eval/eval_subject_in_frame.py`** · **`lbm/render.py`** (R885) SiF 렌더 가속 옵션 `--sif_frame_stride` (샘플 프레임 위 같은 접기, 행에 stride 기록) · `--render_batch_size` · `--sif_group_render` (같은 scene·프레임의 arm 카메라를 점 gather 한 번으로 묶어 렌더, subject mask GPU 상주). 기본값이면 기존과 같음. 25 scene × 6 arm 검증: stride1+bs4e7+group 2.5× (in_frame 다른 행 9/612), stride4 까지 8.0× (frac 차 ≤0.009, rate·vis_min 은 관대해짐 — 49 프레임 표와 섞지 않음). Vista4D `render_frame` 의 `points_color=None` 허용은 중첩 repo 쪽 수정.
- **`dataset/eval/box_sif.py`** (R886) 렌더 없이 subject 3D box (학습용 `*_oc.npz`) 를 예측 카메라로 투영한 SiF (CPU). 열 이름·정의는 scene_score 의 SiF (rate·fraction × 전체·안쪽 80%) 와 같고 8 꼭짓점 엄격판 추가. object-centric 4,408 세그 × 23 arm 46 s. 렌더 SiF 대조 (30 세그 × 6 arm) rate 일치 164/180.
- **`dataset/eval/scene_score.py`** (R879) 충돌 (shell·esdf·knn·TRUMANS mesh) + SiF (점군 렌더·TRUMANS mesh) 를 scene 당 한 번만 읽어 여러 arm × entry 를 한꺼번에 채점. 산출 형식은 pred_collision_rate · eval_subject_in_frame 와 같고, SiF rate·fraction × 프레임 전체·안쪽 80% (frac_rate.json) 를 추가. 검증: 충돌 per-entry diff 0 (v6 384·TRUMANS 135 행 × method), SiF 렌더 열 차이는 기존 스크립트 재실행 간 비결정성 수준, TRUMANS 2,673 s → 553 s.
- **`dataset/eval/pred_collision_rate.py`** · **`eval_subject_in_frame.py`** (R879/R878) 이미 읽은 scene 을 받는 진입점 (scene_rows 등) · `--method mesh` (TRUMANS GT mesh 충돌, mesh_behind_profile). 기존 CLI 기본 동작 불변.
- **`dataset/lbm/render.py`** `open_renderer(recon=)` · **`dataset/scene_graph/io.py`** `load_scene(recon=)` (R879) 호출자가 읽은 recon 재사용. None 이면 예전 그대로.
- **`latentcam/scripts/eval/eval_chain.py`** (R878) `--esdf_cache` · `--coll_workers` · `--max_batches` · `--skip_eval_clatr` + coll 단계 mesh. 기본값이면 예전 그대로.
- **`dataset/viz/viser_cloud.py`** (R874) screenshot 3 종 (save PNG · layered · all) 이 점 크기를 반영 — 렌더 동안 점 크기를 GUI point size × `point size x (shot)` × (렌더 높이 / 캔버스 높이) 로 바꿨다가 되돌린다. 배율 1·브라우저 크기면 예전과 같음.
- **`dataset/viz/viser_cloud.py`** (R873) layered screenshot 에 `motion` 레이어 (활성 target = eval_dir arm·뱅크 변이) 와 `motion+pin`·`motion+cam_source` 조합 추가 — 예전엔 활성 motion 이 `all` 에만 나왔다. 레이어마다 보임 상태를 바꾼 뒤 `server.flush()` + 0.4 s 대기 후 렌더 (이전 레이어가 찍히던 경쟁 상태).
- **`latentcam/scripts/eval_testset.py`** (R867) `--sample-seeds 42,1,2` + `--out .../x_s{seed}`: 모델을 한 번 올리고 시드마다 같은 추론을 연속으로 (seed 파밍용). 이미 `test_valid.txt` 가 있는 시드는 건너뜀. 다중 실행의 s42 = 단일 `--sample-seed 42` 와 값 일치 (max diff 0). 안 주면 예전 단일 실행 그대로.
- **`dataset/exec/run_vista4d_gen.py`** (R866) `--batch <jobs.json>` · `--batch_name`: job 여러 개를 recon·cam·out 은 job 마다, gen 은 CSV 한 장으로 한 번 (Wan 14B·umT5 를 한 번만 올림). job 별 `frame0_tol` 로 예측 frame0 위치 허용 오차를 완화 가능. `--batch` 를 안 주면 예전 단일 실행 그대로.
- **`latentcam/main/train_latent_cam_dm.py`** (R853) `val_every_epochs` (config 기본 1 = 예전 그대로): N epoch 마다와 마지막 epoch 에만 검증·last/resume 저장. 작은 데이터 (TRUMANS 만) 를 main 과 같은 step 수까지 늘릴 때 검증 비용을 줄인다.
- **`latentcam/scripts/eval_testset.py`** (R852) 환경변수 `EVAL_T5_DEVICE=cpu`: umT5 텍스트 인코더 (약 22 GB) 를 CPU 에 두고 임베딩만 GPU 로 옮긴다 — 학습 2 개가 올라간 GPU 에서 정성 추론이 OOM 나던 것. 미설정이면 예전과 같음.
- **`dataset/eval/pred_collision_rate.py`** (R818) `--frames_col`: esdf · knn 판 per_entry.csv 에 충돌 프레임 번호 열 `coll_frames` (공백 구분). 안 주면 예전과 같은 열.
- **`dataset/viz/render_pred_depth_warp.py`** (R818) `--collided_frames <라벨>=0,3,4` (반복 가능): 그 열의 해당 궤적 프레임에서만 빨간 테두리 (충돌 프레임 표시). 안 주면 예전과 같음.
- **`dataset/viz/render_pred_depth_warp.py`** (R818) `--collided <라벨>` (반복 가능): 그 `--eval_dir` 이름의 열 타일에 빨간 테두리 (충돌 표시). 안 주면 예전과 같음.
- **`latentcam/scripts/prepare_clatr_vista.py`** (R811) `--alt_prompts_file <prompts_*.json> --alt_name <이름>`: 두 번째 문장 판 (예 VLM `prompts_vlmfin.json`) 을 `<scene>__<idx>__<alt_name>_caption.json` 변형으로 쓰고 CLIP 캐시도 만든다 → CLaTr 학습 `+dataset.caption.text_variants=[caption,<alt_name>]` 로 샘플마다 rule·VLM 중 무작위. 비우면 예전과 같음.
- **`latentcam/main`** (R806) `prompts_mix_eval {rule,vlm}` (val/test 를 rule 문장 또는 섞을 문장 파일 `prompts_file_mix` 로; 기본 rule) · `text_emb_cache_mix_path` (두 번째 umT5 캐시, 주 캐시 miss 때 조회) · `depth_vid_dense_dyn` (dense 입력의 동적 mask 채널 on/off, 기본 true = 지금과 같음). train 반반 섞기는 기존 R495 `prompts_file_mix`·`prompts_mix_prob` 그대로 사용.
- **`dataset/eval/pred_collision_rate.py`** (R804) `--esdf_cache <dir|auto>` · `--stage build_cache`: scene 단위 ESDF 캐시 (정적 occ·EDT·free, all_static 판, 앵커 점, 동적 점 r/8 묶음) 를 <graph>/<video>/esdf_cache.npz 로 한 번 굽고 평가 때 읽음 — 격자는 scene 마다 고정 (정적 점 1~99% ∪ 소스 카메라 + 여유). 평가 7.0 → 0.43 s/scene, 파일 2~5 MB. 옵션 없으면 기존 경로 그대로 (행 단위 동일).
- **`dataset/lbm/cloud.py`** (R804) `--indices_dtype {int32,int16}`: cloud.npz 의 픽셀 인덱스 (f,h,w) 를 int16 으로 저장 (scene 당 1.45 GB 중 513 MB → 256 MB, 범위 assert). 읽기 (load_cloud) 는 둘 다 int32 로 되돌림. 기본 int32 = 예전 그대로.
- **`dataset/eval/pred_collision_rate.py`** (R803) `--method esdf` 에 `--all_static` (동적 점도 49 프레임 합집합으로 정적 점유, 동적 KD-tree 판정 끔) · `--exclude_subject` (그 entry 의 앵커 mask (merged_from 포함) 픽셀을 점유에서 뺌, 앵커별 occ/EDT 캐시) · `--subject_dilate`. 둘 다 끄면 기존 esdf_scene 그대로 (4 씬 58/58 비트 동일).
- **`dataset/eval/eval_subject_in_frame.py`** (R794) `--allow_empty_dynamic_mask` (lbm.cloud 가드 통과 — DynPose-100K-nd 는 "동적 없음" 판정 씬이 정상적으로 all-zero) · `--skip_scene_errors` (cloud 를 못 굽는 씬은 skipped 에 사유를 남기고 계속). 둘 다 기본 off = 예전 그대로. v6 test GT SiF 첫 판이 이 가드에서 두 샤드 모두 멈췄다.
- **`dataset/eval/eval_subject_in_frame.py`** (R795) `--subject_screen {render,mesh}`: TRUMANS 처럼 GT 사람 mesh 가 있으면 subject 지표 (in_frame · visible_frac/min/**mean**) 를 Blender raycast 서버의 mesh 실루엣·mesh 가림으로 잰다 (점군 값은 같은 행 `*_render` 로 남음, recording 단위 샤딩, 자기가 띄운 서버만 종료). 기본 render = 예전 그대로. 뱅크 저장값과 대조 n=45: in_frame 0.9299 vs 0.9293. 서버 호출은 `lbm/blender_raycast.py` 의 새 공용 함수 `open_mesh_clip` · `mesh_screen_series` 로 옮기고 `fit/bank/fit_hole_ladder.py` 도 이를 쓰게 바꿈 (리팩터 전후 46/46 동일).
- **`dataset/viz/render_pred_depth_warp.py`** (R792) `--footer TEXT`: 타일별 긴 캡션 대신 시트 아래에 큰 글씨 한 줄 (예 "subject: cyclist     camera: track_orbit_left"). 비우면 (기본) 예전 그대로.
- **`dataset/fit/graph/describe_instances_vlm.py`** (R762) `--crop_dim`: video_box 오른쪽 확대 칸도 mask 밖을 어둡게 (큰 정적 물체 box 안에 사람이 있으면 원본색 확대가 사람을 가리키던 문제). 기본 끔 = 예전 그대로.
- **`dataset/eval/subject_find_compare.py`** (R781) `--merged_fix`: GT mask 에 scene graph `merged_from` 트랙 ("dyn#17" 문자열) 을 같은 kind 번호로 풀어 포함 (`viz/subject_find_overlay.gt_masks` R713 규칙과 같음). 기본 끔 = 예전 채점 그대로 — 새 test 1,444 쌍 중 346 쌍이 해당.
- **`dataset/configs/bank/v5f_t150z.json`** (R775) t190 test — VLM 일치 검사로만 뺐던 33 앵커 되살림 (v5f_t150y 와 같은 route, free off).
- **`latentcam/models/camera_diffusion_model_mmdit_v2.py` · `main/train_latent_cam_dm.py`** (R746) cfg `mmdit_qk_norm: true` → `qk_norm_fix`: 블록마다 stream 별 q·k MultiHeadRMSNorm (dim_head 64) 을 실제로 붙인다. mmdit 0.3.0 MMDiTBlock 이 `qk_rmsnorm` 을 JointAttention 에 넘기지 않아 R580~ MMDiT 전부 qk norm 이 꺼져 있었다 (ckpt rmsnorm 키 0). +32,768 params. 기본 끔 = 예전 ckpt·동작 그대로, 앞으로의 학습은 켠다 (사용자 11-04).
- **`dataset/fit/graph/describe_instances_vlm.py`** (R737) `--input_mode {image,video_box,video_outline,video_outline_nocrop}` · `--video_fps` (기본 2) · `--trace_dir`. 영상판은 샷 전체 프레임을 왼쪽 전체 프레임 (mask 바깥 어둡게 + 노란 box 또는 초록 윤곽선) · 오른쪽 전 프레임 bbox 합집합으로 **고정** 자른 원본 색 crop (`_nocrop` 은 crop 없음) 으로 VLM 에 영상 입력, 영상판에서만 "outline" 금지어. 기본 `image` = 예전 6 프레임 패널 그대로.
- **`dataset/fit/graph/describe_instances_vlm.py`** (R737) `--head_noun_check` (SAM3 명사가 첫 전치사·관계사 앞 머리 명사구에 있어야 — "the black cat sitting on the chair" 거름) · `--crop_follow` (영상판 crop = 최대 bbox×1.7 고정 크기 창이 subject 중심을 따라감) · `--input_mode video_scene / video_scene_dimcrop / video_boxplain` (boxplain = 원본 + 노란 box 만, 어둡게·crop 없음) (전체 프레임은 어둡게 하지 않고 노란 box, 한 호출에서 `description` + `scene` 장면 묘사, dimcrop 은 crop 안만 mask 밖 어둡게). 모두 기본 끔 = 예전 그대로.
- **`dataset/fit/graph/describe_instances_vlm.py`** (R739) `--label_override_json` (일치 검사에서 SAM3 명사만 틀리고 mask 는 단일 물체인 노드 → VLM 이 본 물체 이름으로 바꿔 지칭구, 앵커 유지) · `--feedback_json` (일치 검사가 지적한 틀린 낱말·이유를 프롬프트에 붙여 다시). 기본 없음 = 예전.
- **`dataset/viz/viser_cloud.py`** (R741) 동적 노드 `track.extent_per_frame` 이 있으면 프레임별 box 크기로 그림 (없으면 graph 고정 크기 = 예전).
- **`dataset/configs/bank/`** v5f 2차 재구축·pool·TRUMANS 설정: `v5f_r8{a,b}_{test,all}.json` · `v5f_r8a2_test.json` (R730 subject 재선정·7번형 track_ 재fit), `v5f_pool.json` (R735 pool 확장, v5f route + 앵커 후보 고정), `r727_trumans_g20_hdrift.json` (TRUMANS track 수평 이동 판정 재fit).

### Fixed
- **`dataset/lbm/cloud.py` `num_dynamic` 집계** (R995): memory cloud 에서 visible bool 행렬 전체를 int64 로 올려 세다 14.7 GB OOM → 400 만 행씩 나눠 센다 (값 동일).
- **`latentcam/scripts/run_main_custom.py`** 작업 폴더 이름을 `{stamp}_{pid}` 로 — 같은 초에 여러 job 을 띄우면 폴더가 겹치던 것.
- **`dataset/eval/pred_collision_rate.py`** (R818) `--frames_col` 를 주면 summary.json 집계에서 문자열 열 `coll_frames` 를 평균하려다 죽던 것 (per_entry.csv 는 정상) — 집계에서 제외.
- **`dataset/viz/viser_cloud.py`** (R797) `--eval_anchor`: `--eval_dir` 궤적의 subject 노드가 `dyn_0` 으로 고정돼 있어, subject 가 다른 노드면 (cyclist 오른쪽 = dyn_1) subject track 초록선을 엉뚱한 물체에 그렸다. 기본 dyn_0 = 예전 그대로.
- **`latentcam/main/hydra_cfg.py` · `conf/config.yaml`** (R778) `+key=value` 인자가 override 정규식에 안 맞아 **경고 없이 버려지던** 문제 — `+`/`++` 접두사를 받는다. `mmdit_qk_norm: false` 를 기본 설정에 넣어 `mmdit_qk_norm=true` 로 켤 수 있게 함 (R746 옵션이 config 에 없어 `+` 로 넘겼다가 무시됨). 기본 끔 = 예전 run 그대로.
- **`dataset/fit/graph/describe_instances_vlm.py`** (R737) 영상판 mp4 를 30 fps 로 써서 4.9 s 샷이 1.6 s 가 되어 2 fps 샘플이 3~4 장뿐이던 것 → 원본 fps (DynPose 10 fps → 10 장).

### Changed
- **`dataset/fit/bank/box_height_var.py`** (R725) 프레임별 높이만 → 세 축 (OBB 로컬 l·w + 중력 z) 모두, 정지 노드 (static · VLM 정지 dyn) 는 graph 크기 고정, 잘림 판정 = 영상 다수 상태와 다른 프레임만 못 믿음, 출력에 `ext` (T,3). `export_target_track.py --box_height_var` 가 `ext` (없으면 `h`) 를 읽는다.

### Fixed
- **`dataset/eval/pred_collision_rate.py`** (R818) `--frames_col` 를 주면 summary.json 집계에서 문자열 열 `coll_frames` 를 평균하려다 죽던 것 (per_entry.csv 는 정상) — 집계에서 제외.
- `viz/subject_find_overlay.py` gt_masks — 앵커 노드의 `merged_from` 중 `"dyn#17"` 같은 문자열 track 도 mask 에 포함 (예전엔 int 만 봐서 병합된 형제 트랙이 빠졌다, R713).

- **`dataset/fit/caption/caption_cameras_datadop.py`** (R665). latentcam set 에서 split 의 entry 이름을 `target_poses.npz` 행 번호로 쓰던 것을 `keys` 이름으로 찾도록 — ReCamMaster 코퍼스 (keys 1·2·3) 에서 한 칸 밀리고 마지막 entry 가 IndexError. v5f 는 keys = 0..N-1 이라 결과 동일 (300 장면 표본 실측).
- **`dataset/eval/text_traj_consistency.py`** (R665). cinesync 형식의 다른 코퍼스용 `--v5_root` · `--segs` · `--mr_json` · `--label` · `--tag_subdir` (비우면 v5f_full 그대로).

- **`dataset/exec/run_vista4d_gen.py` · `dataset/exec/vista4d_eval_gen.sh` (새)** (R635). gen 단계가 부르던 `video_generation/results/20260819_vista4d_eval/run_eval_gen.sh` 가 10-31 디스크 정리로 사라져 Vista4D 공식 render_eval → inference_eval 2 단계를 코드 트리 스크립트로 복원 (출력 경로 `eval_data/render_<res>` · `eval_data/gen/<video>/<tag>/video_seed=<seed>.mp4` 그대로). `VRAM` env 로 `--vram_limit` 지정 가능.

### Changed

- **`dataset/fit/graph/describe_instances_vlm.py`** (R665). `--nodes <id…|first_dyn>` — 뱅크 없이 지정 노드만 지칭구를 받는다 (ReCamMaster 피사체 = 첫 dyn 노드). 안 주면 예전처럼 뱅크 anchor / `--all_nodes`.

- **`dataset/exec/native_captions.py` · `dataset/eval/arm_table.py`** 기본 코퍼스 v5f50k → v5f_all (R620). v5f50k `dynpose/` 정리에 따라 기본 split = v5f_full test (`seg_list_dynpose_s91_noroll_test.txt`), `--ref_eval_dir` 기본 = main R588 D eval 폴더. 예전 동작은 `--corpus/--split/--ref_eval_dir` 로 지정.

- **`dataset/viz/viser_cloud.py`** (R607). GUI 기본값: `source cameras` 켬 (예전 꺼짐 = `--no_source_on`) · `dynamic frames` 초기 `interval` (`--dyn_frames`, 예전 current frame) · `camera thickness` 초기 0.05 (`--cam_lw`). 소스 카메라 기본색 파랑 (0,0,255) — 예전 회색은 `--src_color 140,140,140` (R608).

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).
- `dataset/viz/add_subject_strip.py` — depth warp 비교 영상 아래에 source + subject (앵커 mask 윤곽) · 지칭구 · preset 줄을 붙여 한 편으로 이음.
- `fit/bank/box_height_var.py` — subject box 높이 프레임별 (graph 와 같은 점 추출, 중력 축 q98−q02, 잘림 상태 바뀌는 프레임 제외·5 프레임 중앙값, 정지 물체는 고정) → graph 폴더 `box_height_var.json`. `export_target_track.py --box_height_var <사이드카> --box_out_name subject_box_var.npz` 로 소비 (기본 고정 크기 = 예전 그대로).
- `fit/bank/route_presets.py` · `sample_camera_bank.py` `--track_drift_horizontal` — track 가능 판정을 수평 이동량 (G frame xy) 으로. 추종 궤적은 3D 그대로. 기본 끔.
- `dataset/viz/extract_frames.py` — 비교 묶음 manifest (영상 경로·라벨·기준 프레임 수) → preview (칸마다 frame 번호) / extract (지정 프레임을 모델마다 원본 해상도 PNG + 한 줄 sheet + index.json, 길이 다른 영상은 같은 시점으로 비례 환산) / vista (Vista 결과 폴더에서 preset 별 manifest 생성) / serve (FastAPI 브라우저 화면: 슬라이더·←/→ 로 프레임 보고 저장).
- `dataset/lbm/preset_groups.py` — preset → free / oc_look_at / oc_non_look_at (subject 위치가 궤적에 영향을 주는지 기준, 사용자 11-03). 텍스트 (v3f·R702f·R706f) · track·box (*_oc) · Molmo2 빈 텍스트 · SiF·충돌률 표 그룹의 단일 판정.
- `latentcam/main/cache_molmo2_embeddings.py` `--free_presets` (쉼표 preset 목록 — 주면 aim 대신 preset 으로 free-moving 을 골라 빈 텍스트, 비-look_at object-centric 은 Track 문장. 기본 '' = 예전 그대로) · `cache_peav_embeddings.collect` 에 preset 필드 (R723).
- `dataset/eval/pred_collision_rate.py` `--target_poses_name` (`--corpus_segs` GT 파일, 재구축 판 target_poses_ra.npz. 기본 target_poses.npz) (R718).
- `fit/bank/route_presets.py` `--force_presets_file` (영상별 preset 목록 json) · `--anchor_ids_first_valid` (`--anchor_ids_file` 목록을 우선순위 후보로, 연속성 필터 통과 첫 하나만). 기본 끔 (R718 v5f subject 교체 재fit).
- `fit/graph/describe_instances_vlm.py` `--panel_subdir` (기본 panels — 원본 패널이 쓰기 금지일 때 새 폴더).
- `fit/ingest/dynpose_dynamic_mask_from_seg.py` `--keep_dynamic_json` (어떤 강등에서도 dynamic 으로 남길 트랙, 예: 생물 목록에 없는 동물).
- `latentcam/main/dataset_dl3dv.py` cfg `target_poses_file` (기본 target_poses.npz — 재구축 *_ra 판용).
- `configs/bank/v5f_ra.json` — 새 장면 (out_dynpose_v5nd) 위 subject 교체 재fit, v5g_gate_static 상속 (static 계열 충돌 판정 포함).
- `latentcam/scripts/data/cache_patch_points.py` `--out_name` (scene4d 출력 파일명, 기본 scene_points4d.npz) · `latentcam/scripts/eval/eval_chain.py` `--eval_data` (pred_collision_rate 로 전달, 기본 = 안 넘김) · `configs/bank/v5f_nd.json` (새 mask 루트 DynPose-100K-nd 위 graph → out_dynpose_v5nd) — R717 v5f dynamic/static 재구축, 원본 보호.
- `fit/ingest/dynpose_dynamic_mask_from_seg.py` `--extra_static_json` ({video: [SAM3 track id]} 를 합집합에서 더 뺌) · `--keep_prior_demotion` (원본 from_seg.json 의 D177 강등 이어받기) · `--out_eval_data` (원본 recon 대신 새 eval 루트에 dynamic_mask 만 실제 폴더, 나머지는 심볼릭 링크). 기본 꺼짐 = 예전 동작 (R717, v5f dynamic/static B안 — 원본 보호).
- `viz/render_target_cams_warp.py` `--corpus_subdir --out_root --keys` — dynpose 코퍼스 target 포즈 depth warp (R704).

- **`dataset/fit/graph/describe_instances_vlm.py --validate_v2 --max_words N`** (R700). 금지어 (frame·camera·video …) 를 낱말 단위로 보고 라벨에 든 금지어는 허용 ("picture frame"·"doorframe"), description 최대 낱말 수 인자화. 기본 끔·14 = 예전 검사 그대로. v5f exhausted 600 노드 중 453 을 VLM 문구로 회복 (원인: 부분문자열 금지어 282 · 14 낱말 초과 269 · base noun 64).

- **`dataset/viz/subject_find_overlay.py --graph_root --text_json`** (R698). scene_graph 루트 (기본 out_dynpose = 예전 그대로) 와 지칭구 override 를 인자로 — v5f (out_dynpose_v5) · R691 GT 지칭구 투표 실패 사례 영상에 사용.

- **`dataset/fit/graph/describe_instances_vlm.py --nodes_json`** (R694). 영상마다 다른 지정 노드 (`{video: [node_id]}`) 만 설명 — `--nodes` 보다 우선, 안 주면 예전과 같다. v5f nogtcoll 세그먼트 중 앵커 지칭구가 없는 5,646 노드 (4,476 편) 를 예전 지칭구 방식 그대로 `out_dynpose_v5/<v>/instance_desc_r694.json` 에 채우는 데 사용.

- **`latentcam/models/intent_planner.py`** (R693). `synthesize_l1_verbatim` 에 free-moving 용 옵션 두 개 (기본 False → 예전 프롬프트 그대로): `subject_ref` = subject 지칭구를 그대로 넣되 기준점으로만 (따라가기·겨냥·중앙 유지 금지), `scene_note` = 장면 한 구절 (물체 나열·다른 사람/동물 이름 금지). v5f_all free 세그먼트 L1s2e 텍스트 재생성 (`prompts_intent_L1s2e_subj.json`) 에 사용.

- **`dataset/fit/bank/molmo2_track_lift.py` `--graph_root` · `--text_json`, `dataset/eval/subject_find_compare.py` `--corpus_root` · `--graph_root` · `--sam3_root` · `--pairs_file` · `--found_dir`** (R691). SAM3 noun + Molmo2 점 vote subject 찾기를 v5f 코퍼스 (out_dynpose_v5) 와 쌍별 임의 텍스트 (`{"<video>__<anchor>": {"noun","phrase"}}` — GT 지칭구 / 모델 입력 캡션에서 뽑은 구) 로 돌리고, 외부 vote 폴더를 같은 정의 (프레임 IoU≥0.5 hit, 쌍 성공 = hit ≥0.5, 3D 오차) 로 채점. 안 주면 예전 동작 (d200 · out_dynpose · instance_desc/라벨). 사용자 11-02 "SAM3+Molmo2 로 subject 일치율 — GT text 와 input text 둘 다".

- **`latentcam/models/camera_diffusion_model_latent.py` · `main/train_latent_cam_dm.py` · `scripts/eval_testset.py`** (R684). 전부 cross-attention DiT 에 4D 점 구름 조건 (`scene_points4d_cond`) — MMDiT v2 R582 와 같은 토큰화 (정적 FPS 점 MLP · 동적 프레임별 query pool + 카메라 토큰 시간축 PE · null 토큰 · dropout) 를 dense 기하와 같은 0 초기화 gated CA (`pc_layers`·`pc_gate`) 로, `video_point_pe` (Molmo2 패치 3D PE, `vp_mlp`) 도 DiT 에서. 모듈은 `__init__` 맨 끝에서만 만들어 끄면 state_dict·초기화·forward 가 예전과 비트 동일 (old/new 같은 seed 비교 확인, R612 smoke 키 그대로). `dit_pc_kw(cfg)` 를 train·eval 공용으로. 사용자 11-02 2×2 arm (MMDiT/DiT × dense/4D) 의 DiT×4D 칸.

- **`dataset/configs/bank/r678_trumans_g20_visible.json` (새)** (R678). TRUMANS 학습 GT 를 소스 영상에 **보이는 것만** 으로 판정 (v5f 와 같은 기준, 사용자 11-02 "A 로 먼저"): r677 에서 `--collision_source depth` · `--ray_gate` 끔 · `--subject_screen render` · mesh 단계 생략. 파일럿 4 클립 사용 가능 행 35 → 40, τ 중앙 커짐. B (r677, 안 보이는 geometry 포함) 는 주변 geometry 조건 (4D 점) 학습 때 쓰도록 기록.

- **`dataset/configs/bank/r677_trumans_g20_both.json` (새)** (R677). r675 와 같고 fit `--collision_source both` (GT mesh 점유격자 ∪ 소스 GT depth shell). 파일럿 4 클립: 사용 가능 행 수 동일 (10·10·7·8), fit 시간 평균 82 → 112 s (클립당 뱅크 약 410 → 440 s). 사용자 11-02 "시간상 큰 차이가 없으면 둘 다 쓰자". τ 뱅크는 r675 것 공유.

- **`dataset/fit/ingest/trumans_dynamic_objects.py` · `trumans_object_motion_worker.py` (새)** (R676). TRUMANS 렌더 클립에서 사람이 움직인 물체 (병·컵·책·문 등, EMPTY 부모 애니메이션) 를 Blender `matrix_world` 로 찾아 (이동 > 0.02 m 또는 회전 > 3°) `dynamic_mask`·seg_instances(dyn) 에 더하고 정적 instance 에서 뺀다. 재렌더 없이 렌더 work 의 index pass 로 후처리, `avg_scale_static` 재계산, `<recon>/dynamic_objects.json` 기록. 사용자 11-02 "사람이 뭐 들고 움직이는 것도 mask" → "고쳐줘". `trumans_to_recon.py` 는 그대로.

- **`dataset/configs/bank/r675_trumans_g20_gate_t10.json` (새)** (R675). r674 (모든 preset 충돌 게이트) 에서 클립당 목표 카메라 5 → 10 (`route --target_variants` · `fit --fallback_target`). 사용자 11-02 "source 영상을 줄이고 카메라를 늘리면" — TRUMANS g20 소스는 chunk 당 2 편 (1,380 편, 피사체 화면 비율 med·end ≤ 0.2).

- **`dataset/configs/bank/r674_trumans_g20_gate.json` · `v5g_gate_static.json` (새)** (R674). 사용자 11-02 "static, track look at, track hold 를 포함한 모든 preset 충돌 감지": 각각 r487_trumans_v5f / v5f_pushsubject 에 `fit --gate_static` (D192, 정지 preset 에도 over() 게이트 1 회 → `<사유>_blocked`) + `--retry_status` 에 `*_blocked` 7 종. 근거: v5f_full GT shell 충돌 340/61,061 중 static 193 · track_look_at/hold 123 (tmp/r627). 기존 config 는 그대로.

- **`dataset/exec/run_board_sources.py`** (R670). `--poses_plan <json>` · `--limit` — render 단계가 board 후보 합성 대신 계획의 poses npz (TRUMANS world c2w 49 + trumans_frames) 로 `trumans_to_recon.py --poses_override` 렌더 (TRUMANS g20: 소스 카메라를 v5f preset 궤적으로, `--preset_scale 3.0`·`--track_gain` 없음). 출력 `tru_<rec8>_<chunk>_k<k>_p<s>_g20` · `out/trumans_recon_g20`, manifest 에 `g20` 블록 (preset·variant_id·status·tau_max·src_bank·frame_list·preset_scale 1). 안 주면 예전 동작 그대로.
- **`dataset/exec/run_director_batch.py` `--scale_mode raw`** (R654). 공개 E.T. 에 피사체 궤적을 단위 가정 없이 DA3 recon 단위 그대로 넣는다 (1 u × S, S = scene_graph `scale.S` = T_wg 배율). 기존 `height` (피사체 높이 1.7 m 가정) 는 기준 노드가 variant_id anchor 라 soapbox 에서 바퀴(wheel) 높이로 환산되는 문제가 있었다 — 기본값은 그대로 `height`.

- **`dataset/eval/text_quality.py`** (R637, 새). 캡션 텍스트 품질 (GPU 없음) — 문장 수·평균 길이·어휘·distinct-1/2/3·MTLD·Self-BLEU-4·중복률, 카메라 동작 어휘를 뺀 content 관점 따로 (장면·피사체 묘사 다양성). CineSync · DataDoP · E.T. · PulpMotion.

- **`dataset/eval/text_traj_consistency.py`** (R636, 새). 데이터셋 캡션의 카메라 동작 절이 자기 궤적과 맞는지 규칙 기반으로 — 방향 동사 → pipeline tag 일치·모순, track → 피사체 변위 추종, keeping centered → 피사체 투영 중앙, static. CineSync · DataDoP · E.T. · PulpMotion. `--stage tag` (E.T.·Pulp 전체 클립 태깅, GenDoP env) · `--stage check`.

- **`dataset/viz/viser_cloud.py`** `screenshot all` 버튼 (R634). pin 된 궤적마다 (없으면 전체 motion) 그 궤적만 활성 target 처럼 그라데이션으로 그리고 다른 카메라 (pin·소스·경로선) 를 끈 채 현재 client 시점으로 1 장씩 → `<shot_dir>/<video>_<ts>_each/<label>.png`. 끝나면 원래 활성 motion·표시 상태로 되돌린다.

- **`dataset/exec/run_worlddirector_batch.py`** `--recon` · `--prefix` (R632). recon_and_seg 루트와 eval 폴더 entry 접두사를 바꿔 Vista4D 씬 (soapbox 등) 에도 WorldDirector 추론. 기본값은 예전 (DynPose-100K · `dynpose_`) 그대로.

- **`dataset/eval/pred_collision_rate.py`** `--corpus_segs` · `--corpus` (R627). eval 폴더 없이 코퍼스 `target_poses.npz` 의 GT 카메라 충돌률을 직접 잰다 (train 포함). `--arm` 은 이제 선택 — 기존 eval 폴더 경로는 그대로.

- **`dataset/fit/caption/caption_cameras_datadop.py`** `--pose_scale_mode maxdisp` (R623). 궤적별로 첫 카메라로부터의 최대 변위를 1 로 정규화해 태깅 (코퍼스 간 장면/subject 스케일이 없을 때 공통 기준). 기본 `fixed` 그대로.

- **`dataset/fit/caption/caption_cameras_datadop.py`** `--first_frames N` (R618). 리샘플 전에 앞 N 프레임만 남겨 태깅 (DataDoP 120 pose 의 앞 49 = 우리 49 프레임 창). 기본 0 = 자르지 않음 (예전 동작).

- **`dataset/viz/viser_cloud.py`** (R609). `screenshot` 폴더에 `layered screenshot` 버튼 — 지금 시점에서 pin / cam_source / obb / points (static+dynamic) 레이어별 + pin+cam_source · obb+points 조합 + all, 투명 배경 PNG 7 장을 `<shot_dir>/<video>_<시각>_layers/` 에 한 번에. 레이어 사진은 그 묶음만 남기고 끝나면 원래 보임 상태로 복구.

- **`dataset/viz/viser_cloud.py`** (R606). `motion` 폴더에 `recolor pin` 드롭다운 · `pin color` 피커 · `apply color` — pin 된 궤적마다 색을 따로 지정 (그 pin 만 다시 그림). pin 추가·해제 때 목록 자동 갱신. 기존 pin 색 규칙 (target start 스냅샷 / --pin_palette) 은 그대로.

- **`dataset/viz/viser_cloud.py`** (R605). `--video_list` (파일 또는 콤마 목록): GUI `scene` 드롭다운 — 고르면 같은 인자에 `--video` 만 바꿔 같은 포트로 재기동 (브라우저 자동 재접속). 없으면 예전 그대로.

- **`latentcam/models/dense_depth_encoder.py` · `models/camera_diffusion_model_mmdit_v2.py` · `main/train_latent_cam_dm.py` · `conf/config.yaml`** (R600). `video_dense_pe` (mmdit 전용): dense depth·Plücker stem 특징 (27×27) 을 프레임마다 8×8 로 pool 해 Molmo2 패치 토큰에 더한다 (0 초기화 MLP, depth dropout mask 공유). DenseDepthEncoder `grid` 인자. 기본 false = 예전 그대로 (dense 는 video 앞에서 한 번 계산하도록 순서만 옮김, 값 동일).

- **`latentcam/scripts/eval/eval_chain.py`** (R599). `coll_knn` stage (pred_collision_rate `--method knn`) 추가 — `--stages ...,coll_knn` 으로 켤 때만 (기본 stages 는 그대로).

- **`latentcam/models/camera_diffusion_model_mmdit_v2.py` · `main/train_latent_cam_dm.py` · `scripts/eval_testset.py`** (R598). MMDiT 에 `track_xattn_dim`: `track_cond_mode=xattn` 이면 track·box (49 프레임) 를 cam_in concat 대신 별도 stream ⑤ (MLP + 시간 PE, null 토큰) 로 joint attention 에 넣는다. MMDiT 생성도 DiT 와 같은 `track_kw(cfg)` 를 거친다. 기본 (concat) = 예전 4 stream 그대로.

- **`dataset/fit/caption/caption_cameras_datadop.py`** (R596). `--pose_scale`: 태깅 전에 카메라 위치에 곱할 배율 — 코퍼스 간 게이지 (DA3 vs MonST3R) 가 달라 GenDoP 태거의 속도 임계가 한쪽에만 걸리는 것을 맞춘다. `_tag.json` 에 `pose_scale` 기록. 기본 1.0 = 옛 동작. `--pose_scale_mode meanray`: 엔트리마다 1/(첫 카메라→장면 점 평균 거리) 를 곱해 두 코퍼스를 같은 물리 기준으로 태깅 (DataDoP = frame0 depth meanray, latentcam = `da3/avg_scale_context_first_cam`). 기본 fixed = 옛 동작. `--meanray_json`: latentcam 장면 스케일을 `{scene: value}` JSON 으로 덮음 (DataDoP 와 같은 frame0 depth 정의로 맞출 때).

- **`dataset/viz/viser_cloud.py`**. GUI `screenshot` 폴더: 지금 시점을 배경 투명 RGBA PNG 로 저장하는 버튼 (`client.get_render(transport_format="png")`, 해상도 입력, 저장 폴더 `--shot_dir` 기본 `results/viser_shots`). 다른 동작은 그대로.

- **`dataset/exec/chain_bank_rounds.py`** (R595). `--out_root`: graph 마커·강등·뱅크 완료 판정을 볼 산출 루트 (config 의 output_root 와 맞춘다). 기본값 `out_dynpose` = 옛 동작. v6 확장 (out_dynpose_v5) 체인에 사용.

- **`dataset/fit/graph/build_scene_graph.py`** (R592). `--save_frame_extent`: 노드 track 에 프레임별 OBB extent (평활 전 fit 값, `track.extent`) 를 같이 저장. 대표 OBB 는 그대로 median (D63) — 기존 그래프와 center·yaw·extent 차이 0 확인. 기본 off.

- **`latentcam/main/dataset_dl3dv.py` · `main/train_latent_cam_dm.py` · `main/base.py` · `conf/config.yaml`** (R591). 학습 속도 옵션 (값 동일, 기본 off): `depth_vid_dense_gpu` (dense depth 채널 log1p·valid·dynamic 을 GPU 에서 조립 — dataset 은 원본 z + 동적 packbits 만, CPU·전송 약 1/3; CPU 판과 차이 0 확인), `depth_vid_dense_dir` (<dir>/<scene>.npz 를 먼저 — /dev/shm RAM 사본을 학습들이 공유), `loader_pin_memory` · `loader_prefetch` (DataLoader).

- **`dataset/eval/eval_subject_in_frame.py`** (R590). `--prompts_name` (기본 prompts.json) — v5f_all 처럼 eval 이 다른 프롬프트 파일 (prompts_v2.json) 을 쓴 경우 캡션 일치 검사를 그 파일과 한다. 기본은 예전과 같다.

- **`latentcam/models/dense_depth_encoder.py` (신규) · `camera_diffusion_model_latent.py` · `camera_diffusion_model_mmdit_v2.py` · `main/dataset_dl3dv.py` · `main/train_latent_cam_dm.py` · `scripts/eval_testset.py` · `conf/config.yaml` · `dataset/fit/bank/depth_vid_cache.py`** (R588). `depth_vid_dense`: Molmo2 SigLIP 첫 입력과 같은 좌표 (프레임 전체를 비율 무시 378² 로 늘림) 의 픽셀 depth [log z·valid·dynamic] + 픽셀 Plücker 6 (늘린 픽셀을 원본 좌표로 되돌려 원래 K·pose 로, frame-s / norm_scale) → patch conv 14 (27²) → latent 시간칸 13 평균 → 칸마다 Q 토큰 resampler → 카메라 토큰과 같은 시간 PE. DiT 는 기존 depth CA 자리, MMDiT 는 기하 stream (Conv3d·54-d srccam 대신). `depth_vid_dense_depth` / `_plucker` 로 각각 끔. 캐시 `depth_vid_cache.py --mode dense` → `dense_depth378.npz` (장면당 15 MB). 기본 off 는 예전과 동일.

- **`dataset/exec/run_worlddirector_batch.py`** (R583). WorldDirector (SCVideo attn_sup, WorldTraj ckpt `results/ckpts/225.pth`) 를 원래 세팅으로 v5f_all test 에 추론 — WT scene.ply → 첫 카메라 정규화 (점 거리 평균 · ‖p‖≤1.25 · ×1.8 · z-up) → Concerto large outdoor → 772 토큰, umT5 len512, DDIM 50, VAE vae_intr (0.96032625). 우리 쪽 맞춤은 첫 카메라 (WT 영상 프레임 offset, L1) 와 단위 (WT/DA3 깊이 비) 뿐. `--stage align` (vista4d env) · `--stage infer` (venv wdconcerto = latentcam + concerto + flash-attn 2.8.3). `--points ours_all|ours_static` + `--stage points`: WT scene.ply 대신 우리 recon depth 역투영 점 (전체 / dynamic 2px dilation 제외), 첫 카메라 = recon cam0, 깊이 비 1.

- **`latentcam/models/camera_diffusion_model_mmdit_v2.py` · `main/dataset_dl3dv.py` · `main/train_latent_cam_dm.py` · `scripts/eval_testset.py` · `conf/config.yaml`** (R582). 4D 점 구름 조건 — `scene_points4d_cond` (정적 FPS 앞 `pc_static_n` 점 토큰, 시간 PE 없음 + 동적 프레임당 `pc_dyn_n` 점 → `pc_dyn_queries` 개 attention pool + 시간 PE, 각각 `pc_dropout`) 와 `video_point_pe` (Molmo2 패치 토큰에 patch_points_8x8 3D Fourier PE, 마지막 층 0 초기화). backbone=mmdit 전용, 좌표 = frame-s 카메라 / norm_scale. `mmdit_kw(cfg)` 를 train·eval 이 같이 쓰고, depth_vid_cond=false 면 depth 모듈을 만들지 않는다. 기본 off 는 R580 과 동일.

- **`latentcam/scripts/data/cache_patch_points.py`** (R582). `--mode scene4d` — 조건용 4D 점 구름 `da3/scene_points4d.npz`. 정적 = dynamic·sky 뺀 픽셀 8x8 블록 최소 depth 를 49 프레임 합쳐 voxel 2 프레임 이상만 → FPS 4096, 동적 = dynamic_mask 블록 중앙값 프레임당 FPS 256 (시간축 유지). 기본 `patch8` 동작은 동일. `--dyn_erode k` (기본 0): 동적은 mask k px erosion, 정적은 k px dilation 바깥만 — mask 경계의 앞뒤 섞인 depth 꼬리 제거.

### Fixed
- **`dataset/eval/pred_collision_rate.py`** (R818) `--frames_col` 를 주면 summary.json 집계에서 문자열 열 `coll_frames` 를 평균하려다 죽던 것 (per_entry.csv 는 정상) — 집계에서 제외.

- **`dataset/eval/gendop_preds_to_eval_dir.py`** (R581). `--keep_static` 추가 — `--no_rescale` 일 때 이동 0 (pan·tilt·정지 문장에 회전만 낸) GenDoP 궤적을 스킵하지 않는다. 0 나눗셈은 rescale 에서만 생기므로, 빼면 GenDoP CineSync 만 test 가 6111→5336 으로 줄었다. 기본 (플래그 없음) 동작은 동일.

- **`latentcam/main/train_latent_cam_dm.py` · `scripts/eval_testset.py`** (R529). occ_grid / depth_vid 모델 kwargs 가 영상 feature (`video_latent_dim>0`) 분기 안에 있어 Molmo2 없는 arm 에서 빠지던 것 — 분기 밖으로. 영상 있는 arm 은 동작 동일.

- **`latentcam/main/cache_umt5_embeddings.py`** (R526). `merge_caches` 공용 함수 추가 — tmp 드라이버의 umt5 캐시 합치기가 offsets 를 한 칸 밀려 붙여 뒤 캐시 문장이 앞 문장 임베딩을 받던 버그를 고친 판.

- **`dataset/fit/bank/occ_grid_cache.py`** (R521). 세그먼트 ESDF (`occ_edt*`) 리샘플이 world 격자 밖을 `mode="nearest"` 로 가장자리 값 복사 → 관측 안 된 바깥에 축 방향 '장애물 근처' 줄무늬. `--edt_outside extend` 추가 (격자 안 가장 가까운 점의 거리 + 밖으로 나간 거리). 기본값은 기존 동작 (nearest) 유지.

- **`scripts/eval_testset.py`** (R482). `depth_vid_cond` 학습 run 의 모델 kwargs 를 안 넘겨 strict load 가 `dv_*` 키에서 죽던 것 — 학습 진입점과 같은 kwargs 추가.

- **`dataset/exec/native_captions.py`** (R476). 같은 씬 4×4 grid 를 여러 스레드가 동시에 쓰다 반쯤 쓴 PNG 를 VLM 에 넘기던 경합 — lock + 임시파일 `os.replace`.

- **`scene_graph.gt_trumans.board_folder`** (R446). recon 작업 폴더가 `<uuid>_lph_ng` 인 board 클립의 GT 중력을 못 찾아 graph 가 실패. uuid 폴더가 없을 때만 그 board key 의 manifest 가 든 폴더를 받는다 (예전 클립은 동작 같음).

- **TRUMANS `.blend` 경로 규칙** (R446). 폴더에 `_` 접미사가 붙은 recording (`<uuid>_lph_ng/<uuid>.blend`, 4a080499 · 4a87a708) 을 못 찾아 board 원본이 0 개였다. `trumans_to_recon.main` · `lbm/blender_raycast.blend_of` · `bank_to_blender_poses.chunk_paths` 가 같은 규칙으로 찾는다 (사본 `<uuid> - 副本` 은 계속 제외).

- **subject 점 조건이 readout 없는 arm 에서 모델에 안 들어가던 문제** (R382). `train_latent_cam_dm.py` · `eval_testset.py` 가 `subject_pts_*` kwargs 를 `peav_readout_layers>0` 블록 안에서만 넘겨, MTp · MTpf · R379 첫 기동분은 점 모듈 없이 학습됐다. 블록 밖으로 옮기고, `subject_pts_cond=true` 인데 모듈이 없으면 assert.
- **VAE worldtraj 캐시 translation 분모를 scene scale 로** (R175). `train_camera_vae.py --wt_norm avg_scale` (기본) — 창별 mean‖R_w2c p + t_w2c‖ (scene.ply 점, Dataset-v1 transforms avg_scale · worldtraj avg_scale/{k}.json 과 같은 정의, 3창 일치 확인). 새 stage `wt_scale` (병렬, → cache/wt_avg_scale.json), cameras.json 목록은 cache/wt_files.json 에 저장해 재사용. R125~R170 은 창 카메라 이동거리 s / m1 로 나눴다 (`--wt_norm cam_disp` 로 재현).
- **VAE worldtraj 캐시의 cameras.json 해석 c2w → w2c** (R169). `train_camera_vae.py --stage cache_wt` 가 `rotation`/`position` 을 c2w 로 읽어 worldtraj 창(학습 228,130 · test 2,846)이 전부 역궤적이었다. 레포 규약(`main/dynamicverse_shim.py`, CamVLA `data/worldtraj`)과 scene.ply 투영 (images_pc_rendered 대비 색 오차 c2w 50~63 / w2c 18~21) 모두 w2c. `--wt_pose w2c|c2w` 신설, 기본 w2c · c2w 는 R125~R168 캐시 재현용.

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).

- **`latentcam/models/camera_diffusion_model_mmdit_v2.py` · `backbone: mmdit`** (R580). camera latent · text · Molmo2 (프레임당 4 query pool + prefill 문장) · 기하 (depth 영상 + 소스 카메라) 4 stream generalized MMDiT (joint attention, stream 별 AdaLN·QKV·FF, 프레임 유래 토큰 공유 시간 PE, depth·srccam dropout = mask). train/eval 생성자에서 `backbone` 으로 고른다, 기본 `dit` = 예전과 같다.

- **`latentcam` `depth_vid_srccam`** (R578). 소스 카메라 토큰 (srccam_cond) 을 depth 영상 토큰과 같은 resampler 의 key/value 에 함께 넣는다 (공유 정규화 시간 PE + 종류 임베딩), geo CA 는 안 씀. 모델 `depth_vid_srccam_dim`. 기본 false = 예전과 같다.

- **`latentcam` `track_cond_mode: xattn`** (R577). subject track·box 조건을 cam 토큰에 concat (49→13 보간) 하는 대신 49 프레임 토큰 → MLP + cam 토큰 축에 맞춘 시간 PE → DiT 층마다 별도 cross-attention (0 초기화 gate). 모델 `track_xattn_dim` · `train_latent_cam_dm.track_kw` / `build_track_cond` · `eval_testset` 생성자. 기본 `concat` = 예전과 같다.

- **`dataset/viz/render_pred_depth_warp.py --no_gt`** (R572). GT(ref) 열을 빼고 렌더한다 (GT 가 비교 대상이 아닌 실험용, 예: face dolly-in 의 GT 는 몸 행). 기본은 예전처럼 GT 열 포함.

- **`dataset/configs/bank/r570_bmx_v5trim.json`** (R570). bmx-bumps 그래프를 v5 인자 (obb_trim_quantile 0.02 · prefer_person_label) 로 새 출력 폴더 `out_v5trim` 에 다시 굽고 anchor person 뱅크까지. 기존 `out/` 은 안 건드린다.

- **`dataset/fit/bank/export_target_track.py --fill {hold,interp}`** (R567). track 이 안 보인 프레임의 중심을 가까운 관측 유지 (기본, 예전 그대로) 또는 앞뒤 관측 사이 선형 보간으로 채운다. scene graph 의 `center_smooth` 가 이미 49 프레임이면 두 값이 같다.

- **`dataset/configs/bank/r569_bmx_person.json`** (R569). bmx-bumps 를 anchor dyn_1 (person) 으로 굽는 세대 (사용자 "bicycle 을 타고 있는 사람 기준"). r568 과 같고 anchor 파일만 다름.

- **`dataset/configs/bank/r568_car_dyn0.json`** (R568). car-roundabout 을 anchor dyn_0 (회색 Mini) 으로 굽는 세대 — d215/d224/d225 의 car anchor dyn_1 이 배경 차 (SAM3 ID 전환) 였다. d224_forced 에서 anchor 파일만 바꿈.

- **`latentcam/scripts/eval/eval_chain.py --drop_track`** (R554). eval 단계에 `eval_testset --drop-track` (track·box 조건 끄고 추론) 을 넘긴다. 기본 끔 = 예전 그대로.

- **`dataset/exec/run_gendop_eval.py` arm `gendop_rgbd_v5fall`** (R557). v5f_all v2 캡션으로 이어 학습한 GenDoP text_rgbd (ep0029) 를 `--arm` 으로만 고른다. arm 미지정 기본값 (`DEFAULT_ARMS`) 은 예전 두 arm 그대로.

- **`dataset/fit/bank/fit_hole_ladder.py` `--negatives_from`** (R563). 충돌 음성 데이터 모드 — 뱅크의 `collision/obb_limited` 행 (shot_missed 아래 숨은 것 포함) 마다 손잡이만 키워 처음 물리 게이트 (G1/G5/G6/G7) 에 걸리는 궤적을 경계 ×`--neg_levels` (1.0/1.25/1.5) 로 `<bank_dir>/negatives.npz` 에 저장. 렌더 0회, 뱅크 파일은 안 쓴다. 궤적 생성은 probe 에서 뗀 `knob_poses` 를 fit 과 공유 (기본 끔 · 회귀 1편 status/knob 동일).

- **`dataset/fit/ingest/trumans_rgb_fill.py`** (R558). `--geom_only` (R487 1 단계) TRUMANS 클립에 조건 영상 (RGB) 을 나중에 채운다 — manifest 의 저장된 카메라로 Cycles RGB 만 (`--anim`, 16 spp, 1 단계와 같은 설정) 다시 렌더해 recon video.mp4 를 바꾸고 RGB_PENDING 을 지운다. depth 와 프레임 정렬 확인 (1 클립 188 s). png 는 지운다 (`--keep_png`).

- **`latentcam/models/intent_planner.py`** (R551). `IntentPlanner.relation_first` — move_slots 와 함께, follow (track) 여부를 먼저 따로 묻고 (유사 예시의 follow 정답 포함) 슬롯 답의 follow 를 그 값으로 고정 (LAMP 의 관계 계열 먼저). 기본 False 면 기존 그대로.

- **`latentcam/models/intent_planner.py`** (R549). `IntentPlanner.move_slots` — two_stage 의 move 질문을 LAMP 식 축별 필수 슬롯 (follow·centered·forward·side·vertical·orbit·pan·tilt, 'no' 포함) 으로 받고 코드가 preset 을 정한다. `combo_to_slots` 로 retrieved 예시도 슬롯 형태. 74 조합 왕복 일치 확인. 기본 False 면 기존 조합 enum 그대로.

- **`latentcam/models/intent_planner.py`** (R540). `IntentPlanner.retrieved` — two_stage 의 move 질문에 호출마다 바뀌는 유사 요청 → 정답 조합 예시를 붙인다 (검색은 호출자). 기본 None 이면 기존 프롬프트 그대로.

- **`latentcam/scripts/eval/eval_chain.py`** (R535). 학습 끝난 run 하나를 eval_testset → clatr_score_dir → traj_time_metrics → pred_collision_rate (shell·esdf) 로 한 번에 평가·채점 — R489e·R492·R534 드라이버마다 복사하던 체인을 승격. 산출물 있으면 단계 건너뜀, 충돌 채점은 OMP/MKL 4 스레드 (R527 esdf 멈춤 방지). 표 합치기는 기존 `dataset/eval/arm_table.py`.

- **`dataset/exec/run_gendop_eval.py`** (R527). corpus `dynpose_v5f_all_v2` (v5f_all test 6,111, ref = R489 eval 폴더) — main 비교표 (D61) 용.

- **`dataset/exec/native_captions.py`** (R525). `--pose_source corpus` — eval 폴더 없이 코퍼스 `target_poses.npz` 에서 GT pose (train 포함). ref 경로와 같은 태그 확인.

- **`dataset/eval/gendop_release_infer.py` · `exec/run_gendop_eval.py`** (R508). `--batch_eos_fallback` — GenDoP 을 EOS 허용 그대로 배치 generate (pipeline/GenDoP `eval_batch.py` 방식), 배치 안 길이 불일치로 assert 가 나면 그 배치만 한 개씩 재생성. 재생성 배치 수를 config `batch_fallbacks` 에 남긴다. 기본 꺼짐 = 예전 (batch_size 1 로 강등).

- **`dataset/exec/native_captions.py`** (R508). `--model pipeline` — 우리 fork `pipeline/GenDoP` tagging 설정 (49 pose · fps 10 · diff 0.6 · 원 스케일 · 창 15/최소 구간 12) 으로 Movement 문장을 만들어 `Concise Interaction` 에 넣는다. `--gendop_root` 인자 통과.

- **`dataset/exec/run_director_batch.py`** (R507). `--char_static` — E.T. char 궤적을 첫 프레임 위치에 고정 (정지 궤적 ablation). 기본 꺼짐.

- **`latentcam/models/intent_planner.py`** (R497·R498). `IntentPlanner.prim_defs` (기본 False = 예전) — v2 joint_struct 프롬프트의 조합 설명 괄호를 가장 작은 단위 정의 문단 (`PRIM_DEFS_V2`: dolly·truck·pedestal·orbit·pan·tilt·track·keep centered·hold; track 은 "따라가라는 요청일 때만, 움직이는 subject 만으로는 아님" — R499; hold = "위 이동 단위 없음" — R500) 으로 바꾼다. `extra_context` (프롬프트 끝 추가 정보) · joint_struct `video=None` (텍스트만). v2 재계획 피드백 문구 (`FAIL_FIX_V2`) 에서 push in / crane / arc 를 v2 용어로. `IntentPlanner.lean` (R501, 기본 False): joint_struct 에서 end_shot 출력 제거 · target.text 길이 제약 제거 · 영상 없으면 system 문구에서 video 제거. `IntentPlanner.examples` (R501, 기본 False): 손으로 쓴 few-shot 8 개 (`JS_EXAMPLES_V2`) — 시험 결과 손해라 기본 꺼짐. (R503·R504, 전부 기본 꺼짐) `end_shot_explicit` — intent 가 끝 shot 크기를 명시했을 때만 end_shot · `examples="v2b"` — 실제 train L1s 문장 few-shot 11 개 (`JS_EXAMPLES_V2B`, 출력과 같은 JSON) · `target_loose` — target.text 완전 일치 대신 내용어 70% (`target_overlap`) · `prompt_style="clear"` — 단계식 프롬프트 (`JOINT_STRUCT_CLEAR`), reasoning 키를 move 앞에 두어 선택 전에 생각을 쓰게 함. joint_struct 마무리를 `_finish_js` 로 분리. (R506) clear ablation 옵션 `clear_steps` (Step 1-3 문단 유무) · `reason_pos` (reasoning 키 first/last/none). (R517) `two_stage` — clear 에서 ① subject 문구를 텍스트만으로 따로 (`TARGET_ONLY_PROMPT`) ② 카메라 패턴만 (영상·추가 맥락 포함, target 출력 없음) 두 번 묻는다. 기본 꺼짐. (R523) `target_full` — 2 단계의 subject 질문을 동작 묘사 포함 문구 전체 (카메라 모션 제외) 로 (`TARGET_ONLY_FULL_PROMPT`). 기본 꺼짐. (R509) `judge_l1` — L1 이 GT canonical 과 같은 단위만 담는지 검수 (same/different + 유형). `synthesize_l1_verbatim(feedback=, defs=)` — 검수 실패 사유를 넣어 재생성, defs 면 v2 단위 정의 + 기술 용어 (dolly·truck·pedestal·crane, GT 에 없는 pan·tilt·orbit) 금지. 기본값이면 예전 프롬프트 그대로.

- **`intent_planner.synthesize_l1_verbatim`** (R496). L1 intent 만 다시 합성하되 subject 지칭구 (캡션 target_text) 를 원문 그대로 포함하게 강제 (검증·재질의). v5f50k noroll 47,949 전량 성공 → `prompts_intent_L1s.json`.
- **`IntentPlanner.target_from_intent`** (R496). joint_struct 에서 target.text 를 intent 안의 문구 그대로만 허용 (planner 는 카메라 패턴만, subject 는 파싱). 기본 False = 예전.
- **`dataset_dl3dv._mix_caption` · `prompts_file_mix` / `prompts_mix_prob`** (R495 B). 학습 샘플마다 확률로 캡션을 다른 prompts 파일 (같은 세그먼트 키) 문장으로 교체. 기본 null / 0 = 예전.

- **`IntentPlanner(mode="joint_struct")`** (R493). 영상 + intent 한 번에 보되 움직임은 split 과 같은 74 조합 enum (구조화 출력) 에서만 고르고 subject 도 같이 낸다. 사용자 10-22 "영상도 planner 입력으로 · joint struct 기준으로".

- **`IntentPlanner(mode="split")`** (R491). 움직임은 intent 텍스트만 보고 74 조합 enum 중 하나를 고르고 (vLLM 구조화 출력), 영상은 subject 지칭에만 쓴다. 기본 `joint` = 예전. roundtrip (300 seg) preset 일치 L0 0.49→0.81 · L1 0.28→0.48 · snap 0.
- **`lbm/vlm.VLMClient.chat/chat_json(json_schema=...)`** (R491). vLLM `response_format` json_schema 전달. 안 주면 payload 예전 그대로.

- **`trumans_to_recon.py --geom_only` · `run_board_sources.py --geom_only`** (R487 2단계 렌더 1단계). depth/index 만 렌더 (RGB 생략, video.mp4 회색 자리표시자 + `RGB_PENDING`), 변환 뒤 render 폴더의 depth/index npy 삭제 (cameras.json 은 남김). smoke 1 클립: 렌더 77 s, recon 6.4 MB.
- **`scene_graph/gt_trumans.board_folder`** (R487). 세대 접미사 클립 (`tru_<rec8>_cNN_fNNNNN_kNNN_pN_<tag>`) 을 `<recon_root>_<tag>/` 작업 폴더로 해석. 접미사 없으면 예전 그대로.

- **R487 TRUMANS subject 화면 지표 = 사람 GT mesh 실루엣.** `fit/ingest/blender_raycast_server.py` 에 `screen` 요청 (load_clip `verts=True` 로 프레임별 사람 mesh 정점 표본 캐시 → 저해상도 격자 투영 + 3×3 closing 으로 면적·중심, 실루엣 정점 일부에 정적 BVH 광선으로 가림), `lbm/blender_raycast.RaycastClient.screen`, `fit_hole_ladder --subject_screen {render,mesh}` (기본 render = 예전; mesh 는 `--ray_gate server` 필요, 이분법·검증 두 곳에서 area/onscreen/in_frame/visible 열을 덮어씀. coverage 는 점군 그대로).
- **`exec/run_board_sources.py --gen_tag --track_gain`** (R487). 새 세대 소스 클립을 이름 접미사·작업 폴더를 갈라 렌더하고 소스 카메라 사람 추종률을 넘긴다. 안 주면 예전 이름·0.6.
- **`configs/bank/r487_trumans_v5f.json`** (R487). r442c + ray gate (clear_frac 0.6, subject_dist 0.8 유지) + `--subject_screen mesh` + min_subject_in_frame 범위 v5f 정규식 + route pool 24.
- **`exec/run_corpus_export.py --desc_override`** (R486). build_bank_captions 로 지칭구 덮어쓰기 전달 (E2 얼굴 "the face of the …").

- **`dataset/eval/arm_table.py`** (R476). 여러 arm 의 traj_time_metrics per_entry · CLaTr v2 json · 충돌 per_entry 를 look-at/free 로 나눠 한 표로 (ADE · rot · |fr_off−gt| · fr_err · in_box · shell/esdf coll). R484·R476 에서 두 번 손으로 짠 집계를 승격.

- **`dataset/exec/native_captions.py`** (R476). 외부 baseline 의 원 캡션 파이프라인을 우리 test GT 카메라에 그대로 태운다 (LLM 만 로컬 Qwen3-VL). `--model gendop`: DataDoP 120 pose·fps 30 분절 → Movement → 4×4 grid(Filtering.py 규칙) + Movement → Concise, 위치는 0.323/S 게이지. `--model et`: E.T. 좌표(키 1.7 m)·25 fps 리샘플 → 카메라/char 분절 → cam+char 프롬프트 (T 0.6). 산출은 eval 폴더 모양 `test/<prefix>_<scene>_<idx>_caption.json`.

- **`dataset/exec/run_director3d_batch.py`** (R476). Director3D 공개 ckpt 의 Traj-DiT 단계만 배치로 돌려 (DDIM 100 step, 원본 샘플러 그대로) 29 카메라 → Director3D 자신의 SLERP/LERP 로 49 → GenDoP 어댑터 규약 npz (`director3d__<scene>__<idx>.npz`, OpenGL c2w). 렌더러 import (`diff_gaussian_rasterization`·`kiui`) 는 빈 모듈로 막고, SD2.1 은 tokenizer·text_encoder 만 올린다.

- **depth 영상 조건 `depth_vid_cond`** (R482). 소스 영상 DA3 depth 를 voxel 화 없이 (동적 물체 포함) (2,T,h,w) [log1p(depth/norm_scale)·valid] 로 → 시공간 3D conv (t·y·x stride 2³) → (t,y,x) Fourier PE → Perceiver resampler (기본 64) → DiT 층마다 CA (0 초기화 gate, occ_grid 와 같은 주입). 캐시 `fit/bank/depth_vid_cache.py` (씬마다 `depth_vid36x64.npz`, 파일 추가만). 기본 false = 예전과 같은 모델·state_dict.

- **`run_corpus_export.py --no_framing_on_free`** (R469). build_bank_captions 에 그대로 넘긴다 — free preset 에 ", keeping X in view" 를 안 붙인다 (캡션 v2 규칙: look-at 만 공통 절). 안 주면 예전 그대로. `plan_from_bank_row` 는 v2 어휘에서 free_pedestal_* 을 pedestal_* 로 읽는다.

- **intent planner `terms="v2"`** (R468). `PresetVocab(terms=)` · `IntentPlanner(terms=)` · `moves_of(terms=)` — v2 는 캡션 v2 문구 (caption_presets_v2.json) 와 primitive 12 개 (crane = pedestal + look-at · push/pull arc = dolly + orbit), roll · v5f 0 행 preset · free_pedestal 을 어휘에서 뺌 (74 preset), 어휘 설명에 "(keep target centered)" 를 붙여 같은 primitive 의 free/look-at 을 가른다. `selftest_roundtrip(terms)` v2 74/74 일치. 기본 v1 = 예전과 같음.

- **캡션 v2 문구 `configs/caption_presets_v2.json` · `run_corpus_export.py --presets`** (R468·R469). 동사 = preset 용어 (dolly·truck·pedestal·orbit·pan·tilt·track; crane = pedestal + look-at, push/pull = dolly, arc = orbit + dolly), look-at preset 만 ", keeping X centered", free 는 subject 위치를 약속하지 않음 ("past X"). 생성 스크립트 tmp/r468/phrases.py. `--presets` 를 안 주면 예전 문구 그대로.

- **CLaTr 다중 텍스트 학습** (R466). `prepare_clatr_vista.py --prompts_file` (기본 prompts.json) · `--intents_file`/`--intent_levels` → `<name>__<lv>_caption.{json,npy}` 변형 문장 추가 (canonical 파일명 그대로). CLaTr `CaptionDataset` 의 `text_variants` (기본 없음 = 예전) — 학습 split 행마다 canonical·L1·L2·L3 중 하나를 고르고, 궤적 짝 검사는 원래 이름으로. hydra `+dataset.caption.text_variants=[caption,L1,L2,L3]`. 행 복제 대신 이 방식을 쓴 이유: train loader 가 shuffle 없이 정렬돼 같은 궤적이 한 배치에 붙으면 contrastive false negative.

- **`IntentPlanner(snap_on_fail=)` · `canonicalize(snap=)` · `PresetVocab.resolve(snap=)`** (R465). 재질의를 다 써도 어휘 밖 조합이면 마지막 응답을 가장 가까운 preset 으로 붙인다 ("track + a + b" 한 문자열 분해 · 어휘 밖 primitive 버림 · crane≈pedestal · orbit≈arc · zoom≈dolly 를 반쯤 맞은 것으로 순위). R461 에서 학습 캡션을 넣어도 38% 가 None 이던 문제. 기본 False = 예전처럼 None.

- **`fit_hole_ladder.py --shot_class_max`** (R464). 목표 shot 사다리의 가장 타이트한 칸 번호 상한 (`SHOT_CLASS_NAMES` 순서, 기본 -1 = 제한 없음 → 예전과 같음). 얼굴 뱅크 v5f 에서 3 (close_up) — R445 에서 extreme_close_up 목표는 90% shot_missed.

- **`intent_planner.synthesize_intents_levels(video=, video_fps=)`** (R462). L1/L2/L3 intent 합성에 영상 입력 추가 — subject mask (빨간 overlay) 를 덧씌운 원본 구간 영상을 VLM 에 2 fps 로 넣고, 프롬프트에 "강조된 subject 기준, 보이는 행동·물체·배경에 근거" 를 붙인다. `video=None` 이면 기존 텍스트 전용 합성과 같다.
- **`intent_planner.synthesize_intents_levels(context=)` · `context_block`** (R462). 캡션 단계에서 뽑아 둔 장면 맥락 (subject 서술·속성·행동, 다른 물체, camera pattern, framing) 을 프롬프트에 "What is known about the shot" 줄로 넣는다. `context=None` 이면 이전과 같다.

- **`intent_planner.synthesize_intents_levels`** · `jargon_hits` (SG3 · R459). canonical plan + 학습 캡션 → 수준별 intent {L1 움직임 직접 (용어 제한 없음), L2 강조·시선, L3 패턴·느낌}. L2·L3 는 촬영 전문 용어 금지 (나오면 최대 3 번 재생성, `jargon_ok=True` 면 허용 — 비교 변형). subject 지칭구에 든 단어는 금지어에서 뺀다. 기존 `synthesize_intents` 는 그대로.

- **`build_bank_captions.py --measured_end_shot`** · `run_corpus_export.py --measured_end_shot` (R457). look-at dolly/push/pull 계열 중 shot_target_class 가 없는 행에, 측정한 끝 shot (subject 면적 경계 0.02/0.08/0.25/0.5) 을 ", ending on a close-up" 처럼 붙인다. shot 변화 방향이 preset 과 맞을 때만 (in = 면적 ×1.1 이상, out = 1/1.1 이하). 기본 꺼짐 = 예전 문장 그대로.

- **`run_bank.py` config `post_cleanup`** (R451). 뱅크가 끝난 편 (OK · SKIP) 의 지정 파일을 지운다 (FAIL 은 재시도용으로 남김). `r442c_trumans_full.json` 에 `["cloud.npz", ".cloud_s115"]` — TRUMANS cloud 는 편당 ~760 MB 라 10-20 /data1 이 가득 찼다. 마커도 같이 지워야 재실행 때 cloud 가 다시 돈다. 키가 없으면 예전과 같음.

- **`fit/caption/trumans_action_gt.py`** (R448). TRUMANS board 클립 창마다 action 필드 (`out_trumans/<video>/action_gt.json`): TRUMANS 라벨 동사 + GT 로 움직인 물체 (Object_pose) + GT 손 (손목 근접), 라벨 밖 물체 움직임, 골반 궤적의 walk/sit/stand. `caption_action` 한 문장.
- **`trumans_to_recon.py --allow_unlabeled`** · **`run_board_sources.py --allow_unlabeled --recordings`** (R446). board 모드에서 blend 프레임 수와 맞는 sequence 나 Actions 파일이 없으면 라벨 없는 action 1 개로 진행 (기본 꺼짐 = 예전처럼 중단). `--recordings` 는 render 를 그 recording 만.

- **TRUMANS 전량 bank config** `configs/bank/r442c_trumans_full.json` (r442b + d271 앞단 graph/cloud/mesh, R442).

- **`molmo2_track_lift.py --pairs_file`** (R445). 줄마다 `<video>__<anchor>` — 그 (영상, anchor) 쌍만 point·comb·lift 한다 (같은 영상의 다른 anchor 는 건너뜀). 기본 빈 값 = 예전과 같음.

- **`--variant_whitelist`** (`fit/convert/vista4d_bank_to_dl3dv.py` · `exec/run_corpus_export.py`, R443). json `{video: [variant_id…]}` 에 적힌 변이만 내보낸다 (filter_variants ⑤, 히스토그램 키 `not_whitelisted`). 품질·preset 계열 균형으로 바깥에서 고른 v5f 50k 코퍼스용. 기본 None 이면 예전과 비트 동일.
- **TRUMANS pilot bank config** `configs/bank/r442_trumans_v5f_pilot.json` (v5f 방법론 이식: cloud npz · collision both · anchor 사람만 · blend_gt_z_up · route --anchor_seg_root TRUMANS) · `r442b_trumans_meshmargin.json` (collision mesh · mesh_margin_frac 0.02 · framing 하한 전 preset) (R442).

- **`dpo_hinge_keep`** (train_latent_cam_dm, 기본 false). true 면 collision hinge 를 `dpo_sft_w` 배에서 빼서 그대로 더한다 — sft 0 인 hard DPO 에서도 hinge 가 걸린다 (A3 · R440). false 면 예전과 비트 동일.

- **`pred_collision_rate.knn_scene(keep=)`** (R439). esdf_scene 과 같은 규약으로 프레임별 판정 (`coll`/`free`/`unk`) 을 `keep["cls"][(arm, entry)]` 에 남긴다. 기본 None 이라 기존 CLI 출력은 그대로.
- dataset `fit/bank/molmo2_track_lift.py --desc_template · --label_override` (R434): 부위 지정 — Molmo2 질문 대상구 템플릿 (예 "the face of the {q}") · comb 의 SAM3 명사 (예 face). 기본값이면 예전 질문·명사 그대로, override 실행은 코퍼스 sam3_text_label 을 채우지 않는다.
- latentcam Diffusion-DPO (R430, `dpo_beta` 기본 0): `dpo_pairs_file` (npz names · w2c (P,2,T,4,4) [선호, 비선호] world OpenCV) 의 쌍을 GT frame-s 기준 cam_param 으로 (dataset), 같은 (τ, ε) 에서 θ·ref 속도 오차로 −log σ(−β[(e_θw − e_rw) − (e_θl − e_rl)]) (flow matching). ref = load_ckpt_path 가중치 고정 사본, GT 손실은 `dpo_sft_w` 배. wandb train/dpo_loss·dpo_acc·dpo_margin. 쌍이 없는 세그먼트는 키 없음.
- latentcam `collision_loss_w` (R429, 기본 0): ESDF hinge 보조 손실 (objective=fm) — x0 = x_t − τ·v → frozen VAE decode → 카메라 중심의 정적 거리장 (`occ_edt_file`, frame-s / norm_scale) 에 relu(margin − d)²/margin², τ < `collision_loss_max_tau` 만. wandb train/col_loss·col_frac. dataset `_occ_edt` (분모 다르면 좌표·거리 재조정). 단위 시험: GT 충돌 세그먼트 loss 0.905 · 충돌 없음 0.
- latentcam `train_only_prefixes` (R429, 기본 null): 이 접두사 파라미터만 학습 (예 ['occ_'] = 점유 격자 adapter 만, load_ckpt_path warm-start 와 같이). optimizer 는 requires_grad 파라미터만.
- dataset `occ_grid_cache.py --edt_name` (R429): 세그먼트별 정적 거리장 64³ (uint8, [0,0.5] / norm_scale) 를 같은 패스로 굽는다.
- latentcam `occ_grid_cond` (R425, 기본 false): 3D 점유 격자 조건 — `<scene>/da3/occ_grid32.npz` (세그먼트별 (3,32,32,32) uint8 [occupied·free·unknown 비율], target frame-s 카메라 좌표 / norm_scale 의 [-2,2]³, track3d 와 같은 게이지) 를 3D conv 로 8³=512 토큰 + 칸 중심 Fourier PE → (선택) `occ_grid_resampler K` Perceiver resampler (학습 query K 개, 2 층) 로 고정 K 토큰 → DiT 층마다 cross-attention (0 초기화 gate). `occ_grid_dropout` (기본 0.1) 표본 단위 '전부 unknown'. dataset 은 학습 분모가 굽는 시점 avg_scale 과 다르면 좌표 비율로 재샘플. 켰는데 모듈이 없으면 기동 assert. 실측: 512 토큰 중 known 정보가 있는 토큰 중앙 30 · 95% 71 → K=64.
- dataset `fit/bank/occ_grid_cache.py` (R425): 씬마다 `eval/pred_collision_rate.esdf_scene` (R374 평가 정의) 한 번으로 ① GT 세그먼트 ESDF 판정 (`judge/<video>.json`) ② 위 점유 격자를 굽는다 (코퍼스에 파일 추가만). `--stage summary` 는 ESDF 충돌 프레임 ≥ `--drop_min_frames` (기본 3) 세그먼트를 뺀 정제 seg list.
- latentcam `models/intent_planner.py` R417: ① preset 집합 교체 `--preset_set v1|v3|v5f|all|<json>` — `--build_preset_set` 이 코퍼스 prompts.json (또는 뱅크 bank.csv solved) 을 세서 `main/conf/preset_sets/<이름>.json` (v1 21 · v3 78 · v5f 74 (뱅크 진행 중 잠정)), end shot 절은 그 코퍼스 캡션에 있던 preset 만 ② Trajectory Generator 피드백 루프 (`feasibility` callable + `max_replans`, 기본 0 = 꺼짐) — fit status/binding 을 VLM 이 읽는 실패 사유·제안 문장으로 (`explain_failure`), 실패 preset 은 재계획에서 제외 ③ 사용자 pointing 자리 `target_point` (subject_query mode point, 기본 vote) ④ `framing_on_free` (기본 False: look-at 없는 preset 은 framing 절 뺌) ⑤ 영상 통째 입력 (`video_mode video`, fps 2.0 기본, `frames` 는 예전 8 장) ⑥ `synthesize_intents` (plan → intent 합성) · `roundtrip_score`.
- dataset `lbm/vlm.py` `chat_json(video=, video_fps=, video_mm=)` (R417): `chat` 의 영상 입력을 재질의 경로에도 넘긴다. 안 주면 payload 동일.
- latentcam `models/intent_planner.py` (R416): Intent Planner — (video, high-level intent) → `CanonicalCameraPlan` (primitive moves · track · aim · target noun/지칭구 · end shot · magnitude/speed) → 카메라 모델 조건 (`camera_text` = 뱅크 캡션 빌더 `caption_of`+`nl_prompt` 그대로, `molmo2_text` = `Track {target_text}.`, `subject_query` = SAM3 noun + Molmo2 vote 질의). VLM (Qwen3-VL, `lbm.vlm.VLMClient`) 은 preset 이름이 아니라 primitive 조합을 고르고, 이름은 `PresetVocab.resolve` 가 결정론적으로 푼다 (dolly + orbit → push_in/pull_out_arc). 위반은 `chat_json` 재질의. `--selftest`: 81 preset 왕복 문장 불일치 0. 카메라 모델 배선은 아직 없음.
- latentcam `subject_pts_feat` (R369, 기본 false): subject 점마다 소스 2D 위치 (world 점 → `pose.npz` 투영, 0~1) 를 subject_pts 에 더해 (T,N,6), 모델이 그 위치에서 Molmo2 video 토큰 (프레임당 8x8, 칸 중심 (r+1)/9) 을 bilinear 샘플 → LayerNorm → 128 로 점 xyz 특징에 더한다 (video_latent_dim>0 필요). 투영 uv 와 CoTracker 원 좌표 차 중앙 0.0008~0.0054 (정규화).
- dataset `fit/bank/cloud_mesh_grid.py` (R405): in-the-wild 영상 (DynPose · Vista) 의 4D 점구름으로 TRUMANS `mesh_grid.npz` 와 같은 형식 (정적 EDT · 소스 카메라 도달 free 성분 · 프레임별 동적 EDT, recon world) 을 굽는다 — fit `--collision_source both --mesh_margin_frac 0.02` 로 ESDF 충돌 게이트를 코드 변경 없이 켠다. 정적 점은 동적 mask 경계 (dilate 7px) · depth 불연속 점 제외.
- latentcam `scripts/eval_testset.py --drop-box` (R392): subject_box_cond 모델에서 3D OBB 9 채널 (track 조건 맨 뒤) 만 0 으로 추론 (track3d 는 그대로).
- dataset `fit/bank/molmo2_track_lift.py --stage sam3box` (R391): mask (기본 vote, `--sam3_out`) + depth → 프레임별 중력 정렬 OBB (`scene_graph.obb.fit_obb`) → `subject_box.npz` 와 같은 형식의 반축 벡터 (`--box_name`, 기본 `subject_box_vote.npz`). yaw 는 2·yaw unwrap + 5 프레임 median, 크기는 프레임 median. v1 test 1,017 편 생성 (error 0).
- dataset `fit/bank/molmo2_track_lift.py` (R386): `--videos_file` (이 목록의 영상만, 전 stage) · comb `--save_cands` (noun 후보 masklet 전부를 `<comb_out>_cands/` 에 저장 — 규칙을 바꿔도 SAM3 재실행 없이 다시 고르기용).
- `viz/subject_find_overlay.py --select sam3_limits` (R381): SAM3 text 방식 한계 사례 (noun 후보 여러 개인데 최고 점수가 다른 물체 · 설명 문장 검출 없음 · 설명 문장이 다른 물체, Molmo2 점은 맞힌 쌍) 를 범주별 영상으로. tile 높이를 짝수로 (1 행 영상 인코딩 실패 수정).
- latentcam (R382) subject 점 대안: `subject_pts_stats` (프레임별 점 요약 13 ch 평균·표준편차·최소·최대 xyz·유효 비율을 cam 토큰에 바로 concat), `subject_pts_fourier K` (점 xyz Fourier 특징), `subject_pts_mode: traj` (점마다 49 프레임 궤적을 토큰 1 개로 → cross-attention). `eval_testset.py --subject-pts-probe drop|shuffle` (점 조건 민감도).
- (R380) `eval/subject_find_compare.py --stage cands` — 앞 `--cands_n` 쌍의 SAM3 noun · 설명 문장 **후보 masklet 전부** 저장 (선정 규칙 없이). `viz/subject_find_overlay.py` 에 `cands_label` · `cands_desc` 열 (후보마다 색·번호·평균 점수·등장 프레임 수), `--show_iou 0` (정답률 표시 끔), `--first N` (pairs.json 앞 N 쌍 그대로).
- latentcam `subject_pts_mode` (R379, 기본 `pool` = 기존): `xattn` 이면 subject 점을 프레임 pooling 해 cam 토큰에 concat 하지 않고, 점마다 토큰 (latent 13 프레임 × N 점 + 프레임 PE, 무효 점 key padding, 항상 유효한 null 토큰) 으로 DiT 층마다 cross-attention (0 초기화 gate) 해서 읽는다. `subject_pts_train_select` (기본 `random` = 기존): `fixed` 면 학습도 평가와 같은 (씬, 세그먼트) 고정 seed 점.
- `dataset/eval/subject_find_compare.py` (R376): text → subject 찾기 방법 비교 (SAM3 noun · SAM3 설명 문장 · Molmo2 점→SAM3 · noun 후보 + Molmo2 점 규칙 earliest/vote/conf/wsum) 를 `--rank` (route `anchor_ids` 순위, 0 = 옛 무작위) · `--n` · `--splits` · `--desc_n` 로 쌍을 골라 gen/sam3/eval stage 로 돈다. R345·R355·R371·R373 일회성 실험을 승격.
- `dataset/viz/subject_find_overlay.py` (R375): text → subject 찾기 방법별 mask overlay 비교 영상 (GT | SAM3 noun | SAM3 설명 문장 | Molmo2 점→SAM3 | noun+점 규칙 earliest·vote·conf·wsum). 실험 폴더 `sam3/<method>/` · `gen/` · eval json 을 받아 `--select rules_differ|desc_fail|method_differ|all_ok|random` 으로 쌍을 고르고 `--methods` 로 열, `--tag` 로 출력 이름을 정한다. R356·R360 일회성 viz 를 일반화.
- **충돌률 `--method knn`** (R374) — esdf 와 같은 3 상태 판정을 격자 없이: 정적 점 KD-tree 최근접 < r, 질의 카메라를 소스 프레임에 투영해 free 판정. `--knn_down 1` (기본) 은 점을 vox_frac·S 격자 대표점으로 줄여 KD-tree (원본 ~6M 점 build 가 병목). `esdf_scene(keep=)` 시각화 hook, `dataset/viz/viz_collision_esdf.py` (씬별 소스 프레임 · 위/옆 단면 occupied/free/unknown · arm 별 프레임 판정 띠).
- **예측 궤적 충돌률 ESDF voxel 판정** (R374). `dataset/eval/pred_collision_rate.py --method esdf` — 소스 depth 4D 점구름을 voxel (기본 0.02·S, 축 최대 256) 로 올려 정적 점 voxel = occupied · ESDF (scipy EDT) < 카메라 반경 0.02·S 면 정적 충돌, 동적 점은 시간 맞춘 한 프레임 KD-tree, 소스 카메라 ray 가 지난 공간 (voxel 중심 투영 `z < depth − voxel`, GPU) + 소스 카메라 경로 (`--src_free`) = free, 나머지 = unknown. 출력에 `unk_frac` · `unk_any` · `free_frac` · `coll_or_unk_any` 추가. 기본 `--method shell` 은 기존 depth shell 그대로 (val 용).
- dataset `fit/bank/molmo2_track_lift.py --stage comb` (R366): text + point 결합 — 라벨 명사 text 로 SAM3 후보 masklet 전부 → Molmo2 점 (`--point_mode`, 기본 pointK8f) 이 든 masklet 선택, 없으면 점 단독 결과로 대체 (`how` 기록) → `<corpus>/molmo2_comb/`. 같은 전파로 `sam3_text_label/` 도 비어 있으면 채움. 3D 는 `sam3lift --sam3_out …/molmo2_comb --sam3_name target_track_comb.npz`.
- subject 3D 점 집합 조건 (R361, 기본 off): dataset `fit/bank/export_subject_points.py` → `<scene>/da3/subject_points.npz` (anchor 별 (T,600,3) world + valid; dyn = R246 CoTracker3 2D track 을 visible·GT mask 안·depth 유효 점만 depth lift, stat = GT mask 픽셀 샘플). latentcam `subject_pts_cond` (+ `subject_pts_n` 64 · `subject_pts_dim` 64 · `subject_pts_file`): (T,N,4) frame-s 카메라 / norm_scale, train 무작위 · eval 보인 프레임 많은 순 N 점, 모자라면 0+valid 0 → 모델 set encoder (점별 MLP → valid 점 max·mean pool) 프레임 특징을 cam latent 에 concat.
- dataset `fit/bank/molmo2_track_lift.py --stage sam3text` (R358): SAM3 text 단독 비교군 — 라벨 명사 (scene graph label) · 설명 문장 (instance_desc) 을 0 프레임 text prompt 로 전파, obj 여럿이면 평균 점수 × 등장 프레임 최고 → `<corpus>/sam3_text_{label,desc}/`. 영상당 세션 1개.
- 3D bounding box 조건 (R357, 기본 off): dataset `fit/bank/export_target_track.py --box [--only_box]` → `<scene>/da3/subject_box.npz` (scene graph 중력 정렬 OBB 반축 벡터 world (V,T,3,3) = R_g(track.yaw_t)·diag(extent/2) 에 T_wg 회전·스케일). latentcam `subject_box_cond` (+ `subject_box_file`): frame-s 카메라 좌표 / norm_scale 의 반축 9 채널을 track concat 조건 뒤에 (cond_dim +9, 중심은 target_track).
- dataset E.T. subject 궤적 출처 옵션 (R352, 기본 = 예전): `exec/run_director_batch.py --track_file <npz>` (released E.T. 의 char 를 scene_graph center_smooth 대신 `<scene>/da3/<npz>` world 궤적 → T_wg 역변환으로 G frame; 높이 게이지는 node OBB) · `exec/prepare_et_d200.py --corpus --track_file --split_list --clip_seq_dir` (다른 코퍼스·track 파일·seg 목록·캡션 CLIP seq 폴더로 convert/infer/evaldir; convert 의 char·p0 와 evaldir 의 p0 가 같은 track 파일).
- dataset `fit/bank/molmo2_track_lift.py` stage `point` · `sam3` · `sam3lift` (R346): Molmo2 "Point to the {desc}." (`--point_mode` point1 · pointK · pointK8, `*f` = 점 1개 프레임 중 가장 이른 점) → SAM3 point prompt 양방향 전파 (영상당 세션 1개, anchor 마다 reset; point 단독은 빈 cached_frame_outputs 로 우회) → mask depth 점 축별 10~90% 중점 = subject 3D 중심 → `<scene>/da3/target_track_m2sam3.npz` (target_track.npz 와 같은 형식). R345b 100 쌍: pointK8f GT mask IoU 0.700, 3D 오차 평균 0.252 (점 lift 0.338).
- dataset `fit/bank/molmo2_track_lift.py --stage check` (R343): Molmo2 원 2D 점 (main id) 이 anchor 의 SAM3 mask (scene graph track_id + merged_from) 안에 있는 프레임 비율 (정확 · 반경 `--near_frac`), lift depth 와 mask 안 depth 중앙값의 상대차 → `--check_out` CSV + dyn/stat 요약. CPU 만, gen·lift 동작 변화 없음.
- latentcam `scripts/viz/track_overlay_molmo2_vs_gt.py` (R342): Molmo2 lift 궤적 (target_track_molmo2.npz) 과 GT subject 궤적 (target_track.npz) 을 소스 카메라 (pose.npz) 로 프레임별 정사영해 소스 영상에 겹친 그리드 mp4 (Molmo2 원 2D 점 · 화면 거리 px · 3D 상대 오차 표기). `--items video:seg,...` 또는 `--sample_bins` 로 test 에서 오차 구간별 추출. CPU 만.
- latentcam val 지표 `val/readout_aux_obb` · `val/readout_aux_dist` (R340): readout 이 subject xyz 를 예측하는 run (aux_dim 3, 타깃 target_track) 에서 val sample() 마지막 forward 의 예측과 GT track3d 의 3D MSE (학습 `train/readout_aux_obb` 와 같은 정의) 와 평균 L2 거리 (norm_scale 단위). readout xyz head 가 없는 run 은 안 찍힘 (손실·학습 동작 변화 없음).
- latentcam `subject_uv_cond` (R333, 기본 false = 예전): Molmo2 tracking 원본 영상 2D 점 (`<corpus>/molmo2_track/*.json`, anchor·valid 는 `target_track_molmo2.npz` 와 같은 rule) 을 (T,4) [u-0.5, v-0.5, observed, valid] 로 track 조건 concat 경로에 (cond_dim +4, depth 로 3D 로 안 올린 판). `subject_uv_dir` (null = <corpus>/molmo2_track).
- latentcam `scene_points_cond` (R328, 기본 false = 예전): 토큰별 depth 3D 점 (`video_points` 49×64, `video_patch_points: true` 필요) 을 xyz Fourier → MLP + 칸 임베딩 + 프레임 PE 로 임베딩해 geo CA key/value 에 srccam 토큰과 함께 붙인다 (장면 기하용). readout 쪽 geo_mask 는 원본 유지.
- dataset `fit/bank/molmo2_track_lift.py` (R326): subject 3D 궤적을 Molmo2 tracking ("Track the {instance 설명}.", batch 생성) + DA3 depth lifting 으로 만들어 `<scene>/da3/target_track_molmo2.npz` (target_track.npz 와 같은 키·형식). latentcam `target_track_file` 옵션 (기본 target_track.npz = 예전). `--prep_workers` (기본 3): 프레임 읽기·processor 를 DataLoader worker 로 미리 (GPU 생성과 겹침, 6 프로세스 합 514 → 1438 쌍/h).
- dataset `exec/prepare_et_d200.py --stage infer,evaldir` (R314): 우리 데이터로 학습한 E.T. ckpt 를 test 전량 추론 → 역변환 c2w = [W·R' | W·t' + p0] → 우리 eval dir (arm raw · anc). `run_director_vista.build_diffuser(overrides=())` 인자 추가 (기본 = 예전), ckpt 경로에 `=` 가 있으면 hydra override 를 따옴표로.
- latentcam readout 옵션 (R315, 기본 off): `peav_readout_cond_grad` (readout 예측 조건을 detach 하지 않아 diffusion 손실이 readout 으로), `peav_readout_init_ckpt` + `peav_readout_freeze` (다른 run 의 `readout.*` 로 시작·고정 — 2단계 학습).
- latentcam readout 강화 옵션 (R312, 전부 기본 0 = 예전): `peav_readout_heat_w` (soft-argmax 가중치를 subject bbox 토큰 분포로 CE 지도, dataset 키 `readout_bbox`), `peav_readout_smooth_w` (readout 3D 궤적 가속도 페널티), `peav_readout_cond_noise` (학습 때 GT 위치 조건에 가우시안 — conditioning augmentation), `peav_readout_cond_p_ramp` (readout 예측 조건 비율 epoch 램프 — scheduled sampling).
- dataset `fit_hole_ladder.py --drop_shot_miss` (R305, 기본 off): shot class 사다리에서 끝 프레임 면적이 목표 칸 밖이면 status `shot_missed` (원래 값은 `status_before_shot_miss`, 행은 통계용으로 남김). `run_corpus_export --drop_status` 기본에 `shot_missed` 추가. v5f config 에 켬.
- dataset route `--per_anchor_presets N` (R304, 기본 0 = 예전 앞 2개 × 예산/2): anchor 2개 이상이면 살아남은 전 anchor 에 N 개씩 (`sample_camera_bank.plan_variants`, route JSON `per_anchor`). v5f config: `--max_anchors 0` (dyn ≤ 2 · stat ≤ 2 따로) + `--per_anchor_presets 2`, route/τ 새 폴더 (`preset_route_v5f.json`, `bank_v5f`).
- dataset arc 최소각 (R302): `--push_k_min` — push_mode subject + `--push_arc_deg` 일 때 arc preset 은 arc 를 push_arc_deg → 중간 → push_arc_min_deg 로 줄여 가며 풀고, 거리 변화 |k| ≥ push_k_min 인 첫 각도를 쓴다 (행에 `push_arc_deg`·`push_k`, emit 은 행 값 우선). 최소각에서도 미달이면 status `arc_blocked` (`run_corpus_export --drop_status` 기본에 추가). `pull_out_arc_*` 도 subject 극좌표 (거리 증가) 로.
- dataset `--push_arc_min_deg D` (R301, 기본 0): `--push_arc_deg` 고정 각도 모드의 상한을 sweep/2 대신 관측 방위각 폭 × orbit_span_frac 으로 두고 그 바닥을 D 도로. v5f config arc 40° / 바닥 20°.
- dataset `--push_arc_deg D` (R300, fit_hole_ladder/emit_bank/build_poses, 기본 0 = push 비례식 θ = push_arc_ratio·k): push_mode subject 의 arc 각도를 push 양과 무관하게 고정 (관측 방위각 폭 sweep/2 clamp 유지). v5f config 22.5°.
- dataset `fit_hole_ladder.py --shot_iterations N` (R299, 기본 0 = --iterations 그대로): shot 사다리 (bracket 없이 [0.005, 3] 전 구간) 전용 이분 횟수 — 4회면 눈금이 0.19 라 게이트 여유를 크게 남겼다.
- dataset `--push_mode subject` (R298, fit_hole_ladder/emit_bank/build_poses, 기본 frame0 = 예전): push_in_arc_* / dolly_in_look_at (track_ 포함) 위치를 subject 중심 극좌표로 — 거리 축소율 k 가 주동작, 옆 회전 θ = min(push_arc_ratio·k, sweep/2), τ 손잡이 의미는 그대로 (k 를 τ 에 맞춰 이분법). 기준점: track_ = 매 프레임 c(f), 비-track = 움직이는 노드는 마지막 프레임, 정지 노드는 `best_frame`. bank.json fixed 에 `push_mode`·`push_arc_ratio` 를 적어 emit 이 재현. config `v5f_pushsubject.json`.
- latentcam `scripts/eval_testset.py --dump-readout` (R297, 기본 off): soft-argmax readout 가중치 (B,49,64)·3D 예측·GT target_track 을 `<out>/readout_dump.npz` 로 저장 — readout 이 Molmo2 토큰 중 실제 subject 를 보는지 재는 용도.
- dataset `fit_hole_ladder.py --trace_probes <dir>` (R295, 기본 off): 변이마다 이분법이 시험한 손잡이 전부의 궤적·게이트 값 (approach_gap·obb_slack·subject_area_last 등)·물리 판정을 `<dir>/<variant>.npz` 로 남긴다 — `*_limited` 가 어느 손잡이에서 무엇에 막혔는지 그 궤적으로 렌더하기 위한 진단.
- latentcam `peav_readout_geo` (R292, 기본 false): readout cross-attn 의 key/value 에 DA3 geo 토큰 (geo CA 와 같은 `geo_proj` 투영·PE·mask) 을 Molmo2 [text|video] 뒤에 이어 붙인다. soft-argmax 가중평균 대상은 그대로 Molmo2 video 토큰의 3D 점. geo_emb 없는 arm 에서는 무시.

- **train_camera_vae `--train_on_test`** (R194): 1 이면 test 창 (Dataset-v1 test + joint worldtraj test) 도 학습에 넣는다 — in-distribution 용량 비교용. 기본 0 = 옛 동작.
- **CameraVAE `pad_mode="rep_enc"`** (R187): encoder 는 replicate, decoder 는 zeros — rep_lin 의 끝 프레임 속도 감쇠가 decoder 쪽 replicate 에서 오는지 가르는 변형. state_dict 호환, `train_camera_vae --pad_mode rep_enc`.
- **experiment `dynpose_d200_molmo2_l21_srccam_noprobe`** (R186): Dataset-v1 전체 (D262) 에 Molmo2 noprobe text 캐시 `molmo2_cache/prefill_noprobe.pt` 만 바꾼 판 (prefill.pt 와 같은 인자, probe '').
- **train_camera_vae `--use_v1`** (R181): 0 이면 학습 창에서 Dataset-v1 train 을 뺀다 (worldtraj 만 — old VAE 와 같은 데이터 출처 비교용). test 는 그대로. 기본 1 = 옛 동작.
- **train_camera_vae `--grad_clip` · `--amp bf16`** (R179): CamVLA `train_vae.py` 레시피 (clip_grad_norm 0.5 · bf16 autocast) 재현용. 기본 0 / off = 옛 동작.
- **CameraVAE `pad_mode="extrap_in"`** (R178): 입력 궤적을 보는 encoder 첫 conv 만 끝 2프레임 직선 연장 padding (속도 보존), 나머지 encoder·decoder conv 는 zeros. replicate 가 첫·끝 프레임 속도를 ~0.5 배로 깎던 문제 (R176) 대안. state_dict 는 zeros/replicate 와 같은 키. `train_camera_vae --pad_mode extrap_in`.
- **train_camera_vae `--stage edge`** (R176): VAE roundtrip 의 프레임별 속도 비율 |v_pred|/|v_gt| (시작·끝 프레임 감쇠) — R169 인라인 측정 승격.
- **bank config d343_dynpose_v3_pool** (Dataset-v3): d185 tau/fit/emit 그대로 + route 를 preset 전량 풀 (`--slot_plan pool --pool_size 12 --free_moving pool`, anchor 풀 70 + free 8, 82 중 s_curve·zoom 2·legacy 제외) + d199 의 `--anchor_require_frame0`. 3편 smoke OK (bank 5/6/13 행).
- **train_camera_vae `--stage scale`** (R173): 이 VAE 로 diffusion 을 학습할 때의 vae_latent_scale (학습 데이터 mu std, encode_sample 용 z std 도) — R164·R166 인라인 계산을 승격. 학습 창 구성은 `train_windows(a)` 로 뽑아 stage_train 과 공유 (동작 동일, R166 s_base 0.410282 재현).
- **sam3_static_instances `--reverse`** (dsv3): shard 목록을 뒤에서부터 — 같은 shard 에 붙이는 보조 worker 용 (영상별 재확인과 함께 가운데에서 만난다). 기본 꺼짐.
- **sam3_static_instances: 영상마다 처리 직전에 `masks.npz` 재확인** (dsv3). `--skip_done` 이면 시작 때 만든 todo 중 그 사이 다른 worker 가 끝낸 영상을 건너뛴다 — shard 수를 늘려 다시 띄울 때 겹침 방지. 단일 worker 동작은 그대로.
- **plot_traj_curves `--jerk`** (R169): 위치 jerk |Δ³p|/reach · 회전 jerk |Δ²ω| 프레임별 곡선 열 2개 (traj_time_metrics 와 같은 정의, 범례에 평균).

### Changed
- latentcam `subject_pts_cond` 평가 시 점 고르기 (R363→R365): 기본 = 학습과 같은 무작위 N (`subject_pts_eval_select: random`, (씬, 세그먼트) 고정 seed 로 재현). 대안 `fps_best` (유효 점 최다 프레임 3D farthest point sampling, 보류) · `visible` (보인 프레임 많은 순, R361 처음 — 동률이 index 순이라 frame 0 query 점에 몰림). 학습은 그대로.
- dataset `fit/bank/molmo2_track_lift.py --stage comb` 기본 masklet 고르기를 **vote** 로 (R384, 사용자 10-14 "noun + 점 vote 를 기본 세팅으로"): 점이 1 개인 프레임의 Molmo2 점마다 그 점이 든 SAM3 noun masklet 에 한 표 → 최다 표. 출력 `<corpus>/molmo2_comb_vote`. 예전 동작은 `--comb_rule earliest` (출력 `molmo2_comb`).
- latentcam `peav_readout_cond_p` 기본값 0.0 → **1.0** (R325, 사용자 10-12 "cond_p 1.0 를 기본값으로"): 학습도 항상 readout 예측을 조건으로. readout 이 track3d xyz 를 예측하는 구성 (aux_dim 3 · target_track_dim>0 · aux_target target_track) 에서만 적용되도록 train/eval 에서 게이트 (그 밖은 0 = 예전). 예전 run 은 저장된 config 값 그대로.
- dataset config `v5f_pushsubject.json` (R308): `--shot_class_presets` 를 look_at preset 만 (`^(track_)?(dolly_in_look_at|push_in_arc_*|pull_out_arc_*)$`) — 예전 `dolly_in|push_in|dolly_out|pull_out` 이 `truck_left_dolly_in` 같은 free 조합까지 걸어 초반 34편 shot_missed 89/316. bank_dir `hole_bank_v5f2`.
- dataset `push_mode subject` (R299): track_ push 의 기준점을 매 프레임 c(f) 에서 c(0)→c(F−1) 순이동 직선으로 — subject 앞뒤 흔들림이 카메라 위치로 옮겨가지 않게 (조준은 실제 c(f) lock 그대로).

- **train_camera_vae 기본 레시피 = old VAE** (R138). `--lr_schedule constant|cosine`, `--wd`, `--recon l1|mse` 추가, 기본값을 SCVideo old VAE 학습과 같게 (lr 1e-4 constant · wd 0.01 · L1 · kl_w 1e-3). R125~R137 레시피는 `--lr 1e-3 --lr_schedule cosine --wd 0 --recon mse --kl_w 1e-4`.
- **최종 git 정리** (R15). 작업 트리의 미추적 항목을 **추적 / 닫기** 둘 중 하나로 전부 처리했다.
  - **`context.md` → `.claude/context.md`.** (R16) `CLAUDE.md` 의 "에이전트 전용 문서는 `.claude/` 에"
    규약을 따른다. 같은 절의 목록에도 `context.md` 를 넣었다.
  - **`video_generation/models/Vista4D/USAGE.md` → `video_generation/Vista4D_USAGE.md`.**
    원래 자리에서는 **git 이 추적하지 못했다** — `.gitignore:249` 가 `video_generation/models` 를
    막을 뿐 아니라 `Vista4D/` 가 자기 `.git` 을 가진 별도 저장소라 `!` 예외도 안 먹는다.
    재클론하면 사라지는 문서였다. 옮기면서 Vista4D 기준 상대경로 7곳을 저장소 기준으로 고쳤다.
  - **`.gitignore` 두 규칙 추가** — ① `camera_generation/latentcam/main/evaluate/CLaTr/tmp*/`
    (torch.distributed 가 rank 마다 만드는 scratch, 이름이 매번 다르다) ② `hc_*.txt` ·
    `hc2_*.txt` · `hcfull_*.txt` (screen hardcopy 덤프. `screen -X hardcopy` 는 **그 screen 의
    cwd** 에 떨어지므로 경로가 아니라 이름으로 닫는다).
  - **`camera_generation/dataset/summary.md` 헤더 수정** — 옛 헤더의 "`.gitignore:222
    camera_generation/models` 아래라 커밋에 안 들어간다" 는 **두 겹으로 틀렸다** (R7 이후 추적
    중이고, `.gitignore:222` 는 지금 `tools` 줄이다). 본문은 2026-08-23 스냅샷이라 그대로 두되,
    **`run_lbm_lite.py` 는 저장소에 없고** 현재 입구는 `camera_generation/dataset/exec/run_bank.py`
    (`graph→cloud→route→tau→fit→emit`) 라는 경고를 헤더에 박았다.
  - `.gitignore` 에 줄이 늘면서 밀린 `pipeline.md` 의 인용 2곳을 고쳤다 (`:251-260`→`:251-263`,
    `tmp/` 의 `:263`→`:273`). **`.gitignore:NN` 인용은 규칙을 추가할 때마다 밀린다.**
  - **못 고친 것** — `CLAUDE.md:183`·`:190` 의 "GPU 0~4" 두 줄. 같은 파일 `## Don't` 의 0~3 과
    충돌하는데 수정이 **R14·R15 두 번 다 classifier 에 막혔다.** `## Don't` 가 이긴다는 사실은
    `.claude/context.md` §2 에 적어 뒀다.

### Fixed
- **`dataset/eval/pred_collision_rate.py`** (R818) `--frames_col` 를 주면 summary.json 집계에서 문자열 열 `coll_frames` 를 평균하려다 죽던 것 (per_entry.csv 는 정상) — 집계에서 제외.

- **CameraVAE linear 업샘플 학습 9배 느림** (R140). nn.Upsample(linear) CUDA backward 대신 같은 값을 내는 `LinearUp2x` (step 86 → 10.6 ms, 기존 ckpt 그대로 로드).

### Added
- `dataset/fit/ingest/dynpose_dynamic_mask_from_seg.py` (R1125): `--fill_holes k` — 합집합 mask 에 closing(k×k) + fill_holes (instance 사이 틈·조각 분할 구멍). 기본 0 = 예전 그대로.
- `dataset/cinesync/build_extra.py` (R1125): `--src_eval` (이 실행만 소스 루트 교체, 예 고친 seg_instances 루트 Vista4D-Eval-Data-fix — seg 링크도 새 소스로) · `--mask_extra` (mask 단계 dynmask 추가 인자). 기본 = 예전 그대로.
- `dataset/cinesync/newsubj.py` (R1125): item `"free": true` — free-moving 항목은 `target_track_oc`·`subject_box_oc` 의 valid False · aim free (학습 free 세그와 같이 subject 조건 없음). 필드 없으면 예전 그대로 (look_at).

- **cfg `val_traj_shape_metrics`** (R167). true 면 val 에 `val/jerk` (+`_gt`, `_ratio`; |Δ³| rot6d+trans) · `val/subject_screen_offset` (+`_gt`, `_err`; subject 를 각 프레임 카메라로 투영한 화면 중앙 거리) 로깅. subject 궤적은 모델 조건 키 `target_track` 과 다른 `val_subject_track` 으로 넘겨 네트워크 입력이 안 바뀐다. 기본 false, overfit experiment yaml 16개만 true. GT offset 이 traj_time_metrics 와 같음 확인 (of29a 0.0333 / of5ec 0.0289).
- **cfg `wandb_project`** (R165). 학습 wandb project 를 설정으로 (기본 camera-diffusion-training = 기존). overfit experiment yaml 16개 (dynpose_d200of{5ec,29a}*) 는 camera-overfit.
- **scripts/eval/plot_traj_curves.py** (R162). 궤적별 trans speed / rot speed / subject 화면 offset 곡선 (GT + arm 들). R113·R123·R131 의 인라인 코드를 승격, 정의는 traj_time_metrics 함수 재사용.
- **bank config d342_dynpose_cyclist_pushin_arc_strong** (R161). cyclist 2편 track_push_in_arc_right 를 sweep 90° · hole_ladder 0.35/0.50 로 (hole_bank_d342).
- **bank config d341_dynpose_keep_pushin_arc** (R160). d340 과 같은 패턴으로 track_push_in_arc_left/right 만 굽는다 (hole_bank_d341).
- **bank config d340_dynpose_keep_track4** (R159). d185 상속 + `--route_preset_override` 로 track_orbit_left/right · track_pull_out_arc_left/right 4종만 굽는 config (산출 hole_bank_d340, 기존 hole_bank_d185 무관).
- **cfg `vae_encode_sample`** (R158). true 면 확산 학습·val 에서 `camera_vae.encode_sample` (z = mu + σ·ε, CamVLA 방식) 으로 latent 를 만든다. 기본 false = mu (기존).
- **run_video_filter `--judge v8obj`** (R157). v8 과 같고 `subject_is_object` (main subject 가 사물) 만 탈락 사유에서 뺀 판정 — 산출 `*_v8obj.*`, v8 산출은 그대로.
- **VAE eval 후반 가속도 오차** (R150). `acc_late` (|Δ²c_pred − Δ²c_gt| / reach) · `acc_rot_late` (|Δω_pred − Δω_gt| deg) — 마지막 1/3 구간.
- **VAE eval 4프레임 주기 성분 · zigzag 비율** (R149). `p4_frac` (위치 속도 파워 중 f≈0.25·0.5 bin = 업샘플 톱니 세기), `zigzag_t` / `zigzag_r` (이웃 가속도가 반대 방향인 프레임 비율).
- **VAE eval GT 잡음에 덜 휘둘리는 지표** (R148). `late_errors()` 에 `FDE_sGT` / `vel_late_sGT` (GT 를 이동평균 k=9 한 궤적과 비교), `jerk_t_late` / `jerk_r_late` (복원 자체 후반 떨림), `hf_frac` (위치 속도 파워 중 f>0.2 비율) 추가.
- **train_camera_vae eval 후반 구간 오차** (R147). `late_errors()` — cam_param 공간에서 traj_time_metrics 와 같은 정의로 `late` / `FDE` / `rpe1_late` / `rpe1_rot_late` (정지 창 제외, `n_moving`). eval JSON 이 없는 worldtraj test 에도 같은 식으로 잰다.
- **traj_time_metrics 마지막 구간 지표** (R145). `--corpus_root` 때 `jerk_t_late` / `jerk_r_late` / `fr_jit_late` / `fr_err_late` (+ `_gt`, `_ratio`), `rpe1_late` / `rpe1_rot_late` (마지막 구간 프레임간 이동·회전 = 속도 오차) — 마지막 1/3 구간 (기존 `late` ATE 와 같은 프레임) 에서만 잰 떨림·구도 오차. 기존 키는 그대로.
- **train_camera_vae `--resume_dir` / `--start_epoch` / `--wandb_id`** (R139). 같은 결과 폴더·같은 wandb run 에서 이어 학습. 매 epoch `resume.pth` (model + optimizer + epoch) 저장 — 없을 때는 last.pth + 새 AdamW.
- **train_camera_vae eval 활성 채널 통계 + `--save_epochs`** (R138/R139). roundtrip 지표에 `n_active` (채널별 posterior σ<0.5) · `mu_std_active` (latent scale 후보) · `sigma_mean` · `z_sample_std` 추가. `--save_epochs 100,200` 으로 중간 스냅샷 `epochN.pth`.
- **CameraVAE `pad_mode` / `up_mode="subpixel"`** (R136). conv 시간 padding 을 zeros(기본, 기존 ckpt 와 수치 동일) | replicate(끝 프레임 복제) 로, 업샘플에 WAN 식 depth-to-time (conv 로 채널 2배 → 시간 2칸 interleave) 추가. cfg `vae_pad_mode`, `train_camera_vae --pad_mode`, eval spec `ckpt:up:pad[:pad_mode]`.
- **models/vae_causal.py** (R136, 보류). CamVLA `cam_causal_vae_v1` / WAN 식 인과 레이아웃 VAE (토큰 0 = 프레임 0, 왼쪽만 padding). 학습·eval 배선은 아직 없음 (사용자 지시 후 진행).
- **train_camera_vae `--stage split` / `--split joint`** (R135). worldtraj + Dataset-v1 합본을 0.9/0.1 로 나눈 `split_joint.json` (v1 은 기존 분할, worldtraj 는 클립 단위 · 같은 영상은 v1 쪽 split 을 따름 · 출처별 test 10%). 학습 기본이 joint 가 되어 val/* = 합본, val_wt/* · val_v1/* = 출처별로 기록. `--split legacy` 는 기존(R125~R132) 동작. eval 단계 `--eval_sets joint` 로 3가지 test 를 같이 잰다.
- **train_camera_vae `--wt_split test` / `--stage eval`** (R134). cache_wt 에 Dataset-v1 test 씬의 worldtraj cameras.json 만 뽑는 분기 (→ `wt_test.npz`, 기본 train 은 기존과 동일), eval 단계는 여러 VAE ckpt 를 v1_test / wt_test 에서 같은 val/* 정의로 roundtrip 측정.
- **scene graph `--prefer_person_label`** (R130). 사람+옷/신체부위 마스크가 병합된 dyn 노드의 대표 라벨이 옷이면 aliases 의 사람 명사로 올린다 (850c66dd 'jacket'→'man'). 기본 off = 예전 라벨. Dataset-v3 graph 용 config `configs/bank/d330_dynpose100k_graph_personlabel.json` (d182 + 이 플래그).
- **cfg `vae_up_mode` / `vae_pad_end`** (R126). 학습·eval_testset 이 VAE 를 이 옵션으로 만든다 (기본 nearest/0 = 기존 ckpt 구조).
- **VAE 구조 옵션** (R126). `models/vae_intr_large.CameraVAE(up_mode='nearest'|'linear', pad_end=0)` — decoder 업샘플 모드(파라미터 동일, state_dict 호환)와 입력 끝 복제 padding (pad_end 4 → 토큰 14, decode 뒤 crop). 기본값은 기존과 동일. `train_camera_vae.py --up_mode --pad_end`.
- **`latentcam/scripts/vae/train_camera_vae.py`** (R125). "카메라 VAE 를 우리 카메라로 학습/finetune 하면 roundtrip 떨림이 줄어드나" — 레포에 VAE 학습 코드가 없어 신설. Dataset-v1 cam_param(데이터셋 __getitem__ 그대로) + worldtraj cameras.json (`_target_out` 으로 같은 표현, 창 평균 이동거리 / Dataset-v1 중앙값으로 스케일) 캐시 → MSE + KL (+ 선택 jerk penalty `--smooth_w`), cosine LR, wandb `camera-vae` (train/lr 포함), val = Dataset-v1 test + overfit 두 영상 watch. `--include_test_scenes` 로 overfit 두 씬을 train 에 포함.
- **필터 v8: 1차 VLM 프롬프트 개정** (R121). `PROMPT_V8` = v1 SCHEMA 에 `face_closeup` 필드 + selfie 정의 보강(뒤에서 따라가거나 멀리서 관찰은 selfie 아님). `--vlm_prompt v1|v8`, `--vlm_dir` (결과 폴더, 기본 vlm/), `stage vlm` 도 `--api_bases` 여러 서버 round-robin. `--judge v8` = v6 규칙 + face_closeup 탈락 (VLM 결과는 vlm_v8/). v1·v6 판정 동일 확인 (3,000편).
- **필터 v7: 셀카·얼굴 클로즈업 2차 VLM 판정** (R119). `run_video_filter.py --stage vlm_selfie` (v6 통과분에 `PROMPT_SELFIE` 만 묻는다, `--api_bases` 여러 vLLM round-robin + `--workers`, `--scenes_file` 검사용) → `--judge v7` = v6 + `face_closeup` 탈락 (`selfie` 는 오탐이 있어 기록만 — `selfie_only_flag`). 결과 vlm_selfie/*.jsonl, *_v7.*.
- **VLM 지칭구 병렬 요청** (R118). `fit/graph/describe_instances_vlm.py --workers N` (영상 단위 ThreadPool, 한 영상 안 노드는 순서 유지; 기본 1 = 예전 순차), `exec/run_corpus_export.py --desc_workers N` 로 전달. 4편 실측 13.9 s (workers 4).
- **`latentcam/scripts/data/build_molmo2_track_override.py`** (R117). "Molmo2 text override(`Track {target_text}.`) 맵을 코퍼스에서 어떻게 만드나" — 지워진 tmp/d194/build_override.py 복원. target_text 없으면 concise (`--empty_target`), `--check` 로 기존 맵 대조 (d200: aim≠free 37,645행 100% 일치, free 13,777행은 기존 맵이 빈 문자열 — 캐시가 --free_mode zero 로 0 처리).
- **D284 후속용 분기 2개** (R117). `exec/run_corpus_export.py --videos_file` (그 씬만 desc/captions — 없으면 cine_out 전체 = 예전), `fit/caption/make_holdout_split.py --keep_split_from <root>/seg_list_dynpose_s91 [--keep_val_scenes]` (기존 train/test/val 씬 유지, 신규 씬만 층화 9:1; d200 자체에 돌리면 9,152/1,017/102 그대로 재현 확인).
- **zero terminal SNR 옵션** (R114). `rescale_betas_zero_snr: false`, `timestep_spacing: leading` (`main/conf/config.yaml`, 기본 = 예전 스케줄). true 면 `prediction_type: v_prediction` 필수(loss 대상 `get_velocity`), trailing 이면 추론이 t=999(순수 noise)부터. 학습·`eval_testset` 스케줄러 둘 다 반영. 실험 `dynpose_d200{of5ec,of29a}_noprobe_zsnr`.
- **`eval_testset.py --init_gt_t 0` = 순수 VAE roundtrip** (R113). 모델을 한 번도 안 부르고 GT latent 를 그대로 decode (`sample()` 의 t_start<=0 분기, eps/fm 둘 다). 떨림이 VAE 에서 오는지 진단용.
- **`traj_time_metrics.py --corpus_root`: smoothness·framing 지표** (R112). "궤적이 매끄러운가 / framing 이 일정한가" — 위치 jerk(|Δ³p|/reach)·회전 jerk(|Δ²ω|), subject 3D 중심(scene_graph track)을 카메라에 투영한 화면 위치의 GT 대비 오차·흔들림(|Δ²uv|)·표준편차·거리 떨림(|Δ² log z|)·중앙 0.8 상자 비율. 인자를 안 주면 예전 출력 그대로.
- **`train/lr` 항상 기록** (R108). lr schedule 과 무관하게 매 step wandb 에 남긴다 (constant 이면 cfg.lr 그대로).
- **`objective: fm` (flow matching, 선형 경로)** (R109). `objective: eps|fm`, `fm_t_sampling: logit_normal|uniform` (`main/conf/config.yaml`, 기본 eps = 예전 동작). fm 은 x_tau=(1-tau)x0+tau eps 에서 v=eps-x0 회귀 (reflow 없음 — rectified flow 아님), `sample()` 은 Euler tau 1→0 (`--init_gt_t` 도 지원). aim_loss 와는 아직 같이 못 쓴다. 실험 `dynpose_d200{of5ec,of29a}_noprobe_fm`.
- **LR schedule 옵션** (R108). `lr_schedule: constant|cosine`, `lr_warmup_steps`, `lr_min_ratio` (`main/conf/config.yaml`, 기본 constant = 예전 동작). cosine 은 global_step 만으로 계산해 resume 에도 같은 곡선, wandb `train/lr` 기록. 실험 `dynpose_d200{of5ec,of29a}_noprobe_cos` (warmup 500, min 0.05, 100 epoch).
- **`latentcam/scripts/eval/traj_time_metrics.py`** (R106). "궤적 후반이 GT 에서 더 벌어지는가" — eval 폴더(arm 여러 개)의 ref/pred json 으로 프레임별 ATE/rot/RPE 곡선과 ADE·FDE·구간(early/mid/late)·drift_slope·RPE1/8 을 낸다. reach(GT 최대 이동) 정규화, 정지 궤적(reach < 중앙값×0.1)은 따로.
- **`exec/run_video_filter.py --judge v6`** (R104). v1 − synthetic, VLM 통과 영상만 SAM3 **49 프레임**(`sam3_k49/`), main 고르기 v2(평균 면적), 잘림·가림 판정 대신 main 이 안 보이는 프레임이 있으면 `subject_missing_frame`. `--k` 기본 None(=9, v6 49), `--sam3_dir` 신설, VLM 사유를 `vlm_reasons()` 로 분리 (v1~v5 판정 동일 — 3,000편 대조).
- **`viz/viser_cloud.py --eval_dir label=<dir> ... --entry <data_name>`** (R103). latentcam eval 폴더의 GT(ref, 첫 폴더) 와 폴더별 pred 를 cloud.npz 점군 위에 motion 슬라이더/pin 으로 올린다. 번들 JSON arm 과 같은 변환(`_bundle_arm_poses`). 인자를 안 주면 예전 동작.
- **`eval_testset.py --init_gt_t T`** (R102). GT latent 에 t=T 수준 노이즈를 얹어 그 시점부터 denoise (SDEdit). `train_latent_cam_dm.sample()` 에 `x_init`/`t_start` 인자 추가 — 기본 None 이면 기존처럼 순수 노이즈 x_T 에서 전 스텝.
- **`.claude/context.md` — 다음 세션이 알아야 할 것** (R14, R16 에서 최상위 → `.claude/` 이동).
  `CLAUDE.md`(규칙) · `pipeline.md`(지도) ·
  `.claude/goals.md`(목표) 어디에도 안 들어가는데 **모르면 사고가 나는 것**을 모았다.
  7 절: 서 있는 지시 / 문서 간 어긋남 / 세대 이름 / 비교 금지 지표 / 반복된 실패 양식 /
  env 대응 / 열려 있는 것.
  - **`SPECS.md` 가 없다.** `CLAUDE.md` 의 `## Specifics` 와 `.claude/goals.md` 가 둘 다
    이 파일을 가리키는데 저장소에 존재하지 않는다. 두 문서가 가리키는 곳이 빈 곳이라는
    사실 자체를 기록했다.
  - **`CLAUDE.md:183`·`:190` 이 "GPU 0~4" 라고 쓴다** (R14 당시 `:182`·`:189`, R15 의 `.claude/`
    절 수정으로 한 줄 밀렸다) — 같은 파일 `## Don't` 의 0~3 과 충돌한다.
    어느 쪽이 이기는지(`## Don't`)를 명시.
  - **`camera_generation/dataset/summary.md` 헤더가 두 겹으로 틀렸다** — "gitignore 라
    커밋에 안 들어간다"(R7 이후 추적 중) + 인용한 `.gitignore:222` 가 지금은 `tools` 줄이다.
  - 사용자가 한 번 말하고 계속 유효한 지시 9건을 표로 (릴 단위 seed 3개 concat, GenDoP
    `--raw`, GPU 0~3 예외 전부 만료, 학습 중지는 Ctrl+C 먼저, 대기열 자동 진행 등).
  - **반복해서 밟은 실패 양식 셋**을 실측 건수와 함께 — ① 참조가 코드를 안 따라간다
    (R9 40건 중 36건 / R12 3건 / R13 18건) ② agent 보고서가 매번 틀린다 (R8 5건 · R10 4건 ·
    R12 3건 · R13 4건) ③ **rc=0 은 "됐다" 가 아니다** (nested repo `git add`, `eval_dir`
    태그 누락, `route` 없는 `tau` 굽기, `--videos all`).
  - `file:line`·경로 전량 스크립트 검산 (문제 0건) + 표 행 파손 검사.

- **`pipeline.md` — 저장소 전체 지도** (R13). 지금까지 비어 있던 파일을 채웠다. 네 단계
  (① 데이터 구축 `camera_generation/dataset/` → ② 학습 `camera_generation/latentcam/` →
  ③ 평가 → ④ 영상 생성 `video_generation/models/Vista4D/`) 의 **위치와 기동 방법만** 적고,
  내부 규약은 기존 하위 문서 여섯(합 2,673행)으로 넘긴다. 복사하면 두 곳이 갈라지기 때문이다.
  - **§3.2 베이스라인 배선** — GenDoP 과 E.T. 는 경로가 다르다. GenDoP 은
    `run_gendop_eval.py` 의 `ARMS`(`:297-300`) 로 직접 돌리고, E.T./DIRECTOR 는 arm 이 아니라
    **이미 만들어진 eval 폴더**를 `--extra_eval_dir LABEL=DIR`(`:510`) 로 같은 표에 올린다
    (`--arm none` 이면 GenDoP 을 하나도 안 돌린다).
  - **`--raw` 가 기본값이라는 사실을 문서에 못박았다** — `run_gendop_eval.py:496-497` 에서
    `--rescale` 의 default 가 `False` 로 뒤집혀 있다 (2026-09-21 지시). 최상위에서 치는 건
    `--raw` 이고 `--no_rescale` 은 하위 스크립트로 자동 전달되는 인자다(`:421-422`).
    조사 보고서가 이 배선을 "미추적" 으로 적었던 것을 직접 읽어 반증했다.
  - **`evaluation/` 은 빈 폴더다** (`find evaluation -mindepth 1` → 0건). 평가 코드를 거기서
    찾다가 "없다" 고 결론내는 사고를 막으려고 최상위 표와 지뢰 표 양쪽에 적었다.
  - **`DATA` 는 심볼릭 링크다** (`-> /data1/cympyc1785/data`). `du`·`find` 가 저장소 밖으로 샌다.
  - 최상위 디렉토리 13종의 역할과 **gitignore 추적 여부**를 `.gitignore` 행 번호와 함께 표로.
  - 문서 안의 `file:line` 전량을 스크립트로 검산했다. 상대경로 18건을 저장소 기준 경로로
    고쳤다 — R12 에서 `FIX.log`·`config.md` 의 참조가 코드 이동으로 어긋나 있던 것과 같은 실패다.

- **이 파일(`CHANGELOG.md`) 자체** — 최상위에는 CHANGELOG 가 없었고 하위 트리 셋에만 있었다.
  세 트리에 걸친 문서(`pipeline.md`)를 어느 한 트리의 기록에 넣으면 찾을 수 없으므로 새로 연다.
