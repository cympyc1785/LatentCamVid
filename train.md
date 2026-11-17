# train.md — 학습 (2026-11-18 기준 현행)

> 이 문서가 답하는 질문: "지금 main 모델은 무엇이고, 학습·ablation 을 어떤 명령으로 띄우며, 어떤 규칙을 지키고, 중요한 이전 run 은 어디에 있나?"
>
> 9 월판 상세 문서 `_archive/docs_202609/camera_generation/latentcam/train.md` (8 층 DiT 시절) 는 손실·wandb 키 사전 같은 **변하지 않는 부분**만 참고한다.
> 모델 구조·조건 규약은 SPECS.md §2.2, 평가는 `evaluation.md`.

---

## 1. 학습 규칙 (요약 — 정본은 CLAUDE.md · memory)

| 항목 | 규칙 |
|---|---|
| GPU | 허용 0~5 (`tmp/gpuq/allowed`), **6·7 금지**. **긴 학습은 0~3 만** (4·5 는 다른 사용자에게 돌려줄 수 있어 짧은 추론·채점·캐시만) |
| GPU 당 | 학습 최대 2 개 (80 GB 카드, main 1 개 ≈ 33 GB) |
| screen | 학습 `train1~N` · 추론 `infer1~N`. 무엇이 어디서 도는지 `.claude/watch.md` 에 pid 와 함께 적고 끝나면 지운다 |
| 순서 | ① 설정 diff 확인 → `.claude/EXPERIMENTS.log` 기록 (wandb run name) → ② smoke (wandb off) → 실패 시 고치고 `.claude/FIX.log` → ③ 기동 → ④ 감시 (`watch.md` 행) |
| smoke | 새 조건 모듈이면 로그·ckpt 키에 모듈이 실제로 있는지까지 확인 (11-17 pts: kwargs 가 V 분기 안에 있어 모듈이 안 생긴 사고) |
| ckpt | 평가·비교는 **`last.pth`** (best 금지). epoch 스냅샷 복사 금지 (중간 비교는 wandb history). 예외: 데이터량 곡선 (`ckpt_at_epochs`, 10% 마다) |
| seed | 42 고정. 다시드는 요청 시 |
| 데이터 | **v6 만** (`seg_list_dynpose_train_v6.txt` 54,606). TRUMANS 는 test 전용 |
| 텍스트 | Ours = VLM 문장 (`prompts_vlmfin.json`) 만. tag 문장은 release baseline 전용 (예외: R1036 text ablation) |
| 종료 | `screen -X -S <name> quit` 또는 정확한 pid. `pkill -f` 패턴 금지 |
| 로그 | `<repo>/tmp/<작업>/` (절대 `/tmp` 아님), it/s 줄은 grep 으로 빼고 남긴다 |

## 2. 기동 방법

### 2.1 공통 전제
- env `latentcam` (`/data1/cympyc1785/miniconda3/envs/latentcam/bin/python`), `cd camera_generation/latentcam/main`, `PYTHONPATH=<latentcam>:.` (빠지면 `ModuleNotFoundError: utils`).
- hydra: `main/conf/config.yaml` 기본값 + `key=value` override. 새 config 키를 쓰면 `config.yaml` 에 기본값 (`null`/false) 을 먼저 추가해야 한다.

### 2.2 main 설정에서 한 칸만 바꾸는 학습 (현행 표준) — `tmp/datascale/run.py`
main run 의 `config.yaml` 을 그대로 hydra override 로 펼치고, `ABL` dict 항목만 바꾼다. exp_name 은 `dsv6only_` → `dsv6only_abl_` + 접미 치환.

```
cd tmp/datascale
python run.py func <key> --gpu G     # ms40 · 2 epoch · ckpt 저장까지 (smoke 산출물 자동 삭제)
python run.py smoke <key> --gpu G    # 실데이터 step/s · mem peak
python run.py train <key> --gpu G    # screen = ABL[key][2], 로그 tmp/datascale/train_abl_<key>.log
```
새 ablation = `ABL` 에 `(바꿀 config dict, (exp 치환 전, 후), screen)` 한 줄. 데이터량 곡선 (`25`/`50`) 도 같은 드라이버.

평가 등록: `python tmp/r1035/queue_eval.py <key> ...` → gpuq 에 추론·r878 채점·box SiF·tag CLaTr·SiF visible (GPU 4·5).

### 2.3 그 밖의 학습 드라이버
| 무엇 | 드라이버 |
|---|---|
| E.T. CineSync A+OBB ss (300 ep) | `camera_generation/pipelines/etss300/run.py` (DIRECTOR repo) |
| GenDoP 영상 CineSync (train54, 50 ep) | `camera_generation/pipelines/gdv54/run.py` · `pipelines/r945/{cache_clip,video_cond,gendop_train_video}.py` |
| GenDoP 영상 + CLIP 공동학습 (R1032) | `tmp/r1032/{frame_cache.py, smoke.sh, train.sh}` (accelerate DDP 2 GPU) |
| Cam-VAE | `main/train_cam_vae.py` 계열 (현 VAE = `results/20261004_105708_camvae_c_repenc_lin/last.pth`, scale 0.967221) |
| CLaTr 채점기 | DIRECTOR `src.train` (R785 v3f · R787 tagtext · v6vlm) |

## 3. main 모델 (Ours) — `20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_…`

경로: `camera_generation/latentcam/results/20261109_223712_dsv6only_vlm_nodyn_nodrop_TSG_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc/` (config.yaml · ckpts/last.pth)

| 항목 | 값 |
|---|---|
| backbone | MMDiT — stream 별 (camera · text · geometry · subject) 가중치, 블록마다 joint attention, 출력은 camera stream |
| T | umT5-xxl len128, `prompts_vlmfin.json`, 캐시 `umt5_cache/text_len128_vlmfin.pt` |
| S | track3d `target_track_oc.npz` (xyz+valid) + box3d `subject_box_oc.npz` (9), free 세그는 valid=False |
| G | dense depth (378) + Plücker (srccam), dyn 채널 끔 (`nodyn`) |
| V | 없음 (video_latent_dim 0 — 이름의 molmo2 는 흔적) |
| 카메라 | Cam-VAE c_repenc_lin latent (mu), 49 프레임, t÷S |
| 학습 | 50 ep · lr 1e-4 const · bs 8 · flow matching logit_normal · dropout 전부 0 (`nodrop`) · seed 42 |
| wandb | project `camera-diffusion-training` |
| guidance (추론) | J3 (normalized one-step + joint_acc), SPECS §2.2 |

## 4. 중요한 run 목록 (v6 세대)

모두 `camera_generation/latentcam/results/` 아래, 이름 공통 꼬리 `_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc` 는 생략.

### 4.1 token ablation (11-09, nodrop, R941) — main 기준
전부 `ckpts/last.pth` 있음 (11-18 확인). 표 = `results/20261108_main_table/tok_ablation_v6only_nodrop_r962.csv`, eval 폴더 = `eval_my/<RUN>__last__seed42__v6full_vlm`.

| run | 조건 |
|---|---|
| `20261109_223713_dsv6only_vlm_nodyn_nodrop_T` | T |
| `20261109_223711_…_TV` / `_TS` / `_TG` | T+V / T+S / T+G |
| `20261109_223710_…_TVS` / `223712_…_TVG` | T+V+S / T+V+G |
| **`20261109_223712_…_TSG`** | **main** |
| `20261109_223710_…_TVSG` | T+V+S+G (V = Molmo2 l21 8×8 2560 + prefill `prefill_v6fin.pt`) |
| `20261111_000806_dsv6only_vlm_dyn_nodrop_TSG` / `_TVSG` | dyn mask 켬 (R992, dyn 충돌 악화 → 폐기) |
| `20261109_000510~185727_…_tok*` | dropout 있던 이전 판 (nodrop 이전) |

### 4.2 데이터량 곡선 (11-14)
`20261114_025126_dsv6frac25_…` (200 ep) · `dsv6frac50_…` (100 ep) — 같은 step, ckpt 10% 마다. 표 `results/20261115_datascale/`.

### 4.3 구조 ablation (R1035, 11-17~) — `dsv6only_abl_*`
| key | run | 바꾼 것 | 상태 (11-18 00시) |
|---|---|---|---|
| dit | `20261117_020414_…_dit_…` | MMDiT → DiT (조건 cross-attn) | 학습 끝, 평가 대기열 |
| novae | `20261117_020414_…_novae_…` | Cam-VAE 없음 (cam_dim 11 직접) | 학습 끝 무렵 |
| depth | `20261117_021910_…_dense_d_…` | Plücker 뺌 (depth 만) | 학습 끝, 평가 대기열 |
| pc4d | `20261117_021910_…_pc4d_…` | depth 영상 → 4D 점 구름 (정적 FPS 512 + 동적 256/f) | 학습 끝, 평가 대기열 |
| traj | `20261117_233936_…_track3d_nobox_…` | box 끔 (track 만) | 학습 중 GPU 0 train2 |
| pts | `20261117_235305_…_pts64_…` | track·box → CoTracker 3D 점 64 (R1033) | 학습 중 GPU 3 train4 |
| txtrule | `20261118_002242_dsv6only_abl_rule_…` | 학습 텍스트 = rule (`prompts_v3ffin`) — 평가는 rule test 와 VLM test 둘 다 | 학습 중 GPU 0 train6 |
| (txttag) | 예정 | 학습 텍스트 = tag LLM 문장 (`prompts_tagtext.json`, tagtext_r10m) | 캐시 완료, novae 끝나면 GPU 3 train3 자동 기동 — 평가는 tag test 와 VLM test 둘 다 |

### 4.4 이전 세대 (참고만)
- R811 (v6_full rule:VLM 50:50) · R812 (VLM 만) · R815 (dyn 끔) · R816 (TRUMANS 만) · R817 (v6 만) — 11-06, v6_full (v6+TRUMANS) 학습. `20261106_*_dsv6full_*`, `20261108_042345_dsv6full_rule_*`.
- v1 이하 (d200 등) 은퇴. dataset 이름: memory `dataset-naming`.

## 5. 데이터 (학습 입력)

| 무엇 | 경로 |
|---|---|
| 코퍼스 | `/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/` (`dynpose/<video>/da3/*` — 많은 파일이 `latentcam_dynpose_v5f_r10m` 로 가는 symlink. **v5f 원본 쓰기 금지, 새 파일은 새 이름**) |
| split | `seg_list_dynpose_train_v6.txt` 54,606 · `seg_list_dynpose_test_v6.txt` 6,027 · val 용 `seg_list_dynpose_test.txt` (7,392 = v6+TRUMANS) |
| 문장 | `prompts_vlmfin.json` (VLM) · `prompts_v3ffin.json` (rule) · `prompts_tagtext.json` (tag LLM, 11-18 생성, 원본 = `DynPose-LBM/tagtext_r10m`) |
| umT5 캐시 | `umt5_cache/text_len128_{vlmfin,v3ffin,tagtext}.pt` (`main/cache_umt5_embeddings.py --source prompts --prompts_file …`) |
| subject | `target_track_oc.npz` · `subject_box_oc.npz` · `subject_points_r1033.npz` · test-time found 판 `*_found.npz` (R1034) |
| geometry | `da3/dense_depth378.npz` · `scene_points4d.npz` |
| Molmo2 캐시 | `molmo2_cache/` · 학습 때 `/dev/shm/molmo2_v6full_l21` 로 올려 씀 |
| 표준 저장소 | `/data1/cympyc1785/data/CineSync/` (SPECS §1) — 평가·추론 입력은 여기 split 기준 |

## 6. 감시

- `.claude/watch.md` 에 행 (screen · pid · 로그 · 살아있나/나아가나/끝났나).
- GPU 유휴·용량·크래시 통합 감시 `tmp/gpuwatch/all.sh` (115 분마다 재무장), 용량·파일 수 `quota.sh`.
- 학습 끝 → `last.pth` 로 test 전량 평가 자동 (`queue_eval.py`), 결과는 `evaluation.md` 의 규약대로.
