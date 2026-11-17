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

## 지금 돌고 있는 것

### R1036 text ablation rule (dsv6only_abl_rule_nodyn_nodrop_TSG_…)
- screen  : train6   pid: 1761604   GPU: 0
- 로그    : <repo>/tmp/datascale/train_abl_txtrule.log (it/s 줄 제외, grep 버퍼라 늦게 참)
- 살아있나: pid 1761604 + GPU 0 ~33 GB
- 나아가나: results/20261118_002242_dsv6only_abl_rule_*/ckpts/last.pth mtime 갱신 (epoch 당 ~26 분)
- 끝났나  : 프로세스 종료 + last.pth (50 ep) → python tmp/r1035/queue_eval.py txtrule (평가 문장 = rule)
- 이상신호: Traceback / OOM / last.pth 1 시간 이상 정지

### R22 TRUMANS board source video 2x2 (D272, 807 chunk)
- screen  : r22b_render   pid: 3366008  GPU: 2 (worker 6, Cycles 16spp, D283 smooth_kf+pos kf6, D276 rgb --anim + D279 geom --anim + D278 probe 서버, GPU3 는 R39 VLM 에 비움)
- 로그    : <repo>/tmp/r22b/render_full.out (clip 별 tmp/r22b/log/, chunk 상태 tmp/r22b/status/)
- 살아있나: pid 존재 + GPU 2/3 에 blender 프로세스
- 나아가나: status/*.json 개수 증가 (pilot 6 에서 시작, 파일럿 속도 ~6 chunk/h @4 worker)
- 끝났나  : 로그 `[render] ALL DONE` → `--stage report` → 다음: d273 bank → raycast → caption → export
- 이상신호: Traceback / 1시간 status 정지 / complete 비율 급락

### R22 TRUMANS d277T 선행 graph+mesh (CPU, 3,440 board clip)
- screen  : d277T_prep0..11 (CPU, run_bank --stages graph,mesh --num_shards 12, OMP/MKL 4스레드 — 01:50 24→12 축소)
- 로그    : <repo>/tmp/r22b/banklog/d277T_prep12_s*.out, 씬 로그 tmp/r22b/banklog/d277T/
- 나아가나: out_trumans/<clip>/{.graph_s115, mesh_grid.npz} 증가 (smoke 1편 graph 209 s + mesh 67 s → 24샤드 ≈ 11 h)
- 끝났나  : 24 screen 종료 + 3,440 mesh_grid → GPU 단계 (cloud,route,tau,fit,emit; BANK_GPU_ALLOW=0123, 카드당 2)
- 이상신호: `FAIL` 줄 / Traceback / 30분간 증가 0

### R52 DynPose 확장 D284 — scene graph (CPU 36) + 강등·뱅크 d185 체인 (GPU 0,2,3) — 09:55 재개 (사용자 "d200처럼 dynpose 확장 돌리던거 이어서")
- screen  : d284_graph0..35 (d182 `--stages graph --num_shards 36`, OMP 2) · d284_chain (chain_bank_rounds d185, --gpus 0,2,3 --bank_shards 6 inproc)
- 로그    : <repo>/tmp/d284/graph_logs/g36_s*.out (append) · tmp/d284/chain_d185/chain.out (append), bank_logs_rNN/
- 나아가나: out_dynpose/<v>/.graph_d182 · hole_bank_d185/canonical 신규
- 끝났나  : chain 이 graph 종료 + ready 0 으로 끝남 → d199 → desc → captions → export → 캐시
- 이상신호: `FAIL(` / Traceback / OOM


### R104 필터 v6 SAM3 49f — GPU 1,2,3 x3 screen sam3v6_0~8 (22:11 기동, D284 chain 전량 완료 후)
- 로그 tmp/r104/sam3_{0..8}.out · 산출 out_filter/d282_dynpose100k/sam3_k49/ (23:32 3,804/14,159) · 끝나면 --stage judge,export --judge v6

### 주기 GPU 확인 cron 6fe57b67 (13,43 분, 7일 만료) — .claude/gpu_queue.md 대로 빈 카드에 대기 항목 올림

### R242 diffusion resume — (L0·L1 15:39 학습 끝) GPU 1: Fc_lin train4 · V3F2 train6 · NS train9 · ① nvidia-smi GPU 0,1 + screen ② tmp/r242/train_*.log `Epoch N |` 증가 ③ epoch 49 끝 (L0·L1·Fc_lin → eval 다시: L 은 r236 run.py --eval, Fc_lin 은 eval_testset)
### (R232 v3 16k 뱅크 10-08 15:0x 중단 — 사용자 "v3 양 늘리는건 우선순위가 낮으니까 지금 고치는걸 기준으로 gpu 2, 3". 재개는 tmp/d343/add_16k.py chain())







### R257 전체 데이터 track3d 비교 — 학습 셋 다 완료 (MST 10-09 06:1x) → eval 대기 (F2·MST·ST·T, v1 test) · 대조 F2 · ① nvidia-smi ② tmp/r257/train_*.log Epoch · val jerk_ratio < 10 ③ epoch 49 → eval (v1 test)






### (완료 22:07) R268 E.T. 대조군 학습 — screen train24 GPU 1 (10-08 19:4x 3번째 기동 — 앞 두 run uzps8i8y·fcws3dzu 는 epoch 5 val 그림에서 죽음, FIX.log) · DIRECTOR ca_director, Dataset-v1 s91 et-data, batch 64, 50 epoch (724 step/epoch, ~10 it/s → ~1 시간) · ① nvidia-smi ② tmp/r268/train.log Epoch 증가 ③ Epoch 49 끝 · ckpt results/et/et_dynpose_d200_s91_ca_director/<ts>/

### R232 v3 확장 (d343 체인 재기동 10-08 19:08, 사용자 "gpu 2, 3 노니까 v3 늘리는거 2개씩") — screen d343 GPU 2,3 × 2 shard · tmp/d343/chain.out 라운드 · ① nvidia-smi 2,3 ② bank_logs_r01 FIT 증가 ③ 남은 ready 0 → export·캐시 (사용자 확인 후)


### R270 Molmo2+DA3 — MD·MDT 완료 (10-09 21:4x), MDB train27 GPU 0 epoch 49 마무리 중 → R282 eval (screen r282 GPU 1, tmp/r282/run.out `=== R282 DONE ===`) · tmp/r270/run.out (smoke→기동) · train_*.log Epoch · val jerk_ratio < 10 · epoch 49 → eval (v1 test, F2·R257 대조)


### R268c E.T. 처음부터 400 epoch (단일 cosine) — screen train24 GPU 0 (10-09 17:49, wandb xz4hlpnu) · tmp/r268/train_e400.log Epoch · 끝 epoch 399

### v5c 파일럿 (32편, 최종 v5 목록, R283 shot_signed 포함 graph→emit) — screen v5c0 GPU 2 · v5c1 GPU 3 · tmp/v5c/run_*.out · `V5C DONE` ×2

### (끝 10-10 학습 epoch 49) R284 v1 readout (MSTrc = MST + readout 조건, peav_readout_cond_p 0.5) — smoke → screen train28 GPU 0 · tmp/r284/run.out · train_MSTrc.log Epoch · val jerk_ratio < 10 · epoch 49 → eval (v1 test, 조건 = readout 예측 xyz)
### R286 예측 충돌률 (v1 test, F2·MST·ST·T·MD; MDT·MDB 는 R282 끝난 뒤) — screen r286 CPU · tmp/r286/v1_a.log
### v5d (v5c 32편 fit 재실행, R289 shot class 사다리) — screen v5d0 GPU 2 · v5d1 GPU 3 · tmp/v5c/rund_*.out · `V5D DONE` ×2
### R291 MSTsa (soft-argmax readout) — screen train30 GPU 1 (10-10 10:2x, 사용자 허락으로 GPU 1 학습 3개) · tmp/r291/run.out · train_MSTsa.log
### R292 MDsag smoke (MD + soft-argmax readout + readout 이 DA3 geo 도 봄) — GPU 0 (GPU 2 OOM 후 재시도) wandb off · tmp/r292/run.out `smoke MDsag 통과=` · 통과 시 gpu_queue 로 본 학습 (screen train31)
### (끝 10-11 17:0x) R307 MSTrc1 (cond_p 1.0) — smoke → screen train32 GPU 0 · tmp/r307/run.out `기동 MSTrc1` · train_MSTrc1.log Epoch · val jerk_ratio < 10
### R321 MDsag eval — GPU 0 (GPU 2 OOM 후 재시도) screen r321 · tmp/r321/run.out `=== R321 DONE ===`
### v5f graph CPU 미리 굽기 (역순 목록, 6 shard, GPU 안 씀) — screen v5fg0~5 · tmp/v5f/graph_cpu/s*.out · GPU shard 가 graph 를 건너뛰어 GPU 2 유휴 줄이기
### R341 Tm·T2d eval — GPU 3 screen infer2 · tmp/r341/run.out `=== R341 DONE ===`
### R368 MT (Molmo2 + text + GT track3d, srccam 없음) — GPU 1 train39 · tmp/r368/run.out `기동` · train_MT.log
### R366 결합 재기동 shard 1·3 — GPU 0 screen r366s1·s3 (10-14 사용자 "gpu 2,3 에 bank" 로 GPU 3→0 이동) → screen r366lift 가 --overwrite 재 lift · tmp/r366/comblift2.out `=== R366 RELIFT DONE ===`
### R358 SAM3 text 일시 중지 (shard 1·3·4 남음, 0·2·5 완료) — 사용자 지시로 GPU 2 를 뱅크에 양보. 재개는 skip 으로 이어짐











### R387 뱅크 분배기 — screen bankq (5 분 폴링, 연속 2 회 완전히 빈 GPU 0~3 에 lane 2 개) · chunk 105 (R309 5 + v5f 100) · tmp/bankq/dispatch.out · lane 로그 tmp/bankq/lane_g*_*.out · 진행 = ls tmp/bankq/out/*.done 수 · 끝 = "=== bankq 모든 chunk 끝 ===" · .fail 있으면 확인 · **10-15 23:50 주의: .done 은 성공이 아님** — chunk 0020~0061 은 tau OOM (GPU 경합) 으로 OK ~5%. 진행은 `out_dynpose_v5/*/hole_bank_v5f2/bank.csv` 수로 셀 것. OOM 3250 편 retry chunk 0105~0137 추가 (총 138) · 10-16 R414: 분배기가 큐 비면 미완료 영상 (canonical/skipped 없음) 자동 retry 라운드 2·3 추가 + lane 끝난 GPU 재기동




### R395 subject-in-frame (M·MT·MTb·p·ps, look_at 1,000) — screen r395 GPU 2·3 (뱅크 옆) · tmp/r395/run.out `=== R395 DONE ===` · OOM 주의 (R344 전례)


### R411 Tb eval — GPU 0 screen r411 · tmp/r411/run.out `=== R411 DONE ===`











### R441 v5f 통계 — screen r441 (bankq '모든 chunk 끝' 대기 → stats.py + audit_bank_status) · tmp/r441/run.out `=== R441 DONE ===`
### bankq GPU 3 lane 수동 기동 (0138·0139 역순 chunk) — screen bankq_g3_0/1 · lane_g3_*.out
### R443 v5f50k 코퍼스→MTb — screen r443 (캐시 GPU 1 · smoke·학습·평가 GPU 0) · tmp/r443/run.out `=== R443 DONE ===` · 학습 screen train45 · 멈춤: 각 단계 로그 갱신
### R444 v5f all 코퍼스→MTb — screen r444 (50k umt5 대기, 학습 GPU 0) · tmp/r443/all_run.out · 학습 screen train46

### R442 TRUMANS board 전량 (r442c config, board 3,425 클립 · 밝기≥20, 4 lane) — screen truboard_0..3 GPU 3 · tmp/r442/board/bank_*.out `OK n / m` · logs tmp/r442/board/logs
### GPU 유휴 감시 (사용자 10-20 "gpu 안 놀도록") — 백그라운드 루프: GPU 0~3 중 util<5% ∧ mem<3 GB 가 9 분 이어지면 깨움 → gpu_queue.md 대기 항목 올림. 2 h 마다 재무장
### TRUMANS board 역순 lane 2 (GPU 2, 10-20 02:07, gpu_queue 2) — screen truboard_r0·r1 · tmp/r442/board/bank_rev*.out
### R443 학습 — screen train45 GPU 0 (wandb cbcxsz1g) · tmp/r443/train.log · 끝나면 eval (run.out)
### TRUMANS 새 클립 (R446) graph/cloud/mesh+뱅크 — screen truboard_new GPU 1 · tmp/r442/board/bank_new.out (마네킹 목록 mannequin_clips.txt)


### R456 MT 50k (v5f, box3d 없음) — screen r443mt: R443 평가 끝 대기 → smoke (target_track_dim=4) → train49 GPU 0 → eval · tmp/r443/run_mt.out

### R462 — screen r462 overlay (CPU 32 proc, tmp/r462/run.out) + screen r462f fill (GPU 1 Qwen3-VL :22009 screen vlm_r461, tmp/r462/fill.out) · 끝 = fill.out '=== R462 DONE ===' · bg bdwzetva8

### R464 얼굴 뱅크 v5f — screen r464 GPU 2 · tmp/r464/run.out · 진행 = point_s*.log / bank_*.out · 끝 = '=== R464 DONE ==='

### R465 planner roundtrip 재측정 (snap, txt vs vc) — screen r465: R462 DONE 대기 → GPU 1 :22009 · tmp/r465/run.out · 끝 = '=== R465 DONE ==='
### R466 intent prompts → (R465 끝) vlm_r461 내림 → umt5 4개 GPU 1 — screen r466 · tmp/r466/run.out · 끝 = 'umt5 intent_L3 rc='
### (R466b 중단 10-20 22:5x 사용자 "CLaTr 은 일단 학습 멈춰줘. caption 확정되면 다시") — CLaTr 기동 안 함

### R469 v2 캡션 → umt5 → smoke MT·MTb → 학습 train57 (MTb) · train58 (MT) GPU 0 — screen r469 · tmp/r469/run.out · train_{MTb,MT}.log
### R464b 얼굴 2 차분 (면적 ≥0.015, 569 쌍) lift·prep → 1 차 뱅크 끝나면 뱅크 GPU 2 — screen r464b · tmp/r464/run_b.out
### R472 학습 — CLaTr v2 screen clatr_v2 (tmp/r472/clatr_train_v2.log) · E4 intent train59 (tmp/r472/train_e4.log), GPU 1, 04:40 기동
### R474 GPU 2 — (MTbO 10-21 13:4x 중단) · MTbES (끝 shot, screen r474: 캡션→prompts→umt5→smoke→train61) — tmp/r474/run{,_o}.out · train_{MTbO,MTbES}.log
### R477 GPU 3 — Tb (train62, tmp/r477/train_Tb.log) · M (train63, tmp/r477/train_M.log), 12:04/12:07 기동
### [10-21 14:3x 사용자 "gpu 0 쓰지 말고 대기" — 중단] R478 GPU 0 — R469 끝 대기 → eval MTb·MT (v5f50k test noroll) → traj 지표 → v5f_all intents 붙이기 → CLaTr v5f 전체판 (screen clatr_all) — screen r478 · tmp/r478/run.out
### R483 v5f ablation 평가 (Tb → 끝나는 arm 순서) — screen r483* · tmp/r483/run.out
### [10-22 16:3x 일시정지 — 사용자 "TRUMANS 잠깐 멈춰봐", 재개 필요] R490 TRUMANS r487 전량 1단계 (geom_only, starts 4) — screen r490r 렌더 (GPU 3×3 · GPU 0×2) · r490b 뱅크 (GPU 3, 10분마다) · tmp/r490/{render,bank}.out · 끝 = '=== R490 bank DONE ===' · 디스크 클립당 ~27 MB
### R492 E4 (iii) planner joint_struct 전량 — screen r492 (VLM vlm_r491 GPU 1 → 내림 → umt5·eval GPU 1) · tmp/r492/run.out · 끝 = '=== R485 DONE ==='
### R509 L1s 고침 루프 (검수→재생성 ≤3, 47,949) — screen r509 (VLM GPU 1 :22009 · GPU 3 :22011) · tmp/r509/run.out · 끝 = "=== R509 DONE ==="
### GPU 유휴 감시 — background bash tmp/gpuwatch/idle.sh 3 (11-05 사용자 "계속 gpu 감시" — 1 분 평균 util <5% 3 분 연속이면 main 깨움, 깨면 재기동)
- 11-14 19:20: 통합 all.sh 를 재무장 (21:0x). GPU 3 은 user study 예약 (tmp/gpuq/userstudy_reserve) 이라 유휴 감시에서 뺐다. 예약을 풀면 그 파일을 지운다.
### 학습 (10-23 02:5x) — GPU 2: R513 A train66 · B train68 · GPU 3: E2b train69 (tmp/r512/train.log) · R513 C train67 · GPU 1: R511 DV train70 (tmp/r511/train.log) — logs tmp/r513/train_{A,B,C}.log
### TRUMANS R490 (10-26 01:5x 렌더 끝 · 뱅크 12 lane GPU 2×4 1×4 3×2 0×2) — screen r490w: R536 끝 대기 → r490r 렌더 (Mesa EGL, R490_GPUS="2 2 2") · r490b 뱅크 ("2 2 2 2", 16:39 4 lane 으로) · guard.sh 가 파일 수 여유 <300k 면 둘 다 정지 (tmp/r490/guard.out) · tmp/r490/{render,bank}.out · 끝 = "=== R490 bank DONE ==="
### R518 L1s2 ablation 평가 — screen r518a (GPU 2: B·MTb → A → 채점) · r518c (GPU 3: C 학습 끝 → 평가·채점) · tmp/r518/run_chain{2,C}.out
### R523 subject 문구 전체판 — screen r523 (GPU 2 VLM) · tmp/r523/run.out
### R531 E2c 얼굴 텍스트 제어 (얼굴 행 절반 몸 box) — screen r531 (smoke → train75 GPU 1) · tmp/r531/train.log
### R556 T4 목적 충족 판정 (A vs planner, 160 표본) — screen r556 GPU 0 (렌더 → pair → VLM 단독 :22028 → 판정) · tmp/r556/run.out · 끝 = "=== R556 render,pair,serve,judge,down,report DONE ===" → 다음 GenDoP v5f 학습 (GPU 0)
### R557 GenDoP v5f_all 이어 학습 — prep screen r557p (CPU) · 학습 screen r557t: R556 끝 대기 → smoke → 30 epoch GPU 0 · tmp/r557/{prep,train}.out · train.log · 끝 = "train rc="
### 용량·파일 수 경고 감시 — background tmp/gpuwatch/quota.sh (10 분마다, 남은 용량 < 800 GB 또는 남은 파일 < 100 만 이면 종료해 main 을 깨움, 2 h 마다 재무장) · 기록 tmp/gpuwatch/quota.log · TRUMANS 는 따로 guard.sh (파일 < 30 만이면 정지)
### [10-29 01:1x 일시정지 — 그래프 재굽기 (R592) 동안 CPU 확보, 끝나면 재개] R558 TRUMANS 조건 영상 (RGB) 채우기 — 968/2373 에서 중단 · screen r558 (뱅크 통과 클립, GPU 1×2·2×2, 뱅크 도는 동안 반복) · tmp/r558/{run,fill}.out · 진행 = fill.out "[rgbfill] n/m" · 끝 = "=== R558 DONE ==="
### R560 planner LoRA (Qwen3-4B, L1s2e train, 3 epoch) — screen r560 GPU 1 (TRUMANS 와 공존, batch 8×2) → 끝나면 infer.py (T1~T4 preset 정확도) · tmp/r560/{train,infer}.out · 끝 = infer.out 에 T4 줄
### R561 4B LoRA planner → MTb 평가 (T1~T4) — screen r561 GPU 1 · tmp/r561/run.out · 끝 = "=== R561 DONE ==="
### R562 T1 planner(4B LoRA) 출력으로 MTb 학습 — screen train80 GPU 1 (17:44 기동, wcei24kb) · tmp/r562/train.log Epoch · 끝 = epoch 49 → eval_chain (L1s2e test, lorafull 캡션)
### R565 A (intent 직접) L1s2e 재학습 — tmp/r565/run.out (umt5 → GenDoP 끝 대기 → smoke → screen train81 GPU 0, TRUMANS GPU 0 lane 내림) · train.log Epoch · 끝 = epoch 49 → eval_chain (L1s2e test, prompts_intent_L1s2e)
### R583b WD 점 구름 굽기 (CPU) — screen wd583p · tmp/r583/points.log · tmp/r583/pts/<scene>.npz (~25 GB, 끝나면 정리 대상) · 끝 = '=== points done'
### [끝 16:11] R588 dense depth 378² 캐시 — screen c588 (CPU 24 w) · tmp/r588/cache.log · 끝 = '=== depth_vid DONE' · 장면당 15 MB (~155 GB) · 진행 = ls v5f_all/dynpose/*/da3/dense_depth378.npz | wc -l
### R583b WorldDirector 우리 점 구름 — screen wdours_all (GPU 2) · wdours_static (GPU 3) → wdscore (evaldir·CLaTr·traj·shell) · tmp/r583/score_{ours_all,ours_static}.out · 끝 = '=== R583 score DONE' 둘
### R590 subject-in-frame — screen sif590 (표본 200 장면, 2 샤드 GPU 2·3, 360×640) · tmp/r590/shard*.log · 끝 = merge.log '=== R590 DONE'
### [정리 필요] /dev/shm/dense378 (R591 dense depth RAM 사본 ~155 GB, tmpfs = RAM) — R588 A·B·D 학습·평가 끝나면 rm -rf /dev/shm/dense378 (자동으로 안 지워짐)
### R592 그래프 재굽기 (프레임별 OBB extent) — screen g592 (CPU 28) · out_dynpose_v5ext · 진행 = ls out_dynpose_v5ext/*/scene_graph.json | wc -l · 끝 = tmp/r592/graph_done.txt · 실패 = tmp/r592/graph_fail.txt · 끝나면 screen rt592 가 TRUMANS R558 자동 재개 (tmp/r592/resume_trumans.log)
| R595 v6 graph | screen v6graph (CPU, xargs -P16) | out_dynpose_v5/<v>/scene_graph.json 수 증가 (목록 tmp/r595/videos_new.txt 6,970, 89 기존) · 실패 tmp/r595/graph_fail.txt | tmp/r595/graph_done.txt | 10-29 13:01 |
| [정지 10-30 20:0x — 사용자 "gpu 2,3도 학습으로" (마감 10-31 자정), 이후 재기동] R595 v6 강등+뱅크 | screen v6bank | tmp/r595/chain.out 라운드·"구움" 수 증가 · bank_logs_rXX | out_dynpose_v5/<v>/hole_bank_v5f2/canonical/canonical.json 수 → 6,970 | 10-29 15:47 |
| R614 ablation (main = R588 D, MMDiT) — T text only (train101, GPU 0) · TM text+Molmo2 (train102, GPU 0) · noGeo = text+Molmo2+box (train96, GPU 1) · noTB = text+Molmo2+depth (train98, GPU 1) · noM = text+box+depth (train97, GPU 2) · noP = depth 만 (train100, GPU 2) | tmp/r614/train_{T,TM,noGeo,noTB}.log Epoch | epoch 49 → eval_chain | 10-30 20:2x |
| [일시정지 10-30 20:1x — ablation 우선, resume.pth 있음] R598 (train93) · R600 (train94) · R612 (train95, epoch 0) | 재개: tmp/r598·r600 resume 단계 필요, R612 는 처음부터 | ablation 끝난 뒤 | |
| R613 WD 준비 (점→임베딩 all/static, lane 4 개 병렬) | screen r613lane1~4 (CPU + GPU 3) | tmp/r613/prep.out chunk 진행 | === R613 prep DONE → train_wd all · static 둘 다 GPU 3 | 10-30 20:4x |
| R615 ablation 자동 eval (학습 screen 종료 + epoch 49 확인 뒤 eval_chain) | screen ae_T·ae_TM·ae_noGeo·ae_noTB·ae_noM·ae_noP | tmp/r615/autoeval.out | 6 개 eval 끝 | 10-30 22:4x |
| R613 WD eval (25.pth 대기 → ae_T·ae_TM 끝 → GPU 0 infer+채점) | screen evalwd | tmp/r613/evalwd.out | score_r613_{all,static} | 10-31 09:4x |
| R598 resume (MMDiT dense + track·box stream, epoch 15→50) | screen train93 GPU 0 | tmp/r598/train.log (Epoch 증가) | Epoch 49 → eval_chain | 10-31 15:21 |
| R598 GPU 0→1 이동 (epoch 경계 대기) | screen r598mv | tmp/r598/move.log ('GPU 1 로 재개') | 이동 후 train93 GPU 1 | 10-31 20:37 |
| R641 C4 e3d60b0b woman track_crane_up 4 모델 + 6 seed warp | screen r641 GPU 0 | tmp/r641/run1.log · run2.log (DONE) | results/20261031_c4_alley_track_crane_up_4models | 10-31 21:2x |
| R642 U46 2b770d46 복도 정장 남자 track_orbit_left 4 모델 + 6 seed | screen r642 GPU 0 (R641 뒤) | tmp/r642/run.log (DONE) | results/20261031_u46_hallway_track_orbit_left_4models | 10-31 21:4x |
| R600 재개 대기 (noTB 끝 → GPU 1 train94) | screen q600 | tmp/r600/queue.log · train.log | Epoch 49 → eval | 10-31 21:5x |
| R644 keeper 35 job × 5 모델 (ours 3 seed · GenDoP 공개 · GenDoP 우리 데이터 · E.T. · WD) + depth warp | screen q644 GPU 0 (R642 뒤) | tmp/r644/run.log (=== R644 DONE ===) · status_*.json | results/20261101_keepers_5models/<job> | 10-31 22:1x |
| R645c C4 Vista 4 개 (빈 GPU 에서 하나씩, 11-01 00:46 sif 대기에서 분리) | screen r645c | tmp/r645/vista_b.out | === R645 C4 DONE === | 11-01 00:46 |
| R645u U46 seed 20 → pick_u46 (Vista 는 R647 파견기가 u46_pick_done 보고 맡음) | screen r645u | tmp/r645/pick_u46.out | u46_pick_done 파일 | 11-01 00:46 |
| R649 SiF·충돌 채점 — sif2 (GPU 0, sif631 뒤) · WD 50.pth → 학습 정지 → ep50 추론·score·ESDF·SiF + 모델비교 ESDF 3 (GPU 3) | screen r649 | tmp/r649/run.out | all_done 파일 · === R649 DONE === | 11-01 01:5x |
| R653 ReCamMaster 100 장면 경쟁 모델 6 + 궤적 오차, R651n 끝난 뒤 GPU 1 | screen r653 | tmp/r653/run.out | === R653 DONE === | 11-01 10:5x |
| R654 공개 E.T. raw 재생성 — soapbox·C4·U46 (→ R647 extra Vista) + 모델 비교 표 E.T. (v5f test, 채점 전부), R649 끝난 뒤 GPU 0 | screen r654 | tmp/r654/run.out | === R654 DONE === | 11-01 11:0x |
| R656 ablation Main (R588 D) SiF 재측정 — R631·R649 와 같은 설정, GPU 2 | screen r656 | tmp/r656/sif_main.log | === R656 DONE === | 11-01 12:5x |
| R662 메인 후보 평가 — r598 (지금, GPU 1) · r600 (학습 끝 → GPU 0) · r612 (학습 끝 → GPU 1): eval_chain + SiF | screen ae598 · ae600 · ae612 | tmp/r662/autoeval.out | "SiF 끝" 3 줄 | 11-01 17:25 |
| R600 · R612 학습 — 둘 다 GPU 0 (train94 · train95, R612 은 11-01 22:04 사용자 '지금 그냥 gpu 0' 으로 epoch 30 시작점 resume.pth 에서 재개) | screen train94 · train95 | tmp/r600/train.log · tmp/r612/train.log (Epoch 증가) | Epoch 49 → ae600 · ae612 eval (GPU 0) | 11-01 22:04 |
| R642v U46 orbit_left 복합 3 종 (push_in_arc · +pedestal up/down) 4 모델 + 6 seed | screen r642v GPU 0 | tmp/r642/var_*.log · variants_done.txt | results/20261031_u46_hallway_<preset>_4models | 10-31 22:2x |

| R670 TRUMANS g20 소스 렌더 1,380 편 (A안: chunk 당 2 · 피사체 면적 ≤0.2) — 13:4x 부터 GPU 2·3 × lane 2 (lane 4 시험: 렌더 +15~30% 대신 학습 it/s −26~31% 라 되돌림), ~43 h | screen r670 | tmp/r670/render.out · run.py report | === R670 render DONE === | 11-02 01:02 |
| R677 TRUMANS g20 뱅크 (r677_trumans_g20_both = B: mesh∪depth 충돌 · ray 게이트 · 모든 preset 충돌 게이트 · 클립당 10) + R676 움직인 물체 dynamic mask 후처리 먼저 + source_camera.json sidecar — 10 분마다, GPU 2·3 × 1 lane | screen r674b | tmp/r670/bank.out · bank_{0,1}.out | === R674 bank DONE === | 11-02 01:02 |
| R691 subject 찾기 GT text 판 (v5f test 2,086 쌍): point 4 shard → comb 4 shard → lift·box → 일치율, GPU 1 | screen r691g | tmp/r691/chain_gttext.log · point_/comb_gttext_*.log · eval_gttext.log | === R691 gttext DONE === → eval_chain R588 D vote vs GT | 11-02 14:4x |
| R697 R588 D test (dropvid 6,070) vote track·box (GT 텍스트) eval_chain | screen r697 GPU 1 | tmp/r697/eval_vote.out '=== R697 DONE ===' |

| R700 exhausted 750 앵커 VLM 재시도 (GPU 0 vlm_r700) → merge → R691 gttext2 (바뀐 쌍만 point·comb, GPU 0) → lift·box·eval | screen r700 | tmp/r700/run.out '=== R700 DONE ===' · vlm.log 'wrote' 증가 || viser snowboard track_orbit_left_pedestal_down 5 모델 (Ours s42 · GenDoP · GenDoP CineSync · E.T. · WD pin) | screen viser_sb (CPU, port 8085) | tmp/r644/viser_sb.log · ss -ltn :8085 | 사용자가 내리라고 할 때 | 11-02 19:3x |


| R702 카메라 텍스트 전량 (VLM+영상 · 약한 검사 · 21:10 부터 free 꼬리 = 시작 시점 subject + coarse 장소, FIX=s) shard 0/2 — 60,709 seg | screen r702a (VLM vlm_r696 GPU 1 :22012) | tmp/r696/gen_0.jsonl 줄 수 · gen_0.out '=== gen shard 0 DONE ===' |
| R700c 후속 (수동): ① R691 — 마지막 VLM 문구 채택으로 바뀐 test 11 쌍 (tmp/r700/pairs_last.txt) 을 gttext3 기준으로 다시 · ② R702 — 바뀐 390 seg (tmp/r700/segs_changed_last.txt) 는 gen 끝난 뒤 다시 생성 | — | R700 DONE · R702 gen DONE 뒤 |

| R702 재시작 (21:28, Do not+금지예시+필터) — shard 0/2 (server 1) → 끝나면 1/4 (server 1, screen r702b) · 3/4 (server 2) | screen r702a · r702b | tmp/r696/gen_{0,1,3}.jsonl · gen_*.out 'DONE' → write |
| R701 GPU 0 체인 (21:44 재기동): bike keeper 14 job → VLM 서버 2 (vlm_r702 :22011) → R702 gen 3/4 | screen r701 | tmp/r701/chain.out · bike.out || R706 카메라 텍스트 자유 판 (동의어 허용 + 좌우 검사, R702 와 같은 나머지) — R702 서버별 몫 끝나면 이어서: server1 → shard 0/2, server2 → 1/2 → prompts_cam_r706.json | screen r706a · r706b | tmp/r696/gen_706_*.jsonl · gen_706_*.out 'DONE' |

| R706 카메라 텍스트 자유 판 (dolly·truck·pedestal·crane·pan·tilt 금지 · look_at 형식 하나 지정 · orbit 그대로 · track 자유 (track+look_at 은 follow 필수 검사) · 6 방향 검사, 나머지 R702 와 같음) — R702 서버별 몫 끝나면 이어서: server1 → 0/2, server2 → 1/2 → prompts_cam_r706.json | screen r706a · r706b | tmp/r696/gen_706_*.jsonl · gen_706_*.out 'DONE' || R705 후속: ESDF·표 (screen r705fix, GPU 2) → tmp/r705/table.out 'R705 FIX DONE' · SiF vote (screen r705sif, GPU 3) → tmp/r705/sif.log 'SIF DONE' → table.py sif | — | — |
| R708 fast keep bike (7886da91) track+look_at 14 preset · Ours seed 3 + warp | screen r708 GPU 2 | tmp/r708/bike.out '=== R708 DONE ===' |
| R702 마무리 예약: 전 shard 끝 → angle 문장만 다시 (R696_ANGLE) → write prompts_cam_r702.json | screen r702fin | tmp/r696/r702_finish.out '=== R702 FINISH DONE ===' |
| R714 subject 지칭구↔mask 일치 전수 (① 규칙 제외 통과 19,684 앵커, 윤곽선+확대) — R706 과 VLM 서버 공유 | screen r714_0 (:22012) · r714_1 (:22011) | tmp/r713/full_{0,1}.jsonl 줄 수 · full_*.out 'DONE' |
| R715 정지/이동 VLM 판정 — test 2,359 먼저 (results_test_{0,1}.jsonl, test_*.out) → 같은 screen 에서 전량 이어서 | screen r715_0 (:22012) · r715_1 (:22011) | results_test_*/results_{0,1}.jsonl 줄 수 · full_*.out DONE |
| R718 test 재fit 296편 (v5f_ra, 새 장면) | screen r718f_0 (GPU 1) · r718f_1 (GPU 0) [10:5x gate_static 켜고 재기동] | tmp/r718/fit_test_*.out '=== 요약' · hole_bank_v5f_ra 수 |
| R718 test 재fit 2차 (변이 0 31편, 1차 끝나면 자동) | screen r718p2 (GPU 1) | tmp/r718/pass2.out '=== pass2 DONE' |
| R717 train graph 14 shard (videos_all 5,835, skip_done) | screen r717g_0~13 (CPU) | tmp/r717/graph14_*.out '=== 요약' · out_dynpose_v5nd/*/scene_graph.json 수 |
| R719 지칭구 다시 뽑기·재검사 (불일치 1,536) — R718 2차 끝나면 GPU 1 Ours SiF 멈추고 vLLM → 끝나면 SiF 재기동 | screen r719 · vlm_r719 (GPU 1) | tmp/r719/run.out '=== R719 DONE' · residual.json |
| 통합 감시 w1103b (텍스트 체인·test 평가·Vista 끝/에러 · graph 끝/정체 · TRUMANS 정체) | bg bash tmp/watch/w1103b.sh (10분) | 종료 = 이벤트 |
| R720 keeper qualitative — 6 keeper × track·look_at 14 preset (ours 3 seed + depth warp) | screen r720 (GPU 0) | tmp/r720.out '=====' 수 · results/20261101_keepers_5models/q_* |
| R718 test export → track·box → merge (237편) | screen r718x (CPU) | tmp/r718/test_export.out '=== test_export DONE' |
| R719 test 텍스트 체인 (export 끝 → apply → GPU1 vLLM → R702·R706 regen _ra → SiF 레인 재기동) | screen r719t | tmp/r719/text_chain.out '=== text_chain DONE' |
| R722 bike CineSync 3모델 (GPU 0) + Vista 14 (GPU 0·1 빈 카드, GPU1 은 R719 vLLM 내린 뒤) | screen r722 · r722v | tmp/r722.out · tmp/r722/vista.out '=== R722 vista DONE' |
| R718 새 test 평가 체인 (eval root → umT5·Molmo2 → R588 D 추론 → clatr·traj·shell·esdf) | screen r718e (GPU 1) | tmp/r718/eval_test.out '=== eval_test DONE' |
| R723 free 무지칭구 텍스트 (test → train free) — R724 끝난 뒤 GPU 1 vLLM | screen r723 | tmp/r723/chain.out '=== R723 chain DONE' |
| R718 test 텍스트 통일 (umT5 v3 지칭구 · Molmo2 580 키 보충 · prefill 3판 합치기 → eval 재개) | screen r718fx (GPU 1) | tmp/r718/fix_texts.out '=== fix_texts DONE' |
| R718 새 test GT 카메라 충돌 (shell→esdf, 5,809, 새 장면) | screen r718gc (CPU/GPU) | tmp/r718/gt_coll_newtest.out '=== gt_coll_newtest DONE' |
| R724 R588 D free subject 영향 (B v3f · C v3f+oc) — A 추론 뒤 GPU 1 | screen r724 | tmp/r718/eval_bc.out '=== R724 DONE' |

| R718 train 재fit 1차 (1,640편, v5f_ra7) | screen r718t_0·1 (GPU 0) · r718t_2 (GPU 2) · r718t_3 (GPU 3) — 프로세스 peak ~27 GB | tmp/r718/train_refit_1_s*.out '=== 요약' |
| R718 train 재fit 2차 (graph 끝난 130편) | screen r718u_0·1 (GPU 1) | tmp/r718/train_refit_2_s*.out |
| viser parkour (source camera) | screen viser_parkour :8084 | 브라우저 |
| R718 train 재fit 3차 (graph 대기였던 영상) | screen r718w_1 지금 GPU 1 · r718w_0·2·3 은 같은 GPU 의 1차 shard 끝난 뒤 (GPU 0: 2 · GPU 1: 1 + R724 · GPU 2·3: 1 + Blender) | tmp/r718/train_refit_3_s*.out |
| R717 graph 끝나면 moving 패치 한 번 더 | screen r717pm | tmp/r717/patch_moving_final.out |
| R725 v5f 변동 box (세 축) (test → export subject_box_var → train) | screen r725 (CPU 8) | tmp/r718/bhv_run.out '=== bhv_run DONE' |
| viser_zoom | :8086 zoom 1.5× b1ef4e80 · 1.2× 70d391c8 4D cloud | tmp/viser/viser_zoom.log | 사용자 확인 후 끔 |
| r717s4d | train scene_points4d_nd → dense_depth378_nd (5,833편, GPU0 CPU 위주) | tmp/r717/scene4d_train.out · dense_train.out | '=== dense train DONE ===' · 파일 수 증가 |
| r730a_0..2 → r730b_0..2 | R730 test 2차 재fit (A 새 앵커 175편 · B track_ 124편) GPU 0·2·3 | tmp/r730/bank_*_test_s*.out | '=== R730 bank <g> s<n> DONE ===' 6개 |
| r718te | train export → merge (*_ra) → R719 지칭구만 교체 apply all | tmp/r718/export_train.out · tmp/r719/apply_all.out | '=== R718 train export+R719 apply DONE ===' |
| viser_zoom11 | :8087 zoom 1.1× 3편 (8bf1c6bf-6fc7-489f-ade7-64adabaafc07,1df90e68-547b-4050-8905-83325afac530,2a067a6d-65b3-4fca-a36e-3c3d0bd8791f) | tmp/viser/viser_zoom11.log | 사용자 확인 후 끔 |
| r730tr | train 2차: 면적·7번형·분류 → pick → inputs → bank (r730{a,b}all_*) GPU 0·2·3 | tmp/r730/train_chain.out | '=== R730 train prep DONE ===' 뒤 bank 6 screen DONE |
| r730ex | test 2차 desc → export → merge (*_r8) → free relabel → 새 목록 r8 | tmp/r730/export_test.out | '=== R730 export test DONE ===' |
| r730zs | train zoom 영상 보충 pick·inputs → bank A·B (GPU 2) | tmp/r730/zoom_supp.out | '=== R730 zoom 보충 DONE ===' |
| r735pick | pool 전체 (graph 있는 VLM 통과 6,974) pick → strict → strict_alt | tmp/r730/pool_all.out | '=== POOL ALL DONE ===' |
| r735b_0..5 | pool bank 6 shard (GPU 0·2·3 각 2) | tmp/r735/bank6_s*.out | "=== R735 bank6 s<n> DONE ===" 6 개 |
| r730tx | train 2차 desc VLM → export → merge r8 → relabel → 목록 | tmp/r730/export_all.out | '=== R730 train export DONE ===' |
| r730a2 | test A 2순위 재fit 42편 (GPU 0) → export·merge·목록 | tmp/r730/export_test.out | '=== R730 a2 test DONE ===' |
| r730tt · r730ttr | 텍스트 r8 (test: a2 끝 뒤, train: export 끝 뒤) R702/R706 regen → write → free 판 | tmp/r730/text_{test,all}.out | '=== R730 text <scope> DONE ===' |
| r736t | test r8 캐시: convert → umT5 (v3f·r702f·r706f, GPU 0) → Molmo2 prefill (GPU 3) | tmp/r736/test_*.out | '=== R736 caches DONE ===' 2회 |
| r727_0·1 | TRUMANS R727 수평 track 재fit 36편 (GPU 2) | tmp/r727/bank_*.out | '=== R727 bank s<n> DONE ===' |
| r736tr | TRUMANS g20 desc 끝 대기 → captions → export (latentcam_trumans_g20) → track·box → finalize | tmp/r727/trumans_export.out | '=== TRUMANS export DONE ===' |
| r736tx · r735d | VLM: TRUMANS 텍스트 4판 · pool 지칭구 5,683 | tmp/r736/texts_trumans.out · tmp/r735/desc.log | DONE 문자열 |
| r736tc | TRUMANS 캐시 convert → umT5 3판 → Molmo2 (video+prefill) GPU 1 | tmp/r736/trumans_caches.out | '=== R736 caches DONE ===' |
| r736tr2 | train r8 루트 (oc · eval_root) → TRUMANS 캐시 뒤 train 캐시 GPU 1 | tmp/r736/train_root.out | '=== R736 caches DONE ===' |
| r739s · r739c | test 지칭구 (B) · scene 문장 (GPU 1 vLLM) | tmp/r739/subject.out · scene.out | '=== R739 subject/scene DONE ===' |
| r739m | test 새 일치 검사 (지칭구 끝 뒤) | tmp/r739/match.out | '=== R739 match DONE ===' |
| r739ct | test 새 카메라 텍스트 4 판 (match 끝 뒤) | tmp/r739/camtext.out | '=== R739 camtext DONE ===' |
| r735db · r736trd | pool 지칭구 B (VLM) · TRUMANS dense+scene4d (CPU) | tmp/r735/desc_b.log · tmp/r736/trumans_*.out | DONE 문자열 |
| w1104 감시 | 데이터셋 완성 감시 (DONE·에러·정체·GPU 유휴·pool test bank) 5 분 | tmp/watch/w1104.trace | 이벤트마다 종료 → main 재무장 |
| viser_boxfix | :8088 bike box 원래·프레임별·보간 비교 | tmp/viser/viser_bikebox.log | 사용자 확인 후 끔 |
| r742 | bike 보간 box × main 시드 5 → depth warp (GPU 0) | tmp/r742/run.out | '=== R742 DONE ===' |
| r751_0~3 | v5f train 영상째 빠진 146 편 138 편 (텔레포트·누수 8 뺌) 새 앵커·다른 preset 재fit (v5f_r9b) GPU 2·2·3·3 | tmp/r751/bank_s*.out | === R751 bank sN DONE === |
| r751nd · r751b_0~3 | train 영상째 빠진 60 편 nd 장면 → 재fit (GPU 2·3) | tmp/r751/nd.out · bankb_s*.out | === R751 nd DONE === 뒤 bank b |
| r752b_0~5 | test 추가 150 편 bank (GPU 0·0·2·2·3·3, 사용자 "test 먼저") — 끝나면 GPU 0 은 R753 교체 재fit 재개 | tmp/r752/bank6_s*.out | === R752 bank6 sN DONE === |
| r753rl | train 명사 불일치 relabel 1,345 앵커 VLM 묘사 (GPU 1 VLM) | tmp/r753/relabel.log | === R753 relabel DONE === |
| r754 (멈춤) | train 54k 채우기 — R753 교체 재fit 뒤 GPU 0 에서 재개: cd tmp/r754 && run.py bank 0 "" videos_nd.txt v5f_r9c_train.json · run.py bank 0 v5 videos_v5.txt v5f_r9c_train_v5.json | tmp/r754/bank*_s0.out | |
| r753b (멈춤, test bank 뒤 재개: cd tmp/r753 && run.py bank 0 nd · run.py bank 0 v5) | train 명사 불일치 교체 재fit 566 편 (nd 297 · v5 269) GPU 0 — R754 (54k 채우기) 는 멈춤, 이 뒤 재개 (skip done) | tmp/r753/bank_{nd,v5}.out | === R753 bank nd/v5 DONE === |
| r752add | test 대체 39 편 (관문 통과) bank GPU 0×2 → 보충 preset → export·일치 검사·7번형 (t190) — 그 뒤 관문 탈락 앵커 세그 제외 · 명사 처리 · 카메라 텍스트 · 최종 루트 | tmp/r752/bank40_s*.out · bankx40_s*.out · t190.out | === R752 t190 export DONE === |
| r755 | train 새 앵커 1,808 (교체 후보 · 영상째 빠졌던 것) 지칭구 B → 엄격 일치 검사 (VLM 22012~14) — 끝나면 통과 앵커로만 bank 재개 | tmp/r755/run.out | === R755 chain DONE === |
| r757ct | 되살린 non-orbit 7번형 세그 카메라 텍스트: test 84 (지금, VLM 22011) → train 993 (train 카메라 텍스트 끝난 뒤, 같은 파일 경합 방지) | tmp/r757/camtext_{test,train}.out | === R757 camtext train DONE === | (11-05 01:2x 사용자 "안전한 것만" → train 993 은 subject 확정 뒤 관문 통과분만으로 미룸, screen 내림)
| r760 | 지칭구–mask 기준 올림: 명사 맞고 지칭구 yes 아닌 3,150 앵커 피드백 재작성 → 재검사 (VLM 22013·22014) | tmp/r760/run.out | === R760 chain DONE === |
| r759 | train·test 2 차 subject 후보 3,181 (1,272 편): mask 관문 → 지칭구 B (instance_desc_r759) → 일치 검사 (VLM 22013·22014) | tmp/r759/run.out | === R759 chain DONE === |
| r761a · r761b | 명사 불일치 relabel (명사만 고치고 지칭구 재작성 → 재검사): R755 170 → test v5f 명사 탈락 → R759 결과 순 (VLM 22013·22014) | tmp/r761/*.out | === R761 r759 DONE === |
| r752y → r754v5_0 | test 대체 40 편 VLM 명사 판정으로 뺐던 앵커 25 개 bank (GPU 0) → 끝나면 train 54k 채우기 v5 shard 재개 | tmp/r752/banky.out | === R752 banky DONE === |
| r765 (r765t·r765r_0/1) | test30 bank GPU 0 (r765t_0/1) — 이후 GPU 0 은 r764c2 가 R764 2차 test → r754 채우기 · train100 bank GPU 1×2 (r765r_0/1, 03:12 기동, VLM 내림) | tmp/r765/chain.out · bank_test_s*.out · bank_train_s*.out | 각 out 의 DONE + === R765 chain3 launched all === |
| gpusched (screen gpusched, R774) | GPU 0~3 카드당 bank 2 개 미만이면 tmp/gpusched/queue.txt 맨 앞 작업을 자동 기동 (20 s 주기). 대기 작업은 queue.txt 에 한 줄씩 덧붙인다 | tmp/gpusched/sched.out · started.txt | 프로세스 살아 있음 + queue 비면 정상 대기 |
| clatr_r10m (R785 CLaTr 채점기, 12:5x) | GPU 1: export → smoke → 150 epoch (wandb trajectory-clip, xp clatr_dynpose_v5f_r10m_v3f), caption prompts_v3f | tmp/r785/clatr_{prep,smoke,train}.log | prep·smoke DONE → train epoch 진행 → R785 train DONE · last.ckpt |
| clatr_tag (R787 태그 텍스트 CLaTr, 13:1x) | GPU 2 VLM 22011 로 빠진 11,075 문장 → 미러 tagtext_r10m → GPU 1 export → smoke → 150 epoch (xp clatr_dynpose_v5f_r10m_tagtext) | tmp/r787/run.out · prep.log · smoke.log · train.log | === R787 caption / smoke / train DONE === |
| r789 (R789 VLM free 문장 고쳐 쓰기, 13:3x) | VLM 22011: 파서 (R781) 가 object 로 읽는 free 문장 → 고쳐 쓰기 ≤3 → 실패 시 v3f. test → train B → train A (camtext 뒤) | tmp/r789/run.out · fix_*.json | ✓ 13:40 |
| train1 · train2 (R778 검증 학습, 11:49) | GPU 0: train1 MMDiT (qk norm 없음, 12:04) · train2 DiT — 재구축 v5f r10m (train 54,606 / test 6,036), rule 텍스트 v3f, Molmo2 prefill_r777, *_oc track·box | tmp/r778/train_{mmdit,dit}.log · results/20261105_1149*_dsv5fr10m_* · wandb | ① 두 pid + GPU 0 점유 ② epoch·loss 진행 (wandb) ③ epoch_cap 50 끝 · last.pth |
| r781 (R781 subject 찾기 GT 문구, 10:4x 사용자 지시로 중단 — 학습 뒤 재개) | GPU 1: Molmo2 point 4 shard → (r777md 끝나면) SAM3 comb 3 shard, test 1,443 쌍 → eval (gt_masks 분기 필요) | tmp/r781/chain.log · point_*.log · comb_*.log | === R781 comb DONE === |
| r781r702 (R781 subject 찾기 LLM 파싱 r702판, 13:04) | GPU 3 (VLM 22012 내림): point 4 → comb 3, test 1,415 쌍 (LLM 이 free 라 한 쌍은 실패로 셈) | tmp/r781/chain_r702.log · point_r702_*.log · comb_r702_*.log | === R781 r702 comb DONE === |
| r779_{test,train_a,train_b} + vlm_22011/22012/22013 (R779 카메라 텍스트) | VLM GPU 2·3·1 → r739 camtext R739_SUF=_r10, test (22011) ∥ train 반반 (22012·22013) (지칭구 바뀐 키 test 567·train 7,852 + 문장 없는 키) | tmp/r779/camtext_{test,train_a,train_b}.out · tmp/r776/vlm_server3.log | === R779 camtext <part> DONE === ×3 |
| r754_0 (+ r754v5_0 after r752y) | train 54k 채우기 — nd 목록 shard 1 은 GPU 1 VLM 자리로 멈춤, 나중에 다시 (run.py bank <gpu> "" videos_nd_gated.txt …, num_shards 2 shard 1) | tmp/r754/bank*_s*.out | |
| (예정) | 새 영상 test30 · train619 누수·중복 검사 (지문, R740 방식) — bank 전/후 | | |
| r767 | crowd 노드 static 으로 (56 편, 73 노드): nd2 mask → v5nd2 graph → 기존 세그 GT 충돌 (충돌만 재fit) | tmp/r767/run.out | === R767 DONE === |
| r768 | R718 VLM 판정 교체 subject 되살림 (train 2,036 · test 203 세그) → 기본 목록 관문 다시 → GT 충돌 (현재 장면) | tmp/r768/gate.out · gt_*.log | === R768 DONE === |
| r764c2 | 면적 상한 위반 앵커 (test 128 · train 1,362) 다른 후보 재fit: R768 뒤 pick → test GPU 0 (test30 bank 뒤) → train GPU 2·3 (1 차 뒤) | tmp/r764/pick2.out | === R764 round2 launched === |
| r795 (R795 VLM 텍스트 재생성, 16:5x 재기동) | VLM 22011 (GPU 2): v6 test 카메라 텍스트 한 판 (r706 V2·V3: 대체 용어 제시·재시도 5·soft·centered 12쌍·box 영상) 을 _r10e 에 (v5f test → xte → t190b) → free fix | tmp/r795/{camtext_*,fix}.out | === R795 DONE === |
| sifm0 · sifm1 (R794 mesh SiF, 17:1x) | GPU 1: TRUMANS test GT SiF Blender mesh 기준 (+ 점군 *_render), 151 씬 샤드 2, ETA ~2 h | tmp/r794/mesh/sif_mesh_s*.log | === R794 mesh shard K DONE === |
| r800b0 · r800b1 (R800b depth warp 71, 20:0x) | GPU 1: ESDF noGeo 충돌·main 무충돌 (dolly_in·dolly_in_look_at 제외) 71 세그 warp + subject strip | results/20261105_nogeo_collision/esdf71/progress_*.log | === R800b shard K DONE === |
| clatr811 (R811 CLaTr v6_full rule+VLM 무작위 — 17:0x epoch 128 last.ckpt 에서 GPU 0 으로 이어서, ETA ~18:30) | GPU 2: 150 epoch (smoke OK) | tmp/r811/clatr_train_resume.log | === R811 clatr train DONE === |
| train5 (R811 v6_full MMDiT 50:50 — 17:1x epoch 16 에서 멈춤, 17:4x GPU 1 (R815 와 같이) 에서 resume.pth 로 이어 학습 재개 — 사용자 "단독으로 빨라지지 않으면 두 개 올려도") | GPU 1: ① pid+GPU 점유 ② epoch·val 증가 (tmp/r811/train_{mmdit,dit}.log, wandb) ③ last.pth · 학습 종료 | tmp/r811/train_{mmdit,dit}.log | 마지막 epoch 끝 |
| train7 (R812 v6_full MMDiT **VLM 만** = main 기준선, 11-06 05:19) | GPU 2 · ① pid+GPU ② val 증가 ③ last.pth | tmp/r811/train_vlm.log | 마지막 epoch 끝 |
| train12 · train13 · train14 (R815 VLM dyn 끔 GPU 1 · R816 VLM TRUMANS 만 → 15:0x 중단, R819 GPU 단계 뒤 GPU 0 재기동 · R817 VLM v6 만 GPU 3, 11-06 14:0x) | ① pid+GPU ② val ③ last.pth | tmp/r811/train_{vlmnodyn,v6vlm,truvlm}.log | 마지막 epoch 끝 |
| r819 (R778 DiT 최종 v6 test_x1 평가, 학습 설정 rule v3f, 11-06 14:4x) | GPU 0 | tmp/r819/eval.out | === R819 eval DONE === |
| r820 (SOTA baseline E.T.·GenDoP·WD 4D pts, v6_full test VLM, 11-06 15:0x) | GPU 3 (R817 과 공유) | tmp/r820/run.out · out/logs | === R820 DONE === → 채점 |
| clatrvlm (R823 CLaTr v6_full **VLM 만**, 11-06 15:1x, 우선) | GPU 3 · prep → smoke → 150 epoch | tmp/r811/clatr_vlm/clatr_{prep,smoke,train}.log | === R811 clatr train DONE === |
| r825 (v6_full 가변 box 사이드카 측정 v6 1,175 + TRUMANS 1,223 → subject_box_var(_oc).npz, 11-06 15:4x) | CPU 8 workers | tmp/r825/run.out | === R825 DONE === |
| r826 (noGeo 충돌·main 무충돌 후보, main SiF 순, 11-06 16:1x) | GPU 3 (ESDF CPU + SiF) | tmp/r826/run.out | === R826 DONE === → results/20261106_nogeo_main_cand/cand.tsv |
| r827 (오토릭샤 track_orbit_left main 3 seed + ablation, 11-06 16:2x) | GPU 2 (main 카드, 짧은 추론) | tmp/r792/r827.out | === R792 r827 DONE === |
| r828 (오토릭샤 track_crane_down · track_orbit_left_crane_down main 3 seed + ablation, r827 뒤) | GPU 2 | tmp/r792/r828.out | === R792 r828 DONE === |
| r819m (R778 MMDiT 최종 v6 test_x1 평가, DiT 와 짝, 11-06 17:0x) | GPU 0 | tmp/r819/eval_mmdit.out | === R819m eval DONE === |
| r832 (빨간 차 push_in_arc_left main 3 seed + ablation T·TM·noGeo, GPU 0 — R831 → R778 MMDiT 평가 GPU 단계 뒤) | GPU 0 | tmp/r792/r832.out | === R792 r832 DONE === |
| r834 (드리프트 트랙 1f03fec3 파란 차 push_in_arc_left · orbit_left_pedestal_down + 빨간 차 orbit_left_pedestal_down, main 3 seed + ablation, R832 뒤) | GPU 0 | tmp/r792/r834.out | === R792 r834 DONE === |
| r835 (v6 test 시각화 후보: 이전 main R588D vs noGeo R614, 엄격 충돌, R820 뒤 GPU 3) | GPU 3 | tmp/r835/run.out | === R835 DONE === → results/20261106_v6_vis_cand/cand.tsv |
| train19 (R839 VLM 만 + dyn 끔 + 가변 box, 11-06 19:3x) | GPU 3 | tmp/r811/train_nodynboxvar.log | 마지막 epoch 끝 |
| r840 (드리프트 빨간 차 orbit_left_pedestal_down seed 파밍 noGeo·main 33 seed, 21:1x) | GPU 0 | tmp/r831/run_r840.out · tmp/r831/r834_redcar_orbit_left_pedestal_down/seeds_r005.tsv | === R831 DONE === |
| train20 (R841 VLM 만 + dyn 켬 + 가변 box — 23:1x GPU 0 OOM (seed 파밍과 겹침), r840 끝나면 자동 재기동 [screen r841]) | GPU 0 | tmp/r811/train_boxvar.log | 마지막 epoch 끝 |
| train17 (R821c token ablation T+V+S = 새 noGeo, 11-07 00:5x) | GPU 2 (main 과 같이) | tmp/r811/train_tokTVS.log | 마지막 epoch 끝 |
| screen r877 (R877 SOTA rule 텍스트 판 → tagging 텍스트 판, E.T.·GenDoP·WD, tmp/r820/out_{rule,tagpl}) | GPU 3 | tmp/r820/run_{rule,tagpl}.out | "R820 DONE" 두 번 |
| screen infer3 (R878 main R812 test 추론 vlm·rule + CLaTr·traj → dyn 끄기 probe) | GPU 3 | tmp/r878/infer_R812*.out | "done" |
| screen infer3b (R878 R811 50:50 test 추론 vlm·rule + CLaTr·traj) | GPU 3 | tmp/r878/infer_R811.out | done |
| screen tokT → train15 (R821 tokT smoke → 학습, 11-07 22:0x) | GPU 1 | tmp/r811/smoke_tokT.out · train_tokT.log | 50 ep |
| screen r882 (R882 keeper 12 개 R812 + SOTA 3 종 — GPU 3 OOM 으로 00:4x 중단, main·R811·R817ep50 추론 끝나면 재시작 · 끝난 것은 건너뜀) | GPU 3 | tmp/r882/run2.out | "R882 DONE" |
| screen r817ep50 (D4 R817 epoch49.pth 생기면 test 추론 VLM) | GPU 3 | tmp/r878/infer_R817ep50.out | done |
| screen q_rule (R884 rule 만 main — train12 끝나면 smoke → train11, GPU 1) | GPU 1 | tmp/r811/smoke_rule.out | 학습 기동 |
| screen q_r815 (R815 dyn 끔 끝나면 test 추론 vlm·rule + CLaTr·traj, GPU 3) | GPU 3 | tmp/r878/infer_R815.out | done |
| screen r844v (SOTA rule·tagpl 판 → eval 폴더 adapt + CLaTr (v6·tru·full) + traj → results/20261107_sota_v6full/{rule,tagpl}) | GPU 3 | tmp/r844/variant_{rule,tagpl}.out | DONE 두 번 |
| screen q_r817 · q_r821c (R817 60ep · R821c 끝나면 test 추론 vlm·rule + CLaTr·traj, GPU 3) | GPU 3 | tmp/r878/infer_R817.out · infer_R821c.out | done |
| screen q_r883et (R883 E.T. v6_full VLM 재학습, R817 끝나면 GPU 0 screen train1, ~4h) | GPU 0 | tmp/r883/train_et.log | 50 ep |
| screen q_r883gd (R883 GenDoP v6_full VLM 재학습, R821c 끝나면 GPU 2 screen train2, ~19h, 첫 step OOM 확인) | GPU 2 | tmp/r883/train_gendop.log | 30 ep |

### crash 감시 (11-08 03:45) — background tmp/gpuwatch/crash.sh <활성 로그 9 개> (기동 시점 대비 새 Traceback/OOM 만, 2 h 뒤 재무장)
| train22 | **우선** v6 만 dyn 끔 60ep (D64 짝, GPU 0 단독) | tmp/r811/train_v6vlmnodyn_long.log · wandb | 11-08 12:37 | last.pth (60ep) · epoch49 백업 |
| infer4 | tokT (R821) test 추론 VLM → R816 ep233 (중단 시점 last.pth) test 추론 VLM — GPU 1 | tmp/r878/infer_R821.out · infer_R816ep233.out | 11-08 15:01 | DONE ×2 |

| q_v6abl1 → train25·26 | D65 token ablation v6 만 dyn 끔: tokT6·tokTV6 (GPU 1) smoke → 학습 | tmp/r811/smoke_v6abl1.out · train_tokT6.log · train_tokTV6.log | 11-08 23:57 | 학습 기동 2 줄 |
| q_v6abl2 → train27·28 | tokTVS6·tokTVG6 (GPU 2) smoke → 학습 | tmp/r811/smoke_v6abl2.out | 11-08 23:57 | 학습 기동 2 줄 |
| q_main50 | main (train22) epoch49.pth 저장되면 멈추고 → test 추론 V6main (ckpt epoch49, GPU 0) | tmp/r878/infer_V6main.out | 11-09 00:05 | DONE |
| train24 | R891b E.T. v6 만 처음부터 100 epoch (GPU 0, 11-09 10:3x 재시작; 50ep 판 백업 results/backup_et_v6only_e50) | tmp/r891/train_et.log | 11-09 10:24 | run.out train_et rc |
| q_tokTS → train31 | tokTS6 (T+S, v6 만 dyn 끔 50ep) — GPU 1 tokT6 (train25) 끝나면 smoke→학습 | tmp/r811/smoke_tokTS6.out | 11-09 12:0x | 학습 기동 |
| infer5 (GPU 4, 사용자 11-09 '이번만') | R910 subject 찾기 vlmfin 1440 쌍 (SAM3+Molmo2 vote) → eval | tmp/r781/chain_vlmfin.log | 11-09 13:39 | '=== R910 vlmfin DONE ===' · tmp/r781/eval_vlmfin |
| infer4 (GPU 4) | R921 subject 찾기 LLM v6 prompt (llmv2) 1,440 쌍 SAM3+Molmo2 → eval | tmp/r781/chain_llmv2.log | 11-09 16:2x | 'DONE' · tmp/r781/eval_llmv2 |
| infer5 (GPU 5) | R922 subject 찾기 rule 파서 vlmfin2 (oc 세그) SAM3+Molmo2 → eval | tmp/r781/chain_vlmfin2.log | 11-09 16:3x | DONE · tmp/r781/eval_vlmfin2 |
| infer2 (GPU 2) | R878 infer tokTVS6 (T+V+S, last.pth) VLM | tmp/r878/infer_tokTVS6.out | 11-09 20:4x | DONE → R928 run.py 로 채점 |
| valw (GPU 4) | R942 val500 생성 지표 감시 (GenDoP·E.T.-A/B 새 ckpt → CLaTr·F1·box SiF → wandb <run>_r942_valgen) | tmp/r942/watch.out | 11-09 23:4x | 학습 끝나면 끔 |
| (background) all.sh | 통합 감시 (GPU 0~5 유휴 3 분 · 디스크 800 GB/파일 100만 · 학습 크래시 tmp/gpuwatch/crash_logs.txt) — idle/quota/crash 3 개 대체 (11-10 00:5x) | tmp/gpuwatch/quota.log | 11-10 00:5x | 115 분마다 재무장 · crash 대상 바뀌면 crash_logs.txt 수정 |
| infer5 (GPU 5) · infer2 (GPU 2) | R878 infer ndT · ndTV (dropout 0 판, last.pth) VLM | tmp/r878/infer_nd{T,TV}.out | 11-10 16:4x | DONE → 채점 (r928/r939 방식) |
| infer3 (GPU 2) | R878 infer ndTS (dropout 0, last.pth) | tmp/r878/infer_ndTS.out | 11-10 17:4x | DONE → 채점 |
| infer5 (screen) | R941 nd_TG 후처리 재실행 (TRUMANS CLaTr 가 GPU 5 메모리 부족으로 실패), GPU 0 | tmp/r878/infer_ndTG/run.out DONE | 11-10 21:07 |
| bkup (screen) | R953 GenDoP 원본·영상판 ep0050 ckpt → backup_ep0050 hardlink 보존 | tmp/r953/backup.out `BACKUP OK` 2줄 · `=== R953 BACKUP DONE ===` | 11-10 22:15 |
| train50 (GPU 2) | R959 ndy_TSG (dropout 0 · dyn 켬) v6 만 50 ep | tmp/r811/train_ndy_TSG.log | 11-11 00:2x | last.pth → R878 infer → 채점 (nd_TSG 와 짝) |
| train51 (GPU 2) | R959 ndy_TVSG (dropout 0 · dyn 켬) v6 만 50 ep | tmp/r811/train_ndy_TVSG.log | 11-11 00:2x | last.pth → R878 infer → 채점 (nd_TVSG 와 짝) |
| score5 (screen) | R948 렌더 SiF nd_TVG·TSG·TVSG (v6 oc), GPU 5 워커 3 | tmp/r948/rsif_v6i.log `[n/1103]` · OOM 0 | 11-11 04:4x |
| tagcl0·1·3·5 (screen) | R963 tag CLaTr ablation 8 arm, GPU 당 2 arm 병렬 | tmp/r931/tagcl_r963_g{0,1,3,5}.out · tmp/r931/clatr/tag__nd*@tag.json | 11-11 09:5x |
| r964 (screen) | R964 E.T.-A + OBB 12ch 300ep test 평가 (추론·충돌·CLaTr·box SiF), GPU 1 | tmp/r964/run.out `=== R964 … DONE ===` | 11-11 11:1x |
| r965a (screen) | R965 TRUMANS matched Ours T+S+G 추론 → 채점 (mesh 포함) · box/mesh SiF, GPU 5 | tmp/r965/run.out · driver_a.log | 11-11 11:4x |
| r965c (screen) | R965 TRUMANS matched E.T. A+OBB (r964 v6 끝나면 자동), GPU 1 | tmp/r964/run.out · tmp/r965/driver_c.log | 11-11 11:5x |
| g969_0·1·5 (screen) | R969 guidance base: T+S+G last.pth noise-per-entry v6 test 6 shard, GPU 0·1·5 | tmp/r969/base/s*/seed42/test_valid.txt 6 개 | 11-11 14:1x |
| c969 (screen) | R969 guidance sweep 재채점 (nanfix fallback E1_10x → merge → score → boxsif), GPU 1 | tmp/r969/chain.log `=== R969 RESCORE DONE ===` | 11-11 14:1x |
| r970 (screen) | R970 TRUMANS 전체 11,331 SOTA (data → Ours T+S+G → E.T.-A · A+OBB · release cam0 → 채점·box/mesh SiF), GPU 3 | tmp/r970/run.out `=== R970 … DONE ===` | 11-11 14:3x |
| inview0·inview5 (screen) | R966 SiF visible 점 개수 판 SOTA 6 행, 장면 절반씩 GPU 0 (A, 워커 4)·5 (B) | tmp/r948/inview_sota_{A,B}.log `[n/552]` | 11-11 14:4x |
| r971 (screen) | R971 CamxTime source (대각선 이동 카메라) recon → SAM3 → dynmask → GeoCalib → graph (31 장면), GPU 0 | tmp/r971/prep.out · logs/graph_scene_*.log | 11-11 15:1x |
| r972→r970g (screen) | R972 GenDoP release TRUMANS 전체 추론 끝 (16:09) → r970 gdrel (anc→raw) + score (gdrel_truall 만, score_gd), GPU 5 | tmp/r970/run_gd.out `=== R970 gdrel,score DONE ===` | 11-11 16:4x |
| gd50 (screen) | R974 GenDoP 원본 재학습 ep50 (backup_ep0050) v6 test 6,027 생성 → CLaTr·F1, GPU 0 | tmp/r974/run.out · tmp/r974/val_gen/gendop_ep50_v6test | 11-11 15:2x |
| r975 (screen) | R975 GenDoP 영상판 val500 생성 지표 (ep10 best · ep50 · ep85), GPU 1 | tmp/r975/run.out `=== R975 DONE ===` | 11-11 16:0x |
| valw2 (screen) | R976 두 판 ckpt 마다 val500 생성 지표 → wandb <exp>_valgen, GPU 1 | tmp/r976/watch.out | 11-11 15:5x |
| ev976 (screen) | R976 GenDoP 영상판 ep50 · ep10 v6 test 전체 (r975 끝난 뒤), GPU 1 | tmp/r976/eval.out `=== R976 EVAL DONE ===` | 11-11 15:5x |
| r970c (screen) | R978 추론 끝 (17:2x, R979 GPU 4 분할) → r970 gdcs adapt + score (gdcs_truall, score_gdcs), GPU 7 (평가만) | tmp/r970/run_gdcs.out `=== R970 gdcs,score DONE ===` | 11-11 17:3x |
| r969s (screen) | R969 guidance 재채점 (CLaTr 실패 3 arm 재시도, GPU 5) | tmp/r969/chain.log `R969 RESCORE3 DONE` (깨진 S0 링크 423 개 재연결 후) | 11-11 16:43 |
| r980 (screen) | R980 GenDoP CineSync RGBD ep50 · 영상판 ep50 v6 test 전체 지표 채점 (r878 score + box SiF), GPU 4 | tmp/r980/score.log `=== R980 DONE ===` | 11-11 17:5x |
| invA · invB (screen) | GenDoP CineSync (RGBD·영상 ep50) SiF visible 점 개수, 장면 절반씩 GPU 0 (A) · 7 (B, 평가만) | tmp/r948/inview_gdcs_{A,B}/summary.json | 11-11 18:4x |
| r980b · invvA · invvB (screen) | GenDoP CineSync 영상판 ep10 v6 test 전체 지표 (GPU 4) + SiF visible (GPU 5 · 7) | tmp/r980b/score.log · tmp/r948/inview_gdv10_{A,B}/summary.json | 11-11 20:3x |
| r985 (screen) | R985 GenDoP 영상판 ep50 TRUMANS 전체: CLIP 캐시 (GPU 5·7) → 추론 (5·7 양방향) → 이후 r970 gdv 변환·채점 | tmp/r985/chain.log `=== R985 INFER DONE` | 11-11 20:4x |
| tagcl (screen) | GenDoP CineSync RGBD ep50 · 영상 ep50 · ep10 CLaTr_tag (v6 test), GPU 4 | tmp/r931/tag_gdcs.log `=== TAGCL DONE ===` | 11-11 20:5x |
| tagllm (screen, R990) | Qwen3-VL-30B vLLM :22011 GPU 5 (tag 태거·r871 cap 용) — R990 끝나면 screen -X quit | tmp/r990/llm.log | 11-11 21:24 |
| tagA · tagfit · tagBs · tagBc · tagTc (screen, R990) | release tag 문장: TRUMANS 9,966 r871 tag→cap→emit (:22011) · soapbox track_orbit_right 뱅크 fit (CPU) · CamxTime tag arm 채점 (GPU 5) · CLaTr_tag CX (GPU 5) · TRUMANS (GPU 7) | tmp/r990/{tagA,bank,tagBs,tagBc,tagTc}.out `DONE`·`OK 1 / 1`·`table →` | 11-11 21:5x |
| r970v · invgdv (screen) | R985 GenDoP 영상 CS ep50 TRUMANS 전체: adapt + 채점 (GPU 5) · SiF visible (GPU 7) | tmp/r970/run_gdv.out · tmp/r970/inview_tru_gdv | 11-11 22:0x |
| tagAc · tagTi (screen, R990) | TRUMANS truall release tag 문장 체인 (E.T. rel → GenDoP rel → 변환 → r970 score _tag → CLaTr_tag, GPU 7) · E.T. release(tag) SiF visible (GPU 5) | tmp/r990/chainA.out `=== R990 chainA DONE` · tmp/r970/inview_tru_etreltag/summary.json | 11-11 22:3x |
| tagAc2 · tagTi (screen, R990 재기동 11-12 00:1x) | 11-12 "gpu 0~3 만" 으로 GPU 7·5 작업 중단 → GPU 1 로: TRUMANS score_tag + CLaTr_tag 새 2 arm · E.T./GenDoP release(tag) SiF visible (workers 1) | tmp/r990/chainA2.out `=== R990 chainA DONE` · tmp/r970/inview_tru_reltag/summary.json | 11-12 00:1x |
| invpmA · invpmB (screen) | PresetMath GT·LLM r2·r3 SiF visible (가림 포함) v6 oc 절반씩 GPU 3 · 1 (워커 1) | tmp/r948/inview_pm_{A,B}/summary.json | 11-12 00:4x |
| r992 (screen) | R992 dyn-on ablation (ndy_TSG·TVSG) 학습 끝나면 infer → score → box SiF → SiF visible (GPU 2) | tmp/r992/chain.log `=== R992 DONE` | 11-12 02:0x |
| r994 (screen) | R994 TRUMANS SiF mesh visible (5 arm, Blender raycast 24 광선/프레임, CPU 위주) | tmp/r994/meshvis.log `=== R994 DONE` | 11-12 04:xx |
| train54 (GPU 0, 영상) [train53 이미지판 11-12 18:0x 중단] | GenDoP _ss 재학습 rgbd · video 50 ep | tmp/gdscale/train_{rgbd,video}.log epoch 줄 · 끝 ep0050 ckpt (workspace 20261112_gdscale_gendop_ss) | 11-12 14:2x |
| train56 (GPU 1, A+OBB) [train55 E.T. A 11-12 18:0x 중단] | E.T. A · A+OBB scene-scale 300 ep (~22·23 h), 백업 ep100/150/200 | tmp/etss/train_{A,Abox}.log · tmp/etss/run.out rc | 11-12 15:4x |
| R998 fix agent · CineScene agent | ReCam x600 A+OBB·CLaTr-Tag 보충 / CineScene 통계·파일럿 | tmp/agent/general-r998-build.md · general-cinescene.md | 11-12 20:4x |
| r1002_vlm_nd_0 · r1002_vlm_v5_0 (GPU 1) · r1002_inv_th (GPU 2) | VLM+fitting bank fit 414 영상 (ETA 02:45) → 채점 → baselines_trackhold_vlmfit_v6.csv · TrackHold inview 재실행 | tmp/r1002/run.out · score_th.out | 11-13 00:0x |
| gdcrerun (GPU 0) | depth÷S 캐시 재시도 → n=10106 이면 train57 추가 (train54 유지) | tmp/gdscale/swap_dss.out | 11-13 00:3x |
| gpuq (상주) | GPU 자동 배정기 — tmp/gpuq/queue.jsonl 작업을 빈 GPU 에 올림 | tmp/gpuq/dispatch.log | 11-13 01:xx |
| q_cs_prep (gpuq, GPU 2) | CineScene x600 prep 재개 (clip·gt·recon·SAM3·dynmask·geocalib·graph, 204 장면) → 끝나면 cs_vlm 등록 | tmp/gpuq/logs_cs_prep.out · done/cs_prep | 11-13 01:28 |
| q_etssb_ep100 (gpuq, GPU 2) | E.T. A+OBB ss ep100 추론 (v6 sub500) | tmp/gpuq/logs_etssb_ep100.out · done/etssb_ep100 | 11-13 01:30 |
| q_etssb_ep200 (gpuq, GPU 2) | E.T. A+OBB ss ep200 추론 (v6 sub500, ckpt 대기) | tmp/gpuq/logs_etssb_ep200.out · done/etssb_ep200 | 11-13 01:32 |
| q_etssb_score (gpuq, GPU 3) | E.T. ss ep100·ep200 + r944 + Ours sub500 채점·표 | tmp/gpuq/logs_etssb_score.out · done/etssb_score | 11-13 01:34 |
| q_r1002_inv_tru_vlm_th_0 (gpuq, GPU 3) | R1002 SiF visible TrackHold_tru_r1002 조각 0/3 | tmp/gpuq/logs_r1002_inv_tru_vlm_th_0.out · done/r1002_inv_tru_vlm_th_0 | 11-13 01:41 |
| q_r1002_inv_tru_vlm_th_1 (gpuq, GPU 2) | R1002 SiF visible TrackHold_tru_r1002 조각 1/3 | tmp/gpuq/logs_r1002_inv_tru_vlm_th_1.out · done/r1002_inv_tru_vlm_th_1 | 11-13 01:43 |
| q_r1003demo_R10x_w93_v18_oc (gpuq, GPU 1) | R1003 demo collision+reg 10x λω 9.3 λv 1.8 (oc) | tmp/gpuq/logs_r1003demo_R10x_w93_v18_oc.out · done/r1003demo_R10x_w93_v18_oc | 11-13 01:45 |
| q_r1003demo_R10x_w93_v18_free (gpuq, GPU 1) | R1003 demo collision+reg 10x λω 9.3 λv 1.8 (free) | tmp/gpuq/logs_r1003demo_R10x_w93_v18_free.out · done/r1003demo_R10x_w93_v18_free | 11-13 01:47 |
| q_r1003demo_R10x_w93_v60_oc (gpuq, GPU 3) | R1003 demo collision+reg 10x λω 9.3 λv 6.0 (oc) | tmp/gpuq/logs_r1003demo_R10x_w93_v60_oc.out · done/r1003demo_R10x_w93_v60_oc | 11-13 01:49 |
| q_r1003demo_R10x_w93_v60_free (gpuq, GPU 2) | R1003 demo collision+reg 10x λω 9.3 λv 6.0 (free) | tmp/gpuq/logs_r1003demo_R10x_w93_v60_free.out · done/r1003demo_R10x_w93_v60_free | 11-13 01:51 |
| q_r1003demo_R10x_w310_v60_oc (gpuq, GPU 1) | R1003 demo collision+reg 10x λω 31.0 λv 6.0 (oc) | tmp/gpuq/logs_r1003demo_R10x_w310_v60_oc.out · done/r1003demo_R10x_w310_v60_oc | 11-13 01:53 |
| q_r1003demo_R10x_w310_v60_free (gpuq, GPU 1) | R1003 demo collision+reg 10x λω 31.0 λv 6.0 (free) | tmp/gpuq/logs_r1003demo_R10x_w310_v60_free.out · done/r1003demo_R10x_w310_v60_free | 11-13 01:55 |
| q_r1002_inv_tru_vlm_th_2 (gpuq, GPU 1) | R1002 SiF visible TrackHold_tru_r1002 조각 2/3 | tmp/gpuq/logs_r1002_inv_tru_vlm_th_2.out · done/r1002_inv_tru_vlm_th_2 | 11-13 01:57 |
| q_r1003demo_R10x_w93_v60_free_r2 (gpuq, GPU 2) | R1003 demo collision+reg 10x λω 9.3 λv 6.0 (free) | tmp/gpuq/logs_r1003demo_R10x_w93_v60_free_r2.out · done/r1003demo_R10x_w93_v60_free_r2 | 11-13 01:59 |
| q_r1003demo_R10x_w930_v180_oc (gpuq, GPU 1) | R1003 demo collision+reg 10x λω 93.0 λv 18.0 (oc) | tmp/gpuq/logs_r1003demo_R10x_w930_v180_oc.out · done/r1003demo_R10x_w930_v180_oc | 11-13 02:01 |
| q_r1003demo_R10x_w3100_v600_oc (gpuq, GPU 3) | R1003 demo collision+reg 10x λω 310.0 λv 60.0 (oc) | tmp/gpuq/logs_r1003demo_R10x_w3100_v600_oc.out · done/r1003demo_R10x_w3100_v600_oc | 11-13 02:04 |
| q_r1003demo_R10x_w930_v600_oc (gpuq, GPU 2) | R1003 demo collision+reg 10x λω 93.0 λv 60.0 (oc) | tmp/gpuq/logs_r1003demo_R10x_w930_v600_oc.out · done/r1003demo_R10x_w930_v600_oc | 11-13 02:06 |
| q_r1002_ttag_tru_th (gpuq, GPU 1) | R1002 TRUMANS TrackHold CLaTr-Tag | tmp/gpuq/logs_r1002_ttag_tru_th.out · done/r1002_ttag_tru_th | 11-13 02:08 |
| q_r1003demo_warp_3664cef8 (gpuq, GPU 0) | R1003 demo depth warp dynpose_3664cef8-72e3-4a61-836f-c8e3078faba7_2 | tmp/gpuq/logs_r1003demo_warp_3664cef8.out · done/r1003demo_warp_3664cef8 | 11-13 02:10 |
| q_r1003demo_warp_39e75ac7 (gpuq, GPU 0) | R1003 demo depth warp dynpose_39e75ac7-4ae9-45ff-8144-b8b1f41a8c7b_4 | tmp/gpuq/logs_r1003demo_warp_39e75ac7.out · done/r1003demo_warp_39e75ac7 | 11-13 02:12 |
| q_r1003demo_warp_dcd2c751 (gpuq, GPU 0) | R1003 demo depth warp dynpose_dcd2c751-3228-4fcf-bfaa-9bebebf7191f_0 | tmp/gpuq/logs_r1003demo_warp_dcd2c751.out · done/r1003demo_warp_dcd2c751 | 11-13 02:14 |
| q_cs_prep2 (gpuq, GPU 0) | CineScene prep 재시도 (recon 누락 18 장면만 retries 2 → 된 영상만 sam3·dynmask·geocalib·graph, 빠진 장면 work/missing.tsv) → cs_vlm 등록 | tmp/gpuq/logs_cs_prep2.out · done/cs_prep2 | 11-13 02:36 |
| q_r1002_trubank_s2 (gpuq, GPU 1) | R1002 TRUMANS VLM+fit bank shard 2/4 | tmp/gpuq/logs_r1002_trubank_s2.out · done/r1002_trubank_s2 | 11-13 02:48 |
| q_r1002_trubank_s3 (gpuq, GPU 2) | R1002 TRUMANS VLM+fit bank shard 3/4 | tmp/gpuq/logs_r1002_trubank_s3.out · done/r1002_trubank_s3 | 11-13 02:50 |
| q_r1002_v6score_vlmlf (gpuq, GPU 3) | R1002 v6 VLM+fitting 채점 | tmp/gpuq/logs_r1002_v6score_vlmlf.out · done/r1002_v6score_vlmlf | 11-13 02:52 |
| q_r1002_inv_vlm_lf_0 (gpuq, GPU 3) | R1002 SiF visible VLMFit_r1002 조각 0/3 | tmp/gpuq/logs_r1002_inv_vlm_lf_0.out · done/r1002_inv_vlm_lf_0 | 11-13 02:54 |
| q_r1002_inv_vlm_lf_1 (gpuq, GPU 2) | R1002 SiF visible VLMFit_r1002 조각 1/3 | tmp/gpuq/logs_r1002_inv_vlm_lf_1.out · done/r1002_inv_vlm_lf_1 | 11-13 02:56 |
| q_r1002_inv_vlm_lf_2 (gpuq, GPU 2) | R1002 SiF visible VLMFit_r1002 조각 2/3 | tmp/gpuq/logs_r1002_inv_vlm_lf_2.out · done/r1002_inv_vlm_lf_2 | 11-13 02:58 |
| q_r1002_v6tag_vlmlf_b (gpuq, GPU 2) | R1002 v6 VLM+fitting CLaTr-Tag 재시도 (OOM) | tmp/gpuq/logs_r1002_v6tag_vlmlf_b.out · done/r1002_v6tag_vlmlf_b | 11-13 03:55 |
| q_r1002_inv_vlm_lf_2b (gpuq, GPU 2) | R1002 SiF visible VLMFit_r1002 조각 2/3 재시도 (OOM) | tmp/gpuq/logs_r1002_inv_vlm_lf_2b.out · done/r1002_inv_vlm_lf_2b | 11-13 03:57 |
| q_r998_relab_gdv_ref (gpuq, GPU 3) | R998 ReCam x600 새 라벨: GenDoP 영상 CS ep50 (구판) · GT · Static 을 새 문장으로 재추론·채점 → x600 표 병합 | tmp/gpuq/logs_r998_relab_gdv_ref.out · done/r998_relab_gdv_ref | 11-13 03:59 |
| q_cs_vlm (gpuq, GPU 2) | CineScene VLM 단계 (Qwen3-VL 서버 cs1vlm · desc·corpus·recap·subject·relab(relabel2)·check·vlmcap(relab)·tag) → 서버 내림 → cs_sota 등록 | tmp/gpuq/logs_cs_vlm.out · done/cs_vlm | 11-13 05:08 |
| q_r1002_tscore_trulf (gpuq, GPU 2) | R1002 TRUMANS VLM+fitting 채점 | tmp/gpuq/logs_r1002_tscore_trulf.out · done/r1002_tscore_trulf | 11-13 06:00 |
| q_r1002_inv_tru_vlm_lf_0 (gpuq, GPU 3) | R1002 SiF visible VLMFit_tru_r1002 조각 0/3 | tmp/gpuq/logs_r1002_inv_tru_vlm_lf_0.out · done/r1002_inv_tru_vlm_lf_0 | 11-13 06:02 |
| q_r1002_inv_tru_vlm_lf_1 (gpuq, GPU 1) | R1002 SiF visible VLMFit_tru_r1002 조각 1/3 | tmp/gpuq/logs_r1002_inv_tru_vlm_lf_1.out · done/r1002_inv_tru_vlm_lf_1 | 11-13 06:04 |
| q_r1002_inv_tru_vlm_lf_2 (gpuq, GPU 2) | R1002 SiF visible VLMFit_tru_r1002 조각 2/3 | tmp/gpuq/logs_r1002_inv_tru_vlm_lf_2.out · done/r1002_inv_tru_vlm_lf_2 | 11-13 06:06 |
| q_cs_sota (gpuq, GPU 0) | CineScene dense·molmo2 → Ours·ref (→ inview job ours·static·gt) → etrel (→ inview) → gdrel (→ inview) → score·tagclatr → cs_table 등록 | tmp/gpuq/logs_cs_sota.out · done/cs_sota | 11-13 06:43 |
| q_cs_sota2 (gpuq, GPU 1) | (molmo2 free=relabel aim 수정 뒤 재시도) CineScene dense·molmo2 → Ours·ref (→ inview job ours·static·gt) → etrel (→ inview) → gdrel (→ inview) → score·tagclatr → cs_table 등록 | tmp/gpuq/logs_cs_sota2.out · done/cs_sota2 | 11-13 08:40 |
| q_r1002_rc_vlm (gpuq, GPU 2) | R1002 ReCam x600 VLM preset (2fps) | tmp/gpuq/logs_r1002_rc_vlm.out · done/r1002_rc_vlm | 11-13 08:42 |
| q_r1002_rc_score_th (gpuq, GPU 3) | R1002 ReCam TrackHold 채점 | tmp/gpuq/logs_r1002_rc_score_th.out · done/r1002_rc_score_th | 11-13 08:44 |
| q_r1002_rc_inv_rc_vlm_th_0 (gpuq, GPU 3) | R1002 SiF visible TrackHold_rc_r1002 조각 0/2 | tmp/gpuq/logs_r1002_rc_inv_rc_vlm_th_0.out · done/r1002_rc_inv_rc_vlm_th_0 | 11-13 08:46 |
| q_r1002_rc_inv_rc_vlm_th_1 (gpuq, GPU 3) | R1002 SiF visible TrackHold_rc_r1002 조각 1/2 | tmp/gpuq/logs_r1002_rc_inv_rc_vlm_th_1.out · done/r1002_rc_inv_rc_vlm_th_1 | 11-13 08:48 |
| q_r1002_rc_score_lf (gpuq, GPU 2) | R1002 ReCam VLM+fitting 채점 | tmp/gpuq/logs_r1002_rc_score_lf.out · done/r1002_rc_score_lf | 11-13 08:50 |
| q_etss300_v6_infer (gpuq, GPU 2) | E.T. A+OBB ss300 v6 test 6027 추론 (prepare_et_d200 --scene_scale) | tmp/gpuq/logs_etss300_v6_infer.out · done/etss300_v6_infer | 11-13 08:52 |
| q_etss300_v6_score (gpuq, GPU 3) | etss300 v6 채점 (r878 clatr·esdf · box_sif · tagclatr) | tmp/gpuq/logs_etss300_v6_score.out · done/etss300_v6_score | 11-13 08:54 |
| q_etss300_v6_inv_0 (gpuq, GPU 3) | etss300 v6 SiF visible 조각 0/3 | tmp/gpuq/logs_etss300_v6_inv_0.out · done/etss300_v6_inv_0 | 11-13 08:56 |
| q_etss300_v6_inv_1 (gpuq, GPU 1) | etss300 v6 SiF visible 조각 1/3 | tmp/gpuq/logs_etss300_v6_inv_1.out · done/etss300_v6_inv_1 | 11-13 08:58 |
| q_etss300_v6_inv_2 (gpuq, GPU 2) | etss300 v6 SiF visible 조각 2/3 | tmp/gpuq/logs_etss300_v6_inv_2.out · done/etss300_v6_inv_2 | 11-13 09:00 |
| q_etss300_v6_table (gpuq, GPU 0) | etss300 v6 행 · symlink 정리 | tmp/gpuq/logs_etss300_v6_table.out · done/etss300_v6_table | 11-13 09:02 |
| q_etss300_tru_infer (gpuq, GPU 0) | E.T. A+OBB ss300 TRUMANS truall 추론 (test_valid = trackh01) | tmp/gpuq/logs_etss300_tru_infer.out · done/etss300_tru_infer | 11-13 09:04 |
| q_etss300_tru_score (gpuq, GPU 0) | etss300 TRUMANS 채점 (r878 esdf+mesh coll · box_sif) | tmp/gpuq/logs_etss300_tru_score.out · done/etss300_tru_score | 11-13 09:06 |
| q_etss300_tru_meshsif (gpuq, GPU 0) | etss300 TRUMANS mesh SiF (rate·frac·visible) | tmp/gpuq/logs_etss300_tru_meshsif.out · done/etss300_tru_meshsif | 11-13 09:08 |
| q_etss300_tru_clatr (gpuq, GPU 0) | etss300 TRUMANS CLaTr ptworld rescore · CLaTr-Tag | tmp/gpuq/logs_etss300_tru_clatr.out · done/etss300_tru_clatr | 11-13 09:10 |
| q_etss300_tru_inv_0 (gpuq, GPU 0) | etss300 TRUMANS SiF visible 조각 0/3 | tmp/gpuq/logs_etss300_tru_inv_0.out · done/etss300_tru_inv_0 | 11-13 09:12 |
| q_etss300_tru_inv_1 (gpuq, GPU 0) | etss300 TRUMANS SiF visible 조각 1/3 | tmp/gpuq/logs_etss300_tru_inv_1.out · done/etss300_tru_inv_1 | 11-13 09:14 |
| q_etss300_tru_inv_2 (gpuq, GPU 0) | etss300 TRUMANS SiF visible 조각 2/3 | tmp/gpuq/logs_etss300_tru_inv_2.out · done/etss300_tru_inv_2 | 11-13 09:16 |
| q_cs_first49_x600_inv_ours_s42_0 (gpuq, GPU 0) | CineScene SiF visible ours_s42 조각 0/2 | tmp/gpuq/logs_cs_first49_x600_inv_ours_s42_0.out · done/cs_first49_x600_inv_ours_s42_0 | 11-13 09:18 |
| q_cs_first49_x600_inv_ours_s42_1 (gpuq, GPU 0) | CineScene SiF visible ours_s42 조각 1/2 | tmp/gpuq/logs_cs_first49_x600_inv_ours_s42_1.out · done/cs_first49_x600_inv_ours_s42_1 | 11-13 09:20 |
| q_cs_first49_x600_inv_static_0 (gpuq, GPU 3) | CineScene SiF visible static 조각 0/2 | tmp/gpuq/logs_cs_first49_x600_inv_static_0.out · done/cs_first49_x600_inv_static_0 | 11-13 09:22 |
| q_cs_first49_x600_inv_static_1 (gpuq, GPU 2) | CineScene SiF visible static 조각 1/2 | tmp/gpuq/logs_cs_first49_x600_inv_static_1.out · done/cs_first49_x600_inv_static_1 | 11-13 09:25 |
| q_cs_first49_x600_inv_gt_0 (gpuq, GPU 1) | CineScene SiF visible gt 조각 0/2 | tmp/gpuq/logs_cs_first49_x600_inv_gt_0.out · done/cs_first49_x600_inv_gt_0 | 11-13 09:27 |
| q_cs_first49_x600_inv_gt_1 (gpuq, GPU 2) | CineScene SiF visible gt 조각 1/2 | tmp/gpuq/logs_cs_first49_x600_inv_gt_1.out · done/cs_first49_x600_inv_gt_1 | 11-13 09:29 |
| q_etss300_tru_table (gpuq, GPU 1) | etss300 TRUMANS 행 · symlink 정리 | tmp/gpuq/logs_etss300_tru_table.out · done/etss300_tru_table | 11-13 09:31 |
| q_cs_first49_x600_inv_etrel_tag_0 (gpuq, GPU 1) | CineScene SiF visible etrel_tag 조각 0/2 | tmp/gpuq/logs_cs_first49_x600_inv_etrel_tag_0.out · done/cs_first49_x600_inv_etrel_tag_0 | 11-13 09:33 |
| q_cs_first49_x600_inv_etrel_tag_1 (gpuq, GPU 2) | CineScene SiF visible etrel_tag 조각 1/2 | tmp/gpuq/logs_cs_first49_x600_inv_etrel_tag_1.out · done/cs_first49_x600_inv_etrel_tag_1 | 11-13 09:35 |
| q_etss300_rc_table (gpuq, GPU 2) | etss300 rc 행 · symlink 정리 | tmp/gpuq/logs_etss300_rc_table.out · done/etss300_rc_table | 11-13 09:37 |
| q_etss300_cs_table (gpuq, GPU 2) | etss300 cs 행 · symlink 정리 | tmp/gpuq/logs_etss300_cs_table.out · done/etss300_cs_table | 11-13 09:39 |
| q_etss300_rc_infer (gpuq, GPU 3) | E.T. A+OBB ss300 rc x600 추론 (sotagap _et_infer + ÷S/×S, oc_relab) | tmp/gpuq/logs_etss300_rc_infer.out · done/etss300_rc_infer | 11-13 09:49 |
| q_etss300_rc_score (gpuq, GPU 1) | etss300 rc 채점 (clatr · esdf · box_sif oc_relab · tagclatr) | tmp/gpuq/logs_etss300_rc_score.out · done/etss300_rc_score | 11-13 09:51 |
| q_etss300_rc_inv_0 (gpuq, GPU 1) | etss300 rc SiF visible 조각 0/2 | tmp/gpuq/logs_etss300_rc_inv_0.out · done/etss300_rc_inv_0 | 11-13 09:53 |
| q_etss300_rc_inv_1 (gpuq, GPU 3) | etss300 rc SiF visible 조각 1/2 | tmp/gpuq/logs_etss300_rc_inv_1.out · done/etss300_rc_inv_1 | 11-13 09:55 |
| q_etss300_cs_infer (gpuq, GPU 3) | E.T. A+OBB ss300 cs x600 추론 (sotagap _et_infer + ÷S/×S, oc_relab) · cs_sota2 대기 | tmp/gpuq/logs_etss300_cs_infer.out · done/etss300_cs_infer | 11-13 09:57 |
| q_etss300_cs_score (gpuq, GPU 3) | etss300 cs 채점 (clatr · esdf · box_sif oc_relab · tagclatr) | tmp/gpuq/logs_etss300_cs_score.out · done/etss300_cs_score | 11-13 09:59 |
| q_cs_first49_x600_inv_gdrel_tag_0 (gpuq, GPU 3) | CineScene SiF visible gdrel_tag 조각 0/2 | tmp/gpuq/logs_cs_first49_x600_inv_gdrel_tag_0.out · done/cs_first49_x600_inv_gdrel_tag_0 | 11-13 10:01 |
| q_cs_first49_x600_inv_gdrel_tag_1 (gpuq, GPU 1) | CineScene SiF visible gdrel_tag 조각 1/2 | tmp/gpuq/logs_cs_first49_x600_inv_gdrel_tag_1.out · done/cs_first49_x600_inv_gdrel_tag_1 | 11-13 10:03 |
| q_etss300_cs_inv_0 (gpuq, GPU 2) | etss300 cs SiF visible 조각 0/2 | tmp/gpuq/logs_etss300_cs_inv_0.out · done/etss300_cs_inv_0 | 11-13 10:05 |
| q_etss300_cs_inv_1 (gpuq, GPU 2) | etss300 cs SiF visible 조각 1/2 | tmp/gpuq/logs_etss300_cs_inv_1.out · done/etss300_cs_inv_1 | 11-13 10:07 |
| q_r1002_rc_inv_rc_vlm_lf_0 (gpuq, GPU 2) | R1002 SiF visible VLMFit_rc_r1002 조각 0/2 | tmp/gpuq/logs_r1002_rc_inv_rc_vlm_lf_0.out · done/r1002_rc_inv_rc_vlm_lf_0 | 11-13 10:09 |
| q_r1002_rc_inv_rc_vlm_lf_1 (gpuq, GPU 2) | R1002 SiF visible VLMFit_rc_r1002 조각 1/2 | tmp/gpuq/logs_r1002_rc_inv_rc_vlm_lf_1.out · done/r1002_rc_inv_rc_vlm_lf_1 | 11-13 10:11 |
| q_r1002_rc_scene_th (gpuq, GPU 3) | R1002 ReCam th scene esdf (eval_data 경로 수정 재실행) | tmp/gpuq/logs_r1002_rc_scene_th.out · done/r1002_rc_scene_th | 11-13 10:13 |
| q_cs_table (gpuq, GPU 1) | CineScene inview 조각 대기 → 병합 → 표 (results/<날짜>_recam_cs_first49_x600) | tmp/gpuq/logs_cs_table.out · done/cs_table | 11-13 10:15 |
| q_r1002_rc_scene_lf (gpuq, GPU 3) | R1002 ReCam lf scene esdf (eval_data 경로 수정 재실행) | tmp/gpuq/logs_r1002_rc_scene_lf.out · done/r1002_rc_scene_lf | 11-13 10:17 |
| q_r1002_rc_inv_rc_vlm_th_0_b (gpuq, GPU 1) | R1002 SiF visible TrackHold_rc_r1002 조각 0/2 | tmp/gpuq/logs_r1002_rc_inv_rc_vlm_th_0_b.out · done/r1002_rc_inv_rc_vlm_th_0_b | 11-13 10:19 |
| q_r1002_rc_inv_rc_vlm_th_1_b (gpuq, GPU 3) | R1002 SiF visible TrackHold_rc_r1002 조각 1/2 | tmp/gpuq/logs_r1002_rc_inv_rc_vlm_th_1_b.out · done/r1002_rc_inv_rc_vlm_th_1_b | 11-13 10:21 |
| q_r1002_rc_tag_th (gpuq, GPU 2) | R1002 ReCam th CLaTr-Tag (tag 폴더 경로 수정 재실행) | tmp/gpuq/logs_r1002_rc_tag_th.out · done/r1002_rc_tag_th | 11-13 10:23 |
| q_r1002_rc_tag_lf (gpuq, GPU 3) | R1002 ReCam lf CLaTr-Tag (tag 폴더 경로 수정 재실행) | tmp/gpuq/logs_r1002_rc_tag_lf.out · done/r1002_rc_tag_lf | 11-13 10:25 |
| q_r1002_cs_score_th (gpuq, GPU 3) | R1002 CineScene TrackHold 채점 | tmp/gpuq/logs_r1002_cs_score_th.out · done/r1002_cs_score_th | 11-13 10:27 |
| q_r1002_cs_inv_cs_vlm_th_0 (gpuq, GPU 3) | R1002 SiF visible TrackHold_cs_r1002 조각 0/2 | tmp/gpuq/logs_r1002_cs_inv_cs_vlm_th_0.out · done/r1002_cs_inv_cs_vlm_th_0 | 11-13 10:29 |
| q_r1002_cs_inv_cs_vlm_th_1 (gpuq, GPU 1) | R1002 SiF visible TrackHold_cs_r1002 조각 1/2 | tmp/gpuq/logs_r1002_cs_inv_cs_vlm_th_1.out · done/r1002_cs_inv_cs_vlm_th_1 | 11-13 10:31 |
| q_cs_first49_x600_inv_ours_s42_1 (gpuq, GPU 2) | CineScene SiF visible ours_s42 조각 1/2 | tmp/gpuq/logs_cs_first49_x600_inv_ours_s42_1.out · done/cs_first49_x600_inv_ours_s42_1 | 11-13 10:38 |
| q_cs_first49_x600_inv_gt_1 (gpuq, GPU 2) | CineScene SiF visible gt 조각 1/2 | tmp/gpuq/logs_cs_first49_x600_inv_gt_1.out · done/cs_first49_x600_inv_gt_1 | 11-13 10:40 |
| q_etss300_rc_infer (gpuq, GPU 0) | E.T. A+OBB ss300 rc x600 추론 (sotagap _et_infer + ÷S/×S, oc_relab) | tmp/gpuq/logs_etss300_rc_infer.out · done/etss300_rc_infer | 11-13 10:42 |
| q_etss300_rc_score (gpuq, GPU 3) | etss300 rc 채점 (clatr · esdf · box_sif oc_relab · tagclatr) | tmp/gpuq/logs_etss300_rc_score.out · done/etss300_rc_score | 11-13 10:44 |
| q_etss300_rc_inv_0 (gpuq, GPU 1) | etss300 rc SiF visible 조각 0/2 | tmp/gpuq/logs_etss300_rc_inv_0.out · done/etss300_rc_inv_0 | 11-13 10:46 |
| q_etss300_rc_inv_1 (gpuq, GPU 2) | etss300 rc SiF visible 조각 1/2 | tmp/gpuq/logs_etss300_rc_inv_1.out · done/etss300_rc_inv_1 | 11-13 10:48 |
| q_etss300_rc_table (gpuq, GPU 3) | etss300 rc 행 · symlink 정리 | tmp/gpuq/logs_etss300_rc_table.out · done/etss300_rc_table | 11-13 10:50 |
| q_cs_table (gpuq, GPU 3) | CineScene inview 조각 대기 → 병합 → 표 (results/<날짜>_recam_cs_first49_x600) | tmp/gpuq/logs_cs_table.out · done/cs_table | 11-13 10:52 |
| q_gdv54_v6_infer (gpuq, GPU 3) | GenDoP 영상 ss ep50 (train54 last) v6 test 6027 추론 (scale 토큰 log10 · adapter --scene_scale) | tmp/gpuq/logs_gdv54_v6_infer.out · done/gdv54_v6_infer | 11-13 10:54 |
| q_gdv54_v6_score (gpuq, GPU 3) | gdv54 v6 채점 (r878 clatr·esdf · box_sif · tagclatr gdv54_v6) | tmp/gpuq/logs_gdv54_v6_score.out · done/gdv54_v6_score | 11-13 10:56 |
| q_etss300_tru_clatr (gpuq, GPU 3) | etss300 TRUMANS CLaTr ptworld rescore · CLaTr-Tag | tmp/gpuq/logs_etss300_tru_clatr.out · done/etss300_tru_clatr | 11-13 10:58 |
| q_etss300_tru_inv_1 (gpuq, GPU 3) | etss300 TRUMANS SiF visible 조각 1/3 | tmp/gpuq/logs_etss300_tru_inv_1.out · done/etss300_tru_inv_1 | 11-13 11:00 |
| q_etss300_tru_table (gpuq, GPU 3) | etss300 TRUMANS 행 · symlink 정리 | tmp/gpuq/logs_etss300_tru_table.out · done/etss300_tru_table | 11-13 11:02 |
| q_gdv54_v6_inv_0 (gpuq, GPU 3) | gdv54 v6 SiF visible 조각 0/3 | tmp/gpuq/logs_gdv54_v6_inv_0.out · done/gdv54_v6_inv_0 | 11-13 11:04 |
| q_gdv54_v6_inv_1 (gpuq, GPU 3) | gdv54 v6 SiF visible 조각 1/3 | tmp/gpuq/logs_gdv54_v6_inv_1.out · done/gdv54_v6_inv_1 | 11-13 11:06 |
| q_r1002_cs_vlm (gpuq, GPU 1) | R1002 CineScene x600 VLM preset (2fps) | tmp/gpuq/logs_r1002_cs_vlm.out · done/r1002_cs_vlm | 11-13 11:08 |
| q_gdv54_v6_inv_2 (gpuq, GPU 2) | gdv54 v6 SiF visible 조각 2/3 | tmp/gpuq/logs_gdv54_v6_inv_2.out · done/gdv54_v6_inv_2 | 11-13 11:10 |
| q_gdv54_v6_table (gpuq, GPU 2) | gdv54 v6 행 · symlink 정리 | tmp/gpuq/logs_gdv54_v6_table.out · done/gdv54_v6_table | 11-13 11:12 |
| q_gdv54_tru_infer (gpuq, GPU 2) | GenDoP 영상 ss ep50 TRUMANS trackh01 10914 추론 (ref Ours truall, scene_scale) | tmp/gpuq/logs_gdv54_tru_infer.out · done/gdv54_tru_infer | 11-13 11:14 |
| q_gdv54_tru_score (gpuq, GPU 1) | gdv54 TRUMANS 채점 (r878 esdf+mesh coll · box_sif) | tmp/gpuq/logs_gdv54_tru_score.out · done/gdv54_tru_score | 11-13 11:16 |
| q_r1002_cs_score_lf (gpuq, GPU 1) | R1002 CineScene VLM+fitting 채점 | tmp/gpuq/logs_r1002_cs_score_lf.out · done/r1002_cs_score_lf | 11-13 11:18 |
| q_r1002_cs_inv_cs_vlm_lf_0 (gpuq, GPU 1) | R1002 SiF visible VLMFit_cs_r1002 조각 0/2 | tmp/gpuq/logs_r1002_cs_inv_cs_vlm_lf_0.out · done/r1002_cs_inv_cs_vlm_lf_0 | 11-13 11:20 |
| q_r1002_cs_inv_cs_vlm_lf_1 (gpuq, GPU 2) | R1002 SiF visible VLMFit_cs_r1002 조각 1/2 | tmp/gpuq/logs_r1002_cs_inv_cs_vlm_lf_1.out · done/r1002_cs_inv_cs_vlm_lf_1 | 11-13 11:22 |
| q_gdv54_tru_meshsif (gpuq, GPU 0) | gdv54 TRUMANS mesh SiF | tmp/gpuq/logs_gdv54_tru_meshsif.out · done/gdv54_tru_meshsif | 11-13 11:24 |
| q_gdv54_tru_clatr (gpuq, GPU 0) | gdv54 TRUMANS CLaTr ptworld rescore · CLaTr-Tag (tru_gdv54) | tmp/gpuq/logs_gdv54_tru_clatr.out · done/gdv54_tru_clatr | 11-13 11:26 |
| q_gdv54_tru_inv_0 (gpuq, GPU 0) | gdv54 TRUMANS SiF visible 조각 0/3 | tmp/gpuq/logs_gdv54_tru_inv_0.out · done/gdv54_tru_inv_0 | 11-13 11:28 |
| q_etss300_tru_inv_0 (gpuq, GPU 3) | etss300 TRUMANS SiF visible 조각 0/3 | tmp/gpuq/logs_etss300_tru_inv_0.out · done/etss300_tru_inv_0 | 11-13 11:29 |
| q_etss300_tru_table (gpuq, GPU 0) | etss300 TRUMANS 행 · symlink 정리 | tmp/gpuq/logs_etss300_tru_table.out · done/etss300_tru_table | 11-13 11:31 |
| q_etss300_cs_table (gpuq, GPU 1) | etss300 cs 행 · symlink 정리 | tmp/gpuq/logs_etss300_cs_table.out · done/etss300_cs_table | 11-13 11:33 |
| q_gdv54_tru_table (gpuq, GPU 2) | gdv54 TRUMANS 행 · symlink 정리 | tmp/gpuq/logs_gdv54_tru_table.out · done/gdv54_tru_table | 11-13 11:35 |
| q_etss300_tru_inv_2 (gpuq, GPU 1) | etss300 TRUMANS SiF visible 조각 2/3 | tmp/gpuq/logs_etss300_tru_inv_2.out · done/etss300_tru_inv_2 | 11-13 11:37 |
| q_gdv54_rc_score (gpuq, GPU 0) | gdv54 rc 채점 (clatr · esdf · box_sif oc_relab · tagclatr rc) | tmp/gpuq/logs_gdv54_rc_score.out · done/gdv54_rc_score | 11-13 11:39 |
| q_gdv54_rc_table (gpuq, GPU 0) | gdv54 rc 행 · symlink 정리 | tmp/gpuq/logs_gdv54_rc_table.out · done/gdv54_rc_table | 11-13 11:41 |
| q_gdv54_cs_table (gpuq, GPU 2) | gdv54 cs 행 · symlink 정리 | tmp/gpuq/logs_gdv54_cs_table.out · done/gdv54_cs_table | 11-13 11:43 |
| q_gdv54_cs_score (gpuq, GPU 0) | gdv54 cs 채점 (clatr · esdf · box_sif oc_relab · tagclatr cs) | tmp/gpuq/logs_gdv54_cs_score.out · done/gdv54_cs_score | 11-13 11:45 |
| q_etss300_cs_inv_1 (gpuq, GPU 0) | etss300 cs SiF visible 조각 1/2 | tmp/gpuq/logs_etss300_cs_inv_1.out · done/etss300_cs_inv_1 | 11-13 11:49 |
| q_gdv54_rc_infer (gpuq, GPU 1) | GenDoP 영상 ss ep50 rc x600 추론 (scene_scale) | tmp/gpuq/logs_gdv54_rc_infer.out · done/gdv54_rc_infer | 11-13 11:51 |
| q_gdv54_tru_inv_1 (gpuq, GPU 2) | gdv54 TRUMANS SiF visible 조각 1/3 | tmp/gpuq/logs_gdv54_tru_inv_1.out · done/gdv54_tru_inv_1 | 11-13 11:53 |
| q_r1002_cs_score_lf_b (gpuq, GPU 1) | R1002 CineScene VLM+fitting 채점 재실행 (CLATR 상수 오타) | tmp/gpuq/logs_r1002_cs_score_lf_b.out · done/r1002_cs_score_lf_b | 11-13 11:57 |
| q_gdv54_cs_infer (gpuq, GPU 1) | GenDoP 영상 ss ep50 cs x600 추론 (scene_scale) · CLIP 캐시 새로 (depth raw) | tmp/gpuq/logs_gdv54_cs_infer.out · done/gdv54_cs_infer | 11-13 11:59 |
| q_gdv54_tru_inv_2 (gpuq, GPU 0) | gdv54 TRUMANS SiF visible 조각 2/3 | tmp/gpuq/logs_gdv54_tru_inv_2.out · done/gdv54_tru_inv_2 | 11-13 12:09 |
| q_gdv54_v6_table (gpuq, GPU 3) | gdv54 v6 행 · symlink 정리 | tmp/gpuq/logs_gdv54_v6_table.out · done/gdv54_v6_table | 11-13 12:12 |
| q_gdv54_v6_table (gpuq, GPU 3) | gdv54 v6 행 · symlink 정리 | tmp/gpuq/logs_gdv54_v6_table.out · done/gdv54_v6_table | 11-13 12:14 |
| q_r1002m_v6_score_pm2 (gpuq, GPU 3) | R1002 v6 VLM+MathPreset pm2 채점 | tmp/gpuq/logs_r1002m_v6_score_pm2.out · done/r1002m_v6_score_pm2 | 11-13 12:16 |
| q_r1002m_v6_inv_vlm_pm2_0 (gpuq, GPU 1) | R1002 SiF visible PresetMath2_vlm 조각 0/3 | tmp/gpuq/logs_r1002m_v6_inv_vlm_pm2_0.out · done/r1002m_v6_inv_vlm_pm2_0 | 11-13 12:18 |
| q_r1002m_v6_inv_vlm_pm2_1 (gpuq, GPU 2) | R1002 SiF visible PresetMath2_vlm 조각 1/3 | tmp/gpuq/logs_r1002m_v6_inv_vlm_pm2_1.out · done/r1002m_v6_inv_vlm_pm2_1 | 11-13 12:20 |
| q_gdv54_v6_table (gpuq, GPU 3) | gdv54 v6 행 · symlink 정리 | tmp/gpuq/logs_gdv54_v6_table.out · done/gdv54_v6_table | 11-13 12:22 |
| q_r1002m_v6_inv_vlm_pm2_2 (gpuq, GPU 0) | R1002 SiF visible PresetMath2_vlm 조각 2/3 | tmp/gpuq/logs_r1002m_v6_inv_vlm_pm2_2.out · done/r1002m_v6_inv_vlm_pm2_2 | 11-13 12:24 |
| q_r1002m_v6_score_pm3 (gpuq, GPU 3) | R1002 v6 VLM+MathPreset pm3 채점 | tmp/gpuq/logs_r1002m_v6_score_pm3.out · done/r1002m_v6_score_pm3 | 11-13 12:26 |
| q_gdv54_v6_table (gpuq, GPU 1) | gdv54 v6 행 · symlink 정리 | tmp/gpuq/logs_gdv54_v6_table.out · done/gdv54_v6_table | 11-13 12:38 |
| q_r1002m_v6_score_pm3s (gpuq, GPU 3) | R1002 v6 VLM+MathPreset (ss) 채점 | tmp/gpuq/logs_r1002m_v6_score_pm3s.out · done/r1002m_v6_score_pm3s | 11-13 12:54 |
| q_etss300_tru_table (gpuq, GPU 2) | etss300 TRUMANS 행 · symlink 정리 | tmp/gpuq/logs_etss300_tru_table.out · done/etss300_tru_table | 11-13 12:56 |
| q_r1002m_v6_inv_vlm_pm3s_0 (gpuq, GPU 1) | R1002 SiF visible PresetMath3ss_vlm 조각 0/3 | tmp/gpuq/logs_r1002m_v6_inv_vlm_pm3s_0.out · done/r1002m_v6_inv_vlm_pm3s_0 | 11-13 12:58 |
| q_gdv54_v6_score (gpuq, GPU 3) | gdv54 v6 채점 (r878 clatr·esdf · box_sif · tagclatr gdv54_v6) | tmp/gpuq/logs_gdv54_v6_score.out · done/gdv54_v6_score | 11-13 13:15 |
| q_cs600_etss300_cs_table (gpuq, GPU 2) | [600 재실행] etss300 cs 행 · symlink 정리 | tmp/gpuq/logs_cs600_etss300_cs_table.out · done/cs600_etss300_cs_table | 11-13 13:19 |
| q_cs600_gdv54_cs_table (gpuq, GPU 3) | [600 재실행] gdv54 cs 행 · symlink 정리 | tmp/gpuq/logs_cs600_gdv54_cs_table.out · done/cs600_gdv54_cs_table | 11-13 13:26 |
| reserve GPU 1 (gpuq 제외) | 시간 측정 (fitting·생성·guidance) 용 — 측정 끝나면 tmp/gpuq/reserve 삭제 | tmp/gpuq/reserve | 11-13 13:26 |
| q_cs600_table (gpuq, GPU 3) | CineScene 600 inview 조각 대기 → 병합 → 표 (results/<날짜>_recam_cs_first49_x600_n600) | tmp/gpuq/logs_cs600_table.out · done/cs600_table | 11-13 13:30 |
| q_r1002m_v6_inv_vlm_pm3s_1 (gpuq, GPU 2) | R1002 SiF visible PresetMath3ss_vlm 조각 1/3 | tmp/gpuq/logs_r1002m_v6_inv_vlm_pm3s_1.out · done/r1002m_v6_inv_vlm_pm3s_1 | 11-13 13:32 |
| q_cs600_etss300_cs_infer (gpuq, GPU 3) | [600 재실행] E.T. A+OBB ss300 cs x600 추론 (sotagap _et_infer + ÷S/×S, oc_relab) · cs_sota2 대기 | tmp/gpuq/logs_cs600_etss300_cs_infer.out · done/cs600_etss300_cs_infer | 11-13 13:36 |
| q_r1002m_v6_inv_vlm_pm3s_2 (gpuq, GPU 3) | R1002 SiF visible PresetMath3ss_vlm 조각 2/3 | tmp/gpuq/logs_r1002m_v6_inv_vlm_pm3s_2.out · done/r1002m_v6_inv_vlm_pm3s_2 | 11-13 13:38 |
| q_gdv54_tru_table (gpuq, GPU 3) | gdv54 TRUMANS 행 · symlink 정리 | tmp/gpuq/logs_gdv54_tru_table.out · done/gdv54_tru_table | 11-13 13:50 |
| q_camsteer_srccam_table (gpuq, GPU 2) | Source camera v6 행 csv | tmp/gpuq/logs_camsteer_srccam_table.out · done/camsteer_srccam_table | 11-13 13:52 |
| q_r1002m_tru_score_pm3s (gpuq, GPU 2) | R1002 TRUMANS VLM+MathPreset 채점 | tmp/gpuq/logs_r1002m_tru_score_pm3s.out · done/r1002m_tru_score_pm3s | 11-13 13:57 |
| q_camsteer_srccam_score (gpuq, GPU 2) | Source camera v6 전량 r878 채점 (clatr v6vlm · traj · esdf) | tmp/gpuq/logs_camsteer_srccam_score.out · done/camsteer_srccam_score | 11-13 13:59 |
| q_r1002m_tru_inv_tru_vlm_pm3s_0 (gpuq, GPU 5) | R1002 SiF visible PresetMath3ss_vlm_tru 조각 0/3 | tmp/gpuq/logs_r1002m_tru_inv_tru_vlm_pm3s_0.out · done/r1002m_tru_inv_tru_vlm_pm3s_0 | 11-13 14:08 |
| q_r1002m_tru_inv_tru_vlm_pm3s_1 (gpuq, GPU 4) | R1002 SiF visible PresetMath3ss_vlm_tru 조각 1/3 | tmp/gpuq/logs_r1002m_tru_inv_tru_vlm_pm3s_1.out · done/r1002m_tru_inv_tru_vlm_pm3s_1 | 11-13 14:08 |
| q_camsteer_srccam_tag (gpuq, GPU 5) | Source camera v6 전량 CLaTr-Tag | tmp/gpuq/logs_camsteer_srccam_tag.out · done/camsteer_srccam_tag | 11-13 14:11 |
| q_cs600_etss300_cs_score (gpuq, GPU 4) | [600 재실행] etss300 cs 채점 (clatr · esdf · box_sif oc_relab · tagclatr) | tmp/gpuq/logs_cs600_etss300_cs_score.out · done/cs600_etss300_cs_score | 11-13 14:13 |
| q_cs600_gdv54_cs_infer (gpuq, GPU 2) | [600 재실행] GenDoP 영상 ss ep50 cs x600 추론 (scene_scale) · CLIP 캐시 새로 (depth raw) | tmp/gpuq/logs_cs600_gdv54_cs_infer.out · done/cs600_gdv54_cs_infer | 11-13 14:17 |
| q_r1002m_rc_score_pm3s (gpuq, GPU 0) | R1002 rc VLM+MathPreset 채점 | tmp/gpuq/logs_r1002m_rc_score_pm3s.out · done/r1002m_rc_score_pm3s | 11-13 14:19 |
| q_cs600_gdv54_cs_score (gpuq, GPU 5) | [600 재실행] gdv54 cs 채점 (clatr · esdf · box_sif oc_relab · tagclatr cs) | tmp/gpuq/logs_cs600_gdv54_cs_score.out · done/cs600_gdv54_cs_score | 11-13 14:21 |
| q_r1002m_tru_inv_tru_vlm_pm3s_2 (gpuq, GPU 2) | R1002 SiF visible PresetMath3ss_vlm_tru 조각 2/3 | tmp/gpuq/logs_r1002m_tru_inv_tru_vlm_pm3s_2.out · done/r1002m_tru_inv_tru_vlm_pm3s_2 | 11-13 14:29 |
| q_r1002m_v6_inv_vlm_pm2_2 (gpuq, GPU 5) | R1002 SiF visible PresetMath2_vlm 조각 2/3 | tmp/gpuq/logs_r1002m_v6_inv_vlm_pm2_2.out · done/r1002m_v6_inv_vlm_pm2_2 | 11-13 14:31 |
| q_r1002m_rc_inv_rc_vlm_pm3s_0 (gpuq, GPU 4) | R1002 SiF visible PresetMath3ss_vlm_rc 조각 0/2 | tmp/gpuq/logs_r1002m_rc_inv_rc_vlm_pm3s_0.out · done/r1002m_rc_inv_rc_vlm_pm3s_0 | 11-13 14:33 |
| q_r1002m_rc_inv_rc_vlm_pm3s_1 (gpuq, GPU 3) | R1002 SiF visible PresetMath3ss_vlm_rc 조각 1/2 | tmp/gpuq/logs_r1002m_rc_inv_rc_vlm_pm3s_1.out · done/r1002m_rc_inv_rc_vlm_pm3s_1 | 11-13 14:35 |
| q_gdv54_tru_clatr (gpuq, GPU 0) | gdv54 TRUMANS CLaTr ptworld rescore · CLaTr-Tag (tru_gdv54) | tmp/gpuq/logs_gdv54_tru_clatr.out · done/gdv54_tru_clatr | 11-13 14:37 |
| q_x05_rc_score (gpuq, GPU 0) | scale05 rc CLaTr·ESDF·boxSiF | tmp/gpuq/logs_x05_rc_score.out · done/x05_rc_score | 11-13 14:39 |
| q_x05_rc_tag (gpuq, GPU 2) | scale05 rc CLaTr_tag | tmp/gpuq/logs_x05_rc_tag.out · done/x05_rc_tag | 11-13 14:41 |
| q_x05_cs_score (gpuq, GPU 0) | scale05 cs CLaTr·ESDF·boxSiF | tmp/gpuq/logs_x05_cs_score.out · done/x05_cs_score | 11-13 14:43 |
| q_x05_cs_tag (gpuq, GPU 2) | scale05 cs CLaTr_tag | tmp/gpuq/logs_x05_cs_tag.out · done/x05_cs_tag | 11-13 14:45 |
| q_camsteer_srccam_inv_0 (gpuq, GPU 0) | Source camera v6 SiF visible 조각 0/3 | tmp/gpuq/logs_camsteer_srccam_inv_0.out · done/camsteer_srccam_inv_0 | 11-13 14:48 |
| q_r1002m_rc_score_pm3 (gpuq, GPU 2) | R1002 ReCam VLM+MathPreset (혼합판) 채점 | tmp/gpuq/logs_r1002m_rc_score_pm3.out · done/r1002m_rc_score_pm3 | 11-13 14:50 |
| q_r1002m_rc_inv_rc_vlm_pm3_0 (gpuq, GPU 3) | R1002 SiF visible PresetMath3_vlm_rc 조각 0/2 | tmp/gpuq/logs_r1002m_rc_inv_rc_vlm_pm3_0.out · done/r1002m_rc_inv_rc_vlm_pm3_0 | 11-13 14:52 |
| q_gj3_combine_v6 (gpuq, GPU 2) | GJ3 v6 합치기 + SiF visible 조각 등록 | tmp/gpuq/logs_gj3_combine_v6.out · done/gj3_combine_v6 | 11-13 14:54 |
| q_gj3_combine_tru (gpuq, GPU 2) | GJ3 tru 합치기 + SiF visible 조각 등록 | tmp/gpuq/logs_gj3_combine_tru.out · done/gj3_combine_tru | 11-13 14:56 |
| q_r1002m_rc_inv_rc_vlm_pm3_1 (gpuq, GPU 2) | R1002 SiF visible PresetMath3_vlm_rc 조각 1/2 | tmp/gpuq/logs_r1002m_rc_inv_rc_vlm_pm3_1.out · done/r1002m_rc_inv_rc_vlm_pm3_1 | 11-13 15:18 |
| q_gj3_score_v6 (gpuq, GPU 3) | GJ3 v6 채점 | tmp/gpuq/logs_gj3_score_v6.out · done/gj3_score_v6 | 11-13 15:20 |
| q_gj3_table_v6 (gpuq, GPU 4) | GJ3 v6 표 → results/20261113_guidance_j3_official | tmp/gpuq/logs_gj3_table_v6.out · done/gj3_table_v6 | 11-13 15:22 |
| q_gj3_table_tru (gpuq, GPU 4) | GJ3 tru 표 → results/20261113_guidance_j3_official | tmp/gpuq/logs_gj3_table_tru.out · done/gj3_table_tru | 11-13 15:24 |
| q_gj3_unlink (gpuq, GPU 4) | GJ3 채점 symlink 정리 (표 둘 다 끝난 뒤) | tmp/gpuq/logs_gj3_unlink.out · done/gj3_unlink | 11-13 15:26 |
| q_ms5_et_rel_s0_infer_score (gpuq, GPU 4) | ms5 et_rel s0 추론+채점 | tmp/gpuq/logs_ms5_et_rel_s0_infer_score.out · done/ms5_et_rel_s0_infer_score | 11-13 15:28 |
| q_gj3_infer_v6_oc_s0 (gpuq, GPU 3) | GJ3 J3 생성 v6 oc s0 | tmp/gpuq/logs_gj3_infer_v6_oc_s0.out · done/gj3_infer_v6_oc_s0 | 11-13 15:30 |
| q_ms5_et_rel_s1_infer_score (gpuq, GPU 4) | ms5 et_rel s1 추론+채점 | tmp/gpuq/logs_ms5_et_rel_s1_infer_score.out · done/ms5_et_rel_s1_infer_score | 11-13 15:32 |
| q_ms5_collide (gpuq, GPU 4) | ms5 Ours seed 별 충돌 목록 | tmp/gpuq/logs_ms5_collide.out · done/ms5_collide | 11-13 15:34 |
| q_ms5_final (gpuq, GPU 4) | ms5 diversity·표·symlink 정리 | tmp/gpuq/logs_ms5_final.out · done/ms5_final | 11-13 15:36 |
| q_gdv54_v6_table (gpuq, GPU 5) | gdv54 v6 행 · symlink 정리 | tmp/gpuq/logs_gdv54_v6_table.out · done/gdv54_v6_table | 11-13 15:38 |
| q_gj3_infer_v6_oc_s1 (gpuq, GPU 2) | GJ3 J3 생성 v6 oc s1 | tmp/gpuq/logs_gj3_infer_v6_oc_s1.out · done/gj3_infer_v6_oc_s1 | 11-13 15:42 |
| q_gj3_infer_v6_oc_s2 (gpuq, GPU 5) | GJ3 J3 생성 v6 oc s2 | tmp/gpuq/logs_gj3_infer_v6_oc_s2.out · done/gj3_infer_v6_oc_s2 | 11-13 15:44 |
| q_gj3_infer_v6_oc_s3 (gpuq, GPU 4) | GJ3 J3 생성 v6 oc s3 | tmp/gpuq/logs_gj3_infer_v6_oc_s3.out · done/gj3_infer_v6_oc_s3 | 11-13 15:46 |
| q_ms5_et_rel_s2_infer_score (gpuq, GPU 3) | ms5 et_rel s2 추론+채점 | tmp/gpuq/logs_ms5_et_rel_s2_infer_score.out · done/ms5_et_rel_s2_infer_score | 11-13 15:49 |
| q_gj3_infer_v6_free_s0 (gpuq, GPU 3) | GJ3 J3 생성 v6 free s0 | tmp/gpuq/logs_gj3_infer_v6_free_s0.out · done/gj3_infer_v6_free_s0 | 11-13 15:51 |
| q_ms5_et_rel_s3_infer_score (gpuq, GPU 5) | ms5 et_rel s3 추론+채점 | tmp/gpuq/logs_ms5_et_rel_s3_infer_score.out · done/ms5_et_rel_s3_infer_score | 11-13 15:57 |
| q_r1002m_ms_v6_vlm_b (gpuq, GPU 1) | R1002 목록 밖 재질의 (v6·TRU) + v6 VLM seed 5회 (rules1·temp 기본·재질의 2) | tmp/gpuq/logs_r1002m_ms_v6_vlm_b.out · done/r1002m_ms_v6_vlm_b | 11-13 16:01 |
| q_gj3_infer_v6_free_s1 (gpuq, GPU 2) | GJ3 J3 생성 v6 free s1 | tmp/gpuq/logs_gj3_infer_v6_free_s1.out · done/gj3_infer_v6_free_s1 | 11-13 16:03 |
| q_gj3_infer_v6_free_s2 (gpuq, GPU 5) | GJ3 J3 생성 v6 free s2 | tmp/gpuq/logs_gj3_infer_v6_free_s2.out · done/gj3_infer_v6_free_s2 | 11-13 16:05 |
| q_gj3_infer_v6_free_s3 (gpuq, GPU 4) | GJ3 J3 생성 v6 free s3 | tmp/gpuq/logs_gj3_infer_v6_free_s3.out · done/gj3_infer_v6_free_s3 | 11-13 16:07 |
| q_camsteer_cmp_clatr_0 (gpuq, GPU 4) | camsteer 비교 CLaTr·tag 조각 0/4 (3 arm, all500+coll) | tmp/gpuq/logs_camsteer_cmp_clatr_0.out · done/camsteer_cmp_clatr_0 | 11-13 16:09 |
| q_gj3_infer_tru_oc_s0 (gpuq, GPU 3) | GJ3 J3 생성 tru oc s0 | tmp/gpuq/logs_gj3_infer_tru_oc_s0.out · done/gj3_infer_tru_oc_s0 | 11-13 16:11 |
| q_camsteer_cmp_clatr_1 (gpuq, GPU 3) | camsteer 비교 CLaTr·tag 조각 1/4 (3 arm, all500+coll) | tmp/gpuq/logs_camsteer_cmp_clatr_1.out · done/camsteer_cmp_clatr_1 | 11-13 16:13 |
| q_camsteer_iso_latent_score (gpuq, GPU 3) | camsteer iso: latent 5·8·12·20x combine·merge·채점·표 (sub212) | tmp/gpuq/logs_camsteer_iso_latent_score.out · done/camsteer_iso_latent_score | 11-13 16:19 |
| q_camsteer_cmp_clatr_2 (gpuq, GPU 3) | camsteer 비교 CLaTr·tag 조각 2/4 (3 arm, all500+coll) | tmp/gpuq/logs_camsteer_cmp_clatr_2.out · done/camsteer_cmp_clatr_2 | 11-13 16:21 |
| vlmbench (GPU 1 예약) | VLM preset 선택 시간 측정 (동시성 1/8/32) — r1002m_ms_v6_vlm_b 끝나면 시작, 끝나면 reserve 자동 해제 | tmp/timing/vlm/serve.out · vlm_timing.json | 11-13 16:21 |
| q_gj3_infer_tru_oc_s1 (gpuq, GPU 2) | GJ3 J3 생성 tru oc s1 | tmp/gpuq/logs_gj3_infer_tru_oc_s1.out · done/gj3_infer_tru_oc_s1 | 11-13 16:23 |
| q_gdv54_v6_inv_0 (gpuq, GPU 5) | gdv54 v6 SiF visible 조각 0/3 | tmp/gpuq/logs_gdv54_v6_inv_0.out · done/gdv54_v6_inv_0 | 11-13 16:25 |
| q_gdv54_v6_inv_1 (gpuq, GPU 4) | gdv54 v6 SiF visible 조각 1/3 | tmp/gpuq/logs_gdv54_v6_inv_1.out · done/gdv54_v6_inv_1 | 11-13 16:27 |
| q_camsteer_cmp_clatr_3 (gpuq, GPU 3) | camsteer 비교 CLaTr·tag 조각 3/4 (3 arm, all500+coll) | tmp/gpuq/logs_camsteer_cmp_clatr_3.out · done/camsteer_cmp_clatr_3 | 11-13 16:29 |
| q_gj3_score_tru (gpuq, GPU 3) | GJ3 tru 채점 | tmp/gpuq/logs_gj3_score_tru.out · done/gj3_score_tru | 11-13 16:31 |
| q_camsteer_cmp_clatr_0b (gpuq, GPU 2) | camsteer 비교 CLaTr·tag 조각 0/4 (3 arm, all500+coll) (재시도: GPU 단언 0~5 로) | tmp/gpuq/logs_camsteer_cmp_clatr_0b.out · done/camsteer_cmp_clatr_0b | 11-13 16:33 |
| q_camsteer_cmp_clatr_rest (gpuq, GPU 2) | camsteer 비교 C50x4 r1f1 et_rel·gd_rel·srccam CLaTr·tag | tmp/gpuq/logs_camsteer_cmp_clatr_rest.out · done/camsteer_cmp_clatr_rest | 11-13 16:35 |
| q_ms5_et_ss300_s0_infer_score (gpuq, GPU 4) | ms5 et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5_et_ss300_s0_infer_score.out · done/ms5_et_ss300_s0_infer_score | 11-13 16:37 |
| q_ms5_et_ss300_s1_infer_score (gpuq, GPU 5) | ms5 et_ss300 s1 추론+채점 | tmp/gpuq/logs_ms5_et_ss300_s1_infer_score.out · done/ms5_et_ss300_s1_infer_score | 11-13 16:39 |
| q_etss300_tru_inv_0 (gpuq, GPU 3) | etss300 TRUMANS SiF visible 조각 0/3 | tmp/gpuq/logs_etss300_tru_inv_0.out · done/etss300_tru_inv_0 | 11-13 16:44 |
| q_gdv54_rc_inv_0 (gpuq, GPU 2) | gdv54 rc SiF visible 조각 0/2 | tmp/gpuq/logs_gdv54_rc_inv_0.out · done/gdv54_rc_inv_0 | 11-13 16:46 |
| q_camsteer_iso_clatr_cam (gpuq, GPU 4) | camsteer iso 카메라 공간 선택 설정 CLaTr·tag (9 arm) | tmp/gpuq/logs_camsteer_iso_clatr_cam.out · done/camsteer_iso_clatr_cam | 11-13 16:48 |
| q_ms5_et_ss300_s2_infer_score (gpuq, GPU 5) | ms5 et_ss300 s2 추론+채점 | tmp/gpuq/logs_ms5_et_ss300_s2_infer_score.out · done/ms5_et_ss300_s2_infer_score | 11-13 16:50 |
| q_ms5_et_ss300_s3_infer_score (gpuq, GPU 3) | ms5 et_ss300 s3 추론+채점 | tmp/gpuq/logs_ms5_et_ss300_s3_infer_score.out · done/ms5_et_ss300_s3_infer_score | 11-13 16:52 |
| q_camsteer_iso_latent_5x (gpuq, GPU 0) | camsteer iso: Ours latent J3 one-step 5x (sub212 oc+free) | tmp/gpuq/logs_camsteer_iso_latent_5x.out · done/camsteer_iso_latent_5x | 11-13 16:54 |
| q_camsteer_srccam_table (gpuq, GPU 4) | Source camera v6 행 csv | tmp/gpuq/logs_camsteer_srccam_table.out · done/camsteer_srccam_table | 11-13 16:56 |
| q_gdv54_rc_inv_1 (gpuq, GPU 4) | gdv54 rc SiF visible 조각 1/2 | tmp/gpuq/logs_gdv54_rc_inv_1.out · done/gdv54_rc_inv_1 | 11-13 16:58 |
| q_ms5_gd_rel_s42_p0 (gpuq, GPU 2) | ms5 gd_rel s42 추론 조각 0/4 | tmp/gpuq/logs_ms5_gd_rel_s42_p0.out · done/ms5_gd_rel_s42_p0 | 11-13 17:00 |
| q_ms5_gd_rel_s42_p1 (gpuq, GPU 3) | ms5 gd_rel s42 추론 조각 1/4 | tmp/gpuq/logs_ms5_gd_rel_s42_p1.out · done/ms5_gd_rel_s42_p1 | 11-13 17:04 |
| q_r1002m_v6c_score_pm3 (gpuq, GPU 2) | R1002 v6 VLM+MathPreset 혼합판 채점 (재질의 반영) | tmp/gpuq/logs_r1002m_v6c_score_pm3.out · done/r1002m_v6c_score_pm3 | 11-13 17:06 |
| q_ms5_gd_rel_s42_p2 (gpuq, GPU 5) | ms5 gd_rel s42 추론 조각 2/4 | tmp/gpuq/logs_ms5_gd_rel_s42_p2.out · done/ms5_gd_rel_s42_p2 | 11-13 17:08 |
| q_ms5_gd_rel_s42_p3 (gpuq, GPU 5) | ms5 gd_rel s42 추론 조각 3/4 | tmp/gpuq/logs_ms5_gd_rel_s42_p3.out · done/ms5_gd_rel_s42_p3 | 11-13 17:10 |
| q_camsteer_iso_latent_8x (gpuq, GPU 0) | camsteer iso: Ours latent J3 one-step 8x (sub212 oc+free) | tmp/gpuq/logs_camsteer_iso_latent_8x.out · done/camsteer_iso_latent_8x | 11-13 17:12 |
| q_ms5_gd_rel_s1_p0 (gpuq, GPU 2) | ms5 gd_rel s1 추론 조각 0/4 | tmp/gpuq/logs_ms5_gd_rel_s1_p0.out · done/ms5_gd_rel_s1_p0 | 11-13 17:14 |
| q_r1002m_v6c_inv_vlm_pm3_0 (gpuq, GPU 2) | R1002 SiF visible PresetMath3_vlm 조각 0/3 | tmp/gpuq/logs_r1002m_v6c_inv_vlm_pm3_0.out · done/r1002m_v6c_inv_vlm_pm3_0 | 11-13 17:16 |
| q_r1002m_v6c_inv_vlm_pm3_1 (gpuq, GPU 4) | R1002 SiF visible PresetMath3_vlm 조각 1/3 | tmp/gpuq/logs_r1002m_v6c_inv_vlm_pm3_1.out · done/r1002m_v6c_inv_vlm_pm3_1 | 11-13 17:18 |
| q_r1002m_v6c_inv_vlm_pm3_2 (gpuq, GPU 5) | R1002 SiF visible PresetMath3_vlm 조각 2/3 | tmp/gpuq/logs_r1002m_v6c_inv_vlm_pm3_2.out · done/r1002m_v6c_inv_vlm_pm3_2 | 11-13 17:20 |
| q_gdv54_cs_inv_0 (gpuq, GPU 0) | gdv54 cs SiF visible 조각 0/2 | tmp/gpuq/logs_gdv54_cs_inv_0.out · done/gdv54_cs_inv_0 | 11-13 17:23 |
| q_gdv54_cs_inv_1 (gpuq, GPU 3) | gdv54 cs SiF visible 조각 1/2 | tmp/gpuq/logs_gdv54_cs_inv_1.out · done/gdv54_cs_inv_1 | 11-13 17:25 |
| q_ms5_gd_rel_s1_p1 (gpuq, GPU 5) | ms5 gd_rel s1 추론 조각 1/4 | tmp/gpuq/logs_ms5_gd_rel_s1_p1.out · done/ms5_gd_rel_s1_p1 | 11-13 17:27 |
| q_ms5_gd_rel_s1_p2 (gpuq, GPU 2) | ms5 gd_rel s1 추론 조각 2/4 | tmp/gpuq/logs_ms5_gd_rel_s1_p2.out · done/ms5_gd_rel_s1_p2 | 11-13 17:29 |
| q_ms5_gd_rel_s1_p3 (gpuq, GPU 4) | ms5 gd_rel s1 추론 조각 3/4 | tmp/gpuq/logs_ms5_gd_rel_s1_p3.out · done/ms5_gd_rel_s1_p3 | 11-13 17:35 |
| q_gdv54_v6_tag2 (gpuq, GPU 4) | gdv54 v6 CLaTr-Tag 재실행 (13:28 tagclatr 산출 json 없음) → 행 표 | tmp/gpuq/logs_gdv54_v6_tag2.out · done/gdv54_v6_tag2 | 11-13 17:39 |
| q_cs600_gdv54_cs_inv_0 (gpuq, GPU 5) | [600 재실행] gdv54 cs SiF visible 조각 0/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_0.out · done/cs600_gdv54_cs_inv_0 | 11-13 17:41 |
| q_cs600_gdv54_cs_inv_1 (gpuq, GPU 2) | [600 재실행] gdv54 cs SiF visible 조각 1/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_1.out · done/cs600_gdv54_cs_inv_1 | 11-13 17:43 |
| q_ms5_gd_rel_s2_p0 (gpuq, GPU 5) | ms5 gd_rel s2 추론 조각 0/4 | tmp/gpuq/logs_ms5_gd_rel_s2_p0.out · done/ms5_gd_rel_s2_p0 | 11-13 17:45 |
| q_ms5_gd_rel_s2_p1 (gpuq, GPU 4) | ms5 gd_rel s2 추론 조각 1/4 | tmp/gpuq/logs_ms5_gd_rel_s2_p1.out · done/ms5_gd_rel_s2_p1 | 11-13 17:47 |
| q_ms5_gd_rel_s2_p2 (gpuq, GPU 4) | ms5 gd_rel s2 추론 조각 2/4 | tmp/gpuq/logs_ms5_gd_rel_s2_p2.out · done/ms5_gd_rel_s2_p2 | 11-13 17:49 |
| q_r1002m_bankfix2_nd (gpuq, GPU 3) | R1002 VLM+fit 실패 세그 재fit (nd) | tmp/gpuq/logs_r1002m_bankfix2_nd.out · done/r1002m_bankfix2_nd | 11-13 17:55 |
| q_r1002m_bankfix2_v5 (gpuq, GPU 3) | R1002 VLM+fit 실패 세그 재fit (v5) | tmp/gpuq/logs_r1002m_bankfix2_v5.out · done/r1002m_bankfix2_v5 | 11-13 17:57 |
| q_r1002m_bankfix2_tru (gpuq, GPU 3) | R1002 VLM+fit 실패 세그 재fit (tru) | tmp/gpuq/logs_r1002m_bankfix2_tru.out · done/r1002m_bankfix2_tru | 11-13 17:59 |
| q_r1002m_truc_score_pm3 (gpuq, GPU 5) | R1002 TRUMANS VLM+MathPreset 혼합판 채점 | tmp/gpuq/logs_r1002m_truc_score_pm3.out · done/r1002m_truc_score_pm3 | 11-13 18:01 |
| q_r1002m_truc_inv_tru_vlm_pm3_0 (gpuq, GPU 5) | R1002 SiF visible PresetMath3_vlm_tru 조각 0/3 | tmp/gpuq/logs_r1002m_truc_inv_tru_vlm_pm3_0.out · done/r1002m_truc_inv_tru_vlm_pm3_0 | 11-13 18:03 |
| q_r1002m_truc_inv_tru_vlm_pm3_1 (gpuq, GPU 3) | R1002 SiF visible PresetMath3_vlm_tru 조각 1/3 | tmp/gpuq/logs_r1002m_truc_inv_tru_vlm_pm3_1.out · done/r1002m_truc_inv_tru_vlm_pm3_1 | 11-13 18:05 |
| q_r1002m_truc_inv_tru_vlm_pm3_2 (gpuq, GPU 2) | R1002 SiF visible PresetMath3_vlm_tru 조각 2/3 | tmp/gpuq/logs_r1002m_truc_inv_tru_vlm_pm3_2.out · done/r1002m_truc_inv_tru_vlm_pm3_2 | 11-13 18:07 |
| q_gj3_infer_tru_oc_s2 (gpuq, GPU 4) | GJ3 J3 생성 tru oc s2 | tmp/gpuq/logs_gj3_infer_tru_oc_s2.out · done/gj3_infer_tru_oc_s2 | 11-13 18:09 |
| q_gj3_infer_tru_oc_s3 (gpuq, GPU 4) | GJ3 J3 생성 tru oc s3 | tmp/gpuq/logs_gj3_infer_tru_oc_s3.out · done/gj3_infer_tru_oc_s3 | 11-13 18:11 |
| q_ms5_gd_rel_s2_p3 (gpuq, GPU 0) | ms5 gd_rel s2 추론 조각 3/4 | tmp/gpuq/logs_ms5_gd_rel_s2_p3.out · done/ms5_gd_rel_s2_p3 | 11-13 18:14 |
| q_ms5_gd_rel_s3_p0 (gpuq, GPU 2) | ms5 gd_rel s3 추론 조각 0/4 | tmp/gpuq/logs_ms5_gd_rel_s3_p0.out · done/ms5_gd_rel_s3_p0 | 11-13 18:16 |
| q_ms5_gd_rel_s3_p1 (gpuq, GPU 5) | ms5 gd_rel s3 추론 조각 1/4 | tmp/gpuq/logs_ms5_gd_rel_s3_p1.out · done/ms5_gd_rel_s3_p1 | 11-13 18:18 |
| q_ms5_gd_rel_s3_p2 (gpuq, GPU 3) | ms5 gd_rel s3 추론 조각 2/4 | tmp/gpuq/logs_ms5_gd_rel_s3_p2.out · done/ms5_gd_rel_s3_p2 | 11-13 18:22 |
| q_ms5_gd_rel_s3_p3 (gpuq, GPU 5) | ms5 gd_rel s3 추론 조각 3/4 | tmp/gpuq/logs_ms5_gd_rel_s3_p3.out · done/ms5_gd_rel_s3_p3 | 11-13 18:24 |
| q_ms5_ours_s42_score (gpuq, GPU 3) | ms5 ours s42 (기존) 채점 | tmp/gpuq/logs_ms5_ours_s42_score.out · done/ms5_ours_s42_score | 11-13 18:26 |
| q_gj3_infer_tru_oc_s4 (gpuq, GPU 2) | GJ3 J3 생성 tru oc s4 | tmp/gpuq/logs_gj3_infer_tru_oc_s4.out · done/gj3_infer_tru_oc_s4 | 11-13 18:28 |
| q_ms5_gdv54_s42_p0 (gpuq, GPU 5) | ms5 gdv54 s42 추론 조각 0/3 | tmp/gpuq/logs_ms5_gdv54_s42_p0.out · done/ms5_gdv54_s42_p0 | 11-13 18:30 |
| q_ms5_gdv54_s42_p1 (gpuq, GPU 4) | ms5 gdv54 s42 추론 조각 1/3 | tmp/gpuq/logs_ms5_gdv54_s42_p1.out · done/ms5_gdv54_s42_p1 | 11-13 18:32 |
| q_ms5_gdv54_s42_p2 (gpuq, GPU 3) | ms5 gdv54 s42 추론 조각 2/3 | tmp/gpuq/logs_ms5_gdv54_s42_p2.out · done/ms5_gdv54_s42_p2 | 11-13 18:34 |
| q_ms5_ours_s0_merge_score (gpuq, GPU 0) | ms5 ours s0 merge+채점 | tmp/gpuq/logs_ms5_ours_s0_merge_score.out · done/ms5_ours_s0_merge_score | 11-13 18:36 |
| q_ms5_ours_s1_merge_score (gpuq, GPU 5) | ms5 ours s1 merge+채점 | tmp/gpuq/logs_ms5_ours_s1_merge_score.out · done/ms5_ours_s1_merge_score | 11-13 18:40 |
| q_gj3_infer_tru_oc_s5 (gpuq, GPU 4) | GJ3 J3 생성 tru oc s5 | tmp/gpuq/logs_gj3_infer_tru_oc_s5.out · done/gj3_infer_tru_oc_s5 | 11-13 18:44 |
| q_gj3_infer_tru_free_s0 (gpuq, GPU 4) | GJ3 J3 생성 tru free s0 | tmp/gpuq/logs_gj3_infer_tru_free_s0.out · done/gj3_infer_tru_free_s0 | 11-13 18:46 |
| q_ms5_gdv54_s1_p0 (gpuq, GPU 5) | ms5 gdv54 s1 추론 조각 0/3 | tmp/gpuq/logs_ms5_gdv54_s1_p0.out · done/ms5_gdv54_s1_p0 | 11-13 18:48 |
| q_gj3_infer_tru_free_s1 (gpuq, GPU 3) | GJ3 J3 생성 tru free s1 | tmp/gpuq/logs_gj3_infer_tru_free_s1.out · done/gj3_infer_tru_free_s1 | 11-13 18:50 |
| q_ms5_ours_s2_merge_score (gpuq, GPU 2) | ms5 ours s2 merge+채점 | tmp/gpuq/logs_ms5_ours_s2_merge_score.out · done/ms5_ours_s2_merge_score | 11-13 18:52 |
| q_ms5_ours_s3_merge_score (gpuq, GPU 0) | ms5 ours s3 merge+채점 | tmp/gpuq/logs_ms5_ours_s3_merge_score.out · done/ms5_ours_s3_merge_score | 11-13 18:56 |
| q_ms5_et_rel_s42_score (gpuq, GPU 5) | ms5 et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5_et_rel_s42_score.out · done/ms5_et_rel_s42_score | 11-13 19:00 |
| q_r1002m_truc_score_pm3_b (gpuq, GPU 5) | R1002 TRUMANS VLM+MathPreset 혼합판 채점 | tmp/gpuq/logs_r1002m_truc_score_pm3_b.out · done/r1002m_truc_score_pm3_b | 11-13 19:02 |
| q_r1002m_v6c_score_lf (gpuq, GPU 2) | R1002 v6 VLM+fitting 채점 (재질의·재fit 반영) | tmp/gpuq/logs_r1002m_v6c_score_lf.out · done/r1002m_v6c_score_lf | 11-13 19:04 |
| q_r1002m_v6c2_inv_vlm_lf_0 (gpuq, GPU 5) | R1002 SiF visible VLMFit_r1002 조각 0/3 | tmp/gpuq/logs_r1002m_v6c2_inv_vlm_lf_0.out · done/r1002m_v6c2_inv_vlm_lf_0 | 11-13 19:06 |
| q_r1002m_v6c2_inv_vlm_lf_1 (gpuq, GPU 4) | R1002 SiF visible VLMFit_r1002 조각 1/3 | tmp/gpuq/logs_r1002m_v6c2_inv_vlm_lf_1.out · done/r1002m_v6c2_inv_vlm_lf_1 | 11-13 19:08 |
| q_r1002m_v6c2_inv_vlm_lf_2 (gpuq, GPU 3) | R1002 SiF visible VLMFit_r1002 조각 2/3 | tmp/gpuq/logs_r1002m_v6c2_inv_vlm_lf_2.out · done/r1002m_v6c2_inv_vlm_lf_2 | 11-13 19:11 |
| q_r1002m_truc_score_lf (gpuq, GPU 2) | R1002 TRUMANS VLM+fitting 채점 (재질의·재fit 반영) | tmp/gpuq/logs_r1002m_truc_score_lf.out · done/r1002m_truc_score_lf | 11-13 19:13 |
| q_ms5_et_rel_s42_score_b (gpuq, GPU 3) | ms5 et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5_et_rel_s42_score_b.out · done/ms5_et_rel_s42_score_b | 11-13 19:15 |
| q_trugs_smoke_gt (gpuq, GPU 0) | trugs TRUMANS gt 행 smoke (40 세그, 전 단계) | tmp/gpuq/logs_trugs_smoke_gt.out · done/trugs_smoke_gt | 11-13 19:17 |
| q_trugs_smoke_src (gpuq, GPU 0) | trugs TRUMANS src 행 smoke (40 세그, 전 단계) | tmp/gpuq/logs_trugs_smoke_src.out · done/trugs_smoke_src | 11-13 19:19 |
| q_camsteer_n25_clatr_0 (gpuq, GPU 0) | camsteer C10·C25 CLaTr·tag 조각 0/8 | tmp/gpuq/logs_camsteer_n25_clatr_0.out · done/camsteer_n25_clatr_0 | 11-13 19:21 |
| q_camsteer_iso_latent_12x (gpuq, GPU 0) | camsteer iso: Ours latent J3 one-step 12x (sub212 oc+free) | tmp/gpuq/logs_camsteer_iso_latent_12x.out · done/camsteer_iso_latent_12x | 11-13 19:23 |
| q_trugs_gt_score (gpuq, GPU 2) | trugs TRUMANS gt 행 score | tmp/gpuq/logs_trugs_gt_score.out · done/trugs_gt_score | 11-13 19:25 |
| q_trugs_gt_meshsif (gpuq, GPU 2) | trugs TRUMANS gt 행 meshsif | tmp/gpuq/logs_trugs_gt_meshsif.out · done/trugs_gt_meshsif | 11-13 19:27 |
| q_trugs_gt_clatr (gpuq, GPU 5) | trugs TRUMANS gt 행 clatr | tmp/gpuq/logs_trugs_gt_clatr.out · done/trugs_gt_clatr | 11-13 19:29 |
| q_trugs_gt_inv_0 (gpuq, GPU 2) | trugs TRUMANS gt SiF visible 조각 0/4 | tmp/gpuq/logs_trugs_gt_inv_0.out · done/trugs_gt_inv_0 | 11-13 19:31 |
| q_gdv54_tru_inv_0 (gpuq, GPU 4) | gdv54 TRUMANS SiF visible 조각 0/3 | tmp/gpuq/logs_gdv54_tru_inv_0.out · done/gdv54_tru_inv_0 | 11-13 19:33 |
| q_gdv54_tru_inv_2 (gpuq, GPU 0) | gdv54 TRUMANS SiF visible 조각 2/3 | tmp/gpuq/logs_gdv54_tru_inv_2.out · done/gdv54_tru_inv_2 | 11-13 19:35 |
| q_trugs_gt_inv_1 (gpuq, GPU 3) | trugs TRUMANS gt SiF visible 조각 1/4 | tmp/gpuq/logs_trugs_gt_inv_1.out · done/trugs_gt_inv_1 | 11-13 19:37 |
| q_trugs_gt_table (gpuq, GPU 5) | trugs TRUMANS gt 행 표 · symlink 정리 | tmp/gpuq/logs_trugs_gt_table.out · done/trugs_gt_table | 11-13 19:39 |
| q_trugs_src_score (gpuq, GPU 5) | trugs TRUMANS src 행 score | tmp/gpuq/logs_trugs_src_score.out · done/trugs_src_score | 11-13 19:41 |
| q_trugs_src_table (gpuq, GPU 2) | trugs TRUMANS src 행 표 · symlink 정리 | tmp/gpuq/logs_trugs_src_table.out · done/trugs_src_table | 11-13 19:43 |
| q_trugs_src_meshsif (gpuq, GPU 2) | trugs TRUMANS src 행 meshsif | tmp/gpuq/logs_trugs_src_meshsif.out · done/trugs_src_meshsif | 11-13 19:45 |
| q_camsteer_n25_clatr_1 (gpuq, GPU 2) | camsteer C10·C25 CLaTr·tag 조각 1/8 | tmp/gpuq/logs_camsteer_n25_clatr_1.out · done/camsteer_n25_clatr_1 | 11-13 19:47 |
| q_camsteer_n25_clatr_2 (gpuq, GPU 5) | camsteer C10·C25 CLaTr·tag 조각 2/8 | tmp/gpuq/logs_camsteer_n25_clatr_2.out · done/camsteer_n25_clatr_2 | 11-13 19:49 |
| q_trugs_src_clatr (gpuq, GPU 2) | trugs TRUMANS src 행 clatr | tmp/gpuq/logs_trugs_src_clatr.out · done/trugs_src_clatr | 11-13 19:51 |
| q_camsteer_n25_clatr_3 (gpuq, GPU 5) | camsteer C10·C25 CLaTr·tag 조각 3/8 | tmp/gpuq/logs_camsteer_n25_clatr_3.out · done/camsteer_n25_clatr_3 | 11-13 19:54 |
| q_camsteer_iso_latent_20x (gpuq, GPU 0) | camsteer iso: Ours latent J3 one-step 20x (sub212 oc+free) | tmp/gpuq/logs_camsteer_iso_latent_20x.out · done/camsteer_iso_latent_20x | 11-13 19:56 |
| q_camsteer_n25_clatr_4 (gpuq, GPU 5) | camsteer C10·C25 CLaTr·tag 조각 4/8 | tmp/gpuq/logs_camsteer_n25_clatr_4.out · done/camsteer_n25_clatr_4 | 11-13 19:58 |
| q_camsteer_n25_clatr_5 (gpuq, GPU 5) | camsteer C10·C25 CLaTr·tag 조각 5/8 | tmp/gpuq/logs_camsteer_n25_clatr_5.out · done/camsteer_n25_clatr_5 | 11-13 20:00 |
| q_gdv54_tru_table (gpuq, GPU 3) | gdv54 TRUMANS 행 · symlink 정리 | tmp/gpuq/logs_gdv54_tru_table.out · done/gdv54_tru_table | 11-13 20:02 |
| q_camsteer_n25_clatr_6 (gpuq, GPU 2) | camsteer C10·C25 CLaTr·tag 조각 6/8 | tmp/gpuq/logs_camsteer_n25_clatr_6.out · done/camsteer_n25_clatr_6 | 11-13 20:04 |
| q_camsteer_n25_clatr_7 (gpuq, GPU 2) | camsteer C10·C25 CLaTr·tag 조각 7/8 | tmp/gpuq/logs_camsteer_n25_clatr_7.out · done/camsteer_n25_clatr_7 | 11-13 20:06 |
| q_trugs_gt_inv_2 (gpuq, GPU 5) | trugs TRUMANS gt SiF visible 조각 2/4 | tmp/gpuq/logs_trugs_gt_inv_2.out · done/trugs_gt_inv_2 | 11-13 20:08 |
| q_trugs_gt_inv_3 (gpuq, GPU 4) | trugs TRUMANS gt SiF visible 조각 3/4 | tmp/gpuq/logs_trugs_gt_inv_3.out · done/trugs_gt_inv_3 | 11-13 20:10 |
| q_trugs_src_inv_0 (gpuq, GPU 3) | trugs TRUMANS src SiF visible 조각 0/4 | tmp/gpuq/logs_trugs_src_inv_0.out · done/trugs_src_inv_0 | 11-13 20:12 |
| q_trugs_src_inv_1 (gpuq, GPU 0) | trugs TRUMANS src SiF visible 조각 1/4 | tmp/gpuq/logs_trugs_src_inv_1.out · done/trugs_src_inv_1 | 11-13 20:14 |
| q_camsteer_n25b_clatr_0 (gpuq, GPU 2) | camsteer Adam D10·D25 + et_rel C10 CLaTr·tag 조각 0/8 | tmp/gpuq/logs_camsteer_n25b_clatr_0.out · done/camsteer_n25b_clatr_0 | 11-13 20:16 |
| q_mpo_v6_score (gpuq, GPU 2) | MathPreset 혼합판 GT preset (oracle) v6 채점 (r878 clatr·esdf · box_sif · tag) | tmp/gpuq/logs_mpo_v6_score.out · done/mpo_v6_score | 11-13 20:18 |
| q_camsteer_n25b_clatr_1 (gpuq, GPU 5) | camsteer Adam D10·D25 + et_rel C10 CLaTr·tag 조각 1/8 | tmp/gpuq/logs_camsteer_n25b_clatr_1.out · done/camsteer_n25b_clatr_1 | 11-13 20:20 |
| q_camsteer_n25b_clatr_2 (gpuq, GPU 5) | camsteer Adam D10·D25 + et_rel C10 CLaTr·tag 조각 2/8 | tmp/gpuq/logs_camsteer_n25b_clatr_2.out · done/camsteer_n25b_clatr_2 | 11-13 20:25 |
| q_mpo_v6_inv_0 (gpuq, GPU 5) | MathPreset oracle SiF visible 조각 0/3 | tmp/gpuq/logs_mpo_v6_inv_0.out · done/mpo_v6_inv_0 | 11-13 20:29 |
| q_camsteer_n25b_clatr_3 (gpuq, GPU 4) | camsteer Adam D10·D25 + et_rel C10 CLaTr·tag 조각 3/8 | tmp/gpuq/logs_camsteer_n25b_clatr_3.out · done/camsteer_n25b_clatr_3 | 11-13 20:31 |
| q_camsteer_n25b_clatr_4 (gpuq, GPU 3) | camsteer Adam D10·D25 + et_rel C10 CLaTr·tag 조각 4/8 | tmp/gpuq/logs_camsteer_n25b_clatr_4.out · done/camsteer_n25b_clatr_4 | 11-13 20:33 |
| q_mpo_v6_inv_1 (gpuq, GPU 2) | MathPreset oracle SiF visible 조각 1/3 | tmp/gpuq/logs_mpo_v6_inv_1.out · done/mpo_v6_inv_1 | 11-13 20:35 |
| q_camsteer_n25b_clatr_5 (gpuq, GPU 2) | camsteer Adam D10·D25 + et_rel C10 CLaTr·tag 조각 5/8 | tmp/gpuq/logs_camsteer_n25b_clatr_5.out · done/camsteer_n25b_clatr_5 | 11-13 20:37 |
| viser_soap | :8089 soapbox track_orbit_right 6 궤적 (GT·Ours·E.T. A+OBB ss300·E.T. rel·GenDoP 영상 gdv54·GenDoP rel) | tmp/viser/viser_soap.log | 사용자 확인 후 끔 |
| q_camsteer_n25b_clatr_6 (gpuq, GPU 4) | camsteer Adam D10·D25 + et_rel C10 CLaTr·tag 조각 6/8 | tmp/gpuq/logs_camsteer_n25b_clatr_6.out · done/camsteer_n25b_clatr_6 | 11-13 20:39 |
| q_mpo_v6_inv_2 (gpuq, GPU 3) | MathPreset oracle SiF visible 조각 2/3 | tmp/gpuq/logs_mpo_v6_inv_2.out · done/mpo_v6_inv_2 | 11-13 20:45 |
| q_camsteer_n25b_clatr_7 (gpuq, GPU 4) | camsteer Adam D10·D25 + et_rel C10 CLaTr·tag 조각 7/8 | tmp/gpuq/logs_camsteer_n25b_clatr_7.out · done/camsteer_n25b_clatr_7 | 11-13 20:47 |
| q_kus_us_warp (gpuq, GPU 0) | keeper·userstudy newbase — userstudy 16 depth warp + 윤곽 (tmp/kus/run.py) | tmp/gpuq/logs_kus_us_warp.out · done/kus_us_warp | 11-13 20:49 |
| q_kus_keep_warp (gpuq, GPU 4) | keeper·userstudy newbase — keeper 12 depth warp + 윤곽 (tmp/kus/run.py) | tmp/gpuq/logs_kus_keep_warp.out · done/kus_keep_warp | 11-13 20:51 |
| q_kus_us_warp2 (gpuq, GPU 0) | keeper·userstudy newbase — userstudy 16 depth warp + 윤곽 재시도 (gdrel shim) | tmp/gpuq/logs_kus_us_warp2.out · done/kus_us_warp2 | 11-13 20:53 |
| q_camsteer_n25c_clatr_0 (gpuq, GPU 2) | camsteer et_rel C25·Adam CLaTr·tag 조각 0/4 | tmp/gpuq/logs_camsteer_n25c_clatr_0.out · done/camsteer_n25c_clatr_0 | 11-13 20:55 |
| q_camsteer_n25c_clatr_1 (gpuq, GPU 2) | camsteer et_rel C25·Adam CLaTr·tag 조각 1/4 | tmp/gpuq/logs_camsteer_n25c_clatr_1.out · done/camsteer_n25c_clatr_1 | 11-13 20:57 |
| q_camsteer_n25c_clatr_2 (gpuq, GPU 4) | camsteer et_rel C25·Adam CLaTr·tag 조각 2/4 | tmp/gpuq/logs_camsteer_n25c_clatr_2.out · done/camsteer_n25c_clatr_2 | 11-13 20:59 |
| q_camsteer_n25c_clatr_3 (gpuq, GPU 4) | camsteer et_rel C25·Adam CLaTr·tag 조각 3/4 | tmp/gpuq/logs_camsteer_n25c_clatr_3.out · done/camsteer_n25c_clatr_3 | 11-13 21:02 |
| q_camsteer_pm3_clatr_0 (gpuq, GPU 4) | camsteer pm3 (VLM+MathPreset) CLaTr·tag 조각 0/4 | tmp/gpuq/logs_camsteer_pm3_clatr_0.out · done/camsteer_pm3_clatr_0 | 11-13 21:04 |
| q_camsteer_pm3_clatr_1 (gpuq, GPU 2) | camsteer pm3 (VLM+MathPreset) CLaTr·tag 조각 1/4 | tmp/gpuq/logs_camsteer_pm3_clatr_1.out · done/camsteer_pm3_clatr_1 | 11-13 21:06 |
| q_trugs_src_inv_2 (gpuq, GPU 5) | trugs TRUMANS src SiF visible 조각 2/4 | tmp/gpuq/logs_trugs_src_inv_2.out · done/trugs_src_inv_2 | 11-13 21:08 |
| q_ms5_ours_s0_p0 (gpuq, GPU 4) | ms5 ours s0 추론 조각 0/3 | tmp/gpuq/logs_ms5_ours_s0_p0.out · done/ms5_ours_s0_p0 | 11-13 21:10 |
| q_trugs_src_inv_3 (gpuq, GPU 0) | trugs TRUMANS src SiF visible 조각 3/4 | tmp/gpuq/logs_trugs_src_inv_3.out · done/trugs_src_inv_3 | 11-13 21:12 |
| q_camsteer_pm3_clatr_2 (gpuq, GPU 2) | camsteer pm3 (VLM+MathPreset) CLaTr·tag 조각 2/4 | tmp/gpuq/logs_camsteer_pm3_clatr_2.out · done/camsteer_pm3_clatr_2 | 11-13 21:14 |
| q_r1002m_truc2_inv_tru_vlm_lf_0 (gpuq, GPU 3) | R1002 SiF visible VLMFit_tru_r1002 조각 0/3 | tmp/gpuq/logs_r1002m_truc2_inv_tru_vlm_lf_0.out · done/r1002m_truc2_inv_tru_vlm_lf_0 | 11-13 21:16 |
| q_camsteer_pm3_clatr_3 (gpuq, GPU 2) | camsteer pm3 (VLM+MathPreset) CLaTr·tag 조각 3/4 | tmp/gpuq/logs_camsteer_pm3_clatr_3.out · done/camsteer_pm3_clatr_3 | 11-13 21:18 |
| q_ms5_ours_s0_p1 (gpuq, GPU 4) | ms5 ours s0 추론 조각 1/3 | tmp/gpuq/logs_ms5_ours_s0_p1.out · done/ms5_ours_s0_p1 | 11-13 21:22 |
| q_ms5_ours_s0_p2 (gpuq, GPU 2) | ms5 ours s0 추론 조각 2/3 | tmp/gpuq/logs_ms5_ours_s0_p2.out · done/ms5_ours_s0_p2 | 11-13 21:24 |
| q_gdv57_v6_smoke (gpuq, GPU 5) | gdv57 (train57 depth÷S) v6 smoke --limit 30 infer+adapt (rmax 확인) | tmp/gpuq/logs_gdv57_v6_smoke.out · done/gdv57_v6_smoke | 11-13 21:26 |
| q_ms5_ours_s1_p0 (gpuq, GPU 5) | ms5 ours s1 추론 조각 0/3 | tmp/gpuq/logs_ms5_ours_s1_p0.out · done/ms5_ours_s1_p0 | 11-13 21:28 |
| q_ms5_ours_s1_p1 (gpuq, GPU 4) | ms5 ours s1 추론 조각 1/3 | tmp/gpuq/logs_ms5_ours_s1_p1.out · done/ms5_ours_s1_p1 | 11-13 21:32 |
| q_r1002m_truc2_inv_tru_vlm_lf_1 (gpuq, GPU 0) | R1002 SiF visible VLMFit_tru_r1002 조각 1/3 | tmp/gpuq/logs_r1002m_truc2_inv_tru_vlm_lf_1.out · done/r1002m_truc2_inv_tru_vlm_lf_1 | 11-13 21:34 |
| q_ms5_ours_s1_p2 (gpuq, GPU 2) | ms5 ours s1 추론 조각 2/3 | tmp/gpuq/logs_ms5_ours_s1_p2.out · done/ms5_ours_s1_p2 | 11-13 21:36 |
| q_r1002m_truc2_inv_tru_vlm_lf_2 (gpuq, GPU 1) | R1002 SiF visible VLMFit_tru_r1002 조각 2/3 | tmp/gpuq/logs_r1002m_truc2_inv_tru_vlm_lf_2.out · done/r1002m_truc2_inv_tru_vlm_lf_2 | 11-13 21:38 |
| q_gdv57_v6_infer (gpuq, GPU 3) | GenDoP 영상 ss dss ep50 (train57 last, depth÷S CLIP 캐시) v6 test 6027 추론 | tmp/gpuq/logs_gdv57_v6_infer.out · done/gdv57_v6_infer | 11-13 21:40 |
| q_ms5_ours_s2_p0 (gpuq, GPU 4) | ms5 ours s2 추론 조각 0/3 | tmp/gpuq/logs_ms5_ours_s2_p0.out · done/ms5_ours_s2_p0 | 11-13 21:42 |
| q_ms5_ours_s2_p1 (gpuq, GPU 5) | ms5 ours s2 추론 조각 1/3 | tmp/gpuq/logs_ms5_ours_s2_p1.out · done/ms5_ours_s2_p1 | 11-13 21:44 |
| q_ms5_ours_s2_p2 (gpuq, GPU 2) | ms5 ours s2 추론 조각 2/3 | tmp/gpuq/logs_ms5_ours_s2_p2.out · done/ms5_ours_s2_p2 | 11-13 21:46 |
| q_gdv57_v6_score (gpuq, GPU 3) | gdv57 v6 채점 (r878 clatr·esdf · box_sif · tagclatr gdv57_v6, json 없으면 tagclatr 재시도) | tmp/gpuq/logs_gdv57_v6_score.out · done/gdv57_v6_score | 11-13 21:48 |
| q_gdv57_v6_table (gpuq, GPU 1) | gdv57 v6 행 + gdv54 비교 csv · symlink 정리 | tmp/gpuq/logs_gdv57_v6_table.out · done/gdv57_v6_table | 11-13 21:50 |
| q_ms5_ours_s3_p0 (gpuq, GPU 4) | ms5 ours s3 추론 조각 0/3 | tmp/gpuq/logs_ms5_ours_s3_p0.out · done/ms5_ours_s3_p0 | 11-13 21:52 |
| q_camsteer_iso_latent_score_b (gpuq, GPU 1) | camsteer iso: latent 5·8·12·20x 채점 재시도 (base_full 링크 재생성 뒤) | tmp/gpuq/logs_camsteer_iso_latent_score_b.out · done/camsteer_iso_latent_score_b | 11-13 21:54 |
| q_ms5_ours_s3_p1 (gpuq, GPU 2) | ms5 ours s3 추론 조각 1/3 | tmp/gpuq/logs_ms5_ours_s3_p1.out · done/ms5_ours_s3_p1 | 11-13 21:56 |
| q_ms5_ours_s3_p2 (gpuq, GPU 5) | ms5 ours s3 추론 조각 2/3 | tmp/gpuq/logs_ms5_ours_s3_p2.out · done/ms5_ours_s3_p2 | 11-13 21:58 |
| q_ms5_gdv54_s1_p1 (gpuq, GPU 3) | ms5 gdv54 s1 추론 조각 1/3 | tmp/gpuq/logs_ms5_gdv54_s1_p1.out · done/ms5_gdv54_s1_p1 | 11-13 22:01 |
| q_gdv57_v6_inv_0 (gpuq, GPU 4) | gdv57 v6 SiF visible 조각 0/3 | tmp/gpuq/logs_gdv57_v6_inv_0.out · done/gdv57_v6_inv_0 | 11-13 22:03 |
| q_gdv57_v6_inv_1 (gpuq, GPU 4) | gdv57 v6 SiF visible 조각 1/3 | tmp/gpuq/logs_gdv57_v6_inv_1.out · done/gdv57_v6_inv_1 | 11-13 22:05 |
| q_ms5_gdv54_s1_p2 (gpuq, GPU 4) | ms5 gdv54 s1 추론 조각 2/3 | tmp/gpuq/logs_ms5_gdv54_s1_p2.out · done/ms5_gdv54_s1_p2 | 11-13 22:07 |
| q_gdv57_v6_inv_2 (gpuq, GPU 2) | gdv57 v6 SiF visible 조각 2/3 | tmp/gpuq/logs_gdv57_v6_inv_2.out · done/gdv57_v6_inv_2 | 11-13 22:09 |
| q_gj3_infer_tru_free_s2 (gpuq, GPU 0) | GJ3 J3 생성 tru free s2 | tmp/gpuq/logs_gj3_infer_tru_free_s2.out · done/gj3_infer_tru_free_s2 | 11-13 22:11 |
| q_gj3_infer_tru_free_s3 (gpuq, GPU 5) | GJ3 J3 생성 tru free s3 | tmp/gpuq/logs_gj3_infer_tru_free_s3.out · done/gj3_infer_tru_free_s3 | 11-13 22:13 |
| q_ms5_ours_s0_score_b (gpuq, GPU 2) | ms5 ours s0 채점 재시도 (clatr OOM) | tmp/gpuq/logs_ms5_ours_s0_score_b.out · done/ms5_ours_s0_score_b | 11-13 22:15 |
| q_ms5_ours_s1_score_b (gpuq, GPU 5) | ms5 ours s1 채점 재시도 (clatr OOM) | tmp/gpuq/logs_ms5_ours_s1_score_b.out · done/ms5_ours_s1_score_b | 11-13 22:17 |
| q_gj3_infer_tru_free_s4 (gpuq, GPU 3) | GJ3 J3 생성 tru free s4 | tmp/gpuq/logs_gj3_infer_tru_free_s4.out · done/gj3_infer_tru_free_s4 | 11-13 22:19 |
| q_gj3_infer_tru_free_s5 (gpuq, GPU 3) | GJ3 J3 생성 tru free s5 | tmp/gpuq/logs_gj3_infer_tru_free_s5.out · done/gj3_infer_tru_free_s5 | 11-13 22:21 |
| q_gj3_inv_v6_0 (gpuq, GPU 4) | GJ3 SiF visible v6 조각 0/3 | tmp/gpuq/logs_gj3_inv_v6_0.out · done/gj3_inv_v6_0 | 11-13 22:23 |
| q_camsteer_srccam_inv_0 (gpuq, GPU 1) | Source camera v6 SiF visible 조각 0/3 | tmp/gpuq/logs_camsteer_srccam_inv_0.out · done/camsteer_srccam_inv_0 | 11-13 22:25 |
| q_camsteer_v6f_score_et_rel (gpuq, GPU 4) | camsteer v6 전량 et_rel 원래·C25x4 채점 (r878 clatr·esdf·traj · box_sif) | tmp/gpuq/logs_camsteer_v6f_score_et_rel.out · done/camsteer_v6f_score_et_rel | 11-13 22:27 |
| q_camsteer_v6f_tag_et_rel (gpuq, GPU 2) | camsteer v6 전량 et_rel CLaTr-Tag | tmp/gpuq/logs_camsteer_v6f_tag_et_rel.out · done/camsteer_v6f_tag_et_rel | 11-13 22:29 |
| q_camsteer_v6f_score_et_ss300 (gpuq, GPU 2) | camsteer v6 전량 et_ss300 원래·C25x4 채점 (r878 clatr·esdf·traj · box_sif) | tmp/gpuq/logs_camsteer_v6f_score_et_ss300.out · done/camsteer_v6f_score_et_ss300 | 11-13 22:31 |
| q_camsteer_v6f_tag_et_ss300 (gpuq, GPU 5) | camsteer v6 전량 et_ss300 CLaTr-Tag | tmp/gpuq/logs_camsteer_v6f_tag_et_ss300.out · done/camsteer_v6f_tag_et_ss300 | 11-13 22:33 |
| q_camsteer_v6f_score_gd_rel (gpuq, GPU 5) | camsteer v6 전량 gd_rel 원래·C25x4 채점 (r878 clatr·esdf·traj · box_sif) | tmp/gpuq/logs_camsteer_v6f_score_gd_rel.out · done/camsteer_v6f_score_gd_rel | 11-13 22:35 |
| q_camsteer_v6f_tag_gd_rel (gpuq, GPU 5) | camsteer v6 전량 gd_rel CLaTr-Tag | tmp/gpuq/logs_camsteer_v6f_tag_gd_rel.out · done/camsteer_v6f_tag_gd_rel | 11-13 22:37 |
| q_camsteer_v6f_score_gdv54 (gpuq, GPU 5) | camsteer v6 전량 gdv54 원래·C25x4 채점 (r878 clatr·esdf·traj · box_sif) | tmp/gpuq/logs_camsteer_v6f_score_gdv54.out · done/camsteer_v6f_score_gdv54 | 11-13 22:39 |
| q_camsteer_v6f_tag_gdv54 (gpuq, GPU 5) | camsteer v6 전량 gdv54 CLaTr-Tag | tmp/gpuq/logs_camsteer_v6f_tag_gdv54.out · done/camsteer_v6f_tag_gdv54 | 11-13 22:41 |
| q_camsteer_v6f_score_pm3 (gpuq, GPU 3) | camsteer v6 전량 pm3 원래·C25x4 채점 (r878 clatr·esdf·traj · box_sif) | tmp/gpuq/logs_camsteer_v6f_score_pm3.out · done/camsteer_v6f_score_pm3 | 11-13 22:43 |
| q_camsteer_v6f_tag_pm3 (gpuq, GPU 3) | camsteer v6 전량 pm3 CLaTr-Tag | tmp/gpuq/logs_camsteer_v6f_tag_pm3.out · done/camsteer_v6f_tag_pm3 | 11-13 22:45 |
| q_camsteer_v6f_score_vlmfit (gpuq, GPU 3) | camsteer v6 전량 vlmfit 원래·C25x4 채점 (r878 clatr·esdf·traj · box_sif) | tmp/gpuq/logs_camsteer_v6f_score_vlmfit.out · done/camsteer_v6f_score_vlmfit | 11-13 22:47 |
| q_camsteer_v6f_tag_vlmfit (gpuq, GPU 1) | camsteer v6 전량 vlmfit CLaTr-Tag | tmp/gpuq/logs_camsteer_v6f_tag_vlmfit.out · done/camsteer_v6f_tag_vlmfit | 11-13 22:49 |
| q_camsteer_v6f_score_srccam (gpuq, GPU 1) | camsteer v6 전량 srccam 원래·C25x4 채점 (r878 clatr·esdf·traj · box_sif) | tmp/gpuq/logs_camsteer_v6f_score_srccam.out · done/camsteer_v6f_score_srccam | 11-13 22:51 |
| q_camsteer_v6f_tag_srccam (gpuq, GPU 2) | camsteer v6 전량 srccam CLaTr-Tag | tmp/gpuq/logs_camsteer_v6f_tag_srccam.out · done/camsteer_v6f_tag_srccam | 11-13 22:53 |
| q_camsteer_v6f_invpre_0 (gpuq, GPU 5) | camsteer v6 전량 원래 pred SiF visible (et_rel·gd_rel·pm3·vlmfit) 조각 0/3 | tmp/gpuq/logs_camsteer_v6f_invpre_0.out · done/camsteer_v6f_invpre_0 | 11-13 22:55 |
| q_camsteer_v6f_invpost_0 (gpuq, GPU 3) | camsteer v6 전량 C25x4 SiF visible (act 세그) 조각 0/3 | tmp/gpuq/logs_camsteer_v6f_invpost_0.out · done/camsteer_v6f_invpost_0 | 11-13 23:04 |
| q_camsteer_v6f_invpre_1 (gpuq, GPU 2) | camsteer v6 전량 원래 pred SiF visible (et_rel·gd_rel·pm3·vlmfit) 조각 1/3 | tmp/gpuq/logs_camsteer_v6f_invpre_1.out · done/camsteer_v6f_invpre_1 | 11-13 23:06 |
| q_camsteer_v6f_invpost_1 (gpuq, GPU 1) | camsteer v6 전량 C25x4 SiF visible (act 세그) 조각 1/3 | tmp/gpuq/logs_camsteer_v6f_invpost_1.out · done/camsteer_v6f_invpost_1 | 11-13 23:08 |
| q_camsteer_v6f_table (gpuq, GPU 5) | camsteer v6 전량 표 (results/20261113_camsteer_v6full) | tmp/gpuq/logs_camsteer_v6f_table.out · done/camsteer_v6f_table | 11-13 23:10 |
| q_ms5_pm3_s42_infer_score (gpuq, GPU 5) | ms5 pm3 s42 추론+채점 | tmp/gpuq/logs_ms5_pm3_s42_infer_score.out · done/ms5_pm3_s42_infer_score | 11-13 23:12 |
| q_ms5_collide (gpuq, GPU 3) | ms5 Ours seed 별 충돌 목록 | tmp/gpuq/logs_ms5_collide.out · done/ms5_collide | 11-13 23:14 |
| q_camsteer_v6f_invpre_2 (gpuq, GPU 5) | camsteer v6 전량 원래 pred SiF visible (et_rel·gd_rel·pm3·vlmfit) 조각 2/3 | tmp/gpuq/logs_camsteer_v6f_invpre_2.out · done/camsteer_v6f_invpre_2 | 11-13 23:16 |
| q_ms5_pm3_s0_infer_score (gpuq, GPU 2) | ms5 pm3 s0 추론+채점 | tmp/gpuq/logs_ms5_pm3_s0_infer_score.out · done/ms5_pm3_s0_infer_score | 11-13 23:18 |
| q_camsteer_v6f_invpost_2 (gpuq, GPU 3) | camsteer v6 전량 C25x4 SiF visible (act 세그) 조각 2/3 | tmp/gpuq/logs_camsteer_v6f_invpost_2.out · done/camsteer_v6f_invpost_2 | 11-13 23:24 |
| q_camsteer_v6f_score_et_rel_b (gpuq, GPU 2) | camsteer v6 전량 et_rel 원래·C25x4 채점 (r878 clatr·esdf·traj · box_sif) (OOM 재시도) | tmp/gpuq/logs_camsteer_v6f_score_et_rel_b.out · done/camsteer_v6f_score_et_rel_b | 11-13 23:26 |
| q_camsteer_v6f_score_et_ss300_b (gpuq, GPU 1) | camsteer v6 전량 et_ss300 원래·C25x4 채점 (r878 clatr·esdf·traj · box_sif) (OOM 재시도) | tmp/gpuq/logs_camsteer_v6f_score_et_ss300_b.out · done/camsteer_v6f_score_et_ss300_b | 11-13 23:28 |
| q_ms5_pm3_s1_infer_score (gpuq, GPU 4) | ms5 pm3 s1 추론+채점 | tmp/gpuq/logs_ms5_pm3_s1_infer_score.out · done/ms5_pm3_s1_infer_score | 11-13 23:30 |
| q_camsteer_tru_score_et_rel (gpuq, GPU 4) | camsteer TRUMANS et_rel 원래·C25x4 채점 (r878 esdf+mesh·traj · box_sif) | tmp/gpuq/logs_camsteer_tru_score_et_rel.out · done/camsteer_tru_score_et_rel | 11-13 23:32 |
| q_camsteer_tru_meshsif_et_rel (gpuq, GPU 4) | camsteer TRUMANS et_rel mesh SiF | tmp/gpuq/logs_camsteer_tru_meshsif_et_rel.out · done/camsteer_tru_meshsif_et_rel | 11-13 23:35 |
| q_camsteer_tru_clatr_et_rel (gpuq, GPU 1) | camsteer TRUMANS et_rel CLaTr ptworld · CLaTr-Tag | tmp/gpuq/logs_camsteer_tru_clatr_et_rel.out · done/camsteer_tru_clatr_et_rel | 11-13 23:37 |
| q_camsteer_tru_meshsif_et_ss300 (gpuq, GPU 4) | camsteer TRUMANS et_ss300 mesh SiF | tmp/gpuq/logs_camsteer_tru_meshsif_et_ss300.out · done/camsteer_tru_meshsif_et_ss300 | 11-13 23:39 |
| q_camsteer_tru_score_et_ss300 (gpuq, GPU 2) | camsteer TRUMANS et_ss300 원래·C25x4 채점 (r878 esdf+mesh·traj · box_sif) | tmp/gpuq/logs_camsteer_tru_score_et_ss300.out · done/camsteer_tru_score_et_ss300 | 11-13 23:41 |
| q_camsteer_tru_clatr_et_ss300 (gpuq, GPU 2) | camsteer TRUMANS et_ss300 CLaTr ptworld · CLaTr-Tag | tmp/gpuq/logs_camsteer_tru_clatr_et_ss300.out · done/camsteer_tru_clatr_et_ss300 | 11-13 23:43 |
| q_camsteer_tru_score_gd_rel (gpuq, GPU 1) | camsteer TRUMANS gd_rel 원래·C25x4 채점 (r878 esdf+mesh·traj · box_sif) | tmp/gpuq/logs_camsteer_tru_score_gd_rel.out · done/camsteer_tru_score_gd_rel | 11-13 23:45 |
| q_fg_v6_mtable (gpuq, GPU 2) | [fill-gaps] v6 표 (VLM+MathPreset · VLM+fitting 재fit · Ours · Static · GT) → results/20261108_main_table/baselines_vlm_mathpreset_v6_lf2.csv | tmp/gpuq/logs_fg_v6_mtable.out · done/fg_v6_mtable | 11-13 23:47 |
| q_fg_v6_lf2_tag (gpuq, GPU 2) | [fill-gaps] v6 VLM+fitting 재fit 판 CLaTr-Tag (기존 tag json 캐시가 옛 fit → 새 이름 _lf2) | tmp/gpuq/logs_fg_v6_lf2_tag.out · done/fg_v6_lf2_tag | 11-13 23:49 |
| q_fg_tru_ttable (gpuq, GPU 5) | [fill-gaps] TRUMANS 표 (VLM+MathPreset · VLM+fitting 재fit lf2 · Ours · GT) | tmp/gpuq/logs_fg_tru_ttable.out · done/fg_tru_ttable | 11-13 23:51 |
| q_fg_rc_srccam_table (gpuq, GPU 5) | [fill-gaps] ReCam Source camera 행 표 → results/20261113_rccs_srccam/ | tmp/gpuq/logs_fg_rc_srccam_table.out · done/fg_rc_srccam_table | 11-13 23:53 |
| q_fg_cs_srccam_prep (gpuq, GPU 5) | [fill-gaps] CineScene n600 Source camera eval 폴더 (cs600_sota 뒤, CPU) + SiF visible 조각 job 등록 | tmp/gpuq/logs_fg_cs_srccam_prep.out · done/fg_cs_srccam_prep | 11-13 23:55 |
| q_fg_rc_srccam_score (gpuq, GPU 1) | [fill-gaps] ReCam x600 relab Source camera 채점 (clatr · esdf · box_sif oc_relab · tagclatr) | tmp/gpuq/logs_fg_rc_srccam_score.out · done/fg_rc_srccam_score | 11-13 23:57 |
| q_fg_v6_pm3c_score (gpuq, GPU 2) | [fill-gaps] v6 VLM+MathPreset 혼합판 재채점 → res_pm3c (res_pm3→res 가 19:04 VLMFit 채점에 덮임) | tmp/gpuq/logs_fg_v6_pm3c_score.out · done/fg_v6_pm3c_score | 11-13 23:59 |
| q_fg_cs_srccam_score (gpuq, GPU 4) | [fill-gaps] CineScene n600 Source camera 채점 | tmp/gpuq/logs_fg_cs_srccam_score.out · done/fg_cs_srccam_score | 11-14 00:01 |
| q_fg_cs_srccam_table (gpuq, GPU 5) | [fill-gaps] CineScene Source camera 행 표 → results/20261113_rccs_srccam/ | tmp/gpuq/logs_fg_cs_srccam_table.out · done/fg_cs_srccam_table | 11-14 00:03 |
| q_fg_trugs_static_score (gpuq, GPU 1) | [fill-gaps] TRUMANS Static 채점 (r878 esdf+mesh · box_sif) | tmp/gpuq/logs_fg_trugs_static_score.out · done/fg_trugs_static_score | 11-14 00:05 |
| q_fg_trugs_static_meshsif (gpuq, GPU 1) | [fill-gaps] TRUMANS Static mesh SiF | tmp/gpuq/logs_fg_trugs_static_meshsif.out · done/fg_trugs_static_meshsif | 11-14 00:07 |
| q_fg_trugs_static_table (gpuq, GPU 1) | [fill-gaps] TRUMANS Static 행 → results/20261113_tru_gt_srccam/TRUMANS_trackh01_ptworld_static_row_pct.csv | tmp/gpuq/logs_fg_trugs_static_table.out · done/fg_trugs_static_table | 11-14 00:10 |
| q_fg_trugs_static_clatr (gpuq, GPU 2) | [fill-gaps] TRUMANS Static CLaTr ptworld · CLaTr-Tag | tmp/gpuq/logs_fg_trugs_static_clatr.out · done/fg_trugs_static_clatr | 11-14 00:12 |
| q_fg_sifvis_a (gpuq, GPU 1) | [fill-gaps] SiF visible subject-centric·look_at 4 세트 표 (CS 제외 입력 끝난 뒤) → results/20261113_sota4_sifvis | tmp/gpuq/logs_fg_sifvis_a.out · done/fg_sifvis_a | 11-14 00:14 |
| q_fg_sifvis_b (gpuq, GPU 5) | [fill-gaps] SiF visible sc·look_at 4 세트 표 재집계 (CineScene n600 입력 끝난 뒤) | tmp/gpuq/logs_fg_sifvis_b.out · done/fg_sifvis_b | 11-14 00:16 |
| q_camsteer_tru_meshsif_gd_rel (gpuq, GPU 5) | camsteer TRUMANS gd_rel mesh SiF | tmp/gpuq/logs_camsteer_tru_meshsif_gd_rel.out · done/camsteer_tru_meshsif_gd_rel | 11-14 00:18 |
| q_fg_tru_lf2_tag (gpuq, GPU 2) | [fill-gaps] TRUMANS VLM+fitting 재fit 판 CLaTr-Tag (tscore_trulf2 의 tagclatr 가 캐시로 0s skip) | tmp/gpuq/logs_fg_tru_lf2_tag.out · done/fg_tru_lf2_tag | 11-14 00:20 |
| q_camsteer_tru_clatr_gd_rel (gpuq, GPU 1) | camsteer TRUMANS gd_rel CLaTr ptworld · CLaTr-Tag | tmp/gpuq/logs_camsteer_tru_clatr_gd_rel.out · done/camsteer_tru_clatr_gd_rel | 11-14 00:22 |
| q_fg_inv_rc_vlm_srccam_0 (gpuq, GPU 1) | R1002 SiF visible SrcCam_rc_r1002 조각 0/2 | tmp/gpuq/logs_fg_inv_rc_vlm_srccam_0.out · done/fg_inv_rc_vlm_srccam_0 | 11-14 00:24 |
| q_camsteer_tru_meshsif_gdv54 (gpuq, GPU 3) | camsteer TRUMANS gdv54 mesh SiF | tmp/gpuq/logs_camsteer_tru_meshsif_gdv54.out · done/camsteer_tru_meshsif_gdv54 | 11-14 00:26 |
| q_camsteer_tru_clatr_gdv54 (gpuq, GPU 4) | camsteer TRUMANS gdv54 CLaTr ptworld · CLaTr-Tag | tmp/gpuq/logs_camsteer_tru_clatr_gdv54.out · done/camsteer_tru_clatr_gdv54 | 11-14 00:28 |
| q_camsteer_tru_table (gpuq, GPU 5) | camsteer TRUMANS 표 (results/20261113_camsteer_trumans) | tmp/gpuq/logs_camsteer_tru_table.out · done/camsteer_tru_table | 11-14 00:30 |
| q_camsteer_tru_score_gdv54 (gpuq, GPU 2) | camsteer TRUMANS gdv54 원래·C25x4 채점 (r878 esdf+mesh·traj · box_sif) | tmp/gpuq/logs_camsteer_tru_score_gdv54.out · done/camsteer_tru_score_gdv54 | 11-14 00:32 |
| q_gj3x_comb_rc (gpuq, GPU 2) | GJ3x rc 합치기 (dC 확인) | tmp/gpuq/logs_gj3x_comb_rc.out · done/gj3x_comb_rc | 11-14 00:34 |
| q_gj3x_table_rc (gpuq, GPU 5) | GJ3x rc 표 (원래 표 + Ours+J3 행) | tmp/gpuq/logs_gj3x_table_rc.out · done/gj3x_table_rc | 11-14 00:37 |
| q_camsteer_tru_score_pm3 (gpuq, GPU 5) | camsteer TRUMANS pm3 원래·C25x4 채점 (r878 esdf+mesh·traj · box_sif) | tmp/gpuq/logs_camsteer_tru_score_pm3.out · done/camsteer_tru_score_pm3 | 11-14 00:39 |
| q_fg_inv_rc_vlm_srccam_1 (gpuq, GPU 2) | R1002 SiF visible SrcCam_rc_r1002 조각 1/2 | tmp/gpuq/logs_fg_inv_rc_vlm_srccam_1.out · done/fg_inv_rc_vlm_srccam_1 | 11-14 00:41 |
| q_camsteer_v6f_invpre_0 (gpuq, GPU 1) | camsteer v6 전량 원래 pred SiF visible (et_rel·gd_rel·pm3·vlmfit) 조각 0/3 | tmp/gpuq/logs_camsteer_v6f_invpre_0.out · done/camsteer_v6f_invpre_0 | 11-14 01:13 |
| q_fg_trugs_static_inv_0 (gpuq, GPU 2) | [fill-gaps] TRUMANS Static SiF visible 조각 0/4 | tmp/gpuq/logs_fg_trugs_static_inv_0.out · done/fg_trugs_static_inv_0 | 11-14 01:15 |
| q_fg_trugs_static_inv_1 (gpuq, GPU 3) | [fill-gaps] TRUMANS Static SiF visible 조각 1/4 | tmp/gpuq/logs_fg_trugs_static_inv_1.out · done/fg_trugs_static_inv_1 | 11-14 01:17 |
| q_fg_trugs_static_inv_2 (gpuq, GPU 5) | [fill-gaps] TRUMANS Static SiF visible 조각 2/4 | tmp/gpuq/logs_fg_trugs_static_inv_2.out · done/fg_trugs_static_inv_2 | 11-14 01:19 |
| q_camsteer_tru_meshsif_pm3 (gpuq, GPU 2) | camsteer TRUMANS pm3 mesh SiF | tmp/gpuq/logs_camsteer_tru_meshsif_pm3.out · done/camsteer_tru_meshsif_pm3 | 11-14 01:21 |
| q_camsteer_v6f_table (gpuq, GPU 1) | camsteer v6 전량 표 (results/20261113_camsteer_v6full) | tmp/gpuq/logs_camsteer_v6f_table.out · done/camsteer_v6f_table | 11-14 01:23 |
| q_fg_cs_srccam_prep (gpuq, GPU 3) | [fill-gaps] CineScene n600 Source camera eval 폴더 (cs600_sota 뒤, CPU) + SiF visible 조각 job 등록 | tmp/gpuq/logs_fg_cs_srccam_prep.out · done/fg_cs_srccam_prep | 11-14 01:25 |
| q_fg_cs_srccam_score (gpuq, GPU 3) | [fill-gaps] CineScene n600 Source camera 채점 | tmp/gpuq/logs_fg_cs_srccam_score.out · done/fg_cs_srccam_score | 11-14 01:27 |
| q_fg_cs_srccam_table (gpuq, GPU 1) | [fill-gaps] CineScene Source camera 행 표 → results/20261113_rccs_srccam/ | tmp/gpuq/logs_fg_cs_srccam_table.out · done/fg_cs_srccam_table | 11-14 01:29 |
| q_fg_sifvis_b (gpuq, GPU 2) | [fill-gaps] SiF visible sc·look_at 4 세트 표 재집계 (CineScene n600 입력 끝난 뒤) | tmp/gpuq/logs_fg_sifvis_b.out · done/fg_sifvis_b | 11-14 01:31 |
| q_cs600_gdv54_cs_inv_0 (gpuq, GPU 1) | [600 재실행] gdv54 cs SiF visible 조각 0/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_0.out · done/cs600_gdv54_cs_inv_0 | 11-14 01:34 |
| q_fg_trugs_static_inv_2 (gpuq, GPU 2) | [fill-gaps] TRUMANS Static SiF visible 조각 2/4 | tmp/gpuq/logs_fg_trugs_static_inv_2.out · done/fg_trugs_static_inv_2 | 11-14 01:36 |
| q_fg_trugs_static_inv_3 (gpuq, GPU 3) | [fill-gaps] TRUMANS Static SiF visible 조각 3/4 | tmp/gpuq/logs_fg_trugs_static_inv_3.out · done/fg_trugs_static_inv_3 | 11-14 01:38 |
| q_camsteer_tru_table (gpuq, GPU 1) | camsteer TRUMANS 표 (results/20261113_camsteer_trumans) | tmp/gpuq/logs_camsteer_tru_table.out · done/camsteer_tru_table | 11-14 01:50 |
| q_camsteer_tru_clatr_pm3 (gpuq, GPU 1) | camsteer TRUMANS pm3 CLaTr ptworld · CLaTr-Tag | tmp/gpuq/logs_camsteer_tru_clatr_pm3.out · done/camsteer_tru_clatr_pm3 | 11-14 01:54 |
| q_camsteer_tru_score_vlmfit (gpuq, GPU 1) | camsteer TRUMANS vlmfit 원래·C25x4 채점 (r878 esdf+mesh·traj · box_sif) | tmp/gpuq/logs_camsteer_tru_score_vlmfit.out · done/camsteer_tru_score_vlmfit | 11-14 01:56 |
| q_camsteer_tru_meshsif_vlmfit (gpuq, GPU 1) | camsteer TRUMANS vlmfit mesh SiF | tmp/gpuq/logs_camsteer_tru_meshsif_vlmfit.out · done/camsteer_tru_meshsif_vlmfit | 11-14 01:58 |
| q_gj3x_table_rc (gpuq, GPU 3) | GJ3x rc 표 (원래 표 + Ours+J3 행) | tmp/gpuq/logs_gj3x_table_rc.out · done/gj3x_table_rc | 11-14 02:00 |
| q_gj3x_comb_cs (gpuq, GPU 3) | GJ3x cs 합치기 (dC 확인) | tmp/gpuq/logs_gj3x_comb_cs.out · done/gj3x_comb_cs | 11-14 02:02 |
| q_gj3x_table_cs (gpuq, GPU 2) | GJ3x cs 표 (원래 표 + Ours+J3 행) | tmp/gpuq/logs_gj3x_table_cs.out · done/gj3x_table_cs | 11-14 02:04 |
| q_camsteer_xrc_steer (gpuq, GPU 2) | camsteer rc C25x4 steer (CPU, gj3 gcache_rccs 기다림) | tmp/gpuq/logs_camsteer_xrc_steer.out · done/camsteer_xrc_steer | 11-14 02:06 |
| q_camsteer_xrc_table (gpuq, GPU 2) | camsteer rc 표 (results/20261113_camsteer_rccs/rc.csv) | tmp/gpuq/logs_camsteer_xrc_table.out · done/camsteer_xrc_table | 11-14 02:08 |
| q_camsteer_tru_clatr_vlmfit (gpuq, GPU 1) | camsteer TRUMANS vlmfit CLaTr ptworld · CLaTr-Tag | tmp/gpuq/logs_camsteer_tru_clatr_vlmfit.out · done/camsteer_tru_clatr_vlmfit | 11-14 02:15 |
| q_camsteer_tru_meshsif_srccam (gpuq, GPU 1) | camsteer TRUMANS srccam mesh SiF | tmp/gpuq/logs_camsteer_tru_meshsif_srccam.out · done/camsteer_tru_meshsif_srccam | 11-14 02:17 |
| q_camsteer_tru_clatr_srccam (gpuq, GPU 1) | camsteer TRUMANS srccam CLaTr ptworld · CLaTr-Tag | tmp/gpuq/logs_camsteer_tru_clatr_srccam.out · done/camsteer_tru_clatr_srccam | 11-14 02:19 |
| q_camsteer_tru_score_srccam (gpuq, GPU 2) | camsteer TRUMANS srccam 원래·C25x4 채점 (r878 esdf+mesh·traj · box_sif) | tmp/gpuq/logs_camsteer_tru_score_srccam.out · done/camsteer_tru_score_srccam | 11-14 02:21 |
| q_camsteer_tru_invpre_0 (gpuq, GPU 3) | camsteer TRUMANS 원래 SiF visible (pm3·vlmfit·srccam) 조각 0/3 | tmp/gpuq/logs_camsteer_tru_invpre_0.out · done/camsteer_tru_invpre_0 | 11-14 02:23 |
| q_camsteer_tru_invpost_0 (gpuq, GPU 2) | camsteer TRUMANS C25x4 SiF visible (act 세그) 조각 0/3 | tmp/gpuq/logs_camsteer_tru_invpost_0.out · done/camsteer_tru_invpost_0 | 11-14 02:25 |
| q_camsteer_xcs_steer (gpuq, GPU 1) | camsteer cs C25x4 steer (CPU, gj3 gcache_rccs 기다림) | tmp/gpuq/logs_camsteer_xcs_steer.out · done/camsteer_xcs_steer | 11-14 02:27 |
| q_camsteer_xcs_table (gpuq, GPU 1) | camsteer cs 표 (results/20261113_camsteer_rccs/cs.csv) | tmp/gpuq/logs_camsteer_xcs_table.out · done/camsteer_xcs_table | 11-14 02:31 |
| q_camsteer_srccam_table (gpuq, GPU 1) | Source camera v6 행 csv | tmp/gpuq/logs_camsteer_srccam_table.out · done/camsteer_srccam_table | 11-14 02:33 |
| q_camsteer_xrc_score_et_rel (gpuq, GPU 1) | camsteer rc et_rel 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xrc_score_et_rel.out · done/camsteer_xrc_score_et_rel | 11-14 02:35 |
| q_ms5rc_pump (gpuq, GPU 1) | ms5 rc 의존 펌프 (76 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5rc_pump.out · done/ms5rc_pump | 11-14 02:37 |
| q_camsteer_xrc_score_et_ss300 (gpuq, GPU 1) | camsteer rc et_ss300 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xrc_score_et_ss300.out · done/camsteer_xrc_score_et_ss300 | 11-14 02:39 |
| q_ms5cs_pump (gpuq, GPU 1) | ms5 cs 의존 펌프 (76 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5cs_pump.out · done/ms5cs_pump | 11-14 02:41 |
| q_camsteer_tru_invpre_1 (gpuq, GPU 1) | camsteer TRUMANS 원래 SiF visible (pm3·vlmfit·srccam) 조각 1/3 | tmp/gpuq/logs_camsteer_tru_invpre_1.out · done/camsteer_tru_invpre_1 | 11-14 02:43 |
| q_camsteer_tru_invpost_1 (gpuq, GPU 3) | camsteer TRUMANS C25x4 SiF visible (act 세그) 조각 1/3 | tmp/gpuq/logs_camsteer_tru_invpost_1.out · done/camsteer_tru_invpost_1 | 11-14 02:45 |
| q_camsteer_tru_invpre_2 (gpuq, GPU 2) | camsteer TRUMANS 원래 SiF visible (pm3·vlmfit·srccam) 조각 2/3 | tmp/gpuq/logs_camsteer_tru_invpre_2.out · done/camsteer_tru_invpre_2 | 11-14 02:47 |
| datascale train1/train2 | GPU 0 · frac25 (200 ep) / frac50 (100 ep) · 기동 11-14 02:50 · ETA ~11-15 08:00 | tmp/datascale/train_ds{25,50}.log · wandb dsv6frac{25,50}_… | 살아있음 = screen train1/2 + GPU0 ~63 GB · 진행 = log epoch 증가 · 끝 = last.pth | 끝나면 held-out 채점 → 최고 ckpt → v6·TRU 채점 |
| q_cs600_etss300_cs_table (gpuq, GPU 1) | [600 재실행] etss300 cs 행 · symlink 정리 | tmp/gpuq/logs_cs600_etss300_cs_table.out · done/cs600_etss300_cs_table | 11-14 02:56 |
| q_camsteer_v6f_table_c (gpuq, GPU 1) | camsteer v6 표 다시 (tag 재시도·srccam SiF 뒤) | tmp/gpuq/logs_camsteer_v6f_table_c.out · done/camsteer_v6f_table_c | 11-14 02:58 |
| q_camsteer_v6f_tag_retry (gpuq, GPU 1) | camsteer v6 CLaTr-Tag 재시도 (et_ss300 C25x4 · srccam 원래, 지난번 OOM rc1) | tmp/gpuq/logs_camsteer_v6f_tag_retry.out · done/camsteer_v6f_tag_retry | 11-14 03:00 |
| q_cs600_etss300_cs_table (gpuq, GPU 1) | [600 재실행] etss300 cs 행 · symlink 정리 | tmp/gpuq/logs_cs600_etss300_cs_table.out · done/cs600_etss300_cs_table | 11-14 03:02 |
| q_camsteer_tru_invpost_2 (gpuq, GPU 1) | camsteer TRUMANS C25x4 SiF visible (act 세그) 조각 2/3 | tmp/gpuq/logs_camsteer_tru_invpost_2.out · done/camsteer_tru_invpost_2 | 11-14 03:04 |
| q_camsteer_xrc_score_gd_rel (gpuq, GPU 3) | camsteer rc gd_rel 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xrc_score_gd_rel.out · done/camsteer_xrc_score_gd_rel | 11-14 03:06 |
| q_gj3_table_v6 (gpuq, GPU 2) | GJ3 v6 표 → results/20261113_guidance_j3_official | tmp/gpuq/logs_gj3_table_v6.out · done/gj3_table_v6 | 11-14 03:08 |
| q_gj3_table_tru (gpuq, GPU 2) | GJ3 tru 표 → results/20261113_guidance_j3_official | tmp/gpuq/logs_gj3_table_tru.out · done/gj3_table_tru | 11-14 03:10 |
| q_gj3_unlink (gpuq, GPU 3) | GJ3 채점 symlink 정리 (표 둘 다 끝난 뒤) | tmp/gpuq/logs_gj3_unlink.out · done/gj3_unlink | 11-14 03:12 |
| q_camsteer_xrc_score_gdv54 (gpuq, GPU 1) | camsteer rc gdv54 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xrc_score_gdv54.out · done/camsteer_xrc_score_gdv54 | 11-14 03:24 |
| q_camsteer_xrc_score_pm3 (gpuq, GPU 3) | camsteer rc pm3 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xrc_score_pm3.out · done/camsteer_xrc_score_pm3 | 11-14 03:26 |
| q_cs600_etss300_cs_table (gpuq, GPU 1) | [600 재실행] etss300 cs 행 · symlink 정리 | tmp/gpuq/logs_cs600_etss300_cs_table.out · done/cs600_etss300_cs_table | 11-14 03:29 |
| q_ms5_table_vis (gpuq, GPU 2) | ms5 표 재실행 (SiF visible subject-centric · look_at 열 합침) [11-14 seed3: s2·s3 대기 뺌] | tmp/gpuq/logs_ms5_table_vis.out · done/ms5_table_vis | 11-14 03:31 |
| q_ms5tru_pump (gpuq, GPU 1) | ms5 tru 의존 펌프 (98 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5tru_pump.out · done/ms5tru_pump | 11-14 03:33 |
| q_r1010s_prep (gpuq, GPU 1) | R1010 smoke 부분집합 + GT knob fit | tmp/gpuq/logs_r1010s_prep.out · done/r1010s_prep | 11-14 03:35 |
| q_r1010s_comp (gpuq, GPU 1) | R1010 조합 지표 (앞·뒤 절반) | tmp/gpuq/logs_r1010s_comp.out · done/r1010s_comp | 11-14 03:37 |
| q_camsteer_xrc_score_vlmfit (gpuq, GPU 1) | camsteer rc vlmfit 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xrc_score_vlmfit.out · done/camsteer_xrc_score_vlmfit | 11-14 03:45 |
| q_ms5_final3 (gpuq, GPU 3) | ms5 v6 diversity·표·symlink 정리 [11-14 seed 3 개 42·0·1 판, 옛 ms5_final 대체] | tmp/gpuq/logs_ms5_final3.out · done/ms5_final3 | 11-14 03:47 |
| q_r1010_prep (gpuq, GPU 1) | R1010 부분집합 (sub1000·300·200) + GT knob fit (CPU) | tmp/gpuq/logs_r1010_prep.out · done/r1010_prep | 11-14 03:57 |
| q_gj3x_gcache (gpuq, GPU 2) | GJ3x rc·cs scene bank (ESDF cache + guidance npz) | tmp/gpuq/logs_gj3x_gcache.out · done/gj3x_gcache | 11-14 03:59 |
| q_gj3x_score_rc (gpuq, GPU 2) | GJ3x rc 채점 (CLaTr·ESDF·boxSiF·CLaTr-tag) | tmp/gpuq/logs_gj3x_score_rc.out · done/gj3x_score_rc | 11-14 04:01 |
| q_camsteer_xcs_score_et_rel (gpuq, GPU 2) | camsteer cs et_rel 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xcs_score_et_rel.out · done/camsteer_xcs_score_et_rel | 11-14 04:03 |
| q_camsteer_xcs_score_et_ss300 (gpuq, GPU 1) | camsteer cs et_ss300 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xcs_score_et_ss300.out · done/camsteer_xcs_score_et_ss300 | 11-14 04:05 |
| q_r1010s_gen1 (gpuq, GPU 3) | R1010 VLM 출력 → eval (pm3 para/comp/seq/oracle · knob 4 arm) | tmp/gpuq/logs_r1010s_gen1.out · done/r1010s_gen1 | 11-14 04:07 |
| q_r1010_comp (gpuq, GPU 2) | R1010 조합 지표 (앞·뒤 절반) | tmp/gpuq/logs_r1010_comp.out · done/r1010_comp | 11-14 04:12 |
| q_r1010_gen1 (gpuq, GPU 2) | R1010 VLM 출력 → eval (pm3 para/comp/seq/oracle · knob 4 arm) | tmp/gpuq/logs_r1010_gen1.out · done/r1010_gen1 | 11-14 04:18 |
| q_camsteer_xcs_score_gd_rel (gpuq, GPU 2) | camsteer cs gd_rel 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xcs_score_gd_rel.out · done/camsteer_xcs_score_gd_rel | 11-14 04:20 |
| q_gj3x_score_cs (gpuq, GPU 2) | GJ3x cs 채점 (CLaTr·ESDF·boxSiF·CLaTr-tag) | tmp/gpuq/logs_gj3x_score_cs.out · done/gj3x_score_cs | 11-14 04:22 |
| q_r1010s_retr (gpuq, GPU 2) | R1010 검색 baseline (umT5 최근접, CPU) | tmp/gpuq/logs_r1010s_retr.out · done/r1010s_retr | 11-14 04:24 |
| q_r1010s_gen2 (gpuq, GPU 1) | R1010 traj·검색 부분집합 eval | tmp/gpuq/logs_r1010s_gen2.out · done/r1010s_gen2 | 11-14 04:26 |
| q_camsteer_xcs_score_gdv54 (gpuq, GPU 2) | camsteer cs gdv54 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xcs_score_gdv54.out · done/camsteer_xcs_score_gdv54 | 11-14 04:28 |
| newsubj (screen newsubj) | GPU 2 · CineSync 새 subject 6 세그 (cyclist·barrel) ours→etss→gdv54→render | tmp/cinesync/newsubj_1114.out | 끝 = '=== newsubj ... DONE' |
| q_keeper_keep1114_s0 (gpuq, GPU 3) | CineSync keeper keep_1114 (v6) shard 0/3 | tmp/gpuq/logs_keeper_keep1114_s0.out · done/keeper_keep1114_s0 | 11-14 04:30 |
| q_keeper_keep1114_s1 (gpuq, GPU 3) | CineSync keeper keep_1114 (v6) shard 1/3 | tmp/gpuq/logs_keeper_keep1114_s1.out · done/keeper_keep1114_s1 | 11-14 04:32 |
| q_keeper_keep1114_s2 (gpuq, GPU 3) | CineSync keeper keep_1114 (v6) shard 2/3 | tmp/gpuq/logs_keeper_keep1114_s2.out · done/keeper_keep1114_s2 | 11-14 04:34 |
| q_gj3x_infer_rc_all (gpuq, GPU 3) | GJ3x Ours+J3 생성 rc all | tmp/gpuq/logs_gj3x_infer_rc_all.out · done/gj3x_infer_rc_all | 11-14 04:36 |
| q_keeper_keep1114_s0 (gpuq, GPU 2) | CineSync keeper keep_1114 (v6) shard 0/3 | tmp/gpuq/logs_keeper_keep1114_s0.out · done/keeper_keep1114_s0 | 11-14 04:38 |
| q_camsteer_xrc_table_b (gpuq, GPU 1) | camsteer rc 표 (results/20261113_camsteer_rccs/rc.csv) | tmp/gpuq/logs_camsteer_xrc_table_b.out · done/camsteer_xrc_table_b | 11-14 04:40 |
| cs_extra (screen) | CineSync v6 밖 12 편 빌드 mask→gravity→graph→anchors (GPU 3 소량) | tmp/cinesync/build_extra.out · CineSync/_build/build.log | 끝 = '=== build_extra' |
| q_camsteer_xcs_table_b (gpuq, GPU 1) | camsteer cs 표 (results/20261113_camsteer_rccs/cs.csv) | tmp/gpuq/logs_camsteer_xcs_table_b.out · done/camsteer_xcs_table_b | 11-14 04:42 |
| q_r1010s_table (gpuq, GPU 1) | R1010 표 (results/20261114_vlm_suite) | tmp/gpuq/logs_r1010s_table.out · done/r1010s_table | 11-14 04:44 |
| q_camsteer_xcs_score_vlmfit (gpuq, GPU 2) | camsteer cs vlmfit 원래·C25x4 채점 | tmp/gpuq/logs_camsteer_xcs_score_vlmfit.out · done/camsteer_xcs_score_vlmfit | 11-14 04:46 |
| q_r1010_retr (gpuq, GPU 1) | R1010 검색 baseline (umT5 최근접, CPU) | tmp/gpuq/logs_r1010_retr.out · done/r1010_retr | 11-14 04:48 |
| q_r1010_table (gpuq, GPU 3) | R1010 표 (results/20261114_vlm_suite) | tmp/gpuq/logs_r1010_table.out · done/r1010_table | 11-14 04:50 |
| q_keeper_keep1114_s1 (gpuq, GPU 3) | CineSync keeper keep_1114 (v6) shard 1/3 | tmp/gpuq/logs_keeper_keep1114_s1.out · done/keeper_keep1114_s1 | 11-14 04:52 |
| q_keeper_keep1114_s2 (gpuq, GPU 1) | CineSync keeper keep_1114 (v6) shard 2/3 | tmp/gpuq/logs_keeper_keep1114_s2.out · done/keeper_keep1114_s2 | 11-14 04:54 |
| q_gj3x_inv_rc_0 (gpuq, GPU 3) | GJ3x rc SiF visible 조각 0/2 | tmp/gpuq/logs_gj3x_inv_rc_0.out · done/gj3x_inv_rc_0 | 11-14 04:56 |
| q_gj3x_infer_cs_541 (gpuq, GPU 2) | GJ3x Ours+J3 생성 cs 541 | tmp/gpuq/logs_gj3x_infer_cs_541.out · done/gj3x_infer_cs_541 | 11-14 04:58 |
| q_kmore_clip_r (gpuq, GPU 1) | keeper more CLIP 캐시 (02:20 이월) | tmp/gpuq/logs_kmore_clip_r.out · done/kmore_clip_r | 11-14 05:01 |
| q_gj3x_inv_rc_1 (gpuq, GPU 2) | GJ3x rc SiF visible 조각 1/2 | tmp/gpuq/logs_gj3x_inv_rc_1.out · done/gj3x_inv_rc_1 | 11-14 05:03 |
| q_camsteer_xrc_score_et_ss300_b (gpuq, GPU 1) | camsteer rc et_ss300 원래·C25x4 채점 (OOM 재시도, mem 24) | tmp/gpuq/logs_camsteer_xrc_score_et_ss300_b.out · done/camsteer_xrc_score_et_ss300_b | 11-14 05:05 |
| q_r1010_gen2 (gpuq, GPU 1) | R1010 traj·검색 부분집합 eval | tmp/gpuq/logs_r1010_gen2.out · done/r1010_gen2 | 11-14 05:09 |
| q_camsteer_xrc_score_gd_rel_b (gpuq, GPU 1) | camsteer rc gd_rel 원래·C25x4 채점 (OOM 재시도, mem 24) | tmp/gpuq/logs_camsteer_xrc_score_gd_rel_b.out · done/camsteer_xrc_score_gd_rel_b | 11-14 05:11 |
| q_cs600_gdv54_cs_score (gpuq, GPU 3) | [600 재실행] gdv54 cs 채점 (clatr · esdf · box_sif oc_relab · tagclatr cs) | tmp/gpuq/logs_cs600_gdv54_cs_score.out · done/cs600_gdv54_cs_score | 11-14 05:13 |
| q_camsteer_xrc_invpre_0 (gpuq, GPU 1) | camsteer rc 원래 SiF visible 조각 0/2 | tmp/gpuq/logs_camsteer_xrc_invpre_0.out · done/camsteer_xrc_invpre_0 | 11-14 05:15 |
| q_kmore_r0 (gpuq, GPU 3) | keeper more shard 0/6 이월 (02:20, GPU 0~3) | tmp/gpuq/logs_kmore_r0.out · done/kmore_r0 | 11-14 05:17 |
| q_kmore_r1 (gpuq, GPU 1) | keeper more shard 1/6 이월 (02:20, GPU 0~3) | tmp/gpuq/logs_kmore_r1.out · done/kmore_r1 | 11-14 05:21 |
| q_gj3x_infer_cs_fill (gpuq, GPU 3) | GJ3x Ours+J3 생성 cs fill | tmp/gpuq/logs_gj3x_infer_cs_fill.out · done/gj3x_infer_cs_fill | 11-14 05:23 |
| q_gj3x_inv_cs_0 (gpuq, GPU 3) | GJ3x cs SiF visible 조각 0/2 | tmp/gpuq/logs_gj3x_inv_cs_0.out · done/gj3x_inv_cs_0 | 11-14 05:25 |
| q_gj3x_inv_cs_1 (gpuq, GPU 2) | GJ3x cs SiF visible 조각 1/2 | tmp/gpuq/logs_gj3x_inv_cs_1.out · done/gj3x_inv_cs_1 | 11-14 05:27 |
| q_camsteer_xrc_invpost_0 (gpuq, GPU 2) | camsteer rc C25x4 SiF visible (act) 조각 0/2 | tmp/gpuq/logs_camsteer_xrc_invpost_0.out · done/camsteer_xrc_invpost_0 | 11-14 05:29 |
| q_kmore_r2 (gpuq, GPU 1) | keeper more shard 2/6 이월 (02:20, GPU 0~3) | tmp/gpuq/logs_kmore_r2.out · done/kmore_r2 | 11-14 05:31 |
| q_camsteer_xrc_score_gdv54_b (gpuq, GPU 3) | camsteer rc gdv54 원래·C25x4 채점 (OOM 재시도, mem 24) | tmp/gpuq/logs_camsteer_xrc_score_gdv54_b.out · done/camsteer_xrc_score_gdv54_b | 11-14 05:33 |
| q_camsteer_xrc_invpre_1 (gpuq, GPU 1) | camsteer rc 원래 SiF visible 조각 1/2 | tmp/gpuq/logs_camsteer_xrc_invpre_1.out · done/camsteer_xrc_invpre_1 | 11-14 05:35 |
| q_camsteer_xrc_score_pm3_b (gpuq, GPU 3) | camsteer rc pm3 원래·C25x4 채점 (OOM 재시도, mem 24) | tmp/gpuq/logs_camsteer_xrc_score_pm3_b.out · done/camsteer_xrc_score_pm3_b | 11-14 05:39 |
| q_camsteer_xrc_invpost_1 (gpuq, GPU 3) | camsteer rc C25x4 SiF visible (act) 조각 1/2 | tmp/gpuq/logs_camsteer_xrc_invpost_1.out · done/camsteer_xrc_invpost_1 | 11-14 05:41 |
| q_camsteer_xcs_invpre_0 (gpuq, GPU 2) | camsteer cs 원래 SiF visible 조각 0/2 | tmp/gpuq/logs_camsteer_xcs_invpre_0.out · done/camsteer_xcs_invpre_0 | 11-14 05:45 |
| q_camsteer_xcs_invpost_0 (gpuq, GPU 2) | camsteer cs C25x4 SiF visible (act) 조각 0/2 | tmp/gpuq/logs_camsteer_xcs_invpost_0.out · done/camsteer_xcs_invpost_0 | 11-14 05:47 |
| q_camsteer_xcs_invpre_1 (gpuq, GPU 3) | camsteer cs 원래 SiF visible 조각 1/2 | tmp/gpuq/logs_camsteer_xcs_invpre_1.out · done/camsteer_xcs_invpre_1 | 11-14 05:57 |
| q_camsteer_xcs_invpost_1 (gpuq, GPU 3) | camsteer cs C25x4 SiF visible (act) 조각 1/2 | tmp/gpuq/logs_camsteer_xcs_invpost_1.out · done/camsteer_xcs_invpost_1 | 11-14 05:59 |
| q_kmore_r3 (gpuq, GPU 2) | keeper more shard 3/6 이월 (02:20, GPU 0~3) | tmp/gpuq/logs_kmore_r3.out · done/kmore_r3 | 11-14 06:01 |
| q_camsteer_xrc_score_vlmfit_b (gpuq, GPU 2) | camsteer rc vlmfit 원래·C25x4 채점 (OOM 재시도, mem 24) | tmp/gpuq/logs_camsteer_xrc_score_vlmfit_b.out · done/camsteer_xrc_score_vlmfit_b | 11-14 06:05 |
| q_camsteer_xcs_score_et_ss300_b (gpuq, GPU 1) | camsteer cs et_ss300 원래·C25x4 채점 (OOM 재시도, mem 24) | tmp/gpuq/logs_camsteer_xcs_score_et_ss300_b.out · done/camsteer_xcs_score_et_ss300_b | 11-14 06:07 |
| q_kmore_r4 (gpuq, GPU 2) | keeper more shard 4/6 이월 (02:20, GPU 0~3) | tmp/gpuq/logs_kmore_r4.out · done/kmore_r4 | 11-14 06:09 |
| q_kmore_r5 (gpuq, GPU 3) | keeper more shard 5/6 이월 (02:20, GPU 0~3) | tmp/gpuq/logs_kmore_r5.out · done/kmore_r5 | 11-14 06:12 |
| q_x05_rc_score_2 (gpuq, GPU 2) | scale05 rc ESDF·boxSiF (재시도) | tmp/gpuq/logs_x05_rc_score_2.out · done/x05_rc_score_2 | 11-14 06:14 |
| q_gj3_inv_v6_0 (gpuq, GPU 2) | GJ3 SiF visible v6 조각 0/3 | tmp/gpuq/logs_gj3_inv_v6_0.out · done/gj3_inv_v6_0 | 11-14 06:16 |
| q_gj3_inv_v6_1 (gpuq, GPU 3) | GJ3 SiF visible v6 조각 1/3 | tmp/gpuq/logs_gj3_inv_v6_1.out · done/gj3_inv_v6_1 | 11-14 06:18 |
| q_camsteer_srccam_inv_1 (gpuq, GPU 1) | Source camera v6 SiF visible 조각 1/3 | tmp/gpuq/logs_camsteer_srccam_inv_1.out · done/camsteer_srccam_inv_1 | 11-14 06:20 |
| q_mpds_f10_score (gpuq, GPU 2) | MathPreset 데이터량 10% v6 채점 (r878 clatr·esdf · box_sif · tag) | tmp/gpuq/logs_mpds_f10_score.out · done/mpds_f10_score | 11-14 06:34 |
| q_mpds_f25_score (gpuq, GPU 2) | MathPreset 데이터량 25% v6 채점 (r878 clatr·esdf · box_sif · tag) | tmp/gpuq/logs_mpds_f25_score.out · done/mpds_f25_score | 11-14 06:36 |
| q_mpds_f50_score (gpuq, GPU 3) | MathPreset 데이터량 50% v6 채점 (r878 clatr·esdf · box_sif · tag) | tmp/gpuq/logs_mpds_f50_score.out · done/mpds_f50_score | 11-14 06:43 |
| q_mpds_f10n_score (gpuq, GPU 2) | MathPreset 데이터량 10%_frac10_nocap v6 채점 (r878 clatr·esdf · box_sif · tag) | tmp/gpuq/logs_mpds_f10n_score.out · done/mpds_f10n_score | 11-14 06:52 |
| q_mpds_f25n_score (gpuq, GPU 3) | MathPreset 데이터량 25%_frac25_nocap v6 채점 (r878 clatr·esdf · box_sif · tag) | tmp/gpuq/logs_mpds_f25n_score.out · done/mpds_f25n_score | 11-14 06:54 |
| q_mpds_f50n_score (gpuq, GPU 2) | MathPreset 데이터량 50%_frac50_nocap v6 채점 (r878 clatr·esdf · box_sif · tag) | tmp/gpuq/logs_mpds_f50n_score.out · done/mpds_f50n_score | 11-14 06:56 |
| q_mpds_f100n_score (gpuq, GPU 3) | MathPreset 데이터량 100%_frac100_nocap v6 채점 (r878 clatr·esdf · box_sif · tag) | tmp/gpuq/logs_mpds_f100n_score.out · done/mpds_f100n_score | 11-14 07:04 |
| q_cs600_vlm (gpuq, GPU 1) | CineScene 600 VLM (cs1vlm 서버 · 새 59 vlmcap · release tag 문장 59) → 서버 내림 | tmp/gpuq/logs_cs600_vlm.out · done/cs600_vlm | 11-14 07:10 |
| q_ms5_et_ss300_s42_score (gpuq, GPU 3) | ms5 et_ss300 s42 (기존) 채점 | tmp/gpuq/logs_ms5_et_ss300_s42_score.out · done/ms5_et_ss300_s42_score | 11-14 07:12 |
| q_gj3_inv_v6_2 (gpuq, GPU 2) | GJ3 SiF visible v6 조각 2/3 | tmp/gpuq/logs_gj3_inv_v6_2.out · done/gj3_inv_v6_2 | 11-14 07:14 |
| q_camsteer_srccam_inv_2 (gpuq, GPU 1) | Source camera v6 SiF visible 조각 2/3 | tmp/gpuq/logs_camsteer_srccam_inv_2.out · done/camsteer_srccam_inv_2 | 11-14 07:18 |
| q_ms5_gd_rel_s42_merge_score (gpuq, GPU 2) | ms5 gd_rel s42 merge+채점 | tmp/gpuq/logs_ms5_gd_rel_s42_merge_score.out · done/ms5_gd_rel_s42_merge_score | 11-14 07:20 |
| q_gj3_inv_tru_0 (gpuq, GPU 3) | GJ3 SiF visible tru 조각 0/3 | tmp/gpuq/logs_gj3_inv_tru_0.out · done/gj3_inv_tru_0 | 11-14 07:22 |
| q_ms5_gd_rel_s0_score (gpuq, GPU 3) | ms5 gd_rel s0 (기존) 채점 | tmp/gpuq/logs_ms5_gd_rel_s0_score.out · done/ms5_gd_rel_s0_score | 11-14 07:31 |
| q_ms5_gd_rel_s1_merge_score (gpuq, GPU 2) | ms5 gd_rel s1 merge+채점 | tmp/gpuq/logs_ms5_gd_rel_s1_merge_score.out · done/ms5_gd_rel_s1_merge_score | 11-14 07:35 |
| q_x05_cs_score_2 (gpuq, GPU 2) | scale05 cs ESDF·boxSiF (재시도) | tmp/gpuq/logs_x05_cs_score_2.out · done/x05_cs_score_2 | 11-14 07:37 |
| q_camsteer_inv_0 (gpuq, GPU 1) | camsteer pilot SiF visible 13 arm 조각 0/3 | tmp/gpuq/logs_camsteer_inv_0.out · done/camsteer_inv_0 | 11-14 07:39 |
| q_ms5_gdv54_s42_merge_score (gpuq, GPU 3) | ms5 gdv54 s42 merge+채점 | tmp/gpuq/logs_ms5_gdv54_s42_merge_score.out · done/ms5_gdv54_s42_merge_score | 11-14 07:43 |
| q_gj3_inv_tru_1 (gpuq, GPU 3) | GJ3 SiF visible tru 조각 1/3 | tmp/gpuq/logs_gj3_inv_tru_1.out · done/gj3_inv_tru_1 | 11-14 07:47 |
| q_ms5_gdv54_s0_score (gpuq, GPU 2) | ms5 gdv54 s0 (기존) 채점 | tmp/gpuq/logs_ms5_gdv54_s0_score.out · done/ms5_gdv54_s0_score | 11-14 07:49 |
| q_gj3_inv_tru_2 (gpuq, GPU 2) | GJ3 SiF visible tru 조각 2/3 | tmp/gpuq/logs_gj3_inv_tru_2.out · done/gj3_inv_tru_2 | 11-14 08:05 |
| q_camsteer_inv_1 (gpuq, GPU 1) | camsteer pilot SiF visible 13 arm 조각 1/3 | tmp/gpuq/logs_camsteer_inv_1.out · done/camsteer_inv_1 | 11-14 08:09 |
| q_ms5_gdv54_s1_merge_score (gpuq, GPU 2) | ms5 gdv54 s1 merge+채점 | tmp/gpuq/logs_ms5_gdv54_s1_merge_score.out · done/ms5_gdv54_s1_merge_score | 11-14 08:17 |
| q_ms5_vlmfit_bank_p0 (gpuq, GPU 2) | ms5 vlmfit 새 (영상,anchor,preset) fit 조각 0/3 | tmp/gpuq/logs_ms5_vlmfit_bank_p0.out · done/ms5_vlmfit_bank_p0 | 11-14 08:26 |
| q_camsteer_inv_2 (gpuq, GPU 1) | camsteer pilot SiF visible 13 arm 조각 2/3 | tmp/gpuq/logs_camsteer_inv_2.out · done/camsteer_inv_2 | 11-14 08:30 |
| q_mpds_f10_inv_0 (gpuq, GPU 3) | MathPreset 데이터량 10% SiF visible 조각 0/3 | tmp/gpuq/logs_mpds_f10_inv_0.out · done/mpds_f10_inv_0 | 11-14 08:32 |
| q_ms5_gdv54_s42_merge_score (gpuq, GPU 2) | ms5 gdv54 s42 merge+채점 | tmp/gpuq/logs_ms5_gdv54_s42_merge_score.out · done/ms5_gdv54_s42_merge_score | 11-14 08:42 |
| q_ms5_vlmfit_bank_p1 (gpuq, GPU 2) | ms5 vlmfit 새 (영상,anchor,preset) fit 조각 1/3 | tmp/gpuq/logs_ms5_vlmfit_bank_p1.out · done/ms5_vlmfit_bank_p1 | 11-14 08:46 |
| q_mpds_f10_inv_1 (gpuq, GPU 1) | MathPreset 데이터량 10% SiF visible 조각 1/3 | tmp/gpuq/logs_mpds_f10_inv_1.out · done/mpds_f10_inv_1 | 11-14 08:50 |
| q_mpds_f10_inv_2 (gpuq, GPU 3) | MathPreset 데이터량 10% SiF visible 조각 2/3 | tmp/gpuq/logs_mpds_f10_inv_2.out · done/mpds_f10_inv_2 | 11-14 08:52 |
| q_ms5_gt_sref_score (gpuq, GPU 2) | ms5 gt 참고행 채점 | tmp/gpuq/logs_ms5_gt_sref_score.out · done/ms5_gt_sref_score | 11-14 09:06 |
| q_mpds_f25_inv_0 (gpuq, GPU 1) | MathPreset 데이터량 25% SiF visible 조각 0/3 | tmp/gpuq/logs_mpds_f25_inv_0.out · done/mpds_f25_inv_0 | 11-14 09:10 |
| q_mpds_f25_inv_1 (gpuq, GPU 2) | MathPreset 데이터량 25% SiF visible 조각 1/3 | tmp/gpuq/logs_mpds_f25_inv_1.out · done/mpds_f25_inv_1 | 11-14 09:16 |
| q_mpds_f25_inv_2 (gpuq, GPU 3) | MathPreset 데이터량 25% SiF visible 조각 2/3 | tmp/gpuq/logs_mpds_f25_inv_2.out · done/mpds_f25_inv_2 | 11-14 09:27 |
| q_mpds_f50_inv_0 (gpuq, GPU 1) | MathPreset 데이터량 50% SiF visible 조각 0/3 | tmp/gpuq/logs_mpds_f50_inv_0.out · done/mpds_f50_inv_0 | 11-14 09:37 |
| q_ms5_srccam_sref_score (gpuq, GPU 2) | ms5 srccam 참고행 채점 | tmp/gpuq/logs_ms5_srccam_sref_score.out · done/ms5_srccam_sref_score | 11-14 09:39 |
| q_ms5_vlmfit_bank_p2 (gpuq, GPU 3) | ms5 vlmfit 새 (영상,anchor,preset) fit 조각 2/3 | tmp/gpuq/logs_ms5_vlmfit_bank_p2.out · done/ms5_vlmfit_bank_p2 | 11-14 09:43 |
| q_ms5_vlmfit_fix (gpuq, GPU 3) | ms5 vlmfit seed 별 llmfit(1차) + 실패 재fit | tmp/gpuq/logs_ms5_vlmfit_fix.out · done/ms5_vlmfit_fix | 11-14 09:55 |
| q_mpds_f50_inv_1 (gpuq, GPU 2) | MathPreset 데이터량 50% SiF visible 조각 1/3 | tmp/gpuq/logs_mpds_f50_inv_1.out · done/mpds_f50_inv_1 | 11-14 10:01 |
| q_mpds_f50_inv_2 (gpuq, GPU 1) | MathPreset 데이터량 50% SiF visible 조각 2/3 | tmp/gpuq/logs_mpds_f50_inv_2.out · done/mpds_f50_inv_2 | 11-14 10:07 |
| q_mpds_f10n_inv_0 (gpuq, GPU 3) | MathPreset 데이터량 10%_frac10_nocap SiF visible 조각 0/3 | tmp/gpuq/logs_mpds_f10n_inv_0.out · done/mpds_f10n_inv_0 | 11-14 10:16 |
| q_mpds_f10n_inv_1 (gpuq, GPU 2) | MathPreset 데이터량 10%_frac10_nocap SiF visible 조각 1/3 | tmp/gpuq/logs_mpds_f10n_inv_1.out · done/mpds_f10n_inv_1 | 11-14 10:22 |
| q_mpds_f10n_inv_2 (gpuq, GPU 1) | MathPreset 데이터량 10%_frac10_nocap SiF visible 조각 2/3 | tmp/gpuq/logs_mpds_f10n_inv_2.out · done/mpds_f10n_inv_2 | 11-14 10:32 |
| q_mpds_f25n_inv_0 (gpuq, GPU 3) | MathPreset 데이터량 25%_frac25_nocap SiF visible 조각 0/3 | tmp/gpuq/logs_mpds_f25n_inv_0.out · done/mpds_f25n_inv_0 | 11-14 10:36 |
| q_mpds_f50_inv_1 (gpuq, GPU 2) | MathPreset 데이터량 50% SiF visible 조각 1/3 | tmp/gpuq/logs_mpds_f50_inv_1.out · done/mpds_f50_inv_1 | 11-14 10:59 |
| q_mpds_f25n_inv_1 (gpuq, GPU 1) | MathPreset 데이터량 25%_frac25_nocap SiF visible 조각 1/3 | tmp/gpuq/logs_mpds_f25n_inv_1.out · done/mpds_f25n_inv_1 | 11-14 11:01 |
| q_mpds_f25n_inv_2 (gpuq, GPU 3) | MathPreset 데이터량 25%_frac25_nocap SiF visible 조각 2/3 | tmp/gpuq/logs_mpds_f25n_inv_2.out · done/mpds_f25n_inv_2 | 11-14 11:09 |
| q_mpds_f50n_inv_0 (gpuq, GPU 2) | MathPreset 데이터량 50%_frac50_nocap SiF visible 조각 0/3 | tmp/gpuq/logs_mpds_f50n_inv_0.out · done/mpds_f50n_inv_0 | 11-14 11:19 |
| q_mpds_f50n_inv_1 (gpuq, GPU 1) | MathPreset 데이터량 50%_frac50_nocap SiF visible 조각 1/3 | tmp/gpuq/logs_mpds_f50n_inv_1.out · done/mpds_f50n_inv_1 | 11-14 11:27 |
| q_cs600_sota (gpuq, GPU 3) | CineScene 600 molmo2 → Ours 새 59 (ours_s42 에 추가) → tag_text·ref·etrel·gdrel 새 59 → inviewq (cs600_inv_*) → score·tagclatr (sota_*_n600) | tmp/gpuq/logs_cs600_sota.out · done/cs600_sota | 11-14 11:31 |
| q_ms5_vlmfit_s42_infer_score (gpuq, GPU 3) | ms5 vlmfit s42 추론+채점 | tmp/gpuq/logs_ms5_vlmfit_s42_infer_score.out · done/ms5_vlmfit_s42_infer_score | 11-14 11:52 |
| q_ms5_vlmfit_s0_infer_score (gpuq, GPU 3) | ms5 vlmfit s0 추론+채점 | tmp/gpuq/logs_ms5_vlmfit_s0_infer_score.out · done/ms5_vlmfit_s0_infer_score | 11-14 11:54 |
| q_mpds_f50n_inv_2 (gpuq, GPU 2) | MathPreset 데이터량 50%_frac50_nocap SiF visible 조각 2/3 | tmp/gpuq/logs_mpds_f50n_inv_2.out · done/mpds_f50n_inv_2 | 11-14 11:56 |
| q_mpds_f100n_inv_0 (gpuq, GPU 1) | MathPreset 데이터량 100%_frac100_nocap SiF visible 조각 0/3 | tmp/gpuq/logs_mpds_f100n_inv_0.out · done/mpds_f100n_inv_0 | 11-14 11:58 |
| q_newsubj_extra_1114c (gpuq, GPU 3) | v6 밖 2 세그 (adde7f77 track_push_in_arc_right · 2f37b4a9 push_in_arc_left) Ours·E.T.·GenDoP + 렌더 (사용자 11-14) | tmp/gpuq/logs_newsubj_extra_1114c.out · done/newsubj_extra_1114c | 11-14 12:00 |
| q_ms5_vlmfit_s1_infer_score (gpuq, GPU 3) | ms5 vlmfit s1 추론+채점 | tmp/gpuq/logs_ms5_vlmfit_s1_infer_score.out · done/ms5_vlmfit_s1_infer_score | 11-14 12:02 |
| q_mpds_f100n_inv_1 (gpuq, GPU 3) | MathPreset 데이터량 100%_frac100_nocap SiF visible 조각 1/3 | tmp/gpuq/logs_mpds_f100n_inv_1.out · done/mpds_f100n_inv_1 | 11-14 12:15 |
| q_mpds_f100n_inv_2 (gpuq, GPU 2) | MathPreset 데이터량 100%_frac100_nocap SiF visible 조각 2/3 | tmp/gpuq/logs_mpds_f100n_inv_2.out · done/mpds_f100n_inv_2 | 11-14 12:17 |
| q_cs600_inv_ours_s42_0 (gpuq, GPU 1) | CineScene_n600 SiF visible ours_s42 조각 0/2 | tmp/gpuq/logs_cs600_inv_ours_s42_0.out · done/cs600_inv_ours_s42_0 | 11-14 12:21 |
| q_ms5_inv_ours_s0_c0 (gpuq, GPU 3) | ms5 SiF visible (oc 3,515) ours s0 조각 0/3 | tmp/gpuq/logs_ms5_inv_ours_s0_c0.out · done/ms5_inv_ours_s0_c0 | 11-14 12:35 |
| q_gj3x_comb_cs (gpuq, GPU 2) | GJ3x cs 합치기 (dC 확인) | tmp/gpuq/logs_gj3x_comb_cs.out · done/gj3x_comb_cs | 11-14 12:46 |
| q_gj3x_comb_cs (gpuq, GPU 2) | GJ3x cs 합치기 (dC 확인) | tmp/gpuq/logs_gj3x_comb_cs.out · done/gj3x_comb_cs | 11-14 12:48 |
| q_gj3x_comb_cs (gpuq, GPU 2) | GJ3x cs 합치기 (dC 확인) | tmp/gpuq/logs_gj3x_comb_cs.out · done/gj3x_comb_cs | 11-14 12:50 |
| q_gj3demo_render (gpuq, GPU 1) | J3 guidance demo 후보 9 세그 depth warp (사용자 11-14) | tmp/gpuq/logs_gj3demo_render.out · done/gj3demo_render | 11-14 12:52 |
| q_cs600_gdv54_cs_inv_0 (gpuq, GPU 1) | [600 재실행] gdv54 cs SiF visible 조각 0/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_0.out · done/cs600_gdv54_cs_inv_0 | 11-14 12:54 |
| q_cs600_gdv54_cs_inv_0 (gpuq, GPU 1) | [600 재실행] gdv54 cs SiF visible 조각 0/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_0.out · done/cs600_gdv54_cs_inv_0 | 11-14 12:56 |
| q_cs600_gdv54_cs_inv_0 (gpuq, GPU 1) | [600 재실행] gdv54 cs SiF visible 조각 0/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_0.out · done/cs600_gdv54_cs_inv_0 | 11-14 12:58 |
| q_cs600_gdv54_cs_inv_1 (gpuq, GPU 1) | [600 재실행] gdv54 cs SiF visible 조각 1/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_1.out · done/cs600_gdv54_cs_inv_1 | 11-14 13:00 |
| q_cs600_gdv54_cs_inv_1 (gpuq, GPU 1) | [600 재실행] gdv54 cs SiF visible 조각 1/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_1.out · done/cs600_gdv54_cs_inv_1 | 11-14 13:02 |
| q_fg_inv_cs_vlm_srccam_0 (gpuq, GPU 1) | R1002 SiF visible SrcCam_cs_r1002 조각 0/2 | tmp/gpuq/logs_fg_inv_cs_vlm_srccam_0.out · done/fg_inv_cs_vlm_srccam_0 | 11-14 13:03 |
| q_fg_inv_cs_vlm_srccam_1 (gpuq, GPU 2) | R1002 SiF visible SrcCam_cs_r1002 조각 1/2 | tmp/gpuq/logs_fg_inv_cs_vlm_srccam_1.out · done/fg_inv_cs_vlm_srccam_1 | 11-14 13:06 |
| q_gj3x_score_cs (gpuq, GPU 3) | GJ3x cs 채점 (CLaTr·ESDF·boxSiF·CLaTr-tag) | tmp/gpuq/logs_gj3x_score_cs.out · done/gj3x_score_cs | 11-14 13:08 |
| q_gj3x_score_cs (gpuq, GPU 3) | GJ3x cs 채점 (CLaTr·ESDF·boxSiF·CLaTr-tag) | tmp/gpuq/logs_gj3x_score_cs.out · done/gj3x_score_cs | 11-14 13:10 |
| q_gj3x_score_cs (gpuq, GPU 3) | GJ3x cs 채점 (CLaTr·ESDF·boxSiF·CLaTr-tag) | tmp/gpuq/logs_gj3x_score_cs.out · done/gj3x_score_cs | 11-14 13:12 |
| q_gj3x_inv_cs_0 (gpuq, GPU 3) | GJ3x cs SiF visible 조각 0/2 | tmp/gpuq/logs_gj3x_inv_cs_0.out · done/gj3x_inv_cs_0 | 11-14 13:14 |
| q_gj3x_inv_cs_0 (gpuq, GPU 3) | GJ3x cs SiF visible 조각 0/2 | tmp/gpuq/logs_gj3x_inv_cs_0.out · done/gj3x_inv_cs_0 | 11-14 13:16 |
| q_gj3x_inv_cs_0 (gpuq, GPU 3) | GJ3x cs SiF visible 조각 0/2 | tmp/gpuq/logs_gj3x_inv_cs_0.out · done/gj3x_inv_cs_0 | 11-14 13:18 |
| q_gj3x_inv_cs_1 (gpuq, GPU 3) | GJ3x cs SiF visible 조각 1/2 | tmp/gpuq/logs_gj3x_inv_cs_1.out · done/gj3x_inv_cs_1 | 11-14 13:20 |
| q_fg_cs_srccam_table (gpuq, GPU 1) | [fill-gaps] CineScene Source camera 행 표 → results/20261113_rccs_srccam/ | tmp/gpuq/logs_fg_cs_srccam_table.out · done/fg_cs_srccam_table | 11-14 13:22 |
| q_newsubj_1114e (gpuq, GPU 1) | keeper 3 세그 (3c9b3c3b track_crane_up · 2f37b4a9 track_dolly_in · 370548b3 track_pedestal_up_dolly_in) Ours·E.T. A+OBB·GenDoP 영상 + 렌더 (사용자 11-14) | tmp/gpuq/logs_newsubj_1114e.out · done/newsubj_1114e | 11-14 13:24 |
| q_newsubj_1114f (gpuq, GPU 2) | keeper 7 세그 (4f76ed25 cyclist ×3 · 5d78beac track_crane_up · 5dd853fe woman ×2 · 65c389bb track_push_in_arc_left) (사용자 11-14) | tmp/gpuq/logs_newsubj_1114f.out · done/newsubj_1114f | 11-14 13:26 |
| q_fg_cs_srccam_table (gpuq, GPU 3) | [fill-gaps] CineScene Source camera 행 표 → results/20261113_rccs_srccam/ | tmp/gpuq/logs_fg_cs_srccam_table.out · done/fg_cs_srccam_table | 11-14 13:28 |
| q_fg_cs_srccam_table (gpuq, GPU 3) | [fill-gaps] CineScene Source camera 행 표 → results/20261113_rccs_srccam/ | tmp/gpuq/logs_fg_cs_srccam_table.out · done/fg_cs_srccam_table | 11-14 13:30 |
| q_newsubj_1114g (gpuq, GPU 2) | 370548b3 track push in crane up (사용자 문장, 11-14) | tmp/gpuq/logs_newsubj_1114g.out · done/newsubj_1114g | 11-14 13:32 |
| q_newsubj_1114f (gpuq, GPU 1) | keeper 7 세그 (4f76ed25 cyclist ×3 · 5d78beac track_crane_up · 5dd853fe woman ×2 · 65c389bb track_push_in_arc_left) (사용자 11-14) | tmp/gpuq/logs_newsubj_1114f.out · done/newsubj_1114f | 11-14 13:33 |
| q_maskdil_a02c24d4 (gpuq, GPU 1) | a02c24d4 dynamic mask 넓혀 Ours depth warp 비교 (원·8px·16px × 세그 3) (사용자 11-14) | tmp/gpuq/logs_maskdil_a02c24d4.out · done/maskdil_a02c24d4 | 11-14 13:35 |
| q_fg_cs_srccam_score (gpuq, GPU 2) | [fill-gaps] CineScene n600 Source camera 채점 | tmp/gpuq/logs_fg_cs_srccam_score.out · done/fg_cs_srccam_score | 11-14 13:37 |
| q_gj3x_inv_cs_1 (gpuq, GPU 3) | GJ3x cs SiF visible 조각 1/2 | tmp/gpuq/logs_gj3x_inv_cs_1.out · done/gj3x_inv_cs_1 | 11-14 13:39 |
| q_newsubj_1114f (gpuq, GPU 1) | keeper 7 세그 (4f76ed25 cyclist ×3 · 5d78beac track_crane_up · 5dd853fe woman ×2 · 65c389bb track_push_in_arc_left) (사용자 11-14) | tmp/gpuq/logs_newsubj_1114f.out · done/newsubj_1114f | 11-14 13:41 |
| q_gj3x_inv_cs_1 (gpuq, GPU 3) | GJ3x cs SiF visible 조각 1/2 | tmp/gpuq/logs_gj3x_inv_cs_1.out · done/gj3x_inv_cs_1 | 11-14 13:43 |
| q_fg_cs_srccam_table (gpuq, GPU 1) | [fill-gaps] CineScene Source camera 행 표 → results/20261113_rccs_srccam/ | tmp/gpuq/logs_fg_cs_srccam_table.out · done/fg_cs_srccam_table | 11-14 13:45 |
| q_r1002m_cs600_vlm (gpuq, GPU 1) | R1002 CineScene 600 VLM preset (2fps, 새 59 이어서) | tmp/gpuq/logs_r1002m_cs600_vlm.out · done/r1002m_cs600_vlm | 11-14 13:47 |
| q_ms5x_smoke (gpuq, GPU 2) | ms5x (rc·cs·tru) smoke — rc·tru 12 세그 생성·채점·inview, 통과해야 pump 가 본 job 을 넣음 | tmp/gpuq/logs_ms5x_smoke.out · done/ms5x_smoke | 11-14 13:49 |
| q_ms5rc_vlm (gpuq, GPU 3) | ms5 rc VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5rc_vlm.out · done/ms5rc_vlm | 11-14 13:51 |
| q_ms5cs_vlm (gpuq, GPU 1) | ms5 cs VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5cs_vlm.out · done/ms5cs_vlm | 11-14 13:53 |
| q_r1002m_cs600_score_pm3 (gpuq, GPU 2) | R1002 CineScene600 VLM+MathPreset 채점 | tmp/gpuq/logs_r1002m_cs600_score_pm3.out · done/r1002m_cs600_score_pm3 | 11-14 13:55 |
| q_r1002m_cs600_inv_cs_vlm_pm3_0 (gpuq, GPU 3) | R1002 SiF visible PresetMath3_vlm_cs 조각 0/2 | tmp/gpuq/logs_r1002m_cs600_inv_cs_vlm_pm3_0.out · done/r1002m_cs600_inv_cs_vlm_pm3_0 | 11-14 14:02 |
| q_r1002m_cs600_inv_cs_vlm_pm3_1 (gpuq, GPU 1) | R1002 SiF visible PresetMath3_vlm_cs 조각 1/2 | tmp/gpuq/logs_r1002m_cs600_inv_cs_vlm_pm3_1.out · done/r1002m_cs600_inv_cs_vlm_pm3_1 | 11-14 14:04 |
| q_r1002m_cs600_score_lf (gpuq, GPU 1) | R1002 CineScene600 VLM+fitting 채점 | tmp/gpuq/logs_r1002m_cs600_score_lf.out · done/r1002m_cs600_score_lf | 11-14 14:06 |
| q_r1002m_cs600_inv_cs_vlm_lf_0 (gpuq, GPU 2) | R1002 SiF visible VLMFit_cs_r1002 조각 0/2 | tmp/gpuq/logs_r1002m_cs600_inv_cs_vlm_lf_0.out · done/r1002m_cs600_inv_cs_vlm_lf_0 | 11-14 14:08 |
| q_ablc_infer (gpuq, GPU 2) | ablation 충돌 항만 C_3x 생성 (충돌 212 세그, J3 와 같은 보폭·reg 0) | tmp/gpuq/logs_ablc_infer.out · done/ablc_infer | 11-14 14:10 |
| q_cs600_gdv54_cs_infer (gpuq, GPU 3) | [600 재실행] GenDoP 영상 ss ep50 cs x600 추론 (scene_scale) · CLIP 캐시 새로 (depth raw) | tmp/gpuq/logs_cs600_gdv54_cs_infer.out · done/cs600_gdv54_cs_infer | 11-14 14:12 |
| q_cs600_gdv54_cs_score (gpuq, GPU 3) | [600 재실행] gdv54 cs 채점 (clatr · esdf · box_sif oc_relab · tagclatr cs) | tmp/gpuq/logs_cs600_gdv54_cs_score.out · done/cs600_gdv54_cs_score | 11-14 14:14 |
| q_ablc_post (gpuq, GPU 3) | ablation C_3x combine·nanfix·merge (CPU) | tmp/gpuq/logs_ablc_post.out · done/ablc_post | 11-14 14:22 |
| q_ablc_post (gpuq, GPU 3) | ablation C_3x combine·nanfix·merge (CPU) | tmp/gpuq/logs_ablc_post.out · done/ablc_post | 11-14 14:24 |
| q_ablc_score (gpuq, GPU 1) | ablation C_3x 채점 (merged·sub: CLaTr·traj·scene) | tmp/gpuq/logs_ablc_score.out · done/ablc_score | 11-14 14:26 |
| q_ablc_boxsif (gpuq, GPU 2) | ablation C_3x box SiF (CPU) | tmp/gpuq/logs_ablc_boxsif.out · done/ablc_boxsif | 11-14 14:28 |
| q_ablc_inv (gpuq, GPU 3) | ablation SiF visible — 충돌∩oc 161 세그, C_3x · J3 sweep (나머지는 base) | tmp/gpuq/logs_ablc_inv.out · done/ablc_inv | 11-14 14:30 |
| q_tru_j3_tagclatr (gpuq, GPU 1) | TRUMANS Ours+J3 CLaTr-Tag (빈 칸 채우기, 사용자 11-14) | tmp/gpuq/logs_tru_j3_tagclatr.out · done/tru_j3_tagclatr | 11-14 14:32 |
| q_cs600_gdv54_cs_inv_0 (gpuq, GPU 1) | [600 재실행] gdv54 cs SiF visible 조각 0/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_0.out · done/cs600_gdv54_cs_inv_0 | 11-14 14:34 |
| q_ablc_table (gpuq, GPU 2) | ablation C_3x 표 | tmp/gpuq/logs_ablc_table.out · done/ablc_table | 11-14 14:36 |
| q_cs600_gdv54_cs_inv_1 (gpuq, GPU 2) | [600 재실행] gdv54 cs SiF visible 조각 1/2 | tmp/gpuq/logs_cs600_gdv54_cs_inv_1.out · done/cs600_gdv54_cs_inv_1 | 11-14 14:38 |
| q_gj3x_infer_cs_541 (gpuq, GPU 3) | GJ3x Ours+J3 생성 cs 541 | tmp/gpuq/logs_gj3x_infer_cs_541.out · done/gj3x_infer_cs_541 | 11-14 14:40 |
| q_gj3x_infer_cs_fill (gpuq, GPU 3) | GJ3x Ours+J3 생성 cs fill | tmp/gpuq/logs_gj3x_infer_cs_fill.out · done/gj3x_infer_cs_fill | 11-14 14:42 |
| q_abl10_infer_c (gpuq, GPU 3) | ablation 10x 충돌 항만 C_10x 생성 (충돌 212) | tmp/gpuq/logs_abl10_infer_c.out · done/abl10_infer_c | 11-14 14:46 |
| q_abl10_infer_j (gpuq, GPU 1) | ablation 10x 충돌+reg J3_10x 생성 (충돌 212) | tmp/gpuq/logs_abl10_infer_j.out · done/abl10_infer_j | 11-14 14:55 |
| q_gj3x_comb_cs (gpuq, GPU 3) | GJ3x cs 합치기 (dC 확인) | tmp/gpuq/logs_gj3x_comb_cs.out · done/gj3x_comb_cs | 11-14 14:57 |
| q_gj3x_score_cs (gpuq, GPU 3) | GJ3x cs 채점 (CLaTr·ESDF·boxSiF·CLaTr-tag) | tmp/gpuq/logs_gj3x_score_cs.out · done/gj3x_score_cs | 11-14 14:59 |
| q_gj3x_inv_cs_0 (gpuq, GPU 3) | GJ3x cs SiF visible 조각 0/2 | tmp/gpuq/logs_gj3x_inv_cs_0.out · done/gj3x_inv_cs_0 | 11-14 15:01 |
| q_gj3x_inv_cs_1 (gpuq, GPU 2) | GJ3x cs SiF visible 조각 1/2 | tmp/gpuq/logs_gj3x_inv_cs_1.out · done/gj3x_inv_cs_1 | 11-14 15:03 |
| q_cs_pm3_gen (gpuq, GPU 1) | CineScene VLM+MathPreset (pm3, ReCam 과 같은 판) 생성 n600 | tmp/gpuq/logs_cs_pm3_gen.out · done/cs_pm3_gen | 11-14 15:05 |
| q_abl10_post (gpuq, GPU 1) | ablation 10x combine·nanfix·merge | tmp/gpuq/logs_abl10_post.out · done/abl10_post | 11-14 15:07 |
| q_abl10_score (gpuq, GPU 1) | ablation 10x 채점 | tmp/gpuq/logs_abl10_score.out · done/abl10_score | 11-14 15:09 |
| q_abl10_boxsif (gpuq, GPU 1) | ablation 10x box SiF | tmp/gpuq/logs_abl10_boxsif.out · done/abl10_boxsif | 11-14 15:11 |
| q_abl10_inv (gpuq, GPU 1) | ablation 10x SiF visible (충돌∩oc 161) | tmp/gpuq/logs_abl10_inv.out · done/abl10_inv | 11-14 15:13 |
| q_cs_pm3_score (gpuq, GPU 3) | CineScene VLM+MathPreset 채점 | tmp/gpuq/logs_cs_pm3_score.out · done/cs_pm3_score | 11-14 15:15 |
| q_cs600_gdv54_cs_table (gpuq, GPU 3) | [600 재실행] gdv54 cs 행 · symlink 정리 | tmp/gpuq/logs_cs600_gdv54_cs_table.out · done/cs600_gdv54_cs_table | 11-14 15:17 |
| q_cs_pm3_inv_0 (gpuq, GPU 1) | CineScene VLM+MathPreset SiF visible 조각 0/2 | tmp/gpuq/logs_cs_pm3_inv_0.out · done/cs_pm3_inv_0 | 11-14 15:21 |
| q_cs_pm3_inv_1 (gpuq, GPU 3) | CineScene VLM+MathPreset SiF visible 조각 1/2 | tmp/gpuq/logs_cs_pm3_inv_1.out · done/cs_pm3_inv_1 | 11-14 15:23 |
| q_r1002m_cs600_inv_cs_vlm_lf_1 (gpuq, GPU 2) | R1002 SiF visible VLMFit_cs_r1002 조각 1/2 | tmp/gpuq/logs_r1002m_cs600_inv_cs_vlm_lf_1.out · done/r1002m_cs600_inv_cs_vlm_lf_1 | 11-14 15:25 |
| q_ms5x_smoke (gpuq, GPU 1) | ms5x (rc·cs·tru) smoke — rc·tru 12 세그 생성·채점·inview, 통과해야 pump 가 본 job 을 넣음 | tmp/gpuq/logs_ms5x_smoke.out · done/ms5x_smoke | 11-14 15:41 |
| q_cs600_etss300_cs_inv_0 (gpuq, GPU 3) | [600 재실행] etss300 cs SiF visible 조각 0/2 | tmp/gpuq/logs_cs600_etss300_cs_inv_0.out · done/cs600_etss300_cs_inv_0 | 11-14 15:43 |
| q_cs600_etss300_cs_inv_1 (gpuq, GPU 2) | [600 재실행] etss300 cs SiF visible 조각 1/2 | tmp/gpuq/logs_cs600_etss300_cs_inv_1.out · done/cs600_etss300_cs_inv_1 | 11-14 15:45 |
| q_cs600_inv_ours_s42_1 (gpuq, GPU 1) | CineScene_n600 SiF visible ours_s42 조각 1/2 | tmp/gpuq/logs_cs600_inv_ours_s42_1.out · done/cs600_inv_ours_s42_1 | 11-14 15:47 |
| q_ms5_inv_ours_s0_c1 (gpuq, GPU 3) | ms5 SiF visible (oc 3,515) ours s0 조각 1/3 | tmp/gpuq/logs_ms5_inv_ours_s0_c1.out · done/ms5_inv_ours_s0_c1 | 11-14 16:04 |
| q_ms5_inv_ours_s0_c2 (gpuq, GPU 2) | ms5 SiF visible (oc 3,515) ours s0 조각 2/3 | tmp/gpuq/logs_ms5_inv_ours_s0_c2.out · done/ms5_inv_ours_s0_c2 | 11-14 16:06 |
| q_cs600_inv_static_0 (gpuq, GPU 1) | CineScene_n600 SiF visible static 조각 0/2 | tmp/gpuq/logs_cs600_inv_static_0.out · done/cs600_inv_static_0 | 11-14 16:08 |
| q_ms5rc_ours_s42_score (gpuq, GPU 2) | ms5 rc ours s42 (기존) 채점 | tmp/gpuq/logs_ms5rc_ours_s42_score.out · done/ms5rc_ours_s42_score | 11-14 16:14 |
| q_ms5rc_ours_s42_inv0 (gpuq, GPU 1) | ms5 rc ours s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_ours_s42_inv0.out · done/ms5rc_ours_s42_inv0 | 11-14 16:16 |
| q_ms5rc_et_rel_s42_score (gpuq, GPU 1) | ms5 rc et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5rc_et_rel_s42_score.out · done/ms5rc_et_rel_s42_score | 11-14 16:18 |
| q_ms5rc_et_rel_s0_infer_score (gpuq, GPU 2) | ms5 rc et_rel s0 추론+채점 | tmp/gpuq/logs_ms5rc_et_rel_s0_infer_score.out · done/ms5rc_et_rel_s0_infer_score | 11-14 16:20 |
| q_seed_3c9b_track_crane_up (gpuq, GPU 3) | 3c9b3c3b track_crane_up Ours seed 파밍 17 개 (사용자 11-14) | tmp/gpuq/logs_seed_3c9b_track_crane_up.out · done/seed_3c9b_track_crane_up | 11-14 16:24 |
| q_seed_5d78_track_crane_up (gpuq, GPU 2) | 5d78beac track_crane_up Ours seed 파밍 17 개 (사용자 11-14) | tmp/gpuq/logs_seed_5d78_track_crane_up.out · done/seed_5d78_track_crane_up | 11-14 16:26 |
| q_ms5rc_ours_s0_infer_score (gpuq, GPU 1) | ms5 rc ours s0 추론+채점 | tmp/gpuq/logs_ms5rc_ours_s0_infer_score.out · done/ms5rc_ours_s0_infer_score | 11-14 16:28 |
| q_ms5rc_et_rel_s42_inv0 (gpuq, GPU 2) | ms5 rc et_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_et_rel_s42_inv0.out · done/ms5rc_et_rel_s42_inv0 | 11-14 16:30 |
| q_ms5rc_et_rel_s1_infer_score (gpuq, GPU 3) | ms5 rc et_rel s1 추론+채점 | tmp/gpuq/logs_ms5rc_et_rel_s1_infer_score.out · done/ms5rc_et_rel_s1_infer_score | 11-14 16:32 |
| q_ms5rc_et_ss300_s42_score (gpuq, GPU 3) | ms5 rc et_ss300 s42 (기존) 채점 | tmp/gpuq/logs_ms5rc_et_ss300_s42_score.out · done/ms5rc_et_ss300_s42_score | 11-14 16:36 |
| q_ms5rc_et_ss300_s0_infer_score (gpuq, GPU 3) | ms5 rc et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5rc_et_ss300_s0_infer_score.out · done/ms5rc_et_ss300_s0_infer_score | 11-14 16:40 |
| q_cs600_inv_static_1 (gpuq, GPU 2) | CineScene_n600 SiF visible static 조각 1/2 | tmp/gpuq/logs_cs600_inv_static_1.out · done/cs600_inv_static_1 | 11-14 16:44 |
| q_ms5rc_et_ss300_s42_inv0 (gpuq, GPU 3) | ms5 rc et_ss300 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_et_ss300_s42_inv0.out · done/ms5rc_et_ss300_s42_inv0 | 11-14 16:47 |
| q_cs600_inv_gt_0 (gpuq, GPU 1) | CineScene_n600 SiF visible gt 조각 0/2 | tmp/gpuq/logs_cs600_inv_gt_0.out · done/cs600_inv_gt_0 | 11-14 16:49 |
| q_cs600_inv_gt_1 (gpuq, GPU 3) | CineScene_n600 SiF visible gt 조각 1/2 | tmp/gpuq/logs_cs600_inv_gt_1.out · done/cs600_inv_gt_1 | 11-14 16:51 |
| q_cs600_inv_etrel_tag_0 (gpuq, GPU 3) | CineScene_n600 SiF visible etrel_tag 조각 0/2 | tmp/gpuq/logs_cs600_inv_etrel_tag_0.out · done/cs600_inv_etrel_tag_0 | 11-14 16:53 |
| q_ms5rc_et_ss300_s1_infer_score (gpuq, GPU 2) | ms5 rc et_ss300 s1 추론+채점 | tmp/gpuq/logs_ms5rc_et_ss300_s1_infer_score.out · done/ms5rc_et_ss300_s1_infer_score | 11-14 16:55 |
| q_ms5rc_gd_rel_s42_infer_score (gpuq, GPU 1) | ms5 rc gd_rel s42 추론+채점 | tmp/gpuq/logs_ms5rc_gd_rel_s42_infer_score.out · done/ms5rc_gd_rel_s42_infer_score | 11-14 16:57 |
| q_cs600_inv_etrel_tag_1 (gpuq, GPU 2) | CineScene_n600 SiF visible etrel_tag 조각 1/2 | tmp/gpuq/logs_cs600_inv_etrel_tag_1.out · done/cs600_inv_etrel_tag_1 | 11-14 17:05 |
| q_cs600_inv_gdrel_tag_0 (gpuq, GPU 1) | CineScene_n600 SiF visible gdrel_tag 조각 0/2 | tmp/gpuq/logs_cs600_inv_gdrel_tag_0.out · done/cs600_inv_gdrel_tag_0 | 11-14 17:09 |
| q_ms5rc_gd_rel_s0_score (gpuq, GPU 3) | ms5 rc gd_rel s0 (기존) 채점 | tmp/gpuq/logs_ms5rc_gd_rel_s0_score.out · done/ms5rc_gd_rel_s0_score | 11-14 17:13 |
| q_ms5rc_gd_rel_s0_inv0 (gpuq, GPU 2) | ms5 rc gd_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_gd_rel_s0_inv0.out · done/ms5rc_gd_rel_s0_inv0 | 11-14 17:15 |
| q_cs600_inv_gdrel_tag_1 (gpuq, GPU 3) | CineScene_n600 SiF visible gdrel_tag 조각 1/2 | tmp/gpuq/logs_cs600_inv_gdrel_tag_1.out · done/cs600_inv_gdrel_tag_1 | 11-14 17:19 |
| q_ms5rc_gd_rel_s1_infer_score (gpuq, GPU 3) | ms5 rc gd_rel s1 추론+채점 | tmp/gpuq/logs_ms5rc_gd_rel_s1_infer_score.out · done/ms5rc_gd_rel_s1_infer_score | 11-14 17:21 |
| q_ms5rc_gdv54_s42_infer_score (gpuq, GPU 1) | ms5 rc gdv54 s42 추론+채점 | tmp/gpuq/logs_ms5rc_gdv54_s42_infer_score.out · done/ms5rc_gdv54_s42_infer_score | 11-14 17:23 |
| q_msteer_v6_s42_0 (gpuq, GPU 2) | multi-seed post: v6 seed 42 baseline C25x4 steer 조각 0/6 (CPU) | tmp/gpuq/logs_msteer_v6_s42_0.out · done/msteer_v6_s42_0 | 11-14 17:27 |
| q_msteer_v6_s42_1 (gpuq, GPU 2) | multi-seed post: v6 seed 42 baseline C25x4 steer 조각 1/6 (CPU) | tmp/gpuq/logs_msteer_v6_s42_1.out · done/msteer_v6_s42_1 | 11-14 17:29 |
| q_msteer_v6_s42_2 (gpuq, GPU 2) | multi-seed post: v6 seed 42 baseline C25x4 steer 조각 2/6 (CPU) | tmp/gpuq/logs_msteer_v6_s42_2.out · done/msteer_v6_s42_2 | 11-14 17:31 |
| q_msteer_v6_s42_3 (gpuq, GPU 2) | multi-seed post: v6 seed 42 baseline C25x4 steer 조각 3/6 (CPU) | tmp/gpuq/logs_msteer_v6_s42_3.out · done/msteer_v6_s42_3 | 11-14 17:33 |
| q_msteer_v6_s42_4 (gpuq, GPU 2) | multi-seed post: v6 seed 42 baseline C25x4 steer 조각 4/6 (CPU) | tmp/gpuq/logs_msteer_v6_s42_4.out · done/msteer_v6_s42_4 | 11-14 17:36 |
| q_msteer_v6_s42_5 (gpuq, GPU 2) | multi-seed post: v6 seed 42 baseline C25x4 steer 조각 5/6 (CPU) | tmp/gpuq/logs_msteer_v6_s42_5.out · done/msteer_v6_s42_5 | 11-14 17:38 |
| q_msteer_v6_s0_0 (gpuq, GPU 1) | multi-seed post: v6 seed 0 baseline C25x4 steer 조각 0/6 (CPU) | tmp/gpuq/logs_msteer_v6_s0_0.out · done/msteer_v6_s0_0 | 11-14 17:40 |
| q_msteer_v6_s0_1 (gpuq, GPU 1) | multi-seed post: v6 seed 0 baseline C25x4 steer 조각 1/6 (CPU) | tmp/gpuq/logs_msteer_v6_s0_1.out · done/msteer_v6_s0_1 | 11-14 17:42 |
| q_msteer_v6_s0_2 (gpuq, GPU 1) | multi-seed post: v6 seed 0 baseline C25x4 steer 조각 2/6 (CPU) | tmp/gpuq/logs_msteer_v6_s0_2.out · done/msteer_v6_s0_2 | 11-14 17:44 |
| q_msteer_v6_s0_3 (gpuq, GPU 2) | multi-seed post: v6 seed 0 baseline C25x4 steer 조각 3/6 (CPU) | tmp/gpuq/logs_msteer_v6_s0_3.out · done/msteer_v6_s0_3 | 11-14 17:46 |
| q_msteer_v6_s0_4 (gpuq, GPU 1) | multi-seed post: v6 seed 0 baseline C25x4 steer 조각 4/6 (CPU) | tmp/gpuq/logs_msteer_v6_s0_4.out · done/msteer_v6_s0_4 | 11-14 17:48 |
| q_gj3x_table_cs (gpuq, GPU 3) | GJ3x cs 표 (원래 표 + Ours+J3 행) | tmp/gpuq/logs_gj3x_table_cs.out · done/gj3x_table_cs | 11-14 17:50 |
| q_msteer_v6_s42_fin (gpuq, GPU 2) | multi-seed post: v6 seed 42 steer 합치기 | tmp/gpuq/logs_msteer_v6_s42_fin.out · done/msteer_v6_s42_fin | 11-14 17:52 |
| q_msteer_v6_s0_5 (gpuq, GPU 3) | multi-seed post: v6 seed 0 baseline C25x4 steer 조각 5/6 (CPU) | tmp/gpuq/logs_msteer_v6_s0_5.out · done/msteer_v6_s0_5 | 11-14 17:54 |
| q_msteer_v6_s1_0 (gpuq, GPU 1) | multi-seed post: v6 seed 1 baseline C25x4 steer 조각 0/6 (CPU) | tmp/gpuq/logs_msteer_v6_s1_0.out · done/msteer_v6_s1_0 | 11-14 17:56 |
| q_msteer_v6_s1_1 (gpuq, GPU 2) | multi-seed post: v6 seed 1 baseline C25x4 steer 조각 1/6 (CPU) | tmp/gpuq/logs_msteer_v6_s1_1.out · done/msteer_v6_s1_1 | 11-14 17:58 |
| q_msteer_v6_s1_2 (gpuq, GPU 1) | multi-seed post: v6 seed 1 baseline C25x4 steer 조각 2/6 (CPU) | tmp/gpuq/logs_msteer_v6_s1_2.out · done/msteer_v6_s1_2 | 11-14 18:00 |
| q_msteer_v6_s1_3 (gpuq, GPU 2) | multi-seed post: v6 seed 1 baseline C25x4 steer 조각 3/6 (CPU) | tmp/gpuq/logs_msteer_v6_s1_3.out · done/msteer_v6_s1_3 | 11-14 18:02 |
| q_msteer_v6_s1_4 (gpuq, GPU 3) | multi-seed post: v6 seed 1 baseline C25x4 steer 조각 4/6 (CPU) | tmp/gpuq/logs_msteer_v6_s1_4.out · done/msteer_v6_s1_4 | 11-14 18:03 |
| q_msteer_v6_s1_5 (gpuq, GPU 1) | multi-seed post: v6 seed 1 baseline C25x4 steer 조각 5/6 (CPU) | tmp/gpuq/logs_msteer_v6_s1_5.out · done/msteer_v6_s1_5 | 11-14 18:03 |
| q_mj3_v6_s0_oc0 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 0 oc 조각 0/4 | tmp/gpuq/logs_mj3_v6_s0_oc0.out · done/mj3_v6_s0_oc0 | 11-14 18:03 |
| q_mj3_v6_s0_oc1 (gpuq, GPU 3) | multi-seed post: Ours+J3 v6 seed 0 oc 조각 1/4 | tmp/gpuq/logs_mj3_v6_s0_oc1.out · done/mj3_v6_s0_oc1 | 11-14 18:03 |
| q_mj3_v6_s0_oc2 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 0 oc 조각 2/4 | tmp/gpuq/logs_mj3_v6_s0_oc2.out · done/mj3_v6_s0_oc2 | 11-14 18:03 |
| q_mj3_v6_s0_oc3 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 0 oc 조각 3/4 | tmp/gpuq/logs_mj3_v6_s0_oc3.out · done/mj3_v6_s0_oc3 | 11-14 18:03 |
| q_mj3_v6_s0_free0 (gpuq, GPU 3) | multi-seed post: Ours+J3 v6 seed 0 free 조각 0/4 | tmp/gpuq/logs_mj3_v6_s0_free0.out · done/mj3_v6_s0_free0 | 11-14 18:03 |
| q_mj3_v6_s0_free1 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 0 free 조각 1/4 | tmp/gpuq/logs_mj3_v6_s0_free1.out · done/mj3_v6_s0_free1 | 11-14 18:03 |
| q_msteer_v6_s0_fin (gpuq, GPU 3) | multi-seed post: v6 seed 0 steer 합치기 | tmp/gpuq/logs_msteer_v6_s0_fin.out · done/msteer_v6_s0_fin | 11-14 18:05 |
| q_mj3_v6_s0_free2 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 0 free 조각 2/4 | tmp/gpuq/logs_mj3_v6_s0_free2.out · done/mj3_v6_s0_free2 | 11-14 18:05 |
| q_mj3_v6_s0_free3 (gpuq, GPU 3) | multi-seed post: Ours+J3 v6 seed 0 free 조각 3/4 | tmp/gpuq/logs_mj3_v6_s0_free3.out · done/mj3_v6_s0_free3 | 11-14 18:05 |
| q_mj3_v6_s1_oc0 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 1 oc 조각 0/4 | tmp/gpuq/logs_mj3_v6_s1_oc0.out · done/mj3_v6_s1_oc0 | 11-14 18:05 |
| q_mj3_v6_s1_oc1 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 oc 조각 1/4 | tmp/gpuq/logs_mj3_v6_s1_oc1.out · done/mj3_v6_s1_oc1 | 11-14 18:05 |
| q_mj3_v6_s1_oc2 (gpuq, GPU 3) | multi-seed post: Ours+J3 v6 seed 1 oc 조각 2/4 | tmp/gpuq/logs_mj3_v6_s1_oc2.out · done/mj3_v6_s1_oc2 | 11-14 18:05 |
| q_mj3_v6_s1_oc3 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 1 oc 조각 3/4 | tmp/gpuq/logs_mj3_v6_s1_oc3.out · done/mj3_v6_s1_oc3 | 11-14 18:05 |
| q_ms5rc_gdv54_s0_score (gpuq, GPU 2) | ms5 rc gdv54 s0 (기존) 채점 | tmp/gpuq/logs_ms5rc_gdv54_s0_score.out · done/ms5rc_gdv54_s0_score | 11-14 18:05 |
| q_mj3_v6_s0_comb (gpuq, GPU 3) | multi-seed post: Ours+J3 v6 seed 0 합치기 | tmp/gpuq/logs_mj3_v6_s0_comb.out · done/mj3_v6_s0_comb | 11-14 18:07 |
| q_mj3_v6_s1_free0 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 1 free 조각 0/4 | tmp/gpuq/logs_mj3_v6_s1_free0.out · done/mj3_v6_s1_free0 | 11-14 18:07 |
| q_mj3_v6_s1_free1 (gpuq, GPU 3) | multi-seed post: Ours+J3 v6 seed 1 free 조각 1/4 | tmp/gpuq/logs_mj3_v6_s1_free1.out · done/mj3_v6_s1_free1 | 11-14 18:07 |
| q_mj3_v6_s1_free2 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 free 조각 2/4 | tmp/gpuq/logs_mj3_v6_s1_free2.out · done/mj3_v6_s1_free2 | 11-14 18:07 |
| q_mj3_v6_s1_free3 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 1 free 조각 3/4 | tmp/gpuq/logs_mj3_v6_s1_free3.out · done/mj3_v6_s1_free3 | 11-14 18:07 |
| q_ms5rc_ours_s1_infer_score (gpuq, GPU 3) | ms5 rc ours s1 추론+채점 | tmp/gpuq/logs_ms5rc_ours_s1_infer_score.out · done/ms5rc_ours_s1_infer_score | 11-14 18:07 |
| q_ms5rc_gdv54_s0_inv0 (gpuq, GPU 2) | ms5 rc gdv54 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_gdv54_s0_inv0.out · done/ms5rc_gdv54_s0_inv0 | 11-14 18:07 |
| q_ms5rc_gdv54_s1_infer_score (gpuq, GPU 1) | ms5 rc gdv54 s1 추론+채점 | tmp/gpuq/logs_ms5rc_gdv54_s1_infer_score.out · done/ms5rc_gdv54_s1_infer_score | 11-14 18:07 |
| q_mj3_v6_s0_comb (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 0 합치기 | tmp/gpuq/logs_mj3_v6_s0_comb.out · done/mj3_v6_s0_comb | 11-14 18:09 |
| q_mj3_v6_s1_comb (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 합치기 | tmp/gpuq/logs_mj3_v6_s1_comb.out · done/mj3_v6_s1_comb | 11-14 18:09 |
| q_ms5rc_pm3_s42_infer_score (gpuq, GPU 2) | ms5 rc pm3 s42 추론+채점 | tmp/gpuq/logs_ms5rc_pm3_s42_infer_score.out · done/ms5rc_pm3_s42_infer_score | 11-14 18:09 |
| q_ms5rc_pm3_s0_infer_score (gpuq, GPU 1) | ms5 rc pm3 s0 추론+채점 | tmp/gpuq/logs_ms5rc_pm3_s0_infer_score.out · done/ms5rc_pm3_s0_infer_score | 11-14 18:09 |
| q_ms5rc_pm3_s1_infer_score (gpuq, GPU 2) | ms5 rc pm3 s1 추론+채점 | tmp/gpuq/logs_ms5rc_pm3_s1_infer_score.out · done/ms5rc_pm3_s1_infer_score | 11-14 18:09 |
| q_ms5rc_vlmfit_s42_infer_score (gpuq, GPU 1) | ms5 rc vlmfit s42 추론+채점 | tmp/gpuq/logs_ms5rc_vlmfit_s42_infer_score.out · done/ms5rc_vlmfit_s42_infer_score | 11-14 18:09 |
| q_ms5rc_vlmfit_s0_infer_score (gpuq, GPU 2) | ms5 rc vlmfit s0 추론+채점 | tmp/gpuq/logs_ms5rc_vlmfit_s0_infer_score.out · done/ms5rc_vlmfit_s0_infer_score | 11-14 18:09 |
| q_ms5rc_vlmfit_s1_infer_score (gpuq, GPU 3) | ms5 rc vlmfit s1 추론+채점 | tmp/gpuq/logs_ms5rc_vlmfit_s1_infer_score.out · done/ms5rc_vlmfit_s1_infer_score | 11-14 18:09 |
| q_mj3_v6_s0_comb (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 0 합치기 | tmp/gpuq/logs_mj3_v6_s0_comb.out · done/mj3_v6_s0_comb | 11-14 18:11 |
| q_mj3_v6_s1_comb (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 합치기 | tmp/gpuq/logs_mj3_v6_s1_comb.out · done/mj3_v6_s1_comb | 11-14 18:11 |
| q_ms5rc_gt_sref_score (gpuq, GPU 2) | ms5 rc gt sref (기존) 채점 | tmp/gpuq/logs_ms5rc_gt_sref_score.out · done/ms5rc_gt_sref_score | 11-14 18:11 |
| q_ms5rc_gt_sref_inv0 (gpuq, GPU 1) | ms5 rc gt sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_gt_sref_inv0.out · done/ms5rc_gt_sref_inv0 | 11-14 18:11 |
| q_ms5rc_srccam_sref_score (gpuq, GPU 2) | ms5 rc srccam sref (기존) 채점 | tmp/gpuq/logs_ms5rc_srccam_sref_score.out · done/ms5rc_srccam_sref_score | 11-14 18:11 |
| q_mj3_v6_s0_comb (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 0 합치기 | tmp/gpuq/logs_mj3_v6_s0_comb.out · done/mj3_v6_s0_comb | 11-14 18:13 |
| q_mj3_v6_s1_comb (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 1 합치기 | tmp/gpuq/logs_mj3_v6_s1_comb.out · done/mj3_v6_s1_comb | 11-14 18:13 |
| q_ms5cs_ours_s42_score (gpuq, GPU 1) | ms5 cs ours s42 (기존) 채점 | tmp/gpuq/logs_ms5cs_ours_s42_score.out · done/ms5cs_ours_s42_score | 11-14 18:13 |
| q_mj3_v6_s1_comb (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 1 합치기 | tmp/gpuq/logs_mj3_v6_s1_comb.out · done/mj3_v6_s1_comb | 11-14 18:15 |
| q_x05_rc_inv_0 (gpuq, GPU 2) | scale05 rc SiF visible 조각 0/2 | tmp/gpuq/logs_x05_rc_inv_0.out · done/x05_rc_inv_0 | 11-14 18:17 |
| q_x05_rc_inv_1 (gpuq, GPU 1) | scale05 rc SiF visible 조각 1/2 | tmp/gpuq/logs_x05_rc_inv_1.out · done/x05_rc_inv_1 | 11-14 18:17 |
| q_ms5tru_ours_s42_score (gpuq, GPU 2) | ms5 tru ours s42 (기존) 채점 | tmp/gpuq/logs_ms5tru_ours_s42_score.out · done/ms5tru_ours_s42_score | 11-14 18:17 |
| q_ms5tru_et_rel_s42_score (gpuq, GPU 1) | ms5 tru et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5tru_et_rel_s42_score.out · done/ms5tru_et_rel_s42_score | 11-14 18:17 |
| q_msteer_v6_s1_fin (gpuq, GPU 2) | multi-seed post: v6 seed 1 steer 합치기 | tmp/gpuq/logs_msteer_v6_s1_fin.out · done/msteer_v6_s1_fin | 11-14 18:17 |
| q_ms5rc_pm3_s42_inv0 (gpuq, GPU 2) | ms5 rc pm3 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_pm3_s42_inv0.out · done/ms5rc_pm3_s42_inv0 | 11-14 18:19 |
| q_ms5rc_pm3_s0_inv0 (gpuq, GPU 3) | ms5 rc pm3 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_pm3_s0_inv0.out · done/ms5rc_pm3_s0_inv0 | 11-14 18:28 |
| q_ms5rc_pm3_s1_inv0 (gpuq, GPU 3) | ms5 rc pm3 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_pm3_s1_inv0.out · done/ms5rc_pm3_s1_inv0 | 11-14 18:28 |
| q_ms5rc_vlmfit_s42_inv0 (gpuq, GPU 3) | ms5 rc vlmfit s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_vlmfit_s42_inv0.out · done/ms5rc_vlmfit_s42_inv0 | 11-14 18:28 |
| q_ms5tru_et_rel_s0_infer_score (gpuq, GPU 3) | ms5 tru et_rel s0 추론+채점 | tmp/gpuq/logs_ms5tru_et_rel_s0_infer_score.out · done/ms5tru_et_rel_s0_infer_score | 11-14 18:28 |
| q_ms5rc_vlmfit_s0_inv0 (gpuq, GPU 1) | ms5 rc vlmfit s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_vlmfit_s0_inv0.out · done/ms5rc_vlmfit_s0_inv0 | 11-14 18:38 |
| q_mj3_v6_s0_oc0 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 0 oc 조각 0/4 | tmp/gpuq/logs_mj3_v6_s0_oc0.out · done/mj3_v6_s0_oc0 | 11-14 18:42 |
| q_ms5rc_vlmfit_s1_inv0 (gpuq, GPU 1) | ms5 rc vlmfit s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_vlmfit_s1_inv0.out · done/ms5rc_vlmfit_s1_inv0 | 11-14 18:42 |
| q_ms5tru_et_rel_s1_infer_score (gpuq, GPU 3) | ms5 tru et_rel s1 추론+채점 | tmp/gpuq/logs_ms5tru_et_rel_s1_infer_score.out · done/ms5tru_et_rel_s1_infer_score | 11-14 18:48 |
| q_rcswap_vlm (gpuq, GPU 2) | ReCam 교체 세그 rc24s33/2: VLM 서버 → VLM 문장 (prompts_vlm_relab) → tag 문장 → 서버 내림 | tmp/gpuq/logs_rcswap_vlm.out · done/rcswap_vlm | 11-14 18:52 |
| q_ms5tru_et_ss300_s42_score (gpuq, GPU 2) | ms5 tru et_ss300 s42 (기존) 채점 | tmp/gpuq/logs_ms5tru_et_ss300_s42_score.out · done/ms5tru_et_ss300_s42_score | 11-14 18:52 |
| q_mj3_v6_s0_oc1 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 0 oc 조각 1/4 | tmp/gpuq/logs_mj3_v6_s0_oc1.out · done/mj3_v6_s0_oc1 | 11-14 18:59 |
| q_mj3_v6_s0_oc2 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 0 oc 조각 2/4 | tmp/gpuq/logs_mj3_v6_s0_oc2.out · done/mj3_v6_s0_oc2 | 11-14 18:59 |
| q_rcswap_ours (gpuq, GPU 1) | ReCam 교체 세그 rc24s33_2 Ours 추론 (1 세그) | tmp/gpuq/logs_rcswap_ours.out · done/rcswap_ours | 11-14 19:11 |
| q_rcswap_gdv54 (gpuq, GPU 1) | ReCam 교체 세그 GenDoP 영상 추론 (있는 pred 건너뜀) | tmp/gpuq/logs_rcswap_gdv54.out · done/rcswap_gdv54 | 11-14 19:15 |
| q_rcswap_etss300 (gpuq, GPU 1) | ReCam 교체 세그 E.T. A+OBB 추론 (있는 pred 건너뜀) | tmp/gpuq/logs_rcswap_etss300.out · done/rcswap_etss300 | 11-14 19:19 |
| q_ms5tru_et_rel_s0_inv0 (gpuq, GPU 1) | ms5 tru et_rel s0 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_et_rel_s0_inv0.out · done/ms5tru_et_rel_s0_inv0 | 11-14 19:21 |
| q_ms5tru_et_rel_s0_inv1 (gpuq, GPU 1) | ms5 tru et_rel s0 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_et_rel_s0_inv1.out · done/ms5tru_et_rel_s0_inv1 | 11-14 19:25 |
| q_ms5tru_et_rel_s1_inv0 (gpuq, GPU 2) | ms5 tru et_rel s1 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_et_rel_s1_inv0.out · done/ms5tru_et_rel_s1_inv0 | 11-14 19:40 |
| q_ms5tru_et_rel_s1_inv1 (gpuq, GPU 2) | ms5 tru et_rel s1 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_et_rel_s1_inv1.out · done/ms5tru_et_rel_s1_inv1 | 11-14 19:40 |
### user study 최종 (R1020·R1021, 11-14 19:5x) — GPU 3
- screen usfb_{3c9b,5d78,68a6,961e,adde,bike,car,r793}: usfinal.py bank,gtfit (로그 tmp/usfinal/work/logs/bank_*.log, 끝 = tmp/usfinal/work/<name>/gtfit.json). 다음 tag (LLM :22111 screen usfllm, GPU 3) → gdrel → render → results/20261114_userstudy_final
- screen usfchain: bank·infer2 끝나면 tag,gdrel,render (--stop_llm), 끝 = tmp/usfinal/chain.out 의 USF_CHAIN_DONE
- screen infer2: keeper.py usfinal_nontrack20 (끝 = tmp/usfinal/nontrack20.out 의 USF_NT_DONE)
- 11-14 20:4x screen usfchain 재기동: 흰 배경 (--hole_color 255,255,255) v6 12 편 → results/keeper/userstudy_final_v6 · newbase keeper 2 · 그 뒤 keeper 8 tag/gdrel/render → results/20261114_userstudy_final
- screen usvchain: usvista.py pgen (render 6 샤드 병렬 → infer 1 회 로드 → out),grid (GPU 3) → results/20261114_userstudy_final/{vista,vista_grid}, 끝 = tmp/usvista/chain.out USV_DONE
| q_ms5cs_ours_s0_infer_score (gpuq, GPU 1) | ms5 cs ours s0 추론+채점 | tmp/gpuq/logs_ms5cs_ours_s0_infer_score.out · done/ms5cs_ours_s0_infer_score | 11-14 21:01 |
| q_ms5cs_et_rel_s42_score (gpuq, GPU 2) | ms5 cs et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5cs_et_rel_s42_score.out · done/ms5cs_et_rel_s42_score | 11-14 21:01 |
| q_ms5cs_et_rel_s0_infer_score (gpuq, GPU 1) | ms5 cs et_rel s0 추론+채점 | tmp/gpuq/logs_ms5cs_et_rel_s0_infer_score.out · done/ms5cs_et_rel_s0_infer_score | 11-14 21:01 |
| q_ms5cs_et_rel_s1_infer_score (gpuq, GPU 2) | ms5 cs et_rel s1 추론+채점 | tmp/gpuq/logs_ms5cs_et_rel_s1_infer_score.out · done/ms5cs_et_rel_s1_infer_score | 11-14 21:01 |
| q_ms5cs_et_ss300_s42_score (gpuq, GPU 1) | ms5 cs et_ss300 s42 (기존) 채점 | tmp/gpuq/logs_ms5cs_et_ss300_s42_score.out · done/ms5cs_et_ss300_s42_score | 11-14 21:01 |
| q_ms5cs_et_ss300_s0_infer_score (gpuq, GPU 2) | ms5 cs et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5cs_et_ss300_s0_infer_score.out · done/ms5cs_et_ss300_s0_infer_score | 11-14 21:01 |
- 11-14 21:01 GPU 1 유휴 → ms5cs_* 28 job 일시정지 해제 (CineScene multi-seed). 나머지 paused 159 는 tmp/gpuq/paused_1114_rccs.txt
| q_ms5cs_et_ss300_s1_infer_score (gpuq, GPU 2) | ms5 cs et_ss300 s1 추론+채점 | tmp/gpuq/logs_ms5cs_et_ss300_s1_infer_score.out · done/ms5cs_et_ss300_s1_infer_score | 11-14 21:03 |
| q_ms5cs_gd_rel_s42_infer_score (gpuq, GPU 2) | ms5 cs gd_rel s42 추론+채점 | tmp/gpuq/logs_ms5cs_gd_rel_s42_infer_score.out · done/ms5cs_gd_rel_s42_infer_score | 11-14 21:03 |
| q_ms5cs_gd_rel_s0_score (gpuq, GPU 2) | ms5 cs gd_rel s0 (기존) 채점 | tmp/gpuq/logs_ms5cs_gd_rel_s0_score.out · done/ms5cs_gd_rel_s0_score | 11-14 21:10 |
| q_ms5cs_et_rel_s0_inv0 (gpuq, GPU 2) | ms5 cs et_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_et_rel_s0_inv0.out · done/ms5cs_et_rel_s0_inv0 | 11-14 21:18 |
| q_ms5cs_et_ss300_s1_inv0 (gpuq, GPU 1) | ms5 cs et_ss300 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_et_ss300_s1_inv0.out · done/ms5cs_et_ss300_s1_inv0 | 11-14 21:22 |
| q_ms5cs_ours_s1_infer_score (gpuq, GPU 1) | ms5 cs ours s1 추론+채점 | tmp/gpuq/logs_ms5cs_ours_s1_infer_score.out · done/ms5cs_ours_s1_infer_score | 11-14 21:22 |
| q_ms5cs_gd_rel_s1_infer_score (gpuq, GPU 2) | ms5 cs gd_rel s1 추론+채점 | tmp/gpuq/logs_ms5cs_gd_rel_s1_infer_score.out · done/ms5cs_gd_rel_s1_infer_score | 11-14 21:28 |
- screen msnext (11-14 21:4x): rc/cs steer 표 두 파일이 생기면 멈춘 job 전부 해제 (tmp/gpuq/unpause_all.py, 백업 queue.jsonl.bak_unpause_all) → Vista USV_DONE 뒤 reserve 를 "0" 으로 (GPU 3 를 multi-seed 에 개방), userstudy_reserve 삭제. 기록 tmp/gpuq/unpause_all.out
| q_ms5cs_ours_s0_inv0 (gpuq, GPU 2) | ms5 cs ours s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_ours_s0_inv0.out · done/ms5cs_ours_s0_inv0 | 11-14 21:38 |
| q_mj3_v6_s0_oc3 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 0 oc 조각 3/4 | tmp/gpuq/logs_mj3_v6_s0_oc3.out · done/mj3_v6_s0_oc3 | 11-14 21:43 |
| q_ms5rc_gdv54_s1_inv0 (gpuq, GPU 1) | ms5 rc gdv54 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_gdv54_s1_inv0.out · done/ms5rc_gdv54_s1_inv0 | 11-14 21:43 |
| q_mj3_v6_s0_free0 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 0 free 조각 0/4 | tmp/gpuq/logs_mj3_v6_s0_free0.out · done/mj3_v6_s0_free0 | 11-14 21:59 |
| q_mspost_divmu_v6_ours_s42 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 ours s42 | tmp/gpuq/logs_mspost_divmu_v6_ours_s42.out · done/mspost_divmu_v6_ours_s42 | 11-14 21:59 |
| q_mspost_rc_s42_steer0 (gpuq, GPU 2) | mspost rc s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer0.out · done/mspost_rc_s42_steer0 | 11-14 21:59 |
| q_mspost_rc_s42_steer1 (gpuq, GPU 2) | mspost rc s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer1.out · done/mspost_rc_s42_steer1 | 11-14 21:59 |
| q_mspost_rc_s42_steer2 (gpuq, GPU 2) | mspost rc s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer2.out · done/mspost_rc_s42_steer2 | 11-14 21:59 |
| q_mspost_rc_s42_steer3 (gpuq, GPU 2) | mspost rc s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer3.out · done/mspost_rc_s42_steer3 | 11-14 21:59 |
| q_mspost_rc_s0_steer0 (gpuq, GPU 2) | mspost rc s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer0.out · done/mspost_rc_s0_steer0 | 11-14 21:59 |
| q_mspost_rc_s0_steer1 (gpuq, GPU 2) | mspost rc s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer1.out · done/mspost_rc_s0_steer1 | 11-14 21:59 |
| q_mspost_tru_s42_steer0 (gpuq, GPU 1) | mspost TRUMANS 6k s42 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer0.out · done/mspost_tru_s42_steer0 | 11-14 22:02 |
| q_mspost_tru_s42_steer1 (gpuq, GPU 1) | mspost TRUMANS 6k s42 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer1.out · done/mspost_tru_s42_steer1 | 11-14 22:02 |
| q_mspost_tru_s42_steer2 (gpuq, GPU 1) | mspost TRUMANS 6k s42 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer2.out · done/mspost_tru_s42_steer2 | 11-14 22:02 |
| q_mspost_tru_s42_steer3 (gpuq, GPU 1) | mspost TRUMANS 6k s42 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer3.out · done/mspost_tru_s42_steer3 | 11-14 22:02 |
| q_mspost_tru_s42_steer4 (gpuq, GPU 1) | mspost TRUMANS 6k s42 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer4.out · done/mspost_tru_s42_steer4 | 11-14 22:02 |
| q_mspost_tru_s42_steer5 (gpuq, GPU 1) | mspost TRUMANS 6k s42 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer5.out · done/mspost_tru_s42_steer5 | 11-14 22:02 |
| q_mspost_tru_s0_steer0 (gpuq, GPU 1) | mspost TRUMANS 6k s0 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer0.out · done/mspost_tru_s0_steer0 | 11-14 22:02 |
| q_mspost_tru_s0_steer1 (gpuq, GPU 1) | mspost TRUMANS 6k s0 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer1.out · done/mspost_tru_s0_steer1 | 11-14 22:02 |
| q_mspost_v6_s42_post (gpuq, GPU 1) | mspost v6 s42: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s42_post.out · done/mspost_v6_s42_post | 11-14 22:04 |
| q_mspost_tru_s0_steer2 (gpuq, GPU 1) | mspost TRUMANS 6k s0 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer2.out · done/mspost_tru_s0_steer2 | 11-14 22:04 |
| q_mspost_tru_s0_steer3 (gpuq, GPU 1) | mspost TRUMANS 6k s0 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer3.out · done/mspost_tru_s0_steer3 | 11-14 22:04 |
| q_mspost_tru_s0_steer4 (gpuq, GPU 1) | mspost TRUMANS 6k s0 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer4.out · done/mspost_tru_s0_steer4 | 11-14 22:04 |
| q_mspost_tru_s0_steer5 (gpuq, GPU 1) | mspost TRUMANS 6k s0 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer5.out · done/mspost_tru_s0_steer5 | 11-14 22:04 |
| q_mspost_tru_s1_steer0 (gpuq, GPU 1) | mspost TRUMANS 6k s1 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer0.out · done/mspost_tru_s1_steer0 | 11-14 22:04 |
| q_mspost_tru_s1_steer1 (gpuq, GPU 1) | mspost TRUMANS 6k s1 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer1.out · done/mspost_tru_s1_steer1 | 11-14 22:04 |
| q_mspost_tru_s1_steer2 (gpuq, GPU 1) | mspost TRUMANS 6k s1 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer2.out · done/mspost_tru_s1_steer2 | 11-14 22:04 |
| q_mspost_tru_s1_steer3 (gpuq, GPU 1) | mspost TRUMANS 6k s1 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer3.out · done/mspost_tru_s1_steer3 | 11-14 22:06 |
| q_mspost_tru_s1_steer4 (gpuq, GPU 1) | mspost TRUMANS 6k s1 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer4.out · done/mspost_tru_s1_steer4 | 11-14 22:06 |
| q_mspost_tru_s1_steer5 (gpuq, GPU 1) | mspost TRUMANS 6k s1 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer5.out · done/mspost_tru_s1_steer5 | 11-14 22:06 |
| q_mspost_divmu_v6_ours_s0 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 ours s0 | tmp/gpuq/logs_mspost_divmu_v6_ours_s0.out · done/mspost_divmu_v6_ours_s0 | 11-14 22:06 |
| q_ms5tru_pump (gpuq, GPU 1) | ms5 tru 의존 펌프 (98 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5tru_pump.out · done/ms5tru_pump | 11-14 22:06 |
| q_mspost_rc_s0_steer2 (gpuq, GPU 1) | mspost rc s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer2.out · done/mspost_rc_s0_steer2 | 11-14 22:06 |
| q_mspost_rc_s0_steer3 (gpuq, GPU 1) | mspost rc s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer3.out · done/mspost_rc_s0_steer3 | 11-14 22:06 |
| q_mspost_rc_s1_steer0 (gpuq, GPU 1) | mspost rc s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer0.out · done/mspost_rc_s1_steer0 | 11-14 22:06 |
| q_mspost_rc_s1_steer1 (gpuq, GPU 2) | mspost rc s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer1.out · done/mspost_rc_s1_steer1 | 11-14 22:08 |
| q_mspost_rc_s1_steer2 (gpuq, GPU 2) | mspost rc s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer2.out · done/mspost_rc_s1_steer2 | 11-14 22:08 |
| q_mspost_rc_s1_steer3 (gpuq, GPU 2) | mspost rc s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer3.out · done/mspost_rc_s1_steer3 | 11-14 22:08 |
| q_mspost_v6_s0_post (gpuq, GPU 1) | mspost v6 s0: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s0_post.out · done/mspost_v6_s0_post | 11-14 22:16 |
| q_mspost_v6_s1_post (gpuq, GPU 2) | mspost v6 s1: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s1_post.out · done/mspost_v6_s1_post | 11-14 22:16 |
| q_ms5rc_pump (gpuq, GPU 1) | ms5 rc 의존 펌프 (76 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5rc_pump.out · done/ms5rc_pump | 11-14 22:16 |
| q_ms5cs_pump (gpuq, GPU 1) | ms5 cs 의존 펌프 (76 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5cs_pump.out · done/ms5cs_pump | 11-14 22:16 |
| q_ms5_inv_ours_s1_c0 (gpuq, GPU 2) | ms5 SiF visible (oc 3,515) ours s1 조각 0/3 | tmp/gpuq/logs_ms5_inv_ours_s1_c0.out · done/ms5_inv_ours_s1_c0 | 11-14 22:20 |
| q_mj3_v6_s0_free1 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 0 free 조각 1/4 | tmp/gpuq/logs_mj3_v6_s0_free1.out · done/mj3_v6_s0_free1 | 11-14 22:22 |
| q_ms5tru_et_ss300_s0_infer_score (gpuq, GPU 1) | ms5 tru et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5tru_et_ss300_s0_infer_score.out · done/ms5tru_et_ss300_s0_infer_score | 11-14 22:22 |
| q_mspost_divmu_v6_ours_s1 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 ours s1 | tmp/gpuq/logs_mspost_divmu_v6_ours_s1.out · done/mspost_divmu_v6_ours_s1 | 11-14 22:24 |
| q_ms5_inv_ours_s1_c1 (gpuq, GPU 2) | ms5 SiF visible (oc 3,515) ours s1 조각 1/3 | tmp/gpuq/logs_ms5_inv_ours_s1_c1.out · done/ms5_inv_ours_s1_c1 | 11-14 22:40 |
| q_mj3_v6_s0_free2 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 0 free 조각 2/4 | tmp/gpuq/logs_mj3_v6_s0_free2.out · done/mj3_v6_s0_free2 | 11-14 22:42 |
| q_ms5tru_et_ss300_s1_infer_score (gpuq, GPU 1) | ms5 tru et_ss300 s1 추론+채점 | tmp/gpuq/logs_ms5tru_et_ss300_s1_infer_score.out · done/ms5tru_et_ss300_s1_infer_score | 11-14 22:42 |
| q_mspost_tru_s42_steer0 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer0.out · done/mspost_tru_s42_steer0 | 11-14 22:57 |
| q_mspost_tru_s42_steer1 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer1.out · done/mspost_tru_s42_steer1 | 11-14 22:57 |
| q_mspost_tru_s42_steer2 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer2.out · done/mspost_tru_s42_steer2 | 11-14 22:57 |
| q_mspost_tru_s42_steer3 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer3.out · done/mspost_tru_s42_steer3 | 11-14 22:57 |
| q_mspost_tru_s42_steer4 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer4.out · done/mspost_tru_s42_steer4 | 11-14 22:57 |
| q_mspost_tru_s42_steer5 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer5.out · done/mspost_tru_s42_steer5 | 11-14 22:57 |
| q_mspost_tru_s0_steer0 (gpuq, GPU 1) | mspost TRUMANS s0 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer0.out · done/mspost_tru_s0_steer0 | 11-14 22:57 |
| q_mspost_tru_s0_steer1 (gpuq, GPU 1) | mspost TRUMANS s0 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer1.out · done/mspost_tru_s0_steer1 | 11-14 22:57 |
| q_mspost_tru_s0_steer2 (gpuq, GPU 1) | mspost TRUMANS s0 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer2.out · done/mspost_tru_s0_steer2 | 11-14 22:59 |
| q_mspost_tru_s0_steer3 (gpuq, GPU 1) | mspost TRUMANS s0 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer3.out · done/mspost_tru_s0_steer3 | 11-14 22:59 |
| q_mspost_tru_s0_steer4 (gpuq, GPU 1) | mspost TRUMANS s0 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer4.out · done/mspost_tru_s0_steer4 | 11-14 22:59 |
| q_mspost_tru_s0_steer5 (gpuq, GPU 1) | mspost TRUMANS s0 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer5.out · done/mspost_tru_s0_steer5 | 11-14 22:59 |
| q_mspost_tru_s1_steer0 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer0.out · done/mspost_tru_s1_steer0 | 11-14 22:59 |
| q_mspost_tru_s1_steer1 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer1.out · done/mspost_tru_s1_steer1 | 11-14 22:59 |
| q_mspost_tru_s1_steer2 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer2.out · done/mspost_tru_s1_steer2 | 11-14 22:59 |
| q_mspost_tru_s1_steer3 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer3.out · done/mspost_tru_s1_steer3 | 11-14 22:59 |
| q_mspost_tru_s1_steer4 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer4.out · done/mspost_tru_s1_steer4 | 11-14 23:01 |
| q_mspost_tru_s1_steer5 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer5.out · done/mspost_tru_s1_steer5 | 11-14 23:01 |
| q_ms5tru_et_ss300_s0_infer_score (gpuq, GPU 1) | ms5 tru et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5tru_et_ss300_s0_infer_score.out · done/ms5tru_et_ss300_s0_infer_score | 11-14 23:01 |
| q_mspost_divmu_v6_et_rel_s42 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 et_rel s42 | tmp/gpuq/logs_mspost_divmu_v6_et_rel_s42.out · done/mspost_divmu_v6_et_rel_s42 | 11-14 23:01 |
| q_mj3_v6_s0_free3 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 0 free 조각 3/4 | tmp/gpuq/logs_mj3_v6_s0_free3.out · done/mj3_v6_s0_free3 | 11-14 23:03 |
| q_ms5tru_et_ss300_s1_infer_score (gpuq, GPU 1) | ms5 tru et_ss300 s1 추론+채점 | tmp/gpuq/logs_ms5tru_et_ss300_s1_infer_score.out · done/ms5tru_et_ss300_s1_infer_score | 11-14 23:03 |
| q_ms5tru_gd_rel_s42_infer_score (gpuq, GPU 1) | ms5 tru gd_rel s42 추론+채점 | tmp/gpuq/logs_ms5tru_gd_rel_s42_infer_score.out · done/ms5tru_gd_rel_s42_infer_score | 11-14 23:05 |
- 11-14 23:1x TRUMANS 미시작 job 보류 (gpus='' + gpus_paused, 백업 queue.jsonl.bak_holdtru) — 낮은 prio TRUMANS 가 작은 메모리로 먼저 끼어들어 v6 SiF visible (ms5_invall_v6_*, 20 GB) 이 못 올라감. v6 표 끝나면 python3 tmp/gpuq/unpause_all.py ms5tru mspost_tru mspost_divmu_tru 로 해제.
| q_mspost_divmu_v6_et_rel_s0 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 et_rel s0 | tmp/gpuq/logs_mspost_divmu_v6_et_rel_s0.out · done/mspost_divmu_v6_et_rel_s0 | 11-14 23:11 |
| q_ms5_inv_ours_s1_c2 (gpuq, GPU 2) | ms5 SiF visible (oc 3,515) ours s1 조각 2/3 | tmp/gpuq/logs_ms5_inv_ours_s1_c2.out · done/ms5_inv_ours_s1_c2 | 11-14 23:13 |
| q_mspost_divmu_v6_et_rel_s1 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 et_rel s1 | tmp/gpuq/logs_mspost_divmu_v6_et_rel_s1.out · done/mspost_divmu_v6_et_rel_s1 | 11-14 23:13 |
| q_mspost_divmu_v6_et_ss300_s42 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 et_ss300 s42 | tmp/gpuq/logs_mspost_divmu_v6_et_ss300_s42.out · done/mspost_divmu_v6_et_ss300_s42 | 11-14 23:21 |
| q_ms5_invall_v6_0 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 0/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_0.out · done/ms5_invall_v6_0 | 11-14 23:24 |
- screen clatrmu (11-14 23:2x): CLaTr μ 재채점 tmp/clatrmu/run.py (v6·rc·cs → tru) GPU 2·1, 끝 = tmp/clatrmu/score2.out CLATRMU_DONE → results/20261114_clatr_mu
| q_mj3_v6_s0_comb (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 0 합치기 | tmp/gpuq/logs_mj3_v6_s0_comb.out · done/mj3_v6_s0_comb | 11-14 23:31 |
| q_ms5_invall_v6_1 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 1/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_1.out · done/ms5_invall_v6_1 | 11-14 23:33 |
| q_mj3_v6_s1_oc0 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 oc 조각 0/4 | tmp/gpuq/logs_mj3_v6_s1_oc0.out · done/mj3_v6_s1_oc0 | 11-14 23:35 |
| q_mj3_v6_s1_oc1 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 oc 조각 1/4 | tmp/gpuq/logs_mj3_v6_s1_oc1.out · done/mj3_v6_s1_oc1 | 11-15 00:05 |
- screen clatrmu_tru (11-15 00:0x): CLaTr μ TRUMANS 병렬 (GPU 0, 여유 ≥8 GB 일 때만), view 잠금 .scoring 으로 clatrmu 체인과 안 겹침
| q_mj3_v6_s1_oc2 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 oc 조각 2/4 | tmp/gpuq/logs_mj3_v6_s1_oc2.out · done/mj3_v6_s1_oc2 | 11-15 00:42 |
| q_mj3_v6_s1_oc3 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 oc 조각 3/4 | tmp/gpuq/logs_mj3_v6_s1_oc3.out · done/mj3_v6_s1_oc3 | 11-15 00:44 |
| q_mj3_v6_s1_free0 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 free 조각 0/4 | tmp/gpuq/logs_mj3_v6_s1_free0.out · done/mj3_v6_s1_free0 | 11-15 01:23 |
| q_mj3_v6_s1_free1 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 free 조각 1/4 | tmp/gpuq/logs_mj3_v6_s1_free1.out · done/mj3_v6_s1_free1 | 11-15 01:25 |
| q_mj3_v6_s1_free2 (gpuq, GPU 1) | multi-seed post: Ours+J3 v6 seed 1 free 조각 2/4 | tmp/gpuq/logs_mj3_v6_s1_free2.out · done/mj3_v6_s1_free2 | 11-15 01:31 |
| q_ms5_invall_v6_2 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 2/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_2.out · done/ms5_invall_v6_2 | 11-15 01:35 |
| q_mj3_v6_s1_free3 (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 free 조각 3/4 | tmp/gpuq/logs_mj3_v6_s1_free3.out · done/mj3_v6_s1_free3 | 11-15 01:50 |
| q_ms5_invall_v6_3 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 3/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_3.out · done/ms5_invall_v6_3 | 11-15 01:52 |
| q_ms5_invall_v6_4 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 4/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_4.out · done/ms5_invall_v6_4 | 11-15 01:52 |
| q_ms5_invall_v6_5 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 5/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_5.out · done/ms5_invall_v6_5 | 11-15 02:02 |
| q_ms5_invall_v6_6 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 6/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_6.out · done/ms5_invall_v6_6 | 11-15 02:02 |
| q_mj3_v6_s1_comb (gpuq, GPU 2) | multi-seed post: Ours+J3 v6 seed 1 합치기 | tmp/gpuq/logs_mj3_v6_s1_comb.out · done/mj3_v6_s1_comb | 11-15 02:22 |
| q_ms5_invall_v6_7 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 7/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_7.out · done/ms5_invall_v6_7 | 11-15 02:22 |
- 11-15 04:0x screen clatrmu_tru: TRUMANS CLaTr μ 남은 9 view (GPU 22 GB 여유 대기, 최대 12 h). 끝나면 python tmp/clatrmu/run.py --stage table 로 tru_main6·vlmfit·full 다시 쓰기 (자동은 tru_mu_table.csv 만).
| q_mspost_rc_s42_steer1 (gpuq, GPU 2) | mspost rc s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer1.out · done/mspost_rc_s42_steer1 | 11-15 04:00 |
| q_mspost_rc_s42_steer2 (gpuq, GPU 2) | mspost rc s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer2.out · done/mspost_rc_s42_steer2 | 11-15 04:00 |
| q_mspost_rc_s42_steer3 (gpuq, GPU 2) | mspost rc s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer3.out · done/mspost_rc_s42_steer3 | 11-15 04:00 |
| q_mspost_rc_s0_steer1 (gpuq, GPU 2) | mspost rc s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer1.out · done/mspost_rc_s0_steer1 | 11-15 04:00 |
| q_mspost_rc_s42_steer0 (gpuq, GPU 2) | mspost rc s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer0.out · done/mspost_rc_s42_steer0 | 11-15 04:06 |
| q_mspost_rc_s0_steer0 (gpuq, GPU 2) | mspost rc s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer0.out · done/mspost_rc_s0_steer0 | 11-15 04:06 |
| q_mspost_rc_s0_steer2 (gpuq, GPU 2) | mspost rc s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer2.out · done/mspost_rc_s0_steer2 | 11-15 04:06 |
| q_mspost_rc_s0_steer3 (gpuq, GPU 2) | mspost rc s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer3.out · done/mspost_rc_s0_steer3 | 11-15 04:06 |
| q_mspost_rc_s1_steer1 (gpuq, GPU 2) | mspost rc s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer1.out · done/mspost_rc_s1_steer1 | 11-15 04:08 |
| q_mspost_rc_s1_steer2 (gpuq, GPU 2) | mspost rc s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer2.out · done/mspost_rc_s1_steer2 | 11-15 04:08 |
| q_mspost_rc_s1_steer3 (gpuq, GPU 2) | mspost rc s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer3.out · done/mspost_rc_s1_steer3 | 11-15 04:08 |
| q_mspost_rc_s1_steer0 (gpuq, GPU 2) | mspost rc s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer0.out · done/mspost_rc_s1_steer0 | 11-15 04:12 |
| q_ms5_invall_v6_8 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 8/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_8.out · done/ms5_invall_v6_8 | 11-15 04:15 |
| q_ms5_invall_v6_3 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 3/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_3.out · done/ms5_invall_v6_3 | 11-15 04:33 |
| q_ms5_invall_v6_6 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 6/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_6.out · done/ms5_invall_v6_6 | 11-15 04:51 |
| q_ms5_invall_v6_9 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 9/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_9.out · done/ms5_invall_v6_9 | 11-15 04:53 |
| q_ms5_invall_v6_5 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 5/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_5.out · done/ms5_invall_v6_5 | 11-15 05:24 |
| q_ms5_invall_v6_3 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 3/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_3.out · done/ms5_invall_v6_3 | 11-15 06:01 |
| q_ms5_invall_v6_10 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 10/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_10.out · done/ms5_invall_v6_10 | 11-15 06:21 |
| q_ms5_invall_v6_6 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 6/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_6.out · done/ms5_invall_v6_6 | 11-15 07:29 |
| q_ms5_invall_v6_3 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 3/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_3.out · done/ms5_invall_v6_3 | 11-15 07:59 |
| q_ms5_invall_v6_5 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 5/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_5.out · done/ms5_invall_v6_5 | 11-15 08:26 |
| q_ms5_invall_v6_8 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 8/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_8.out · done/ms5_invall_v6_8 | 11-15 08:30 |
| q_ms5_invall_v6_9 (gpuq, GPU 1) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 9/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_9.out · done/ms5_invall_v6_9 | 11-15 09:41 |
| q_ms5_invall_v6_11 (gpuq, GPU 2) | v6 SiF visible 14 arm·seed 묶음, 영상 조각 11/12 (점군 영상당 한 번) | tmp/gpuq/logs_ms5_invall_v6_11.out · done/ms5_invall_v6_11 | 11-15 09:58 |
| q_mspost_rc_s42_steer1 (gpuq, GPU 1) | mspost rc s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer1.out · done/mspost_rc_s42_steer1 | 11-15 10:02 |
| q_mspost_rc_s42_steer2 (gpuq, GPU 1) | mspost rc s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer2.out · done/mspost_rc_s42_steer2 | 11-15 10:02 |
| q_mspost_rc_s42_steer3 (gpuq, GPU 1) | mspost rc s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer3.out · done/mspost_rc_s42_steer3 | 11-15 10:02 |
| q_mspost_rc_s0_steer1 (gpuq, GPU 1) | mspost rc s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer1.out · done/mspost_rc_s0_steer1 | 11-15 10:02 |
| q_mspost_rc_s0_steer2 (gpuq, GPU 1) | mspost rc s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer2.out · done/mspost_rc_s0_steer2 | 11-15 10:08 |
| q_mspost_rc_s0_steer3 (gpuq, GPU 1) | mspost rc s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer3.out · done/mspost_rc_s0_steer3 | 11-15 10:08 |
| q_mspost_rc_s42_steer0 (gpuq, GPU 1) | mspost rc s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer0.out · done/mspost_rc_s42_steer0 | 11-15 10:10 |
| q_mspost_rc_s0_steer0 (gpuq, GPU 1) | mspost rc s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer0.out · done/mspost_rc_s0_steer0 | 11-15 10:10 |
| q_mspost_rc_s1_steer1 (gpuq, GPU 1) | mspost rc s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer1.out · done/mspost_rc_s1_steer1 | 11-15 10:10 |
| q_mspost_rc_s1_steer2 (gpuq, GPU 1) | mspost rc s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer2.out · done/mspost_rc_s1_steer2 | 11-15 10:10 |
| q_mspost_rc_s1_steer3 (gpuq, GPU 1) | mspost rc s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer3.out · done/mspost_rc_s1_steer3 | 11-15 10:10 |
| q_mspost_rc_s1_steer0 (gpuq, GPU 1) | mspost rc s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer0.out · done/mspost_rc_s1_steer0 | 11-15 10:16 |
| q_ms5tru_gd_rel_s42_inv0 (gpuq, GPU 2) | ms5 tru gd_rel s42 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_gd_rel_s42_inv0.out · done/ms5tru_gd_rel_s42_inv0 | 11-15 10:43 |
| q_ms5tru_gd_rel_s42_inv1 (gpuq, GPU 2) | ms5 tru gd_rel s42 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_gd_rel_s42_inv1.out · done/ms5tru_gd_rel_s42_inv1 | 11-15 10:45 |
| q_x05_cs_inv_0 (gpuq, GPU 2) | scale05 cs SiF visible 조각 0/2 | tmp/gpuq/logs_x05_cs_inv_0.out · done/x05_cs_inv_0 | 11-15 10:47 |
| q_x05_cs_inv_1 (gpuq, GPU 1) | scale05 cs SiF visible 조각 1/2 | tmp/gpuq/logs_x05_cs_inv_1.out · done/x05_cs_inv_1 | 11-15 10:59 |
| q_r1010s_vlm1 (gpuq, GPU 2) | R1010 VLM 서버: 바꿔 쓰기·조합 문장·preset 고르기·순차·knob | tmp/gpuq/logs_r1010s_vlm1.out · done/r1010s_vlm1 | 11-15 11:29 |
| q_mspost_divmu_v6_et_ss300_s0 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 et_ss300 s0 | tmp/gpuq/logs_mspost_divmu_v6_et_ss300_s0.out · done/mspost_divmu_v6_et_ss300_s0 | 11-15 11:32 |
| q_mspost_divmu_v6_et_ss300_s1 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 et_ss300 s1 | tmp/gpuq/logs_mspost_divmu_v6_et_ss300_s1.out · done/mspost_divmu_v6_et_ss300_s1 | 11-15 11:32 |
| q_mspost_divmu_v6_gd_rel_s42 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 gd_rel s42 | tmp/gpuq/logs_mspost_divmu_v6_gd_rel_s42.out · done/mspost_divmu_v6_gd_rel_s42 | 11-15 11:32 |
| q_mspost_divmu_v6_gd_rel_s0 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 gd_rel s0 | tmp/gpuq/logs_mspost_divmu_v6_gd_rel_s0.out · done/mspost_divmu_v6_gd_rel_s0 | 11-15 11:32 |
| q_r1010s_gen1 (gpuq, GPU 2) | R1010 VLM 출력 → eval (pm3 para/comp/seq/oracle · knob 4 arm) | tmp/gpuq/logs_r1010s_gen1.out · done/r1010s_gen1 | 11-15 11:36 |
| q_r1010s_gen2 (gpuq, GPU 2) | R1010 traj·검색 부분집합 eval | tmp/gpuq/logs_r1010s_gen2.out · done/r1010s_gen2 | 11-15 11:36 |
| q_r1010s_ours (gpuq, GPU 2) | R1010 Ours 원문·바꿔 쓰기 (sub1000)·조합 (sub300) | tmp/gpuq/logs_r1010s_ours.out · done/r1010s_ours | 11-15 11:36 |
| q_mspost_divmu_v6_gd_rel_s1 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 gd_rel s1 | tmp/gpuq/logs_mspost_divmu_v6_gd_rel_s1.out · done/mspost_divmu_v6_gd_rel_s1 | 11-15 11:36 |
| q_mspost_divmu_v6_gdv54_s42 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 gdv54 s42 | tmp/gpuq/logs_mspost_divmu_v6_gdv54_s42.out · done/mspost_divmu_v6_gdv54_s42 | 11-15 11:36 |
| q_r1010s_gen1 (gpuq, GPU 2) | R1010 VLM 출력 → eval (pm3 para/comp/seq/oracle · knob 4 arm) | tmp/gpuq/logs_r1010s_gen1.out · done/r1010s_gen1 | 11-15 11:38 |
| q_r1010s_gen2 (gpuq, GPU 2) | R1010 traj·검색 부분집합 eval | tmp/gpuq/logs_r1010s_gen2.out · done/r1010s_gen2 | 11-15 11:38 |
| q_r1010s_gen1 (gpuq, GPU 1) | R1010 VLM 출력 → eval (pm3 para/comp/seq/oracle · knob 4 arm) | tmp/gpuq/logs_r1010s_gen1.out · done/r1010s_gen1 | 11-15 11:40 |
| q_r1010s_gen2 (gpuq, GPU 1) | R1010 traj·검색 부분집합 eval | tmp/gpuq/logs_r1010s_gen2.out · done/r1010s_gen2 | 11-15 11:40 |
| q_r1010s_ours (gpuq, GPU 1) | R1010 Ours 원문·바꿔 쓰기 (sub1000)·조합 (sub300) | tmp/gpuq/logs_r1010s_ours.out · done/r1010s_ours | 11-15 11:40 |
| q_mspost_divmu_v6_gdv54_s0 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 gdv54 s0 | tmp/gpuq/logs_mspost_divmu_v6_gdv54_s0.out · done/mspost_divmu_v6_gdv54_s0 | 11-15 11:40 |
| q_mspost_divmu_v6_gdv54_s1 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 gdv54 s1 | tmp/gpuq/logs_mspost_divmu_v6_gdv54_s1.out · done/mspost_divmu_v6_gdv54_s1 | 11-15 11:40 |
| q_mspost_divmu_v6_pm3_s42 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 pm3 s42 | tmp/gpuq/logs_mspost_divmu_v6_pm3_s42.out · done/mspost_divmu_v6_pm3_s42 | 11-15 11:40 |
| q_mspost_divmu_v6_pm3_s0 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 pm3 s0 | tmp/gpuq/logs_mspost_divmu_v6_pm3_s0.out · done/mspost_divmu_v6_pm3_s0 | 11-15 11:40 |
| q_mspost_divmu_v6_pm3_s1 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 pm3 s1 | tmp/gpuq/logs_mspost_divmu_v6_pm3_s1.out · done/mspost_divmu_v6_pm3_s1 | 11-15 11:40 |
| q_r1010s_comp (gpuq, GPU 1) | R1010 조합 지표 (앞·뒤 절반) | tmp/gpuq/logs_r1010s_comp.out · done/r1010s_comp | 11-15 11:42 |
| q_r1010s_score_rob_pm3_para (gpuq, GPU 1) | R1010 rob_pm3_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010s_score_rob_pm3_para.out · done/r1010s_score_rob_pm3_para | 11-15 11:42 |
| q_r1010s_score_traj_vlm (gpuq, GPU 1) | R1010 traj_vlm 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010s_score_traj_vlm.out · done/r1010s_score_traj_vlm | 11-15 11:42 |
| q_r1010s_score_rob_pm3_para (gpuq, GPU 1) | R1010 rob_pm3_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010s_score_rob_pm3_para.out · done/r1010s_score_rob_pm3_para | 11-15 11:44 |
| q_r1010s_score_traj_vlm (gpuq, GPU 1) | R1010 traj_vlm 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010s_score_traj_vlm.out · done/r1010s_score_traj_vlm | 11-15 11:44 |
| q_r1010s_score_rob_pm3_para (gpuq, GPU 1) | R1010 rob_pm3_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010s_score_rob_pm3_para.out · done/r1010s_score_rob_pm3_para | 11-15 11:46 |
| q_r1010s_score_traj_vlm (gpuq, GPU 1) | R1010 traj_vlm 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010s_score_traj_vlm.out · done/r1010s_score_traj_vlm | 11-15 11:46 |
| q_r1010s_ours (gpuq, GPU 2) | R1010 Ours 원문·바꿔 쓰기 (sub1000)·조합 (sub300) | tmp/gpuq/logs_r1010s_ours.out · done/r1010s_ours | 11-15 11:48 |
| q_r1010s_score_rob_pm3_para (gpuq, GPU 1) | R1010 rob_pm3_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010s_score_rob_pm3_para.out · done/r1010s_score_rob_pm3_para | 11-15 11:48 |
| q_r1010s_inv_rob_pm3_para_c0 (gpuq, GPU 1) | R1010 rob_pm3_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010s_inv_rob_pm3_para_c0.out · done/r1010s_inv_rob_pm3_para_c0 | 11-15 11:48 |
| q_r1010s_score_traj_vlm (gpuq, GPU 1) | R1010 traj_vlm 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010s_score_traj_vlm.out · done/r1010s_score_traj_vlm | 11-15 11:48 |
| q_r1010s_inv_traj_vlm_c0 (gpuq, GPU 2) | R1010 traj_vlm SiF visible 조각 0/1 | tmp/gpuq/logs_r1010s_inv_traj_vlm_c0.out · done/r1010s_inv_traj_vlm_c0 | 11-15 11:48 |
| q_r1010s_render (gpuq, GPU 1) | R1010 judge 용 depth warp (sub200, SOURCE|GT|4 arm) | tmp/gpuq/logs_r1010s_render.out · done/r1010s_render | 11-15 11:48 |
| q_r1010s_comp (gpuq, GPU 1) | R1010 조합 지표 (앞·뒤 절반) | tmp/gpuq/logs_r1010s_comp.out · done/r1010s_comp | 11-15 11:50 |
| q_r1010_prep (gpuq, GPU 2) | R1010 부분집합 (sub1000·300·200) + GT knob fit (CPU) | tmp/gpuq/logs_r1010_prep.out · done/r1010_prep | 11-15 11:50 |
| q_r1010s_ours (gpuq, GPU 1) | R1010 Ours 원문·바꿔 쓰기 (sub1000)·조합 (sub300) | tmp/gpuq/logs_r1010s_ours.out · done/r1010s_ours | 11-15 11:50 |
| q_r1010s_inv_rob_pm3_para_c0 (gpuq, GPU 2) | R1010 rob_pm3_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010s_inv_rob_pm3_para_c0.out · done/r1010s_inv_rob_pm3_para_c0 | 11-15 11:50 |
| q_r1010s_inv_traj_vlm_c0 (gpuq, GPU 2) | R1010 traj_vlm SiF visible 조각 0/1 | tmp/gpuq/logs_r1010s_inv_traj_vlm_c0.out · done/r1010s_inv_traj_vlm_c0 | 11-15 11:50 |
| q_r1010s_render (gpuq, GPU 1) | R1010 judge 용 depth warp (sub200, SOURCE|GT|4 arm) | tmp/gpuq/logs_r1010s_render.out · done/r1010s_render | 11-15 11:50 |
| q_mspost_divmu_v6_vlmfit_s42 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 vlmfit s42 | tmp/gpuq/logs_mspost_divmu_v6_vlmfit_s42.out · done/mspost_divmu_v6_vlmfit_s42 | 11-15 11:50 |
| q_mspost_divmu_v6_vlmfit_s0 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 v6 vlmfit s0 | tmp/gpuq/logs_mspost_divmu_v6_vlmfit_s0.out · done/mspost_divmu_v6_vlmfit_s0 | 11-15 11:50 |
| q_r1010s_comp (gpuq, GPU 1) | R1010 조합 지표 (앞·뒤 절반) | tmp/gpuq/logs_r1010s_comp.out · done/r1010s_comp | 11-15 11:52 |
| q_r1010_prep (gpuq, GPU 1) | R1010 부분집합 (sub1000·300·200) + GT knob fit (CPU) | tmp/gpuq/logs_r1010_prep.out · done/r1010_prep | 11-15 11:52 |
| q_r1010s_inv_rob_pm3_para_c0 (gpuq, GPU 1) | R1010 rob_pm3_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010s_inv_rob_pm3_para_c0.out · done/r1010s_inv_rob_pm3_para_c0 | 11-15 11:52 |
| q_r1010s_inv_traj_vlm_c0 (gpuq, GPU 1) | R1010 traj_vlm SiF visible 조각 0/1 | tmp/gpuq/logs_r1010s_inv_traj_vlm_c0.out · done/r1010s_inv_traj_vlm_c0 | 11-15 11:52 |
| q_r1010s_render (gpuq, GPU 2) | R1010 judge 용 depth warp (sub200, SOURCE|GT|4 arm) | tmp/gpuq/logs_r1010s_render.out · done/r1010s_render | 11-15 11:52 |
| q_mspost_divmu_v6_vlmfit_s1 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 v6 vlmfit s1 | tmp/gpuq/logs_mspost_divmu_v6_vlmfit_s1.out · done/mspost_divmu_v6_vlmfit_s1 | 11-15 11:52 |
| q_r1010_prep (gpuq, GPU 1) | R1010 부분집합 (sub1000·300·200) + GT knob fit (CPU) | tmp/gpuq/logs_r1010_prep.out · done/r1010_prep | 11-15 11:54 |
| q_r1010s_inv_rob_pm3_para_c0 (gpuq, GPU 1) | R1010 rob_pm3_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010s_inv_rob_pm3_para_c0.out · done/r1010s_inv_rob_pm3_para_c0 | 11-15 11:54 |
| q_r1010s_inv_traj_vlm_c0 (gpuq, GPU 2) | R1010 traj_vlm SiF visible 조각 0/1 | tmp/gpuq/logs_r1010s_inv_traj_vlm_c0.out · done/r1010s_inv_traj_vlm_c0 | 11-15 11:54 |
| q_r1010s_render (gpuq, GPU 1) | R1010 judge 용 depth warp (sub200, SOURCE|GT|4 arm) | tmp/gpuq/logs_r1010s_render.out · done/r1010s_render | 11-15 11:54 |
| q_r1010_retr (gpuq, GPU 1) | R1010 검색 baseline (umT5 최근접, CPU) | tmp/gpuq/logs_r1010_retr.out · done/r1010_retr | 11-15 11:56 |
| q_r1010_retr (gpuq, GPU 1) | R1010 검색 baseline (umT5 최근접, CPU) | tmp/gpuq/logs_r1010_retr.out · done/r1010_retr | 11-15 11:58 |
| q_r1010s_vlm3 (gpuq, GPU 2) | R1010 VLM 서버: judge (user study + sub200) | tmp/gpuq/logs_r1010s_vlm3.out · done/r1010s_vlm3 | 11-15 11:58 |
| q_r1010_vlm1 (gpuq, GPU 1) | R1010 VLM 서버: 바꿔 쓰기·조합 문장·preset 고르기·순차·knob | tmp/gpuq/logs_r1010_vlm1.out · done/r1010_vlm1 | 11-15 11:58 |
| q_mspost_divmu_v6_agg (gpuq, GPU 1) | mspost μ diversity 집계 v6 | tmp/gpuq/logs_mspost_divmu_v6_agg.out · done/mspost_divmu_v6_agg | 11-15 11:58 |
| q_r1010_retr (gpuq, GPU 1) | R1010 검색 baseline (umT5 최근접, CPU) | tmp/gpuq/logs_r1010_retr.out · done/r1010_retr | 11-15 12:00 |
| q_r1010s_vlm3 (gpuq, GPU 2) | R1010 VLM 서버: judge (user study + sub200) | tmp/gpuq/logs_r1010s_vlm3.out · done/r1010s_vlm3 | 11-15 12:00 |
| q_r1010_vlm1 (gpuq, GPU 1) | R1010 VLM 서버: 바꿔 쓰기·조합 문장·preset 고르기·순차·knob | tmp/gpuq/logs_r1010_vlm1.out · done/r1010_vlm1 | 11-15 12:00 |
| q_mspost_divmu_v6_agg (gpuq, GPU 1) | mspost μ diversity 집계 v6 | tmp/gpuq/logs_mspost_divmu_v6_agg.out · done/mspost_divmu_v6_agg | 11-15 12:00 |
| q_r1010s_vlm3 (gpuq, GPU 1) | R1010 VLM 서버: judge (user study + sub200) | tmp/gpuq/logs_r1010s_vlm3.out · done/r1010s_vlm3 | 11-15 12:02 |
| q_r1010_vlm1 (gpuq, GPU 2) | R1010 VLM 서버: 바꿔 쓰기·조합 문장·preset 고르기·순차·knob | tmp/gpuq/logs_r1010_vlm1.out · done/r1010_vlm1 | 11-15 12:02 |
| q_mspost_divmu_v6_agg (gpuq, GPU 1) | mspost μ diversity 집계 v6 | tmp/gpuq/logs_mspost_divmu_v6_agg.out · done/mspost_divmu_v6_agg | 11-15 12:02 |
| q_r1010s_vlm3 (gpuq, GPU 1) | R1010 VLM 서버: judge (user study + sub200) | tmp/gpuq/logs_r1010s_vlm3.out · done/r1010s_vlm3 | 11-15 12:04 |
| q_r1010_vlm1 (gpuq, GPU 2) | R1010 VLM 서버: 바꿔 쓰기·조합 문장·preset 고르기·순차·knob | tmp/gpuq/logs_r1010_vlm1.out · done/r1010_vlm1 | 11-15 12:04 |
| q_mspost_divmu_v6_agg (gpuq, GPU 1) | mspost μ diversity 집계 v6 | tmp/gpuq/logs_mspost_divmu_v6_agg.out · done/mspost_divmu_v6_agg | 11-15 12:04 |
| q_r1010_gen1 (gpuq, GPU 1) | R1010 VLM 출력 → eval (pm3 para/comp/seq/oracle · knob 4 arm) | tmp/gpuq/logs_r1010_gen1.out · done/r1010_gen1 | 11-15 12:06 |
| q_r1010_ours (gpuq, GPU 2) | R1010 Ours 원문·바꿔 쓰기 (sub1000)·조합 (sub300) | tmp/gpuq/logs_r1010_ours.out · done/r1010_ours | 11-15 12:06 |
| q_r1010_vlm2 (gpuq, GPU 1) | R1010 VLM 서버: 궤적 키프레임 (sub1000) | tmp/gpuq/logs_r1010_vlm2.out · done/r1010_vlm2 | 11-15 12:06 |
| q_r1010_score_retr_k1 (gpuq, GPU 2) | R1010 retr_k1 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k1.out · done/r1010_score_retr_k1 | 11-15 12:06 |
| q_r1010_score_retr_k5 (gpuq, GPU 2) | R1010 retr_k5 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k5.out · done/r1010_score_retr_k5 | 11-15 12:06 |
| q_r1010_gen1 (gpuq, GPU 1) | R1010 VLM 출력 → eval (pm3 para/comp/seq/oracle · knob 4 arm) | tmp/gpuq/logs_r1010_gen1.out · done/r1010_gen1 | 11-15 12:09 |
| q_r1010_ours (gpuq, GPU 2) | R1010 Ours 원문·바꿔 쓰기 (sub1000)·조합 (sub300) | tmp/gpuq/logs_r1010_ours.out · done/r1010_ours | 11-15 12:09 |
| q_r1010_vlm2 (gpuq, GPU 1) | R1010 VLM 서버: 궤적 키프레임 (sub1000) | tmp/gpuq/logs_r1010_vlm2.out · done/r1010_vlm2 | 11-15 12:09 |
| q_r1010_score_retr_k1 (gpuq, GPU 2) | R1010 retr_k1 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k1.out · done/r1010_score_retr_k1 | 11-15 12:09 |
| q_r1010_score_retr_k5 (gpuq, GPU 2) | R1010 retr_k5 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k5.out · done/r1010_score_retr_k5 | 11-15 12:09 |
| q_r1010_gen1 (gpuq, GPU 1) | R1010 VLM 출력 → eval (pm3 para/comp/seq/oracle · knob 4 arm) | tmp/gpuq/logs_r1010_gen1.out · done/r1010_gen1 | 11-15 12:11 |
| q_r1010_ours (gpuq, GPU 2) | R1010 Ours 원문·바꿔 쓰기 (sub1000)·조합 (sub300) | tmp/gpuq/logs_r1010_ours.out · done/r1010_ours | 11-15 12:11 |
| q_r1010_vlm2 (gpuq, GPU 1) | R1010 VLM 서버: 궤적 키프레임 (sub1000) | tmp/gpuq/logs_r1010_vlm2.out · done/r1010_vlm2 | 11-15 12:11 |
| q_r1010_score_retr_k1 (gpuq, GPU 2) | R1010 retr_k1 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k1.out · done/r1010_score_retr_k1 | 11-15 12:11 |
| q_r1010_score_retr_k5 (gpuq, GPU 2) | R1010 retr_k5 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k5.out · done/r1010_score_retr_k5 | 11-15 12:11 |
| q_r1010_comp (gpuq, GPU 1) | R1010 조합 지표 (앞·뒤 절반) | tmp/gpuq/logs_r1010_comp.out · done/r1010_comp | 11-15 12:13 |
| q_r1010_ours (gpuq, GPU 2) | R1010 Ours 원문·바꿔 쓰기 (sub1000)·조합 (sub300) | tmp/gpuq/logs_r1010_ours.out · done/r1010_ours | 11-15 12:13 |
| q_r1010_vlm2 (gpuq, GPU 1) | R1010 VLM 서버: 궤적 키프레임 (sub1000) | tmp/gpuq/logs_r1010_vlm2.out · done/r1010_vlm2 | 11-15 12:13 |
| q_r1010_score_rob_pm3_orig (gpuq, GPU 2) | R1010 rob_pm3_orig 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_pm3_orig.out · done/r1010_score_rob_pm3_orig | 11-15 12:13 |
| q_r1010_score_rob_pm3_para (gpuq, GPU 2) | R1010 rob_pm3_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_pm3_para.out · done/r1010_score_rob_pm3_para | 11-15 12:13 |
| q_r1010_comp (gpuq, GPU 1) | R1010 조합 지표 (앞·뒤 절반) | tmp/gpuq/logs_r1010_comp.out · done/r1010_comp | 11-15 12:15 |
| q_r1010_gen2 (gpuq, GPU 2) | R1010 traj·검색 부분집합 eval | tmp/gpuq/logs_r1010_gen2.out · done/r1010_gen2 | 11-15 12:15 |
| q_r1010_score_rob_ours_orig (gpuq, GPU 1) | R1010 rob_ours_orig 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_ours_orig.out · done/r1010_score_rob_ours_orig | 11-15 12:15 |
| q_r1010_inv_rob_ours_orig_c0 (gpuq, GPU 2) | R1010 rob_ours_orig SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_ours_orig_c0.out · done/r1010_inv_rob_ours_orig_c0 | 11-15 12:15 |
| q_r1010_score_rob_ours_para (gpuq, GPU 1) | R1010 rob_ours_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_ours_para.out · done/r1010_score_rob_ours_para | 11-15 12:15 |
| q_r1010_inv_rob_ours_para_c0 (gpuq, GPU 1) | R1010 rob_ours_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_ours_para_c0.out · done/r1010_inv_rob_ours_para_c0 | 11-15 12:15 |
| q_r1010_score_comp_ours (gpuq, GPU 2) | R1010 comp_ours 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_ours.out · done/r1010_score_comp_ours | 11-15 12:15 |
| q_r1010_inv_comp_ours_c0 (gpuq, GPU 2) | R1010 comp_ours SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_ours_c0.out · done/r1010_inv_comp_ours_c0 | 11-15 12:15 |
| q_r1010_comp (gpuq, GPU 1) | R1010 조합 지표 (앞·뒤 절반) | tmp/gpuq/logs_r1010_comp.out · done/r1010_comp | 11-15 12:17 |
| q_r1010_gen2 (gpuq, GPU 2) | R1010 traj·검색 부분집합 eval | tmp/gpuq/logs_r1010_gen2.out · done/r1010_gen2 | 11-15 12:17 |
| q_r1010_score_rob_ours_orig (gpuq, GPU 1) | R1010 rob_ours_orig 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_ours_orig.out · done/r1010_score_rob_ours_orig | 11-15 12:17 |
| q_r1010_inv_rob_ours_orig_c0 (gpuq, GPU 2) | R1010 rob_ours_orig SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_ours_orig_c0.out · done/r1010_inv_rob_ours_orig_c0 | 11-15 12:17 |
| q_r1010_score_rob_ours_para (gpuq, GPU 1) | R1010 rob_ours_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_ours_para.out · done/r1010_score_rob_ours_para | 11-15 12:17 |
| q_r1010_inv_rob_ours_para_c0 (gpuq, GPU 1) | R1010 rob_ours_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_ours_para_c0.out · done/r1010_inv_rob_ours_para_c0 | 11-15 12:17 |
| q_r1010_score_comp_ours (gpuq, GPU 2) | R1010 comp_ours 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_ours.out · done/r1010_score_comp_ours | 11-15 12:17 |
| q_r1010_inv_comp_ours_c0 (gpuq, GPU 2) | R1010 comp_ours SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_ours_c0.out · done/r1010_inv_comp_ours_c0 | 11-15 12:17 |
| q_r1010_gen2 (gpuq, GPU 1) | R1010 traj·검색 부분집합 eval | tmp/gpuq/logs_r1010_gen2.out · done/r1010_gen2 | 11-15 12:19 |
| q_r1010_score_rob_ours_orig (gpuq, GPU 2) | R1010 rob_ours_orig 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_ours_orig.out · done/r1010_score_rob_ours_orig | 11-15 12:19 |
| q_r1010_inv_rob_ours_orig_c0 (gpuq, GPU 1) | R1010 rob_ours_orig SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_ours_orig_c0.out · done/r1010_inv_rob_ours_orig_c0 | 11-15 12:19 |
| q_r1010_score_rob_ours_para (gpuq, GPU 2) | R1010 rob_ours_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_ours_para.out · done/r1010_score_rob_ours_para | 11-15 12:19 |
| q_r1010_inv_rob_ours_para_c0 (gpuq, GPU 2) | R1010 rob_ours_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_ours_para_c0.out · done/r1010_inv_rob_ours_para_c0 | 11-15 12:19 |
| q_r1010_score_comp_ours (gpuq, GPU 1) | R1010 comp_ours 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_ours.out · done/r1010_score_comp_ours | 11-15 12:19 |
| q_r1010_inv_comp_ours_c0 (gpuq, GPU 1) | R1010 comp_ours SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_ours_c0.out · done/r1010_inv_comp_ours_c0 | 11-15 12:19 |
| q_r1010_score_rob_pm3_orig (gpuq, GPU 2) | R1010 rob_pm3_orig 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_pm3_orig.out · done/r1010_score_rob_pm3_orig | 11-15 12:19 |
| q_r1010_score_rob_ours_orig (gpuq, GPU 1) | R1010 rob_ours_orig 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_ours_orig.out · done/r1010_score_rob_ours_orig | 11-15 12:21 |
| q_r1010_inv_rob_ours_orig_c0 (gpuq, GPU 2) | R1010 rob_ours_orig SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_ours_orig_c0.out · done/r1010_inv_rob_ours_orig_c0 | 11-15 12:21 |
| q_r1010_score_rob_ours_para (gpuq, GPU 1) | R1010 rob_ours_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_ours_para.out · done/r1010_score_rob_ours_para | 11-15 12:21 |
| q_r1010_inv_rob_ours_para_c0 (gpuq, GPU 1) | R1010 rob_ours_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_ours_para_c0.out · done/r1010_inv_rob_ours_para_c0 | 11-15 12:21 |
| q_r1010_score_comp_ours (gpuq, GPU 2) | R1010 comp_ours 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_ours.out · done/r1010_score_comp_ours | 11-15 12:21 |
| q_r1010_inv_comp_ours_c0 (gpuq, GPU 2) | R1010 comp_ours SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_ours_c0.out · done/r1010_inv_comp_ours_c0 | 11-15 12:21 |
| q_r1010_score_rob_pm3_orig (gpuq, GPU 1) | R1010 rob_pm3_orig 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_pm3_orig.out · done/r1010_score_rob_pm3_orig | 11-15 12:21 |
| q_r1010_score_rob_pm3_para (gpuq, GPU 1) | R1010 rob_pm3_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_pm3_para.out · done/r1010_score_rob_pm3_para | 11-15 12:21 |
| q_r1010_score_rob_pm3_orig (gpuq, GPU 1) | R1010 rob_pm3_orig 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_pm3_orig.out · done/r1010_score_rob_pm3_orig | 11-15 12:23 |
| q_r1010_inv_rob_pm3_orig_c0 (gpuq, GPU 2) | R1010 rob_pm3_orig SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_pm3_orig_c0.out · done/r1010_inv_rob_pm3_orig_c0 | 11-15 12:23 |
| q_r1010_score_rob_pm3_para (gpuq, GPU 1) | R1010 rob_pm3_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_pm3_para.out · done/r1010_score_rob_pm3_para | 11-15 12:23 |
| q_r1010_inv_rob_pm3_para_c0 (gpuq, GPU 1) | R1010 rob_pm3_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_pm3_para_c0.out · done/r1010_inv_rob_pm3_para_c0 | 11-15 12:23 |
| q_r1010_score_comp_pm3one (gpuq, GPU 2) | R1010 comp_pm3one 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_pm3one.out · done/r1010_score_comp_pm3one | 11-15 12:23 |
| q_r1010_inv_comp_pm3one_c0 (gpuq, GPU 2) | R1010 comp_pm3one SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_pm3one_c0.out · done/r1010_inv_comp_pm3one_c0 | 11-15 12:23 |
| q_r1010_score_comp_pm3seq (gpuq, GPU 1) | R1010 comp_pm3seq 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_pm3seq.out · done/r1010_score_comp_pm3seq | 11-15 12:23 |
| q_r1010_score_comp_oracleseq (gpuq, GPU 1) | R1010 comp_oracleseq 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_oracleseq.out · done/r1010_score_comp_oracleseq | 11-15 12:23 |
| q_r1010_inv_rob_pm3_orig_c0 (gpuq, GPU 1) | R1010 rob_pm3_orig SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_pm3_orig_c0.out · done/r1010_inv_rob_pm3_orig_c0 | 11-15 12:25 |
| q_r1010_score_rob_pm3_para (gpuq, GPU 2) | R1010 rob_pm3_para 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_rob_pm3_para.out · done/r1010_score_rob_pm3_para | 11-15 12:25 |
| q_r1010_inv_rob_pm3_para_c0 (gpuq, GPU 2) | R1010 rob_pm3_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_pm3_para_c0.out · done/r1010_inv_rob_pm3_para_c0 | 11-15 12:25 |
| q_r1010_score_comp_pm3one (gpuq, GPU 1) | R1010 comp_pm3one 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_pm3one.out · done/r1010_score_comp_pm3one | 11-15 12:25 |
| q_r1010_inv_comp_pm3one_c0 (gpuq, GPU 1) | R1010 comp_pm3one SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_pm3one_c0.out · done/r1010_inv_comp_pm3one_c0 | 11-15 12:25 |
| q_r1010_score_comp_pm3seq (gpuq, GPU 2) | R1010 comp_pm3seq 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_pm3seq.out · done/r1010_score_comp_pm3seq | 11-15 12:25 |
| q_r1010_score_comp_oracleseq (gpuq, GPU 2) | R1010 comp_oracleseq 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_oracleseq.out · done/r1010_score_comp_oracleseq | 11-15 12:25 |
| q_r1010_score_knob_gtP_meanK (gpuq, GPU 2) | R1010 knob_gtP_meanK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_meanK.out · done/r1010_score_knob_gtP_meanK | 11-15 12:25 |
| q_r1010_inv_rob_pm3_orig_c0 (gpuq, GPU 1) | R1010 rob_pm3_orig SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_pm3_orig_c0.out · done/r1010_inv_rob_pm3_orig_c0 | 11-15 12:27 |
| q_r1010_inv_rob_pm3_para_c0 (gpuq, GPU 2) | R1010 rob_pm3_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_pm3_para_c0.out · done/r1010_inv_rob_pm3_para_c0 | 11-15 12:27 |
| q_r1010_score_comp_pm3one (gpuq, GPU 1) | R1010 comp_pm3one 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_pm3one.out · done/r1010_score_comp_pm3one | 11-15 12:27 |
| q_r1010_inv_comp_pm3one_c0 (gpuq, GPU 2) | R1010 comp_pm3one SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_pm3one_c0.out · done/r1010_inv_comp_pm3one_c0 | 11-15 12:27 |
| q_r1010_score_comp_pm3seq (gpuq, GPU 1) | R1010 comp_pm3seq 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_pm3seq.out · done/r1010_score_comp_pm3seq | 11-15 12:27 |
| q_r1010_score_comp_oracleseq (gpuq, GPU 1) | R1010 comp_oracleseq 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_oracleseq.out · done/r1010_score_comp_oracleseq | 11-15 12:27 |
| q_r1010_score_knob_gtP_meanK (gpuq, GPU 2) | R1010 knob_gtP_meanK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_meanK.out · done/r1010_score_knob_gtP_meanK | 11-15 12:27 |
| q_r1010_score_knob_vlmP_vlmK (gpuq, GPU 1) | R1010 knob_vlmP_vlmK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_vlmP_vlmK.out · done/r1010_score_knob_vlmP_vlmK | 11-15 12:27 |
| q_r1010_inv_rob_pm3_orig_c0 (gpuq, GPU 1) | R1010 rob_pm3_orig SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_pm3_orig_c0.out · done/r1010_inv_rob_pm3_orig_c0 | 11-15 12:29 |
| q_r1010_inv_rob_pm3_para_c0 (gpuq, GPU 2) | R1010 rob_pm3_para SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_rob_pm3_para_c0.out · done/r1010_inv_rob_pm3_para_c0 | 11-15 12:29 |
| q_r1010_score_comp_pm3one (gpuq, GPU 1) | R1010 comp_pm3one 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_pm3one.out · done/r1010_score_comp_pm3one | 11-15 12:29 |
| q_r1010_inv_comp_pm3one_c0 (gpuq, GPU 2) | R1010 comp_pm3one SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_pm3one_c0.out · done/r1010_inv_comp_pm3one_c0 | 11-15 12:29 |
| q_r1010_score_comp_pm3seq (gpuq, GPU 1) | R1010 comp_pm3seq 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_pm3seq.out · done/r1010_score_comp_pm3seq | 11-15 12:29 |
| q_r1010_score_comp_oracleseq (gpuq, GPU 1) | R1010 comp_oracleseq 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_comp_oracleseq.out · done/r1010_score_comp_oracleseq | 11-15 12:29 |
| q_r1010_score_knob_gtP_meanK (gpuq, GPU 2) | R1010 knob_gtP_meanK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_meanK.out · done/r1010_score_knob_gtP_meanK | 11-15 12:29 |
| q_r1010_score_knob_vlmP_vlmK (gpuq, GPU 1) | R1010 knob_vlmP_vlmK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_vlmP_vlmK.out · done/r1010_score_knob_vlmP_vlmK | 11-15 12:29 |
| q_r1010_inv_comp_pm3seq_c0 (gpuq, GPU 1) | R1010 comp_pm3seq SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_pm3seq_c0.out · done/r1010_inv_comp_pm3seq_c0 | 11-15 12:31 |
| q_r1010_inv_comp_oracleseq_c0 (gpuq, GPU 2) | R1010 comp_oracleseq SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_oracleseq_c0.out · done/r1010_inv_comp_oracleseq_c0 | 11-15 12:31 |
| q_r1010_score_knob_gtP_meanK (gpuq, GPU 1) | R1010 knob_gtP_meanK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_meanK.out · done/r1010_score_knob_gtP_meanK | 11-15 12:31 |
| q_r1010_inv_knob_gtP_meanK_c0 (gpuq, GPU 2) | R1010 knob_gtP_meanK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c0.out · done/r1010_inv_knob_gtP_meanK_c0 | 11-15 12:31 |
| q_r1010_inv_knob_gtP_meanK_c1 (gpuq, GPU 1) | R1010 knob_gtP_meanK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c1.out · done/r1010_inv_knob_gtP_meanK_c1 | 11-15 12:31 |
| q_r1010_score_knob_vlmP_vlmK (gpuq, GPU 2) | R1010 knob_vlmP_vlmK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_vlmP_vlmK.out · done/r1010_score_knob_vlmP_vlmK | 11-15 12:31 |
| q_r1010_inv_comp_pm3seq_c0 (gpuq, GPU 1) | R1010 comp_pm3seq SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_pm3seq_c0.out · done/r1010_inv_comp_pm3seq_c0 | 11-15 12:33 |
| q_r1010_inv_comp_oracleseq_c0 (gpuq, GPU 2) | R1010 comp_oracleseq SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_oracleseq_c0.out · done/r1010_inv_comp_oracleseq_c0 | 11-15 12:33 |
| q_r1010_inv_knob_gtP_meanK_c0 (gpuq, GPU 1) | R1010 knob_gtP_meanK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c0.out · done/r1010_inv_knob_gtP_meanK_c0 | 11-15 12:33 |
| q_r1010_inv_knob_gtP_meanK_c1 (gpuq, GPU 2) | R1010 knob_gtP_meanK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c1.out · done/r1010_inv_knob_gtP_meanK_c1 | 11-15 12:33 |
| q_r1010_score_knob_vlmP_vlmK (gpuq, GPU 1) | R1010 knob_vlmP_vlmK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_vlmP_vlmK.out · done/r1010_score_knob_vlmP_vlmK | 11-15 12:33 |
| q_r1010_score_knob_gtP_gtK (gpuq, GPU 2) | R1010 knob_gtP_gtK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_gtK.out · done/r1010_score_knob_gtP_gtK | 11-15 12:33 |
| q_r1010_inv_comp_pm3seq_c0 (gpuq, GPU 1) | R1010 comp_pm3seq SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_pm3seq_c0.out · done/r1010_inv_comp_pm3seq_c0 | 11-15 12:35 |
| q_r1010_inv_comp_oracleseq_c0 (gpuq, GPU 2) | R1010 comp_oracleseq SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_oracleseq_c0.out · done/r1010_inv_comp_oracleseq_c0 | 11-15 12:35 |
| q_r1010_inv_knob_gtP_meanK_c0 (gpuq, GPU 1) | R1010 knob_gtP_meanK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c0.out · done/r1010_inv_knob_gtP_meanK_c0 | 11-15 12:35 |
| q_r1010_inv_knob_gtP_meanK_c1 (gpuq, GPU 2) | R1010 knob_gtP_meanK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c1.out · done/r1010_inv_knob_gtP_meanK_c1 | 11-15 12:35 |
| q_r1010_score_knob_gtP_gtK (gpuq, GPU 1) | R1010 knob_gtP_gtK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_gtK.out · done/r1010_score_knob_gtP_gtK | 11-15 12:35 |
| q_r1010_score_knob_gtP_vlmK (gpuq, GPU 2) | R1010 knob_gtP_vlmK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_vlmK.out · done/r1010_score_knob_gtP_vlmK | 11-15 12:35 |
| q_r1010_inv_comp_pm3seq_c0 (gpuq, GPU 1) | R1010 comp_pm3seq SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_pm3seq_c0.out · done/r1010_inv_comp_pm3seq_c0 | 11-15 12:37 |
| q_r1010_inv_comp_oracleseq_c0 (gpuq, GPU 2) | R1010 comp_oracleseq SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_comp_oracleseq_c0.out · done/r1010_inv_comp_oracleseq_c0 | 11-15 12:37 |
| q_r1010_inv_knob_gtP_meanK_c0 (gpuq, GPU 1) | R1010 knob_gtP_meanK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c0.out · done/r1010_inv_knob_gtP_meanK_c0 | 11-15 12:37 |
| q_r1010_inv_knob_gtP_meanK_c1 (gpuq, GPU 2) | R1010 knob_gtP_meanK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c1.out · done/r1010_inv_knob_gtP_meanK_c1 | 11-15 12:37 |
| q_r1010_score_knob_gtP_gtK (gpuq, GPU 1) | R1010 knob_gtP_gtK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_gtK.out · done/r1010_score_knob_gtP_gtK | 11-15 12:37 |
| q_r1010_score_knob_gtP_vlmK (gpuq, GPU 2) | R1010 knob_gtP_vlmK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_vlmK.out · done/r1010_score_knob_gtP_vlmK | 11-15 12:37 |
| q_r1010_inv_knob_gtP_meanK_c2 (gpuq, GPU 1) | R1010 knob_gtP_meanK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c2.out · done/r1010_inv_knob_gtP_meanK_c2 | 11-15 12:39 |
| q_r1010_inv_knob_vlmP_vlmK_c0 (gpuq, GPU 2) | R1010 knob_vlmP_vlmK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c0.out · done/r1010_inv_knob_vlmP_vlmK_c0 | 11-15 12:39 |
| q_r1010_inv_knob_vlmP_vlmK_c1 (gpuq, GPU 1) | R1010 knob_vlmP_vlmK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c1.out · done/r1010_inv_knob_vlmP_vlmK_c1 | 11-15 12:39 |
| q_r1010_inv_knob_vlmP_vlmK_c2 (gpuq, GPU 2) | R1010 knob_vlmP_vlmK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c2.out · done/r1010_inv_knob_vlmP_vlmK_c2 | 11-15 12:39 |
| q_r1010_score_knob_gtP_gtK (gpuq, GPU 1) | R1010 knob_gtP_gtK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_gtK.out · done/r1010_score_knob_gtP_gtK | 11-15 12:39 |
| q_r1010_score_knob_gtP_vlmK (gpuq, GPU 2) | R1010 knob_gtP_vlmK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_vlmK.out · done/r1010_score_knob_gtP_vlmK | 11-15 12:39 |
- 11-15 12:4x mspost_divmu_* 22 job 보류 (gpus_paused, 백업 queue.jsonl.bak_holddivmu) — embedding diversity (부록) 가 tmp/mspost/v6/divmu 에 파일 ~24.8 만 개 생성, inode 여유 41 만으로 감소. 주 diversity 는 camera-space APD (끝남).
| q_r1010_inv_knob_gtP_meanK_c2 (gpuq, GPU 1) | R1010 knob_gtP_meanK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c2.out · done/r1010_inv_knob_gtP_meanK_c2 | 11-15 12:41 |
| q_r1010_inv_knob_vlmP_vlmK_c0 (gpuq, GPU 2) | R1010 knob_vlmP_vlmK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c0.out · done/r1010_inv_knob_vlmP_vlmK_c0 | 11-15 12:41 |
| q_r1010_inv_knob_vlmP_vlmK_c1 (gpuq, GPU 3) | R1010 knob_vlmP_vlmK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c1.out · done/r1010_inv_knob_vlmP_vlmK_c1 | 11-15 12:41 |
| q_r1010_inv_knob_vlmP_vlmK_c2 (gpuq, GPU 1) | R1010 knob_vlmP_vlmK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c2.out · done/r1010_inv_knob_vlmP_vlmK_c2 | 11-15 12:41 |
| q_r1010_inv_knob_gtP_gtK_c0 (gpuq, GPU 2) | R1010 knob_gtP_gtK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c0.out · done/r1010_inv_knob_gtP_gtK_c0 | 11-15 12:41 |
| q_r1010_inv_knob_gtP_gtK_c1 (gpuq, GPU 3) | R1010 knob_gtP_gtK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c1.out · done/r1010_inv_knob_gtP_gtK_c1 | 11-15 12:41 |
| q_r1010_score_knob_gtP_vlmK (gpuq, GPU 1) | R1010 knob_gtP_vlmK 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_knob_gtP_vlmK.out · done/r1010_score_knob_gtP_vlmK | 11-15 12:41 |
| q_r1010_score_retr_k1 (gpuq, GPU 2) | R1010 retr_k1 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k1.out · done/r1010_score_retr_k1 | 11-15 12:41 |
| q_r1010_inv_knob_gtP_meanK_c2 (gpuq, GPU 1) | R1010 knob_gtP_meanK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c2.out · done/r1010_inv_knob_gtP_meanK_c2 | 11-15 12:43 |
| q_r1010_inv_knob_vlmP_vlmK_c0 (gpuq, GPU 2) | R1010 knob_vlmP_vlmK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c0.out · done/r1010_inv_knob_vlmP_vlmK_c0 | 11-15 12:43 |
| q_r1010_inv_knob_vlmP_vlmK_c1 (gpuq, GPU 3) | R1010 knob_vlmP_vlmK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c1.out · done/r1010_inv_knob_vlmP_vlmK_c1 | 11-15 12:43 |
| q_r1010_inv_knob_vlmP_vlmK_c2 (gpuq, GPU 1) | R1010 knob_vlmP_vlmK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c2.out · done/r1010_inv_knob_vlmP_vlmK_c2 | 11-15 12:43 |
| q_r1010_inv_knob_gtP_gtK_c0 (gpuq, GPU 2) | R1010 knob_gtP_gtK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c0.out · done/r1010_inv_knob_gtP_gtK_c0 | 11-15 12:43 |
| q_r1010_inv_knob_gtP_gtK_c1 (gpuq, GPU 3) | R1010 knob_gtP_gtK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c1.out · done/r1010_inv_knob_gtP_gtK_c1 | 11-15 12:43 |
| q_r1010_score_retr_k5 (gpuq, GPU 1) | R1010 retr_k5 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k5.out · done/r1010_score_retr_k5 | 11-15 12:43 |
| q_r1010_score_retr_k1_sub (gpuq, GPU 2) | R1010 retr_k1_sub 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k1_sub.out · done/r1010_score_retr_k1_sub | 11-15 12:43 |
| q_r1010_inv_knob_gtP_meanK_c2 (gpuq, GPU 1) | R1010 knob_gtP_meanK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_meanK_c2.out · done/r1010_inv_knob_gtP_meanK_c2 | 11-15 12:45 |
| q_r1010_inv_knob_vlmP_vlmK_c0 (gpuq, GPU 2) | R1010 knob_vlmP_vlmK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c0.out · done/r1010_inv_knob_vlmP_vlmK_c0 | 11-15 12:45 |
| q_r1010_inv_knob_vlmP_vlmK_c1 (gpuq, GPU 3) | R1010 knob_vlmP_vlmK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c1.out · done/r1010_inv_knob_vlmP_vlmK_c1 | 11-15 12:45 |
| q_r1010_inv_knob_vlmP_vlmK_c2 (gpuq, GPU 1) | R1010 knob_vlmP_vlmK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_vlmP_vlmK_c2.out · done/r1010_inv_knob_vlmP_vlmK_c2 | 11-15 12:45 |
| q_r1010_inv_knob_gtP_gtK_c0 (gpuq, GPU 2) | R1010 knob_gtP_gtK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c0.out · done/r1010_inv_knob_gtP_gtK_c0 | 11-15 12:45 |
| q_r1010_inv_knob_gtP_gtK_c1 (gpuq, GPU 3) | R1010 knob_gtP_gtK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c1.out · done/r1010_inv_knob_gtP_gtK_c1 | 11-15 12:45 |
| q_r1010_score_retr_k1_sub (gpuq, GPU 1) | R1010 retr_k1_sub 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k1_sub.out · done/r1010_score_retr_k1_sub | 11-15 12:45 |
| q_r1010_score_retr_k5_sub (gpuq, GPU 2) | R1010 retr_k5_sub 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k5_sub.out · done/r1010_score_retr_k5_sub | 11-15 12:45 |
| q_r1010_inv_knob_gtP_gtK_c0 (gpuq, GPU 1) | R1010 knob_gtP_gtK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c0.out · done/r1010_inv_knob_gtP_gtK_c0 | 11-15 12:47 |
| q_r1010_inv_knob_gtP_gtK_c1 (gpuq, GPU 2) | R1010 knob_gtP_gtK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c1.out · done/r1010_inv_knob_gtP_gtK_c1 | 11-15 12:47 |
| q_r1010_inv_knob_gtP_gtK_c2 (gpuq, GPU 3) | R1010 knob_gtP_gtK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c2.out · done/r1010_inv_knob_gtP_gtK_c2 | 11-15 12:47 |
| q_r1010_inv_knob_gtP_vlmK_c0 (gpuq, GPU 1) | R1010 knob_gtP_vlmK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c0.out · done/r1010_inv_knob_gtP_vlmK_c0 | 11-15 12:47 |
| q_r1010_inv_knob_gtP_vlmK_c1 (gpuq, GPU 2) | R1010 knob_gtP_vlmK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c1.out · done/r1010_inv_knob_gtP_vlmK_c1 | 11-15 12:47 |
| q_r1010_inv_knob_gtP_vlmK_c2 (gpuq, GPU 3) | R1010 knob_gtP_vlmK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c2.out · done/r1010_inv_knob_gtP_vlmK_c2 | 11-15 12:47 |
| q_r1010_score_retr_k1_sub (gpuq, GPU 1) | R1010 retr_k1_sub 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k1_sub.out · done/r1010_score_retr_k1_sub | 11-15 12:47 |
| q_r1010_score_retr_k5_sub (gpuq, GPU 2) | R1010 retr_k5_sub 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k5_sub.out · done/r1010_score_retr_k5_sub | 11-15 12:47 |
| q_r1010_inv_knob_gtP_gtK_c2 (gpuq, GPU 1) | R1010 knob_gtP_gtK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c2.out · done/r1010_inv_knob_gtP_gtK_c2 | 11-15 12:49 |
| q_r1010_inv_knob_gtP_vlmK_c0 (gpuq, GPU 2) | R1010 knob_gtP_vlmK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c0.out · done/r1010_inv_knob_gtP_vlmK_c0 | 11-15 12:49 |
| q_r1010_inv_knob_gtP_vlmK_c1 (gpuq, GPU 3) | R1010 knob_gtP_vlmK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c1.out · done/r1010_inv_knob_gtP_vlmK_c1 | 11-15 12:49 |
| q_r1010_inv_knob_gtP_vlmK_c2 (gpuq, GPU 1) | R1010 knob_gtP_vlmK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c2.out · done/r1010_inv_knob_gtP_vlmK_c2 | 11-15 12:49 |
| q_r1010_inv_retr_k1_c0 (gpuq, GPU 2) | R1010 retr_k1 SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c0.out · done/r1010_inv_retr_k1_c0 | 11-15 12:49 |
| q_r1010_inv_retr_k1_c1 (gpuq, GPU 3) | R1010 retr_k1 SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c1.out · done/r1010_inv_retr_k1_c1 | 11-15 12:49 |
| q_r1010_score_retr_k1_sub (gpuq, GPU 1) | R1010 retr_k1_sub 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k1_sub.out · done/r1010_score_retr_k1_sub | 11-15 12:49 |
| q_r1010_score_retr_k5_sub (gpuq, GPU 2) | R1010 retr_k5_sub 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k5_sub.out · done/r1010_score_retr_k5_sub | 11-15 12:49 |
| q_r1010_inv_knob_gtP_gtK_c2 (gpuq, GPU 1) | R1010 knob_gtP_gtK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c2.out · done/r1010_inv_knob_gtP_gtK_c2 | 11-15 12:51 |
| q_r1010_inv_knob_gtP_vlmK_c0 (gpuq, GPU 2) | R1010 knob_gtP_vlmK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c0.out · done/r1010_inv_knob_gtP_vlmK_c0 | 11-15 12:51 |
| q_r1010_inv_knob_gtP_vlmK_c1 (gpuq, GPU 3) | R1010 knob_gtP_vlmK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c1.out · done/r1010_inv_knob_gtP_vlmK_c1 | 11-15 12:51 |
| q_r1010_inv_knob_gtP_vlmK_c2 (gpuq, GPU 1) | R1010 knob_gtP_vlmK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c2.out · done/r1010_inv_knob_gtP_vlmK_c2 | 11-15 12:51 |
| q_r1010_inv_retr_k1_c0 (gpuq, GPU 2) | R1010 retr_k1 SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c0.out · done/r1010_inv_retr_k1_c0 | 11-15 12:51 |
| q_r1010_inv_retr_k1_c1 (gpuq, GPU 3) | R1010 retr_k1 SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c1.out · done/r1010_inv_retr_k1_c1 | 11-15 12:51 |
| q_r1010_score_retr_k5_sub (gpuq, GPU 1) | R1010 retr_k5_sub 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_retr_k5_sub.out · done/r1010_score_retr_k5_sub | 11-15 12:51 |
| q_r1010_score_traj_vlm (gpuq, GPU 2) | R1010 traj_vlm 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_traj_vlm.out · done/r1010_score_traj_vlm | 11-15 12:51 |
| q_r1010_inv_knob_gtP_gtK_c2 (gpuq, GPU 1) | R1010 knob_gtP_gtK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_gtK_c2.out · done/r1010_inv_knob_gtP_gtK_c2 | 11-15 12:53 |
| q_r1010_inv_knob_gtP_vlmK_c0 (gpuq, GPU 2) | R1010 knob_gtP_vlmK SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c0.out · done/r1010_inv_knob_gtP_vlmK_c0 | 11-15 12:53 |
| q_r1010_inv_knob_gtP_vlmK_c1 (gpuq, GPU 3) | R1010 knob_gtP_vlmK SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c1.out · done/r1010_inv_knob_gtP_vlmK_c1 | 11-15 12:53 |
| q_r1010_inv_knob_gtP_vlmK_c2 (gpuq, GPU 1) | R1010 knob_gtP_vlmK SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_knob_gtP_vlmK_c2.out · done/r1010_inv_knob_gtP_vlmK_c2 | 11-15 12:53 |
| q_r1010_inv_retr_k1_c0 (gpuq, GPU 2) | R1010 retr_k1 SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c0.out · done/r1010_inv_retr_k1_c0 | 11-15 12:53 |
| q_r1010_inv_retr_k1_c1 (gpuq, GPU 3) | R1010 retr_k1 SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c1.out · done/r1010_inv_retr_k1_c1 | 11-15 12:53 |
| q_r1010_score_traj_vlm (gpuq, GPU 1) | R1010 traj_vlm 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_traj_vlm.out · done/r1010_score_traj_vlm | 11-15 12:53 |
| q_r1010_inv_retr_k1_c0 (gpuq, GPU 1) | R1010 retr_k1 SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c0.out · done/r1010_inv_retr_k1_c0 | 11-15 12:55 |
| q_r1010_inv_retr_k1_c1 (gpuq, GPU 2) | R1010 retr_k1 SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c1.out · done/r1010_inv_retr_k1_c1 | 11-15 12:55 |
| q_r1010_inv_retr_k1_c2 (gpuq, GPU 3) | R1010 retr_k1 SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c2.out · done/r1010_inv_retr_k1_c2 | 11-15 12:55 |
| q_r1010_inv_retr_k5_c0 (gpuq, GPU 1) | R1010 retr_k5 SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c0.out · done/r1010_inv_retr_k5_c0 | 11-15 12:55 |
| q_r1010_inv_retr_k5_c1 (gpuq, GPU 2) | R1010 retr_k5 SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c1.out · done/r1010_inv_retr_k5_c1 | 11-15 12:55 |
| q_r1010_inv_retr_k5_c2 (gpuq, GPU 3) | R1010 retr_k5 SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c2.out · done/r1010_inv_retr_k5_c2 | 11-15 12:55 |
| q_r1010_score_traj_vlm (gpuq, GPU 1) | R1010 traj_vlm 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_traj_vlm.out · done/r1010_score_traj_vlm | 11-15 12:55 |
| q_r1010_inv_retr_k1_c2 (gpuq, GPU 1) | R1010 retr_k1 SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c2.out · done/r1010_inv_retr_k1_c2 | 11-15 12:57 |
| q_r1010_inv_retr_k5_c0 (gpuq, GPU 2) | R1010 retr_k5 SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c0.out · done/r1010_inv_retr_k5_c0 | 11-15 12:57 |
| q_r1010_inv_retr_k5_c1 (gpuq, GPU 3) | R1010 retr_k5 SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c1.out · done/r1010_inv_retr_k5_c1 | 11-15 12:57 |
| q_r1010_inv_retr_k5_c2 (gpuq, GPU 1) | R1010 retr_k5 SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c2.out · done/r1010_inv_retr_k5_c2 | 11-15 12:57 |
| q_r1010_inv_retr_k1_sub_c0 (gpuq, GPU 2) | R1010 retr_k1_sub SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_retr_k1_sub_c0.out · done/r1010_inv_retr_k1_sub_c0 | 11-15 12:57 |
| q_r1010_inv_retr_k5_sub_c0 (gpuq, GPU 3) | R1010 retr_k5_sub SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_retr_k5_sub_c0.out · done/r1010_inv_retr_k5_sub_c0 | 11-15 12:57 |
| q_r1010_score_traj_vlm (gpuq, GPU 1) | R1010 traj_vlm 채점 (r878·box_sif·tag CLaTr) | tmp/gpuq/logs_r1010_score_traj_vlm.out · done/r1010_score_traj_vlm | 11-15 12:57 |
| q_r1010_inv_retr_k1_c2 (gpuq, GPU 1) | R1010 retr_k1 SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c2.out · done/r1010_inv_retr_k1_c2 | 11-15 12:59 |
| q_r1010_inv_retr_k5_c0 (gpuq, GPU 2) | R1010 retr_k5 SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c0.out · done/r1010_inv_retr_k5_c0 | 11-15 12:59 |
| q_r1010_inv_retr_k5_c1 (gpuq, GPU 3) | R1010 retr_k5 SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c1.out · done/r1010_inv_retr_k5_c1 | 11-15 12:59 |
| q_r1010_inv_retr_k5_c2 (gpuq, GPU 1) | R1010 retr_k5 SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c2.out · done/r1010_inv_retr_k5_c2 | 11-15 12:59 |
| q_r1010_inv_retr_k1_sub_c0 (gpuq, GPU 2) | R1010 retr_k1_sub SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_retr_k1_sub_c0.out · done/r1010_inv_retr_k1_sub_c0 | 11-15 12:59 |
| q_r1010_inv_retr_k5_sub_c0 (gpuq, GPU 3) | R1010 retr_k5_sub SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_retr_k5_sub_c0.out · done/r1010_inv_retr_k5_sub_c0 | 11-15 12:59 |
| q_r1010_inv_retr_k1_c2 (gpuq, GPU 1) | R1010 retr_k1 SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_retr_k1_c2.out · done/r1010_inv_retr_k1_c2 | 11-15 13:02 |
| q_r1010_inv_retr_k5_c0 (gpuq, GPU 2) | R1010 retr_k5 SiF visible 조각 0/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c0.out · done/r1010_inv_retr_k5_c0 | 11-15 13:02 |
| q_r1010_inv_retr_k5_c1 (gpuq, GPU 3) | R1010 retr_k5 SiF visible 조각 1/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c1.out · done/r1010_inv_retr_k5_c1 | 11-15 13:02 |
| q_r1010_inv_retr_k5_c2 (gpuq, GPU 1) | R1010 retr_k5 SiF visible 조각 2/3 | tmp/gpuq/logs_r1010_inv_retr_k5_c2.out · done/r1010_inv_retr_k5_c2 | 11-15 13:02 |
| q_r1010_inv_retr_k1_sub_c0 (gpuq, GPU 2) | R1010 retr_k1_sub SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_retr_k1_sub_c0.out · done/r1010_inv_retr_k1_sub_c0 | 11-15 13:02 |
| q_r1010_inv_retr_k5_sub_c0 (gpuq, GPU 3) | R1010 retr_k5_sub SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_retr_k5_sub_c0.out · done/r1010_inv_retr_k5_sub_c0 | 11-15 13:02 |
| q_r1010_inv_retr_k1_sub_c0 (gpuq, GPU 1) | R1010 retr_k1_sub SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_retr_k1_sub_c0.out · done/r1010_inv_retr_k1_sub_c0 | 11-15 13:04 |
| q_r1010_inv_retr_k5_sub_c0 (gpuq, GPU 2) | R1010 retr_k5_sub SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_retr_k5_sub_c0.out · done/r1010_inv_retr_k5_sub_c0 | 11-15 13:04 |
| q_r1010_inv_traj_vlm_c0 (gpuq, GPU 3) | R1010 traj_vlm SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_traj_vlm_c0.out · done/r1010_inv_traj_vlm_c0 | 11-15 13:04 |
| q_r1010_render (gpuq, GPU 1) | R1010 judge 용 depth warp (sub200, SOURCE|GT|4 arm) | tmp/gpuq/logs_r1010_render.out · done/r1010_render | 11-15 13:04 |
| q_ms5rc_srccam_sref_inv0 (gpuq, GPU 2) | ms5 rc srccam sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_srccam_sref_inv0.out · done/ms5rc_srccam_sref_inv0 | 11-15 13:04 |
| q_ms5cs_gdv54_s42_infer_score (gpuq, GPU 3) | ms5 cs gdv54 s42 추론+채점 | tmp/gpuq/logs_ms5cs_gdv54_s42_infer_score.out · done/ms5cs_gdv54_s42_infer_score | 11-15 13:04 |
| q_ms5cs_gdv54_s0_score (gpuq, GPU 3) | ms5 cs gdv54 s0 (기존) 채점 | tmp/gpuq/logs_ms5cs_gdv54_s0_score.out · done/ms5cs_gdv54_s0_score | 11-15 13:04 |
| q_ms5cs_gdv54_s1_infer_score (gpuq, GPU 2) | ms5 cs gdv54 s1 추론+채점 | tmp/gpuq/logs_ms5cs_gdv54_s1_infer_score.out · done/ms5cs_gdv54_s1_infer_score | 11-15 13:04 |
| q_r1010_inv_traj_vlm_c0 (gpuq, GPU 1) | R1010 traj_vlm SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_traj_vlm_c0.out · done/r1010_inv_traj_vlm_c0 | 11-15 13:06 |
| q_r1010_render (gpuq, GPU 1) | R1010 judge 용 depth warp (sub200, SOURCE|GT|4 arm) | tmp/gpuq/logs_r1010_render.out · done/r1010_render | 11-15 13:06 |
| q_ms5cs_pm3_s42_infer_score (gpuq, GPU 3) | ms5 cs pm3 s42 추론+채점 | tmp/gpuq/logs_ms5cs_pm3_s42_infer_score.out · done/ms5cs_pm3_s42_infer_score | 11-15 13:06 |
| q_ms5cs_pm3_s0_infer_score (gpuq, GPU 3) | ms5 cs pm3 s0 추론+채점 | tmp/gpuq/logs_ms5cs_pm3_s0_infer_score.out · done/ms5cs_pm3_s0_infer_score | 11-15 13:06 |
| q_ms5cs_pm3_s1_infer_score (gpuq, GPU 1) | ms5 cs pm3 s1 추론+채점 | tmp/gpuq/logs_ms5cs_pm3_s1_infer_score.out · done/ms5cs_pm3_s1_infer_score | 11-15 13:06 |
| q_ms5cs_gt_sref_score (gpuq, GPU 3) | ms5 cs gt sref (기존) 채점 | tmp/gpuq/logs_ms5cs_gt_sref_score.out · done/ms5cs_gt_sref_score | 11-15 13:06 |
| q_ms5cs_srccam_sref_score (gpuq, GPU 2) | ms5 cs srccam sref (기존) 채점 | tmp/gpuq/logs_ms5cs_srccam_sref_score.out · done/ms5cs_srccam_sref_score | 11-15 13:06 |
| q_r1010_inv_traj_vlm_c0 (gpuq, GPU 1) | R1010 traj_vlm SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_traj_vlm_c0.out · done/r1010_inv_traj_vlm_c0 | 11-15 13:08 |
| q_r1010_render (gpuq, GPU 1) | R1010 judge 용 depth warp (sub200, SOURCE|GT|4 arm) | tmp/gpuq/logs_r1010_render.out · done/r1010_render | 11-15 13:08 |
| q_r1010_inv_traj_vlm_c0 (gpuq, GPU 1) | R1010 traj_vlm SiF visible 조각 0/1 | tmp/gpuq/logs_r1010_inv_traj_vlm_c0.out · done/r1010_inv_traj_vlm_c0 | 11-15 13:10 |
| q_r1010_render (gpuq, GPU 1) | R1010 judge 용 depth warp (sub200, SOURCE|GT|4 arm) | tmp/gpuq/logs_r1010_render.out · done/r1010_render | 11-15 13:10 |
| q_r1010_vlm3 (gpuq, GPU 1) | R1010 VLM 서버: judge (user study + sub200) | tmp/gpuq/logs_r1010_vlm3.out · done/r1010_vlm3 | 11-15 13:14 |
| q_ms5cs_vlmfit_s42_infer_score (gpuq, GPU 3) | ms5 cs vlmfit s42 추론+채점 | tmp/gpuq/logs_ms5cs_vlmfit_s42_infer_score.out · done/ms5cs_vlmfit_s42_infer_score | 11-15 13:14 |
| q_ms5cs_vlmfit_s0_infer_score (gpuq, GPU 3) | ms5 cs vlmfit s0 추론+채점 | tmp/gpuq/logs_ms5cs_vlmfit_s0_infer_score.out · done/ms5cs_vlmfit_s0_infer_score | 11-15 13:14 |
| q_r1010_vlm3 (gpuq, GPU 1) | R1010 VLM 서버: judge (user study + sub200) | tmp/gpuq/logs_r1010_vlm3.out · done/r1010_vlm3 | 11-15 13:16 |
| q_ms5cs_vlmfit_s1_infer_score (gpuq, GPU 3) | ms5 cs vlmfit s1 추론+채점 | tmp/gpuq/logs_ms5cs_vlmfit_s1_infer_score.out · done/ms5cs_vlmfit_s1_infer_score | 11-15 13:16 |
| q_ms5rc_et_rel_s0_inv0 (gpuq, GPU 3) | ms5 rc et_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_et_rel_s0_inv0.out · done/ms5rc_et_rel_s0_inv0 | 11-15 13:16 |
| q_ms5rc_et_rel_s1_inv0 (gpuq, GPU 2) | ms5 rc et_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_et_rel_s1_inv0.out · done/ms5rc_et_rel_s1_inv0 | 11-15 13:16 |
| q_mspost_cs_s42_steer0 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer0.out · done/mspost_cs_s42_steer0 | 11-15 13:16 |
| q_mspost_cs_s42_steer1 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer1.out · done/mspost_cs_s42_steer1 | 11-15 13:16 |
| q_mspost_cs_s42_steer2 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer2.out · done/mspost_cs_s42_steer2 | 11-15 13:16 |
| q_mspost_cs_s42_steer3 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer3.out · done/mspost_cs_s42_steer3 | 11-15 13:16 |
| q_r1010_vlm3 (gpuq, GPU 1) | R1010 VLM 서버: judge (user study + sub200) | tmp/gpuq/logs_r1010_vlm3.out · done/r1010_vlm3 | 11-15 13:18 |
| q_mspost_cs_s42_steer0 (gpuq, GPU 1) | mspost cs s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer0.out · done/mspost_cs_s42_steer0 | 11-15 13:18 |
| q_mspost_cs_s42_steer1 (gpuq, GPU 1) | mspost cs s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer1.out · done/mspost_cs_s42_steer1 | 11-15 13:18 |
| q_mspost_cs_s42_steer2 (gpuq, GPU 1) | mspost cs s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer2.out · done/mspost_cs_s42_steer2 | 11-15 13:18 |
| q_mspost_cs_s42_steer3 (gpuq, GPU 1) | mspost cs s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer3.out · done/mspost_cs_s42_steer3 | 11-15 13:18 |
| q_r1010_vlm3 (gpuq, GPU 1) | R1010 VLM 서버: judge (user study + sub200) | tmp/gpuq/logs_r1010_vlm3.out · done/r1010_vlm3 | 11-15 13:20 |
| q_mspost_cs_s42_steer0 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer0.out · done/mspost_cs_s42_steer0 | 11-15 13:20 |
| q_mspost_cs_s42_steer1 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer1.out · done/mspost_cs_s42_steer1 | 11-15 13:20 |
| q_mspost_cs_s42_steer2 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer2.out · done/mspost_cs_s42_steer2 | 11-15 13:20 |
| q_mspost_cs_s42_steer3 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer3.out · done/mspost_cs_s42_steer3 | 11-15 13:20 |
| q_mspost_cs_s0_steer0 (gpuq, GPU 3) | mspost cs s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer0.out · done/mspost_cs_s0_steer0 | 11-15 13:20 |
| q_mspost_cs_s0_steer1 (gpuq, GPU 3) | mspost cs s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer1.out · done/mspost_cs_s0_steer1 | 11-15 13:20 |
| q_mspost_cs_s0_steer2 (gpuq, GPU 3) | mspost cs s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer2.out · done/mspost_cs_s0_steer2 | 11-15 13:20 |
| q_ms5rc_et_ss300_s0_inv0 (gpuq, GPU 1) | ms5 rc et_ss300 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_et_ss300_s0_inv0.out · done/ms5rc_et_ss300_s0_inv0 | 11-15 13:22 |
| q_ms5rc_ours_s0_inv0 (gpuq, GPU 1) | ms5 rc ours s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_ours_s0_inv0.out · done/ms5rc_ours_s0_inv0 | 11-15 13:22 |
| q_ms5rc_et_ss300_s1_inv0 (gpuq, GPU 1) | ms5 rc et_ss300 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_et_ss300_s1_inv0.out · done/ms5rc_et_ss300_s1_inv0 | 11-15 13:22 |
| q_ms5rc_gd_rel_s42_inv0 (gpuq, GPU 3) | ms5 rc gd_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_gd_rel_s42_inv0.out · done/ms5rc_gd_rel_s42_inv0 | 11-15 13:22 |
| q_mspost_cs_s42_steer0 (gpuq, GPU 1) | mspost cs s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer0.out · done/mspost_cs_s42_steer0 | 11-15 13:22 |
| q_mspost_cs_s42_steer1 (gpuq, GPU 1) | mspost cs s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer1.out · done/mspost_cs_s42_steer1 | 11-15 13:22 |
| q_mspost_cs_s42_steer2 (gpuq, GPU 1) | mspost cs s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer2.out · done/mspost_cs_s42_steer2 | 11-15 13:22 |
| q_mspost_cs_s42_steer3 (gpuq, GPU 1) | mspost cs s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer3.out · done/mspost_cs_s42_steer3 | 11-15 13:22 |
| q_mspost_cs_s42_steerfin (gpuq, GPU 2) | mspost cs s42 steer fullfin | tmp/gpuq/logs_mspost_cs_s42_steerfin.out · done/mspost_cs_s42_steerfin | 11-15 13:24 |
| q_mspost_cs_s0_steer0 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer0.out · done/mspost_cs_s0_steer0 | 11-15 13:24 |
| q_mspost_cs_s0_steer1 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer1.out · done/mspost_cs_s0_steer1 | 11-15 13:24 |
| q_mspost_cs_s0_steer2 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer2.out · done/mspost_cs_s0_steer2 | 11-15 13:24 |
| q_mspost_cs_s0_steer3 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer3.out · done/mspost_cs_s0_steer3 | 11-15 13:24 |
| q_mspost_cs_s1_steer0 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer0.out · done/mspost_cs_s1_steer0 | 11-15 13:24 |
| q_mspost_cs_s1_steer1 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer1.out · done/mspost_cs_s1_steer1 | 11-15 13:24 |
| q_mspost_cs_s1_steer2 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer2.out · done/mspost_cs_s1_steer2 | 11-15 13:24 |
- 11-15 13:0x 남은 symlink: tmp/camsteer/full/*__pre (v6, 18,081×7) · tmp/camsteer/ms5/v6 (31.7 만) · tmp/ms5/tru/* (28.8 만) — v6 multi-seed 표 끝난 뒤 evsrc.convert_symlink_view 로 변환 (사용자 삭제 승인 11-15).
| q_mspost_cs_s42_steerfin (gpuq, GPU 2) | mspost cs s42 steer fullfin | tmp/gpuq/logs_mspost_cs_s42_steerfin.out · done/mspost_cs_s42_steerfin | 11-15 13:26 |
| q_mspost_cs_s0_steer0 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer0.out · done/mspost_cs_s0_steer0 | 11-15 13:26 |
| q_mspost_cs_s0_steer1 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer1.out · done/mspost_cs_s0_steer1 | 11-15 13:26 |
| q_mspost_cs_s0_steer2 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer2.out · done/mspost_cs_s0_steer2 | 11-15 13:26 |
| q_mspost_cs_s0_steer3 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer3.out · done/mspost_cs_s0_steer3 | 11-15 13:26 |
| q_mspost_cs_s1_steer0 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer0.out · done/mspost_cs_s1_steer0 | 11-15 13:26 |
| q_mspost_cs_s1_steer1 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer1.out · done/mspost_cs_s1_steer1 | 11-15 13:26 |
| q_mspost_cs_s1_steer2 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer2.out · done/mspost_cs_s1_steer2 | 11-15 13:26 |
| q_mspost_cs_s42_steerfin (gpuq, GPU 2) | mspost cs s42 steer fullfin | tmp/gpuq/logs_mspost_cs_s42_steerfin.out · done/mspost_cs_s42_steerfin | 11-15 13:28 |
| q_mspost_cs_s0_steer0 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer0.out · done/mspost_cs_s0_steer0 | 11-15 13:28 |
| q_mspost_cs_s0_steer1 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer1.out · done/mspost_cs_s0_steer1 | 11-15 13:28 |
| q_mspost_cs_s0_steer2 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer2.out · done/mspost_cs_s0_steer2 | 11-15 13:28 |
| q_mspost_cs_s0_steer3 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer3.out · done/mspost_cs_s0_steer3 | 11-15 13:28 |
| q_mspost_cs_s1_steer0 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer0.out · done/mspost_cs_s1_steer0 | 11-15 13:28 |
| q_mspost_cs_s1_steer1 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer1.out · done/mspost_cs_s1_steer1 | 11-15 13:28 |
| q_mspost_cs_s1_steer2 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer2.out · done/mspost_cs_s1_steer2 | 11-15 13:28 |
| q_mspost_cs_s42_steerfin (gpuq, GPU 2) | mspost cs s42 steer fullfin | tmp/gpuq/logs_mspost_cs_s42_steerfin.out · done/mspost_cs_s42_steerfin | 11-15 13:30 |
| q_mspost_cs_s0_steer3 (gpuq, GPU 2) | mspost cs s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer3.out · done/mspost_cs_s0_steer3 | 11-15 13:30 |
| q_mspost_cs_s1_steer0 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer0.out · done/mspost_cs_s1_steer0 | 11-15 13:30 |
| q_mspost_cs_s1_steer1 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer1.out · done/mspost_cs_s1_steer1 | 11-15 13:30 |
| q_mspost_cs_s1_steer2 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer2.out · done/mspost_cs_s1_steer2 | 11-15 13:30 |
| q_mspost_cs_s1_steer3 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer3.out · done/mspost_cs_s1_steer3 | 11-15 13:30 |
| q_mspost_cs_s0_steerfin (gpuq, GPU 2) | mspost cs s0 steer fullfin | tmp/gpuq/logs_mspost_cs_s0_steerfin.out · done/mspost_cs_s0_steerfin | 11-15 13:32 |
| q_mspost_cs_s1_steer3 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer3.out · done/mspost_cs_s1_steer3 | 11-15 13:32 |
| q_mspost_cs_s0_steerfin (gpuq, GPU 2) | mspost cs s0 steer fullfin | tmp/gpuq/logs_mspost_cs_s0_steerfin.out · done/mspost_cs_s0_steerfin | 11-15 13:34 |
| q_mspost_cs_s1_steer3 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer3.out · done/mspost_cs_s1_steer3 | 11-15 13:34 |
| q_mspost_cs_s0_steerfin (gpuq, GPU 2) | mspost cs s0 steer fullfin | tmp/gpuq/logs_mspost_cs_s0_steerfin.out · done/mspost_cs_s0_steerfin | 11-15 13:36 |
| q_mspost_cs_s1_steer3 (gpuq, GPU 2) | mspost cs s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer3.out · done/mspost_cs_s1_steer3 | 11-15 13:36 |
| q_ms5rc_gdv54_s42_inv0 (gpuq, GPU 2) | ms5 rc gdv54 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_gdv54_s42_inv0.out · done/ms5rc_gdv54_s42_inv0 | 11-15 13:38 |
| q_mspost_cs_s0_steerfin (gpuq, GPU 2) | mspost cs s0 steer fullfin | tmp/gpuq/logs_mspost_cs_s0_steerfin.out · done/mspost_cs_s0_steerfin | 11-15 13:38 |
| q_mspost_cs_s1_steerfin (gpuq, GPU 2) | mspost cs s1 steer fullfin | tmp/gpuq/logs_mspost_cs_s1_steerfin.out · done/mspost_cs_s1_steerfin | 11-15 13:38 |
| q_ms5cs_ours_s42_inv0 (gpuq, GPU 2) | ms5 cs ours s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_ours_s42_inv0.out · done/ms5cs_ours_s42_inv0 | 11-15 13:40 |
| q_mspost_cs_s1_steerfin (gpuq, GPU 3) | mspost cs s1 steer fullfin | tmp/gpuq/logs_mspost_cs_s1_steerfin.out · done/mspost_cs_s1_steerfin | 11-15 13:40 |
| q_ms5cs_et_rel_s42_inv0 (gpuq, GPU 3) | ms5 cs et_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_et_rel_s42_inv0.out · done/ms5cs_et_rel_s42_inv0 | 11-15 13:42 |
| q_ms5cs_et_ss300_s42_inv0 (gpuq, GPU 2) | ms5 cs et_ss300 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_et_ss300_s42_inv0.out · done/ms5cs_et_ss300_s42_inv0 | 11-15 13:42 |
| q_mspost_cs_s1_steerfin (gpuq, GPU 3) | mspost cs s1 steer fullfin | tmp/gpuq/logs_mspost_cs_s1_steerfin.out · done/mspost_cs_s1_steerfin | 11-15 13:42 |
| q_ms5cs_gd_rel_s0_inv0 (gpuq, GPU 3) | ms5 cs gd_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_gd_rel_s0_inv0.out · done/ms5cs_gd_rel_s0_inv0 | 11-15 13:45 |
| q_mspost_cs_s1_steerfin (gpuq, GPU 2) | mspost cs s1 steer fullfin | tmp/gpuq/logs_mspost_cs_s1_steerfin.out · done/mspost_cs_s1_steerfin | 11-15 13:45 |
| q_ms5cs_gdv54_s0_inv0 (gpuq, GPU 3) | ms5 cs gdv54 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_gdv54_s0_inv0.out · done/ms5cs_gdv54_s0_inv0 | 11-15 13:47 |
| q_ms5cs_gt_sref_inv0 (gpuq, GPU 3) | ms5 cs gt sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_gt_sref_inv0.out · done/ms5cs_gt_sref_inv0 | 11-15 13:47 |
| q_ms5rc_gd_rel_s1_inv0 (gpuq, GPU 3) | ms5 rc gd_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_gd_rel_s1_inv0.out · done/ms5rc_gd_rel_s1_inv0 | 11-15 13:49 |
| q_ms5rc_ours_s1_inv0 (gpuq, GPU 1) | ms5 rc ours s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rc_ours_s1_inv0.out · done/ms5rc_ours_s1_inv0 | 11-15 13:49 |
| q_ms5cs_gd_rel_s42_inv0 (gpuq, GPU 2) | ms5 cs gd_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_gd_rel_s42_inv0.out · done/ms5cs_gd_rel_s42_inv0 | 11-15 13:49 |
| q_ms5cs_ours_s1_inv0 (gpuq, GPU 3) | ms5 cs ours s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_ours_s1_inv0.out · done/ms5cs_ours_s1_inv0 | 11-15 13:49 |
| q_mspost_cs_s42_post (gpuq, GPU 1) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-15 13:49 |
| q_mspost_cs_s42_post (gpuq, GPU 1) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-15 13:57 |
| q_mspost_rc_s0_j3 (gpuq, GPU 1) | mspost rc s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rc_s0_j3.out · done/mspost_rc_s0_j3 | 11-15 13:59 |
| q_mspost_cs_s42_post (gpuq, GPU 2) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-15 13:59 |
| q_mspost_rc_s1_j3 (gpuq, GPU 1) | mspost rc s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rc_s1_j3.out · done/mspost_rc_s1_j3 | 11-15 14:01 |
| q_mspost_cs_s42_post (gpuq, GPU 2) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-15 14:01 |
| q_mspost_cs_s0_j3 (gpuq, GPU 1) | mspost cs s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s0_j3.out · done/mspost_cs_s0_j3 | 11-15 14:03 |
| q_mspost_cs_s0_j3 (gpuq, GPU 1) | mspost cs s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s0_j3.out · done/mspost_cs_s0_j3 | 11-15 14:05 |
| q_ms5cs_gd_rel_s1_inv0 (gpuq, GPU 1) | ms5 cs gd_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_gd_rel_s1_inv0.out · done/ms5cs_gd_rel_s1_inv0 | 11-15 14:07 |
| q_ms5cs_pm3_s42_inv0 (gpuq, GPU 2) | ms5 cs pm3 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_pm3_s42_inv0.out · done/ms5cs_pm3_s42_inv0 | 11-15 14:09 |
| q_mspost_cs_s0_j3 (gpuq, GPU 3) | mspost cs s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s0_j3.out · done/mspost_cs_s0_j3 | 11-15 14:13 |
| q_mspost_cs_s0_j3 (gpuq, GPU 3) | mspost cs s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s0_j3.out · done/mspost_cs_s0_j3 | 11-15 14:15 |
| q_mspost_cs_s0_post (gpuq, GPU 3) | mspost cs s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s0_post.out · done/mspost_cs_s0_post | 11-15 14:17 |
| q_ms5cs_pm3_s0_inv0 (gpuq, GPU 3) | ms5 cs pm3 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_pm3_s0_inv0.out · done/ms5cs_pm3_s0_inv0 | 11-15 14:17 |
| q_mspost_cs_s0_post (gpuq, GPU 1) | mspost cs s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s0_post.out · done/mspost_cs_s0_post | 11-15 14:19 |
| q_ms5rc_final (gpuq, GPU 1) | ms5 rc diversity·표·symlink 정리 | tmp/gpuq/logs_ms5rc_final.out · done/ms5rc_final | 11-15 14:19 |
| q_mspost_cs_s0_post (gpuq, GPU 1) | mspost cs s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s0_post.out · done/mspost_cs_s0_post | 11-15 14:21 |
| q_mspost_cs_s0_post (gpuq, GPU 1) | mspost cs s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s0_post.out · done/mspost_cs_s0_post | 11-15 14:23 |
| q_mspost_cs_s1_j3 (gpuq, GPU 3) | mspost cs s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s1_j3.out · done/mspost_cs_s1_j3 | 11-15 14:23 |
| q_mspost_cs_s1_j3 (gpuq, GPU 1) | mspost cs s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s1_j3.out · done/mspost_cs_s1_j3 | 11-15 14:25 |
| q_ms5cs_pm3_s1_inv0 (gpuq, GPU 2) | ms5 cs pm3 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_pm3_s1_inv0.out · done/ms5cs_pm3_s1_inv0 | 11-15 14:25 |
| q_ms5cs_srccam_sref_inv0 (gpuq, GPU 3) | ms5 cs srccam sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_srccam_sref_inv0.out · done/ms5cs_srccam_sref_inv0 | 11-15 14:25 |
| q_mspost_cs_s1_j3 (gpuq, GPU 1) | mspost cs s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s1_j3.out · done/mspost_cs_s1_j3 | 11-15 14:27 |
| q_ms5cs_gdv54_s42_inv0 (gpuq, GPU 1) | ms5 cs gdv54 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_gdv54_s42_inv0.out · done/ms5cs_gdv54_s42_inv0 | 11-15 14:27 |
| q_mspost_v6_s0_post (gpuq, GPU 1) | mspost v6 s0: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s0_post.out · done/mspost_v6_s0_post | 11-15 14:42 |
| q_mspost_v6_s1_post (gpuq, GPU 1) | mspost v6 s1: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s1_post.out · done/mspost_v6_s1_post | 11-15 14:44 |
| q_mspost_v6_s42_post (gpuq, GPU 2) | mspost v6 s42: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s42_post.out · done/mspost_v6_s42_post | 11-15 14:46 |
| q_mspost_cs_s1_j3 (gpuq, GPU 2) | mspost cs s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s1_j3.out · done/mspost_cs_s1_j3 | 11-15 14:46 |
| q_ms5cs_gdv54_s1_inv0 (gpuq, GPU 1) | ms5 cs gdv54 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_gdv54_s1_inv0.out · done/ms5cs_gdv54_s1_inv0 | 11-15 14:46 |
| q_ms5cs_vlmfit_s0_inv0 (gpuq, GPU 3) | ms5 cs vlmfit s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_vlmfit_s0_inv0.out · done/ms5cs_vlmfit_s0_inv0 | 11-15 14:46 |
| q_mspost_v6_table (gpuq, GPU 2) | mspost v6 표 (mean ± std) | tmp/gpuq/logs_mspost_v6_table.out · done/mspost_v6_table | 11-15 14:48 |
| q_mspost_cs_s1_post (gpuq, GPU 2) | mspost cs s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s1_post.out · done/mspost_cs_s1_post | 11-15 14:48 |
| q_ms5cs_vlmfit_s1_inv0 (gpuq, GPU 2) | ms5 cs vlmfit s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5cs_vlmfit_s1_inv0.out · done/ms5cs_vlmfit_s1_inv0 | 11-15 14:48 |
| q_mspost_v6_table (gpuq, GPU 2) | mspost v6 표 (mean ± std) | tmp/gpuq/logs_mspost_v6_table.out · done/mspost_v6_table | 11-15 14:50 |
| q_mspost_v6_table (gpuq, GPU 2) | mspost v6 표 (mean ± std) | tmp/gpuq/logs_mspost_v6_table.out · done/mspost_v6_table | 11-15 14:52 |
| q_mspost_v6_table (gpuq, GPU 1) | mspost v6 표 (mean ± std) | tmp/gpuq/logs_mspost_v6_table.out · done/mspost_v6_table | 11-15 14:54 |
| q_mspost_cs_s1_post (gpuq, GPU 2) | mspost cs s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s1_post.out · done/mspost_cs_s1_post | 11-15 15:00 |
| q_mspost_cs_s1_post (gpuq, GPU 1) | mspost cs s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s1_post.out · done/mspost_cs_s1_post | 11-15 15:02 |
| q_mspost_v6_s0_post (gpuq, GPU 1) | mspost v6 s0: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s0_post.out · done/mspost_v6_s0_post | 11-15 15:04 |
| q_mspost_v6_s1_post (gpuq, GPU 2) | mspost v6 s1: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s1_post.out · done/mspost_v6_s1_post | 11-15 15:04 |
| q_mspost_v6_s42_post (gpuq, GPU 3) | mspost v6 s42: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s42_post.out · done/mspost_v6_s42_post | 11-15 15:04 |
| q_mspost_cs_s1_post (gpuq, GPU 1) | mspost cs s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s1_post.out · done/mspost_cs_s1_post | 11-15 15:06 |
| q_mspost_cs_table (gpuq, GPU 1) | mspost cs 표 (mean ± std) | tmp/gpuq/logs_mspost_cs_table.out · done/mspost_cs_table | 11-15 15:08 |
| q_mspost_cs_table (gpuq, GPU 1) | mspost cs 표 (mean ± std) | tmp/gpuq/logs_mspost_cs_table.out · done/mspost_cs_table | 11-15 15:10 |
| q_mspost_cs_table (gpuq, GPU 1) | mspost cs 표 (mean ± std) | tmp/gpuq/logs_mspost_cs_table.out · done/mspost_cs_table | 11-15 15:12 |
| q_mspost_cs_table (gpuq, GPU 2) | mspost cs 표 (mean ± std) | tmp/gpuq/logs_mspost_cs_table.out · done/mspost_cs_table | 11-15 15:14 |
| q_mspost_v6_s0_post (gpuq, GPU 1) | mspost v6 s0: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s0_post.out · done/mspost_v6_s0_post | 11-15 15:43 |
| q_mspost_v6_s1_post (gpuq, GPU 2) | mspost v6 s1: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s1_post.out · done/mspost_v6_s1_post | 11-15 15:43 |
| q_mspost_v6_s42_post (gpuq, GPU 3) | mspost v6 s42: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s42_post.out · done/mspost_v6_s42_post | 11-15 15:43 |
| q_ms5tru_et_ss300_s0_inv0 (gpuq, GPU 1) | ms5 tru et_ss300 s0 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_et_ss300_s0_inv0.out · done/ms5tru_et_ss300_s0_inv0 | 11-15 15:53 |
| q_ms5tru_et_ss300_s0_inv1 (gpuq, GPU 2) | ms5 tru et_ss300 s0 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_et_ss300_s0_inv1.out · done/ms5tru_et_ss300_s0_inv1 | 11-15 15:53 |
| q_ms5tru_et_ss300_s1_inv0 (gpuq, GPU 1) | ms5 tru et_ss300 s1 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_et_ss300_s1_inv0.out · done/ms5tru_et_ss300_s1_inv0 | 11-15 15:53 |
| q_ms5tru_et_ss300_s1_inv1 (gpuq, GPU 2) | ms5 tru et_ss300 s1 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_et_ss300_s1_inv1.out · done/ms5tru_et_ss300_s1_inv1 | 11-15 15:53 |
| q_ms5tru_ours_s42_inv0 (gpuq, GPU 3) | ms5 tru ours s42 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_ours_s42_inv0.out · done/ms5tru_ours_s42_inv0 | 11-15 15:53 |
| q_ms5tru_ours_s42_inv1 (gpuq, GPU 1) | ms5 tru ours s42 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_ours_s42_inv1.out · done/ms5tru_ours_s42_inv1 | 11-15 15:53 |
| q_ms5tru_et_rel_s42_inv0 (gpuq, GPU 2) | ms5 tru et_rel s42 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_et_rel_s42_inv0.out · done/ms5tru_et_rel_s42_inv0 | 11-15 15:53 |
- 11-15 15:5x TRUMANS (ms5tru·mspost_tru) 보류 해제 — GPU 1·2 유휴 (v6 post 는 CPU 위주).
| q_ms5tru_ours_s0_infer_score (gpuq, GPU 1) | ms5 tru ours s0 추론+채점 | tmp/gpuq/logs_ms5tru_ours_s0_infer_score.out · done/ms5tru_ours_s0_infer_score | 11-15 15:55 |
| q_ms5tru_ours_s1_infer_score (gpuq, GPU 2) | ms5 tru ours s1 추론+채점 | tmp/gpuq/logs_ms5tru_ours_s1_infer_score.out · done/ms5tru_ours_s1_infer_score | 11-15 15:55 |
| q_ms5tru_gd_rel_s0_score (gpuq, GPU 1) | ms5 tru gd_rel s0 (기존) 채점 | tmp/gpuq/logs_ms5tru_gd_rel_s0_score.out · done/ms5tru_gd_rel_s0_score | 11-15 15:55 |
| q_ms5tru_gd_rel_s1_infer_score (gpuq, GPU 2) | ms5 tru gd_rel s1 추론+채점 | tmp/gpuq/logs_ms5tru_gd_rel_s1_infer_score.out · done/ms5tru_gd_rel_s1_infer_score | 11-15 15:55 |
| q_ms5tru_gdv54_s0_score (gpuq, GPU 3) | ms5 tru gdv54 s0 (기존) 채점 | tmp/gpuq/logs_ms5tru_gdv54_s0_score.out · done/ms5tru_gdv54_s0_score | 11-15 15:55 |
| q_ms5tru_gt_sref_score (gpuq, GPU 3) | ms5 tru gt sref (기존) 채점 | tmp/gpuq/logs_ms5tru_gt_sref_score.out · done/ms5tru_gt_sref_score | 11-15 15:57 |
| q_ms5tru_srccam_sref_score (gpuq, GPU 3) | ms5 tru srccam sref (기존) 채점 | tmp/gpuq/logs_ms5tru_srccam_sref_score.out · done/ms5tru_srccam_sref_score | 11-15 15:59 |
| q_ms5tru_et_rel_s42_inv1 (gpuq, GPU 3) | ms5 tru et_rel s42 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_et_rel_s42_inv1.out · done/ms5tru_et_rel_s42_inv1 | 11-15 16:03 |
| q_mspost_rc_s42_steer1 (gpuq, GPU 3) | mspost rc s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer1.out · done/mspost_rc_s42_steer1 | 11-15 16:03 |
| q_mspost_rc_s42_steer2 (gpuq, GPU 3) | mspost rc s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer2.out · done/mspost_rc_s42_steer2 | 11-15 16:03 |
| q_mspost_rc_s42_steer3 (gpuq, GPU 3) | mspost rc s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer3.out · done/mspost_rc_s42_steer3 | 11-15 16:03 |
| q_mspost_rc_s0_steer1 (gpuq, GPU 3) | mspost rc s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer1.out · done/mspost_rc_s0_steer1 | 11-15 16:03 |
| q_ms5tru_et_ss300_s42_inv0 (gpuq, GPU 3) | ms5 tru et_ss300 s42 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_et_ss300_s42_inv0.out · done/ms5tru_et_ss300_s42_inv0 | 11-15 16:05 |
| q_ms5tru_et_ss300_s42_inv1 (gpuq, GPU 3) | ms5 tru et_ss300 s42 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_et_ss300_s42_inv1.out · done/ms5tru_et_ss300_s42_inv1 | 11-15 16:07 |
| q_ms5tru_gd_rel_s0_inv0 (gpuq, GPU 3) | ms5 tru gd_rel s0 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_gd_rel_s0_inv0.out · done/ms5tru_gd_rel_s0_inv0 | 11-15 16:09 |
| q_mspost_rc_s0_steer2 (gpuq, GPU 3) | mspost rc s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer2.out · done/mspost_rc_s0_steer2 | 11-15 16:09 |
| q_mspost_rc_s0_steer3 (gpuq, GPU 3) | mspost rc s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer3.out · done/mspost_rc_s0_steer3 | 11-15 16:09 |
| q_ms5tru_gd_rel_s0_inv1 (gpuq, GPU 3) | ms5 tru gd_rel s0 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_gd_rel_s0_inv1.out · done/ms5tru_gd_rel_s0_inv1 | 11-15 16:11 |
| q_mspost_rc_s1_steer1 (gpuq, GPU 3) | mspost rc s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer1.out · done/mspost_rc_s1_steer1 | 11-15 16:11 |
| q_mspost_rc_s1_steer2 (gpuq, GPU 3) | mspost rc s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer2.out · done/mspost_rc_s1_steer2 | 11-15 16:11 |
| q_mspost_rc_s1_steer3 (gpuq, GPU 3) | mspost rc s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer3.out · done/mspost_rc_s1_steer3 | 11-15 16:11 |
| q_ms5tru_gdv54_s42_infer_score (gpuq, GPU 3) | ms5 tru gdv54 s42 추론+채점 | tmp/gpuq/logs_ms5tru_gdv54_s42_infer_score.out · done/ms5tru_gdv54_s42_infer_score | 11-15 16:13 |
| q_ms5tru_gdv54_s1_infer_score (gpuq, GPU 1) | ms5 tru gdv54 s1 추론+채점 | tmp/gpuq/logs_ms5tru_gdv54_s1_infer_score.out · done/ms5tru_gdv54_s1_infer_score | 11-15 16:15 |
| q_mspost_rc_s42_steer0 (gpuq, GPU 2) | mspost rc s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer0.out · done/mspost_rc_s42_steer0 | 11-15 16:15 |
| q_mspost_rc_s0_steer0 (gpuq, GPU 2) | mspost rc s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer0.out · done/mspost_rc_s0_steer0 | 11-15 16:15 |
| q_mspost_rc_s1_steer0 (gpuq, GPU 2) | mspost rc s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer0.out · done/mspost_rc_s1_steer0 | 11-15 16:22 |
| q_ms5tru_et_rel_s0_gen_full (gpuq, GPU 2) | TRUMANS 전체 10,914: E.T. release s0 빠진 4,914 세그만 생성 (6k 판 재사용) | tmp/gpuq/logs_ms5tru_et_rel_s0_gen_full.out · done/ms5tru_et_rel_s0_gen_full | 11-15 16:28 |
- 11-15 16:4x reserve 비움 (데이터량 학습 끝, GPU 0 도 gpuq 가 씀). 사용자: multi-seed 먼저, datascale 은 prio 80.
| q_ms5tru_et_rel_s1_gen_full (gpuq, GPU 0) | TRUMANS 전체 10,914: E.T. release s1 빠진 4,914 세그만 생성 (6k 판 재사용) | tmp/gpuq/logs_ms5tru_et_rel_s1_gen_full.out · done/ms5tru_et_rel_s1_gen_full | 11-15 16:48 |

- 11-15 16:5x datascale: 직접 실행 (dsheld0/1) 은 진행 중이던 ckpt 끝난 뒤 멈춤 (사용자: multi-seed 먼저). 남은 일 17 job 을 gpuq prio 80 으로 (ds_held_* 12 · ds_select · ds_test_f25/50 · ds_score · ds_table) — multi-seed (prio 2–60) 가 비면 돈다. 끝 = done/ds_table · results/20261115_datascale/datascale_table.csv| q_mspost_tru_s0_j3_oc0 (gpuq, GPU 1) | mspost TRUMANS Ours + J3 s0 oc shard 0 | tmp/gpuq/logs_mspost_tru_s0_j3_oc0.out · done/mspost_tru_s0_j3_oc0 | 11-15 16:50 |
| q_mspost_tru_s0_j3_oc1 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s0 oc shard 1 | tmp/gpuq/logs_mspost_tru_s0_j3_oc1.out · done/mspost_tru_s0_j3_oc1 | 11-15 16:50 |
| q_mspost_tru_s0_j3_oc2 (gpuq, GPU 1) | mspost TRUMANS Ours + J3 s0 oc shard 2 | tmp/gpuq/logs_mspost_tru_s0_j3_oc2.out · done/mspost_tru_s0_j3_oc2 | 11-15 16:50 |
| q_mspost_tru_s0_j3_oc3 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s0 oc shard 3 | tmp/gpuq/logs_mspost_tru_s0_j3_oc3.out · done/mspost_tru_s0_j3_oc3 | 11-15 16:50 |
| q_mspost_tru_s0_j3_oc4 (gpuq, GPU 2) | mspost TRUMANS Ours + J3 s0 oc shard 4 | tmp/gpuq/logs_mspost_tru_s0_j3_oc4.out · done/mspost_tru_s0_j3_oc4 | 11-15 16:52 |
| q_mspost_tru_s0_j3_oc5 (gpuq, GPU 2) | mspost TRUMANS Ours + J3 s0 oc shard 5 | tmp/gpuq/logs_mspost_tru_s0_j3_oc5.out · done/mspost_tru_s0_j3_oc5 | 11-15 16:52 |
- 11-15 17:4x usvista_gt_attn 보류 (사용자 "vista는 일단 내려줘"), 해제는 unpause_all.py usvista_gt_attn · 대기 중인 attn_stack 후속은 done 파일이 생겨야 돈다.
| q_usvista_gt_attn (gpuq, GPU 0) | user study 주의 확인 2 문항의 GT 카메라 Vista (71c36119_0 · dcd2c751_0) | tmp/gpuq/logs_usvista_gt_attn.out · done/usvista_gt_attn | 11-15 17:23 |
| q_mspost_tru_s0_j3_free0 (gpuq, GPU 3) | mspost TRUMANS Ours + J3 s0 free shard 0 | tmp/gpuq/logs_mspost_tru_s0_j3_free0.out · done/mspost_tru_s0_j3_free0 | 11-15 17:23 |
| q_mspost_tru_s0_j3_free1 (gpuq, GPU 3) | mspost TRUMANS Ours + J3 s0 free shard 1 | tmp/gpuq/logs_mspost_tru_s0_j3_free1.out · done/mspost_tru_s0_j3_free1 | 11-15 17:23 |
| q_mspost_tru_s0_j3_free2 (gpuq, GPU 2) | mspost TRUMANS Ours + J3 s0 free shard 2 | tmp/gpuq/logs_mspost_tru_s0_j3_free2.out · done/mspost_tru_s0_j3_free2 | 11-15 17:23 |
| q_mspost_tru_s0_j3_free3 (gpuq, GPU 1) | mspost TRUMANS Ours + J3 s0 free shard 3 | tmp/gpuq/logs_mspost_tru_s0_j3_free3.out · done/mspost_tru_s0_j3_free3 | 11-15 17:25 |
| q_mspost_tru_s0_j3_free4 (gpuq, GPU 1) | mspost TRUMANS Ours + J3 s0 free shard 4 | tmp/gpuq/logs_mspost_tru_s0_j3_free4.out · done/mspost_tru_s0_j3_free4 | 11-15 17:25 |
- 11-15 17:4x usvista_gt_attn 중단·보류 (사용자 "vista는 일단 내려줘") — 17:23 GPU 0 에서 시작했던 것을 screen 종료, 후속 대기 (attn_stack) 도 종료. 다시 할 때: unpause_all.py usvista_gt_attn 후 tmp/userstudy_cf2/attn_stack.py.
| q_mspost_tru_s0_j3_free5 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s0 free shard 5 | tmp/gpuq/logs_mspost_tru_s0_j3_free5.out · done/mspost_tru_s0_j3_free5 | 11-15 17:35 |
| q_mspost_tru_s1_j3_oc0 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s1 oc shard 0 | tmp/gpuq/logs_mspost_tru_s1_j3_oc0.out · done/mspost_tru_s1_j3_oc0 | 11-15 17:35 |
- 11-15 17:4x 사용자 "vista 빨리 돌리자" → screen usvgt (GPU 0 직접, reserve 0 으로 GPU 0 비움): GT Vista 2 개 → attn_stack.py. 끝나면 reserve 비우기.
| q_mspost_tru_s1_j3_oc1 (gpuq, GPU 2) | mspost TRUMANS Ours + J3 s1 oc shard 1 | tmp/gpuq/logs_mspost_tru_s1_j3_oc1.out · done/mspost_tru_s1_j3_oc1 | 11-15 17:46 |
| q_mspost_tru_s1_j3_oc2 (gpuq, GPU 3) | mspost TRUMANS Ours + J3 s1 oc shard 2 | tmp/gpuq/logs_mspost_tru_s1_j3_oc2.out · done/mspost_tru_s1_j3_oc2 | 11-15 17:46 |
| q_mspost_tru_s0_j3comb (gpuq, GPU 1) | mspost TRUMANS J3 s0 합치기 → tmp/gj3/eval/gj3_J3_tru_ms0 | tmp/gpuq/logs_mspost_tru_s0_j3comb.out · done/mspost_tru_s0_j3comb | 11-15 17:48 |
| q_mspost_tru_s1_j3_oc3 (gpuq, GPU 1) | mspost TRUMANS Ours + J3 s1 oc shard 3 | tmp/gpuq/logs_mspost_tru_s1_j3_oc3.out · done/mspost_tru_s1_j3_oc3 | 11-15 17:48 |
| q_mspost_tru_s0_j3comb (gpuq, GPU 3) | mspost TRUMANS J3 s0 합치기 → tmp/gj3/eval/gj3_J3_tru_ms0 | tmp/gpuq/logs_mspost_tru_s0_j3comb.out · done/mspost_tru_s0_j3comb | 11-15 17:50 |
| q_mspost_tru_s0_j3comb (gpuq, GPU 3) | mspost TRUMANS J3 s0 합치기 → tmp/gj3/eval/gj3_J3_tru_ms0 | tmp/gpuq/logs_mspost_tru_s0_j3comb.out · done/mspost_tru_s0_j3comb | 11-15 17:52 |
| q_mspost_tru_s0_j3comb (gpuq, GPU 3) | mspost TRUMANS J3 s0 합치기 → tmp/gj3/eval/gj3_J3_tru_ms0 | tmp/gpuq/logs_mspost_tru_s0_j3comb.out · done/mspost_tru_s0_j3comb | 11-15 17:54 |
| q_mspost_tru_s1_j3_oc4 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s1 oc shard 4 | tmp/gpuq/logs_mspost_tru_s1_j3_oc4.out · done/mspost_tru_s1_j3_oc4 | 11-15 18:04 |
| q_mspost_tru_s1_j3_oc5 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s1 oc shard 5 | tmp/gpuq/logs_mspost_tru_s1_j3_oc5.out · done/mspost_tru_s1_j3_oc5 | 11-15 18:04 |
| q_mspost_tru_s1_j3_free0 (gpuq, GPU 3) | mspost TRUMANS Ours + J3 s1 free shard 0 | tmp/gpuq/logs_mspost_tru_s1_j3_free0.out · done/mspost_tru_s1_j3_free0 | 11-15 18:06 |
| q_mspost_tru_s1_j3_free1 (gpuq, GPU 2) | mspost TRUMANS Ours + J3 s1 free shard 1 | tmp/gpuq/logs_mspost_tru_s1_j3_free1.out · done/mspost_tru_s1_j3_free1 | 11-15 18:16 |
| q_mspost_tru_s1_j3_free2 (gpuq, GPU 3) | mspost TRUMANS Ours + J3 s1 free shard 2 | tmp/gpuq/logs_mspost_tru_s1_j3_free2.out · done/mspost_tru_s1_j3_free2 | 11-15 18:26 |
| q_mspost_tru_s1_j3_free3 (gpuq, GPU 3) | mspost TRUMANS Ours + J3 s1 free shard 3 | tmp/gpuq/logs_mspost_tru_s1_j3_free3.out · done/mspost_tru_s1_j3_free3 | 11-15 18:26 |
- 11-15 18:xx screen usattn (GPU 1, reserve 1): 주의 확인 2 문항을 blind10 미선택 장면 (3b59181b_1 · dd0e3577_1, 1a45 은 첫 실행 뒤 교체 재실행 attn_new2.out) 으로 교체 — render·Vista 8·stack. 끝나면 reserve 비움.
| q_mspost_tru_s1_j3_free4 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s1 free shard 4 | tmp/gpuq/logs_mspost_tru_s1_j3_free4.out · done/mspost_tru_s1_j3_free4 | 11-15 18:35 |
| q_mspost_tru_s1_j3_free5 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s1 free shard 5 | tmp/gpuq/logs_mspost_tru_s1_j3_free5.out · done/mspost_tru_s1_j3_free5 | 11-15 18:35 |
| q_ms5tru_gd_rel_s1_inv0 (gpuq, GPU 2) | ms5 tru gd_rel s1 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_gd_rel_s1_inv0.out · done/ms5tru_gd_rel_s1_inv0 | 11-15 18:37 |
| q_ms5tru_gd_rel_s1_inv1 (gpuq, GPU 2) | ms5 tru gd_rel s1 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_gd_rel_s1_inv1.out · done/ms5tru_gd_rel_s1_inv1 | 11-15 18:37 |
| q_ms5tru_ours_s0_inv0 (gpuq, GPU 2) | ms5 tru ours s0 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_ours_s0_inv0.out · done/ms5tru_ours_s0_inv0 | 11-15 18:39 |
| q_ms5tru_ours_s0_inv1 (gpuq, GPU 2) | ms5 tru ours s0 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_ours_s0_inv1.out · done/ms5tru_ours_s0_inv1 | 11-15 18:39 |
| q_ms5tru_ours_s1_inv0 (gpuq, GPU 2) | ms5 tru ours s1 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_ours_s1_inv0.out · done/ms5tru_ours_s1_inv0 | 11-15 18:41 |
| q_ms5tru_ours_s1_inv1 (gpuq, GPU 2) | ms5 tru ours s1 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_ours_s1_inv1.out · done/ms5tru_ours_s1_inv1 | 11-15 18:41 |
| q_ms5tru_gdv54_s42_inv0 (gpuq, GPU 2) | ms5 tru gdv54 s42 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_gdv54_s42_inv0.out · done/ms5tru_gdv54_s42_inv0 | 11-15 18:43 |
| q_ms5tru_gdv54_s42_inv1 (gpuq, GPU 2) | ms5 tru gdv54 s42 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_gdv54_s42_inv1.out · done/ms5tru_gdv54_s42_inv1 | 11-15 18:43 |
| q_ms5tru_gdv54_s1_inv0 (gpuq, GPU 2) | ms5 tru gdv54 s1 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_gdv54_s1_inv0.out · done/ms5tru_gdv54_s1_inv0 | 11-15 18:45 |
| q_ms5tru_gdv54_s1_inv1 (gpuq, GPU 2) | ms5 tru gdv54 s1 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_gdv54_s1_inv1.out · done/ms5tru_gdv54_s1_inv1 | 11-15 18:45 |
| q_ms5tru_gdv54_s0_inv0 (gpuq, GPU 2) | ms5 tru gdv54 s0 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_gdv54_s0_inv0.out · done/ms5tru_gdv54_s0_inv0 | 11-15 18:47 |
| q_ms5tru_gdv54_s0_inv1 (gpuq, GPU 2) | ms5 tru gdv54 s0 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_gdv54_s0_inv1.out · done/ms5tru_gdv54_s0_inv1 | 11-15 18:47 |
| q_ms5tru_gt_sref_inv0 (gpuq, GPU 3) | ms5 tru gt sref SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_gt_sref_inv0.out · done/ms5tru_gt_sref_inv0 | 11-15 18:47 |
| q_ms5tru_vlm (gpuq, GPU 3) | ms5 tru VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5tru_vlm.out · done/ms5tru_vlm | 11-15 18:49 |
| q_ms5tru_gt_sref_inv1 (gpuq, GPU 2) | ms5 tru gt sref SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_gt_sref_inv1.out · done/ms5tru_gt_sref_inv1 | 11-15 18:49 |
| q_ms5tru_srccam_sref_inv0 (gpuq, GPU 2) | ms5 tru srccam sref SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_srccam_sref_inv0.out · done/ms5tru_srccam_sref_inv0 | 11-15 18:49 |
| q_ms5tru_srccam_sref_inv1 (gpuq, GPU 3) | ms5 tru srccam sref SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_srccam_sref_inv1.out · done/ms5tru_srccam_sref_inv1 | 11-15 18:51 |
| q_ds_held_f25_epoch179 (gpuq, GPU 3) | datascale held-out 512 · frac25 epoch179.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f25_epoch179.out · done/ds_held_f25_epoch179 | 11-15 18:51 |
| q_ds_held_f25_last (gpuq, GPU 2) | datascale held-out 512 · frac25 last.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f25_last.out · done/ds_held_f25_last | 11-15 18:51 |
- 11-15 19:0x 생성 먼저: TRUMANS 미시작 생성·steer·J3·VLM job prio 3, 채점 (inv·score) prio ≥40 (백업 queue.jsonl.bak_genfirst). 점군 캐시는 시험 결과 2 s 차이·값 미세 차로 안 함.
| q_mspost_tru_s1_j3comb (gpuq, GPU 0) | mspost TRUMANS J3 s1 합치기 → tmp/gj3/eval/gj3_J3_tru_ms1 | tmp/gpuq/logs_mspost_tru_s1_j3comb.out · done/mspost_tru_s1_j3comb | 11-15 18:57 |
| q_ds_held_f50_epoch9 (gpuq, GPU 0) | datascale held-out 512 · frac50 epoch9.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_epoch9.out · done/ds_held_f50_epoch9 | 11-15 18:57 |
| q_ds_held_f50_epoch19 (gpuq, GPU 3) | datascale held-out 512 · frac50 epoch19.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_epoch19.out · done/ds_held_f50_epoch19 | 11-15 18:57 |
| q_mspost_tru_s1_j3comb (gpuq, GPU 2) | mspost TRUMANS J3 s1 합치기 → tmp/gj3/eval/gj3_J3_tru_ms1 | tmp/gpuq/logs_mspost_tru_s1_j3comb.out · done/mspost_tru_s1_j3comb | 11-15 18:59 |
| q_ds_held_f50_epoch29 (gpuq, GPU 2) | datascale held-out 512 · frac50 epoch29.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_epoch29.out · done/ds_held_f50_epoch29 | 11-15 18:59 |
| q_mspost_tru_s1_j3comb (gpuq, GPU 0) | mspost TRUMANS J3 s1 합치기 → tmp/gj3/eval/gj3_J3_tru_ms1 | tmp/gpuq/logs_mspost_tru_s1_j3comb.out · done/mspost_tru_s1_j3comb | 11-15 19:01 |
| q_mspost_tru_s1_j3comb (gpuq, GPU 0) | mspost TRUMANS J3 s1 합치기 → tmp/gj3/eval/gj3_J3_tru_ms1 | tmp/gpuq/logs_mspost_tru_s1_j3comb.out · done/mspost_tru_s1_j3comb | 11-15 19:03 |
| q_ds_held_f50_epoch39 (gpuq, GPU 0) | datascale held-out 512 · frac50 epoch39.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_epoch39.out · done/ds_held_f50_epoch39 | 11-15 19:03 |
| q_ds_held_f50_epoch49 (gpuq, GPU 3) | datascale held-out 512 · frac50 epoch49.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_epoch49.out · done/ds_held_f50_epoch49 | 11-15 19:03 |
| q_mspost_tru_s0_j3_free5 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s0 free shard 5 | tmp/gpuq/logs_mspost_tru_s0_j3_free5.out · done/mspost_tru_s0_j3_free5 | 11-15 19:07 |
| q_ms5tru_vlm (gpuq, GPU 3) | ms5 tru VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5tru_vlm.out · done/ms5tru_vlm | 11-15 19:09 |
| q_mspost_tru_s1_j3_oc0 (gpuq, GPU 2) | mspost TRUMANS Ours + J3 s1 oc shard 0 | tmp/gpuq/logs_mspost_tru_s1_j3_oc0.out · done/mspost_tru_s1_j3_oc0 | 11-15 19:09 |
| q_mspost_tru_s0_j3_free4 (gpuq, GPU 0) | mspost TRUMANS Ours + J3 s0 free shard 4 | tmp/gpuq/logs_mspost_tru_s0_j3_free4.out · done/mspost_tru_s0_j3_free4 | 11-15 19:28 |
| q_ds_held_f50_epoch59 (gpuq, GPU 0) | datascale held-out 512 · frac50 epoch59.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_epoch59.out · done/ds_held_f50_epoch59 | 11-15 19:28 |
| q_mspost_tru_s1_j3comb (gpuq, GPU 2) | mspost TRUMANS J3 s1 합치기 → tmp/gj3/eval/gj3_J3_tru_ms1 | tmp/gpuq/logs_mspost_tru_s1_j3comb.out · done/mspost_tru_s1_j3comb | 11-15 19:42 |
| q_mspost_tru_s0_j3comb (gpuq, GPU 0) | mspost TRUMANS J3 s0 합치기 → tmp/gj3/eval/gj3_J3_tru_ms0 | tmp/gpuq/logs_mspost_tru_s0_j3comb.out · done/mspost_tru_s0_j3comb | 11-15 19:48 |
| q_ds_held_f50_epoch69 (gpuq, GPU 0) | datascale held-out 512 · frac50 epoch69.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_epoch69.out · done/ds_held_f50_epoch69 | 11-15 19:48 |
| q_ms5cs_et_rel_s1_infer_score (gpuq, GPU 2) | ms5 cs et_rel s1 추론+채점 | tmp/gpuq/logs_ms5cs_et_rel_s1_infer_score.out · done/ms5cs_et_rel_s1_infer_score | 11-15 19:54 |
| q_ms5cs_et_ss300_s0_infer_score (gpuq, GPU 2) | ms5 cs et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5cs_et_ss300_s0_infer_score.out · done/ms5cs_et_ss300_s0_infer_score | 11-15 19:54 |
| q_ds_held_f50_epoch79 (gpuq, GPU 0) | datascale held-out 512 · frac50 epoch79.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_epoch79.out · done/ds_held_f50_epoch79 | 11-15 19:56 |
| q_ms5cs_vlmfit_s42_infer_score (gpuq, GPU 3) | ms5 cs vlmfit s42 추론+채점 | tmp/gpuq/logs_ms5cs_vlmfit_s42_infer_score.out · done/ms5cs_vlmfit_s42_infer_score | 11-15 20:04 |
| q_ms5cs_et_rel_s1_inv0 (gpuq, GPU 0) | ms5 cs et_rel s1 SiF visible (11-15 재등록) | tmp/gpuq/logs_ms5cs_et_rel_s1_inv0.out · done/ms5cs_et_rel_s1_inv0 | 11-15 20:04 |
| q_ms5cs_et_ss300_s0_inv0 (gpuq, GPU 0) | ms5 cs et_ss300 s0 SiF visible (11-15 재등록) | tmp/gpuq/logs_ms5cs_et_ss300_s0_inv0.out · done/ms5cs_et_ss300_s0_inv0 | 11-15 20:04 |
| q_ds_held_f50_epoch89 (gpuq, GPU 3) | datascale held-out 512 · frac50 epoch89.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_epoch89.out · done/ds_held_f50_epoch89 | 11-15 20:04 |
| q_ms5tru_pm3_s42_infer_score (gpuq, GPU 2) | ms5 tru pm3 s42 추론+채점 | tmp/gpuq/logs_ms5tru_pm3_s42_infer_score.out · done/ms5tru_pm3_s42_infer_score | 11-15 20:07 |
| q_ms5tru_pm3_s0_infer_score (gpuq, GPU 2) | ms5 tru pm3 s0 추론+채점 | tmp/gpuq/logs_ms5tru_pm3_s0_infer_score.out · done/ms5tru_pm3_s0_infer_score | 11-15 20:07 |
| q_ms5tru_pm3_s1_infer_score (gpuq, GPU 2) | ms5 tru pm3 s1 추론+채점 | tmp/gpuq/logs_ms5tru_pm3_s1_infer_score.out · done/ms5tru_pm3_s1_infer_score | 11-15 20:07 |
| q_ms5tru_scoreall (gpuq, GPU 2) | TRUMANS 10,914 모든 arm·seed 한 번에 채점 (CLaTr·tag·esdf+mesh·box·mesh SiF, 영상당 한 번) | tmp/gpuq/logs_ms5tru_scoreall.out · done/ms5tru_scoreall | 11-15 20:11 |
| q_ms5tru_invall_0 (gpuq, GPU 3) | TRUMANS SiF visible 모든 arm·seed, 영상 조각 0/8 (점군 영상당 한 번) | tmp/gpuq/logs_ms5tru_invall_0.out · done/ms5tru_invall_0 | 11-15 20:11 |
| q_ms5tru_pm3_s42_inv0 (gpuq, GPU 3) | ms5 tru pm3 s42 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_pm3_s42_inv0.out · done/ms5tru_pm3_s42_inv0 | 11-15 20:13 |
| q_ms5tru_pm3_s42_inv1 (gpuq, GPU 3) | ms5 tru pm3 s42 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_pm3_s42_inv1.out · done/ms5tru_pm3_s42_inv1 | 11-15 20:13 |
| q_mspost_tru_s0_steerfin (gpuq, GPU 3) | mspost TRUMANS s0 steer fullfin | tmp/gpuq/logs_mspost_tru_s0_steerfin.out · done/mspost_tru_s0_steerfin | 11-15 20:15 |
| q_ms5tru_pm3_s0_inv0 (gpuq, GPU 3) | ms5 tru pm3 s0 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_pm3_s0_inv0.out · done/ms5tru_pm3_s0_inv0 | 11-15 20:15 |
| q_ms5tru_pm3_s0_inv1 (gpuq, GPU 3) | ms5 tru pm3 s0 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_pm3_s0_inv1.out · done/ms5tru_pm3_s0_inv1 | 11-15 20:15 |
| q_mspost_tru_s0_steerfin (gpuq, GPU 3) | mspost TRUMANS s0 steer fullfin | tmp/gpuq/logs_mspost_tru_s0_steerfin.out · done/mspost_tru_s0_steerfin | 11-15 20:17 |
| q_ms5tru_pm3_s1_inv0 (gpuq, GPU 3) | ms5 tru pm3 s1 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_pm3_s1_inv0.out · done/ms5tru_pm3_s1_inv0 | 11-15 20:17 |
| q_ms5tru_pm3_s1_inv1 (gpuq, GPU 3) | ms5 tru pm3 s1 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_pm3_s1_inv1.out · done/ms5tru_pm3_s1_inv1 | 11-15 20:17 |
| q_mspost_tru_s0_steerfin (gpuq, GPU 3) | mspost TRUMANS s0 steer fullfin | tmp/gpuq/logs_mspost_tru_s0_steerfin.out · done/mspost_tru_s0_steerfin | 11-15 20:19 |
| q_ms5tru_final (gpuq, GPU 3) | ms5 tru diversity·표·symlink 정리 | tmp/gpuq/logs_ms5tru_final.out · done/ms5tru_final | 11-15 20:19 |
| q_ms5cs_vlmfit_s42_inv0 (gpuq, GPU 3) | ms5 cs vlmfit s42 SiF visible (11-15 재등록) | tmp/gpuq/logs_ms5cs_vlmfit_s42_inv0.out · done/ms5cs_vlmfit_s42_inv0 | 11-15 20:19 |
| q_ms5tru_invall_1 (gpuq, GPU 3) | TRUMANS SiF visible 모든 arm·seed, 영상 조각 1/8 (점군 영상당 한 번) | tmp/gpuq/logs_ms5tru_invall_1.out · done/ms5tru_invall_1 | 11-15 20:19 |
| q_ms5tru_invall_2 (gpuq, GPU 3) | TRUMANS SiF visible 모든 arm·seed, 영상 조각 2/8 (점군 영상당 한 번) | tmp/gpuq/logs_ms5tru_invall_2.out · done/ms5tru_invall_2 | 11-15 20:19 |
| q_mspost_tru_s0_steerfin (gpuq, GPU 2) | mspost TRUMANS s0 steer fullfin | tmp/gpuq/logs_mspost_tru_s0_steerfin.out · done/mspost_tru_s0_steerfin | 11-15 20:21 |
| q_ms5tru_gdrelfix_s42_0 (gpuq, GPU 0) | [11-15] TRUMANS GenDoP release s42 빠진 rgbd 세그 재생성 shard 0/4 | tmp/gpuq/logs_ms5tru_gdrelfix_s42_0.out · done/ms5tru_gdrelfix_s42_0 | 11-15 20:25 |
| q_ms5tru_gdrelfix_s42_1 (gpuq, GPU 2) | [11-15] TRUMANS GenDoP release s42 빠진 rgbd 세그 재생성 shard 1/4 | tmp/gpuq/logs_ms5tru_gdrelfix_s42_1.out · done/ms5tru_gdrelfix_s42_1 | 11-15 20:31 |
| q_ms5tru_gdrelfix_s42_2 (gpuq, GPU 2) | [11-15] TRUMANS GenDoP release s42 빠진 rgbd 세그 재생성 shard 2/4 | tmp/gpuq/logs_ms5tru_gdrelfix_s42_2.out · done/ms5tru_gdrelfix_s42_2 | 11-15 20:31 |
| q_ms5tru_gdrelfix_s42_3 (gpuq, GPU 2) | [11-15] TRUMANS GenDoP release s42 빠진 rgbd 세그 재생성 shard 3/4 | tmp/gpuq/logs_ms5tru_gdrelfix_s42_3.out · done/ms5tru_gdrelfix_s42_3 | 11-15 20:31 |
| q_ms5tru_gdrelfix_s1_0 (gpuq, GPU 2) | [11-15] TRUMANS GenDoP release s1 빠진 rgbd 세그 재생성 shard 0/4 | tmp/gpuq/logs_ms5tru_gdrelfix_s1_0.out · done/ms5tru_gdrelfix_s1_0 | 11-15 20:33 |
| q_mspost_tru_s42_steer0 (gpuq, GPU 0) | mspost TRUMANS s42 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer0.out · done/mspost_tru_s42_steer0 | 11-15 20:42 |
| q_mspost_tru_s42_steer1 (gpuq, GPU 0) | mspost TRUMANS s42 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer1.out · done/mspost_tru_s42_steer1 | 11-15 20:42 |
| q_mspost_tru_s42_steer2 (gpuq, GPU 0) | mspost TRUMANS s42 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer2.out · done/mspost_tru_s42_steer2 | 11-15 20:42 |
| q_mspost_tru_s42_steer3 (gpuq, GPU 0) | mspost TRUMANS s42 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer3.out · done/mspost_tru_s42_steer3 | 11-15 20:42 |
| q_mspost_tru_s42_steer4 (gpuq, GPU 0) | mspost TRUMANS s42 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer4.out · done/mspost_tru_s42_steer4 | 11-15 20:42 |
| q_mspost_tru_s42_steer5 (gpuq, GPU 0) | mspost TRUMANS s42 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer5.out · done/mspost_tru_s42_steer5 | 11-15 20:42 |
| q_mspost_tru_s0_steer0 (gpuq, GPU 0) | mspost TRUMANS s0 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer0.out · done/mspost_tru_s0_steer0 | 11-15 20:42 |
| q_mspost_tru_s0_steer1 (gpuq, GPU 0) | mspost TRUMANS s0 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer1.out · done/mspost_tru_s0_steer1 | 11-15 20:42 |
| q_r1002_trums_bank_0 (gpuq, GPU 0) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 0/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_0.out · done/r1002_trums_bank_0 | 11-15 20:44 |
| q_r1002_trums_bank_1 (gpuq, GPU 0) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 1/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_1.out · done/r1002_trums_bank_1 | 11-15 20:44 |
| q_mspost_tru_s0_steer2 (gpuq, GPU 0) | mspost TRUMANS s0 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer2.out · done/mspost_tru_s0_steer2 | 11-15 20:44 |
| q_mspost_tru_s0_steer3 (gpuq, GPU 0) | mspost TRUMANS s0 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer3.out · done/mspost_tru_s0_steer3 | 11-15 20:44 |
| q_mspost_tru_s0_steer4 (gpuq, GPU 0) | mspost TRUMANS s0 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer4.out · done/mspost_tru_s0_steer4 | 11-15 20:44 |
| q_mspost_tru_s0_steer5 (gpuq, GPU 0) | mspost TRUMANS s0 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer5.out · done/mspost_tru_s0_steer5 | 11-15 20:44 |
| q_mspost_tru_s1_steer0 (gpuq, GPU 0) | mspost TRUMANS s1 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer0.out · done/mspost_tru_s1_steer0 | 11-15 20:44 |
| q_mspost_tru_s1_steer1 (gpuq, GPU 0) | mspost TRUMANS s1 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer1.out · done/mspost_tru_s1_steer1 | 11-15 20:44 |
| q_mspost_tru_s1_steer2 (gpuq, GPU 0) | mspost TRUMANS s1 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer2.out · done/mspost_tru_s1_steer2 | 11-15 20:46 |
| q_mspost_tru_s1_steer3 (gpuq, GPU 0) | mspost TRUMANS s1 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer3.out · done/mspost_tru_s1_steer3 | 11-15 20:46 |
| q_mspost_tru_s1_steer4 (gpuq, GPU 0) | mspost TRUMANS s1 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer4.out · done/mspost_tru_s1_steer4 | 11-15 20:46 |
| q_mspost_tru_s1_steer5 (gpuq, GPU 0) | mspost TRUMANS s1 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer5.out · done/mspost_tru_s1_steer5 | 11-15 20:46 |
| q_r1002_trums_bank_4 (gpuq, GPU 2) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 4/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_4.out · done/r1002_trums_bank_4 | 11-15 20:52 |
| q_ms5tru_gdrelfix_s42_1 (gpuq, GPU 0) | [11-15] TRUMANS GenDoP release s42 빠진 rgbd 세그 재생성 shard 1/4 | tmp/gpuq/logs_ms5tru_gdrelfix_s42_1.out · done/ms5tru_gdrelfix_s42_1 | 11-15 20:56 |
| q_ms5tru_gdrelfix_s1_1 (gpuq, GPU 0) | [11-15] TRUMANS GenDoP release s1 빠진 rgbd 세그 재생성 shard 1/4 | tmp/gpuq/logs_ms5tru_gdrelfix_s1_1.out · done/ms5tru_gdrelfix_s1_1 | 11-15 21:04 |
| q_ms5tru_gdrelfix_s1_2 (gpuq, GPU 0) | [11-15] TRUMANS GenDoP release s1 빠진 rgbd 세그 재생성 shard 2/4 | tmp/gpuq/logs_ms5tru_gdrelfix_s1_2.out · done/ms5tru_gdrelfix_s1_2 | 11-15 21:09 |
| q_r1002_trums_bank_2 (gpuq, GPU 1) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 2/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_2.out · done/r1002_trums_bank_2 | 11-15 21:11 |
| q_r1002_trums_bank_3 (gpuq, GPU 1) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 3/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_3.out · done/r1002_trums_bank_3 | 11-15 21:11 |
| q_mspost_tru_s42_steer0 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer0.out · done/mspost_tru_s42_steer0 | 11-15 21:11 |
| q_mspost_tru_s42_steer1 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer1.out · done/mspost_tru_s42_steer1 | 11-15 21:11 |
| q_mspost_tru_s42_steer2 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer2.out · done/mspost_tru_s42_steer2 | 11-15 21:11 |
| q_mspost_tru_s42_steer3 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer3.out · done/mspost_tru_s42_steer3 | 11-15 21:11 |
| q_mspost_tru_s42_steer4 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer4.out · done/mspost_tru_s42_steer4 | 11-15 21:11 |
| q_mspost_tru_s42_steer5 (gpuq, GPU 1) | mspost TRUMANS s42 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s42_steer5.out · done/mspost_tru_s42_steer5 | 11-15 21:11 |
| q_r1002_trums_bank_5 (gpuq, GPU 2) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 5/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_5.out · done/r1002_trums_bank_5 | 11-15 21:13 |
| q_ms5tru_gdrelfix_s1_3 (gpuq, GPU 2) | [11-15] TRUMANS GenDoP release s1 빠진 rgbd 세그 재생성 shard 3/4 | tmp/gpuq/logs_ms5tru_gdrelfix_s1_3.out · done/ms5tru_gdrelfix_s1_3 | 11-15 21:13 |
| q_mspost_tru_s0_steer0 (gpuq, GPU 2) | mspost TRUMANS s0 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer0.out · done/mspost_tru_s0_steer0 | 11-15 21:13 |
| q_mspost_tru_s0_steer1 (gpuq, GPU 2) | mspost TRUMANS s0 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer1.out · done/mspost_tru_s0_steer1 | 11-15 21:13 |
| q_mspost_tru_s0_steer2 (gpuq, GPU 2) | mspost TRUMANS s0 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer2.out · done/mspost_tru_s0_steer2 | 11-15 21:13 |
| q_mspost_tru_s0_steer3 (gpuq, GPU 2) | mspost TRUMANS s0 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer3.out · done/mspost_tru_s0_steer3 | 11-15 21:13 |
| q_mspost_tru_s0_steer4 (gpuq, GPU 2) | mspost TRUMANS s0 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer4.out · done/mspost_tru_s0_steer4 | 11-15 21:13 |
| q_mspost_tru_s0_steer5 (gpuq, GPU 2) | mspost TRUMANS s0 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s0_steer5.out · done/mspost_tru_s0_steer5 | 11-15 21:13 |
| q_mspost_tru_s1_steer0 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 0/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer0.out · done/mspost_tru_s1_steer0 | 11-15 21:15 |
| q_mspost_tru_s1_steer1 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 1/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer1.out · done/mspost_tru_s1_steer1 | 11-15 21:15 |
| q_mspost_tru_s1_steer2 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 2/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer2.out · done/mspost_tru_s1_steer2 | 11-15 21:15 |
| q_mspost_tru_s1_steer3 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 3/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer3.out · done/mspost_tru_s1_steer3 | 11-15 21:15 |
| q_mspost_tru_s1_steer4 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 4/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer4.out · done/mspost_tru_s1_steer4 | 11-15 21:15 |
| q_mspost_tru_s1_steer5 (gpuq, GPU 1) | mspost TRUMANS s1 C25x4 steer shard 5/6 (CPU, 생성 대기 포함) | tmp/gpuq/logs_mspost_tru_s1_steer5.out · done/mspost_tru_s1_steer5 | 11-15 21:15 |
| q_mspost_tru_s0_steerfin (gpuq, GPU 0) | mspost TRUMANS s0 steer fullfin | tmp/gpuq/logs_mspost_tru_s0_steerfin.out · done/mspost_tru_s0_steerfin | 11-15 21:27 |
| q_mstru_s42_score_j3 (gpuq, GPU 0) | TRUMANS ms s42 j3 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s42_score_j3.out · done/mstru_s42_score_j3 | 11-15 21:27 |
| q_mstru_s42_clatr_j3 (gpuq, GPU 0) | TRUMANS ms s42 j3 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s42_clatr_j3.out · done/mstru_s42_clatr_j3 | 11-15 21:29 |
| q_r1002_trums_bank_6 (gpuq, GPU 1) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 6/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_6.out · done/r1002_trums_bank_6 | 11-15 21:31 |
| q_r1002_trums_bank_7 (gpuq, GPU 1) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 7/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_7.out · done/r1002_trums_bank_7 | 11-15 21:31 |
| q_mstru_s0_score_et_rel (gpuq, GPU 1) | TRUMANS ms s0 et_rel 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s0_score_et_rel.out · done/mstru_s0_score_et_rel | 11-15 21:34 |
| q_mstru_s0_clatr_et_rel (gpuq, GPU 1) | TRUMANS ms s0 et_rel CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_et_rel.out · done/mstru_s0_clatr_et_rel | 11-15 21:34 |
| q_mstru_s0_score_et_ss300 (gpuq, GPU 2) | TRUMANS ms s0 et_ss300 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s0_score_et_ss300.out · done/mstru_s0_score_et_ss300 | 11-15 21:34 |
| q_mstru_s0_clatr_et_ss300 (gpuq, GPU 1) | TRUMANS ms s0 et_ss300 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_et_ss300.out · done/mstru_s0_clatr_et_ss300 | 11-15 21:34 |
| q_mstru_s0_score_gd_rel (gpuq, GPU 0) | TRUMANS ms s0 gd_rel 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s0_score_gd_rel.out · done/mstru_s0_score_gd_rel | 11-15 21:34 |
| q_mstru_s0_clatr_gd_rel (gpuq, GPU 1) | TRUMANS ms s0 gd_rel CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_gd_rel.out · done/mstru_s0_clatr_gd_rel | 11-15 21:36 |
| q_mstru_s0_score_gdv54 (gpuq, GPU 1) | TRUMANS ms s0 gdv54 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s0_score_gdv54.out · done/mstru_s0_score_gdv54 | 11-15 21:36 |
| q_mstru_s0_clatr_gdv54 (gpuq, GPU 2) | TRUMANS ms s0 gdv54 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_gdv54.out · done/mstru_s0_clatr_gdv54 | 11-15 21:36 |
| q_mstru_s0_score_j3 (gpuq, GPU 1) | TRUMANS ms s0 j3 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s0_score_j3.out · done/mstru_s0_score_j3 | 11-15 21:38 |
| q_mstru_s0_clatr_j3 (gpuq, GPU 0) | TRUMANS ms s0 j3 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_j3.out · done/mstru_s0_clatr_j3 | 11-15 21:38 |
| q_mstru_s1_score_j3 (gpuq, GPU 1) | TRUMANS ms s1 j3 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s1_score_j3.out · done/mstru_s1_score_j3 | 11-15 21:38 |
| q_mstru_s1_clatr_j3 (gpuq, GPU 0) | TRUMANS ms s1 j3 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s1_clatr_j3.out · done/mstru_s1_clatr_j3 | 11-15 21:40 |
| q_mstru_s42_mesh_j3 (gpuq, GPU 0) | TRUMANS ms s42 j3 mesh SiF | tmp/gpuq/logs_mstru_s42_mesh_j3.out · done/mstru_s42_mesh_j3 | 11-15 21:40 |
| q_mstru_s0_mesh_et_rel (gpuq, GPU 0) | TRUMANS ms s0 et_rel mesh SiF | tmp/gpuq/logs_mstru_s0_mesh_et_rel.out · done/mstru_s0_mesh_et_rel | 11-15 21:42 |
| q_mstru_s0_mesh_et_ss300 (gpuq, GPU 0) | TRUMANS ms s0 et_ss300 mesh SiF | tmp/gpuq/logs_mstru_s0_mesh_et_ss300.out · done/mstru_s0_mesh_et_ss300 | 11-15 21:42 |
| q_mstru_s0_mesh_gd_rel (gpuq, GPU 2) | TRUMANS ms s0 gd_rel mesh SiF | tmp/gpuq/logs_mstru_s0_mesh_gd_rel.out · done/mstru_s0_mesh_gd_rel | 11-15 21:46 |
| q_mstru_s0_mesh_gdv54 (gpuq, GPU 2) | TRUMANS ms s0 gdv54 mesh SiF | tmp/gpuq/logs_mstru_s0_mesh_gdv54.out · done/mstru_s0_mesh_gdv54 | 11-15 21:46 |
| q_mstru_s0_mesh_j3 (gpuq, GPU 0) | TRUMANS ms s0 j3 mesh SiF | tmp/gpuq/logs_mstru_s0_mesh_j3.out · done/mstru_s0_mesh_j3 | 11-15 21:46 |
| q_mstru_s1_mesh_j3 (gpuq, GPU 2) | TRUMANS ms s1 j3 mesh SiF | tmp/gpuq/logs_mstru_s1_mesh_j3.out · done/mstru_s1_mesh_j3 | 11-15 21:46 |
| q_ms5cs_final (gpuq, GPU 2) | ms5 cs diversity·표·symlink 정리 | tmp/gpuq/logs_ms5cs_final.out · done/ms5cs_final | 11-15 21:46 |
| q_mstru_s0_table_fast (gpuq, GPU 1) | TRUMANS ms s0 표 (SiF 제외 먼저) | tmp/gpuq/logs_mstru_s0_table_fast.out · done/mstru_s0_table_fast | 11-15 21:52 |
| q_mstru_s42_invj3_0 (gpuq, GPU 1) | TRUMANS ms s42 Ours + J3 SiF visible 조각 0/3 | tmp/gpuq/logs_mstru_s42_invj3_0.out · done/mstru_s42_invj3_0 | 11-15 21:52 |
| q_mstru_s42_invj3_1 (gpuq, GPU 1) | TRUMANS ms s42 Ours + J3 SiF visible 조각 1/3 | tmp/gpuq/logs_mstru_s42_invj3_1.out · done/mstru_s42_invj3_1 | 11-15 21:52 |
| q_mspost_rc_s42_steer0 (gpuq, GPU 3) | mspost rc s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer0.out · done/mspost_rc_s42_steer0 | 11-15 21:52 |
| q_mspost_rc_s42_steer1 (gpuq, GPU 3) | mspost rc s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer1.out · done/mspost_rc_s42_steer1 | 11-15 21:52 |
| q_mspost_rc_s42_steer2 (gpuq, GPU 3) | mspost rc s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer2.out · done/mspost_rc_s42_steer2 | 11-15 21:52 |
| q_mspost_rc_s42_steer3 (gpuq, GPU 3) | mspost rc s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s42_steer3.out · done/mspost_rc_s42_steer3 | 11-15 21:52 |
| q_mspost_rc_s0_steer0 (gpuq, GPU 3) | mspost rc s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer0.out · done/mspost_rc_s0_steer0 | 11-15 21:52 |
| q_mstru_s0_table_fast (gpuq, GPU 0) | TRUMANS ms s0 표 (SiF 제외 먼저) | tmp/gpuq/logs_mstru_s0_table_fast.out · done/mstru_s0_table_fast | 11-15 21:54 |
| q_mspost_rc_s42_steerfin (gpuq, GPU 0) | mspost rc s42 steer fullfin | tmp/gpuq/logs_mspost_rc_s42_steerfin.out · done/mspost_rc_s42_steerfin | 11-15 21:54 |
| q_mspost_rc_s0_steer1 (gpuq, GPU 0) | mspost rc s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer1.out · done/mspost_rc_s0_steer1 | 11-15 21:54 |
| q_mspost_rc_s0_steer2 (gpuq, GPU 0) | mspost rc s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer2.out · done/mspost_rc_s0_steer2 | 11-15 21:54 |
| q_mspost_rc_s0_steer3 (gpuq, GPU 0) | mspost rc s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s0_steer3.out · done/mspost_rc_s0_steer3 | 11-15 21:54 |
| q_mspost_rc_s1_steer0 (gpuq, GPU 0) | mspost rc s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer0.out · done/mspost_rc_s1_steer0 | 11-15 21:54 |
| q_mspost_rc_s1_steer1 (gpuq, GPU 0) | mspost rc s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer1.out · done/mspost_rc_s1_steer1 | 11-15 21:54 |
| q_mspost_rc_s1_steer2 (gpuq, GPU 0) | mspost rc s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer2.out · done/mspost_rc_s1_steer2 | 11-15 21:54 |
| q_mspost_rc_s0_steerfin (gpuq, GPU 3) | mspost rc s0 steer fullfin | tmp/gpuq/logs_mspost_rc_s0_steerfin.out · done/mspost_rc_s0_steerfin | 11-15 21:56 |
| q_mspost_rc_s1_steer3 (gpuq, GPU 3) | mspost rc s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rc_s1_steer3.out · done/mspost_rc_s1_steer3 | 11-15 21:56 |
| q_mspost_cs_s42_steer0 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer0.out · done/mspost_cs_s42_steer0 | 11-15 21:56 |
| q_mspost_cs_s42_steer1 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer1.out · done/mspost_cs_s42_steer1 | 11-15 21:56 |
| q_mspost_cs_s42_steer2 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer2.out · done/mspost_cs_s42_steer2 | 11-15 21:56 |
| q_mspost_cs_s42_steer3 (gpuq, GPU 3) | mspost cs s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s42_steer3.out · done/mspost_cs_s42_steer3 | 11-15 21:56 |
| q_mspost_cs_s0_steer0 (gpuq, GPU 3) | mspost cs s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer0.out · done/mspost_cs_s0_steer0 | 11-15 21:56 |
| q_mspost_cs_s0_steer1 (gpuq, GPU 3) | mspost cs s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer1.out · done/mspost_cs_s0_steer1 | 11-15 21:56 |
| q_mspost_rc_s1_steerfin (gpuq, GPU 3) | mspost rc s1 steer fullfin | tmp/gpuq/logs_mspost_rc_s1_steerfin.out · done/mspost_rc_s1_steerfin | 11-15 21:59 |
| q_mspost_cs_s0_steer2 (gpuq, GPU 3) | mspost cs s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer2.out · done/mspost_cs_s0_steer2 | 11-15 21:59 |
| q_mspost_cs_s0_steer3 (gpuq, GPU 3) | mspost cs s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s0_steer3.out · done/mspost_cs_s0_steer3 | 11-15 21:59 |
| q_mspost_cs_s1_steer0 (gpuq, GPU 3) | mspost cs s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer0.out · done/mspost_cs_s1_steer0 | 11-15 21:59 |
| q_mspost_cs_s1_steer1 (gpuq, GPU 3) | mspost cs s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer1.out · done/mspost_cs_s1_steer1 | 11-15 21:59 |
| q_mspost_cs_s1_steer2 (gpuq, GPU 3) | mspost cs s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer2.out · done/mspost_cs_s1_steer2 | 11-15 21:59 |
| q_mspost_cs_s1_steer3 (gpuq, GPU 3) | mspost cs s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_cs_s1_steer3.out · done/mspost_cs_s1_steer3 | 11-15 21:59 |
| q_mstru_s42_clatr_j3 (gpuq, GPU 0) | TRUMANS ms s42 j3 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s42_clatr_j3.out · done/mstru_s42_clatr_j3 | 11-15 22:03 |
| q_mspost_cs_s0_steerfin (gpuq, GPU 3) | mspost cs s0 steer fullfin | tmp/gpuq/logs_mspost_cs_s0_steerfin.out · done/mspost_cs_s0_steerfin | 11-15 22:03 |
| q_mstru_s0_clatr_et_rel (gpuq, GPU 0) | TRUMANS ms s0 et_rel CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_et_rel.out · done/mstru_s0_clatr_et_rel | 11-15 22:05 |
| q_mstru_s0_clatr_et_ss300 (gpuq, GPU 0) | TRUMANS ms s0 et_ss300 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_et_ss300.out · done/mstru_s0_clatr_et_ss300 | 11-15 22:05 |
| q_mspost_cs_s42_steerfin (gpuq, GPU 3) | mspost cs s42 steer fullfin | tmp/gpuq/logs_mspost_cs_s42_steerfin.out · done/mspost_cs_s42_steerfin | 11-15 22:05 |
| q_mspost_cs_s1_steerfin (gpuq, GPU 3) | mspost cs s1 steer fullfin | tmp/gpuq/logs_mspost_cs_s1_steerfin.out · done/mspost_cs_s1_steerfin | 11-15 22:05 |
| q_ms5tru_gd_rel_s42_infer_score (gpuq, GPU 2) | ms5 tru gd_rel s42 추론+채점 | tmp/gpuq/logs_ms5tru_gd_rel_s42_infer_score.out · done/ms5tru_gd_rel_s42_infer_score | 11-15 22:07 |
| q_mstru_s0_clatr_gd_rel (gpuq, GPU 0) | TRUMANS ms s0 gd_rel CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_gd_rel.out · done/mstru_s0_clatr_gd_rel | 11-15 22:07 |
| q_mstru_s0_clatr_gdv54 (gpuq, GPU 0) | TRUMANS ms s0 gdv54 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_gdv54.out · done/mstru_s0_clatr_gdv54 | 11-15 22:07 |
| q_mstru_s0_clatr_j3 (gpuq, GPU 0) | TRUMANS ms s0 j3 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_j3.out · done/mstru_s0_clatr_j3 | 11-15 22:07 |
| q_mstru_s42_clatr_j3 (gpuq, GPU 2) | TRUMANS ms s42 j3 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s42_clatr_j3.out · done/mstru_s42_clatr_j3 | 11-15 22:11 |
| q_mstru_s0_clatr_et_rel (gpuq, GPU 0) | TRUMANS ms s0 et_rel CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_et_rel.out · done/mstru_s0_clatr_et_rel | 11-15 22:15 |
| q_mstru_s0_clatr_et_ss300 (gpuq, GPU 0) | TRUMANS ms s0 et_ss300 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_et_ss300.out · done/mstru_s0_clatr_et_ss300 | 11-15 22:17 |
| q_ms5tru_gd_rel_s1_infer_score (gpuq, GPU 0) | ms5 tru gd_rel s1 추론+채점 | tmp/gpuq/logs_ms5tru_gd_rel_s1_infer_score.out · done/ms5tru_gd_rel_s1_infer_score | 11-15 22:28 |
| q_mstru_s1_clatr_j3 (gpuq, GPU 0) | TRUMANS ms s1 j3 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s1_clatr_j3.out · done/mstru_s1_clatr_j3 | 11-15 22:28 |
| q_mstru_s42_invj3_2 (gpuq, GPU 0) | TRUMANS ms s42 Ours + J3 SiF visible 조각 2/3 | tmp/gpuq/logs_mstru_s42_invj3_2.out · done/mstru_s42_invj3_2 | 11-15 22:28 |
| q_ms5tru_gd_rel_s42_inv0 (gpuq, GPU 2) | ms5 tru gd_rel s42 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_gd_rel_s42_inv0.out · done/ms5tru_gd_rel_s42_inv0 | 11-15 22:30 |
| q_ms5tru_gd_rel_s42_inv1 (gpuq, GPU 2) | ms5 tru gd_rel s42 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_gd_rel_s42_inv1.out · done/ms5tru_gd_rel_s42_inv1 | 11-15 22:30 |
| q_mstru_s0_inv0 (gpuq, GPU 2) | TRUMANS ms s0 steer 후 SiF visible (et_rel,et_ss300,gd_rel,gdv54) 조각 0/3 | tmp/gpuq/logs_mstru_s0_inv0.out · done/mstru_s0_inv0 | 11-15 22:32 |
| q_mstru_s0_inv1 (gpuq, GPU 2) | TRUMANS ms s0 steer 후 SiF visible (et_rel,et_ss300,gd_rel,gdv54) 조각 1/3 | tmp/gpuq/logs_mstru_s0_inv1.out · done/mstru_s0_inv1 | 11-15 22:32 |
| q_mstru_s0_inv2 (gpuq, GPU 2) | TRUMANS ms s0 steer 후 SiF visible (et_rel,et_ss300,gd_rel,gdv54) 조각 2/3 | tmp/gpuq/logs_mstru_s0_inv2.out · done/mstru_s0_inv2 | 11-15 22:32 |
| q_mspost_tru_divpos_early (gpuq, GPU 1) | [11-15 사용자 APD 먼저] TRUMANS APD — GenDoP release 전량 직후, VLM+fitting 없이 | tmp/gpuq/logs_mspost_tru_divpos_early.out · done/mspost_tru_divpos_early | 11-15 22:42 |
| q_mspost_tru_s42_steerfin (gpuq, GPU 1) | mspost TRUMANS s42 steer fullfin | tmp/gpuq/logs_mspost_tru_s42_steerfin.out · done/mspost_tru_s42_steerfin | 11-15 22:44 |
| q_mstru_s0_table_fast (gpuq, GPU 1) | TRUMANS ms s0 표 (SiF 제외 먼저) | tmp/gpuq/logs_mstru_s0_table_fast.out · done/mstru_s0_table_fast | 11-15 22:44 |
| q_mstru_s42_score_et_rel (gpuq, GPU 1) | TRUMANS ms s42 et_rel 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s42_score_et_rel.out · done/mstru_s42_score_et_rel | 11-15 22:46 |
| q_mstru_s42_clatr_et_rel (gpuq, GPU 0) | TRUMANS ms s42 et_rel CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s42_clatr_et_rel.out · done/mstru_s42_clatr_et_rel | 11-15 22:46 |
| q_mstru_s42_score_et_ss300 (gpuq, GPU 0) | TRUMANS ms s42 et_ss300 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s42_score_et_ss300.out · done/mstru_s42_score_et_ss300 | 11-15 22:48 |
| q_mstru_s42_clatr_et_ss300 (gpuq, GPU 0) | TRUMANS ms s42 et_ss300 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s42_clatr_et_ss300.out · done/mstru_s42_clatr_et_ss300 | 11-15 22:48 |
| q_r1002_trums_bank_6 (gpuq, GPU 1) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 6/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_6.out · done/r1002_trums_bank_6 | 11-15 22:55 |
| q_mspost_tru_s1_steerfin (gpuq, GPU 0) | mspost TRUMANS s1 steer fullfin | tmp/gpuq/logs_mspost_tru_s1_steerfin.out · done/mspost_tru_s1_steerfin | 11-15 22:57 |
| q_mstru_s42_score_gd_rel (gpuq, GPU 0) | TRUMANS ms s42 gd_rel 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s42_score_gd_rel.out · done/mstru_s42_score_gd_rel | 11-15 22:57 |
| q_r1002_trums_bank_7 (gpuq, GPU 0) | [11-15] TRUMANS VLM+fitting multi-seed 새 fit 1150 조합 bank shard 7/8 (이전 세대와 겹침 0) | tmp/gpuq/logs_r1002_trums_bank_7.out · done/r1002_trums_bank_7 | 11-15 23:05 |
| q_mstru_s42_clatr_gd_rel (gpuq, GPU 3) | TRUMANS ms s42 gd_rel CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s42_clatr_gd_rel.out · done/mstru_s42_clatr_gd_rel | 11-15 23:05 |
| q_mstru_s42_score_gdv54 (gpuq, GPU 0) | TRUMANS ms s42 gdv54 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s42_score_gdv54.out · done/mstru_s42_score_gdv54 | 11-15 23:09 |
| q_mstru_s42_clatr_gdv54 (gpuq, GPU 0) | TRUMANS ms s42 gdv54 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s42_clatr_gdv54.out · done/mstru_s42_clatr_gdv54 | 11-15 23:11 |
| q_mstru_s1_score_et_rel (gpuq, GPU 1) | TRUMANS ms s1 et_rel 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s1_score_et_rel.out · done/mstru_s1_score_et_rel | 11-15 23:13 |
| q_mstru_s1_clatr_et_rel (gpuq, GPU 1) | TRUMANS ms s1 et_rel CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s1_clatr_et_rel.out · done/mstru_s1_clatr_et_rel | 11-15 23:13 |
| q_mstru_s1_score_et_ss300 (gpuq, GPU 1) | TRUMANS ms s1 et_ss300 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s1_score_et_ss300.out · done/mstru_s1_score_et_ss300 | 11-15 23:15 |
| q_mstru_s1_clatr_et_ss300 (gpuq, GPU 1) | TRUMANS ms s1 et_ss300 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s1_clatr_et_ss300.out · done/mstru_s1_clatr_et_ss300 | 11-15 23:15 |
| q_mstru_s1_score_gd_rel (gpuq, GPU 1) | TRUMANS ms s1 gd_rel 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s1_score_gd_rel.out · done/mstru_s1_score_gd_rel | 11-15 23:17 |
| q_mstru_s1_clatr_gd_rel (gpuq, GPU 0) | TRUMANS ms s1 gd_rel CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s1_clatr_gd_rel.out · done/mstru_s1_clatr_gd_rel | 11-15 23:21 |
| q_mstru_s1_score_gdv54 (gpuq, GPU 1) | TRUMANS ms s1 gdv54 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s1_score_gdv54.out · done/mstru_s1_score_gdv54 | 11-15 23:23 |
| q_mstru_s1_clatr_gdv54 (gpuq, GPU 1) | TRUMANS ms s1 gdv54 CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s1_clatr_gdv54.out · done/mstru_s1_clatr_gdv54 | 11-15 23:25 |
| q_mstru_s42_mesh_et_rel (gpuq, GPU 0) | TRUMANS ms s42 et_rel mesh SiF | tmp/gpuq/logs_mstru_s42_mesh_et_rel.out · done/mstru_s42_mesh_et_rel | 11-15 23:25 |
| q_mstru_s42_mesh_et_ss300 (gpuq, GPU 3) | TRUMANS ms s42 et_ss300 mesh SiF | tmp/gpuq/logs_mstru_s42_mesh_et_ss300.out · done/mstru_s42_mesh_et_ss300 | 11-15 23:25 |
| q_mstru_s42_mesh_gd_rel (gpuq, GPU 0) | TRUMANS ms s42 gd_rel mesh SiF | tmp/gpuq/logs_mstru_s42_mesh_gd_rel.out · done/mstru_s42_mesh_gd_rel | 11-15 23:25 |
| q_mstru_s42_mesh_gdv54 (gpuq, GPU 2) | TRUMANS ms s42 gdv54 mesh SiF | tmp/gpuq/logs_mstru_s42_mesh_gdv54.out · done/mstru_s42_mesh_gdv54 | 11-15 23:30 |
| q_mstru_s1_mesh_et_rel (gpuq, GPU 2) | TRUMANS ms s1 et_rel mesh SiF | tmp/gpuq/logs_mstru_s1_mesh_et_rel.out · done/mstru_s1_mesh_et_rel | 11-15 23:30 |
| q_mstru_s1_mesh_et_ss300 (gpuq, GPU 2) | TRUMANS ms s1 et_ss300 mesh SiF | tmp/gpuq/logs_mstru_s1_mesh_et_ss300.out · done/mstru_s1_mesh_et_ss300 | 11-15 23:30 |
| q_mstru_s1_mesh_gd_rel (gpuq, GPU 2) | TRUMANS ms s1 gd_rel mesh SiF | tmp/gpuq/logs_mstru_s1_mesh_gd_rel.out · done/mstru_s1_mesh_gd_rel | 11-15 23:30 |
| q_mstru_s1_mesh_gdv54 (gpuq, GPU 2) | TRUMANS ms s1 gdv54 mesh SiF | tmp/gpuq/logs_mstru_s1_mesh_gdv54.out · done/mstru_s1_mesh_gdv54 | 11-15 23:30 |
| q_ms5tru_gd_rel_s1_inv0 (gpuq, GPU 2) | ms5 tru gd_rel s1 SiF visible 조각 0/2 | tmp/gpuq/logs_ms5tru_gd_rel_s1_inv0.out · done/ms5tru_gd_rel_s1_inv0 | 11-15 23:30 |
| q_ms5tru_gd_rel_s1_inv1 (gpuq, GPU 2) | ms5 tru gd_rel s1 SiF visible 조각 1/2 | tmp/gpuq/logs_ms5tru_gd_rel_s1_inv1.out · done/ms5tru_gd_rel_s1_inv1 | 11-15 23:32 |
| q_mstru_s42_inv0 (gpuq, GPU 0) | TRUMANS ms s42 steer 후 SiF visible (et_rel,et_ss300,gd_rel,gdv54) 조각 0/3 | tmp/gpuq/logs_mstru_s42_inv0.out · done/mstru_s42_inv0 | 11-15 23:32 |
| q_mstru_s42_inv1 (gpuq, GPU 0) | TRUMANS ms s42 steer 후 SiF visible (et_rel,et_ss300,gd_rel,gdv54) 조각 1/3 | tmp/gpuq/logs_mstru_s42_inv1.out · done/mstru_s42_inv1 | 11-15 23:32 |
| q_mstru_s42_inv2 (gpuq, GPU 1) | TRUMANS ms s42 steer 후 SiF visible (et_rel,et_ss300,gd_rel,gdv54) 조각 2/3 | tmp/gpuq/logs_mstru_s42_inv2.out · done/mstru_s42_inv2 | 11-15 23:32 |
| q_mstru_s0_invj3_0 (gpuq, GPU 2) | TRUMANS ms s0 Ours + J3 SiF visible 조각 0/3 | tmp/gpuq/logs_mstru_s0_invj3_0.out · done/mstru_s0_invj3_0 | 11-15 23:34 |
| q_mstru_s0_invj3_1 (gpuq, GPU 2) | TRUMANS ms s0 Ours + J3 SiF visible 조각 1/3 | tmp/gpuq/logs_mstru_s0_invj3_1.out · done/mstru_s0_invj3_1 | 11-15 23:50 |
| q_mstru_s0_invj3_2 (gpuq, GPU 1) | TRUMANS ms s0 Ours + J3 SiF visible 조각 2/3 | tmp/gpuq/logs_mstru_s0_invj3_2.out · done/mstru_s0_invj3_2 | 11-15 23:52 |
| viser (screen) | 릭샤 token ablation (text s6 · +visual s42 · +subject s1 · main s192) viser, 포트 8091 | tmp/run_main/viser.log | 11-15 23:5x |
| q_mstru_s1_table_fast (gpuq, GPU 3) | TRUMANS ms s1 표 (SiF 제외 먼저) | tmp/gpuq/logs_mstru_s1_table_fast.out · done/mstru_s1_table_fast | 11-15 23:59 |
| q_mstru_s42_table_fast (gpuq, GPU 3) | TRUMANS ms s42 표 (SiF 제외 먼저) | tmp/gpuq/logs_mstru_s42_table_fast.out · done/mstru_s42_table_fast | 11-16 00:05 |
| q_mstru_s1_inv0 (gpuq, GPU 1) | TRUMANS ms s1 steer 후 SiF visible (et_rel,et_ss300,gd_rel,gdv54) 조각 0/3 | tmp/gpuq/logs_mstru_s1_inv0.out · done/mstru_s1_inv0 | 11-16 00:30 |
| q_mstru_s1_inv1 (gpuq, GPU 0) | TRUMANS ms s1 steer 후 SiF visible (et_rel,et_ss300,gd_rel,gdv54) 조각 1/3 | tmp/gpuq/logs_mstru_s1_inv1.out · done/mstru_s1_inv1 | 11-16 00:32 |
| q_mstru_s1_inv2 (gpuq, GPU 0) | TRUMANS ms s1 steer 후 SiF visible (et_rel,et_ss300,gd_rel,gdv54) 조각 2/3 | tmp/gpuq/logs_mstru_s1_inv2.out · done/mstru_s1_inv2 | 11-16 00:34 |
| q_mspost_v6_table (gpuq, GPU 3) | mspost v6 표 (mean ± std) | tmp/gpuq/logs_mspost_v6_table.out · done/mspost_v6_table | 11-16 00:38 |
| q_mstru_s1_invj3_0 (gpuq, GPU 2) | TRUMANS ms s1 Ours + J3 SiF visible 조각 0/3 | tmp/gpuq/logs_mstru_s1_invj3_0.out · done/mstru_s1_invj3_0 | 11-16 00:42 |
| q_mstru_s1_invj3_1 (gpuq, GPU 2) | TRUMANS ms s1 Ours + J3 SiF visible 조각 1/3 | tmp/gpuq/logs_mstru_s1_invj3_1.out · done/mstru_s1_invj3_1 | 11-16 00:42 |
| q_mstru_s1_invj3_2 (gpuq, GPU 1) | TRUMANS ms s1 Ours + J3 SiF visible 조각 2/3 | tmp/gpuq/logs_mstru_s1_invj3_2.out · done/mstru_s1_invj3_2 | 11-16 00:52 |
| q_ms5tru_invall_3 (gpuq, GPU 1) | TRUMANS SiF visible 모든 arm·seed, 영상 조각 3/8 (점군 영상당 한 번) | tmp/gpuq/logs_ms5tru_invall_3.out · done/ms5tru_invall_3 | 11-16 00:52 |
| q_ms5tru_invall_4 (gpuq, GPU 1) | TRUMANS SiF visible 모든 arm·seed, 영상 조각 4/8 (점군 영상당 한 번) | tmp/gpuq/logs_ms5tru_invall_4.out · done/ms5tru_invall_4 | 11-16 00:52 |
| q_ms5tru_invall_5 (gpuq, GPU 0) | TRUMANS SiF visible 모든 arm·seed, 영상 조각 5/8 (점군 영상당 한 번) | tmp/gpuq/logs_ms5tru_invall_5.out · done/ms5tru_invall_5 | 11-16 00:54 |
| q_ms5tru_invall_6 (gpuq, GPU 0) | TRUMANS SiF visible 모든 arm·seed, 영상 조각 6/8 (점군 영상당 한 번) | tmp/gpuq/logs_ms5tru_invall_6.out · done/ms5tru_invall_6 | 11-16 00:54 |
| q_ms5tru_invall_7 (gpuq, GPU 0) | TRUMANS SiF visible 모든 arm·seed, 영상 조각 7/8 (점군 영상당 한 번) | tmp/gpuq/logs_ms5tru_invall_7.out · done/ms5tru_invall_7 | 11-16 00:54 |
| q_mspost_v6_s42_post (gpuq, GPU 2) | mspost v6 s42: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s42_post.out · done/mspost_v6_s42_post | 11-16 01:05 |
| q_mspost_v6_s0_post (gpuq, GPU 2) | mspost v6 s0: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s0_post.out · done/mspost_v6_s0_post | 11-16 01:05 |
| q_r1002_trums_llmfit_s42 (gpuq, GPU 3) | [11-15] TRUMANS VLM+fitting s42 llmfit (CPU, 재사용 + 새 세대) | tmp/gpuq/logs_r1002_trums_llmfit_s42.out · done/r1002_trums_llmfit_s42 | 11-16 01:09 |
| q_r1002_trums_llmfit_s0 (gpuq, GPU 3) | [11-15] TRUMANS VLM+fitting s0 llmfit (CPU, 재사용 + 새 세대) | tmp/gpuq/logs_r1002_trums_llmfit_s0.out · done/r1002_trums_llmfit_s0 | 11-16 01:09 |
| q_r1002_trums_llmfit_s1 (gpuq, GPU 3) | [11-15] TRUMANS VLM+fitting s1 llmfit (CPU, 재사용 + 새 세대) | tmp/gpuq/logs_r1002_trums_llmfit_s1.out · done/r1002_trums_llmfit_s1 | 11-16 01:09 |
| q_mspost_tru_divpos_all (gpuq, GPU 3) | [11-15] TRUMANS 카메라 공간 APD 7 arm (GenDoP release 전량 · VLM+fitting 포함) | tmp/gpuq/logs_mspost_tru_divpos_all.out · done/mspost_tru_divpos_all | 11-16 01:11 |
| q_mspost_tru_s42_vsteer0 (gpuq, GPU 3) | [11-15] TRUMANS s42 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s42_vsteer0.out · done/mspost_tru_s42_vsteer0 | 11-16 01:11 |
| q_mspost_tru_s42_vsteer1 (gpuq, GPU 3) | [11-15] TRUMANS s42 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s42_vsteer1.out · done/mspost_tru_s42_vsteer1 | 11-16 01:11 |
| q_mspost_tru_s42_vsteer2 (gpuq, GPU 3) | [11-15] TRUMANS s42 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s42_vsteer2.out · done/mspost_tru_s42_vsteer2 | 11-16 01:11 |
| q_mspost_tru_s42_vsteer3 (gpuq, GPU 3) | [11-15] TRUMANS s42 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s42_vsteer3.out · done/mspost_tru_s42_vsteer3 | 11-16 01:11 |
| q_mspost_tru_s42_vsteer4 (gpuq, GPU 3) | [11-15] TRUMANS s42 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s42_vsteer4.out · done/mspost_tru_s42_vsteer4 | 11-16 01:11 |
| q_mspost_tru_s42_vsteer5 (gpuq, GPU 3) | [11-15] TRUMANS s42 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s42_vsteer5.out · done/mspost_tru_s42_vsteer5 | 11-16 01:11 |
| q_mspost_tru_s0_vsteer0 (gpuq, GPU 3) | [11-15] TRUMANS s0 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s0_vsteer0.out · done/mspost_tru_s0_vsteer0 | 11-16 01:11 |
| q_mspost_tru_s0_vsteer1 (gpuq, GPU 3) | [11-15] TRUMANS s0 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s0_vsteer1.out · done/mspost_tru_s0_vsteer1 | 11-16 01:13 |
| q_mspost_tru_s0_vsteer2 (gpuq, GPU 3) | [11-15] TRUMANS s0 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s0_vsteer2.out · done/mspost_tru_s0_vsteer2 | 11-16 01:13 |
| q_mspost_tru_s0_vsteer3 (gpuq, GPU 3) | [11-15] TRUMANS s0 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s0_vsteer3.out · done/mspost_tru_s0_vsteer3 | 11-16 01:13 |
| q_mspost_tru_s0_vsteer4 (gpuq, GPU 3) | [11-15] TRUMANS s0 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s0_vsteer4.out · done/mspost_tru_s0_vsteer4 | 11-16 01:13 |
| q_mspost_tru_s0_vsteer5 (gpuq, GPU 3) | [11-15] TRUMANS s0 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s0_vsteer5.out · done/mspost_tru_s0_vsteer5 | 11-16 01:13 |
| q_mspost_tru_s1_vsteer0 (gpuq, GPU 3) | [11-15] TRUMANS s1 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s1_vsteer0.out · done/mspost_tru_s1_vsteer0 | 11-16 01:13 |
| q_mspost_tru_s1_vsteer1 (gpuq, GPU 3) | [11-15] TRUMANS s1 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s1_vsteer1.out · done/mspost_tru_s1_vsteer1 | 11-16 01:13 |
| q_mspost_tru_s1_vsteer2 (gpuq, GPU 3) | [11-15] TRUMANS s1 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s1_vsteer2.out · done/mspost_tru_s1_vsteer2 | 11-16 01:13 |
| q_mspost_tru_s1_vsteer3 (gpuq, GPU 0) | [11-15] TRUMANS s1 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s1_vsteer3.out · done/mspost_tru_s1_vsteer3 | 11-16 01:15 |
| q_mspost_tru_s1_vsteer4 (gpuq, GPU 0) | [11-15] TRUMANS s1 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s1_vsteer4.out · done/mspost_tru_s1_vsteer4 | 11-16 01:15 |
| q_mspost_tru_s1_vsteer5 (gpuq, GPU 0) | [11-15] TRUMANS s1 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s1_vsteer5.out · done/mspost_tru_s1_vsteer5 | 11-16 01:15 |
| q_mspost_tru_s42_vsteerfin (gpuq, GPU 3) | [11-15] TRUMANS s42 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s42_vsteerfin.out · done/mspost_tru_s42_vsteerfin | 11-16 01:17 |
| q_mspost_tru_s0_vsteerfin (gpuq, GPU 3) | [11-15] TRUMANS s0 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s0_vsteerfin.out · done/mspost_tru_s0_vsteerfin | 11-16 01:19 |
| q_mspost_tru_s1_vsteerfin (gpuq, GPU 3) | [11-15] TRUMANS s1 VLM+fitting 만 steer (나머지 4 arm 먼저 끝낸 뒤 따로) | tmp/gpuq/logs_mspost_tru_s1_vsteerfin.out · done/mspost_tru_s1_vsteerfin | 11-16 01:21 |
| q_mspost_v6_s1_post (gpuq, GPU 2) | mspost v6 s1: steer (C25x4) · J3 후 지표 — 바뀐 세그만 채점 + 병합 (pre 채점·J3 이 찰 때까지 job 안에서 기다림) | tmp/gpuq/logs_mspost_v6_s1_post.out · done/mspost_v6_s1_post | 11-16 01:25 |
| q_mstru_s42_score_vlmfit (gpuq, GPU 1) | TRUMANS ms s42 vlmfit 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s42_score_vlmfit.out · done/mstru_s42_score_vlmfit | 11-16 01:31 |
| q_mstru_s42_clatr_vlmfit (gpuq, GPU 1) | TRUMANS ms s42 vlmfit CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s42_clatr_vlmfit.out · done/mstru_s42_clatr_vlmfit | 11-16 01:40 |
| q_mstru_s0_score_vlmfit (gpuq, GPU 2) | TRUMANS ms s0 vlmfit 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s0_score_vlmfit.out · done/mstru_s0_score_vlmfit | 11-16 01:46 |
| q_mstru_s0_clatr_vlmfit (gpuq, GPU 2) | TRUMANS ms s0 vlmfit CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s0_clatr_vlmfit.out · done/mstru_s0_clatr_vlmfit | 11-16 01:52 |
| q_mstru_s1_score_vlmfit (gpuq, GPU 2) | TRUMANS ms s1 vlmfit 충돌·traj (r878) · box SiF | tmp/gpuq/logs_mstru_s1_score_vlmfit.out · done/mstru_s1_score_vlmfit | 11-16 01:52 |
| q_mstru_s1_clatr_vlmfit (gpuq, GPU 2) | TRUMANS ms s1 vlmfit CLaTr·FD·F1 (ptworld) · CLaTr-Tag | tmp/gpuq/logs_mstru_s1_clatr_vlmfit.out · done/mstru_s1_clatr_vlmfit | 11-16 01:54 |
| q_mstru_s42_mesh_vlmfit (gpuq, GPU 2) | TRUMANS ms s42 vlmfit mesh SiF | tmp/gpuq/logs_mstru_s42_mesh_vlmfit.out · done/mstru_s42_mesh_vlmfit | 11-16 01:54 |
| q_mstru_s0_mesh_vlmfit (gpuq, GPU 2) | TRUMANS ms s0 vlmfit mesh SiF | tmp/gpuq/logs_mstru_s0_mesh_vlmfit.out · done/mstru_s0_mesh_vlmfit | 11-16 01:54 |
| q_mstru_s1_mesh_vlmfit (gpuq, GPU 2) | TRUMANS ms s1 vlmfit mesh SiF | tmp/gpuq/logs_mstru_s1_mesh_vlmfit.out · done/mstru_s1_mesh_vlmfit | 11-16 01:54 |
| ms-watch (bg bash) | multi-seed 표 감시: mspost/mstru/ms5/r1002 job 실패 또는 표 완성 (v6_table · mstru_s*_table · rc/cs table) 시 깨움 | tmp/gpuq/done | 11-16 01:5x |
| q_mspost_rc_s0_j3 (gpuq, GPU 2) | mspost rc s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rc_s0_j3.out · done/mspost_rc_s0_j3 | 11-16 02:13 |
| q_mspost_rc_s1_j3 (gpuq, GPU 2) | mspost rc s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rc_s1_j3.out · done/mspost_rc_s1_j3 | 11-16 02:15 |
| q_mspost_rc_s1_j3 (gpuq, GPU 2) | mspost rc s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rc_s1_j3.out · done/mspost_rc_s1_j3 | 11-16 02:34 |
| q_mspost_cs_s0_j3 (gpuq, GPU 2) | mspost cs s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s0_j3.out · done/mspost_cs_s0_j3 | 11-16 02:52 |
| q_mspost_cs_s1_j3 (gpuq, GPU 2) | mspost cs s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_cs_s1_j3.out · done/mspost_cs_s1_j3 | 11-16 03:13 |
| q_mstru_s42_invv0 (gpuq, GPU 2) | TRUMANS ms s42 steer 후 SiF visible (vlmfit) 조각 0/3 | tmp/gpuq/logs_mstru_s42_invv0.out · done/mstru_s42_invv0 | 11-16 03:13 |
| q_mstru_s42_invv1 (gpuq, GPU 1) | TRUMANS ms s42 steer 후 SiF visible (vlmfit) 조각 1/3 | tmp/gpuq/logs_mstru_s42_invv1.out · done/mstru_s42_invv1 | 11-16 03:13 |
| q_mstru_s42_invv2 (gpuq, GPU 2) | TRUMANS ms s42 steer 후 SiF visible (vlmfit) 조각 2/3 | tmp/gpuq/logs_mstru_s42_invv2.out · done/mstru_s42_invv2 | 11-16 03:15 |
| q_mstru_s42_table (gpuq, GPU 1) | TRUMANS ms s42 표 (전부) | tmp/gpuq/logs_mstru_s42_table.out · done/mstru_s42_table | 11-16 03:17 |
| q_mstru_s0_invv0 (gpuq, GPU 1) | TRUMANS ms s0 steer 후 SiF visible (vlmfit) 조각 0/3 | tmp/gpuq/logs_mstru_s0_invv0.out · done/mstru_s0_invv0 | 11-16 03:17 |
| q_mstru_s0_invv1 (gpuq, GPU 1) | TRUMANS ms s0 steer 후 SiF visible (vlmfit) 조각 1/3 | tmp/gpuq/logs_mstru_s0_invv1.out · done/mstru_s0_invv1 | 11-16 03:21 |
| q_mstru_s0_invv2 (gpuq, GPU 1) | TRUMANS ms s0 steer 후 SiF visible (vlmfit) 조각 2/3 | tmp/gpuq/logs_mstru_s0_invv2.out · done/mstru_s0_invv2 | 11-16 03:25 |
| q_mspost_v6_table (gpuq, GPU 3) | mspost v6 표 (mean ± std) | tmp/gpuq/logs_mspost_v6_table.out · done/mspost_v6_table | 11-16 03:27 |
| q_mstru_s0_table (gpuq, GPU 1) | TRUMANS ms s0 표 (전부) | tmp/gpuq/logs_mstru_s0_table.out · done/mstru_s0_table | 11-16 03:29 |
| q_mstru_s1_invv0 (gpuq, GPU 1) | TRUMANS ms s1 steer 후 SiF visible (vlmfit) 조각 0/3 | tmp/gpuq/logs_mstru_s1_invv0.out · done/mstru_s1_invv0 | 11-16 03:29 |
| q_mstru_s1_invv1 (gpuq, GPU 2) | TRUMANS ms s1 steer 후 SiF visible (vlmfit) 조각 1/3 | tmp/gpuq/logs_mstru_s1_invv1.out · done/mstru_s1_invv1 | 11-16 03:33 |
| q_mstru_s1_invv2 (gpuq, GPU 2) | TRUMANS ms s1 steer 후 SiF visible (vlmfit) 조각 2/3 | tmp/gpuq/logs_mstru_s1_invv2.out · done/mstru_s1_invv2 | 11-16 03:33 |
| q_mstru_s1_table (gpuq, GPU 2) | TRUMANS ms s1 표 (전부) | tmp/gpuq/logs_mstru_s1_table.out · done/mstru_s1_table | 11-16 03:35 |
| q_ds_held_f50_last (gpuq, GPU 2) | datascale held-out 512 · frac50 last.pth (추론 + CLaTr 샘플·평균) | tmp/gpuq/logs_ds_held_f50_last.out · done/ds_held_f50_last | 11-16 03:35 |
| q_mspost_rc_s42_post (gpuq, GPU 2) | mspost rc s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rc_s42_post.out · done/mspost_rc_s42_post | 11-16 03:35 |
| q_mspost_rc_s0_post (gpuq, GPU 1) | mspost rc s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rc_s0_post.out · done/mspost_rc_s0_post | 11-16 03:35 |
| q_mspost_rc_s1_post (gpuq, GPU 2) | mspost rc s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rc_s1_post.out · done/mspost_rc_s1_post | 11-16 03:35 |
| q_mstru_agg (gpuq, GPU 1) | [11-16] TRUMANS multi-seed steer 후 3 seed 평균 ± std 표 | tmp/gpuq/logs_mstru_agg.out · done/mstru_agg | 11-16 03:38 |
| q_ds_select (gpuq, GPU 3) | datascale held-out FD 최저 ckpt 선택 | tmp/gpuq/logs_ds_select.out · done/ds_select | 11-16 03:44 |
| q_mstru_s42_invvf_0 (gpuq, GPU 2) | TRUMANS ms s42 VLM+fitting steer 후 SiF visible (oc 전체) 조각 0/3 | tmp/gpuq/logs_mstru_s42_invvf_0.out · done/mstru_s42_invvf_0 | 11-16 03:58 |
| q_mstru_s42_invvf_1 (gpuq, GPU 2) | TRUMANS ms s42 VLM+fitting steer 후 SiF visible (oc 전체) 조각 1/3 | tmp/gpuq/logs_mstru_s42_invvf_1.out · done/mstru_s42_invvf_1 | 11-16 03:58 |
| q_mstru_s42_invvf_2 (gpuq, GPU 2) | TRUMANS ms s42 VLM+fitting steer 후 SiF visible (oc 전체) 조각 2/3 | tmp/gpuq/logs_mstru_s42_invvf_2.out · done/mstru_s42_invvf_2 | 11-16 03:58 |
| q_mstru_s0_invvf_0 (gpuq, GPU 1) | TRUMANS ms s0 VLM+fitting steer 후 SiF visible (oc 전체) 조각 0/3 | tmp/gpuq/logs_mstru_s0_invvf_0.out · done/mstru_s0_invvf_0 | 11-16 04:00 |
| q_mspost_rc_table (gpuq, GPU 1) | mspost rc 표 (mean ± std) | tmp/gpuq/logs_mspost_rc_table.out · done/mspost_rc_table | 11-16 04:00 |
| q_mspost_rc_s42_post (gpuq, GPU 3) | mspost rc s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rc_s42_post.out · done/mspost_rc_s42_post | 11-16 04:53 |
| q_mspost_rc_s0_post (gpuq, GPU 3) | mspost rc s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rc_s0_post.out · done/mspost_rc_s0_post | 11-16 05:00 |
| q_mspost_rc_s1_post (gpuq, GPU 3) | mspost rc s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rc_s1_post.out · done/mspost_rc_s1_post | 11-16 05:08 |
| q_mspost_cs_s42_post (gpuq, GPU 3) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-16 05:12 |
| q_mspost_rc_table (gpuq, GPU 3) | mspost rc 표 (mean ± std) | tmp/gpuq/logs_mspost_rc_table.out · done/mspost_rc_table | 11-16 05:14 |
| q_mspost_cs_s0_post (gpuq, GPU 3) | mspost cs s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s0_post.out · done/mspost_cs_s0_post | 11-16 05:14 |
| q_mspost_cs_s42_post (gpuq, GPU 3) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-16 05:18 |
| q_mspost_cs_s1_post (gpuq, GPU 3) | mspost cs s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s1_post.out · done/mspost_cs_s1_post | 11-16 05:18 |
| q_mstru_s0_invvf_1 (gpuq, GPU 2) | TRUMANS ms s0 VLM+fitting steer 후 SiF visible (oc 전체) 조각 1/3 | tmp/gpuq/logs_mstru_s0_invvf_1.out · done/mstru_s0_invvf_1 | 11-16 05:22 |
| q_mstru_s0_invvf_2 (gpuq, GPU 2) | TRUMANS ms s0 VLM+fitting steer 후 SiF visible (oc 전체) 조각 2/3 | tmp/gpuq/logs_mstru_s0_invvf_2.out · done/mstru_s0_invvf_2 | 11-16 05:22 |
| q_mstru_s1_invvf_0 (gpuq, GPU 2) | TRUMANS ms s1 VLM+fitting steer 후 SiF visible (oc 전체) 조각 0/3 | tmp/gpuq/logs_mstru_s1_invvf_0.out · done/mstru_s1_invvf_0 | 11-16 05:22 |
| q_cs_mir_resample (gpuq, GPU 3) | [11-16] CineScene ms5 mir 평균 잠재 10 폴더 → 샘플 판 재채점 (preds_mean.* 보존) | tmp/gpuq/logs_cs_mir_resample.out · done/cs_mir_resample | 11-16 05:36 |
| q_cs_mir_resample (gpuq, GPU 3) | [11-16] CineScene ms5 mir 평균 잠재 10 폴더 → 샘플 판 재채점 (preds_mean.* 보존) | tmp/gpuq/logs_cs_mir_resample.out · done/cs_mir_resample | 11-16 05:39 |
| q_mstru_s1_invvf_1 (gpuq, GPU 3) | TRUMANS ms s1 VLM+fitting steer 후 SiF visible (oc 전체) 조각 1/3 | tmp/gpuq/logs_mstru_s1_invvf_1.out · done/mstru_s1_invvf_1 | 11-16 05:39 |
| q_mstru_s1_invvf_2 (gpuq, GPU 3) | TRUMANS ms s1 VLM+fitting steer 후 SiF visible (oc 전체) 조각 2/3 | tmp/gpuq/logs_mstru_s1_invvf_2.out · done/mstru_s1_invvf_2 | 11-16 05:39 |
| q_cs_mir_resample (gpuq, GPU 1) | [11-16] CineScene ms5 mir 평균 잠재 10 폴더 → 샘플 판 재채점 (preds_mean.* 보존) | tmp/gpuq/logs_cs_mir_resample.out · done/cs_mir_resample | 11-16 05:41 |
| q_cs_mir_resample (gpuq, GPU 3) | [11-16] CineScene ms5 mir 평균 잠재 10 폴더 → 샘플 판 재채점 (preds_mean.* 보존) | tmp/gpuq/logs_cs_mir_resample.out · done/cs_mir_resample | 11-16 05:59 |
| q_mspost_cs_s42_post (gpuq, GPU 1) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-16 06:17 |
| q_mspost_cs_s0_post (gpuq, GPU 3) | mspost cs s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s0_post.out · done/mspost_cs_s0_post | 11-16 06:17 |
| q_mspost_cs_s42_post (gpuq, GPU 1) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-16 06:20 |
| q_mspost_cs_s1_post (gpuq, GPU 3) | mspost cs s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s1_post.out · done/mspost_cs_s1_post | 11-16 06:20 |
| q_mspost_cs_table (gpuq, GPU 1) | mspost cs 표 (mean ± std) | tmp/gpuq/logs_mspost_cs_table.out · done/mspost_cs_table | 11-16 06:22 |
| q_mspost_cs_s42_post (gpuq, GPU 1) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-16 06:40 |
| q_mspost_cs_s0_post (gpuq, GPU 3) | mspost cs s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s0_post.out · done/mspost_cs_s0_post | 11-16 06:40 |
| q_mspost_cs_s1_post (gpuq, GPU 2) | mspost cs s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s1_post.out · done/mspost_cs_s1_post | 11-16 06:44 |
| q_ds_test_f25 (gpuq, GPU 3) | datascale test (main 과 같은 7,392·batch 8·T5 GPU) frac25 | tmp/gpuq/logs_ds_test_f25.out · done/ds_test_f25 | 11-16 06:44 |
| q_ds_test_f50 (gpuq, GPU 2) | datascale test (main 과 같은 7,392·batch 8·T5 GPU) frac50 | tmp/gpuq/logs_ds_test_f50.out · done/ds_test_f50 | 11-16 06:44 |
| q_mspost_cs_table (gpuq, GPU 1) | mspost cs 표 (mean ± std) | tmp/gpuq/logs_mspost_cs_table.out · done/mspost_cs_table | 11-16 06:54 |
| q_mspost_cs_s42_post (gpuq, GPU 2) | mspost cs s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s42_post.out · done/mspost_cs_s42_post | 11-16 07:11 |
| q_mspost_cs_s0_post (gpuq, GPU 3) | mspost cs s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s0_post.out · done/mspost_cs_s0_post | 11-16 07:11 |
| q_mspost_cs_s1_post (gpuq, GPU 2) | mspost cs s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_cs_s1_post.out · done/mspost_cs_s1_post | 11-16 07:11 |
| q_mspost_cs_table (gpuq, GPU 2) | mspost cs 표 (mean ± std) | tmp/gpuq/logs_mspost_cs_table.out · done/mspost_cs_table | 11-16 07:15 |
| q_mspost_rc_vlm_r1def_newseg (gpuq, GPU 3) | rc24s33_2 의 seed 별 VLM preset 고르기 (r1def s42·0·1, 이어하기라 새 세그만) — GPU 3 (Vista 뒤 reserve 풀리면) | tmp/gpuq/logs_mspost_rc_vlm_r1def_newseg.out · done/mspost_rc_vlm_r1def_newseg | 11-16 07:29 |
| q_ds_score (gpuq, GPU 2) | datascale 채점 (r878 CLaTr·ESDF · tag · SiF visible) | tmp/gpuq/logs_ds_score.out · done/ds_score | 11-16 07:31 |
| q_mspost_divmu_tru_ours_s42 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 tru ours s42 | tmp/gpuq/logs_mspost_divmu_tru_ours_s42.out · done/mspost_divmu_tru_ours_s42 | 11-16 08:40 |
| q_mspost_divmu_tru_ours_s0 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 tru ours s0 | tmp/gpuq/logs_mspost_divmu_tru_ours_s0.out · done/mspost_divmu_tru_ours_s0 | 11-16 08:40 |
| q_mspost_divmu_tru_ours_s1 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 tru ours s1 | tmp/gpuq/logs_mspost_divmu_tru_ours_s1.out · done/mspost_divmu_tru_ours_s1 | 11-16 08:40 |
| q_mspost_divmu_tru_et_rel_s42 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 tru et_rel s42 | tmp/gpuq/logs_mspost_divmu_tru_et_rel_s42.out · done/mspost_divmu_tru_et_rel_s42 | 11-16 08:40 |
| q_mspost_divmu_tru_et_rel_s0 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 tru et_rel s0 | tmp/gpuq/logs_mspost_divmu_tru_et_rel_s0.out · done/mspost_divmu_tru_et_rel_s0 | 11-16 08:40 |
| q_mspost_divmu_tru_et_rel_s1 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 tru et_rel s1 | tmp/gpuq/logs_mspost_divmu_tru_et_rel_s1.out · done/mspost_divmu_tru_et_rel_s1 | 11-16 08:40 |
| q_mspost_divmu_tru_et_ss300_s42 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 tru et_ss300 s42 | tmp/gpuq/logs_mspost_divmu_tru_et_ss300_s42.out · done/mspost_divmu_tru_et_ss300_s42 | 11-16 08:40 |
| q_mspost_divmu_tru_et_ss300_s0 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 tru et_ss300 s0 | tmp/gpuq/logs_mspost_divmu_tru_et_ss300_s0.out · done/mspost_divmu_tru_et_ss300_s0 | 11-16 08:40 |
| q_mspost_divmu_tru_et_ss300_s1 (gpuq, GPU 0) | mspost μ 잠재 diversity 추출 tru et_ss300 s1 | tmp/gpuq/logs_mspost_divmu_tru_et_ss300_s1.out · done/mspost_divmu_tru_et_ss300_s1 | 11-16 08:42 |
| q_mspost_divmu_tru_gd_rel_s42 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 tru gd_rel s42 | tmp/gpuq/logs_mspost_divmu_tru_gd_rel_s42.out · done/mspost_divmu_tru_gd_rel_s42 | 11-16 08:42 |
| q_mspost_divmu_tru_gd_rel_s0 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 tru gd_rel s0 | tmp/gpuq/logs_mspost_divmu_tru_gd_rel_s0.out · done/mspost_divmu_tru_gd_rel_s0 | 11-16 08:42 |
| q_mspost_divmu_tru_gd_rel_s1 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 tru gd_rel s1 | tmp/gpuq/logs_mspost_divmu_tru_gd_rel_s1.out · done/mspost_divmu_tru_gd_rel_s1 | 11-16 08:42 |
| q_mspost_divmu_tru_gdv54_s42 (gpuq, GPU 0) | mspost μ 잠재 diversity 추출 tru gdv54 s42 | tmp/gpuq/logs_mspost_divmu_tru_gdv54_s42.out · done/mspost_divmu_tru_gdv54_s42 | 11-16 08:42 |
| q_mspost_divmu_tru_gdv54_s0 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 tru gdv54 s0 | tmp/gpuq/logs_mspost_divmu_tru_gdv54_s0.out · done/mspost_divmu_tru_gdv54_s0 | 11-16 08:42 |
| q_mspost_divmu_tru_gdv54_s1 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 tru gdv54 s1 | tmp/gpuq/logs_mspost_divmu_tru_gdv54_s1.out · done/mspost_divmu_tru_gdv54_s1 | 11-16 08:42 |
| q_mspost_divmu_cs_ours_s42 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 cs ours s42 | tmp/gpuq/logs_mspost_divmu_cs_ours_s42.out · done/mspost_divmu_cs_ours_s42 | 11-16 08:42 |
| q_mspost_divmu_cs_ours_s0 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 cs ours s0 | tmp/gpuq/logs_mspost_divmu_cs_ours_s0.out · done/mspost_divmu_cs_ours_s0 | 11-16 08:45 |
| q_mspost_divmu_cs_ours_s1 (gpuq, GPU 0) | mspost μ 잠재 diversity 추출 cs ours s1 | tmp/gpuq/logs_mspost_divmu_cs_ours_s1.out · done/mspost_divmu_cs_ours_s1 | 11-16 08:45 |
| q_mspost_divmu_cs_et_rel_s42 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 cs et_rel s42 | tmp/gpuq/logs_mspost_divmu_cs_et_rel_s42.out · done/mspost_divmu_cs_et_rel_s42 | 11-16 08:45 |
| q_mspost_divmu_cs_et_rel_s0 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 cs et_rel s0 | tmp/gpuq/logs_mspost_divmu_cs_et_rel_s0.out · done/mspost_divmu_cs_et_rel_s0 | 11-16 08:45 |
| q_mspost_divmu_cs_et_rel_s1 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 cs et_rel s1 | tmp/gpuq/logs_mspost_divmu_cs_et_rel_s1.out · done/mspost_divmu_cs_et_rel_s1 | 11-16 08:45 |
| q_mspost_divmu_cs_et_ss300_s42 (gpuq, GPU 0) | mspost μ 잠재 diversity 추출 cs et_ss300 s42 | tmp/gpuq/logs_mspost_divmu_cs_et_ss300_s42.out · done/mspost_divmu_cs_et_ss300_s42 | 11-16 08:45 |
| q_mspost_divmu_cs_et_ss300_s0 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 cs et_ss300 s0 | tmp/gpuq/logs_mspost_divmu_cs_et_ss300_s0.out · done/mspost_divmu_cs_et_ss300_s0 | 11-16 08:47 |
| q_mspost_divmu_cs_et_ss300_s1 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 cs et_ss300 s1 | tmp/gpuq/logs_mspost_divmu_cs_et_ss300_s1.out · done/mspost_divmu_cs_et_ss300_s1 | 11-16 08:47 |
| q_mspost_divmu_cs_gd_rel_s42 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 cs gd_rel s42 | tmp/gpuq/logs_mspost_divmu_cs_gd_rel_s42.out · done/mspost_divmu_cs_gd_rel_s42 | 11-16 08:47 |
| q_mspost_divmu_cs_gd_rel_s0 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 cs gd_rel s0 | tmp/gpuq/logs_mspost_divmu_cs_gd_rel_s0.out · done/mspost_divmu_cs_gd_rel_s0 | 11-16 08:47 |
| q_mspost_divmu_cs_gd_rel_s1 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 cs gd_rel s1 | tmp/gpuq/logs_mspost_divmu_cs_gd_rel_s1.out · done/mspost_divmu_cs_gd_rel_s1 | 11-16 08:49 |
| q_mspost_divmu_cs_gdv54_s42 (gpuq, GPU 0) | mspost μ 잠재 diversity 추출 cs gdv54 s42 | tmp/gpuq/logs_mspost_divmu_cs_gdv54_s42.out · done/mspost_divmu_cs_gdv54_s42 | 11-16 08:49 |
| q_mspost_divmu_cs_gdv54_s0 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 cs gdv54 s0 | tmp/gpuq/logs_mspost_divmu_cs_gdv54_s0.out · done/mspost_divmu_cs_gdv54_s0 | 11-16 08:49 |
| q_mspost_divmu_cs_gdv54_s1 (gpuq, GPU 2) | mspost μ 잠재 diversity 추출 cs gdv54 s1 | tmp/gpuq/logs_mspost_divmu_cs_gdv54_s1.out · done/mspost_divmu_cs_gdv54_s1 | 11-16 08:49 |
| q_mspost_divmu_cs_vlmfit_s42 (gpuq, GPU 1) | mspost μ 잠재 diversity 추출 cs vlmfit s42 | tmp/gpuq/logs_mspost_divmu_cs_vlmfit_s42.out · done/mspost_divmu_cs_vlmfit_s42 | 11-16 08:49 |
| q_mspost_divmu_cs_vlmfit_s0 (gpuq, GPU 3) | mspost μ 잠재 diversity 추출 cs vlmfit s0 | tmp/gpuq/logs_mspost_divmu_cs_vlmfit_s0.out · done/mspost_divmu_cs_vlmfit_s0 | 11-16 08:51 |
| q_mspost_divmu_cs_vlmfit_s1 (gpuq, GPU 0) | mspost μ 잠재 diversity 추출 cs vlmfit s1 | tmp/gpuq/logs_mspost_divmu_cs_vlmfit_s1.out · done/mspost_divmu_cs_vlmfit_s1 | 11-16 08:51 |
| q_mspost_divmu_cs_agg (gpuq, GPU 3) | mspost μ diversity 집계 cs | tmp/gpuq/logs_mspost_divmu_cs_agg.out · done/mspost_divmu_cs_agg | 11-16 08:53 |
| q_mspost_divmu_tru_agg (gpuq, GPU 1) | mspost μ diversity 집계 tru | tmp/gpuq/logs_mspost_divmu_tru_agg.out · done/mspost_divmu_tru_agg | 11-16 09:03 |
| q_r1030_add96_prep (gpuq, GPU 1) | [R1030 B] CineScene 안 쓴 96 장면 clip·gt·recon·sam3·dynmask·geocalib·graph (out cs_first49_x1000_add) | tmp/gpuq/logs_r1030_add96_prep.out · done/r1030_add96_prep | 11-16 09:31 |
| q_mstru_s42_table2 (gpuq, GPU 0) | TRUMANS ms s42 표 (SiF 다 찬 뒤 재계산) | tmp/gpuq/logs_mstru_s42_table2.out · done/mstru_s42_table2 | 11-16 09:40 |
| q_mstru_s0_table2 (gpuq, GPU 0) | TRUMANS ms s0 표 (SiF 다 찬 뒤 재계산) | tmp/gpuq/logs_mstru_s0_table2.out · done/mstru_s0_table2 | 11-16 09:40 |
| q_mstru_s1_table2 (gpuq, GPU 0) | TRUMANS ms s1 표 (SiF 다 찬 뒤 재계산) | tmp/gpuq/logs_mstru_s1_table2.out · done/mstru_s1_table2 | 11-16 09:40 |
| q_mstru_agg2 (gpuq, GPU 0) | TRUMANS multi-seed 평균 표 (SiF 포함 최종) | tmp/gpuq/logs_mstru_agg2.out · done/mstru_agg2 | 11-16 09:42 |
| q_mstru_s0_mesh_et_rel_r2 (gpuq, GPU 0) | TRUMANS ms s0 et_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s0_mesh_et_rel_r2.out · done/mstru_s0_mesh_et_rel_r2 | 11-16 09:56 |
| q_mstru_s0_mesh_et_ss300_r2 (gpuq, GPU 3) | TRUMANS ms s0 et_ss300 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s0_mesh_et_ss300_r2.out · done/mstru_s0_mesh_et_ss300_r2 | 11-16 09:56 |
| q_mstru_s0_mesh_gd_rel_r2 (gpuq, GPU 0) | TRUMANS ms s0 gd_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s0_mesh_gd_rel_r2.out · done/mstru_s0_mesh_gd_rel_r2 | 11-16 09:56 |
| q_mstru_s0_mesh_gdv54_r2 (gpuq, GPU 3) | TRUMANS ms s0 gdv54 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s0_mesh_gdv54_r2.out · done/mstru_s0_mesh_gdv54_r2 | 11-16 09:56 |
| q_mstru_s0_mesh_j3_r2 (gpuq, GPU 0) | TRUMANS ms s0 j3 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s0_mesh_j3_r2.out · done/mstru_s0_mesh_j3_r2 | 11-16 10:04 |
| q_mstru_s1_mesh_et_rel_r2 (gpuq, GPU 3) | TRUMANS ms s1 et_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s1_mesh_et_rel_r2.out · done/mstru_s1_mesh_et_rel_r2 | 11-16 10:04 |
| q_mstru_s1_mesh_et_ss300_r2 (gpuq, GPU 0) | TRUMANS ms s1 et_ss300 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s1_mesh_et_ss300_r2.out · done/mstru_s1_mesh_et_ss300_r2 | 11-16 10:04 |
| q_mstru_s1_mesh_gd_rel_r2 (gpuq, GPU 3) | TRUMANS ms s1 gd_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s1_mesh_gd_rel_r2.out · done/mstru_s1_mesh_gd_rel_r2 | 11-16 10:04 |
| q_mstru_s0_table3 (gpuq, GPU 1) | TRUMANS ms s0 표 (mesh SiF 다 찬 뒤) | tmp/gpuq/logs_mstru_s0_table3.out · done/mstru_s0_table3 | 11-16 10:10 |
| q_mstru_s1_mesh_gdv54_r2 (gpuq, GPU 0) | TRUMANS ms s1 gdv54 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s1_mesh_gdv54_r2.out · done/mstru_s1_mesh_gdv54_r2 | 11-16 10:10 |
| q_ds_table (gpuq, GPU 2) | datascale 표 → results/20261115_datascale/datascale_table.csv | tmp/gpuq/logs_ds_table.out · done/ds_table | 11-16 10:15 |
| q_mstru_s1_mesh_j3_r2 (gpuq, GPU 0) | TRUMANS ms s1 j3 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s1_mesh_j3_r2.out · done/mstru_s1_mesh_j3_r2 | 11-16 10:19 |
| q_mstru_s42_mesh_et_rel_r2 (gpuq, GPU 2) | TRUMANS ms s42 et_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s42_mesh_et_rel_r2.out · done/mstru_s42_mesh_et_rel_r2 | 11-16 10:19 |
| q_mstru_s42_mesh_et_ss300_r2 (gpuq, GPU 3) | TRUMANS ms s42 et_ss300 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s42_mesh_et_ss300_r2.out · done/mstru_s42_mesh_et_ss300_r2 | 11-16 10:19 |
| q_mstru_s42_mesh_gd_rel_r2 (gpuq, GPU 0) | TRUMANS ms s42 gd_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s42_mesh_gd_rel_r2.out · done/mstru_s42_mesh_gd_rel_r2 | 11-16 10:19 |
| q_mstru_s0_mesh_et_rel_r3 (gpuq, GPU 2) | TRUMANS ms s0 et_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s0_mesh_et_rel_r3.out · done/mstru_s0_mesh_et_rel_r3 | 11-16 10:19 |
| q_mstru_s0_mesh_et_ss300_r3 (gpuq, GPU 3) | TRUMANS ms s0 et_ss300 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s0_mesh_et_ss300_r3.out · done/mstru_s0_mesh_et_ss300_r3 | 11-16 10:19 |
| q_mstru_s0_mesh_gd_rel_r3 (gpuq, GPU 0) | TRUMANS ms s0 gd_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s0_mesh_gd_rel_r3.out · done/mstru_s0_mesh_gd_rel_r3 | 11-16 10:19 |
| q_mstru_s0_mesh_gdv54_r3 (gpuq, GPU 2) | TRUMANS ms s0 gdv54 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s0_mesh_gdv54_r3.out · done/mstru_s0_mesh_gdv54_r3 | 11-16 10:19 |
| q_mstru_s0_mesh_j3_r3 (gpuq, GPU 3) | TRUMANS ms s0 j3 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s0_mesh_j3_r3.out · done/mstru_s0_mesh_j3_r3 | 11-16 10:21 |
| q_mstru_s1_mesh_et_rel_r3 (gpuq, GPU 3) | TRUMANS ms s1 et_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s1_mesh_et_rel_r3.out · done/mstru_s1_mesh_et_rel_r3 | 11-16 10:21 |
| q_mstru_s1_mesh_et_ss300_r3 (gpuq, GPU 2) | TRUMANS ms s1 et_ss300 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s1_mesh_et_ss300_r3.out · done/mstru_s1_mesh_et_ss300_r3 | 11-16 10:21 |
| q_mstru_s1_mesh_gd_rel_r3 (gpuq, GPU 3) | TRUMANS ms s1 gd_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s1_mesh_gd_rel_r3.out · done/mstru_s1_mesh_gd_rel_r3 | 11-16 10:21 |
| q_mstru_s1_mesh_gdv54_r3 (gpuq, GPU 0) | TRUMANS ms s1 gdv54 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s1_mesh_gdv54_r3.out · done/mstru_s1_mesh_gdv54_r3 | 11-16 10:21 |
| q_mstru_s42_mesh_et_rel_r3 (gpuq, GPU 2) | TRUMANS ms s42 et_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s42_mesh_et_rel_r3.out · done/mstru_s42_mesh_et_rel_r3 | 11-16 10:21 |
| q_mstru_s42_mesh_et_ss300_r3 (gpuq, GPU 3) | TRUMANS ms s42 et_ss300 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s42_mesh_et_ss300_r3.out · done/mstru_s42_mesh_et_ss300_r3 | 11-16 10:21 |
| q_mstru_s42_mesh_gd_rel_r3 (gpuq, GPU 0) | TRUMANS ms s42 gd_rel mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s42_mesh_gd_rel_r3.out · done/mstru_s42_mesh_gd_rel_r3 | 11-16 10:21 |
| q_mstru_s42_mesh_gdv54_r2 (gpuq, GPU 3) | TRUMANS ms s42 gdv54 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, workers 4) | tmp/gpuq/logs_mstru_s42_mesh_gdv54_r2.out · done/mstru_s42_mesh_gdv54_r2 | 11-16 10:23 |
| q_mstru_s1_mesh_j3_r3 (gpuq, GPU 3) | TRUMANS ms s1 j3 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s1_mesh_j3_r3.out · done/mstru_s1_mesh_j3_r3 | 11-16 10:23 |
| q_mstru_s1_table3 (gpuq, GPU 0) | TRUMANS ms s1 표 (mesh SiF 다 찬 뒤) | tmp/gpuq/logs_mstru_s1_table3.out · done/mstru_s1_table3 | 11-16 10:27 |
| q_mstru_s42_mesh_gdv54_r3 (gpuq, GPU 0) | TRUMANS ms s42 gdv54 mesh SiF 빠진 장면 재채점 (raycast 서버 죽음, 3차 workers 1) | tmp/gpuq/logs_mstru_s42_mesh_gdv54_r3.out · done/mstru_s42_mesh_gdv54_r3 | 11-16 10:29 |
| q_mstru_s42_table3 (gpuq, GPU 0) | TRUMANS ms s42 표 (mesh SiF 다 찬 뒤) | tmp/gpuq/logs_mstru_s42_table3.out · done/mstru_s42_table3 | 11-16 10:31 |
| q_mstru_agg3 (gpuq, GPU 0) | TRUMANS multi-seed 평균 표 (mesh SiF 포함 최종) | tmp/gpuq/logs_mstru_agg3.out · done/mstru_agg3 | 11-16 10:33 |
| q_mstru_s42_gdrel_invfix (gpuq, GPU 0) | TRUMANS ms s42 GenDoP release cloud SiF 빠진 세그 (재생성 전에 invall 이 돎) | tmp/gpuq/logs_mstru_s42_gdrel_invfix.out · done/mstru_s42_gdrel_invfix | 11-16 10:37 |
| q_mstru_s1_gdrel_invfix (gpuq, GPU 2) | TRUMANS ms s1 GenDoP release cloud SiF 빠진 세그 (재생성 전에 invall 이 돎) | tmp/gpuq/logs_mstru_s1_gdrel_invfix.out · done/mstru_s1_gdrel_invfix | 11-16 10:37 |
| q_mstru_s0_mesh_et_rel_r4 (gpuq, GPU 3) | TRUMANS ms s0 et_rel mesh SiF 4차 (직렬, workers 1) | tmp/gpuq/logs_mstru_s0_mesh_et_rel_r4.out · done/mstru_s0_mesh_et_rel_r4 | 11-16 10:37 |
| q_mstru_s0_mesh_j3_r4 (gpuq, GPU 3) | TRUMANS ms s0 j3 mesh SiF 4차 (직렬, workers 1) | tmp/gpuq/logs_mstru_s0_mesh_j3_r4.out · done/mstru_s0_mesh_j3_r4 | 11-16 10:39 |
| q_mstru_s1_mesh_gdv54_r4 (gpuq, GPU 3) | TRUMANS ms s1 gdv54 mesh SiF 4차 (직렬, workers 1) | tmp/gpuq/logs_mstru_s1_mesh_gdv54_r4.out · done/mstru_s1_mesh_gdv54_r4 | 11-16 10:41 |
| q_mstru_s1_mesh_j3_r4 (gpuq, GPU 3) | TRUMANS ms s1 j3 mesh SiF 4차 (직렬, workers 1) | tmp/gpuq/logs_mstru_s1_mesh_j3_r4.out · done/mstru_s1_mesh_j3_r4 | 11-16 10:43 |
| q_mstru_s42_table4 (gpuq, GPU 0) | TRUMANS ms s42 표 (SiF 전부 찬 뒤) | tmp/gpuq/logs_mstru_s42_table4.out · done/mstru_s42_table4 | 11-16 10:45 |
| q_mstru_s0_table4 (gpuq, GPU 0) | TRUMANS ms s0 표 (SiF 전부 찬 뒤) | tmp/gpuq/logs_mstru_s0_table4.out · done/mstru_s0_table4 | 11-16 10:45 |
| q_mstru_s1_table4 (gpuq, GPU 0) | TRUMANS ms s1 표 (SiF 전부 찬 뒤) | tmp/gpuq/logs_mstru_s1_table4.out · done/mstru_s1_table4 | 11-16 10:45 |
| q_mstru_agg4 (gpuq, GPU 0) | TRUMANS multi-seed 평균 표 (최종) | tmp/gpuq/logs_mstru_agg4.out · done/mstru_agg4 | 11-16 10:47 |
| q_usvista_gt_attn (gpuq, GPU 4) | user study 주의 확인 2 문항의 GT 카메라 Vista (71c36119_0 · dcd2c751_0) | tmp/gpuq/logs_usvista_gt_attn.out · done/usvista_gt_attn | 11-16 11:14 |
| q_r1030_add96_text (gpuq, GPU 0) | [R1030] 96 장면 VLM 서버 + desc·corpus·recap·subject (prep 뒤) | tmp/gpuq/logs_r1030_add96_text.out · done/r1030_add96_text | 11-16 11:14 |
| q_mspost_divmu_tru_pm3_s42 (gpuq, GPU 5) | mspost μ 잠재 diversity 추출 tru pm3 s42 | tmp/gpuq/logs_mspost_divmu_tru_pm3_s42.out · done/mspost_divmu_tru_pm3_s42 | 11-16 11:14 |
| q_mspost_divmu_tru_pm3_s0 (gpuq, GPU 5) | mspost μ 잠재 diversity 추출 tru pm3 s0 | tmp/gpuq/logs_mspost_divmu_tru_pm3_s0.out · done/mspost_divmu_tru_pm3_s0 | 11-16 11:14 |
| q_mspost_divmu_tru_pm3_s1 (gpuq, GPU 5) | mspost μ 잠재 diversity 추출 tru pm3 s1 | tmp/gpuq/logs_mspost_divmu_tru_pm3_s1.out · done/mspost_divmu_tru_pm3_s1 | 11-16 11:14 |
| q_mspost_divmu_cs_pm3_s42 (gpuq, GPU 5) | mspost μ 잠재 diversity 추출 cs pm3 s42 | tmp/gpuq/logs_mspost_divmu_cs_pm3_s42.out · done/mspost_divmu_cs_pm3_s42 | 11-16 11:14 |
| q_mspost_divmu_cs_pm3_s0 (gpuq, GPU 5) | mspost μ 잠재 diversity 추출 cs pm3 s0 | tmp/gpuq/logs_mspost_divmu_cs_pm3_s0.out · done/mspost_divmu_cs_pm3_s0 | 11-16 11:14 |
| q_mspost_divmu_cs_pm3_s1 (gpuq, GPU 5) | mspost μ 잠재 diversity 추출 cs pm3 s1 | tmp/gpuq/logs_mspost_divmu_cs_pm3_s1.out · done/mspost_divmu_cs_pm3_s1 | 11-16 11:14 |
| q_r1030rc_recon_0 (gpuq, GPU 1) | [R1030] ReCam 확장 200 장면 recon 조각 0/5 | tmp/gpuq/logs_r1030rc_recon_0.out · done/r1030rc_recon_0 | 11-16 11:21 |
| q_r1030rc_recon_1 (gpuq, GPU 2) | [R1030] ReCam 확장 200 장면 recon 조각 1/5 | tmp/gpuq/logs_r1030rc_recon_1.out · done/r1030rc_recon_1 | 11-16 11:21 |
| q_r1030rc_recon_2 (gpuq, GPU 3) | [R1030] ReCam 확장 200 장면 recon 조각 2/5 | tmp/gpuq/logs_r1030rc_recon_2.out · done/r1030rc_recon_2 | 11-16 11:21 |
| q_r1030rc_recon_3 (gpuq, GPU 4) | [R1030] ReCam 확장 200 장면 recon 조각 3/5 | tmp/gpuq/logs_r1030rc_recon_3.out · done/r1030rc_recon_3 | 11-16 11:21 |
| q_r1030rc_recon_4 (gpuq, GPU 1) | [R1030] ReCam 확장 200 장면 recon 조각 4/5 | tmp/gpuq/logs_r1030rc_recon_4.out · done/r1030rc_recon_4 | 11-16 11:21 |
| q_r1030_add96_text2 (gpuq, GPU 0) | [R1030] CineScene 96 장면 relab(relabel2)·check·oc_refresh·VLM 캡션·Molmo2·dense | tmp/gpuq/logs_r1030_add96_text2.out · done/r1030_add96_text2 | 11-16 11:38 |
| q_r1030rc_sam3_0 (gpuq, GPU 1) | [R1030] ReCam 200 장면 SAM3 조각 0/5 | tmp/gpuq/logs_r1030rc_sam3_0.out · done/r1030rc_sam3_0 | 11-16 11:53 |
| q_r1030rc_sam3_1 (gpuq, GPU 2) | [R1030] ReCam 200 장면 SAM3 조각 1/5 | tmp/gpuq/logs_r1030rc_sam3_1.out · done/r1030rc_sam3_1 | 11-16 11:53 |
| q_r1030rc_sam3_2 (gpuq, GPU 3) | [R1030] ReCam 200 장면 SAM3 조각 2/5 | tmp/gpuq/logs_r1030rc_sam3_2.out · done/r1030rc_sam3_2 | 11-16 11:53 |
| q_r1030rc_sam3_3 (gpuq, GPU 4) | [R1030] ReCam 200 장면 SAM3 조각 3/5 | tmp/gpuq/logs_r1030rc_sam3_3.out · done/r1030rc_sam3_3 | 11-16 11:53 |
| q_r1030rc_sam3_4 (gpuq, GPU 5) | [R1030] ReCam 200 장면 SAM3 조각 4/5 | tmp/gpuq/logs_r1030rc_sam3_4.out · done/r1030rc_sam3_4 | 11-16 11:53 |
| q_r1030rc_sam3_0 (gpuq, GPU 1) | [R1030] ReCam 200 장면 SAM3 조각 0/5 | tmp/gpuq/logs_r1030rc_sam3_0.out · done/r1030rc_sam3_0 | 11-16 11:55 |
| q_r1030rc_sam3_1 (gpuq, GPU 2) | [R1030] ReCam 200 장면 SAM3 조각 1/5 | tmp/gpuq/logs_r1030rc_sam3_1.out · done/r1030rc_sam3_1 | 11-16 11:55 |
| q_r1030rc_sam3_2 (gpuq, GPU 3) | [R1030] ReCam 200 장면 SAM3 조각 2/5 | tmp/gpuq/logs_r1030rc_sam3_2.out · done/r1030rc_sam3_2 | 11-16 11:55 |
| q_r1030rc_sam3_3 (gpuq, GPU 4) | [R1030] ReCam 200 장면 SAM3 조각 3/5 | tmp/gpuq/logs_r1030rc_sam3_3.out · done/r1030rc_sam3_3 | 11-16 11:55 |
| q_r1030rc_sam3_4 (gpuq, GPU 5) | [R1030] ReCam 200 장면 SAM3 조각 4/5 | tmp/gpuq/logs_r1030rc_sam3_4.out · done/r1030rc_sam3_4 | 11-16 11:55 |
| q_r1030cs_tag (gpuq, GPU 1) | [R1030] CineScene 450 release tag 문장 (GT 궤적 → LLM, E.T.·GenDoP release 입력) | tmp/gpuq/logs_r1030cs_tag.out · done/r1030cs_tag | 11-16 11:57 |
| q_ms5csx_pump (gpuq, GPU 5) | ms5 csx 의존 펌프 (42 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5csx_pump.out · done/ms5csx_pump | 11-16 11:57 |
| q_r1030rc_sam3_0 (gpuq, GPU 0) | [R1030] ReCam 200 장면 SAM3 조각 0/5 | tmp/gpuq/logs_r1030rc_sam3_0.out · done/r1030rc_sam3_0 | 11-16 12:00 |
| q_r1030cs_ours (gpuq, GPU 2) | [R1030] CineScene 450 sota prep·Ours s42·GT ref | tmp/gpuq/logs_r1030cs_ours.out · done/r1030cs_ours | 11-16 12:08 |
| q_ms5csx_vlm (gpuq, GPU 3) | ms5 csx VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5csx_vlm.out · done/ms5csx_vlm | 11-16 12:08 |
| q_r1030rc_prep (gpuq, GPU 0) | [R1030] ReCam 확장 200 장면 sam3·dynmask·geocalib·graph (recon 은 조각에서) | tmp/gpuq/logs_r1030rc_prep.out · done/r1030rc_prep | 11-16 12:10 |
| q_r1030cs_tag (gpuq, GPU 1) | [R1030] CineScene 450 release tag 문장 (GT 궤적 → LLM, E.T.·GenDoP release 입력) | tmp/gpuq/logs_r1030cs_tag.out · done/r1030cs_tag | 11-16 12:22 |
| q_r1030cs_etss (gpuq, GPU 2) | [R1030] CineScene 450 E.T. A+OBB s42 | tmp/gpuq/logs_r1030cs_etss.out · done/r1030cs_etss | 11-16 12:22 |
| q_r1030cs_gdv (gpuq, GPU 3) | [R1030] CineScene 450 GenDoP 영상 s0 | tmp/gpuq/logs_r1030cs_gdv.out · done/r1030cs_gdv | 11-16 12:22 |
| q_r1030cs_sota (gpuq, GPU 1) | [R1030] CineScene 450 E.T. release s42·GenDoP release s0 (tag 문장) | tmp/gpuq/logs_r1030cs_sota.out · done/r1030cs_sota | 11-16 12:29 |
| q_ms5csx_pump (gpuq, GPU 2) | ms5 csx 의존 펌프 (42 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5csx_pump.out · done/ms5csx_pump | 11-16 12:41 |
| q_ms5csx_ours_s42_score (gpuq, GPU 3) | ms5 csx ours s42 (기존) 채점 | tmp/gpuq/logs_ms5csx_ours_s42_score.out · done/ms5csx_ours_s42_score | 11-16 12:43 |
| q_ms5csx_ours_s42_inv0 (gpuq, GPU 4) | ms5 csx ours s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_ours_s42_inv0.out · done/ms5csx_ours_s42_inv0 | 11-16 12:43 |
| q_ms5csx_ours_s0_infer_score (gpuq, GPU 5) | ms5 csx ours s0 추론+채점 | tmp/gpuq/logs_ms5csx_ours_s0_infer_score.out · done/ms5csx_ours_s0_infer_score | 11-16 12:43 |
| q_ms5csx_ours_s1_infer_score (gpuq, GPU 0) | ms5 csx ours s1 추론+채점 | tmp/gpuq/logs_ms5csx_ours_s1_infer_score.out · done/ms5csx_ours_s1_infer_score | 11-16 12:43 |
| q_ms5csx_et_ss300_s42_score (gpuq, GPU 2) | ms5 csx et_ss300 s42 (기존) 채점 | tmp/gpuq/logs_ms5csx_et_ss300_s42_score.out · done/ms5csx_et_ss300_s42_score | 11-16 12:43 |
| q_ms5csx_et_ss300_s42_inv0 (gpuq, GPU 3) | ms5 csx et_ss300 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_et_ss300_s42_inv0.out · done/ms5csx_et_ss300_s42_inv0 | 11-16 12:43 |
| q_ms5csx_et_ss300_s0_infer_score (gpuq, GPU 2) | ms5 csx et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5csx_et_ss300_s0_infer_score.out · done/ms5csx_et_ss300_s0_infer_score | 11-16 12:43 |
| q_ms5csx_et_ss300_s1_infer_score (gpuq, GPU 4) | ms5 csx et_ss300 s1 추론+채점 | tmp/gpuq/logs_ms5csx_et_ss300_s1_infer_score.out · done/ms5csx_et_ss300_s1_infer_score | 11-16 12:43 |
| q_ms5csx_gdv54_s42_infer_score (gpuq, GPU 1) | ms5 csx gdv54 s42 추론+채점 | tmp/gpuq/logs_ms5csx_gdv54_s42_infer_score.out · done/ms5csx_gdv54_s42_infer_score | 11-16 12:45 |
| q_ms5csx_gdv54_s0_score (gpuq, GPU 2) | ms5 csx gdv54 s0 (기존) 채점 | tmp/gpuq/logs_ms5csx_gdv54_s0_score.out · done/ms5csx_gdv54_s0_score | 11-16 12:45 |
| q_ms5csx_gdv54_s0_inv0 (gpuq, GPU 1) | ms5 csx gdv54 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_gdv54_s0_inv0.out · done/ms5csx_gdv54_s0_inv0 | 11-16 12:45 |
| q_ms5csx_gdv54_s1_infer_score (gpuq, GPU 2) | ms5 csx gdv54 s1 추론+채점 | tmp/gpuq/logs_ms5csx_gdv54_s1_infer_score.out · done/ms5csx_gdv54_s1_infer_score | 11-16 12:45 |
| q_ms5csx_vlmfit_s42_infer_score (gpuq, GPU 0) | ms5 csx vlmfit s42 추론+채점 | tmp/gpuq/logs_ms5csx_vlmfit_s42_infer_score.out · done/ms5csx_vlmfit_s42_infer_score | 11-16 12:45 |
| q_ms5csx_vlmfit_s0_infer_score (gpuq, GPU 5) | ms5 csx vlmfit s0 추론+채점 | tmp/gpuq/logs_ms5csx_vlmfit_s0_infer_score.out · done/ms5csx_vlmfit_s0_infer_score | 11-16 12:45 |
| q_ms5csx_vlmfit_s1_infer_score (gpuq, GPU 2) | ms5 csx vlmfit s1 추론+채점 | tmp/gpuq/logs_ms5csx_vlmfit_s1_infer_score.out · done/ms5csx_vlmfit_s1_infer_score | 11-16 12:45 |
| q_ms5csx_gt_sref_score (gpuq, GPU 3) | ms5 csx gt sref (기존) 채점 | tmp/gpuq/logs_ms5csx_gt_sref_score.out · done/ms5csx_gt_sref_score | 11-16 12:45 |
| q_ms5csx_gt_sref_inv0 (gpuq, GPU 2) | ms5 csx gt sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_gt_sref_inv0.out · done/ms5csx_gt_sref_inv0 | 11-16 12:47 |
| q_ms5csx_srccam_sref_score (gpuq, GPU 1) | ms5 csx srccam sref (기존) 채점 | tmp/gpuq/logs_ms5csx_srccam_sref_score.out · done/ms5csx_srccam_sref_score | 11-16 12:47 |
| q_ms5csx_et_ss300_s0_inv0 (gpuq, GPU 1) | ms5 csx et_ss300 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_et_ss300_s0_inv0.out · done/ms5csx_et_ss300_s0_inv0 | 11-16 12:49 |
| q_ms5csx_et_ss300_s1_inv0 (gpuq, GPU 1) | ms5 csx et_ss300 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_et_ss300_s1_inv0.out · done/ms5csx_et_ss300_s1_inv0 | 11-16 12:49 |
| q_r1030cs_gdv (gpuq, GPU 3) | [R1030] CineScene 450 GenDoP 영상 s0 | tmp/gpuq/logs_r1030cs_gdv.out · done/r1030cs_gdv | 11-16 12:51 |
| q_ms5csx_vlmfit_s42_infer_score (gpuq, GPU 4) | ms5 csx vlmfit s42 추론+채점 | tmp/gpuq/logs_ms5csx_vlmfit_s42_infer_score.out · done/ms5csx_vlmfit_s42_infer_score | 11-16 12:51 |
| q_ms5csx_srccam_sref_score (gpuq, GPU 3) | ms5 csx srccam sref (기존) 채점 | tmp/gpuq/logs_ms5csx_srccam_sref_score.out · done/ms5csx_srccam_sref_score | 11-16 12:51 |
| q_ms5csx_vlmfit_s0_infer_score (gpuq, GPU 2) | ms5 csx vlmfit s0 추론+채점 | tmp/gpuq/logs_ms5csx_vlmfit_s0_infer_score.out · done/ms5csx_vlmfit_s0_infer_score | 11-16 12:53 |
| q_r1030cs_gdv_reset (gpuq, GPU 3) | [R1030] GenDoP 영상 s0 재생성 뒤 ms5 csx s0 채점·SiF 재등록 | tmp/gpuq/logs_r1030cs_gdv_reset.out · done/r1030cs_gdv_reset | 11-16 12:55 |
| q_ms5csx_et_rel_s42_score (gpuq, GPU 3) | ms5 csx et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5csx_et_rel_s42_score.out · done/ms5csx_et_rel_s42_score | 11-16 12:55 |
| q_ms5csx_gdv54_s0_score (gpuq, GPU 0) | ms5 csx gdv54 s0 (기존) 채점 | tmp/gpuq/logs_ms5csx_gdv54_s0_score.out · done/ms5csx_gdv54_s0_score | 11-16 12:57 |
| q_ms5csx_gdv54_s0_inv0 (gpuq, GPU 5) | ms5 csx gdv54 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_gdv54_s0_inv0.out · done/ms5csx_gdv54_s0_inv0 | 11-16 12:57 |
| q_ms5csx_vlmfit_s1_infer_score (gpuq, GPU 2) | ms5 csx vlmfit s1 추론+채점 | tmp/gpuq/logs_ms5csx_vlmfit_s1_infer_score.out · done/ms5csx_vlmfit_s1_infer_score | 11-16 12:57 |
| q_ms5csx_gdv54_s1_inv0 (gpuq, GPU 4) | ms5 csx gdv54 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_gdv54_s1_inv0.out · done/ms5csx_gdv54_s1_inv0 | 11-16 12:57 |
| q_ms5csx_et_rel_s42_inv0 (gpuq, GPU 0) | ms5 csx et_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_et_rel_s42_inv0.out · done/ms5csx_et_rel_s42_inv0 | 11-16 12:57 |
| q_ms5csx_et_rel_s0_infer_score (gpuq, GPU 5) | ms5 csx et_rel s0 추론+채점 | tmp/gpuq/logs_ms5csx_et_rel_s0_infer_score.out · done/ms5csx_et_rel_s0_infer_score | 11-16 12:57 |
| q_ms5csx_et_rel_s1_infer_score (gpuq, GPU 3) | ms5 csx et_rel s1 추론+채점 | tmp/gpuq/logs_ms5csx_et_rel_s1_infer_score.out · done/ms5csx_et_rel_s1_infer_score | 11-16 12:59 |
| q_ms5csx_gd_rel_s42_infer_score (gpuq, GPU 3) | ms5 csx gd_rel s42 추론+채점 | tmp/gpuq/logs_ms5csx_gd_rel_s42_infer_score.out · done/ms5csx_gd_rel_s42_infer_score | 11-16 12:59 |
| q_ms5csx_gd_rel_s0_score (gpuq, GPU 3) | ms5 csx gd_rel s0 (기존) 채점 | tmp/gpuq/logs_ms5csx_gd_rel_s0_score.out · done/ms5csx_gd_rel_s0_score | 11-16 12:59 |
| q_ms5csx_gd_rel_s0_inv0 (gpuq, GPU 3) | ms5 csx gd_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_gd_rel_s0_inv0.out · done/ms5csx_gd_rel_s0_inv0 | 11-16 12:59 |
| q_ms5csx_gd_rel_s1_infer_score (gpuq, GPU 3) | ms5 csx gd_rel s1 추론+채점 | tmp/gpuq/logs_ms5csx_gd_rel_s1_infer_score.out · done/ms5csx_gd_rel_s1_infer_score | 11-16 12:59 |
| q_ms5csx_gdv54_s42_inv0 (gpuq, GPU 4) | ms5 csx gdv54 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_gdv54_s42_inv0.out · done/ms5csx_gdv54_s42_inv0 | 11-16 13:01 |
| q_ms5csx_vlmfit_s42_inv0 (gpuq, GPU 0) | ms5 csx vlmfit s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_vlmfit_s42_inv0.out · done/ms5csx_vlmfit_s42_inv0 | 11-16 13:01 |
| q_ms5csx_srccam_sref_inv0 (gpuq, GPU 5) | ms5 csx srccam sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_srccam_sref_inv0.out · done/ms5csx_srccam_sref_inv0 | 11-16 13:03 |
| q_ms5csx_vlmfit_s0_inv0 (gpuq, GPU 2) | ms5 csx vlmfit s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_vlmfit_s0_inv0.out · done/ms5csx_vlmfit_s0_inv0 | 11-16 13:03 |
| q_ms5csx_ours_s0_inv0 (gpuq, GPU 2) | ms5 csx ours s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_ours_s0_inv0.out · done/ms5csx_ours_s0_inv0 | 11-16 13:05 |
| q_ms5csx_ours_s1_inv0 (gpuq, GPU 1) | ms5 csx ours s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_ours_s1_inv0.out · done/ms5csx_ours_s1_inv0 | 11-16 13:09 |
| q_ms5csx_et_rel_s0_inv0 (gpuq, GPU 1) | ms5 csx et_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_et_rel_s0_inv0.out · done/ms5csx_et_rel_s0_inv0 | 11-16 13:09 |
| q_ms5csx_vlmfit_s1_inv0 (gpuq, GPU 1) | ms5 csx vlmfit s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_vlmfit_s1_inv0.out · done/ms5csx_vlmfit_s1_inv0 | 11-16 13:09 |
| q_ms5csx_et_rel_s1_inv0 (gpuq, GPU 0) | ms5 csx et_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_et_rel_s1_inv0.out · done/ms5csx_et_rel_s1_inv0 | 11-16 13:13 |
| q_ms5csx_gd_rel_s42_inv0 (gpuq, GPU 2) | ms5 csx gd_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_gd_rel_s42_inv0.out · done/ms5csx_gd_rel_s42_inv0 | 11-16 13:31 |
| q_ms5csx_gd_rel_s1_inv0 (gpuq, GPU 3) | ms5 csx gd_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx_gd_rel_s1_inv0.out · done/ms5csx_gd_rel_s1_inv0 | 11-16 13:31 |
| q_r1030rc_text (gpuq, GPU 0) | [R1030] ReCam 200 장면 corpus·recap·VLM 지칭구·subject·relab | tmp/gpuq/logs_r1030rc_text.out · done/r1030rc_text | 11-16 13:38 |
| q_r1030cs_gcache (gpuq, GPU 1) | [R1030] CineScene 94 장면 ESDF·guidance scene bank (gcache_rccs, steer·J3 입력) | tmp/gpuq/logs_r1030cs_gcache.out · done/r1030cs_gcache | 11-16 13:50 |
| q_ms5csx_final (gpuq, GPU 2) | ms5 csx diversity·표·symlink 정리 | tmp/gpuq/logs_ms5csx_final.out · done/ms5csx_final | 11-16 13:50 |
| q_mspost_csx_divpos (gpuq, GPU 1) | [R1030] CineScene 450 APD (camera space, 생성 결과) | tmp/gpuq/logs_mspost_csx_divpos.out · done/mspost_csx_divpos | 11-16 13:57 |
| q_mspost_csx_s42_steer0 (gpuq, GPU 1) | mspost csx s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_csx_s42_steer0.out · done/mspost_csx_s42_steer0 | 11-16 13:57 |
| q_mspost_csx_s42_steer1 (gpuq, GPU 1) | mspost csx s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_csx_s42_steer1.out · done/mspost_csx_s42_steer1 | 11-16 13:57 |
| q_mspost_csx_s42_steer2 (gpuq, GPU 1) | mspost csx s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_csx_s42_steer2.out · done/mspost_csx_s42_steer2 | 11-16 13:57 |
| q_mspost_csx_s42_steer3 (gpuq, GPU 1) | mspost csx s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_csx_s42_steer3.out · done/mspost_csx_s42_steer3 | 11-16 13:57 |
| q_mspost_csx_s0_steer0 (gpuq, GPU 1) | mspost csx s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_csx_s0_steer0.out · done/mspost_csx_s0_steer0 | 11-16 13:57 |
| q_mspost_csx_s0_steer1 (gpuq, GPU 1) | mspost csx s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_csx_s0_steer1.out · done/mspost_csx_s0_steer1 | 11-16 13:57 |
| q_mspost_csx_s0_steer2 (gpuq, GPU 1) | mspost csx s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_csx_s0_steer2.out · done/mspost_csx_s0_steer2 | 11-16 13:57 |
| q_mspost_csx_s0_steer3 (gpuq, GPU 1) | mspost csx s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_csx_s0_steer3.out · done/mspost_csx_s0_steer3 | 11-16 13:59 |
| q_mspost_csx_s1_steer0 (gpuq, GPU 1) | mspost csx s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_csx_s1_steer0.out · done/mspost_csx_s1_steer0 | 11-16 13:59 |
| q_mspost_csx_s1_steer1 (gpuq, GPU 1) | mspost csx s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_csx_s1_steer1.out · done/mspost_csx_s1_steer1 | 11-16 13:59 |
| q_mspost_csx_s1_steer2 (gpuq, GPU 1) | mspost csx s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_csx_s1_steer2.out · done/mspost_csx_s1_steer2 | 11-16 13:59 |
| q_mspost_csx_s1_steer3 (gpuq, GPU 1) | mspost csx s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_csx_s1_steer3.out · done/mspost_csx_s1_steer3 | 11-16 13:59 |
| q_mspost_csx_s42_j3 (gpuq, GPU 1) | mspost csx s42 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_csx_s42_j3.out · done/mspost_csx_s42_j3 | 11-16 13:59 |
| q_mspost_csx_s0_j3 (gpuq, GPU 2) | mspost csx s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_csx_s0_j3.out · done/mspost_csx_s0_j3 | 11-16 13:59 |
| q_mspost_csx_s1_j3 (gpuq, GPU 3) | mspost csx s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_csx_s1_j3.out · done/mspost_csx_s1_j3 | 11-16 13:59 |
| q_mspost_csx_s42_steerfin (gpuq, GPU 0) | mspost csx s42 steer fullfin (CPU) | tmp/gpuq/logs_mspost_csx_s42_steerfin.out · done/mspost_csx_s42_steerfin | 11-16 14:06 |
| q_mspost_csx_s0_steerfin (gpuq, GPU 0) | mspost csx s0 steer fullfin (CPU) | tmp/gpuq/logs_mspost_csx_s0_steerfin.out · done/mspost_csx_s0_steerfin | 11-16 14:06 |
| q_mspost_csx_s1_steerfin (gpuq, GPU 0) | mspost csx s1 steer fullfin (CPU) | tmp/gpuq/logs_mspost_csx_s1_steerfin.out · done/mspost_csx_s1_steerfin | 11-16 14:06 |
| q_r1030rc_text2 (gpuq, GPU 0) | [R1030] ReCam 450 선정 (relab 라벨) · VLM 캡션 (relab) · Molmo2 · dense | tmp/gpuq/logs_r1030rc_text2.out · done/r1030rc_text2 | 11-16 14:06 |
| q_mspost_csx_s42_post (gpuq, GPU 1) | mspost csx s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_csx_s42_post.out · done/mspost_csx_s42_post | 11-16 14:19 |
| q_mspost_csx_s0_post (gpuq, GPU 2) | mspost csx s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_csx_s0_post.out · done/mspost_csx_s0_post | 11-16 14:19 |
| q_mspost_csx_s1_post (gpuq, GPU 3) | mspost csx s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_csx_s1_post.out · done/mspost_csx_s1_post | 11-16 14:19 |
| q_mspost_csx_s42_post (gpuq, GPU 1) | mspost csx s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_csx_s42_post.out · done/mspost_csx_s42_post | 11-16 14:21 |
| q_mspost_csx_s0_post (gpuq, GPU 2) | mspost csx s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_csx_s0_post.out · done/mspost_csx_s0_post | 11-16 14:21 |
| q_mspost_csx_s1_post (gpuq, GPU 3) | mspost csx s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_csx_s1_post.out · done/mspost_csx_s1_post | 11-16 14:21 |
| q_r1030rc_ours (gpuq, GPU 0) | [R1030] ReCam 450 sota prep·Ours s42 (relab)·GT ref·CLIP 캐시 | tmp/gpuq/logs_r1030rc_ours.out · done/r1030rc_ours | 11-16 14:33 |
| q_mspost_csx_table (gpuq, GPU 1) | mspost csx 표 (mean ± std) | tmp/gpuq/logs_mspost_csx_table.out · done/mspost_csx_table | 11-16 14:45 |
| q_mspost_cs1050 (gpuq, GPU 1) | [R1030] CineScene x1050 multi-seed 표 (cs 600 + csx 450 세그 병합) + APD | tmp/gpuq/logs_mspost_cs1050.out · done/mspost_cs1050 | 11-16 14:47 |
| q_r1030rc_tag (gpuq, GPU 0) | [R1030] ReCam 450 release tag 문장 | tmp/gpuq/logs_r1030rc_tag.out · done/r1030rc_tag | 11-16 14:54 |
| q_r1030rc_etss (gpuq, GPU 1) | [R1030] ReCam 450 E.T. A+OBB s42 | tmp/gpuq/logs_r1030rc_etss.out · done/r1030rc_etss | 11-16 14:54 |
| q_r1030rc_sota (gpuq, GPU 0) | [R1030] ReCam 450 E.T. release s42·GenDoP release s0 | tmp/gpuq/logs_r1030rc_sota.out · done/r1030rc_sota | 11-16 15:01 |
| q_r1030rc_gdv (gpuq, GPU 0) | [R1030] ReCam 450 GenDoP 영상 s0 (gendop 입력 뒤) | tmp/gpuq/logs_r1030rc_gdv.out · done/r1030rc_gdv | 11-16 15:23 |
| q_r1030rc_gcache (gpuq, GPU 0) | [R1030] ReCam 198 장면 ESDF·guidance scene bank | tmp/gpuq/logs_r1030rc_gcache.out · done/r1030rc_gcache | 11-16 15:55 |
| q_ms5rcx_pump (gpuq, GPU 1) | ms5 rcx 의존 펌프 (42 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5rcx_pump.out · done/ms5rcx_pump | 11-16 15:55 |
| q_ms5rcx_vlm (gpuq, GPU 2) | ms5 rcx VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5rcx_vlm.out · done/ms5rcx_vlm | 11-16 15:58 |
| q_ms5rcx_ours_s42_score (gpuq, GPU 3) | ms5 rcx ours s42 (기존) 채점 | tmp/gpuq/logs_ms5rcx_ours_s42_score.out · done/ms5rcx_ours_s42_score | 11-16 15:58 |
| q_ms5rcx_ours_s42_inv0 (gpuq, GPU 4) | ms5 rcx ours s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_ours_s42_inv0.out · done/ms5rcx_ours_s42_inv0 | 11-16 15:58 |
| q_ms5rcx_ours_s0_infer_score (gpuq, GPU 5) | ms5 rcx ours s0 추론+채점 | tmp/gpuq/logs_ms5rcx_ours_s0_infer_score.out · done/ms5rcx_ours_s0_infer_score | 11-16 15:58 |
| q_ms5rcx_ours_s1_infer_score (gpuq, GPU 1) | ms5 rcx ours s1 추론+채점 | tmp/gpuq/logs_ms5rcx_ours_s1_infer_score.out · done/ms5rcx_ours_s1_infer_score | 11-16 15:58 |
| q_ms5rcx_et_rel_s42_score (gpuq, GPU 3) | ms5 rcx et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5rcx_et_rel_s42_score.out · done/ms5rcx_et_rel_s42_score | 11-16 15:58 |
| q_ms5rcx_et_rel_s42_inv0 (gpuq, GPU 0) | ms5 rcx et_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_et_rel_s42_inv0.out · done/ms5rcx_et_rel_s42_inv0 | 11-16 15:58 |
| q_ms5rcx_et_rel_s0_infer_score (gpuq, GPU 4) | ms5 rcx et_rel s0 추론+채점 | tmp/gpuq/logs_ms5rcx_et_rel_s0_infer_score.out · done/ms5rcx_et_rel_s0_infer_score | 11-16 15:58 |
| q_ms5rcx_et_rel_s42_score (gpuq, GPU 3) | ms5 rcx et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5rcx_et_rel_s42_score.out · done/ms5rcx_et_rel_s42_score | 11-16 16:00 |
| q_ms5rcx_et_rel_s1_infer_score (gpuq, GPU 3) | ms5 rcx et_rel s1 추론+채점 | tmp/gpuq/logs_ms5rcx_et_rel_s1_infer_score.out · done/ms5rcx_et_rel_s1_infer_score | 11-16 16:00 |
| q_ms5rcx_et_ss300_s42_score (gpuq, GPU 3) | ms5 rcx et_ss300 s42 (기존) 채점 | tmp/gpuq/logs_ms5rcx_et_ss300_s42_score.out · done/ms5rcx_et_ss300_s42_score | 11-16 16:00 |
| q_ms5rcx_et_ss300_s42_inv0 (gpuq, GPU 5) | ms5 rcx et_ss300 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_et_ss300_s42_inv0.out · done/ms5rcx_et_ss300_s42_inv0 | 11-16 16:00 |
| q_ms5rcx_et_ss300_s0_infer_score (gpuq, GPU 1) | ms5 rcx et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5rcx_et_ss300_s0_infer_score.out · done/ms5rcx_et_ss300_s0_infer_score | 11-16 16:00 |
| q_ms5rcx_et_ss300_s1_infer_score (gpuq, GPU 3) | ms5 rcx et_ss300 s1 추론+채점 | tmp/gpuq/logs_ms5rcx_et_ss300_s1_infer_score.out · done/ms5rcx_et_ss300_s1_infer_score | 11-16 16:00 |
| q_ms5rcx_gd_rel_s42_infer_score (gpuq, GPU 1) | ms5 rcx gd_rel s42 추론+채점 | tmp/gpuq/logs_ms5rcx_gd_rel_s42_infer_score.out · done/ms5rcx_gd_rel_s42_infer_score | 11-16 16:00 |
| q_ms5rcx_gd_rel_s0_score (gpuq, GPU 4) | ms5 rcx gd_rel s0 (기존) 채점 | tmp/gpuq/logs_ms5rcx_gd_rel_s0_score.out · done/ms5rcx_gd_rel_s0_score | 11-16 16:00 |
| q_ms5rcx_gd_rel_s0_inv0 (gpuq, GPU 0) | ms5 rcx gd_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_gd_rel_s0_inv0.out · done/ms5rcx_gd_rel_s0_inv0 | 11-16 16:02 |
| q_ms5rcx_gd_rel_s1_infer_score (gpuq, GPU 3) | ms5 rcx gd_rel s1 추론+채점 | tmp/gpuq/logs_ms5rcx_gd_rel_s1_infer_score.out · done/ms5rcx_gd_rel_s1_infer_score | 11-16 16:02 |
| q_ms5rcx_gdv54_s42_infer_score (gpuq, GPU 3) | ms5 rcx gdv54 s42 추론+채점 | tmp/gpuq/logs_ms5rcx_gdv54_s42_infer_score.out · done/ms5rcx_gdv54_s42_infer_score | 11-16 16:08 |
| q_ms5rcx_gdv54_s0_score (gpuq, GPU 4) | ms5 rcx gdv54 s0 (기존) 채점 | tmp/gpuq/logs_ms5rcx_gdv54_s0_score.out · done/ms5rcx_gdv54_s0_score | 11-16 16:08 |
| q_ms5rcx_gt_sref_score (gpuq, GPU 4) | ms5 rcx gt sref (기존) 채점 | tmp/gpuq/logs_ms5rcx_gt_sref_score.out · done/ms5rcx_gt_sref_score | 11-16 16:08 |
| q_ms5rcx_srccam_sref_score (gpuq, GPU 3) | ms5 rcx srccam sref (기존) 채점 | tmp/gpuq/logs_ms5rcx_srccam_sref_score.out · done/ms5rcx_srccam_sref_score | 11-16 16:08 |
| q_ms5rcx_gdv54_s0_inv0 (gpuq, GPU 3) | ms5 rcx gdv54 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_gdv54_s0_inv0.out · done/ms5rcx_gdv54_s0_inv0 | 11-16 16:10 |
| q_ms5rcx_gdv54_s1_infer_score (gpuq, GPU 2) | ms5 rcx gdv54 s1 추론+채점 | tmp/gpuq/logs_ms5rcx_gdv54_s1_infer_score.out · done/ms5rcx_gdv54_s1_infer_score | 11-16 16:12 |
| q_ms5rcx_gt_sref_inv0 (gpuq, GPU 2) | ms5 rcx gt sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_gt_sref_inv0.out · done/ms5rcx_gt_sref_inv0 | 11-16 16:12 |
| q_ms5rcx_et_rel_s0_inv0 (gpuq, GPU 2) | ms5 rcx et_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_et_rel_s0_inv0.out · done/ms5rcx_et_rel_s0_inv0 | 11-16 16:12 |
| q_ms5rcx_et_rel_s1_inv0 (gpuq, GPU 2) | ms5 rcx et_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_et_rel_s1_inv0.out · done/ms5rcx_et_rel_s1_inv0 | 11-16 16:12 |
| q_ms5rcx_et_ss300_s1_inv0 (gpuq, GPU 1) | ms5 rcx et_ss300 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_et_ss300_s1_inv0.out · done/ms5rcx_et_ss300_s1_inv0 | 11-16 16:18 |
| q_ms5rcx_et_ss300_s0_inv0 (gpuq, GPU 5) | ms5 rcx et_ss300 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_et_ss300_s0_inv0.out · done/ms5rcx_et_ss300_s0_inv0 | 11-16 16:18 |
| q_ms5rcx_vlmfit_s42_infer_score (gpuq, GPU 1) | ms5 rcx vlmfit s42 추론+채점 | tmp/gpuq/logs_ms5rcx_vlmfit_s42_infer_score.out · done/ms5rcx_vlmfit_s42_infer_score | 11-16 16:18 |
| q_ms5rcx_vlmfit_s0_infer_score (gpuq, GPU 4) | ms5 rcx vlmfit s0 추론+채점 | tmp/gpuq/logs_ms5rcx_vlmfit_s0_infer_score.out · done/ms5rcx_vlmfit_s0_infer_score | 11-16 16:18 |
| q_ms5rcx_vlmfit_s1_infer_score (gpuq, GPU 5) | ms5 rcx vlmfit s1 추론+채점 | tmp/gpuq/logs_ms5rcx_vlmfit_s1_infer_score.out · done/ms5rcx_vlmfit_s1_infer_score | 11-16 16:18 |
| q_ms5rcx_srccam_sref_inv0 (gpuq, GPU 0) | ms5 rcx srccam sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_srccam_sref_inv0.out · done/ms5rcx_srccam_sref_inv0 | 11-16 16:23 |
| q_ms5rcx_gdv54_s42_inv0 (gpuq, GPU 3) | ms5 rcx gdv54 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_gdv54_s42_inv0.out · done/ms5rcx_gdv54_s42_inv0 | 11-16 16:23 |
| q_ms5rcx_ours_s0_inv0 (gpuq, GPU 4) | ms5 rcx ours s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_ours_s0_inv0.out · done/ms5rcx_ours_s0_inv0 | 11-16 16:25 |
| q_ms5rcx_ours_s1_inv0 (gpuq, GPU 4) | ms5 rcx ours s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_ours_s1_inv0.out · done/ms5rcx_ours_s1_inv0 | 11-16 16:25 |
| q_ms5rcx_gdv54_s1_inv0 (gpuq, GPU 5) | ms5 rcx gdv54 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_gdv54_s1_inv0.out · done/ms5rcx_gdv54_s1_inv0 | 11-16 16:27 |
| q_ms5rcx_vlmfit_s42_inv0 (gpuq, GPU 1) | ms5 rcx vlmfit s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_vlmfit_s42_inv0.out · done/ms5rcx_vlmfit_s42_inv0 | 11-16 16:27 |
| q_ms5rcx_vlmfit_s0_inv0 (gpuq, GPU 0) | ms5 rcx vlmfit s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_vlmfit_s0_inv0.out · done/ms5rcx_vlmfit_s0_inv0 | 11-16 16:29 |
| q_ms5rcx_vlmfit_s1_inv0 (gpuq, GPU 0) | ms5 rcx vlmfit s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_vlmfit_s1_inv0.out · done/ms5rcx_vlmfit_s1_inv0 | 11-16 16:29 |
| q_fig_redtrain_seeds (gpuq, GPU 3) | [figure] 빨간 기차 track_orbit_right_pedestal_up · Ours (TSG) seed 17 개 생성 + depth warp (다양성 figure) | tmp/gpuq/logs_fig_redtrain_seeds.out · done/fig_redtrain_seeds | 11-16 16:39 |
| q_r1031cs_clipgt (gpuq, GPU 1) | [R1031] CineScene x2100 새 325 장면 clip·gt + recon 조각 목록 | tmp/gpuq/logs_r1031cs_clipgt.out · done/r1031cs_clipgt | 11-16 16:39 |
| q_ms5rcx_gd_rel_s42_inv0 (gpuq, GPU 2) | ms5 rcx gd_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_gd_rel_s42_inv0.out · done/ms5rcx_gd_rel_s42_inv0 | 11-16 16:41 |
| q_ms5rcx_gd_rel_s1_inv0 (gpuq, GPU 2) | ms5 rcx gd_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx_gd_rel_s1_inv0.out · done/ms5rcx_gd_rel_s1_inv0 | 11-16 16:41 |
| q_r1031cs_recon_0 (gpuq, GPU 3) | [R1031] CineScene x2100 recon 조각 0/6 | tmp/gpuq/logs_r1031cs_recon_0.out · done/r1031cs_recon_0 | 11-16 16:50 |
| q_r1031cs_recon_1 (gpuq, GPU 1) | [R1031] CineScene x2100 recon 조각 1/6 | tmp/gpuq/logs_r1031cs_recon_1.out · done/r1031cs_recon_1 | 11-16 16:54 |
| q_r1031cs_recon_2 (gpuq, GPU 5) | [R1031] CineScene x2100 recon 조각 2/6 | tmp/gpuq/logs_r1031cs_recon_2.out · done/r1031cs_recon_2 | 11-16 16:54 |
| q_r1031cs_recon_3 (gpuq, GPU 4) | [R1031] CineScene x2100 recon 조각 3/6 | tmp/gpuq/logs_r1031cs_recon_3.out · done/r1031cs_recon_3 | 11-16 16:56 |
| q_r1031cs_recon_4 (gpuq, GPU 0) | [R1031] CineScene x2100 recon 조각 4/6 | tmp/gpuq/logs_r1031cs_recon_4.out · done/r1031cs_recon_4 | 11-16 17:00 |
| q_r1031cs_recon_5 (gpuq, GPU 2) | [R1031] CineScene x2100 recon 조각 5/6 | tmp/gpuq/logs_r1031cs_recon_5.out · done/r1031cs_recon_5 | 11-16 17:10 |
| q_ms5rcx_final (gpuq, GPU 3) | ms5 rcx diversity·표·symlink 정리 | tmp/gpuq/logs_ms5rcx_final.out · done/ms5rcx_final | 11-16 17:12 |
| q_r1030rc_mspost_setup (gpuq, GPU 1) | [R1030] ReCam 450 mspost view + steer·J3·post job 등록 | tmp/gpuq/logs_r1030rc_mspost_setup.out · done/r1030rc_mspost_setup | 11-16 17:14 |
| q_mspost_rcx_divpos (gpuq, GPU 1) | [R1030] ReCam 450 APD | tmp/gpuq/logs_mspost_rcx_divpos.out · done/mspost_rcx_divpos | 11-16 17:14 |
| q_mspost_rcx_s42_steer0 (gpuq, GPU 1) | mspost rcx s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s42_steer0.out · done/mspost_rcx_s42_steer0 | 11-16 17:16 |
| q_mspost_rcx_s42_steer1 (gpuq, GPU 1) | mspost rcx s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s42_steer1.out · done/mspost_rcx_s42_steer1 | 11-16 17:16 |
| q_mspost_rcx_s42_steer2 (gpuq, GPU 1) | mspost rcx s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s42_steer2.out · done/mspost_rcx_s42_steer2 | 11-16 17:16 |
| q_mspost_rcx_s42_steer3 (gpuq, GPU 1) | mspost rcx s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s42_steer3.out · done/mspost_rcx_s42_steer3 | 11-16 17:16 |
| q_mspost_rcx_s0_steer0 (gpuq, GPU 1) | mspost rcx s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s0_steer0.out · done/mspost_rcx_s0_steer0 | 11-16 17:16 |
| q_mspost_rcx_s0_steer1 (gpuq, GPU 1) | mspost rcx s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s0_steer1.out · done/mspost_rcx_s0_steer1 | 11-16 17:16 |
| q_mspost_rcx_s0_steer2 (gpuq, GPU 1) | mspost rcx s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s0_steer2.out · done/mspost_rcx_s0_steer2 | 11-16 17:16 |
| q_mspost_rcx_s0_steer3 (gpuq, GPU 1) | mspost rcx s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s0_steer3.out · done/mspost_rcx_s0_steer3 | 11-16 17:16 |
| q_mspost_rcx_s42_steerfin (gpuq, GPU 3) | mspost rcx s42 steer fullfin (CPU) | tmp/gpuq/logs_mspost_rcx_s42_steerfin.out · done/mspost_rcx_s42_steerfin | 11-16 17:18 |
| q_mspost_rcx_s0_steerfin (gpuq, GPU 3) | mspost rcx s0 steer fullfin (CPU) | tmp/gpuq/logs_mspost_rcx_s0_steerfin.out · done/mspost_rcx_s0_steerfin | 11-16 17:18 |
| q_mspost_rcx_s1_steer0 (gpuq, GPU 3) | mspost rcx s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s1_steer0.out · done/mspost_rcx_s1_steer0 | 11-16 17:18 |
| q_mspost_rcx_s1_steer1 (gpuq, GPU 3) | mspost rcx s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s1_steer1.out · done/mspost_rcx_s1_steer1 | 11-16 17:18 |
| q_mspost_rcx_s1_steer2 (gpuq, GPU 3) | mspost rcx s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s1_steer2.out · done/mspost_rcx_s1_steer2 | 11-16 17:18 |
| q_mspost_rcx_s1_steer3 (gpuq, GPU 3) | mspost rcx s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rcx_s1_steer3.out · done/mspost_rcx_s1_steer3 | 11-16 17:18 |
| q_mspost_rcx_s42_j3 (gpuq, GPU 3) | mspost rcx s42 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rcx_s42_j3.out · done/mspost_rcx_s42_j3 | 11-16 17:18 |
| q_mspost_rcx_s0_j3 (gpuq, GPU 4) | mspost rcx s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rcx_s0_j3.out · done/mspost_rcx_s0_j3 | 11-16 17:18 |
| q_mspost_rcx_s1_steerfin (gpuq, GPU 0) | mspost rcx s1 steer fullfin (CPU) | tmp/gpuq/logs_mspost_rcx_s1_steerfin.out · done/mspost_rcx_s1_steerfin | 11-16 17:20 |
| q_mspost_rcx_s1_j3 (gpuq, GPU 0) | mspost rcx s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rcx_s1_j3.out · done/mspost_rcx_s1_j3 | 11-16 17:20 |
| q_mspost_rcx_s42_post (gpuq, GPU 1) | mspost rcx s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rcx_s42_post.out · done/mspost_rcx_s42_post | 11-16 17:33 |
| q_mspost_rcx_s0_post (gpuq, GPU 3) | mspost rcx s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rcx_s0_post.out · done/mspost_rcx_s0_post | 11-16 17:35 |
| q_mspost_rcx_s1_post (gpuq, GPU 0) | mspost rcx s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rcx_s1_post.out · done/mspost_rcx_s1_post | 11-16 17:37 |
| q_r1031cs_sam3_0 (gpuq, GPU 2) | [R1031] CineScene x2100 SAM3 조각 0/6 | tmp/gpuq/logs_r1031cs_sam3_0.out · done/r1031cs_sam3_0 | 11-16 17:39 |
| q_r1031cs_sam3_1 (gpuq, GPU 4) | [R1031] CineScene x2100 SAM3 조각 1/6 | tmp/gpuq/logs_r1031cs_sam3_1.out · done/r1031cs_sam3_1 | 11-16 17:39 |
| q_r1031cs_sam3_2 (gpuq, GPU 5) | [R1031] CineScene x2100 SAM3 조각 2/6 | tmp/gpuq/logs_r1031cs_sam3_2.out · done/r1031cs_sam3_2 | 11-16 17:39 |
| q_r1031cs_sam3_3 (gpuq, GPU 0) | [R1031] CineScene x2100 SAM3 조각 3/6 | tmp/gpuq/logs_r1031cs_sam3_3.out · done/r1031cs_sam3_3 | 11-16 17:39 |
| q_r1031cs_sam3_4 (gpuq, GPU 1) | [R1031] CineScene x2100 SAM3 조각 4/6 | tmp/gpuq/logs_r1031cs_sam3_4.out · done/r1031cs_sam3_4 | 11-16 17:39 |
| q_r1031cs_sam3_5 (gpuq, GPU 3) | [R1031] CineScene x2100 SAM3 조각 5/6 | tmp/gpuq/logs_r1031cs_sam3_5.out · done/r1031cs_sam3_5 | 11-16 17:39 |
| q_r1031cs_prep (gpuq, GPU 2) | [R1031] CineScene x2100 recon 재시도·dynmask·geocalib·graph | tmp/gpuq/logs_r1031cs_prep.out · done/r1031cs_prep | 11-16 17:56 |
| q_r1031cs_prep (gpuq, GPU 2) | [R1031] CineScene x2100 recon 재시도·dynmask·geocalib·graph | tmp/gpuq/logs_r1031cs_prep.out · done/r1031cs_prep | 11-16 17:58 |
| q_r1031cs_prep (gpuq, GPU 2) | [R1031] CineScene x2100 recon 재시도·dynmask·geocalib·graph | tmp/gpuq/logs_r1031cs_prep.out · done/r1031cs_prep | 11-16 18:00 |
| q_r1031cs_prep (gpuq, GPU 2) | [R1031] CineScene x2100 recon 재시도·dynmask·geocalib·graph | tmp/gpuq/logs_r1031cs_prep.out · done/r1031cs_prep | 11-16 18:02 |
| q_mspost_rcx_table (gpuq, GPU 0) | mspost rcx 표 (mean ± std) | tmp/gpuq/logs_mspost_rcx_table.out · done/mspost_rcx_table | 11-16 18:06 |
| q_mspost_rc1050 (gpuq, GPU 0) | [R1030] ReCam x1050 multi-seed 표 (rc 600 + rcx 450) + APD | tmp/gpuq/logs_mspost_rc1050.out · done/mspost_rc1050 | 11-16 18:08 |
| q_r1031cs_fix (gpuq, GPU 0) | [R1031] recon OOM 14 장면 단독 재시도 → SAM3 빠진 장면 (skip_done) → prep 재등록 | tmp/gpuq/logs_r1031cs_fix.out · done/r1031cs_fix | 11-16 18:16 |
| q_fig_redtrain_orbit_seeds (gpuq, GPU 1) | [figure] 빨간 기차 덜 제약된 문장 (orbit right 만) Ours TSG seed 17 개 + warp | tmp/gpuq/logs_fig_redtrain_orbit_seeds.out · done/fig_redtrain_orbit_seeds | 11-16 18:24 |
| q_r1031cs_prep (gpuq, GPU 0) | [R1031] CineScene x2100 recon 재시도·dynmask·geocalib·graph | tmp/gpuq/logs_r1031cs_prep.out · done/r1031cs_prep | 11-16 18:28 |
| q_r1031cs_prep (gpuq, GPU 0) | [R1031] CineScene x2100 recon 재시도·dynmask·geocalib·graph | tmp/gpuq/logs_r1031cs_prep.out · done/r1031cs_prep | 11-16 18:30 |
| q_r1031rc_clipgt (gpuq, GPU 2) | [R1031] ReCam x2100 로컬 남은 167 장면 clip·gt | tmp/gpuq/logs_r1031rc_clipgt.out · done/r1031rc_clipgt | 11-16 18:36 |
| q_r1031rc_recon_0 (gpuq, GPU 2) | [R1031] ReCam x2100 recon 조각 0/6 (GPU 당 하나) | tmp/gpuq/logs_r1031rc_recon_0.out · done/r1031rc_recon_0 | 11-16 18:42 |
| q_r1031rc_recon_1 (gpuq, GPU 3) | [R1031] ReCam x2100 recon 조각 1/6 (GPU 당 하나) | tmp/gpuq/logs_r1031rc_recon_1.out · done/r1031rc_recon_1 | 11-16 18:42 |
| q_r1031rc_recon_2 (gpuq, GPU 4) | [R1031] ReCam x2100 recon 조각 2/6 (GPU 당 하나) | tmp/gpuq/logs_r1031rc_recon_2.out · done/r1031rc_recon_2 | 11-16 18:42 |
| q_r1031rc_recon_3 (gpuq, GPU 5) | [R1031] ReCam x2100 recon 조각 3/6 (GPU 당 하나) | tmp/gpuq/logs_r1031rc_recon_3.out · done/r1031rc_recon_3 | 11-16 18:42 |
| q_r1031rc_recon_4 (gpuq, GPU 1) | [R1031] ReCam x2100 recon 조각 4/6 (GPU 당 하나) | tmp/gpuq/logs_r1031rc_recon_4.out · done/r1031rc_recon_4 | 11-16 18:42 |
| q_r1031rc_recon_5 (gpuq, GPU 0) | [R1031] ReCam x2100 recon 조각 5/6 (GPU 당 하나) | tmp/gpuq/logs_r1031rc_recon_5.out · done/r1031rc_recon_5 | 11-16 18:50 |
| q_r1031cs_text (gpuq, GPU 0) | [R1031] CineScene x2100 VLM 서버 + desc·corpus·recap·subject | tmp/gpuq/logs_r1031cs_text.out · done/r1031cs_text | 11-16 19:05 |
| q_r1031rc_recon_fix_sam3 (gpuq, GPU 1) | [R1031] ReCam x2100 recon 남은 것 단독 재시도 → SAM3 | tmp/gpuq/logs_r1031rc_recon_fix_sam3.out · done/r1031rc_recon_fix_sam3 | 11-16 19:05 |
| q_scenecap_gen (gpuq, GPU 2) | [scenecap] CineSync 영상 6,075 편 장면 설명 (DynamicVerse scene caption 프롬프트, Qwen3-VL 한 장) | tmp/gpuq/logs_scenecap_gen.out · done/scenecap_gen | 11-16 19:11 |
| q_scenecap_gen (gpuq, GPU 2) | [scenecap] CineSync 영상 6,075 편 장면 설명 (DynamicVerse scene caption 프롬프트, Qwen3-VL 한 장) | tmp/gpuq/logs_scenecap_gen.out · done/scenecap_gen | 11-16 19:21 |
| q_ms5csx2_pump (gpuq, GPU 3) | ms5 csx2 의존 펌프 (42 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5csx2_pump.out · done/ms5csx2_pump | 11-16 19:23 |
| q_ms5csx2_vlm (gpuq, GPU 4) | ms5 csx2 VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5csx2_vlm.out · done/ms5csx2_vlm | 11-16 19:25 |
| q_r1031rc_prep (gpuq, GPU 1) | [R1031] ReCam x2100 dynmask·geocalib·graph | tmp/gpuq/logs_r1031rc_prep.out · done/r1031rc_prep | 11-16 19:31 |
| q_vram1_b1 (gpuq, GPU 3) | [측정] batch 1 · 장면 1 개 VRAM peak (Ours 추론/J3 · baseline steering) — GPU 한 장 단독 | tmp/gpuq/logs_vram1_b1.out · done/vram1_b1 | 11-16 19:48 |
| q_r1031cs_planadd (gpuq, GPU 0) | [R1031] CineScene x2100 relabel2 + 1050 선정 (x1050 분포 기준) | tmp/gpuq/logs_r1031cs_planadd.out · done/r1031cs_planadd | 11-16 19:54 |
| q_r1031cs_text2 (gpuq, GPU 0) | [R1031] CineScene x2100 relab·캡션·Molmo2·dense | tmp/gpuq/logs_r1031cs_text2.out · done/r1031cs_text2 | 11-16 19:58 |
| q_ms5csx2_vlm (gpuq, GPU 4) | ms5 csx2 VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5csx2_vlm.out · done/ms5csx2_vlm | 11-16 19:58 |
| q_r1031cs_planadd (gpuq, GPU 0) | [R1031] CineScene x2100 relabel2 + 1050 선정 (x1050 분포 기준) | tmp/gpuq/logs_r1031cs_planadd.out · done/r1031cs_planadd | 11-16 20:00 |
| q_r1031cs_text2 (gpuq, GPU 0) | [R1031] CineScene x2100 relab·캡션·Molmo2·dense | tmp/gpuq/logs_r1031cs_text2.out · done/r1031cs_text2 | 11-16 20:04 |
| q_ms5csx2_vlm (gpuq, GPU 2) | ms5 csx2 VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5csx2_vlm.out · done/ms5csx2_vlm | 11-16 20:04 |
| q_trainkeep_vlmtext (gpuq, GPU 2) | 빨간 배낭 e84b4586 seg 1~4 VLM 카메라 문장 (v6 최종 프롬프트) | tmp/gpuq/logs_trainkeep_vlmtext.out · done/trainkeep_vlmtext | 11-16 20:08 |
| q_r1031cs_ours (gpuq, GPU 0) | [R1031] CineScene x2100 sota prep·Ours s42·GT ref | tmp/gpuq/logs_r1031cs_ours.out · done/r1031cs_ours | 11-16 20:37 |
| q_ms5csx2_vlm (gpuq, GPU 2) | ms5 csx2 VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5csx2_vlm.out · done/ms5csx2_vlm | 11-16 20:37 |
| q_r1031rc_text (gpuq, GPU 1) | [R1031] ReCam x2100 로컬 167 장면 corpus·recap·VLM 지칭구·subject·relab (낮은 우선순위) | tmp/gpuq/logs_r1031rc_text.out · done/r1031rc_text | 11-16 20:47 |
| q_r1031cs_xprep (gpuq, GPU 2) | [R1031] CineScene x2100 gj3 xprep·scene bank + camsteer 경로 | tmp/gpuq/logs_r1031cs_xprep.out · done/r1031cs_xprep | 11-16 21:01 |
| q_r1031cs_tag (gpuq, GPU 0) | [R1031] CineScene x2100 release tag 문장 | tmp/gpuq/logs_r1031cs_tag.out · done/r1031cs_tag | 11-16 21:05 |
| q_r1031cs_etss (gpuq, GPU 3) | [R1031] CineScene x2100 E.T. A+OBB s42 | tmp/gpuq/logs_r1031cs_etss.out · done/r1031cs_etss | 11-16 21:05 |
| q_ms5csx2_pump (gpuq, GPU 4) | ms5 csx2 의존 펌프 (42 job 을 의존이 풀릴 때 queue 에 넣음, GPU 안 씀) | tmp/gpuq/logs_ms5csx2_pump.out · done/ms5csx2_pump | 11-16 21:07 |
| q_ms5csx2_ours_s42_score (gpuq, GPU 1) | ms5 csx2 ours s42 (기존) 채점 | tmp/gpuq/logs_ms5csx2_ours_s42_score.out · done/ms5csx2_ours_s42_score | 11-16 21:11 |
| q_ms5csx2_ours_s42_inv0 (gpuq, GPU 3) | ms5 csx2 ours s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_ours_s42_inv0.out · done/ms5csx2_ours_s42_inv0 | 11-16 21:11 |
| q_ms5csx2_ours_s0_infer_score (gpuq, GPU 5) | ms5 csx2 ours s0 추론+채점 | tmp/gpuq/logs_ms5csx2_ours_s0_infer_score.out · done/ms5csx2_ours_s0_infer_score | 11-16 21:11 |
| q_ms5csx2_ours_s1_infer_score (gpuq, GPU 4) | ms5 csx2 ours s1 추론+채점 | tmp/gpuq/logs_ms5csx2_ours_s1_infer_score.out · done/ms5csx2_ours_s1_infer_score | 11-16 21:11 |
| q_ms5csx2_et_ss300_s42_score (gpuq, GPU 1) | ms5 csx2 et_ss300 s42 (기존) 채점 | tmp/gpuq/logs_ms5csx2_et_ss300_s42_score.out · done/ms5csx2_et_ss300_s42_score | 11-16 21:11 |
| q_ms5csx2_et_ss300_s42_inv0 (gpuq, GPU 2) | ms5 csx2 et_ss300 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_et_ss300_s42_inv0.out · done/ms5csx2_et_ss300_s42_inv0 | 11-16 21:11 |
| q_ms5csx2_et_ss300_s0_infer_score (gpuq, GPU 3) | ms5 csx2 et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5csx2_et_ss300_s0_infer_score.out · done/ms5csx2_et_ss300_s0_infer_score | 11-16 21:11 |
| q_ms5csx2_et_ss300_s1_infer_score (gpuq, GPU 1) | ms5 csx2 et_ss300 s1 추론+채점 | tmp/gpuq/logs_ms5csx2_et_ss300_s1_infer_score.out · done/ms5csx2_et_ss300_s1_infer_score | 11-16 21:11 |
| q_ms5csx2_vlmfit_s42_infer_score (gpuq, GPU 1) | ms5 csx2 vlmfit s42 추론+채점 | tmp/gpuq/logs_ms5csx2_vlmfit_s42_infer_score.out · done/ms5csx2_vlmfit_s42_infer_score | 11-16 21:13 |
| q_ms5csx2_vlmfit_s0_infer_score (gpuq, GPU 5) | ms5 csx2 vlmfit s0 추론+채점 | tmp/gpuq/logs_ms5csx2_vlmfit_s0_infer_score.out · done/ms5csx2_vlmfit_s0_infer_score | 11-16 21:13 |
| q_ms5csx2_vlmfit_s1_infer_score (gpuq, GPU 4) | ms5 csx2 vlmfit s1 추론+채점 | tmp/gpuq/logs_ms5csx2_vlmfit_s1_infer_score.out · done/ms5csx2_vlmfit_s1_infer_score | 11-16 21:13 |
| q_ms5csx2_gt_sref_score (gpuq, GPU 3) | ms5 csx2 gt sref (기존) 채점 | tmp/gpuq/logs_ms5csx2_gt_sref_score.out · done/ms5csx2_gt_sref_score | 11-16 21:13 |
| q_ms5csx2_gt_sref_inv0 (gpuq, GPU 1) | ms5 csx2 gt sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_gt_sref_inv0.out · done/ms5csx2_gt_sref_inv0 | 11-16 21:13 |
| q_ms5csx2_srccam_sref_score (gpuq, GPU 2) | ms5 csx2 srccam sref (기존) 채점 | tmp/gpuq/logs_ms5csx2_srccam_sref_score.out · done/ms5csx2_srccam_sref_score | 11-16 21:13 |
| q_r1031cs_sota (gpuq, GPU 0) | [R1031] CineScene x2100 E.T. release s42·GenDoP release s0 | tmp/gpuq/logs_r1031cs_sota.out · done/r1031cs_sota | 11-16 21:15 |
| q_ms5csx2_vlmfit_s0_inv0 (gpuq, GPU 0) | ms5 csx2 vlmfit s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_vlmfit_s0_inv0.out · done/ms5csx2_vlmfit_s0_inv0 | 11-16 21:25 |
| q_ms5csx2_srccam_sref_inv0 (gpuq, GPU 0) | ms5 csx2 srccam sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_srccam_sref_inv0.out · done/ms5csx2_srccam_sref_inv0 | 11-16 21:25 |
| q_ms5csx2_et_ss300_s0_inv0 (gpuq, GPU 1) | ms5 csx2 et_ss300 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_et_ss300_s0_inv0.out · done/ms5csx2_et_ss300_s0_inv0 | 11-16 21:28 |
| q_ms5csx2_et_ss300_s1_inv0 (gpuq, GPU 3) | ms5 csx2 et_ss300 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_et_ss300_s1_inv0.out · done/ms5csx2_et_ss300_s1_inv0 | 11-16 21:28 |
| q_ms5csx2_vlmfit_s42_inv0 (gpuq, GPU 2) | ms5 csx2 vlmfit s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_vlmfit_s42_inv0.out · done/ms5csx2_vlmfit_s42_inv0 | 11-16 21:28 |
| q_ms5csx2_vlmfit_s1_inv0 (gpuq, GPU 4) | ms5 csx2 vlmfit s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_vlmfit_s1_inv0.out · done/ms5csx2_vlmfit_s1_inv0 | 11-16 21:32 |
| q_ms5csx2_ours_s0_inv0 (gpuq, GPU 5) | ms5 csx2 ours s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_ours_s0_inv0.out · done/ms5csx2_ours_s0_inv0 | 11-16 21:52 |
| q_ms5csx2_ours_s1_inv0 (gpuq, GPU 4) | ms5 csx2 ours s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_ours_s1_inv0.out · done/ms5csx2_ours_s1_inv0 | 11-16 21:54 |
| q_fig_redtrain_cudo_seeds (gpuq, GPU 5) | [figure] 빨간 기차 crane up + pull back 문장 Ours TSG seed 17 개 + warp | tmp/gpuq/logs_fig_redtrain_cudo_seeds.out · done/fig_redtrain_cudo_seeds | 11-16 22:16 |
| q_r1031cs_gdv (gpuq, GPU 2) | [R1031] CineScene x2100 GenDoP 영상 s0 (gendop 입력 뒤) | tmp/gpuq/logs_r1031cs_gdv.out · done/r1031cs_gdv | 11-16 22:16 |
| q_ms5csx2_et_rel_s42_score (gpuq, GPU 3) | ms5 csx2 et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5csx2_et_rel_s42_score.out · done/ms5csx2_et_rel_s42_score | 11-16 22:18 |
| q_ms5csx2_et_rel_s42_inv0 (gpuq, GPU 1) | ms5 csx2 et_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_et_rel_s42_inv0.out · done/ms5csx2_et_rel_s42_inv0 | 11-16 22:18 |
| q_ms5csx2_et_rel_s0_infer_score (gpuq, GPU 3) | ms5 csx2 et_rel s0 추론+채점 | tmp/gpuq/logs_ms5csx2_et_rel_s0_infer_score.out · done/ms5csx2_et_rel_s0_infer_score | 11-16 22:18 |
| q_ms5csx2_et_rel_s1_infer_score (gpuq, GPU 5) | ms5 csx2 et_rel s1 추론+채점 | tmp/gpuq/logs_ms5csx2_et_rel_s1_infer_score.out · done/ms5csx2_et_rel_s1_infer_score | 11-16 22:18 |
| q_ms5csx2_gd_rel_s42_infer_score (gpuq, GPU 2) | ms5 csx2 gd_rel s42 추론+채점 | tmp/gpuq/logs_ms5csx2_gd_rel_s42_infer_score.out · done/ms5csx2_gd_rel_s42_infer_score | 11-16 22:18 |
| q_ms5csx2_gd_rel_s0_score (gpuq, GPU 1) | ms5 csx2 gd_rel s0 (기존) 채점 | tmp/gpuq/logs_ms5csx2_gd_rel_s0_score.out · done/ms5csx2_gd_rel_s0_score | 11-16 22:18 |
| q_ms5csx2_gd_rel_s0_inv0 (gpuq, GPU 0) | ms5 csx2 gd_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_gd_rel_s0_inv0.out · done/ms5csx2_gd_rel_s0_inv0 | 11-16 22:18 |
| q_ms5csx2_gd_rel_s1_infer_score (gpuq, GPU 3) | ms5 csx2 gd_rel s1 추론+채점 | tmp/gpuq/logs_ms5csx2_gd_rel_s1_infer_score.out · done/ms5csx2_gd_rel_s1_infer_score | 11-16 22:18 |
| q_ms5csx2_et_rel_s0_inv0 (gpuq, GPU 3) | ms5 csx2 et_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_et_rel_s0_inv0.out · done/ms5csx2_et_rel_s0_inv0 | 11-16 22:33 |
| q_ms5csx2_et_rel_s1_inv0 (gpuq, GPU 4) | ms5 csx2 et_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_et_rel_s1_inv0.out · done/ms5csx2_et_rel_s1_inv0 | 11-16 22:33 |
| q_ms5csx2_gdv54_s42_infer_score (gpuq, GPU 2) | ms5 csx2 gdv54 s42 추론+채점 | tmp/gpuq/logs_ms5csx2_gdv54_s42_infer_score.out · done/ms5csx2_gdv54_s42_infer_score | 11-16 22:37 |
| q_ms5csx2_gdv54_s0_score (gpuq, GPU 2) | ms5 csx2 gdv54 s0 (기존) 채점 | tmp/gpuq/logs_ms5csx2_gdv54_s0_score.out · done/ms5csx2_gdv54_s0_score | 11-16 22:37 |
| q_ms5csx2_gdv54_s0_inv0 (gpuq, GPU 0) | ms5 csx2 gdv54 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_gdv54_s0_inv0.out · done/ms5csx2_gdv54_s0_inv0 | 11-16 22:37 |
| q_ms5csx2_gdv54_s1_infer_score (gpuq, GPU 2) | ms5 csx2 gdv54 s1 추론+채점 | tmp/gpuq/logs_ms5csx2_gdv54_s1_infer_score.out · done/ms5csx2_gdv54_s1_infer_score | 11-16 22:37 |
| q_ms5csx2_gdv54_s42_inv0 (gpuq, GPU 5) | ms5 csx2 gdv54 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_gdv54_s42_inv0.out · done/ms5csx2_gdv54_s42_inv0 | 11-16 22:59 |
| q_ms5csx2_gdv54_s1_inv0 (gpuq, GPU 2) | ms5 csx2 gdv54 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_gdv54_s1_inv0.out · done/ms5csx2_gdv54_s1_inv0 | 11-16 22:59 |
| q_ms5csx2_gd_rel_s42_inv0 (gpuq, GPU 1) | ms5 csx2 gd_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_gd_rel_s42_inv0.out · done/ms5csx2_gd_rel_s42_inv0 | 11-16 23:12 |
| q_ms5csx2_gd_rel_s1_inv0 (gpuq, GPU 1) | ms5 csx2 gd_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5csx2_gd_rel_s1_inv0.out · done/ms5csx2_gd_rel_s1_inv0 | 11-16 23:12 |
| q_fig_redtrain_track_s42 (gpuq, GPU 0) | [figure] 빨간 기차 track preset 27 종 (pull out·dolly out 제외) seed 42 — 손 문장 (VLM 스타일) | tmp/gpuq/logs_fig_redtrain_track_s42.out · done/fig_redtrain_track_s42 | 11-16 23:20 |
| q_fig_redtrain_track_s1 (gpuq, GPU 2) | [figure] 빨간 기차 track preset 27 종 (pull out·dolly out 제외) seed 1 — 손 문장 (VLM 스타일) | tmp/gpuq/logs_fig_redtrain_track_s1.out · done/fig_redtrain_track_s1 | 11-16 23:20 |
| q_fig_redtrain_track_s2 (gpuq, GPU 5) | [figure] 빨간 기차 track preset 27 종 (pull out·dolly out 제외) seed 2 — 손 문장 (VLM 스타일) | tmp/gpuq/logs_fig_redtrain_track_s2.out · done/fig_redtrain_track_s2 | 11-16 23:20 |
| q_r1031rc2_clipgt (gpuq, GPU 3) | [R1031] ReCam x2100 로컬 남은 257 장면 clip·gt [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_clipgt.out · done/r1031rc2_clipgt | 11-16 23:38 |
| q_r1031rc2_recon_0 (gpuq, GPU 3) | [R1031] ReCam x2100 recon 조각 0/6 (GPU 당 하나) [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_recon_0.out · done/r1031rc2_recon_0 | 11-16 23:46 |
| q_r1031rc2_recon_1 (gpuq, GPU 4) | [R1031] ReCam x2100 recon 조각 1/6 (GPU 당 하나) [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_recon_1.out · done/r1031rc2_recon_1 | 11-16 23:46 |
| q_r1031rc2_recon_2 (gpuq, GPU 0) | [R1031] ReCam x2100 recon 조각 2/6 (GPU 당 하나) [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_recon_2.out · done/r1031rc2_recon_2 | 11-16 23:46 |
| q_r1031rc2_recon_3 (gpuq, GPU 5) | [R1031] ReCam x2100 recon 조각 3/6 (GPU 당 하나) [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_recon_3.out · done/r1031rc2_recon_3 | 11-16 23:50 |
| q_r1031rc2_recon_4 (gpuq, GPU 2) | [R1031] ReCam x2100 recon 조각 4/6 (GPU 당 하나) [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_recon_4.out · done/r1031rc2_recon_4 | 11-16 23:52 |
| q_r1031rc2_recon_5 (gpuq, GPU 0) | [R1031] ReCam x2100 recon 조각 5/6 (GPU 당 하나) [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_recon_5.out · done/r1031rc2_recon_5 | 11-17 00:07 |
| q_ms5csx2_final (gpuq, GPU 1) | ms5 csx2 diversity·표·symlink 정리 | tmp/gpuq/logs_ms5csx2_final.out · done/ms5csx2_final | 11-17 00:17 |
| q_mspost_csx2_divpos (gpuq, GPU 1) | [R1031] CineScene x2100 확장분 APD | tmp/gpuq/logs_mspost_csx2_divpos.out · done/mspost_csx2_divpos | 11-17 00:19 |
| q_r1031cs_xprep (gpuq, GPU 1) | [R1031] CineScene x2100 gj3 xprep·scene bank + camsteer 경로 [11-17 heredoc 를 스크립트로 — 첫 기동이 로그 없이 실패] | tmp/gpuq/logs_r1031cs_xprep.out · done/r1031cs_xprep | 11-17 00:21 |
| q_r1031cs_mspost_setup (gpuq, GPU 0) | [R1031] CineScene x2100 mspost view + steer·J3·post 등록 | tmp/gpuq/logs_r1031cs_mspost_setup.out · done/r1031cs_mspost_setup | 11-17 00:29 |
| q_r1031rc2_recon_fix_sam3 (gpuq, GPU 0) | [R1031] ReCam x2100 recon 남은 것 단독 재시도 → SAM3 [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_recon_fix_sam3.out · done/r1031rc2_recon_fix_sam3 | 11-17 00:29 |
| q_mspost_csx2_s42_steer0 (gpuq, GPU 1) | mspost csx2 s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s42_steer0.out · done/mspost_csx2_s42_steer0 | 11-17 00:31 |
| q_mspost_csx2_s42_steer1 (gpuq, GPU 1) | mspost csx2 s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s42_steer1.out · done/mspost_csx2_s42_steer1 | 11-17 00:31 |
| q_mspost_csx2_s42_steer2 (gpuq, GPU 1) | mspost csx2 s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s42_steer2.out · done/mspost_csx2_s42_steer2 | 11-17 00:31 |
| q_mspost_csx2_s42_steer3 (gpuq, GPU 1) | mspost csx2 s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s42_steer3.out · done/mspost_csx2_s42_steer3 | 11-17 00:31 |
| q_mspost_csx2_s0_steer0 (gpuq, GPU 1) | mspost csx2 s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s0_steer0.out · done/mspost_csx2_s0_steer0 | 11-17 00:31 |
| q_mspost_csx2_s0_steer1 (gpuq, GPU 1) | mspost csx2 s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s0_steer1.out · done/mspost_csx2_s0_steer1 | 11-17 00:31 |
| q_mspost_csx2_s0_steer2 (gpuq, GPU 1) | mspost csx2 s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s0_steer2.out · done/mspost_csx2_s0_steer2 | 11-17 00:31 |
| q_mspost_csx2_s0_steer3 (gpuq, GPU 1) | mspost csx2 s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s0_steer3.out · done/mspost_csx2_s0_steer3 | 11-17 00:31 |
| q_mspost_csx2_s42_steerfin (gpuq, GPU 1) | mspost csx2 s42 steer fullfin (CPU) | tmp/gpuq/logs_mspost_csx2_s42_steerfin.out · done/mspost_csx2_s42_steerfin | 11-17 00:33 |
| q_mspost_csx2_s0_steerfin (gpuq, GPU 1) | mspost csx2 s0 steer fullfin (CPU) | tmp/gpuq/logs_mspost_csx2_s0_steerfin.out · done/mspost_csx2_s0_steerfin | 11-17 00:33 |
| q_mspost_csx2_s1_steer0 (gpuq, GPU 1) | mspost csx2 s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s1_steer0.out · done/mspost_csx2_s1_steer0 | 11-17 00:33 |
| q_mspost_csx2_s1_steer1 (gpuq, GPU 1) | mspost csx2 s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s1_steer1.out · done/mspost_csx2_s1_steer1 | 11-17 00:33 |
| q_mspost_csx2_s1_steer2 (gpuq, GPU 1) | mspost csx2 s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s1_steer2.out · done/mspost_csx2_s1_steer2 | 11-17 00:33 |
| q_mspost_csx2_s1_steer3 (gpuq, GPU 1) | mspost csx2 s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_csx2_s1_steer3.out · done/mspost_csx2_s1_steer3 | 11-17 00:33 |
| q_mspost_csx2_s42_j3 (gpuq, GPU 1) | mspost csx2 s42 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_csx2_s42_j3.out · done/mspost_csx2_s42_j3 | 11-17 00:33 |
| q_mspost_csx2_s0_j3 (gpuq, GPU 2) | mspost csx2 s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_csx2_s0_j3.out · done/mspost_csx2_s0_j3 | 11-17 00:33 |
| q_mspost_csx2_s1_steerfin (gpuq, GPU 3) | mspost csx2 s1 steer fullfin (CPU) | tmp/gpuq/logs_mspost_csx2_s1_steerfin.out · done/mspost_csx2_s1_steerfin | 11-17 00:35 |
| q_mspost_csx2_s1_j3 (gpuq, GPU 3) | mspost csx2 s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_csx2_s1_j3.out · done/mspost_csx2_s1_j3 | 11-17 00:35 |
| q_r1031rc2_sam3_x1 (gpuq, GPU 4) | [R1031] ReCam add2 SAM3 보조 shard 1/4 (fix_sam3 가 1 shard 로 257 장면 순차 → 유휴 GPU 로 병렬, skip_done) | tmp/gpuq/logs_r1031rc2_sam3_x1.out · done/r1031rc2_sam3_x1 | 11-17 00:39 |
| q_r1031rc2_sam3_x2 (gpuq, GPU 5) | [R1031] ReCam add2 SAM3 보조 shard 2/4 (fix_sam3 가 1 shard 로 257 장면 순차 → 유휴 GPU 로 병렬, skip_done) | tmp/gpuq/logs_r1031rc2_sam3_x2.out · done/r1031rc2_sam3_x2 | 11-17 00:39 |
| q_r1031rc2_sam3_x3 (gpuq, GPU 4) | [R1031] ReCam add2 SAM3 보조 shard 3/4 (fix_sam3 가 1 shard 로 257 장면 순차 → 유휴 GPU 로 병렬, skip_done) | tmp/gpuq/logs_r1031rc2_sam3_x3.out · done/r1031rc2_sam3_x3 | 11-17 00:39 |
| q_mspost_csx2_s42_post (gpuq, GPU 1) | mspost csx2 s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_csx2_s42_post.out · done/mspost_csx2_s42_post | 11-17 01:10 |
| q_mspost_csx2_s0_post (gpuq, GPU 0) | mspost csx2 s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_csx2_s0_post.out · done/mspost_csx2_s0_post | 11-17 01:12 |
| q_r1031rc2_prep (gpuq, GPU 2) | [R1031] ReCam x2100 dynmask·geocalib·graph [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_prep.out · done/r1031rc2_prep | 11-17 01:12 |
| q_mspost_csx2_s1_post (gpuq, GPU 3) | mspost csx2 s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_csx2_s1_post.out · done/mspost_csx2_s1_post | 11-17 01:14 |
| train1 (screen) | GPU 1·2 | R1032 GenDoP 영상+CLIP 학습 → tmp/r1032/train.log, 정상 = 'Train epoch' 증가, 끝 = '[r937] DONE' | 11-17 01:4x |
| train3 (screen) | GPU 3 | ablation novae 학습 → tmp/datascale/train_abl_novae.log, 정상 = Epoch 증가 | 11-17 02:1x |
| q_r1033_track_0 (gpuq, GPU 4) | [R1033] v6 subject CoTracker3 (query 0·12·24·36·48) shard 0/8 — GPU 4·5 만, ReCam 보다 낮은 우선순위 | tmp/gpuq/logs_r1033_track_0.out · done/r1033_track_0 | 11-17 02:33 |
| q_r1033_track_1 (gpuq, GPU 5) | [R1033] v6 subject CoTracker3 (query 0·12·24·36·48) shard 1/8 — GPU 4·5 만, ReCam 보다 낮은 우선순위 | tmp/gpuq/logs_r1033_track_1.out · done/r1033_track_1 | 11-17 02:33 |
| q_r1033_track_2 (gpuq, GPU 4) | [R1033] v6 subject CoTracker3 (query 0·12·24·36·48) shard 2/8 — GPU 4·5 만, ReCam 보다 낮은 우선순위 | tmp/gpuq/logs_r1033_track_2.out · done/r1033_track_2 | 11-17 02:33 |
| q_r1033_track_3 (gpuq, GPU 5) | [R1033] v6 subject CoTracker3 (query 0·12·24·36·48) shard 3/8 — GPU 4·5 만, ReCam 보다 낮은 우선순위 | tmp/gpuq/logs_r1033_track_3.out · done/r1033_track_3 | 11-17 02:33 |
| q_r1033_track_4 (gpuq, GPU 4) | [R1033] v6 subject CoTracker3 (query 0·12·24·36·48) shard 4/8 — GPU 4·5 만, ReCam 보다 낮은 우선순위 | tmp/gpuq/logs_r1033_track_4.out · done/r1033_track_4 | 11-17 02:33 |
| q_r1033_track_5 (gpuq, GPU 5) | [R1033] v6 subject CoTracker3 (query 0·12·24·36·48) shard 5/8 — GPU 4·5 만, ReCam 보다 낮은 우선순위 | tmp/gpuq/logs_r1033_track_5.out · done/r1033_track_5 | 11-17 02:33 |
| q_r1033_track_6 (gpuq, GPU 4) | [R1033] v6 subject CoTracker3 (query 0·12·24·36·48) shard 6/8 — GPU 4·5 만, ReCam 보다 낮은 우선순위 | tmp/gpuq/logs_r1033_track_6.out · done/r1033_track_6 | 11-17 02:33 |
| q_r1033_track_7 (gpuq, GPU 5) | [R1033] v6 subject CoTracker3 (query 0·12·24·36·48) shard 7/8 — GPU 4·5 만, ReCam 보다 낮은 우선순위 | tmp/gpuq/logs_r1033_track_7.out · done/r1033_track_7 | 11-17 02:33 |
| q_ms5csx2_ours_s42_score_r2 (gpuq, GPU 5) | [R1031] csx2 ours s42 채점 재실행 — 21:13 tagclatr 가 tag 문장 (r1031cs_tag 21:14) 전에 돌아 @tag/preds.npy 없음 → s42 post 대기 | tmp/gpuq/logs_ms5csx2_ours_s42_score_r2.out · done/ms5csx2_ours_s42_score_r2 | 11-17 02:46 |
| q_ms5csx2_et_ss300_s42_score_r2 (gpuq, GPU 4) | [R1031] csx2 et_ss300 s42 채점 재실행 — 21:13 tagclatr 가 tag 문장 (r1031cs_tag 21:14) 전에 돌아 @tag/preds.npy 없음 → s42 post 대기 | tmp/gpuq/logs_ms5csx2_et_ss300_s42_score_r2.out · done/ms5csx2_et_ss300_s42_score_r2 | 11-17 02:50 |
| q_mspost_csx2_table (gpuq, GPU 4) | mspost csx2 표 (mean ± std) | tmp/gpuq/logs_mspost_csx2_table.out · done/mspost_csx2_table | 11-17 03:49 |
| q_mspost_cs2100 (gpuq, GPU 5) | [R1031] CineScene x2100 multi-seed 표 (x1050 + csx2) + APD | tmp/gpuq/logs_mspost_cs2100.out · done/mspost_cs2100 | 11-17 03:51 |
| q_r1031rc2_text (gpuq, GPU 4) | [R1031] ReCam x2100 로컬 257 장면 corpus·recap·VLM 지칭구·subject·relab (낮은 우선순위) [add2 · 11-16 새 다운로드 257 장면] | tmp/gpuq/logs_r1031rc2_text.out · done/r1031rc2_text | 11-17 04:04 |
| q_r1031rcx2_text2 (gpuq, GPU 4) | [R1031] ReCam x2100 합본 Molmo2·dense 캐시 | tmp/gpuq/logs_r1031rcx2_text2.out · done/r1031rcx2_text2 | 11-17 05:33 |
| q_ms5rcx2_pump (gpuq, GPU 5) | [R1031] ms5 rcx2 pump (의존 풀린 job 을 큐에) | tmp/gpuq/logs_ms5rcx2_pump.out · done/ms5rcx2_pump | 11-17 05:33 |
| q_r1031rcx2_ours (gpuq, GPU 4) | [R1031] ReCam x2100 Ours s42·ref·clip | tmp/gpuq/logs_r1031rcx2_ours.out · done/r1031rcx2_ours | 11-17 05:35 |
| q_r1031rcx2_ours (gpuq, GPU 4) | [R1031] ReCam x2100 Ours s42·ref·clip | tmp/gpuq/logs_r1031rcx2_ours.out · done/r1031rcx2_ours | 11-17 05:37 |
| q_r1031rcx2_ours (gpuq, GPU 4) | [R1031] ReCam x2100 Ours s42·ref·clip | tmp/gpuq/logs_r1031rcx2_ours.out · done/r1031rcx2_ours | 11-17 05:39 |
| q_r1031rcx2_ours (gpuq, GPU 4) | [R1031] ReCam x2100 Ours s42·ref·clip | tmp/gpuq/logs_r1031rcx2_ours.out · done/r1031rcx2_ours | 11-17 05:42 |
| q_r1031rcx2_tag (gpuq, GPU 4) | [R1031] ReCam x2100 tag 문장 | tmp/gpuq/logs_r1031rcx2_tag.out · done/r1031rcx2_tag | 11-17 05:44 |
| q_r1031rcx2_etss (gpuq, GPU 5) | [R1031] ReCam x2100 E.T. A+OBB | tmp/gpuq/logs_r1031rcx2_etss.out · done/r1031rcx2_etss | 11-17 05:44 |
| q_r1031rcx2_xprep (gpuq, GPU 5) | [R1031] ReCam x2100 gj3 xprep·gcache·rccs_paths_x | tmp/gpuq/logs_r1031rcx2_xprep.out · done/r1031rcx2_xprep | 11-17 05:44 |
| q_r1031rcx2_tag (gpuq, GPU 4) | [R1031] ReCam x2100 tag 문장 | tmp/gpuq/logs_r1031rcx2_tag.out · done/r1031rcx2_tag | 11-17 05:46 |
| q_r1031rcx2_etss (gpuq, GPU 5) | [R1031] ReCam x2100 E.T. A+OBB | tmp/gpuq/logs_r1031rcx2_etss.out · done/r1031rcx2_etss | 11-17 05:46 |
| q_r1031rcx2_xprep (gpuq, GPU 5) | [R1031] ReCam x2100 gj3 xprep·gcache·rccs_paths_x | tmp/gpuq/logs_r1031rcx2_xprep.out · done/r1031rcx2_xprep | 11-17 05:46 |
| q_r1031rcx2_tag (gpuq, GPU 4) | [R1031] ReCam x2100 tag 문장 | tmp/gpuq/logs_r1031rcx2_tag.out · done/r1031rcx2_tag | 11-17 05:48 |
| q_r1031rcx2_etss (gpuq, GPU 5) | [R1031] ReCam x2100 E.T. A+OBB | tmp/gpuq/logs_r1031rcx2_etss.out · done/r1031rcx2_etss | 11-17 05:48 |
| q_r1031rcx2_xprep (gpuq, GPU 5) | [R1031] ReCam x2100 gj3 xprep·gcache·rccs_paths_x | tmp/gpuq/logs_r1031rcx2_xprep.out · done/r1031rcx2_xprep | 11-17 05:48 |
| q_r1031rcx2_tag (gpuq, GPU 4) | [R1031] ReCam x2100 tag 문장 | tmp/gpuq/logs_r1031rcx2_tag.out · done/r1031rcx2_tag | 11-17 05:50 |
| q_r1031rcx2_etss (gpuq, GPU 5) | [R1031] ReCam x2100 E.T. A+OBB | tmp/gpuq/logs_r1031rcx2_etss.out · done/r1031rcx2_etss | 11-17 05:50 |
| q_r1031rcx2_xprep (gpuq, GPU 5) | [R1031] ReCam x2100 gj3 xprep·gcache·rccs_paths_x | tmp/gpuq/logs_r1031rcx2_xprep.out · done/r1031rcx2_xprep | 11-17 05:50 |
| q_r1031rcx2_sota (gpuq, GPU 4) | [R1031] ReCam x2100 E.T.·GenDoP release | tmp/gpuq/logs_r1031rcx2_sota.out · done/r1031rcx2_sota | 11-17 05:52 |
| q_r1031rcx2_sota (gpuq, GPU 4) | [R1031] ReCam x2100 E.T.·GenDoP release | tmp/gpuq/logs_r1031rcx2_sota.out · done/r1031rcx2_sota | 11-17 05:54 |
| q_r1031rcx2_sota (gpuq, GPU 4) | [R1031] ReCam x2100 E.T.·GenDoP release | tmp/gpuq/logs_r1031rcx2_sota.out · done/r1031rcx2_sota | 11-17 05:56 |
| q_r1031rcx2_sota (gpuq, GPU 4) | [R1031] ReCam x2100 E.T.·GenDoP release | tmp/gpuq/logs_r1031rcx2_sota.out · done/r1031rcx2_sota | 11-17 05:58 |
| q_r1031rcx2_gdv (gpuq, GPU 4) | [R1031] ReCam x2100 GenDoP 영상 | tmp/gpuq/logs_r1031rcx2_gdv.out · done/r1031rcx2_gdv | 11-17 06:00 |
| q_r1031rcx2_gdv (gpuq, GPU 4) | [R1031] ReCam x2100 GenDoP 영상 | tmp/gpuq/logs_r1031rcx2_gdv.out · done/r1031rcx2_gdv | 11-17 06:02 |
| q_r1031rcx2_gdv (gpuq, GPU 4) | [R1031] ReCam x2100 GenDoP 영상 | tmp/gpuq/logs_r1031rcx2_gdv.out · done/r1031rcx2_gdv | 11-17 06:04 |
| q_r1031rcx2_gdv (gpuq, GPU 4) | [R1031] ReCam x2100 GenDoP 영상 | tmp/gpuq/logs_r1031rcx2_gdv.out · done/r1031rcx2_gdv | 11-17 06:06 |
| q_ms5rcx2_final (gpuq, GPU 4) | ms5 rcx2 diversity·표·symlink 정리 | tmp/gpuq/logs_ms5rcx2_final.out · done/ms5rcx2_final | 11-17 09:21 |
| q_r1031rcx2_mspost_setup (gpuq, GPU 4) | [R1031] mspost rcx2 view·enqueue | tmp/gpuq/logs_r1031rcx2_mspost_setup.out · done/r1031rcx2_mspost_setup | 11-17 09:23 |
| q_mspost_rcx2_divpos (gpuq, GPU 4) | [R1031] mspost rcx2 APD | tmp/gpuq/logs_mspost_rcx2_divpos.out · done/mspost_rcx2_divpos | 11-17 09:23 |
| q_r1031rcx2_mspost_setup (gpuq, GPU 4) | [R1031] mspost rcx2 view·enqueue | tmp/gpuq/logs_r1031rcx2_mspost_setup.out · done/r1031rcx2_mspost_setup | 11-17 09:25 |
| q_mspost_rcx2_divpos (gpuq, GPU 4) | [R1031] mspost rcx2 APD | tmp/gpuq/logs_mspost_rcx2_divpos.out · done/mspost_rcx2_divpos | 11-17 09:25 |
| q_r1031rcx2_mspost_setup (gpuq, GPU 4) | [R1031] mspost rcx2 view·enqueue | tmp/gpuq/logs_r1031rcx2_mspost_setup.out · done/r1031rcx2_mspost_setup | 11-17 09:27 |
| q_mspost_rcx2_divpos (gpuq, GPU 4) | [R1031] mspost rcx2 APD | tmp/gpuq/logs_mspost_rcx2_divpos.out · done/mspost_rcx2_divpos | 11-17 09:27 |
| q_r1031rcx2_mspost_setup (gpuq, GPU 4) | [R1031] mspost rcx2 view·enqueue | tmp/gpuq/logs_r1031rcx2_mspost_setup.out · done/r1031rcx2_mspost_setup | 11-17 09:29 |
| q_mspost_rcx2_divpos (gpuq, GPU 4) | [R1031] mspost rcx2 APD | tmp/gpuq/logs_mspost_rcx2_divpos.out · done/mspost_rcx2_divpos | 11-17 09:29 |
| q_r1031rcx2_vlmcap (gpuq, GPU 4) | [R1031] ReCam x2100 합본 VLM 카메라 문장 (prompts_vlm_relab, cap_src = prompts_v2_relab) — 빠졌던 단계 | tmp/gpuq/logs_r1031rcx2_vlmcap.out · done/r1031rcx2_vlmcap | 11-17 10:20 |
| q_ms5rcx2_pump (gpuq, GPU 5) | [R1031] ms5 rcx2 pump (의존 풀린 job 을 큐에) | tmp/gpuq/logs_ms5rcx2_pump.out · done/ms5rcx2_pump | 11-17 10:20 |
| q_r1031rcx2_text2 (gpuq, GPU 4) | [R1031] ReCam x2100 합본 Molmo2·dense 캐시 | tmp/gpuq/logs_r1031rcx2_text2.out · done/r1031rcx2_text2 | 11-17 10:29 |
| q_r1031rcx2_ours (gpuq, GPU 4) | [R1031] ReCam x2100 Ours s42·ref·clip | tmp/gpuq/logs_r1031rcx2_ours.out · done/r1031rcx2_ours | 11-17 11:04 |
| q_ms5rcx2_vlm (gpuq, GPU 5) | ms5 rcx2 VLM preset seed 5 개 (Qwen3-VL 서버 하나) | tmp/gpuq/logs_ms5rcx2_vlm.out · done/ms5rcx2_vlm | 11-17 11:04 |
| q_r1031rcx2_tag (gpuq, GPU 4) | [R1031] ReCam x2100 tag 문장 | tmp/gpuq/logs_r1031rcx2_tag.out · done/r1031rcx2_tag | 11-17 11:50 |
| q_r1031rcx2_etss (gpuq, GPU 5) | [R1031] ReCam x2100 E.T. A+OBB | tmp/gpuq/logs_r1031rcx2_etss.out · done/r1031rcx2_etss | 11-17 11:50 |
| q_r1031rcx2_xprep (gpuq, GPU 5) | [R1031] ReCam x2100 gj3 xprep·gcache·rccs_paths_x | tmp/gpuq/logs_r1031rcx2_xprep.out · done/r1031rcx2_xprep | 11-17 11:50 |
| q_ms5rcx2_ours_s42_score (gpuq, GPU 5) | ms5 rcx2 ours s42 (기존) 채점 | tmp/gpuq/logs_ms5rcx2_ours_s42_score.out · done/ms5rcx2_ours_s42_score | 11-17 11:58 |
| q_ms5rcx2_ours_s42_inv0 (gpuq, GPU 5) | ms5 rcx2 ours s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_ours_s42_inv0.out · done/ms5rcx2_ours_s42_inv0 | 11-17 11:58 |
| q_ms5rcx2_et_ss300_s42_score (gpuq, GPU 2) | ms5 rcx2 et_ss300 s42 (기존) 채점 | tmp/gpuq/logs_ms5rcx2_et_ss300_s42_score.out · done/ms5rcx2_et_ss300_s42_score | 11-17 11:58 |
| q_ms5rcx2_et_ss300_s42_inv0 (gpuq, GPU 1) | ms5 rcx2 et_ss300 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_et_ss300_s42_inv0.out · done/ms5rcx2_et_ss300_s42_inv0 | 11-17 11:58 |
| q_ms5rcx2_et_ss300_s0_infer_score (gpuq, GPU 5) | ms5 rcx2 et_ss300 s0 추론+채점 | tmp/gpuq/logs_ms5rcx2_et_ss300_s0_infer_score.out · done/ms5rcx2_et_ss300_s0_infer_score | 11-17 11:58 |
| q_ms5rcx2_et_ss300_s1_infer_score (gpuq, GPU 3) | ms5 rcx2 et_ss300 s1 추론+채점 | tmp/gpuq/logs_ms5rcx2_et_ss300_s1_infer_score.out · done/ms5rcx2_et_ss300_s1_infer_score | 11-17 11:58 |
| q_ms5rcx2_vlmfit_s42_infer_score (gpuq, GPU 0) | ms5 rcx2 vlmfit s42 추론+채점 | tmp/gpuq/logs_ms5rcx2_vlmfit_s42_infer_score.out · done/ms5rcx2_vlmfit_s42_infer_score | 11-17 11:58 |
| q_ms5rcx2_gt_sref_score (gpuq, GPU 2) | ms5 rcx2 gt sref (기존) 채점 | tmp/gpuq/logs_ms5rcx2_gt_sref_score.out · done/ms5rcx2_gt_sref_score | 11-17 11:58 |
| q_ms5rcx2_srccam_sref_score (gpuq, GPU 5) | ms5 rcx2 srccam sref (기존) 채점 | tmp/gpuq/logs_ms5rcx2_srccam_sref_score.out · done/ms5rcx2_srccam_sref_score | 11-17 12:00 |
| q_r1031rcx2_sota (gpuq, GPU 4) | [R1031] ReCam x2100 E.T.·GenDoP release | tmp/gpuq/logs_r1031rcx2_sota.out · done/r1031rcx2_sota | 11-17 12:02 |
| q_ms5rcx2_ours_s0_infer_score (gpuq, GPU 4) | ms5 rcx2 ours s0 추론+채점 | tmp/gpuq/logs_ms5rcx2_ours_s0_infer_score.out · done/ms5rcx2_ours_s0_infer_score | 11-17 12:02 |
| q_ms5rcx2_vlmfit_s0_infer_score (gpuq, GPU 2) | ms5 rcx2 vlmfit s0 추론+채점 | tmp/gpuq/logs_ms5rcx2_vlmfit_s0_infer_score.out · done/ms5rcx2_vlmfit_s0_infer_score | 11-17 12:15 |
| q_ms5rcx2_vlmfit_s1_infer_score (gpuq, GPU 0) | ms5 rcx2 vlmfit s1 추론+채점 | tmp/gpuq/logs_ms5rcx2_vlmfit_s1_infer_score.out · done/ms5rcx2_vlmfit_s1_infer_score | 11-17 12:15 |
| q_ms5rcx2_gt_sref_inv0 (gpuq, GPU 5) | ms5 rcx2 gt sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_gt_sref_inv0.out · done/ms5rcx2_gt_sref_inv0 | 11-17 12:19 |
| q_ms5rcx2_vlmfit_s42_inv0 (gpuq, GPU 5) | ms5 rcx2 vlmfit s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_vlmfit_s42_inv0.out · done/ms5rcx2_vlmfit_s42_inv0 | 11-17 12:19 |
| q_ms5rcx2_srccam_sref_inv0 (gpuq, GPU 3) | ms5 rcx2 srccam sref SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_srccam_sref_inv0.out · done/ms5rcx2_srccam_sref_inv0 | 11-17 12:19 |
| q_ms5rcx2_et_ss300_s0_inv0 (gpuq, GPU 4) | ms5 rcx2 et_ss300 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_et_ss300_s0_inv0.out · done/ms5rcx2_et_ss300_s0_inv0 | 11-17 12:23 |
| q_ms5rcx2_et_ss300_s1_inv0 (gpuq, GPU 2) | ms5 rcx2 et_ss300 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_et_ss300_s1_inv0.out · done/ms5rcx2_et_ss300_s1_inv0 | 11-17 12:29 |
| q_ms5rcx2_vlmfit_s1_inv0 (gpuq, GPU 0) | ms5 rcx2 vlmfit s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_vlmfit_s1_inv0.out · done/ms5rcx2_vlmfit_s1_inv0 | 11-17 12:29 |
| q_ms5rcx2_vlmfit_s0_inv0 (gpuq, GPU 4) | ms5 rcx2 vlmfit s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_vlmfit_s0_inv0.out · done/ms5rcx2_vlmfit_s0_inv0 | 11-17 12:37 |
| q_ms5rcx2_ours_s0_inv0 (gpuq, GPU 4) | ms5 rcx2 ours s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_ours_s0_inv0.out · done/ms5rcx2_ours_s0_inv0 | 11-17 13:00 |
| q_r1031rcx2_gdv (gpuq, GPU 2) | [R1031] ReCam x2100 GenDoP 영상 | tmp/gpuq/logs_r1031rcx2_gdv.out · done/r1031rcx2_gdv | 11-17 13:02 |
| q_ms5rcx2_et_rel_s42_score (gpuq, GPU 5) | ms5 rcx2 et_rel s42 (기존) 채점 | tmp/gpuq/logs_ms5rcx2_et_rel_s42_score.out · done/ms5rcx2_et_rel_s42_score | 11-17 13:17 |
| q_ms5rcx2_et_rel_s42_inv0 (gpuq, GPU 4) | ms5 rcx2 et_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_et_rel_s42_inv0.out · done/ms5rcx2_et_rel_s42_inv0 | 11-17 13:21 |
| q_ms5rcx2_et_rel_s0_infer_score (gpuq, GPU 5) | ms5 rcx2 et_rel s0 추론+채점 | tmp/gpuq/logs_ms5rcx2_et_rel_s0_infer_score.out · done/ms5rcx2_et_rel_s0_infer_score | 11-17 13:29 |
| q_ms5rcx2_et_rel_s1_infer_score (gpuq, GPU 4) | ms5 rcx2 et_rel s1 추론+채점 | tmp/gpuq/logs_ms5rcx2_et_rel_s1_infer_score.out · done/ms5rcx2_et_rel_s1_infer_score | 11-17 13:38 |
| q_ms5rcx2_gd_rel_s42_infer_score (gpuq, GPU 1) | ms5 rcx2 gd_rel s42 추론+채점 | tmp/gpuq/logs_ms5rcx2_gd_rel_s42_infer_score.out · done/ms5rcx2_gd_rel_s42_infer_score | 11-17 13:40 |
| q_ms5rcx2_gd_rel_s0_score (gpuq, GPU 1) | ms5 rcx2 gd_rel s0 (기존) 채점 | tmp/gpuq/logs_ms5rcx2_gd_rel_s0_score.out · done/ms5rcx2_gd_rel_s0_score | 11-17 13:40 |
| q_ms5rcx2_ours_s1_infer_score (gpuq, GPU 5) | ms5 rcx2 ours s1 추론+채점 | tmp/gpuq/logs_ms5rcx2_ours_s1_infer_score.out · done/ms5rcx2_ours_s1_infer_score | 11-17 13:42 |
| q_ms5rcx2_gd_rel_s0_inv0 (gpuq, GPU 4) | ms5 rcx2 gd_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_gd_rel_s0_inv0.out · done/ms5rcx2_gd_rel_s0_inv0 | 11-17 13:42 |
| q_ms5rcx2_gd_rel_s1_infer_score (gpuq, GPU 5) | ms5 rcx2 gd_rel s1 추론+채점 | tmp/gpuq/logs_ms5rcx2_gd_rel_s1_infer_score.out · done/ms5rcx2_gd_rel_s1_infer_score | 11-17 13:42 |
| q_ms5rcx2_et_rel_s1_infer_score (gpuq, GPU 1) | ms5 rcx2 et_rel s1 추론+채점 | tmp/gpuq/logs_ms5rcx2_et_rel_s1_infer_score.out · done/ms5rcx2_et_rel_s1_infer_score | 11-17 13:59 |
| q_ms5rcx2_gdv54_s0_score (gpuq, GPU 1) | ms5 rcx2 gdv54 s0 (기존) 채점 | tmp/gpuq/logs_ms5rcx2_gdv54_s0_score.out · done/ms5rcx2_gdv54_s0_score | 11-17 14:01 |
| q_ms5rcx2_gdv54_s42_infer_score (gpuq, GPU 5) | ms5 rcx2 gdv54 s42 추론+채점 | tmp/gpuq/logs_ms5rcx2_gdv54_s42_infer_score.out · done/ms5rcx2_gdv54_s42_infer_score | 11-17 14:03 |
| q_ms5rcx2_gdv54_s0_inv0 (gpuq, GPU 4) | ms5 rcx2 gdv54 s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_gdv54_s0_inv0.out · done/ms5rcx2_gdv54_s0_inv0 | 11-17 14:03 |
| q_ms5rcx2_gdv54_s1_infer_score (gpuq, GPU 3) | ms5 rcx2 gdv54 s1 추론+채점 | tmp/gpuq/logs_ms5rcx2_gdv54_s1_infer_score.out · done/ms5rcx2_gdv54_s1_infer_score | 11-17 14:14 |
| q_ms5rcx2_et_rel_s0_inv0 (gpuq, GPU 0) | ms5 rcx2 et_rel s0 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_et_rel_s0_inv0.out · done/ms5rcx2_et_rel_s0_inv0 | 11-17 14:14 |
| q_ms5rcx2_et_rel_s1_inv0 (gpuq, GPU 2) | ms5 rcx2 et_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_et_rel_s1_inv0.out · done/ms5rcx2_et_rel_s1_inv0 | 11-17 14:18 |
| q_ms5rcx2_gdv54_s42_inv0 (gpuq, GPU 5) | ms5 rcx2 gdv54 s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_gdv54_s42_inv0.out · done/ms5rcx2_gdv54_s42_inv0 | 11-17 14:32 |
| q_ms5rcx2_ours_s1_inv0 (gpuq, GPU 4) | ms5 rcx2 ours s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_ours_s1_inv0.out · done/ms5rcx2_ours_s1_inv0 | 11-17 14:38 |
| q_ms5rcx2_gdv54_s1_inv0 (gpuq, GPU 5) | ms5 rcx2 gdv54 s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_gdv54_s1_inv0.out · done/ms5rcx2_gdv54_s1_inv0 | 11-17 14:45 |
| q_ms5rcx2_gd_rel_s1_inv0 (gpuq, GPU 1) | ms5 rcx2 gd_rel s1 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_gd_rel_s1_inv0.out · done/ms5rcx2_gd_rel_s1_inv0 | 11-17 14:55 |
| q_ms5rcx2_gd_rel_s42_inv0 (gpuq, GPU 4) | ms5 rcx2 gd_rel s42 SiF visible 조각 0/1 | tmp/gpuq/logs_ms5rcx2_gd_rel_s42_inv0.out · done/ms5rcx2_gd_rel_s42_inv0 | 11-17 15:30 |
| q_ms5rcx2_final (gpuq, GPU 4) | ms5 rcx2 diversity·표·symlink 정리 | tmp/gpuq/logs_ms5rcx2_final.out · done/ms5rcx2_final | 11-17 16:45 |
| q_r1031rcx2_mspost_setup (gpuq, GPU 4) | [R1031] mspost rcx2 view·enqueue | tmp/gpuq/logs_r1031rcx2_mspost_setup.out · done/r1031rcx2_mspost_setup | 11-17 16:47 |
| q_mspost_rcx2_divpos (gpuq, GPU 4) | [R1031] mspost rcx2 APD | tmp/gpuq/logs_mspost_rcx2_divpos.out · done/mspost_rcx2_divpos | 11-17 16:47 |
| q_mspost_rcx2_s42_steer0 (gpuq, GPU 4) | mspost rcx2 s42 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s42_steer0.out · done/mspost_rcx2_s42_steer0 | 11-17 16:50 |
| q_mspost_rcx2_s42_steer1 (gpuq, GPU 4) | mspost rcx2 s42 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s42_steer1.out · done/mspost_rcx2_s42_steer1 | 11-17 16:50 |
| q_mspost_rcx2_s42_steer2 (gpuq, GPU 4) | mspost rcx2 s42 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s42_steer2.out · done/mspost_rcx2_s42_steer2 | 11-17 16:50 |
| q_mspost_rcx2_s42_steer3 (gpuq, GPU 4) | mspost rcx2 s42 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s42_steer3.out · done/mspost_rcx2_s42_steer3 | 11-17 16:50 |
| q_mspost_rcx2_s0_steer0 (gpuq, GPU 4) | mspost rcx2 s0 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s0_steer0.out · done/mspost_rcx2_s0_steer0 | 11-17 16:50 |
| q_mspost_rcx2_s0_steer1 (gpuq, GPU 4) | mspost rcx2 s0 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s0_steer1.out · done/mspost_rcx2_s0_steer1 | 11-17 16:50 |
| q_mspost_rcx2_s0_steer2 (gpuq, GPU 4) | mspost rcx2 s0 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s0_steer2.out · done/mspost_rcx2_s0_steer2 | 11-17 16:50 |
| q_mspost_rcx2_s0_steer3 (gpuq, GPU 4) | mspost rcx2 s0 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s0_steer3.out · done/mspost_rcx2_s0_steer3 | 11-17 16:50 |
| q_mspost_rcx2_s42_steerfin (gpuq, GPU 4) | mspost rcx2 s42 steer fullfin (CPU) | tmp/gpuq/logs_mspost_rcx2_s42_steerfin.out · done/mspost_rcx2_s42_steerfin | 11-17 16:52 |
| q_mspost_rcx2_s0_steerfin (gpuq, GPU 4) | mspost rcx2 s0 steer fullfin (CPU) | tmp/gpuq/logs_mspost_rcx2_s0_steerfin.out · done/mspost_rcx2_s0_steerfin | 11-17 16:52 |
| q_mspost_rcx2_s1_steer0 (gpuq, GPU 4) | mspost rcx2 s1 C25x4 steer shard 0/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s1_steer0.out · done/mspost_rcx2_s1_steer0 | 11-17 16:52 |
| q_mspost_rcx2_s1_steer1 (gpuq, GPU 4) | mspost rcx2 s1 C25x4 steer shard 1/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s1_steer1.out · done/mspost_rcx2_s1_steer1 | 11-17 16:52 |
| q_mspost_rcx2_s1_steer2 (gpuq, GPU 4) | mspost rcx2 s1 C25x4 steer shard 2/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s1_steer2.out · done/mspost_rcx2_s1_steer2 | 11-17 16:52 |
| q_mspost_rcx2_s1_steer3 (gpuq, GPU 4) | mspost rcx2 s1 C25x4 steer shard 3/4 (CPU) | tmp/gpuq/logs_mspost_rcx2_s1_steer3.out · done/mspost_rcx2_s1_steer3 | 11-17 16:52 |
| q_mspost_rcx2_s42_j3 (gpuq, GPU 4) | mspost rcx2 s42 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rcx2_s42_j3.out · done/mspost_rcx2_s42_j3 | 11-17 16:52 |
| q_mspost_rcx2_s0_j3 (gpuq, GPU 5) | mspost rcx2 s0 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rcx2_s0_j3.out · done/mspost_rcx2_s0_j3 | 11-17 16:52 |
| q_mspost_rcx2_s1_steerfin (gpuq, GPU 5) | mspost rcx2 s1 steer fullfin (CPU) | tmp/gpuq/logs_mspost_rcx2_s1_steerfin.out · done/mspost_rcx2_s1_steerfin | 11-17 16:54 |
| q_mspost_rcx2_s1_j3 (gpuq, GPU 5) | mspost rcx2 s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rcx2_s1_j3.out · done/mspost_rcx2_s1_j3 | 11-17 16:54 |
| q_mspost_rcx2_s1_j3 (gpuq, GPU 4) | mspost rcx2 s1 Ours + J3 생성 (gj3 xinfer --seed) | tmp/gpuq/logs_mspost_rcx2_s1_j3.out · done/mspost_rcx2_s1_j3 | 11-17 17:12 |
| q_mspost_rcx2_s42_post (gpuq, GPU 2) | mspost rcx2 s42 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rcx2_s42_post.out · done/mspost_rcx2_s42_post | 11-17 17:26 |
| q_mspost_rcx2_s0_post (gpuq, GPU 5) | mspost rcx2 s0 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rcx2_s0_post.out · done/mspost_rcx2_s0_post | 11-17 17:28 |
| q_mspost_rcx2_s1_post (gpuq, GPU 4) | mspost rcx2 s1 steer·J3 후 채점 (바뀐 세그만) + 병합 | tmp/gpuq/logs_mspost_rcx2_s1_post.out · done/mspost_rcx2_s1_post | 11-17 17:47 |
| q_r1034_ours_infer (gpuq, GPU 4) | [R1034] test time SAM3+Molmo2 subject (R801 mask) r1034_ours_infer | tmp/gpuq/logs_r1034_ours_infer.out · done/r1034_ours_infer | 11-17 20:05 |
| q_r1034_et_infer (gpuq, GPU 5) | [R1034] test time SAM3+Molmo2 subject (R801 mask) r1034_et_infer | tmp/gpuq/logs_r1034_et_infer.out · done/r1034_et_infer | 11-17 20:05 |
| q_r1034_et_found_score (gpuq, GPU 5) | [R1034] test time SAM3+Molmo2 subject (R801 mask) r1034_et_found_score | tmp/gpuq/logs_r1034_et_found_score.out · done/r1034_et_found_score | 11-17 20:15 |
| q_r1034_et_found_inview (gpuq, GPU 5) | [R1034] test time SAM3+Molmo2 subject (R801 mask) r1034_et_found_inview | tmp/gpuq/logs_r1034_et_found_inview.out · done/r1034_et_found_inview | 11-17 20:15 |
| q_r1034_ours_found_score (gpuq, GPU 4) | [R1034] test time SAM3+Molmo2 subject (R801 mask) r1034_ours_found_score | tmp/gpuq/logs_r1034_ours_found_score.out · done/r1034_ours_found_score | 11-17 20:54 |
| q_r1034_ours_found_inview (gpuq, GPU 4) | [R1034] test time SAM3+Molmo2 subject (R801 mask) r1034_ours_found_inview | tmp/gpuq/logs_r1034_ours_found_inview.out · done/r1034_ours_found_inview | 11-17 20:54 |
| q_r1034_ours_infer (gpuq, GPU 4) | [R1034] test time SAM3+Molmo2 subject (R801 mask) r1034_ours_infer | tmp/gpuq/logs_r1034_ours_infer.out · done/r1034_ours_infer | 11-17 20:56 |
| q_r1034_ours_found_score (gpuq, GPU 4) | [R1034] test time SAM3+Molmo2 subject (R801 mask) r1034_ours_found_score | tmp/gpuq/logs_r1034_ours_found_score.out · done/r1034_ours_found_score | 11-17 21:52 |
| q_r1034_ours_found_inview (gpuq, GPU 5) | [R1034] test time SAM3+Molmo2 subject (R801 mask) r1034_ours_found_inview | tmp/gpuq/logs_r1034_ours_found_inview.out · done/r1034_ours_found_inview | 11-17 21:52 |
| train2 (screen) | GPU 0 | ablation traj (box 없음) → tmp/datascale/train_abl_traj.log | 11-17 23:4x |
| q_r1035_dit_infer (gpuq, GPU 4) | [R1035] ablation 평가 r1035_dit_infer | tmp/gpuq/logs_r1035_dit_infer.out · done/r1035_dit_infer | 11-17 23:40 |
| q_r1035_depth_infer (gpuq, GPU 5) | [R1035] ablation 평가 r1035_depth_infer | tmp/gpuq/logs_r1035_depth_infer.out · done/r1035_depth_infer | 11-17 23:40 |
| q_r1035_pc4d_infer (gpuq, GPU 4) | [R1035] ablation 평가 r1035_pc4d_infer | tmp/gpuq/logs_r1035_pc4d_infer.out · done/r1035_pc4d_infer | 11-17 23:40 |
| train4 (screen) | GPU 3 | ablation pts (점 64) → tmp/datascale/train_abl_pts.log | 11-18 00:xx |
| q_r1035_depth_score (gpuq, GPU 5) | [R1035] ablation 평가 r1035_depth_score | tmp/gpuq/logs_r1035_depth_score.out · done/r1035_depth_score | 11-18 00:28 |
| q_r1035_depth_inview (gpuq, GPU 5) | [R1035] ablation 평가 r1035_depth_inview | tmp/gpuq/logs_r1035_depth_inview.out · done/r1035_depth_inview | 11-18 00:28 |
| q_r1035_pc4d_score (gpuq, GPU 4) | [R1035] ablation 평가 r1035_pc4d_score | tmp/gpuq/logs_r1035_pc4d_score.out · done/r1035_pc4d_score | 11-18 00:47 |
| q_r1035_pc4d_inview (gpuq, GPU 4) | [R1035] ablation 평가 r1035_pc4d_inview | tmp/gpuq/logs_r1035_pc4d_inview.out · done/r1035_pc4d_inview | 11-18 00:47 |
