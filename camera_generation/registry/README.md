# registry — 이 폴더가 답하는 질문: "SOTA 표의 행 (모델) 과 칸 (세트 × 행) 은 어느 ckpt·예측·채점 결과에서 왔나?"

- `models.json`: 표 행마다 id · 표 이름 · 종류 · ckpt · 학습 config · 학습 데이터 · 추론 드라이버·인자 · 문장 종류 · SPECS §2 절.
- `results.json`: 세트 (v6 · TRUMANS · ReCamMaster x600 relab · CineScene n600) × 행 → 예측 eval 폴더 · 채점 폴더 (r878 res · box_sif · inview rows · tag json) · 표 파일·행 이름 · 상태 · 최신 판정 근거. 값은 FD 만 (확인용).
- 2026-11-14 조사 (tmp/agent/reader-registry.md) 로 처음 만듦. 표를 새로 만들거나 행을 바꿀 때 같이 갱신한다. tmp 경로는 정리 (SPECS §3) 뒤 results/preds · results/metrics 로 바뀐다.

알려진 빈 곳 (11-14): ReCam 의 E.T. release · GenDoP release 는 예전 라벨로 채점한 값 (relab 재채점 없음) · MathPreset oracle 은 v6 만 (results 표 없음) · v6 Static·GT 채점 폴더 미확인 · Ours+J3 4 세트 진행 중 · CineScene n600 진행 중.

갱신 11-14 04:5x: MathPreset oracle v6 행 = results/20261114_mathpreset_oracle/v6test_row_pct.csv (FD 9.7192 · CLaTr-Tag 72.3954 · F1 0.6737 · SiF visible 76.47 / look_at 78.23 · ESDF 3.52/3.07/1.08).
