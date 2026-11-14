# (R1002 multiseed) gpuq job: Qwen3-VL-30B 서버 하나 → R981 vlmvid --rules 1 · temperature 서버 기본 · repair 0 · seed 42,0,1,2,3 (요청 seed) → 서버 내림. 인자: GPU PORT [추가 env 는 호출 쪽]
G=$1; PORT=$2; V=/data1/cympyc1785/miniconda3/envs/vllm; X=/data1/cympyc1785/LatentCamVid/tmp/r1002
export VLLM_USE_V1=0 PATH=$V/bin:$PATH
( cd /data1/cympyc1785/pipeline/DynamicVerse/dynamicgen && CUDA_VISIBLE_DEVICES=$G exec $V/bin/python -m vllm.entrypoints.openai.api_server --model /data1/cympyc1785/pipeline/DynamicVerse/preprocess/pretrained/Qwen3-VL-30B-A3B-Instruct --served-model-name Qwen/Qwen3-VL-30B-A3B-Instruct --tensor-parallel-size 1 --mm-encoder-tp-mode data --host 127.0.0.1 --port $PORT --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 8192 --max-num-seqs 48 --distributed-executor-backend mp > $X/vlm_server_ms.log 2>&1 ) &
SP=$!
for i in $(seq 1 90); do curl -s localhost:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $SP 2>/dev/null || { echo "server died"; exit 1; }; sleep 10; done
cd /data1/cympyc1785/LatentCamVid; rc=0; P=/data1/cympyc1785/miniconda3/envs/latentcam/bin/python
# [11-13 사용자] 기존 r3 once 예측의 목록 밖 세그만 재질의 (+"not in the list" 문장, 최대 2 회) — v6 · TRUMANS (temperature 0, r3 규칙 = 원 판과 같음)
R981_PORT=$PORT R981_OOL=1 R981_FILL_NONE=1 $P camera_generation/pipelines/r981/run.py acc --mode vlmvid --rules 2 --repairs 2 --workers 48 > $X/fill_none_v6.out 2>&1 || rc=1
R981_PORT=$PORT R981_OOL=1 R981_FILL_NONE=1 R981_TAG=_tru R981_SPLIT=/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/seg_list_dynpose_test_truall_trackh01.txt $P camera_generation/pipelines/r981/run.py acc --mode vlmvid --rules 2 --repairs 2 --workers 48 > $X/fill_none_tru.out 2>&1 || rc=1
for s in 42 0 1 2 3; do
  R981_PORT=$PORT R981_OOL=1 R981_TEMP=default R981_NAME=vlmvid_r1def R981_SEED=$s $P camera_generation/pipelines/r981/run.py acc --mode vlmvid --rules 1 --repairs 2 --workers 48 > $X/acc_ms_v6_s$s.out 2>&1 || rc=1
done
kill $SP; sleep 20; kill -0 $SP 2>/dev/null && kill -9 $SP
exit $rc
