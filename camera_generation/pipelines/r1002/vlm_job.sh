# (R1002) gpuq job: 이 job 의 GPU 에 Qwen3-VL-30B 서버 → R981 vlmvid (2fps, 한 번 호출) → 서버 내림 (자기 pid 만). 인자: GPU PORT TAG CORPUS PROMPTS VID SPLIT
G=$1; PORT=$2; TAG=$3; V=/data1/cympyc1785/miniconda3/envs/vllm; X=/data1/cympyc1785/LatentCamVid/tmp/r1002
export VLLM_USE_V1=0 PATH=$V/bin:$PATH
( cd /data1/cympyc1785/pipeline/DynamicVerse/dynamicgen && CUDA_VISIBLE_DEVICES=$G exec $V/bin/python -m vllm.entrypoints.openai.api_server --model /data1/cympyc1785/pipeline/DynamicVerse/preprocess/pretrained/Qwen3-VL-30B-A3B-Instruct --served-model-name Qwen/Qwen3-VL-30B-A3B-Instruct --tensor-parallel-size 1 --mm-encoder-tp-mode data --host 127.0.0.1 --port $PORT --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 8192 --max-num-seqs 32 --distributed-executor-backend mp > $X/vlm_server$TAG.log 2>&1 ) &
SP=$!
for i in $(seq 1 90); do curl -s localhost:$PORT/v1/models >/dev/null 2>&1 && break; kill -0 $SP 2>/dev/null || { echo "server died"; exit 1; }; sleep 10; done
cd /data1/cympyc1785/LatentCamVid
R981_PORT=$PORT R981_TAG=$TAG R981_CORPUS=$4 R981_PROMPTS=$5 R981_VID=$6 R981_SPLIT=$7 /data1/cympyc1785/miniconda3/envs/latentcam/bin/python camera_generation/pipelines/r981/run.py acc --mode vlmvid --rules 2 --repairs 0 --workers 32
rc=$?
kill $SP; sleep 20; kill -0 $SP 2>/dev/null && kill -9 $SP
exit $rc
