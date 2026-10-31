#!/bin/bash
# [R635] Vista4D 공식 2 단계 (render_eval -> inference_eval) 를 메타 csv 한 장으로. run_vista4d_gen.py 의 gen 단계가 부른다.
# 예전 video_generation/results/20260819_vista4d_eval/run_eval_gen.sh (10-31 디스크 정리로 사라짐) 를 Vista4D 예제
# scripts/preprocess/example_render_eval.sh · scripts/inference/example_inference_eval.sh 그대로 다시 씀. cwd = Vista4D repo.
# env: GPU · CSV (name,video,camera,seed,prompt,... 한 행 이상) · STAGE (render|infer|all) · RES (384p|720p)
#      VRAM (GB, 선택) — 다른 프로세스와 GPU 를 같이 쓸 때 DiT 상주량 상한 (inference_eval --vram_limit, 기본 = 총 메모리 -2)
set -e
GPU=${GPU:-1}; STAGE=${STAGE:-all}; RES=${RES:-384p}
ED=/data1/cympyc1785/data/Vista4D-Eval-Data/eval_data
PY=/data1/cympyc1785/miniconda3/envs/vista4d/bin/python
if [ "$RES" == 384p ]; then H=384; W=672; CK="./checkpoints/vista4d/384p49_step=30000"; else H=720; W=1280; CK="./checkpoints/vista4d/720p49_step=3000"; fi
export CUDA_VISIBLE_DEVICES=$GPU
if [ "$STAGE" == render ] || [ "$STAGE" == all ]; then
  $PY -m scripts.preprocess.render_eval --metadata_path "$CSV" --recon_and_seg_folder $ED/recon_and_seg --cam_folder $ED/cameras \
      --output_folder $ED/render_$RES --height $H --width $W --save_vis --render_only_necessary
fi
if [ "$STAGE" == infer ] || [ "$STAGE" == all ]; then
  WAN=Wan2.1-T2V-14B
  $PY -m scripts.inference.inference_eval \
      --model_id_with_origin_paths "${WAN}:diffusion_pytorch_model*.safetensors,${WAN}:models_t5_umt5-xxl-enc-bf16.pth,${WAN}:Wan2.1_VAE.pth" \
      --tokenizer_id_with_origin_path "${WAN}:google/*" --local_model_folder ./checkpoints/wan \
      --vista4d_checkpoint $CK/dit.pth --vista4d_config_path $CK/config.yaml \
      --eval_data_folder $ED/render_$RES --eval_data_csv "$CSV" --output_folder $ED/gen \
      --height $H --width $W --num_frames 49 --save_gif ${VRAM:+--vram_limit $VRAM}
fi
