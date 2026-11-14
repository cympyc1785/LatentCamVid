#!/bin/bash
# (gdscale R1004) GenDoP 영상판 8x8 (49f Q4), _ss 데이터 + depth ÷S_scene CLIP 캐시 (clip8x8_depthss_r1004).
# train_video.sh 와 인자 동일 — 차이는 R945_CLIP_CACHE · exp_name · log 경로 뿐. 사용자 11-12 "둘 다 하자" (카메라만 ÷S, depth 는 scene 단위 불일치 수정).
cd /data1/cympyc1785/pipeline/GenDoP; export PATH=/data1/cympyc1785/miniconda3/envs/GenDoP/bin:$PATH HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export R945_CLIP_CACHE=/data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm/clip8x8_depthss_r1004
: "${GPU:?GPU=<0~3> 로 지정}"
CUDA_VISIBLE_DEVICES=$GPU exec accelerate launch --config_file acc_configs/gpu1.yaml /data1/cympyc1785/LatentCamVid/camera_generation/pipelines/r945/gendop_train_video.py ArAE --val_path /data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm_ss/val500_r937/data --val_txt /data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm_ss/val500_r937/valid.txt --val_every 5 --keep_last 100 --use_wandb --wandb_project camera-diffusion-training \
  --workspace /data1/cympyc1785/LatentCamVid/camera_generation/dataset/results/20261112_gdscale_gendop_ss --exp_name text_rgbdvideo_v6only_vlm_ss_dss_e50 \
  --valid_txt /data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm_ss/train_valid_v6only.txt --path /data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm_ss/train --num_epochs 50 --save_epoch 10 --cond_mode depth+image+text --text_key "Concise Interaction" --num_cond_tokens 469 --frames_exact --num_workers 8 --batch_size 16 --gradient_accumulation_steps 1 > /data1/cympyc1785/LatentCamVid/tmp/gdscale/train_video_dss.log 2>&1
