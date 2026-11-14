#!/bin/bash
# usage: infer.sh <gpu> <out_with_{seed}> <seeds> [extra eval_testset args...]   (R893 얇은 래퍼 — eval_testset 하나를 인자만 바꿔 부름)
G=$1; O=$2; S=$3; shift 3
cd /data1/cympyc1785/LatentCamVid/camera_generation/latentcam
C=/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full; R=/data1/cympyc1785/LatentCamVid
export PYTHONPATH=$PWD:$PWD/main OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EVAL_T5_CACHE=1 EVAL_T5_DEVICE=cpu
exec /data1/cympyc1785/miniconda3/envs/latentcam/bin/python scripts/eval_testset.py --run results/${RUN:-20261106_140244_dsv6full_vlm_nodyn_molmo2_l21_noprobe_fm_vaeCrepenclin_zstd_track3d_box3d_mmdit_dense_dp_trackxattn_oc} --ckpt last.pth --gpu $G --sample-seeds $S --out $O --set prompts_file=prompts_vlmfin.json --set text_emb_cache_path=$C/umt5_cache/text_len128_vlmfin.pt --set prompts_file_mix=null --set text_emb_cache_mix_path=null --set test_seg_list=$R/tmp/r893/pilot_seglist.txt --skip-clatr "$@"
