"""(R945) 이 코드가 답하는 질문: GenDoP 에 RGB-D '영상' (49 프레임) 조건을 우리 Molmo2 방식 (프레임별 8×8 패치 캐시 → 학습 query 요약) 으로 주려면 CLIP 특징 캐시를 어떻게 만드나?
영상마다 49 프레임 RGB (recon_and_seg/<v>/video.mp4) · depth (depths/NNNNN.exr, 값 그대로 3 채널 복제 — GenDoP models.py depth 경로와 같다) 를
CLIP ViT-H/14 (laion2B, GenDoP 와 같은 가중치, 224 입력) 에 넣고 패치 16×16 을 2×2 평균 → 프레임당 8×8 = 64 토큰 (1280-d, fp16).
전처리: 전체 프레임을 224×224 로 bilinear resize (화각 보존), RGB 는 CLIP mean/std 정규화.
출력 <out>/<v>.npz : rgb (49,64,1280) f16 · depth (49,64,1280) f16.   사용: python cache_clip.py <gpu> <shard> <nshard>
[R996] env R996_DENSE=1 → spatial dense 판: 13 프레임 (0,4,...,48) × 패치 16×16 = 256 (2×2 평균 풀링 없음) → rgb·depth (13,256,1280) f16,
기본 출력 .../clip16x16_f13_r996 (custom 모드의 출력 인자는 그대로 우선). 미지정 = 예전 8×8 49 프레임 그대로.
[R1004] env R945_DEPTH_SS=1 → depth (exr 값) 를 S_scene (<C6>/dynpose/<v>/da3/avg_scale_context_first_cam/<k>.json) 으로 나눠 CLIP 에 넣는다
(GenDoP _ss 판 카메라 ÷S_scene 과 단위 맞춤). 영상 단위 캐시라 k 는 가장 작은 번호 json — 표본 300 영상에서 같은 영상 내 세그 S max/min = 1.0 (전부 동일).
기본 출력 .../clip8x8_depthss_r1004 (dense 면 clip16x16_f13_depthss_r1004). S 읽기 실패·비유한·≤0 이면 그 영상 FAIL (값 안 씀). 미지정 = 예전 그대로."""
import os, sys, glob, numpy as np, torch, imageio, cv2
import torch.nn.functional as F
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
from transformers import CLIPVisionModel
C6 = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full"; ED = "/data1/cympyc1785/data/DynPose-100K/eval_data/recon_and_seg"
DENSE = os.environ.get("R996_DENSE", "0") == "1"   # [R996] 사용자 11-12 "RGBD 영상을 좀 spatial하게 dense하게" · "frame sampling해도됨"
FIDX = list(range(0, 49, 4)) if DENSE else list(range(49))   # dense: 13 프레임 0,4,...,48
DSS = os.environ.get("R945_DEPTH_SS", "0") == "1"   # [R1004] 사용자 11-12 "둘 다 하자" — depth ÷ S_scene
OUT = "/data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm/" + ("clip16x16_f13" if DENSE else "clip8x8") + ("_depthss_r1004" if DSS else ("_r996" if DENSE else "_r945")); os.makedirs(OUT, exist_ok=True)
import json


def s_scene(v):                                        # [R1004] 영상 단위 S_scene: 가장 작은 k 의 json (같은 영상 세그는 전부 동일 — 표본 300 측정)
    js = sorted(glob.glob(f"{C6}/dynpose/{v}/da3/avg_scale_context_first_cam/*.json"), key=lambda p: int(os.path.basename(p)[:-5]))
    assert js, "no S_scene json"
    s = float(json.load(open(js[0]))); assert np.isfinite(s) and s > 0, f"bad S {s}"
    return s
vids = sorted({l.split("/")[1] for fn in ("seg_list_dynpose_train_v6.txt", "seg_list_dynpose_test_v6.txt") for l in open(f"{C6}/{fn}") if l.strip()})
if len(sys.argv) > 4 and sys.argv[4] == "tru":   # [R985] TRUMANS 전체 (truall) 영상 — 사용자 11-11 "TRUMANS GenDoP 영상판은 왜 안 돌림?" (기본 = 예전 v6 그대로)
    ED = "/data1/cympyc1785/data/TRUMANS-Lite/eval_data/recon_and_seg"
    vids = sorted({l.split("/")[1] for l in open(f"{C6}/seg_list_dynpose_test_truall.txt") if l.strip()})
if len(sys.argv) > 4 and sys.argv[4] == "custom":   # [11-12 sota-gaps] custom <recon_and_seg 루트> <영상 목록 파일> <출력 폴더> — ReCamMaster·CamxTime SOTA (기본 = 예전 v6 그대로)
    ED, vids, OUT = sys.argv[5], [l.strip() for l in open(sys.argv[6]) if l.strip()], sys.argv[7]; os.makedirs(OUT, exist_ok=True)
sh, ns = int(sys.argv[2]), int(sys.argv[3]); vids = vids[sh::ns]
enc = CLIPVisionModel.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K").eval().half().cuda()
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1).cuda(); STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1).cuda()


@torch.no_grad()
def feat(x):                                           # (T,3,224,224) → (T,64,1280)  [R996 dense: (T,256,1280)]
    h = enc(x.half()).last_hidden_state[:, 1:]         # CLS 제외 256 패치
    if DENSE:
        return h.half().cpu().numpy()                  # 16×16 행 우선 그대로 (풀링 없음)
    T = h.shape[0]; h = h.reshape(T, 16, 16, -1).permute(0, 3, 1, 2).float()
    return F.avg_pool2d(h, 2).flatten(2).permute(0, 2, 1).half().cpu().numpy()


done = bad = 0
for v in vids:
    o = f"{OUT}/{v}.npz"
    if os.path.isfile(o):
        continue
    try:
        r = imageio.get_reader(f"{ED}/{v}/video.mp4"); fr = np.stack([np.asarray(f) for f in r]); r.close()
        dp = []
        for p in sorted(glob.glob(f"{ED}/{v}/depths/*.exr")):
            d = cv2.imread(p, cv2.IMREAD_UNCHANGED); dp.append((d[..., 0] if d.ndim == 3 else d).astype(np.float32))
        T = min(len(fr), len(dp), 49); assert T == 49, (len(fr), len(dp))
        fr, dp = fr[:T][FIDX], [dp[i] for i in FIDX]; T = len(FIDX)   # 기본 = 49 프레임 그대로
        rgb = torch.from_numpy(fr[:T]).cuda().permute(0, 3, 1, 2).float() / 255.0
        rgb = (F.interpolate(rgb, (224, 224), mode="bilinear", align_corners=False) - MEAN) / STD
        dep = torch.from_numpy(np.nan_to_num(np.stack(dp[:T]), nan=0.0, posinf=0.0, neginf=0.0)).cuda()[:, None]
        if DSS:
            dep = dep / s_scene(v)                     # [R1004] scene 단위 → ÷S_scene (카메라 _ss 와 같은 단위)
        dep = F.interpolate(dep, (224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        np.savez(o, rgb=feat(rgb), depth=feat(dep)); done += 1
    except Exception as e:
        bad += 1; print("FAIL", v, repr(e)[:120], flush=True)
    if (done + bad) % 200 == 0:
        print(f"shard {sh}: done {done} bad {bad} / {len(vids)}", flush=True)
print(f"=== shard {sh} DONE: done {done} bad {bad} / {len(vids)} ===", flush=True)
