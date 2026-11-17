import torch
import torch.nn.functional as F
import numpy as np
import math
import os
import sys
import wandb
import datetime
import time
import json
import random
from pathlib import Path
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import gather_object, tqdm, broadcast_object_list
from torch_scatter import scatter_mean
import torch.nn as nn

import importlib as _importlib
from hydra_cfg import load_cfg
cfg, cfg_dict = load_cfg('config')
from base import Trainer  # ported to main/base.py (DL3DV dataset)
from models.vae_intr_large import CameraVAE
from models.t5 import T5EncoderModel
from utils.data_utils import out_to_trajectory, make_intrinsics, inverse_camera_matrix
from utils.rotation_utils import compute_rotation_matrix_from_ortho6d   # [D206] aim_loss
from utils.eval_utils import run_command_in_dir
from utils.pc_utils import get_ray_sim_per_point
from diffusers import DDPMScheduler, DDIMScheduler

# CLaTr feature extraction (OpenAI clip) is optional — only needed for CLaTr eval.
try:
    from evaluate.CLaTr.clip_extraction import load_clip_model, encode_text, save_feats_custom
    _HAS_CLIP = True
except Exception as _e:
    print(f"(train) clip_extraction unavailable ({_e}); CLaTr feature saving disabled")
    _HAS_CLIP = False

torch.manual_seed(cfg.random_seed)
np.random.seed(cfg.random_seed)
random.seed(cfg.random_seed)

# Camera diffusion denoiser: use the latent (geo-conditioned) variant.
from models.camera_diffusion_model_latent import CameraDiffusionModel

# Geo encoder (image-based scene encoder feeding the latent model's geo latent).
from models.geo_encoder import build_geo_encoder

# Legacy point-cloud encoder — only imported when the pc path is used (load_points).
# The geo path (lagernvs) does not need concerto, so we skip the import otherwise.
PCEncoder = None
if cfg.load_points:
    if cfg.point_encoder == 'concerto':
        from models.pc_encoder import PCEncoder
    elif cfg.point_encoder == 'custom':
        from models.pc_encoder_custom import PCEncoder
    elif cfg.point_encoder == 'mosaic':
        from models.pc_encoder_mosaic import PCEncoder

def geo_emb_from_cache(data, device):
    """Precomputed geo path: the dataset already read the frozen geo_emb off disk, so there is no
    encoder forward. Mirrors GeoEncoder.forward's contract -> (B, M, 768), (B, M) bool all-ones
    (the cache stores no mask because lagernvs marks every token valid, geo_encoder.py:139)."""
    emb = data['geo_emb'].to(device)
    mask = torch.ones(emb.shape[:2], dtype=torch.bool, device=device)
    return emb, mask


def geo_emb_from_raw_cache(geo_encoder, data, device):
    """[new 2026-08-29] pre-ln 캐시 경로 (cfg.geo_raw_cache_dir).

    `geo_emb_from_cache` 와 달리 **인코더를 통과시킨다** — 캐시가 담고 있는 건 DA3 backbone 의
    frozen 출력(ln 직전)이고, 그 위의 `ln` + `GeoEncoder.proj` 는 학습 대상이라 매 스텝 다시
    돌아야 한다. 얼린 구간이 frozen 이므로 값은 on-the-fly 와 비트 단위로 같다
    (실측 `geo_emb max|d| 0`, 단 `da3_cam_token_per_sample: true` 여야 한다).
    캐시는 fp32 로 굽는다 — `encode_raw` 가 bf16 autocast 아래서도 fp32 를 돌려주기 때문이다
    (`da3_geo_encoder.encode_raw` docstring). `.float()` 는 낡은 bf16 캐시가 섞여 들어와도
    on-the-fly 경로 (`feats[-1].float()`) 와 dtype 이 갈리지 않게 하는 보험이다."""
    return geo_encoder.from_raw(data['geo_raw'].to(device).float())


def geo_encode(geo_encoder, data, device):
    """Run the geo encoder on a batch. When cfg.geo_posed and the batch carries geo-view
    geometry, feed the posed lagernvs cam_token; otherwise unposed (cam_token=None).

    [new 2026-08-07] geo_encoder='custom' 은 images 말고도 픽셀 Plücker/log-depth/valid 가
    필요해서 backend 가 batch dict 을 통째로 받는다 (models/geo_encoder.py:_CustomBackend).
    wants_batch 로 분기하며, lagernvs 는 이 플래그가 False 라 아래 기존 경로 그대로다."""
    if getattr(geo_encoder, 'wants_batch', False):
        # [ablation 2026-08-10] custom_geo_channels 에 따라 필요한 키가 줄어든다
        # (no_depth -> logd/valid 없음, rgb_only -> Plücker 도 없음).
        need = tuple(getattr(geo_encoder, 'needs_keys',
                             ('images', 'geo_plucker_map', 'geo_logd', 'geo_valid')))
        miss = [k for k in need if k not in data]
        if miss:
            raise KeyError(f"geo_encoder='custom' needs {miss} in the batch — dataset_dl3dv 의 "
                           f"geo_custom 분기가 꺼져 있다 (geo_encoder/pose_source 확인)")
        return geo_encoder.forward_batch({k: data[k].to(device) for k in need})
    images = data['images'].to(device)
    cam_token = None
    if getattr(cfg, 'geo_posed', False) and 'geo_c2w' in data:
        # skip LagerNVS's own 1.35*ctx_max normalization -> reuse the target's initial
        # 1.35*max_dist (avg_scale) so context & target share one frame+scale.
        override = (data['avg_scale'].to(device)
                    if getattr(cfg, 'geo_lagernvs_skip_ctx_norm', False) else None)
        cam_token = geo_encoder.build_cam_token(
            data['geo_c2w'].to(device), data['geo_fxfycxcy'].to(device),
            data['geo_hw'].to(device), override_scale=override)
    return geo_encoder(images, cam_token)


def attach_geo_cam(emb, data, device):
    """[new] cfg.geo_cam_embed: append a raw camera embedding to every geo patch token.

      'relfirst' -- (B, V, 11) each context view's pose relative to the target's FIRST camera
                    (dataset_dl3dv._geo_cam_param), broadcast over that view's P patches.
      'plucker'  -- (B, V, P, 6) a Plücker ray PER patch token in the same frame/units
                    (dataset_dl3dv._geo_cam_plucker); no broadcast, one value per token.

      emb (B, M, C) with M = V*P  ->  (B, M, C + 11) or (B, M, C + 6)

    The raw dims ride along inside geo_emb so no call site's signature changes; the model splits
    them off and lifts them with a trainable MLP (CameraDiffusionModel._lift_geo_cam). No-op when
    geo_cam_embed is off or the batch carries no geo_cam_param."""
    if not getattr(cfg, 'geo_cam_embed', None) or 'geo_cam_param' not in data:
        return emb
    cam = data['geo_cam_param'].to(device).to(emb.dtype)   # (B,V,11) | (B,V,P,6)
    B, M, _ = emb.shape
    V = cam.shape[1]
    if M % V:
        raise ValueError(f"geo token count {M} not divisible by #views {V}")
    P = M // V
    if cam.dim() == 4:            # plucker: per-patch, must line up with the token grid
        if cam.shape[2] != P:
            raise ValueError(f"plucker grid {cam.shape[2]} != tokens per view {P} "
                             f"(M={M}, V={V}); check geo_image_hw vs _geo_patch_grid()")
        cam = cam.reshape(B, M, cam.shape[-1])
    else:                         # relfirst: per-view, broadcast over the view's patches
        cam = cam.unsqueeze(2).expand(B, V, P, cam.shape[-1]).reshape(B, M, cam.shape[-1])
    return torch.cat([emb, cam], dim=-1)


@torch.no_grad()
def geo_attn_probe(raw_model, scheduler, z, text_emb, text_mask, geo_emb, geo_mask, images=None,
                   timestep=500, n_views=None, grid_hw=None, make_figure=True):
    """[new 2026-08-07] geo cross-attention 을 학습 중에 추적한다. cfg.log_geo_attn 으로만 켜지고
    꺼져 있으면 호출되지 않으므로 기존 run 의 동작/속도는 그대로다.

    왜 attention weight 만으로는 부족한가: CrossAttention 은 norm(x + a) 이고 attention 은
    softmax 라 **행 합이 항상 1** 이다. 즉 "geo 를 얼마나 쓰는가"는 attention map 에 안 나온다.
    같이 재야 하는 게 resid_ratio = ||a|| / ||x|| — geo 가 hidden state 를 실제로 밀어내는 양이다.

    반환 dict
      resid_ratio_l{i}     layer i 의 ||a||/||x||  (+ 평균)
      attn_entropy         geo 토큰 M 개에 대한 attention 엔트로피(nats). ln(M) 이면 완전 균일
                           = 아무 patch 도 고르지 않는 상태.
      attn_entropy_norm    위를 ln(M) 으로 나눈 값 (1.0 = 균일). run 간 비교는 이걸로.
      view_mass_v{i}       M = V x P 로 접었을 때 view 별 attention 질량 (균일이면 1/V)
      view_max_over_uniform 가장 많이 보는 view 의 질량 / (1/V). 1.0 이면 view 구분을 안 한다.
      dpred_shuffle        geo 를 배치 축으로 roll(1) 했을 때 ||pred-pred_real||/||pred_real||.
                           **geo 를 실제로 쓰는지의 직접 지표**다 (토큰 통계는 그대로 두고 scene
                           짝만 깨므로, 0 이면 모델이 geo 내용을 안 본다).
      figure               (make_figure) V 개 context view 의 attention heatmap (+ 있으면 RGB)
    """
    import numpy as np
    probe = {}

    def _mk_hook(li):
        def hook(mod, inputs, output):
            x, (a, w) = inputs[0], (output[0], output[1])
            d = probe.setdefault(li, {})
            d['resid'] = (a.float().norm(dim=-1) / x.float().norm(dim=-1).clamp(min=1e-12)).mean().item()
            if w is not None:
                d['attn'] = w.detach().float()                     # (B,T,M) head 평균
        return hook

    handles = [raw_model.layers[li][5].attn.register_forward_hook(_mk_hook(li))
               for li in range(len(raw_model.layers))]
    try:
        B = z.shape[0]
        ts = torch.full((B,), int(timestep), device=z.device, dtype=torch.long)
        # 고정 seed noise — epoch 마다 같은 x_t 를 써야 지표가 epoch 간 비교 가능해진다
        g = torch.Generator(device='cpu').manual_seed(1234)
        noise = torch.randn(z.shape, generator=g).to(z.device)
        x_t = scheduler.add_noise(z, noise, ts)
        pred_real = raw_model(x_t, ts.float(), text_emb, text_mask, geo_emb, geo_mask)
        stats, resid = {}, []
        attn0 = None
        for li in sorted(probe):
            r = probe[li]['resid']
            stats[f'resid_ratio_l{li}'] = r
            resid.append(r)
            if attn0 is None:
                attn0 = probe[li].get('attn')
        stats['resid_ratio_mean'] = float(np.mean(resid)) if resid else float('nan')

        probe.clear()
        pred_sh = raw_model(x_t, ts.float(), text_emb, text_mask,
                            torch.roll(geo_emb, 1, 0), torch.roll(geo_mask, 1, 0))
        stats['dpred_shuffle'] = ((pred_sh - pred_real).norm() /
                                  pred_real.norm().clamp(min=1e-12)).item()

        fig = None
        if attn0 is not None:
            p = attn0.mean(dim=1)                                  # (B,M) target token 평균
            p = p / p.sum(-1, keepdim=True).clamp(min=1e-12)
            M = p.shape[-1]
            stats['attn_entropy'] = (-(p * p.clamp(min=1e-12).log()).sum(-1)).mean().item()
            stats['attn_entropy_norm'] = stats['attn_entropy'] / math.log(M)
            V = int(n_views) if n_views else 6
            if M % V == 0:
                P = M // V
                vm = p.view(-1, V, P).sum(-1).mean(0)              # (V,)
                for i in range(V):
                    stats[f'view_mass_v{i}'] = vm[i].item()
                stats['view_max_over_uniform'] = (vm.max().item() * V)
                if make_figure and grid_hw is not None:
                    fig = _geo_attn_figure(p[0].view(V, P), grid_hw, images, stats)
        return stats, fig
    finally:
        for h in handles:
            h.remove()


def _geo_attn_figure(attn_v, grid_hw, images, stats):
    """attn_v (V,P) -> V 열짜리 figure. images (B,V,3,H,W) 가 있으면 위에 RGB 를 같이 깐다."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    V = attn_v.shape[0]
    a = attn_v.detach().float().cpu().numpy().reshape(V, gh, gw)
    has_rgb = images is not None
    rows = 2 if has_rgb else 1
    fig, axes = plt.subplots(rows, V, figsize=(2.4 * V, 2.6 * rows), squeeze=False)
    # vmin/vmax 를 **6개 view 전체**에서 잡는다. imshow 기본값은 패널마다 따로 정규화해서
    # view 간 밝기 비교가 무의미해진다 (view mass 차이가 그림에서 지워진다).
    vmin, vmax = float(a.min()), float(a.max())
    im_h = None
    for v in range(V):
        if has_rgb:
            im = images[0, v].detach().float().cpu().numpy().transpose(1, 2, 0)
            im = (im - im.min()) / max(im.max() - im.min(), 1e-8)
            axes[0][v].imshow(im)
            axes[0][v].set_title(f"view {v}" + (" (=target s)" if v == 0 else ""), fontsize=8)
            axes[0][v].axis('off')
        ax = axes[rows - 1][v]
        im_h = ax.imshow(a[v], cmap='inferno', vmin=vmin, vmax=vmax)
        ax.set_title(f"mass {a[v].sum():.4f}", fontsize=8)
        ax.axis('off')
    if im_h is not None:
        fig.colorbar(im_h, ax=axes[rows - 1, :].tolist(), fraction=0.02)
    # 그림 안 텍스트는 영문만 쓴다 — matplotlib 기본 폰트(DejaVu Sans)에 한글 glyph 가 없어
    # 한글을 넣으면 전부 두부(□)로 나온다.
    fig.suptitle(f"geo cross-attn (uniform = {1.0 / a.size:.2e}) | "
                 f"resid ||a||/||x|| {stats.get('resid_ratio_mean', float('nan')):.3f} | "
                 f"entropy_norm {stats.get('attn_entropy_norm', float('nan')):.4f} | "
                 f"dpred_shuffle {stats.get('dpred_shuffle', float('nan')):.4f}", fontsize=9)
    return fig


def traj_shape_metrics(traj_pred, traj, data, width, height, intrinsics, device):
    """[R167] val 궤적 모양 지표 (overfit 전용 cfg.val_traj_shape_metrics). cam_param (B,T,11) 공간에서 —
      jerk     : |Δ³ x| 의 rot6d+trans 9 채널 평균 (scripts/vae/train_camera_vae.jerk 와 같은 정의)
      subject_screen_offset : subject (data['val_subject_track'], frame-0 카메라 좌표 / norm_scale) 를 각 프레임 카메라로
                 투영한 화면 중앙 기준 거리 |uv| (폭·높이 = 1). err = |uv_pred - uv_gt|.
    반환: 샘플별 (B,) tensor dict. subject 가 없거나 invalid 인 샘플은 valid=0."""
    j = lambda x: (x[:, 3:, :9] - 3 * x[:, 2:-1, :9] + 3 * x[:, 1:-2, :9] - x[:, :-3, :9]).abs().mean((1, 2))
    out = {"jerk": j(traj_pred), "jerk_gt": j(traj)}

    # [R233] jerk_t: 카메라 중심 c = -R^T t 의 |Δ³c| / reach (reach = GT 가 frame 0 에서 가장 멀리 간 거리) —
    #   scripts/eval/traj_time_metrics.py 의 jerk_t 와 같은 정의 (eval 표와 같은 숫자 체계). reach 가 0 에 가까운 정지 창은 valid_t=0.
    def centers(x):
        a1, a2 = x[..., 0:3], x[..., 3:6]
        b1 = F.normalize(a1, dim=-1)
        b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
        R = torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], -1)
        return -torch.einsum("btji,btj->bti", R, x[..., 6:9])
    cp, cg = centers(traj_pred.float()), centers(traj.float())
    reach = (cg - cg[:, :1]).norm(dim=-1).amax(1)
    jt = lambda c: (c[:, 3:] - 3 * c[:, 2:-1] + 3 * c[:, 1:-2] - c[:, :-3]).norm(dim=-1).mean(1) / reach.clamp(min=1e-6)
    out["jerk_t"], out["jerk_t_gt"], out["valid_t"] = jt(cp), jt(cg), (reach > 1e-3).float()
    st = data.get("val_subject_track")
    if st is None:
        return out
    q = st.to(device).float()
    out["valid"] = (q[..., 3].amax(1) > 0).float()

    def uv(x):
        a1, a2 = x[..., 0:3], x[..., 3:6]
        b1 = F.normalize(a1, dim=-1)
        b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
        R = torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], -1)          # 열 = b1,b2,b3 (rot6d = w2c R 앞 두 열)
        p = torch.einsum("btij,btj->bti", R, q[..., :3]) + x[..., 6:9]      # frame-0 카메라 좌표 -> frame-t 카메라 좌표
        K = make_intrinsics(x[:, :, -2:], width, height, intrinsics)
        z = p[..., 2].clamp(min=1e-6)
        return torch.stack([K[..., 0, 0] * p[..., 0] / z / width, K[..., 1, 1] * p[..., 1] / z / height], -1).clamp(-1.5, 1.5)

    up, ug = uv(traj_pred.float()), uv(traj.float())
    out["off"] = up.norm(dim=-1).mean(1)
    out["off_gt"] = ug.norm(dim=-1).mean(1)
    out["off_err"] = (up - ug).norm(dim=-1).mean(1)
    return out


def framing_target(traj, data, t_lat, device):
    """[R236/F6] framing 보조 채널 타깃 — 학습 때만 subject 를 쓴다 (test 에는 안 필요).
    subject (data['val_subject_track'], frame-0 카메라 좌표 / norm_scale, R167 과 같은 키) 를 GT 카메라 (traj cam_param) 로 투영한
    프레임별 [u, v, 0.5·log z] (u,v = 화면 중앙 기준, 폭·높이 = 1, ±1.5 clamp) 를 VAE latent 축 t_lat 으로 linear interp.
    반환: (fr (B,t_lat,3), mask (B,t_lat)) — subject 가 없거나 카메라 뒤면 mask 0 (그 칸은 0 채움)."""
    st = data.get("val_subject_track")
    B = traj.shape[0]
    if st is None:
        return torch.zeros(B, t_lat, 3, device=device), torch.zeros(B, t_lat, device=device)
    q = st.to(device).float()
    x = traj.float()
    a1, a2 = x[..., 0:3], x[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    R = torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], -1)
    p = torch.einsum("btij,btj->bti", R, q[..., :3]) + x[..., 6:9]
    W, H = data["width"].to(device), data["height"].to(device)
    K = make_intrinsics(x[:, :, -2:], W, H, data["intrinsics"].to(device))
    z = p[..., 2]
    zc = z.clamp(min=1e-3)
    Wv, Hv = W.float(), H.float()          # (B,T) — make_intrinsics 와 같은 모양
    fr = torch.stack([(K[..., 0, 0] * p[..., 0] / zc / Wv).clamp(-1.5, 1.5),
                      (K[..., 1, 1] * p[..., 1] / zc / Hv).clamp(-1.5, 1.5), 0.5 * zc.log()], -1)
    m = (q[..., 3] > 0).float() * (z > 1e-3).float()
    fr = fr * m.unsqueeze(-1)
    if fr.shape[1] != t_lat:
        fr = F.interpolate(fr.transpose(1, 2), size=t_lat, mode="linear", align_corners=True).transpose(1, 2)
        m = (F.interpolate(m.unsqueeze(1), size=t_lat, mode="linear", align_corners=True).squeeze(1) > 0.999).float()
    return fr * m.unsqueeze(-1), m


TRACK_XATTN = False   # [R577] track_kw 가 cfg.track_cond_mode == 'xattn' 일 때 켠다 — build_track_cond 가 49 프레임 그대로 돌려준다


def track_kw(cfg, track_dim):
    """[R577] 모델 생성자의 track 조건 인자. cfg.track_cond_mode: concat (기본, 예전 cond_dim=track_dim) | xattn (cond_dim 0 + 별도 CA)."""
    global TRACK_XATTN
    TRACK_XATTN = str(getattr(cfg, 'track_cond_mode', 'concat') or 'concat') == 'xattn' and track_dim > 0
    if TRACK_XATTN:
        print(f"(model) track_cond_mode=xattn: track·box {track_dim}-d 를 프레임별 토큰으로 별도 CA (cam_in concat 없음)")
        return dict(cond_dim=0, track_xattn_dim=track_dim)
    return dict(cond_dim=track_dim)


def build_track_cond(data, t_lat, device, dropout_p=0.0):
    """[new 2026-08-27] data['target_track'] (B,T,4)[xyz,valid] -> (B,t_lat,4) concat 조건.

    키가 없으면 None (기존 arm 경로 그대로). VAE 가 49프레임을 stride-2 두 번으로 t_lat 토큰으로
    줄이므로 조건도 같은 축으로 linear interp 한다. null = 전 채널 0 (valid 포함) — concat 조건은
    uncond forward 에도 채널이 있어야 해서 CFG 를 '빼기'가 아니라 null 값으로 정의한다.
    dropout_p 는 per-sample: 추론에서 track 없이 쓸 수 있게 null 조건을 학습에 남겨 두는 장치.
    """
    tt = data.get('target_track')
    sb = data.get('subject_bbox')          # [R243] subject_bbox_cond — (B,T,5) 2D bbox 를 track 뒤에 이어 붙인다
    su = data.get('subject_uv')            # [R332] subject_uv_cond — (B,T,4) Molmo2 2D track, 그 뒤에
    sx = data.get('subject_box')           # [R357] subject_box_cond — (B,T,9) 3D OBB 반축, 맨 뒤
    if tt is None and sb is None and su is None and sx is None:
        return None
    tt = torch.cat([x.to(device).float() for x in (tt, sb, su, sx) if x is not None], -1)
    if TRACK_XATTN:                                                 # [R577] 보간하지 않고 (B,F,C) 프레임별 그대로 — 모델이 CA 로 읽는다
        cond = tt.clone()
    else:
        tt = tt.transpose(1, 2)                                     # (B,C,T)
        cond = F.interpolate(tt, size=int(t_lat), mode='linear',
                             align_corners=True).transpose(1, 2)    # (B,t_lat,4)
    if dropout_p > 0:
        drop = torch.rand(cond.shape[0], device=device) < float(dropout_p)
        cond[drop] = 0.0
    return cond


def readout_heat_loss(raw_model, data, device):
    """[R312] soft-argmax readout 가중치 (B,F,64) 를 subject 2D bbox 가 덮는 Molmo2 토큰으로 직접 지도 (cross-entropy).

    사용자 2026-10-11 "readout 쪽 강화". R297: MSTsa 의 가중치가 subject 위에 실린 정도와 3D 오차가 spearman −0.51 — 가중치가
    subject 를 놓친 하위 25% 의 오차가 2.6배. 3D 회귀 손실만으로는 "어느 토큰" 을 간접으로만 배우므로, heatmap 지도
    (Integral Human Pose Regression, Sun et al. 2018 의 soft-argmax 를 heatmap 감독과 같이 쓰는 방식) 로 위치 분포를 직접 준다.
    토큰 (r,c) 의 정규화 사각형 = x∈[c/9,(c+2)/9), y∈[r/9,(r+2)/9) (tmp/agent/reader-r291-molmo2-layout.md). 목표 분포 = 토큰별
    bbox 덮는 비율을 합 1 로. bbox 없는 프레임은 빼고, 없으면 None (손실 비트 동일)."""
    ro = getattr(raw_model, 'readout', None)
    w = getattr(ro, 'sa_weight_grad', None)
    bb = data.get('readout_bbox')
    if w is None or bb is None:
        return None
    bb = bb.to(device).float()                                      # (B,T,5) [cx-0.5, cy-0.5, w, h, valid]
    B, Fn, P = w.shape
    if bb.shape[1] != Fn:
        bb = F.interpolate(bb.transpose(1, 2), size=Fn, mode='nearest').transpose(1, 2)
    cx, cy, bw, bh, ok = bb[..., 0] + 0.5, bb[..., 1] + 0.5, bb[..., 2], bb[..., 3], bb[..., 4] > 0.5
    k = torch.arange(P, device=device); r, c = (k // 8).float(), (k % 8).float()
    tx0, tx1, ty0, ty1 = c / 9, (c + 2) / 9, r / 9, (r + 2) / 9
    ox = (torch.minimum((cx + bw / 2)[..., None], tx1) - torch.maximum((cx - bw / 2)[..., None], tx0)).clamp(min=0)
    oy = (torch.minimum((cy + bh / 2)[..., None], ty1) - torch.maximum((cy - bh / 2)[..., None], ty0)).clamp(min=0)
    tgt = ox * oy                                                   # (B,F,64)
    s = tgt.sum(-1, keepdim=True)
    m = ok & (s[..., 0] > 0)
    if not m.any():
        return None
    tgt = tgt / s.clamp(min=1e-8)
    ce = -(tgt * torch.log(w.float().clamp(min=1e-8))).sum(-1)      # (B,F)
    return (ce * m).sum() / m.sum()


def readout_smooth_loss(raw_model):
    """[R312] readout 3D 예측 궤적의 2차 차분 (가속도) 제곱 평균 — 조건으로 들어갈 subject 궤적이 프레임마다 튀지 않게."""
    p = getattr(raw_model, 'readout_aux_pred', None)
    if p is None or p.shape[1] < 3:
        return None
    a = p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]
    return a.float().pow(2).mean()


def readout_aux_loss(raw_model, data, device):
    """[new 2026-09-15] readout query → subject OBB center 보조 손실 (valid 채널로 마스킹).

    타깃은 concat 조건과 **같은** `data['target_track']` (B,T,4)[xyz, valid] 이라 게이지가
    cam_param 과 일치한다 (frame-s 카메라 좌표 / norm_scale). readout query 수 Q 가 T 와 다르면
    시간축을 linear interp 한다 — 기본 Q=49=T 라 보통은 그대로다.

    보조 head 는 DiT 출력과 연결돼 있지 않으므로 이 손실을 안 더하면(추론) 그래프에서 통째로
    빠진다. `peav_readout_aux_dim=0` 이거나 코퍼스에 target_track 이 없으면 None → 기존 arm 과
    손실이 비트 동일하다.
    """
    pred = getattr(raw_model, 'readout_aux_pred', None)
    # [R81/D292] 타깃이 소스 카메라면 (B,T,54) Plücker 를 그대로 MSE. valid 채널 없음 (모든 프레임 유효).
    sc = data.get('srccam_target')
    if pred is not None and sc is not None:
        sc = sc.to(device).float()
        if sc.shape[1] != pred.shape[1]:
            sc = F.interpolate(sc.transpose(1, 2), size=pred.shape[1], mode='linear',
                               align_corners=True).transpose(1, 2)
        return F.mse_loss(pred.float(), sc)
    tt = data.get('target_track')
    if pred is None or tt is None:
        return None
    tt = tt.to(device).float()                                      # (B,T,4)
    if tt.shape[1] != pred.shape[1]:
        tt = F.interpolate(tt.transpose(1, 2), size=pred.shape[1], mode='linear',
                           align_corners=True).transpose(1, 2)
    tgt, valid = tt[..., :pred.shape[-1]], tt[..., 3:4]
    # valid=0 = anchor 를 scene_graph 에서 못 찾은 변이. 손실에서 통째로 뺀다. 전부 invalid 면
    # 분자가 0 이라 손실 0 (clamp 는 0 나눗셈 방지용이고 .item() 동기화를 피하려는 것이기도 하다).
    return ((pred - tgt).pow(2) * valid).sum() / (valid.sum().clamp(min=1.0) * pred.shape[-1])


def readout_aux_val(raw_model, data, device):
    """[R340] val 용 readout subject 3D 예측 지표: (MSE, 평균 L2 거리) — 학습 `train/readout_aux_obb` 와 같은 MSE 와
    norm_scale 단위 3D 거리 (valid 프레임 평균). sample() 마지막 forward 의 `readout_aux_pred` (추론과 같은 조건) 를 읽는다.
    타깃이 target_track 이 아니거나 (srccam_target) 예측이 없으면 None."""
    pred = getattr(raw_model, 'readout_aux_pred', None)
    tt = data.get('target_track')
    if pred is None or tt is None or data.get('srccam_target') is not None or pred.shape[-1] != 3:
        return None
    tt = tt.to(device).float()
    if tt.shape[1] != pred.shape[1]:
        tt = F.interpolate(tt.transpose(1, 2), size=pred.shape[1], mode='linear', align_corners=True).transpose(1, 2)
    v = tt[..., 3]; n = v.sum().clamp(min=1.0)
    d = pred.float() - tt[..., :3]
    return (d.pow(2).sum(-1) * v).sum() / (n * 3), (d.norm(dim=-1) * v).sum() / n


def start_pose_loss(raw_model, data, device):
    """[new 2026-09-22 / D261] 시작 pose 회귀 손실. 반환 (loss, trans_err_u, rot_err_deg).

    타깃은 `dataset_dl3dv._start_pose` 의 (B,9) = 소스 frame s 카메라 기준 target frame0 의
    6D 회전(w2c R 앞 두 열) + trans/norm_scale. `cam_param` 과 같은 분모라 궤적과 한 눈금이다.
    회전과 이동을 한 MSE 로 묶는 이유: 6D 회전 채널은 단위벡터 두 개라 크기가 O(1) 이고,
    trans 도 norm_scale 로 나눠 O(1) 이라 이미 같은 눈금이다 (별도 가중치를 두면 arm 간
    비교축이 하나 더 는다).

    로깅용 두 값은 손실이 아니라 **읽기용**이다: trans_err 는 u 단위 L2, rot_err 는 6D 를
    Gram-Schmidt 로 되돌린 R 사이의 측지 각(도). 손실이 내려가는데 rot_err 가 안 내려가면
    이동만 맞히고 있다는 뜻이라 그 둘을 갈라 둔다.

    head 가 꺼져 있거나 코퍼스에 start_pose 가 없으면 None → 손실이 기존 arm 과 비트 동일.
    """
    pred = getattr(raw_model, 'start_pred', None)
    tgt = data.get('start_pose')
    if pred is None or tgt is None:
        return None
    tgt = tgt.to(device).float()                                    # (B,9)
    pred = pred.float()
    loss = F.mse_loss(pred, tgt)
    with torch.no_grad():
        trans_err = (pred[:, 6:9] - tgt[:, 6:9]).norm(dim=-1).mean()

        def _r(v):                          # 6D -> R (Zhou et al. Gram-Schmidt)
            a, b = v[:, 0:3], v[:, 3:6]
            e1 = F.normalize(a, dim=-1)
            e2 = F.normalize(b - (e1 * b).sum(-1, keepdim=True) * e1, dim=-1)
            return torch.stack([e1, e2, torch.cross(e1, e2, dim=-1)], dim=-1)

        rel = _r(pred).transpose(1, 2) @ _r(tgt)
        cos = ((rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]) - 1.0) / 2.0
        rot_err = torch.rad2deg(torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))).mean()
    return loss, trans_err, rot_err


def collision_loss(cfg, camera_vae, noisy_x, v_pred, tau, data, device):
    """[R429] ESDF hinge 보조 손실 (flow matching 전용). x0_hat = x_t − τ·v (선형 경로) → frozen VAE decode → 카메라 중심 c = −Rᵀt
    (frame-s 카메라 / norm_scale = 거리장 좌표, aim_loss 게이지 주석 참고) → 세그먼트 거리장 (`occ_edt`, 정적 occupied 까지 거리 / norm_scale) 을
    trilinear 로 읽어 relu(margin − d)² / margin² . τ < collision_loss_max_tau 표본만 (τ 큰 x0_hat 은 궤적이라 부를 수 없다).
    근거: ThreeDiff 류 SDF 손실 ReLU(d_th − d_sdf)², DIMOS voxel penetration 손실. 반환 (loss, 충돌 프레임 비율 (d < 0.02), n 표본)."""
    edt = data.get('occ_edt')
    if edt is None:
        return None
    edt = edt.to(device).float()
    B = noisy_x.shape[0]
    x0_hat = (noisy_x - tau.view(-1, 1, 1) * v_pred).clamp(-30.0, 30.0)
    traj_hat = camera_vae.decode(x0_hat * cfg.vae_latent_scale) if getattr(cfg, 'use_vae', False) else x0_hat
    T = traj_hat.shape[1]
    R = compute_rotation_matrix_from_ortho6d(traj_hat[..., 0:6].reshape(-1, 6)).view(B, T, 3, 3)
    c = -torch.einsum('...ji,...j->...i', R, traj_hat[..., 6:9])                  # (B,T,3) frame-s / norm_scale
    half = float(getattr(cfg, 'occ_grid_half', 2.0) or 2.0)
    grid = (c[..., [2, 1, 0]] / half).float().view(B, 1, 1, T, 3)              # bf16 autocast 아래에서도 grid·edt dtype 을 맞춘다                         # grid_sample 마지막 축 (W,H,D) = 격자 (z,y,x)
    d = F.grid_sample(edt, grid, mode='bilinear', padding_mode='border', align_corners=False).view(B, T)
    mg = float(getattr(cfg, 'collision_loss_margin', 0.05))
    m = (tau < float(getattr(cfg, 'collision_loss_max_tau', 0.5))).float().view(B, 1).expand(B, T)
    h = torch.relu(mg - d) ** 2 / mg ** 2
    loss = (h * m).sum() / m.sum().clamp(min=1.0)
    frac = ((d < 0.02).float() * m).sum() / m.sum().clamp(min=1.0)
    return loss, frac.detach(), m[:, 0].sum().detach()


def aim_loss(cfg, camera_vae, noise_scheduler, noisy_x, noise_pred, timesteps, data, device):
    """[new 2026-09-20, D206] 카메라 forward 와 (카메라중심→subject) 사이 각을 좁히는 보조 손실.

    readout_aux_loss 와의 차이: 저쪽은 **별도 head** 가 subject 좌표를 맞히는 표현 손실이라
    DiT 출력에 기울기가 안 닿는다. 여기서는 DiT 가 예측한 eps 로 x0 를 복원하고 **궤적 VAE 로
    디코드해서** 실제 카메라 pose 를 만든 뒤 각을 재므로, 기울기가 noise_pred 를 통해 궤적으로
    직접 간다 (VAE 는 eval + frozen 이라 파라미터는 안 움직이고 통로 역할만 한다).

    ── 게이지 (둘이 같은 자여야 뺄셈이 성립한다) ──────────────────────────────────────────
      target_track (B,T,4)[xyz, valid] : frame-s 카메라 좌표의 subject OBB center / avg_scale
                                         (dataset_dl3dv._track_cond)
      decode(x0_hat) (B,T,11)          : rel_f = E_f @ inv(E_s) 의 rot6d + t/avg_scale
                                         (dataset_dl3dv._target_out 의 cam_param 규약)
    rot6d -> R 은 `compute_rotation_matrix_from_ortho6d` 가 x,y,z 를 **열**로 붙인 w2c 회전이다.
      카메라 중심  c = -R^T t          (frame-s 좌표)
      카메라 forward = R^T·(0,0,1) = R 의 **셋째 행**  -> `R[..., 2, :]`
    분모(avg_scale)까지 같으므로 c 와 q 를 바로 뺄 수 있다.

    ── 마스크 3중 ────────────────────────────────────────────────────────────────────────
      valid        : anchor 를 scene_graph 에서 못 찾은 변이 제외 (track 채널 3)
      aim_look_at  : `aim=="look_at"` 변이만 (cfg.aim_loss_gate='all' 이면 이 항 생략).
                     free-moving 은 GT 각이 27~32° 라 손실이 GT 와 싸운다.
      t < max_t    : x0_hat 은 1/sqrt(ᾱ_t) 배라 t 가 크면 궤적이라 부를 수 없다.
    전부 걸러지면 분자가 0 이라 손실 0 (clamp 는 0 나눗셈 방지 + .item() 동기화 회피).

    반환: (loss_aim, mean_angle_deg, n_used) — 셋 다 0-dim tensor. 조건이 없으면 None.
    """
    tt = data.get('target_track')
    if tt is None:
        return None
    B, T = noisy_x.shape[0], tt.shape[1]

    # x0_hat: DDPM 의 eps -> x0 복원. scheduler 가 v/sample 예측이면 이 식이 틀리므로 막는다.
    if str(getattr(cfg, 'prediction_type', 'epsilon')) != 'epsilon':
        raise ValueError(f"aim_loss 는 prediction_type='epsilon' 전용이다 "
                         f"(got {cfg.prediction_type!r}) — x0 복원식을 같이 고칠 것")
    ac = noise_scheduler.alphas_cumprod.to(device=device, dtype=noisy_x.dtype)[timesteps]
    ac = ac.view(-1, *([1] * (noisy_x.dim() - 1)))
    x0_hat = (noisy_x - (1.0 - ac).sqrt() * noise_pred) / ac.sqrt().clamp(min=1e-8)
    # 게이트 밖(t 큰) 표본은 여기서 수천 배로 튄다. 마스크가 0 을 곱해 주지만 그 전에 VAE 를
    # 통과하므로 inf -> 0*inf = NaN 이 될 수 있다. 유한 범위로 자른다 (게이트 안 표본은
    # |x0| ~ 1 스케일이라 이 clamp 에 안 닿는다 = 손실값에 영향 없음).
    x0_hat = x0_hat.clamp(-30.0, 30.0)

    if getattr(cfg, 'use_vae', False):
        traj_hat = camera_vae.decode(x0_hat * cfg.vae_latent_scale)          # (B,T,11)
    else:
        traj_hat = x0_hat
    if traj_hat.shape[1] != T:
        tt = F.interpolate(tt.transpose(1, 2).float(), size=traj_hat.shape[1],
                           mode='linear', align_corners=True).transpose(1, 2)
        T = traj_hat.shape[1]
    tt = tt.to(device).float()                                               # (B,T,4)

    R = compute_rotation_matrix_from_ortho6d(
        traj_hat[..., 0:6].reshape(-1, 6)).view(B, T, 3, 3)
    _tr = str(getattr(cfg, 'trans_repr', 'w2c'))
    if _tr == 'w2c':
        c = -torch.einsum('...ji,...j->...i', R, traj_hat[..., 6:9])         # -R^T t
    elif _tr == 'c2w':
        c = traj_hat[..., 6:9]                                               # 이미 카메라 중심
    else:
        raise ValueError(f"trans_repr must be 'w2c' | 'c2w', got {_tr!r}")
    fwd = R[..., 2, :]                                                       # R^T·(0,0,1)

    d = tt[..., :3] - c
    cos = (fwd * d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)).sum(-1)   # (B,T)

    m = tt[..., 3]                                                           # valid
    if str(getattr(cfg, 'aim_loss_gate', 'look_at')) == 'look_at':
        a = data.get('aim_look_at')
        if a is None:
            raise KeyError("aim_loss_gate='look_at' 인데 배치에 'aim_look_at' 이 없다 — "
                           "dataset_dl3dv.__getitem__ 의 aim 배선을 확인할 것")
        m = m * a.to(device).float().view(B, 1)
    m = m * (timesteps < int(getattr(cfg, 'aim_loss_max_t', 250))).float().view(B, 1)

    n = m.sum()
    loss = ((1.0 - cos) * m).sum() / n.clamp(min=1.0)
    deg = (torch.rad2deg(torch.acos(cos.detach().clamp(-1.0, 1.0))) * m).sum() / n.clamp(min=1.0)
    return loss, deg, n


# [new 2026-09-25, R58/D286] cfg.video_onfly 의 frozen ViT + 학습 connector. main()/eval_testset 이
# `models.molmo2_video_connector.build_video_onfly` 로 채운다. None(기본)이면 아래 분기가 안 돈다.
VIDEO_ONFLY = None
DPO_REF = None   # [R430] Diffusion-DPO 기준 모델 (main 이 채운다)


def build_video_cond(data, device):
    """[new 2026-09-03] PE-AV 스트림(D117 video CA) 을 모델 kwargs dict 로 만든다.

    데이터셋이 `peav_video` 를 안 실어 주면 **빈 dict** 라 model(...) 호출이 글자 그대로
    예전과 같아진다 (video_latent_dim=0 인 arm 은 이 경로 자체가 no-op).
    `peav_text` 는 두 arm 에서 쓰임이 다르다 — arm A 는 video CA 의 key/value 앞쪽에 붙고
    (`video_text_dim>0`), arm B 는 umt5 를 대신해 **text CA** 로 들어간다. 그 갈래는
    `cfg.video_text_in_stream` 이 정하고, 여기서는 arm A 일 때만 kwargs 에 담는다."""
    kw = {}
    if 'peav_video' in data:
        kw['video_emb'] = data['peav_video'].to(device).float()
    elif 'video_feat' in data and VIDEO_ONFLY is not None:
        # [new 2026-09-27, R58] frozen ViT 출력 캐시 — ViT 를 건너뛰고 connector 만 돈다.
        _conn = VIDEO_ONFLY['conn']
        with torch.set_grad_enabled(_conn.training):
            kw['video_emb'] = _conn(data['video_feat'].to(device, non_blocking=True)).float()
    elif 'video_frames' in data and VIDEO_ONFLY is not None:
        # frozen ViT 는 no_grad, connector 는 학습 모드일 때만 graph 를 만든다 — 호출부(학습 루프)가
        # `with torch.no_grad()` 안이라 set_grad_enabled 로 다시 켠다. val/sample 은 model.eval()
        # 이 connector 도 eval 로 내리므로 graph 가 안 생긴다.
        _feat = VIDEO_ONFLY['vit'](data['video_frames'].to(device, non_blocking=True))
        _conn = VIDEO_ONFLY['conn']
        with torch.set_grad_enabled(_conn.training):
            kw['video_emb'] = _conn(_feat).float()
    # [R291] soft-argmax readout 용 토큰별 3D 점 (dataset video_patch_points). 없으면 키 없음 = 예전과 같은 호출.
    if 'subject_pts' in data:          # [R361] subject 3D 점 집합 → 모델 set encoder (video CA 없는 arm 에서도)
        kw['subject_pts'] = data['subject_pts'].to(device).float()
    if 'occ_grid' in data:             # [R425] 3D 점유 격자 → 모델 occ CA
        kw['occ_grid'] = data['occ_grid'].to(device).float()
    if 'depth_vid' in data:            # [R482] 소스 depth 영상 → 모델 depth CA
        kw['depth_vid'] = data['depth_vid'].to(device).float()
    if 'depth_vid_raw' in data:        # [R591] dense depth 채널을 GPU 에서 조립 (_depth_vid_dense 와 같은 값)
        kw['depth_vid'] = dense_depth_on_gpu(data['depth_vid_raw'], data['depth_vid_dynbits'], data['depth_vid_ns'], device)
    if 'dv_cam' in data:               # [R588] dense Plücker 용 소스 카메라 (T,16)
        kw['dv_cam'] = data['dv_cam'].to(device).float()
    if 'pc_static' in data:            # [R582] 4D 점 구름 → MMDiT 기하 stream
        for k in ('pc_static', 'pc_dyn'):
            kw[k] = data[k].to(device).float()
        for k in ('pc_static_valid', 'pc_dyn_valid'):
            kw[k] = data[k].to(device).bool()
        if 'pc_static_feat' in data:   # [R1038]
            kw['pc_static_feat'] = data['pc_static_feat'].to(device).float()
    if kw and 'video_points' in data:
        kw['video_points'] = data['video_points'].to(device).float()
        kw['video_points_valid'] = data['video_points_valid'].to(device).bool()
    if kw and getattr(cfg, 'video_text_in_stream', False) and 'peav_text' in data:
        kw['video_text_emb'] = data['peav_text'].to(device).float()
        kw['video_text_mask'] = data['peav_text_mask'].to(device).bool()
    return kw


def dense_depth_on_gpu(raw, dynbits, ns, device):
    """[R591] (B,T,S,S) fp16 z · (B,T·S·S/8) uint8 packbits · (B,) norm_scale → (B,3,T,S,S) [log1p(z/ns)·valid, valid, dyn·valid].
    dataset._depth_vid_dense (CPU) 와 같은 식·같은 fp16 반올림 — 학습이 보는 값이 바뀌지 않는다."""
    d = raw.to(device, non_blocking=True).float()
    B, T, S, _ = d.shape
    sh = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
    dyn = ((dynbits.to(device, non_blocking=True)[..., None] >> sh) & 1).reshape(B, -1)[:, :T * S * S].reshape(B, T, S, S).float()
    v = (d > 0).float()
    x = torch.stack([torch.log1p(d / ns.to(device).float().view(B, 1, 1, 1)) * v, v, dyn * v], 1)
    return x.half().float()


def dit_pc_kw(cfg):
    """[R684] DiT (cross-attention) 판 4D 점 구름 · Molmo2 패치 3D PE kwargs (train·eval 공용). 꺼져 있으면 빈 dict = 예전과 같다."""
    kw = {}
    if getattr(cfg, 'scene_points4d_cond', False):
        kw.update(pc_cond=True, pc_dyn_queries=int(getattr(cfg, 'pc_dyn_queries', 8)), pc_dropout=float(getattr(cfg, 'pc_dropout', 0.1)))
    if getattr(cfg, 'video_point_pe', False):
        assert getattr(cfg, 'video_patch_points', False), "video_point_pe 는 video_patch_points=true (patch_points_8x8) 가 필요"
        kw['video_point_pe'] = True
    return kw


def mmdit_kw(cfg):
    """[R582] MMDiT 전용 kwargs (train·eval 공용). 4D 점 구름 · Molmo2 패치 3D PE 를 켜고, depth 영상을 껐으면 모듈도 안 만든다.
    R580 (depth_vid_cond=true, 점 없음) 은 빈 dict 라 예전과 같다."""
    kw = {}
    if not getattr(cfg, 'depth_vid_cond', False):
        kw['depth_vid_cond'] = False
    if getattr(cfg, 'scene_points4d_cond', False):
        kw.update(pc_cond=True, pc_dyn_queries=int(getattr(cfg, 'pc_dyn_queries', 8)), pc_dropout=float(getattr(cfg, 'pc_dropout', 0.1)))
        if int(getattr(cfg, 'pc_static_feat_dim', 0) or 0) > 0:   # [R1038] Utonia 정적 점 특징
            kw['pc_static_feat_dim'] = int(cfg.pc_static_feat_dim)
    if getattr(cfg, 'video_point_pe', False):
        assert getattr(cfg, 'video_patch_points', False), "video_point_pe 는 video_patch_points=true (patch_points_8x8) 가 필요"
        kw['video_point_pe'] = True
    if getattr(cfg, 'video_dense_pe', False):                     # [R600] dense depth·Plücker 특징을 Molmo2 8x8 패치에 더함
        assert getattr(cfg, 'depth_vid_dense', False), "video_dense_pe 는 depth_vid_dense=true 가 필요"
        kw['video_dense_pe'] = True
    if getattr(cfg, 'mmdit_qk_norm', False):                      # [R746] qk RMSNorm 실제 적용 (예전 run 은 키 없음 = 꺼짐)
        kw['qk_norm_fix'] = True
    if getattr(cfg, 'srccam_dropout', None) is not None:          # [R941] srccam 토큰 dropout (null = 모델 기본 0.1, 예전 그대로)
        kw['srccam_dropout'] = float(cfg.srccam_dropout)
    return kw


@torch.no_grad()
def sample(model, scheduler, traj_len, text_emb, text_masks, point_emb, point_mask, generator=None,
           cond=None, video_kw=None, step_cb=None, x_init=None, t_start=None, guide=None):
    """generator: x_T 추첨용 **CPU** torch.Generator. None 이면 전역 RNG (기존 동작).

    guide: [R893] fm 전용 x0 보정 콜백 `guide(x0, i, n) -> x0' | None` (예 utils/collision_guidance.make_guide).
    x0 = x_t − τv 를 넘기고, 새 x0' 를 돌려주면 v' = (x_t − x0') / τ 로 다시 써서 Euler 한 스텝 (F6 framing guidance 와 같은 꼴).
    기본 None 이면 호출 자체가 없어 예전과 비트 동일.

    step_cb: denoising 스텝 1회가 끝날 때마다 `step_cb(i)` 를 부른다 (계측용). 기본 None 이면
    호출 자체가 없어 기존 동작·속도 그대로다 (eval_testset.py --timing 만 채운다).

    이걸 넘기면 sampling 이 완전히 결정적이 된다 — cfg.sampling_type='ddim' 의 DDIMScheduler
    는 eta=0 이라 step() 이 노이즈를 안 뽑으므로 확률적 요소가 x_T 하나뿐이기 때문이다.
    ('ddpm' 으로 바꾸면 step() 이 전역 RNG 에서 다시 뽑으므로 이 보장이 깨진다.)
    CPU generator 로 뽑아서 .to(device) 하는 이유는 GPU RNG 가 device/커널에 따라 다른 수열을
    내서, 같은 시드라도 GPU 를 바꾸면 다른 표본이 나오기 때문이다."""
    B = text_emb.size(0)
    device = text_emb.device
    _FRs = int(getattr(cfg, 'framing_aux_dim', 0) or 0)          # [R236/F6] framing 보조 채널 (0 = 예전)
    if isinstance(generator, (list, tuple)):   # [R932] 표본별 generator — 배치 구성과 무관하게 같은 표본은 같은 x_T (subset 재추론 재현)
        x_t = torch.stack([torch.randn(traj_len, cfg.cam_dim + _FRs, generator=g) for g in generator]).to(device)
    else:
        x_t = torch.randn(B, traj_len, cfg.cam_dim + _FRs, generator=generator).to(device)
    if _FRs > 0 and x_init is not None and x_init.shape[-1] == cfg.cam_dim:
        x_init = torch.cat([x_init, torch.zeros(*x_init.shape[:-1], _FRs, device=x_init.device, dtype=x_init.dtype)], -1)

    if str(getattr(cfg, 'objective', 'eps')) == 'fm':
        # [R109] flow matching (선형 경로, reflow 없음): x_tau = (1-tau) x0 + tau eps, 모델 출력 v = eps - x0.
        # Euler 로 tau 1 -> 0 (diffusion_inference_step 스텝, 모델 시간 입력 = tau*1000).
        # x_init/t_start 면 tau0 = t_start/1000 에서 (1-tau0) x_init + tau0 eps 로 시작해 남은 비율만큼 스텝.
        n = int(cfg.diffusion_inference_step)
        tau0 = 1.0
        if x_init is not None and t_start is not None:
            if int(t_start) <= 0:
                return x_init.to(device)[..., :cfg.cam_dim]          # [R113] 순수 VAE roundtrip
            tau0 = min(1.0, float(t_start) / 1000.0)
            x_t = (1.0 - tau0) * x_init.to(device) + tau0 * x_t
            n = max(1, int(round(n * tau0)))
        taus = torch.linspace(tau0, 0.0, n + 1, device=device)
        for _i in range(n):
            tt = torch.full((B,), float(taus[_i]) * 1000.0, device=device)
            if guide is not None and getattr(guide, 'needs_xt', False):   # [R893 C1 dps] 모델을 거친 ∇_{x_t} — 구간 밖이면 None 이라 평소 경로
                _xn = guide.dps(lambda _x: model(_x, tt, text_emb, text_masks, point_emb, point_mask, cond=cond, **(video_kw or {})),
                                x_t, float(taus[_i]), float(taus[_i + 1] - taus[_i]), _i, n)
                if _xn is not None:
                    x_t = _xn
                    if step_cb is not None:
                        step_cb(_i)
                    continue
            v = model(x_t, tt, text_emb, text_masks, point_emb, point_mask, cond=cond, **(video_kw or {}))
            _gw = float(getattr(cfg, 'framing_guidance_w', 0.0) or 0.0)
            if _FRs > 0 and _gw > 0:
                # [R236/F6] framing 보정 inpainting: 모델이 예측한 x0 의 framing 채널에서 화면 밖 (|u|,|v| > box) 을 box 쪽으로 w 만큼
                #   끌어당긴 x0' 로 v 를 다시 쓴다 (v' = (x_t - x0') / tau). 카메라 채널은 손대지 않는다 — 다음 step 에서 모델이 맞춘다.
                _tau = float(taus[_i]); _bx = float(getattr(cfg, 'framing_guidance_box', 0.35))
                x0 = x_t - _tau * v
                f = x0[..., cfg.cam_dim:cfg.cam_dim + 2]
                x0 = x0.clone(); x0[..., cfg.cam_dim:cfg.cam_dim + 2] = f + _gw * (f.clamp(-_bx, _bx) - f)
                v = (x_t - x0) / max(_tau, 1e-4)
            if guide is not None and not getattr(guide, 'needs_xt', False):   # [R893] 충돌 guidance (기본 None = 예전 그대로)
                _tau = float(taus[_i])
                _x0g = guide(x_t - _tau * v, _i, n, x_t=x_t, v=v, tau=_tau)
                if _x0g is not None:
                    v = (x_t - _x0g) / max(_tau, 1e-4)
            x_t = x_t + (taus[_i + 1] - taus[_i]) * v
            if step_cb is not None:
                step_cb(_i)
        return x_t[..., :cfg.cam_dim]

    scheduler.set_timesteps(num_inference_steps=cfg.diffusion_inference_step, device=device)
    ts = scheduler.timesteps
    # [R102] x_init(=GT latent) + t_start 를 주면 SDEdit 식으로 x_init 에 t_start 수준 노이즈를 얹어
    #   t<=t_start 스텝만 돈다. None 이면 기존 (순수 노이즈 x_T 에서 전 스텝).
    if x_init is not None and t_start is not None:
        if int(t_start) <= 0:
            # [R113] t_start=0: 모델을 한 번도 안 부르고 GT latent 를 그대로 돌려준다 = 순수 VAE roundtrip
            #   (호출부가 decode 한다). "떨림이 VAE 에서 오나" 진단용.
            return x_init.to(device)[..., :cfg.cam_dim]
        ts = ts[ts <= int(t_start)]
        x_t = scheduler.add_noise(x_init.to(device), x_t, ts[:1].expand(B))
    for _i, t in enumerate(ts):
        timesteps = torch.full(
            (B,),
            t,
            device=device,
        )
        noise_pred = model(x_t, timesteps.float(), text_emb, text_masks, point_emb, point_mask,
                           cond=cond, **(video_kw or {}))
        x_t = scheduler.step(noise_pred, t, x_t).prev_sample
        if step_cb is not None:
            step_cb(_i)
    return x_t[..., :cfg.cam_dim]          # [R236/F6] framing 채널 (있으면) 은 버린다


from tau_sampler import sample_tau


def per_token_flow_loss(model, z, text_emb, text_mask, geo_emb, geo_mask, return_stats=False):
    """Diffusion-Forcing rectified-flow loss on the causal-VAE latent z (B, W, D).
      eps~N(0,1); z_noisy=(1-tau)z+tau*eps; v_target=eps-z; model predicts v (per-token tau).
      tokens with tau < cfg.loss_tau_min are context -> excluded from loss.
    Batch-level 10% text CFG dropout (null embedding)."""
    B, W, _ = z.shape
    device = z.device
    eps = torch.randn_like(z)
    tau, labels = sample_tau(B, W, device)                       # (B,W), (B,)
    tau_e = tau.unsqueeze(-1)
    z_noisy = (1 - tau_e) * z + tau_e * eps
    v_target = eps - z
    if torch.rand(1).item() < getattr(cfg, 'cfg_dropout_p', 0.1):  # batch-level CFG dropout
        text_emb = torch.zeros_like(text_emb)
        text_mask = torch.ones_like(text_mask)
    v_pred = model(z_noisy, tau * 1000.0, text_emb, text_mask, geo_emb, geo_mask)  # per-token time
    mask = (tau >= getattr(cfg, 'loss_tau_min', 0.02)).float()   # (B,W)
    per_tok = ((v_pred - v_target) ** 2).mean(-1)                 # (B,W)
    denom = mask.sum().clamp(min=1.0)                            # zero-denom guard
    loss = (mask * per_tok).sum() / denom
    if return_stats:
        return loss, tau.detach(), labels.detach(), per_tok.detach()
    return loss


def _ar_chunk_bounds(T, chunk_size):
    """[(s,e), ...] covering [0,T) in chunks of chunk_size (last may be smaller)."""
    bounds, s = [], 0
    while s < T:
        bounds.append((s, min(s + chunk_size, T)))
        s += chunk_size
    return bounds


def ar_train_loss(raw_model, scheduler, traj_latents, text_emb, text_mask, geo_emb, geo_mask, chunk_size):
    """Chunk-wise AR DDPM loss: for each chunk, past chunks are CLEAN (teacher-forcing),
    current chunk gets fresh DDPM noise at a per-chunk timestep; causal self-attn conditions
    the current chunk on the clean past + text + geo. Loss = mean MSE(pred_noise, noise)."""
    B, T, _ = traj_latents.shape
    device = traj_latents.device
    total, n = 0.0, 0
    for s, e in _ar_chunk_bounds(T, chunk_size):
        cur = traj_latents[:, s:e]
        history = traj_latents[:, :s] if s > 0 else None
        noise = torch.randn_like(cur)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (B,), device=device).long()
        noisy = scheduler.add_noise(cur, noise, t)
        pred = raw_model.forward_ar(noisy, t.float(), text_emb, text_mask, geo_emb, geo_mask, history=history)
        total = total + F.mse_loss(pred, noise)
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def ar_sample(raw_model, scheduler, traj_len, text_emb, text_masks, geo_emb, geo_mask, chunk_size, cam_dim):
    """Autoregressive generation: denoise chunk 0 from noise, then each next chunk
    conditioned on the previously generated (clean) chunks via causal self-attn."""
    B, device = text_emb.size(0), text_emb.device
    scheduler.set_timesteps(num_inference_steps=cfg.diffusion_inference_step, device=device)
    generated = None
    for s, e in _ar_chunk_bounds(traj_len, chunk_size):
        x = torch.randn(B, e - s, cam_dim, device=device)
        for tt in scheduler.timesteps:
            t = torch.full((B,), tt, device=device).float()
            noise_pred = raw_model.forward_ar(x, t, text_emb, text_masks, geo_emb, geo_mask, history=generated)
            x = scheduler.step(noise_pred, tt, x).prev_sample
        generated = x if generated is None else torch.cat([generated, x], dim=1)
    return generated

def train():
    T = cfg.diffusion_max_step 
    traj_len = cfg.num_cam
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(log_with="wandb", mixed_precision="bf16", kwargs_handlers=[ddp_kwargs])
    device = accelerator.device

    # ---- resume: peek checkpoint. full = {model,opt,global_step,epoch,best_val,...};
    #      a pure state_dict (old last.pth) -> weights-only warm-start. ----
    _resume = None
    if getattr(cfg, 'load_ckpt_path', None):
        _resume = torch.load(cfg.load_ckpt_path, map_location='cpu')
        if not (isinstance(_resume, dict) and 'model' in _resume):
            _resume = {'model': _resume, '_weights_only': True}
    _full_resume = _resume is not None and not _resume.get('_weights_only', False)

    if accelerator.is_main_process:
        if _full_resume and _resume.get('exp_name'):
            exp_name = _resume['exp_name']                 # reuse result dir + wandb run
        else:
            exp_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + f'_{cfg.exp_name}'
    else:
        exp_name = None
    exp_name = broadcast_object_list([exp_name])[0]
    result_dir = os.path.abspath(os.path.join('../results', exp_name))
    os.makedirs(result_dir, exist_ok=True)
    ckpt_dir = os.path.join(result_dir, 'ckpts')
    os.makedirs(ckpt_dir, exist_ok=True)
    eval_data_dir = os.path.join(result_dir, 'test')
    os.makedirs(eval_data_dir, exist_ok=True)

    _wandb_init = {"name": f"{exp_name}"}
    if _full_resume and _resume.get('wandb_id'):           # continue the same wandb run
        _wandb_init = {"id": _resume['wandb_id'], "resume": "allow", "name": f"{exp_name}"}
    accelerator.init_trackers(
        project_name=str(getattr(cfg, "wandb_project", None) or "camera-diffusion-training"),   # [R165] overfit 은 camera-overfit
        config=cfg_dict,
        init_kwargs={"wandb": _wandb_init},
    )
    try:
        _wandb_id = accelerator.get_tracker("wandb", unwrap=True).id
    except Exception:
        _wandb_id = None

    if accelerator.is_main_process:            # full resolved config as YAML (run + wandb dir)
        from hydra_cfg import save_cfg_yaml
        save_cfg_yaml(cfg_dict, os.path.join(result_dir, 'config.yaml'))
        try:
            save_cfg_yaml(cfg_dict, os.path.join(wandb.run.dir, 'config.yaml'))
        except Exception as _e:
            print(f"(train) wandb config.yaml save skipped: {_e}")

    trainer = Trainer(cfg=cfg)
    trainer._make_batch_generator()
    # NOTE: trainer._make_model() removed — it allocated an unused DataParallel model
    # on GPU (get_model() defaults to cam_dim=11); training builds its own `model` below.

    # [R114] zero terminal SNR (Lin et al. 2023). 기본 false/leading = 예전 스케줄 그대로(인자를 안 넘긴 것과 같다).
    #   true 면 t=999 에서 alphas_cumprod=0 (입력이 순수 noise) — eps 가 정의되지 않으므로 prediction_type=v_prediction 과,
    #   추론이 999 부터 시작하도록 timestep_spacing=trailing 을 같이 쓴다.
    _zsnr_kw = {}
    if bool(getattr(cfg, 'rescale_betas_zero_snr', False)):
        _zsnr_kw['rescale_betas_zero_snr'] = True
    if str(getattr(cfg, 'timestep_spacing', 'leading') or 'leading') != 'leading':
        _zsnr_kw['timestep_spacing'] = str(cfg.timestep_spacing)
    if _zsnr_kw.get('rescale_betas_zero_snr') and str(cfg.prediction_type) == 'epsilon':
        raise ValueError("rescale_betas_zero_snr=true 는 prediction_type=v_prediction 과 같이 써야 한다 (t=999 에서 eps 불능)")
    if cfg.sampling_type == "ddpm":
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=T,
            prediction_type=cfg.prediction_type,
            beta_schedule=cfg.beta_schedule,
            clip_sample=cfg.clip_sample,
            set_alpha_to_one=cfg.set_alpha_to_one,
            steps_offset=cfg.steps_offset,
            beta_start=cfg.beta_start,
            beta_end=cfg.beta_end,
            **_zsnr_kw,
        )
    elif cfg.sampling_type == "ddim":
        noise_scheduler = DDIMScheduler(
            num_train_timesteps=T,
            prediction_type=cfg.prediction_type,
            beta_schedule=cfg.beta_schedule,
            clip_sample=cfg.clip_sample,
            set_alpha_to_one=cfg.set_alpha_to_one,
            steps_offset=cfg.steps_offset,
            beta_start=cfg.beta_start,
            beta_end=cfg.beta_end,
            **_zsnr_kw,
        )    

    pc_encoder = PCEncoder().to(device) if PCEncoder is not None else None
    # Geo encoder (image-based, frozen, on-the-fly). Feeds the latent model's geo latent.
    # TODO(C-4): switch the training loop below to compute geo_emb/geo_mask via
    #   geo_emb, geo_mask = geo_encoder(images, cam_token)
    # (needs the dataset to provide multi-view images) instead of pc_embeds/pc_masks.
    geo_encoder = build_geo_encoder(cfg).to(device) if getattr(cfg, 'geo_encoder', None) else None
    if cfg.text_encoder == 'T5':
        text_encoder = T5EncoderModel(
            text_len=cfg.text_len,
            dtype=cfg.t5_dtype,
            device=device,
            checkpoint_path=os.path.join(cfg.t5_checkpoint_dir, cfg.t5_checkpoint_path),
            tokenizer_path=os.path.join(cfg.t5_checkpoint_dir, cfg.t5_tokenizer_path),
            shard_fn=None)
        # [new 2026-09-19] prefill 캐시가 있으면 조회로 대체한다. 원래 인코더는 **살려 둔 채**
        # fallback 으로 넘겨서, 캐시에 없는 캡션이 와도 결과가 달라지지 않게 한다.
        # cfg.text_emb_cache_path 가 null 이면 이 줄은 아무 일도 안 한다 (예전 동작 그대로).
        if getattr(cfg, 'text_emb_cache_path', None):
            from models.t5 import CachedT5TextEmbeddings
            # [11-05 v6 반반] text_emb_cache_mix_path: prompts_file_mix 문장 캐시를 두 번째 단으로 끼운다.
            # 주 캐시 miss → mix 캐시 → 그래도 miss 면 live umT5 (사슬 fallback, 병합 파일 불필요). null = 예전 그대로.
            if getattr(cfg, 'text_emb_cache_mix_path', None):
                text_encoder = CachedT5TextEmbeddings(
                    cfg.text_emb_cache_mix_path, fallback=text_encoder, text_len=cfg.text_len,
                    mmap=bool(getattr(cfg, 'text_emb_cache_mmap', True)))
            text_encoder = CachedT5TextEmbeddings(
                cfg.text_emb_cache_path, fallback=text_encoder, text_len=cfg.text_len,
                mmap=bool(getattr(cfg, 'text_emb_cache_mmap', True)))
    elif cfg.text_encoder == 'CLIP':
        from core_pkg.common.utils.clip_utils import get_model, encode_text_clip
        text_encoder, tokenizer = get_model(cfg.clip_repo_name, device=device)
    
    # [new] cfg.geo_cam_embed widens the geo cross-attention input: geo_proj sees
    # geo_latent_dim + geo_cam_embed_dim instead of geo_latent_dim. Off (0) -> identical model.
    _geo_kw = {}
    if getattr(cfg, 'geo_cam_embed', None):
        # relfirst = 11 raw dims per view (rot6d + trans + fx/2cx, fy/2cy);
        # plucker  = 6 raw dims per patch token (direction + moment).
        _raw = 6 if cfg.geo_cam_embed == 'plucker' else 11
        _geo_kw = dict(geo_latent_dim=getattr(cfg, 'geo_latent_dim', 768),
                       geo_cam_raw_dim=_raw,
                       geo_cam_embed_dim=getattr(cfg, 'geo_cam_embed_dim', 128))
        print(f"(model) geo_cam_embed={cfg.geo_cam_embed}: geo_proj input = "
              f"{_geo_kw['geo_latent_dim']} + {_geo_kw['geo_cam_embed_dim']}")
    # [new 2026-09-22 / D262] cfg.srccam_cond: geo CA 의 key/value 를 DA3 대신 소스 카메라
    # 궤적 49 프레임으로 채운다 (dataset_dl3dv._srccam_tokens). 인코더가 없으므로
    # geo_latent_dim 은 그 raw 차원 그대로이고, raw 기하량이라 2-layer MLP + 시간 PE 를 붙인다.
    if getattr(cfg, 'srccam_cond', None):
        assert not getattr(cfg, 'geo_encoder', None), \
            "srccam_cond 는 geo CA 자리를 쓴다 — geo_encoder: null 이어야 한다"
        assert not getattr(cfg, 'geo_cam_embed', None), \
            "srccam_cond 와 geo_cam_embed 는 같이 못 쓴다 (둘 다 geo_proj 입력을 정한다)"
        _srd = 54 if str(cfg.srccam_cond) == 'plucker' else 11
        _geo_kw = dict(geo_latent_dim=_srd, geo_in_mlp=True, geo_pe=True)
        print(f"(model) srccam_cond={cfg.srccam_cond}: geo CA = 소스 카메라 49 토큰 x {_srd}-d "
              f"-> MLP -> hidden (+sinusoidal PE). DA3 스트림 없음.")
    # [new 2026-08-27] cfg.target_track_dim>0: subject OBB track 을 x_t 채널에 concat.
    # 0 (기본) 이면 cond_dim=0 -> cam_in 이 기존과 동일 (state_dict/동작 비트 동일).
    _track_dim = int(getattr(cfg, 'target_track_dim', 0) or 0)
    _track_dim += 5 if getattr(cfg, 'subject_bbox_cond', False) else 0   # [R243] 2D bbox [cx,cy,w,h,valid]
    _track_dim += 4 if getattr(cfg, 'subject_uv_cond', False) else 0    # [R332] Molmo2 2D track [u,v,observed,valid]
    _track_dim += 9 if getattr(cfg, 'subject_box_cond', False) else 0   # [R357] 3D OBB 반축 3x3
    if _track_dim > 0:
        assert not getattr(cfg, 'is_ar', False) and not getattr(cfg, 'per_token_noise', False), \
            "target_track_dim>0 은 표준 diffusion 경로에만 배선되어 있다 (is_ar/per_token_noise 미지원)"
        # dropout / val 조건은 로그에 안 남으면 나중에 run 을 봐도 어느 쪽인지 알 수 없다.
        print(f"(model) target_track_dim={_track_dim}: cam_in input = cam_dim + {_track_dim} | "
              f"train dropout={float(getattr(cfg, 'target_track_dropout', 0.1))} | "
              f"val cond={'null (track 없이)' if getattr(cfg, 'target_track_val_drop', False) else 'track'}")
    # [new 2026-09-03] D117 video CA. cfg.video_latent_dim=0 (기본) 이면 _vid_kw 가 비어 있어
    # 모델 구조·state_dict 가 예전과 비트 동일하다. 1792 = PE-AV(pe-av-large) visual tower 의
    # per-frame 토큰 차원. video_text_in_stream (arm A) 이면 PE-AV text(1024) 가 같은 CA 의
    # key/value 앞쪽에 붙는다.
    _vid_kw = {}
    _vld = int(getattr(cfg, 'video_latent_dim', 0) or 0)
    if _vld > 0:
        assert not getattr(cfg, 'is_ar', False) and not getattr(cfg, 'per_token_noise', False), \
            "video_latent_dim>0 은 표준 diffusion 경로에만 배선되어 있다 (is_ar/per_token_noise 미지원)"
        # [2026-09-04] text part 차원은 cfg 가 정한다. 기본값 1024 = PE-AV text tower 라
        # D117 arm A 는 예전과 비트 동일하고, D124 Molmo2 arm 만 2560 으로 덮는다.
        _vtd = int(getattr(cfg, 'video_text_dim', 1024) or 1024) \
            if getattr(cfg, 'video_text_in_stream', False) else 0
        # [new 2026-09-21, D217] video_text_fuse: text part 를 토큰축(기존)에 붙일지 프레임 정렬
        # 채널축에 붙일지. 기본 'token' 이면 예전 arm 과 state_dict·동작이 비트 동일하다.
        _vid_kw = dict(video_latent_dim=_vld, video_text_dim=_vtd,
                       peav_in_ln=bool(getattr(cfg, 'peav_in_ln', True)),
                       video_gate=bool(getattr(cfg, 'video_gate', True)),
                       video_text_fuse=str(getattr(cfg, 'video_text_fuse', 'token') or 'token'))
        print(f"(model) video CA: video_latent_dim={_vld} video_text_dim={_vtd} "
              f"in_ln={_vid_kw['peav_in_ln']} gate={_vid_kw['video_gate']} "
              f"fuse={_vid_kw['video_text_fuse']} "
              f"(순서 text CA -> video CA -> geo CA)")
        # [new 2026-09-15] cfg.peav_readout_layers>0: 캐시 토큰을 바로 video CA 에 먹이지 않고
        # learnable shallow transformer 로 요약한 뒤 그 출력을 key/value 로 쓴다. 0 (기본) 이면
        # 모듈이 생성되지 않아 기존 arm 과 state_dict·동작이 비트 동일하다.
        _rol = int(getattr(cfg, 'peav_readout_layers', 0) or 0)
        if _rol > 0:
            _vid_kw.update(
                peav_readout_layers=_rol,
                peav_readout_queries=int(getattr(cfg, 'peav_readout_queries', 49)),
                peav_readout_aux_dim=int(getattr(cfg, 'peav_readout_aux_dim', 0) or 0),
                peav_readout_mode=str(getattr(cfg, 'peav_readout_mode', 'replace') or 'replace'),
                # [R325] 기본값이 1.0 이 됐으므로 readout 이 track3d 와 같은 xyz 를 예측하는 구성에서만 켠다 (그 밖은 0 = 예전).
                peav_readout_cond_p=(float(getattr(cfg, 'peav_readout_cond_p', 0.0) or 0.0)
                                     if (int(getattr(cfg, 'peav_readout_aux_dim', 0) or 0) == 3
                                         and int(getattr(cfg, 'target_track_dim', 0) or 0) > 0
                                         and str(getattr(cfg, 'peav_readout_aux_target', 'target_track')) == 'target_track')
                                     else 0.0),   # [R253]
                peav_readout_aux_mode=str(getattr(cfg, 'peav_readout_aux_mode', 'regress') or 'regress'),   # [R291]
                peav_readout_geo=bool(getattr(cfg, 'peav_readout_geo', False)),   # [R292]
                peav_readout_cond_noise=float(getattr(cfg, 'peav_readout_cond_noise', 0.0) or 0.0),   # [R312]
                peav_readout_cond_grad=bool(getattr(cfg, 'peav_readout_cond_grad', False)),   # [R315]
                scene_points_cond=bool(getattr(cfg, 'scene_points_cond', False)))   # [R328]
            _auxw = float(getattr(cfg, 'peav_readout_aux_w', 0.0))
            print(f"(model) peav readout: layers={_rol} "
                  f"queries={_vid_kw['peav_readout_queries']} "
                  f"aux_dim={_vid_kw['peav_readout_aux_dim']} aux_w={_auxw} "
                  f"(aux head 는 손실 전용 — 추론 경로가 호출하지 않는다)")
            if _vid_kw['peav_readout_aux_dim'] > 0:
                assert _auxw > 0, \
                    "peav_readout_aux_dim>0 인데 peav_readout_aux_w=0 이면 head 가 학습되지 않는다"
    # [R1035] video_latent_dim=0 (main T+S+G) 에서도 점 kwargs 를 넘기도록 `if _vld > 0:` 밖으로 (예전엔 V 없는 arm 에 조용히 안 넘어감).
    # [R382 FIX] subject 점 조건 kwargs 는 readout 과 무관하다 — 예전엔 위 `if _rol > 0:` 안에 있어서 readout 없는 arm
    # (MTp · MTpf · R379) 은 점 모듈 없이 학습됐다 (FIX.log 10-14). subject_pts_cond=false 면 0 = 예전과 같은 state_dict.
    if getattr(cfg, 'subject_pts_cond', False):
        _vid_kw.update(
            subject_pts_dim=int(getattr(cfg, 'subject_pts_dim', 64) or 64),   # [R361]
            subject_pts_feat=bool(getattr(cfg, 'subject_pts_feat', False)),   # [R369]
            subject_pts_mode=str(getattr(cfg, 'subject_pts_mode', 'pool') or 'pool'),   # [R379]
            subject_pts_fourier=int(getattr(cfg, 'subject_pts_fourier', 0) or 0),   # [R382]
            subject_pts_stats=bool(getattr(cfg, 'subject_pts_stats', False)))   # [R382]
    # [R425] 점유 격자 CA — readout·subject 점과 무관하게 cfg 만 본다 (R382 교훈: 조건 kwargs 를 다른 분기 안에 두지 않는다).
    # [R529 FIX] 이 두 블록이 `if _vld > 0:` (영상 feature) 안에 있어 Molmo2 없는 arm 은 depth/격자 모듈 없이 만들어졌다 → 밖으로.
    #   영상 있는 arm 은 같은 kwargs 가 들어가 예전과 같다.
    if getattr(cfg, 'occ_grid_cond', False):
        _vid_kw.update(occ_grid_cond=True,
                       occ_grid_half=float(getattr(cfg, 'occ_grid_half', 2.0) or 2.0),
                       occ_grid_dropout=float(getattr(cfg, 'occ_grid_dropout', 0.0) or 0.0),
                       occ_grid_resampler=int(getattr(cfg, 'occ_grid_resampler', 0) or 0),
                       occ_grid_resampler_layers=int(getattr(cfg, 'occ_grid_resampler_layers', 2) or 2))
    if getattr(cfg, 'depth_vid_srccam', False):                # [R578]
        assert getattr(cfg, 'depth_vid_cond', False) and getattr(cfg, 'srccam_cond', None), "depth_vid_srccam 은 depth_vid_cond 와 srccam_cond 가 둘 다 필요"
        print("(model) depth_vid_srccam: 소스 카메라 토큰을 depth resampler key/value 에 같이 (공유 시간 PE + 종류 임베딩), geo CA 는 안 씀")
    if getattr(cfg, 'depth_vid_cond', False):                  # [R482] depth 영상 (voxel 화 없음, 동적 포함)
        _vid_kw.update(depth_vid_cond=True,
                       depth_vid_dropout=float(getattr(cfg, 'depth_vid_dropout', 0.0) or 0.0),
                       depth_vid_resampler=int(getattr(cfg, 'depth_vid_resampler', 64) or 0),
                       depth_vid_resampler_layers=int(getattr(cfg, 'depth_vid_resampler_layers', 2) or 2),
                       # [R578] depth_vid_srccam: 소스 카메라 토큰 (srccam_cond 필요) 을 depth resampler 입력에 같이 — 0 = 예전
                       depth_vid_srccam_dim=((54 if str(getattr(cfg, 'srccam_cond', '')) == 'plucker' else 11)
                                             if getattr(cfg, 'depth_vid_srccam', False) else 0),
                       # [R588] depth_vid_dense: Molmo2 378² 좌표 dense depth + 픽셀 Plücker (models/dense_depth_encoder.py). false = 예전 Conv3d 경로
                       depth_vid_dense=bool(getattr(cfg, 'depth_vid_dense', False)),
                       depth_vid_dense_depth=bool(getattr(cfg, 'depth_vid_dense_depth', True)),
                       depth_vid_dense_plucker=bool(getattr(cfg, 'depth_vid_dense_plucker', True)),
                       depth_vid_dense_q=int(getattr(cfg, 'depth_vid_dense_q', 16) or 16))
    # [R429] collision 손실 배선 확인 (0 이면 안 찍힘).
    if float(getattr(cfg, 'collision_loss_w', 0.0) or 0.0) > 0:
        assert bool(getattr(cfg, 'use_vae', False)), "collision_loss 는 latent arm 전용"
        print(f"(loss) collision: w={cfg.collision_loss_w} max_tau={getattr(cfg, 'collision_loss_max_tau', 0.5)} "
              f"margin={getattr(cfg, 'collision_loss_margin', 0.05)} edt={getattr(cfg, 'occ_edt_file', 'occ_edt64.npz')}")
    # [new 2026-09-20, D206] aim aux loss 배선 확인. 0 이면 한 줄도 안 찍히고 경로도 안 탄다.
    _aimw0 = float(getattr(cfg, 'aim_loss_w', 0.0) or 0.0)
    if _aimw0 > 0:
        assert str(getattr(cfg, 'prediction_type', 'epsilon')) == 'epsilon', \
            "aim_loss_w>0 은 prediction_type='epsilon' 전용이다 (x0 복원식이 그 규약)"
        assert str(getattr(cfg, 'aim_loss_gate', 'look_at')) in ('look_at', 'all'), \
            f"aim_loss_gate must be 'look_at' | 'all', got {cfg.aim_loss_gate!r}"
        assert bool(getattr(cfg, 'use_vae', False)), \
            "aim_loss_w>0 은 latent arm 전용 (use_vae=false 면 x0 가 이미 궤적이라 무의미)"
        print(f"(loss) aim aux: w={_aimw0} max_t={getattr(cfg, 'aim_loss_max_t', 250)} "
              f"gate={getattr(cfg, 'aim_loss_gate', 'look_at')} "
              f"— x0_hat 을 camera_vae 로 디코드해 카메라 forward↔subject 각을 좁힌다. "
              f"모델 구조는 안 바뀐다 (target_track 은 입력이 아니라 손실 타깃)")
    # arm B (text_encoder='PEAV') 는 text CA 입력이 umt5 4096 이 아니라 PE-AV 1024 다.
    if cfg.text_encoder == 'PEAV':
        _geo_kw['text_dim'] = 1024
        # [new 2026-09-03 / FIX] PE-AV text 는 std 95 · absmax 12928 (umt5 는 ~unit) 이라
        # text_proj 앞에 LayerNorm 이 필요하다. umt5 arm 은 text_in_ln=False 라 무영향.
        _geo_kw['text_in_ln'] = bool(getattr(cfg, 'peav_in_ln', True))
        print(f"(model) text_encoder=PEAV: text_proj 입력 = 1024 (umt5 미사용) "
              f"in_ln={_geo_kw['text_in_ln']}")
    # [new 2026-09-22 / D261] 시작 pose head. `start_pose_pred=false` (기본) 이면 아래 dict 가
    # 비어 있어 모델이 예전과 state_dict·동작 비트 동일이다.
    _sp_kw = {}
    if bool(getattr(cfg, 'start_pose_pred', False)):
        _sp_kw = dict(start_pose_dim=int(getattr(cfg, 'start_pose_dim', 9)),
                      start_pose_tf_p=float(getattr(cfg, 'start_pose_tf_p', 0.0) or 0.0),
                      start_pose_noise=float(getattr(cfg, 'start_pose_noise', 0.0) or 0.0))
        assert float(getattr(cfg, 'start_pose_w', 0.0) or 0.0) > 0, \
            "start_pose_pred=true 인데 start_pose_w=0 이면 head 가 학습되지 않는다"
        print(f"(model) start pose: dim={_sp_kw['start_pose_dim']} "
              f"w={getattr(cfg, 'start_pose_w')} tf_p={_sp_kw['start_pose_tf_p']} "
              f"noise={_sp_kw['start_pose_noise']} — 시퀀스 뒤 query 토큰 1개 (T -> T+1). "
              f"tf_p=0 이면 GT 를 안 넣는다(= 순수 예측 arm)")
    # [R236/F6] framing 보조 채널: 0 (기본) 이면 cam_in/out 이 예전과 같은 크기 = state_dict·동작 비트 동일.
    _FR = int(getattr(cfg, 'framing_aux_dim', 0) or 0)
    if _FR > 0:
        assert _FR == 3, "framing_aux_dim 은 3 ([u, v, 0.5 log z]) 만 지원"
        assert not getattr(cfg, 'is_ar', False) and not getattr(cfg, 'per_token_noise', False), "framing_aux 는 표준 diffusion 경로 전용"
        assert float(getattr(cfg, 'aim_loss_w', 0.0) or 0.0) == 0, "framing_aux 와 aim_loss 는 같이 못 쓴다 (x0_hat 채널 수)"
        assert bool(getattr(cfg, 'val_traj_shape_metrics', False)), "framing_aux 는 val_subject_track (val_traj_shape_metrics=true) 이 필요"
        print(f"(model) framing aux: cam_in/out = cam_dim {cfg.cam_dim} + {_FR} (u,v,0.5logz) · w={getattr(cfg, 'framing_aux_w', 1.0)} "
              f"· sample guidance w={getattr(cfg, 'framing_guidance_w', 0.0)} box={getattr(cfg, 'framing_guidance_box', 0.35)}")
    if str(getattr(cfg, 'backbone', 'dit') or 'dit') == 'mmdit':   # [R580] MMDiT 판 (camera·text·Molmo2·기하 4 stream joint attention)
        from models.camera_diffusion_model_mmdit_v2 import CameraDiffusionMMDiT
        model = CameraDiffusionMMDiT(cam_dim=cfg.cam_dim + _FR, **track_kw(cfg, _track_dim), **_geo_kw, **_vid_kw, **_sp_kw, **mmdit_kw(cfg))
        print(f"(model) backbone=mmdit: stream (camera · text · Molmo2 · depth+srccam{" · track" if model.track_xattn_dim else ""}) video_dense_pe={model.video_dense_pe}, params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
        if model.pc_cond or model.video_point_pe:                  # [R582] 모듈 확인 (R382 규칙)
            print(f"(model) scene_points4d: pc_cond={model.pc_cond} queries={model.pc_dq_n} dropout={model.pc_dropout} video_point_pe={model.video_point_pe} "
                  f"depth_vid={model.depth_vid_cond} params={sum(p.numel() for n, p in model.named_parameters() if n.startswith(('pc_', 'vp_')))}", flush=True)
    elif cfg.point_encoder != 'custom':
        model = CameraDiffusionModel(cam_dim=cfg.cam_dim + _FR, **track_kw(cfg, _track_dim),
                                     **_geo_kw, **_vid_kw, **_sp_kw, **dit_pc_kw(cfg))
        if getattr(model, 'pc_cond', False) or getattr(model, 'video_point_pe', False):   # [R684] 모듈 확인 (R382 규칙)
            print(f"(model) scene_points4d (DiT CA): pc_cond={model.pc_cond} queries={model.pc_dq_n} dropout={model.pc_dropout} video_point_pe={model.video_point_pe} "
                  f"params={sum(p.numel() for n, p in model.named_parameters() if n.startswith(('pc_', 'vp_')))}", flush=True)
    else:
        model = CameraDiffusionModel(cam_dim=cfg.cam_dim + _FR, **track_kw(cfg, _track_dim),
                                     pc_encoder=pc_encoder, **_geo_kw, **_vid_kw, **_sp_kw)
    # [R382 FIX] 조건을 켰는데 모듈이 없으면 조용히 조건 없는 모델이 학습된다 (MTp 사고) — 기동 즉시 멈춘다.
    if getattr(cfg, 'subject_pts_cond', False):
        assert getattr(model, 'subject_pts_dim', 0) > 0 and hasattr(model, 'pts_mlp'), "subject_pts_cond=true 인데 모델에 점 모듈이 없다"
        print(f"(model) subject_pts: dim={model.subject_pts_dim} mode={model.subject_pts_mode} "
              f"fourier={getattr(model, 'subject_pts_fourier', 0)} stats={getattr(model, 'subject_pts_stats', False)} "
              f"params={sum(p.numel() for n, p in model.named_parameters() if 'pts' in n or 'subj' in n)}")
    if getattr(cfg, 'depth_vid_cond', False):                    # [R482] 같은 규칙
        assert getattr(model, 'depth_vid_cond', False) and (hasattr(model, 'dv_enc') or getattr(model, 'dv_dense', None) is not None), "depth_vid_cond=true 인데 모델에 depth 영상 모듈이 없다"
        print(f"(model) depth_vid: dropout={model.dv_dropout} resampler={getattr(model, 'dv_rs', 0)} "
              f"dense={getattr(model, 'dv_dense', None) is not None}"
              + (f" (depth={model.dv_dense.use_depth} plucker={model.dv_dense.use_plucker} Q={model.dv_dense.Q})" if getattr(model, 'dv_dense', None) is not None else "") + " "
              f"params={sum(p.numel() for n, p in model.named_parameters() if n.startswith('dv_'))}", flush=True)
    if getattr(cfg, 'occ_grid_cond', False):                     # [R425] 같은 규칙 — 격자 모듈이 없으면 기동 즉시 멈춘다
        assert getattr(model, 'occ_grid_cond', False) and hasattr(model, 'occ_enc'), "occ_grid_cond=true 인데 모델에 점유 격자 모듈이 없다"
        print(f"(model) occ_grid: half={model.occ_half} dropout={model.occ_dropout} resampler={getattr(model, 'occ_rs', 0)} "
              f"params={sum(p.numel() for n, p in model.named_parameters() if n.startswith('occ_'))}")
    
    # [new 2026-09-25, R58/D286] video_onfly: connector 를 model submodule 로 붙인다 (resume/opt/ckpt
    # 가 그대로 따라온다). null 이면 None 이고 모델은 예전과 동일하다.
    global VIDEO_ONFLY
    from models.molmo2_video_connector import build_video_onfly
    VIDEO_ONFLY = build_video_onfly(cfg, model, device)
    if VIDEO_ONFLY is not None:
        assert accelerator.num_processes == 1, \
            "video_onfly connector 는 forward 밖에서 불려서 DDP 다중 프로세스를 지원하지 않는다"

    # [R315] readout 2단계: 다른 run 의 ckpt 에서 `readout.*` 만 가져와 (peav_readout_init_ckpt) 필요하면 고정 (peav_readout_freeze).
    #   1단계 = readout 을 보조 손실로 학습한 run (예 MSTsa), 2단계 = 그 readout 예측을 조건으로 diffusion 을 처음부터.
    #   둘 다 비우면 (기본) 이 블록이 안 돈다 — 예전과 동일.
    _ri = getattr(cfg, 'peav_readout_init_ckpt', None)
    if _ri:
        _sd = torch.load(_ri, map_location='cpu', weights_only=False)
        _sd = _sd.get('model', _sd) if isinstance(_sd, dict) and 'model' in _sd else _sd
        _sub = {k: v for k, v in _sd.items() if k.startswith('readout.')}
        assert _sub, f"peav_readout_init_ckpt 에 readout.* 가 없다: {_ri}"
        _mm, _uu = model.load_state_dict(_sub, strict=False)
        print(f"(readout init) {len(_sub)} tensors <- {_ri} (unexpected {len(_uu)})")
    if bool(getattr(cfg, 'peav_readout_freeze', False)):
        assert getattr(model, 'readout', None) is not None, "peav_readout_freeze 인데 readout 이 없다"
        for _p in model.readout.parameters():
            _p.requires_grad_(False)
        print(f"(readout freeze) {sum(p.numel() for p in model.readout.parameters()) / 1e6:.2f} M params 고정")

    # [R429] train_only_prefixes: 이 이름 접두사로 시작하는 파라미터만 학습 (나머지 requires_grad False). 예 ['occ_'] = 점유 격자 adapter 만
    #   (SceneAdapt 식: 학습된 base (load_ckpt_path warm-start) 를 고정하고 0 초기화 gate 의 조건 모듈만 붙인다). null (기본) = 전부 학습 = 예전.
    _top = getattr(cfg, 'train_only_prefixes', None)
    if _top:
        _top = [str(x) for x in _top]
        _n_on = 0
        for _n, _p in model.named_parameters():
            _on = any(_n.startswith(x) for x in _top)
            _p.requires_grad_(_on); _n_on += _p.numel() if _on else 0
        assert _n_on > 0, f"train_only_prefixes={_top} 에 걸리는 파라미터가 없다"
        print(f"(train_only) {_top}: {_n_on / 1e6:.2f} M params 학습 · 나머지 고정")

    # Load weights from the (peeked) resume checkpoint. Optimizer/step/epoch are
    # restored after accelerator.prepare() below (full resume only).
    if _resume is not None:
        _mm, _uu = model.load_state_dict(_resume['model'], strict=False)
        _kind = "full-resume" if _full_resume else "weights warm-start"
        print(f"(resume) {_kind} model from {cfg.load_ckpt_path} "
              f"(missing={len(_mm)}, unexpected={len(_uu)})")

    # [R430] DPO 기준 모델 = warm-start 직후 가중치의 고정 사본 (eval · requires_grad False).
    global DPO_REF
    if float(getattr(cfg, 'dpo_beta', 0.0) or 0.0) > 0:
        assert getattr(cfg, 'load_ckpt_path', None), "dpo 는 load_ckpt_path (기준 모델) 가 필요하다"
        assert getattr(cfg, 'dpo_pairs_file', None), "dpo_beta>0 인데 dpo_pairs_file 이 없다"
        import copy
        DPO_REF = copy.deepcopy(model).eval().requires_grad_(False).to(device)
        print(f"(loss) dpo: beta={cfg.dpo_beta} sft_w={getattr(cfg, 'dpo_sft_w', 1.0)} pairs={cfg.dpo_pairs_file}")
    model.train()
    # [new 2026-08-07] geo_encoder='custom' 은 frozen 이 아니다 (안쪽 DINOv2 만 frozen). 그
    # 파라미터를 optimizer 에 넣지 않으면 GeoTokenizer/ln/proj 가 랜덤 초기값에 영원히 머문다.
    # lagernvs/scenetok 은 trainable=False 라 여기서 아무 것도 달라지지 않는다.
    _geo_trainable = bool(geo_encoder is not None and getattr(geo_encoder, 'trainable', False))
    # [new 2026-08-07] geo attention map 을 view 별 patch 격자로 되접을 때 쓰는 (gh, gw).
    # custom / da3 backend 만 격자가 확정적이다 (입력 hw / patch). 다른 backend 는
    # None -> geo_attn_probe 가 스칼라 지표만 내고 figure 는 안 만든다.
    _geo_grid_hw = None
    _geo_name = str(getattr(cfg, 'geo_encoder', None))
    if _geo_name in ('custom', 'da3'):
        # da3 의 patch 는 DepthAnything3Net.PATCH_SIZE = 14 고정이다.
        _p = 14 if _geo_name == 'da3' else int(getattr(cfg, 'custom_geo_patch', 14))
        _ihw = getattr(cfg, 'da3_geo_input_hw' if _geo_name == 'da3'
                       else 'custom_geo_input_hw', None)
        if _ihw:
            _geo_grid_hw = (int(_ihw[0]) // _p, int(_ihw[1]) // _p)
    _geo_frozen_keys = set()
    if _geo_trainable:
        # .train() 을 부르지 않는다 — SceneEncoder.__init__ 이 frozen DINO 를 eval() 로 내려
        # 놨는데 부모에서 train() 을 부르면 재귀적으로 되돌아간다. GeoTokenizer 는 GroupNorm/
        # LayerNorm 뿐이라 train/eval 차이가 없어서 생성 직후 상태 그대로가 맞다.
        _geo_params = [p for p in geo_encoder.parameters() if p.requires_grad]
        # frozen 파라미터(=DINOv2 ViT-L, ~300 M)는 ckpt 에서 뺀다. 안 빼면 매 epoch 1.2 GB 를
        # 쓰는데, 그 값은 checkpoints/dinov2-large 에 이미 있고 절대 바뀌지 않는다.
        _geo_frozen_keys = {n for n, p in geo_encoder.named_parameters() if not p.requires_grad}
        _n = sum(p.numel() for p in _geo_params)
        print(f"(geo) trainable backend '{cfg.geo_encoder}': {len(_geo_params)} tensors / "
              f"{_n / 1e6:.2f} M params -> AdamW "
              f"(frozen {len(_geo_frozen_keys)} tensors excluded from ckpt)")
        opt = torch.optim.AdamW(list(model.parameters()) + _geo_params, lr=cfg.lr)
        _opt_param_names = ([n for n, _ in model.named_parameters()]
                            + [n for n, p in geo_encoder.named_parameters() if p.requires_grad])
        if _resume is not None and _resume.get('geo') is not None:
            _gm, _gu = geo_encoder.load_state_dict(_resume['geo'], strict=False)
            print(f"(resume) geo encoder from {cfg.load_ckpt_path} "
                  f"(missing={len(_gm)} [frozen DINO 포함], unexpected={len(_gu)})")
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)   # [R429] 고정 파라미터 제외 (전부 학습이면 예전과 같다)
        _opt_param_names = [n for n, _ in model.named_parameters()]

    if cfg.use_vae:
        if getattr(cfg, 'causal_vae', False):
            # AR: causal VAE (past-only conv) — reuse CamVLA causal_vae_v1 ckpt (49->13, 11-dim)
            from types import SimpleNamespace
            from models.cam_causal_vae import CameraVAE as CausalCameraVAE
            camera_vae = CausalCameraVAE(SimpleNamespace(
                in_dim=11, out_dim=11, hidden_size=64, latent_dim=cfg.cam_dim,
                scale_factor=cfg.vae_latent_scale)).to(device)
        else:
            camera_vae = CameraVAE(latent_dim=cfg.cam_dim, up_mode=str(getattr(cfg, 'vae_up_mode', 'nearest') or 'nearest'), pad_end=int(getattr(cfg, 'vae_pad_end', 0) or 0), pad_mode=str(getattr(cfg, 'vae_pad_mode', 'zeros') or 'zeros')).to(device)
        camera_vae.load_state_dict(torch.load(cfg.vae_ckpt_path, map_location=device))
        camera_vae.eval()
        if float(getattr(cfg, 'aim_loss_w', 0.0) or 0.0) > 0:
            # [new 2026-09-20, D206] aim_loss 는 encode 와 달리 **no_grad 밖에서** decode 한다
            # (x0_hat 으로 기울기가 되돌아가야 하므로). 그대로 두면 VAE 파라미터에도 .grad 가
            # 쌓이는데 opt 에 없어서 영원히 안 비워진다. 입력 쪽 기울기는 그대로 흐르고
            # 파라미터 grad 만 안 만드는 것이 여기서 원하는 동작이다.
            # 다른 arm 은 camera_vae 를 전부 no_grad 안에서만 쓰므로 이 줄이 없어도 무해하지만,
            # 켜진 arm 에서만 바꿔 diff 를 좁힌다.
            camera_vae.requires_grad_(False)

    # For evaluation (CLaTr) — optional
    clip_model = load_clip_model(cfg.clip_version, device=device) if _HAS_CLIP else None

    global_step = 0
    start_epoch = 0

    model, opt, train_dataloader, valid_dataloader = accelerator.prepare(
        model, opt, trainer.batch_generator, trainer.valid_batch_generator
    )

    best_val = float('inf')   # best val/loss_traj so far (for best.pth)
    if _full_resume:          # restore optimizer + counters for seamless continuation
        # [fix 2026-08-10] AdamW state_dict 는 param 을 **인덱스**로만 참조한다. 그래서 저장 이후
        # nn.Module 의 **등록 순서**가 바뀌면 (파라미터 개수가 같아도) 모멘트가 엉뚱한 param 에
        # 실린다. 실제로 sd_whuman_customgeo (fkfqww00) 재개가 이렇게 죽었다: 커밋 916bc7a 가
        # SceneEncoder.__init__ 에서 self.ln_d 를 self.geo 앞으로 옮기면서 geo 22개 중
        # GeoTokenizer 16개가 2칸 밀렸고, opt.step() 에서
        #   RuntimeError: The size of tensor a (14) must match the size of tensor b (1024)
        # 가 났다 (ray.weight 의 exp_avg 가 ln_d.weight 의 grad 와 짝지어짐).
        # -> 이제 이름 목록을 같이 저장하고, 재개 시 이름 기준으로 인덱스를 다시 맞춘다.
        _opt_sd = _resume['opt']
        _saved_names = _resume.get('opt_param_names')
        if _saved_names is None and _resume.get('model') is not None:
            # 구 ckpt 호환: 저장 당시 순서 = model state_dict 키 순서 + geo state_dict 키 순서.
            # (opt 은 list(model.parameters()) + geo trainable params 로 만들어지고, 두 sd 모두
            #  등록 순서를 그대로 따른다. 개수가 안 맞으면 buffer 가 섞인 것이니 포기한다.)
            _cand = list(_resume['model'].keys()) + list((_resume.get('geo') or {}).keys())
            if len(_cand) == len(_opt_param_names):
                _saved_names = _cand
        if _saved_names is not None and list(_saved_names) != list(_opt_param_names):
            if sorted(_saved_names) != sorted(_opt_param_names):
                raise RuntimeError(
                    "resume: optimizer param 이름 집합이 ckpt 와 다르다 — 모델 구조가 바뀐 "
                    f"체크포인트다. ckpt {len(_saved_names)}개 / 현재 {len(_opt_param_names)}개, "
                    f"ckpt 에만 있는 것 {sorted(set(_saved_names) - set(_opt_param_names))[:5]}, "
                    f"현재에만 있는 것 {sorted(set(_opt_param_names) - set(_saved_names))[:5]}")
            _new_of = {n: i for i, n in enumerate(_opt_param_names)}
            _remap = {i: _new_of[n] for i, n in enumerate(_saved_names)}
            _opt_sd = {
                'state': {_remap[int(i)]: s for i, s in _opt_sd['state'].items()},
                'param_groups': [dict(g, params=sorted(_remap[int(i)] for i in g['params']))
                                 for g in _opt_sd['param_groups']],
            }
            _moved = sum(1 for i, j in _remap.items() if i != j)
            print(f"(resume) optimizer param 순서가 ckpt 와 달라 이름 기준으로 재매핑했다 "
                  f"({_moved}/{len(_remap)} 개 이동).")
        opt.load_state_dict(_opt_sd)
        # 재매핑이 맞았는지 shape 로 확인 (틀리면 opt.step() 에서야 터진다).
        _flat = [p for g in getattr(opt, 'optimizer', opt).param_groups for p in g['params']]
        for _i, _p in enumerate(_flat):
            _s = getattr(opt, 'optimizer', opt).state.get(_p, {})
            if 'exp_avg' in _s and tuple(_s['exp_avg'].shape) != tuple(_p.shape):
                raise RuntimeError(f"resume: optimizer state shape 불일치 (param {_i} "
                                   f"{_opt_param_names[_i]}: param {tuple(_p.shape)} vs "
                                   f"exp_avg {tuple(_s['exp_avg'].shape)})")
        _real_opt = getattr(opt, 'optimizer', opt)
        for _st in _real_opt.state.values():              # move AdamW moments to device
            for _k, _v in _st.items():
                if torch.is_tensor(_v):
                    _st[_k] = _v.to(device)
        global_step = int(_resume.get('global_step', 0))
        start_epoch = int(_resume.get('epoch', -1)) + 1
        best_val = float(_resume.get('best_val', float('inf')))
        print(f"(resume) continuing at epoch {start_epoch}, global_step {global_step}, "
              f"best_val {best_val:.6f}")

    def run_validation(epoch, global_step):
        """Per-epoch validation: sample trajectories, log val losses (+ optional
        CLaTr metrics) to wandb, and keep only last.pth + best.pth (by val/loss_traj)."""
        nonlocal best_val
        model.eval()
        with torch.no_grad():
            pbar = tqdm(valid_dataloader)
            total_loss_latent = torch.tensor(0.0, device=accelerator.device)
            total_loss_traj = torch.tensor(0.0, device=accelerator.device)
            total_samples = torch.tensor(0, device=accelerator.device)
            # [new 2026-09-22 / D261] 시작 pose val. sample() 의 **마지막** denoise step 이
            # 남긴 start_pred 를 읽는다 — 그 forward 는 GT 를 안 받으므로(teacher forcing 은
            # self.training 게이트) 추론과 같은 조건이다. head 가 없으면 n=0 으로 안 찍힌다.
            sp_sum = torch.zeros(3, device=accelerator.device)
            _tsm = bool(getattr(cfg, 'val_traj_shape_metrics', False))   # [R167] overfit 전용 궤적 모양 지표
            tsm_sum = {k: torch.tensor(0.0, device=accelerator.device) for k in ("jerk", "jerk_gt", "off", "off_gt", "off_err", "n_off", "jerk_t", "jerk_t_gt", "n_t")}
            sp_cnt = torch.tensor(0, device=accelerator.device)
            ro_sum = torch.zeros(2, device=accelerator.device); ro_cnt = torch.tensor(0, device=accelerator.device)   # [R340] readout 3D val
            data_name_list = []
            _pt = getattr(cfg, 'per_token_noise', False)   # Diffusion-Forcing val monitoring
            tau_bin_sum = torch.zeros(10, device=accelerator.device)
            tau_bin_cnt = torch.zeros(10, device=accelerator.device)
            pat_sum = torch.zeros(4, device=accelerator.device)
            pat_cnt = torch.zeros(4, device=accelerator.device)
            for step, data in enumerate(pbar):
                if step >= cfg.val_max_batches:   # cap validation cost
                    break
                data_name = data['data_name']
                text_prompt = data['text_prompt']
                traj = data['cam_param'].to(device)
                E0 = data['first_extrinsic'].to(device)
                scale = data['avg_scale'].to(device)
                width = data['width'].to(device)
                height = data['height'].to(device)
                intrinsics = data['intrinsics'].to(device)

                B = traj.shape[0]

                if cfg.load_points:
                    if 'pc' in data:
                        point = data['pc']
                        if cfg.point_encoder != 'custom':
                            pc_embeds, pc_masks, point_obj = pc_encoder(point)
                        else:
                            pc_embeds, pc_masks, point_obj = model.pc_encoder(point)
                    elif 'pc_embeds' in data:
                        pc_embeds = data['pc_embeds'].to(device)
                        pc_masks = data['pc_masks'].to(device)

                else:
                    pc_embeds, pc_masks = None, None
                # Geo latent conditioning (image-based, frozen) — mirrors the train loop.
                if 'geo_raw' in data:
                    with accelerator.autocast():
                        pc_embeds, pc_masks = geo_emb_from_raw_cache(geo_encoder, data, device)
                elif 'geo_emb' in data:
                    pc_embeds, pc_masks = geo_emb_from_cache(data, device)
                elif geo_encoder is not None and 'images' in data:
                    # train loop 과 같은 autocast 를 걸어 val 쪽 geo 토큰 수치가 어긋나지 않게 한다
                    # (frozen backend 는 원래도 여기서 fp32 였으므로 그대로 둔다).
                    if _geo_trainable:
                        with accelerator.autocast():
                            pc_embeds, pc_masks = geo_encode(geo_encoder, data, device)
                    else:
                        pc_embeds, pc_masks = geo_encode(geo_encoder, data, device)
                if pc_embeds is not None:
                    pc_embeds = attach_geo_cam(pc_embeds, data, device)
                if cfg.text_encoder == 'T5':
                    text_embeds, text_masks = text_encoder(text_prompt, device)
                elif cfg.text_encoder == 'CLIP':
                    text_embeds, text_masks = encode_text_clip(text_encoder, tokenizer, text_prompt, device=device)
                elif cfg.text_encoder == 'PEAV':
                    # [new 2026-09-03] arm B: umt5 대신 PE-AV text tower (1024-d) 를 text CA 로.
                    # 인코더를 여기서 돌리지 않고 데이터셋 캐시를 그대로 쓴다 (frozen + 캡션이
                    # 세그먼트 상수라 매 스텝 forward 할 이유가 없다). model 의 text_dim 도
                    # 1024 여야 한다 — 아래 모델 생성부가 cfg.text_encoder 를 보고 맞춘다.
                    text_embeds, text_masks = data['peav_text'].to(device), data['peav_text_mask'].to(device)
                text_embeds = text_embeds.float()
                text_masks = text_masks.bool()
                # [new 2026-09-03] video CA kwargs. 캐시가 없으면 빈 dict = 기존 호출.
                _vkw = build_video_cond(data, device)
                if cfg.use_vae:
                    # [R158] vae_encode_sample: posterior 에서 샘플한 z (= mu + σ·ε, CamVLA train.py 와 같은 방식). 기본 false = mu (기존)
                    _enc = camera_vae.encode_sample if getattr(cfg, 'vae_encode_sample', False) else camera_vae.encode
                    traj_latents = _enc(traj) / cfg.vae_latent_scale
                else:
                    traj_latents = traj

                # [new 2026-08-07] geo cross-attention tracking. cfg.log_geo_attn 이 꺼져 있으면
                # (기본값) 아예 안 돈다 -> 기존 run 의 동작·속도 그대로. 첫 배치 하나에서만 재고
                # forward 2회 추가라 비용은 무시할 수준이다.
                if (step == 0 and getattr(cfg, 'log_geo_attn', False) and pc_embeds is not None
                        and not _pt and not getattr(cfg, 'is_ar', False)):
                    _every = int(getattr(cfg, 'log_geo_attn_every', 5))
                    _fig_ok = (epoch % _every == 0)
                    try:
                        _gs, _gfig = geo_attn_probe(
                            accelerator.unwrap_model(model), noise_scheduler, traj_latents,
                            text_embeds, text_masks, pc_embeds, pc_masks,
                            images=data.get('images'),
                            timestep=int(getattr(cfg, 'log_geo_attn_timestep', 500)),
                            n_views=int(data['images'].shape[1]) if 'images' in data else None,
                            grid_hw=_geo_grid_hw, make_figure=_fig_ok)
                        accelerator.log({f"val/geo/{k}": v for k, v in _gs.items()}, step=global_step)
                        if _gfig is not None:
                            accelerator.log({"val/geo/attn_map": wandb.Image(_gfig)}, step=global_step)
                            import matplotlib.pyplot as _plt
                            _plt.close(_gfig)
                    except Exception as _e:      # 계측 실패가 학습을 죽이면 안 된다
                        print(f"[geo attn] probe 실패 (무시하고 계속): {type(_e).__name__}: {_e}")

                if _pt:   # per-token flow: masked val loss + tau-bin/pattern monitoring
                    vloss, tau, labels, per_tok = per_token_flow_loss(
                        model, traj_latents, text_embeds, text_masks, pc_embeds, pc_masks, return_stats=True)
                    total_loss_traj += vloss * B
                    total_samples += B
                    bins = (tau * 10).long().clamp(0, 9)
                    for bi in range(10):
                        m = bins == bi
                        if m.any():
                            tau_bin_sum[bi] += per_tok[m].sum(); tau_bin_cnt[bi] += m.sum()
                    for p in range(4):
                        m = labels == p
                        if m.any():
                            pat_sum[p] += per_tok[m].mean(); pat_cnt[p] += 1
                    continue

                if getattr(cfg, 'is_ar', False):
                    out = ar_sample(accelerator.unwrap_model(model), noise_scheduler, traj_len,
                                    text_embeds, text_masks, pc_embeds, pc_masks, cfg.ar_chunk_size, cfg.cam_dim)
                else:
                    # [new 2026-08-09] cfg.val_sample_seed 가 있으면 배치마다 (seed + step) 으로
                    # 시드한 전용 generator 로 x_T 를 뽑는다. epoch 간/arm 간 **같은 노이즈**를
                    # 쓰는 짝지은 비교가 되어, 가중치 변화만 val 곡선에 남는다. 실측 노이즈 폭은
                    # 160-segment val 에서 sd 0.0046 (plateau 평균의 7%) 이라 arm 격차를 삼킨다.
                    # 배치 index 를 더하는 이유: 전역 RNG 를 안 쓰므로 앞 배치의 소비량이나
                    # 다른 arm 의 RNG 사용 패턴에 흔들리지 않는다. batch_size 를 바꾸면 segment
                    # 와 노이즈의 짝이 달라지므로 비교하려는 run 끼리는 batch_size 를 맞춰야 한다.
                    # None (기본값 아님, 명시적 null) 이면 기존처럼 전역 RNG 를 쓴다.
                    _vs = getattr(cfg, 'val_sample_seed', None)
                    _g = torch.Generator().manual_seed(int(_vs) + step) if _vs is not None else None
                    # val 은 dropout 없이 실제 조건 그대로 (target_track_dim=0 이면 None = 기존).
                    # [new 2026-08-28] cfg.target_track_val_drop=true 면 val 을 **track 없이**
                    # (cond=None -> 모델이 전 채널 0 = null 을 채운다, forward:171) 돌린다.
                    # 학습 때 target_track_dropout 이 남겨 둔 그 조건이라 미학습 입력이 아니다.
                    _cond = (None if getattr(cfg, 'target_track_val_drop', False)
                             else build_track_cond(data, traj_len, device))
                    out = sample(model, noise_scheduler, traj_len, text_embeds, text_masks,
                                 pc_embeds, pc_masks, generator=_g, cond=_cond, video_kw=_vkw)

                _rov = readout_aux_val(accelerator.unwrap_model(model), data, device)   # [R340]
                if _rov is not None:
                    ro_sum += torch.stack([x.detach() for x in _rov]) * B
                    ro_cnt += B
                _spv = start_pose_loss(accelerator.unwrap_model(model), data, device)
                if _spv is not None:
                    sp_sum += torch.stack([v.detach() for v in _spv]) * B
                    sp_cnt += B

                val_loss_latent = F.mse_loss(out, traj_latents, reduction='mean')
                total_loss_latent += val_loss_latent * B

                if cfg.use_vae:
                    traj_pred = camera_vae.decode(out * cfg.vae_latent_scale)
                else:
                    traj_pred = out
                val_loss_traj = F.mse_loss(traj_pred, traj, reduction='mean')
                total_loss_traj += val_loss_traj * B
                total_samples += B

                if _tsm:
                    _m = traj_shape_metrics(traj_pred, traj, data, width, height, intrinsics, device)
                    tsm_sum["jerk"] += _m["jerk"].sum(); tsm_sum["jerk_gt"] += _m["jerk_gt"].sum()
                    tsm_sum["jerk_t"] += (_m["jerk_t"] * _m["valid_t"]).sum(); tsm_sum["jerk_t_gt"] += (_m["jerk_t_gt"] * _m["valid_t"]).sum()
                    tsm_sum["n_t"] += _m["valid_t"].sum()
                    if "valid" in _m:
                        _v = _m["valid"]
                        for _k in ("off", "off_gt", "off_err"):
                            tsm_sum[_k] += (_m[_k] * _v).sum()
                        tsm_sum["n_off"] += _v.sum()
                ref_intrinsics = make_intrinsics(traj[:, :, -2:], width, height, intrinsics).cpu().tolist()
                pred_intrinsics = make_intrinsics(traj_pred[:, :, -2:], width, height, intrinsics).cpu().tolist()
                width = width.cpu().tolist()
                height = height.tolist()

                # anchor_pred_frame0: target 첫 카메라를 given 으로 (rel[0]=I 강제). 기본 False =
                # 기존 동작. GT 쪽은 이미 rel[0]=I 라 no-op 이지만 대칭을 위해 같이 넘긴다.
                _a0 = bool(getattr(cfg, 'anchor_pred_frame0', False))
                traj = out_to_trajectory(traj, scale, E0, device, anchor_frame0=_a0)
                traj_pred = out_to_trajectory(traj_pred, scale, E0, device, anchor_frame0=_a0)
                matrix_traj_ref = inverse_camera_matrix(traj)
                matrix_traj_pred = inverse_camera_matrix(traj_pred)
                matrix_traj_ref[:, :, :3, 1:3] *= -1
                matrix_traj_pred[:, :, :3, 1:3] *= -1
                matrix_traj_ref = matrix_traj_ref.cpu().tolist()
                matrix_traj_pred = matrix_traj_pred.cpu().tolist()

                if _HAS_CLIP and clip_model is not None:
                    seq_embeds, tok_embeds = encode_text(text_prompt, clip_model, max_token_length=None, device=device)
                    save_feats_custom(seq_embeds, data_name, Path(os.path.join(result_dir, 'seq')))
                    save_feats_custom(tok_embeds, data_name, Path(os.path.join(result_dir, 'token')))
                for i in range(len(data_name)):
                    text_path = os.path.join(eval_data_dir, f"{data_name[i]}_caption.json")
                    ref_path = os.path.join(eval_data_dir, f"{data_name[i]}_transforms_ref.json")
                    pred_path = os.path.join(eval_data_dir, f"{data_name[i]}_transforms_pred.json")
                    text_json = {
                        "Concise Interaction": text_prompt[i]
                    }
                    ref_json = {
                        "w": width[i][0],
                        "h": height[i][0],
                        "fl_x": ref_intrinsics[i][0][0][0],
                        "fl_y": ref_intrinsics[i][0][1][1],
                        "cx": ref_intrinsics[i][0][0][2],
                        "cy": ref_intrinsics[i][0][1][2],
                        "frames": [{
                            "transform_matrix": matrix_traj_ref[i][frame_idx],
                            "monst3r_im_id": frame_idx + 1}
                            for frame_idx in range(len(matrix_traj_ref[i]))]
                    }
                    pred_json = {
                        "w": width[i][0],
                        "h": height[i][0],
                        "fl_x": pred_intrinsics[i][0][0][0],
                        "fl_y": pred_intrinsics[i][0][1][1],
                        "cx": pred_intrinsics[i][0][0][2],
                        "cy": pred_intrinsics[i][0][1][2],
                        "frames": [{
                            "transform_matrix": matrix_traj_pred[i][frame_idx],
                            "monst3r_im_id": frame_idx + 1}
                            for frame_idx in range(len(matrix_traj_pred[i]))]
                    }
                    with open(text_path, 'w') as f:
                        json.dump(text_json, f, indent=4)
                    with open(ref_path, 'w') as f:
                        json.dump(ref_json, f, indent=4)
                    with open(pred_path, 'w') as f:
                        json.dump(pred_json, f, indent=4)
                data_name_list += data_name
            all_data_name_list = sorted(set(gather_object(data_name_list)))
            if accelerator.is_main_process:
                valid_txt_path = os.path.join(result_dir, 'test_valid.txt')
                with open(valid_txt_path, "w", encoding="utf-8") as f:
                    for name in all_data_name_list:
                        f.write(name + "\n")

                # CLaTr metric eval (subprocess) needs clip + hydra + the eval
                # subpackages; skipped when clip_extraction is unavailable or per-token
                # (per-token val saves no transforms; uses flow val loss + tau/pattern bins).
                if _HAS_CLIP and not _pt:
                    _clatr_argv = [sys.executable, '-m', 'src.extraction', f'checkpoint_path={cfg.clatr_ckpt_path}', f'data_dir={result_dir}']
                    # ckpt 가 49프레임 코퍼스로 학습됐으면 padding 길이(num_cams)도 같이 바꿔야
                    # 한다. 기본 null 이면 argv 가 그대로라 기존 동작(0120, num_cams 120) 유지.
                    if getattr(cfg, 'clatr_standardization', None):
                        _clatr_argv.append(f'dataset/standardization={cfg.clatr_standardization}')
                    out, err, ret = run_command_in_dir(_clatr_argv, 'evaluate/CLaTr')
                    print(out)
                    print(err)
                    out, err, ret = run_command_in_dir([sys.executable, '-m', 'src.eval_only', '--pred_path', f"{os.path.join(result_dir, 'preds.npy')}"], \
                                                    'evaluate/eval')
                    print(out)
                    print(err)
                    # robust: if the CLaTr subprocess failed, don't crash training
                    metric_json_path = os.path.join(result_dir, 'metrics.json')
                    if os.path.exists(metric_json_path):
                        with open(metric_json_path, 'r') as f:
                            metrics = json.load(f)
                        accelerator.log(metrics, step=global_step,)
                    else:
                        print("(CLaTr) metrics.json not produced; skipping CLaTr log this eval")

            total_loss_latent = accelerator.reduce(total_loss_latent, reduction='sum')
            total_loss_traj = accelerator.reduce(total_loss_traj, reduction='sum')
            total_samples = accelerator.reduce(total_samples, reduction='sum')
            print("valid samples:", total_samples)
            val_loss_latent_mean = (total_loss_latent / total_samples).item()
            val_loss_traj_mean = (total_loss_traj / total_samples).item()
            accelerator.log(
                {"val/loss_latent": val_loss_latent_mean,
                "val/loss_traj": val_loss_traj_mean},
                step=global_step,
            )
            if _tsm:   # [R167] val/jerk (+_gt, _ratio) · val/subject_screen_offset (+_gt, _err)
                _r = {k: accelerator.reduce(v, reduction='sum') for k, v in tsm_sum.items()}
                _n = max(total_samples.item(), 1)
                _log = {"val/jerk": _r["jerk"].item() / _n, "val/jerk_gt": _r["jerk_gt"].item() / _n,
                        "val/jerk_ratio": _r["jerk"].item() / max(_r["jerk_gt"].item(), 1e-12)}
                if _r["n_t"].item() > 0:   # [R233] 위치 기준 jerk (traj_time_metrics jerk_t 와 같은 정의)
                    _log.update({"val/jerk_t": _r["jerk_t"].item() / _r["n_t"].item(), "val/jerk_t_gt": _r["jerk_t_gt"].item() / _r["n_t"].item(),
                                 "val/jerk_t_ratio": _r["jerk_t"].item() / max(_r["jerk_t_gt"].item(), 1e-12)})
                if _r["n_off"].item() > 0:
                    _no = _r["n_off"].item()
                    _log.update({"val/subject_screen_offset": _r["off"].item() / _no,
                                 "val/subject_screen_offset_gt": _r["off_gt"].item() / _no,
                                 "val/subject_screen_offset_err": _r["off_err"].item() / _no})
                accelerator.log(_log, step=global_step)
                print("(val shape) " + " ".join(f"{k}={v:.5g}" for k, v in _log.items()))
            # [R340] readout subject 3D val (readout xyz head 가 없는 arm 은 cnt=0 이라 안 찍힌다)
            _roc = accelerator.reduce(ro_cnt, reduction='sum')
            if _roc.item() > 0:
                _ros = accelerator.reduce(ro_sum, reduction='sum') / _roc
                accelerator.log({"val/readout_aux_obb": _ros[0].item(), "val/readout_aux_dist": _ros[1].item()}, step=global_step)
                print(f"(val) readout 3D: mse {_ros[0].item():.5f} dist {_ros[1].item():.4f}u")
            # [new 2026-09-22 / D261] 시작 pose val. head 가 꺼진 arm 은 cnt=0 이라 안 찍힌다.
            _spc = accelerator.reduce(sp_cnt, reduction='sum')
            if _spc.item() > 0:
                _sps = accelerator.reduce(sp_sum, reduction='sum') / _spc
                accelerator.log({"val/start_mse": _sps[0].item(),
                                 "val/start_trans_u": _sps[1].item(),
                                 "val/start_rot_deg": _sps[2].item()}, step=global_step)
                print(f"(val) start pose: mse {_sps[0].item():.5f} "
                      f"trans {_sps[1].item():.4f}u rot {_sps[2].item():.2f}deg")
            if _pt:   # tau-bin + pattern val loss (Diffusion-Forcing monitoring)
                tbs = accelerator.reduce(tau_bin_sum, 'sum'); tbc = accelerator.reduce(tau_bin_cnt, 'sum')
                ps = accelerator.reduce(pat_sum, 'sum'); pc = accelerator.reduce(pat_cnt, 'sum')
                if accelerator.is_main_process:
                    logd = {f"val/tau_bin_{bi}": (tbs[bi] / tbc[bi]).item() for bi in range(10) if tbc[bi] > 0}
                    for p, nm in enumerate(['iid', 'ramp', 'bootup', 'full']):
                        if pc[p] > 0:
                            logd[f"val/pat_{nm}"] = (ps[p] / pc[p]).item()
                    accelerator.log(logd, step=global_step)

        # Keep only 2 checkpoints: last.pth (always) + best.pth (lowest val/loss_traj).
        if accelerator.is_main_process:
            unwrapped_model = accelerator.unwrap_model(model)
            torch.save(unwrapped_model.state_dict(), os.path.join(ckpt_dir, "last.pth"))
            # [new 2026-08-07] geo_encoder='custom' 의 학습된 가중치. last.pth/best.pth 는
            # "CameraDiffusionModel state_dict 하나"라는 계약을 그대로 두고 (eval_testset 등
            # 기존 소비자가 그대로 동작해야 한다) 옆에 별도 파일로 남긴다. frozen backend 에서는
            # 아무 파일도 생기지 않아 기존 run 디렉토리 구조와 동일하다.
            if _geo_trainable:
                _geo_sd = {k: v for k, v in geo_encoder.state_dict().items()
                           if k not in _geo_frozen_keys}
                torch.save(_geo_sd, os.path.join(ckpt_dir, "last_geo.pth"))
            if val_loss_traj_mean < best_val:
                best_val = val_loss_traj_mean
                torch.save(unwrapped_model.state_dict(), os.path.join(ckpt_dir, "best.pth"))
                if _geo_trainable:
                    torch.save(_geo_sd, os.path.join(ckpt_dir, "best_geo.pth"))
                print(f"(ckpt) new best val/loss_traj={best_val:.6f} @ epoch {epoch} -> best.pth")
            # [new 2026-08-08] cfg.ckpt_at_epochs 에 든 epoch 은 별도로 박아 둔다. best/last 는
            # 계속 덮어써지므로 "학습 중간 지점의 모델"을 나중에 볼 방법이 없다. 기본값이 빈
            # 리스트라 켜지 않으면 기존 run 디렉토리 구조와 동일하다.
            # [new 2026-08-09] cfg.ckpt_every_epochs 는 그 주기마다 자동으로 같은 일을 한다.
            # 파일명 규약(epoch<idx>.pth, idx = 0-based 루프 변수)은 ckpt_at_epochs 와 동일하게
            # 두어서 두 경로가 같은 epoch 에 대해 같은 파일을 가리킨다. epoch 0 은 건너뛴다.
            _marks = list(getattr(cfg, 'ckpt_at_epochs', None) or [])
            _every = getattr(cfg, 'ckpt_every_epochs', None)
            if _every and epoch > 0 and epoch % int(_every) == 0:
                _marks.append(epoch)
            for _e in dict.fromkeys(int(x) for x in _marks):      # 중복 제거, 순서 유지
                if epoch == _e:
                    torch.save(unwrapped_model.state_dict(),
                               os.path.join(ckpt_dir, f"epoch{_e}.pth"))
                    if _geo_trainable:
                        torch.save(_geo_sd, os.path.join(ckpt_dir, f"epoch{_e}_geo.pth"))
                    print(f"(ckpt) epoch {epoch} 고정 저장 -> epoch{_e}.pth")
            # full checkpoint for seamless resume (model+opt+step+epoch+best_val+ids)
            torch.save({
                'model': unwrapped_model.state_dict(),
                'geo': _geo_sd if _geo_trainable else None,
                'opt': opt.state_dict(),
                # opt.state_dict() 는 param 을 인덱스로만 참조한다 -> 등록 순서가 바뀐 코드에서
                # 재개해도 맞출 수 있게 이름 순서를 같이 남긴다 (위 resume 블록 참고).
                'opt_param_names': _opt_param_names,
                'global_step': global_step,
                'epoch': epoch,
                'best_val': best_val,
                'exp_name': exp_name,
                'wandb_id': _wandb_id,
            }, os.path.join(ckpt_dir, "resume.pth"))
        model.train()

    # [new 2026-09-05] 사용자 지시 "이후 돌리는 학습들도 다 100epoch만 돌도록해줘".
    # `conf/config.yaml` 의 기본값만 100 으로 낮추면 부족하다 — experiment yaml 73개가
    # `epochs` 를 덮고 있고(그 중 19개가 200) 그걸 다시 돌리면 조용히 200 을 간다. 그래서
    # **cfg.epochs 위에 상한을 하나 더** 둔다. `epoch_cap: null` 이면 상한 없음 = 예전 동작 그대로.
    _cap = getattr(cfg, 'epoch_cap', None)
    _epochs = cfg.epochs if _cap is None else min(cfg.epochs, int(_cap))
    if _epochs != cfg.epochs and accelerator.is_main_process:
        print(f"[epoch_cap] cfg.epochs={cfg.epochs} -> {_epochs} (epoch_cap={_cap})")
    # [new 2026-09-18] step_timing: 0 이면 예전 동작 그대로(측정 코드가 아예 안 돈다).
    # N>0 이면 N 스텝마다 단계별 평균 ms 를 찍는다. GPU 가 비동기라 각 구간 끝에서
    # cuda.synchronize() 를 걸어야 숫자가 맞는데, 그 sync 자체가 파이프라인을 직렬화하므로
    # 켠 run 은 평소보다 느리다 -> 상시로 켜지 말 것 (진단 전용).
    _st = int(getattr(cfg, 'step_timing', 0) or 0)
    _acc = {k: 0.0 for k in ('data', 'h2d', 'text_vae', 'geo', 'fwd', 'bwd_opt', 'log')}

    def _tick():
        if not _st:
            return 0.0
        torch.cuda.synchronize()
        return time.time()

    # [new 2026-09-29, R108] LR schedule. `lr_schedule: constant`(기본) 이면 아래가 아무것도 안 해서 예전과 같다.
    # `cosine` = 선형 warmup(lr_warmup_steps) 뒤 cosine 으로 cfg.lr -> cfg.lr*lr_min_ratio. 상태 없이
    # global_step 만으로 계산하므로 resume.pth 에 scheduler 를 따로 저장할 필요가 없다 (재개해도 같은 곡선).
    # 총 step = (epoch_cap 적용 후 epochs) x epoch 당 step — epochs 를 늘려 이어 돌리면 곡선이 다시 늘어난다.
    _lr_sched = str(getattr(cfg, 'lr_schedule', 'constant') or 'constant')
    _lr_total = max(1, _epochs * len(train_dataloader))
    _lr_warm = int(getattr(cfg, 'lr_warmup_steps', 0) or 0)
    _lr_min = float(getattr(cfg, 'lr_min_ratio', 0.0) or 0.0)
    _real_opt_lr = getattr(opt, 'optimizer', opt)

    def _lr_at(step):
        if _lr_warm > 0 and step < _lr_warm:
            return cfg.lr * (step + 1) / _lr_warm
        prog = min(1.0, (step - _lr_warm) / max(1, _lr_total - _lr_warm))
        return cfg.lr * (_lr_min + (1.0 - _lr_min) * 0.5 * (1.0 + math.cos(math.pi * prog)))
    if _lr_sched not in ('constant', 'cosine'):
        raise ValueError(f"lr_schedule={_lr_sched} (constant|cosine)")
    if _lr_sched == 'cosine' and accelerator.is_main_process:
        print(f"[lr] cosine: peak {cfg.lr} warmup {_lr_warm} total {_lr_total} min_ratio {_lr_min} "
              f"(start step {global_step} -> lr {_lr_at(global_step):.3e})")

    for epoch in range(start_epoch, _epochs):
        # [R312] scheduled sampling (Bengio et al. 2015): readout 예측을 조건으로 쓰는 비율을 0 → peav_readout_cond_p 로
        # `peav_readout_cond_p_ramp` epoch 동안 선형으로 올린다. 0 (기본) = 처음부터 고정 (예전 동작).
        _ramp = int(getattr(cfg, 'peav_readout_cond_p_ramp', 0) or 0)
        if _ramp > 0:
            _rm = accelerator.unwrap_model(model)
            _rm.peav_readout_cond_p = float(cfg.peav_readout_cond_p) * min(1.0, (epoch + 1) / _ramp)
        pbar = tqdm(train_dataloader)
        model.train()
        total_loss = torch.tensor(0.0, device=accelerator.device)
        total_samples = torch.tensor(0, device=accelerator.device)
        t0 = time.time()
        for step, data in enumerate(pbar):
            t1 = time.time()
            data_name = data['data_name']
            text_prompt = data['text_prompt']
            traj = data['cam_param'].to(accelerator.device)
            B = traj.shape[0]

            t2 = time.time()
            _tA = _tick()                                # h2d 끝
            with torch.no_grad():
                if cfg.load_points:
                    if 'pc' in data:
                        point = data['pc']
                        if cfg.point_encoder != 'custom':
                            pc_embeds, pc_masks, point_obj = pc_encoder(point)
                    elif 'pc_embeds' in data:
                        pc_embeds = data['pc_embeds'].to(device)
                        pc_masks = data['pc_masks'].to(device)
                    t3 = time.time()
                    # target_dir = '/home/ckd248/data/SCVideo/camera_generation/dataset/pc_embeds_datadop'
                    # for name, embed, points_mask in zip(data_name, pc_embeds, pc_masks):
                    #     file_path = os.path.join(target_dir, name)
                    #     valid_mask = points_mask > 0
                    #     # print(data_name[0])
                    #     # print(embed[valid_mask].shape)
                    #     # print(sim[valid_mask].shape)
                    #     # print(p2v_map.shape)
                    #     # print(inv.shape)
                    #     # print(points_single.shape)
                    #     # print(scatter_mean(points[0], inv, dim=0).shape)
                    #     # torch.save(torch.cat([points_single.cpu(), torch.ones(points_single.shape[0], 3)], dim=1), 'example_scene.pt')
                    #     # input()
                    #     # print(p2v_map[inv].shape)
                    #     # print(points_mask.shape)
                    #     # print(points_mask.sum())
                    #     # print(points_single.shape)
                    #     # print(p2v_map[inv].max())
                    #     # print(embed[valid_mask].shape)
                    #     # input()
                    #     # p2v_map = p2v_map[inv]
                    #     # voxel_coord = scatter_mean(points_single, p2v_map, dim=0) # (V, 3)
                    #     # print(voxel_coord.shape)
                    #     embed_combined = embed[valid_mask] # (V, D)
                    #     # embed_combined = torch.cat([voxel_coord, embed_combined], dim=-1)
                    #     embed_data = {
                    #         "embed": embed_combined.cpu(),
                    #         # "sim": sim[valid_mask].cpu(),
                    #         # "p2v_map": p2v_map.cpu(),
                    #         "mask": points_mask.cpu()
                    #     }
                    #     torch.save(embed_data, file_path)
                    # continue
                else:
                    pc_embeds, pc_masks = None, None
                if cfg.text_encoder == 'T5':
                    text_embeds, text_masks = text_encoder(text_prompt, device)
                elif cfg.text_encoder == 'CLIP':
                    text_embeds, text_masks = encode_text_clip(text_encoder, tokenizer, text_prompt, device=device)
                elif cfg.text_encoder == 'PEAV':
                    # [new 2026-09-03] arm B: umt5 대신 PE-AV text tower (1024-d) 를 text CA 로.
                    # 인코더를 여기서 돌리지 않고 데이터셋 캐시를 그대로 쓴다 (frozen + 캡션이
                    # 세그먼트 상수라 매 스텝 forward 할 이유가 없다). model 의 text_dim 도
                    # 1024 여야 한다 — 아래 모델 생성부가 cfg.text_encoder 를 보고 맞춘다.
                    text_embeds, text_masks = data['peav_text'].to(device), data['peav_text_mask'].to(device)
                text_embeds = text_embeds.float()
                text_masks = text_masks.bool()
                # [new 2026-09-03] video CA kwargs. 캐시가 없으면 빈 dict = 기존 호출.
                _vkw = build_video_cond(data, device)
                if cfg.use_vae:
                    # [R158] vae_encode_sample: posterior 에서 샘플한 z (= mu + σ·ε, CamVLA train.py 와 같은 방식). 기본 false = mu (기존)
                    _enc = camera_vae.encode_sample if getattr(cfg, 'vae_encode_sample', False) else camera_vae.encode
                    traj_latents = _enc(traj) / cfg.vae_latent_scale
                else:
                    traj_latents = traj
                t4 = time.time()
                _frm = None
                if _FR > 0:   # [R236/F6] [cam latent, framing] 를 같이 denoise
                    _fr, _frm = framing_target(traj, data, traj_latents.shape[1], device)
                    traj_latents = torch.cat([traj_latents, _fr.to(traj_latents.dtype)], -1)
            _tB = _tick()                                # text(umt5)+video cond+vae 끝

            if 'pc' in data and cfg.point_encoder == 'custom':
                pc_embeds, pc_masks, point_obj = model.pc_encoder(point)

            # Geo latent conditioning (image-based, frozen, on-the-fly). Replaces the
            # point-cloud path: feeds the latent model's geo_emb/geo_mask (5th/6th args).
            # 'geo_emb' present = the dataset served a precomputed cache hit (cfg.
            # geo_latent_cache_dir); otherwise fall back to the original LagerNVS forward.
            # [new 2026-08-07] geo_encoder='custom' 은 GeoTokenizer/proj 가 학습 대상이라
            # no_grad 로 감싸면 gradient 가 끊긴다. lagernvs 는 frozen 이므로 기존대로 no_grad.
            if 'geo_raw' in data:
                # pre-ln 캐시: frozen 구간만 건너뛰고 ln/proj 는 gradient 를 받아야 하므로
                # no_grad 로 감싸지 않는다 (얼린 쪽이 이미 backbone 안에서 no_grad 다).
                with accelerator.autocast():
                    pc_embeds, pc_masks = geo_emb_from_raw_cache(geo_encoder, data, device)
            elif 'geo_emb' in data:
                pc_embeds, pc_masks = geo_emb_from_cache(data, device)
            elif geo_encoder is not None and 'images' in data:
                if _geo_trainable:
                    # accelerator.prepare 를 태우지 않았으므로(우리는 forward 가 아니라
                    # forward_batch 로 부른다) autocast 를 여기서 직접 건다. 안 걸면 DINOv2
                    # ViT-L forward 만 fp32 로 돌아 mixed_precision='bf16' 설정이 무의미해진다.
                    with accelerator.autocast():
                        pc_embeds, pc_masks = geo_encode(geo_encoder, data, device)
                else:
                    with torch.no_grad():
                        pc_embeds, pc_masks = geo_encode(geo_encoder, data, device)
            if pc_embeds is not None:
                pc_embeds = attach_geo_cam(pc_embeds, data, device)
            _tC = _tick()                                # geo (raw cache -> ln/proj) 끝

            noise = torch.randn_like(traj_latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (traj_latents.shape[0],),
                device=device,
            ).long()
            _aux = None                                  # readout 보조 손실 (없으면 None)
            _aim = None                                  # [D206] aim 보조 손실 (없으면 None)
            _sp = None                                   # [D261] 시작 pose 손실 (없으면 None)
            _col = None                                  # [R429] collision 보조 손실 (없으면 None)
            _dpo = None                                  # [R430] DPO (없으면 None)
            if getattr(cfg, 'is_ar', False):
                # chunk-wise AR: teacher-forced causal self-attn over past clean latents
                _raw = accelerator.unwrap_model(model)
                loss = ar_train_loss(_raw, noise_scheduler, traj_latents, text_embeds, text_masks,
                                     pc_embeds, pc_masks, cfg.ar_chunk_size)
            elif getattr(cfg, 'per_token_noise', False):
                # Diffusion Forcing: per-token tau rectified flow on the causal-VAE latent
                loss = per_token_flow_loss(model, traj_latents, text_embeds, text_masks,
                                           pc_embeds, pc_masks)
            else:
                _fm = str(getattr(cfg, 'objective', 'eps')) == 'fm'
                if _fm:
                    # [R109] flow matching (선형 경로). tau ~ logit-normal(0,1) (SD3 권장, `fm_t_sampling: uniform` 이면 U(0,1)).
                    # 모델 시간 입력은 eps 경로와 같은 0~1000 눈금 (tau*1000) 이라 모델 코드는 그대로다.
                    if str(getattr(cfg, 'fm_t_sampling', 'logit_normal')) == 'uniform':
                        _tau = torch.rand(traj_latents.shape[0], device=device)
                    else:
                        _tau = torch.sigmoid(torch.randn(traj_latents.shape[0], device=device))
                    noisy_x = (1.0 - _tau.view(-1, 1, 1)) * traj_latents + _tau.view(-1, 1, 1) * noise
                    timesteps = _tau * 1000.0
                    if float(getattr(cfg, 'aim_loss_w', 0.0) or 0.0) > 0:
                        raise ValueError("objective=fm 는 aim_loss 를 아직 지원 안 한다 (x0_hat 가 eps 식)")
                else:
                    noisy_x = noise_scheduler.add_noise(traj_latents, noise, timesteps)
                # target_track_dim=0 이면 _cond=None -> 기존 호출과 동일.
                _cond = build_track_cond(data, traj_latents.shape[1], device,
                                         dropout_p=float(getattr(cfg, 'target_track_dropout', 0.1)))
                # [new 2026-09-22 / D261] teacher forcing 입력. 모델 쪽이 dropout 을 걸고,
                # start_pose_tf_p=0 인 arm 은 `start_in` 자체가 없어 이 인자를 무시한다.
                _spin = (data.get('start_pose').to(device)
                         if (_sp_kw and data.get('start_pose') is not None) else None)
                noise_pred = model(noisy_x, timesteps.float(), text_embeds, text_masks,
                                   pc_embeds, pc_masks, cond=_cond, start_pose=_spin, **_vkw)
                if _fm:
                    _target = noise - traj_latents
                elif str(getattr(cfg, 'prediction_type', 'epsilon')) == 'v_prediction':
                    _target = noise_scheduler.get_velocity(traj_latents, noise, timesteps)   # [R114]
                else:
                    _target = noise
                if _FR > 0:   # [R236/F6] 카메라 채널 손실 + framing 채널 마스크 손실 (subject 없는 칸 제외)
                    _C = cfg.cam_dim
                    loss = F.mse_loss(noise_pred[..., :_C], _target[..., :_C])
                    _fe = ((noise_pred[..., _C:] - _target[..., _C:]) ** 2).mean(-1)
                    # [R236 fix] framing 원소당 가중치를 카메라와 같게: 마스크 안 framing 제곱오차 합 / 카메라 원소 수 (B·T·C).
                    #   예전 (마스크 평균, 3 채널) 은 원소당 ~C/3 = 21 배라 clip 된 gradient 를 framing 이 독차지해 카메라가 안 배웠다
                    #   (smoke: w=0 이면 cam 1.33→0.37, w=1 이면 1.1 에서 멈춤).
                    _fl = (_fe * _frm).sum() * _fe.new_tensor(float(noise_pred.shape[-1] - _C)) / float(_fe.shape[0] * _fe.shape[1] * _C)
                    _fr_log = (loss.item(), _fl.item(), float(_frm.mean()), float(traj_latents[..., _C:].abs().max()))
                    loss = loss + float(getattr(cfg, 'framing_aux_w', 1.0)) * _fl
                else:
                    loss = F.mse_loss(noise_pred, _target)
                # [new 2026-09-22 / D261] 시작 pose 회귀. start_pose_pred=false 면 None 이라
                # loss 가 예전과 비트 동일하다.
                _sp = start_pose_loss(accelerator.unwrap_model(model), data, device)
                if _sp is not None:
                    loss = loss + float(getattr(cfg, 'start_pose_w', 0.0) or 0.0) * _sp[0]
                # [new 2026-09-15] readout 보조 손실. readout/aux 가 꺼져 있거나 코퍼스에
                # target_track 이 없으면 None 이라 loss 가 예전과 비트 동일하다.
                _aux = readout_aux_loss(accelerator.unwrap_model(model), data, device)
                if _aux is not None:
                    loss = loss + float(getattr(cfg, 'peav_readout_aux_w', 0.0)) * _aux
                # [R312] readout 강화 손실 둘 (기본 0 = 호출 안 함, 예전과 비트 동일).
                _hw = float(getattr(cfg, 'peav_readout_heat_w', 0.0) or 0.0)
                if _hw > 0:
                    _hl = readout_heat_loss(accelerator.unwrap_model(model), data, device)
                    if _hl is not None:
                        loss = loss + _hw * _hl
                _sw = float(getattr(cfg, 'peav_readout_smooth_w', 0.0) or 0.0)
                if _sw > 0:
                    _sl = readout_smooth_loss(accelerator.unwrap_model(model))
                    if _sl is not None:
                        loss = loss + _sw * _sl
                # [R429] ESDF hinge 보조 손실 (collision_loss_w=0 기본 = 호출 안 함, 예전과 비트 동일).
                _cw = float(getattr(cfg, 'collision_loss_w', 0.0) or 0.0)
                if _cw > 0:
                    assert _fm, "collision_loss 는 objective=fm 전용 (x0 = x_t − τ·v)"
                    _col = collision_loss(cfg, camera_vae if cfg.use_vae else None, noisy_x, noise_pred[..., :traj_latents.shape[-1]], _tau, data, device)
                    if _col is not None and not getattr(cfg, 'dpo_hinge_keep', False):
                        loss = loss + _cw * _col[0]
                # [R430] Diffusion-DPO (Wallace et al. CVPR 2024) 를 flow matching 에: 같은 조건·같은 (τ, ε) 로 선호 w / 비선호 l 궤적의 속도 오차를
                #   현재 모델 θ 와 고정 기준 모델 ref 에서 재고 −log σ(−β[(e_θw − e_rw) − (e_θl − e_rl)]). GT 손실은 dpo_sft_w 배로 남긴다 (분포 유지).
                _dpo = None
                if float(getattr(cfg, 'dpo_beta', 0.0) or 0.0) > 0 and 'dpo_cam_w' in data:
                    assert _fm, "dpo 는 objective=fm 전용"
                    _lat = [(camera_vae.encode(data[_k].to(device)) / cfg.vae_latent_scale) if cfg.use_vae else data[_k].to(device)
                            for _k in ('dpo_cam_w', 'dpo_cam_l')]
                    _ep = torch.randn_like(_lat[0]); _tv = _tau.view(-1, 1, 1)
                    _errs = []
                    for _m, _grad in ((model, True), (DPO_REF, False)):
                        for _x in _lat:
                            _xt = (1.0 - _tv) * _x + _tv * _ep
                            with torch.set_grad_enabled(_grad):
                                _vp = _m(_xt, timesteps.float(), text_embeds, text_masks, pc_embeds, pc_masks, cond=_cond, start_pose=_spin, **_vkw)
                            _errs.append(((_vp[..., :_x.shape[-1]] - (_ep - _x)) ** 2).mean(dim=(1, 2)))
                    _d = (_errs[0] - _errs[2].detach()) - (_errs[1] - _errs[3].detach())
                    _dl = -F.logsigmoid(-float(cfg.dpo_beta) * _d).mean()
                    _dpo = (_dl.detach(), (_d < 0).float().mean().detach(), (_errs[0] - _errs[1]).mean().detach())
                    loss = float(getattr(cfg, 'dpo_sft_w', 1.0)) * loss + _dl
                # [A3] dpo_hinge_keep=true: hinge 를 dpo_sft_w 배에서 빼서 그대로 더한다 (sft 0 인 hard DPO 에서도 hinge 유지). false = 예전 (sft_w 배).
                if _cw > 0 and getattr(cfg, 'dpo_hinge_keep', False) and _col is not None:
                    loss = loss + _cw * _col[0]
                # [new 2026-09-20, D206] aim 보조 손실. aim_loss_w=0 (기본) 이면 호출조차
                # 안 하므로 VAE decode 비용도 0 이고 loss 가 예전과 비트 동일하다.
                _aim_w = float(getattr(cfg, 'aim_loss_w', 0.0) or 0.0)
                if _aim_w > 0:
                    _aim = aim_loss(cfg, camera_vae if cfg.use_vae else None,
                                    noise_scheduler, noisy_x, noise_pred,
                                    timesteps, data, device)
                    if _aim is not None:
                        loss = loss + _aim_w * _aim[0]

            t5 = time.time()
            _tD = _tick()                                # denoiser forward 끝
            accelerator.backward(loss)
            if _lr_sched == 'cosine':
                for _g in _real_opt_lr.param_groups:
                    _g['lr'] = _lr_at(global_step)
            opt.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1
            t6 = time.time()
            _tE = _tick()                                # backward+step 끝
            # [R108] lr 은 schedule 과 무관하게 항상 기록 (사용자 "다른 모델 학습들도 train/lr 기록되게").
            _log = {"train/loss": loss.item(), "train/lr": _real_opt_lr.param_groups[0]['lr']}
            if _dpo is not None:                                          # [R430] dpo 손실 · 선호 쪽 오차가 더 작아진 비율 · e_θw − e_θl
                _log.update({"train/dpo_loss": float(_dpo[0]), "train/dpo_acc": float(_dpo[1]), "train/dpo_margin": float(_dpo[2])})
            if _col is not None:                                          # [R429]
                _log.update({"train/col_loss": float(_col[0]), "train/col_frac": float(_col[1]), "train/col_n": float(_col[2])})
            if _FR > 0:   # [R236] 카메라·framing 손실을 따로 (L1 이 학습 안 되던 원인 추적)
                _log.update({"train/cam_loss": _fr_log[0], "train/framing_loss": _fr_log[1], "train/framing_mask": _fr_log[2],
                             "train/framing_absmax": _fr_log[3]})
                if global_step % 100 == 0:
                    print(f"[framing] step {global_step} cam {_fr_log[0]:.4f} framing {_fr_log[1]:.4f} mask {_fr_log[2]:.3f} absmax {_fr_log[3]:.3f}", flush=True)
            if _aux is not None:
                _log["train/readout_aux_obb"] = _aux.item()   # 가중치 곱하기 전 원 손실
            if _aim is not None:
                # aim_loss = 1-cos (가중치 곱하기 전), aim_deg = 같은 마스크의 평균 각도,
                # aim_n = 그 스텝에서 손실에 실제로 들어간 (표본×프레임) 수. n 이 0 근처면
                # 게이트(look_at / t<max_t / valid)가 배치를 통째로 걸러낸 것이다.
                _log["train/aim_loss"] = _aim[0].item()
                _log["train/aim_deg"] = _aim[1].item()
                _log["train/aim_n"] = _aim[2].item()
            if _sp is not None:
                # start_mse 는 가중치 곱하기 전 원 손실. trans/rot 은 읽기용 분해다 —
                # mse 가 내려가는데 rot 이 안 내려가면 이동만 맞히고 있다는 뜻.
                _log["train/start_mse"] = _sp[0].item()
                _log["train/start_trans_u"] = _sp[1].item()
                _log["train/start_rot_deg"] = _sp[2].item()
            accelerator.log(_log, step=global_step)
            _desc = f"Epoch {epoch} | Loss {loss.item():.4f}"
            if _sp is not None:
                _desc += (f" | start {_log['train/start_trans_u']:.3f}u "
                          f"{_log['train/start_rot_deg']:.1f}deg")
            if _aim is not None:
                # wandb 없이 돌리는 smoke / screen 로그에서도 게이트가 보여야 한다
                # (aim_n=0 이 계속되면 look_at·t·valid 중 하나가 배치를 통째로 걸러낸 것).
                _desc += f" | aim {_log['train/aim_deg']:.1f}deg n{int(_log['train/aim_n'])}"
            pbar.set_description(_desc)

            total_loss += loss.detach() * B
            total_samples += B
            # print(
            #     f"data {t1-t0:.3f} | "
            #     f"ray_sim {t2-t1:.3f} | "
            #     f"point {t3-t2:.3f} | "
            #     f"text {t4-t3:.3f} | "
            #     f"model {t5-t4:.3f} | "
            #     f"loss {t6-t5:.3f} | "
            #     f"total {t6-t0:.3f} | "
            # )
            t0 = time.time()
            if _st:
                _acc['data'] += t1 - _t_prev if step else 0.0
                _acc['h2d'] += _tA - t1
                _acc['text_vae'] += _tB - _tA
                _acc['geo'] += _tC - _tB
                _acc['fwd'] += _tD - _tC
                _acc['bwd_opt'] += _tE - _tD
                _acc['log'] += t0 - _tE
                _t_prev = t0
                if (step + 1) % _st == 0:
                    _tot = sum(_acc.values()) or 1e-9
                    _n = float(_st)
                    print("[step_timing] " + " | ".join(
                        f"{k} {v / _n * 1e3:6.1f}ms {v / _tot:5.1%}" for k, v in _acc.items())
                        + f" || total {_tot / _n * 1e3:6.1f}ms", flush=True)
                    _acc = {k: 0.0 for k in _acc}
            else:
                _t_prev = t0

        total_loss = accelerator.reduce(total_loss, reduction='sum')
        total_samples = accelerator.reduce(total_samples, reduction='sum')
        accelerator.log(
            {"train/epoch_loss": total_loss / total_samples},
            step=global_step
        )
        accelerator.log(
            {"train/epoch": epoch + 1},
            step=global_step
        )

        # Validation once per epoch (wandb curve). run_validation restores train mode
        # and keeps only last.pth + best.pth (by val/loss_traj).
        # [R853 11-07] val_every_epochs N (기본 1 = 예전 그대로): N epoch 마다 + 마지막 epoch 에만 검증·저장.
        # 작은 데이터 (TRUMANS 만, epoch 당 1.26k step) 를 main 과 같은 step 수까지 늘릴 때 검증 비용을 줄인다.
        _vev = int(getattr(cfg, 'val_every_epochs', 1) or 1)
        if _vev <= 1 or (epoch + 1) % _vev == 0 or epoch + 1 == _epochs:
            run_validation(epoch, global_step)

if __name__ == "__main__":
    train()