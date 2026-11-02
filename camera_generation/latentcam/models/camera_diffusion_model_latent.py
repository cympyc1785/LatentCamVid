import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def timestep_embedding(t, dim):
    """Sinusoidal embedding. t may be (B,) or (B, T) (per-token) -> (..., dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half) / half
    ).to(t)
    args = t[..., None].float() * freqs                     # (..., half)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    return emb

def positional_encoding(seq_len, dim, device='cpu'):
    pos = torch.arange(seq_len, device=device).float()[:, None]  # (N, 1)
    i = torch.arange(dim, device=device).float()[None, :]  # (1, D)
    angle_rates = 1 / (10000 ** (2 * (i//2) / dim))
    angle_rads = pos * angle_rates
    pe = torch.zeros(seq_len, dim, device=device)
    pe[:, 0::2] = torch.sin(angle_rads[:, 0::2])
    pe[:, 1::2] = torch.cos(angle_rads[:, 1::2])
    return pe  # (N, D)


def positional_encoding_at(pos, dim):
    """[R577] 실수 위치 pos (N,) 의 sinusoid — positional_encoding 과 같은 식 (정수 위치면 값이 같다)."""
    i = torch.arange(dim, device=pos.device).float()[None, :]
    ang = pos.float()[:, None] / (10000 ** (2 * (i // 2) / dim))
    pe = torch.zeros(pos.shape[0], dim, device=pos.device)
    pe[:, 0::2] = torch.sin(ang[:, 0::2]); pe[:, 1::2] = torch.cos(ang[:, 1::2])
    return pe

class FusedMLP(nn.Sequential):
    def __init__(
        self,
        dim_model: int,
        dropout: float,
        activation: nn.Module,
        hidden_layer_multiplier: int = 4,
        bias: bool = True,
    ):
        super().__init__(
            nn.Linear(dim_model, dim_model * hidden_layer_multiplier, bias=bias),
            activation(),
            nn.Dropout(dropout),
            nn.Linear(dim_model * hidden_layer_multiplier, dim_model, bias=bias),
        )

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.lin1 = nn.Linear(dim, dim * 4)
        self.lin2 = nn.Linear(dim * 4, dim)

    def forward(self, t):
        t = timestep_embedding(t, self.dim)
        x = self.lin1(t)
        x = F.silu(x)
        x = self.lin2(x)
        return x
    
class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.attn_weight = None

    def forward(self, x, context, attn_mask=None, key_padding_mask=None):
        a, attn_weight = self.attn(x, context, context, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        self.attn_weight = attn_weight
        return self.norm(x + a)
    
class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.attn_weight = None

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        a, attn_weight = self.attn(x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        if self.training is False:
            self.attn_weight = attn_weight
        return self.norm(x + a)


class PeavReadout(nn.Module):
    """[new 2026-09-15] PE-AV/molmo2 캐시 토큰을 **학습되는 shallow transformer** 로 한 번 요약한다.

    D194 까지는 캐시 hidden state(molmo2 l21 기준 video 3136 + text 128 토큰)가 LayerNorm +
    Linear 하나만 거쳐 곧장 video CA 의 key/value 로 들어갔다. 즉 frozen encoder 의 좌표계를
    DiT 가 층마다 직접 읽는 구조라, "이 씬에서 어느 물체가 subject 이고 그게 어디로 가는가"를
    중간에서 정리해 주는 자리가 없었다.

    여기서는 `num_queries` 개의 learnable query 가 [self-attn(질의끼리) → cross-attn(캐시 토큰)
    → MLP] 를 `num_layers` 번 돌아 그 요약을 만들고, **그 출력이 video CA 의 key/value 를
    대신한다**. query 수를 프레임 수(기본 49)로 두는 이유가 둘이다:
      ① 토큰이 3264 → 49 로 줄어 video CA 비용이 그만큼 내려간다.
      ② query i 가 프레임 i 에 대응하므로 `aux_head` 가 **프레임별 subject OBB center** 를
         그대로 뱉을 수 있다.

    입력은 `_build_video_tok` 이 만든 **[video_text | video] 합본**이다 — caption 토큰을 같이
    먹여야 query 가 "어느 물체" 인지를 알 수 있고, 그게 OBB 보조 손실이 성립하는 전제다.

    `aux_head` 는 **DiT 출력에 전혀 기여하지 않는다**. `forward` 가 (요약, aux예측) 을 따로
    돌려주고 요약만 CA 로 흘러가므로, 추론에서 aux 를 안 읽으면 그게 곧 "MLP 를 뗀" 상태다
    (가중치는 ckpt 에 남지만 계산 그래프에서 분리되어 있다).

    `num_layers=0` 이면 이 모듈이 아예 생성되지 않는다 (기존 arm 과 state_dict·동작 비트 동일).
    """

    def __init__(self, dim, num_heads, num_queries, num_layers, dropout, aux_dim=0, aux_mode="regress"):
        super().__init__()
        # [R291] aux_mode "softargmax" (OmniCam 식): query f 가 **프레임 f 의 video 토큰 64 개** 에 attention 해
        #   그 토큰들의 3D 점 (dataset video_points) 가중평균 + 작은 보정 (0 초기화) 으로 subject 위치를 낸다.
        #   semantic (어느 토큰이 subject 인가) 은 Molmo2 가, 거리는 소스 depth 가 맡는다. "regress" = 예전 aux_head.
        self.aux_mode = str(aux_mode)
        if self.aux_mode == "softargmax":
            self.sa_q = nn.Linear(dim, dim)
            self.sa_k = nn.Linear(dim, dim)
            self.sa_res = nn.Linear(dim, 3)
            nn.init.zeros_(self.sa_res.weight); nn.init.zeros_(self.sa_res.bias)
        self.query = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                SelfAttention(dim, num_heads),
                CrossAttention(dim, num_heads),
                FusedMLP(dim, dropout, nn.GELU, hidden_layer_multiplier=4),
            ])
            for _ in range(num_layers)
        ])
        self.out_ln = nn.LayerNorm(dim)
        self.aux_head = (nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(),
                                       nn.Linear(dim, int(aux_dim)))
                         if int(aux_dim) > 0 else None)

    def forward(self, tok, key_padding_mask=None, points=None, points_valid=None, extra=None, extra_kpm=None):
        """(B,L,D) 캐시 토큰 → ((B,Q,D) 요약, (B,Q,aux_dim) aux 예측 | None).

        [R292] `extra` (B,Lg,D) 를 주면 cross-attn 의 key/value 에 **이어 붙인다** (DA3 geo 토큰 — readout 이 Molmo2 와
        DA3 를 같이 본다). soft-argmax 는 여전히 `tok` 의 video 부분만 점 가중평균의 대상으로 쓴다."""
        q = self.query.unsqueeze(0).expand(tok.shape[0], -1, -1)
        kv, kv_mask = tok, key_padding_mask
        if extra is not None:
            kv = torch.cat([tok, extra], dim=1)
            if key_padding_mask is not None or extra_kpm is not None:
                a = key_padding_mask if key_padding_mask is not None else tok.new_zeros(tok.shape[:2], dtype=torch.bool)
                b = extra_kpm if extra_kpm is not None else extra.new_zeros(extra.shape[:2], dtype=torch.bool)
                kv_mask = torch.cat([a, b], dim=1)
        for self_attn, cross_attn, mlp in self.layers:
            q = self_attn(q)
            q = cross_attn(q, kv, key_padding_mask=kv_mask)
            q = mlp(q) + q
        q = self.out_ln(q)
        if self.aux_mode == "softargmax" and points is not None:
            B, Fn, P, _ = points.shape                       # (B,49,64,3)
            vt = tok[:, -Fn * P:].reshape(B, Fn, P, -1)      # 합본 [text | video] 의 video 부분 (프레임 우선, 행 우선)
            qf = self.sa_q(q[:, :Fn])                        # query f ↔ 프레임 f (Q = 49 = 프레임 수)
            logit = torch.einsum("bfd,bfpd->bfp", qf, self.sa_k(vt)) / (qf.shape[-1] ** 0.5)
            if points_valid is not None:
                logit = logit.masked_fill(~points_valid, -1e4)
            w = torch.softmax(logit.float(), dim=-1)
            pred = torch.einsum("bfp,bfpc->bfc", w, points.float()) + self.sa_res(q[:, :Fn]).float()
            self.sa_weight = w.detach()
            self.sa_weight_grad = w if self.training else None     # [R312] 토큰 heatmap 지도 손실용 (grad 유지)
            return q, pred.to(q.dtype)
        return q, (self.aux_head(q) if self.aux_head is not None else None)


class CameraDiffusionModel(nn.Module):
    def __init__(
        self,
        cam_dim=11,
        time_emb_dim=512,
        hidden_dim=512,
        num_layers=8,
        num_heads=8,
        geo_latent_dim=768,
        text_dim=4096,
        dropout=0.1,
        geo_encoder=None,
        geo_cam_raw_dim=0,
        geo_cam_embed_dim=128,
        cond_dim=0,
        video_latent_dim=0,
        video_text_dim=0,
        peav_in_ln=True,
        text_in_ln=False,
        video_gate=True,
        peav_readout_layers=0,
        peav_readout_queries=49,
        peav_readout_aux_dim=0,
        peav_readout_mode="replace",
        peav_readout_cond_p=0.0,
        peav_readout_aux_mode="regress",
        peav_readout_geo=False,
        peav_readout_cond_noise=0.0,
        peav_readout_cond_grad=False,
        scene_points_cond=False,
        subject_pts_dim=0,
        subject_pts_feat=False,
        subject_pts_mode='pool',
        subject_pts_fourier=0,
        subject_pts_stats=False,
        occ_grid_cond=False,
        occ_grid_half=2.0,
        occ_grid_dropout=0.0,
        occ_grid_resampler=0,
        occ_grid_resampler_layers=2,
        depth_vid_cond=False,
        track_xattn_dim=0,
        depth_vid_dropout=0.0,
        depth_vid_resampler=64,
        depth_vid_resampler_layers=2,
        depth_vid_srccam_dim=0,
        depth_vid_dense=False,
        depth_vid_dense_depth=True,
        depth_vid_dense_plucker=True,
        depth_vid_dense_q=16,
        video_text_fuse="token",
        start_pose_dim=0,
        start_pose_tf_p=0.0,
        start_pose_noise=0.0,
        geo_in_mlp=False,
        geo_pe=False,
        pc_cond=False,
        pc_dyn_queries=8,
        pc_dropout=0.1,
        video_point_pe=False,
    ):
        super().__init__()

        self.num_layers = num_layers
        self.num_heads = num_heads

        # [new 2026-08-27] cond_dim > 0 (cfg.target_track_dim): x_t 채널에 per-token 조건
        # (subject OBB track 등)을 concat 한다. concat 조건은 cross-attn 과 달리 uncond
        # forward 에서 "빼기"가 불가능하므로 null = 전 채널 0 (forward 의 cond=None 분기).
        # 0 = 기존 구조 그대로 (기존 ckpt 와 state_dict 호환).
        self.cond_dim = int(cond_dim)
        # [R361] subject 3D 점 집합 (B,F,N,4 [xyz, valid]) → 점별 MLP → 프레임마다 valid 점만 max·mean pool (순서 무관, N 가변)
        #   → subject_pts_dim 특징을 cam latent 에 concat (track 조건과 같은 자리). 0 = 모듈 미생성 (예전과 동일).
        self.subject_pts_dim = int(subject_pts_dim)
        if self.subject_pts_dim > 0:
            # [R382] subject_pts_fourier K: xyz 를 [xyz, sin(2^k π xyz), cos(2^k π xyz)]_{k<K} 로 (작은 이동을 MLP 가 가르게 — spectral bias). 0 = 기존.
            self.subject_pts_fourier = int(subject_pts_fourier)
            self.pts_mlp = nn.Sequential(nn.Linear(3 + 6 * self.subject_pts_fourier, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
            # [R369] subject_pts_feat: 점 2D 위치에서 Molmo2 video 토큰 (프레임당 8x8, 9x9 의 2x2 평균) 을 bilinear 샘플 → LN → 128, xyz 특징에 더함
            self.subject_pts_feat = bool(subject_pts_feat)
            if self.subject_pts_feat:
                self.pts_feat_proj = nn.Sequential(nn.LayerNorm(int(video_latent_dim)), nn.Linear(int(video_latent_dim), 128))
            self.pts_out = nn.Linear(256, self.subject_pts_dim)
        # [R379] subject_pts_mode: 'pool' (기존) = 프레임마다 max+mean pooling → cam 토큰에 concat.
        #   'xattn' = 점마다 토큰 (latent 프레임 T 로 시간 간추림 × N 점, + 프레임 PE) 을 두고 DiT 층마다 cross-attention 으로 읽는다.
        #   유효하지 않은 점은 key padding, 항상 유효한 null 토큰 1 개 (읽을 게 없을 때 물러설 곳), 출력은 0 초기화 gate (video 스트림과 같은 방식).
        self.subject_pts_mode = str(subject_pts_mode)
        self.subj_layers = None
        # [R382] 'traj' = 점마다 토큰 1 개, 특징 = 그 점의 전 프레임 궤적 (49 프레임 × [xyz·valid], CoTracker 점 대응을 그대로 씀) → MLP → xattn.
        if self.subject_pts_dim > 0 and self.subject_pts_mode == 'traj':
            self.pts_traj_mlp = nn.Sequential(nn.Linear(49 * 4, 512), nn.SiLU(), nn.Linear(512, 128))
        if self.subject_pts_dim > 0 and self.subject_pts_mode in ('xattn', 'traj'):
            self.pts_tok = nn.Linear(128, hidden_dim)
            self.pts_null = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            self.subj_gate = nn.Parameter(torch.zeros(num_layers))
            self.subj_layers = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(hidden_dim), CrossAttention(hidden_dim, num_heads),
                               FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4)])
                for _ in range(num_layers)])
        # [R425] occ_grid_cond: 3D 점유 격자 (B,3,N,N,N) [occupied·free·unknown 비율] — target frame-s 카메라 좌표 / norm_scale 의 [-half,half]³
        #   (dataset `_occ_grid`, fit/bank/occ_grid_cache.py). 3D conv 로 N/4 ³ 토큰 (32³ → 8³ = 512) + 칸 중심 xyz Fourier PE → DiT 층마다
        #   cross-attention (subject 점 CA 와 같은 0 초기화 gate). occ_grid_dropout: 학습 때 표본 단위로 격자를 '전부 unknown' 으로 (조건 없음 = null).
        #   False = 모듈 미생성 (예전과 같은 state_dict).
        self.occ_grid_cond = bool(occ_grid_cond)
        if self.occ_grid_cond:
            self.occ_half, self.occ_dropout, self.occ_nf = float(occ_grid_half), float(occ_grid_dropout), 6
            self.occ_enc = nn.Sequential(nn.Conv3d(3, 32, 3, 2, 1), nn.SiLU(), nn.Conv3d(32, 64, 3, 2, 1), nn.SiLU(),
                                         nn.Conv3d(64, 128, 3, 1, 1), nn.SiLU())
            self.occ_tok = nn.Linear(128, hidden_dim)
            self.occ_pe = nn.Sequential(nn.Linear(3 + 3 * 2 * self.occ_nf, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            # [R425] occ_grid_resampler K>0: Perceiver 식 resampler — 학습 query K 개가 격자 토큰 (8³=512) 을 cross-attention 으로 읽어
            #   고정 길이 K 토큰으로 줄인 뒤 DiT 층 CA 가 그 K 개만 본다 (사용자 10-16 "depth 를 다 condition token 으로 넣는건 비효율적").
            #   0 = 격자 토큰 512 개를 그대로 (위 기본).
            self.occ_rs = int(occ_grid_resampler)
            if self.occ_rs > 0:
                self.occ_rs_q = nn.Parameter(torch.randn(1, self.occ_rs, hidden_dim) * 0.02)
                self.occ_rs_layers = nn.ModuleList([
                    nn.ModuleList([nn.LayerNorm(hidden_dim), nn.LayerNorm(hidden_dim), CrossAttention(hidden_dim, num_heads),
                                   nn.LayerNorm(hidden_dim), FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4)])
                    for _ in range(int(occ_grid_resampler_layers))])
                self.occ_rs_out = nn.LayerNorm(hidden_dim)
            self.occ_gate = nn.Parameter(torch.zeros(num_layers))
            self.occ_layers = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(hidden_dim), CrossAttention(hidden_dim, num_heads),
                               FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4)])
                for _ in range(num_layers)])
        # [R482] depth_vid_cond: 소스 영상 depth 를 voxel 화 없이 그대로 (동적 물체 포함) — (B,2,T,h,w) [log1p(depth/norm_scale) · valid]
        #   → 시공간 3D conv (t·y·x 모두 stride 2 × 3) → 토큰 + (t,y,x) Fourier PE → Perceiver resampler K → DiT 층마다 CA (0 초기화 gate).
        #   occ_grid_cond 와 같은 주입 방식, 입력만 다르다 (사용자 10-21 "voxelize 없이 dynamic 도 포함해서 depth 그 자체에서 time 축 고려해서 conv").
        self.depth_vid_cond = bool(depth_vid_cond)
        self.dv_dense = None
        if self.depth_vid_cond and depth_vid_dense:
            # [R588] dense: Molmo2 첫 입력과 같은 378² 픽셀 depth (+ 픽셀 Plücker) → patch conv 27² → latent 13 시간칸 × Q 토큰 (models/dense_depth_encoder.py).
            #   예전 Conv3d·resampler·srccam 54-d 경로는 만들지 않는다. CA 주입 (dv_gate·dv_layers) 은 같다.
            from models.dense_depth_encoder import DenseDepthEncoder
            self.dv_dropout = float(depth_vid_dropout); self.dv_rs = 0; self.dv_srccam_dim = 0
            self.dv_dense = DenseDepthEncoder(hidden_dim, num_heads, use_depth=bool(depth_vid_dense_depth), use_plucker=bool(depth_vid_dense_plucker),
                                              queries=int(depth_vid_dense_q))
            self.dv_gate = nn.Parameter(torch.zeros(num_layers))
            self.dv_layers = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(hidden_dim), CrossAttention(hidden_dim, num_heads),
                               FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4)])
                for _ in range(num_layers)])
        elif self.depth_vid_cond:
            self.dv_dropout, self.dv_nf = float(depth_vid_dropout), 6
            self.dv_enc = nn.Sequential(nn.Conv3d(2, 32, 3, 2, 1), nn.SiLU(), nn.Conv3d(32, 64, 3, 2, 1), nn.SiLU(),
                                        nn.Conv3d(64, 128, 3, 2, 1), nn.SiLU())
            self.dv_tok = nn.Linear(128, hidden_dim)
            self.dv_pe = nn.Sequential(nn.Linear(3 + 3 * 2 * self.dv_nf, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            self.dv_rs = int(depth_vid_resampler)
            if self.dv_rs > 0:
                self.dv_rs_q = nn.Parameter(torch.randn(1, self.dv_rs, hidden_dim) * 0.02)
                self.dv_rs_layers = nn.ModuleList([
                    nn.ModuleList([nn.LayerNorm(hidden_dim), nn.LayerNorm(hidden_dim), CrossAttention(hidden_dim, num_heads),
                                   nn.LayerNorm(hidden_dim), FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4)])
                    for _ in range(int(depth_vid_resampler_layers))])
                self.dv_rs_out = nn.LayerNorm(hidden_dim)
            # [R578] depth_vid_srccam_dim>0: 소스 카메라 프레임 토큰 (srccam Plücker 54-d, 데이터는 geo_emb 로 온다) 을 depth 토큰과 **같은 resampler** 의
            #   key/value 에 함께 넣는다. 시간 좌표는 depth 토큰과 같은 정규화 t ∈ [-1,1] (dv_pe 공유, y·x = 0) + 종류 임베딩. 이때 geo CA 는 안 쓴다.
            self.dv_srccam_dim = int(depth_vid_srccam_dim)
            if self.dv_srccam_dim > 0:
                self.dv_cam_in = nn.Sequential(nn.Linear(self.dv_srccam_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
                self.dv_type = nn.Parameter(torch.zeros(2, hidden_dim))
            self.dv_gate = nn.Parameter(torch.zeros(num_layers))
            self.dv_layers = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(hidden_dim), CrossAttention(hidden_dim, num_heads),
                               FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4)])
                for _ in range(num_layers)])
        # [R382] subject_pts_stats: 점 집합의 프레임별 요약 13 ch [평균 xyz · 표준편차 xyz · 최소 xyz · 최대 xyz · 유효 비율] 을 학습 없이 바로
        #   cam 토큰에 concat (중심·크기를 선형으로 읽게 — GT 중심 track 없이 점에서 나온 값). 다른 모드와 같이 쓸 수 있다.
        self.subject_pts_stats = bool(subject_pts_stats) and self.subject_pts_dim > 0
        _pts_cat = (self.subject_pts_dim if self.subject_pts_mode == 'pool' else 0) + (13 if self.subject_pts_stats else 0)
        self.cam_in = nn.Linear(cam_dim + self.cond_dim + _pts_cat, hidden_dim)
        # [R577] track_xattn_dim>0: subject track·box 조건 (B,F=49,C) 을 cam 토큰에 concat 하지 않고 **별도 CA 의 key/value** 로.
        #   프레임별 토큰 → MLP → hidden + 시간 PE (프레임 f 를 cam 토큰 축 위치 f·(T−1)/(F−1) 에 둔 sinusoid — cam 토큰 PE 와 같은 축) →
        #   DiT 층마다 CA (0 초기화 gate). 0 (기본) = 모듈 없음, 예전 concat 경로·state_dict 그대로.
        self.track_xattn_dim = int(track_xattn_dim)
        if self.track_xattn_dim > 0:
            self.tx_in = nn.Sequential(nn.Linear(self.track_xattn_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            self.tx_gate = nn.Parameter(torch.zeros(num_layers))
            self.tx_layers = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(hidden_dim), CrossAttention(hidden_dim, num_heads),
                               FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4)])
                for _ in range(num_layers)])

        self.time_mlp = TimeEmbedding(time_emb_dim)
        self.time_proj = nn.Linear(time_emb_dim, hidden_dim)
        # [R328] 장면 depth 토큰: 소스 depth 로 만든 토큰별 3D 점 (video_points (B,49,64,3), patch_points_8x8) 을 geo CA 의
        # key/value 에 srccam 토큰과 함께 붙인다. xyz Fourier 특징 → MLP + 칸 임베딩 + 프레임 PE. 사용자 2026-10-12
        # "depth 를 어떤 식으로 쓰는게 좋음?" → 장면 기하 (충돌·배경 구도) 용. False = 모듈 미생성 (예전과 동일).
        self.scene_points_cond = bool(scene_points_cond)
        if self.scene_points_cond:
            self.scene_nf = 6
            self.scene_pt_mlp = nn.Sequential(nn.Linear(3 + 3 * 2 * self.scene_nf, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            self.scene_cell_emb = nn.Parameter(torch.zeros(64, hidden_dim))
        self.mod1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.mod2 = nn.Linear(hidden_dim, hidden_dim * 2)

        # [new 2026-09-03 / FIX] frozen encoder feature 를 bare Linear 에 그냥 먹이면 안 된다.
        # DA3 geo 는 `da3_geo_encoder.self.ln` (native 3072 위의 학습 LayerNorm, :171/:407) 를
        # 거친 뒤에야 geo_proj 로 들어간다. umt5 는 출력이 이미 ~unit 이라 LN 없이 통했지만
        # PE-AV 는 아니다 — 실측 video std 8 / text std 95 · absmax 12928 (d107 캐시).
        # 이걸 LN 없이 넣으면 video_tok std 26 (text part 41) vs text_tok 0.58 / geo_tok 0.58 로
        # 45~70배라 CA logit 이 포화하고, D117 두 arm 이 loss ~1.0 (= eps 예측이 0) 에서
        # 못 빠져나왔다. 기본 True 지만 **video/PEAV 스트림에만** 걸리므로 기존 arm 은 무영향.
        self.text_in_ln = bool(text_in_ln)
        self.text_ln = nn.LayerNorm(text_dim) if self.text_in_ln else nn.Identity()
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        # [new] geo_cam_raw_dim > 0 (cfg.geo_cam_embed): geo_emb arrives as
        # (B, M, geo_latent_dim + geo_cam_raw_dim) — the trailing raw dims are the per-context-view
        # camera pose relative to the target's first camera, broadcast to that view's patches by
        # the training loop. They are split off here and lifted by a TRAINABLE MLP before being
        # concatenated back, so the frozen LagerNVS part stays cacheable. 0 = the original layout.
        self.geo_cam_raw_dim = int(geo_cam_raw_dim)
        if self.geo_cam_raw_dim > 0:
            self.geo_cam_mlp = nn.Sequential(
                nn.Linear(self.geo_cam_raw_dim, geo_cam_embed_dim), nn.SiLU(),
                nn.Linear(geo_cam_embed_dim, geo_cam_embed_dim))
            self.geo_proj = nn.Linear(geo_latent_dim + geo_cam_embed_dim, hidden_dim)
        else:
            self.geo_proj = nn.Linear(geo_latent_dim, hidden_dim)
        # [new 2026-09-22 / D262] geo CA 입력이 frozen backbone feature 가 아니라 **raw 기하량**
        # (소스 카메라 Plücker/pose, cfg.srccam_cond) 일 때 두 가지가 달라진다:
        #   geo_in_mlp: 11~54 차원을 bare Linear 로 hidden 까지 올리면 표현력이 사실상 affine
        #               하나다. 2-layer MLP 로 올린다. DA3 3072-d 에는 불필요하다.
        #   geo_pe    : DA3 토큰은 무순서 view x patch 라 PE 를 안 붙였지만(cam_token 이 pose 를
        #               들고 있다), 소스 카메라 토큰은 **시간순 49개**라 순서가 정보다.
        # 둘 다 기본 off -> 기존 arm 은 state_dict·동작이 비트 동일.
        if bool(geo_in_mlp):
            _gi = self.geo_proj.in_features
            self.geo_proj = nn.Sequential(
                nn.Linear(_gi, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.geo_pe = bool(geo_pe)

        self.layers = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(hidden_dim), 
                SelfAttention(hidden_dim, num_heads),
                CrossAttention(hidden_dim, num_heads),
                FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4),
                nn.LayerNorm(hidden_dim),
                CrossAttention(hidden_dim, num_heads),
                FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4),
            ])
            for _ in range(num_layers)
        ])

        # [new 2026-09-03] video CA (D117). PE-AV(pe-av-large) 의 per-frame video token 을
        # 세 번째 cross-attn 스트림으로 붙인다. 순서는 **text CA → video CA → geo CA**.
        # 왜 `self.layers` 를 7→10 모듈로 늘리지 않고 별도 ModuleList 를 두는가:
        #   ① 기존 체크포인트의 state_dict 키(`layers.<i>.<0..6>.*`)가 한 글자도 안 바뀐다.
        #   ② video_latent_dim=0 이면 이 블록이 아예 생성되지 않아 파라미터 수·forward 경로가
        #      기존과 비트 동일하다 (프로젝트 규칙: option 분기로 기존 방식 보존).
        # 블록 구성은 geo 스트림과 같은 [LayerNorm, CrossAttention, FusedMLP] 3종이고,
        # FiLM 변조기(mod3)도 geo 의 mod2 와 같은 모양으로 따로 둔다.
        self.video_latent_dim = int(video_latent_dim)
        # [new 2026-09-03] arm A 전용: PE-AV **text** 토큰을 같은 video CA 의 key/value 로 앞에
        # 붙인다 (`[NL text tokens | 49 frame tokens]`). PE-AV text 는 1024-d, video 는 1792-d 라
        # 토큰축 concat 전에 **각각** hidden 으로 투영해야 한다 — 그래서 proj 가 두 개다.
        # 0 = video 토큰만 (arm B / 기본).
        self.video_text_dim = int(video_text_dim)
        self.peav_in_ln = bool(peav_in_ln)
        # [new 2026-09-21, D217] text part 를 video part 와 **어느 축으로** 합칠지.
        #   "token"        = 기존 (기본). [text 토큰 | video 토큰] 토큰축 concat, proj 2개.
        #   "frame_concat" = molmo2 decode 캐시 전용. decode 슬롯 49개는 `--decode_keep points
        #                    --fps 2.0` 덕분에 **프레임과 1:1 정렬**돼 있고 video 캐시는
        #                    49프레임 × 8×8 patch = 3136 이다. 토큰축으로 이어 붙이면 이 정렬이
        #                    버려지므로, 프레임 f 의 decode feature 를 그 프레임의 patch 64개에
        #                    **채널축으로** 붙여 (3136, 2560+2560) 한 덩어리로 만들고 projection
        #                    하나로 넣는다. 캐시는 기존 두 개를 그대로 쓴다 (molmo2 재굽기 0회).
        self.video_text_fuse = str(video_text_fuse or "token")
        assert self.video_text_fuse in ("token", "frame_concat"), self.video_text_fuse
        # video 스트림이 꺼진 arm 에서도 속성은 존재해야 forward 분기가 성립한다.
        self.peav_readout_layers = 0
        self.readout = None
        self.peav_readout_mode = str(peav_readout_mode)
        if self.video_latent_dim > 0:
            _fuse = self.video_text_dim > 0 and self.video_text_fuse == "frame_concat"
            self.video_ln = (nn.LayerNorm(self.video_latent_dim) if self.peav_in_ln
                             else nn.Identity())
            # frame_concat 은 두 파트를 **각각** LN 한 뒤 (scale 이 다르다 — FIX-D117) 채널축으로
            # 이어 붙이므로 입력 차원이 합이고 proj 는 하나뿐이다.
            self.video_proj = nn.Linear(
                self.video_latent_dim + (self.video_text_dim if _fuse else 0), hidden_dim)
            if self.video_text_dim > 0:
                self.video_text_ln = (nn.LayerNorm(self.video_text_dim) if self.peav_in_ln
                                      else nn.Identity())
                if not _fuse:
                    self.video_text_proj = nn.Linear(self.video_text_dim, hidden_dim)
            self.mod3 = nn.Linear(hidden_dim, hidden_dim * 2)
            # [new 2026-09-03 / FIX-D117] video 스트림만 **0 초기화 residual gate** 로 붙인다.
            # 기존 스트림은 `h = CA(...)` 로 잔차를 **덮어쓴다** (CrossAttention.forward 가
            # `norm(x + a)` 를 돌려주므로 스트림 하나당 h 가 한 번 더 정규화된다). 스트림이
            # 2개면 x_t 성분이 층당 대략 1/√2 씩 깎이는데, 3개가 되면 층당 한 번이 더 붙어
            # num_layers=8 에서 누적 감쇠가 ~11배 더 커진다. 실측이 이걸 그대로 보여줬다:
            #   · 같은 코드 + video CA off + peav 캐시 로드 → D108 과 step 350 까지 비트 동일
            #     (250:0.6956 300:0.1774 350:0.1784)
            #   · text CA 를 PE-AV 로 바꾸고 video CA 만 끔 → 350:0.8483 500:0.2975 700:0.1620
            #   · video CA 켠 두 arm → 55/84 epoch 동안 loss ~1.0 (= eps 예측이 0) 에서 정체
            # 즉 데이터 경로도 PE-AV text 도 무죄고, 남는 건 "스트림을 하나 더 덮어쓴 것"뿐이다.
            # gate=0 이면 **초기 출력이 D108 과 비트 동일**하고 필요한 만큼만 열린다 (DiT/Flamingo
            # 방식). video_gate=false 면 예전처럼 덮어쓰기 — 기존 D117 ckpt 재현용으로 남긴다.
            self.video_gate = (nn.Parameter(torch.zeros(num_layers)) if bool(video_gate)
                               else None)
            self.video_layers = nn.ModuleList([
                nn.ModuleList([
                    nn.LayerNorm(hidden_dim),
                    CrossAttention(hidden_dim, num_heads),
                    FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4),
                ])
                for _ in range(num_layers)
            ])
            # [new 2026-09-15] readout: video_tok 을 DiT 에 바로 먹이지 않고 shallow transformer
            # 로 한 번 요약한다 (§PeavReadout). 0 = 기존 경로 그대로 (state_dict·동작 비트 동일).
            self.peav_readout_layers = int(peav_readout_layers)
            self.readout = (PeavReadout(hidden_dim, num_heads, int(peav_readout_queries),
                                        self.peav_readout_layers, dropout,
                                        aux_dim=int(peav_readout_aux_dim), aux_mode=str(peav_readout_aux_mode))
                            if self.peav_readout_layers > 0 else None)
            # [R253] readout aux head 의 subject 3D 예측을 **concat 조건으로** 쓴다 (test 때 GT subject 없이).
            #   학습: 샘플마다 확률 p 로 GT target_track 대신 예측 (detach) · 추론: 항상 예측. 0 = 기존 (aux 는 손실 전용).
            self.peav_readout_cond_p = float(peav_readout_cond_p)
            # [R312] GT 위치 조건에 더할 가우시안 σ (norm 단위, 학습 때 GT 를 쓰는 표본만). 0 = 예전.
            self.peav_readout_cond_noise = float(peav_readout_cond_noise)
            self.peav_readout_cond_grad = bool(peav_readout_cond_grad)   # [R315]
            # [R292] readout 이 DA3 geo 토큰도 key/value 로 본다 (geo_emb 가 있을 때만). False = 예전과 동일.
            self.peav_readout_geo = bool(peav_readout_geo)

        # [new 2026-09-22 / D261] 시작 pose 를 궤적과 **같이** 예측한다.
        #
        # 왜 별도 토큰인가: 데이터셋이 궤적을 자기 frame0 으로 상대화하므로(`E @ inv(E[0])`)
        # `cam_param[0]` 은 항상 항등이고, "소스 대비 어디서 출발하는가" 는 x_t 어디에도 없다.
        # `dataset_dl3dv._start_pose` 가 그걸 9-d (6D 회전 + trans/norm_scale) 로 따로 낸다.
        # **11-d 가 아니다** — 시작 카메라는 소스와 같은 물리 카메라라 intr 2채널이 `intr_norm:
        # rel` 아래서 상수 [1,1] 이다 (d261 뱅크 실측 상대편차 0.0e+00). 넣으면 죽은 채널이다.
        #
        # 배치 방식: 시퀀스 뒤에 query 토큰 1개를 붙여 T -> T+1 로 만든다. self-attn 이 양방향
        # 이라 이 토큰은 궤적 전체를 보고, 궤적 토큰도 이 토큰을 본다. `cam_in` 채널에 concat
        # 하는 대안은 (a) 입력 폭이 바뀌어 기존 ckpt 와 state_dict 가 안 맞고 (b) 정답을 T개
        # 토큰 전부에 뿌려 head 가 자명해진다.
        #
        # teacher forcing(`start_pose_tf_p>0`): GT 에 노이즈를 얹어 `start_in` 으로 hidden 에
        # 올린 뒤 query 에 **더한다**. drop 은 element-wise 가 아니라 **샘플 단위**다 — drop 된
        # 쪽이 추론 경로(query 단독)와 비트 단위로 같아야 train/test 불일치가 안 생긴다.
        #
        # `start_pose_dim=0` (기본) 이면 아래 셋 다 안 만들어져 state_dict·동작이 기존과 동일.
        self.start_pose_dim = int(start_pose_dim)
        self.start_pose_tf_p = float(start_pose_tf_p)
        self.start_pose_noise = float(start_pose_noise)
        if self.start_pose_dim > 0:
            self.start_query = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            nn.init.normal_(self.start_query, std=0.02)
            self.start_out = nn.Linear(hidden_dim, self.start_pose_dim)
            self.start_in = (nn.Linear(self.start_pose_dim, hidden_dim)
                             if self.start_pose_tf_p > 0 else None)
        # 이번 forward 의 시작 pose 예측. readout_aux_pred 와 같은 stash 방식이라 반환 타입이
        # 안 바뀐다 (샘플러/계측 호출이 전부 (B,T,cam_dim) 하나를 기대한다).
        self.start_pred = None

        self.out = nn.Linear(hidden_dim, cam_dim)
        self.text_cross_attn_weight = None
        self.geo_cross_attn_weight = None
        self.video_cross_attn_weight = None
        # readout 보조 head 의 예측. forward 마다 덮어쓰고 학습 루프가 읽어 간다 (attn_weight
        # 들과 같은 stash 방식). readout/aux 가 꺼져 있으면 영원히 None 이다.
        self.readout_aux_pred = None

        self.geo_encoder = geo_encoder

        # [R684] 4D 점 구름 조건 (정적 FPS 점 + 동적 프레임별 점) — MMDiT v2 의 R582 토큰화 (pc_mlp_s/pc_mlp_d/pc_dq/pc_dpool) 를 그대로 쓰고
        #   토큰을 dense 기하 (dv_*) 와 같은 **gated cross-attention** (0 초기화 gate, 층마다) 으로 넣는다. 사용자 11-02 2×2 arm
        #   "MMDiT vs 다 cross-attention × dense depth vs 4d point cloud" 의 DiT×4D 칸. 항상 유효한 null 토큰 1 개 (점이 다 빠졌을 때 물러설 곳).
        #   video_point_pe: Molmo2 패치 토큰 (프레임당 8x8) 에 패치 3D 위치 PE (0 초기화) — MMDiT 와 같은 식.
        #   **맨 끝에서 만든다** — off (기본) 면 모듈이 하나도 안 생겨 state_dict·초기화 RNG 순서가 예전과 비트 동일.
        self.pc_cond, self.pc_dq_n, self.pc_dropout, self.video_point_pe = bool(pc_cond), int(pc_dyn_queries), float(pc_dropout), bool(video_point_pe)
        if self.pc_cond or self.video_point_pe:
            self.register_buffer("pc_freq", 2.0 ** torch.arange(-4, 4, dtype=torch.float32), persistent=False)
            _fdim = 3 + 3 * 2 * 8
        if self.pc_cond:
            self.pc_mlp_s = nn.Sequential(nn.Linear(_fdim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            self.pc_mlp_d = nn.Sequential(nn.Linear(_fdim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            self.pc_dq = nn.Parameter(torch.randn(self.pc_dq_n, hidden_dim) * 0.02)
            self.pc_dpool = CrossAttention(hidden_dim, num_heads)
            self.pc_dpool_ln = nn.LayerNorm(hidden_dim)
            self.pc_dempty = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            self.pc_type = nn.Parameter(torch.zeros(2, hidden_dim))          # [정적, 동적]
            self.pc_null = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            self.pc_gate = nn.Parameter(torch.zeros(num_layers))
            self.pc_layers = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(hidden_dim), CrossAttention(hidden_dim, num_heads),
                               FusedMLP(hidden_dim, dropout, nn.GELU, hidden_layer_multiplier=4)])
                for _ in range(num_layers)])
        if self.video_point_pe:
            self.vp_mlp = nn.Sequential(nn.Linear(_fdim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            nn.init.zeros_(self.vp_mlp[-1].weight); nn.init.zeros_(self.vp_mlp[-1].bias)
            self.vp_none = nn.Parameter(torch.zeros(hidden_dim))
        self._vp_cur = None

    def _pc_fourier(self, p):
        p = p.clamp(-50, 50)
        ang = p[..., None] * self.pc_freq.to(p.dtype) * math.pi
        return torch.cat([p, ang.sin().flatten(-2), ang.cos().flatten(-2)], -1)

    def _pc_tokens(self, T, pc_static, pc_static_valid, pc_dyn, pc_dyn_valid, dtype):
        """[R684] → (tok (B,L,H), key_padding_mask (B,L) True=가림). MMDiT v2 forward 의 [R582] 블록과 같은 식."""
        B = (pc_static if pc_static is not None else pc_dyn).shape[0]; dev = self.pc_dq.device; H = self.pc_dq.shape[-1]
        parts, masks = [self.pc_null.to(dtype).expand(B, -1, -1)], [torch.ones(B, 1, dtype=torch.bool, device=dev)]
        if pc_static is not None:                                        # 정적 점: 시간 PE 없음
            parts.append(self.pc_mlp_s(self._pc_fourier(pc_static.to(dtype))) + self.pc_type[0].to(dtype))
            m = pc_static_valid.bool()
            if self.training and self.pc_dropout > 0:
                m = m & (torch.rand(B, 1, device=dev) >= self.pc_dropout)
            masks.append(m)
        if pc_dyn is not None:                                           # 동적 점: 프레임마다 Q 토큰 + 카메라 토큰과 같은 시간축 PE
            Td, Nd, Q = pc_dyn.shape[1], pc_dyn.shape[2], self.pc_dq_n
            dfe = self.pc_mlp_d(self._pc_fourier(pc_dyn.to(dtype))).reshape(B * Td, Nd, H)
            kv = torch.cat([self.pc_dempty.to(dtype).expand(B * Td, 1, H), dfe], 1)
            kpm = ~torch.cat([torch.ones(B * Td, 1, dtype=torch.bool, device=dev), pc_dyn_valid.reshape(B * Td, Nd).bool()], 1)
            dtok = self.pc_dpool_ln(self.pc_dpool(self.pc_dq.to(dtype)[None].expand(B * Td, -1, -1), kv, key_padding_mask=kpm)).reshape(B, Td * Q, H)
            tpos = (torch.arange(Td, device=dev, dtype=torch.float32) * (T - 1) / max(Td - 1, 1)).repeat_interleave(Q)
            dtok = dtok + positional_encoding_at(tpos, H).to(dtype)[None] + self.pc_type[1].to(dtype)
            m = pc_dyn_valid.bool().any(-1).repeat_interleave(Q, 1)
            if self.training and self.pc_dropout > 0:
                m = m & (torch.rand(B, 1, device=dev) >= self.pc_dropout)
            parts.append(dtok); masks.append(m)
        return torch.cat(parts, 1), ~torch.cat(masks, 1)

    def _readout_geo_tok(self, geo_emb, geo_mask, B, device):
        """[R292] readout 용 geo 토큰 (아래 geo CA 와 같은 투영) — 꺼져 있거나 geo 가 없으면 (None, None)."""
        if not getattr(self, 'peav_readout_geo', False) or geo_emb is None:
            return None, None
        g = self.geo_proj(self._lift_geo_cam(geo_emb))
        if self.geo_pe:
            g = g + positional_encoding(g.shape[-2], g.shape[-1], device=device).unsqueeze(0).expand(B, -1, -1)
        g = g * geo_mask.unsqueeze(-1)
        return g, ~geo_mask

    def _lift_geo_cam(self, geo_emb):
        """[new] split the trailing raw camera dims off geo_emb and replace them with the MLP
        embedding. Identity when geo_cam_raw_dim == 0 (the original geo condition)."""
        if self.geo_cam_raw_dim <= 0:
            return geo_emb
        d = self.geo_cam_raw_dim
        return torch.cat([geo_emb[..., :-d], self.geo_cam_mlp(geo_emb[..., -d:])], dim=-1)

    def _build_video_tok(self, video_emb, video_mask, video_text_emb, video_text_mask):
        """video CA 의 key/value 토큰과 그 padding mask 를 만든다.

        PE-AV video token 은 **소스 프레임당 1개**라 순서가 곧 시간축이다. text/geo 와 같은
        방식으로 위치 인코딩을 더해 준다 (안 더하면 CA 가 프레임 순서를 못 본다). arm A 에서
        PE-AV text 토큰이 같이 오면 **각 파트에 따로** PE 를 더한 뒤 토큰축으로 앞에 붙인다 —
        concat 후에 한 번에 더하면 text 길이가 배치마다 달라져 video 토큰의 위치가 흔들린다.

        반환: (tok (B,L,hidden), key_padding_mask (B,L) bool = True 가 마스킹 대상 | None)
        """
        B, device = video_emb.shape[0], video_emb.device
        if (self.video_text_fuse == "frame_concat" and self.video_text_dim > 0
                and video_text_emb is not None):
            # (B, T, Ct) decode 와 (B, T*P, Cv) video 를 프레임 단위로 채널 concat.
            T, P = video_text_emb.shape[1], video_emb.shape[1] // max(video_text_emb.shape[1], 1)
            assert video_emb.shape[1] == T * P, \
                f"frame_concat: video 토큰 {video_emb.shape[1]} 이 decode 슬롯 {T} 의 배수가 아니다"
            tt = self.video_text_ln(video_text_emb)
            if video_text_mask is not None:
                # 해당 프레임에 decode 슬롯이 없으면 text 절반은 0 (visual 절반은 살린다).
                tt = tt * video_text_mask.unsqueeze(-1)
            vv = self.video_ln(video_emb).reshape(B, T, P, -1)
            vt = self.video_proj(
                torch.cat([vv, tt.unsqueeze(2).expand(-1, -1, P, -1)], dim=-1).reshape(
                    B, T * P, -1))
            vt = vt + positional_encoding(
                vt.shape[-2], vt.shape[-1], device=device).unsqueeze(0).expand(B, -1, -1)
            if video_mask is not None:
                vt = vt * video_mask.unsqueeze(-1)
            return vt, (None if video_mask is None else ~video_mask)
        vt = self.video_proj(self.video_ln(video_emb))
        vt = vt + positional_encoding(
            vt.shape[-2], vt.shape[-1], device=device).unsqueeze(0).expand(B, -1, -1)
        if getattr(self, '_vp_cur', None) is not None:                     # [R684] Molmo2 패치 3D 위치 PE (MMDiT video_point_pe 와 같은 식)
            vp, vpv = self._vp_cur
            assert vp.shape[1] * vp.shape[2] == vt.shape[1], f"video_points {tuple(vp.shape)} vs video 토큰 {vt.shape[1]}"
            pe = self.vp_mlp(self._pc_fourier(vp.to(vt.dtype).reshape(B, -1, 3)))
            vt = vt + torch.where(vpv.reshape(B, -1, 1).bool(), pe, self.vp_none.to(vt.dtype).expand_as(pe))
        if video_mask is not None:
            vt = vt * video_mask.unsqueeze(-1)
        if self.video_text_dim > 0 and video_text_emb is not None:
            tt = self.video_text_proj(self.video_text_ln(video_text_emb))
            tt = tt + positional_encoding(
                tt.shape[-2], tt.shape[-1], device=device).unsqueeze(0).expand(B, -1, -1)
            if video_text_mask is not None:
                tt = tt * video_text_mask.unsqueeze(-1)
            tok = torch.cat([tt, vt], dim=1)
            if video_text_mask is None and video_mask is None:
                return tok, None
            tm = (video_text_mask if video_text_mask is not None
                  else tt.new_ones(B, tt.shape[1], dtype=torch.bool))
            vm = (video_mask if video_mask is not None
                  else vt.new_ones(B, vt.shape[1], dtype=torch.bool))
            return tok, ~torch.cat([tm, vm], dim=1)
        return vt, (None if video_mask is None else ~video_mask)

    def forward(self, x_t, t, text_emb, text_mask, geo_emb=None, geo_mask=None, cond=None,
                video_emb=None, video_mask=None, video_text_emb=None, video_text_mask=None,
                start_pose=None, video_points=None, video_points_valid=None, subject_pts=None, occ_grid=None, depth_vid=None, dv_cam=None,
                pc_static=None, pc_static_valid=None, pc_dyn=None, pc_dyn_valid=None):
        self.text_cross_attn_weight = None
        self._vp_cur = (video_points, video_points_valid) if (getattr(self, 'video_point_pe', False) and video_points is not None) else None   # [R684]
        # [new 2026-09-03] video CA. `video_latent_dim==0` 이거나 video_emb 가 없으면 이 스트림은
        # 통째로 건너뛴다 = 기존 경로와 동일.
        has_video = (self.video_latent_dim > 0) and (video_emb is not None)
        if has_video:
            self.video_cross_attn_weight = None
        # 직전 step 의 예측을 학습 루프가 잘못 집어 가지 않도록 매 forward 에서 비운다.
        self.readout_aux_pred = None
        self.start_pred = None
        # geo latent is provided externally (on-the-fly frozen geo_encoder in the
        # training loop); condition on it whenever geo_emb is given.
        has_geo_latent = geo_emb is not None
        if has_geo_latent:
            self.geo_cross_attn_weight = None
        B, T, _ = x_t.shape

        device = x_t.device

        # [new 2026-08-27] per-token concat 조건. cond=None 이면 zeros = null 조건 — 계측용
        # 호출(geo_attn_probe 등)이 cond 를 모르고 불러도 죽지 않게 하려는 것이지, 학습/샘플링
        # 경로는 반드시 cond 를 명시적으로 넘겨야 한다 (train_latent_cam_dm.build_track_cond).
        _vid_built = None
        if getattr(self, 'peav_readout_cond_p', 0.0) > 0 and has_video and self.readout is not None and self.cond_dim > 0:
            # [R253] readout 을 cam_in 앞에서 먼저 돌려 그 예측 (B,Q,3) 을 조건 xyz 로 쓴다. video_tok 은 아래에서 재사용.
            _vt, _vk = self._build_video_tok(video_emb, video_mask, video_text_emb, video_text_mask)
            _gx = self._readout_geo_tok(geo_emb, geo_mask, B, device)
            _rd, self.readout_aux_pred = self.readout(_vt, _vk, video_points, video_points_valid,
                                                      extra=_gx[0], extra_kpm=_gx[1])
            _vid_built = (_vt, _vk, _rd)
            # [R315] peav_readout_cond_grad: 예측을 detach 하지 않아 diffusion 손실이 readout 까지 흐른다 (기본 False = detach, 예전).
            _rp = self.readout_aux_pred if getattr(self, 'peav_readout_cond_grad', False) else self.readout_aux_pred.detach()
            pc = _rp.float().transpose(1, 2)
            pc = F.interpolate(pc, size=T, mode='linear', align_corners=True).transpose(1, 2)        # (B,T,3)
            pc = torch.cat([pc, pc.new_ones(B, T, 1)], -1)[..., :self.cond_dim]
            if pc.shape[-1] < self.cond_dim:
                pc = torch.cat([pc, pc.new_zeros(B, T, self.cond_dim - pc.shape[-1])], -1)
            if cond is None or not self.training:
                cond = pc
            else:
                use = (torch.rand(B, 1, 1, device=device) < self.peav_readout_cond_p).to(pc.dtype)
                _gt = cond.to(pc.dtype)
                _sig = float(getattr(self, 'peav_readout_cond_noise', 0.0) or 0.0)
                if _sig > 0:
                    # [R312] conditioning augmentation (Ho et al. 2021, Cascaded Diffusion): GT 위치 조건에 readout 오차 크기의
                    # 가우시안을 더해, 추론 때 들어오는 불완전한 readout 예측에 덜 민감하게 한다. valid 채널(3)과 그 밖은 그대로.
                    _n = torch.zeros_like(_gt); _n[..., :3] = torch.randn_like(_gt[..., :3]) * _sig
                    _gt = _gt + _n * (_gt[..., 3:4] > 0.5).to(_gt.dtype) if _gt.shape[-1] > 3 else _gt + _n
                cond = use * pc + (1 - use) * _gt
        if self.cond_dim > 0:
            if cond is None:
                cond = x_t.new_zeros(B, T, self.cond_dim)
            x_t = torch.cat([x_t, cond.to(x_t.dtype)], dim=-1)
        subj_tok = subj_kpm = None
        if getattr(self, 'subject_pts_dim', 0) > 0:                 # [R361]
            if subject_pts is None:
                pf = x_t.new_zeros(B, T, self.subject_pts_dim)
                if getattr(self, 'subject_pts_mode', 'pool') in ('xattn', 'traj'):          # 조건 없음 = null 토큰만
                    subj_tok = self.pts_null.expand(B, -1, -1).to(x_t.dtype); subj_kpm = torch.zeros(B, 1, dtype=torch.bool, device=device)
                pstat = x_t.new_zeros(B, T, 13) if getattr(self, 'subject_pts_stats', False) else None
            else:
                sp = subject_pts.to(x_t.dtype); vm = sp[..., 3:4] > 0.5                    # (B,F,N,1)
                pstat = None
                if getattr(self, 'subject_pts_stats', False):                                 # [R382]
                    xyz, w = sp[..., :3], vm.to(sp.dtype); n_ = w.sum(2).clamp(min=1)
                    mu = (xyz * w).sum(2) / n_; sd = (((xyz - mu[:, :, None]) ** 2 * w).sum(2) / n_).sqrt()
                    lo_ = xyz.masked_fill(~vm, 1e4).amin(2); hi_ = xyz.masked_fill(~vm, -1e4).amax(2)
                    fv_ = vm.any(2).to(sp.dtype)
                    pstat = torch.cat([mu, sd, lo_ * fv_, hi_ * fv_, w.mean(2)], -1) * fv_      # (B,F,13), 점 없는 프레임 0
                    if pstat.shape[1] != T:
                        pstat = F.interpolate(pstat.transpose(1, 2), size=T, mode='linear', align_corners=True).transpose(1, 2)
                xin = sp[..., :3]
                if getattr(self, 'subject_pts_fourier', 0) > 0:                               # [R382]
                    fr = (2.0 ** torch.arange(self.subject_pts_fourier, device=device, dtype=xin.dtype)) * math.pi
                    ang = xin[..., None] * fr                                                    # (B,F,N,3,K)
                    xin = torch.cat([xin, ang.sin().flatten(-2), ang.cos().flatten(-2)], -1)
                e = self.pts_mlp(xin)
                if getattr(self, 'subject_pts_feat', False) and video_emb is not None and sp.shape[-1] >= 6:
                    Fp, Np = sp.shape[1], sp.shape[2]; D = video_emb.shape[-1]
                    g = video_emb[:, :Fp * 64].reshape(B * Fp, 8, 8, D).permute(0, 3, 1, 2).to(e.dtype)   # (B*F,D,8,8)
                    # 8x8 칸 (r,c) 중심 = 정규화 좌표 (r+1)/9 → 칸 좌표 = u*9-1, align_corners=True 격자 [-1,1] 로
                    gx = ((sp[..., 4] * 9 - 1) / 7 * 2 - 1).clamp(-1, 1); gy = ((sp[..., 5] * 9 - 1) / 7 * 2 - 1).clamp(-1, 1)
                    grid = torch.stack([gx, gy], -1).reshape(B * Fp, Np, 1, 2).to(e.dtype)
                    pf_ = F.grid_sample(g, grid, mode='bilinear', align_corners=True)                   # (B*F,D,N,1)
                    e = e + self.pts_feat_proj(pf_[..., 0].permute(0, 2, 1).reshape(B, Fp, Np, D))
                if self.subject_pts_mode == 'traj':                                           # [R382] 점 = 토큰, 특징 = 전 프레임 궤적
                    Fp, Np = sp.shape[1], sp.shape[2]
                    fi = torch.linspace(0, Fp - 1, 49, device=device).round().long()
                    tr = sp[:, fi, :, :4].permute(0, 2, 1, 3).reshape(B, Np, 49 * 4)               # (B,N,196)
                    tv = vm[:, :, :, 0].any(1)                                                     # (B,N) 한 번이라도 보인 점
                    st = self.pts_tok(self.pts_traj_mlp(tr)) * tv[..., None].to(tr.dtype)
                    subj_tok = torch.cat([self.pts_null.expand(B, -1, -1).to(st.dtype), st], 1)
                    subj_kpm = torch.cat([tv.new_zeros(B, 1), ~tv], 1)
                elif self.subject_pts_mode == 'xattn':                                        # [R379]
                    Fp = e.shape[1]
                    fi = torch.linspace(0, Fp - 1, T, device=e.device).round().long() if Fp != T else torch.arange(T, device=e.device)
                    st = self.pts_tok(e[:, fi]) + positional_encoding(T, self.pts_tok.out_features, device=device)[None, :, None, :].to(e.dtype)
                    sv = vm[:, fi, :, 0]                                                       # (B,T,N)
                    st = st.reshape(B, -1, st.shape[-1]) * sv.reshape(B, -1, 1).to(st.dtype)
                    subj_tok = torch.cat([self.pts_null.expand(B, -1, -1).to(st.dtype), st], 1)
                    subj_kpm = torch.cat([sv.new_zeros(B, 1), ~sv.reshape(B, -1)], 1)
                else:
                    mx = e.masked_fill(~vm, -1e4).amax(2); mn = (e * vm).sum(2) / vm.sum(2).clamp(min=1)
                    fv = vm.any(2).to(e.dtype)                                                     # 프레임에 점이 하나라도
                    pf = self.pts_out(torch.cat([mx * fv, mn], -1)) * fv                          # (B,F,D)
                    if pf.shape[1] != T:
                        pf = F.interpolate(pf.transpose(1, 2), size=T, mode='linear', align_corners=True).transpose(1, 2)
            if self.subject_pts_mode == 'pool':
                x_t = torch.cat([x_t, pf], dim=-1)
            if pstat is not None:                                                             # [R382]
                x_t = torch.cat([x_t, pstat.to(x_t.dtype)], dim=-1)

        occ_tok = None
        if getattr(self, 'occ_grid_cond', False):                   # [R425]
            if occ_grid is None:
                g = x_t.new_zeros(B, 3, 32, 32, 32); g[:, 2] = 1.0              # 조건 없음 = 전부 unknown
            else:
                g = occ_grid.to(x_t.dtype)
                if self.training and self.occ_dropout > 0:
                    drop = (torch.rand(B, device=device) < self.occ_dropout)
                    if drop.any():
                        g = g.clone(); g[drop] = 0; g[drop, 2] = 1.0
            fo = self.occ_enc(g)                                                    # (B,128,n,n,n), 축 = 격자 x,y,z
            n8 = fo.shape[-1]
            c1 = ((torch.arange(n8, device=device, dtype=fo.dtype) + 0.5) / n8 * 2 - 1) * self.occ_half
            cc = torch.stack(torch.meshgrid(c1, c1, c1, indexing='ij'), -1).reshape(-1, 3)      # 칸 중심 (frame-s / norm_scale)
            fr = (2.0 ** torch.arange(self.occ_nf, device=device, dtype=fo.dtype)) * math.pi / self.occ_half
            ang = cc[..., None] * fr
            pe = self.occ_pe(torch.cat([cc, ang.sin().flatten(-2), ang.cos().flatten(-2)], -1))
            occ_tok = self.occ_tok(fo.flatten(2).transpose(1, 2)) + pe[None]
            if getattr(self, 'occ_rs', 0) > 0:                                       # Perceiver resampler → 고정 K 토큰
                q = self.occ_rs_q.expand(B, -1, -1).to(occ_tok.dtype)
                for ln_q, ln_kv, rca, ln_m, rmlp in self.occ_rs_layers:
                    q = rca(ln_q(q), ln_kv(occ_tok))                                  # CrossAttention = norm(x + attn) (잔차 포함)
                    q = q + rmlp(ln_m(q))
                occ_tok = self.occ_rs_out(q)

        tx_tok = None
        if getattr(self, 'track_xattn_dim', 0) > 0 and cond is not None and cond.shape[1] > 1:   # [R577] cond = (B,F,C) 프레임별 (보간 전)
            Fq = cond.shape[1]
            tpos = torch.arange(Fq, device=device, dtype=torch.float32) * (T - 1) / max(Fq - 1, 1)
            tx_tok = self.tx_in(cond.to(x_t.dtype)) + positional_encoding_at(tpos, self.cam_in.out_features).to(x_t.dtype)[None]
            cond = None                                                                     # concat 경로로는 안 간다 (cond_dim 0)
        dv_tok = None
        if getattr(self, 'dv_dense', None) is not None and (depth_vid is not None or dv_cam is not None):   # [R588]
            dv_tok, slot = self.dv_dense(depth_vid.to(x_t.dtype) if depth_vid is not None else None, dv_cam)
            dv_tok = dv_tok + positional_encoding_at(slot.to(dv_tok.dtype), dv_tok.shape[-1]).to(dv_tok.dtype)[None]   # 카메라 토큰 τ 와 같은 시간 PE
            if self.training and self.dv_dropout > 0:
                keep = (torch.rand(B, 1, 1, device=device) >= self.dv_dropout).to(dv_tok.dtype)
                dv_tok = dv_tok * keep
        elif getattr(self, 'depth_vid_cond', False) and depth_vid is not None:   # [R482] 없으면 (추론에서 조건 없음) 토큰 없이 = gate 경로 생략
            g = depth_vid.to(x_t.dtype)
            if self.training and self.dv_dropout > 0:
                drop = (torch.rand(B, device=device) < self.dv_dropout)
                if drop.any():
                    g = g.clone(); g[drop] = 0                                     # 전부 0 (valid 0) = 조건 없음
            fd = self.dv_enc(g)                                                    # (B,128,t',h',w')
            nt, nh, nw = fd.shape[-3:]
            ax = [((torch.arange(n, device=device, dtype=fd.dtype) + 0.5) / n * 2 - 1) for n in (nt, nh, nw)]
            cc = torch.stack(torch.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)              # (t, y, x) ∈ [-1,1]
            fr = (2.0 ** torch.arange(self.dv_nf, device=device, dtype=fd.dtype)) * math.pi
            ang = cc[..., None] * fr
            pe = self.dv_pe(torch.cat([cc, ang.sin().flatten(-2), ang.cos().flatten(-2)], -1))
            dv_tok = self.dv_tok(fd.flatten(2).transpose(1, 2)) + pe[None]
            if getattr(self, 'dv_srccam_dim', 0) > 0 and geo_emb is not None:      # [R578] 소스 카메라 토큰을 같은 resampler 입력에
                Fc = geo_emb.shape[1]
                tc = (torch.arange(Fc, device=device, dtype=fd.dtype) + 0.5) / Fc * 2 - 1
                cc2 = torch.stack([tc, torch.zeros_like(tc), torch.zeros_like(tc)], -1)
                ang2 = cc2[..., None] * fr
                pe2 = self.dv_pe(torch.cat([cc2, ang2.sin().flatten(-2), ang2.cos().flatten(-2)], -1))
                cam_tok = self.dv_cam_in(geo_emb.to(fd.dtype)) + pe2[None] + self.dv_type[1].to(fd.dtype)
                if geo_mask is not None:
                    cam_tok = cam_tok * geo_mask.unsqueeze(-1).to(cam_tok.dtype)
                dv_tok = torch.cat([dv_tok + self.dv_type[0].to(fd.dtype), cam_tok], 1)
                has_geo_latent = False                                             # geo CA 자리는 비운다 (소스 카메라는 resampler 로만)
            if getattr(self, 'dv_rs', 0) > 0:
                q = self.dv_rs_q.expand(B, -1, -1).to(dv_tok.dtype)
                for ln_q, ln_kv, rca, ln_m, rmlp in self.dv_rs_layers:
                    q = rca(ln_q(q), ln_kv(dv_tok))
                    q = q + rmlp(ln_m(q))
                dv_tok = self.dv_rs_out(q)

        pc_tok = pc_kpm = None
        if getattr(self, 'pc_cond', False) and (pc_static is not None or pc_dyn is not None):   # [R684]
            pc_tok, pc_kpm = self._pc_tokens(T, pc_static, pc_static_valid, pc_dyn, pc_dyn_valid, x_t.dtype)

        h = self.cam_in(x_t)

        pos_emb = positional_encoding(T, h.shape[-1], device=device).unsqueeze(0).expand(B, -1, -1)
        h = h + pos_emb

        # t: (B,) scalar-per-sample (legacy, broadcast over tokens) OR (B,T) per-token noise.
        t_embed = self.time_mlp(t)              # (B,D) or (B,T,D)
        t_embed = self.time_proj(t_embed)       # (B,hidden) or (B,T,hidden)
        per_token = (t_embed.dim() == 3)        # per-token FiLM vs broadcast

        # [new 2026-09-22 / D261] 시작 pose query 를 시퀀스 뒤에 1개 붙인다 (T -> T+1).
        # pos_emb 는 안 더한다 — 이 토큰은 궤적의 t번째가 아니라 별도 슬롯이고, 자리를 구분하는
        # 건 `start_query` 파라미터 자체다. `start_pose_dim==0` 이면 이 블록이 통째로 no-op.
        has_start = self.start_pose_dim > 0
        if has_start:
            q = self.start_query.to(h.dtype).expand(B, -1, -1)
            if self.start_in is not None and start_pose is not None and self.training:
                # teacher forcing. drop 은 **샘플 단위** — 남는 쪽이 추론 경로(query 단독)와
                # 비트 동일해야 train/test 불일치가 안 생긴다.
                sp = start_pose.to(h.dtype)
                if self.start_pose_noise > 0:
                    sp = sp + self.start_pose_noise * torch.randn_like(sp)
                keep = (torch.rand(B, 1, 1, device=device) < self.start_pose_tf_p).to(h.dtype)
                q = q + keep * self.start_in(sp).unsqueeze(1)
            h = torch.cat([h, q], dim=1)
            if per_token:
                # 시작 pose 는 frame0 과 같은 noise level 을 쓴다 (궤적의 첫 칸에 붙는 pose).
                t_embed = torch.cat([t_embed, t_embed[:, :1]], dim=1)

        text_tok = self.text_proj(self.text_ln(text_emb))
        text_tok = text_tok + positional_encoding(text_tok.shape[-2], text_tok.shape[-1], device=device).unsqueeze(0).expand(B, -1, -1)

        if has_geo_latent:
            geo_tok = self.geo_proj(self._lift_geo_cam(geo_emb))
            if self.geo_pe:     # [D262] srccam: 시간순 토큰이라 순서가 정보다
                geo_tok = geo_tok + positional_encoding(
                    geo_tok.shape[-2], geo_tok.shape[-1], device=device).unsqueeze(0).expand(B, -1, -1)
            geo_tok = geo_tok * geo_mask.unsqueeze(-1)
            geo_mask_ca = geo_mask
            if getattr(self, 'scene_points_cond', False) and video_points is not None:
                Bp, Fp, Pp, _ = video_points.shape
                xyz = video_points.to(geo_tok.dtype)
                fr = torch.cat([fn(xyz * (2.0 ** i)) for i in range(self.scene_nf) for fn in (torch.sin, torch.cos)], -1)
                st = self.scene_pt_mlp(torch.cat([xyz, fr], -1)) + self.scene_cell_emb[:Pp].to(geo_tok.dtype)      # (B,F,P,H)
                st = st + positional_encoding(Fp, st.shape[-1], device=device).to(geo_tok.dtype)[None, :, None, :]
                sv = (video_points_valid if video_points_valid is not None else torch.ones(Bp, Fp, Pp, dtype=torch.bool, device=device))
                st = st.reshape(Bp, Fp * Pp, -1) * sv.reshape(Bp, -1, 1).to(geo_tok.dtype)
                geo_tok = torch.cat([geo_tok, st], 1)
                geo_mask_ca = torch.cat([geo_mask.bool(), sv.reshape(Bp, -1)], 1)   # readout 쪽 geo_mask 는 원본 유지

        if has_video:
            if _vid_built is not None:                    # [R253] 위에서 이미 만들었다
                video_tok, video_kpm = _vid_built[0], _vid_built[1]
            else:
                video_tok, video_kpm = self._build_video_tok(
                    video_emb, video_mask, video_text_emb, video_text_mask)
            # [new 2026-09-15] readout 을 거친 요약이 아래 층들의 key/value 가 된다. 요약
            # 토큰은 전부 유효하므로 padding mask 는 여기서 사라진다. AR 경로(`forward_ar`)엔
            # 안 걸어 두었다 — video_latent_dim>0 은 표준 diffusion 경로 전용이라 학습
            # 진입점에서 이미 assert 로 막혀 있다 (train_latent_cam_dm.py).
            if self.readout is not None:
                if _vid_built is not None:
                    _rd = _vid_built[2]
                else:
                    _gx = self._readout_geo_tok(geo_emb, geo_mask, B, device)
                    _rd, self.readout_aux_pred = self.readout(video_tok, video_kpm, video_points, video_points_valid,
                                                              extra=_gx[0], extra_kpm=_gx[1])
                if self.peav_readout_mode == 'append':      # [R81] 원 토큰 + 요약 49 토큰
                    if video_kpm is not None:
                        video_kpm = torch.cat([video_kpm, video_kpm.new_zeros(_rd.shape[:2])], dim=1)
                    video_tok = torch.cat([video_tok, _rd], dim=1)
                else:                                        # 'replace' (기존)
                    video_tok, video_kpm = _rd, None

        for _li, (norm1, self_attn, text_cross_attn, mlp1, norm2, geo_cross_attn, mlp2) in enumerate(self.layers):

            scale1, shift1 = self.mod1(t_embed).chunk(2, dim=-1)
            if not per_token:                          # (B,D)->(B,1,D) broadcast (legacy)
                scale1 = scale1.unsqueeze(1)
                shift1 = shift1.unsqueeze(1)           # per-token: (B,T,D) element-wise

            h = norm1(h)
            h = h * (1 + scale1) + shift1

            h = self_attn(h)
            h = text_cross_attn(h, text_tok, key_padding_mask=~text_mask)
            h = mlp1(h) + h

            # ── video CA: text CA 다음, geo CA 앞 (사용자 지정 순서) ──────────────────
            if has_video:
                vnorm, video_cross_attn, vmlp = self.video_layers[_li]
                scale3, shift3 = self.mod3(t_embed).chunk(2, dim=-1)
                if not per_token:
                    scale3 = scale3.unsqueeze(1)
                    shift3 = shift3.unsqueeze(1)
                v = vnorm(h)
                v = v * (1 + scale3) + shift3
                v = video_cross_attn(v, video_tok, key_padding_mask=video_kpm)
                v = vmlp(v) + v
                # gate=0 초기화 → 학습 시작 시점에 이 스트림은 no-op 이고 잔차가 안 깎인다.
                h = (h + self.video_gate[_li] * v) if self.video_gate is not None else v

            if subj_tok is not None and self.subj_layers is not None:                    # [R379] subject 점 토큰 CA (0 초기화 gate)
                snorm, subj_ca, smlp = self.subj_layers[_li]
                sx = subj_ca(snorm(h), subj_tok, key_padding_mask=subj_kpm)
                h = h + self.subj_gate[_li] * (smlp(sx) + sx)

            if occ_tok is not None:                                                       # [R425] 점유 격자 CA (0 초기화 gate)
                onorm, occ_ca, omlp = self.occ_layers[_li]
                ox = occ_ca(onorm(h), occ_tok.to(h.dtype))
                h = h + self.occ_gate[_li] * (omlp(ox) + ox)

            if dv_tok is not None:                                                        # [R482] depth 영상 CA (0 초기화 gate)
                dnorm, dv_ca, dmlp = self.dv_layers[_li]
                dx = dv_ca(dnorm(h), dv_tok.to(h.dtype))
                h = h + self.dv_gate[_li] * (dmlp(dx) + dx)

            if pc_tok is not None:                                                        # [R684] 4D 점 CA (0 초기화 gate)
                pnorm, pc_ca, pmlp = self.pc_layers[_li]
                px = pc_ca(pnorm(h), pc_tok.to(h.dtype), key_padding_mask=pc_kpm)
                h = h + self.pc_gate[_li] * (pmlp(px) + px)

            if tx_tok is not None:                                                        # [R577] track·box CA (0 초기화 gate)
                tnorm, tx_ca, tmlp = self.tx_layers[_li]
                tx_ = tx_ca(tnorm(h), tx_tok.to(h.dtype))
                h = h + self.tx_gate[_li] * (tmlp(tx_) + tx_)

            if has_geo_latent:
                scale2, shift2 = self.mod2(t_embed).chunk(2, dim=-1)
                if not per_token:
                    scale2 = scale2.unsqueeze(1)  # (B,1,D)
                    shift2 = shift2.unsqueeze(1)

                h = norm2(h)
                h = h * (1 + scale2) + shift2

                h = geo_cross_attn(h, geo_tok, key_padding_mask=~geo_mask_ca)
                h = mlp2(h) + h

            if self.training is False:
                if self.text_cross_attn_weight is None:
                    self.text_cross_attn_weight = text_cross_attn.attn_weight
                    if has_geo_latent:
                        self.geo_cross_attn_weight = geo_cross_attn.attn_weight
                    if has_video:
                        self.video_cross_attn_weight = video_cross_attn.attn_weight
                else:
                    self.text_cross_attn_weight += text_cross_attn.attn_weight
                    if has_geo_latent:
                        self.geo_cross_attn_weight += geo_cross_attn.attn_weight
                    if has_video:
                        self.video_cross_attn_weight += video_cross_attn.attn_weight


        if self.training is False:
            self.text_cross_attn_weight /= len(self.layers)
            if has_geo_latent:
                self.geo_cross_attn_weight /= len(self.layers)
            if has_video:
                self.video_cross_attn_weight /= len(self.layers)

        # [new 2026-09-22 / D261] 시작 pose 예측을 stash 하고 시퀀스를 원래 길이로 되돌린다.
        # 반환 타입이 안 바뀌어야 샘플러/계측 호출이 그대로 돈다 (readout_aux_pred 와 같은 방식).
        if has_start:
            self.start_pred = self.start_out(h[:, T:T + 1, :]).squeeze(1)   # (B, 9)
        h = h[:, :T, :]
        return self.out(h)# (B, T, 9)

    def forward_ar(self, x_t, t, text_emb, text_mask, geo_emb=None, geo_mask=None, history=None,
                   video_emb=None, video_mask=None, video_text_emb=None, video_text_mask=None):
        """Chunk-wise AR: denoise the current chunk x_t (B, Cc, cam_dim) conditioned on
        past CLEAN latents `history` (B, Ph, cam_dim) via CAUSAL self-attention over the
        concatenated sequence [history | current], plus text/geo cross-attn. Diffusion
        time modulation is applied to the current-chunk positions only (history is clean).
        Returns the predicted noise for the CURRENT chunk only (B, Cc, cam_dim)."""
        B, Cc, _ = x_t.shape
        device = x_t.device
        if history is not None and history.shape[1] > 0:
            seq = torch.cat([history, x_t], dim=1)          # (B, Ph+Cc, cam_dim)
            n_hist = history.shape[1]
        else:
            seq = x_t
            n_hist = 0
        L = seq.shape[1]

        h = self.cam_in(seq)
        h = h + positional_encoding(L, h.shape[-1], device=device).unsqueeze(0).expand(B, -1, -1)

        t_embed = self.time_proj(self.time_mlp(t))
        text_tok = self.text_proj(self.text_ln(text_emb))
        text_tok = text_tok + positional_encoding(text_tok.shape[-2], text_tok.shape[-1], device=device).unsqueeze(0).expand(B, -1, -1)

        has_geo_latent = geo_emb is not None
        if has_geo_latent:
            geo_tok = self.geo_proj(self._lift_geo_cam(geo_emb)) * geo_mask.unsqueeze(-1)

        has_video = (self.video_latent_dim > 0) and (video_emb is not None)
        if has_video:
            video_tok, video_kpm = self._build_video_tok(
                video_emb, video_mask, video_text_emb, video_text_mask)

        # causal self-attn mask: position i attends to positions <= i
        causal = torch.triu(torch.full((L, L), float("-inf"), device=device), diagonal=1)
        # time modulation applies to current chunk positions only (history is clean)
        mod_pos = torch.zeros(1, L, 1, device=device)
        mod_pos[:, n_hist:, :] = 1.0

        for _li, (norm1, self_attn, text_cross_attn, mlp1, norm2, geo_cross_attn, mlp2) in enumerate(self.layers):
            s1, sh1 = self.mod1(t_embed).chunk(2, dim=-1)
            s1 = s1.unsqueeze(1); sh1 = sh1.unsqueeze(1)
            h = norm1(h)
            h = h * (1 + s1 * mod_pos) + sh1 * mod_pos
            h = self_attn(h, attn_mask=causal)
            h = text_cross_attn(h, text_tok, key_padding_mask=~text_mask)
            h = mlp1(h) + h
            if has_video:
                vnorm, video_cross_attn, vmlp = self.video_layers[_li]
                s3, sh3 = self.mod3(t_embed).chunk(2, dim=-1)
                s3 = s3.unsqueeze(1); sh3 = sh3.unsqueeze(1)
                v = vnorm(h)
                v = v * (1 + s3 * mod_pos) + sh3 * mod_pos
                v = video_cross_attn(v, video_tok, key_padding_mask=video_kpm)
                v = vmlp(v) + v
                h = (h + self.video_gate[_li] * v) if self.video_gate is not None else v
            if has_geo_latent:
                s2, sh2 = self.mod2(t_embed).chunk(2, dim=-1)
                s2 = s2.unsqueeze(1); sh2 = sh2.unsqueeze(1)
                h = norm2(h)
                h = h * (1 + s2 * mod_pos) + sh2 * mod_pos
                h = geo_cross_attn(h, geo_tok, key_padding_mask=~geo_mask)
                h = mlp2(h) + h

        return self.out(h[:, n_hist:])                      # current chunk only

def get_model():
    model = CameraDiffusionModel()
    return model