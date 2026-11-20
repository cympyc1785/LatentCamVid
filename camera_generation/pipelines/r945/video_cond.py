"""(R945) 이 코드가 답하는 질문: GenDoP (LMM) 의 RGB-D 조건을 첫 프레임 CLIP 257 토큰 대신 '49 프레임 CLIP 8×8 캐시 → 프레임별 학습 query 4 개 요약' (우리 모델이 Molmo2 를 쓰는 방식) 으로 바꾸려면?
- 캐시 (camera_generation/pipelines/r945/cache_clip.py): <CACHE>/<video>.npz rgb·depth (49,64,1280) f16.
- QPool: 프레임마다 query Q 개가 그 프레임 64 패치에 cross-attn → (B, 49·Q, 1280). 이후 GenDoP 의 proj_cond_image / proj_cond_depth (1280→hidden) · norm_cond 를 그대로 탄다.
- prefix = text 77 + rgb 49·Q + depth 49·Q (Q=4 → 469; --num_cond_tokens 를 이 값으로). CLIP image/depth encoder 는 캐시로 대체돼 모델에서 뺀다.
GenDoP 원본 파일은 안 건드린다 — patch(model) 이 encode_cond 를 바꾸고, wrap(dataset) 이 rgb/depth 자리에 캐시를 넣는다.
[R996] env R945_T (프레임 수, 기본 49) · R945_Q (프레임당 query, 기본 4) 로 분기. dense 판 = R945_T=13 R945_Q=16 + R945_CLIP_CACHE=.../clip16x16_f13_r996
(캐시 (13,256,1280)) → prefix 77 + 2·13·16 = 493. 미지정 = 예전 (49, 4, 469) 그대로."""
import os, types, numpy as np, torch, torch.nn as nn
CACHE = os.environ.get("R945_CLIP_CACHE", "/data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm/clip8x8_r945"); Q = int(os.environ.get("R945_Q", "4")); T = int(os.environ.get("R945_T", "49"))   # [R996] T·Q env, 미지정 = 49·4 그대로 · [11-12 sota-gaps] env 로 다른 캐시 폴더 (ReCamMaster·CamxTime), 미지정 = 예전 그대로
# [R1032] env R1032_E2E=1 → CLIP (image·depth encoder, GenDoP 와 같은 laion ViT-H/14) 를 모델에 남기고 같이 학습: 캐시 특징 대신 프레임 입력 (tmp/r1032/frame_cache.py,
#   <FRAMES>/<v>.npz rgb (T,224,224,3) u8 · depth (T,224,224) f16) 을 받아 encoder → 패치 16×16 → 2×2 평균 = 64 토큰 (캐시와 같은 풀링) → QPool. 미지정 = 예전 캐시 경로 그대로.
E2E = os.environ.get("R1032_E2E", "0") == "1"; FRAMES = os.environ.get("R1032_FRAMES", "/data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm/frames224_f13_r1032")
GCKPT = os.environ.get("R1032_GCKPT", "1") == "1"   # gradient checkpointing (학습 결과 불변, 메모리만)


class QPool(nn.Module):
    def __init__(self, dim=1280, q=Q, heads=8):
        super().__init__()
        self.q = nn.Parameter(torch.randn(q, dim) * 0.02); self.ln_in = nn.LayerNorm(dim); self.attn = nn.MultiheadAttention(dim, heads, batch_first=True); self.ln_out = nn.LayerNorm(dim)

    def forward(self, x):                                    # (B,T,P,D) → (B,T·q,D)
        B, T, P, D = x.shape; kv = self.ln_in(x.reshape(B * T, P, D)); q = self.q[None].expand(B * T, -1, -1).to(kv.dtype)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return self.ln_out(out + q).reshape(B, T * self.q.shape[0], D)


def patch(model):
    assert model.opt.cond_mode == "depth+image+text" and model.opt.num_cond_tokens == 77 + 2 * T * Q, (model.opt.num_cond_tokens, T, Q)
    if E2E:   # [R1032] encoder 유지 (freeze_encoder 는 GenDoP 기본 False = 전체 학습)
        if GCKPT:
            model.image_encoder.gradient_checkpointing_enable(); model.depth_encoder.gradient_checkpointing_enable()
        model.vpool_rgb, model.vpool_dep = QPool(), QPool()
        MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1); STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

        def _enc(enc, x):                                  # (B,T,3,224,224) → (B,T,64,1280)
            B, Tn = x.shape[:2]; h = enc(x.reshape(B * Tn, *x.shape[2:])).last_hidden_state[:, 1:]
            h = h.reshape(B * Tn, 16, 16, -1).permute(0, 3, 1, 2)
            return torch.nn.functional.avg_pool2d(h, 2).flatten(2).permute(0, 2, 1).reshape(B, Tn, 64, -1)

        def encode_cond_e2e(self, conds):
            texts, rgb, dep = conds                           # rgb (B,T,224,224,3) 0~255 · dep (B,T,224,224) exr 값
            grad = torch.no_grad if (self.opt.freeze_encoder or not torch.is_grad_enabled()) else torch.enable_grad   # val (no_grad) 에서 enable_grad 로 그래프를 만들면 OOM (smoke 11-17)
            dev = self.text_encoder.device
            with grad():
                inputs = self.tokenizer(texts, padding="max_length", truncation=True, max_length=self.tokenizer.model_max_length, return_tensors="pt").to(device=dev)
                t = self.text_encoder(**inputs).last_hidden_state
                x = (rgb.to(dev).permute(0, 1, 4, 2, 3) / 255.0 - MEAN.to(dev)[None]) / STD.to(dev)[None]
                d = dep.to(dev)[:, :, None].repeat(1, 1, 3, 1, 1)
                fi = _enc(self.image_encoder, x.to(self.image_encoder.dtype)); fd = _enc(self.depth_encoder, d.to(self.depth_encoder.dtype))
            dt = self.proj_cond_image.weight.dtype
            ci = self.proj_cond_image(self.vpool_rgb(fi.to(dt))); cd = self.proj_cond_depth(self.vpool_dep(fd.to(dt)))
            return {"cond_embeds": self.norm_cond(torch.cat((self.proj_cond_text(t), ci, cd), dim=1))}
        model.encode_cond = types.MethodType(encode_cond_e2e, model)
        return model
    del model.image_encoder, model.depth_encoder
    model.vpool_rgb, model.vpool_dep = QPool(), QPool()

    def encode_cond(self, conds):
        texts, rgb, dep = conds                               # rgb·dep = 캐시 특징 (B,T,P,1280) — 기본 (B,49,64,1280), R996 dense (B,13,256,1280)
        grad = torch.no_grad if self.opt.freeze_encoder else torch.enable_grad
        with grad():
            inputs = self.tokenizer(texts, padding="max_length", truncation=True, max_length=self.tokenizer.model_max_length, return_tensors="pt").to(device=self.text_encoder.device)
            t = self.text_encoder(**inputs).last_hidden_state
        dt = self.proj_cond_image.weight.dtype
        ci = self.proj_cond_image(self.vpool_rgb(rgb.to(dt))); cd = self.proj_cond_depth(self.vpool_dep(dep.to(dt)))
        return {"cond_embeds": self.norm_cond(torch.cat((self.proj_cond_text(t), ci, cd), dim=1))}
    model.encode_cond = types.MethodType(encode_cond, model)
    return model


def wrap(ds):
    """ShotTrajDataset.__getitem__ 결과의 rgb/depth 를 영상 캐시로 바꾼다 (basedir = .../<video>/<k>)."""
    orig = ds.__class__.__getitem__

    class _W(ds.__class__):
        def __getitem__(self, idx):
            r = orig(self, idx); v = os.path.basename(os.path.dirname(r["path"]))
            if E2E:   # [R1032] CLIP 입력 프레임 (u8 rgb · f16 depth)
                z = np.load(f"{FRAMES}/{v}.npz"); assert z["rgb"].shape[0] == T, (v, z["rgb"].shape, T)
                r["rgb"] = z["rgb"]; r["depth"] = z["depth"].astype(np.float32)
                return r
            z = np.load(f"{CACHE}/{v}.npz"); a = z["rgb"]; assert a.shape[0] == T, (v, a.shape, T); r["rgb"] = a.astype(np.float32); r["depth"] = z["depth"].astype(np.float32)
            return r
    ds.__class__ = _W
    return ds
