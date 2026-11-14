"""(R945) 이 코드가 답하는 질문: GenDoP (LMM) 의 RGB-D 조건을 첫 프레임 CLIP 257 토큰 대신 '49 프레임 CLIP 8×8 캐시 → 프레임별 학습 query 4 개 요약' (우리 모델이 Molmo2 를 쓰는 방식) 으로 바꾸려면?
- 캐시 (camera_generation/pipelines/r945/cache_clip.py): <CACHE>/<video>.npz rgb·depth (49,64,1280) f16.
- QPool: 프레임마다 query Q 개가 그 프레임 64 패치에 cross-attn → (B, 49·Q, 1280). 이후 GenDoP 의 proj_cond_image / proj_cond_depth (1280→hidden) · norm_cond 를 그대로 탄다.
- prefix = text 77 + rgb 49·Q + depth 49·Q (Q=4 → 469; --num_cond_tokens 를 이 값으로). CLIP image/depth encoder 는 캐시로 대체돼 모델에서 뺀다.
GenDoP 원본 파일은 안 건드린다 — patch(model) 이 encode_cond 를 바꾸고, wrap(dataset) 이 rgb/depth 자리에 캐시를 넣는다.
[R996] env R945_T (프레임 수, 기본 49) · R945_Q (프레임당 query, 기본 4) 로 분기. dense 판 = R945_T=13 R945_Q=16 + R945_CLIP_CACHE=.../clip16x16_f13_r996
(캐시 (13,256,1280)) → prefix 77 + 2·13·16 = 493. 미지정 = 예전 (49, 4, 469) 그대로."""
import os, types, numpy as np, torch, torch.nn as nn
CACHE = os.environ.get("R945_CLIP_CACHE", "/data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm/clip8x8_r945"); Q = int(os.environ.get("R945_Q", "4")); T = int(os.environ.get("R945_T", "49"))   # [R996] T·Q env, 미지정 = 49·4 그대로 · [11-12 sota-gaps] env 로 다른 캐시 폴더 (ReCamMaster·CamxTime), 미지정 = 예전 그대로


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
            z = np.load(f"{CACHE}/{v}.npz"); a = z["rgb"]; assert a.shape[0] == T, (v, a.shape, T); r["rgb"] = a.astype(np.float32); r["depth"] = z["depth"].astype(np.float32)
            return r
    ds.__class__ = _W
    return ds
