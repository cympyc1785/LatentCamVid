"""Full held-out-split inference + CLaTr/caption evaluation for a FINISHED run.

Why this exists: train_latent_cam_dm.run_validation only ever walks cfg.val_max_batches (=20)
x batch_size (=8) = 160 of the ~4k held-out segments, so every wandb val point is a 160-sample
estimate and epoch-to-epoch swings of ~1 sd swamp most arm-vs-arm gaps. This replays the SAME
validation path over the WHOLE held-out split, once, for a given checkpoint.

Config: taken from the RUN'S OWN saved results/<run>/config.yaml (train_latent_cam_dm.py:239
dumps the fully resolved config), layered on top of the CURRENT conf/config.yaml defaults so
keys added after the run still resolve. That matters here: the three finished geo runs were all
trained with vae_latent_scale 0.96032625, which conf/experiment/geo_worldtraj.yaml no longer
carries -- reading the live experiment yaml would silently evaluate with 0.47637.

Split: base.Trainer._make_batch_generator() is reused verbatim, so the random_split(seed=42,
train_frac) held-out set is bit-identical to the one the run validated on -- this is a superset
of the 160 segments wandb saw, not a different set.

The sampling / decode / out_to_trajectory / json-dump / CLaTr-subprocess chain is
train_latent_cam_dm's helpers imported directly (module-global `cfg` rebound), not a copy, so
the two cannot drift.

Usage (from anywhere; the script chdir's to main/ because the CLaTr subprocesses are launched
with cwd-relative paths):
  python scripts/eval_testset.py --run results/20260731_001511_dl3dv_geo_worldtraj
  python scripts/eval_testset.py --run <dir> --ckpt last.pth --gpu 3 --max-batches 3   # smoke

Output: eval_my/<run>__<ckpt>/ with config.yaml (what was actually used),
eval_meta.json, test/ (per-sample caption + ref/pred transforms = the inputs), seq/ token/
(CLaTr text feats), preds.npy, metrics.json, preds_scores.csv, losses.json.
"""
import argparse
import contextlib
import datetime
import glob
import json
import os
import os.path as osp
import sys
import time

REPO = osp.abspath(osp.join(osp.dirname(__file__), '..'))
EVAL_ROOT = 'eval_my'     # 2026-08-02: was results/testset_eval; --out still overrides
MAIN = osp.join(REPO, 'main')
sys.path.insert(0, MAIN)
sys.path.insert(0, REPO)
sys.path.insert(0, osp.join(REPO, 'data'))

# Legacy config keys -> their current names. The value is carried over as-is; a run whose saved
# config predates a rename would otherwise fall back to the CURRENT default and change behaviour.
RENAMED = {'geo_anchor_first_frame': 'geo_cover_centered_at_s'}


def build_cfg(run_dir, overrides):
    """Current conf/config.yaml defaults <- run's saved config.yaml <- CLI overrides."""
    from omegaconf import OmegaConf
    from hydra_cfg import load_cfg, _finalize_dict
    import torch
    cfg, cfg_dict = load_cfg('config', overrides=[])          # base defaults only
    saved = OmegaConf.to_container(OmegaConf.load(osp.join(run_dir, 'config.yaml')), resolve=True)
    d = dict(cfg_dict)
    unknown = []
    for k, v in saved.items():
        k = RENAMED.get(k, k)
        if k not in d:
            unknown.append(k)
        d[k] = v
    if unknown:
        print(f"[cfg] keys in the saved config that no longer exist in conf/config.yaml: {unknown}")
    missing = [k for k in cfg_dict if k not in saved and RENAMED.get(k, k) not in saved]
    if missing:
        print(f"[cfg] keys added AFTER this run (kept at current defaults): {sorted(missing)}")
    d.update(overrides)
    _finalize_dict(d)
    ns = dict(d)
    ns['t5_dtype'] = getattr(torch, d['t5_dtype']) if isinstance(d['t5_dtype'], str) else d['t5_dtype']
    from types import SimpleNamespace
    return SimpleNamespace(**ns), d


class Phases:
    """`--timing` 전용 단계별 누적기. off 면 `with t('x')` 가 아무것도 안 한다.

    GPU 호출은 비동기라 sync 없이 재면 앞 단계 시간이 뒤 단계로 밀려 들어간다(= prefill 이
    공짜로 보이고 decode 가 전부 먹는다). 그래서 on 일 때만 구간 양끝에 synchronize 를 넣는다.
    """

    def __init__(self, enabled):
        self.on = bool(enabled)
        self.acc = {}
        self.order = []
        self.batches = 0

    @contextlib.contextmanager
    def __call__(self, key):
        if not self.on:
            yield
            return
        import torch
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            if key not in self.acc:
                self.order.append(key)
            self.acc[key] = self.acc.get(key, 0.0) + (time.time() - t0)

    def add(self, key, sec):
        if not self.on:
            return
        if key not in self.acc:
            self.order.append(key)
        self.acc[key] = self.acc.get(key, 0.0) + float(sec)

    def reset(self):
        """워밍업 배치를 버린다 — 첫 배치는 cudnn autotune·페이지 캐시 때문에 몇 배 비싸다."""
        self.acc, self.order, self.batches = {}, [], 0


def main():
    _pt_t_main = time.perf_counter()   # [timing-bench] LCV_PURE_TIMING 용 (끄면 안 쓰인다)
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='results/<run_dir> (must contain config.yaml + ckpts/)')
    ap.add_argument('--ckpt', default='best.pth', help='file under <run>/ckpts (best.pth | last.pth)')
    ap.add_argument('--gpu', default=None, help='CUDA_VISIBLE_DEVICES (set before torch import)')
    ap.add_argument('--out', default=None, help='output dir (default eval_my/<run>__<ckpt>)')
    ap.add_argument('--batch-size', type=int, default=None,
                    help='override eval batch size. NOTE: sample() draws randn(B,...) so a '
                         'different B = a different noise stream = different (equally valid) samples.')
    ap.add_argument('--max-batches', type=int, default=None, help='cap #batches (smoke test only)')
    ap.add_argument('--skip-clatr', action='store_true', help='dump jsons + losses, skip the metric subprocesses')
    # [new 2026-08-03] arbitrary config override, mainly for train_seg_list / test_seg_list.
    # The 07-30~07-31 runs saved seg_list null, so _make_batch_generator falls back to
    # random_split on TODAY's pool (39817) -- a different partition than the 39830 those runs
    # actually split, and 89.48% of it was their own TRAIN. Pinning
    # latentcam_{train,test}_seg_list_c4d2k5y4.txt restores their real held-out set.
    # Value is parsed as YAML so null / true / 3 / 0.5 keep their types.
    ap.add_argument('--set', dest='sets', action='append', default=[], metavar='KEY=VALUE',
                    help='override any config key (repeatable), e.g. --set test_seg_list=/path/x.txt')
    # [new 2026-08-09] sample() 의 x_T ~ N(0,I) 를 **배치마다 (seed + step)** 으로 시드한
    # 전용 CPU generator 에서 뽑는다. 기본값 cfg.random_seed(=42) 라 아무것도 안 주면 그냥
    # 고정 시드로 돌아간다.
    # 왜: loss_traj 는 segment 당 표본 **1개**와 GT 의 MSE 라 가중치가 같아도 노이즈 추첨만
    # 바뀌면 값이 흔들린다. 실측(da3_7k_da3pose last.pth, 3857 seg, seed 42 vs 7):
    #   loss_traj 0.09225494 vs 0.09239452 -> 폭 0.00014
    # 1K testset 의 withs vs nos 격차는 0.00018 (n=601, 노이즈는 sqrt(3857/601)=2.5 배라
    # ~0.00035) 이었으니 그 비교는 노이즈 아래였다. 시드를 고정하면 arm 끼리 segment 별로
    # **같은 노이즈**를 쓰는 짝지은 비교(common random numbers)가 되어 이 하한이 더 내려간다.
    # 전역 manual_seed 만으로는 부족하다 — arm 마다 RNG 소비 패턴이 달라 수열이 어긋난다.
    # -1 을 주면 배치별 generator 를 끄고 예전처럼 전역 RNG 를 쓴다 (과거 결과 재현용).
    # held-out 집합은 base.Trainer 가 별도 torch.Generator(cfg.random_seed) 또는
    # test_seg_list 파일 순서(shuffle=False)로 만들므로 이 값과 무관하게 그대로다.
    ap.add_argument('--sample-seed', type=int, default=None,
                    help='per-batch seed for sample()의 x_T (default: cfg.random_seed, -1=legacy 전역 RNG)')
    # [R867 11-07] 시드 여러 개를 모델 한 번 올려서 연속으로 (seed 파밍). --out 에 {seed} 를 넣으면 시드마다 그 폴더에 쓴다.
    # 이미 test_valid.txt 가 있는 시드는 건너뛴다. 안 주면 예전 단일 --sample-seed 그대로.
    ap.add_argument('--sample-seeds', default=None,
                    help="쉼표 구분 시드 목록 (예 42,1,2). --out 에 '{seed}' 필수")
    # [new 2026-08-28] target_track arm 을 **track 없이** 돌린다 (cond = 전 채널 0 = 학습 때
    # target_track_dropout 이 남겨 둔 null 조건). 같은 ckpt 로 이 플래그만 켜고 끄면
    # "track 조건이 실제로 얼마나 기여하나"가 짝지은 비교로 나온다. target_track_dim=0 인
    # arm 에서는 조건 자체가 없으므로 no-op (경고만 찍는다).
    # [R382] subject 점 조건 민감도: drop = subject_pts 를 안 넣음 (모델이 0/null) · shuffle = 배치 안에서 다른 표본의 점으로 바꿔치기
    ap.add_argument('--subject-pts-probe', default=None, choices=['drop', 'shuffle'])
    # [R392] subject_box_cond 의 3D OBB 9 채널 (track 조건 맨 뒤) 만 0 으로 — box 없이 (track3d 는 그대로) 추론
    ap.add_argument('--drop-box', action='store_true')
    # [R929] geometry 토큰 (dense depth+srccam) 을 학습 dropout 과 같은 null 로 — mmdit_v2 의 force_drop_dv
    ap.add_argument('--drop-geo', action='store_true')
    # [R932] x_T 를 표본별 (seed, 이름) 로 — 같은 표본은 배치 구성·subset 과 무관하게 같은 노이즈. 기본 꺼짐 = 배치별 (seed+step) 예전 그대로
    ap.add_argument('--noise-per-entry', action='store_true')
    ap.add_argument('--drop-track', action='store_true',
                    help='target_track 조건을 null(전 채널 0)로 강제 — track 없이 추론')
    # [new 2026-09-05] video CA(D124 molmo2) 계측. 배치마다 프로브 forward 3회가 더 붙으므로
    # 기본 off — 켜지 않으면 기존 run 의 동작·속도가 그대로다. video_latent_dim=0 인 arm 은
    # 프로브가 빈 리스트를 돌려주므로 켜도 no-op.
    ap.add_argument('--probe-video-ca', action='store_true',
                    help='추론 1건마다 video CA gate/attention 기여도를 video_ca_probe.jsonl 에 기록')
    ap.add_argument('--probe-timestep', type=int, default=500,
                    help='프로브를 재는 확산 timestep (샘플/arm 간 비교하려면 고정해야 한다)')
    # [new 2026-09-05] video CA 를 끄고 추론한다. --drop-track 의 video 판. 같은 ckpt 로
    # 이 플래그만 켜고 끄면 "video 스트림이 최종 궤적을 얼마나 바꾸나"가 짝지은 비교로 나온다.
    # [R91] start pose head 가 있는 run: 예측 궤적을 예측 첫 카메라 위에 놓는다 (기본 off = GT 첫 카메라, 기존 동작)
    # [R297] readout soft-argmax 가중치·3D 예측·GT track 을 <out>/readout_dump.npz 로 (기본 off).
    ap.add_argument('--dump-readout', action='store_true', default=False)
    # [R889 B3] 최종 latent (sample() 반환값, vae_latent_scale 곱하기 전) · E0 · avg_scale 을 <out>/latent_dump.npz 로 (기본 off = 예전 그대로).
    #   decode(z·vae_latent_scale) → out_to_trajectory(·, avg_scale, E0) 로 *_transforms_pred.json 을 그대로 재현할 수 있다 (pred_start 없을 때).
    ap.add_argument('--dump-latent', action='store_true', default=False)
    ap.add_argument('--pred_start', action='store_true', default=False)
    # [R102] GT latent 에 t 수준 노이즈를 얹어 거기서부터 denoise (SDEdit). 기본 None = 순수 노이즈 x_T.
    ap.add_argument('--init_gt_t', type=int, default=None)
    ap.add_argument('--drop-video', action='store_true',
                    help='video CA 조건을 빼고 추론 (video_latent_dim=0 arm 과 같은 forward 경로)')
    # [new 2026-09-22] sampling_sec 를 prefill / decode / post 로 쪼갠다. 이 모델은 LLM 이
    # 아니라 DDIM 확산 샘플러(is_ar=false)라 KV 캐시식 prefill/decode 가 없다. 대응되는 경계는
    #   prefill = 배치당 **1회**만 돌고 50 스텝 내내 재사용되는 조건 인코딩(T5 / geo / video / track)
    #   decode  = cfg.diffusion_inference_step 회 도는 denoising 루프 + VAE decode
    # 기본 off. 켜면 phase 마다 cuda.synchronize 가 끼므로 **총 시간이 늘어난다** — 이 모드의
    # 절대 sampling_sec 를 평상시 run 과 비교하면 안 되고, 내부 비율만 읽는다.
    ap.add_argument('--timing', action='store_true',
                    help='단계별 벽시계 분해를 timing.json 에 기록 (cuda.synchronize 삽입)')
    ap.add_argument('--timing-warmup', type=int, default=1,
                    help='집계에서 버릴 앞 배치 수 (첫 배치는 cudnn/캐시 워밍업이라 과대)')
    args = ap.parse_args()

    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    run_dir = args.run if osp.isabs(args.run) else osp.join(REPO, args.run)
    run_dir = osp.normpath(run_dir)
    if not osp.isdir(run_dir):   # [12-02] 프로젝트 이전 뒤: results/<run> 이 없으면 CineSync/_weights/<group>/<run> (run 이름만 같으면 됨)
        sys.path.insert(0, osp.join(REPO, '..', 'dataset', 'cinesync')); import cs_paths
        hit = sorted(glob.glob(osp.join(cs_paths.WEIGHTS, '*', osp.basename(run_dir))))
        if hit:
            print(f"[eval] run -> {hit[0]}"); run_dir = hit[0]
    ckpt_path = osp.join(run_dir, 'ckpts', args.ckpt)
    if not osp.isfile(ckpt_path) and osp.isfile(osp.join(run_dir, args.ckpt)):   # [12-02] _weights 는 ckpts/ 없이 평평하게
        ckpt_path = osp.join(run_dir, args.ckpt)
    for p in (osp.join(run_dir, 'config.yaml'), ckpt_path):
        if not osp.isfile(p):
            raise SystemExit(f"missing: {p}")

    ov = {}
    if args.batch_size:
        ov['batch_size'] = args.batch_size
    if args.sets:
        import yaml as _yaml
        for kv in args.sets:
            if '=' not in kv:
                raise SystemExit(f"--set expects KEY=VALUE, got {kv!r}")
            k, v = kv.split('=', 1)
            ov[k.strip()] = _yaml.safe_load(v)
        print(f"[cfg] --set overrides: { {k: ov[k] for k in ov} }")
    cfg, cfg_dict = build_cfg(run_dir, ov)

    os.chdir(MAIN)      # CLaTr / eval subprocesses are launched with cwd-relative work dirs

    import torch
    import torch.nn.functional as F
    from pathlib import Path
    from tqdm import tqdm

    # Reuse the trainer's own helpers so this eval cannot drift from run_validation.
    # Importing the module composes the BASE config into its module-global `cfg`; we rebind it
    # to the run's config below, before anything reads it.
    import train_latent_cam_dm as T
    T.cfg = cfg
    from base import Trainer
    from models.vae_intr_large import CameraVAE
    from models.t5 import T5EncoderModel
    from models.camera_diffusion_model_latent import CameraDiffusionModel
    from models.geo_encoder import build_geo_encoder
    from utils.data_utils import out_to_trajectory, make_intrinsics, inverse_camera_matrix
    from utils.eval_utils import run_command_in_dir
    from diffusers import DDPMScheduler, DDIMScheduler
    # [new 2026-09-05] --probe-video-ca 전용. 이 import 는 os.chdir(MAIN) 뒤라야 잡힌다.
    from video_ca_probe import video_ca_probe

    # -1 = legacy (전역 RNG). 그 외에는 배치별 generator 를 쓴다. 전역 manual_seed 는 dropout
    # 등 나머지 경로를 위해 어느 쪽이든 그대로 건다.
    _seed = None if args.sample_seed == -1 else (
        cfg.random_seed if args.sample_seed is None else int(args.sample_seed))
    torch.manual_seed(cfg.random_seed if _seed is None else _seed)
    print(f"[seed] sample() x_T: " +
          ("legacy 전역 RNG (--sample-seed -1)" if _seed is None
           else f"배치별 generator seed={_seed}+step (split 은 영향 없음)"))

    # 시드를 tag 에 박는다 — 시드 스윕이 서로를 덮어쓰는 것도 막고, 배치별 generator 로 바꾸기
    # 전(legacy 전역 RNG)에 만들어 둔 eval_my/<run>__<ckpt>/ 를 덮어써서 과거 수치와 조용히
    # 섞이는 것도 막는다.
    tag = f"{osp.basename(run_dir)}__{args.ckpt[:-4]}"
    if _seed is not None:
        tag += f"__seed{_seed}"
    # --drop-track 은 같은 ckpt·같은 시드로 도는 **다른 조건**이라 tag 를 갈라 두지 않으면
    # track 있는 결과를 조용히 덮어쓴다 (시드를 tag 에 박는 것과 같은 이유).
    _track_dim = int(getattr(cfg, 'target_track_dim', 0) or 0)
    _track_dim += 5 if getattr(cfg, 'subject_bbox_cond', False) else 0   # [R243] 2D bbox 조건
    _track_dim += 4 if getattr(cfg, 'subject_uv_cond', False) else 0    # [R332] Molmo2 2D track
    _track_dim += 9 if getattr(cfg, 'subject_box_cond', False) else 0   # [R357] 3D OBB 반축
    if args.drop_track:
        if _track_dim == 0:
            print("[warn] --drop-track 인데 target_track_dim=0 — 이 arm 엔 track 조건이 없다 (no-op)")
        tag += "__notrack"
    if args.subject_pts_probe:                                       # [R382]
        tag += f"__pts{args.subject_pts_probe}"
    if args.noise_per_entry:                                         # [R932]
        tag += "__npe"
    if args.drop_geo:                                                # [R929]
        tag += "__nogeo"
    if args.drop_box:                                                # [R392]
        assert getattr(cfg, 'subject_box_cond', False), "--drop-box 인데 subject_box_cond=false"
        tag += "__nobox"
    _seeds = None
    if args.sample_seeds:                                            # [R867]
        assert args.out and '{seed}' in args.out, "--sample-seeds 는 --out 에 '{seed}' 가 있어야 한다"
        assert args.sample_seed is None, "--sample-seed 와 --sample-seeds 는 같이 못 쓴다"
        _seeds = [int(x) for x in str(args.sample_seeds).split(',') if x.strip()]
        _seed = _seeds[0]
    out_dir = (args.out.format(seed=_seed) if _seeds else args.out) or osp.join(REPO, EVAL_ROOT, tag)
    # 상대경로 --out 은 REPO 기준. os.chdir(MAIN) 이 이미 돌았기 때문에 그냥 abspath 하면
    # main/ 밑으로 떨어진다 (기본값은 REPO 를 붙여서 만드니 영향 없고, --out 을 준 경우만 문제).
    out_dir = out_dir if osp.isabs(out_dir) else osp.join(REPO, out_dir)
    eval_data_dir = osp.join(out_dir, 'test')
    os.makedirs(eval_data_dir, exist_ok=True)
    from hydra_cfg import save_cfg_yaml
    save_cfg_yaml(cfg_dict, osp.join(out_dir, 'config.yaml'))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    traj_len = cfg.num_cam

    sched_kw = dict(num_train_timesteps=cfg.diffusion_max_step, prediction_type=cfg.prediction_type,
                    beta_schedule=cfg.beta_schedule, clip_sample=cfg.clip_sample,
                    set_alpha_to_one=cfg.set_alpha_to_one, steps_offset=cfg.steps_offset,
                    beta_start=cfg.beta_start, beta_end=cfg.beta_end)
    # [R114] zero terminal SNR / trailing spacing — 학습과 같은 스케줄 (기본값이면 인자를 안 넘겨 예전과 같다)
    if bool(getattr(cfg, 'rescale_betas_zero_snr', False)):
        sched_kw['rescale_betas_zero_snr'] = True
    if str(getattr(cfg, 'timestep_spacing', 'leading') or 'leading') != 'leading':
        sched_kw['timestep_spacing'] = str(cfg.timestep_spacing)
    noise_scheduler = (DDPMScheduler(**sched_kw) if cfg.sampling_type == 'ddpm'
                       else DDIMScheduler(**sched_kw))

    trainer = Trainer(cfg=cfg)
    trainer._make_batch_generator(include_train=False)      # same random_split as training
    valid_dataloader = trainer.valid_batch_generator
    n_val = len(trainer.validset_loader)
    print(f"[split] held-out segments: {n_val} (training validated on the first "
          f"{cfg.val_max_batches * cfg.batch_size})")

    geo_encoder = build_geo_encoder(cfg).to(device) if getattr(cfg, 'geo_encoder', None) else None
    if cfg.load_points:
        raise SystemExit('load_points runs are not supported here (no pc_encoder wiring)')
    # [R852 11-07] EVAL_T5_DEVICE=cpu 면 umT5 (약 22 GB) 를 CPU 에 둔다 — 학습 2 개가 올라간 GPU 에서 정성 추론이 OOM 나던 것.
    # 미설정이면 예전 그대로 device.
    t5_device = os.environ.get('EVAL_T5_DEVICE') or device
    text_encoder = T5EncoderModel(
        text_len=cfg.text_len, dtype=cfg.t5_dtype, device=t5_device,
        checkpoint_path=osp.join(cfg.t5_checkpoint_dir, cfg.t5_checkpoint_path),
        tokenizer_path=osp.join(cfg.t5_checkpoint_dir, cfg.t5_tokenizer_path), shard_fn=None)
    # [R893] EVAL_T5_CACHE=1 이면 cfg.text_emb_cache_path (학습이 쓰는 umT5 prefill 캐시) 를 먼저 읽고, 없는 캡션만 위 인코더로.
    #   EVAL_T5_DEVICE=cpu 와 같이 쓰면 GPU 에 umT5 를 안 올린다. 미설정이면 예전 그대로 (라이브 인코더).
    if os.environ.get('EVAL_T5_CACHE') and getattr(cfg, 'text_emb_cache_path', None):
        from models.t5 import CachedT5TextEmbeddings
        text_encoder = CachedT5TextEmbeddings(cfg.text_emb_cache_path, fallback=text_encoder, text_len=cfg.text_len)

    _geo_kw = {}
    if getattr(cfg, 'geo_cam_embed', None):
        # relfirst = 11 per-view dims, plucker = 6 per-patch dims (train_latent_cam_dm.py 와 동일)
        _raw = 6 if cfg.geo_cam_embed == 'plucker' else 11
        _geo_kw = dict(geo_latent_dim=getattr(cfg, 'geo_latent_dim', 768), geo_cam_raw_dim=_raw,
                       geo_cam_embed_dim=getattr(cfg, 'geo_cam_embed_dim', 128))
    # [FIX 2026-09-25, tasks A3] srccam_cond arm (D262/D268/D269) 의 생성자 인자가 없었다.
    # train_latent_cam_dm.py:669-677 과 같은 블록 — 없으면 geo_proj 가 nn.Linear 로 서서
    # `geo_proj.0/2.*` unexpected 로 strict load 가 죽는다. 소스 카메라 토큰은 dataset 이
    # `geo_emb` 로 싣기 때문에 아래 루프의 geo_emb_from_cache 경로를 그대로 탄다.
    # srccam_cond 가 없는 arm 은 이 블록을 안 타므로 기존 호출과 동일.
    if getattr(cfg, 'srccam_cond', None):
        _srd = 54 if str(cfg.srccam_cond) == 'plucker' else 11
        _geo_kw = dict(geo_latent_dim=_srd, geo_in_mlp=True, geo_pe=True)
        print(f"(model) srccam_cond={cfg.srccam_cond}: geo CA = 소스 카메라 토큰 x {_srd}-d")
    # [fix 2026-08-28] target_track arm(cond_dim>0)은 cam_in 이 Linear(cam_dim+4, hidden) 이라
    # cond_dim 을 안 넘기면 strict load 가 shape mismatch 로 죽는다 (b7cc928 이 이 줄을 빼먹었다).
    # target_track_dim=0 이면 cond_dim=0 = 기존 생성자 호출과 동일.
    # [FIX 2026-09-05] video CA arm 의 생성자 인자가 여기 없었다. train_latent_cam_dm.py:521-532
    # 와 같은 블록이다. 없으면 video_layers/video_gate/mod3 등 107 키가 통째로 안 만들어져
    # strict load 가 "Unexpected key(s)" 로 죽는다 (= D124 는 이 스크립트로 평가 자체가 불가였다).
    # video_latent_dim=0 인 arm 은 빈 dict 라 기존 호출과 동일.
    _vid_kw = {}
    _vld = int(getattr(cfg, 'video_latent_dim', 0) or 0)
    if _vld > 0:
        _vtd = int(getattr(cfg, 'video_text_dim', 1024) or 1024) \
            if getattr(cfg, 'video_text_in_stream', False) else 0
        # [new 2026-09-21, D217] video_text_fuse 도 같이 넘긴다 — 'frame_concat' arm 은
        # video_proj 의 in_features 가 2560 이 아니라 5120 이라, 안 넘기면 strict load 가
        # shape mismatch 로 죽는다. 기본 'token' 이면 기존 arm 과 동일.
        _vid_kw = dict(video_latent_dim=_vld, video_text_dim=_vtd,
                       peav_in_ln=bool(getattr(cfg, 'peav_in_ln', True)),
                       video_gate=bool(getattr(cfg, 'video_gate', True)),
                       video_text_fuse=str(getattr(cfg, 'video_text_fuse', 'token') or 'token'))
        print(f"(model) video CA: video_latent_dim={_vld} video_text_dim={_vtd} "
              f"in_ln={_vid_kw['peav_in_ln']} gate={_vid_kw['video_gate']} "
              f"fuse={_vid_kw['video_text_fuse']}")
        # [R81] readout arm (D195 / D292) — 학습 진입점과 같은 kwargs. 안 넘기면 strict load 가
        # readout.* 키에서 죽는다. peav_readout_layers=0 이면 추가 안 함 = 기존 arm 과 동일.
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
    # [R529 FIX] 학습 진입점과 같이 `if _vld > 0:` 밖으로 (Molmo2 없는 arm 도 depth/격자 모듈)
    if getattr(cfg, 'occ_grid_cond', False):
        _vid_kw.update(occ_grid_cond=True,
                       occ_grid_half=float(getattr(cfg, 'occ_grid_half', 2.0) or 2.0),
                       occ_grid_dropout=float(getattr(cfg, 'occ_grid_dropout', 0.0) or 0.0),
                       occ_grid_resampler=int(getattr(cfg, 'occ_grid_resampler', 0) or 0),
                       occ_grid_resampler_layers=int(getattr(cfg, 'occ_grid_resampler_layers', 2) or 2))
    if getattr(cfg, 'depth_vid_cond', False):                  # [R482] 학습 진입점과 같은 kwargs (안 넘기면 strict load 가 dv_* 에서 죽는다)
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
    # [R91] start pose head (D261/D296) — 학습 진입점과 같은 kwargs. 안 넘기면 strict load 가 start_query/start_out 에서 죽는다.
    _sp_kw = {}
    if bool(getattr(cfg, 'start_pose_pred', False)):
        _sp_kw = dict(start_pose_dim=int(getattr(cfg, 'start_pose_dim', 9)),
                      start_pose_tf_p=float(getattr(cfg, 'start_pose_tf_p', 0.0) or 0.0),
                      start_pose_noise=float(getattr(cfg, 'start_pose_noise', 0.0) or 0.0))
    if str(getattr(cfg, 'backbone', 'dit') or 'dit') == 'mmdit':   # [R580] MMDiT 판
        from models.camera_diffusion_model_mmdit_v2 import CameraDiffusionMMDiT
        model = CameraDiffusionMMDiT(cam_dim=cfg.cam_dim + int(getattr(cfg, 'framing_aux_dim', 0) or 0), **T.track_kw(cfg, _track_dim), **_geo_kw, **_vid_kw, **_sp_kw,
                                     **T.mmdit_kw(cfg))   # [R582]
    else:
        model = CameraDiffusionModel(cam_dim=cfg.cam_dim + int(getattr(cfg, 'framing_aux_dim', 0) or 0),   # [R236/F6] framing 보조 채널
                                     **T.track_kw(cfg, _track_dim), **_geo_kw, **_vid_kw, **_sp_kw, **T.dit_pc_kw(cfg))   # [R577] track_cond_mode · [R684] DiT 4D 점
    # [new 2026-09-25, R58/D286] video_onfly arm: 학습된 connector 는 ckpt 의 `video_connector.*` 로
    # 들어 있으므로 load 전에 같은 submodule 을 붙인다. frozen ViT 는 Molmo2 체크포인트에서 온다.
    # video_onfly 가 null 이면 None 이고 모델은 기존과 동일.
    from models.molmo2_video_connector import build_video_onfly
    T.VIDEO_ONFLY = build_video_onfly(cfg, model, device)
    sd = torch.load(ckpt_path, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    model.load_state_dict(sd, strict=True)              # strict: a shape/name drift must not pass silently
    model = model.to(device).eval()
    if args.drop_geo:                                                # [R929]
        _hit = [m for m in model.modules() if hasattr(m, 'force_drop_dv')]
        assert _hit, "--drop-geo 는 mmdit_v2 backbone 만"
        for m in _hit:
            m.force_drop_dv = True

    # [new 2026-08-07] geo_encoder='custom' 은 학습되는 인코더라 가중치를 같이 복원해야 한다.
    # train_latent_cam_dm 이 <ckpt>.pth 옆에 <last|best>_geo.pth 로 남긴다 (frozen DINO 는 뺀
    # 상태라 missing 키가 나오는 게 정상 -> strict=False). 파일이 없으면 랜덤 초기값으로 평가하는
    # 셈이라 조용히 넘어가면 안 되고 여기서 죽인다.
    if getattr(geo_encoder, 'trainable', False):
        geo_ckpt = ckpt_path.replace('.pth', '_geo.pth')
        if not osp.isfile(geo_ckpt):
            raise SystemExit(f"geo_encoder='{cfg.geo_encoder}' 는 학습된 인코더인데 "
                             f"{geo_ckpt} 가 없다 — 랜덤 가중치로 평가할 수 없다")
        _gm, _gu = geo_encoder.load_state_dict(
            torch.load(geo_ckpt, map_location='cpu'), strict=False)
        if _gu:
            raise SystemExit(f"{geo_ckpt}: unexpected keys {_gu[:5]}")
        print(f"(geo) loaded {geo_ckpt} (missing={len(_gm)} = frozen DINO)")
        geo_encoder = geo_encoder.to(device).eval()

    camera_vae = None
    if cfg.use_vae:
        camera_vae = CameraVAE(latent_dim=cfg.cam_dim, up_mode=str(getattr(cfg, 'vae_up_mode', 'nearest') or 'nearest'), pad_end=int(getattr(cfg, 'vae_pad_end', 0) or 0), pad_mode=str(getattr(cfg, 'vae_pad_mode', 'zeros') or 'zeros')).to(device)
        camera_vae.load_state_dict(torch.load(cfg.vae_ckpt_path, map_location=device))
        camera_vae.eval()

    clip_model = T.load_clip_model(cfg.clip_version, device=device) if T._HAS_CLIP else None
    try:   # [11-15] CLaTr caption feature 저장소 (scripts/eval/featstore.py)
        sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "eval")); import featstore as _FS
        os.environ["CLATR_CLIP"] = str(cfg.clip_version)
    except Exception:   # noqa: BLE001
        _FS = None
    if clip_model is None and not args.skip_clatr:
        raise SystemExit('clip_extraction unavailable -> CLaTr feats cannot be written')

    meta = {
        'run_dir': run_dir, 'ckpt': ckpt_path,
        'ckpt_mtime': datetime.datetime.fromtimestamp(osp.getmtime(ckpt_path)).isoformat(timespec='seconds'),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'started': datetime.datetime.now().isoformat(timespec='seconds'),
        'n_heldout_segments': n_val, 'batch_size': cfg.batch_size,
        'max_batches': args.max_batches, 'argv': sys.argv,
        'vae_latent_scale': cfg.vae_latent_scale, 'vae_ckpt_path': cfg.vae_ckpt_path,
        'scale_mode': cfg.scale_mode, 'intr_norm': cfg.intr_norm,
        'sampling_type': cfg.sampling_type, 'diffusion_inference_step': cfg.diffusion_inference_step,
        # [new 2026-08-28] track 조건을 실제로 넣었나. drop_track=true 면 null(전 채널 0).
        'target_track_dim': _track_dim, 'drop_track': bool(args.drop_track),
    }
    _rp = osp.join(run_dir, 'ckpts', 'resume.pth')      # epoch/step/wandb_id the run reached
    if osp.isfile(_rp):
        _r = torch.load(_rp, map_location='cpu')
        meta['resume'] = {k: _r.get(k) for k in ('epoch', 'global_step', 'best_val', 'wandb_id', 'exp_name')}
    # [R893] 충돌 guidance 설정 (--set collision_guidance_w=<w> 로 켬; 기본 0 = 끔, 아무것도 안 읽는다)
    _cg_w = float(getattr(cfg, 'collision_guidance_w', 0.0) or 0.0)
    _cg_stats = {}
    if _cg_w > 0:
        from utils import collision_guidance as _CG
        # [timing-bench] LCV_PURE_TIMING 이면 장면을 내리지 않는다 (keep 무한) — sample() 구간에 장면 로딩이 섞이지 않게. 끄면 예전 keep=4
        _cg_bank = (_CG.SceneBank(cfg.collision_guidance_cache, device, keep=int(os.environ['LCV_CG_BANK_KEEP'])) if os.environ.get('LCV_CG_BANK_KEEP')   # [11-16] VRAM 단일 장면 측정 (keep=1)
                    else _CG.SceneBank(cfg.collision_guidance_cache, device, keep=10 ** 9) if os.environ.get('LCV_PURE_TIMING')
                    else _CG.SceneBank(cfg.collision_guidance_cache, device))
        _cg_k = int(getattr(cfg, 'collision_guidance_k', 10)); _cg_it = int(getattr(cfg, 'collision_guidance_iters', 5))
        _cg_terms = str(getattr(cfg, 'collision_guidance_terms', 'esdf,knn,dyn,shell')).replace('+', ',').split(',')   # --set 은 쉼표를 못 받아 '+' 로도
        _cg_unk = bool(getattr(cfg, 'collision_guidance_unknown', False))
        _cg_kw = dict(clear_vox=float(getattr(cfg, 'collision_guidance_clear_vox', 3.0)), dyn_clear=float(getattr(cfg, 'collision_guidance_dyn_clear', 1.5)),
                      shell_eps=float(getattr(cfg, 'collision_guidance_shell_eps', 0.01)), clear_r=float(getattr(cfg, 'collision_guidance_clear_r', 0.0)),
                      stop=int(getattr(cfg, 'collision_guidance_stop', 0)), smooth=float(getattr(cfg, 'collision_guidance_smooth', 0.0)),
                      mode=str(getattr(cfg, 'collision_guidance_mode', 'mpgd')), sched=str(getattr(cfg, 'collision_guidance_sched', 'const')),
                      opt=str(getattr(cfg, 'collision_guidance_opt', 'norm')), lam_z=float(getattr(cfg, 'collision_guidance_lam_z', 0.0)),
                      lam_p=float(getattr(cfg, 'collision_guidance_lam_p', 0.0)), lam_f=float(getattr(cfg, 'collision_guidance_lam_f', 0.0)),
                      frame_box=float(getattr(cfg, 'collision_guidance_frame_box', 0.8)), track_root=getattr(cfg, 'collision_guidance_track_root', None),
                      lam_vel=float(getattr(cfg, 'collision_guidance_lam_vel', 0.0)), struct=str(getattr(cfg, 'collision_guidance_struct', 'none')),
                      final_iters=int(getattr(cfg, 'collision_guidance_final_iters', 0)), lam_rot=float(getattr(cfg, 'collision_guidance_lam_rot', 0.0)),
                      lam_rotvel=float(getattr(cfg, 'collision_guidance_lam_rotvel', 0.0)),
                      norm_reg=str(getattr(cfg, 'collision_guidance_norm_reg', 0) or 0),   # [R1000] 1 = norm 에서 λ_f·λ_vel·λ_rotvel 보정 걸음 · [R1003] joint_acc = joint J 한 걸음 (기본 0 = 예전처럼 무시)
                      lam_vacc=float(getattr(cfg, 'collision_guidance_lam_vacc', 0.0)), lam_wacc=float(getattr(cfg, 'collision_guidance_lam_wacc', 0.0)),
                      window=str(getattr(cfg, 'collision_guidance_window', 'last')),
                      lam_orb=float(getattr(cfg, 'collision_guidance_lam_orb', 0.0)), orb_target=str(getattr(cfg, 'collision_guidance_orb_target', 'x2')), orb_mode=str(getattr(cfg, 'collision_guidance_orb_mode', 'end')), orb_k=int(getattr(cfg, 'collision_guidance_orb_k', 4)))   # [R1125] orbit 항 (기본 0 = 예전)
        print(f"[R893 guidance] w={_cg_w} k={_cg_k} iters={_cg_it} terms={_cg_terms} unknown={_cg_unk} margins={_cg_kw} cache={cfg.collision_guidance_cache}", flush=True)
    for _seed in (_seeds or [_seed]):                                # [R867] --sample-seeds 면 시드마다, 아니면 한 번 (예전과 같음)
        if _seeds:
            out_dir = args.out.format(seed=_seed)
            out_dir = out_dir if osp.isabs(out_dir) else osp.join(REPO, out_dir)
            eval_data_dir = osp.join(out_dir, 'test')
            if osp.isfile(osp.join(out_dir, 'test_valid.txt')):
                print(f"[seeds] {_seed}: 이미 있음 -> 건너뜀 ({out_dir})")
                continue
            os.makedirs(eval_data_dir, exist_ok=True)
            save_cfg_yaml(cfg_dict, osp.join(out_dir, 'config.yaml'))
            torch.manual_seed(_seed)
            meta['sample_seed'] = _seed
            print(f"[seeds] seed={_seed} -> {out_dir}", flush=True)
        with open(osp.join(out_dir, 'eval_meta.json'), 'w') as f:
            json.dump(meta, f, indent=2)

        tot_lat = tot_traj = 0.0
        n_seen = 0
        readout_dump = {}       # [R297] --dump-readout
        latent_dump = {}        # [R889] --dump-latent
        names = []
        # [new 2026-09-05] 추론 1건 = jsonl 1행. 플래그가 없으면 None 이라 아래 블록이 통째로 꺼진다.
        probe_fh = open(osp.join(out_dir, 'video_ca_probe.jsonl'), 'w',
                        encoding='utf-8') if args.probe_video_ca else None
        # scene -> 그 scene 의 video 조건 1건. dpred_xscene 의 "다른 scene" 표본을 여기서 꺼낸다.
        # 본 루프에서만 채우면 **첫 씬 전체가 결측**이 된다 (배치가 seg 순서라 씬이 연속). 그래서
        # 두 번째 씬이 나올 때까지만 미리 한 번 훑어서 씨앗 1건을 심는다 (GPU forward 없음).
        _xscene_bank = {}
        if probe_fh is not None:
            _sc0 = None
            for _d in valid_dataloader:
                _n0 = _d['data_name'][0]
                _s = _n0[:_n0.rfind('_')]
                if _sc0 is None:
                    _sc0 = _s
                elif _s != _sc0:
                    _vk = T.build_video_cond(_d, device)
                    if _vk:
                        _xscene_bank[_s] = {k: v[:1].detach().clone()
                                            for k, v in _vk.items() if torch.is_tensor(v)}
                    print(f"[probe] xscene seed = {_s} (첫 씬 {_sc0} 의 대조 표본)")
                    break
        ph = Phases(args.timing)
        step_times = []                     # --timing: denoising 스텝 1회 벽시계 (워밍업 제외분만)
        # [timing-bench] LCV_PURE_TIMING=N (N>=1): 배치마다 sample() 을 1+N 번 부른다 (첫 호출 = 결과로 쓰는 것·워밍업, 뒤 N 번 = 같은 x_T 로 재호출해
        # synchronize 로 감싼 sample() 구간만 잰다). 모델 로드·데이터로더·조건 GPU 전송·저장은 구간 밖. 미설정 = 예전 그대로.
        _pt_n = int(os.environ.get('LCV_PURE_TIMING') or 0); _pt_rec = []; _pt_t_loop = time.perf_counter()
        _pt_mem0 = ({'t': time.time(), 'alloc': torch.cuda.memory_allocated(), 'resv': torch.cuda.memory_reserved()} if _pt_n else None)   # [timing-v2] 모델 로딩 직후 상주량 (루프 시작 시점)
        t0 = time.time()
        _t_data = time.time()
        with torch.no_grad():
            for step, data in enumerate(tqdm(valid_dataloader, total=args.max_batches or len(valid_dataloader))):
                if args.max_batches is not None and step >= args.max_batches:
                    break
                # dataloader 대기. prefill/decode 어디에도 안 들어가지만 sampling_sec 에는 들어간다.
                ph.add('data', time.time() - _t_data)
                if args.timing and step == args.timing_warmup:
                    ph.reset()
                    step_times.clear()
                data_name = data['data_name']
                text_prompt = data['text_prompt']
                if os.environ.get('EVAL_TEXT_OVERRIDE'):   # [R1010] {data_name: 문장} 으로 카메라 문장만 교체 (강건성 실험). env 없으면 예전 그대로
                    if step == 0:
                        _txt_ovr = json.load(open(os.environ['EVAL_TEXT_OVERRIDE']))
                    text_prompt = [_txt_ovr.get(n, t) for n, t in zip(data_name, text_prompt)]
                traj = data['cam_param'].to(device)
                E0 = data['first_extrinsic'].to(device)
                if step == 0:
                    _start_err = []
                scale = data['avg_scale'].to(device)
                width = data['width'].to(device)
                height = data['height'].to(device)
                intrinsics = data['intrinsics'].to(device)
                B = traj.shape[0]
                # [new] geo_return_idxs side-channel (absent unless the flag is on). geo_swapped is
                # only present under geo_swap_mode; default 0 = "not swapped" so the dump is uniform.
                geo_ctx_c2w = data.get('geo_ctx_c2w')
                geo_idxs_np = data['geo_idxs'].tolist() if 'geo_idxs' in data else [None] * B
                geo_swapped_np = (data['geo_swapped'].tolist() if 'geo_swapped' in data
                                  else [0] * B)

                pc_embeds, pc_masks = None, None
                with ph('prefill/geo'):
                    if 'geo_raw' in data:   # [new 2026-08-29] pre-ln DA3 캐시 (ln/proj 는 ckpt 에서 온다)
                        pc_embeds, pc_masks = T.geo_emb_from_raw_cache(geo_encoder, data, device)
                    elif 'geo_emb' in data:
                        pc_embeds, pc_masks = T.geo_emb_from_cache(data, device)
                    elif geo_encoder is not None and 'images' in data:
                        pc_embeds, pc_masks = T.geo_encode(geo_encoder, data, device)
                    if pc_embeds is not None:
                        pc_embeds = T.attach_geo_cam(pc_embeds, data, device)

                with ph('prefill/text'):
                    text_embeds, text_masks = text_encoder(text_prompt, t5_device)
                    text_embeds = text_embeds.float().to(device)
                    text_masks = text_masks.bool().to(device)
                traj_latents = camera_vae.encode(traj) / cfg.vae_latent_scale if cfg.use_vae else traj

                if getattr(cfg, 'is_ar', False):
                    out = T.ar_sample(model, noise_scheduler, traj_len, text_embeds, text_masks,
                                      pc_embeds, pc_masks, cfg.ar_chunk_size, cfg.cam_dim)
                else:
                    # 배치마다 (sample_seed + step) 으로 시드한 CPU generator -> x_T 가 완전히
                    # 결정적이고, 서로 다른 ckpt/arm 을 돌려도 segment 별 노이즈가 동일하다
                    # (common random numbers). 전역 시드만 맞추는 것과 달리 앞 배치의 RNG 소비량이나
                    # arm 별 RNG 사용 패턴에 흔들리지 않는다.
                    _g = (torch.Generator().manual_seed(_seed + step) if _seed is not None else None)
                    if args.noise_per_entry and _seed is not None:   # [R932] 표본별 x_T (seed, 이름 crc32) — 배치·subset 과 무관
                        import zlib as _zl
                        _g = [torch.Generator().manual_seed((_seed * 1000003 + _zl.crc32(str(_n).encode())) % (2 ** 63)) for _n in data_name]
                    # [new 2026-08-27] target_track arm: run_validation 과 동일하게 dropout 없이 조건
                    # 그대로. target_track_dim=0 이면 None = 기존 호출과 동일.
                    # [new 2026-08-28] --drop-track 이면 cond=None -> 모델이 전 채널 0 (null) 을
                    # 채운다 (camera_diffusion_model_latent.forward:171). 학습 때
                    # target_track_dropout 이 남겨 둔 그 조건이라 미학습 입력이 아니다.
                    with ph('prefill/track'):
                        _cond = None if args.drop_track else T.build_track_cond(data, traj_len, device)
                        if args.drop_box and _cond is not None:                    # [R392] box 9 채널은 맨 뒤
                            _cond = _cond.clone(); _cond[..., -9:] = 0.0
                    # [FIX 2026-09-05] video CA 조건이 여기서 빠져 있었다. run_validation
                    # (train_latent_cam_dm.py:770) 은 build_video_cond 를 부르는데 이 스크립트는
                    # 안 불러서, D124(molmo2) 처럼 video_latent_dim>0 인 arm 을 이걸로 평가하면
                    # forward 가 has_video=False 로 떨어져 **video CA 스트림을 통째로 건너뛴
                    # 다른 모델**이 평가됐다. video_latent_dim=0 인 arm 은 빈 dict 라 무영향.
                    with ph('prefill/video'):
                        _vkw = {} if args.drop_video else T.build_video_cond(data, device)
                        if args.subject_pts_probe == 'drop':                     # [R382]
                            _vkw.pop('subject_pts', None)
                        elif args.subject_pts_probe == 'shuffle' and 'subject_pts' in _vkw:
                            _vkw['subject_pts'] = torch.roll(_vkw['subject_pts'], 1, dims=0)
                    # step_cb 는 --timing 일 때만 넘긴다 (None 이면 sample() 이 부르지도 않는다).
                    _sc = None
                    if args.timing:
                        _st = [time.time()]

                        def _sc(_i, _st=_st):
                            torch.cuda.synchronize()
                            now = time.time()
                            step_times.append(now - _st[0])
                            _st[0] = now
                    # [R893] 충돌 guidance — cfg.collision_guidance_w > 0 (--set) 일 때만. 기본 0 이면 guide=None = 예전 호출 그대로.
                    _guide = None
                    if _cg_w > 0:
                        def _dec_c(x0, _s=scale, _e=E0, _W=width, _H=height, _K=intrinsics):   # x0 → world 카메라 (eval 이 json 에 쓰는 것과 같은 경로: decode → out_to_trajectory(avg_scale, E0))
                            _tr = camera_vae.decode(x0[..., :cfg.cam_dim] * cfg.vae_latent_scale) if cfg.use_vae else x0[..., :cfg.cam_dim]
                            _w2c = out_to_trajectory(_tr.float(), _s.float(), _e.float(), device)
                            _Kp = make_intrinsics(_tr[..., -2:].float(), _W.float(), _H.float(), _K.float())   # 예측 초점 (pred json 과 같은 식)
                            return {'C': -torch.einsum('btji,btj->bti', _w2c[..., :3, :3], _w2c[..., :3, 3]), 'w2c': _w2c,
                                    'fx': _Kp[..., 0, 0], 'fy': _Kp[..., 1, 1], 'W': _W[:, 0].float(), 'H': _H[:, 0].float()}
                        if _pt_n:
                            _CG._TIM_ON = bool(os.environ.get('LCV_CG_TIMING'))   # 장면 로딩 구간 계측
                            torch.cuda.synchronize(); _pt_g0 = time.perf_counter(); _CG.timing_reset()
                        _guide = _CG.make_guide(_cg_bank, list(data_name), _dec_c, _cg_w, _cg_k, _cg_it, _cg_terms,
                                                unknown=_cg_unk, stats=_cg_stats, **_cg_kw)
                        if _pt_n:   # [timing-bench] 장면 로딩 (SceneBank.get · subject track 읽기) = make_guide 구간, sample() 과 분리
                            torch.cuda.synchronize(); _pt_setup = {'make_guide_sec': time.perf_counter() - _pt_g0, **_CG.timing_get()}
                    with ph('decode/denoise'):
                        if args.timing:
                            torch.cuda.synchronize()
                            _st[0] = time.time()
                        for _pt_r in range(1 + _pt_n):   # [timing-bench] _pt_n = 0 이면 한 번 = 예전 그대로
                            if _pt_r > 0:   # 같은 x_T 를 다시 만든다 (generator 는 소비되므로) — guidance 발동 여부가 첫 호출과 같게
                                _g = (torch.Generator().manual_seed(_seed + step) if _seed is not None else None)
                                if args.noise_per_entry and _seed is not None:
                                    _g = [torch.Generator().manual_seed((_seed * 1000003 + _zl.crc32(str(_n).encode())) % (2 ** 63)) for _n in data_name]
                            if _pt_n:
                                if _guide is not None:   # guidance 내부 구간 계측 (sync 가 끼어 느려진다) 은 마지막 반복에서만 — 앞 반복 = 순수 시간
                                    _CG._TIM_ON = bool(os.environ.get('LCV_CG_TIMING')) and _pt_r == _pt_n
                                    _CG.timing_reset()
                                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); _pt_w0 = time.time(); _pt_s0 = time.perf_counter()   # [timing-v2] VRAM peak 은 sample() 구간만
                            _out = T.sample(model, noise_scheduler, traj_len, text_embeds, text_masks,
                                            pc_embeds, pc_masks, generator=_g, cond=_cond, video_kw=_vkw,
                                            step_cb=_sc,
                                            x_init=(traj_latents if args.init_gt_t is not None else None),
                                            t_start=args.init_gt_t, **({'guide': _guide} if _guide is not None else {}))
                            if _pt_n:
                                torch.cuda.synchronize()
                                _pt_rec.append({'step': step, 'rep': _pt_r, 'B': int(B), 'names': list(data_name), 'sample_sec': time.perf_counter() - _pt_s0,
                                                'guide': (_CG.timing_get() if _guide is not None else None),
                                                'setup': (_pt_setup if (_guide is not None and _pt_r == 0) else None),
                                                't0': _pt_w0, 't1': time.time(), 'mem_alloc_peak': torch.cuda.max_memory_allocated(), 'mem_resv_peak': torch.cuda.max_memory_reserved()})
                            if _pt_r == 0:
                                out = _out
                    if args.dump_readout:
                        # [R297] readout 이 Molmo2 video 토큰 어디를 보나 — soft-argmax 가중치 (B,49,64) 와 3D 예측, GT track 을 남긴다.
                        # readout 은 x_t·t 와 무관 (학습된 query × 캐시 토큰) 이라 마지막 denoise 스텝의 값이 곧 그 표본의 값이다.
                        _ro = getattr(model, 'readout', None)
                        _w = getattr(_ro, 'sa_weight', None)
                        _pp = getattr(model, 'readout_aux_pred', None)
                        _tt = data.get('target_track')
                        for _i, _n in enumerate(data_name):
                            readout_dump[_n] = {
                                'w': None if _w is None else _w[_i].half().cpu().numpy(),
                                'pred': None if _pp is None else _pp[_i].float().cpu().numpy(),
                                'gt': None if _tt is None else _tt[_i].float().cpu().numpy()}
                    if args.probe_video_ca and probe_fh is not None:
                        _pvkw = T.build_video_cond(data, device)
                        # [new] 배치는 seg 순서라 probe 안의 roll(1) 짝이 거의 항상 같은 scene 이다.
                        # 내용 의존성을 재려면 **다른 scene** 조건이 필요하므로 씬별로 1건씩 모아 두고
                        # 현재 배치의 씬과 다른 것을 하나 골라 넘긴다.
                        _sc = data_name[0][:data_name[0].rfind('_')]
                        if _pvkw and _sc not in _xscene_bank:
                            _xscene_bank[_sc] = {k: v[:1].detach().clone()
                                                 for k, v in _pvkw.items() if torch.is_tensor(v)}
                        _alt = next((v for k, v in _xscene_bank.items() if k != _sc), None)
                        _rows = video_ca_probe(
                            model, noise_scheduler, traj_latents, text_embeds, text_masks,
                            pc_embeds, pc_masks, _pvkw, cond=_cond,
                            timestep=int(args.probe_timestep), n_frames=int(cfg.num_frames),
                            video_kw_alt=_alt)
                        for _n, _r in zip(data_name, _rows):
                            probe_fh.write(json.dumps({'data_name': _n, **_r},
                                                      ensure_ascii=False) + '\n')
                        probe_fh.flush()

                tot_lat += F.mse_loss(out, traj_latents, reduction='mean').item() * B
                with ph('decode/vae'):
                    traj_pred = camera_vae.decode(out * cfg.vae_latent_scale) if cfg.use_vae else out
                tot_traj += F.mse_loss(traj_pred, traj, reduction='mean').item() * B
                if args.dump_latent:                                        # [R889]
                    for _i, _n in enumerate(data_name):
                        latent_dump[_n] = (out[_i].float().cpu().numpy(), E0[_i].float().cpu().numpy(), float(scale[_i].reshape(-1)[0]))
                n_seen += B

                with ph('post/to_world'):
                    ref_intrinsics = make_intrinsics(traj[:, :, -2:], width, height, intrinsics).cpu().tolist()
                    pred_intrinsics = make_intrinsics(traj_pred[:, :, -2:], width, height, intrinsics).cpu().tolist()
                    width = width.cpu().tolist()
                    height = height.tolist()

                    traj = out_to_trajectory(traj, scale, E0, device)
                    # [R91] --pred_start: 예측 궤적을 GT 첫 카메라가 아니라 **start head 가 예측한 첫 카메라** 위에 놓는다.
                    #   GT: rel0 = E0 @ inv(E_src_s) (dataset._start_pose) → E_src_s = inv(rel0_gt) @ E0,
                    #   pred: E0_pred = rel0_pred @ E_src_s. 6D 는 rel0 의 앞 두 **열**, t 는 /avg_scale.
                    E0_pred = E0
                    if args.pred_start and getattr(model, 'start_pred', None) is not None and 'start_pose' in data:
                        def _rel(v, sc):
                            a, b = v[:, 0:3], v[:, 3:6]
                            c1 = F.normalize(a, dim=-1)
                            c2 = F.normalize(b - (c1 * b).sum(-1, keepdim=True) * c1, dim=-1)
                            R = torch.stack([c1, c2, torch.cross(c1, c2, dim=-1)], dim=-1)
                            M = torch.eye(4, device=v.device).repeat(v.shape[0], 1, 1)
                            M[:, :3, :3] = R
                            M[:, :3, 3] = v[:, 6:9] * sc.view(-1, 1)
                            return M
                        _sp_gt = data['start_pose'].to(device).float()
                        _sp_pr = model.start_pred.float()
                        E_src = torch.linalg.inv(_rel(_sp_gt, scale.float())) @ E0.float()
                        E0_pred = (_rel(_sp_pr, scale.float()) @ E_src).to(E0.dtype)
                        _start_err.append(torch.linalg.norm(E0_pred[:, :3, 3] - E0[:, :3, 3], dim=-1).cpu())
                    traj_pred = out_to_trajectory(traj_pred, scale, E0_pred, device)
                    m_ref = inverse_camera_matrix(traj)
                    m_pred = inverse_camera_matrix(traj_pred)
                    m_ref[:, :, :3, 1:3] *= -1
                    m_pred[:, :, :3, 1:3] *= -1
                    m_ref = m_ref.cpu().tolist()
                    m_pred = m_pred.cpu().tolist()

                if clip_model is not None:
                    with ph('post/clatr_feats'):
                        seq_embeds, tok_embeds = T.encode_text(text_prompt, clip_model, max_token_length=None,
                                                               device=device)
                        if _FS is not None and _FS.enabled():   # [11-15] 문장 키 저장소 (세그별 파일 0 개), CLATR_FEAT_PERSEG=1 이면 예전처럼
                            _first = {}
                            for _i, _c in enumerate(text_prompt):
                                _first.setdefault(_c, _i)
                            _FS.put(list(_first), [seq_embeds[_i].cpu().numpy() for _i in _first.values()],
                                    [tok_embeds[_i].cpu().numpy() for _i in _first.values()], cfg.clip_version)
                        else:
                            T.save_feats_custom(seq_embeds, data_name, Path(osp.join(out_dir, 'seq')))
                            T.save_feats_custom(tok_embeds, data_name, Path(osp.join(out_dir, 'token')))
                _t_io = time.time()
                for i in range(len(data_name)):
                    def _tj(mats, intr):
                        return {"w": width[i][0], "h": height[i][0],
                                "fl_x": intr[i][0][0][0], "fl_y": intr[i][0][1][1],
                                "cx": intr[i][0][0][2], "cy": intr[i][0][1][2],
                                "frames": [{"transform_matrix": mats[i][k], "monst3r_im_id": k + 1}
                                           for k in range(len(mats[i]))]}
                    with open(osp.join(eval_data_dir, f"{data_name[i]}_caption.json"), 'w') as f:
                        json.dump({"Concise Interaction": text_prompt[i]}, f, indent=4)
                    with open(osp.join(eval_data_dir, f"{data_name[i]}_transforms_ref.json"), 'w') as f:
                        json.dump(_tj(m_ref, ref_intrinsics), f, indent=4)
                    with open(osp.join(eval_data_dir, f"{data_name[i]}_transforms_pred.json"), 'w') as f:
                        json.dump(_tj(m_pred, pred_intrinsics), f, indent=4)
                    # [new] geo_return_idxs: the context views this prediction was conditioned on,
                    # written next to the trajectories so an offline script can measure how close the
                    # generated cameras sit to them. Same c2w OpenGL convention as the *_transforms_*
                    # files above (m_ref/m_pred flip Y/Z at :272; geo_ctx_c2w is OpenCV, so flip here).
                    if geo_ctx_c2w is not None:
                        g = geo_ctx_c2w[i].clone()
                        g[:, :3, 1:3] *= -1
                        os.makedirs(osp.join(out_dir, 'geo_ctx'), exist_ok=True)
                        with open(osp.join(out_dir, 'geo_ctx', f"{data_name[i]}.json"), 'w') as f:
                            json.dump({"geo_idxs": geo_idxs_np[i],
                                       "geo_swapped": geo_swapped_np[i],
                                       "norm_scale": float(scale[i]),
                                       "c2w": g.tolist()}, f)
                ph.add('post/io', time.time() - _t_io)
                names += data_name
                ph.batches += 1
                _t_data = time.time()

        if probe_fh is not None:
            probe_fh.close()
            print(f"[probe] {osp.join(out_dir, 'video_ca_probe.jsonl')}")

        if args.dump_latent and latent_dump:                                # [R889]
            import numpy as np
            _ks = sorted(latent_dump)
            np.savez_compressed(osp.join(out_dir, 'latent_dump.npz'), data_name=np.array(_ks), z=np.stack([latent_dump[n][0] for n in _ks]),
                                E0=np.stack([latent_dump[n][1] for n in _ks]), avg_scale=np.array([latent_dump[n][2] for n in _ks]),
                                vae_latent_scale=np.float64(cfg.vae_latent_scale))
            print(f"[R889] latent_dump.npz {len(_ks)} 표본")
        if args.dump_readout and readout_dump:
            import numpy as np
            _ks = sorted(readout_dump)
            _st = lambda k: np.stack([readout_dump[n][k] for n in _ks]) if readout_dump[_ks[0]][k] is not None else np.zeros(0)
            np.savez_compressed(osp.join(out_dir, 'readout_dump.npz'), data_name=np.array(_ks), w=_st('w'), pred=_st('pred'), gt=_st('gt'))
            print(f"[R297] readout_dump.npz {len(_ks)} 표본")
        losses = {'val/loss_latent': tot_lat / n_seen, 'val/loss_traj': tot_traj / n_seen,
                  'n_samples': n_seen, 'sampling_sec': round(time.time() - t0, 1)}
        if _cg_w > 0:                                                # [R893] guidance 걸린 (표본·내부 반복) 수
            losses['collision_guidance'] = {'w': _cg_w, 'k': _cg_k, 'iters': _cg_it, 'terms': _cg_terms, 'unknown': _cg_unk, **_cg_kw, **_cg_stats}
            _cg_stats.clear()
        with open(osp.join(out_dir, 'losses.json'), 'w') as f:
            json.dump(losses, f, indent=2)
        if _pt_n:   # [timing-bench]
            with open(osp.join(out_dir, 'pure_timing.json'), 'w') as f:
                json.dump({'repeats': _pt_n, 'setup_to_loop_sec': _pt_t_loop - _pt_t_main, 'loop_sec': time.perf_counter() - _pt_t_loop,
                           'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'), 'mem_base': _pt_mem0, 'records': _pt_rec}, f)
        print(f"[losses] {losses}")

        if args.timing and ph.batches:
            nb, ns = ph.batches, ph.batches * cfg.batch_size
            # prefill = 배치당 1회 도는 조건 인코딩, decode = diffusion_inference_step 회 도는 루프.
            group = {'prefill': sum(v for k, v in ph.acc.items() if k.startswith('prefill/')),
                     'decode': sum(v for k, v in ph.acc.items() if k.startswith('decode/')),
                     'post': sum(v for k, v in ph.acc.items() if k.startswith('post/')),
                     'data': ph.acc.get('data', 0.0)}
            tim = {'batches': nb, 'samples': ns, 'batch_size': cfg.batch_size,
                   'warmup_batches_dropped': args.timing_warmup,
                   'diffusion_inference_step': cfg.diffusion_inference_step,
                   'num_cam': cfg.num_cam, 'text_len': cfg.text_len,
                   'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
                   'phase_sec_total': {k: round(ph.acc[k], 3) for k in ph.order},
                   'phase_ms_per_sample': {k: round(ph.acc[k] / ns * 1e3, 3) for k in ph.order},
                   'group_ms_per_sample': {k: round(v / ns * 1e3, 3) for k, v in group.items()},
                   'denoise_step_ms_mean': round(sum(step_times) / max(len(step_times), 1) * 1e3, 4),
                   'denoise_steps_timed': len(step_times)}
            with open(osp.join(out_dir, 'timing.json'), 'w') as f:
                json.dump(tim, f, indent=2)
            print(f"\n[timing] {nb} batch x B={cfg.batch_size} = {ns} sample "
                  f"(앞 {args.timing_warmup} 배치는 워밍업이라 제외)")
            for k in ph.order:
                print(f"  {k:<20}{ph.acc[k]:>9.2f}s{ph.acc[k] / ns * 1e3:>11.2f} ms/sample"
                      f"{ph.acc[k] / sum(ph.acc.values()) * 100:>8.1f}%")
            print(f"  {'-' * 52}")
            for k, v in group.items():
                print(f"  {k:<20}{v:>9.2f}s{v / ns * 1e3:>11.2f} ms/sample"
                      f"{v / sum(ph.acc.values()) * 100:>8.1f}%")
            print(f"  denoise 1 step = {tim['denoise_step_ms_mean']:.2f} ms/batch "
                  f"({tim['denoise_step_ms_mean'] / cfg.batch_size:.2f} ms/sample) "
                  f"x {cfg.diffusion_inference_step} step")
            print(f"[timing] -> {osp.join(out_dir, 'timing.json')}")

        with open(osp.join(out_dir, 'test_valid.txt'), 'w', encoding='utf-8') as f:
            for nm in sorted(set(names)):
                f.write(nm + '\n')

        if args.skip_clatr:
            print(f"[done] --skip-clatr; jsons under {out_dir}")
            continue

        for cmd, wd in ((["-m", "src.extraction", f"checkpoint_path={cfg.clatr_ckpt_path}",
                          f"data_dir={out_dir}"], 'evaluate/CLaTr'),
                        (["-m", "src.eval_only", "--pred_path", osp.join(out_dir, 'preds.npy')],
                         'evaluate/eval')):
            print(f"[run] (cwd={wd}) {' '.join(cmd)}", flush=True)
            so, se, rc = run_command_in_dir([sys.executable] + cmd, wd)
            print(so)
            if rc != 0:
                print(se)
                raise SystemExit(f"{cmd[1]} failed (rc={rc})")

        mp = osp.join(out_dir, 'metrics.json')
        if osp.isfile(mp):
            with open(mp) as f:
                metrics = json.load(f)
            metrics.update(losses)
            with open(osp.join(out_dir, 'metrics_full.json'), 'w') as f:
                json.dump(metrics, f, indent=2)
            print(json.dumps(metrics, indent=2))
        print(f"[done] {out_dir}")


if __name__ == '__main__':
    main()
