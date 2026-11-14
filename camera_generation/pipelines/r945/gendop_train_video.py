"""(R937) 이 코드가 답하는 질문: GenDoP (ArAE) 를 공식 레시피 scratch 로 학습하면서 별도 val 세트 loss 로 ckpt 를 고르려면 어떻게 돌리나.
GenDoP main.py (pipeline/GenDoP@a37d18c) 를 복사해 세 군데만 바꿨다 (원본 파일은 안 건드림):
  (1) eval: 원본은 train 목록 끝 testset_size(=1) 개로 매 epoch loss → 여기선 --val_path/--val_txt 의 별도 세트 전량으로 --val_every epoch 마다 (+ 마지막 epoch).
  (2) ckpt: 원본은 train loss 가 좋아질 때마다 model.safetensors + best.safetensors, save_epoch 마다 epNNNN → 여기선 save_epoch 마다 epNNNN 저장 후
      최근 --keep_last 개만 남기고, val loss 최저 epoch 을 best_val/ 에 (이전 best_val 덮어씀). train-loss best 는 안 씀 (디스크).
  (4) wandb: project = --wandb_project (기본 camera-diffusion-training, 원본 'lmm'), name = exp_name, train/loss_step·train/lr (100 it 마다)·train/loss_epoch·val/loss.
  (3) val loss 를 <ws>/<exp>/val_log.jsonl 에 한 줄씩 (epoch, val_loss, n, train_loss, lr).
나머지 (모델·optimizer AdamW wd 0.01 β(0.9,0.95)·LambdaLR cosine min_ratio 0.1·accelerate·데이터) 는 원본 그대로.
실행: cd /data1/cympyc1785/pipeline/GenDoP && accelerate launch --config_file acc_configs/gpu1.yaml <이 파일> ArAE --val_path .. --val_txt .. --val_every 5 --keep_last 2 <GenDoP 인자>"""
import os, sys, json, math, time, shutil, argparse
sys.path.insert(0, os.getcwd()); sys.path.insert(0, '/data1/cympyc1785/LatentCamVid/camera_generation/pipelines/r945')
_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--val_path", required=True); _ap.add_argument("--val_txt", required=True)
_ap.add_argument("--val_every", type=int, default=5); _ap.add_argument("--keep_last", type=int, default=2)
_ap.add_argument("--max_val_batches", type=int, default=0)        # smoke 용 (0 = 전량)
_ap.add_argument("--wandb_project", default="camera-diffusion-training")   # 원본은 project='lmm' 하드코딩 → 여기선 인자 (run name = exp_name)
X, _rest = _ap.parse_known_args(); sys.argv = [sys.argv[0]] + _rest
import copy
from functools import partial
import tyro, torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from safetensors.torch import load_file
from core.options import AllConfigs
from core.models import LMM
from core.provider import ShotTrajDataset, collate_fn
from core.utils import init_logger


def main():
    opt = tyro.cli(AllConfigs)
    accelerator = Accelerator(mixed_precision=opt.mixed_precision, gradient_accumulation_steps=opt.gradient_accumulation_steps,
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False, static_graph=True)])
    root = os.path.join(opt.workspace, opt.exp_name); os.makedirs(root, exist_ok=True)
    logger = init_logger(os.path.join(root, 'log.txt'))
    if accelerator.is_main_process:
        accelerator.print(opt); accelerator.print(vars(X))
    model = LMM(opt)
    import video_cond as VC; VC.patch(model)   # [R945] RGB-D 영상 조건 (CLIP 8×8 캐시 → 프레임별 query 요약)
    if opt.resume is not None:          # R937 은 scratch (resume 없음). 원본의 tolerant load 중 같은 shape 만 남김
        ck = load_file(opt.resume, device='cpu') if opt.resume.endswith('safetensors') else torch.load(opt.resume, map_location='cpu')
        sd = model.state_dict()
        for k, v in ck.items():
            if k in sd and sd[k].shape == v.shape:
                sd[k].copy_(v)
            else:
                logger.warning(f'resume skip {k}')
    logger.info(f'trainable param num: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1024/1024:.6f} M')
    train_dataset = VC.wrap(ShotTrajDataset(opt, training=True))
    vopt = copy.deepcopy(opt); vopt.path = X.val_path; vopt.valid_txt = X.val_txt; vopt.testset_size = 10 ** 9   # training=False → items[-1e9:] = 전량
    val_dataset = VC.wrap(ShotTrajDataset(vopt, training=False))
    logger.info(f'train dataset size: {len(train_dataset)} · val dataset size: {len(val_dataset)} ({X.val_txt})')
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=opt.num_workers,
                                                   pin_memory=True, drop_last=True, collate_fn=partial(collate_fn, opt=opt))
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=opt.batch_size, shuffle=False, num_workers=opt.num_workers,
                                                 pin_memory=True, drop_last=False, collate_fn=partial(collate_fn, opt=vopt))
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = opt.num_epochs * len(train_dataloader) // opt.gradient_accumulation_steps

    def _lr_lambda(current_step, warmup_ratio=opt.warmup_ratio, num_cycles=0.5, min_ratio=0.1):
        progress = current_step / max(1, total_steps)
        if warmup_ratio > 0 and progress < warmup_ratio:
            return progress / warmup_ratio
        progress = (progress - warmup_ratio) / (1 - warmup_ratio)
        return max(min_ratio, min_ratio + (1 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    model, optimizer, train_dataloader, val_dataloader, scheduler = accelerator.prepare(model, optimizer, train_dataloader, val_dataloader, scheduler)
    logger.info(f'total_steps (opt) {total_steps} · iters/epoch {len(train_dataloader)}')
    if opt.use_wandb and accelerator.is_main_process:
        import wandb
        wandb.init(project=X.wandb_project, name=opt.exp_name or opt.workspace, config={**vars(opt), **{f"r937_{k}": v for k, v in vars(X).items()}})
    best_val = float('inf'); best_ep = None; vlog = os.path.join(root, 'val_log.jsonl')
    if os.path.isfile(os.path.join(root, 'best_val', 'meta.json')):
        m = json.load(open(os.path.join(root, 'best_val', 'meta.json'))); best_val, best_ep = m['val_loss'], m['epoch']
    for epoch in range(opt.start_epoch, opt.num_epochs):
        save_dir = os.path.join(root, f'ep{epoch:04d}')
        model.train(); total_loss = 0; t_start = time.time()
        for i, data in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                step_ratio = (epoch + i / len(train_dataloader)) / opt.num_epochs
                step_ratio = opt.resume_step_ratio + (1 - opt.resume_step_ratio) * step_ratio
                out = model(data, step_ratio); loss = out['loss']
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), opt.gradient_clip)
                optimizer.step(); scheduler.step()
                total_loss += out['loss'].detach()
            if accelerator.is_main_process and i % 100 == 0:
                mf, mt = torch.cuda.mem_get_info()
                logger.info(f"{epoch:03d}:{i}/{len(train_dataloader)} mem: {(mt-mf)/1024**3:.2f}/{mt/1024**3:.2f}G lr: {scheduler.get_last_lr()[0]:.7f} loss: {loss.item():.6f}")
                if opt.use_wandb:
                    wandb.log({'train/loss_step': loss.item(), 'train/lr': scheduler.get_last_lr()[0], 'epoch_f': epoch + i / len(train_dataloader)})
        total_loss = accelerator.gather_for_metrics(total_loss).mean().item() / len(train_dataloader)
        logger.info(f"Train epoch: {epoch} loss: {total_loss:.6f} time: {(time.time() - t_start)/60:.2f}min")
        if opt.use_wandb and accelerator.is_main_process:
            wandb.log({'train/loss_epoch': total_loss, 'epoch': epoch, 'train/lr': scheduler.get_last_lr()[0]})
        last = epoch == opt.num_epochs - 1
        if epoch % opt.save_epoch == 0 or last:          # 원본과 같은 저장 시점
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                os.makedirs(save_dir, exist_ok=True); accelerator.save_model(model, save_dir)
                eps = sorted(d for d in os.listdir(root) if d.startswith('ep') and os.path.isdir(os.path.join(root, d)))
                for d in eps[:-X.keep_last]:
                    shutil.rmtree(os.path.join(root, d)); logger.info(f'[r937] removed old {d} (keep_last {X.keep_last})')
        if epoch % X.val_every == 0 or last:
            model.eval(); vl, nb = 0.0, 0
            with torch.no_grad():
                for i, data in enumerate(val_dataloader):
                    if X.max_val_batches and i >= X.max_val_batches:
                        break
                    vl += model(data)['loss'].detach(); nb += 1
            vl = accelerator.gather_for_metrics(vl).mean().item() / max(nb, 1)
            if accelerator.is_main_process:
                logger.info(f"Val epoch: {epoch} loss: {vl:.6f} (batches {nb})")
                open(vlog, 'a').write(json.dumps(dict(epoch=epoch, val_loss=vl, val_batches=nb, train_loss=total_loss, lr=scheduler.get_last_lr()[0], time=time.strftime('%m-%d %H:%M'))) + "\n")
                if opt.use_wandb:
                    wandb.log({'val/loss': vl, 'epoch': epoch})
                if vl < best_val:
                    bd = os.path.join(root, 'best_val'); os.makedirs(bd, exist_ok=True)
                    accelerator.save_model(model, bd); best_val, best_ep = vl, epoch
                    json.dump(dict(epoch=epoch, val_loss=vl), open(os.path.join(bd, 'meta.json'), 'w'))
                    logger.info(f'[r937] best_val ← epoch {epoch} ({vl:.6f})')
            model.train()
    if accelerator.is_main_process:
        if opt.use_wandb:
            wandb.summary['best_val_epoch'] = best_ep; wandb.summary['best_val_loss'] = best_val; wandb.finish()
        logger.info(f'[r937] DONE best_val epoch {best_ep} loss {best_val:.6f}')


if __name__ == "__main__":
    main()
