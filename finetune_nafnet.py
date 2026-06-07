#!/usr/bin/env python3
import os
import sys
import time
import math
import json
import random
import argparse
import datetime
from pathlib import Path
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

PROJECT = Path(os.environ.get('VRDL_ROOT', Path(__file__).resolve().parent)).resolve()
DEFAULT_DATA_ROOT = PROJECT / 'data' / 'sidd_medium' / 'Data'
DEFAULT_WEIGHTS_IN = PROJECT / 'weights' / 'NAFNet-SIDD-width64.pth'
DEFAULT_WEIGHTS_DIR = PROJECT / 'weights'
DEFAULT_LOG_DIR = PROJECT / 'logs'

from basicsr.models.archs.NAFNet_arch import NAFNet

def _scan_pairs(data_root):
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f'Dataset root does not exist: {data_root}')
    pairs = []
    scenes = sorted([p for p in data_root.iterdir() if p.is_dir()])
    for scene_dir in scenes:
        gts = sorted(scene_dir.glob('*_GT_SRGB_*.PNG'))
        nss = sorted(scene_dir.glob('*_NOISY_SRGB_*.PNG'))
        if len(gts) == 0 or len(nss) == 0:
            continue
        gt_map = {p.stem.split('_')[-1]: p for p in gts}
        ns_map = {p.stem.split('_')[-1]: p for p in nss}
        for idx in sorted(set(gt_map) & set(ns_map)):
            pairs.append((str(ns_map[idx]), str(gt_map[idx])))
    return pairs

class SIDDMediumPaired(Dataset):

    def __init__(self, pairs, patch_size=256, augment=True, full_image_eval=False):
        super().__init__()
        self.pairs = pairs
        self.patch_size = patch_size
        self.augment = augment
        self.full_image_eval = full_image_eval

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _load(path):
        with Image.open(path) as im:
            arr = np.asarray(im.convert('RGB'))
        return arr

    def __getitem__(self, idx):
        ns_path, gt_path = self.pairs[idx]
        ns = self._load(ns_path)
        gt = self._load(gt_path)
        assert ns.shape == gt.shape and ns.dtype == gt.dtype, \
            f'pair shape/dtype mismatch: {ns_path} vs {gt_path}'

        H, W = ns.shape[:2]
        ps = self.patch_size

        if self.full_image_eval:
            crop_h = min(H, 1024)
            crop_w = min(W, 1024)
            top = (H - crop_h) // 2
            left = (W - crop_w) // 2
            ns_p = ns[top:top + crop_h, left:left + crop_w]
            gt_p = gt[top:top + crop_h, left:left + crop_w]
        else:
            assert H >= ps and W >= ps, \
                f'image too small for {ps}x{ps} crop: {ns_path} is {H}x{W}'
            top = random.randint(0, H - ps)
            left = random.randint(0, W - ps)
            ns_p = ns[top:top + ps, left:left + ps]
            gt_p = gt[top:top + ps, left:left + ps]

            if self.augment:
                if random.random() < 0.5:
                    ns_p = ns_p[:, ::-1, :]
                    gt_p = gt_p[:, ::-1, :]
                if random.random() < 0.5:
                    ns_p = ns_p[::-1, :, :]
                    gt_p = gt_p[::-1, :, :]
                if random.random() < 0.5:
                    ns_p = np.ascontiguousarray(np.transpose(ns_p, (1, 0, 2)))
                    gt_p = np.ascontiguousarray(np.transpose(gt_p, (1, 0, 2)))

        ns_t = torch.from_numpy(np.ascontiguousarray(ns_p)).permute(2, 0, 1).contiguous().float().div_(255.0)
        gt_t = torch.from_numpy(np.ascontiguousarray(gt_p)).permute(2, 0, 1).contiguous().float().div_(255.0)
        return ns_t, gt_t

class PSNRLoss(nn.Module):

    def __init__(self, loss_weight=1.0, eps=1e-8):
        super().__init__()
        self.loss_weight = loss_weight
        self.scale = 10.0 / math.log(10.0)
        self.eps = eps

    def forward(self, pred, target):
        assert pred.dim() == 4 and pred.shape == target.shape
        mse = ((pred - target) ** 2).mean(dim=(1, 2, 3))
        return self.loss_weight * self.scale * torch.log(mse + self.eps).mean()

class ModelEMA:

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = OrderedDict()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.shadow.items():
            new = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(new.detach(), alpha=1.0 - d)
            else:
                v.copy_(new.detach())

    def state_dict(self):
        return self.shadow

def build_nafnet_raw():
    model = NAFNet(
        img_channel=3, width=64,
        enc_blk_nums=[2, 2, 4, 8],
        middle_blk_num=12,
        dec_blk_nums=[2, 2, 2, 2],
    )
    return model

def load_pretrained(model, weights_path):
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
    state = None
    src = None
    if isinstance(ckpt, dict):
        for key in ['params', 'params_ema', 'state_dict', 'model']:
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                src = key
                break
    if state is None:
        state = ckpt
        src = 'raw_state_dict'
    state = {k.replace('module.', ''): v for k, v in state.items()}
    res = model.load_state_dict(state, strict=True)
    print(f'[init] Loaded pretrained from key={src}: missing={len(res.missing_keys)}, '
          f'unexpected={len(res.unexpected_keys)}', flush=True)

@torch.no_grad()
def quick_val(model_eval, val_loader, device='cuda', use_bf16=True):
    psnrs = []
    for noisy, gt in val_loader:
        noisy = noisy.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        if use_bf16:
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = model_eval(noisy)
        else:
            pred = model_eval(noisy)
        pred = pred.float().clamp_(0.0, 1.0)
        pred_u8 = (pred * 255.0).round().clamp_(0, 255).to(torch.uint8).float()
        gt_u8 = (gt * 255.0).round().clamp_(0, 255).to(torch.uint8).float()
        mse = ((pred_u8 - gt_u8) ** 2).mean(dim=(1, 2, 3))
        psnr = 10.0 * torch.log10((255.0 ** 2) / (mse + 1e-12))
        psnrs.append(psnr.detach().cpu())
    psnrs = torch.cat(psnrs)
    return float(psnrs.mean().item())

@torch.no_grad()
def mat_validation(model_eval, val_noisy_path, val_gt_path, batch_size=32, device='cuda', use_bf16=True):
    import scipy.io as sio
    print(f'[mat-val] Loading {val_noisy_path} ...', flush=True)
    val_noisy = sio.loadmat(val_noisy_path)['ValidationNoisyBlocksSrgb']
    val_gt = sio.loadmat(val_gt_path)['ValidationGtBlocksSrgb']
    assert val_noisy.shape == val_gt.shape == (40, 32, 256, 256, 3)
    noisy_flat = val_noisy.reshape(-1, 256, 256, 3)
    gt_flat = val_gt.reshape(-1, 256, 256, 3)
    n_total = noisy_flat.shape[0]

    noisy_gpu = torch.from_numpy(noisy_flat).to(device, non_blocking=True)
    gt_gpu = torch.from_numpy(gt_flat).to(device, non_blocking=True)
    noisy_gpu = noisy_gpu.permute(0, 3, 1, 2).contiguous()
    gt_gpu = gt_gpu.permute(0, 3, 1, 2).contiguous()

    psnrs = []
    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        x = noisy_gpu[start:end].float().div(255.0)
        if use_bf16:
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                y = model_eval(x)
        else:
            y = model_eval(x)
        y = y.float().clamp_(0.0, 1.0)
        pred_u8 = (y * 255.0).round().clamp_(0, 255).to(torch.uint8).float()
        gt_u8 = gt_gpu[start:end].float()
        mse = ((pred_u8 - gt_u8) ** 2).mean(dim=(1, 2, 3))
        psnr = 10.0 * torch.log10((255.0 ** 2) / (mse + 1e-12))
        psnrs.append(psnr.detach().cpu())
    psnrs = torch.cat(psnrs)
    return float(psnrs.mean().item())

def save_ckpt(out_path, raw_state_dict, ema_state_dict, iter_n, extra=None):
    payload = {
        'params': raw_state_dict,
        'params_ema': ema_state_dict,
        'iter': int(iter_n),
    }
    if extra:
        payload.update(extra)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    size_mb = out_path.stat().st_size / 1e6
    print(f'[ckpt] Saved {out_path} ({size_mb:.1f} MB)', flush=True)

class CSVLogger:
    def __init__(self, path, header):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = header
        if not self.path.exists() or self.path.stat().st_size == 0:
            with open(self.path, 'w') as f:
                f.write(','.join(header) + '\n')

    def log(self, **kwargs):
        row = [str(kwargs.get(k, '')) for k in self.header]
        with open(self.path, 'a') as f:
            f.write(','.join(row) + '\n')

def parse_args():
    p = argparse.ArgumentParser(description='Phase 4: fine-tune NAFNet on SIDD-Medium')
    p.add_argument('--data-root', default=str(DEFAULT_DATA_ROOT),
                   help='SIDD-Medium Data/ dir with <scene>/<scene>_*_SRGB_*.PNG')
    p.add_argument('--pretrained', default=str(DEFAULT_WEIGHTS_IN))
    p.add_argument('--out-dir', default=str(DEFAULT_WEIGHTS_DIR))
    p.add_argument('--log-dir', default=str(DEFAULT_LOG_DIR))
    p.add_argument('--val-noisy', default=str(PROJECT / 'data' / 'ValidationNoisyBlocksSrgb.mat'))
    p.add_argument('--val-gt', default=str(PROJECT / 'data' / 'ValidationGtBlocksSrgb.mat'))
    p.add_argument('--iters', type=int, default=30000, help='Total training iterations.')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--patch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-5, help='Initial AdamW lr (fine-tune!)')
    p.add_argument('--eta-min', type=float, default=1e-7, help='Cosine annealing final lr.')
    p.add_argument('--weight-decay', type=float, default=0.0,
                   help='AdamW weight decay (NAFNet uses 0.0).')
    p.add_argument('--beta1', type=float, default=0.9)
    p.add_argument('--beta2', type=float, default=0.9, help='NAFNet uses beta2=0.9 (NOT 0.999).')
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--ema-decay', type=float, default=0.999)
    p.add_argument('--num-workers', type=int, default=8)
    p.add_argument('--val-every', type=int, default=1000, help='Iterations between quick vals.')
    p.add_argument('--save-every', type=int, default=5000)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--n-val-scenes', type=int, default=10,
                   help='Number of scenes (each contributing 2 pairs) held out for periodic val.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--compile', action='store_true',
                   help='torch.compile the model (mode=max-autotune, fullgraph=False). '
                        'First few iters are slow due to compile; steady-state is faster.')
    p.add_argument('--bf16', action='store_true', default=True,
                   help='BF16 autocast (Blackwell-friendly; default ON).')
    p.add_argument('--no-bf16', dest='bf16', action='store_false')
    p.add_argument('--fp16', action='store_true',
                   help='Use FP16 autocast with GradScaler instead of BF16. Override --bf16.')
    p.add_argument('--smoke-test', action='store_true',
                   help='Build everything, fetch one batch, do one forward+loss. No optimizer step. '
                        'Used to validate the data pipeline. Exits with 0 on success.')
    p.add_argument('--final-mat-val', action='store_true', default=True,
                   help='Run the .mat val (40 imgs x 32 blocks = 1280) at end of training.')
    p.add_argument('--no-final-mat-val', dest='final_mat_val', action='store_false')
    return p.parse_args()

def main():
    args = parse_args()
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[env] torch={torch.__version__} cuda={torch.cuda.is_available()}', flush=True)
    if device == 'cuda':
        print(f'[env] device={torch.cuda.get_device_name(0)} '
              f'cap={torch.cuda.get_device_capability(0)} '
              f'total_mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB',
              flush=True)
    print(f'[env] args: {json.dumps({k: str(v) for k, v in vars(args).items()})}',
          flush=True)

    print(f'[data] Scanning {args.data_root} ...', flush=True)
    all_pairs = _scan_pairs(args.data_root)
    print(f'[data] Found {len(all_pairs)} (noisy, gt) pairs.', flush=True)
    if len(all_pairs) < 200:
        print(f'[data] WARNING: expected ~400 pairs (200 scenes x 2). Got {len(all_pairs)}. '
              f'Check that the unzip completed and the data_root path is correct.',
              flush=True)

    n_val_pairs = 2 * args.n_val_scenes
    train_pairs = all_pairs[:-n_val_pairs] if n_val_pairs > 0 else all_pairs
    val_pairs = all_pairs[-n_val_pairs:] if n_val_pairs > 0 else []
    print(f'[data] train pairs: {len(train_pairs)} (from first {len(train_pairs) // 2} scenes)',
          flush=True)
    print(f'[data] val   pairs: {len(val_pairs)} (from last {args.n_val_scenes} scenes)',
          flush=True)

    train_ds = SIDDMediumPaired(train_pairs, patch_size=args.patch_size, augment=True,
                                full_image_eval=False)
    val_ds = SIDDMediumPaired(val_pairs, patch_size=args.patch_size, augment=False,
                              full_image_eval=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )

    print('[model] Building raw NAFNet-width64 ...', flush=True)
    model = build_nafnet_raw().to(device)
    load_pretrained(model, args.pretrained)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'[model] Parameters: {n_params / 1e6:.1f} M', flush=True)

    ema = ModelEMA(model, decay=args.ema_decay)
    print(f'[ema] Initialized EMA shadow (decay={args.ema_decay}).', flush=True)

    use_fp16 = args.fp16
    use_bf16 = args.bf16 and not args.fp16
    autocast_dtype = torch.float16 if use_fp16 else (torch.bfloat16 if use_bf16 else torch.float32)
    grad_scaler = torch.amp.GradScaler('cuda', enabled=use_fp16)
    print(f'[amp] autocast_dtype={autocast_dtype}, fp16={use_fp16}, bf16={use_bf16}', flush=True)

    criterion = PSNRLoss(loss_weight=1.0).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.iters, eta_min=args.eta_min,
    )

    compiled_model = model
    if args.compile and not args.smoke_test:
        try:
            print('[compile] torch.compile(model, mode="max-autotune", fullgraph=False) ...',
                  flush=True)
            compiled_model = torch.compile(model, mode='max-autotune', fullgraph=False)
            print('[compile] First few iters will be slow (compile warmup, ~2-3 min).',
                  flush=True)
        except Exception as e:
            print(f'[compile] FAILED ({type(e).__name__}: {e}). Falling back to eager.',
                  flush=True)
            compiled_model = model
    else:
        if args.smoke_test:
            print('[compile] Skipped (smoke-test mode).', flush=True)
        else:
            print('[compile] Disabled (--compile not set).', flush=True)

    train_log_path = Path(args.log_dir) / 'finetune_train.log'
    csv_path = Path(args.log_dir) / 'finetune_metrics.csv'
    csv = CSVLogger(csv_path,
                    ['iter', 'loss', 'val_psnr', 'lr', 'time_per_iter_ms',
                     'vram_alloc_gb', 'vram_peak_gb'])
    train_log = open(train_log_path, 'a')
    train_log.write(f'\n==== Run @ {datetime.datetime.utcnow().isoformat()}Z ====\n')
    train_log.write(f'args: {json.dumps({k: str(v) for k, v in vars(args).items()})}\n')
    train_log.flush()

    if args.smoke_test:
        print('[smoke] Running smoke test (NO optimizer step) ...', flush=True)
        try:
            it = iter(train_loader)
            noisy, gt = next(it)
            print(f'[smoke] Got batch: noisy.shape={tuple(noisy.shape)} dtype={noisy.dtype} '
                  f'gt.shape={tuple(gt.shape)} dtype={gt.dtype}', flush=True)
            print(f'[smoke] noisy stats: min={noisy.min():.3f} max={noisy.max():.3f} '
                  f'mean={noisy.mean():.3f}', flush=True)
            print(f'[smoke] gt    stats: min={gt.min():.3f} max={gt.max():.3f} '
                  f'mean={gt.mean():.3f}', flush=True)
        except Exception as e:
            print(f'[smoke] Data pipeline FAILED: {type(e).__name__}: {e}', flush=True)
            sys.exit(1)

        noisy = noisy.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        model.eval()
        with torch.no_grad():
            if use_fp16 or use_bf16:
                with torch.amp.autocast(device_type='cuda', dtype=autocast_dtype):
                    pred = compiled_model(noisy)
                pred = pred.float()
            else:
                pred = compiled_model(noisy)
            loss = criterion(pred, gt)
        with torch.no_grad():
            pred_u8 = (pred.clamp(0, 1) * 255).round().to(torch.uint8).float()
            gt_u8 = (gt * 255).round().to(torch.uint8).float()
            mse_d = ((pred_u8 - gt_u8) ** 2).mean(dim=(1, 2, 3))
            psnr_d = 10.0 * torch.log10((255.0 ** 2) / (mse_d + 1e-12))

            ns_u8 = (noisy * 255).round().to(torch.uint8).float()
            mse_n = ((ns_u8 - gt_u8) ** 2).mean(dim=(1, 2, 3))
            psnr_n = 10.0 * torch.log10((255.0 ** 2) / (mse_n + 1e-12))
        print(f'[smoke] PSNRLoss value: {loss.item():.6f}', flush=True)
        print(f'[smoke] noisy PSNR     (batch mean): {psnr_n.mean().item():.3f} dB', flush=True)
        print(f'[smoke] denoised PSNR  (batch mean): {psnr_d.mean().item():.3f} dB', flush=True)
        print(f'[smoke] delta (denoised - noisy):    {(psnr_d - psnr_n).mean().item():+.3f} dB',
              flush=True)
        if device == 'cuda':
            print(f'[smoke] VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB '
                  f'(peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB)', flush=True)
        print('[smoke] PASS (no optimizer step performed).', flush=True)
        return

    print(f'[train] Starting fine-tune: {args.iters} iters, '
          f'bs={args.batch_size}, lr={args.lr} -> {args.eta_min} (cosine)',
          flush=True)

    best_val_psnr = -1.0
    best_iter = -1
    cur_iter = 0
    iter_t = time.time()
    model.train()

    def cycle(loader):
        while True:
            for batch in loader:
                yield batch
    train_iter = cycle(train_loader)

    while cur_iter < args.iters:
        noisy, gt = next(train_iter)
        noisy = noisy.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_bf16 or use_fp16:
            with torch.amp.autocast(device_type='cuda', dtype=autocast_dtype):
                pred = compiled_model(noisy)
                loss = criterion(pred.float(), gt)
        else:
            pred = compiled_model(noisy)
            loss = criterion(pred, gt)

        if use_fp16:
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        scheduler.step()
        ema.update(model)
        cur_iter += 1

        if cur_iter % args.log_every == 0 or cur_iter == 1:
            torch.cuda.synchronize() if device == 'cuda' else None
            dt = (time.time() - iter_t) / args.log_every if cur_iter > 1 else (time.time() - iter_t)
            iter_t = time.time()
            cur_lr = optimizer.param_groups[0]['lr']
            vram_a = torch.cuda.memory_allocated() / 1e9 if device == 'cuda' else 0.0
            vram_p = torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0.0
            msg = (f'[iter {cur_iter:6d}/{args.iters}] loss={loss.item():.4f} '
                   f'lr={cur_lr:.2e} {dt * 1000:.0f}ms/iter '
                   f'VRAM={vram_a:.1f}/{vram_p:.1f} GB')
            print(msg, flush=True)
            train_log.write(msg + '\n')
            train_log.flush()

        if cur_iter % args.val_every == 0 or cur_iter == args.iters:
            raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.state_dict(), strict=True)
            model.eval()
            t_val = time.time()
            val_psnr = quick_val(model, val_loader, device=device, use_bf16=use_bf16)
            val_dt = time.time() - t_val
            model.load_state_dict(raw_state, strict=True)
            model.train()
            del raw_state

            cur_lr = optimizer.param_groups[0]['lr']
            vram_a = torch.cuda.memory_allocated() / 1e9 if device == 'cuda' else 0.0
            vram_p = torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0.0
            msg = (f'[val   {cur_iter:6d}/{args.iters}] val_psnr={val_psnr:.4f} dB '
                   f'({val_dt:.1f} s, {len(val_ds)} pairs)')
            print(msg, flush=True)
            train_log.write(msg + '\n')
            train_log.flush()
            csv.log(iter=cur_iter, loss=f'{loss.item():.4f}',
                    val_psnr=f'{val_psnr:.4f}',
                    lr=f'{cur_lr:.3e}',
                    time_per_iter_ms='',
                    vram_alloc_gb=f'{vram_a:.2f}',
                    vram_peak_gb=f'{vram_p:.2f}')

            if val_psnr > best_val_psnr:
                best_val_psnr = val_psnr
                best_iter = cur_iter
                best_path = Path(args.out_dir) / 'NAFNet_finetune_best.pth'
                save_ckpt(
                    best_path,
                    raw_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    ema_state_dict={k: v.detach().cpu() for k, v in ema.state_dict().items()},
                    iter_n=cur_iter,
                    extra={'best_val_psnr': best_val_psnr},
                )
                msg = f'[best  {cur_iter:6d}/{args.iters}] NEW best val_psnr={best_val_psnr:.4f} dB (saved)'
                print(msg, flush=True)
                train_log.write(msg + '\n')
                train_log.flush()

            iter_t = time.time()
        else:
            if cur_iter % args.log_every == 0:
                cur_lr = optimizer.param_groups[0]['lr']
                vram_a = torch.cuda.memory_allocated() / 1e9 if device == 'cuda' else 0.0
                vram_p = torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0.0
                csv.log(iter=cur_iter, loss=f'{loss.item():.4f}',
                        val_psnr='',
                        lr=f'{cur_lr:.3e}',
                        time_per_iter_ms='',
                        vram_alloc_gb=f'{vram_a:.2f}',
                        vram_peak_gb=f'{vram_p:.2f}')

        if cur_iter % args.save_every == 0 and cur_iter < args.iters:
            ckpt_path = Path(args.out_dir) / f'NAFNet_finetune_iter{cur_iter}.pth'
            save_ckpt(
                ckpt_path,
                raw_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                ema_state_dict={k: v.detach().cpu() for k, v in ema.state_dict().items()},
                iter_n=cur_iter,
            )

    final_path = Path(args.out_dir) / f'NAFNet_finetune_iter{cur_iter}.pth'
    save_ckpt(
        final_path,
        raw_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        ema_state_dict={k: v.detach().cpu() for k, v in ema.state_dict().items()},
        iter_n=cur_iter,
        extra={'final': True},
    )
    print(f'[train] Done. Best val_psnr={best_val_psnr:.4f} dB at iter {best_iter}.', flush=True)
    train_log.write(f'[train] Done. Best val_psnr={best_val_psnr:.4f} dB at iter {best_iter}.\n')
    train_log.flush()

    if args.final_mat_val:
        print('[mat-val] Running EMA model on full .mat val set (1280 blocks) ...',
              flush=True)
        best_path = Path(args.out_dir) / 'NAFNet_finetune_best.pth'
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
            model.load_state_dict(best_ckpt['params_ema'], strict=True)
            print(f'[mat-val] Loaded BEST EMA from {best_path} (iter={best_ckpt.get("iter")}).',
                  flush=True)
        else:
            model.load_state_dict(ema.state_dict(), strict=True)
            print('[mat-val] Using in-memory final EMA (no best ckpt found).', flush=True)
        model.eval()
        mat_psnr = mat_validation(
            model, args.val_noisy, args.val_gt,
            batch_size=32, device=device, use_bf16=use_bf16)
        print(f'[mat-val] full 1280-block val PSNR (NO TLC) = {mat_psnr:.4f} dB', flush=True)
        train_log.write(f'[mat-val] full 1280-block val PSNR (NO TLC) = {mat_psnr:.4f} dB\n')
        train_log.flush()

    train_log.close()
    print('[done] Phase 4 fine-tune complete.', flush=True)

if __name__ == '__main__':
    main()
