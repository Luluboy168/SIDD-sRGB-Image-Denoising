#!/usr/bin/env python3
import os
import sys
import time
from pathlib import Path

PROJECT = Path(os.environ.get('VRDL_ROOT', Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(PROJECT / 'code'))

import numpy as np
import scipy.io as sio
import torch

from infer_tta import (
    build_model,
    _ensemble_variants,
    compute_psnr_uint8,
)

VAL_NOISY = PROJECT / 'data' / 'ValidationNoisyBlocksSrgb.mat'
VAL_GT = PROJECT / 'data' / 'ValidationGtBlocksSrgb.mat'
WEIGHTS = PROJECT / 'weights' / 'NAFNet-SIDD-width64.pth'

BATCH_SIZE = 32

AUG_LABELS = [
    'identity',
    'hflip',
    'rot90',
    'rot90+flip',
    'rot180',
    'rot180+flip',
    'rot270',
    'rot270+flip',
]

PRINT_ORDER = [
    'identity', 'rot90', 'rot180', 'rot270',
    'hflip', 'rot90+flip', 'rot180+flip', 'rot270+flip',
]

def load_full_val():
    val_noisy = sio.loadmat(str(VAL_NOISY))['ValidationNoisyBlocksSrgb']
    val_gt = sio.loadmat(str(VAL_GT))['ValidationGtBlocksSrgb']
    assert val_noisy.shape == val_gt.shape == (40, 32, 256, 256, 3), \
        f'unexpected val shape: {val_noisy.shape} / {val_gt.shape}'
    assert val_noisy.dtype == np.uint8 and val_gt.dtype == np.uint8
    n_img, n_blk = val_noisy.shape[0], val_noisy.shape[1]
    noisy_flat = val_noisy.reshape(n_img * n_blk, 256, 256, 3)
    gt_flat = val_gt.reshape(n_img * n_blk, 256, 256, 3)
    print(f'[data] val noisy/gt shape={val_noisy.shape} dtype={val_noisy.dtype} '
          f'-> flattened {noisy_flat.shape[0]} blocks '
          f'({n_img} images x {n_blk} blocks)', flush=True)
    return noisy_flat, gt_flat, n_img, n_blk

@torch.no_grad()
def run():
    t_start = time.time()
    print(f'[env] torch={torch.__version__} '
          f'cuda_available={torch.cuda.is_available()}', flush=True)
    if torch.cuda.is_available():
        print(f'[env] device={torch.cuda.get_device_name(0)} '
              f'capability={torch.cuda.get_device_capability(0)}', flush=True)
    cuda = torch.cuda.is_available()

    model = build_model(str(WEIGHTS))

    noisy_flat, gt_flat, n_img, n_blk = load_full_val()
    N = noisy_flat.shape[0]
    assert N == 1280, f'expected 1280 blocks, got {N}'

    pairs = _ensemble_variants('x8')
    assert len(pairs) == len(AUG_LABELS) == 8

    noisy_t = (torch.from_numpy(noisy_flat)
               .permute(0, 3, 1, 2).contiguous()
               .float().div_(255.0))

    aug_psnr_sum = {lab: 0.0 for lab in AUG_LABELS}
    x8_psnr_sum = 0.0

    n_batches = (N + BATCH_SIZE - 1) // BATCH_SIZE
    print(f'[run] {len(AUG_LABELS)} augmentations x {N} blocks, '
          f'batch={BATCH_SIZE} ({n_batches} batches/aug). fp32, no AMP.', flush=True)

    for bi in range(n_batches):
        lo = bi * BATCH_SIZE
        hi = min(lo + BATCH_SIZE, N)
        xb = noisy_t[lo:hi]
        if cuda:
            xb = xb.cuda(non_blocking=True)
        gt_b = gt_flat[lo:hi].astype(np.float64)

        x8_accum = torch.zeros_like(xb, dtype=torch.float64)

        for (fwd, inv), lab in zip(pairs, AUG_LABELS):
            t = fwd(xb)
            y = model(t)
            y = inv(y)
            yd = y.double()
            x8_accum += yd

            yq = yd.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
            yq_np = yq.permute(0, 2, 3, 1).contiguous().cpu().numpy()
            for k in range(yq_np.shape[0]):
                aug_psnr_sum[lab] += compute_psnr_uint8(yq_np[k], gt_b[k])

        avg = (x8_accum / float(len(pairs)))
        avgq = avg.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        avgq_np = avgq.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        for k in range(avgq_np.shape[0]):
            x8_psnr_sum += compute_psnr_uint8(avgq_np[k], gt_b[k])

        if (bi + 1) % 5 == 0 or bi == n_batches - 1:
            print(f'  [batch {bi + 1}/{n_batches}] blocks {lo}-{hi - 1} done '
                  f'({time.time() - t_start:.1f}s elapsed)', flush=True)

    aug_psnr_mean = {lab: aug_psnr_sum[lab] / N for lab in AUG_LABELS}
    x8_psnr_mean = x8_psnr_sum / N
    identity_mean = aug_psnr_mean['identity']

    elapsed = time.time() - t_start
    print(f'\n[done] all augmentations measured in {elapsed:.1f}s '
          f'({elapsed / (8 * N) * 1000:.2f} ms/forward avg)\n', flush=True)

    print('PER-AUGMENTATION PSNR (full 1280-block validation set):')
    for lab in PRINT_ORDER:
        m = aug_psnr_mean[lab]
        if lab == 'identity':
            print(f'  {lab:<13s} : {m:.3f} dB   (baseline)')
        else:
            d = m - identity_mean
            print(f'  {lab:<13s} : {m:.3f} dB   (delta vs identity: {d:+.3f})')
    print('  ----')
    dx8 = x8_psnr_mean - identity_mean
    print(f'  {"x8 TTA average":<13s}: {x8_psnr_mean:.3f} dB   '
          f'(delta vs identity: {dx8:+.3f})   <-- the key number')

    print('\n--- extra precision (5 decimals) ---')
    for lab in PRINT_ORDER:
        print(f'  {lab:<13s} : {aug_psnr_mean[lab]:.5f} dB')
    print(f'  identity      : {identity_mean:.5f} dB   (baseline, repeated)')
    print(f'  x8 TTA avg    : {x8_psnr_mean:.5f} dB')
    print(f'  x8 delta      : {dx8:+.5f} dB')

    verdict = 'ABOVE (TTA HELPS)' if dx8 > 0 else 'BELOW (TTA HURTS)'
    print(f'\nCONCLUSION: x8 TTA average is {verdict} identity '
          f'({x8_psnr_mean:.3f} vs {identity_mean:.3f} dB, '
          f'delta {dx8:+.3f} dB) on the full 1280-block validation set.')
    if identity_mean > 40.5:
        print(f'[WARN] identity mean {identity_mean:.3f} dB looks too high '
              f'(~41 = image-0-only bug). Expected ~39.5-40.1 on full val. '
              f'INVESTIGATE sampling!')
    else:
        print(f'[OK] identity mean {identity_mean:.3f} dB is in the expected '
              f'full-val range (~39.5-40.1 dB), NOT the image-0-only ~41.07.')
    print(f'[OK] values span all {n_img} images x {n_blk} blocks = {N} blocks.')

if __name__ == '__main__':
    run()
