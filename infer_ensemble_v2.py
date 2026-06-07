#!/usr/bin/env python3
import os
import sys
import time
import base64
import datetime
import argparse
import json
import importlib
from pathlib import Path

PROJECT = Path(os.environ.get('VRDL_ROOT', Path(__file__).resolve().parent)).resolve()
NAFNET_REPO = PROJECT / 'code' / 'NAFNet'
RESTORMER_REPO = PROJECT / 'code' / 'Restormer'
CGNET_REPO = PROJECT / 'code' / 'CascadedGaze'
KBNET_REPO = PROJECT / 'code' / 'KBNet'
MAMBAIR_REPO = PROJECT / 'code' / 'MambaIR' / 'realDenoising'

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import pandas as pd

def _ensure_arch_installed():
    candidates = []
    for p in sys.path:
        p = Path(p)
        cand = p / 'basicsr' / 'models' / 'archs'
        if (cand / 'NAFNet_arch.py').exists() and (cand / '__init__.py').exists():
            candidates.append(cand)
    if not candidates:
        raise RuntimeError(
            'Could not find the venv basicsr/models/archs/ directory with '
            'NAFNet_arch.py. Has Phase 1/2 arch-install been done?')
    archs_dir = candidates[0]

    to_link = [
        (RESTORMER_REPO / 'basicsr' / 'models' / 'archs' / 'restormer_arch.py',
         archs_dir / 'restormer_arch.py'),
        (CGNET_REPO / 'basicsr' / 'models' / 'archs' / 'CGNet_arch.py',
         archs_dir / 'CGNet_arch.py'),
    ]
    if (KBNET_REPO / 'basicsr' / 'models' / 'archs' / 'kbnet_s_arch.py').exists():
        to_link += [
            (KBNET_REPO / 'basicsr' / 'models' / 'archs' / 'kbnet_s_arch.py',
             archs_dir / 'kbnet_s_arch.py'),
            (KBNET_REPO / 'basicsr' / 'models' / 'archs' / 'kbnet_l_arch.py',
             archs_dir / 'kbnet_l_arch.py'),
            (KBNET_REPO / 'basicsr' / 'models' / 'archs' / 'kb_utils.py',
             archs_dir / 'kb_utils.py'),
        ]
    for src, dst in to_link:
        if not src.exists():
            continue
        if dst.exists() or dst.is_symlink():
            continue
        try:
            dst.symlink_to(src)
            print(f'[arch-install] Symlinked {dst.name} -> {src}', flush=True)
        except OSError as e:
            import shutil
            shutil.copy2(src, dst)
            print(f'[arch-install] Symlink failed ({e}), copied {src.name}', flush=True)
    return archs_dir

def _extract_state(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state, used_key = None, 'raw_state_dict'
    if isinstance(ckpt, dict):
        for key in ['params_ema', 'params', 'state_dict', 'model']:
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                used_key = key
                break
    if state is None:
        state = ckpt
    state = {k.replace('module.', ''): v for k, v in state.items()}
    return used_key, state

def _load_state(model, ckpt_path, name, strict=True):
    used_key, state = _extract_state(ckpt_path)
    res = model.load_state_dict(state, strict=strict)
    print(f'[{name}] load_state_dict (key={used_key}, strict={strict}, '
          f'missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)})',
          flush=True)
    return res

def build_nafnet(weights_path, base_size_factor=1.5):
    print(f'[nafnet] Building NAFNet-width64 + TLC (base_size_factor={base_size_factor}) ...',
          flush=True)
    from basicsr.models.archs.NAFNet_arch import NAFNet
    from basicsr.models.archs.local_arch import Local_Base

    class NAFNetLocal(Local_Base, NAFNet):
        def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False,
                     base_size_factor=1.5, **kwargs):
            Local_Base.__init__(self)
            NAFNet.__init__(self, *args, **kwargs)
            N, C, H, W = train_size
            base_size = (int(H * base_size_factor), int(W * base_size_factor))
            self.eval()
            self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)

    model = NAFNetLocal(
        img_channel=3, width=64,
        enc_blk_nums=[2, 2, 4, 8],
        middle_blk_num=12,
        dec_blk_nums=[2, 2, 2, 2],
        train_size=(1, 3, 256, 256),
        fast_imp=False,
        base_size_factor=base_size_factor,
    )
    _load_state(model, weights_path, 'nafnet', strict=True)
    model.eval()
    return model

def build_restormer(weights_path):
    print('[restormer] Building Restormer (real denoising, BiasFree) ...', flush=True)
    from basicsr.models.archs.restormer_arch import Restormer
    model = Restormer(
        inp_channels=3, out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type='BiasFree',
        dual_pixel_task=False,
    )
    _load_state(model, weights_path, 'restormer', strict=True)
    model.eval()
    return model

def build_cgnet(weights_path, base_size_factor=1.5):
    print(f'[cgnet] Building CGNet (CascadedGaze) + TLC (base_size_factor={base_size_factor}) ...',
          flush=True)
    from basicsr.models.archs.CGNet_arch import CascadedGaze
    from basicsr.models.archs.local_arch import Local_Base

    class CascadedGazeLocal(Local_Base, CascadedGaze):
        def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False,
                     base_size_factor=1.5, **kwargs):
            Local_Base.__init__(self)
            CascadedGaze.__init__(self, *args, **kwargs)
            N, C, H, W = train_size
            base_size = (int(H * base_size_factor), int(W * base_size_factor))
            self.eval()
            with torch.no_grad():
                self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)

    model = CascadedGazeLocal(
        img_channel=3,
        width=60,
        enc_blk_nums=[2, 2, 4, 6],
        middle_blk_num=10,
        dec_blk_nums=[2, 2, 2, 2],
        GCE_CONVS_nums=[3, 3, 2, 2],
        train_size=(1, 3, 256, 256),
        fast_imp=False,
        base_size_factor=base_size_factor,
    )
    _load_state(model, weights_path, 'cgnet', strict=True)
    model.eval()
    return model

def build_kbnet(weights_path):
    print('[kbnet] Building KBNet_s ...', flush=True)
    from basicsr.models.archs.kbnet_s_arch import KBNet_s
    model = KBNet_s(
        img_channel=3, width=64,
        middle_blk_num=12,
        enc_blk_nums=[2, 2, 4, 8],
        dec_blk_nums=[2, 2, 2, 2],
        lightweight=False, ffn_scale=2,
    )
    used_key, state = _extract_state(weights_path)
    res = model.load_state_dict(state, strict=False)
    if len(res.missing_keys) > 0 or len(res.unexpected_keys) > 0:
        model = KBNet_s(
            img_channel=3, width=64,
            middle_blk_num=12,
            enc_blk_nums=[2, 2, 4, 8],
            dec_blk_nums=[2, 2, 2, 2],
            lightweight=True, ffn_scale=1.5,
        )
        res2 = model.load_state_dict(state, strict=False)
        if len(res2.missing_keys) > 0 or len(res2.unexpected_keys) > 0:
            raise RuntimeError(
                f'[kbnet] Checkpoint at {weights_path} matches neither '
                f'KBNet_s(default) nor KBNet_s(lightweight). '
                f'Got missing={len(res2.missing_keys)} unexpected={len(res2.unexpected_keys)} '
                f'with lightweight. First missing: {res2.missing_keys[:3]}, '
                f'first unexpected: {res2.unexpected_keys[:3]}')
        print('[kbnet] Loaded as KBNet_s(lightweight=True, ffn_scale=1.5)', flush=True)
    else:
        print('[kbnet] Loaded as KBNet_s(default)', flush=True)
    model.eval()
    return model

def build_mambair(weights_path):
    print('[mambair] Building MambaIRUNet ...', flush=True)
    mambair_basicsr = MAMBAIR_REPO / 'basicsr' / 'models' / 'archs'
    if not mambair_basicsr.exists():
        raise RuntimeError(f'MambaIR repo missing at {MAMBAIR_REPO}')
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'mambair_arch', str(mambair_basicsr / 'mambairunet_arch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    MambaIRUNet = mod.MambaIRUNet

    model = MambaIRUNet(
        inp_channels=3, out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        mlp_ratio=1.5,
        bias=False,
        dual_pixel_task=False,
    )
    _load_state(model, weights_path, 'mambair', strict=True)
    model.eval()
    return model

class MirrorPadWrap(nn.Module):
    def __init__(self, model, pad=32):
        super().__init__()
        self.model = model
        self.pad = int(pad)

    def forward(self, x):
        if self.pad <= 0:
            return self.model(x)
        p = self.pad
        x_p = F.pad(x, [p, p, p, p], mode='reflect')
        y_p = self.model(x_p)
        return y_p[..., p:-p, p:-p].contiguous()

def base_size_for_factor(factor):
    return (int(256 * factor), int(256 * factor))

def factor_from_base_size_px(px):
    return px / 256.0

def model_supports_tlc(name):
    return name in ('nafnet', 'cgnet')

@torch.no_grad()
def model_forward_fp(model_name, model, x_uint8, bf16_heavy=False):
    x = x_uint8.float().div_(255.0)
    use_bf16 = bf16_heavy and model_name in ('restormer', 'mambair')
    if use_bf16:
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            y = model(x)
        y = y.float()
    else:
        y = model(x).float()
    return y.clamp(0.0, 1.0)

@torch.no_grad()
def ensemble_forward_uniform(models, x_uint8, bf16_heavy=False):
    x = x_uint8.float().div_(255.0)
    accum = torch.zeros_like(x, dtype=torch.float64)
    n = 0
    for name, m in models:
        if bf16_heavy and name in ('restormer', 'mambair'):
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                y = m(x)
            y = y.float()
        else:
            y = m(x).float()
        accum.add_(y.clamp(0.0, 1.0).double())
        n += 1
    accum.div_(n)
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    return accum.to(torch.uint8)

@torch.no_grad()
def ensemble_forward_scalar(models, weights, x_uint8, bf16_heavy=False):
    assert len(models) == len(weights), f'{len(models)} models vs {len(weights)} weights'
    x = x_uint8.float().div_(255.0)
    accum = torch.zeros_like(x, dtype=torch.float64)
    total_w = 0.0
    for (name, m), w in zip(models, weights):
        if w == 0.0:
            continue
        if bf16_heavy and name in ('restormer', 'mambair'):
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                y = m(x)
            y = y.float()
        else:
            y = m(x).float()
        accum.add_(y.clamp(0.0, 1.0).double(), alpha=float(w))
        total_w += float(w)
    accum.div_(total_w)
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    return accum.to(torch.uint8)

@torch.no_grad()
def ensemble_forward_ensir(models, lut, x_uint8, bf16_heavy=False):
    K = len(models)
    b_bins = int(lut['bins'])
    w_lut = lut['weights']
    assert w_lut.shape == (b_bins, 3, K), f'LUT shape mismatch: {w_lut.shape} vs {(b_bins, 3, K)}'

    x_fp = x_uint8.float().div_(255.0)
    idx = (x_uint8.long() * b_bins // 256).clamp_(0, b_bins - 1)

    w_lut_t = torch.as_tensor(w_lut, dtype=torch.float32, device=x_uint8.device)
    B, C, H, W = x_uint8.shape
    accum = torch.zeros((B, C, H, W), dtype=torch.float64, device=x_uint8.device)
    weight_accum = torch.zeros((B, C, H, W), dtype=torch.float64, device=x_uint8.device)

    per_model_fp32 = []
    for name, m in models:
        if bf16_heavy and name in ('restormer', 'mambair'):
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                y = m(x_fp)
            y = y.float()
        else:
            y = m(x_fp).float()
        per_model_fp32.append(y.clamp(0.0, 1.0))

    for k, y_k in enumerate(per_model_fp32):
        wk_channels = []
        for c in range(C):
            wk_c = w_lut_t[:, c, k][idx[:, c, :, :]]
            wk_channels.append(wk_c)
        wk = torch.stack(wk_channels, dim=1)
        accum.add_((y_k * wk).double())
        weight_accum.add_(wk.double())

    accum.div_(weight_accum.clamp_min_(1e-12))
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    return accum.to(torch.uint8)

def load_mat_to_cuda(path, key, device='cuda'):
    arr = sio.loadmat(path)[key]
    assert arr.dtype == np.uint8, f'{path} dtype is {arr.dtype}, expected uint8'
    t = torch.from_numpy(arr)
    if device.startswith('cuda'):
        t = t.to(device, non_blocking=True)
    return t

def blocks_to_nchw(blocks_uint8):
    return blocks_uint8.permute(0, 3, 1, 2).contiguous()

def compute_psnr_uint8(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse <= 0:
        return float('inf')
    return 10.0 * np.log10((255.0 ** 2) / mse)

def stride_by_image_indices(n_images, blocks_per_image, total_images=40, total_per_image=32):
    n_images = min(n_images, total_images)
    blocks_per_image = min(blocks_per_image, total_per_image)
    for r in range(blocks_per_image):
        for i in range(n_images):
            yield (i, r)

def gather_sanity_blocks(val_noisy_gpu, val_gt_gpu, n_images, blocks_per_image):
    idxs = list(stride_by_image_indices(n_images, blocks_per_image))
    i_idx = torch.tensor([i for (i, j) in idxs], dtype=torch.long, device=val_noisy_gpu.device)
    j_idx = torch.tensor([j for (i, j) in idxs], dtype=torch.long, device=val_noisy_gpu.device)
    noisy = val_noisy_gpu[i_idx, j_idx]
    gt = val_gt_gpu[i_idx, j_idx]
    return blocks_to_nchw(noisy), blocks_to_nchw(gt), idxs

def _gpu_uint8_to_numpy(t):
    return t.permute(0, 2, 3, 1).contiguous().cpu().numpy()

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['test', 'tlc-sweep', 'sanity',
                                      'ensir-fit', 'weight-search', 'submit'],
                   default='sanity')
    p.add_argument('--batch-size', type=int, default=16,
                   help='Block batch size per ensemble forward (default 32). '
                        '5090 should handle 64.')
    p.add_argument('--pad', type=int, default=32,
                   help='Mirror-pad px per side (improvement A; default 32 -> 320x320).')
    p.add_argument('--nafnet-weights', default=str(PROJECT / 'weights' / 'NAFNet-SIDD-width64.pth'))
    p.add_argument('--restormer-weights', default=str(PROJECT / 'weights' / 'Restormer_SIDD.pth'))
    p.add_argument('--cgnet-weights', default=str(PROJECT / 'weights' / 'CGNet_SIDD.pth'))
    p.add_argument('--kbnet-weights', default=str(PROJECT / 'weights' / 'KBNet_SIDD.pth'))
    p.add_argument('--mambair-weights', default=str(PROJECT / 'weights' / 'MambaIR_SIDD.pth'))
    p.add_argument('--benchmark', default=str(PROJECT / 'data' / 'BenchmarkNoisyBlocksSrgb.mat'))
    p.add_argument('--val-noisy', default=str(PROJECT / 'data' / 'ValidationNoisyBlocksSrgb.mat'))
    p.add_argument('--val-gt', default=str(PROJECT / 'data' / 'ValidationGtBlocksSrgb.mat'))
    p.add_argument('--out-csv', default=str(PROJECT / 'submissions' / 'SubmitSrgb_phase5_v2.csv'))
    p.add_argument('--log-csv', default=str(PROJECT / 'submissions' / 'log.csv'))
    p.add_argument('--runtime-log', default=str(PROJECT / 'logs' / 'phase5_v2_runtime.txt'))
    p.add_argument('--weights-json', default=str(PROJECT / 'weights' / 'ensemble_weights_v2.json'))
    p.add_argument('--tlc-config', default=str(PROJECT / 'weights' / 'tlc_config.json'))
    p.add_argument('--ensir-lut', default=str(PROJECT / 'weights' / 'ensir_lut.npz'))
    p.add_argument('--sanity-images', type=int, default=10)
    p.add_argument('--sanity-blocks-per-image', type=int, default=4)
    p.add_argument('--grid-step', type=float, default=0.1)
    p.add_argument('--force-submit', action='store_true')
    p.add_argument('--compile', action='store_true',
                   help='torch.compile(mode=max-autotune) per model.')
    p.add_argument('--bf16-heavy', action='store_true', default=False,
                   help='bf16 autocast for Restormer/MambaIR (default OFF). '
                        'Saves ~30%% VRAM on Restormer with ~no PSNR loss. '
                        'Disabled by default to preserve Phase 3 parity.')
    p.add_argument('--fp32-all', dest='bf16_heavy', action='store_false',
                   help='Force fp32 for all models (overrides --bf16-heavy).')
    p.add_argument('--use-ensir', action='store_true', default=True,
                   help='Use EnsIR LUT in sanity/submit modes if available (default).')
    p.add_argument('--no-ensir', dest='use_ensir', action='store_false')
    p.add_argument('--skip-kbnet', action='store_true',
                   help='Force-skip KBNet even if weights are present.')
    p.add_argument('--skip-mambair', action='store_true',
                   help='Force-skip MambaIR even if weights are present.')
    p.add_argument('--ensir-bins', type=int, default=32,
                   help='Number of intensity bins for EnsIR LUT (default 32).')
    p.add_argument('--ensir-l2-reg', type=float, default=1e-3,
                   help='Tikhonov regularization for per-bin LSQ (default 1e-3).')
    return p.parse_args()

CANONICAL_ORDER = ['nafnet', 'restormer', 'cgnet', 'kbnet', 'mambair']

def build_all(args, do_compile=False, tlc_factors=None):
    if tlc_factors is None:
        tlc_factors = {}
    models = []
    t0 = time.time()

    nafnet_factor = tlc_factors.get('nafnet', 1.5)
    nafnet = build_nafnet(args.nafnet_weights, base_size_factor=nafnet_factor).cuda()
    if torch.cuda.is_available():
        vram = torch.cuda.memory_allocated() / 1e9
        print(f'[vram] after NAFNet: {vram:.2f} GB allocated', flush=True)
    models.append(('nafnet', MirrorPadWrap(nafnet, pad=args.pad)))

    restormer = build_restormer(args.restormer_weights).cuda()
    if torch.cuda.is_available():
        vram = torch.cuda.memory_allocated() / 1e9
        print(f'[vram] after Restormer: {vram:.2f} GB allocated', flush=True)
    models.append(('restormer', MirrorPadWrap(restormer, pad=args.pad)))

    cgnet_factor = tlc_factors.get('cgnet', 1.5)
    cgnet = build_cgnet(args.cgnet_weights, base_size_factor=cgnet_factor).cuda()
    if torch.cuda.is_available():
        vram = torch.cuda.memory_allocated() / 1e9
        print(f'[vram] after CGNet: {vram:.2f} GB allocated', flush=True)
    models.append(('cgnet', MirrorPadWrap(cgnet, pad=args.pad)))

    if not args.skip_kbnet and os.path.exists(args.kbnet_weights):
        try:
            kbnet = build_kbnet(args.kbnet_weights).cuda()
            if torch.cuda.is_available():
                vram = torch.cuda.memory_allocated() / 1e9
                print(f'[vram] after KBNet: {vram:.2f} GB allocated', flush=True)
            models.append(('kbnet', MirrorPadWrap(kbnet, pad=args.pad)))
        except Exception as e:
            print(f'[kbnet] SKIPPED: {type(e).__name__}: {e}', flush=True)
    else:
        if args.skip_kbnet:
            print('[kbnet] SKIPPED: --skip-kbnet given', flush=True)
        else:
            print(f'[kbnet] SKIPPED: weights not found at {args.kbnet_weights}', flush=True)

    if not args.skip_mambair and os.path.exists(args.mambair_weights):
        try:
            importlib.import_module('mamba_ssm.ops.selective_scan_interface')
            mambair = build_mambair(args.mambair_weights).cuda()
            if torch.cuda.is_available():
                vram = torch.cuda.memory_allocated() / 1e9
                print(f'[vram] after MambaIR: {vram:.2f} GB allocated', flush=True)
            models.append(('mambair', MirrorPadWrap(mambair, pad=args.pad)))
        except Exception as e:
            print(f'[mambair] SKIPPED: {type(e).__name__}: {e}', flush=True)
    else:
        if args.skip_mambair:
            print('[mambair] SKIPPED: --skip-mambair given', flush=True)
        else:
            print(f'[mambair] SKIPPED: weights not found at {args.mambair_weights}', flush=True)

    print(f'[build] {len(models)} models built+loaded+moved to CUDA in {time.time() - t0:.1f} s '
          f'(names: {[n for n, _ in models]})', flush=True)

    if do_compile:
        for i, (name, m) in enumerate(models):
            print(f'[compile] torch.compile({name}, mode=max-autotune) ...', flush=True)
            try:
                models[i] = (name, torch.compile(m, mode='max-autotune'))
            except Exception as e:
                print(f'[compile] {name}: torch.compile FAILED ({type(e).__name__}: {e}). '
                      f'Falling back to eager.', flush=True)
    return models

def load_tlc_config(path):
    if not os.path.exists(path):
        return {}
    with open(path, 'r') as f:
        d = json.load(f)
    return {name: float(d[name]['factor'])
            for name in ('nafnet', 'cgnet') if name in d}

def run_test_mode(args):
    tlc_factors = load_tlc_config(args.tlc_config)
    print('[test] Smoke test: build all available models + forward dummy batch ...',
          flush=True)
    tlc_str = repr(tlc_factors) if tlc_factors else '(uniform 1.5, defaults)'
    print(f'[test] TLC factors: {tlc_str}', flush=True)
    models = build_all(args, do_compile=False, tlc_factors=tlc_factors)

    B = args.batch_size
    H = W = 256
    print(f'[test] Generating dummy uint8 batch of shape ({B},3,{H},{W}) on cuda ...',
          flush=True)
    torch.manual_seed(0)
    dummy = torch.randint(0, 256, (B, 3, H, W), dtype=torch.uint8, device='cuda')

    for name, m in models:
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            y = model_forward_fp(name, m, dummy, bf16_heavy=args.bf16_heavy)
        torch.cuda.synchronize()
        dt = time.time() - t0
        mem = torch.cuda.memory_allocated() / 1e9
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f'[test] {name:10s}: forward OK, out_shape={tuple(y.shape)} '
              f'dtype={y.dtype} elapsed={dt * 1000:.0f} ms '
              f'alloc={mem:.2f} GB peak={peak:.2f} GB', flush=True)

    print('[test] Mirror-pad mechanical check (identity wrapper) ...', flush=True)

    class IdentityNet(nn.Module):
        def forward(self, x):
            return x
    idn = IdentityNet().cuda()
    wrap = MirrorPadWrap(idn, pad=args.pad).cuda()
    rng = torch.linspace(0, 1, 256, device='cuda').expand(1, 3, 256, 256)
    out_pad = wrap(rng)
    diff = (out_pad - rng).abs().max().item()
    print(f'[test] MirrorPadWrap(identity) max-diff vs input: {diff:.3e} '
          f'(expected ~0)', flush=True)
    assert diff < 1e-6, f'MirrorPadWrap not transparent on identity: max diff {diff}'

    print('[test] Running ensemble forward (uniform weights) ...', flush=True)
    torch.cuda.synchronize()
    t0 = time.time()
    out = ensemble_forward_uniform(models, dummy, bf16_heavy=args.bf16_heavy)
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f'[test] ensemble  : forward OK, out_shape={tuple(out.shape)} '
          f'dtype={out.dtype} elapsed={dt * 1000:.0f} ms peak_alloc={peak:.2f} GB',
          flush=True)
    print('[test] PASS', flush=True)

def run_tlc_sweep_mode(args):
    print('[tlc-sweep] Loading validation .mat onto GPU ...', flush=True)
    val_noisy = load_mat_to_cuda(args.val_noisy, 'ValidationNoisyBlocksSrgb')
    val_gt = load_mat_to_cuda(args.val_gt, 'ValidationGtBlocksSrgb')
    assert val_noisy.shape == val_gt.shape == (40, 32, 256, 256, 3)

    noisy_nchw, gt_nchw, idxs = gather_sanity_blocks(
        val_noisy, val_gt, args.sanity_images, args.sanity_blocks_per_image)
    B = noisy_nchw.shape[0]
    gt_np = _gpu_uint8_to_numpy(gt_nchw)
    print(f'[tlc-sweep] Using {B} val blocks (stride-by-image)', flush=True)

    factor_list = [0.5, 0.75, 0.875, 1.0, 1.25, 1.5, 1.75, 2.0]
    results = {'nafnet': {}, 'cgnet': {}}

    print('', flush=True)
    print('[tlc-sweep] NAFNet sweep ...', flush=True)
    for factor in factor_list:
        nafnet = build_nafnet(args.nafnet_weights, base_size_factor=factor).cuda()
        m = MirrorPadWrap(nafnet, pad=args.pad)
        psnrs = []
        for start in range(0, B, args.batch_size):
            end = min(start + args.batch_size, B)
            sub = noisy_nchw[start:end]
            y = model_forward_fp('nafnet', m, sub, bf16_heavy=args.bf16_heavy)
            u8 = y.mul(255.0).round().to(torch.uint8)
            u8_np = _gpu_uint8_to_numpy(u8)
            gt_sub = gt_np[start:end]
            for k in range(end - start):
                psnrs.append(compute_psnr_uint8(u8_np[k], gt_sub[k]))
        psnr_mean = float(np.mean(psnrs))
        bs_px = int(256 * factor)
        results['nafnet'][f'{factor:.3f}'] = {'base_size_px': bs_px, 'psnr': psnr_mean}
        print(f'[tlc-sweep] nafnet factor={factor:.3f} '
              f'(base_size={bs_px}px) -> {psnr_mean:.4f} dB', flush=True)
        del nafnet, m
        torch.cuda.empty_cache()

    print('', flush=True)
    print('[tlc-sweep] CGNet sweep ...', flush=True)
    for factor in factor_list:
        cgnet = build_cgnet(args.cgnet_weights, base_size_factor=factor).cuda()
        m = MirrorPadWrap(cgnet, pad=args.pad)
        psnrs = []
        for start in range(0, B, args.batch_size):
            end = min(start + args.batch_size, B)
            sub = noisy_nchw[start:end]
            y = model_forward_fp('cgnet', m, sub, bf16_heavy=args.bf16_heavy)
            u8 = y.mul(255.0).round().to(torch.uint8)
            u8_np = _gpu_uint8_to_numpy(u8)
            gt_sub = gt_np[start:end]
            for k in range(end - start):
                psnrs.append(compute_psnr_uint8(u8_np[k], gt_sub[k]))
        psnr_mean = float(np.mean(psnrs))
        bs_px = int(256 * factor)
        results['cgnet'][f'{factor:.3f}'] = {'base_size_px': bs_px, 'psnr': psnr_mean}
        print(f'[tlc-sweep] cgnet  factor={factor:.3f} '
              f'(base_size={bs_px}px) -> {psnr_mean:.4f} dB', flush=True)
        del cgnet, m
        torch.cuda.empty_cache()

    best = {}
    for name in ('nafnet', 'cgnet'):
        best_factor = max(results[name].keys(), key=lambda f: results[name][f]['psnr'])
        best[name] = {
            'factor': float(best_factor),
            'base_size_px': results[name][best_factor]['base_size_px'],
            'psnr': results[name][best_factor]['psnr'],
        }
        bs_px_print = best[name]['base_size_px']
        ps_print = best[name]['psnr']
        print(f'[tlc-sweep] BEST {name}: factor={best_factor} '
              f'base_size={bs_px_print}px PSNR={ps_print:.4f}',
              flush=True)

    Path(args.tlc_config).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'best': best,
        'all_results': results,
        'n_val_blocks': B,
        'pad': args.pad,
        'bf16_heavy': args.bf16_heavy,
        'timestamp_utc': datetime.datetime.utcnow().isoformat() + 'Z',
    }
    for name in ('nafnet', 'cgnet'):
        payload[name] = best[name]
    with open(args.tlc_config, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'[tlc-sweep] Wrote {args.tlc_config}', flush=True)

def cache_per_model_outputs(models, noisy_nchw, batch_size, bf16_heavy):
    B = noisy_nchw.shape[0]
    out = {name: torch.empty((B, 3, 256, 256), dtype=torch.float32) for (name, _) in models}
    for start in tqdm(range(0, B, batch_size), desc='[cache]', mininterval=1.0):
        end = min(start + batch_size, B)
        sub = noisy_nchw[start:end]
        for name, m in models:
            y = model_forward_fp(name, m, sub, bf16_heavy=bf16_heavy)
            out[name][start:end] = y.cpu()
    return out

def per_model_psnrs_from_cache(cache, gt_np):
    res = {}
    B = gt_np.shape[0]
    for name, y in cache.items():
        u8 = (y.clamp(0, 1) * 255.0).round().to(torch.uint8)
        u8_np = u8.permute(0, 2, 3, 1).contiguous().numpy()
        res[name] = float(np.mean([compute_psnr_uint8(u8_np[k], gt_np[k]) for k in range(B)]))
    return res

def uniform_ensemble_psnr_from_cache(cache, gt_np):
    B = gt_np.shape[0]
    names = list(cache.keys())
    accum = torch.zeros((B, 3, 256, 256), dtype=torch.float64)
    for nm in names:
        accum.add_(cache[nm].double())
    accum.div_(len(names))
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    u8_np = accum.to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()
    return float(np.mean([compute_psnr_uint8(u8_np[k], gt_np[k]) for k in range(B)]))

def scalar_weighted_psnr_from_cache(cache, names_order, weights, gt_np):
    B = gt_np.shape[0]
    accum = torch.zeros((B, 3, 256, 256), dtype=torch.float64)
    total_w = 0.0
    for nm, w in zip(names_order, weights):
        if w == 0.0:
            continue
        accum.add_(cache[nm].double(), alpha=float(w))
        total_w += float(w)
    if total_w <= 0:
        return float('nan')
    accum.div_(total_w)
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    u8_np = accum.to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()
    return float(np.mean([compute_psnr_uint8(u8_np[k], gt_np[k]) for k in range(B)]))

def run_sanity_mode(args):
    tlc_factors = load_tlc_config(args.tlc_config)
    tlc_str = repr(tlc_factors) if tlc_factors else '(defaults 1.5)'
    print(f'[sanity] TLC factors loaded: {tlc_str}', flush=True)
    models = build_all(args, do_compile=args.compile, tlc_factors=tlc_factors)

    print('[sanity] Loading validation .mat onto GPU ...', flush=True)
    val_noisy = load_mat_to_cuda(args.val_noisy, 'ValidationNoisyBlocksSrgb')
    val_gt = load_mat_to_cuda(args.val_gt, 'ValidationGtBlocksSrgb')
    assert val_noisy.shape == val_gt.shape == (40, 32, 256, 256, 3)

    noisy_nchw, gt_nchw, idxs = gather_sanity_blocks(
        val_noisy, val_gt, args.sanity_images, args.sanity_blocks_per_image)
    B = noisy_nchw.shape[0]
    gt_np = _gpu_uint8_to_numpy(gt_nchw)
    noisy_np = _gpu_uint8_to_numpy(noisy_nchw)
    noisy_baseline = float(np.mean(
        [compute_psnr_uint8(noisy_np[k], gt_np[k]) for k in range(B)]))

    print(f'[sanity] {B} val blocks, batch_size={args.batch_size}, pad={args.pad}', flush=True)
    cache = cache_per_model_outputs(models, noisy_nchw, args.batch_size, args.bf16_heavy)
    per_model = per_model_psnrs_from_cache(cache, gt_np)
    uniform_psnr = uniform_ensemble_psnr_from_cache(cache, gt_np)

    print('', flush=True)
    print(f'Noisy baseline                  {B}-block val PSNR: {noisy_baseline:.4f} dB',
          flush=True)
    for name in [n for n, _ in models]:
        print(f'Single-forward {name:11s}      {B}-block val PSNR: {per_model[name]:.4f} dB',
              flush=True)
    print(f'Ensemble (uniform 1/{len(models)})              '
          f'{B}-block val PSNR: {uniform_psnr:.4f} dB', flush=True)

    ensir_psnr = None
    if args.use_ensir and os.path.exists(args.ensir_lut):
        try:
            lut_npz = np.load(args.ensir_lut, allow_pickle=True)
            lut = {'bins': int(lut_npz['bins']),
                   'weights': lut_npz['weights'],
                   'names': list(lut_npz['names'])}
            lut_names = lut['names']
            current = [n for n, _ in models]
            if list(lut_names) == current:
                ensir_psnr = ensir_psnr_from_cache_and_noisy(
                    cache, current, lut, noisy_nchw, gt_np)
                lb = lut['bins']
                print(f'Ensemble (EnsIR LUT, {lb} bins) '
                      f'{B}-block val PSNR: {ensir_psnr:.4f} dB', flush=True)
            else:
                print(f'[sanity] WARN: EnsIR LUT names {lut_names} mismatch '
                      f'current models {current}; not applying LUT.', flush=True)
        except Exception as e:
            print(f'[sanity] EnsIR LUT load failed: {type(e).__name__}: {e}', flush=True)

    scalar_psnr = None
    if os.path.exists(args.weights_json):
        try:
            with open(args.weights_json, 'r') as f:
                cfg = json.load(f)
            order = cfg['order']
            weights = [float(w) for w in cfg['weights']]
            current = [n for n, _ in models]
            if order == current:
                scalar_psnr = scalar_weighted_psnr_from_cache(cache, order, weights, gt_np)
                print(f'Ensemble (scalar weights {tuple(round(w, 2) for w in weights)}) '
                      f'{B}-block val PSNR: {scalar_psnr:.4f} dB', flush=True)
            else:
                print(f'[sanity] WARN: weights JSON order {order} mismatch '
                      f'current models {current}; not applying.', flush=True)
        except Exception as e:
            print(f'[sanity] weights JSON load failed: {type(e).__name__}: {e}',
                  flush=True)

    best_single = max(per_model.values())
    best_name = max(per_model.keys(), key=lambda k: per_model[k])
    delta_uniform = uniform_psnr - best_single
    print('', flush=True)
    print(f'Best single model: {best_name} @ {best_single:.4f} dB', flush=True)
    print(f'Ensemble (uniform) delta vs best single:           {delta_uniform:+.4f} dB',
          flush=True)
    if ensir_psnr is not None:
        print(f'Ensemble (EnsIR)   delta vs best single:           '
              f'{ensir_psnr - best_single:+.4f} dB', flush=True)
    if scalar_psnr is not None:
        print(f'Ensemble (scalar)  delta vs best single:           '
              f'{scalar_psnr - best_single:+.4f} dB', flush=True)

    return {
        'per_model': per_model,
        'uniform': uniform_psnr,
        'ensir': ensir_psnr,
        'scalar': scalar_psnr,
        'best_single': best_single,
        'best_name': best_name,
        'noisy_baseline': noisy_baseline,
        'cache': cache,
        'noisy_nchw': noisy_nchw,
        'gt_np': gt_np,
        'model_names': [n for n, _ in models],
        'n_models': len(models),
        'n_blocks': B,
        'models': models,
    }

def _project_to_simplex_vec(v):
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1
    rho = np.where(u - cssv / (np.arange(n) + 1) > 0)[0]
    if len(rho) == 0:
        return np.ones(n) / n
    rho = rho[-1]
    theta = cssv[rho] / (rho + 1)
    return np.maximum(v - theta, 0.0)

def _lsq_simplex(Y, g, l2_reg):
    N, K = Y.shape
    if N < K + 1:
        return np.ones(K) / K
    A = Y.T @ Y + l2_reg * np.eye(K)
    b = Y.T @ g + l2_reg / K
    KK = np.zeros((K + 1, K + 1))
    KK[:K, :K] = A
    KK[:K, K] = 1.0
    KK[K, :K] = 1.0
    rhs = np.zeros(K + 1)
    rhs[:K] = b
    rhs[K] = 1.0
    try:
        sol = np.linalg.solve(KK, rhs)
        w = sol[:K]
    except np.linalg.LinAlgError:
        return np.ones(K) / K
    if (w >= -1e-10).all():
        return np.clip(w, 0.0, 1.0) / max(np.clip(w, 0.0, 1.0).sum(), 1e-12)
    return _project_to_simplex_vec(w)

def ensir_psnr_from_cache_and_noisy(cache, names_order, lut, noisy_nchw, gt_np):
    B = gt_np.shape[0]
    b_bins = lut['bins']
    w_lut = lut['weights']

    if isinstance(noisy_nchw, torch.Tensor):
        noisy_cpu = noisy_nchw.detach().cpu()
    else:
        noisy_cpu = noisy_nchw
    bin_idx = (noisy_cpu.long() * b_bins // 256).clamp_(0, b_bins - 1).numpy()

    accum = np.zeros((B, 3, 256, 256), dtype=np.float64)
    weight_accum = np.zeros((B, 3, 256, 256), dtype=np.float64)
    for k, name in enumerate(names_order):
        y_k = cache[name].clamp(0, 1).numpy()
        wk = np.zeros((B, 3, 256, 256), dtype=np.float64)
        for c in range(3):
            wk[:, c, :, :] = w_lut[bin_idx[:, c, :, :], c, k]
        accum += y_k.astype(np.float64) * wk
        weight_accum += wk
    np.clip(weight_accum, 1e-12, None, out=weight_accum)
    accum /= weight_accum
    np.clip(accum, 0.0, 1.0, out=accum)
    u8 = (accum * 255.0).round().astype(np.uint8)
    u8_np = u8.transpose(0, 2, 3, 1)
    return float(np.mean([compute_psnr_uint8(u8_np[k], gt_np[k]) for k in range(B)]))

def run_ensir_fit_mode(args):
    tlc_factors = load_tlc_config(args.tlc_config)
    tlc_str = repr(tlc_factors) if tlc_factors else '(defaults 1.5)'
    print(f'[ensir-fit] TLC factors: {tlc_str}', flush=True)
    models = build_all(args, do_compile=args.compile, tlc_factors=tlc_factors)
    model_names = [n for n, _ in models]
    K = len(models)
    print(f'[ensir-fit] {K} models: {model_names}', flush=True)

    print('[ensir-fit] Loading FULL validation .mat onto GPU ...', flush=True)
    val_noisy = load_mat_to_cuda(args.val_noisy, 'ValidationNoisyBlocksSrgb')
    val_gt = load_mat_to_cuda(args.val_gt, 'ValidationGtBlocksSrgb')
    assert val_noisy.shape == val_gt.shape == (40, 32, 256, 256, 3)
    val_noisy_flat = val_noisy.reshape(-1, 256, 256, 3)
    val_gt_flat = val_gt.reshape(-1, 256, 256, 3)
    noisy_nchw = blocks_to_nchw(val_noisy_flat)
    gt_nchw = blocks_to_nchw(val_gt_flat)
    B = noisy_nchw.shape[0]
    print(f'[ensir-fit] Caching per-model outputs over {B} blocks ...', flush=True)

    cache = cache_per_model_outputs(models, noisy_nchw, args.batch_size, args.bf16_heavy)
    print(f'[ensir-fit] Cache built ({K} models x {B} blocks).', flush=True)

    bins = args.ensir_bins
    noisy_cpu = noisy_nchw.cpu().numpy()
    gt_cpu = gt_nchw.cpu().numpy()
    bin_idx = (noisy_cpu.astype(np.int64) * bins // 256).clip(0, bins - 1)
    print(f'[ensir-fit] Solving per-bin per-channel LSQ '
          f'({bins} bins x 3 channels = {bins * 3} systems) ...', flush=True)
    w_lut = np.zeros((bins, 3, K), dtype=np.float32)
    for c in range(3):
        bin_idx_c = bin_idx[:, c, :, :].reshape(-1)
        gt_c = gt_cpu[:, c, :, :].reshape(-1).astype(np.float64) / 255.0
        y_cands = []
        for name in model_names:
            y_c = cache[name][:, c, :, :].clamp(0, 1).numpy().reshape(-1).astype(np.float64)
            y_cands.append(y_c)
        Y_all = np.stack(y_cands, axis=1)
        for b in range(bins):
            mask = bin_idx_c == b
            n_pix = int(mask.sum())
            if n_pix < 50:
                w_lut[b, c, :] = 1.0 / K
                continue
            Y = Y_all[mask]
            g = gt_c[mask]
            if n_pix > 200_000:
                rs = np.random.default_rng(b * 3 + c)
                sel = rs.choice(n_pix, 200_000, replace=False)
                Y = Y[sel]
                g = g[sel]
            w = _lsq_simplex(Y, g, args.ensir_l2_reg)
            w_lut[b, c, :] = w.astype(np.float32)
        print(f'[ensir-fit] channel {c}: bins fitted ({c + 1}/3)', flush=True)

    Path(args.ensir_lut).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.ensir_lut,
             bins=bins,
             weights=w_lut,
             names=np.array(model_names),
             l2_reg=args.ensir_l2_reg,
             n_blocks=B,
             timestamp_utc=datetime.datetime.utcnow().isoformat() + 'Z')
    print(f'[ensir-fit] Saved {args.ensir_lut} (shape {w_lut.shape})', flush=True)

    print('', flush=True)
    print('[ensir-fit] Evaluating LUT on stride-by-image sample ...', flush=True)
    n_san_idxs = list(stride_by_image_indices(args.sanity_images, args.sanity_blocks_per_image))
    san_lin = [i * 32 + j for (i, j) in n_san_idxs]
    san_cache = {nm: cache[nm][san_lin] for nm in cache}
    san_noisy = noisy_nchw[san_lin]
    san_gt_np = gt_cpu[san_lin].transpose(0, 2, 3, 1)
    lut = {'bins': bins, 'weights': w_lut, 'names': model_names}
    ens_psnr = ensir_psnr_from_cache_and_noisy(san_cache, model_names, lut, san_noisy, san_gt_np)
    per_model = per_model_psnrs_from_cache(san_cache, san_gt_np)
    uniform_psnr = uniform_ensemble_psnr_from_cache(san_cache, san_gt_np)
    print(f'[ensir-fit] Sample PSNRs ({len(san_lin)} blocks):', flush=True)
    for nm in model_names:
        print(f'  single {nm:11s}: {per_model[nm]:.4f}', flush=True)
    print(f'  uniform 1/{K}      : {uniform_psnr:.4f}', flush=True)
    print(f'  EnsIR LUT         : {ens_psnr:.4f}', flush=True)
    best_single = max(per_model.values())
    print(f'  delta(EnsIR-best) : {ens_psnr - best_single:+.4f}', flush=True)
    print(f'  delta(EnsIR-uni)  : {ens_psnr - uniform_psnr:+.4f}', flush=True)

def simplex_grid_k(K, step):
    n = int(round(1.0 / step))

    def rec(remaining_K, remaining_sum, prefix):
        if remaining_K == 1:
            yield prefix + (remaining_sum / n,)
            return
        for i in range(remaining_sum + 1):
            yield from rec(remaining_K - 1, remaining_sum - i, prefix + (i / n,))
    yield from rec(K, n, ())

def run_weight_search_mode(args):
    s = run_sanity_mode(args)
    cache = s['cache']
    gt_np = s['gt_np']
    model_names = s['model_names']
    K = len(model_names)
    print('', flush=True)
    print(f'[weight-search] Simplex grid (K={K}, step={args.grid_step}) ...', flush=True)
    grid = list(simplex_grid_k(K, args.grid_step))
    print(f'[weight-search] {len(grid)} combos', flush=True)
    pbar = tqdm(total=len(grid), desc='[grid]', mininterval=1.0)
    results = []
    B = gt_np.shape[0]
    Y_stack = torch.stack([cache[nm].double() for nm in model_names], dim=0)
    gt_np_arr = gt_np
    for w in grid:
        weights = torch.tensor(w, dtype=torch.float64).view(-1, 1, 1, 1, 1)
        accum = (Y_stack * weights).sum(0)
        sw = sum(w)
        if sw <= 0:
            pbar.update(1)
            continue
        accum.div_(sw)
        accum.clamp_(0.0, 1.0).mul_(255.0).round_()
        u8_np = accum.to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()
        psnr_val = float(np.mean([compute_psnr_uint8(u8_np[k], gt_np_arr[k]) for k in range(B)]))
        results.append({'weights': w, 'psnr': psnr_val})
        pbar.update(1)
    pbar.close()
    results.sort(key=lambda r: r['psnr'], reverse=True)
    print('', flush=True)
    print(f'[weight-search] Top 10 weight combos ({model_names}):', flush=True)
    for i, r in enumerate(results[:10]):
        ws = ', '.join(f'{x:.2f}' for x in r['weights'])
        marker = '  *' if i == 0 else '   '
        psnr_p = r['psnr']
        print(f'  {marker} ({ws}) -> {psnr_p:.4f} dB', flush=True)
    best = results[0]
    out_json = args.weights_json
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'weights': list(best['weights']),
        'order': model_names,
        'val_psnr': best['psnr'],
        'grid_step': args.grid_step,
        'n_blocks': B,
        'pad': args.pad,
        'timestamp_utc': datetime.datetime.utcnow().isoformat() + 'Z',
    }
    with open(out_json, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'[weight-search] Saved best weights to {out_json}', flush=True)
    return best

def run_submit_mode(args):
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.runtime_log).parent.mkdir(parents=True, exist_ok=True)

    s = run_sanity_mode(args)
    cache = s['cache']
    gt_np = s['gt_np']
    model_names = s['model_names']
    K = len(model_names)
    best_single = s['best_single']

    used_strategy = None
    cfg_psnr = None
    lut = None
    scalar_weights = None

    if args.use_ensir and os.path.exists(args.ensir_lut):
        try:
            lut_npz = np.load(args.ensir_lut, allow_pickle=True)
            lut = {'bins': int(lut_npz['bins']),
                   'weights': lut_npz['weights'],
                   'names': list(lut_npz['names'])}
            if list(lut['names']) == model_names:
                cfg_psnr = ensir_psnr_from_cache_and_noisy(
                    cache, model_names, lut, s['noisy_nchw'], gt_np)
                used_strategy = 'ensir'
            else:
                print('[submit] EnsIR LUT names mismatch; falling through.', flush=True)
                lut = None
        except Exception as e:
            print(f'[submit] EnsIR load failed: {type(e).__name__}: {e}', flush=True)
            lut = None

    if used_strategy is None and os.path.exists(args.weights_json):
        try:
            with open(args.weights_json, 'r') as f:
                cfg = json.load(f)
            if cfg['order'] == model_names:
                scalar_weights = [float(w) for w in cfg['weights']]
                cfg_psnr = scalar_weighted_psnr_from_cache(
                    cache, model_names, scalar_weights, gt_np)
                used_strategy = 'scalar'
            else:
                print('[submit] Scalar weights order mismatch; falling through.',
                      flush=True)
        except Exception as e:
            print(f'[submit] Scalar weights load failed: {type(e).__name__}: {e}',
                  flush=True)

    if used_strategy is None:
        cfg_psnr = s['uniform']
        used_strategy = 'uniform'
        scalar_weights = [1.0 / K] * K

    delta = cfg_psnr - best_single
    print('', flush=True)
    print(f'[submit] Strategy: {used_strategy}', flush=True)
    print(f'[submit] Configured ensemble PSNR: {cfg_psnr:.4f} dB', flush=True)
    bn = s['best_name']
    print(f'[submit] Best single ({bn}): {best_single:.4f} dB', flush=True)
    print(f'[submit] Delta vs best single:    {delta:+.4f} dB', flush=True)
    if delta < 0 and not args.force_submit:
        print(f'[submit] ABORT: ensemble delta {delta:+.4f} dB is NEGATIVE on the '
              f'stride-by-image val sample. Re-run --mode weight-search or '
              f'--mode ensir-fit. Override with --force-submit if you really mean it.',
              flush=True)
        sys.exit(3)

    print('[submit] Freeing sanity stage, re-building models for benchmark ...',
          flush=True)
    del cache, s
    torch.cuda.empty_cache()
    tlc_factors = load_tlc_config(args.tlc_config)
    models = build_all(args, do_compile=args.compile, tlc_factors=tlc_factors)
    assert [n for n, _ in models] == model_names, \
        f'Model order changed between sanity and submit: {[n for n, _ in models]} vs {model_names}'

    print('[bench] Loading benchmark .mat onto GPU ...', flush=True)
    bench = load_mat_to_cuda(args.benchmark, 'BenchmarkNoisyBlocksSrgb')
    assert bench.shape == (40, 32, 256, 256, 3)
    bench_flat = bench.reshape(-1, 256, 256, 3)
    n_total = bench_flat.shape[0]
    bench_nchw = blocks_to_nchw(bench_flat)
    out_blocks_u8 = torch.empty_like(bench_nchw, device='cuda')

    t0 = time.time()
    pbar = tqdm(total=n_total, desc=f'[bench bs={args.batch_size} {used_strategy}]',
                mininterval=1.0)
    for start in range(0, n_total, args.batch_size):
        end = min(start + args.batch_size, n_total)
        sub = bench_nchw[start:end]
        if used_strategy == 'ensir':
            out_blocks_u8[start:end] = ensemble_forward_ensir(
                models, lut, sub, bf16_heavy=args.bf16_heavy)
        elif used_strategy == 'scalar':
            out_blocks_u8[start:end] = ensemble_forward_scalar(
                models, scalar_weights, sub, bf16_heavy=args.bf16_heavy)
        else:
            out_blocks_u8[start:end] = ensemble_forward_uniform(
                models, sub, bf16_heavy=args.bf16_heavy)
        pbar.update(end - start)
    pbar.close()
    elapsed = time.time() - t0
    print(f'[bench] Done. {n_total} blocks in {elapsed:.1f} s '
          f'({elapsed / n_total * 1000:.1f} ms/block)', flush=True)
    assert n_total == 1280

    out_hwc = out_blocks_u8.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    assert out_hwc.shape == (1280, 256, 256, 3) and out_hwc.dtype == np.uint8
    output_blocks_b64 = [base64.b64encode(out_hwc[k].tobytes()).decode('utf-8')
                         for k in range(n_total)]
    df = pd.DataFrame()
    df['ID'] = np.arange(n_total)
    df['BLOCK'] = output_blocks_b64
    df.to_csv(args.out_csv, index=False)
    out_size = os.path.getsize(args.out_csv)
    print(f'[submit] Wrote {args.out_csv} ({out_size / 1e6:.1f} MB)', flush=True)

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    with open(args.runtime_log, 'w') as f:
        f.write(f'phase5_v2 ensemble ({len(model_names)}-model, strategy={used_strategy})\n')
        f.write(f'timestamp_utc: {datetime.datetime.utcnow().isoformat()}Z\n')
        f.write(f'device: {device_name}\n')
        f.write(f'torch: {torch.__version__}\n')
        f.write(f'models: {model_names}\n')
        f.write(f'tlc_factors: {tlc_factors}\n')
        f.write(f'pad: {args.pad}\n')
        f.write(f'bf16_heavy: {args.bf16_heavy}\n')
        f.write(f'batch_size: {args.batch_size}\n')
        if used_strategy == 'scalar':
            f.write(f'scalar_weights: {dict(zip(model_names, [round(w, 4) for w in scalar_weights]))}\n')
        elif used_strategy == 'ensir':
            lb = lut['bins']
            f.write(f'ensir_lut: {args.ensir_lut} (bins={lb})\n')
        f.write(f'val_configured_ensemble_psnr: {cfg_psnr:.4f}\n')
        f.write(f'val_best_single_psnr: {best_single:.4f}\n')
        f.write(f'val_delta_vs_best_single: {delta:+.4f}\n')
        f.write(f'benchmark_elapsed_sec: {elapsed:.2f}\n')
        f.write(f'blocks_per_sec: {n_total / elapsed:.2f}\n')
        f.write(f'out_csv: {args.out_csv}\n')
        f.write(f'out_csv_bytes: {out_size}\n')
    print(f'[log] Wrote runtime log to {args.runtime_log}', flush=True)

    expected_kaggle = cfg_psnr - 0.70
    models_str = '+'.join(model_names)
    cfg_str = (f'models={models_str} '
               f'pad={args.pad} bf16_heavy={args.bf16_heavy} '
               f'strategy={used_strategy} tlc_factors={tlc_factors} '
               f'bs={args.batch_size}')
    log_row = {
        'timestamp': datetime.datetime.utcnow().isoformat() + 'Z',
        'phase': 'phase5_v2',
        'config': cfg_str,
        'val_psnr': cfg_psnr,
        'expected_kaggle_psnr': expected_kaggle,
        'csv_path': args.out_csv,
    }
    log_cols = ['timestamp', 'phase', 'config', 'val_psnr', 'expected_kaggle_psnr', 'csv_path']
    if os.path.exists(args.log_csv):
        log_df = pd.read_csv(args.log_csv)
        log_df = pd.concat([log_df, pd.DataFrame([log_row])], ignore_index=True)
    else:
        log_df = pd.DataFrame([log_row], columns=log_cols)
    log_df.to_csv(args.log_csv, index=False)
    print(f'[log] Appended to {args.log_csv} (expected_kaggle = {expected_kaggle:.3f} dB)',
          flush=True)
    print('[done] Phase 5 v2 ensemble complete.', flush=True)

def main():
    args = parse_args()
    print(f'[env] torch={torch.__version__} cuda_available={torch.cuda.is_available()}',
          flush=True)
    if torch.cuda.is_available():
        print(f'[env] device={torch.cuda.get_device_name(0)} '
              f'capability={torch.cuda.get_device_capability(0)} '
              f'total_mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB',
              flush=True)
    print(f'[env] mode={args.mode} batch_size={args.batch_size} pad={args.pad} '
          f'bf16_heavy={args.bf16_heavy}', flush=True)

    _ensure_arch_installed()

    if args.mode == 'test':
        run_test_mode(args)
    elif args.mode == 'tlc-sweep':
        run_tlc_sweep_mode(args)
    elif args.mode == 'sanity':
        run_sanity_mode(args)
    elif args.mode == 'ensir-fit':
        run_ensir_fit_mode(args)
    elif args.mode == 'weight-search':
        run_weight_search_mode(args)
    elif args.mode == 'submit':
        run_submit_mode(args)
    else:
        raise ValueError(f'Unknown mode: {args.mode}')

if __name__ == '__main__':
    main()
