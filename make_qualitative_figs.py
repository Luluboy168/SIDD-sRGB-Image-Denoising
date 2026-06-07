import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from tqdm import tqdm

from basicsr.models.archs.NAFNet_arch import NAFNet
from basicsr.models.archs.restormer_arch import Restormer
from basicsr.models.archs.CGNet_arch import CascadedGaze
from basicsr.models.archs.local_arch import Local_Base

class NAFNetLocal(Local_Base, NAFNet):
    def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False, **kwargs):
        Local_Base.__init__(self)
        NAFNet.__init__(self, *args, **kwargs)
        N, C, H, W = train_size
        base_size = (int(H * 1.5), int(W * 1.5))
        self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)

class CascadedGazeLocal(Local_Base, CascadedGaze):
    def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False, **kwargs):
        Local_Base.__init__(self)
        CascadedGaze.__init__(self, *args, **kwargs)
        N, C, H, W = train_size
        base_size = (int(H * 1.5), int(W * 1.5))
        self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)

PROJECT = Path(os.environ.get('VRDL_ROOT', Path(__file__).resolve().parent)).resolve()
W_NAF = PROJECT / "weights" / "NAFNet-SIDD-width64.pth"
W_RES = PROJECT / "weights" / "Restormer_SIDD.pth"
W_CG = PROJECT / "weights" / "CGNet_SIDD.pth"
VAL_NOISY = PROJECT / "data" / "ValidationNoisyBlocksSrgb.mat"
VAL_GT = PROJECT / "data" / "ValidationGtBlocksSrgb.mat"
FIG_DIR = PROJECT / "figures"
LOG_DIR = PROJECT / "logs"
FIG_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

W_ENS = {"naf": 0.30, "res": 0.40, "cg": 0.30}

BATCH = int(sys.argv[sys.argv.index("--batch-size") + 1]) if "--batch-size" in sys.argv else 6

def load_state(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "params" in ckpt:
        return ckpt["params"]
    if isinstance(ckpt, dict) and "params_ema" in ckpt:
        return ckpt["params_ema"]
    return ckpt

def load_mat(path, key):
    try:
        import scipy.io as sio
        arr = sio.loadmat(str(path))[key]
        return np.ascontiguousarray(arr)
    except (NotImplementedError, ValueError):
        import h5py
        with h5py.File(str(path), "r") as f:
            arr = np.array(f[key])
        arr = np.transpose(arr, tuple(range(arr.ndim - 1, -1, -1)))
        return np.ascontiguousarray(arr)

def psnr_uint8(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return 99.0
    return 10.0 * np.log10(255.0 ** 2 / mse)

def grad_mag_map(gt_block):
    g = gt_block.astype(np.float64).mean(axis=2)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return np.sqrt(gx ** 2 + gy ** 2)

def texture_score(gt_block):
    g = gt_block.astype(np.float64).mean(axis=2)
    lap = (
        -4.0 * g
        + np.roll(g, 1, 0) + np.roll(g, -1, 0)
        + np.roll(g, 1, 1) + np.roll(g, -1, 1)
    )
    lap = lap[1:-1, 1:-1]
    return float(lap.var())

def best_zoom_window(gt_block, win=64):
    gm = grad_mag_map(gt_block)
    H, W = gm.shape
    integ = np.zeros((H + 1, W + 1), dtype=np.float64)
    integ[1:, 1:] = np.cumsum(np.cumsum(gm, axis=0), axis=1)
    best_val = -1.0
    best_rc = (0, 0)
    step = 8
    for r0 in range(0, H - win + 1, step):
        for c0 in range(0, W - win + 1, step):
            s = (integ[r0 + win, c0 + win] - integ[r0, c0 + win]
                 - integ[r0 + win, c0] + integ[r0, c0])
            if s > best_val:
                best_val = s
                best_rc = (r0, c0)
    return best_rc

def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    free_b, total_b = (torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0))
    print(f"[fig] device: {device} ({gpu_name}) torch {torch.__version__}", flush=True)
    print(f"[fig] free VRAM at start: {free_b / 1e9:.2f} / {total_b / 1e9:.2f} GB", flush=True)
    print(f"[fig] batch size: {BATCH}", flush=True)

    print("[fig] building NAFNet-w64+TLC ...", flush=True)
    naf = NAFNetLocal(
        img_channel=3, width=64,
        enc_blk_nums=[2, 2, 4, 8], middle_blk_num=12, dec_blk_nums=[2, 2, 2, 2],
        train_size=(1, 3, 256, 256), fast_imp=False,
    )
    r = naf.load_state_dict(load_state(W_NAF), strict=True)
    print(f"[fig]   NAFNet loaded (missing={len(r.missing_keys)} unexpected={len(r.unexpected_keys)})", flush=True)
    naf.eval().to(device)

    print("[fig] building Restormer ...", flush=True)
    res = Restormer(
        inp_channels=3, out_channels=3, dim=48,
        num_blocks=[4, 6, 6, 8], num_refinement_blocks=4, heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66, bias=False, LayerNorm_type="BiasFree",
        dual_pixel_task=False,
    )
    r = res.load_state_dict(load_state(W_RES), strict=True)
    print(f"[fig]   Restormer loaded (missing={len(r.missing_keys)} unexpected={len(r.unexpected_keys)})", flush=True)
    res.eval().to(device)

    print("[fig] building CGNet (CascadedGaze)+TLC ...", flush=True)
    cg = CascadedGazeLocal(
        img_channel=3, width=60,
        enc_blk_nums=[2, 2, 4, 6], middle_blk_num=10, dec_blk_nums=[2, 2, 2, 2],
        GCE_CONVS_nums=[3, 3, 2, 2], train_size=(1, 3, 256, 256), fast_imp=False,
    )
    r = cg.load_state_dict(load_state(W_CG), strict=True)
    print(f"[fig]   CGNet loaded (missing={len(r.missing_keys)} unexpected={len(r.unexpected_keys)})", flush=True)
    cg.eval().to(device)

    print("[fig] loading validation .mat ...", flush=True)
    noisy = load_mat(VAL_NOISY, "ValidationNoisyBlocksSrgb")
    gt = load_mat(VAL_GT, "ValidationGtBlocksSrgb")
    print(f"[fig]   noisy {noisy.shape} {noisy.dtype}   gt {gt.shape} {gt.dtype}", flush=True)
    n_img, n_blk = noisy.shape[0], noisy.shape[1]
    n_total = n_img * n_blk

    noisy_flat = noisy.reshape(n_total, 256, 256, 3)
    gt_flat = gt.reshape(n_total, 256, 256, 3)

    naf_out = np.empty_like(noisy_flat)
    ens_out = np.empty_like(noisy_flat)

    print(f"[fig] running inference over {n_total} blocks (batch={BATCH}) ...", flush=True)
    with torch.no_grad():
        for s in tqdm(range(0, n_total, BATCH), desc="infer"):
            e = min(s + BATCH, n_total)
            chunk = noisy_flat[s:e].astype(np.float32) / 255.0
            x = torch.from_numpy(chunk.transpose(0, 3, 1, 2)).contiguous().to(device)

            y_naf = naf(x).clamp(0, 1)
            y_res = res(x).clamp(0, 1)
            y_cg = cg(x).clamp(0, 1)

            naf_cpu = y_naf.cpu().numpy().astype(np.float64)
            res_cpu = y_res.cpu().numpy().astype(np.float64)
            cg_cpu = y_cg.cpu().numpy().astype(np.float64)

            naf_hwc = naf_cpu.transpose(0, 2, 3, 1)
            naf_out[s:e] = np.round(np.clip(naf_hwc, 0.0, 1.0) * 255.0).astype(np.uint8)

            acc = (W_ENS["naf"] * naf_cpu + W_ENS["res"] * res_cpu + W_ENS["cg"] * cg_cpu)
            acc = np.clip(acc, 0.0, 1.0).transpose(0, 2, 3, 1)
            ens_out[s:e] = np.round(acc * 255.0).astype(np.uint8)

    if device.type == "cuda":
        torch.cuda.synchronize()

    print("[fig] computing per-block PSNR ...", flush=True)
    rows = []
    noisy_psnr_all = np.empty(n_total)
    naf_psnr_all = np.empty(n_total)
    ens_psnr_all = np.empty(n_total)
    for k in range(n_total):
        gtk = gt_flat[k]
        np_n = psnr_uint8(noisy_flat[k], gtk)
        np_a = psnr_uint8(naf_out[k], gtk)
        np_e = psnr_uint8(ens_out[k], gtk)
        noisy_psnr_all[k] = np_n
        naf_psnr_all[k] = np_a
        ens_psnr_all[k] = np_e
        img_idx = k // n_blk
        blk_idx = k % n_blk
        rows.append((img_idx, blk_idx, np_n, np_a, np_e, np_e - np_a))

    csv_path = LOG_DIR / "qualitative_psnr.csv"
    with open(csv_path, "w") as f:
        f.write("img_idx,block_idx,noisy_psnr,nafnet_psnr,ensemble_psnr,ensemble_minus_nafnet\n")
        for (ii, bb, nn, aa, ee, dd) in rows:
            f.write(f"{ii},{bb},{nn:.6f},{aa:.6f},{ee:.6f},{dd:.6f}\n")
    print(f"[fig] wrote {csv_path}", flush=True)

    delta_all = ens_psnr_all - naf_psnr_all

    mask_ok = ens_psnr_all > 38.0
    if not mask_ok.any():
        mask_ok = ens_psnr_all > np.percentile(ens_psnr_all, 50)
    cand1 = np.where(mask_ok)[0]
    row1 = int(cand1[np.argmin(noisy_psnr_all[cand1])])

    order_delta = np.argsort(-delta_all)
    row2 = int(next(k for k in order_delta if k != row1))

    tex_scores = np.array([texture_score(gt_flat[k]) for k in range(n_total)])
    top_tex = np.argsort(-tex_scores)[:50]
    used = {row1, row2}
    row3 = None
    for k in top_tex:
        k = int(k)
        if k in used:
            continue
        if delta_all[k] > 0:
            row3 = k
            break
    if row3 is None:
        for k in top_tex:
            k = int(k)
            if k not in used:
                row3 = k
                break
    if row3 is None:
        for k in order_delta:
            k = int(k)
            if k not in used:
                row3 = k
                break

    selected = [row1, row2, row3]
    row_labels = ["Heavy noise", "Ensemble gain", "Fine texture"]
    sel_names = ["heavy noise", "ensemble gain", "fine texture"]

    print("[fig] selected blocks:", flush=True)
    for tag, k in zip(sel_names, selected):
        ii, bb = k // n_blk, k % n_blk
        print(f"   {tag:14s} idx={k:4d} img={ii:2d} block={bb:2d}  "
              f"noisy={noisy_psnr_all[k]:.2f}  NAFNet={naf_psnr_all[k]:.2f}  "
              f"ensemble={ens_psnr_all[k]:.2f}  delta={delta_all[k]:+.3f}", flush=True)

    zoom_rc = {k: best_zoom_window(gt_flat[k], 64) for k in selected}

    col_titles = ["Noisy", "NAFNet (Phase 1)", "Ensemble (Phase 3)", "Ground Truth"]
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for ri, k in enumerate(selected):
        gtk = gt_flat[k]
        imgs = [noisy_flat[k], naf_out[k], ens_out[k], gtk]
        psnrs = [noisy_psnr_all[k], naf_psnr_all[k], ens_psnr_all[k], None]
        r0, c0 = zoom_rc[k]
        for ci in range(4):
            ax = axes[ri, ci]
            ax.imshow(imgs[ci])
            ax.set_xticks([])
            ax.set_yticks([])
            if psnrs[ci] is None:
                ax.set_title(col_titles[ci], fontsize=11)
            else:
                ax.set_title(f"{col_titles[ci]}\n{psnrs[ci]:.2f} dB", fontsize=11)
            ax.add_patch(Rectangle((c0, r0), 64, 64, linewidth=1.6,
                                   edgecolor="red", facecolor="none"))
        axes[ri, 0].set_ylabel(row_labels[ri], fontsize=12, fontweight="bold",
                               rotation=90, labelpad=12)
    fig.suptitle("SIDD sRGB Validation - Qualitative Denoising Comparison", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out1 = FIG_DIR / "qualitative_comparison.png"
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] wrote {out1}", flush=True)

    fig2, axes2 = plt.subplots(3, 4, figsize=(13, 10))
    for ri, k in enumerate(selected):
        r0, c0 = zoom_rc[k]
        gtk = gt_flat[k]
        crops = {
            "noisy": noisy_flat[k][r0:r0 + 64, c0:c0 + 64],
            "naf": naf_out[k][r0:r0 + 64, c0:c0 + 64],
            "ens": ens_out[k][r0:r0 + 64, c0:c0 + 64],
            "gt": gtk[r0:r0 + 64, c0:c0 + 64],
        }
        local_psnr = [
            psnr_uint8(crops["noisy"], crops["gt"]),
            psnr_uint8(crops["naf"], crops["gt"]),
            psnr_uint8(crops["ens"], crops["gt"]),
            None,
        ]
        crop_list = [crops["noisy"], crops["naf"], crops["ens"], crops["gt"]]
        for ci in range(4):
            ax = axes2[ri, ci]
            ax.imshow(crop_list[ci], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if local_psnr[ci] is None:
                ax.set_title(col_titles[ci], fontsize=11)
            else:
                ax.set_title(f"{col_titles[ci]}\n{local_psnr[ci]:.2f} dB", fontsize=11)
        axes2[ri, 0].set_ylabel(row_labels[ri], fontsize=12, fontweight="bold",
                                rotation=90, labelpad=12)
    fig2.suptitle("SIDD sRGB Validation - 64x64 Detail Zoom (nearest-neighbor)", fontsize=14)
    fig2.tight_layout(rect=[0, 0, 1, 0.97])
    out2 = FIG_DIR / "qualitative_zoom.png"
    fig2.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"[fig] wrote {out2}", flush=True)

    mean_noisy = float(noisy_psnr_all.mean())
    mean_naf = float(naf_psnr_all.mean())
    mean_ens = float(ens_psnr_all.mean())
    mean_delta = float(delta_all.mean())
    n_improved = int((delta_all > 0).sum())
    pct_improved = 100.0 * n_improved / n_total

    def fmt_row(label, k):
        ii, bb = k // n_blk, k % n_blk
        return (f"{label} img={ii} block={bb}  "
                f"noisy={noisy_psnr_all[k]:.2f}  NAFNet={naf_psnr_all[k]:.2f}  "
                f"ensemble={ens_psnr_all[k]:.2f}  (delta {delta_all[k]:+.2f})")

    print("\n" + "=" * 70, flush=True)
    print("SELECTED BLOCKS:", flush=True)
    print(fmt_row("Row 1 (heavy noise):  ", selected[0]), flush=True)
    print(fmt_row("Row 2 (ensemble gain):", selected[1]), flush=True)
    print(fmt_row("Row 3 (fine texture): ", selected[2]), flush=True)
    print(f"GLOBAL STATS ({n_total} blocks):", flush=True)
    print(f"  mean noisy PSNR:    {mean_noisy:.2f}", flush=True)
    print(f"  mean NAFNet PSNR:   {mean_naf:.2f}", flush=True)
    print(f"  mean ensemble PSNR: {mean_ens:.2f}", flush=True)
    print(f"  mean (ensemble - NAFNet): {mean_delta:+.3f}", flush=True)
    print(f"  blocks where ensemble > NAFNet: {n_improved} / {n_total} ({pct_improved:.0f}%)", flush=True)
    print("=" * 70, flush=True)
    print(f"[fig] total wall time: {time.time() - t_start:.1f} s", flush=True)
    print(f"[fig] PRECISE mean_ensemble_psnr={mean_ens:.4f}  pct_improved={pct_improved:.2f}", flush=True)

if __name__ == "__main__":
    main()
