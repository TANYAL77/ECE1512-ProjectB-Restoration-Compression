# ECE1512 Project B: From image restoration to DNN-based image compression
# Part: DNN-based image restoration, qualitative figures
# Author: Shanni Li, Student ID 1007623886
#
# What this script does:
#   It loads the trained residual CNN from the notebook and makes the figures of the
#   restoration results on the held-out test crops:
#     - one grid per method (JPEG, CNN) for one test crop at every JPEG quality Q
#     - one grid with three test crops at one Q: the crops with the smallest, the
#       median and the largest PSNR gain of the CNN over JPEG
#     - one single image per method and Q, in its own folder

import os
import sys
import csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader

# ---------- settings ----------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

# provided helper code from the project folder
from dataset import JPEGRestorationDataset
from evaluate import load_checkpoint

TEST_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'data_1um_bicubic', 'test')
CHECKPOINT = os.path.join(SCRIPT_DIR, 'runs', 'spatial_only', 'best.pt')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'results_part2')
COMPARISON_DIR = os.path.join(OUTPUT_DIR, 'comparison')
GAINS_CSV = os.path.join(OUTPUT_DIR, 'per_image_gains.csv')

# same evaluation crop size as the notebook
EVAL_PATCH_SIZE = 256
QUALITIES = [10, 15, 20, 25, 30]
# test crop of the per-method grids: the first test crop, as in the notebook
EXAMPLE_INDEX = 0
# quality used to rank the test crops by PSNR gain (the lowest quality in QUALITIES)
RANKING_QUALITY = min(QUALITIES)
BATCH_SIZE = 16
FIGURE_DPI = 200

# SSIM settings: Gaussian window 11x11, sigma 1.5, constants from Wang et al. (2004)
SSIM_WINDOW_SIZE = 11
SSIM_SIGMA = 1.5
SSIM_K1 = 0.01
SSIM_K2 = 0.03


# ---------- metrics (same as in the notebook) ----------
def gaussian_window(size, sigma, channels, device):
    """Normalized 2D Gaussian window, one copy per channel."""
    offsets = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    weights_1d = torch.exp(-offsets ** 2 / (2 * sigma ** 2))
    weights_1d = weights_1d / weights_1d.sum()
    window_2d = weights_1d[:, None] * weights_1d[None, :]
    return window_2d.expand(channels, 1, size, size).contiguous()


def ssim_per_image(pred, target, data_range=1.0):
    """[B] RGB SSIM; only windows that lie fully inside the image are used."""
    pred, target = pred.float(), target.float()
    channels = pred.shape[1]
    window = gaussian_window(SSIM_WINDOW_SIZE, SSIM_SIGMA, channels, pred.device)
    c1 = (SSIM_K1 * data_range) ** 2
    c2 = (SSIM_K2 * data_range) ** 2
    mu_x = F.conv2d(pred, window, groups=channels)
    mu_y = F.conv2d(target, window, groups=channels)
    var_x = torch.clamp(F.conv2d(pred * pred, window, groups=channels) - mu_x ** 2, min=0.0)
    var_y = torch.clamp(F.conv2d(target * target, window, groups=channels) - mu_y ** 2, min=0.0)
    cov_xy = F.conv2d(pred * target, window, groups=channels) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return (numerator / denominator).mean(dim=(1, 2, 3))


def psnr_per_image(pred, target, data_range=1.0):
    """[B] RGB PSNR in dB."""
    mse = ((pred.float() - target.float()) ** 2).mean(dim=(1, 2, 3))
    mse = torch.clamp(mse, min=1e-10)
    return 10.0 * torch.log10(data_range ** 2 / mse)


# ---------- restoration ----------
def choose_device():
    # CUDA if available, otherwise the Apple GPU (MPS), otherwise the CPU
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


@torch.no_grad()
def restore_one(model, quality, index, device):
    """Clean crop, JPEG crop and restored crop of one test image."""
    dataset = JPEGRestorationDataset(TEST_DIR, EVAL_PATCH_SIZE, [quality], train=False)
    degraded, clean, _ = dataset[index]
    restored = model(degraded.unsqueeze(0).to(device))[0].cpu()
    return clean, degraded, restored, dataset.paths[index].name


@torch.no_grad()
def per_image_gains(model, quality, device):
    """PSNR of JPEG and CNN for every test crop at one quality."""
    dataset = JPEGRestorationDataset(TEST_DIR, EVAL_PATCH_SIZE, [quality], train=False)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    rows = []
    for degraded, clean, _ in loader:
        degraded, clean = degraded.to(device), clean.to(device)
        restored = model(degraded)
        jpeg_psnr = psnr_per_image(degraded, clean).cpu()
        cnn_psnr = psnr_per_image(restored, clean).cpu()
        for i in range(len(jpeg_psnr)):
            index = len(rows)
            rows.append({'index': index, 'name': dataset.paths[index].name,
                         'jpeg_psnr': jpeg_psnr[i].item(), 'cnn_psnr': cnn_psnr[i].item(),
                         'psnr_gain': cnn_psnr[i].item() - jpeg_psnr[i].item()})
    return rows


# ---------- figures ----------
def to_array(tensor):
    return tensor.permute(1, 2, 0).clamp(0, 1).numpy()


def save_image(tensor, path):
    Image.fromarray(np.rint(to_array(tensor) * 255).astype(np.uint8)).save(path)


def plot_quality_grid(images, qualities, path):
    """One method at every quality; titles show only the quality."""
    fig, axes = plt.subplots(1, len(qualities), figsize=(3 * len(qualities), 3.3))
    for ax, image, quality in zip(axes, images, qualities):
        ax.imshow(to_array(image))
        ax.set_title('Q={}'.format(quality))
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_selected_crops(examples, path):
    """Rows: selected test crops. Columns: clean, JPEG, CNN with their PSNR."""
    fig, axes = plt.subplots(len(examples), 3, figsize=(9, 3.2 * len(examples)))
    for row, example in enumerate(examples):
        clean, degraded, restored = example['images']
        panels = [(clean, 'clean'),
                  (degraded, 'JPEG {:.2f} dB'.format(example['jpeg_psnr'])),
                  (restored, 'CNN {:.2f} dB'.format(example['cnn_psnr']))]
        for col, (image, title) in enumerate(panels):
            axes[row, col].imshow(to_array(image))
            axes[row, col].set_title(title)
            axes[row, col].axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


# ---------- main ----------
if __name__ == '__main__':
    device = choose_device()
    print('Device:', device)
    os.makedirs(COMPARISON_DIR, exist_ok=True)
    model, _ = load_checkpoint(CHECKPOINT, device)

    # one grid per method for the example crop, and one single image per quality
    jpeg_images = []
    cnn_images = []
    for quality in QUALITIES:
        clean, degraded, restored, name = restore_one(model, quality, EXAMPLE_INDEX, device)
        jpeg_images.append(degraded)
        cnn_images.append(restored)
        for method, image in [('jpeg', degraded), ('cnn', restored)]:
            folder = os.path.join(OUTPUT_DIR, method, 'Q_{}'.format(quality))
            os.makedirs(folder, exist_ok=True)
            save_image(image, os.path.join(folder, 'test_crop_{:03d}.png'.format(EXAMPLE_INDEX)))
    save_image(clean, os.path.join(OUTPUT_DIR, 'clean_test_crop_{:03d}.png'.format(EXAMPLE_INDEX)))
    print('Example crop:', name)
    plot_quality_grid(jpeg_images, QUALITIES, os.path.join(COMPARISON_DIR, 'jpeg_quality_grid.png'))
    plot_quality_grid(cnn_images, QUALITIES, os.path.join(COMPARISON_DIR, 'cnn_quality_grid.png'))

    # rank all test crops by PSNR gain and show the smallest, median and largest gain
    rows = per_image_gains(model, RANKING_QUALITY, device)
    with open(GAINS_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ranked = sorted(rows, key=lambda r: r['psnr_gain'])
    selected = [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    examples = []
    for row in selected:
        clean, degraded, restored, _ = restore_one(model, RANKING_QUALITY, row['index'], device)
        examples.append({'images': (clean, degraded, restored),
                         'jpeg_psnr': row['jpeg_psnr'], 'cnn_psnr': row['cnn_psnr']})
        print('{}: JPEG {:.2f} dB, CNN {:.2f} dB, gain {:.2f} dB'.format(
            row['name'], row['jpeg_psnr'], row['cnn_psnr'], row['psnr_gain']))
    plot_selected_crops(examples, os.path.join(
        COMPARISON_DIR, 'selected_crops_Q{}.png'.format(RANKING_QUALITY)))

    gains = np.array([r['psnr_gain'] for r in rows])
    print('Q{}: PSNR gain over {} crops: mean {:.2f} dB, min {:.2f} dB, max {:.2f} dB, '
          'crops with a gain {} of {}'.format(RANKING_QUALITY, len(gains), gains.mean(),
                                               gains.min(), gains.max(), int((gains > 0).sum()), len(gains)))
    print('Saved figures to', OUTPUT_DIR)
