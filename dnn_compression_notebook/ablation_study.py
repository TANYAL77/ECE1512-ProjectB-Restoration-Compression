# ECE1512 Project B: From image restoration to DNN-based image compression
# Part: Compression evaluation and ablation study
# Author: Shanni Li, Student ID 1007623886
#
# What this script does:
#   It trains the compression model of the notebook several times and changes one
#   setting at a time. Data, seed, epochs, warm start and checkpoint selection stay
#   the same as in the notebook baseline.
#     rate_weight     the rate multiplier lambda in L = MSE + lambda * R
#     codebook_size   the number of codewords K
#   Every model is evaluated as a complete codec on the same held-out test crops:
#   each crop is compressed to a bitstream and decoded from that bitstream. JPEG is
#   evaluated on the same crops as a reference. Two rates are measured for both codecs:
#     payload bpp   only the coded image data (DNN index payload, JPEG scan data)
#     file bpp      the complete stream with all headers and tables
#   Finished runs are reused, so the script can be restarted.

import os
import sys
import csv
import json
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
from data import seed_everything, split_images, make_loaders, ImageDataset
from model import CompressionModel
from engine import fit, load_checkpoint
from warm_start import warm_start
from entropy_context import fit_context_checkpoint
from codec import compress, decompress, payload_size
from comparison import jpeg_roundtrip

DATA_ROOT = os.path.join(os.path.dirname(SCRIPT_DIR), 'data_1um_bicubic')
SPLIT_MANIFEST = os.path.join(SCRIPT_DIR, 'runs', 'shared_data_splits.json')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'results_part4')
RUNS_DIR = os.path.join(OUTPUT_DIR, 'runs')
COMPARISON_DIR = os.path.join(OUTPUT_DIR, 'comparison')
RESULTS_CSV = os.path.join(OUTPUT_DIR, 'ablation_results.csv')
JPEG_CSV = os.path.join(OUTPUT_DIR, 'jpeg_results.csv')

# same data, model and training settings as the notebook baseline
SEED = 1512
CROP_SIZE = 64
BATCH_SIZE = 32
LIMITS = {'train': 1024, 'val': 128, 'test': 128}
# the notebook tests on crops 128 to 383 of the shuffled test list
TEST_START = 128
TEST_END = 384
BASE_MODEL_CONFIG = {'width': 64, 'latent_dim': 16, 'levels': 1,
                     'codebook_size': 256, 'straight_through': True}
BASE_TRAIN_CONFIG = {'epochs': 40, 'lr': 2e-4, 'rate_weight': 1e-4,
                     'temperature_start': 0.05, 'temperature_end': 0.01}
WARM_START_EPOCHS = 8
WARM_START_VECTORS = 32768
# the end temperature is this fraction of the start temperature measured by the warm start
TEMPERATURE_END_FRACTION = 0.2

# values of each ablation; the baseline value is part of both lists
ABLATIONS = {
    'rate_weight': [0.0, 1e-4, 1e-3, 1e-2],
    'codebook_size': [16, 64, 256, 1024],
}
PARAMETER_LABELS = {'rate_weight': 'lambda', 'codebook_size': 'K'}

JPEG_QUALITIES = [1, 10, 20, 30, 50, 70, 90]
# test crop shown in the reconstruction grids: the first crop, not hand picked
EXAMPLE_INDEX = 0
# DNN and JPEG side by side for the baseline: the first test crops and these qualities
FAIR_EXAMPLE_COUNT = 3
FAIR_EXAMPLE_QUALITIES = [10, 30, 50]
FIGURE_DPI = 200

# SSIM settings: Gaussian window 11x11, sigma 1.5, constants from Wang et al. (2004)
SSIM_WINDOW_SIZE = 11
SSIM_SIGMA = 1.5
SSIM_K1 = 0.01
SSIM_K2 = 0.03


# ---------- my functions (same as in the notebook) ----------
def soft_quantize(flat, codebook, temperature):
    """Soft vector quantization: returns soft vectors [N, D] and probabilities [N, K]."""
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    latent_norms = flat.square().sum(dim=1, keepdim=True)
    codeword_norms = codebook.square().sum(dim=1)[None, :]
    distances = latent_norms + codeword_norms - 2 * flat @ codebook.T
    probabilities = torch.softmax(-distances / temperature, dim=1)
    soft_vectors = probabilities @ codebook
    return soft_vectors, probabilities


def gaussian_window(size, sigma, channels, device):
    """Normalized 2D Gaussian window, one copy per channel."""
    offsets = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    weights_1d = torch.exp(-offsets ** 2 / (2 * sigma ** 2))
    weights_1d = weights_1d / weights_1d.sum()
    window_2d = weights_1d[:, None] * weights_1d[None, :]
    return window_2d.expand(channels, 1, size, size).contiguous()


def ssim_map(pred, target, data_range=1.0):
    """Local SSIM values for every channel and every full window position."""
    channels = pred.shape[1]
    window = gaussian_window(SSIM_WINDOW_SIZE, SSIM_SIGMA, channels, pred.device)
    c1 = (SSIM_K1 * data_range) ** 2
    c2 = (SSIM_K2 * data_range) ** 2
    # no padding, so only windows that lie fully inside the image are used
    mu_x = F.conv2d(pred, window, groups=channels)
    mu_y = F.conv2d(target, window, groups=channels)
    var_x = F.conv2d(pred * pred, window, groups=channels) - mu_x ** 2
    var_y = F.conv2d(target * target, window, groups=channels) - mu_y ** 2
    var_x = torch.clamp(var_x, min=0.0)
    var_y = torch.clamp(var_y, min=0.0)
    cov_xy = F.conv2d(pred * target, window, groups=channels) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return numerator / denominator


def psnr_per_image(pred, target):
    """[B] PSNR in dB for RGB tensors in [0, 1]."""
    mse = (pred.float() - target.float()).square().flatten(1).mean(1)
    return -10 * torch.log10(mse.clamp_min(1e-12))


def ssim_per_image(pred, target):
    """[B] RGB SSIM for tensors in [0, 1]."""
    return ssim_map(pred.float(), target.float()).mean(dim=(1, 2, 3))


# ---------- data ----------
def choose_device():
    # CUDA if available, otherwise the Apple GPU (MPS), otherwise the CPU
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def make_test_loader(splits):
    """The fixed held-out test crops used by the notebook."""
    all_loaders = make_loaders(splits, crop_size=CROP_SIZE, batch_size=BATCH_SIZE,
                               seed=SEED, limits=None)
    all_test_paths = all_loaders['test'].dataset.paths
    test_set = ImageDataset(all_test_paths[TEST_START:TEST_END], crop_size=CROP_SIZE, train=False)
    return DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)


def value_label(parameter, value):
    return '{}={:g}'.format(PARAMETER_LABELS[parameter], value)


def folder_label(parameter, value):
    return '{}_{:g}'.format(PARAMETER_LABELS[parameter], value)


# ---------- training ----------
def run_name(model_config, train_config):
    # one folder per unique setting, so the shared baseline is trained only once
    return 'K{}_lambda{:g}'.format(model_config['codebook_size'], train_config['rate_weight'])


def train_or_reuse(model_config, train_config, splits, device):
    """Train one setting like the notebook baseline and return its coding checkpoint."""
    run_dir = os.path.join(RUNS_DIR, run_name(model_config, train_config))
    coding_checkpoint = os.path.join(run_dir, 'best_arithmetic.pt')
    if os.path.exists(coding_checkpoint):
        print('Reusing finished run:', run_dir)
        return coding_checkpoint
    if os.path.exists(run_dir):
        raise FileExistsError('Unfinished run folder, move it away and restart: ' + run_dir)

    seed_everything(SEED)
    loaders = make_loaders(splits, crop_size=CROP_SIZE, batch_size=BATCH_SIZE,
                           seed=SEED, limits=LIMITS)
    model = CompressionModel(soft_quantize, **model_config).to(device)
    initialization = warm_start(model, loaders['train'], device,
                                epochs=WARM_START_EPOCHS, max_vectors=WARM_START_VECTORS)
    # temperatures are derived from the measured codeword spacing
    train_config = dict(train_config)
    train_config['temperature_start'] = initialization['temperature_start']
    train_config['temperature_end'] = initialization['temperature_start'] * TEMPERATURE_END_FRACTION
    fit(model, loaders, train_config, run_dir, device,
        psnr_fn=psnr_per_image, ssim_fn=ssim_per_image)
    with open(os.path.join(run_dir, 'warmup.json'), 'w') as f:
        json.dump(initialization, f, indent=2)

    # entropy-coding context tables from the training images only
    fit_context_checkpoint(os.path.join(run_dir, 'best.pt'), loaders['train'],
                           soft_quantize, device, coding_checkpoint)
    return coding_checkpoint


# ---------- evaluation ----------
@torch.no_grad()
def evaluate_codec(model, test_loader, device):
    """Compress and decode every test crop; the rate is the measured payload size."""
    model.eval()
    total_bits = 0
    total_file_bits = 0
    total_pixels = 0
    psnr_values = []
    ssim_values = []
    used_codewords = set()
    example_original = None
    example_decoded = None
    image_index = 0
    for batch in test_loader:
        for image in batch:
            x = image.unsqueeze(0).to(device)
            stream = compress(model, x)
            decoded = decompress(model, stream)
            # the decoded file must give the same image as the model's hard path
            result = model(x)
            difference = (decoded - result['reconstruction']).abs().max().item()
            if difference > 1e-5:
                raise ValueError('Decoded bitstream does not match the model output')
            used_codewords.update(result['indices'].flatten().tolist())
            total_bits += 8 * payload_size(stream)
            total_file_bits += 8 * len(stream)
            total_pixels += x.shape[-2] * x.shape[-1]
            psnr_values.append(psnr_per_image(decoded, x).item())
            ssim_values.append(ssim_per_image(decoded, x).item())
            if image_index == EXAMPLE_INDEX:
                example_original = image.clone()
                example_decoded = decoded[0].cpu()
            image_index += 1
    return {'images': image_index,
            'measured_bpp': total_bits / total_pixels,
            'file_bpp': total_file_bits / total_pixels,
            'psnr': float(np.mean(psnr_values)),
            'ssim': float(np.mean(ssim_values)),
            'used_codewords': len(used_codewords)}, example_original, example_decoded


def jpeg_scan_bytes(jpeg_file):
    """Bytes of entropy-coded scan data, without the markers, tables and headers."""
    # walk over the marker segments after the start-of-image marker (2 bytes)
    position = 2
    while True:
        marker = jpeg_file[position + 1]
        segment_length = jpeg_file[position + 2] * 256 + jpeg_file[position + 3]
        if marker == 0xDA:
            # start of scan: the coded data follows its header
            scan_start = position + 2 + segment_length
            break
        position += 2 + segment_length
    # the last two bytes are the end-of-image marker
    return len(jpeg_file) - 2 - scan_start


def evaluate_jpeg(test_loader, device):
    """JPEG (4:4:4) on the same crops; scan data and complete file are both measured."""
    rows = []
    for quality in JPEG_QUALITIES:
        total_bits = 0
        total_file_bits = 0
        total_pixels = 0
        psnr_values = []
        ssim_values = []
        for batch in test_loader:
            for image in batch:
                array = image.permute(1, 2, 0).numpy()
                payload, decoded_array = jpeg_roundtrip(array, quality)
                decoded = torch.from_numpy(decoded_array).permute(2, 0, 1)[None].to(device)
                x = image.unsqueeze(0).to(device)
                total_bits += 8 * jpeg_scan_bytes(payload)
                total_file_bits += 8 * len(payload)
                total_pixels += array.shape[0] * array.shape[1]
                psnr_values.append(psnr_per_image(decoded, x).item())
                ssim_values.append(ssim_per_image(decoded, x).item())
        rows.append({'quality': quality,
                     'images': len(psnr_values),
                     'measured_bpp': total_bits / total_pixels,
                     'file_bpp': total_file_bits / total_pixels,
                     'psnr': float(np.mean(psnr_values)),
                     'ssim': float(np.mean(ssim_values))})
        print('JPEG Q{}: payload {:.3f} bpp, file {:.3f} bpp, {:.2f} dB, SSIM {:.4f}'.format(
            quality, rows[-1]['measured_bpp'], rows[-1]['file_bpp'],
            rows[-1]['psnr'], rows[-1]['ssim']))
    return rows


# ---------- results and figures ----------
def save_image(tensor, path):
    array = np.rint(tensor.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
    Image.fromarray(array).save(path)


def write_csv(rows, path):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_rate_distortion(parameter, rows, jpeg_rows, path):
    """PSNR and SSIM against measured payload bpp: JPEG curve and the ablation points.

    The complete JPEG files are drawn dashed to show the size of the JPEG headers.
    """
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, metric, axis_label in zip(axes, ['psnr', 'ssim'], ['PSNR (dB)', 'SSIM']):
        ax.plot([r['measured_bpp'] for r in jpeg_rows], [r[metric] for r in jpeg_rows],
                'o-', label='JPEG, scan data')
        ax.plot([r['file_bpp'] for r in jpeg_rows], [r[metric] for r in jpeg_rows],
                'o--', color='gray', alpha=0.6, label='JPEG, complete file')
        for r in jpeg_rows:
            ax.annotate('Q{}'.format(r['quality']), (r['measured_bpp'], r[metric]),
                        xytext=(4, -10), textcoords='offset points', fontsize=7)
        # one marker shape per value in the legend, since close points would overlap as text
        ax.plot([r['measured_bpp'] for r in rows], [r[metric] for r in rows],
                '-', color='tab:orange', label='DNN payload')
        markers = ['s', '^', 'D', 'v', 'P', 'X']
        for i, r in enumerate(rows):
            ax.plot(r['measured_bpp'], r[metric], markers[i % len(markers)], color='tab:orange',
                    markeredgecolor='black', markersize=7, label=value_label(parameter, r['value']))
        ax.set_xlabel('Measured bits per pixel')
        ax.set_ylabel(axis_label)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, loc="lower right")
    fig.suptitle('Rate-distortion, varying ' + PARAMETER_LABELS[parameter])
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


@torch.no_grad()
def plot_dnn_vs_jpeg(model, test_loader, device, path):
    """Rows: first test crops. Columns: original, decoded DNN file, JPEG at several Q.

    Titles give the payload bpp and PSNR of each crop, so both codecs are counted
    without their headers.
    """
    columns = 2 + len(FAIR_EXAMPLE_QUALITIES)
    fig, axes = plt.subplots(FAIR_EXAMPLE_COUNT, columns, figsize=(1.7 * columns, 2.0 * FAIR_EXAMPLE_COUNT))
    for row in range(FAIR_EXAMPLE_COUNT):
        image = test_loader.dataset[row]
        x = image.unsqueeze(0).to(device)
        pixels = x.shape[-2] * x.shape[-1]
        stream = compress(model, x)
        decoded = decompress(model, stream)
        panels = [(image, 'original'),
                  (decoded[0].cpu(), 'DNN\n{:.2f} bpp, {:.2f} dB'.format(
                      8 * payload_size(stream) / pixels, psnr_per_image(decoded, x).item()))]
        for quality in FAIR_EXAMPLE_QUALITIES:
            jpeg_file, jpeg_array = jpeg_roundtrip(image.permute(1, 2, 0).numpy(), quality)
            jpeg = torch.from_numpy(jpeg_array).permute(2, 0, 1)
            jpeg_psnr = psnr_per_image(jpeg[None].to(device), x).item()
            panels.append((jpeg, 'Q{}\n{:.2f} bpp, {:.2f} dB'.format(
                quality, 8 * jpeg_scan_bytes(jpeg_file) / pixels, jpeg_psnr)))
        for col, (panel, title) in enumerate(panels):
            axes[row, col].imshow(panel.permute(1, 2, 0).clamp(0, 1).numpy())
            axes[row, col].set_title(title, fontsize=11)
            axes[row, col].axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


@torch.no_grad()
def codeword_counts(model, test_loader, device):
    """How often each codeword is chosen over all test crops."""
    model.eval()
    counts = torch.zeros(model.config['codebook_size'], dtype=torch.long)
    for batch in test_loader:
        indices = model(batch.to(device))['indices'].flatten().cpu()
        counts += torch.bincount(indices, minlength=len(counts))
    return counts.numpy()


def sorted_share(counts):
    """Share of all indices that goes to each codeword, most frequent first."""
    return np.sort(counts)[::-1] / counts.sum()


def plot_codeword_usage(counts, path):
    """Bar chart of the codeword usage of one model, most frequent codeword first."""
    share = sorted_share(counts)
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    ax.bar(np.arange(1, len(share) + 1), 100 * share, width=1.0)
    ax.axhline(100 / len(share), color='gray', linestyle='--', linewidth=0.8, label='uniform usage')
    ax.set_xlabel('Codeword rank (most frequent first)')
    ax.set_ylabel('Share of indices (%)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_usage_comparison(usage, path):
    """Cumulative codeword usage of every model, one panel per ablation."""
    fig, axes = plt.subplots(1, len(usage), figsize=(8, 3.0))
    for ax, (parameter, entries) in zip(axes, usage.items()):
        for value, counts in entries:
            share = sorted_share(counts)
            cumulative = np.cumsum(share)
            half = int(np.searchsorted(cumulative, 0.5)) + 1
            print('Codeword usage, {}: most frequent codeword {:.1f}% of all indices, '
                  '{} codewords cover half, {} of {} used'.format(
                      value_label(parameter, value), 100 * share[0], half,
                      int((share > 0).sum()), len(share)))
            ax.plot(np.arange(1, len(share) + 1), 100 * cumulative, label=value_label(parameter, value))
        ax.set_xscale('log')
        ax.set_xlabel('Number of most frequent codewords')
        ax.set_ylabel('Share of indices covered (%)')
        ax.set_title('varying ' + PARAMETER_LABELS[parameter], fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_reconstruction_grid(parameter, original, decoded_images, values, path):
    """Original crop and the decoded crop of every parameter value."""
    fig, axes = plt.subplots(1, len(values) + 1, figsize=(1.8 * (len(values) + 1), 2.2))
    axes[0].imshow(original.permute(1, 2, 0).numpy())
    axes[0].set_title('original')
    for ax, decoded, value in zip(axes[1:], decoded_images, values):
        ax.imshow(decoded.permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(value_label(parameter, value))
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


# ---------- main ----------
if __name__ == '__main__':
    device = choose_device()
    print('Device:', device)
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(COMPARISON_DIR, exist_ok=True)
    seed_everything(SEED)
    splits = split_images(DATA_ROOT, SPLIT_MANIFEST, seed=SEED)
    test_loader = make_test_loader(splits)
    print('Held-out test crops:', len(test_loader.dataset))

    # JPEG reference on the same crops
    jpeg_rows = evaluate_jpeg(test_loader, device)
    write_csv(jpeg_rows, JPEG_CSV)

    all_rows = []
    usage = {}
    for parameter, values in ABLATIONS.items():
        rows = []
        decoded_images = []
        original = None
        for value in values:
            model_config = dict(BASE_MODEL_CONFIG)
            train_config = dict(BASE_TRAIN_CONFIG)
            if parameter == 'codebook_size':
                model_config['codebook_size'] = value
            else:
                train_config['rate_weight'] = value
            print('\n{} | {}'.format(parameter, value_label(parameter, value)))
            checkpoint_path = train_or_reuse(model_config, train_config, splits, device)
            model, checkpoint = load_checkpoint(checkpoint_path, soft_quantize, device)
            metrics, original, decoded = evaluate_codec(model, test_loader, device)
            row = {'parameter': parameter, 'value': value,
                   'codebook_size': model_config['codebook_size'],
                   'rate_weight': train_config['rate_weight'],
                   'selected_epoch': checkpoint['epoch'], **metrics}
            rows.append(row)
            all_rows.append(row)
            decoded_images.append(decoded)
            usage.setdefault(parameter, []).append((value, codeword_counts(model, test_loader, device)))
            print('  payload {:.3f} bpp, file {:.3f} bpp, {:.2f} dB, SSIM {:.4f}, {} of {} codewords used'.format(
                row['measured_bpp'], row['file_bpp'], row['psnr'], row['ssim'],
                row['used_codewords'], row['codebook_size']))

            # one decoded example per value, in its own folder
            value_dir = os.path.join(OUTPUT_DIR, parameter, folder_label(parameter, value))
            os.makedirs(value_dir, exist_ok=True)
            save_image(decoded, os.path.join(value_dir, 'decoded_example.png'))

        save_image(original, os.path.join(OUTPUT_DIR, 'original_example.png'))
        plot_rate_distortion(parameter, rows, jpeg_rows,
                             os.path.join(OUTPUT_DIR, 'rate_distortion_' + parameter + '.png'))
        plot_reconstruction_grid(parameter, original, decoded_images, values,
                                 os.path.join(COMPARISON_DIR, parameter + '_reconstructions.png'))

    write_csv(all_rows, RESULTS_CSV)

    # baseline DNN next to JPEG on the first test crops
    baseline_checkpoint = train_or_reuse(BASE_MODEL_CONFIG, BASE_TRAIN_CONFIG, splits, device)
    model, _ = load_checkpoint(baseline_checkpoint, soft_quantize, device)
    plot_dnn_vs_jpeg(model, test_loader, device, os.path.join(COMPARISON_DIR, 'dnn_vs_jpeg.png'))
    # how evenly the baseline uses its codewords on the test crops
    plot_codeword_usage(codeword_counts(model, test_loader, device),
                        os.path.join(COMPARISON_DIR, 'codeword_usage.png'))
    # the same for every model of the two ablations
    plot_usage_comparison(usage, os.path.join(COMPARISON_DIR, 'codeword_usage_ablations.png'))
    print('\nSaved results to', OUTPUT_DIR)
