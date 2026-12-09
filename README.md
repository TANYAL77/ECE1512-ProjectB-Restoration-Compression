# ECE1512 Project B: From Image Restoration to DNN-Based Image Compression

Author: Shanni Li (1007623886)

Repository: https://github.com/TANYAL77/ECE1512-ProjectB-Restoration-Compression

This repository contains the code for ECE1512 Project B. Part 1 trains a residual CNN
that restores JPEG-compressed images. Part 2 trains a learned image codec with soft
vector quantization in the style of RDVQ, compares it with JPEG on the same images, and
contains an ablation study over the rate multiplier and the codebook size.

## Repository structure

```text
jpeg_restoration_notebook/
  JPEG_Restoration_Student.ipynb   completed restoration notebook (loss, PSNR, SSIM,
                                   training step, training, evaluation, figures)
  restoration_figures.py           qualitative figures of the restoration results
  dataset.py, model.py, train.py,  provided: JPEG degradation, residual CNN, training
  evaluate.py, visualize.py, ...   and evaluation helpers
  runs/spatial_only/               trained checkpoint, history and configuration
  runs/results/                    metrics tables and notebook figures
  results_part2/                   figures of restoration_figures.py

dnn_compression_notebook/
  DNN_Compression_Student.ipynb    completed compression notebook (soft quantization,
                                   PSNR, SSIM, training, context tables, JPEG comparison)
  ablation_study.py                rate multiplier and codebook size ablations
  model.py, engine.py, codec.py,   provided: model, training loop, bitstream codec,
  arithmetic.py, comparison.py,    arithmetic coder, JPEG comparison and helpers
  entropy_context.py, ...
  runs/solution_larger_*/          baseline checkpoint, history and JPEG comparison
  results_part4/                   ablation results, rate-distortion plots and grids

requirements.txt                   Python packages
```

## Setup

1. Create a Python 3.10 environment and install the packages:

   ```bash
   conda create -n ece1512b python=3.10
   conda activate ece1512b
   pip install -r requirements.txt ipykernel nbconvert
   ```

2. Download `data_1um_bicubic.zip` from
   [Hugging Face](https://huggingface.co/datasets/LeonYe/ADPPatches) and extract it in
   this folder, so that the images are in `data_1um_bicubic/train`, `data_1um_bicubic/val`
   and `data_1um_bicubic/test`. The dataset is about 2.1 GB and is not included in this
   repository.

| Split | Images | Image size |
|---|---|---|
| train | 12,616 | 272 x 272 RGB PNG |
| val | 1,576 | 272 x 272 RGB PNG |
| test | 1,576 | 272 x 272 RGB PNG |

## Hardware

All results were produced on an Apple silicon Mac with the PyTorch MPS backend (Apple
GPU). GPU kernels are not guaranteed to be bitwise deterministic, so a rerun on other
hardware can change the last digits of the results.

## Reproducing the results

Run every command from the folder of the module.

### Part 1: JPEG restoration

```bash
cd jpeg_restoration_notebook
jupyter nbconvert --to notebook --execute --inplace JPEG_Restoration_Student.ipynb
python restoration_figures.py
```

### Part 2: learned compression

```bash
cd dnn_compression_notebook
jupyter nbconvert --to notebook --execute --inplace DNN_Compression_Student.ipynb
python ablation_study.py
```

## What was added to the provided code

Part 1, `JPEG_Restoration_Student.ipynb`:
- the L1 loss, PSNR, SSIM, and the training step (`train_one_batch`)
- MPS (Apple GPU) in the device selection
- 10 training epochs instead of 3
- new script `restoration_figures.py` for the qualitative figures

Part 2, `DNN_Compression_Student.ipynb`:
- soft vector quantization (TODO 1 to 3), PSNR, and SSIM
- MPS (Apple GPU) in the device selection
- new script `ablation_study.py` for the two ablations, the JPEG comparison, and the
  rate-distortion plots

All other files are the provided code. The experimental settings, the rate accounting,
and the metric definitions are described in the report.
