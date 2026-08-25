# End-to-End Signature Extraction and Recovery

Implementation for the MSc thesis *End-to-End Signature Extraction and Recovery
Using Detection, Segmentation, and Generative Models* (Sandeep Sharma, MSc Data
Science and Analytics, SRH University Heidelberg, 2026).

## Overview

This project extracts handwritten signatures from cluttered scanned documents,
where signatures are obscured by stamps, printed text, ruled lines, and scanning
degradation. The task is treated as three coupled problems — locate, separate,
recover — solved by a staged pipeline:

- **Detection** — RT-DETR-L localises the signature region on the full page.
- **Segmentation** — U-Net++ (ResNet34 encoder, scSE attention) separates
  signature strokes at pixel level.
- **Generative refinement** — a Pix2Pix conditional model refines the extracted
  signature.

## Pipeline

RT-DETR → aspect-ratio-preserving letterboxing → U-Net++ → inverse mapping →
conservative RGBA output + resized copy → Pix2Pix refinement.

## Repository structure

- `detection/` — RT-DETR training and evaluation notebooks
- `segmentation/` — U-Net++ and comparison models (DeepLabV3+, Attention U-Net)
- `generative/` — Pix2Pix pair construction and training
- `pipeline/` — end-to-end integration
- `data/` — synthetic generation and pseudo-ground-truth construction scripts
- `models/` — trained checkpoints (or links to them)

## Datasets

Uses Tobacco800, SignverOD, CEDAR, and BHSig260 (see thesis for full list and
licences). The private paired corpus is not included for confidentiality reasons.

## Requirements

Python 3.11, PyTorch 2.9, segmentation-models-pytorch, Ultralytics, OpenCV,
NumPy, scikit-image. See `requirements.txt`.
