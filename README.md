# End-to-End Signature Extraction and Recovery

**Detection, segmentation and generative refinement of handwritten signatures in cluttered scanned documents.**

M.Sc. thesis, Applied Data Science and Analytics, SRH University Heidelberg (2026). Grade **1.3**.
Author: **Sandeep Sharma** · Supervisors: Prof. Dr.-Ing. Binh Vu, Prof. Dr. Mehrdad Jalali

![End-to-end example on a real Tobacco800 page](docs/figures/end_to_end_example.png)
*A real Tobacco800 page: RT-DETR finds the signature (confidence 0.93), U-Net++ separates the strokes from the printed text, and the pipeline outputs a clean extraction, a Pix2Pix refinement and a transparent RGBA signature.*

---

## The problem

Signatures on scanned administrative documents are rarely clean. They overlap with stamps, printed text and ruled lines, and scanning adds noise. Cropping a box around the signature is not enough: the strokes have to be separated from everything else at pixel level.

This project treats signature extraction as three related problems:

1. **Locate** the signature on a full page (object detection)
2. **Separate** its strokes from overlapping content (semantic segmentation)
3. **Refine** the extracted signature (conditional generative model)

## Pipeline

```mermaid
flowchart LR
    A[Scanned page] --> B[RT-DETR-L<br/>signature detection]
    B --> C[Aspect-ratio-preserving<br/>letterbox to 512x512]
    C --> D[U-Net++<br/>ResNet34 + scSE]
    D --> E[Inverse mapping to<br/>original crop geometry]
    E --> F[Transparent RGBA<br/>signature]
    E --> G[Pix2Pix V3.1<br/>refinement 256x256]
```

## Key results

### Detection (RT-DETR-L vs YOLOv8-L, mixed synthetic + Tobacco800)

| Model | mAP@50 | mAP@50–95 | Precision | Recall |
|---|---|---|---|---|
| YOLOv8-L | **0.991** | 0.586 | 0.984 | 0.983 |
| RT-DETR-L | 0.977 | **0.625** | 0.969 | 0.974 |

RT-DETR-L was selected because its boxes are tighter at strict overlap thresholds (higher mAP@50–95), which matters when the box becomes the input to pixel-level segmentation.

![Detector comparison](docs/figures/detector_comparison.png)

### Domain shift: the central finding

| RT-DETR-L trained on mixed synthetic + Tobacco800, evaluated on | mAP@50 | mAP@50–95 |
|---|---|---|
| Mixed held-out test set | 0.965 | 0.635 |
| Tobacco800 held-out (real scans) | 0.954 | 0.758 |
| **SignverOD (unseen external domain)** | **0.283** | **0.104** |

The detector is highly accurate on the document types it was trained on but transfers poorly to an independent dataset without adaptation. Joint training with SignverOD raised its SignverOD mAP@50 to 0.620 while keeping Tobacco800 performance (0.955).

### Segmentation (final U-Net++ V3)

| Evaluation | Dice | IoU |
|---|---|---|
| V3 synthetic test set | 0.829 | 0.736 |
| Tobacco800 real validation | 0.846 | 0.752 |
| No stamp / stamp present | 0.883 / 0.811 | 0.810 / 0.712 |
| Normal / inverted polarity | 0.867 / 0.669 | 0.782 / 0.546 |

Compared models: custom U-Net (Dice 0.860), DeepLabV3+ (0.833), Attention U-Net (0.821 val.), U-Net++. Mixing synthetic and real supervision was the key to robust performance.

### Generative refinement (Pix2Pix)

| Generator | Tobacco800 PSNR / SSIM | Synthetic full-frame SSIM | Synthetic ink-focused SSIM |
|---|---|---|---|
| Pix2Pix V3 | 19.82 / 0.912 | 0.986 | 0.812 |
| Pix2Pix V3.1 (real-domain fine-tuned) | 20.57 / 0.918 | 0.985 | 0.798 |

Full-frame SSIM (~0.99) overstates quality because white background dominates. The ink-focused metric shows the real reconstruction difficulty, so both are reported.

### End-to-end evaluation (60 real Tobacco800 pages, manual scoring)

| Stage | Count | Rate |
|---|---|---|
| Pipeline outputs evaluated | 83 | 100% |
| Correct signature detections | 74 | 89.2% |
| Signature sufficiently captured | 71 | 95.9% of correct detections |
| **Usable extractions** | **59** | **71.1% of all outputs** |

No clearly unsupported (hallucinated) strokes were found in the final manual scoring. The full per-output scoring is in [`results/end_to_end_manual_scoring.csv`](results/end_to_end_manual_scoring.csv).

## Data strategy

No single public dataset provides page-level boxes, pixel masks and clean targets together, so the data was built progressively:

- **Detection:** 6,000 synthetic pages + 543 Tobacco800 training pages (916 validation, 917 test pages). SignverOD kept as an independent external domain.
- **Segmentation:** 28,000 synthetic 512×512 image–mask pairs (24,000 / 2,000 / 2,000) built from an 8,176-image signature library over six background families (Tobacco800-derived, real documents, rendered documents, synthetic paper, edge cases, plain), with stamps, seals, printed text, polarity inversion and scan degradation. Exact masks come for free from the composition process.
- **Real-domain supervision:** 753 real Tobacco800 image–mask pairs created as pseudo-ground truth.
- A private paired signature corpus was used for initial experiments and is **not** included for confidentiality reasons.

## Repository structure

```
notebooks/
├── 01_detection/
│   ├── 01_detection_data_and_training.ipynb        # mixed-domain data, YOLOv8-L vs RT-DETR-L
│   ├── 02_signverod_preparation.ipynb               # external-domain dataset preparation
│   └── 03_cross_domain_detection_benchmark.ipynb    # domain-shift and fine-tuning regimes
├── 02_segmentation/
│   ├── 01_build_segmentation_v2_dataset.ipynb       # synthetic composition
│   ├── 02_unet_baseline.ipynb                        # custom U-Net (Focal+Dice vs BCE+Dice)
│   ├── 03_deeplabv3plus_controlled_experiment.ipynb
│   ├── 04_attention_unet_and_initial_unetpp.ipynb
│   ├── 05_tobacco800_pseudogt_and_finetuning.ipynb  # real-domain pseudo-GT and adaptation
│   └── 06_segmentation_ablation_and_tta_evaluation.ipynb
├── 03_generative/
│   ├── 01_pix2pix_v31_real_domain_finetuning.ipynb
│   ├── 02_ink_focused_reconstruction_evaluation.ipynb
│   └── 03_generate_thesis_figures.ipynb
├── 04_pipeline/
│   ├── 01_v3_training_and_final_pipeline.ipynb      # final U-Net++ V3 and integrated pipeline
│   ├── 02_geometry_and_rgba_export.ipynb            # letterboxing, inverse mapping, RGBA output
│   └── 03_final_end_to_end_manual_scoring.ipynb
├── 05_evaluation/
│   └── 01_reconstruction_evidence_coverage_and_e2e.ipynb
└── archive/                                          # earlier drafts kept for transparency
results/
└── end_to_end_manual_scoring.csv                     # 83 scored outputs from 60 Tobacco800 pages
docs/figures/                                          # figures used in this README
```

Datasets and model weights are not stored in the repository (see `.gitignore`).

## Tech stack

Python · PyTorch · Ultralytics (RT-DETR, YOLOv8) · segmentation-models-pytorch · OpenCV · Pillow · NumPy · pandas · Matplotlib
Training on an NVIDIA H200 GPU (SRH Data-Lab).

## Running the notebooks

```bash
git clone https://github.com/Sand08/End-to-End-Signature-Extraction-and-Recovery.git
cd End-to-End-Signature-Extraction-and-Recovery
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

The notebooks expect the datasets (Tobacco800, SignverOD and signature sources) to be downloaded separately; paths are set at the top of each notebook. A GPU is strongly recommended.

## Datasets used

Tobacco800, SignverOD, CEDAR and BHSig260 (see the thesis for full references and licences).

## Limitations and future work

- Detection needs adaptation for new document domains (SignverOD gap).
- Inverted polarity and direct stamp overlap remain the hardest segmentation cases.
- Generative refinement can alter stroke geometry, so outputs that need to be faithful should use the RGBA extraction rather than the Pix2Pix reconstruction.

## About me

I'm Sandeep Sharma, a data and AI engineer based in Freiburg, Germany, with an M.Sc. in Applied Data Science and Analytics and five years of experience in global IT procurement and supply chain operations.
[LinkedIn](https://www.linkedin.com/in/sandeep-sharma-75b3aa14b) · [GitHub](https://github.com/Sand08)

## License

MIT (code). Datasets keep their original licences.
