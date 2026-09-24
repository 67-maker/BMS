# BMS-YOLO: Box-Annotated Morphology-aware Sparse YOLO

## Overview
BMS-YOLO is a lightweight pavement distress detection framework built on YOLOv8, featuring:

1. **FDDE** — Frequency-Direction Detail Enhancement for crack-like high-frequency cues
2. **MorphSparseMoE** — Morphology-aware sparse experts (horizontal-line, vertical-line, isotropic, regional); all four experts are evaluated and top-$k$ is applied as post-hoc weighting (re-shaping the feature combination, not conditional computation)
3. **ECA + SPPF-CSPC** — Efficient channel attention and lightweight multi-scale fusion
4. **WIoU + Box Morphology Consistency Loss** — Dynamic focusing with log-space aspect ratio and scale regularization
5. **Topology-guided Box Fusion** — Union-Find based post-processing for fragmented crack consolidation

## Dataset Split Manifests
The `manifests/` directory contains the train/val/test split manifests used in experiments:
- `train_manifest.txt` — 5,254 images (1,716 original + 3,538 augmented)
- `val_manifest.txt` — 489 images (original, no augmentation)
- `test_manifest.txt` — 234 images (original, no augmentation)
- `split_statistics.txt` — Split statistics and sequence counts
- `sequence_split_report.txt` — Source-level split verification
- `sha256_cross_split_duplicates.txt` — Hash duplication check (none found)
- `instance_statistics.csv` — Per-category instance counts after oversampling
- `original_only_statistics.csv` — Original split instance counts (pre-augmentation)

The split is performed at the **sequence level**: the dataset contains 237 unique
5-digit sequence numbers (each with up to three capture variants, denoted by the
`lr`, `r180`, and `tb` filename prefixes, tiled into four spatial quadrants), and
all patches sharing a sequence number are kept in the same split, so no source
frame appears in more than one split.

## Quick Start

### Training
```bash
python -B bms_yolo.py --mode train --epochs 300 --imgsz 640 --batch 48
```

### Validation
```bash
python -B bms_yolo.py --mode val --weights runs/detect/bms_yolo_crack/weights/best.pt
```

### Prediction
```bash
python -B bms_yolo.py --mode predict --weights runs/detect/bms_yolo_crack/weights/best.pt --source <test_images_dir>
```

### Model Info
```bash
python -B bms_yolo.py --mode info
```

## Requirements
- Python 3.x
- PyTorch
- Ultralytics YOLO
- NumPy, Pillow, yaml

## Citation
If you use this code, please cite our paper: "BMS-YOLO: A Lightweight Box-Annotated Morphology-Aware Pavement Distress Detection Model," IEEE Access, 2026.

## Data & Code Availability

- Code: this repository (`https://github.com/67-maker/BMS`)
- Dataset: UAV-PDD2023 (public); the sequence-level 7:2:1 train/val/test split manifests are provided in `manifests/`
- A Zenodo-archived snapshot of this repository (DOI) will be linked here once registered.

## License

This project is released under the [MIT License](LICENSE).
