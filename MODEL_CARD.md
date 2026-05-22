# APEX-V5 Model Card

## Model Identity

- **Name**: APEX-V5 PatchCore Anomaly Detector
- **Version**: 2.0.0
- **Type**: Unsupervised anomaly detection (one-class classification)
- **Architecture**: PatchCore with wide_resnet50_2 backbone (frozen)

## Training Data

| Split | Source | Images |
|-------|--------|--------|
| Train (good) | 14-May-Reference (5 lots) | ~96 (80% of unique) |
| Val (good) | 14-May-Reference (5 lots) | ~24 (20% of unique) |
| Val (defective) | 15-May-Defective (6 lots) | ~120 unique |

## Performance

| Metric | Value |
|--------|-------|
| F1-Score | TBD (runs after calibration) |
| AUROC | TBD |
| Precision | TBD |
| Recall | TBD |
| Threshold | TBD |

*Run `python -m src.model.evaluator` after training to populate.*

## Architecture Details

- **Backbone**: Wide ResNet-50 (ImageNet pretrained, frozen)
- **Feature layers**: layer2 (intermediate), layer3 (semantic)
- **Coreset sampling ratio**: 0.1 (retains 10% of patch features)
- **Memory bank**: ~100K patch features subsampled to ~10K
- **Normalisation**: ImageNet mean/std

## Inference Performance

| Hardware | Framework | Latency (ms) | Throughput (FPS) |
|----------|-----------|-------------|-------------------|
| CPU (Intel Xeon) | OpenVINO FP16 | < 30 | > 30 |
| CPU (Intel Xeon) | PyTorch | < 80 | > 12 |
| GPU (NVIDIA T4) | PyTorch | < 10 | > 100 |

## Known Limitations

- Minimum image resolution: 224×224 pixels
- Requires consistent lighting conditions (model trained on specific illumination)
- Parts must be positioned similarly to training data
- Very subtle defects (< 1% of image area in pixels) may be missed
- UV fluorescence detection assumes blue-channel dominance under UV-A (315-400 nm)

## Retraining Guide

Retrain when:
1. New part types or lot configurations are introduced
2. Lighting conditions change significantly
3. False positive rate exceeds 5% over a shift
4. At least 20 new labelled samples per class are available

To retrain:
```bash
python -m src.model.retrain  # Rebuilds Challenger memory bank
python -m src.mlops.promoter promote  # Promote if F1 delta > 0.02
```
