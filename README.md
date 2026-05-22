# APEX-V5 Automotive Trim Defect Detection

Production-grade anomaly detection system for automotive interior trim panels using PatchCore (anomalib v2.2) with OpenVINO FP16 edge deployment, Champion-Challenger MLOps pipeline, UV fluorescence preprocessing, and VLM-based defect explainability.

## Architecture

```
Camera → UV/CLAHE Preprocess → PatchCore (wide_resnet50_2) → Anomaly Score
                                                              ↓
                                                  ┌─────────────────────┐
                                                  │  Champion (PLC)     │
                                                  │  Challenger (Shadow)│
                                                  └─────────────────────┘
                                                              ↓
                                                  SQLite Logging + VLM
                                                  (Anthropic/OpenAI)
                                                              ↓
                                                  HTML/PDF Report + Alert
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Audit raw dataset
python -m src.data.ingest --audit

# 3. Deduplicate, normalise, split
python -m src.data.ingest --process

# 4. Train Champion (GPU recommended — run on Colab T4)
python -m src.model.trainer

# 5. Calibrate threshold dynamically
python -m src.model.evaluator

# 6. Run tests
pytest tests/ -v

# 7. Start API server
uvicorn src.api.server:app --host 0.0.0.0 --port 8000

# 8. Start camera client
python -m src.camera.client --source 0 --lot LotA

# 9. Batch inference on folder
python -m src.inference.infer --input data/15-May-Defective/Lot_A --lot Lot_A

# 10. Promote Challenger (after shadow evaluation)
python -m src.mlops.promoter promote
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | System health, model versions, uptime |
| POST | `/infer` | Single-frame inference with optional VLM diagnosis |
| GET | `/mlops/review` | Edge-case images awaiting human review |
| POST | `/mlops/feedback` | Submit human QA label |
| GET | `/mlops/shadow_stats` | Champion vs Challenger performance comparison |
| POST | `/mlops/promote_challenger` | Promote Challenger to Champion |
| WS | `/ws/infer` | Real-time streaming inference |

## Key Design Decisions

1. **No supervised CNN training** — PatchCore anomaly detection avoids catastrophic overfitting on ~120 images/class
2. **UV fluorescence detection** — Blue-channel CLAHE enhancement for adhesive/defect visibility
3. **Champion-Challenger shadow architecture** — Challenger never actuates physical PLCs
4. **OpenVINO FP16** — Edge-optimised inference with TorchInferencer fallback
5. **VLM explainability** — Asynchronous, non-blocking diagnosis via Anthropic/OpenAI

## Configuration

All settings in `config/system.yaml`. Key parameters:

- `anomalib.backbone`: Feature extractor (default: `wide_resnet50_2`)
- `anomalib.coreset_sampling_ratio`: Memory bank compression (default: `0.1`)
- `uv_preprocessing.blue_channel_mean_ratio_threshold`: UV detection sensitivity (default: `1.4`)
- `mlops.champion_promotion_f1_delta`: F1 margin required for promotion (default: `0.02`)
- `inference.device`: Inference device (`auto`, `cpu`, `cuda`)

## Colab T4 Training

See `colab_setup.ipynb` for one-click T4 GPU training via VS Code Remote Tunnels.
