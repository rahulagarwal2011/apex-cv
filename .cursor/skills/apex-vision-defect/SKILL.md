---
name: apex-vision-defect
description: >
  Industrial computer-vision defect detection skill for APEX V3. Use this skill whenever
  the user wants to: (1) train a defect-detection model from "good" reference images and
  "defective" sample images organised in dated lot/batch folders; (2) run live or batch
  inference against a robotic camera feed and flag defective parts; (3) generate
  structured warning reports with image number, lot/batch, defect class, and confidence;
  (4) set up the full MLOps pipeline (data ingestion → dedup → feature extraction →
  model training → evaluation → live-stream inference → alerting); or (5) produce
  Claude Code prompts / sprint plans for this kind of vision QA system.
  Trigger even if the user phrases it as "compare good vs bad images", "train on
  reference parts", "check parts from camera", "live QA stream", or "robotic inspection".
compatibility:
  python: ">=3.10"
  key_libs: [opencv-python, torch, torchvision, scikit-learn, pillow, numpy, pandas,
             fastapi, uvicorn, pydantic, rich, loguru]
  optional: [onnxruntime, tensorrt, triton-inference-server]
---

# APEX Vision Defect Detection Skill

## Overview
End-to-end industrial defect detection:
- **Reference corpus** (good parts) → train/fine-tune an anomaly or binary classifier
- **Defective samples** → validate the model's recall and set decision thresholds
- **Live camera stream** → real-time inference with sub-100 ms latency
- **Warning reports** → structured JSON + PDF/HTML per lot/batch

Read `references/architecture.md` for the full system diagram and module specs.
Read `references/prompt-template.md` for the ready-to-paste Claude Code vibe-coding prompt.
Read `references/sprint-plan.md` for the phase/sprint breakdown with acceptance criteria.

---

## Quick-Start Decision Tree

```
User has image folders?
  ├─ YES → run Phase 0 (Data Audit) first — see references/sprint-plan.md §P0
  └─ NO  → scaffold folder structure (see §Folder Layout below)

User wants live stream?
  ├─ YES → use FastAPI + WebSocket inference server (references/architecture.md §Live)
  └─ NO  → batch inference CLI is sufficient

GPU available?
  ├─ YES (CUDA) → use EfficientNet-B4 + PatchCore anomaly head
  └─ NO         → use MobileNetV3-Small + scikit-learn IsolationForest fallback
```

---

## Folder Layout (canonical)

```
project-root/
├── data/
│   ├── reference/          ← 14-may-25 (good parts, subfolders = lots)
│   │   ├── lot-A/          ← images: 1.jpeg … 24.jpeg (+ duplicates handled)
│   │   └── lot-B/
│   ├── defective/          ← 15-may-25 (known-bad, subfolders = lots)
│   │   └── lot-C/
│   └── live/               ← incoming frames from robotic camera (auto-cleared)
├── models/
│   ├── backbone/           ← pretrained weights cache
│   └── trained/            ← versioned checkpoints (v1, v2 …)
├── reports/
│   ├── training/           ← metrics, confusion matrix, ROC curve
│   └── live/               ← per-batch warning reports
├── src/
│   ├── ingest.py           ← dedup + normalise filenames
│   ├── dataset.py          ← PyTorch Dataset / DataLoader
│   ├── model.py            ← backbone + head definition
│   ├── train.py            ← training loop + MLflow logging
│   ├── evaluate.py         ← threshold tuning, metrics
│   ├── infer.py            ← single-image & batch inference
│   ├── stream.py           ← FastAPI WebSocket live server
│   └── report.py           ← JSON + HTML warning report generator
├── config/
│   └── config.yaml         ← all hyper-params, paths, camera URLs
├── tests/
│   └── test_*.py
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Core Modules (implementation notes)

### 1. Data Ingest (`ingest.py`)
- Walk both dated folders; detect duplicates by MD5 hash (keep original, log duplicates)
- Normalise filenames: `{lot}_{seq:04d}.jpg`
- Split reference images: 80 % train / 10 % val / 10 % holdout
- Output: `data/processed/{split}/{class}/` (class = "good" or "defective")

### 2. Model (`model.py`)
```python
# Recommended stack
backbone = torchvision.models.efficientnet_b4(pretrained=True)  # GPU
# OR
backbone = torchvision.models.mobilenet_v3_small(pretrained=True)  # CPU
head = AnomalyHead(in_features, threshold=None)  # learned at eval time
```
Two modes:
- **Supervised binary**: reference=good, defective=bad → CrossEntropy loss
- **Unsupervised anomaly** (when defective samples are scarce): train only on good,
  use PatchCore / IsolationForest to flag outliers

### 3. Training (`train.py`)
- Mixed precision (AMP) when CUDA available
- Early stopping on val F1 (patience = 5)
- Checkpoint every epoch; keep top-3 by val F1
- Log: loss, accuracy, precision, recall, F1, ROC-AUC per epoch

### 4. Threshold Tuning (`evaluate.py`)
- Sweep threshold 0.05–0.95 on val set
- Select threshold that maximises F1 (or Youden J if recall-priority mode set)
- Persist threshold in `models/trained/vN/threshold.json`

### 5. Inference (`infer.py`)
```python
def infer(image_path, model, threshold) -> InferResult:
    # Returns: {filename, lot, defective: bool, confidence: float, defect_map: ndarray}
```

### 6. Live Stream Server (`stream.py`)
- FastAPI + WebSocket endpoint `/ws/infer`
- Accepts JPEG bytes from camera client
- Returns JSON result in < 100 ms (GPU) / < 500 ms (CPU)
- Emits SSE event on defect detection → consumed by alert dashboard

### 7. Warning Report (`report.py`)
```json
{
  "report_id": "uuid",
  "timestamp": "ISO-8601",
  "lot": "lot-C",
  "batch": "2025-05-15",
  "defective_images": [
    {"image": "lot-C_0003.jpg", "confidence": 0.94, "defect_map": "reports/live/maps/..."}
  ],
  "summary": {"total": 24, "defective": 3, "pass_rate": 0.875}
}
```
HTML version rendered via Jinja2 template; PDF via WeasyPrint.

---

## Live Camera Integration

See `references/architecture.md §Camera` for vendor-specific notes (Cognex, Basler, OpenCV RTSP).

Generic pattern:
```python
cap = cv2.VideoCapture("rtsp://camera-ip/stream")  # or USB index
while True:
    ret, frame = cap.read()
    result = infer(frame, model, threshold)
    if result.defective:
        emit_alert(result)
```

---

## Config (`config/config.yaml`)
```yaml
data:
  reference_dir: data/reference
  defective_dir: data/defective
  live_dir: data/live
model:
  backbone: efficientnet_b4   # or mobilenet_v3_small
  mode: supervised             # or anomaly
  img_size: 224
  batch_size: 32
  epochs: 50
  lr: 1e-4
  threshold: null              # set after evaluate.py run
camera:
  source: rtsp://192.168.1.100/stream   # or 0 for USB
  fps_limit: 10
reporting:
  output_dir: reports/live
  formats: [json, html]
```

---

## APEX V3 Integration Points

| APEX Agent | Role in this skill |
|---|---|
| `apex-pipeline` | Orchestrates train → eval → deploy CI/CD |
| `apex-analytics` | Tracks defect rate trends over time |
| `apex-test-e2e` | Runs automated regression on held-out defective set |
| `apex-multimodal` | Optional: natural-language defect description via VLM |
| `apex-mobile` | Alert push notification to supervisor's device |
| Supervisor V3 | Multi-model consensus on borderline confidence scores |

---

## What to Read Next

| Goal | File |
|---|---|
| Full vibe-coding Claude Code prompt | `references/prompt-template.md` |
| Sprint plan with acceptance criteria | `references/sprint-plan.md` |
| System architecture diagram | `references/architecture.md` |
