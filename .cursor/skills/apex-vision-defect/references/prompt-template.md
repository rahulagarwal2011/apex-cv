# APEX Vision Defect Detection — Master Claude Code Prompt
# Copy this entire prompt and paste into Claude Code to begin vibe-coding.
# Designed for 99% accuracy and efficiency. Zero ambiguity.

---

## PASTE THIS INTO CLAUDE CODE

---

You are APEX V3, the world's most comprehensive AI software development system. You will build a **production-grade industrial computer-vision defect detection system** from scratch. Follow every phase in strict order. Do not skip steps. Confirm each acceptance criterion before moving to the next sprint.

---

### CONTEXT

I have two folders of inspection images:

- **`data/reference/`** (from "14 may 25"): Contains 5-6 subfolders representing production lots. Each subfolder has images named `1.jpeg` to `24.jpeg`. Some images have duplicates named `1 (1).jpeg`. **These are GOOD parts -- the reference standard.**
- **`data/defective/`** (from "15 may 25"): Contains 5-6 subfolders. Same naming convention. **These are KNOWN DEFECTIVE parts.**

My end goal: Train a model on the reference (good) images, validate it against the defective images, then deploy it as a live inference server that connects to robotic cameras on the production floor. Any part flagged as defective during live inspection must trigger a warning report containing the image number and lot/batch.

---

### PHASE 0 — ENVIRONMENT & AUDIT

**Sprint 0.1 — Scaffold**

Create the following folder structure:
```
project-root/
├── data/
│   ├── reference/      <- copy 14-may-25 contents here
│   ├── defective/      <- copy 15-may-25 contents here
│   ├── processed/
│   └── live/
├── models/
│   ├── backbone/
│   └── trained/
├── reports/
│   ├── training/
│   └── live/
├── src/
├── config/
├── tests/
├── Dockerfile
├── docker-compose.yml
└── README.md
```

Create `config/config.yaml`:
```yaml
data:
  reference_dir: data/reference
  defective_dir: data/defective
  live_dir: data/live
  img_size: 224
  train_split: 0.80
  val_split: 0.10
  holdout_split: 0.10
model:
  backbone: efficientnet_b4      # switch to mobilenet_v3_small if no GPU
  mode: supervised               # or: anomaly
  batch_size: 16
  epochs: 50
  lr: 0.0001
  early_stop_patience: 5
  threshold: null                # populated after evaluate.py run
camera:
  source: rtsp://192.168.1.100/stream   # or integer 0 for USB webcam
  fps_limit: 10
  lot_id: lot-001                # override per batch
reporting:
  output_dir: reports/live
  formats: [json, html, pdf]
  webhook_url: null              # optional Slack/Teams webhook
```

Create `requirements.txt`:
```
torch>=2.1.0
torchvision>=0.16.0
opencv-python>=4.8.0
scikit-learn>=1.3.0
Pillow>=10.0.0
numpy>=1.24.0
pandas>=2.0.0
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
pydantic>=2.0.0
rich>=13.0.0
loguru>=0.7.0
mlflow>=2.8.0
jinja2>=3.1.0
weasyprint>=60.0
grad-cam>=1.4.8
pytest>=7.4.0
httpx>=0.25.0
websockets>=12.0
pyyaml>=6.0
```

Run `pip install -r requirements.txt`. Confirm torch GPU availability.

**Acceptance:** `python -c "import torch; print('GPU:', torch.cuda.is_available())"` prints without error.

---

**Sprint 0.2 — Data Audit**

Create `src/ingest.py`. Implement an `--audit` mode that:
1. Walks `data/reference/` and `data/defective/` recursively
2. For each image file (`.jpg`, `.jpeg`, `.png`, `.bmp`):
   - Computes MD5 hash
   - Records: original path, parent folder (= lot name), sequence number from filename
   - Flags duplicates: same MD5 or same normalised filename in same lot
3. Prints a Rich table: total images, unique images, duplicate count, lots found, average images per lot
4. Saves full manifest to `reports/training/audit.json`

**Acceptance:** Running `python src/ingest.py --audit` completes without error and prints the summary table. Every image in both dated folders appears in `audit.json`.

---

### PHASE 1 — DATA PIPELINE

**Sprint 1.1 — Ingest, Dedup, Normalise**

Extend `src/ingest.py` with a `--process` mode:
1. Remove duplicate images (keep original, discard copies -- log each removal)
2. Normalise filenames: `{lot}_{seq:04d}.jpg` (e.g., `lot-A_0001.jpg`)
3. Apply stratified train/val/holdout split (80/10/10) by lot
4. Copy to `data/processed/{split}/{class}/` where class = `good` or `defective`
5. Write `data/processed/manifest.csv` with columns: original_path, processed_path, split, class, md5, lot

**Acceptance:** `manifest.csv` exists with one row per unique image. Directory counts in `data/processed/` match manifest.

---

**Sprint 1.2 — Dataset & DataLoader**

Create `src/dataset.py`:
- `DefectDataset(root_dir, split, transform)` extending `torch.utils.data.Dataset`
- Train transforms: RandomHorizontalFlip, RandomVerticalFlip, ColorJitter(0.2,0.2,0.2,0.1), RandomRotation(15), Resize(224), ToTensor, Normalize(ImageNet means)
- Val/test transforms: CenterCrop(224), Resize(224), ToTensor, Normalize
- `get_loaders(config)` returns `{train: DataLoader, val: DataLoader, holdout: DataLoader}`

Write `tests/test_dataset.py`:
- Assert `len(dataset) > 0`
- Assert `next(iter(loader))[0].shape == (batch_size, 3, 224, 224)`

**Acceptance:** `pytest tests/test_dataset.py -v` passes.

---

### PHASE 2 — MODEL TRAINING

**Sprint 2.1 — Model Definition**

Create `src/model.py`:
- `build_model(config)` function:
  - If `config.model.backbone == "efficientnet_b4"`: load pretrained EfficientNet-B4, replace classifier head with `nn.Linear(in_features, 2)`
  - If `mobilenet_v3_small`: similar head replacement
  - If `config.model.mode == "anomaly"`: add PatchCore memory bank (use `anomalib` or custom implementation) -- train only on good class
- Return model moved to available device (CUDA or CPU)

---

**Sprint 2.2 — Training Loop**

Create `src/train.py`:
1. Load config, build model, get data loaders
2. Optimizer: AdamW with lr from config, weight_decay=1e-4
3. Scheduler: CosineAnnealingLR over epochs
4. Loss: CrossEntropyLoss (supervised) or custom anomaly loss
5. AMP: use `torch.cuda.amp.GradScaler` if CUDA
6. Per epoch: train -> val -> log metrics
7. Early stopping: if val F1 doesn't improve for `patience` epochs, stop
8. Save top-3 checkpoints by val F1 to `models/trained/v{run_id}/epoch_{n}.pt`
9. MLflow: `mlflow.start_run()`, log all hyperparams, log metrics per epoch
10. Rich progress bar showing epoch, loss, F1

**Acceptance:** Running `python src/train.py` completes at least 3 epochs. `models/trained/` has at least one checkpoint. MLflow run appears in `mlruns/`.

---

**Sprint 2.3 — Threshold Calibration**

Create `src/evaluate.py`:
1. Load best checkpoint from `models/trained/v{run_id}/`
2. Run inference on val split
3. Sweep decision threshold 0.05 to 0.95 in steps of 0.01
4. For each threshold: compute precision, recall, F1, accuracy
5. Select threshold maximising F1; save to `models/trained/v{run_id}/threshold.json`
6. Save: confusion matrix PNG, ROC curve PNG, full classification report TXT
7. Print final metrics table with Rich

**Target:** Val F1 >= 0.85. If below: increase augmentation strength in config and retrain.

**Acceptance:** `threshold.json` exists. Confusion matrix PNG saved. Metrics printed.

---

### PHASE 3 — INFERENCE ENGINE

**Sprint 3.1 — Single-Image & Batch Inference**

Create `src/infer.py`:

Define `InferResult` (pydantic model):
```python
class InferResult(BaseModel):
    filename: str
    lot: str
    defective: bool
    confidence: float  # probability of defective class
    defect_map_path: Optional[str]  # path to Grad-CAM overlay image
    timestamp: str
```

Implement:
- `load_model(model_dir)` -> loads checkpoint + threshold from `threshold.json`
- `preprocess(image_or_path)` -> applies val transforms, returns tensor
- `infer_image(image_or_path, lot, model, threshold)` -> `InferResult`
  - If defective: generate Grad-CAM heatmap, save overlay to `reports/live/maps/`
- `infer_batch(folder, lot, model, threshold)` -> `list[InferResult]`
- CLI: `python src/infer.py --input path/to/folder --lot lot-name [--model-dir models/trained/v1]`

**Acceptance:** Running on `data/defective/` achieves >= 90% recall on holdout. Grad-CAM overlays saved for defective images.

---

**Sprint 3.2 — Warning Report Generator**

Create `src/report.py`:

JSON report structure:
```json
{
  "report_id": "uuid4",
  "generated_at": "ISO-8601",
  "lot": "lot-A",
  "batch_date": "2025-05-15",
  "model_version": "v1",
  "threshold": 0.72,
  "summary": {
    "total_inspected": 24,
    "total_defective": 3,
    "pass_rate": 0.875,
    "avg_confidence_defective": 0.91
  },
  "defective_images": [
    {
      "image": "lot-A_0003.jpg",
      "confidence": 0.94,
      "defect_map": "reports/live/maps/lot-A_0003_gradcam.jpg"
    }
  ]
}
```

HTML template (`src/templates/report.html`):
- Header: lot ID, date, pass rate badge (green/red)
- Image grid: all images, red border + confidence badge on defective ones
- Defect maps section: Grad-CAM overlays for each defective image
- Footer: model version, threshold, generation timestamp

PDF: render HTML via WeasyPrint.

Save to: `reports/live/{lot}_{date}_{timestamp}.{json|html|pdf}`

**Acceptance:** JSON validates against pydantic schema. HTML renders in browser. PDF has no missing images.

---

### PHASE 4 — LIVE STREAM SERVER

**Sprint 4.1 — FastAPI Server**

Create `src/stream.py`:

```python
# Endpoints:
GET  /health          -> {"status": "ok", "model_version": "v1", "device": "cuda"}
GET  /metrics         -> {"total_inspected": N, "total_defective": K, "uptime_s": T}
POST /infer           -> accepts multipart JPEG + form fields (lot, image_number)
                        -> returns InferResult JSON
WS   /ws/infer        -> accepts JPEG bytes as binary WS messages
                        -> sends InferResult JSON as text WS messages
```

Implementation details:
- Load model once at startup (FastAPI lifespan event)
- Thread-safe inference (use asyncio.Lock or run in ThreadPoolExecutor)
- Rate-limit to `fps_limit` from config
- On defect: append to `reports/live/alerts.jsonl` (JSON Lines, one per line)
- Optional: POST to `config.reporting.webhook_url` if set

Run with: `uvicorn src.stream:app --host 0.0.0.0 --port 8000 --workers 1`

**Acceptance:** `curl http://localhost:8000/health` returns 200. POST a JPEG returns InferResult JSON in < 200 ms (CPU) or < 100 ms (GPU).

---

**Sprint 4.2 — Camera Client**

Create `src/camera_client.py`:
- Read `config.camera.source` (RTSP URL string or int for USB)
- Open `cv2.VideoCapture(source)`
- Every `1/fps_limit` seconds: grab frame -> encode as JPEG -> send to WS `/ws/infer`
- Inject `lot` and `image_number` (auto-increment) as JSON header in WS message
- On defect response: print Rich alert panel to terminal; optionally play audio alert
- Graceful reconnect: if WS disconnects or camera drops, retry with exponential backoff (max 30 s)

CLI: `python src/camera_client.py --lot lot-001 --source rtsp://192.168.1.100/stream`

**Acceptance:** Client connects to running server, sends frames, prints results. Disconnecting the WebSocket -> client reconnects automatically within 10 s.

---

### PHASE 5 — INTEGRATION, HARDENING & DOCUMENTATION

**Sprint 5.1 — Docker**

Create `Dockerfile`:
```dockerfile
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "src.stream:app", "--host", "0.0.0.0", "--port", "8000"]
```

Create `docker-compose.yml` with services:
- `vision-server`: the FastAPI inference server
- `camera-client`: the camera feed client (depends_on: vision-server)
- Volumes: `./data:/app/data`, `./models:/app/models`, `./reports:/app/reports`
- Network: `inspection-net` (bridge)

**Sprint 5.2 — Tests**

Write the following tests in `tests/`:
- `test_ingest.py`: dedup logic, filename normalisation, split ratios
- `test_model.py`: model builds without error, forward pass shape correct
- `test_infer.py`: infer on a known-good image -> defective=False; on known-bad -> defective=True
- `test_report.py`: JSON report validates pydantic schema; HTML file created
- `test_stream.py`: FastAPI TestClient, POST a JPEG -> 200 + valid JSON

**Acceptance:** `pytest tests/ -v --tb=short` -> all tests pass.

**Sprint 5.3 — Documentation**

Write the following markdown files:

**`README.md`** — structured as:
1. System Overview (2 paragraphs)
2. Prerequisites (OS, GPU, Python version, camera requirements)
3. Installation (step-by-step commands)
4. Data Setup (how to place dated folders)
5. Training (commands + expected output)
6. Running Live Inspection (commands for server + client)
7. Reading Reports (how to interpret JSON/HTML/PDF)
8. Troubleshooting (top 10 issues + fixes)
9. Configuration Reference (every config.yaml key explained)

**`OPERATOR_GUIDE.md`** — non-technical, for factory operators:
1. What is this system?
2. How to start it (one command)
3. What the alert means
4. How to find the report
5. What to do with a defective part
6. Who to call if something goes wrong

**`MODEL_CARD.md`**:
- Training data: N good images from X lots, M defective images from Y lots
- Architecture: backbone name, parameter count
- Performance: precision, recall, F1, ROC-AUC on holdout set
- Known limitations: lighting conditions, part orientations tested
- Retraining guide: when and how to retrain

**Acceptance:** All three docs exist. README install instructions work on a fresh machine.

---

### PHASE 6 — APEX V3 INTEGRATION (OPTIONAL — run last)

**Sprint 6.1 — Self-Learning Hook**

After every 100 live inferences:
1. Compute rolling precision/recall from `alerts.jsonl` (requires human-labelled corrections -- add a `--label` flag to camera client)
2. Write performance snapshot to `evolution-engine/quality-tracker.md`
3. If recall drops below 0.88: write a retraining job request to `evolution-engine/auto-improve.md`

**Sprint 6.2 — Multi-Model Consensus for Borderline Cases**

For any inference where `0.45 < confidence < 0.55`:
1. Log image to `data/borderline/`
2. Optionally call Anthropic Claude Vision API (or GPT-4o Vision) for a second opinion
3. Use majority vote; log final decision + provenance to the warning report

---

### FINAL VERIFICATION CHECKLIST

Before marking the project complete, confirm:
- [ ] `pytest tests/ -v` -> all pass
- [ ] `python src/ingest.py --audit` -> audit.json created
- [ ] `python src/train.py` -> model trains, checkpoint saved
- [ ] `python src/evaluate.py` -> threshold.json + confusion matrix saved
- [ ] `python src/infer.py --input data/defective/lot-C/ --lot lot-C` -> report generated, >= 90% recall
- [ ] `uvicorn src.stream:app --port 8000` -> server starts, /health returns 200
- [ ] `python src/camera_client.py --source 0` -> connects to server, frames processed
- [ ] `docker compose up` -> both services start, no errors in logs
- [ ] README.md, OPERATOR_GUIDE.md, MODEL_CARD.md all exist and are complete

---

### STYLE GUIDELINES FOR YOUR CODE

1. Every function has a docstring (Google style)
2. Every module has a `if __name__ == "__main__":` block that shows basic usage
3. All file paths are resolved with `pathlib.Path`, never string concatenation
4. All logging via `loguru` (not `print`, not stdlib `logging`)
5. All config loaded once at startup via `pydantic_settings` or PyYAML into a dataclass
6. No hardcoded paths -- everything from config.yaml
7. Type hints on every function signature

---

### START NOW

Begin with **Phase 0, Sprint 0.1**. Scaffold the full folder structure and create `config/config.yaml` and `requirements.txt`. Confirm with me after each sprint's acceptance criteria are met before proceeding to the next sprint.

---
