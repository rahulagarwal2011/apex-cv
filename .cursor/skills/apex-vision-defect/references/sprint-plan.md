# Sprint Plan — APEX Vision Defect Detection
# Total estimated time: 4–6 days solo / 2–3 days with APEX V3 swarm

---

## Phase 0 — Data Audit & Environment Setup (Day 0, ~3 hours)

### Sprint 0.1 — Environment Bootstrap
**Goal:** Reproducible dev environment, zero "works on my machine" issues.

Tasks:
- [ ] Create `requirements.txt` and `Dockerfile`
- [ ] Install: `torch torchvision opencv-python scikit-learn pillow pandas fastapi uvicorn pydantic rich loguru mlflow weasyprint jinja2`
- [ ] Verify GPU: `python -c "import torch; print(torch.cuda.is_available())"`
- [ ] Create folder scaffold (see SKILL.md §Folder Layout)

Acceptance Criteria:
- `docker compose up` starts without errors
- `pytest tests/ -v` passes (0 test failures, even with empty stubs)

### Sprint 0.2 — Data Audit
**Goal:** Know exactly what you have before training anything.

Tasks:
- [ ] Run `python src/ingest.py --audit` → prints: total images, duplicates, filename anomalies
- [ ] Confirm image dimensions are consistent (or log mismatches)
- [ ] Confirm label distribution: N good images across M lots, K defective images across L lots
- [ ] Log all duplicate filenames (e.g., `1 (1).jpeg`) to `reports/training/audit.json`

Acceptance Criteria:
- `audit.json` lists every image with: original path, normalised name, MD5, split assignment, is_duplicate flag
- Zero unaccounted-for images

---

## Phase 1 — Data Pipeline (Day 1, ~4 hours)

### Sprint 1.1 — Ingest & Dedup
Tasks:
- [ ] Implement `ingest.py`: walk dated folders, compute MD5, flag duplicates, normalise filenames
- [ ] Apply train/val/holdout split (80/10/10) stratified by lot
- [ ] Copy processed images to `data/processed/{split}/{class}/`
- [ ] Write `data/processed/manifest.csv` (original_path, processed_path, split, class, md5)

### Sprint 1.2 — Dataset & DataLoader
Tasks:
- [ ] Implement `dataset.py`: PyTorch `Dataset` wrapping `data/processed/`
- [ ] Augmentations for train: random horizontal/vertical flip, color jitter, random rotation ±15°
- [ ] Augmentations for val/test: centre crop only
- [ ] Verify batch loading: `next(iter(loader))` returns tensors of correct shape

Acceptance Criteria:
- `manifest.csv` has one row per unique image
- DataLoader iterates without error; tensor shape = `(B, 3, 224, 224)`

---

## Phase 2 — Model Training (Day 1–2, ~5 hours)

### Sprint 2.1 — Model Definition
Tasks:
- [ ] Implement `model.py`: EfficientNet-B4 (GPU) or MobileNetV3-Small (CPU) backbone
- [ ] Replace classifier head: `Linear(in_features, 2)` for supervised mode
- [ ] Add `AnomalyHead` option: PatchCore memory bank for unsupervised mode
- [ ] Config-driven: read `config/config.yaml` for backbone choice and mode

### Sprint 2.2 — Training Loop
Tasks:
- [ ] Implement `train.py` with AMP (mixed precision on GPU), CrossEntropy loss
- [ ] Early stopping on val F1 (patience = 5 epochs)
- [ ] Checkpoint top-3 models by val F1 to `models/trained/vN/`
- [ ] MLflow run logging: loss, accuracy, precision, recall, F1, ROC-AUC per epoch
- [ ] Rich progress bar in terminal

### Sprint 2.3 — Threshold Calibration
Tasks:
- [ ] Implement `evaluate.py`: sweep threshold 0.05–0.95
- [ ] Select & save threshold maximising F1 to `models/trained/vN/threshold.json`
- [ ] Output: confusion matrix PNG, ROC curve PNG, classification report TXT

Acceptance Criteria:
- Model trains to completion without OOM or NaN losses
- Val F1 ≥ 0.85 (target; retrain with augmentation if below)
- `threshold.json` exists and contains a float in (0, 1)
- Confusion matrix and ROC curve saved to `reports/training/`

---

## Phase 3 — Inference Engine (Day 2–3, ~4 hours)

### Sprint 3.1 — Single-Image & Batch Inference
Tasks:
- [ ] Implement `infer.py`:
  - `infer_image(path) -> InferResult`
  - `infer_batch(folder) -> list[InferResult]`
  - `InferResult`: `{filename, lot, defective, confidence, defect_map_path}`
- [ ] Generate Grad-CAM heatmap for defective images (saved as overlay PNG)
- [ ] CLI: `python src/infer.py --input data/live/ --lot lot-C`

### Sprint 3.2 — Warning Report Generator
Tasks:
- [ ] Implement `report.py`: consume list of `InferResult` → JSON report
- [ ] Jinja2 HTML template: image grid with red borders on defective, confidence badge
- [ ] WeasyPrint PDF export
- [ ] Report filename: `{lot}_{batch-date}_{timestamp}.{json|html|pdf}`

Acceptance Criteria:
- `infer.py` on defective folder achieves ≥ 90 % recall on holdout set
- Report JSON validates against schema (use `pydantic` model)
- HTML report renders correctly in browser; images load

---

## Phase 4 — Live Stream Server (Day 3–4, ~5 hours)

### Sprint 4.1 — FastAPI WebSocket Server
Tasks:
- [ ] Implement `stream.py`:
  - `POST /infer` — single JPEG → InferResult JSON (for REST polling)
  - `WS /ws/infer` — continuous JPEG frames → streaming JSON results
  - `GET /health` — liveness probe
  - `GET /metrics` — Prometheus-compatible counters
- [ ] Rate-limit to configured `fps_limit` in config.yaml
- [ ] Thread-safe model loading (singleton)

### Sprint 4.2 — Camera Client
Tasks:
- [ ] Implement `camera_client.py`: reads from RTSP/USB, sends frames to `stream.py` via WS
- [ ] Configurable: source URL, FPS limit, lot/batch metadata injected per frame
- [ ] Graceful reconnect on camera disconnect

### Sprint 4.3 — Alert System
Tasks:
- [ ] On defect detection: write to `reports/live/alerts.jsonl` (append-only)
- [ ] Optional: POST webhook to Slack/Teams URL (config-driven)
- [ ] Optional: emit SSE event for web dashboard

Acceptance Criteria:
- Server handles 10 FPS JPEG stream without queue buildup
- Inference latency p95 < 100 ms (GPU) / < 500 ms (CPU)
- WebSocket client auto-reconnects within 5 s after camera drop
- Alert written to `alerts.jsonl` within 200 ms of defect detection

---

## Phase 5 — Robotic Camera Integration & Hardening (Day 4–5)

### Sprint 5.1 — Hardware Integration
Tasks:
- [ ] Test with actual camera: Basler / Cognex / USB / IP
- [ ] Calibrate frame crop/ROI to part inspection area
- [ ] Tune `fps_limit` and resolution for real hardware throughput

### Sprint 5.2 — Production Hardening
Tasks:
- [ ] Dockerfile with CUDA base image (for GPU server)
- [ ] `docker-compose.yml`: vision-server, camera-client, optional dashboard
- [ ] Systemd service file for auto-start on boot
- [ ] Log rotation (loguru sink with rotation="100 MB")
- [ ] Model versioning: symlink `models/trained/current → vN`

### Sprint 5.3 — Documentation & Handoff
Tasks:
- [ ] README.md: install, configure, train, run, interpret reports
- [ ] `OPERATOR_GUIDE.md`: non-technical runbook for factory floor operators
- [ ] `MODEL_CARD.md`: training data, performance metrics, known limitations
- [ ] Diagrams: system architecture, camera wiring, network topology

Acceptance Criteria:
- End-to-end test: insert known-defective part → alert generated in < 2 s
- Operator can start/stop system using README alone
- All unit tests pass: `pytest tests/ -v --tb=short`

---

## Phase 6 — APEX V3 Evolution Integration (Day 5–6, optional)

### Sprint 6.1 — Self-Learning Hook
- After every 100 live inferences, log performance to `quality-tracker.md`
- If recall drops below 0.88, trigger `auto-improve.md` to queue retraining
- `apex-pipeline` agent handles CI/CD for model promotion

### Sprint 6.2 — Multi-Model Consensus (borderline cases)
- If `0.45 < confidence < 0.55`: send image to Supervisor V3
- Supervisor returns majority vote from GPT-4o Vision + Gemini Vision + APEX multimodal
- Final decision logged with provenance

---

## Summary Table

| Phase | Name | Duration | Key Output |
|-------|------|----------|------------|
| 0 | Audit & Env | 3 h | audit.json, folder scaffold |
| 1 | Data Pipeline | 4 h | manifest.csv, DataLoaders |
| 2 | Model Training | 5 h | trained checkpoint, threshold.json |
| 3 | Inference Engine | 4 h | infer.py, report.py |
| 4 | Live Stream | 5 h | stream.py, camera_client.py |
| 5 | Integration | 5 h | Docker, docs, e2e test |
| 6 | APEX Evolution | 4 h | self-learning hooks |
| **Total** | | **~26–30 h** | Production-ready system |
