# System Architecture — APEX Vision Defect Detection

## High-Level Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        APEX V3 Supervisor                        │
│           GPT-4o · Gemini · DeepSeek V4 · Qwen 480B             │
└───────────────────────────┬─────────────────────────────────────┘
                            │ orchestrates
          ┌─────────────────┼──────────────────┐
          ▼                 ▼                  ▼
  ┌───────────────┐ ┌──────────────┐ ┌──────────────────┐
  │  Data Pipeline│ │  ML Training │ │  Live Inference  │
  │  (apex-pipe)  │ │  (apex-ml)   │ │  (stream.py)     │
  └───────┬───────┘ └──────┬───────┘ └────────┬─────────┘
          │                │                   │
          ▼                ▼                   ▼
  ┌───────────────┐ ┌──────────────┐ ┌──────────────────┐
  │  ingest.py    │ │  model.py    │ │  FastAPI WS      │
  │  dedup, norm  │ │  train.py    │ │  /ws/infer       │
  │  split        │ │  evaluate.py │ │  < 100ms GPU     │
  └───────┬───────┘ └──────┬───────┘ └────────┬─────────┘
          │                │                   │
          ▼                ▼                   ▼
  ┌───────────────────────────────────────────────────────┐
  │                    Storage Layer                       │
  │  data/processed/  models/trained/  reports/live/      │
  └───────────────────────────────────────────────────────┘
          │                                   │
          ▼                                   ▼
  ┌───────────────┐               ┌──────────────────────┐
  │  Robotic      │               │  Alert Dashboard     │
  │  Camera Feed  │               │  + Push Notification │
  │  RTSP/USB     │               │  (apex-mobile)       │
  └───────────────┘               └──────────────────────┘
```

## Module Interaction Flow

```
[Camera] → JPEG bytes → [stream.py WebSocket] 
                              │
                        preprocess()
                              │
                        [model.py infer()]
                              │
                    ┌─────────┴──────────┐
                 GOOD                DEFECTIVE
                    │                    │
               log_ok()          emit_alert()
                                         │
                                  report.py
                                         │
                              ┌──────────┴──────────┐
                           JSON report          HTML/PDF
                                                     │
                                            apex-analytics
                                            trend tracking
```

## Camera Integration

### Basler / GigE Vision
```python
from pypylon import pylon
camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
```

### Cognex In-Sight
- Use Cognex SDK or RTSP endpoint from camera web server
- `rtsp://cognex-ip:554/h264`

### Generic USB / OpenCV
```python
cap = cv2.VideoCapture(0)  # or device index
cap.set(cv2.CAP_PROP_FPS, 10)
```

### Generic RTSP (most IP cameras)
```python
cap = cv2.VideoCapture("rtsp://user:pass@ip:554/stream1")
```

## Performance Targets

| Metric | GPU (RTX 3060+) | CPU only |
|--------|-----------------|----------|
| Inference latency | < 80 ms | < 400 ms |
| Throughput | > 12 FPS | > 2.5 FPS |
| Training time (24 imgs×6 lots) | ~15 min | ~90 min |
| Model size (EfficientNet-B4) | ~74 MB | same |
| RAM usage | 2–4 GB VRAM | 1–2 GB RAM |

## Scalability Notes

- For > 10 cameras: deploy `stream.py` behind an nginx load balancer
- For > 1000 images/day: add Celery task queue for async report generation  
- For edge deployment: export model to ONNX or TensorRT, run on Jetson Orin
