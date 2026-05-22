# APEX-V5 Operator Guide

## What is this system?

APEX-V5 is an automated visual inspection system for automotive interior trim panels. It uses a camera and AI to detect defects on the production line in real time.

## Status Badges

- **GREEN (PASS)** — Part is good. Continue production.
- **RED (FAIL)** — Defect detected. Remove the part and inspect manually.
- **AMBER (EDGE)** — Score is close to threshold. May need human review.

## When a FAIL is detected

1. Remove the flagged part from the production line.
2. Note the frame ID shown in the alert.
3. Inspect the part manually to confirm the defect.
4. Open the `/mlops/review` dashboard and submit your verdict (good/defective).
5. If the part is actually good, your feedback helps the system learn.

## Submitting feedback

1. Go to `http://<server-ip>:8000/mlops/review` in a browser.
2. Look at the flagged image.
3. Click "Good" or "Defective" to submit your label.
4. The system will use your feedback for the next model retraining.

## Starting the system

On the factory floor PC:

```bash
# Start the inference server
uvicorn src.api.server:app --host 0.0.0.0 --port 8000

# Start the camera client (in a new terminal)
python -m src.camera.client --source rtsp://camera-ip/stream --lot LotA
```

## Escalation

- **False alarms (PASS parts flagged as FAIL)**: Adjust threshold in `config/system.yaml` or retrain
- **Missed defects (FAIL parts flagged as PASS)**: Contact the ML engineering team
- **Camera not working**: Check cables, restart the client
