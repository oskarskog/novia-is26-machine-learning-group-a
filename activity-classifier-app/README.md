# Phyphox Activity Classifier

A small FastAPI app for receiving two-second accelerometer/gyroscope segments and classifying them with models exported from the time- and frequency-domain notebooks.

## Run

From this directory:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` on the computer running the app. For the phone to reach it, use the computer's LAN IP/DNS name in the page and ensure both devices can communicate on that network. The app binds to all interfaces. Do not expose this unauthenticated development API directly to the public internet.

## Run with Docker

Build from this directory so the exported model files are included in the image:

```bash
docker build -t phyphox-activity-classifier:local .
docker run --rm --name phyphox-activity-classifier \
  --publish 8000:8000 \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --cap-drop=ALL --security-opt=no-new-privileges \
  phyphox-activity-classifier:local
```

Open `http://localhost:8000` on the host. Enter its LAN IP or DNS name in the page for phyphox to reach it. The image includes a health check, runs as a non-root user, omits the build toolchain from the runtime stage, and uses one Uvicorn worker because the live prediction state is in memory. Rebuild the image after regenerating model artifacts.

## Export classifier artifacts

Run all cells in `../time_domain_analysis.ipynb` and `../frequency_domain_analysis.ipynb`, including the final model export cell in each. The cells write joblib bundles under `models/time_domain/` and `models/frequency_domain/`. Restart the app after exporting. Each bundle contains a fitted estimator and exact ordered feature columns. The SVM uses a five-fold sigmoid calibration pipeline so it exposes `predict_proba` for the UI's confidence display; regenerate the SVM bundles if you change the SVM definition. Neural-network exports can be placed in `models/neural_network/` using the same bundle contract (an estimator implementing `predict`, feature column names, and a domain identifier); the UI and response schema already reserve a neural-network group.

The runtime endpoint accepts one segment at a time. The generated phyphox experiment posts flat arrays to `/api/phyphox`; a direct client can use the nested `/api/segment` form:

```http
POST /api/segment
Content-Type: application/json
```

```json
{
  "session_id": "phone-1",
  "sequence": 1,
  "timestamp": 12.0,
  "accelerometer_unit": "g",
  "accelerometer": {"x": [0.0], "y": [0.0], "z": [1.0]},
  "gyroscope_unit": "rad/s",
  "gyroscope": {"x": [0.0], "y": [0.0], "z": [0.0]}
}
```

Each axis array contains samples collected during that two-second interval. The nested endpoint converts acceleration from g to m/s² when requested; phyphox's accelerometer-with-gravity output is already in m/s². The phyphox experiment clears each sent buffer, and the API also ignores exact duplicate payloads. The nested endpoint supports a monotonically increasing `sequence` per session. Use `POST /api/settings/domain` with `{"domain":"time_domain"}` or `{"domain":"frequency_domain"}` to choose the feature family. Use `POST /api/settings/model` with `{"model_name":"Random forest"}` (or another loaded model name) to choose the classifier. The UI selectors call these endpoints; selections apply to subsequent segments and reset to time domain / logistic regression when the server restarts. The Classification view plots accelerometer and gyroscope x/y/z samples over a rolling 10-second window; an animated figure beneath the plots performs the predicted activity. The live indicator pulses on each batch and returns to idle when data stops arriving. `GET /api/history?seconds=10&max_points=300` provides the downsampled chart history. Latest predictions are available at `GET /api/latest`; `GET /api/status` reports loaded models and the active domain.

## Phyphox experiment / QR

The web UI generates a QR code for `/experiment.phyphox`. Scan it from phyphox to load an experiment that reads the accelerometer (with gravity) and gyroscope, then POSTs their x/y/z axes and sensor timestamps to `/api/phyphox` every 2 seconds. It sets `keep="false"` for each send so sent buffers are cleared and each request contains new samples. The endpoint accepts phyphox's flat JSON-array body, including `acc_t` and `gyro_t` for uniform frequency resampling. The separate `/api/segment` endpoint also accepts the documented nested payload format.

This uses phyphox's documented [`http/post` network service](https://github.com/phyphox/phyphox-docs/blob/main/docs/file-format/network-connections.md) and [online QR transfer](https://github.com/phyphox/phyphox-docs/blob/main/docs/transferring-experiments.md). The generated experiment uses file format 1.11, required for the network block. The connection is plain HTTP and intended for a trusted local network. Do not expose it directly to the public internet.

## Model compatibility note

Live time-domain features center each received two-second vector-magnitude window before extracting the same statistics used in the time-domain notebook. The notebook's segmentation cell does the same, and its export cell writes fitted full-data estimators. Frequency-domain processing uses the same 50 Hz resampling, Hann-windowed FFT, and feature definitions as the frequency notebook.
