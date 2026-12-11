from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = Path(os.environ.get("ACTIVITY_MODEL_DIR", ROOT / "models"))
SAMPLE_LENGTH = 2.0
G_TO_M_S2 = 9.80665
MAX_BODY_BYTES = 2_000_000

app = FastAPI(title="Phyphox Activity Classifier", version="0.1.0")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

models: dict[str, list[dict[str, Any]]] = {"time_domain": [], "frequency_domain": [], "neural_network": []}
model_errors: list[str] = []
latest: dict[str, Any] = {"updated_at": None, "segment_id": None, "predictions": {}, "sample_counts": {}}
selected_domain: Literal["time_domain", "frequency_domain"] = "time_domain"
selected_model: str | None = None
last_sequence: dict[str, int] = {}
last_fingerprint: dict[str, str] = {}
sensor_history: dict[str, deque[dict[str, float]]] = {
    "accelerometer": deque(maxlen=4000),
    "gyroscope": deque(maxlen=4000),
}
state_lock = threading.Lock()


def load_models() -> None:
    for path in sorted(MODEL_ROOT.rglob("*.joblib")):
        try:
            artifact = joblib.load(path)
            if not isinstance(artifact, dict) or "estimator" not in artifact or "feature_columns" not in artifact:
                raise ValueError("expected a joblib dictionary with estimator and feature_columns")
            domain = artifact.get("domain", path.parent.name)
            if domain not in models:
                models[domain] = []
            models[domain].append({**artifact, "filename": path.name})
        except Exception as exc:
            model_errors.append(f"{path.name}: {exc}")


load_models()
for domain_models in models.values():
    domain_models.sort(key=lambda model: model.get("model_name", model["filename"]).casefold())
selected_model = next(
    (model.get("model_name", model["filename"]) for model in models["time_domain"]
     if model.get("model_name") == "Logistic regression"),
    models["time_domain"][0].get("model_name", models["time_domain"][0]["filename"])
    if models["time_domain"] else None,
)


class DomainSelection(BaseModel):
    domain: Literal["time_domain", "frequency_domain"]


class ModelSelection(BaseModel):
    model_name: str = Field(min_length=1, max_length=100)


class SegmentPayload(BaseModel):
    session_id: str = Field(default="phyphox", min_length=1, max_length=100)
    sequence: int | None = Field(default=None, ge=0)
    timestamp: float | None = None
    accelerometer: Any
    gyroscope: Any
    # The nested endpoint defaults to g; phyphox's accelerometer-with-gravity output is m/s^2.
    accelerometer_unit: str = "g"
    gyroscope_unit: str = "rad/s"


def _axes(data: Any, sensor: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accept {x:[], y:[], z:[]} or [{x,y,z}, ...] records."""
    try:
        if isinstance(data, dict):
            xs, ys, zs = (np.asarray(data[k], dtype=float).reshape(-1) for k in ("x", "y", "z"))
        elif isinstance(data, list):
            xs = np.asarray([row["x"] for row in data], dtype=float)
            ys = np.asarray([row["y"] for row in data], dtype=float)
            zs = np.asarray([row["z"] for row in data], dtype=float)
        else:
            raise ValueError("expected object of axis arrays or list of xyz objects")
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, f"Invalid {sensor} samples: {exc}") from exc
    if not (len(xs) == len(ys) == len(zs)) or len(xs) < 8:
        raise HTTPException(422, f"{sensor} x/y/z arrays must have matching lengths (at least 8 samples)")
    if not (np.isfinite(xs).all() and np.isfinite(ys).all() and np.isfinite(zs).all()):
        raise HTTPException(422, f"{sensor} samples must be finite numbers")
    return xs, ys, zs


def _extract_time_features(magnitude: np.ndarray, prefix: str) -> dict[str, float]:
    centered = magnitude - np.mean(magnitude)
    return {
        f"{prefix} Mean": float(np.mean(centered)),
        f"{prefix} Standard deviation": float(np.std(centered, ddof=1)),
        f"{prefix} RMS": float(np.sqrt(np.mean(centered**2))),
        f"{prefix} Maximum": float(np.max(centered)),
        f"{prefix} Peak-to-peak": float(np.ptp(centered)),
        f"{prefix} MADiff": float(np.mean(np.abs(np.diff(centered)))),
        f"{prefix} Skewness": float(skew(centered, bias=True)),
        f"{prefix} Kurtosis": float(kurtosis(centered, fisher=True, bias=True)),
    }


def _frequency_features(
    magnitude: np.ndarray, prefix: str, timestamps: np.ndarray | None = None, sample_rate: float = 50.0
) -> dict[str, float]:
    n = int(round(SAMPLE_LENGTH * sample_rate))
    if len(magnitude) < 8:
        raise HTTPException(422, "A frequency feature segment needs at least 8 samples per sensor")
    if timestamps is not None:
        if len(timestamps) != len(magnitude) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
            raise HTTPException(422, f"{prefix} timestamps must be finite, increasing, and match the sample count")
        src_t = timestamps - timestamps[0]
    else:
        # For nested API callers without timestamps, assume uniformly spaced samples in 2 seconds.
        src_t = np.linspace(0.0, SAMPLE_LENGTH, num=len(magnitude), endpoint=False)
    target_t = src_t[0] + np.arange(n) / sample_rate
    x = np.interp(target_t, src_t, magnitude)
    x = (x - x.mean()) * np.hanning(n)
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(n, d=1 / sample_rate)[1:]
    power = power[1:]
    total = float(power.sum())
    if total <= 0 or not math.isfinite(total):
        power = np.full_like(power, 1e-12)
        total = float(power.sum())
    p = power / total
    centroid = float((freqs * p).sum())
    out = {
        f"{prefix} Dominant frequency": float(freqs[np.argmax(power)]),
        f"{prefix} Spectral centroid": centroid,
        f"{prefix} Spectral spread": float(np.sqrt(((freqs - centroid) ** 2 * p).sum())),
        f"{prefix} Spectral entropy": float(-(p * np.log2(p + 1e-12)).sum() / np.log2(len(p))),
        f"{prefix} Total power (log)": float(np.log10(total + 1e-12)),
    }
    for low, high in [(0.5, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 25)]:
        out[f"{prefix} Band {low:g}-{high:g} Hz"] = float(p[(freqs >= low) & (freqs < high)].sum())
    return out


def _predict(domain: str, features: dict[str, float], model_name: str | None) -> dict[str, Any]:
    result = {}
    for artifact in models.get(domain, []):
        artifact_name = artifact.get("model_name", artifact["filename"])
        if model_name is not None and artifact_name != model_name:
            continue
        columns = artifact["feature_columns"]
        try:
            row = np.asarray([[features[name] for name in columns]], dtype=float)
            estimator = artifact["estimator"]
            label = str(estimator.predict(row)[0])
            prediction: dict[str, Any] = {"activity": label}
            if hasattr(estimator, "predict_proba"):
                probs = estimator.predict_proba(row)[0]
                class_names = [str(x) for x in estimator.classes_]
                prediction["confidence"] = float(np.max(probs))
                prediction["probabilities"] = {name: float(p) for name, p in zip(class_names, probs)}
            result[artifact_name] = prediction
        except KeyError as exc:
            model_errors.append(f"{artifact['filename']}: feature missing {exc}")
        except Exception as exc:
            model_errors.append(f"{artifact['filename']}: prediction error: {exc}")
    return result


@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/status")
def status():
    with state_lock:
        domain = selected_domain
        model_name = selected_model
        current_latest = dict(latest)
    return {
        "models": {name: [m.get("model_name", m["filename"]) for m in entries]
                   for name, entries in models.items()},
        "model_errors": model_errors[-10:],
        "sample_length_seconds": SAMPLE_LENGTH,
        "selected_domain": domain,
        "selected_model": model_name,
        "latest": current_latest,
    }


@app.post("/api/settings/domain")
def set_domain(selection: DomainSelection):
    global selected_domain, selected_model
    with state_lock:
        selected_domain = selection.domain
        available = [model.get("model_name", model["filename"]) for model in models[selected_domain]]
        if selected_model not in available:
            selected_model = next(
                (name for name in available if name == "Logistic regression"),
                available[0] if available else None,
            )
        latest["predictions"] = {}
        latest["active_domain"] = selected_domain
        latest["active_model"] = selected_model
    return {"selected_domain": selected_domain, "selected_model": selected_model}


@app.post("/api/settings/model")
def set_model(selection: ModelSelection):
    global selected_model
    with state_lock:
        available = [model.get("model_name", model["filename"]) for model in models[selected_domain]]
        if selection.model_name not in available:
            raise HTTPException(422, f"Model {selection.model_name!r} is not available for {selected_domain}")
        selected_model = selection.model_name
        latest["predictions"] = {}
        latest["active_model"] = selected_model
    return {"selected_domain": selected_domain, "selected_model": selected_model}


@app.get("/api/latest")
def get_latest():
    return latest


@app.get("/api/history")
def get_history(
    seconds: float = Query(default=10.0, ge=1.0, le=60.0),
    max_points: int = Query(default=300, ge=20, le=1000),
):
    """Return a bounded rolling history of raw axes for the live UI charts."""
    now = time.time()
    cutoff = now - seconds
    with state_lock:
        history = {}
        for sensor_name, entries in sensor_history.items():
            recent = [item for item in entries if cutoff <= item["time"] <= now]
            if len(recent) > max_points:
                indices = np.linspace(0, len(recent) - 1, max_points, dtype=int)
                recent = [recent[index] for index in indices]
            history[sensor_name] = recent
    return {"window_seconds": seconds, "now": now, **history}


async def _classify_body(body: dict[str, Any], request: Request):
    """Normalize either the app JSON schema or phyphox's flat HTTP/POST buffer JSON."""
    if {"acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"}.issubset(body):
        client_host = request.client.host if request.client else "phyphox"
        payload = SegmentPayload(
            session_id=str(body.get("session_id", client_host)),
            sequence=body.get("sequence"),
            timestamp=body.get("timestamp"),
            accelerometer={"x": body["acc_x"], "y": body["acc_y"], "z": body["acc_z"]},
            gyroscope={"x": body["gyro_x"], "y": body["gyro_y"], "z": body["gyro_z"]},
            # phyphox accelerometer (with g) reports m/s²; "with g" means gravity is included.
            accelerometer_unit="m/s^2",
            gyroscope_unit="rad/s",
        )
    else:
        try:
            payload = SegmentPayload.model_validate(body)
        except Exception as exc:
            raise HTTPException(422, f"Invalid segment payload: {exc}") from exc

    fingerprint = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if payload.sequence is not None:
        with state_lock:
            previous = last_sequence.get(payload.session_id, -1)
            if payload.sequence <= previous:
                return {"accepted": False, "duplicate": True, "last_sequence": previous}
    else:
        with state_lock:
            if last_fingerprint.get(payload.session_id) == fingerprint:
                return {"accepted": False, "duplicate": True}

    ax, ay, az = _axes(payload.accelerometer, "accelerometer")
    gx, gy, gz = _axes(payload.gyroscope, "gyroscope")
    if payload.accelerometer_unit.lower() in {"g", "gee"}:
        ax, ay, az = ax * G_TO_M_S2, ay * G_TO_M_S2, az * G_TO_M_S2
    elif payload.accelerometer_unit.lower() not in {"m/s^2", "m/s2", "ms-2"}:
        raise HTTPException(422, "accelerometer_unit must be 'g' or 'm/s^2'")
    if payload.gyroscope_unit.lower() not in {"rad/s", "rad/s^1", "radian/s"}:
        raise HTTPException(422, "gyroscope_unit must be 'rad/s'")

    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag = np.sqrt(gx**2 + gy**2 + gz**2)

    def timestamps_for(key: str, sensor_name: str, expected: int) -> np.ndarray | None:
        raw = body.get(key)
        if raw is None and isinstance(body.get(sensor_name), dict):
            raw = body[sensor_name].get("t")
        if raw is None:
            return None
        try:
            result = np.asarray(raw, dtype=float).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, f"Invalid {key} timestamps") from exc
        if len(result) != expected or not np.isfinite(result).all() or np.any(np.diff(result) <= 0):
            raise HTTPException(422, f"{key} must be finite, increasing, and match the sensor sample count")
        return result

    acc_t = timestamps_for("acc_t", "accelerometer", len(ax))
    gyro_t = timestamps_for("gyro_t", "gyroscope", len(gx))
    received_at = time.time()

    def sample_times(timestamps: np.ndarray | None, count: int) -> np.ndarray:
        if timestamps is None:
            return received_at - SAMPLE_LENGTH + np.arange(count) * (SAMPLE_LENGTH / count)
        # Sensor timestamps are relative to the experiment clock; align the newest sample
        # to request arrival so accelerometer and gyro share a live 10-second time axis.
        return received_at - (timestamps[-1] - timestamps)

    acc_sample_times = sample_times(acc_t, len(ax))
    gyro_sample_times = sample_times(gyro_t, len(gx))
    with state_lock:
        domain_for_segment = selected_domain
        model_for_segment = selected_model

    feature_map: dict[str, float] = {}
    if domain_for_segment == "time_domain":
        feature_map.update(_extract_time_features(acc_mag, "Accelerometer"))
        feature_map.update(_extract_time_features(gyro_mag, "Gyroscope"))
    else:
        feature_map.update(_frequency_features(acc_mag, "Accelerometer", acc_t))
        feature_map.update(_frequency_features(gyro_mag, "Gyroscope", gyro_t))

    predictions = {domain_for_segment: _predict(domain_for_segment, feature_map, model_for_segment)}
    result = {
        "accepted": True,
        "session_id": payload.session_id,
        "sequence": payload.sequence,
        "timestamp": payload.timestamp,
        "active_domain": domain_for_segment,
        "active_model": model_for_segment,
        "received_at": received_at,
        "sample_counts": {"accelerometer": len(ax), "gyroscope": len(gx)},
        "predictions": predictions,
    }
    with state_lock:
        if payload.sequence is not None:
            previous = last_sequence.get(payload.session_id, -1)
            if payload.sequence <= previous:
                return {"accepted": False, "duplicate": True, "last_sequence": previous}
            last_sequence[payload.session_id] = payload.sequence
        last_fingerprint[payload.session_id] = fingerprint
        for sensor_name, sample_time, xs, ys, zs in (
            ("accelerometer", acc_sample_times, ax, ay, az),
            ("gyroscope", gyro_sample_times, gx, gy, gz),
        ):
            sensor_history[sensor_name].extend(
                {"time": float(t), "x": float(x), "y": float(y), "z": float(z)}
                for t, x, y, z in zip(sample_time, xs, ys, zs)
            )
        latest.update(result)
    return result


@app.post("/api/segment")
async def receive_segment(request: Request):
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_BODY_BYTES:
        raise HTTPException(413, "Segment payload too large")
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(400, "Expected a JSON request body") from exc
    if not isinstance(body, dict):
        raise HTTPException(422, "JSON body must be an object")
    return await _classify_body(body, request)


@app.post("/api/phyphox")
async def receive_phyphox(request: Request):
    """Receive the flat JSON-array payload emitted by phyphox HTTP/POST."""
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_BODY_BYTES:
        raise HTTPException(413, "Segment payload too large")
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(400, "Expected a JSON request body") from exc
    if not isinstance(body, dict):
        raise HTTPException(422, "JSON body must be an object")
    return await _classify_body(body, request)


@app.get("/api/qr.png")
def qr_png(url: str):
    if len(url) > 2048 or not url.startswith(("http://", "https://")):
        raise HTTPException(422, "url must be an http(s) URL")
    try:
        import qrcode
        image = qrcode.make(url)
    except ImportError as exc:
        raise HTTPException(503, "Install qrcode[pil] to generate QR codes") from exc
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.get("/experiment.phyphox")
def experiment(target: str):
    """Build a phyphox experiment that sends fresh 2-second sensor buffers."""
    if not re.fullmatch(r"https?://[A-Za-z0-9.\-\[\]:]+(?::[0-9]{1,5})?", target):
        raise HTTPException(422, "target must be an http(s) origin, e.g. http://192.168.1.20:8000")
    root = ET.Element("phyphox", {"version": "1.11", "locale": "en"})
    ET.SubElement(root, "title").text = "Live Activity Recognition"
    ET.SubElement(root, "category").text = "Activity recognition"
    ET.SubElement(root, "description").text = (
        "Streams accelerometer (with g) and gyroscope data to the activity classifier every 2 seconds."
    )
    containers = ET.SubElement(root, "data-containers")
    buffer_names = ["acc_x", "acc_y", "acc_z", "acc_t", "gyro_x", "gyro_y", "gyro_z", "gyro_t"]
    for name in buffer_names:
        ET.SubElement(containers, "container", {"size": "1200"}).text = name

    network = ET.SubElement(root, "network")
    connection = ET.SubElement(network, "connection", {
        "address": f"{target}/api/phyphox",
        "service": "http/post",
        "interval": "2",
        "conversion": "none",
        "autoConnect": "true",
    })
    for identifier, buffer_name in zip(
        buffer_names, buffer_names
    ):
        send = ET.SubElement(connection, "send", {
            "id": identifier, "type": "buffer", "datatype": "array", "keep": "false"
        })
        send.text = buffer_name

    inputs = ET.SubElement(root, "input")
    for sensor, prefix in (("accelerometer", "acc"), ("gyroscope", "gyro")):
        sensor_input = ET.SubElement(inputs, "sensor", {"type": sensor, "rate": "100"})
        for component in ("x", "y", "z", "t"):
            output = ET.SubElement(sensor_input, "output", {"component": component})
            output.text = f"{prefix}_{component}"

    views = ET.SubElement(root, "views")
    view = ET.SubElement(views, "view", {"label": "Live sensors"})
    for name, label, unit in [
        ("acc_x", "Accelerometer X", "m/s²"), ("acc_y", "Accelerometer Y", "m/s²"),
        ("acc_z", "Accelerometer Z", "m/s²"), ("gyro_x", "Gyroscope X", "rad/s"),
        ("gyro_y", "Gyroscope Y", "rad/s"), ("gyro_z", "Gyroscope Z", "rad/s"),
    ]:
        value = ET.SubElement(view, "value", {"label": label, "size": "2", "precision": "3", "unit": unit})
        ET.SubElement(value, "input").text = name

    xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return Response(
        content=xml,
        media_type="application/vnd.phyphox",
        headers={"Content-Disposition": 'attachment; filename="activity-recognition.phyphox"'},
    )
