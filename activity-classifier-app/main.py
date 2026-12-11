from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import threading
import xml.etree.ElementTree as ET
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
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
last_sequence: dict[str, int] = {}
last_fingerprint: dict[str, str] = {}
state_lock = threading.Lock()


def load_models() -> None:
    for path in MODEL_ROOT.rglob("*.joblib"):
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


def _predict(domain: str, features: dict[str, float]) -> dict[str, Any]:
    result = {}
    for artifact in models.get(domain, []):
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
            result[artifact.get("model_name", artifact["filename"])] = prediction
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
    return {
        "models": {domain: [m.get("model_name", m["filename"]) for m in entries]
                   for domain, entries in models.items()},
        "model_errors": model_errors[-10:],
        "sample_length_seconds": SAMPLE_LENGTH,
        "latest": latest,
    }


@app.get("/api/latest")
def get_latest():
    return latest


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
    feature_map: dict[str, float] = {}
    feature_map.update(_extract_time_features(acc_mag, "Accelerometer"))
    feature_map.update(_extract_time_features(gyro_mag, "Gyroscope"))
    feature_map.update(_frequency_features(acc_mag, "Accelerometer", acc_t))
    feature_map.update(_frequency_features(gyro_mag, "Gyroscope", gyro_t))

    predictions = {domain: _predict(domain, feature_map)
                   for domain in ("time_domain", "frequency_domain", "neural_network")}
    result = {
        "accepted": True,
        "session_id": payload.session_id,
        "sequence": payload.sequence,
        "timestamp": payload.timestamp,
        "received_at": time.time(),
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
