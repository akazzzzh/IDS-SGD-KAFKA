#!/usr/bin/env python3
"""
Kafka Live Consumer (FIXED & TUNED)
----------------------------------
Consumes live flow events from Kafka, filters noise,
runs ML inference, and publishes alerts.

Author: IDS Project
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from kafka import KafkaConsumer, KafkaProducer

# =====================
# CONFIGURATION
# =====================
KAFKA_BROKER = os.environ.get("KAFKA_BROKER", "localhost:9092")

INPUT_TOPIC = os.environ.get("INPUT_TOPIC", "network.flows")
ALERT_TOPIC = os.environ.get("ALERT_TOPIC", "network.alerts")

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))

# 🔥 stricter threshold to reduce false positives
ALERT_THRESHOLD = float(os.environ.get("IDS_THRESHOLD", 0.95))

# Noise control
MIN_PACKET_COUNT = 5
BENIGN_PORTS = {53, 80, 443}

PRED_LOG = Path(os.environ.get("PRED_LOG", "predictions.log"))
ALERT_LOG = Path(os.environ.get("ALERT_LOG", "alerts.log"))

# =====================
# LOAD MODELS
# =====================
print("[Consumer] Loading models...")

scaler = joblib.load(MODELS_DIR / "scaler.joblib")
pca = joblib.load(MODELS_DIR / "pca.joblib")
model = joblib.load(MODELS_DIR / "sgd_model.joblib")

# Expected feature order (VERY IMPORTANT)
if hasattr(scaler, "feature_names_in_"):
    FEATURE_ORDER = list(scaler.feature_names_in_)
    print(f"[Consumer] Expecting {len(FEATURE_ORDER)} features")
else:
    raise RuntimeError("Scaler has no feature_names_in_. Cannot safely run live IDS.")

# =====================
# KAFKA SETUP
# =====================
consumer = KafkaConsumer(
    INPUT_TOPIC,
    bootstrap_servers=KAFKA_BROKER,
    value_deserializer=lambda x: json.loads(x.decode("utf-8")),
    auto_offset_reset="latest",
    enable_auto_commit=True
)

producer = KafkaProducer(
    bootstrap_servers=KAFKA_BROKER,
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)

print(f"[Consumer] Listening on topic: {INPUT_TOPIC}")

# =====================
# PREPROCESSING
# =====================
def preprocess_flow(features: dict) -> pd.DataFrame:
    """
    Convert incoming features into a DataFrame aligned
    with training feature names (fixes scaler warning).
    """
    row = {}
    for f in FEATURE_ORDER:
        v = features.get(f, 0)
        try:
            row[f] = float(v)
        except Exception:
            row[f] = 0.0
    return pd.DataFrame([row])

# =====================
# MAIN LOOP
# =====================
try:
    for msg in consumer:
        data = msg.value

        features = data.get("features", {})
        flow_id = data.get("flow_id", {})
        timestamp = data.get("timestamp", time.time())

        if not features:
            continue

        # =====================
        # NOISE FILTERING (CRITICAL)
        # =====================
        pkt_count = int(features.get("packet_count", 0))
        if pkt_count < MIN_PACKET_COUNT:
            print("⏭ Skipping small flow:", pkt_count)
            continue

        src_port = int(features.get("src_port", 0))
        dst_port = int(features.get("dst_port", 0))

        if src_port in BENIGN_PORTS or dst_port in BENIGN_PORTS:
            print("⏭ Benign service traffic:", src_port, dst_port)
            continue

        # =====================
        # PREPROCESS
        # =====================
        x_df = preprocess_flow(features)

        # =====================
        # SCALE + PCA
        # =====================
        x_scaled = scaler.transform(x_df)
        x_red = pca.transform(x_scaled)

        # =====================
        # PREDICT
        # =====================
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(x_red)[0]
            idx = int(np.argmax(probs))
            pred = str(model.classes_[idx])
            score = float(probs[idx])
        else:
            pred = str(model.predict(x_red)[0])
            score = 1.0

        pred_norm = pred.strip().lower()
        is_attack = pred_norm not in ("normal", "benign")

        # =====================
        # LOG ALL PREDICTIONS
        # =====================
        record = {
            "time": timestamp,
            "prediction": pred,
            "confidence": score,
            "flow": flow_id
        }

        with open(PRED_LOG, "a") as f:
            f.write(json.dumps(record) + "\n")

        # =====================
        # ALERT DECISION
        # =====================
        if is_attack and score >= ALERT_THRESHOLD:
            alert = {
                "time": timestamp,
                "prediction": pred,
                "confidence": score,
                "severity": "high",
                "flow": flow_id
            }

            producer.send(ALERT_TOPIC, alert)

            with open(ALERT_LOG, "a") as f:
                f.write(json.dumps(alert) + "\n")

            print("🚨 ALERT:", pred, f"{score:.2f}", flow_id)

        else:
            print("✅ Normal:", f"{score:.2f}", flow_id)

except KeyboardInterrupt:
    print("\n[Consumer] Stopping...")

finally:
    consumer.close()
    producer.flush()
    producer.close()
    print("[Consumer] Shutdown complete.")
