# src/kafka_consumer.py (writes predictions.log + alerts.log)
import os
import json
import time
import joblib
import numpy as np
from kafka import KafkaConsumer, KafkaProducer
from src.utils import preprocess_single

KAFKA_BROKER = os.environ.get('KAFKA_BROKER', 'localhost:9092')
INPUT_TOPIC = "network.flows"
ALERT_TOPIC = "network.alerts"
MODELS_DIR = "models"

# Check models
enc_path = os.path.join(MODELS_DIR, "enc.joblib")
scaler_path = os.path.join(MODELS_DIR, "scaler.joblib")
pca_path = os.path.join(MODELS_DIR, "pca.joblib")
gnb_path = os.path.join(MODELS_DIR, "gnb.joblib")

if not (os.path.exists(enc_path) and os.path.exists(scaler_path) and os.path.exists(pca_path) and os.path.exists(gnb_path)):
    raise SystemExit(f"One or more model files missing in {MODELS_DIR}. Expected: enc.joblib, scaler.joblib, pca.joblib, gnb.joblib")

enc = joblib.load(enc_path)
scaler = joblib.load(scaler_path)
pca = joblib.load(pca_path)
gnb = joblib.load(gnb_path)

# These must match training order
CAT_COLS = ['protocol', 'tcp_flags']
NUM_COLS = ['src_port', 'dst_port', 'duration', 'total_bytes', 'total_packets', 'avg_pkt_size']

consumer = KafkaConsumer(
    INPUT_TOPIC,
    bootstrap_servers=KAFKA_BROKER,
    value_deserializer=lambda x: json.loads(x.decode('utf-8')),
    auto_offset_reset='earliest'
)

producer = KafkaProducer(
    bootstrap_servers=KAFKA_BROKER,
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

PRED_LOG = "predictions.log"
ALERT_LOG = "alerts.log"
THRESH = float(os.environ.get("IDS_THRESHOLD", 0.6))

print("[Consumer] Listening for flows on topic:", INPUT_TOPIC)
for msg in consumer:
    try:
        data = msg.value
        flow = data.get('features', {}) if isinstance(data, dict) else {}
        # Preprocess
        X = preprocess_single(flow, enc, scaler, CAT_COLS, NUM_COLS)
        X_red = pca.transform([X])
        proba = gnb.predict_proba(X_red)[0]
        pred = str(gnb.classes_[int(np.argmax(proba))])
        score = float(np.max(proba))

        # Build record to log (human-friendly)
        record = {
            "time": time.time(),
            "pred": pred,
            "score": score,
            "flow": flow
        }

        # Append every prediction to predictions.log
        with open(PRED_LOG, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

        # If attack above threshold -> send alert and write alerts.log
        if pred != 'normal' and score >= THRESH:
            alert = record.copy()
            producer.send(ALERT_TOPIC, alert)
            with open(ALERT_LOG, "a") as f:
                f.write(json.dumps(alert, default=str) + "\n")
            print("ALERT ->", alert)
        else:
            print("Normal:", f"{score:.2f}", "pred:", pred)

    except Exception as e:
        print("Error processing message:", e)
        continue

consumer.close()
producer.flush()
producer.close()
