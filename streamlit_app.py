import json
import time
import threading
from collections import deque

import streamlit as st
import pandas as pd
from kafka import KafkaConsumer

# =========================
# CONFIG
# =========================
KAFKA_BROKER = "localhost:9092"
PRED_TOPIC = "network.predictions"   # 🔑 ALL traffic
ALERT_TOPIC = "network.alerts"        # 🔴 attacks only

MAX_EVENTS = 300

# =========================
# PAGE SETUP
# =========================
st.set_page_config(
    page_title="IDS – Live Prediction Dashboard",
    layout="wide"
)

st.title("🛡️ IDS – Live Network Monitoring")
st.caption("Wireshark → Kafka → ML → Streamlit")

# =========================
# SESSION STATE
# =========================
if "events" not in st.session_state:
    st.session_state.events = deque(maxlen=MAX_EVENTS)

if "running" not in st.session_state:
    st.session_state.running = False

# =========================
# KAFKA LISTENER
# =========================
def kafka_listener():
    consumer = KafkaConsumer(
        PRED_TOPIC,
        bootstrap_servers=KAFKA_BROKER,
        auto_offset_reset="latest",
        value_deserializer=lambda x: json.loads(x.decode("utf-8")),
        enable_auto_commit=True
    )

    for msg in consumer:
        if not st.session_state.running:
            break

        event = msg.value
        st.session_state.events.appendleft(event)

    consumer.close()

# =========================
# CONTROLS
# =========================
c1, c2, c3 = st.columns(3)

with c1:
    if st.button("▶ Start Monitoring"):
        if not st.session_state.running:
            st.session_state.running = True
            threading.Thread(target=kafka_listener, daemon=True).start()
            st.success("Monitoring started")

with c2:
    if st.button("⏹ Stop Monitoring"):
        st.session_state.running = False
        st.warning("Monitoring stopped")

with c3:
    if st.button("🧹 Clear"):
        st.session_state.events.clear()
        st.info("Cleared")

st.divider()

# =========================
# NETWORK STATUS
# =========================
st.subheader("📡 Network Status")

if not st.session_state.events:
    st.success("🟢 NORMAL — Live traffic observed, no intrusions detected")
else:
    last = st.session_state.events[0]
    pred = last["prediction"].lower()

    if pred in ("normal", "benign"):
        st.success("🟢 NORMAL — Benign traffic")
    else:
        st.error("🔴 ATTACK DETECTED")

# =========================
# LIVE EVENTS
# =========================
st.subheader("⚡ Live Traffic Classification")

rows = []

for e in list(st.session_state.events)[:30]:
    pred = e["prediction"].lower()
    rows.append({
        "Time": time.strftime("%H:%M:%S", time.localtime(e["time"])),
        "Label": e["prediction"],
        "Confidence": round(e["confidence"], 2),
        "Source IP": e["flow"].get("src_ip"),
        "Destination IP": e["flow"].get("dst_ip"),
        "Src Port": e["flow"].get("src_port"),
        "Dst Port": e["flow"].get("dst_port"),
        "Protocol": e["flow"].get("protocol"),
        "Status": "🟢 Normal" if pred in ("normal", "benign") else "🔴 Attack"
    })

if rows:
    df = pd.DataFrame(rows)

    # Color-coding rows
    def highlight(row):
        if "Attack" in row["Status"]:
            return ["background-color: #ffcccc"] * len(row)
        else:
            return ["background-color: #ccffcc"] * len(row)

    st.dataframe(
        df.style.apply(highlight, axis=1),
        use_container_width=True,
        height=500
    )
else:
    st.info("Waiting for live traffic...")

# =========================
# STATS
# =========================
st.subheader("📊 Traffic Summary")

if rows:
    df = pd.DataFrame(rows)
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Events", len(df))
    col2.metric("Normal", sum(df["Status"] == "🟢 Normal"))
    col3.metric("Attacks", sum(df["Status"] == "🔴 Attack"))

    st.bar_chart(df["Label"].value_counts())

# =========================
# FOOTER
# =========================
st.caption("© IDS Project | Live ML-based Intrusion Detection")
