import streamlit as st
import json
import time
from datetime import datetime
from pathlib import Path

LOG_FILE = Path("predictions.log")

st.set_page_config(page_title="IDS Live Prediction", layout="centered")
st.markdown("<h1 style='text-align:center;'>IDS—Live Prediction Dashboard</h1>", unsafe_allow_html=True)

def read_last_prediction():
    if not LOG_FILE.exists():
        return None
    try:
        with open(LOG_FILE, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        if not lines:
            return None
        return json.loads(lines[-1])
    except:
        return None

placeholder = st.empty()

while True:
    record = read_last_prediction()
    if record is None:
        placeholder.info("Waiting for live predictions...")
        time.sleep(1)
        continue

    pred = record.get("pred", "unknown").lower()
    score = float(record.get("score", 0.0))
    flow = record.get("flow", {})

    src_ip = flow.get("src_ip", "N/A")
    dst_ip = flow.get("dst_ip", "N/A")
    dst_port = flow.get("dst_port", "N/A")
    protocol = flow.get("protocol", "N/A")
    total_bytes = flow.get("total_bytes", "N/A")

    try:
        time_str = datetime.fromtimestamp(float(record.get("time"))).strftime("%Y-%m-%d %H:%M:%S")
    except:
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Color + label setup
    if pred == "normal":
        color = "#16a34a"  # green
        label = "NORMAL"
    else:
        color = "#dc2626"  # red
        label = pred.upper()

    # Centered, fixed-size, clean design
    with placeholder.container():
        st.markdown(
            f"""
            <div style="
                display:flex;
                justify-content:center;
                align-items:center;
                height:88vh;
                width:100%;
            ">
                <div style="
                    background-color:{color};
                    color:white;
                    padding:50px;
                    border-radius:28px;
                    text-align:center;
                    font-size:22px;
                    font-weight:600;
                    line-height:1.6;
                    width:880px;
                    min-height:520px;
                    box-shadow:0 8px 40px rgba(0,0,0,0.35);
                    transition:none;
                ">
                    <div style="
                        font-size:56px;
                        font-weight:900;
                        margin-bottom:15px;
                        text-transform:uppercase;
                        text-align:center;
                    ">
                        {label}
                    </div>
                    <div style="font-size:20px;">Confidence: {score*100:.1f}%</div>
                    <div style="font-size:20px;">Time: {time_str}</div>
                    <hr style="border:1px solid rgba(255,255,255,0.7); margin:20px 0;">
                    <div style="font-size:20px;">Source → Destination: {src_ip} → {dst_ip}:{dst_port}</div>
                    <div style="font-size:20px; margin-top:6px;">Protocol: {protocol}</div>
                    <div style="font-size:20px; margin-top:6px;">Bytes: {total_bytes}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    time.sleep(1)
