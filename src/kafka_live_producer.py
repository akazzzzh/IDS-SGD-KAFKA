#!/usr/bin/env python3
"""
Kafka Live Producer
-------------------
Captures live network packets using tshark, aggregates into flows,
extracts features, and streams them to Kafka as JSON messages.

Author: IDS Project
"""

import os
import time
import json
import subprocess
from collections import defaultdict
from kafka import KafkaProducer

# =====================
# CONFIGURATION
# =====================
KAFKA_BROKER = os.environ.get("KAFKA_BROKER", "localhost:9092")
TOPIC = os.environ.get("PRODUCER_TOPIC", "network.flows")

INTERFACE = os.environ.get("TSHARK_INTERFACE", "3")  # tshark -D
FLOW_TIMEOUT = float(os.environ.get("FLOW_TIMEOUT", 10))  # seconds
FLUSH_INTERVAL = float(os.environ.get("FLUSH_INTERVAL", 1.0))  # seconds

# =====================
# KAFKA PRODUCER
# =====================
producer = KafkaProducer(
    bootstrap_servers=KAFKA_BROKER,
    value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
    compression_type="gzip",
    acks="all"
)

# =====================
# FLOW TABLE
# =====================
flows = defaultdict(lambda: {
    "packet_count": 0,
    "total_bytes": 0,
    "start_time": None,
    "last_seen": None,
    "syn_count": 0,
    "fin_count": 0,
    "rst_count": 0,
    "ack_count": 0
})

# =====================
# TSHARK COMMAND
# =====================
tshark_cmd = [
    "tshark",
    "-i", INTERFACE,
    "-T", "fields",
    "-e", "frame.time_epoch",
    "-e", "ip.src",
    "-e", "ip.dst",
    "-e", "ip.proto",
    "-e", "tcp.srcport",
    "-e", "tcp.dstport",
    "-e", "frame.len",
    "-e", "tcp.flags",
    "-Y", "ip"
]

print(f"[Live Producer] Starting tshark on interface {INTERFACE}")
print(f"[Live Producer] Kafka broker: {KAFKA_BROKER}, topic: {TOPIC}")

proc = subprocess.Popen(
    tshark_cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL,
    text=True
)

last_flush = time.time()

# =====================
# HELPER FUNCTIONS
# =====================
def update_flow(fields):
    ts, src, dst, proto, sport, dport, length, flags = fields
    flow_key = (src, dst, sport, dport, proto)

    flow = flows[flow_key]

    now = float(ts)
    if flow["start_time"] is None:
        flow["start_time"] = now

    flow["last_seen"] = now
    flow["packet_count"] += 1
    flow["total_bytes"] += int(length)

    # TCP flag counters
    if flags:
        if "0x02" in flags:
            flow["syn_count"] += 1
        if "0x01" in flags:
            flow["fin_count"] += 1
        if "0x04" in flags:
            flow["rst_count"] += 1
        if "0x10" in flags:
            flow["ack_count"] += 1


def flush_expired_flows():
    now = time.time()
    expired = []

    for key, flow in flows.items():
        if flow["last_seen"] and (now - flow["last_seen"] >= FLOW_TIMEOUT):
            expired.append(key)

    for key in expired:
        emit_flow(key, flows[key])
        del flows[key]


def emit_flow(key, flow):
    src, dst, sport, dport, proto = key
    duration = max(flow["last_seen"] - flow["start_time"], 1e-6)

    features = {
        "src_port": int(sport),
        "dst_port": int(dport),
        "protocol": int(proto),
        "packet_count": flow["packet_count"],
        "total_bytes": flow["total_bytes"],
        "duration": duration,
        "bytes_per_packet": flow["total_bytes"] / flow["packet_count"],
        "packets_per_second": flow["packet_count"] / duration,
        "syn_count": flow["syn_count"],
        "fin_count": flow["fin_count"],
        "rst_count": flow["rst_count"],
        "ack_count": flow["ack_count"]
    }

    payload = {
        "features": features,
        "timestamp": time.time(),
        "flow_id": {
            "src_ip": src,
            "dst_ip": dst,
            "src_port": sport,
            "dst_port": dport,
            "protocol": proto
        }
    }

    producer.send(TOPIC, value=payload)
    print(f"[FLOW SENT] {src}:{sport} → {dst}:{dport} | pkts={flow['packet_count']}")


# =====================
# MAIN LOOP
# =====================
try:
    for line in proc.stdout:
        parts = line.strip().split("\t")
        if len(parts) < 8:
            continue

        update_flow(parts)

        # periodic flush
        if time.time() - last_flush >= FLUSH_INTERVAL:
            flush_expired_flows()
            last_flush = time.time()

except KeyboardInterrupt:
    print("\n[Live Producer] Stopping… flushing remaining flows")
    for key, flow in list(flows.items()):
        emit_flow(key, flow)
    flows.clear()

finally:
    producer.flush()
    producer.close()
    proc.terminate()
    print("[Live Producer] Shutdown complete.")
