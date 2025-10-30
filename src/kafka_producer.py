import pandas as pd, time, json, os
from kafka import KafkaProducer

KAFKA_BROKER = os.environ.get('KAFKA_BROKER','localhost:9092')
TOPIC = "network.flows"

def produce_from_csv(csv_path, delay=0.2):
    producer = KafkaProducer(bootstrap_servers=KAFKA_BROKER,
                             value_serializer=lambda v: json.dumps(v).encode('utf-8'))
    df = pd.read_csv(csv_path)
    for i, row in df.iterrows():
        payload = {"features": row.dropna().to_dict(), "timestamp": time.time()}
        producer.send(TOPIC, value=payload)
        print(f"Sent {i+1}/{len(df)} - label={row.get('label')}")
        time.sleep(delay)
    producer.flush()
    producer.close()

if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--csv', default='data/sample_cicids_small.csv')
    p.add_argument('--delay', type=float, default=0.2)
    args=p.parse_args()
    produce_from_csv(args.csv, args.delay)
