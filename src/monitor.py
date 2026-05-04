import pandas as pd
import json

train = pd.read_csv("data/training_data.csv")
logs = [json.loads(line) for line in open("logs/predictions.jsonl")]

live_df = pd.DataFrame([x["input"] for x in logs])

alerts = []

def check(feature, threshold):
    train_mean = train[feature].mean()
    live_mean = live_df[feature].mean()
    shift = abs(live_mean - train_mean)

    status = "ALERT" if shift > threshold else "OK"

    alerts.append({
        "feature": feature,
        "train_mean": train_mean,
        "live_mean": live_mean,
        "shift": shift,
        "threshold": threshold,
        "status": status
    })

check("test_count", 264.87)
check("artifact_size_mb", 140.99)

output = {
    "total_predictions": len(logs),
    "mean_prediction": live_df.mean().mean(),
    "drift_detected": any(a["status"] == "ALERT" for a in alerts),
    "alerts": alerts
}

with open("results/step3_s5.json", "w") as f:
    json.dump(output, f, indent=4)