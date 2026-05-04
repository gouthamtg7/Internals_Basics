import pandas as pd
import joblib
import json
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# Load
train = pd.read_csv("data/training_data.csv")
new = pd.read_csv("data/new_data.csv")

combined = pd.concat([train, new])

X = combined[["test_count", "artifact_size_mb", "parallel_jobs", "is_full_rebuild"]]
y = combined["build_time_min"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load old model
old_model = joblib.load("models/best_model.pkl")
old_preds = old_model.predict(X_test)
old_mae = mean_absolute_error(y_test, old_preds)

# Retrain same type
new_model = type(old_model)()
new_model.fit(X_train, y_train)

new_preds = new_model.predict(X_test)
new_mae = mean_absolute_error(y_test, new_preds)

improvement = old_mae - new_mae

action = "promoted" if improvement >= 0.5 else "kept_champion"

if action == "promoted":
    joblib.dump(new_model, "models/best_model.pkl")

output = {
    "original_data_rows": len(train),
    "new_data_rows": len(new),
    "combined_data_rows": len(combined),
    "champion_mae": old_mae,
    "retrained_mae": new_mae,
    "improvement": improvement,
    "min_improvement_threshold": 0.5,
    "action": action,
    "comparison_metric": "mae"
}

with open("results/step4_s8.json", "w") as f:
    json.dump(output, f, indent=4)