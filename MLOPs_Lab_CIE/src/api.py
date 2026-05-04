from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import json
from datetime import datetime

app = FastAPI()

model = joblib.load("models/best_model.pkl")

class InputData(BaseModel):
    test_count: int = Field(..., ge=50, le=2000)
    artifact_size_mb: int = Field(..., ge=10, le=1000)
    parallel_jobs: int = Field(..., ge=1, le=8)
    is_full_rebuild: int = Field(..., ge=0, le=1)

@app.get("/status")
def status():
    return {"status": "healthy", "model_loaded": True}

@app.post("/infer")
def infer(data: InputData):
    input_dict = data.dict()
    pred = model.predict([[*input_dict.values()]])[0]

    # Logging
    log_entry = {
        "timestamp": str(datetime.now()),
        "input": input_dict,
        "prediction": float(pred)
    }

    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {"prediction": float(pred)}