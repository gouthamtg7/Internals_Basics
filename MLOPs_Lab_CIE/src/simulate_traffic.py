import requests
import random

URL = "http://127.0.0.1:8888/infer"

# 35 normal
for _ in range(35):
    data = {
        "test_count": random.randint(50, 1000),
        "artifact_size_mb": random.randint(10, 500),
        "parallel_jobs": random.randint(1, 8),
        "is_full_rebuild": random.randint(0, 1)
    }
    requests.post(URL, json=data)

# 15 drifted
for _ in range(15):
    data = {
        "test_count": random.randint(1000, 2000),
        "artifact_size_mb": random.randint(500, 1000),
        "parallel_jobs": random.randint(1, 8),
        "is_full_rebuild": random.randint(0, 1)
    }
    requests.post(URL, json=data)