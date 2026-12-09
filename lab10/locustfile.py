import json
import random
from pathlib import Path

from locust import HttpUser, task, between

BASE_DIR = Path(__file__).resolve().parent

PAYLOADS = json.loads(
    (BASE_DIR / "results/load_testing/payloads.json").read_text(
        encoding="utf-8"
    )
)


class FashionMNISTUser(HttpUser):
    wait_time = between(0.1, 0.2)

    @task
    def predict(self):
        with self.client.post(
            "/predict",
            json=random.choice(PAYLOADS),
            catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure("Prediction request failed")
            else:
                result = response.json()

                if len(result.get("probabilities", [])) != 10:
                    response.failure("Invalid prediction output")
                else:
                    response.success()
