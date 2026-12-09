import os
import json
import hashlib
import threading
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

BASE_DIR = Path(__file__).resolve().parent

LOG_PATH = Path(os.environ.get(
    "LAB10_REQUEST_LOG",
    str(BASE_DIR / "logs" / "requests.jsonl")
))

LOG_LOCK = threading.Lock()


def image_metadata(tensor):
    array = tensor.detach().cpu().numpy().astype(
        "<f4", copy=False
    )

    return {
        "input_hash": hashlib.sha256(
            array.tobytes()
        ).hexdigest(),
        "input_mean": float(array.mean())
    }


async def log_requests(request, call_next):
    start = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        record = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "endpoint": request.url.path,
            "method": request.method,
            "status_code": status_code,
            "input_hash": getattr(
                request.state, "input_hash", None
            ),
            "input_mean": getattr(
                request.state, "input_mean", None
            ),
            "prediction": getattr(
                request.state, "prediction", None
            ),
            "confidence": getattr(
                request.state, "confidence", None
            ),
            "latency_ms": (
                perf_counter() - start
            ) * 1000
        }

        LOG_PATH.parent.mkdir(
            parents=True, exist_ok=True
        )

        with LOG_LOCK:
            with LOG_PATH.open(
                "a", encoding="utf-8"
            ) as file:
                file.write(json.dumps(record) + "\n")
