import time
from datetime import datetime, timezone

START_TIME = time.monotonic()


def get_health():
    return {
        "status": "ok",
        "message": "API is running",
        "uptime": round(time.monotonic() - START_TIME, 3),
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
