import json
import time
from collections import defaultdict
from threading import Lock
from typing import Any

from backend.utils.logger import get_logger

logger = get_logger("backend.monitoring")

_lock = Lock()
_counters: dict[str, int] = defaultdict(int)
_latencies: dict[str, list[float]] = defaultdict(list)
_MAX_LATENCY_SAMPLES = 500


def now_ms() -> float:
    return time.perf_counter() * 1000


def duration_ms(start_ms: float) -> float:
    return round(now_ms() - start_ms, 2)


def log_event(event: str, level: str = "info", **fields: Any) -> None:
    payload = {"event": event, **fields}
    message = json.dumps(payload, ensure_ascii=False, default=str)
    log_fn = getattr(logger, level, logger.info)
    log_fn(message)


def increment(metric: str, value: int = 1, **labels: Any) -> None:
    key = _metric_key(metric, labels)
    with _lock:
        _counters[key] += value


def observe_latency(metric: str, value_ms: float, **labels: Any) -> None:
    key = _metric_key(metric, labels)
    with _lock:
        samples = _latencies[key]
        samples.append(float(value_ms))
        if len(samples) > _MAX_LATENCY_SAMPLES:
            del samples[:len(samples) - _MAX_LATENCY_SAMPLES]


def snapshot_metrics() -> dict[str, Any]:
    with _lock:
        counters = dict(_counters)
        latencies = {
            key: _summarize(values)
            for key, values in _latencies.items()
        }
    return {
        "counters": counters,
        "latencies_ms": latencies,
    }


def reset_metrics() -> None:
    with _lock:
        _counters.clear()
        _latencies.clear()


def _metric_key(metric: str, labels: dict[str, Any]) -> str:
    if not labels:
        return metric
    label_text = ",".join(
        f"{key}={labels[key]}"
        for key in sorted(labels)
        if labels[key] is not None
    )
    return f"{metric}{{{label_text}}}" if label_text else metric


def _summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "avg": 0, "p95": 0, "max": 0}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(len(ordered) * 0.95))
    return {
        "count": len(ordered),
        "avg": round(sum(ordered) / len(ordered), 2),
        "p95": round(ordered[p95_index], 2),
        "max": round(max(ordered), 2),
    }
