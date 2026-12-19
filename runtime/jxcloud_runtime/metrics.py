"""Inference metrics measured from real requests.

Nothing is pre-filled: a metric with no samples is reported as null so a
dashboard never displays a fabricated zero as if it were measured.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


@dataclass
class _Sample:
    ttft_seconds: float | None
    duration_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    failed: bool


@dataclass
class MetricsCollector:
    started_at: float = field(default_factory=time.time)
    _samples: list[_Sample] = field(default_factory=list)
    _active: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def request_started(self) -> None:
        with self._lock:
            self._active += 1

    def request_finished(
        self,
        *,
        duration_seconds: float,
        ttft_seconds: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        failed: bool = False,
    ) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
            self._samples.append(
                _Sample(
                    ttft_seconds=ttft_seconds,
                    duration_seconds=duration_seconds,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    failed=failed,
                )
            )

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            samples = list(self._samples)
            active = self._active
        finished = [sample for sample in samples if not sample.failed]
        failed = [sample for sample in samples if sample.failed]
        ttfts = [sample.ttft_seconds for sample in finished if sample.ttft_seconds is not None]
        durations = [sample.duration_seconds for sample in finished]
        token_rates = [
            sample.completion_tokens / sample.duration_seconds
            for sample in finished
            if sample.completion_tokens and sample.duration_seconds > 0
        ]
        generation_rates = [
            sample.completion_tokens / (sample.duration_seconds - sample.ttft_seconds)
            for sample in finished
            if sample.ttft_seconds is not None
            and sample.completion_tokens
            and sample.duration_seconds > sample.ttft_seconds
        ]
        prompt_tokens = sum(sample.prompt_tokens or 0 for sample in finished)
        completion_tokens = sum(sample.completion_tokens or 0 for sample in finished)
        return {
            "uptime_seconds": round(time.time() - self.started_at, 3),
            "requests_total": len(samples),
            "requests_failed": len(failed),
            "active_requests": active,
            "time_to_first_token_ms": {
                "mean": round(1000 * sum(ttfts) / len(ttfts), 1) if ttfts else None,
                "p50": _percentile(ttfts, 0.50),
                "p95": _percentile(ttfts, 0.95),
                "samples": len(ttfts),
            },
            "request_latency_ms": {
                "mean": round(1000 * sum(durations) / len(durations), 1) if durations else None,
                "p50": _percentile(durations, 0.50),
                "p95": _percentile(durations, 0.95),
                "samples": len(durations),
            },
            "tokens_per_second": {
                "end_to_end_mean": round(sum(token_rates) / len(token_rates), 2)
                if token_rates
                else None,
                "generation_mean": round(sum(generation_rates) / len(generation_rates), 2)
                if generation_rates
                else None,
                "samples": len(token_rates),
            },
            "usage_total": {
                "prompt_tokens": prompt_tokens if any(s.prompt_tokens is not None for s in finished) else None,
                "completion_tokens": completion_tokens
                if any(s.completion_tokens is not None for s in finished)
                else None,
            },
        }
