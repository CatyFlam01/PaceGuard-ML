"""Публикация сводных метрик последнего завершённого опыта для Prometheus."""

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from prometheus_client import CollectorRegistry, Gauge, generate_latest

DEFAULT_SUMMARY = Path(__file__).resolve().parents[1] / "reports" / "summary.json"
SAMPLE_METRICS = {
    "f1": "F1 for runners with substantial second-half slowdown.",
    "precision": "Share of correct slowdown predictions among positive predictions.",
    "recall": "Share of actual slowdowns correctly predicted.",
    "positive_rate": "Share of actual slowdowns among all runners.",
    "dp_gap": "Absolute gap in positive prediction rates between sex groups.",
    "tpr_gap": "Absolute gap in true positive rates between sex groups.",
    "rows": "Number of runners in this evaluation sample.",
}


def generate_metrics(summary: dict) -> bytes:
    """Создать снимок без накопления старых рядов и персональных данных."""
    registry = CollectorRegistry()
    for name, description in SAMPLE_METRICS.items():
        gauge = Gauge(f"paceguard_{name}", description, ["sample"], registry=registry)
        for sample in ("reference", "current"):
            value = summary[sample][name]
            # Например, TPR одной из групп без положительных примеров не определён.
            if value is None and name in {"precision", "recall", "dp_gap", "tpr_gap"}:
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{sample}.{name} must be finite and non-negative")
            if name == "rows":
                if not isinstance(value, int) or not value:
                    raise ValueError(f"{sample}.rows must be a positive integer")
            elif value > 1:
                raise ValueError(f"{sample}.{name} must be a fraction")
            gauge.labels(sample).set(value)

    drift = Gauge(
        "paceguard_drift_detected",
        "Evidently drift flag.",
        ["column"],
        registry=registry,
    )
    score = Gauge(
        "paceguard_drift_score", "Evidently drift score.", ["column"], registry=registry
    )
    for column, result in summary["drift"].items():
        if not isinstance(result["detected"], bool) or not math.isfinite(
            result["score"]
        ):
            raise ValueError(f"Invalid drift result for {column}")
        drift.labels(column).set(int(result["detected"]))
        score.labels(column).set(result["score"])
    return generate_latest(registry)


def serve(
    summary: Path = DEFAULT_SUMMARY, host: str = "127.0.0.1", port: int = 8104
) -> None:
    """Читать файл при каждом запросе, чтобы видеть новые расчёты без перезапуска."""

    class MetricsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if urlsplit(self.path).path != "/metrics":
                self.send_error(404)
                return
            try:
                payload = generate_metrics(
                    json.loads(summary.read_text(encoding="utf-8"))
                )
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
                self.log_error("Cannot export metrics: %s", error)
                self.send_error(
                    503, "Run the PaceGuard experiment to create a valid summary"
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer((host, port), MetricsHandler) as server:
        print(f"Metrics: http://{host}:{port}/metrics", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8104)
    args = parser.parse_args()
    serve(args.summary, args.host, args.port)


if __name__ == "__main__":
    main()
