"""Launcher regression checks without opening ports."""

import sys
from contextlib import nullcontext
from urllib.error import URLError

import pytest

import run_monitoring as launcher


@pytest.mark.parametrize(
    "reference,current,low",
    [(0.8, 0.72, False), (0.8, 0.719999, True), (0.5, 0.45, False), (0, 0, False)],
)
def test_alert_boundary(reference, current, low):
    assert (current < reference * launcher.F1_RATIO_LIMIT) is low


def test_keep_prometheus_alive_after_exporter_outage(monkeypatch):
    requests = []
    ticks = iter([1, 2])

    def fake_sleep(_):
        if next(ticks, None) is None:
            raise KeyboardInterrupt

    def fake_fetch(url):
        if url == launcher.METRICS_URL:
            raise URLError("exporter down")
        requests.append(url)

    monkeypatch.setattr(sys, "argv", ["run_monitoring.py"])
    monkeypatch.setattr(launcher, "running", lambda: nullcontext({}))
    monkeypatch.setattr(launcher.time, "sleep", fake_sleep)
    monkeypatch.setattr(launcher, "fetch", fake_fetch)
    launcher.main()
    assert (
        requests
        == [
            launcher.PROM_URL + "/-/ready",
            launcher.GRAFANA_URL + "/api/health",
        ]
        * 2
    )
