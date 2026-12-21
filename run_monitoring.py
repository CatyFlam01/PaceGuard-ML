"""Локальный запуск экспортёра PaceGuard, Prometheus и Grafana под Windows."""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import webbrowser
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / ".local/tools"
REPORTS = ROOT / "reports"
LOGS = ROOT / ".local/logs"
PROM = TOOLS / "prometheus-2.54.1.windows-amd64/prometheus.exe"
GRAFANA = TOOLS / "grafana-v11.6.1"
GRAFANA_EXE = GRAFANA / "bin/grafana.exe"
PROM_URL = "http://127.0.0.1:9090"
GRAFANA_URL = "http://127.0.0.1:3000"
DASHBOARD_URL = GRAFANA_URL + "/d/paceguard/paceguard-ml?kiosk&refresh=5s"
METRICS_URL = "http://127.0.0.1:8104/metrics"
# Same relative tolerance as monitoring/alerts.yml at the strict 10% boundary.
F1_RATIO_LIMIT = 0.90 - 1e-12
LOCAL_HTTP = build_opener(ProxyHandler({}))


def grafana_environment() -> dict[str, str]:
    return {
        **os.environ,
        "GF_SERVER_HTTP_ADDR": "127.0.0.1",
        "GF_SERVER_HTTP_PORT": "3000",
        "GF_PATHS_PROVISIONING": str(ROOT / "monitoring/provisioning"),
        "PACEGUARD_DASHBOARD_DIR": str(ROOT / "monitoring/dashboards"),
        "PACEGUARD_PROMETHEUS_URL": PROM_URL,
        "GF_AUTH_ANONYMOUS_ENABLED": "true",
        "GF_AUTH_ANONYMOUS_ORG_ROLE": "Viewer",
        "GF_AUTH_DISABLE_LOGIN_FORM": "true",
        "GF_SECURITY_ADMIN_PASSWORD": secrets.token_hex(24),
        "GF_SECURITY_DISABLE_GRAVATAR": "true",
        "GF_ANALYTICS_REPORTING_ENABLED": "false",
        "GF_ANALYTICS_CHECK_FOR_UPDATES": "false",
        "GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES": "false",
        "GF_PLUGINS_PREINSTALL_DISABLED": "true",
        "GF_PLUGINS_PUBLIC_KEY_RETRIEVAL_DISABLED": "true",
        "GF_NEWS_NEWS_FEED_ENABLED": "false",
    }


def check_processes(processes: dict[str, subprocess.Popen]) -> None:
    for name, process in processes.items():
        if process.poll() is not None:
            raise RuntimeError(f"{name} завершился. Проверьте {LOGS / (name + '.log')}")


def fetch(url: str) -> bytes:
    with LOCAL_HTTP.open(url, timeout=3) as response:
        return response.read()


def f1_firing(result: dict) -> bool:
    return any(
        item["labels"]["alertname"] == "PaceGuardF1Low" and item["state"] == "firing"
        for item in result["data"]["alerts"]
    )


def wait_ready(processes: dict[str, subprocess.Popen]) -> dict:
    deadline = time.monotonic() + 120
    detail = "ожидание F1"
    while time.monotonic() < deadline:
        check_processes(processes)
        try:
            if b"paceguard_f1{" not in fetch(METRICS_URL):
                raise RuntimeError("В ответе экспортёра отсутствует paceguard_f1.")
            dashboard = json.loads(fetch(GRAFANA_URL + "/api/dashboards/uid/paceguard"))
            if dashboard["dashboard"]["uid"] != "paceguard":
                raise RuntimeError("Grafana открыла другую панель.")
            result = json.loads(fetch(PROM_URL + "/api/v1/query?query=paceguard_f1"))
            scores = {
                row["metric"]["sample"]: float(row["value"][1])
                for row in result["data"]["result"]
                if row["metric"].get("job") == "paceguard"
            }
            if "reference" in scores and "current" in scores:
                alerts = json.loads(fetch(PROM_URL + "/api/v1/alerts"))
                expected = scores["current"] < F1_RATIO_LIMIT * scores["reference"]
                if f1_firing(alerts) == expected:
                    return alerts
                detail = "ожидание смены состояния PaceGuardF1Low"
        except (URLError, TimeoutError, ConnectionError) as error:
            detail = str(error)
        time.sleep(1)
    raise RuntimeError(f"За 120 с сервисы не готовы ({detail}). Журналы в {LOGS}")


@contextmanager
def running():
    """Дождаться загрузки панели и оценки алерта, затем вернуть ответ Prometheus."""
    for required in (REPORTS / "summary.json", PROM, GRAFANA_EXE):
        if not required.is_file():
            raise FileNotFoundError(f"Отсутствует {required}. См. README.md.")
    for port in (8104, 9090, 3000):
        with socket.socket() as test:
            try:
                test.bind(("127.0.0.1", port))
            except OSError as error:
                raise RuntimeError(f"Порт {port} занят или недоступен.") from error

    LOGS.mkdir(parents=True, exist_ok=True)
    processes: dict[str, subprocess.Popen] = {}
    # Отдельная база на каждый запуск исключает алерты прошлых экспериментов.
    with TemporaryDirectory(dir=ROOT / ".local") as storage:
        commands = {
            "exporter": [sys.executable, "-m", "paceguard.exporter"],
            "prometheus": [
                str(PROM),
                "--config.file=monitoring/prometheus.yml",
                "--web.listen-address=127.0.0.1:9090",
                f"--storage.tsdb.path={storage}",
            ],
            "grafana": [str(GRAFANA_EXE), "server", "--homepath", str(GRAFANA)],
        }
        try:
            for name, command in commands.items():
                with (LOGS / f"{name}.log").open("wb") as log:
                    processes[name] = subprocess.Popen(
                        command,
                        cwd=GRAFANA if name == "grafana" else ROOT,
                        env=grafana_environment() if name == "grafana" else None,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
            print("Дожидаюсь метрик и загрузки панели Grafana...", flush=True)
            yield wait_ready(processes)
            check_processes(processes)
        finally:
            for process in reversed(processes.values()):
                if process.poll() is None:
                    # Windows запускает Python из venv через процесс-посредник.
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                            capture_output=True,
                            check=False,
                        )
                    if process.poll() is None:
                        process.terminate()
                process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--verify", action="store_true", help="Проверить и сохранить алерт"
    )
    modes.add_argument("--open", action="store_true", help="Открыть отчёт и Grafana")
    args = parser.parse_args()
    try:
        with running() as alerts:
            if args.verify:
                if not f1_firing(alerts):
                    raise RuntimeError(
                        "Для демонстрации нужен сценарий с падением F1 > 10%."
                    )
                path = REPORTS / "alerts.json"
                path.write_text(
                    json.dumps(alerts, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"PaceGuardF1Low firing: {path}")
                return
            print(
                f"{METRICS_URL}\n{PROM_URL}/alerts\n{DASHBOARD_URL}\nCtrl+C для остановки"
            )
            if args.open:
                webbrowser.open((REPORTS / "index.html").as_uri())
                webbrowser.open(DASHBOARD_URL)
            while True:
                time.sleep(3)
                # Prometheus must keep running to detect an exporter outage.
                fetch(PROM_URL + "/-/ready")
                fetch(GRAFANA_URL + "/api/health")
    except KeyboardInterrupt:
        print("Мониторинг остановлен.")
    except (RuntimeError, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
