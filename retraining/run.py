"""One command per Airflow task, or a full local run with 'python run.py demo'."""

import argparse
import sys

from pipeline.config import STATE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step",
        choices=[
            "prepare",
            "demo",
            "bootstrap",
            "monitor",
            "train",
            "stage",
            "replay",
            "decide",
            "export",
            "verify",
            "ui",
        ],
    )
    parser.add_argument("--scenario", choices=["current", "stable"], default="current")
    args = parser.parse_args()
    step = args.step
    if step == "prepare":
        from pipeline.data import prepare

        prepare()
        return 0
    if step == "ui":
        import subprocess

        return subprocess.call(
            [
                sys.executable,
                "-m",
                "mlflow",
                "ui",
                "--backend-store-uri",
                "sqlite:///" + (STATE / "mlflow.db").as_posix(),
                "--port",
                "5000",
            ]
        )
    if step in ("export", "verify"):
        from pipeline.report import export, verify

        export() if step == "export" else verify()
        return 0
    if step in ("bootstrap", "demo"):
        from pipeline.train import bootstrap

        bootstrap()
    if step in ("monitor", "demo"):
        from pipeline.monitor import monitor

        signal = monitor(args.scenario)
        if not signal:
            # Airflow sensor distinguishes a legitimate skip from an execution error.
            return 10 if step == "monitor" else 0
    if step in ("train", "demo"):
        from pipeline.train import train

        train()
    if step in ("stage", "demo"):
        from pipeline.train import stage

        stage()
    if step in ("replay", "demo"):
        from pipeline.replay import replay

        replay()
    if step in ("decide", "demo"):
        from pipeline.report import decide

        decide()
        print("Report:", STATE / "report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
