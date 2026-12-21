"""Download pinned public inputs, optionally including the Windows demo tools."""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
TOOLS = ROOT / ".local/tools"
DATA = {
    "boston.csv.gz": (
        "https://cmustatistics.github.io/data-repository/data/boston-marathon-2021-2024.csv.gz",
        "f87f8220480b93b99efc19dcce1c660672445f0f67f396001e5e7365823c025b",
    ),
    "nyc.csv": (
        "https://huggingface.co/datasets/donaldye8812/nyc-2025-marathon-splits/resolve/main/nyrr_marathon_2025_summary_56480_runners_WITH_SPLITS.csv",
        "6ba743c7147c6942ac0799fe93f7dd8a8c45ea720c3da5d8e25b9339f29a89e3",
    ),
}
WINDOWS = {
    "prometheus.zip": (
        "https://github.com/prometheus/prometheus/releases/download/v2.54.1/prometheus-2.54.1.windows-amd64.zip",
        "f94b88724a6deaab5a3c3b9f93baba655e93607f5319477bfede05bbf86d192c",
    ),
    "grafana.zip": (
        "https://dl.grafana.com/oss/release/grafana-11.6.1.windows-amd64.zip",
        "a83e231fa5ec1275f4ab47105197627b70fbfddad7e155611789d3024f96e2c9",
    ),
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch: {path.name}. Check the source and file version."
        )


def fetch(path: Path, url: str, expected: str) -> None:
    if path.exists():
        verify(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        download = Path(tmp) / path.name
        with (
            urllib.request.urlopen(url, timeout=180) as source,
            download.open("wb") as target,
        ):
            shutil.copyfileobj(source, target)
        verify(download, expected)
        download.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--windows", action="store_true", help="Also install local monitoring tools"
    )
    args = parser.parse_args()
    for name, metadata in DATA.items():
        fetch(RAW / name, *metadata)
        print(f"Verified {name}")
    if args.windows:
        for name, metadata in WINDOWS.items():
            fetch(TOOLS / name, *metadata)
            with ZipFile(TOOLS / name) as archive:
                # Windows limits ordinary paths to 260 characters, including the project path.
                destination = "\\\\?\\" + str(TOOLS) if os.name == "nt" else str(TOOLS)
                for member in archive.namelist():
                    if "/docs/" not in member:
                        archive.extract(member, destination)
            print(f"Installed {name}")


if __name__ == "__main__":
    main()
