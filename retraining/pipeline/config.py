"""Runtime settings shared by the CLI and the model server."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
STATE = (ROOT / os.getenv("STATE_DIR", ".state")).resolve()
os.environ.setdefault("MPLCONFIGDIR", str(STATE / "mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")
LOGS = STATE / "logs"
MODELS = STATE / "models"
DATA = ROOT / "data" / "windows.csv.gz"
NAME = "paceguard-slowdown"
SEED = 42
SHARE_B = float(os.getenv("SHARE_B", "0.5"))
PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.2"))
MIN_AUC = float(os.getenv("MIN_AUC", "0.60"))
MIN_RECALL = float(os.getenv("MIN_RECALL", "0.45"))
if not all(0 <= v <= 1 for v in (SHARE_B, MIN_AUC, MIN_RECALL)):
    raise ValueError("Invalid probability or metric threshold")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
