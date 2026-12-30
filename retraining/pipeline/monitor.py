"""Check both the stable control and the selected incoming batch."""

from .config import PSI_THRESHOLD, STATE, read_json, write_json
from .data import windows
from .drift import measure


def monitor(scenario="current"):
    if scenario not in ("current", "stable"):
        raise ValueError("Invalid scenario")
    w, data = windows()
    ref = w["reference"]
    features = {key: {"n": len(frame)} for key, frame in w.items()}
    for key in ("current", "stable"):
        features[key].update(measure(ref, w[key], PSI_THRESHOLD))
    # Не используем повторно метки фиксированного A/B-окна в ежедневных запусках.
    last = STATE / "decision.json"
    if last.exists() and read_json(last)["data"]["sha256"] != data["sha256"]:
        raise RuntimeError("New input batch requires a separate STATE_DIR")
    consumed = last.exists()
    signal = features[scenario]["drift"] and not consumed
    result = {
        "data": data,
        "windows": features,
        "scenario": scenario,
        "consumed": consumed,
        "retrain": signal,
    }
    if consumed and (STATE / "monitor.json").exists():
        # Сохраняем исходную причину запуска рядом с результатами первого эксперимента.
        write_json(STATE / "last_check.json", result)
    else:
        write_json(STATE / "monitor.json", result)
    print(
        f"{scenario}: PSI={features[scenario]['max_psi']:.6f}, "
        f"threshold={PSI_THRESHOLD}, consumed={consumed}, retrain={signal}"
    )
    return signal
