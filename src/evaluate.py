"""Score every model on the frozen test calendar, one complete day at a time."""
import argparse
import io
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from src.dataset import CONTEXT, HORIZON, build, read_hourly
from src.metrics import scores
from src.train import LABELS, RESULTS, data_hash, device_for, make_model


def size_mb(model):
    if model is None:
        return 0.
    with io.BytesIO() as buf:
        torch.save(model.state_dict(), buf)
        return buf.tell() / 1_000_000


def forecast(model, x, history):
    if model is None:
        return history[:, -168:-168 + HORIZON]
    return model(x, history).clamp_min(0)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def timed_predictions(model, windows, device):
    predictions, elapsed = [], []
    first_x, first_history, _, _ = windows[0]
    x, h = first_x[None].to(device), first_history[None].to(device)
    for _ in range(5):
        forecast(model, x, h)
    for x, h, _, _ in windows.loader(1):
        x, h = x.to(device), h.to(device)
        sync(device)
        start = time.perf_counter_ns()
        pred = forecast(model, x, h)
        sync(device)
        elapsed.append((time.perf_counter_ns() - start) / 1_000_000)
        predictions.append(pred.cpu().clone())
    return torch.cat(predictions), float(np.median(elapsed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    run = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    if data_hash() != run["data_sha256"]:
        raise ValueError("Hourly data changed since training. Train again before evaluation.")
    frame = read_hourly()
    splits = build(frame)
    test = splits.test
    if run["stats"] != splits.stats:
        raise ValueError("Preprocessing changed since training")
    actual = torch.stack([test[i][2] for i in range(len(test))])
    origin = test.index[test.origins]
    hourly = pd.DataFrame({"origin_utc": origin.repeat(HORIZON),
                           "lead_hour": np.tile(np.arange(1, HORIZON + 1), len(test)),
                           "actual_kw": actual.flatten().numpy()})
    hourly["time_utc"] = hourly.origin_utc + pd.to_timedelta(hourly.lead_hour - 1, unit="h")
    rows = []
    for name, label in LABELS.items():
        model = None
        if name != "weekly":
            model = make_model(name, test.x.shape[1])
            if name in run["fits"]:
                weights = torch.load(RESULTS / "checkpoints" / f"{name}.pt",
                                     map_location="cpu", weights_only=True)
                model.load_state_dict(weights)
            model.to(device).eval()
        pred, latency = timed_predictions(model, test, device)
        if pred.shape != actual.shape or not torch.isfinite(pred).all():
            raise ValueError(f"Invalid forecasts from {label}")
        hourly[name] = pred.flatten().numpy()
        rows.append({"Model": label, **scores(pred.double(), actual.double(), run["stats"]["peak_kw"]),
                     "Training time (s)": run["fits"].get(name, {}).get("seconds", 0.),
                     "Inference latency (ms)": latency, "Model size (MB)": size_mb(model)})
    comparison = pd.DataFrame(rows)
    with TemporaryDirectory(dir=RESULTS) as tmp:
        staging = Path(tmp)
        first = test.origins[0]
        frame.iloc[first-CONTEXT-168-6:first].to_csv(staging / "example_history.csv", index_label="time_utc")
        comparison.to_csv(staging / "benchmark.csv", index=False)
        hourly.to_csv(staging / "forecasts.csv.gz", index=False, compression="gzip")
        meta = {"device": str(device), "threads": args.threads, "test_days": len(test),
                "test_hours": actual.numel(), "data_sha256": run["data_sha256"]}
        (staging / "evaluation.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        for file in staging.iterdir():
            file.replace(RESULTS / file.name)
    print(comparison.to_string(index=False, float_format=lambda n: f"{n:.4f}"))


if __name__ == "__main__":
    main()
