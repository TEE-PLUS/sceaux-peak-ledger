"""Train on daily origins and retain each model's lowest validation grid cost."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from src.dataset import DATA, ROOT, build, read_hourly
from src.metrics import peak_loss
from src.models.custom_nn import PeakNet
from src.models.pretrained_chronos import ChronosForecast
from src.models.pretrained_patchtst import PatchForecast


RESULTS = ROOT / "results"
PEAKNET_RATES = (.0003, .001, .003)
PRETRAINED_RATES = {"chronos_ft": .00003, "patchtst_ft": .0001}
LABELS = {"peaknet": "PeakNet", "chronos_zero": "Chronos-Bolt zero-shot",
          "chronos_ft": "Chronos-Bolt fine-tuned", "patchtst_ft": "PatchTST fine-tuned",
          "weekly": "Same hour last week"}


def make_model(name, feature_count):
    if name == "peaknet":
        return PeakNet(feature_count)
    if name.startswith("chronos"):
        return ChronosForecast()
    if name == "patchtst_ft":
        return PatchForecast()
    raise KeyError(name)


def device_for(requested):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)


def data_hash():
    return hashlib.sha256(DATA.read_bytes()).hexdigest()


def validation_cost(model, windows, device, batch, threshold):
    total = 0.
    model.eval()
    with torch.inference_mode():
        for x, history, actual, _ in windows.loader(batch):
            pred = model(x.to(device), history.to(device)).clamp_min(0)
            total += peak_loss(pred, actual.to(device), threshold).item() * actual.numel()
    return total / (len(windows) * actual.shape[1])


def fit(name, learning_rate, splits, args, device, staging):
    torch.manual_seed(args.seed)
    threshold = splits.stats["peak_kw"]
    model = make_model(name, splits.train.x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    loader = splits.train.loader(args.batch_size, shuffle=True, seed=args.seed)
    best = float("inf")
    rows = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, history, actual, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(x.to(device), history.to(device))
            loss = peak_loss(pred, actual.to(device), threshold)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss for {name}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        cost = validation_cost(model, splits.val, device, args.batch_size, threshold)
        rows.append({"model": name, "epoch": epoch, "validation_grid_cost": cost})
        print(f"{name} lr={learning_rate:g} epoch {epoch}/{args.epochs} validation cost {cost:.4f}", flush=True)
        if cost < best:
            best, best_epoch = cost, epoch
            torch.save(model.state_dict(), staging / f"{name}.pt")
    if not (staging / f"{name}.pt").is_file():
        raise RuntimeError(f"No finite validation checkpoint for {name}")
    return {"seconds": time.perf_counter() - started, "best_epoch": best_epoch,
            "validation_grid_cost": best, "learning_rate": learning_rate}, rows


def tune_peaknet(splits, args, device, staging):
    trials, curve = [], []
    for rate in PEAKNET_RATES:
        trial_dir = staging / f"peaknet-{rate}"
        trial_dir.mkdir()
        summary, history = fit("peaknet", rate, splits, args, device, trial_dir)
        trials.append(summary)
        curve.extend(dict(row, learning_rate=rate) for row in history)
    winner = min(trials, key=lambda trial: trial["validation_grid_cost"])
    chosen_rate = winner["learning_rate"]
    (staging / f"peaknet-{chosen_rate}" / "peaknet.pt").replace(staging / "peaknet.pt")
    pd.DataFrame(curve).to_csv(staging / "peaknet_sweep.csv", index=False)
    selected = [{k: row[k] for k in ("model", "epoch", "validation_grid_cost")}
                for row in curve if row["learning_rate"] == chosen_rate]
    return winner, selected, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    splits = build(read_hourly())
    RESULTS.mkdir(exist_ok=True)
    run = {"data_sha256": data_hash(), "stats": splits.stats, "settings": vars(args),
           "device": str(device), "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
           "python": platform.python_version(), "torch": str(torch.__version__),
           "days": {s: len(getattr(splits, s)) for s in ("train", "val", "test")}, "fits": {}}
    with TemporaryDirectory(dir=RESULTS) as tmp:
        staging = Path(tmp)
        run["fits"]["peaknet"], rows, run["peaknet_trials"] = tune_peaknet(splits, args, device, staging)
        for name, rate in PRETRAINED_RATES.items():
            run["fits"][name], history = fit(name, rate, splits, args, device, staging)
            rows.extend(history)
        # One self-contained serving bundle for the custom model.
        torch.save({"weights": torch.load(staging / "peaknet.pt", weights_only=True, map_location="cpu"),
                    "stats": splits.stats, "feature_count": splits.train.x.shape[1]},
                   staging / "peaknet_bundle.pt")
        pd.DataFrame(rows).to_csv(staging / "validation.csv", index=False)
        checkpoints = RESULTS / "checkpoints"
        checkpoints.mkdir(exist_ok=True)
        for name in run["fits"]:
            (staging / f"{name}.pt").replace(checkpoints / f"{name}.pt")
        for filename in ["peaknet_bundle.pt", "validation.csv", "peaknet_sweep.csv"]:
            (staging / filename).replace(RESULTS / filename)
        (staging / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        (staging / "run.json").replace(RESULTS / "run.json")


if __name__ == "__main__":
    main()
