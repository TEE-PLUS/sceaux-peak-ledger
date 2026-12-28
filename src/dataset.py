"""One origin per UTC day. Every model receives the same eligible target hours."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/hourly.csv"
CONTEXT, HORIZON = 512, 24
VAL_START = pd.Timestamp("2009-07-01", tz="UTC")
TEST_START = pd.Timestamp("2010-01-01", tz="UTC")


def read_hourly(source=DATA):
    frame = pd.read_csv(source)
    index = pd.DatetimeIndex(pd.to_datetime(frame.pop("time_utc"), utc=True))
    required = {"load_kw", "temperature_c", "humidity_pct"}
    if not required.issubset(frame.columns):
        raise ValueError(f"CSV must include {sorted(required)}")
    if (index.empty or index.hasnans or not index.equals(index.floor("h")) or
            not index.equals(pd.date_range(index[0], periods=len(index), freq="h"))):
        raise ValueError("Expected consecutive, increasing UTC hours")
    frame.index = index
    values = frame[sorted(required)].apply(pd.to_numeric, errors="raise")
    if np.isinf(values).any().any() or (values.load_kw < 0).any():
        raise ValueError("Infinite inputs or negative demand")
    return values


def features(frame):
    load = frame.load_kw
    local = frame.index.tz_convert("Europe/Paris")
    feat = pd.DataFrame(index=frame.index)
    feat["load_kw"] = load
    feat["temperature_c"] = frame.temperature_c
    feat["humidity_pct"] = frame.humidity_pct
    feat["lag_24h"] = load.shift(24)
    feat["lag_168h"] = load.shift(168)
    feat["mean_24h"] = load.rolling(24, min_periods=18).mean()
    feat["volatility_24h"] = load.rolling(24, min_periods=18).std()
    feat["load_missing"] = load.isna().astype(float)
    for name, phase in [("hour", local.hour / 24), ("weekday", local.dayofweek / 7)]:
        feat[name + "_sin"] = np.sin(2 * np.pi * phase)
        feat[name + "_cos"] = np.cos(2 * np.pi * phase)
    return feat


def fit_stats(feat):
    train = feat.loc[feat.index < VAL_START]
    median, mean = train.median(), train.mean()
    scale = train.std().fillna(1).where(lambda x: x > 1e-6, 1)
    if median.isna().any() or mean.isna().any():
        raise ValueError("Training period is missing a complete feature")
    return {"median": median.to_dict(), "mean": mean.to_dict(), "scale": scale.to_dict(),
            "peak_kw": float(train.load_kw.quantile(.90))}


def inputs(feat, stats):
    filled = feat.ffill(limit=6).fillna(pd.Series(stats["median"]))
    norm = (filled - pd.Series(stats["mean"])) / pd.Series(stats["scale"])
    return (torch.from_numpy(norm[feat.columns].to_numpy(dtype="float32").copy()),
            torch.from_numpy(filled.load_kw.to_numpy(dtype="float32").copy()))


class ForecastWindows(Dataset):
    def __init__(self, x, history, actual, index, origins):
        self.x, self.history, self.actual = x, history, actual
        self.index, self.origins = index, origins

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, item):
        t = int(self.origins[item])
        past = slice(t - CONTEXT, t)
        return self.x[past], self.history[past], self.actual[t:t + HORIZON], t

    def loader(self, batch_size=16, shuffle=False, seed=17):
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed))


@dataclass
class Splits:
    train: ForecastWindows
    val: ForecastWindows
    test: ForecastWindows
    stats: dict


def build(frame):
    feat = features(frame)
    stats = fit_stats(feat)
    x, history = inputs(feat, stats)
    actual = torch.from_numpy(frame.load_kw.to_numpy(dtype="float32").copy())
    observed = frame.load_kw.notna().to_numpy()
    index = frame.index
    bounds = [index[0], VAL_START, TEST_START, index[-1] + pd.Timedelta(hours=1)]
    datasets = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        origins = []
        for t in np.flatnonzero((index >= start) & (index < end) & (index.hour == 0)):
            stop = t + HORIZON
            if t < CONTEXT or stop > len(index) or index[stop - 1] >= end:
                continue
            if observed[t:stop].all() and observed[t-CONTEXT:t].mean() >= .90:
                origins.append(t)
        if not origins:
            raise ValueError(f"No eligible forecast days between {start} and {end}")
        datasets.append(ForecastWindows(x, history, actual, index, origins))
    return Splits(*datasets, stats)
