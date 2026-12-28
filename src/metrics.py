"""All errors use physical kW and give each forecast hour equal weight."""
import torch


def peak_loss(pred, actual, peak_kw):
    error = actual - pred
    costly = (actual >= peak_kw) & (error > 0)
    return (error.abs() * (1 + 2 * costly)).mean()


def scores(pred, actual, peak_kw):
    error = pred - actual
    return {"RMSE (kW)": error.square().mean().sqrt().item(),
            "MAE (kW)": error.abs().mean().item(),
            "Asymmetric grid cost (weighted kW)": peak_loss(pred, actual, peak_kw).item()}


def array_scores(pred, actual, peak_kw):
    return scores(torch.as_tensor(pred, dtype=torch.float64),
                  torch.as_tensor(actual, dtype=torch.float64), peak_kw)
