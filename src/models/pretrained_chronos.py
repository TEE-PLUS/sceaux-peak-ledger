"""Adapt the median of Amazon's direct multi-quantile forecast."""
from chronos.chronos_bolt import ChronosBoltModelForForecasting
from torch import nn

from src.dataset import HORIZON


REPO = "amazon/chronos-bolt-tiny"
REVISION = "b2a474ce261ca45f27a2113e01fc731cf34f9095"


class ChronosForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = ChronosBoltModelForForecasting.from_pretrained(
            REPO, revision=REVISION, use_safetensors=True)
        self.median = self.net.chronos_config.quantiles.index(.5)

    def forward(self, x, history):
        return self.net(context=history).quantile_preds[:, self.median, :HORIZON]
