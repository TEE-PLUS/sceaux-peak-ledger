"""Transfer IBM's channel-independent ETTh1 checkpoint to household load."""
from torch import nn
from transformers import PatchTSTForPrediction

from src.dataset import CONTEXT, HORIZON


REPO = "ibm-granite/granite-timeseries-patchtst"
REVISION = "7fe295d8bc8fbac8041b60ab351882634165517f"


class PatchForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.net, report = PatchTSTForPrediction.from_pretrained(
            REPO, revision=REVISION, use_safetensors=True, num_input_channels=1,
            output_loading_info=True)
        if any(report[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError(f"Incomplete PatchTST weight transfer: {report}")
        if self.net.config.context_length != CONTEXT:
            raise ValueError("Window length differs from the pretrained patch geometry")

    def forward(self, x, history):
        output = self.net(past_values=history.unsqueeze(-1))
        return output.prediction_outputs[:, :HORIZON, 0]
