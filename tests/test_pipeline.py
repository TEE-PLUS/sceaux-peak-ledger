import io
import unittest
import zipfile

import numpy as np
import pandas as pd
import torch

from data.download_and_merge import aggregate_meter, read_meter
from src.dataset import CONTEXT, HORIZON, VAL_START, TEST_START, build, features
from src.metrics import peak_loss
from src.models.custom_nn import PeakNet


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        index = pd.date_range("2009-05-01", "2010-01-10 23:00", freq="h", tz="UTC")
        cls.frame = pd.DataFrame({"load_kw": 2 + np.sin(np.arange(len(index)) / 10),
                                  "temperature_c": 12., "humidity_pct": 68.}, index=index)

    def test_unequal_cost_applies_only_to_underpredicted_peaks(self):
        actual = torch.tensor([3., 3., 1., 1.])
        pred = torch.tensor([2., 4., 0., 2.])
        self.assertEqual(peak_loss(pred, actual, 3.).item(), 1.5)

    def test_origin_isolation_and_shared_targets(self):
        before = build(self.frame)
        changed = self.frame.copy()
        changed.loc[TEST_START:, ["load_kw", "temperature_c"]] += 100
        after = build(changed)
        self.assertEqual(before.stats, after.stats)
        self.assertTrue(torch.equal(before.test[0][0], after.test[0][0]))
        self.assertTrue(torch.equal(before.test[0][1], after.test[0][1]))
        self.assertFalse(torch.equal(before.test[0][2], after.test[0][2]))
        self.assertLess(before.train.index[before.train.origins[-1]+HORIZON-1], VAL_START)
        self.assertLess(before.val.index[before.val.origins[-1]+HORIZON-1], TEST_START)

    def test_missing_target_excludes_entire_day(self):
        changed = self.frame.copy()
        changed.loc[TEST_START + pd.Timedelta(hours=14), "load_kw"] = np.nan
        test = build(changed).test
        self.assertGreater(test.index[test.origins[0]], TEST_START)
        self.assertTrue(all(torch.isfinite(test[i][2]).all() for i in range(len(test))))

    def test_dst_and_partial_meter_hours(self):
        minutes = pd.date_range("2009-10-25 01:00", periods=230, freq="min")
        raw = pd.DataFrame({"Date": minutes.strftime("%d/%m/%Y"), "Time": minutes.strftime("%H:%M:%S"),
                            "Global_active_power": 1.})
        meter, unresolved = aggregate_meter(raw)
        self.assertEqual(unresolved, 60)
        self.assertEqual(meter.load_kw.isna().sum(), 3)
        self.assertEqual(meter.meter_minutes.iloc[-1], 50)

        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("household_power_consumption.txt", raw.to_csv(sep=";", index=False))
        # Force chunk boundaries inside both usable and discarded hours.
        chunked, count = read_meter(archive, chunksize=41)
        self.assertEqual(count, unresolved)
        pd.testing.assert_frame_equal(chunked, meter)

    def test_custom_network_learns_through_attention(self):
        tensor = torch.randn(2, CONTEXT, len(features(self.frame).columns))
        model = PeakNet(tensor.shape[-1])
        pred = model(tensor, torch.ones(2, CONTEXT))
        self.assertEqual(tuple(pred.shape), (2, HORIZON))
        pred.sum().backward()
        self.assertGreater(model.attention[0].weight.grad.abs().sum().item(), 0.)


if __name__ == "__main__":
    unittest.main()
