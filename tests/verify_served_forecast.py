"""Exercise a running dashboard over HTTP. Requires Playwright with Firefox."""
import argparse
import csv
import gzip
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]


def verify(url):
    with gzip.open(ROOT / "results/forecasts.csv.gz", "rt", encoding="utf-8") as source:
        ledger = csv.DictReader(source)
        expected = [next(ledger) for _ in range(24)]
    day = expected[0]["origin_utc"][:10]

    with sync_playwright() as runtime, TemporaryDirectory() as tmp:
        browser = runtime.firefox.launch()
        page = browser.new_page(accept_downloads=True)
        page.set_default_timeout(90000)
        page.goto(url)
        page.get_by_role("heading", name="Full test period").wait_for()
        page.get_by_text("Forecast a new day", exact=True).click()
        page.get_by_role("button", name="Forecast next day").click()
        page.get_by_role("heading", name=f"Forecast for {day} UTC").wait_for()
        page.get_by_test_id("stDataFrame").hover()
        with page.expect_download() as event:
            page.get_by_role("button", name="Download as CSV").click()
        file = Path(tmp) / "forecast.csv"
        event.value.save_as(file)
        with file.open(encoding="utf-8-sig", newline="") as source:
            forecast = list(csv.DictReader(source))
        browser.close()

    if [int(row["lead_hour"]) for row in forecast] != list(range(1, 25)):
        raise AssertionError("The downloaded forecast must contain hours 1 through 24 in order.")
    for row, reference in zip(forecast, expected):
        value = float(row["peaknet"])
        if not math.isclose(value, float(reference["peaknet"]), rel_tol=1e-5, abs_tol=1e-5):
            raise AssertionError(f"Lead {row['lead_hour']}: expected {reference['peaknet']}, received {value}")
    print(f"Verified all 24 fresh forecasts for {day} UTC. "
          f"Lead 1: {float(forecast[0]['peaknet']):.5f} kW. Lead 24: {float(forecast[-1]['peaknet']):.5f} kW.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    verify(parser.parse_args().url)
