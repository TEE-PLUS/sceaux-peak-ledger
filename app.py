"""Streamlit dashboard for the daily forecast ledger and custom-model serving."""
import json

import altair as alt
import pandas as pd
import streamlit as st
import torch

from src.dataset import CONTEXT, HORIZON, ROOT, features, inputs, read_hourly
from src.metrics import array_scores
from src.models.custom_nn import PeakNet


RESULTS = ROOT / "results"
DISPLAY = {"actual_kw": "Meter", "peaknet": "PeakNet", "chronos_zero": "Chronos zero-shot",
           "chronos_ft": "Chronos fine-tuned", "patchtst_ft": "PatchTST fine-tuned",
           "weekly": "Same hour last week"}
COLORS = ["#17263b", "#18796d", "#8959a5", "#d25b31", "#326da9", "#858178"]


@st.cache_data
def ledger():
    forecasts = pd.read_csv(RESULTS / "forecasts.csv.gz", parse_dates=["origin_utc", "time_utc"])
    benchmark = pd.read_csv(RESULTS / "benchmark.csv")
    run = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    return forecasts, benchmark, run


@st.cache_resource
def serving_model():
    bundle = torch.load(RESULTS / "peaknet_bundle.pt", map_location="cpu", weights_only=True)
    model = PeakNet(bundle["feature_count"])
    model.load_state_dict(bundle["weights"])
    return model.eval(), bundle["stats"]


def chart(day, columns, peak):
    lines = day.melt(id_vars="lead_hour", value_vars=columns, var_name="series", value_name="kW")
    lines["series"] = lines.series.map(DISPLAY)
    palette = dict(zip(DISPLAY, COLORS))
    base = alt.Chart(lines).encode(
        x=alt.X("lead_hour:Q", title="Forecast hour (1 = 00:00 UTC)", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("kW:Q", title="Average demand (kW)", scale=alt.Scale(zero=True)),
        color=alt.Color("series:N", title=None,
                        scale=alt.Scale(domain=[DISPLAY[k] for k in columns],
                                        range=[palette[k] for k in columns]),
                        legend=alt.Legend(orient="bottom")),
        tooltip=["series:N", "lead_hour:Q", alt.Tooltip("kW:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"threshold": [peak]})).mark_rule(
        color="#9c7356", strokeDash=[5, 4]).encode(y="threshold:Q")
    st.altair_chart((base.mark_line(point=True) + rule).properties(height=340), use_container_width=True)


def comparison():
    if not (RESULTS / "forecasts.csv.gz").exists():
        st.info("Run python -m src.train and python -m src.evaluate to build the ledger.")
        return
    forecasts, benchmark, run = ledger()
    threshold = run["stats"]["peak_kw"]
    dates = forecasts.origin_utc.dt.strftime("%Y-%m-%d")
    date = st.selectbox("Forecast date (UTC)", dates.unique().tolist())
    keys = st.multiselect("Model series", list(DISPLAY)[1:], default=list(DISPLAY)[1:5],
                          format_func=DISPLAY.get)
    day = forecasts.loc[dates == date]
    chart(day, ["actual_kw", *keys], threshold)
    st.caption(f"The dashed line marks the training peak threshold of {threshold:.3f} kW. "
               "Each point is the mean power for one hour.")
    st.subheader("Selected day")
    daily = [{"Model": DISPLAY[k], **array_scores(day[k].to_numpy(), day.actual_kw.to_numpy(), threshold)}
             for k in keys]
    if daily:
        st.dataframe(pd.DataFrame(daily).round(4), hide_index=True, use_container_width=True)
    st.subheader("Full test period")
    st.dataframe(benchmark.round(4), hide_index=True, use_container_width=True)
    st.download_button("Download selected day", day.to_csv(index=False),
                       file_name=f"sceaux-{date}.csv", mime="text/csv")


def serve():
    st.write("Issue a 24-hour forecast with the trained PeakNet. Supply at least 686 consecutive "
             "hourly rows ending at 23:00 UTC. The example covers the history before the first test forecast.")
    st.code("time_utc,load_kw,temperature_c,humidity_pct", language=None)
    source = st.file_uploader("Hourly history (CSV)", type="csv")
    if st.button("Forecast next day", type="primary"):
        try:
            frame = read_hourly(source if source is not None else RESULTS / "example_history.csv")
            if len(frame) < CONTEXT + 168 + 6 or frame.index[-1].hour != 23:
                raise ValueError("Supply at least 686 consecutive hourly rows ending at 23:00 UTC.")
            if frame.load_kw.tail(CONTEXT).notna().mean() < .9:
                raise ValueError("At least 90% of the last 512 load hours must have readings.")
            model, stats = serving_model()
            x, history = inputs(features(frame), stats)
            with torch.inference_mode():
                pred = model(x[None, -CONTEXT:], history[None, -CONTEXT:])[0].numpy()
            origin = frame.index[-1] + pd.Timedelta(hours=1)
            day = pd.DataFrame({"lead_hour": range(1, HORIZON + 1), "peaknet": pred,
                                "time_utc": pd.date_range(origin, periods=HORIZON, freq="h")})
            st.subheader(f"Forecast for {origin.date()} UTC")
            chart(day, ["peaknet"], stats["peak_kw"])
            st.dataframe(day, hide_index=True)
        except (ValueError, KeyError, FileNotFoundError, pd.errors.ParserError) as e:
            st.error(str(e))


st.set_page_config(page_title="Sceaux Peak Ledger", layout="wide")
st.title("Sceaux Peak Ledger")
st.write("Day-ahead electricity demand for one household near Paris.")
view = st.radio("View", ["Compare test forecasts", "Forecast a new day"], horizontal=True)
if view == "Compare test forecasts":
    comparison()
else:
    serve()
