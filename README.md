# Sceaux Peak Ledger

At midnight UTC, how much power will a single household draw in each of the next 24 hours? A planner who misses a high-demand hour must cover the shortfall. Ordering too much capacity also costs money. This backtest assigns a larger cost to peak shortfalls and tests whether a small network that sees local weather can compete with two pretrained forecasters.

The unit of prediction is **hourly mean active power in kW**. The penalty is a planning proxy expressed in weighted kW. A tariff or an estimate of a French household's bill would require prices and contractual terms.

## Benchmark

The backtest contains **255 forecast days (6,120 observed hours)**. The training peak threshold was **2.444 kW**. Lower values are better in every error column.

| Model | RMSE (kW) | MAE (kW) | Grid cost (weighted kW) | Train (s) | Latency (ms/day) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|
| PeakNet | 0.6590 | 0.4550 | 0.5774 | 27.9347 | 9.6960 | 0.1160 |
| Chronos-Bolt zero-shot | 0.6106 | 0.4194 | 0.5741 | 0.0000 | 18.6913 | 34.6564 |
| Chronos-Bolt fine-tuned | 0.6499 | 0.4422 | 0.5527 | 105.4041 | 20.7039 | 34.6564 |
| PatchTST fine-tuned | 0.6455 | 0.4696 | 0.6024 | 20.7210 | 5.9869 | 2.4914 |
| Same hour last week | 0.8292 | 0.5742 | 0.7259 | 0.0000 | 0.0123 | 0.0000 |

Among the three fitted models, **Chronos-Bolt fine-tuned** had the lowest validation grid cost at epoch 4. On the held-out test days, **Chronos-Bolt fine-tuned** had the lowest grid cost, 23.9% below the weekly baseline. Training used 855 daily windows and validation used 178. Timings come from an Intel Core i7-8650U CPU using 4 PyTorch threads and Python 3.11.9.

Full precision results are in [benchmark.csv](results/benchmark.csv). The [hourly ledger](results/forecasts.csv.gz) contains every prediction and its observed target.

Across the 350 actual peak hours, mean unmet demand fell from 1.353 kW for zero-shot Chronos to 0.966 kW after fine-tuning. Surpluses count as zero in this shortfall diagnostic. The higher overall MAE after fine-tuning shows the trade-off a planner accepts when peak shortages carry extra weight.

![Meter readings and four model forecasts on the first eligible peak day](results/forecast-day.png)

On January 1, the meter peaked at 15:00 UTC. All four neural forecasts missed that spike and anticipated more demand in the evening than the meter recorded. The lower panel shows the two Chronos shortfalls for the observed peak hour.

## Cloud deployment

[Open Sceaux Peak Ledger on Streamlit Community Cloud](https://sceaux-peak-ledger.streamlit.app/).

Community Cloud runs [`app.py`](app.py) from the `main` branch of `TEE-PLUS/sceaux-peak-ledger` using Python 3.11 and [`requirements.txt`](requirements.txt). To test live inference, select **Forecast a new day** and click **Forecast next day** to run PeakNet on the included example history.

## Run the dashboard

### Local CPU setup

Clone this repository and open Bash at its root. These commands install [uv](https://docs.astral.sh/uv/getting-started/installation/), create an isolated Python 3.11 environment, and start Streamlit. They are intended for Linux and macOS.

```bash
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.11
source .venv/bin/activate
uv pip install --torch-backend cpu -r requirements.txt
streamlit run app.py
```

Open [the local dashboard](http://localhost:8501). The repository includes the test predictions, benchmark, custom network weights, and a short example history. These files let the dashboard start without downloading the source archives or Hugging Face weights.

Choose a test date and model series to inspect a 24-hour forecast. The selected-day metrics change with the date. **Forecast a new day** runs PeakNet on an uploaded hourly history or the included example. Supply the four columns shown in the app, use consecutive UTC hours, and end the file at 23:00 UTC. The 686-hour minimum allows for the 512-hour context, the week lag, and six hours of forward fill.

### Docker

From the repository root, build and run the CPU image.

```sh
docker build -t sceaux-peak-ledger .
docker run --rm -p 8501:8501 sceaux-peak-ledger
```

## Reproduce the experiment

```sh
python data/download_and_merge.py
python -m unittest discover -s tests -v
python -m src.train --epochs 4 --batch-size 16 --seed 17 --threads 4
python -m src.evaluate --threads 4
```

The first run needs internet access. The data script caches raw downloads in `data/raw/` and writes `data/processed/hourly.csv`. The training script downloads two revision-pinned public checkpoints. It writes the selected weights to `results/checkpoints/`, the validation curve to `results/validation.csv`, and a compact inference bundle to `results/peaknet_bundle.pt`. Evaluation verifies the hourly file's SHA-256 against the training run before scoring. The exact split sizes, preprocessing statistics, settings, and per-model times are in `results/run.json`.

On a CUDA-enabled installation or Colab, run the same commands from the repository root. Device selection is automatic. Pass `--device cpu` or `--device cuda` to both model commands to choose explicitly. Training and inference run in float32. A different device, library build, or thread count can change timings and fitted weights.

The short [development notebook](notebook.ipynb) contains training-only EDA, feature relationships, a validation weather permutation experiment, epoch selection, and the final comparison. After training, install `jupyterlab` and `matplotlib` to rerun it. The pipeline runs independently of Jupyter.

On validation days, reassigning temperature and humidity histories across days raised PeakNet's grid cost by 0.0176 weighted kW. This suggests it used the weather alignment. The single permutation also changes the association between weather and season, which limits causal interpretation.

| Task | Entry point |
|---|---|
| Download, clean, and join the two archives | [data/download_and_merge.py](data/download_and_merge.py) |
| Inspect features, split dates, and eligible forecast origins | [src/dataset.py](src/dataset.py) |
| Inspect the architectures and pinned weight revisions | [src/models/](src/models/) |
| Change the peak penalty | [src/metrics.py](src/metrics.py) |
| Fit, validate, and save models | [src/train.py](src/train.py) |
| Rebuild the common test ledger and benchmark | [src/evaluate.py](src/evaluate.py) |
| Compare forecasts or serve PeakNet | [app.py](app.py) |

## From minute readings to forecast windows

```mermaid
flowchart LR
    U[UCI minute meter] --> A[Aggregate valid minutes by UTC hour]
    W[Open-Meteo ERA5-Land] --> J[Join by UTC timestamp]
    A --> J
    J --> H[Past 512 hourly records]
    H --> C[PeakNet with weather and meter features]
    H --> B[Chronos-Bolt using load history]
    H --> P[PatchTST using load history]
    C --> E[Same 24 observed target hours]
    B --> E
    P --> E
    E --> L[Forecast ledger and interactive dashboard]
```

- **Meter.** UCI supplies minute readings from a house in Sceaux, France, from December 2006 through November 2010. Interpret the naive clock as Paris civil time. The archive gives no UTC offset or repeated-hour flag. Exclude ambiguous autumn and nonexistent spring minute stamps, retain the full hourly UTC grid, and accept an hourly mean with at least 54 valid minutes.
- **Weather.** Request ERA5-Land 2 m air temperature and relative humidity at 48.78° N, 2.29° E. The script requests the meter's UTC date range and joins by exact hour. Reanalysis estimates conditions in a grid cell. It cannot resolve indoor conditions or reproduce the data release delays of a historical forecast desk.
- **Origin.** Issue one forecast at 00:00 UTC. The first target is the hour beginning at the origin. History ends one hour earlier. Local hour and weekday features follow Paris time. No future observed weather enters the model.
- **Split.** Training targets end before July 1, 2009. Validation covers July through December 2009. The test period begins January 1, 2010. Context may reach into a prior split. All 24 labels must be observed and belong to one split. A history must contain at least 90% observed load hours.
- **Inputs.** PeakNet sees measured demand, temperature, humidity, 24- and 168-hour load lags, trailing 24-hour mean and standard deviation, a missing-load flag, and sine and cosine encodings of hour and weekday. Rolling statistics require 18 observed hours. Impute historical features by forward filling for up to six hours, then using the training median. Train-only means and standard deviations scale PeakNet inputs. All models receive the same filled kW history. Labels remain in physical units and are never imputed.

## Models and training

```mermaid
flowchart LR
    X[512 hours by 12 features] --> C[Residual dilated 1D convolutions]
    C --> D[Eight-hour average pooling]
    D --> G[Bidirectional GRU over history]
    G --> A[Attention-weighted state]
    G --> R[Last sequence state]
    A --> H[Dense forecast head]
    R --> H
    S[Yesterday and last week in kW] --> H
    H --> Y[24 positive hourly forecasts]
```

| Forecast | Information and adaptation |
|---|---|
| PeakNet | Custom PyTorch network trained from scratch. A bidirectional encoder may read the full observed context at issue time. |
| Chronos-Bolt zero-shot | Amazon's tiny checkpoint sees univariate demand. Use the first 24 horizons of its native 64-hour median forecast. |
| Chronos-Bolt fine-tuned | Start again from the same checkpoint. Optimize the median path end to end for the household penalty. The other quantiles are outside this evaluation. |
| PatchTST fine-tuned | IBM's ETTh1 checkpoint shares its embedding and forecast head across channels. Set the channel count to one, load all pretrained weights, keep the native 512-hour context, and train on the first 24 outputs of the 96-hour head. |
| Same hour last week | Copy the corresponding 24 historical hours from seven days earlier. |

Training uses AdamW, a maximum gradient norm of 1, and the same shuffled daily windows for every fitted model. Chronos uses a learning rate of 0.00003 and PatchTST uses 0.0001. Each model retains its lowest-cost validation epoch. Evaluation clamps negative forecasts to zero. The weather, calendar features, and architecture differ between PeakNet and the pretrained models. The notebook examines the weather contribution separately.

### PeakNet learning-rate selection

Each trial started from the same weights and used seed 17, 855 training windows, batch size 16, four epochs, and the same 178 validation days. The selection criterion was mean asymmetric grid cost in weighted kW. The training script compares every candidate epoch using validation labels and exports the lowest-cost checkpoint.

| Learning rate | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
|---:|---:|---:|---:|---:|
| 0.0003 | 0.73775 | 0.62067 | 0.60351 | 0.58788 |
| 0.001 | 0.61896 | 0.60432 | 0.58006 | **0.56968** |
| 0.003 | 0.58416 | 0.61892 | 0.58659 | 0.57135 |

The largest rate led after one epoch. By epoch four, **0.001** had the lowest cost, 0.00167 weighted kW below 0.003. This single-seed comparison selected the same rate and epoch as the original benchmark. The test ledger was evaluated after selection. The three trials took 82.2 seconds in total. The benchmark table reports the 27.9 seconds spent on the selected fit. [Full validation curve](results/peaknet_sweep.csv)

## Asymmetric Peak-Load Penalty Loss

Let `q` be the 90th percentile of observed training demand. For an actual reading `y`, prediction `p`, and absolute error `a = |y - p|`, charge `3a` when `y >= q` and `p < y`. Charge `a` in every other case. Average over all eligible forecast hours. A 0.5 kW shortfall during a peak contributes 1.5 weighted kW. A 0.5 kW surplus during that same peak contributes 0.5.

RMSE emphasizes large misses. MAE gives the average absolute error in kW. Grid cost additionally distinguishes the direction of each peak error. The benchmark reports the median wall-clock time for one 24-hour forward pass after five warm-ups, with batch size one and device synchronization on CUDA. Latency excludes file I/O, preprocessing, and host-to-device transfer. Training time includes all epochs, validation passes, and best-checkpoint writes. Zero-shot and persistence require zero local fitting time. Model size measures the serialized float32 state dictionary in decimal MB, excluding libraries and optimizer state. The persistence rule has no weights.

## Scope

This is a historical case study of one household. Its load patterns, heating equipment, and weather exposure limit transfer to other homes. The arbitrary penalty multiplier and 90th percentile can be changed before running a new experiment. Training loss and test exclusions also affect how the result should be interpreted. A day with an incomplete target is absent from every model's score. The chronologically held-out days protect the local training procedure. The upstream pretraining corpus of a foundation model is a separate source of uncertainty about prior exposure.

## Sources and attribution

Hebrail, G., & Berard, A. (2006). *Individual household electric power consumption* [Data set]. UCI Machine Learning Repository. [https://doi.org/10.24432/C58K54](https://doi.org/10.24432/C58K54)

Open-Meteo. (n.d.). *Historical weather API* [ERA5-Land data service]. [API documentation](https://open-meteo.com/en/docs/historical-weather-api)

Amazon. (n.d.). *Chronos-Bolt (tiny)* [Pretrained model]. Hugging Face. [Model card](https://huggingface.co/amazon/chronos-bolt-tiny)

IBM Granite. (n.d.). *PatchTST model pre-trained on ETTh1 dataset* [Pretrained model]. Hugging Face. [Model card](https://huggingface.co/ibm-granite/granite-timeseries-patchtst)

DataTalks.Club. (n.d.). *Machine learning Zoomcamp projects*. GitHub. [Project requirements](https://github.com/DataTalksClub/machine-learning-zoomcamp/blob/master/projects/README.md)

Meter extracts are derived from the UCI source and weather extracts from Open-Meteo's ERA5-Land service. This project aggregates, aligns, and filters the observations. Retain attribution when sharing the example inputs and observed test labels. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
