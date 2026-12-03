# Connect your V10 notebook to Execution Lab

Your trained V10 model can feed the execution project without retraining. The updated project provides two connections:

| Mode | What runs during replay | What you need |
|---|---|---|
| `forecasts` | The execution engine reads your saved model forecasts at their original timestamps. | A completed V10 run and its full five-second quote cache. |
| `checkpoint` | The saved neural network runs at each eligible prediction time. Feature values are prepared beforehand with the original frozen V10 pipeline. | The same files, plus `checkpoint.pt`, saved source modules, and PyTorch. |

Start with **forecast mode** to verify the complete market → signal → order → fill → portfolio path. Use **checkpoint mode** when you want the presentation to show the neural model performing inference during replay. Neither mode sends real orders.

The [companion notebook](../notebooks/Connect_V10_to_Execution_Lab.ipynb) walks through export from Google Drive. If your training notebook is still open with its variables available, the shorter workflow below uses them directly.

## 1. What your latest notebook actually trained

V10's saved protocol defines these folds:

| Run folder | Training period | Forecast period |
|---|---|---|
| `march_screen` | January–February 2024 | March 2024 |
| `april_refit` | January–March 2024 | April 2024 |

Both forecast periods are **development data**. V10 does not load May or June, so the earlier proposed January–April / May / June split is not a completed evaluation in this notebook.

V10 runs predefined feature groups with seeds `42`, `123`, and `2024`. The quote models are `short_control`, `long_price`, and `long_flow`; `long_flow_trades` is included only when the genuine trade inputs are complete. It refits all predefined groups, without selecting a winning group.

The examples use `short_control` and seed `42` as a reproducible starting point. This choice does not imply that it performed best.

## 2. Export from your existing Colab training session

Upload and extract the **updated Execution Lab ZIP** in Colab first. Its project folder must be on Python's import path. The companion notebook and `examples/load_project_colab.py` handle this setup. After that setup, add a new cell after your completed V10 training cells:

```python
from pathlib import Path
import sys

PROJECT = Path("/content/occudo_execution_v10/occudo_replay")
sys.path.insert(0, str(PROJECT))

from hft.v10_bridge import export_v10_bundle

GROUP = "short_control"
SEED = 42

fit_dir = Path(april_fits[(GROUP, SEED)]["directory"])

result = export_v10_bundle(
    fit_dir=fit_dir,
    out_dir=Path("/content/v10_replay_bundle"),
    dates=None,
    mode="forecasts",
    calibrated=True,
    day_paths=DAY_PATHS,
    config=CONFIG,
)

print(result["manifest"]["model_name"])
print(result["manifest"]["dates"])
print(result["archive"])
```

This reads your saved outputs and cache; it does not rerun training or download new WRDS data.

With `dates=None`, forecast mode chooses the first available forecast date. You can specify a date or a list of dates:

```python
dates=["2024-04-01"]
```

Choose a date that exists in your saved run. Start with one session for a manageable dashboard replay. To export again, use a new output folder name; the exporter refuses to overwrite an existing folder or ZIP.

Download the result:

```python
from google.colab import files
files.download(result["archive"])
```

The resulting `v10_replay_bundle.zip` includes:

- `quotes.csv`: the usable five-second bid, ask, and size observations.
- `forecasts.csv`: your model's forecasts and logical availability timestamps.
- `config.json`: the execution assumptions.
- `manifest.json`: model identity, period, calibration, provenance, and limitations.
- `calibration.json`: the frozen March calibration, when enabled.

The exporter converts V10's New York timestamps to UTC, preserves size units as shares, excludes future-return labels, and checks that each saved forecast has a matching usable quote.

## 3. If Colab has disconnected

You do **not** need to retrain just because variables such as `april_fits` disappeared. Open the companion notebook, mount the same Google Drive, and list completed runs:

```python
from pathlib import Path
from hft.v10_bridge import discover_runs

BASE = Path("/content/drive/MyDrive/taq_sp500_1min_research_v3")
runs = discover_runs(BASE / "results_l1_v10_employer_features")
display(runs)
```

The table shows each run's folder, fold, feature group, seed, calibration alpha, prediction count, and whether checkpoint weights are present. Select the intended `april_refit` row. If several protocols produced the same group and seed, inspect their full paths and choose explicitly.

Use that row's `run_dir` as `fit_dir`. You can omit `day_paths` and `config`: the exporter reads the saved source manifest and protocol. The paths recorded in the source manifest must still point to the original cache, or supply relocated daily cache paths explicitly.

A typical saved run is:

```text
results_l1_v10_employer_features/
  <protocol_id>/
    quotes_only/                       # or quotes_and_trades
      protocol.json
      source_manifest.json
      frozen_april_plan.json
      source/
      april_refit/
        short_control_seed42_<signature>/
          complete.json
          predictions.csv
          checkpoint.pt
          frozen_march_calibration.json
```

The full cache normally resides separately under `feature_cache_l1_v8/<code_hash>/`, with one daily Parquet file and manifest.

**The notebook's share ZIPs are insufficient by themselves.** They omit checkpoint weights and the full five-second quote tape. The endpoint-feature files also omit intervening market observations and cannot substitute for the execution feed. Export from the Drive folders where training ran.

## 4. Run the replay on your computer

Unzip the updated project. Open a terminal in its `occudo_replay` folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Extract the downloaded replay bundle into a `data` folder:

```bash
mkdir -p data
python -m zipfile -e ~/Downloads/v10_replay_bundle.zip data
```

The resulting directory should be `data/v10_replay_bundle`, containing `manifest.json` directly.

Run a batch replay first:

```bash
python -m hft.cli --bundle data/v10_replay_bundle --out runs/v10
```

Inspect `runs/v10/summary.json` and the orders, fills, predictions, and equity CSVs. An export bundle automatically uses its recorded period; it does not inherit the earlier July cutoff.

Launch the dashboard with the same bundle:

```bash
unset HFT_DATA HFT_MODEL HFT_SIZE_MULTIPLIER HFT_MIN_DATE
export HFT_BUNDLE="$PWD/data/v10_replay_bundle"
python -m uvicorn hft.server:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000), confirm the source/model label, and click **Start replay**. The page displays the bundle's research status and initializes execution controls from its configuration.

Forecast mode needs no GPU or PyTorch installation on your computer.

## 5. Run the saved checkpoint during replay

In the export cell, change:

```python
mode="checkpoint"
```

Use a new output folder, such as `/content/v10_checkpoint_bundle`.

Checkpoint mode:

1. Verifies the saved checkpoint against the training completion receipt.
2. Uses the saved feature-source modules and checkpoint's frozen preprocessing.
3. Builds full five-second feature rows without using future labels to determine inference eligibility.
4. Reconstructs the GRU, pressure head, stock embedding, feature order, normalization, and output scaling.
5. Compares raw predictions against **every shared saved endpoint in the exported period** using the notebook's reload tolerance.
6. Produces a bundle only if those comparisons pass.

The parity result is recorded under `manifest["parity"]`. If the chosen session has no saved research endpoints, the exporter uses a separate recorded forecast session for this check and identifies it in the manifest.

The model then runs during replay on the precomputed causal feature rows. Feature computation itself is not timed as an online service. Inference eligibility requires a complete, contiguous past/current window rather than a future-valid target.

On your computer, install the additional dependencies:

```bash
python -m pip install torch pyarrow
```

Extract and run the checkpoint bundle using the same CLI and dashboard commands, changing the bundle directory. CPU inference is supported.

## 6. Calibration and interpretation

V10's `predictions.csv` contains raw return forecasts, already expressed in basis points. With `calibrated=True`, the exporter applies:

```text
forecast = frozen_March_alpha × raw_predicted_bps
```

April's calibration must match the frozen April plan. It is never refitted on the replay period. If alpha is zero, calibrated forecasts are zero and no signal-driven entries are expected. Small nonzero forecasts may also remain below the estimated trading costs. That is a valid result, not evidence of broken integration.

Use `calibrated=False` for an explicitly labeled raw-forecast comparison. Avoid choosing variants or thresholds solely because they produce an attractive replay.

Saved-forecast mode inherits V10's research endpoint selection: forecasts exist only where a future target was valid. Its trading results therefore describe that selected development population. Checkpoint mode removes that future-target eligibility gate, but March and April remain development periods.

A later untouched evaluation requires a separate forward-data workflow and frozen research decisions. This integration does not add May/June/July loading to V10. Do not bypass its development-date restrictions or disable the original `predict_checkpoint` fingerprint checks.

## 7. Troubleshooting

| Symptom | Check |
|---|---|
| `april_fits` is undefined | Use the companion notebook's saved-run discovery; your Drive artifacts may still exist. |
| No quotes or unexpected July filtering | Use `--bundle` or `HFT_BUNDLE`; clear old `HFT_MIN_DATE` and other source variables. |
| `checkpoint.pt` is missing | Forecast mode does not need it. Checkpoint mode needs the original fit folder, not a share ZIP. |
| Full cache is missing | Locate daily five-second cache files and their manifests. Endpoint-only exports are insufficient. |
| Hash, fingerprint, or parity check fails | Check that predictions, weights, calibration, source modules, and cache came from the same run. Preserve the error; do not edit receipts or retrain as the first fix. |
| No trades occur | Check the source label, alpha, forecast magnitudes, costs, warmup, and quantity/liquidity limits. |
| Output already exists | Choose a new export name to preserve the earlier run. |

The integration tests use controlled fixtures; they are not a verification of your unavailable trained weights or actual trading profitability. Checkpoint export performs the numerical comparison against your real artifacts in your environment. The original cache is checked against its saved manifest fingerprint and row count; V10 did not save a byte digest of each feature Parquet at training time. Export records the current file digest, and parity verifies the shared reference windows, which does not establish that every other cached row is unchanged.

Implementation: [V10 exporter](../hft/v10_bridge.py), [checkpoint adapter](../hft/v10_model.py), [bundle loader](../hft/bundle.py). See the [project README](../README.md) for execution assumptions and the generic model interface.

