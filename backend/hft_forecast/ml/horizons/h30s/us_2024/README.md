# US 30-Second Research: How to Run

Run these commands from the extracted folder containing `README.md` and `work/`. The instructions use Python 3.11 or 3.12 on Linux and install PyTorch for CPU execution.

## 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.26,<3' 'pandas>=2.1,<3' 'duckdb>=1.1,<3' \
  'scikit-learn>=1.4,<2' 'lightgbm>=4.3,<5'
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.3,<3'
```

If LightGBM reports a missing `libgomp.so.1` on Ubuntu or Debian, install `libgomp1` with the system package manager.

## 2. Prepare the data

The formal configuration expects 40 stocks and one WRDS TAQ Level 1 NBBO event-data Parquet file per 2024 trading day. Use a date in `YYYYMMDD` format in each filename, such as `nbbom_20240102.parquet`.

| Setting in `work/us_configs/us_full_2024.json` | Default path | Required input |
| --- | --- | --- |
| `dataset.quotes_dir` | `data/wrds_nbbo` | Directory of daily NBBO Parquet files. The default glob is `**/nbbom_*.parquet`. |
| `dataset.stock_list` | `data/common_stocks.csv` | Stock list CSV with `permno,ticker` columns. |
| `dataset.symbol_map` | `data/daily_taq_symbols.csv` | Daily symbol map CSV with `date,permno,sym_root,sym_suffix` columns. Use `YYYY-MM-DD` dates and an empty field for a blank suffix. |

Place the inputs at the default paths or update those three settings. Relative paths resolve from the directory where you run the command. Keep `study_protocol.json` in the same configuration directory.

## 3. Run the research

```bash
python work/us_run.py --config work/us_configs/us_full_2024.json \
  --cache runs/cache --output runs/us-2024 --phase all --allow-full-run
```

The command writes results to `runs/us-2024/` and uses `runs/cache/` for intermediate data. To validate inputs and build the shared features cache first, use `--phase prepare` in the same command. Run `--phase all` afterward with the same paths. To resume an interrupted run, rerun the same command with the same configuration, inputs and paths.
