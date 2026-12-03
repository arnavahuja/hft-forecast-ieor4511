# V10 integration verification

The final local suite completed with **83 passed**, zero failures and zero skips.
Two third-party deprecation warnings came from AnyIO/Pytest and Starlette/HTTPX.

The source-reference tests were enabled by setting `V10_NOTEBOOK` to the attached
`WRDS_TAQ_L1_V10_Employer_Features_60s_Run_All(1).ipynb` and running:

```bash
python -m pytest -q
```

The suite includes the original 19 execution tests, saved-artifact bridge tests,
bundle integrity/configuration tests, checkpoint normalization/architecture tests,
and end-to-end export using the real feature modules extracted from the notebook.
These tests build synthetic quote caches and synthetic random weights; no user
model was trained, user market data downloaded, or broker contacted.

Native-source integration exercised `short_control` and `long_flow`, including:

- Frozen native preprocessing and long-feature imputation.
- Raw checkpoint forecasts matched to native reference predictions.
- An invalid future target does not suppress an otherwise valid current prediction.
- Symbols and selected sessions remain eligible even without saved research forecasts.
- Separate-reference parity for a session with no saved forecast rows.
- Full 240-tick WebSocket replay and final portfolio accounting.

The companion notebook's code cells and all Python files were syntax-checked.
The dashboard's metadata endpoint and HTML asset were checked in process, and its
JavaScript passed Node's syntax check. Browser visual inspection was not completed
because the browser binary download was unavailable in this environment.

## What still happens on your real run

The trained weights and cached market data were not included in the uploaded
notebook. Checkpoint export checks your actual saved weights against the completion
receipt and compares predictions to your notebook's saved forecasts. A failed
comparison stops export. Genuine trade-feature cache availability and
`long_flow_trades` empirical inference have not been verified here.

This is implementation verification, not a profitability result or certification
of execution realism. The original cache has source-manifest fingerprints and row
counts rather than a training-time digest of every feature Parquet. Parity verifies
shared reference windows, not every historical row.

## Environment

- numpy: 2.3.5
- pandas: 2.2.3
- torch: 2.15.0+cpu
- pyarrow: 26.0.1
- pytest: 9.2.0
- fastapi: 0.141.1
- uvicorn: 0.52.1
- httpx: 0.28.1

Original notebook SHA-256: `ea411ebb3994fc0043fb6cd917ef8250d86e81dddb7034ae8d7d3431049b4314`
