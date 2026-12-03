# Run this AFTER the April fits in the existing V10 training notebook.
# No training is repeated. Choose a recorded group/seed explicitly.
from datetime import datetime, timezone
from pathlib import Path
from hft.v10_bridge import export_v10_bundle
GROUP = 'short_control'      # Also: long_price, long_flow, or a completed long_flow_trades run
SEED = 42                   # Also: 123 or 2024
MODE = 'forecasts'           # First connection; set 'checkpoint' for neural inference during replay
CALIBRATED = True            # Apply the matching, frozen March alpha exactly once
DATES = None                # First available session; or e.g. ['2024-04-01']
key = (GROUP, SEED)
if key not in april_fits:
    raise KeyError(f'{key} was not completed; available runs: {list(april_fits)}')
REPLAY_EXPORT_DIR = BASE / 'execution_replay_exports' / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') / 'v10_replay_bundle'
exported = export_v10_bundle(
    fit_dir=april_fits[key]['directory'], out_dir=REPLAY_EXPORT_DIR,
    dates=DATES, mode=MODE, calibrated=CALIBRATED,
    day_paths=DAY_PATHS, config=CONFIG,
)
print('Bundle:', exported['archive'])
print('Dates:', exported['manifest']['dates'])
print('Calibration alpha:', exported['manifest']['calibration_alpha'])
print('Parity:', exported['manifest']['parity'])
from google.colab import files
files.download(exported['archive'])
