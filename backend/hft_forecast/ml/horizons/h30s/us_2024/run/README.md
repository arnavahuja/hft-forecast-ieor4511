# Running the 30 s pipeline on the common 2024 data

The parent folder is the 30 s group's code as they sent it (`work/`, `RESEARCH_PROTOCOL.md`,
`FEATURE_LIST.xlsx`, `work/us_configs/study_protocol.json` and `us_full_2024.json`). We added
three configs and the scripts in this folder:

* `work/us_configs/us_full_2024_gpu.json`: `us_full_2024.json` with the TCN on the GPU (the run we used)
* `work/us_configs/us_smoke_jan.json`, `us_smoke_jan_gpu.json`: January smoke tests
* `smoke_on_pull_vm.sh`, `remote_h30s.sh`: first smoke test on the pull VM
* `remote_h30s_gpu.sh`: GPU timing test on the L4 VM
* `remote_h30s_full.sh`: the full 2024 run; it pulls the NBBO days from the team bucket, runs
  `work/us_run.py --phase all`, uploads `run.log` and `runs/out` to
  `gs://hftf-capstone-1109-taq/runs/h30s_<config>_<stamp>/`, then powers the VM off
* `score_h30s_shared.py`: scores `oos_predictions.parquet` with the shared cross horizon metrics

The scored results and the backtest summary are in `common_run_2024/results`.
