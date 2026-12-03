"""Export frozen forecasts without exposing target columns to replay.
Call export_forecasts in the research notebook after causal inference on a new split.
"""
import pandas as pd
import numpy as np

def export_forecasts(metadata,prediction_bps,path,*,timestamp_col='timestamp',symbol_col='symbol',timezone='America/New_York'):
    d=metadata[[timestamp_col,symbol_col]].copy().rename(columns={timestamp_col:'timestamp',symbol_col:'symbol'})
    t=pd.to_datetime(d.timestamp)
    d.timestamp=t.dt.tz_localize(timezone).dt.tz_convert('UTC') if t.dt.tz is None else t.dt.tz_convert('UTC')
    p=np.asarray(prediction_bps).reshape(-1)
    if len(p)!=len(d) or not np.isfinite(p).all(): raise ValueError('Prediction alignment or finite-value failure')
    d['prediction_bps']=p
    # Declared logical information availability, not measured wall-clock compute latency.
    d['available_at']=d.timestamp
    if d.duplicated(['timestamp','symbol']).any(): raise ValueError('Duplicate forecast endpoints')
    d.sort_values(['timestamp','symbol']).to_csv(path,index=False)
    return d
