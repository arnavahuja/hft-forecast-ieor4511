from typing import Protocol
import numpy as np
import pandas as pd
import importlib

class Model(Protocol):
    name: str
    def predict(self,symbol:str,history:pd.DataFrame)->float|None: ...

class Momentum:
    name='Synthetic demonstration / momentum baseline'
    def predict(self,symbol,history):
        if len(history)<13: return None
        m=(history.bid+history.ask)/2
        return float(np.log(m.iloc[-1]/m.iloc[-13])*10000*.65)

class Zero:
    name='Zero forecast'
    def predict(self,symbol,history): return 0.

class ForecastTape:
    """Replay frozen, previously generated causal forecasts. Never accepts labels."""
    name='Frozen forecast tape'
    def __init__(self,path):
        d=pd.read_csv(path)
        required=['timestamp','symbol','prediction_bps','available_at']
        if not set(required)<=set(d): raise ValueError(f'Forecast tape needs {required}')
        for k in ['timestamp','available_at']:
            if not d[k].map(lambda x: pd.Timestamp(x).tzinfo is not None).all(): raise ValueError('Forecast timestamps must include timezone')
            d[k]=pd.to_datetime(d[k],utc=True)
        if (d.available_at<d.timestamp).any() or d.duplicated(['timestamp','symbol']).any(): raise ValueError('Invalid forecast timestamps or duplicates')
        if not np.isfinite(d.prediction_bps).all(): raise ValueError('Non-finite predictions')
        self.rows={(r.timestamp,str(r.symbol)):(float(r.prediction_bps),r.available_at) for r in d.itertuples()}
    def predict(self,symbol,history):
        t=history.timestamp.iloc[-1]; v=self.rows.get((t,symbol))
        return v[0] if v and v[1]<=t else None

class SequenceAdapter:
    """Pass your exact causal feature builder and frozen preprocessing + inference callable."""
    name='Custom sequence model'
    def __init__(self,feature_builder,infer,feature_names,steps=60):
        self.feature_builder=feature_builder; self.infer=infer; self.feature_names=list(feature_names); self.steps=steps
    def predict(self,symbol,history):
        x=self.feature_builder(history.copy())
        if len(x)<self.steps: return None
        x=x.loc[:,self.feature_names].tail(self.steps).to_numpy(dtype=np.float32)
        if not np.isfinite(x).all(): return None
        return float(self.infer(x[None,:,:]))

def make_model(spec):
    if spec=='momentum': return Momentum()
    if spec=='zero': return Zero()
    if spec.startswith('tape:'): return ForecastTape(spec[5:])
    module,fn=spec.split(':',1)
    return getattr(importlib.import_module(module),fn)()
