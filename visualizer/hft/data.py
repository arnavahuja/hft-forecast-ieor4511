import pandas as pd
import numpy as np
from pathlib import Path

COLS=['timestamp','symbol','bid','ask','bid_size','ask_size']
def load_quotes(path, timezone='America/New_York', size_multiplier=1):
    p=Path(path)
    df=pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p)
    return normalize(df,timezone,size_multiplier)

def normalize(df,timezone='America/New_York',size_multiplier=1):
    df=df.copy()
    aliases={'ts':'timestamp','ticker':'symbol','sym_root':'symbol','best_bid':'bid','best_ask':'ask','best_bidsiz':'bid_size','best_asksiz':'ask_size','bidsiz':'bid_size','asksiz':'ask_size','bid_px':'bid','ask_px':'ask'}
    df=df.rename(columns={k:v for k,v in aliases.items() if k in df and v not in df})
    if not set(COLS)<=set(df): raise ValueError(f'Missing quote columns: {set(COLS)-set(df)}')
    t=pd.to_datetime(df.timestamp,errors='raise')
    df['timestamp']=t.dt.tz_localize(timezone,ambiguous='raise',nonexistent='raise').dt.tz_convert('UTC') if t.dt.tz is None else t.dt.tz_convert('UTC')
    df=df[COLS].copy() # intentional allow-list: labels / future fields never reach models
    if df.symbol.isna().any(): raise ValueError('Missing symbol')
    df.symbol=df.symbol.astype(str)
    local=df.timestamp.dt.tz_convert('America/New_York'); secs=local.dt.hour*3600+local.dt.minute*60+local.dt.second
    if ((secs<34200)|(secs>57600)|(local.dt.dayofweek>=5)).any(): raise ValueError('Input must contain regular-session quotes only')
    for c in COLS[2:]: df[c]=pd.to_numeric(df[c],errors='raise')
    df[['bid_size','ask_size']]*=size_multiplier
    valid=np.isfinite(df[COLS[2:]]).all(axis=1)&(df.bid>0)&(df.ask>=df.bid)&(df.bid_size>=0)&(df.ask_size>=0)
    if not valid.all(): raise ValueError(f'{(~valid).sum()} invalid quotes; clean explicitly before replay')
    if df.duplicated(['timestamp','symbol']).any(): raise ValueError('Duplicate symbol/timestamp; aggregate explicitly')
    return df.sort_values(['timestamp','symbol']).reset_index(drop=True)

def synthetic(seed=42,minutes=50):
    rng=np.random.default_rng(seed); rows=[]
    times=pd.date_range('2024-07-08 09:30',periods=minutes*12+1,freq='5s',tz='America/New_York')
    for j,s in enumerate(['AAPL','MSFT','NVDA']):
        p=100+50*j; drift=0.
        for t in times:
            drift=.97*drift+rng.normal(0,.28); p*=np.exp((drift+rng.normal(0,.7))/10000)
            spread=.02 if j!=1 else .04
            rows.append([t,s,round(p-spread/2,4),round(p+spread/2,4),int(rng.integers(50,500)),int(rng.integers(50,500))])
    return normalize(pd.DataFrame(rows,columns=COLS))
