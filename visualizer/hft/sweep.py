"""Sensitivity report: forecasts fixed, execution assumptions varied. Never tune on holdout."""
import argparse,itertools
from pathlib import Path
import pandas as pd
from .data import load_quotes,synthetic
from .models import make_model
from .engine import Config,Engine

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data'); p.add_argument('--model',default='momentum'); p.add_argument('--out',default='runs/sensitivity.csv'); p.add_argument('--min-date',default='2024-07-01'); a=p.parse_args(); d=load_quotes(a.data) if a.data else synthetic(); d=d[d.timestamp.dt.tz_convert('America/New_York').dt.date>=pd.Timestamp(a.min_date).date()]; rows=[]
    if d.empty: raise ValueError('No quotes')
    for latency,fee,buffer in itertools.product([0,10,5000,10000],[0,.003],[0,.5]):
        e=Engine(make_model(a.model),Config(latency_ms=latency,fee_per_share=fee,threshold_bps=buffer)); list(e.replay(d)); s=e.summary(); rows.append(dict(latency_ms=latency,fee_per_share=fee,edge_buffer_bps=buffer,net_pnl=s['net_pnl'],gross_pnl=s['gross_pnl'],fees=s['fees'],turnover=s['turnover'],max_drawdown=s['max_drawdown'],fill_rate=s['fill_rate'],share_fill_rate=s['share_fill_rate'],open_inventory=s['open_inventory'],source=a.data or 'SYNTHETIC'))
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out,index=False); print(out)
if __name__=='__main__': main()
