import pandas as pd
import pytest
from hft.engine import Engine,Config
from hft.data import normalize,synthetic
from hft.models import Zero,ForecastTape,SequenceAdapter
import numpy as np
class Buy:
    name='test'
    def predict(self,symbol,history): return 100.
def quotes(n=60,size=1000):
    t=pd.date_range('2024-07-08 09:30',periods=n,freq='5s',tz='America/New_York')
    return normalize(pd.DataFrame(dict(timestamp=t,symbol='AAPL',bid=100.,ask=100.02,bid_size=size,ask_size=size)))
def run(d,c=Config(),model=None):
    e=Engine(model or Buy(),c); list(e.replay(d)); return e

def test_zero():
    e=run(quotes(),model=Zero()); assert e.summary()['net_pnl']==0 and not e.fills

def test_spread_and_fees():
    e=run(quotes()); s=e.summary(); assert not s['open_inventory']; assert s['gross_pnl']==0; assert s['net_pnl']==pytest.approx(-sum(abs(f['qty'])*.01+f['fee'] for f in e.fills))

def test_latency_no_same_tick():
    e=run(quotes(),Config(latency_ms=6000)); assert all(f['latency_ms']>=10000 for f in e.fills)

def test_subsecond_not_resolvable():
    a=run(quotes(),Config(latency_ms=1)); b=run(quotes(),Config(latency_ms=10)); assert a.fills==b.fills

def test_partial_ioc():
    e=run(quotes(size=80)); assert e.fills[0]['qty']==20; assert e.fills[0]['status']=='partial_ioc'; assert not e.summary()['open_inventory']

def test_no_liquidity():
    e=run(quotes(size=0)); assert not e.fills; assert any(o['type']=='cancel' for o in e.orders)

def test_fee_increases_loss():
    a=run(quotes(),Config(fee_per_share=0)); b=run(quotes(),Config(fee_per_share=.01)); assert b.summary()['net_pnl']<a.summary()['net_pnl']

def test_long_only():
    class Sell(Buy):
        def predict(self,symbol,history): return -100
    assert not run(quotes(),Config(allow_short=False),Sell()).fills

def test_short_accounting():
    class Sell(Buy):
        def predict(self,symbol,history): return -100
    a=run(quotes(),model=Sell()); assert a.fills[0]['qty']<0; assert a.summary()['net_pnl']<0; assert not a.summary()['open_inventory']

def test_quote_validation():
    d=quotes(); d.loc[0,'bid']=101
    with pytest.raises(ValueError): normalize(d)

def test_future_tape_not_available(tmp_path):
    d=quotes(); t=d.timestamp.iloc[0]; p=tmp_path/'f.csv'; pd.DataFrame([dict(timestamp=t,symbol='AAPL',prediction_bps=100,available_at=t+pd.Timedelta(seconds=5))]).to_csv(p,index=False); assert ForecastTape(p).predict('AAPL',d.iloc[:1]) is None

def test_history_never_contains_future():
    class Check(Buy):
        def predict(self,symbol,history):
            assert history.timestamp.is_monotonic_increasing; assert set(history.symbol)=={symbol}; return 0
    run(synthetic(minutes=5),model=Check())

def test_adapter_shape():
    d=quotes(70); m=SequenceAdapter(lambda h:h.assign(x=h.bid),lambda x: x.shape[1],['x']); assert m.predict('AAPL',d.iloc[:59]) is None; assert m.predict('AAPL',d)==60

def test_position_limit():
    e=run(quotes(),Config(quantity=200,max_position=25)); assert all(abs(x['positions'].get('AAPL',0))<=25 for x in e.equity)

def test_future_price_perturbation():
    d=quotes(100); d2=d.copy(); d2.loc[80:,['bid','ask']]+=10; a=run(d); b=run(d2); cutoff=d.timestamp.iloc[79].isoformat(); assert [f for f in a.fills if f['timestamp']<=cutoff]==[f for f in b.fills if f['timestamp']<=cutoff]

def test_context_all_symbols_asof():
    class Context(Buy):
        def predict_context(self,symbol,histories):
            t=histories[symbol].timestamp.iloc[-1]; assert all(h.timestamp.max()<=t for h in histories.values()); return 0
        def predict(self,*a): raise AssertionError('wrong adapter')
    run(synthetic(minutes=5),model=Context())

def test_label_removed():
    d=quotes(); d['future_return_60s_bps']=1000; assert 'future_return_60s_bps' not in normalize(d)

def test_export(tmp_path):
    from hft.export import export_forecasts
    d=quotes(); d['label']=1; p=tmp_path/'f.csv'; export_forecasts(d,np.zeros(len(d)),p); assert 'label' not in pd.read_csv(p); assert ForecastTape(p).predict('AAPL',d.iloc[:1])==0

def test_off_session():
    d=quotes(); d.timestamp-=pd.Timedelta(hours=2)
    with pytest.raises(ValueError): normalize(d)
