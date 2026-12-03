from dataclasses import dataclass,asdict
from collections import defaultdict,deque
import math,time
import pandas as pd
import numpy as np

@dataclass(frozen=True)
class Config:
    horizon_s:int=60
    decision_s:int=60
    decision_phase_s:int=0
    history_rows:int=240
    latency_ms:float=10
    fee_per_share:float=.003
    slippage_bps:float=0.0
    threshold_bps:float=.5
    quantity:int=100
    participation:float=.25
    max_position:int=100
    max_gross:float=100000
    starting_cash:float=100000
    allow_short:bool=True
    execution_timeout_s:float=15
    close_buffer_s:int=120
    def __post_init__(self):
        if self.horizon_s!=60: raise ValueError('Research horizon fixed at 60 seconds')
        if self.decision_s<=0 or not 0<=self.decision_phase_s<self.decision_s or self.history_rows<60 or min(self.latency_ms,self.fee_per_share,self.slippage_bps,self.threshold_bps)<0 or not 0<self.participation<=1 or min(self.quantity,self.max_position,self.max_gross,self.starting_cash,self.execution_timeout_s,self.close_buffer_s)<=0: raise ValueError('Invalid config')

@dataclass
class Order:
    id:int
    symbol:str
    qty:int
    submitted:pd.Timestamp
    eligible:pd.Timestamp
    reason:str
    reference:float

class Engine:
    def __init__(self,model,config=Config()):
        self.model=model; self.c=config; self.cash=config.starting_cash
        self.pos=defaultdict(int); self.basis=defaultdict(float); self.realized=0.; self.fees=0.; self.turnover=0.; self.gross_cash=config.starting_cash
        self.hist=defaultdict(lambda:deque(maxlen=config.history_rows)); self.quotes={}; self.pending={}; self.expiry={}; self.last_decision={}; self.orders=[]; self.fills=[]; self.predictions=[]; self.equity=[]; self.next_id=0; self.peak=config.starting_cash; self.last_session=None; self.last_t=None
    def mid(self,s):
        q=self.quotes[s]; return (q['bid']+q['ask'])/2
    def mark(self): return self.cash+sum(p*self.mid(s) for s,p in self.pos.items())
    def gross_mark(self): return self.gross_cash+sum(p*self.mid(s) for s,p in self.pos.items())
    def gross_exposure(self): return sum(abs(p)*self.mid(s) for s,p in self.pos.items())
    def submit(self,s,qty,t,reason,events):
        if not qty or s in self.pending: return
        self.next_id+=1; o=Order(self.next_id,s,int(qty),t,t+pd.Timedelta(milliseconds=self.c.latency_ms),reason,self.mid(s)); self.pending[s]=o
        e={'type':'order','id':o.id,'symbol':s,'qty':qty,'timestamp':t.isoformat(),'reason':reason,'status':'submitted'}; self.orders.append(e); events.append(e)
    def cancel(self,s,t,reason,events):
        o=self.pending.pop(s); e={'type':'cancel','id':o.id,'symbol':s,'timestamp':t.isoformat(),'reason':reason}; self.orders.append(e); events.append(e)
    def execute(self,s,t,events):
        o=self.pending.get(s)
        if o is None or t<=o.submitted or t<o.eligible: return
        if (t-o.eligible).total_seconds()>self.c.execution_timeout_s: self.cancel(s,t,'execution timeout',events); return
        q=self.quotes[s]; buy=o.qty>0; sign=1 if buy else -1
        qty=min(abs(o.qty),math.floor(q['ask_size' if buy else 'bid_size']*self.c.participation))
        if o.reason=='entry':
            qty=min(qty,max(0,self.c.max_position-abs(self.pos[s])),max(0,math.floor((self.c.max_gross-self.gross_exposure())/max(q['ask'],q['bid']))))
        if not qty: self.cancel(s,t,'no displayed liquidity / risk capacity',events); return
        n=qty*sign; mid=self.mid(s); price=q['ask']*(1+self.c.slippage_bps/10000) if buy else q['bid']*(1-self.c.slippage_bps/10000); fee=qty*self.c.fee_per_share
        old=self.pos[s]; new=old+n
        if old*n<0:
            closing=min(abs(old),qty); self.realized+=closing*(price-self.basis[s])*(1 if old>0 else -1)
        if old==0 or old*n>0: self.basis[s]=(abs(old)*self.basis[s]+qty*price)/abs(new)
        elif new==0: self.basis[s]=0.
        elif old*new<0: self.basis[s]=price
        self.pos[s]=new; self.cash-=n*price+fee; self.gross_cash-=n*mid; self.fees+=fee; self.turnover+=qty*price; self.pending.pop(s)
        if o.reason=='entry': self.expiry[s]=o.submitted+pd.Timedelta(seconds=self.c.horizon_s)
        if new==0: self.expiry.pop(s,None)
        e={'type':'fill','id':o.id,'symbol':s,'timestamp':t.isoformat(),'qty':n,'price':price,'mid':mid,'fee':fee,'latency_ms':(t-o.submitted).total_seconds()*1000,'requested_qty':o.qty,'unfilled_qty':abs(o.qty)-qty,'reason':o.reason,'status':'partial_ioc' if qty<abs(o.qty) else 'filled'}; self.fills.append(e); events.append(e)
    def step(self,t,rows,final=False):
        if self.last_t is not None and t<=self.last_t: raise ValueError('Replay timestamps must strictly increase')
        self.last_t=t; events=[]; session=t.tz_convert('America/New_York').date()
        if self.last_session is not None and session!=self.last_session:
            for s in list(self.pending): self.cancel(s,t,'session boundary',events)
            self.hist.clear(); self.last_decision.clear()
            if any(self.pos.values()): raise ValueError('Unclosed inventory at previous session end; inspect liquidity and use longer closing buffer')
        self.last_session=session
        symbols=[]
        for q in rows:
            s=q['symbol']; symbols.append(s); self.quotes[s]=q; self.hist[s].append(q)
        for s in symbols: self.execute(s,t,events)
        for s in symbols:
            q=self.quotes[s]; local=t.tz_convert('America/New_York'); closing=local.hour*3600+local.minute*60+local.second>=16*3600-self.c.close_buffer_s
            if closing or final:
                if s in self.pending and self.pending[s].reason=='entry': self.cancel(s,t,'closing buffer',events)
            if self.pos[s] and (closing or final or t>=self.expiry.get(s,t)):
                self.submit(s,-self.pos[s],t,'exit',events); continue
            if closing or final: continue
            if (int(t.timestamp())-self.c.decision_phase_s)%self.c.decision_s!=0: continue
            if s in self.last_decision and (t-self.last_decision[s]).total_seconds()<self.c.decision_s: continue
            self.last_decision[s]=t
            start=time.perf_counter_ns()
            if hasattr(self.model,'predict_context'):
                p=self.model.predict_context(s,{k:pd.DataFrame(v) for k,v in self.hist.items()})
            else:
                p=self.model.predict(s,pd.DataFrame(self.hist[s]))
            inference_ms=(time.perf_counter_ns()-start)/1e6
            if p is None: continue
            if not math.isfinite(p): raise ValueError('Nonfinite forecast')
            m=self.mid(s); cost=(q['ask']-q['bid'])/m*10000+2*self.c.fee_per_share/m*10000+2*self.c.slippage_bps
            action='HOLD'
            if not self.pos[s] and s not in self.pending and abs(p)>cost+self.c.threshold_bps:
                if p>0 or self.c.allow_short:
                    action='BUY' if p>0 else 'SELL'; self.submit(s,min(self.c.quantity,self.c.max_position)*(1 if p>0 else -1),t,'entry',events)
            e={'type':'prediction','symbol':s,'timestamp':t.isoformat(),'prediction_bps':p,'roundtrip_cost_bps':cost,'action':action,'inference_ms':inference_ms}; self.predictions.append(e); events.append(e)
        eq=self.mark(); self.peak=max(self.peak,eq)
        snapshot={'timestamp':t.isoformat(),'equity':eq,'net_pnl':eq-self.c.starting_cash,'gross_pnl':self.gross_mark()-self.c.starting_cash,'fees':self.fees,'realized_pnl_before_fees':self.realized,'unrealized_pnl':sum(p*(self.mid(s)-self.basis[s]) for s,p in self.pos.items()),'drawdown':eq-self.peak,'turnover':self.turnover,'positions':dict(self.pos),'gross_exposure':self.gross_exposure(),'fills':len(self.fills),'orders':self.next_id,'pending':len(self.pending)}; self.equity.append(snapshot)
        return {'type':'tick','timestamp':t.isoformat(),'quotes':[{**q,'timestamp':q['timestamp'].isoformat(),'mid':(q['bid']+q['ask'])/2} for q in rows],'events':events,'portfolio':snapshot}
    def replay(self,df):
        # End-of-session buffer prevents opening new positions before the final observed snapshot.
        local=df.timestamp.dt.tz_convert('America/New_York'); ends=df.groupby(local.dt.date).timestamp.transform('max'); final_times=set(df.loc[(ends-df.timestamp).dt.total_seconds()<=max(self.c.close_buffer_s,self.c.horizon_s+30),'timestamp'])
        for t,g in df.groupby('timestamp',sort=True): yield self.step(t,g.to_dict('records'),t in final_times)
    def summary(self):
        if not self.equity: return {}
        s=dict(self.equity[-1]); s['max_drawdown']=min(x['drawdown'] for x in self.equity); s['fill_rate']=len(self.fills)/self.next_id if self.next_id else 0.; s['share_fill_rate']=sum(abs(x['qty']) for x in self.fills)/sum(abs(x['qty']) for x in self.orders if x['type']=='order') if self.next_id else 0.; s['open_inventory']=any(self.pos.values()); s['predictions']=len(self.predictions); s['execution_cost']=s['gross_pnl']-s['net_pnl']; s['mean_fill_latency_ms']=float(np.mean([x['latency_ms'] for x in self.fills])) if self.fills else None; s['return_pct']=100*s['net_pnl']/self.c.starting_cash
        eq=pd.DataFrame(self.equity); eq['date']=pd.to_datetime(eq.timestamp,utc=True).dt.tz_convert('America/New_York').dt.date; daily=eq.groupby('date').equity.last(); ret=daily.pct_change(); ret.iloc[0]=daily.iloc[0]/self.c.starting_cash-1
        s['sessions']=len(daily); s['daily_sharpe_annualized']=float(np.sqrt(252)*ret.mean()/ret.std(ddof=1)) if len(ret)>=2 and ret.std(ddof=1)>0 else None
        return s
