"""Causal session-level transforms and comparable evaluation for the NBBO factor library."""
import numpy as np
import pandas as pd

from calculate_h30s import NS, div

WINDOWS = {30: 7, 60: 15, 300: 75}
LOOKBACKS = {30: (30,60,120,300,600), 60: (60,120,300,600,900), 300: (300,600,900,1800,3600)}
COST_FIELDS = ("buy_fee_bps", "sell_fee_bps", "buy_tax_bps", "sell_tax_bps")


def quote_at(times, mid, query, max_age_ns):
    ix = np.searchsorted(times, query, side="right") - 1
    j = ix.clip(min=0)
    return np.where((ix >= 0) & (query-times[j] <= max_age_ns), mid[j], np.nan)


def forward_labels(t, qtime, mid, horizon, window, end, max_age, method,
                   alignment="left_open_right_closed", return_type="simple"):
    """Compute (t,t+w] and (t+H,t+H+w] within one security/session. Times in ns."""
    if alignment not in {"left_open_right_closed","open"}:
        raise ValueError("Choose a strictly forward window alignment")
    if min(horizon, window, max_age) <= 0 or not len(qtime) or np.any(np.diff(qtime)<0):
        raise ValueError("Invalid horizon, quote age, or empty/unordered quote stream")
    # Same-time states are resolved by source ordering upstream.
    keep = np.r_[qtime[1:] != qtime[:-1], True]
    qtime, mid = qtime[keep], mid[keep]
    next_time = np.r_[qtime[1:], end]
    width = np.maximum(np.minimum(next_time, qtime+round(max_age*NS))-qtime, 0)/NS
    good = np.isfinite(mid) & (mid>0)
    width = np.where(good,width,0.)
    safe_mid = np.where(good,mid,0.)
    area = np.r_[0.,np.cumsum(width*safe_mid)]
    cover = np.r_[0.,np.cumsum(width)]
    event_area = np.r_[0.,np.cumsum(safe_mid)]
    event_count = np.r_[0,np.cumsum(good)]
    event_bad = np.r_[0,np.cumsum(~good)]

    def integral(at, totals, weight):
        i = np.searchsorted(qtime,at,side="right")-1
        j = i.clip(min=0)
        partial = np.clip((at-qtime[j])/NS,0,width[j])
        return np.where(i>=0,totals[j]+partial*np.take(weight,j,mode="clip"),0.)

    def average(left, right):
        cover_span = integral(right,cover,1.)-integral(left,cover,1.)
        complete = np.isclose(cover_span,window,rtol=0,atol=2e-8) & (left>=0) & (right<=end)
        if method == "time_weighted":
            average = (integral(right,area,safe_mid)-integral(left,area,safe_mid))/window
        elif method == "event_mean":
            a=np.searchsorted(qtime,left,side="right")
            b=np.searchsorted(qtime,right,side="right" if alignment=="left_open_right_closed" else "left")
            average = div(event_area[b]-event_area[a],event_count[b]-event_count[a])
            complete &= (event_bad[b]-event_bad[a]==0)
        else:
            raise ValueError("Choose label method event_mean or time_weighted")
        # A bad endpoint is incomplete even if its instantaneous duration is zero.
        right_probe=right if alignment=="left_open_right_closed" else right-1
        complete &= np.isfinite(quote_at(qtime,mid,right_probe,round(max_age*NS)))
        return np.where(complete,average,np.nan)

    h,w = round(horizon*NS),round(window*NS)
    start,finish = average(t,t+w),average(t+h,t+h+w)
    relative = div(finish,start)
    if return_type == "log":
        return np.log(relative), t+h+w
    if return_type == "simple":
        return relative-1, t+h+w
    raise ValueError("Choose simple or log target returns")


def aggregate(ts, values, anchors, lookback, *, full=False):
    good=np.isfinite(values)
    cumulative=np.r_[0.,np.cumsum(np.where(good,values,0.))]
    counts=np.r_[0,np.cumsum(good)]
    lo=np.searchsorted(ts,anchors-lookback,side="right")
    hi=np.searchsorted(ts,anchors,side="right")
    summed=cumulative[hi]-cumulative[lo]
    n=counts[hi]-counts[lo]
    if full:
        available=(anchors>=lookback)&(n==hi-lo)&(n>0)
        return np.where(available,summed,np.nan),np.where(available,n,np.nan)
    return summed,n


def historical_features(t,qtime,raw_mid,q,bars_n,e,lookbacks,max_age,market_open_mid=np.nan):
    mid=q[0]/2+q[1]/2
    depth=(q[2]+q[3])/2
    imb=div(q[2]-q[3],q[2]+q[3])
    spread=div(q[1]-q[0],mid)
    r=np.r_[np.nan,np.diff(np.log(mid))]
    first=np.flatnonzero(np.isfinite(raw_mid))
    f={"f_logret_from_session_open":np.full(len(t),np.nan)}
    if len(first):
        f["f_logret_from_session_open"]=np.where(t>=qtime[first[0]],np.log(mid/raw_mid[first[0]]),np.nan)
    f["f_logret_from_open"]=np.log(mid/market_open_mid) if np.isfinite(market_open_mid) else f["f_logret_from_session_open"]
    f["f_ofi_from_open"]=np.cumsum(np.where(np.isfinite(e),e,0.))
    f["f_ofi_from_open"][~np.isfinite(e)]=np.nan
    for seconds in lookbacks:
        w=seconds*NS
        lag=quote_at(qtime,raw_mid,t-w,round(max_age*NS))
        f[f"f_logret_{seconds}s"]=np.where(t>=w,np.log(mid/lag),np.nan)
        s,n=aggregate(t,e,t,w,full=True)
        f[f"f_ofi_{seconds}s"]=s
        d,_=aggregate(t,depth,t,w,full=True)
        f[f"f_norm_ofi_{seconds}s"]=div(s,div(d,n))
        rsum,rn=aggregate(t,r,t,w,full=True)
        rsquare,_=aggregate(t,r*r,t,w,full=True)
        f[f"f_rv_{seconds}s"]=np.sqrt(rsquare)
        f[f"f_ret_mean_{seconds}s"]=div(rsum,rn)
        f[f"f_ret_std_{seconds}s"]=np.sqrt(np.maximum(div(rsquare-div(rsum**2,rn),rn-1),0))
        for name,v in (("spread",spread),("imbalance",imb)):
            subtotal,cn=aggregate(t,v,t,w,full=True)
            f[f"f_{name}_mean_{seconds}s"]=div(subtotal,cn)
        f[f"f_quote_intensity_{seconds}s"]=np.where(t>=w,aggregate(t,bars_n,t,w)[0]/seconds,np.nan)
    return f


def trade_direction(tt,price,qt,bid,ask,method,lag,max_age,native=None,allow_equal=False):
    """One stock/session in source-sequence order. Result 0 denotes unknown."""
    if method=="native":
        if native is None:
            raise ValueError("native method requires a validated native-side mapping")
        return np.where(np.isin(native,(-1,1)),native,0).astype(np.int8)
    if method not in {"lee_ready","emo"}:
        raise ValueError("Choose native, lee_ready or emo. Full Jurkatis needs a verified event feed.")
    if lag<0 or max_age<=0 or np.any(np.diff(tt)<0):
        raise ValueError("Invalid lag, age or unordered trades")
    out=np.zeros(len(tt),dtype=np.int8)
    if not len(qt) or not len(tt):
        return out
    limit=tt-round(lag*NS)
    i=np.searchsorted(qt,limit,side="right" if allow_equal else "left")-1
    j=i.clip(min=0)
    b,a=bid[j],ask[j]
    good=(i>=0)&(tt-qt[j]<=round(max_age*NS))&np.isfinite(b+a)&(b>0)&(a>=b)
    dp=np.r_[0.,np.diff(price)]
    changes=np.maximum.accumulate(np.where(dp!=0,np.arange(len(dp)),0))
    tick=np.sign(dp[changes]).astype(np.int8)
    tolerance=8*np.finfo(float).eps
    if method=="lee_ready":
        midpoint=(a+b)/2
        derived=np.where(np.isclose(price,midpoint,rtol=tolerance,atol=0),0,np.sign(price-midpoint))
    else:
        at_ask=np.isclose(price,a,rtol=tolerance,atol=0)&(a>b)
        at_bid=np.isclose(price,b,rtol=tolerance,atol=0)&(a>b)
        derived=np.where(at_ask,1,np.where(at_bid,-1,0))
    out[good]=np.where(derived[good]!=0,derived[good],tick[good])
    return out


def trade_features(t,tt,volume,side,lookbacks):
    buy,sell=side==1,side==-1
    f={}
    values=(buy.astype(float),sell.astype(float),np.where(buy,volume,0.),
            np.where(sell,volume,0.),np.ones(len(tt)),volume)
    for seconds in lookbacks:
        cb,cs,vb,vs,n,allvol=[aggregate(tt,v,t,seconds*NS)[0] for v in values]
        metrics={
            "buy_count":cb,"sell_count":cs,"buy_volume":vb,"sell_volume":vs,
            "signed_volume":vb-vs,"trade_count_imbalance":div(cb-cs,cb+cs),
            "trade_volume_imbalance":div(vb-vs,vb+vs),"buy_volume_fraction":div(vb,vb+vs),
            "sell_volume_fraction":div(vs,vb+vs),"buy_intensity":cb/seconds,
            "sell_intensity":cs/seconds,"avg_buy_size":div(vb,cb),"avg_sell_size":div(vs,cs),
            "unknown_trade_fraction":div(n-cb-cs,n),"trade_volume":allvol,"trade_intensity":n/seconds,
        }
        f.update({f"f_{name}_{seconds}s":np.where(t>=seconds*NS,value,np.nan) for name,value in metrics.items()})
    ix=np.searchsorted(tt,t,side="right")
    vb=np.r_[0.,np.cumsum(np.where(buy,volume,0))][ix]
    vs=np.r_[0.,np.cumsum(np.where(sell,volume,0))][ix]
    f.update(f_signed_volume_from_open=vb-vs,f_trade_imbalance_from_open=div(vb-vs,vb+vs))
    return f


def direction(x, scheme, dead_zone):
    if not np.isfinite(dead_zone) or dead_zone<0:
        raise ValueError("Explicit nonnegative dead-zone in decimal returns required")
    if scheme=="ternary":
        return np.where(x>dead_zone,1,np.where(x < -dead_zone,-1,0)),(-1,0,1)
    if scheme=="binary_exclude_neutral":
        return np.where(x>dead_zone,1,np.where(x < -dead_zone,-1,0)),(-1,1)
    raise ValueError("Set a classification scheme explicitly")


def balanced(actual,predicted,scheme,zone,missing,binary_neutral="abstain"):
    a,classes=direction(np.asarray(actual),scheme,zone)
    p,_=direction(np.asarray(predicted),scheme,zone)
    if binary_neutral not in {"abstain","score_sign"}:
        raise ValueError("Choose abstain or score_sign for binary predictions in the dead zone")
    if scheme=="binary_exclude_neutral" and binary_neutral=="score_sign":
        p=np.where(np.asarray(predicted)>0,1,-1)
    recall=[np.mean(p[a==c]==c) for c in classes if (a==c).any()]
    if missing not in {"undefined","observed_classes"}:
        raise ValueError("Unknown missing-class policy")
    ba=np.mean(recall) if recall and (len(recall)==len(classes) or missing=="observed_classes") else np.nan
    return ba,ba-1/len(classes),len(recall)


def sample(frame, spacing, anchor):
    if not isinstance(spacing,int) or spacing <= 0:
        raise ValueError("Positive whole-second sampling interval required")
    step=spacing*NS
    origin=frame["session_start_ns"] if anchor=="session_open" else 0
    if anchor not in {"session_open","local_midnight"}:
        raise ValueError("Invalid sampling anchor")
    # Exact grid modulo makes the selected times independent of row availability.
    t=frame["t_ns"].to_numpy(dtype=np.int64)
    chosen=(t-origin)%step==0
    return frame.loc[chosen]


def ic_summary(frame,method,pooling,tstat,hac_lags):
    if method not in {"pearson","spearman"} or pooling not in {"pooled","stock_equal"}:
        raise ValueError("Invalid IC method or pooling")
    if tstat not in {"ordinary","hac"} or hac_lags<0:
        raise ValueError("Invalid day-level t-statistic options")

    def corr(g):
        if len(g)<2 or g.score.nunique()<2 or g.future_return.nunique()<2:
            return np.nan
        a,b=g.score.to_numpy(),g.future_return.to_numpy()
        if method=="spearman":
            a,b=[pd.Series(v).rank(method="average").to_numpy() for v in (a,b)]
        return float(np.corrcoef(a,b)[0,1])

    values=[]
    for date,g in frame.groupby("date",sort=True):
        g=g[np.isfinite(g.score)&np.isfinite(g.future_return)]
        if pooling=="pooled":
            v=corr(g)
            count=len(g) if np.isfinite(v) else 0
        else:
            stock_ics=[(corr(z),len(z)) for _,z in g.groupby("ticker")]
            valid=[(ic,n) for ic,n in stock_ics if np.isfinite(ic)]
            v=np.mean([ic for ic,_ in valid]) if valid else np.nan
            count=sum(n for _,n in valid)
        values.append((date,v,count))
    daily=pd.DataFrame(values,columns=["date","ic","n_pairs"])
    mean,t,n,_=summarize_daily_ic(daily.ic,tstat,hac_lags)
    return daily,mean,t,n


def summarize_daily_ic(ic, tstat, hac_lags):
    values=np.asarray(ic,dtype=float)
    x=values[np.isfinite(values)]
    n=len(x)
    mean=float(x.mean()) if n else np.nan
    consistency=float((np.sign(x)==np.sign(mean)).mean()) if n and mean!=0 else np.nan
    if n<2:
        return mean,np.nan,n,consistency
    if tstat=="ordinary":
        se=np.std(x,ddof=1)/np.sqrt(n)
    else:
        # Keep undefined trading days in their chronological slots for HAC lags.
        residual=values-mean
        centered=np.where(np.isfinite(residual),residual,0)
        lags=min(hac_lags,len(centered)-1)
        long_run=centered@centered
        for j in range(1,lags+1):
            long_run+=2*(1-j/(lags+1))*(centered[j:]@centered[:-j])
        se=np.sqrt(max(long_run,0))/n
    return mean,(mean/se if se>0 else np.nan),n,consistency


def cost_metrics(frame,dead_zone,threshold,neutral,fees,signal_method="score_threshold",return_type="simple"):
    if (neutral not in {"exclude","include_zero"} or threshold<0
            or signal_method not in {"score_threshold","class_direction"}):
        raise ValueError("Invalid signal configuration")
    trigger=threshold if signal_method=="score_threshold" else dead_zone
    signal=np.where(frame.score>trigger,1,np.where(frame.score < -trigger,-1,0))
    active=(signal!=0) if neutral=="exclude" else np.ones(len(frame),dtype=bool)
    quotes=np.isfinite(frame.spread_bps)&(frame.spread_bps>=0)
    eligible=active & quotes
    returns=frame.future_return
    if return_type=="log":
        returns=np.expm1(returns)
    gross=signal*returns*1e4
    cost=np.full(len(frame),np.nan)
    if fees:
        dates=pd.to_datetime(frame.date).dt.normalize()
        for schedule in fees:
            components=np.array([schedule[key] for key in COST_FIELDS],dtype=float)
            if np.any(~np.isfinite(components)) or np.any(components<0):
                raise ValueError("Fees and taxes must be nonnegative finite bps")
            covered=(dates>=pd.Timestamp(schedule["start"]))&(dates<=pd.Timestamp(schedule["end"]))
            if np.isfinite(cost[covered]).any():
                raise ValueError("Overlapping fee schedules")
            cost[covered]=frame.spread_bps[covered]+components.sum()
    if neutral=="include_zero":
        cost[signal==0]=0.
    count=int(eligible.sum())
    gross_mean=float(gross[eligible].mean()) if count else np.nan
    avg_cost=net=ratio=np.nan
    if count and np.isfinite(cost[eligible]).all():
        avg_cost=float(cost[eligible].mean())
        net=gross_mean-avg_cost
        if avg_cost>0:
            ratio=gross_mean/avg_cost
    return dict(gross_edge_bps=gross_mean,round_trip_cost_bps=avg_cost,edge_cost_ratio=ratio,
                net_edge_bps=net,trading_coverage=float(((signal!=0)&quotes).mean()) if len(frame) else np.nan,
                cost_eligible=count,fee_covered=int((eligible&np.isfinite(cost)).sum()),
                buy_signals=int((signal==1).sum()),sell_signals=int((signal==-1).sum()),
                neutral_signals=int((signal==0).sum()),n_samples=len(frame))
