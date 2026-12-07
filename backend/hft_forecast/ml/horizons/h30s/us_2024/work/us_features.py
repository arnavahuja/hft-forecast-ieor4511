"""US-only factor inventory, causal extensions and execution quote sampling."""
import numpy as np
import pandas as pd

import calculate_h30s as base
import h30s_catalog as legacy
import extend_h30s_library as extension
import nbbo_standard as std

C_EXT = {
    "f_norm_ofi_from_open": ("Sum of valid snapshot OFI / mean paired displayed depth since open","Since open","dimensionless"),
    "f_rv_1800s": ("sqrt(sum of squared 5-second log midpoint returns)","1800 s","log return"),
    "f_imbalance_mean_1800s": ("Mean ((Qb−Qa)/(Qb+Qa))","1800 s","dimensionless"),
    "f_spread_mean_1800s": ("Mean ((Ask−Bid)/Mid)","1800 s","fraction"),
    "f_quote_intensity_900s": ("Sum of valid quote updates / 900","900 s","updates/second"),
}
D_EXT = {
    "f_directional_flow_consensus_300s": ("Mean(sign(snapshot OFI / current displayed depth))","300 s","dimensionless"),
    "f_same_price_depletion_skew_120s": ("Mean(ask fractional depletion − bid fractional depletion at unchanged same-side prices)","120 s","fraction"),
    "f_same_price_depletion_skew_600s": ("Mean(ask fractional depletion − bid fractional depletion at unchanged same-side prices)","600 s","fraction"),
}

def inventories(cfg):
    stock_fields=legacy.SIZES
    audit=[]
    old=legacy.inventory(cfg["return_windows_seconds"],cfg["behavior_windows_seconds"],legacy.TRADE_WINDOWS)
    for row in old:
        name=row["factor_name"]
        origin=row["origin"]
        family=row["family"]
        supported=True
        note="Supported by archived feature code and SIP quote fields."
        group={"original":"A","historical_return":"B","historical_behavior":"C","trade_direction":"D"}[family]
        if row["applicable_dataset"]==legacy.TRADE_DATA:
            supported=False
            note="Individual executions, trade prices, quantities and aggressor data are absent."
        elif name=="f_logret_from_session_open":
            supported=False
            note="Identical to market-open return in a regular US single session."
        elif origin=="prior_unpublished_candidate":
            note="Previously implemented and intentionally outside the original 42-model baseline."
        elif name=="f_side_freshness_imbalance":
            note="Retained as observed SIP state-change freshness. The formula uses quote price, size or setter transitions and does not require independent side timestamps."
        elif name=="f_imbalance_rank_migration":
            note="Requires at least 24 other valid issuers and matched endpoints. AAPL/MSFT smoke is insufficient."
        elif name=="f_is_stale":
            note="Legacy empty-bar flag. Often constant after the strict decision freshness filter. Keep when structurally observable and audit each training fold."
        status="excluded" if not supported else ("research_only" if origin=="prior_unpublished_candidate" else "retained")
        unit=("bps" if name.endswith("_bps") else "ticks" if name.endswith("_ticks") else
              "seconds" if name=="f_seconds_since_open" else "quote-size lots" if name in {"f_ofi_from_open","f_ofi_600s"} else
              "updates/second" if "quote_intensity" in name else "log return" if "logret" in name or name.startswith(("f_rv_","f_vol_")) else
              "fraction" if "spread_mean" in name else "indicator" if name=="f_is_stale" else "dimensionless")
        audit.append(dict(feature_name=name,feature_family=family,origin=origin,formula=row["formula"],
             definition=row["economic_intuition"],economic_intuition=row["economic_intuition"],lookback=row["lookback"],
             required_raw_fields=row["required_raw_fields"],unit=unit,ablation_group=group if status=="retained" else "",
             data_availability="quote-supported" if supported else "unavailable or redundant",
             model_eligibility=status=="retained",status=status,audit_reason=note))
    intuition=["Depth-adjusted cumulative book pressure.","Long-run intraday price variability.","Persistent displayed demand versus supply.",
               "Long-run liquidity conditions.","Persistent quote activity.","Persistent directional book pressure.",
               "Persistent same-price displayed-depth loss on the offer relative to the bid.",
               "Persistent same-price displayed-depth loss on the offer relative to the bid."]
    for i,(name,(formula,window,unit)) in enumerate({**C_EXT,**D_EXT}.items()):
        audit.append(dict(feature_name=name,feature_family="historical_behavior" if name in C_EXT else "quote_dynamics",
             origin="new_window_extension",formula=formula,definition=formula,economic_intuition=intuition[i],
             lookback=window,required_raw_fields=stock_fields,unit=unit,
             ablation_group="C" if name in C_EXT else "D",data_availability="quote-supported",
             model_eligibility=True,status="retained",audit_reason="Causal extension of an existing quote definition."))
    archived={r["feature_name"] for r in audit}
    for _,name,formula,window,idea,_ in extension.CATALOG.values():
        name="f_"+name
        if name in archived:
            continue
        audit.append(dict(feature_name=name,feature_family="historical_candidate",origin="unimplemented_prior_proposal",
             formula=formula,definition=idea,economic_intuition=idea,lookback=window,required_raw_fields="See candidate_design.py",
             unit="proposal",ablation_group="",data_availability="not established",model_eligibility=False,status="excluded",
             audit_reason="Previously documented proposal. No production implementation or formal inclusion."))
    return audit,[row for row in audit if row["model_eligibility"]]

def additions(grid,q,e,n):
    bid,ask,qb,qa=q
    depth=(qb+qa)/2
    paired=np.isfinite(e)&np.isfinite(depth)
    cumulative=base.div(np.cumsum(np.where(paired,e,0)),
                        base.div(np.cumsum(np.where(paired,depth,0)),np.cumsum(paired)))
    cumulative[~paired]=np.nan
    mid=(bid+ask)/2
    r=np.r_[np.nan,np.diff(np.log(mid))]
    ofi=base.div(e,depth)
    def depletion(price,size):
        prev,prior=base.lag(price,1),base.lag(size,1)
        delta=base.div(prior-size,prior)
        return np.where(np.isfinite(price+prev+delta),np.where(price==prev,np.maximum(delta,0),0),np.nan)
    skew=depletion(ask,qa)-depletion(bid,qb)
    def sums(values,seconds):
        return std.aggregate(grid,values,grid,seconds*base.NS,full=True)
    def mean(values,seconds):
        s,k=sums(values,seconds)
        return base.div(s,k)
    return {
        "f_norm_ofi_from_open":cumulative,
        "f_rv_1800s":np.sqrt(sums(r*r,1800)[0]),
        "f_imbalance_mean_1800s":mean(base.div(qb-qa,qb+qa),1800),
        "f_spread_mean_1800s":mean(base.div(ask-bid,mid),1800),
        "f_quote_intensity_900s":np.where(grid>=900*base.NS,sums(n,900)[0]/900,np.nan),
        "f_directional_flow_consensus_300s":mean(np.sign(ofi),300),
        "f_same_price_depletion_skew_120s":mean(skew,120),
        "f_same_price_depletion_skew_600s":mean(skew,600),
    }

def execution_quotes(stock,begin,close,grid,t,raw,valid,max_age,lag):
    anchors=np.r_[0,grid]
    offsets=anchors+lag
    ix=np.searchsorted(t,offsets,"right")-1
    j=ix.clip(min=0)
    ok=(ix>=0)&(offsets+begin<close)&(offsets-t[j]<=max_age)&valid[j]
    if len(raw)>6:
        ok&=raw[6][j]
    data={"ticker":stock,"t_ns":anchors+begin,"fill_ns":offsets+begin,"session_close_ns":close,
          "quote_ns":np.where(ix>=0,t[j]+begin,-1),"execution_ok":ok}
    data.update({key:np.where(ok,value[j],np.nan)
                 for key,value in zip(("bid","ask","bid_lots","ask_lots"),raw[:4])})
    return pd.DataFrame(data)

def quote_counts(stock,t,raw,valid,grid,max_age):
    bid,ask,bq,aq,bv,av=raw[:6]
    j=np.searchsorted(t,grid,"right")-1
    observed=(j>=0)&(grid-t[j.clip(min=0)]<=max_age)&valid[j.clip(min=0)]
    repeats=np.logical_and.reduce([a[1:]==a[:-1] for a in raw])
    return dict(ticker=stock,event_rows=len(t),eligible_execution_condition_events=int(raw[6].sum()) if len(raw)>6 else None,same_timestamp_pairs=int((np.diff(t)==0).sum()),
                unchanged_quote_state_pairs=int(repeats.sum()),invalid=int((~valid).sum()),
                crossed=int(((bid>ask)&(ask>0)).sum()),locked=int(((bid==ask)&valid).sum()),
                nonpositive_or_missing=int(((bid<=0)|(ask<=0)|(bq<=0)|(aq<=0)).sum()),
                known_two_setters=int(((bv>0)&(av>0)).sum()),decisions=len(grid),
                decision_quote_unavailable=int((~observed).sum()))
