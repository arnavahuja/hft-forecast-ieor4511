"""Single-factor diagnostics and shared out-of-sample result exports."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import calculate_h30s as base
import nbbo_standard as std


METRICS = (
    "balanced_accuracy", "random_baseline", "ba_above_random", "mean_ic", "ic_tstat",
    "ic_sign_consistency", "ic_valid_days", "ic_observations", "n_samples", "n_trading_days",
    "observed_classes", "eval_coverage", "raw_complete_current_feature_coverage", "gross_edge_bps", "round_trip_cost_bps", "net_edge_bps",
    "edge_cost_ratio", "trading_coverage", "cost_eligible", "fee_covered", "buy_signals", "sell_signals",
    "neutral_signals", "stocks_with_evaluable_cost", "stocks_gross_edge_above_cost","validation_mse",
)
META = ("dataset", "horizon_seconds", "stage", "model", "feature_set", "status")
ECONOMIC = (
    "gross_edge_bps", "round_trip_cost_bps", "net_edge_bps", "edge_cost_ratio",
    "trading_coverage", "n_samples", "cost_eligible", "fee_covered",
    "buy_signals", "sell_signals", "neutral_signals",
)


def pair_correlations(matrix, target, method, pooling, ticker):
    n_cols=matrix.shape[1]
    if not len(matrix):
        return np.full(n_cols,np.nan)

    def corr(x,y):
        if not len(x):
            return np.full(n_cols,np.nan)
        if method=="spearman":
            # Ranks are within the paired valid sample of each factor.
            valid=np.isfinite(x)
            ranks_y=pd.DataFrame(np.where(valid,y[:,None],np.nan)).rank().to_numpy()
            ranks_x=pd.DataFrame(x).rank().to_numpy()
            count=valid.sum(axis=0)
            dx=np.where(valid,ranks_x-base.div(np.nansum(ranks_x,axis=0),count),0)
            dy=np.where(valid,ranks_y-base.div(np.nansum(ranks_y,axis=0),count),0)
            return base.div(np.sum(dx*dy,axis=0),np.sqrt(np.sum(dx**2,axis=0)*np.sum(dy**2,axis=0)))
        _,r=base.session_moments(x.T,y)
        return r

    if pooling=="pooled":
        return corr(matrix,target)
    per_stock=np.stack([corr(matrix[ticker==s],target[ticker==s]) for s in np.unique(ticker)])
    good=np.isfinite(per_stock)
    return base.div(np.nansum(per_stock,axis=0),good.sum(axis=0))


def individual_factors(storage, inventory, spacing, evaluation, dest, cfg):
    names=[row["factor_name"] for row in inventory]
    present=[name for name in names if name in storage.columns]
    method,pooling=evaluation["ic_method"],evaluation["ic_pooling"]
    if method not in {"pearson","spearman"} or pooling not in {"pooled","stock_equal"}:
        raise ValueError("Invalid single-factor IC configuration")
    rows=[]
    for split,dates in storage.splits.items():
        daily=[]
        lows=np.full(len(present),np.inf)
        highs=np.full(len(present),-np.inf)
        count=np.zeros(len(present),dtype=np.int64)
        n_total=0
        for day in dates:
            p=storage.frame(day,present)
            p=std.sample(p[np.isfinite(p.future_return)],spacing,evaluation["anchor"])
            x=p[present].to_numpy(dtype=float)
            x=np.where(np.isfinite(x),x,np.nan)
            n_total+=len(x)
            if len(x):
                lows=np.minimum(lows,np.min(np.where(np.isfinite(x),x,np.inf),axis=0))
                highs=np.maximum(highs,np.max(np.where(np.isfinite(x),x,-np.inf),axis=0))
                count+=np.isfinite(x).sum(axis=0)
            ic=pair_correlations(x,p.future_return.to_numpy(),method,pooling,p.ticker.to_numpy())
            daily.append(ic)
        scores=np.vstack(daily)
        indexes={name:i for i,name in enumerate(present)}
        for info in inventory:
            name=info["factor_name"]
            i=indexes.get(name)
            valid=int(count[i]) if i is not None else 0
            source_status="raw_input_or_session_unavailable" if i is None else (
                "no_finite_values" if valid==0 else "constant" if lows[i]==highs[i] else "variable")
            d=scores[:,i] if i is not None else np.full(len(dates),np.nan)
            mean,t,ndays,consistency=std.summarize_daily_ic(d,evaluation["tstat"],evaluation["hac_lags"])
            rows.append(dict(info,dataset=cfg["name"],split=split,status=source_status,factor_ic=mean,ic_tstat=t,
                ic_sign_consistency=consistency,ic_valid_days=ndays,n_valid_samples=valid,
                n_eligible_labels=n_total,data_coverage=valid/n_total if n_total else np.nan))
        pd.DataFrame(scores,index=pd.Index(dates,name="date"),columns=present).to_csv(dest/f"factor_daily_ic_{split}.csv")
    pd.DataFrame(rows).to_csv(dest/"individual_factor_results.csv",index=False)


def evaluate(info, pred, eligibility, cfg, evaluation, dest, tag, universe):
    zone=evaluation["dead_zone"]
    scheme=evaluation["classification_scheme"]
    _,classes=std.direction(np.array([0.]),scheme,zone)
    ba,above,k=std.balanced(pred.future_return,pred.score,scheme,zone,
         evaluation["missing_class_policy"],evaluation.get("binary_neutral_prediction","abstain"))
    daily,mean,t,days=std.ic_summary(pred,evaluation["ic_method"],evaluation["ic_pooling"],
                                    evaluation["tstat"],evaluation["hac_lags"])
    daily.to_csv(dest/f"daily_ic_{tag}.csv",index=False)
    _,_,_,consistency=std.summarize_daily_ic(daily.ic,evaluation["tstat"],evaluation["hac_lags"])
    def costs(frame):
        return std.cost_metrics(frame,zone,evaluation["signal_threshold"],evaluation["neutral_signal"],
                                cfg.get("fee_schedule"),evaluation["signal_method"],cfg["return_type"])
    whole=costs(pred)
    stocks=[dict(info,scope="stock",ticker=ticker,**costs(group))
            for ticker,group in pred.groupby("ticker",sort=True)]
    sampled_stocks={r["ticker"] for r in stocks}
    stocks.extend(dict(info,scope="stock",ticker=ticker,status="no_test_samples",n_samples=0)
                  for ticker in sorted(set(universe)-sampled_stocks))
    covered=[r for r in stocks if np.isfinite(r.get("round_trip_cost_bps",np.nan))]
    profitable=sum(r["gross_edge_bps"]>r["round_trip_cost_bps"] for r in covered)
    available=len(pred)/eligibility if eligibility else np.nan
    counts=dict(stocks_with_evaluable_cost=len(covered),
                stocks_gross_edge_above_cost=profitable if covered else np.nan)
    stats=dict(info,**whole,**counts,balanced_accuracy=ba,random_baseline=1/len(classes),
               ba_above_random=above,mean_ic=mean,ic_tstat=t,ic_sign_consistency=consistency,
               ic_valid_days=days,ic_observations=int(daily.loc[daily.ic.notna(),"n_pairs"].sum()),
               n_trading_days=pred.date.nunique(),observed_classes=k,eval_coverage=available)
    return stats,[dict(info,scope="overall",ticker="",**whole,**counts),*stocks]


def export_comparisons(dest, comparisons, economics):
    table=pd.DataFrame(comparisons).reindex(columns=[*META,*METRICS])
    table.loc[table.stage=="ablation"].to_csv(dest/"feature_ablation_results.csv",index=False)
    table.loc[table.stage=="model_comparison"].to_csv(dest/"model_comparison_results.csv",index=False)
    requested=["dataset","horizon_seconds","stage","model","feature_set","ba_above_random",
               "mean_ic","ic_tstat","gross_edge_bps","round_trip_cost_bps","edge_cost_ratio",
               "n_samples","n_trading_days","status"]
    table[requested].to_csv(dest/"common_group_comparison.csv",index=False)
    ec_cols=[*META,"scope","ticker",*ECONOMIC,"stocks_with_evaluable_cost","stocks_gross_edge_above_cost"]
    pd.DataFrame(economics).reindex(columns=ec_cols).to_csv(dest/"economic_evaluation_results.csv",index=False)
