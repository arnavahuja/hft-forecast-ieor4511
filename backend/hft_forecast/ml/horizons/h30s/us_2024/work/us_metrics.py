"""Fixed-grid US single-factor, predictive and common comparison results."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

import calculate_h30s as base
import h30s_results as legacy_metrics
import nbbo_standard as std
import us_backtest as backtest

CLASSES=("down","neutral","up")

def merge_parquet(con,files,dest,*,tags=False):
    computed = (""",regexp_extract(filename, 'folds/([^/]+)/([^/]+)/test/',1) as fold,
        regexp_extract(filename, 'folds/([^/]+)/([^/]+)/test/',2) as model""" if tags else "")
    projection="* exclude(filename)" if tags else "*"
    with NamedTemporaryFile(dir=dest.parent,suffix=".tmp",delete=False) as f:
        tmp=Path(f.name)
    try:
        con.execute(f"copy (select {projection}{computed} from read_parquet(?,union_by_name=true,filename={str(tags).lower()})) "
                    "to ? (format parquet,compression zstd)",[[str(x) for x in files],str(tmp)])
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def ic_statistics(daily,n_min,lag):
    values=np.asarray(daily,dtype=float)
    good=values[np.isfinite(values)]
    mean,ordinary,n,_=std.summarize_daily_ic(values,"ordinary",0)
    _,hac,_,_=std.summarize_daily_ic(values,"hac",lag) if n>=n_min else (None,np.nan,n,None)
    sd=good.std(ddof=1) if n>1 else np.nan
    return dict(mean_daily_ic=mean,ordinary_ic_tstat=ordinary,ic_hac_tstat=hac,
                valid_ic_days=n,icir=mean/sd if sd>0 else np.nan,
                positive_ic_ratio=float((good>0).mean()) if n else np.nan)


def factor_day(group,columns,minimum):
    y=group.future_return.to_numpy()
    x=group[columns].to_numpy(dtype=float)
    counts=np.isfinite(x).sum(axis=0)
    names=group.ticker.to_numpy()
    values=[legacy_metrics.pair_correlations(x,y,method,"pooled",names)
            for method in ("pearson","spearman")]
    return counts,*[np.where(counts>=minimum,v,np.nan) for v in values]


class FactorCorrelation:
    def __init__(self,n):
        self.pairs,self.sums,self.squares,self.products=np.zeros((4,n,n))
    def add(self,values):
        present=np.isfinite(values).astype(float)
        v=np.where(present,values,0.)
        self.pairs+=present.T@present
        self.sums+=v.T@present
        self.squares+=(v*v).T@present
        self.products+=v.T@v
    def finish(self):
        s=self.sums
        cross=self.products-base.div(s*s.T,self.pairs)
        variance=np.maximum(self.squares-base.div(s*s,self.pairs),0)
        return np.clip(base.div(cross,np.sqrt(variance*variance.T)),-1,1)


def single_factors(storage,official,folds,out,config):
    columns=[r["feature_name"] for r in official]
    cut=config["evaluation"]
    min_n=cut["min_stock_day_pairs"]
    oos={day:fold for fold,sp in folds.items() for day in sp["test"]}
    accumulator=FactorCorrelation(len(columns))
    count=np.zeros(len(columns),dtype=np.int64)
    lows=np.full(len(columns),np.inf)
    highs=np.full(len(columns),-np.inf)
    rows=[]
    eligible=0
    for day,fold in sorted(oos.items()):
        frame=storage.frame(day,columns)
        frame=std.sample(frame[np.isfinite(frame.future_return)&(frame.label_end_ns<=storage.closes[day])],
                         cut["spacing_seconds"],"session_open")
        values=frame[columns].to_numpy(dtype=float)
        eligible+=len(frame)
        accumulator.add(values)
        if len(frame):
            lows=np.minimum(lows,np.min(np.where(np.isfinite(values),values,np.inf),axis=0))
            highs=np.maximum(highs,np.max(np.where(np.isfinite(values),values,-np.inf),axis=0))
        for ticker,stock in frame.groupby("ticker"):
            n,p,s=factor_day(stock,columns,min_n)
            count+=n
            rows.append(pd.DataFrame(dict(date=day,fold=fold,ticker=ticker,feature_name=columns,
                                          n_pairs=n,valid_label_count=len(stock),pearson_ic=p,spearman_ic=s)))
    if not rows:
        raise ValueError("No eligible OOS labels for single-factor results")
    pairs=pd.concat(rows,ignore_index=True)
    pairs["month"]=pairs.date.str[:7]
    daily=pairs.groupby(["date","feature_name"],as_index=False)[["pearson_ic","spearman_ic"]].mean()
    factor_info={item["feature_name"]:item for item in official}
    result=[]
    for feature,group in daily.groupby("feature_name"):
        info=factor_info[feature]
        result.append(dict(info,**ic_statistics(group.pearson_ic,cut["hac_min_valid_days"],cut["hac_lag"]),
                           mean_daily_spearman=group.spearman_ic.mean()))
    report=pd.DataFrame(result).set_index("feature_name").reindex(columns).reset_index()
    report["eligible_rows"]=eligible
    report["valid_pairs"]=count
    report["factor_coverage"]=count/eligible
    report["oos_data_state"]=np.where(count==0,"all_missing",np.where(lows==highs,"constant","variable"))
    report.to_csv(out/"single_factor_results.csv",index=False)
    report[["feature_name","feature_family","lookback","mean_daily_ic","mean_daily_spearman","factor_coverage"]].to_csv(
        out/"factor_window_comparison.csv",index=False)
    pairs.to_csv(out/"single_factor_stock_daily.csv",index=False)
    daily.to_csv(out/"single_factor_daily.csv",index=False)
    stock=pairs.groupby(["ticker","feature_name"],as_index=False).agg(
        pearson_ic=("pearson_ic","mean"),spearman_ic=("spearman_ic","mean"),n_pairs=("n_pairs","sum"),
        valid_days=("pearson_ic","count"))
    stock.to_csv(out/"single_factor_by_stock.csv",index=False)
    daily["month"]=daily.date.str[:7]
    monthly=daily.groupby(["month","feature_name"],as_index=False).agg(
        pearson_ic=("pearson_ic","mean"),spearman_ic=("spearman_ic","mean"),valid_days=("pearson_ic","count"))
    monthly.to_csv(out/"single_factor_by_month.csv",index=False)
    pd.DataFrame(accumulator.finish(),index=columns,columns=columns).to_csv(out/"factor_correlation.csv")
    audit=pd.read_csv(out/"FACTOR_AUDIT.csv")
    audit.merge(report[["feature_name","factor_coverage","valid_pairs","oos_data_state"]],
                on="feature_name",how="left").to_csv(out/"FACTOR_AUDIT.csv",index=False)


def model_day(frame,name,cut,fees,shares):
    score,y=frame.score.to_numpy(),frame.future_return.to_numpy()
    counts=np.zeros((3,3),dtype=np.int64)
    a=std.direction(y,cut["classification_scheme"],cut["dead_zone"])[0]
    p=np.sign(score).astype(int) if name=="last_sign" else std.direction(score,cut["classification_scheme"],cut["dead_zone"])[0]
    np.add.at(counts,(a+1,p+1),1)
    ic=np.nan
    if len(y)>=cut["min_stock_day_pairs"] and np.ptp(score)>0 and np.ptp(y)>0:
        ic=float(np.corrcoef(score,y)[0,1])
    signals=(abs(score)>cut["gross_threshold_bps"]/1e4) if name!="last_sign" else np.zeros(len(score),dtype=bool)
    thresholded_score=score[signals]
    gross=float(np.sum(np.sign(thresholded_score)*y[signals])*1e4)
    bid=frame.spot_bid.to_numpy()[signals]
    ask=frame.spot_ask.to_numpy()[signals]
    costs=sum(backtest.estimate_cost(frame.date.iloc[0],b,a,shares,fees) for b,a in zip(bid,ask))
    quoted_spread=float(np.sum((ask-bid)/((ask+bid)/2)*backtest.BPS))
    row=dict(pearson_ic=ic,n_samples=len(y),gross_sum=gross,estimated_cost_sum=costs,
             quoted_spread_sum=quoted_spread,active_signals=int(signals.sum()),
             squared_error=float(np.sum((score-y)**2)) if name!="last_sign" else np.nan,
             pred_sum=float(score.sum()),pred_sum_sq=float((score**2).sum()),
             pred_min=float(score.min()),pred_max=float(score.max()))
    row.update({f"cm_{i}{j}":int(counts[i,j]) for i in range(3) for j in range(3)})
    return row


def aggregate_models(frame,cut,name):
    days=frame.groupby("date").pearson_ic.mean()
    df=ic_statistics(days,cut["hac_min_valid_days"],cut["hac_lag"])
    counts=frame[[f"cm_{i}{j}" for i in range(3) for j in range(3)]].sum().to_numpy().reshape(3,3)
    recall=base.div(counts.diagonal(),counts.sum(axis=1))
    ba=np.mean(recall)
    n=int(frame.n_samples.sum())
    trades=int(frame.active_signals.sum())
    gross=backtest.ratio(frame.gross_sum.sum(),trades)
    cost=backtest.ratio(frame.estimated_cost_sum.sum(),trades)
    mean=frame.pred_sum.sum()/n
    dfs=dict(df,balanced_accuracy=ba,ba_above_random_pp=100*(ba-1/3),random_baseline=1/3,
             gross_edge_bps=gross,quoted_spread_bps=backtest.ratio(frame.quoted_spread_sum.sum(),trades),
             estimated_round_trip_cost_bps=cost,estimated_net_edge_bps=gross-cost,
             gross_edge_over_estimated_round_trip_cost=gross/cost if cost>0 else np.nan,signal_coverage=trades/n if name!="last_sign" else np.nan,
             active_signal_count=trades if name!="last_sign" else np.nan,oos_sample_count=n,
             number_of_stocks=frame.ticker.nunique(),first_test_date=frame.date.min(),last_test_date=frame.date.max(),
             test_days=frame.date.nunique(),prediction_mean=mean,prediction_std=np.sqrt(max(0.,frame.pred_sum_sq.sum()/n-mean**2)),
             prediction_min=frame.pred_min.min(),prediction_max=frame.pred_max.max(),
             return_mse=frame.squared_error.sum()/n if name!="last_sign" else np.nan)
    for i,cls in enumerate(CLASSES):
        dfs[f"recall_{cls}"]=recall[i]
        dfs[f"actual_share_{cls}"]=counts[i,:].sum()/n
        dfs[f"predicted_share_{cls}"]=counts[:,i].sum()/n
        for j,c in enumerate(CLASSES):
            dfs[f"actual_{cls}_predicted_{c}"]=int(counts[i,j])
    dfs["missing_actual_classes"]=",".join(cls for i,cls in enumerate(CLASSES) if counts[i,:].sum()==0)
    return dfs


def compare(con,folds,out,config):
    rows=[]
    checkpoints={}
    masks=[]
    for fold in folds:
        for path in sorted((out/"folds"/fold).glob("*/complete.json")):
            tag=path.parent.name
            info=json.loads(path.read_text())
            checkpoints[fold,tag]=info
            coverage=pd.read_csv(path.parent/"training_feature_coverage.csv")
            masks.extend(coverage.assign(fold=fold,model=tag).to_dict("records"))
    pd.DataFrame(masks).to_csv(out/"fold_feature_masks.csv",index=False)
    complete={tag for _,tag in checkpoints if all((fold,tag) in checkpoints for fold in folds)}
    reference={}
    paths=[]
    cut=config["evaluation"]
    for fold,split in folds.items():
        root=out/"folds"/fold
        for path in sorted(root.glob("*/complete.json")):
            tag=path.parent.name
            if tag not in complete:
                continue
            for day in split["test"]:
                file=path.parent/"test"/f"{day}.parquet"
                if tag not in {"ridge_A","ridge_B","ridge_C"}:
                    paths.append(file)
                frame=con.execute("select * from read_parquet(?) order by ticker,t_ns",[str(file)]).df()
                frame=std.sample(frame[np.isfinite(frame.future_return)],cut["spacing_seconds"],"session_open")
                signature=pd.util.hash_pandas_object(frame[["ticker","t_ns","future_return"]],index=False).to_numpy().tobytes()
                # Keep a fixed-length hash per date, not the sample matrix.
                from hashlib import sha256
                signature=sha256(signature).hexdigest()
                if reference.setdefault((fold,day),signature)!=signature:
                    raise ValueError(f"Nonmatching common OOS anchors: {fold} {day} {tag}")
                for ticker,group in frame.groupby("ticker"):
                    rows.append(dict(fold=fold,date=day,model=tag,ticker=ticker,
                                     **model_day(group,tag,cut,config["fees"],config["backtest"]["shares_per_position"])))
    if not rows:
        raise ValueError("No fitted checkpoints with OOS predictions")
    table=pd.DataFrame(rows)
    table["month"]=table.date.str[:7]
    table.to_csv(out/"stock_day_model_metrics.csv",index=False)
    summary=[]
    for tag,frame in table.groupby("model"):
        counts=[len(checkpoints[fold,tag]["features"]) for fold in folds]
        summary.append(dict(model=tag,market="US",number_of_features=counts[0] if min(counts)==max(counts) else None,
                            min_effective_features=min(counts),max_effective_features=max(counts),
                            formal_number_of_features=len(checkpoints[next(iter(folds)),tag]["formal_features"]),
                            horizon_seconds=config["horizon_seconds"],
                            bar_seconds=config["dataset"]["decision_step_seconds"],averaging_window_seconds=config["labels"]["label_window_seconds"],
                            **aggregate_models(frame,cut,tag)))
    report=pd.DataFrame(summary)
    ablation=report[report.model.str.match(r"ridge_[ABCD]$")].copy()
    ablation["ablation_group"]=ablation.model.str[-1]
    ablation.to_csv(out/"ablation_results.csv",index=False)
    comparison=report[~report.model.isin(["ridge_A","ridge_B","ridge_C"])]
    comparison.to_csv(out/"model_comparison.csv",index=False)
    comparison.to_csv(out/"common_group_comparison.csv",index=False)
    for key,name in (("fold","fold_results.csv"),("month","monthly_results.csv"),("ticker","per_stock_results.csv")):
        records=[dict(model=tag,**{key:v},**aggregate_models(section,cut,tag))
                 for (tag,v),section in table.groupby(["model",key])]
        if key=="fold":
            for record in records:
                info=checkpoints[record["fold"],record["model"]]
                record.update(number_of_features=len(info["features"]),formal_number_of_features=len(info["formal_features"]))
        pd.DataFrame(records).to_csv(out/name,index=False)
    if paths:
        merge_parquet(con,paths,out/"oos_predictions.parquet",tags=True)
