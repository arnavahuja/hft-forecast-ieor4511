"""Run audited 2024 US quote research with partitioned, restartable stages."""
import argparse
import hashlib
import json
import logging
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import duckdb
import numpy as np
import pandas as pd

import calculate_h30s as base
import h30s_models as models
import run_nbbo_comparison as source
import nbbo_standard as std
import us_backtest as backtest
import us_features as features
import us_metrics as metrics

HERE=Path(__file__).parent
FORMAL=models.MODEL_NAMES
BASELINES=("last_sign","obi_ridge")
KEY=["ticker","t_ns"]


def read(data_path,connection):
    return connection.execute("select * from read_parquet(?)",[str(data_path)]).df()


def write(frame,path,connection):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,suffix=".tmp",delete=False) as handle:
        tmp=Path(handle.name)
    connection.register("to_save",frame)
    try:
        connection.execute("copy to_save to ? (format parquet,compression zstd)",[str(tmp)])
        tmp.replace(path)
    finally:
        connection.unregister("to_save")
        tmp.unlink(missing_ok=True)


def fingerprints(config,files):
    build=hashlib.sha256(json.dumps(config,sort_keys=True).encode())
    for path in sorted(HERE.glob("*.py")):
        if path.name in {"calculate_h30s.py","extend_h30s_library.py","nbbo_standard.py","run_nbbo_comparison.py",
                         "h30s_catalog.py","h30s_models.py","h30s_results.py","candidate_design.py"} or path.name.startswith("us_"):
            build.update(path.read_bytes())
    for name in ("factor_reference.json","workbook_extensions.json"):
        build.update((HERE/name).read_bytes())
    for name in ("stock_list","symbol_map"):
        if name in config["dataset"]:
            build.update(Path(config["dataset"][name]).read_bytes())
    for p in files.values():
        stat=p.stat()
        build.update(f"{p.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return build.hexdigest()


def load_config(path):
    deployment=json.loads(path.read_text())
    protocol_path=path.parent/deployment["protocol_file"]
    if not protocol_path.is_file() and protocol_path.name==deployment["protocol_file"]:
        protocol_path=HERE/"us_configs"/deployment["protocol_file"]
    shared=json.loads(protocol_path.read_text())
    if shared["protocol_version"]!=deployment["protocol_version"]:
        raise ValueError("Deployment and study protocol versions disagree")

    def combine(common,local):
        merged=common.copy()
        for key,value in local.items():
            if key in common:
                if not isinstance(common[key],dict) or not isinstance(value,dict):
                    raise ValueError(f"Deployment must not override shared setting {key}")
                value=combine(common[key],value)
            merged[key]=value
        return merged

    return combine(shared,{k:v for k,v in deployment.items() if k not in {"protocol_version","protocol_file"}})


def validate_parameters(config):
    step=config["dataset"]["decision_step_seconds"]
    label=config["labels"]
    cut=config["evaluation"]
    bt=config["backtest"]
    horizon=config["horizon_seconds"]
    window=label["label_window_seconds"]
    latency=bt["latency_ms"]
    positive_int=(step,horizon,window,cut["spacing_seconds"],bt["holding_seconds"],
                  bt["liquidation_buffer_seconds"],config["models"]["tcn"]["sequence_length"],
                  config["sampling"]["max_tabular_rows"],bt["minimum_validation_round_trips"])
    if not config.get("protocol_version") or any(type(n) is not int or n<=0 for n in positive_int):
        raise ValueError("Set a protocol version and positive integer grids, horizons and limits")
    if step*base.NS!=base.STEP or config["sampling"]["training_step_seconds"]!=step:
        raise ValueError("Legacy window definitions require native feature bars and training at every bar")
    spacing=cut["spacing_seconds"]
    if spacing%step or spacing<horizon+window or horizon<window:
        raise ValueError("IC anchors must be aligned and separated by the full causal label interval")
    if label["label_method"]!="time_weighted" or label["return_type"]!="simple" or label["window_alignment"] not in {
        "left_open_right_closed","open"} or not np.isfinite(label["quote_max_age_seconds"]) or label["quote_max_age_seconds"]<=0:
        raise ValueError("Unsupported labels or quote age for the US economic pipeline")
    if cut["ic_method"]!="pearson" or cut["classification_scheme"]!="ternary" or not 0<=cut["hac_lag"]<cut["hac_min_valid_days"]:
        raise ValueError("The US exporter requires Pearson IC, three classes and an estimable HAC lag")
    if bt["allow_overnight"] or not 0<latency<step*1000 or bt["holding_seconds"]%step or bt["liquidation_buffer_seconds"]<step:
        raise ValueError("The simulated schedule must respect the decision grid and flatten before close")
    if any(not np.isfinite(x) or x<0 for x in (cut["dead_zone"],cut["gross_threshold_bps"],
             config["fees"]["additional_bps_per_side"])):
        raise ValueError("Invalid classification, signal or execution cost parameter")


def protocol(config,permit_full):
    validate_parameters(config)
    cfg={**config["dataset"],**config["labels"],"horizon_seconds":config["horizon_seconds"]}
    cfg.update(return_windows=config["features"]["return_windows_seconds"],
               behavior_windows=config["features"]["behavior_windows_seconds"],trade_windows=[])
    if cfg["schema"] not in {"wrds_nbbo","canonical"} or (cfg["schema"]=="canonical" and config["kind"]!="synthetic"):
        raise ValueError("The US research requires WRDS NBBO. Canonical inputs are reserved for synthetic tests.")
    if cfg["market_timezone"]!="America/New_York":
        raise ValueError("WRDS time_m must use exchange-local New York time")
    if not 0 < cfg["quote_timestamp_resolution_seconds"] <= config["backtest"]["latency_ms"]/1000:
        raise ValueError("Event timestamps must support the configured execution latency")
    dates=set(pd.bdate_range(cfg["start"],cfg["end"]).strftime("%Y-%m-%d"))-set(cfg["holidays"])
    if len(dates)>10 and not permit_full:
        raise ValueError("Use --allow-full-run only on the authorized GCP run")
    files=source.day_sources(cfg["quotes_dir"],cfg["quotes_glob"],cfg["start"],cfg["end"])
    if set(files)!=dates:
        raise ValueError(f"Unexpected data dates. Missing: {sorted(dates-set(files))}. Extra: {sorted(set(files)-dates)}")
    ids,maps=source.read_symbol_map(cfg)
    if len(ids)!=cfg["expected_stock_count"]:
        raise ValueError(f"Stock count mismatch: received {len(ids)}, expected {cfg['expected_stock_count']}")
    folds={}
    if config["kind"]=="formal" and len(config["folds"])!=config["formal_fold_count"]:
        raise ValueError("Formal fold count differs from the declared study protocol")
    previous_test_end=""
    previous_train=None
    for row in config["folds"]:
        periods=[row[key] for key in ("train","validation","test")]
        if not periods[0][0]<=periods[0][1]<periods[1][0]<=periods[1][1]<periods[2][0]<=periods[2][1]:
            raise ValueError("Dates must be chronological and disjoint")
        if previous_test_end>=periods[2][0]:
            raise ValueError("OOS ranges cannot overlap")
        by_split={k:[d for d in sorted(dates) if lo<=d<=hi] for k,(lo,hi) in zip(("train","validation","test"),periods)}
        if not all(by_split.values()) or row["id"] in folds:
            raise ValueError(f"Empty split or duplicate fold: {row['id']}")
        training=set(by_split["train"])
        if previous_train is not None and not previous_train < training:
            raise ValueError("Training days must expand strictly across folds")
        previous_train=training
        folds[row["id"]]=by_split
        previous_test_end=periods[2][1]
    return cfg,files,ids,maps,folds


def preprocess(con,cfg,files,ids,maps,config,cache):
    paths={}
    batch=config["resources"]["quote_batch_stocks"]
    items=list(ids.items())
    if batch<1:
        raise ValueError("Set quote_batch_stocks to a positive integer")
    stock_batches=[dict(items[i:i+batch]) for i in range(0,len(items),batch)]
    lag=round(config["backtest"]["latency_ms"]*1e6)
    age=round(cfg["quote_max_age_seconds"]*base.NS)
    for day,path in sorted(files.items()):
        folder=cache/day
        panel=folder/"features.parquet"
        execution=folder/"execution.parquet"
        marker=folder/"audit.csv"
        if not (panel.is_file() and execution.is_file() and marker.is_file()):
            audit,snapshots=[],[]
            def augment(stock,begin,close,grid,t,raw,valid,q,e,n,at):
                audit.append(features.quote_counts(stock,t,raw,valid,grid,age))
                execution_data=features.execution_quotes(stock,begin,close,grid,t,raw,valid,age,lag)
                snapshots.append(execution_data)
                result=features.additions(grid,q,e,n)
                result.update(spot_bid=q[0],spot_ask=q[1])
                return result
            frame,counts,_=source.make_day(con,path,None,day,cfg,ids,maps,quote_batches=stock_batches,augment=augment)
            if set(frame.ticker)!=set(ids.values()):
                raise ValueError(f"No usable RTH anchors for configured stocks: {day}")
            _,official=features.inventories(config["features"])
            columns=[r["feature_name"] for r in official]
            keep=[*models.ANCHORS,"spot_bid","spot_ask",*columns]
            frame=frame[keep].copy()
            for col in columns:
                frame[col]=frame[col].astype(np.float32)
            write(frame,panel,con)
            write(pd.concat(snapshots,ignore_index=True),execution,con)
            doc=pd.DataFrame(audit).assign(date=day)
            doc.to_csv(marker.with_suffix(".tmp"),index=False)
            marker.with_suffix(".tmp").replace(marker)
            logging.info("features %s anchors=%d events=%d",day,len(frame),doc.event_rows.sum())
        paths[day]=panel
    return paths


class Panels(models.DailyPanels):
    def stream(self,split,cols,sequence,spacing,anchor):
        for day in self.splits[split]:
            frame=self.frame(day,cols)
            horizon_end=frame.label_end_ns.to_numpy()
            # Each date uses exchange-local ns. Previous dates never share this frame.
            within=(horizon_end<=self.closes[day])
            finite=np.isfinite(frame.future_return.to_numpy())&within
            ready=models.sequence_ready(frame,sequence,self.step)
            sampled=np.zeros(len(frame),dtype=bool)
            sampled[std.sample(frame,spacing,anchor).index]=True
            yield day,frame,np.flatnonzero(finite&ready&sampled),int((finite&sampled).sum())


def append_predictions(con,storage,samples,method,fit,folder,split):
    folder=folder/split
    cols=list(dict.fromkeys([*samples.features,"spot_bid","spot_ask","f_logret_1"]))
    for day in storage.splits[split]:
        frame=storage.frame(day,cols)
        readiness=models.sequence_ready(frame,samples.sequence,storage.step)
        eligible=np.flatnonzero(readiness)
        dense=frame.iloc[eligible][[*models.ANCHORS,"spot_bid","spot_ask"]].copy()
        if method=="last_sign":
            lag=frame.f_logret_1.to_numpy()[eligible]
            # Rank/IC raw lag. Direction is its sign. No calibrated current return amplitude.
            dense["score"]=np.where(np.isfinite(lag),lag,0.)
            dense["coverage_last_sign"]=np.isfinite(lag)
        else:
            matrix=models.finite_matrix(frame,samples.features)
            dense["score"]=fit.predict(matrix,eligible) if len(eligible) else np.array([],dtype=float)
        if not np.isfinite(dense.score.to_numpy()).all():
            raise ValueError(f"Invalid predictions for {method} on {day}")
        dense["date"]=day
        write(dense,folder/f"{day}.parquet",con)


def fit_one(con,storage,config,name,columns,folder):
    marker=folder/"complete.json"
    if marker.exists() and all((folder/split/f"{day}.parquet").is_file()
        for split in ("validation","test") for day in storage.splits[split]):
        return json.loads(marker.read_text())
    folder.mkdir(parents=True,exist_ok=True)
    sampling=config["sampling"]
    samples=models.Samples(storage,columns,config["models"]["tcn"]["sequence_length"],storage.step,
                           sampling["training_step_seconds"],"session_open",sampling["max_tabular_rows"])
    if name=="last_sign":
        fit=None
        counts=sum(len(ix) for _,_,ix,_ in samples.days("train"))
        metadata=dict(model=name,features=columns,formal_features=columns,excluded_features={},
                      feature_mask_basis="fixed_rule",validation_mse=None,training_samples=counts,candidates=[])
        records=pd.DataFrame(dict(feature=columns,n_valid=None,n_train=counts,training_state="fixed_rule",included=True))
    else:
        estimator="ridge" if name=="obi_ridge" else name
        stats,counts,states=models.fold_feature_stats(samples)
        active=[column for column,state in zip(columns,states) if state=="active"]
        if not active:
            raise ValueError(f"No train-valid inputs for {folder}. Inspect feature coverage in the training fold.")
        samples=replace(samples,features=active)
        records=pd.DataFrame(dict(feature=columns,n_valid=counts.astype(int),n_train=stats[3],
                                  training_state=states,included=states=="active"))
        records.loc[records.included,"training_mean"]=stats[0]
        records.loc[records.included,"training_sd"]=stats[1]
        best=np.inf
        tried=[]
        for param in models.candidates(config,estimator,"model_comparison"):
            if estimator in {"elastic_net","lightgbm"}:
                param["compact_inputs"]=True
            if estimator=="tcn":
                param["record_training_loss"]=True
            candidate=models.ESTIMATORS[estimator]()
            candidate.fit(samples,param,stats)
            loss=models.validation_mse(candidate,samples)
            tried.append(dict(parameters=param,validation_mse=loss))
            if loss<best:
                fit,best,chosen=candidate,loss,param
        fit.save(folder/"model",active)
        excluded={column:state for column,state in zip(columns,states) if state!="active"}
        metadata=dict(model=name,features=active,formal_features=columns,excluded_features=excluded,
                      feature_mask_basis="eligible_training_rows",validation_mse=best,training_samples=stats[3],
                      parameters=chosen,candidates=tried)
        if name=="lightgbm":
            metadata["boosting_rounds"]=fit.model.best_iteration
    records.to_csv(folder/"training_feature_coverage.csv",index=False)
    for split in ("validation","test"):
        append_predictions(con,storage,samples,name,fit,folder,split)
    marker.with_suffix(".tmp").write_text(json.dumps(metadata,indent=2))
    marker.with_suffix(".tmp").replace(marker)
    logging.info("model_complete %s train_rows=%d features=%d",folder.relative_to(folder.parents[2]),metadata["training_samples"],len(samples.features))
    return metadata


def train(con,storage,config,official,folds,out,selection):
    groups={key:[r["feature_name"] for r in official if r["ablation_group"]<=key] for key in "ABCD"}
    plan={}
    if selection in {"all","ablation"}:
        plan.update({f"ridge_{g}":("ridge",cols) for g,cols in groups.items()})
    if selection in {"all","models"}:
        plan["ridge_D"]=("ridge",groups["D"])
        plan.update({name:(name,groups["D"]) for name in FORMAL[1:] if config["models"][name]["enabled"]})
        plan.update(last_sign=("last_sign",["f_logret_1"]),obi_ridge=("obi_ridge",["f_imbalance"]))
    if selection in FORMAL+BASELINES:
        tag="ridge_D" if selection=="ridge" else selection
        features_for_model={"last_sign":["f_logret_1"],"obi_ridge":["f_imbalance"]}
        plan[tag]=(selection,features_for_model.get(selection,groups["D"]))
    if not config["models"]["ridge"]["enabled"]:
        plan={tag:v for tag,v in plan.items() if v[0]!="ridge"}
    if selection in FORMAL and not config["models"][selection]["enabled"]:
        raise ValueError(f"{selection} disabled in configuration")
    for fold,split in folds.items():
        storage.splits=split
        for tag,(method,cols) in plan.items():
            fit_one(con,storage,config,method,cols,out/"folds"/fold/tag)


def run_backtest(con,config,folds,cache,out):
    settings=config["backtest"]
    fees=config["fees"]
    annual=settings["annual_trading_days"]
    daily_parts=[]
    trade_parts=[]
    chosen_rows=[]
    candidate_rows=[]
    complete_models=[name for name in ("ridge_D",*FORMAL[1:])
                     if all((out/"folds"/fold/name/"complete.json").is_file() for fold in folds)]
    for fold,split in folds.items():
        for name in complete_models:
            checkpoint=out/"folds"/fold/name
            for strategy in backtest.STRATEGIES:
                folder=out/"backtest_parts"/fold/name/strategy
                marker=folder/"threshold.json"
                if marker.is_file():
                    decision=json.loads(marker.read_text())
                else:
                    trials={limit:[] for limit in settings["thresholds_bps"][strategy]}
                    for day in split["validation"]:
                        q=read(cache/day/"execution.parquet",con)
                        p=read(checkpoint/"validation"/f"{day}.parquet",con)
                        for limit in trials:
                            result,_=backtest.day_metrics(day,q,p,name,strategy,limit,settings,fees,False)
                            trials[limit].append(result[result.ticker=="PORTFOLIO"])
                    decision=backtest.choose_threshold({k:pd.concat(v) for k,v in trials.items()},
                                                      settings["minimum_validation_round_trips"],annual)
                    folder.mkdir(parents=True,exist_ok=True)
                    temporary=marker.with_suffix(".tmp")
                    temporary.write_text(json.dumps(decision,allow_nan=False))
                    temporary.replace(marker)
                threshold=decision["threshold_bps"]
                key=dict(fold=fold,model=name,strategy=strategy)
                chosen_rows.append({**key,**{k:v for k,v in decision.items() if k!="trials"}})
                candidate_rows.extend({**key,**trial} for trial in decision["trials"])
                for day in split["test"]:
                    ds=folder/f"{day}_daily.parquet"
                    ts=folder/f"{day}_trades.parquet"
                    if not (ds.is_file() and ts.is_file()):
                        q=read(cache/day/"execution.parquet",con)
                        p=read(checkpoint/"test"/f"{day}.parquet",con)
                        rows,trades=backtest.day_metrics(day,q,p,name,strategy,threshold,settings,fees)
                        write(rows.assign(fold=fold).astype({"threshold_bps":"float64"}),ds,con)
                        orders=trades.assign(fold=fold,model=name,strategy=strategy,date=day)
                        text_columns=["ticker","reason","fold","model","strategy","date"]
                        write(orders.astype(dict.fromkeys(text_columns,"string")),ts,con)
                    daily_parts.append(ds)
                    trade_parts.append(ts)
    if not daily_parts:
        raise ValueError("No trained formal model checkpoints for backtest")
    pd.DataFrame(chosen_rows).to_csv(out/"validation_thresholds.csv",index=False)
    pd.DataFrame(candidate_rows).to_csv(out/"validation_threshold_candidates.csv",index=False)
    metrics.merge_parquet(con,daily_parts,out/"backtest_daily_pnl.parquet")
    metrics.merge_parquet(con,trade_parts,out/"backtest_trades.parquet")
    daily=read(out/"backtest_daily_pnl.parquet",con)
    daily["month"]=daily.date.str[:7]
    rows=[]
    for scope,data,extra in (("portfolio",daily[daily.ticker=="PORTFOLIO"],[]),
                            ("stock",daily[daily.ticker!="PORTFOLIO"],["ticker"]),
                            ("month",daily[daily.ticker=="PORTFOLIO"],["month"]),
                            ("fold",daily[daily.ticker=="PORTFOLIO"],["fold"])):
        keys=["model","strategy",*extra]
        for groups,frame in data.groupby(keys):
            selected=frame.threshold_bps.notna()
            status="TRADE" if selected.all() else "NO_TRADE" if not selected.any() else "MIXED_BY_FOLD"
            rows.append(dict(scope=scope,selection=status,**dict(zip(keys,groups)),**backtest.summarize(frame,annual)))
    pd.DataFrame(rows).to_csv(out/"backtest_results.csv",index=False)


def run(config,cache_root,out,phase,allow_full=False):
    out.mkdir(parents=True,exist_ok=True)
    cfg,files,ids,maps,folds=protocol(config,allow_full)
    version=fingerprints(config,files)
    manifest=out/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["fingerprint"]!=version:
        raise ValueError("Output directory belongs to a different config, data version or source")
    cache=cache_root/version
    manifest.write_text(json.dumps(dict(fingerprint=version,kind=config["kind"],files=len(files),
        stocks=list(ids.values()),calendar=cfg["market_timezone"],folds=folds,configuration=config),indent=2))
    con_cfg={"threads":config["threads"],"preserve_insertion_order":True,
             "memory_limit":config["resources"]["duckdb_memory_limit"]}
    with closing(duckdb.connect(config=con_cfg)) as con:
        audit,official=features.inventories(config["features"])
        audit_path=out/"FACTOR_AUDIT.csv"
        if phase in {"all","single-factor"} or not audit_path.exists():
            pd.DataFrame(audit).to_csv(audit_path,index=False)
        pd.DataFrame(official).to_csv(out/"FEATURES.csv",index=False)
        paths=preprocess(con,cfg,files,ids,maps,config,cache)
        pd.concat([pd.read_csv(p.parent/"audit.csv") for p in paths.values()]).to_csv(out/"quote_audit.csv",index=False)
        storage=Panels(con,paths,{},cfg["decision_step_seconds"])
        storage.closes={day:source.sessions(cfg,day)[-1][1] for day in files}
        if phase in {"all","single-factor"}:
            metrics.single_factors(storage,official,folds,out,config)
        if phase in {"all","ablation","models",*FORMAL,*BASELINES}:
            train(con,storage,config,official,folds,out,phase)
        if phase in {"all","evaluate","ablation","models",*FORMAL,*BASELINES}:
            metrics.compare(con,folds,out,config)
        if phase in {"all","backtest"}:
            run_backtest(con,config,folds,cache,out)
    logging.info("phase_complete %s %s",phase,out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--phase",choices=("all","prepare","single-factor","ablation","models","evaluate","backtest",*FORMAL,*BASELINES),default="all")
    parser.add_argument("--allow-full-run",action="store_true")
    args=parser.parse_args()
    class JsonLog(logging.Formatter):
        def format(self,record):
            return json.dumps(dict(timestamp=self.formatTime(record),level=record.levelname,event=record.getMessage()))
    handler=logging.StreamHandler()
    handler.setFormatter(JsonLog())
    logging.basicConfig(level=logging.INFO,handlers=[handler])
    run(load_config(args.config),args.cache,args.output,args.phase,args.allow_full_run)


if __name__=="__main__":
    main()
