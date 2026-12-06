"""Configurable prediction and ablation entry point for this checkout's NBBO factors."""
import argparse
import csv
import hashlib
import json
import re
from contextlib import closing
from uuid import uuid4
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import calculate_h30s as base
import extend_h30s_library as ext
import nbbo_standard as std
import h30s_catalog as catalog
import h30s_models as models
import h30s_results as results
from nbbo_standard import NS

HERE=Path(__file__).resolve().parent
DATE_RE=re.compile(r"(20\d{6})")


def clock(s):
    h,m,sec=map(int,s.split(":"))
    if not (0<=h<24 and 0<=m<60 and 0<=sec<60):
        raise ValueError(f"Invalid local wall clock {s}")
    return (h*3600+m*60+sec)*NS


def sessions(cfg,day):
    items=cfg.get("session_overrides",{}).get(day,cfg["sessions"])
    pairs=[(clock(lo),clock(hi)) for lo,hi in items]
    if (not pairs or any(b<=a or (b-a)%base.STEP or a%base.STEP for a,b in pairs)
            or any(p[1]>q[0] for p,q in zip(pairs,pairs[1:]))):
        raise ValueError(f"Invalid session schedule for {day}")
    return pairs


def day_sources(directory, pattern, start,end):
    files={}
    for p in sorted(Path(directory).glob(pattern)):
        match=DATE_RE.search(p.stem)
        if not match:
            raise ValueError(f"Expected YYYYMMDD in filename {p}")
        day=pd.to_datetime(match[1],format="%Y%m%d").strftime("%Y-%m-%d")
        if start<=day<=end:
            if day in files:
                raise ValueError(f"Unexpected duplicate daily partition {day}")
            files[day]=p
    return files


def read_symbol_map(cfg):
    maps=defaultdict(dict)
    if cfg["schema"]=="wrds_nbbo":
        with Path(cfg["symbol_map"]).open(newline="") as stream:
            for row in csv.DictReader(stream):
                key=(row["sym_root"],row["sym_suffix"])
                permno=int(row["permno"])
                if key in maps[row["date"]]:
                    raise ValueError(f"Duplicate quote symbol in mapping: {row}")
                maps[row["date"]][key]=permno
        with Path(cfg["stock_list"]).open(newline="") as stream:
            rank=list(csv.DictReader(stream))
        ids={int(x["permno"]):x["ticker"] for x in rank}
    elif cfg["schema"]=="canonical":
        symbols=cfg["stocks"]
        ids={i:s for i,s in enumerate(symbols,1)}
    else:
        raise ValueError("Expected wrds_nbbo or canonical schema")
    requested=set(cfg.get("stocks",ids.values()))
    if not requested or not requested<=set(ids.values()):
        raise ValueError(f"Stocks missing from configured source: {requested-set(ids.values())}")
    return {k:v for k,v in ids.items() if v in requested},maps


def quote_data(conn,path,day,cfg,ids,maps):
    if cfg["schema"]=="wrds_nbbo":
        mapping={key:i for key,i in maps[day].items() if i in ids}
        if set(mapping.values())!=set(ids):
            raise ValueError(f"Missing WRDS quote mapping on {day}")
        cases=" ".join(f"WHEN ({base.literal(r)},{base.literal(s)}) THEN {i}" for (r,s),i in mapping.items())
        firm=""
        if "execution_quote_conditions" in cfg:
            allowed=",".join(base.literal(v) for v in cfg["execution_quote_conditions"])
            firm=f""", coalesce(trim(nbbo_qu_cond) in ({allowed})
                       and trim(best_ask_qu_cond) in ({allowed})
                       and coalesce(trim(qu_cancel),'')=''
                       and coalesce(trim(luld_nbbo_indicator),'') in ('','A'),false) executable"""
        query=f"""select CASE (trim(sym_root),coalesce(trim(sym_suffix),'')) {cases} ELSE -1 END id,
        epoch_us(time_m)*1000+coalesce(time_m_nano,0) t,
        coalesce(qu_seqnum,0) seq, coalesce(best_bid,0)::double bid,
        coalesce(best_ask,0)::double ask, coalesce(best_bidsiz,0)::double qb, coalesce(best_asksiz,0)::double qa,
        case when length(trim(best_bidex))=1 then ascii(trim(best_bidex)) else -1 end vb,
        case when length(trim(best_askex))=1 then ascii(trim(best_askex)) else -1 end va{firm}
        from read_parquet(?) where time_m is not null and coalesce(time_m_nano,0) between 0 and 999"""
    else:
        cases=" ".join(f"WHEN {base.literal(name)} THEN {iso}" for iso,name in ids.items())
        schema={c[0] for c in conn.execute("describe select * from read_parquet(?)",[str(path)]).fetchall()}
        required={"ticker","time_ns","seq","bid","ask","bid_size","ask_size","date"}
        if missing:=required-schema:
            raise ValueError(f"Canonical L2 quote file missing {sorted(missing)}")
        venues=[f"case when length(trim({c}))=1 then ascii(trim({c})) else -1 end" if c in schema else "-1"
                for c in ("bid_venue","ask_venue")]
        query=f"""select CASE ticker {cases} ELSE -1 END id, time_ns::bigint t, seq::bigint seq,
        coalesce(bid,0)::double bid, coalesce(ask,0)::double ask, coalesce(bid_size,0)::double qb,
        coalesce(ask_size,0)::double qa,{venues[0]} vb,{venues[1]} va
        from read_parquet(?) where time_ns is not null and seq is not null"""
    dates=conn.execute("select distinct date::varchar from read_parquet(?)",[str(path)]).fetchall()
    if dates!=[(day,)]:
        raise ValueError(f"Quote file {path.name} contains dates {dates}, expected {day}")
    opening,close=sessions(cfg,day)[0][0],sessions(cfg,day)[-1][1]
    offsets=f" and time_m between time '{format_clock(opening)}' and time '{format_clock(close)}'" if cfg["schema"]=="wrds_nbbo" else ""
    data=conn.execute(f"select * from ({query}{offsets}) where id>=0 and t between ? and ?",
                      [str(path),opening,close]).fetchnumpy()
    y=data["id"]
    bounds=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)] if len(y) else []
    if len(bounds) and len(set(y[bounds[:-1]]))!=len(bounds)-1:
        order=np.argsort(y,kind="stable")
        data={name:x[order] for name,x in data.items()}
        y=data["id"]
        bounds=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
    return {int(y[a]):{name:x[a:b] for name,x in data.items() if name!="id"}
            for a,b in zip(bounds[:-1],bounds[1:])}


def format_clock(ns):
    s=ns//NS
    return f"{s//3600:02d}:{s//60%60:02d}:{s%60:02d}"


def sorted_session(q,lo,hi):
    keep=(q["t"]>=lo)&(q["t"]<=hi)
    fields=["t","seq","bid","ask","qb","qa","vb","va"]
    if "executable" in q:
        fields.append("executable")
    t,seq,*v=[q[k][keep] for k in fields]
    if len(t)>1 and np.any((np.diff(t)<0)|((np.diff(t)==0)&(np.diff(seq)<0))):
        ix=np.lexsort((seq,t))
        t,v=t[ix],[x[ix] for x in v]
    b,a,qb,qa,*_=v
    valid=(b>0)&(a>=b)&(qb>0)&(qa>0)&np.isfinite(b+a+qb+qa)
    return t-lo,v,valid


def read_trades(conn,path,day,method,side_map):
    names={c[0] for c in conn.execute("describe select * from read_parquet(?)",[str(path)]).fetchall()}
    need={"ticker","date","time_ns","seq","price","size"}
    if method=="native":
        need.add("side")
        if not side_map or set(side_map.values())!={-1,1}:
            raise ValueError("Provide a validated side_map containing buy and sell codes")
    if not need<=names:
        raise ValueError(f"Trade source missing {sorted(need-names)}")
    select=list(sorted(need))
    frame=conn.execute("select "+",".join(select)+" from read_parquet(?) order by ticker,time_ns,seq",
                       [str(path)]).df()
    if set(frame.date.astype(str))!={day} or frame[["ticker","time_ns","seq"]].isna().any().any():
        raise ValueError(f"Invalid trade identity/date in {path.name}")
    good=np.isfinite(frame.price)&np.isfinite(frame["size"])&(frame.price>0)&(frame["size"]>0)
    if not good.all():
        raise ValueError(f"Invalid trade price/size in {path.name}; clean or quarantine upstream")
    return {k:g for k,g in frame.groupby("ticker",sort=False)}


def make_day(conn,path,trade_path,day,cfg,ids,maps,*,quote_batches=None,augment=None):
    quotes=quote_data(conn,path,day,cfg,ids,maps) if quote_batches is None else None

    def quote_items():
        if quotes is not None:
            yield from quotes.items()
        else:
            for batch in quote_batches:
                yield from quote_data(conn,path,day,cfg,batch,maps).items()
    trades=read_trades(conn,trade_path,day,cfg["trades"]["method"],cfg["trades"].get("side_map")) if trade_path else {}
    trade_cfg=cfg.get("trades",{})
    window=cfg["label_window_seconds"]
    max_age=cfg["quote_max_age_seconds"]
    returns=cfg["return_windows"]
    behavior=cfg["behavior_windows"]
    trade_lookbacks=cfg["trade_windows"]
    behavior_names={f"f_{key}_{w}s" for key,windows in behavior.items() for w in windows}
    return_names={f"f_logret_{w}s" for w in returns}
    lookbacks=sorted(set(returns).union(*(behavior.values())))
    session_output=[]
    direction_counts=np.zeros(3,dtype=np.int64)
    coverage=defaultdict(int)
    coverage["stocks_present"]=len(quotes) if quotes is not None else 0
    coverage["stock_sessions_expected"]=len(ids)*len(sessions(cfg,day))
    opens={}
    market_ofi=defaultdict(float)
    market_trade=defaultdict(lambda:np.zeros(2))
    issuer=defaultdict(list)
    issuer_map=cfg.get("issuer_map",{})
    for identifier,name in ids.items():
        default="Alphabet" if cfg["schema"]=="wrds_nbbo" and name in {"GOOG","GOOGL"} else name
        issuer[issuer_map.get(name,default)].append(identifier)
    day_sessions=sessions(cfg,day)
    for session_id,(begin,close) in enumerate(day_sessions):
        records, meta, history, directions = {}, {}, {}, {}
        length=close-begin
        grid=np.arange(base.STEP,length+1,base.STEP,dtype=np.int64)
        for k,q in quote_items():
            t,raw,valid=sorted_session(q,begin,close)
            if not valid.any():
                continue
            if quotes is None and session_id==0:
                coverage["stocks_present"]+=1
            coverage["stock_sessions_with_valid_quotes"]+=1
            price=np.where(valid,(raw[0]+raw[1])/2,np.nan)
            stock=ids[k]
            # The entire day uses the first quote actually observed so far.
            if session_id==0:
                opens[k]=price[np.flatnonzero(valid)[0]]
            pos=np.flatnonzero(valid)
            good=t[pos]
            values=[v[pos] for v in raw[:6]]
            q,n,hi,lo,tw=base.bar_quotes(good,*values[:4],length)
            at=std.quote_at(t,price,grid,round(max_age*NS))
            invalid=~np.isfinite(at)
            q[:,invalid]=np.nan
            hi[invalid]=lo[invalid]=tw[invalid]=np.nan
            state=(q,n,hi,lo,tw)
            tick=cfg.get("tick_sizes",{}).get(stock,cfg.get("reference_tick_size",.01))
            classic,_=base.baseline_features(*state,tick=tick)
            rec=ext.quote_features(good,values,pos,end=length,bars=state,legacy_target=False,tick=tick)
            records[k]=rec
            future,label_end=std.forward_labels(grid,t,price,cfg.get("horizon_seconds",30),window,length,max_age,
                cfg["label_method"],cfg["window_alignment"],cfg["return_type"])
            meta[k]=(classic,future,label_end,at, std.div(q[1]-q[0],at)*1e4)
            if lookbacks:
                bid,ask,qb,qa=q
                pb,pa,pqb,pqa=[base.lag(a,1) for a in q]
                e=np.where(np.isfinite(bid+pb),ext.ofi(bid,ask,qb,qa,pb,pa,pqb,pqa),np.nan)
                history[k]=std.historical_features(grid,t,price,q,n,e,lookbacks,max_age,opens.get(k,np.nan))
                if k not in opens:
                    history[k]["f_logret_from_open"][:]=np.nan
                if len(day_sessions)==1:
                    history[k].pop("f_logret_from_session_open")
                history[k]["f_ofi_from_open"]+=market_ofi[k]
                market_ofi[k]+=np.nansum(e)
                selected=return_names | behavior_names | {"f_logret_from_open","f_logret_from_session_open","f_ofi_from_open"}
                history[k]={name:values for name,values in history[k].items() if name in selected}
                if augment:
                    history[k].update(augment(stock,begin,close,grid,t,raw,valid,q,e,n,at))
            if trade_path:
                group=trades.get(stock)
                if group is not None:
                    local=group[(group.time_ns>=begin)&(group.time_ns<=close)]
                    tt=local.time_ns.to_numpy(dtype=np.int64)-begin
                    volume=local["size"].to_numpy(dtype=float)
                    native=local.side.astype(str).map(trade_cfg.get("side_map",{})).to_numpy() if trade_cfg["method"]=="native" else None
                    side=std.trade_direction(tt,local.price.to_numpy(dtype=float),t,np.where(valid,raw[0],np.nan),
                             np.where(valid,raw[1],np.nan),trade_cfg["method"],trade_cfg["lag_seconds"],
                             trade_cfg["max_quote_age_seconds"],native,trade_cfg.get("allow_exact_quote_time",False))
                else:
                    tt=np.array([],dtype=np.int64)
                    volume=np.array([],dtype=float)
                    side=np.array([],dtype=np.int8)
                direction_counts+=np.bincount(side+1,minlength=3)
                directions[k]=std.trade_features(grid,tt,volume,side,trade_lookbacks)
                for seconds in trade_lookbacks:
                    for name in ("trade_volume","trade_intensity"):
                        field=f"f_{name}_{seconds}s"
                        unsigned=directions[k].pop(field)
                        if k in history:
                            history[k][field]=unsigned
                ix=np.searchsorted(tt,grid,side="right")
                vb=np.r_[0.,np.cumsum(np.where(side==1,volume,0))][ix]+market_trade[k][0]
                vs=np.r_[0.,np.cumsum(np.where(side==-1,volume,0))][ix]+market_trade[k][1]
                directions[k].update(f_signed_volume_from_open=vb-vs,f_trade_imbalance_from_open=std.div(vb-vs,vb+vs))
                market_trade[k]+=[np.sum(volume[side==1]),np.sum(volume[side==-1])]
        if records:
            ext.issuer_panel(records,[[i for i in group if i in records] for group in issuer.values()
                                      if any(i in records for i in group)])
        for k,record in records.items():
            classic,future,label_end,at,spread=meta[k]
            add=record[0]
            features={**classic,**{"f_"+ext.CATALOG[i][1]:add[i] for i in ext.SELECTED}}
            anchor=pd.DataFrame({"ticker":ids[k],"session":session_id,"session_start_ns":begin,
                                 "t_ns":grid+begin,"label_end_ns":label_end+begin,
                                 "future_return":future,"spread_bps":spread})
            keep=np.isfinite(future)&np.isfinite(at)&(label_end<=length)
            coverage["grid"]+=len(keep)
            coverage["labeled"]+=int(keep.sum())
            coverage["baseline_complete"]+=int((keep&np.isfinite(np.stack(list(features.values()))).all(axis=0)).sum())
            for label,values in (("history",history.get(k,{})),("trade",directions.get(k,{}))):
                if values:
                    names=list(values)
                    coverage[label+"_complete"]+=int((keep&np.isfinite(np.stack(list(values.values()))).all(axis=0)).sum())
                    features.update(values)
            sampled=(grid//NS)%cfg["decision_step_seconds"]==0
            session_output.append(pd.concat([anchor,pd.DataFrame(features)],axis=1).loc[sampled & np.isfinite(at)])
    if not session_output:
        raise ValueError(f"No usable quote sessions on {day}")
    return pd.concat(session_output,ignore_index=True),coverage,direction_counts


def cache_key(cfg,files,trade_files,horizon,variants):
    digest=hashlib.sha256(json.dumps([cfg,horizon,variants],sort_keys=True).encode())
    for path in (HERE/"calculate_h30s.py",HERE/"extend_h30s_library.py",HERE/"candidate_design.py",
                 HERE/"nbbo_standard.py",Path(__file__),HERE/"factor_reference.json",
                 HERE/"h30s_catalog.py",HERE/"workbook_extensions.json"):
        digest.update(path.read_bytes())
    for prop in ("stock_list","symbol_map"):
        if prop in cfg:
            digest.update(Path(cfg[prop]).read_bytes())
    for path in [*files.values(),*trade_files.values()]:
        s=path.stat()
        digest.update(f"{path.resolve()}:{s.st_size}:{s.st_mtime_ns}".encode())
    return digest.hexdigest()[:20]


def split_days(cfg,files):
    first,train,validation,last=(cfg[k] for k in ("start","train_end","validation_end","end"))
    for day in (first,train,validation,last):
        if pd.Timestamp(day).strftime("%Y-%m-%d")!=day:
            raise ValueError("Splits must use ISO YYYY-MM-DD session dates")
    if not first<=train<validation<last:
        raise ValueError("Expected start <= train_end < validation_end < end")
    groups=[[],[],[]]
    for d in sorted(files):
        groups[0 if d<=train else 1 if d<=validation else 2].append(d)
    if not all(groups):
        raise ValueError("Each chronological split needs at least one source file")
    return groups


def prepare(config,cache_root,permit_full):
    cfg={**config["dataset"],**config["labels"]}
    for key in ("start","train_end","validation_end","end"):
        if not isinstance(cfg.get(key),str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}",cfg[key]):
            raise ValueError(f"Set dataset.{key} to a confirmed ISO session date")
    cfg.setdefault("return_type","simple")
    cfg.setdefault("decision_step_seconds",5)
    cfg["label_window_seconds"]=7
    cfg["return_windows"]=config.get("features",{}).get("return_windows_seconds",list(catalog.RETURN_WINDOWS))
    cfg["behavior_windows"]=config.get("features",{}).get("behavior_windows_seconds",catalog.BEHAVIOR_WINDOWS)
    cfg["trade_windows"]=config.get("features",{}).get("trade_windows_seconds",list(catalog.TRADE_WINDOWS))
    for windows in [cfg["return_windows"],cfg["trade_windows"],*cfg["behavior_windows"].values()]:
        if not windows or len(set(windows))!=len(windows) or any(type(v) is not int or v<5 or v%5 for v in windows):
            raise ValueError("Feature windows must be distinct positive multiples of the legacy 5 s bar")
    if type(cfg["decision_step_seconds"]) is not int or cfg["decision_step_seconds"]<5 or cfg["decision_step_seconds"]%5:
        raise ValueError("Decision step must be a positive multiple of the original 5 s bar")
    resolution=cfg.get("quote_timestamp_resolution_seconds")
    if not isinstance(resolution,(int,float)) or not 0<resolution<5:
        raise ValueError("Confirm event timestamp resolution below 5 s for the exact 7 s label")
    for tick in [cfg.get("reference_tick_size",.01),*cfg.get("tick_sizes",{}).values()]:
        if not np.isfinite(tick) or tick<=0:
            raise ValueError("Reference ticks must be positive")
    features=catalog.inventory(cfg["return_windows"],cfg["behavior_windows"],cfg["trade_windows"])
    files=day_sources(cfg["quotes_dir"],cfg["quotes_glob"],cfg["start"],cfg["end"])
    if len(files)>10 and not permit_full:
        raise ValueError("More than 10 dates selected; use --allow-full-run after approval")
    split=dict(zip(("train","validation","test"),split_days(cfg,files)))
    ids,maps=read_symbol_map(cfg)
    trades=cfg.get("trades",{})
    trade_files=day_sources(trades["dir"],trades["glob"],cfg["start"],cfg["end"]) if trades.get("dir") else {}
    e=config["evaluation"]
    if e["gross_edge_definition"]!="signal_x_forward_return":
        raise ValueError("Gross edge definition must be signal_x_forward_return")
    std.direction(np.array([0.]),e["classification_scheme"],e["dead_zone"])
    nominal={"H":30,"H+w":37}[e["sampling_interval"]]
    step=cfg["decision_step_seconds"]
    spacing=((nominal+step-1)//step)*step
    cfg["threads"]=int(config.get("threads",2))
    if cfg["threads"]<1:
        raise ValueError("threads must be positive")
    return cfg,features,files,split,ids,maps,trade_files,nominal,spacing


def prepare_cache(conn,cfg,files,ids,maps,trade_files,root):
    missing_trade={}
    for day in files:
        if day not in trade_files:
            missing_trade[day]="partition missing"
        else:
            tickers={row[0] for row in conn.execute(
                "select distinct ticker from read_parquet(?)",[str(trade_files[day])]).fetchall()}
            absent=sorted(set(ids.values())-tickers)
            if absent:
                missing_trade[day]=f"coverage unverified for {', '.join(absent)}"
    trade_ready=not missing_trade
    directory=root/cache_key(cfg,files,trade_files,30,"A-E")
    directory.mkdir(parents=True,exist_ok=True)
    audits,counts=[],np.zeros(3,dtype=np.int64)
    paths={}
    for day,path in sorted(files.items()):
        cached=directory/f"{day}.parquet"
        stats=directory/f"{day}.json"
        if not (cached.is_file() and stats.is_file()):
            frame,audit,direction=make_day(conn,path,trade_files.get(day) if trade_ready else None,day,cfg,ids,maps)
            tmp=cached.with_suffix(f".{uuid4().hex}.tmp")
            js=stats.with_suffix(f".{uuid4().hex}.tmp")
            conn.register("computed",frame)
            try:
                conn.execute("copy computed to "+base.literal(tmp)+" (format parquet,compression zstd)")
                js.write_text(json.dumps({"coverage":dict(audit),"direction":direction.tolist()}))
                tmp.replace(cached)
                js.replace(stats)
            finally:
                conn.unregister("computed")
                tmp.unlink(missing_ok=True)
                js.unlink(missing_ok=True)
        entry=json.loads(stats.read_text())
        audits.append({"date":day,**entry["coverage"]})
        counts+=entry["direction"]
        paths[day]=cached
    sell,unknown,buy=map(int,counts)
    total=sell+unknown+buy
    trade_audit=dict(method=cfg.get("trades",{}).get("method"),available=trade_ready,buy=buy,sell=sell,unknown=unknown,
                     coverage=(buy+sell)/total if total else None,unavailable_dates=missing_trade)
    return paths,audits,trade_audit


def run(config,cache_root,dest,permit_full=False,phase="all"):
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    if phase=="evaluate":
        return models.evaluate_experiments(dest,config)
    cfg,features,files,split,ids,maps,trade_files,nominal,spacing=prepare(config,Path(cache_root),permit_full)
    eval_cfg=config["evaluation"]
    with closing(duckdb.connect(config={"threads":cfg["threads"],"preserve_insertion_order":True})) as con:
        paths,audits,trade_audit=prepare_cache(con,cfg,files,ids,maps,trade_files,Path(cache_root))
        pd.DataFrame(audits).to_csv(dest/"coverage.csv",index=False)
        storage=models.DailyPanels(con,paths,split,cfg["decision_step_seconds"])
        catalog.write_inventory(dest/"FEATURES.csv",features)
        (dest/"trade_classification.json").write_text(json.dumps(trade_audit,indent=2))
        manifest=dict(dataset=cfg["name"],horizon_seconds=30,window_seconds=7,splits=split,
                      decision_step_seconds=cfg["decision_step_seconds"],nominal_sampling_seconds=nominal,
                      effective_sampling_seconds=spacing,full_label_nonoverlap=spacing>=37,
                      trade_status=trade_audit,stocks=list(ids.values()),config=config,
                      spread_timestamp="Causal decision-time quote",cache_namespace=paths[split["train"][0]].parent.name)
        (dest/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
        if phase in {"all","factors"}:
            results.individual_factors(storage,features,spacing,eval_cfg,dest,cfg)
        if phase in {"all","train"}:
            plan=models.train_experiments(storage,features,config,trade_audit,spacing,dest,manifest)
            return models.evaluate_experiments(dest,config) if phase=="all" else plan
    return None


def main():
    parser=argparse.ArgumentParser(description="30-second NBBO factor and model research")
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--cache",type=Path,default=Path("runs/cache"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--phase",choices=("all","factors","train","evaluate"),default="all")
    parser.add_argument("--allow-full-run",action="store_true")
    args=parser.parse_args()
    run(json.loads(args.config.read_text()),args.cache,args.output,args.allow_full_run,args.phase)


if __name__=="__main__":
    main()
