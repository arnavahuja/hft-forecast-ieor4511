"""Chronological factor panels, four regression models and the two experiment stages."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd

import h30s_catalog as catalog
import h30s_results as results
import nbbo_standard as std

ANCHORS = ["ticker","session","session_start_ns","t_ns","label_end_ns","future_return","spread_bps"]
MODEL_NAMES = ("ridge","elastic_net","lightgbm","tcn")
BPS = 10_000.


def sequence_ready(frame, length, step):
    if not len(frame):
        return np.zeros(0,dtype=bool)
    name=frame.ticker.to_numpy()
    session=frame.session.to_numpy()
    t=frame.t_ns.to_numpy()
    changed=np.r_[True,(name[1:]!=name[:-1])|(session[1:]!=session[:-1])|(np.diff(t)!=step*std.NS)]
    last=np.maximum.accumulate(np.where(changed,np.arange(len(t)),0))
    return np.arange(len(t))-last+1>=length


class DailyPanels:
    def __init__(self, conn, paths, splits, step):
        self.conn,self.paths,self.splits,self.step=conn,paths,splits,step
        self.schemas={}
        files=[str(p) for p in paths.values()]
        self.columns=set(self.schema(files,union=True))

    def schema(self, paths, union=False):
        option=",union_by_name=true" if union else ""
        return [r[0] for r in self.conn.execute(
                f"describe select * from read_parquet(?{option})",[paths]).fetchall()]

    def frame(self, day, cols):
        path=str(self.paths[day])
        if day not in self.schemas:
            self.schemas[day]=set(self.schema(path))
        columns=[f'"{c}"' if c in self.schemas[day] else f'NULL::DOUBLE as "{c}"' for c in [*ANCHORS,*cols]]
        select=",".join(columns)
        return self.conn.execute(
            f"select {select} from read_parquet(?) order by ticker,session,t_ns",[path]).df()

    def stream(self, split, cols, sequence, spacing, anchor):
        for day in self.splits[split]:
            frame=self.frame(day,cols)
            eligible=np.isfinite(frame.future_return.to_numpy())
            ready=sequence_ready(frame,sequence,self.step)
            sampled=np.zeros(len(frame),dtype=bool)
            sampled[std.sample(frame,spacing,anchor).index]=True
            take=np.flatnonzero(eligible&sampled&ready)
            yield day,frame,take,int((eligible&sampled).sum())


@dataclass
class Samples:
    panel: DailyPanels
    features: list
    sequence: int
    evaluation_spacing: int
    training_spacing: int
    anchor: str
    limit: int

    def days(self, split):
        train=split=="train"
        return self.panel.stream(split,self.features,self.sequence,
                                 self.training_spacing if train else self.evaluation_spacing,
                                 "session_open" if train else self.anchor)

    def materialize(self, split):
        # Linear and TCN estimators stream days. Tabular libraries need a matrix.
        matrices,labels=[],[]
        count=0
        for _,frame,ix,_ in self.days(split):
            count+=len(ix)
            if count>self.limit:
                raise ValueError(f"{split} exceeds max_tabular_rows={self.limit}. Increase training step or VM budget.")
            matrices.append(finite_matrix(frame.iloc[ix],self.features,dtype=np.float32))
            labels.append(frame.future_return.to_numpy()[ix]*BPS)
        if not count:
            raise ValueError(f"No samples in {split}")
        return np.concatenate(matrices),np.concatenate(labels).astype(np.float32)


    def materialize_compact(self, split, *, fill, sd=None, n_rows=None):
        """Allocate one exact-sized float32 matrix and fill by trading day."""
        count=n_rows if n_rows is not None else sum(len(ix) for _,_,ix,_ in self.days(split))
        if not 0 < count <= self.limit:
            raise ValueError(f"{split} has {count:,} rows, outside max_tabular_rows={self.limit:,}. "
                             "Keep the formal sample and provision more RAM or adjust the explicit row limit.")
        order="F" if sd is not None else "C"
        try:
            matrix=np.empty((count,len(self.features)),dtype=np.float32,order=order)
            target=np.empty(count,dtype=np.float32)
        except MemoryError as exc:
            raise MemoryError(f"Cannot allocate {count:,} × {len(self.features)} input matrix; "
                              "use a larger VM and rerun this model only.") from exc
        offset=0
        for _,frame,ix,_ in self.days(split):
            stop=offset+len(ix)
            dest=matrix[offset:stop]
            dest[:]=frame.iloc[ix][self.features].to_numpy(dtype=np.float32)
            if sd is None:
                mean_fill(dest,fill)
            else:
                np.subtract(dest,fill,out=dest)
                np.divide(dest,sd,out=dest)
                np.copyto(dest,0,where=~np.isfinite(dest))
            target[offset:stop]=frame.future_return.to_numpy()[ix]*BPS
            offset=stop
        if offset!=count:
            raise ValueError(f"{split} sample count changed while materializing")
        return matrix,target


def mean_fill(x,means):
    np.copyto(x,np.asarray(means,dtype=x.dtype),where=~np.isfinite(x))
    return x


def finite_matrix(frame, columns, dtype=float):
    x=frame[columns].to_numpy(dtype=dtype,copy=True)
    x[~np.isfinite(x)]=np.nan
    return x


def scale(x, mean, sd):
    return np.where(np.isfinite(x),(x-mean)/sd,0)


def train_stats(samples,*,detail=False):
    p=len(samples.features)
    count,total,sq=np.zeros((3,p))
    n=0
    lows=np.full(p,np.inf)
    highs=np.full(p,-np.inf)
    for _,frame,ix,_ in samples.days("train"):
        x=finite_matrix(frame.iloc[ix],samples.features)
        count+=np.isfinite(x).sum(axis=0)
        total+=np.nansum(x,axis=0)
        sq+=np.nansum(x**2,axis=0)
        n+=len(ix)
        if detail and len(x):
            lows=np.minimum(lows,np.min(np.where(np.isfinite(x),x,np.inf),axis=0))
            highs=np.maximum(highs,np.max(np.where(np.isfinite(x),x,-np.inf),axis=0))
    if not n:
        raise ValueError("No eligible training samples")
    mean=np.divide(total,count,out=np.zeros(p),where=count>0)
    variance=np.divide(sq,count,out=np.zeros(p),where=count>0)-mean**2
    sd=np.where(variance>1e-20,np.sqrt(np.maximum(variance,0)),1)
    stats=(mean,sd,count,n)
    return (stats,np.where(count==0,"all_missing",np.where(lows==highs,"constant","variable"))) if detail else stats


def fold_feature_stats(samples):
    """Fit a stable train-only mask with centered daily moments."""
    p=len(samples.features)
    count=np.zeros(p)
    mean=np.zeros(p)
    m2=np.zeros(p)
    low=np.full(p,np.inf)
    high=np.full(p,-np.inf)
    rows=0
    for _,frame,ix,_ in samples.days("train"):
        if not len(ix):
            continue
        x=finite_matrix(frame.iloc[ix],samples.features)
        valid=np.isfinite(x)
        n=valid.sum(axis=0)
        center=np.divide(np.nansum(x,axis=0),n,out=np.zeros(p),where=n>0)
        centered=np.where(valid,x-center,0.)
        combined=count+n
        delta=center-mean
        share=np.divide(n,combined,out=np.zeros(p),where=combined>0)
        m2+=(centered*centered).sum(axis=0)+delta**2*count*share
        mean+=delta*share
        count=combined
        low=np.minimum(low,np.min(np.where(valid,x,np.inf),axis=0))
        high=np.maximum(high,np.max(np.where(valid,x,-np.inf),axis=0))
        rows+=len(ix)
    if not rows:
        raise ValueError("No eligible training samples")
    variance=np.divide(m2,count,out=np.zeros(p),where=count>0)
    states=np.select([count==0,(low==high)|(variance==0),~np.isfinite(variance)|~np.isfinite(mean)],
                     ["no_finite_training_values","zero_training_variance","nonfinite_training_statistics"],
                     default="active")
    keep=states=="active"
    stats=(mean[keep],np.sqrt(variance[keep]),count[keep],rows)
    return stats,count,states


class Ridge:
    def fit(self,samples,params,stats):
        self.mean,self.sd,_,_=stats
        alpha=float(params["alpha"])
        if not np.isfinite(alpha) or alpha<=0:
            raise ValueError("Ridge alpha must be positive")
        p=len(samples.features)
        xtx,xty,xsum=np.zeros((p,p)),np.zeros(p),np.zeros(p)
        count,ysum=0,0.
        for _,frame,ix,_ in samples.days("train"):
            x=scale(finite_matrix(frame.iloc[ix],samples.features),self.mean,self.sd)
            y=frame.future_return.to_numpy()[ix]*BPS
            count+=len(y)
            ysum+=y.sum()
            xsum+=x.sum(axis=0)
            xtx+=x.T@x
            xty+=x.T@y
        self.coef=np.linalg.solve(xtx-np.outer(xsum,xsum)/count+alpha*np.eye(p),xty-xsum*ysum/count)
        self.intercept=float((ysum-xsum@self.coef)/count)

    def predict(self,x,positions):
        return (self.intercept+scale(x[positions],self.mean,self.sd)@self.coef)/BPS

    def save(self,path,features):
        payload=dict(features=features,mean=self.mean.tolist(),sd=self.sd.tolist(),
                     coef_bps=self.coef.tolist(),intercept_bps=self.intercept)
        path.with_suffix(".json").write_text(json.dumps(payload,allow_nan=False))


class Elastic:
    def fit(self,samples,params,stats):
        from sklearn.linear_model import ElasticNet
        self.mean,self.sd,_,_=stats
        self.tolerance=float(params["nonzero_tolerance"])
        compact=params.get("compact_inputs",False)
        self.model=ElasticNet(alpha=params["alpha"],l1_ratio=params["l1_ratio"],max_iter=params["max_iter"],
                              tol=params["tol"],selection="cyclic",copy_X=not compact)
        if compact:
            x,y=samples.materialize_compact("train",fill=self.mean.astype(np.float32),
                                           sd=self.sd.astype(np.float32),n_rows=stats[3])
        else:
            raw,y=samples.materialize("train")
            x=scale(raw,self.mean,self.sd).astype(np.float32)
        self.model.fit(x,y)

    def predict(self,x,positions):
        return self.model.predict(scale(x[positions],self.mean,self.sd))/BPS

    def save(self,path,features):
        coeff=np.asarray(self.model.coef_,dtype=float)
        active=(abs(coeff)>self.tolerance)
        pd.DataFrame(dict(factor_name=features,coefficient_bps_per_training_sd=coeff,nonzero=active,
                          training_mean=self.mean,training_sd=self.sd)).to_csv(
                          path.parent/"elastic_net_coefficients.csv",index=False)
        details=dict(intercept_bps=float(self.model.intercept_),nonzero_count=int(active.sum()),
                     nonzero_factors=np.asarray(features)[active].tolist(),nonzero_tolerance=self.tolerance,
                     iterations=int(self.model.n_iter_),dual_gap=float(self.model.dual_gap_))
        path.with_suffix(".json").write_text(json.dumps(details,allow_nan=False))


class LightGBM:
    def fit(self,samples,params,stats):
        import lightgbm as lgb
        self.fill=stats[0] if params.get("compact_inputs") else None
        opts=dict(params["params"], objective="regression", metric="l2",verbosity=-1,device_type="cpu",
                  num_threads=params["threads"],seed=params["seed"],deterministic=True,force_col_wise=True)
        if params.get("device","cpu")!="cpu":
            opts.update(device_type=params["device"],deterministic=False,force_col_wise=False)
        if self.fill is not None:
            x,y=samples.materialize_compact("train",fill=self.fill,n_rows=stats[3])
            training=lgb.Dataset(x,label=y,feature_name=samples.features,params=opts).construct()
            del x,y
            xv,yv=samples.materialize_compact("validation",fill=self.fill)
            validation=lgb.Dataset(xv,label=yv,reference=training,params=opts).construct()
            del xv,yv
        else:
            x,y=samples.materialize("train")
            xv,yv=samples.materialize("validation")
            training=lgb.Dataset(x,label=y,feature_name=samples.features)
            validation=lgb.Dataset(xv,label=yv,reference=training)
        self.model=lgb.train(opts,training,params["rounds"],valid_sets=[validation],
                             callbacks=[lgb.early_stopping(params["early_stopping_rounds"],verbose=False)])

    def predict(self,x,positions):
        matrix=x[positions]
        if self.fill is not None:
            matrix=mean_fill(matrix.astype(np.float32,copy=False),self.fill)
        return self.model.predict(matrix,num_iteration=self.model.best_iteration)/BPS

    def save(self,path,features):
        self.model.save_model(str(path.with_suffix(".txt")),num_iteration=self.model.best_iteration)
        pd.DataFrame(dict(factor_name=features,
                          gain=self.model.feature_importance(importance_type="gain",iteration=self.model.best_iteration),
                          split_count=self.model.feature_importance(importance_type="split",iteration=self.model.best_iteration))
                     ).sort_values("gain",ascending=False).to_csv(path.parent/"lightgbm_feature_importance.csv",index=False)


def causal_network(torch, feature_count, channels, dilations, kernel):
    nn=torch.nn

    class TemporalConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers=nn.ModuleList()
            self.projections=nn.ModuleList()
            current=feature_count
            for dilation in dilations:
                self.layers.append(nn.Conv1d(current,channels,kernel,dilation=dilation))
                self.projections.append(nn.Identity() if current==channels else nn.Conv1d(current,channels,1))
                current=channels
            self.readout=nn.Conv1d(current,1,1)

        def forward(self,x):
            for layer,projection in zip(self.layers,self.projections):
                pad=(layer.kernel_size[0]-1)*layer.dilation[0]
                x=torch.relu(layer(nn.functional.pad(x,(pad,0)))+projection(x))
            return self.readout(x).squeeze(1)

    return TemporalConv()


class TCN:
    def fit(self,samples,params,stats):
        import torch
        torch.manual_seed(params["seed"])
        torch.set_num_threads(params["threads"])
        self.device=torch.device(params["device"])
        self.torch=torch
        self.params=params
        self.length=samples.sequence
        self.mean,self.sd,_,_=stats
        self.model=causal_network(torch,len(samples.features),params["channels"],params["dilations"],
                                  params["kernel"]).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=params["learning_rate"],weight_decay=params["weight_decay"])
        rng=np.random.default_rng(params["seed"])
        best_loss=np.inf
        failures=0
        self.epoch_log=[]
        for epoch in range(params["epochs"]):
            self.model.train()
            loss_sum=0.
            observations=0
            for _,frame,ix,_ in samples.days("train"):
                x=scale(finite_matrix(frame,samples.features,dtype=np.float32),self.mean,self.sd).astype(np.float32)
                y=frame.future_return.to_numpy()*BPS
                for chosen in np.array_split(rng.permutation(ix),max(1,int(np.ceil(len(ix)/params["batch_size"])))):
                    if not len(chosen):
                        continue
                    opt.zero_grad()
                    output=self.forward_batch(x,chosen)
                    actual=torch.as_tensor(y[chosen],dtype=torch.float32,device=self.device)
                    loss=(output-actual).square().mean()
                    loss.backward()
                    opt.step()
                    if params.get("record_training_loss"):
                        loss_sum+=float(loss.detach())*len(chosen)
                        observations+=len(chosen)
            loss=validation_mse(self,samples)*BPS**2
            record=dict(epoch=epoch+1,validation_mse_bps2=loss)
            if observations:
                record["training_mse_bps2"]=loss_sum/observations
            self.epoch_log.append(record)
            if loss<best_loss:
                best_loss=loss
                failures=0
                self.best_epoch=epoch+1
                best={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
            else:
                failures+=1
                if failures>=params["patience"]:
                    break
        if not np.isfinite(best_loss):
            raise ValueError("TCN could not produce a finite validation loss")
        self.model.load_state_dict(best)

    def forward_batch(self,x,positions):
        offsets=np.arange(1-self.length,1)
        values=np.ascontiguousarray(x[positions[:,None]+offsets].transpose(0,2,1))
        tensor=self.torch.as_tensor(values,device=self.device)
        return self.model(tensor)[:,-1]

    def predict(self,x,positions):
        if not len(positions):
            return np.zeros(0)
        x=scale(x,self.mean,self.sd).astype(np.float32)
        self.model.eval()
        size=self.params["batch_size"]
        with self.torch.no_grad():
            return np.concatenate([self.forward_batch(x,positions[i:i+size]).cpu().numpy()
                                   for i in range(0,len(positions),size)])/BPS

    def save(self,path,features):
        self.torch.save(dict(state_dict={k:v.cpu() for k,v in self.model.state_dict().items()},
                             features=features,mean=self.mean.tolist(),sd=self.sd.tolist(),parameters=self.params,
                             sequence_length=self.length,best_epoch=self.best_epoch),path.with_suffix(".pt"))
        pd.DataFrame(self.epoch_log).to_csv(path.parent/"tcn_validation_history.csv",index=False)


ESTIMATORS=dict(zip(MODEL_NAMES,(Ridge,Elastic,LightGBM,TCN)))


def predict_batches(estimator,samples,split):
    for day,frame,positions,total in samples.days(split):
        usable=frame.iloc[positions][ANCHORS].copy()
        usable["date"]=day
        # LightGBM and Elastic Net reject zero-row matrices.
        x=finite_matrix(frame,samples.features)
        usable["score"]=estimator.predict(x,positions) if len(positions) else np.zeros(0)
        if not np.isfinite(usable.score).all():
            raise ValueError("Nonfinite prediction scores")
        complete=int(np.isfinite(x[positions]).all(axis=1).sum())
        yield usable,total,complete


def validation_mse(estimator,samples):
    sse,n=0.,0
    for batch,_,_ in predict_batches(estimator,samples,"validation"):
        sse+=np.sum((batch.score-batch.future_return)**2)
        n+=len(batch)
    if not n:
        raise ValueError("Validation has no common samples for the configured sequence")
    return float(sse/n)


def write_predictions(path, estimator, samples, split):
    digest=hashlib.sha256()
    n,total,complete=0,0,0
    with path.open("w") as stream:
        for i,(batch,eligible,raw_complete) in enumerate(predict_batches(estimator,samples,split)):
            batch.to_csv(stream,header=i==0,index=False)
            keys=pd.util.hash_pandas_object(batch[["date","ticker","session","t_ns"]],index=False)
            digest.update(keys.to_numpy().tobytes())
            n+=len(batch)
            total+=eligible
            complete+=raw_complete
    return dict(n_samples=n,eligible_without_sequence=total,anchor_digest=digest.hexdigest(),
                raw_complete_current_features=complete)


def experiment_plan(features,columns,trade_ready,config):
    enabled=config["models"]
    families=catalog.VARIANTS
    complete=families["E"] if trade_ready else catalog.E_QUOTE
    full="E" if trade_ready else "E_quote"
    variants=[("ablation","ridge",feature_set,families[feature_set]) for feature_set in "ABCD"]
    variants.append(("ablation","ridge",full,complete))
    variants.extend(("model_comparison",model,full,complete) for model in MODEL_NAMES)
    plan=[]
    for stage,model,set_name,keys in variants:
        observed=[r["factor_name"] for r in features if r["family"] in keys and
                  r["model_role"]=="model_candidate" and r["factor_name"] in columns]
        state="ready"
        if not enabled.get(model,{}).get("enabled",False):
            state="disabled_by_config"
        elif set_name=="D" and not trade_ready:
            state="trade_data_unavailable_or_incomplete"
        elif set_name=="E_quote":
            state="ready_quote_only"
        plan.append(dict(stage=stage,model=model,feature_set=set_name,features=observed,status=state,
                         tag=f"{stage}_{model}_{set_name}"))
    return plan


def candidates(config, model, stage):
    params=config["models"][model]["parameters"]
    grid=config["models"][model].get("grid",[]) if stage=="model_comparison" else []
    options=[{**params,**extra} for extra in grid] if grid else [params.copy()]
    return [{**p,"seed":config["seed"],"threads":config.get("threads",2)} for p in options]


def train_experiments(storage, inventory, config, trade_status, spacing, dest, manifest):
    evaluation=config["evaluation"]
    sampling=config["sampling"]
    training_step=sampling["training_step_seconds"]
    limit=sampling["max_tabular_rows"]
    if type(training_step) is not int or training_step<storage.step or training_step%storage.step:
        raise ValueError("Training spacing must be a multiple of decision spacing")
    if type(limit) is not int or limit<1:
        raise ValueError("max_tabular_rows must be positive")
    temporal=config["models"].get("tcn",{})
    compare_len=temporal["sequence_length"] if temporal.get("enabled",False) else 1
    if type(compare_len) is not int or compare_len<1:
        raise ValueError("TCN sequence_length must be a positive integer")
    plan=experiment_plan(inventory,storage.columns,trade_status["available"],config)
    signatures={}
    for entry in plan:
        if not entry["status"].startswith("ready"):
            continue
        name,stage,features,tag=(entry[k] for k in ("model","stage","features","tag"))
        n=compare_len if stage=="model_comparison" else 1
        samples=Samples(storage,features,n,spacing,training_step,evaluation["anchor"],limit)
        stats=train_stats(samples)
        best_loss=np.inf
        tried=[]
        for params in candidates(config,name,stage):
            fit=ESTIMATORS[name]()
            fit.fit(samples,params,stats)
            mse=validation_mse(fit,samples)
            tried.append(dict(parameters=params,validation_mse=mse))
            if mse<best_loss:
                best,best_params,best_loss=fit,params,mse
        model_dir=dest/"models"/tag
        model_dir.mkdir(parents=True,exist_ok=True)
        best.save(model_dir/"model",features)
        pd.DataFrame(dict(factor_name=features,valid_training_count=stats[2].astype(int),
                          eligible_training_rows=stats[3])).to_csv(model_dir/"training_feature_coverage.csv",index=False)
        coverage={}
        for split in ("validation","test"):
            output=dest/f"{split}_predictions_{tag}.csv"
            stat=write_predictions(output,best,samples,split)
            signature=(stat["anchor_digest"],stat["n_samples"])
            if signatures.setdefault((stage,split),signature)!=signature:
                raise ValueError(f"Common sample mismatch for {stage}: {tag}")
            coverage[split]=stat
        status="ok_quote_only" if entry["status"]=="ready_quote_only" else "ok"
        entry.update(status=status,coverage=coverage,sequence_length=n,validation_mse=best_loss,
                     parameters=best_params,candidates=tried)
    (dest/"model_run.json").write_text(json.dumps(dict(manifest=manifest,experiments=plan),allow_nan=False,indent=2))
    return plan


def evaluate_experiments(dest,config):
    report=json.loads((dest/"model_run.json").read_text())
    manifest=report["manifest"]
    if manifest["config"]!=json.loads(json.dumps(config)):
        raise ValueError("Predictions use a different configuration; run --phase train")
    cfg={**config["dataset"],"return_type":config["labels"].get("return_type","simple")}
    metrics,ec_rows=[],[]
    for entry in report["experiments"]:
        info={k:entry[k] for k in ("stage","model","feature_set","status")}
        info.update(dataset=cfg["name"],horizon_seconds=30)
        if not info["status"].startswith("ok"):
            metrics.append(info)
            continue
        tag=entry["tag"]
        pred=pd.read_csv(dest/f"test_predictions_{tag}.csv",dtype={"ticker":str,"date":str,
                         "session":int,"t_ns":np.int64,"score":float,"future_return":float,"spread_bps":float})
        test=entry["coverage"]["test"]
        keys=pd.util.hash_pandas_object(pred[["date","ticker","session","t_ns"]],index=False)
        if len(pred)!=test["n_samples"] or hashlib.sha256(keys.to_numpy().tobytes()).hexdigest()!=test["anchor_digest"]:
            raise ValueError(f"Unexpected prediction anchors in {tag}")
        if not len(pred):
            metrics.append(dict(info,status="no_test_samples"))
            continue
        m,e=results.evaluate(info,pred,test["eligible_without_sequence"],cfg,config["evaluation"],
                             dest,tag,manifest["stocks"])
        metrics.append(dict(m,validation_mse=entry["validation_mse"],
                            raw_complete_current_feature_coverage=test["raw_complete_current_features"]/len(pred)))
        ec_rows.extend(e)
    results.export_comparisons(dest,metrics,ec_rows)
    return metrics
