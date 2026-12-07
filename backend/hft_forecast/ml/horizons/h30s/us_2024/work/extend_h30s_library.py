import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd

import calculate_h30s as base
from candidate_design import CATEGORIES


SELECTED = (
    "B1", "B2", "B4", "B5", "B6", "B7",
    "F1", "F2", "F5", "F6", "F7",
    "L1", "L2", "L4", "L5", "L7",
    "P1", "P3", "P4", "P5", "P6",
    "N3", "N6", "N7", "X3", "X5",
)
CATALOG = {row[0]: row for _, rows in CATEGORIES for row in rows}
NS, STEP = base.NS, base.STEP
END = 23400 * NS
EDGES = np.arange(0, END + STEP, STEP, dtype=np.int64)
BARS = len(EDGES) - 1
TICK = .01
EVENT_GAP = 15 * NS


def roll(x, n, statistic="mean"):
    return getattr(pd.Series(x, copy=False).rolling(n, min_periods=n), statistic)().to_numpy()


def past(x, n, statistic="mean"):
    return base.lag(roll(x, n, statistic), 1)


def z_prior(x, n):
    return base.div(x - past(x, n), past(x, n, "std"))


def gated(value, required, condition):
    valid = np.logical_and.reduce([np.isfinite(x) for x in required])
    return np.where(valid, np.where(condition, value, 0.), np.nan)


def ofi(b, a, qb, qa, pb, pa, pqb, pqa):
    return (np.where(b >= pb, qb, 0.) - np.where(b <= pb, pqb, 0.)
            - np.where(a <= pa, qa, 0.) + np.where(a >= pa, pqa, 0.))


def time_weighted(t, x, edges=EDGES):
    at = np.searchsorted(t, edges, side="right") - 1
    j = at.clip(min=0)
    area = np.r_[0., np.cumsum(np.diff(t) / NS * x[:-1])]
    cumulative = np.where(at >= 0, area[j] + (edges - t[j]) / NS * x[j], 0.)
    support = np.diff((edges - t[0]).clip(min=0)) / NS
    return base.div(np.diff(cumulative), support), support


def events(t, b, a, qb, qa, vb, va, raw_index, edges=EDGES):
    eligible = (np.diff(raw_index) == 1) & (np.diff(t) <= EVENT_GAP)
    bins = (np.maximum(t[1:], 1) - 1) // STEP
    duration_tw, support = time_weighted(t, (qb + qa) * .5, edges)
    imbalance_tw, _ = time_weighted(t, base.div(qb - qa, qb + qa), edges)
    e = ofi(b[1:], a[1:], qb[1:], qa[1:], b[:-1], a[:-1], qb[:-1], qa[:-1])
    early = t[1:] - bins * STEP <= STEP // 2

    def totals(mask, values=None):
        return np.bincount(bins[mask], weights=None if values is None else values[mask], minlength=len(edges)-1)

    e_total = totals(eligible, e)
    e_early, e_late = totals(eligible & early, e), totals(eligible & ~early, e)
    early_count, late_count = totals(eligible & early), totals(eligible & ~early)
    event_ok = (support >= 2.5) & (totals(eligible) > 0)
    event_ofi = np.where(event_ok, base.div(e_total, duration_tw), np.nan)
    half = gated(base.div(e_late - e_early, duration_tw), (event_ofi,),
                 (e_early * e_late < 0))
    half[(early_count == 0) | (late_count == 0)] = np.nan

    def venue_side(price, size, venue):
        known = (venue[1:] > 0) & (venue[:-1] > 0)
        same = eligible & known & (price[1:] == price[:-1])
        match = same & (venue[1:] == venue[:-1])
        eligible_count = totals(match)
        withdrawal = np.where(eligible_count >= 5, base.div(totals(match & (size[1:] < size[:-1])),
                                                          eligible_count), np.nan)
        churn = np.where(totals(same) > 0, totals(same & (venue[1:] != venue[:-1])), np.nan)
        change = eligible & known & ((price[1:] != price[:-1]) | (size[1:] != size[:-1]) |
                                      (venue[1:] != venue[:-1]))
        change_index = np.flatnonzero(change) + 1
        reset_index = np.flatnonzero(~eligible | ~known) + 1
        at = np.searchsorted(t, edges[1:], side="right") - 1
        age = np.full(len(edges)-1, np.nan)
        if len(change_index):
            ix = np.searchsorted(change_index, at, side="right") - 1
            last_change = change_index[ix.clip(min=0)]
            last_reset = np.r_[0, reset_index][np.searchsorted(reset_index, at, side="right")]
            age_ns = edges[1:] - t[last_change]
            mask = (ix >= 0) & (last_change > last_reset) & (age_ns <= 60*NS)
            age[mask] = age_ns[mask] / NS
        # Exact quote at the bar end must also have a known setter on this side.
        age[(at < 0) | (venue[at.clip(min=0)] <= 0)] = np.nan
        return withdrawal, churn, age

    dep_b, churn_b, age_b = venue_side(b, qb, vb)
    dep_a, churn_a, age_a = venue_side(a, qa, va)
    return dict(breadth=dep_a-dep_b, churn=churn_a-churn_b, age_b=age_b, age_a=age_a,
                tw_i=np.where(support >= 2.5, imbalance_tw, np.nan), event_ofi=event_ofi, half=half)


def quote_features(t, raw_values, raw_index, *, end=END, bars=None, legacy_target=True, tick=TICK):
    b, a, qb, qa, vb, va = raw_values
    edges = np.arange(0, end + STEP, STEP, dtype=np.int64)
    q, n, high, low, twap = bars if bars is not None else base.bar_quotes(t, b, a, qb, qa, end)
    ev = events(t, b, a, qb, qa, vb, va, raw_index, edges)
    bid, ask, B, A = q
    last = np.searchsorted(t, edges[1:], side="right") - 1
    age = np.where(last >= 0, (edges[1:] - t[last.clip(min=0)]) / NS, np.nan)
    mid = np.round((bid + ask)*.5, 9)
    logmid = np.log(mid)
    depth = (B+A)*.5
    imb = base.div(B-A, B+A)
    spread = np.round(ask-bid, 8)
    s = spread / tick
    kappa = base.div(10_000*tick, mid)
    micro = mid + .5*spread*imb
    r6 = (logmid - base.lag(logmid,6))*10_000
    pb, pa, pB, pA = [base.lag(x, 1) for x in (bid,ask,B,A)]
    db, da = bid - pb, ask - pa
    flow = np.where(np.isfinite(bid+pb), ofi(bid,ask,B,A,pb,pa,pB,pA), np.nan)
    flows = {k:base.div(roll(flow,k,"sum"),roll(depth,k)) for k in (1,2,6,12)}
    f1, f2, f6, f12 = [flows[k] for k in (1,2,6,12)]
    f2_prev, f6_prev, f12_prev = base.lag(f2,2), base.lag(f6,1), base.lag(f12,2)

    def side(bbo, size):
        last_p, last_q = base.lag(bbo,1), base.lag(size,1)
        older_p, older_q = base.lag(bbo,2), base.lag(size,2)
        change = base.div(size-last_q, last_q)
        loss = gated(np.maximum(-change,0), (bbo,last_p,change), bbo == last_p)
        refill = gated(np.maximum(change,0), (bbo,last_p,change), bbo == last_p)
        recovery = base.div(np.maximum(older_q-size,0),older_q)
        unrecovered = gated(recovery,(bbo,last_p,older_p,last_q,older_q,recovery),
                             (bbo == last_p) & (bbo == older_p) & (last_q < older_q))
        return loss,refill,unrecovered

    dB,hB,gB = side(bid,B)
    dA,hA,gA = side(ask,A)
    s1,s2,d2 = base.lag(s,1),base.lag(s,2),base.lag(depth,2)
    zD = z_prior(np.log(depth),60)
    p2,m2 = base.lag(micro,2),base.lag(mid,2)
    hi6,lo6 = roll(high,6,"max"),roll(low,6,"min")
    G = np.round(hi6-lo6, 8)
    location = 2*base.div(mid-lo6,G)-1
    beforeN60,beforeN12 = past(n,60),past(n,12)
    tw_residual = ev["tw_i"]-imb
    tw_residual = np.where(abs(tw_residual)<1e-10,0.,tw_residual)
    x = {
        "B1":roll(dA-dB,3), "B2":gA-gB,
        "B4":z_prior(np.log(B),60)-z_prior(np.log(A),60),
        "B5":ev["breadth"], "B6":tw_residual, "B7":roll(hB-hA,3),
        "F1":roll(np.sign(f1),6),
        "F2":gated(f2-f12_prev,(f2,f12_prev),f2*f12_prev<0),
        "F5":gated(-np.sign(f6_prev)*np.maximum(abs(f6_prev)-abs(f6),0),
                    (f6,f6_prev,r6),(f6_prev*f6>0)&(r6*f6_prev>0)),
        "F6":ev["event_ofi"]-f1, "F7":ev["half"],
        "L1":gated((np.maximum(da,0)-np.maximum(-db,0))/tick,
                    (da,db,s,s1),s>s1),
        "L2":gated((np.maximum(db,0)-np.maximum(-da,0))/tick,
                    (da,db,s,s1),(s<1.5)&(s1>=1.5)),
        "L4":imb*np.maximum(-zD,0),
        "L5":gated(f2,(f2,s,s2,depth,d2),(s<s2)&(depth>d2)),
        "L7":ev["churn"],
        "P1":gated(imb*np.minimum(base.div(abs(r6),kappa),1),(imb,r6,kappa),imb*r6<0),
        "P3":gated(10_000*base.div(micro-p2,mid),(micro,p2,mid,m2,s,s2),(mid==m2)&(s!=s2)),
        "P4":gated(f6,(f6,r6,kappa,G),(abs(r6)<=kappa)&(G<=2*tick)),
        "P5":gated(-location*abs(r6),(location,r6,f2,f2_prev),
                    (abs(location)>=.8)&(r6*location>0)&(abs(f2)<abs(f2_prev))),
        "P6":gated(f2*base.div(abs(mid-twap),mid)*10_000,(f2,mid,twap),f2*(mid-twap)<0),
        "N3":gated(f6,(f6,beforeN60),(n>=2*beforeN60)&(beforeN60>0)),
        "N6":gated(imb*np.maximum(1-age/15,0),(imb,age,beforeN12),n>=beforeN12),
        "N7":gated(imb,(imb,ev["age_a"],ev["age_b"]),imb*(ev["age_a"]-ev["age_b"])>0),
    }
    y = logmid[6:] - logmid[:-6] if legacy_target else None
    return x, y, imb, f6, age


def issuer_panel(records, issuer_groups):
    ordered = sorted(records)
    order = {permno:j for j,permno in enumerate(ordered)}
    I,F,age = (np.stack([records[k][j] for k in ordered]) for j in (2,3,4))
    fresh = np.isfinite(age)&(age<=15)
    I_prev = np.vstack([base.lag(row,6) for row in I])
    prev_fresh = np.vstack([base.lag(row.astype(float),6)==1 for row in fresh])
    matched = fresh & prev_fresh & np.isfinite(I) & np.isfinite(I_prev)
    f_valid = fresh & np.isfinite(F)

    bi, pi, flow = [], [], []
    for members in issuer_groups:
        ix = [order[k] for k in members]
        valid_i,valid_f = matched[ix],f_valid[ix]
        ni,nf = valid_i.sum(axis=0),valid_f.sum(axis=0)
        bi.append(base.div(np.where(valid_i,I[ix],0).sum(axis=0),ni))
        pi.append(base.div(np.where(valid_i,I_prev[ix],0).sum(axis=0),ni))
        flow.append(base.div(np.where(valid_f,F[ix],0).sum(axis=0),nf))
    bi,pi,flow = [np.stack(x) for x in (bi,pi,flow)]
    for own,members in enumerate(issuer_groups):
        others = np.arange(len(issuer_groups))!=own
        now_ref,prev_ref,peer_flow=bi[others],pi[others],flow[others]
        n = np.isfinite(now_ref).sum(axis=0)
        nf = np.isfinite(peer_flow).sum(axis=0)
        breadth = base.div(np.where(np.isfinite(peer_flow),np.sign(peer_flow),0).sum(axis=0),nf)
        for k in members:
            idx = order[k]
            score_now = (now_ref<I[idx]).sum(axis=0) + .5*(now_ref==I[idx]).sum(axis=0)
            score_prev = (prev_ref<I_prev[idx]).sum(axis=0) + .5*(prev_ref==I_prev[idx]).sum(axis=0)
            records[k][0]["X3"] = np.where((n>=24)&matched[idx],base.div(score_now-score_prev,n),np.nan)
            records[k][0]["X5"] = np.where((nf>=24)&f_valid[idx],
                                          np.where((F[idx]*breadth>0)&(abs(breadth)>=.5),F[idx],0.),np.nan)


def extract_day(conn, path, pairs):
    conditions = " ".join(f"WHEN ({base.literal(r)}, {base.literal(s)}) THEN {i}"
                          for (r,s),i in pairs.items())
    # Keep invalid events to identify breaks in otherwise adjacent valid updates.
    return conn.execute(f"""
        select cast(case (trim(sym_root),coalesce(trim(sym_suffix),'')) {conditions} else -1 end as integer) permno,
               epoch_us(time_m)*1000+coalesce(time_m_nano,0)-{base.OPEN} t, coalesce(qu_seqnum,0) seq,
               coalesce(cast(best_bid as double),0) bid, coalesce(cast(best_ask as double),0) ask,
               coalesce(best_bidsiz,0)::double qb, coalesce(best_asksiz,0)::double qa,
               case when length(trim(best_bidex))=1 then ascii(trim(best_bidex)) else -1 end::smallint vb,
               case when length(trim(best_askex))=1 then ascii(trim(best_askex)) else -1 end::smallint va
        from read_parquet(?) where time_m between time '09:30:00' and time '16:00:00'
        """,[str(path)]).fetchnumpy()


def day_result(conn, path, pairs, issuer_groups):
    data = extract_day(conn,path,pairs)
    ids = data["permno"]
    cuts = np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
    if len(cuts)>31:
        ix=np.argsort(ids,kind="stable")
        data={name:v[ix] for name,v in data.items()}
        ids=data["permno"]
        cuts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
    assert len(cuts)==31 and set(ids[cuts[:-1]])==set(pairs.values())
    records={}
    for begin,stop in zip(cuts[:-1],cuts[1:]):
        time,seq,*a=(data[k][begin:stop] for k in ("t","seq","bid","ask","qb","qa","vb","va"))
        if np.any((time[1:]<time[:-1])|((time[1:]==time[:-1])&(seq[1:]<seq[:-1]))):
            sort=np.lexsort((seq,time))
            time,a=time[sort],[x[sort] for x in a]
        keep=(time>=0)&(time<=END)&(a[0]>0)&(a[1]>=a[0])&(a[2]>0)&(a[3]>0)
        assert keep.any()
        records[int(ids[begin])] = quote_features(time[keep],[x[keep] for x in a],np.flatnonzero(keep))
    issuer_panel(records,issuer_groups)
    pooled = np.zeros((6,len(SELECTED)))
    ic_sum, ic_count = np.zeros(len(SELECTED)), np.zeros(len(SELECTED),dtype=int)
    for x,y,*_ in records.values():
        assert set(x)==set(SELECTED)
        aligned = np.stack([x[k][:-6] for k in SELECTED])
        moments,ic = base.session_moments(aligned,y)
        pooled = base.combine(pooled,moments)
        ic_sum += np.where(np.isfinite(ic),ic,0)
        ic_count += np.isfinite(ic)
    return pooled,ic_sum,ic_count


def main():
    with (base.SOURCE/"sp500_top30.csv").open(newline="") as stream:
        stock_rows=list(csv.DictReader(stream))
    assert len(stock_rows)==30
    issuers=defaultdict(list)
    for stock in stock_rows:
        ticker=stock["ticker"]
        issuers["Alphabet" if ticker in {"GOOG","GOOGL"} else ticker].append(int(stock["permno"]))
    maps=defaultdict(dict)
    with (base.SOURCE/"daily_taq_symbols.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if "2024-01-02"<=row["date"]<="2024-06-28":
                maps[row["date"].replace("-","")][row["sym_root"],row["sym_suffix"]]=int(row["permno"])
    files=sorted(p for p in base.SOURCE.glob("2024-*/nbbom_*.parquet") if p.stem[-8:] in maps)
    assert len(files)==len(maps)==124 and len(issuers)==29
    conn=duckdb.connect(config={"threads":3,"preserve_insertion_order":True})
    checkpoint=base.WORK/"extension_daily_verified"
    checkpoint.mkdir(exist_ok=True)
    import sys
    count=int(sys.argv[1]) if len(sys.argv)>1 else 124
    pooled=np.zeros((6,len(SELECTED)))
    ic_sum,ic_count=np.zeros(len(SELECTED)),np.zeros(len(SELECTED),dtype=int)
    for j,p in enumerate(files[:count],1):
        day=p.stem[-8:]
        ticket=checkpoint/f"{day}.npz"
        start=perf_counter()
        if ticket.exists():
            with np.load(ticket) as saved: m,s,c=saved["m"],saved["s"],saved["c"]
        else:
            m,s,c=day_result(conn,p,maps[day],list(issuers.values()))
            tmp=ticket.with_suffix(".tmp.npz")
            np.savez(tmp,m=m,s=s,c=c)
            tmp.replace(ticket)
        pooled=base.combine(pooled,m)
        ic_sum+=s
        ic_count+=c
        if j<=3 or j%10==0 or j==count:
            print(f"{j}/{count} {day} in {perf_counter()-start:.1f}s",flush=True)
    pooled_ic=base.div(pooled[5],np.sqrt(pooled[3]*pooled[4]))
    mean_ic=base.div(ic_sum,ic_count)
    clean=lambda x: float(x) if np.isfinite(x) else None
    results={key:dict(name="f_"+CATALOG[key][1],formula=CATALOG[key][2],pooled=clean(value),
                     session=clean(mean),pairs=int(n),sessions=int(s))
             for key,value,mean,n,s in zip(SELECTED,pooled_ic,mean_ic,pooled[0],ic_count)}
    (base.WORK/"extension_results.json").write_text(json.dumps(dict(days=count,factors=results),allow_nan=False))


if __name__ == "__main__":
    main()
