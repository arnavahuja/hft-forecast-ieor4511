"""Trade-level buyer/seller classification on WRDS, aggregated to 5 s bars: one stock-day test.

Each trade in taqm_<year>.ctm_<day> (tr_corr '00', as in trade_sql) is matched to the NBBO in force
strictly before it (filtered as in nbbo_sql; quotes from 09:25 so the open has a prevailing quote),
then signed four ways:
  quote  above mid buy, below mid sell, at mid unknown
  tick   sign of the last non-zero price change (trades ordered by time_m, tr_seqnum)
  lr     Lee-Ready: quote rule, tick rule at the mid
  emo    Ellis-Michaely-O'Hara: at ask buy, at bid sell, otherwise tick rule
The same day is then pulled raw and classified locally with polars (join_asof, strict) and the
5 s bar sums are compared. Usage (repo root, WRDS_USERNAME set, ~/.pgpass made):
  python backend/hft_forecast/ml/horizons/h1m/signed_flow/verify_signing.py SYM YYYY-MM-DD
Result on AAPL 2024-03-05: identical in all 4680 bars for every rule.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import wrds

SYM, DAY = sys.argv[1], sys.argv[2]
D = DAY.replace("-", "")
OUT = Path(os.environ.get("OUT_DIR", "data/signed_flow_check")); OUT.mkdir(parents=True, exist_ok=True)
QF = ("best_bid > 0 and best_ask > 0 and best_bidsiz > 0 and best_asksiz > 0 and best_ask > best_bid "
      "and best_ask - best_bid <= 5 and (best_ask - best_bid) / ((best_ask + best_bid) / 2) <= 0.05 "
      "and qu_cond = 'R'")
OPEN, QOPEN, CLOSE = "09:30:00", "09:25:00", "16:00:00"
METHODS = ("quote", "tick", "lr", "emo")

SIGNED_SQL = f"""
with q as (
  select sym_root, time_m as t, time_m_nano as tn, 1 as kind, qu_seqnum as seq, null::float8 as price, null::bigint as size,
         best_bid::float8 as bid, best_ask::float8 as ask
  from taqm_2024.nbbom_{D}
  where sym_root = %(sym)s and sym_suffix is null and time_m >= '{QOPEN}' and time_m < '{CLOSE}' and {QF}),
tr as (
  select sym_root, time_m as t, time_m_nano as tn, 0 as kind, tr_seqnum as seq, price::float8, size::bigint,
         null::float8, null::float8
  from taqm_2024.ctm_{D}
  where sym_root = %(sym)s and sym_suffix is null and tr_corr = '00'
    and time_m >= '{OPEN}' and time_m < '{CLOSE}'),
u as (select * from q union all select * from tr),
g as (select u.*, count(bid) over (partition by sym_root order by t, tn, kind, seq rows unbounded preceding) as qg from u),
f as (select g.*, max(bid) over (partition by sym_root, qg) as pb, max(ask) over (partition by sym_root, qg) as pa from g),
t1 as (select sym_root, t, tn, seq, price, size, pb, pa,
              sign(price - lag(price) over (partition by sym_root order by t, tn, seq)) as dp
       from f where kind = 0),
t2 as (select t1.*, count(nullif(dp, 0)) over (partition by sym_root order by t, tn, seq rows unbounded preceding) as tg from t1),
t3 as (select t2.*, coalesce(first_value(dp) over (partition by sym_root, tg order by t, tn, seq), 0) as tick,
              case when pb is null then 0 when price > (pa + pb) / 2 then 1
                   when price < (pa + pb) / 2 then -1 else 0 end as quote
       from t2),
c as (select sym_root, floor(extract(epoch from t) / 5) as bucket, size, tick, quote,
             case when quote <> 0 then quote else tick end as lr,
             case when price = pa then 1 when price = pb then -1 else tick end as emo,
             (pb is not null and price = (pa + pb) / 2) as at_mid,
             (pb is not null and (price > pa or price < pb)) as outside
      from t3)
select sym_root, bucket, sum(size) as volume, count(*) as n_trades,
  {", ".join(f"sum(size) filter (where {m} = 1) as {m}_buy_volume, sum(size) filter (where {m} = -1) as {m}_sell_volume" for m in METHODS)},
  sum(size) filter (where at_mid) as mid_volume, sum(size) filter (where outside) as outside_volume
from c group by sym_root, bucket order by sym_root, bucket
"""

db = wrds.Connection(wrds_username=os.environ["WRDS_USERNAME"])
t0 = time.perf_counter()
sp = OUT / f"{SYM}_{D}_signed.parquet"
if sp.exists():
    srv = pl.read_parquet(sp); t_srv = float("nan")
else:
    srv = pl.from_pandas(db.raw_sql(SIGNED_SQL, params={"sym": SYM})).fill_null(0)
t_srv = time.perf_counter() - t0
print(f"server-side signed bars: {len(srv)} bars in {t_srv:.1f} s", flush=True)
srv.write_parquet(OUT / f"{SYM}_{D}_signed.parquet")

t0 = time.perf_counter()
tp, qp = OUT / f"{SYM}_{D}_trades.parquet", OUT / f"{SYM}_{D}_quotes.parquet"
trades = pl.read_parquet(tp) if tp.exists() else pl.from_pandas(db.raw_sql(
    f"select time_m, time_m_nano as tn, tr_seqnum as seq, price::float8 as price, size::bigint as size from taqm_2024.ctm_{D} "
    f"where sym_root = %(sym)s and sym_suffix is null and tr_corr = '00' "
    f"and time_m >= '{OPEN}' and time_m < '{CLOSE}'", params={"sym": SYM}))
trades.write_parquet(tp)
print(f"trades {len(trades)} in {time.perf_counter() - t0:.1f} s", flush=True)
quotes = pl.read_parquet(qp) if qp.exists() else pl.from_pandas(db.raw_sql(
    f"select time_m, time_m_nano as tn, qu_seqnum as seq, best_bid::float8 as bid, best_ask::float8 as ask from taqm_2024.nbbom_{D} "
    f"where sym_root = %(sym)s and sym_suffix is null and time_m >= '{QOPEN}' and time_m < '{CLOSE}' and {QF}",
    params={"sym": SYM}))
quotes.write_parquet(qp)
print(f"raw pull: {len(trades)} trades, {len(quotes)} quotes in {time.perf_counter() - t0:.1f} s")

tm = lambda c: pl.col(c).cast(pl.String).str.to_time("%H:%M:%S%.f")
us = lambda c: (tm(c).dt.hour().cast(pl.Int64) * 3_600_000_000 + tm(c).dt.minute().cast(pl.Int64) * 60_000_000
                + tm(c).dt.second().cast(pl.Int64) * 1_000_000 + tm(c).dt.nanosecond().cast(pl.Int64) // 1000) * 1000 + pl.col("tn").fill_null(0).cast(pl.Int64)
trades = trades.with_columns(us("time_m").alias("t")).sort("t", "seq")
quotes = (quotes.with_columns(us("time_m").alias("t")).sort("t", "seq")
          .group_by("t", maintain_order=True).last())  # several quotes at one timestamp: the last by qu_seqnum prevails
loc = trades.join_asof(quotes.select("t", pl.col("bid").alias("pb"), pl.col("ask").alias("pa")),
                       on="t", strategy="backward", allow_exact_matches=False)
dp = pl.col("price").diff().sign()
mid = (pl.col("pa") + pl.col("pb")) / 2
loc = loc.with_columns(
    pl.when(dp != 0).then(dp).otherwise(None).forward_fill().fill_null(0).alias("tick"),
    pl.when(pl.col("pb").is_null()).then(0).when(pl.col("price") > mid).then(1)
      .when(pl.col("price") < mid).then(-1).otherwise(0).alias("quote"))
loc = loc.with_columns(
    pl.when(pl.col("quote") != 0).then(pl.col("quote")).otherwise(pl.col("tick")).alias("lr"),
    pl.when(pl.col("price") == pl.col("pa")).then(1).when(pl.col("price") == pl.col("pb")).then(-1)
      .otherwise(pl.col("tick")).alias("emo"),
    (pl.col("t") // 5_000_000_000).alias("b"))
agg = loc.group_by("b").agg(
    pl.col("size").sum().alias("volume"), pl.len().alias("n_trades"),
    *[x for m in METHODS for x in (pl.col("size").filter(pl.col(m) == 1).sum().alias(f"{m}_buy_volume"),
                                   pl.col("size").filter(pl.col(m) == -1).sum().alias(f"{m}_sell_volume"))]
).sort("b")

cmp = srv.with_columns(pl.col("bucket").cast(pl.Int64).alias("b")).join(agg, on="b", how="full", suffix="_loc")
print(f"bars: server {len(srv)}, local {len(agg)}, joined {len(cmp)}")
for c in ["volume", "n_trades"] + [f"{m}_{s}_volume" for m in METHODS for s in ("buy", "sell")]:
    a, b = cmp[c].fill_null(0).cast(pl.Float64), cmp[f"{c}_loc"].fill_null(0).cast(pl.Float64)
    print(f"  {c:20s} server {a.sum():>12.0f} local {b.sum():>12.0f}  bars differing {(a != b).sum():>5d}")

tot = srv["volume"].sum()
print("\nshare of volume classified buy / sell / unknown:")
for m in METHODS:
    b_, s_ = srv[f"{m}_buy_volume"].sum(), srv[f"{m}_sell_volume"].sum()
    print(f"  {m:6s} {b_ / tot:.3f} / {s_ / tot:.3f} / {(tot - b_ - s_) / tot:.3f}")
print(f"  at the mid {srv['mid_volume'].sum() / tot:.3f}, outside the quotes {srv['outside_volume'].sum() / tot:.3f}")
im = {m: (srv[f"{m}_buy_volume"] - srv[f"{m}_sell_volume"]) / srv["volume"] for m in METHODS}
print("\ncorrelation of 5 s signed imbalance between methods:")
print("\n".join(f"  {m:6s} " + " ".join(f"{np.corrcoef(im[m].to_numpy(), im[n].to_numpy())[0, 1]:.3f}" for n in METHODS)
                for m in METHODS))
srv.write_parquet(OUT / f"{SYM}_{D}_signed.parquet")
