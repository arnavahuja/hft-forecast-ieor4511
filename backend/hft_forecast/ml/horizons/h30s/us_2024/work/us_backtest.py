"""Causal NBBO aggressive execution and validation-only threshold selection."""
import numpy as np
import pandas as pd

BPS=10_000
NS=1_000_000_000
STRATEGIES=("A","B","C")
TRADE_COLUMNS=("ticker","t_ns","fill_ns","quote_ns","delta","position_after","fill_price","mid","notional",
               "spread_cost","regulatory","additional","success","reason","closed","holding_seconds","closed_net_pnl")

def empty_trades():
    integers={"t_ns","fill_ns","quote_ns","delta","position_after","closed"}
    text={"ticker","reason"}
    return pd.DataFrame({name:pd.Series(dtype="int64" if name in integers else
                        "str" if name in text else "bool" if name=="success" else "float64")
                        for name in TRADE_COLUMNS})


def regulatory(day,shares,price,fees):
    if shares>=0:
        return 0.
    matches=[r for r in fees["sec31"] if r["start"]<=day<=r["end"]]
    if len(matches)!=1:
        raise ValueError(f"No unique historical Section 31 rate: {day}")
    size=abs(shares)
    taf_rate=fees["taf_usd_per_share"]
    taf=min(size*taf_rate,fees["taf_cap_usd"]) if price>=taf_rate else 0.
    return size*price*matches[0]["usd_per_million"]/1e6+taf


def estimate_cost(day,bid,ask,shares,fees):
    mid=(bid+ask)/2
    # One estimated buy at ask and one estimated sell at bid, in either order.
    additional=(bid+ask)*shares*fees["additional_bps_per_side"]/BPS
    return ((ask-bid)*shares+regulatory(day,-shares,bid,fees)+additional)/(mid*shares)*BPS


def simulate(day,ticker,data,strategy,threshold,settings,fees):
    shares=int(settings["shares_per_position"])
    capital=settings["capital_per_stock_usd"]
    hold=settings["holding_seconds"]*NS
    buffer=settings["liquidation_buffer_seconds"]*NS
    lot=settings.get("lot_shares_by_ticker",{}).get(ticker,settings["default_lot_shares"])
    if threshold is None:
        out=empty_trades()
        return out,dict(ticker=ticker,capital=capital,unclosed=False,signals=0,predictions=int(data.score.notna().sum()),
                        gross_pnl=0.,net_pnl=0.,max_gross_exposure_usd=0.,min_net_exposure_usd=0.,max_net_exposure_usd=0.)
    orders=[]
    net_min=net_max=0.
    position=0
    opened_at=0
    entry_mid=entry_cost=0.
    gross=all_cost=peak=0.
    signals=predictions=0
    fields=["t_ns","fill_ns","quote_ns","session_close_ns","execution_ok","bid","ask","bid_lots","ask_lots",
            "score","spot_bid","spot_ask"]
    for t,fill,quote,close,valid,bid,ask,bq,aq,score,sb,sa in data[fields].itertuples(index=False,name=None):
        if fill>=close:
            continue
        finite=np.isfinite(score)
        predictions+=int(finite)
        signal=0
        if finite:
            hurdle=threshold
            if strategy=="C":
                hurdle+=estimate_cost(day,sb,sa,shares,fees) if 0<sb<=sa else np.inf
            signal=int(score*BPS>hurdle)-int(score*BPS< -hurdle)
            signals+=int(signal!=0)
        liquidate=fill>=close-buffer
        if strategy=="A":
            target=0 if liquidate else signal*shares if finite else position
        elif position:
            target=0 if fill>=opened_at+hold or liquidate else position
        else:
            target=signal*shares if fill+hold<close-buffer else 0
        delta=target-position
        if not delta:
            continue
        capacity=(aq if delta>0 else bq)*lot
        px=ask if delta>0 else bid
        reason=("invalid_or_stale_quote" if not valid else "insufficient_displayed_size" if capacity<abs(delta) else
                "position_capital_limit" if target and abs(target)*px>capital else "")
        if reason:
            orders.append((ticker,t,fill,quote,delta,position,np.nan,np.nan,0.,0.,0.,0.,False,reason,0,np.nan,np.nan))
            continue
        mid=(bid+ask)/2
        spread=delta*(px-mid)
        reg=regulatory(day,delta,px,fees)
        extra=abs(delta)*px*fees["additional_bps_per_side"]/BPS
        cost=spread+reg+extra
        all_cost+=cost
        closed=int(bool(position))
        duration=(fill-opened_at)/NS if closed else np.nan
        net_closed=np.nan
        if closed:
            gross_closed=position*(mid-entry_mid)
            gross+=gross_closed
            net_closed=gross_closed-entry_cost-cost*(abs(position)/abs(delta))
        if target:
            entry_mid,opened_at=mid,fill
            entry_cost=cost*(abs(target)/abs(delta))
            peak=max(peak,abs(target)*mid)
        position=target
        net_min=min(net_min,position*mid)
        net_max=max(net_max,position*mid)
        orders.append((ticker,t,fill,quote,delta,position,px,mid,abs(delta)*px,spread,reg,extra,True,"",closed,duration,net_closed))
    trade=pd.DataFrame.from_records(orders,columns=TRADE_COLUMNS) if orders else empty_trades()
    return trade,dict(ticker=ticker,capital=capital,unclosed=bool(position),signals=signals,predictions=predictions,
                      gross_pnl=gross if not position else np.nan,
                      net_pnl=gross-all_cost if not position else np.nan,max_gross_exposure_usd=peak,
                      min_net_exposure_usd=net_min,max_net_exposure_usd=net_max)


def day_metrics(day,quotes,prediction,model,strategy,threshold,settings,fees,keep_trades=True):
    cols=["ticker","t_ns","score","spot_bid","spot_ask"]
    aligned=quotes.merge(prediction[cols],on=["ticker","t_ns"],how="left",validate="one_to_one")
    trades,summary=[],[]
    for ticker,group in aligned.groupby("ticker",sort=False):
        orders,record=simulate(day,ticker,group.sort_values("t_ns"),strategy,threshold,settings,fees)
        fills=orders[orders.success.astype(bool)]
        costs=sum(float(fills[c].sum()) for c in ("spread_cost","regulatory","additional"))
        holdings=fills.holding_seconds.dropna()
        record.update(date=day,model=model,strategy=strategy,threshold_bps=threshold,attempts=len(orders),trades=len(fills),
                      round_trips=int(fills.closed.sum()),turnover_usd=float(fills.notional.sum()),holding_total=float(holdings.sum()),
                      wins=int((fills.closed_net_pnl>0).sum()),total_simulated_transaction_cost_usd=costs,
                      realized_simulated_spread_cost_usd=float(fills.spread_cost.sum()),
                      regulatory_fees_usd=float(fills.regulatory.sum()),
                      additional_execution_fees_usd=float(fills.additional.sum()))
        summary.append(record)
        if keep_trades and len(orders):
            trades.append(orders)
    sk=pd.DataFrame(summary)
    port=sk.drop(columns=["ticker","date","model","strategy","threshold_bps"]).sum(numeric_only=True).to_dict()
    port.update(date=day,model=model,strategy=strategy,threshold_bps=threshold,ticker="PORTFOLIO",
                unclosed=bool(sk.unclosed.any()))
    if port["unclosed"]:
        port["gross_pnl"]=port["net_pnl"]=np.nan
    return pd.concat([sk,pd.DataFrame([port])],ignore_index=True),pd.concat(trades,ignore_index=True) if trades else empty_trades()


def ratio(a,b):
    return a/b if b else np.nan


def sharpe(x,annual):
    if len(x)<2 or not np.isfinite(x).all():
        return np.nan
    return ratio(x.mean(),x.std(ddof=1))*np.sqrt(annual)


def summarize(frame,annual):
    frame=frame.sort_values("date")
    good=not frame.unclosed.any()
    sumv=lambda name: float(frame[name].sum())
    cum=frame.net_pnl.cumsum()/frame.capital
    draw=np.r_[0.,cum]
    trips=sumv("round_trips")
    turnover=sumv("turnover_usd")
    gross=sumv("gross_pnl") if good else np.nan
    net=sumv("net_pnl") if good else np.nan
    capital=frame.capital.iloc[0]
    return dict(gross_pnl=gross,net_pnl=net,gross_return=gross/capital,net_return=net/capital,
                gross_sharpe=sharpe((frame.gross_pnl/frame.capital).to_numpy(),annual),
                net_sharpe=sharpe((frame.net_pnl/frame.capital).to_numpy(),annual),
                maximum_drawdown=float(np.max(np.maximum.accumulate(draw)-draw)) if good else np.nan,
                turnover=turnover/capital,trade_count=int(sumv("trades")),completed_round_trips=int(trips),
                average_holding_seconds=ratio(sumv("holding_total"),trips),win_rate=ratio(sumv("wins"),trips),
                signal_coverage=ratio(sumv("signals"),sumv("predictions")),
                execution_failure_rate=ratio(sumv("attempts")-sumv("trades"),sumv("attempts")),
                average_transaction_cost_bps=BPS*ratio(sumv("total_simulated_transaction_cost_usd"),turnover/2),
                break_even_cost_bps=BPS*ratio(gross,turnover/2),
                realized_simulated_spread_cost_usd=sumv("realized_simulated_spread_cost_usd"),
                regulatory_fees_usd=sumv("regulatory_fees_usd"),
                additional_execution_fees_usd=sumv("additional_execution_fees_usd"),
                total_simulated_transaction_cost_usd=sumv("total_simulated_transaction_cost_usd"),
                capital_usd=capital,unpriced_days=int(frame.unclosed.sum()),trading_days=len(frame),
                gross_exposure_upper_bound_usd=float(frame.max_gross_exposure_usd.max()),
                net_exposure_lower_bound_usd=float(frame.min_net_exposure_usd.min()),
                net_exposure_upper_bound_usd=float(frame.max_net_exposure_usd.max()))


def choose_threshold(frames,minimum,annual):
    trials=[]
    for threshold,frame in frames.items():
        report=summarize(frame,annual)
        score=report["net_sharpe"]
        reason=("insufficient_round_trips" if report["completed_round_trips"]<minimum else
                "undefined_net_sharpe" if not np.isfinite(score) else
                "nonpositive_net_return" if report["net_return"]<=0 else
                "nonpositive_net_sharpe" if score<=0 else "eligible")
        trials.append(dict(threshold_bps=threshold,validation_net_return=report["net_return"] if np.isfinite(report["net_return"]) else None,
                           validation_net_pnl_usd=report["net_pnl"] if np.isfinite(report["net_pnl"]) else None,validation_net_sharpe=score if np.isfinite(score) else None,
                           validation_trade_count=report["trade_count"],validation_round_trips=report["completed_round_trips"],
                           reason=reason))
    eligible=[row for row in trials if row["reason"]=="eligible"]
    if not eligible:
        return dict(selection="NO_TRADE",threshold_bps=None,validation_net_return=0.,validation_net_pnl_usd=0.,
                    validation_net_sharpe=None,validation_trade_count=0,validation_round_trips=0,
                    reason="no_eligible_positive_validation_strategy",trials=trials)
    winner=max(eligible,key=lambda row:(row["validation_net_sharpe"],row["threshold_bps"]))
    tied=sum(row["validation_net_sharpe"]==winner["validation_net_sharpe"] for row in eligible)>1
    return {**winner,"selection":"TRADE","reason":"highest_positive_validation_sharpe_tie_higher_threshold" if tied else
            "highest_positive_validation_sharpe","trials":trials}
