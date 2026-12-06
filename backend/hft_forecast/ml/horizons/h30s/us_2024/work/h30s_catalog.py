"""Factor inventory and the research features admitted to each experiment."""
import csv
import json
from pathlib import Path

import calculate_h30s as base
import extend_h30s_library as legacy

RETURN_WINDOWS = (60, 120, 300, 600, 900, 1800)
BEHAVIOR_WINDOWS = {
    "ofi": (600,), "norm_ofi": (120, 600, 1800), "rv": (300, 900),
    "spread_mean": (120, 600), "imbalance_mean": (120, 600),
    "quote_intensity": (60, 300),
}
TRADE_WINDOWS = (60, 300)
WORKBOOK = {
    row["name"]: row for row in json.loads(Path(__file__).with_name("workbook_extensions.json").read_text())
}

PRICES = "timestamp, sequence, best bid, best ask"
SIZES = PRICES + ", bid size, ask size"
TRADES = "trade timestamp, sequence, price, size, native side or matched best bid/ask"
QUOTE = "US L1 or China L2 top of book"
TRADE_DATA = "US or China with verified individual trades"

BEHAVIOR = {
    "ofi": ("Σe_j", "Net change in displayed supply and demand before the decision.", SIZES),
    "norm_ofi": ("Σe_j / mean(D_j)", "Quote pressure relative to available depth.", SIZES),
    "rv": ("sqrt(Σr_j²)", "Recent price variation can change the predictability of the next move.", PRICES),
    "spread_mean": ("mean((A_j−B_j)/M_j)", "Persistent quoting friction can signal a liquidity regime.", PRICES),
    "imbalance_mean": ("mean((Qb_j−Qa_j)/(Qb_j+Qa_j))", "Persistent one-sided displayed depth can precede repricing.", SIZES),
    "quote_intensity": ("ΣN_j/L", "Quote updates per second measure information arrival.", PRICES),
}
TRADE = {
    "buy_count": ("Bn", "Frequency of buyer-initiated trades."),
    "sell_count": ("Sn", "Frequency of seller-initiated trades."),
    "buy_volume": ("Bv", "Total size of buyer-initiated executions."),
    "sell_volume": ("Sv", "Total size of seller-initiated executions."),
    "signed_volume": ("Bv−Sv", "Net directional executed size."),
    "trade_count_imbalance": ("(Bn−Sn)/(Bn+Sn)", "Directional agreement across executions."),
    "trade_volume_imbalance": ("(Bv−Sv)/(Bv+Sv)", "Demand relative to total signed executable flow."),
    "buy_volume_fraction": ("Bv/(Bv+Sv)", "Buy share of classified volume."),
    "sell_volume_fraction": ("Sv/(Bv+Sv)", "Sell share of classified volume."),
    "buy_intensity": ("Bn/L", "Buyer-initiated trades per second."),
    "sell_intensity": ("Sn/L", "Seller-initiated trades per second."),
    "avg_buy_size": ("Bv/Bn", "Average size of buyer-initiated trades."),
    "avg_sell_size": ("Sv/Sn", "Average size of seller-initiated trades."),
    "unknown_trade_fraction": ("(N−Bn−Sn)/N", "Share of trades without a defensible direction."),
    "trade_volume": ("Σ all trade sizes", "Unsigned execution volume, including unknown trades."),
    "trade_intensity": ("N/L", "Total execution rate, including unknown trades."),
}
TRADE_DIAGNOSTICS = {
    "signed_volume": "Exact difference of buy and sell volume.",
    "buy_volume_fraction": "Affine transform of trade-volume imbalance.",
    "sell_volume_fraction": "Complement of buy fraction and affine transform of trade-volume imbalance.",
    "buy_intensity": "Exact rescaling of buy count for each fixed window.",
    "sell_intensity": "Exact rescaling of sell count for each fixed window.",
}
BASE_WINDOWS = {
    "f_vol_coarse_completed": "Completed 12-bar window ending 12 bars before the decision",
    "f_one_tick_share": "60 bars (300 s), partial at session start",
    "f_imb_x_one_tick": "60 bars (300 s), partial at session start",
    "f_quotes_rel": "60 bars (300 s), partial at session start",
    "f_seconds_since_open": "Current continuous session elapsed time",
}
VARIANTS = {
    "A": ("original",),
    "B": ("original", "historical_return"),
    "C": ("original", "historical_behavior"),
    "D": ("original", "trade_direction"),
    "E": ("original", "historical_return", "historical_behavior", "trade_direction"),
}
E_QUOTE = ("original", "historical_return", "historical_behavior")


def feature_row(name, origin, family, formula, intuition, window, fields, dataset=QUOTE, note=""):
    return dict(factor_name=name, origin=origin, family=family, formula=formula,
                economic_intuition=intuition, lookback=window, required_raw_fields=fields,
                applicable_dataset=dataset, model_role="research_only" if note else "model_candidate",
                audit_note=note)


def inventory(return_windows=RETURN_WINDOWS, behavior_windows=BEHAVIOR_WINDOWS, trade_windows=TRADE_WINDOWS):
    rows = []
    for name, definition, formula, *_ in base.FACTORS:
        tail = name.rsplit("_", 1)[-1]
        window = BASE_WINDOWS.get(name, f"{tail} bars ({5*int(tail)} s)" if tail.isnumeric() else "Current completed 5 s bar")
        fields = SIZES if any(s in name for s in ("ofi", "imb", "microprice")) else PRICES
        if name == "f_seconds_since_open":
            fields = "exchange session start and decision timestamp"
        rows.append(feature_row(name,"original_reference","original",formula,definition,window,fields))
    for code in legacy.SELECTED:
        _, name, formula, window, intuition, _ = legacy.CATALOG[code]
        name = "f_" + name
        fields, dataset = SIZES, QUOTE
        if code in {"B5", "L7", "N7"}:
            fields += ", bid setter, ask setter"
            dataset += " with verified venue setters"
        if code in {"X3", "X5"}:
            fields += ", contemporaneous panel, issuer mapping and at least 24 other eligible issuers"
        archived = WORKBOOK.get(name)
        note = "" if archived else "Implemented in prior candidate code and absent from the current 42-row workbook."
        rows.append(feature_row(name,"original_workbook_extension" if archived else "prior_unpublished_candidate",
                                "original",archived["formula"] if archived else formula, intuition,
                                window,fields,dataset,note))
    rows.append(feature_row("f_logret_from_open","new","historical_return","ln(M_t/M_first valid quote at market open)",
                            "Intraday repricing since the market opened.", "Market open to decision", PRICES))
    rows.append(feature_row("f_logret_from_session_open","new","historical_return","ln(M_t/M_first valid quote of session)",
                            "Repricing within the current continuous session.", "Session open to decision", PRICES,
                            "Split-session markets"))
    for seconds in return_windows:
        rows.append(feature_row(f"f_logret_{seconds}s","new","historical_return","ln(M_t/M_asof(t−L))",
                                "Trailing midpoint momentum or reversal.",f"{seconds} s",PRICES))
    rows.append(feature_row("f_ofi_from_open","new","historical_behavior","Σ valid e_j since market open",
                            "Cumulative displayed quote pressure across the current trading day.",
                            "Market open to decision",SIZES))
    for key, windows in behavior_windows.items():
        for seconds in windows:
            rows.append(feature_row(f"f_{key}_{seconds}s","new","historical_behavior",*BEHAVIOR[key][:2],
                                    f"{seconds} s",BEHAVIOR[key][2]))
    for seconds in trade_windows:
        for key,(formula,idea) in TRADE.items():
            family = "historical_behavior" if key in {"trade_volume","trade_intensity"} else "trade_direction"
            rows.append(feature_row(f"f_{key}_{seconds}s","new",family,formula,idea,
                                    f"{seconds} s",TRADES,TRADE_DATA,TRADE_DIAGNOSTICS.get(key,"")))
    for name, formula, idea in (
        ("f_signed_volume_from_open","Bv−Sv","Accumulated net directional volume."),
        ("f_trade_imbalance_from_open","(Bv−Sv)/(Bv+Sv)","Day-to-date directional share of classified volume."),
    ):
        rows.append(feature_row(name,"new","trade_direction",formula,idea,"Market open to decision",TRADES,TRADE_DATA))
    names = [row["factor_name"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("The feature inventory contains duplicate factor names")
    return rows


def write_inventory(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
