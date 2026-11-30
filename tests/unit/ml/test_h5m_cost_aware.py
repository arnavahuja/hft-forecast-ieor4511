from dataclasses import replace

import numpy as np
import pytest

from hft_forecast.ml.horizons.h5m.cost_aware import (
    StrategySpec,
    choose_weights,
    incremental_cost_bps,
    simulate_day,
    strategies,
)


def panels(t=12, n=10, half=0.01):
    mid = np.full((t, n), 100.0)
    spread = np.full((t, n), half)
    forecast = np.full((t, n), np.nan)
    return mid, spread, forecast


def test_zero_price_moves_pay_exact_two_half_spreads_once():
    mid, half, mu = panels()
    mu[0] = np.arange(10) - 4.5
    out = simulate_day(mid, half, mu, StrategySpec("base", "original"))
    assert out.totals["gross_bps_day"] == 0
    # One 20%-capital sleeve: 2 bps round-trip * 0.2, paid only on entry and exit.
    assert out.totals["spread_cost_bps_day"] == pytest.approx(0.4)
    assert out.totals["orders"] == 4
    assert out.totals["net_bps_day"] == pytest.approx(-0.4)
    charged = out.ledger.filter(out.ledger["spread_cost_bps"] > 0)["bar_index"].to_list()
    assert charged == [1, 6]


def test_identical_rolling_position_is_netted_instead_of_recrossed():
    mid, half, mu = panels(t=14)
    mu[0] = np.arange(10) - 4.5
    mu[5] = mu[0]
    out = simulate_day(mid, half, mu, StrategySpec("base", "original"))
    assert out.ledger["spread_cost_bps"][6] == 0
    assert out.totals["spread_cost_bps_day"] == pytest.approx(0.4)
    assert out.totals["orders"] == 4


def test_reversal_charges_full_change_in_net_shares():
    mid, half, mu = panels(t=14)
    mu[0] = np.arange(10) - 4.5
    mu[5] = -mu[0]
    out = simulate_day(mid, half, mu, StrategySpec("base", "original"))
    assert out.ledger["spread_cost_bps"][6] == pytest.approx(0.4)
    assert out.totals["spread_cost_bps_day"] == pytest.approx(0.8)


def test_buy_at_ask_sell_at_bid_cashflow_matches_replay():
    mid, half, mu = panels()
    mu[0] = np.arange(10) - 4.5
    mid[6:, 9] = 102.0
    mid[6:, 0] = 99.0
    out = simulate_day(mid, half, mu, StrategySpec("base", "original"))
    shares = 0.5 / 5 / 100
    direct = shares * ((102 - 0.01) - (100 + 0.01))
    direct += shares * ((100 - 0.01) - (99 + 0.01))
    assert out.totals["net_bps_day"] == pytest.approx(direct * 1e4)
    assert out.totals["gross_bps_day"] == pytest.approx(30.0)


def test_future_fill_spread_and_price_cannot_change_current_order_or_size():
    mid, half, mu = panels()
    mu[0] = np.linspace(-5, 5, 10)
    spec = StrategySpec("cost", "adjusted")
    base = simulate_day(mid, half, mu, spec)
    changed_mid = mid.copy()
    changed_mid[1:] *= 1.1
    changed_half = half.copy()
    changed_half[1:] *= 40
    changed = simulate_day(changed_mid, changed_half, mu, spec)
    np.testing.assert_array_equal(base.decision_weights[0], changed.decision_weights[0])
    # Quantities were fixed using decision mid 100, not future fill mid 110.
    assert changed.ledger["turnover"][1] == pytest.approx(base.ledger["turnover"][1] * 1.1)
    assert changed.totals["spread_cost_bps_day"] == pytest.approx(
        base.totals["spread_cost_bps_day"] * 40
    )


def test_cost_adjusted_assignment_is_disjoint_and_prefers_narrow_spread():
    mid = np.full(10, 100.0)
    mu = np.array([-10, -5, -1, -0.5, 0, 0.1, 0.2, 1, 5, 10.0])
    half = np.full(10, 0.01)
    half[[0, 9]] = 1.0
    w = choose_weights(mu, mid, half, StrategySpec("cost", "adjusted"))
    assert np.flatnonzero(w > 0).tolist() == [8]
    assert np.flatnonzero(w < 0).tolist() == [1]
    assert np.abs(w).sum() == 1


def test_adjusted_assignment_handles_both_sides_wanting_same_low_cost_name():
    mid = np.full(10, 100.0)
    mu = np.zeros(10)
    half = np.arange(10, dtype=float) * 0.01
    w = choose_weights(mu, mid, half, StrategySpec("cost", "adjusted"))
    assert np.count_nonzero(w) == 2
    assert np.count_nonzero(w > 0) == np.count_nonzero(w < 0) == 1
    assert set(np.flatnonzero(w)) == {0, 1}


@pytest.mark.parametrize(("fraction", "leg_count"), [(1.0, 4), (0.5, 2), (0.25, 1)])
def test_liquidity_pool_changes_tail_count_with_explicit_budget(fraction, leg_count):
    mid = np.full(47, 100.0)
    half = np.linspace(0.001, 0.05, 47)
    mu = np.arange(47, dtype=float)
    w = choose_weights(mu, mid, half, StrategySpec("liq", "original", fraction))
    assert np.count_nonzero(w > 0) == leg_count
    assert np.count_nonzero(w < 0) == leg_count
    assert np.abs(w).sum() == pytest.approx(1)
    assert np.max(np.flatnonzero(w)) < int(np.floor(47 * fraction))


def test_threshold_uses_full_spread_and_strict_inequality():
    mid = np.full(10, 100.0)
    half = np.full(10, 0.01)  # full spread 2 bps
    mu = np.array([-2, 2, 0, 0, 0, 0, 0, 0, 0, 0.0])
    w = choose_weights(mu, mid, half, StrategySpec("th", "threshold", threshold=1))
    assert np.count_nonzero(w) == 0
    w = choose_weights(mu, mid, half, StrategySpec("th", "threshold", threshold=0.5))
    assert w[0] == -0.5 and w[1] == 0.5


def test_partial_threshold_budget_is_cash_and_not_rescaled():
    mid = np.full(47, 100.0)
    half = np.full(47, 0.01)
    mu = np.zeros(47)
    mu[0] = 3
    w = choose_weights(mu, mid, half, StrategySpec("th", "threshold"))
    assert w[0] == 0.125
    assert np.abs(w).sum() == 0.125
    assert w.sum() == 0.125


def test_no_trade_is_exact_cash_with_no_invented_trade_return():
    mid, half, mu = panels()
    mu[0] = np.linspace(-0.1, 0.1, 10)
    out = simulate_day(mid, half, mu, StrategySpec("gate", "positive"))
    assert out.totals["orders"] == out.totals["net_bps_day"] == 0
    assert out.totals["mean_gross_exposure"] == 0


def test_incremental_entry_and_rolling_cost_have_correct_baselines():
    mid = np.full(3, 100.0)
    half = np.full(3, 0.01)
    proposed = np.array([1.0, 1.0, -1.0])
    expiry = np.array([0.0, 1.0, 1.0])
    current = np.array([4.0, 4.0, 4.0])
    cost = incremental_cost_bps(proposed, expiry, current, mid, half)
    np.testing.assert_allclose(cost, [2.0, 0.0, 2.0])


def test_incremental_gate_allows_roll_but_not_free_fresh_entry():
    mid, half, mu = panels(t=14)
    mu[0] = np.linspace(-5, 5, 10)
    mu[5] = np.linspace(-0.1, 0.1, 10)
    out = simulate_day(mid, half, mu, StrategySpec("inc", "incremental"))
    assert np.count_nonzero(out.decision_weights[0]) == 2
    assert np.count_nonzero(out.decision_weights[5]) == 2
    assert out.ledger["spread_cost_bps"][6] == 0


def test_session_end_prevents_any_new_trade_crossing_close():
    mid, half, mu = panels(t=8)
    mu[:] = np.linspace(-5, 5, 10)
    out = simulate_day(mid, half, mu, StrategySpec("base", "original"))
    assert not out.decision_weights[2:].any()
    assert out.ledger["gross_exposure"][-1] == pytest.approx(0, abs=1e-12)


def test_absent_predictions_do_not_become_zero_score_positions():
    mid, half, mu = panels()
    out = simulate_day(mid, half, mu, StrategySpec("base", "original"))
    assert not out.decision_weights.any()
    assert out.totals["orders"] == 0


def test_incomplete_pool_is_cash():
    out = choose_weights(
        np.arange(9.0), np.full(9, 100.0), np.full(9, 0.01), StrategySpec("base", "original")
    )
    assert not out.any()


def test_predefined_grid_and_bad_input_checks():
    assert len(strategies()) == 13
    assert len({x.name for x in strategies()}) == 13
    mid, half, mu = panels()
    with pytest.raises(ValueError, match="lag"):
        simulate_day(mid, half, mu, StrategySpec("base", "original"), lag=0)
    with pytest.raises(ValueError, match="Unknown"):
        choose_weights(mu[0], mid[0], half[0], replace(strategies()[0], kind="wrong"))
    mid[0, 0] = np.nan
    with pytest.raises(ValueError, match="midpoint"):
        simulate_day(mid, half, mu, strategies()[0])
