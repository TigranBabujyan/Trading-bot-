"""
Half-Kelly Criterion for dynamic position sizing.

Kelly Formula: f* = (Win_Rate × Avg_Win - Loss_Rate × Avg_Loss) / Avg_Win
Half-Kelly:    f  = f* / 2  (safer for crypto's unpredictability)

Kelly% is recalculated from the last N closed trades and used to replace
the fixed max_risk_per_trade_pct in RiskManager.

Constraints:
  Minimum: 0.5% of equity per trade
  Maximum: 3.0% of equity per trade
"""

import logging
from typing import List

logger = logging.getLogger(__name__)

KELLY_MIN_PCT = 0.5   # Floor — never risk less than 0.5%
KELLY_MAX_PCT = 3.0   # Ceiling — never risk more than 3.0%
KELLY_LOOKBACK = 50   # Number of recent trades to calculate from


def calculate_half_kelly(trades: list, lookback: int = KELLY_LOOKBACK) -> float:
    """
    Calculate Half-Kelly risk percentage from recent trade history.

    Args:
        trades: List of TradeRecord objects (from portfolio.trade_history)
        lookback: Number of recent trades to use

    Returns:
        Kelly risk percentage (0.5–3.0), clamped to safe range
    """
    recent = trades[-lookback:] if len(trades) >= lookback else trades

    if len(recent) < 5:
        logger.debug("Insufficient trade history (%d trades) for Kelly — using default 1.5%%", len(recent))
        return 1.5  # Default risk when we don't have enough data

    pnl_list = [t.pnl_usdt for t in recent]
    wins = [p for p in pnl_list if p > 0]
    losses = [p for p in pnl_list if p <= 0]

    if not wins or not losses:
        return 1.5  # All wins or all losses — can't calculate Kelly properly

    win_rate = len(wins) / len(recent)
    loss_rate = 1.0 - win_rate
    avg_win = sum(wins) / len(wins)
    avg_loss = abs(sum(losses) / len(losses))

    if avg_win <= 0:
        return KELLY_MIN_PCT

    # Full Kelly: (W × avg_win - L × avg_loss) / avg_win
    kelly_full = (win_rate * avg_win - loss_rate * avg_loss) / avg_win

    # Use Half-Kelly for safety
    kelly_half = kelly_full / 2.0

    # Clamp to safe range
    kelly_pct = max(KELLY_MIN_PCT, min(KELLY_MAX_PCT, kelly_half * 100))

    logger.info(
        "Kelly calculation: win_rate=%.1f%% avg_win=%.2f avg_loss=%.2f "
        "full_kelly=%.2f%% half_kelly=%.2f%%",
        win_rate * 100, avg_win, avg_loss, kelly_full * 100, kelly_pct,
    )
    return round(kelly_pct, 2)


class KellySizer:
    """
    Maintains Kelly estimate and updates it as new trades come in.
    Used by RiskManager to dynamically adjust position sizes.
    """

    def __init__(self, default_pct: float = 1.5):
        self._current_pct = default_pct
        self._trade_count_at_last_calc = 0

    def update(self, trades: list):
        """Recalculate Kelly if we have 5+ new trades since last update."""
        if len(trades) - self._trade_count_at_last_calc >= 5:
            self._current_pct = calculate_half_kelly(trades)
            self._trade_count_at_last_calc = len(trades)

    @property
    def risk_pct(self) -> float:
        """Current risk percentage per trade."""
        return self._current_pct
