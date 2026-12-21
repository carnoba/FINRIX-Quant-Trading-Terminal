"""
Offline baseline comparison for FINRIX (no API keys, no GPU).

Compares three simple baselines on a fixed synthetic 15m XAUUSD-like OHLCV
window:
  1) Naive Persistence (next close = current close)  [forecast baseline]
  2) Buy-and-Hold                                      [return baseline]
  3) RSI Mean Reversion (14, 30/70)                    [rule baseline]

Data: deterministic synthetic random-walk window (seed=42), 500 bars of 15m
candles starting 2026-01-05 00:00 UTC. Labeled synthetic so results are
reproducible without network access or paid data.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List


@dataclass
class Bar:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


def make_synthetic_xauusd_15m(n: int = 500, seed: int = 42) -> List[Bar]:
    """Fixed synthetic 15m XAUUSD-like window (deterministic)."""
    rng = random.Random(seed)
    price = 2650.0
    ts = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    bars: List[Bar] = []
    for i in range(n):
        # small drift + mean-reverting noise to mimic intraday gold
        shock = rng.gauss(0, 1.8)
        mean_revert = (2655.0 - price) * 0.01
        delta = shock + mean_revert
        o = price
        c = max(1000.0, price + delta)
        wick_up = abs(rng.gauss(0, 1.2))
        wick_dn = abs(rng.gauss(0, 1.2))
        h = max(o, c) + wick_up
        l = min(o, c) - wick_dn
        v = 1000.0 + rng.random() * 500.0
        bars.append(Bar(ts=ts, open=o, high=h, low=l, close=c, volume=v))
        price = c
        ts = ts + timedelta(minutes=15)
        # skip weekend gap simply by continuing (synthetic window)
    return bars


def rsi(closes: List[float], period: int = 14) -> List[float]:
    """Wilder-style RSI; returns list same length as closes, NaN-padded."""
    out = [float("nan")] * len(closes)
    if len(closes) < period + 1:
        return out
    gains = []
    losses = []
    for i in range(1, period + 1):
        ch = closes[i] - closes[i - 1]
        gains.append(max(ch, 0.0))
        losses.append(max(-ch, 0.0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    def _rsi(ag: float, al: float) -> float:
        if al == 0:
            return 100.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))
    out[period] = _rsi(avg_gain, avg_loss)
    for i in range(period + 1, len(closes)):
        ch = closes[i] - closes[i - 1]
        avg_gain = (avg_gain * (period - 1) + max(ch, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-ch, 0.0)) / period
        out[i] = _rsi(avg_gain, avg_loss)
    return out


def max_drawdown(equity_curve: List[float]) -> float:
    peak = equity_curve[0]
    mdd = 0.0
    for v in equity_curve:
        if v > peak:
            peak = v
        dd = (peak - v) / peak if peak else 0.0
        if dd > mdd:
            mdd = dd
    return mdd * 100.0


def naive_persistence(closes: List[float]) -> dict:
    # predict next close = current close
    errs = []
    sq = []
    correct_dir = 0
    n = 0
    for i in range(1, len(closes) - 1):
        pred = closes[i]        # persistence forecast for i+1
        actual = closes[i + 1]
        err = abs(actual - pred)
        errs.append(err)
        sq.append((actual - pred) ** 2)
        # direction accuracy vs current bar
        pred_dir = 0.0  # persistence predicts no change
        actual_dir = actual - closes[i]
        # count flat-prediction as correct only when actual is flat; otherwise half-credit not used
        if actual_dir == 0 and pred_dir == 0:
            correct_dir += 1
        elif actual_dir == 0:
            correct_dir += 0
        else:
            # persistence has no directional edge; count as miss when market moves
            pass
        n += 1
    mae = sum(errs) / len(errs)
    rmse = math.sqrt(sum(sq) / len(sq))
    dir_acc = (correct_dir / n * 100.0) if n else 0.0
    return {"MAE": mae, "RMSE": rmse, "DirAcc_%": dir_acc, "n": n}


def buy_and_hold(closes: List[float]) -> dict:
    eq = [c / closes[0] for c in closes]
    net = (closes[-1] / closes[0] - 1.0) * 100.0
    mdd = max_drawdown(eq)
    # "win rate" as positive-close bars share (simple proxy)
    up = sum(1 for i in range(1, len(closes)) if closes[i] > closes[i - 1])
    win_rate = up / (len(closes) - 1) * 100.0
    return {"NetReturn_%": net, "MaxDD_%": mdd, "WinRate_%": win_rate, "Trades": 1}


def rsi_mean_reversion(closes: List[float], period: int = 14, os: float = 30.0, ob: float = 70.0) -> dict:
    r = rsi(closes, period)
    position = 0  # 0 flat, 1 long
    entry = 0.0
    equity = 1.0
    peak_equity = 1.0
    mdd = 0.0
    curve = [equity]
    wins = 0
    trades = 0
    for i in range(1, len(closes)):
        rv = r[i]
        rv_prev = r[i - 1]
        # mark-to-market
        if position == 1:
            ret = (closes[i] - closes[i - 1]) / closes[i - 1]
            equity *= (1.0 + ret)
        curve.append(equity)
        if equity > peak_equity:
            peak_equity = equity
        dd = (peak_equity - equity) / peak_equity if peak_equity else 0.0
        if dd > mdd:
            mdd = dd
        # signals on close
        if math.isnan(rv) or math.isnan(rv_prev):
            continue
        if position == 0 and rv_prev >= os and rv < os:
            position = 1
            entry = closes[i]
        elif position == 1 and rv_prev <= ob and rv > ob:
            # exit
            pnl = (closes[i] - entry) / entry
            trades += 1
            if pnl > 0:
                wins += 1
            position = 0
            entry = 0.0
    # close open position at end
    if position == 1:
        pnl = (closes[-1] - entry) / entry
        trades += 1
        if pnl > 0:
            wins += 1
        position = 0
    net = (equity - 1.0) * 100.0
    win_rate = (wins / trades * 100.0) if trades else 0.0
    return {"NetReturn_%": net, "MaxDD_%": mdd * 100.0, "WinRate_%": win_rate, "Trades": trades}


def fmt(v: float, w: int = 10) -> str:
    return f"{v:>{w}.4f}"


def main() -> None:
    bars = make_synthetic_xauusd_15m(n=500, seed=42)
    closes = [b.close for b in bars]
    start = bars[0].ts.isoformat()
    end = bars[-1].ts.isoformat()

    naive = naive_persistence(closes)
    bh = buy_and_hold(closes)
    rsi_mr = rsi_mean_reversion(closes, period=14, os=30.0, ob=70.0)

    print("FINRIX offline baseline comparison (synthetic 15m XAUUSD-like window)")
    print(f"Window: {start} -> {end}  ({len(bars)} bars, 15m)")
    print(f"Close start/end: {closes[0]:.2f} -> {closes[-1]:.2f}")
    print()
    print("== Forecast baseline (1-step close) ==")
    print(f"{'Model':<28} {'MAE':>10} {'RMSE':>10} {'DirAcc_%':>10} {'N':>8}")
    print(f"{'Naive Persistence':<28} {naive['MAE']:>10.4f} {naive['RMSE']:>10.4f} {naive['DirAcc_%']:>10.2f} {naive['n']:>8}")
    print()
    print("== Strategy baselines (same window) ==")
    print(f"{'Strategy':<28} {'NetRet_%':>10} {'MaxDD_%':>10} {'WinRate_%':>10} {'Trades':>8}")
    print(f"{'Buy-and-Hold':<28} {bh['NetReturn_%']:>10.4f} {bh['MaxDD_%']:>10.4f} {bh['WinRate_%']:>10.2f} {bh['Trades']:>8}")
    print(f"{'RSI Mean Reversion(14,30/70)':<28} {rsi_mr['NetReturn_%']:>10.4f} {rsi_mr['MaxDD_%']:>10.4f} {rsi_mr['WinRate_%']:>10.2f} {rsi_mr['Trades']:>8}")
    print()
    print("Notes:")
    print("- Synthetic deterministic window (seed=42); no API keys, no network, no GPU.")
    print("- Naive Persistence has no directional edge by construction (DirAcc ~0 when price moves).")
    print("- RSI MR is a simple long-only rule baseline, not a tuned FINRIX production strategy.")
    print("- Metrics are illustrative for comparison plumbing, not investment performance claims.")


if __name__ == "__main__":
    main()
