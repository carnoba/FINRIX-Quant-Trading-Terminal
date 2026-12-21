# Offline Baseline Comparison (FINRIX)

Reproducible, zero-dependency baseline check. No paid API keys, no network, no Modal GPU.

## How to run

```bash
python benchmarks/baseline_eval.py
```

## Test window (fixed)

- Instrument: XAUUSD-like (synthetic)
- Timeframe: 15m
- Bars: 500
- Window: 2026-01-05T00:00:00+00:00 -> 2026-01-10T04:45:00+00:00
- Close (start/end): 2649.79 -> 2639.48
- Data source: **deterministic synthetic random-walk** (seed=42), generated inside the script for offline reproducibility. This is explicitly not live market data.

## Results

### Forecast baseline (1-step close)

| Model | MAE | RMSE | DirAcc_% | N |
|---|---:|---:|---:|---:|
| Naive Persistence | 1.4370 | 1.7970 | 0.00 | 498 |

Naive Persistence predicts next close = current close. It has no directional edge by construction (direction accuracy is ~0 when price moves).

### Strategy baselines (same window)

| Strategy | NetRet_% | MaxDD_% | WinRate_% | Trades |
|---|---:|---:|---:|---:|
| Buy-and-Hold | -0.3892 | 1.7203 | 48.90 | 1 |
| RSI Mean Reversion (14, 30/70) | -0.1081 | 1.6156 | 50.00 | 2 |

## Assumptions and notes

- Synthetic deterministic window (seed=42); no API keys, no network, no GPU.
- RSI Mean Reversion is a simple long-only rule baseline (enter on RSI crossing below 30, exit on crossing above 70), not a tuned FINRIX production strategy.
- No spread/slippage/fees modeled in this offline comparison; the main FINRIX timemachine applies 1.5-pip spread and slippage.
- Metrics are illustrative for comparison plumbing and reproducibility, not investment performance claims.
- For live/data-backed evaluation, run the FINRIX terminal backtester (option 7) on real cached market data.
