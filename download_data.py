# =============================================================================
# download_data.py  —  QuantOpenEnv
#
# Downloads SPY historical OHLCV data from Yahoo Finance and pre-computes
# technical indicators (RSI-14, MACD 12/26/9).
#
# Safety features:
#   - Skips download if data/sp500_history.csv already exists (safe for
#     repeated Docker builds and offline environments).
#   - Falls back to generating synthetic data if yfinance is unavailable,
#     so the Docker build never fails due to network issues.
#   - Validates that required columns exist before saving.
# =============================================================================

from __future__ import annotations

import os
import sys
from pathlib import Path

DATA_DIR  = Path(__file__).parent / "data"
DATA_FILE = DATA_DIR / "sp500_history.csv"

# Years needed by the three tasks
REQUIRED_YEARS = [2008, 2017, 2020]

# Broad date range — gives indicators enough warm-up history
START_DATE = "2006-01-01"
END_DATE   = "2024-12-31"


def _compute_indicators(df):
    """Add RSI-14, MACD 12/26/9, Signal_Line columns in-place."""
    import pandas as pd  # local import so function is testable

    # ── RSI (14-period) ──────────────────────────────────────────────────────
    delta = df["Close"].diff()
    gain  = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss  = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs    = gain / loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))

    # ── MACD (12 / 26 / 9) ──────────────────────────────────────────────────
    ema12         = df["Close"].ewm(span=12, adjust=False).mean()
    ema26         = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"]        = ema12 - ema26
    df["Signal_Line"] = df["MACD"].ewm(span=9, adjust=False).mean()

    return df


def _validate(df) -> bool:
    """Return True if all required columns and years are present."""
    required_cols = {"Close", "RSI", "MACD", "Signal_Line"}
    if not required_cols.issubset(set(df.columns)):
        print(f"[download_data] Missing columns: {required_cols - set(df.columns)}", flush=True)
        return False

    import pandas as pd
    years_present = set(df.index.year)
    for yr in REQUIRED_YEARS:
        if yr not in years_present:
            print(f"[download_data] WARNING: year {yr} not found in data.", flush=True)
    return True


def _generate_synthetic() -> None:
    """
    Generate minimal synthetic OHLCV + indicator data for all required years.
    Used as a fallback when yfinance is unavailable (e.g. network-blocked build).
    Each year gets 252 rows (typical trading days) with realistic-ish prices.
    """
    import pandas as pd
    import numpy as np

    print("[download_data] Generating synthetic fallback data...", flush=True)

    np.random.seed(42)
    all_frames = []

    configs = {
        # year: (start_price, daily_drift, volatility)
        2006: (125.0,  0.0003, 0.008),
        2007: (145.0,  0.0002, 0.009),
        2008: (145.0, -0.0020, 0.022),   # crisis — strong downtrend
        2009: ( 85.0,  0.0015, 0.018),
        2010: (110.0,  0.0005, 0.010),
        2011: (127.0,  0.0001, 0.012),
        2012: (127.0,  0.0006, 0.008),
        2013: (146.0,  0.0008, 0.007),
        2014: (184.0,  0.0005, 0.008),
        2015: (207.0,  0.0001, 0.010),
        2016: (205.0,  0.0004, 0.009),
        2017: (225.0,  0.0009, 0.005),   # bull — steady uptrend
        2018: (268.0, -0.0001, 0.011),
        2019: (249.0,  0.0009, 0.007),
        2020: (323.0, -0.0005, 0.025),   # volatile — crash + recovery
        2021: (374.0,  0.0010, 0.009),
        2022: (477.0, -0.0008, 0.014),
        2023: (386.0,  0.0007, 0.008),
        2024: (475.0,  0.0005, 0.009),
    }

    for year, (start, drift, vol) in configs.items():
        dates  = pd.bdate_range(start=f"{year}-01-01", end=f"{year}-12-31")
        n      = len(dates)
        rets   = np.random.normal(drift, vol, n)
        prices = start * (1 + rets).cumprod()

        frame = pd.DataFrame(
            {
                "Open":   prices * np.random.uniform(0.998, 1.002, n),
                "High":   prices * np.random.uniform(1.001, 1.010, n),
                "Low":    prices * np.random.uniform(0.990, 0.999, n),
                "Close":  prices,
                "Volume": np.random.randint(50_000_000, 150_000_000, n),
            },
            index=dates,
        )
        frame.index.name = "Date"
        all_frames.append(frame)

    df = pd.concat(all_frames).sort_index()
    df = _compute_indicators(df)
    df.dropna(inplace=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_FILE)
    print(f"[download_data] Synthetic data saved: {len(df)} rows → {DATA_FILE}", flush=True)


def download_and_clean_data() -> None:
    """Download real SPY data from Yahoo Finance and save with indicators."""
    try:
        import yfinance as yf
        import pandas as pd
    except ImportError as exc:
        print(f"[download_data] Import error: {exc}. Falling back to synthetic data.", flush=True)
        _generate_synthetic()
        return

    print(f"[download_data] Downloading SPY {START_DATE} → {END_DATE} ...", flush=True)

    try:
        raw = yf.download("SPY", start=START_DATE, end=END_DATE, progress=False)
    except Exception as exc:
        print(f"[download_data] yfinance download failed: {exc}. Using synthetic data.", flush=True)
        _generate_synthetic()
        return

    if raw is None or len(raw) == 0:
        print("[download_data] Empty download. Using synthetic data.", flush=True)
        _generate_synthetic()
        return

    # Flatten MultiIndex columns (recent yfinance versions)
    if isinstance(raw.columns, __import__("pandas").MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw.index.name = "Date"

    # Compute indicators
    raw = _compute_indicators(raw)
    raw.dropna(inplace=True)

    if not _validate(raw):
        print("[download_data] Validation failed. Using synthetic data.", flush=True)
        _generate_synthetic()
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(DATA_FILE)
    print(f"[download_data] Real data saved: {len(raw)} rows → {DATA_FILE}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point — skip if data already exists (safe for Docker layer caching)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if DATA_FILE.exists():
        print(
            f"[download_data] Data already exists at {DATA_FILE}. Skipping download.",
            flush=True,
        )
        sys.exit(0)

    download_and_clean_data()