#!/usr/bin/env python3
"""
SEC Regulation SHO - Failed to Deliver (FTD) Monitor
Tracks NASDAQ and NYSE stocks with high fail-to-deliver counts.

Data source: SEC NSCC CNS Fails-to-Deliver data (bi-monthly)
URL: https://www.sec.gov/files/data/fails-deliver-data/cnsfails{YYYYMM}{a|b}.zip
"""

import io
import os
import sys
import zipfile
import argparse
import datetime
import urllib.request
import urllib.error
from collections import defaultdict

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SEC_BASE_URL = "https://www.sec.gov/files/data/fails-deliver-data"
NASDAQ_SCREENER = (
    "https://api.nasdaq.com/api/screener/stocks"
    "?tableonly=true&limit=10000&exchange={exchange}"
)
REQUEST_HEADERS = {
    "User-Agent": "FTD-Monitor/1.0 research@example.com",
    "Accept-Encoding": "gzip, deflate",
}

# ---------------------------------------------------------------------------
# SEC FTD download helpers
# ---------------------------------------------------------------------------

def _ftd_url(year: int, month: int, half: str) -> str:
    """Return SEC ZIP URL for a given year/month/half (a=first, b=second)."""
    return f"{SEC_BASE_URL}/cnsfails{year:04d}{month:02d}{half}.zip"


def _fetch_url(url: str) -> bytes:
    req = urllib.request.Request(url, headers=REQUEST_HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def _parse_ftd_zip(data: bytes) -> "pd.DataFrame | list[dict]":
    """
    Parse a SEC FTD zip file.
    Columns: SETTLEMENT DATE | CUSIP | SYMBOL | QUANTITY (FAILS) | DESCRIPTION | PRICE
    Returns a DataFrame if pandas is available, otherwise list of dicts.
    """
    rows = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            with zf.open(name) as f:
                for line in io.TextIOWrapper(f, encoding="latin-1"):
                    line = line.rstrip("\r\n")
                    parts = line.split("|")
                    if len(parts) < 5:
                        continue
                    # Skip header row
                    if parts[0].strip().upper() in ("SETTLEMENT DATE", "SETTLEDATE", "DATE"):
                        continue
                    try:
                        qty = int(parts[3].strip())
                    except ValueError:
                        continue
                    try:
                        price = float(parts[5].strip()) if len(parts) > 5 and parts[5].strip() not in (".", "") else 0.0
                    except ValueError:
                        price = 0.0
                    rows.append({
                        "settle_date": parts[0].strip(),
                        "cusip":       parts[1].strip(),
                        "symbol":      parts[2].strip().upper(),
                        "quantity":    qty,
                        "description": parts[4].strip(),
                        "price":       price,
                    })
    if HAS_PANDAS:
        df = pd.DataFrame(rows)
        if not df.empty:
            df["settle_date"] = pd.to_datetime(df["settle_date"], format="%Y%m%d", errors="coerce")
            df["value_at_risk"] = df["quantity"] * df["price"]
        return df
    return rows


def download_ftd(year: int, month: int, half: str, cache_dir: str = ".ftd_cache") -> "pd.DataFrame | list":
    """Download and parse one FTD file, caching locally."""
    os.makedirs(cache_dir, exist_ok=True)
    fname = os.path.join(cache_dir, f"cnsfails{year:04d}{month:02d}{half}.zip")
    if not os.path.exists(fname):
        url = _ftd_url(year, month, half)
        print(f"  Downloading {url} ...", end=" ", flush=True)
        try:
            data = _fetch_url(url)
            with open(fname, "wb") as fh:
                fh.write(data)
            print("OK")
        except urllib.error.HTTPError as e:
            print(f"NOT FOUND ({e.code})")
            return pd.DataFrame() if HAS_PANDAS else []
        except Exception as e:
            print(f"ERROR ({e})")
            return pd.DataFrame() if HAS_PANDAS else []
    else:
        data = open(fname, "rb").read()
    return _parse_ftd_zip(data)


def get_recent_ftd_periods(n: int = 2) -> list[tuple[int, int, str]]:
    """
    Return the n most recent FTD reporting periods as (year, month, half) tuples.
    The SEC releases: first-half data at end of month, second-half ~15th of next month.
    """
    today = datetime.date.today()
    periods = []
    # Walk back through recent months
    year, month = today.year, today.month
    for _ in range(n + 3):  # extra buffer in case some files aren't out yet
        for half in ("b", "a"):
            periods.append((year, month, half))
        month -= 1
        if month == 0:
            month = 12
            year -= 1
    return periods[:n]


# ---------------------------------------------------------------------------
# Exchange ticker lists
# ---------------------------------------------------------------------------

def _fetch_nasdaq_api_tickers(exchange: str, cache_dir: str) -> set[str]:
    """Fetch ticker list from NASDAQ screener API."""
    fname = os.path.join(cache_dir, f"{exchange}_tickers.txt")
    if os.path.exists(fname):
        age = datetime.datetime.now().timestamp() - os.path.getmtime(fname)
        if age < 86400:  # cache for 24h
            with open(fname) as f:
                return set(line.strip() for line in f if line.strip())

    url = NASDAQ_SCREENER.format(exchange=exchange)
    print(f"  Fetching {exchange.upper()} tickers ...", end=" ", flush=True)
    headers = {**REQUEST_HEADERS, "Accept": "application/json, text/plain, */*"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            import json
            payload = json.loads(resp.read().decode())
        rows = payload.get("data", {}).get("table", {}).get("rows", [])
        tickers = {r["symbol"].strip().upper() for r in rows if r.get("symbol")}
        print(f"{len(tickers)} symbols")
        with open(fname, "w") as f:
            f.write("\n".join(sorted(tickers)))
        return tickers
    except Exception as e:
        print(f"ERROR ({e})")
        return set()


def get_exchange_tickers(cache_dir: str = ".ftd_cache") -> dict[str, set[str]]:
    """Return {exchange_name: set_of_tickers} for NASDAQ and NYSE."""
    os.makedirs(cache_dir, exist_ok=True)
    return {
        "NASDAQ": _fetch_nasdaq_api_tickers("nasdaq", cache_dir),
        "NYSE":   _fetch_nasdaq_api_tickers("nyse",   cache_dir),
    }


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def top_ftd(df: "pd.DataFrame", exchange_tickers: dict, n: int = 25) -> "pd.DataFrame":
    """Return top-n FTD rows filtered to NASDAQ/NYSE stocks."""
    if df.empty:
        return df
    all_exch = set()
    sym_to_exch: dict[str, str] = {}
    for exch, tickers in exchange_tickers.items():
        for t in tickers:
            all_exch.add(t)
            sym_to_exch[t] = exch

    filtered = df[df["symbol"].isin(all_exch)].copy()
    filtered["exchange"] = filtered["symbol"].map(sym_to_exch)
    top = filtered.sort_values("quantity", ascending=False).head(n)
    return top[["symbol", "description", "exchange", "quantity", "price", "value_at_risk", "settle_date"]]


def aggregate_periods(dfs: list) -> "pd.DataFrame":
    """Combine multiple period DataFrames and sum quantities per symbol."""
    if not dfs:
        return pd.DataFrame()
    combined = pd.concat(dfs, ignore_index=True)
    return combined


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _fmt_num(n: float) -> str:
    if n >= 1_000_000:
        return f"{n/1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(int(n))


def print_table(df: "pd.DataFrame", title: str) -> None:
    print(f"\n{'='*78}")
    print(f"  {title}")
    print(f"{'='*78}")
    if df.empty:
        print("  No data available.")
        return
    header = f"{'#':>3}  {'SYMBOL':<10} {'EXCHANGE':<8} {'FAILS':>12} {'PRICE':>8} {'VALUE @ RISK':>14}  DESCRIPTION"
    print(header)
    print("-" * 78)
    for i, (_, row) in enumerate(df.iterrows(), 1):
        price_str = f"${row['price']:.2f}" if row['price'] > 0 else "  N/A "
        var_str   = f"${_fmt_num(row['value_at_risk'])}" if row['value_at_risk'] > 0 else "  N/A"
        desc = row['description'][:32] if len(row['description']) > 32 else row['description']
        print(f"{i:>3}  {row['symbol']:<10} {row.get('exchange',''):<8} "
              f"{_fmt_num(row['quantity']):>12} {price_str:>8} {var_str:>14}  {desc}")


def print_trend(df_all: "pd.DataFrame", exchange_tickers: dict, n: int = 15) -> None:
    """Show symbols whose FTD quantity increased the most between oldest and newest period."""
    if df_all.empty or "settle_date" not in df_all.columns:
        return
    all_exch = {t for tickers in exchange_tickers.values() for t in tickers}
    df_all = df_all[df_all["symbol"].isin(all_exch)].copy()
    dates = sorted(df_all["settle_date"].dropna().unique())
    if len(dates) < 2:
        return
    oldest, newest = dates[0], dates[-1]
    old_grp = df_all[df_all["settle_date"] == oldest].groupby("symbol")["quantity"].sum()
    new_grp = df_all[df_all["settle_date"] == newest].groupby("symbol")["quantity"].sum()
    trend = pd.DataFrame({"old": old_grp, "new": new_grp}).fillna(0)
    trend["delta"] = trend["new"] - trend["old"]
    trend["pct"]   = ((trend["new"] - trend["old"]) / (trend["old"] + 1) * 100).round(1)
    trend = trend[trend["new"] > 0].sort_values("delta", ascending=False).head(n)

    print(f"\n{'='*78}")
    print(f"  TREND: Largest FTD Increase  ({oldest.date()} → {newest.date()})")
    print(f"{'='*78}")
    header = f"{'#':>3}  {'SYMBOL':<12} {'PREV FAILS':>12} {'CURR FAILS':>12} {'DELTA':>12} {'CHG%':>8}"
    print(header)
    print("-" * 78)
    for i, (sym, row) in enumerate(trend.iterrows(), 1):
        print(f"{i:>3}  {sym:<12} {_fmt_num(row['old']):>12} {_fmt_num(row['new']):>12} "
              f"{_fmt_num(row['delta']):>12} {row['pct']:>7.1f}%")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Monitor SEC Reg SHO Failed-to-Deliver stocks (NASDAQ/NYSE)"
    )
    parser.add_argument(
        "--periods", type=int, default=2,
        help="Number of recent FTD reporting periods to download (default: 2)"
    )
    parser.add_argument(
        "--top", type=int, default=25,
        help="Number of top FTD stocks to display (default: 25)"
    )
    parser.add_argument(
        "--exchange", choices=["NASDAQ", "NYSE", "ALL"], default="ALL",
        help="Filter by exchange (default: ALL)"
    )
    parser.add_argument(
        "--min-fails", type=int, default=0,
        help="Minimum fail quantity to include (default: 0)"
    )
    parser.add_argument(
        "--cache-dir", default=".ftd_cache",
        help="Directory for caching downloaded files (default: .ftd_cache)"
    )
    parser.add_argument(
        "--trend", action="store_true",
        help="Show trend analysis (FTD change between oldest and newest period)"
    )
    parser.add_argument(
        "--year", type=int, default=None,
        help="Specific year to fetch (use with --month)"
    )
    parser.add_argument(
        "--month", type=int, default=None,
        help="Specific month to fetch (1-12, use with --year)"
    )
    args = parser.parse_args()

    if not HAS_PANDAS:
        print("ERROR: pandas is required. Install with: pip install pandas")
        sys.exit(1)

    print("\nSEC Regulation SHO - Failed to Deliver Monitor")
    print("=" * 78)

    # Determine which periods to fetch
    if args.year and args.month:
        periods = [(args.year, args.month, "a"), (args.year, args.month, "b")]
    else:
        periods = get_recent_ftd_periods(args.periods)

    print(f"\nFetching {len(periods)} FTD period(s)...")
    dfs = []
    for year, month, half in periods:
        label = f"{year}-{month:02d}-{'1st' if half == 'a' else '2nd'} half"
        print(f"\n[{label}]")
        df = download_ftd(year, month, half, args.cache_dir)
        if HAS_PANDAS and not df.empty:
            print(f"  Loaded {len(df):,} records, {df['symbol'].nunique():,} unique symbols")
            dfs.append(df)

    if not dfs:
        print("\nNo FTD data could be loaded. Check network or try --year/--month flags.")
        sys.exit(1)

    print(f"\nFetching exchange ticker lists...")
    all_exchange_tickers = get_exchange_tickers(args.cache_dir)

    # Filter by requested exchange
    if args.exchange != "ALL":
        exchange_tickers = {args.exchange: all_exchange_tickers.get(args.exchange, set())}
    else:
        exchange_tickers = all_exchange_tickers

    total_exchange_syms = sum(len(v) for v in exchange_tickers.values())
    print(f"  Exchange universe: {total_exchange_syms:,} symbols")

    # Use the most recent period for the main table
    latest_df = dfs[-1]
    if args.min_fails > 0:
        latest_df = latest_df[latest_df["quantity"] >= args.min_fails]

    settle_dates = latest_df["settle_date"].dropna().unique()
    date_str = ", ".join(str(d.date()) for d in sorted(settle_dates)) if len(settle_dates) else "unknown"

    top = top_ftd(latest_df, exchange_tickers, n=args.top)
    print_table(top, f"Top {args.top} Failed-to-Deliver Stocks  |  Settlement: {date_str}")

    if args.trend and len(dfs) >= 2:
        combined = aggregate_periods(dfs)
        print_trend(combined, exchange_tickers, n=15)

    print(f"\n{'='*78}")
    print("Data source: SEC NSCC CNS Fails-to-Deliver  |  https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data")
    print(f"{'='*78}\n")


if __name__ == "__main__":
    main()
