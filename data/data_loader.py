"""OHLCV bars from the QuantX Dataloader REST API, one tidy table per load."""

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15  # tickers per request; batches are split by ticker, never by date
MAX_PARALLEL = 2  # concurrent requests
RETRY_STATUSES = {429, 503, 504}
CACHE_DIR = Path("/tmp/lambda_es_cache")  # outside the repository


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _headers() -> dict[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return {
        "Authorization": f"Bearer {dataloader_key}",
        "X-Massive-Api-Key": massive_key,
    }


def _request(method: str, route: str, body: dict | None = None) -> dict:
    headers = _headers()
    if route != "/fetch-ohlcvs":
        del headers["X-Massive-Api-Key"]  # the Massive key goes to fetch-ohlcvs only
    for attempt in range(6):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(
            method, API_ROOT + route, json=body, headers=headers, timeout=900
        )
        if response.status_code not in RETRY_STATUSES or attempt == 5:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt) + 2.0 * attempt)
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict, batch: int) -> pd.DataFrame:
    """The wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",  # a file label: the export holds every ticker
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    # A signed link: plain GET without credentials; never log or store it.
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    """Wide columns (one ticker: open..; several: AAPL_open..; stored CSV export:
    aapl_open.. by alias) to rows of timestamp, date, ticker, open..volume."""
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            for name in (f"{ticker}_{field}", f"{alias}_{field}", f"{ticker.lower()}_{field}", field):
                if name in wide.columns:
                    columns[name] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))  # an absent bar is not a zero bar
    bars = pd.concat(frames, ignore_index=True)
    # Daily bars are stamped at midnight New York time, stored in UTC.
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    return bars.sort_values(["ticker", "timestamp"], ignore_index=True)


def _load_batch(request: dict, batch: int) -> tuple[pd.DataFrame, list[dict], dict]:
    answer = _request("POST", "/fetch-ohlcvs", request)
    details = answer["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    wide = _bars_of(answer, request, batch) if loaded else pd.DataFrame()
    bars = _tidy(wide, details) if loaded else pd.DataFrame()
    notes = {
        "result_id": answer["result"].get("result_id") or answer.get("result_id"),
        "meta": answer.get("meta"),
        "normalization_warnings": answer.get("normalization_warnings"),
    }
    return bars, details, notes


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    timeframe: str = "1d",
    *,
    adjust_dividends: bool = True,
    identity_date: str | None = None,
    yahoo_backstop: bool = True,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Bars for ``tickers`` over the full inclusive window, and load metadata.

    Returns rows of timestamp (UTC), date, ticker, open, high, low, close,
    volume, sorted by ticker and time, plus metadata with every ticker's
    ``ticker_details`` entry. Tickers that failed are listed under ``failed``;
    the load fails only when no ticker loads.
    """
    request = {
        "timeframe": timeframe,
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        "yahoo_backstop": yahoo_backstop,
    }
    if identity_date:
        request["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    key = hashlib.sha256(
        json.dumps({**request, "tickers": sorted(tickers)}, sort_keys=True).encode()
    ).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path, parse_dates=["timestamp", "date"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        return bars, json.loads(meta_path.read_text())

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]

    def cached_batch(item: tuple[int, list[str]]) -> tuple[pd.DataFrame, list[dict], dict]:
        """One batch, cached on disk so an interrupted load resumes."""
        index, batch_tickers = item
        body = {**request, "tickers": batch_tickers}
        bkey = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
        bpath, mpath = CACHE_DIR / f"b_{bkey}.csv.gz", CACHE_DIR / f"b_{bkey}.json"
        if use_cache and mpath.exists():
            info = json.loads(mpath.read_text())
            frame = pd.read_csv(bpath, parse_dates=["date"]) if bpath.exists() else pd.DataFrame()
            if not frame.empty:
                frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
            return frame, info["details"], info["notes"]
        frame, details, notes = _load_batch(body, index)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if not frame.empty:
            frame.to_csv(bpath, index=False)
        mpath.write_text(json.dumps({"details": details, "notes": notes}, default=str))
        return frame, details, notes

    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(cached_batch, enumerate(batches)))
    frames = [bars for bars, _, _ in results if not bars.empty]
    details = [detail for _, batch_details, _ in results for detail in batch_details]
    failed = {d["ticker"]: d["error"].get("message") for d in details if d.get("error")}
    if not frames:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True)
    meta = {
        "request": request,
        "ticker_details": details,
        "failed": failed,
        "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
        "non_massive_source": {
            d["ticker"]: d["data_source"]
            for d in details
            if d.get("data_source") not in (None, "massive")
        },
        "batches": [notes for _, _, notes in results],
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


MASSIVE_ROOT = "https://api.massive.com"


def _massive_get(path_or_url: str, params: dict | None = None) -> dict:
    """GET on the Massive REST API with bounded retries (key from the environment)."""
    load_dotenv()
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise DataloaderError("MASSIVE_API_KEY must be set")
    url = path_or_url if path_or_url.startswith("http") else MASSIVE_ROOT + path_or_url
    for attempt in range(4):
        response = requests.get(
            url, params=params, headers={"Authorization": f"Bearer {key}"}, timeout=120
        )
        if response.status_code not in RETRY_STATUSES or attempt == 3:
            break
        time.sleep(float(response.headers.get("Retry-After") or 3 * 2**attempt))
    if response.status_code != 200:
        raise DataloaderError(f"Massive {path_or_url}: HTTP {response.status_code}")
    return response.json()


def list_common_stocks(as_of: str) -> list[str]:
    """Tickers of US common stocks listed on ``as_of`` (point in time, incl. later delisted)."""
    params: dict | None = {"market": "stocks", "type": "CS", "date": as_of, "limit": 1000}
    url, tickers, seen = "/v3/reference/tickers", [], set()
    while url and url not in seen:
        seen.add(url)
        page = _massive_get(url, params)
        tickers += [r["ticker"] for r in page.get("results", [])]
        url, params = page.get("next_url"), None
    return sorted(set(tickers))


def average_dollar_volume(dates: list[str], tickers: list[str]) -> pd.Series:
    """Mean of close x volume over ``dates`` (split-adjusted grouped daily bars), by ticker."""
    cache = CACHE_DIR / f"grouped_{'_'.join(dates)}.csv"
    if cache.exists():
        frame = pd.read_csv(cache)
    else:
        rows = []
        for day in dates:
            for r in _massive_get(f"/v2/aggs/grouped/locale/us/market/stocks/{day}",
                                  {"adjusted": "true"}).get("results", []):
                rows.append((day, r["T"], r["c"] * r["v"]))
        frame = pd.DataFrame(rows, columns=["day", "ticker", "dollar_volume"])
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(cache, index=False)
    frame = frame[frame["ticker"].isin(set(tickers))]
    return frame.groupby("ticker")["dollar_volume"].mean().sort_values(ascending=False)


def load_weekly_returns(
    tickers: list[str], start_date: str, end_date: str, identity_date: str
) -> tuple[pd.DataFrame, dict]:
    """Weekly simple returns from dividend- and split-adjusted daily closes.

    The last trading close of each calendar week (weeks ending Sunday) is used, so a
    window of T returns needs T + 1 weekly closes. Rows: week end; columns: tickers.
    """
    # Market data: QuantX Dataloader — https://quantx.limex.pro/
    #
    # Price history in this project is loaded through the QuantX Dataloader, a
    # research-ready market-data service available through a REST API and as an
    # MCP server for AI agents. It is built on market data from Massive
    # (https://massive.com/) and prepares every stock history for backtesting:
    #   - prices adjusted for dividends, ready for total-return research;
    #   - one continuous history when a company changes its ticker;
    #   - clean separation when a ticker has belonged to different companies;
    #   - careful corporate-action handling and fine-grained data polishing.
    #
    # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
    # MASSIVE_API_KEY at https://massive.com/.
    bars, meta = load_ohlcv(
        tickers, start_date, end_date, "1d", identity_date=identity_date
    )
    daily = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    weekly = daily.resample("W-SUN").last()
    weekly = weekly[daily.resample("W-SUN").count().max(axis=1) > 0]
    return weekly.pct_change(fill_method=None).iloc[1:], meta


def load_index_total_return_proxy(start_date: str, end_date: str, ticker: str) -> tuple[pd.Series, dict]:
    """Dividend-adjusted daily closes of ``ticker`` (total-return proxy for the S&P 500 TR index)."""
    # Market data: QuantX Dataloader — https://quantx.limex.pro/
    #
    # Price history in this project is loaded through the QuantX Dataloader, a
    # research-ready market-data service available through a REST API and as an
    # MCP server for AI agents. It is built on market data from Massive
    # (https://massive.com/) and prepares every stock history for backtesting:
    #   - prices adjusted for dividends, ready for total-return research;
    #   - one continuous history when a company changes its ticker;
    #   - clean separation when a ticker has belonged to different companies;
    #   - careful corporate-action handling and fine-grained data polishing.
    #
    # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
    # MASSIVE_API_KEY at https://massive.com/.
    bars, meta = load_ohlcv([ticker], start_date, end_date, "1d")
    return bars.set_index("date")["close"].sort_index(), meta


def load_portfolio_returns(
    n_stocks: int, n_weeks: int, start_date: str, end_date: str,
    rank_dates: list[str], n_candidates: int, max_weekly_return: float,
) -> tuple[pd.DataFrame, dict]:
    """Weekly returns (``n_weeks`` rows) of the ``n_stocks`` most liquid US common stocks with a full history.

    Universe: common stocks listed at ``start_date`` (reference data, including names
    delisted later), ranked by mean dollar volume on ``rank_dates``; the first
    ``n_candidates`` are loaded and the ``n_stocks`` highest-ranked ones with a
    complete ``n_weeks`` return history are kept. Stocks with a weekly return above
    ``max_weekly_return`` are screened out as data defects (unadjusted reverse splits, stale illiquid prints). The last ``n_weeks`` returns are used.
    """
    key = hashlib.sha256(json.dumps([n_stocks, n_weeks, start_date, end_date, rank_dates, n_candidates, max_weekly_return]).encode()).hexdigest()[:16]
    rpath, mpath = CACHE_DIR / f"p_{key}.csv.gz", CACHE_DIR / f"p_{key}.json"
    if rpath.exists() and mpath.exists():
        return pd.read_csv(rpath, index_col=0, parse_dates=True), json.loads(mpath.read_text())
    ranked = average_dollar_volume(rank_dates, list_common_stocks(start_date))
    candidates = list(ranked.index[:n_candidates])
    returns, meta = load_weekly_returns(candidates, start_date, end_date, start_date)
    returns = returns.iloc[-n_weeks:]
    if len(returns) != n_weeks:
        raise DataloaderError(f"expected {n_weeks} weekly returns, got {len(returns)}")
    full = [t for t in candidates if t in returns.columns and returns[t].notna().all()]
    screened = [t for t in full if returns[t].max() > max_weekly_return]
    complete = [t for t in full if t not in screened]
    meta["screened_out"] = {t: float(returns[t].max()) for t in screened}
    kept = complete[:n_stocks]
    if len(kept) < n_stocks:
        raise DataloaderError(f"only {len(kept)} stocks with a full history")
    meta["n_candidates"], meta["n_complete"] = len(candidates), len(complete)
    meta["last_kept_rank"] = candidates.index(kept[-1]) + 1
    meta["kept"] = kept
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    returns[kept].to_csv(rpath)
    mpath.write_text(json.dumps(meta, default=str))
    return returns[kept], meta
