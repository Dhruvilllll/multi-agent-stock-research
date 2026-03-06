"""
research_agent.py
-----------------
Responsible ONLY for fetching raw data from yfinance.
No analysis. No interpretation. Just clean structured JSON.

Auto-adds .NS suffix for NSE tickers.
If ANY ticker fails → raises an exception to stop the pipeline.
"""

import yfinance as yf
from datetime import datetime, timedelta


# ── Ticker Formatting ──────────────────────────────────────────────────────────

def format_ticker(ticker: str) -> str:
    """
    Auto-append .NS suffix for NSE tickers if not already suffixed.
    e.g. 'TCS' → 'TCS.NS' | 'TCS.NS' → 'TCS.NS' | 'TCS.BO' → 'TCS.BO'
    """
    ticker = ticker.strip().upper()
    if not ticker.endswith(".NS") and not ticker.endswith(".BO"):
        ticker += ".NS"
    return ticker


# ── Single Stock Fetcher ───────────────────────────────────────────────────────

def fetch_stock_data(ticker: str) -> dict:
    """
    Fetch all raw data for a single ticker.
    Raises ValueError if data is unavailable or ticker is invalid.
    """
    formatted = format_ticker(ticker)
    stock = yf.Ticker(formatted)

    # ── Company Info ──
    try:
        info = stock.info or {}
    except Exception as e:
        raise ValueError(f"Could not fetch info for '{ticker}': {str(e)}")

    # Validate — yfinance returns a near-empty dict for invalid tickers
    if not info.get("regularMarketPrice") and not info.get("currentPrice"):
        raise ValueError(
            f"Ticker '{ticker}' ({formatted}) not found or no market data available. "
            f"Please check the ticker symbol and try again."
        )

    # ── Price History (6 months) ──
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=180)
    try:
        hist_df = stock.history(
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d")
        )
    except Exception as e:
        raise ValueError(f"Could not fetch price history for '{ticker}': {str(e)}")

    if hist_df.empty:
        raise ValueError(
            f"No historical price data found for '{ticker}' ({formatted}). "
            f"Please verify the ticker symbol."
        )

    price_history = [
        {
            "date":   str(idx.date()),
            "open":   round(float(row["Open"]),   2),
            "high":   round(float(row["High"]),   2),
            "low":    round(float(row["Low"]),    2),
            "close":  round(float(row["Close"]),  2),
            "volume": int(row["Volume"]),
        }
        for idx, row in hist_df.iterrows()
    ]

    # ── News ──
    news = []
    try:
        raw_news = stock.news or []
        for item in raw_news[:5]:
            content = item.get("content", {})
            title   = content.get("title", item.get("title", "No title"))
            pub     = content.get("pubDate", item.get("providerPublishTime", ""))
            if isinstance(pub, int):
                pub = datetime.fromtimestamp(pub).strftime("%Y-%m-%d")
            news.append({"headline": title, "date": pub})
    except Exception:
        news = []  # News is non-critical — don't fail the pipeline for it

    # ── Helper for safe value extraction ──
    def safe(key, default=None):
        val = info.get(key, default)
        if val in [None, "N/A", float("inf"), float("-inf")]:
            return default
        try:
            if isinstance(val, float):
                return round(val, 4)
        except Exception:
            pass
        return val

    # ── Build structured output ──
    return {
        "ticker":           ticker.upper(),
        "formatted_ticker": formatted,
        "company_name":     safe("longName", safe("shortName", ticker)),
        "sector":           safe("sector",   "N/A"),
        "industry":         safe("industry", "N/A"),
        "description":      (safe("longBusinessSummary") or "No description available.")[:500],

        # Price
        "current_price":    safe("currentPrice",       safe("regularMarketPrice")),
        "previous_close":   safe("previousClose"),
        "52_week_high":     safe("fiftyTwoWeekHigh"),
        "52_week_low":      safe("fiftyTwoWeekLow"),
        "average_volume":   safe("averageVolume"),
        "beta":             safe("beta"),

        # Fundamentals
        "market_cap":       safe("marketCap"),
        "pe_ratio":         safe("trailingPE"),
        "forward_pe":       safe("forwardPE"),
        "pb_ratio":         safe("priceToBook"),
        "eps":              safe("trailingEps"),
        "book_value":       safe("bookValue"),
        "dividend_yield":   safe("dividendYield"),
        "revenue":          safe("totalRevenue"),
        "net_income":       safe("netIncomeToCommon"),
        "profit_margin":    safe("profitMargins"),
        "roe":              safe("returnOnEquity"),
        "debt_to_equity":   safe("debtToEquity"),

        # History & News
        "price_history":    price_history,
        "recent_news":      news,
    }


# ── Research Agent Entry Point ─────────────────────────────────────────────────

def run_research_agent(tickers: list) -> dict:
    """
    Run research for a list of tickers.
    If ANY ticker fails → raises ValueError immediately (stops the pipeline).

    Returns:
        {
            "stocks":    { "TCS": {...}, "INFY": {...} },
            "timestamp": "2024-01-01T12:00:00"
        }
    """
    if not tickers:
        raise ValueError("No tickers provided.")

    results = {}

    for ticker in tickers:
        print(f"[RESEARCH] Fetching data for {ticker}...")
        # Any failure here raises ValueError → pipeline stops
        data = fetch_stock_data(ticker)
        results[ticker.upper()] = data
        print(f"[RESEARCH] ✅ {ticker} — {data['company_name']} | ₹{data['current_price']}")

    return {
        "stocks":    results,
        "timestamp": datetime.now().isoformat(),
    }