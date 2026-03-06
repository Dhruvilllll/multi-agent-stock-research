"""
analysis_agent.py
-----------------
Responsible for interpreting raw research data.
Two layers:
  1. Python layer  → computes statistical metrics (MA, RSI, Volatility, etc.)
  2. LLM layer     → HuggingFace Inference API interprets metrics per stock + cross-stock comparison

HF_TOKEN is read from environment variable (set as a Space Secret on HuggingFace).
If the API call fails → raises an exception to stop the pipeline.
"""

import os
import json
import math
import requests
import numpy as np


# ── Configuration ──────────────────────────────────────────────────────────────

HF_MODEL   = "mistralai/Mistral-7B-Instruct-v0.3"
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"


# ── HuggingFace Inference Client ───────────────────────────────────────────────

def call_llm(prompt: str, system: str = "", max_tokens: int = 600) -> str:
    """
    Send a prompt to HuggingFace Inference API and return the response text.
    Reads HF_TOKEN from environment variable.
    Raises RuntimeError if the API call fails.
    """
    token = os.environ.get("HF_TOKEN", "")

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # Format as Mistral instruct prompt
    if system:
        formatted_prompt = f"<s>[INST] {system}\n\n{prompt} [/INST]"
    else:
        formatted_prompt = f"<s>[INST] {prompt} [/INST]"

    payload = {
        "inputs": formatted_prompt,
        "parameters": {
            "max_new_tokens":   max_tokens,
            "temperature":      0.3,
            "return_full_text": False,
        },
    }

    try:
        response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()

        if isinstance(result, list) and result:
            return result[0].get("generated_text", "").strip()
        raise RuntimeError("Unexpected response format from HuggingFace Inference API.")

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "HuggingFace Inference API timed out. "
            "The model may be loading — please try again in a moment."
        )
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response else "unknown"
        if status == 503:
            raise RuntimeError(
                "HuggingFace model is currently loading. "
                "Please wait 20-30 seconds and try again."
            )
        elif status == 401:
            raise RuntimeError(
                "Invalid or missing HF_TOKEN. "
                "Please set a valid HuggingFace token as a Space Secret."
            )
        raise RuntimeError(f"HuggingFace API error {status}: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"LLM call failed: {str(e)}")


# ── Helper ─────────────────────────────────────────────────────────────────────

def safe_float(val, default=0.0) -> float:
    """Safely convert a value to float, returning default on failure."""
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


# ── Python Stats Layer ─────────────────────────────────────────────────────────

def compute_rsi(closes: np.ndarray, period: int = 14) -> float:
    """Compute RSI for a given period."""
    if len(closes) < period + 1:
        return 50.0
    deltas   = np.diff(closes)
    gains    = np.where(deltas > 0, deltas, 0.0)
    losses   = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100 - (100 / (1 + rs)), 2)


def compute_metrics(stock_data: dict) -> dict:
    """
    Compute all technical/statistical metrics from price history.
    Returns a dict of computed metrics.
    """
    history = stock_data.get("price_history", [])
    if not history:
        raise ValueError(
            f"No price history available for '{stock_data.get('ticker')}'. "
            f"Cannot compute metrics."
        )

    closes = [safe_float(h["close"]) for h in history if h.get("close")]
    if len(closes) < 20:
        raise ValueError(
            f"Insufficient price history for '{stock_data.get('ticker')}'. "
            f"Need at least 20 data points, got {len(closes)}."
        )

    closes_arr    = np.array(closes)
    current_price = safe_float(stock_data.get("current_price", closes[-1]))

    # Moving Averages
    ma20 = float(np.mean(closes_arr[-20:]))
    ma50 = float(np.mean(closes_arr[-50:])) if len(closes_arr) >= 50 else float(np.mean(closes_arr))

    # Price vs MAs
    price_vs_ma20 = ((current_price - ma20) / ma20 * 100) if ma20 else 0.0
    price_vs_ma50 = ((current_price - ma50) / ma50 * 100) if ma50 else 0.0

    # 20-day Momentum
    momentum_20d = ((closes[-1] - closes[-20]) / closes[-20] * 100) if closes[-20] else 0.0

    # Annualized Volatility
    daily_returns = np.diff(closes_arr) / closes_arr[:-1]
    volatility    = float(np.std(daily_returns) * np.sqrt(252) * 100)

    # 6-month Return
    six_month_return = ((closes[-1] - closes[0]) / closes[0] * 100) if closes[0] else 0.0

    # RSI
    rsi = compute_rsi(closes_arr, period=14)

    # Distance from 52W High/Low
    week52_high   = safe_float(stock_data.get("52_week_high", 0))
    week52_low    = safe_float(stock_data.get("52_week_low",  0))
    pct_from_high = ((current_price - week52_high) / week52_high * 100) if week52_high else 0.0
    pct_from_low  = ((current_price - week52_low)  / week52_low  * 100) if week52_low  else 0.0

    return {
        "ma_20":                     round(ma20,             2),
        "ma_50":                     round(ma50,             2),
        "price_vs_ma20_pct":         round(price_vs_ma20,    2),
        "price_vs_ma50_pct":         round(price_vs_ma50,    2),
        "momentum_20d_pct":          round(momentum_20d,     2),
        "volatility_annualized_pct": round(volatility,       2),
        "six_month_return_pct":      round(six_month_return, 2),
        "rsi_14":                    rsi,
        "pct_from_52w_high":         round(pct_from_high,    2),
        "pct_from_52w_low":          round(pct_from_low,     2),
    }


# ── LLM Layer ──────────────────────────────────────────────────────────────────

def analyze_single_stock(stock_data: dict, metrics: dict) -> str:
    """
    Ask HF LLM to interpret the computed metrics for a single stock.
    Returns the LLM's analysis as a string.
    """
    ticker = stock_data.get("ticker", "")
    name   = stock_data.get("company_name", ticker)
    news   = "\n".join([f"- {n['headline']}" for n in stock_data.get("recent_news", [])])

    fundamentals = {
        key: stock_data.get(key)
        for key in [
            "current_price", "pe_ratio", "pb_ratio", "eps",
            "roe", "debt_to_equity", "profit_margin", "market_cap",
            "revenue", "net_income", "beta", "dividend_yield",
            "52_week_high", "52_week_low", "sector",
        ]
    }

    prompt = f"""Analyze the following data for {name} ({ticker}):

FUNDAMENTAL DATA:
{json.dumps(fundamentals, indent=2)}

TECHNICAL METRICS:
{json.dumps(metrics, indent=2)}

RECENT NEWS:
{news or "No recent news available."}

Provide a concise analysis covering:
1. Overall outlook (2-3 sentences)
2. Technical signals — what MA, RSI, and momentum indicate
3. Fundamental strengths and weaknesses
4. Key risks
5. Sentiment label: Bullish / Neutral / Bearish

Be specific with numbers. Keep it under 300 words."""

    system = (
        "You are a professional equity research analyst specializing in Indian stock markets. "
        "Be precise, data-driven, and concise."
    )

    return call_llm(prompt, system=system, max_tokens=600)


def compare_stocks(individual_analyses: list) -> str:
    """
    Ask HF LLM to compare multiple stocks against each other.
    Returns comparative insights as a string.
    Only called when there are 2 or more stocks.
    """
    summary = [
        {
            "ticker":  a["ticker"],
            "company": a["company_name"],
            "metrics": a["metrics"],
        }
        for a in individual_analyses
    ]

    prompt = f"""Compare the following Indian stocks based on their metrics:

{json.dumps(summary, indent=2)}

Provide:
1. Which stock shows the strongest momentum and why
2. Relative valuation — which is cheaper or more expensive and why
3. Risk comparison — which carries more risk and why
4. Final ranking from best to worst investment prospect with justification

Be concise and data-driven. Keep it under 300 words."""

    system = (
        "You are a CFA-certified equity analyst at a top Indian investment bank. "
        "Give balanced, objective comparisons."
    )

    return call_llm(prompt, system=system, max_tokens=600)


# ── Analysis Agent Entry Point ─────────────────────────────────────────────────

def run_analysis_agent(research_data: dict) -> dict:
    """
    Run the full analysis pipeline for all stocks in research_data.

    Steps:
      1. Compute Python metrics for each stock
      2. Send metrics + fundamentals to HF LLM for individual analysis
      3. If multiple stocks → send to HF LLM for cross-stock comparison

    Returns:
        {
            "individual_analyses": [ { ticker, company_name, metrics, llm_analysis }, ... ],
            "comparison_insights": "..." or None
        }
    """
    stocks = research_data.get("stocks", {})
    if not stocks:
        raise ValueError("No stock data found in research output.")

    individual_analyses = []

    for ticker, stock_data in stocks.items():
        print(f"[ANALYSIS] Computing metrics for {ticker}...")
        metrics = compute_metrics(stock_data)

        print(f"[ANALYSIS] Running LLM analysis for {ticker}...")
        llm_analysis = analyze_single_stock(stock_data, metrics)

        individual_analyses.append({
            "ticker":       ticker,
            "company_name": stock_data.get("company_name", ticker),
            "metrics":      metrics,
            "llm_analysis": llm_analysis,
        })
        print(f"[ANALYSIS] ✅ {ticker} done.")

    # Cross-stock comparison (only if 2+ stocks)
    comparison_insights = None
    if len(individual_analyses) >= 2:
        print(f"[ANALYSIS] Running cross-stock comparison...")
        comparison_insights = compare_stocks(individual_analyses)
        print(f"[ANALYSIS] ✅ Comparison done.")

    return {
        "individual_analyses": individual_analyses,
        "comparison_insights": comparison_insights,
    }