"""
writing_agent.py
----------------
Responsible ONLY for producing the final investment report in Markdown.

Two layers:
  1. Python layer  → builds structured data tables (Fundamentals, Technical)
  2. LLM layer     → writes narrative sections via separate focused plain-text calls
                     (no JSON — works reliably with any model size)

HF_TOKEN is read from environment variable (set as a Space Secret on HuggingFace).
If the API call fails → raises an exception to stop the pipeline.
"""

import os
import requests
from datetime import datetime


# ── Configuration ──────────────────────────────────────────────────────────────

HF_MODEL   = "mistralai/Mistral-7B-Instruct-v0.3"
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"


# ── HuggingFace Inference Client ───────────────────────────────────────────────

def call_llm(prompt: str, system: str = "", max_tokens: int = 600) -> str:
    """
    Send a prompt to HuggingFace Inference API and return plain text response.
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
            "temperature":      0.4,
            "return_full_text": False,
        },
    }

    try:
        response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=180)
        response.raise_for_status()
        result = response.json()

        if isinstance(result, list) and result:
            return result[0].get("generated_text", "").strip()
        raise RuntimeError("Unexpected response format from HuggingFace Inference API.")

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "HuggingFace Inference API timed out while generating the report. "
            "Please try again in a moment."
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
        raise RuntimeError(f"LLM call failed during report generation: {str(e)}")


# ── Python Table Builders ──────────────────────────────────────────────────────

def fmt_inr(value) -> str:
    if value is None:
        return "N/A"
    try:
        val = float(value)
        if val >= 1e12:
            return f"₹{val/1e12:.2f} L Cr"
        elif val >= 1e7:
            return f"₹{val/1e7:.2f} Cr"
        return f"₹{val:,.2f}"
    except Exception:
        return "N/A"


def fmt_pct(value) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value) * 100:.2f}%"
    except Exception:
        return "N/A"


def fmt_float(value, decimals: int = 2) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{decimals}f}"
    except Exception:
        return "N/A"


def build_fundamentals_table(analyses: list, stocks: dict) -> str:
    tickers = [a["ticker"] for a in analyses]
    header  = "| Metric | " + " | ".join(tickers) + " |"
    divider = "| --- | " + " | ".join(["---"] * len(tickers)) + " |"

    rows = [
        ("Current Price (₹)", lambda t: fmt_float(stocks[t].get("current_price"))),
        ("Market Cap",         lambda t: fmt_inr(stocks[t].get("market_cap"))),
        ("P/E Ratio",          lambda t: fmt_float(stocks[t].get("pe_ratio"))),
        ("P/B Ratio",          lambda t: fmt_float(stocks[t].get("pb_ratio"))),
        ("EPS (₹)",            lambda t: fmt_float(stocks[t].get("eps"))),
        ("ROE",                lambda t: fmt_pct(stocks[t].get("roe"))),
        ("Profit Margin",      lambda t: fmt_pct(stocks[t].get("profit_margin"))),
        ("Debt / Equity",      lambda t: fmt_float(stocks[t].get("debt_to_equity"))),
        ("Beta",               lambda t: fmt_float(stocks[t].get("beta"))),
        ("Dividend Yield",     lambda t: fmt_pct(stocks[t].get("dividend_yield"))),
        ("52W High (₹)",       lambda t: fmt_float(stocks[t].get("52_week_high"))),
        ("52W Low (₹)",        lambda t: fmt_float(stocks[t].get("52_week_low"))),
        ("Revenue",            lambda t: fmt_inr(stocks[t].get("revenue"))),
        ("Net Income",         lambda t: fmt_inr(stocks[t].get("net_income"))),
    ]

    table_rows = []
    for label, fn in rows:
        values = [fn(t) if t in stocks else "N/A" for t in tickers]
        table_rows.append(f"| {label} | " + " | ".join(values) + " |")

    return "\n".join([header, divider] + table_rows)


def build_technical_table(analyses: list) -> str:
    tickers = [a["ticker"] for a in analyses]
    header  = "| Metric | " + " | ".join(tickers) + " |"
    divider = "| --- | " + " | ".join(["---"] * len(tickers)) + " |"

    metric_rows = [
        ("6M Return (%)",       "six_month_return_pct"),
        ("20D Momentum (%)",    "momentum_20d_pct"),
        ("Volatility Ann. (%)", "volatility_annualized_pct"),
        ("RSI (14)",            "rsi_14"),
        ("MA-20 (₹)",           "ma_20"),
        ("MA-50 (₹)",           "ma_50"),
        ("Price vs MA-20 (%)",  "price_vs_ma20_pct"),
        ("Price vs MA-50 (%)",  "price_vs_ma50_pct"),
        ("% from 52W High",     "pct_from_52w_high"),
        ("% from 52W Low",      "pct_from_52w_low"),
    ]

    table_rows = []
    for label, key in metric_rows:
        values = []
        for a in analyses:
            val = a.get("metrics", {}).get(key)
            values.append(fmt_float(val) if val is not None else "N/A")
        table_rows.append(f"| {label} | " + " | ".join(values) + " |")

    return "\n".join([header, divider] + table_rows)


def build_news_section(stocks: dict) -> str:
    lines = []
    for ticker, data in stocks.items():
        news = data.get("recent_news", [])
        if news:
            lines.append(f"### {ticker}")
            for item in news[:5]:
                date = f" *({item['date']})*" if item.get("date") else ""
                lines.append(f"- {item['headline']}{date}")
            lines.append("")
    return "\n".join(lines) if lines else "*No recent news available.*"


def build_context_summary(analyses: list, stocks: dict) -> str:
    lines = []
    for a in analyses:
        ticker  = a["ticker"]
        company = a["company_name"]
        m       = a.get("metrics", {})
        data    = stocks.get(ticker, {})
        lines.append(
            f"{company} ({ticker}): "
            f"Price ₹{data.get('current_price','N/A')}, "
            f"P/E {data.get('pe_ratio','N/A')}, "
            f"ROE {fmt_pct(data.get('roe'))}, "
            f"6M Return {m.get('six_month_return_pct','N/A')}%, "
            f"RSI {m.get('rsi_14','N/A')}, "
            f"Volatility {m.get('volatility_annualized_pct','N/A')}%, "
            f"Debt/Equity {data.get('debt_to_equity','N/A')}, "
            f"Sector: {data.get('sector','N/A')}"
        )
        lines.append(f"Analysis: {a.get('llm_analysis', 'N/A')[:300]}")
        lines.append("")
    return "\n".join(lines)


# ── LLM Narrative Sections (separate focused calls) ───────────────────────────

SYSTEM = (
    "You are a professional equity research analyst specializing in Indian stock markets. "
    "Write clearly, concisely, and in a professional financial tone. "
    "Always reference specific numbers. Do not use bullet points unless asked."
)


def write_executive_summary(analyses: list, stocks: dict) -> str:
    context = build_context_summary(analyses, stocks)
    names   = ", ".join([a["company_name"] for a in analyses])

    prompt = f"""Write a 3-4 sentence executive summary for an investment research report on {names}.

DATA:
{context}

Instructions:
- Summarize the key findings across all stocks
- Mention overall market sentiment
- Reference specific metrics
- Professional financial tone
- Plain text only, no bullet points, no headers"""

    return call_llm(prompt, system=SYSTEM, max_tokens=300)


def write_stock_section(analysis: dict, stock_data: dict) -> str:
    ticker  = analysis["ticker"]
    company = analysis["company_name"]
    m       = analysis.get("metrics", {})

    prompt = f"""Write a 150-200 word investment analysis narrative for {company} ({ticker}).

DATA:
- Current Price: ₹{stock_data.get('current_price', 'N/A')}
- Sector: {stock_data.get('sector', 'N/A')}
- P/E Ratio: {stock_data.get('pe_ratio', 'N/A')}
- P/B Ratio: {stock_data.get('pb_ratio', 'N/A')}
- ROE: {fmt_pct(stock_data.get('roe'))}
- Profit Margin: {fmt_pct(stock_data.get('profit_margin'))}
- Debt/Equity: {stock_data.get('debt_to_equity', 'N/A')}
- 6M Return: {m.get('six_month_return_pct', 'N/A')}%
- RSI (14): {m.get('rsi_14', 'N/A')}
- Volatility: {m.get('volatility_annualized_pct', 'N/A')}%
- MA-20: ₹{m.get('ma_20', 'N/A')} | MA-50: ₹{m.get('ma_50', 'N/A')}
- % from 52W High: {m.get('pct_from_52w_high', 'N/A')}%

Prior analysis: {analysis.get('llm_analysis', '')[:200]}

Instructions:
- Cover price trend, fundamental strength, and market sentiment
- Reference specific numbers
- Be balanced — mention both positives and negatives
- Plain text paragraphs only"""

    return call_llm(prompt, system=SYSTEM, max_tokens=400)


def write_risk_factors(analyses: list, stocks: dict) -> str:
    context = build_context_summary(analyses, stocks)
    names   = ", ".join([a["company_name"] for a in analyses])

    prompt = f"""Write 150-200 words on the key risk factors for investing in {names}.

DATA:
{context}

Instructions:
- Cover macro risks, sector-specific risks, and stock-specific risks
- Reference specific metrics where relevant
- Professional tone
- Plain text paragraphs only, no bullet points"""

    return call_llm(prompt, system=SYSTEM, max_tokens=400)


def write_conclusion(analyses: list, stocks: dict, comparison) -> str:
    context     = build_context_summary(analyses, stocks)
    tickers_str = ", ".join([a["ticker"] for a in analyses])

    prompt = f"""Write an investment conclusion for {tickers_str}.

DATA:
{context}

COMPARATIVE INSIGHTS:
{comparison or "Single stock analysis."}

Instructions:
- Give a clear recommendation for EACH stock: Buy / Hold / Avoid
- Justify each recommendation in 2-3 sentences with specific data
- End with a one-sentence overall summary
- Professional tone
- Plain text paragraphs only"""

    return call_llm(prompt, system=SYSTEM, max_tokens=500)


# ── Report Assembler ───────────────────────────────────────────────────────────

def assemble_report(narratives: dict, analyses: list, stocks: dict, comparison) -> str:
    tickers  = [a["ticker"] for a in analyses]
    date_str = datetime.now().strftime("%B %d, %Y")
    names    = ", ".join([a["company_name"] for a in analyses])

    sections = []

    sections.append(
        f"# 📊 Indian Stock Research Report\n"
        f"**Stocks Analyzed:** {names}  \n"
        f"**Tickers:** {', '.join(tickers)}  \n"
        f"**Report Date:** {date_str}  \n"
        f"**Generated by:** Multi-Agent AI Research System\n\n---"
    )

    sections.append(f"## Executive Summary\n\n{narratives['executive_summary']}\n\n---")

    sections.append("## Stock Analysis")
    for a in analyses:
        ticker  = a["ticker"]
        company = a["company_name"]
        price   = stocks.get(ticker, {}).get("current_price", "N/A")
        sector  = stocks.get(ticker, {}).get("sector", "N/A")
        text    = narratives["stock_sections"].get(ticker, "*Analysis not available.*")
        sections.append(
            f"### {company} ({ticker})\n"
            f"**Sector:** {sector}  |  **Current Price:** ₹{price}\n\n"
            f"{text}"
        )

    sections.append("---")
    sections.append(f"## Fundamental Metrics\n\n{build_fundamentals_table(analyses, stocks)}\n\n---")
    sections.append(f"## Technical Indicators\n\n{build_technical_table(analyses)}\n\n---")

    if comparison and len(tickers) >= 2:
        sections.append(f"## Comparative Analysis\n\n{comparison}\n\n---")

    sections.append(f"## Recent News\n\n{build_news_section(stocks)}\n\n---")
    sections.append(f"## Risk Factors\n\n{narratives['risks']}\n\n---")
    sections.append(f"## Investment Conclusion\n\n{narratives['conclusion']}\n\n---")
    sections.append(
        "*⚠️ Disclaimer: This report is AI-generated for informational purposes only "
        "and does not constitute financial advice. Past performance is not indicative "
        "of future results. Please consult a SEBI-registered investment advisor before "
        "making any investment decisions.*"
    )

    return "\n\n".join(sections)


# ── Writing Agent Entry Point ──────────────────────────────────────────────────

def run_writing_agent(analysis_data: dict, research_data: dict) -> str:
    analyses   = analysis_data.get("individual_analyses", [])
    comparison = analysis_data.get("comparison_insights")
    stocks     = research_data.get("stocks", {})

    if not analyses:
        raise ValueError("No analysis data found. Cannot generate report.")

    narratives = {"stock_sections": {}}

    print("[WRITING] Generating executive summary...")
    narratives["executive_summary"] = write_executive_summary(analyses, stocks)
    print("[WRITING] ✅ Executive summary done.")

    for a in analyses:
        ticker = a["ticker"]
        print(f"[WRITING] Generating narrative for {ticker}...")
        narratives["stock_sections"][ticker] = write_stock_section(a, stocks.get(ticker, {}))
        print(f"[WRITING] ✅ {ticker} narrative done.")

    print("[WRITING] Generating risk factors...")
    narratives["risks"] = write_risk_factors(analyses, stocks)
    print("[WRITING] ✅ Risk factors done.")

    print("[WRITING] Generating investment conclusion...")
    narratives["conclusion"] = write_conclusion(analyses, stocks, comparison)
    print("[WRITING] ✅ Conclusion done.")

    print("[WRITING] Assembling final report...")
    report = assemble_report(narratives, analyses, stocks, comparison)
    print("[WRITING] ✅ Report ready.")

    return report
