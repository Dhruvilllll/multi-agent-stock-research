"""
app.py
------
Gradio UI for the Indian Stock Research Multi-Agent System.
Clean, professional theme using Gradio's built-in theming system.

Run:
    python app.py
Then open: http://localhost:7860
"""

import gradio as gr
from orchestrator import run_pipeline


# ── Theme ──────────────────────────────────────────────────────────────────────

theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.purple,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("DM Sans"), "ui-sans-serif", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    # Body
    body_background_fill="#0d1117",
    body_text_color="#e6edf3",

    # Blocks & panels
    block_background_fill="#161b22",
    block_border_color="#30363d",
    block_border_width="1px",
    block_radius="12px",
    block_shadow="0 4px 24px rgba(0,0,0,0.4)",
    block_label_text_color="#8b949e",
    block_title_text_color="#e6edf3",

    # Inputs
    input_background_fill="#0d1117",
    input_border_color="#30363d",
    input_border_width="1px",
    input_radius="8px",
    input_placeholder_color="#484f58",

    # Buttons
    button_primary_background_fill="linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%)",
    button_primary_background_fill_hover="linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%)",
    button_primary_text_color="#ffffff",
    button_primary_border_color="transparent",
    button_secondary_background_fill="#21262d",
    button_secondary_background_fill_hover="#30363d",
    button_secondary_text_color="#c9d1d9",
    button_secondary_border_color="#30363d",
    button_large_radius="8px",
    button_small_radius="6px",

    # Tabs
    border_color_primary="#30363d",

    # Shadows & misc
    shadow_drop="0 2px 8px rgba(0,0,0,0.3)",
    shadow_spread="2px",
)


# ── Custom CSS (minimal — only what Gradio theme can't handle) ─────────────────

CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* Page background */
.gradio-container { background: #0d1117 !important; max-width: 1100px !important; margin: 0 auto !important; }

/* Header */
#app-header {
    background: linear-gradient(160deg, #161b22 0%, #1c1f2e 100%);
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 2rem 2.5rem 1.75rem;
    margin-bottom: 1.25rem;
    text-align: center;
}
#app-header h1 {
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    color: #e6edf3 !important;
    margin: 0 0 0.35rem 0 !important;
    letter-spacing: -0.5px;
}
#app-header h1 span { color: #818cf8; }
#app-header p {
    color: #8b949e !important;
    font-size: 0.9rem !important;
    margin: 0 0 1.1rem 0 !important;
}
.pipeline-flow {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 50px;
    padding: 0.4rem 1.1rem;
    font-size: 0.78rem;
    color: #8b949e;
    font-family: 'JetBrains Mono', monospace;
}
.pipeline-flow .step { color: #c9d1d9; font-weight: 500; }
.pipeline-flow .arrow { color: #484f58; }

/* Input section */
#input-section { margin-bottom: 1rem; }
#ticker-label {
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    color: #8b949e !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem !important;
}

/* Preset buttons row */
#presets-label {
    font-size: 0.75rem !important;
    color: #484f58 !important;
    margin-bottom: 0.4rem !important;
}
.preset-pill button {
    background: #161b22 !important;
    color: #8b949e !important;
    border: 1px solid #30363d !important;
    border-radius: 50px !important;
    font-size: 0.78rem !important;
    padding: 0.3rem 0.85rem !important;
    font-weight: 500 !important;
    transition: all 0.15s ease !important;
    min-width: unset !important;
}
.preset-pill button:hover {
    background: #21262d !important;
    border-color: #6366f1 !important;
    color: #c9d1d9 !important;
}

/* Analyse button */
#analyse-btn button {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    height: 46px !important;
    box-shadow: 0 0 20px rgba(99,102,241,0.25) !important;
    transition: all 0.2s ease !important;
}
#analyse-btn button:hover {
    box-shadow: 0 0 28px rgba(99,102,241,0.4) !important;
    transform: translateY(-1px) !important;
}

/* Status box */
#status-panel {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-left: 3px solid #6366f1 !important;
    border-radius: 10px !important;
    padding: 1rem 1.25rem !important;
    font-size: 0.85rem !important;
    line-height: 1.8 !important;
}
#status-panel p { color: #c9d1d9 !important; margin: 0 !important; }
#status-panel strong { color: #e6edf3 !important; }

/* Error box */
#error-panel {
    background: #160b0b !important;
    border: 1px solid #3d1515 !important;
    border-left: 3px solid #f85149 !important;
    border-radius: 10px !important;
    padding: 1rem 1.25rem !important;
}
#error-panel p, #error-panel strong { color: #ffa198 !important; }
#error-panel h3 { color: #f85149 !important; font-size: 0.95rem !important; }

/* Tabs */
.tab-nav { border-bottom: 1px solid #30363d !important; }
.tab-nav button {
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: #8b949e !important;
    padding: 0.6rem 1.1rem !important;
    border-radius: 6px 6px 0 0 !important;
    border: none !important;
    background: transparent !important;
    transition: color 0.15s !important;
}
.tab-nav button:hover { color: #c9d1d9 !important; }
.tab-nav button.selected {
    color: #818cf8 !important;
    border-bottom: 2px solid #6366f1 !important;
    background: transparent !important;
}
.tabitem { background: #161b22 !important; border: 1px solid #30363d !important; border-top: none !important; border-radius: 0 0 10px 10px !important; padding: 1.5rem !important; }

/* Markdown content */
.gr-prose, .prose, .md, [class*="prose"] {
    color: #c9d1d9 !important;
    font-size: 0.88rem !important;
    line-height: 1.75 !important;
}
.gr-prose h1, .prose h1 { color: #e6edf3 !important; font-size: 1.4rem !important; font-weight: 700 !important; border-bottom: 1px solid #21262d; padding-bottom: 0.5rem; }
.gr-prose h2, .prose h2 { color: #818cf8 !important; font-size: 1.05rem !important; font-weight: 600 !important; margin-top: 1.5rem !important; border-bottom: 1px solid #21262d; padding-bottom: 0.3rem; }
.gr-prose h3, .prose h3 { color: #58a6ff !important; font-size: 0.95rem !important; font-weight: 600 !important; }
.gr-prose table, .prose table { width: 100% !important; border-collapse: collapse !important; font-size: 0.82rem !important; }
.gr-prose th, .prose th { background: #21262d !important; color: #8b949e !important; padding: 0.5rem 0.85rem !important; font-weight: 600 !important; text-align: left !important; border-bottom: 1px solid #30363d !important; }
.gr-prose td, .prose td { padding: 0.45rem 0.85rem !important; border-bottom: 1px solid #21262d !important; color: #c9d1d9 !important; }
.gr-prose tr:hover td, .prose tr:hover td { background: #1c2128 !important; }
.gr-prose code, .prose code { background: #21262d !important; color: #79c0ff !important; border-radius: 4px !important; padding: 0.1rem 0.4rem !important; font-family: 'JetBrains Mono', monospace !important; font-size: 0.82rem !important; }
.gr-prose strong, .prose strong { color: #e6edf3 !important; }
.gr-prose hr, .prose hr { border-color: #21262d !important; margin: 1.25rem 0 !important; }
.gr-prose em, .prose em { color: #8b949e !important; }

/* Footer */
#app-footer {
    text-align: center;
    color: #484f58 !important;
    font-size: 0.75rem;
    margin-top: 1.5rem;
    padding-top: 1rem;
    border-top: 1px solid #21262d;
}
"""


# ── Data Formatters ────────────────────────────────────────────────────────────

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


def format_research_preview(research_data: dict) -> str:
    stocks = research_data.get("stocks", {})
    if not stocks:
        return "*No research data available.*"

    lines = []
    for ticker, data in stocks.items():
        lines.append(f"## {data.get('company_name', ticker)} ({ticker})")
        lines.append(f"**Sector:** {data.get('sector', 'N/A')}  |  **Industry:** {data.get('industry', 'N/A')}")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        for label, val in [
            ("Current Price",  f"₹{data.get('current_price', 'N/A')}"),
            ("Previous Close", f"₹{data.get('previous_close', 'N/A')}"),
            ("Market Cap",     fmt_inr(data.get("market_cap"))),
            ("P/E Ratio",      data.get("pe_ratio", "N/A")),
            ("P/B Ratio",      data.get("pb_ratio", "N/A")),
            ("EPS",            f"₹{data.get('eps', 'N/A')}"),
            ("ROE",            f"{round(data.get('roe',0)*100,2)}%" if data.get('roe') else "N/A"),
            ("Debt / Equity",  data.get("debt_to_equity", "N/A")),
            ("Revenue",        fmt_inr(data.get("revenue"))),
            ("Net Income",     fmt_inr(data.get("net_income"))),
            ("Beta",           data.get("beta", "N/A")),
            ("52W High",       f"₹{data.get('52_week_high', 'N/A')}"),
            ("52W Low",        f"₹{data.get('52_week_low', 'N/A')}"),
        ]:
            lines.append(f"| {label} | {val} |")
        lines.append("")

        news = data.get("recent_news", [])
        if news:
            lines.append("**Recent News**")
            for n in news:
                lines.append(f"- {n['headline']}  *{n.get('date', '')}*")
        lines.append("")
        lines.append("---")
        lines.append("")

    ts = research_data.get("timestamp", "")
    if ts:
        lines.append(f"*Data fetched at: {ts}*")
    return "\n".join(lines)


def format_analysis_preview(analysis_data: dict) -> str:
    analyses = analysis_data.get("individual_analyses", [])
    if not analyses:
        return "*No analysis data available.*"

    lines = []
    for a in analyses:
        lines.append(f"## {a.get('company_name', a['ticker'])} ({a['ticker']})")
        m = a.get("metrics", {})
        lines.append("| Metric | Value |")
        lines.append("| --- | --- |")
        for label, key, suffix in [
            ("6M Return",          "six_month_return_pct",     "%"),
            ("20D Momentum",       "momentum_20d_pct",         "%"),
            ("Volatility (Ann.)",  "volatility_annualized_pct","%"),
            ("RSI (14)",           "rsi_14",                   ""),
            ("MA-20",              "ma_20",                    ""),
            ("MA-50",              "ma_50",                    ""),
            ("Price vs MA-20",     "price_vs_ma20_pct",        "%"),
            ("Price vs MA-50",     "price_vs_ma50_pct",        "%"),
            ("% from 52W High",    "pct_from_52w_high",        "%"),
            ("% from 52W Low",     "pct_from_52w_low",         "%"),
        ]:
            val = m.get(key, "N/A")
            lines.append(f"| {label} | {val}{suffix if val != 'N/A' else ''} |")
        lines.append("")

        llm = a.get("llm_analysis", "")
        if llm:
            lines.append("**LLM Interpretation**")
            lines.append(llm)
        lines.append("")
        lines.append("---")
        lines.append("")

    comparison = analysis_data.get("comparison_insights")
    if comparison:
        lines.append("## Cross-Stock Comparison")
        lines.append(comparison)

    return "\n".join(lines)


# ── Pipeline Runner ────────────────────────────────────────────────────────────

def run(ticker_input: str):
    """Main pipeline runner — yields incremental UI updates."""

    yield (
        gr.update(value="⏳  Starting pipeline...", visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(value=""), gr.update(value=""), gr.update(value=""),
    )

    log_lines = []
    ICONS = {"ORCHESTRATOR": "🎯", "RESEARCH": "🔍", "ANALYSIS": "📊", "WRITING": "✍️"}

    def progress(step: str, message: str):
        log_lines.append(f"{ICONS.get(step,'▶')}  **{step}** — {message}")

    try:
        result = run_pipeline(ticker_input, progress_callback=progress)
    except (ValueError, ConnectionError, RuntimeError) as e:
        yield (
            gr.update(visible=False),
            gr.update(value=f"### ❌ Pipeline Error\n\n**{type(e).__name__}:** {str(e)}", visible=True),
            gr.update(visible=False),
            gr.update(value=""), gr.update(value=""), gr.update(value=""),
        )
        return
    except Exception as e:
        yield (
            gr.update(visible=False),
            gr.update(value=f"### ❌ Unexpected Error\n\n{str(e)}", visible=True),
            gr.update(visible=False),
            gr.update(value=""), gr.update(value=""), gr.update(value=""),
        )
        return

    status_md   = "\n\n".join(log_lines) + "\n\n✅  **Pipeline complete — report ready.**"
    research_md = format_research_preview(result["research_data"])
    analysis_md = format_analysis_preview(result["analysis_data"])

    yield (
        gr.update(value=status_md, visible=True),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(value=result["report"]),
        gr.update(value=research_md),
        gr.update(value=analysis_md),
    )


# ── UI Layout ──────────────────────────────────────────────────────────────────

with gr.Blocks(css=CSS, theme=theme, title="Indian Stock Research AI") as demo:

    # ── Header ──
    gr.HTML("""
    <div id="app-header">
        <h1>🇮🇳 Indian Stock <span>Research AI</span></h1>
        <p>Multi-Agent System — powered by yfinance, Ollama &amp; Python</p>
        <div class="pipeline-flow">
            <span class="step">🔍 Research</span>
            <span class="arrow">→</span>
            <span class="step">📊 Analysis</span>
            <span class="arrow">→</span>
            <span class="step">✍️ Writing</span>
            <span class="arrow">→</span>
            <span class="step">📋 Report</span>
        </div>
    </div>
    """)

    # ── Input ──
    with gr.Group(elem_id="input-section"):
        gr.Markdown("**TICKER SYMBOLS**", elem_id="ticker-label")

        with gr.Row(equal_height=True):
            ticker_input = gr.Textbox(
                placeholder="e.g.  TCS, INFY, HDFCBANK, RELIANCE",
                label="",
                scale=5,
                container=False,
                lines=1,
            )
            analyse_btn = gr.Button(
                "Analyse →",
                variant="primary",
                scale=1,
                elem_id="analyse-btn",
            )

        gr.Markdown("Quick presets", elem_id="presets-label")
        with gr.Row():
            for label, tickers in [
                ("🖥  IT Sector",  "TCS, INFY, WIPRO"),
                ("🏦  Banks",      "HDFCBANK, ICICIBANK"),
                ("⚡  Energy",     "RELIANCE, ONGC, BPCL"),
                ("🚗  Auto",       "TATAMOTORS, MARUTI"),
                ("📦  Single",     "HINDUNILVR"),
            ]:
                gr.Button(label, elem_classes=["preset-pill"], size="sm").click(
                    fn=lambda t=tickers: t,
                    outputs=ticker_input,
                )

    # ── Status ──
    status_box = gr.Markdown(visible=False, elem_id="status-panel")
    error_box  = gr.Markdown(visible=False, elem_id="error-panel")

    # ── Output Tabs ──
    with gr.Tabs(visible=False) as output_tabs:
        with gr.TabItem("📋  Final Report"):
            report_out = gr.Markdown()
        with gr.TabItem("🔍  Research Data"):
            research_out = gr.Markdown()
        with gr.TabItem("📊  Analysis Data"):
            analysis_out = gr.Markdown()

    # ── Footer ──
    gr.HTML("""
    <div id="app-footer">
        Built with Python · yfinance · Ollama · Gradio &nbsp;·&nbsp;
        ⚠️ For informational purposes only — not financial advice.
    </div>
    """)

    # ── Wire up ──
    outs = [status_box, error_box, output_tabs, report_out, research_out, analysis_out]
    analyse_btn.click(fn=run, inputs=ticker_input, outputs=outs)
    ticker_input.submit(fn=run, inputs=ticker_input, outputs=outs)


# ── Launch ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
    )
