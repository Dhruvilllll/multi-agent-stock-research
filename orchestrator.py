"""
orchestrator.py
---------------
Central controller of the multi-agent pipeline.

Responsibilities:
  - Parse and clean user ticker input
  - Coordinate agents in strict order: Research → Analysis → Writing
  - Pass structured outputs between agents
  - Bubble up any agent error immediately with a clear message
  - Report progress at each step via optional callback

No business logic lives here — only coordination.
"""

from agents.research_agent import run_research_agent
from agents.analysis_agent  import run_analysis_agent
from agents.writing_agent   import run_writing_agent


# ── Ticker Parser ──────────────────────────────────────────────────────────────

def parse_tickers(raw_input: str) -> list:
    """
    Parse a comma-separated string of tickers into a clean list.
    Deduplicates while preserving order.
    Raises ValueError if input is empty or no valid tickers found.

    e.g. "TCS, infy, TCS, WIPRO" → ["TCS", "INFY", "WIPRO"]
    """
    if not raw_input or not raw_input.strip():
        raise ValueError("No tickers provided. Please enter at least one stock ticker.")

    raw_tickers = [t.strip().upper() for t in raw_input.split(",")]
    tickers     = []
    seen        = set()

    for t in raw_tickers:
        if t and t not in seen:
            tickers.append(t)
            seen.add(t)

    if not tickers:
        raise ValueError("No valid tickers found. Please enter comma-separated stock tickers.")

    return tickers


# ── Orchestrator ───────────────────────────────────────────────────────────────

def run_pipeline(raw_input: str, progress_callback=None) -> dict:
    """
    Execute the full multi-agent pipeline.

    Args:
        raw_input:         Comma-separated ticker string from the user.
                           e.g. "TCS, INFY" or "HDFCBANK, ICICIBANK, KOTAKBANK"
        progress_callback: Optional callable(step: str, message: str)
                           Used by the UI to show live status updates.

    Returns:
        {
            "report":        str,   ← Final Markdown report
            "research_data": dict,  ← Raw research output
            "analysis_data": dict,  ← Analysis output
            "tickers":       list,  ← Parsed tickers
        }

    Raises:
        ValueError       — bad input or data issues
        ConnectionError  — Ollama not running
        RuntimeError     — any other agent failure
    """

    def log(step: str, message: str):
        print(f"[{step}] {message}")
        if progress_callback:
            progress_callback(step, message)

    # ── Step 0: Parse Input ──
    log("ORCHESTRATOR", "Parsing ticker input...")
    tickers = parse_tickers(raw_input)
    log("ORCHESTRATOR", f"Tickers confirmed: {', '.join(tickers)}")

    # ── Step 1: Research Agent ──
    log("RESEARCH", f"Fetching market data for {len(tickers)} stock(s)...")
    research_data = run_research_agent(tickers)
    log("RESEARCH", f"✅ Data fetched for: {', '.join(research_data['stocks'].keys())}")

    # ── Step 2: Analysis Agent ──
    log("ANALYSIS", "Running statistical analysis and LLM interpretation...")
    analysis_data = run_analysis_agent(research_data)
    log("ANALYSIS", f"✅ Analysis complete for {len(analysis_data['individual_analyses'])} stock(s).")

    # ── Step 3: Writing Agent ──
    log("WRITING", "Generating investment report...")
    report = run_writing_agent(analysis_data, research_data)
    log("WRITING", "✅ Report generated successfully.")

    log("ORCHESTRATOR", "🎯 Pipeline complete!")

    return {
        "report":        report,
        "research_data": research_data,
        "analysis_data": analysis_data,
        "tickers":       tickers,
    }