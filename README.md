# 🇮🇳 Indian Stock Research AI — Multi-Agent System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-UI-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-LLM-black?style=for-the-badge)
![yfinance](https://img.shields.io/badge/yfinance-Data-blueviolet?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**An AI-powered multi-agent system that researches, analyses, and writes professional investment reports for Indian stocks (NSE/BSE) — fully locally, no paid APIs.**

</div>

---

## 🎯 What It Does

You type a ticker like `TCS` or `HDFCBANK, ICICIBANK` — and within minutes you get a full professional investment research report covering:

- 📊 Fundamental analysis (P/E, ROE, Debt/Equity, Revenue, EPS...)
- 📈 Technical indicators (RSI, MA-20/50, Momentum, Volatility...)
- 🗞️ Recent news sentiment
- ⚖️ Cross-stock comparison (when multiple tickers given)
- 🧠 AI-written executive summary, risk factors, and Buy/Hold/Avoid recommendation

---

## 🏗️ Architecture — Three Specialized Agents

```
┌─────────────────────────────────────────────────────────────────┐
│                        Gradio UI (app.py)                       │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   🎯 Orchestrator      │
                    │   Coordinates agents   │
                    │   Fail-fast pipeline   │
                    └───────────┬───────────┘
                                │
          ┌─────────────────────┼─────────────────────┐
          │                     │                     │
   ┌──────▼──────┐       ┌──────▼──────┐      ┌──────▼──────┐
   │ 🔍 Research  │       │ 📊 Analysis  │      │ ✍️ Writing   │
   │   Agent     │  ───► │   Agent     │ ───► │   Agent     │
   │             │       │             │      │             │
   │  yfinance   │       │ Python Stats│      │  Ollama LLM │
   │  NSE/BSE    │       │ + Ollama LLM│      │  Markdown   │
   └─────────────┘       └─────────────┘      └─────────────┘
```

### Agent Responsibilities

| Agent | Job | Tech |
|---|---|---|
| **Research Agent** | Fetches price history, fundamentals, news | yfinance |
| **Analysis Agent** | Computes RSI, MA, volatility + LLM interpretation | NumPy + Ollama |
| **Writing Agent** | Writes each report section as focused plain-text LLM calls | Ollama |
| **Orchestrator** | Wires agents together, handles errors, progress callbacks | Python |

---

## 🖥️ Demo — Sample Output

**Input:** `TATAMOTORS`

**Output (excerpt):**

```
# 📊 Indian Stock Research Report
Stocks Analyzed: Tata Motors Limited
Report Date: March 06, 2026

## Executive Summary
Tata Motors (TATAMOTORS.NS) is trading at ₹723.45, approximately 18.3% below
its 52-week high of ₹885.20. The stock shows mixed signals — while its RSI of
44.2 suggests mild bearish momentum, strong revenue growth of ₹4.38 L Cr and
improving ROE of 18.4% indicate solid fundamentals...

## Technical Indicators
| Metric              | TATAMOTORS |
|---------------------|------------|
| 6M Return (%)       | -12.4      |
| RSI (14)            | 44.2       |
| Volatility Ann. (%) | 32.7       |
| MA-20 (₹)           | 741.30     |
| MA-50 (₹)           | 768.90     |
| % from 52W High     | -18.3      |

## Investment Conclusion
**TATAMOTORS → HOLD**
While near-term momentum is weak with the stock trading below both its MA-20
and MA-50, Tata Motors' strong JLR recovery and domestic EV push provide a
solid long-term thesis. Investors with a 12-18 month horizon may find current
levels attractive...
```

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/indian-stock-research-ai
cd indian-stock-research-ai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Install and start Ollama
```bash
# Install Ollama from https://ollama.com
ollama pull gemma2:2b       # Recommended for CPU
# OR
ollama pull llama3.2:3b     # Better quality, slightly slower
ollama serve
```

### 4. Run the app
```bash
python app.py
```

Open `http://localhost:7860` in your browser. That's it! 🎉

---

## 📦 Project Structure

```
indian-stock-research-ai/
├── app.py                  # Gradio UI — dark professional theme
├── orchestrator.py         # Pipeline coordinator
├── requirements.txt
└── agents/
    ├── __init__.py
    ├── research_agent.py   # yfinance data fetching
    ├── analysis_agent.py   # Python stats + LLM interpretation
    └── writing_agent.py    # LLM report generation (plain-text, no JSON)
```

---

## ⚙️ Configuration

**Change the LLM model** — edit the top of `agents/analysis_agent.py` and `agents/writing_agent.py`:

```python
OLLAMA_MODEL = "gemma2:2b"      # Fast, good for CPU
# OLLAMA_MODEL = "llama3.2:3b"  # Better quality
# OLLAMA_MODEL = "mistral:7b"   # Best quality, needs decent hardware
```

**Supported tickers** — any NSE/BSE ticker. `.NS` suffix is added automatically:
```
TCS          → TCS.NS
HDFCBANK     → HDFCBANK.NS
RELIANCE.BO  → RELIANCE.BO  (BSE, kept as-is)
```

---

## 💡 Example Ticker Combinations

| Preset | Tickers | Use Case |
|---|---|---|
| IT Sector | `TCS, INFY, WIPRO` | Compare top IT companies |
| Banks | `HDFCBANK, ICICIBANK` | Banking sector analysis |
| Energy | `RELIANCE, ONGC, BPCL` | Energy sector comparison |
| Auto | `TATAMOTORS, MARUTI` | Auto sector comparison |
| Single Stock | `HINDUNILVR` | Deep dive on one company |

---

## 🔧 Requirements

```
Python       3.11+
Ollama       running locally (ollama serve)
RAM          8GB minimum (for gemma2:2b)
```

```
yfinance>=0.2.40
gradio>=4.0.0
pandas>=2.0.0
numpy>=1.24.0
requests>=2.31.0
```

---

## ☁️ HuggingFace Spaces — A Note

> We spent considerable effort trying to deploy this on HuggingFace Spaces as a live demo.
> The app itself works flawlessly — but **Yahoo Finance actively blocks shared cloud server IPs**
> that HuggingFace uses, causing yfinance data fetches to fail. This is a known limitation
> of yfinance on any shared cloud hosting (HF Spaces, Colab, etc.) and is not a bug in this
> project. The app runs perfectly on any local machine.
>
> **Future plan:** Switch data source to Financial Modeling Prep or Alpha Vantage API
> for a fully cloud-deployable version.

---

## 🤝 Contributing

Pull requests are welcome! Some ideas:
- Add BSE ticker support
- Export report as PDF
- Add portfolio-level analysis (multiple stocks with weightings)
- Switch to a cloud-compatible stock data API

---

## ⚠️ Disclaimer

This tool is for **informational and educational purposes only**. It does not constitute financial advice. Always consult a SEBI-registered investment advisor before making investment decisions. Past performance is not indicative of future results.

---

<div align="center">
Built with ❤️ using Python · yfinance · Ollama · Gradio
</div>
