import os
import json
import numpy as np
import pandas as pd
import pytz
import yfinance as yf
from datetime import datetime, timedelta
from dotenv import load_dotenv
from crewai import Crew, Agent, Task, Process, LLM
from crewai.tools import tool
from crewai_tools import SerperDevTool

load_dotenv()

my_llm = LLM(model="groq/llama-3.3-70b-versatile")


# ── TOOLS ────────────────────────────────────────────────────────────────────

@tool
def stock_info(ticker: str) -> pd.DataFrame:
    """Daily wrap-up info for a single stock."""
    stock = yf.Ticker(ticker)
    info = stock.info

    prev_close = info.get("previousClose", "N/A")
    current_price = info.get("currentPrice", "N/A")

    try:
        if isinstance(current_price, (int, float)) and isinstance(prev_close, (int, float)):
            change_pct = ((current_price - prev_close) / prev_close) * 100
        else:
            change_pct = "N/A"
    except Exception:
        change_pct = "N/A"

    return pd.DataFrame({
        "Closing Price": [current_price],
        "Change %": [change_pct],
        "Prev Close": [prev_close],
        "Open": [info.get("open", "N/A")],
        "Day High": [info.get("dayHigh", "N/A")],
        "Day Low": [info.get("dayLow", "N/A")],
        "Volume": [info.get("volume", "N/A")],
        "Avg Volume": [info.get("averageVolume", "N/A")],
    })


@tool
def technicals_calc(ticker: str, interval: str = "5m") -> pd.DataFrame:
    """Technical indicators for a stock."""

    def _fmt_price(x):
        return f"{x:.2f}" if pd.notna(x) else None

    def _fmt_pct(x):
        return f"{x:+.2f}%" if pd.notna(x) else None

    def _safe_num(x):
        return None if pd.isna(x) else x

    def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    def _macd(series: pd.Series, fast=12, slow=26, signal=9):
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        return macd_line, signal_line

    fetched_at = datetime.now(pytz.timezone("Asia/Kolkata")).isoformat()
    errors = {}

    closing_price = prev_close = day_open = day_high = day_low = None
    total_volume = avg_volume_info = None
    ema9 = ema20 = rsi_val = macd_val = macd_sig = vwap = None
    change_pct = None
    trend = "N/A"

    ticker_upper = ticker.upper()
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="2d", interval="1d", actions=False)
        info = t.info or {}

        if not hist.empty:
            last = hist.iloc[-1]
            closing_price = float(last["Close"]) if pd.notna(last.get("Close")) else None
            day_open = float(last["Open"]) if pd.notna(last.get("Open")) else None
            day_high = float(hist["High"].max()) if "High" in hist.columns else None
            day_low = float(hist["Low"].min()) if "Low" in hist.columns else None
            total_volume = int(hist["Volume"].sum()) if "Volume" in hist.columns else None

            close_series = hist["Close"].astype(float)
            ema9 = float(close_series.ewm(span=9, adjust=False).mean().iloc[-1])
            ema20 = float(close_series.ewm(span=20, adjust=False).mean().iloc[-1])

            if len(close_series) >= 14:
                rsi_series = _rsi(close_series, period=14)
                rsi_val = float(rsi_series.iloc[-1]) if not rsi_series.empty else None

            macd_line, signal_line = _macd(close_series)
            macd_val = float(macd_line.iloc[-1]) if not macd_line.empty else None
            macd_sig = float(signal_line.iloc[-1]) if not signal_line.empty else None

            if "Volume" in hist.columns:
                pv = (hist["Close"] * hist["Volume"]).sum()
                tv = hist["Volume"].sum()
                vwap = float(pv / tv) if tv and not np.isnan(tv) else None

        if "previousClose" in info and info.get("previousClose") is not None:
            prev_close = float(info["previousClose"])
        elif hist is not None and len(hist) >= 2:
            prev_close = float(hist["Close"].iloc[-2])

        if closing_price is not None and prev_close not in (None, 0):
            change_pct = ((closing_price - prev_close) / prev_close) * 100.0

        avg_volume_info = info.get("averageVolume")

        if ema9 is not None and ema20 is not None and closing_price is not None:
            if ema9 > ema20 and closing_price > ema20:
                trend = "Up"
            elif ema9 < ema20 and closing_price < ema20:
                trend = "Down"
            else:
                trend = "Sideways"
        else:
            trend = "Insufficient data"

    except Exception as e:
        errors["calc_error"] = str(e)

    rows = [
        ("ticker", ticker_upper, ticker_upper),
        ("fetched_at", fetched_at, fetched_at),
        ("source_used", "yfinance", "yfinance"),
        ("closing_price", _safe_num(closing_price), _fmt_price(closing_price)),
        ("change_pct", _safe_num(change_pct), _fmt_pct(change_pct)),
        ("prev_close", _safe_num(prev_close), _fmt_price(prev_close)),
        ("open", _safe_num(day_open), _fmt_price(day_open)),
        ("day_high", _safe_num(day_high), _fmt_price(day_high)),
        ("day_low", _safe_num(day_low), _fmt_price(day_low)),
        ("volume_today", _safe_num(total_volume), None if total_volume is None else f"{int(total_volume):,}"),
        ("avg_volume_info", _safe_num(avg_volume_info), None if avg_volume_info is None else f"{int(avg_volume_info):,}"),
        ("ema9", _safe_num(ema9), _fmt_price(ema9)),
        ("ema20", _safe_num(ema20), _fmt_price(ema20)),
        ("rsi_14", _safe_num(rsi_val), None if rsi_val is None else f"{rsi_val:.2f}"),
        ("macd", _safe_num(macd_val), None if macd_val is None else f"{macd_val:.6f}"),
        ("macd_signal", _safe_num(macd_sig), None if macd_sig is None else f"{macd_sig:.6f}"),
        ("vwap", _safe_num(vwap), _fmt_price(vwap)),
        ("trend_ema9_20", trend, trend),
        ("errors", json.dumps(errors) if errors else None, json.dumps(errors) if errors else None),
    ]

    return pd.DataFrame(rows, columns=["key", "value_raw", "value_fmt"])


@tool
def buyback_info() -> pd.DataFrame:
    """Buyback events opening tomorrow."""
    try:
        df = pd.read_html("https://www.icicidirect.com/ipo/buybacks")[0]
        df = df.rename(columns={
            "Name": "company_name",
            "Start Date": "start_date",
            "End Date": "end_date",
            "Max Buyback Price": "max_buyback_price",
        }).drop(columns=["Action"], errors="ignore")

        for col in ["start_date", "end_date"]:
            df[col] = pd.to_datetime(df[col], format="%b %d, %Y", errors="coerce").dt.strftime("%d/%m/%y")

        target = (datetime.today() + timedelta(days=1)).strftime("%d/%m/%y")
        return df[df["start_date"] == target]
    except Exception:
        return pd.DataFrame({"Error": ["Failed to fetch buyback data"]})


@tool
def ipo_info() -> pd.DataFrame:
    """IPO events opening tomorrow."""
    try:
        df = pd.read_html("https://www.icicidirect.com/ipo/upcoming-ipos")[0]
        df = df.rename(columns={
            "IPO Name": "ipo_name",
            "Issue Size (In Cr.)": "issue_size_cr",
            "Lot Size": "lot_size",
            "Price Band ()": "price_band",
            "Open Date": "start_date",
            "Close Date": "end_date",
        })

        for col in ["start_date", "end_date"]:
            df[col] = df[col].replace("-", None)
            df[col] = pd.to_datetime(df[col], format="%b %d, %Y", errors="coerce").dt.strftime("%d/%m/%y")

        target = (datetime.today() + timedelta(days=1)).strftime("%d/%m/%y")
        return df[df["start_date"] == target]
    except Exception:
        return pd.DataFrame({"Error": ["Failed to fetch IPO data"]})


# ── AGENTS ───────────────────────────────────────────────────────────────────

stock_researcher = Agent(
    llm=my_llm,
    role="Data Collector",
    goal="Get stock data for multiple tickers using stock_info tool.",
    backstory="Use stock_info for each ticker. Skip web search.",
    tools=[stock_info],
    verbose=False,
    allow_delegation=False,
    max_execution_time=75,
)

technical_analyst = Agent(
    llm=my_llm,
    role="Technical Analyst",
    goal="Calculate technical indicators for each ticker.",
    backstory="Use technicals_calc for each ticker. Return partial data if incomplete.",
    tools=[technicals_calc],
    verbose=False,
    allow_delegation=False,
    max_execution_time=75,
)

ipo_buyback_reporter = Agent(
    llm=my_llm,
    role="Events Collector",
    goal="Get tomorrow's IPO and buyback events.",
    backstory="Use ipo_info and buyback_info. Use SerperDevTool only for company details if events found.",
    tools=[ipo_info, buyback_info, SerperDevTool()],
    verbose=False,
    allow_delegation=False,
    max_execution_time=90,
)

report_writer = Agent(
    llm=my_llm,
    role="Report Writer",
    goal="Write narrative paragraphs about stock performance and technicals, then events.",
    backstory="Write flowing paragraphs, not tables. Use current date. Include partial data.",
    tools=[],
    verbose=False,
    allow_delegation=False,
    max_execution_time=90,
)


# ── TASKS ────────────────────────────────────────────────────────────────────

collect_stock_info = Task(
    description=(
        "Parse the input for multiple tickers (comma-separated or space-separated). "
        "Use stock_info tool for each ticker. "
        "Return structured data with ticker, closing_price, change_pct, prev_close, open, day_high, day_low, volume. "
        "Use partial data if some tickers fail."
    ),
    expected_output="Structured stock data for each ticker with price and volume metrics",
    agent=stock_researcher,
)

perform_analysis = Task(
    description=(
        "Use technicals_calc tool for each ticker from previous task. "
        "Extract technical indicators: ema9, ema20, rsi_14, macd, trend_ema9_20, vwap, volume_analysis. "
        "Include partial data with null values for missing indicators."
    ),
    expected_output="Technical analysis data per ticker with indicators and trend information",
    agent=technical_analyst,
    context=[collect_stock_info],
)

ipo_buyback_report = Task(
    description=(
        "Use ipo_info and buyback_info tools to find events opening tomorrow. "
        "If companies found, use SerperDevTool to get brief company info (3-4 lines). "
        "Return event details with company information. "
        "If no events, return empty result."
    ),
    expected_output="IPO and buyback events for tomorrow with company details if available",
    agent=ipo_buyback_reporter,
)

final_report = Task(
    description=(
        f"Write a narrative report with current date ({datetime.now().strftime('%d %B %Y')}). "
        "Structure: "
        "# Daily Stock Report - [Current Date] "
        "## Stock Performance "
        "For each stock write 2-3 paragraph summary covering: "
        "- Daily performance (price, change, volume) in first paragraph "
        "- Technical analysis (EMA trend, RSI levels, MACD signals) in second paragraph "
        "## Tomorrow's Corporate Events "
        "Write paragraphs about IPO/buyback events with company info if available. "
        "If no events, write 'No corporate events scheduled for tomorrow.' "
        "End with disclaimer paragraph."
    ),
    expected_output="Narrative markdown report with paragraphs (not tables) covering stock performance and events",
    agent=report_writer,
    context=[collect_stock_info, perform_analysis, ipo_buyback_report],
)


# ── CREW ─────────────────────────────────────────────────────────────────────

crew = Crew(
    agents=[stock_researcher, technical_analyst, ipo_buyback_reporter, report_writer],
    tasks=[collect_stock_info, perform_analysis, ipo_buyback_report, final_report],
    process=Process.sequential,
    verbose=False,
)


# ── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tickers_input = input("Enter stock tickers (comma or space separated): ")

    collect_stock_info.description = (
        f"Parse these tickers: {tickers_input}. "
        "Use stock_info tool for each ticker. "
        "Return structured data with ticker, closing_price, change_pct, prev_close, open, day_high, day_low, volume. "
        "Use partial data if some tickers fail."
    )

    result = crew.kickoff()
    print(result)
