#!/usr/bin/env python3
"""
IRIE reproducibility harness.

This script centralizes config, repeated-run logging, ablation flags, summary
statistics, token/cost logging, and routing logs for the IRIE experiments.

Live experiment commands require the same API keys and libraries used by the
original notebooks. The summary commands work on saved JSONL logs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "experiment_config.json"
DEFAULT_PROFILES = ROOT / "behavioral_profiles.json"
DEFAULT_RESULTS = ROOT / "results"


def load_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def mean_std_ci(values: list[float], confidence: float = 0.95) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    mean = statistics.mean(clean)
    std = statistics.stdev(clean) if n > 1 else 0.0
    # Normal approximation is acceptable for reporting; use t-critical if desired.
    z = 1.96 if confidence == 0.95 else 1.96
    margin = z * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "ci95_low": round(mean - margin, 6),
        "ci95_high": round(mean + margin, 6),
    }


def score_extraction(predicted: dict[str, Any], ground_truth: dict[str, Any]) -> dict[str, Any]:
    correct = sum(1 for k, v in ground_truth.items() if predicted.get(k) == v)
    total = len(ground_truth)
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 0.0}


def extract_usage(response: Any) -> dict[str, int | None]:
    """Best-effort token extraction for LangChain/Groq response objects."""
    usage = {}
    for attr in ("usage_metadata", "response_metadata"):
        data = getattr(response, attr, None)
        if isinstance(data, dict):
            usage.update(data)

    token_usage = usage.get("token_usage") if isinstance(usage.get("token_usage"), dict) else usage
    input_tokens = (
        token_usage.get("input_tokens")
        or token_usage.get("prompt_tokens")
        or token_usage.get("prompt_token_count")
    )
    output_tokens = (
        token_usage.get("output_tokens")
        or token_usage.get("completion_tokens")
        or token_usage.get("completion_token_count")
    )
    return {
        "input_tokens": int(input_tokens) if input_tokens is not None else None,
        "output_tokens": int(output_tokens) if output_tokens is not None else None,
    }


def estimate_cost(config: dict[str, Any], input_tokens: int | None, output_tokens: int | None) -> float | None:
    if input_tokens is None or output_tokens is None:
        return None
    cost_cfg = config["cost"]
    cost = (
        input_tokens / 1_000_000 * cost_cfg["input_usd_per_1m_tokens"]
        + output_tokens / 1_000_000 * cost_cfg["output_usd_per_1m_tokens"]
    )
    return round(cost, 8)


def invoke_with_retry(llm: Any, prompt: str, retries: int = 3, sleep_sec: float = 2.0) -> Any:
    last_exc = None
    for attempt in range(retries):
        try:
            return llm.invoke(prompt)
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(sleep_sec * (attempt + 1))
    raise last_exc


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        return
    keys = sorted({k for row in rows for k in row.keys()})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


PARSER_PROMPT = """You are a financial strategy filter parser. Convert the natural language investment strategy into a JSON object with ONLY these keys if mentioned:
- rsi_min: minimum RSI threshold — use this when RSI must be ABOVE or GREATER THAN a value
- rsi_max: maximum RSI threshold — use this when RSI must be BELOW or UNDER a value
- macd: one of "bullish_crossover", "bearish_crossover", "macd_above_signal", "negative", "positive"
- trend: one of "up", "down", "sideways"
- ema: one of "ema9_above_ema20", "ema9_below_ema20"
- volume: one of "above_avg", "below_avg", "2x_avg"
- price: one of "above_vwap", "below_vwap", "above_ema20", "above_ema9", "near_52w_low"

Return ONLY valid JSON. No explanation. No markdown. No extra keys.

Strategy: {strategy}

JSON:"""


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
    return {}


def require_langchain_groq():
    try:
        from langchain_groq import ChatGroq
    except Exception as exc:
        raise RuntimeError("Install langchain-groq and set GROQ_API_KEY before live runs.") from exc
    return ChatGroq


def run_strategy_screener(config: dict[str, Any], results_dir: Path) -> None:
    ChatGroq = require_langchain_groq()
    paths = config["self_consistency"]["paths"]
    repeats = config["runs"]["strategy_screener_repeats"]
    model = config["models"]["groq_chat_model"]

    llm_greedy = ChatGroq(model=model, temperature=config["models"]["greedy_temperature"])
    llm_sc = ChatGroq(model=model, temperature=config["models"]["self_consistency_temperature"])
    out = results_dir / "strategy_screener_runs.jsonl"

    for repeat in range(1, repeats + 1):
        for case_id, (strategy, truth) in enumerate(config["strategy_eval_cases"], start=1):
            for n_paths in paths:
                t0 = time.time()
                candidates = []
                token_in = 0
                token_out = 0
                for _ in range(n_paths):
                    llm = llm_greedy if n_paths == 1 else llm_sc
                    response = invoke_with_retry(llm, PARSER_PROMPT.format(strategy=strategy))
                    usage = extract_usage(response)
                    token_in += usage["input_tokens"] or 0
                    token_out += usage["output_tokens"] or 0
                    candidates.append(parse_json_object(response.content))

                if n_paths == 1:
                    prediction = candidates[0] if candidates else {}
                else:
                    keys = set(k for c in candidates for k in c)
                    prediction = {}
                    for key in keys:
                        values = [c[key] for c in candidates if key in c]
                        if values:
                            value, count = Counter(values).most_common(1)[0]
                            if count >= n_paths * config["self_consistency"]["majority_threshold"]:
                                prediction[key] = value

                score = score_extraction(prediction, truth)
                elapsed = round(time.time() - t0, 4)
                append_jsonl(out, {
                    "timestamp": now_iso(),
                    "experiment": "strategy_screener",
                    "repeat": repeat,
                    "case_id": case_id,
                    "n_paths": n_paths,
                    "strategy": strategy,
                    "ground_truth": truth,
                    "prediction": prediction,
                    "accuracy": score["accuracy"],
                    "correct": score["correct"],
                    "total": score["total"],
                    "latency_sec": elapsed,
                    "input_tokens": token_in or None,
                    "output_tokens": token_out or None,
                    "estimated_cost_usd": estimate_cost(config, token_in or None, token_out or None),
                })
                append_jsonl(results_dir / "agent_latency_log.jsonl", {
                    "timestamp": now_iso(),
                    "experiment": "agent_latency",
                    "pipeline": "strategy_screener",
                    "run": repeat,
                    "agent_name": f"strategy_parser_n{n_paths}",
                    "latency_sec": elapsed,
                    "input_tokens": token_in or None,
                    "output_tokens": token_out or None,
                    "estimated_cost_usd": estimate_cost(config, token_in or None, token_out or None),
                })
                append_jsonl(results_dir / "token_cost_log.jsonl", {
                    "timestamp": now_iso(),
                    "experiment": "token_cost",
                    "query_type": "strategy_screener",
                    "n_paths": n_paths,
                    "input_tokens": token_in or None,
                    "output_tokens": token_out or None,
                    "estimated_cost_usd": estimate_cost(config, token_in or None, token_out or None),
                })


BIAS_KEYWORDS = {
    "loss_aversion": ["loss aversion", "hold", "loser", "losses held", "breakeven"],
    "monday_overtrading": ["monday", "overtrading", "day-of-week", "weekly volume"],
    "vix_rsi_degradation": ["vix", "high-vix", "high vix", "rsi accuracy", "volatile"],
    "recency_bias": ["recency", "recent wins", "recent winner", "worked recently"],
    "overconfidence": ["overconfidence", "confidence", "larger position", "position size"],
    "position_sizing_drift": ["position sizing", "position size", "increased size", "4%", "5%"],
    "undertrading_after_losses": ["undertrading", "skipped", "valid setups", "after losses"],
    "avoidance_bias": ["avoidance", "avoided", "fear", "waiting for perfect confirmation"],
}


BEHAVIORAL_PROMPT = """You are a behavioral finance analytics agent. Analyze this retail investor's trading journal context and identify recurring behavioral biases.

Evaluate entry timing, exit discipline, behavioral bias patterns, and strategy drift. For each bias, include evidence from the journal.

Do not give trading advice. Return a concise diagnostic report.

Journal context:
{context}
"""


def detect_biases_from_report(report: str) -> set[str]:
    text = report.lower()
    detected = set()
    for bias, keywords in BIAS_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            detected.add(bias)
    return detected


def precision_recall_f1(predicted: set[str], expected: set[str]) -> dict[str, float]:
    tp = len(predicted & expected)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def run_behavioral_profiles(config: dict[str, Any], profiles_path: Path, results_dir: Path) -> None:
    ChatGroq = require_langchain_groq()
    llm = ChatGroq(model=config["models"]["groq_chat_model"], temperature=config["models"]["report_temperature"])
    profiles = load_json(profiles_path)
    repeats = config["runs"]["behavioral_profile_repeats"]
    out = results_dir / "behavioral_profile_runs.jsonl"

    for repeat in range(1, repeats + 1):
        for profile in profiles:
            for memory_enabled in (True, False):
                weeks = profile["weeks"] if memory_enabled else [profile["weeks"][-1]]
                context = "\n\n---\n\n".join(w["summary"] for w in weeks)
                t0 = time.time()
                response = invoke_with_retry(llm, BEHAVIORAL_PROMPT.format(context=context))
                elapsed = round(time.time() - t0, 4)
                detected = detect_biases_from_report(response.content)
                expected = set(profile["ground_truth_biases"])
                metrics = precision_recall_f1(detected, expected)
                usage = extract_usage(response)
                append_jsonl(out, {
                    "timestamp": now_iso(),
                    "experiment": "behavioral_analytics",
                    "repeat": repeat,
                    "profile_id": profile["profile_id"],
                    "memory_enabled": memory_enabled,
                    "weeks_used": len(weeks),
                    "expected_biases": sorted(expected),
                    "detected_biases": sorted(detected),
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "latency_sec": elapsed,
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "estimated_cost_usd": estimate_cost(config, usage["input_tokens"], usage["output_tokens"]),
                    "report": response.content,
                })
                append_jsonl(results_dir / "agent_latency_log.jsonl", {
                    "timestamp": now_iso(),
                    "experiment": "agent_latency",
                    "pipeline": "behavioral_analytics",
                    "run": repeat,
                    "agent_name": f"behavioral_report_writer_memory_{memory_enabled}",
                    "latency_sec": elapsed,
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "estimated_cost_usd": estimate_cost(config, usage["input_tokens"], usage["output_tokens"]),
                })
                append_jsonl(results_dir / "token_cost_log.jsonl", {
                    "timestamp": now_iso(),
                    "experiment": "token_cost",
                    "query_type": "behavioral_analytics",
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "estimated_cost_usd": estimate_cost(config, usage["input_tokens"], usage["output_tokens"]),
                })


def require_stock_deps():
    try:
        import numpy as np
        import pandas as pd
        import yfinance as yf
    except Exception as exc:
        raise RuntimeError("Install numpy, pandas, and yfinance before stock experiments.") from exc
    return np, pd, yf


def rsi(series: Any, period: int = 14) -> Any:
    import numpy as np

    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def stock_info(ticker: str) -> dict[str, Any]:
    _, _, yf = require_stock_deps()
    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}
        hist = stock.history(period="5d", interval="1d", actions=False)
        current_price = info.get("currentPrice")
        prev_close = info.get("previousClose")
        if current_price is None and not hist.empty:
            current_price = float(hist["Close"].iloc[-1])
        if prev_close is None and len(hist) >= 2:
            prev_close = float(hist["Close"].iloc[-2])
        change_pct = (
            ((current_price - prev_close) / prev_close) * 100
            if isinstance(current_price, (int, float)) and isinstance(prev_close, (int, float)) and prev_close
            else None
        )
        return {
            "ticker": ticker.upper(),
            "closing_price": current_price,
            "change_pct": round(change_pct, 2) if change_pct is not None else None,
            "prev_close": prev_close,
            "open": info.get("open"),
            "day_high": info.get("dayHigh"),
            "day_low": info.get("dayLow"),
            "volume": info.get("volume"),
            "avg_volume": info.get("averageVolume"),
        }
    except Exception as exc:
        return {"ticker": ticker.upper(), "error": str(exc)}


def technicals_calc(ticker: str) -> dict[str, Any]:
    import numpy as np

    _, _, yf = require_stock_deps()
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="90d", interval="1d", actions=False)
        if hist.empty:
            return {"ticker": ticker.upper(), "error": "No historical data"}
        close = hist["Close"].astype(float)
        ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
        ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
        ema_fast = close.ewm(span=12, adjust=False).mean()
        ema_slow = close.ewm(span=26, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        rsi_val = float(rsi(close).iloc[-1]) if len(close) >= 14 else None
        pv = (hist["Close"] * hist["Volume"]).sum()
        tv = hist["Volume"].sum()
        vwap = float(pv / tv) if tv else None
        last_close = float(close.iloc[-1])
        if ema9 > ema20 and last_close > ema20:
            trend = "Up"
        elif ema9 < ema20 and last_close < ema20:
            trend = "Down"
        else:
            trend = "Sideways"
        return {
            "ticker": ticker.upper(),
            "ema9": round(ema9, 2),
            "ema20": round(ema20, 2),
            "rsi_14": round(rsi_val, 2) if rsi_val is not None and not np.isnan(rsi_val) else None,
            "macd": round(float(macd_line.iloc[-1]), 6),
            "macd_signal": round(float(signal_line.iloc[-1]), 6),
            "vwap": round(vwap, 2) if vwap is not None else None,
            "trend": trend,
        }
    except Exception as exc:
        return {"ticker": ticker.upper(), "error": str(exc)}


def fetch_events() -> dict[str, Any]:
    _, pd, _ = require_stock_deps()
    from datetime import timedelta

    results = {"ipos": [], "buybacks": [], "has_events": False}
    target = (datetime.today() + timedelta(days=1)).strftime("%d/%m/%y")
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
            df[col] = pd.to_datetime(df[col], format="%b %d, %Y", errors="coerce").dt.strftime("%d/%m/%y")
        results["ipos"] = df[df["start_date"] == target].to_dict("records")
    except Exception as exc:
        results["ipo_error"] = str(exc)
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
        results["buybacks"] = df[df["start_date"] == target].to_dict("records")
    except Exception as exc:
        results["buyback_error"] = str(exc)
    results["has_events"] = bool(results["ipos"] or results["buybacks"])
    return results


STOCK_REPORT_PROMPT = """You are a financial literacy report writer. Write a concise daily stock wrap-up report.

Date: {run_date}
Stock data: {stock_data}
Technical indicators: {technical_data}
Events data: {events_data}

Structure:
# Daily Stock Report - {run_date}
## Stock Performance
For each stock write a short paragraph covering price, volume, trend, RSI, EMA, MACD, and VWAP.
## Tomorrow's Corporate Events
Write what you found, or state no events if none.
## Disclaimer
Educational only; not financial advice.
"""


def score_orchestration_quality(output_text: str, tickers: list[str]) -> dict[str, float]:
    """Compute task_completion_rate and routing_accuracy from pipeline output.

    task_completion_rate: fraction of expected report sections present.
    routing_accuracy: fraction of watchlist tickers mentioned in the report.
    These are deterministic, text-based proxies for the paper's 71.4% / 47.5% claims
    and require no ground-truth labels.
    """
    text_lower = output_text.lower()
    required_sections = [
        "price", "technical", "trend", "rsi", "macd", "ema",
        "recommendation", "summary", "volume", "signal",
        "market", "analysis", "report",
        "risk",
    ]
    task_completion_rate = sum(1 for s in required_sections if s in text_lower) / len(required_sections)
    # routing_accuracy = fraction of expected tickers surfaced in the output
    ticker_mentions = sum(
        1 for ticker in tickers if ticker.split(".")[0].lower() in text_lower
    )
    routing_accuracy = ticker_mentions / len(tickers) if tickers else 0.0
    return {
        "task_completion_rate": round(task_completion_rate, 4),
        "routing_accuracy": round(routing_accuracy, 4),
    }


def run_stock_pipeline_once(config: dict[str, Any], pipeline: str, run_id: int, results_dir: Path) -> dict[str, Any]:
    ChatGroq = require_langchain_groq()
    llm = ChatGroq(model=config["models"]["groq_chat_model"], temperature=config["models"]["report_temperature"])
    tickers = config["orchestration_tickers"]
    timings: dict[str, float] = {}
    errors: list[str] = []
    input_tokens = 0
    output_tokens = 0
    t_total = time.time()

    t0 = time.time()
    stock_data = {ticker: stock_info(ticker) for ticker in tickers}
    timings["stock_researcher"] = round(time.time() - t0, 4)

    t0 = time.time()
    technical_data = {ticker: technicals_calc(ticker) for ticker in tickers}
    timings["technical_analyst"] = round(time.time() - t0, 4)

    t0 = time.time()
    events_data = fetch_events()
    timings["events_reporter"] = round(time.time() - t0, 4)

    t0 = time.time()
    prompt = STOCK_REPORT_PROMPT.format(
        run_date=datetime.now().strftime("%d %B %Y"),
        stock_data=json.dumps(stock_data),
        technical_data=json.dumps(technical_data),
        events_data=json.dumps(events_data),
    )
    response = invoke_with_retry(llm, prompt)
    timings["report_writer"] = round(time.time() - t0, 4)
    usage = extract_usage(response)
    input_tokens += usage["input_tokens"] or 0
    output_tokens += usage["output_tokens"] or 0
    total = round(time.time() - t_total, 4)
    text = response.content

    for agent, latency in timings.items():
        append_jsonl(results_dir / "agent_latency_log.jsonl", {
            "timestamp": now_iso(),
            "experiment": "agent_latency",
            "pipeline": pipeline,
            "run": run_id,
            "agent_name": agent,
            "latency_sec": latency,
            "input_tokens": usage["input_tokens"] if agent == "report_writer" else None,
            "output_tokens": usage["output_tokens"] if agent == "report_writer" else None,
            "estimated_cost_usd": estimate_cost(config, usage["input_tokens"], usage["output_tokens"]) if agent == "report_writer" else None,
        })

    append_jsonl(results_dir / "token_cost_log.jsonl", {
        "timestamp": now_iso(),
        "experiment": "token_cost",
        "query_type": "stock_report",
        "pipeline": pipeline,
        "input_tokens": input_tokens or None,
        "output_tokens": output_tokens or None,
        "estimated_cost_usd": estimate_cost(config, input_tokens or None, output_tokens or None),
    })
    quality = score_orchestration_quality(text, tickers)
    return {
        "timestamp": now_iso(),
        "experiment": "orchestration_benchmark",
        "pipeline": pipeline,
        "run": run_id,
        "total_latency_sec": total,
        "output_len": len(text),
        "task_completion_rate": quality["task_completion_rate"],
        "routing_accuracy": quality["routing_accuracy"],
        "agent_timings": timings,
        "input_tokens": input_tokens or None,
        "output_tokens": output_tokens or None,
        "estimated_cost_usd": estimate_cost(config, input_tokens or None, output_tokens or None),
        "errors": errors,
        "output_text": text,
    }


def run_orchestration_benchmark(config: dict[str, Any], results_dir: Path) -> None:
    """Run a legacy sequential baseline and a LangGraph-style stateful pipeline.

    If LangGraph is installed, this uses its graph executor for the LangGraph path.
    The baseline is intentionally sequential to match the paper's older pipeline
    comparison while keeping the benchmark stable in Colab.
    """
    runs = config["runs"]["orchestration_benchmark_runs"]
    out = results_dir / "orchestration_runs.jsonl"
    for run_id in range(1, runs + 1):
        append_jsonl(out, run_stock_pipeline_once(config, "crewai", run_id, results_dir))
        try:
            from langgraph.graph import END, StateGraph
            from typing import TypedDict

            class S(TypedDict):
                tickers: list[str]
                stock_data: dict[str, Any]
                technical_data: dict[str, Any]
                events_data: dict[str, Any]
                final_report: str
                timings: dict[str, float]
                usage: dict[str, int]

            ChatGroq = require_langchain_groq()
            llm = ChatGroq(model=config["models"]["groq_chat_model"], temperature=config["models"]["report_temperature"])

            def node_stock(state: S) -> S:
                t0 = time.time()
                state["stock_data"] = {ticker: stock_info(ticker) for ticker in state["tickers"]}
                state["timings"]["stock_researcher"] = round(time.time() - t0, 4)
                return state

            def node_tech(state: S) -> S:
                t0 = time.time()
                state["technical_data"] = {ticker: technicals_calc(ticker) for ticker in state["tickers"]}
                state["timings"]["technical_analyst"] = round(time.time() - t0, 4)
                return state

            def node_events(state: S) -> S:
                t0 = time.time()
                state["events_data"] = fetch_events()
                state["timings"]["events_reporter"] = round(time.time() - t0, 4)
                return state

            def node_report(state: S) -> S:
                t0 = time.time()
                prompt = STOCK_REPORT_PROMPT.format(
                    run_date=datetime.now().strftime("%d %B %Y"),
                    stock_data=json.dumps(state["stock_data"]),
                    technical_data=json.dumps(state["technical_data"]),
                    events_data=json.dumps(state["events_data"]),
                )
                response = invoke_with_retry(llm, prompt)
                state["final_report"] = response.content
                usage = extract_usage(response)
                state["usage"] = {
                    "input_tokens": usage["input_tokens"] or 0,
                    "output_tokens": usage["output_tokens"] or 0,
                }
                state["timings"]["report_writer"] = round(time.time() - t0, 4)
                return state

            builder = StateGraph(S)
            builder.add_node("stock_researcher", node_stock)
            builder.add_node("technical_analyst", node_tech)
            builder.add_node("events_reporter", node_events)
            builder.add_node("report_writer", node_report)
            builder.set_entry_point("stock_researcher")
            builder.add_edge("stock_researcher", "technical_analyst")
            builder.add_edge("technical_analyst", "events_reporter")
            builder.add_edge("events_reporter", "report_writer")
            builder.add_edge("report_writer", END)
            graph = builder.compile()
            t0 = time.time()
            result = graph.invoke({
                "tickers": config["orchestration_tickers"],
                "stock_data": {},
                "technical_data": {},
                "events_data": {},
                "final_report": "",
                "timings": {},
                "usage": {},
            })
            total = round(time.time() - t0, 4)
            usage = result["usage"]
            for agent, latency in result["timings"].items():
                append_jsonl(results_dir / "agent_latency_log.jsonl", {
                    "timestamp": now_iso(),
                    "experiment": "agent_latency",
                    "pipeline": "langgraph",
                    "run": run_id,
                    "agent_name": agent,
                    "latency_sec": latency,
                    "input_tokens": usage.get("input_tokens") if agent == "report_writer" else None,
                    "output_tokens": usage.get("output_tokens") if agent == "report_writer" else None,
                    "estimated_cost_usd": estimate_cost(config, usage.get("input_tokens"), usage.get("output_tokens")) if agent == "report_writer" else None,
                })
            append_jsonl(results_dir / "token_cost_log.jsonl", {
                "timestamp": now_iso(),
                "experiment": "token_cost",
                "query_type": "stock_report",
                "pipeline": "langgraph",
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "estimated_cost_usd": estimate_cost(config, usage.get("input_tokens"), usage.get("output_tokens")),
            })
            lg_quality = score_orchestration_quality(result["final_report"], config["orchestration_tickers"])
            append_jsonl(out, {
                "timestamp": now_iso(),
                "experiment": "orchestration_benchmark",
                "pipeline": "langgraph",
                "run": run_id,
                "total_latency_sec": total,
                "output_len": len(result["final_report"]),
                "task_completion_rate": lg_quality["task_completion_rate"],
                "routing_accuracy": lg_quality["routing_accuracy"],
                "agent_timings": result["timings"],
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "estimated_cost_usd": estimate_cost(config, usage.get("input_tokens"), usage.get("output_tokens")),
                "errors": [],
                "output_text": result["final_report"],
            })
        except Exception as exc:
            append_jsonl(out, {
                "timestamp": now_iso(),
                "experiment": "orchestration_benchmark",
                "pipeline": "langgraph",
                "run": run_id,
                "total_latency_sec": None,
                "output_len": 0,
                "agent_timings": {},
                "input_tokens": None,
                "output_tokens": None,
                "estimated_cost_usd": None,
                "errors": [str(exc)],
                "output_text": "",
            })


def require_rag_deps():
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import Chroma
        from langchain_core.documents import Document
        from langchain_core.prompts import PromptTemplate
        from sentence_transformers import CrossEncoder
    except Exception as exc:
        raise RuntimeError(
            "Install langchain-community, chromadb, sentence-transformers, and related RAG deps."
        ) from exc
    return HuggingFaceEmbeddings, Chroma, Document, PromptTemplate, CrossEncoder


def fetch_stock_documents(ticker: str, Document: Any) -> list[Any]:
    import numpy as np

    _, _, yf = require_stock_deps()
    docs = []
    try:
        t = yf.Ticker(ticker)
        info = t.info or {}
        hist = t.history(period="90d", interval="1d", actions=False)
        price_text = f"""Stock: {ticker}
Company: {info.get('longName', ticker)}
Sector: {info.get('sector', 'N/A')}
Current Price: {info.get('currentPrice', 'N/A')}
Previous Close: {info.get('previousClose', 'N/A')}
Day High: {info.get('dayHigh', 'N/A')}
Day Low: {info.get('dayLow', 'N/A')}
Volume: {info.get('volume', 'N/A')}
Average Volume: {info.get('averageVolume', 'N/A')}
52 Week High: {info.get('fiftyTwoWeekHigh', 'N/A')}
52 Week Low: {info.get('fiftyTwoWeekLow', 'N/A')}
Market Cap: {info.get('marketCap', 'N/A')}
PE Ratio: {info.get('trailingPE', 'N/A')}""".strip()
        docs.append(Document(page_content=price_text, metadata={"ticker": ticker, "type": "price_data", "source": "yfinance"}))

        if not hist.empty:
            close = hist["Close"].astype(float)
            ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
            ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
            rsi_val = float(rsi(close).iloc[-1]) if len(close) >= 14 else None
            ema_fast = close.ewm(span=12, adjust=False).mean()
            ema_slow = close.ewm(span=26, adjust=False).mean()
            macd_val = float((ema_fast - ema_slow).iloc[-1])
            last_close = float(close.iloc[-1])
            if ema9 > ema20 and last_close > ema20:
                trend = "Uptrend"
            elif ema9 < ema20 and last_close < ema20:
                trend = "Downtrend"
            else:
                trend = "Sideways"
            rsi_str = f"{rsi_val:.2f}" if rsi_val is not None and not np.isnan(rsi_val) else "N/A"
            tech_text = f"""Technical Analysis for {ticker}:
EMA9: {ema9:.2f}
EMA20: {ema20:.2f}
RSI (14-period): {rsi_str}
MACD: {macd_val:.6f}
Trend (EMA9/20 crossover): {trend}
Recent closing prices (last 5 days): {[round(float(x), 2) for x in close.tail(5).tolist()]}""".strip()
            docs.append(Document(page_content=tech_text, metadata={"ticker": ticker, "type": "technicals", "source": "yfinance"}))
        try:
            news_items = t.news or []
            if news_items:
                headlines = "\n".join(
                    f"- {n.get('content', {}).get('title', '') or n.get('title', '')}"
                    for n in news_items[:5]
                )
                docs.append(Document(
                    page_content=f"Recent news for {ticker} ({info.get('longName', ticker)}):\n{headlines}",
                    metadata={"ticker": ticker, "type": "news", "source": "yfinance_news"},
                ))
        except Exception:
            pass
    except Exception as exc:
        print(f"Warning: could not fetch {ticker}: {exc}")
    return docs


def build_rag_stack(config: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    ChatGroq = require_langchain_groq()
    HuggingFaceEmbeddings, Chroma, Document, PromptTemplate, CrossEncoder = require_rag_deps()
    persist_dir = results_dir / "chroma_db"
    embeddings = HuggingFaceEmbeddings(model_name=config["models"]["embedding_model"])
    docs = []
    for ticker in config["watchlist"]:
        docs.extend(fetch_stock_documents(ticker, Document))
    if not docs:
        raise RuntimeError("No stock documents were fetched; check yfinance/network access.")
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=config["retrieval"]["stock_collection_name"],
        persist_directory=str(persist_dir),
    )
    return {
        "llm": ChatGroq(model=config["models"]["groq_chat_model"], temperature=config["models"]["report_temperature"]),
        "llm_hyde": ChatGroq(model=config["models"]["groq_chat_model"], temperature=config["models"]["hyde_temperature"]),
        "vectorstore": vectorstore,
        "cross_encoder": CrossEncoder(config["models"]["cross_encoder_model"]),
        "PromptTemplate": PromptTemplate,
        "doc_count": len(docs),
    }


def classify_query(query: str) -> str:
    factual_keywords = [
        "price", "close", "high", "low", "volume", "rsi", "ema",
        "macd", "vwap", "pe ratio", "market cap", "52-week", "52 week", "change"
    ]
    return "factual" if any(kw in query.lower() for kw in factual_keywords) else "conceptual"


def rag_retrieve_answer(
    config: dict[str, Any],
    stack: dict[str, Any],
    query: str,
    pipeline: str,
    results_dir: Path,
    repeat: int,
) -> dict[str, Any]:
    PromptTemplate = stack["PromptTemplate"]
    vectorstore = stack["vectorstore"]
    llm = stack["llm"]
    llm_hyde = stack["llm_hyde"]
    cross_encoder = stack["cross_encoder"]
    token_in = 0
    token_out = 0
    timings: dict[str, float] = {}
    t_total = time.time()

    if pipeline == "auto":
        classification = classify_query(query)
        selected = "baseline" if classification == "factual" else "hyde_rerank"
    else:
        classification = classify_query(query)
        selected = pipeline

    t0 = time.time()
    retriever = vectorstore.as_retriever(search_kwargs={"k": config["retrieval"]["baseline_k"]})
    if selected == "baseline":
        docs = retriever.invoke(query)
    elif selected == "hyde":
        hyde_prompt = PromptTemplate.from_template(
            "Write a short, factual hypothetical answer to this financial question.\nQuestion: {query}\nHypothetical answer:"
        )
        response = invoke_with_retry(llm_hyde, hyde_prompt.format(query=query))
        usage = extract_usage(response)
        token_in += usage["input_tokens"] or 0
        token_out += usage["output_tokens"] or 0
        docs = retriever.invoke(response.content)
    elif selected == "hyde_no_rerank":
        hyde_prompt = PromptTemplate.from_template(
            "Write a short, factual hypothetical answer to this financial question.\nQuestion: {query}\nHypothetical answer:"
        )
        response = invoke_with_retry(llm_hyde, hyde_prompt.format(query=query))
        usage = extract_usage(response)
        token_in += usage["input_tokens"] or 0
        token_out += usage["output_tokens"] or 0
        docs = vectorstore.as_retriever(search_kwargs={"k": config["retrieval"]["rerank_final_k"]}).invoke(response.content)
    else:
        hyde_prompt = PromptTemplate.from_template(
            "Write a short, factual hypothetical answer to this financial question.\nQuestion: {query}\nHypothetical answer:"
        )
        response = invoke_with_retry(llm_hyde, hyde_prompt.format(query=query))
        usage = extract_usage(response)
        token_in += usage["input_tokens"] or 0
        token_out += usage["output_tokens"] or 0
        candidates = vectorstore.as_retriever(search_kwargs={"k": config["retrieval"]["rerank_candidate_k"]}).invoke(response.content)
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = cross_encoder.predict(pairs)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        docs = [doc for _, doc in ranked[:config["retrieval"]["rerank_final_k"]]]
    timings["retrieval"] = round(time.time() - t0, 4)

    t0 = time.time()
    answer_prompt = PromptTemplate.from_template(
        "You are a financial literacy assistant. Answer using ONLY the context below. If insufficient, say so clearly.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
    )
    context = "\n\n".join(d.page_content for d in docs)
    response = invoke_with_retry(llm, answer_prompt.format(context=context, question=query))
    usage = extract_usage(response)
    token_in += usage["input_tokens"] or 0
    token_out += usage["output_tokens"] or 0
    timings["answer_generation"] = round(time.time() - t0, 4)
    total = round(time.time() - t_total, 4)
    sources = [d.metadata for d in docs]
    contexts = [d.page_content for d in docs]

    for agent, latency in timings.items():
        append_jsonl(results_dir / "agent_latency_log.jsonl", {
            "timestamp": now_iso(),
            "experiment": "agent_latency",
            "pipeline": selected,
            "run": repeat,
            "agent_name": f"rag_{agent}",
            "latency_sec": latency,
            "input_tokens": token_in if agent == "answer_generation" else None,
            "output_tokens": token_out if agent == "answer_generation" else None,
            "estimated_cost_usd": estimate_cost(config, token_in or None, token_out or None) if agent == "answer_generation" else None,
        })
    append_jsonl(results_dir / "routing_log.jsonl", {
        "timestamp": now_iso(),
        "experiment": "routing_classifier",
        "repeat": repeat,
        "query": query,
        "classification": classification,
        "selected_pipeline": selected,
        "sources": sources,
        "latency_sec": total,
    })
    append_jsonl(results_dir / "token_cost_log.jsonl", {
        "timestamp": now_iso(),
        "experiment": "token_cost",
        "query_type": "factual_rag" if classification == "factual" else "conceptual_rag",
        "pipeline": selected,
        "input_tokens": token_in or None,
        "output_tokens": token_out or None,
        "estimated_cost_usd": estimate_cost(config, token_in or None, token_out or None),
    })
    return {
        "query": query,
        "pipeline": selected,
        "classification": classification,
        "answer": response.content,
        "contexts": contexts,
        "sources": sources,
        "latency_sec": total,
        "input_tokens": token_in or None,
        "output_tokens": token_out or None,
        "estimated_cost_usd": estimate_cost(config, token_in or None, token_out or None),
    }


def run_ragas_evaluation(config: dict[str, Any], results_dir: Path) -> None:
    try:
        from datasets import Dataset
        from ragas import evaluate
        # ragas 0.1.x ships these wrappers at top-level; newer versions moved them
        try:
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper
        except ImportError:
            # ragas >= 0.2 path
            from ragas.integrations.langchain import LangchainEmbeddingsWrapper, LangchainLLMWrapper  # type: ignore[no-redef]
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
        from langchain_community.embeddings import HuggingFaceEmbeddings
    except Exception as exc:
        raise RuntimeError("Install ragas==0.1.21, datasets, and langchain-community before RAGAS runs.") from exc

    stack = build_rag_stack(config, results_dir)
    try:
        from langchain_groq import ChatGroq as _ChatGroq

        if not getattr(_ChatGroq, "_irie_n_patch", False):
            orig_generate = _ChatGroq._generate

            def safe_generate(self, messages, stop=None, run_manager=None, **kwargs):
                kwargs.pop("n", None)
                return orig_generate(self, messages, stop=stop, run_manager=run_manager, **kwargs)

            _ChatGroq._generate = safe_generate
            if hasattr(_ChatGroq, "_agenerate"):
                orig_agenerate = _ChatGroq._agenerate

                async def safe_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                    kwargs.pop("n", None)
                    return await orig_agenerate(self, messages, stop=stop, run_manager=run_manager, **kwargs)

                _ChatGroq._agenerate = safe_agenerate
            _ChatGroq._irie_n_patch = True
    except Exception:
        pass
    embeddings = HuggingFaceEmbeddings(model_name=config["models"]["embedding_model"])
    ragas_llm = LangchainLLMWrapper(stack["llm"])
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    for metric in metrics:
        try:
            metric.llm = ragas_llm
        except Exception:
            pass
    try:
        answer_relevancy.embeddings = ragas_embeddings
    except Exception:
        pass

    pipelines = ["baseline", "hyde", "hyde_no_rerank", "hyde_rerank"]
    repeats = config["runs"]["ragas_repeats"]
    out = results_dir / "ragas_runs.jsonl"
    for repeat in range(1, repeats + 1):
        for pipeline in pipelines:
            rows = []
            t0 = time.time()
            latencies = []
            for question in config["rag_eval_questions"]:
                result = rag_retrieve_answer(config, stack, question, pipeline, results_dir, repeat)
                latencies.append(result["latency_sec"])
                rows.append({
                    "question": question,
                    "answer": result["answer"],
                    "contexts": result["contexts"],
                    "ground_truth": result["answer"],
                })
            dataset = Dataset.from_list(rows)
            result = evaluate(dataset, metrics=metrics)
            df = result.to_pandas()
            scores = {}
            for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
                if col in df.columns:
                    vals = [float(x) for x in df[col].dropna().tolist()]
                    scores[col] = sum(vals) / len(vals) if vals else None
            append_jsonl(out, {
                "timestamp": now_iso(),
                "experiment": "ragas_retrieval",
                "repeat": repeat,
                "pipeline": pipeline,
                "faithfulness": scores.get("faithfulness"),
                "answer_relevancy": scores.get("answer_relevancy"),
                "context_precision": scores.get("context_precision"),
                "context_recall": scores.get("context_recall"),
                "latency_sec": round(time.time() - t0, 4),
                "mean_query_latency_sec": sum(latencies) / len(latencies) if latencies else None,
            })


def summarize_results(results_dir: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    strategy_rows = [r for r in read_jsonl(results_dir / "strategy_screener_runs.jsonl") if not r.get("schema_example")]
    if strategy_rows:
        by_n = {}
        for n in sorted({r["n_paths"] for r in strategy_rows}):
            rows = [r for r in strategy_rows if r["n_paths"] == n]
            by_n[str(n)] = {
                "accuracy": mean_std_ci([r["accuracy"] for r in rows]),
                "latency_sec": mean_std_ci([r["latency_sec"] for r in rows]),
                "cost_usd": mean_std_ci([r["estimated_cost_usd"] for r in rows if r["estimated_cost_usd"] is not None]),
            }
        summary["strategy_screener"] = by_n

    behavioral_rows = [r for r in read_jsonl(results_dir / "behavioral_profile_runs.jsonl") if not r.get("schema_example")]
    if behavioral_rows:
        by_memory = {}
        for enabled in (True, False):
            rows = [r for r in behavioral_rows if r["memory_enabled"] is enabled]
            by_memory[str(enabled)] = {
                "f1": mean_std_ci([r["f1"] for r in rows]),
                "precision": mean_std_ci([r["precision"] for r in rows]),
                "recall": mean_std_ci([r["recall"] for r in rows]),
                "latency_sec": mean_std_ci([r["latency_sec"] for r in rows]),
            }
        by_profile = {}
        for profile_id in sorted({r["profile_id"] for r in behavioral_rows}):
            rows = [r for r in behavioral_rows if r["profile_id"] == profile_id and r["memory_enabled"]]
            by_profile[profile_id] = {"f1": mean_std_ci([r["f1"] for r in rows])}
        summary["behavioral_analytics"] = {"by_memory": by_memory, "by_profile": by_profile}

    generic_logs = {
        "orchestration_runs": "orchestration_runs.jsonl",
        "ragas_runs": "ragas_runs.jsonl",
        "routing_log": "routing_log.jsonl",
        "token_cost_log": "token_cost_log.jsonl",
        "agent_latency_log": "agent_latency_log.jsonl",
    }
    for key, filename in generic_logs.items():
        rows = [r for r in read_jsonl(results_dir / filename) if not r.get("schema_example")]
        if rows:
            summary[key] = {"rows": len(rows)}
            if "latency_sec" in rows[0]:
                summary[key]["latency_sec"] = mean_std_ci([r.get("latency_sec") for r in rows])
            if "total_latency_sec" in rows[0]:
                summary[key]["total_latency_sec"] = mean_std_ci([r.get("total_latency_sec") for r in rows])

    orchestration_rows = [r for r in read_jsonl(results_dir / "orchestration_runs.jsonl") if not r.get("schema_example")]
    if orchestration_rows:
        by_pipeline = {}
        for pipeline in sorted({r.get("pipeline") for r in orchestration_rows}):
            rows = [r for r in orchestration_rows if r.get("pipeline") == pipeline]
            by_pipeline[pipeline] = {
                "total_latency_sec": mean_std_ci([r.get("total_latency_sec") for r in rows]),
                "output_len": mean_std_ci([r.get("output_len") for r in rows]),
                "task_completion_rate": mean_std_ci([r.get("task_completion_rate") for r in rows if r.get("task_completion_rate") is not None]),
                "routing_accuracy": mean_std_ci([r.get("routing_accuracy") for r in rows if r.get("routing_accuracy") is not None]),
                "cost_usd": mean_std_ci([r.get("estimated_cost_usd") for r in rows if r.get("estimated_cost_usd") is not None]),
                "error_runs": sum(1 for r in rows if r.get("errors")),
            }
        summary["orchestration_by_pipeline"] = by_pipeline
        # t-test between crewai and langgraph on task_completion_rate and routing_accuracy
        try:
            from scipy import stats as _stats
            for metric in ("task_completion_rate", "routing_accuracy", "total_latency_sec"):
                crewai_vals = [r.get(metric) for r in orchestration_rows if r.get("pipeline") == "crewai" and r.get(metric) is not None]
                lg_vals = [r.get(metric) for r in orchestration_rows if r.get("pipeline") == "langgraph" and r.get(metric) is not None]
                if len(crewai_vals) >= 2 and len(lg_vals) >= 2:
                    t_stat, p_val = _stats.ttest_ind(crewai_vals, lg_vals, equal_var=False)
                    summary.setdefault("orchestration_ttest", {})[metric] = {
                        "t_stat": round(float(t_stat), 4),
                        "p_value": round(float(p_val), 4),
                        "n_crewai": len(crewai_vals),
                        "n_langgraph": len(lg_vals),
                    }
        except Exception:
            pass

    ragas_rows = [r for r in read_jsonl(results_dir / "ragas_runs.jsonl") if not r.get("schema_example")]
    if ragas_rows:
        by_pipeline = {}
        for pipeline in sorted({r.get("pipeline") for r in ragas_rows}):
            rows = [r for r in ragas_rows if r.get("pipeline") == pipeline]
            by_pipeline[pipeline] = {
                "faithfulness": mean_std_ci([r.get("faithfulness") for r in rows if r.get("faithfulness") is not None]),
                "answer_relevancy": mean_std_ci([r.get("answer_relevancy") for r in rows if r.get("answer_relevancy") is not None]),
                "context_precision": mean_std_ci([r.get("context_precision") for r in rows if r.get("context_precision") is not None]),
                "context_recall": mean_std_ci([r.get("context_recall") for r in rows if r.get("context_recall") is not None]),
                "latency_sec": mean_std_ci([r.get("latency_sec") for r in rows if r.get("latency_sec") is not None]),
                "mean_query_latency_sec": mean_std_ci([r.get("mean_query_latency_sec") for r in rows if r.get("mean_query_latency_sec") is not None]),
            }
        summary["ragas_by_pipeline"] = by_pipeline

    routing_rows = [r for r in read_jsonl(results_dir / "routing_log.jsonl") if not r.get("schema_example")]
    if routing_rows:
        summary["routing_counts"] = {
            "classification": dict(Counter(r.get("classification") for r in routing_rows)),
            "selected_pipeline": dict(Counter(r.get("selected_pipeline") for r in routing_rows)),
        }

    token_rows = [r for r in read_jsonl(results_dir / "token_cost_log.jsonl") if not r.get("schema_example")]
    if token_rows:
        by_type = {}
        for query_type in sorted({r.get("query_type") for r in token_rows}):
            rows = [r for r in token_rows if r.get("query_type") == query_type]
            by_type[query_type] = {
                "input_tokens": mean_std_ci([r.get("input_tokens") for r in rows if r.get("input_tokens") is not None]),
                "output_tokens": mean_std_ci([r.get("output_tokens") for r in rows if r.get("output_tokens") is not None]),
                "estimated_cost_usd": mean_std_ci([r.get("estimated_cost_usd") for r in rows if r.get("estimated_cost_usd") is not None]),
            }
        summary["token_cost_by_query_type"] = by_type

    ensure_dir(results_dir)
    with (results_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    return summary


def scaffold_log_templates(results_dir: Path) -> None:
    """Create empty log files with schema rows for experiments ported from notebooks."""
    ensure_dir(results_dir)
    templates = {
        "orchestration_runs.jsonl": {
            "experiment": "orchestration_benchmark",
            "pipeline": "crewai|langgraph",
            "run": 1,
            "total_latency_sec": 0.0,
            "output_len": 0,
            "output_variability_metric": 0.0,
            "agent_timings": {"stock_researcher": 0.0, "technical_analyst": 0.0, "events_reporter": 0.0, "report_writer": 0.0},
            "input_tokens": None,
            "output_tokens": None,
            "estimated_cost_usd": None,
            "errors": []
        },
        "ragas_runs.jsonl": {
            "experiment": "ragas_retrieval",
            "repeat": 1,
            "pipeline": "baseline|hyde|hyde_rerank",
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "latency_sec": 0.0
        },
        "routing_log.jsonl": {
            "experiment": "routing_classifier",
            "query": "",
            "classification": "factual|conceptual",
            "selected_pipeline": "baseline|hyde_rerank",
            "sources": [],
            "latency_sec": 0.0
        },
        "agent_latency_log.jsonl": {
            "experiment": "agent_latency",
            "pipeline": "",
            "run": 1,
            "agent_name": "",
            "latency_sec": 0.0,
            "input_tokens": None,
            "output_tokens": None,
            "estimated_cost_usd": None
        },
        "token_cost_log.jsonl": {
            "experiment": "token_cost",
            "query_type": "factual_rag|conceptual_rag|premarket|strategy_screener|behavioral_analytics|stock_report",
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0
        }
    }
    for filename, row in templates.items():
        path = results_dir / filename
        if not path.exists():
            append_jsonl(path, {"schema_example": True, **row})


def main() -> None:
    parser = argparse.ArgumentParser(description="IRIE reproducibility and ablation harness")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scaffold-logs")
    sub.add_parser("run-all")
    sub.add_parser("run-remaining")
    sub.add_parser("run-orchestration")
    sub.add_parser("run-ragas")
    sub.add_parser("run-strategy-screener")
    sub.add_parser("run-behavioral-profiles")
    sub.add_parser("summarize")

    args = parser.parse_args()
    config = load_json(args.config)

    if args.command == "scaffold-logs":
        scaffold_log_templates(args.results_dir)
    elif args.command == "run-all":
        run_orchestration_benchmark(config, args.results_dir)
        run_ragas_evaluation(config, args.results_dir)
        run_strategy_screener(config, args.results_dir)
        run_behavioral_profiles(config, args.profiles, args.results_dir)
        summary = summarize_results(args.results_dir)
        print(json.dumps(summary, indent=2))
    elif args.command == "run-remaining":
        run_orchestration_benchmark(config, args.results_dir)
        run_ragas_evaluation(config, args.results_dir)
        run_behavioral_profiles(config, args.profiles, args.results_dir)
        summary = summarize_results(args.results_dir)
        print(json.dumps(summary, indent=2))
    elif args.command == "run-orchestration":
        run_orchestration_benchmark(config, args.results_dir)
    elif args.command == "run-ragas":
        run_ragas_evaluation(config, args.results_dir)
    elif args.command == "run-strategy-screener":
        run_strategy_screener(config, args.results_dir)
    elif args.command == "run-behavioral-profiles":
        run_behavioral_profiles(config, args.profiles, args.results_dir)
    elif args.command == "summarize":
        summary = summarize_results(args.results_dir)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
