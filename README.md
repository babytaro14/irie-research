# Intelligent Retail Investor Educator (IRIE)

This repository contains the IRIE experiment harness, research notebooks, and saved results accompanying the manuscript supplied for review. Start with [the paper-to-code review](PAPER_ALIGNMENT.md) for the evidence behind each result in Section 4.

## Recalculate the saved results

Python 3.10 or later is sufficient to recalculate the main summaries. Install SciPy if you also want the harness to calculate the archived Welch tests. The commands below copy the logs into a fresh directory because the harness writes its summary beside the logs.

```sh
review_dir="$(mktemp -d)"
mkdir "$review_dir/june-04" "$review_dir/june-05-v2"
cp saved-results/june-04/*.jsonl "$review_dir/june-04/"
cp saved-results/june-05-v2/*.jsonl "$review_dir/june-05-v2/"
python3 run_experiments.py --results-dir "$review_dir/june-04" summarize
python3 run_experiments.py --results-dir "$review_dir/june-05-v2" summarize
```

The June 4 logs contain the 10-run stock-report comparison and the 600 strategy-screener observations. The June 5 v2 logs contain the updated orchestration, retrieval, behavioral and observability experiments. The prototype folder contains separate traces and outputs from the original notebooks. The archived summaries are preserved as supplied. The June 4 summary predates the orchestration rows, and the June 5 summary uses Python's `NaN` literal for an undefined test between constant groups.

## Run an experiment

The CLI requires a Groq credential, access to live data sources, and downloadable models for the retrieval experiment. The requirements file is the original Colab package list. Use a fresh environment and a fresh results directory per run because the CLI appends log rows and the live market data changes over time.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements_colab.txt
# Set GROQ_API_KEY in the running shell or notebook environment.
run_dir="$(mktemp -d)"
python3 run_experiments.py --results-dir "$run_dir" run-strategy-screener
python3 run_experiments.py --results-dir "$run_dir" summarize
```

The other commands are `run-behavioral-profiles`, `run-orchestration`, `run-ragas`, `run-remaining` and `run-all`. [The harness configuration](experiment_config.json) records the model, temperatures, retrieval settings, repeat counts and pricing assumptions. [The behavioral profiles](behavioral_profiles.json) contain the simulated inputs and labels.

## Review the original implementations

| Component | Entry point |
| --- | --- |
| CrewAI sequential report | [Colab notebook](notebooks/STOCK_WRAP_UP_COLAB.ipynb) and [Python prototype](prototype/stock_wrap_up.py) |
| LangGraph stock reports | [LangGraph notebook](notebooks/langgraph_stock_wrap_up.ipynb) |
| Baseline retrieval, HyDE, reranking and routing | [Portfolio RAG notebook](notebooks/portfolio_rag.ipynb) |
| Strategy extraction | [Self-consistency notebook](notebooks/self_consistency_eval.ipynb) |
| ReAct-style pre-market tool use | [Pre-market notebook](notebooks/premarket_agent.ipynb) |
| Chroma-backed behavioral memory | [Behavioral notebook](notebooks/behavioral_rag.ipynb) |
| Original LLMOps aggregation | [LLMOps notebook](notebooks/llmops_summary.ipynb) |

For Colab, configure the secrets referenced by each notebook. These include `groq_key` and, where applicable, `serper_api`, `tavily_key`, or `langsmith_key`. The original LLMOps notebook expects the six JSON filenames produced by its upstream notebooks in its working directory. Generate `crewai_baseline.json` from the CrewAI Colab notebook if rerunning that aggregation. Use the harness summary command to review the archived June results offline.
