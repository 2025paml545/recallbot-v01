# RecallBot – PCA MZG517 Mini Project 1, Variant V01

**Domain:** clinic appointment desk (fictional *Lotus Health Clinic*) · **Twist:** A. Multi-user isolation ·
**Window k:** 3 turns · **Context window:** 8,192 tokens · **Scale:** 5,000 daily users

Chat LLM: Google Gemini `gemini-3.5-flash-lite` (free API, same model for every configuration) ·
Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384-d, mean pooling, L2-normalised) ·
Index: flat NumPy (KB and memory), FAISS only for the Task 5(b) benchmark · Database: SQLite ·
Tokenizer for chunking/budgets: tiktoken `cl100k_base` (logged token counts come from the API usage field).

## Setup (fresh environment, Python 3.10+; developed on Google Colab CPU, Python 3.13)
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...            # free key from https://aistudio.google.com/apikey
python -m pytest tests/ -v           # BM25 and RRF reproduce the CS4 worked examples
```

## Reproduce every run (in this order; RUN_ID is written into every log line)
| run_id | command | used for |
|---|---|---|
| r00 | smoke tests in the notebook | setup checks only |
| r01 | `RUN_ID=r01 python src/retriever.py && RUN_ID=r01 python src/eval_retrieval.py` | 3(a), 3(b) |
| r02 | `RUN_ID=r02 python src/eval_nlu.py` | 2(a) NLU accuracy (before NLU fix) |
| r03 | `RUN_ID=r03 python src/run_session.py --config trim --session A --reset` | pilot only (not used) |
| r04 | `RUN_ID=r04 python src/run_session.py --config full --session A --reset` | 2(b), 2(c) |
| r05 | `RUN_ID=r05 python src/run_session.py --config trim --session A --reset` | 2(b), 2(c), 5(a) |
| r06 | summary run without saved summaries | not used |
| r07 | `RUN_ID=r07 python src/run_session.py --config summary --session A --reset` then `RUN_ID=r07 python src/judge.py r04 r05 r07` | 2(b), 2(c) |
| r08 | `RUN_ID=r08 python src/run_session.py --config hybrid_mem --session A --reset` then `... --session B` (new process) | 4(a), 3(c), 3(d) |
| r09 | same with `--config hybrid_sem` | 4(a) |
| r10 | same with `--config hybrid` | 4(a) |
| r11 | same with `--config no_rag` | 4(a) |
| j02 | `RUN_ID=j02 python src/judge.py r08 r09 r10 r11 && python src/finalize_probes.py && python src/analyze_task4.py` | 4(a) |
| j03, j04 | `RUN_ID=j03 python src/rubric.py` (judge v1), `RUN_ID=j04 python src/rubric.py` (judge v2) | 4(a) rubric |
| a01 | `RUN_ID=a01 python src/episodic_weights.py` | 3(d) weightings |
| r12 | `RUN_ID=r12 python src/run_surprise.py --part 1` then `--part 2` (restart) | 4(c) before |
| a02 | `RUN_ID=a02 python src/eval_nlu.py` | NLU after fix |
| r13 | hybrid_mem Sessions A + B with all fixes (same commands as r08) | 4(b), 4(c), 3(c), 3(e), 5 |
| j05 | `RUN_ID=j05 python src/judge.py r13 && python src/finalize_probes.py` | 4(b) after |
| r14 | `RUN_ID=r14 python src/run_surprise.py --part 1` then `--part 2` | 4(c) after |
| a03, a05 | `RUN_ID=a05 python src/index_bench.py` (a03 had a mis-scaled noise term; a05 is used) | 5(b) |
| a04 | `RUN_ID=a04 python src/cost_estimate.py && python src/index_sizing.py` | 5(a), 5(b) |
| – | `python src/analyze_task2.py`, `python src/eval_extraction.py old_extractor=hybrid_sem fixed_extractor=hybrid_mem`, `python src/check_forget.py`, `python src/context_table.py`, `python src/make_plots.py` | analysis (no LLM calls) |

**Code versions.** `src/` holds the final code (r13/r14). Runs r04–r12 used system prompt v1.1 and the code before the
four fixes of Step 18 (NLU booking rule, extractor sees the previous assistant message, raw-recency episodic score,
prompt v1.2). The fixes are listed in the report, 4(b)/4(c); prompt versions are kept in `skills/` with `manifest.json`.
Judge calls for Task 2 were logged under run_id r07 with `call_type = judge`; all analyses exclude judge calls.

## Layout
`src/` code · `skills/` procedural memory (system prompt v1.0/v1.1/v1.2, booking step list, manifest) ·
`tests/` BM25 + RRF tests · `data/` KB (20 docs), test conversation, kb_questions, probes, surprise probes, NLU held-out set ·
`db/` SQLite after Session B of hybrid_mem (r13) · `index/` KB vectors + metadata (128 and 256 tokens) ·
`memory/` semantic records, episodic stream, reflections and their vector indexes after Session B of hybrid_mem (r13) ·
`logs/calls.jsonl` every LLM, embedding and tool call (untouched) · `results/` probe_results.csv, hit_rate.csv, tables, plots ·
`runs/<config>/` per-configuration working files (transcripts, extractions, context reports).

## Main scripts
`run_session.py` (one session of one configuration, separate process) · `dialogue_manager.py` (NLU → state → memory →
policy → NLG) · `nlu.py` · `state.py` · `memory.py` (semantic + episodic, forget, reflection) · `context.py` (full/trim/summary,
budgeted context assembly) · `retriever.py`, `bm25.py`, `rrf.py`, `chunker.py` · `tools.py`, `db.py` · `judge.py`, `rubric.py`.
