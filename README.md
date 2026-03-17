# Scale AI Enterprise Agent POC

A production-grade enterprise AI agent system demonstrating Scale AI SGP-style agentic patterns:
**LLM tool-calling loop · RAG retrieval · model evaluation pipeline**

Built for the Applied AI Engineer role at Scale AI (London).

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   EnterpriseAgent                       │
│  ┌──────────────┐   ┌─────────────────────────────────┐ │
│  │ SimulatedLLM │──▶│     ReAct Loop (tool-calling)   │ │
│  │  (pattern-   │   │  query → LLM → TOOL_CALL parse  │ │
│  │   matching)  │   │  → execute → result → next iter │ │
│  └──────────────┘   └─────────────────────────────────┘ │
│                              │                          │
│         ┌────────────────────┼──────────────────┐       │
│         ▼                    ▼                  ▼       │
│   ┌───────────┐     ┌──────────────┐   ┌──────────────┐ │
│   │ rag_search│     │doc_analyze   │   │eval_response │ │
│   └───────────┘     └──────────────┘   └──────────────┘ │
│         │                                               │
│   ┌───────────┐                                         │
│   │  RAGStore │  TF-IDF cosine similarity retrieval     │
│   │ (4 docs)  │  (no external dependencies)             │
│   └───────────┘                                         │
└─────────────────────────────────────────────────────────┘
                              │
                    ┌─────────────────┐
                    │ ModelEvaluator  │
                    │ ROUGE-1 · Faith │
                    │ Completion · ms │
                    │ Regression det. │
                    └─────────────────┘
```

## Modules

| Module | What it demonstrates |
|---|---|
| `agent.py` | Tool-calling ReAct loop, ToolRegistry, AgentMemory, SimulatedLLM |
| `rag.py` | TF-IDF RAG store with cosine similarity — no external deps |
| `evaluation.py` | ROUGE-1 F1, faithfulness scoring, task completion, regression detection |
| `pipeline.py` | Wires agent + RAG + tools + evaluator end-to-end |

## Quick Start

```bash
# Run the full pipeline demo
python pipeline.py

# Run tests (40 tests, zero dependencies beyond pytest)
pip install pytest
pytest tests/ -v
```

## Test Coverage

```
40 passed in < 1s

TestToolRegistry        (4)  register, get, list, describe
TestToolCallParsing     (4)  valid JSON, no call, malformed, embedded
TestAgentMemory         (3)  add, context, max-history trimming
TestRAGStore            (8)  empty, search, ranking, top-k, scores, format
TestEvaluationMetrics   (8)  perfect/zero/partial overlap, faithfulness, completion
TestModelEvaluator      (7)  evaluate, pass/fail thresholds, suite, summary, regression
TestFullPipeline        (6)  build, query, rag tool, doc tool, eval suite, scores
```

## Key Design Decisions

- **No external dependencies** — TF-IDF retrieval and deterministic LLM simulator run offline; only `pytest` needed for tests
- **Production patterns** — ReAct tool loop mirrors real LLM agent frameworks (LangChain, LlamaIndex, SGP)
- **Evaluation-first** — every agent response measured for faithfulness (hallucination proxy) and task completion
- **Regression detection** — `ModelEvaluator.detect_regression()` flags score drops >5% vs baseline

## Evaluation Metrics

| Metric | Description |
|---|---|
| `rouge1_f1` | Token overlap F1 between generated and reference responses |
| `faithfulness` | Fraction of response tokens grounded in source context (hallucination proxy) |
| `task_completion` | Whether required elements appear in the response |
| `latency_ms` | End-to-end response time |
| `composite_score` | Average of the three quality metrics |
