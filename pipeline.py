"""
Enterprise AI Agent Pipeline
Wires together the agent, RAG store, tools, and evaluation framework.
"""
from __future__ import annotations

from typing import Dict, Tuple

from agent import (
    EnterpriseAgent, AgentConfig, SimulatedLLM, ToolRegistry, Tool, AgentResult
)
from rag import RAGStore, build_sample_rag_store
from evaluation import ModelEvaluator, EvaluationThresholds, EvaluationCase


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------

def _make_rag_search_tool(rag_store: RAGStore) -> Tool:
    def rag_search(query: str, top_k: int = 3) -> dict:
        chunks = rag_store.search(query, top_k=int(top_k))
        return {
            "results": [
                {"doc_id": c.doc_id, "content": c.content[:300], "score": c.score}
                for c in chunks
            ],
            "count": len(chunks),
        }

    return Tool(
        name="rag_search",
        description="Search the enterprise knowledge base for relevant documents",
        parameters={"query": "search query string", "top_k": "number of results to return"},
        callable=rag_search,
    )


def _make_document_analyze_tool() -> Tool:
    def document_analyze(content: str, task: str = "extract_key_points") -> dict:
        words = content.split()
        word_count = len(words)
        sentences = [s.strip() for s in content.split('.') if s.strip()]
        key_points = sentences[:3] if task == "extract_key_points" else sentences

        return {
            "task": task,
            "word_count": word_count,
            "key_points": key_points[:3],
            "summary": f"Document contains {word_count} words across {len(sentences)} sentences.",
        }

    return Tool(
        name="document_analyze",
        description="Analyze document content and extract key points or summary",
        parameters={"content": "document text to analyze", "task": "analysis task (extract_key_points, summarize)"},
        callable=document_analyze,
    )


def _make_evaluate_response_tool() -> Tool:
    from evaluation import token_overlap, faithfulness_score

    def evaluate_response(response: str, reference: str) -> dict:
        rouge = token_overlap(reference, response)
        faith = faithfulness_score(response, reference)
        return {
            "rouge1_f1": round(rouge, 4),
            "faithfulness": round(faith, 4),
            "composite_score": round((rouge + faith) / 2, 4),
            "quality": "HIGH" if (rouge + faith) / 2 > 0.5 else "MEDIUM" if (rouge + faith) / 2 > 0.25 else "LOW",
        }

    return Tool(
        name="evaluate_response",
        description="Evaluate AI response quality against a reference answer",
        parameters={"response": "generated response to evaluate", "reference": "reference/expected answer"},
        callable=evaluate_response,
    )


# ---------------------------------------------------------------------------
# Pipeline Factory
# ---------------------------------------------------------------------------

def build_pipeline() -> Tuple[EnterpriseAgent, ModelEvaluator]:
    """Build the full enterprise AI agent pipeline."""
    rag_store = build_sample_rag_store()
    llm = SimulatedLLM()

    registry = ToolRegistry()
    registry.register(_make_rag_search_tool(rag_store))
    registry.register(_make_document_analyze_tool())
    registry.register(_make_evaluate_response_tool())

    config = AgentConfig(max_tool_calls=3, max_iterations=5, verbose=True)
    agent = EnterpriseAgent(llm=llm, tool_registry=registry, rag_store=rag_store, config=config)

    def model_fn(query: str) -> str:
        result = agent.run(query)
        return result.final_response

    evaluator = ModelEvaluator(
        model_fn=model_fn,
        thresholds=EvaluationThresholds(
            min_rouge1=0.05,
            min_faithfulness=0.15,
            min_task_completion=0.40,
            max_latency_ms=10000.0,
        ),
    )

    return agent, evaluator


# Sample evaluation suite
EVAL_CASES = [
    EvaluationCase(
        case_id="ec_001",
        query="Search for information about AI agents",
        reference_response="AI agents use LLM reasoning with tool-calling for enterprise tasks.",
        source_context="Enterprise AI agents combine LLM reasoning with tool use.",
        required_elements=["tool"],
        tags=["rag", "agent"],
    ),
    EvaluationCase(
        case_id="ec_002",
        query="Analyze this document: Scale AI builds enterprise AI agents with multimodal capabilities.",
        reference_response="Document analysis completed with key points extracted.",
        source_context="Scale AI enterprise platform documentation.",
        required_elements=["document", "analyz"],
        tags=["document", "tool-calling"],
    ),
    EvaluationCase(
        case_id="ec_003",
        query="Hello, what can you help me with?",
        reference_response="I can help with document analysis, knowledge retrieval, and AI evaluation.",
        source_context="Enterprise AI agent capabilities overview.",
        required_elements=["help", "agent"],
        tags=["greeting"],
    ),
]


if __name__ == "__main__":
    print("Building enterprise AI agent pipeline...")
    agent, evaluator = build_pipeline()

    print("\n--- Agent Demo ---")
    for case in EVAL_CASES[:2]:
        print(f"\nQuery: {case.query}")
        result = agent.run(case.query)
        print(f"Response: {result.final_response[:200]}")
        print(f"Tool calls: {[t[0] for t in result.tool_calls_made]}")

    print("\n--- Evaluation Suite ---")
    results = evaluator.run_suite(EVAL_CASES)
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"[{status}] {r.case_id}: ROUGE={r.rouge1_f1:.3f} Faith={r.faithfulness:.3f} Completion={r.task_completion:.3f} {r.latency_ms:.0f}ms")

    summary = evaluator.summary()
    print(f"\nSummary: {summary['passed']}/{summary['total']} passed ({summary['pass_rate']:.0%})")
    print(f"Avg scores — ROUGE: {summary['avg_rouge1']:.3f} | Faithfulness: {summary['avg_faithfulness']:.3f} | Completion: {summary['avg_task_completion']:.3f}")
