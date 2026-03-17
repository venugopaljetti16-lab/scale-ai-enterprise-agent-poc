"""
Tests for the Scale AI Enterprise AI Agent POC.
Covers agent tool-calling, RAG retrieval, model evaluation, and pipeline integration.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from agent import (
    EnterpriseAgent, AgentConfig, SimulatedLLM, ToolRegistry, Tool,
    parse_tool_call, ToolCall, AgentMemory, Message
)
from rag import RAGStore, Document, build_sample_rag_store
from evaluation import (
    ModelEvaluator, EvaluationCase, EvaluationThresholds,
    token_overlap, faithfulness_score, task_completion_score
)
from pipeline import build_pipeline, EVAL_CASES


# ---------------------------------------------------------------------------
# Tool Registry Tests
# ---------------------------------------------------------------------------

class TestToolRegistry:
    def test_register_and_get(self):
        reg = ToolRegistry()
        tool = Tool("test_tool", "A test tool", {}, lambda: {})
        reg.register(tool)
        assert reg.get("test_tool") is not None

    def test_unknown_tool_returns_none(self):
        reg = ToolRegistry()
        assert reg.get("nonexistent") is None

    def test_list_tools(self):
        reg = ToolRegistry()
        reg.register(Tool("a", "", {}, lambda: {}))
        reg.register(Tool("b", "", {}, lambda: {}))
        assert set(reg.list_tools()) == {"a", "b"}

    def test_describe_includes_tool_names(self):
        reg = ToolRegistry()
        reg.register(Tool("search_db", "Search database", {"query": "search string"}, lambda: {}))
        desc = reg.describe()
        assert "search_db" in desc
        assert "query" in desc


# ---------------------------------------------------------------------------
# Tool Call Parsing Tests
# ---------------------------------------------------------------------------

class TestToolCallParsing:
    def test_valid_tool_call_parsed(self):
        text = 'TOOL_CALL: {"tool": "rag_search", "args": {"query": "AI agents", "top_k": 3}}'
        result = parse_tool_call(text)
        assert result is not None
        assert result.tool_name == "rag_search"
        assert result.arguments["query"] == "AI agents"
        assert result.arguments["top_k"] == 3

    def test_no_tool_call_returns_none(self):
        result = parse_tool_call("This is a regular response with no tool call.")
        assert result is None

    def test_malformed_json_returns_none(self):
        result = parse_tool_call('TOOL_CALL: {invalid json}')
        assert result is None

    def test_tool_call_in_longer_text(self):
        text = "Based on the context, I will search. TOOL_CALL: {\"tool\": \"rag_search\", \"args\": {\"query\": \"test\"}}"
        result = parse_tool_call(text)
        assert result is not None
        assert result.tool_name == "rag_search"


# ---------------------------------------------------------------------------
# Agent Memory Tests
# ---------------------------------------------------------------------------

class TestAgentMemory:
    def test_add_and_retrieve(self):
        memory = AgentMemory()
        memory.add(Message("user", "Hello"))
        memory.add(Message("assistant", "Hi there"))
        assert len(memory.messages) == 2

    def test_context_contains_messages(self):
        memory = AgentMemory()
        memory.add(Message("user", "Search for AI"))
        context = memory.get_context()
        assert "Search for AI" in context

    def test_max_history_trimming(self):
        memory = AgentMemory(max_history=5)
        for i in range(10):
            memory.add(Message("user", f"message {i}"))
        assert len(memory.messages) <= 5


# ---------------------------------------------------------------------------
# RAG Store Tests
# ---------------------------------------------------------------------------

class TestRAGStore:
    def test_empty_store_returns_empty(self):
        store = RAGStore()
        results = store.search("query", top_k=3)
        assert results == []

    def test_add_and_search(self):
        store = RAGStore()
        store.add_document(Document("doc1", "machine learning models for enterprise AI"))
        results = store.search("machine learning", top_k=1)
        assert len(results) == 1
        assert results[0].doc_id == "doc1"

    def test_relevance_ranking(self):
        store = RAGStore()
        store.add_document(Document("irrelevant", "cooking recipes and food preparation"))
        store.add_document(Document("relevant", "LLM agents use tool-calling for enterprise AI tasks"))
        results = store.search("LLM agents tool-calling", top_k=2)
        assert results[0].doc_id == "relevant"

    def test_top_k_limit(self):
        store = RAGStore()
        for i in range(5):
            store.add_document(Document(f"doc{i}", f"document {i} about AI machine learning"))
        results = store.search("AI machine learning", top_k=3)
        assert len(results) <= 3

    def test_scores_in_0_1_range(self):
        store = build_sample_rag_store()
        results = store.search("enterprise AI agents", top_k=4)
        for r in results:
            assert 0.0 <= r.score <= 1.0

    def test_sample_store_has_documents(self):
        store = build_sample_rag_store()
        assert store.document_count == 4

    def test_format_context_output(self):
        store = build_sample_rag_store()
        chunks = store.search("enterprise AI", top_k=2)
        context = store.format_context(chunks)
        assert "Source" in context
        assert len(context) > 10

    def test_format_empty_context(self):
        store = RAGStore()
        chunks = []
        context = store.format_context(chunks)
        assert "No relevant" in context


# ---------------------------------------------------------------------------
# Evaluation Metrics Tests
# ---------------------------------------------------------------------------

class TestEvaluationMetrics:
    def test_perfect_overlap(self):
        text = "the quick brown fox"
        assert token_overlap(text, text) == pytest.approx(1.0)

    def test_zero_overlap(self):
        score = token_overlap("hello world", "completely different content here")
        assert score == pytest.approx(0.0)

    def test_partial_overlap(self):
        score = token_overlap("the quick brown fox", "the slow brown dog")
        assert 0.0 < score < 1.0

    def test_faithfulness_grounded(self):
        context = "enterprise AI agents use tool-calling and RAG retrieval"
        response = "AI agents use tool-calling and retrieval"
        score = faithfulness_score(response, context)
        assert score > 0.3

    def test_faithfulness_hallucinated(self):
        context = "AI agents use tool-calling"
        response = "quantum computing blockchain cryptocurrency neural network transformer"
        score = faithfulness_score(response, context)
        assert score < 0.5

    def test_task_completion_all_present(self):
        response = "I will search the database and analyze the document"
        score = task_completion_score(response, ["search", "analyze", "database"])
        assert score == pytest.approx(1.0)

    def test_task_completion_none_present(self):
        response = "I cannot help with that"
        score = task_completion_score(response, ["tool-calling", "RAG", "multimodal"])
        assert score == pytest.approx(0.0)

    def test_task_completion_empty_requirements(self):
        score = task_completion_score("any response", [])
        assert score == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Model Evaluator Tests
# ---------------------------------------------------------------------------

class TestModelEvaluator:
    def _make_evaluator(self, response: str = "test response") -> ModelEvaluator:
        return ModelEvaluator(
            model_fn=lambda q: response,
            thresholds=EvaluationThresholds(
                min_rouge1=0.0,
                min_faithfulness=0.0,
                min_task_completion=0.0,
                max_latency_ms=10000.0,
            ),
        )

    def test_evaluate_returns_result(self):
        evaluator = self._make_evaluator("enterprise AI agents use tools")
        case = EvaluationCase("c1", "What are AI agents?", "AI agents use tools", required_elements=["agent"])
        result = evaluator.evaluate(case)
        assert result.case_id == "c1"
        assert result.latency_ms >= 0

    def test_passed_with_loose_thresholds(self):
        evaluator = self._make_evaluator("tool-calling agent response")
        case = EvaluationCase("c2", "Tell me about tools", "tools are used by agents", required_elements=["tool"])
        result = evaluator.evaluate(case)
        assert result.passed

    def test_failed_with_strict_thresholds(self):
        evaluator = ModelEvaluator(
            model_fn=lambda q: "unrelated answer",
            thresholds=EvaluationThresholds(min_rouge1=0.9, min_faithfulness=0.9, min_task_completion=0.9),
        )
        case = EvaluationCase("c3", "What is AI?", "artificial intelligence machine learning models neural networks")
        result = evaluator.evaluate(case)
        assert not result.passed

    def test_suite_runs_all_cases(self):
        evaluator = self._make_evaluator("response about AI")
        cases = [
            EvaluationCase(f"c{i}", f"query {i}", "reference")
            for i in range(3)
        ]
        results = evaluator.run_suite(cases)
        assert len(results) == 3

    def test_summary_metrics(self):
        evaluator = self._make_evaluator("AI enterprise tool agent retrieval")
        cases = [EvaluationCase(f"c{i}", f"q{i}", "AI tool agent") for i in range(4)]
        results = evaluator.run_suite(cases)
        summary = evaluator.summary(results)
        assert "total" in summary
        assert summary["total"] == 4

    def test_regression_detection(self):
        from evaluation import EvaluationResult
        evaluator = self._make_evaluator()
        baseline = [
            EvaluationResult("c1", "q1", "resp", 0.8, 0.8, 0.8, 10.0, True),
        ]
        evaluator.set_baseline(baseline)
        current = [
            EvaluationResult("c1", "q1", "resp", 0.1, 0.1, 0.1, 10.0, False),
        ]
        regressions = evaluator.detect_regression(current, threshold=0.05)
        assert "c1" in regressions

    def test_no_regression_when_scores_stable(self):
        from evaluation import EvaluationResult
        evaluator = self._make_evaluator()
        baseline = [EvaluationResult("c1", "q1", "resp", 0.7, 0.7, 0.7, 10.0, True)]
        evaluator.set_baseline(baseline)
        current = [EvaluationResult("c1", "q1", "resp", 0.72, 0.68, 0.71, 10.0, True)]
        regressions = evaluator.detect_regression(current, threshold=0.05)
        assert "c1" not in regressions


# ---------------------------------------------------------------------------
# Full Pipeline Integration Tests
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_pipeline_builds_successfully(self):
        agent, evaluator = build_pipeline()
        assert agent is not None
        assert evaluator is not None

    def test_agent_responds_to_queries(self):
        agent, _ = build_pipeline()
        result = agent.run("Hello, what can you help me with?")
        assert result.final_response
        assert result.success

    def test_agent_uses_rag_tool_for_search(self):
        agent, _ = build_pipeline()
        result = agent.run("Search for enterprise AI platform documentation")
        # Should have triggered rag_search tool call
        tool_names = [t[0] for t in result.tool_calls_made]
        assert "rag_search" in tool_names

    def test_agent_uses_document_analyze_tool(self):
        agent, _ = build_pipeline()
        result = agent.run("Analyze this document: Scale AI builds enterprise AI agents")
        tool_names = [t[0] for t in result.tool_calls_made]
        assert "document_analyze" in tool_names

    def test_eval_suite_runs_all_cases(self):
        _, evaluator = build_pipeline()
        results = evaluator.run_suite(EVAL_CASES)
        assert len(results) == len(EVAL_CASES)

    def test_eval_results_have_scores(self):
        _, evaluator = build_pipeline()
        results = evaluator.run_suite(EVAL_CASES)
        for result in results:
            assert 0.0 <= result.rouge1_f1 <= 1.0
            assert 0.0 <= result.faithfulness <= 1.0
            assert 0.0 <= result.task_completion <= 1.0
            assert result.latency_ms >= 0
