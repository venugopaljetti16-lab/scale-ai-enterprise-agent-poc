"""
RAG (Retrieval-Augmented Generation) Store
Implements vector-based knowledge retrieval for enterprise document Q&A.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Document:
    doc_id: str
    content: str
    metadata: Dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    doc_id: str
    content: str
    score: float
    metadata: Dict = field(default_factory=dict)


def _tokenize(text: str) -> List[str]:
    return re.findall(r'\b\w+\b', text.lower())


def _tf_idf_vector(tokens: List[str], vocab: Dict[str, int], idf: Dict[str, float]) -> Dict[int, float]:
    """Compute a sparse TF-IDF vector."""
    tf: Dict[str, float] = {}
    for token in tokens:
        tf[token] = tf.get(token, 0) + 1
    total = len(tokens) or 1
    vec: Dict[int, float] = {}
    for token, count in tf.items():
        if token in vocab and token in idf:
            idx = vocab[token]
            vec[idx] = (count / total) * idf[token]
    return vec


def _cosine_similarity(a: Dict[int, float], b: Dict[int, float]) -> float:
    """Cosine similarity between two sparse vectors."""
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in set(a) | set(b))
    norm_a = math.sqrt(sum(v * v for v in a.values())) or 1e-10
    norm_b = math.sqrt(sum(v * v for v in b.values())) or 1e-10
    return dot / (norm_a * norm_b)


class RAGStore:
    """
    TF-IDF based retrieval store — no external dependencies.
    Demonstrates RAG-style knowledge retrieval for enterprise AI agents.
    """

    def __init__(self):
        self._documents: List[Document] = []
        self._vocab: Dict[str, int] = {}
        self._idf: Dict[str, float] = {}
        self._doc_vectors: List[Dict[int, float]] = []
        self._indexed = False

    def add_document(self, doc: Document) -> None:
        self._documents.append(doc)
        self._indexed = False

    def _build_index(self) -> None:
        all_token_lists = [_tokenize(doc.content) for doc in self._documents]
        # Build vocabulary
        all_tokens = {token for tokens in all_token_lists for token in tokens}
        self._vocab = {token: idx for idx, token in enumerate(sorted(all_tokens))}
        # Compute IDF
        n = len(self._documents)
        df: Dict[str, int] = {}
        for tokens in all_token_lists:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        self._idf = {
            token: math.log((n + 1) / (count + 1)) + 1.0
            for token, count in df.items()
        }
        # Build doc vectors
        self._doc_vectors = [
            _tf_idf_vector(tokens, self._vocab, self._idf)
            for tokens in all_token_lists
        ]
        self._indexed = True

    def search(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        """Retrieve top-k most relevant chunks for the query."""
        if not self._documents:
            return []
        if not self._indexed:
            self._build_index()

        query_tokens = _tokenize(query)
        query_vec = _tf_idf_vector(query_tokens, self._vocab, self._idf)

        scores: List[Tuple[float, int]] = []
        for idx, doc_vec in enumerate(self._doc_vectors):
            score = _cosine_similarity(query_vec, doc_vec)
            scores.append((score, idx))

        scores.sort(reverse=True)
        results = []
        for score, idx in scores[:top_k]:
            doc = self._documents[idx]
            results.append(RetrievedChunk(
                doc_id=doc.doc_id,
                content=doc.content,
                score=round(score, 4),
                metadata=doc.metadata,
            ))
        return results

    def format_context(self, chunks: List[RetrievedChunk]) -> str:
        if not chunks:
            return "No relevant documents found."
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(f"[Source {i} — {chunk.doc_id} (score: {chunk.score:.3f})]\n{chunk.content}")
        return "\n\n".join(parts)

    @property
    def document_count(self) -> int:
        return len(self._documents)


# ---------------------------------------------------------------------------
# Sample Knowledge Base (enterprise AI use case)
# ---------------------------------------------------------------------------

SAMPLE_DOCUMENTS = [
    Document(
        doc_id="sgp_overview",
        content=(
            "Scale Generative Platform (SGP) enables enterprises to build, deploy, and evaluate "
            "AI agents at scale. SGP provides multimodal capabilities including text, image, and "
            "document processing. Key features: tool-calling agent framework, RAG-based knowledge "
            "retrieval, model evaluation pipelines, and production deployment infrastructure. "
            "SGP integrates with major LLM providers and enterprise data systems."
        ),
        metadata={"source": "SGP Documentation", "category": "platform"},
    ),
    Document(
        doc_id="agent_patterns",
        content=(
            "Enterprise AI agents combine LLM reasoning with structured tool use. Core patterns: "
            "ReAct (Reason + Act) loops, chain-of-thought prompting, function calling, and RAG "
            "retrieval. Tool-calling agents can access databases, APIs, web search, and custom "
            "business logic. Multimodal agents process text, images, PDFs, and structured data. "
            "Production agents require latency monitoring, hallucination detection, and fallback logic."
        ),
        metadata={"source": "Agent Architecture Guide", "category": "architecture"},
    ),
    Document(
        doc_id="model_evaluation",
        content=(
            "Model evaluation for production AI: BLEU, ROUGE, and BERTScore for text quality. "
            "Custom metrics for task-specific accuracy. Hallucination detection via faithfulness "
            "scoring against source documents. Latency p50/p95/p99 benchmarking. A/B testing "
            "frameworks for model version comparison. Human preference evaluation (RLHF-style) "
            "for subjective quality assessment. Continuous evaluation in CI/CD pipelines."
        ),
        metadata={"source": "Evaluation Handbook", "category": "evaluation"},
    ),
    Document(
        doc_id="enterprise_deployment",
        content=(
            "Enterprise AI deployment on AWS and GCP: containerized model serving with Kubernetes, "
            "auto-scaling inference endpoints, blue-green deployment for zero-downtime updates. "
            "Data security: VPC isolation, encryption at rest and in transit, IAM role-based access. "
            "Observability: Prometheus metrics, Grafana dashboards, CloudWatch/Stackdriver logging. "
            "Cost optimization: model quantization, batching, caching for high-throughput workloads."
        ),
        metadata={"source": "Deployment Guide", "category": "infrastructure"},
    ),
]


def build_sample_rag_store() -> RAGStore:
    store = RAGStore()
    for doc in SAMPLE_DOCUMENTS:
        store.add_document(doc)
    return store
