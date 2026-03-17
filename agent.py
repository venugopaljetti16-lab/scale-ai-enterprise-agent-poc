"""
Enterprise AI Agent
LLM-powered agent with tool-calling, RAG retrieval, and multimodal document processing.
Simulates Scale AI's SGP-style agentic AI for enterprise use cases.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------

@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, str]   # param_name -> description
    callable: Callable


class ToolRegistry:
    """Manages available tools the agent can call."""

    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def describe(self) -> str:
        lines = []
        for tool in self._tools.values():
            params = ", ".join(f"{k}: {v}" for k, v in tool.parameters.items())
            lines.append(f"- {tool.name}({params}): {tool.description}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool Call Parsing
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    tool_name: str
    arguments: Dict[str, Any]
    raw: str


def parse_tool_call(text: str) -> Optional[ToolCall]:
    """
    Parse a tool call from LLM output.
    Expected format: TOOL_CALL: {"tool": "name", "args": {...}}
    """
    match = re.search(r'TOOL_CALL:\s*(\{.*\})', text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
        return ToolCall(
            tool_name=data.get("tool", ""),
            arguments=data.get("args", {}),
            raw=match.group(0),
        )
    except (json.JSONDecodeError, KeyError):
        return None


# ---------------------------------------------------------------------------
# Agent Memory & Message History
# ---------------------------------------------------------------------------

@dataclass
class Message:
    role: str   # "user", "assistant", "tool"
    content: str
    tool_name: Optional[str] = None


@dataclass
class AgentMemory:
    messages: List[Message] = field(default_factory=list)
    max_history: int = 20

    def add(self, message: Message) -> None:
        self.messages.append(message)
        if len(self.messages) > self.max_history:
            # Keep system context, trim oldest conversation turns
            self.messages = self.messages[-self.max_history:]

    def get_context(self) -> str:
        return "\n".join(
            f"[{m.role.upper()}] {m.content}" for m in self.messages[-10:]
        )


# ---------------------------------------------------------------------------
# LLM Simulator (deterministic for testing — no API required)
# ---------------------------------------------------------------------------

class SimulatedLLM:
    """
    Deterministic LLM simulator for testing without API keys.
    Maps query patterns to structured responses including tool calls.
    """

    PATTERNS = [
        (r'analyze.*?document|extract.*?content', 'TOOL_CALL: {"tool": "document_analyze", "args": {"content": "sample document content", "task": "extract_key_points"}}'),
        (r'search.*?(document|knowledge|rag)', 'TOOL_CALL: {"tool": "rag_search", "args": {"query": "enterprise AI overview", "top_k": 3}}'),
        (r'evaluat|quality|accura', 'TOOL_CALL: {"tool": "evaluate_response", "args": {"response": "sample response", "reference": "expected output"}}'),
        (r'summarize|summary', 'Based on the retrieved context, here is a summary: The enterprise AI system provides multimodal processing, tool-calling, and RAG-based knowledge retrieval. Key capabilities include document analysis, response evaluation, and cloud deployment.'),
        (r'hello|hi |help', 'Hello! I am an enterprise AI agent powered by the Scale AI SGP platform. I can help you with document analysis, knowledge retrieval, response evaluation, and more. What would you like to accomplish today?'),
    ]

    def generate(self, prompt: str, context: str = "") -> str:
        # Match against the user query only to avoid false matches on tool descriptions
        query_match = re.search(r'User query: (.+)', prompt)
        combined = (query_match.group(1) if query_match else prompt).lower()
        for pattern, response in self.PATTERNS:
            if re.search(pattern, combined):
                return response
        return f"I have processed your request: '{prompt[:80]}'. Based on the available context, I can proceed with the analysis. Would you like me to use any specific tools to help with this task?"


# ---------------------------------------------------------------------------
# Enterprise AI Agent
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    max_tool_calls: int = 5
    max_iterations: int = 10
    verbose: bool = True


@dataclass
class AgentResult:
    query: str
    final_response: str
    tool_calls_made: List[Tuple[str, Dict]] = field(default_factory=list)
    iterations: int = 0
    success: bool = True
    error: Optional[str] = None


class EnterpriseAgent:
    """
    LLM-powered agent with tool-calling, RAG retrieval, and multimodal capabilities.
    Demonstrates Scale AI SGP-style agentic AI patterns.
    """

    def __init__(
        self,
        llm: SimulatedLLM,
        tool_registry: ToolRegistry,
        rag_store: "RAGStore",
        config: Optional[AgentConfig] = None,
    ):
        self.llm = llm
        self.tools = tool_registry
        self.rag = rag_store
        self.config = config or AgentConfig()
        self.memory = AgentMemory()

    def run(self, query: str) -> AgentResult:
        """Execute a query through the agentic loop."""
        self.memory.add(Message("user", query))
        tool_calls_made = []
        iteration = 0

        while iteration < self.config.max_iterations:
            iteration += 1
            context = self.memory.get_context()
            tools_desc = self.tools.describe()
            prompt = (
                f"Available tools:\n{tools_desc}\n\n"
                f"To call a tool, respond with: TOOL_CALL: {{\"tool\": \"name\", \"args\": {{...}}}}\n\n"
                f"User query: {query}\n\nContext:\n{context}"
            )

            response = self.llm.generate(prompt, context=context)
            self.memory.add(Message("assistant", response))

            tool_call = parse_tool_call(response)
            if tool_call and len(tool_calls_made) < self.config.max_tool_calls:
                tool = self.tools.get(tool_call.tool_name)
                if tool:
                    try:
                        result = tool.callable(**tool_call.arguments)
                        tool_calls_made.append((tool_call.tool_name, tool_call.arguments))
                        tool_result_str = json.dumps(result) if isinstance(result, dict) else str(result)
                        self.memory.add(Message("tool", tool_result_str, tool_name=tool_call.tool_name))
                        if self.config.verbose:
                            print(f"  [TOOL] {tool_call.tool_name}({tool_call.arguments}) -> {tool_result_str[:100]}")
                    except Exception as exc:
                        self.memory.add(Message("tool", f"ERROR: {exc}", tool_name=tool_call.tool_name))
                else:
                    # Unknown tool — generate final response
                    break
            else:
                # No tool call in response — agent is done
                break

        final_response = response if not parse_tool_call(response) else "Task completed using the requested tools."
        return AgentResult(
            query=query,
            final_response=final_response,
            tool_calls_made=tool_calls_made,
            iterations=iteration,
            success=True,
        )
