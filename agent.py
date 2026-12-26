"""Local lab: LangGraph graph agent + MCP-style tool wrappers + golden-dataset eval.

Honest scope: synthetic/local lab. No production LLM call; the 'model' node is a
deterministic rule-based stub so the graph, tool-serving pattern and evaluation
harness can be tested offline and in CI. Retrieval uses TF-IDF embeddings over a
tiny in-repo corpus (vector-search pattern, not a hosted vector DB).
"""
from __future__ import annotations
import json, math, re
from collections import Counter
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

CORPUS = [
    {"id": "doc-rag", "text": "Retrieval augmented generation grounds answers in retrieved documents to reduce hallucination."},
    {"id": "doc-mcp", "text": "Model Context Protocol exposes tools with JSON schemas so agents can call them safely."},
    {"id": "doc-eval", "text": "Golden dataset evaluation compares agent output against expected answers in CI with pytest."},
    {"id": "doc-graph", "text": "LangGraph models an agent as nodes and edges with shared state and conditional routing."},
    {"id": "doc-ci", "text": "Continuous integration runs tests and evaluation suites on every push before merge."},
]

def _tokens(t): return re.findall(r"[a-z0-9]+", t.lower())

class TfidfIndex:
    """Minimal embedding index: TF-IDF vectors + cosine similarity."""
    def __init__(self, docs):
        self.docs = docs
        df = Counter()
        for d in docs: df.update(set(_tokens(d["text"])))
        n = len(docs)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
        self.vecs = [self._vec(d["text"]) for d in docs]
    def _vec(self, text):
        tf = Counter(_tokens(text))
        v = {w: c * self.idf.get(w, 1.0) for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}
    def search(self, query, k=2):
        q = self._vec(query)
        scored = sorted(((sum(q.get(w, 0) * v.get(w, 0) for w in q), d)
                         for v, d in zip(self.vecs, self.docs)), reverse=True, key=lambda x: x[0])
        return [{"id": d["id"], "score": round(s, 4), "text": d["text"]} for s, d in scored[:k] if s > 0]

INDEX = TfidfIndex(CORPUS)

# --- MCP-style tool serving: registry, JSON-schema-ish validation, JSON-RPC envelope ---
class ToolError(Exception): pass

class ToolServer:
    """MCP-pattern tool server: tools/list + tools/call with schema validation."""
    def __init__(self): self._tools = {}
    def register(self, name, description, schema, fn):
        self._tools[name] = {"name": name, "description": description,
                             "inputSchema": schema, "fn": fn}
    def list_tools(self):
        return [{k: v[k] for k in ("name", "description", "inputSchema")}
                for v in self._tools.values()]
    def call(self, name, arguments):
        if name not in self._tools: raise ToolError(f"unknown tool: {name}")
        schema = self._tools[name]["inputSchema"]
        for req in schema.get("required", []):
            if req not in arguments: raise ToolError(f"missing required argument: {req}")
        for key, spec in schema.get("properties", {}).items():
            if key in arguments and spec.get("type") == "string" and not isinstance(arguments[key], str):
                raise ToolError(f"argument {key} must be string")
        result = self._tools[name]["fn"](**arguments)
        return {"jsonrpc": "2.0", "result": {"content": result, "isError": False}}

def make_server():
    s = ToolServer()
    s.register("search_docs", "Search the local corpus by embedding similarity",
               {"type": "object", "properties": {"query": {"type": "string"}},
                "required": ["query"]},
               lambda query: INDEX.search(query))
    s.register("calculator", "Evaluate a simple arithmetic expression",
               {"type": "object", "properties": {"expression": {"type": "string"}},
                "required": ["expression"]},
               lambda expression: {"value": _safe_eval(expression)})
    return s

def _safe_eval(expr):
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expr): raise ToolError("unsafe expression")
    return eval(expr, {"__builtins__": {}}, {})  # lab only, charset-restricted above

SERVER = make_server()

# --- LangGraph agent ---
class State(TypedDict, total=False):
    question: str; route: str; tool: str; tool_result: object
    context: list; answer: str; trace: list

def classify(state: State) -> State:
    q = state["question"].lower()
    route = "calc" if re.search(r"\d\s*[-+*/]\s*\d", q) else "search"
    return {"route": route, "trace": state.get("trace", []) + [f"classify->{route}"]}

def call_tool(state: State) -> State:
    if state["route"] == "calc":
        expr = re.search(r"\d+(?:\s*[-+*/]\s*\d+)+", state["question"]).group().strip()
        out = SERVER.call("calculator", {"expression": expr})["result"]["content"]
        return {"tool": "calculator", "tool_result": out, "context": [],
                "trace": state["trace"] + ["tool:calculator"]}
    hits = SERVER.call("search_docs", {"query": state["question"]})["result"]["content"]
    return {"tool": "search_docs", "tool_result": hits, "context": hits,
            "trace": state["trace"] + ["tool:search_docs"]}

def compose(state: State) -> State:
    """Deterministic stub standing in for the LLM node (no live model call)."""
    if state["tool"] == "calculator":
        ans = f"The result is {state['tool_result']['value']}."
    elif state["context"]:
        ans = state["context"][0]["text"]
    else:
        ans = "I don't have enough information in the local corpus to answer that."
    return {"answer": ans, "trace": state["trace"] + ["compose"]}

def build_graph():
    g = StateGraph(State)
    g.add_node("classify", classify); g.add_node("call_tool", call_tool); g.add_node("compose", compose)
    g.add_edge(START, "classify"); g.add_edge("classify", "call_tool"); g.add_edge("call_tool", "compose")
    g.add_edge("compose", END)
    return g.compile()

GRAPH = build_graph()

def run_agent(question: str) -> dict:
    return GRAPH.invoke({"question": question, "trace": []})

# --- Golden-dataset evaluation ---
def evaluate(golden_path="golden.jsonl") -> dict:
    rows = [json.loads(l) for l in open(golden_path) if l.strip()]
    results = []
    for r in rows:
        out = run_agent(r["question"])
        tool_ok = out["tool"] == r["expected_tool"]
        contains_ok = all(s.lower() in out["answer"].lower() for s in r["expected_contains"])
        results.append({"id": r["id"], "tool_ok": tool_ok, "contains_ok": contains_ok,
                        "passed": tool_ok and contains_ok, "answer": out["answer"]})
    passed = sum(x["passed"] for x in results)
    return {"total": len(rows), "passed": passed,
            "pass_rate": round(passed / len(rows), 4) if rows else 0, "results": results}

if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
