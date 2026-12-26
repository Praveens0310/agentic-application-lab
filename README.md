# Agentic Application Lab (local/synthetic)

Local lab built to practise the Qualcomm Associate Agentic Application Developer
skill set honestly — **not production experience, no live LLM call**.

- **LangGraph graph agent** (`agent.py`): `classify -> call_tool -> compose` nodes
  with shared typed state and routing between search and calculator paths.
  The compose node is a deterministic stub standing in for an LLM so the system
  is testable offline.
- **MCP-style tool wrappers**: a tool server with `tools/list` + `tools/call`,
  JSON-schema input validation and a JSON-RPC-style result envelope
  (`search_docs`, `calculator`).
- **Vector retrieval pattern**: TF-IDF embeddings + cosine similarity over a
  tiny in-repo corpus (pattern only; no hosted vector DB).
- **Golden-dataset LLM evaluation**: `golden.jsonl` (12 cases: expected tool +
  expected answer content), scored by `evaluate()` for tool-choice accuracy and
  answer containment.
- **pytest + CI**: `test_agent.py` (graph routing, schema validation, unsafe-input
  rejection, retrieval ranking, golden pass-rate gate) and
  `docs/github-actions-ci.yml` (move to `.github/workflows/ci.yml` to activate; authored workflow runs tests + the evaluation gate on every push — activation pending GitHub `workflow` token scope).

Run: `pip install -r requirements.txt && python -m pytest -q && python agent.py`
