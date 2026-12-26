import pytest
from agent import SERVER, ToolError, evaluate, run_agent

def test_graph_search_route():
    out = run_agent("What does retrieval augmented generation do?")
    assert out["tool"] == "search_docs" and out["trace"][0] == "classify->search"

def test_graph_calc_route():
    out = run_agent("What is 6 * 7?")
    assert out["tool"] == "calculator" and "42" in out["answer"]

def test_tool_listing_has_schemas():
    tools = {t["name"]: t for t in SERVER.list_tools()}
    assert set(tools) == {"search_docs", "calculator"}
    assert tools["search_docs"]["inputSchema"]["required"] == ["query"]

def test_tool_schema_validation():
    with pytest.raises(ToolError): SERVER.call("search_docs", {})
    with pytest.raises(ToolError): SERVER.call("search_docs", {"query": 123})
    with pytest.raises(ToolError): SERVER.call("nope", {})

def test_calculator_rejects_unsafe():
    with pytest.raises(ToolError): SERVER.call("calculator", {"expression": "__import__('os')"})

def test_retrieval_ranks_relevant_doc_first():
    hits = SERVER.call("search_docs", {"query": "golden dataset pytest CI"})["result"]["content"]
    assert hits and hits[0]["id"] == "doc-eval"

def test_golden_dataset_pass_rate():
    report = evaluate()
    assert report["total"] == 12
    assert report["pass_rate"] >= 0.9, report
