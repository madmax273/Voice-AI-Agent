from unittest.mock import MagicMock
from src import tools


def test_get_current_time_returns_nonempty_string():
    result = tools.get_current_time()
    assert isinstance(result, str)
    assert result.strip() != ""


def test_search_documents_formats_kb_results():
    fake_kb = MagicMock()
    fake_kb.search.return_value = ["Refunds within 30 days.", "Free shipping over $50."]
    search = tools.make_search_documents(fake_kb)

    result = search("refund policy")

    fake_kb.search.assert_called_once_with("refund policy")
    assert "Refunds within 30 days." in result
    assert "Free shipping over $50." in result


def test_search_documents_handles_no_results():
    fake_kb = MagicMock()
    fake_kb.search.return_value = []
    search = tools.make_search_documents(fake_kb)
    assert isinstance(search("anything"), str)


def test_get_current_time_ignores_stray_arguments():
    # The model once sent a bogus argument; this must not crash the tool.
    assert tools.get_current_time(**{"": ""}).strip() != ""


def test_web_search_formats_tavily_results(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    fake_resp = MagicMock()
    fake_resp.json.return_value = {
        "results": [{"title": "News A", "url": "https://a.example", "content": "Snippet A"}]
    }
    monkeypatch.setattr(tools.httpx, "post", MagicMock(return_value=fake_resp))

    result = tools.web_search("latest news")

    assert "News A" in result and "https://a.example" in result and "Snippet A" in result


def test_web_search_ignores_extra_arguments_from_the_model(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    fake_resp = MagicMock()
    fake_resp.json.return_value = {"results": []}
    monkeypatch.setattr(tools.httpx, "post", MagicMock(return_value=fake_resp))

    result = tools.web_search("latest news", top_k=5)  # top_k is not in our schema

    assert "Tool web_search failed" not in result


def test_web_search_without_key_says_so(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert "not configured" in tools.web_search("anything")


def test_build_exposes_schemas_and_dispatch():
    fake_kb = MagicMock()
    toolset = tools.build(fake_kb)

    names = {s["function"]["name"] for s in toolset.schemas}
    expected = {"search_documents", "get_current_time", "web_search", "hang_up"}
    assert names == expected
    assert set(toolset.dispatch.keys()) == expected
    # Each schema has a description (this is what tells the model when to use it).
    for s in toolset.schemas:
        assert s["function"]["description"].strip() != ""


def test_hang_up_sets_call_state():
    toolset = tools.build(MagicMock())
    assert toolset.state["hung_up"] is False
    toolset.dispatch["hang_up"]()
    assert toolset.state["hung_up"] is True
