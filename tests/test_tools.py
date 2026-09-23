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


def test_build_exposes_schemas_and_dispatch():
    fake_kb = MagicMock()
    toolset = tools.build(fake_kb)

    names = {s["function"]["name"] for s in toolset.schemas}
    assert names == {"search_documents", "get_current_time"}
    assert set(toolset.dispatch.keys()) == {"search_documents", "get_current_time"}
    # Each schema has a description (this is what tells the model when to use it).
    for s in toolset.schemas:
        assert s["function"]["description"].strip() != ""
