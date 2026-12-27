"""Tests for the scoring logic in evals/scoring.py (no network calls)."""
import json
import os

from evals.scoring import MAX_REPLY_CHARS, score_case, summarize

CASE_PATH = os.path.join(os.path.dirname(__file__), "..", "evals", "cases.json")


def test_cases_file_is_valid_and_has_unique_ids():
    with open(CASE_PATH, encoding="utf-8") as f:
        cases = json.load(f)
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    assert len(cases) >= 25
    known = {"search_documents", "web_search", "get_current_time", "hang_up"}
    for c in cases:
        assert set(c.get("expect_tools", [])) <= known
        assert set(c.get("forbid_tools", [])) <= known


def test_correct_tool_and_answer_passes():
    case = {"id": "t", "question": "time?", "expect_tools": ["get_current_time"], "must_contain_any": ["pm"]}
    r = score_case(case, ["get_current_time"], "It is 9 PM.", "", hung_up=False)
    assert r["passed"] and r["tools_ok"] and r["answer_ok"]


def test_missing_expected_tool_fails():
    case = {"id": "t", "question": "docs?", "expect_tools": ["search_documents"]}
    r = score_case(case, [], "Nightingale.", "", hung_up=False)
    assert r["tools_ok"] is False and r["passed"] is False


def test_forbidden_tool_fails():
    case = {"id": "t", "question": "mic?", "forbid_tools": ["search_documents"]}
    r = score_case(case, ["search_documents"], "Check the settings.", "", hung_up=False)
    assert r["tools_ok"] is False


def test_hang_up_must_match_expectation():
    bye = {"id": "b", "question": "bye", "expect_tools": ["hang_up"], "expect_hang_up": True}
    chat = {"id": "c", "question": "hold on", "forbid_tools": ["hang_up"]}
    assert score_case(bye, ["hang_up"], "Goodbye!", "", hung_up=True)["hang_up_ok"]
    assert not score_case(bye, [], "Anything else?", "", hung_up=False)["hang_up_ok"]
    assert not score_case(chat, ["hang_up"], "Bye!", "", hung_up=True)["passed"]


def test_answer_check_is_case_insensitive_and_optional():
    case = {"id": "a", "question": "codename?", "must_contain_any": ["Nightingale"]}
    assert score_case(case, [], "the codename is NIGHTINGALE", "", hung_up=False)["answer_ok"]
    assert score_case({"id": "x", "question": "q"}, [], "anything", "", hung_up=False)["answer_ok"]


def test_retrieval_checks_the_documents_returned_not_the_answer():
    case = {"id": "r", "question": "refund?", "retrieval_keyword": "30 days"}
    hit = score_case(case, ["search_documents"], "Ok.", "Refunds within 30 days.", hung_up=False)
    miss = score_case(case, ["search_documents"], "30 days.", "Shipping info.", hung_up=False)
    assert hit["retrieval_ok"] is True
    assert miss["retrieval_ok"] is False
    assert score_case({"id": "n", "question": "q"}, [], "", "", hung_up=False)["retrieval_ok"] is None


def test_long_reply_is_flagged():
    case = {"id": "l", "question": "q"}
    long_answer = "word " * 200
    r = score_case(case, [], long_answer, "", hung_up=False)
    assert r["short_reply"] is False and len(long_answer) > MAX_REPLY_CHARS


def test_summary_counts_and_latency():
    cases = [
        {"id": "1", "question": "q", "expect_tools": ["web_search"], "retrieval_keyword": "x"},
        {"id": "2", "question": "q", "forbid_tools": ["hang_up"]},
        {"id": "3", "question": "q", "expect_tools": ["hang_up"], "expect_hang_up": True},
    ]
    results = [
        score_case(cases[0], ["web_search"], "a", "x", hung_up=False),  # pass
        score_case(cases[1], ["hang_up"], "a", "", hung_up=True),       # fail: wrong hang-up
        score_case(cases[2], [], "a", "", hung_up=False),               # fail: no hang-up
    ]
    latencies = {"1": 1.0, "2": 2.0, "3": 4.0}
    s = summarize(results, latencies)
    assert s["cases"] == 3 and s["passed"] == 1
    assert s["tool_choice_accuracy"] == 1 / 3  # only the first case had the right tools
    assert s["hang_up_accuracy"] == 1 / 3
    assert s["retrieval_hit_rate"] == 1.0
    assert s["latency_median_s"] == 2.0
    assert s["latency_p90_s"] == 4.0


def test_summary_handles_empty_run():
    s = summarize([], {})
    assert s["cases"] == 0 and s["latency_median_s"] is None and s["retrieval_hit_rate"] is None


def test_curly_apostrophes_match_straight_ones():
    case = {"id": "c", "question": "reminder?", "must_contain_any": ["can't"]}
    assert score_case(case, [], "I\u2019m sorry, I can\u2019t set reminders.", "", hung_up=False)["answer_ok"]
