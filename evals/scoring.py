"""Scoring for the eval cases. Pure functions: no network, so they are easy to test.

Each case in cases.json can state:
  expect_tools      tools that must be called (for example get_current_time)
  forbid_tools      tools that must NOT be called
  expect_hang_up    True if the call should end on this turn (default False)
  must_contain_any  the answer must include at least one of these words (empty = no check)
  retrieval_keyword a word that must appear in what search_documents returned

A case passes when the tools are right, the hang-up decision is right, and the
answer check passes. Retrieval and reply length are reported separately.
"""
import statistics

MAX_REPLY_CHARS = 400  # a spoken reply longer than this is too long to listen to comfortably


def score_case(case: dict, called: list[str], answer: str, search_text: str, hung_up: bool) -> dict:
    """Judge one case. `called` is the list of tool names the model ran, in order."""
    called_set = set(called)
    expected = set(case.get("expect_tools", []))
    forbidden = set(case.get("forbid_tools", []))
    tools_ok = expected <= called_set and not (forbidden & called_set)
    hang_ok = hung_up == case.get("expect_hang_up", False)

    needles = [_normalize(n) for n in case.get("must_contain_any", [])]
    answer_ok = not needles or any(n in _normalize(answer) for n in needles)

    keyword = case.get("retrieval_keyword")
    retrieval_ok = None if keyword is None else keyword.lower() in search_text.lower()

    return {
        "id": case["id"],
        "category": case.get("category", ""),
        "question": case["question"],
        "called": list(called),
        "tools_ok": tools_ok,
        "hang_up_ok": hang_ok,
        "answer_ok": answer_ok,
        "retrieval_ok": retrieval_ok,
        "reply_chars": len(answer),
        "short_reply": len(answer) <= MAX_REPLY_CHARS,
        "passed": tools_ok and hang_ok and answer_ok,
        "answer": answer,
    }


def _normalize(text: str) -> str:
    """Lowercase, and turn curly apostrophes into straight ones (models use both)."""
    return text.lower().replace("\u2019", "'").replace("\u2018", "'")


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


def summarize(results: list[dict], latencies: dict[str, float]) -> dict:
    """Overall numbers across all cases. `latencies` maps case id -> seconds."""
    total = len(results)
    retrieval = [r for r in results if r["retrieval_ok"] is not None]
    times = list(latencies.values())
    return {
        "cases": total,
        "passed": sum(r["passed"] for r in results),
        "tool_choice_accuracy": sum(r["tools_ok"] for r in results) / total if total else 0.0,
        "hang_up_accuracy": sum(r["hang_up_ok"] for r in results) / total if total else 0.0,
        "answer_accuracy": sum(r["answer_ok"] for r in results) / total if total else 0.0,
        "retrieval_hit_rate": (sum(r["retrieval_ok"] for r in retrieval) / len(retrieval)) if retrieval else None,
        "short_reply_rate": sum(r["short_reply"] for r in results) / total if total else 0.0,
        "median_reply_chars": statistics.median(r["reply_chars"] for r in results) if results else 0,
        "latency_median_s": statistics.median(times) if times else None,
        "latency_p90_s": _percentile(times, 90) if times else None,
    }
