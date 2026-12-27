"""Run the eval cases against the live model and print a report.

Usage (from the project folder):
    python -m evals.run_evals                 # all cases
    python -m evals.run_evals --category docs # just one category

Needs GROQ_API_KEY (and TAVILY_API_KEY for web cases) in .env. Each case costs a
few real API calls, so run it on purpose rather than on every change.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

from dotenv import load_dotenv

from src import brain, knowledge, tools
from evals.scoring import score_case, summarize

load_dotenv()
CASES_PATH = os.path.join(os.path.dirname(__file__), "cases.json")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def _recording_toolset(kb):
    """Build a fresh toolset whose functions record every call and their results."""
    toolset = tools.build(kb)
    record = {"calls": [], "search_text": []}

    def wrap(name, fn):
        def wrapped(**kwargs):
            record["calls"].append(name)
            result = fn(**kwargs)
            if name == "search_documents":
                record["search_text"].append(str(result))
            return result
        return wrapped

    dispatch = {name: wrap(name, fn) for name, fn in toolset.dispatch.items()}
    recording = tools.Toolset(schemas=toolset.schemas, dispatch=dispatch, state=toolset.state)
    return recording, record


def run_case(case: dict, kb) -> tuple[dict, float]:
    toolset, record = _recording_toolset(kb)
    started = time.monotonic()
    answer = brain.ask(case["question"], toolset=toolset)
    elapsed = time.monotonic() - started
    result = score_case(
        case,
        called=record["calls"],
        answer=answer or "",
        search_text="\n".join(record["search_text"]),
        hung_up=toolset.state["hung_up"],
    )
    return result, elapsed


def _print_row(result: dict, seconds: float) -> None:
    mark = "PASS" if result["passed"] else "FAIL"
    print(f"[{mark}] {result['id']:<10} {seconds:5.1f}s  tools={result['called'] or '-'}")
    if not result["passed"]:
        print(f"        question: {result['question']}")
        print(f"        answer:   {result['answer'][:160]!r}")


def _print_summary(summary: dict) -> None:
    def pct(value):
        return "n/a" if value is None else f"{value:.0%}"

    def secs(value):
        return "n/a" if value is None else f"{value:.1f}s"

    print()
    print(f"Passed {summary['passed']} of {summary['cases']} cases")
    print(f"  Tool choice accuracy : {pct(summary['tool_choice_accuracy'])}")
    print(f"  Hang-up accuracy     : {pct(summary['hang_up_accuracy'])}")
    print(f"  Answer accuracy      : {pct(summary['answer_accuracy'])}")
    print(f"  Retrieval hit rate   : {pct(summary['retrieval_hit_rate'])}")
    print(f"  Short replies        : {pct(summary['short_reply_rate'])} "
          f"(median {summary['median_reply_chars']:.0f} chars)")
    print(f"  Latency median / p90 : {secs(summary['latency_median_s'])} / {secs(summary['latency_p90_s'])}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # model replies can contain non-ASCII
    parser = argparse.ArgumentParser(description="Run the Sentry eval cases.")
    parser.add_argument("--category", help="only run cases in this category")
    args = parser.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set. Add it to .env first.")

    with open(CASES_PATH, encoding="utf-8") as f:
        cases = json.load(f)
    if args.category:
        cases = [c for c in cases if c.get("category") == args.category]
        if not cases:
            raise SystemExit(f"No cases in category {args.category!r}.")

    print("Loading knowledge base...")
    kb = knowledge.build()
    print(f"Running {len(cases)} cases...\n")

    results, latencies = [], {}
    for case in cases:
        try:
            result, seconds = run_case(case, kb)
        except Exception as err:
            if "rate_limit" in str(err) or "429" in str(err):
                not_run = len(cases) - len(results)
                print(f"\nStopped: the model's request limit was reached. {not_run} case(s) not run.")
                break
            raise
        results.append(result)
        latencies[case["id"]] = seconds
        _print_row(result, seconds)

    summary = summarize(results, latencies)
    _print_summary(summary)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(RESULTS_DIR, f"eval_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)
    print(f"\nFull report saved to {path}")


if __name__ == "__main__":
    main()
