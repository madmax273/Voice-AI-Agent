"""Tools the LLM can choose to call (function-calling).

Each tool has a JSON *schema* (name + description + inputs) that the model reads
to decide when to use it, and a real Python function that we run on its behalf.
`build(kb)` bundles the schemas and a name->function dispatch map together.
"""
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import httpx
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger("tools")

TAVILY_URL = "https://api.tavily.com/search"


@dataclass
class Toolset:
    schemas: list  # JSON tool definitions sent to the model
    dispatch: dict  # tool name -> callable that actually runs it
    # Shared call state. hang_up() flips "hung_up" so main.py knows to end the call.
    state: dict = field(default_factory=lambda: {"hung_up": False})


def get_current_time(**_ignored) -> str:
    """Return the current local date and time as a readable string.

    Takes no real arguments, but accepts (and ignores) any the model sends
    by mistake, so a stray argument doesn't crash the tool.
    """
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def web_search(query: str, **_ignored) -> str:
    """Search the web with Tavily and return titles, links and snippets."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Web search is not configured (TAVILY_API_KEY is missing)."
    resp = httpx.post(
        TAVILY_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"query": query, "max_results": 3},
        timeout=30,
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    log.info("Web search %r returned %d results", query, len(results))
    if not results:
        return "No web results found."
    return "\n---\n".join(
        f"{r.get('title', '')}\n{r.get('url', '')}\n{r.get('content', '')}" for r in results
    )


def make_search_documents(kb) -> Callable[[str], str]:
    """Build a search_documents(query) function bound to a knowledge base."""

    def search_documents(query: str) -> str:
        chunks = kb.search(query)
        if not chunks:
            return "No relevant information found in the documents."
        return "\n---\n".join(chunks)

    return search_documents


def build(kb) -> Toolset:
    search_documents = make_search_documents(kb)
    state = {"hung_up": False}

    def hang_up(**_ignored) -> str:
        """Mark the call as over. The model then says goodbye, and main.py ends the call."""
        state["hung_up"] = True
        log.info("hang_up tool called: the call will end after the goodbye")
        return "The call is ending. Say a brief, friendly goodbye and ask nothing else."

    schemas = [
        {
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": (
                    "Search the user's own uploaded documents/notes for facts about their "
                    "files, policies, or project. Do NOT use this for questions about "
                    "this device, the app, microphones, or general troubleshooting; "
                    "answer those directly."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to look up in the documents.",
                        }
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Get the current local date and time. Use when the user asks what time or date it is.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": (
                    "Search the internet for current or recent information, such as "
                    "news, prices, or anything that may have changed. Use this when the "
                    "question needs live web data rather than the user's own documents."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The web search query.",
                        }
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "hang_up",
                "description": (
                    "End the phone call. Call this when the user clearly wants to end "
                    "the conversation, for example they say goodbye, bye, see you, "
                    "that's all, end the call, or hang up. Do not call it for a simple "
                    "'thanks' in the middle of a conversation."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    dispatch = {
        "search_documents": search_documents,
        "get_current_time": get_current_time,
        "web_search": web_search,
        "hang_up": hang_up,
    }
    return Toolset(schemas=schemas, dispatch=dispatch, state=state)
