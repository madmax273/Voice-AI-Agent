"""Tools the LLM can choose to call (function-calling).

Each tool has a JSON *schema* (name + description + inputs) that the model reads
to decide when to use it, and a real Python function that we run on its behalf.
`build(kb)` bundles the schemas and a name->function dispatch map together.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Callable


@dataclass
class Toolset:
    schemas: list  # JSON tool definitions sent to the model
    dispatch: dict  # tool name -> callable that actually runs it


def get_current_time() -> str:
    """Return the current local date and time as a readable string."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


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
    schemas = [
        {
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": (
                    "Search the user's own documents/notes for facts. Use this "
                    "whenever the question might be answered by the user's files, "
                    "such as policies, notes, or project details."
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
    ]
    dispatch = {
        "search_documents": search_documents,
        "get_current_time": get_current_time,
    }
    return Toolset(schemas=schemas, dispatch=dispatch)
