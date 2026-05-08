"""
agents/kb_search.py
Agent 2 – Searches the TF-IDF knowledge base for relevant resolutions.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tools.vector_store import VectorStore
import config

_vs = VectorStore()


def run(state: dict) -> dict:
    query_parts = [state.get("ticket_summary", ""), state.get("raw_text", "")]
    query = " ".join(p for p in query_parts if p)[:500]

    results = _vs.search(query, top_k=config.KB_TOP_K)

    # Determine best score
    best_score = results[0]["score"] if results else 0.0
    has_match = best_score >= config.AUTO_RESOLVE_CONFIDENCE

    # Format KB context for downstream agents
    kb_context = ""
    if results:
        snippets = []
        for r in results:
            snippets.append(f"[Source: {r['source']} | Score: {r['score']}]\n{r['text']}")
        kb_context = "\n\n---\n\n".join(snippets)

    return {
        **state,
        "kb_results": results,
        "kb_context": kb_context,
        "kb_best_score": best_score,
        "kb_has_match": has_match,
        "pipeline_log": state.get("pipeline_log", []) + [
            {
                "agent": "kb_search",
                "output": {
                    "num_results": len(results),
                    "best_score": best_score,
                    "has_match": has_match,
                    "top_result": results[0]["text"][:200] if results else "none",
                },
            }
        ],
    }
