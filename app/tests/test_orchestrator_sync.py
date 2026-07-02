"""Synchronous orchestrator test with fully mocked LLM + retriever.

Proves the plan -> search -> read -> reflect -> synthesize loop wires together
and produces a cited markdown report, without needing live VLLM/Qdrant/Redis.
Run: pytest app/tests/test_orchestrator_sync.py
"""
from app.agent import orchestrator


class FakeLLM:
    """Returns canned JSON for plan/reflect and prose for summarize/synthesize."""

    available = True

    def chat_json(self, messages, **kwargs):
        text = messages[-1]["content"].lower()
        if "sub-question" in text and "produce" in text:
            return {"sub_questions": ["What is X?", "How does X work?"], "rationale": "ok"}
        # reflect
        return {"complete": True, "missing_sub_questions": []}

    def chat(self, messages, **kwargs):
        sys = messages[0]["content"].lower()
        if "research writer" in sys:
            return "Intro about the topic [1]. More detail [2]."
        return "This paper is relevant: it discusses the core method."


class FakeRetriever:
    def search(self, query, top_k, rerank_top_n):
        return [
            {
                "paper_id": f"p-{abs(hash(query)) % 1000}-1",
                "score": 0.9,
                "title": f"Paper for {query}",
                "abstract": "An abstract about the subject matter.",
                "keywords": ["x", "method"],
                "url": "http://example.com/paper",
            },
            {
                "paper_id": f"p-{abs(hash(query)) % 1000}-2",
                "score": 0.8,
                "title": f"Second paper for {query}",
                "abstract": "Another relevant abstract.",
                "keywords": ["x"],
                "url": None,
            },
        ]


def test_run_produces_cited_report():
    report = orchestrator.run(
        "What is X and how does it work?",
        max_iters=1,
        on_progress=lambda status, progress: None,
        llm=FakeLLM(),
        retriever=FakeRetriever(),
    )

    assert "markdown" in report
    assert report["markdown"].startswith("# ")
    assert "## References" in report["markdown"]
    # At least the sources from two sub-questions, deduped by paper_id.
    assert len(report["citations"]) >= 2
    assert "[1]" in report["markdown"]
    # Each sub-finding carries sources that were summarized.
    assert all("sources" in sf for sf in report["sub_findings"])
    summarized = [
        s for sf in report["sub_findings"] for s in sf["sources"] if s.get("summary")
    ]
    assert summarized


def test_run_handles_no_results():
    class EmptyRetriever:
        def search(self, query, top_k, rerank_top_n):
            return []

    report = orchestrator.run(
        "An unanswerable question",
        max_iters=1,
        llm=FakeLLM(),
        retriever=EmptyRetriever(),
    )
    assert report["citations"] == []
    assert "No relevant sources" in report["markdown"]
